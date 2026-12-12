"""D029/E006: four frozen, exploratory movement/activity forecasting models.

No collector mutation, E001 refit, holdout evaluation, tuning or trading.
Prepare reads only the bound development quote IDs/timestamps. Release freezes
code/config/inputs; run fits once and preserves all outcomes, including failures.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import subprocess

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import live_quality as q
import live_research as live
import research as r

PREPARED = ".runtime/live-h1-h4-prepared-20261203"
PREPARED_SHA = "205da036e7bba8c89303d9625ca16b9fd5922fa26e8b03bedfeda1220ad5cd37"
E001 = ".runtime/live-h1-h4-first-development"
E001_SHA = "78e433a8d3f189599b0c4cf6146954375a6d78362cdc7e02708c45a3102bbce5"
PREDICTIONS_SHA = "df7767b50d4bc10a425306b3a3ea1448fc63e4f5d84ba9c7ee7a52b112ba0778"
NEW_MODELS = ("M_spot", "M_perp", "A_spot", "A_perp")
REFERENCES = ("zero", "spot_pressure", "perp_flow")
PAIRS = (
    ("M_spot", "spot_pressure"),
    ("M_perp", "perp_flow"),
    ("M_perp", "M_spot"),
    ("A_spot", "spot_pressure"),
    ("A_perp", "perp_flow"),
    ("A_perp", "A_spot"),
)
CONFIG = dict(
    experiment="E006",
    models=list(NEW_MODELS),
    pairs=[list(x) for x in PAIRS],
    horizons=[5, 30],
    ridge_strength=0.01,
    logistic_strength=0.01,
    logistic_tolerance=1e-8,
    logistic_iterations=100,
    backtracking_steps=25,
    armijo=1e-4,
    minimum_conditional_rows=30,
    activity_window_s=30,
    activity_clip_quantiles=[0.005, 0.995],
    activity_state_quantiles=[1 / 3, 2 / 3],
    tail_training_quantile=0.99,
    probability_log_epsilon=1e-8,
    adoption_minimum_rmse_percent=0.1,
    prior_opportunities=116,
    primary_opportunities=12,
    cumulative_opportunities=128,
)


def serialise(value):
    if is_dataclass(value):
        return serialise(asdict(value))
    if isinstance(value, dict):
        return {k: serialise(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serialise(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def utc():
    return datetime.now(timezone.utc).isoformat()


def sigmoid(values):
    x = np.asarray(values, dtype=float)
    return np.exp(-np.logaddexp(0.0, -x))


@dataclass
class Probability:
    mean: np.ndarray
    scale: np.ndarray
    coefficient: np.ndarray
    intercept: float
    iterations: int
    gradient_max: float
    constant_probability: float | None = None

    def predict(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != len(self.mean) or not np.isfinite(x).all():
            raise ValueError("Invalid probability features")
        if self.constant_probability is not None:
            return np.full(len(x), self.constant_probability)
        return sigmoid(
            self.intercept + ((x - self.mean) / self.scale) @ self.coefficient
        )


def fit_probability(x, move):
    """Mean logistic loss + lambda/2 ||beta||²; intercept unpenalised."""
    x, y = np.asarray(x, dtype=float), np.asarray(move, dtype=float)
    if (
        x.ndim != 2
        or y.shape != (len(x),)
        or len(x) < 2
        or not np.isfinite(x).all()
        or not np.isin(y, [0.0, 1.0]).all()
    ):
        raise ValueError(
            "Probability fit needs finite training arrays and binary outcomes"
        )
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-12] = 1
    prior = (float(y.sum()) + 0.5) / (len(y) + 1)
    weights = np.zeros(x.shape[1] + 1)
    weights[0] = np.log(prior / (1 - prior))
    if np.all(y == y[0]):
        return Probability(mean, scale, weights[1:], float(weights[0]), 0, 0.0, prior)
    design = np.column_stack([np.ones(len(x)), (x - mean) / scale])
    penalty = np.r_[0.0, np.full(x.shape[1], CONFIG["logistic_strength"])]

    def loss(w):
        eta = design @ w
        return float(
            np.mean(np.logaddexp(0.0, eta) - y * eta) + 0.5 * np.sum(penalty * w**2)
        )

    for iteration in range(CONFIG["logistic_iterations"] + 1):
        probability = sigmoid(design @ weights)
        gradient = design.T @ (probability - y) / len(y) + penalty * weights
        error = float(np.max(np.abs(gradient)))
        if error <= CONFIG["logistic_tolerance"]:
            return Probability(
                mean, scale, weights[1:], float(weights[0]), iteration, error
            )
        if iteration == CONFIG["logistic_iterations"]:
            break
        curvature = probability * (1 - probability)
        hessian = design.T @ (curvature[:, None] * design) / len(y) + np.diag(penalty)
        step = np.linalg.solve(hessian, gradient)
        before, decrease = loss(weights), float(gradient @ step)
        for backtrack in range(CONFIG["backtracking_steps"]):
            fraction = 0.5**backtrack
            proposed = weights - fraction * step
            if (
                loss(proposed)
                <= before - CONFIG["armijo"] * fraction * decrease + 1e-15
            ):
                weights = proposed
                break
        else:
            raise ValueError("Logistic line search failed; no silent alternative fit")
    raise ValueError("Logistic convergence failed; retain attempt and review")


@dataclass
class Movement:
    probability: Probability
    conditional: r.Ridge | None
    conditional_constant: float | None
    nonzero_training_rows: int

    def predict(self, x):
        x = np.asarray(x, dtype=float)
        p = self.probability.predict(np.abs(x))
        mu = (
            self.conditional.predict(x)
            if self.conditional is not None
            else np.full(len(x), self.conditional_constant)
        )
        return p * mu, p, mu


def fit_movement(x, target):
    """Only training labels select the conditional fit, never prediction rows."""
    x, y = np.asarray(x, dtype=float), np.asarray(target, dtype=float)
    if y.shape != (len(x),) or not np.isfinite(y).all():
        raise ValueError("Invalid training targets")
    moved = y != 0
    probability = fit_probability(np.abs(x), moved)
    if moved.sum() < CONFIG["minimum_conditional_rows"]:
        return Movement(
            probability,
            None,
            float(y[moved].mean()) if moved.any() else 0.0,
            int(moved.sum()),
        )
    return Movement(
        probability, r.fit_ridge(x[moved], y[moved]), None, int(moved.sum())
    )


@dataclass
class Activity:
    lower: float
    upper: float
    mean: float
    scale: float
    state_cutpoints: np.ndarray

    def transform(self, values):
        values = np.asarray(values, dtype=float)
        if values.ndim != 1 or not np.isfinite(values).all():
            raise ValueError("Invalid activity values")
        return (np.clip(values, self.lower, self.upper) - self.mean) / self.scale

    def states(self, values):
        return np.searchsorted(self.state_cutpoints, values, side="left")


def fit_activity(values):
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or len(a) < 2 or not np.isfinite(a).all():
        raise ValueError("Invalid training activity")
    low, high = np.quantile(a, CONFIG["activity_clip_quantiles"])
    clipped = np.clip(a, low, high)
    std = float(clipped.std())
    return Activity(
        float(low),
        float(high),
        float(clipped.mean()),
        std if std >= 1e-12 else 1.0,
        np.quantile(a, CONFIG["activity_state_quantiles"]),
    )


def activity_matrix(x, activity_z, perpetual=False):
    x, a = np.asarray(x, dtype=float), np.asarray(activity_z, dtype=float)
    expected = len(r.MODELS["perp_flow" if perpetual else "spot_pressure"])
    if x.ndim != 2 or x.shape[1] != expected or a.shape != (len(x),):
        raise ValueError("Activity matrix dimensions disagree")
    # H2 indices4/5 are spot flow; H3 indices6/7 add perpetual flow.
    flow = [4, 5, 6, 7] if perpetual else [4, 5]
    return np.column_stack([x, a, x[:, flow] * a[:, None]])


def forward_quote_times(times, ids, previous_id=-1):
    """New maximum update IDs in persisted publication order; no dedup lookahead."""
    times, ids = np.asarray(times, dtype=np.int64), np.asarray(ids, dtype=np.int64)
    if times.shape != ids.shape or times.ndim != 1 or np.any(ids < 0):
        raise ValueError("Invalid quote sequence arrays")
    if not len(ids):
        return times, int(previous_id)
    maximum = np.maximum.accumulate(np.r_[previous_id, ids])
    return times[ids > maximum[:-1]], int(maximum[-1])


def add_receipts(histogram, times, start_us):
    """Ceiling bins make an event visible first at the grid point >= receipt."""
    times = np.asarray(times, dtype=np.int64)
    cells = (times - start_us + r.SECOND - 1) // r.SECOND
    valid = (times >= start_us) & (cells >= 0) & (cells < len(histogram))
    histogram += np.bincount(cells[valid], minlength=len(histogram))


def activity_from_histogram(histogram):
    count = np.asarray(histogram, dtype=np.int64)
    if count.ndim != 1 or np.any(count < 0):
        raise ValueError("Invalid quote-arrival histogram")
    cumulative = np.r_[0, np.cumsum(count)]
    index = np.arange(len(count))
    window = cumulative[index + 1] - cumulative[np.maximum(0, index - 29)]
    return window, np.log1p(window / 30.0)


def load_bound_inputs(root, validate_raw=False):
    live.require_hash(root / ".runtime/research-plan.json", q.PLAN_SHA)
    live.require_hash(root / PREPARED / "prepared.json", PREPARED_SHA)
    live.require_hash(root / E001 / "report.json", E001_SHA)
    live.require_hash(root / E001 / "development_predictions.parquet", PREDICTIONS_SHA)
    attempt = live.load(root / ".runtime/live-h1-h4-first-fit.json")
    if attempt["status"] != "COMPLETE" or attempt["report_sha256"] != E001_SHA:
        raise ValueError("Completed E001 attempt changed")
    previous = live.load(root / ".runtime/D029-start.json")
    for name, sha in previous["protected_sha256"].items():
        live.require_hash(root / name, sha)
    manifest = live.load(root / PREPARED / "prepared.json")
    plan = r.read_plan(root / ".runtime/research-plan.json")
    if plan.synthetic:
        raise ValueError("Real runner refuses synthetic plan")
    audit = Path(manifest["audit_directory"])
    for name, sha in manifest["audit_sha256"].items():
        live.require_hash(audit / name, sha)
    if validate_raw:
        live.validate_audit(root, audit, manifest["audit_sha256"]["report.json"])
    path = root / PREPARED / "development_grid.parquet"
    live.require_hash(path, manifest["grid_sha256"])
    grid = q.guarded_read(path, plan.development_end_us)
    flags = live.source_review_flags(
        pq.ParquetFile(audit / "eligibility_only.parquet").read()
    )
    live.match_flags(grid, flags, plan)
    return plan, grid, manifest, previous


def prepare(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError("Preserve prior activity preparation")
    plan, grid, manifest, protected = load_bound_inputs(root, validate_raw=True)
    parts = live.load(Path(manifest["audit_directory"]) / "input_manifest.json")[
        "binance_spot_bookTicker"
    ]
    counts, last_id, reads, rows = np.zeros(len(grid), dtype=np.int64), -1, [], 0
    for item in parts:
        path = live.inside(root, item["path"])
        table = q.guarded_read(
            path,
            plan.development_end_us,
            columns=["ts_local", "update_id"],
            expected=item,
        )
        # A wholly pre-holdout file can begin before the fixed study start.
        # Those receipts may be checked as metadata, but never define activity.
        table = table.filter(pc.greater_equal(table["ts_local"], plan.start_us))
        accepted, last_id = forward_quote_times(
            table["ts_local"].to_numpy(), table["update_id"].to_numpy(), last_id
        )
        add_receipts(counts, accepted, plan.start_us)
        rows += len(table)
        reads.append(item["path"])
    window, activity = activity_from_histogram(counts)
    if not np.isfinite(activity[grid["eligible"].to_numpy()]).all():
        raise ValueError("New feature would change the eligible cohort")
    output.mkdir(parents=True)
    pq.write_table(
        pa.table(
            dict(
                ts_local=grid["ts_local"],
                quote_updates_30s=window,
                spot_quote_activity=activity,
            )
        ),
        output / "activity.parquet",
        compression="zstd",
    )
    result = dict(
        kind="REAL DEVELOPMENT ACTIVITY PREPARATION; no models fitted",
        created_utc=utc(),
        activity_sha256=q.digest(output / "activity.parquet"),
        original_prepared_sha256=PREPARED_SHA,
        source_sha256=q.digest(Path(__file__)),
        quote_files_read=reads,
        quote_rows_metadata_read=rows,
        columns_read=["ts_local", "update_id"],
        eligible_rows=int(pc.sum(grid["eligible"]).as_py()),
        cohort_changed=False,
        holdout_value_reads=0,
        protected=protected,
    )
    r.save_json(output / "prepared.json", result)
    return result


def release(root, activity, output):
    root, activity, output = (
        Path(root).resolve(),
        Path(activity).resolve(),
        Path(output).resolve(),
    )
    _, _, _, protected = load_bound_inputs(root)
    inputs = live.load(activity / "prepared.json")
    live.require_hash(activity / "activity.parquet", inputs["activity_sha256"])
    live.require_hash(root / "forecast_extension.py", inputs["source_sha256"])
    result = dict(
        created_utc=utc(),
        config=CONFIG,
        activity_directory=str(activity),
        prepared_sha256=q.digest(activity / "prepared.json"),
        protected=protected,
        source_sha256={
            n: q.digest(root / n)
            for n in ("forecast_extension.py", "tests/test_forecast_extension.py")
        },
        source_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        versions={n: version(n) for n in ("numpy", "pyarrow")},
    )
    r.save_json(output, result)
    return result


def weighted_metrics(y, prediction, weights=None):
    y, p = np.asarray(y, dtype=float), np.asarray(prediction, dtype=float)
    if y.ndim != 1 or y.shape != p.shape or not len(y) or not np.isfinite([y, p]).all():
        raise ValueError("Invalid metric vectors")
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != y.shape or not np.isfinite(w).all() or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("Invalid score weights")
    w = w / w.sum()
    mse, baseline = float(w @ (y - p) ** 2), float(w @ y**2)
    yc, pc_ = y - w @ y, p - w @ p
    variance = float((w @ yc**2) * (w @ pc_**2))
    directional = {}
    for theta in (0.5, 1.0, 2.0, 5.0):
        use = np.abs(y) > theta
        directional[str(theta)] = dict(
            n=int(use.sum()),
            weight_share=float(w[use].sum()),
            accuracy=float(w[use] @ (np.sign(y[use]) == np.sign(p[use])) / w[use].sum())
            if w[use].sum()
            else None,
        )
    return dict(
        n=len(y),
        mse_bp2=mse,
        rmse_bp=float(np.sqrt(mse)),
        r2_zero=1 - mse / baseline if baseline else None,
        pearson_ic=float(w @ (yc * pc_) / np.sqrt(variance)) if variance > 0 else None,
        zero_label_fraction=float(w @ (y == 0)),
        directional=directional,
    )


def component_metrics(y, probability, mu, prior, weights=None):
    y, p, mu, prior = (np.asarray(v, dtype=float) for v in (y, probability, mu, prior))
    if not (y.shape == p.shape == mu.shape == prior.shape) or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid component arrays")
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
    w = w / w.sum()
    moved = y != 0
    eps = CONFIG["probability_log_epsilon"]

    def probability_scores(pred):
        clipped = np.clip(pred, eps, 1 - eps)
        return dict(
            brier=float(w @ (pred - moved) ** 2),
            log_loss=float(
                -w @ (moved * np.log(clipped) + (~moved) * np.log1p(-clipped))
            ),
        )

    bins = np.minimum((p * 10).astype(int), 9)
    calibration = []
    for b in range(10):
        select = bins == b
        weight = float(w[select].sum())
        calibration.append(
            dict(
                lower=b / 10,
                upper=(b + 1) / 10,
                n=int(select.sum()),
                mean_probability=float(w[select] @ p[select] / weight)
                if weight
                else None,
                observed_move_rate=float(w[select] @ moved[select] / weight)
                if weight
                else None,
            )
        )
    conditional = None
    if moved.any():
        wm = w[moved] / w[moved].sum()
        conditional = dict(
            **weighted_metrics(y[moved], mu[moved], wm),
            bias_bp=float(wm @ (mu[moved] - y[moved])),
            sign_accuracy=float(wm @ (np.sign(mu[moved]) == np.sign(y[moved]))),
        )
    return dict(
        n=len(y),
        move_count=int(moved.sum()),
        move_rate=float(w @ moved),
        probability=probability_scores(p),
        training_prior=probability_scores(prior),
        calibration=calibration,
        conditional=conditional,
    )


def evaluate(table, plan, activity, original_predictions):
    """Four configurations, fixed original cohort/folds; reusable for fixtures."""
    all_ts = table["ts_local"].to_numpy()
    if not np.array_equal(
        all_ts, np.arange(plan.start_us, plan.development_end_us, r.SECOND)
    ):
        raise ValueError("Expected complete regular development grid")
    activity = np.asarray(activity, dtype=float)
    if activity.shape != all_ts.shape or not np.isfinite(activity).all():
        raise ValueError("Activity is missing or changes the cohort")
    good = table["eligible"].to_numpy()
    data, a = table.filter(pa.array(good)), activity[good]
    ts = data["ts_local"].to_numpy()
    if np.any(ts + 30 * r.SECOND >= plan.development_end_us):
        raise PermissionError("Target reaches holdout")
    duration = len(all_ts)
    bounds = [plan.start_us + duration * k // 6 * r.SECOND for k in (3, 4, 5, 6)]
    predictions, fits = [], []
    xspot = np.column_stack([data[n].to_numpy() for n in r.MODELS["spot_pressure"]])
    xperp = np.column_stack([data[n].to_numpy() for n in r.MODELS["perp_flow"]])
    for fold, (start, end) in enumerate(zip(bounds[:-1], bounds[1:]), 1):
        train, valid = ts + 30 * r.SECOND < start, (ts >= start) & (ts < end)
        if train.sum() < 30 or valid.sum() < 10:
            raise ValueError("Insufficient fixed-fold data")
        transform = fit_activity(a[train])
        z = transform.transform(a)
        state = transform.states(a[valid])
        for horizon in r.HORIZONS:
            target = data[f"y_{horizon}s"].to_numpy()
            prior = (int((target[train] != 0).sum()) + 0.5) / (train.sum() + 1)
            tail_threshold = float(
                np.quantile(np.abs(target[train]), CONFIG["tail_training_quantile"])
            )
            for name in REFERENCES + NEW_MODELS:
                probability = conditional = np.full(valid.sum(), np.nan)
                parameters = None
                if name in REFERENCES:
                    select = pc.and_(
                        pc.and_(
                            pc.equal(original_predictions["fold"], fold),
                            pc.equal(original_predictions["horizon_s"], horizon),
                        ),
                        pc.equal(original_predictions["model"], name),
                    )
                    ref = original_predictions.filter(select)
                    if not np.array_equal(
                        ref["ts_local"].to_numpy(), ts[valid]
                    ) or not np.array_equal(ref["actual_bp"].to_numpy(), target[valid]):
                        raise ValueError(
                            "Reference forecasts do not match the cohort/target"
                        )
                    prediction = ref["prediction_bp"].to_numpy()
                else:
                    perpetual = name.endswith("perp")
                    x = xperp if perpetual else xspot
                    if name.startswith("M"):
                        model = fit_movement(x[train], target[train])
                        prediction, probability, conditional = model.predict(x[valid])
                        parameters = serialise(model)
                    else:
                        design = activity_matrix(x, z, perpetual)
                        model = r.fit_ridge(design[train], target[train])
                        prediction = model.predict(design[valid])
                        parameters = dict(
                            ridge=serialise(model), activity=serialise(transform)
                        )
                    fits.append(
                        dict(
                            fold=fold,
                            horizon_s=horizon,
                            model=name,
                            train_n=int(train.sum()),
                            train_label_end_max_us=int(ts[train][-1] + 30 * r.SECOND),
                            validation_start_us=start,
                            validation_end_us=end,
                            parameters=parameters,
                            activity=serialise(transform),
                            tail_threshold_bp=tail_threshold,
                            training_move_prior=prior,
                        )
                    )
                if not np.isfinite(prediction).all():
                    raise ValueError("Nonfinite unconditional forecast")
                predictions.append(
                    pa.table(
                        dict(
                            ts_local=ts[valid],
                            fold=np.full(valid.sum(), fold),
                            horizon_s=np.full(valid.sum(), horizon),
                            model=[name] * int(valid.sum()),
                            actual_bp=target[valid],
                            prediction_bp=prediction,
                            p_move=probability,
                            conditional_bp=conditional,
                            prior_move=np.full(valid.sum(), prior),
                            activity_state=state,
                            tail=np.abs(target[valid]) > tail_threshold,
                        )
                    )
                )
        print("Completed E006 fold", fold, flush=True)
    return pa.concat_tables(predictions), fits


def groups(rows):
    times, folds = rows["ts_local"].to_numpy(), rows["fold"].to_numpy()
    yield "pooled", np.ones(len(rows), dtype=bool), None
    counts = np.bincount(folds)
    weights = 1.0 / counts[folds]
    yield "equal_period", np.ones(len(rows), dtype=bool), weights
    for f in (1, 2, 3):
        yield f"fold_{f}", folds == f, None
    for day in np.unique(times // (86400 * r.SECOND)):
        yield (
            f"day_{q.iso(day * 86400 * r.SECOND)[:10]}",
            times // (86400 * r.SECOND) == day,
            None,
        )
    yield "spaced_30s", (times // r.SECOND) % 30 == 0, None


def summarise(predictions, fits):
    scores, components, contrasts, activity_groups = [], [], [], []
    for horizon in r.HORIZONS:
        cohorts = {}
        for name in REFERENCES + NEW_MODELS:
            rows = predictions.filter(
                pc.and_(
                    pc.equal(predictions["horizon_s"], horizon),
                    pc.equal(predictions["model"], name),
                )
            )
            cohorts[name] = rows
            y, pred = rows["actual_bp"].to_numpy(), rows["prediction_bp"].to_numpy()
            for group, select, weights in groups(rows):
                if not select.any():
                    continue
                weight = weights[select] if weights is not None else None
                scores.append(
                    dict(
                        horizon_s=horizon,
                        model=name,
                        group=group,
                        **weighted_metrics(y[select], pred[select], weight),
                    )
                )
                if name.startswith("M_"):
                    components.append(
                        dict(
                            horizon_s=horizon,
                            model=name,
                            group=group,
                            **component_metrics(
                                y[select],
                                rows["p_move"].to_numpy()[select],
                                rows["conditional_bp"].to_numpy()[select],
                                rows["prior_move"].to_numpy()[select],
                                weight,
                            ),
                        )
                    )
        for candidate, reference in PAIRS:
            a, b = cohorts[candidate], cohorts[reference]
            times, folds, y = (
                a[n].to_numpy() for n in ("ts_local", "fold", "actual_bp")
            )
            if not np.array_equal(
                times, b["ts_local"].to_numpy()
            ) or not np.array_equal(y, b["actual_bp"].to_numpy()):
                raise ValueError("Unequal comparison cohorts")
            ca, rb = a["prediction_bp"].to_numpy(), b["prediction_bp"].to_numpy()
            gain = (y - rb) ** 2 - (y - ca) ** 2
            byfold = [
                dict(
                    fold=f,
                    n=int((folds == f).sum()),
                    mse_reduction_bp2=float(gain[folds == f].mean()),
                    total_error_saving=float(gain[folds == f].sum()),
                )
                for f in (1, 2, 3)
            ]
            tail = a["tail"].to_numpy()
            spaced = (times // r.SECOND) % 30 == 0
            reference_rmse = float(np.sqrt(np.mean((y - rb) ** 2)))
            percent = (
                100
                * (reference_rmse - np.sqrt(np.mean((y - ca) ** 2)))
                / reference_rmse
                if reference_rmse
                else None
            )
            subgroups = {}
            for label, mask in (
                ("folds_1_2", folds < 3),
                ("below_training_tail", ~tail),
                ("above_training_tail", tail),
                ("spaced_30s", spaced),
            ):
                subgroups[label] = dict(
                    n=int(mask.sum()),
                    mse_reduction_bp2=float(gain[mask].mean()) if mask.any() else None,
                    total_error_saving=float(gain[mask].sum()),
                )
            wins = sum(x["mse_reduction_bp2"] > 0 for x in byfold)
            equal = float(np.mean([x["mse_reduction_bp2"] for x in byfold]))
            beats_zero = np.mean((y - ca) ** 2) < np.mean(y**2)
            screen = bool(gain.mean() > 0 and wins >= 2)
            adoption = bool(
                screen
                and percent is not None
                and percent >= CONFIG["adoption_minimum_rmse_percent"]
                and equal > 0
                and beats_zero
                and all(
                    subgroups[k]["mse_reduction_bp2"] is not None
                    and subgroups[k]["mse_reduction_bp2"] > 0
                    for k in ("folds_1_2", "below_training_tail", "spaced_30s")
                )
            )
            contrasts.append(
                dict(
                    horizon_s=horizon,
                    candidate=candidate,
                    reference=reference,
                    n=len(y),
                    rmse_reduction_percent=float(percent)
                    if percent is not None
                    else None,
                    pooled_mse_reduction_bp2=float(gain.mean()),
                    equal_period_mse_reduction_bp2=equal,
                    folds=byfold,
                    subgroups=subgroups,
                    improved_folds=wins,
                    candidate_beats_zero=bool(beats_zero),
                    passes_screen=screen,
                    passes_adoption_gate=adoption,
                )
            )
        for candidate, reference in (
            ("perp_flow", "spot_pressure"),
            ("M_perp", "M_spot"),
            ("A_perp", "A_spot"),
        ):
            a, b = cohorts[candidate], cohorts[reference]
            y = a["actual_bp"].to_numpy()
            gain = (y - b["prediction_bp"].to_numpy()) ** 2 - (
                y - a["prediction_bp"].to_numpy()
            ) ** 2
            states, folds = a["activity_state"].to_numpy(), a["fold"].to_numpy()
            for fold in (0, 1, 2, 3):
                for state in (0, 1, 2):
                    mask = (states == state) & (
                        (folds == fold) if fold else np.ones(len(y), dtype=bool)
                    )
                    activity_groups.append(
                        dict(
                            horizon_s=horizon,
                            candidate=candidate,
                            reference=reference,
                            fold=fold,
                            state=state,
                            n=int(mask.sum()),
                            move_rate=float(np.mean(y[mask] != 0))
                            if mask.any()
                            else None,
                            mse_reduction_bp2=float(gain[mask].mean())
                            if mask.any()
                            else None,
                            total_error_saving=float(gain[mask].sum()),
                        )
                    )

    def both(a, b):
        return all(
            next(
                x
                for x in contrasts
                if (x["horizon_s"], x["candidate"], x["reference"]) == (h, a, b)
            )["passes_adoption_gate"]
            for h in r.HORIZONS
        )

    candidates = []
    for family in ("A", "M"):
        if both(family + "_perp", "perp_flow") and both(
            family + "_perp", family + "_spot"
        ):
            candidates.append(family + "_perp")
        elif both(family + "_spot", "spot_pressure"):
            candidates.append(family + "_spot")
    return dict(
        scores=scores,
        components=components,
        contrasts=contrasts,
        activity_diagnostics=activity_groups,
        fits=fits,
        recommendation=candidates[0] if candidates else "retain_existing",
        interpretation="EXPLORATORY inspected development; no fresh replication, p-values or holdout evaluation",
    )


def run(root, release_path, release_sha, output):
    root, release_path, output = (
        Path(x).resolve() for x in (root, release_path, output)
    )
    if output.exists():
        raise FileExistsError("Preserve prior E006 output")
    live.require_hash(release_path, release_sha)
    frozen = live.load(release_path)
    if frozen["config"] != CONFIG or frozen["versions"] != {
        n: version(n) for n in ("numpy", "pyarrow")
    }:
        raise ValueError("Frozen configuration or environment changed")
    for n, sha in frozen["source_sha256"].items():
        live.require_hash(root / n, sha)
    for n, sha in frozen["protected"]["protected_sha256"].items():
        live.require_hash(root / n, sha)
    plan, table, _, _ = load_bound_inputs(root)
    activity = Path(frozen["activity_directory"])
    live.require_hash(activity / "prepared.json", frozen["prepared_sha256"])
    ap = live.load(activity / "prepared.json")
    live.require_hash(activity / "activity.parquet", ap["activity_sha256"])
    at = q.guarded_read(activity / "activity.parquet", plan.development_end_us)
    if not np.array_equal(at["ts_local"].to_numpy(), table["ts_local"].to_numpy()):
        raise ValueError("Activity timestamps differ")
    original = q.guarded_read(
        root / E001 / "development_predictions.parquet", plan.development_end_us
    )
    attempt = root / ".runtime/live-extension-E006-attempt.json"
    r.save_json(
        attempt,
        dict(
            status="STARTED",
            started_utc=utc(),
            release_sha256=release_sha,
            output=str(output),
        ),
    )
    try:
        predictions, fits = evaluate(
            table, plan, at["spot_quote_activity"].to_numpy(), original
        )
        report = summarise(predictions, fits)
        output.mkdir(parents=True)
        pq.write_table(predictions, output / "predictions.parquet", compression="zstd")
        report.update(
            experiment="E006",
            completed_utc=utc(),
            config=CONFIG,
            release=frozen,
            release_sha256=release_sha,
            source_commit=frozen["source_commit"],
            predictions_sha256=q.digest(output / "predictions.parquet"),
            holdout_value_reads=0,
            grid_rows=len(table),
            eligible_rows=int(pc.sum(table["eligible"]).as_py()),
            coverage=live.load(root / PREPARED / "prepared.json")["coverage"],
            reference_report_sha256=E001_SHA,
            reference_predictions_sha256=PREDICTIONS_SHA,
        )
        for n, sha in frozen["protected"]["protected_sha256"].items():
            live.require_hash(root / n, sha)
        r.save_json(output / "report.json", serialise(report))
        q.save(
            attempt,
            dict(
                status="COMPLETE",
                completed_utc=utc(),
                release_sha256=release_sha,
                output=str(output),
                report_sha256=q.digest(output / "report.json"),
            ),
        )
        return report
    except Exception as error:
        q.save(
            attempt,
            dict(
                status="FAILED",
                failed_utc=utc(),
                release_sha256=release_sha,
                output=str(output),
                error=repr(error),
            ),
        )
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("--output", type=Path, required=True)
    f = commands.add_parser("release")
    f.add_argument("--activity", type=Path, required=True)
    f.add_argument("--output", type=Path, required=True)
    run_cmd = commands.add_parser("run")
    run_cmd.add_argument("--release", type=Path, required=True)
    run_cmd.add_argument("--release-sha", required=True)
    run_cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare(args.root, args.output)
        print(result["kind"], result["eligible_rows"])
    elif args.command == "release":
        release(args.root, args.activity, args.output)
        print("Release SHA", q.digest(args.output))
    else:
        result = run(args.root, args.release, args.release_sha, args.output)
        print("E006 recommendation:", result["recommendation"])


if __name__ == "__main__":
    main()
