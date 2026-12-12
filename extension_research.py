"""D022: fixed historical flow/liquidity comparisons and once-opened replication.

Run development first; freeze code/release before acquiring any replication values.
Original historical modules, live research plan, and collector are read-only inputs.
"""

from __future__ import annotations

import argparse
import gzip
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import extension_data as ed
import extension_execution as ex
import historical_data as hd
import historical_research as old
from research import fit_ridge, metrics

MODELS = ("S", "A", "F", "L", "B", "C", "A2", "C2")
HORIZONS = (5, 30)
CONTRASTS = (
    ("A", "S"),
    ("F", "A"),
    ("L", "F"),
    ("B", "L"),
    ("C", "B"),
    ("C", "A"),
    ("C2", "A2"),
)
PRIOR = hd.ROOT / ".runtime/historical-results-20261202T010327Z/report.json"
PRIOR_SHA = "2b080d90eb90ba6950451905822aa1eacf6cbe7b128b86abc268b9d269c2e9b5"
SOURCE_NAMES = (
    "extension_data.py",
    "extension_execution.py",
    "extension_research.py",
    "historical_data.py",
    "historical_research.py",
    "research.py",
)


def phase_folds(phase):
    dev = list(hd.DATES)
    replication = list(ed.REPLICATION_DATES)
    if phase == "development":
        return [(dev[:i], dev[i : i + 6]) for i in (12, 18, 24, 30)]
    if phase == "replication":
        return [(dev, replication[:6]), (dev + replication[:6], replication[6:])]
    raise ValueError("Unknown phase")


def raw_features(data):
    """Causal history; future completeness is used only for research targets."""
    spot = np.mean(data["binance"][:, :2], axis=1)
    perp = np.mean(data["bybit"][:, :2], axis=1)
    logs, logp = np.log(spot), np.log(perp)
    depth = data["binance"][:, 2:].sum(axis=1)
    premium = (logp - logs) * 1e4
    raw = dict(
        depth=depth,
        spot_return=np.column_stack(
            [(logs - old.lag(logs, h)) * 1e4 for h in HORIZONS]
        ),
        perp_return=np.column_stack(
            [(logp - old.lag(logp, h)) * 1e4 for h in HORIZONS]
        ),
        spread=(data["binance"][:, 1] - data["binance"][:, 0]) / spot * 1e4,
        queue=(data["binance"][:, 2] - data["binance"][:, 3]) / depth,
        premium=premium - old.past_mean(premium, 1800),
    )
    for venue, prefix in (("binance", "spot"), ("bybit", "perp")):
        for field in ("flow", "signed", "total"):
            values = np.asarray(data[f"{venue}_{field}"]).copy()
            values[~data[f"{venue}_trade_valid"]] = np.nan
            raw[f"{prefix}_{field}"] = values
    n = len(spot)
    valid_quotes = np.isfinite(data["binance"]).all(axis=1) & np.isfinite(
        data["bybit"]
    ).all(axis=1)
    causal = old.trailing_complete(valid_quotes, 32)
    # Both delay variants must use the same causal cohort, without any future test.
    for model in ("C", "C2"):
        matrix, _ = feature_matrix(raw, 1e-12, model)
        causal &= np.isfinite(matrix).all(axis=1)
    targets = {}
    for venue, values in (("spot", logs), ("perp", logp)):
        for h in HORIZONS:
            y = (np.roll(values, -h) - values) * 1e4
            y[-h:] = np.nan
            targets[venue, h] = y
    scoreable = causal & old.trailing_complete(valid_quotes, 0, 30)
    if causal.shape != (n,):
        raise ValueError("Bad causal grid")
    return raw, targets, causal, scoreable


def feature_matrix(raw, depth_floor, model):
    if model not in MODELS or not np.isfinite(depth_floor) or depth_floor <= 0:
        raise ValueError("Invalid model or depth floor")
    depth = np.maximum(raw["depth"], depth_floor)
    arrays = [
        raw["spot_return"],
        raw["spread"][:, None],
        raw["queue"][:, None],
        np.log1p(raw["depth"])[:, None],
        raw["spot_flow"],
        np.log1p(raw["spot_total"]),
        raw["spot_signed"] / depth[:, None],
    ]
    names = [
        "spot_return_5s",
        "spot_return_30s",
        "spot_spread_bp",
        "spot_queue_imbalance",
        "spot_log_depth",
        "spot_flow_5s",
        "spot_flow_30s",
        "spot_log_volume_5s",
        "spot_log_volume_30s",
        "spot_pressure_depth_5s",
        "spot_pressure_depth_30s",
    ]
    delayed = model.endswith("2")
    label = model.rstrip("2")

    def available(key):
        return old.lag(raw[key], 2) if delayed else raw[key]

    if label != "S":
        arrays.append(available("perp_return"))
        names += ["perp_return_5s", "perp_return_30s"]
    if label in ("F", "L", "B", "C"):
        arrays.extend([available("perp_flow"), np.log1p(available("perp_total"))])
        names += [
            "perp_flow_5s",
            "perp_flow_30s",
            "perp_log_volume_5s",
            "perp_log_volume_30s",
        ]
    if label in ("L", "B", "C"):
        arrays.append(available("perp_signed") / depth[:, None])
        names += ["perp_pressure_depth_5s", "perp_pressure_depth_30s"]
    if label in ("B", "C"):
        arrays.append(available("premium")[:, None])
        names += ["past_only_premium_residual_bp"]
    if label == "C":
        arrays.append(available("premium")[:, None] * available("perp_flow"))
        names += ["premium_flow_5s", "premium_flow_30s"]
    return np.column_stack(arrays), names


@dataclass
class Fitted:
    name: str
    depth_floor: float
    lower: np.ndarray
    upper: np.ndarray
    estimator: object
    names: list

    def predict(self, raw, mask):
        matrix, names = feature_matrix(raw, self.depth_floor, self.name)
        if names != self.names:
            raise ValueError("Feature identity changed")
        return self.estimator.predict(np.clip(matrix[mask], self.lower, self.upper))

    def parameters(self):
        e = self.estimator
        return dict(
            model=self.name,
            feature_names=self.names,
            depth_floor=self.depth_floor,
            lower=self.lower.tolist(),
            upper=self.upper.tolist(),
            mean=e.mean.tolist(),
            scale=e.scale.tolist(),
            coefficients=e.coefficients.tolist(),
            intercept=e.intercept,
        )


def fit_model(name, raws, masks, ys):
    """Fit depth floor, clipping, scaling, regression on named training rows only."""
    depth = np.concatenate([raw["depth"][mask] for raw, mask in zip(raws, masks)])
    if len(depth) < 100 or not np.isfinite(depth).all():
        raise ValueError("Insufficient valid training history")
    floor = max(1e-12, float(np.quantile(depth, 0.01)))
    matrices = [
        feature_matrix(raw, floor, name)[0][mask] for raw, mask in zip(raws, masks)
    ]
    x, y = np.concatenate(matrices), np.concatenate([v[m] for v, m in zip(ys, masks)])
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite training inputs or labels")
    lower, upper = np.quantile(x, [0.005, 0.995], axis=0)
    return Fitted(
        name,
        floor,
        lower,
        upper,
        fit_ridge(np.clip(x, lower, upper), y, strength=0.01),
        feature_matrix(raws[0], floor, name)[1],
    )


def day_inference(values, exact=False):
    """Positive means improvement. Missing outcomes invalidate the inference."""
    if any(v is None for v in values):
        return dict(
            n_days=len(values),
            mean=None,
            p=1.0,
            ci95=None,
            incomplete=True,
            day_values=values,
        )
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Nonfinite daily outcomes")
    if exact:
        if len(x) > 16:
            raise ValueError("Exact enumeration limited to16 days")
        signs = (
            2
            * (
                (np.arange(2 ** len(x), dtype=np.uint32)[:, None] >> np.arange(len(x)))
                & 1
            ).astype(float)
            - 1
        )
        null = signs @ x / len(x)
        p = float(np.mean(null >= np.mean(x) - 1e-14))
        method = f"exact {2 ** len(x)} sign assignments"
    else:
        rng = np.random.default_rng(762)
        null = (rng.choice([-1.0, 1.0], size=(9999, len(x))) * x).mean(axis=1)
        p = float((1 + np.count_nonzero(null >= np.mean(x))) / 10000)
        method = "9999 Monte Carlo sign flips plus observed assignment"
    rng = np.random.default_rng(763)
    boot = x[rng.integers(0, len(x), size=(9999, len(x)))].mean(axis=1)
    return dict(
        n_days=len(x),
        mean=float(x.mean()),
        p=p,
        ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
        positive_days=int((x > 0).sum()),
        incomplete=False,
        method=method,
        min_leave_one_day_out_mean=float(np.min((x.sum() - x) / (len(x) - 1)))
        if len(x) > 1
        else None,
        day_values=x.tolist(),
    )


def claim_names():
    names = [f"predict_{a}_vs_{b}_{h}s" for a, b in CONTRASTS for h in HORIZONS]
    names += [
        f"profit_C_{h}s_{policy}"
        for h in HORIZONS
        for policy in ("fixed", "hysteresis")
    ]
    names += [f"policy_hysteresis_vs_fixed_{h}s" for h in HORIZONS]
    return names


def cumulative_claims(stage_claims, phase, development_report=None):
    if hd.digest(PRIOR) != PRIOR_SHA:
        raise ValueError("Prior historical claim ledger changed")
    previous = json.loads(PRIOR.read_text())["cross_version_claims"]
    all_claims = {
        f"prior::{key}": {"p": item["raw_p"], "status": "completed"}
        for key, item in previous.items()
    }
    for stage in ("development", "replication"):
        for key in claim_names():
            all_claims[f"{stage}::{key}"] = dict(p=1.0, status="reserved_not_run")
    if development_report:
        prior_stage = json.loads(Path(development_report).read_text())
        if prior_stage["phase"] != "development" or set(prior_stage["claims"]) != set(
            claim_names()
        ):
            raise ValueError("Wrong development report")
        for key, item in prior_stage["claims"].items():
            all_claims[f"development::{key}"] = dict(p=item["p"], status="completed")
    for key, item in stage_claims.items():
        all_claims[f"{phase}::{key}"] = dict(p=item["p"], status="completed")
    if len(all_claims) != 108:
        raise ValueError("Cumulative trial count changed")
    adjusted = old.holm({key: x["p"] for key, x in all_claims.items()})
    for key, item in all_claims.items():
        item["holm_p_108"] = adjusted[key]
    return all_claims


def validate_replication_release(development_report):
    """Bind configuration and prior results before opening any reserved value."""
    if not development_report:
        raise ValueError("Replication requires saved development report")
    ed.authorize_day(ed.REPLICATION_DATES[0])
    release = json.loads(ed.RELEASE.read_text())
    path = Path(development_report).resolve()
    expected_path = (hd.ROOT / release["development_report"]).resolve()
    if path != expected_path or hd.digest(path) != release["development_report_sha256"]:
        raise ValueError("Development report differs from frozen release")
    report = json.loads(path.read_text())
    if report.get("phase") != "development" or set(report.get("claims", {})) != set(
        claim_names()
    ):
        raise ValueError("Wrong development report identity or claim set")
    current = {name: hd.digest(hd.ROOT / name) for name in SOURCE_NAMES}
    if report.get("code_sha256") != current or release.get("code_sha256") != current:
        raise ValueError(
            "Replication code differs from completed development implementation"
        )
    return report


def run_stage(phase, development_report=None):
    hd.verify_plan()
    if phase == "replication":
        validate_replication_release(development_report)
    splits = phase_folds(phase)
    dates = sorted({d for train, valid in splits for d in train + valid})
    # load_day checks frozen release hashes before any replication values are read.
    data = {day: ed.load_day(day) for day in dates}
    built = {day: raw_features(d) for day, d in data.items()}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = hd.ROOT / ".runtime" / f"extension-{phase}-{stamp}"
    out.mkdir()
    report = dict(
        protocol="D022",
        phase=phase,
        created_utc=stamp,
        holdout_value_reads=0,
        live_plan_sha256=hd.PLAN_SHA,
        code_sha256={name: hd.digest(hd.ROOT / name) for name in SOURCE_NAMES},
        data_manifest_sha256=hd.digest(ed.DATA / f"{phase}-download-manifest.json"),
        data_quality_sha256=hd.digest(ed.DATA / f"{phase}-quality-report.json"),
        folds=[
            dict(fold=i, train=train, validation=valid)
            for i, (train, valid) in enumerate(splits, 1)
        ],
        models=[],
        predictions=[],
        economics=[],
        claims={},
        mechanism_diagnostic=[],
        mechanism_groups=[],
        selection=dict(
            predictive_claims=14,
            economic_claims=6,
            stage_claims=20,
            registered_cumulative_claims=108,
            economic_cells_this_stage=8,
            economic_cells_cumulative=136,
        ),
        limits="Exploratory older dates; conditional public-quote FOK replay; historical Bybit block flags unavailable; calendar sampling",
    )
    if development_report:
        report["development_report_sha256"] = hd.digest(development_report)
        report["release_manifest_sha256"] = hd.digest(
            hd.ROOT / ".runtime/extension-replication-release.json"
        )
    pooled = {
        (venue, model, h): []
        for venue in ("spot", "perp")
        for model in MODELS
        for h in HORIZONS
    }
    targets = {(venue, h): [] for venue in ("spot", "perp") for h in HORIZONS}
    claim_days = {key: [] for key in claim_names()}
    costs_list = (ex.BASE, ex.HARSH)
    net_labels = {
        (day, h, costs.name): ex.executable_labels(data[day], h, costs)
        for day in dates
        for h in HORIZONS
        for costs in costs_list
    }
    with gzip.open(out / "execution-ledger.jsonl.gz", "wt") as ledger:
        for fold, (training, validation) in enumerate(splits, 1):
            raw_train = [built[d][0] for d in training]
            masks = [built[d][3] for d in training]
            fitted = {}
            for venue in ("spot", "perp"):
                for name in MODELS:
                    for h in HORIZONS:
                        fitted[venue, name, h] = fit_model(
                            name,
                            raw_train,
                            masks,
                            [built[d][1][venue, h] for d in training],
                        )
                        report["models"].append(
                            dict(
                                fold=fold,
                                target=venue,
                                horizon=h,
                                **fitted[venue, name, h].parameters(),
                            )
                        )
            net_models = {}
            for h in HORIZONS:
                for costs in costs_list:
                    net_masks = [
                        built[d][2] & net_labels[d, h, costs.name][1] for d in training
                    ]
                    net_models[h, costs.name] = fit_model(
                        "C",
                        raw_train,
                        net_masks,
                        [net_labels[d, h, costs.name][0] for d in training],
                    )
                    report["models"].append(
                        dict(
                            fold=fold,
                            target="executable_net",
                            scenario=costs.name,
                            horizon=h,
                            **net_models[h, costs.name].parameters(),
                        )
                    )
            print(
                f"Fitted {phase} fold{fold}; train {len(training)} sampled days",
                flush=True,
            )
            for day in validation:
                raw, ys, causal, scoreable = built[day]
                pred = {}
                for venue in ("spot", "perp"):
                    for h in HORIZONS:
                        targets[venue, h].append(ys[venue, h][scoreable])
                        for name in MODELS:
                            prediction = np.full(len(causal), np.nan)
                            prediction[causal] = fitted[venue, name, h].predict(
                                raw, causal
                            )
                            pred[venue, name, h] = prediction
                            pooled[venue, name, h].append(prediction[scoreable])
                            row = dict(
                                date=day,
                                fold=fold,
                                model=name,
                                horizon=h,
                                venue=venue,
                                **metrics(
                                    ys[venue, h][scoreable], prediction[scoreable]
                                ),
                            )
                            report[
                                "predictions"
                                if venue == "spot"
                                else "mechanism_diagnostic"
                            ].append(row)
                # Descriptive, prespecified sign groups: never strategy selection.
                for premium_positive in (False, True):
                    for flow_positive in (False, True):
                        group = (
                            scoreable
                            & ((raw["premium"] > 0) == premium_positive)
                            & ((raw["perp_flow"][:, 0] > 0) == flow_positive)
                        )
                        for h in HORIZONS:
                            report["mechanism_groups"].append(
                                dict(
                                    date=day,
                                    fold=fold,
                                    horizon=h,
                                    premium_positive=premium_positive,
                                    perp_5s_flow_positive=flow_positive,
                                    n=int(group.sum()),
                                    spot_mean_bp=float(ys["spot", h][group].mean())
                                    if group.any()
                                    else None,
                                    perp_mean_bp=float(ys["perp", h][group].mean())
                                    if group.any()
                                    else None,
                                    premium_change_mean_bp=float(
                                        (
                                            ys["perp", h][group] - ys["spot", h][group]
                                        ).mean()
                                    )
                                    if group.any()
                                    else None,
                                )
                            )
                for a, b in CONTRASTS:
                    for h in HORIZONS:
                        y = ys["spot", h][scoreable]
                        delta = np.mean(
                            (y - pred["spot", b, h][scoreable]) ** 2
                            - (y - pred["spot", a, h][scoreable]) ** 2
                        )
                        claim_days[f"predict_{a}_vs_{b}_{h}s"].append(float(delta))
                daily_economics = {}
                for h in HORIZONS:
                    for costs in costs_list:
                        expected_net = np.full(len(causal), np.nan)
                        expected_net[causal] = net_models[h, costs.name].predict(
                            raw, causal
                        )
                        for policy in ("fixed", "hysteresis"):
                            summary, records = ex.simulate(
                                data[day],
                                expected_net,
                                pred["spot", "C", h],
                                h,
                                policy=policy,
                                costs=costs,
                                initial_cash=200.0,
                            )
                            meta = dict(
                                date=day,
                                fold=fold,
                                horizon=h,
                                policy=policy,
                                scenario=costs.name,
                            )
                            report["economics"].append({**meta, **summary})
                            daily_economics[h, policy, costs.name] = summary
                            for kind, entries in records.items():
                                for entry in entries:
                                    ledger.write(
                                        json.dumps(
                                            dict(**meta, kind=kind, record=entry),
                                            allow_nan=False,
                                        )
                                        + "\n"
                                    )
                    for policy in ("fixed", "hysteresis"):
                        value = daily_economics[h, policy, ex.BASE.name]["net"]
                        claim_days[f"profit_C_{h}s_{policy}"].append(value)
                    fixed = daily_economics[h, "fixed", ex.BASE.name]["net"]
                    hysteresis = daily_economics[h, "hysteresis", ex.BASE.name]["net"]
                    claim_days[f"policy_hysteresis_vs_fixed_{h}s"].append(
                        None
                        if fixed is None or hysteresis is None
                        else hysteresis - fixed
                    )
                print(
                    f"Evaluated {phase} {day}: {scoreable.sum()} common forecast rows",
                    flush=True,
                )
    report["aggregate"] = []
    report["fold_metrics"] = []
    for venue in ("spot", "perp"):
        for h in HORIZONS:
            y = np.concatenate(targets[venue, h])
            for name in (*MODELS, "zero"):
                predictions = (
                    np.concatenate(pooled[venue, name, h])
                    if name != "zero"
                    else np.zeros(len(y))
                )
                report["aggregate"].append(
                    dict(venue=venue, model=name, horizon=h, **metrics(y, predictions))
                )
                for fold in range(1, len(splits) + 1):
                    yf = np.concatenate(targets[venue, h][(fold - 1) * 6 : fold * 6])
                    pf = (
                        np.concatenate(
                            pooled[venue, name, h][(fold - 1) * 6 : fold * 6]
                        )
                        if name != "zero"
                        else np.zeros(len(yf))
                    )
                    report["fold_metrics"].append(
                        dict(
                            fold=fold,
                            venue=venue,
                            model=name,
                            horizon=h,
                            **metrics(yf, pf),
                        )
                    )
    report["claims"] = {
        key: day_inference(values, exact=phase == "replication")
        for key, values in claim_days.items()
    }
    report["cumulative_claims"] = cumulative_claims(
        report["claims"], phase, development_report
    )
    for key, item in report["claims"].items():
        item["holm_p_108"] = report["cumulative_claims"][f"{phase}::{key}"][
            "holm_p_108"
        ]
    report["ledger_sha256"] = hd.digest(out / "execution-ledger.jsonl.gz")
    hd.atomic_json(out / "report.json", report)
    hd.atomic_json(
        ed.DATA / f"{phase}-latest-result.json", dict(report=str(out / "report.json"))
    )
    print(f"COMPLETE {out}", flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["development", "replication"])
    parser.add_argument("--development-report", type=Path)
    args = parser.parse_args()
    run_stage(args.phase, args.development_report)
