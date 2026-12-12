"""Receive-time strategy experiments; importing this module never reads live data.

Install optional dependencies with ``python -m pip install '.[research]'``.

Safe demonstration (invented data only)::

    python research.py demo --output .runtime/strategy-demo

Real development, AFTER agreeing/committing a fixed collection window::

    python research.py plan --run-id RUN --start 2026-12-01T00:40:00Z \
        --end 2026-12-04T00:40:00Z --output .runtime/research-plan.json
    python research.py develop --data data --plan .runtime/research-plan.json \
        --output .runtime/development

The last 20% by elapsed time is reserved. There is deliberately no holdout
evaluation command. Outputs cannot overwrite an earlier experiment directory.
Predictions are mid-price returns, not executable trades or profit estimates.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import collector as c

SECOND = 1_000_000
HORIZONS = (5, 30)
LOOKBACK = 30
QUOTE_MAX_AGE = 2 * SECOND
RIDGE_STRENGTH = 0.01
MODELS = {
    "zero": (),
    "momentum": ("spot_return_5s", "spot_return_30s"),
    "spot_pressure": ("spot_return_5s", "spot_return_30s", "spot_spread_bp",
                      "spot_queue_imbalance", "spot_flow_5s", "spot_flow_30s"),
}
MODELS["perp_flow"] = MODELS["spot_pressure"] + ("perp_flow_5s", "perp_flow_30s")
MODELS["perp_delayed_2s"] = MODELS["spot_pressure"] + ("perp_delayed_5s", "perp_delayed_30s")


@dataclass(frozen=True)
class Plan:
    """Fixed, half-open time window [start_us, end_us), for exactly one run."""
    run_id: str
    start_us: int
    end_us: int
    synthetic: bool = False

    def __post_init__(self):
        if not self.run_id or Path(self.run_id).name != self.run_id or self.run_id in (".", ".."):
            raise ValueError("run_id must be a single directory name")
        if any(type(v) is not int or v < 0 or v % SECOND for v in (self.start_us, self.end_us)):
            raise ValueError("window endpoints must be nonnegative whole-second microseconds")
        if self.end_us - self.start_us < 600 * SECOND:
            raise ValueError("need at least ten minutes for the demonstration folds")
        if type(self.synthetic) is not bool:
            raise ValueError("synthetic must be a boolean")
        if not self.synthetic and self.end_us - self.start_us < 72 * 3600 * SECOND:
            raise ValueError("real research window must span at least 72 hours; coverage is audited separately")

    @property
    def development_end_us(self):
        # Floor to a whole second: reserve AT LEAST the final 20% by elapsed time.
        seconds = (self.end_us - self.start_us) // SECOND
        return self.start_us + (seconds * 4 // 5) * SECOND


def save_json(path, value):
    """Exclusive create prevents silently replacing a plan or a prior result."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8") as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")


def read_plan(path):
    return Plan(**json.loads(Path(path).read_text()))


def quote_grid(rows, grid):
    """Last received quote at or before t. Invalid updates invalidate, not vanish.

    Equal receipt times with different quotes have no stored total ordering;
    invalidate that timestamp rather than choosing an arbitrary file order.
    Older exchange updates invalidate the state until a fresh valid update.
    Repeated snapshots refresh receipt age (including unchanged Bybit snapshots).
    """
    rows = sorted(rows, key=lambda r: r["ts_local"])
    times, values = [], []
    previous = None
    for row in rows:
        fields = [row[k] for k in ("bid_px", "ask_px", "bid_qty", "ask_qty")]
        bid, ask, bq, aq = fields
        valid = (row["quote_status"] == "normal" and row["id_status"] != "older" and np.isfinite(fields).all()
                 and 0 < bid < ask and min(bq, aq) > 0)
        value = fields if valid else [np.nan] * 4
        signature = tuple(fields)
        if times and times[-1] == row["ts_local"]:
            if signature != previous or not valid:
                values[-1] = [np.nan] * 4
        else:
            times.append(row["ts_local"])
            values.append(value)
        previous = signature
    result = np.full((len(grid), 4), np.nan)
    if times:
        index = np.searchsorted(times, grid, side="right") - 1
        good = (index >= 0) & (grid - np.asarray(times)[np.maximum(index, 0)] <= QUOTE_MAX_AGE)
        result[good] = np.asarray(values)[index[good]]
    return result


def trade_flow(rows, grid, window_s, delay_s=0):
    """BTC-volume imbalance over (t-window, t], with first-receipt deduplication.

    Maker=true means the passive side bought: the aggressive side SOLD.
    An additional delay moves a trade's availability later, never earlier.
    """
    if (type(window_s) is not int or window_s <= 0 or type(delay_s) is not int or delay_s < 0):
        raise ValueError("window must be positive and delay nonnegative, in whole seconds")
    seen, times, signed, volumes = {}, [], [], []
    for row in sorted(rows, key=lambda r: r["ts_local"]):
        ident = row.get("agg_id", row.get("trade_id"))
        if ident is None:
            raise ValueError("trade ID missing")
        signature = (row["qty"], row["is_buyer_maker"], row.get("price"), row.get("is_block_trade", False))
        if ident in seen:
            if seen[ident] != signature:
                raise ValueError("conflicting records share a trade ID")
            continue
        seen[ident] = signature
        if row.get("is_block_trade", False):
            continue
        qty = row["qty"]
        if not np.isfinite(qty) or qty <= 0 or type(row["is_buyer_maker"]) is not bool:
            raise ValueError("invalid trade size or maker flag")
        times.append(row["ts_local"] + delay_s * SECOND)
        volumes.append(qty)
        signed.append(-qty if row["is_buyer_maker"] else qty)
    right = np.searchsorted(times, grid, side="right")
    left = np.searchsorted(times, grid - window_s * SECOND, side="right")
    signed_sum = np.r_[0.0, np.cumsum(signed)]
    total_sum = np.r_[0.0, np.cumsum(volumes)]
    total = total_sum[right] - total_sum[left]
    net = signed_sum[right] - signed_sum[left]
    return np.divide(net, total, out=np.zeros(len(grid)), where=total > 0)


def trailing_all(good, seconds):
    """Require every one-second point in [t-seconds, t]; no bridging gaps."""
    bad = np.r_[0, np.cumsum(~np.asarray(good, dtype=bool))]
    end = np.arange(len(good)) + 1
    start = np.maximum(0, end - seconds - 1)
    return (end > seconds) & (bad[end] == bad[start])


def build_grid(streams, start_us, end_us, healthy=None):
    """Build features and both labels on [start,end), all times in microseconds.

    `healthy` describes capture quality, not a model input. In real research the
    loader supplies it from connection logs. None is allowed for unit fixtures.
    Returned rows include invalid points; `eligible` exposes all exclusions.
    """
    required = {f.name for f in c.BYBIT_FEEDS}
    if set(streams) != required:
        raise ValueError("research v1 requires Binance spot and Bybit perpetual, exactly four feeds")
    for feed in c.BYBIT_FEEDS:
        if any((r["venue"], r["stream"], r["symbol"]) != (feed.venue, feed.stream, c.SYMBOL)
               for r in streams[feed.name]):
            raise ValueError("incorrect feed identity")
    grid = np.arange(start_us, end_us, SECOND, dtype=np.int64)
    if not len(grid):
        raise ValueError("empty grid")
    healthy = np.ones(len(grid), dtype=bool) if healthy is None else np.asarray(healthy, dtype=bool)
    if healthy.shape != grid.shape:
        raise ValueError("capture quality mask does not match the grid")
    sq = quote_grid(streams[c.BYBIT_FEEDS[0].name], grid)
    pq_ = quote_grid(streams[c.BYBIT_FEEDS[2].name], grid)
    mid = (sq[:, 0] + sq[:, 1]) / 2
    spot_good = np.isfinite(sq).all(axis=1) & healthy
    both_good = spot_good & np.isfinite(pq_).all(axis=1)
    out = {"ts_local": grid, "spot_mid": mid}
    for window in HORIZONS:
        ret = np.full(len(grid), np.nan)
        ret[window:] = 10000 * np.log(mid[window:] / mid[:-window])
        ret[~trailing_all(spot_good, window)] = np.nan
        out[f"spot_return_{window}s"] = ret
        out[f"spot_flow_{window}s"] = trade_flow(streams[c.BYBIT_FEEDS[1].name], grid, window)
        out[f"perp_flow_{window}s"] = trade_flow(streams[c.BYBIT_FEEDS[3].name], grid, window)
        out[f"perp_delayed_{window}s"] = trade_flow(streams[c.BYBIT_FEEDS[3].name], grid, window, 2)
        label = np.full(len(grid), np.nan)
        label[:-window] = 10000 * np.log(mid[window:] / mid[:-window])
        valid = np.zeros(len(grid), dtype=bool)
        valid[:-window] = trailing_all(spot_good, window)[window:]
        label[~valid] = np.nan
        out[f"y_{window}s"] = label
    out["spot_spread_bp"] = 10000 * (sq[:, 1] - sq[:, 0]) / mid
    out["spot_queue_imbalance"] = (sq[:, 2] - sq[:, 3]) / (sq[:, 2] + sq[:, 3])
    # 32 seconds includes the extra delay for the robustness comparison.
    out["feature_valid"] = trailing_all(both_good, LOOKBACK + 2)
    columns = sorted(set().union(*MODELS.values())) + ["y_5s", "y_30s"]
    out["eligible"] = out["feature_valid"] & np.isfinite(np.column_stack([out[k] for k in columns])).all(axis=1)
    return pa.table(out)


def connection_quality(events, grid, feeds):
    """Conservative known-gap mask, including the silence BEFORE retry detection.

    Intervals are marked from last valid receipt through recovery. This is
    retrospective data-quality exclusion, never an input feature. No message
    at all is not proof of zero trading; startup must have first_valid evidence.
    """
    good = np.ones(len(grid), dtype=bool)
    for feed in feeds:
        relevant = [e for e in events if e.get("feed") == feed.name]
        first = [e["first_local"] for e in relevant if e["event"] == "first_valid"]
        if not first:
            return np.zeros(len(grid), dtype=bool)
        good &= grid >= min(first)
        retries = [e for e in relevant if e["event"] == "retry"]
        for event in retries:
            start = event.get("last_valid_local")
            start = event["ts_local"] if start is None else start
            following = [e["first_local"] for e in relevant if e["event"] == "first_valid"
                         and e["connection_id"] > event["connection_id"]]
            end = min(following) if following else int(grid[-1]) + SECOND
            # A subsecond disconnect must invalidate the next grid cell too.
            good &= ~((grid >= start) & (grid < end + SECOND))
    return good


class DevelopmentCapture:
    """Read 15-minute chunks; avoid loading 72 hours of raw ticks into RAM.

    Uses Parquet statistics to exclude parts outside development; filters a part
    that straddles the boundary before conversion to Python. Such a file may be
    decoded by Arrow but holdout rows never enter features or models. Metadata
    and health may be inspected for completeness, never holdout prices/results.
    Trade-ID deduplication state grows with unique trades in the selected window;
    this is not a constant-memory engine. Full-window performance is unmeasured.
    """
    def __init__(self, root, plan):
        self.root, self.plan = Path(root), plan
        run = self.root / "runs" / plan.run_id
        config = json.loads((run / "config.json").read_text())
        identities = {(f["venue"], f["stream"]) for f in config["feeds"]}
        if identities != {(f.venue, f.stream) for f in c.BYBIT_FEEDS} or len(config["feeds"]) != 4:
            raise ValueError("selected run does not have the required four research feeds")
        health = json.loads((run / "health.json").read_text())
        for feed in c.BYBIT_FEEDS:
            stats = health["streams"][feed.name]
            if stats.get("local_clock_backsteps", 0) or stats.get("rejected", 0):
                raise ValueError("clock backsteps/rejected frames require explicit quality review before research")
            if (stats.get("last_written_local") or 0) < plan.development_end_us:
                raise ValueError("development window not yet fully persisted on all four feeds")
        self.events = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines() if line.strip()]
        self.parts = {f.name: [] for f in c.BYBIT_FEEDS}
        self.used_parts = set()
        for feed in c.BYBIT_FEEDS:
            reconciled_rows = 0
            written_until = health["streams"][feed.name]["last_written_local"]
            folder = self.root / "raw" / feed.venue / c.SYMBOL / feed.stream
            for path in sorted(folder.rglob("*.parquet")):
                part = pq.ParquetFile(path)
                if not part.schema_arrow.equals(c.SCHEMAS[feed.stream]):
                    raise ValueError(f"unexpected schema: {path}")
                run_stats = [part.metadata.row_group(i).column(part.schema_arrow.get_field_index("run_id")).statistics
                             for i in range(part.metadata.num_row_groups)]
                if not run_stats or any(s is None or not s.has_min_max or s.min != s.max for s in run_stats):
                    raise ValueError(f"missing or mixed run identities: {path}")
                if {s.min for s in run_stats} != {plan.run_id}:
                    continue
                stats = [part.metadata.row_group(i).column(part.schema_arrow.get_field_index("ts_local")).statistics
                         for i in range(part.metadata.num_row_groups)]
                if not stats or any(s is None or not s.has_min_max for s in stats):
                    raise ValueError(f"missing receive-time statistics: {path}")
                low, high = min(s.min for s in stats), max(s.max for s in stats)
                if high <= written_until:
                    reconciled_rows += part.metadata.num_rows
                if low < plan.development_end_us and high >= plan.start_us:
                    self.parts[feed.name].append((low, high, path))
            if reconciled_rows != health["streams"][feed.name]["written"]:
                raise ValueError(f"persisted row count mismatch for {feed.name}; audit missing/duplicate files or retry snapshot")

    def streams(self, start, end):
        streams = {}
        for feed in c.BYBIT_FEEDS:
            rows = []
            for low, high, path in self.parts[feed.name]:
                if low >= end or high < start:
                    continue
                table = pq.ParquetFile(path).read()
                mask = pc.and_(pc.equal(table["run_id"], self.plan.run_id),
                               pc.and_(pc.greater_equal(table["ts_local"], start), pc.less(table["ts_local"], end)))
                selected = table.filter(mask).to_pylist()
                if selected:
                    self.used_parts.add(path)
                    rows.extend(selected)
            streams[feed.name] = rows
        return streams

    def build(self, chunk_seconds=900):
        if type(chunk_seconds) is not int or chunk_seconds < 60:
            raise ValueError("chunk_seconds must be at least 60")
        chunks = []
        # Carry first-receipt identities across chunk boundaries. Padding alone
        # cannot catch a replay of a trade originally seen hours earlier.
        seen_trades = {f.name: {} for f in (c.BYBIT_FEEDS[1], c.BYBIT_FEEDS[3])}
        for start in range(self.plan.start_us, self.plan.development_end_us, chunk_seconds * SECOND):
            stop = min(start + chunk_seconds * SECOND, self.plan.development_end_us)
            # Padding supports history and targets, always clipped to development.
            low = max(self.plan.start_us, start - (LOOKBACK + 2 + 3) * SECOND)
            high = min(self.plan.development_end_us, stop + max(HORIZONS) * SECOND)
            streams = self.streams(low, high)
            for feed in (c.BYBIT_FEEDS[1], c.BYBIT_FEEDS[3]):
                kept = []
                seen = seen_trades[feed.name]
                for row in sorted(streams[feed.name], key=lambda r: r["ts_local"]):
                    ident = row.get("agg_id", row.get("trade_id"))
                    signature = (row["qty"], row["is_buyer_maker"], row["price"], row.get("is_block_trade", False))
                    if ident in seen and seen[ident][1] != signature:
                        raise ValueError("conflicting records share a trade ID across chunks")
                    seen.setdefault(ident, (row["ts_local"], signature))
                    if row["ts_local"] == seen[ident][0]:
                        kept.append(row)
                streams[feed.name] = kept
            grid = np.arange(low, high, SECOND, dtype=np.int64)
            quality = connection_quality(self.events, grid, c.BYBIT_FEEDS)
            # Agg-trade ID jumps indicate a possibly incomplete trailing window.
            previous = low
            for row in sorted(streams[c.BYBIT_FEEDS[1].name], key=lambda r: r["ts_local"]):
                if row.get("missing_agg_ids", 0):
                    quality &= ~((grid >= previous) & (grid <= row["ts_local"] + SECOND))
                previous = row["ts_local"]
            table = build_grid(streams, low, high, quality)
            chunks.append(table.filter(pc.and_(pc.greater_equal(table["ts_local"], start),
                                               pc.less(table["ts_local"], stop))))
        return pa.concat_tables(chunks)


@dataclass
class Ridge:
    mean: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    intercept: float

    def predict(self, features):
        features = np.asarray(features, dtype=float)
        if features.ndim != 2 or features.shape[1] != len(self.mean) or not np.isfinite(features).all():
            raise ValueError("invalid prediction matrix")
        return self.intercept + ((features - self.mean) / self.scale) @ self.coefficients


def fit_ridge(features, target, strength=RIDGE_STRENGTH):
    """Fit ONLY on training rows. Constant columns safely become zero after scaling."""
    x, y = np.asarray(features, dtype=float), np.asarray(target, dtype=float)
    if (x.ndim != 2 or y.ndim != 1 or len(x) != len(y) or len(y) < 2
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or not np.isfinite(strength) or strength <= 0):
        raise ValueError("ridge needs finite training arrays and a positive penalty")
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-12] = 1.0
    z = (x - mean) / scale
    intercept = float(y.mean())
    coefficients = np.linalg.solve(z.T @ z / len(y) + strength * np.eye(x.shape[1]),
                                   z.T @ (y - intercept) / len(y))
    return Ridge(mean, scale, coefficients, intercept)


def metrics(target, prediction):
    y, pred = np.asarray(target), np.asarray(prediction)
    if y.ndim != 1 or y.shape != pred.shape or not len(y) or not np.isfinite([y, pred]).all():
        raise ValueError("metrics need matching nonempty finite vectors")
    squared = float(np.sum((y - pred) ** 2))
    baseline = float(np.sum(y ** 2))
    ic = float(np.corrcoef(y, pred)[0, 1]) if len(y) > 1 and np.std(y) > 0 and np.std(pred) > 0 else None
    directions = {}
    for theta in (0.5, 1.0, 2.0, 5.0):
        mask = np.abs(y) > theta
        directions[str(theta)] = {"n": int(mask.sum()), "accuracy":
                                 float(np.mean(np.sign(y[mask]) == np.sign(pred[mask]))) if mask.any() else None}
    return {"n": len(y), "r2_zero": 1 - squared / baseline if baseline else None,
            "pearson_ic": ic, "rmse_bp": float(np.sqrt(squared / len(y))),
            "zero_label_fraction": float(np.mean(y == 0)), "directional": directions}


def walk_forward(table, plan):
    """Three expanding folds; identical timestamps for every model and horizon.

    A common 30-second purge ensures every training label ends strictly before
    validation starts. Later folds may train on earlier validation periods.
    Predictions made before that training remain genuinely out of sample.
    """
    ts_all = table["ts_local"].to_numpy()
    if (len(ts_all) < 2 or np.any(np.diff(ts_all) != SECOND) or ts_all[0] < plan.start_us
            or ts_all[-1] >= plan.development_end_us):
        raise ValueError("expected a regular development-only one-second grid")
    eligible = table["eligible"].to_numpy()
    data = table.filter(pa.array(eligible))
    ts = data["ts_local"].to_numpy()
    nseconds = (plan.development_end_us - plan.start_us) // SECOND
    boundaries = [plan.start_us + (nseconds * k // 6) * SECOND for k in (3, 4, 5, 6)]
    predictions, records = [], []
    for fold, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:]), 1):
        train = ts + max(HORIZONS) * SECOND < start
        valid = (ts >= start) & (ts < end)
        if train.sum() < 30 or valid.sum() < 10:
            raise ValueError(f"fold {fold}: insufficient clean training/validation rows")
        for horizon in HORIZONS:
            target = data[f"y_{horizon}s"].to_numpy()
            for name, fields in MODELS.items():
                if fields:
                    features = np.column_stack([data[f].to_numpy() for f in fields])
                    model = fit_ridge(features[train], target[train])
                    pred = model.predict(features[valid])
                    parameters = {"features": list(fields), "mean": model.mean.tolist(),
                                  "scale": model.scale.tolist(), "coefficients": model.coefficients.tolist(),
                                  "intercept": model.intercept}
                else:
                    pred, parameters = np.zeros(valid.sum()), {}
                records.append({"fold": fold, "horizon_s": horizon, "model": name,
                                "train_n": int(train.sum()), "train_label_end_max_us": int(ts[train][-1] + max(HORIZONS)*SECOND),
                                "validation_start_us": start, "validation_end_us": end,
                                "metrics": metrics(target[valid], pred), "parameters": parameters})
                predictions.append(pa.table({"ts_local": ts[valid], "fold": np.full(valid.sum(), fold),
                                             "horizon_s": np.full(valid.sum(), horizon),
                                             "model": [name] * int(valid.sum()),
                                             "actual_bp": target[valid], "prediction_bp": pred}))
    predictions = pa.concat_tables(predictions)
    aggregate, days, spaced = [], [], []
    support = {}
    for horizon in HORIZONS:
        for name in MODELS:
            mask = pc.and_(pc.equal(predictions["horizon_s"], horizon), pc.equal(predictions["model"], name))
            rows = predictions.filter(mask)
            times = rows["ts_local"].to_numpy()
            y, p = rows["actual_bp"].to_numpy(), rows["prediction_bp"].to_numpy()
            aggregate.append({"horizon_s": horizon, "model": name, **metrics(y, p)})
            sample = (times // SECOND) % 30 == 0
            spaced.append({"horizon_s": horizon, "model": name,
                           "metrics": metrics(y[sample], p[sample]) if sample.any() else None})
            for day in np.unique(times // (86400 * SECOND)):
                select = times // (86400 * SECOND) == day
                days.append({"utc_day": datetime.fromtimestamp(int(day)*86400, timezone.utc).date().isoformat(),
                             "horizon_s": horizon, "model": name, **metrics(y[select], p[select])})
        by_model = {r["model"]: r for r in aggregate if r["horizon_s"] == horizon}
        wins = sum(next(r["metrics"]["rmse_bp"] for r in records if r["horizon_s"] == horizon and r["fold"] == f and r["model"] == "perp_flow")
                   < next(r["metrics"]["rmse_bp"] for r in records if r["horizon_s"] == horizon and r["fold"] == f and r["model"] == "spot_pressure")
                   for f in (1, 2, 3))
        support[str(horizon)] = {"improved_folds": wins, "passes_provisional_rule": bool(
            wins >= 2 and by_model["perp_flow"]["rmse_bp"] < by_model["spot_pressure"]["rmse_bp"])}
    return {"data_kind": "SYNTHETIC FIXTURE — not market evidence" if plan.synthetic else "REAL DEVELOPMENT ONLY",
            "plan": asdict(plan), "development_end_us": plan.development_end_us,
            "grid_rows": len(table), "eligible_rows": int(eligible.sum()),
            "excluded_rows": int((~eligible).sum()), "ridge_strength": RIDGE_STRENGTH,
            "folds": records, "aggregate": aggregate, "by_utc_day": days,
            "nonoverlapping_diagnostic": spaced, "provisional_support": support,
            "limitations": "No holdout evaluation, profit estimate or statistical-significance claim."}, predictions


def run_development(data, plan, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError("choose a new output directory to preserve earlier experiments")
    capture = DevelopmentCapture(data, plan)
    table = capture.build()
    report, predictions = walk_forward(table, plan)
    output.mkdir(parents=True)
    pq.write_table(table, output / "development_grid.parquet", compression="zstd")
    pq.write_table(predictions, output / "development_predictions.parquet", compression="zstd")
    report["research_source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report["versions"] = {name: version(name) for name in ("numpy", "pyarrow")}
    report["exclusions"] = {
        "invalid_feature_history": int(np.sum(~table["feature_valid"].to_numpy())),
        "invalid_5s_target": int(np.sum(~np.isfinite(table["y_5s"].to_numpy()))),
        "invalid_30s_target": int(np.sum(~np.isfinite(table["y_30s"].to_numpy()))),
        "note": "Counts overlap; the eligible flag defines the common comparison cohort.",
    }
    report["input_parts"] = [{"path": str(p.resolve()), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                             for p in sorted(capture.used_parts)]
    save_json(output / "report.json", report)
    return report


def parse_time(value):
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None or stamp.microsecond:
        raise ValueError("use a timezone-aware whole-second timestamp, e.g. 2026-12-01T00:40:00Z")
    return int(stamp.timestamp()) * SECOND


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="invented saved Parquet only; never reads data/")
    demo.add_argument("--output", type=Path, required=True)
    plan_cmd = sub.add_parser("plan", help="create an exclusive, fixed 72h+ research-window plan")
    plan_cmd.add_argument("--run-id", required=True)
    plan_cmd.add_argument("--start", required=True)
    plan_cmd.add_argument("--end", required=True)
    plan_cmd.add_argument("--output", type=Path, required=True)
    develop = sub.add_parser("develop", help="compare development data only, with a saved plan")
    develop.add_argument("--data", type=Path, required=True)
    develop.add_argument("--plan", type=Path, required=True)
    develop.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "plan":
        plan = Plan(args.run_id, parse_time(args.start), parse_time(args.end))
        save_json(args.output, asdict(plan))
        print(f"Plan saved. Development stops at {plan.development_end_us}; last 20% reserved.")
        return
    if args.command == "demo":
        from research_example import make_example
        if args.output.exists():
            raise FileExistsError("choose a new demonstration directory")
        plan = make_example(args.output / "invented_capture")
        report = run_development(args.output / "invented_capture", plan, args.output / "results")
    else:
        report = run_development(args.data, read_plan(args.plan), args.output)
    print(report["data_kind"])
    print(f"Eligible grid points: {report['eligible_rows']:,} / {report['grid_rows']:,}")
    for row in report["aggregate"]:
        print(f"{row['horizon_s']:2d}s {row['model']:18} RMSE={row['rmse_bp']:.4f} bp R2_zero={row['r2_zero']}")
    print(report["limitations"])


if __name__ == "__main__":
    main()
