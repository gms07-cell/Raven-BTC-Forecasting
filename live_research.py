"""D027 reviewed live H1–H4 preparation and separate development-only fitting.

No import-time reads, holdout evaluator, collector restart, or parameter search.
The frozen research/audit implementations remain unchanged. Preparation uses
their feature definitions, but enforces whole-file holdout guards on every read.
"""

from __future__ import annotations

import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import collector as c
import live_quality as q
import research as r

SOURCES = ("collector.py", "research.py", "live_quality.py", "live_research.py")
AUDIT_ARTIFACTS = (
    "report.json",
    "input_manifest.json",
    "eligibility_only.parquet",
    "events_snapshot.json",
    "health_snapshot.json",
)
# D026 reviewed receipt-clock reversals. New events require a new explicit review.
REVIEWED_CLOCKS = {
    "binance_spot_bookTicker": [(1796181823942000, 1796181823919981, 1796181823959717)],
    "bybit_linear_bookTicker": [(1796181823931537, 1796181823920110, 1796181823939722)],
}
REVIEWED_INTERVALS = [[1796181823000000, 1796181826000000]]
# D027: 132 delayed Binance trades; reviewed before any predictive scores.
REVIEWED_SOURCE_INTERVALS = [[1796290678000000, 1796290681000000]]
CONTRASTS = {
    "H1": ("momentum", "zero"),
    "H2": ("spot_pressure", "momentum"),
    "H3": ("perp_flow", "spot_pressure"),
    "H4": ("perp_delayed_2s", "spot_pressure"),
    "delay_diagnostic": ("perp_delayed_2s", "perp_flow"),
}


def load(path):
    return json.loads(Path(path).read_text())


def require_hash(path, expected):
    if q.digest(path) != expected:
        raise ValueError(f"Changed artifact: {path}")


def inside(root, relative):
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root.resolve()):
        raise ValueError("Input path escapes the project")
    return path


def fold_coverage(flags, plan):
    ts = flags["ts_local"].to_numpy()
    expected = np.arange(plan.start_us, plan.development_end_us, r.SECOND)
    if not np.array_equal(ts, expected):
        raise ValueError("Expected the COMPLETE regular development grid")
    good = flags["reviewed_eligible"].to_numpy()
    if good.dtype != bool or flags["reviewed_eligible"].null_count:
        raise ValueError("Invalid eligibility mask")
    duration = len(ts)
    bounds = [plan.start_us + duration * k // 6 * r.SECOND for k in (3, 4, 5, 6)]
    result = []
    for fold, (start, end) in enumerate(zip(bounds[:-1], bounds[1:]), 1):
        valid = (ts >= start) & (ts < end)
        train = ts + 30 * r.SECOND < start
        result.append(
            dict(
                fold=fold,
                start_utc=q.iso(start),
                end_utc=q.iso(end),
                planned_seconds=int(valid.sum()),
                clean_seconds=int((valid & good).sum()),
                clean_training_seconds=int((train & good).sum()),
                coverage_percent=float((valid & good).sum() / valid.sum() * 100),
            )
        )
    total = sum(x["clean_seconds"] for x in result)
    for row in result:
        row["pooled_weight"] = row["clean_seconds"] / total if total else 0.0
        row["equal_fold_weight"] = 1 / 3
        row["minimum_rows_met"] = (
            row["clean_training_seconds"] >= 30 and row["clean_seconds"] >= 10
        )
    return result


def source_review_flags(flags):
    """Apply the separately recorded D027 interval; preserve the original audit.

    Require exact agreement between diagnosed exposure and this reviewed
    exclusion on the eligible cohort. Unexplained exposure fails closed.
    """
    grid = flags["ts_local"].to_numpy()
    old = flags["reviewed_eligible"].to_numpy()
    good = q.interval_mask(grid, REVIEWED_SOURCE_INTERVALS)
    history = r.trailing_all(good, 32)
    changes = {"feature_valid": flags["feature_valid"].to_numpy() & history}
    eligible = old & history
    for horizon in r.HORIZONS:
        future = np.zeros(len(grid), dtype=bool)
        future[:-horizon] = r.trailing_all(good, horizon)[horizon:]
        changes[f"target_{horizon}s_valid"] = (
            flags[f"target_{horizon}s_valid"].to_numpy() & future
        )
        eligible &= future
    diagnosed = old & flags["extreme_source_clock_exposure"].to_numpy()
    if not np.array_equal(old & ~eligible, diagnosed):
        raise ValueError("Unreviewed or mismatched extreme source-clock exposure")
    changes["reviewed_eligible"] = eligible
    for name, values in changes.items():
        flags = flags.set_column(
            flags.schema.get_field_index(name), name, pa.array(values)
        )
    return flags


def validate_audit(root, audit, audit_sha):
    """Fail before market reads for partial, changed or unreviewed audits."""
    require_hash(root / ".runtime/research-plan.json", q.PLAN_SHA)
    plan = r.read_plan(root / ".runtime/research-plan.json")
    if plan.synthetic:
        raise ValueError("Production preparation refuses synthetic plans")
    require_hash(audit / "report.json", audit_sha)
    report = load(audit / "report.json")
    if (
        not report["development_complete"]
        or report["end_us"] != plan.development_end_us
        or report["start_us"] != plan.start_us
    ):
        raise ValueError("Incomplete development audit; no preparation or fitting")
    if report["run_id"] != plan.run_id or report["plan_sha256"] != q.PLAN_SHA:
        raise ValueError("Wrong audited study")
    if (
        report["errors"]
        or report["holdout_market_value_files_read"]
        or report["real_models_fitted"]
    ):
        raise ValueError("Audit is not a clean development-only quality review")
    if not report["plan_unchanged"]:
        raise ValueError("Changed plan")
    for name in SOURCES[:3]:
        require_hash(root / name, report["source_sha256"][name])
        require_hash(Path(__file__).parent / name, report["source_sha256"][name])
    clocks = {}
    for feed, summary in report["streams"].items():
        if summary["clock_backsteps"]:
            if any(not x["recovered"] for x in summary["clock_backsteps"]):
                raise ValueError("Unrecovered clock event")
            clocks[feed] = [
                (x["previous_us"], x["next_us"], x["recovery_us"])
                for x in summary["clock_backsteps"]
            ]
    if clocks != REVIEWED_CLOCKS or report["clock_intervals"] != REVIEWED_INTERVALS:
        raise ValueError("Clock findings differ from the D026 reviewed policy")
    require_hash(audit / "input_manifest.json", report["input_manifest_sha256"])
    require_hash(audit / "eligibility_only.parquet", report["eligibility_sha256"])
    flags = pq.ParquetFile(audit / "eligibility_only.parquet").read()
    fold_coverage(flags, plan)
    if (
        int(pc.sum(flags["reviewed_eligible"]).as_py())
        != report["readiness"]["reviewed_eligible_seconds"]
    ):
        raise ValueError("Audit mask/count disagreement")
    exposed = (
        flags["reviewed_eligible"].to_numpy()
        & flags["extreme_source_clock_exposure"].to_numpy()
    )
    if (
        int(exposed.sum())
        != report["readiness"]["eligible_extreme_source_clock_exposure"]
    ):
        raise ValueError("Audit source-clock count disagreement")
    flags = source_review_flags(flags)
    coverage = fold_coverage(flags, plan)
    if not all(x["minimum_rows_met"] for x in coverage):
        raise ValueError("Insufficient rows in a fixed fold; do not drop/resplit it")
    parts = load(audit / "input_manifest.json")
    if set(parts) != {f.name for f in c.BYBIT_FEEDS}:
        raise ValueError("Wrong feed manifest")
    paths = [item["path"] for items in parts.values() for item in items]
    if len(paths) != len(set(paths)) or set(paths) != set(
        report["market_value_files_read"]
    ):
        raise ValueError("Input/read manifest disagreement")
    # Metadata BEFORE hashing/decoding market files, including changed bounds.
    for items in parts.values():
        for item in items:
            path = inside(root, item["path"])
            pf = pq.ParquetFile(path)
            low, high = q.file_bounds(pf)
            if high >= plan.development_end_us:
                raise PermissionError("Manifest contains holdout or mixed file")
            if (low, high, pf.metadata.num_rows) != (
                item["min_us"],
                item["max_us"],
                item["rows"],
            ):
                raise ValueError("Manifest timestamp/count mismatch")
            require_hash(path, item["sha256"])
    return plan, report, parts, flags, coverage


def rebuild(root, plan, report, parts, events, chunk_seconds=900):
    """D026 audited feature pass, with identical padding and global trade dedup.

    Values are retained only for development; files touching holdout are never
    decoded. Global masks must be applied BEFORE building histories and labels.
    """
    if type(chunk_seconds) is not int or chunk_seconds < 1:
        raise ValueError("chunk_seconds must be a positive integer")
    cut = plan.development_end_us
    skipped = [
        (x["min_us"] // r.SECOND * r.SECOND, min(cut, x["max_us"] + r.SECOND))
        for x in report["skipped_boundary_files"]
    ]
    seen = {f.name: {} for f in (c.BYBIT_FEEDS[1], c.BYBIT_FEEDS[3])}
    chunks = []
    for number, start in enumerate(
        range(plan.start_us, cut, chunk_seconds * r.SECOND), 1
    ):
        stop = min(cut, start + chunk_seconds * r.SECOND)
        low, high = (
            max(plan.start_us, start - 35 * r.SECOND),
            min(cut, stop + 30 * r.SECOND),
        )
        streams = {}
        for feed in c.BYBIT_FEEDS:
            rows = []
            for item in parts[feed.name]:
                if item["min_us"] >= high or item["max_us"] < low:
                    continue
                table = q.guarded_read(inside(root, item["path"]), cut, expected=item)
                table = table.filter(
                    pc.and_(
                        pc.greater_equal(table["ts_local"], low),
                        pc.less(table["ts_local"], high),
                    )
                )
                rows.extend(table.to_pylist())
            streams[feed.name] = rows
        for feed in (c.BYBIT_FEEDS[1], c.BYBIT_FEEDS[3]):
            kept = []
            for row in sorted(streams[feed.name], key=lambda x: x["ts_local"]):
                ident = row.get("agg_id", row.get("trade_id"))
                signature = (
                    row["qty"],
                    row["is_buyer_maker"],
                    row["price"],
                    row.get("is_block_trade", False),
                )
                previous = seen[feed.name].get(ident)
                if previous is not None and previous[1] != signature:
                    raise ValueError("Conflicting duplicate trade")
                if previous is None:
                    seen[feed.name][ident] = (row["ts_local"], signature)
                    previous = seen[feed.name][ident]
                if previous[0] == row["ts_local"]:
                    kept.append(row)
            streams[feed.name] = kept
        grid = np.arange(low, high, r.SECOND, dtype=np.int64)
        quality = r.connection_quality(events, grid, c.BYBIT_FEEDS) & q.interval_mask(
            grid, skipped
        )
        previous = low
        for row in sorted(streams[c.BYBIT_FEEDS[1].name], key=lambda x: x["ts_local"]):
            if row.get("missing_agg_ids", 0):
                quality &= ~((grid >= previous) & (grid <= row["ts_local"] + r.SECOND))
            previous = row["ts_local"]
        quality &= q.interval_mask(grid, report["clock_intervals"])
        quality &= q.interval_mask(grid, REVIEWED_SOURCE_INTERVALS)
        table = r.build_grid(streams, low, high, quality)
        chunks.append(
            table.filter(
                pc.and_(
                    pc.greater_equal(table["ts_local"], start),
                    pc.less(table["ts_local"], stop),
                )
            )
        )
        if number % 16 == 0:
            print("Prepared development chunks", number, flush=True)
    return pa.concat_tables(chunks)


def match_flags(table, flags, plan):
    fold_coverage(flags, plan)
    pairs = [
        (table["ts_local"], flags["ts_local"]),
        (table["eligible"], flags["reviewed_eligible"]),
        (table["feature_valid"], flags["feature_valid"]),
    ]
    for h in r.HORIZONS:
        pairs.append(
            (np.isfinite(table[f"y_{h}s"].to_numpy()), flags[f"target_{h}s_valid"])
        )
    if any(not np.array_equal(np.asarray(a), np.asarray(b)) for a, b in pairs):
        raise ValueError("Rebuilt features disagree with reviewed audit flags")
    times = table["ts_local"].to_numpy()
    eligible = table["eligible"].to_numpy()
    if np.any(times[eligible] + 30 * r.SECOND >= plan.development_end_us):
        raise PermissionError("Eligible target reaches holdout")


def prepare(root, audit, audit_sha, output):
    root, audit, output = (Path(x).resolve() for x in (root, audit, output))
    if output.exists():
        raise FileExistsError("Preserve earlier preparation; choose a new directory")
    # Bind snapshots before use; recheck after construction for concurrent edits.
    artifacts = {n: q.digest(audit / n) for n in AUDIT_ARTIFACTS}
    plan, report, parts, flags, coverage = validate_audit(root, audit, audit_sha)
    sources = {n: q.digest(root / n) for n in SOURCES}
    table = rebuild(root, plan, report, parts, load(audit / "events_snapshot.json"))
    match_flags(table, flags, plan)
    for n, sha in artifacts.items():
        require_hash(audit / n, sha)
    for n, sha in sources.items():
        require_hash(root / n, sha)
    output.mkdir(parents=True)
    pq.write_table(table, output / "development_grid.parquet", compression="zstd")
    manifest = dict(
        status="PREPARED REAL DEVELOPMENT; no model fitting",
        plan_sha256=q.PLAN_SHA,
        audit_directory=str(audit),
        audit_sha256=artifacts,
        source_sha256=sources,
        grid_sha256=q.digest(output / "development_grid.parquet"),
        coverage=coverage,
        additional_source_clock_intervals=REVIEWED_SOURCE_INTERVALS,
        audited_eligible_seconds=report["readiness"]["reviewed_eligible_seconds"],
        additional_source_clock_exclusions=report["readiness"][
            "reviewed_eligible_seconds"
        ]
        - int(pc.sum(table["eligible"]).as_py()),
        eligible_seconds=int(pc.sum(table["eligible"]).as_py()),
        grid_seconds=len(table),
        real_models_fitted=False,
        holdout_market_value_files_read=0,
        versions={n: version(n) for n in ("numpy", "pyarrow")},
    )
    r.save_json(output / "prepared.json", manifest)
    return manifest


def comparison_summary(report):
    """Paired common-cohort loss comparisons; no p-values or new winner rule."""
    result = []
    for horizon in r.HORIZONS:
        records = [x for x in report["folds"] if x["horizon_s"] == horizon]
        aggregate = {
            x["model"]: x for x in report["aggregate"] if x["horizon_s"] == horizon
        }
        for label, (candidate, reference) in CONTRASTS.items():
            folds = []
            for f in (1, 2, 3):
                a, b = [
                    next(x for x in records if x["fold"] == f and x["model"] == name)
                    for name in (candidate, reference)
                ]
                if (
                    a["metrics"]["n"] != b["metrics"]["n"]
                    or a["train_n"] != b["train_n"]
                ):
                    raise ValueError("Unequal model cohorts")
                am, bm = a["metrics"]["rmse_bp"] ** 2, b["metrics"]["rmse_bp"] ** 2
                folds.append(
                    dict(
                        fold=f,
                        n=a["metrics"]["n"],
                        candidate_mse=am,
                        reference_mse=bm,
                        mse_reduction_bp2=bm - am,
                    )
                )
            pooled = (
                aggregate[reference]["rmse_bp"] ** 2
                - aggregate[candidate]["rmse_bp"] ** 2
            )
            am, bm = (
                float(np.mean([x[k] for x in folds]))
                for k in ("candidate_mse", "reference_mse")
            )
            wins = sum(x["mse_reduction_bp2"] > 0 for x in folds)
            result.append(
                dict(
                    hypothesis=label,
                    horizon_s=horizon,
                    candidate=candidate,
                    reference=reference,
                    folds=folds,
                    pooled_mse_reduction_bp2=pooled,
                    equal_fold_mse_reduction_bp2=bm - am,
                    equal_fold_candidate_rmse_bp=float(np.sqrt(am)),
                    equal_fold_reference_rmse_bp=float(np.sqrt(bm)),
                    improved_folds=wins,
                    candidate_beats_zero=aggregate[candidate]["rmse_bp"]
                    < aggregate["zero"]["rmse_bp"],
                    passes_provisional_rule=bool(pooled > 0 and wins >= 2)
                    if label != "delay_diagnostic"
                    else None,
                    interpretation="Descriptive delay check"
                    if label == "delay_diagnostic"
                    else "Provisional prediction comparison; no significance or profit claim",
                )
            )
    return result


def fit_prepared(root, prepared, prepared_sha, output):
    """Explicit separate action; one live attempt per frozen study, no holdout."""
    root, prepared, output = (Path(x).resolve() for x in (root, prepared, output))
    if output.exists():
        raise FileExistsError("Preserve prior results")
    require_hash(root / ".runtime/research-plan.json", q.PLAN_SHA)
    require_hash(prepared / "prepared.json", prepared_sha)
    manifest = load(prepared / "prepared.json")
    if manifest["real_models_fitted"] or manifest["plan_sha256"] != q.PLAN_SHA:
        raise ValueError("Invalid preparation")
    for name, sha in manifest["source_sha256"].items():
        require_hash(root / name, sha)
        require_hash(Path(__file__).parent / name, sha)
    audit = Path(manifest["audit_directory"])
    for name, sha in manifest["audit_sha256"].items():
        require_hash(audit / name, sha)
    plan, _, _, flags, coverage = validate_audit(
        root, audit, manifest["audit_sha256"]["report.json"]
    )
    path = prepared / "development_grid.parquet"
    require_hash(path, manifest["grid_sha256"])
    table = q.guarded_read(path, plan.development_end_us)
    match_flags(table, flags, plan)
    if manifest["versions"] != {n: version(n) for n in ("numpy", "pyarrow")}:
        raise ValueError("Changed numerical-library versions; review before fitting")
    # Failed attempts remain recorded; never erase this to silently retry/search.
    attempt = root / ".runtime/live-h1-h4-first-fit.json"
    r.save_json(
        attempt,
        dict(status="STARTED", prepared_sha256=prepared_sha, output=str(output)),
    )
    report, predictions = r.walk_forward(table, plan)
    report.update(
        coverage=coverage,
        comparisons=comparison_summary(report),
        prepared_sha256=prepared_sha,
        preparation=manifest,
        trial_accounting=dict(
            planned_live_comparisons=8,
            descriptive_delay_checks=2,
            previous_historical_claims=108,
            primary_opportunities_total=116,
        ),
        interpretation="Uneven observed coverage only. Equal-fold results are sensitivity diagnostics; overlapping rows are not independent. No costs/fills/profit or final holdout evaluation.",
    )
    output.mkdir(parents=True)
    pq.write_table(
        predictions, output / "development_predictions.parquet", compression="zstd"
    )
    r.save_json(output / "report.json", report)
    q.save(
        attempt,
        dict(
            status="COMPLETE",
            prepared_sha256=prepared_sha,
            output=str(output),
            report_sha256=q.digest(output / "report.json"),
        ),
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser(
        "prepare", help="build audited development features; NEVER fit"
    )
    p.add_argument("--audit", type=Path, required=True)
    p.add_argument("--audit-sha", required=True)
    p.add_argument("--output", type=Path, required=True)
    f = commands.add_parser(
        "fit", help="explicit first live H1–H4 development comparison"
    )
    f.add_argument("--prepared", type=Path, required=True)
    f.add_argument("--prepared-sha", required=True)
    f.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        manifest = prepare(args.root, args.audit, args.audit_sha, args.output)
        print(json.dumps(manifest["coverage"], indent=2))
        print(
            "Prepared; no models fitted. Manifest SHA:",
            q.digest(args.output / "prepared.json"),
        )
    else:
        fit_prepared(args.root, args.prepared, args.prepared_sha, args.output)
        print("Development comparison saved; no holdout evaluation.")


if __name__ == "__main__":
    main()
