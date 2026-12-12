"""D026 read-only, development-only clock and eligibility audit; never fits.

The original research implementation is imported unchanged. A separate file-level
guard refuses market-value decoding of any file touching the frozen holdout.
Clock quarantine is an audit policy, not an override of the live fitter's guard.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import collector as c
import research as r

PLAN_SHA = "6f92c060878c4891e370a56316131a491f766b60d4d24d1d47c12ed6352dc24d"
SECOND = r.SECOND


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def iso(ts):
    return datetime.fromtimestamp(int(ts) / SECOND, timezone.utc).isoformat()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def file_bounds(pf):
    """Footer times only; never inspect market-value statistics."""
    index = pf.schema_arrow.get_field_index("ts_local")
    if index < 0 or not pf.metadata.num_row_groups:
        raise ValueError("Missing timestamp metadata")
    bounds = []
    for i in range(pf.metadata.num_row_groups):
        s = pf.metadata.row_group(i).column(index).statistics
        if s is None or not s.has_min_max or s.null_count != 0:
            raise ValueError("Unsafe receive-time metadata")
        bounds.append((int(s.min), int(s.max)))
    return min(a for a, _ in bounds), max(b for _, b in bounds)


def guarded_read(path, holdout_start, columns=None, expected=None):
    """Refuse the WHOLE mixed file, including mixed row groups, before decoding."""
    path = Path(path)
    stat = path.stat()
    if expected and (stat.st_size, stat.st_mtime_ns) != (
        expected["bytes"],
        expected["mtime_ns"],
    ):
        raise ValueError("Published input changed during audit")
    pf = pq.ParquetFile(path)
    if file_bounds(pf)[1] >= holdout_start:
        raise PermissionError(
            "Refusing holdout or boundary-straddling market-value file"
        )
    table = pf.read(columns=columns)
    table.validate(full=True)
    return table


def clock_events(times):
    """Find reversals in persisted row order, retaining recovery evidence."""
    times = np.asarray(times, dtype=np.int64)
    events = []
    for i in np.flatnonzero(np.diff(times) < 0) + 1:
        high = int(times[i - 1])
        recovery = np.flatnonzero(times[i:] >= high)
        end = int(i + recovery[0]) if len(recovery) else None
        segment = times[i : end + 1] if end is not None else times[i:]
        low = int(segment.min())
        event = dict(
            previous_us=high,
            next_us=int(times[i]),
            low_us=low,
            reversal_us=high - int(times[i]),
            row_index=int(i),
            recovered=end is not None,
            recovery_us=int(times[end]) if end is not None else None,
        )
        if end is not None:
            # Whole affected seconds, plus maximum lifetime of an earlier quote.
            event["exclude_start_us"] = low // SECOND * SECOND
            event["exclude_end_us"] = (
                (int(times[end]) + SECOND - 1) // SECOND + 2
            ) * SECOND
        events.append(event)
    return events


def interval_mask(grid, intervals):
    good = np.ones(len(grid), dtype=bool)
    for lo, hi in intervals:
        if hi < lo:
            raise ValueError("Reversed exclusion")
        good &= ~((grid >= lo) & (grid < hi))
    return good


def spans(grid, good):
    """Half-open UTC stretches; lengths are one-second grid coverage."""
    edge = np.diff(np.r_[False, good, False].astype(np.int8))
    return [
        dict(
            start_utc=iso(grid[a]),
            end_utc=iso(grid[b - 1] + SECOND),
            seconds=int(b - a),
        )
        for a, b in zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1))
    ]


def snapshot(root, plan, health, cut):
    parts, skipped, reconciled = {}, [], {}
    for feed in c.BYBIT_FEEDS:
        items = []
        count = 0
        written = health["streams"][feed.name]["last_written_local"]
        for path in (root / "data/raw" / feed.venue / c.SYMBOL / feed.stream).rglob(
            "*.parquet"
        ):
            pf = pq.ParquetFile(path)
            if pf.schema_arrow != c.SCHEMAS[feed.stream]:
                raise ValueError(f"Wrong schema {path}")
            identities = {}
            for field in ("run_id", "venue", "symbol", "stream"):
                idx = pf.schema_arrow.get_field_index(field)
                vals = set()
                for g in range(pf.metadata.num_row_groups):
                    s = pf.metadata.row_group(g).column(idx).statistics
                    if s is None or not s.has_min_max or s.min != s.max or s.null_count:
                        raise ValueError("Missing/mixed identity metadata")
                    vals.add(s.min)
                identities[field] = vals
            if identities["run_id"] != {plan.run_id}:
                continue
            if any(
                identities[k] != {v}
                for k, v in (
                    ("venue", feed.venue),
                    ("symbol", c.SYMBOL),
                    ("stream", feed.stream),
                )
            ):
                raise ValueError("Wrong instrument identity")
            low, high = file_bounds(pf)
            if high <= written:
                count += pf.metadata.num_rows
            if high < plan.start_us or low >= cut:
                continue
            stat = path.stat()
            item = dict(
                path=str(path.relative_to(root)),
                min_us=low,
                max_us=high,
                rows=pf.metadata.num_rows,
                bytes=stat.st_size,
                mtime_ns=stat.st_mtime_ns,
            )
            if high >= plan.development_end_us:
                skipped.append(dict(feed=feed.name, **item))
            else:
                items.append(item)
        if count != health["streams"][feed.name]["written"]:
            raise ValueError(f"Persisted-count mismatch for {feed.name}")
        # Files publish sequentially per stream. Never sort rows within a part.
        items.sort(key=lambda x: (x["mtime_ns"], x["path"]))
        if len({x["mtime_ns"] for x in items}) != len(items):
            raise ValueError("Ambiguous file publication order")
        parts[feed.name], reconciled[feed.name] = items, count
    return parts, skipped, reconciled


def audit(root, output, chunk_seconds=900):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError("Preserve prior audits; choose a new output directory")
    plan_path = root / ".runtime/research-plan.json"
    if digest(plan_path) != PLAN_SHA:
        raise ValueError("Frozen plan changed")
    plan = r.read_plan(plan_path)
    run = root / "data/runs" / plan.run_id
    health = json.loads((run / "health.json").read_text())
    config = json.loads((run / "config.json").read_text())
    if {(f["venue"], f["stream"]) for f in config["feeds"]} != {
        (f.venue, f.stream) for f in c.BYBIT_FEEDS
    }:
        raise ValueError("Wrong configured feeds")
    if any(s["rejected"] for s in health["streams"].values()):
        raise ValueError("Rejected messages require a separate review")
    cut = min(
        plan.development_end_us,
        min(s["last_written_local"] for s in health["streams"].values())
        // SECOND
        * SECOND,
    )
    if cut <= plan.start_us:
        raise ValueError("No complete development prefix")
    events = [
        json.loads(line)
        for line in (run / "events.jsonl").read_text().splitlines()
        if line.strip()
    ]
    parts, skipped, reconciled = snapshot(root, plan, health, cut)
    output.mkdir(parents=True)
    save(output / "health_snapshot.json", health)
    save(output / "events_snapshot.json", events)
    report = dict(
        kind="REAL development quality audit; no fitting or predictive scoring",
        run_id=plan.run_id,
        plan_sha256=PLAN_SHA,
        start_us=plan.start_us,
        end_us=cut,
        start_utc=iso(plan.start_us),
        end_exclusive_utc=iso(cut),
        holdout_start_utc=iso(plan.development_end_us),
        development_complete=cut == plan.development_end_us,
        elapsed_seconds=(cut - plan.start_us) // SECOND,
        remaining_development_seconds=(plan.development_end_us - cut) // SECOND,
        source_sha256={
            n: digest(root / n)
            for n in ("live_quality.py", "research.py", "collector.py")
        },
        streams={},
        errors=[],
        skipped_boundary_files=skipped,
        market_value_files_read=[],
        holdout_market_value_files_read=0,
        real_models_fitted=False,
        clock_intervals=[],
    )
    read_paths = set()

    def read(item):
        table = guarded_read(
            root / item["path"], plan.development_end_us, expected=item
        )
        read_paths.add(item["path"])
        return table.filter(
            pc.and_(
                pc.greater_equal(table["ts_local"], plan.start_us),
                pc.less(table["ts_local"], cut),
            )
        )

    for feed in c.BYBIT_FEEDS:
        counts, all_times, gaps, reversals, anomaly_intervals = (
            Counter(),
            [],
            [],
            [],
            [],
        )
        previous = previous_id = None
        for item in parts[feed.name]:
            table = read(item)
            item["sha256"] = digest(root / item["path"])
            if not len(table):
                continue
            times = table["ts_local"].to_numpy()
            if previous is not None and times[0] < previous:
                raise ValueError(
                    "Cross-file overlap/backstep: publication order needs explicit review"
                )
            jumps = clock_events(times)
            for event in jumps:
                if not event["recovered"]:
                    raise ValueError("Clock reversal does not recover inside its file")
                event["path"] = item["path"]
                event["previous_utc"], event["next_utc"] = (
                    iso(event["previous_us"]),
                    iso(event["next_us"]),
                )
                reversals.append(event)
                report["clock_intervals"].append(
                    [event["exclude_start_us"], event["exclude_end_us"]]
                )
            starts = np.r_[previous, times[:-1]] if previous is not None else times[:-1]
            delta = (
                np.r_[times[0] - previous, np.diff(times)]
                if previous is not None
                else np.diff(times)
            )
            for i in np.flatnonzero(delta > 60 * SECOND):
                gaps.append(
                    dict(
                        start_us=int(starts[i]),
                        end_us=int(starts[i] + delta[i]),
                        seconds=float(delta[i] / SECOND),
                    )
                )
            previous = int(times[-1])
            all_times.append(times)
            counts["rows"] += len(table)
            optional = {"source_seq"}
            if feed.venue == "binance_spot" and feed.stream == "bookTicker":
                optional |= {"ts_exchange", "ts_transaction"}
            counts["unexpected_nulls"] += sum(
                table[n].null_count for n in table.column_names if n not in optional
            )
            fields = (
                ("bid_px", "ask_px", "bid_qty", "ask_qty")
                if feed.stream == "bookTicker"
                else ("price", "qty")
            )
            for field in fields:
                values = table[field].to_numpy()
                counts["nonfinite_values"] += int((~np.isfinite(values)).sum())
                counts["nonpositive_values"] += int((values <= 0).sum())
            counts["older_rows"] += int(
                pc.sum(
                    pc.cast(pc.equal(table["id_status"], "older"), pa.int64())
                ).as_py()
            )
            counts["repeated_id_flags"] += int(
                pc.sum(
                    pc.cast(pc.equal(table["id_status"], "repeat"), pa.int64())
                ).as_py()
            )
            if feed.stream == "bookTicker":
                counts["abnormal_quotes"] += int(
                    pc.sum(
                        pc.cast(
                            pc.not_equal(table["quote_status"], "normal"), pa.int64()
                        )
                    ).as_py()
                )
                counts["locked_or_crossed"] += int(
                    np.sum(table["bid_px"].to_numpy() >= table["ask_px"].to_numpy())
                )
            if feed.stream == "aggTrade":
                ids = table["agg_id"].to_numpy()
                d = (
                    np.r_[ids[0] - previous_id, np.diff(ids)]
                    if previous_id is not None
                    else np.diff(ids)
                )
                counts["missing_agg_ids_recomputed"] += int(np.maximum(d - 1, 0).sum())
                counts["missing_agg_ids_flags"] += int(
                    pc.sum(table["missing_agg_ids"]).as_py()
                )
                previous_id = int(ids[-1])
            if not (feed.venue == "binance_spot" and feed.stream == "bookTicker"):
                age = times - table["ts_exchange"].to_numpy()
                counts["source_later_than_receipt"] += int((age < 0).sum())
                counts["source_delay_over_2s"] += int((age > 2 * SECOND).sum())
                bad = np.abs(age) > c.MAX_CLOCK_DIFFERENCE_US
                counts["absolute_clock_difference_over_5s"] += int(bad.sum())
                anomaly_intervals.extend(
                    [
                        [int(t) // SECOND * SECOND, (int(t) // SECOND + 3) * SECOND]
                        for t in times[bad]
                    ]
                )
        times = np.concatenate(all_times) if all_times else np.array([], dtype=np.int64)
        counts.setdefault("rows", 0)
        summary = dict(
            counts,
            files=len(parts[feed.name]),
            reconciled_run_rows=reconciled[feed.name],
            first_utc=iso(times[0]) if len(times) else None,
            last_utc=iso(times[-1]) if len(times) else None,
            clock_backsteps=reversals,
            gap_count_over_60s=len(gaps),
            gaps_over_60s=gaps,
            extreme_source_clock_intervals=anomaly_intervals,
        )
        report["streams"][feed.name] = summary
        # Counter covers the whole run; compare only if all its saved times are inside development.
        if health["streams"][feed.name]["last_written_local"] < plan.development_end_us:
            if len(reversals) != health["streams"][feed.name]["local_clock_backsteps"]:
                raise ValueError("Clock audit disagrees with collector diagnostics")
        for key in (
            "unexpected_nulls",
            "nonfinite_values",
            "nonpositive_values",
            "locked_or_crossed",
        ):
            if counts[key]:
                report["errors"].append(f"{feed.name}: {key}={counts[key]}")
        print(
            feed.name,
            "audited",
            len(times),
            "rows; clock reversals",
            len(reversals),
            flush=True,
        )
        del all_times, times
        save(output / "progress.json", report)
    report["clock_intervals"] = sorted({tuple(x) for x in report["clock_intervals"]})
    save(output / "input_manifest.json", parts)
    if report["errors"]:
        save(output / "report.json", report)
        raise ValueError(
            "Data value integrity failed; refusing eligibility computation"
        )
    # Feature construction is the registered production function; no model call.
    chunks = []
    seen = {f.name: {} for f in (c.BYBIT_FEEDS[1], c.BYBIT_FEEDS[3])}
    duplicate_counts = Counter()
    skipped_intervals = [
        (x["min_us"] // SECOND * SECOND, min(cut, x["max_us"] + SECOND))
        for x in skipped
    ]
    extremes = [
        iv
        for s in report["streams"].values()
        for iv in s["extreme_source_clock_intervals"]
    ]
    for number, start in enumerate(
        range(plan.start_us, cut, chunk_seconds * SECOND), 1
    ):
        stop = min(cut, start + chunk_seconds * SECOND)
        low, high = (
            max(plan.start_us, start - 35 * SECOND),
            min(cut, stop + 30 * SECOND),
        )
        streams = {}
        for feed in c.BYBIT_FEEDS:
            rows = []
            for item in parts[feed.name]:
                if item["min_us"] >= high or item["max_us"] < low:
                    continue
                table = read(item)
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
                elif start <= row["ts_local"] < stop:
                    duplicate_counts[feed.name] += 1
            streams[feed.name] = kept
        grid = np.arange(low, high, SECOND, dtype=np.int64)
        connection = r.connection_quality(events, grid, c.BYBIT_FEEDS)
        quality = connection & interval_mask(grid, skipped_intervals)
        previous = low
        for row in sorted(streams[c.BYBIT_FEEDS[1].name], key=lambda x: x["ts_local"]):
            if row.get("missing_agg_ids", 0):
                quality &= ~((grid >= previous) & (grid <= row["ts_local"] + SECOND))
            previous = row["ts_local"]
        base = r.build_grid(streams, low, high, quality)
        reviewed_quality = quality & interval_mask(grid, report["clock_intervals"])
        revised = (
            base
            if np.array_equal(reviewed_quality, quality)
            else r.build_grid(streams, low, high, reviewed_quality)
        )
        # Report extreme source-clock exposure separately, without selecting a new rule.
        diagnostic_quality = reviewed_quality & interval_mask(grid, extremes)
        diag_feature = r.trailing_all(diagnostic_quality, 32)
        diag_future = np.zeros(len(grid), dtype=bool)
        if len(grid) > 30:
            diag_future[:-30] = r.trailing_all(diagnostic_quality, 30)[30:]
        sq = r.quote_grid(streams[c.BYBIT_FEEDS[0].name], grid)
        pq_ = r.quote_grid(streams[c.BYBIT_FEEDS[2].name], grid)
        available = np.isfinite(sq).all(axis=1) & np.isfinite(pq_).all(axis=1) & quality
        rows = pa.table(
            dict(
                ts_local=grid,
                connection_valid=connection,
                quotes_and_connection_valid=available,
                base_eligible=base["eligible"],
                reviewed_eligible=revised["eligible"],
                feature_valid=revised["feature_valid"],
                target_5s_valid=np.isfinite(revised["y_5s"].to_numpy()),
                target_30s_valid=np.isfinite(revised["y_30s"].to_numpy()),
                extreme_source_clock_exposure=~(diag_feature & diag_future),
            )
        )
        chunks.append(
            rows.filter(
                pc.and_(
                    pc.greater_equal(rows["ts_local"], start),
                    pc.less(rows["ts_local"], stop),
                )
            )
        )
        if number % 8 == 0:
            print("Eligibility chunks", number, flush=True)
    table = pa.concat_tables(chunks)
    grid = table["ts_local"].to_numpy()
    clean = table["reviewed_eligible"].to_numpy()
    baseline = table["base_eligible"].to_numpy()
    if np.any(clean & ~baseline):
        raise ValueError("Clock exclusion unexpectedly adds examples")
    available = table["quotes_and_connection_valid"].to_numpy()
    report["readiness"] = dict(
        grid_seconds=len(grid),
        quote_connection_valid_seconds=int(available.sum()),
        base_eligible_seconds=int(baseline.sum()),
        reviewed_eligible_seconds=int(clean.sum()),
        reviewed_eligible_percent=float(clean.mean() * 100),
        additional_clock_exclusions=int((baseline & ~clean).sum()),
        invalid_feature_history=int((~table["feature_valid"].to_numpy()).sum()),
        invalid_5s_target=int((~table["target_5s_valid"].to_numpy()).sum()),
        invalid_30s_target=int((~table["target_30s_valid"].to_numpy()).sum()),
        eligible_extreme_source_clock_exposure=int(
            (clean & table["extreme_source_clock_exposure"].to_numpy()).sum()
        ),
    )
    report["clean_stretches"] = spans(grid, clean)
    report["largest_clean_stretches"] = sorted(
        report["clean_stretches"], key=lambda x: x["seconds"], reverse=True
    )[:10]
    report["days"] = []
    for day in np.unique(grid // (86400 * SECOND)):
        mask = grid // (86400 * SECOND) == day
        report["days"].append(
            dict(
                utc_day=iso(day * 86400 * SECOND)[:10],
                elapsed_seconds=int(mask.sum()),
                eligible_seconds=int((mask & clean).sum()),
            )
        )
    duration = plan.development_end_us - plan.start_us
    boundaries = [
        plan.start_us + (duration // SECOND * k // 6) * SECOND for k in (3, 4, 5, 6)
    ]
    report["folds"] = []
    for i, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:]), 1):
        training = grid + 30 * SECOND < start
        valid = (grid >= start) & (grid < end)
        report["folds"].append(
            dict(
                fold=i,
                validation_start_utc=iso(start),
                validation_end_utc=iso(end),
                observed_validation_seconds=int(valid.sum()),
                planned_validation_seconds=(end - start) // SECOND,
                eligible_training_seconds=int((training & clean).sum()),
                eligible_validation_seconds=int((valid & clean).sum()),
                validation_complete=cut >= end,
            )
        )
    report["later_duplicate_trade_rows"] = dict(duplicate_counts)
    report["market_value_files_read"] = sorted(read_paths)
    report["input_manifest_sha256"] = digest(output / "input_manifest.json")
    report["plan_unchanged"] = digest(plan_path) == PLAN_SHA
    report["limits"] = (
        "Prefix only until complete; retrospective quality exclusions; no causal sleep attribution, exact clock repair, predictive support, or fill evidence. Original fitter guard remains unchanged."
    )
    pq.write_table(table, output / "eligibility_only.parquet", compression="zstd")
    report["eligibility_sha256"] = digest(output / "eligibility_only.parquet")
    save(output / "report.json", report)
    print("COMPLETE", output, report["readiness"], flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit(args.root, args.output)
