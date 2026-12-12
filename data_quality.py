"""Check capture liveness and audit saved Parquet without reading price targets.

python data_quality.py --check-live  # nonzero exit if any configured feed is unhealthy
python data_quality.py --audit      # footer counts, schemas, sample replay, no modelling
python data_quality.py --json       # machine-readable latest-run diagnostics
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

import collector as c


def read_health(path):
    """Treat malformed diagnostics as a failed check, never as reassuring defaults."""
    try:
        health = json.loads(Path(path).read_text())
        if not isinstance(health, dict) or health["run_id"] != Path(path).parent.name:
            raise ValueError("health report has the wrong run identity")
        if health["status"] not in ("starting", "running", "stopped", "incomplete", "failed"):
            raise ValueError("unknown run status")
        for field in ("started_us", "updated_us"):
            c.integer(health[field])
        if not isinstance(health["streams"], dict) or not health["streams"]:
            raise ValueError("missing stream diagnostics")
        for stream in health["streams"].values():
            if not isinstance(stream, dict) or not isinstance(stream["state"], str):
                raise ValueError("invalid stream diagnostics")
            for field in ("accepted", "written", "rejected", "disconnects", "max_interval_us",
                          "missing_agg_ids", "abnormal_quotes", "local_clock_backsteps", "queue_waits"):
                c.integer(stream[field])
            for field in ("first_local", "last_local", "last_written_local"):
                if stream.get(field) is not None:
                    c.integer(stream[field])
        return health
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"malformed health report: {path}") from exc


def expected_feeds(config):
    try:
        feeds = c.validate_feeds(c.Feed(**f) for f in config["feeds"])
        flush = config["flush_seconds"]
        if isinstance(flush, bool) or not math.isfinite(flush) or flush <= 0:
            raise ValueError("invalid flush interval")
        return {f.name for f in feeds}
    except (KeyError, TypeError) as exc:
        raise ValueError("malformed run configuration") from exc


def latest_health(output):
    current = c.current_run_dir(output)
    if current is not None:
        path = current / "health.json"
        return path, read_health(path)
    paths = sorted((Path(output) / "runs").glob("*/health.json"))
    if not paths:
        raise FileNotFoundError(f"No health report in {output}")
    path = paths[-1]
    return path, read_health(path)


def check_live(output, *, max_age=30, now_us=None):
    """Check heartbeat AND durable receipt on every configured feed, using wall-clock ages."""
    if isinstance(max_age, bool) or not math.isfinite(max_age) or max_age <= 0:
        raise ValueError("max_age must be finite and positive")
    path, health = latest_health(output)
    now = c.utc_us() if now_us is None else now_us
    config_path = path.with_name("config.json")
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    expected = expected_feeds(config) if config_path.exists() else {f.name for f in c.FEEDS}
    issues = []
    heartbeat_age = (now - health["updated_us"]) / 1e6
    if health["status"] != "running":
        issues.append(f'Run status is {health["status"]}')
    if not 0 <= heartbeat_age <= min(max_age, 15):
        issues.append(f"Health heartbeat age is {heartbeat_age:.1f}s")
    if set(health["streams"]) != expected:
        issues.append("Health report does not contain exactly the configured feeds")
    if health.get("disk_free_bytes", c.MIN_FREE_BYTES) < c.MIN_FREE_BYTES:
        issues.append("less than 512 MiB free disk space")
    for name in sorted(expected):
        stream = health["streams"].get(name, {})
        age = None if stream.get("last_local") is None else (now - stream["last_local"]) / 1e6
        if age is None or not 0 <= age <= max_age:
            issues.append(f"{name}: no recent valid receipt (age={age})")
        if stream.get("state") != "receiving":
            issues.append(f'{name}: state={stream.get("state", "missing")}')
        if stream.get("written", 0) == 0:
            issues.append(f"{name}: no persisted rows")
        if stream.get("written", 0) > stream.get("accepted", 0):
            issues.append(f"{name}: persisted count exceeds accepted count")
        difference = stream.get("last_exchange_difference_us")
        if difference is not None and abs(difference) > c.MAX_CLOCK_DIFFERENCE_US:
            issues.append(f"{name}: receive/event clocks differ by more than 5s (delay or clock skew)")
        written_ts = stream.get("last_written_local")
        allowance = max_age + config.get("flush_seconds", 30) + 10
        if written_ts is None or not 0 <= (now - written_ts) / 1e6 <= allowance:
            issues.append(f"{name}: no recent persisted receipt")
    return dict(ok=not issues, issues=issues, heartbeat_age_s=heartbeat_age,
                health_path=str(path.resolve()), config=config, health=health)


def audit(output, *, verify_data=False):
    """Audit all published file footers and saved raw examples. Safe while capture runs.

    Counts are a point-in-time view, not an uptime estimate. Unpublished in-memory
    rows are intentionally excluded. Missing agg IDs are observations, not proven loss.
    """
    output = Path(output)
    # Snapshot run status first: a live run may stop and flush while we scan files.
    # Only reconcile runs that were already stopped before the file inventory.
    reports, errors, warnings = [], [], []
    for path in sorted((output / "runs").glob("*/health.json")):
        try:
            report = read_health(path)
            config_path = path.with_name("config.json")
            expected = expected_feeds(json.loads(config_path.read_text())) if config_path.exists() else {f.name for f in c.FEEDS}
            if set(report["streams"]) != expected:
                raise ValueError("health stream identities disagree with the configured four feeds")
            reports.append((path, report))
        except (OSError, ValueError) as exc:
            errors.append(f"{path}: {exc}")
    known_runs = {report["run_id"]: report for _, report in reports}
    totals = defaultdict(lambda: dict(rows=0, files=0, bytes=0, first_local=None, last_local=None))
    persisted = defaultdict(lambda: defaultdict(int))
    allowed = {(f.venue, c.SYMBOL, f.stream) for f in (*c.FEEDS, *c.BYBIT_FEEDS)}
    files = sorted((output / "raw").glob("*/*/*/*/*/*.parquet"))
    for path in files:
        try:
            venue, symbol, stream, day, hour, _ = path.relative_to(output / "raw").parts
            parquet = pq.ParquetFile(path)
            if (venue, symbol, stream) not in allowed or parquet.schema_arrow != c.SCHEMAS[stream]:
                raise ValueError("unexpected symbol or schema")
            item = totals[f"{venue}_{stream}"]
            item["rows"] += parquet.metadata.num_rows
            item["files"] += 1
            item["bytes"] += path.stat().st_size
            index = parquet.schema_arrow.get_field_index("ts_local")
            for group in range(parquet.metadata.num_row_groups):
                row_group = parquet.metadata.row_group(group)
                run_stats = row_group.column(parquet.schema_arrow.get_field_index("run_id")).statistics
                if run_stats is None or not run_stats.has_min_max or run_stats.min != run_stats.max:
                    raise ValueError("missing or mixed run identifiers")
                run_id = run_stats.min
                if run_id not in known_runs or f"{venue}_{stream}" not in known_runs[run_id]["streams"]:
                    raise ValueError("file belongs to an unknown run or unexpected stream")
                optional = {"source_seq"}
                if venue == "binance_spot" and stream == "bookTicker":
                    optional |= {"ts_exchange", "ts_transaction"}
                for column in range(row_group.num_columns):
                    field = parquet.schema_arrow.names[column]
                    stat = row_group.column(column).statistics
                    if stat is None or (field not in optional and stat.null_count != 0):
                        raise ValueError(f"missing statistics or null required values: {field}")
                    if field in ("venue", "symbol", "stream"):
                        expected = {"venue": venue, "symbol": symbol, "stream": stream}[field]
                        if not stat.has_min_max or stat.min != expected or stat.max != expected:
                            raise ValueError(f"{field} values disagree with partition path")
                persisted[run_stats.min][f"{venue}_{stream}"] += row_group.num_rows
                stats = row_group.column(index).statistics
                if stats is None or not stats.has_min_max:
                    raise ValueError("missing receive-time statistics")
                lo, hi = stats.min, stats.max
                if c.partition(output, {"venue": venue, "symbol": symbol, "stream": stream,
                                        "ts_local": lo}) != path.parent or lo // 3_600_000_000 != hi // 3_600_000_000:
                    raise ValueError("rows cross their UTC-hour partition")
                item["first_local"] = lo if item["first_local"] is None else min(lo, item["first_local"])
                item["last_local"] = hi if item["last_local"] is None else max(hi, item["last_local"])
            if verify_data:
                for batch in parquet.iter_batches():
                    batch.validate(full=True)
        except (OSError, ValueError, KeyError) as exc:
            errors.append(f"{path}: {exc}")
    verified_examples = 0
    for path in sorted((output / "runs").glob("*/example-*.json")):
        try:
            example, row = c.load_saved_example(output, path)
            feed = next(f for f in (*c.FEEDS, *c.BYBIT_FEEDS)
                        if f.venue == row["venue"] and f.stream == row["stream"])
            decoded = c.interpret_frames(feed, example["raw"], row["ts_local"], row["run_id"], row["connection_id"])[0]
            if c.observe(decoded, c.StreamHealth()) != row:
                raise ValueError("raw message replay does not match Parquet")
            verified_examples += 1
        except (OSError, ValueError, KeyError, TypeError, IndexError, StopIteration) as exc:
            errors.append(f"{path}: {exc}")
    runs = []
    for path, report in reports:
        elapsed = max(0, (report["updated_us"] - report["started_us"]) / 1e6)
        if report["status"] in ("failed", "incomplete"):
            warnings.append(f'{report["run_id"]}: {report["status"]}; coverage is incomplete')
        if report["status"] in ("starting", "running") and c.utc_us()-report["updated_us"] > 60_000_000:
            warnings.append(f'{report["run_id"]}: stale unclosed run; possible crash or clock change')
        gaps = []
        events = path.with_name("events.jsonl")
        if events.exists():
            lines = events.read_text().splitlines(keepends=True)
            for index, line in enumerate(lines):
                try:
                    event = json.loads(line)
                except ValueError:
                    if index != len(lines)-1 or line.endswith("\n") or report["status"] not in ("starting", "running"):
                        errors.append(f"{events}: invalid JSON on line {index+1}")
                    continue
                if not isinstance(event, dict) or "event" not in event:
                    errors.append(f"{events}: invalid event on line {index+1}")
                    continue
                if event.get("event") == "first_valid" and event.get("preceding_local") is not None:
                    try:
                        start, end = c.integer(event["preceding_local"]), c.integer(event["first_local"])
                        gaps.append(dict(feed=event["feed"], start_us=start, end_us=end,
                                         seconds=(end-start) / 1e6))
                    except (ValueError, KeyError, TypeError) as exc:
                        errors.append(f"{events}: malformed reconnect event on line {index+1}: {exc}")
        if report["status"] in ("stopped", "incomplete"):
            for name, stream in report["streams"].items():
                actual = persisted[report["run_id"]].get(name, 0)
                if actual != stream["written"] or actual != stream["accepted"]:
                    errors.append(f'{report["run_id"]}/{name}: accepted/written/on-disk counts disagree')
                if stream["written"] and not (path.parent / f"example-{name}.json").exists():
                    errors.append(f'{report["run_id"]}/{name}: missing raw-example sidecar')
        runs.append(dict(run_id=report["run_id"], status=report["status"], elapsed_s=elapsed,
                         reconnect_gaps=gaps,
                         streams={name: dict(
                             written=s["written"], accepted=s["accepted"], rejected=s["rejected"],
                             on_disk_rows=persisted[report["run_id"]].get(name, 0),
                             accepted_not_on_disk=max(0, s["accepted"]-persisted[report["run_id"]].get(name, 0)),
                             received_rows_per_second=s["accepted"] / elapsed if elapsed else 0,
                             disconnects=s["disconnects"], max_interval_s=s["max_interval_us"] / 1e6,
                             missing_agg_ids=s["missing_agg_ids"], abnormal_quotes=s["abnormal_quotes"],
                             clock_backsteps=s["local_clock_backsteps"], queue_waits=s["queue_waits"])
                                  for name, s in report["streams"].items()}))
    partials = list((output / "raw").rglob("*.partial"))
    for path in partials:
        try:
            if time.time() - path.stat().st_mtime > 180:
                warnings.append(f"{path}: old unpublished partial file; inspect before removing")
        except FileNotFoundError:
            pass  # A live writer may have atomically published it since the scan.
    return dict(ok=bool(files) and not errors, streams=dict(totals), runs=runs,
                verified_examples=verified_examples, errors=errors,
                warnings=warnings, partial_files=len(partials), verified_data_pages=verify_data,
                note="First-to-last span is not continuous uptime; inspect runs and event logs for gaps.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--check-live", action="store_true")
    parser.add_argument("--max-age", type=float, default=30)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--verify-data", action="store_true", help="with --audit, decode all published data pages")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.max_age) or args.max_age <= 0:
        parser.error("--max-age must be finite and positive")
    if args.verify_data and not args.audit:
        parser.error("--verify-data requires --audit")
    try:
        result = audit(args.output, verify_data=args.verify_data) if args.audit else check_live(args.output, max_age=args.max_age)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps(dict(ok=False, issues=[str(exc)])) if args.json else f"UNHEALTHY: {exc}")
        return 1
    if args.json or args.audit:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        health = result["health"]
        print("HEALTHY" if result["ok"] else "UNHEALTHY", health["run_id"])
        print(f'{"Stream":30} {"State":14} {"Written":>10} {"Age (s)":>10}')
        for name, stream in health["streams"].items():
            age = "never" if stream["last_local"] is None else f'{(c.utc_us()-stream["last_local"])/1e6:.1f}'
            print(f'{name:30} {stream["state"]:14} {stream["written"]:10} {age:>10}')
        for issue in result["issues"]:
            print("-", issue)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
