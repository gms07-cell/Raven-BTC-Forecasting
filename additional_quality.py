"""Audit additional-feed timestamps/identity only, including quarantined files.

No API in this module permits reading payload/book columns. A healthy report is
operational evidence, not permission to inspect holdout values or fit models.
"""
import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq
import additional_collector as a


AUDIT_COLUMNS = {"feed", "run_id", "connection", "receipt_us", "mono_ns", "source_us", "valid", "event_type"}


def read_metadata(path, columns):
    if not set(columns) <= AUDIT_COLUMNS:
        raise ValueError("market-value columns are forbidden in this audit")
    return pq.ParquetFile(path).read(columns=columns)


def audit(output=a.DEFAULT_OUTPUT, minutes=15):
    if not 0 < minutes <= 120:
        raise ValueError("audit must be bounded to at most120 minutes")
    output = Path(output).resolve()
    health = a.metadata_status(output)
    now = health["checked_us"]
    cutoff = now - int(minutes * 60e6)
    summaries = {}
    previous_receipts = {}
    pending_files = []
    files_checked = 0
    errors = []
    # Only timestamps/identities/validity, never payload or reconstructed book.
    for path in sorted((output / "raw").glob("*/*/*/*/*.parquet")):
        pf = pq.ParquetFile(path)
        if pf.schema_arrow != a.SCHEMA:
            errors.append({"file": str(path), "error": "schema"})
            continue
        bounds = [pf.metadata.row_group(i).column(pf.schema_arrow.get_field_index("receipt_us")).statistics
                  for i in range(pf.metadata.num_row_groups)]
        if not bounds or any(s is None or not s.has_min_max for s in bounds):
            errors.append({"file": str(path), "error": "missing timestamp bounds"})
            continue
        if max(s.max for s in bounds) < cutoff:
            continue
        band, feed, *_ = path.relative_to(output / "raw").parts
        mono_bounds = [pf.metadata.row_group(i).column(pf.schema_arrow.get_field_index("mono_ns")).statistics
                       for i in range(pf.metadata.num_row_groups)]
        if any(stat is None or not stat.has_min_max for stat in mono_bounds):
            errors.append({"file": str(path), "error": "missing monotonic bounds"})
            continue
        pending_files.append((min(stat.min for stat in mono_bounds), str(path), band, feed))
    for _, filename, band, feed in sorted(pending_files):
        path = Path(filename)
        table = read_metadata(path, sorted(AUDIT_COLUMNS))
        files_checked += 1
        for row in table.to_pylist():
            if row["feed"] != feed or a.partition(row["receipt_us"], row["source_us"])[0] != band:
                errors.append({"file": str(path), "error": "identity or partition"})
                break
            if row["run_id"] != health["run_id"] or row["receipt_us"] < cutoff:
                continue
            summary = summaries.setdefault(feed, {"rows": 0, "connection_ids": set(),
                "first_receipt_us": row["receipt_us"], "last_receipt_us": row["receipt_us"],
                "invalid_rows": 0, "receipt_backsteps": 0, "largest_receipt_interval_s": None,
                "source_timestamps": 0, "source_lag_over_2s": 0, "source_ahead_over_1s": 0,
                "event_types": {}})
            summary["rows"] += 1
            summary["connection_ids"].add(row["connection"])
            summary["invalid_rows"] += not row["valid"]
            wall = row["receipt_us"]
            summary["first_receipt_us"] = min(summary["first_receipt_us"], wall)
            summary["last_receipt_us"] = max(summary["last_receipt_us"], wall)
            if feed in previous_receipts:
                gap = wall - previous_receipts[feed]
                summary["receipt_backsteps"] += gap < 0
                summary["largest_receipt_interval_s"] = max(summary["largest_receipt_interval_s"] or 0, gap / 1e6)
            previous_receipts[feed] = wall
            if row["source_us"] is not None:
                lag = wall - row["source_us"]
                summary["source_timestamps"] += 1
                summary["source_lag_over_2s"] += lag > 2_000_000
                summary["source_ahead_over_1s"] += lag < -1_000_000
            kind = row["event_type"]
            summary["event_types"][kind] = summary["event_types"].get(kind, 0) + 1
    for summary in summaries.values():
        summary["connections"] = len(summary.pop("connection_ids"))
    return {"checked_us": now, "scope": "metadata only; current run within bounded interval",
            "minutes": minutes, "files_checked": files_checked, "errors": errors,
            "health": health, "feeds": summaries,
            "interpretation": "Funding settlement age and event-only silence are not transport outages. Source-age checks do not validate unseen market values."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=a.DEFAULT_OUTPUT)
    parser.add_argument("--minutes", type=float, default=15)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = audit(args.output, args.minutes)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=2))
    print(json.dumps({"files_checked": result["files_checked"], "errors": result["errors"],
                      "inventory": result["health"]["inventory"], "feeds": result["feeds"]}, indent=2))


if __name__ == "__main__":
    main()
