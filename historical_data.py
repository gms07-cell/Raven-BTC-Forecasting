"""Free, calendar-selected historical inputs for D019; never fetch the live window.

Run: python historical_data.py fetch | prepare
All archives, metadata and derived arrays stay under ignored data/historical/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as csv

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/historical"
DATES = tuple(
    f"{year}-{month:02d}-01" for year in range(2022, 2025) for month in range(1, 13)
)
PLAN_SHA = "6f92c060878c4891e370a56316131a491f766b60d4d24d1d47c12ed6352dc24d"
SECOND = 1_000_000
DAY = 86_400 * SECOND
QUOTE_COLS = ("bid_price", "ask_price", "bid_amount", "ask_amount")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_plan():
    if digest(ROOT / ".runtime/research-plan.json") != PLAN_SHA:
        raise ValueError("Frozen D014 plan checksum changed; refusing historical study")


def bounds(day):
    if day not in DATES:
        raise ValueError(
            "Only preregistered 2022–2024 dates allowed; no archive overlap"
        )
    start = (
        int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp())
        * SECOND
    )
    if start + DAY >= 1796085600000000:
        raise ValueError("Archive touches live study")
    return start, start + DAY


def archive_path(day, venue, kind):
    bounds(day)
    if (venue, kind) not in (
        ("binance", "quotes"),
        ("bybit", "quotes"),
        ("bybit", "derivative_ticker"),
    ):
        raise ValueError("Venue/instrument mismatch")
    return DATA / "raw" / f"{day}-{venue}-{kind}.csv.gz"


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def download(url, path):
    """Bounded retries, finite timeouts, atomic publication and checked cache hashes."""
    path = Path(path)
    meta = path.with_suffix(path.suffix + ".json")
    if path.exists() and meta.exists():
        record = json.loads(meta.read_text())
        if record["url"] != url or digest(path) != record["sha256"]:
            raise ValueError(f"Cached source changed: {path}")
        return record
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    for attempt in range(3):
        try:
            with (
                urllib.request.urlopen(url, timeout=45) as response,
                tmp.open("wb") as out,
            ):
                if response.status != 200:
                    raise ValueError(f"Incomplete HTTP response {response.status}")
                length = response.headers.get("Content-Length")
                while block := response.read(256 * 1024):
                    out.write(block)
            if not tmp.stat().st_size or (length and tmp.stat().st_size != int(length)):
                raise ValueError("Truncated download")
            tmp.replace(path)
            record = dict(
                url=url,
                sha256=digest(path),
                bytes=path.stat().st_size,
                acquired_utc=datetime.now(timezone.utc).isoformat(),
            )
            atomic_json(meta, record)
            return record
        except Exception:
            tmp.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def fetch_day(day):
    start, end = bounds(day)
    records = []
    for venue, kind in [
        ("binance", "quotes"),
        ("bybit", "quotes"),
        ("bybit", "derivative_ticker"),
    ]:
        url = f"https://datasets.tardis.dev/v1/{venue}/{kind}/{day.replace('-', '/')}/BTCUSDT.csv.gz"
        records.append(download(url, archive_path(day, venue, kind)))
    url = (
        "https://api.bybit.com/v5/market/funding/history?category=linear&symbol=BTCUSDT"
        f"&startTime={start // 1000}&endTime={(end - 1) // 1000}&limit=200"
    )
    records.append(download(url, DATA / "raw" / f"{day}-funding.json"))
    print(f"Fetched {day}: {sum(r['bytes'] for r in records) / 1e6:.1f} MB", flush=True)
    return dict(day=day, files=records)


def checked_table(path, day, venue):
    """Validate identity and receipt order before returning any price columns."""
    table = csv.read_csv(
        path,
        convert_options=csv.ConvertOptions(
            column_types={
                "timestamp": pa.int64(),
                "local_timestamp": pa.int64(),
                "funding_timestamp": pa.int64(),
                **{
                    c: pa.float64() for c in (*QUOTE_COLS, "mark_price", "funding_rate")
                },
            }
        ),
    )
    if (
        table.num_rows == 0
        or table["exchange"].unique().to_pylist() != [venue]
        or table["symbol"].unique().to_pylist() != ["BTCUSDT"]
    ):
        raise ValueError(f"Wrong/empty instrument: {path}")
    ts = table["local_timestamp"].to_numpy()
    lo, hi = bounds(day)
    if (
        not np.isfinite(ts).all()
        or np.any((ts < lo) | (ts >= hi))
        or np.any(np.diff(ts) < 0)
    ):
        raise ValueError(f"Out-of-day or unordered receipt timestamps: {path}")
    return table


def asof(ts, values, grid, max_age_us):
    """Latest received state only; invalid states erase prior good states."""
    ts, values = np.asarray(ts), np.asarray(values, dtype=float).copy()
    if ts.size == 0 or not np.isfinite(ts).all() or np.any(np.diff(ts) < 0):
        raise ValueError("Empty/unordered timestamps")
    # Same receipt time with different content: unknown ordering at this clock resolution.
    ties = np.r_[False, np.diff(ts) == 0]
    conflict = ties & np.r_[False, np.any(values[1:] != values[:-1], axis=1)]
    if conflict.any():
        ambiguous = np.unique(ts[conflict])
        values[np.isin(ts, ambiguous)] = np.nan
    ix = np.searchsorted(ts, grid, side="right") - 1
    result = values[np.maximum(ix, 0)].copy()
    bad = (ix < 0) | (grid - ts[np.maximum(ix, 0)] > max_age_us)
    result[bad] = np.nan
    return result


def quote_array(table, grid):
    ts = table["local_timestamp"].to_numpy()
    values = np.column_stack([table[c].to_numpy() for c in QUOTE_COLS])
    bad = (
        ~np.isfinite(values).all(axis=1)
        | (values <= 0).any(axis=1)
        | (values[:, 0] >= values[:, 1])
    )
    values[bad] = np.nan
    result = asof(ts, values, grid, 2 * SECOND)
    exchange = table["timestamp"].to_numpy()
    if not np.isfinite(exchange).all():
        raise ValueError("Missing exchange timestamp (provider fallback is required)")
    ix = np.maximum(np.searchsorted(ts, grid, side="right") - 1, 0)
    exchange_age = grid - exchange[ix]
    source_stale = (exchange_age > 2 * SECOND) | (exchange_age < 0)
    additionally_excluded = source_stale & np.isfinite(result).all(axis=1)
    result[source_stale] = np.nan
    audit = dict(
        source_age_additional_grid_exclusions=int(additionally_excluded.sum()),
        receive_minus_exchange_over_2s_rows=int(((ts - exchange) > 2 * SECOND).sum()),
        rows=len(ts),
        invalid_quote_rows=int(bad.sum()),
        receipt_backsteps=0,
        same_receipt_timestamps=int((np.diff(ts) == 0).sum()),
        maximum_receipt_gap_s=float(np.diff(ts).max() / SECOND),
        receive_minus_exchange_s_quantiles=np.quantile(
            (ts - exchange) / SECOND, [0, 0.5, 0.99, 1]
        ).tolist(),
        valid_grid_points=int(np.isfinite(result).all(axis=1).sum()),
    )
    return result, audit


def settled_funding(day):
    body = json.loads((DATA / "raw" / f"{day}-funding.json").read_text())
    if body.get("retCode") != 0 or body["result"]["category"] != "linear":
        raise ValueError("Funding API failure or wrong market")
    lo, hi = bounds(day)
    rows = body["result"]["list"]
    if not rows or len(rows) >= 200:
        raise ValueError("Missing or potentially truncated funding history")
    out = []
    for row in rows:
        ts, rate = int(row["fundingRateTimestamp"]) * 1000, float(row["fundingRate"])
        if row["symbol"] != "BTCUSDT" or not lo <= ts < hi or not np.isfinite(rate):
            raise ValueError("Wrong funding identity/range/value")
        out.append((ts, rate))
    out.sort()
    if len({t for t, _ in out}) != len(out):
        raise ValueError("Duplicate funding settlements")
    return np.array(out)


def prepare_day(day):
    verify_plan()
    for path in [
        archive_path(day, v, k)
        for v, k in [
            ("binance", "quotes"),
            ("bybit", "quotes"),
            ("bybit", "derivative_ticker"),
        ]
    ] + [DATA / "raw" / f"{day}-funding.json"]:
        meta = json.loads(path.with_suffix(path.suffix + ".json").read_text())
        if digest(path) != meta["sha256"]:
            raise ValueError(f"Archive checksum mismatch: {path}")
    lo, hi = bounds(day)
    grid = np.arange(lo, hi, SECOND)
    arrays, audit = {}, {"date": day, "sources": {}}
    for venue in ("binance", "bybit"):
        path = archive_path(day, venue, "quotes")
        arrays[venue], audit[venue] = quote_array(checked_table(path, day, venue), grid)
        audit["sources"][path.name] = digest(path)
    path = archive_path(day, "bybit", "derivative_ticker")
    table = checked_table(path, day, "bybit")
    values = np.column_stack(
        [
            table[c].to_numpy()
            for c in ("funding_timestamp", "funding_rate", "mark_price")
        ]
    )
    values[(values[:, 2] <= 0) | ~np.isfinite(values[:, 2])] = np.nan
    arrays["ticker"] = asof(
        table["local_timestamp"].to_numpy(), values, grid, 5 * SECOND
    )
    arrays["funding"] = settled_funding(day)
    audit["sources"][path.name] = digest(path)
    path = DATA / "raw" / f"{day}-funding.json"
    audit["sources"][path.name] = digest(path)
    audit["funding_events"] = len(arrays["funding"])
    audit["ticker_valid_grid_points"] = int(
        np.isfinite(arrays["ticker"]).all(axis=1).sum()
    )
    common = np.isfinite(arrays["binance"]).all(axis=1) & np.isfinite(
        arrays["bybit"]
    ).all(axis=1)
    audit["common_quote_grid_points"] = int(common.sum())
    mid = arrays["binance"][:, :2].mean(axis=1)
    valid = mid[np.isfinite(mid)]
    audit["spot_price_min_max"] = [float(valid.min()), float(valid.max())]
    audit["spot_day_log_return_bp"] = float(1e4 * np.log(valid[-1] / valid[0]))
    changes = np.diff(np.log(mid))
    audit["spot_realized_vol_bp"] = float(1e4 * np.sqrt(np.nansum(changes**2)))
    arrays["grid"] = grid
    folder = DATA / "prepared"
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f"{day}.partial.npz"
    np.savez_compressed(tmp, **arrays)
    dest = folder / f"{day}.npz"
    tmp.replace(dest)
    audit["prepared_sha256"] = digest(dest)
    atomic_json(folder / f"{day}.json", audit)
    print(f"Prepared {day}: {common.sum()}/86400 matching fresh quotes", flush=True)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fetch", "prepare"])
    args = parser.parse_args()
    verify_plan()
    if args.action == "fetch":
        with ThreadPoolExecutor(max_workers=2) as pool:
            records = list(pool.map(fetch_day, DATES))
        atomic_json(DATA / "download-manifest.json", records)
    else:
        # Single worker limits RAM and contention with the live collector.
        records = [prepare_day(day) for day in DATES]
        atomic_json(DATA / "quality-report.json", records)


if __name__ == "__main__":
    main()
