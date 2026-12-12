"""D022 matched historical public-trade inputs, isolated from the live study.

2022–2024 development reuses D019 quotes read-only. 2025 is inaccessible until
an explicit local release manifest records frozen implementation hashes. All
prices, amounts, datasets and manifests remain under ignored local directories.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
from pyarrow import compute as pc
from pyarrow import csv

import historical_data as hd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/historical_extension"
DEVELOPMENT_DATES = hd.DATES
DEV_DATES = DEVELOPMENT_DATES
REPLICATION_DATES = tuple(f"2025-{month:02d}-01" for month in range(1, 13))
DATES = DEVELOPMENT_DATES + REPLICATION_DATES
RELEASE = ROOT / ".runtime/extension-replication-release.json"
REQUIRED_RELEASE_CODE = frozenset(
    {
        "extension_data.py",
        "extension_execution.py",
        "extension_research.py",
        "historical_data.py",
        "historical_research.py",
        "research.py",
    }
)
WINDOWS = (5, 30)
SILENCE_US = 30 * hd.SECOND
TRADE_COLUMNS = (
    "exchange",
    "symbol",
    "timestamp",
    "local_timestamp",
    "id",
    "side",
    "price",
    "amount",
)
ALLOWED_SOURCES = (
    ("binance", "trades"),
    ("bybit", "trades"),
    ("binance", "quotes"),
    ("bybit", "quotes"),
    ("bybit", "derivative_ticker"),
)


def date_bounds(day):
    """Dates alone are metadata. Actual access additionally calls authorize_day."""
    if day not in DATES:
        raise ValueError(
            "Only the registered first-of-month 2022–2025 dates are allowed"
        )
    lo = (
        int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp())
        * hd.SECOND
    )
    hi = lo + hd.DAY
    if hi >= 1796085600000000:
        raise ValueError("Archive intersects the live study")
    return lo, hi


def authorize_day(day):
    date_bounds(day)
    hd.verify_plan()
    if day in REPLICATION_DATES:
        if not RELEASE.is_file():
            raise PermissionError(
                "2025 replication is sealed until implementation is frozen and released"
            )
        release = json.loads(RELEASE.read_text())
        if (
            release.get("protocol") != "D022"
            or release.get("released") is not True
            or release.get("dates") != list(REPLICATION_DATES)
        ):
            raise PermissionError("Invalid replication release manifest")
        hashes = release.get("code_sha256", {})
        if not isinstance(hashes, dict) or not REQUIRED_RELEASE_CODE.issubset(hashes):
            raise PermissionError("Replication release omits required code hashes")
        if hashes.get("extension_data.py") != hd.digest(Path(__file__)):
            raise PermissionError(
                "Data implementation differs from the frozen replication release"
            )
        for name, expected in hashes.items():
            path = ROOT / name
            if (
                path.resolve().parent != ROOT.resolve()
                or not path.is_file()
                or hd.digest(path) != expected
            ):
                raise PermissionError(f"Frozen replication code changed: {name}")
        report_name = release.get("development_report")
        if not isinstance(report_name, str) or not report_name:
            raise PermissionError("Replication release omits the development report")
        report_path = Path(report_name)
        if report_path.is_absolute() or ".." in report_path.parts:
            raise PermissionError(
                "Development report must be a relative workspace path"
            )
        report_path = (ROOT / report_path).resolve()
        if (
            not report_path.is_relative_to(ROOT.resolve())
            or not report_path.is_file()
            or hd.digest(report_path) != release.get("development_report_sha256")
        ):
            raise PermissionError("Frozen development report missing or changed")
        report = json.loads(report_path.read_text())
        if (
            report.get("protocol") != "D022"
            or report.get("phase") != "development"
            or report.get("selection", {}).get("stage_claims") != 20
            or report.get("holdout_value_reads") != 0
        ):
            raise PermissionError("Invalid frozen development report")
    return date_bounds(day)


def raw_path(day, venue, kind):
    date_bounds(day)
    if (venue, kind) not in ALLOWED_SOURCES:
        raise ValueError("Wrong venue, instrument or dataset")
    return DATA / "raw" / f"{day}-{venue}-{kind}.csv.gz"


def source_record(path):
    path = Path(path)
    record = json.loads(path.with_suffix(path.suffix + ".json").read_text())
    if hd.digest(path) != record["sha256"]:
        raise ValueError(f"Archive hash mismatch: {path}")
    return {"path": str(path.relative_to(ROOT)), **record}


def fetch_day(day):
    lo, hi = authorize_day(day)
    items = [("binance", "trades"), ("bybit", "trades")]
    if day in REPLICATION_DATES:
        items += [
            ("binance", "quotes"),
            ("bybit", "quotes"),
            ("bybit", "derivative_ticker"),
        ]
    records = []
    for venue, kind in items:
        url = f"https://datasets.tardis.dev/v1/{venue}/{kind}/{day.replace('-', '/')}/BTCUSDT.csv.gz"
        path = raw_path(day, venue, kind)
        hd.download(url, path)
        records.append(source_record(path))
    if day in REPLICATION_DATES:
        url = (
            "https://api.bybit.com/v5/market/funding/history?category=linear&symbol=BTCUSDT"
            f"&startTime={lo // 1000}&endTime={(hi - 1) // 1000}&limit=200"
        )
        path = DATA / "raw" / f"{day}-funding.json"
        hd.download(url, path)
        records.append(source_record(path))
    print(
        f"Fetched extension {day}: {sum(x['bytes'] for x in records) / 1e6:.1f} MB",
        flush=True,
    )
    return {"date": day, "files": records}


def checked_csv(path, day, venue, columns=None):
    """Identity/receipt checks apply before any arrays are returned to models."""
    lo, hi = authorize_day(day)
    if venue not in ("binance", "bybit"):
        raise ValueError("Wrong venue")
    types = {
        "timestamp": pa.int64(),
        "local_timestamp": pa.int64(),
        "id": pa.string(),
        "side": pa.string(),
        "funding_timestamp": pa.int64(),
        **{
            key: pa.float64()
            for key in (*hd.QUOTE_COLS, "price", "amount", "funding_rate", "mark_price")
        },
    }
    options = csv.ConvertOptions(column_types=types, include_columns=columns)
    table = csv.read_csv(
        path, read_options=csv.ReadOptions(use_threads=False), convert_options=options
    )
    if (
        not table.num_rows
        or table["exchange"].unique().to_pylist() != [venue]
        or table["symbol"].unique().to_pylist() != ["BTCUSDT"]
    ):
        raise ValueError("Wrong or empty source instrument")
    ts = table["local_timestamp"].to_numpy()
    ex = table["timestamp"].to_numpy()
    if (
        not np.isfinite(ts).all()
        or not np.isfinite(ex).all()
        or np.any((ts < lo) | (ts >= hi))
        or np.any(np.diff(ts) < 0)
    ):
        raise ValueError("Missing, out-of-day or unordered source timestamps")
    return table


def quote_ages(table, grid, quote_values):
    ts = table["local_timestamp"].to_numpy()
    ex = table["timestamp"].to_numpy()
    ix = np.searchsorted(ts, grid, side="right") - 1
    safe = np.maximum(ix, 0)
    ages = np.column_stack(
        [(grid - ts[safe]) / hd.SECOND, (grid - ex[safe]) / hd.SECOND]
    )
    ages[(ix < 0) | ~np.isfinite(quote_values).all(axis=1)] = np.nan
    return ages


def _funding(day):
    lo, hi = authorize_day(day)
    path = DATA / "raw" / f"{day}-funding.json"
    source_record(path)
    body = json.loads(path.read_text())
    if body.get("retCode") != 0 or body["result"]["category"] != "linear":
        raise ValueError("Wrong/failed funding response")
    rows = body["result"]["list"]
    if not rows or len(rows) >= 200:
        raise ValueError("Missing or truncated funding history")
    out = []
    for row in rows:
        ts, rate = int(row["fundingRateTimestamp"]) * 1000, float(row["fundingRate"])
        if row["symbol"] != "BTCUSDT" or not lo <= ts < hi or not np.isfinite(rate):
            raise ValueError("Funding identity, timestamp or rate invalid")
        out.append((ts, rate))
    out.sort()
    if len({ts for ts, _ in out}) != len(out):
        raise ValueError("Duplicate funding settlement")
    return np.asarray(out, dtype=float)


def base_day(day):
    lo, hi = authorize_day(day)
    grid = np.arange(lo, hi, hd.SECOND)
    if day in DEVELOPMENT_DATES:
        path = hd.DATA / "prepared" / f"{day}.npz"
        audit = json.loads(path.with_suffix(".json").read_text())
        if hd.digest(path) != audit["prepared_sha256"]:
            raise ValueError("Existing historical quote arrays changed")
        with np.load(path, allow_pickle=False) as file:
            arrays = {
                key: file[key]
                for key in ("grid", "binance", "bybit", "ticker", "funding")
            }
        if not np.array_equal(arrays["grid"], grid):
            raise ValueError("Existing historical quote day mismatch")
        provenance = {
            "reused_prepared_path": str(path.relative_to(ROOT)),
            "reused_prepared_sha256": hd.digest(path),
            "quote_quality": audit,
        }
        for venue in ("binance", "bybit"):
            path = hd.archive_path(day, venue, "quotes")
            record = source_record(path)
            if audit["sources"][path.name] != record["sha256"]:
                raise ValueError("Existing quote raw and prepared provenance disagree")
            table = checked_csv(
                path, day, venue, ["exchange", "symbol", "timestamp", "local_timestamp"]
            )
            arrays[f"{venue}_age"] = quote_ages(table, grid, arrays[venue])
        return arrays, provenance
    arrays, provenance = {"grid": grid}, {"quote_quality": {}, "sources": {}}
    for venue in ("binance", "bybit"):
        path = raw_path(day, venue, "quotes")
        provenance["sources"][path.name] = source_record(path)["sha256"]
        table = checked_csv(path, day, venue)
        arrays[venue], provenance["quote_quality"][venue] = hd.quote_array(table, grid)
        arrays[f"{venue}_age"] = quote_ages(table, grid, arrays[venue])
    path = raw_path(day, "bybit", "derivative_ticker")
    provenance["sources"][path.name] = source_record(path)["sha256"]
    table = checked_csv(path, day, "bybit")
    values = np.column_stack(
        [
            table[key].to_numpy()
            for key in ("funding_timestamp", "funding_rate", "mark_price")
        ]
    )
    values[(values[:, 2] <= 0) | ~np.isfinite(values[:, 2])] = np.nan
    arrays["ticker"] = hd.asof(
        table["local_timestamp"].to_numpy(), values, grid, 5 * hd.SECOND
    )
    arrays["funding"] = _funding(day)
    funding_path = DATA / "raw" / f"{day}-funding.json"
    provenance["sources"][funding_path.name] = source_record(funding_path)["sha256"]
    return arrays, provenance


def _complete_history(valid, seconds):
    """Causal grid history [t-seconds,t], requiring a full within-day window."""
    valid = np.asarray(valid, dtype=bool)
    idx = np.arange(len(valid))
    begin = idx - seconds
    bad = np.r_[0, np.cumsum(~valid)]
    return (begin >= 0) & (bad[idx + 1] == bad[np.maximum(begin, 0)])


def trade_windows(table, grid, quote_valid, venue):
    """First-receipt signed BTC in (t-window,t], with causal quality masks.

    Public CSV Bybit trades omit the block-trade flag. We cannot reproduce the
    live feed's block exclusion; this is a public-trade-volume proxy. Numeric
    Binance trade IDs can reveal gaps; opaque Bybit IDs cannot prove coverage.
    """
    if venue not in ("binance", "bybit") or tuple(table.column_names) != TRADE_COLUMNS:
        raise ValueError("Unexpected trade schema or venue")
    if len(grid) < 2 or np.any(np.diff(grid) != hd.SECOND):
        raise ValueError("Expected a one-second grid")
    if len(quote_valid) != len(grid):
        raise ValueError("Quote validity/grid mismatch")
    if table["id"].null_count or table["side"].null_count:
        raise ValueError("Missing trade identity or side")
    ts = table["local_timestamp"].to_numpy()
    exchange = table["timestamp"].to_numpy()
    price = table["price"].to_numpy()
    qty = table["amount"].to_numpy()
    if (
        not len(ts)
        or not np.isfinite(ts).all()
        or not np.isfinite(exchange).all()
        or np.any(np.diff(ts) < 0)
    ):
        raise ValueError("Empty/missing/unordered trade timestamps")
    if (
        not np.isfinite(price).all()
        or not np.isfinite(qty).all()
        or np.any(price <= 0)
        or np.any(qty <= 0)
    ):
        raise ValueError("Nonpositive/nonfinite trade price or BTC quantity")
    if table["exchange"].unique().to_pylist() != [venue] or table[
        "symbol"
    ].unique().to_pylist() != ["BTCUSDT"]:
        raise ValueError("Wrong trade market identity")
    encoded = table["id"].combine_chunks().dictionary_encode()
    if pc.any(pc.equal(encoded.dictionary, "")).as_py():
        raise ValueError("Empty trade ID")
    codes = encoded.indices.to_numpy()
    _, first = np.unique(codes, return_index=True)
    anchor = first[codes]
    sides = table["side"].combine_chunks().dictionary_encode()
    side_names = sides.dictionary.to_pylist()
    if not set(side_names) <= {"buy", "sell", "unknown"}:
        raise ValueError("Unknown aggressor-side encoding")
    side_codes = sides.indices.to_numpy()
    sign_map = np.array(
        [1 if s == "buy" else -1 if s == "sell" else 0 for s in side_names]
    )
    sign = sign_map[side_codes]
    duplicate = np.arange(len(ts)) != anchor
    conflict = duplicate & (
        (exchange != exchange[anchor])
        | (price != price[anchor])
        | (qty != qty[anchor])
        | (sign != sign[anchor])
    )
    if conflict.any():
        raise ValueError("Conflicting duplicate trade ID")
    keep = np.sort(first)
    ts, exchange, qty, sign = ts[keep], exchange[keep], qty[keep], sign[keep]
    late = (ts - exchange > 2 * hd.SECOND) | (ts < exchange)
    anomaly = late | (sign == 0)
    gaps = older = missing_ids = 0
    if venue == "binance":
        try:
            dictionary = encoded.dictionary.cast(pa.int64()).to_numpy()
        except (pa.ArrowInvalid, pa.ArrowNotImplementedError) as e:
            raise ValueError("Binance individual trade IDs must be integers") from e
        if np.any(dictionary < 0) or len(np.unique(dictionary)) != len(dictionary):
            raise ValueError("Ambiguous Binance numeric IDs")
        numbers = dictionary[codes[keep]]
        previous = np.r_[numbers[0] - 1, np.maximum.accumulate(numbers)[:-1]]
        jump = numbers > previous + 1
        old = numbers < previous
        gaps, older = int(jump.sum()), int(old.sum())
        missing_ids = int(np.sum(numbers[jump] - previous[jump] - 1))
        anomaly |= jump | old
    good_ts = ts[~anomaly]
    if not len(good_ts):
        raise ValueError("No valid timely trades")
    last = np.searchsorted(good_ts, grid, side="right") - 1
    quiet = (last < 0) | (grid - good_ts[np.maximum(last, 0)] > SILENCE_US)
    observed_good = np.asarray(quote_valid, dtype=bool) & ~quiet
    bad_ts = ts[anomaly]
    size = np.where(anomaly, 0.0, qty)
    signed = size * sign
    cum_total, cum_signed = np.r_[0.0, np.cumsum(size)], np.r_[0.0, np.cumsum(signed)]
    high = np.searchsorted(ts, grid, side="right")
    values = {
        key: np.full((len(grid), len(WINDOWS)), np.nan)
        for key in ("signed", "total", "flow", "count")
    }
    validity = np.zeros((len(grid), len(WINDOWS)), dtype=bool)
    for column, seconds in enumerate(WINDOWS):
        start = grid - seconds * hd.SECOND
        low = np.searchsorted(ts, start, side="right")
        bad_count = np.searchsorted(bad_ts, grid, side="right") - np.searchsorted(
            bad_ts, start, side="right"
        )
        valid = (
            _complete_history(observed_good, seconds)
            & (bad_count == 0)
            & (start >= good_ts[0])
        )
        total, net = (
            cum_total[high] - cum_total[low],
            cum_signed[high] - cum_signed[low],
        )
        imbalance = np.divide(net, total, out=np.zeros_like(net), where=total > 0)
        values["signed"][valid, column] = net[valid]
        values["total"][valid, column] = total[valid]
        values["flow"][valid, column] = np.clip(imbalance[valid], -1.0, 1.0)
        values["count"][valid, column] = (high - low)[valid]
        validity[:, column] = valid
    audit = dict(
        raw_rows=table.num_rows,
        unique_rows=len(ts),
        duplicate_rows=int(duplicate.sum()),
        conflicting_duplicates=0,
        receipt_backsteps=0,
        late_or_future_exchange_rows=int(late.sum()),
        unknown_side_rows=int((sign == 0).sum()),
        numeric_id_gap_events=gaps,
        missing_numeric_ids=missing_ids,
        older_unseen_ids=older,
        maximum_receipt_gap_s=float(np.diff(ts).max() / hd.SECOND)
        if len(ts) > 1
        else None,
        receipt_gaps_over_30s=int((np.diff(ts) > SILENCE_US).sum()),
        silence_invalid_grid_points=int(quiet.sum()),
        eligible_5s=int(validity[:, 0].sum()),
        eligible_30s=int(validity[:, 1].sum()),
        unit="BTC",
        windows_seconds=list(WINDOWS),
        side="liquidity taker",
        block_trade_flag_available=False,
        limitation="Bybit public-volume proxy may contain block trades; quiet periods are conservatively masked, not proven outages; UUIDs do not prove complete coverage.",
    )
    values["trade_valid"] = validity
    return values, audit


def prepare_day(day):
    authorize_day(day)
    folder = DATA / "prepared"
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f"{day}.npz"
    meta_path = folder / f"{day}.json"
    if dest.exists() or meta_path.exists():
        if not dest.exists() or not meta_path.exists():
            raise ValueError(
                "Incomplete prepared publication; preserve and investigate before retrying"
            )
        audit = json.loads(meta_path.read_text())
        if audit["preparer_code_sha256"] != hd.digest(Path(__file__)):
            raise ValueError(
                "Prepared input version differs; preserve it before a new preparation"
            )
        if hd.digest(dest) != audit["prepared_sha256"]:
            raise ValueError("Prepared extension data changed")
        for source in audit["trade_sources"]:
            if hd.digest(ROOT / source["path"]) != source["sha256"]:
                raise ValueError("Trade source changed after preparation")
        return audit
    arrays, provenance = base_day(day)
    audit = {
        "date": day,
        "phase": "development" if day in DEVELOPMENT_DATES else "replication",
        "plan_sha256": hd.PLAN_SHA,
        "preparer_code_sha256": hd.digest(Path(__file__)),
        "historical_helper_sha256": hd.digest(ROOT / "historical_data.py"),
        "base_provenance": provenance,
        "trade_sources": [],
        "trades": {},
    }
    for venue in ("binance", "bybit"):
        path = raw_path(day, venue, "trades")
        audit["trade_sources"].append(source_record(path))
        table = checked_csv(path, day, venue, list(TRADE_COLUMNS))
        values, audit["trades"][venue] = trade_windows(
            table, arrays["grid"], np.isfinite(arrays[venue]).all(axis=1), venue
        )
        for key, array in values.items():
            arrays[f"{venue}_{key}"] = array
    temp = folder / f"{day}.partial.npz"
    np.savez_compressed(temp, **arrays)
    temp.replace(dest)
    audit["prepared_sha256"] = hd.digest(dest)
    audit["prepared_array_names"] = sorted(arrays)
    hd.atomic_json(meta_path, audit)
    print(
        f"Prepared extension {day}: 30s valid spot/perp {audit['trades']['binance']['eligible_30s']}/{audit['trades']['bybit']['eligible_30s']}",
        flush=True,
    )
    return audit


def validate_prepared_provenance(audit):
    if audit["preparer_code_sha256"] != hd.digest(Path(__file__)) or audit[
        "historical_helper_sha256"
    ] != hd.digest(ROOT / "historical_data.py"):
        raise ValueError("Prepared extension code provenance mismatch")
    for source in audit["trade_sources"]:
        if hd.digest(ROOT / source["path"]) != source["sha256"]:
            raise ValueError("Prepared trade source provenance mismatch")
    base = audit["base_provenance"]
    if "reused_prepared_path" in base:
        if (
            hd.digest(ROOT / base["reused_prepared_path"])
            != base["reused_prepared_sha256"]
        ):
            raise ValueError("Reused quote input provenance mismatch")
        sources, folder = base["quote_quality"]["sources"], hd.DATA / "raw"
    else:
        sources, folder = base["sources"], DATA / "raw"
    for filename, expected in sources.items():
        if hd.digest(folder / filename) != expected:
            raise ValueError("Prepared base source provenance mismatch")


def load_day(day):
    authorize_day(day)
    path = DATA / "prepared" / f"{day}.npz"
    audit = json.loads(path.with_suffix(".json").read_text())
    validate_prepared_provenance(audit)
    if hd.digest(path) != audit["prepared_sha256"]:
        raise ValueError("Prepared extension checksum mismatch")
    with np.load(path, allow_pickle=False) as f:
        arrays = {name: f[name] for name in f.files}
    lo, hi = date_bounds(day)
    if not np.array_equal(arrays["grid"], np.arange(lo, hi, hd.SECOND)):
        raise ValueError("Prepared extension dates changed")
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fetch", "prepare"])
    parser.add_argument(
        "--phase", choices=["development", "replication"], default="development"
    )
    args = parser.parse_args()
    dates = DEVELOPMENT_DATES if args.phase == "development" else REPLICATION_DATES
    for day in dates:
        authorize_day(day)
    if args.action == "fetch":
        with ThreadPoolExecutor(max_workers=2) as pool:
            rows = list(pool.map(fetch_day, dates))
        hd.atomic_json(DATA / f"{args.phase}-download-manifest.json", rows)
    else:
        rows = [prepare_day(day) for day in dates]
        hd.atomic_json(DATA / f"{args.phase}-quality-report.json", rows)


if __name__ == "__main__":
    main()
