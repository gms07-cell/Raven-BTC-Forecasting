"""Independent, bounded public-data capture. Never reads original market files.

Raw payloads are opaque to operational reports. Holdout-overlapping receipts are
quarantined. No fitting, feature inspection or trading is implemented here.
Run with the existing .venv; this module does not change frozen dependencies.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import fcntl
import hashlib
import json
import os
from pathlib import Path
import plistlib
import random
import resource
import shutil
import signal
import time
import urllib.request
import uuid

import pyarrow as pa
import pyarrow.parquet as pq
from websockets.asyncio.client import connect
from additional_validation import rest_structure, ticker_structure, TICKER_FIELDS, inventory_status
from additional_routes import routes, STREAM_ROUTES, inventory as routed_inventory
from collector_timing import Timing

ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "data/additional"
HOLDOUT_END_US = 1796344800000000  # 2026-12-04T00:40:00Z
PLAN_SHA = "6f92c060878c4891e370a56316131a491f766b60d4d24d1d47c12ed6352dc24d"
MAX_FRAME = 4 * 1024 * 1024
MAX_QUEUE_BYTES = 32 * 1024 * 1024
SUPPLEMENTARY_CAP = 96 * 1024**3
INGRESS_WAIT_SECONDS = 2.0
SAFE_COLUMNS = ["feed", "run_id", "connection", "receipt_us", "mono_ns",
                "source_us", "valid", "flags", "sequence", "event_type"]
SCHEMA = pa.schema([
    ("feed", pa.string()), ("run_id", pa.string()), ("connection", pa.string()),
    ("receipt_us", pa.int64()), ("mono_ns", pa.int64()), ("source_us", pa.int64()),
    ("valid", pa.bool_()), ("flags", pa.string()), ("sequence", pa.string()),
    ("event_type", pa.string()), ("payload", pa.binary()), ("book", pa.binary()),
])
BINANCE_STREAMS = (
    "btcusdt@depth20@100ms", "ethusdt@bookTicker", "ethusdt@aggTrade",
    "ethbtc@bookTicker", "usdcusdt@bookTicker",
)
BYBIT_TOPICS = (
    "orderbook.50.BTCUSDT", "orderbook.1.ETHUSDT", "publicTrade.ETHUSDT",
    "tickers.BTCUSDT", "tickers.ETHUSDT",
    "allLiquidation.BTCUSDT", "allLiquidation.ETHUSDT",
)
OKX_ARGS = [{"channel": c, "instId": s} for s in ("BTC-USDT", "BTC-USDT-SWAP")
            for c in ("books5", "trades")]
ENDPOINTS = {
    "binance": "wss://data-stream.binance.vision/stream?streams=" + "/".join(BINANCE_STREAMS),
    "bybit": "wss://stream.bybit.com/v5/public/linear",
    "okx": "wss://ws.okx.com:8443/ws/v5/public",
    "polymarket": "wss://ws-subscriptions-clob.polymarket.com/ws/market",
}
DOCS = {
    "binance": "https://developers.binance.com/docs/binance-spot-api-docs/web-socket-streams",
    "bybit": "https://bybit-exchange.github.io/docs/v5/websocket/public/orderbook",
    "okx": "https://www.okx.com/docs-v5/en/",
    "polymarket": "https://docs.polymarket.com/market-data/realtime-data",
    "deribit": "https://docs.deribit.com/api-reference/market-data/public-get_book_summary_by_currency",
}


def now_us():
    return time.time_ns() // 1000


def json_bytes(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as handle:
        handle.write(json_bytes(value))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def partition(receipt_us, source_us=None):
    band = "quarantine" if (receipt_us < HOLDOUT_END_US or
                            source_us is not None and source_us < HOLDOUT_END_US) else "future_unreviewed"
    return band, datetime.fromtimestamp(receipt_us / 1e6, timezone.utc).strftime("%Y-%m-%d/%H")


def number(value, *, positive=False):
    try:
        result = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("invalid number") from exc
    if not result.is_finite() or result < 0 or (positive and result == 0):
        raise ValueError("invalid number")
    return result


def levels(values):
    if not isinstance(values, list) or len(values) > 1000:
        raise ValueError("invalid levels")
    result = {}
    for pair in values:
        if not isinstance(pair, list) or len(pair) < 2:
            raise ValueError("invalid level")
        price, size = number(pair[0], positive=True), number(pair[1])
        if price in result:
            raise ValueError("duplicate level")
        result[price] = size
    return result


class Book:
    """Bybit snapshot/delta reconstruction, scoped to one connection.

    u and seq are ordering IDs, NOT assumed contiguous. TCP/WebSocket recovery
    requires a new snapshot. This cannot prove the provider omitted no update.
    """
    def __init__(self):
        self.bids, self.asks = {}, {}
        self.last_u = self.last_seq = None
        self.valid = False

    def apply(self, packet):
        previously_valid = self.valid
        self.valid = False  # Any failed update invalidates this state until a snapshot.
        data = packet["data"]
        snapshot = packet["type"] == "snapshot"
        if packet["type"] not in ("snapshot", "delta"):
            raise ValueError("unknown book type")
        u, seq = int(data["u"]), int(data["seq"])
        if not snapshot and (not previously_valid or u == 1 or u <= self.last_u or seq <= self.last_seq):
            self.valid = False
            raise ValueError("book needs snapshot")
        bids = {} if snapshot else self.bids.copy()
        asks = {} if snapshot else self.asks.copy()
        for target, update in ((bids, levels(data["b"])), (asks, levels(data["a"]))):
            for price, size in update.items():
                if size == 0:
                    target.pop(price, None)
                else:
                    target[price] = size
        if not bids or not asks or max(bids) >= min(asks) or max(len(bids), len(asks)) > 100:
            self.valid = False
            raise ValueError("invalid reconstructed book")
        self.bids, self.asks = bids, asks
        self.last_u, self.last_seq, self.valid = u, seq, True
        return {"bids": [[str(p), str(q)] for p, q in sorted(bids.items(), reverse=True)],
                "asks": [[str(p), str(q)] for p, q in sorted(asks.items())]}


def source_time(packet):
    """Transport/provider time only; trade-specific times remain in raw payload."""
    if isinstance(packet, dict):
        for key in ("cts", "E", "ts", "timestamp"):
            value = packet.get(key)
            if value is not None:
                try:
                    value = int(value)
                    return value * 1000 if 10**11 < value < 10**14 else None
                except (ValueError, TypeError):
                    pass
    return None


def original_health_ok(root=ROOT):
    """Operational metadata only; tolerate a short recovery before pausing extras."""
    try:
        current = json.loads((root / "data/current_run.json").read_text())["run_id"]
        if not isinstance(current, str) or Path(current).name != current:
            return False
        health = json.loads((root / "data/runs" / current / "health.json").read_text())
        if health["status"] != "running" or not 0 <= now_us() - health["updated_us"] < 120_000_000:
            return False
        return len(health["streams"]) == 4 and all(
            s.get("last_written_local") is not None and 0 <= now_us() - s["last_written_local"] < 120_000_000
            for s in health["streams"].values())
    except (OSError, ValueError, KeyError, TypeError):
        return False


def classify(venue, packet, books, tokens=None):
    """Return identity/validity only to health; payloads never enter logs."""
    if not isinstance(packet, dict):
        raise ValueError("expected object")
    if venue == "binance":
        stream, data = packet["stream"], packet["data"]
        if stream not in BINANCE_STREAMS:
            raise ValueError("unexpected stream")
        if "depth20" in stream:
            bids, asks = levels(data["bids"]), levels(data["asks"])
            if not bids or not asks or max(len(bids), len(asks)) > 20 or max(bids) >= min(asks):
                raise ValueError("invalid depth snapshot")
            sequence = str(int(data["lastUpdateId"]))
        else:
            if data["s"].lower() != stream.split("@")[0]:
                raise ValueError("symbol mismatch")
            if "aggTrade" in stream:
                number(data["p"], positive=True); number(data["q"], positive=True)
                if not isinstance(data["m"], bool):
                    raise ValueError("invalid trade direction")
            else:
                if number(data["b"], positive=True) >= number(data["a"], positive=True):
                    raise ValueError("invalid top quote")
                number(data["B"]); number(data["A"])
            sequence = str(data.get("a", data.get("u", "")))
        return "binance_" + stream, data, "snapshot" if "depth20" in stream else stream.split("@")[1], sequence, None
    if venue == "bybit":
        topic, data = packet["topic"], packet["data"]
        if topic not in BYBIT_TOPICS:
            raise ValueError("unexpected topic")
        symbol = topic.split(".")[-1]
        for item in data if isinstance(data, list) else [data]:
            if item.get("s", item.get("symbol")) != symbol:
                raise ValueError("symbol mismatch")
            if topic.startswith("publicTrade."):
                number(item["p"], positive=True); number(item["v"], positive=True)
                if item["S"] not in ("Buy", "Sell") or not item.get("i"):
                    raise ValueError("invalid trade")
            if topic.startswith("allLiquidation."):
                number(item["p"], positive=True); number(item["v"], positive=True)
                if item["S"] not in ("Buy", "Sell"):
                    raise ValueError("invalid liquidation")
        book = None
        if topic.startswith("orderbook.50."):
            book = books.setdefault(topic, Book()).apply(packet)
        elif topic.startswith("orderbook.1."):
            b, a = levels(data["b"]), levels(data["a"])
            if packet["type"] != "snapshot" or len(b) != 1 or len(a) != 1 or max(b) >= min(a):
                raise ValueError("invalid top quote")
        elif topic.startswith("tickers."):
            ticker_structure(packet, books.setdefault("ticker:" + topic, {}))
        sequence = str(data.get("u", packet.get("cs", ""))) if isinstance(data, dict) else ""
        return "bybit_" + topic, packet, packet.get("type", "event"), sequence, book
    if venue == "okx":
        arg = packet["arg"]
        if arg not in OKX_ARGS or not isinstance(packet["data"], list) or not packet["data"]:
            raise ValueError("unexpected OKX stream")
        for item in packet["data"]:
            if arg["channel"] == "books5":
                b, a = levels(item["bids"]), levels(item["asks"])
                if not b or not a or max(b) >= min(a):
                    raise ValueError("invalid OKX snapshot")
            elif item["instId"] != arg["instId"]:
                raise ValueError("symbol mismatch")
            else:
                number(item["px"], positive=True); number(item["sz"], positive=True)
                if item["side"] not in ("buy", "sell"):
                    raise ValueError("invalid trade direction")
        return "okx_" + arg["instId"] + "_" + arg["channel"], packet["data"][0], packet.get("action", "event"), str(packet["data"][0].get("seqId", "")), None
    if venue == "polymarket":
        event = packet["event_type"]
        if event not in {"book", "price_change", "last_trade_price", "tick_size_change", "best_bid_ask", "market_resolved", "new_market"}:
            raise ValueError("unknown prediction event")
        ids = ([str(packet["asset_id"])] if "asset_id" in packet else
               [str(p["asset_id"]) for p in packet.get("price_changes", [])])
        if event not in {"new_market", "market_resolved"} and (not ids or not set(ids) <= set(tokens or ())):
            raise ValueError("unexpected outcome")
        if event == "book":
            for side in ("bids", "asks"):
                entries = packet[side]
                if not isinstance(entries, list) or len(entries) > 10000:
                    raise ValueError("invalid prediction book")
                for entry in entries:
                    if number(entry["price"]) > 1:
                        raise ValueError("invalid contract price")
                    number(entry["size"])
        elif event in ("price_change", "last_trade_price"):
            changes = packet["price_changes"] if event == "price_change" else [packet]
            for entry in changes:
                if number(entry["price"]) > 1 or entry["side"] not in ("BUY", "SELL"):
                    raise ValueError("invalid prediction trade/update")
                number(entry["size"])
        return "polymarket_" + event, packet, event, str(packet.get("hash", "")), None
    raise ValueError("unknown venue")


class Store:
    """Bounded ingress; one writer publishes compressed Parquet atomically."""
    def __init__(self, output, run_id, *, min_free=40 * 1024**3, max_total=40 * 1024**3,
                 ingress_wait=INGRESS_WAIT_SECONDS):
        if not 0 < ingress_wait <= 10:
            raise ValueError("ingress wait must be positive and bounded")
        self.output, self.run_id = Path(output), run_id
        self.queue = asyncio.Queue(maxsize=4096)
        self.queued_bytes = 0
        self.ingress_wait = ingress_wait
        self.capacity_changed = asyncio.Event()
        self.waiters = 0
        self.writer_error = None
        self.writer_running = False
        self.writer_closed = False
        self.last_capacity_failure = None
        self.enqueued_rows = 0
        self.flow = {"peak_queue_items": 0, "peak_pending_bytes": 0,
                     "backpressure_events": 0, "backpressure_seconds": 0.,
                     "max_backpressure_seconds": 0., "cancelled_ingress_waits": 0,
                     "batches_written": 0, "rows_written": 0,
                     "last_batch_rows": 0, "inflight_rows": 0,
                     "last_write_seconds": 0., "max_write_seconds": 0.,
                     "max_persist_delay_seconds": 0., "backpressure_by_feed": {}}
        self.health = defaultdict(lambda: {"received": 0, "written": 0, "invalid": 0,
                                           "last_receipt_us": None, "last_written_us": None})
        self.connections = {}
        self.quality = {}
        self.min_free, self.max_total = min_free, max_total
        self.total_bytes = sum(p.stat().st_size for p in self.output.glob("raw/**/*.parquet"))
        self.last_clock = {}
        self.clock_anomalies = 0
        self.timing = None

    def diagnostics(self):
        """Bounded, payload-free storage telemetry, including in-flight bytes."""
        return {**self.flow, "queue_items": self.queue.qsize(),
                "pending_bytes_including_batch": self.queued_bytes,
                "waiting_producers": self.waiters, "writer_running": self.writer_running,
                "writer_closed": self.writer_closed,
                "writer_error_type": None if self.writer_error is None else type(self.writer_error).__name__,
                "queue_item_limit": self.queue.maxsize, "queue_byte_limit": MAX_QUEUE_BYTES,
                "ingress_wait_limit_seconds": self.ingress_wait,
                "last_capacity_failure": self.last_capacity_failure}

    def capacity_failure(self, reason, feed, size):
        details = {"reason_code": reason, "feed": feed, "item_bytes": size,
                   "queue_items": self.queue.qsize(), "pending_bytes": self.queued_bytes,
                   "inflight_rows": self.flow["inflight_rows"],
                   "queue_item_limit": self.queue.maxsize, "queue_byte_limit": MAX_QUEUE_BYTES,
                   "wait_limit_seconds": self.ingress_wait}
        self.last_capacity_failure = details
        return ResourceLimit("bounded ingress " + reason, details=details)

    def note_structure(self, feed, details, receipt):
        state = self.quality.setdefault(feed, {"verified_messages": 0, "fields_last_seen_us": {}})
        state["verified_messages"] += 1
        state["last_verified_us"] = receipt
        state["required_fields_verified"] = details["required_fields_verified"]
        state["records_in_last_message"] = details["records"]
        for field in details.get("fields_present_this_message", details["required_fields_verified"]):
            state["fields_last_seen_us"][field] = receipt

    async def put(self, feed, connection, raw, receipt, mono, *, source=None, valid=True,
                  flags="", sequence="", event="raw", book=None):
        previous = self.last_clock.get(connection)
        if previous and (receipt < previous[0] or
                abs((receipt - previous[0]) * 1000 - (mono - previous[1])) > 1_000_000_000):
            self.clock_anomalies += 1
            flags = (flags + ";clock_discontinuity").strip(";")
        self.last_clock[connection] = (receipt, mono)
        if len(self.last_clock) > 1024:
            self.last_clock.pop(next(iter(self.last_clock)))
        raw = raw.encode() if isinstance(raw, str) else raw
        encoded_book = json_bytes(book) if book is not None else None
        size = len(raw) + len(encoded_book or b"") + 512
        if size > MAX_FRAME * 3 or size > MAX_QUEUE_BYTES:
            raise self.capacity_failure("oversize_item", feed, size)
        began = time.monotonic()
        waited = False
        try:
            while self.queued_bytes + size > MAX_QUEUE_BYTES or self.queue.full():
                if self.writer_error is not None:
                    raise RuntimeError("storage writer failed") from self.writer_error
                if self.writer_closed:
                    raise RuntimeError("storage writer is closed")
                if not waited:
                    waited = True
                    self.waiters += 1
                    self.flow["backpressure_events"] += 1
                    counts = self.flow["backpressure_by_feed"]
                    # Feed identities are from the finite configured inventory.
                    counts[feed] = counts.get(feed, 0) + 1
                self.capacity_changed.clear()
                remaining = self.ingress_wait - (time.monotonic() - began)
                if remaining <= 0:
                    raise self.capacity_failure("drain_timeout", feed, size)
                try:
                    await asyncio.wait_for(self.capacity_changed.wait(), remaining)
                except asyncio.TimeoutError:
                    raise self.capacity_failure("drain_timeout", feed, size) from None
        except asyncio.CancelledError:
            self.flow["cancelled_ingress_waits"] += int(waited)
            raise
        finally:
            if waited:
                self.waiters -= 1
                seconds = time.monotonic() - began
                self.flow["backpressure_seconds"] += seconds
                self.flow["max_backpressure_seconds"] = max(self.flow["max_backpressure_seconds"], seconds)
        if self.writer_error is not None:
            raise RuntimeError("storage writer failed") from self.writer_error
        if self.writer_closed:
            raise RuntimeError("storage writer is closed")
        if waited:
            flags = (flags + ";storage_backpressure").strip(";")
        row = dict(feed=feed, run_id=self.run_id, connection=connection,
                   receipt_us=receipt, mono_ns=mono, source_us=source, valid=valid,
                   flags=flags, sequence=sequence, event_type=event, payload=raw, book=encoded_book)
        self.queued_bytes += size
        self.queue.put_nowait((row, size))
        self.enqueued_rows += 1
        self.flow["peak_queue_items"] = max(self.flow["peak_queue_items"], self.queue.qsize())
        self.flow["peak_pending_bytes"] = max(self.flow["peak_pending_bytes"], self.queued_bytes)
        state = self.health[feed]
        state["received"] += 1
        state["invalid"] += not valid
        state["last_receipt_us"] = receipt
        # A coroutine need not suspend merely because its caller uses await.
        # Give the writer a turn during buffered frames and multi-event bursts.
        if self.enqueued_rows % 256 == 0:
            await asyncio.sleep(0)

    def write_batch(self, rows):
        if shutil.disk_usage(self.output).free < self.min_free or self.total_bytes >= self.max_total:
            raise ResourceLimit("disk reserve or collection cap reached")
        groups = defaultdict(list)
        for row in rows:
            groups[(*partition(row["receipt_us"], row["source_us"]), row["feed"])].append(row)
        results = []
        for (band, hour, feed), group in groups.items():
            folder = self.output / "raw" / band / feed / hour
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{group[0]['receipt_us']}-{uuid.uuid4().hex[:12]}.parquet"
            temporary = path.with_suffix(".partial")
            table = pa.Table.from_pylist(group, schema=SCHEMA)
            pq.write_table(table, temporary, compression="zstd", write_statistics=SAFE_COLUMNS)
            with temporary.open("rb") as handle:
                os.fsync(handle.fileno())
            os.replace(temporary, path)
            size = path.stat().st_size
            self.total_bytes += size
            results.append((feed, len(group), max(r["receipt_us"] for r in group), str(path)))
        return results

    async def writer(self):
        if self.writer_running or self.writer_closed:
            raise RuntimeError("only one writer may own this store")
        self.writer_running = True
        try:
            await self._write_loop()
        except BaseException as exc:
            self.writer_error = exc
            raise
        finally:
            self.writer_running = False
            self.writer_closed = True
            self.capacity_changed.set()  # Wake blocked producers on failure/exit.

    async def _write_loop(self):
        while True:
            first = await self.queue.get()
            self.capacity_changed.set()
            if first is None:
                self.queue.task_done()
                return
            batch = [first]
            batch_bytes = first[1]
            deadline = time.monotonic() + 10
            stopping = False
            while len(batch) < 10000 and batch_bytes < 8 * 1024**2:
                try:
                    # Do not create/schedule a new task for every queued row.
                    item = self.queue.get_nowait()
                except asyncio.QueueEmpty:
                    if self.waiters or time.monotonic() >= deadline:
                        break  # Release the bytes already in this batch first.
                    try:
                        item = await asyncio.wait_for(self.queue.get(), deadline - time.monotonic())
                    except asyncio.TimeoutError:
                        break
                self.capacity_changed.set()
                if item is None:
                    self.queue.task_done()
                    stopping = True
                    break
                batch.append(item)
                batch_bytes += item[1]
                if time.monotonic() >= deadline:
                    break
            self.flow["inflight_rows"] = len(batch)
            started = time.monotonic()
            results = await asyncio.to_thread(self.write_batch, [row for row, _ in batch])
            elapsed = time.monotonic() - started
            self.flow["last_write_seconds"] = elapsed
            self.flow["max_write_seconds"] = max(self.flow["max_write_seconds"], elapsed)
            self.flow["max_persist_delay_seconds"] = max(self.flow["max_persist_delay_seconds"],
                max(0., (now_us() - min(row["receipt_us"] for row, _ in batch)) / 1e6))
            self.flow["batches_written"] += 1
            self.flow["rows_written"] += len(batch)
            self.flow["last_batch_rows"] = len(batch)
            for feed, count, latest, path in results:
                state = self.health[feed]
                state["written"] += count
                state["last_written_us"] = latest
                state["last_file"] = path
            for _, size in batch:
                self.queued_bytes -= size
                self.queue.task_done()
            self.flow["inflight_rows"] = 0
            self.capacity_changed.set()
            if stopping:
                return

    async def drain(self, writer, timeout=45):
        """Bound the entire shutdown, including a full queue and a failed writer."""
        if writer.done():
            return await writer
        sentinel = asyncio.create_task(self.queue.put(None))
        began = time.monotonic()
        try:
            done, _ = await asyncio.wait((writer, sentinel), timeout=timeout,
                                         return_when=asyncio.FIRST_COMPLETED)
            if writer in done:
                return await writer
            if sentinel not in done:
                raise TimeoutError("writer shutdown could not enqueue sentinel")
            await asyncio.wait_for(asyncio.shield(writer), max(.001, timeout - (time.monotonic() - began)))
        finally:
            if not sentinel.done():
                sentinel.cancel()
            await asyncio.gather(sentinel, return_exceptions=True)


class ResourceLimit(RuntimeError):
    def __init__(self, message, details=None):
        super().__init__(message)
        self.details = details


def http_get(url):
    request = urllib.request.Request(url, headers={"User-Agent": "Raven-public-research/1.0"})
    start = now_us()
    with urllib.request.urlopen(request, timeout=15) as response:
        raw = response.read(MAX_FRAME + 1)
    receipt, mono = now_us(), time.monotonic_ns()
    if len(raw) > MAX_FRAME:
        raise ValueError("oversized HTTP response")
    return raw, receipt, mono, start


async def heartbeat(ws, venue):
    while True:
        await asyncio.sleep(10 if venue == "polymarket" else 15)
        if venue == "polymarket":
            await ws.send("PING")
        elif venue == "bybit":
            await ws.send('{"op":"ping"}')
        elif venue == "okx":
            await ws.send("ping")


async def websocket_feed(store, venue, tokens=None, *, endpoint=None, route_name=None,
                         subscriptions=None, allowed_streams=None, compression='deflate'):
    route_name = route_name or venue
    topics = BYBIT_TOPICS if subscriptions is None else tuple(subscriptions)
    delay = 1
    while True:
        connection = uuid.uuid4().hex
        state = store.connections[route_name] = {"state": "connecting", "connection": connection,
                                           "updated_us": now_us(), "venue": venue,
                                           "endpoint": endpoint or ENDPOINTS[venue]}
        books = {}
        outcome_books = set()
        try:
            async with connect(endpoint or ENDPOINTS[venue], open_timeout=15, close_timeout=3,
                               ping_interval=20, ping_timeout=20, max_size=MAX_FRAME,
                               max_queue=16, proxy=None, compression=compression) as ws:
                if venue == "bybit":
                    await ws.send(json.dumps({"op": "subscribe", "args": topics}))
                elif venue == "okx":
                    await ws.send(json.dumps({"op": "subscribe", "args": OKX_ARGS}))
                elif venue == "polymarket":
                    await ws.send(json.dumps({"type": "market", "assets_ids": sorted(tokens),
                                              "custom_feature_enabled": True}))
                state.update(state="connected", updated_us=now_us(), connected_us=now_us())
                if venue == "polymarket":
                    state.update(expected_outcomes=len(tokens), outcome_snapshots_seen=0)
                pinger = asyncio.create_task(heartbeat(ws, venue))
                try:
                    while True:
                        raw = await asyncio.wait_for(ws.recv(), 60)
                        receipt, mono = now_us(), time.monotonic_ns()
                        state["updated_us"] = receipt
                        if raw in ("PONG", "pong"):
                            continue
                        try:
                            packet = json.loads(raw)
                            packets = packet if isinstance(packet, list) else [packet]
                            for part in packets:
                                if isinstance(part, dict) and ("op" in part or "event" in part):
                                    if part.get("success") is False or part.get("event") == "error":
                                        raise ValueError("subscription rejected")
                                    if venue == "bybit" and part.get("op") == "subscribe" and part.get("success") is True:
                                        state["subscription_confirmed"] = True
                                    if venue == "okx" and part.get("event") == "subscribe":
                                        arg = part.get("arg")
                                        if arg not in OKX_ARGS:
                                            raise ValueError("unexpected subscription acknowledgement")
                                        acknowledgements = state.setdefault("acknowledged_channels", [])
                                        key = arg["instId"] + ":" + arg["channel"]
                                        if key not in acknowledgements:
                                            acknowledgements.append(key)
                                    await store.put(route_name + "_control", connection, json_bytes(part), receipt, mono, event="control")
                                    continue
                                if venue == "binance" and allowed_streams is not None and part.get("stream") not in allowed_streams:
                                    raise ValueError("unexpected stream on isolated route")
                                if venue == "bybit" and part.get("topic") not in topics:
                                    raise ValueError("unexpected topic on isolated route")
                                feed, data, event, sequence, book = classify(venue, part, books, tokens)
                                if venue == "bybit" and part["topic"].startswith("tickers."):
                                    store.note_structure(feed, {"records": 1, "required_fields_verified": sorted(TICKER_FIELDS),
                                                         "fields_present_this_message": sorted(TICKER_FIELDS & part["data"].keys())}, receipt)
                                if venue == "polymarket" and event == "book":
                                    outcome_books.add(str(part["asset_id"]))
                                    state["outcome_snapshots_seen"] = len(outcome_books)
                                source = source_time(data)
                                await store.put(feed, connection, json_bytes(part), receipt, mono,
                                                source=source, event=event, sequence=sequence, book=book)
                                if store.timing is not None:
                                    store.timing.observe(feed, venue, part, receipt, mono, time.monotonic_ns(),
                                                         source, connection, sequence)
                            state["state"] = "receiving"
                            delay = 1
                        except (ValueError, KeyError, TypeError, OverflowError):
                            await store.put(route_name + "_rejected", connection, raw, receipt, mono,
                                            valid=False, flags="schema_or_sequence_reject", event="rejected")
                            # Fresh connection guarantees snapshot recovery for delta books.
                            raise ValueError("payload rejected; resynchronise") from None
                finally:
                    pinger.cancel()
                    await asyncio.gather(pinger, return_exceptions=True)
        except ResourceLimit:
            raise
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            state.update(state="reconnecting", error_type=type(exc).__name__, updated_us=now_us())
            # No exception text: providers sometimes include payload/market values.
            await store.put(route_name + "_connection", connection,
                            json_bytes({"event": "disconnect", "error_type": type(exc).__name__}),
                            now_us(), time.monotonic_ns(), valid=False, flags="connection_gap", event="disconnect")
            await asyncio.sleep(delay + random.random())
            delay = min(delay * 2, 120)


def select_markets(events, now_seconds):
    """Deterministic identity/time selection, never liquidity or price selection."""
    selected = []
    for event in events:
        title = str(event.get("title", "")) + " " + str(event.get("slug", ""))
        if "bitcoin" not in title.lower() and "btc" not in title.lower():
            continue
        for market in event.get("markets", []):
            try:
                end = datetime.fromisoformat(market["endDate"].replace("Z", "+00:00")).timestamp()
                ids = market.get("clobTokenIds", [])
                ids = json.loads(ids) if isinstance(ids, str) else ids
                if market.get("closed") or market.get("active") is False or market.get("enableOrderBook") is False or market.get("acceptingOrders") is False or not now_seconds < end <= now_seconds + 86400 or len(ids) != 2:
                    continue
                if not all(str(i).isdigit() for i in ids) or len(set(ids)) != 2:
                    continue
                selected.append((end, str(market["id"]), [str(i) for i in ids]))
            except (KeyError, ValueError, TypeError):
                continue
    unique = {item[1]: item for item in selected}
    return sorted(unique.values())[:20]


async def prediction_markets(store):
    task, token_set = None, set()
    connection = uuid.uuid4().hex
    try:
        while True:
            try:
                current = time.time()
                # Exact rolling slugs plus a bounded catalogue search for thresholds.
                urls = []
                for duration in (300, 900):
                    base = int(current) // duration * duration
                    for offset in (-1, 0, 1):
                        urls.append(f"https://gamma-api.polymarket.com/events?slug=btc-updown-{duration // 60}m-{base + offset * duration}")
                urls.append("https://gamma-api.polymarket.com/public-search?q=bitcoin&events_status=active&limit_per_type=50")
                events = []
                for url in urls:
                    raw, receipt, mono, start = await asyncio.to_thread(http_get, url)
                    await store.put("polymarket_catalogue", connection, raw, receipt, mono,
                                    event="metadata", flags="request_start_us=" + str(start))
                    data = json.loads(raw)
                    events.extend(data if isinstance(data, list) else data.get("events", []))
                    await asyncio.sleep(0.15)
                selected = select_markets(events, current)
                new_tokens = {token for _, _, ids in selected for token in ids}
                await store.put("polymarket_subscription_manifest", connection,
                                json_bytes({"selected": selected, "tokens": sorted(new_tokens)}),
                                now_us(), time.monotonic_ns(), event="subscription_metadata")
                store.connections["polymarket_discovery"] = {"state": "discovered" if new_tokens else "no_eligible_contracts",
                                                             "updated_us": now_us(), "contracts": len(selected)}
                if new_tokens != token_set or task is None or task.done():
                    if task:
                        if task.done() and not task.cancelled() and task.exception():
                            raise task.exception()
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
                    token_set = new_tokens
                    task = asyncio.create_task(websocket_feed(store, "polymarket", token_set)) if token_set else None
            except ResourceLimit:
                raise
            except Exception as exc:
                store.connections["polymarket_discovery"] = {"state": "retrying", "error_type": type(exc).__name__, "updated_us": now_us()}
            await asyncio.sleep(60)
    finally:
        if task:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


REST_FEEDS = [
    ("deribit_BTC_options_summary", "https://www.deribit.com/api/v2/public/get_book_summary_by_currency?currency=BTC&kind=option", 120),
    ("okx_spot_instruments", "https://www.okx.com/api/v5/public/instruments?instType=SPOT&instId=BTC-USDT", 3600),
    ("okx_swap_instruments", "https://www.okx.com/api/v5/public/instruments?instType=SWAP&instId=BTC-USDT-SWAP", 3600),
] + [("bybit_" + symbol + "_settled_funding", "https://api.bybit.com/v5/market/funding/history?category=linear&symbol=" + symbol + "&limit=1", 900)
     for symbol in ("BTCUSDT", "ETHUSDT")]


async def rest_feed(store, feed, url, interval):
    connection = uuid.uuid4().hex
    delay = 15
    while True:
        try:
            raw, receipt, mono, start = await asyncio.to_thread(http_get, url)
            packet = json.loads(raw)
            details = None
            try:
                details = rest_structure(feed, packet)
                valid = True
            except (ValueError, KeyError, TypeError, OverflowError):
                valid = False
            await store.put(feed, connection, raw, receipt, mono, valid=valid, event="rest_snapshot",
                            source=None if details is None else details["source_us"],
                            flags="request_start_us=" + str(start) + ("" if valid else ";rest_schema_reject"))
            if details is not None:
                store.note_structure(feed, details, receipt)
            store.connections[feed] = {"state": "polling" if valid else "schema_error", "updated_us": receipt}
            delay = 15
            await asyncio.sleep(interval if valid else 120)
        except ResourceLimit:
            raise
        except Exception as exc:
            store.connections[feed] = {"state": "retrying", "error_type": type(exc).__name__, "updated_us": now_us()}
            await asyncio.sleep(delay)
            delay = min(delay * 2, 300)


@contextmanager
def output_lock(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "additional.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("additional collector already active") from None
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def metadata_status(output):
    """Only identity/timestamp/validity columns; never payload, book or prices."""
    output = Path(output).resolve()
    health = json.loads((output / "health.json").read_text())
    results = {}
    for feed, state in health["feeds"].items():
        if not state.get("last_file"):
            continue
        path = Path(state["last_file"]).resolve()
        if not path.resolve().is_relative_to(output.resolve() / "raw"):
            raise ValueError("file outside additional output")
        table = pq.ParquetFile(path).read(columns=["feed", "run_id", "receipt_us", "source_us", "valid"])
        values = table.to_pydict()
        if set(values["feed"]) != {feed} or set(values["run_id"]) != {health["run_id"]}:
            raise ValueError("persisted identity mismatch")
        band = path.relative_to(output / "raw").parts[0]
        if any(partition(t, s)[0] != band for t, s in zip(values["receipt_us"], values["source_us"])):
            raise ValueError("quarantine boundary mismatch")
        results[feed] = {"rows_this_run": state["written"], "latest_file_rows": table.num_rows,
                         "age_s": round((now_us() - max(values["receipt_us"])) / 1e6, 3),
                         "invalid_messages_this_run": state["invalid"],
                         "all_latest_valid": all(values["valid"]), "partition": band}
    inventory = routed_inventory(health, results, now_us())
    return {"checked_us": now_us(), "pid": health["pid"], "run_id": health["run_id"],
            "status": health["status"], "heartbeat_age_s": (now_us() - health["updated_us"]) / 1e6,
            "bytes_total": health["bytes_total"], "connections": health["connections"], "persisted": results,
            "inventory": inventory, "structure_checks": health.get("structure_checks", {}),
            "clock_anomalies": health.get("clock_anomalies", 0),
            "flow_control": health.get("flow_control", {}),
            "timing": health.get("timing", {}), "stream_routes": health.get("stream_routes", {})}


async def run(output, seconds=None):
    output = Path(output).resolve()
    if output == (ROOT / "data").resolve() or not output.is_relative_to(ROOT / "data"):
        raise ValueError("use a separate subdirectory of data")
    if hashlib.sha256((ROOT / ".runtime/research-plan.json").read_bytes()).hexdigest() != PLAN_SHA:
        raise ValueError("frozen plan checksum mismatch")
    with output_lock(output):
        if (output / "PAUSED_RESOURCE.json").exists():
            raise ResourceLimit("resource pause requires explicit review")
        if not original_health_ok():
            raise ResourceLimit("original collector health must be restored first")
        os.nice(10)
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
        store = Store(output, run_id, max_total=SUPPLEMENTARY_CAP)
        store.timing = Timing(output / "telemetry" / run_id)
        selected_routes = routes(BINANCE_STREAMS, BYBIT_TOPICS)
        service_raw = (output / "service.plist").read_bytes() if (output / "service.plist").exists() else None
        config = {"run_id": run_id, "started_us": now_us(), "pid": os.getpid(), "endpoints": ENDPOINTS,
                  "docs": DOCS, "rest_feeds": REST_FEEDS, "holdout_end_us": HOLDOUT_END_US,
                  "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "validation_sha256": hashlib.sha256((ROOT / "additional_validation.py").read_bytes()).hexdigest(),
                  "service_source_sha256": hashlib.sha256((ROOT / "additional_service.py").read_bytes()).hexdigest(),
                  "service_config_sha256": None if service_raw is None else hashlib.sha256(service_raw).hexdigest(),
                  "service_process_type": None if service_raw is None else plistlib.loads(service_raw).get("ProcessType"),
                  "dependency_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                        for name in ("additional_routes.py", "collector_timing.py")},
                  "routes": selected_routes, "stream_routes": STREAM_ROUTES,
                  "max_total_bytes": store.max_total, "disk_reserve_bytes": store.min_free,
                  "queue_limit_bytes": MAX_QUEUE_BYTES, "queue_limit_items": store.queue.maxsize,
                  "ingress_wait_seconds": store.ingress_wait,
                  "backpressure_policy": "bounded wait, unchanged byte/item caps, fail closed on sustained overload",
                  "purpose": "collection only; future_unreviewed is NOT modelling permission"}
        atomic_json(output / "runs" / run_id / "config.json", config)
        if service_raw is not None:
            (output / "runs" / run_id / "service.plist").write_bytes(service_raw)
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, stop.set)
        writer = asyncio.create_task(store.writer())
        producers = [asyncio.create_task(websocket_feed(store, venue, **options)) for venue, options in selected_routes]
        producers += [asyncio.create_task(store.timing.monitor())]
        producers += [asyncio.create_task(prediction_markets(store))]
        producers += [asyncio.create_task(rest_feed(store, *args)) for args in REST_FEEDS]
        status, failure = "running", None
        started = time.monotonic()
        previous_cpu, previous_wall = time.process_time(), started
        high_cpu_count = 0
        rss = 0
        try:
            while not stop.is_set() and (seconds is None or time.monotonic() - started < seconds):
                for task in [writer, *producers]:
                    if task.done():
                        task.result()
                        raise RuntimeError("collector task exited unexpectedly")
                wall, cpu = time.monotonic(), time.process_time()
                usage = (cpu - previous_cpu) / max(wall - previous_wall, 0.001)
                high_cpu_count = high_cpu_count + 1 if usage > 0.8 else 0
                previous_wall, previous_cpu = wall, cpu
                rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                if os.uname().sysname != "Darwin":
                    rss *= 1024
                if rss > 768 * 1024**2 or high_cpu_count >= 6:
                    raise ResourceLimit("memory or sustained CPU budget exceeded")
                if shutil.disk_usage(output).free < store.min_free or store.total_bytes >= store.max_total:
                    raise ResourceLimit("disk reserve or collection cap reached")
                if not original_health_ok():
                    raise ResourceLimit("original collector persisted health became stale")
                await store.timing.flush()
                atomic_json(output / "health.json", {"run_id": run_id, "pid": os.getpid(), "status": status,
                            "updated_us": now_us(), "feeds": dict(store.health), "connections": store.connections,
                            "bytes_total": store.total_bytes, "queued_bytes": store.queued_bytes,
                            "structure_checks": store.quality,
                            "clock_anomalies": store.clock_anomalies, "peak_rss_bytes": rss,
                            "flow_control": store.diagnostics(), "stream_routes": STREAM_ROUTES,
                            "timing": store.timing.summary()})
                try:
                    await asyncio.wait_for(stop.wait(), 5)
                except asyncio.TimeoutError:
                    pass
        except BaseException as exc:
            failure = exc
            status = "resource_paused" if isinstance(exc, ResourceLimit) else "failed"
            if isinstance(exc, ResourceLimit):
                atomic_json(output / "PAUSED_RESOURCE.json", {"at_us": now_us(), "reason": str(exc),
                    "details": exc.details, "flow_control_at_failure": store.diagnostics(),
                    "feed_counts_at_failure": {name: {k: state[k] for k in ("received", "written", "invalid")}
                                               for name, state in store.health.items()}})
        finally:
            for task in producers:
                task.cancel()
            await asyncio.gather(*producers, return_exceptions=True)
            try:
                await store.drain(writer, 45)
            except BaseException as exc:
                failure = failure or exc
                status = "failed"
            if status == "running":
                status = "stopped"
            await store.timing.flush()
            atomic_json(output / "health.json", {"run_id": run_id, "pid": os.getpid(), "status": status,
                        "updated_us": now_us(), "feeds": dict(store.health), "connections": store.connections,
                        "bytes_total": store.total_bytes, "queued_bytes": store.queued_bytes,
                        "structure_checks": store.quality,
                        "clock_anomalies": store.clock_anomalies, "peak_rss_bytes": rss,
                        "flow_control": store.diagnostics(), "stream_routes": STREAM_ROUTES,
                        "timing": store.timing.summary()})
        if failure:
            raise failure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "status"])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seconds", type=float)
    args = parser.parse_args()
    try:
        if args.action == "status":
            print(json.dumps(metadata_status(args.output), indent=2))
        else:
            asyncio.run(run(args.output, args.seconds))
    except ResourceLimit:
        print("Additional collection paused for resources; original collector untouched.")
        return 0
    except Exception as exc:
        print("Additional collector error type:", type(exc).__name__)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
