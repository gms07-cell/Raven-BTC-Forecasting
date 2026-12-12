"""Capture four BTCUSDT streams to Parquet (Python 3.11+, macOS/Linux).

Install the tested runtime with ``python -m pip install .``; run
``python collector.py --output data``. Use ``python data_quality.py --check-live``
to check all four feeds. Public market data only; no API key is needed.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import signal
import shutil
import sys
import time
import uuid
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

SYMBOL = "BTCUSDT"
MIN_FREE_BYTES = 512 * 1024 * 1024
MAX_CLOCK_DIFFERENCE_US = 5_000_000


@dataclass(frozen=True)
class Feed:
    venue: str
    stream: str
    url: str

    @property
    def name(self):
        return f"{self.venue}_{self.stream}"


FEEDS = (
    Feed("binance_spot", "bookTicker", "wss://data-stream.binance.vision:443/ws/btcusdt@bookTicker"),
    Feed("binance_spot", "aggTrade", "wss://data-stream.binance.vision:443/ws/btcusdt@aggTrade"),
    Feed("binance_um", "bookTicker", "wss://fstream.binance.com/public/ws/btcusdt@bookTicker"),
    Feed("binance_um", "aggTrade", "wss://fstream.binance.com/market/ws/btcusdt@aggTrade"),
)
BYBIT_FEEDS = FEEDS[:2] + (
    Feed("bybit_linear", "bookTicker", "wss://stream.bybit.com/v5/public/linear"),
    Feed("bybit_linear", "trade", "wss://stream.bybit.com/v5/public/linear"),
)


def validate_feeds(feeds):
    """A capture must contain exactly one of the two supported four-feed sets."""
    feeds = tuple(feeds)
    if (len(feeds) != 4 or any(not isinstance(f, Feed) for f in feeds) or
            set(feeds) not in (set(FEEDS), set(BYBIT_FEEDS))):
        raise ValueError("expected exactly the four Binance feeds or Binance spot plus Bybit perpetual")
    return feeds

COMMON = [
    ("venue", pa.string()), ("symbol", pa.string()), ("stream", pa.string()),
    ("ts_local", pa.int64()), ("ts_exchange", pa.int64()), ("ts_transaction", pa.int64()),
    ("run_id", pa.string()), ("connection_id", pa.int64()),
    ("id_status", pa.string()),
]
SCHEMAS = {
    "bookTicker": pa.schema(COMMON + [
        ("update_id", pa.int64()), ("bid_px", pa.float64()), ("bid_qty", pa.float64()),
        ("ask_px", pa.float64()), ("ask_qty", pa.float64()), ("quote_status", pa.string()),
    ]),
    "aggTrade": pa.schema(COMMON + [
        ("agg_id", pa.int64()), ("first_trade_id", pa.int64()), ("last_trade_id", pa.int64()),
        ("price", pa.float64()), ("qty", pa.float64()), ("is_buyer_maker", pa.bool_()),
        ("missing_agg_ids", pa.int64()),
    ]),
    "trade": pa.schema(COMMON + [
        ("trade_id", pa.string()), ("source_seq", pa.int64()),
        ("price", pa.float64()), ("qty", pa.float64()), ("is_buyer_maker", pa.bool_()),
        ("is_block_trade", pa.bool_()), ("is_rpi_trade", pa.bool_()),
    ]),
}


def utc_us():
    """Wall-clock microseconds since the Unix epoch."""
    return time.time_ns() // 1000


async def receive_message(socket):
    """The timestamp is taken immediately after recv(), before JSON decoding."""
    raw = await socket.recv()
    return raw, utc_us()


def integer(value):
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError(f"expected a nonnegative int64, got {value!r}")
    return value


def exchange_us(value):
    value = integer(value)
    if value > (2**63 - 1) // 1000:
        raise ValueError("exchange timestamp exceeds int64")
    return value * 1000  # Both selected exchanges send milliseconds on these endpoints.


def number(value):
    if not isinstance(value, (str, float, int)) or isinstance(value, bool):
        raise ValueError("expected a numeric price or size")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError("invalid price or size")
    return result


def interpret_message(feed, raw, ts_local, run_id, connection_id):
    """Decode one raw frame; retain the separate clocks and original market identifiers."""
    packet = json.loads(raw)
    if not isinstance(packet, dict) or packet.get("s") != SYMBOL:
        raise ValueError(f"expected a {SYMBOL} market-data message")
    spot_quote = feed.venue == "binance_spot" and feed.stream == "bookTicker"
    if packet.get("e", "bookTicker" if spot_quote else None) != feed.stream:
        raise ValueError(f"unexpected event type for {feed.name}")
    row = dict(venue=feed.venue, symbol=SYMBOL, stream=feed.stream, ts_local=ts_local,
               ts_exchange=exchange_us(packet["E"]) if "E" in packet or not spot_quote else None,
               ts_transaction=exchange_us(packet["T"]) if "T" in packet or not spot_quote else None,
               run_id=run_id, connection_id=connection_id)
    if feed.stream == "bookTicker":
        bid, ask = number(packet["b"]), number(packet["a"])
        bid_qty, ask_qty = number(packet["B"]), number(packet["A"])
        status = "normal"
        if min(bid, ask, bid_qty, ask_qty) == 0:
            status = "empty_side"
        elif bid >= ask:
            status = "locked" if bid == ask else "crossed"
        row.update(update_id=integer(packet["u"]), bid_px=bid, bid_qty=bid_qty,
                   ask_px=ask, ask_qty=ask_qty, quote_status=status)
    else:
        first, last = integer(packet["f"]), integer(packet["l"])
        if first > last or type(packet["m"]) is not bool:
            raise ValueError("invalid trade range or maker flag")
        price, qty = number(packet["p"]), number(packet["q"])
        if min(price, qty) <= 0:
            raise ValueError("nonpositive trade price or quantity")
        row.update(agg_id=integer(packet["a"]), first_trade_id=first, last_trade_id=last,
                   price=price, qty=qty, is_buyer_maker=packet["m"])
    return row


def bybit_topic(feed):
    return "orderbook.1.BTCUSDT" if feed.stream == "bookTicker" else "publicTrade.BTCUSDT"


def interpret_frames(feed, raw, ts_local, run_id, connection_id):
    """One Binance frame is one row; a Bybit trade frame can contain many trades.

    Bybit docs: https://bybit-exchange.github.io/docs/v5/websocket/public/orderbook
    and https://bybit-exchange.github.io/docs/v5/websocket/public/trade
    Control acknowledgements return no rows and never refresh the data watchdog.
    """
    if feed.venue != "bybit_linear":
        return [interpret_message(feed, raw, ts_local, run_id, connection_id)]
    packet = json.loads(raw)
    if not isinstance(packet, dict):
        raise ValueError("expected a Bybit object")
    if packet.get("op") in ("subscribe", "ping", "pong"):
        if packet.get("success") is False:
            raise OSError(f'Bybit rejected request: {packet.get("ret_msg")}')
        return []
    if packet.get("topic") != bybit_topic(feed) or packet.get("type") != "snapshot":
        raise ValueError("unexpected Bybit topic/type; level 1 must be a complete snapshot")
    common = dict(venue=feed.venue, symbol=SYMBOL, stream=feed.stream, ts_local=ts_local,
                  ts_exchange=exchange_us(packet["ts"]), run_id=run_id, connection_id=connection_id)
    data = packet["data"]
    if feed.stream == "bookTicker":
        if not isinstance(data, dict) or data.get("s") != SYMBOL:
            raise ValueError("unexpected Bybit quote symbol")
        sides = []
        for key in ("b", "a"):
            levels = data[key]
            if not isinstance(levels, list) or len(levels) > 1:
                raise ValueError("expected level 1 snapshot")
            if levels and (not isinstance(levels[0], list) or len(levels[0]) != 2):
                raise ValueError("invalid level 1 quote")
            sides.append([number(v) for v in levels[0]] if levels else [0.0, 0.0])
        (bid, bid_qty), (ask, ask_qty) = sides
        status = "normal"
        if min(bid, ask, bid_qty, ask_qty) == 0:
            status = "empty_side"
        elif bid >= ask:
            status = "locked" if bid == ask else "crossed"
        return [dict(common, ts_transaction=exchange_us(packet["cts"]),
                     update_id=integer(data["u"]), bid_px=bid, bid_qty=bid_qty,
                     ask_px=ask, ask_qty=ask_qty, quote_status=status)]
    if not isinstance(data, list) or not data:
        raise ValueError("expected a nonempty Bybit trade batch")
    rows = []
    for trade in data:
        if not isinstance(trade, dict) or trade.get("s") != SYMBOL or trade.get("S") not in ("Buy", "Sell"):
            raise ValueError("invalid Bybit trade symbol or taker side")
        if not isinstance(trade.get("i"), str) or not trade["i"]:
            raise ValueError("missing Bybit trade identifier")
        price, qty = number(trade["p"]), number(trade["v"])
        if min(price, qty) <= 0 or any(type(trade.get(k, False)) is not bool for k in ("BT", "RPI")):
            raise ValueError("invalid Bybit price, size or trade flag")
        rows.append(dict(common, ts_transaction=exchange_us(trade["T"]), trade_id=trade["i"],
                         source_seq=integer(trade["seq"]) if "seq" in trade else None,
                         price=price, qty=qty, is_buyer_maker=trade["S"] == "Sell",
                         is_block_trade=trade.get("BT", False), is_rpi_trade=trade.get("RPI", False)))
    return rows


@dataclass
class StreamHealth:
    state: str = "starting"
    connections: int = 0
    disconnects: int = 0
    frames: int = 0
    accepted: int = 0
    rejected: int = 0
    written: int = 0
    first_local: int | None = None
    last_local: int | None = None
    max_interval_us: int = 0
    local_clock_backsteps: int = 0
    id_high_water: int | None = None
    repeated_high_id: int = 0
    older_ids: int = 0
    agg_id_jumps: int = 0
    missing_agg_ids: int = 0
    abnormal_quotes: int = 0
    queue_waits: int = 0
    last_written_local: int | None = None
    last_exchange_difference_us: int | None = None
    min_exchange_difference_us: int | None = None
    max_exchange_difference_us: int | None = None
    last_error: str | None = None


def observe(row, health):
    """Retain repeats and older rows. Only aggTrade IDs support a gap count."""
    is_trade = row["stream"] == "aggTrade"
    individual_trade = row["stream"] == "trade"
    seq = None if individual_trade else (row["agg_id"] if is_trade else row["update_id"])
    previous = health.id_high_water
    missing = 0
    if individual_trade:
        # UUID trade IDs and cross sequences cannot prove a contiguous trade-ID gap.
        state = "not_sequenced"
    elif row.get("venue") == "bybit_linear" and seq == 1 and previous not in (None, 1):
        state = "reset"
        health.id_high_water = 1
    elif previous is None:
        state = "first"
    elif seq == previous:
        state = "repeat"
        health.repeated_high_id += 1
    elif seq < previous:
        state = "older"
        health.older_ids += 1
    elif is_trade and seq > previous + 1:
        state = "jump"
        missing = seq - previous - 1
        health.agg_id_jumps += 1
        health.missing_agg_ids += missing
    else:
        state = "forward"
    if not individual_trade and (previous is None or seq > previous):
        health.id_high_water = seq
    if is_trade:
        row["missing_agg_ids"] = missing
    elif not individual_trade and row["quote_status"] != "normal":
        health.abnormal_quotes += 1
    row["id_status"] = state
    ts = row["ts_local"]
    if row.get("ts_exchange") is not None:
        difference = ts - row["ts_exchange"]
        health.last_exchange_difference_us = difference
        health.min_exchange_difference_us = difference if health.min_exchange_difference_us is None else min(difference, health.min_exchange_difference_us)
        health.max_exchange_difference_us = difference if health.max_exchange_difference_us is None else max(difference, health.max_exchange_difference_us)
    if health.last_local is not None:
        delta = ts - health.last_local
        health.max_interval_us = max(health.max_interval_us, delta)
        health.local_clock_backsteps += int(delta < 0)
    else:
        health.first_local = ts
    health.last_local = ts
    health.accepted += 1
    return row


def partition(output, row):
    # Integer division avoids rounding into the next hour at a UTC boundary.
    hour = datetime.fromtimestamp(row["ts_local"] // 1_000_000, timezone.utc)
    return output / "raw" / row["venue"] / row["symbol"] / row["stream"] / hour.strftime("%Y-%m-%d/%H")


def write_part(output, rows):
    """Publish one partition atomically; a restart always gets a new filename."""
    if not rows:
        raise ValueError("cannot write an empty partition")
    first = rows[0]
    keys = ("venue", "symbol", "stream", "run_id")
    expected = tuple(first[key] for key in keys)
    allowed = {(f.venue, SYMBOL, f.stream) for f in (*FEEDS, *BYBIT_FEEDS)}
    if expected[:3] not in allowed:
        raise ValueError("unsupported venue/symbol/stream")
    schema = SCHEMAS[first["stream"]]
    for row in rows:
        if (tuple(row[key] for key in keys) != expected or
                integer(row["ts_local"]) // 3_600_000_000 != first["ts_local"] // 3_600_000_000):
            raise ValueError("a Parquet part must contain one venue, stream, run and receive hour")
        if set(row) != set(schema.names):
            raise ValueError("row fields do not match the storage schema")
    directory = partition(output, first)
    directory.mkdir(parents=True, exist_ok=True)
    name = f'{first["ts_local"]}-{uuid.uuid4().hex}.parquet'
    path = directory / name
    temporary = path.with_suffix(".partial")
    try:
        table = pa.Table.from_pylist(rows, schema=SCHEMAS[first["stream"]])
        with temporary.open("xb") as file:
            pq.write_table(table, file, compression="zstd")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
        if os.name == "posix":
            descriptor = os.open(directory, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def partition_entries(entries):
    groups = defaultdict(list)
    for row, raw in entries:
        key = (row["venue"], row["symbol"], row["stream"], row["ts_local"] // 3_600_000_000)
        groups[key].append((row, raw))
    return groups.values()


def save_group(output, entries):
    """Write one stream/hour group and identify the first raw example, if present."""
    rows = [row for row, _ in entries]
    path = write_part(output, rows)
    first = rows[0]
    sample = None
    for index, (row, raw) in enumerate(entries):
        if raw is not None:
            sample = dict(raw=raw, row=row, parquet=str(path.relative_to(output)), row_index=index)
            break
    return f'{first["venue"]}_{first["stream"]}', len(rows), sample


def write_json(path, value, *, durable=False):
    temporary = path.with_suffix(".tmp")
    try:
        with temporary.open("w", encoding="utf8") as file:
            json.dump(value, file, indent=2, allow_nan=False)
            file.write("\n")
            if durable:
                file.flush()
                os.fsync(file.fileno())
        os.replace(temporary, path)
        if durable and os.name == "posix":
            descriptor = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)


def current_run_dir(output):
    """Use publication order, not wall-clock sorting, to identify the current run."""
    output = Path(output)
    pointer = output / "current_run.json"
    if not pointer.exists():
        return None  # Compatibility with older captures.
    value = json.loads(pointer.read_text())
    run_id = value.get("run_id") if isinstance(value, dict) else None
    if not isinstance(run_id, str) or not run_id or Path(run_id).name != run_id or run_id in (".", ".."):
        raise ValueError("invalid current-run pointer")
    return output / "runs" / run_id


def log_event(run_dir, feed, kind, **detail):
    with (run_dir / "events.jsonl").open("a", encoding="utf8") as file:
        record = dict(ts_local=utc_us(), feed=feed.name, event=kind, **detail)
        file.write(json.dumps(record, separators=(",", ":")) + "\n")


async def listen(feed, health, queue, run_id, run_dir, stop, active, idle, connector=connect):
    backoff = 1.0
    while not stop.is_set():
        health.state = "connecting"
        try:
            async with connector(feed.url, open_timeout=10, close_timeout=2, ping_interval=20,
                                 ping_timeout=20, max_queue=32, max_size=1_048_576,
                                 compression=None) as socket:
                if stop.is_set():
                    break
                active[feed.name] = socket
                health.connections += 1
                connection = health.connections
                health.state = "awaiting_data"
                health.last_error = None
                log_event(run_dir, feed, "connected", connection_id=connection)
                is_bybit = feed.venue == "bybit_linear"
                if is_bybit:
                    await socket.send(json.dumps(dict(op="subscribe", args=[bybit_topic(feed)])))
                next_ping = time.monotonic() + 20
                first = True
                deadline = time.monotonic() + idle
                while not stop.is_set():
                    # Malformed but frequent messages must not defeat the silence watchdog.
                    if is_bybit and time.monotonic() >= next_ping:
                        await socket.send('{"op":"ping"}')
                        next_ping = time.monotonic() + 20
                    receive_deadline = min(deadline, next_ping) if is_bybit else deadline
                    try:
                        raw, ts = await asyncio.wait_for(receive_message(socket), max(0, receive_deadline - time.monotonic()))
                    except TimeoutError:
                        if is_bybit and time.monotonic() < deadline:
                            continue  # Send an application heartbeat; valid-data deadline stays fixed.
                        raise
                    health.frames += 1
                    try:
                        rows = interpret_frames(feed, raw, ts, run_id, connection)
                    except (ValueError, TypeError, KeyError, OverflowError, RecursionError) as error:
                        health.rejected += 1
                        if health.rejected <= 3 or health.rejected % 1000 == 0:
                            log_event(run_dir, feed, "rejected", error=str(error), count=health.rejected)
                        continue
                    if not rows:
                        continue
                    if first:
                        log_event(run_dir, feed, "first_valid", connection_id=connection,
                                  first_local=ts, preceding_local=health.last_local)
                        first = False
                    for row in rows:
                        raw_example = None
                        if health.accepted == 0:
                            raw_example = raw.decode("utf8") if isinstance(raw, bytes) else raw
                        observe(row, health)
                        health.state = "receiving"
                        if queue.full():
                            health.queue_waits += 1
                        await queue.put((row, raw_example))
                    deadline = time.monotonic() + idle
                    backoff = 1.0
        except (OSError, WebSocketException, TimeoutError, EOFError) as error:
            if not stop.is_set():
                health.state = "retrying"
                health.disconnects += 1
                health.last_error = f"{type(error).__name__}: {error}"
                delay = backoff * random.uniform(0.8, 1.2)
                log_event(run_dir, feed, "retry", error=health.last_error, delay_s=round(delay, 3),
                          last_valid_local=health.last_local, connection_id=health.connections)
                print(f"{feed.name}: {health.last_error}; retry in {delay:.1f}s", file=sys.stderr, flush=True)
                backoff = min(backoff * 2, 60)
                try:
                    await asyncio.wait_for(stop.wait(), delay)
                except TimeoutError:
                    pass
        finally:
            active.pop(feed.name, None)
    health.state = "stopped"


async def persist_group(output, run_dir, entries, stats):
    """Finish an in-flight disk write before releasing the run's output lock.

    Cancelling asyncio.to_thread does not stop its OS thread. Shield it, account
    for its published rows, then re-raise cancellation. Unstarted batches are not
    claimed as saved after a fatal error.
    """
    worker = asyncio.create_task(asyncio.to_thread(save_group, output, entries))
    cancelled = None
    while True:
        try:
            key, count, sample = await asyncio.shield(worker)
            break
        except asyncio.CancelledError as error:
            cancelled = error
            if worker.done():
                key, count, sample = worker.result()
                break
    stats[key].written += count
    stats[key].last_written_local = entries[-1][0]["ts_local"]
    if sample is not None:
        write_json(run_dir / f"example-{key}.json", sample, durable=True)
    if cancelled is not None:
        raise cancelled


async def writer(output, run_dir, queue, stats, batch_rows, flush_seconds):
    pending = []
    deadline = time.monotonic() + min(5.0, flush_seconds)
    first_batch = True
    while True:
        # Once the deadline expires, flush even if the input queue stays nonempty.
        remaining = deadline - time.monotonic()
        timed_out = bool(pending) and remaining <= 0
        if not pending:
            # With no rows there is nothing to flush. Always yield, even when an
            # extremely short configured interval has already expired.
            item = await queue.get()
            deadline = time.monotonic() + (min(5.0, flush_seconds) if first_batch else flush_seconds)
        elif not timed_out:
            try:
                item = await asyncio.wait_for(queue.get(), remaining)
            except TimeoutError:
                timed_out = True
        done = not timed_out and item is None
        if not timed_out and not done:
            pending.append(item)
        if timed_out or done or len(pending) >= batch_rows:
            if pending:
                for entries in partition_entries(pending):
                    await persist_group(output, run_dir, entries, stats)
                pending.clear()
                first_batch = False
            deadline = time.monotonic() + flush_seconds
        if done:
            return


def snapshot(run_dir, stats, start_us, status, queue, *, idle=30.0, flush_seconds=30.0):
    now = utc_us()
    problems = []
    free_bytes = shutil.disk_usage(run_dir).free
    if free_bytes < MIN_FREE_BYTES:
        problems.append("less than 512 MiB of free disk space")
    for name, health in stats.items():
        if health.last_local is None:
            problems.append(f"{name}: no valid messages received")
        elif not 0 <= now - health.last_local <= idle * 1_000_000:
            problems.append(f"{name}: receive clock is stale or has moved backwards")
        if health.written == 0:
            problems.append(f"{name}: no rows persisted")
        elif (health.last_written_local is None or
              now - health.last_written_local > (idle + flush_seconds + 10) * 1_000_000):
            problems.append(f"{name}: writer is behind")
        if status == "running" and health.state != "receiving":
            problems.append(f"{name}: {health.state}")
        if (health.last_exchange_difference_us is not None and
                abs(health.last_exchange_difference_us) > MAX_CLOCK_DIFFERENCE_US):
            problems.append(f"{name}: receive/event clocks differ by more than 5s (delay or clock skew)")
    content = dict(run_id=run_dir.name, pid=os.getpid(), started_us=start_us, updated_us=now,
                   status=status, healthy=status == "running" and not problems, problems=problems,
                   queue_depth=queue.qsize(), disk_free_bytes=free_bytes,
                   streams={name: asdict(s) for name, s in stats.items()})
    write_json(run_dir / "health.json", content, durable=status != "running")
    return content


@contextmanager
def output_lock(output):
    """One active collector per output directory. The operating system releases a crashed process's lock."""
    import fcntl  # macOS or Linux capture hosts

    output.mkdir(parents=True, exist_ok=True)
    with (output / ".collector.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another collector already holds the lock on {output}") from error
        yield


async def collect(output, *, duration=None, idle=30.0, batch_rows=25000, flush_seconds=30.0,
                  stop=None, connector=connect, feeds=FEEDS):
    """One run. Signals and the duration timer close sockets, then drain the writer."""
    settings = [idle, flush_seconds, batch_rows] + ([] if duration is None else [duration])
    if any(isinstance(n, bool) or not math.isfinite(n) or n <= 0 for n in settings):
        raise ValueError("durations and batch size must be finite and positive")
    if type(batch_rows) is not int:
        raise ValueError("batch_rows must be an integer")
    feeds = validate_feeds(feeds)
    output = Path(output).resolve()
    with output_lock(output):
        return await _collect_locked(output, duration, idle, batch_rows, flush_seconds, stop, connector, feeds)


async def _collect_locked(output, duration, idle, batch_rows, flush_seconds, stop, connector, feeds):
    started = utc_us()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid.uuid4().hex[:8]
    run_dir = output / "runs" / run_id
    run_dir.mkdir(parents=True)
    write_json(run_dir / "config.json", dict(
        schema_version=1, pid=os.getpid(), python=sys.version, feeds=[asdict(f) for f in feeds],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        versions={name: version(name) for name in ("pyarrow", "websockets")},
        duration=duration, stale_seconds=idle, batch_rows=batch_rows, flush_seconds=flush_seconds), durable=True)
    stats = {feed.name: StreamHealth() for feed in feeds}
    queue = asyncio.Queue(maxsize=20000)
    stop = asyncio.Event() if stop is None else stop
    active = {}
    loop = asyncio.get_running_loop()
    print(f"Run {run_id}. Files and stream health: {output}", flush=True)
    def report_snapshot(status):
        return snapshot(run_dir, stats, started, status, queue, idle=idle, flush_seconds=flush_seconds)

    report_snapshot("starting")
    write_json(output / "current_run.json", dict(run_id=run_id), durable=True)
    timer = loop.call_later(duration, stop.set) if duration is not None else None

    async def watch():
        while not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), 5)
            except TimeoutError:
                report = report_snapshot("running")
                print("healthy" if report["healthy"] else "DEGRADED",
                      {key: value.written for key, value in stats.items()}, flush=True)
        await asyncio.gather(*(socket.close() for socket in list(active.values())))

    async def producers():
        async with asyncio.TaskGroup() as group:
            for feed in feeds:
                group.create_task(listen(feed, stats[feed.name], queue, run_id, run_dir, stop,
                                         active, idle, connector))
        await queue.put(None)

    status = "failed"
    try:
        async with asyncio.TaskGroup() as group:
            group.create_task(watch())
            group.create_task(writer(output, run_dir, queue, stats, batch_rows, flush_seconds))
            group.create_task(producers())
        complete = all(s.written > 0 and s.accepted == s.written for s in stats.values())
        status = "stopped" if complete else "incomplete"
    finally:
        if timer is not None:
            timer.cancel()
        # Preserve the primary failure (e.g. disk full), even if diagnostics fail too.
        try:
            report = report_snapshot(status)
        except OSError as error:
            if status != "failed":
                raise
            print(f"Cannot publish final health: {error}", file=sys.stderr, flush=True)
        print(status, {key: value.written for key, value in stats.items()}, flush=True)
    return report


def read_saved_example(output, feed_name):
    """Return the latest durable raw example and the corresponding row read from Parquet."""
    output = Path(output)
    path = next(iter(sorted((output / "runs").glob(f"*/example-{feed_name}.json"), reverse=True)), None)
    current = current_run_dir(output)
    if current is not None and (current / f"example-{feed_name}.json").exists():
        path = current / f"example-{feed_name}.json"
    if path is None:
        raise FileNotFoundError(f"No saved {feed_name} example under {output}")
    return load_saved_example(output, path)


def load_saved_example(output, path):
    """Validate a sidecar's path, row index and identity before reading its sample."""
    output, path = Path(output).resolve(), Path(path).resolve()
    sample = json.loads(path.read_text(encoding="utf8"))
    target = (output / sample["parquet"]).resolve()
    if not target.is_relative_to(output / "raw"):
        raise ValueError("example points outside the capture's raw directory")
    index = integer(sample["row_index"])
    parquet = pq.ParquetFile(target)
    if index >= parquet.metadata.num_rows:
        raise ValueError("example row index is outside its Parquet part")
    saved = parquet.read().slice(index, 1).to_pylist()[0]
    if saved != sample["row"]:
        raise ValueError("Saved example disagrees with its Parquet row")
    if (saved["run_id"] != path.parent.name or
            path.name != f'example-{saved["venue"]}_{saved["stream"]}.json'):
        raise ValueError("example identity disagrees with its run/stream")
    return sample, saved


async def run_cli(args):
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
        except NotImplementedError:
            signal.signal(sig, lambda *_: loop.call_soon_threadsafe(stop.set))
    report = await collect(args.output, duration=args.duration, idle=args.stale_seconds,
                           batch_rows=args.batch_rows, flush_seconds=args.flush_seconds, stop=stop,
                           feeds=BYBIT_FEEDS if args.futures_venue == "bybit" else FEEDS)
    return 0 if report["status"] == "stopped" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data"), help="capture directory (default: data)")
    parser.add_argument("--duration", type=float, help="seconds to run; omit to collect until interrupted")
    parser.add_argument("--stale-seconds", type=float, default=30, help="reconnect after this many seconds without a valid frame")
    parser.add_argument("--flush-seconds", type=float, default=30, help="maximum interval between batch writes")
    parser.add_argument("--batch-rows", type=int, default=25000, help="flush early at this batch size")
    parser.add_argument("--futures-venue", choices=("binance", "bybit"), default="binance",
                        help="explicit perpetual venue; Bybit is an alternative if Binance is unreachable")
    args = parser.parse_args()
    supplied = [args.stale_seconds, args.flush_seconds, args.batch_rows]
    if args.duration is not None:
        supplied.append(args.duration)
    if any(not math.isfinite(n) or n <= 0 for n in supplied):
        parser.error("durations and batch size must be finite and positive")
    return asyncio.run(run_cli(args))


if __name__ == "__main__":
    raise SystemExit(main())
