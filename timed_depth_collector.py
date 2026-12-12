"""Independent Binance BTCUSDT diff-depth capture. Acquisition only, outside E011.

Snapshot + sequenced absolute-quantity updates reconstruct a bounded book.
Receipt/source clocks are preserved; a later snapshot never makes an earlier
buffered book available earlier. No research dataset is read by this process.
"""
from __future__ import annotations

import argparse
import asyncio
from bisect import bisect_left, insort
from collections import deque
from datetime import datetime, timezone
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
import uuid

from websockets.asyncio.client import connect
import additional_collector as a
from collector_timing import Timing
from cross_market_collector import bounded_http

OUTPUT = a.ROOT / 'data/depth_timed'
ENDPOINT = 'wss://data-stream.binance.vision/ws/btcusdt@depth@100ms'
SNAPSHOT = 'https://data-api.binance.vision/api/v3/depth?symbol=BTCUSDT&limit=5000'
FEED = 'binance_btcusdt@depth@100ms'
CAP = 32 * 1024**3
BUFFER_BYTES = 8 * 1024**2
MAX_LEVELS = 20000


class Resync(ValueError):
    pass


class DeliveryDelay(Resync):
    """A sustained slow connection needs a new transport and book snapshot."""


class DeliveryWatchdog:
    """Do not reconnect for one burst: require repeated delays over 20s.

    A shared cooldown survives connection resets. Delayed messages are saved
    before triggering; no timestamps or source-quality limits are changed.
    """
    POLICY = dict(source_age_us=500_000, window_s=60, minimum_events=30,
                  minimum_span_s=20, cooldown_s=300)

    def __init__(self, control):
        self.control = control
        self.late = deque(maxlen=6001)

    def observe(self, source, receipt, monotonic):
        while self.late and self.late[0] < monotonic-self.POLICY['window_s']:
            self.late.popleft()
        if source is None or receipt-source <= self.POLICY['source_age_us']:
            return False
        self.late.append(monotonic)
        if (len(self.late) < self.POLICY['minimum_events'] or
            monotonic-self.late[0] < self.POLICY['minimum_span_s'] or
            monotonic-self.control.get('last_reset', -float('inf')) < self.POLICY['cooldown_s']):
            return False
        self.control['last_reset'] = monotonic
        self.control['resets'] = self.control.get('resets', 0)+1
        return True


def integer(value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise Resync('invalid update ID')
    return value


class SequencedBook:
    def __init__(self, snapshot, available_us):
        self.last = integer(snapshot['lastUpdateId'])
        self.available_us = available_us
        self.sides = []
        self.prices = []
        self.valid = False
        for name in ('bids', 'asks'):
            rows = snapshot[name]
            if not isinstance(rows, list) or not 20 <= len(rows) <= 5000:
                raise Resync('snapshot depth missing')
            side = {}
            for row in rows:
                if not isinstance(row, list) or len(row) != 2:
                    raise Resync('malformed snapshot')
                price, qty = a.number(row[0], positive=True), a.number(row[1], positive=True)
                if price in side:
                    raise Resync('duplicate snapshot price')
                side[price] = qty
            self.sides.append(side)
            self.prices.append(sorted(side))
        self.bid_floor, self.ask_ceiling = self.prices[0][0], self.prices[1][-1]
        self.check()

    def check(self):
        bids, asks = self.prices
        if min(len(bids), len(asks)) < 20 or max(len(bids), len(asks)) > MAX_LEVELS:
            raise Resync('bounded usable depth unavailable')
        if bids[-1] >= asks[0] or bids[-20] < self.bid_floor or asks[19] > self.ask_ceiling:
            raise Resync('crossed book or top20 outside known snapshot range')

    def apply(self, packet, receipt_us):
        self.valid = False
        if packet.get('e') != 'depthUpdate' or packet.get('s') != 'BTCUSDT':
            raise Resync('unexpected stream')
        first, last = integer(packet['U']), integer(packet['u'])
        if first > last or a.source_time(packet) is None:
            raise Resync('invalid update bounds or source time')
        if last <= self.last:
            return None  # A buffered event already represented by the snapshot.
        if first > self.last + 1:
            raise Resync('update range gap')
        updates = [a.levels(packet[key]) for key in ('b', 'a')]
        for side, prices, update in zip(self.sides, self.prices, updates):
            for price, qty in update.items():
                if qty == 0:
                    if price in side:
                        del side[price]
                        prices.pop(bisect_left(prices, price))
                else:
                    if price not in side:
                        insort(prices, price)
                    side[price] = qty
        self.check()
        self.last = last
        self.available_us = max(self.available_us, receipt_us)
        self.valid = True
        return {name: [[str(p), str(side[p])] for p in prices]
                for name, side, prices in (
                    ('bids', self.sides[0], self.prices[0][-20:][::-1]),
                    ('asks', self.sides[1], self.prices[1][:20]))}


class Ingress:
    """Receive independently while REST completes; fail visibly on overflow."""
    def __init__(self):
        self.queue = asyncio.Queue(maxsize=1024)
        self.bytes = self.peak_bytes = self.peak_items = 0

    async def reader(self, ws):
        while True:
            raw = await asyncio.wait_for(ws.recv(), 60)
            receipt, mono = a.now_us(), time.monotonic_ns()
            size = len(raw.encode() if isinstance(raw, str) else raw)
            if self.queue.full() or self.bytes + size > BUFFER_BYTES:
                raise Resync('snapshot ingress overflow')
            self.queue.put_nowait((raw, receipt, mono, size))
            self.bytes += size
            self.peak_bytes = max(self.bytes, self.peak_bytes)
            self.peak_items = max(self.queue.qsize(), self.peak_items)

    async def next(self, reader):
        get = asyncio.create_task(self.queue.get())
        try:
            done, _ = await asyncio.wait((reader, get), return_when=asyncio.FIRST_COMPLETED)
            if reader in done:
                await reader
                raise Resync('reader exited')
            item = get.result()
            self.bytes -= item[-1]
            return item
        finally:
            if not get.done():
                get.cancel()
            await asyncio.gather(get, return_exceptions=True)


async def session(store, ws, connection, state, snapshot_get=bounded_http, delay_control=None):
    ingress = Ingress()
    delay_control = {} if delay_control is None else delay_control
    watchdog = DeliveryWatchdog(delay_control)
    reader = asyncio.create_task(ingress.reader(ws))
    snapshot = asyncio.create_task(asyncio.to_thread(snapshot_get, SNAPSHOT))
    try:
        done, _ = await asyncio.wait((reader, snapshot), return_when=asyncio.FIRST_COMPLETED)
        if reader in done:
            await reader
            raise Resync('reader exited during snapshot')
        raw, receipt, mono, started = snapshot.result()
        packet = json.loads(raw)
        book = SequencedBook(packet, receipt)
        await store.put('binance_btcusdt_depth_snapshot', connection, raw, receipt, mono,
                        sequence=str(book.last), event='rest_snapshot',
                        flags=f'request_start_us={started};snapshot_source_time_unknown')
        state.update(state='synchronising', snapshot_id=book.last, snapshot_receipt_us=receipt)
        while True:
            raw, receipt, mono, _ = await ingress.next(reader)
            try:
                packet = json.loads(raw)
                top = book.apply(packet, receipt)
            except (ValueError, KeyError, TypeError, OverflowError):
                await store.put(FEED, connection, raw, receipt, mono, valid=False,
                                flags='sequence_or_schema_reject', event='rejected')
                raise Resync('diff sequence or schema rejected') from None
            source = a.source_time(packet)
            available = max(book.available_us, a.now_us())
            flags = ('snapshot_already_contains_update' if top is None else
                     f'book_available_us={available}')
            await store.put(FEED, connection, raw, receipt, mono, source=source,
                            valid=top is not None, sequence=str(packet['u']),
                            event='obsolete' if top is None else 'delta', flags=flags, book=top)
            store.timing.observe(FEED, 'binance', packet, receipt, mono, time.monotonic_ns(),
                                 source, connection, packet['u'])
            state.update(state='receiving' if top is not None else state['state'],
                         updated_us=receipt, last_update_id=book.last,
                         snapshot_buffer_peak_items=ingress.peak_items,
                         snapshot_buffer_peak_bytes=ingress.peak_bytes,
                         ingress_current_items=ingress.queue.qsize(),
                         transport_ping_rtt_ms=float(getattr(ws, 'latency', 0))*1000,
                         delivery_delay_resets=delay_control.get('resets', 0))
            if watchdog.observe(source, receipt, time.monotonic()):
                state['delivery_delay_resets'] = delay_control['resets']
                raise DeliveryDelay('sustained stale delivery; resynchronise')
    finally:
        reader.cancel()
        # The HTTP subprocess has a total 25s deadline; cancellation doesn't kill its thread.
        # Await it before reconnecting to avoid unbounded orphan requests.
        await asyncio.gather(reader, snapshot, return_exceptions=True)


async def capture(store, endpoint=ENDPOINT, snapshot_get=bounded_http):
    failures = 0
    reconnects = 0
    delay_control = {}
    while True:
        connection = uuid.uuid4().hex
        state = store.connections['binance_diff'] = dict(state='connecting', connection=connection,
                                                        updated_us=a.now_us(), reconnects=reconnects,
                                                        delivery_delay_resets=delay_control.get('resets', 0))
        started = time.monotonic()
        try:
            async with connect(endpoint, proxy=None, compression=None, max_size=a.MAX_FRAME,
                               max_queue=16, open_timeout=15, close_timeout=3,
                               ping_interval=20, ping_timeout=20) as ws:
                await session(store, ws, connection, state, snapshot_get, delay_control)
        except a.ResourceLimit:
            raise
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            failures += 1
            reconnects += 1
            state.update(state='reconnecting', error_type=type(exc).__name__, updated_us=a.now_us())
            await store.put('binance_diff_connection', connection,
                a.json_bytes(dict(event='resync', error_type=type(exc).__name__)),
                a.now_us(), time.monotonic_ns(), valid=False, flags='connection_gap', event='resync')
            # Repeated snapshot/rate failures cannot hammer the REST endpoint.
            if time.monotonic()-started > 60:
                failures = 1
            await asyncio.sleep(min(120, 2**min(failures, 7)) + random.random())


def status(output=OUTPUT):
    """Verify persisted metadata only. Never decode a stored payload/book."""
    output = Path(output)
    health = json.loads((output/'health.json').read_text())
    saved = health.get('feeds', {}).get(FEED, {})
    persisted = None
    if saved.get('last_file'):
        path = Path(saved['last_file']).resolve()
        if not path.is_relative_to((output/'raw').resolve()):
            raise ValueError('output path escape')
        rows = a.pq.ParquetFile(path).read(columns=['feed','run_id','receipt_us','source_us','valid','event_type']).to_pydict()
        if set(rows['feed']) != {FEED} or set(rows['run_id']) != {health['run_id']}:
            raise ValueError('capture identity mismatch')
        valid = [t for t, ok, kind in zip(rows['receipt_us'],rows['valid'],rows['event_type']) if ok and kind=='delta']
        persisted = dict(rows=len(rows['feed']), valid_updates=len(valid),
                         age_s=None if not valid else (a.now_us()-max(valid))/1e6,
                         source_known=all(x is not None for x in rows['source_us']))
    return dict(health=health,persisted=persisted)


async def run(output=OUTPUT, seconds=None):
    output = Path(output).resolve()
    if output != OUTPUT.resolve():
        raise ValueError('timed depth uses its own fixed output directory')
    if hashlib.sha256((a.ROOT/'.runtime/research-plan.json').read_bytes()).hexdigest()!=a.PLAN_SHA:
        raise ValueError('frozen plan changed')
    with a.output_lock(output):
        if (output/'PAUSED_RESOURCE.json').exists() or not a.original_health_ok():
            raise a.ResourceLimit('review resource/original health before starting')
        os.nice(10)
        run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]
        store=a.Store(output, run_id, max_total=CAP)
        store.timing=Timing(output/'telemetry'/run_id)
        service_raw=(output/'service.plist').read_bytes() if (output/'service.plist').exists() else None
        config=dict(run_id=run_id,pid=os.getpid(),started_us=a.now_us(),endpoint=ENDPOINT,snapshot=SNAPSHOT,
                    code_sha256={name:hashlib.sha256((a.ROOT/name).read_bytes()).hexdigest() for name in
                                 ('timed_depth_collector.py','timed_depth_service.py','additional_collector.py','additional_validation.py','additional_routes.py','collector_timing.py','cross_market_collector.py')},
                    service_config_sha256=None if service_raw is None else hashlib.sha256(service_raw).hexdigest(),
                    service_process_type=None if service_raw is None else plistlib.loads(service_raw).get('ProcessType'),
                    max_total_bytes=CAP,disk_reserve_bytes=store.min_free,
                    ingress_buffer_bytes=BUFFER_BYTES,ingress_buffer_items=1024,
                    delivery_watchdog=DeliveryWatchdog.POLICY,
                    purpose='future acquisition only; excluded from frozen E011; no evaluation permission')
        a.atomic_json(output/'runs'/run_id/'config.json',config)
        if service_raw is not None:(output/'runs'/run_id/'service.plist').write_bytes(service_raw)
        stop=asyncio.Event();loop=asyncio.get_running_loop()
        for sig in (signal.SIGTERM,signal.SIGINT):loop.add_signal_handler(sig,stop.set)
        writer=asyncio.create_task(store.writer())
        tasks=[asyncio.create_task(capture(store)),asyncio.create_task(store.timing.monitor())]
        began=time.monotonic();previous_wall=began;previous_cpu=time.process_time();high_cpu=0
        phase='running';failure=None
        def health():
            return dict(run_id=run_id,pid=os.getpid(),status=phase,updated_us=a.now_us(),
                        feeds=dict(store.health),connections=store.connections,bytes_total=store.total_bytes,
                        flow_control=store.diagnostics(),timing=store.timing.summary(),
                        max_total_bytes=CAP,disk_reserve_bytes=store.min_free)
        try:
            while not stop.is_set() and (seconds is None or time.monotonic()-began<seconds):
                for task in [writer,*tasks]:
                    if task.done():task.result();raise RuntimeError('capture task exited')
                wall,cpu=time.monotonic(),time.process_time()
                high_cpu=high_cpu+1 if (cpu-previous_cpu)/max(.001,wall-previous_wall)>.8 else 0
                previous_wall,previous_cpu=wall,cpu
                rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if os.uname().sysname=='Darwin' else 1024)
                if rss>768*1024**2 or high_cpu>=6 or shutil.disk_usage(output).free<store.min_free or store.total_bytes>=CAP:
                    raise a.ResourceLimit('timed depth resource limit reached')
                if not a.original_health_ok():raise a.ResourceLimit('original collector stale')
                await store.timing.flush();a.atomic_json(output/'health.json',health())
                try:await asyncio.wait_for(stop.wait(),5)
                except asyncio.TimeoutError:pass
        except BaseException as exc:
            failure=exc;phase='resource_paused' if isinstance(exc,a.ResourceLimit) else 'failed'
            if isinstance(exc,a.ResourceLimit):a.atomic_json(output/'PAUSED_RESOURCE.json',dict(at_us=a.now_us(),reason=str(exc)))
        finally:
            for task in tasks:task.cancel()
            await asyncio.gather(*tasks,return_exceptions=True)
            try:await store.drain(writer,45)
            except BaseException as exc:failure=failure or exc;phase='failed'
            if phase=='running':phase='stopped'
            await store.timing.flush();a.atomic_json(output/'health.json',health())
        if failure:raise failure


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['run','status']);parser.add_argument('--seconds',type=float)
    args=parser.parse_args()
    if args.action=='status':print(json.dumps(status(),indent=2));return 0
    try:asyncio.run(run(seconds=args.seconds))
    except a.ResourceLimit:print('Timed depth paused for resources; other collectors untouched.');return 0
    except Exception as exc:print('Timed depth error:',type(exc).__name__);return 1
    return 0


if __name__=='__main__':raise SystemExit(main())
