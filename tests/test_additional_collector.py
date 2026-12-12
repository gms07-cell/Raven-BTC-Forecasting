"""Synthetic fixtures only. Never open original run data or remote market values."""
import asyncio
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import pyarrow.parquet as pq
from websockets.asyncio.server import serve

import additional_collector as a
import additional_service as service


def snapshot(u=10, seq=100):
    return {"topic": "orderbook.50.BTCUSDT", "type": "snapshot", "ts": 1700000000000,
            "data": {"s": "BTCUSDT", "u": u, "seq": seq,
                     "b": [["100", "2"], ["99", "3"]], "a": [["101", "4"]]}}


class BookTests(unittest.TestCase):
    def test_snapshot_delta_delete_and_reset(self):
        book = a.Book()
        book.apply(snapshot())
        delta = snapshot(12, 103)  # IDs are ordered, not necessarily consecutive.
        delta["type"] = "delta"
        delta["data"].update(b=[["100", "0"], ["98", "5"]], a=[["101", "6"]])
        result = book.apply(delta)
        self.assertEqual(result["bids"], [["99", "3"], ["98", "5"]])
        self.assertEqual(result["asks"], [["101", "6"]])
        self.assertEqual(book.apply(snapshot(1, 1))["bids"][0], ["100", "2"])

    def test_delta_without_snapshot_and_backstep_refused(self):
        book = a.Book()
        delta = snapshot(); delta["type"] = "delta"
        with self.assertRaises(ValueError): book.apply(delta)
        book.apply(snapshot())
        with self.assertRaises(ValueError): book.apply(delta)
        self.assertFalse(book.valid)

    def test_crossed_book_invalidates(self):
        book = a.Book(); book.apply(snapshot())
        delta = snapshot(11, 101); delta["type"] = "delta"
        delta["data"]["b"] = [["102", "1"]]
        with self.assertRaises(ValueError): book.apply(delta)
        self.assertFalse(book.valid)

    def test_numeric_rejections(self):
        for value in ("nan", "Infinity", "-1"):
            with self.assertRaises(ValueError): a.number(value)
        with self.assertRaises(ValueError): a.levels([["1", "2"], ["1", "3"]])

    def test_feed_identity(self):
        with self.assertRaises(ValueError):
            a.classify("binance", {"stream": "ethusdt@bookTicker", "data": {"s": "BTCUSDT"}}, {})
        item = snapshot(); item["data"]["s"] = "ETHUSDT"
        with self.assertRaises(ValueError): a.classify("bybit", item, {})
        with self.assertRaises(ValueError):
            a.classify("polymarket", {"event_type": "book", "asset_id": "2"}, {}, {"1"})

    def test_prediction_rollover_not_price_selected(self):
        now = 1800000000
        def market(mid, end, closed=False):
            return {"id": mid, "endDate": a.datetime.fromtimestamp(end, a.timezone.utc).isoformat(),
                    "clobTokenIds": '["123", "456"]', "closed": closed, "outcomePrices": '["0.1","0.9"]'}
        events = [{"title": "Bitcoin Up or Down", "markets": [market("1", now-61), market("2", now+300), market("3", now+900, True)]}]
        self.assertEqual([v[1] for v in a.select_markets(events, now)], ["2"])
        events[0]["markets"][1]["outcomePrices"] = '["0.9","0.1"]'
        self.assertEqual([v[1] for v in a.select_markets(events, now)], ["2"])
        self.assertEqual(a.select_markets(events, now+1000), [])

    def test_separate_service_identity(self):
        self.assertTrue(service.label(a.DEFAULT_OUTPUT).startswith("local.raven.additional."))

    def test_stop_waits_for_unload_before_restart(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(service, "launch", side_effect=[SimpleNamespace(returncode=i) for i in (0, 0, 1)]) as launch:
                with patch.object(service.time, "sleep") as sleep:
                    service.wait_stopped(tmp, 'fixture')
            self.assertEqual(launch.call_count, 3)
            self.assertEqual(sleep.call_count, 2)

    def test_late_source_remains_quarantined(self):
        self.assertEqual(a.partition(a.HOLDOUT_END_US+10, a.HOLDOUT_END_US-1)[0], "quarantine")
        self.assertEqual(a.partition(a.HOLDOUT_END_US, a.HOLDOUT_END_US)[0], "future_unreviewed")

    def test_original_health_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(a.original_health_ok(Path(tmp)))

    def test_prediction_prices_are_not_unbounded_probabilities(self):
        bad = {"event_type": "book", "asset_id": "1", "bids": [{"price": "1.5", "size": "2"}], "asks": []}
        with self.assertRaises(ValueError): a.classify("polymarket", bad, {}, {"1"})

    def test_http_response_size_is_bounded(self):
        from unittest.mock import MagicMock
        response = MagicMock()
        response.__enter__.return_value.read.return_value = b'x' * (a.MAX_FRAME + 1)
        with patch.object(a.urllib.request, "urlopen", return_value=response):
            with self.assertRaises(ValueError): a.http_get("https://example.com")


class StorageTests(unittest.IsolatedAsyncioTestCase):
    async def test_buffered_burst_persists_every_row_without_lifting_caps(self):
        """Old put() stopped at 4,096 rows before writer got a turn."""
        with tempfile.TemporaryDirectory() as tmp:
            store = a.Store(tmp, "SYNTHETIC-burst", min_free=0)
            writer = asyncio.create_task(store.writer())
            for i in range(12000):
                await store.put("fixture", "c", b'{}', a.HOLDOUT_END_US+i, i+1)
            await store.drain(writer)
            tables = [pq.ParquetFile(p).read(columns=["receipt_us", "run_id"])
                      for p in Path(tmp).glob("raw/**/*.parquet")]
            times = sorted(t for table in tables for t in table["receipt_us"].to_pylist())
            self.assertEqual(times, list(range(a.HOLDOUT_END_US, a.HOLDOUT_END_US+12000)))
            self.assertEqual(store.health["fixture"]["written"], 12000)
            self.assertEqual(store.queued_bytes, 0)
            self.assertEqual(store.queue._unfinished_tasks, 0)
            self.assertLessEqual(store.flow["peak_queue_items"], 4096)
            self.assertLessEqual(store.flow["peak_pending_bytes"], a.MAX_QUEUE_BYTES)
            self.assertEqual(store.diagnostics()["rows_written"], 12000)

    async def test_byte_backpressure_releases_partial_batch_and_preserves_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = a.Store(tmp, "SYNTHETIC-byte-pressure", min_free=0)
            with patch.object(a, "MAX_QUEUE_BYTES", 1100):
                await store.put("fixture", "c", b'{}', a.HOLDOUT_END_US+1, 1)
                await store.put("fixture", "c", b'{}', a.HOLDOUT_END_US+2, 2)
                pending = asyncio.create_task(store.put("fixture", "c", b'{}', a.HOLDOUT_END_US+3, 3))
                await asyncio.sleep(.01)
                self.assertEqual(store.waiters, 1)
                writer = asyncio.create_task(store.writer())
                await asyncio.wait_for(pending, 1)
                await store.drain(writer)
                self.assertLessEqual(store.flow["peak_pending_bytes"], 1100)
            rows = [r for p in Path(tmp).glob("raw/**/*.parquet") for r in pq.ParquetFile(p).read().to_pylist()]
            row = next(r for r in rows if r["receipt_us"] == a.HOLDOUT_END_US+3)
            self.assertEqual(row["mono_ns"], 3)
            self.assertIn("storage_backpressure", row["flags"])
            self.assertEqual(store.flow["backpressure_events"], 1)
            self.assertEqual(store.waiters, 0)

    async def test_slow_disk_and_concurrent_feeds_keep_exact_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = a.Store(tmp, "SYNTHETIC-slow-disk", min_free=0)
            store.queue = asyncio.Queue(maxsize=8)
            write = store.write_batch
            def slow(rows):
                time.sleep(.025)
                return write(rows)
            async def produce(feed):
                for i in range(100):
                    await store.put(feed, feed, b'{}', a.HOLDOUT_END_US+i, i+1)
            with patch.object(store, "write_batch", side_effect=slow), patch.object(a, "MAX_QUEUE_BYTES", 8192):
                writer = asyncio.create_task(store.writer())
                await asyncio.gather(*(produce(f"fixture-{i}") for i in range(4)))
                await store.drain(writer)
                self.assertLessEqual(store.flow["peak_pending_bytes"], 8192)
            self.assertEqual([s["written"] for s in store.health.values()], [100]*4)
            self.assertGreater(store.flow["backpressure_events"], 0)
            self.assertGreaterEqual(store.flow["max_write_seconds"], .025)
            self.assertLessEqual(store.flow["peak_queue_items"], 8)
            self.assertEqual(store.queued_bytes, 0)

    async def test_sustained_overload_times_out_with_non_value_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = a.Store(tmp, "fixture", min_free=0, ingress_wait=.02)
            store.queue = asyncio.Queue(maxsize=1)
            await store.put("fixture", "c", b'{}', 1, 1)
            with self.assertRaises(a.ResourceLimit) as caught:
                await store.put("blocking-feed", "c", b'{"secret":123}', 2, 2)
            self.assertEqual(caught.exception.details["reason_code"], "drain_timeout")
            self.assertEqual(caught.exception.details["feed"], "blocking-feed")
            self.assertNotIn("secret", json.dumps(store.diagnostics()))
            self.assertEqual(store.health["fixture"]["received"], 1)
            self.assertEqual(store.waiters, 0)

    async def test_oversize_item_fails_before_acceptance(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = a.Store(tmp, "fixture", min_free=0)
            with patch.object(a, "MAX_FRAME", 100):
                with self.assertRaises(a.ResourceLimit) as caught:
                    await store.put("fixture", "c", b'x'*100, 1, 1)
            self.assertEqual(caught.exception.details["reason_code"], "oversize_item")
            self.assertEqual(store.queued_bytes, 0)
            self.assertEqual(store.queue.qsize(), 0)

    async def test_cancelled_producer_does_not_accept_or_leak_waiter(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = a.Store(tmp, "fixture", min_free=0)
            store.queue = asyncio.Queue(maxsize=1)
            await store.put("fixture", "c", b'{}', 1, 1)
            pending = asyncio.create_task(store.put("fixture", "c", b'{}', 2, 2))
            await asyncio.sleep(.01);pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
            self.assertEqual(store.waiters, 0)
            self.assertEqual(store.health["fixture"]["received"], 1)
            self.assertEqual(store.flow["cancelled_ingress_waits"], 1)

    async def test_writer_failure_wakes_producer_and_drain_does_not_deadlock(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = a.Store(tmp, "fixture", min_free=0)
            with patch.object(a, "MAX_QUEUE_BYTES", 600):
                await store.put("fixture", "c", b'{}', 1, 1)
                pending = asyncio.create_task(store.put("fixture", "c", b'{}', 2, 2))
                await asyncio.sleep(.01)
                with patch.object(store, "write_batch", side_effect=OSError("SYNTHETIC disk failure")):
                    writer = asyncio.create_task(store.writer())
                    with self.assertRaises(RuntimeError):await asyncio.wait_for(pending, 1)
                    with self.assertRaises(OSError):await store.drain(writer, timeout=.1)
            self.assertEqual(store.diagnostics()["writer_error_type"], "OSError")
            self.assertEqual(store.health["fixture"]["written"], 0)
            self.assertFalse(list(Path(tmp).glob('raw/**/*.parquet')))

    async def test_shutdown_timeout_includes_full_queue_sentinel(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = a.Store(tmp, "fixture", min_free=0)
            store.queue = asyncio.Queue(maxsize=1)
            await store.put("fixture", "c", b'{}', 1, 1)
            writer = asyncio.create_task(asyncio.sleep(10))
            try:
                with self.assertRaises(TimeoutError):await store.drain(writer, timeout=.02)
                self.assertFalse(writer.done())
            finally:
                writer.cancel();await asyncio.gather(writer, return_exceptions=True)

    async def test_closed_writer_refuses_new_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = a.Store(tmp, "fixture", min_free=0)
            writer = asyncio.create_task(store.writer());await store.drain(writer)
            with self.assertRaises(RuntimeError):await store.put("fixture", "c", b'{}', 1, 1)

    async def test_boundary_partition_persisted_metadata_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = a.Store(tmp, "fixture", min_free=0)
            for t in (a.HOLDOUT_END_US-1, a.HOLDOUT_END_US):
                await store.put("fixture", "c", b'{"secret_market_value":123}', t, t*1000)
            writer = asyncio.create_task(store.writer())
            await store.queue.put(None)
            await writer
            files = list(Path(tmp).glob("raw/**/*.parquet"))
            self.assertEqual(len(files), 2)
            for path in files:
                pf = pq.ParquetFile(path)
                self.assertIsNone(pf.metadata.row_group(0).column(pf.schema_arrow.get_field_index("payload")).statistics)
            a.atomic_json(Path(tmp)/"health.json", {"feeds": dict(store.health), "run_id": "fixture", "pid": 1,
                          "status": "stopped", "updated_us": a.now_us(), "bytes_total": store.total_bytes, "connections": {}})
            result = a.metadata_status(tmp)
            self.assertEqual(result["persisted"]["fixture"]["rows_this_run"], 2)
            self.assertNotIn("secret_market_value", json.dumps(result))
            self.assertEqual(store.queued_bytes, 0)

    async def test_queue_and_disk_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = a.Store(tmp, "fixture", min_free=10**30)
            await store.put("fixture", "c", b'{}', 1, 1)
            row, _ = await store.queue.get()
            with self.assertRaises(a.ResourceLimit): store.write_batch([row])
            store.queued_bytes = a.MAX_QUEUE_BYTES
            with self.assertRaises(a.ResourceLimit): await store.put("fixture", "c", b'{}', 1, 1)

    async def test_lock_excludes_second_writer(self):
        with tempfile.TemporaryDirectory() as tmp:
            with a.output_lock(tmp):
                with self.assertRaises(RuntimeError):
                    with a.output_lock(tmp): pass

    async def test_clock_checks_are_per_connection(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = a.Store(tmp, "fixture", min_free=0)
            await store.put("f", "a", b'{}', 100, 100000)
            await store.put("f", "b", b'{}', 99, 99000)
            self.assertEqual(store.clock_anomalies, 0)
            await store.put("f", "a", b'{}', 98, 101000)
            self.assertEqual(store.clock_anomalies, 1)

    async def test_failed_atomic_write_publishes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = a.Store(tmp, "fixture", min_free=0)
            await store.put("f", "a", b'{}', 100, 100000)
            row, _ = await store.queue.get()
            with patch.object(a.pq, "write_table", side_effect=OSError("fixture disk full")):
                with self.assertRaises(OSError): store.write_batch([row])
            self.assertFalse(list(Path(tmp).rglob('*.parquet')))

    async def test_real_socket_disconnect_recovery(self):
        """Local fixture server, not live exchange evidence."""
        with tempfile.TemporaryDirectory() as tmp:
            store = a.Store(tmp, "fixture", min_free=0)
            connections = 0
            async def handler(ws):
                nonlocal connections
                connections += 1
                await ws.recv()
                await ws.send(json.dumps(snapshot()))
                await ws.close()
            async with serve(handler, "127.0.0.1", 0) as server:
                port = server.sockets[0].getsockname()[1]
                task = asyncio.create_task(a.websocket_feed(store, "bybit", endpoint=f"ws://127.0.0.1:{port}"))
                try:
                    for _ in range(60):
                        if connections >= 2 and store.health["bybit_orderbook.50.BTCUSDT"]["received"] >= 2: break
                        await asyncio.sleep(0.1)
                    self.assertGreaterEqual(connections, 2)
                    self.assertGreaterEqual(store.health["bybit_orderbook.50.BTCUSDT"]["received"], 2)
                finally:
                    task.cancel(); await asyncio.gather(task, return_exceptions=True)


if __name__ == "__main__":
    unittest.main()
