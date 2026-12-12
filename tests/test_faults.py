"""Failure injection: temporary files and local WebSockets, never the live capture."""
import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
from websockets.asyncio.client import connect as websocket_connect
from websockets.asyncio.server import serve

import collector as c
import collector_service as service
import data_quality as q
from test_collector import Connection, interpreted, payload


def scripted_connect(url, **_):
    feed = next(f for f in c.FEEDS if f.url == url)
    return Connection([json.dumps(payload(feed, 10)), json.dumps(payload(feed, 11))])


class StorageAndInput(unittest.TestCase):
    def test_delayed_data_or_clock_skew_is_not_declared_healthy(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp) / "runs" / "fixture"
            run.mkdir(parents=True)
            now = 1_800_000_000_000_000
            stats = {f.name: c.StreamHealth(state="receiving", written=1, accepted=1,
                     last_local=now, last_written_local=now) for f in c.FEEDS}
            stats[c.FEEDS[1].name].last_exchange_difference_us = 6_000_000
            with patch.object(c, "utc_us", return_value=now):
                report = c.snapshot(run, stats, now, "running", asyncio.Queue())
            self.assertFalse(report["healthy"])
            self.assertFalse(q.check_live(temp, now_us=now)["ok"])

    def test_mixed_hour_or_stream_cannot_be_silently_written(self):
        with tempfile.TemporaryDirectory() as temp:
            row = c.observe(interpreted(c.FEEDS[0], ts=3_599_999_999), c.StreamHealth())
            for other in (dict(row, ts_local=3_600_000_000), dict(row, run_id="different"),
                          dict(row, venue="bybit_linear"), dict(row, accidental_extra_field=1)):
                with self.subTest(other=other), self.assertRaises(ValueError):
                    c.write_part(Path(temp), [row, other])
            self.assertFalse(list(Path(temp).rglob("*.parquet")))
            with self.assertRaises(ValueError):
                c.write_part(Path(temp), [])

    def test_rename_failure_does_not_publish_a_partial_file(self):
        row = c.observe(interpreted(c.FEEDS[0]), c.StreamHealth())
        with tempfile.TemporaryDirectory() as temp, patch.object(c.os, "replace", side_effect=OSError("rename failed")):
            with self.assertRaises(OSError):
                c.write_part(Path(temp), [row])
            self.assertFalse(list(Path(temp).rglob("*.parquet")))
            self.assertFalse(list(Path(temp).rglob("*.partial")))

    def test_json_failure_preserves_previous_report(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "health.json"
            c.write_json(path, {"original": True})
            with self.assertRaises(ValueError):
                c.write_json(path, {"invalid": float("nan")})
            self.assertEqual(json.loads(path.read_text()), {"original": True})
            self.assertFalse(path.with_suffix(".tmp").exists())

    def test_strict_numeric_values_and_timestamp_overflow(self):
        for value in (True, False, None, {}, [], "NaN", "Infinity", -1):
            with self.subTest(value=value), self.assertRaises((ValueError, TypeError)):
                c.number(value)
        for value in (True, "1", -1, 2**63):
            with self.subTest(value=value), self.assertRaises(ValueError):
                c.integer(value)
        with self.assertRaises(ValueError):
            c.exchange_us(2**63-1)

    def test_output_lock_excludes_another_process(self):
        with tempfile.TemporaryDirectory() as temp, c.output_lock(Path(temp)):
            script = "import sys; from pathlib import Path; import collector;\nwith collector.output_lock(Path(sys.argv[1])): pass"
            child = subprocess.run([sys.executable, "-c", script, temp], capture_output=True, text=True, timeout=10)
            self.assertNotEqual(child.returncode, 0)
            self.assertIn("already holds", child.stderr)

    def test_crashed_process_releases_lock_without_erasing_partial_data(self):
        with tempfile.TemporaryDirectory() as temp:
            script = ("import sys,time; from pathlib import Path; import collector;\n"
                      "p=Path(sys.argv[1])\nwith collector.output_lock(p):\n"
                      " (p/'interrupted.partial').write_bytes(b'partial')\n"
                      " print('locked',flush=True)\n time.sleep(10)\n")
            child = subprocess.Popen([sys.executable, "-c", script, temp], stdout=subprocess.PIPE, text=True)
            try:
                self.assertEqual(child.stdout.readline().strip(), "locked")
                child.kill()
                child.wait(timeout=5)
                with c.output_lock(Path(temp)):
                    self.assertEqual((Path(temp)/"interrupted.partial").read_bytes(), b"partial")
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait(timeout=5)
                child.stdout.close()


class PipelineFailures(unittest.IsolatedAsyncioTestCase):
    async def test_empty_duplicate_or_mixed_feeds_rejected_before_start(self):
        for feeds in ((), c.FEEDS[:3], c.FEEDS[:3]+(c.FEEDS[0],), c.BYBIT_FEEDS[:3]+(c.FEEDS[3],)):
            with tempfile.TemporaryDirectory() as temp, self.subTest(feeds=feeds), self.assertRaises(ValueError):
                await c.collect(temp, feeds=feeds, duration=0.01)

    async def test_cancellation_waits_for_disk_thread_and_accounts_for_publication(self):
        started, release = threading.Event(), threading.Event()
        original = c.save_group
        def slow_save(*args):
            started.set()
            if not release.wait(3):
                raise RuntimeError("test worker was not released")
            return original(*args)
        with tempfile.TemporaryDirectory() as temp, patch.object(c, "save_group", side_effect=slow_save):
            task = asyncio.create_task(c.collect(temp, connector=scripted_connect, batch_rows=1))
            try:
                self.assertTrue(await asyncio.to_thread(started.wait, 2))
                task.cancel()
                await asyncio.sleep(0.02)
                self.assertFalse(task.done(), "run released while its disk thread was still active")
                with self.assertRaises(RuntimeError):
                    with c.output_lock(Path(temp)):
                        pass
            finally:
                release.set()
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(task, 2)
            _, health = q.latest_health(temp)
            self.assertEqual(health["status"], "failed")
            rows = sum(pq.ParquetFile(p).metadata.num_rows for p in Path(temp).rglob("*.parquet"))
            self.assertEqual(rows, 1)
            self.assertEqual(sum(s["written"] for s in health["streams"].values()), rows)
            with c.output_lock(Path(temp)):
                pass

    async def test_diagnostic_failure_does_not_mask_original_writer_error(self):
        original = c.snapshot
        def snapshot(*args, **kwargs):
            if args[3] == "failed":
                raise OSError("health disk also full")
            return original(*args, **kwargs)
        with tempfile.TemporaryDirectory() as temp, patch.object(c, "snapshot", side_effect=snapshot), \
                patch.object(c.pq, "write_table", side_effect=OSError("original data disk full")):
            with self.assertRaises(ExceptionGroup) as caught:
                await c.collect(temp, connector=scripted_connect, batch_rows=1, duration=1)
            def messages(exc):
                if isinstance(exc, BaseExceptionGroup):
                    return " ".join(messages(e) for e in exc.exceptions)
                return str(exc)
            self.assertIn("original data disk full", messages(caught.exception))

    async def test_nanosecond_flush_does_not_spin_on_empty_queue(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            queue = asyncio.Queue()
            task = asyncio.create_task(c.writer(root, root, queue, {}, 10, 1e-20))
            await asyncio.sleep(0.005)
            await queue.put(None)
            await asyncio.wait_for(task, 0.2)

    async def test_full_queue_drains_without_silently_dropping_accepted_rows(self):
        original_queue, original_save = asyncio.Queue, c.save_group
        def connect(url, **_):
            feed = next(f for f in c.FEEDS if f.url == url)
            return Connection([json.dumps(payload(feed, i)) for i in range(10, 30)])
        def slow_save(*args):
            time.sleep(0.002)
            return original_save(*args)
        with tempfile.TemporaryDirectory() as temp, \
                patch.object(c.asyncio, "Queue", side_effect=lambda **_: original_queue(maxsize=2)), \
                patch.object(c, "save_group", side_effect=slow_save):
            report = await c.collect(temp, connector=connect, duration=0.06, batch_rows=3)
            self.assertTrue(any(s["queue_waits"] for s in report["streams"].values()))
            self.assertTrue(all(s["accepted"] == s["written"] for s in report["streams"].values()))
            self.assertTrue(q.audit(temp)["ok"])

    async def test_busy_queue_still_flushes_before_reaching_batch_size(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            queue = asyncio.Queue()
            h = c.StreamHealth()
            for i in range(1000):
                await queue.put((c.observe(interpreted(c.FEEDS[0], seq=i), h), None))
            await queue.put(None)
            depths, save = [], c.save_group
            def record(*args):
                depths.append(queue.qsize())
                return save(*args)
            with patch.object(c, "save_group", side_effect=record):
                await c.writer(root, root, queue, {c.FEEDS[0].name:h}, 10000, 0.001)
            self.assertGreater(depths[0], 0)
            self.assertEqual(h.written, 1000)

    async def test_real_websocket_close_reconnect_and_malformed_frame(self):
        attempts = {}
        async def handler(socket):
            index = int(socket.request.path[1:])
            feed = c.FEEDS[index]
            attempts[index] = attempts.get(index, 0)+1
            if attempts[index] == 1:
                await socket.send("not-json")
                await socket.send(json.dumps(payload(feed, 10)))
                await socket.close(code=1012, reason="fixture restart")
            else:
                await socket.send(json.dumps(payload(feed, 12)))
                await socket.wait_closed()
        async with serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            def connect(url, **options):
                index = next(i for i,f in enumerate(c.FEEDS) if f.url == url)
                return websocket_connect(f"ws://127.0.0.1:{port}/{index}", proxy=None, **options)
            with tempfile.TemporaryDirectory() as temp, patch.object(c.random, "uniform", return_value=0.005):
                report = await c.collect(temp, connector=connect, duration=0.6, flush_seconds=0.02)
                self.assertEqual(report["status"], "stopped")
                for h in report["streams"].values():
                    self.assertEqual(h["connections"], 2)
                    self.assertEqual((h["accepted"],h["written"],h["rejected"]),(2,2,1))
                self.assertTrue(q.audit(temp, verify_data=True)["ok"])


class DiagnosticFailures(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        await c.collect(self.root, connector=scripted_connect, duration=0.07, flush_seconds=0.01)
        self.path, self.health = q.latest_health(self.root)

    async def test_current_run_pointer_wins_over_timestamp_sort(self):
        older = self.root / "runs" / "29990101-future-name"
        shutil.copytree(self.path.parent, older)
        h = dict(self.health, run_id=older.name)
        c.write_json(older/"health.json",h)
        self.assertEqual(q.latest_health(self.root)[0],self.path)

    async def test_bad_pointer_fails_instead_of_falling_back(self):
        for value in ({"run_id":"../escape"}, {"run_id":5}, []):
            c.write_json(self.root/"current_run.json",value)
            with self.subTest(value=value), self.assertRaises(ValueError):
                q.latest_health(self.root)

    async def test_corrupt_health_is_reported_as_integrity_failure(self):
        self.path.write_text("{")
        result = q.audit(self.root)
        self.assertFalse(result["ok"])
        self.assertTrue(result["errors"])

    async def test_missing_stream_config_cannot_be_called_healthy(self):
        cfg = self.path.with_name("config.json")
        value=json.loads(cfg.read_text());value["feeds"].pop();c.write_json(cfg,value)
        with self.assertRaises(ValueError):
            q.check_live(self.root)

    async def test_unexpected_partition_cannot_hide_beside_valid_data(self):
        part = next((self.root/"raw").rglob("*.parquet"))
        relative=list(part.relative_to(self.root/"raw").parts);relative[0]="invented_venue"
        rogue=self.root/"raw"/Path(*relative);rogue.parent.mkdir(parents=True)
        shutil.copy2(part,rogue)
        self.assertFalse(q.audit(self.root)["ok"])

    async def test_values_must_match_partition_identity(self):
        part=next((self.root/"raw").rglob("*.parquet"))
        table=pq.ParquetFile(part).read()
        index=table.schema.get_field_index("symbol")
        table=table.set_column(index,"symbol",pa.array(["ETHUSDT"]*table.num_rows))
        pq.write_table(table,part)
        result=q.audit(self.root)
        self.assertTrue(any("symbol values disagree" in e for e in result["errors"]))

    async def test_missing_sidecar_is_not_a_pass(self):
        next(self.path.parent.glob("example-*.json")).unlink()
        self.assertFalse(q.audit(self.root)["ok"])

    async def test_sidecar_cannot_read_outside_capture_or_use_negative_index(self):
        path=next(self.path.parent.glob("example-*.json"))
        original=json.loads(path.read_text())
        for changes in ({"parquet":"../outside.parquet"},{"row_index":-1},{"row_index":2**62}):
            c.write_json(path,original|changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                c.load_saved_example(self.root,path)

    async def test_corrupt_event_line_is_visible(self):
        with self.path.with_name("events.jsonl").open("a") as f:
            f.write("malformed event\n")
        self.assertFalse(q.audit(self.root)["ok"])

    async def test_null_required_column_is_rejected(self):
        part=next((self.root/"raw").rglob("*.parquet"))
        table=pq.ParquetFile(part).read()
        i=table.schema.get_field_index("ts_local")
        table=table.set_column(i,"ts_local",pa.array([None]*table.num_rows,type=pa.int64()))
        pq.write_table(table,part)
        self.assertFalse(q.audit(self.root)["ok"])

    async def test_truncated_parquet_is_reported(self):
        part=next((self.root/"raw").rglob("*.parquet"))
        part.write_bytes(part.read_bytes()[:100])
        self.assertFalse(q.audit(self.root,verify_data=True)["ok"])

    async def test_old_partial_is_reported_but_preserved(self):
        path=self.root/"raw"/"interrupted.partial";path.write_bytes(b"unfinished")
        os.utime(path,(time.time()-500,time.time()-500))
        result=q.audit(self.root)
        self.assertTrue(any("old unpublished" in w for w in result["warnings"]))
        self.assertTrue(path.exists())

    async def test_service_does_not_accept_another_process_health(self):
        fake=subprocess.CompletedProcess([],0,stdout="\tpid = 999999999\n",stderr="")
        with patch.object(service,"launchctl",return_value=fake):
            result=service.service_health(self.root,"fixture")
        self.assertFalse(result["ok"])
        self.assertIn("launchd job",result["issues"][-1])


if __name__ == "__main__":
    unittest.main()
