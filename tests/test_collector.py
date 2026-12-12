"""All frames here are invented fixtures. Tests never open an exchange connection."""
import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pyarrow.parquet as pq
import collector as c


def payload(feed, seq=10):
    frame = {"s": "BTCUSDT"}
    if feed.stream == "aggTrade":
        frame.update(e="aggTrade", E=1_800_000_000_000, T=1_799_999_999_999,
                     a=seq, f=50, l=51, p="100.01", q="0.1200", m=True)
    else:
        frame.update(u=seq, b="100.00", a="100.01", B="0.5", A="1.2")
        if feed.venue == "binance_um":
            frame.update(e="bookTicker", E=1_800_000_000_000, T=1_799_999_999_999)
    return frame


def interpreted(feed, seq=10, ts=1_800_000_000_001_000):
    return c.interpret_message(feed, json.dumps(payload(feed, seq)), ts, "test", 1)


class Socket:
    """Serve scripted frames. A drained script stays open until shutdown or the watchdog."""
    def __init__(self, frames):
        self.frames = iter(frames)
        self.closed = asyncio.Event()

    async def recv(self):
        await asyncio.sleep(0)
        item = next(self.frames, None)
        if item is None:
            await self.closed.wait()
            raise EOFError("closed")
        if isinstance(item, Exception):
            raise item
        return item

    async def close(self):
        self.closed.set()


class Connection:
    def __init__(self, frames):
        self.socket = Socket(frames)

    async def __aenter__(self):
        return self.socket

    async def __aexit__(self, *_):
        await self.socket.close()


class Decoding(unittest.TestCase):
    def test_clocks_and_rejections(self):
        self.assertIsNone(interpreted(c.FEEDS[0])["ts_exchange"])
        for feed in c.FEEDS[1:]:
            row = interpreted(feed)
            self.assertEqual(row["ts_exchange"], 1_800_000_000_000_000)
            self.assertEqual(row["ts_transaction"], 1_799_999_999_999_000)
        for changes in ({"s": "ETHUSDT"}, {"e": "trade"}, {"f": 500}, {"m": "false"},
                        {"q": "NaN"}, {"p": "0"}, {"a": True}, {"E": "yesterday"}):
            packet = payload(c.FEEDS[1]) | changes
            with self.subTest(changes=changes), self.assertRaises((ValueError, KeyError)):
                c.interpret_message(c.FEEDS[1], json.dumps(packet), 99, "test", 1)

    def test_gap_semantics_and_clock_step(self):
        for feed in (c.FEEDS[0], c.FEEDS[1]):
            health = c.StreamHealth()
            seqs = [10, 12, 12, 11, 13]
            rows = [c.observe(interpreted(feed, seq, ts=100-i), health) for i, seq in enumerate(seqs)]
            expected = "jump" if feed.stream == "aggTrade" else "forward"
            self.assertEqual([r["id_status"] for r in rows], ["first", expected, "repeat", "older", "forward"])
            self.assertEqual(health.missing_agg_ids, 1 if feed.stream == "aggTrade" else 0)
            self.assertEqual(health.local_clock_backsteps, 4)

    def test_anomalous_quotes_retained(self):
        feed = c.FEEDS[0]
        for fields, status in [({"b":"101"}, "crossed"), ({"a":"100"}, "locked"), ({"B":"0"}, "empty_side")]:
            row = c.interpret_message(feed, json.dumps(payload(feed) | fields), 11, "test", 1)
            health = c.StreamHealth()
            c.observe(row, health)
            self.assertEqual(row["quote_status"], status)
            self.assertEqual(health.abnormal_quotes, 1)

    def test_partitions_atomicity_and_lock(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [c.observe(interpreted(c.FEEDS[0], ts=stamp), c.StreamHealth())
                    for stamp in (3_599_999_999, 3_600_000_000)]
            groups = list(c.partition_entries([(r, None) for r in rows]))
            self.assertEqual(len(groups), 2)
            for group in groups:
                c.save_group(root, group)
            parts = sorted(root.rglob("*.parquet"))
            self.assertEqual([p.parent.name for p in parts], ["00", "01"])
            self.assertEqual(pq.ParquetFile(parts[0]).schema_arrow, c.SCHEMAS["bookTicker"])
            with patch.object(c.pq, "write_table", side_effect=OSError("disk full")), self.assertRaises(OSError):
                c.save_group(root, groups[0])
            self.assertEqual(sorted(root.rglob("*.parquet")), parts)
            self.assertFalse(list(root.rglob("*.partial")))
            with c.output_lock(root), self.assertRaisesRegex(RuntimeError, "already holds"):
                with c.output_lock(root):
                    pass
            with c.output_lock(root):
                pass


class Pipeline(unittest.IsolatedAsyncioTestCase):
    async def test_receive_before_parse(self):
        socket = AsyncMock()
        seen = []
        async def recv():
            seen.append("frame")
            return b"not JSON"
        socket.recv.side_effect = recv
        with patch.object(c, "utc_us", side_effect=lambda: seen.append("stamp") or 42):
            self.assertEqual(await c.receive_message(socket), (b"not JSON", 42))
        self.assertEqual(seen, ["frame", "stamp"])

    async def test_pipeline_reconnects_drains_and_replays(self):
        attempts = {}
        def connect(url, **_):
            feed = next(f for f in c.FEEDS if f.url == url)
            attempt = attempts[url] = attempts.get(url, 0) + 1
            if attempt == 1:
                return Connection(["{", json.dumps(payload(feed, 10)), OSError("fixture disconnect")])
            return Connection([json.dumps(payload(feed, 12))])

        with tempfile.TemporaryDirectory() as temp, patch.object(c.random, "uniform", return_value=0.005):
            root = Path(temp)
            report = await c.collect(root, duration=0.45, connector=connect, flush_seconds=0.03)
            self.assertEqual(report["status"], "stopped")
            for feed in c.FEEDS:
                h = report["streams"][feed.name]
                self.assertEqual((h["frames"], h["rejected"], h["accepted"], h["written"]), (3,1,2,2))
                self.assertEqual(h["connections"], 2)
                sample, stored = c.read_saved_example(root, feed.name)
                replay = c.interpret_message(feed, sample["raw"], stored["ts_local"], stored["run_id"], stored["connection_id"])
                self.assertEqual(c.observe(replay, c.StreamHealth()), stored)
                self.assertEqual(h["missing_agg_ids"], int(feed.stream == "aggTrade"))
            rows = sum(pq.ParquetFile(p).metadata.num_rows for p in root.rglob("*.parquet"))
            self.assertEqual(rows, 8)
            self.assertFalse(list(root.rglob("*.partial")))
            report2 = await c.collect(root, duration=0.15, connector=connect)
            self.assertNotEqual(report["run_id"], report2["run_id"])
            self.assertEqual(sum(pq.ParquetFile(p).metadata.num_rows for p in root.rglob("*.parquet")), 12)

    async def test_silent_socket_retries_and_is_incomplete(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(c.random, "uniform", return_value=0.003):
            report = await c.collect(temp, duration=0.15, idle=0.015, connector=lambda *_a, **_kw: Connection([]))
            self.assertEqual(report["status"], "incomplete")
            for h in report["streams"].values():
                self.assertGreaterEqual(h["connections"], 2)
                self.assertGreaterEqual(h["disconnects"], 1)
                self.assertEqual(h["written"], 0)

    async def test_one_silent_feed_cannot_hide_behind_the_other_three(self):
        def connect(url, **_):
            feed = next(f for f in c.FEEDS if f.url == url)
            return Connection([] if feed is c.FEEDS[-1] else [json.dumps(payload(feed))])
        with tempfile.TemporaryDirectory() as temp:
            h = await c.collect(temp, duration=0.18, connector=connect, flush_seconds=0.01)
            self.assertEqual(h["status"], "incomplete")
            self.assertEqual([h["streams"][feed.name]["written"] for feed in c.FEEDS], [1, 1, 1, 0])

    async def test_failed_write_is_fatal(self):
        def connect(url, **_):
            feed = next(f for f in c.FEEDS if f.url == url)
            return Connection([json.dumps(payload(feed))])
        with tempfile.TemporaryDirectory() as temp, patch.object(c.pq, "write_table", side_effect=OSError("disk full")):
            with self.assertRaises(ExceptionGroup):
                await asyncio.wait_for(c.collect(temp, duration=3, connector=connect, batch_rows=1), 2)
            root = Path(temp)
            h = json.loads(next(root.rglob("health.json")).read_text())
            self.assertEqual(h["status"], "failed")
            self.assertFalse(list(root.rglob("*.parquet")))


if __name__ == "__main__":
    unittest.main()
