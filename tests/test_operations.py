"""Invented fixtures only. Live verification is performed separately against saved data."""
import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import collector as c
import collector_service as service
import data_quality as quality
from test_collector import Connection, payload


def bybit_quote(seq=10):
    return dict(topic="orderbook.1.BTCUSDT", type="snapshot", ts=1_800_000_000_001,
                cts=1_800_000_000_000, data=dict(s="BTCUSDT", u=seq, seq=1000,
                b=[["100.0", "2"]], a=[["100.1", "3"]]))


def bybit_trades():
    return dict(topic="publicTrade.BTCUSDT", type="snapshot", ts=1_800_000_000_001,
                data=[dict(s="BTCUSDT", S=side, T=1_800_000_000_000, i=f"trade-{i}",
                           seq=1000, p="100.1", v="0.1", BT=False, RPI=False)
                      for i, side in enumerate(("Buy", "Sell"))])


class BybitParsing(unittest.TestCase):
    def decode(self, packet, index=2):
        return c.interpret_frames(c.BYBIT_FEEDS[index], json.dumps(packet), 123, "fixture", 1)

    def test_trade_batch_keeps_every_trade_and_both_clocks(self):
        rows = self.decode(bybit_trades(), 3)
        self.assertEqual(len(rows), 2)
        self.assertEqual([r["trade_id"] for r in rows], ["trade-0", "trade-1"])
        self.assertEqual([r["is_buyer_maker"] for r in rows], [False, True])
        for row in rows:
            self.assertEqual(row["ts_local"], 123)
            self.assertEqual(row["ts_exchange"], 1_800_000_000_001_000)
            self.assertEqual(row["ts_transaction"], 1_800_000_000_000_000)
            h = c.StreamHealth()
            self.assertEqual(c.observe(row, h)["id_status"], "not_sequenced")
            self.assertEqual(h.missing_agg_ids, 0)

    def test_snapshot_and_service_reset(self):
        h = c.StreamHealth()
        rows = [c.observe(self.decode(bybit_quote(i))[0], h) for i in (100, 1, 2)]
        self.assertEqual([r["id_status"] for r in rows], ["first", "reset", "forward"])
        self.assertEqual(h.id_high_water, 2)
        self.assertEqual(h.older_ids, 0)

    def test_delta_cannot_be_mistaken_for_a_complete_quote(self):
        with self.assertRaises(ValueError):
            self.decode(bybit_quote() | {"type": "delta"})
        with self.assertRaises(ValueError):
            self.decode(bybit_quote() | {"topic": "orderbook.50.BTCUSDT"})

    def test_empty_side_is_retained_and_flagged(self):
        packet = bybit_quote()
        packet["data"]["b"] = []
        row = self.decode(packet)[0]
        self.assertEqual(row["quote_status"], "empty_side")
        self.assertEqual(row["bid_qty"], 0)

    def test_controls_do_not_count_as_market_data(self):
        self.assertEqual(self.decode({"op": "subscribe", "success": True}), [])
        self.assertEqual(self.decode({"op": "ping", "success": True, "ret_msg": "pong"}), [])
        with self.assertRaises(OSError):
            self.decode({"op": "subscribe", "success": False, "ret_msg": "bad topic"})

    def test_invalid_trade_batch_rejected_atomically(self):
        packet = bybit_trades()
        packet["data"][1]["S"] = "Unknown"
        with self.assertRaises(ValueError):
            self.decode(packet, 3)


class Operations(unittest.IsolatedAsyncioTestCase):
    async def test_mixed_venue_pipeline_subscribes_persists_and_audits(self):
        subscriptions = []
        def connect(url, **_):
            if "binance" in url:
                feed = next(f for f in c.FEEDS[:2] if f.url == url)
                return Connection([json.dumps(payload(feed))])
            connection = Connection([])
            async def send(raw):
                request = json.loads(raw)
                if request["op"] == "subscribe":
                    topic = request["args"][0]
                    subscriptions.append(topic)
                    packet = bybit_quote() if topic.startswith("orderbook") else bybit_trades()
                    connection.socket.frames = iter([json.dumps({"op":"subscribe", "success":True}), json.dumps(packet)])
            connection.socket.send = send
            return connection

        with tempfile.TemporaryDirectory() as temp:
            report = await c.collect(temp, duration=0.18, connector=connect,
                                     feeds=c.BYBIT_FEEDS, flush_seconds=0.01)
            self.assertEqual(report["status"], "stopped")
            self.assertCountEqual(subscriptions, ["orderbook.1.BTCUSDT", "publicTrade.BTCUSDT"])
            self.assertEqual([report["streams"][f.name]["written"] for f in c.BYBIT_FEEDS], [1,1,1,2])
            audit = quality.audit(temp)
            self.assertTrue(audit["ok"], audit["errors"])
            self.assertEqual(audit["verified_examples"], 4)
            # Deleting a published file must fail the disk/health reconciliation.
            next((Path(temp) / "raw").rglob("*.parquet")).unlink()
            broken = quality.audit(temp)
            self.assertFalse(broken["ok"])

    async def test_api_rejects_invalid_configuration(self):
        for kwargs in ({"duration":float("nan")}, {"batch_rows":1.5}, {"idle":0}, {"flush_seconds":-1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                await c.collect("unused", **kwargs)

    async def test_malformed_frames_do_not_keep_feed_alive(self):
        class BadSocket:
            async def recv(self):
                await asyncio.sleep(0.001)
                return '{"op":"ping", "success":true}'
            async def close(self):
                pass
        def connect(*_, **__):
            connection = Connection([])
            connection.socket = BadSocket()
            return connection
        with tempfile.TemporaryDirectory() as temp, patch.object(c.random, "uniform", return_value=0.001):
            report = await c.collect(temp, duration=0.12, idle=0.02, connector=connect)
            self.assertEqual(report["status"], "incomplete")
            self.assertTrue(all(s["rejected"] > 0 and s["disconnects"] > 0 for s in report["streams"].values()))


class HealthChecks(unittest.TestCase):
    def test_fresh_persisted_all_feed_requirement(self):
        now = 1_800_000_000_000_000
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp) / "runs" / "fixture"
            run.mkdir(parents=True)
            health = {f.name:c.StreamHealth(state="receiving", written=1, accepted=1,
                      last_local=now, last_written_local=now) for f in c.FEEDS}
            with patch.object(c, "utc_us", return_value=now):
                c.snapshot(run, health, now-1_000_000, "running", asyncio.Queue())
            self.assertTrue(quality.check_live(temp, now_us=now)["ok"])
            self.assertFalse(quality.check_live(temp, now_us=now+16_000_000)["ok"])
            health[c.FEEDS[3].name].last_local = now-60_000_000
            with patch.object(c, "utc_us", return_value=now):
                report = c.snapshot(run, health, now-1_000_000, "running", asyncio.Queue())
            self.assertFalse(report["healthy"])
            self.assertFalse(quality.check_live(temp, now_us=now)["ok"])

    def test_service_uses_selected_venue_and_graceful_exit_window(self):
        config = service.service_config("/tmp/raven-test", "bybit")
        self.assertIn("bybit", config["ProgramArguments"])
        self.assertEqual(config["ProgramArguments"][:2], ["/usr/bin/caffeinate", "-is"])
        self.assertTrue(config["KeepAlive"])
        self.assertGreaterEqual(config["ExitTimeOut"], 15)


if __name__ == "__main__":
    unittest.main()
