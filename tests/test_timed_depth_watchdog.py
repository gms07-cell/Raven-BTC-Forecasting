"""SYNTHETIC stale-connection recovery policy; no live prices or model fits."""
import unittest
import asyncio
import json
import tempfile
import time
from pathlib import Path
from unittest.mock import patch
from timed_depth_collector import DeliveryWatchdog
import timed_depth_collector as d
from test_collector_improvements import snapshot, update, NOW


class WatchdogTests(unittest.TestCase):
    def test_sustained_delays_trigger_only_after_minimum_evidence(self):
        control={};w=DeliveryWatchdog(control)
        for second in range(29):self.assertFalse(w.observe(0,600000,second))
        self.assertTrue(w.observe(0,600000,29))
        self.assertEqual(control,dict(last_reset=29,resets=1))

    def test_isolated_burst_does_not_trigger(self):
        w=DeliveryWatchdog({})
        for i in range(50):self.assertFalse(w.observe(0,3_000_000,i*.02))
        self.assertFalse(w.observe(0,600000,65))
        self.assertEqual(len(w.late),1)

    def test_cooldown_survives_reconnection(self):
        shared={'last_reset':29,'resets':1};w=DeliveryWatchdog(shared)
        for i in range(31,329):self.assertFalse(w.observe(0,600000,i))
        self.assertTrue(w.observe(0,600000,329));self.assertEqual(shared['resets'],2)

    def test_unknown_fresh_and_future_sources_do_not_trigger(self):
        w=DeliveryWatchdog({})
        for t in range(1000):
            for source in (None,1_000_000,499999):self.assertFalse(w.observe(source,500000,t))
        self.assertEqual(len(w.late),0)

    def test_bookkeeping_is_bounded(self):
        w=DeliveryWatchdog({'last_reset':0})
        for i in range(20000):w.observe(0,600000,i/1000)
        self.assertLessEqual(len(w.late),6001)


class PersistenceTests(unittest.IsolatedAsyncioTestCase):
    async def test_stale_rows_saved_before_reconnect_request(self):
        class Socket:
            latency=.1
            def __init__(self):self.n=100
            async def recv(self):
                await asyncio.sleep(.01);self.n+=1
                return json.dumps(update(self.n,self.n))
        def get(url):return d.a.json_bytes(snapshot()),NOW,time.monotonic_ns(),NOW-1000
        policy={**DeliveryWatchdog.POLICY,'minimum_events':3,'minimum_span_s':0}
        with tempfile.TemporaryDirectory() as folder,patch.object(DeliveryWatchdog,'POLICY',policy):
            store=d.a.Store(folder,'SYNTHETIC',min_free=0);store.timing=d.Timing(Path(folder)/'telemetry')
            writer=asyncio.create_task(store.writer());control={}
            with self.assertRaises(d.DeliveryDelay):await d.session(store,Socket(),'fixture',{},get,control)
            await store.drain(writer,5)
            rows=[r for p in Path(folder).glob('raw/**/*.parquet') for r in d.a.pq.ParquetFile(p).read().to_pylist()]
            self.assertEqual(sum(r['event_type']=='delta' and r['valid'] for r in rows),3)
            self.assertEqual(control['resets'],1)


if __name__=='__main__':unittest.main()
