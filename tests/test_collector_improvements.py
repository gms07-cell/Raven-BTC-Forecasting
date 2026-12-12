"""D054 SYNTHETIC tests: timing privacy, routing, sequenced depth and failures."""
import asyncio
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import additional_collector as a
import additional_routes as routes
from collector_timing import Timing, clocks
import timed_depth_collector as d


NOW=1796510000000000


def snapshot():
    return dict(lastUpdateId=100,bids=[[str(100-i), '2'] for i in range(30)],
                asks=[[str(101+i), '3'] for i in range(30)])


def update(first=101,last=102):
    return dict(e='depthUpdate',s='BTCUSDT',E=NOW//1000,U=first,u=last,
                b=[['100','4']],a=[['101','5']])


class BookTests(unittest.TestCase):
    def test_bridge_delete_and_absolute_quantity(self):
        book=d.SequencedBook(snapshot(),NOW)
        self.assertIsNone(book.apply(update(90,100),NOW-100))
        top=book.apply(update(99,102),NOW+100)
        self.assertEqual(top['bids'][0],['100','4'])
        packet=update(103,105);packet['b']=[['100','0']]
        self.assertEqual(book.apply(packet,NOW+200)['bids'][0][0],'99')
        self.assertEqual(book.last,105)
        self.assertEqual(book.available_us,NOW+200)

    def test_failure_cases(self):
        for change in (dict(U=103),dict(s='ETHUSDT'),dict(E=None),dict(U=True),
                       dict(U=104,u=103),dict(b=[['105','1']]),dict(b=[['100','nan']]),
                       dict(b=[['100','1'],['100','2']]),dict(a=[['101','-1']])):
            with self.subTest(change=change):
                book=d.SequencedBook(snapshot(),NOW);packet=update();packet.update(change)
                with self.assertRaises((ValueError,KeyError)):book.apply(packet,NOW)
                self.assertFalse(book.valid)

    def test_unknown_snapshot_boundary_and_bounded_memory(self):
        book=d.SequencedBook(snapshot(),NOW)
        packet=update();packet['b']=[[str(100-i),'0'] for i in range(15)]+[[str(70-i),'1'] for i in range(20)]
        with self.assertRaises(d.Resync):book.apply(packet,NOW)
        book=d.SequencedBook(snapshot(),NOW)
        with patch.object(d,'MAX_LEVELS',30):
            packet=update();packet['b']=[['70','1']]
            with self.assertRaises(d.Resync):book.apply(packet,NOW)

    def test_snapshot_validation(self):
        for key,value in [('bids',[]),('lastUpdateId',True),('asks',[['100','1']]*30)]:
            packet=snapshot();packet[key]=value
            with self.assertRaises(ValueError):d.SequencedBook(packet,NOW)

    def test_no_retroactive_snapshot_availability(self):
        book=d.SequencedBook(snapshot(),NOW+1000)
        book.apply(update(),NOW)
        self.assertEqual(book.available_us,NOW+1000)

    def test_routes_cover_inventory_once(self):
        configured=routes.routes(a.BINANCE_STREAMS,a.BYBIT_TOPICS)
        for venue,key,wanted in [('binance','allowed_streams',a.BINANCE_STREAMS),('bybit','subscriptions',a.BYBIT_TOPICS)]:
            actual=[x for v,opts in configured if v==venue for x in opts[key]]
            self.assertCountEqual(actual,wanted)
            self.assertEqual(len(actual),len(set(actual)))
        self.assertEqual(a.SUPPLEMENTARY_CAP,96*1024**3)
        self.assertEqual(d.CAP,32*1024**3)
        with tempfile.TemporaryDirectory() as folder:
            # Other consumers of Store keep their previous default allocation.
            self.assertEqual(a.Store(folder,'fixture').max_total,40*1024**3)

    def test_isolated_connection_failure_not_hidden(self):
        health=dict(status='running',updated_us=NOW,stream_routes=routes.STREAM_ROUTES,
                    connections={'binance':{'state':'receiving'},'binance_eth_trade':{'state':'reconnecting'}})
        saved={'binance_ethusdt@aggTrade':dict(all_latest_valid=True,age_s=.1)}
        result=routes.inventory(health,saved,NOW)
        self.assertEqual(result['feeds']['binance_ethusdt@aggTrade']['status'],'reconnecting')
        self.assertFalse(result['all_expected_operational'])


class AsyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_telemetry_privacy_breakdown_cap(self):
        with tempfile.TemporaryDirectory() as folder:
            timing=Timing(folder)
            packet=dict(ts=NOW//1000,cts=NOW//1000-100,data=dict(T=NOW//1000-200,p='SECRET_PRICE',v='SECRET_SIZE'))
            self.assertEqual(clocks('bybit',packet),(NOW,NOW-100000,NOW-200000))
            timing.observe('bybit_orderbook.50.BTCUSDT','bybit',packet,NOW+600000,1000,21000,NOW-100000,'fixture','7')
            timing.observe_loop(.003)
            await timing.flush()
            text=timing.path.read_text();self.assertNotIn('SECRET',text)
            row=timing.summary()['feeds']['bybit_orderbook.50.BTCUSDT']
            self.assertEqual(row['late'],1);self.assertEqual(row['max_engine_to_provider_us'],100000)
            self.assertEqual(row['max_provider_to_receipt_us'],600000)
            self.assertEqual(row['max_processing_us'],20)
            timing.limit_bytes=timing.written
            await timing.flush();self.assertTrue(timing.file_capped)

    async def test_telemetry_write_error_does_not_stop_capture(self):
        with tempfile.TemporaryDirectory() as folder:
            timing=Timing(folder)
            with patch.object(Path,'open',side_effect=OSError):await timing.flush()
            self.assertEqual(timing.write_error,'OSError')

    async def test_ingress_overflow_and_reader_failure(self):
        class Socket:
            async def recv(self):return 'x'*100
        ingress=d.Ingress()
        with patch.object(d,'BUFFER_BYTES',150):
            reader=asyncio.create_task(ingress.reader(Socket()))
            with self.assertRaises(d.Resync):await reader
            with self.assertRaises(d.Resync):await ingress.next(reader)
        self.assertLessEqual(ingress.peak_bytes,150)

    async def test_session_persists_snapshots_deltas_and_rejects_gap(self):
        class Socket:
            def __init__(self):self.packets=[update(99,102),update(103,104),update(106,107)]
            async def recv(self):
                await asyncio.sleep(.01)
                if self.packets:return json.dumps(self.packets.pop(0))
                await asyncio.Future()
        def get(url):return a.json_bytes(snapshot()),NOW,time.monotonic_ns(),NOW-1000
        with tempfile.TemporaryDirectory() as folder:
            store=a.Store(folder,'SYNTHETIC',min_free=0);store.timing=Timing(Path(folder)/'timing')
            writer=asyncio.create_task(store.writer())
            with self.assertRaises(d.Resync):await d.session(store,Socket(),'fixture',{},get)
            await store.drain(writer,5)
            rows=[row for path in Path(folder).glob('raw/**/*.parquet') for row in a.pq.ParquetFile(path).read().to_pylist()]
            self.assertEqual(len(rows),4)
            deltas=[r for r in rows if r['event_type']=='delta']
            self.assertEqual(len(deltas),2)
            self.assertTrue(all(r['valid'] and r['book'] and r['source_us']==NOW for r in deltas))
            self.assertTrue(any(r['event_type']=='rejected' and not r['valid'] for r in rows))

    async def test_snapshot_timeout_closes_reader(self):
        closed=asyncio.Event()
        class Socket:
            async def recv(self):
                try:await asyncio.Future()
                finally:closed.set()
        def get(url):raise TimeoutError('fixture')
        with tempfile.TemporaryDirectory() as folder:
            store=a.Store(folder,'fixture',min_free=0)
            with self.assertRaises(TimeoutError):await d.session(store,Socket(),'fixture',{},get)
            self.assertTrue(closed.is_set())

    async def test_live_socket_fixture_recovers_with_new_snapshot(self):
        """Local fixture server, not live exchange evidence."""
        from websockets.asyncio.server import serve
        connections=0
        async def handler(ws):
            nonlocal connections
            connections+=1
            await ws.send(json.dumps(update()))
            if connections==1:
                await asyncio.sleep(.1);await ws.close()
            else:await ws.wait_closed()
        def get(url):return a.json_bytes(snapshot()),NOW,time.monotonic_ns(),NOW-1000
        with tempfile.TemporaryDirectory() as folder:
            store=a.Store(folder,'SYNTHETIC',min_free=0);store.timing=Timing(Path(folder)/'telemetry')
            writer=asyncio.create_task(store.writer())
            async with serve(handler,'127.0.0.1',0) as server:
                port=server.sockets[0].getsockname()[1]
                task=asyncio.create_task(d.capture(store,f'ws://127.0.0.1:{port}',get))
                try:
                    async with asyncio.timeout(8):
                        while store.health[d.FEED]['received']<2:await asyncio.sleep(.02)
                finally:
                    task.cancel();await asyncio.gather(task,return_exceptions=True)
            await store.drain(writer,5)
            rows=[row for path in Path(folder).glob('raw/**/*.parquet') for row in a.pq.ParquetFile(path).read().to_pylist()]
            snapshots=[r for r in rows if r['event_type']=='rest_snapshot']
            deltas=[r for r in rows if r['event_type']=='delta']
            self.assertEqual(len(snapshots),2)
            self.assertEqual(len({r['connection'] for r in deltas}),2)
            self.assertTrue(all(r['valid'] for r in deltas))


if __name__=='__main__':unittest.main()
