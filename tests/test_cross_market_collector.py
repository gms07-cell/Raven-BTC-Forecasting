"""Synthetic messages and localhost reconnect fixture; no market-value reads."""
import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from websockets.asyncio.server import serve
import cross_market_collector as c
import additional_collector as a

T='2020-01-01T00:00:00Z'
def ticker():
    return dict(type='ticker',product_id='BTC-USD',time=T,sequence=1,
                best_bid='99',best_ask='101',best_bid_size='2',best_ask_size='3')
def ack():
    return {'type':'subscriptions','channels':[{'name':k,'product_ids':['BTC-USD']}
        for k in ('ticker','matches','heartbeat','status')]}


class ValidationTests(unittest.TestCase):
    def test_http_has_total_timeout_size_cap_and_rejects_failures(self):
        with patch.object(c.subprocess,'run',return_value=SimpleNamespace(returncode=0,stdout=b'{}')) as run:
            self.assertEqual(c.bounded_http('https://fixture.invalid')[0],b'{}')
            argv=run.call_args.args[0]
            self.assertIn('--max-time',argv);self.assertIn('--max-filesize',argv)
            self.assertEqual(run.call_args.kwargs['timeout'],25)
        with patch.object(c.subprocess,'run',return_value=SimpleNamespace(returncode=22,stdout=b'error')):
            with self.assertRaises(OSError):c.bounded_http('https://fixture.invalid')
        with patch.object(c.subprocess,'run',return_value=SimpleNamespace(returncode=0,stdout=b'x'*(a.MAX_FRAME+1))):
            with self.assertRaises(ValueError):c.bounded_http('https://fixture.invalid')

    def test_coinbase_schema_identity_and_side(self):
        self.assertEqual(c.classify('coinbase',ticker())[0][0],'coinbase_BTC_USD_ticker')
        for key,value in [('product_id','ETH-USD'),('best_bid','102'),('best_ask_size','nan'),('time','2020-01-01')]:
            bad=ticker();bad[key]=value
            with self.assertRaises(ValueError):c.classify('coinbase',bad)
        trade=dict(type='match',product_id='BTC-USD',time=T,sequence=2,trade_id=3,price='100',size='2',side='sell')
        self.assertEqual(c.classify('coinbase',trade)[0][2],'match')
        trade['side']='unknown'
        with self.assertRaises(ValueError):c.classify('coinbase',trade)

    def test_acknowledgements(self):
        self.assertEqual(c.classify('coinbase',ack())[0][2],'ack')
        bad=ack();bad['channels'].pop()
        with self.assertRaises(ValueError):c.classify('coinbase',bad)
        k={'method':'subscribe','success':True,'time_out':T,'result':{'channel':'ticker','symbol':'BTC/USD'}}
        self.assertEqual(c.classify('kraken',k)[0][3],'ticker:BTC/USD')
        k['success']=False
        with self.assertRaises(ValueError):c.classify('kraken',k)

    def test_kraken_missing_time_is_unknown_not_receipt(self):
        k={'channel':'ticker','type':'snapshot','data':[{'symbol':'USDT/USD','bid':.99,'ask':1.01,'bid_qty':3,'ask_qty':4}]}
        self.assertIsNone(c.classify('kraken',k)[0][1])
        k['data'][0]['timestamp']=T
        self.assertEqual(c.classify('kraken',k)[0][1],c.iso_us(T))
        k['data'][0]['symbol']='BTC/EUR'
        with self.assertRaises(ValueError):c.classify('kraken',k)

    def test_kraken_batch_oldest_timestamp_and_wrong_mixed_identity(self):
        trade={'symbol':'BTC/USD','side':'buy','qty':1,'price':100,'trade_id':1,'timestamp':T}
        p={'channel':'trade','type':'update','data':[trade,{**trade,'timestamp':'2020-01-01T00:00:01Z'}]}
        self.assertEqual(c.classify('kraken',p)[0][1],c.iso_us(T))
        p['data'][1]['symbol']='USDT/USD'
        with self.assertRaises(ValueError):c.classify('kraken',p)

    def test_rest_schemas_reject_html_empty_and_wrong_instrument(self):
        for name,_,_ in c.REST:
            with self.assertRaises((ValueError,KeyError,TypeError)):c.rest_validate(name,b'{}')
        self.assertIsNone(c.rest_validate('fomc_calendar',b'<html>FOMC Meeting calendars</html>'))
        self.assertIsNone(c.rest_validate('bls_calendar',b'BEGIN:VCALENDAR\nBEGIN:VEVENT'))
        self.assertIsNone(c.rest_validate('bea_calendar',b'Bureau of Economic Analysis Release Schedule'))
        p={'result':[{'base_currency':'BTC','kind':'option','instrument_name':'BTC-FIXTURE-C',
           'strike':100,'option_type':'call','expiration_timestamp':123}]}
        self.assertIsNone(c.rest_validate('deribit_BTC_option_instruments',json.dumps(p)))
        p['result'][0]['base_currency']='ETH'
        with self.assertRaises(ValueError):c.rest_validate('deribit_BTC_option_instruments',json.dumps(p))

    def test_block_source_time_controls_quarantine(self):
        blocks=[{'id':'a'*64,'height':1,'timestamp':1},{'id':'b'*64,'height':2,'timestamp':2}]
        source=c.rest_validate('mempool_blocks',json.dumps(blocks))
        self.assertEqual(source,1_000_000)
        self.assertEqual(a.partition(a.HOLDOUT_END_US+1,source)[0],'quarantine')

    def test_status_missing_inventory_and_refuses_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            h=dict(run_id='fixture',pid=1,status='running',updated_us=a.now_us(),feeds={},connections={},clock_anomalies=0,bytes_total=0)
            (p/'health.json').write_text(json.dumps(h))
            result=c.status(p)
            self.assertEqual(set(result['feeds']),set(c.EXPECTED))
            self.assertTrue(all(v['state']=='missing' for v in result['feeds'].values()))
            store=a.Store(p,'fixture',min_free=0)
            row=dict(feed='coinbase_BTC_USD_ticker',run_id='fixture',connection='fixture',receipt_us=a.now_us(),
                mono_ns=1,source_us=None,valid=True,flags='',sequence='',event_type='ticker',payload=b'SECRET MARKET VALUES',book=None)
            feed,count,latest,path=store.write_batch([row])[0]
            h['feeds'][feed]=dict(last_file=path,written=count,invalid=0)
            (p/'health.json').write_text(json.dumps(h))
            original=c.pq.ParquetFile
            class Guard:
                def __init__(self,path):self.file=original(path)
                def read(self,columns):
                    assert set(columns)<=set(a.SAFE_COLUMNS)
                    return self.file.read(columns=columns)
            with patch.object(c.pq,'ParquetFile',Guard):
                self.assertEqual(c.status(p)['feeds'][feed]['state'],'persisted')


class RecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_socket_disconnect_reconnect_and_persistence(self):
        connections=0
        async def handler(ws):
            nonlocal connections
            connections+=1
            await ws.recv()
            await ws.send(json.dumps(ack()))
            await ws.send(json.dumps(ticker()))
            if connections==1:await ws.close()
            else:await asyncio.sleep(5)
        with tempfile.TemporaryDirectory() as tmp:
            store=a.Store(tmp,'fixture',min_free=0)
            async with serve(handler,'127.0.0.1',0) as server:
                task=asyncio.create_task(c.websocket(store,'coinbase',f'ws://127.0.0.1:{server.sockets[0].getsockname()[1]}'))
                try:
                    for _ in range(60):
                        if store.health['coinbase_BTC_USD_ticker']['received']>=2:break
                        await asyncio.sleep(.05)
                    self.assertGreaterEqual(connections,2)
                    self.assertGreaterEqual(store.health['coinbase_BTC_USD_ticker']['received'],2)
                    self.assertTrue(store.connections['coinbase']['subscriptions_verified'])
                finally:
                    task.cancel();await asyncio.gather(task,return_exceptions=True)
            rows=[]
            while not store.queue.empty():rows.append(store.queue.get_nowait()[0])
            results=store.write_batch(rows)
            self.assertTrue(results)
            self.assertGreaterEqual(len({r['connection'] for r in rows}),2)


if __name__=='__main__':unittest.main()
