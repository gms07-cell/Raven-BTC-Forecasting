"""Independent public USD-market/context capture; no modelling or old-data reads.

Uses the unchanged bounded additional Store. A separate process/output/service
means neither existing collector needs a restart. All saved market values remain
opaque to health checks and quarantined under the existing boundary.
"""
from __future__ import annotations
import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import time
import uuid

import pyarrow.parquet as pq
from websockets.asyncio.client import connect
import additional_collector as a

OUTPUT = a.ROOT / 'data/cross_market'
ENDPOINTS = {'coinbase':'wss://ws-feed.exchange.coinbase.com', 'kraken':'wss://ws.kraken.com/v2'}
KRAKEN_SYMBOLS = ('BTC/USD','USDT/USD','USDC/USD')
REST = [
    ('deribit_BTC_option_instruments','https://www.deribit.com/api/v2/public/get_instruments?currency=BTC&kind=option&expired=false',3600),
    ('mempool_fees','https://mempool.space/api/v1/fees/recommended',60),
    ('mempool_stats','https://mempool.space/api/mempool',60),
    ('mempool_blocks','https://mempool.space/api/blocks',60),
    ('fomc_calendar','https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm',86400),
    ('bea_calendar','https://www.bea.gov/news/schedule',86400),
]
UNAVAILABLE = {'bls_calendar':'Official HTML and ICS requests returned HTTP 403; not polled.',
               'cme_realtime':'Paid/licensed access not configured; no purchase made.',
               'traditional_market_realtime':'Daily archives acquired; timely licensed intraday feed not configured.'}


def iso_us(value):
    d = datetime.fromisoformat(value.replace('Z','+00:00'))
    if d.tzinfo is None:
        raise ValueError('timestamp requires timezone')
    return int(d.timestamp()*1e6)


def bounded_http(url):
    """Bound total DNS/connect/transfer time; urllib's per-socket timeout is insufficient."""
    start=a.now_us()
    result=subprocess.run(['/usr/bin/curl','-fLsS','--connect-timeout','8','--max-time','20',
        '--max-filesize',str(a.MAX_FRAME),'--user-agent','Raven-public-research/1.0',url],
        capture_output=True,timeout=25)
    receipt,mono=a.now_us(),time.monotonic_ns()
    if result.returncode:
        raise OSError('public HTTP transport failed; curl code '+str(result.returncode))
    if len(result.stdout)>a.MAX_FRAME:raise ValueError('response exceeds bound')
    return result.stdout,receipt,mono,start


def classify(venue, p):
    """Structural ingestion checks; does not claim complete gap-free feeds."""
    if not isinstance(p, dict): raise ValueError('object required')
    if venue == 'coinbase':
        kind = p['type']
        if kind == 'error': raise ValueError('provider subscription error')
        if kind == 'subscriptions':
            channels = {c['name']:set(c.get('product_ids',[])) for c in p['channels']}
            if not all('BTC-USD' in channels.get(k,set()) for k in ('ticker','matches','heartbeat')) or 'status' not in channels:
                raise ValueError('incomplete Coinbase acknowledgement')
            return [('coinbase_ack', None, 'ack', '')]
        if kind == 'status':
            products = {r['id']:r for r in p['products']}
            if products['BTC-USD']['base_currency'] != 'BTC' or products['BTC-USD']['quote_currency'] != 'USD':
                raise ValueError('status instrument mismatch')
            return [('coinbase_status',None,kind,'')]
        if kind not in ('ticker','match','last_match','heartbeat') or p['product_id'] != 'BTC-USD':
            raise ValueError('unexpected Coinbase identity')
        source = iso_us(p['time'])
        if kind == 'ticker':
            if a.number(p['best_bid'],positive=True) >= a.number(p['best_ask'],positive=True):
                raise ValueError('crossed quote')
            a.number(p['best_bid_size']); a.number(p['best_ask_size'])
        elif kind in ('match','last_match'):
            a.number(p['price'],positive=True); a.number(p['size'],positive=True)
            if p['side'] not in ('buy','sell'): raise ValueError('invalid maker side')
            int(p['trade_id'])
        else:
            int(p['last_trade_id'])
        return [('coinbase_BTC_USD_'+('match' if kind=='last_match' else kind),source,kind,str(int(p['sequence'])))]
    if venue != 'kraken': raise ValueError('unknown venue')
    if p.get('method') == 'subscribe':
        if p.get('success') is not True: raise ValueError('Kraken subscription rejected')
        result=p['result']
        if result['channel'] not in ('ticker','trade') or result['symbol'] not in KRAKEN_SYMBOLS:
            raise ValueError('wrong Kraken acknowledgement')
        if result['channel']=='trade' and result['symbol']!='BTC/USD': raise ValueError('unrequested trade')
        return [('kraken_ack',iso_us(p['time_out']),'ack',result['channel']+':'+result['symbol'])]
    channel=p['channel']
    if channel=='heartbeat': return [('kraken_heartbeat',None,'heartbeat','')]
    if channel=='status':
        if not p['data'] or not isinstance(p['data'][0]['system'],str): raise ValueError('missing system status')
        return [('kraken_status',None,'status','')]
    if channel not in ('ticker','trade') or p['type'] not in ('snapshot','update') or not p['data']:
        raise ValueError('bad Kraken channel/data')
    symbols={r['symbol'] for r in p['data']}
    if len(symbols)!=1: raise ValueError('mixed instruments in frame')
    symbol=next(iter(symbols))
    if symbol not in KRAKEN_SYMBOLS or channel=='trade' and symbol!='BTC/USD': raise ValueError('wrong pair')
    times=[]
    for row in p['data']:
        if channel=='ticker':
            if a.number(row['bid'],positive=True)>=a.number(row['ask'],positive=True): raise ValueError('crossed ticker')
            a.number(row['bid_qty']);a.number(row['ask_qty'])
            # Provider snapshots may omit timestamp. Preserve unknown, never substitute receipt.
            if row.get('timestamp'): times.append(iso_us(row['timestamp']))
        else:
            a.number(row['price'],positive=True);a.number(row['qty'],positive=True)
            if row['side'] not in ('buy','sell'): raise ValueError('invalid taker side')
            int(row['trade_id']);times.append(iso_us(row['timestamp']))
    return [('kraken_'+symbol.replace('/','_')+'_'+channel,min(times) if times else None,p['type'],'')]


async def websocket(store, venue, endpoint=None):
    delay=1
    while True:
        connection=uuid.uuid4().hex
        state=store.connections[venue]={'state':'connecting','updated_us':a.now_us(),'acks':[]}
        try:
            async with connect(endpoint or ENDPOINTS[venue],open_timeout=15,close_timeout=3,
                               ping_interval=20,ping_timeout=20,max_size=a.MAX_FRAME,max_queue=16,proxy=None) as ws:
                if venue=='coinbase':
                    await ws.send(json.dumps({'type':'subscribe','product_ids':['BTC-USD'],
                                             'channels':['ticker','matches','heartbeat','status']}))
                else:
                    await ws.send(json.dumps({'method':'subscribe','params':{'channel':'ticker',
                       'symbol':KRAKEN_SYMBOLS,'snapshot':True,'event_trigger':'bbo'}}))
                    await ws.send(json.dumps({'method':'subscribe','params':{'channel':'trade',
                       'symbol':['BTC/USD'],'snapshot':False}}))
                state.update(state='connected',connected_us=a.now_us())
                while True:
                    raw=await asyncio.wait_for(ws.recv(),45)
                    receipt,mono=a.now_us(),time.monotonic_ns()
                    state['updated_us']=receipt
                    try:
                        items=classify(venue,json.loads(raw))
                    except (ValueError,KeyError,TypeError,OverflowError):
                        await store.put(venue+'_rejected',connection,raw,receipt,mono,valid=False,event='schema_reject')
                        raise ValueError('market schema rejected') from None
                    for feed,source,event,sequence in items:
                        await store.put(feed,connection,raw,receipt,mono,source=source,event=event,sequence=sequence)
                        if event=='ack':
                            state['acks']=sorted(set(state['acks'])|{sequence or 'all_requested'})
                    expected=1 if venue=='coinbase' else 4
                    state['subscriptions_verified']=len(state['acks'])==expected
                    if receipt-state['connected_us']>20_000_000 and not state['subscriptions_verified']:
                        raise ValueError('subscription acknowledgements incomplete')
                    delay=1
        except a.ResourceLimit: raise
        except Exception as exc:
            state.update(state='retrying',error_type=type(exc).__name__,updated_us=a.now_us())
            await store.put(venue+'_connection',connection,b'{}',a.now_us(),time.monotonic_ns(),
                            valid=False,event='disconnect',flags=type(exc).__name__)
            await asyncio.sleep(delay)
            delay=min(60,delay*2)


def rest_validate(feed, raw):
    """Return semantic source time where known, never HTTP receipt as source."""
    if feed=='fomc_calendar':
        if b'FOMC' not in raw or b'Meeting calendars' not in raw: raise ValueError('calendar identity')
        return None
    if feed=='bls_calendar':
        if b'BEGIN:VCALENDAR' not in raw or b'BEGIN:VEVENT' not in raw: raise ValueError('calendar schema')
        return None
    if feed=='bea_calendar':
        if b'Release Schedule' not in raw or b'Bureau of Economic Analysis' not in raw:
            raise ValueError('BEA calendar identity')
        return None
    p=json.loads(raw)
    if feed=='deribit_BTC_option_instruments':
        if p.get('error') or not p.get('result'): raise ValueError('empty/error instrument catalogue')
        for r in p['result']:
            if r['base_currency']!='BTC' or r['kind']!='option' or not r['instrument_name'].startswith('BTC-'):
                raise ValueError('instrument identity')
            a.number(r['strike'],positive=True)
            if r['option_type'] not in ('call','put') or int(r['expiration_timestamp'])<=0: raise ValueError('expiry/type')
        return None
    if feed=='mempool_fees':
        for k in ('fastestFee','halfHourFee','hourFee','economyFee','minimumFee'): a.number(p[k])
    elif feed=='mempool_stats':
        for k in ('count','vsize','total_fee'): a.number(p[k])
        if not isinstance(p['fee_histogram'],list): raise ValueError('histogram missing')
    elif feed=='mempool_blocks':
        if not isinstance(p,list) or not p: raise ValueError('blocks missing')
        for r in p:
            if len(r['id'])!=64 or any(c not in '0123456789abcdef' for c in r['id']): raise ValueError('block identity')
            if int(r['height'])<0 or int(r['timestamp'])<=0: raise ValueError('block timestamp')
        # Oldest event in batch governs quarantine; all per-block timestamps retained.
        return min(int(r['timestamp']) for r in p)*1_000_000
    else: raise ValueError('unknown REST feed')
    return None


async def rest_feed(store, feed, url, interval):
    connection=uuid.uuid4().hex
    delay=60
    while True:
        try:
            store.connections[feed]={'state':'requesting','updated_us':a.now_us()}
            raw,receipt,mono,start=await asyncio.to_thread(bounded_http,url)
            source=None
            try: source=rest_validate(feed,raw); valid=True
            except (ValueError,KeyError,TypeError,OverflowError): valid=False
            await store.put(feed,connection,raw,receipt,mono,source=source,valid=valid,event='rest_snapshot',
                            flags='request_start_us='+str(start)+('' if valid else ';schema_reject'))
            store.connections[feed]={'state':'polling' if valid else 'schema_error','updated_us':receipt}
            delay=60
            await asyncio.sleep(interval if valid else 120)
        except a.ResourceLimit: raise
        except Exception as exc:
            store.connections[feed]={'state':'retrying','error_type':type(exc).__name__,'updated_us':a.now_us()}
            await asyncio.sleep(delay)
            delay=min(delay*2,3600)


EXPECTED = {'coinbase_BTC_USD_ticker':120,'coinbase_BTC_USD_match':120,
            'coinbase_BTC_USD_heartbeat':30,'coinbase_status':3600,'coinbase_ack':None,
            'kraken_BTC_USD_ticker':120,'kraken_BTC_USD_trade':120,
            'kraken_USDT_USD_ticker':600,'kraken_USDC_USD_ticker':600,
            'kraken_status':None,'kraken_heartbeat':30,'kraken_ack':None,
            **{name:interval+120 for name,_,interval in REST}}


def status(output=OUTPUT):
    """Operational columns only; no saved market-value payloads are opened."""
    output=Path(output).resolve()
    h=json.loads((output/'health.json').read_text())
    result={}
    for feed,allowance in EXPECTED.items():
        state=h['feeds'].get(feed,{})
        if not state.get('last_file'):
            result[feed]={'state':'missing'};continue
        path=Path(state['last_file']).resolve()
        if not path.is_relative_to(output/'raw'): raise ValueError('path outside output')
        p=pq.ParquetFile(path).read(columns=['feed','run_id','receipt_us','source_us','valid']).to_pydict()
        if set(p['feed'])!={feed} or set(p['run_id'])!={h['run_id']}: raise ValueError('persisted identity')
        band=path.relative_to(output/'raw').parts[0]
        if any(a.partition(t,s)[0]!=band for t,s in zip(p['receipt_us'],p['source_us'])): raise ValueError('partition mismatch')
        age=(a.now_us()-max(p['receipt_us']))/1e6
        result[feed]={'state':'invalid' if not all(p['valid']) else 'stale' if age<0 or allowance and age>allowance else 'persisted',
                      'age_s':round(age,3),'rows_this_run':state['written'],'invalid_this_run':state['invalid'],'partition':band}
    return {'run_id':h['run_id'],'pid':h['pid'],'status':h['status'],
            'heartbeat_age_s':(a.now_us()-h['updated_us'])/1e6,'feeds':result,'connections':h['connections'],
            'clock_anomalies':h['clock_anomalies'],'bytes_total':h['bytes_total'],'unavailable_sources':UNAVAILABLE,
            'diagnostic_counts':{k:{'written':v['written'],'invalid':v['invalid']}
                                 for k,v in h['feeds'].items() if k not in EXPECTED}}


async def run(output=OUTPUT, seconds=None):
    output=Path(output).resolve()
    if output!=OUTPUT.resolve(): raise ValueError('fixed isolated output required')
    if hashlib.sha256((a.ROOT/'.runtime/research-plan.json').read_bytes()).hexdigest()!=a.PLAN_SHA:
        raise ValueError('frozen plan hash changed')
    with a.output_lock(output):
        if (output/'PAUSED_RESOURCE.json').exists() or not a.original_health_ok():
            raise a.ResourceLimit('review resource pause or restore original collector')
        os.nice(10)
        run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]
        store=a.Store(output,run_id,max_total=10*1024**3)
        hashes={p:hashlib.sha256((a.ROOT/p).read_bytes()).hexdigest() for p in
                ('cross_market_collector.py','additional_collector.py','additional_validation.py')}
        a.atomic_json(output/'runs'/run_id/'config.json',{'run_id':run_id,'pid':os.getpid(),'started_us':a.now_us(),
            'source_hashes':hashes,'endpoints':ENDPOINTS,'rest':REST,'expected':EXPECTED,'unavailable':UNAVAILABLE,'holdout_end_us':a.HOLDOUT_END_US,
            'limits':['Ticker events are not every book update; Coinbase matches can drop messages.',
                      'No trade backfill or gap-free reconstruction claim; heartbeat IDs retained.',
                      'REST source/publication age may be unknown; calendar HTML/ICS is unparsed.',
                      'No predictive study authorised; all future data remains unreviewed.']})
        stop=asyncio.Event()
        for sig in (signal.SIGTERM,signal.SIGINT): asyncio.get_running_loop().add_signal_handler(sig,stop.set)
        writer=asyncio.create_task(store.writer())
        producers=[asyncio.create_task(websocket(store,v)) for v in ENDPOINTS]
        producers += [asyncio.create_task(rest_feed(store,*r)) for r in REST]
        started=time.monotonic(); old_cpu=time.process_time();old_wall=started;high=0
        result='running';failure=None
        def health():
            return {'run_id':run_id,'pid':os.getpid(),'status':result,'updated_us':a.now_us(),
                    'feeds':dict(store.health),'connections':store.connections,'bytes_total':store.total_bytes,
                    'clock_anomalies':store.clock_anomalies,'queued_bytes':store.queued_bytes}
        try:
            while not stop.is_set() and (seconds is None or time.monotonic()-started<seconds):
                for task in [writer,*producers]:
                    if task.done(): task.result();raise RuntimeError('capture task exited')
                wall,cpu=time.monotonic(),time.process_time()
                high=high+1 if (cpu-old_cpu)/max(wall-old_wall,0.001)>0.8 else 0
                old_wall,old_cpu=wall,cpu
                rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if os.uname().sysname=='Darwin' else 1024)
                if high>=6 or rss>512*1024**2 or shutil.disk_usage(output).free<store.min_free or store.total_bytes>=store.max_total:
                    raise a.ResourceLimit('resource limit')
                if not a.original_health_ok(): raise a.ResourceLimit('original persisted health became stale')
                a.atomic_json(output/'health.json',health())
                try: await asyncio.wait_for(stop.wait(),5)
                except asyncio.TimeoutError: pass
        except BaseException as exc:
            failure=exc;result='resource_paused' if isinstance(exc,a.ResourceLimit) else 'failed'
            if isinstance(exc,a.ResourceLimit): a.atomic_json(output/'PAUSED_RESOURCE.json',{'at_us':a.now_us(),'reason':str(exc)})
        finally:
            for t in producers:t.cancel()
            await asyncio.gather(*producers,return_exceptions=True)
            if not writer.done(): await store.queue.put(None)
            try: await asyncio.wait_for(writer,45)
            except BaseException as exc: failure=failure or exc;result='failed'
            if result=='running':result='stopped'
            a.atomic_json(output/'health.json',health())
        if failure:raise failure


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['run','status'])
    parser.add_argument('--seconds',type=float)
    args=parser.parse_args()
    try:
        if args.action=='status':print(json.dumps(status(),indent=2))
        else:asyncio.run(run(seconds=args.seconds))
    except a.ResourceLimit:
        print('Cross-market collection paused; existing collectors untouched.')
    except Exception as exc:
        print('Cross-market failure type:',type(exc).__name__)
        raise SystemExit(1)
