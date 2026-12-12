"""Bounded, value-free collector timing telemetry.

No price, size, order book or raw packet is retained. Historical timestamps are
observations, never clock corrections or a reason to relabel stale data fresh.
"""
from collections import defaultdict
import asyncio
import json
from pathlib import Path
import time


def timestamp(value):
    if isinstance(value,bool):return None
    try:value=int(value)
    except (TypeError,ValueError,OverflowError):return None
    return value*1000 if 10**11<value<10**14 else None


def clocks(venue,packet):
    """Extract provider/engine/oldest trade clocks, without retaining payload."""
    data=packet.get('data',packet) if isinstance(packet,dict) else {}
    provider=timestamp(data.get('E')) if venue=='binance' and isinstance(data,dict) else timestamp(packet.get('ts'))
    engine=timestamp(packet.get('cts')) if venue=='bybit' else None
    items=data if isinstance(data,list) else [data]
    trades=[timestamp(x.get('T')) for x in items if isinstance(x,dict)]
    trades=[x for x in trades if x is not None]
    return provider,engine,min(trades) if trades else None


class Timing:
    def __init__(self,folder,limit_bytes=256*1024**2):
        self.folder=Path(folder);self.folder.mkdir(parents=True,exist_ok=True)
        self.path=self.folder/'timing.jsonl';self.limit_bytes=limit_bytes
        self.written=self.path.stat().st_size if self.path.exists() else 0
        self.total={};self.window={};self.samples=[];self.sample_counts={}
        self.loop_total_max=0.;self.loop_window_max=0.;self.loop_samples=0
        self.file_capped=False;self.write_error=None

    def observe_loop(self,seconds):
        value=max(0.,seconds*1e6);self.loop_total_max=max(self.loop_total_max,value)
        self.loop_window_max=max(self.loop_window_max,value);self.loop_samples+=1

    def observe(self,feed,venue,packet,receipt_us,mono_ns,finished_ns,source_us,connection,sequence):
        if len(self.total)>=128 and feed not in self.total:raise ValueError('Unbounded telemetry feed inventory')
        provider,engine,trade=clocks(venue,packet)
        limit=500_000 if 'depth' in feed or feed.startswith('bybit_orderbook.50.') else 2_000_000
        age=None if source_us is None else receipt_us-source_us
        processing=max(0.,(finished_ns-mono_ns)/1000)
        for collection in (self.total,self.window):
            row=collection.setdefault(feed,{'events':0,'source_known':0,'late':0,'ahead_over_1s':0,
                'max_source_age_us':None,'max_processing_us':0.,'max_engine_to_provider_us':None,
                'max_trade_to_provider_us':None,'max_provider_to_receipt_us':None})
            row['events']+=1;row['max_processing_us']=max(row['max_processing_us'],processing)
            if age is not None:
                row['source_known']+=1;row['late']+=int(age>limit);row['ahead_over_1s']+=int(age< -1_000_000)
                row['max_source_age_us']=max(age,row['max_source_age_us'] if row['max_source_age_us'] is not None else age)
            for key,value in [('max_engine_to_provider_us',None if engine is None or provider is None else provider-engine),
                              ('max_trade_to_provider_us',None if trade is None or provider is None else provider-trade),
                              ('max_provider_to_receipt_us',None if provider is None else receipt_us-provider)]:
                if value is not None:row[key]=max(value,row[key] if row[key] is not None else value)
        if (age is not None and age>limit or processing>100_000) and self.sample_counts.get(feed,0)<4:
            self.sample_counts[feed]=self.sample_counts.get(feed,0)+1
            self.samples.append({'feed':feed,'connection':connection,'sequence':str(sequence),
                'receipt_us':receipt_us,'source_us':source_us,'provider_us':provider,'engine_us':engine,
                'oldest_trade_us':trade,'processing_us':processing,'loop_window_max_us':self.loop_window_max})

    def summary(self):
        return {'feeds':self.total,'event_loop_max_us':self.loop_total_max,'loop_samples':self.loop_samples,
            'telemetry_bytes':self.written,'telemetry_cap_bytes':self.limit_bytes,
            'detail_log_capped':self.file_capped,'detail_write_error':self.write_error}

    async def flush(self):
        record={'at_us':time.time_ns()//1000,'feeds':self.window,'loop_max_us':self.loop_window_max,'late_samples':self.samples}
        self.window={};self.samples=[];self.sample_counts={};self.loop_window_max=0.
        raw=(json.dumps(record,separators=(',',':'),allow_nan=False)+'\n').encode()
        if self.written+len(raw)>self.limit_bytes:self.file_capped=True;return
        def write():
            with self.path.open('ab') as handle:handle.write(raw)
        try:await asyncio.to_thread(write);self.written+=len(raw)
        except OSError as exc:self.write_error=type(exc).__name__

    async def monitor(self):
        interval=.05;target=time.monotonic()+interval
        while True:
            await asyncio.sleep(max(0,target-time.monotonic()));now=time.monotonic()
            self.observe_loop(now-target);target=now+interval
