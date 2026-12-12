"""E009 guarded historical input acquisition and timestamp alignment.

Only whitelisted 2018–2025 archives and Coinbase BTC-USD candles are readable.
Live capture, the original study and all 2026 market values are outside scope.
"""
from datetime import date, datetime, timedelta, timezone
import concurrent.futures
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time
from urllib.parse import urlencode

import pyarrow as pa
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parent
DAILY=ROOT/'data/daily_markets/2018-2025-acquisition-20261203'
WORK=ROOT/'.runtime/E009-work'
CANDLES=ROOT/'data/daily_markets/E009-hourly-BTCUSD'
FIRST=date(2018,1,1);LAST=date(2025,12,31)
LO=int(datetime(2018,1,1,tzinfo=timezone.utc).timestamp())
HI=int(datetime(2026,1,1,tzinfo=timezone.utc).timestamp())
ASSETS=['CBETHUSD','NASDAQCOM','SP500','GLD','DTWEXBGS','DGS2','DGS10','DCOILWTICO','VIXCLS']
COMPATIBLE=['CBETHUSD','NASDAQCOM','SP500','GLD']


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_candles(raw,start,end):
    packet=json.loads(raw)
    if not isinstance(packet,list) or not packet:raise ValueError('missing candle array')
    rows={}
    for row in packet:
        if not isinstance(row,list) or len(row)!=6:raise ValueError('bad candle shape')
        ts=int(row[0])
        if not LO<=ts<HI:raise ValueError('historical timestamp outside allowed years')
        if not start<=ts<end:continue  # Provider can include preceding buckets.
        if ts%3600:raise ValueError('non-hour bucket')
        low,high,op,cl,vol=map(float,row[1:])
        if not all(math.isfinite(v) for v in (low,high,op,cl,vol)) or not 0<low<=min(op,cl)<=max(op,cl)<=high or vol<0:
            raise ValueError('invalid OHLCV')
        if ts in rows:raise ValueError('duplicate bucket')
        rows[ts]={'time':ts,'close':cl}
    if not rows:raise ValueError('empty requested interval')
    return sorted(rows.values(),key=lambda r:r['time'])


def acquire_candles():
    CANDLES.mkdir(parents=True,exist_ok=True)
    def chunk(start):
        end=min(start+288*3600,HI)
        rawpath=CANDLES/f'{start}.json';info=CANDLES/f'{start}.manifest.json'
        url='https://api.exchange.coinbase.com/products/BTC-USD/candles?'+urlencode({
            'granularity':3600,'start':datetime.fromtimestamp(start,timezone.utc).isoformat(),
            'end':datetime.fromtimestamp(end-1,timezone.utc).isoformat()})
        if info.exists():
            meta=json.loads(info.read_text())
            if sha(rawpath)!=meta['raw_sha256']:raise ValueError('cached hash mismatch')
            return meta,parse_candles(rawpath.read_bytes(),start,end)
        errors=[]
        for attempt in range(3):
            try:
                result=subprocess.run(['/usr/bin/curl','-fLsS','--connect-timeout','8','--max-time','20',
                    '--max-filesize','1048576',url],capture_output=True,timeout=25)
                if result.returncode:raise OSError('HTTP failure '+str(result.returncode))
                rows=parse_candles(result.stdout,start,end)
                rawpath.write_bytes(result.stdout)
                meta={'start':start,'end_exclusive':end,'url':url,'rows':len(rows),
                      'raw_sha256':sha(rawpath),'failed_attempts':errors}
                info.write_text(json.dumps(meta,indent=2));time.sleep(.7)
                return meta,rows
            except Exception as exc:
                errors.append(type(exc).__name__)
                (CANDLES/f'{start}.errors.json').write_text(json.dumps(errors))
                if attempt==2:raise
                time.sleep(2**attempt)
    allrows=[];manifest=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for i,(meta,rows) in enumerate(pool.map(chunk,range(LO,HI,288*3600))):
            manifest.append(meta);allrows.extend(rows)
            if i%25==0:print('Historical candle chunks complete:',i+1,flush=True)
    if len({r['time'] for r in allrows})!=len(allrows):raise ValueError('overlapping chunks')
    table=pa.Table.from_pylist(allrows,schema=pa.schema([('time',pa.int64()),('close',pa.float64())]))
    path=CANDLES/'hourly.parquet'
    pq.write_table(table,path,compression='zstd',write_statistics=['time'])
    output={'instrument':'Coinbase BTC-USD','first':LO,'end_exclusive':HI,'rows':len(allrows),
            'expected_hours':(HI-LO)//3600,'parquet_sha256':sha(path),'requests':manifest}
    (CANDLES/'manifest.json').write_text(json.dumps(output,indent=2))
    return output


def bounded_read(path,time_column,start,end):
    """Check all file bounds before requesting any market-value column."""
    pf=pq.ParquetFile(path)
    idx=pf.schema_arrow.get_field_index(time_column)
    if idx<0:raise ValueError('time field absent')
    for k in range(pf.metadata.num_row_groups):
        st=pf.metadata.row_group(k).column(idx).statistics
        if not st or not st.has_min_max or st.min<start or st.max>end:
            raise ValueError('unsafe or missing full-file time bounds')
    return pf.read().to_pylist()


def load_inputs():
    manifest=json.loads((DAILY/'manifest.json').read_text());data={};provenance={}
    for name in ['CBBTCUSD',*ASSETS]:
        info=manifest['series'][name];path=DAILY/info['parquet_file']
        if path.parent.resolve()!=DAILY.resolve() or sha(path)!=info['parquet_sha256']:
            raise ValueError('daily path/hash mismatch')
        rows=bounded_read(path,'date',FIRST,LAST)
        if {r['series'] for r in rows}!={name}:raise ValueError('wrong daily identity')
        data[name]={r['date']:r['value'] for r in rows if r['value'] is not None}
        provenance[name]=sha(path)
    cm=json.loads((CANDLES/'manifest.json').read_text());path=CANDLES/'hourly.parquet'
    if cm['instrument']!='Coinbase BTC-USD' or sha(path)!=cm['parquet_sha256']:raise ValueError('candle identity/hash')
    candles={r['time']:r['close'] for r in bounded_read(path,'time',LO,HI-1)}
    provenance['BTC_hourly']=sha(path)
    return data,candles,provenance


def session_closes():
    import exchange_calendars as xc
    cal=xc.get_calendar('XNYS',start=str(FIRST),end=str(LAST))
    return {d.date():int(row['close'].timestamp()) for d,row in cal.schedule.iterrows()}


def transform(name,current,previous):
    if name in ('DGS2','DGS10','DCOILWTICO','VIXCLS'):return current-previous
    if current<=0 or previous<=0:raise ValueError('log input not positive')
    return math.log(current/previous)


def align(data,candles,schedule):
    frames={};audit={}
    for name in ASSETS:
        if name in ('NASDAQCOM','SP500','GLD'):
            dates=sorted(schedule)
            btc={d:candles[t-3600] for d,t in schedule.items() if t-3600 in candles}
            alignment='session_boundary_last_hour_trade_close'
        elif name=='CBETHUSD':
            dates=[FIRST+timedelta(days=i) for i in range((LAST-FIRST).days+1)]
            btc=data['CBBTCUSD'];alignment='shared_FRED_Coinbase_Pacific_daily_convention'
        else:
            dates=sorted(set(data[name])&set(data['CBBTCUSD']))
            btc=data['CBBTCUSD'];alignment='date_only_not_clock_synchronised'
        rows=[];missing=0
        for prev,d in zip(dates,dates[1:]):
            if (d-prev).days>4 or any(t not in data[name] or t not in btc for t in (prev,d)):
                missing+=1;continue
            rows.append({'start':prev.isoformat(),'date':d.isoformat(),
                         'x':transform(name,data[name][d],data[name][prev]),
                         'btc':math.log(btc[d]/btc[prev]),'x_level':data[name][d],'btc_level':btc[d]})
        frames[name]=rows
        audit[name]={'alignment':alignment,'rows':len(rows),'excluded_pairs':missing,'potential_pairs':len(dates)-1}
    return frames,audit


if __name__=='__main__':
    result=acquire_candles()
    print(json.dumps({k:v for k,v in result.items() if k!='requests'},indent=2))
