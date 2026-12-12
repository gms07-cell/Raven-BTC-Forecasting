"""E013 isolated free pre-December2026 archives; never change old loaders."""
from __future__ import annotations
from datetime import datetime,timezone
from pathlib import Path
import argparse
import json
import shutil
import subprocess
import numpy as np
import pyarrow as pa
import pyarrow.csv as csv
import historical_data as hd
import extension_data as ed

DATES=tuple(f'2026-{m:02d}-01' for m in range(1,12))
KINDS=tuple((v,k) for v in ('binance','bybit') for k in ('quotes','trades'))
MAX_ARCHIVE=512*1024**2
MAX_TOTAL=16*1024**3

def bounds(day):
    if day not in DATES:raise PermissionError('Only registered pre-December dates')
    lo=int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp())*hd.SECOND
    hi=lo+hd.DAY
    if hi>=1796085600000000:raise PermissionError('Archive touches original study')
    return lo,hi

def download(day,venue,kind,folder):
    bounds(day)
    if (venue,kind) not in KINDS:raise ValueError('Wrong archive kind')
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'{day}-{venue}-{kind}.csv.gz';meta=path.with_suffix('.gz.json')
    url=f'https://datasets.tardis.dev/v1/{venue}/{kind}/{day.replace("-","/")}/BTCUSDT.csv.gz'
    if path.exists() or meta.exists():
        if not(path.exists() and meta.exists()):raise ValueError('Partial publication; preserve and review')
        m=json.loads(meta.read_text())
        if m['url']!=url or hd.digest(path)!=m['sha256']:raise ValueError('Changed cached archive')
        return m
    used=sum(p.stat().st_size for p in folder.iterdir() if p.is_file())
    if shutil.disk_usage(folder).free<40*1024**3+MAX_ARCHIVE or used+MAX_ARCHIVE>MAX_TOTAL:
        raise OSError('Keep collector storage reserve and bounded archive budget')
    partial=path.with_suffix('.gz.partial')
    result=subprocess.run(['curl','-f','-L','--connect-timeout','8','--max-time','240','--retry','2','--retry-max-time','600',
        '--max-filesize',str(MAX_ARCHIVE),'--limit-rate','2M','-sS',url,'-o',str(partial)],capture_output=True,text=True,timeout=620)
    if result.returncode or not partial.exists() or not partial.stat().st_size:
        raise OSError('Archive request failed: '+result.stderr[-300:])
    partial.replace(path)
    m=dict(day=day,venue=venue,kind=kind,url=url,sha256=hd.digest(path),bytes=path.stat().st_size,acquired_utc=datetime.now(timezone.utc).isoformat())
    hd.atomic_json(meta,m);return m

def checked(path,day,venue,kind):
    lo,hi=bounds(day)
    columns=['exchange','symbol','timestamp','local_timestamp']
    types={'timestamp':pa.int64(),'local_timestamp':pa.int64()}
    def read(cols):return csv.read_csv(path,read_options=csv.ReadOptions(use_threads=False),convert_options=csv.ConvertOptions(column_types=types,include_columns=cols))
    # Decode timestamp/identity columns FIRST, never market values from a wrong day.
    metadata=read(columns)
    if not len(metadata) or metadata['exchange'].unique().to_pylist()!=[venue] or metadata['symbol'].unique().to_pylist()!=['BTCUSDT']:
        raise ValueError('Wrong archive identity')
    ts=metadata['local_timestamp'].to_numpy();source=metadata['timestamp'].to_numpy()
    if not np.isfinite(ts).all() or not np.isfinite(source).all() or np.any(np.diff(ts)<0) or np.any((ts<lo)|(ts>=hi)) or np.any(source>=hi) or np.any(source<lo-hd.DAY):
        raise PermissionError('Wrong-day/unordered archive timestamps; refuse market decode')
    columns=list(ed.TRADE_COLUMNS) if kind=='trades' else columns+list(hd.QUOTE_COLS)
    types.update({'id':pa.string(),'side':pa.string(),**{k:pa.float64() for k in (*hd.QUOTE_COLS,'amount','price')}})
    table=read(columns)
    if not table.select(['exchange','symbol','timestamp','local_timestamp']).equals(metadata):raise ValueError('Archive changed between passes')
    return table

def acquire(root):
    root=Path(root).resolve();hd.verify_plan();folder=root/'data/historical_transfer';raw=folder/'raw';prepared=folder/'prepared';prepared.mkdir(parents=True,exist_ok=True)
    availability=json.loads((root/'.runtime/E013-work/archive-availability.json').read_text())
    complete=[d for d in DATES if sum(a['day']==d and a['status'] in ('200','302') for a in availability)==4]
    result=[]
    for day in complete:
        dest=prepared/(day+'.npz');metadata=prepared/(day+'.json')
        if dest.exists() or metadata.exists():raise FileExistsError('Preserve prior preparation; inspect before retry')
        records=[download(day,v,k,raw) for v,k in KINDS]
        lo,hi=bounds(day);grid=np.arange(lo,hi,hd.SECOND);arrays={'grid':grid};audit=dict(day=day,sources=records,quote={},trade={})
        for venue in ('binance','bybit'):
            quote=checked(raw/f'{day}-{venue}-quotes.csv.gz',day,venue,'quotes')
            arrays[venue],audit['quote'][venue]=hd.quote_array(quote,grid)
            arrays[venue+'_age']=ed.quote_ages(quote,grid,arrays[venue]);del quote
            trades=checked(raw/f'{day}-{venue}-trades.csv.gz',day,venue,'trades')
            values,audit['trade'][venue]=ed.trade_windows(trades,grid,np.isfinite(arrays[venue]).all(axis=1),venue)
            arrays.update({venue+'_'+k:v for k,v in values.items()});del trades
        temp=prepared/(day+'.partial.npz');np.savez_compressed(temp,**arrays);temp.replace(dest)
        audit.update(prepared_sha256=hd.digest(dest),source_sha256=hd.digest(Path(__file__)))
        hd.atomic_json(metadata,audit);result.append(audit)
        hd.atomic_json(folder/'preparation.json',result)
        print('Prepared new historical day',day,'archive bytes',sum(m['bytes'] for m in records),flush=True)
    if len(result)<6:raise ValueError('Fewer than six complete new days; registered expanded arms unavailable')
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',default='.')
    acquire(parser.parse_args().root)
