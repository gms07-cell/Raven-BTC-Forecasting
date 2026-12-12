"""D062 final input loader. Metadata preparation is separate from gated decoding.

Never modifies the development guard or opens market columns during inventory.
Production evaluation is admitted by final_holdout's exclusive one-time attempt.
"""
from __future__ import annotations
from collections import Counter
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import collector as c
import live_quality as q
import research as r

EVENT_FIELDS = ('feed','event','ts_local','first_local','connection_id','last_valid_local')


def contained(root, name):
    root=Path(root).resolve();path=(root/name).resolve()
    if Path(name).is_absolute() or not path.is_relative_to(root):
        raise PermissionError('Input path escapes root')
    return path


def identity(pf, field):
    index=pf.schema_arrow.get_field_index(field)
    if index<0:raise ValueError('Missing identity column')
    values=set()
    for i in range(pf.metadata.num_row_groups):
        s=pf.metadata.row_group(i).column(index).statistics
        if s is None or not s.has_min_max or s.null_count or s.min!=s.max:
            raise ValueError('Missing/mixed identity footer')
        values.add(s.min)
    return values


def paths_for_window(folder, start, end):
    stamp=datetime.fromtimestamp(start/r.SECOND,timezone.utc).replace(minute=0,second=0,microsecond=0)-timedelta(hours=1)
    stop=datetime.fromtimestamp(end/r.SECOND,timezone.utc)
    while stamp<=stop:
        yield from (folder/stamp.strftime('%Y-%m-%d/%H')).glob('*.parquet')
        stamp+=timedelta(hours=1)


def inventory(root, plan, hashes=True):
    """Footer identity/time/schema and opaque integrity hashes; NO payload reads."""
    root=Path(root).resolve();start,end=plan.development_end_us,plan.end_us
    run=root/'data/runs'/plan.run_id
    cfg=json.loads((run/'config.json').read_text())
    actual={(f['venue'],f['stream']) for f in cfg['feeds']}
    expected={(f.venue,f.stream) for f in c.BYBIT_FEEDS}
    if actual!=expected or len(cfg['feeds'])!=4:raise ValueError('Incorrect configured feeds')
    parts={};skipped=[]
    for feed in c.BYBIT_FEEDS:
        items=[]
        folder=root/'data/raw'/feed.venue/c.SYMBOL/feed.stream
        for path in sorted(set(paths_for_window(folder,start,end))):
            pf=pq.ParquetFile(path);low,high=q.file_bounds(pf)
            if high<start or low>=end:continue
            ids=identity(pf,'run_id')
            if ids!={plan.run_id}:raise ValueError('Unexpected/mixed run in final window')
            if not pf.schema_arrow.equals(c.SCHEMAS[feed.stream]):raise ValueError('Changed schema')
            for field,value in [('venue',feed.venue),('symbol',c.SYMBOL),('stream',feed.stream)]:
                if identity(pf,field)!={value}:raise ValueError('Changed instrument')
            stat=path.stat()
            entry=dict(path=str(path.relative_to(root)),min_us=low,max_us=high,rows=pf.metadata.num_rows,
                       bytes=stat.st_size,mtime_ns=stat.st_mtime_ns,feed=feed.name)
            if hashes:entry['sha256']=q.digest(path)
            if low<start or high>=end:skipped.append(entry)
            else:items.append(entry)
        items.sort(key=lambda x:(x['mtime_ns'],x['path']))
        if not items:raise ValueError('No wholly contained final files for '+feed.name)
        if len({x['mtime_ns'] for x in items})!=len(items):raise ValueError('Ambiguous publication order')
        parts[feed.name]=items
    events=[]
    for line in (run/'events.jsonl').read_text().splitlines():
        if not line.strip():continue
        event=json.loads(line)
        if event.get('feed') in parts and event.get('event') in ('first_valid','retry') and event['ts_local']<end:
            events.append({k:event[k] for k in EVENT_FIELDS if k in event})
    return dict(run_id=plan.run_id,start_us=start,end_us=end,parts=parts,
                skipped_boundary_files=sorted(skipped,key=lambda x:x['path']),events=events,
                config_sha256=q.digest(run/'config.json'),market_value_reads=0)


class DecodePermit:
    """Internal capability tied to the exclusive production attempt (or a fixture)."""
    def __init__(self, run_id, start, end, attempt, release_sha, *, synthetic=False):
        self.run_id,self.start,self.end=run_id,start,end
        self.attempt,self.release_sha,self.synthetic=Path(attempt),release_sha,synthetic

    def check(self):
        state=json.loads(self.attempt.read_text())
        if state.get('status')!='RUNNING' or state.get('release_sha256')!=self.release_sha:
            raise PermissionError('No active once-only attempt')
        if state.get('run_id')!=self.run_id or state.get('synthetic')!=self.synthetic:
            raise PermissionError('Wrong attempt identity')


def decode(root, entry, permit):
    if not isinstance(permit,DecodePermit):raise PermissionError('Decode requires an active attempt')
    permit.check();path=contained(root,entry['path']);pf=pq.ParquetFile(path)
    low,high=q.file_bounds(pf)
    if low<permit.start or high>=permit.end:raise PermissionError('Whole file crosses final boundary')
    if (low,high,pf.metadata.num_rows)!=(entry['min_us'],entry['max_us'],entry['rows']):raise ValueError('Changed file bounds')
    stat=path.stat()
    if (stat.st_size,stat.st_mtime_ns)!=(entry['bytes'],entry['mtime_ns']):raise ValueError('Changed file stat')
    if q.digest(path)!=entry['sha256']:raise ValueError('Changed payload hash')
    feed=next((f for f in c.BYBIT_FEEDS if f.name==entry['feed']),None)
    if feed is None or not pf.schema_arrow.equals(c.SCHEMAS[feed.stream]):raise ValueError('Unexpected schema/feed')
    for field,value in [('run_id',permit.run_id),('venue',feed.venue),('symbol',c.SYMBOL),('stream',feed.stream)]:
        if identity(pf,field)!={value}:raise ValueError('Wrong file identity')
    table=pf.read();table.validate(full=True)
    return table


def audit_values(root, inventory_, permit):
    """Inside the single final attempt only: fixed integrity/clock policy."""
    intervals=[];stats={}
    for item in inventory_['skipped_boundary_files']:
        intervals.append([max(permit.start,item['min_us']//r.SECOND*r.SECOND),min(permit.end,item['max_us']+r.SECOND)])
    for feed in c.BYBIT_FEEDS:
        counts=Counter();previous=None;previous_agg=None;previous_trade_time=permit.start
        for item in inventory_['parts'][feed.name]:
            table=decode(root,item,permit);ts=table['ts_local'].to_numpy()
            if not len(ts):raise ValueError('Empty file')
            if previous is not None and ts[0]<previous:raise ValueError('Cross-file clock reversal')
            for event in q.clock_events(ts):
                if not event['recovered']:raise ValueError('Unrecovered clock reversal')
                intervals.append([event['exclude_start_us'],event['exclude_end_us']]);counts['clock_backsteps']+=1
            previous=int(ts[-1]);counts['rows']+=len(ts)
            optional={'source_seq'}
            if feed.venue=='binance_spot' and feed.stream=='bookTicker':optional|={'ts_exchange','ts_transaction'}
            if any(table[k].null_count for k in table.column_names if k not in optional):raise ValueError('Unexpected null')
            fields=('bid_px','ask_px','bid_qty','ask_qty') if feed.stream=='bookTicker' else ('price','qty')
            if any(np.any(~np.isfinite(table[k].to_numpy())|(table[k].to_numpy()<=0)) for k in fields):raise ValueError('Invalid numeric market value')
            if feed.stream=='bookTicker' and np.any(table['bid_px'].to_numpy()>=table['ask_px'].to_numpy()):raise ValueError('Locked/crossed quote')
            if not(feed.venue=='binance_spot' and feed.stream=='bookTicker'):
                age=ts-table['ts_exchange'].to_numpy()
                bad=np.abs(age)>c.MAX_CLOCK_DIFFERENCE_US
                counts['absolute_source_difference_over_5s']+=int(bad.sum())
                intervals.extend([[int(t)//r.SECOND*r.SECOND,(int(t)//r.SECOND+3)*r.SECOND] for t in ts[bad]])
            if feed.stream=='aggTrade':
                for t,ident,flag in zip(ts,table['agg_id'].to_numpy(),table['missing_agg_ids'].to_numpy()):
                    if flag or (previous_agg is not None and ident>previous_agg+1):
                        intervals.append([min(previous_trade_time,int(t)),int(t)+r.SECOND]);counts['agg_gap_events']+=1
                    previous_trade_time=int(t);previous_agg=max(previous_agg or int(ident),int(ident))
        stats[feed.name]=dict(counts)
    return dict(streams=stats,excluded_intervals=sorted(set(tuple(x) for x in intervals)),
                skipped_boundary_files=inventory_['skipped_boundary_files'])


class TradeDeduplicator:
    """First receipt/signature on disk; bounded RAM across the full final window."""
    def __init__(self,path):
        if Path(path).exists():raise FileExistsError('Preserve the deduplication artifact')
        self.db=sqlite3.connect(path)
        self.db.execute('PRAGMA cache_size=-8192')
        self.db.execute('CREATE TABLE seen (feed TEXT, id TEXT, receipt INTEGER, signature TEXT, PRIMARY KEY(feed,id)) WITHOUT ROWID')

    def keep(self,feed,rows):
        kept=[]
        for row in sorted(rows,key=lambda x:x['ts_local']):
            ident=str(row.get('agg_id',row.get('trade_id')))
            sig=json.dumps([row['qty'],row['is_buyer_maker'],row['price'],row.get('is_block_trade',False)])
            prior=self.db.execute('SELECT receipt,signature FROM seen WHERE feed=? AND id=?',(feed,ident)).fetchone()
            if prior is None:
                prior=(row['ts_local'],sig)
                self.db.execute('INSERT INTO seen VALUES(?,?,?,?)',(feed,ident,*prior))
            if prior[1]!=sig:raise ValueError('Conflicting duplicate trade')
            if row['ts_local']<prior[0]:raise ValueError('Earlier duplicate encountered out of order')
            if row['ts_local']==prior[0]:kept.append(row)
        self.db.commit();return kept

    def close(self):self.db.close()


def build_final_grid(root, inv, permit, audit, work, chunk_seconds=300):
    if type(chunk_seconds) is not int or chunk_seconds<1:raise ValueError('Invalid chunk size')
    start,end=permit.start,permit.end;chunks=[]
    dedup=TradeDeduplicator(Path(work)/'trade_dedup.sqlite')
    try:
        for chunk_start in range(start,end,chunk_seconds*r.SECOND):
            chunk_end=min(end,chunk_start+chunk_seconds*r.SECOND)
            low=max(start,chunk_start-35*r.SECOND);high=min(end,chunk_end+30*r.SECOND)
            streams={}
            for feed in c.BYBIT_FEEDS:
                tables=[]
                for item in inv['parts'][feed.name]:
                    if item['min_us']>=high or item['max_us']<low:continue
                    t=decode(root,item,permit)
                    t=t.filter(pc.and_(pc.greater_equal(t['ts_local'],low),pc.less(t['ts_local'],high)))
                    tables.extend(t.to_pylist())
                streams[feed.name]=tables if feed.stream=='bookTicker' else dedup.keep(feed.name,tables)
            grid=np.arange(low,high,r.SECOND,dtype=np.int64)
            healthy=r.connection_quality(inv['events'],grid,c.BYBIT_FEEDS)&q.interval_mask(grid,audit['excluded_intervals'])
            table=r.build_grid(streams,low,high,healthy)
            chunks.append(table.filter(pc.and_(pc.greater_equal(table['ts_local'],chunk_start),pc.less(table['ts_local'],chunk_end))))
    finally:dedup.close()
    result=pa.concat_tables(chunks)
    ts=result['ts_local'].to_numpy();good=result['eligible'].to_numpy()
    if not np.array_equal(ts,np.arange(start,end,r.SECOND)):raise ValueError('Incomplete elapsed-time grid')
    if np.any(ts[good]+30*r.SECOND>=end):raise PermissionError('Target crosses final window end')
    return result
