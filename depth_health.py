"""Operational depth/ETH audit; never decode saved market-value columns.

This is separate from frozen E011 readiness. It measures a current-run prefix,
including before the future study starts, without moving any research dates.
No fitting, feature construction, payload reading or holdout evaluator exists.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import time
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import depth_protocol as p
import depth_data as d
import depth_features as f
import research as r

ADDITIONAL=tuple(x for x in p.FEEDS if x not in p.ORIGINAL_FEEDS)


def iso(t):return datetime.fromtimestamp(int(t)/p.SECOND,timezone.utc).isoformat()


def check_scope(start,end):
    if start<p.PROTECTED_END or end>p.END or start>=end:
        raise PermissionError('Operational prefix must be wholly after D014 and before the new reserve')
    if start%p.SECOND or end%p.SECOND:raise ValueError('Use whole-second boundaries')
    if end>time.time_ns()//1000:raise ValueError('Cannot audit future capture')


def inventory(root,feed,start,end):
    """Only exact source directories and timestamp/identity footer metadata."""
    check_scope(start,end);root=Path(root).resolve();folder=(root/p.FEEDS[feed][0]).resolve()
    if not folder.is_relative_to(root):raise PermissionError('Source folder escaped root')
    clock,_,_=d.clocks(feed);parts=[]
    for hour in range(start//(3600*p.SECOND), (end-1)//(3600*p.SECOND)+1):
        stamp=datetime.fromtimestamp(hour*3600,timezone.utc).strftime('%Y-%m-%d/%H')
        for path in (folder/stamp).glob('*.parquet'):
            path=path.resolve()
            if not path.is_relative_to(folder):raise PermissionError('File escaped feed folder')
            pf=pq.ParquetFile(path);lo,hi=d.bounds(pf,clock)
            if hi<start-40*p.SECOND or lo>=end:continue
            if lo<p.PROTECTED_END or hi>=p.END:
                raise PermissionError('Whole-file receipt metadata touches a protected window')
            stat=path.stat()
            parts.append({'path':str(path.relative_to(root)),'min_us':int(lo),'max_us':int(hi),
                'rows':pf.metadata.num_rows,'bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns})
    return sorted(parts,key=lambda x:(x['mtime_ns'],x['path']))


def read_metadata(root,item,feed,columns=None):
    allowed=d.metadata_columns(feed);columns=allowed if columns is None else columns
    if not set(columns)<=set(allowed):raise PermissionError('Market-value columns are forbidden')
    # Identity columns are compulsory even when a caller asks for a projection.
    columns=list(dict.fromkeys([*columns,'run_id',*(['venue','symbol','stream'] if feed in p.ORIGINAL_FEEDS else ['feed'])]))
    root=Path(root).resolve();path=(root/item['path']).resolve();folder=(root/p.FEEDS[feed][0]).resolve()
    if not folder.is_relative_to(root) or not path.is_relative_to(folder):raise PermissionError('Unregistered source path')
    stat=path.stat()
    if (stat.st_size,stat.st_mtime_ns)!=(item['bytes'],item['mtime_ns']):raise ValueError('Persisted file changed after inventory')
    pf=pq.ParquetFile(path);lo,hi=d.bounds(pf,d.clocks(feed)[0])
    if lo<p.PROTECTED_END or hi>=p.END:raise PermissionError('Protected receipt bounds')
    if (lo,hi)!=(item['min_us'],item['max_us']):raise ValueError('Changed timestamp bounds')
    table=pf.read(columns=columns,use_threads=False);table.validate(full=True);d.identity(table,feed)
    after=path.stat()
    if (after.st_size,after.st_mtime_ns)!=(stat.st_size,stat.st_mtime_ns):raise ValueError('File changed during read')
    return table


def mask_summary(grid,good):
    grid=np.asarray(grid,np.int64);good=np.asarray(good,bool)
    if len(grid)!=len(good) or len(grid) and np.any(np.diff(grid)!=p.SECOND):raise ValueError('Do not compress time')
    edges=np.flatnonzero(np.diff(np.r_[False,~good,False]));spans=[]
    for a,b in zip(edges[::2],edges[1::2]):
        spans.append({'start_us':int(grid[a]),'end_us':int(grid[b-1]+p.SECOND),'seconds':int(b-a)})
    spans.sort(key=lambda x:(-x['seconds'],x['start_us']))
    return {'total_seconds':len(grid),'metadata_qualified_seconds':int(good.sum()),
        'coverage_percent':float(good.mean()*100) if len(good) else 0.,
        'largest_unavailable_seconds':max((x['seconds'] for x in spans),default=0),
        'unavailable_intervals':len(spans),'largest_unavailable_intervals':spans[:20]}


def new_counts():
    return dict(rows=0,bad_metadata_rows=0,invalid_rows=0,source_known_rows=0,source_late_rows=0,
        source_over_2s_rows=0,source_ahead_over_1s_rows=0,source_old_protected_rows=0,
        missing_required_source_rows=0,transaction_late_rows=0,receipt_backsteps=0,
        wall_monotonic_jumps_over_100ms=0,connection_changes=0,sequence_backsteps=0,
        aggregate_id_gap_events=0,missing_aggregate_ids=0,largest_receipt_interval_s=0.,
        first_us=None,last_us=None,max_source_lag_s=None,flags=Counter(),connections=set(),
        late_seconds=set(),metadata_bad_seconds=set(),gaps_over_5s=[])


def accumulate(out,table,feed,begin,stop):
    clock,source,conn=d.clocks(feed);t=table[clock].to_numpy();s=table[source].to_numpy()
    owned=(t>=begin)&(t<stop);tt=t[owned];ss=s[owned]
    if not len(tt):return
    out['rows']+=len(tt);known=np.isfinite(ss);lag=(tt-ss)/p.SECOND
    limit=.5 if feed.endswith('depth') else 2.
    late=known&(lag>limit);bad=~d.row_quality(table,feed)[owned]
    out['bad_metadata_rows']+=int(bad.sum());out['source_known_rows']+=int(known.sum())
    out['source_late_rows']+=int(late.sum());out['source_over_2s_rows']+=int((known&(lag>2)).sum())
    out['source_ahead_over_1s_rows']+=int((known&(lag< -1)).sum())
    out['source_old_protected_rows']+=int((known&(ss<p.PROTECTED_END)).sum())
    if feed not in ('spot_quote','spot_depth','eth_spot_quote'):out['missing_required_source_rows']+=int((~known).sum())
    if known.any():out['max_source_lag_s']=max(out['max_source_lag_s'] if out['max_source_lag_s'] is not None else -float('inf'),float(lag[known].max()))
    out['first_us']=int(tt.min()) if out['first_us'] is None else min(out['first_us'],int(tt.min()))
    out['last_us']=int(tt.max()) if out['last_us'] is None else max(out['last_us'],int(tt.max()))
    out['late_seconds'].update((tt[late]//p.SECOND*p.SECOND).tolist());out['metadata_bad_seconds'].update((tt[bad]//p.SECOND*p.SECOND).tolist())
    connections=table[conn].to_numpy()[owned];out['connections'].update(str(x) for x in connections)
    previous=out.get('_previous');pair_t=np.r_[previous['time'],tt] if previous else tt
    pair_conn=np.concatenate(([previous['connection']],connections.astype(str))) if previous else connections.astype(str)
    delta=np.diff(pair_t)
    out['receipt_backsteps']+=int((delta<0).sum())
    out['connection_changes']+=int((pair_conn[1:]!=pair_conn[:-1]).sum())
    if len(delta):out['largest_receipt_interval_s']=max(out['largest_receipt_interval_s'],float(delta.max()/p.SECOND))
    for i in np.flatnonzero(delta>5*p.SECOND):
        out['gaps_over_5s'].append({'start_us':int(pair_t[i]),'end_us':int(pair_t[i+1]),'seconds':float(delta[i]/p.SECOND)})
    final={'time':int(tt[-1]),'connection':str(connections[-1])}
    if feed in p.ORIGINAL_FEEDS:
        if 'quote_status' in table.column_names:out['invalid_rows']+=int((table['quote_status'].to_numpy()[owned]!='normal').sum())
        tr=table['ts_transaction'].to_numpy()[owned];out['transaction_late_rows']+=int((np.isfinite(tr)&((tt-tr)>2*p.SECOND)).sum())
        if 'missing_agg_ids' in table.column_names:
            v=table['missing_agg_ids'].to_numpy()[owned];out['missing_aggregate_ids']+=int(v.sum());out['aggregate_id_gap_events']+=int((v>0).sum())
    else:
        out['invalid_rows']+=int((~table['valid'].to_numpy()[owned]).sum())
        for flag in table['flags'].filter(pa.array(owned)).to_pylist():out['flags'].update(x for x in flag.split(';') if x)
        mono=table['mono_ns'].to_numpy()[owned];pair_mono=np.r_[previous['mono'],mono] if previous else mono
        out['wall_monotonic_jumps_over_100ms']+=int((np.abs(delta-np.diff(pair_mono)/1000)>100_000).sum());final['mono']=int(mono[-1])
        if feed.endswith('depth') or feed=='eth_spot_trade':
            seq=table['sequence'].filter(pa.array(owned)).to_pylist()
            pair_seq=[previous['sequence'],*seq] if previous else seq
            for i in range(1,len(pair_seq)):
                try:change=int(pair_seq[i])-int(pair_seq[i-1])
                except (ValueError,TypeError):continue
                if change<0:out['sequence_backsteps']+=1
                if feed=='eth_spot_trade' and change>1:
                    out['aggregate_id_gap_events']+=1;out['missing_aggregate_ids']+=change-1
            final['sequence']=seq[-1]
    out['_previous']=final


def audit(root,start,end,progress=None):
    check_scope(start,end);root=Path(root).resolve()
    if d.digest(root/'.runtime/research-plan.json')!=p.PLAN_SHA:raise ValueError('Original plan changed')
    grid=np.arange(start,end,p.SECOND,dtype=np.int64);available={};details={};parts_by_feed={};issues=set()
    for feed in p.FEEDS:
        parts=inventory(root,feed,start,end);parts_by_feed[feed]=parts
        state=np.zeros(len(grid),bool);quarter_state=state.copy();counts=new_counts();clock,source,_=d.clocks(feed)
        for begin in range(start,end,300*p.SECOND):
            stop=min(end,begin+300*p.SECOND);lo=max(start,begin-40*p.SECOND)
            selected=[x for x in parts if x['min_us']<stop and x['max_us']>=lo]
            if not selected:continue
            table=pa.concat_tables([read_metadata(root,x,feed) for x in selected])
            table=table.filter(pc.and_(pc.greater_equal(table[clock],lo),pc.less(table[clock],stop)))
            if not len(table):continue
            local=np.arange(lo,stop,p.SECOND,dtype=np.int64)
            good,reset,_=d.metadata_state(table,feed,local);issues.update(reset)
            use=local>=begin;indices=(local[use]-start)//p.SECOND;state[indices]=good[use]
            if feed.endswith('depth'):
                dense=np.arange(lo,stop,p.STEP,dtype=np.int64);t=table[clock].to_numpy();order=np.argsort(t,kind='stable')
                pick=f.selected_indices(t[order],table[source].to_numpy()[order],d.row_quality(table,feed)[order],dense,500_000)
                dense_good=pick>=0
                for a,b in reset:dense_good &= ~((dense>=a)&(dense<b))
                quarter_state[indices]=r.trailing_all(dense_good,4)[::4][use]&good[use]
            accumulate(counts,table,feed,begin,stop)
        available[feed]=state
        counts.pop('_previous',None)
        for key in ('late_seconds','metadata_bad_seconds','connections'):counts[key]=sorted(counts[key])
        counts['flags']=dict(counts['flags']);counts['files']=len(parts)
        counts['availability']=mask_summary(grid,state)
        if feed.endswith('depth'):counts['quarter_second_availability']=mask_summary(grid,quarter_state)
        details[feed]=counts
        if progress:progress(feed,counts)
    common=np.logical_and.reduce(list(available.values()));spot=available['spot_quote'].copy()
    for a,b in issues:
        mask=(grid>=a)&(grid<b);common[mask]=False;spot[mask]=False
    buffered=d._eligible(common,spot)
    both_depth=available['spot_depth']&available['perp_depth']
    eth=np.logical_and.reduce([available[x] for x in ADDITIONAL if x.startswith('eth_')])
    extra=np.logical_and.reduce([available[x] for x in ADDITIONAL])
    config=json.loads((root/'data/additional/runs'/p.ADDITIONAL_RUN/'config.json').read_text())
    elapsed=(end-config['started_us'])/p.SECOND
    return {'scope':'Current registered capture run; metadata only, not E011 fitting readiness',
        'created_utc':datetime.now(timezone.utc).isoformat(),'start_us':start,'end_us':end,'start_utc':iso(start),'end_utc':iso(end),
        'run_id':p.ADDITIONAL_RUN,'capture_age_seconds_at_cutoff':elapsed,
        'minimum_24h_elapsed':elapsed>=86400,'protocol_sha256':p.digest(),'feeds':details,'inputs':parts_by_feed,
        'shared_clock_connection_reset_intervals':sorted(issues),
        'common':{'both_depth':mask_summary(grid,both_depth),'all_eth':mask_summary(grid,eth),
            'depth_and_eth':mask_summary(grid,extra),'all_ten_inputs':mask_summary(grid,common),
            'all_ten_with_34s_history_and_30s_target_timing_buffers':mask_summary(grid,buffered)},
        'e011_development_seconds_elapsed':int(max(0,min(end,p.END)-max(start,p.START))//p.SECOND),
        'readiness_not_before_utc':iso(p.READINESS_NOT_BEFORE),'original_holdout_value_reads':0,
        'new_reserved_value_reads':0,'market_value_columns_read':[], 'real_fits':0,
        'limits':['No book sizes/prices, conflicting values or nested trade timestamps were decoded.',
            'Metadata-qualified time is provisional; full common features and targets can exclude more.',
            'Receipt-only Binance depth/quotes cannot establish exchange event age.',
            'Trade silence can be inactivity rather than an outage; the fixed conservative rule remains.',
            'This prefix is not a full-day readiness pass and does not change the fixed study dates.']}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--snapshot',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    snapshot=json.loads(args.snapshot.read_text());output=args.output
    if output.exists():raise FileExistsError('Preserve an earlier audit; use a dated new output')
    lowered=True
    try:os.nice(10)
    except PermissionError:lowered=False
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    def progress(feed,x):print(json.dumps({'feed':feed,'rows':x['rows'],'bad_metadata_rows':x['bad_metadata_rows'],
        'coverage_percent':x['availability']['coverage_percent']}),flush=True)
    result=audit(Path.cwd(),snapshot['audit_start_us'],snapshot['audit_end_us'],progress)
    result['runtime']={'priority_lowered':lowered,'arrow_cpu_threads':1,'arrow_io_threads':1}
    d.save_new(output,result)
    print(json.dumps({k:result[k] for k in ['scope','start_utc','end_utc','common','e011_development_seconds_elapsed','real_fits']},indent=2))


if __name__=='__main__':main()
