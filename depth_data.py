"""E011 bounded metadata readiness and guarded, chunked future preparation.

Before the full fixed window closes, readiness returns without opening data.
Market-value reads require a frozen, reviewed release and cannot touch either
D014 or the newly reserved day. There is no date override or holdout option.
"""
from __future__ import annotations
from datetime import datetime,timezone,timedelta
import hashlib
import json
import re
from pathlib import Path
import time
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import depth_protocol as p
import depth_features as f
import microstructure_data as md
import newvenue_data as old
import research as r


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_new(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as h:json.dump(value,h,indent=2,allow_nan=False)


def clocks(feed):
    return ('ts_local','ts_exchange','connection_id') if feed in p.ORIGINAL_FEEDS else ('receipt_us','source_us','connection')


def metadata_columns(feed):
    clock,source,connection=clocks(feed)
    columns=['run_id',clock,source,connection]
    if feed in p.ORIGINAL_FEEDS:
        columns+=['venue','symbol','stream','id_status','ts_transaction']
        columns+=['quote_status'] if feed.endswith('quote') else (['missing_agg_ids'] if feed=='spot_trade' else [])
    else:columns+=['feed','mono_ns','valid','flags','sequence','event_type']
    return columns


def bounds(pf,column,nullable=False):
    index=pf.schema_arrow.get_field_index(column)
    if index<0 or not pf.metadata.num_row_groups:raise ValueError('Missing timestamp metadata')
    lo=[];hi=[]
    for i in range(pf.metadata.num_row_groups):
        group=pf.metadata.row_group(i);s=group.column(index).statistics
        if s is None:raise ValueError('Missing timestamp statistics')
        if s.null_count==group.num_rows and nullable:continue
        if not s.has_min_max or (s.null_count and not nullable):raise ValueError('Unsafe timestamp bounds')
        lo.append(s.min);hi.append(s.max)
    return (min(lo),max(hi)) if lo else (None,None)


def checked_file(root,path,feed):
    root=Path(root).resolve();path=Path(path).resolve();folder=(root/p.FEEDS[feed][0]).resolve()
    if not folder.is_relative_to(root) or not path.is_relative_to(folder):raise PermissionError('Source outside registered folder')
    pf=pq.ParquetFile(path);clock,source,_=clocks(feed);lo,hi=bounds(pf,clock)
    if lo<p.START or hi>=p.END or lo<p.PROTECTED_END:
        raise PermissionError('Whole file must lie in E011 development; reserved/old holdout forbidden')
    for column in ([source,'ts_transaction'] if feed in p.ORIGINAL_FEEDS else [source]):
        optional=column=='ts_transaction' or feed in ('spot_quote','spot_depth','eth_spot_quote')
        a,b=bounds(pf,column,nullable=optional)
        if a is not None and (a<p.PROTECTED_END or b>=p.END):
            raise PermissionError('Source time touches protected data')
    return pf,lo,hi


def identity(table,feed):
    if set(table['run_id'].unique().to_pylist())!={p.FEEDS[feed][1]}:raise ValueError('Unreviewed capture run')
    if feed in p.ORIGINAL_FEEDS:
        folder=Path(p.FEEDS[feed][0]);venue,symbol,stream=folder.parts[-3:]
        if any(set(table[k].unique().to_pylist())!={v} for k,v in [('venue',venue),('symbol',symbol),('stream',stream)]):
            raise ValueError('Wrong original venue/instrument/stream')
    elif set(table['feed'].unique().to_pylist())!={Path(p.FEEDS[feed][0]).name}:
        raise ValueError('Wrong supplementary feed identity')


def trade_timestamp_guard(pf,feed):
    """Extract only integer trade timestamps from canonical stored JSON bytes.

    The collector reserializes parsed packets, so literal T keys are canonical.
    No price, size or book JSON is decoded before this complete-file check.
    Missing/non-integer timestamps fail closed. Full parsing later verifies the
    schema again; provider packet age alone cannot screen replayed trades.
    """
    if feed not in ('eth_spot_trade','eth_perp_trade'):return
    pattern=re.compile(rb'(?:[,{])\s*"T"\s*:\s*([0-9]+)\s*(?=[,}])')
    for raw in pf.read(columns=['payload'])['payload'].to_pylist():
        timestamps=pattern.findall(raw or b'')
        expected=1 if feed=='eth_spot_trade' else len(re.findall(rb'(?:[,{])\s*"i"\s*:',raw or b''))
        if not timestamps or len(timestamps)!=expected:raise PermissionError('Missing/ambiguous trade-specific timestamp metadata')
        for token in timestamps:
            timestamp=int(token)*1000
            if timestamp<p.PROTECTED_END or timestamp>=p.END:
                raise PermissionError('Nested trade timestamp touches protected data')


def guarded_read(root,item,feed,columns=None):
    if columns is not None and not set(columns)<=set(metadata_columns(feed)):
        raise PermissionError('Operational projection may not include market values')
    path=Path(root)/item['path'];pf,lo,hi=checked_file(root,path,feed)
    if (lo,hi)!=(item['min_us'],item['max_us']) or digest(path)!=item['sha256']:
        raise ValueError('Frozen input changed')
    if columns is None:trade_timestamp_guard(pf,feed)
    table=pf.read(columns=columns);table.validate(full=True);identity(table,feed)
    return table


def row_quality(table,feed):
    clock,source,connection=clocks(feed);t=table[clock].to_numpy();s=table[source].to_numpy()
    good=np.ones(len(t),bool);known=np.isfinite(s)
    age_limit=500_000 if feed.endswith('depth') else 2*p.SECOND
    good &= ~known | ((t-s<=age_limit)&(t-s>=-p.SECOND))
    if feed not in ('spot_quote','spot_depth','eth_spot_quote'):good &= known
    if feed in p.ORIGINAL_FEEDS:
        good &= table['id_status'].to_numpy()!='older'
        if feed.endswith('quote'):good &= table['quote_status'].to_numpy()=='normal'
        if 'missing_agg_ids' in table.column_names:good &= table['missing_agg_ids'].to_numpy()==0
        transaction=table['ts_transaction'].to_numpy();k=np.isfinite(transaction)
        good &= ~k | ((t-transaction<=2*p.SECOND)&(t-transaction>=-p.SECOND))
    else:
        good &= table['valid'].to_numpy()
        good &= np.array([not any(x in z for x in ('storage_backpressure','clock_discontinuity','connection_gap')) for z in table['flags'].to_pylist()])
    return good


def metadata_state(table,feed,grid):
    """Availability proxy only: full value/feature gate must also pass later."""
    clock,source,conn=clocks(feed);t=table[clock].to_numpy();good=row_quality(table,feed)
    issues=[];connections=table[conn].to_numpy()
    for i in np.flatnonzero((np.diff(t)<0)|(connections[1:]!=connections[:-1])):
        issues.append((int(min(t[i],t[i+1])//p.SECOND*p.SECOND),int(max(t[i],t[i+1])//p.SECOND*p.SECOND+p.SECOND)))
    if 'mono_ns' in table.column_names:
        mono=table['mono_ns'].to_numpy()
        for i in np.flatnonzero(np.abs(np.diff(t)-np.diff(mono)/1000)>100_000):
            issues.append((int(min(t[i],t[i+1])//p.SECOND*p.SECOND),int(max(t[i],t[i+1])//p.SECOND*p.SECOND+p.SECOND)))
    if 'sequence' in table.column_names and feed.endswith('depth'):
        seq=table['sequence'].to_pylist()
        for i in range(1,len(seq)):
            try:reset=int(seq[i])<int(seq[i-1])
            except (ValueError,TypeError):reset=True
            if reset:issues.append((int(t[i]//p.SECOND*p.SECOND),int(t[i]//p.SECOND*p.SECOND+p.SECOND)))
    bad_times=t[~good]
    order=np.argsort(t,kind='stable');t=t[order];good=good[order];s=table[source].to_numpy()[order]
    if feed.endswith('trade'):
        # Historical flow does not become stale simply by being in a 30s sum.
        # Five-second silence is conservatively unavailable, not imputed zero.
        s=np.full(len(t),np.nan);age=5*p.SECOND
    else:age=500_000 if feed.endswith('depth') else 2*p.SECOND
    ix=f.selected_indices(t,s,good,grid,age)
    valid=ix>=0
    for a,b in issues:valid &= ~((grid>=a)&(grid<b))
    valid &= ~old.bad_bins(bad_times,grid)
    return valid,issues,{'rows':len(t),'bad_metadata_rows':int((~good).sum()),'clock_connection_reset_intervals':len(issues)}


def coverage(grid,eligible):
    grid=np.asarray(grid,np.int64);eligible=np.asarray(eligible,bool)
    if len(grid)!=len(eligible):raise ValueError('Grid mismatch')
    result=[]
    for i in range(4):
        lo=p.START+i*p.DAY;hi=lo+p.DAY;use=(grid>=lo)&(grid<hi);t=grid[use];good=eligible[use]
        if len(t)!=86400 or np.any(np.diff(t)!=p.SECOND):raise ValueError('Never compress missing wall-clock time')
        edges=np.flatnonzero(np.diff(np.r_[False,~good,False]));longest=int(np.max(edges[1::2]-edges[::2],initial=0))
        counts=np.bincount(((t-lo)//(300*p.SECOND)).astype(int),weights=good,minlength=288)
        blocks=int((counts>=p.MIN_BLOCK_ROWS).sum());fraction=float(good.mean())
        ok=fraction>=p.MIN_COVERAGE and longest<=p.MAX_SHARED_GAP_SECONDS and blocks>=p.MIN_BLOCKS_PER_DAY
        result.append({'day':i+1,'start_us':lo,'end_us':hi,'eligible_seconds':int(good.sum()),
            'coverage_fraction':fraction,'largest_shared_gap_seconds':longest,'usable_5minute_blocks':blocks,'passes':bool(ok)})
    return {'days':result,'passes':all(x['passes'] for x in result),'eligible_seconds':int(eligible.sum())}


def _eligible(common,spot):
    feature=r.trailing_all(common,p.HISTORY_SECONDS);target=np.zeros(len(spot),bool)
    target[:-30]=r.trailing_all(spot,31)[30:]
    return feature&target


def inventory(root):
    root=Path(root).resolve();inputs={};skipped=[]
    for feed,(folder,_) in p.FEEDS.items():
        selected=[]
        for i in range(4):
            day=datetime.fromtimestamp((p.START+i*p.DAY)/p.SECOND,timezone.utc).strftime('%Y-%m-%d')
            for path in sorted((root/folder/day).glob('*/*.parquet'),key=lambda x:x.stat().st_mtime_ns):
                try:pf,lo,hi=checked_file(root,path,feed)
                except PermissionError as exc:
                    skipped.append({'feed':feed,'path':str(path.relative_to(root)),'reason':str(exc)});continue
                selected.append({'path':str(path.relative_to(root)),'min_us':lo,'max_us':hi,
                    'rows':pf.metadata.num_rows,'sha256':digest(path),'publication_mtime_ns':path.stat().st_mtime_ns})
        inputs[feed]=selected
    return inputs,skipped


def readiness(root,now_us=None):
    root=Path(root);now_us=time.time_ns()//1000 if now_us is None else now_us
    base={'experiment':'E011','checked_us':now_us,'protocol_sha256':p.digest(),
        'not_before_us':p.READINESS_NOT_BEFORE,'market_value_reads':0,'original_holdout_reads':0,'reserved_day_reads':0}
    if now_us<p.READINESS_NOT_BEFORE:
        return {**base,'status':'WAITING_FOR_FIXED_WINDOW','reason':'Four full development days plus flush allowance must finish first; no data opened.'}
    if digest(root/'.runtime/research-plan.json')!=p.PLAN_SHA:raise ValueError('D014 plan changed')
    config=root/'data/additional/runs'/p.ADDITIONAL_RUN/'config.json'
    if now_us-json.loads(config.read_text())['started_us']<p.MINIMUM_CAPTURE_SECONDS*p.SECOND:
        return {**base,'status':'INSUFFICIENT_CAPTURE_AGE'}
    inputs,skipped=inventory(root);missing=[f for f,v in inputs.items() if not v]
    if missing:return {**base,'status':'INSUFFICIENT_DATA','missing_feeds':missing,'inputs':inputs,'skipped':skipped}
    grid=np.arange(p.START,p.END,p.SECOND,dtype=np.int64);common=np.ones(len(grid),bool);summaries={};intervals=[];spot=None
    # Bounded five-minute chunks; never concatenate several days of ticks.
    # Forty seconds of overlap expose resets and missing history at chunk edges.
    for feed,parts in inputs.items():
        available=np.zeros(len(grid),bool);summary={'chunks':0,'bad_metadata_rows_with_overlap':0}
        clock,_,_=clocks(feed)
        for begin in range(p.START,p.END,300*p.SECOND):
            stop=min(p.END,begin+300*p.SECOND);lo=max(p.START,begin-40*p.SECOND)
            selected=[x for x in parts if x['min_us']<stop and x['max_us']>=lo]
            if not selected:continue
            table=pa.concat_tables([guarded_read(root,item,feed,metadata_columns(feed)) for item in selected])
            table=table.filter(pc.and_(pc.greater_equal(table[clock],lo),pc.less(table[clock],stop)))
            local=np.arange(lo,stop,p.SECOND,dtype=np.int64)
            valid,issues,counts=metadata_state(table,feed,local)
            use=local>=begin;available[(local[use]-p.START)//p.SECOND]=valid[use]
            summary['chunks']+=1;summary['bad_metadata_rows_with_overlap']+=counts['bad_metadata_rows']
            intervals.extend(issues)
        common &= available
        if feed=='spot_quote':spot=available.copy()
        summaries[feed]=summary
    for lo,hi in intervals:common &= ~((grid>=lo)&(grid<hi));spot &= ~((grid>=lo)&(grid<hi))
    result=coverage(grid,_eligible(common,spot))
    return {**base,'status':'METADATA_PASS_REQUIRES_FEATURE_GATE' if result['passes'] else 'INSUFFICIENT_DATA',
        'coverage':result,'inputs':inputs,'skipped_boundary_files':skipped,'clock_reset_intervals':sorted(set(intervals)),
        'feed_metadata':summaries,'limits':'Metadata readiness is an upper bound; depth values, trade event timestamps and complete feature/target eligibility still need the guarded gate. No fit is authorised by this report alone.'}


def prepare(root,release,output):
    root=Path(root);output=Path(output);output.mkdir(exist_ok=False)
    if time.time_ns()//1000<p.READINESS_NOT_BEFORE:raise RuntimeError('Waiting for complete fixed window')
    if release['protocol_sha256']!=p.digest():raise ValueError('Changed protocol')
    if not release.get('metadata_coverage',{}).get('passes'):raise ValueError('Metadata gate must pass before any feature decoding')
    inputs=release['inputs'];chunks=[];read=set()
    for start in range(p.START,p.END,300*p.SECOND):
        stop=min(p.END,start+300*p.SECOND);lo=max(p.START,start-40*p.SECOND);hi=min(p.END,stop+31*p.SECOND)
        grid=np.arange(lo,hi,p.SECOND,dtype=np.int64);dense=np.arange(lo,hi,p.STEP,dtype=np.int64)
        quotes={};flows={};depth={};common=np.ones(len(grid),bool);target_good=None
        for feed in p.FEEDS:
            clock,_,_=clocks(feed);parts=[x for x in inputs[feed] if x['min_us']<hi and x['max_us']>=lo]
            if not parts:common[:]=False;break
            table=pa.concat_tables([guarded_read(root,x,feed) for x in parts]);read.update(x['path'] for x in parts)
            table=table.filter(pc.and_(pc.greater_equal(table[clock],lo),pc.less(table[clock],hi)))
            if not len(table):common[:]=False;break
            quality,_,_=metadata_state(table,feed,grid);common &= quality
            if feed in ('spot_quote','perp_quote'):
                venue=feed.split('_')[0];quotes[venue]=old.original_quote(table,grid)
                if venue=='spot':target_good=quality.copy()
            elif feed in ('spot_trade','perp_trade'):
                venue=feed.split('_')[0];flows[venue],good=old.trade_flows(table,grid);common &= good
            elif feed.endswith('depth'):depth[feed.split('_')[0]]=f.depth_grid(table,feed,dense)
            elif feed.endswith('quote'):quotes[feed.removesuffix('_quote')]=f.eth_quote(table,feed,grid)
            else:
                flows[feed.removesuffix('_trade')],good=f.eth_trades(table,feed,grid);common &= good
        for a,b in release['clock_reset_intervals']:
            mask=(grid>=a)&(grid<b);common[mask]=False
            if target_good is not None:target_good[mask]=False
        wanted=(grid>=start)&(grid<stop)
        if len(quotes)!=4 or len(flows)!=4 or len(depth)!=2:
            fields=set(x for _,v in p.models().values() for x in v)
            out={x:np.full(int(wanted.sum()),np.nan) for x in fields|{'y_5s','y_30s'}}
            out.update(ts_local=grid[wanted],eligible=np.zeros(int(wanted.sum()),bool));chunk=pa.table(out)
        else:chunk=f.assemble(quotes,flows,depth,common,target_good,grid).filter(pa.array(wanted))
        # Keep a deterministic minimal schema, including fully missing chunks.
        fields=sorted(set(x for _,v in p.models().values() for x in v))
        chunk=chunk.select(['ts_local',*fields,'y_5s','y_30s','eligible']);chunks.append(chunk)
    table=pa.concat_tables(chunks);table.validate(full=True)
    eligible=table['eligible'].to_numpy();t=table['ts_local'].to_numpy()
    gate=coverage(t,eligible)
    report={'protocol_sha256':p.digest(),'coverage':gate,'input_files_read':len(read),
        'common_cohort':True,'market_value_scope':'Registered E011 development only; entire-file guards precede decoding',
        'original_holdout_reads':0,'reserved_day_reads':0}
    pq.write_table(table,output/'features.parquet',compression='zstd');save_new(output/'prepared.json',report)
    return table,report
