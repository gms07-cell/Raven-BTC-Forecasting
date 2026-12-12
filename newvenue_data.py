"""E010: guarded, causal features for the separate post-holdout USD-venue study.

Only the fixed 4--5 December window is readable. No original holdout reader.
All model comparisons use a common cohort; missing time is never compressed.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import research as r
import microstructure_data as md
import live_quality as q

S = 1_000_000
START = 1796409900000000  # 2026-12-04 18:45 UTC
END = 1796496300000000    # 2026-12-05 18:45 UTC
PROTECTED_END = 1796344800000000
ORIGINAL_RUN = '20261201T003957460487Z-aebbbe41'
NEW_RUN = '20261204T184034Z-a0e2c337'
FOLDS = [(START+12*3600*S, START+16*3600*S),
         (START+16*3600*S, START+20*3600*S),
         (START+20*3600*S, END)]
FEEDS = ('binance_spot_bookTicker','binance_spot_aggTrade',
         'bybit_linear_bookTicker','bybit_linear_trade',
         'coinbase_BTC_USD_ticker','kraken_BTC_USD_ticker')
WINDOWS = (1,3,5,15,30)


def bounds(pf, column, *, allow_null=False):
    index = pf.schema_arrow.get_field_index(column)
    if index < 0 or not pf.metadata.num_row_groups:
        raise ValueError('Missing timestamp metadata')
    stats = [pf.metadata.row_group(i).column(index).statistics
             for i in range(pf.metadata.num_row_groups)]
    if any(s is None or not s.has_min_max or (s.null_count and not allow_null) for s in stats):
        raise ValueError('Unsafe timestamp metadata')
    return min(s.min for s in stats), max(s.max for s in stats)


def guarded_read(path, feed, expected):
    """Check complete file bounds and source dates BEFORE any market decode."""
    path = Path(path)
    if q.digest(path) != expected['sha256']:
        raise ValueError('Frozen input changed')
    pf = pq.ParquetFile(path)
    extra = feed.startswith(('coinbase','kraken'))
    clock = 'receipt_us' if extra else 'ts_local'
    lo, hi = bounds(pf, clock)
    if lo < START or hi >= END or lo < PROTECTED_END:
        raise PermissionError('Entire file must be inside E010, beyond original holdout')
    source = 'source_us' if extra else 'ts_exchange'
    if extra or feed != 'binance_spot_bookTicker':
        if bounds(pf,source)[0] < PROTECTED_END:
            raise PermissionError('Source timestamp overlaps protected data')
    if (lo,hi) != (expected['min_us'],expected['max_us']):
        raise ValueError('Changed input bounds')
    table = pf.read()
    table.validate(full=True)
    if set(table['run_id'].unique().to_pylist()) != {NEW_RUN if extra else ORIGINAL_RUN}:
        raise ValueError('Unexpected source run')
    if extra:
        if set(table['feed'].unique().to_pylist()) != {feed}:
            raise ValueError('Wrong new feed')
    else:
        venue, stream = feed.rsplit('_',1)
        if any(set(table[k].unique().to_pylist()) != {v} for k,v in
               [('venue',venue),('stream',stream),('symbol','BTCUSDT')]):
            raise ValueError('Wrong original instrument')
    return table


def bad_bins(times, grid):
    return md.event_bins(times,np.ones(len(times)),grid) > 0


def quote_sample(times, values, valid, source, grid):
    """Causal last receipt, <=2s old; invalid updates invalidate the state.

    A conflicting equal-time quote invalidates that entire timestamp. Source
    age applies where the venue actually supplies a timestamp; Binance spot
    bookTicker has none and is explicitly receipt-time-only.
    """
    times=np.asarray(times,np.int64); values=np.asarray(values,float)
    source=np.asarray(source,float); valid=np.asarray(valid,bool).copy()
    if len(times)==0: return np.full((len(grid),4),np.nan)
    if values.shape!=(len(times),4): raise ValueError('Bad quote shape')
    order=np.argsort(times,kind='stable'); times=times[order]; values=values[order]
    valid=valid[order]; source=source[order]
    valid &= np.isfinite(values).all(axis=1) & (values[:,0]>0) & (values[:,1]>values[:,0]) & (values[:,2:].min(axis=1)>0)
    known=np.isfinite(source)
    valid &= ~known | ((times-source<=2*S)&(times-source>=-S))
    if not len(times): return np.full((len(grid),4),np.nan)
    starts=np.r_[0,np.flatnonzero(np.diff(times)!=0)+1]
    ends=np.r_[starts[1:]-1,len(times)-1]
    consistent=(np.minimum.reduceat(values,starts,axis=0)==np.maximum.reduceat(values,starts,axis=0)).all(axis=1)
    valid=np.logical_and.reduceat(valid,starts)&consistent
    values=values[ends]; times=times[ends]; source=source[ends]
    values[~valid]=np.nan
    ix=np.searchsorted(times,grid,side='right')-1; safe=np.maximum(ix,0)
    good=(ix>=0)&(grid-times[safe]<=2*S)
    good &= ~np.isfinite(source[safe]) | ((grid-source[safe]<=2*S)&(grid-source[safe]>=-S))
    out=np.full((len(grid),4),np.nan);out[good]=values[ix[good]]
    return out


def original_quote(table,grid):
    t=table['ts_local'].to_numpy()
    values=np.column_stack([table[n].to_numpy() for n in ('bid_px','ask_px','bid_qty','ask_qty')])
    valid=(table['quote_status'].to_numpy()=='normal') & (table['id_status'].to_numpy()!='older')
    return quote_sample(t,values,valid,table['ts_exchange'].to_numpy(),grid)


def new_quote(table,feed,grid):
    """Parse only the registered ticker, not trades, 24h changes or other feeds."""
    vals=[]; good=[]
    for raw,valid,kind in zip(table['payload'].to_pylist(),table['valid'].to_pylist(),table['event_type'].to_pylist()):
        p=json.loads(raw)
        if feed.startswith('coinbase'):
            if p.get('type')!='ticker' or p.get('product_id')!='BTC-USD': raise ValueError('Wrong Coinbase payload')
            x=[p[k] for k in ('best_bid','best_ask','best_bid_size','best_ask_size')]
        else:
            if p.get('channel')!='ticker' or len(p.get('data',[]))!=1 or p['data'][0]['symbol']!='BTC/USD':
                raise ValueError('Wrong Kraken payload')
            x=[p['data'][0][k] for k in ('bid','ask','bid_qty','ask_qty')]
        vals.append([float(v) for v in x]);good.append(valid and kind not in ('snapshot',))
    return quote_sample(table['receipt_us'].to_numpy(),vals,good,table['source_us'].to_numpy(),grid)


def trade_flows(table,grid):
    """First-receipt dedup in a >30s overlap; <=2s source age limits replay.

    Any stale/older/missing-ID bin is excluded, rather than treated as zero flow.
    UUID IDs do not prove that the provider sent every Bybit trade.
    """
    t=table['ts_local'].to_numpy(); order=np.argsort(t,kind='stable');table=table.take(pa.array(order));t=t[order]
    source=table['ts_exchange'].to_numpy(); age=t-source
    bad=(~np.isfinite(source)) | (age>2*S) | (age < -S)
    bad |= table['id_status'].to_numpy()=='older'
    gap=np.zeros(len(t),bool)
    if 'missing_agg_ids' in table.column_names: gap=table['missing_agg_ids'].to_numpy()>0
    quality=~bad_bins(t[bad|gap],grid)
    for i in np.flatnonzero(gap):
        previous=t[max(0,i-1)];quality &= ~((grid>=previous)&(grid<=t[i]+S))
    ident=table['agg_id' if 'agg_id' in table.column_names else 'trade_id'].to_numpy()
    qty=table['qty'].to_numpy();price=table['price'].to_numpy();side=table['is_buyer_maker'].to_numpy()
    if not np.isfinite(qty).all() or not np.isfinite(price).all() or np.any(qty<=0) or np.any(price<=0):
        raise ValueError('Invalid trade')
    _,ix,inverse=np.unique(ident,return_index=True,return_inverse=True)
    if any(not np.array_equal(a,a[ix][inverse]) for a in (qty,price,side,source)):
        raise ValueError('Conflicting repeated trade ID')
    use=np.zeros(len(t),bool);use[ix]=True;use &= ~bad
    if 'is_block_trade' in table.column_names: use &= ~table['is_block_trade'].to_numpy()
    buy=md.event_bins(t[use],qty[use]*(~side[use]),grid)
    sell=md.event_bins(t[use],qty[use]*side[use],grid)
    out={}
    for w in (5,30):
        total=md.rolling(buy+sell,w);net=md.rolling(buy-sell,w)
        out[w]=np.divide(net,total,out=np.zeros(len(grid)),where=total>0)
    return out,quality


def quote_features(quote,prefix):
    b,a,bq,aq=quote.T;mid=(b+a)/2
    spread=1e4*(a-b)/mid;imb=(bq-aq)/(bq+aq)
    out={prefix+'_mid':mid,prefix+'_spread_bp':spread,prefix+'_queue_imbalance':imb,
         prefix+'_weighted_mid_bp':spread*imb/2}
    out.update({f'{prefix}_return_{w}s':1e4*(np.log(mid)-np.log(md.lag(mid,w))) for w in WINDOWS})
    return out


def build_features(quotes,flows,quality,grid):
    out={'ts_local':grid}
    for name,quote in quotes.items():out.update(quote_features(quote,name))
    for name,values in flows.items():
        for w,values_w in values.items():out[f'{name}_flow_{w}s']=values_w
    premium=1e4*(np.log(out['perp_mid'])-np.log(out['spot_mid']))
    out['premium_residual_30s']=premium-md.rolling(md.lag(premium,1),30)/30
    out['weighted_premium_residual_30s']=out['premium_residual_30s']+out['perp_weighted_mid_bp']-out['spot_weighted_mid_bp']
    for name in ('coinbase','kraken'):
        for field in usd_fields(name):out[field+'_d2']=md.lag(out[field],2)
    common=quality.copy()
    for v in quotes.values():common &= np.isfinite(v).all(axis=1)
    feature_valid=r.trailing_all(common,34)
    spot_valid=np.isfinite(quotes['spot']).all(axis=1)&quality
    for h in (5,30):
        label=np.full(len(grid),np.nan);label[:-h]=1e4*np.log(out['spot_mid'][h:]/out['spot_mid'][:-h])
        valid=np.zeros(len(grid),bool);valid[:-h]=r.trailing_all(spot_valid,h)[h:]
        label[~valid]=np.nan;out[f'y_{h}s']=label
    out['eligible']=feature_valid & np.isfinite(np.column_stack([v for k,v in out.items() if k!='ts_local'])).all(axis=1)
    return pa.table(out)


def usd_fields(prefix):
    return [f'{prefix}_return_{w}s' for w in WINDOWS]+[f'{prefix}_{s}' for s in ('spread_bp','queue_imbalance','weighted_mid_bp')]


def prepare(root,manifest,output):
    root=Path(root);output=Path(output);output.mkdir(exist_ok=False)
    parts=manifest['inputs'];chunks=[]
    intervals=manifest['clock_intervals']
    for number,start in enumerate(range(START,END,300*S),1):
        stop=min(END,start+300*S);low=max(START,start-40*S);high=min(END,stop+30*S)
        grid=np.arange(low,high,S,dtype=np.int64);quality=q.interval_mask(grid,intervals)
        quotes={};flows={}
        for feed in FEEDS:
            clock='receipt_us' if feed.startswith(('coinbase','kraken')) else 'ts_local'
            tables=[]
            for item in parts[feed]:
                if item['min_us']>=high or item['max_us']<low:continue
                table=guarded_read(root/item['path'],feed,item)
                tables.append(table.filter(pc.and_(pc.greater_equal(table[clock],low),pc.less(table[clock],high))))
            if not tables:raise ValueError('No input in chunk; do not silently bridge')
            table=pa.concat_tables(tables)
            if feed.endswith(('aggTrade','trade')):
                name='spot' if feed.startswith('binance') else 'perp'
                flows[name],good=trade_flows(table,grid);quality &= good
            else:
                name={'binance_spot_bookTicker':'spot','bybit_linear_bookTicker':'perp','coinbase_BTC_USD_ticker':'coinbase','kraken_BTC_USD_ticker':'kraken'}[feed]
                quotes[name]=new_quote(table,feed,grid) if clock=='receipt_us' else original_quote(table,grid)
        table=build_features(quotes,flows,quality,grid)
        chunks.append(table.filter(pc.and_(pc.greater_equal(table['ts_local'],start),pc.less(table['ts_local'],stop))))
        if number%12==0:print('E010 feature hours',number/12,flush=True)
    result=pa.concat_tables(chunks)
    pq.write_table(result,output/'features.parquet',compression='zstd')
    summary={'rows':len(result),'eligible':int(pc.sum(result['eligible']).as_py()),'sha256':q.digest(output/'features.parquet'),'folds':[]}
    t=result['ts_local'].to_numpy();e=result['eligible'].to_numpy()
    for a,b in FOLDS:summary['folds'].append({'start_us':a,'end_us':b,'eligible':int((e&(t>=a)&(t+30*S<b)).sum()),'wall_seconds':(b-a)//S})
    q.save(output/'prepared.json',summary)
    return result,summary
