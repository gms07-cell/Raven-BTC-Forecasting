"""E008 development-only features from the original, reviewed four feeds.

No additional collection, archive acquisition, holdout reader or model fitting.
Observed public quote updates are not individual exchange order events.
"""
from __future__ import annotations

import argparse
from itertools import groupby
from pathlib import Path
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import collector as c
import forecast_extension as old
import live_quality as q
import live_research as live
import research as r

WINDOWS = (1, 3, 5, 15, 30)
SEQUENCE_FIELDS = ('spot_return_1s', 'spot_weighted_mid_bp', 'spot_spread_bp',
                   'spot_queue_imbalance', 'spot_ofi_1s', 'spot_flow_1s',
                   'perp_return_1s', 'perp_weighted_mid_bp', 'perp_ofi_1s', 'perp_flow_1s')


def lag(values, n):
    values = np.asarray(values, dtype=float)
    out = np.full_like(values, np.nan)
    if n == 0:
        return values.copy()
    if n < 0:
        raise ValueError('Negative lag is future information')
    out[n:] = values[:-n]
    return out


def rolling(values, n):
    """Sum the last n grid bins, including now; never cross missing bins."""
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or n < 1:
        raise ValueError('Expected one-dimensional values and positive window')
    out = np.full(len(a), np.nan)
    if len(a) < n:
        return out
    cs = np.r_[0., np.cumsum(np.nan_to_num(a, nan=0.))]
    bad = np.r_[0, np.cumsum(~np.isfinite(a))]
    values = cs[n:] - cs[:-n]
    values[bad[n:] != bad[:-n]] = np.nan
    out[n-1:] = values
    return out


def event_bins(times, values, grid):
    """Assign receipts in (t-1s,t] to t; an event after t cannot enter t."""
    times, values = np.asarray(times, dtype=np.int64), np.asarray(values, dtype=float)
    if len(times) != len(values) or not np.isfinite(values).all():
        raise ValueError('Invalid events')
    index = (times - grid[0] + r.SECOND - 1) // r.SECOND
    use = (index >= 0) & (index < len(grid))
    # NumPy returns integer counts for an empty weighted input. Keep the
    # feature dtype floating so empty/invalid intervals can be marked missing.
    return np.bincount(index[use], weights=values[use], minlength=len(grid)).astype(float,copy=False)


def ofi_bins(rows, grid):
    """Price-aware best-quote OFI with explicit resets and ambiguous ties.

    Quantity-only differences are incorrect when best prices change. A reset,
    invalid quote or ambiguous timestamp invalidates the affected history.
    """
    times, values, bad = [], [], []
    previous = None
    for ts, group in groupby(sorted(rows, key=lambda z: z['ts_local']), key=lambda z:z['ts_local']):
        group = list(group)
        signatures = {tuple(row[k] for k in ('bid_px','ask_px','bid_qty','ask_qty','connection_id')) for row in group}
        row = group[-1]
        a = np.array([row[k] for k in ('bid_px','ask_px','bid_qty','ask_qty')])
        valid = (len(signatures) == 1 and all(x['quote_status'] == 'normal' and x['id_status'] != 'older' for x in group)
                 and np.isfinite(a).all() and 0 < a[0] < a[1] and min(a[2:]) > 0)
        if not valid:
            bad.append(ts)
            previous = None
            continue
        if previous is None or previous[2] != row['connection_id'] or ts - previous[0] > r.QUOTE_MAX_AGE:
            bad.append(ts)
            value = 0.
        else:
            b = previous[1]
            value = ((a[0] >= b[0])*a[2] - (a[0] <= b[0])*b[2]
                     - (a[1] <= b[1])*a[3] + (a[1] >= b[1])*b[3])
        times.append(ts)
        values.append(value)
        previous = (ts, a, row['connection_id'])
    result = event_bins(times, values, grid)
    result[event_bins(bad, np.ones(len(bad)), grid) > 0] = np.nan
    return result


def trade_bins(rows, grid):
    seen, times, buys, sells = {}, [], [], []
    for row in sorted(rows, key=lambda z:z['ts_local']):
        ident = row.get('agg_id', row.get('trade_id'))
        signature = (row['qty'], row['is_buyer_maker'], row['price'], row.get('is_block_trade',False))
        if ident in seen:
            if seen[ident] != signature:
                raise ValueError('Conflicting duplicate trade')
            continue
        seen[ident] = signature
        if row.get('is_block_trade',False):
            continue
        qty = row['qty']
        if not np.isfinite(qty) or qty <= 0 or type(row['is_buyer_maker']) is not bool:
            raise ValueError('Invalid trade size or side')
        times.append(row['ts_local'])
        buys.append(0. if row['is_buyer_maker'] else qty)
        sells.append(qty if row['is_buyer_maker'] else 0.)
    return event_bins(times,buys,grid),event_bins(times,sells,grid)


def features(streams, grid):
    out = {'ts_local':grid}
    for prefix, quote_feed, trade_feed in [('spot',c.BYBIT_FEEDS[0],c.BYBIT_FEEDS[1]),
                                          ('perp',c.BYBIT_FEEDS[2],c.BYBIT_FEEDS[3])]:
        rows = streams[quote_feed.name]
        quotes = r.quote_grid(rows,grid)
        bid,ask,bq,aq = quotes.T
        mid = (bid+ask)/2
        imbalance = (bq-aq)/(bq+aq)
        out.update({f'{prefix}_bid':bid, f'{prefix}_ask':ask,
                    f'{prefix}_bid_qty':bq, f'{prefix}_ask_qty':aq,
                    f'{prefix}_mid':mid, f'{prefix}_spread_bp':1e4*(ask-bid)/mid,
                    f'{prefix}_queue_imbalance':imbalance,
                    f'{prefix}_weighted_mid_bp':1e4*(ask-bid)/mid*imbalance/2})
        bins = ofi_bins(rows,grid)
        buy,sell = trade_bins(streams[trade_feed.name],grid)
        for w in WINDOWS:
            bv,sv = rolling(buy,w),rolling(sell,w)
            total = bv+sv
            out[f'{prefix}_return_{w}s'] = 1e4*(np.log(mid)-np.log(lag(mid,w)))
            out[f'{prefix}_ofi_{w}s'] = rolling(bins,w)/(bq+aq)
            out[f'{prefix}_flow_{w}s'] = np.divide(bv-sv,total,out=np.zeros(len(grid)),where=total>0)
            out[f'{prefix}_buy_pressure_{w}s'] = bv/aq
            out[f'{prefix}_sell_pressure_{w}s'] = sv/bq
            out[f'{prefix}_net_volume_{w}s'] = bv-sv
            out[f'{prefix}_total_volume_{w}s'] = total
    premium = 1e4*(np.log(out['perp_mid'])-np.log(out['spot_mid']))
    # A strictly past-only 30-second local premium, never a full-period mean.
    out['premium_residual_30s'] = premium - rolling(lag(premium,1),30)/30
    out['weighted_premium_residual_30s'] = (out['premium_residual_30s']
        + out['perp_weighted_mid_bp']-out['spot_weighted_mid_bp'])
    for w in WINDOWS:
        denom = out[f'spot_total_volume_{w}s']+out[f'perp_total_volume_{w}s']
        numer = out[f'perp_net_volume_{w}s']-out[f'spot_net_volume_{w}s']
        out[f'cross_flow_{w}s'] = np.divide(numer,denom,out=np.zeros(len(grid)),where=denom>0)
    return out


def feature_groups():
    base = list(r.MODELS['spot_pressure'])
    wm = base+['spot_weighted_mid_bp']
    quote = [f'perp_return_{w}s' for w in WINDOWS]+['perp_spread_bp','perp_queue_imbalance',
             'perp_weighted_mid_bp','premium_residual_30s','weighted_premium_residual_30s']
    os = [f'spot_ofi_{w}s' for w in WINDOWS]
    op = [f'perp_ofi_{w}s' for w in WINDOWS]
    flow = [f'{v}_flow_{w}s' for v in ('spot','perp') for w in WINDOWS]+[f'cross_flow_{w}s' for w in WINDOWS]
    pressure = [f'{v}_{side}_pressure_{w}s' for v in ('spot','perp') for side in ('buy','sell') for w in WINDOWS]
    def unique(a): return list(dict.fromkeys(a))
    return {k:unique(v) for k,v in dict(WM=wm,Q=wm+quote,OS=wm+os,OB=wm+os+op,
        FLOW=list(r.MODELS['perp_flow'])+flow,PRESS=list(r.MODELS['perp_flow'])+pressure,
        ALL=wm+quote+os+op+flow+pressure+[f'spot_return_{w}s' for w in WINDOWS]).items()}


def benchmark_rolling(n=1_000_000,repeats=3):
    """Synthetic equivalent-work benchmark; no claims from library names."""
    import polars as pl
    x=np.random.default_rng(20261203).normal(size=n)
    timings={'numpy':[],'polars':[]}
    for _ in range(repeats):
        began=time.perf_counter();numpy_results=[rolling(x,w) for w in WINDOWS]
        timings['numpy'].append(time.perf_counter()-began)
        series=pl.Series(x)
        began=time.perf_counter();polars_results=[series.rolling_sum(window_size=w,min_samples=w).to_numpy() for w in WINDOWS]
        timings['polars'].append(time.perf_counter()-began)
        for a,b in zip(numpy_results,polars_results):
            np.testing.assert_allclose(a,b,atol=1e-9,rtol=1e-7,equal_nan=True)
    return dict(kind='SYNTHETIC equivalent rolling-sum benchmark',n=n,windows=list(WINDOWS),
                timings_seconds=timings,median_seconds={k:float(np.median(v)) for k,v in timings.items()},
                scope='Rolling arithmetic only; not an end-to-end collector/feature-pipeline speed claim')


def prepare(root, output, chunk_seconds=1800):
    root,output = Path(root).resolve(),Path(output)
    if output.exists():
        raise FileExistsError('Preserve earlier E008 preparation')
    began = time.perf_counter()
    plan,base,manifest,_ = old.load_bound_inputs(root,validate_raw=True)
    parts = live.load(Path(manifest['audit_directory'])/'input_manifest.json')
    seen = {f.name:{} for f in (c.BYBIT_FEEDS[1],c.BYBIT_FEEDS[3])}
    chunks,reads = [],set()
    for number,start in enumerate(range(plan.start_us,plan.development_end_us,chunk_seconds*r.SECOND),1):
        stop = min(plan.development_end_us,start+chunk_seconds*r.SECOND)
        low = max(plan.start_us,start-35*r.SECOND)
        streams = {}
        for feed in c.BYBIT_FEEDS:
            rows = []
            for item in parts[feed.name]:
                if item['min_us'] >= stop or item['max_us'] < low:
                    continue
                path = live.inside(root,item['path'])
                table = q.guarded_read(path,plan.development_end_us,expected=item)
                table = table.filter(pc.and_(pc.greater_equal(table['ts_local'],low),pc.less(table['ts_local'],stop)))
                rows.extend(table.to_pylist())
                reads.add(item['path'])
            if feed.name in seen:
                kept=[]
                for row in sorted(rows,key=lambda z:z['ts_local']):
                    ident=row.get('agg_id',row.get('trade_id'))
                    signature=(row['qty'],row['is_buyer_maker'],row['price'],row.get('is_block_trade',False))
                    prior=seen[feed.name].get(ident)
                    if prior is not None and prior[1]!=signature:
                        raise ValueError('Conflicting global duplicate trade')
                    if prior is None:
                        seen[feed.name][ident]=(row['ts_local'],signature)
                        prior=seen[feed.name][ident]
                    if prior[0]==row['ts_local']:
                        kept.append(row)
                rows=kept
            streams[feed.name]=rows
        grid=np.arange(low,stop,r.SECOND,dtype=np.int64)
        values=features(streams,grid)
        use=grid>=start
        chunks.append(pa.table({k:v[use] for k,v in values.items()}))
        if number%8==0:
            print('Prepared E008 development chunks',number,flush=True)
    derived=pa.concat_tables(chunks)
    if not np.array_equal(base['ts_local'].to_numpy(),derived['ts_local'].to_numpy()):
        raise ValueError('Changed original time grid')
    eligible=base['eligible'].to_numpy()
    for name in r.MODELS['perp_flow']:
        if not np.allclose(base[name].to_numpy()[eligible],derived[name].to_numpy()[eligible],rtol=1e-8,atol=1e-7):
            raise ValueError('Existing feature not reproduced: '+name)
    # Keep exact original features/targets; add only new fields.
    table=base
    for name in derived.column_names:
        if name not in table.column_names:
            table=table.append_column(name,derived[name])
    all_features=set(sum(feature_groups().values(),[]))
    finite=np.isfinite(np.column_stack([table[f].to_numpy() for f in all_features])).all(axis=1)
    seq_ok=np.isfinite(np.column_stack([table[f].to_numpy() for f in SEQUENCE_FIELDS])).all(axis=1)
    # Every model uses the same stricter cohort, including sequence/delay diagnostics.
    finite &= r.trailing_all(seq_ok,29)
    finite &= np.isfinite(np.column_stack([lag(table[f].to_numpy(),2) for f in all_features])).all(axis=1)
    common=eligible&finite
    table=table.append_column('e008_eligible',pa.array(common))
    if np.any(table['ts_local'].to_numpy()[common]+30*r.SECOND>=plan.development_end_us):
        raise PermissionError('Target touches holdout')
    output.mkdir(parents=True)
    pq.write_table(table,output/'features.parquet',compression='zstd')
    report=dict(kind='REAL DEVELOPMENT FEATURE PREPARATION; no models fitted',
        plan_sha256=q.PLAN_SHA,original_prepared_sha256=old.PREPARED_SHA,
        features_sha256=q.digest(output/'features.parquet'),source_sha256=q.digest(Path(__file__)),
        original_eligible=int(eligible.sum()),common_eligible=int(common.sum()),
        additional_exclusions=int((eligible&~common).sum()),columns=table.column_names,
        feature_groups=feature_groups(),sequence_fields=list(SEQUENCE_FIELDS),
        raw_files_read=sorted(reads),holdout_value_reads=0,new_collection_reads=0,
        elapsed_seconds=time.perf_counter()-began)
    r.save_json(output/'prepared.json',report)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',default='.')
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    result=prepare(args.root,args.output)
    print({k:result[k] for k in ('original_eligible','common_eligible','additional_exclusions','elapsed_seconds')})
