"""Pure E011 feature arithmetic. Tests use invented quotes/books/trades only."""
from __future__ import annotations
import json
import numpy as np
import pyarrow as pa
import depth_protocol as p
import microstructure_data as md
import newvenue_data as old
import research as r


def selected_indices(times, source, valid, grid, max_age, signatures=None):
    """Last *observed* state; never skip a bad update or look into the future."""
    times=np.asarray(times,np.int64);source=np.asarray(source,float);valid=np.asarray(valid,bool).copy()
    grid=np.asarray(grid,np.int64)
    if not len(times):return np.full(len(grid),-1,dtype=int)
    if np.any(np.diff(times)<0):raise ValueError('Unsorted input')
    known=np.isfinite(source);valid &= ~known | ((times-source<=max_age)&(times-source>=-p.SECOND))
    starts=np.r_[0,np.flatnonzero(np.diff(times)!=0)+1];ends=np.r_[starts[1:]-1,len(times)-1]
    if signatures is not None:
        for a,b in zip(starts,ends):
            if a!=b and any(signatures[j]!=signatures[a] for j in range(a+1,b+1)):
                valid[a:b+1]=False
    grouped=np.logical_and.reduceat(valid,starts);unique=times[ends]
    ix=np.searchsorted(unique,grid,side='right')-1;safe=np.maximum(ix,0);rows=ends[safe]
    good=(ix>=0)&grouped[safe]&(grid-times[rows]<=max_age)
    good &= ~np.isfinite(source[rows]) | ((grid-source[rows]<=max_age)&(grid-source[rows]>=-p.SECOND))
    return np.where(good,rows,-1)


def depth_vector(bids, asks):
    """Top-20 aggregate quantities; no order/cancellation/fill inference."""
    b=np.asarray(bids,dtype=float);a=np.asarray(asks,dtype=float)
    if b.ndim!=2 or a.ndim!=2 or b.shape[1]!=2 or a.shape[1]!=2 or min(len(a),len(b))<20:
        raise ValueError('Need twenty observed price levels on each side')
    if not np.isfinite(b).all() or not np.isfinite(a).all() or np.any(b<=0) or np.any(a<=0):
        raise ValueError('Invalid depth values')
    if np.any(np.diff(b[:,0])>=0) or np.any(np.diff(a[:,0])<=0) or b[0,0]>=a[0,0]:
        raise ValueError('Crossed, duplicate or unordered depth')
    b=b[:20];a=a[:20];bv=b[:,1].sum();av=a[:,1].sum();mid=(b[0,0]+a[0,0])/2
    imbalance=[(b[:k,1].sum()-a[:k,1].sum())/(b[:k,1].sum()+a[:k,1].sum()) for k in (5,10,20)]
    return np.array([*imbalance,b[:5,1].sum()/bv,a[:5,1].sum()/av,
        1e4*(b[0,0]-b[-1,0])/mid,1e4*(a[-1,0]-a[0,0])/mid,np.log(bv+av),bv,av])


def depth_grid(table, feed, grid):
    """Sample saved, collector-reconstructed state at fixed receipt-time ticks."""
    t=table['receipt_us'].to_numpy();order=np.argsort(t,kind='stable');table=table.take(pa.array(order));t=t[order]
    source=table['source_us'].to_numpy();valid=table['valid'].to_numpy().copy()
    payload=table['payload'].to_pylist();books=table['book'].to_pylist();connections=table['connection'].to_pylist()
    sequence=table['sequence'].to_pylist();flags=table['flags'].to_pylist()
    valid &= np.array([not any(s in f for s in ('storage_backpressure','clock_discontinuity','connection_gap')) for f in flags])
    signatures=[(connections[i],books[i] if feed=='perp_depth' else payload[i],source[i] if np.isfinite(source[i]) else None) for i in range(len(t))]
    previous={}
    for i,(conn,seq) in enumerate(zip(connections,sequence)):
        try:seq=int(seq)
        except (ValueError,TypeError):valid[i]=False;continue
        if conn in previous and seq<previous[conn] and (feed=='spot_depth' or table['event_type'][i].as_py()!='snapshot'):valid[i]=False
        previous[conn]=seq
    ix=selected_indices(t,source,valid,grid,500_000,signatures)
    out=np.full((len(grid),10),np.nan)
    for row in np.unique(ix[ix>=0]):
        raw=json.loads(payload[row])
        try:
            if feed=='spot_depth':
                if raw['stream']!='btcusdt@depth20@100ms':raise ValueError('Wrong spot depth stream')
                raw=raw['data']
                if str(raw['lastUpdateId'])!=sequence[row]:raise ValueError('Depth sequence mismatch')
                b,a=raw['bids'],raw['asks']
            elif feed=='perp_depth':
                if raw['topic']!='orderbook.50.BTCUSDT' or raw['data']['s']!='BTCUSDT':
                    raise ValueError('Wrong perpetual depth identity')
                if raw['type'] not in ('snapshot','delta') or str(raw['data']['u'])!=sequence[row]:
                    raise ValueError('Wrong book event/sequence')
                saved=json.loads(books[row]);b,a=saved['bids'],saved['asks']
            else:raise ValueError('Unregistered depth source')
            out[ix==row]=depth_vector(b,a)
        except (KeyError,TypeError,ValueError,OverflowError):
            # A malformed selected state is excluded, never replaced with an older book.
            out[ix==row]=np.nan
    return out


def depth_history(values, venue):
    """Quarter-second observed changes, not exact order flow or cancellations.

    Late-minus-early pressure distinguishes paths with the same endpoint.
    All rolling windows are backward looking and invalidate on any missing tick.
    """
    values=np.asarray(values,float);imb=values[:,2];bid=values[:,8];ask=values[:,9]
    pb=md.lag(bid,1);pa_=md.lag(ask,1);den=pb+pa_
    signed=((bid-pb)-(ask-pa_))/den
    gross=(np.abs(bid-pb)+np.abs(ask-pa_))/den
    result={f'{venue}_depth_{field}':values[:,i] for i,field in enumerate(p.DEPTH_FIELDS)}
    for seconds in p.WINDOWS:
        n=seconds*4;half=n//2
        z={'imb_change':imb-md.lag(imb,n),'mean_imb':md.rolling(imb,n)/n,
           'signed_depth_change':md.rolling(signed,n),'gross_depth_change':md.rolling(gross,n),
           'late_minus_early_change':md.rolling(signed,half)-md.lag(md.rolling(signed,half),half)}
        result.update({f'{venue}_history_{name}_{seconds}s':v for name,v in z.items()})
    return result


def eth_quote(table, feed, grid):
    values=[];good=[]
    for row in table.to_pylist():
        raw=json.loads(row['payload']);valid=row['valid']
        try:
            if feed=='eth_spot_quote':
                if raw['stream']!='ethusdt@bookTicker':raise ValueError('Wrong ETH quote stream')
                raw=raw['data']
                if raw['s']!='ETHUSDT':raise ValueError('Wrong ETH spot identity')
                x=[raw[k] for k in ('b','a','B','A')]
            else:
                if raw['topic']!='orderbook.1.ETHUSDT' or raw['data']['s']!='ETHUSDT' or raw['type']!='snapshot':
                    raise ValueError('Wrong ETH perpetual identity')
                b,a=raw['data']['b'],raw['data']['a']
                if len(b)!=1 or len(a)!=1:raise ValueError('Unexpected ETH level one')
                x=[b[0][0],a[0][0],b[0][1],a[0][1]]
            values.append([float(v) for v in x]);good.append(valid)
        except (ValueError,TypeError,KeyError,IndexError):
            values.append([np.nan]*4);good.append(False)
    return old.quote_sample(table['receipt_us'].to_numpy(),np.asarray(values).reshape(-1,4),good,table['source_us'].to_numpy(),grid)


def eth_trades(table, feed, grid):
    rows=[];bad=[];previous_id=None;previous_receipt=None
    table=table.sort_by([('receipt_us','ascending')])
    for row in table.to_pylist():
        t=row['receipt_us'];raw=json.loads(row['payload'])
        if not row['valid']:bad.append(t);continue
        if row['source_us'] is None or not -p.SECOND<=t-row['source_us']<=2*p.SECOND:bad.append(t)
        try:
            if feed=='eth_spot_trade':
                if raw['stream']!='ethusdt@aggTrade':raise ValueError('Wrong ETH trade stream')
                raw=raw['data']
                if raw['s']!='ETHUSDT' or raw.get('e')!='aggTrade' or type(raw['m']) is not bool:
                    raise ValueError('Wrong ETH aggregate trade')
                ident=int(raw['a']);gap=max(0,ident-previous_id-1) if previous_id is not None else 0
                older=previous_id is not None and ident<previous_id
                if gap and previous_receipt is not None:bad.extend(range(previous_receipt,t+p.SECOND,p.SECOND))
                rows.append(dict(ts_local=t,ts_exchange=int(raw['T'])*1000,agg_id=ident,
                    qty=float(raw['q']),price=float(raw['p']),is_buyer_maker=raw['m'],
                    id_status='older' if older else 'forward',missing_agg_ids=gap))
                previous_id=max(ident,previous_id or ident);previous_receipt=t
            else:
                if raw['topic']!='publicTrade.ETHUSDT' or not raw['data']:raise ValueError('Wrong ETH trade stream')
                for trade in raw['data']:
                    if trade['s']!='ETHUSDT' or trade['S'] not in ('Buy','Sell') or not trade['i']:
                        raise ValueError('Wrong ETH perpetual trade')
                    rows.append(dict(ts_local=t,ts_exchange=int(trade['T'])*1000,trade_id=str(trade['i']),
                        qty=float(trade['v']),price=float(trade['p']),is_buyer_maker=trade['S']=='Sell',
                        id_status='forward',is_block_trade=bool(trade.get('BT',False))))
        except (KeyError,ValueError,TypeError,OverflowError):bad.append(t)
    if not rows:return {w:np.full(len(grid),np.nan) for w in (5,30)},np.zeros(len(grid),bool)
    flows,quality=old.trade_flows(pa.Table.from_pylist(rows),grid)
    quality &= ~old.bad_bins(bad,grid)
    return flows,quality


def assemble(quotes,flows,depth,quality,spot_target_quality,grid):
    """One shared cohort and unchanged 5s/30s signed midpoint-return targets."""
    out={'ts_local':np.asarray(grid,np.int64)}
    for name,values in quotes.items():out.update(old.quote_features(values,name))
    for name,values in flows.items():
        out.update({f'{name}_flow_{w}s':v for w,v in values.items()})
    premium=1e4*(np.log(out['perp_mid'])-np.log(out['spot_mid']))
    out['premium_residual_30s']=premium-md.rolling(md.lag(premium,1),30)/30
    out['weighted_premium_residual_30s']=out['premium_residual_30s']+out['perp_weighted_mid_bp']-out['spot_weighted_mid_bp']
    common=np.asarray(quality,bool).copy()
    for venue,values in depth.items():
        # quarter grid starts at the same whole-second time as the prediction grid.
        history=depth_history(values,venue)
        out.update({k:v[::4] for k,v in history.items()})
        dense=np.isfinite(values).all(axis=1)
        common &= r.trailing_all(dense,4)[::4]
    for quote in quotes.values():common &= np.isfinite(quote).all(axis=1)
    feature_good=r.trailing_all(common,p.HISTORY_SECONDS)
    target_good=np.isfinite(quotes['spot']).all(axis=1)&np.asarray(spot_target_quality,bool)
    for h in p.HORIZONS:
        label=np.full(len(grid),np.nan);label[:-h]=1e4*np.log(out['spot_mid'][h:]/out['spot_mid'][:-h])
        good=np.zeros(len(grid),bool);good[:-h]=r.trailing_all(target_good,h+1)[h:]
        label[~good]=np.nan;out[f'y_{h}s']=label
    fields=set(f for _,ff in p.models().values() for f in ff)
    finite=np.isfinite(np.column_stack([out[f] for f in sorted(fields)])).all(axis=1)
    out['eligible']=feature_good & finite & np.isfinite(out['y_5s']) & np.isfinite(out['y_30s'])
    return pa.table(out)
