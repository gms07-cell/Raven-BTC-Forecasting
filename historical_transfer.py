"""E013: registered historical feature/training transfer; development only.

Frozen earlier modules are read-only dependencies. No collector or holdout reader.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import calibration_extension as cal
import extension_data as ed
import extension_research as er
import forecast_extension as fe
import historical_data as hd
import live_quality as q
import live_research as live
import research as r

CANDIDATES = tuple('LOCAL_'+m for m in 'SAFL') + tuple(f'{p}_{m}' for p in ('HIST48','HISTNEW','MIX') for m in 'SA')
CONTROLS = ('zero','H2','H3','T_spot')
SOURCE = ('historical_transfer.py','historical_transfer_data.py','tests/test_historical_transfer.py')
SEED = 20261206

def utc(): return datetime.now(timezone.utc).isoformat()
def read(p): return json.loads(Path(p).read_text())
def exclusive(p, value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f: json.dump(value,f,indent=2,allow_nan=False)
def require(p,sha): live.require_hash(Path(p),sha)
def pairs(h):
    champion='T_spot' if h==5 else 'H3'
    result=[(m,ref) for m in CANDIDATES for ref in (champion,'zero')]
    result += [('LOCAL_'+m,'H2') for m in 'SAFL']
    result += [('LOCAL_A','LOCAL_S'),('LOCAL_F','LOCAL_A'),('LOCAL_L','LOCAL_F')]
    result += [(a+'_'+m,b+'_'+m) for a,b in [('HIST48','LOCAL'),('HISTNEW','HIST48'),('MIX','LOCAL')] for m in 'SA']
    assert len(result)==33 and len(set(result))==33
    return result

def raw_live(table):
    col=lambda n:table[n].to_numpy()
    raw=dict(depth=col('spot_bid_qty')+col('spot_ask_qty'),
             spread=col('spot_spread_bp'),queue=col('spot_queue_imbalance'))
    for venue in ('spot','perp'):
        raw[venue+'_return']=np.column_stack([col(f'{venue}_return_{h}s') for h in (5,30)])
        for key,field in [('flow','flow'),('signed','net_volume'),('total','total_volume')]:
            raw[venue+'_'+key]=np.column_stack([col(f'{venue}_{field}_{h}s') for h in (5,30)])
    return raw

def partition(ts, start, end):
    ts=np.asarray(ts)
    return ts+30*r.SECOND<start,(ts>=start)&(ts<end)

def load_live(root,release):
    require(root/'.runtime/research-plan.json',q.PLAN_SHA)
    plan=r.read_plan(root/'.runtime/research-plan.json')
    if plan.synthetic: raise ValueError('Real runner refuses fixture plan')
    path=root/'.runtime/E008-prepared/features.parquet'
    require(path,release['inputs'][str(path.relative_to(root))])
    table=q.guarded_read(path,plan.development_end_us)
    ts=table['ts_local'].to_numpy()
    if not np.array_equal(ts,np.arange(plan.start_us,plan.development_end_us,r.SECOND)):
        raise ValueError('Changed complete development grid')
    mask=table['eligible'].to_numpy() & table['e008_eligible'].to_numpy()
    if np.any(ts[mask]+30*r.SECOND>=plan.development_end_us): raise PermissionError('Target reaches holdout')
    raw=raw_live(table)
    for m in 'SAFL':
        x,_=er.feature_matrix(raw,1e-12,m)
        if not np.isfinite(x[mask]).all(): raise ValueError('Feature missing on frozen common cohort')
    return plan,table,raw,mask

def historical_inputs(root):
    """Bind existing prepared arrays through original report -> quality hashes."""
    inputs={};dates=[]
    for phase,folder,expected in [
      ('development','extension-development-20261202T025832Z','e827bd15309f33b3f263c865043c1a51e60970d093893779bee29c3f76bef0f4'),
      ('replication','extension-replication-20261202T031341Z','6539680d21ca1d187f5f97bdca99d138805a5845b8a65fe002ea0b56da7c91a9')]:
        report_path=root/'.runtime'/folder/'report.json';require(report_path,expected);report=read(report_path)
        quality=root/'data/historical_extension'/f'{phase}-quality-report.json'
        require(quality,report['data_quality_sha256'])
        for name,sha in report['code_sha256'].items():require(root/name,sha);inputs[name]=sha
        for a in read(quality):
            day=a['date'];ed.date_bounds(day)
            path=root/'data/historical_extension/prepared'/f'{day}.npz'
            require(path,a['prepared_sha256']);inputs[str(path.relative_to(root))]=a['prepared_sha256'];dates.append(day)
        inputs[str(report_path.relative_to(root))]=expected
        inputs[str(quality.relative_to(root))]=report['data_quality_sha256']
    if dates!=list(ed.DATES):raise ValueError('Historical date list changed')
    return inputs,dates

def release(root):
    root=Path(root).resolve();w=root/'.runtime/E013-work'
    require(root/'.runtime/research-plan.json',q.PLAN_SHA)
    protocol=read(w/'protocol.json');require(w/'protocol-entry.md',protocol['entry_sha256'])
    protected=read(w/'protected.json')
    for name,sha in protected.items():
        # The main thread may append the readable document independently.
        if name!='Raven_Model_Research_Record.docx':require(root/name,sha)
    pub=read(w/'source-publication.json')
    if not pub.get('remote_verified'):raise ValueError('Source must be published before fitting')
    for name in SOURCE:require(root/name,pub['sources'][name])
    inputs,dates=historical_inputs(root)
    inputs.update({n:s for n,s in protected.items() if n!='Raven_Model_Research_Record.docx'})
    inputs.update({str((w/n).relative_to(root)):q.digest(w/n) for n in ('protocol.json','protocol-entry.md','archive-availability.json')})
    availability=read(w/'archive-availability.json')
    expected={(d,v,k) for d in protocol['new_dates'] for v in ('binance','bybit') for k in ('quotes','trades')}
    if {(a['day'],a['venue'],a['kind']) for a in availability}!=expected or len(availability)!=44:
        raise ValueError('Incomplete archive availability review')
    complete=[d for d in protocol['new_dates'] if all(a['status'] in ('200','302') for a in availability if a['day']==d)]
    new_dates=[]
    if len(complete)>=6:
        preparation=root/'data/historical_transfer/preparation.json'
        new=read(preparation)
        if [x['day'] for x in new]!=complete:raise ValueError('New preparation/date mismatch')
        inputs[str(preparation.relative_to(root))]=q.digest(preparation)
        for a in new:
            import historical_transfer_data as td
            td.bounds(a['day']);require(root/'historical_transfer_data.py',a['source_sha256'])
            path=root/'data/historical_transfer/prepared'/(a['day']+'.npz');require(path,a['prepared_sha256'])
            inputs[str(path.relative_to(root))]=a['prepared_sha256']
            for record in a['sources']:
                path=root/'data/historical_transfer/raw'/f"{a['day']}-{record['venue']}-{record['kind']}.csv.gz"
                require(path,record['sha256']);inputs[str(path.relative_to(root))]=record['sha256']
        new_dates=complete
    result=dict(experiment='E013',created_utc=utc(),source_commit=pub['commit'],source_sha256=pub['sources'],inputs=inputs,
                historical_dates=dates,new_dates=new_dates,available_new_days=complete,unavailable_candidates=[] if new_dates else [m for m in CANDIDATES if m.startswith(('HISTNEW','MIX'))],
                unavailable_reason=None if new_dates else 'Fewer than six complete matched new days available; no substitution',
                prior_evaluated=350,registered_comparisons=66,protected=protected,
                versions={n:__import__('importlib.metadata',fromlist=['version']).version(n) for n in ('numpy','pyarrow','scikit-learn','scipy','joblib')})
    exclusive(root/'.runtime/E013-release.json',result)
    return result

def historical_training(root,release,new=False):
    raws,targets,masks,counts=[],{h:[] for h in (5,30)},[],[]
    keep=('depth','spot_return','perp_return','spread','queue','spot_flow','spot_total','spot_signed')
    for day in release['new_dates'] if new else release['historical_dates']:
        path=root/('data/historical_transfer/prepared' if new else 'data/historical_extension/prepared')/f'{day}.npz'
        require(path,release['inputs'][str(path.relative_to(root))])
        with np.load(path,allow_pickle=False) as f: data={k:f[k] for k in f.files}
        import historical_transfer_data as td
        lo,hi=td.bounds(day) if new else ed.date_bounds(day)
        if not np.array_equal(data['grid'],np.arange(lo,hi,r.SECOND)):raise ValueError('Historical grid changed')
        raw,ys,_,valid=er.raw_features(data)
        if not valid.any():raise ValueError('Historical day has no eligible rows')
        raws.append({k:raw[k][valid] for k in keep});masks.append(np.ones(int(valid.sum()),dtype=bool))
        for h in (5,30):targets[h].append(ys['spot',h][valid])
        counts.append(dict(day=day,eligible_seconds=int(valid.sum())))
        print('Historical training input',day,int(valid.sum()),flush=True)
    return raws,targets,masks,counts

def score(y,p):
    e=y-p;var=float(np.var(p));direction={}
    for label,mask in [('all',np.ones(len(y),bool)),('abs_gt_0.5bp',abs(y)>.5)]:
        direction[label]=dict(n=int(mask.sum()),accuracy=float(np.mean(np.sign(y[mask])==np.sign(p[mask]))) if mask.any() else None)
    return dict(n=len(y),rmse_bp=float(np.sqrt(np.mean(e*e))),mae_bp=float(np.mean(abs(e))),
                bias_bp=float(np.mean(p-y)),prediction_std_bp=float(np.std(p)),
                calibration_slope=float(np.mean((p-p.mean())*(y-y.mean()))/var) if var>1e-18 else None,direction=direction)

def bootstrap(ts,fold,gain,draws=10000):
    boundary=np.r_[True,(np.diff(ts)!=r.SECOND)|(np.diff(fold)!=0)|(ts[1:]//(300*r.SECOND)!=ts[:-1]//(300*r.SECOND))]
    labels=fold[boundary];block=np.cumsum(boundary)-1;total=np.bincount(block,weights=gain);size=np.bincount(block)
    rng=np.random.default_rng(SEED);sims=[]
    for start in range(0,draws,100):
        n=min(100,draws-start);v=np.zeros(n);count=np.zeros(n)
        for f in (1,2,3):
            ix=np.flatnonzero(labels==f)
            if not len(ix):raise ValueError('Missing fold')
            selection=ix[rng.integers(0,len(ix),(n,len(ix)))];v+=total[selection].sum(1);count+=size[selection].sum(1)
        sims.extend(v/count)
    sims=np.asarray(sims);observed=float(np.mean(gain))
    return dict(blocks=len(total),p=float((1+sum(sims-observed>=observed))/(draws+1)),ci95=np.quantile(sims,[.025,.975]).tolist())

def summarise(rows,draws=10000):
    scores=[];comparisons=[]
    for h in (5,30):
        for name in CONTROLS+CANDIDATES:
            if (h,name) not in rows:continue
            a=rows[h,name];y=a['actual_bp'];p=a['prediction_bp'];fold=a['fold'];ts=a['ts_local']
            for label,m in [('pooled',np.ones(len(y),bool))]+[(f'fold{f}',fold==f) for f in (1,2,3)]+[(f'day{d}',ts//(86400*r.SECOND)==d) for d in np.unique(ts//(86400*r.SECOND))]:
                if m.any():scores.append(dict(horizon=h,model=name,group=label,**score(y[m],p[m])))
            mse=[np.mean((y[fold==f]-p[fold==f])**2) for f in (1,2,3)]
            scores.append(dict(horizon=h,model=name,group='equal_fold',rmse_bp=float(np.sqrt(np.mean(mse))),mae_bp=float(np.mean([np.mean(abs(y[fold==f]-p[fold==f])) for f in (1,2,3)]))))
        for name,ref in pairs(h):
            row=dict(horizon=h,candidate=name,reference=ref)
            if (h,name) not in rows or (h,ref) not in rows:
                comparisons.append(dict(**row,evaluated=False,p=1.,reason='Registered archive availability gate not met'));continue
            a,b=rows[h,name],rows[h,ref]
            for key in ('ts_local','fold','actual_bp','tail'):
                if not np.array_equal(a[key],b[key]):raise ValueError('Unmatched comparison')
            y=a['actual_bp'];p=a['prediction_bp'];pr=b['prediction_bp'];fold=a['fold'];ts=a['ts_local'];gain=(y-pr)**2-(y-p)**2
            spaced=ts//r.SECOND%30==0;non_tail=~a['tail']
            if not spaced.any() or not non_tail.any():raise ValueError('Missing fixed diagnostic cohort')
            fg=[float(gain[fold==f].mean()) for f in (1,2,3)]
            comparisons.append(dict(**row,evaluated=True,n=len(y),rmse_reduction_percent=float(100*(1-np.sqrt(np.mean((y-p)**2)/np.mean((y-pr)**2)))),
                mse_gain=float(gain.mean()),fold_mse_gains=fg,equal_fold_mse_gain=float(np.mean(fg)),
                mae_change_bp=float(np.mean(abs(y-p))-np.mean(abs(y-pr))),spaced_mse_gain=float(gain[spaced].mean()),non_tail_mse_gain=float(gain[non_tail].mean()),
                **bootstrap(ts,fold,gain,draws)))
    evaluated=sum(x['evaluated'] for x in comparisons);running=0.
    for rank,i in enumerate(np.argsort([c['p'] for c in comparisons])):
        c=comparisons[i];running=max(running,(66-rank)*c['p']);c['holm_p']=min(1.,running);c['history_bonferroni_p']=min(1.,(350+evaluated)*c['p'])
    shortlist=[]
    for h in (5,30):
        for name in CANDIDATES:
            against={c['reference']:c for c in comparisons if c['horizon']==h and c['candidate']==name}
            c=against['T_spot' if h==5 else 'H3'];z=against['zero']
            passed=c['evaluated'] and z['evaluated'] and c['mse_gain']>0 and z['mse_gain']>0 and min(c['fold_mse_gains'])>0 and c['mae_change_bp']<=0 and c['spaced_mse_gain']>0 and c['non_tail_mse_gain']>0 and c['holm_p']<.05 and z['holm_p']<.05 and c['blocks']>=30
            c['qualifies_for_followup']=bool(passed)
            if passed:shortlist.append(dict(horizon=h,model=name))
    return dict(scores=scores,contrasts=comparisons,shortlist=shortlist,evaluated_comparisons=evaluated,cumulative_evaluated=350+evaluated,unavailable_comparisons=66-evaluated)

def run(root):
    root=Path(root).resolve();release_path=root/'.runtime/E013-release.json';rel=read(release_path)
    for name,sha in {**rel['inputs'],**rel['source_sha256']}.items():require(root/name,sha)
    plan,table,raw,mask=load_live(root,rel)
    attempt=root/'.runtime/live-extension-E013-attempt.json';out=root/'.runtime/E013-results'
    if out.exists():raise FileExistsError('Preserve existing output')
    exclusive(attempt,dict(status='RUNNING',started_utc=utc(),release_sha256=q.digest(release_path)))
    out.mkdir();(out/'models').mkdir()
    try:
        ts=table['ts_local'].to_numpy();bounds=[plan.start_us+len(ts)*k//6*r.SECOND for k in (3,4,5,6)]
        rows={};fits=[];coverage=[];hist={}
        hr,hy,hm,counts=historical_training(root,rel)
        for h in (5,30):
            for m in 'SA':
                model=er.fit_model(m,hr,hm,hy[h]);hist[h,m]=model
                fits.append(dict(model='HIST48_'+m,horizon=h,training_n=sum(len(y) for y in hy[h]),training_days=48,parameters=model.parameters()))
                r.save_json(out/'fits.json',fits)
                print('Fitted HIST48',m,h,flush=True)
        if rel['new_dates']:
            nr,ny,nm,new_counts=historical_training(root,rel,new=True)
            hr+=nr;hm+=nm;counts+=new_counts
            for h in (5,30):hy[h]+=ny[h]
            del nr,ny,nm
            for h in (5,30):
                for m in 'SA':
                    model=er.fit_model(m,hr,hm,hy[h]);hist[h,'NEW_'+m]=model
                    fits.append(dict(model='HISTNEW_'+m,horizon=h,training_n=sum(len(y) for y in hy[h]),training_days=len(counts),parameters=model.parameters()))
                    r.save_json(out/'fits.json',fits)
                    print('Fitted HISTNEW',m,h,flush=True)
        del hr,hy,hm
        import joblib
        for f,(start,end) in enumerate(zip(bounds[:-1],bounds[1:]),1):
            tr,va=partition(ts,start,end);tr&=mask;va&=mask
            if tr.sum()<1000 or va.sum()<1000:raise ValueError('Insufficient fixed fold')
            coverage.append(dict(fold=f,start_us=start,end_us=end,training_n=int(tr.sum()),validation_n=int(va.sum()),planned_n=int((end-start)//r.SECOND)))
            for h in (5,30):
                y=table[f'y_{h}s'].to_numpy();tail=abs(y[va])>np.quantile(abs(y[tr]),.99);pred={'zero':np.zeros(int(va.sum()))}
                for name,fields in [('H2',r.MODELS['spot_pressure']),('H3',r.MODELS['perp_flow']),('T_spot',r.MODELS['spot_pressure'])]:
                    x=np.column_stack([table[n].to_numpy() for n in fields]);model=cal.fit_tree(x[tr],y[tr]) if name=='T_spot' else r.fit_ridge(x[tr],y[tr])
                    pred[name]=cal.predict_tree(model,x[va]) if name=='T_spot' else model.predict(x[va])
                    meta=dict(model=name,horizon=h,fold=f,training_n=int(tr.sum()),fields=list(fields))
                    if name=='T_spot':
                        artifact=out/'models'/f'{name}-{h}-{f}.joblib';joblib.dump(model,artifact);meta.update(artifact=str(artifact.relative_to(root)),sha256=q.digest(artifact),tree_settings=cal.TREE)
                    else:meta['parameters']=fe.serialise(model)
                    fits.append(meta)
                for m in 'SAFL':
                    model=er.fit_model(m,[raw],[tr],[y]);pred['LOCAL_'+m]=model.predict(raw,va)
                    fits.append(dict(model='LOCAL_'+m,horizon=h,fold=f,training_n=int(tr.sum()),parameters=model.parameters()))
                for m in 'SA':
                    pred['HIST48_'+m]=hist[h,m].predict(raw,va)
                    if rel['new_dates']:
                        pred['HISTNEW_'+m]=hist[h,'NEW_'+m].predict(raw,va)
                        pred['MIX_'+m]=.5*pred['HISTNEW_'+m]+.5*pred['LOCAL_'+m]
                for name,p in pred.items():
                    if not np.isfinite(p).all():raise ValueError('Nonfinite forecast')
                    part=dict(ts_local=ts[va],fold=np.full(int(va.sum()),f),actual_bp=y[va],prediction_bp=p,tail=tail)
                    rows.setdefault((h,name),[]).append(part)
            r.save_json(out/'fits.json',fits)
            print('Completed fixed December fold',f,flush=True)
        rows={key:{col:np.concatenate([p[col] for p in parts]) for col in parts[0]} for key,parts in rows.items()}
        tables=[pa.table(dict(**a,horizon=np.full(len(a['ts_local']),h),model=[m]*len(a['ts_local']))) for (h,m),a in rows.items()]
        pq.write_table(pa.concat_tables(tables),out/'predictions.parquet',compression='zstd')
        r.save_json(out/'fits.json',fits)
        result=dict(experiment='E013',created_utc=utc(),release_sha256=q.digest(release_path),holdout_value_reads=0,new_live_feed_value_reads=0,
                    coverage=coverage,historical_counts=counts,source_commit=rel['source_commit'],source_sha256=rel['source_sha256'],
                    common_eligible=int(mask.sum()),original_eligible=int(table['eligible'].to_numpy().sum()),fits=len(fits),
                    predictions_sha256=q.digest(out/'predictions.parquet'),fits_sha256=q.digest(out/'fits.json'),
                    unavailable_reason=rel['unavailable_reason'],**summarise(rows))
        r.save_json(out/'report.json',result)
        r.save_json(attempt,dict(status='COMPLETE',completed_utc=utc(),report_sha256=q.digest(out/'report.json'),release_sha256=q.digest(release_path)))
        return result
    except BaseException as e:
        r.save_json(attempt,dict(status='FAILED',failed_utc=utc(),error=repr(e),release_sha256=q.digest(release_path)));raise

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['release','run']);parser.add_argument('--root',default='.')
    a=parser.parse_args();result=release(a.root) if a.action=='release' else run(a.root)
    print(json.dumps({k:result[k] for k in ('experiment','evaluated_comparisons','cumulative_evaluated','shortlist') if k in result},indent=2))
