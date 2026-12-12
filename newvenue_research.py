"""E010 fixed forecasting experiment. Freeze first; one exclusive real attempt.

New data is separate from D014. No holdout evaluation or economic calculation.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import importlib.metadata
import json
import pickle
from pathlib import Path
import subprocess
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import research as r
import live_quality as q
import calibration_extension as ce
import microstructure_data as md
import microstructure_models as mm
import newvenue_data as d

SOURCES=('newvenue_data.py','newvenue_research.py','tests/test_newvenue.py')
SEED=20261205


def models():
    cb=d.usd_fields('coinbase');kr=d.usd_fields('kraken');quote=md.feature_groups()['Q']
    return {'H2':('R',list(r.MODELS['spot_pressure'])),
            'H3':('R',list(r.MODELS['perp_flow'])),
            'T_spot':('T',list(r.MODELS['spot_pressure'])),
            'T_Q':('T',quote),'L_Q':('L',quote),
            'R_USD':('R',list(r.MODELS['perp_flow'])+cb+kr),
            'T_CB':('T',quote+cb),'T_KR':('T',quote+kr),
            'T_USD':('T',quote+cb+kr),'L_USD':('L',quote+cb+kr),
            'T_USD_D2':('T',quote+[n+'_d2' for n in cb+kr])}


def pairs(h):
    incumbent='T_spot' if h==5 else 'H3'
    matched=[('T_Q','T_spot'),('H3','H2'),('R_USD','H3'),('T_CB','T_Q'),
             ('T_KR','T_Q'),('T_USD','T_Q'),('L_USD','L_Q'),('L_Q','T_Q'),
             ('T_USD','T_CB'),('T_USD','T_KR'),('T_USD_D2','T_USD')]
    candidates=['T_Q','L_Q','R_USD','T_CB','T_KR','T_USD','L_USD','T_USD_D2']
    return list(dict.fromkeys(matched+[(n,incumbent) for n in candidates]))


def config():
    return dict(experiment='E010',start_us=d.START,end_us=d.END,folds=d.FOLDS,models=models(),
        pairs={str(h):pairs(h) for h in (5,30)},prior_comparisons=273,
        new_comparisons=sum(len(pairs(h)) for h in (5,30)),seed=SEED,bootstrap_draws=10000,
        bootstrap_block_seconds=300,tree=ce.TREE,ridge_strength=.01,lgb=mm.LGB,lgb_rounds=60,
        clipping=[.001,.999],purge_seconds=30,history_seconds=34,minimum_train_rows=5000,
        minimum_validation_rows=1000,selection='per horizon; positive gain, all 3 folds, MAE, tails, spaced, Holm; no 0.1% floor',
        objective='predict BTCUSDT Binance spot midpoint log returns at 5s/30s only',
        tuning_trials=0,old_holdout_readable=False)


def utc():return datetime.now(timezone.utc).isoformat()


def freeze(root,output):
    root=Path(root);output=Path(output)
    if output.exists():raise FileExistsError('Do not overwrite a release')
    if q.digest(root/'.runtime/research-plan.json')!=q.PLAN_SHA:raise ValueError('D014 plan changed')
    audit=json.loads((root/'.runtime/E010-work/metadata-audit.json').read_text())
    if (audit['start_us'],audit['end_us'])!=(d.START,d.END):raise ValueError('Wrong audit window')
    inputs={};excluded=[]
    for feed,parts in audit['inputs'].items():
        inputs[feed]=[]
        for item in parts:
            if item['min_us']<d.START or item['max_us']>=d.END:
                excluded.append(item);continue
            inputs[feed].append({**item,'sha256':q.digest(root/item['path'])})
    intervals=[]
    for x in audit['feeds'].values():
        intervals.extend([[int(a//d.S*d.S),int(b//d.S*d.S+d.S)] for a,b in x['clock_intervals']])
    # Connection evidence is operational metadata only. The audited window has
    # exactly one continuously assigned connection for each of the six feeds.
    if any(x['connections']!=1 for x in audit['feeds'].values()):
        raise ValueError('Connection changes need a recorded review before proceeding')
    payload={'created_utc':utc(),'config':config(),'inputs':inputs,'clock_intervals':sorted(set(map(tuple,intervals))),
        'skipped_boundary_files':excluded,'metadata_audit_sha256':q.digest(root/'.runtime/E010-work/metadata-audit.json'),
        'source_sha256':{p:q.digest(root/p) for p in SOURCES},
        'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
        'protected':json.loads((root/'.runtime/E010-work/protected.json').read_text()),
        'versions':{n:importlib.metadata.version(n) for n in ['numpy','pyarrow','scikit-learn','lightgbm']}}
    q.save(output,payload);return payload


def fit_model(kind,x,y,fields):
    untouched=[i for i,f in enumerate(fields) if f in r.MODELS['perp_flow']]
    clip=mm.Clip.fit(x,untouched);xx=clip.apply(x)
    if kind=='R':return (r.fit_ridge(xx,y,.01),clip)
    if kind=='T':return (ce.fit_tree(xx,y),clip)
    if kind=='L':return mm.fit_lgb(x,y,unclipped=untouched)[0]
    raise ValueError('Unknown family')


def predict(kind,fitted,x):
    if kind=='L':return np.asarray(mm.predict_lgb(fitted,x)[0],dtype=np.float64)
    model,clip=fitted
    return np.asarray(ce.predict_tree(model,clip.apply(x)) if kind=='T' else model.predict(clip.apply(x)),dtype=np.float64)


def scores(y,p,majority):
    z=r.metrics(y,p);z['mae_bp']=float(np.abs(y-p).mean());z['magnitude_rmse_bp']=float(np.sqrt(np.mean((np.abs(y)-np.abs(p))**2)))
    nonzero=y!=0;z['direction_nonzero_n']=int(nonzero.sum())
    z['direction_nonzero_accuracy']=float(np.mean(np.sign(y[nonzero])==np.sign(p[nonzero]))) if nonzero.any() else None
    z['training_majority_direction_accuracy']=float(np.mean(np.sign(y[nonzero])==majority[nonzero])) if nonzero.any() else None
    recalls=[float(np.mean(np.sign(p[y*s>0])==s)) for s in (-1,1) if np.any(y*s>0)]
    z['balanced_direction_accuracy']=float(np.mean(recalls)) if len(recalls)==2 else None
    z['prediction_std_bp']=float(np.std(p));z['actual_std_bp']=float(np.std(y))
    return z


def bootstrap(ts,fold,gain,draws=10000):
    if not len(gain) or np.any(np.diff(ts)<=0):raise ValueError('Unordered/empty paired data')
    boundary=np.r_[True,(np.diff(ts)!=d.S)|(np.diff(fold)!=0)|(ts[1:]//(300*d.S)!=ts[:-1]//(300*d.S))]
    block=np.cumsum(boundary)-1;sums=np.bincount(block,weights=gain);sizes=np.bincount(block)
    rng=np.random.default_rng(SEED);out=[]
    for start in range(0,draws,100):
        ix=rng.integers(0,len(sums),size=(min(100,draws-start),len(sums)))
        out.extend(sums[ix].sum(axis=1)/sizes[ix].sum(axis=1))
    out=np.asarray(out);observed=float(np.mean(gain))
    return {'blocks':len(sums),'mse_gain_ci95':np.quantile(out,[.025,.975]).tolist(),
            'p':float((1+np.sum(out-observed>=observed))/(len(out)+1))}


def compare(ts,fold,y,a,b,tail):
    gain=(y-b)**2-(y-a)**2
    folds=[float(gain[fold==f].mean()) for f in (1,2,3)]
    spaced=(ts//d.S)%30==0;trim=~tail
    result=dict(mse_gain=float(gain.mean()),fold_mse_gains=folds,equal_fold_mse_gain=float(np.mean(folds)),
        rmse_reduction_percent=float(100*(1-np.sqrt(np.mean((y-a)**2)/np.mean((y-b)**2)))),
        mae_change_bp=float(np.mean(np.abs(y-a))-np.mean(np.abs(y-b))),
        spaced_30s_mse_gain=float(gain[spaced].mean()) if spaced.any() else None,
        non_tail_mse_gain=float(gain[trim].mean()) if trim.any() else None)
    result.update(bootstrap(ts,fold,gain));return result


def adjust(rows):
    running=0.
    for rank,index in enumerate(np.argsort([x['p'] for x in rows])):
        row=rows[index];running=max(running,(len(rows)-rank)*row['p'])
        row['holm_p']=min(1.,running);row['bonferroni_all_research']=min(1.,row['p']*(273+len(rows)))
    for row in rows:
        row['supported_on_this_day']=bool(row['mse_gain']>1e-12 and min(row['fold_mse_gains'])>0 and
            row['mae_change_bp']<=0 and (row['spaced_30s_mse_gain'] or 0)>0 and
            (row['non_tail_mse_gain'] or 0)>0 and row['holm_p']<.05 and row['blocks']>=30)
    return rows


def run(root,release_path,output):
    root=Path(root);output=Path(output);release=json.loads(Path(release_path).read_text())
    # JSON normalisation avoids list-versus-tuple mismatches in a saved release.
    if release['config']!=json.loads(json.dumps(config())):raise ValueError('Configuration changed')
    for p,h in {**release['protected'],**release['source_sha256']}.items():
        if q.digest(root/p)!=h:raise ValueError('Frozen source/artifact changed: '+p)
    if q.digest(root/'.runtime/research-plan.json')!=q.PLAN_SHA:raise ValueError('D014 plan changed')
    output.mkdir(exist_ok=False)
    attempt=output/'attempt.json'
    with attempt.open('x') as f:json.dump({'status':'RUNNING','started_utc':utc(),'release_sha256':q.digest(release_path)},f)
    try:
        pa.set_cpu_count(1);pa.set_io_thread_count(1)
        table,prepared=d.prepare(root,release,output/'prepared');e=table['eligible'].to_numpy();t=table['ts_local'].to_numpy()
        values={n:table[n].to_numpy() for n in table.column_names};predictions=[];fits=[];score_rows=[]
        (output/'models').mkdir()
        for fold,(a,b) in enumerate(d.FOLDS,1):
            train=e&(t+30*d.S<a);valid=e&(t>=a)&(t+30*d.S<b)
            if train.sum()<5000 or valid.sum()<1000:raise ValueError('Insufficient registered train/validation support')
            for h in (5,30):
                y=values[f'y_{h}s'];tail=np.abs(y[valid])>np.quantile(np.abs(y[train]),.99)
                majority=np.full(valid.sum(),1 if np.sum(y[train]>0)>=np.sum(y[train]<0) else -1)
                for name,(kind,fields) in {'zero':('Z',[]),**models()}.items():
                    if name=='zero':prediction=np.zeros(valid.sum())
                    else:
                        x=np.column_stack([values[n] for n in fields]);fitted=fit_model(kind,x[train],y[train],fields)
                        path=output/'models'/f'fold{fold}-{h}s-{name}.pkl'
                        with path.open('xb') as f:pickle.dump(fitted,f)
                        prediction=predict(kind,fitted,x[valid])
                        fits.append(dict(fold=fold,horizon_s=h,model=name,features=fields,train_n=int(train.sum()),validation_n=int(valid.sum()),
                            train_last_us=int(t[train][-1]),validation_first_us=int(t[valid][0]),artifact=str(path),sha256=q.digest(path)))
                    n=int(valid.sum());predictions.append(pa.table({'ts_local':t[valid],'fold':np.full(n,fold),
                        'horizon_s':np.full(n,h),'model':[name]*n,'actual_bp':y[valid].astype(float),
                        'prediction_bp':prediction.astype(float),'tail':tail,'majority':majority}))
                    score_rows.append(dict(fold=fold,horizon_s=h,model=name,**scores(y[valid],prediction,majority)))
                q.save(output/f'progress-fold{fold}-{h}s.json',{'saved_fits':fits})
                print('E010 fitted fold/horizon',fold,h,'saved',len(fits),flush=True)
        prediction=pa.concat_tables(predictions);pq.write_table(prediction,output/'predictions.parquet',compression='zstd')
        rows={}
        for h in (5,30):
            for name in ['zero',*models()]:
                z=prediction.filter(pa.compute.and_(pa.compute.equal(prediction['horizon_s'],h),pa.compute.equal(prediction['model'],name)))
                ix=np.argsort(z['ts_local'].to_numpy());z=z.take(pa.array(ix));rows[h,name]={n:z[n].to_numpy() for n in z.column_names if n!='model'}
                score_rows.append(dict(fold='pooled',horizon_s=h,model=name,**scores(rows[h,name]['actual_bp'],rows[h,name]['prediction_bp'],rows[h,name]['majority'])))
        contrasts=[]
        for h in (5,30):
            for a,b in pairs(h):
                x,z=rows[h,a],rows[h,b]
                for field in ('ts_local','fold','actual_bp','tail'):
                    if not np.array_equal(x[field],z[field]):raise ValueError('Unequal cohorts')
                contrasts.append(dict(horizon_s=h,candidate=a,reference=b,**compare(x['ts_local'],x['fold'],x['actual_bp'],x['prediction_bp'],z['prediction_bp'],x['tail'])))
        adjust(contrasts)
        report=dict(experiment='E010',created_utc=utc(),release_sha256=q.digest(release_path),prepared=prepared,
            fits=fits,scores=score_rows,contrasts=contrasts,primary_comparisons=len(contrasts),
            cumulative_primary_comparisons=273+len(contrasts),new_inner_trials=0,
            original_holdout_reads=0,new_data_scope='Coinbase/Kraken BTC-USD ticker plus original BTCUSDT four feeds, fixed post-holdout day',
            limitation='One day, three correlated periods; fixed new-period evaluation, not final holdout or proof across regimes')
        q.save(output/'report.json',report)
        q.save(attempt,{'status':'COMPLETE','completed_utc':utc(),'report_sha256':q.digest(output/'report.json'),'saved_fits':len(fits)})
        return report
    except BaseException as exc:
        q.save(attempt,{'status':'FAILED','failed_utc':utc(),'error':repr(exc),'preserve_all_artifacts':True})
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['freeze','run']);p.add_argument('--release',type=Path,default=Path('.runtime/E010-release.json'));p.add_argument('--output',type=Path,default=Path('.runtime/E010-results'));a=p.parse_args()
    if a.action=='freeze':z=freeze(Path.cwd(),a.release);print('Frozen',len(z['inputs']), 'feeds; comparisons',config()['new_comparisons'])
    else:z=run(Path.cwd(),a.release,a.output);print('Complete',z['primary_comparisons'],'contrasts')


if __name__=='__main__':main()
