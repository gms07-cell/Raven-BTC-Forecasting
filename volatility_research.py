"""E014 preparation and explicit future execution on the frozen E010 cache.

Preparing checks only hashes and timestamp metadata. It does not decode market
values, fit models, score forecasts, schedule execution or read either holdout.
The run subcommand is for a later selected experiment, not part of preparation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import pickle
import subprocess
import uuid

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import volatility_forecasts as models

S = models.SECOND
START, END = 1796409900000000, 1796496300000000
FOLDS = [(START+a*3600*S, START+b*3600*S) for a,b in ((12,16),(16,20),(20,24))]
FEATURE_PATH = '.runtime/E010-results/prepared/features.parquet'
FEATURE_SHA = '79c28a31455477261b790a09339728e11c4c650c4be5d262f5af877b318bf21c'
PLAN_SHA = '6f92c060878c4891e370a56316131a491f766b60d4d24d1d47c12ed6352dc24d'
RELEASE_PATH = '.runtime/E010-release.json'
RELEASE_SHA = '3f47596c77e9994679944fef6cae4e4efcd2ba87cff6a0f5a6daffa676176231'
PRIOR_REPORT = '.runtime/E013-recovery/report.json'
PRIOR_REPORT_SHA = '5fa5f32e2a7f241e4e970a6377af242e8c917801319f319c7d6d94c89ef436fa'
ATTEMPT_PATH = '.runtime/live-extension-E014-attempt.json'
SOURCES = ('volatility_forecasts.py', 'volatility_research.py', 'tests/test_volatility_forecasts.py')
DEPENDENCIES = ('research.py', 'collector.py', 'data_quality.py', 'calibration_extension.py',
                'forecast_extension.py', 'live_research.py', 'live_quality.py')
VERSIONS = ('numpy','pyarrow','scikit-learn','scipy','joblib','threadpoolctl')
ALL_MODELS = ('zero','H2','H3','T_spot',*models.CANDIDATES)
SEED = 20261206


def digest(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b''): value.update(chunk)
    return value.hexdigest()


def utc(): return datetime.now(timezone.utc).isoformat()
def canonical(value): return json.loads(json.dumps(value,sort_keys=True,allow_nan=False))
def canonical_sha(value): return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def save_new(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as handle: json.dump(value,handle,indent=2,allow_nan=False)


def update_attempt(path,status,**fields):
    """Change the current attempt's state, never remove or recreate its identity."""
    path=Path(path);record=json.loads(path.read_text())
    if record['status']!='RUNNING': raise PermissionError('Cannot reset a finished attempt')
    record.update(status=status,updated_utc=utc(),**fields)
    temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    save_new(temp,record);os.replace(temp,path)


def pairs(horizon):
    if horizon not in (5,30): raise ValueError('Unregistered horizon')
    mechanism=[('V_H2','H2'),('V_H3','H3'),('C_H2','H2'),('C_H3','H3'),
               ('CV_H2','V_H2'),('CV_H3','V_H3'),('CV_H2','C_H2'),('CV_H3','C_H3'),
               ('H3','H2'),('V_H3','V_H2'),('C_H3','C_H2'),('CV_H3','CV_H2')]
    incumbent='T_spot' if horizon==5 else 'H3'
    return list(dict.fromkeys(mechanism+[(n,incumbent) for n in models.CANDIDATES]
                             +[(n,'zero') for n in ALL_MODELS if n!='zero']))


def config():
    from calibration_extension import TREE
    return canonical(dict(experiment='E014',decision='D060',status='PREPARED_NOT_RUN',
        objective='Signed BTC spot midpoint returns in basis points, 5s and 30s; forecasting only',
        scope='Exploratory reuse of already-inspected E010 day; no independent confirmation',
        start_us=START,end_us=END,folds=FOLDS,features=FEATURE_PATH,feature_sha256=FEATURE_SHA,
        horizons=[5,30],controls=['zero','H2','H3','T_spot'],candidates=models.CANDIDATES,
        past_volatility_windows_seconds=models.WINDOWS,volatility_definition='RMS of one-second spot returns ending strictly before decision; complete contiguous history only',
        required_past_midpoint_seconds=301,volatility_floor='max(training positive 300s-volatility 1st percentile,1e-6 bp)',
        raw_features_retained=True,aware_feature_dimensions={'V_H2':14,'V_H3':18},
        new_features='Returns5/30 divided by sigma300*sqrt(5/30); spread/sigma300; log sigma300; log sigma60/sigma300; each pressure input times sigma300',
        added_feature_clipping_quantiles=models.CLIP_QUANTILES,ridge_strength=models.RIDGE_STRENGTH,tree=TREE,
        target_normalisation=False,outer_prediction_updates=False,
        inner_fractions=[.5,.75,1.],inner_upper='outer start minus 30 seconds',
        purge_seconds=30,minimum_train=5000,minimum_valid=1000,
        shrinkage='alpha=clip(sum(inner_prediction*inner_actual)/sum(inner_prediction^2),0,1); no intercept; fixed in outer test',
        negligible_inner_mean_prediction_square=1e-12,negligible_shrinkage_fallback=0,
        insufficient_inner_policy='Stop as INSUFFICIENT_DATA before any fit; no silent base-model fallback',
        comparison_cohort='E010 eligibility intersect complete causal volatility history; refit every control on this exact cohort',
        primary_pairs={str(h):pairs(h) for h in (5,30)},planned_primary_comparisons=sum(len(pairs(h)) for h in (5,30)),
        prior_evaluated_comparisons=416,other_planned_E011=36,new_tuning_trials=0,
        planned_outer_base_fits=30,planned_inner_base_fits=48,planned_scalar_calibrations=24,
        bootstrap_draws=10000,bootstrap_block_seconds=300,bootstrap_stratification='outer fold',seed=SEED,
        evidence_rule='Positive pooled and all-fold MSE gains; MAE no worse; positive fixed30s-spaced and training-defined non-tail gains; Holm<.05; >=30 blocks',
        candidate_rule='Pass against both zero and horizon incumbent; separate horizon conclusions; exploratory follow-up only, no automatic promotion',
        materiality_floor_percent=None,original_holdout_readable=False,E011_values_readable=False,
        automatic_run=False,attempt_path=ATTEMPT_PATH))


def check_complete_bounds(pf):
    index=pf.schema_arrow.get_field_index('ts_local')
    if index<0 or pf.metadata.num_row_groups==0: raise PermissionError('Missing timestamp metadata')
    lows=[];highs=[]
    for i in range(pf.metadata.num_row_groups):
        group=pf.metadata.row_group(i);stats=group.column(index).statistics
        if (stats is None or not stats.has_min_max or stats.null_count!=0 or stats.num_values!=group.num_rows
                or stats.min<START or stats.max>=END):
            raise PermissionError('Entire file must lie inside the inspected E010 day')
        lows.append(stats.min);highs.append(stats.max)
    if min(lows)!=START or max(highs)!=END-S or pf.metadata.num_rows!=(END-START)//S:
        raise PermissionError('Fixed feature-cache extent or row count changed')


def inspect_inputs(root):
    """No market-value read: SHA and full Parquet timestamp statistics only."""
    root=Path(root)
    for path,expected in [(FEATURE_PATH,FEATURE_SHA),(RELEASE_PATH,RELEASE_SHA),(PRIOR_REPORT,PRIOR_REPORT_SHA),('.runtime/research-plan.json',PLAN_SHA)]:
        if digest(root/path)!=expected: raise ValueError('Frozen input changed: '+path)
    pf=pq.ParquetFile(root/FEATURE_PATH);check_complete_bounds(pf)
    release=json.loads((root/RELEASE_PATH).read_text())
    intervals=release['clock_intervals']
    if any(not START<=a<b<=END for a,b in intervals): raise PermissionError('Clock exclusion outside fixed input window')
    return dict(path=FEATURE_PATH,sha256=FEATURE_SHA,rows=pf.metadata.num_rows,start_us=START,end_exclusive_us=END,
                clock_intervals=intervals,value_reads=0,holdout_value_reads=0)


def attempt_snapshot(root):
    """Hash research-attempt records only, so later trials cannot be overlooked."""
    root=Path(root);runtime=root/'.runtime';paths=set()
    for pattern in ('live-extension-*-attempt.json','live-h1-h4-first-fit.json','E*-*/attempt.json'):
        paths.update(runtime.glob(pattern))
    return {str(p.relative_to(root)):digest(p) for p in sorted(paths) if p!=root/ATTEMPT_PATH}


def prepare(root,output,source_commit):
    root=Path(root).resolve();meta=inspect_inputs(root)
    sources={p:digest(root/p) for p in SOURCES}
    for name,value in sources.items():
        blob=subprocess.check_output(['git','show',source_commit+':'+name],cwd=root)
        if hashlib.sha256(blob).hexdigest()!=value: raise ValueError('Published source differs from prepared file')
    protocol=config()
    record=dict(experiment='E014',status='PREPARED_NOT_RUN',created_utc=utc(),config=protocol,
                protocol_sha256=canonical_sha(protocol),source_commit=source_commit,sources=sources,
                dependencies={p:digest(root/p) for p in DEPENDENCIES},inputs=meta,
                versions={name:importlib.metadata.version(name) for name in VERSIONS},attempt_snapshot=attempt_snapshot(root),real_fits=0,
                real_scores=0,holdout_value_reads=0,current_depth_eth_value_reads=0,
                next_action='Wait for a later explicit instruction to run; preparation schedules nothing')
    save_new(output,record);return record


def read_preparation(root,path):
    root=Path(root);record=json.loads(Path(path).read_text())
    if record['status']!='PREPARED_NOT_RUN' or record['config']!=config() or record['protocol_sha256']!=canonical_sha(config()):
        raise ValueError('Preparation/protocol changed')
    for p,h in {**record['sources'],**record['dependencies']}.items():
        if digest(root/p)!=h: raise ValueError('Frozen dependency changed: '+p)
    if {k:importlib.metadata.version(k) for k in VERSIONS}!=record['versions']:
        raise ValueError('Prepared model environment changed')
    if inspect_inputs(root)!=record['inputs']: raise ValueError('Prepared metadata changed')
    if attempt_snapshot(root)!=record['attempt_snapshot']:
        raise ValueError('Research attempts changed: review trial accounting and record a preparation amendment before fitting')
    return record


def load_features(root,metadata):
    if metadata!=inspect_inputs(root): raise ValueError('Unreviewed cache metadata')
    pf=pq.ParquetFile(Path(root)/FEATURE_PATH);check_complete_bounds(pf)
    columns=['ts_local','spot_mid','eligible','y_5s','y_30s',*models.PERP_FIELDS]
    table=pf.read(columns=columns);table.validate(full=True)
    data={name:table[name].to_numpy() for name in columns};t=data['ts_local']
    np.testing.assert_array_equal(t,np.arange(START,END,S))
    data.update(models.causal_volatility(t,data['spot_mid'],metadata['clock_intervals']))
    eligible=data['eligible'].copy()
    for name in ('vol_60s_bp','vol_300s_bp'): eligible &= np.isfinite(data[name])
    for horizon in (5,30):
        ix=np.flatnonzero(eligible)
        if np.any(ix+horizon>=len(t)): raise PermissionError('A target touches the end of the approved day')
        np.testing.assert_allclose(data[f'y_{horizon}s'][ix],1e4*np.log(data['spot_mid'][ix+horizon]/data['spot_mid'][ix]),rtol=0,atol=1e-12)
    return data,eligible


def inner_windows(start,outer_start):
    upper=outer_start-30*S;seconds=(upper-start)//S
    if seconds<8: raise ValueError('Training interval too short')
    cuts=[start+seconds*k//4*S for k in (2,3,4)]
    return list(zip(cuts[:-1],cuts[1:]))


def split_masks(times,eligible,start,end):
    return eligible&(times+30*S<start), eligible&(times>=start)&(times+30*S<end)


def readiness(times,eligible,start=START,folds=FOLDS,minimum_train=5000,minimum_valid=1000):
    times=models.ordered_times(times);eligible=np.asarray(eligible,bool)
    if eligible.shape!=times.shape: raise ValueError('Eligibility shape mismatch')
    checks=[]
    for fold,(a,b) in enumerate(folds,1):
        for kind,number,lo,hi in [('outer',0,a,b)]+[('inner',i,c,d) for i,(c,d) in enumerate(inner_windows(start,a),1)]:
            train,valid=split_masks(times,eligible,lo,hi)
            checks.append(dict(fold=fold,kind=kind,inner_fold=number,start_us=lo,end_us=hi,
                               train_n=int(train.sum()),valid_n=int(valid.sum()),
                               enough=bool(train.sum()>=minimum_train and valid.sum()>=minimum_valid)))
    return dict(ready=all(x['enough'] for x in checks),checks=checks,eligible_rows=int(eligible.sum()))


def evaluate(data,eligible,*,start=START,folds=FOLDS,minimum_train=5000,minimum_valid=1000,on_fit=None,on_fit_start=None):
    """Reusable calculation engine; tests supply explicitly synthetic arrays."""
    import calibration_extension as trees
    times=models.ordered_times(data['ts_local'])
    ready=readiness(times,eligible,start,folds,minimum_train,minimum_valid)
    if not ready['ready']: raise ValueError('INSUFFICIENT_DATA: fixed inner/outer coverage')
    rows=[];fit_records=[];calibrations=[]
    def retain(model,metadata):
        fit_records.append(metadata)
        if on_fit is not None: on_fit(model,metadata)
    for fold,(a,b) in enumerate(folds,1):
        train,valid=split_masks(times,eligible,a,b)
        for h in (5,30):
            y=np.asarray(data[f'y_{h}s'],float)
            inner={n:[] for n in models.BASES}
            for number,(lo,hi) in enumerate(inner_windows(start,a),1):
                tr,va=split_masks(times,eligible,lo,hi)
                for name in models.BASES:
                    if on_fit_start is not None: on_fit_start()
                    fitted=models.Pipeline.fit(data,y,tr,name,lo)
                    p=fitted.predict(data,va)
                    inner[name].append((times[va],p,y[va]))
                    retain(fitted,dict(stage='inner',fold=fold,horizon_s=h,inner_fold=number,model=name,
                                      train_n=int(tr.sum()),validation_n=int(va.sum()),
                                      train_label_end_us=int(times[tr][-1]+30*S),first_prediction_us=int(times[va][0]),
                                      transform=fitted.transform.metadata()))
            predicted={'zero':np.zeros(valid.sum(),dtype=float)}
            for name in models.BASES:
                if on_fit_start is not None: on_fit_start()
                fitted=models.Pipeline.fit(data,y,train,name,a)
                predicted[name]=fitted.predict(data,valid)
                retain(fitted,dict(stage='outer',fold=fold,horizon_s=h,model=name,train_n=int(train.sum()),
                                  validation_n=int(valid.sum()),train_label_end_us=int(times[train][-1]+30*S),
                                  first_prediction_us=int(times[valid][0]),transform=fitted.transform.metadata()))
            if on_fit_start is not None: on_fit_start()
            tree=trees.fit_tree(models.matrix(data,models.SPOT_FIELDS,train),y[train])
            predicted['T_spot']=trees.predict_tree(tree,models.matrix(data,models.SPOT_FIELDS,valid))
            retain(tree,dict(stage='outer',fold=fold,horizon_s=h,model='T_spot',train_n=int(train.sum()),
                             validation_n=int(valid.sum()),train_label_end_us=int(times[train][-1]+30*S),first_prediction_us=int(times[valid][0])))
            for name,base in models.CALIBRATED.items():
                it,ip,iy=(np.concatenate([part[i] for part in inner[base]]) for i in range(3))
                calibration=models.learn_shrinkage(it,ip,iy,a,minimum=2*minimum_valid)
                calibrations.append(dict(fold=fold,horizon_s=h,model=name,base=base,**calibration))
                predicted[name]=calibration['alpha']*predicted[base]
            tail=np.abs(y[valid])>np.quantile(np.abs(y[train]),.99)
            majority=float(np.sign(np.sum(np.sign(y[train]))))
            for name in ALL_MODELS:
                prediction=np.asarray(predicted[name],np.float64)
                if prediction.shape!=(valid.sum(),) or not np.isfinite(prediction).all(): raise ValueError('Invalid forecast')
                rows.append(pa.table(dict(ts_local=times[valid],fold=np.full(valid.sum(),fold,np.int64),
                    horizon_s=np.full(valid.sum(),h,np.int64),model=np.full(valid.sum(),name),
                    actual_bp=y[valid].astype(np.float64),prediction_bp=prediction,tail=tail,
                    majority=np.full(valid.sum(),majority,np.float64))))
    return pa.concat_tables(rows),fit_records,calibrations,ready


def score(y,p,majority):
    import research
    result=research.metrics(y,p);nonzero=y!=0;directional=nonzero&(p!=0)
    result.update(mae_bp=float(np.mean(np.abs(y-p))),mean_error_bp=float(np.mean(p-y)),
        prediction_std_bp=float(np.std(p)),actual_std_bp=float(np.std(y)),
        mean_prediction_bp=float(np.mean(p)),mean_actual_bp=float(np.mean(y)),
        direction_n=int(nonzero.sum()),directional_forecast_n=int(directional.sum()),
        direction_accuracy=float(np.mean(np.sign(y[nonzero])==np.sign(p[nonzero]))) if nonzero.any() else None,
        conditional_direction_accuracy=float(np.mean(np.sign(y[directional])==np.sign(p[directional]))) if directional.any() else None,
        majority_direction_accuracy=float(np.mean(np.sign(y[nonzero])==majority[nonzero])) if nonzero.any() else None)
    var=float(np.var(p));result['calibration_slope']=float(np.mean((p-p.mean())*(y-y.mean()))/var) if var>1e-12 else None
    recalls=[float(np.mean(np.sign(p[y*s>0])==s)) for s in (-1,1) if np.any(y*s>0)]
    result['balanced_direction_accuracy']=float(np.mean(recalls)) if len(recalls)==2 else None
    return result


def block_test(times,folds,gain,draws=10000):
    if len(times)!=len(gain) or not len(times) or np.any(np.diff(times)<=0): raise ValueError('Ordered paired cohort required')
    boundary=np.r_[True,(np.diff(times)!=S)|(np.diff(folds)!=0)|(times[1:]//(300*S)!=times[:-1]//(300*S))]
    group=np.cumsum(boundary)-1;sums=np.bincount(group,weights=gain);sizes=np.bincount(group)
    labels=folds[np.flatnonzero(boundary)];rng=np.random.default_rng(SEED);sample=[]
    for offset in range(0,draws,100):
        n=min(100,draws-offset);total=np.zeros(n)
        for fold in np.unique(folds):
            ix=np.flatnonzero(labels==fold);chosen=ix[rng.integers(0,len(ix),size=(n,len(ix)))]
            total+=(np.sum(sums[chosen],axis=1)/np.sum(sizes[chosen],axis=1))*np.sum(folds==fold)/len(folds)
        sample.extend(total)
    observed=float(np.mean(gain));sample=np.asarray(sample)
    return dict(blocks=len(sums),mse_gain_ci95=np.quantile(sample,[.025,.975]).tolist(),
                p=float((1+np.sum(sample-observed>=observed))/(draws+1)))


def adjust(rows,history_count=416):
    running=0.
    for rank,i in enumerate(np.argsort([x['p'] for x in rows],kind='stable')):
        running=max(running,(len(rows)-rank)*rows[i]['p']);rows[i]['holm_p']=min(1.,running)
        rows[i]['history_bonferroni']=min(1.,rows[i]['p']*(history_count+len(rows)))
    for row in rows:
        row['passes']=bool(row['mse_gain']>0 and min(row['fold_mse_gains'])>0 and row['mae_change_bp']<=0
            and (row['non_tail_mse_gain'] or 0)>0 and (row['spaced_30s_mse_gain'] or 0)>0
            and row['holm_p']<.05 and row['blocks']>=30)
    return rows


def summarise(table,draws=10000):
    x={k:table[k].to_numpy() for k in table.column_names};scores=[];contrasts=[]
    def select(h,name):return (x['horizon_s']==h)&(x['model']==name)
    for h in (5,30):
        for name in ALL_MODELS:
            use=select(h,name)
            for fold in ('pooled',1,2,3):
                mask=use if fold=='pooled' else use&(x['fold']==fold)
                scores.append(dict(model=name,horizon_s=h,fold=fold,**score(x['actual_bp'][mask],x['prediction_bp'][mask],x['majority'][mask])))
        for candidate,reference in pairs(h):
            a,b=select(h,candidate),select(h,reference)
            for k in ('ts_local','fold','actual_bp','tail'): np.testing.assert_array_equal(x[k][a],x[k][b])
            t,f,y,p,q,tail=x['ts_local'][a],x['fold'][a],x['actual_bp'][a],x['prediction_bp'][a],x['prediction_bp'][b],x['tail'][a]
            if np.any(np.diff(t)<=0): raise ValueError('Prediction cohort was reordered')
            gain=(y-q)**2-(y-p)**2;spaced=t//S%30==0
            fold_gains=[float(gain[f==i].mean()) for i in (1,2,3)]
            contrasts.append(dict(horizon_s=h,candidate=candidate,reference=reference,n=len(y),
                mse_gain=float(gain.mean()),fold_mse_gains=fold_gains,equal_fold_mse_gain=float(np.mean(fold_gains)),
                rmse_gain_percent=float(100*(1-np.sqrt(np.mean((y-p)**2)/np.mean((y-q)**2)))) if np.any(y!=q) else None,
                mae_change_bp=float(np.mean(np.abs(y-p)-np.abs(y-q))),
                non_tail_mse_gain=float(gain[~tail].mean()) if (~tail).any() else None,
                spaced_30s_mse_gain=float(gain[spaced].mean()) if spaced.any() else None,**block_test(t,f,gain,draws)))
    return scores,adjust(contrasts)


def run(root,preparation_path,output):
    root=Path(root).resolve();output=Path(output).resolve();attempt=root/ATTEMPT_PATH
    if attempt.exists(): raise PermissionError('Preserve the experiment-wide attempt; another output folder is not a new run')
    if output.exists(): raise FileExistsError('Preserve previous outputs')
    prep=read_preparation(root,preparation_path)
    save_new(attempt,dict(experiment='E014',status='RUNNING',created_utc=utc(),preparation_sha256=digest(preparation_path),
                          output=str(output),real_fit_calls=0,holdout_value_reads=0))
    fit_calls=0
    try:
        output.mkdir(parents=True,exist_ok=False);(output/'models').mkdir()
        data,eligible=load_features(root,prep['inputs']);ready=readiness(data['ts_local'],eligible)
        save_new(output/'readiness.json',ready)
        if not ready['ready']:
            update_attempt(attempt,'INSUFFICIENT_DATA',real_fit_calls=0);return dict(status='INSUFFICIENT_DATA',readiness=ready)
        def starting_fit():
            nonlocal fit_calls
            fit_calls+=1
        def retain(model,meta):
            path=output/'models'/f'{meta["stage"]}-{meta["fold"]}-{meta["horizon_s"]}-{meta.get("inner_fold",0)}-{meta["model"]}.pkl'
            with path.open('xb') as handle: pickle.dump(model,handle)
            meta.update(path=str(path),sha256=digest(path))
            with (output/'fit-progress.jsonl').open('a') as handle: handle.write(json.dumps(meta,allow_nan=False)+'\n')
        predictions,fits,calibrations,ready=evaluate(data,eligible,on_fit=retain,on_fit_start=starting_fit)
        pq.write_table(predictions,output/'predictions.parquet',compression='zstd')
        scores,contrasts=summarise(predictions)
        shortlist={str(h):[n for n in models.CANDIDATES if all(next(c for c in contrasts if
                    (c['horizon_s'],c['candidate'],c['reference'])==(h,n,ref))['passes']
                    for ref in ('zero','T_spot' if h==5 else 'H3'))] for h in (5,30)}
        report=dict(experiment='E014',status='COMPLETE',created_utc=utc(),config=config(),preparation_sha256=digest(preparation_path),
            predictions_sha256=digest(output/'predictions.parquet'),original_eligible=int(data['eligible'].sum()),
            common_eligible=int(eligible.sum()),readiness=ready,fits=fits,scalar_calibrations=calibrations,scores=scores,
            contrasts=contrasts,shortlist=shortlist,real_fit_calls=fit_calls,new_primary_comparisons=len(contrasts),
            cumulative_evaluated=416+len(contrasts),other_E011_comparisons_still_planned=36,
            real_tuning_trials=0,holdout_value_reads=0,current_depth_eth_value_reads=0,
            limitation='Repeated development reuse; different cohort from earlier E010 scores. No independent confirmation or automatic model selection.')
        save_new(output/'report.json',report)
        update_attempt(attempt,'COMPLETE',real_fit_calls=fit_calls,report_sha256=digest(output/'report.json'))
        return dict(status='COMPLETE',report=str(output/'report.json'),shortlist=shortlist)
    except BaseException as exc:
        update_attempt(attempt,'FAILED',real_fit_calls=fit_calls,error=type(exc).__name__+': '+str(exc))
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare');p.add_argument('--source-commit',required=True);p.add_argument('--output',type=Path,required=True)
    p=sub.add_parser('run');p.add_argument('--preparation',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();pa.set_cpu_count(1);pa.set_io_thread_count(1)
    result=prepare(Path.cwd(),args.output,args.source_commit) if args.command=='prepare' else run(Path.cwd(),args.preparation,args.output)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':main()
