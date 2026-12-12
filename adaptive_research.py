"""E012: registered exploratory reuse of the completed E010 day only.

No raw-data loader, current depth/ETH reader or holdout evaluator is provided.
Freeze source before the exclusive run. All earlier experiments remain intact.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, copy, hashlib, importlib.metadata, json, os, pickle, subprocess
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import adaptive_forecasts as af
import newvenue_research as old
import newvenue_data as data
import research as r
import live_quality as quality

SOURCES=('adaptive_forecasts.py','adaptive_research.py','tests/test_adaptive_forecasts.py')
FEATURES='.runtime/E010-results/prepared/features.parquet'
FEATURE_SHA='79c28a31455477261b790a09339728e11c4c650c4be5d262f5af877b318bf21c'
REPORT='.runtime/E010-results/report.json'
REPORT_SHA='fb9a85b7c16ff12ac00794d3c3d1c6852c048e27ce25d80af8bbfc8de6d86a30'
PREDICTIONS='.runtime/E010-results/predictions.parquet'
PREDICTION_SHA='9b798a6071d398b3ef23e269259fb03d2fd82a59b9f9d13eb5d2079807b30b43'
CONTROLS=('zero','H3','T_spot','R_USD','L_USD')
CANDIDATES=('W_H3','O_H3','W_USD','O_USD','COMMITTEE','RESIDUAL')
MEMBERS=('H3','T_spot','L_USD')
INNER_MODELS=(*MEMBERS,'R_USD')
SEED=20261206


def utc():return datetime.now(timezone.utc).isoformat()
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def canonical(value):return json.loads(json.dumps(value,sort_keys=True,allow_nan=False))
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as handle:json.dump(value,handle,indent=2,allow_nan=False)


def pairs(h):
    if h not in (5,30):raise ValueError('Unregistered horizon')
    incumbent='T_spot' if h==5 else 'H3'
    mechanism=[('W_H3','H3'),('O_H3','W_H3'),('W_USD','R_USD'),('O_USD','W_USD'),
               ('W_USD','W_H3'),('O_USD','O_H3'),('COMMITTEE','H3'),
               ('COMMITTEE','T_spot'),('COMMITTEE','L_USD'),('RESIDUAL','R_USD')]
    return list(dict.fromkeys(mechanism+[(x,incumbent) for x in CANDIDATES]+[(x,'zero') for x in CANDIDATES]))


def config():
    return canonical(dict(experiment='E012',decision='D056',scope='EXPLORATORY reuse of inspected E010 day',
        start_us=data.START,end_us=data.END,folds=data.FOLDS,features=FEATURES,feature_sha256=FEATURE_SHA,
        candidates=CANDIDATES,controls=CONTROLS,committee_members=MEMBERS,inner_models=INNER_MODELS,
        horizons=(5,30),purge_seconds=30,half_life_seconds=af.HALF_LIFE_SECONDS,
        adaptive_refresh_seconds=af.REFRESH_SECONDS,ridge_strength=af.RIDGE_STRENGTH,
        stack_strength=af.STACK_STRENGTH,inner_fractions=(.5,.75,1.),
        label_update_rule='label end strictly before current prediction; no future labels or repeated updates',
        transform_rule='clipping/scaling fixed from outer training; each inner model learns its own preprocessing',
        residual_rule='fixed tree on R_USD chronological inner residuals; add to unchanged saved outer R_USD',
        tree=old.ce.TREE,lightgbm=old.mm.LGB,lightgbm_rounds=60,
        primary_pairs={str(h):pairs(h) for h in (5,30)},primary_comparisons=sum(len(pairs(h)) for h in (5,30)),
        prior_evaluated_comparisons=309,already_reserved_E011_comparisons=36,
        outer_candidate_artifacts=36,inner_auxiliary_fits=48,new_tuning_trials=0,
        adaptive_paths=12,adaptive_updates='deterministic minute refreshes, counted separately in output',
        bootstrap_draws=10000,bootstrap_block_seconds=300,seed=SEED,
        rule='positive pooled/every-fold/non-tail/spaced MSE savings; MAE no worse; Holm<.05; >=30 blocks',
        shortlist='candidate must also pass versus incumbent and zero; exploratory only; no automatic D035 or E011 change',
        objective='BTC spot midpoint return forecasting only; no trading costs',
        holdout_readable=False,current_depth_eth_readable=False))


def check_features(root,expected=FEATURE_SHA):
    path=Path(root)/FEATURES
    if digest(path)!=expected:raise ValueError('Cached E010 features changed')
    pf=pq.ParquetFile(path);lo,hi=data.bounds(pf,'ts_local')
    if lo!=data.START or hi!=data.END-data.S or lo<data.PROTECTED_END:
        raise PermissionError('Only the exact prior E010 feature window is permitted')
    fields=sorted(set(f for _,features in old.models().values() for f in features))
    table=pf.read(columns=['ts_local','eligible','y_5s','y_30s',*fields]);table.validate(full=True)
    times=table['ts_local'].to_numpy()
    if not np.array_equal(times,np.arange(data.START,data.END,data.S)):
        raise ValueError('Cached grid changed or compressed')
    return table


def freeze(root,output,source_commit):
    root=Path(root)
    if digest(root/'.runtime/research-plan.json')!=quality.PLAN_SHA:raise ValueError('Original plan changed')
    if digest(root/REPORT)!=REPORT_SHA or digest(root/PREDICTIONS)!=PREDICTION_SHA:raise ValueError('E010 evidence changed')
    if digest(root/FEATURES)!=FEATURE_SHA:raise ValueError('E010 feature table changed')
    protected=json.loads((root/'.runtime/E012-work/protected.json').read_text())
    for path,value in protected.items():
        if digest(root/path)!=value:raise ValueError('Protected artifact changed: '+path)
    sources={p:digest(root/p) for p in SOURCES}
    for path,value in sources.items():
        content=subprocess.check_output(['git','show',source_commit+':'+path],cwd=root)
        if hashlib.sha256(content).hexdigest()!=value:raise ValueError('Published source mismatch')
    # The human research record is mutable documentation, archived before its
    # eventual update; it is not an executable dependency of this experiment.
    guards={p:v for p,v in protected.items() if p!='Raven_Model_Research_Record.docx'}
    release=dict(created_utc=utc(),config=config(),source_commit=source_commit,sources=sources,guards=guards,
                 versions={n:importlib.metadata.version(n) for n in ('numpy','pyarrow','scikit-learn','lightgbm')},
                 original_holdout_reads=0,current_depth_eth_reads=0,old_report_sha256=REPORT_SHA,
                 old_prediction_sha256=PREDICTION_SHA,feature_sha256=FEATURE_SHA)
    save(output,release);return release


def read_release(root,path):
    root=Path(root);release=json.loads(Path(path).read_text())
    if release['config']!=config():raise ValueError('Registered configuration changed')
    for p,value in {**release['guards'],**release['sources']}.items():
        if digest(root/p)!=value:raise ValueError('Frozen dependency changed: '+p)
    if digest(root/'.runtime/research-plan.json')!=quality.PLAN_SHA:raise ValueError('Original plan changed')
    versions={n:importlib.metadata.version(n) for n in release['versions']}
    if versions!=release['versions']:raise ValueError('Frozen model environment changed')
    return release


def array(table,fields):return np.column_stack([table[x].to_numpy() for x in fields])


def inner_predictions(table,y,outer_start,output,fold,horizon):
    times=table['ts_local'].to_numpy();eligible=table['eligible'].to_numpy()
    cuts=[data.START+int((outer_start-data.START)*f) for f in (.5,.75,1.)]
    rows=[];fits=[]
    for number,(begin,end) in enumerate(zip(cuts[:-1],cuts[1:]),1):
        train=eligible&(times+30*data.S<begin);valid=eligible&(times>=begin)&(times+30*data.S<end)
        if train.sum()<5000 or valid.sum()<1000:raise ValueError('Insufficient fixed chronological inner block')
        part=dict(ts_local=times[valid],actual_bp=y[valid],inner_fold=np.full(valid.sum(),number))
        for name in INNER_MODELS:
            kind,fields=old.models()[name];x=array(table,fields)
            model=old.fit_model(kind,x[train],y[train],fields)
            path=output/'models'/f'inner-{fold}-{horizon}-{number}-{name}.pkl'
            with path.open('xb') as handle:pickle.dump(model,handle)
            part[name]=old.predict(kind,model,x[valid])
            fits.append(dict(path=str(path),sha256=digest(path),fold=fold,horizon_s=horizon,inner_fold=number,
                             model=name,train_n=int(train.sum()),validation_n=int(valid.sum()),
                             last_training_label_end_us=int(times[train][-1]+30*data.S),
                             first_validation_us=int(times[valid][0]),last_meta_label_end_us=int(times[valid][-1]+30*data.S)))
        rows.append(pa.table(part))
    result=pa.concat_tables(rows)
    if result['ts_local'].to_numpy()[-1]+30*data.S>=outer_start:raise ValueError('Inner label touches outer period')
    path=output/f'inner-predictions-{fold}-{horizon}.parquet';pq.write_table(result,path,compression='zstd')
    return result,fits


def bootstrap(times,fold,gain):
    boundary=np.r_[True,(np.diff(times)!=data.S)|(np.diff(fold)!=0)|
                   (times[1:]//(300*data.S)!=times[:-1]//(300*data.S))]
    block=np.cumsum(boundary)-1;total=np.bincount(block,weights=gain);size=np.bincount(block)
    labels=fold[np.flatnonzero(boundary)];rng=np.random.default_rng(SEED);draws=[]
    for begin in range(0,10000,100):
        values=np.zeros(100);counts=np.zeros(100)
        for f in (1,2,3):
            ix=np.flatnonzero(labels==f)
            if not len(ix):raise ValueError('Missing inference fold')
            selected=ix[rng.integers(0,len(ix),size=(100,len(ix)))]
            values+=total[selected].sum(axis=1);counts+=size[selected].sum(axis=1)
        draws.extend(values/counts)
    draws=np.asarray(draws);observed=float(gain.mean())
    return dict(blocks=len(total),mse_gain_ci95=np.quantile(draws,[.025,.975]).tolist(),
                p=float((1+np.sum(draws-observed>=observed))/(len(draws)+1)),
                method='paired five-minute wall-clock blocks; gaps split blocks; stratified by fold; reused-development inference')


def comparisons(rows):
    result=[]
    for h in (5,30):
        for candidate,reference in pairs(h):
            a,b=rows[h,candidate],rows[h,reference]
            for key in ('ts_local','fold','actual_bp','tail'):
                if not np.array_equal(a[key],b[key]):raise ValueError('Unequal comparison cohorts')
            y=a['actual_bp'];pa_=a['prediction_bp'];pb=b['prediction_bp'];gain=(y-pb)**2-(y-pa_)**2
            fold=a['fold'];times=a['ts_local'];spaced=(times//data.S)%30==0
            result.append(dict(horizon_s=h,candidate=candidate,reference=reference,
                mse_gain=float(gain.mean()),fold_mse_gains=[float(gain[fold==f].mean()) for f in (1,2,3)],
                rmse_reduction_percent=float(100*(1-np.sqrt(np.mean((y-pa_)**2)/np.mean((y-pb)**2)))),
                mae_change_bp=float(np.mean(np.abs(y-pa_))-np.mean(np.abs(y-pb))),
                spaced_30s_mse_gain=float(gain[spaced].mean()),non_tail_mse_gain=float(gain[~a['tail']].mean()),
                **bootstrap(times,fold,gain)))
    running=0.;count=len(result)
    for rank,index in enumerate(np.argsort([x['p'] for x in result])):
        row=result[index];running=max(running,(count-rank)*row['p']);row['holm_p']=min(1.,running)
        row['bonferroni_evaluated_history']=min(1.,(309+count)*row['p'])
    for row in result:
        row['equal_fold_mse_gain']=float(np.mean(row['fold_mse_gains']))
        row['passes_exploratory_rule']=bool(row['mse_gain']>0 and min(row['fold_mse_gains'])>0 and row['mae_change_bp']<=0
            and row['spaced_30s_mse_gain']>0 and row['non_tail_mse_gain']>0 and row['holm_p']<.05 and row['blocks']>=30)
    return result


def run(root,release_path,output):
    root=Path(root);output=Path(output);release=read_release(root,release_path)
    attempt=root/'.runtime/live-extension-E012-attempt.json'
    save(attempt,dict(status='RUNNING',started_utc=utc(),release_sha256=digest(release_path)))
    try:
        output.mkdir(exist_ok=False);(output/'models').mkdir()
        table=check_features(root);times=table['ts_local'].to_numpy();eligible=table['eligible'].to_numpy()
        old_report=json.loads((root/REPORT).read_text());old_predictions=pq.read_table(root/PREDICTIONS)
        fits=[];auxiliary=[];traces=[];predictions=[];metrics=[]
        for fold,(begin,end) in enumerate(data.FOLDS,1):
            train=eligible&(times+30*data.S<begin);valid=eligible&(times>=begin)&(times+30*data.S<end)
            if train.sum()<5000 or valid.sum()<1000:raise ValueError('Insufficient unchanged outer cohort')
            for h in (5,30):
                y=table[f'y_{h}s'].to_numpy();tail=np.abs(y[valid])>np.quantile(np.abs(y[train]),.99)
                majority=np.full(valid.sum(),1 if np.sum(y[train]>0)>=np.sum(y[train]<0) else -1)
                forecasts={};base_models={}
                for name in CONTROLS:
                    saved=old_predictions.filter(pc.and_(pc.and_(pc.equal(old_predictions['fold'],fold),pc.equal(old_predictions['horizon_s'],h)),pc.equal(old_predictions['model'],name)))
                    if not np.array_equal(saved['ts_local'].to_numpy(),times[valid]) or not np.array_equal(saved['actual_bp'].to_numpy(),y[valid]):
                        raise ValueError('Cached E010 predictions use a different cohort')
                    forecasts[name]=saved['prediction_bp'].to_numpy()
                    if name!='zero':
                        item=next(x for x in old_report['fits'] if (x['fold'],x['horizon_s'],x['model'])==(fold,h,name))
                        path=root/item['artifact']
                        if digest(path)!=item['sha256']:raise ValueError('Saved fitted baseline changed')
                        with path.open('rb') as handle:model=pickle.load(handle)
                        base_models[name]=model;kind,fields=old.models()[name]
                        reproduced=old.predict(kind,model,array(table,fields)[valid])
                        if not np.array_equal(reproduced,forecasts[name]):raise ValueError('Saved baseline reproduction failed')
                for name,base in [('W_H3','H3'),('O_H3','H3'),('W_USD','R_USD'),('O_USD','R_USD')]:
                    fields=old.models()[base][1];x=array(table,fields)
                    model=af.RecentRidge.fit(times[train],x[train],y[train],fields,begin,h)
                    initial=copy.deepcopy(model)
                    if name.startswith('O_'):
                        prediction,trajectory=af.online_predict(model,times[valid],x[valid],y[valid],h)
                        trace_path=output/f'trace-{fold}-{h}-{name}.json';save(trace_path,trajectory)
                        traces.append(dict(fold=fold,horizon_s=h,model=name,path=str(trace_path),sha256=digest(trace_path),
                                           refreshes=len(trajectory),labels_consumed=sum(x['new_labels'] for x in trajectory)))
                    else:prediction=model.predict(x[valid])
                    path=output/'models'/f'outer-{fold}-{h}-{name}.pkl'
                    with path.open('xb') as handle:pickle.dump(dict(initial=initial,final=model,fields=fields),handle)
                    fits.append(dict(fold=fold,horizon_s=h,model=name,path=str(path),sha256=digest(path),train_n=int(train.sum()),validation_n=int(valid.sum())))
                    forecasts[name]=np.asarray(prediction,np.float64)
                inner,inner_fits=inner_predictions(table,y,begin,output,fold,h);auxiliary.extend(inner_fits)
                meta_y=inner['actual_bp'].to_numpy();meta_x=np.column_stack([inner[n].to_numpy() for n in MEMBERS])
                committee=af.convex_weights(meta_x,meta_y)
                forecasts['COMMITTEE']=np.column_stack([forecasts[n] for n in MEMBERS])@committee['weights']
                path=output/'models'/f'outer-{fold}-{h}-COMMITTEE.pkl'
                with path.open('xb') as handle:pickle.dump(committee,handle)
                fits.append(dict(fold=fold,horizon_s=h,model='COMMITTEE',path=str(path),sha256=digest(path),
                                 train_n=len(meta_y),validation_n=int(valid.sum()),weights=committee['weights'].tolist(),zero_weight=committee['zero_weight']))
                meta_times=inner['ts_local'].to_numpy();ix=np.searchsorted(times,meta_times)
                if not np.array_equal(times[ix],meta_times):raise ValueError('Inner grid mapping failed')
                fields=old.models()['R_USD'][1];x=array(table,fields)
                residual=old.fit_model('T',x[ix],meta_y-inner['R_USD'].to_numpy(),fields)
                forecasts['RESIDUAL']=forecasts['R_USD']+old.predict('T',residual,x[valid])
                path=output/'models'/f'outer-{fold}-{h}-RESIDUAL.pkl'
                with path.open('xb') as handle:pickle.dump(dict(model=residual,fields=fields,base='R_USD'),handle)
                fits.append(dict(fold=fold,horizon_s=h,model='RESIDUAL',path=str(path),sha256=digest(path),train_n=len(meta_y),validation_n=int(valid.sum())))
                for name in (*CONTROLS,*CANDIDATES):
                    prediction=np.asarray(forecasts[name],np.float64)
                    if prediction.shape!=(valid.sum(),) or not np.isfinite(prediction).all():raise ValueError('Invalid forecast output')
                    n=int(valid.sum());predictions.append(pa.table(dict(ts_local=times[valid],fold=np.full(n,fold),horizon_s=np.full(n,h),
                        model=[name]*n,actual_bp=y[valid].astype(np.float64),prediction_bp=prediction,tail=tail,majority=majority)))
                    metrics.append(dict(fold=fold,horizon_s=h,model=name,**old.scores(y[valid],prediction,majority)))
                save(output/f'progress-{fold}-{h}.json',dict(fits=fits,auxiliary_fits=auxiliary,adaptive_traces=traces))
                print(json.dumps(dict(fold=fold,horizon_s=h,candidate_artifacts=len(fits),inner_fits=len(auxiliary))),flush=True)
        prediction=pa.concat_tables(predictions);pq.write_table(prediction,output/'predictions.parquet',compression='zstd')
        rows={}
        for h in (5,30):
            for name in (*CONTROLS,*CANDIDATES):
                z=prediction.filter(pc.and_(pc.equal(prediction['horizon_s'],h),pc.equal(prediction['model'],name)))
                order=np.argsort(z['ts_local'].to_numpy());z=z.take(pa.array(order))
                rows[h,name]={key:z[key].to_numpy() for key in z.column_names if key!='model'}
                a=rows[h,name];metrics.append(dict(fold='pooled',horizon_s=h,model=name,**old.scores(a['actual_bp'],a['prediction_bp'],a['majority'])))
        contrasts=comparisons(rows)
        shortlist={}
        for h in (5,30):
            incumbent='T_spot' if h==5 else 'H3'
            shortlist[str(h)]=[name for name in CANDIDATES if all(next(x for x in contrasts if (x['horizon_s'],x['candidate'],x['reference'])==(h,name,ref))['passes_exploratory_rule'] for ref in (incumbent,'zero'))]
        report=dict(experiment='E012',created_utc=utc(),scope=config()['scope'],release_sha256=digest(release_path),
            config=config(),fits=fits,inner_fits=auxiliary,adaptive_traces=traces,scores=metrics,contrasts=contrasts,
            shortlist=shortlist,primary_comparisons=len(contrasts),cumulative_evaluated_primary_comparisons=309+len(contrasts),
            E011_planned_not_run=36,new_tuning_trials=0,adaptive_refreshes=sum(x['refreshes'] for x in traces),
            data=dict(feature_sha256=FEATURE_SHA,total_rows=len(table),eligible=int(eligible.sum()),validation_per_horizon=len(rows[5,'zero']['ts_local'])),
            original_holdout_reads=0,E011_market_value_reads=0,collector_changes=0,
            limitations=['Previously inspected E010 day; human design reuse is not removed by Holm.',
                        'Only one day and three correlated periods; no independent replication.',
                        'Adaptive policies learn from matured earlier validation labels; frozen policies do not.',
                        'Post-holdout-trained models cannot be backtested on the original holdout as if trained earlier.',
                        'Shortlist is exploratory; D035 and E011 pipelines remain unchanged.'])
        save(output/'report.json',report)
        attempt.write_text(json.dumps(dict(status='COMPLETE',completed_utc=utc(),report_sha256=digest(output/'report.json'),release_sha256=digest(release_path)),indent=2))
        return report
    except BaseException as exc:
        attempt.write_text(json.dumps(dict(status='FAILED',failed_utc=utc(),error=repr(exc),preserve_all_artifacts=True),indent=2))
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('freeze','run'))
    p.add_argument('--release',type=Path,default=Path('.runtime/E012-release.json'))
    p.add_argument('--output',type=Path,default=Path('.runtime/E012-results'));p.add_argument('--source-commit')
    args=p.parse_args()
    if args.action=='freeze':
        if not args.source_commit:p.error('Published source commit required')
        release=freeze(Path.cwd(),args.release,args.source_commit);print(json.dumps(dict(status='FROZEN',comparisons=release['config']['primary_comparisons'])))
    else:
        report=run(Path.cwd(),args.release,args.output);print(json.dumps(dict(status='COMPLETE',comparisons=report['primary_comparisons'],shortlist=report['shortlist'])))


if __name__=='__main__':main()
