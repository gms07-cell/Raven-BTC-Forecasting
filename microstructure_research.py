"""E008 registered, once-run development comparisons. No holdout evaluator."""
from __future__ import annotations

import argparse
from datetime import datetime,timezone
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import calibration_extension as ce
import forecast_extension as old
import live_quality as q
import live_research as live
import microstructure_data as data
import microstructure_models as m
import research as r

SOURCES=('microstructure_data.py','microstructure_models.py','microstructure_research.py','tests/test_microstructure.py')
DEPENDENCIES=ce.DEPENDENCIES+('lightgbm','optuna','torch','polars')
REFERENCES=('zero','spot_pressure','perp_flow','T_spot','T_perp')


def utc():return datetime.now(timezone.utc).isoformat()


def select(rows,horizon,name,fold=None):
    use=pc.and_(pc.equal(rows['horizon_s'],horizon),pc.equal(rows['model'],name))
    if fold is not None:use=pc.and_(use,pc.equal(rows['fold'],fold))
    return rows.filter(use)


def matched_reference(original,fold,horizon,name,times,y):
    rows=select(original,horizon,name,fold)
    ts=rows['ts_local'].to_numpy();ix=np.searchsorted(ts,times)
    if np.any(ix>=len(ts)) or not np.array_equal(ts[ix],times):
        raise ValueError('Reference timestamps missing')
    if not np.array_equal(rows['actual_bp'].to_numpy()[ix],y):
        raise ValueError('Reference targets changed')
    return rows['prediction_bp'].to_numpy()[ix]


def evaluate(table,plan,original,output):
    """Fixed outer chronology; all candidates and references share one cohort."""
    output=Path(output);output.mkdir(exist_ok=True,parents=True)
    all_ts=table['ts_local'].to_numpy();eligible=table['e008_eligible'].to_numpy()
    if not np.array_equal(all_ts,np.arange(plan.start_us,plan.development_end_us,r.SECOND)):
        raise ValueError('Original complete regular grid required')
    if np.any(all_ts[eligible]+30*r.SECOND>=plan.development_end_us):
        raise PermissionError('Targets touch holdout')
    if np.any(eligible&~table['eligible'].to_numpy()):
        raise ValueError('Cannot relax reviewed exclusions')
    bounds=[plan.start_us+len(all_ts)*k//6*r.SECOND for k in (3,4,5,6)]
    predictions,fits,classifications=[],[],[]
    matrices,cache={},{}
    for name in m.CONTROLS+m.MODELS:
        if name in ('SEQ_RIDGE','CNN_GRU'):continue
        key=name.split('_',1)[1] if name.startswith(('R_','T_')) else ('H3' if name=='L_H3' else 'ALL')
        if key not in cache:cache[key]=m.matrix(table,name)
        matrices[name]=cache[key]
    for fold,(start,end) in enumerate(zip(bounds[:-1],bounds[1:]),1):
        train=eligible&(all_ts+30*r.SECOND<start)
        valid=eligible&(all_ts>=start)&(all_ts<end)
        if min(train.sum(),valid.sum())<100:
            raise ValueError('Insufficient fixed outer fold; do not resplit')
        seq_train=None
        seq_valid=None
        for horizon in (5,30):
            y=table[f'y_{horizon}s'].to_numpy()
            tail=float(np.quantile(abs(y[train]),.99))
            common=dict(ts_local=all_ts[valid],fold=np.full(valid.sum(),fold),horizon_s=np.full(valid.sum(),horizon),
                        actual_bp=y[valid],tail=abs(y[valid])>tail)
            for name in REFERENCES:
                p=matched_reference(original,fold,horizon,name,all_ts[valid],y[valid])
                predictions.append(pa.table(dict(common,model=[name]*len(p),prediction_bp=p)))
            for name in m.CONTROLS+m.MODELS:
                print(f'E008 fold {fold}, {horizon}s, {name}',flush=True)
                if name in ('SEQ_RIDGE','CNN_GRU'):
                    if seq_train is None:
                        seq_train=m.sequence_matrix(table,np.flatnonzero(train))
                        seq_valid=m.sequence_matrix(table,np.flatnonzero(valid))
                    xtrain,xvalid,fields=seq_train,seq_valid,list(data.SEQUENCE_FIELDS)
                else:
                    matrix,fields=matrices[name]
                    xtrain,xvalid=matrix[train],matrix[valid]
                p,prob,meta,model=m.fit_predict(name,xtrain,y[train],xvalid,times=all_ts[train],
                    study_start=plan.start_us,outer_start=start,
                    spread=table['spot_spread_bp'].to_numpy()[train],
                    valid_spread=table['spot_spread_bp'].to_numpy()[valid],features=fields)
                record=dict(fold=fold,horizon_s=horizon,model=name,features=fields,train_n=int(train.sum()),
                    validation_n=int(valid.sum()),validation_start_us=start,validation_end_us=end,
                    train_label_end_max_us=int(all_ts[train][-1]+30*r.SECOND),tail_threshold_bp=tail,**meta)
                path=output/f'{name}-{horizon}s-fold{fold}'
                if name=='CNN_GRU':
                    import torch
                    torch.save(dict(state_dict=model[0].state_dict(),metadata=record),str(path)+'.pt')
                    path=Path(str(path)+'.pt')
                else:
                    import joblib
                    joblib.dump(model,str(path)+'.joblib')
                    path=Path(str(path)+'.joblib')
                record.update(artifact=path.name,artifact_sha256=q.digest(path))
                fits.append(record)
                extra={}
                if prob is not None:
                    labels=m.cost_labels(y[valid],table['spot_spread_bp'].to_numpy()[valid],meta['multiplier'])
                    classifications.append(dict(fold=fold,horizon_s=horizon,model=name,
                        sufficient_training_support=meta['sufficient_training_support'],
                        **m.class_scores(labels,prob,np.array(meta['class_prior']))))
                    extra={f'prob_{k}':prob[:,k] for k in range(3)}
                    extra['class_label']=labels
                    extra.update({f'prior_{k}':np.full(len(p),meta['class_prior'][k]) for k in range(3)})
                predictions.append(pa.table(dict(common,model=[name]*len(p),prediction_bp=p,**extra)))
                del model
            # Persist progress once, never use it to add or tune candidates.
            r.save_json(output/f'progress-fold{fold}-{horizon}s.json',dict(completed_fold=fold,horizon_s=horizon,fits=fits))
    return pa.concat_tables(predictions,promote_options='default'),fits,classifications


def cluster_uncertainty(rows_a,rows_b,seed=20261203):
    """Exploratory 5-minute block bootstrap; split blocks at gaps and folds.

    Not fresh confirmation: development was inspected in earlier experiments.
    """
    y=rows_a['actual_bp'].to_numpy();a=rows_a['prediction_bp'].to_numpy();b=rows_b['prediction_bp'].to_numpy()
    gain=(y-b)**2-(y-a)**2
    ts=rows_a['ts_local'].to_numpy();folds=rows_a['fold'].to_numpy()
    boundary=np.r_[True,(np.diff(ts)!=r.SECOND)|(np.diff(folds)!=0)|((ts[1:]//(300*r.SECOND))!=(ts[:-1]//(300*r.SECOND)))]
    block=np.cumsum(boundary)-1
    sums=np.bincount(block,weights=gain);sizes=np.bincount(block)
    rng=np.random.default_rng(seed);boot=[]
    for _ in range(20):
        ix=rng.integers(0,len(sums),size=(100,len(sums)))
        boot.extend((sums[ix].sum(axis=1)/sizes[ix].sum(axis=1)).tolist())
    boot=np.asarray(boot);observed=float(gain.mean())
    # Centered bootstrap null tail; approximate/dependent diagnostic only.
    p=float((1+np.sum(boot-observed>=observed))/(1+len(boot)))
    return dict(blocks=len(sums),replicates=len(boot),mse_gain_ci95=np.quantile(boot,[.025,.975]).tolist(),
                approximate_one_sided_p=p,interpretation='exploratory block resampling; previously inspected development')


def summarise(predictions,fits,classifications):
    scores,contrasts=[],[]
    for horizon in (5,30):
        rows={name:select(predictions,horizon,name) for name in REFERENCES+m.CONTROLS+m.MODELS}
        for name,a in rows.items():
            for label,mask,weights in old.groups(a):
                if mask.any():scores.append(dict(horizon_s=horizon,model=name,group=label,
                    **ce.basic_metrics(a['actual_bp'].to_numpy()[mask],a['prediction_bp'].to_numpy()[mask],
                                       weights[mask] if weights is not None else None)))
        for candidate,reference in m.pairs(horizon):
            a,b=rows[candidate],rows[reference]
            contrasts.append(dict(horizon_s=horizon,candidate=candidate,reference=reference,
                **ce.contrast(a,b),**cluster_uncertainty(a,b)))
    order=np.argsort([x['approximate_one_sided_p'] for x in contrasts])
    running=0.
    for i,index in enumerate(order):
        row=contrasts[index]
        running=max(running,(len(order)-i)*row['approximate_one_sided_p'])
        row['holm_p_within_E008']=min(1.,running)
        row['bonferroni_p_including_prior_primary']=min(1.,row['approximate_one_sided_p']*(148+len(contrasts)))
    recommendations={}
    for horizon in (5,30):
        incumbent='T_spot' if horizon==5 else 'perp_flow'
        candidates=[x for x in contrasts if x['candidate'] in m.MODELS and x['horizon_s']==horizon and x['reference']==incumbent
                    and x['passes_adoption_gate'] and x['holm_p_within_E008']<.05]
        recommendations[str(horizon)]=dict(incumbent=incumbent,
            qualified=[x['candidate'] for x in candidates],
            status='candidates_for_review' if candidates else 'retain_incumbent',
            note='No automatic replacement, final freeze or independent validation')
    pooled_classes=[]
    for horizon in (5,30):
        for name in ('C15','C20','C_TUNE'):
            a=select(predictions,horizon,name)
            probs=np.column_stack([a[f'prob_{k}'].to_numpy() for k in range(3)])
            priors=np.column_stack([a[f'prior_{k}'].to_numpy() for k in range(3)])
            pooled_classes.append(dict(horizon_s=horizon,model=name,
                **m.class_scores(a['class_label'].to_numpy(),probs,priors)))
    return dict(config=m.CONFIG,scores=scores,contrasts=contrasts,fits=fits,
                classification_folds=classifications,classification_pooled=pooled_classes,
                recommendation=recommendations,real_primary_comparisons=len(contrasts),
                cumulative_primary_comparisons=148+len(contrasts),
                nested_trials=sum(len(f.get('nested_search',{}).get('trials',[])) for f in fits),
                interpretation='EXPLORATORY, same inspected development. No new-data or holdout use.')


def economic_diagnostics(table,predictions):
    """Long-only nonoverlapping spot quote scenarios, never claimed actual fills.

    Entry decisions use forecasts/current costs only. Future capacity failures
    are retained as unknown, not discarded to inflate conditional results.
    """
    ts=table['ts_local'].to_numpy();first=int(ts[0]);good=table['feature_valid'].to_numpy()
    bid,ask,bq,aq=[table[f'spot_{f}'].to_numpy() for f in ('bid','ask','bid_qty','ask_qty')]
    results=[]
    for horizon in (5,30):
        for name in ('spot_pressure','perp_flow','T_spot')+m.MODELS:
            a=select(predictions,horizon,name);times=a['ts_local'].to_numpy();pred=a['prediction_bp'].to_numpy()
            probs=a['prob_2'].to_numpy() if name in ('C15','C20','C_TUNE') else None
            for label,latency,fee,slip in [('base',1,10.,.5),('harsh',3,12.5,2.)]:
                requested,unknown,capacity_fail,eligible_n=0,0,0,0
                returns=[];perfold={f:[] for f in (1,2,3)};next_free=-1
                for j,t in enumerate(times):
                    ix=(int(t)-first)//r.SECOND;entry=ix+latency;exit_=ix+horizon+latency
                    if exit_>=len(ts) or t<next_free:continue
                    eligible_n+=1
                    spread=1e4*(ask[ix]-bid[ix])/((ask[ix]+bid[ix])/2)
                    signal=bool(probs[j]>=.6) if probs is not None else bool(pred[j]>2*fee+2*slip+spread+2.)
                    if not signal:continue
                    requested+=1;next_free=t+(horizon+latency+1)*r.SECOND
                    if not good[ix:exit_+1].all() or not np.isfinite([ask[entry],bid[exit_],aq[entry],bq[exit_]]).all():
                        unknown+=1;continue
                    if min(aq[entry],bq[exit_])*.1<.001:
                        capacity_fail+=1;continue
                    net=1e4*(np.log(bid[exit_]/ask[entry])+np.log1p(-slip/1e4)-np.log1p(slip/1e4))-2*fee
                    returns.append(net);perfold[int(a['fold'][j].as_py())].append(net)
                results.append(dict(horizon_s=horizon,model=name,scenario=label,latency_seconds=latency,
                    fee_per_leg_bp=fee,slippage_per_leg_bp=slip,decision_opportunities=eligible_n,
                    attempted=requested,unknown=unknown,insufficient_displayed_capacity=capacity_fail,
                    conditional_quote_scenarios=len(returns),mean_net_bp=float(np.mean(returns)) if returns else None,
                    win_fraction=float(np.mean(np.array(returns)>0)) if returns else None,
                    fold_results={str(f):dict(n=len(v),mean_net_bp=float(np.mean(v)) if v else None) for f,v in perfold.items()},
                    funding_bp=0.,funding_reason='long-only spot, no perpetual position',
                    evidence='insufficient' if len(returns)<100 or unknown or capacity_fail else 'conditional_quote_replay_only',
                    caveat='No actual fills, queue model, short borrow, portfolio or guaranteed quote availability'))
    return results


def release(root,prepared,output):
    root,prepared=Path(root).resolve(),Path(prepared).resolve()
    start=live.load(root/'.runtime/E008-work/start.json')
    ce.verify_protected(root,start['protected_sha256'])
    feature_meta=live.load(prepared/'prepared.json')
    live.require_hash(prepared/'features.parquet',feature_meta['features_sha256'])
    payload=dict(created_utc=utc(),config=m.CONFIG,protected=start,
        prepared_directory=str(prepared),prepared_sha256=q.digest(prepared/'prepared.json'),
        source_sha256={n:q.digest(root/n) for n in SOURCES},versions={n:version(n) for n in DEPENDENCIES},
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip())
    r.save_json(output,payload);return payload


def run(root,release_path,release_sha,output):
    root,release_path,output=Path(root).resolve(),Path(release_path),Path(output)
    live.require_hash(release_path,release_sha);frozen=live.load(release_path)
    if frozen['config']!=json.loads(json.dumps(m.CONFIG)) or frozen['versions']!={n:version(n) for n in DEPENDENCIES}:
        raise ValueError('Frozen configuration/environment changed')
    ce.verify_protected(root,frozen['protected']['protected_sha256'])
    ce.verify_protected(root,frozen['source_sha256'])
    attempt=root/'.runtime/live-extension-E008-attempt.json'
    if attempt.exists() or output.exists():raise FileExistsError('Preserve E008 attempt/output')
    prepared=Path(frozen['prepared_directory'])
    live.require_hash(prepared/'prepared.json',frozen['prepared_sha256'])
    meta=live.load(prepared/'prepared.json')
    live.require_hash(prepared/'features.parquet',meta['features_sha256'])
    with attempt.open('x') as handle:
        json.dump(dict(status='RUNNING',started_utc=utc(),release_sha256=release_sha),handle)
    try:
        plan,_,_,_=old.load_bound_inputs(root)
        table=q.guarded_read(prepared/'features.parquet',plan.development_end_us)
        original=q.guarded_read(root/'.runtime/E007-results/predictions.parquet',plan.development_end_us)
        output.mkdir();began=time.perf_counter()
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            predictions,fits,classes=evaluate(table,plan,original,output/'models')
            pq.write_table(predictions,output/'predictions.parquet',compression='zstd')
            report=summarise(predictions,fits,classes)
            report['economic_diagnostics']=economic_diagnostics(table,predictions)
        report.update(completed_utc=utc(),elapsed_seconds=time.perf_counter()-began,
            release_sha256=release_sha,preparation=meta,predictions_sha256=q.digest(output/'predictions.parquet'),
            holdout_value_reads=0,new_collection_reads=0,
            new_economic_cells=len(report['economic_diagnostics']))
        ce.verify_protected(root,frozen['protected']['protected_sha256'])
        r.save_json(output/'report.json',report)
        status=live.load(attempt);status.update(status='COMPLETE',completed_utc=utc(),report_sha256=q.digest(output/'report.json'))
        attempt.write_text(json.dumps(status,indent=2)+'\n')
        print('E008 COMPLETE',report['recommendation'],flush=True)
        return report
    except BaseException as exc:
        status=live.load(attempt);status.update(status='FAILED',failed_utc=utc(),error_type=type(exc).__name__,message=str(exc))
        attempt.write_text(json.dumps(status,indent=2)+'\n')
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['release','run'])
    parser.add_argument('--root',default='.')
    parser.add_argument('--prepared')
    parser.add_argument('--release');parser.add_argument('--release-sha')
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    if args.action=='release':release(args.root,args.prepared,args.output)
    else:run(args.root,args.release,args.release_sha,args.output)
