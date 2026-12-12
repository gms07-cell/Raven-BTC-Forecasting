"""D062: frozen final training, value-free preflight, and an explicit once-only run.

Preparing and checking this module does not evaluate the real holdout. The run
command requires the exact saved release digest as explicit confirmation.
"""
from __future__ import annotations
from datetime import datetime, timezone
from importlib.metadata import version
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil
import traceback

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import calibration_extension as ce
import final_holdout_data as data
import forecast_extension as old
import live_quality as q
import live_research as live
import research as r

PREPARATION='.runtime/final-holdout-preparation'
TRAIN_ATTEMPT='.runtime/final-holdout-training-attempt.json'
ATTEMPT='.runtime/final-holdout-attempt.json'
OUTPUT='.runtime/final-holdout-results'
SOURCES=('final_holdout.py','final_holdout_data.py','collector.py','research.py','live_quality.py',
         'live_research.py','forecast_extension.py','calibration_extension.py')
DEPENDENCIES=('numpy','pyarrow','websockets','scikit-learn','scipy','joblib','threadpoolctl')
FEATURES={'H2':r.MODELS['spot_pressure'],'H3':r.MODELS['perp_flow'],'T_spot':r.MODELS['spot_pressure']}
MODEL_NAMES={5:('H2','H3','T_spot'),30:('H2','H3')}
PAIRS=((5,'H3','H2'),(30,'H3','H2'),(5,'T_spot','zero'),(30,'H3','zero'),(5,'T_spot','H2'))
PROTOCOL=dict(decision='D062',study_plan_sha256=q.PLAN_SHA,
 selected={'5':'T_spot','30':'H3'},models={str(k):list(v) for k,v in MODEL_NAMES.items()},
 features={k:list(v) for k,v in FEATURES.items()},ridge_strength=0.01,tree=ce.TREE,
 primary_contrasts=[list(x) for x in PAIRS],training_common_max_horizon_s=30,
 quote_max_age_s=2,feature_history_s=32,source_absolute_clock_limit_s=5,
 new_boundary_history=True,skip_boundary_files=True,chunk_seconds=300,
 disk_reserve_gib=40,minimum_working_gib=1,
 minimum_overall_coverage=.8,minimum_third_coverage=.5,minimum_good_five_minute_blocks=30,
 good_block_minimum_seconds=240,bootstrap_draws=10000,bootstrap_seed=20261206,
 alpha=.05,spaced_seconds=30,prior_primary_comparisons=468,planned_final_comparisons=5,
 separately_planned_E011=36,previous_tuning_trials=144,adaptive_allocations=1,
 policy='No tuning, model replacement, trading test or retry after final activation')


def utc():return datetime.now(timezone.utc).isoformat()
def digest_json(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def save_new(p,x):r.save_json(p,x)
def replace_state(p,x):
    """Atomic update of OUR existing state; exclusive initial create is separate."""
    p=Path(p);temp=p.with_name(p.name+'.tmp')
    with temp.open('x') as f:
        json.dump(x,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(temp,p)


def verify_plan(root):
    live.require_hash(root/'.runtime/research-plan.json',q.PLAN_SHA)
    plan=r.read_plan(root/'.runtime/research-plan.json')
    if plan.synthetic or plan.run_id!='20261201T003957460487Z-aebbbe41':raise ValueError('Wrong real study')
    return plan


def bind_source(root,commit):
    result={}
    for name in SOURCES:
        current=(Path(__file__).resolve().parent/name).read_bytes()
        if current!=(root/name).read_bytes():raise ValueError('Executing source differs from root')
        published=subprocess.check_output(['git','show',f'{commit}:{name}'],cwd=root)
        if current!=published:raise ValueError('Source differs from published freeze: '+name)
        result[name]=hashlib.sha256(current).hexdigest()
    return result


def training_arrays(grid,cut):
    ts=grid['ts_local'].to_numpy();good=grid['eligible'].to_numpy()
    if not len(ts) or np.any(np.diff(ts)!=r.SECOND) or np.any(ts>=cut):raise PermissionError('Training grid crosses split or is irregular')
    if np.any(ts[good]+30*r.SECOND>=cut):raise PermissionError('Training target reaches holdout')
    if good.sum()<1024:raise ValueError('Too few training rows')
    return good


def fit_and_save(grid,cut,folder):
    """Only used by freeze (or synthetic tests), NEVER by run_once."""
    import joblib
    good=training_arrays(grid,cut);fits=[];folder=Path(folder)
    for h,names in MODEL_NAMES.items():
        y=grid[f'y_{h}s'].to_numpy()[good]
        for name in names:
            x=np.column_stack([grid[k].to_numpy()[good] for k in FEATURES[name]])
            model=ce.fit_tree(x,y) if name=='T_spot' else r.fit_ridge(x,y)
            path=folder/f'{name}-{h}s.joblib'
            if path.exists():raise FileExistsError('Preserve fitted artifact')
            joblib.dump(model,path)
            fits.append(dict(model=name,horizon_s=h,path=path.name,sha256=q.digest(path),
                             train_n=int(good.sum()),max_training_receipt_us=int(grid['ts_local'].to_numpy()[good].max()),
                             max_training_label_us=int(grid['ts_local'].to_numpy()[good].max()+30*r.SECOND)))
            save_new(folder/f'fit-{name}-{h}s.json',fits[-1])
    return fits


def check_storage(root,inv):
    raw_bytes=sum(x['bytes'] for items in inv['parts'].values() for x in items)
    needed=40*1024**3+max(1024**3,2*raw_bytes)
    if shutil.disk_usage(root).free<needed:raise OSError('Insufficient disk above collector reserve')


def freeze(root,source_commit):
    """Metadata inventory + five fixed DEVELOPMENT fits. No final value decode."""
    root=Path(root).resolve();plan=verify_plan(root)
    if (root/ATTEMPT).exists():raise FileExistsError('Final attempt already exists')
    sources=bind_source(root,source_commit)
    prep=root/PREPARATION
    if prep.exists():raise FileExistsError('Preserve original final preparation')
    state=dict(status='RUNNING',started_utc=utc(),source_commit=source_commit,holdout_value_reads=0)
    save_new(root/TRAIN_ATTEMPT,state)
    try:
        prep.mkdir();save_new(prep/'protocol.json',PROTOCOL)
        # This loader itself enforces the original full-file development guard.
        bound_plan,grid,manifest,_=old.load_bound_inputs(root)
        if bound_plan!=plan:raise ValueError('Wrong development plan')
        if int(grid['eligible'].to_numpy().sum())!=185945:raise ValueError('Reviewed training cohort changed')
        inv=data.inventory(root,plan);check_storage(root,inv);save_new(prep/'inputs.json',inv)
        fits=fit_and_save(grid,plan.development_end_us,prep)
        release=dict(status='FROZEN_READY_FOR_PREFLIGHT',created_utc=utc(),source_commit=source_commit,project_root=str(root),
                     plan_sha256=q.PLAN_SHA,protocol_sha256=digest_json(PROTOCOL),source_sha256=sources,
                     dependencies={n:version(n) for n in DEPENDENCIES},
                     inputs_sha256=q.digest(prep/'inputs.json'),development_prepared_sha256=old.PREPARED_SHA,
                     development_grid_sha256=manifest['grid_sha256'],fits=fits,
                     holdout_value_reads=0,final_attempt_started=False)
        bind_source(root,source_commit);verify_plan(root)
        live.require_hash(root/old.PREPARED/'development_grid.parquet',manifest['grid_sha256'])
        save_new(prep/'release.json',release)
        state.update(status='COMPLETE',completed_utc=utc(),release_sha256=q.digest(prep/'release.json'),real_development_fits=5)
        replace_state(root/TRAIN_ATTEMPT,state)
        return state
    except BaseException as e:
        state.update(status='FAILED',failed_utc=utc(),error=repr(e))
        replace_state(root/TRAIN_ATTEMPT,state);raise


def preflight(root,release_sha,check_inventory=True):
    """No fitting, model unpickling or market decoding. Safe before activation."""
    root=Path(root).resolve();plan=verify_plan(root);prep=root/PREPARATION
    if (root/ATTEMPT).exists() or (root/OUTPUT).exists():raise FileExistsError('Final evaluation already claimed; never reset it')
    live.require_hash(prep/'release.json',release_sha);release=load(prep/'release.json')
    if release.get('project_root')!=str(root):raise PermissionError('Release belongs to a different project root')
    if release['status']!='FROZEN_READY_FOR_PREFLIGHT' or release['holdout_value_reads']!=0:raise ValueError('Invalid release')
    if release['plan_sha256']!=q.PLAN_SHA or release['protocol_sha256']!=digest_json(PROTOCOL):raise ValueError('Protocol changed')
    if load(prep/'protocol.json')!=PROTOCOL:raise ValueError('Protocol artifact changed')
    if release['source_sha256']!=bind_source(root,release['source_commit']):raise ValueError('Source changed')
    if release['dependencies']!={n:version(n) for n in DEPENDENCIES}:raise ValueError('Dependency versions changed')
    state=load(root/TRAIN_ATTEMPT)
    if state['status']!='COMPLETE' or state['release_sha256']!=release_sha:raise ValueError('Training not complete')
    if release['development_prepared_sha256']!=old.PREPARED_SHA:raise ValueError('Training manifest changed')
    live.require_hash(root/old.PREPARED/'prepared.json',old.PREPARED_SHA)
    live.require_hash(root/old.PREPARED/'development_grid.parquet',release['development_grid_sha256'])
    live.require_hash(prep/'inputs.json',release['inputs_sha256']);inv=load(prep/'inputs.json')
    specs={(h,n) for h,ns in MODEL_NAMES.items() for n in ns}
    if len(release['fits'])!=5 or {(f['horizon_s'],f['model']) for f in release['fits']}!=specs:raise ValueError('Changed model set')
    for fit in release['fits']:
        if fit['path']!=f"{fit['model']}-{fit['horizon_s']}s.joblib" or fit['train_n']!=185945 or fit['max_training_label_us']>=plan.development_end_us:raise ValueError('Invalid fitted model provenance')
        live.require_hash(prep/fit['path'],fit['sha256'])
    if check_inventory:
        now=data.inventory(root,plan,hashes=False)
        stripped=json.loads(json.dumps(inv))
        for items in list(stripped['parts'].values())+[stripped['skipped_boundary_files']]:
            for entry in items:entry.pop('sha256')
        if now!=stripped:raise ValueError('Capture inventory or operational snapshot changed')
        for items in list(inv['parts'].values())+[inv['skipped_boundary_files']]:
            for entry in items:live.require_hash(data.contained(root,entry['path']),entry['sha256'])
    check_storage(root,inv)
    return plan,release,inv


def predict_frozen(grid,release,folder):
    import joblib
    good=grid['eligible'].to_numpy();ts=grid['ts_local'].to_numpy()[good]
    predictions={};labels={h:grid[f'y_{h}s'].to_numpy()[good] for h in r.HORIZONS}
    if not good.any():return ts,labels,predictions
    for fit in release['fits']:
        h,name=fit['horizon_s'],fit['model'];path=Path(folder)/fit['path']
        live.require_hash(path,fit['sha256']);model=joblib.load(path)
        x=np.column_stack([grid[k].to_numpy()[good] for k in FEATURES[name]])
        p=ce.predict_tree(model,x) if name=='T_spot' else model.predict(x)
        if p.shape!=labels[h].shape or not np.isfinite(p).all():raise ValueError('Invalid prediction')
        predictions[h,name]=p
    for h in r.HORIZONS:predictions[h,'zero']=np.zeros(len(ts))
    return ts,labels,predictions


def coverage(grid,start,end):
    ts=grid['ts_local'].to_numpy();good=grid['eligible'].to_numpy();duration=(end-start)//r.SECOND
    if not np.array_equal(ts,np.arange(start,end,r.SECOND)):raise ValueError('Incorrect final grid')
    thirds=np.minimum(2,((ts-start)*3//(end-start))).astype(int)
    by_third=[dict(third=i+1,elapsed_seconds=int((thirds==i).sum()),retained_seconds=int((good&(thirds==i)).sum()),
                   coverage=float(good[thirds==i].mean())) for i in range(3)]
    ids=ts[good]//(300*r.SECOND)
    _,counts=np.unique(ids,return_counts=True)
    blocks=int((counts>=PROTOCOL['good_block_minimum_seconds']).sum())
    fraction=float(good.sum()/duration)
    sufficient=fraction>=.8 and all(x['coverage']>=.5 for x in by_third) and blocks>=30
    return dict(elapsed_seconds=int(duration),retained_seconds=int(good.sum()),coverage=fraction,
                thirds=by_third,good_five_minute_blocks=blocks,sufficient=bool(sufficient))


def metric(y,p,zero=False,weights=None):
    result=ce.basic_metrics(y,p,weights)
    for theta,row in result['directional'].items():
        take=np.abs(y)>float(theta)
        row['abstentions']=int(np.sum((p==0)&take))
        row['calls']=int(np.sum((p!=0)&take))
        if zero:row['accuracy']=None
    return result


def uncertainty(ts,gain,thirds,seed):
    boundaries=np.r_[True,(np.diff(ts)!=r.SECOND)|(np.diff(thirds)!=0)|(ts[1:]//(300*r.SECOND)!=ts[:-1]//(300*r.SECOND))]
    block=np.cumsum(boundaries)-1;sums=np.bincount(block,weights=gain);sizes=np.bincount(block)
    if len(sums)<2:return dict(blocks=len(sums),mse_gain_ci95=None,approximate_p=1.0)
    rng=np.random.default_rng(seed);boot=[]
    for _ in range(PROTOCOL['bootstrap_draws']//100):
        ix=rng.integers(0,len(sums),size=(100,len(sums)))
        boot.extend((sums[ix].sum(axis=1)/sizes[ix].sum(axis=1)).tolist())
    boot=np.asarray(boot);observed=float(gain.mean())
    p=float((1+np.sum(boot-observed>=observed))/(1+len(boot)))
    return dict(blocks=len(sums),bootstrap_draws=len(boot),mse_gain_ci95=np.quantile(boot,[.025,.975]).tolist(),approximate_p=p)


def summarise(grid,ts,labels,predictions,start,end):
    quality=coverage(grid,start,end);scores=[];contrasts=[]
    if not len(ts):return dict(status='INSUFFICIENT_DATA',coverage=quality,scores=[],contrasts=[],primary_comparisons_evaluated=0)
    thirds=np.minimum(2,((ts-start)*3//(end-start))).astype(int)
    days=ts//(86400*r.SECOND);spaced=(ts-start)%(30*r.SECOND)==0
    groups=[('pooled',np.ones(len(ts),bool),None),('spaced_30s',spaced,None)]
    for i in range(3):groups.append((f'third_{i+1}',thirds==i,None))
    for d in np.unique(days):groups.append(('day_'+datetime.fromtimestamp(int(d)*86400,timezone.utc).date().isoformat(),days==d,None))
    weights=np.zeros(len(ts))
    for i in range(3):
        n=int((thirds==i).sum())
        if n:weights[thirds==i]=1/n
    groups.append(('equal_observed_third',np.ones(len(ts),bool),weights))
    for (h,name),p in predictions.items():
        for group,mask,w in groups:
            if mask.any():scores.append(dict(horizon_s=h,model=name,group=group,**metric(labels[h][mask],p[mask],name=='zero',w[mask] if w is not None else None)))
    for number,(h,candidate,reference) in enumerate(PAIRS):
        y=labels[h];a=predictions[h,candidate];b=predictions[h,reference]
        gain=(y-b)**2-(y-a)**2
        per_third=[float(gain[thirds==i].mean()) if np.any(thirds==i) else None for i in range(3)]
        reference_rmse=float(np.sqrt(np.mean((y-b)**2)))
        row=dict(horizon_s=h,candidate=candidate,reference=reference,n=len(y),
                 mse_saving_bp2=float(gain.mean()),rmse_reduction_percent=float(100*(1-np.sqrt(np.mean((y-a)**2))/reference_rmse)) if reference_rmse else None,
                 third_mse_savings_bp2=per_third,spaced_mse_saving_bp2=float(gain[spaced].mean()) if spaced.any() else None,
                 **uncertainty(ts,gain,thirds,PROTOCOL['bootstrap_seed']+number))
        contrasts.append(row)
    running=0.0
    for rank,index in enumerate(np.argsort([c['approximate_p'] for c in contrasts])):
        row=contrasts[index];running=max(running,(5-rank)*row['approximate_p']);row['holm_p']=min(1.,running)
        row['bonferroni_473_sensitivity']=min(1.,473*row['approximate_p'])
    for row in contrasts:
        row['positive_evidence']=bool(quality['sufficient'] and row['mse_saving_bp2']>0 and row['holm_p']<.05
          and row['mse_gain_ci95'] is not None and row['mse_gain_ci95'][0]>0
          and row['spaced_mse_saving_bp2'] is not None and row['spaced_mse_saving_bp2']>0
          and sum(x is not None and x>0 for x in row['third_mse_savings_bp2'])>=2)
    return dict(status='COMPLETE' if quality['sufficient'] else 'INSUFFICIENT_DATA',coverage=quality,
                scores=scores,contrasts=contrasts,primary_comparisons_evaluated=5,
                cumulative_primary_comparisons=473,model_replacement_performed=False,
                interpretation='One fixed holdout; block uncertainty is approximate; no subsequent tuning')


def claim_attempt(path,run_id,release_sha,synthetic=False):
    state=dict(status='RUNNING',started_utc=utc(),run_id=run_id,release_sha256=release_sha,synthetic=synthetic)
    save_new(path,state)
    # Persist the claim before admitting any market decode, including crash paths.
    with Path(path).open('rb') as file:os.fsync(file.fileno())
    directory=os.open(Path(path).parent,os.O_RDONLY)
    try:os.fsync(directory)
    finally:os.close(directory)
    return state


def execute_once(root,plan,release,inv,release_sha,*,synthetic=False):
    """Internal engine. Production callers must use run_once's preflight."""
    root=Path(root).resolve()
    if synthetic!=plan.synthetic:raise PermissionError('Synthetic/real identity mismatch')
    if not synthetic:raise PermissionError('Production requires the verified run_once entry point')
    return _execute(root,plan,release,inv,release_sha,True)


def _execute(root,plan,release,inv,release_sha,synthetic):
    if not synthetic:
        verified_plan,verified_release,verified_inv=preflight(root,release_sha)
        if (plan,release,inv)!=(verified_plan,verified_release,verified_inv):
            raise ValueError('Unverified production inputs')
    attempt=root/ATTEMPT;output=root/OUTPUT;prep=root/PREPARATION
    if output.exists():raise FileExistsError('Preserve previous final output')
    state=claim_attempt(attempt,plan.run_id,release_sha,synthetic)
    try:
        output.mkdir();save_new(output/'protocol.json',PROTOCOL)
        permit=data.DecodePermit(plan.run_id,plan.development_end_us,plan.end_us,attempt,release_sha,synthetic=synthetic)
        audit=data.audit_values(root,inv,permit);save_new(output/'quality_audit.json',audit)
        grid=data.build_final_grid(root,inv,permit,audit,output)
        pq.write_table(grid,output/'final_grid.parquet',compression='zstd')
        ts,labels,predictions=predict_frozen(grid,release,prep)
        rows=[]
        for (h,name),p in predictions.items():
            rows.append(pa.table(dict(ts_local=ts,horizon_s=[h]*len(ts),model=[name]*len(ts),actual_bp=labels[h],prediction_bp=p)))
        if rows:pq.write_table(pa.concat_tables(rows),output/'predictions.parquet',compression='zstd')
        result=summarise(grid,ts,labels,predictions,plan.development_end_us,plan.end_us)
        result.update(release_sha256=release_sha,protocol_sha256=digest_json(PROTOCOL),synthetic=synthetic,
                      completed_utc=utc(),final_grid_sha256=q.digest(output/'final_grid.parquet'),
                      predictions_sha256=q.digest(output/'predictions.parquet') if rows else None,
                      quality_audit_sha256=q.digest(output/'quality_audit.json'))
        save_new(output/'report.json',result)
        state.update(status=result['status'],completed_utc=utc(),report_sha256=q.digest(output/'report.json'))
        replace_state(attempt,state);return result
    except BaseException as e:
        state.update(status='FAILED',failed_utc=utc(),error=repr(e))
        save_new(output/'failure.json',dict(state,traceback=traceback.format_exc())) if output.exists() else None
        replace_state(attempt,state);raise


def run_once(root,release_sha,confirmation):
    if not release_sha or confirmation!=release_sha:raise PermissionError('Explicit exact release confirmation required')
    root=Path(root).resolve();plan,release,inv=preflight(root,release_sha)
    return _execute(root,plan,release,inv,release_sha,False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['protocol','freeze','preflight','run-once'])
    p.add_argument('--root',default='.');p.add_argument('--source-commit');p.add_argument('--release-sha');p.add_argument('--confirm-final-once')
    args=p.parse_args()
    if args.action=='protocol':result=dict(protocol=PROTOCOL,sha256=digest_json(PROTOCOL))
    elif args.action=='freeze':
        if not args.source_commit:p.error('--source-commit required')
        result=freeze(args.root,args.source_commit)
    elif args.action=='preflight':
        if not args.release_sha:p.error('--release-sha required')
        _,release,inv=preflight(args.root,args.release_sha)
        result=dict(status='READY; NO HOLDOUT VALUES READ',release_sha256=args.release_sha,models=release['fits'],
                    input_files=sum(map(len,inv['parts'].values())),skipped_boundary_files=len(inv['skipped_boundary_files']),holdout_value_reads=0)
    else:result=run_once(args.root,args.release_sha,args.confirm_final_once)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':main()
