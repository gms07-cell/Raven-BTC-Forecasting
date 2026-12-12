"""E013 explicit persistence recovery; frozen original sources remain unchanged."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from historical_transfer import (read, require, exclusive, utc, historical_training,
    partition, summarise, load_live, er, r, cal, fe, q)


def checkpoint(path,value):
    """Atomic replacement for this recovery's mutable checkpoints only."""
    path=Path(path);text=json.dumps(value,indent=2,allow_nan=False)+'\n'
    temp=path.with_name(path.name+'.tmp')
    with temp.open('x') as f:f.write(text)
    temp.replace(path)


def finish(attempt,status,**details):
    if status not in ('COMPLETE','FAILED') or read(attempt)['status']!='RUNNING':
        raise ValueError('No resetting or rewriting terminal attempts')
    checkpoint(attempt,dict(status=status,finished_utc=utc(),**details))


def restore(p):
    estimator=r.Ridge(np.array(p['mean']),np.array(p['scale']),np.array(p['coefficients']),p['intercept'])
    return er.Fitted(p['model'],p['depth_floor'],np.array(p['lower']),np.array(p['upper']),estimator,p['feature_names'])


def execute(root,rel,out,plan,table,raw,mask,saved):
    release_path=root/'.runtime/E013-release.json'
    ts=table['ts_local'].to_numpy();bounds=[plan.start_us+len(ts)*k//6*r.SECOND for k in (3,4,5,6)]
    rows={};fits=[];coverage=[];hist={}
    hr,hy,hm,counts=historical_training(root,rel)
    for h in (5,30):
        for m in 'SA':
            if (h,m)==(5,'S'):
                model=restore(saved['parameters'])
                if saved['training_n']!=sum(len(y) for y in hy[h]):raise ValueError('Saved training cohort changed')
            else:model=er.fit_model(m,hr,hm,hy[h])
            hist[h,m]=model
            fits.append(dict(model='HIST48_'+m,horizon=h,training_n=sum(len(y) for y in hy[h]),training_days=48,parameters=model.parameters()))
            checkpoint(out/'fits.json',fits)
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
                checkpoint(out/'fits.json',fits)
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
        checkpoint(out/'fits.json',fits)
        print('Completed fixed December fold',f,flush=True)
    rows={key:{col:np.concatenate([p[col] for p in parts]) for col in parts[0]} for key,parts in rows.items()}
    tables=[pa.table(dict(**a,horizon=np.full(len(a['ts_local']),h),model=[m]*len(a['ts_local']))) for (h,m),a in rows.items()]
    pq.write_table(pa.concat_tables(tables),out/'predictions.parquet',compression='zstd')
    checkpoint(out/'fits.json',fits)
    result=dict(experiment='E013',created_utc=utc(),release_sha256=q.digest(release_path),holdout_value_reads=0,new_live_feed_value_reads=0,
                coverage=coverage,historical_counts=counts,source_commit=rel['source_commit'],source_sha256=rel['source_sha256'],
                common_eligible=int(mask.sum()),original_eligible=int(table['eligible'].to_numpy().sum()),fits=len(fits),
                predictions_sha256=q.digest(out/'predictions.parquet'),fits_sha256=q.digest(out/'fits.json'),
                unavailable_reason=rel['unavailable_reason'],**summarise(rows))
    result.update(recovery=True,unique_fitted_specs=len(fits),first_attempt_fit_calls=2,recovery_fit_calls=len(fits)-1,total_training_calls=len(fits)+1,reused_saved_fits=1,repeated_unpersisted_fits=1)
    checkpoint(out/'report.json',result)
    return result


def run(root):
    root=Path(root).resolve();manifest_path=root/'.runtime/E013-recovery-release.json';manifest=read(manifest_path)
    for name,sha in manifest['bound_files'].items():require(root/name,sha)
    rel=read(root/'.runtime/E013-release.json')
    for name,sha in {**rel['inputs'],**rel['source_sha256']}.items():require(root/name,sha)
    if read(root/'.runtime/live-extension-E013-attempt.json')['status']!='FAILED':raise ValueError('Original failure not preserved')
    prior=root/'.runtime/E013-results'
    if (prior/'predictions.parquet').exists() or (prior/'report.json').exists():raise ValueError('Recovery scope changed')
    fits=read(prior/'fits.json')
    if len(fits)!=1 or (fits[0]['model'],fits[0]['horizon'])!=('HIST48_S',5):raise ValueError('Unexpected saved fits')
    out=root/'.runtime/E013-recovery';attempt=out/'attempt.json'
    if out.exists():raise FileExistsError('Preserve existing recovery; no reset or repeat')
    plan,table,raw,mask=load_live(root,rel)
    exclusive(attempt,dict(status='RUNNING',started_utc=utc(),recovery_release_sha256=q.digest(manifest_path)))
    (out/'models').mkdir()
    try:
        result=execute(root,rel,out,plan,table,raw,mask,fits[0])
        finish(attempt,'COMPLETE',report_sha256=q.digest(out/'report.json'),recovery_release_sha256=q.digest(manifest_path))
        return result
    except BaseException as error:
        finish(attempt,'FAILED',error=repr(error),recovery_release_sha256=q.digest(manifest_path));raise

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',default='.')
    result=run(parser.parse_args().root)
    print(json.dumps({k:result[k] for k in ('experiment','evaluated_comparisons','cumulative_evaluated','shortlist')},indent=2))
