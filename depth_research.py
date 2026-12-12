"""E011 preparation and guarded future study. No automatic start or holdout API.

Commands: protocol; readiness (metadata only); freeze (after review); run.
A run cannot begin before10 December2026 00:02 UTC and never opens the reserved
10--11 December day. No real attempt is created during preparation today.
"""
from __future__ import annotations
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import pickle
import time
from datetime import datetime,timezone
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import depth_protocol as p
import depth_data as d
import newvenue_research as prior

REQUIRED_PROTECTED=('research.py','newvenue_data.py','newvenue_research.py',
    'microstructure_data.py','microstructure_models.py','calibration_extension.py',
    'forecast_extension.py','live_quality.py','live_research.py','collector.py',
    'additional_collector.py','additional_validation.py','setup.py')

SOURCES=('depth_protocol.py','depth_features.py','depth_data.py','depth_research.py','tests/test_depth_research.py')


def utc():return datetime.now(timezone.utc).isoformat()


def check_wait(now_us=None):
    if (time.time_ns()//1000 if now_us is None else now_us)<p.READINESS_NOT_BEFORE:
        raise RuntimeError('WAITING: fixed development window is incomplete; no market values or models opened')


def verify_preparation(root,preparation):
    root=Path(root)
    if preparation['protocol_sha256']!=p.digest():raise ValueError('Changed E011 protocol')
    if d.digest(root/'.runtime/research-plan.json')!=p.PLAN_SHA:raise ValueError('Changed original research plan')
    if set(preparation['sources'])!=set(SOURCES):raise ValueError('Incomplete source freeze')
    if not set(REQUIRED_PROTECTED)<=set(preparation['protected']):raise ValueError('Incomplete dependency protection')
    for package,version in preparation['versions'].items():
        if importlib.metadata.version(package)!=version:raise ValueError('Tested dependency changed: '+package)
    for path,h in {**preparation['protected'],**preparation['sources'],**preparation['capture_configs']}.items():
        if d.digest(root/path)!=h:raise ValueError('Protected source/provenance changed: '+path)


def freeze(root,preparation_path,metadata_path,output):
    check_wait();root=Path(root);prep=json.loads(Path(preparation_path).read_text());verify_preparation(root,prep)
    audit=json.loads(Path(metadata_path).read_text())
    if audit['protocol_sha256']!=p.digest() or audit['checked_us']<p.READINESS_NOT_BEFORE:
        raise ValueError('Wrong/early metadata review')
    if audit['status']!='METADATA_PASS_REQUIRES_FEATURE_GATE' or not audit['coverage']['passes']:
        raise ValueError('Insufficient metadata coverage; do not shift dates')
    if set(audit['inputs'])!=set(p.FEEDS) or any(not v for v in audit['inputs'].values()):raise ValueError('Missing registered feeds')
    # Recheck immutable file boundaries/hashes, still without market decoding.
    for feed,parts in audit['inputs'].items():
        for item in parts:
            pf,lo,hi=d.checked_file(root,root/item['path'],feed)
            if (lo,hi)!=(item['min_us'],item['max_us']) or d.digest(root/item['path'])!=item['sha256']:
                raise ValueError('Input changed after metadata review')
    release={'created_utc':utc(),'protocol_sha256':p.digest(),'config':p.config(),
        'preparation':prep,'preparation_sha256':d.digest(preparation_path),
        'metadata_sha256':d.digest(metadata_path),'inputs':audit['inputs'],
        'clock_reset_intervals':audit['clock_reset_intervals'],
        'metadata_coverage':audit['coverage'],
        'versions':{k:importlib.metadata.version(k) for k in ('numpy','pyarrow','scikit-learn')},
        'real_fits_performed':0,'reserved_day_readable':False}
    d.save_new(output,release);return release


def bootstrap(ts,fold,gain,draws=10000):
    """Resample fixed wall-clock five-minute blocks within each validation day.

    Gaps remain gaps inside their block; they never increase the block count.
    Sparse blocks are disclosed rather than split into pseudo-replications.
    """
    ts=np.asarray(ts,np.int64);fold=np.asarray(fold,int);gain=np.asarray(gain,float)
    if not len(ts) or np.any(np.diff(ts)<=0) or not np.isfinite(gain).all():raise ValueError('Invalid paired observations')
    rng=np.random.default_rng(p.SEED);numerator=np.zeros(draws);denominator=np.zeros(draws);block_counts={}
    for label in np.unique(fold):
        use=fold==label;_,ix=np.unique(ts[use]//(300*p.SECOND),return_inverse=True)
        sums=np.bincount(ix,weights=gain[use]);sizes=np.bincount(ix);block_counts[str(label)]=len(sums)
        for offset in range(0,draws,100):
            n=min(100,draws-offset);pick=rng.integers(0,len(sums),size=(n,len(sums)))
            numerator[offset:offset+n]+=sums[pick].sum(axis=1);denominator[offset:offset+n]+=sizes[pick].sum(axis=1)
    simulated=numerator/denominator;observed=float(gain.mean())
    return {'blocks':sum(block_counts.values()),'blocks_per_day':block_counts,
        'mse_gain_ci95':np.quantile(simulated,[.025,.975]).tolist(),
        'p':float((1+np.sum(simulated-observed>=observed))/(draws+1))}


def comparison(ts,fold,y,candidate,reference,tail):
    gain=(y-reference)**2-(y-candidate)**2;spaced=(ts//p.SECOND)%30==0
    gains=[float(gain[fold==i].mean()) for i in (1,2,3)]
    denom=float(np.mean((y-reference)**2))
    row={'mse_gain':float(gain.mean()),'fold_mse_gains':gains,'equal_fold_mse_gain':float(np.mean(gains)),
        'rmse_reduction_percent':float(100*(1-np.sqrt(np.mean((y-candidate)**2)/denom))) if denom>0 else None,
        'mae_change_bp':float(np.abs(y-candidate).mean()-np.abs(y-reference).mean()),
        'non_tail_mse_gain':float(gain[~tail].mean()) if (~tail).any() else None,
        'spaced_30s_mse_gain':float(gain[spaced].mean()) if spaced.any() else None}
    row.update(bootstrap(ts,fold,gain));return row


def adjust(rows):
    if len(rows)!=36:raise ValueError('All36 registered contrasts must be reported together')
    running=0.
    for rank,index in enumerate(np.argsort([x['p'] for x in rows])):
        row=rows[index];running=max(running,(len(rows)-rank)*row['p']);row['holm_p']=min(1.,running)
        row['bonferroni_all_research']=min(1.,row['p']*(309+len(rows)))
    for row in rows:
        row['passes_registered_contrast']=bool(row['mse_gain']>1e-12 and min(row['fold_mse_gains'])>0
            and row['mae_change_bp']<=0 and (row['non_tail_mse_gain'] or 0)>0
            and (row['spaced_30s_mse_gain'] or 0)>0 and row['holm_p']<.05)
    return rows


def _attempt(path,record,mirror=None):
    # Initial record is exclusive; subsequent status updates are atomic.
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(record,indent=2));temporary.replace(path)
    if mirror is not None:
        temporary=mirror.with_suffix('.tmp');temporary.write_text(json.dumps(record,indent=2));temporary.replace(mirror)


def run(root,release_path,output):
    check_wait();root=Path(root);output=Path(output);release=json.loads(Path(release_path).read_text())
    if release['protocol_sha256']!=p.digest() or p.canonical(release['config'])!=p.canonical(p.config()):
        raise ValueError('Release settings changed')
    verify_preparation(root,release['preparation'])
    for package,version in release['versions'].items():
        if importlib.metadata.version(package)!=version:raise ValueError('Frozen dependency changed')
    # One experiment-wide lock, independent of the caller's output directory.
    # A new directory must never turn a failed/completed run into a fresh search.
    attempt=root/'.runtime/live-extension-E011-attempt.json'
    if attempt.exists():raise FileExistsError('E011 already attempted; preserve the record and register any recovery')
    output.mkdir(exist_ok=False);mirror=output/'attempt.json'
    record={'experiment':'E011','status':'PREPARING','started_utc':utc(),
        'output':str(output.resolve()),'release_sha256':d.digest(release_path),'real_fits':0}
    d.save_new(attempt,record)
    _attempt(attempt,record,mirror)
    try:
        os.nice(10);pa.set_cpu_count(1);pa.set_io_thread_count(1)
        table,prepared=d.prepare(root,release,output/'prepared')
        if not prepared['coverage']['passes']:
            record.update(status='INSUFFICIENT_DATA',completed_utc=utc(),reason='Common feature/target gate failed; no fitting')
            _attempt(attempt,record,mirror);return {'status':'INSUFFICIENT_DATA','prepared':prepared,'real_fits':0}
        record['status']='FITTING';_attempt(attempt,record,mirror)
        t=table['ts_local'].to_numpy();eligible=table['eligible'].to_numpy();values={n:table[n].to_numpy() for n in table.column_names}
        predictions=[];fits=[];scores=[];(output/'models').mkdir()
        for fold,(a,b) in enumerate(p.FOLDS,1):
            train=eligible&(t+30*p.SECOND<a);valid=eligible&(t>=a)&(t+30*p.SECOND<b)
            if train.sum()<p.MIN_PURGED_ROWS or valid.sum()<p.MIN_PURGED_ROWS:raise ValueError('Unexpected insufficient purged fold')
            for horizon in p.HORIZONS:
                y=values[f'y_{horizon}s'];tail=np.abs(y[valid])>np.quantile(np.abs(y[train]),.99)
                majority=np.full(valid.sum(),1 if (y[train]>0).sum()>=(y[train]<0).sum() else -1)
                for name,(kind,fields) in {'zero':('Z',[]),**p.models()}.items():
                    if name=='zero':pred=np.zeros(valid.sum())
                    else:
                        x=np.column_stack([values[n] for n in fields]);fitted=prior.fit_model(kind,x[train],y[train],fields)
                        artifact=output/'models'/f'fold{fold}-{horizon}s-{name}.pkl'
                        with artifact.open('xb') as handle:pickle.dump(fitted,handle)
                        pred=prior.predict(kind,fitted,x[valid]);fits.append({'fold':fold,'horizon_s':horizon,'model':name,
                            'fields':fields,'train_n':int(train.sum()),'validation_n':int(valid.sum()),
                            'train_last_us':int(t[train][-1]),'validation_first_us':int(t[valid][0]),
                            'artifact':str(artifact),'sha256':d.digest(artifact)})
                        record['real_fits']=len(fits);_attempt(attempt,record,mirror)
                    pred=np.asarray(pred,np.float64)
                    if pred.shape!=(int(valid.sum()),) or not np.isfinite(pred).all():raise ValueError('Invalid forecasts')
                    n=len(pred);predictions.append(pa.table({'ts_local':t[valid],'fold':np.full(n,fold),
                        'horizon_s':np.full(n,horizon),'model':[name]*n,'actual_bp':y[valid].astype(np.float64),
                        'prediction_bp':pred,'tail':tail,'majority':majority}))
                    scores.append({'fold':fold,'horizon_s':horizon,'model':name,**prior.scores(y[valid],pred,majority)})
                d.save_new(output/f'progress-{fold}-{horizon}.json',{'fits':fits})
        saved=pa.concat_tables(predictions);pq.write_table(saved,output/'predictions.parquet',compression='zstd')
        arrays={}
        for h in p.HORIZONS:
            for name in ['zero',*p.models()]:
                use=pc_and(saved,h,name);z=saved.filter(use).sort_by([('ts_local','ascending')])
                arrays[h,name]={n:z[n].to_numpy() for n in ('ts_local','fold','actual_bp','prediction_bp','tail','majority')}
                a=arrays[h,name];scores.append({'fold':'pooled','horizon_s':h,'model':name,**prior.scores(a['actual_bp'],a['prediction_bp'],a['majority'])})
        contrasts=[]
        for h in p.HORIZONS:
            for candidate,reference in p.pairs(h):
                a=arrays[h,candidate];b=arrays[h,reference]
                for field in ('ts_local','fold','actual_bp','tail','majority'):
                    if not np.array_equal(a[field],b[field]):raise ValueError('Unequal comparison cohorts')
                contrasts.append({'horizon_s':h,'candidate':candidate,'reference':reference,
                    **comparison(a['ts_local'],a['fold'],a['actual_bp'],a['prediction_bp'],b['prediction_bp'],a['tail'])})
        adjust(contrasts)
        zero={(x['horizon_s'],x['candidate']):x['passes_registered_contrast'] for x in contrasts if x['reference']=='zero'}
        for x in contrasts:x['increment_and_zero_supported']=bool(x['passes_registered_contrast'] and zero[x['horizon_s'],x['candidate']])
        report={'experiment':'E011','completed_utc':utc(),'release_sha256':d.digest(release_path),
            'prepared':prepared,'fits':fits,'scores':scores,'contrasts':contrasts,'primary_comparisons':36,
            'cumulative_primary_comparisons':345,'new_tuning_trials':0,'original_holdout_reads':0,'reserved_day_reads':0,
            'interpretation':'Three validation days are not independent market regimes. No automatic model adoption or reserved-day evaluation.'}
        d.save_new(output/'report.json',report);record.update(status='COMPLETE',completed_utc=utc(),report_sha256=d.digest(output/'report.json'))
        _attempt(attempt,record,mirror);return report
    except BaseException as exc:
        record.update(status='FAILED',failed_utc=utc(),error_type=type(exc).__name__)
        _attempt(attempt,record,mirror);raise


def pc_and(table,horizon,name):
    import pyarrow.compute as pc
    return pc.and_(pc.equal(table['horizon_s'],horizon),pc.equal(table['model'],name))


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    sub.add_parser('protocol')
    a=sub.add_parser('readiness');a.add_argument('--root',type=Path,default=Path.cwd());a.add_argument('--output',type=Path,required=True)
    a=sub.add_parser('freeze');a.add_argument('--root',type=Path,default=Path.cwd());a.add_argument('--preparation',type=Path,required=True);a.add_argument('--metadata',type=Path,required=True);a.add_argument('--output',type=Path,required=True)
    a=sub.add_parser('run');a.add_argument('--root',type=Path,default=Path.cwd());a.add_argument('--release',type=Path,required=True);a.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.action=='protocol':print(json.dumps(p.config(),indent=2))
    elif args.action=='readiness':
        result=d.readiness(args.root);d.save_new(args.output,result)
        print(json.dumps({k:v for k,v in result.items() if k not in ('inputs','feed_metadata','clock_reset_intervals','skipped_boundary_files')},indent=2))
    elif args.action=='freeze':print(json.dumps({'release':str(args.output),'protocol_sha256':freeze(args.root,args.preparation,args.metadata,args.output)['protocol_sha256']}))
    else:print(json.dumps({'status':run(args.root,args.release,args.output).get('status','COMPLETE')}))


if __name__=='__main__':main()
