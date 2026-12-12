"""D041: recover E008 predictions from all saved models, without refitting.

The original attempt failed only when concatenating float32 and float64
prediction columns. Retain that failed attempt and every frozen source.
This adapter widens predictions to float64 without changing their values.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import calibration_extension as ce
import live_research as live
import microstructure_inference as inference
import microstructure_models as m
import microstructure_research as e
import research as r

SOURCES = ('microstructure_recovery.py', 'tests/test_microstructure_recovery.py')
ORIGINAL_ATTEMPT = '.runtime/live-extension-E008-attempt.json'
PROGRESS = '.runtime/E008-results/models/progress-fold3-30s.json'


def load_model(path, record):
    """Load hash-verified local artifacts only. No training method is called."""
    live.require_hash(path, record['artifact_sha256'])
    if record['model'] != 'CNN_GRU':
        import joblib
        return joblib.load(path)
    import torch
    from torch import nn
    torch.set_num_threads(1)
    state = torch.load(path, map_location='cpu', weights_only=False)
    # The hash was added to the record only after saving the artifact.
    expected = {k:v for k,v in record.items() if k not in ('artifact','artifact_sha256')}
    if state['metadata'] != expected:
        raise ValueError('Neural artifact metadata differs from saved progress')
    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv1d(len(record['features']),8,3)
            self.gru = nn.GRU(8,8,batch_first=True)
            self.head = nn.Linear(8,1)
        def forward(self,z):
            z = torch.relu(self.conv(z.transpose(1,2))).transpose(1,2)
            _,hidden = self.gru(z)
            return self.head(hidden[-1]).squeeze(-1)
    model=Network()
    model.load_state_dict(state['state_dict'], strict=True)
    model.eval()
    return model,np.array(record['mean']),np.array(record['scale']),record['ymean'],record['yscale']


def prediction(model, name, x):
    if name.startswith(('R_','T_')):
        fitted,clip = model
        values = clip.apply(x)
        p = ce.predict_tree(fitted,values) if name.startswith('T_') else fitted.predict(values)
        probability = None
    elif name in ('SEQ_RIDGE','CNN_GRU'):
        p = m.predict_sequence(model,x,neural=name=='CNN_GRU')
        probability = None
    else:
        p,probability = m.predict_lgb(model,x)
    if not np.isfinite(p).all():
        raise ValueError('Recovered nonfinite predictions')
    return np.asarray(p,dtype=np.float64),probability


def reconstruct(table,plan,original,fits,model_directory):
    all_ts=table['ts_local'].to_numpy();eligible=table['e008_eligible'].to_numpy()
    if not np.array_equal(all_ts,np.arange(plan.start_us,plan.development_end_us,r.SECOND)):
        raise ValueError('Original complete regular grid required')
    if np.any(all_ts[eligible]+30*r.SECOND>=plan.development_end_us):
        raise PermissionError('Targets touch holdout')
    if np.any(eligible&~table['eligible'].to_numpy()):
        raise ValueError('Cannot relax reviewed exclusions')
    expected=[(f,h,n) for f in (1,2,3) for h in (5,30) for n in m.CONTROLS+m.MODELS]
    if [(x['fold'],x['horizon_s'],x['model']) for x in fits] != expected:
        raise ValueError('All originally registered fits must exist in order')
    bounds=[plan.start_us+len(all_ts)*k//6*r.SECOND for k in (3,4,5,6)]
    predictions,classes=[],[]
    for fold,(start,end) in enumerate(zip(bounds[:-1],bounds[1:]),1):
        train=eligible&(all_ts+30*r.SECOND<start)
        valid=eligible&(all_ts>=start)&(all_ts<end)
        sequence=None
        for horizon in (5,30):
            y=table[f'y_{horizon}s'].to_numpy()
            records=[f for f in fits if f['fold']==fold and f['horizon_s']==horizon]
            tail=float(np.quantile(abs(y[train]),.99))
            common=dict(ts_local=all_ts[valid],fold=np.full(valid.sum(),fold),horizon_s=np.full(valid.sum(),horizon),
                        actual_bp=y[valid],tail=abs(y[valid])>tail)
            for name in e.REFERENCES:
                p=e.matched_reference(original,fold,horizon,name,all_ts[valid],y[valid])
                predictions.append(pa.table(dict(common,model=[name]*len(p),prediction_bp=np.asarray(p,dtype=np.float64))))
            for record in records:
                name=record['model']
                checks=dict(train_n=int(train.sum()),validation_n=int(valid.sum()),validation_start_us=start,
                    validation_end_us=end,train_label_end_max_us=int(all_ts[train][-1]+30*r.SECOND),tail_threshold_bp=tail)
                if any(record[k]!=v for k,v in checks.items()):
                    raise ValueError('Saved training/validation cohort differs')
                if name in ('SEQ_RIDGE','CNN_GRU'):
                    if sequence is None:sequence=m.sequence_matrix(table,np.flatnonzero(valid))
                    x=sequence;fields=list(e.data.SEQUENCE_FIELDS)
                else:
                    matrix,fields=m.matrix(table,name);x=matrix[valid]
                if fields!=record['features']:
                    raise ValueError('Feature order changed')
                model=load_model(Path(model_directory)/record['artifact'],record)
                p,prob=prediction(model,name,x)
                extra={}
                if prob is not None:
                    labels=m.cost_labels(y[valid],table['spot_spread_bp'].to_numpy()[valid],record['multiplier'])
                    classes.append(dict(fold=fold,horizon_s=horizon,model=name,
                        sufficient_training_support=record['sufficient_training_support'],
                        **m.class_scores(labels,prob,np.array(record['class_prior']))))
                    extra={f'prob_{k}':prob[:,k] for k in range(3)}
                    extra['class_label']=labels
                    extra.update({f'prior_{k}':np.full(len(p),record['class_prior'][k]) for k in range(3)})
                predictions.append(pa.table(dict(common,model=[name]*len(p),prediction_bp=p,**extra)))
                del model,x
            print(f'Recovered saved predictions for fold {fold}, {horizon}s',flush=True)
    return pa.concat_tables(predictions,promote_options='default'),classes


def freeze(root,original_release,inference_freeze,output):
    root=Path(root).resolve()
    original_release,inference_freeze=Path(original_release).resolve(),Path(inference_freeze).resolve()
    original=live.load(original_release)
    for hashes in (original['source_sha256'],original['protected']['protected_sha256'],live.load(inference_freeze)['source_sha256']):
        ce.verify_protected(root,hashes)
    attempt=live.load(root/ORIGINAL_ATTEMPT)
    if attempt.get('status')!='FAILED' or attempt.get('error_type')!='ArrowTypeError':
        raise ValueError('Only the documented concatenation failure may be recovered')
    if attempt.get('message')!='Unable to merge: Field prediction_bp has incompatible types: double vs float':
        raise ValueError('Unexpected failure; require separate diagnosis')
    fits=live.load(root/PROGRESS)['fits']
    if len(fits)!=174:raise ValueError('All models must already be saved')
    for f in fits:live.require_hash(root/'.runtime/E008-results/models'/f['artifact'],f['artifact_sha256'])
    payload=dict(created_utc=e.utc(),decision='D041',original_release=str(original_release),
        original_release_sha256=e.q.digest(original_release),inference_freeze=str(inference_freeze),
        inference_freeze_sha256=e.q.digest(inference_freeze),original_attempt_sha256=e.q.digest(root/ORIGINAL_ATTEMPT),
        progress_sha256=e.q.digest(root/PROGRESS),source_sha256={n:e.q.digest(root/n) for n in SOURCES},
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
        new_fits=0,new_comparisons=0,real_outer_scores_inspected=False)
    r.save_json(output,payload)


def run(root,release_path,release_sha,output):
    root,output=Path(root).resolve(),Path(output)
    live.require_hash(release_path,release_sha);frozen=live.load(release_path)
    if output.exists():raise FileExistsError('Preserve recovery attempt and output')
    for path,key in ((frozen['original_release'],'original_release_sha256'),
                     (frozen['inference_freeze'],'inference_freeze_sha256'),
                     (root/ORIGINAL_ATTEMPT,'original_attempt_sha256'),(root/PROGRESS,'progress_sha256')):
        live.require_hash(path,frozen[key])
    release=live.load(frozen['original_release'])
    for hashes in (frozen['source_sha256'],release['source_sha256'],release['protected']['protected_sha256'],
                   live.load(frozen['inference_freeze'])['source_sha256']):ce.verify_protected(root,hashes)
    if release['versions']!={n:e.version(n) for n in e.DEPENDENCIES}:
        raise ValueError('Original prediction environment changed')
    prepared=Path(release['prepared_directory'])
    live.require_hash(prepared/'prepared.json',release['prepared_sha256'])
    meta=live.load(prepared/'prepared.json');live.require_hash(prepared/'features.parquet',meta['features_sha256'])
    plan,_,_,_=e.old.load_bound_inputs(root)
    table=e.q.guarded_read(prepared/'features.parquet',plan.development_end_us)
    original=e.q.guarded_read(root/'.runtime/E007-results/predictions.parquet',plan.development_end_us)
    fits=live.load(root/PROGRESS)['fits']
    output.mkdir(parents=True)
    r.save_json(output/'attempt.json',dict(status='RUNNING',started_utc=e.utc(),release_sha256=release_sha))
    began=time.perf_counter()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        predictions,classes=reconstruct(table,plan,original,fits,root/'.runtime/E008-results/models')
        pq.write_table(predictions,output/'predictions.parquet',compression='zstd')
        report=e.summarise(predictions,fits,classes)
        report['economic_diagnostics']=e.economic_diagnostics(table,predictions)
        report.update(completed_utc=e.utc(),elapsed_recovery_seconds=time.perf_counter()-began,
            release_sha256=frozen['original_release_sha256'],recovery_release_sha256=release_sha,
            preparation=meta,predictions_sha256=e.q.digest(output/'predictions.parquet'),
            holdout_value_reads=0,new_collection_reads=0,new_fits_in_recovery=0,
            new_economic_cells=len(report['economic_diagnostics']),
            origin='D041 reconstructed predictions from original 174 saved fits; original 2000-resample calculation')
        r.save_json(output/'report.json',report)
        corrected=inference.supplement(predictions,report)
        corrected.update(completed_utc=e.utc(),amendment='D040',recovery_decision='D041',
            recovery_release_sha256=release_sha,inference_freeze_sha256=frozen['inference_freeze_sha256'],
            original_report_sha256=e.q.digest(output/'report.json'),predictions_sha256=report['predictions_sha256'])
        r.save_json(output/'inference.json',corrected)
    ce.verify_protected(root,release['protected']['protected_sha256'])
    ce.verify_protected(root,release['source_sha256'])
    status=live.load(output/'attempt.json');status.update(status='COMPLETE',completed_utc=e.utc(),
        report_sha256=e.q.digest(output/'report.json'),inference_sha256=e.q.digest(output/'inference.json'))
    (output/'attempt.json').write_text(__import__('json').dumps(status,indent=2)+'\n')
    print('Recovery and inference complete; no models refitted.',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('freeze','run'));parser.add_argument('--root',default='.')
    parser.add_argument('--input',required=True);parser.add_argument('--inference-freeze')
    parser.add_argument('--sha');parser.add_argument('--output',required=True)
    args=parser.parse_args()
    if args.mode=='freeze':
        if not args.inference_freeze:parser.error('--inference-freeze required')
        freeze(args.root,args.input,args.inference_freeze,args.output)
    else:
        if not args.sha:parser.error('--sha required')
        run(args.root,args.input,args.sha,args.output)


if __name__=='__main__':main()
