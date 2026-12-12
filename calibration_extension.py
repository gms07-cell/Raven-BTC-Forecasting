"""E007: frozen calibration, shallow trees and H2 ablations on reviewed data.

No collector mutation, raw acquisition, E001/E006 refit or holdout evaluator.
Install the pinned tree dependencies in an isolated directory; see D032.
Importing this module does not read data or require scikit-learn.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import subprocess

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import forecast_extension as old
import live_quality as q
import live_research as live
import research as r

REFERENCES = ('zero', 'momentum', 'spot_pressure', 'perp_flow')
NEW_MODELS = ('C_spot', 'C_perp', 'T_spot', 'T_perp', 'Q_spot', 'F_spot')
PAIRS = (
    ('C_spot', 'spot_pressure'), ('C_perp', 'perp_flow'), ('C_perp', 'C_spot'),
    ('T_spot', 'spot_pressure'), ('T_perp', 'perp_flow'), ('T_perp', 'T_spot'),
    ('Q_spot', 'momentum'), ('F_spot', 'momentum'),
    ('spot_pressure', 'Q_spot'), ('spot_pressure', 'F_spot'),
)
FEATURES = {
    'Q_spot': r.MODELS['momentum'] + ('spot_spread_bp', 'spot_queue_imbalance'),
    'F_spot': r.MODELS['momentum'] + ('spot_flow_5s', 'spot_flow_30s'),
    'T_spot': r.MODELS['spot_pressure'], 'T_perp': r.MODELS['perp_flow'],
}
TREE = dict(loss='squared_error', learning_rate=0.05, max_iter=60,
            max_depth=2, max_leaf_nodes=4, min_samples_leaf=512,
            l2_regularization=1000.0, max_bins=63, early_stopping=False,
            random_state=20261203, categorical_features=None,
            max_features=1.0, monotonic_cst=None, interaction_cst=None,
            warm_start=False)
CONFIG = dict(experiment='E007', models=list(NEW_MODELS), pairs=[list(p) for p in PAIRS],
              tree=TREE, ridge_strength=0.01, inner_min_rows=1000,
              negligible_prediction_variance=1e-12, inner_fractions=[0.5, 0.75, 1.0],
              calibration_quantiles=[0.2, 0.4, 0.6, 0.8], sparse_bin_n=500,
              sparse_bin_spaced_n=30, tail_quantile=0.99,
              adoption_minimum_rmse_percent=0.1, allowed_direction_loss=0.005,
              prior_primary_opportunities=128, new_primary_opportunities=20,
              cumulative_primary_opportunities=148, economic_cells=136)
DEPENDENCIES = ('numpy', 'pyarrow', 'websockets', 'scikit-learn', 'scipy', 'joblib', 'threadpoolctl')


def utc():
    return datetime.now(timezone.utc).isoformat()


def inner_windows(study_start, outer_start):
    """Two elapsed-time blocks wholly inside the purged outer training span."""
    upper = outer_start - 30*r.SECOND
    seconds = (upper-study_start)//r.SECOND
    if seconds < 8:
        raise ValueError('Training interval too short')
    bounds = [study_start + seconds*k//4*r.SECOND for k in (2, 3, 4)]
    return list(zip(bounds[:-1], bounds[1:]))


def shrinkage(y, prediction, minimum=2000):
    """Constrained origin least squares; caller supplies chronological OOF rows."""
    y, p = np.asarray(y, dtype=float), np.asarray(prediction, dtype=float)
    if y.ndim != 1 or p.shape != y.shape or not np.isfinite([y, p]).all():
        raise ValueError('Invalid calibration arrays')
    record = dict(n=len(y), alpha=1.0, unconstrained_alpha=None, fallback=None)
    if len(y) < minimum:
        record['fallback'] = 'insufficient_calibration_rows'
        return record
    denominator = float(p@p)
    variance = float(np.var(p))
    record.update(denominator=denominator, prediction_variance=variance)
    if denominator/len(p) <= 1e-12 or variance <= 1e-12:
        record['fallback'] = 'negligible_prediction_variance_or_mean_square'
        return record
    raw = float((p@y)/denominator)
    record.update(alpha=float(np.clip(raw, 0, 1)), unconstrained_alpha=raw)
    return record


def learn_shrinkage(x, y, times, study_start, outer_start, minimum=1000):
    """Only inner labels enter alpha; never receives outer validation rows."""
    x, y, ts = np.asarray(x), np.asarray(y), np.asarray(times)
    if x.ndim != 2 or y.shape != ts.shape or len(x) != len(y):
        raise ValueError('Calibration input shape mismatch')
    if len(ts) and (np.any(np.diff(ts) <= 0) or ts.min() < study_start or
                    np.any(ts + 30*r.SECOND >= outer_start)):
        raise PermissionError('Calibration input includes outer validation or its purge')
    inner, parts = [], []
    for number, (start, end) in enumerate(inner_windows(study_start, outer_start), 1):
        train = ts + 30*r.SECOND < start
        valid = (ts >= start) & (ts + 30*r.SECOND < end)
        meta = dict(inner_fold=number, train_n=int(train.sum()), valid_n=int(valid.sum()),
                    validation_start_us=int(start), validation_end_us=int(end),
                    train_label_end_max_us=int(ts[train].max()+30*r.SECOND) if train.any() else None,
                    calibration_label_end_max_us=int(ts[valid].max()+30*r.SECOND) if valid.any() else None)
        if train.sum() < minimum or valid.sum() < minimum:
            meta['fallback'] = 'insufficient_inner_block'
            inner.append(meta)
            return dict(alpha=1.0, unconstrained_alpha=None, fallback='insufficient_inner_block',
                        n=0, inner=inner, cutpoints=[-1.0, 0.0, 1.0]), []
        model = r.fit_ridge(x[train], y[train])
        p = model.predict(x[valid])
        meta['parameters'] = old.serialise(model)
        inner.append(meta)
        parts.append(dict(ts_local=ts[valid], actual_bp=y[valid], prediction_bp=p,
                          inner_fold=np.full(valid.sum(), number)))
    yp = np.concatenate([p['actual_bp'] for p in parts])
    pp = np.concatenate([p['prediction_bp'] for p in parts])
    result = shrinkage(yp, pp, minimum=2*minimum)
    result.update(inner=inner, cutpoints=np.unique(np.quantile(pp, CONFIG['calibration_quantiles'])).tolist())
    return result, parts


def fit_tree(x, y):
    """One fixed configuration; quantisation and all splits use training only."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from threadpoolctl import threadpool_limits
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 2 or y.ndim != 1 or len(x) != len(y) or len(y) < 2 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Tree requires finite training data')
    with threadpool_limits(limits=1):
        return HistGradientBoostingRegressor(**TREE).fit(x, y)


def predict_tree(model, x):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return model.predict(x)


def basic_metrics(y, prediction, weights=None):
    result = old.weighted_metrics(y, prediction, weights)
    weights = np.ones(len(y)) if weights is None else np.asarray(weights)
    error = prediction-y
    result.update(mae_bp=float(np.average(abs(error), weights=weights)),
                  mean_error_bp=float(np.average(error, weights=weights)),
                  error_std_bp=float(np.sqrt(np.average((error-np.average(error,weights=weights))**2,weights=weights))),
                  actual_std_bp=float(np.sqrt(np.average((y-np.average(y,weights=weights))**2,weights=weights))),
                  mean_actual_bp=float(np.average(y, weights=weights)),
                  mean_prediction_bp=float(np.average(prediction, weights=weights)),
                  mean_abs_actual_bp=float(np.average(abs(y), weights=weights)),
                  mean_abs_prediction_bp=float(np.average(abs(prediction), weights=weights)))
    return result


def calibration_diagnostics(y, prediction, times, cutpoints):
    """Outer-outcome relationships are descriptive: never return a corrected forecast."""
    y, p, ts = np.asarray(y), np.asarray(prediction), np.asarray(times)
    cuts = np.asarray(cutpoints)
    if not len(y) or p.shape != y.shape or ts.shape != y.shape or not np.isfinite([y,p]).all() or not np.isfinite(cuts).all() or np.any(np.diff(cuts) <= 0):
        raise ValueError('Invalid calibration diagnostic inputs')
    index = np.searchsorted(cuts, p, side='right')
    variance = float(np.var(p))
    slope = float(np.mean((p-p.mean())*(y-y.mean()))/variance) if variance > 1e-12 else None
    intercept = float(y.mean()-slope*p.mean()) if slope is not None else None
    origin = float(p@y/(p@p)) if np.mean(p*p) > 1e-12 else None
    rows = []
    for b in range(len(cuts)+1):
        mask = index == b
        spaced = mask & ((ts//r.SECOND)%30 == 0)
        row = dict(bin=b, lower_bp=float(cuts[b-1]) if b else None,
                   upper_bp=float(cuts[b]) if b < len(cuts) else None,
                   n=int(mask.sum()), spaced_n=int(spaced.sum()),
                   sparse_unreliable=bool(mask.sum()<500 or spaced.sum()<30))
        if mask.any():
            row.update(basic_metrics(y[mask], p[mask]),
                       nonzero_n=int(np.sum(y[mask]!=0)),
                       actual_up_n=int(np.sum(y[mask]>0)),
                       actual_down_n=int(np.sum(y[mask]<0)),
                       actual_zero_n=int(np.sum(y[mask]==0)),
                       predicted_sign_correct_n=int(np.sum(np.sign(y[mask])==np.sign(p[mask]))),
                       actual_std_bp=float(np.std(y[mask])),
                       error_std_bp=float(np.std(p[mask]-y[mask])))
        rows.append(row)
    return dict(slope=slope, intercept_bp=intercept, origin_slope=origin,
                overall=basic_metrics(y,p), bins=rows, cutpoints=cuts.tolist(),
                use='DESCRIPTIVE outer relationships; never used to correct scored forecasts')


def reference_rows(original, fold, horizon, name, times, target):
    select = pc.and_(pc.and_(pc.equal(original['fold'],fold), pc.equal(original['horizon_s'],horizon)),pc.equal(original['model'],name))
    rows = original.filter(select)
    if not np.array_equal(rows['ts_local'].to_numpy(),times) or not np.array_equal(rows['actual_bp'].to_numpy(),target):
        raise ValueError('Reference cohort/targets differ')
    return rows['prediction_bp'].to_numpy()


def evaluate(table, plan, original, tree_directory=None, minimum=1000):
    """Fit only registered pipelines; fixture calls may lower the minimum count."""
    all_ts = table['ts_local'].to_numpy()
    if not np.array_equal(all_ts,np.arange(plan.start_us,plan.development_end_us,r.SECOND)):
        raise ValueError('Expected original regular development grid')
    data = table.filter(table['eligible'])
    ts = data['ts_local'].to_numpy()
    if np.any(ts+30*r.SECOND >= plan.development_end_us):
        raise PermissionError('Target reaches holdout')
    bounds = [plan.start_us+len(all_ts)*k//6*r.SECOND for k in (3,4,5,6)]
    predictions, fits, calibrations, oof = [], [], [], []
    for fold,(start,end) in enumerate(zip(bounds[:-1],bounds[1:]),1):
        train,valid = ts+30*r.SECOND<start,(ts>=start)&(ts<end)
        if train.sum()<30 or valid.sum()<10:
            raise ValueError('Insufficient fixed outer fold')
        states, state_cuts = {}, {}
        for label,values in [('spread_state',data['spot_spread_bp'].to_numpy()),
                             ('past_move_state',abs(data['spot_return_30s'].to_numpy()))]:
            cuts=np.quantile(values[train],[1/3,2/3])
            state_cuts[label]=cuts.tolist()
            states[label]=np.searchsorted(cuts,values[valid],side='right')
        for horizon in (5,30):
            y = data[f'y_{horizon}s'].to_numpy()
            tail_cut = float(np.quantile(abs(y[train]),0.99))
            predicted = {name:reference_rows(original,fold,horizon,name,ts[valid],y[valid]) for name in REFERENCES}
            for name in NEW_MODELS:
                meta=dict(fold=fold,horizon_s=horizon,model=name,train_n=int(train.sum()),
                          train_label_end_max_us=int(ts[train][-1]+30*r.SECOND),
                          validation_start_us=start,validation_end_us=end,
                          tail_threshold_bp=tail_cut,state_cutpoints=state_cuts)
                if name.startswith('C'):
                    reference='perp_flow' if name.endswith('perp') else 'spot_pressure'
                    fields=r.MODELS[reference]
                    x=np.column_stack([data[f].to_numpy() for f in fields])
                    alpha,parts=learn_shrinkage(x[train],y[train],ts[train],plan.start_us,start,minimum)
                    predicted[name]=alpha['alpha']*predicted[reference]
                    meta.update(features=list(fields),parameters=alpha)
                    diag=calibration_diagnostics(y[valid],predicted[reference],ts[valid],alpha['cutpoints'])
                    membership=np.searchsorted(alpha['cutpoints'],predicted[reference],side='right')
                    for b in diag['bins']:
                        mask=membership==b['bin']
                        if mask.any():
                            b['adjusted']=basic_metrics(y[valid][mask],predicted[name][mask])
                    calibrations.append(dict(fold=fold,horizon_s=horizon,reference=reference,
                                             alpha=alpha['alpha'],**diag))
                    for part in parts:
                        part.update(outer_fold=np.full(len(part['ts_local']),fold),horizon_s=np.full(len(part['ts_local']),horizon),model=[name]*len(part['ts_local']))
                        oof.append(pa.table(part))
                else:
                    fields=FEATURES[name]
                    x=np.column_stack([data[f].to_numpy() for f in fields])
                    model=fit_tree(x[train],y[train]) if name.startswith('T') else r.fit_ridge(x[train],y[train])
                    predicted[name]=predict_tree(model,x[valid]) if name.startswith('T') else model.predict(x[valid])
                    meta.update(features=list(fields),parameters=TREE if name.startswith('T') else old.serialise(model))
                    if name.startswith('T') and tree_directory is not None:
                        import joblib
                        path=Path(tree_directory)/f'{name}-{horizon}s-fold{fold}.joblib'
                        joblib.dump(model,path)
                        meta.update(artifact=path.name,artifact_sha256=q.digest(path))
                if not np.isfinite(predicted[name]).all():
                    raise ValueError('Invalid forecast')
                fits.append(meta)
            for name,p in predicted.items():
                predictions.append(pa.table(dict(ts_local=ts[valid],fold=np.full(valid.sum(),fold),
                    horizon_s=np.full(valid.sum(),horizon),model=[name]*int(valid.sum()),
                    actual_bp=y[valid],prediction_bp=p,tail=abs(y[valid])>tail_cut,**states)))
        print(f'Completed E007 fixed fold {fold}',flush=True)
    return pa.concat_tables(predictions),fits,calibrations,pa.concat_tables(oof) if oof else None


def contrast(a,b):
    for name in ['ts_local','fold','actual_bp','tail']:
        if not np.array_equal(a[name].to_numpy(),b[name].to_numpy()):
            raise ValueError('Unequal paired cohorts')
    y,ca,rb=a['actual_bp'].to_numpy(),a['prediction_bp'].to_numpy(),b['prediction_bp'].to_numpy()
    folds,ts,tail=a['fold'].to_numpy(),a['ts_local'].to_numpy(),a['tail'].to_numpy()
    gain=(y-rb)**2-(y-ca)**2
    byfold=[dict(fold=f,n=int((folds==f).sum()),mse_reduction_bp2=float(gain[folds==f].mean()),total_error_saving=float(gain[folds==f].sum())) for f in (1,2,3)]
    subs={}
    for label,mask in [('folds_1_2',folds<3),('below_training_tail',~tail),('above_training_tail',tail),('spaced_30s',(ts//r.SECOND)%30==0)]:
        subs[label]=dict(n=int(mask.sum()),mse_reduction_bp2=float(gain[mask].mean()) if mask.any() else None,total_error_saving=float(gain[mask].sum()))
    ma,mb=basic_metrics(y,ca),basic_metrics(y,rb)
    percent=100*(mb['rmse_bp']-ma['rmse_bp'])/mb['rmse_bp'] if mb['rmse_bp'] else None
    wins=sum(x['mse_reduction_bp2']>0 for x in byfold)
    equal=float(np.mean([x['mse_reduction_bp2'] for x in byfold]))
    direction_a, direction_b=ma['directional']['0.5']['accuracy'],mb['directional']['0.5']['accuracy']
    criteria=dict(material=percent is not None and percent>=0.1,two_fold_wins=wins>=2,
        equal_period=equal>0,beats_zero=ma['mse_bp2']<float(np.mean(y*y)),
        mae_nonworse=ma['mae_bp']<=mb['mae_bp'],
        direction_noninferior=direction_a is not None and direction_b is not None and direction_a>=direction_b-0.005,
        **{key:subs[key]['mse_reduction_bp2'] is not None and subs[key]['mse_reduction_bp2']>0 for key in ('folds_1_2','below_training_tail','spaced_30s')})
    return dict(n=len(y),rmse_reduction_percent=percent,pooled_mse_reduction_bp2=float(gain.mean()),
        equal_period_mse_reduction_bp2=equal,folds=byfold,subgroups=subs,improved_folds=wins,
        candidate_beats_zero=criteria['beats_zero'],criteria={k:bool(v) for k,v in criteria.items()},
        passes_adoption_gate=bool(all(criteria.values())),mae_change_bp=ma['mae_bp']-mb['mae_bp'])


def summarise(predictions,fits,calibrations):
    scores,contrasts,diagnostics=[],[],[]
    for horizon in (5,30):
        cohorts={}
        for name in REFERENCES+NEW_MODELS:
            rows=predictions.filter(pc.and_(pc.equal(predictions['horizon_s'],horizon),pc.equal(predictions['model'],name)))
            cohorts[name]=rows
            y,p=rows['actual_bp'].to_numpy(),rows['prediction_bp'].to_numpy()
            for group,mask,weights in old.groups(rows):
                if mask.any():scores.append(dict(horizon_s=horizon,model=name,group=group,**basic_metrics(y[mask],p[mask],weights[mask] if weights is not None else None)))
            folds=rows['fold'].to_numpy()
            for fold in (1,2,3):
                fm=folds==fold
                groups=[('prediction_negative',p<0),('prediction_zero',p==0),('prediction_positive',p>0),('below_tail',~rows['tail'].to_numpy()),('above_tail',rows['tail'].to_numpy())]
                for col in ('spread_state','past_move_state'):
                    groups.extend((f'{col}_{state}',rows[col].to_numpy()==state) for state in range(3))
                for group,mask in groups:
                    mask=mask&fm
                    diagnostics.append(dict(model=name,horizon_s=horizon,fold=fold,group=group,n=int(mask.sum()),metrics=basic_metrics(y[mask],p[mask]) if mask.any() else None))
        for candidate,reference in PAIRS:
            contrasts.append(dict(horizon_s=horizon,candidate=candidate,reference=reference,**contrast(cohorts[candidate],cohorts[reference])))
    def both(a,b):
        return all(next(x for x in contrasts if (x['candidate'],x['reference'],x['horizon_s'])==(a,b,h))['passes_adoption_gate'] for h in (5,30))
    qualified=[]
    for family in ('C','T'):
        if both(family+'_perp','perp_flow') and both(family+'_perp',family+'_spot'):
            qualified.append(family+'_perp')
        elif both(family+'_spot','spot_pressure'):
            qualified.append(family+'_spot')
    return dict(scores=scores,contrasts=contrasts,calibration=calibrations,error_diagnostics=diagnostics,
                fits=fits,recommendation=qualified[0] if qualified else 'retain_existing',
                qualified_candidates=qualified,config=CONFIG,
                interpretation='EXPLORATORY reused development; no independent replication or holdout evaluation')


def verify_protected(root,protected):
    for name,expected in protected.items():
        live.require_hash(root/name,expected)


def release(root,output):
    root,output=Path(root).resolve(),Path(output)
    start=live.load(root/'.runtime/E007-work/start.json')
    verify_protected(root,start['protected_sha256'])
    payload=dict(created_utc=utc(),config=CONFIG,protected=start,
        versions={n:version(n) for n in DEPENDENCIES},
        source_sha256={n:q.digest(root/n) for n in ['calibration_extension.py','tests/test_calibration_extension.py','setup.py']},
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip())
    r.save_json(output,payload)
    return payload


def run(root,release_path,release_sha,output):
    root,release_path,output=Path(root).resolve(),Path(release_path),Path(output)
    live.require_hash(release_path,release_sha)
    frozen=live.load(release_path)
    if frozen['config']!=CONFIG or frozen['versions']!={n:version(n) for n in DEPENDENCIES}:
        raise ValueError('Frozen configuration/environment changed')
    verify_protected(root,frozen['protected']['protected_sha256'])
    verify_protected(root,frozen['source_sha256'])
    if output.exists():raise FileExistsError('Preserve prior E007 output')
    attempt=root/'.runtime/live-extension-E007-attempt.json'
    if attempt.exists():raise FileExistsError('Preserve exclusive E007 attempt; no silent rerun')
    plan,grid,_,_=old.load_bound_inputs(root)
    original=q.guarded_read(root/old.E001/'development_predictions.parquet',plan.development_end_us)
    r.save_json(attempt,dict(status='STARTED',started_utc=utc(),release_sha256=release_sha,output=str(output)))
    output.mkdir(parents=True)
    (output/'models').mkdir()
    # A failure preserves STARTED and partial artifacts; never silently retry.
    predictions,fits,calibrations,oof=evaluate(grid,plan,original,output/'models')
    report=summarise(predictions,fits,calibrations)
    pq.write_table(predictions,output/'predictions.parquet',compression='zstd')
    if oof is not None:pq.write_table(oof,output/'inner_predictions.parquet',compression='zstd')
    verify_protected(root,frozen['protected']['protected_sha256'])
    report.update(experiment='E007',completed_utc=utc(),release_sha256=release_sha,
                  source_commit=frozen['source_commit'],holdout_value_reads=0,
                  predictions_sha256=q.digest(output/'predictions.parquet'),
                  inner_predictions_sha256=q.digest(output/'inner_predictions.parquet') if oof is not None else None,
                  coverage=live.load(root/old.E001/'report.json')['coverage'])
    r.save_json(output/'report.json',report)
    status=live.load(attempt)
    status.update(status='COMPLETE',completed_utc=utc(),report_sha256=q.digest(output/'report.json'))
    attempt.write_text(__import__('json').dumps(status,indent=2)+'\n')
    print('E007 completed:',report['recommendation'],flush=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['release','run'])
    parser.add_argument('--root',default='.')
    parser.add_argument('--output',required=True)
    parser.add_argument('--release')
    parser.add_argument('--release-sha')
    args=parser.parse_args()
    if args.action=='release':release(args.root,args.output)
    else:
        if not args.release or not args.release_sha:parser.error('run needs --release and --release-sha')
        run(args.root,args.release,args.release_sha,args.output)


if __name__=='__main__':main()
