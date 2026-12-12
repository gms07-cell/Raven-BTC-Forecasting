"""D058: finite, descriptive audit of already-scored forecasts. No fitting API.

Only three frozen prediction files and the inspected E010 feature cache are
readable. File hashes and complete timestamp bounds are checked before values.
Diagnostic subsets/calibration slopes are not new executable forecasting rules.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

S = 1_000_000
OLD_START = 1796189280000000
OLD_END = 1796292960000000
START = 1796409900000000
END = 1796496300000000
FOLDS = [(START + a * 3600 * S, START + b * 3600 * S)
         for a, b in ((12, 16), (16, 20), (20, 24))]
PLAN_SHA = '6f92c060878c4891e370a56316131a491f766b60d4d24d1d47c12ed6352dc24d'
INPUTS = {
    'old': ('.runtime/E007-results/predictions.parquet',
            'd8975f4a75e6e057230fbcef8b302abaac8cb8fffd1a116809ce39b831e1f7b0', OLD_START, OLD_END, 30),
    'new': ('.runtime/E010-results/predictions.parquet',
            '9b798a6071d398b3ef23e269259fb03d2fd82a59b9f9d13eb5d2079807b30b43', FOLDS[0][0], END, 30),
    'adaptive': ('.runtime/E012-results/predictions.parquet',
                 'c03ed96c1fb80e349e10063fb7895db5f4de8891e5338e8f2c9c6d308b595685', FOLDS[0][0], END, 30),
    'features': ('.runtime/E010-results/prepared/features.parquet',
                 '79c28a31455477261b790a09339728e11c4c650c4be5d262f5af877b318bf21c', START, END, 0),
}
REPORTS = {
    'old': ('.runtime/E007-results/report.json', 'e28d38ad3c6cd31c51586b85b2f08d43633b3f4b534eaa64fce41f7bcd812df4'),
    'new': ('.runtime/E010-results/report.json', 'fb9a85b7c16ff12ac00794d3c3d1c6852c048e27ce25d80af8bbfc8de6d86a30'),
    'adaptive': ('.runtime/E012-results/report.json', '7fb233e8abe6689caaa265a8de97d95ba170297d4049d2702666f398045df7c2'),
    'release': ('.runtime/E010-release.json', '3f47596c77e9994679944fef6cae4e4efcd2ba87cff6a0f5a6daffa676176231'),
}
ALIASES = {'perp_flow': 'H3', 'spot_pressure': 'H2', 'momentum': 'H1'}
FIELDS = ['spot_return_5s', 'spot_return_30s', 'spot_spread_bp',
          'spot_queue_imbalance', 'spot_flow_5s', 'spot_flow_30s',
          'perp_flow_5s', 'perp_flow_30s'] + [
    f'{venue}_{suffix}' for venue in ('coinbase', 'kraken') for suffix in
    ('return_1s', 'return_3s', 'return_5s', 'return_15s', 'return_30s',
     'spread_bp', 'queue_imbalance', 'weighted_mid_bp')]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def check_bounds(pf, lo, hi, target_seconds=0):
    """All row groups must be safe before any market column is decoded."""
    index = pf.schema_arrow.get_field_index('ts_local')
    if index < 0 or pf.metadata.num_row_groups == 0:
        raise PermissionError('Missing timestamp metadata')
    for i in range(pf.metadata.num_row_groups):
        group = pf.metadata.row_group(i)
        stats = group.column(index).statistics
        if (stats is None or not stats.has_min_max or stats.null_count != 0
                or stats.num_values != group.num_rows):
            raise PermissionError('Incomplete timestamp metadata')
        if stats.min < lo or stats.max + target_seconds * S >= hi:
            raise PermissionError('Whole file or target touches an excluded date')


def guarded_table(root, key):
    name, expected, lo, hi, horizon = INPUTS[key]
    path = Path(root) / name
    if digest(path) != expected:
        raise ValueError('Frozen input hash changed: ' + name)
    pf = pq.ParquetFile(path)
    check_bounds(pf, lo, hi, horizon)
    table = pf.read()
    table.validate(full=True)
    return {name: table[name].to_numpy() for name in table.column_names}


def correlation(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 1 and np.std(a) > 0 and np.std(b) > 0 else None


def metrics(y, p):
    """Exact squared-error identity; slopes are hindsight diagnostics only."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    if y.shape != p.shape or y.ndim != 1 or not np.isfinite([y, p]).all():
        raise ValueError('Expected matched finite one-dimensional forecasts')
    if not len(y):
        return None
    my, mp = float(y.mean()), float(p.mean())
    varp = float(np.var(p))
    cov = float(np.mean((y - my) * (p - mp)))
    energy, cross = float(np.mean(p * p)), float(2 * np.mean(y * p))
    zero, mse = float(np.mean(y * y)), float(np.mean((y - p) ** 2))
    np.testing.assert_allclose(mse - zero, energy - cross, atol=1e-9, rtol=1e-10)
    nonzero = y != 0
    directional = nonzero & (p != 0)
    recalls = [float(np.mean(np.sign(p[y * sign > 0]) == sign))
               for sign in (-1, 1) if np.any(y * sign > 0)]
    return dict(n=len(y), rmse_bp=float(np.sqrt(mse)), zero_rmse_bp=float(np.sqrt(zero)),
                rmse_gain_percent=100 * (1 - float(np.sqrt(mse / zero))) if zero else None,
                mse_excess_bp2=mse-zero, prediction_energy_bp2=energy,
                twice_target_prediction_bp2=cross, prediction_variance_bp2=varp,
                twice_covariance_bp2=2*cov, mean_component_bp2=mp*mp-2*my*mp,
                actual_mean_bp=my, prediction_mean_bp=mp, bias_bp=mp-my,
                actual_std_bp=float(np.std(y)), prediction_std_bp=float(np.std(p)),
                pearson=correlation(y, p), slope=cov/varp if varp else None,
                intercept_bp=my-cov/varp*mp if varp else None,
                origin_slope=float(np.mean(y*p))/energy if energy else None,
                mae_bp=float(np.mean(np.abs(y-p))), zero_mae_bp=float(np.mean(np.abs(y))),
                up_fraction=float(np.mean(y > 0)), down_fraction=float(np.mean(y < 0)),
                flat_fraction=float(np.mean(y == 0)),
                nonzero_direction_n=int(nonzero.sum()), directional_n=int(directional.sum()),
                sign_accuracy=float(np.mean(np.sign(y[nonzero]) == np.sign(p[nonzero]))) if nonzero.any() else None,
                conditional_sign_accuracy=float(np.mean(np.sign(y[directional]) == np.sign(p[directional]))) if directional.any() else None,
                balanced_accuracy=float(np.mean(recalls)) if len(recalls) == 2 else None,
                abs_target_quantiles_bp={str(q):float(np.quantile(np.abs(y), q)) for q in (.5,.9,.99,.999)},
                max_abs_target_bp=float(np.max(np.abs(y))))


def path_summary(ts, mid):
    good = np.isfinite(mid) & (mid > 0)
    ts, mid = ts[good], mid[good]
    if len(mid) < 2:
        return None
    draw = mid / np.maximum.accumulate(mid) - 1
    trough = int(np.argmin(draw)); peak = int(np.argmax(mid[:trough+1]))
    return dict(n=len(mid), first_us=int(ts[0]), last_us=int(ts[-1]),
                first_mid=float(mid[0]), last_mid=float(mid[-1]),
                net_percent=float(100*(mid[-1]/mid[0]-1)),
                minimum_mid=float(mid.min()), maximum_mid=float(mid.max()),
                max_drawdown_percent=float(-100*draw[trough]),
                peak_us=int(ts[peak]), trough_us=int(ts[trough]))


def rolling_past_rms(returns, window=60):
    good = np.isfinite(returns)
    total = np.r_[0., np.cumsum(np.where(good, returns**2, 0))]
    count = np.r_[0, np.cumsum(good)]
    out = np.full(len(returns), np.nan)
    if len(returns) >= window:
        rms = np.sqrt(np.maximum(0., (total[window:]-total[:-window])/window))
        out[window-1:] = np.where(count[window:]-count[:-window] == window, rms, np.nan)
    return out


def row_groups(x):
    for h in (5, 30):
        for name in sorted(set(x['model'])):
            use = (x['horizon_s'] == h) & (x['model'] == name)
            yield h, name, {k:v[use] for k,v in x.items()}


def saved_score(report, name, horizon, fold):
    """E007 used named groups; later reports use an explicit fold field."""
    group = 'pooled' if fold == 'pooled' else f'fold_{fold}'
    rows = [s for s in report['scores']
            if s['model'] == name and s['horizon_s'] == horizon
            and (s['fold'] == fold if 'fold' in s else s['group'] == group)]
    if len(rows) != 1:
        raise ValueError('Missing or ambiguous saved score')
    return rows[0]


def validate_predictions(x, features=None):
    checks = 0
    for h, name, rows in row_groups(x):
        t = rows['ts_local']
        if not len(t) or np.any(np.diff(t) <= 0):
            raise ValueError('Unordered or duplicate prediction cohort')
        zero = (x['horizon_s'] == h) & (x['model'] == 'zero')
        for k in ('ts_local', 'fold', 'actual_bp', 'tail'):
            np.testing.assert_array_equal(rows[k], x[k][zero])
        if features is not None:
            fts = features['ts_local']
            ix = np.searchsorted(fts, t)
            np.testing.assert_array_equal(fts[ix], t)
            np.testing.assert_array_equal(rows['actual_bp'], features[f'y_{h}s'][ix])
            for fold, (a, b) in enumerate(FOLDS, 1):
                expected = features['eligible'] & (fts >= a) & (fts+30*S < b)
                np.testing.assert_array_equal(t[rows['fold'] == fold], fts[expected])
        checks += 1
    return checks


def run(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve previous diagnostic output')
    if digest(root/'.runtime/research-plan.json') != PLAN_SHA:
        raise ValueError('Original plan changed')
    reports = {}
    for key, (name, expected) in REPORTS.items():
        if digest(root/name) != expected:
            raise ValueError('Frozen report/release changed: '+name)
        reports[key] = json.loads((root/name).read_text())
    audit_path = root/'.runtime/E010-work/metadata-audit.json'
    if digest(audit_path) != reports['release']['metadata_audit_sha256']:
        raise ValueError('Quality audit changed')
    x = {k:guarded_table(root, k) for k in INPUTS}
    f, old, new, adaptive = (x[k] for k in ('features','old','new','adaptive'))
    ts, eligible = f['ts_local'], f['eligible']
    np.testing.assert_array_equal(ts, np.arange(START, END, S))
    label_checks = []
    for h in (5, 30):
        ix = np.flatnonzero(eligible)
        if np.any(ix+h >= len(ts)):
            raise ValueError('Eligible label crosses window')
        expected = 1e4*np.log(f['spot_mid'][ix+h]/f['spot_mid'][ix])
        np.testing.assert_allclose(expected, f[f'y_{h}s'][ix], rtol=0, atol=1e-12)
        label_checks.append(dict(horizon_s=h, n=len(ix), max_error=float(np.max(np.abs(expected-f[f'y_{h}s'][ix])))))
    cohort_checks = sum(validate_predictions(xx, f if key != 'old' else None)
                        for key, xx in (('old',old),('new',new),('adaptive',adaptive)))
    shared = sorted(set(new['model']) & set(adaptive['model']))
    for name in shared:
        for k in new:
            np.testing.assert_array_equal(new[k][new['model']==name], adaptive[k][adaptive['model']==name])
    scores, subsets, hours, paths, target_regimes, drift, activity = [], [], [], [], [], [], []
    score_checks = 0
    for dataset, data in (('old',old),('new',new),('adaptive',adaptive)):
        for h, name, rows in row_groups(data):
            for fold in ('pooled',1,2,3):
                mask = np.ones(len(rows['ts_local']),bool) if fold == 'pooled' else rows['fold']==fold
                m = metrics(rows['actual_bp'][mask], rows['prediction_bp'][mask])
                saved = saved_score(reports[dataset], name, h, fold)
                for field in ('rmse_bp','mae_bp'):
                    np.testing.assert_allclose(m[field],saved[field],rtol=1e-12,atol=1e-12)
                score_checks += 1
                scores.append(dict(dataset=dataset, model=ALIASES.get(name,name), horizon_s=h, fold=fold, **m))
            if dataset == 'adaptive' and name in shared:
                continue
            n = len(rows['actual_bp'])
            for group, mask in [('saved_training_tail',rows['tail']),('outside_training_tail',~rows['tail']),
                                ('actual_up',rows['actual_bp']>0),('actual_down',rows['actual_bp']<0),('actual_flat',rows['actual_bp']==0)]:
                m = metrics(rows['actual_bp'][mask], rows['prediction_bp'][mask])
                subsets.append(dict(dataset=dataset, model=ALIASES.get(name,name), horizon_s=h, group=group,
                                    n=int(mask.sum()), metrics=m,
                                    mse_excess_contribution_bp2=m['mse_excess_bp2']*mask.sum()/n if m else 0.,
                                    zero_error_share=float(np.sum(rows['actual_bp'][mask]**2)/np.sum(rows['actual_bp']**2))))
            hour_ids = rows['ts_local']//(3600*S)
            for hour in np.unique(hour_ids):
                mask=hour_ids==hour
                m=metrics(rows['actual_bp'][mask], rows['prediction_bp'][mask])
                hours.append(dict(dataset=dataset, model=ALIASES.get(name,name), horizon_s=h,
                                  start_us=int(hour*3600*S), **m,
                                  mse_excess_contribution_bp2=m['mse_excess_bp2']*mask.sum()/n))
    periods=[('whole_day',START,END),('initial_training',START,FOLDS[0][0]),('validation',FOLDS[0][0],END)]
    periods += [(f'fold{fold}',a,b) for fold,(a,b) in enumerate(FOLDS,1)]
    for period,a,b in periods:
        use=(ts>=a)&(ts<b)
        paths.append(dict(period=period, **path_summary(ts[use],f['spot_mid'][use])))
        for h in (5,30):
            valid=use&eligible&(ts+30*S<b)
            target_regimes.append(dict(period=period,horizon_s=h,**metrics(f[f'y_{h}s'][valid],np.zeros(valid.sum()))))
    past_vol=rolling_past_rms(f['spot_return_1s'])
    for fold,(a,b) in enumerate(FOLDS,1):
        train=eligible&(ts+30*S<a); valid=eligible&(ts>=a)&(ts+30*S<b)
        for name in FIELDS:
            t,v=f[name][train],f[name][valid]
            low,high=np.quantile(t,[.001,.999])
            item=dict(fold=fold,feature=name,train_n=int(train.sum()),validation_n=int(valid.sum()),
                      train_mean=float(t.mean()),validation_mean=float(v.mean()),train_std=float(t.std()),validation_std=float(v.std()),
                      std_ratio=float(v.std()/t.std()) if t.std() else None,
                      outside_training_001_999_fraction=float(np.mean((v<low)|(v>high))),
                      note='Descriptive distribution bounds; not an assertion that this field was clipped by the fitted model')
            item['correlations']={str(h):dict(train=correlation(t,f[f'y_{h}s'][train]),validation=correlation(v,f[f'y_{h}s'][valid])) for h in (5,30)}
            drift.append(item)
        cuts=np.quantile(past_vol[train&np.isfinite(past_vol)],[1/3,2/3])
        for dataset,data in (('new',new),('adaptive',adaptive)):
            for h,name,rows in row_groups(data):
                if dataset=='adaptive' and name in shared:continue
                ix=np.searchsorted(ts,rows['ts_local']);vol=past_vol[ix]
                for group,volmask in [('low',vol<=cuts[0]),('middle',(vol>cuts[0])&(vol<=cuts[1])),('high',vol>cuts[1]),('unavailable',~np.isfinite(vol))]:
                    use=(rows['fold']==fold)&volmask
                    activity.append(dict(dataset=dataset,fold=fold,horizon_s=h,model=name,group=group,
                                         training_cuts=cuts.tolist(),metrics=metrics(rows['actual_bp'][use],rows['prediction_bp'][use])))
    report=dict(decision='D058',kind='Exploratory saved-prediction diagnostics, not an independent validation or new model search',
                created_utc=datetime.now(timezone.utc).isoformat(),new_fits=0,new_primary_comparisons=0,holdout_value_reads=0,
                current_depth_eth_value_reads=0,source_sha256=digest(Path(__file__)),
                inputs={k:dict(path=v[0],sha256=v[1]) for k,v in INPUTS.items()},
                verification=dict(score_groups=score_checks,cohorts=cohort_checks,label_checks=label_checks,
                                  shared_controls_identical=shared,eligible_seconds=int(eligible.sum()),grid_seconds=len(ts)),
                scores=scores,subsets=subsets,hours=hours,price_paths=paths,target_regimes=target_regimes,
                feature_drift=drift,past_activity=activity,quality=json.loads(audit_path.read_text())['feeds'],
                limitations=['Old and new dates, training lengths and coverage differ; no causal attribution from this comparison.',
                             'The E010 and E012 validation cohort is the same single day.',
                             'Target-defined subgroups and hindsight calibration are descriptive, not deployable filters or corrections.',
                             'Binance spot bookTicker has no source timestamp; subsecond clock/transport effects cannot be ruled out.',
                             'No extra significance tests, threshold search or candidate adoption; 350 evaluated primary comparisons unchanged.'])
    output.mkdir(parents=True,exist_ok=False)
    (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return {'output':str(output/'report.json'),'sha256':digest(output/'report.json'),'verification':report['verification']}


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('.'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    print(json.dumps(run(args.root,args.output),indent=2))
