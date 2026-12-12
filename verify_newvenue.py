"""Independent saved-output arithmetic and artifact checks for E010; no fits."""
from pathlib import Path
import json
import pickle
import numpy as np
import pyarrow.parquet as pq
import newvenue_data as d
import newvenue_research as e
import live_quality as q


def verify(root=Path('.')):
    root=Path(root);out=root/'.runtime/E010-results'
    release=json.loads((root/'.runtime/E010-release.json').read_text());report=json.loads((out/'report.json').read_text())
    if q.digest(root/'.runtime/research-plan.json')!=q.PLAN_SHA:raise ValueError('Plan changed')
    for p,h in {**release['protected'],**release['source_sha256']}.items():
        if q.digest(root/p)!=h:raise ValueError('Protected content changed: '+p)
    f=pq.ParquetFile(out/'prepared/features.parquet')
    if d.bounds(f,'ts_local')!=(d.START,d.END-d.S):raise ValueError('Prepared window changed')
    table=f.read();values={k:table[k].to_numpy() for k in table.column_names};ts=values['ts_local'];eligible=values['eligible']
    np.testing.assert_array_equal(ts,np.arange(d.START,d.END,d.S))
    for h in (5,30):
        index=np.flatnonzero(eligible);np.testing.assert_allclose(values[f'y_{h}s'][index],1e4*np.log(values['spot_mid'][index+h]/values['spot_mid'][index]),rtol=0,atol=1e-12)
    p=pq.ParquetFile(out/'predictions.parquet')
    lo,hi=d.bounds(p,'ts_local')
    if lo<d.FOLDS[0][0] or hi+30*d.S>=d.END:raise ValueError('Prediction boundary')
    p=p.read();x={k:p[k].to_numpy() for k in p.column_names};checked=0
    for row in report['scores']:
        h,name,fold=row['horizon_s'],row['model'],row['fold'];use=(x['horizon_s']==h)&(x['model']==name)
        if fold!='pooled':use &= x['fold']==fold
        y=x['actual_bp'][use];pred=x['prediction_bp'][use]
        assert len(y)==row['n']
        np.testing.assert_allclose(row['rmse_bp'],np.sqrt(np.mean((y-pred)**2)),rtol=1e-13)
        np.testing.assert_allclose(row['mae_bp'],np.mean(np.abs(y-pred)),rtol=1e-13)
        for threshold,z in row['directional'].items():
            moves=np.abs(y)>float(threshold);assert moves.sum()==z['n']
            if moves.any():np.testing.assert_allclose(z['accuracy'],np.mean(np.sign(y[moves])==np.sign(pred[moves])))
        checked+=1
    for row in report['fits']:
        path=Path(row['artifact']);assert q.digest(path)==row['sha256']
        h,name,fold=row['horizon_s'],row['model'],row['fold'];a,b=d.FOLDS[fold-1]
        train=eligible&(ts+30*d.S<a);valid=eligible&(ts>=a)&(ts+30*d.S<b)
        assert train.sum()==row['train_n'] and valid.sum()==row['validation_n']
        assert ts[train].max()+30*d.S<a and ts[valid].max()+30*d.S<b
        use=(x['horizon_s']==h)&(x['model']==name)&(x['fold']==fold)
        np.testing.assert_array_equal(x['ts_local'][use],ts[valid])
        with path.open('rb') as handle:fitted=pickle.load(handle)
        fields=row['features'];xx=np.column_stack([values[n][valid] for n in fields])
        np.testing.assert_allclose(e.predict(e.models()[name][0],fitted,xx),x['prediction_bp'][use],rtol=1e-12,atol=1e-12)
    rows=report['contrasts'];running=0.
    for rank,i in enumerate(np.argsort([row['p'] for row in rows])):
        running=max(running,(len(rows)-rank)*rows[i]['p']);assert rows[i]['holm_p']==min(1.,running)
    for row in rows:
        h=row['horizon_s'];a=(x['horizon_s']==h)&(x['model']==row['candidate']);b=(x['horizon_s']==h)&(x['model']==row['reference'])
        for field in ('ts_local','fold','actual_bp','tail'):np.testing.assert_array_equal(x[field][a],x[field][b])
        gain=(x['actual_bp'][a]-x['prediction_bp'][b])**2-(x['actual_bp'][a]-x['prediction_bp'][a])**2
        np.testing.assert_allclose(gain.mean(),row['mse_gain'],rtol=1e-12,atol=1e-12)
        for fold in (1,2,3):np.testing.assert_allclose(gain[x['fold'][a]==fold].mean(),row['fold_mse_gains'][fold-1],rtol=1e-12,atol=1e-12)
    hourly=[]
    for hour in range(24):
        mask=(ts>=d.START+hour*3600*d.S)&(ts<d.START+(hour+1)*3600*d.S)
        hourly.append(int(eligible[mask].sum()))
    result={'kind':'real saved-output verification; zero fits and zero holdout reads','score_groups':checked,
        'reproduced_model_predictions':len(report['fits']),'contrasts':len(rows),'hourly_eligible_seconds':hourly,
        'report_sha256':q.digest(out/'report.json'),'predictions_sha256':q.digest(out/'predictions.parquet'),
        'protected_files':len(release['protected']),'release_sha256':q.digest(root/'.runtime/E010-release.json')}
    q.save(root/'.runtime/E010-work/verification.json',result);return result


if __name__=='__main__':print(json.dumps(verify(),indent=2))
