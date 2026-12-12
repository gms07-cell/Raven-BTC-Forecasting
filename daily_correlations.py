"""Registered E009 daily association/lead screen; original holdout inaccessible.

Run with the isolated E009 calendar dependencies. Nine association tests plus
four lead correlations and four fixed-model increments; no parameter search.
"""
from datetime import datetime, timezone
import json
import traceback

import numpy as np
import daily_correlation_data as d

WORK=d.WORK
PERIODS={'discovery':('2018-01-01','2022-12-31'),
         'validation':('2023-01-01','2023-12-31'),
         'later':('2024-01-01','2025-12-31')}
PLAN_SHA='6f92c060878c4891e370a56316131a491f766b60d4d24d1d47c12ed6352dc24d'
B=10000;BLOCK=10;SEED=9009


def subset(rows,period):
    lo,hi=PERIODS.get(period,(str(period)+'-01-01',str(period)+'-12-31'))
    return [r for r in rows if lo<=r['start'] and r['date']<=hi]


def pearson(x,y):
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
    if len(x)<3 or np.std(x)==0 or np.std(y)==0:return None
    return float(np.corrcoef(x,y)[0,1])


def ranks(x):
    _,inv,count=np.unique(x,return_inverse=True,return_counts=True)
    return (np.cumsum(count)-(count+1)/2)[inv]


def correlations(rows):
    x=[r['x'] for r in rows];y=[r['btc'] for r in rows]
    return {'n':len(rows),'pearson':pearson(x,y),'spearman':pearson(ranks(x),ranks(y))}


def bootstrap(x,y=None,*,draws=B,block=BLOCK,seed=SEED):
    """Circular moving blocks; centered-bootstrap p is approximate, not exact."""
    x=np.asarray(x,dtype=float);y=None if y is None else np.asarray(y,dtype=float)
    n=len(x)
    estimate=float(x.mean()) if y is None and n else pearson(x,y) if y is not None else None
    if n<30 or estimate is None:return {'estimate':estimate,'ci95':None,'p':1.0,'n':n}
    rng=np.random.default_rng(seed);values=[]
    for offset in range(0,draws,128):
        m=min(128,draws-offset)
        starts=rng.integers(0,n,size=(m,(n+block-1)//block))
        idx=((starts[:,:,None]+np.arange(block))%n).reshape(m,-1)[:,:n]
        a=x[idx]
        if y is None:vals=a.mean(axis=1)
        else:
            b=y[idx];a=a-a.mean(axis=1,keepdims=True);b=b-b.mean(axis=1,keepdims=True)
            den=np.sqrt((a*a).sum(axis=1)*(b*b).sum(axis=1))
            vals=np.divide((a*b).sum(axis=1),den,out=np.zeros(m),where=den>0)
        values.extend(vals.tolist())
    values=np.asarray(values)
    extreme=values-estimate>=estimate if y is None else np.abs(values-estimate)>=abs(estimate)
    return {'estimate':estimate,'ci95':np.quantile(values,[.025,.975]).tolist(),
            'p':float((1+extreme.sum())/(draws+1)),'n':n}


def holm(ps):
    order=np.argsort(ps);out=np.ones(len(ps));last=0.
    for i,j in enumerate(order):
        last=max(last,min(1.,(len(ps)-i)*ps[j]));out[j]=last
    return out.tolist()


def weekly(rows,name):
    selected={}
    for r in rows:
        day=datetime.fromisoformat(r['date']).date();iso=day.isocalendar()
        selected[(iso.year,iso.week)]=r
    points=sorted(selected.values(),key=lambda r:r['date']);out=[]
    for a,b in zip(points,points[1:]):
        gap=(datetime.fromisoformat(b['date'])-datetime.fromisoformat(a['date'])).days
        if not 4<=gap<=10:continue
        out.append({'start':a['date'],'date':b['date'],
                    'x':d.transform(name,b['x_level'],a['x_level']),
                    'btc':float(np.log(b['btc_level']/a['btc_level']))})
    return out


def lead_rows(rows):
    out=[]
    for a,b in zip(rows,rows[1:]):
        if a['date']!=b['start']:continue
        out.append({'start':a['start'],'origin':a['date'],'date':b['date'],
                    'x':a['x'],'last_btc':a['btc'],'btc':b['btc']})
    return out


def fit_ridge(rows,augmented):
    names=['last_btc','x'] if augmented else ['last_btc']
    x=np.array([[r[k] for k in names] for r in rows]);y=np.array([r['btc'] for r in rows])
    mu=x.mean(axis=0);scale=x.std(axis=0);scale=np.where(scale>0,scale,1.)
    z=np.column_stack([np.ones(len(x)),(x-mu)/scale]);pen=np.eye(z.shape[1]);pen[0,0]=0
    weights=np.linalg.solve(z.T@z+pen,z.T@y)
    return {'names':names,'mean':mu.tolist(),'scale':scale.tolist(),'weights':weights.tolist()}


def predict(model,rows):
    x=np.array([[r[k] for k in model['names']] for r in rows])
    return np.column_stack([np.ones(len(x)),(x-np.array(model['mean']))/np.array(model['scale'])])@np.array(model['weights'])


def score_prediction(rows,baseline,augmented):
    if not rows:return None
    y=np.array([r['btc'] for r in rows]);p0=predict(baseline,rows);p1=predict(augmented,rows)
    e0=y-p0;e1=y-p1;saving=e0*e0-e1*e1
    rm0=float(np.sqrt(np.mean(e0*e0)));rm1=float(np.sqrt(np.mean(e1*e1)))
    return {'n':len(y),'baseline_rmse':rm0,'augmented_rmse':rm1,'zero_rmse':float(np.sqrt(np.mean(y*y))),
            'rmse_gain_pct':100*(rm0-rm1)/rm0,'mse_saving':float(saving.mean()),
            'baseline_mae':float(np.mean(abs(e0))),'augmented_mae':float(np.mean(abs(e1)))}


def same_sign(a,b):return a is not None and b is not None and a*b>0


def analyse(frames,audit):
    report={'protocol':'D045/E009','periods':PERIODS,'assets':{},'claims':[],
            'counts':{'new_primary':17,'cumulative_primary':273,'prior_inner_trials':144,'prior_adaptive_allocation':1},
            'limitations':['Historical daily associations do not establish 5s/30s predictive value.',
                'Later crypto years already inspected in prior research; chronological check is not virgin replication.',
                'Latest-vintage sources and varying source clocks; macro pairs excluded from operational lead testing.',
                'Bootstrap block length10 is a fixed approximation; no causality claim.']}
    saved_predictions=[]
    for i,name in enumerate(d.ASSETS):
        rows=frames[name];train=subset(rows,'discovery');later=subset(rows,'later')
        item={'alignment':audit[name], 'by_period':{p:correlations(subset(rows,p)) for p in PERIODS},
              'by_year':{str(y):correlations(subset(rows,y)) for y in range(2018,2026)}}
        threshold=float(np.quantile([abs(r['btc']) for r in train],.98))
        item['robustness']={'training_btc_abs98':threshold,
            'tail_trimmed_later':correlations([r for r in later if abs(r['btc'])<=threshold]),
            'weekly_later':correlations(subset(weekly(rows,name),'later'))}
        infer=bootstrap([r['x'] for r in later],[r['btc'] for r in later],seed=SEED+i)
        item['association_inference']=infer
        report['claims'].append({'asset':name,'kind':'association','p':infer['p']})
        if name in d.COMPATIBLE:
            lead=lead_rows(rows);training=subset(lead,'discovery');future=subset(lead,'later')
            item['lead_correlations']={p:correlations(subset(lead,p)) for p in PERIODS}
            leadinf=bootstrap([r['x'] for r in future],[r['btc'] for r in future],seed=SEED+100+i)
            item['lead_inference']=leadinf
            report['claims'].append({'asset':name,'kind':'lead','p':leadinf['p']})
            if len(training)<100 or len(future)<50:raise ValueError('insufficient forecast sample')
            base=fit_ridge(training,False);aug=fit_ridge(training,True)
            item['models']={'baseline':base,'augmented':aug,'training_n':len(training)}
            item['prediction']={p:score_prediction(subset(lead,p),base,aug) for p in ['validation','later',2024,2025]}
            for p in ('validation','later'):
                group=subset(lead,p);p0=predict(base,group);p1=predict(aug,group)
                for row,v0,v1 in zip(group,p0,p1):
                    saved_predictions.append(dict(asset=name,period=p,**row,baseline=float(v0),augmented=float(v1)))
            yy=np.array([r['btc'] for r in future]);error0=yy-predict(base,future);error1=yy-predict(aug,future)
            minf=bootstrap(error0**2-error1**2,seed=SEED+200+i)
            item['prediction_inference']=minf
            report['claims'].append({'asset':name,'kind':'prediction_increment','p':minf['p']})
        report['assets'][name]=item
    assert len(report['claims'])==17
    for claim,padj in zip(report['claims'],holm([r['p'] for r in report['claims']])):
        claim['holm_p']=padj;claim['cumulative_bonferroni_p']=min(1.,273*claim['p'])
    for name,item in report['assets'].items():
        related={r['kind']:r for r in report['claims'] if r['asset']==name}
        r=item['by_period']['later']['pearson'];rob=item['robustness']
        checks={'magnitude':r is not None and abs(r)>=.15,
                'discovery_sign':same_sign(r,item['by_period']['discovery']['pearson']),
                'validation_sign':same_sign(r,item['by_period']['validation']['pearson']),
                '2024_sign':same_sign(r,item['by_year']['2024']['pearson']),
                '2025_sign':same_sign(r,item['by_year']['2025']['pearson']),
                'weekly_sign':same_sign(r,rob['weekly_later']['pearson']),
                'trimmed_sign':same_sign(r,rob['tail_trimmed_later']['pearson']),
                'holm':related['association']['holm_p']<.05}
        item['collection_gate']={'checks':checks,'pass':all(checks.values()),
                                 'context_only':name not in d.COMPATIBLE}
        if name in d.COMPATIBLE:
            pr=item['prediction'];v=pr['validation'];l=pr['later']
            checks={'validation_rmse':v['rmse_gain_pct']>=.1 and v['mse_saving']>0,
                    'later_rmse':l['rmse_gain_pct']>=.1 and l['mse_saving']>0,
                    'both_years':pr[2024]['mse_saving']>0 and pr[2025]['mse_saving']>0,
                    'mae':l['augmented_mae']<=l['baseline_mae'],
                    'holm':related['prediction_increment']['holm_p']<.05}
            item['predictive_gate']={'checks':checks,'pass':all(checks.values())}
    common=set.intersection(*(set((r['start'],r['date']) for r in frames[k]) for k in ['NASDAQCOM','SP500','GLD']))
    report['equity_common_later']={k:correlations([r for r in subset(frames[k],'later') if (r['start'],r['date']) in common])
                                 for k in ['NASDAQCOM','SP500','GLD']}
    return report,saved_predictions


def run():
    release=json.loads((WORK/'release.json').read_text())
    for name,expected in release['sources'].items():
        if d.sha(d.ROOT/name)!=expected:raise ValueError('frozen E009 source mismatch')
    if d.sha(d.ROOT/'.runtime/research-plan.json')!=PLAN_SHA:raise ValueError('original plan changed')
    if d.sha(d.DAILY/'manifest.json')!=release['daily_manifest']:raise ValueError('daily manifest changed')
    if d.sha(d.CANDLES/'manifest.json')!=release['candle_manifest']:raise ValueError('candle manifest changed')
    attempt=WORK/'attempt.json'
    with attempt.open('x') as f:json.dump({'status':'RUNNING','started':datetime.now(timezone.utc).isoformat()},f)
    try:
        data,candles,provenance=d.load_inputs();schedule=d.session_closes()
        calendar={str(day):ts for day,ts in schedule.items()}
        (WORK/'calendar.json').write_text(json.dumps(calendar,indent=2))
        frames,audit=d.align(data,candles,schedule)
        (WORK/'aligned.json').write_text(json.dumps(frames,allow_nan=False))
        report,pred=analyse(frames,audit)
        report.update(input_hashes=provenance,release=release,calendar_sha256=d.sha(WORK/'calendar.json'),
                      completed_utc=datetime.now(timezone.utc).isoformat())
        (WORK/'predictions.json').write_text(json.dumps(pred,allow_nan=False))
        (WORK/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
        attempt.write_text(json.dumps({'status':'COMPLETE','report_sha256':d.sha(WORK/'report.json'),
            'aligned_sha256':d.sha(WORK/'aligned.json'),'predictions_sha256':d.sha(WORK/'predictions.json')},indent=2))
        print('E009 complete; report SHA',d.sha(WORK/'report.json'))
    except BaseException as exc:
        attempt.write_text(json.dumps({'status':'FAILED','error_type':type(exc).__name__,'traceback':traceback.format_exc()},indent=2))
        raise


if __name__=='__main__':run()
