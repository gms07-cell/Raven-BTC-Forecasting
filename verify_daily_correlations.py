"""Independently recalculate E009 saved-report arithmetic; never refit a model."""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parent
W=ROOT/'.runtime/E009-work'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify():
    attempt=json.loads((W/'attempt.json').read_text())
    assert attempt['status']=='COMPLETE'
    for f in ('report','aligned','predictions'):assert sha(W/(f+'.json'))==attempt[f+'_sha256']
    r=json.loads((W/'report.json').read_text());frames=json.loads((W/'aligned.json').read_text())
    pred=json.loads((W/'predictions.json').read_text());groups=0
    for name,rows in frames.items():
        assert all('2018-01-01'<=row['start']<row['date']<='2025-12-31' for row in rows)
        for period,(lo,hi) in r['periods'].items():
            sample=[row for row in rows if lo<=row['start'] and row['date']<=hi]
            s=r['assets'][name]['by_period'][period]
            assert s['n']==len(sample)
            corr=statistics.correlation([row['x'] for row in sample],[row['btc'] for row in sample])
            assert math.isclose(corr,s['pearson'],abs_tol=1e-12);groups+=1
    by=defaultdict(list)
    for row in pred:
        lo,hi=r['periods'][row['period']]
        assert lo<=row['start']<row['origin']<row['date']<=hi
        by[row['asset'],row['period']].append(row)
    for (name,period),rows in by.items():
        s=r['assets'][name]['prediction'][period]
        base=[row['btc']-row['baseline'] for row in rows];aug=[row['btc']-row['augmented'] for row in rows]
        assert s['n']==len(rows)
        for label,errors in [('baseline',base),('augmented',aug)]:
            assert math.isclose(math.sqrt(statistics.mean(e*e for e in errors)),s[label+'_rmse'],abs_tol=1e-12)
            assert math.isclose(statistics.mean(abs(e) for e in errors),s[label+'_mae'],abs_tol=1e-12)
        assert math.isclose(statistics.mean(b*b-a*a for b,a in zip(base,aug)),s['mse_saving'],abs_tol=1e-15)
        groups+=1
    claims=r['claims'];assert len(claims)==17
    pairs=sorted((x['p'],i) for i,x in enumerate(claims));running=0.
    for rank,(p,i) in enumerate(pairs):
        running=max(running,min(1.,p*(17-rank)))
        assert math.isclose(running,claims[i]['holm_p'])
        assert math.isclose(min(1.,273*p),claims[i]['cumulative_bonferroni_p'])
    release=r['release']
    assert all(sha(ROOT/name)==expected for name,expected in release['sources'].items())
    before=json.loads((W/'before.json').read_text())
    protected={p:sha(ROOT/p)==value for p,value in before.items() if p!='Raven_Model_Research_Record.docx'}
    assert all(protected.values())
    result={'checked_arithmetic_groups':groups,'checked_primary_claims':17,'predictions_checked':len(pred),
            'protected_unchanged':protected,'report_sha256':sha(W/'report.json'),'no_refits':True}
    (W/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':verify()
