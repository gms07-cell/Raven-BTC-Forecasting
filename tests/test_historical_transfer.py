"""Synthetic checks only; no saved market data or model claims."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import historical_transfer as h

class TransferTests(unittest.TestCase):
    def raw(self,n=240):
        rng=np.random.default_rng(18)
        raw=dict(depth=rng.uniform(1,10,n),spread=rng.uniform(.1,1,n),queue=rng.uniform(-1,1,n))
        for v in ('spot','perp'):
            raw[v+'_return']=rng.normal(size=(n,2));raw[v+'_total']=rng.uniform(1,4,(n,2))
            raw[v+'_flow']=rng.uniform(-1,1,(n,2));raw[v+'_signed']=raw[v+'_flow']*raw[v+'_total']
        return raw
    def rows(self):
        n=1200;ts=np.arange(n)*h.r.SECOND;fold=np.repeat([1,2,3],400)
        y=np.sin(np.arange(n)*.2)+.2
        rows={}
        for horizon in (5,30):
            for name in h.CONTROLS+tuple('LOCAL_'+m for m in 'SAFL')+('HIST48_S','HIST48_A'):
                p=np.zeros(n) if name=='zero' else y*.1
                rows[horizon,name]=dict(ts_local=ts,fold=fold,actual_bp=y,prediction_bp=p,tail=np.arange(n)%100==0)
        return rows
    def test_registered_family(self):
        self.assertEqual(sum(len(h.pairs(x)) for x in (5,30)),66)
        self.assertEqual(len(h.CANDIDATES),10)
    def test_fixed_purge(self):
        ts=np.arange(100)*h.r.SECOND;tr,va=h.partition(ts,60*h.r.SECOND,90*h.r.SECOND)
        self.assertEqual(ts[tr][-1],29*h.r.SECOND);self.assertEqual(int(va.sum()),30)
        self.assertTrue(np.all(ts[tr]+30*h.r.SECOND<ts[va][0]))
    def test_feature_ladder(self):
        raw=self.raw();sizes={'S':11,'A':13,'F':17,'L':19}
        for m,n in sizes.items():self.assertEqual(h.er.feature_matrix(raw,.1,m)[0].shape,(240,n))
    def test_live_mapping(self):
        raw=self.raw();columns={'spot_bid_qty':raw['depth']*.6,'spot_ask_qty':raw['depth']*.4,'spot_spread_bp':raw['spread'],'spot_queue_imbalance':raw['queue']}
        for v in ('spot','perp'):
            for k,field in [('return','return'),('flow','flow'),('signed','net_volume'),('total','total_volume')]:
                for j,w in enumerate((5,30)):columns[f'{v}_{field}_{w}s']=raw[v+'_'+k][:,j]
        actual=h.raw_live(pa.table(columns))
        for key in raw:np.testing.assert_allclose(actual[key],raw[key])
    def test_train_only_clipping(self):
        raw=self.raw();mask=np.arange(240)<160;y=raw['spot_return'][:,0]
        a=h.er.fit_model('L',[raw],[mask],[y])
        changed={k:v.copy() for k,v in raw.items()}
        for v in changed.values():v[~mask]=1e8
        yy=y.copy();yy[~mask]=-1e9
        b=h.er.fit_model('L',[changed],[mask],[yy])
        self.assertEqual(a.parameters(),b.parameters())
    def test_historical_ridge_equation(self):
        raw=self.raw();m=np.ones(240,bool);y=raw['spot_return'][:,0]
        fit=h.er.fit_model('A',[raw],[m],[y]);x=h.er.feature_matrix(raw,fit.depth_floor,'A')[0]
        x=np.clip(x,fit.lower,fit.upper);z=(x-fit.estimator.mean)/fit.estimator.scale
        coef=np.linalg.solve(z.T@z/240+.01*np.eye(13),z.T@(y-y.mean())/240)
        np.testing.assert_allclose(fit.predict(raw,m),y.mean()+z@coef,atol=1e-12)
    def test_exclusive_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'attempt.json';h.exclusive(p,{'status':'FAILED'})
            with self.assertRaises(FileExistsError):h.exclusive(p,{'status':'RUNNING'})
            self.assertEqual(h.read(p)['status'],'FAILED')
    def test_whole_file_holdout_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'mixed.parquet';pq.write_table(pa.table({'ts_local':[1,2,3],'price':[10.,11.,12.]}),p)
            with self.assertRaises(PermissionError):h.q.guarded_read(p,3)
            self.assertEqual(h.q.guarded_read(p,4).num_rows,3)
    def test_metric_baseline(self):
        s=h.score(np.array([1.,-1.,0.]),np.zeros(3))
        self.assertAlmostEqual(s['rmse_bp'],np.sqrt(2/3));self.assertIsNone(s['calibration_slope'])
    def test_bootstrap_deterministic_and_gap_split(self):
        ts=np.r_[np.arange(400),np.arange(500,900),np.arange(1000,1400)]*h.r.SECOND
        fold=np.repeat([1,2,3],400);gain=np.ones(1200)
        a=h.bootstrap(ts,fold,gain,100);self.assertEqual(a,h.bootstrap(ts,fold,gain,100));self.assertEqual(a['ci95'],[1.,1.])
        self.assertEqual(a['blocks'],6)
    def test_unavailable_accounting(self):
        result=h.summarise(self.rows(),100)
        self.assertEqual(result['evaluated_comparisons'],42);self.assertEqual(result['unavailable_comparisons'],24)
        self.assertEqual(result['cumulative_evaluated'],392)
        self.assertTrue(all(c['holm_p']==1 for c in result['contrasts'] if not c['evaluated']))
    def test_mismatch_rejected(self):
        rows=self.rows();rows[5,'LOCAL_A']['ts_local']=rows[5,'LOCAL_A']['ts_local']+1
        with self.assertRaisesRegex(ValueError,'Unmatched'):h.summarise(rows,10)
    def test_missing_fold_rejected(self):
        with self.assertRaisesRegex(ValueError,'Missing fold'):h.bootstrap(np.arange(10)*h.r.SECOND,np.ones(10),np.ones(10),10)
    def test_new_archive_dates(self):
        import historical_transfer_data as d
        for day in ('2026-12-01','2026-12-04','2025-01-01'):
            with self.assertRaises(PermissionError):d.bounds(day)
        self.assertLess(d.bounds('2026-11-01')[1],1796085600000000)
    def test_wrong_day_archive_rejected_before_values(self):
        import historical_transfer_data as d
        from unittest.mock import patch
        lo,hi=d.bounds('2026-01-01')
        metadata=pa.table(dict(exchange=['binance'],symbol=['BTCUSDT'],timestamp=[hi],local_timestamp=[lo]))
        with patch.object(d.csv,'read_csv',return_value=metadata) as reader:
            with self.assertRaises(PermissionError):d.checked('unused','2026-01-01','binance','quotes')
            self.assertEqual(reader.call_count,1)
            self.assertNotIn('bid_price',reader.call_args.kwargs['convert_options'].include_columns)
    def test_all_registered_comparisons(self):
        rows=self.rows()
        for horizon in (5,30):
            for prefix in ('HISTNEW','MIX'):
                for m in 'SA':rows[horizon,prefix+'_'+m]={k:v.copy() for k,v in rows[horizon,'HIST48_'+m].items()}
        result=h.summarise(rows,10)
        self.assertEqual(result['evaluated_comparisons'],66)
        self.assertEqual(result['cumulative_evaluated'],416)
    def test_missing_features_rejected(self):
        raw=self.raw();raw['perp_return'][0]=np.nan
        with self.assertRaises(ValueError):h.er.fit_model('A',[raw],[np.ones(240,bool)],[np.zeros(240)])

if __name__=='__main__':unittest.main()
