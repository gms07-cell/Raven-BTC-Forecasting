"""Synthetic E010 safety/arithmetic tests; no saved live values are read."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import newvenue_data as d
import newvenue_research as e
import microstructure_data as md
import research as r
import live_quality as q


class DataTests(unittest.TestCase):
    def test_whole_file_guard_before_value_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'mixed.parquet'
            pq.write_table(pa.table({'ts_local':[d.PROTECTED_END-1,d.START+1],'ts_exchange':[d.PROTECTED_END-1,d.START+1],'price':[123.,456.]}),p)
            expected={'sha256':q.digest(p),'min_us':d.PROTECTED_END-1,'max_us':d.START+1}
            with patch.object(pq.ParquetFile,'read',side_effect=AssertionError('value read')):
                with self.assertRaises(PermissionError):d.guarded_read(p,'bybit_linear_trade',expected)

    def test_future_boundary_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'mixed.parquet';pq.write_table(pa.table({'ts_local':[d.END-1,d.END],'ts_exchange':[d.END-1,d.END]}),p)
            with patch.object(pq.ParquetFile,'read',side_effect=AssertionError('value read')):
                with self.assertRaises(PermissionError):d.guarded_read(p,'bybit_linear_trade',{'sha256':q.digest(p)})

    def test_source_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'old-source.parquet';pq.write_table(pa.table({'receipt_us':[d.START+1],'source_us':[d.PROTECTED_END-1]}),p)
            with patch.object(pq.ParquetFile,'read',side_effect=AssertionError('value read')):
                with self.assertRaises(PermissionError):d.guarded_read(p,'coinbase_BTC_USD_ticker',{'sha256':q.digest(p)})

    def test_quote_causality_and_staleness(self):
        times=np.array([1,2,4])*d.S;v=np.array([[100,102,2,3],[101,103,2,3],[102,104,2,3]])
        z=d.quote_sample(times,v,[True]*3,times,np.arange(0,8)*d.S)
        self.assertTrue(np.isnan(z[0]).all());self.assertEqual(z[1,0],100)
        self.assertEqual(z[3,0],101);self.assertTrue(np.isnan(z[7]).all())

    def test_invalid_quote_does_not_vanish(self):
        z=d.quote_sample([0,d.S],[[100,102,2,3],[100,99,2,3]],[True]*2,[0,d.S],[d.S])
        self.assertTrue(np.isnan(z).all())

    def test_conflicting_equal_time_is_invalid(self):
        z=d.quote_sample([0,0],[[100,102,2,3],[101,102,2,3]],[True]*2,[0,0],[0])
        self.assertTrue(np.isnan(z).all())

    def test_source_age_at_decision_not_just_receipt(self):
        z=d.quote_sample([2*d.S],[[100,102,2,3]],[True],[0],[3*d.S])
        self.assertTrue(np.isnan(z).all())

    def test_vectorised_quote_matches_reference_fixture(self):
        rng=np.random.default_rng(9);times=np.sort(rng.integers(0,50*d.S,1000));bid=100+rng.uniform(0,1,1000)
        values=np.c_[bid,bid+.1,np.ones(1000),np.ones(1000)]
        rows=[dict(ts_local=int(t),bid_px=b,ask_px=a,bid_qty=bq,ask_qty=aq,quote_status='normal',id_status='forward') for t,(b,a,bq,aq) in zip(times,values)]
        grid=np.arange(50)*d.S
        np.testing.assert_allclose(d.quote_sample(times,values,np.ones(1000,bool),np.full(1000,np.nan),grid),r.quote_grid(rows,grid),equal_nan=True)

    def test_trade_dedup_side_and_conflict(self):
        row=dict(ts_local=d.S,ts_exchange=d.S,agg_id=1,qty=2.,price=100.,is_buyer_maker=True,id_status='forward',missing_agg_ids=0)
        table=pa.Table.from_pylist([row,{**row,'ts_local':d.S+1}]);grid=np.arange(40)*d.S
        flows,good=d.trade_flows(table,grid)
        self.assertEqual(flows[5][5],-1);self.assertTrue(good.all())
        with self.assertRaises(ValueError):d.trade_flows(pa.Table.from_pylist([row,{**row,'qty':3.}]),grid)

    def test_delayed_trade_excludes_bin(self):
        row=dict(ts_local=5*d.S,ts_exchange=d.S,agg_id=1,qty=2.,price=100.,is_buyer_maker=False,id_status='forward',missing_agg_ids=0)
        flows,good=d.trade_flows(pa.Table.from_pylist([row]),np.arange(40)*d.S)
        self.assertFalse(good[5]);self.assertEqual(flows[5][5],0)

    def test_histories_targets_delay_and_future_invariance(self):
        grid=np.arange(200)*d.S;mid=100+np.arange(200)*.01
        quote=np.c_[mid-.01,mid+.01,np.full(200,2),np.ones(200)]
        quotes={p:quote.copy() for p in ('spot','perp','coinbase','kraken')}
        flows={p:{w:np.zeros(200) for w in (5,30)} for p in ('spot','perp')}
        quality=np.ones(200,bool);quality[100]=False
        a=d.build_features(quotes,flows,quality,grid)
        self.assertFalse(a['eligible'][90].as_py());self.assertFalse(a['eligible'][120].as_py())
        self.assertTrue(a['eligible'][140].as_py())
        self.assertAlmostEqual(a['y_5s'][50].as_py(),1e4*np.log(mid[55]/mid[50]))
        self.assertEqual(a['coinbase_return_5s_d2'][50].as_py(),a['coinbase_return_5s'][48].as_py())
        quotes['coinbase'][80:,:2]*=2;b=d.build_features(quotes,flows,quality,grid)
        np.testing.assert_array_equal(a['coinbase_return_5s'].to_numpy()[:80],b['coinbase_return_5s'].to_numpy()[:80])


class ModelTests(unittest.TestCase):
    def test_synthetic_complete_runner_and_exclusive_attempt(self):
        # Exercise every registered pipeline, prediction assembly and report
        # accounting; family fitting itself is tested separately above.
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'.runtime').mkdir();plan=root/'.runtime/research-plan.json';plan.write_text('synthetic plan')
            n=12000;t=d.START+np.arange(n)*d.S;rng=np.random.default_rng(7)
            columns={f:rng.normal(size=n) for _,fields in e.models().values() for f in fields}
            columns.update(ts_local=t,eligible=np.ones(n,bool),y_5s=rng.normal(size=n),y_30s=rng.normal(size=n))
            table=pa.table(columns);folds=[(int(t[i]),int(t[j]) if j<n else int(t[-1]+d.S)) for i,j in [(6000,8000),(8000,10000),(10000,12000)]]
            with patch.object(d,'FOLDS',folds),patch.object(q,'PLAN_SHA',q.digest(plan)),patch.object(d,'prepare',return_value=(table,{'synthetic':True})),patch.object(e,'fit_model',return_value={'synthetic':True}),patch.object(e,'predict',side_effect=lambda kind,model,x:np.zeros(len(x))),patch.object(e,'bootstrap',return_value={'blocks':40,'mse_gain_ci95':[0.,0.],'p':1.}):
                release=root/'release.json';release.write_text(json.dumps({'config':e.config(),'protected':{},'source_sha256':{}}))
                report=e.run(root,release,root/'results')
                self.assertEqual(len(report['fits']),66);self.assertEqual(len(report['scores']),96)
                self.assertEqual(report['primary_comparisons'],36);self.assertEqual(report['cumulative_primary_comparisons'],309)
                self.assertEqual(json.loads((root/'results/attempt.json').read_text())['status'],'COMPLETE')
                with self.assertRaises(FileExistsError):e.run(root,release,root/'results')

    def test_finite_registration_and_separate_window(self):
        self.assertEqual(len(e.models()),11);self.assertGreaterEqual(d.START,d.PROTECTED_END)
        self.assertEqual(e.config()['new_comparisons'],sum(len(set(e.pairs(h))) for h in (5,30)))
        for h in (5,30):
            self.assertIn(('T_Q','T_spot'),e.pairs(h))
            self.assertIn(('T_USD','T_spot' if h==5 else 'H3'),e.pairs(h))

    def test_purge(self):
        for a,b in d.FOLDS:
            t=np.arange(a-35*d.S,a+35*d.S,d.S)
            train=t+30*d.S<a;valid=(t>=a)&(t+30*d.S<b)
            self.assertLess((t[train]+30*d.S).max(),t[valid].min())

    def test_clip_is_training_only(self):
        x=np.arange(2000,dtype=float).reshape(1000,2);y=x[:,0]*.01
        model=e.fit_model('R',x,y,['spot_return_5s','new_field'])
        before=model[1].high.copy();e.predict('R',model,np.array([[1e6,1e8]]))
        np.testing.assert_array_equal(before,model[1].high)
        self.assertFalse(model[1].active[0]);self.assertTrue(model[1].active[1])

    def test_all_registered_model_families_save_predict(self):
        rng=np.random.default_rng(12);x=rng.normal(size=(1200,3));y=x[:,0]+rng.normal(size=1200)
        for kind in ('R','T','L'):
            fitted=e.fit_model(kind,x,y,['spot_return_5s','a','b']);p=e.predict(kind,fitted,x[:20])
            self.assertEqual(p.shape,(20,));self.assertEqual(p.dtype,np.float64);self.assertTrue(np.isfinite(p).all())

    def test_holm_and_no_arbitrary_materiality_floor(self):
        rows=[dict(p=.001,mse_gain=.00001,fold_mse_gains=[.00001]*3,mae_change_bp=-.00001,spaced_30s_mse_gain=.00001,non_tail_mse_gain=.00001,blocks=50),
              dict(p=.1,mse_gain=-1,fold_mse_gains=[-1]*3,mae_change_bp=1,spaced_30s_mse_gain=-1,non_tail_mse_gain=-1,blocks=50)]
        e.adjust(rows);self.assertEqual(rows[0]['holm_p'],.002);self.assertTrue(rows[0]['supported_on_this_day']);self.assertFalse(rows[1]['supported_on_this_day'])

    def test_bootstrap_does_not_cross_gaps_or_folds(self):
        ts=np.r_[np.arange(10),np.arange(20,30)]*d.S
        z=e.bootstrap(ts,np.r_[np.ones(10),np.full(10,2)],np.ones(20),draws=100)
        self.assertEqual(z['blocks'],2);self.assertEqual(z['mse_gain_ci95'],[1.,1.])
        with self.assertRaises(ValueError):e.bootstrap(ts[::-1],np.ones(20),np.ones(20),100)

    def test_direction_vs_magnitude(self):
        y=np.array([-2.,1.,3.]);p=y*.1;z=e.scores(y,p,np.ones(3))
        self.assertEqual(z['direction_nonzero_accuracy'],1.)
        self.assertGreater(z['rmse_bp'],1.)


if __name__=='__main__':unittest.main()
