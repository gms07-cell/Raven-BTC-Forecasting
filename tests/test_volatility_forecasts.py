"""E014 synthetic checks only: no live market, historical archive or holdout."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import volatility_forecasts as m
import volatility_research as e


def fixture(n=7200):
    rng=np.random.default_rng(2406);t=np.arange(n,dtype=np.int64)*m.SECOND
    increments=rng.normal(0,.25,n);logmid=np.log(100.)+np.cumsum(increments)/1e4
    mid=np.exp(logmid);data={'ts_local':t,'spot_mid':mid}
    for window in (5,30):
        past=np.full(n,np.nan);past[window:]=1e4*(logmid[window:]-logmid[:-window]);data[f'spot_return_{window}s']=past
        target=np.full(n,np.nan);target[:-window]=1e4*np.log(mid[window:]/mid[:-window]);data[f'y_{window}s']=target
    for name in m.PERP_FIELDS[2:]:
        data[name]=rng.uniform(.1,.2,n) if name=='spot_spread_bp' else rng.uniform(-1,1,n)
    data.update(m.causal_volatility(t,mid))
    data['eligible']=np.isfinite(np.column_stack([v for k,v in data.items() if k!='ts_local'])).all(axis=1)
    return data


class FeatureTests(unittest.TestCase):
    def test_prior_window_excludes_current_and_future_quote(self):
        data=fixture(800);a=m.causal_volatility(data['ts_local'],data['spot_mid'])
        changed=data['spot_mid'].copy();changed[500:]*=4
        b=m.causal_volatility(data['ts_local'],changed)
        for name in a:np.testing.assert_array_equal(a[name][:501],b[name][:501])
        self.assertNotEqual(a['vol_60s_bp'][501],b['vol_60s_bp'][501])

    def test_known_constant_increment_and_startup(self):
        t=np.arange(700,dtype=np.int64)*m.SECOND;p=100*np.exp(np.arange(700)*2/1e4)
        v=m.causal_volatility(t,p)
        for window in m.WINDOWS:
            self.assertTrue(np.isnan(v[f'vol_{window}s_bp'][:window+1]).all())
            np.testing.assert_allclose(v[f'vol_{window}s_bp'][window+1:],2.,atol=1e-10)

    def test_missing_quote_resets_complete_history(self):
        data=fixture(1000);data['spot_mid'][400]=np.nan
        v=m.causal_volatility(data['ts_local'],data['spot_mid'])['vol_300s_bp']
        self.assertTrue(np.isnan(v[401:702]).all());self.assertTrue(np.isfinite(v[702]))

    def test_elapsed_gap_is_not_compressed(self):
        data=fixture(1000);times=data['ts_local'].copy();times[400:]+=3600*m.SECOND
        v=m.causal_volatility(times,data['spot_mid'])['vol_300s_bp']
        self.assertTrue(np.isnan(v[400:701]).all());self.assertTrue(np.isfinite(v[701]))

    def test_reviewed_clock_interval_resets_history(self):
        data=fixture(1000);v=m.causal_volatility(data['ts_local'],data['spot_mid'],[(400*m.SECOND,401*m.SECOND)])
        self.assertTrue(np.isnan(v['vol_300s_bp'][401:702]).all())

    def test_invalid_time_and_midpoint_shapes(self):
        for t,p in [([1.,2.],[1.,2.]),([2,1],[1.,2.]),([1,1],[1.,2.]),([1,2],[1.])]:
            with self.assertRaises(ValueError):m.causal_volatility(t,p)

    def test_flat_history_uses_finite_floor(self):
        data=fixture(900);data.update(m.causal_volatility(data['ts_local'],np.ones(900)*100))
        mask=data['ts_local']>=400*m.SECOND
        for name,width in [('V_H2',14),('V_H3',18)]:
            transform=m.FeatureTransform.fit(data,mask,name)
            self.assertEqual(transform.floor_bp,m.ABSOLUTE_FLOOR_BP)
            self.assertEqual(transform.apply(data,mask).shape,(mask.sum(),width))
            self.assertTrue(np.isfinite(transform.apply(data,mask)).all())

    def test_training_only_floor_clipping_and_raw_fields_retained(self):
        data=fixture(1500);mask=data['eligible']&(data['ts_local']<900*m.SECOND)
        for name in ['V_H2','V_H3']:
            a=m.FeatureTransform.fit(data,mask,name)
            changed={k:v.copy() for k,v in data.items()}
            for key in ['vol_60s_bp','vol_300s_bp',*m.PERP_FIELDS]:changed[key][900:]*=1000
            b=m.FeatureTransform.fit(changed,mask,name)
            self.assertEqual(a.metadata(),b.metadata())
            xx=a.apply(data,mask);np.testing.assert_array_equal(xx[:,:len(a.fields)],m.matrix(data,a.fields,mask))

    def test_no_target_or_eligibility_input_to_volatility(self):
        data=fixture(1000);a=m.causal_volatility(data['ts_local'],data['spot_mid'])
        data['y_30s'][:]=1e9;data['eligible'][:]=False
        b=m.causal_volatility(data['ts_local'],data['spot_mid'])
        for k in a:np.testing.assert_array_equal(a[k],b[k])

    def test_ridge_matches_frozen_baseline_on_same_rows(self):
        import research
        data=fixture(1400);train=data['eligible']&(data['ts_local']+30*m.SECOND<1000*m.SECOND)
        for name,fields in [('H2',m.SPOT_FIELDS),('H3',m.PERP_FIELDS)]:
            model=m.Pipeline.fit(data,data['y_5s'],train,name,1000*m.SECOND)
            expected=research.fit_ridge(m.matrix(data,fields,train),data['y_5s'][train],.01)
            np.testing.assert_array_equal(model.predict(data,train),expected.predict(m.matrix(data,fields,train)))

    def test_fitting_rejects_a_label_touching_boundary(self):
        data=fixture(1400);mask=data['eligible']&(data['ts_local']<=970*m.SECOND)
        with self.assertRaises(PermissionError):m.Pipeline.fit(data,data['y_5s'],mask,'V_H3',1000*m.SECOND)


class ShrinkageTests(unittest.TestCase):
    def test_known_scale_sign_reversal_amplification_and_zero(self):
        times=np.arange(100,dtype=np.int64)*m.SECOND;p=np.linspace(-2,2,100)
        for factor,want in [(.4,.4),(-1,0),(3,1),(0,0)]:
            result=m.learn_shrinkage(times,p,factor*p,200*m.SECOND,minimum=50)
            self.assertAlmostEqual(result['alpha'],want)
            self.assertTrue(np.all(np.abs(result['alpha']*p)<=np.abs(p)+1e-12))
        result=m.learn_shrinkage(times,np.zeros(100),p,200*m.SECOND,minimum=50)
        self.assertEqual(result['alpha'],0)

    def test_constant_biased_forecast_can_be_shrunk(self):
        t=np.arange(100,dtype=np.int64)*m.SECOND
        self.assertAlmostEqual(m.learn_shrinkage(t,np.ones(100)*4,np.ones(100),200*m.SECOND,minimum=50)['alpha'],.25)

    def test_outer_label_touch_and_insufficient_calibration_refused(self):
        t=np.arange(100,dtype=np.int64)*m.SECOND;p=np.ones(100)
        with self.assertRaises(PermissionError):m.learn_shrinkage(t,p,p,129*m.SECOND,minimum=50)
        with self.assertRaises(ValueError):m.learn_shrinkage(t,p,p,200*m.SECOND,minimum=101)

    def test_future_labels_do_not_affect_fitted_pipeline(self):
        data=fixture(1500);train=data['eligible']&(data['ts_local']+30*m.SECOND<1000*m.SECOND)
        target=data['y_30s'].copy();a=m.Pipeline.fit(data,target,train,'V_H3',1000*m.SECOND)
        target[1000:]=10000;b=m.Pipeline.fit(data,target,train,'V_H3',1000*m.SECOND)
        np.testing.assert_array_equal(a.fitted.coefficients,b.fitted.coefficients)
        self.assertEqual(a.transform.metadata(),b.transform.metadata())


class GuardTests(unittest.TestCase):
    def test_full_fixed_cache_metadata_accepted_without_decode(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'x.parquet';pq.write_table(pa.table({'ts_local':np.arange(e.START,e.END,e.S)}),p,row_group_size=10000)
            e.check_complete_bounds(pq.ParquetFile(p))

    def test_mixed_boundary_and_original_holdout_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i,ts in enumerate([np.r_[np.arange(e.START,e.END,e.S),e.END],np.array([1796292960000000,e.START])]):
                p=Path(tmp)/f'{i}.parquet';pq.write_table(pa.table({'ts_local':ts}),p,row_group_size=10000)
                with self.assertRaises(PermissionError):e.check_complete_bounds(pq.ParquetFile(p))

    def test_missing_statistics_and_wrong_extent_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'x.parquet';table=pa.table({'ts_local':np.arange(e.START,e.END,e.S)})
            pq.write_table(table,p,write_statistics=False)
            with self.assertRaises(PermissionError):e.check_complete_bounds(pq.ParquetFile(p))
            pq.write_table(table.slice(1),p)
            with self.assertRaises(PermissionError):e.check_complete_bounds(pq.ParquetFile(p))

    def test_hash_failure_precedes_any_parquet_open(self):
        with patch.object(e,'digest',return_value='wrong'),patch.object(e.pq,'ParquetFile') as opened:
            with self.assertRaises(ValueError):e.inspect_inputs('.')
            opened.assert_not_called()

    def test_boundary_failure_precedes_market_decode(self):
        pf=Mock();meta={'fixture':True}
        with patch.object(e,'inspect_inputs',return_value=meta),patch.object(e.pq,'ParquetFile',return_value=pf),patch.object(e,'check_complete_bounds',side_effect=PermissionError):
            with self.assertRaises(PermissionError):e.load_features('.',meta)
            pf.read.assert_not_called()

    def test_prepare_is_metadata_only_and_exclusive(self):
        content=b'synthetic source';h=hashlib.sha256(content).hexdigest()
        with tempfile.TemporaryDirectory() as tmp,patch.object(e,'inspect_inputs',return_value={'fixture':True}),patch.object(e,'digest',return_value=h),patch.object(e.subprocess,'check_output',return_value=content),patch.object(e.importlib.metadata,'version',return_value='fixture'),patch.object(e.pq,'ParquetFile') as opened:
            p=Path(tmp)/'prep.json';record=e.prepare(tmp,p,'fixture')
            self.assertEqual(record['real_fits'],0);self.assertEqual(record['status'],'PREPARED_NOT_RUN')
            opened.assert_not_called()
            with self.assertRaises(FileExistsError):e.prepare(tmp,p,'fixture')

    def test_later_research_attempt_is_visible_to_accounting(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(e.attempt_snapshot(tmp),{})
            p=Path(tmp)/'.runtime/live-extension-E011-attempt.json';p.parent.mkdir();p.write_text('{"status":"COMPLETE"}')
            self.assertIn(str(p.relative_to(tmp)),e.attempt_snapshot(tmp))

    def test_changed_attempt_ledger_blocks_before_any_values(self):
        c=e.config();record=dict(status='PREPARED_NOT_RUN',config=c,protocol_sha256=e.canonical_sha(c),
            sources={},dependencies={},versions={k:'fixture' for k in e.VERSIONS},inputs={},attempt_snapshot={})
        with tempfile.TemporaryDirectory() as tmp,patch.object(e.importlib.metadata,'version',return_value='fixture'),patch.object(e,'inspect_inputs',return_value={}),patch.object(e,'attempt_snapshot',return_value={'later_attempt':'newhash'}),patch.object(e,'load_features') as read:
            p=Path(tmp)/'prep.json';p.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError,'accounting'):e.read_preparation(tmp,p)
            read.assert_not_called()

    def test_any_existing_global_attempt_blocks_another_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/e.ATTEMPT_PATH;p.parent.mkdir();p.write_text('{"status":"FAILED"}')
            with patch.object(e,'read_preparation') as opened:
                for folder in ('first','different'):
                    with self.assertRaises(PermissionError):e.run(tmp,'absent',Path(tmp)/folder)
                opened.assert_not_called()

    def test_insufficient_data_is_recorded_and_not_refitted(self):
        data={'ts_local':np.arange(200,dtype=np.int64)*m.SECOND+e.START};eligible=np.ones(200,bool)
        with tempfile.TemporaryDirectory() as tmp,patch.object(e,'read_preparation',return_value={'inputs':{}}),patch.object(e,'digest',return_value='fixture'),patch.object(e,'load_features',return_value=(data,eligible)),patch.object(e,'evaluate') as fitted:
            result=e.run(tmp,'fixture',Path(tmp)/'out')
            self.assertEqual(result['status'],'INSUFFICIENT_DATA');fitted.assert_not_called()
            self.assertEqual(json.loads((Path(tmp)/e.ATTEMPT_PATH).read_text())['status'],'INSUFFICIENT_DATA')

    def test_decode_failure_preserves_failed_attempt(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(e,'read_preparation',return_value={'inputs':{}}),patch.object(e,'digest',return_value='fixture'),patch.object(e,'load_features',side_effect=ValueError('synthetic decode failure')):
            with self.assertRaisesRegex(ValueError,'synthetic'):e.run(tmp,'fixture',Path(tmp)/'out')
            record=json.loads((Path(tmp)/e.ATTEMPT_PATH).read_text());self.assertEqual(record['status'],'FAILED');self.assertEqual(record['real_fit_calls'],0)
            with self.assertRaises(PermissionError):e.update_attempt(Path(tmp)/e.ATTEMPT_PATH,'RUNNING')

    def test_failed_training_call_is_counted_even_without_an_artifact(self):
        def fail(*args,**kwargs):
            kwargs['on_fit_start']()
            raise RuntimeError('synthetic fitting failure')
        data={'eligible':np.ones(10,bool),'ts_local':np.arange(10,dtype=np.int64)*m.SECOND}
        with tempfile.TemporaryDirectory() as tmp,patch.object(e,'read_preparation',return_value={'inputs':{}}),patch.object(e,'digest',return_value='fixture'),patch.object(e,'load_features',return_value=(data,data['eligible'])),patch.object(e,'readiness',return_value={'ready':True}),patch.object(e,'evaluate',side_effect=fail):
            with self.assertRaisesRegex(RuntimeError,'synthetic'):e.run(tmp,'fixture',Path(tmp)/'out')
            record=json.loads((Path(tmp)/e.ATTEMPT_PATH).read_text())
            self.assertEqual(record['status'],'FAILED');self.assertEqual(record['real_fit_calls'],1)


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=fixture();cls.folds=[(3600*m.SECOND,4800*m.SECOND),(4800*m.SECOND,6000*m.SECOND),(6000*m.SECOND,7200*m.SECOND)]
        cls.started=0
        def start():cls.started+=1
        cls.predictions,cls.fits,cls.calibrations,cls.ready=e.evaluate(cls.data,cls.data['eligible'],start=0,folds=cls.folds,minimum_train=500,minimum_valid=100,on_fit_start=start)

    def test_factorial_fit_and_comparison_counts(self):
        self.assertEqual(self.started,78);self.assertEqual(len(self.fits),78);self.assertEqual(len(self.calibrations),24)
        self.assertEqual(sum(x['stage']=='outer' for x in self.fits),30)
        self.assertEqual(sum(len(e.pairs(h)) for h in (5,30)),52)
        self.assertEqual(len(e.ALL_MODELS),10)

    def test_inner_and_outer_chronology_and_dimensions(self):
        for record in self.fits:
            self.assertLess(record['train_label_end_us'],record['first_prediction_us'])
            if record['model'].startswith('V_'):
                expected=14 if record['model']=='V_H2' else 18
                self.assertEqual(len(record['transform']['fields'])+len(record['transform']['extra_fields']),expected)
        for record in self.calibrations:
            self.assertLess(record['last_label_end_us'],self.folds[record['fold']-1][0])
            self.assertTrue(0<=record['alpha']<=1)

    def test_matched_cohorts_and_exact_shrunken_forecasts(self):
        x={k:self.predictions[k].to_numpy() for k in self.predictions.column_names}
        for h in (5,30):
            zero=(x['model']=='zero')&(x['horizon_s']==h)
            for name in e.ALL_MODELS:
                mask=(x['model']==name)&(x['horizon_s']==h)
                for key in ('ts_local','actual_bp','fold','tail'):np.testing.assert_array_equal(x[key][zero],x[key][mask])
        for record in self.calibrations:
            key=(x['fold']==record['fold'])&(x['horizon_s']==record['horizon_s'])
            p=x['prediction_bp'][key&(x['model']==record['model'])];base=x['prediction_bp'][key&(x['model']==record['base'])]
            np.testing.assert_array_equal(p,record['alpha']*base)

    def test_synthetic_score_arithmetic_and_full_holm_family(self):
        scores,contrasts=e.summarise(self.predictions,draws=40)
        self.assertEqual(len(scores),80);self.assertEqual(len(contrasts),52)
        for row in contrasts:
            self.assertGreaterEqual(row['holm_p'],row['p']);self.assertEqual(len(row['fold_mse_gains']),3)
        self.assertEqual(e.config()['planned_primary_comparisons'],52)

    def test_outer_future_targets_cannot_change_earlier_forecasts(self):
        changed={k:v.copy() for k,v in self.data.items()};changed['y_5s'][3600:]+=10000;changed['y_30s'][3600:]+=10000
        table,*_=e.evaluate(changed,self.data['eligible'],start=0,folds=self.folds,minimum_train=500,minimum_valid=100)
        a={k:self.predictions[k].to_numpy() for k in self.predictions.column_names};b={k:table[k].to_numpy() for k in table.column_names}
        np.testing.assert_array_equal(a['prediction_bp'][a['fold']==1],b['prediction_bp'][b['fold']==1])

    def test_zero_forecast_direction_abstains(self):
        result=e.score(np.array([-1.,1.]),np.array([0.,0.]),np.array([-1.,-1.]))
        self.assertEqual(result['directional_forecast_n'],0);self.assertIsNone(result['conditional_direction_accuracy'])

    def test_holm_step_down_and_history_count(self):
        rows=[dict(p=p,mse_gain=1.,fold_mse_gains=[1.,1.,1.],mae_change_bp=0.,non_tail_mse_gain=1.,spaced_30s_mse_gain=1.,blocks=40) for p in [.001,.02,.04]]
        actual=e.adjust(rows)
        np.testing.assert_allclose([x['holm_p'] for x in actual],[.003,.04,.04])
        self.assertAlmostEqual(actual[0]['history_bonferroni'],.419)


if __name__=='__main__':unittest.main()
