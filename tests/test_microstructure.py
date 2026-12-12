"""E008 synthetic/fixture tests. No real data or holdout access."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import collector as c
import calibration_extension as ce
import microstructure_data as d
import microstructure_models as m
import microstructure_research as e
import research as r
from research_example import make_example


def quote(ts,bid=100.,ask=101.,bq=2.,aq=3.,connection=1):
    return dict(ts_local=ts,bid_px=bid,ask_px=ask,bid_qty=bq,ask_qty=aq,
                connection_id=connection,quote_status='normal',id_status='forward')


class FeatureTests(unittest.TestCase):
    def test_receipt_bins_do_not_round_future_backwards(self):
        grid=np.arange(4)*r.SECOND
        np.testing.assert_array_equal(d.event_bins([0,1,999999,1000000,1000001],[1,2,3,4,5],grid),[1,9,5,0])

    def test_empty_or_all_rejected_quote_interval_remains_missing(self):
        grid=np.arange(5)*r.SECOND
        self.assertEqual(d.event_bins([],[],grid).dtype,np.dtype(float))
        row=dict(quote(1000000),quote_status='invalid')
        result=d.ofi_bins([row],grid)
        self.assertTrue(np.isnan(result[1]))
        np.testing.assert_array_equal(d.event_bins([],[],grid),np.zeros(5))

    def test_price_aware_ofi_and_connection_reset(self):
        rows=[quote(0),quote(500000,bq=5.),quote(1000000,bid=100.5,bq=4.),
              quote(2000000,connection=2),quote(3000000,bq=3.,connection=2)]
        actual=d.ofi_bins(rows,np.arange(5)*r.SECOND)
        self.assertTrue(np.isnan(actual[0]));self.assertEqual(actual[1],7.)
        self.assertTrue(np.isnan(actual[2]));self.assertEqual(actual[3],1.)

    def test_ambiguous_equal_timestamp_and_older_update_invalidate(self):
        rows=[quote(0),quote(1000000),quote(1000000,bq=4.),quote(2000000)]
        result=d.ofi_bins(rows,np.arange(4)*r.SECOND)
        self.assertTrue(np.isnan(result[1]));self.assertTrue(np.isnan(result[2]))
        rows=[quote(0),dict(quote(1000000),id_status='older')]
        self.assertTrue(np.isnan(d.ofi_bins(rows,np.arange(3)*r.SECOND)[1]))

    def test_rolling_missing_history_and_negative_lag(self):
        np.testing.assert_allclose(d.rolling([1,2,np.nan,4,5],2),[np.nan,3,np.nan,np.nan,9],equal_nan=True)
        with self.assertRaises(ValueError):d.lag([1,2],-1)

    def test_aggressor_sign_duplicate_and_block_trade(self):
        def trade(i,t,qty,maker,**extra):return dict(agg_id=i,ts_local=t,qty=qty,is_buyer_maker=maker,price=100.,**extra)
        rows=[trade(1,0,2.,False),trade(1,0,2.,False),trade(2,1,3.,True),trade(3,2,5.,False,is_block_trade=True)]
        buy,sell=d.trade_bins(rows,np.arange(3)*r.SECOND)
        np.testing.assert_array_equal(buy,[2,0,0]);np.testing.assert_array_equal(sell,[0,3,0])
        with self.assertRaises(ValueError):d.trade_bins(rows+[trade(1,0,7.,False)],np.arange(3)*r.SECOND)

    def test_weighted_mid_identity(self):
        bid=np.array([100.,200.]);ask=bid+.2;bq=np.array([2.,4.]);aq=np.array([3.,1.])
        weighted=(bq*ask+aq*bid)/(bq+aq);mid=(bid+ask)/2
        np.testing.assert_allclose(weighted-mid,(ask-bid)/2*(bq-aq)/(bq+aq),atol=1e-13)

    def test_guard_refuses_boundary_before_decoding(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'mixed.parquet';pq.write_table(pa.table(dict(ts_local=[1,2,3],price=[10.,11.,12.])),p)
            with patch.object(pq.ParquetFile,'read',side_effect=AssertionError('Do not decode')) as read:
                with self.assertRaises(PermissionError):d.q.guarded_read(p,3)
                read.assert_not_called()


class ModelTests(unittest.TestCase):
    def test_clipping_never_learns_from_validation(self):
        x=np.arange(200).reshape(100,2);clip=m.Clip.fit(x);before=clip.high.copy()
        m.Clip.apply(clip,np.full((4,2),1e10))
        np.testing.assert_array_equal(before,clip.high)
        self.assertTrue((clip.apply([[1e9,1e9]])<=clip.high).all())
        exempt=m.Clip.fit(x,unclipped=(0,))
        self.assertEqual(exempt.apply([[1e9,1e9]])[0,0],1e9)
        self.assertLess(exempt.apply([[1e9,1e9]])[0,1],1e9)

    def test_cost_labels_and_flat_classifier_are_not_direction_skill(self):
        y=np.array([-50.,-31.5,0,31.5,50.]);labels=m.cost_labels(y,np.zeros(5))
        np.testing.assert_array_equal(labels,[0,1,1,1,2])
        scores=m.class_scores(labels,np.tile([0.,1.,0.],(5,1)),np.array([.2,.6,.2]))
        self.assertEqual(scores['nonflat_macro_f1'],0.)
        self.assertEqual(scores['high_confidence_n'],0)

    def test_sparse_classifier_is_explicit_prior_fallback(self):
        rng=np.random.default_rng(12);x=rng.normal(size=(150,4));y=rng.normal(size=150)
        fitted,meta=m.fit_lgb(x,y,labels=np.ones(150,dtype=int))
        p,prob=m.predict_lgb(fitted,x[:5])
        self.assertFalse(meta['sufficient_training_support'])
        np.testing.assert_allclose(p,y.mean());np.testing.assert_allclose(prob,np.tile([0,1,0],(5,1)))

    def test_nested_search_rejects_outer_labels(self):
        with self.assertRaises(PermissionError):
            m.tune_lgb(np.ones((200,3)),np.ones(200),np.arange(200)*r.SECOND,0,200*r.SECOND,np.zeros(200))

    def test_nested_trials_use_fixed_inner_chronology_only(self):
        rng=np.random.default_rng(123);x=rng.normal(size=(1800,4));y=x[:,0]+rng.normal(size=1800)
        times=np.arange(1800)*r.SECOND
        params,record=m.tune_lgb(x,y,times,0,1900*r.SECOND,np.zeros(1800))
        self.assertEqual(len(record['trials']),12)
        self.assertTrue(all(len(t['details']['inner_scores'])==2 for t in record['trials']))
        self.assertEqual(params['num_leaves'],2**params['max_depth'])
        self.assertTrue(all(end<1900*r.SECOND for start,end in record['inner_windows']))

    def test_existing_real_attempt_is_refused_before_data_loading(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);(root/'.runtime').mkdir()
            attempt=root/'.runtime/live-extension-E008-attempt.json';attempt.write_text('{"status":"COMPLETE"}')
            release=root/'release.json'
            r.save_json(release,dict(config=m.CONFIG,versions={n:'fixture' for n in e.DEPENDENCIES},
                                    protected={'protected_sha256':{}},source_sha256={}))
            with patch.object(e,'version',return_value='fixture'),patch.object(e.old,'load_bound_inputs',side_effect=AssertionError('must not read')) as read:
                with self.assertRaises(FileExistsError):e.run(root,release,e.q.digest(release),root/'out')
                read.assert_not_called()
            self.assertEqual(attempt.read_text(),'{"status":"COMPLETE"}')

    def test_fixed_tree_and_lightgbm_have_finite_predictions(self):
        rng=np.random.default_rng(5);x=rng.normal(size=(1400,5));y=x[:,0]+rng.normal(size=1400)*.3
        for name in ('R_WM','T_WM','L_ALL','L_EXTRA','C15','C20'):
            p,prob,meta,model=m.fit_predict(name,x[:1200],y[:1200],x[1200:],spread=np.zeros(1200))
            self.assertTrue(np.isfinite(p).all())
            if prob is not None:np.testing.assert_allclose(prob.sum(axis=1),1)

    def test_sequence_shape_history_and_models(self):
        rng=np.random.default_rng(7)
        table=pa.table({f:rng.normal(size=180) for f in d.SEQUENCE_FIELDS})
        seq=m.sequence_matrix(table,np.arange(29,180))
        self.assertEqual(seq.shape,(151,30,10))
        np.testing.assert_allclose(seq[0,-1],[table[f][29].as_py() for f in d.SEQUENCE_FIELDS],rtol=1e-6)
        with self.assertRaises(ValueError):m.sequence_matrix(table,[28])
        y=seq[:100,-1,0]*.2
        for neural in (False,True):
            fitted,meta=m.fit_sequence(seq[:100],y,neural)
            p=m.predict_sequence(fitted,seq[100:],neural)
            self.assertTrue(np.isfinite(p).all());self.assertEqual(p.shape,(51,))


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();root=Path(cls.temp.name)/'invented'
        cls.plan=make_example(root,seconds=1800)
        cls.table=r.DevelopmentCapture(root,cls.plan).build()
        streams={f.name:[] for f in c.BYBIT_FEEDS}
        for f in c.BYBIT_FEEDS:
            for p in (root/'raw'/f.venue/c.SYMBOL/f.stream).rglob('*.parquet'):
                streams[f.name].extend(pq.ParquetFile(p).read().to_pylist())
        cls.streams=streams
        values=d.features(streams,cls.table['ts_local'].to_numpy())
        for key,value in values.items():
            if key not in cls.table.column_names:cls.table=cls.table.append_column(key,pa.array(value))
        common=cls.table['eligible'].to_numpy().copy()
        common &= np.isfinite(np.column_stack([cls.table[f].to_numpy() for f in d.feature_groups()['ALL']])).all(axis=1)
        cls.table=cls.table.append_column('e008_eligible',pa.array(common))
        _,base=r.walk_forward(cls.table,cls.plan)
        with redirect_stdout(io.StringIO()):pred,_,_,_=ce.evaluate(cls.table,cls.plan,base,minimum=20)
        cls.references=pred

    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def test_future_receipts_cannot_change_prefix_features(self):
        grid=self.table['ts_local'].to_numpy()[:500]
        short={f:[z for z in rows if z['ts_local']<=grid[-1]] for f,rows in self.streams.items()}
        a=d.features(short,grid);b=d.features(self.streams,grid)
        for name in a:np.testing.assert_allclose(a[name],b[name],equal_nan=True,err_msg=name)

    def test_original_features_reproduce_and_sequence_cohort_is_valid(self):
        values=d.features(self.streams,self.table['ts_local'].to_numpy())
        mask=self.table['e008_eligible'].to_numpy()
        for name in r.MODELS['perp_flow']:
            np.testing.assert_allclose(values[name][mask],self.table[name].to_numpy()[mask],atol=1e-8)
        dseq=m.sequence_matrix(self.table,np.flatnonzero(mask))
        self.assertTrue(np.isfinite(dseq).all())

    def test_all_outer_cohorts_and_saved_reference_values_match(self):
        # Full set of representative learners; nested/sequence algorithms tested separately.
        names=('R_WM','T_Q','L_ALL','C15')
        with tempfile.TemporaryDirectory() as t,patch.object(m,'MODELS',names),redirect_stdout(io.StringIO()):
            pred,fits,classes=e.evaluate(self.table,self.plan,self.references,Path(t)/'models')
        self.assertEqual(len(fits),6*(len(names)+len(m.CONTROLS)))
        for f in fits:self.assertLess(f['train_label_end_max_us'],f['validation_start_us'])
        for h in (5,30):
            a=e.select(pred,h,'zero')
            for name in e.REFERENCES+m.CONTROLS+names:
                b=e.select(pred,h,name)
                np.testing.assert_array_equal(a['ts_local'].to_numpy(),b['ts_local'].to_numpy())
                np.testing.assert_array_equal(a['actual_bp'].to_numpy(),b['actual_bp'].to_numpy())

    def test_no_eligible_target_can_reach_holdout(self):
        good=self.table['e008_eligible'].to_numpy().copy();good[-1]=True
        table=self.table.set_column(self.table.schema.get_field_index('e008_eligible'),'e008_eligible',pa.array(good))
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaises(PermissionError):e.evaluate(table,self.plan,self.references,t)

    def test_comparisons_are_unique_and_accounted(self):
        self.assertEqual(len(m.MODELS),25)
        self.assertEqual(m.CONFIG['new_primary_comparisons'],108)
        for h in (5,30):self.assertEqual(len(m.pairs(h)),len(set(m.pairs(h))))

    def test_first_fold_forecasts_do_not_use_its_outcomes(self):
        names=('R_Q','L_ALL','C15')
        table=self.table;refs=self.references;ts=table['ts_local'].to_numpy()
        start=self.plan.start_us+len(ts)//2*r.SECOND
        end=self.plan.start_us+len(ts)*4//6*r.SECOND
        changed=(ts>=start)&(ts<end)
        for h in (5,30):
            y=table[f'y_{h}s'].to_numpy().copy();y[changed]+=1000
            table=table.set_column(table.schema.get_field_index(f'y_{h}s'),f'y_{h}s',pa.array(y))
        rts=refs['ts_local'].to_numpy();y=refs['actual_bp'].to_numpy().copy()
        y[(rts>=start)&(rts<end)]+=1000
        refs=refs.set_column(refs.schema.get_field_index('actual_bp'),'actual_bp',pa.array(y))
        with tempfile.TemporaryDirectory() as t,patch.object(m,'MODELS',names),redirect_stdout(io.StringIO()):
            before,_,_=e.evaluate(self.table,self.plan,self.references,Path(t)/'before')
            after,_,_=e.evaluate(table,self.plan,refs,Path(t)/'after')
        mask=before['fold'].to_numpy()==1
        np.testing.assert_array_equal(before['prediction_bp'].to_numpy()[mask],after['prediction_bp'].to_numpy()[mask])

    def test_neural_economic_signal_is_not_mistaken_for_classifier(self):
        ts=self.table['ts_local'].to_numpy()
        eligible=self.table['e008_eligible'].to_numpy()
        predictions=[]
        for h in (5,30):
            for name in ('spot_pressure','perp_flow','T_spot','CNN_GRU'):
                predictions.append(pa.table(dict(ts_local=ts[eligible],horizon_s=np.full(eligible.sum(),h),
                    fold=np.ones(eligible.sum(),dtype=int),model=[name]*eligible.sum(),prediction_bp=np.full(eligible.sum(),100.))))
        with patch.object(m,'MODELS',('CNN_GRU',)):
            results=e.economic_diagnostics(self.table,pa.concat_tables(predictions))
        neural=[x for x in results if x['model']=='CNN_GRU']
        self.assertTrue(all(x['attempted']>0 for x in neural))


if __name__=='__main__':unittest.main()
