"""Synthetic/fixture E007 checks. Never opens real market or holdout files."""
from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import calibration_extension as e
import research as r
from research_example import make_example


class CalibrationTests(unittest.TestCase):
    def test_known_shrinkage_and_constraint_endpoints(self):
        p=np.linspace(-2,2,3000)
        self.assertAlmostEqual(e.shrinkage(.3*p,p)['alpha'],.3)
        self.assertEqual(e.shrinkage(2*p,p)['alpha'],1)
        self.assertEqual(e.shrinkage(-p,p)['alpha'],0)
        for y in [.3*p,2*p,-p]:
            a=e.shrinkage(y,p)['alpha']
            self.assertLessEqual(np.mean((y-a*p)**2),np.mean((y-p)**2)+1e-12)

    def test_fallback_does_not_silently_zero_or_amplify(self):
        for p in [np.zeros(3000),np.ones(3000),np.linspace(-1e-9,1e-9,3000)]:
            result=e.shrinkage(np.ones(3000),p)
            self.assertEqual(result['alpha'],1)
            self.assertIsNotNone(result['fallback'])
        self.assertEqual(e.shrinkage([1,2],[1,2])['fallback'],'insufficient_calibration_rows')
        with self.assertRaises(ValueError):e.shrinkage([1,np.nan],[1,2])

    def test_positive_alpha_preserves_direction_but_zero_does_not(self):
        p=np.linspace(-2,2,3000);y=.3*p
        for a in [.1,.7,1]:
            np.testing.assert_array_equal(np.sign(a*p),np.sign(p))
            self.assertAlmostEqual(e.basic_metrics(y,a*p)['pearson_ic'],1)
        self.assertEqual(e.basic_metrics(y,0*p)['directional']['0.5']['accuracy'],0)

    def test_inner_chronology_scalers_and_out_of_sample_alpha(self):
        ts=np.arange(10000)*r.SECOND;start=10100*r.SECOND
        rng=np.random.default_rng(5);x=rng.normal(size=(len(ts),2));y=.5*x[:,0]+rng.normal(size=len(ts))
        result,parts=e.learn_shrinkage(x,y,ts,0,start)
        self.assertEqual(len(parts),2)
        for meta,part in zip(result['inner'],parts):
            self.assertLess(meta['train_label_end_max_us'],meta['validation_start_us'])
            self.assertLess(meta['calibration_label_end_max_us'],meta['validation_end_us'])
            train=ts+30*r.SECOND<meta['validation_start_us']
            np.testing.assert_allclose(meta['parameters']['mean'],x[train].mean(axis=0))
            valid=(ts>=meta['validation_start_us'])&(ts+30*r.SECOND<meta['validation_end_us'])
            m=r.Ridge(**{k:np.asarray(v) if isinstance(v,list) else v for k,v in meta['parameters'].items()})
            np.testing.assert_allclose(part['prediction_bp'],m.predict(x[valid]))
        p=np.concatenate([a['prediction_bp'] for a in parts]);actual=np.concatenate([a['actual_bp'] for a in parts])
        self.assertAlmostEqual(result['alpha'],np.clip(p@actual/(p@p),0,1))
        np.testing.assert_allclose(result['cutpoints'],np.quantile(p,[.2,.4,.6,.8]))

    def test_outer_or_purge_rows_refused_before_inner_fit(self):
        ts=np.arange(100)*r.SECOND
        with patch.object(r,'fit_ridge',side_effect=AssertionError('must not fit')) as fit:
            with self.assertRaises(PermissionError):e.learn_shrinkage(np.ones((100,2)),np.ones(100),ts,0,120*r.SECOND,10)
            fit.assert_not_called()

    def test_small_inner_blocks_use_explicit_fallback(self):
        ts=np.arange(200)*r.SECOND
        a,parts=e.learn_shrinkage(np.ones((200,2)),np.ones(200),ts,0,300*r.SECOND)
        self.assertEqual(a['alpha'],1)
        self.assertEqual(a['fallback'],'insufficient_inner_block')
        self.assertEqual(parts,[])

    def test_outer_calibration_bins_are_fixed_and_sparse_labelled(self):
        p=np.array([-3.,-1.,0.,1.,3.]);y=.3*p;ts=np.arange(5)*r.SECOND
        before=p.copy();d=e.calibration_diagnostics(y,p,ts,[-1,0,1])
        self.assertAlmostEqual(d['slope'],.3)
        self.assertAlmostEqual(d['origin_slope'],.3)
        self.assertEqual([b['n'] for b in d['bins']],[1,1,1,2])
        self.assertTrue(all(b['sparse_unreliable'] for b in d['bins']))
        d2=e.calibration_diagnostics(y*100,p,ts,[-1,0,1])
        self.assertEqual([b['n'] for b in d['bins']],[b['n'] for b in d2['bins']])
        np.testing.assert_array_equal(before,p)

    def test_boundary_straddling_file_is_never_decoded(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'mixed.parquet';pq.write_table(pa.table({'ts_local':[1,2,3],'price':[5,6,7]}),path)
            with patch.object(pq.ParquetFile,'read',side_effect=AssertionError('no values')) as read:
                with self.assertRaises(PermissionError):e.q.guarded_read(path,3)
                read.assert_not_called()

    def test_protected_artifact_change_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'source.py';p.write_text('original')
            h=e.q.digest(p);p.write_text('changed')
            with self.assertRaises(ValueError):e.verify_protected(Path(temp),{'source.py':h})

    def test_existing_attempt_refused_before_data_access(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'.runtime').mkdir()
            attempt=root/'.runtime/live-extension-E007-attempt.json';attempt.write_text('{"status":"COMPLETE"}')
            release=root/'release.json'
            r.save_json(release,dict(config=e.CONFIG,versions={n:'fixture' for n in e.DEPENDENCIES},protected={'protected_sha256':{}},source_sha256={}))
            with patch.object(e,'version',return_value='fixture'),patch.object(e.old,'load_bound_inputs',side_effect=AssertionError('must not read')) as read:
                with self.assertRaises(FileExistsError):e.run(root,release,e.q.digest(release),root/'output')
                read.assert_not_called()
            self.assertEqual(attempt.read_text(),'{"status":"COMPLETE"}')

    def test_tiny_or_final_period_only_gain_cannot_pass(self):
        n=900;folds=np.repeat([1,2,3],300);ts=np.arange(n)*r.SECOND;y=np.ones(n)
        def rows(p):return pa.table(dict(ts_local=ts,fold=folds,actual_bp=y,prediction_bp=p,tail=np.zeros(n,dtype=bool)))
        base=rows(np.full(n,1.8))
        final=np.where(folds==3,1.,1.8)
        a=e.contrast(rows(final),base)
        self.assertFalse(a['passes_adoption_gate']);self.assertFalse(a['criteria']['folds_1_2'])
        b=e.contrast(rows(np.full(n,1.79999)),base)
        self.assertFalse(b['passes_adoption_gate']);self.assertFalse(b['criteria']['material'])


@unittest.skipUnless(importlib.util.find_spec('sklearn'),'E007 optional pinned tree dependencies required')
class TreeTests(unittest.TestCase):
    def test_tree_limits_and_training_only_quantisation(self):
        rng=np.random.default_rng(7);x=rng.normal(size=(4096,6));y=(x[:,0]>0)*(x[:,1]>0)+rng.normal(size=4096)*.1
        m=e.fit_tree(x,y)
        self.assertEqual(m.n_iter_,60)
        self.assertFalse(m.do_early_stopping_)
        before=[a.copy() for a in m._bin_mapper.bin_thresholds_]
        e.predict_tree(m,np.full((10,6),1e9))
        for a,b in zip(before,m._bin_mapper.bin_thresholds_):np.testing.assert_array_equal(a,b)
        for stage in m._predictors:
            nodes=stage[0].nodes;leaf=nodes['is_leaf']==1
            self.assertLessEqual(nodes['depth'].max(),2)
            self.assertLessEqual(int(leaf.sum()),4)
            self.assertTrue(np.all(nodes['count'][leaf]>=512))
        self.assertLess(np.mean((e.predict_tree(m,x)-y)**2),np.var(y))


@unittest.skipUnless(importlib.util.find_spec('sklearn'),'E007 optional pinned tree dependencies required')
class EndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();root=Path(cls.temp.name)/'invented'
        cls.plan=make_example(root,seconds=1500)
        cls.table=r.DevelopmentCapture(root,cls.plan).build()
        _,cls.refs=r.walk_forward(cls.table,cls.plan)

    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def evaluate(self,table=None,refs=None):
        with redirect_stdout(io.StringIO()):
            return e.evaluate(self.table if table is None else table,self.plan,self.refs if refs is None else refs,minimum=20)

    def test_all_six_candidates_common_rows_exact_references_and_purges(self):
        pred,fits,cal,oof=self.evaluate()
        self.assertEqual(len(fits),36);self.assertEqual(len(cal),12)
        self.assertIsNotNone(oof)
        for fit in fits:self.assertLess(fit['train_label_end_max_us'],fit['validation_start_us'])
        for h in (5,30):
            ref=pred.filter(pc.and_(pc.equal(pred['horizon_s'],h),pc.equal(pred['model'],'zero')))
            for name in e.REFERENCES+e.NEW_MODELS:
                a=pred.filter(pc.and_(pc.equal(pred['horizon_s'],h),pc.equal(pred['model'],name)))
                np.testing.assert_array_equal(a['ts_local'].to_numpy(),ref['ts_local'].to_numpy())
                if name in e.REFERENCES:
                    b=self.refs.filter(pc.and_(pc.equal(self.refs['horizon_s'],h),pc.equal(self.refs['model'],name)))
                    np.testing.assert_array_equal(a['prediction_bp'].to_numpy(),b['prediction_bp'].to_numpy())
        summary=e.summarise(pred,fits,cal)
        self.assertEqual(len(summary['contrasts']),20)
        self.assertEqual(summary['config']['cumulative_primary_opportunities'],148)
        json.dumps(summary,allow_nan=False)

    def test_outer_outcomes_cannot_change_first_fold_predictions_or_alpha(self):
        original,fits,_,_=self.evaluate()
        begin=self.plan.start_us+600*r.SECOND;end=self.plan.start_us+800*r.SECOND
        table=self.table;refs=self.refs;ts=table['ts_local'].to_numpy();mask=(ts>=begin)&(ts<end)
        for h in (5,30):
            y=table[f'y_{h}s'].to_numpy().copy();y[mask]+=1000
            table=table.set_column(table.schema.get_field_index(f'y_{h}s'),f'y_{h}s',pa.array(y))
        y=refs['actual_bp'].to_numpy().copy();times=refs['ts_local'].to_numpy();y[(times>=begin)&(times<end)]+=1000
        refs=refs.set_column(refs.schema.get_field_index('actual_bp'),'actual_bp',pa.array(y))
        changed,changed_fits,_,_=self.evaluate(table,refs)
        mask=original['fold'].to_numpy()==1
        for col in ['prediction_bp','spread_state','past_move_state']:
            np.testing.assert_array_equal(original[col].to_numpy()[mask],changed[col].to_numpy()[mask])
        self.assertEqual([x for x in fits if x['fold']==1],[x for x in changed_fits if x['fold']==1])

    def test_reference_mismatch_and_changed_grid_fail(self):
        with self.assertRaises(ValueError):self.evaluate(self.table.slice(1))
        refs=self.refs.set_column(self.refs.schema.get_field_index('actual_bp'),'actual_bp',pa.array(np.ones(len(self.refs))*999))
        with self.assertRaisesRegex(ValueError,'cohort/targets'):self.evaluate(refs=refs)

    def test_target_reaching_holdout_is_refused(self):
        valid=self.table['eligible'].to_numpy().copy();valid[-1]=True
        table=self.table.set_column(self.table.schema.get_field_index('eligible'),'eligible',pa.array(valid))
        with self.assertRaises(PermissionError):self.evaluate(table)

    def test_zero_targets_cannot_pass_adoption(self):
        pred,fits,cal,_=self.evaluate()
        for col in ['actual_bp','prediction_bp']:
            pred=pred.set_column(pred.schema.get_field_index(col),col,pa.array(np.zeros(len(pred))))
        result=e.summarise(pred,fits,cal)
        self.assertEqual(result['recommendation'],'retain_existing')
        self.assertTrue(all(not x['passes_adoption_gate'] for x in result['contrasts']))


if __name__=='__main__':unittest.main()
