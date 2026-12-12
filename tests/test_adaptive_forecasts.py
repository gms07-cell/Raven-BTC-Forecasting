"""E012 synthetic chronology, fitting, frozen-input and runner checks."""
import copy
import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import adaptive_forecasts as a
import adaptive_research as e


class RecentTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(42)
        self.times=np.arange(1000)*a.SECOND
        self.x=rng.normal(size=(1000,2));self.y=2+self.x@np.array([1.,-.5])
        self.fields=['spot_return_5s','spot_return_30s']

    def model(self):
        return a.RecentRidge.fit(self.times,self.x,self.y,self.fields,1040*a.SECOND,30)

    def test_weighted_fit_matches_direct_weighted_centering(self):
        model=self.model();z=model.transform.apply(self.x)[:,1:]
        weight=np.exp2(-(model.at_us-self.times)/(a.HALF_LIFE_SECONDS*a.SECOND));weight/=weight.sum()
        xm=np.sum(weight[:,None]*z,axis=0);ym=np.sum(weight*self.y)
        beta=np.linalg.solve((z-xm).T@((z-xm)*weight[:,None])+a.RIDGE_STRENGTH*np.eye(2),
                             (z-xm).T@(weight*(self.y-ym)))
        np.testing.assert_allclose(model.coefficients,np.r_[ym-xm@beta,beta],rtol=1e-12,atol=1e-12)

    def test_strict_training_label_maturity(self):
        with self.assertRaises(ValueError):
            a.RecentRidge.fit(self.times,self.x,self.y,self.fields,1029*a.SECOND,30)

    def test_strict_online_boundary_and_no_duplicate_labels(self):
        model=self.model();t=np.array([1040])*a.SECOND
        with self.assertRaises(ValueError):model.update(1070*a.SECOND,t,[[1.,2.]],[4.],30)
        model.update(1070*a.SECOND+1,t,[[1.,2.]],[4.],30)
        with self.assertRaises(ValueError):model.update(1080*a.SECOND,t,[[1.,2.]],[4.],30)

    def test_empty_update_preserves_forecast_and_uses_elapsed_time(self):
        model=self.model();before=model.predict(self.x[:4]);weight=model.weight
        model.update(model.at_us+3600*a.SECOND,[],[],[],30)
        self.assertAlmostEqual(model.weight,weight/2)
        np.testing.assert_allclose(model.predict(self.x[:4]),before,rtol=1e-12)

    def test_batch_update_matches_explicit_all_past_weighted_solution(self):
        model=self.model();times=np.arange(1040,1100)*a.SECOND;x=self.x[:60];y=self.y[:60]+.7
        at=1200*a.SECOND;model.update(at,times,x,y,30)
        xx=np.vstack([self.x,x]);yy=np.r_[self.y,y];tt=np.r_[self.times,times]
        z=model.transform.apply(xx);weights=np.exp2(-(at-tt)/(3600*a.SECOND))
        expected=a.solve(z.T@(z*weights[:,None]),z.T@(yy*weights),weights.sum())
        np.testing.assert_allclose(model.coefficients,expected,rtol=1e-12,atol=1e-12)

    def test_future_labels_cannot_change_earlier_predictions(self):
        times=np.arange(1040,1400)*a.SECOND;x=self.x[:360];y=self.y[:360]
        first,traces=a.online_predict(self.model(),times,x,y,30)
        altered=y.copy();altered[200:]+=1000
        second,_=a.online_predict(self.model(),times,x,altered,30)
        known_before=times<=times[200]+30*a.SECOND
        np.testing.assert_array_equal(first[known_before],second[known_before])
        self.assertGreater(np.max(np.abs(first[~known_before]-second[~known_before])),1)
        self.assertTrue(all(t['last_label_end_us']<t['decision_us'] for t in traces))

    def test_five_second_labels_also_wait_for_completion(self):
        times=np.arange(1040,1300)*a.SECOND;x=self.x[:260];y=self.y[:260]
        model=a.RecentRidge.fit(self.times,self.x,self.y,self.fields,1040*a.SECOND,5)
        p,_=a.online_predict(copy.deepcopy(model),times,x,y,5);y2=y.copy();y2[150:]+=100
        q,_=a.online_predict(copy.deepcopy(model),times,x,y2,5)
        np.testing.assert_array_equal(p[times<=times[150]+5*a.SECOND],q[times<=times[150]+5*a.SECOND])

    def test_future_features_do_not_change_past_predictions(self):
        times=np.arange(1040,1400)*a.SECOND;x=self.x[:360].copy();y=self.y[:360]
        p,_=a.online_predict(self.model(),times,x,y,30);x[200:]+=100
        q,_=a.online_predict(self.model(),times,x,y,30)
        np.testing.assert_array_equal(p[:200],q[:200])

    def test_no_compression_of_wall_clock_gap(self):
        times=np.r_[np.arange(1040,1100),np.arange(4700,4760)]*a.SECOND
        _,traces=a.online_predict(self.model(),times,self.x[:120],self.y[:120],30)
        jump=next(t for t in traces if t['decision_us']==4700*a.SECOND)
        self.assertEqual(jump['matured_cursor'],60)
        self.assertLess(jump['effective_weight'],self.model().weight*.6)

    def test_scaling_is_frozen_after_training(self):
        model=self.model();mean=model.transform.mean.copy();high=model.transform.clip.high.copy()
        model.update(1200*a.SECOND,[1100*a.SECOND],[[1e6,-1e6]],[1.],30)
        np.testing.assert_array_equal(model.transform.mean,mean);np.testing.assert_array_equal(model.transform.clip.high,high)

    def test_invalid_and_reversed_inputs_fail(self):
        with self.assertRaises(ValueError):a.RecentRidge.fit(self.times[::-1],self.x,self.y,self.fields,1040*a.SECOND,30)
        with self.assertRaises(ValueError):self.model().predict([[np.nan,0]])
        with self.assertRaises(ValueError):self.model().update(1,[],[],[],30)


class CommitteeTests(unittest.TestCase):
    def test_recovers_useful_member_and_can_choose_zero(self):
        x=np.c_[np.linspace(-2,2,1000),np.ones(1000)]
        fitted=a.convex_weights(x,2*x[:,0])
        self.assertGreater(fitted['weights'][0],.99)
        zero=a.convex_weights(np.abs(x)+1,-np.ones(1000))
        np.testing.assert_array_equal(zero['weights'],np.zeros(2));self.assertEqual(zero['zero_weight'],1)

    def test_simplex_and_scale_invariance(self):
        rng=np.random.default_rng(23);x=rng.normal(size=(1000,3));y=x@np.array([.3,.5,-.7])
        p=a.convex_weights(x,y);q=a.convex_weights(x*100,y*100)
        self.assertTrue((p['weights']>=0).all());self.assertLessEqual(p['weights'].sum(),1)
        np.testing.assert_allclose(p['weights'],q['weights'],rtol=1e-12,atol=1e-12)

    def test_solution_beats_dense_two_member_grid(self):
        rng=np.random.default_rng(12);x=rng.normal(size=(700,2));y=.25*x[:,0]+.4*x[:,1]+rng.normal(size=700)
        model=a.convex_weights(x,y);strength=a.STACK_STRENGTH*np.mean(y*y)
        loss=lambda w:np.mean((y-x@w)**2)+strength*np.sum(w*w)
        best=loss(model['weights'])
        for p in np.arange(0,1.001,.025):
            for q in np.arange(0,1.001-p,.025):self.assertLessEqual(best,loss(np.array([p,q]))+1e-12)


class GuardTests(unittest.TestCase):
    def test_registered_scope_counts_and_no_current_data(self):
        c=e.config();self.assertEqual(c['primary_comparisons'],41)
        self.assertEqual(c['outer_candidate_artifacts'],36);self.assertEqual(c['inner_auxiliary_fits'],48)
        self.assertLess(c['end_us'],1796515200000000)
        self.assertFalse(c['holdout_readable']);self.assertFalse(c['current_depth_eth_readable'])
        self.assertEqual(len(e.CANDIDATES),6)

    def test_bad_cached_hash_refuses_before_decode(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/e.FEATURES;path.parent.mkdir(parents=True);path.write_bytes(b'changed')
            with patch.object(pq,'ParquetFile',side_effect=AssertionError('opened before hash')):
                with self.assertRaises(ValueError):e.check_features(tmp)

    def test_wrong_time_window_refuses_before_value_decode(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/e.FEATURES;path.parent.mkdir(parents=True)
            pq.write_table(pa.table({'ts_local':[e.data.PROTECTED_END-1,e.data.START],'price':[1.,2.]}),path)
            with patch.object(pq.ParquetFile,'read',side_effect=AssertionError('value decode')):
                with self.assertRaises(PermissionError):e.check_features(tmp,expected=e.digest(path))

    def test_release_rejects_modified_dependency(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'guard').write_text('new')
            release=root/'release.json';release.write_text(json.dumps(dict(config=e.config(),guards={'guard':'old'},sources={},versions={})))
            with self.assertRaises(ValueError):e.read_release(root,release)

    def test_inner_cutpoints_purge_both_labels_and_outer_boundary(self):
        for begin,_ in e.data.FOLDS:
            cuts=[e.data.START+int((begin-e.data.START)*f) for f in (.5,.75,1.)]
            for left,right in zip(cuts[:-1],cuts[1:]):
                t=np.arange(left-35*e.data.S,left+5*e.data.S,e.data.S)
                train=t+30*e.data.S<left
                self.assertLess((t[train]+30*e.data.S).max(),left)
                self.assertLessEqual(right,begin)


class RunnerTests(unittest.TestCase):
    def test_real_inner_learners_obey_chronology_and_serialize(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp);(output/'models').mkdir();n=18000;rng=np.random.default_rng(36)
            times=e.data.START+np.arange(n)*e.data.S
            columns={f:rng.normal(size=n) for _,fields in e.old.models().values() for f in fields}
            columns.update(ts_local=times,eligible=np.ones(n,bool));y=.4*columns['spot_return_5s']+rng.normal(size=n)
            table=pa.table(columns);outer=int(times[-1]+e.data.S)
            meta,fits=e.inner_predictions(table,y,outer,output,1,5)
            self.assertEqual(len(fits),8);self.assertGreater(len(meta),8000)
            for fit in fits:
                self.assertLess(fit['last_training_label_end_us'],fit['first_validation_us'])
                self.assertLess(fit['last_meta_label_end_us'],outer)
                self.assertEqual(e.digest(fit['path']),fit['sha256'])
                with Path(fit['path']).open('rb') as handle:model=pickle.load(handle)
                kind,fields=e.old.models()[fit['model']]
                pred=e.old.predict(kind,model,e.array(table,fields)[-10:])
                self.assertTrue(np.isfinite(pred).all())

    def test_failed_attempt_cannot_be_retried_in_another_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'.runtime').mkdir();release=root/'release.json';release.write_text('{}')
            with patch.object(e,'read_release',return_value={}),patch.object(e,'check_features',side_effect=ValueError('synthetic rejected input')):
                with self.assertRaises(ValueError):e.run(root,release,root/'first')
                attempt=root/'.runtime/live-extension-E012-attempt.json';self.assertEqual(json.loads(attempt.read_text())['status'],'FAILED')
                with self.assertRaises(FileExistsError):e.run(root,release,root/'second')
                self.assertEqual(json.loads(attempt.read_text())['status'],'FAILED')

    def test_synthetic_complete_report_and_global_exclusive_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'.runtime').mkdir();plan=root/'.runtime/research-plan.json';plan.write_text('synthetic plan')
            n=48000;start=e.data.START;t=start+np.arange(n)*e.data.S;rng=np.random.default_rng(15)
            columns={f:rng.normal(size=n) for _,fields in e.old.models().values() for f in fields}
            columns.update(ts_local=t,eligible=np.ones(n,bool),y_5s=rng.normal(size=n),y_30s=rng.normal(size=n));table=pa.table(columns)
            folds=[(int(t[i]),int(t[j]) if j<n else int(t[-1]+e.data.S)) for i,j in [(24000,32000),(32000,40000),(40000,48000)]]
            predictions=[];saved=[]
            for fold,(begin,end) in enumerate(folds,1):
                valid=(t>=begin)&(t+30*e.data.S<end)
                for h in (5,30):
                    for name in e.CONTROLS:
                        m=int(valid.sum());predictions.append(pa.table(dict(ts_local=t[valid],fold=np.full(m,fold),horizon_s=np.full(m,h),model=[name]*m,actual_bp=columns[f'y_{h}s'][valid],prediction_bp=np.zeros(m))))
                        if name!='zero':
                            path=root/'.runtime'/f'old-{fold}-{h}-{name}.pkl'
                            with path.open('wb') as handle:pickle.dump({'synthetic':True},handle)
                            saved.append(dict(fold=fold,horizon_s=h,model=name,artifact=str(path.relative_to(root)),sha256=e.digest(path)))
            old_report=root/e.REPORT;old_report.parent.mkdir(parents=True);old_report.write_text(json.dumps(dict(fits=saved)))
            pq.write_table(pa.concat_tables(predictions),root/e.PREDICTIONS)
            with patch.object(e.data,'FOLDS',folds),patch.object(e.quality,'PLAN_SHA',e.digest(plan)),patch.object(e,'check_features',return_value=table),patch.object(e.old,'fit_model',return_value={'synthetic':True}),patch.object(e.old,'predict',side_effect=lambda kind,model,x:np.zeros(len(x))),patch.object(e,'bootstrap',return_value={'blocks':50,'mse_gain_ci95':[-1.,1.],'p':1.}):
                release=root/'release.json';release.write_text(json.dumps(dict(config=e.config(),guards={},sources={},versions={})))
                report=e.run(root,release,root/'results')
                self.assertEqual(len(report['fits']),36);self.assertEqual(len(report['inner_fits']),48)
                self.assertEqual(len(report['adaptive_traces']),12);self.assertEqual(len(report['scores']),88)
                self.assertEqual(report['primary_comparisons'],41);self.assertEqual(report['cumulative_evaluated_primary_comparisons'],350)
                attempt=root/'.runtime/live-extension-E012-attempt.json';self.assertEqual(json.loads(attempt.read_text())['status'],'COMPLETE')
                with self.assertRaises(FileExistsError):e.run(root,release,root/'other-output')
                self.assertEqual(json.loads(attempt.read_text())['status'],'COMPLETE')

    def test_pairwise_inference_refuses_different_timestamps(self):
        row=dict(ts_local=np.arange(100)*e.data.S,fold=np.ones(100),actual_bp=np.ones(100),prediction_bp=np.zeros(100),tail=np.zeros(100,bool))
        rows={(5,'W_H3'):copy.deepcopy(row),(5,'H3'):copy.deepcopy(row)};rows[5,'H3']['ts_local'][-1]+=1
        with self.assertRaises(ValueError):e.comparisons(rows)


if __name__=='__main__':unittest.main()
