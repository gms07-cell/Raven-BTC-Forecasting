"""D062 synthetic fixtures only. No production holdout payload is accessed."""
from pathlib import Path
from unittest.mock import patch
import copy
import json
import os
import shutil
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import final_holdout as f
import final_holdout_data as d
import research as r
from research_example import make_example


class FinalHoldoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();cls.base=Path(cls.temp.name)/'fixture';cls.base.mkdir()
        cls.plan=make_example(cls.base/'data',seconds=9000)
        streams={}
        for feed in d.c.BYBIT_FEEDS:
            folder=cls.base/'data/raw'/feed.venue/d.c.SYMBOL/feed.stream
            paths=list(folder.rglob('*.parquet'))
            t=pa.concat_tables([pq.ParquetFile(p).read() for p in paths]).sort_by('ts_local')
            streams[feed.name]=t.to_pylist()
            for p in paths:p.unlink()
            for i in range(0,len(t),20):
                chunk=t.slice(i,20);stamp=int(chunk['ts_local'][0].as_py())
                from datetime import datetime,timezone
                dest=folder/datetime.fromtimestamp(stamp/r.SECOND,timezone.utc).strftime('%Y-%m-%d/%H')/f'{stamp}.parquet'
                dest.parent.mkdir(parents=True,exist_ok=True);pq.write_table(chunk,dest)
                # Stable distinct publication-order timestamps on all files.
                os.utime(dest,ns=(stamp*1000,stamp*1000))
        cls.grid=r.build_grid(streams,cls.plan.start_us,cls.plan.development_end_us)
        cls.inv=d.inventory(cls.base,cls.plan)
        prep=cls.base/f.PREPARATION;prep.mkdir(parents=True)
        cls.fits=f.fit_and_save(cls.grid,cls.plan.development_end_us,prep)

    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)/'case';shutil.copytree(self.base,self.root)
        self.plan=self.__class__.plan;self.inv=copy.deepcopy(self.__class__.inv)
        self.release={'fits':copy.deepcopy(self.fits)}

    def permit(self):
        p=self.root/f.ATTEMPT;f.claim_attempt(p,self.plan.run_id,'fixture',True)
        return d.DecodePermit(self.plan.run_id,self.plan.development_end_us,self.plan.end_us,p,'fixture',synthetic=True)

    def first(self):return self.inv['parts'][d.c.BYBIT_FEEDS[0].name][0]

    def rewrite(self,entry,table):
        p=self.root/entry['path'];pq.write_table(table,p)
        stat=p.stat();pf=pq.ParquetFile(p);low,high=d.q.file_bounds(pf)
        entry.update(bytes=stat.st_size,mtime_ns=stat.st_mtime_ns,sha256=d.q.digest(p),min_us=low,max_us=high,rows=len(table))

    def test_inventory_never_decodes(self):
        with patch.object(pq.ParquetFile,'read',side_effect=AssertionError('payload read')):
            inv=d.inventory(self.root,self.plan)
        self.assertEqual(inv['market_value_reads'],0)
        self.assertEqual(set(inv['parts']),{x.name for x in d.c.BYBIT_FEEDS})

    def test_decode_needs_live_attempt(self):
        with patch.object(pq.ParquetFile,'read',side_effect=AssertionError('payload read')):
            with self.assertRaises(PermissionError):d.decode(self.root,self.first(),None)

    def test_completed_attempt_cannot_decode(self):
        permit=self.permit();state=f.load(permit.attempt);state['status']='COMPLETE';f.replace_state(permit.attempt,state)
        with self.assertRaises(PermissionError):d.decode(self.root,self.first(),permit)

    def test_attempt_exclusive_even_after_failure(self):
        p=self.root/f.ATTEMPT;f.claim_attempt(p,self.plan.run_id,'fixture',True)
        f.replace_state(p,{'status':'FAILED'})
        with self.assertRaises(FileExistsError):f.claim_attempt(p,self.plan.run_id,'fixture',True)

    def test_wrong_activation_refuses_before_preflight(self):
        with patch.object(f,'preflight',side_effect=AssertionError('preflight')):
            with self.assertRaises(PermissionError):f.run_once(self.root,'abc','wrong')
        self.assertFalse((self.root/f.ATTEMPT).exists())

    def test_synthetic_engine_refuses_real_mode(self):
        with self.assertRaises(PermissionError):f.execute_once(self.root,self.plan,self.release,self.inv,'fixture',synthetic=False)

    def test_mixed_end_file_refused_before_decode(self):
        permit=self.permit();entry=self.first();t=pq.ParquetFile(self.root/entry['path']).read()
        ts=t['ts_local'].to_pylist();ts[-1]=self.plan.end_us
        t=t.set_column(t.schema.get_field_index('ts_local'),'ts_local',pa.array(ts));self.rewrite(entry,t)
        with patch.object(pq.ParquetFile,'read',side_effect=AssertionError('decoded mixed')):
            with self.assertRaises(PermissionError):d.decode(self.root,entry,permit)

    def test_mixed_start_file_refused_before_decode(self):
        permit=self.permit();entry=self.first();t=pq.ParquetFile(self.root/entry['path']).read()
        ts=t['ts_local'].to_pylist();ts[0]=self.plan.development_end_us-1
        t=t.set_column(t.schema.get_field_index('ts_local'),'ts_local',pa.array(ts));self.rewrite(entry,t)
        with self.assertRaises(PermissionError):d.decode(self.root,entry,permit)

    def test_changed_hash_refused(self):
        permit=self.permit();entry=self.first();entry['sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'hash'):d.decode(self.root,entry,permit)

    def test_wrong_identity_refused(self):
        permit=self.permit();entry=self.first();t=pq.ParquetFile(self.root/entry['path']).read()
        t=t.set_column(t.schema.get_field_index('symbol'),'symbol',pa.array(['ETHUSDT']*len(t)));self.rewrite(entry,t)
        with self.assertRaisesRegex(ValueError,'identity'):d.decode(self.root,entry,permit)

    def test_missing_footer_statistics_refused(self):
        permit=self.permit();entry=self.first();p=self.root/entry['path'];t=pq.ParquetFile(p).read();pq.write_table(t,p,write_statistics=False)
        with self.assertRaises(ValueError):d.decode(self.root,entry,permit)

    def test_path_escape_refused(self):
        with self.assertRaises(PermissionError):d.contained(self.root,'../elsewhere')

    def test_training_target_boundary_refused(self):
        grid=self.grid;flags=grid['eligible'].to_numpy().copy();flags[-1]=True
        grid=grid.set_column(grid.schema.get_field_index('eligible'),'eligible',pa.array(flags))
        with self.assertRaises(PermissionError):f.training_arrays(grid,self.plan.development_end_us)

    def test_no_training_during_complete_synthetic_evaluation(self):
        with patch.object(f,'fit_and_save',side_effect=AssertionError('refit')),patch.object(r,'fit_ridge',side_effect=AssertionError('ridge fit')),patch.object(f.ce,'fit_tree',side_effect=AssertionError('tree fit')):
            result=f.execute_once(self.root,self.plan,self.release,self.inv,'fixture',synthetic=True)
        self.assertTrue(result['synthetic']);self.assertEqual(result['status'],'INSUFFICIENT_DATA')
        self.assertEqual(len(result['contrasts']),5)
        self.assertEqual(result['primary_comparisons_evaluated'],5)
        self.assertTrue(all(not x['positive_evidence'] for x in result['contrasts']))
        self.assertFalse(result['model_replacement_performed'])
        self.assertTrue((self.root/f.OUTPUT/'predictions.parquet').exists())
        self.assertEqual(f.load(self.root/f.ATTEMPT)['status'],'INSUFFICIENT_DATA')
        with self.assertRaises(FileExistsError):f.execute_once(self.root,self.plan,self.release,self.inv,'fixture',synthetic=True)

    def test_failure_consumes_attempt_and_preserves_evidence(self):
        with patch.object(d,'audit_values',side_effect=ValueError('fixture failure')):
            with self.assertRaises(ValueError):f.execute_once(self.root,self.plan,self.release,self.inv,'fixture',synthetic=True)
        self.assertEqual(f.load(self.root/f.ATTEMPT)['status'],'FAILED')
        self.assertTrue((self.root/f.OUTPUT/'failure.json').exists())
        with self.assertRaises(FileExistsError):f.execute_once(self.root,self.plan,self.release,self.inv,'fixture',synthetic=True)

    def test_missing_quote_blocks_history_and_targets(self):
        permit=self.permit();audit=d.audit_values(self.root,self.inv,permit)
        cut=self.plan.development_end_us+500*r.SECOND
        audit['excluded_intervals'].append((cut,cut+10*r.SECOND))
        out=self.root/'gridtest';out.mkdir()
        grid=d.build_final_grid(self.root,self.inv,permit,audit,out)
        ts=grid['ts_local'].to_numpy();good=grid['eligible'].to_numpy()
        affected=(ts>=cut-30*r.SECOND)&(ts<=cut+41*r.SECOND)
        self.assertFalse(good[affected].any())
        self.assertFalse(good[ts+30*r.SECOND>=self.plan.end_us].any())

    def test_recovered_clock_and_source_anomalies_quarantined(self):
        permit=self.permit();entry=self.first();t=pq.ParquetFile(self.root/entry['path']).read();ts=t['ts_local'].to_pylist();ts[5]=ts[4]-1
        t=t.set_column(t.schema.get_field_index('ts_local'),'ts_local',pa.array(ts));self.rewrite(entry,t)
        audit=d.audit_values(self.root,self.inv,permit)
        self.assertEqual(audit['streams'][entry['feed']]['clock_backsteps'],1)
        self.assertTrue(audit['excluded_intervals'])

    def test_unrecovered_clock_fails(self):
        permit=self.permit();entry=self.first();t=pq.ParquetFile(self.root/entry['path']).read();ts=t['ts_local'].to_pylist();ts[-1]=ts[-2]-1
        t=t.set_column(t.schema.get_field_index('ts_local'),'ts_local',pa.array(ts));self.rewrite(entry,t)
        with self.assertRaisesRegex(ValueError,'Unrecovered'):d.audit_values(self.root,self.inv,permit)

    def test_conflicting_and_late_duplicate_trade(self):
        dedup=d.TradeDeduplicator(self.root/'dedup.sqlite');self.addCleanup(dedup.close)
        row=dict(agg_id=1,ts_local=100,qty=2.,price=10.,is_buyer_maker=True)
        self.assertEqual(len(dedup.keep('spot',[row])),1)
        self.assertEqual(dedup.keep('spot',[dict(row,ts_local=200)]),[])
        with self.assertRaisesRegex(ValueError,'Conflicting'):dedup.keep('spot',[dict(row,qty=3.)])

    def test_changed_model_hash_fails_before_unpickling(self):
        fake=dict(fits=[dict(self.fits[0],sha256='0'*64)])
        with self.assertRaises(ValueError):f.predict_frozen(self.grid,fake,self.root/f.PREPARATION)

    def test_zero_abstains_and_threshold_counts(self):
        y=np.array([0.,1.,-2.,6.]);p=np.zeros(4);m=f.metric(y,p,zero=True)
        self.assertEqual(m['directional']['0.5']['calls'],0)
        self.assertEqual(m['directional']['0.5']['abstentions'],3)
        self.assertIsNone(m['directional']['0.5']['accuracy'])

    def test_bootstrap_exact_tie(self):
        ts=np.arange(1200)*r.SECOND;u=f.uncertainty(ts,np.zeros(1200),np.zeros(1200),123)
        self.assertEqual(u['approximate_p'],1.0);self.assertEqual(u['mse_gain_ci95'],[0.,0.])

    def test_quality_gates_do_not_resplit(self):
        start=0;end=12000*r.SECOND;ts=np.arange(0,end,r.SECOND);good=np.ones(len(ts),bool)
        grid=pa.table(dict(ts_local=ts,eligible=good));self.assertTrue(f.coverage(grid,start,end)['sufficient'])
        good[:4000]=False;grid=grid.set_column(1,'eligible',pa.array(good))
        cov=f.coverage(grid,start,end);self.assertFalse(cov['sufficient']);self.assertEqual(cov['thirds'][0]['coverage'],0.)

    def test_no_retained_rows_is_insufficient(self):
        ts=np.arange(0,12000*r.SECOND,r.SECOND);grid=pa.table(dict(ts_local=ts,eligible=np.zeros(len(ts),bool)))
        report=f.summarise(grid,np.array([],dtype=np.int64),{}, {},0,12000*r.SECOND)
        self.assertEqual(report['status'],'INSUFFICIENT_DATA');self.assertEqual(report['primary_comparisons_evaluated'],0)


    def test_source_clock_policy_is_five_seconds_not_two(self):
        permit=self.permit();entry=self.inv['parts'][d.c.BYBIT_FEEDS[1].name][0]
        t=pq.ParquetFile(self.root/entry['path']).read();source=t['ts_exchange'].to_pylist();ts=t['ts_local'].to_pylist()
        source[5]=ts[5]-6*r.SECOND;source[6]=ts[6]-3*r.SECOND
        t=t.set_column(t.schema.get_field_index('ts_exchange'),'ts_exchange',pa.array(source));self.rewrite(entry,t)
        audit=d.audit_values(self.root,self.inv,permit)
        self.assertEqual(audit['streams'][entry['feed']]['absolute_source_difference_over_5s'],1)
        self.assertIn((ts[5]//r.SECOND*r.SECOND,(ts[5]//r.SECOND+3)*r.SECOND),audit['excluded_intervals'])

    def test_input_price_invalid_fails_closed(self):
        permit=self.permit();entry=self.first();t=pq.ParquetFile(self.root/entry['path']).read()
        values=t['bid_px'].to_pylist();values[2]=float('nan')
        t=t.set_column(t.schema.get_field_index('bid_px'),'bid_px',pa.array(values));self.rewrite(entry,t)
        with self.assertRaisesRegex(ValueError,'numeric'):d.audit_values(self.root,self.inv,permit)

    def test_gap_bootstrap_splits_clusters(self):
        ts=np.array([0,1,2,100,101,300,301])*r.SECOND
        self.assertEqual(f.uncertainty(ts,np.zeros(7),np.zeros(7),3)['blocks'],3)

    def test_five_primary_claims_and_holm_match_hand_calculation(self):
        ts=np.arange(12000,dtype=np.int64)*r.SECOND
        grid=pa.table(dict(ts_local=ts,eligible=np.ones(len(ts),bool)))
        y=np.sin(np.arange(len(ts))/20)+.1
        labels={5:y,30:y*2};pred={}
        for h,names in f.MODEL_NAMES.items():
            pred[h,'zero']=np.zeros(len(ts))
            for name in names:pred[h,name]=labels[h]*{'H2':.1,'H3':.2,'T_spot':.3}[name]
        ps=iter([.01,.04,.03,.001,.2])
        def fake(*args):return dict(blocks=40,mse_gain_ci95=[.001,1.],approximate_p=next(ps))
        with patch.object(f,'uncertainty',side_effect=fake):report=f.summarise(grid,ts,labels,pred,0,12000*r.SECOND)
        np.testing.assert_allclose([x['holm_p'] for x in report['contrasts']],[.04,.09,.09,.005,.2])
        for item in report['contrasts']:
            h=item['horizon_s'];a=pred[h,item['candidate']];b=pred[h,item['reference']]
            self.assertAlmostEqual(item['mse_saving_bp2'],np.mean((labels[h]-b)**2-(labels[h]-a)**2))
        self.assertEqual(report['status'],'COMPLETE')
        self.assertEqual([x['positive_evidence'] for x in report['contrasts']],[True,False,False,True,False])


    def test_preflight_checks_without_payload_or_model_reads(self):
        from contextlib import ExitStack
        prep=self.root/f.PREPARATION
        inputs=copy.deepcopy(self.inv)
        f.save_new(prep/'inputs.json',inputs);f.save_new(prep/'protocol.json',f.PROTOCOL)
        fits=copy.deepcopy(self.fits)
        for item in fits:item['train_n']=185945
        release=dict(status='FROZEN_READY_FOR_PREFLIGHT',project_root=str(self.root.resolve()),
                     source_commit='synthetic-fixture',plan_sha256=f.q.PLAN_SHA,protocol_sha256=f.digest_json(f.PROTOCOL),
                     holdout_value_reads=0,source_sha256={'fixture':'fixture'},dependencies={n:f.version(n) for n in f.DEPENDENCIES},
                     development_prepared_sha256=f.old.PREPARED_SHA,development_grid_sha256='fixture',
                     inputs_sha256=f.q.digest(prep/'inputs.json'),fits=fits)
        f.save_new(prep/'release.json',release);sha=f.q.digest(prep/'release.json')
        f.save_new(self.root/f.TRAIN_ATTEMPT,dict(status='COMPLETE',release_sha256=sha))
        original_require=f.live.require_hash
        def check(path,expected):
            if str(f.old.PREPARED) in str(path):return  # Synthetic development binding only.
            return original_require(path,expected)
        import joblib
        with ExitStack() as stack:
            stack.enter_context(patch.object(f,'verify_plan',return_value=self.plan))
            stack.enter_context(patch.object(f,'bind_source',return_value={'fixture':'fixture'}))
            stack.enter_context(patch.object(f.live,'require_hash',side_effect=check))
            stack.enter_context(patch.object(pq.ParquetFile,'read',side_effect=AssertionError('market payload')))
            stack.enter_context(patch.object(joblib,'load',side_effect=AssertionError('model unpickle')))
            self.assertEqual(f.preflight(self.root,sha)[2],inputs)
            # A changed input fails before it could reach the decoder.
            changed=self.root/self.first()['path']
            with changed.open('ab') as stream:stream.write(b'corrupt')
            with self.assertRaises(Exception):f.preflight(self.root,sha)
        self.assertFalse((self.root/f.ATTEMPT).exists())

    def test_invalid_training_values_refused(self):
        grid=self.grid;values=grid['spot_flow_5s'].to_numpy().copy();values[100]=float('nan')
        grid=grid.set_column(grid.schema.get_field_index('spot_flow_5s'),'spot_flow_5s',pa.array(values))
        out=self.root/'invalid-training';out.mkdir()
        with self.assertRaises(ValueError):f.fit_and_save(grid,self.plan.development_end_us,out)

    def test_storage_failure_is_preflight_not_an_attempt(self):
        from types import SimpleNamespace
        with patch.object(f.shutil,'disk_usage',return_value=SimpleNamespace(free=1)):
            with self.assertRaises(OSError):f.check_storage(self.root,self.inv)
        self.assertFalse((self.root/f.ATTEMPT).exists())

if __name__=='__main__':unittest.main()
