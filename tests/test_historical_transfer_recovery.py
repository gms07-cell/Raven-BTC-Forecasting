"""Synthetic recovery integration; no real feeds, original attempts or scores."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pyarrow as pa
import historical_transfer as h
import historical_transfer_recovery as recovery

class RecoveryTests(unittest.TestCase):
 def raw(self,n):
  rng=np.random.default_rng(717);raw=dict(depth=rng.uniform(1,5,n),spread=rng.uniform(.1,.2,n),queue=rng.uniform(-1,1,n))
  for v in ('spot','perp'):
   raw[v+'_return']=rng.normal(0,.1,(n,2));raw[v+'_total']=rng.uniform(1,3,(n,2));raw[v+'_flow']=rng.uniform(-1,1,(n,2));raw[v+'_signed']=raw[v+'_flow']*raw[v+'_total']
  return raw
 def test_checkpoints_replace_only_after_serialization(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'fits.json';recovery.checkpoint(p,[1]);recovery.checkpoint(p,[1,2]);self.assertEqual(h.read(p),[1,2])
   with self.assertRaises(ValueError):recovery.checkpoint(p,float('nan'))
   self.assertEqual(h.read(p),[1,2])
 def test_terminal_state_is_not_reset(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'attempt.json';h.exclusive(p,dict(status='RUNNING'));recovery.finish(p,'FAILED',error='fixture')
   with self.assertRaises(ValueError):recovery.finish(p,'COMPLETE')
   with self.assertRaises(FileExistsError):h.exclusive(p,dict(status='RUNNING'))
   self.assertEqual(h.read(p)['status'],'FAILED')
 def test_restore_has_identical_predictions(self):
  raw=self.raw(200);mask=np.ones(200,bool);y=raw['spot_return'][:,0]
  fit=h.er.fit_model('S',[raw],[mask],[y]);saved=recovery.restore(fit.parameters())
  np.testing.assert_array_equal(fit.predict(raw,mask),saved.predict(raw,mask))
 def test_existing_recovery_refused(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);(root/'.runtime/E013-recovery').mkdir(parents=True)
   original=root/'.runtime/E013-results';original.mkdir()
   h.exclusive(root/'.runtime/E013-recovery-release.json',dict(bound_files={}))
   h.exclusive(root/'.runtime/E013-release.json',dict(inputs={},source_sha256={}))
   h.exclusive(root/'.runtime/live-extension-E013-attempt.json',dict(status='FAILED'))
   h.exclusive(original/'fits.json',[dict(model='HIST48_S',horizon=5)])
   with self.assertRaises(FileExistsError):recovery.run(root)
   self.assertEqual(h.read(root/'.runtime/live-extension-E013-attempt.json')['status'],'FAILED')
 def test_end_to_end_fixture_saved_fit_reused(self):
  n=12000;raw=self.raw(n);ts=np.arange(n)*h.r.SECOND;mask=np.ones(n,bool);mask[-31:]=False
  columns=dict(ts_local=ts,eligible=mask)
  for v in ('spot','perp'):
   for field in ('return','flow'):
    for j,w in enumerate((5,30)):columns[f'{v}_{field}_{w}s']=raw[v+'_'+field][:,j]
  columns.update(spot_spread_bp=raw['spread'],spot_queue_imbalance=raw['queue'])
  for w in (5,30):columns[f'y_{w}s']=.1*raw['spot_return'][:,0]+np.random.default_rng(w).normal(0,.1,n)
  table=pa.table(columns);hr=self.raw(240);hy={5:hr['spot_return'][:,0]*.1,30:hr['spot_return'][:,1]*.1};hm=np.ones(240,bool)
  saved=dict(model='HIST48_S',horizon=5,training_n=240,parameters=h.er.fit_model('S',[hr],[hm],[hy[5]]).parameters())
  def history(*args,**kwargs):return [hr.copy()],{k:[v.copy()] for k,v in hy.items()},[hm.copy()],[dict(day='FIXTURE',eligible_seconds=240)]
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);(root/'.runtime').mkdir();(root/'.runtime/E013-release.json').write_text('{}')
   out=root/'output';out.mkdir();(out/'models').mkdir();attempt=out/'attempt.json';h.exclusive(attempt,dict(status='RUNNING'))
   rel=dict(new_dates=['FIXTURE'],source_commit='SYNTHETIC',source_sha256={},unavailable_reason=None)
   with patch.object(recovery,'historical_training',side_effect=history),patch.object(recovery,'summarise',side_effect=lambda rows:h.summarise(rows,20)),patch.object(h.r,'fit_ridge',wraps=h.r.fit_ridge) as ridge,patch.object(h.cal,'fit_tree',wraps=h.cal.fit_tree) as tree,patch.object(h.er,'fit_model',wraps=h.er.fit_model) as historical:
    result=recovery.execute(root,rel,out,SimpleNamespace(start_us=0),table,raw,mask,saved)
    self.assertEqual(ridge.call_count,12);self.assertEqual(tree.call_count,6);self.assertEqual(historical.call_count,31)
   recovery.finish(attempt,'COMPLETE',report_sha256=h.q.digest(out/'report.json'))
   self.assertEqual(h.read(attempt)['status'],'COMPLETE');self.assertEqual(result['fits'],50)
   self.assertEqual(result['evaluated_comparisons'],66);self.assertEqual(result['recovery_fit_calls'],49)
   self.assertEqual(len(h.read(out/'fits.json')),50);self.assertTrue((out/'predictions.parquet').exists())
   self.assertEqual(h.read(out/'fits.json')[0]['parameters'],saved['parameters'])

if __name__=='__main__':unittest.main()
