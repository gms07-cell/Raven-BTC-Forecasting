"""Synthetic saved-artifact recovery, including float32 sequence forecasts."""
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout
import io
import json
from unittest.mock import patch
import numpy as np
import pyarrow as pa
import joblib
import torch
import live_quality as q
import microstructure_models as m
import microstructure_recovery as a


class RecoveryTests(unittest.TestCase):
    def test_full_mixed_precision_failure_recovers_without_refitting(self):
        import test_microstructure as fixture
        fixture.IntegrationTests.setUpClass()
        f=fixture.IntegrationTests
        try:
            names=('R_WM','L_ALL','C15','SEQ_RIDGE','CNN_GRU')
            with tempfile.TemporaryDirectory() as t,patch.object(m,'MODELS',names),redirect_stdout(io.StringIO()):
                directory=Path(t)/'models'
                with self.assertRaises(pa.ArrowTypeError):
                    a.e.evaluate(f.table,f.plan,f.references,directory)
                fits=json.loads((directory/'progress-fold3-30s.json').read_text())['fits']
                with patch.object(m,'fit_predict',side_effect=AssertionError('Must not refit')):
                    pred,classes=a.reconstruct(f.table,f.plan,f.references,fits,directory)
                for h in (5,30):
                    ref=a.e.select(pred,h,'zero')
                    for name in a.e.REFERENCES+m.CONTROLS+names:
                        actual=a.e.select(pred,h,name)
                        np.testing.assert_array_equal(actual['ts_local'].to_numpy(),ref['ts_local'].to_numpy())
                        np.testing.assert_array_equal(actual['actual_bp'].to_numpy(),ref['actual_bp'].to_numpy())
                self.assertEqual(pred['prediction_bp'].type,pa.float64())
                self.assertEqual(len(classes),6)
                invalid=f.table['e008_eligible'].to_numpy().copy();invalid[-1]=True
                table=f.table.set_column(f.table.schema.get_field_index('e008_eligible'),'e008_eligible',pa.array(invalid))
                with self.assertRaises(PermissionError):a.reconstruct(table,f.plan,f.references,fits,directory)
        finally:
            fixture.IntegrationTests.tearDownClass()

    def test_both_sequence_artifacts_reproduce_without_fitting(self):
        rng=np.random.default_rng(10);x=rng.normal(size=(80,30,10)).astype('float32');y=x[:,-1,0]
        with tempfile.TemporaryDirectory() as t:
            for neural in (False,True):
                model,meta=m.fit_sequence(x[:50],y[:50],neural)
                expected=m.predict_sequence(model,x[50:],neural)
                name='CNN_GRU' if neural else 'SEQ_RIDGE'
                record=dict(model=name,features=list(range(10)),**meta)
                path=Path(t)/('model.pt' if neural else 'model.joblib')
                if neural:torch.save(dict(state_dict=model[0].state_dict(),metadata=dict(record)),path)
                else:joblib.dump(model,path)
                record.update(artifact=path.name,artifact_sha256=q.digest(path))
                with patch.object(m,'fit_sequence',side_effect=AssertionError('No refit')):
                    loaded=a.load_model(path,record);actual,prob=a.prediction(loaded,name,x[50:])
                self.assertEqual(actual.dtype,np.dtype('float64'))
                np.testing.assert_array_equal(actual,expected.astype('float64'))
                self.assertIsNone(prob)
                mixed=pa.concat_tables([pa.table(dict(prediction_bp=np.ones(2))),pa.table(dict(prediction_bp=actual))])
                self.assertEqual(len(mixed),32)

    def test_artifact_hash_rejected_before_deserialization(self):
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'bad';path.write_bytes(b'bad')
            with patch.object(joblib,'load',side_effect=AssertionError('Must not deserialize')):
                with self.assertRaises(ValueError):a.load_model(path,dict(model='R_ALL',artifact_sha256='wrong'))

    def test_base_and_boosted_artifacts_reproduce_without_fitting(self):
        rng=np.random.default_rng(11);x=rng.normal(size=(700,3));y=x[:,0]
        with tempfile.TemporaryDirectory() as t:
            for name in ('R_ALL','T_ALL','L_ALL','C15'):
                expected,_,meta,model=m.fit_predict(name,x[:650],y[:650],x[650:],spread=np.zeros(650))
                path=Path(t)/(name+'.joblib');joblib.dump(model,path)
                record=dict(model=name,artifact_sha256=q.digest(path))
                with patch.object(m,'fit_predict',side_effect=AssertionError('No refit')):
                    actual,_=a.prediction(a.load_model(path,record),name,x[650:])
                np.testing.assert_array_equal(actual,expected)


if __name__=='__main__':unittest.main()
