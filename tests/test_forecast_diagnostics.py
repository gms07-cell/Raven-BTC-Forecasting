"""Synthetic D058 audit checks; these are not live-data or predictive evidence."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import forecast_diagnostics as d


class DiagnosticTests(unittest.TestCase):
    def test_old_and_new_score_schema_and_ambiguity(self):
        for extra in ({'group':'fold_1'},{'fold':1}):
            row=dict(model='H3',horizon_s=5,rmse_bp=2.,**extra)
            self.assertEqual(d.saved_score({'scores':[row]},'H3',5,1),row)
            with self.assertRaises(ValueError):d.saved_score({'scores':[row,row]},'H3',5,1)

    def test_error_decomposition_including_bias(self):
        y=np.array([-4.,1.,2.,7.]);p=np.array([2.,0.,1.,3.])
        m=d.metrics(y,p)
        self.assertAlmostEqual(m['mse_excess_bp2'],np.mean((y-p)**2)-np.mean(y*y))
        self.assertAlmostEqual(m['mse_excess_bp2'],m['prediction_variance_bp2']-m['twice_covariance_bp2']+m['mean_component_bp2'])

    def test_orthogonal_forecasts_only_add_error(self):
        m=d.metrics([-1.,1.,-1.,1.],[-2.,-2.,2.,2.])
        self.assertEqual(m['twice_target_prediction_bp2'],0.)
        self.assertEqual(m['mse_excess_bp2'],4.)
        self.assertLess(m['rmse_gain_percent'],0)

    def test_calibration_slope_is_descriptive(self):
        p=np.array([-2.,-1.,1.,2.]);m=d.metrics(3*p+4,p)
        self.assertAlmostEqual(m['slope'],3)
        self.assertAlmostEqual(m['intercept_bp'],4)

    def test_zero_is_abstention_not_direction(self):
        m=d.metrics([-1.,1.,0.],[0.,1.,2.])
        self.assertEqual(m['nonzero_direction_n'],2)
        self.assertEqual(m['directional_n'],1)
        self.assertEqual(m['sign_accuracy'],.5)
        self.assertEqual(m['conditional_sign_accuracy'],1.)

    def test_constant_and_empty_forecasts(self):
        self.assertIsNone(d.metrics([],[]))
        m=d.metrics([-1.,1.],[0.,0.])
        self.assertIsNone(m['pearson']);self.assertIsNone(m['slope'])
        self.assertEqual(m['rmse_gain_percent'],0.)

    def test_reject_invalid_values_and_shape(self):
        for y,p in [([np.nan],[0]),([1],[np.inf]),([1],[1,2]),([[1]],[[1]])]:
            with self.assertRaises(ValueError):d.metrics(y,p)

    def test_path_uses_peak_before_trough(self):
        m=d.path_summary(np.arange(5),np.array([100.,120.,90.,np.nan,110.]))
        self.assertAlmostEqual(m['net_percent'],10.)
        self.assertAlmostEqual(m['max_drawdown_percent'],25.)
        self.assertEqual((m['peak_us'],m['trough_us']),(1,2))

    def test_past_activity_is_causal_and_gap_sensitive(self):
        a=np.arange(1.,12.);b=a.copy();b[8:]=1000.
        np.testing.assert_array_equal(d.rolling_past_rms(a,3)[:8],d.rolling_past_rms(b,3)[:8])
        a[4]=np.nan;r=d.rolling_past_rms(a,3)
        self.assertTrue(np.isnan(r[4:7]).all());self.assertTrue(np.isfinite(r[7]))

    def test_whole_file_guard_including_later_row_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'mixed.parquet'
            pq.write_table(pa.table({'ts_local':[1*d.S,2*d.S,100*d.S],'price':[1.,2.,3.]}),p,row_group_size=2)
            with self.assertRaises(PermissionError):d.check_bounds(pq.ParquetFile(p),0,100*d.S)

    def test_guard_excludes_label_touching_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'labels.parquet';pq.write_table(pa.table({'ts_local':[70*d.S]}),p)
            with self.assertRaises(PermissionError):d.check_bounds(pq.ParquetFile(p),0,100*d.S,30)
            d.check_bounds(pq.ParquetFile(p),0,101*d.S,30)

    def test_guard_rejects_null_missing_or_absent_statistics(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i,(table,stats) in enumerate([(pa.table({'ts_local':pa.array([None],type=pa.int64())}),True),
                                             (pa.table({'price':[1.]}),True),
                                             (pa.table({'ts_local':[1]}),False)]):
                p=Path(tmp)/f'{i}.parquet';pq.write_table(table,p,write_statistics=stats)
                with self.assertRaises(PermissionError):d.check_bounds(pq.ParquetFile(p),0,100)

    def test_hash_failure_precedes_parquet_open(self):
        with patch.object(d,'digest',return_value='wrong'),patch.object(d.pq,'ParquetFile') as opened:
            with self.assertRaises(ValueError):d.guarded_table('.', 'new')
            opened.assert_not_called()

    def test_boundary_failure_precedes_value_read(self):
        from types import SimpleNamespace
        s=SimpleNamespace(has_min_max=True,null_count=0,num_values=1,min=d.END,max=d.END)
        group=SimpleNamespace(num_rows=1,column=lambda _:SimpleNamespace(statistics=s))
        from unittest.mock import Mock
        pf=Mock();pf.schema_arrow.get_field_index.return_value=0
        pf.metadata=SimpleNamespace(num_row_groups=1,row_group=lambda _:group)
        with patch.object(d,'digest',return_value=d.INPUTS['new'][1]),patch.object(d.pq,'ParquetFile',return_value=pf):
            with self.assertRaises(PermissionError):d.guarded_table('.', 'new')
            pf.read.assert_not_called()


if __name__=='__main__':unittest.main()
