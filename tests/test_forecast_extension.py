"""E006 synthetic tests: no access to live data or the real holdout."""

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

import forecast_extension as e
import live_quality as q
import research as r
from research_example import make_example


class MovementTests(unittest.TestCase):
    def test_stable_sigmoid_and_regularised_logistic_gradient(self):
        np.testing.assert_allclose(e.sigmoid([-1000, 0, 1000]), [0, 0.5, 1])
        x = np.linspace(-3, 3, 120)[:, None]
        y = (np.arange(120) % 5 < np.clip((x[:, 0] + 3) / 6 * 5, 0, 5)).astype(float)
        model = e.fit_probability(x, y)
        p = model.predict(x)
        z = (x - model.mean) / model.scale
        grad = (
            z.T @ (p - y) / len(y) + e.CONFIG["logistic_strength"] * model.coefficient
        )
        self.assertLess(np.max(np.abs(grad)), 1e-8)
        self.assertLess(abs(np.mean(p - y)), 1e-8)
        self.assertLess(p[0], p[-1])
        self.assertLessEqual(model.iterations, 100)

    def test_one_class_and_no_moves_are_explicit_fallbacks(self):
        x = np.ones((40, 2))
        model = e.fit_movement(x, np.zeros(40))
        pred, p, mu = model.predict(np.array([[2.0, 3.0], [4.0, 5.0]]))
        np.testing.assert_allclose(p, 0.5 / 41)
        np.testing.assert_array_equal(pred, [0.0, 0.0])
        np.testing.assert_array_equal(mu, [0.0, 0.0])
        self.assertEqual(model.nonzero_training_rows, 0)
        self.assertIsNone(model.conditional)
        all_moves = e.fit_probability(x, np.ones(40))
        self.assertAlmostEqual(all_moves.constant_probability, 40.5 / 41)

    def test_conditional_fit_sees_only_training_moves_but_predicts_every_row(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(150, 3))
        y = x[:, 0] + rng.normal(size=150) * 0.1
        y[::3] = 0
        with patch.object(r, "fit_ridge", wraps=r.fit_ridge) as ridge:
            model = e.fit_movement(x, y)
        np.testing.assert_array_equal(ridge.call_args.args[0], x[y != 0])
        np.testing.assert_array_equal(ridge.call_args.args[1], y[y != 0])
        np.testing.assert_allclose(model.conditional.mean, x[y != 0].mean(axis=0))
        future = rng.normal(size=(200, 3))
        pred, p, mu = model.predict(future)
        self.assertEqual(len(pred), 200)
        np.testing.assert_array_equal(pred, p * mu)
        self.assertTrue(np.isfinite(pred).all())

    def test_training_only_scaling_and_invalid_inputs(self):
        x = np.arange(40.0)[:, None]
        y = np.tile([0, 1], 20)
        m = e.fit_probability(x, y)
        before = m.mean.copy()
        m.predict(np.array([[1e9], [-1e9]]))
        np.testing.assert_array_equal(before, m.mean)
        np.testing.assert_allclose(m.mean, [19.5])
        for bad in (np.full(40, 2), np.full(40, np.nan)):
            with self.assertRaises(ValueError):
                e.fit_probability(x, bad)
        with patch.dict(e.CONFIG, logistic_iterations=0):
            with self.assertRaisesRegex(ValueError, "convergence"):
                e.fit_probability(x, np.r_[np.zeros(20), np.ones(20)])


class ActivityTests(unittest.TestCase):
    def test_strict_receipt_boundary_and_left_open_window(self):
        start = 100 * r.SECOND
        hist = np.zeros(65, dtype=np.int64)
        ts = np.array(
            [
                start - 1,
                start,
                start + 1,
                start + 30 * r.SECOND,
                start + 30 * r.SECOND + 1,
            ]
        )
        e.add_receipts(hist, ts, start)
        count, a = e.activity_from_histogram(hist)
        self.assertEqual(count[0], 1)  # the +1us event is not yet available
        self.assertEqual(count[1], 2)
        self.assertEqual(count[30], 2)  # excludes the event exactly t-30s
        self.assertEqual(count[31], 2)
        np.testing.assert_allclose(a, np.log1p(count / 30))
        later = hist.copy()
        e.add_receipts(later, [start + 50 * r.SECOND + 1], start)
        np.testing.assert_array_equal(
            e.activity_from_histogram(later)[0][:51], count[:51]
        )

    def test_repeat_older_and_cross_file_dedup(self):
        ts = np.arange(6) * r.SECOND
        kept, last = e.forward_quote_times(ts, [10, 10, 9, 11, 15, 14])
        np.testing.assert_array_equal(kept, ts[[0, 3, 4]])
        self.assertEqual(last, 15)
        kept, last = e.forward_quote_times([6 * r.SECOND, 7 * r.SECOND], [15, 16], last)
        np.testing.assert_array_equal(kept, [7 * r.SECOND])
        self.assertEqual(last, 16)

    def test_training_only_activity_transform_and_equivalent_spot_block(self):
        training = np.linspace(0, 2, 100)
        a = e.fit_activity(training)
        np.testing.assert_allclose(
            a.state_cutpoints, np.quantile(training, [1 / 3, 2 / 3])
        )
        np.testing.assert_array_equal(a.states(a.state_cutpoints), [0, 1])
        before = e.serialise(a)
        a.transform(np.array([-1e8, 1e8]))
        self.assertEqual(e.serialise(a), before)
        x = np.arange(24.0).reshape(3, 8)
        z = a.transform(np.array([0.0, 1.0, 2.0]))
        spot = e.activity_matrix(x[:, :6], z)
        perp = e.activity_matrix(x, z, True)
        np.testing.assert_array_equal(spot[:, -3:], perp[:, [8, 9, 10]])
        np.testing.assert_array_equal(perp[:, -2:], x[:, 6:8] * z[:, None])

    def test_file_guard_prevents_boundary_decode(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "mixed.parquet"
            pq.write_table(pa.table(dict(ts_local=[1, 2, 3], update_id=[1, 2, 3])), p)
            with patch.object(
                pq.ParquetFile, "read", side_effect=AssertionError("must not decode")
            ) as read:
                with self.assertRaises(PermissionError):
                    q.guarded_read(p, 3, columns=["ts_local", "update_id"])
                read.assert_not_called()


class DiagnosticTests(unittest.TestCase):
    def test_weighted_metrics_and_calibration_with_counts(self):
        y = np.array([1.0, 0.0, 0.0])
        p = np.array([0.0, 1.0, 1.0])
        w = np.array([0.5, 0.25, 0.25])
        m = e.weighted_metrics(y, p, w)
        self.assertEqual(m["n"], 3)
        self.assertAlmostEqual(m["rmse_bp"], 1)
        self.assertAlmostEqual(m["r2_zero"], -1)
        self.assertEqual(m["directional"]["0.5"]["n"], 1)
        self.assertEqual(m["directional"]["0.5"]["accuracy"], 0)
        c = e.component_metrics(
            y, [0.8, 0.2, 0.2], [1.0, 100.0, 100.0], [0.5, 0.5, 0.5], w
        )
        self.assertAlmostEqual(c["probability"]["brier"], 0.04)
        self.assertEqual(c["conditional"]["rmse_bp"], 0)
        self.assertEqual(sum(x["n"] for x in c["calibration"]), 3)
        empty = e.component_metrics(
            np.zeros(3), [0.0, 0.1, 1.0], [0.0, 1.0, 2.0], [0.5, 0.5, 0.5]
        )
        self.assertIsNone(empty["conditional"])
        self.assertTrue(np.isfinite(empty["probability"]["log_loss"]))

    def test_equal_period_weights_do_not_equal_row_weights(self):
        rows = pa.table(dict(ts_local=np.arange(6) * r.SECOND, fold=[1, 2, 2, 3, 3, 3]))
        _, _, w = next(g for g in e.groups(rows) if g[0] == "equal_period")
        w = w / w.sum()
        for f in (1, 2, 3):
            self.assertAlmostEqual(w[rows["fold"].to_numpy() == f].sum(), 1 / 3)


class ChronologyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        root = Path(cls.temp.name) / "invented"
        cls.plan = make_example(root, seconds=900)
        cls.table = r.DevelopmentCapture(root, cls.plan).build()
        _, cls.refs = r.walk_forward(cls.table, cls.plan)
        cls.activity = np.log1p((np.arange(len(cls.table)) % 73) / 30)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def evaluate(self, table=None, refs=None):
        with redirect_stdout(io.StringIO()):
            return e.evaluate(
                self.table if table is None else table,
                self.plan,
                self.activity,
                self.refs if refs is None else refs,
            )

    def test_four_models_common_cohorts_components_and_purge(self):
        pred, fits = self.evaluate()
        self.assertEqual(len(fits), 24)
        summary = e.summarise(pred, fits)
        self.assertEqual(len(summary["contrasts"]), 12)
        for row in fits:
            self.assertLess(row["train_label_end_max_us"], row["validation_start_us"])
        data = pred.to_pydict()
        for h in (5, 30):
            cohorts = []
            for name in e.REFERENCES + e.NEW_MODELS:
                mask = (np.array(data["horizon_s"]) == h) & (
                    np.array(data["model"]) == name
                )
                cohorts.append(np.array(data["ts_local"])[mask])
                if name.startswith("M_"):
                    np.testing.assert_array_equal(
                        np.array(data["prediction_bp"])[mask],
                        np.array(data["p_move"])[mask]
                        * np.array(data["conditional_bp"])[mask],
                    )
            for other in cohorts[1:]:
                np.testing.assert_array_equal(other, cohorts[0])
        self.assertLess(
            pred["ts_local"].to_numpy().max() + 30 * r.SECOND,
            self.plan.development_end_us,
        )

    def test_validation_targets_cannot_change_first_fold_models_or_activity_state(self):
        original, _ = self.evaluate()
        table = self.table
        refs = self.refs
        begin = self.plan.start_us + 360 * r.SECOND
        end = self.plan.start_us + 480 * r.SECOND
        ts = table["ts_local"].to_numpy()
        mask = (ts >= begin) & (ts < end)
        for h in (5, 30):
            y = table[f"y_{h}s"].to_numpy().copy()
            y[mask] += 0.1
            table = table.set_column(
                table.schema.get_field_index(f"y_{h}s"), f"y_{h}s", pa.array(y)
            )
        y = refs["actual_bp"].to_numpy().copy()
        t = refs["ts_local"].to_numpy()
        y[(t >= begin) & (t < end)] += 0.1
        refs = refs.set_column(
            refs.schema.get_field_index("actual_bp"), "actual_bp", pa.array(y)
        )
        changed, _ = self.evaluate(table, refs)
        select = original["fold"].to_numpy() == 1
        for n in ("prediction_bp", "p_move", "conditional_bp", "activity_state"):
            np.testing.assert_equal(
                original[n].to_numpy()[select], changed[n].to_numpy()[select]
            )

    def test_changed_cohort_and_reference_labels_refused(self):
        with self.assertRaisesRegex(ValueError, "complete regular"):
            self.evaluate(self.table.slice(1))
        refs = self.refs.set_column(
            self.refs.schema.get_field_index("actual_bp"),
            "actual_bp",
            pa.array(self.refs["actual_bp"].to_numpy() + 1),
        )
        with self.assertRaisesRegex(ValueError, "Reference forecasts"):
            self.evaluate(refs=refs)

    def test_all_zero_targets_do_not_produce_nan_adoption_scores(self):
        pred, fits = self.evaluate()
        for n in ("actual_bp", "prediction_bp", "conditional_bp"):
            pred = pred.set_column(
                pred.schema.get_field_index(n), n, pa.array(np.zeros(len(pred)))
            )
        result = e.summarise(pred, fits)
        self.assertEqual(result["recommendation"], "retain_existing")
        self.assertTrue(
            all(x["rmse_reduction_percent"] is None for x in result["contrasts"])
        )
        json.dumps(e.serialise(result), allow_nan=False)


if __name__ == "__main__":
    unittest.main()
