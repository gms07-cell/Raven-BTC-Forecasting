"""Synthetic-only tests: boundaries, gaps, saved Parquet and out-of-sample scoring."""
from dataclasses import replace
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import collector as c
import research as r
from research_example import make_example


def quote(ts, price=100.0, **kwargs):
    return dict(ts_local=ts, bid_px=price-0.01, ask_px=price+0.01,
                bid_qty=1.0, ask_qty=1.0, quote_status="normal", id_status="forward", **kwargs)


def trade(ts, ident, qty=1.0, sell=False, **kwargs):
    return dict(ts_local=ts, trade_id=str(ident), qty=qty, is_buyer_maker=sell, **kwargs)


class Timing(unittest.TestCase):
    def test_quote_uses_receive_time_and_never_next_quote(self):
        rows = [quote(10*r.SECOND, ts_exchange=1), quote(10*r.SECOND+1, 200, ts_exchange=1)]
        grid = np.array([9, 10, 11, 13]) * r.SECOND
        result = r.quote_grid(rows, grid)
        self.assertTrue(np.isnan(result[0]).all())
        self.assertAlmostEqual(result[1, 0], 99.99)
        self.assertAlmostEqual(result[2, 0], 199.99)
        self.assertTrue(np.isnan(result[3]).all())

    def test_invalid_quote_does_not_resurrect_old_good_quote(self):
        rows = [quote(0), quote(r.SECOND), quote(2*r.SECOND)]
        rows[1]["quote_status"] = "crossed"
        result = r.quote_grid(rows, np.arange(3)*r.SECOND)
        self.assertTrue(np.isnan(result[1]).all())
        self.assertTrue(np.isfinite(result[2]).all())

    def test_ambiguous_quote_ties_and_old_updates_invalidate_state(self):
        rows = [quote(0), quote(0, 102), quote(r.SECOND, 200)]
        rows[-1]["id_status"] = "older"
        self.assertTrue(np.isnan(r.quote_grid(rows, np.array([0, r.SECOND]))).all())
        self.assertTrue(np.isnan(r.quote_grid([quote(0), rows[-1]], np.array([r.SECOND]))).all())

    def test_repeat_quote_refreshes_age_and_conflicting_trade_fails(self):
        repeated = quote(4*r.SECOND)
        repeated["id_status"] = "repeat"
        self.assertTrue(np.isfinite(r.quote_grid([quote(0), repeated], np.array([4*r.SECOND]))).all())
        with self.assertRaisesRegex(ValueError, "conflicting"):
            r.trade_flow([trade(0, 1), trade(r.SECOND, 1, 999)], np.array([r.SECOND]), 5)

    def test_window_edges_side_volume_deduplication_and_block_trades(self):
        rows = [trade(0, 1, 99), trade(r.SECOND, 2, 3), trade(2*r.SECOND, 3, 1, True),
                trade(3*r.SECOND, 3, 1, True), trade(4*r.SECOND, 4, 999, is_block_trade=True),
                trade(5*r.SECOND+1, 5, 100)]
        # At t=5s, (0,5] includes unique buy=3/sell=1. Future message excluded.
        flow = r.trade_flow(rows, np.array([5*r.SECOND]), 5)
        self.assertAlmostEqual(flow[0], 0.5)

    def test_empty_flow_is_zero_and_delay_moves_availability_forward(self):
        grid = np.array([r.SECOND, 2*r.SECOND, 3*r.SECOND])
        np.testing.assert_equal(r.trade_flow([], grid, 5), [0, 0, 0])
        np.testing.assert_equal(r.trade_flow([trade(r.SECOND, 1)], grid, 5, 2), [0, 0, 1])
        with self.assertRaises(ValueError):
            r.trade_flow([], grid, 5, -1)

    def test_gaps_cover_silence_before_failure_detection(self):
        feed = c.BYBIT_FEEDS[1]
        events = [dict(feed=feed.name, event="first_valid", first_local=r.SECOND, connection_id=1),
                  dict(feed=feed.name, event="retry", ts_local=10*r.SECOND, last_valid_local=4*r.SECOND, connection_id=1),
                  dict(feed=feed.name, event="first_valid", first_local=12*r.SECOND, connection_id=2)]
        good = r.connection_quality(events, np.arange(15)*r.SECOND, [feed])
        np.testing.assert_equal(np.flatnonzero(good), [1, 2, 3, 13, 14])

    def test_subsecond_disconnect_cannot_disappear_between_grid_points(self):
        feed = c.BYBIT_FEEDS[1]
        events = [dict(feed=feed.name, event="first_valid", first_local=0, connection_id=1),
                  dict(feed=feed.name, event="retry", ts_local=1_200_000, last_valid_local=1_100_000, connection_id=1),
                  dict(feed=feed.name, event="first_valid", first_local=1_300_000, connection_id=2)]
        np.testing.assert_equal(r.connection_quality(events, np.arange(4)*r.SECOND, [feed]), [True, True, False, True])

    def test_interior_gap_invalidates_trailing_window(self):
        good = np.ones(20, dtype=bool)
        good[7] = False
        valid = r.trailing_all(good, 5)
        self.assertFalse(valid[12])
        self.assertTrue(valid[13])


class Models(unittest.TestCase):
    def test_training_scaler_cannot_see_validation_values(self):
        x = np.column_stack([np.arange(50), np.ones(50)])
        model = r.fit_ridge(x, np.arange(50)*2.0)
        np.testing.assert_allclose(model.mean, [24.5, 1])
        before = model.mean.copy()
        self.assertTrue(np.isfinite(model.predict(np.array([[1e9, 1]]))).all())
        np.testing.assert_equal(model.mean, before)
        self.assertAlmostEqual(model.coefficients[1], 0)

    def test_ridge_solves_documented_objective(self):
        x = np.arange(20, dtype=float).reshape(-1, 1)
        y = 3*x[:, 0]+2
        fitted = r.fit_ridge(x, y, strength=0.1)
        z = (x[:, 0]-x.mean())/x.std()
        expected = np.mean(z*(y-y.mean())) / (np.mean(z*z)+0.1)
        self.assertAlmostEqual(fitted.coefficients[0], expected)

    def test_metrics_use_zero_benchmark_and_strict_direction_threshold(self):
        result = r.metrics(np.array([1.0, 2.0]), np.zeros(2))
        self.assertEqual(result["r2_zero"], 0)
        self.assertIsNone(result["pearson_ic"])
        self.assertEqual(result["directional"]["1.0"], {"n": 1, "accuracy": 0.0})
        self.assertIsNone(result["directional"]["2.0"]["accuracy"])
        self.assertIsNone(r.metrics(np.zeros(2), np.zeros(2))["r2_zero"])
        self.assertLess(r.metrics(np.array([1., 2.]), np.array([-1., -2.]))["r2_zero"], 0)

    def test_nonfinite_and_empty_inputs_fail_clearly(self):
        for x, y in [(np.array([[np.nan], [1]]), np.ones(2)), (np.ones((0, 1)), np.zeros(0))]:
            with self.assertRaises(ValueError):
                r.fit_ridge(x, y)
        with self.assertRaises(ValueError):
            r.metrics(np.array([np.nan]), np.array([0.]))


class SavedPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name) / "fixture"
        cls.plan = make_example(cls.root, seconds=600)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def capture(self):
        return r.DevelopmentCapture(self.root, self.plan)

    def test_saved_schema_feed_identity_and_holdout_exclusion(self):
        capture = self.capture()
        streams = capture.streams(self.plan.start_us, self.plan.development_end_us)
        self.assertEqual(set(streams), {f.name for f in c.BYBIT_FEEDS})
        self.assertTrue(all(len(rows) == 480 for rows in streams.values()))
        self.assertTrue(all(row["ts_local"] < self.plan.development_end_us for rows in streams.values() for row in rows))
        for path in self.root.rglob("*.parquet"):
            self.assertEqual(pq.ParquetFile(path).metadata.num_rows, 601)

    def test_chunked_grid_matches_single_chunk_and_targets_are_exact(self):
        whole = self.capture().build()
        chunked = self.capture().build(chunk_seconds=90)
        for name in whole.column_names:
            np.testing.assert_allclose(whole[name].to_numpy(), chunked[name].to_numpy(), equal_nan=True, err_msg=name)
        mid = whole["spot_mid"].to_numpy()
        y = whole["y_5s"].to_numpy()
        self.assertAlmostEqual(y[40], 10000*np.log(mid[45]/mid[40]))
        self.assertTrue(np.isnan(whole["y_30s"].to_numpy()[-30:]).all())

    def test_changing_future_prices_does_not_change_earlier_features(self):
        cap = self.capture()
        streams = cap.streams(self.plan.start_us, self.plan.development_end_us)
        first = r.build_grid(streams, self.plan.start_us, self.plan.development_end_us)
        cutoff = self.plan.start_us + 100*r.SECOND
        for rows in streams.values():
            for row in rows:
                if row["ts_local"] > cutoff and row["stream"] == "bookTicker":
                    row["bid_px"] *= 3
                    row["ask_px"] *= 3
        second = r.build_grid(streams, self.plan.start_us, self.plan.development_end_us)
        for feature in set().union(*r.MODELS.values()):
            np.testing.assert_allclose(first[feature].to_numpy()[:101], second[feature].to_numpy()[:101], equal_nan=True)

    def test_future_gap_invalidates_label_without_changing_past_features(self):
        cap = self.capture()
        streams = cap.streams(self.plan.start_us, self.plan.development_end_us)
        quality = np.ones(480, dtype=bool)
        quality[105] = False
        table = r.build_grid(streams, self.plan.start_us, self.plan.development_end_us, quality)
        self.assertTrue(table["feature_valid"][100].as_py())
        self.assertTrue(np.isnan(table["y_30s"][100].as_py()))

    def test_walk_forward_purge_same_cohort_and_fixture_label(self):
        report, predictions = r.walk_forward(self.capture().build(), self.plan)
        self.assertIn("SYNTHETIC", report["data_kind"])
        self.assertEqual(len(report["folds"]), 30)
        for item in report["folds"]:
            self.assertLess(item["train_label_end_max_us"], item["validation_start_us"])
        for fold in (1, 2, 3):
            sizes = {x["metrics"]["n"] for x in report["folds"] if x["fold"] == fold}
            self.assertEqual(len(sizes), 1)
        self.assertLess(max(predictions["ts_local"].to_pylist())+30*r.SECOND, self.plan.development_end_us)
        json.dumps(report, allow_nan=False)

    def test_fail_on_holdout_grid_or_wrong_identity(self):
        table = self.capture().build()
        shifted = table.set_column(0, "ts_local", pa.array(table["ts_local"].to_numpy()+500*r.SECOND))
        with self.assertRaises(ValueError):
            r.walk_forward(shifted, self.plan)
        streams = self.capture().streams(self.plan.start_us, self.plan.development_end_us)
        streams[c.BYBIT_FEEDS[0].name][0]["symbol"] = "ETHUSDT"
        with self.assertRaisesRegex(ValueError, "identity"):
            r.build_grid(streams, self.plan.start_us, self.plan.development_end_us)

    def test_unfinished_window_refused_and_outputs_not_overwritten(self):
        with self.assertRaisesRegex(ValueError, "not yet fully persisted"):
            r.DevelopmentCapture(self.root, replace(self.plan, end_us=self.plan.end_us+1000*r.SECOND))
        output = Path(self.temp.name) / "results"
        report = r.run_development(self.root, self.plan, output)
        self.assertGreater(report["eligible_rows"], 0)
        self.assertTrue(pq.ParquetFile(output / "development_predictions.parquet").metadata.num_rows > 0)
        with self.assertRaises(FileExistsError):
            r.run_development(self.root, self.plan, output)

    def test_plan_validation(self):
        for args in [("../oops", 0, 600*r.SECOND, True), ("x", 1, 601*r.SECOND, True),
                     ("x", 0, 600*r.SECOND, False)]:
            with self.assertRaises(ValueError):
                r.Plan(*args)
        with self.assertRaises(ValueError):
            r.parse_time("2026-12-01T00:00:00")

    def test_missing_trade_file_fails_instead_of_becoming_zero_pressure(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "copy"
            shutil.copytree(self.root, root)
            next((root / "raw" / "bybit_linear" / "BTCUSDT" / "trade").rglob("*.parquet")).unlink()
            with self.assertRaisesRegex(ValueError, "row count mismatch"):
                r.DevelopmentCapture(root, self.plan)

    def test_clock_backsteps_or_rejected_frames_require_review(self):
        for field in ("local_clock_backsteps", "rejected"):
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp) / "copy"
                shutil.copytree(self.root, root)
                path = root / "runs" / self.plan.run_id / "health.json"
                health = json.loads(path.read_text())
                health["streams"][c.BYBIT_FEEDS[0].name][field] = 1
                path.write_text(json.dumps(health))
                with self.assertRaisesRegex(ValueError, "quality review"):
                    r.DevelopmentCapture(root, self.plan)

    def test_holdout_price_changes_cannot_affect_development(self):
        expected = self.capture().build()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "copy"
            shutil.copytree(self.root, root)
            for path in (root / "raw").rglob("*.parquet"):
                part = pq.ParquetFile(path)
                rows = part.read().to_pylist()
                for row in rows:
                    if row["ts_local"] >= self.plan.development_end_us and row["stream"] == "bookTicker":
                        row["bid_px"], row["ask_px"] = float('nan'), float('nan')
                pq.write_table(pa.Table.from_pylist(rows, schema=part.schema_arrow), path)
            actual = r.DevelopmentCapture(root, self.plan).build()
            for name in actual.column_names:
                np.testing.assert_allclose(actual[name].to_numpy(), expected[name].to_numpy(), equal_nan=True)

    def test_late_duplicate_is_deduplicated_across_chunks(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "copy"
            shutil.copytree(self.root, root)
            path = next((root / "raw" / "bybit_linear" / "BTCUSDT" / "trade").rglob("*.parquet"))
            part = pq.ParquetFile(path)
            rows = part.read().to_pylist()
            # Replay an old ID more than a lookback window into another chunk.
            duplicate = dict(rows[10], ts_local=rows[220]["ts_local"])
            rows.append(duplicate)
            pq.write_table(pa.Table.from_pylist(rows, schema=part.schema_arrow), path)
            hp = root / "runs" / self.plan.run_id / "health.json"
            health = json.loads(hp.read_text())
            health["streams"][c.BYBIT_FEEDS[3].name]["written"] += 1
            hp.write_text(json.dumps(health))
            whole = r.DevelopmentCapture(root, self.plan).build()
            chunked = r.DevelopmentCapture(root, self.plan).build(chunk_seconds=90)
            for name in whole.column_names:
                np.testing.assert_allclose(whole[name].to_numpy(), chunked[name].to_numpy(), equal_nan=True)


if __name__ == "__main__":
    unittest.main()
