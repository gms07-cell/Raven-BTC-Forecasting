"""Synthetic checks only: historical boundaries, causality, cash and failures."""

import unittest
from dataclasses import replace

import numpy as np
import pyarrow as pa

import historical_data as d
import historical_research as h


def fixture(n=4000):
    grid = 1640995200000000 + np.arange(n) * d.SECOND
    spot = np.tile([100.0, 100.02, 1.0, 1.0], (n, 1))
    perp = np.tile([101.0, 101.02, 1.0, 1.0], (n, 1))
    return dict(
        grid=grid,
        binance=spot,
        bybit=perp,
        ticker=np.tile([grid[0] + 2000 * d.SECOND, 0.001, 101.0], (n, 1)),
        funding=np.array([[grid[0] + 2000 * d.SECOND, 0.002]]),
    )


class HistoricalBoundaries(unittest.TestCase):
    def test_only_preregistered_dates_and_linear_instrument(self):
        for day in ("2026-12-03", "2024-01-02", "2021-12-01"):
            with self.assertRaises(ValueError):
                d.bounds(day)
        with self.assertRaises(ValueError):
            d.archive_path("2024-01-01", "binance-futures", "quotes")
        self.assertEqual(len(d.DATES), 36)
        self.assertEqual(d.bounds("2024-12-01")[1] - d.bounds("2024-12-01")[0], d.DAY)

    def test_chronological_folds_and_missing_date_refusal(self):
        folds = list(h.folds(d.DATES))
        self.assertEqual([len(t) for t, v in folds], [12, 18, 24, 30])
        for train, val in folds:
            self.assertLess(max(train), min(val))
            self.assertEqual(len(val), 6)
        with self.assertRaises(ValueError):
            list(h.folds(d.DATES[:-1]))

    def test_asof_not_future_stale_invalid_and_ambiguous(self):
        ts = np.array([10, 20, 30, 30, 40])
        values = np.array(
            [[1.0, 2.0], [np.nan, np.nan], [3.0, 4.0], [8.0, 9.0], [5.0, 6.0]]
        )
        actual = d.asof(ts, values, np.array([9, 10, 19, 20, 30, 40, 51]), 10)
        self.assertTrue(np.isnan(actual[[0, 3, 4, 6]]).all())
        np.testing.assert_equal(actual[[1, 2, 5]], [[1, 2], [1, 2], [5, 6]])

    def test_quotes_reject_crosses_empty_sizes_and_nan(self):
        rows = dict(
            local_timestamp=[0, 1, 2, 3],
            timestamp=[0, 1, 2, 3],
            bid_price=[100.0, 102.0, 100.0, 100.0],
            ask_price=[101.0, 101.0, 101.0, 101.0],
            bid_amount=[1.0, 1.0, 0.0, 1.0],
            ask_amount=[1.0, 1.0, 1.0, None],
        )
        values, audit = d.quote_array(pa.table(rows), np.arange(4))
        self.assertTrue(np.isnan(values[1:]).all())
        self.assertEqual(audit["invalid_quote_rows"], 3)

    def test_fresh_receipt_does_not_refresh_old_exchange_quote(self):
        table = pa.table(
            dict(
                local_timestamp=[3_000_000, 4_000_000],
                timestamp=[0, 3_900_000],
                bid_price=[100.0, 100.0],
                ask_price=[101.0, 101.0],
                bid_amount=[1.0, 1.0],
                ask_amount=[1.0, 1.0],
            )
        )
        values, audit = d.quote_array(
            table, np.array([3_000_000, 4_000_000, 6_000_000])
        )
        self.assertTrue(np.isnan(values[[0, 2]]).all())
        self.assertTrue(np.isfinite(values[1]).all())
        self.assertEqual(audit["source_age_additional_grid_exclusions"], 2)
        with self.assertRaises(ValueError):
            d.asof(np.array([np.nan]), np.array([[1.0]]), np.array([1]), 2)

    def test_causal_history_and_targets_are_separate(self):
        data = fixture()
        before = h.features(data)
        data["binance"][100] = np.nan
        after = h.features(data)
        self.assertTrue(
            after[4][90]
        )  # A missing future quote cannot suppress a live signal.
        self.assertFalse(after[2][90])  # Its 30s research label is not scoreable.
        self.assertFalse(after[4][101])
        np.testing.assert_equal(before[0]["perp"][:100], after[0]["perp"][:100])
        self.assertTrue(np.isnan(after[1][30][-30:]).all())

    def test_past_mean_excludes_current_and_gaps(self):
        x = np.array([1.0, 2.0, 3.0, 100.0, np.nan, 6.0, 7.0, 8.0])
        result = h.past_mean(x, 3)
        self.assertEqual(result[3], 2.0)
        self.assertTrue(np.isnan(result[5:8]).all())


class HistoricalExecution(unittest.TestCase):
    def test_spread_fees_slippage_and_short_funding_sign(self):
        costs = h.Costs(slippage_bp=0.0)
        q = np.array([99.0, 101.0, 1.0, 1.0])
        result = h.trade_cash(q, q, q, q, costs, funding=0.001)
        self.assertAlmostEqual(result["gross"], -0.004)
        self.assertAlmostEqual(result["fees"], 0.00031)
        self.assertAlmostEqual(result["net"], -0.00331)
        worse = h.trade_cash(q, q, q, q, replace(costs, slippage_bp=2.0), funding=0.001)
        self.assertLess(worse["net"], result["net"])

    def test_actual_funding_not_forecast_and_mark_required(self):
        data = fixture()
        self.assertAlmostEqual(h.funding_cash(data, 1900, 2100), 0.001 * 101.0 * 0.002)
        self.assertEqual(h.funding_cash(data, 2000, 2100), 0.0)
        data["ticker"][2000, 2] = np.nan
        self.assertIsNone(h.funding_cash(data, 1900, 2100))

    def test_arrival_latency_and_nonoverlap(self):
        data = fixture(200)
        spec = dict(family="lead", model="spot", horizon=5, threshold=0)
        pred = {("spot", 5): np.ones(200)}
        _, trades = h.simulate(data, spec, pred, np.zeros(200), h.Costs())
        self.assertEqual(trades[0]["spot_entry"], 1)
        self.assertEqual(trades[0]["spot_exit"], 6)
        self.assertGreater(trades[1]["decision"], trades[0]["spot_exit"])
        self.assertTrue(all(t["net"] < 0 for t in trades))

    def test_failed_second_leg_is_costed_unwind(self):
        data = fixture(300)
        deviation = np.full(300, np.nan)
        deviation[10] = 11.0
        data["bybit"][12, 2] = 0.0001
        stats, trades = h.simulate(
            data, dict(family="basis", threshold=5, hold=60), {}, deviation, h.Costs()
        )
        self.assertEqual(stats["failed_hedges"], 1)
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0]["perp_entry"], -1)
        self.assertLess(trades[0]["net"], 0)

    def test_missing_exit_waits_not_dropped_and_unresolved_flagged(self):
        data = fixture(200)
        pred = {("spot", 5): np.full(200, np.nan)}
        pred["spot", 5][10] = 1
        spec = dict(family="lead", model="spot", horizon=5, threshold=0)
        data["binance"][16:20] = np.nan
        stats, trades = h.simulate(data, spec, pred, np.zeros(200), h.Costs())
        self.assertEqual(trades[0]["spot_exit"], 20)
        self.assertEqual(stats["delayed_exits"], 1)
        data["binance"][16:] = np.nan
        stats, _ = h.simulate(data, spec, pred, np.zeros(200), h.Costs())
        self.assertEqual(stats["unresolved"], 1)

    def test_funding_entry_uses_announced_rate_and_actual_cash(self):
        data = fixture()
        spec = dict(family="funding", before=300, threshold=5)
        stats, trades = h.simulate(data, spec, {}, np.zeros(4000), h.Costs())
        self.assertEqual(trades[0]["decision"], 1700)
        self.assertAlmostEqual(stats["funding"], 0.001 * 101.0 * 0.002)
        data["ticker"][:, 1] = 0.0
        stats, _ = h.simulate(data, spec, {}, np.zeros(4000), h.Costs())
        self.assertEqual(stats["trades"], 0)

    def test_variant_ledger_and_multiplicity(self):
        self.assertEqual(len(h.variants()), 30)
        self.assertEqual(len({v["id"] for v in h.variants()}), 30)
        adjusted = h.holm(dict(a=0.001, b=0.03, c=0.4))
        self.assertAlmostEqual(adjusted["a"], 0.003)
        self.assertAlmostEqual(adjusted["b"], 0.06)
        self.assertEqual(h.uncertainty(np.zeros(24))["p"], 1.0)
        self.assertGreater(h.uncertainty(-np.ones(24))["p"], 0.9)


if __name__ == "__main__":
    unittest.main()
