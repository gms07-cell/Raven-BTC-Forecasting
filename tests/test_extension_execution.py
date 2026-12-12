"""Synthetic-only checks of D022 labels, submitted orders, cash and failures."""

import unittest
from dataclasses import replace

import numpy as np

import extension_execution as e


def fixture(n=500):
    return dict(
        grid=1640995200000000 + np.arange(n) * e.SECOND,
        binance=np.tile([50000.0, 50001.0, 1.0, 1.0], (n, 1)),
    )


def predictions(n, at=0, net=3.0, mid=20.0):
    pn = np.full(n, np.nan)
    pn[at] = net
    pm = np.full(n, mid)
    return pn, pm


class Labels(unittest.TestCase):
    def test_label_prices_latency_fees_and_last_boundary(self):
        data = fixture(100)
        y, valid = e.executable_labels(data, 5)
        buy, sell = 50001 * 1.00005, 50000 * 0.99995
        expected = 1e4 * (sell - buy - 0.001 * (sell + buy)) / 50001
        self.assertAlmostEqual(y[0], expected)
        self.assertEqual(np.flatnonzero(valid)[-1], 93)
        self.assertTrue(np.isnan(y[94:]).all())
        data["binance"][6, 0] -= 10
        changed, _ = e.executable_labels(data, 5)
        self.assertLess(changed[0], y[0])

    def test_future_support_mask_cannot_prevent_causal_entry(self):
        data = fixture()
        data["binance"][4:] = np.nan
        _, good = e.executable_labels(data, 5)
        self.assertFalse(good[0])
        pn, pm = predictions(500)
        result, ledger = e.simulate(data, pn, pm, 5)
        self.assertEqual(result["entry_fills"], 1)
        self.assertEqual(ledger["orders"][0]["decision"], 0)
        self.assertIsNone(result["net"])
        self.assertLess(result["cash_change_confirmed"], -50)
        self.assertEqual(result["open_quantity"], 0.001)

    def test_bad_clock_horizon_and_arrays_fail(self):
        data = fixture()
        with self.assertRaises(ValueError):
            e.executable_labels(data, 60)
        data["grid"][5] += 1
        with self.assertRaises(ValueError):
            e.executable_labels(data, 5)
        pn, pm = predictions(500)
        with self.assertRaises(ValueError):
            e.simulate(fixture(), pn[:-1], pm, 5)
        pn[0] = np.inf
        with self.assertRaises(ValueError):
            e.simulate(fixture(), pn, pm, 5)


class Orders(unittest.TestCase):
    def test_fixed_order_times_costs_and_nonoverlap(self):
        data = fixture(200)
        pn, pm = np.full(200, 3.0), np.full(200, 20.0)
        summary, ledger = e.simulate(data, pn, pm, 5)
        first = ledger["trades"][0]
        self.assertEqual((first["decision"], first["entry"], first["exit"]), (0, 1, 6))
        self.assertGreater(first["fees"], 0)
        self.assertGreater(first["slippage"], 0)
        self.assertLess(first["net"], 0)
        self.assertAlmostEqual(summary["net"], sum(t["net"] for t in ledger["trades"]))
        self.assertAlmostEqual(summary["final_cash"], 200 + summary["net"])
        for a, b in zip(ledger["trades"], ledger["trades"][1:]):
            self.assertGreaterEqual(b["decision"], a["exit"] + 1)
        self.assertGreater(summary["max_drawdown_usdt"], 0)

    def test_submitted_limit_uses_decision_not_future_quote(self):
        data = fixture()
        data["binance"][1, :2] += 20
        pn, pm = predictions(500)
        summary, ledger = e.simulate(data, pn, pm, 5)
        order = ledger["orders"][0]
        self.assertAlmostEqual(order["limit_price"], 50006.0)
        self.assertEqual(order["status"], "cancelled_price_limit")
        self.assertEqual(summary["trades"], 0)
        self.assertEqual(summary["net"], 0)
        self.assertEqual(summary["confirmed_cash"], 200)

    def test_slipped_buy_fill_is_bounded_by_sent_limit(self):
        data = fixture()
        data["binance"][1, :2] = [50004.0, 50005.0]
        pn, pm = predictions(500)
        summary, ledger = e.simulate(data, pn, pm, 5)
        order = ledger["orders"][0]
        self.assertLess(data["binance"][1, 1], order["limit_price"])
        self.assertEqual(order["status"], "filled")
        self.assertAlmostEqual(order["fill_price"], order["limit_price"])
        self.assertTrue(order["slippage_capped"])
        self.assertEqual(summary["entry_fills"], 1)
        self.assertEqual(summary["capped_slippage_fills"], 1)

    def test_arrival_capacity_failure_is_unknown_not_cancelled(self):
        data = fixture()
        data["binance"][1, 3] = 0.001
        pn, pm = predictions(500)
        summary, ledger = e.simulate(data, pn, pm, 5)
        self.assertEqual(ledger["orders"][0]["status"], "unknown_capacity_support")
        self.assertIsNone(summary["net"])
        self.assertEqual(summary["unknown_capacity_support"], 1)
        self.assertGreater(summary["cash_reserved"], 50)
        data["binance"][0, 3] = 0.001
        summary, ledger = e.simulate(data, pn, pm, 5)
        self.assertEqual(summary["rejected_decision_capacity"], 1)
        self.assertEqual(ledger["orders"], [])

    def test_slipped_sell_fill_is_bounded_by_sent_limit(self):
        data = fixture()
        data["binance"][6, :2] = [49996.0, 49997.0]
        pn, pm = predictions(500)
        summary, ledger = e.simulate(data, pn, pm, 5)
        sell = ledger["orders"][1]
        self.assertEqual(sell["status"], "filled")
        self.assertAlmostEqual(sell["fill_price"], sell["limit_price"])
        self.assertTrue(sell["slippage_capped"])
        self.assertEqual(summary["capped_slippage_fills"], 1)

    def test_raw_price_rejection_precedes_unsupported_capacity(self):
        data = fixture()
        data["binance"][1, :2] += 20
        data["binance"][1, 3] = 0.001
        pn, pm = predictions(500)
        summary, ledger = e.simulate(data, pn, pm, 5)
        self.assertEqual(ledger["orders"][0]["status"], "cancelled_price_limit")
        self.assertEqual(summary["unresolved"], 0)
        self.assertEqual(summary["net"], 0)

    def test_unsupported_exit_capacity_does_not_issue_duplicate_sell(self):
        data = fixture()
        data["binance"][6, 2] = 0.001
        pn, pm = predictions(500)
        summary, ledger = e.simulate(data, pn, pm, 5)
        self.assertEqual(len(ledger["orders"]), 2)
        self.assertEqual(ledger["orders"][-1]["status"], "unknown_capacity_support")
        self.assertIsNone(summary["net"])
        self.assertLess(summary["confirmed_cash"], 150)

    def test_missing_arrival_is_unknown_not_free_cancel(self):
        data = fixture()
        data["binance"][1] = np.nan
        pn, pm = predictions(500)
        summary, ledger = e.simulate(data, pn, pm, 5)
        self.assertEqual(summary["unresolved"], 1)
        self.assertEqual(summary["unknown_order_outcome"], 1)
        self.assertIsNone(summary["net"])
        self.assertIsNone(summary["final_cash"])
        self.assertGreater(summary["cash_reserved"], 50)
        self.assertLess(summary["worst_case_cash"], 150)
        self.assertEqual(summary["possible_quantity_range"], [0.0, 0.001])
        self.assertEqual(ledger["orders"][0]["status"], "unknown_arrival_quote")

    def test_rejected_exit_retries_only_after_acknowledgement(self):
        data = fixture()
        data["binance"][6:, :2] -= 20
        pn, pm = predictions(500)
        summary, ledger = e.simulate(data, pn, pm, 5)
        sells = [o for o in ledger["orders"] if o["side"] == "sell"]
        self.assertEqual(sells[0]["decision"], 5)
        self.assertEqual(sells[0]["status"], "cancelled_price_limit")
        self.assertEqual(sells[1]["decision"], 7)
        self.assertEqual(sells[1]["status"], "filled")
        self.assertEqual(ledger["trades"][0]["exit_delay_seconds"], 2)
        self.assertLess(summary["net"], 0)

    def test_unknown_exit_cannot_cause_duplicate_sell(self):
        data = fixture()
        data["binance"][6] = np.nan
        pn, pm = predictions(500)
        summary, ledger = e.simulate(data, pn, pm, 5)
        self.assertEqual(len(ledger["orders"]), 2)
        self.assertEqual(ledger["orders"][-1]["status"], "unknown_arrival_quote")
        self.assertEqual(summary["unknown_order_outcome"], 1)
        self.assertIsNone(summary["net"])
        self.assertLess(summary["confirmed_cash"], 150)
        self.assertEqual(summary["possible_quantity_range"], [0.0, 0.001])
        self.assertEqual(summary["trades"], 0)
        self.assertAlmostEqual(summary["fees"], ledger["orders"][0]["fees"])
        self.assertGreater(summary["slippage"], 0)
        self.assertGreater(summary["unresolved_open_seconds"], 0)

    def test_cash_has_no_intraday_replenishment(self):
        data = fixture()
        pn, pm = np.full(500, 3.0), np.full(500, 20.0)
        summary, ledger = e.simulate(data, pn, pm, 5, initial_cash=50.06)
        self.assertEqual(summary["entry_fills"], 1)
        self.assertEqual(len(ledger["trades"]), 1)
        self.assertGreater(summary["rejected_cash"], 0)
        self.assertLess(summary["final_cash"], 50.06)
        self.assertGreater(summary["final_cash"], 0)
        self.assertFalse(summary["initial_cash_replenished_intraday"])

    def test_minimum_notional_and_no_trade_buffer(self):
        data = fixture()
        pn, pm = predictions(500, net=2.0)
        summary, _ = e.simulate(data, pn, pm, 5)
        self.assertEqual(summary["orders_sent"], 0)
        pn[0] = 3.0
        data["binance"][:, :2] /= 10
        summary, _ = e.simulate(data, pn, pm, 5)
        self.assertEqual(summary["rejected_minimum_notional"], 1)
        self.assertEqual(summary["net"], 0)

    def test_hysteresis_holds_then_exits_on_received_forecast(self):
        data = fixture()
        pn, pm = predictions(500, mid=20.0)
        pm[20:] = 0.0
        summary, ledger = e.simulate(data, pn, pm, 5, policy="hysteresis")
        trade = ledger["trades"][0]
        self.assertEqual(trade["first_exit_decision"], 20)
        self.assertEqual(trade["exit"], 21)
        self.assertEqual(trade["exit_reason"], "forecast_below_exit_cost")
        self.assertEqual(summary["maximum_hold_seconds"], 20)

    def test_hysteresis_cap_and_missing_prediction(self):
        data = fixture()
        pn, pm = predictions(500, mid=20.0)
        _, ledger = e.simulate(data, pn, pm, 30, policy="hysteresis")
        self.assertEqual(ledger["trades"][0]["first_exit_decision"], 300)
        self.assertEqual(ledger["trades"][0]["exit_reason"], "maximum_hold")
        pm[10] = np.nan
        _, ledger = e.simulate(data, pn, pm, 30, policy="hysteresis")
        self.assertEqual(ledger["trades"][0]["first_exit_decision"], 10)
        self.assertEqual(ledger["trades"][0]["exit_reason"], "missing_prediction")

    def test_no_day_edge_entry_or_bad_cost_definition(self):
        data = fixture(100)
        pn, pm = predictions(100, at=99)
        summary, _ = e.simulate(data, pn, pm, 5)
        self.assertEqual(summary["orders_sent"], 0)
        with self.assertRaises(ValueError):
            e.simulate(data, pn, pm, 5, costs=replace(e.BASE, latency_seconds=0))
        with self.assertRaises(ValueError):
            e.simulate(data, pn, pm, 5, policy="unknown")


if __name__ == "__main__":
    unittest.main()
