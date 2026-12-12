"""Synthetic D022 checks: fitted transformations, delayed information and claims."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import extension_research as r


def raw(n=300):
    t = np.arange(n, dtype=float)
    return dict(
        depth=1 + t / 100,
        spot_return=np.column_stack([t, -t]),
        perp_return=np.column_stack([t * 2, t * 3]),
        spread=np.ones(n),
        queue=np.zeros(n),
        premium=t / 10,
        spot_flow=np.column_stack([np.sin(t), np.cos(t)]),
        spot_total=np.column_stack([t + 1, t + 10]),
        spot_signed=np.column_stack([t / 10, -t / 10]),
        perp_flow=np.column_stack([np.cos(t), np.sin(t)]),
        perp_total=np.column_stack([t + 2, t + 20]),
        perp_signed=np.column_stack([t / 5, -t / 5]),
    )


def day(n=4000):
    a = np.tile([50000.0, 50000.01, 1.0, 1.0], (n, 1))
    data = dict(
        grid=1640995200000000 + np.arange(n) * 1_000_000,
        binance=a.copy(),
        bybit=a.copy(),
    )
    for venue in ("binance", "bybit"):
        data[f"{venue}_flow"] = np.zeros((n, 2))
        data[f"{venue}_total"] = np.ones((n, 2))
        data[f"{venue}_signed"] = np.zeros((n, 2))
        data[f"{venue}_trade_valid"] = np.ones((n, 2), bool)
    return data


class CausalFeatures(unittest.TestCase):
    def test_nested_comparators_change_only_registered_columns(self):
        raw_ = raw()
        expected = dict(S=11, A=13, F=17, L=19, B=20, C=22)
        previous = None
        for name in ("S", "A", "F", "L", "B", "C"):
            matrix, names = r.feature_matrix(raw_, 0.01, name)
            self.assertEqual(matrix.shape[1], expected[name])
            self.assertEqual(len(names), expected[name])
            if previous is not None:
                np.testing.assert_equal(matrix[:, : previous.shape[1]], previous)
            previous = matrix

    def test_delay_preserves_current_spot_and_uses_only_old_perp(self):
        x = raw()
        now, names = r.feature_matrix(x, 0.01, "C")
        delayed, _ = r.feature_matrix(x, 0.01, "C2")
        np.testing.assert_equal(delayed[:, :11], now[:, :11])
        np.testing.assert_equal(delayed[2:, 11:17], now[:-2, 11:17])
        np.testing.assert_equal(
            delayed[2:, 17:19], x["perp_signed"][:-2] / x["depth"][2:, None]
        )
        np.testing.assert_equal(delayed[2:, 19:], now[:-2, 19:])
        before = delayed[100].copy()
        for name in (
            "perp_return",
            "perp_flow",
            "perp_signed",
            "perp_total",
            "premium",
        ):
            x[name][100] = 999999.0
        after, _ = r.feature_matrix(x, 0.01, "C2")
        np.testing.assert_equal(before, after[100])

    def test_training_depth_clip_scale_cannot_see_validation(self):
        x = raw()
        mask = np.arange(300) < 200
        y = np.arange(300, dtype=float)
        fit = r.fit_model("C", [x], [mask], [y])
        floor, lower, upper = fit.depth_floor, fit.lower.copy(), fit.upper.copy()
        x["depth"][200:] = 1e-100
        x["perp_return"][200:] = 1e100
        fitted_again = r.fit_model("C", [x], [mask], [y])
        self.assertEqual(floor, fitted_again.depth_floor)
        np.testing.assert_equal(lower, fitted_again.lower)
        np.testing.assert_equal(upper, fitted_again.upper)
        np.testing.assert_equal(
            fit.estimator.coefficients, fitted_again.estimator.coefficients
        )
        self.assertTrue(np.isfinite(fit.predict(x, ~mask)).all())

    def test_future_gap_changes_labels_not_signal_eligibility(self):
        d = day()
        before = r.raw_features(d)
        d["bybit"][2005] = np.nan
        after = r.raw_features(d)
        self.assertTrue(before[2][2000])
        self.assertTrue(after[2][2000])
        self.assertFalse(after[3][2000])
        np.testing.assert_equal(
            before[0]["perp_return"][:2005], after[0]["perp_return"][:2005]
        )
        self.assertFalse(after[2][2006])

    def test_premium_is_past_only_and_trade_invalidity_not_zero_flow(self):
        d = day()
        before = r.raw_features(d)
        d["bybit"][2000, :2] *= 1.001
        after = r.raw_features(d)
        self.assertAlmostEqual(
            after[0]["premium"][2000] - before[0]["premium"][2000], 1e4 * np.log(1.001)
        )
        d["bybit_trade_valid"][2010, 0] = False
        self.assertFalse(r.raw_features(d)[2][2010])

    def test_day_boundaries_never_get_wrapped_labels(self):
        _, targets, causal, scoreable = r.raw_features(day())
        self.assertFalse(causal[:1802].any())
        self.assertFalse(scoreable[-30:].any())
        self.assertTrue(np.isnan(targets["spot", 30][-30:]).all())


class ChronologyAndInference(unittest.TestCase):
    def test_expanding_refits_and_reserved_replication(self):
        for phase, counts in [
            ("development", [12, 18, 24, 30]),
            ("replication", [36, 42]),
        ]:
            folds = r.phase_folds(phase)
            self.assertEqual([len(t) for t, v in folds], counts)
            for train, validation in folds:
                self.assertLess(max(train), min(validation))
                self.assertEqual(len(validation), 6)
                self.assertTrue(all(d < "2026-01-01" for d in train + validation))
        with self.assertRaises(ValueError):
            r.phase_folds("holdout")

    def test_exact_signflip_resolution_and_no_trade_or_unknown(self):
        result = r.day_inference([1.0] * 12, exact=True)
        self.assertEqual(result["p"], 1 / 4096)
        self.assertEqual(r.day_inference([0.0] * 12, exact=True)["p"], 1.0)
        self.assertEqual(r.day_inference([None] + [0.0] * 11, exact=True)["p"], 1.0)
        self.assertTrue(r.day_inference([None])["incomplete"])
        with self.assertRaises(ValueError):
            r.day_inference([float("nan")])

    def test_replication_failure_precedes_every_market_value_load(self):
        with tempfile.TemporaryDirectory() as folder:
            release = Path(folder) / "missing-release.json"
            with (
                patch.object(r.ed, "RELEASE", release),
                patch.object(r.hd, "verify_plan"),
                patch.object(r.ed, "load_day") as load,
            ):
                with self.assertRaises(PermissionError):
                    r.run_stage("replication", Path(folder) / "fake-report.json")
                load.assert_not_called()

    def test_cumulative_ledger_keeps_reserved_replication_and_prior_claims(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "prior.json"
            p.write_text(
                json.dumps(
                    {
                        "cross_version_claims": {
                            str(i): {"raw_p": 1.0} for i in range(68)
                        }
                    }
                )
            )
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            claims = {k: {"p": 1.0} for k in r.claim_names()}
            with patch.object(r, "PRIOR", p), patch.object(r, "PRIOR_SHA", digest):
                result = r.cumulative_claims(claims, "development")
            self.assertEqual(len(result), 108)
            self.assertEqual(
                sum(v["status"] == "reserved_not_run" for v in result.values()), 20
            )
            self.assertTrue(all(v["holm_p_108"] == 1.0 for v in result.values()))

    def test_exactly_registered_twenty_claims(self):
        names = r.claim_names()
        self.assertEqual(len(names), 20)
        self.assertEqual(len(set(names)), 20)
        self.assertEqual(sum(n.startswith("predict_") for n in names), 14)


if __name__ == "__main__":
    unittest.main()
