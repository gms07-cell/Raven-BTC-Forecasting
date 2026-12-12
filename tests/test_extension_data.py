"""Synthetic-only tests for D022 archive isolation and causal BTC trade inputs."""

import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
from pyarrow import csv

import extension_data as d


def trades(rows, venue="binance"):
    out = {key: [] for key in d.TRADE_COLUMNS}
    for i, row in enumerate(rows):
        fields = dict(
            exchange=venue,
            symbol="BTCUSDT",
            timestamp=row.get("exchange", row["t"]),
            local_timestamp=row["t"],
            id=str(row.get("id", i + 1)),
            side=row.get("side", "buy"),
            price=row.get("price", 100.0),
            amount=row.get("qty", 1.0),
        )
        for key, value in fields.items():
            out[key].append(value)
    return pa.table(out)


def windows(rows, venue="binance", n=100):
    return d.trade_windows(
        trades(rows, venue), np.arange(n) * 1_000_000, np.ones(n, bool), venue
    )


@contextmanager
def frozen_release():
    """Only synthetic code/report fixtures; never opens replication archives."""
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        for name in d.REQUIRED_RELEASE_CODE:
            (root / name).write_text(f"synthetic frozen source: {name}")
        report_path = root / "development.json"
        report_path.write_text(
            json.dumps(
                dict(
                    protocol="D022",
                    phase="development",
                    selection=dict(stage_claims=20),
                    holdout_value_reads=0,
                )
            )
        )
        release = dict(
            protocol="D022",
            released=True,
            dates=list(d.REPLICATION_DATES),
            code_sha256={
                name: d.hd.digest(root / name) for name in d.REQUIRED_RELEASE_CODE
            },
            development_report="development.json",
            development_report_sha256=d.hd.digest(report_path),
        )
        with (
            patch.object(d, "ROOT", root),
            patch.object(d, "__file__", str(root / "extension_data.py")),
            patch.object(d, "RELEASE", root / "release.json"),
            patch.object(d.hd, "verify_plan"),
        ):
            d.RELEASE.write_text(json.dumps(release))
            yield root, release


class ExtensionIsolation(unittest.TestCase):
    def test_explicit_dates_never_allow_live_or_adjacent_day(self):
        self.assertEqual(len(d.DEV_DATES), 36)
        self.assertEqual(len(d.REPLICATION_DATES), 12)
        for day in ("2026-12-03", "2026-12-01", "2025-01-02", "2021-12-01"):
            with self.assertRaises(ValueError):
                d.date_bounds(day)
        self.assertEqual(
            d.date_bounds("2025-12-01")[1] - d.date_bounds("2025-12-01")[0], d.hd.DAY
        )
        with self.assertRaises(ValueError):
            d.raw_path("2024-01-01", "binance-futures", "trades")

    def test_replication_cannot_be_opened_without_valid_frozen_release(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(d, "RELEASE", Path(folder) / "release.json"),
        ):
            with self.assertRaises(PermissionError):
                d.authorize_day("2025-01-01")
            d.RELEASE.write_text(
                json.dumps(
                    dict(
                        protocol="D022",
                        released=True,
                        dates=list(d.REPLICATION_DATES),
                        code_sha256={},
                    )
                )
            )
            with self.assertRaisesRegex(PermissionError, "required code hashes"):
                d.authorize_day("2025-01-01")
            d.authorize_day("2024-01-01")

    def test_all_six_code_hashes_are_required_and_verified(self):
        self.assertEqual(len(d.REQUIRED_RELEASE_CODE), 6)
        with frozen_release() as (root, release):
            self.assertEqual(d.authorize_day("2025-01-01"), d.date_bounds("2025-01-01"))
            for name in sorted(d.REQUIRED_RELEASE_CODE):
                with self.subTest(name=name):
                    expected = release["code_sha256"].pop(name)
                    d.RELEASE.write_text(json.dumps(release))
                    with self.assertRaisesRegex(
                        PermissionError, "required code hashes"
                    ):
                        d.authorize_day("2025-01-01")
                    # The frozen research report is never required for older development dates.
                    d.authorize_day("2024-01-01")
                    release["code_sha256"][name] = expected
                    d.RELEASE.write_text(json.dumps(release))
                    path = root / name
                    original = path.read_text()
                    path.write_text(original + " changed")
                    with self.assertRaises(PermissionError):
                        d.authorize_day("2025-01-01")
                    path.write_text(original)

    def test_development_report_is_bound_by_path_hash_and_stage(self):
        with frozen_release() as (root, release):
            for name in (
                None,
                "",
                "/tmp/report.json",
                "../report.json",
                "missing.json",
            ):
                with self.subTest(path=name):
                    release["development_report"] = name
                    d.RELEASE.write_text(json.dumps(release))
                    with self.assertRaises(PermissionError):
                        d.authorize_day("2025-01-01")
            release["development_report"] = "development.json"
            report_path = root / "development.json"
            report = json.loads(report_path.read_text())
            for change in (
                dict(phase="replication"),
                dict(protocol="D021"),
                dict(selection=dict(stage_claims=19)),
                dict(holdout_value_reads=1),
            ):
                with self.subTest(change=change):
                    report_path.write_text(json.dumps({**report, **change}))
                    release["development_report_sha256"] = d.hd.digest(report_path)
                    d.RELEASE.write_text(json.dumps(release))
                    with self.assertRaisesRegex(
                        PermissionError, "Invalid frozen development"
                    ):
                        d.authorize_day("2025-01-01")
            report_path.write_text(json.dumps(report))
            release["development_report_sha256"] = "0" * 64
            d.RELEASE.write_text(json.dumps(release))
            with self.assertRaisesRegex(PermissionError, "report missing or changed"):
                d.authorize_day("2025-01-01")
            release["development_report_sha256"] = d.hd.digest(report_path)
            d.RELEASE.write_text(json.dumps(release))
            d.authorize_day("2025-01-01")

    def test_csv_identity_day_range_and_receipt_order(self):
        lo, _ = d.date_bounds("2024-01-01")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.csv"
            csv.write_csv(trades([{"t": lo}, {"t": lo + 1}]), path)
            self.assertEqual(d.checked_csv(path, "2024-01-01", "binance").num_rows, 2)
            csv.write_csv(trades([{"t": lo - 1}]), path)
            with self.assertRaisesRegex(ValueError, "out-of-day"):
                d.checked_csv(path, "2024-01-01", "binance")
            csv.write_csv(trades([{"t": lo + 1}, {"t": lo}]), path)
            with self.assertRaisesRegex(ValueError, "unordered"):
                d.checked_csv(path, "2024-01-01", "binance")
            csv.write_csv(trades([{"t": lo}], "bybit"), path)
            with self.assertRaisesRegex(ValueError, "instrument"):
                d.checked_csv(path, "2024-01-01", "binance")


class ExtensionTradeWindows(unittest.TestCase):
    def test_strict_lower_and_inclusive_upper_edges_aggressor_sign_and_units(self):
        out, audit = windows(
            [
                {"t": 0, "qty": 99},
                {"t": 1_000_000, "qty": 3},
                {"t": 2_000_000, "qty": 1, "side": "sell"},
                {"t": 5_000_000, "qty": 2},
                {"t": 5_000_001, "qty": 100},
            ]
        )
        self.assertEqual(out["total"][5, 0], 6.0)
        self.assertEqual(out["signed"][5, 0], 4.0)
        self.assertAlmostEqual(out["flow"][5, 0], 2 / 3)
        self.assertEqual(audit["unit"], "BTC")
        self.assertEqual(audit["unique_rows"], 5)

    def test_exact_duplicate_keeps_first_receive_and_conflict_fails(self):
        rows = [
            {"t": 0, "id": "1"},
            {"t": 1_000_000, "exchange": 0, "id": "1"},
            {"t": 2_000_000, "id": "2"},
        ]
        out, audit = windows(rows)
        self.assertEqual(audit["duplicate_rows"], 1)
        self.assertEqual(out["total"][5, 0], 1.0)
        rows[1]["qty"] = 2.0
        with self.assertRaisesRegex(ValueError, "Conflicting duplicate"):
            windows(rows)

    def test_a_future_received_gap_does_not_invalidate_earlier_history(self):
        before, _ = windows([{"t": i * 1_000_000, "id": i + 1} for i in range(15)])
        after, audit = windows(
            [{"t": i * 1_000_000, "id": i + 1} for i in range(15)]
            + [{"t": 15_000_000, "id": 30}]
        )
        np.testing.assert_equal(before["flow"][:15], after["flow"][:15])
        self.assertFalse(after["trade_valid"][15, 0])
        self.assertEqual(audit["numeric_id_gap_events"], 1)
        self.assertEqual(audit["missing_numeric_ids"], 14)

    def test_old_unseen_id_is_a_received_anomaly_not_reset_high_watermark(self):
        rows = [{"t": i * 1_000_000, "id": i + 10} for i in range(10)]
        rows += [{"t": 10_000_000, "id": 5}, {"t": 11_000_000, "id": 20}]
        out, audit = windows(rows)
        self.assertEqual(audit["older_unseen_ids"], 1)
        self.assertEqual(audit["numeric_id_gap_events"], 0)
        self.assertFalse(out["trade_valid"][11, 0])

    def test_silence_is_causal_conservative_and_invalid_rows_not_zero_filled(self):
        rows = [{"t": 0}, {"t": 10_000_000}, {"t": 60_000_000}]
        out, audit = windows(rows)
        self.assertTrue(out["trade_valid"][40, 0])
        self.assertEqual(out["total"][40, 0], 0.0)
        self.assertFalse(out["trade_valid"][41, 0])
        self.assertTrue(np.isnan(out["flow"][41]).all())
        self.assertFalse(out["trade_valid"][60, 0])
        self.assertTrue(out["trade_valid"][65, 0])
        self.assertEqual(audit["receipt_gaps_over_30s"], 1)

    def test_unknown_side_and_stale_or_future_exchange_timestamp_invalidate_at_receipt(
        self,
    ):
        rows = [{"t": i * 1_000_000} for i in range(35)]
        rows[10]["side"] = "unknown"
        rows[20]["exchange"] = 17_000_000
        rows[30]["exchange"] = 31_000_000
        out, audit = windows(rows)
        self.assertTrue(out["trade_valid"][9, 0])
        self.assertFalse(out["trade_valid"][10, 0])
        self.assertFalse(out["trade_valid"][20, 0])
        self.assertFalse(out["trade_valid"][30, 0])
        self.assertEqual(audit["unknown_side_rows"], 1)
        self.assertEqual(audit["late_or_future_exchange_rows"], 2)
        with self.assertRaisesRegex(ValueError, "encoding"):
            windows([{"t": 0, "side": "maker"}])

    def test_bad_quote_history_invalidates_flow_without_inventing_trade_gap(self):
        rows = [{"t": i * 1_000_000} for i in range(40)]
        q = np.ones(100, bool)
        q[10] = False
        out, _ = d.trade_windows(trades(rows), np.arange(100) * 1_000_000, q, "binance")
        self.assertFalse(out["trade_valid"][15, 0])
        self.assertTrue(out["trade_valid"][16, 0])

    def test_opaque_bybit_ids_are_not_claimed_contiguous_or_block_filtered(self):
        out, audit = windows(
            [{"t": i * 1_000_000, "id": f"uuid-{i * 10}"} for i in range(40)], "bybit"
        )
        self.assertEqual(audit["numeric_id_gap_events"], 0)
        self.assertFalse(audit["block_trade_flag_available"])
        self.assertTrue(out["trade_valid"][35].all())

    def test_invalid_prices_amounts_empty_ids_and_wrong_symbols_fail(self):
        for mutation in ({"price": 0.0}, {"qty": np.nan}, {"id": ""}):
            with self.assertRaises(ValueError):
                windows([{"t": 0, **mutation}])
        table = trades([{"t": 0}]).set_column(1, "symbol", pa.array(["BTCUSD"]))
        with self.assertRaisesRegex(ValueError, "identity"):
            d.trade_windows(
                table, np.arange(100) * 1_000_000, np.ones(100, bool), "binance"
            )

    def test_quote_age_is_derived_from_received_quote_not_future_quote(self):
        t = pa.table(
            {
                "local_timestamp": [10_000_000, 12_000_000],
                "timestamp": [9_900_000, 11_900_000],
            }
        )
        q = np.ones((3, 4))
        q[0] = np.nan
        ages = d.quote_ages(t, np.array([9, 11, 12]) * 1_000_000, q)
        self.assertTrue(np.isnan(ages[0]).all())
        np.testing.assert_allclose(ages[1], [1.0, 1.1])
        np.testing.assert_allclose(ages[2], [0.0, 0.1])


if __name__ == "__main__":
    unittest.main()
