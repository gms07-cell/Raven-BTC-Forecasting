"""Synthetic fixtures only: strict holdout decoding guard and clock review."""

from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import collector as c
import live_quality as q
import research as r
from research_example import make_example


class StrictBoundary(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "part.parquet"

    def tearDown(self):
        self.temp.cleanup()

    def test_safe_file_reads_actual_parquet(self):
        pq.write_table(pa.table(dict(ts_local=[1, 2], price=[100.0, 101.0])), self.path)
        self.assertEqual(
            q.guarded_read(self.path, 3)["price"].to_pylist(), [100.0, 101.0]
        )

    def test_exact_boundary_and_mixed_groups_refused_before_read(self):
        pq.write_table(
            pa.table(dict(ts_local=[1, 2, 3, 4], price=[100.0, 101.0, 999.0, 999.0])),
            self.path,
            row_group_size=2,
        )
        with patch.object(
            pq.ParquetFile, "read", side_effect=AssertionError("must not decode")
        ) as read:
            with self.assertRaises(PermissionError):
                q.guarded_read(self.path, 3)
            read.assert_not_called()

    def test_missing_time_statistics_refused(self):
        pq.write_table(
            pa.table(dict(ts_local=[1, 2])), self.path, write_statistics=False
        )
        with self.assertRaises(ValueError):
            q.guarded_read(self.path, 3)

    def test_changed_file_refused(self):
        pq.write_table(pa.table(dict(ts_local=[1, 2])), self.path)
        with self.assertRaises(ValueError):
            q.guarded_read(self.path, 3, expected=dict(bytes=0, mtime_ns=0))


class ClockPolicy(unittest.TestCase):
    def test_recovery_quarantine_and_no_timestamp_rewrite(self):
        ts = np.array([100_940_000, 100_919_000, 100_930_000, 100_950_000])
        before = ts.copy()
        event = q.clock_events(ts)[0]
        np.testing.assert_equal(ts, before)
        self.assertEqual(event["reversal_us"], 21000)
        self.assertEqual(event["recovery_us"], 100_950_000)
        self.assertEqual(
            (event["exclude_start_us"], event["exclude_end_us"]),
            (100_000_000, 103_000_000),
        )

    def test_unrecovered_clock_not_approved(self):
        event = q.clock_events([100, 99, 98])[0]
        self.assertFalse(event["recovered"])
        self.assertNotIn("exclude_end_us", event)

    def test_clock_mask_propagates_to_history_and_future_labels(self):
        grid = np.arange(200) * r.SECOND
        good = q.interval_mask(grid, [(100 * r.SECOND, 103 * r.SECOND)])
        history = r.trailing_all(good, 32)
        future = np.zeros(200, dtype=bool)
        future[:-30] = r.trailing_all(good, 30)[30:]
        base = np.arange(32, 170)
        removed = base[~(history & future)[base]]
        np.testing.assert_equal(removed, np.arange(70, 135))

    def test_overlapping_intervals_and_stretch_denominator(self):
        grid = np.arange(8) * r.SECOND
        mask = q.interval_mask(
            grid, [(2 * r.SECOND, 4 * r.SECOND), (3 * r.SECOND, 5 * r.SECOND)]
        )
        self.assertEqual([x["seconds"] for x in q.spans(grid, mask)], [2, 3])
        self.assertEqual(int((~mask).sum()), 3)


class EndToEnd(unittest.TestCase):
    def test_no_fit_chunk_consistency_and_holdout_file_exclusion(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "data"
            plan = make_example(data, seconds=600)
            (root / ".runtime").mkdir()
            shutil.copy2(
                data / "example_plan.json", root / ".runtime/research-plan.json"
            )
            for name in ("collector.py", "research.py", "live_quality.py"):
                shutil.copy2(Path(q.__file__).parent / name, root / name)
            # Reserialize the SYNTHETIC capture into 60-second files.
            for feed in c.BYBIT_FEEDS:
                folder = data / "raw" / feed.venue / c.SYMBOL / feed.stream
                files = list(folder.rglob("*.parquet"))
                rows = pa.concat_tables(
                    [pq.ParquetFile(p).read() for p in files]
                ).to_pylist()
                for p in files:
                    p.unlink()
                for offset in range(0, len(rows), 60):
                    c.save_group(
                        data, [(row, None) for row in rows[offset : offset + 60]]
                    )
            with (
                patch.object(
                    q, "PLAN_SHA", q.digest(root / ".runtime/research-plan.json")
                ),
                patch.object(
                    r, "fit_ridge", side_effect=AssertionError("audit must not fit")
                ),
            ):
                a = q.audit(root, root / "a", chunk_seconds=60)
                b = q.audit(root, root / "b", chunk_seconds=120)
            self.assertEqual(a["readiness"], b["readiness"])
            self.assertEqual(a["readiness"]["reviewed_eligible_seconds"], 418)
            self.assertEqual(a["holdout_market_value_files_read"], 0)
            for name in a["market_value_files_read"]:
                self.assertLess(
                    q.file_bounds(pq.ParquetFile(root / name))[1],
                    plan.development_end_us,
                )


if __name__ == "__main__":
    unittest.main()
