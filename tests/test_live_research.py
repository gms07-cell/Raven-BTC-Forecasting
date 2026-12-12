"""Invented saved fixtures only; never read the real capture or holdout."""

from contextlib import ExitStack
from dataclasses import asdict
import io
from contextlib import redirect_stdout
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import collector as c
import live_quality as q
import live_research as live
import research as r
from research_example import make_example


class ReviewedPreparation(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)
        data = self.root / "data"
        self.plan = make_example(data, seconds=600)
        (self.root / ".runtime").mkdir()
        shutil.copy2(
            data / "example_plan.json", self.root / ".runtime/research-plan.json"
        )
        for name in live.SOURCES:
            shutil.copy2(Path(live.__file__).parent / name, self.root / name)
        # Uneven validation coverage, explicit reconnect evidence, no interpolation.
        events_path = data / "runs" / self.plan.run_id / "events.jsonl"
        events = [json.loads(x) for x in events_path.read_text().splitlines()]
        events += [
            dict(
                feed=c.BYBIT_FEEDS[1].name,
                event="retry",
                connection_id=1,
                ts_local=self.plan.start_us + 273 * r.SECOND,
                last_valid_local=self.plan.start_us + 270 * r.SECOND,
            ),
            dict(
                feed=c.BYBIT_FEEDS[1].name,
                event="first_valid",
                connection_id=2,
                ts_local=self.plan.start_us + 274 * r.SECOND,
                first_local=self.plan.start_us + 274 * r.SECOND,
            ),
        ]
        events_path.write_text("".join(json.dumps(e) + "\n" for e in events))
        for feed in c.BYBIT_FEEDS:
            folder = data / "raw" / feed.venue / c.SYMBOL / feed.stream
            files = list(folder.rglob("*.parquet"))
            rows = pa.concat_tables(
                [pq.ParquetFile(p).read() for p in files]
            ).to_pylist()
            for p in files:
                p.unlink()
            # 45-second files deliberately straddle the 480s synthetic holdout.
            for offset in range(0, len(rows), 45):
                c.save_group(data, [(row, None) for row in rows[offset : offset + 45]])
        self.audit = self.root / "audit"
        self.plan_sha = q.digest(self.root / ".runtime/research-plan.json")
        with patch.object(q, "PLAN_SHA", self.plan_sha), redirect_stdout(io.StringIO()):
            self.report = q.audit(self.root, self.audit, chunk_seconds=60)
        self.audit_sha = q.digest(self.audit / "report.json")

    def fixture_contract(self):
        """Test-only substitution for frozen real dates; no production bypass flag."""
        stack = ExitStack()
        plan = SimpleNamespace(
            **{**asdict(self.plan), "synthetic": False},
            development_end_us=self.plan.development_end_us,
        )
        stack.enter_context(patch.object(q, "PLAN_SHA", self.plan_sha))
        stack.enter_context(patch.object(r, "read_plan", return_value=plan))
        stack.enter_context(patch.object(live, "REVIEWED_CLOCKS", {}))
        stack.enter_context(patch.object(live, "REVIEWED_INTERVALS", []))
        return stack

    def test_production_refuses_synthetic_plan(self):
        with patch.object(q, "PLAN_SHA", self.plan_sha):
            with self.assertRaisesRegex(ValueError, "synthetic"):
                live.validate_audit(self.root, self.audit, self.audit_sha)

    def test_incomplete_audit_refused_before_any_market_decode(self):
        self.report["development_complete"] = False
        q.save(self.audit / "report.json", self.report)
        with self.fixture_contract(), patch.object(q, "guarded_read") as read:
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                live.prepare(
                    self.root,
                    self.audit,
                    q.digest(self.audit / "report.json"),
                    self.root / "prepared",
                )
            read.assert_not_called()

    def test_new_clock_issue_and_extreme_exposure_refused(self):
        for key in ("clock", "extreme"):
            report = json.loads(json.dumps(self.report))
            if key == "clock":
                report["clock_intervals"] = [[1, 2]]
            else:
                report["readiness"]["eligible_extreme_source_clock_exposure"] = 1
            q.save(self.audit / "report.json", report)
            with self.fixture_contract(), patch.object(q, "guarded_read") as read:
                with self.assertRaises(ValueError):
                    live.validate_audit(
                        self.root, self.audit, q.digest(self.audit / "report.json")
                    )
                read.assert_not_called()

    def test_changed_report_mask_and_raw_values_fail_closed(self):
        with self.fixture_contract():
            with self.assertRaisesRegex(ValueError, "Changed artifact"):
                live.validate_audit(self.root, self.audit, "0" * 64)
            mask = self.audit / "eligibility_only.parquet"
            original = mask.read_bytes()
            mask.write_bytes(original + b"changed")
            with self.assertRaisesRegex(ValueError, "Changed artifact"):
                live.validate_audit(self.root, self.audit, self.audit_sha)
            mask.write_bytes(original)
            item = next(iter(live.load(self.audit / "input_manifest.json").values()))[0]
            path = self.root / item["path"]
            table = pq.ParquetFile(path).read()
            idx = table.schema.get_field_index("bid_px")
            table = table.set_column(
                idx, "bid_px", pa.array(table["bid_px"].to_numpy() + 0.00001)
            )
            pq.write_table(table, path)
            with self.assertRaisesRegex(ValueError, "Changed artifact"):
                live.validate_audit(self.root, self.audit, self.audit_sha)

    def test_prepare_does_not_fit_and_matches_audit_with_straddlers_skipped(self):
        out = self.root / "prepared"
        reads = []
        guard = q.guarded_read

        def record(path, *args, **kwargs):
            self.assertLess(
                q.file_bounds(pq.ParquetFile(path))[1], self.plan.development_end_us
            )
            reads.append(str(path))
            return guard(path, *args, **kwargs)

        with (
            self.fixture_contract(),
            patch.object(q, "guarded_read", side_effect=record),
            patch.object(
                r, "fit_ridge", side_effect=AssertionError("prepare must not fit")
            ),
        ):
            result = live.prepare(self.root, self.audit, self.audit_sha, out)
        self.assertFalse(result["real_models_fitted"])
        self.assertTrue(reads)
        self.assertEqual(len(self.report["skipped_boundary_files"]), 4)
        skipped = {
            str(self.root / x["path"]) for x in self.report["skipped_boundary_files"]
        }
        self.assertFalse(skipped.intersection(reads))
        self.assertNotEqual(
            result["coverage"][0]["clean_seconds"],
            result["coverage"][1]["clean_seconds"],
        )
        self.assertAlmostEqual(sum(x["pooled_weight"] for x in result["coverage"]), 1)
        table = pq.ParquetFile(out / "development_grid.parquet").read()
        # Real fitting here is forbidden; this is an explicitly SYNTHETIC test.
        report, predictions = r.walk_forward(table, self.plan)
        self.assertIn("SYNTHETIC", report["data_kind"])
        for f in (1, 2, 3):
            records = [x for x in report["folds"] if x["fold"] == f]
            self.assertEqual(len({x["metrics"]["n"] for x in records}), 1)
            for row in records:
                self.assertLess(
                    row["train_label_end_max_us"], row["validation_start_us"]
                )
            cohorts = []
            for h in r.HORIZONS:
                for model in r.MODELS:
                    cohorts.append(
                        [
                            x["ts_local"]
                            for x in predictions.to_pylist()
                            if x["fold"] == f
                            and x["horizon_s"] == h
                            and x["model"] == model
                        ]
                    )
            self.assertTrue(all(x == cohorts[0] for x in cohorts))
        self.assertEqual(len(live.comparison_summary(report)), 10)
        # A changed prepared grid is refused before any fit.
        path = out / "development_grid.parquet"
        path.write_bytes(path.read_bytes() + b"changed")
        with self.fixture_contract(), patch.object(r, "fit_ridge") as fit:
            with self.assertRaisesRegex(ValueError, "Changed artifact"):
                live.fit_prepared(
                    self.root,
                    out,
                    q.digest(out / "prepared.json"),
                    self.root / "result",
                )
            fit.assert_not_called()

    def test_clock_buffers_and_chunk_boundaries_match_whole_grid(self):
        parts = live.load(self.audit / "input_manifest.json")
        events = live.load(self.audit / "events_snapshot.json")
        report = dict(self.report)
        report["clock_intervals"] = [
            [self.plan.start_us + 100 * r.SECOND, self.plan.start_us + 103 * r.SECOND]
        ]
        a = live.rebuild(self.root, self.plan, report, parts, events, chunk_seconds=60)
        b = live.rebuild(self.root, self.plan, report, parts, events, chunk_seconds=480)
        for name in a.column_names:
            np.testing.assert_equal(a[name].to_numpy(), b[name].to_numpy())
        base = pq.ParquetFile(self.audit / "eligibility_only.parquet").read()
        dropped = base["reviewed_eligible"].to_numpy() & ~a["eligible"].to_numpy()
        np.testing.assert_equal(np.flatnonzero(dropped), np.arange(70, 135))
        with self.assertRaisesRegex(ValueError, "disagree"):
            live.match_flags(a, base, self.plan)
        # The same interval can be selected by a distinct reviewed source-delay
        # finding. Its adjusted flags must exactly match rebuilt histories/labels.
        exposure = base["extreme_source_clock_exposure"].to_numpy().copy()
        exposure[70:135] = True
        flags = base.set_column(
            base.schema.get_field_index("extreme_source_clock_exposure"),
            "extreme_source_clock_exposure",
            pa.array(exposure),
        )
        with patch.object(live, "REVIEWED_SOURCE_INTERVALS", report["clock_intervals"]):
            adjusted = live.source_review_flags(flags)
        live.match_flags(a, adjusted, self.plan)
        exposure[200] = True
        flags = flags.set_column(
            flags.schema.get_field_index("extreme_source_clock_exposure"),
            "extreme_source_clock_exposure",
            pa.array(exposure),
        )
        with patch.object(live, "REVIEWED_SOURCE_INTERVALS", report["clock_intervals"]):
            with self.assertRaisesRegex(ValueError, "Unreviewed"):
                live.source_review_flags(flags)

    def test_explicit_fixture_fit_records_attempt_and_refuses_repeat(self):
        out = self.root / "prepared"
        original_walk = r.walk_forward
        with self.fixture_contract():
            live.prepare(self.root, self.audit, self.audit_sha, out)
            prepared_sha = q.digest(out / "prepared.json")
            # Keep this test's results labelled synthetic even though the tiny
            # fixture substitutes the real plan contract in validation above.
            with patch.object(
                r,
                "walk_forward",
                side_effect=lambda table, _: original_walk(table, self.plan),
            ) as walk:
                result = live.fit_prepared(
                    self.root, out, prepared_sha, self.root / "fit"
                )
                self.assertIn("SYNTHETIC", result["data_kind"])
                self.assertEqual(walk.call_count, 1)
                self.assertEqual(
                    live.load(self.root / ".runtime/live-h1-h4-first-fit.json")[
                        "status"
                    ],
                    "COMPLETE",
                )
                with self.assertRaises(FileExistsError):
                    live.fit_prepared(
                        self.root, out, prepared_sha, self.root / "another-fit"
                    )
                self.assertEqual(walk.call_count, 1)

    def test_changed_source_and_underpowered_fold_refused(self):
        source = self.root / "research.py"
        original = source.read_bytes()
        source.write_bytes(original + b"\n# changed\n")
        with self.fixture_contract(), patch.object(q, "guarded_read") as read:
            with self.assertRaisesRegex(ValueError, "Changed artifact"):
                live.validate_audit(self.root, self.audit, self.audit_sha)
            read.assert_not_called()
        source.write_bytes(original)
        flags_path = self.audit / "eligibility_only.parquet"
        flags = pq.ParquetFile(flags_path).read()
        good = flags["reviewed_eligible"].to_numpy().copy()
        good[240:320] = False
        flags = flags.set_column(
            flags.schema.get_field_index("reviewed_eligible"),
            "reviewed_eligible",
            pa.array(good),
        )
        pq.write_table(flags, flags_path)
        self.report["readiness"]["reviewed_eligible_seconds"] = int(good.sum())
        self.report["eligibility_sha256"] = q.digest(flags_path)
        q.save(self.audit / "report.json", self.report)
        with self.fixture_contract(), patch.object(q, "guarded_read") as read:
            with self.assertRaisesRegex(ValueError, "Insufficient rows"):
                live.validate_audit(
                    self.root, self.audit, q.digest(self.audit / "report.json")
                )
            read.assert_not_called()


class ComparisonMath(unittest.TestCase):
    def test_pooled_and_equal_fold_views_can_disagree_without_changing_rule(self):
        folds, aggregate = [], []
        ns = [10, 80, 80]
        for horizon in r.HORIZONS:
            for model in r.MODELS:
                mse = [9.0, 1.0, 1.0] if model == "perp_flow" else [3.0, 3.0, 3.0]
                for f, n, m in zip((1, 2, 3), ns, mse):
                    folds.append(
                        dict(
                            fold=f,
                            horizon_s=horizon,
                            model=model,
                            train_n=100,
                            metrics=dict(n=n, rmse_bp=np.sqrt(m)),
                        )
                    )
                aggregate.append(
                    dict(
                        horizon_s=horizon,
                        model=model,
                        rmse_bp=np.sqrt(np.average(mse, weights=ns)),
                    )
                )
        results = live.comparison_summary(dict(folds=folds, aggregate=aggregate))
        h3 = next(x for x in results if x["hypothesis"] == "H3" and x["horizon_s"] == 5)
        self.assertGreater(h3["pooled_mse_reduction_bp2"], 0)
        self.assertLess(h3["equal_fold_mse_reduction_bp2"], 0)
        self.assertTrue(h3["passes_provisional_rule"])
        self.assertEqual(h3["improved_folds"], 2)

    def test_paths_cannot_escape_and_missing_seconds_are_not_compressed(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                live.inside(Path(temp), "../outside")
        plan = r.Plan("fixture", 0, 600 * r.SECOND, synthetic=True)
        flags = pa.table(
            dict(
                ts_local=np.arange(479) * r.SECOND,
                reviewed_eligible=np.ones(479, dtype=bool),
            )
        )
        with self.assertRaisesRegex(ValueError, "COMPLETE"):
            live.fold_coverage(flags, plan)


if __name__ == "__main__":
    unittest.main()
