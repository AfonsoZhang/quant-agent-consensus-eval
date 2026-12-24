"""Offline checks for scheduled data freshness and the pre-open cutoff."""

import io
import json
import sys
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import refresh_cohort_bars as refresh
from scripts import run_cohort as cohort


ASOF = "2026-12-08"
OPENING = datetime(2026, 12, 9, 9, 30, tzinfo=cohort.config.US_TZ)


class PreOpenWindowTests(unittest.TestCase):
    def test_strict_cutoffs(self):
        for lead in (15, 0):
            cutoff = OPENING - timedelta(minutes=lead)
            for now, expected in ((cutoff - timedelta(microseconds=1), True),
                                  (cutoff, False), (OPENING + timedelta(minutes=1), False)):
                with self.subTest(lead=lead, now=now):
                    ok, opening, boundary, current = cohort.check_pre_open_window(
                        ASOF, now=now.astimezone(timezone.utc), min_lead_minutes=lead)
                    self.assertEqual((ok, opening, boundary, current), (expected, OPENING, cutoff, now))
                    self.assertEqual(current.tzinfo, cohort.config.US_TZ)


class ScheduledBarTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.now = datetime(2026, 12, 23, 20, 54, tzinfo=cohort.config.US_TZ)
        self.old = pd.DataFrame({"close": [10]}, index=pd.DatetimeIndex(["2026-12-22"], name="date"))
        self.fresh = pd.DataFrame({"close": [9, 11]}, index=pd.DatetimeIndex(["2026-12-22", "2026-12-23"], name="date"))
        self.market = {s: (self.fresh, {"instrument_type": "EQUITY"}) for s in cohort.config.US_UNIVERSE[:100]}
        self.market.update({s: (self.fresh, {"instrument_type": "ETF"}) for s in cohort.config.BENCHMARKS})
        self.market["US.SPY"] = self.old, {"instrument_type": "ETF"}

    def test_session_early_close_and_holiday_weekend(self):
        close = self.now.replace(day=24, hour=13, minute=0)
        meta = {"session_close": close.isoformat()}
        self.assertEqual(refresh.completed_session(close - timedelta(seconds=1), meta), date(2026, 12, 23))
        for now in (close, close.replace(day=25), close.replace(day=28, hour=8)):
            self.assertEqual(refresh.completed_session(now, meta), date(2026, 12, 24))

    def test_retry_replaces_whole_history_before_evaluation(self):
        meta = {"instrument_type": "ETF"}
        with patch.object(refresh.config, "BARS_DIR", self.root), patch.object(refresh.requests, "get") as get, \
                patch.object(refresh.us_bars, "parse_chart", return_value=(self.fresh, meta)):
            self.assertTrue(refresh.ensure_current(self.market, self.now, self.root, final=False))
        get.assert_called_once()
        self.assertIn("period2", get.call_args.kwargs["params"])
        stored, stored_meta = refresh.us_bars.cached_bars("US.SPY", self.root)
        pd.testing.assert_frame_equal(stored, self.fresh)
        self.assertEqual(stored_meta, meta)

    def test_incomplete_history_cannot_replace_cache(self):
        with patch.object(refresh.requests, "get"), patch.object(refresh.us_bars, "write_atomic") as write, \
                patch.object(refresh.us_bars, "parse_chart", return_value=(self.fresh.iloc[-1:], {})):
            with redirect_stdout(io.StringIO()):
                self.assertFalse(refresh.ensure_current(self.market, self.now, self.root, final=False))
            write.assert_not_called()

    def test_stale_bars_defer_then_fail_even_if_previous_date_frozen(self):
        (self.root / "2026-12-22").mkdir()
        (self.root / "2026-12-22/cohort_manifest.json").touch()
        with patch.object(refresh, "retry_history", return_value=None):
            with redirect_stdout(io.StringIO()) as output:
                self.assertFalse(refresh.ensure_current(self.market, self.now, self.root, final=False))
            self.assertIn("::warning::", output.getvalue())
            for final, now in ((True, self.now), (False, self.now.replace(day=24, hour=9, minute=15))):
                with self.assertRaisesRegex(RuntimeError, "Daily bars not ready for 2026-12-23"):
                    refresh.ensure_current(self.market, now, self.root, final=final)

    def test_fresh_benchmarks_alone_cannot_trigger_evaluation(self):
        self.market["US.SPY"] = self.market["US.QQQ"]
        self.market[cohort.config.US_UNIVERSE[0]] = self.old, {"instrument_type": "EQUITY"}
        with patch.object(refresh, "retry_history", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "current equities=99"):
                refresh.ensure_current(self.market, self.now, self.root, final=True)

    def test_already_published_session_needs_no_retry(self):
        (self.root / "2026-12-23").mkdir()
        (self.root / "2026-12-23/cohort_manifest.json").touch()
        with patch.object(refresh, "retry_history") as retry:
            self.assertFalse(refresh.ensure_current(self.market, self.now, self.root, final=True))
            self.market["US.SPY"] = self.market["US.QQQ"]
            self.assertTrue(refresh.ensure_current(self.market, self.now, self.root, final=True))
            retry.assert_not_called()


class PublisherTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.cohorts = self.root / "cohorts"
        self.runs = self.cohorts / "runs"
        self.work = self.runs / "work"
        self.work.mkdir(parents=True)
        self.log = self.root / "shadow_log.jsonl"
        self.log.write_bytes(b'{"existing":true}\n')
        self.args = Namespace(top_k=1, min_lead_minutes=15, allow_late=False, no_timestamp=False, backend="mock",
                              model=None, effort="low", depth="fast", workers=1)
        self.patch("ROOT", self.root)
        self.patch("datetime").now.return_value = OPENING
        self.command = self.patch("command", side_effect=self.fake_command)

    def patch(self, name, *args, **kwargs):
        patcher = patch.object(cohort, name, *args, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def fake_command(self, script, *args, **kwargs):
        if script == "us_quant.py":
            signal = dict(asof=ASOF, candidates=[{"symbol": "US.AMD"}], holdings_sources=[],
                          holdings_summary=[], model_diagnostics={"pit_coverage_pct": 100})
            work = args[args.index("--output-dir") + 1]
            (work / "us_signal_test.json").write_text(json.dumps(signal))
        elif script == "run_eval.py":
            raise AssertionError("evaluation invoked")

    def publish(self):
        return cohort.publish(self.args, self.work, self.runs, self.cohorts, "test-hash")

    def scripts_called(self):
        return [call.args[0] for call in self.command.call_args_list]

    def test_unfrozen_late_cohort_aborts(self):
        prior = self.log.read_bytes()
        with self.assertRaises(cohort.LateWindowError) as caught:
            self.publish()
        for field in (f"asof={ASOF}", f"current={OPENING.isoformat()}",
                      "cutoff=2026-12-09T09:15:00-05:00", f"opening={OPENING.isoformat()}"):
            self.assertIn(field, str(caught.exception))
        self.assertEqual(self.scripts_called(), ["us_quant.py"])
        self.assertFalse((self.cohorts / ASOF).exists())
        self.assertEqual(self.log.read_bytes(), prior)

    def test_frozen_late_cohort_skips(self):
        dest = self.cohorts / ASOF
        dest.mkdir()
        self.assertEqual(self.publish(), dest)
        self.assertEqual(self.scripts_called(), ["us_quant.py"])

    def test_allow_late_reaches_evaluation(self):
        self.args.allow_late = True
        with self.assertRaisesRegex(AssertionError, "evaluation invoked"):
            self.publish()
        self.assertEqual(self.scripts_called(), ["us_quant.py", "run_eval.py"])

    def test_no_timestamp_rehearsal_reaches_evaluation(self):
        self.args.no_timestamp = True
        with self.assertRaisesRegex(AssertionError, "evaluation invoked"):
            self.publish()
        self.assertEqual(self.scripts_called(), ["us_quant.py", "run_eval.py"])

    def test_late_cli_reviews_existing_log_and_returns_two(self):
        self.patch("verify")
        self.patch("sha256", return_value="test-hash")
        errors = io.StringIO()
        with patch.object(sys, "argv", ["run_cohort.py"]), redirect_stderr(errors):
            self.assertEqual(cohort.main(), 2)
        self.assertIn("ABORTED: LATE / PRE-OPEN WINDOW MISSED", errors.getvalue())
        self.assertEqual(self.scripts_called(),
                         ["us_bars.py", "pit_fundamentals.py", "us_quant.py", "review_shadow.py"])
        self.command.assert_called_with("review_shadow.py", "--shadow-log", self.log,
                                        "--bars-dir", cohort.config.BARS_DIR,
                                        "--out", self.root / "SHADOW_SCOREBOARD.md", check=False)


if __name__ == "__main__":
    unittest.main()
