"""Execution-period boundaries preserve warmup but start one fresh account."""
import unittest

import numpy as np
import pandas as pd

from suite_period import select_period, slice_candidate, slice_coverage
from suite_engine import ExecutionData, run_candidate
from tests.test_suite_engine import minute_frame, candidate


class SuitePeriodTests(unittest.TestCase):
    def test_utc_start_inclusive_end_exclusive_and_context_provenance(self):
        frame = minute_frame("2024-12-31 23:58", periods=1444)
        selected, period = select_period(frame, "2025-01-01", "2025-01-02")
        self.assertEqual(len(selected), 1440)
        self.assertEqual(selected.index[0], pd.Timestamp("2025-01-01", tz="UTC"))
        self.assertEqual(selected.index[-1], pd.Timestamp("2025-01-01 23:59", tz="UTC"))
        self.assertEqual(period["start_inclusive"], "2025-01-01T00:00:00+00:00")
        self.assertEqual(period["end_exclusive"], "2025-01-02T00:00:00+00:00")
        self.assertEqual(period["warmup_minutes_before_start"], 2)
        self.assertEqual(period["account_initial_equity"], 25000.)
        self.assertEqual(period["account_initial_loss_floor"], 24000.)
        self.assertTrue(period["limited"])
        selected.iloc[0, selected.columns.get_loc("open")] = 999.
        self.assertEqual(frame.loc[pd.Timestamp("2025-01-01", tz="UTC"), "open"], 2000.)

    def test_omitted_bounds_use_actual_cache_span(self):
        frame = minute_frame("2025-01-02 12:03", periods=7)
        selected, period = select_period(frame)
        pd.testing.assert_frame_equal(selected, frame)
        self.assertFalse(period["limited"])
        self.assertEqual(period["start_inclusive"], frame.index[0].isoformat())
        self.assertEqual(period["end_exclusive"], (frame.index[-1]+pd.Timedelta(minutes=1)).isoformat())
        self.assertEqual(period["warmup_minutes_before_start"], 0)

    def test_invalid_empty_and_outside_cache_ranges_reject(self):
        frame = minute_frame("2024-12-31 23:58", periods=1444)
        for start, end in (("2025-01-02", "2025-01-01"), ("2025-01-01", "2025-01-01"),
                           ("2024-12-30", "2025-01-01"), ("2025-01-01", "2025-01-04"),
                           ("2025-02-30", "2025-03-01"), ("20250101", "2025-01-02"),
                           ("2025-01-01T00:00:00Z", "2025-01-02")):
            with self.subTest(start=start, end=end):
                with self.assertRaises(ValueError):
                    select_period(frame, start, end)
        sparse = pd.concat([minute_frame("2024-12-31 12:00", 3), minute_frame("2025-01-02 12:00", 3)])
        with self.assertRaisesRegex(ValueError, "no cached execution"):
            select_period(sparse, "2025-01-01", "2025-01-02")

    def test_candidate_tables_slice_independently_and_cache_clears_without_mutation(self):
        index = pd.DatetimeIndex(pd.to_datetime(["2024-12-31 23:59", "2025-01-01 00:00",
                                                "2025-01-01 23:59", "2025-01-02 00:00"], utc=True))
        signals = pd.DataFrame({"side": [1, -1, 1, -1], "stop_distance": [1., 2., 3., 4.],
                                "hourly_available_at": index-pd.Timedelta(minutes=30)}, index=index)
        original = dict(signals=signals, mean_exit=pd.DataFrame({"exit_long": [False, True, False, True],
                                                               "exit_short": [True, False, True, False]}, index=index),
                        signal_audit=pd.DataFrame({"accepted": [True, False, True, False]}, index=index),
                        diagnostics={"signals": 4, "warmup_unavailable_bars": 7},
                        config={"target_r": 2.}, _execution_cache={"data_id": 123})
        period = {"start_inclusive": "2025-01-01T00:00:00+00:00",
                  "end_exclusive": "2025-01-02T00:00:00+00:00"}
        snapshots = {key: original[key].copy(deep=True) for key in ("signals", "mean_exit", "signal_audit")}
        result = slice_candidate(original, period)
        self.assertNotIn("_execution_cache", result)
        self.assertEqual(original["_execution_cache"], {"data_id": 123})
        for name in snapshots:
            self.assertTrue(result[name].index.equals(index[1:3]))
            result[name].iloc[0, 0] = result[name].iloc[1, 0]
            pd.testing.assert_frame_equal(original[name], snapshots[name])
        self.assertEqual(result["diagnostics"]["full_context_signals"], 4)
        self.assertEqual(result["diagnostics"]["execution_period_signals"], 2)
        result["diagnostics"]["warmup_unavailable_bars"] = 99
        self.assertEqual(original["diagnostics"]["warmup_unavailable_bars"], 7)
        # A causal pre-start higher-timeframe reference remains attached unchanged.
        sliced = slice_candidate(original, period)
        self.assertEqual(sliced["signals"].iloc[0].hourly_available_at,
                         pd.Timestamp("2024-12-31 23:30", tz="UTC"))

    def test_coverage_counts_all_whole_ny_mornings_including_rejections(self):
        rows = []
        for date, eligible in (("2024-12-31", True), ("2025-01-01", True),
                               ("2025-01-02", False), ("2025-01-03", True)):
            local = pd.Timestamp(date).tz_localize("America/New_York")
            rows.append(dict(date=date, eligible=eligible,
                             window_start=(local+pd.Timedelta(hours=2)).tz_convert("UTC"),
                             window_end=(local+pd.Timedelta(hours=14)).tz_convert("UTC")))
        coverage = pd.DataFrame(rows)
        snapshot = coverage.copy(deep=True)
        period = {"start_inclusive": "2025-01-01T00:00:00+00:00",
                  "end_exclusive": "2025-01-03T00:00:00+00:00"}
        selected = slice_coverage(coverage, period)
        self.assertEqual(list(selected.date), ["2025-01-01", "2025-01-02"])
        self.assertEqual(int(selected.eligible.sum()), 1)
        self.assertEqual(int((~selected.eligible).sum()), 1)
        selected.iloc[0, selected.columns.get_loc("eligible")] = False
        pd.testing.assert_frame_equal(coverage, snapshot)

    def test_partial_window_and_exclusive_last_execution_minute_are_excluded(self):
        coverage = pd.DataFrame({"date": ["starts_before", "fully_inside", "end_at_exclusive"],
                                 "eligible": [True, True, True],
                                 "window_start": pd.to_datetime(["2024-12-31 23:00", "2025-01-01 01:00", "2025-01-01 23:00"], utc=True),
                                 "window_end": pd.to_datetime(["2025-01-01 01:00", "2025-01-01 23:59", "2025-01-02 00:00"], utc=True)})
        period = {"start_inclusive": "2025-01-01T00:00:00+00:00",
                  "end_exclusive": "2025-01-02T00:00:00+00:00"}
        selected = slice_coverage(coverage, period)
        self.assertEqual(list(selected.date), ["fully_inside"])
        with self.assertRaisesRegex(ValueError, "no complete coverage"):
            slice_coverage(coverage.iloc[[0, 2]], period)

    def test_new_execution_account_carries_no_preperiod_pnl_fees_or_floor(self):
        before = minute_frame("2024-12-31 12:00", periods=7)
        selected_day = minute_frame("2025-01-02 12:00", periods=7)
        before.loc[before.index[2], "high"] = 2005.  # Protected+78 before the request.
        selected_day.loc[selected_day.index[2], "low"] = 1997.  # Protected-48 inside it.
        full_frame = pd.concat([before, selected_day])
        original = candidate(full_frame, positions=(1, 8))
        original["_execution_cache"] = {"data_id": -1}
        selected, period = select_period(full_frame, "2025-01-02", "2025-01-03")
        sliced = slice_candidate(original, period)
        full_spec = {key: value for key, value in original.items() if key != "_execution_cache"}
        whole = run_candidate(ExecutionData(full_frame), full_spec, mode="protected")
        fresh = run_candidate(ExecutionData(selected), sliced, mode="protected")
        self.assertEqual(len(whole["trades"]), 2)
        self.assertEqual(len(fresh["trades"]), 1)
        self.assertAlmostEqual(whole["final_equity"], 25030)
        self.assertAlmostEqual(fresh["final_equity"], 24952)
        self.assertAlmostEqual(fresh["loss_threshold"], 24000)
        self.assertAlmostEqual(whole["loss_threshold"], 24078)
        self.assertEqual(fresh["trades"][0]["quantity"], 2)
        self.assertAlmostEqual(fresh["trades"][0]["net_dollars"], -48)
        self.assertEqual(period["warmup_minutes_before_start"], 7)
        self.assertEqual(original["_execution_cache"], {"data_id": -1})

    def test_exclusive_end_while_exposed_is_failure_not_an_invented_close(self):
        frame = minute_frame("2025-01-02 23:58", periods=4)
        original = candidate(frame, positions=(1,), entry_start_minute=0, entry_end_minute=1440)
        # This completed exit becomes available exactly at the excluded bound.
        original["mean_exit"] = pd.DataFrame({"exit_long": [True], "exit_short": [False]},
                                             index=[frame.index[2]])
        selected, period = select_period(frame, "2025-01-02", "2025-01-03")
        sliced = slice_candidate(original, period)
        self.assertTrue(sliced["mean_exit"].empty)
        result = run_candidate(ExecutionData(selected), sliced, mode="research")
        self.assertEqual(result["status"], "failed_data")
        self.assertEqual(result["trades"], [])
        self.assertIsNotNone(result["open_position"])
        self.assertEqual(result["error"]["reason"], "Dataset ended while exposed")
        self.assertEqual(result["last_processed"], "2025-01-02T23:59:00+00:00")
        full = run_candidate(ExecutionData(frame), original, mode="research")
        self.assertEqual(full["status"], "completed")
        self.assertEqual(full["trades"][0]["exit_reason"], "mean_exit")
        self.assertEqual(full["trades"][0]["exit_time"], "2025-01-03T00:00:00+00:00")


if __name__ == "__main__":
    unittest.main()
