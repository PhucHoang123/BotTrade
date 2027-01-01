"""Synthetic timing, causality, and coverage checks for frozen C01."""
import unittest

import numpy as np
import pandas as pd

from cycle01_momentum import (
    build_c01,
    build_cycle01_coverage,
    build_forced_candidate,
    build_forced_candidates,
    combine_cycle01_coverage,
    cycle01_eligible_dates,
)
from suite_engine import ExecutionData, run_candidate


NY = "America/New_York"


def hourly_days(days=("2026-10-05",), moves=(2.0,), atrs=(2.0,)):
    frames = []
    for segment, (day, move, atr) in enumerate(zip(days, moves, atrs), start=1):
        start = (pd.Timestamp(day) + pd.Timedelta(hours=2)).tz_localize(NY)
        starts = pd.date_range(start, periods=5, freq="h").tz_convert("UTC")
        ends = starts + pd.Timedelta(hours=1)
        block = pd.DataFrame(index=ends)
        block["bar_start"] = starts
        block["bar_end"] = ends
        block["available_at"] = ends
        block["open"] = 100.0
        block["high"] = 101.0
        block["low"] = 99.0
        block["close"] = 100.0
        block.iloc[-1, block.columns.get_loc("close")] = 100.0 + move
        block["atr14"] = atr
        block["instrument_id"] = 77
        block["eligible"] = True
        block["segment"] = segment
        frames.append(block)
    return pd.concat(frames).sort_index()


def minutes_for(day, instrument=77):
    start = (pd.Timestamp(day) + pd.Timedelta(hours=2)).tz_localize(NY)
    end = (pd.Timestamp(day) + pd.Timedelta(hours=9, minutes=1)).tz_localize(NY)
    index = pd.date_range(start, end, freq="min").tz_convert("UTC")
    return pd.DataFrame({
        "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
        "volume": 1, "instrument_id": instrument, "eligible": True,
        "provider_quality_flagged": False,
    }, index=index)


class Cycle01SignalTests(unittest.TestCase):
    def test_exact_threshold_mirrors_and_one_minute_latency(self):
        hourly = hourly_days(
            days=("2026-10-05", "2026-10-06", "2026-10-07"),
            moves=(2.0, -2.0, 1.99), atrs=(2.0, 2.0, 2.0),
        )
        result = build_c01({"1h": hourly})
        signals = result["signals"]
        expected = pd.DatetimeIndex([
            pd.Timestamp("2026-10-05 07:01", tz=NY),
            pd.Timestamp("2026-10-06 07:01", tz=NY),
        ]).tz_convert("UTC")
        self.assertTrue(signals.index.equals(expected))
        self.assertEqual(signals.side.tolist(), [1, -1])
        self.assertEqual(signals.stop_distance.tolist(), [2.0, 2.0])
        self.assertEqual(signals.hold_minutes.tolist(), [120, 120])
        for fill_time, row in signals.iterrows():
            self.assertEqual(fill_time - pd.Timestamp(row.source_available_at), pd.Timedelta(minutes=1))
            self.assertEqual(pd.Timestamp(row.signal_time), pd.Timestamp(row.source_available_at))
        self.assertEqual(result["diagnostics"]["ready_opportunities"], 3)
        self.assertEqual(result["diagnostics"]["no_trade_below_threshold"], 1)
        self.assertEqual(result["config"]["entry_start_minute"], 421)
        self.assertEqual(result["config"]["entry_end_minute"], 422)
        self.assertEqual(result["config"]["target_r"], 1.0)

    def test_engine_fills_only_at_0701_minute_open(self):
        candidate = build_c01({"1h": hourly_days()})
        start = pd.Timestamp("2026-10-05 07:00", tz=NY)
        index = pd.date_range(start, periods=123, freq="min").tz_convert("UTC")
        minute = pd.DataFrame({
            "open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0,
            "instrument_id": 77,
        }, index=index)
        result = run_candidate(
            ExecutionData(minute), candidate, mode="research", commission=0.0, slippage=0.0
        )
        self.assertEqual(result["status"], "completed")
        self.assertEqual(len(result["trades"]), 1)
        trade = result["trades"][0]
        self.assertEqual(pd.Timestamp(trade["entry_time"]), pd.Timestamp("2026-10-05 07:01", tz=NY))
        self.assertEqual(pd.Timestamp(trade["signal_time"]), pd.Timestamp("2026-10-05 07:00", tz=NY))
        self.assertEqual(trade["exit_reason"], "time_stop")

    def test_future_mutation_cannot_change_past_signal(self):
        hourly = hourly_days(
            days=("2026-10-05", "2026-10-06"), moves=(3.0, 3.0), atrs=(2.0, 2.0)
        )
        baseline = build_c01({"1h": hourly})["signals"]
        changed = hourly.copy()
        second_day = pd.DatetimeIndex(changed.bar_start).tz_convert(NY).date == pd.Timestamp("2026-10-06").date()
        changed.loc[second_day, ["open", "close", "atr14"]] = [500.0, 1.0, 100.0]
        rerun = build_c01({"1h": changed})["signals"]
        cutoff = pd.Timestamp("2026-10-05 07:01", tz=NY).tz_convert("UTC")
        pd.testing.assert_frame_equal(baseline.loc[:cutoff], rerun.loc[:cutoff])

    def test_missing_hour_segment_roll_and_bad_atr_are_rejected(self):
        base = hourly_days()
        cases = []
        cases.append(base.drop(base.index[2]))
        split = base.copy()
        split.iloc[-1, split.columns.get_loc("segment")] = 99
        cases.append(split)
        rolled = base.copy()
        rolled.iloc[-1, rolled.columns.get_loc("instrument_id")] = 78
        cases.append(rolled)
        bad_atr = base.copy()
        bad_atr.iloc[-1, bad_atr.columns.get_loc("atr14")] = np.nan
        cases.append(bad_atr)
        missing_identity = base.copy()
        missing_identity.iloc[2, missing_identity.columns.get_loc("instrument_id")] = np.nan
        cases.append(missing_identity)
        missing_segment = base.copy()
        missing_segment.iloc[2, missing_segment.columns.get_loc("segment")] = np.nan
        cases.append(missing_segment)
        for hourly in cases:
            with self.subTest(columns=hourly[["instrument_id", "segment", "atr14"]].to_dict("list")):
                result = build_c01({"1h": hourly})
                self.assertTrue(result["signals"].empty)
                self.assertTrue(result["opportunities"].empty)
                self.assertFalse(result["context_audit"].iloc[0].ready)

    def test_forced_surfaces_cover_every_ready_opportunity(self):
        hourly = hourly_days(
            days=("2026-10-05", "2026-10-06"), moves=(0.1, -0.1), atrs=(2.0, 2.0)
        )
        self.assertTrue(build_c01({"1h": hourly})["signals"].empty)
        forced = build_forced_candidates({"1h": hourly})
        self.assertEqual(forced["long"]["signals"].side.tolist(), [1, 1])
        self.assertEqual(forced["short"]["signals"].side.tolist(), [-1, -1])
        self.assertEqual(len(build_forced_candidate({"1h": hourly}, 1)["signals"]), 2)
        with self.assertRaises(ValueError):
            build_forced_candidate({"1h": hourly}, 0)


class Cycle01CoverageTests(unittest.TestCase):
    def test_exact_422_minute_window_and_missing_time_stop_bar(self):
        minute = minutes_for("2026-10-05")
        table = build_cycle01_coverage(
            minute, start_date="2026-10-05", end_date_exclusive="2026-10-06"
        )
        row = table.iloc[0]
        self.assertTrue(row.eligible)
        self.assertEqual(row.expected_minutes, 422)
        self.assertEqual(row.observed_minutes, 422)
        self.assertEqual(cycle01_eligible_dates(table), frozenset({"2026-10-05"}))
        missing = build_cycle01_coverage(
            minute.iloc[:-1], start_date="2026-10-05", end_date_exclusive="2026-10-06"
        ).iloc[0]
        self.assertFalse(missing.eligible)
        self.assertEqual(missing.missing_minutes, 1)

    def test_dst_uses_new_york_clock(self):
        before = minutes_for("2024-03-08")
        after = minutes_for("2024-03-11")
        table = build_cycle01_coverage(
            pd.concat([before, after]), start_date="2024-03-08", end_date_exclusive="2024-03-12"
        ).set_index("date")
        self.assertEqual(table.loc["2024-03-08", "window_start"], pd.Timestamp("2024-03-08T07:00Z"))
        self.assertEqual(table.loc["2024-03-11", "window_start"], pd.Timestamp("2024-03-11T06:00Z"))
        self.assertTrue(table.loc["2024-03-08", "eligible"])
        self.assertTrue(table.loc["2024-03-11", "eligible"])

    def test_roll_segment_provider_and_eligibility_reasons(self):
        minute = minutes_for("2026-10-05")
        minute["segment"] = 4
        minute.iloc[100:, minute.columns.get_loc("instrument_id")] = 78
        minute.iloc[200:, minute.columns.get_loc("segment")] = 5
        minute.iloc[300, minute.columns.get_loc("provider_quality_flagged")] = True
        minute.iloc[301, minute.columns.get_loc("eligible")] = False
        row = build_cycle01_coverage(
            minute, start_date="2026-10-05", end_date_exclusive="2026-10-06"
        ).iloc[0]
        self.assertFalse(row.eligible)
        self.assertEqual(row.contract_transitions, 1)
        self.assertEqual(row.segment_transitions, 1)
        self.assertEqual(row.provider_flagged_minutes, 1)
        self.assertEqual(row.ineligible_minutes, 1)
        for reason in (
            "missing_or_multiple_contracts", "missing_or_multiple_segments",
            "contract_transition", "segment_transition",
            "provider_dataset_quality_flag", "ineligible_execution_minutes",
        ):
            self.assertIn(reason, row.reason)

    def test_combined_gate_requires_ready_matching_hourly_context(self):
        minute = pd.concat([minutes_for("2026-10-05"), minutes_for("2026-10-06"),
                            minutes_for("2026-10-07")])
        coverage = build_cycle01_coverage(
            minute, start_date="2026-10-05", end_date_exclusive="2026-10-08")
        context = build_c01({"1h": hourly_days(
            days=("2026-10-05", "2026-10-06"), moves=(2.0, 2.0), atrs=(2.0, 2.0)
        )})["context_audit"]
        context.loc[context.date.eq("2026-10-06"), "instrument_id"] = 88
        combined = combine_cycle01_coverage(coverage, context).set_index("date")
        self.assertTrue(combined.loc["2026-10-05", "eligible"])
        self.assertFalse(combined.loc["2026-10-06", "eligible"])
        self.assertIn("instrument_mismatch", combined.loc["2026-10-06", "reason"])
        self.assertFalse(combined.loc["2026-10-07", "eligible"])
        self.assertEqual(combined.loc["2026-10-07", "hourly_reason"],
                         "missing_0600_hourly_context")

    def test_combined_gate_preserves_hourly_rejection_reason(self):
        coverage = build_cycle01_coverage(
            minutes_for("2026-10-05"), start_date="2026-10-05",
            end_date_exclusive="2026-10-06")
        hourly = hourly_days()
        hourly.iloc[-1, hourly.columns.get_loc("atr14")] = np.nan
        context = build_c01({"1h": hourly})["context_audit"]
        row = combine_cycle01_coverage(coverage, context).iloc[0]
        self.assertFalse(row.eligible)
        self.assertIn("invalid_latest_atr14", row.reason)


if __name__ == "__main__":
    unittest.main()
