"""First-stage R16/R17 causal context, symmetry and actual-fill eligibility."""
import unittest

import numpy as np
import pandas as pd

from reversal_b import build_r15, build_r16, build_r17, build_r18, build_candidates
from suite_engine import ExecutionData, run_candidate
from tests.test_candidate_b import bars


def daily_bars(end="2024-10-31", count=21, abnormal=1):
    dates = pd.bdate_range(end=end, periods=count)
    index = (dates+pd.Timedelta(hours=18)).tz_localize("America/New_York").tz_convert("UTC")
    frame = bars(index, 1440)
    returns = np.resize(np.array([-.125, .125]), count)
    returns[-1] = .375*abnormal
    frame["open"] = 128.
    frame["close"] = 128*(1+returns)
    frame["high"] = np.maximum(frame.open, frame.close)+.2
    frame["low"] = np.minimum(frame.open, frame.close)-.2
    return frame


def r16_market(side=-1):
    five = bars(["2024-11-01 11:00", "2024-11-01 11:05",
                 "2024-11-01 11:10", "2024-11-01 11:15"])
    five[["open", "high", "low", "close"]] = [[100, 101, 99, 100],
                                                [100, 100.2, 97.5, 98],
                                                [98, 98.5, 96.8, 97],
                                                [97, 97.5, 95.8, 96]]
    five["atr14"] = [2., 2., 9., 9.]
    if side == 1:
        original = five.copy()
        five["open"], five["close"] = 200-original.open, 200-original.close
        five["high"], five["low"] = 200-original.low, 200-original.high
    return {"5m": five, "daily_session": daily_bars(abnormal=-side)}


def r17_market(side=1):
    five = bars(pd.date_range(end="2024-10-31 11:15", periods=14, freq="5min", tz="UTC"))
    five["open"], five["close"] = 12., [11., 11., 13., 11., 13., 11., 13., 11., 13., 11., 13., 11., 12., 10.5]
    five["low"], five["high"] = 11., 13.5
    five.iloc[0, five.columns.get_loc("low")] = 10.5
    five.loc[five.index[[1, 4]], "low"] = 10.
    five.loc[five.index[[2, 5]], "high"] = 14.
    five.loc[five.index[-1], ["open", "high", "low", "close"]] = [10.2, 11., 10.1, 10.5]
    five["atr14"] = 1.
    if side == -1:
        original = five.copy()
        five["open"], five["close"] = 24-original.open, 24-original.close
        five["high"], five["low"] = 24-original.low, 24-original.high
    return {"5m": five}


def r15_market(side=-1):
    five = bars(pd.date_range(end="2024-10-31 11:25", periods=65, freq="5min", tz="UTC"))
    five[["open", "high", "low", "close"]] = [100., 100.5, 99.5, 100.]
    five["volume"] = 10.
    five["atr14"] = 1.
    five.loc[five.index[:60], "volume"] = np.arange(1, 61)
    five.loc[five.index[60], ["open", "high", "low", "close", "volume", "atr14"]] = [100., 104., 99., 99.5, 61., 999.]
    five.loc[five.index[61], ["open", "high", "low", "close"]] = [99.6, 103., 98.8, 99.]
    if side == 1:
        original = five.copy()
        five["open"], five["close"] = 200-original.open, 200-original.close
        five["high"], five["low"] = 200-original.low, 200-original.high
    return {"5m": five}


def r18_market(side=-1, early=False):
    start = pd.Timestamp("2024-10-31 08:30").tz_localize("America/New_York").tz_convert("UTC")
    five = bars(pd.date_range(start, periods=31, freq="5min"))
    five[["open", "high", "low", "close"]] = [107.2, 107.4, 107., 107.2]
    five["atr14"] = 1.
    for i in range(1, 25):
        opening = 100.+.3*(i-1)
        close = 100.+.3*i
        five.loc[five.index[i], ["open", "high", "low", "close"]] = [opening, close+.1, opening-.1, close]
    five.loc[five.index[24]:, "atr14"] = 999.
    five.loc[five.index[25], ["open", "high", "low", "close"]] = [107.2, 107.4, 105., 105.5]
    if early:
        five.loc[five.index[24], ["open", "high", "low", "close"]] = [106.9, 107., 105.7, 105.8]
    if side == 1:
        original = five.copy()
        five["open"], five["close"] = 200-original.open, 200-original.close
        five["high"], five["low"] = 200-original.low, 200-original.high
    return {"5m": five}


class ReversalBContextTests(unittest.TestCase):
    def test_r16_mirror_earliest0710_first_attempt_and_frozen_prior_atr(self):
        for side in (-1, 1):
            market = r16_market(side)
            result = build_r16(market)
            self.assertEqual(len(result["signals"]), 1)
            signal = result["signals"].iloc[0]
            self.assertEqual(result["signals"].index[0], pd.Timestamp("2024-11-01 11:10", tz="UTC"))
            self.assertEqual(signal.side, side)
            self.assertEqual(signal.stop_distance, 2.)
            self.assertEqual(signal.frozen_atr, 2.)
            self.assertEqual(signal.min_stop_distance, 1.)
            self.assertEqual(signal.hold_minutes, 60)
            self.assertLess(signal.daily_reference_available_at, signal.signal_time)
            self.assertEqual(result["config"]["max_entries_per_ny_session"], 1)
            self.assertEqual(result["config"]["target_r"], 1.)

    def test_r16_needs21_adjacent_eligible_same_contract_records_no_fallback(self):
        for failure in ("too_few", "invalid_latest", "invalid_middle", "roll_middle", "wrong_current"):
            with self.subTest(failure=failure):
                market = r16_market()
                if failure == "too_few":
                    market["daily_session"] = market["daily_session"].iloc[1:]
                elif failure == "invalid_latest":
                    market["daily_session"].iloc[-1, market["daily_session"].columns.get_loc("eligible")] = False
                elif failure == "invalid_middle":
                    market["daily_session"].iloc[9, market["daily_session"].columns.get_loc("eligible")] = False
                elif failure == "roll_middle":
                    market["daily_session"].iloc[9, market["daily_session"].columns.get_loc("instrument_id")] = 2
                else:
                    market["5m"]["instrument_id"] = 2
                self.assertTrue(build_r16(market)["signals"].empty)
        market = r16_market()
        market["daily_session"] = daily_bars(count=22).drop(daily_bars(count=22).index[9])
        self.assertTrue(build_r16(market)["signals"].empty)
        market = r16_market()
        # All21 historical records are valid, but Thursday's missing reference
        # cannot be replaced with Wednesday for Friday's next-session signal.
        market["daily_session"] = daily_bars(end="2024-10-30")
        self.assertTrue(build_r16(market)["signals"].empty)

    def test_r16_population_threshold_is_strict_and_zero_sigma_unavailable(self):
        market = r16_market()
        daily = market["daily_session"]
        daily.iloc[-1, daily.columns.get_loc("close")] = 160.  # x=.25=2sigma exactly.
        self.assertTrue(build_r16(market)["signals"].empty)
        daily.loc[daily.index[:-1], "close"] = 128.
        daily.iloc[-1, daily.columns.get_loc("close")] = 176.
        self.assertTrue(build_r16(market)["signals"].empty)

    def test_r16_future_daily_and_current_day_cannot_change_earlier_signals(self):
        market = r16_market()
        before = build_r16(market)["signals"]
        future = daily_bars(end="2024-11-01", count=1)
        future["close"] = 1000.
        future["high"] = 1100.
        future["eligible"] = False
        market["daily_session"] = pd.concat([market["daily_session"], future])
        pd.testing.assert_frame_equal(before, build_r16(market)["signals"])

    def test_r17_mirror_prior_range_exact13_closes_and_target_room(self):
        for side in (1, -1):
            result = build_r17(r17_market(side))
            self.assertEqual(len(result["signals"]), 1)
            signal = result["signals"].iloc[0]
            self.assertEqual(signal.side, side)
            self.assertEqual(signal.range_low, 10.)
            self.assertEqual(signal.range_high, 14.)
            self.assertAlmostEqual(signal.efficiency_ratio, 1/21)
            self.assertEqual(signal.frozen_atr, 1.)
            self.assertEqual(signal.min_stop_distance, .5)
            self.assertEqual(signal.hold_minutes, 45)
            self.assertAlmostEqual(signal.stop, 9.9 if side == 1 else 14.1)
            self.assertEqual(signal.target_ceiling if side == 1 else signal.target_floor, 12.)

    def test_r17_touch_separation_three_inclusive_and_current_not_in_boundaries(self):
        market = r17_market()
        five = market["5m"]
        five.loc[five.index[4], "low"] = 11.
        five.loc[five.index[3], "low"] = 10.
        self.assertTrue(build_r17(market)["signals"].empty)  # positions1,3: separation2.
        five.loc[five.index[3], "low"] = 11.
        five.loc[five.index[4], "low"] = 10.
        five.loc[five.index[-1], "low"] = 9.8
        signal = build_r17(market)["signals"].iloc[0]
        self.assertEqual(signal.range_low, 10.)
        self.assertAlmostEqual(signal.stop, 9.7)

    def test_r17_13th_close_and_exact_previous_changes_matter(self):
        market = r17_market()
        baseline = build_r17(market)["signals"]
        market["5m"].iloc[-1, market["5m"].columns.get_loc("close")] = 10.4
        changed = build_r17(market)["signals"]
        self.assertAlmostEqual(baseline.iloc[0].efficiency_ratio, changed.iloc[0].efficiency_ratio)
        market["5m"].loc[market["5m"].index[0], ["open", "high", "low", "close"]] = [100., 100.5, 99.5, 100.]
        self.assertTrue(build_r17(market)["signals"].empty)

    def test_r17_rejects_both_edges_history_reset_ineligible_and_zero_efficiency_denominator(self):
        for failure in ("both_edges", "gap", "roll", "ineligible", "flat_closes"):
            market = r17_market()
            five = market["5m"]
            if failure == "both_edges":
                five.iloc[-1, five.columns.get_loc("high")] = 14.
            elif failure in ("gap", "roll"):
                five.loc[five.index[7]:, "segment"] = 2
                if failure == "roll":
                    five.loc[five.index[7]:, "instrument_id"] = 2
            elif failure == "ineligible":
                five.iloc[-1, five.columns.get_loc("eligible")] = False
            else:
                five.loc[five.index[:-1], "close"] = 12.
            with self.subTest(failure=failure):
                self.assertTrue(build_r17(market)["signals"].empty)

    def test_r17_future_bar_mutation_keeps_nonempty_earlier_intent(self):
        market = r17_market()
        before = build_r17(market)["signals"]
        self.assertFalse(before.empty)
        future = bars([market["5m"].index[-1]+pd.Timedelta(minutes=5)])
        future[["open", "high", "low", "close"]] = [100., 200., 1., 150.]
        market["5m"] = pd.concat([market["5m"], future])
        after = build_r17(market)["signals"].loc[lambda values: values.index <= before.index[-1]]
        pd.testing.assert_frame_equal(before, after, check_freq=False)


class ReversalBActualFillTests(unittest.TestCase):
    def test_actual_fill_minimum_risk_accepts_half_atr_boundary_and_rejects_smaller(self):
        for side, opens in ((1, (10.2, 10.3)), (-1, (13.8, 13.7))):
            spec = build_r17(r17_market(side))
            fill_time = spec["signals"].index[0]
            for accept, opening in enumerate(opens):
                index = pd.date_range(fill_time, periods=2, freq="min")
                native = pd.DataFrame({"open": opening, "high": opening+.1, "low": opening-.1,
                                       "close": opening, "instrument_id": 1}, index=index)
                if side == 1:
                    native.loc[index[1], "high"] = 11.
                else:
                    native.loc[index[1], "low"] = 13.
                result = run_candidate(ExecutionData(native), spec, mode="research")
                if accept:
                    self.assertEqual(len(result["trades"]), 1)
                    self.assertAlmostEqual(result["trades"][0]["initial_r"], .5)
                    self.assertEqual(result["trades"][0]["frozen_atr"], 1.)
                else:
                    self.assertEqual(result["trades"], [])
                    self.assertEqual(result["diagnostics"]["minimum_risk_rejected"], 1)

    def test_actual_fill_target_room_rejects_gap_beyond_midpoint_room(self):
        for side, opening in ((1, 11.2), (-1, 12.8)):
            spec = build_r17(r17_market(side))
            time = spec["signals"].index[0]
            native = pd.DataFrame({"open": [opening], "high": [opening+.1], "low": [opening-.1],
                                   "close": [opening], "instrument_id": [1]}, index=[time])
            result = run_candidate(ExecutionData(native), spec, mode="research")
            self.assertEqual(result["trades"], [])
            self.assertEqual(result["diagnostics"]["insufficient_target_room"], 1)

    def test_first_stage_selector_only_builds_requested_completed_candidates(self):
        market = {**r16_market(), "5m": r17_market()["5m"]}
        self.assertEqual(set(build_candidates(market, strategies=["R17"])), {"R17"})


class ReversalBSecondStageTests(unittest.TestCase):
    def test_r15_mirror_prior60_median_excludes_current_and_prior_atr_freezes(self):
        for side in (-1, 1):
            market = r15_market(side)
            result = build_r15(market)
            self.assertEqual(list(result["signals"].index), [market["5m"].index[61]])
            signal = result["signals"].iloc[0]
            self.assertEqual(signal.side, side)
            self.assertEqual(signal.prior_volume_median, 30.5)
            self.assertEqual(signal.climax_volume, 61.)
            self.assertEqual(signal.frozen_atr, 1.)
            self.assertEqual(signal.min_stop_distance, .5)
            self.assertEqual(signal.arm_time, market["5m"].index[60])
            self.assertEqual(signal.atr_available_at, market["5m"].index[59])
            self.assertAlmostEqual(signal.stop, 104.1 if side == -1 else 95.9)
            self.assertEqual(signal.hold_minutes, 30)
            self.assertEqual(result["config"]["target_r"], 1.)

    def test_r15_true_range_includes_gap_from_previous_close(self):
        market = r15_market()
        five = market["5m"]
        five.loc[five.index[59], "atr14"] = 3.
        five.loc[five.index[60], ["open", "high", "low", "close"]] = [104., 107., 103., 103.5]
        five.loc[five.index[61], ["open", "high", "low", "close"]] = [103.6, 106., 102.8, 103.]
        signal = build_r15(market)["signals"].iloc[0]
        self.assertEqual(signal.climax_true_range, 7.)
        self.assertEqual(signal.frozen_atr, 3.)

    def test_r15_only_immediately_next_bar_can_confirm_and_equality_extreme_allowed(self):
        market = r15_market()
        five = market["5m"]
        five.loc[five.index[61], "high"] = 104.
        self.assertEqual(len(build_r15(market)["signals"]), 1)
        five.loc[five.index[61], ["open", "close"]] = [100.1, 100.]
        five.loc[five.index[62], ["open", "high", "low", "close"]] = [99.5, 103., 98.5, 99.]
        self.assertTrue(build_r15(market)["signals"].empty)

    def test_r15_zero_median_zero_range_warmup_loss_and_roll_block(self):
        for failure in ("zero_median", "zero_range", "warmup", "roll", "ineligible"):
            market = r15_market()
            five = market["5m"]
            if failure == "zero_median":
                five.loc[five.index[:60], "volume"] = 0.
            elif failure == "zero_range":
                five.loc[five.index[60], ["open", "high", "low", "close"]] = 100.
            elif failure == "warmup":
                five.loc[five.index[30]:, "segment"] = 2
                five.loc[five.index[30], "eligible"] = False
            elif failure == "roll":
                five.loc[five.index[61]:, "segment"] = 2
                five.loc[five.index[61]:, "instrument_id"] = 2
            else:
                five.loc[five.index[60], "eligible"] = False
            with self.subTest(failure=failure):
                self.assertTrue(build_r15(market)["signals"].empty)

    def test_r18_exact24_bar_morning_mirror_origin_er_and_atr_before0830(self):
        for side in (-1, 1):
            market = r18_market(side)
            result = build_r18(market)
            self.assertEqual(list(result["signals"].index), [market["5m"].index[25]])
            signal = result["signals"].iloc[0]
            self.assertEqual(signal.side, side)
            self.assertEqual(signal.frozen_atr, 1.)
            self.assertEqual(signal.atr_available_at, market["5m"].index[0])
            self.assertEqual(signal.morning_available_at, market["5m"].index[24])
            self.assertAlmostEqual(signal.morning_efficiency, 1.)
            self.assertAlmostEqual(signal.morning_open, 100.)
            self.assertAlmostEqual(signal.morning_close, 107.2 if side == -1 else 92.8)
            self.assertAlmostEqual(signal.stop, 107.5 if side == -1 else 92.5)
            self.assertEqual(signal.hold_minutes, 45)
            self.assertEqual(result["config"]["entry_start_minute"], 630)
            self.assertEqual(result["config"]["entry_end_minute"], 720)
            self.assertEqual(result["config"]["max_entries_per_ny_session"], 1)

    def test_r18_first_trigger1030_inclusive_uses_completed_morning(self):
        for side in (-1, 1):
            market = r18_market(side, early=True)
            signal = build_r18(market)["signals"].iloc[0]
            self.assertEqual(signal.signal_time, market["5m"].index[24])
            self.assertEqual(signal.arm_time, signal.signal_time)
            self.assertAlmostEqual(signal.morning_efficiency, .725)

    def test_r18_missing_ineligible_mixed_or_postfreeze_gap_invalidates_reference(self):
        for failure in ("missing", "ineligible", "mixed", "atr", "post_gap"):
            market = r18_market()
            five = market["5m"]
            if failure == "missing":
                market["5m"] = five.drop(five.index[12])
            elif failure == "ineligible":
                five.loc[five.index[12], "eligible"] = False
            elif failure == "mixed":
                five.loc[five.index[12], "instrument_id"] = 2
            elif failure == "atr":
                five.loc[five.index[0], "atr14"] = np.nan
            else:
                five.loc[five.index[25]:, "segment"] = 2
            with self.subTest(failure=failure):
                self.assertTrue(build_r18(market)["signals"].empty)

    def test_r18_low_efficiency_or_insufficient_expansion_is_not_faded(self):
        for failure in ("efficiency", "size"):
            market = r18_market()
            five = market["5m"]
            if failure == "size":
                five.loc[five.index[0], "atr14"] = 3.
            else:
                five.loc[five.index[12], ["open", "high", "low", "close"]] = [103.3, 103.5, 89.9, 90.]
            with self.subTest(failure=failure):
                self.assertTrue(build_r18(market)["signals"].empty)

    def test_second_stage_future_data_does_not_change_nonempty_earlier_intent(self):
        for builder, market in ((build_r15, r15_market()), (build_r18, r18_market(early=True))):
            before = builder(market)["signals"]
            self.assertFalse(before.empty)
            decision = before.index[0]
            market["5m"].loc[market["5m"].index > decision, ["open", "high", "low", "close", "volume", "atr14"]] = [300., 400., 200., 350., 1000., 1000.]
            after = builder(market)["signals"].loc[lambda values: values.index <= decision]
            pd.testing.assert_frame_equal(before.loc[lambda values: values.index <= decision], after, check_freq=False)


if __name__ == "__main__":
    unittest.main()
