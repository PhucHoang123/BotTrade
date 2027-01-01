"""Two standalone, frozen S08 changes: 1.5R target or 50% directional body."""
import unittest

import numpy as np
import pandas as pd

from candidate_b import build_s08
from s08_variants import build_s08_target15, build_s08_body, build_variants
from suite_engine import ExecutionData, run_candidate
from tests.test_s08_trend import squeeze
from tests.test_suite_causality import prepare


def body_market(side=1):
    market = squeeze(side)
    frame = market["15m"]
    if side == 1:
        frame.loc[frame.index[-1], ["open", "high", "low", "close"]] = [100., 103., 99., 102.]
    else:
        frame.loc[frame.index[-1], ["open", "high", "low", "close"]] = [100., 101., 97., 98.]
    return market


class S08StandaloneVariantTests(unittest.TestCase):
    def test_target_variant_preserves_all_signals_and_only_changes_target_setting(self):
        market = body_market()
        baseline = build_s08(market)
        target = build_s08_target15(market)
        pd.testing.assert_frame_equal(baseline["signals"], target["signals"])
        self.assertEqual(len(target["signals"]), 1)
        self.assertEqual(target["config"]["strategy_id"], "S08_R15")
        self.assertEqual(target["config"]["target_r"], 1.5)
        self.assertNotEqual(target["config"]["version"], baseline["config"]["version"])
        for key, value in baseline["config"].items():
            if key not in ("strategy_id", "version", "target_r"):
                self.assertEqual(target["config"][key], value, key)
        # One builder cannot mutate the original or the other standalone recipe.
        self.assertEqual(baseline["config"]["target_r"], 2.)
        self.assertEqual(build_s08_body(market)["config"]["target_r"], 2.)

    def test_actual_fill_target_1_5r_rounds_toward_entry_for_both_directions(self):
        for side, expected_entry, expected_stop, expected_target, expected_exit in (
                (1, 2000.1, 1997.8, 2003.5, 2003.4),
                (-1, 1999.9, 2002.2, 1996.5, 1996.6)):
            with self.subTest(side=side):
                market = body_market(side)
                market["15m"].loc[market["15m"].index[-1], "atr14"] = 2.3
                candidate = build_s08_target15(market)
                fill = candidate["signals"].index[0]
                index = pd.date_range(fill, periods=3, freq="min")
                native = pd.DataFrame({"open": 2000., "high": 2000.5, "low": 1999.5,
                                       "close": 2000., "volume": 10, "instrument_id": 1}, index=index)
                if side == 1:
                    native.loc[index[1], "high"] = 2004.
                else:
                    native.loc[index[1], "low"] = 1996.
                result = run_candidate(ExecutionData(native), candidate, mode="research")
                self.assertEqual(result["status"], "completed")
                trade = result["trades"][0]
                self.assertEqual(trade["exit_reason"], "target")
                self.assertEqual(trade["entry_time"], fill.isoformat())
                self.assertAlmostEqual(trade["entry_price"], expected_entry)
                self.assertAlmostEqual(trade["stop"], expected_stop)
                self.assertAlmostEqual(trade["initial_r"], 2.3)
                self.assertAlmostEqual(trade["target"], expected_target)
                self.assertAlmostEqual(trade["exit_price"], expected_exit)
                self.assertAlmostEqual(trade["net_dollars"], 31.)
                target_distance = (trade["target"]-trade["entry_price"])*side
                self.assertLessEqual(target_distance, 1.5*trade["initial_r"]+1e-8)
                self.assertGreater(target_distance, 1.5*trade["initial_r"]-.10000001)

    def test_body_threshold_is_inclusive_and_directionally_mirrored(self):
        for side in (1, -1):
            market = body_market(side)
            baseline = build_s08(market)
            accepted = build_s08_body(market)
            self.assertEqual(len(accepted["signals"]), 1)
            pd.testing.assert_frame_equal(accepted["signals"][baseline["signals"].columns], baseline["signals"])
            self.assertEqual(accepted["signals"].iloc[0].side, side)
            frame = market["15m"]
            # Shrink the directional body from2 to1.99 points within the4-point range.
            frame.loc[frame.index[-1], "open"] += .01*side
            self.assertEqual(len(build_s08(market)["signals"]), 1)
            self.assertTrue(build_s08_body(market)["signals"].empty)
            frame.loc[frame.index[-1], "open"] -= .02*side
            self.assertEqual(len(build_s08_body(market)["signals"]), 1)

    def test_opposed_body_cannot_pass_even_if_close_breaks_the_band(self):
        for side in (1, -1):
            market = body_market(side)
            frame = market["15m"]
            frame.loc[frame.index[-1], "open"] = 102.5 if side == 1 else 97.5
            self.assertEqual(len(build_s08(market)["signals"]), 1)
            self.assertTrue(build_s08_body(market)["signals"].empty)

    def test_nominal_half_body_at_realistic_tick_prices_accepts_both_mirrors(self):
        for side in (1, -1):
            with self.subTest(side=side):
                market = body_market(side)
                frame = market["15m"]
                if side == 1:
                    frame.loc[frame.index[0], ["close", "bb_upper"]] = [3000.1, 3000.1]
                    frame.loc[frame.index[-1], ["open", "high", "low", "close"]] = [3000.1, 3000.3, 3000.1, 3000.2]
                else:
                    frame.loc[frame.index[0], ["close", "bb_lower"]] = [3000.3, 3000.3]
                    frame.loc[frame.index[-1], ["open", "high", "low", "close"]] = [3000.3, 3000.3, 3000.1, 3000.2]
                self.assertEqual(len(build_s08(market)["signals"]), 1)
                self.assertEqual(len(build_s08_body(market)["signals"]), 1)
                # A0.495 body fraction on valid0.1 ticks remains below the gate.
                if side == 1:
                    frame.loc[frame.index[-1], ["open", "high", "low", "close"]] = [3000.1, 3020.1, 3000.1, 3010.0]
                else:
                    frame.loc[frame.index[0], ["close", "bb_lower"]] = [3020.1, 3020.1]
                    frame.loc[frame.index[-1], ["open", "high", "low", "close"]] = [3020.1, 3020.1, 3000.1, 3010.2]
                self.assertEqual(len(build_s08(market)["signals"]), 1)
                self.assertTrue(build_s08_body(market)["signals"].empty)

    def test_zero_range_ineligible_or_mixed_source_bar_is_rejected(self):
        market = body_market()
        frame = market["15m"]
        frame.loc[frame.index[-1], ["open", "high", "low", "close"]] = 102.
        self.assertEqual(len(build_s08(market)["signals"]), 1)
        self.assertTrue(build_s08_body(market)["signals"].empty)
        for change in ("ineligible", "mixed"):
            market = body_market()
            frame = market["15m"]
            frame.loc[frame.index[-1], "eligible"] = False
            if change == "mixed":
                frame.loc[frame.index[-1], "instrument_id"] = 0
            self.assertTrue(build_s08_body(market)["signals"].empty)
            self.assertTrue(build_s08_target15(market)["signals"].empty)

    def test_roll_or_gap_cannot_reuse_previous_squeeze_history(self):
        for rolled in (False, True):
            market = body_market()
            frame = market["15m"]
            frame["segment"] = [1, 2]
            if rolled:
                frame["instrument_id"] = [1, 2]
            self.assertTrue(build_s08_body(market)["signals"].empty)
            self.assertTrue(build_s08_target15(market)["signals"].empty)

    def test_invalid_ohlc_or_future_source_completion_cannot_pass_body_gate(self):
        market = body_market()
        frame = market["15m"]
        # Its apparent body fraction exceeds50%, but close lies above its high.
        frame.loc[frame.index[-1], "high"] = 101.5
        self.assertEqual(len(build_s08(market)["signals"]), 1)
        self.assertTrue(build_s08_body(market)["signals"].empty)
        market = body_market()
        frame = market["15m"]
        frame.loc[frame.index[-1], "available_at"] += pd.Timedelta(minutes=15)
        self.assertEqual(len(build_s08(market)["signals"]), 1)
        self.assertTrue(build_s08_body(market)["signals"].empty)

    def test_body_keeps_stop_2r_hold_caps_and_is_not_combined_with_target_variant(self):
        market = body_market()
        baseline = build_s08(market)
        body = build_s08_body(market)
        self.assertEqual(body["config"]["strategy_id"], "S08_BODY")
        for key, value in baseline["config"].items():
            if key not in ("strategy_id", "version"):
                self.assertEqual(body["config"][key], value, key)
        self.assertEqual(body["config"]["target_r"], 2.)
        self.assertEqual(body["signals"].iloc[0].hold_minutes, 180)
        self.assertEqual(body["signals"].iloc[0].stop_distance, 2.4)
        recipes = build_variants(market)
        self.assertEqual(set(recipes), {"S08_R15", "S08_BODY"})
        self.assertEqual(recipes["S08_R15"]["config"]["target_r"], 1.5)
        self.assertEqual(recipes["S08_BODY"]["config"]["target_r"], 2.)

    def test_native_rebuild_future_mutation_leaves_nonempty_earlier_variants_unchanged(self):
        index = pd.date_range("2024-10-25", "2024-10-30 23:59", freq="min", tz="UTC")
        decision = pd.Timestamp("2024-10-30 11:15", tz="UTC")
        close = np.where(index < pd.Timestamp("2024-10-28", tz="UTC"), 1990., 2000.)
        close[index >= decision-pd.Timedelta(minutes=1)] = 2003.
        opening = np.r_[close[0], close[:-1]]
        minute = pd.DataFrame({"open": opening, "high": np.maximum(opening, close)+.2,
                               "low": np.minimum(opening, close)-.2, "close": close,
                               "volume": 10, "instrument_id": 1}, index=index)
        original_market = prepare(minute)
        before = build_variants(original_market)
        self.assertIn(decision, build_s08(original_market)["signals"].index)
        changed = minute.copy()
        changed.loc[decision:, ["open", "high", "low", "close"]] = [3000., 3500., 2500., 3100.]
        changed.loc[decision:, "instrument_id"] = 2
        after = build_variants(prepare(changed))
        for sid in before:
            a = before[sid]["signals"].loc[lambda f: f.index <= decision]
            b = after[sid]["signals"].loc[lambda f: f.index <= decision]
            self.assertFalse(a.empty, sid+" causality fixture must not be empty")
            self.assertIn(decision, a.index)
            pd.testing.assert_frame_equal(a, b)


if __name__ == "__main__":
    unittest.main()
