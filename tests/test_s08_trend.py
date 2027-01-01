"""Independent completed-hour, frozen-baseline and causal S08_H1 checks."""
import unittest

import numpy as np
import pandas as pd

from candidate_b import build_s08
from s08_trend import build_s08_hourly
from tests.test_candidate_b import bars
from tests.test_suite_causality import prepare


def squeeze(side=1, clock="2024-10-30 11:15"):
    decision = pd.Timestamp(clock, tz="UTC")
    fifteen = bars([decision-pd.Timedelta(minutes=15), decision], 15)
    fifteen["close"] = [100., 102. if side == 1 else 98.]
    fifteen["bb_upper"] = [101., 200.]
    fifteen["bb_lower"] = [99., 1.]
    fifteen["bb_width"] = [.10, .20]
    fifteen["bb_q20"] = [.10, .01]
    fifteen["atr14"] = [1.25, 2.4]
    latest = decision.floor("h")
    hourly = bars([latest-pd.Timedelta(hours=1), latest, latest+pd.Timedelta(hours=1)], 60)
    if side == -1:
        hourly["close"], hourly["ema50"], hourly["ema50_lag5"] = 98., 99., 100.
    return {"15m": fifteen, "1h": hourly}


class S08HourlyTrendTests(unittest.TestCase):
    def test_aligned_long_and_short_preserve_every_original_signal_field(self):
        for side in (1, -1):
            with self.subTest(side=side):
                market = squeeze(side)
                baseline = build_s08(market)
                variant = build_s08_hourly(market)
                self.assertEqual(len(baseline["signals"]), 1)
                self.assertEqual(len(variant["signals"]), 1)
                pd.testing.assert_frame_equal(variant["signals"][baseline["signals"].columns], baseline["signals"])
                row = variant["signals"].iloc[0]
                self.assertEqual(row.side, side)
                self.assertEqual(row.hourly_available_at, pd.Timestamp("2024-10-30 11:00", tz="UTC"))
                self.assertLessEqual(row.hourly_available_at, row.signal_time)
                self.assertEqual(row.hourly_instrument_id, row.instrument_id)

    def test_exact_hour_completion_uses_newly_completed_hour(self):
        market = squeeze(clock="2024-10-30 11:00")
        hour = market["1h"]
        # Old10:00 hour is bullish; just-completed11:00 hour is bearish.
        hour.loc[pd.Timestamp("2024-10-30 11:00", tz="UTC"), ["close", "ema50", "ema50_lag5"]] = [98., 99., 100.]
        self.assertEqual(len(build_s08(market)["signals"]), 1)
        self.assertTrue(build_s08_hourly(market)["signals"].empty)
        hour.loc[pd.Timestamp("2024-10-30 11:00", tz="UTC"), ["close", "ema50", "ema50_lag5"]] = [100., 99., 98.]
        accepted = build_s08_hourly(market)["signals"]
        self.assertEqual(len(accepted), 1)
        self.assertEqual(accepted.iloc[0].hourly_available_at, accepted.index[0])

    def test_flat_opposed_and_equal_slope_do_not_qualify(self):
        for values in ([99., 99., 98.], [100., 99., 99.], [98., 99., 100.]):
            with self.subTest(values=values):
                market = squeeze()
                market["1h"].loc[:, ["close", "ema50", "ema50_lag5"]] = values
                result = build_s08_hourly(market)
                self.assertTrue(result["signals"].empty)
                self.assertEqual(result["diagnostics"]["rejected_opposed"], 1)
        market = squeeze(-1)
        market["1h"].loc[:, ["close", "ema50", "ema50_lag5"]] = [100., 99., 98.]
        self.assertTrue(build_s08_hourly(market)["signals"].empty)

    def test_latest_invalid_contract_or_warmup_is_barrier_not_fallback(self):
        changes = {"eligible": False, "instrument_id": 2, "ema50": np.nan,
                   "ema50_lag5": np.nan, "close": np.inf}
        for column, value in changes.items():
            with self.subTest(column=column):
                market = squeeze()
                market["1h"].loc[pd.Timestamp("2024-10-30 11:00", tz="UTC"), column] = value
                result = build_s08_hourly(market)
                self.assertTrue(result["signals"].empty)
                self.assertEqual(result["diagnostics"]["trend_unavailable"], 1)
                self.assertEqual(result["diagnostics"]["rejected_opposed"], 0)

    def test_missing_latest_hour_is_stale_at_exact_sixty_minutes(self):
        market = squeeze(clock="2024-10-30 12:00")
        market["1h"] = market["1h"].loc[market["1h"].index < pd.Timestamp("2024-10-30 12:00", tz="UTC")]
        result = build_s08_hourly(market)
        self.assertTrue(result["signals"].empty)
        self.assertEqual(result["diagnostics"]["trend_unavailable"], 1)
        still_fresh = squeeze(clock="2024-10-30 11:45")
        self.assertEqual(len(build_s08_hourly(still_fresh)["signals"]), 1)

    def test_future_unfinished_hour_cannot_supply_or_change_bias(self):
        market = squeeze()
        baseline = build_s08_hourly(market)["signals"]
        future = pd.Timestamp("2024-10-30 12:00", tz="UTC")
        market["1h"].loc[future, ["close", "ema50", "ema50_lag5"]] = [1., 2., 3.]
        pd.testing.assert_frame_equal(baseline, build_s08_hourly(market)["signals"])
        market["1h"] = market["1h"].loc[market["1h"].index == future]
        self.assertTrue(build_s08_hourly(market)["signals"].empty)

    def test_stop_atr_2r_hold_caps_and_original_config_remain_frozen(self):
        market = squeeze()
        original = build_s08(market)
        snapshot = original["signals"].copy(deep=True)
        config_snapshot = dict(original["config"])
        result = build_s08_hourly(market)
        config = result["config"]
        self.assertEqual(config["strategy_id"], "S08_H1")
        self.assertEqual(config["version"], "hourly-trend-v1")
        self.assertEqual(config["parent_strategy"], "S08")
        for key in ("parameters", "signal_timeframe", "hold_minutes", "one_per_direction",
                    "entry_timezone", "entry_start_minute", "entry_end_minute", "target_r",
                    "max_filled_entries_per_session"):
            self.assertEqual(config[key], original["config"][key])
        self.assertEqual(result["signals"].iloc[0].stop_distance, 2.4)
        self.assertTrue(pd.isna(result["signals"].iloc[0].stop))
        self.assertEqual(result["signals"].iloc[0].hold_minutes, 180)
        self.assertEqual(config["target_r"], 2.)
        self.assertEqual(config["max_filled_entries_per_session"], 2)
        pd.testing.assert_frame_equal(original["signals"], snapshot)
        self.assertEqual(original["config"], config_snapshot)

    def test_rebuilt_unfinished_hour_and_future_minutes_do_not_change_decisions(self):
        # A low flat prehistory followed by a higher flat plateau leaves a
        # causally rising EMA50. Its zero-width squeeze then breaks at11:15.
        index = pd.date_range("2024-10-25", "2024-10-30 23:59", freq="min", tz="UTC")
        decision = pd.Timestamp("2024-10-30 11:15", tz="UTC")
        close = np.where(index < pd.Timestamp("2024-10-28", tz="UTC"), 1990., 2000.)
        close[index >= decision-pd.Timedelta(minutes=1)] = 2003.
        opening = np.r_[close[0], close[:-1]]
        minute = pd.DataFrame({"open": opening, "high": np.maximum(opening, close)+.2,
                               "low": np.minimum(opening, close)-.2, "close": close,
                               "volume": 10, "instrument_id": 1}, index=index)
        before_market = prepare(minute)
        baseline = build_s08(before_market)["signals"].loc[lambda f: f.index <= decision]
        before = build_s08_hourly(before_market)["signals"].loc[lambda f: f.index <= decision]
        self.assertFalse(baseline.empty, "The integration test must exercise a real baseline signal")
        self.assertFalse(before.empty, "The integration test must exercise an accepted filtered signal")
        self.assertIn(decision, before.index)
        changed = minute.copy()
        changed.loc[decision:, ["open", "high", "low", "close"]] = [3000., 3500., 2500., 3100.]
        changed.loc[decision:, "instrument_id"] = 2
        after_market = prepare(changed)
        after = build_s08_hourly(after_market)["signals"].loc[lambda f: f.index <= decision]
        pd.testing.assert_frame_equal(before, after)
        future_hour = pd.Timestamp("2024-10-30 12:00", tz="UTC")
        self.assertNotEqual(before_market["1h"].loc[future_hour, "close"],
                            after_market["1h"].loc[future_hour, "close"])


if __name__ == "__main__":
    unittest.main()
