"""Deterministic S01-S06 rule/timing tests using synthetic data only."""
import unittest

import numpy as np
import pandas as pd

from candidate_a import build_candidates, hourly_bias, opening_range_levels, _rolling


def frame(index, minutes=5):
    data = pd.DataFrame(index=index)
    data["open"], data["high"], data["low"], data["close"] = 100., 101., 99., 100.
    data["volume"] = 10
    data["instrument_id"] = "MGCZ6"
    data["eligible"] = True
    data["segment"] = 0
    data["bar_start"] = index - pd.Timedelta(minutes=minutes)
    data["bar_end"] = index
    data["available_at"] = index
    data["ema20"], data["ema50"], data["ema50_lag5"] = 100., 100., 100.
    data["atr14"], data["vwap"], data["sigma"], data["observed_minutes"] = 2., 100., 1., 100
    return data


def market(five=None, fifteen=None, hourly=None, minute=None):
    if five is None:
        five = frame(pd.date_range("2026-10-05T12:00Z", periods=20, freq="5min"))
    if fifteen is None:
        fifteen = frame(pd.date_range("2026-10-05T06:00Z", periods=30, freq="15min"), 15)
    if hourly is None:
        hourly = frame(pd.date_range("2026-10-05T10:00Z", periods=5, freq="h"), 60)
    if minute is None:
        minute = frame(pd.date_range("2026-10-05T12:30Z", periods=15, freq="min"), 1)
        # Execution minute indices are bar-open times, not close times.
        minute = minute.drop(columns=["available_at", "bar_start", "bar_end"])
    return {"5m": five, "15m": fifteen, "1h": hourly, "minute": minute}


class CandidateATests(unittest.TestCase):
    def test_fast_rolling_matches_grouped_reference_across_uneven_segments(self):
        index = pd.date_range("2026-10-05T12:00Z", periods=24, freq="5min")
        data = frame(index)
        data["segment"] = np.repeat([2, 3, 9, 10, 15], [2, 7, 1, 8, 6])
        data["high"] = [101., 104., 105., np.nan, 102., 108., 107., 110.,
                        106., 150., 103., 107., 105., 109., 104., 111.,
                        102., 108., 105., 110., 107., np.nan, 101., 109.]
        for prior in (False, True):
            for method in ("min", "max"):
                for n in (1, 3, 5):
                    with self.subTest(prior=prior, method=method, n=n):
                        expected = data.groupby("segment", sort=False)["high"].transform(
                            lambda values: getattr((values.shift() if prior else values)
                                                   .rolling(n, min_periods=n), method)())
                        pd.testing.assert_series_equal(_rolling(data, "high", n, method, prior), expected)

    def test_range_crossing_uses_completed_range_and_next_boundary(self):
        data = market()
        five = data["5m"]
        t = pd.Timestamp("2026-10-05T12:50Z")
        five.loc[t, ["close", "high"]] = [102., 103.]
        signals = build_candidates(data)["S01"]["signals"]
        self.assertEqual(list(signals.index), [t])
        self.assertEqual(signals.loc[t, "stop"], 100.)
        self.assertEqual(signals.loc[t, "signal_time"], t)
        self.assertEqual(signals.loc[t, "source_available_at"], t)
        self.assertEqual(signals.loc[t, "side"], 1)

    def test_range_missing_minute_or_roll_invalidates_day(self):
        data = market()
        t = pd.Timestamp("2026-10-05T12:50Z")
        data["5m"].loc[t, ["close", "high"]] = [102., 103.]
        missing = dict(data, minute=data["minute"].drop(data["minute"].index[5]))
        self.assertTrue(build_candidates(missing)["S01"]["signals"].empty)
        rolled = data["minute"].copy()
        rolled.iloc[-1, rolled.columns.get_loc("instrument_id")] = "MGCG7"
        self.assertTrue(build_candidates(dict(data, minute=rolled))["S01"]["signals"].empty)

    def test_london_dst_mismatch_weeks_use_london_clock(self):
        # London has already changed clocks on Oct26; New York changes Nov2.
        for day, utc_start in [("2025-10-20", "07:00Z"), ("2025-10-27", "08:00Z")]:
            opens = pd.date_range(day + "T" + utc_start, periods=30, freq="min")
            minute = frame(opens, 1).drop(columns=["available_at", "bar_start", "bar_end"])
            five = frame(pd.date_range(opens[0], periods=9, freq="5min"))
            t = opens[0] + pd.Timedelta(minutes=35)
            five.loc[t, ["close", "high"]] = [102., 103.]
            result = build_candidates(market(five=five, minute=minute))["S02"]
            self.assertEqual(list(result["signals"].index), [t])
            self.assertEqual(t.tz_convert("Europe/London").strftime("%H:%M"), "08:35")

    def test_donchian_excludes_signal_bar_and_freezes_atr(self):
        data = market()
        fifteen = data["15m"]
        t = fifteen.index[21]
        fifteen.loc[t, ["high", "close", "atr14"]] = [104., 102., 3.]
        result = build_candidates(data)["S03"]
        self.assertEqual(list(result["signals"].index), [t])
        self.assertEqual(result["signals"].loc[t, "stop_distance"], 4.5)
        self.assertEqual(result["signals"].loc[t, "hold_minutes"], 180)
        altered = fifteen.copy()
        altered.loc[altered.index > t, ["close", "high", "low", "atr14"]] = [400., 500., 1., 100.]
        prior = build_candidates(dict(data, **{"15m": altered}))["S03"]["signals"]
        pd.testing.assert_frame_equal(prior.loc[prior.index <= t], result["signals"])

    def test_donchian_resets_at_signal_history_gap(self):
        data = market()
        fifteen = data["15m"]
        t = fifteen.index[21]
        fifteen.loc[t, ["high", "close"]] = [104., 102.]
        fifteen.loc[fifteen.index >= t, "segment"] = 1
        result = build_candidates(data)["S03"]
        self.assertTrue(result["signals"].empty)
        self.assertGreater(result["diagnostics"]["warmup_unavailable_bars"], 0)

    def test_hourly_bias_completed_only_latest_invalid_no_fallback(self):
        five = frame(pd.date_range("2026-10-05T12:05Z", periods=3, freq="5min"))
        hourly = frame(pd.DatetimeIndex(["2026-10-05T11:00Z", "2026-10-05T12:00Z", "2026-10-05T13:00Z"]), 60)
        hourly["close"], hourly["ema50"], hourly["ema50_lag5"] = 102., 101., 100.
        good, _ = hourly_bias(five, hourly)
        self.assertTrue(good.all())
        future = hourly.copy()
        future.loc[future.index[-1], ["close", "ema50", "ema50_lag5"]] = [1., 500., 1000.]
        pd.testing.assert_series_equal(hourly_bias(five, future)[0], good)
        for bad in ("eligible", "instrument_id"):
            changed = hourly.copy()
            changed.loc[changed.index[1], bad] = False if bad == "eligible" else "MGCG7"
            self.assertFalse(hourly_bias(five, changed)[0].any())
        self.assertFalse(hourly_bias(five, hourly.iloc[:1], max_age_minutes=30)[0].any())

    def test_missing_expected_hour_disables_bias_at_exact_boundary(self):
        five = frame(pd.DatetimeIndex(["2026-10-05T12:55Z", "2026-10-05T13:00Z"]))
        hourly = frame(pd.DatetimeIndex(["2026-10-05T12:00Z"]), 60)
        hourly["close"], hourly["ema50"], hourly["ema50_lag5"] = 102., 101., 100.
        long, _ = hourly_bias(five, hourly)
        self.assertEqual(long.tolist(), [True, False])

    def test_ema_pullback_stop_contains_signal_and_prior_two_bars(self):
        data = market()
        hourly = data["1h"]
        hourly["close"], hourly["ema50"], hourly["ema50_lag5"] = 102., 101., 100.
        five = data["5m"]
        five["ema20"] = 101.
        t = five.index[3]
        five.loc[t, ["close", "high", "low"]] = [102., 103., 100.5]
        five.loc[five.index[1], "low"] = 98.
        signals = build_candidates(data)["S04"]["signals"]
        self.assertEqual(list(signals.index), [t])
        self.assertAlmostEqual(signals.loc[t, "stop"], 97.9)

    def test_vwap_reclaim_current_sixtieth_minute_and_atr_distance(self):
        data = market()
        data["1h"]["close"], data["1h"]["ema50"], data["1h"]["ema50_lag5"] = 102., 101., 100.
        five = data["5m"]
        five["observed_minutes"] = np.arange(len(five)) * 5 + 45
        t = five.index[3]
        five.loc[t, ["close", "high", "atr14"]] = [101., 102., 1.7]
        signals = build_candidates(data)["S05"]["signals"]
        self.assertEqual(list(signals.index), [t])
        self.assertAlmostEqual(signals.loc[t, "stop_distance"], 1.7)
        five.loc[t, "observed_minutes"] = 59
        self.assertTrue(build_candidates(data)["S05"]["signals"].empty)

    def test_vwap_deviation_bounds_and_mean_exit(self):
        data = market()
        five = data["5m"]
        five.loc[five.index[2], ["close", "low"]] = [97.5, 97.]
        t = five.index[3]
        five.loc[t, ["close", "low"]] = [98.5, 98.]
        result = build_candidates(data)["S06"]
        self.assertEqual(list(result["signals"].index), [t])
        self.assertAlmostEqual(result["signals"].loc[t, "stop"], 96.9)
        self.assertFalse(result["mean_exit"].loc[t, "exit_long"])
        self.assertTrue(result["mean_exit"].loc[five.index[4], "exit_long"])
        five.loc[t, "close"] = 99.  # Exactly -1 is outside the prescribed zone.
        self.assertTrue(build_candidates(data)["S06"]["signals"].empty)

    def test_range_levels_do_not_leak_before_completion(self):
        data = market()
        levels, _ = opening_range_levels(data["minute"], data["5m"], 510, 15, "America/New_York")
        self.assertTrue(levels.loc[levels.index < pd.Timestamp("2026-10-05T12:45Z"), "range_high"].isna().all())

    def test_all_directional_mirrors_generate_shorts(self):
        data = market()
        data["5m"].loc[pd.Timestamp("2026-10-05T12:50Z"), ["close", "low"]] = [98., 97.]
        self.assertEqual(build_candidates(data)["S01"]["signals"].side.tolist(), [-1])
        data = market()
        data["15m"].loc[data["15m"].index[21], ["close", "low"]] = [98., 97.]
        self.assertEqual(build_candidates(data)["S03"]["signals"].side.tolist(), [-1])
        for sid in ("S04", "S05"):
            data = market()
            data["1h"]["close"], data["1h"]["ema50"], data["1h"]["ema50_lag5"] = 98., 99., 100.
            data["5m"]["ema20"] = 99.
            data["5m"].loc[data["5m"].index[3], ["close", "low", "high"]] = [98., 97., 100.]
            self.assertEqual(build_candidates(data)[sid]["signals"].side.tolist(), [-1])
        data = market()
        data["5m"].loc[data["5m"].index[2], ["close", "high"]] = [102.5, 103.]
        data["5m"].loc[data["5m"].index[3], ["close", "high"]] = [101.5, 102.]
        result = build_candidates(data)["S06"]
        self.assertEqual(result["signals"].side.tolist(), [-1])
        self.assertAlmostEqual(result["signals"].stop.iloc[0], 103.1)
        self.assertTrue(result["mean_exit"].exit_short.iloc[4])

    def test_unfinished_range_and_entry_window_end_are_not_tradeable(self):
        data = market(five=frame(pd.date_range("2026-10-05T12:30Z", periods=31, freq="5min")))
        data["5m"].loc[pd.Timestamp("2026-10-05T15:00Z"), ["close", "high"]] = [102., 103.]
        self.assertTrue(build_candidates(data)["S01"]["signals"].empty)
        data = market()
        data["5m"].loc[data["5m"].index[2], ["close", "low"]] = [97.5, 97.]
        data["5m"].loc[data["5m"].index[3], ["close", "low", "sigma"]] = [98.5, 98., 0.]
        self.assertTrue(build_candidates(data)["S06"]["signals"].empty)


if __name__ == "__main__":
    unittest.main()
