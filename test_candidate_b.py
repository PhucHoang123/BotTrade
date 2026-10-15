"""Deterministic signal timing, context barriers and state tests for S07--S12."""
import unittest

import numpy as np
import pandas as pd

from candidate_b import (build_s07, build_s08, build_s09, build_s10,
                         build_s11, build_s12, _session_start)


def bars(times, minutes=5):
    index = pd.DatetimeIndex(pd.to_datetime(times, utc=True))
    result = pd.DataFrame(index=index)
    for key, value in {"open": 100., "high": 101., "low": 99., "close": 100.,
                       "volume": 20., "instrument_id": 1, "eligible": True,
                       "segment": 1, "ema20": 100., "ema50": 99.,
                       "ema50_lag5": 98., "atr14": 1., "rsi2": 50.,
                       "sma20": 100., "bb_upper": 103., "bb_lower": 97.,
                       "bb_width": .06, "bb_q20": .06}.items():
        result[key] = value
    result["bar_start"] = index-pd.Timedelta(minutes=minutes)
    result["bar_end"] = index
    result["available_at"] = index
    return result


def sessions(dates, ranges=None):
    index = pd.DatetimeIndex(pd.to_datetime([str(x)+" 18:00" for x in dates])).tz_localize("America/New_York").tz_convert("UTC")
    result = bars(index, minutes=1440)
    result["low"] = 90.
    result["high"] = 101. if ranges is None else 90+np.asarray(ranges, dtype=float)
    result["bar_start"] = index-pd.Timedelta(days=1)
    return result


class CandidateBTests(unittest.TestCase):
    def test_bb_reentry_compares_each_close_with_its_own_band_and_mirrors(self):
        f = bars(["2024-10-30 11:00", "2024-10-30 11:05", "2024-10-30 11:10"])
        f.iloc[0, f.columns.get_loc("close")] = 96
        f.iloc[0, f.columns.get_loc("low")] = 95
        f.iloc[1, f.columns.get_loc("close")] = 98
        f.iloc[1, f.columns.get_loc("bb_lower")] = 95
        f.iloc[2, f.columns.get_loc("close")] = 100
        result = build_s07({"5m": f})
        self.assertEqual(list(result["signals"].index), [f.index[1]])
        self.assertEqual(result["signals"].iloc[0].side, 1)
        self.assertAlmostEqual(result["signals"].iloc[0].stop, 94.9)
        self.assertTrue(result["mean_exit"].loc[f.index[2], "exit_long"])
        mirrored = f.copy()
        mirrored["close"] = 200-f.close
        mirrored["low"], mirrored["high"] = 200-f.high, 200-f.low
        mirrored["bb_lower"], mirrored["bb_upper"] = 200-f.bb_upper, 200-f.bb_lower
        opposite = build_s07({"5m": mirrored})["signals"]
        self.assertEqual(list(opposite.index), [f.index[1]])
        self.assertEqual(opposite.iloc[0].side, -1)
        self.assertAlmostEqual(opposite.iloc[0].stop, 105.1)

    def test_bb_does_not_reuse_previous_segment(self):
        f = bars(["2024-10-30 11:00", "2024-10-30 11:05"])
        f["close"] = [96., 98.]
        f["segment"] = [1, 2]
        self.assertTrue(build_s07({"5m": f})["signals"].empty)

    def test_squeeze_uses_prior_band_and_prior_excluding_quantile(self):
        f = bars(["2024-10-30 11:00", "2024-10-30 11:15"], 15)
        f["close"] = [100, 102]
        f["bb_upper"] = [101, 200]
        f["bb_width"] = [.10, .20]
        f["bb_q20"] = [.10, .01]
        result = build_s08({"15m": f})["signals"]
        self.assertEqual(list(result.index), [f.index[1]])
        self.assertAlmostEqual(result.iloc[0].stop_distance, 1)
        # The current q20 cannot retroactively qualify the previous squeeze.
        f["bb_q20"] = [.05, .5]
        self.assertTrue(build_s08({"15m": f})["signals"].empty)

    def test_squeeze_requires_full_quantile_warmup_and_expansion(self):
        f = bars(["2024-10-30 11:00", "2024-10-30 11:15"], 15)
        f["close"] = [100, 104]
        f["bb_q20"] = [np.nan, 1]
        self.assertTrue(build_s08({"15m": f})["signals"].empty)
        f["bb_q20"] = 1
        # Width is unchanged, so crossing alone is insufficient.
        self.assertTrue(build_s08({"15m": f})["signals"].empty)

    def test_previous_session_latest_invalid_is_barrier_not_fallback(self):
        f = bars(["2024-10-31 11:00", "2024-10-31 11:05"])
        f["close"] = [100, 102]
        daily = sessions(["2024-10-29", "2024-10-30"])
        daily.iloc[-1, daily.columns.get_loc("eligible")] = False
        self.assertTrue(build_s09({"5m": f, "daily_session": daily})["signals"].empty)
        daily["eligible"] = True
        self.assertEqual(len(build_s09({"5m": f, "daily_session": daily})["signals"]), 1)
        daily.iloc[-1, daily.columns.get_loc("instrument_id")] = 2
        self.assertTrue(build_s09({"5m": f, "daily_session": daily})["signals"].empty)

    def test_previous_session_weekend_reference_permitted_but_future_blocked(self):
        f = bars(["2024-11-04 12:00", "2024-11-04 12:05"])
        f["close"] = [100, 102]
        daily = sessions(["2024-11-01", "2024-11-04"])
        # Monday session record is unavailable until Monday evening.
        daily.iloc[-1, daily.columns.get_loc("high")] = 1000
        self.assertEqual(len(build_s09({"5m": f, "daily_session": daily})["signals"]), 1)

    def test_sweep_both_boundaries_rejected(self):
        f = bars(["2024-10-31 11:00"])
        f["open"], f["close"], f["low"], f["high"] = 99, 100, 89.8, 101.2
        daily = sessions(["2024-10-30"])
        self.assertTrue(build_s10({"5m": f, "daily_session": daily})["signals"].empty)
        f["high"] = 100.5
        signal = build_s10({"5m": f, "daily_session": daily})["signals"]
        self.assertEqual(len(signal), 1)
        self.assertAlmostEqual(signal.iloc[0].stop, 89.7)

    def test_nr7_strict_ties_latest_seven_and_own_session_excluded(self):
        dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2024-10-21", periods=8)]
        daily = sessions(dates, [9, 8, 7, 6, 5, 4, 3, 100])
        f = bars(["2024-10-30 11:00", "2024-10-30 11:05"])
        f["close"] = [92, 94]
        signal = build_s11({"5m": f, "daily_session": daily})["signals"]
        self.assertEqual(len(signal), 1)
        self.assertAlmostEqual(signal.iloc[0].stop, 91.5)
        # The unfinished current session is never part of qualification.
        daily.iloc[-1, daily.columns.get_loc("high")] = 90.01
        pd.testing.assert_frame_equal(signal, build_s11({"5m": f, "daily_session": daily})["signals"])
        # Tie against any of the six earlier sessions fails strict NR7.
        daily.iloc[-3, daily.columns.get_loc("high")] = 93
        self.assertTrue(build_s11({"5m": f, "daily_session": daily})["signals"].empty)

    def test_nr7_does_not_skip_invalid_or_different_contract_session(self):
        dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2024-10-18", periods=8)]
        daily = sessions(dates, [10, 9, 8, 7, 6, 5, 4, 3])
        f = bars(["2024-10-31 11:00", "2024-10-31 11:05"])
        f["close"] = [92, 94]
        daily.iloc[-4, daily.columns.get_loc("eligible")] = False
        self.assertTrue(build_s11({"5m": f, "daily_session": daily})["signals"].empty)
        daily["eligible"] = True
        daily.iloc[-4, daily.columns.get_loc("instrument_id")] = 2
        self.assertTrue(build_s11({"5m": f, "daily_session": daily})["signals"].empty)

    def test_nr7_absent_weekday_record_cannot_select_older_session(self):
        dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2024-10-21", periods=8)]
        daily = sessions(dates, [10, 9, 8, 7, 6, 5, 4, 3])
        f = bars(["2024-10-31 11:00", "2024-10-31 11:05"])
        f["close"] = [92, 94]
        self.assertEqual(len(build_s11({"5m": f, "daily_session": daily})["signals"]), 1)
        daily = daily.drop(daily.index[2])  # Entire Wednesday missing.
        self.assertTrue(build_s11({"5m": f, "daily_session": daily})["signals"].empty)

    def _rsi_market(self, values, short=False):
        f = bars(pd.date_range("2024-10-30 11:00", periods=len(values), freq="5min", tz="UTC"))
        f["rsi2"] = values
        f["low"] = np.arange(len(f))+90
        f["high"] = np.arange(len(f))+110
        hour = bars(["2024-10-30 11:00", "2024-10-30 12:00"], 60)
        if short:
            hour["close"], hour["ema50"], hour["ema50_lag5"] = 98, 99, 100
        return {"5m": f, "1h": hour}

    def test_rsi_three_next_bars_expiry_and_short_mirror(self):
        m = self._rsi_market([5, 10, 15, 21, 25])
        signal = build_s12(m)["signals"]
        self.assertEqual(list(signal.index), [m["5m"].index[3]])
        self.assertAlmostEqual(signal.iloc[0].stop, 89.9)
        m = self._rsi_market([5, 10, 15, 19, 21])
        self.assertTrue(build_s12(m)["signals"].empty)
        m = self._rsi_market([95, 90, 85, 79, 75], short=True)
        signal = build_s12(m)["signals"]
        self.assertEqual(list(signal.index), [m["5m"].index[3]])
        self.assertEqual(signal.iloc[0].side, -1)
        self.assertAlmostEqual(signal.iloc[0].stop, 113.1)

    def test_rsi_consumes_once_resets_gap_and_invalid_latest_hour(self):
        m = self._rsi_market([5, 21, 19, 21])
        self.assertEqual(len(build_s12(m)["signals"]), 1)
        m["5m"]["segment"] = [1, 2, 2, 2]
        self.assertTrue(build_s12(m)["signals"].empty)
        m = self._rsi_market([5, 21])
        m["1h"].iloc[0, m["1h"].columns.get_loc("eligible")] = False
        self.assertTrue(build_s12(m)["signals"].empty)

    def test_unfinished_hour_changes_cannot_change_earlier_rsi_signals(self):
        m = self._rsi_market([5, 21])
        before = build_s12(m)["signals"]
        m["1h"].loc[m["1h"].index[-1], ["close", "ema50", "ema50_lag5"]] = [1, 2, 3]
        pd.testing.assert_frame_equal(before, build_s12(m)["signals"])
        self.assertEqual(before.iloc[0].signal_time, m["5m"].index[1])
        self.assertEqual(before.iloc[0].source_available_at, m["5m"].index[1])

    def test_missing_next_hour_cannot_carry_bias_at_exact_hour_age(self):
        f = bars(["2024-10-30 11:55", "2024-10-30 12:00"])
        f["rsi2"] = [5, 21]
        hour = bars(["2024-10-30 11:00"], 60)
        self.assertTrue(build_s12({"5m": f, "1h": hour})["signals"].empty)

    def test_session_reset_uses_local_18_even_dst_transition(self):
        values = pd.DatetimeIndex(pd.to_datetime(["2024-03-10 23:00", "2024-11-03 23:00"], utc=True))
        starts = _session_start(values)
        self.assertEqual(starts.iloc[0], pd.Timestamp("2024-03-10 22:00", tz="UTC"))
        self.assertEqual(starts.iloc[1], pd.Timestamp("2024-11-03 23:00", tz="UTC"))


if __name__ == "__main__":
    unittest.main()
