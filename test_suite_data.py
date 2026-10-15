"""Deterministic data/indicator and availability checks for candidate research."""
import unittest

import numpy as np
import pandas as pd

from suite_data import (add_session_vwap, assign_segments, daily_eligibility,
                        indicators, known_closed_gap, regular_market_open,
                        seeded_average, session_dates)


def frame(values, start="2024-01-02T12:00:00Z", minutes=5):
    index = pd.date_range(start, periods=len(values), freq=f"{minutes}min")
    values = np.array(values, dtype=float)
    result = pd.DataFrame(dict(bar_start=index, bar_end=index + pd.Timedelta(minutes=minutes),
        available_at=index + pd.Timedelta(minutes=minutes), open=values, high=values+1,
        low=values-1, close=values, volume=1, instrument_id=100, eligible=True),
        index=index + pd.Timedelta(minutes=minutes))
    result["segment"] = assign_segments(result)
    return result


class SuiteDataTests(unittest.TestCase):
    def test_sma_seed_ema_and_wilder(self):
        values = np.arange(1., 7.)
        segments = np.ones(6, dtype=int)
        ema = seeded_average(values, segments, 3, .5)
        self.assertTrue(np.isnan(ema[:2]).all())
        np.testing.assert_allclose(ema[2:], [2, 3, 4, 5])
        wilder = seeded_average(values, segments, 3, 1/3)
        self.assertAlmostEqual(wilder[3], 8/3)
        reset = seeded_average(values, np.array([1, 1, 1, 2, 2, 2]), 3, .5)
        self.assertTrue(np.isnan(reset[3:5]).all())
        self.assertEqual(reset[5], 5)

    def test_atr_true_range_seed_and_wilder(self):
        f = frame([100] * 13 + [110, 112])
        out = indicators(f)
        self.assertTrue(np.isnan(out.atr14.iloc[:13]).all())
        # First 13 ranges are2; gap up gives11, then high-prevclose=3.
        self.assertAlmostEqual(out.atr14.iloc[13], (13*2+11)/14)
        self.assertAlmostEqual(out.atr14.iloc[14], (((13*2+11)/14)*13+3)/14)

    def test_rsi_zero_and_direction_edges(self):
        for values, expected in (([100]*6, 50), (list(range(100, 106)), 100), (list(range(106, 100, -1)), 0)):
            out = indicators(frame(values))
            self.assertTrue(np.isnan(out.rsi2.iloc[:2]).all())
            self.assertTrue((out.rsi2.iloc[2:] == expected).all())
        out = indicators(frame([100, 102, 101, 103]))
        self.assertAlmostEqual(out.rsi2.iloc[2], 100-100/(1+1/.5))
        self.assertAlmostEqual(out.rsi2.iloc[3], 100-100/(1+1.5/.25))

    def test_population_bb_and_excluded_current_percentile(self):
        out = indicators(frame(np.arange(100., 235.)))
        self.assertAlmostEqual(out.sma20.iloc[19], 109.5)
        self.assertAlmostEqual(out.bb_upper.iloc[19], 109.5+2*np.std(np.arange(100., 120.), ddof=0))
        self.assertTrue(np.isnan(out.bb_q20.iloc[118]))
        self.assertAlmostEqual(out.bb_q20.iloc[119], np.quantile(out.bb_width.iloc[19:119], .2, method="linear"))
        changed = frame(np.arange(100., 235.))
        changed.iloc[119, changed.columns.get_loc("close")] = 10000
        changed = indicators(changed)
        self.assertEqual(out.bb_q20.iloc[119], changed.bb_q20.iloc[119])

    def test_regular_closure_history_and_dst_weekend(self):
        # US spring DST changes on Sunday: Fri17EST->Sun18EDT is48h.
        self.assertTrue(known_closed_gap(pd.Timestamp("2024-03-08T22:00Z"), pd.Timestamp("2024-03-10T22:00Z")))
        self.assertFalse(known_closed_gap(pd.Timestamp("2024-03-08T21:59Z"), pd.Timestamp("2024-03-10T22:00Z")))
        self.assertTrue(known_closed_gap(pd.Timestamp("2024-03-11T21:00Z"), pd.Timestamp("2024-03-11T22:00Z")))
        self.assertFalse(known_closed_gap(pd.Timestamp("2024-03-11T21:00Z"), pd.Timestamp("2024-03-11T22:01Z")))
        f = frame([100, 100])
        f["bar_start"] = pd.to_datetime(["2024-03-08T21:00Z", "2024-03-10T22:00Z"], utc=True)
        f["bar_end"] = f.bar_start + pd.Timedelta(hours=1)
        seg = assign_segments(f)
        self.assertEqual(seg.iloc[0], seg.iloc[1])

    def test_gap_invalid_and_roll_reset(self):
        f = frame([100] * 8)
        f.loc[f.index[2], "eligible"] = False
        f.loc[f.index[5]:, "instrument_id"] = 200
        f.loc[f.index[7], "bar_start"] += pd.Timedelta(minutes=5)
        seg = assign_segments(f)
        self.assertNotEqual(seg.iloc[1], seg.iloc[2])
        self.assertNotEqual(seg.iloc[2], seg.iloc[3])
        self.assertNotEqual(seg.iloc[4], seg.iloc[5])
        self.assertEqual(seg.iloc[5], seg.iloc[6])
        self.assertNotEqual(seg.iloc[6], seg.iloc[7])

    def test_indicator_prefix_is_unchanged_by_future_prices(self):
        f = frame(np.arange(100., 250.))
        earlier = indicators(f.iloc[:120])
        f.loc[f.index[120]:, ["open", "high", "low", "close"]] *= 20
        all_rows = indicators(f)
        columns = ["ema20", "ema50", "ema50_lag5", "atr14", "rsi2", "sma20", "bb_upper", "bb_lower", "bb_width", "bb_q20"]
        pd.testing.assert_frame_equal(earlier[columns], all_rows.iloc[:120][columns])

    def test_daily_regular_open_coverage_and_missing_minute(self):
        start = pd.Timestamp("2024-01-01T23:00Z")  # Monday18NY.
        end = pd.Timestamp("2024-01-02T23:00Z")
        slots = pd.date_range(start, end, freq="min", inclusive="left")
        slots = slots[regular_market_open(slots)]
        self.assertEqual(len(slots), 1380)
        minute = pd.DataFrame(dict(open=100., high=101., low=99., close=100., volume=1, instrument_id=100), index=slots)
        day = frame([100.])
        day["bar_start"], day["bar_end"] = start, end
        checked = daily_eligibility(day, minute)
        self.assertTrue(checked.eligible.iloc[0])
        self.assertEqual(checked.unobserved_open_minutes.iloc[0], 0)
        checked = daily_eligibility(day, minute.iloc[1:])
        self.assertFalse(checked.eligible.iloc[0])
        self.assertEqual(checked.unobserved_open_minutes.iloc[0], 1)

    def test_session_label_and_vwap_reset_on_roll(self):
        stamps = pd.to_datetime(["2024-01-02T22:59Z", "2024-01-02T23:00Z", "2024-01-02T23:01Z", "2024-01-02T23:02Z"], utc=True)
        self.assertEqual(list(session_dates(stamps).strftime("%Y-%m-%d")), ["2024-01-02", "2024-01-03", "2024-01-03", "2024-01-03"])
        minute = pd.DataFrame(dict(open=[10.,20.,30.,50.], high=[10.,20.,30.,50.], low=[10.,20.,30.,50.], close=[10.,20.,30.,50.], volume=[1,1,3,2], instrument_id=[1,1,1,2]), index=stamps)
        five = frame([10.,20.,30.,50.])
        five.index = stamps + pd.Timedelta(minutes=1)
        five["bar_start"] = stamps
        five["instrument_id"] = [1,1,1,2]
        out = add_session_vwap(five, minute)
        np.testing.assert_allclose(out.vwap, [10,20,27.5,50])
        np.testing.assert_allclose(out.observed_minutes, [1,1,2,1])
        self.assertAlmostEqual(out.sigma.iloc[2], np.sqrt(18.75))

    def test_invalid_latest_row_is_retained_for_backward_join(self):
        f = frame([100.,101.,102.])
        f.iloc[1, f.columns.get_loc("eligible")] = False
        decision = f.index[1] + pd.Timedelta(minutes=1)
        latest = f.loc[:decision].iloc[-1]
        self.assertFalse(latest.eligible)

    def test_vwap_future_minutes_cannot_change_earlier_snapshots(self):
        stamps = pd.date_range("2024-01-02T23:00Z", periods=10, freq="min")
        minute = pd.DataFrame(dict(open=100., high=100., low=100., close=100., volume=1, instrument_id=100), index=stamps)
        five = frame([100.,100.], start="2024-01-02T23:00Z")
        before = add_session_vwap(five, minute)
        minute.loc[stamps[5]:, ["high", "low", "close"]] = 5000.
        after = add_session_vwap(five, minute)
        self.assertEqual(before.vwap.iloc[0], after.vwap.iloc[0])
        self.assertNotEqual(before.vwap.iloc[1], after.vwap.iloc[1])
        self.assertFalse(before.vwap_coverage_uncertain.iloc[0])
        incomplete = add_session_vwap(five, minute.iloc[1:])
        self.assertTrue(incomplete.vwap_coverage_uncertain.iloc[0])


if __name__ == "__main__":
    unittest.main()
