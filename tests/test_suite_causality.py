"""Integrated OHLC aggregation/indicator/signal no-look-ahead regression."""
import unittest

import numpy as np
import pandas as pd

from candidate_a import build_candidates as build_a
from candidate_b import build_candidates as build_b
from suite_data import indicators, assign_segments, add_session_vwap, session_dates


def prepare(minute):
    market = {"minute": minute.copy()}
    for name, minutes in (("5m", 5), ("15m", 15), ("1h", 60)):
        grouped = minute.resample(f"{minutes}min", closed="left", label="left")
        f = grouped.agg({"open": "first", "high": "max", "low": "min", "close": "last",
                         "volume": "sum", "instrument_id": "first"})
        same = grouped.instrument_id.nunique().eq(1)
        f["instrument_id"] = f.instrument_id.where(same, 0)
        f["eligible"] = grouped.close.count().eq(minutes) & same
        f["bar_start"] = f.index
        f["bar_end"] = f.index+pd.Timedelta(minutes=minutes)
        f["available_at"] = f.bar_end
        f.index = pd.DatetimeIndex(f.available_at)
        f["segment"] = assign_segments(f)
        f = indicators(f)
        if name == "5m":
            f = add_session_vwap(f, minute)
        market[name] = f
    labels = session_dates(minute.index)
    grouped = minute.groupby(labels)
    daily = grouped.agg({"open": "first", "high": "max", "low": "min", "close": "last",
                         "volume": "sum", "instrument_id": "first"})
    starts = (daily.index-pd.Timedelta(days=1)+pd.Timedelta(hours=18)).tz_localize("America/New_York").tz_convert("UTC")
    ends = (daily.index+pd.Timedelta(hours=18)).tz_localize("America/New_York").tz_convert("UTC")
    same = grouped.instrument_id.nunique().eq(1)
    daily["instrument_id"] = daily.instrument_id.where(same, 0)
    daily["eligible"] = grouped.close.count().eq(1440) & same
    daily["bar_start"], daily["bar_end"], daily["available_at"] = starts, ends, ends
    daily.index = pd.DatetimeIndex(ends)
    daily["segment"] = assign_segments(daily)
    market["daily_session"] = daily
    return market


class SuiteCausalityTests(unittest.TestCase):
    def test_future_minutes_and_unfinished_hour_day_cannot_change_past_decisions(self):
        index = pd.date_range("2024-10-21", "2024-10-31 23:59", freq="min", tz="UTC")
        rng = np.random.default_rng(315)
        close = 2000+np.cumsum(rng.normal(0, .15, len(index)))+2*np.sin(np.arange(len(index))/100)
        opening = np.r_[close[0], close[:-1]]
        minute = pd.DataFrame({"open": opening, "high": np.maximum(opening, close)+.2,
                               "low": np.minimum(opening, close)-.2, "close": close,
                               "volume": 10, "instrument_id": 1}, index=index)
        cutoff = pd.Timestamp("2024-10-30 13:30", tz="UTC")
        before = prepare(minute)
        original = {**build_a(before), **build_b(before)}
        # Change the unfinished13:00--14:00 hour, unfinished session daily,
        # every subsequent minute, and the future contract identity.
        changed = minute.copy()
        changed.loc[cutoff:, ["open", "high", "low", "close"]] = [3000, 3500, 2500, 3100]
        changed.loc[cutoff:, "instrument_id"] = 2
        after = prepare(changed)
        modified = {**build_a(after), **build_b(after)}
        nonempty = 0
        for sid in original:
            with self.subTest(strategy=sid):
                a = original[sid]["signals"].loc[lambda f: f.index <= cutoff]
                b = modified[sid]["signals"].loc[lambda f: f.index <= cutoff]
                pd.testing.assert_frame_equal(a, b)
                nonempty += int(not a.empty)
                if "mean_exit" in original[sid]:
                    pd.testing.assert_frame_equal(
                        original[sid]["mean_exit"].loc[lambda f: f.index <= cutoff],
                        modified[sid]["mean_exit"].loc[lambda f: f.index <= cutoff])
        self.assertGreaterEqual(nonempty, 6, "Avoid a vacuous all-empty causality check")
        self.assertFalse(before["1h"].loc[pd.Timestamp("2024-10-30 14:00", tz="UTC")].equals(
            after["1h"].loc[pd.Timestamp("2024-10-30 14:00", tz="UTC")]))


if __name__ == "__main__":
    unittest.main()
