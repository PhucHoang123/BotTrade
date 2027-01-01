from __future__ import annotations

import unittest

import pandas as pd

from experiments.confluence_flexible_strategy_2026 import (
    _fib_overlap, _level_events, _range_context,
)


class FlexibleConfluenceTests(unittest.TestCase):
    def test_breakout_then_retest_is_continuation_not_same_bar(self):
        index = pd.date_range("2026-01-05T14:00:00Z", periods=4, freq="5min")
        five = pd.DataFrame({
            "close": [99.8, 100.3, 100.4, 100.2],
            "low": [99.5, 99.7, 100.2, 99.95],
            "high": [100.0, 100.5, 100.6, 100.4],
            "atr14": 1.0, "segment": 1,
        }, index=index)
        aligned = pd.DataFrame({"high": 100.0, "low": 95.0}, index=index)
        events = _level_events(five, aligned)
        self.assertFalse(events["continuation_long"].iloc[1])
        self.assertTrue(events["continuation_long"].iloc[3])

    def test_fib_accepts_fifty_to_seventy_eight_six_zone(self):
        index = pd.DatetimeIndex(["2026-01-05T14:00:00Z"])
        five = pd.DataFrame({
            "low": [45.0], "high": [48.0], "close": [47.0], "atr14": [2.0],
        }, index=index)
        aligned = pd.DataFrame({"low": [0.0], "high": [100.0]}, index=index)
        long, short = _fib_overlap(five, aligned)
        self.assertTrue(long.iloc[0])
        self.assertFalse(short.iloc[0])

    def test_asia_range_is_published_only_after_range_end(self):
        index = pd.date_range("2026-01-05T23:05:00Z", periods=73, freq="5min")
        bar_start = index - pd.Timedelta(minutes=5)
        five = pd.DataFrame({
            "bar_start": bar_start, "high": range(100, 173),
            "low": range(99, 172), "eligible": True,
            "instrument_id": 7,
        }, index=index)
        context = _range_context(
            five, "America/New_York", 1080, 180, 72, "asia"
        )
        self.assertEqual(len(context), 1)
        self.assertEqual(
            context.index[0], pd.Timestamp("2026-01-06T08:00:00Z")
        )


if __name__ == "__main__":
    unittest.main()
