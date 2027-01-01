from __future__ import annotations

import unittest

import pandas as pd

from experiments.confluence_strategy_2026 import _four_hour_context, _sweep


class ConfluenceStrategyTests(unittest.TestCase):
    def test_sweep_requires_prior_close_outside_and_reclaim(self):
        index = pd.date_range("2026-01-02T12:00:00Z", periods=3, freq="5min")
        five = pd.DataFrame({
            "close": [101.0, 100.5, 99.8],
            "low": [100.5, 99.7, 99.5],
            "high": [101.5, 101.0, 100.2],
            "segment": [1, 1, 1], "atr14": [1.0, 1.0, 1.0],
        }, index=index)
        aligned = pd.DataFrame({"low": 100.0, "high": 110.0}, index=index)
        long, short = _sweep(five, aligned)
        self.assertEqual(long.tolist(), [False, True, False])
        self.assertFalse(short.any())

    def test_four_hour_context_needs_completed_trend_history(self):
        index = pd.date_range("2025-12-20T04:00:00Z", periods=30, freq="4h")
        four = pd.DataFrame({
            "open": range(100, 130), "high": range(101, 131),
            "low": range(99, 129), "close": range(100, 130),
            "eligible": True, "instrument_id": 7, "segment": 1,
        }, index=index)
        context = _four_hour_context(four)
        self.assertGreater(len(context), 0)
        self.assertTrue(context.trend_long.iloc[-1])
        self.assertFalse(context.trend_short.iloc[-1])
        self.assertGreaterEqual(context.index.min(), index[20])


if __name__ == "__main__":
    unittest.main()
