from __future__ import annotations

import math
import unittest

import numpy as np
import pandas as pd

from experiments.key_level_strategies_2026 import (
    CushionScalingPolicy, _align_by_contract, _entry_window, _period_levels,
)


class KeyLevelStrategyTests(unittest.TestCase):
    def test_weekly_level_waits_for_fixed_friday_boundary(self):
        index = pd.DatetimeIndex([
            "2026-01-05T23:00:00Z", "2026-01-06T23:00:00Z",
            "2026-01-07T23:00:00Z", "2026-01-08T23:00:00Z",
            "2026-01-09T23:00:00Z",
        ], name="decision_time")
        daily = pd.DataFrame({
            "bar_end": index, "instrument_id": 7,
            "high": [10, 12, 11, 14, 13], "low": [8, 9, 7, 10, 9],
            "close": [9, 11, 10, 13, 12], "eligible": True,
        }, index=index)
        weekly = _period_levels(daily, "W-FRI", minimum_sessions=3)
        self.assertEqual(len(weekly), 1)
        self.assertEqual(weekly.index[0], pd.Timestamp("2026-01-09T23:00:00Z"))
        self.assertEqual(weekly.iloc[0].high, 14)
        self.assertEqual(weekly.iloc[0].low, 7)

    def test_context_join_never_uses_future_or_other_contract(self):
        five_index = pd.DatetimeIndex([
            "2026-01-09T22:55:00Z", "2026-01-09T23:00:00Z",
            "2026-01-12T14:00:00Z",
        ])
        five = pd.DataFrame({"instrument_id": [7, 7, 8]}, index=five_index)
        context_index = pd.DatetimeIndex(["2026-01-09T23:00:00Z"])
        context = pd.DataFrame({
            "instrument_id": [7], "high": [14.0], "low": [7.0],
        }, index=context_index)
        aligned = _align_by_contract(five, context, max_age_days=11)
        self.assertTrue(math.isnan(aligned.iloc[0].high))
        self.assertEqual(aligned.iloc[1].high, 14)
        self.assertTrue(math.isnan(aligned.iloc[2].high))

    def test_sizing_is_one_to_five_and_requires_full_stop_room(self):
        policy = CushionScalingPolicy()
        q, _, _ = policy.size(25_000, 24_000, 25_000, 10, 1, .1)
        self.assertEqual(q, 2)
        q, _, _ = policy.size(24_100, 24_000, 25_000, 10, 1, .1)
        self.assertEqual(q, 0)
        q, _, _ = policy.size(25_950, 25_100, 25_950, 5, 1, .1)
        self.assertEqual(q, 5)
        self.assertEqual(policy.tier(24_999)["maximum_contracts"], 1)
        self.assertEqual(policy.tier(25_300)["maximum_contracts"], 3)

    def test_explicit_london_and_new_york_windows(self):
        index = pd.DatetimeIndex([
            "2026-03-02T08:30:00Z",  # 08:30 London, 03:30 New York
            "2026-03-02T15:00:00Z",  # 10:00 New York
            "2026-03-02T22:00:00Z",  # outside both
        ])
        windows = [
            {"timezone": "Europe/London", "start": 480, "end": 660},
            {"timezone": "America/New_York", "start": 420, "end": 840},
        ]
        self.assertEqual(_entry_window(index, windows).tolist(), [True, True, False])


if __name__ == "__main__":
    unittest.main()
