from __future__ import annotations

import unittest

import pandas as pd

from experiments.scalp_trailing_study import run_trailing_paths


def candidate() -> pd.DataFrame:
    return pd.DataFrame([{
        "opportunity_id": 1,
        "prospective_fill_time": pd.Timestamp("2025-01-02T14:00:00Z"),
        "side": 1, "stop": 99.0, "instrument_id": 7,
        "frozen_atr": 1.0, "target_r": 1.5,
    }])


def path(second_low: float, second_high: float) -> pd.DataFrame:
    index = pd.date_range("2025-01-02T14:00:00Z", periods=3, freq="min")
    return pd.DataFrame({
        "open": [100.0, 100.5, 100.5],
        "high": [100.8, second_high, 101.8],
        "low": [99.5, second_low, 100.4],
        "close": [100.5, 100.5, 101.5],
        "volume": 10, "instrument_id": 7, "eligible": True,
    }, index=index)


class TrailingStudyTests(unittest.TestCase):
    def test_trail_activates_only_on_next_bar(self):
        outcomes, _ = run_trailing_paths(path(100.4, 101.8), candidate())
        row = outcomes.loc[outcomes.policy.eq("BE_AT_0_50R")].iloc[0]
        self.assertEqual(row.exit_reason, "target")

    def test_activated_trail_can_stop_on_following_bar(self):
        minute = path(99.9, 100.8)
        outcomes, _ = run_trailing_paths(minute, candidate())
        row = outcomes.loc[outcomes.policy.eq("BE_AT_0_50R")].iloc[0]
        self.assertEqual(row.exit_reason, "trailing_stop")
        self.assertTrue(bool(row.trail_activated))

    def test_fixed_policy_never_uses_trailing_stop(self):
        outcomes, _ = run_trailing_paths(path(98.5, 100.8), candidate())
        row = outcomes.loc[outcomes.policy.eq("FIXED")].iloc[0]
        self.assertEqual(row.exit_reason, "stop")
        self.assertFalse(bool(row.trail_activated))


if __name__ == "__main__":
    unittest.main()
