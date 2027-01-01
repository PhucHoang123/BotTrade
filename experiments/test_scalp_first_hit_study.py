from __future__ import annotations

import unittest

import pandas as pd

from experiments.scalp_first_hit_study import label_first_hit


def opportunity() -> pd.DataFrame:
    return pd.DataFrame([{
        "opportunity_id": 1,
        "prospective_fill_time": pd.Timestamp("2025-01-02T14:00:00Z"),
        "side": 1, "stop": 99.0, "instrument_id": 7, "frozen_atr": 1.0,
    }])


def minute_path(periods: int = 50) -> pd.DataFrame:
    index = pd.date_range("2025-01-02T14:00:00Z", periods=periods, freq="min")
    return pd.DataFrame({
        "open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0,
        "volume": 10, "instrument_id": 7, "eligible": True,
    }, index=index)


class FirstHitTests(unittest.TestCase):
    def test_target_after_thirty_minutes_is_kept(self):
        minute = minute_path()
        minute.loc[minute.index[35], "high"] = 101.2
        outcomes, audit = label_first_hit(minute, opportunity(), targets_r=(1.0,))
        self.assertEqual(len(outcomes), 1)
        self.assertEqual(outcomes.iloc[0].exit_reason, "target")
        self.assertEqual(int(outcomes.iloc[0].elapsed_minutes), 35)
        self.assertTrue(bool(audit.iloc[0].resolved))

    def test_same_bar_stop_wins(self):
        minute = minute_path(3)
        minute.loc[minute.index[0], ["high", "low"]] = [101.5, 98.5]
        outcomes, _ = label_first_hit(minute, opportunity(), targets_r=(1.0,))
        self.assertEqual(outcomes.iloc[0].exit_reason, "stop")
        self.assertAlmostEqual(float(outcomes.iloc[0].net_dollars), -14.0)

    def test_missing_minute_censors_unresolved_position(self):
        minute = minute_path(5).drop(index=minute_path(5).index[2])
        outcomes, audit = label_first_hit(minute, opportunity(), targets_r=(2.0,))
        self.assertTrue(outcomes.empty)
        self.assertFalse(bool(audit.iloc[0].resolved))
        self.assertEqual(audit.iloc[0].censor_reason, "missing_minute_while_unresolved")


if __name__ == "__main__":
    unittest.main()
