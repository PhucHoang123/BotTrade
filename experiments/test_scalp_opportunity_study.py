from __future__ import annotations

import unittest

import pandas as pd

from experiments.scalp_opportunity_study import (
    _simulate_path,
    filter_mask,
    metrics,
)


class ScalpOpportunityStudyTests(unittest.TestCase):
    def test_same_bar_stop_wins_and_costs_are_included(self):
        path = pd.DataFrame({
            "open": [100.0, 100.0], "high": [101.5, 100.0],
            "low": [98.5, 100.0], "close": [100.5, 100.0],
        })
        result = _simulate_path(
            path, entry=100.0, stop=99.0, side=1,
            target_r=1.0, horizon=1, commission=1.0, slippage=.1,
        )
        self.assertEqual(result["exit_reason"], "stop")
        self.assertAlmostEqual(result["gross_dollars"], -11.0)
        self.assertAlmostEqual(result["net_dollars"], -13.0)
        self.assertAlmostEqual(result["slippage_dollars"], 2.0)

    def test_time_exit_uses_deadline_open(self):
        path = pd.DataFrame({
            "open": [100.0, 100.5, 101.0], "high": [100.4, 100.9, 105.0],
            "low": [99.7, 100.2, 99.0], "close": [100.2, 100.8, 104.0],
        })
        result = _simulate_path(
            path, entry=100.0, stop=98.0, side=1,
            target_r=2.0, horizon=2, commission=1.0, slippage=.1,
        )
        self.assertEqual(result["exit_reason"], "time")
        self.assertAlmostEqual(result["gross_dollars"], 9.0)
        self.assertAlmostEqual(result["net_dollars"], 7.0)

    def test_simple_filters_and_metrics(self):
        rows = pd.DataFrame({
            "session": ["London", "NY"], "time_bucket": ["London early", "NY late"],
            "direction": ["long", "short"], "trend_aligned": [True, False],
            "vwap_aligned": [True, True], "volume_ratio": [1.2, .8],
            "volatility_ratio": [.9, 1.1], "net_dollars": [10.0, -5.0],
        })
        self.assertEqual(int(filter_mask(rows, "session=NY").sum()), 1)
        self.assertEqual(int(filter_mask(rows, "trend_aligned").sum()), 1)
        result = metrics(rows)
        self.assertEqual(result["opportunities"], 2)
        self.assertAlmostEqual(result["profit_factor"], 2.0)
        self.assertAlmostEqual(result["average_outcome"], 2.5)


if __name__ == "__main__":
    unittest.main()
