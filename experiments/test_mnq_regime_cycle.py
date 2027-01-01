import unittest

import pandas as pd

from experiments.mnq_regime_cycle import (
    _simulate,
    filter_mask,
)


class MnqRegimeCycleTests(unittest.TestCase):
    def test_same_minute_stop_wins_and_mnq_costs_apply(self):
        path = pd.DataFrame({
            "open": [100.0, 100.0], "high": [103.0, 100.0],
            "low": [98.0, 100.0],
        })
        result = _simulate(path, 100.0, 99.0, 1, 102.0, 1)
        self.assertEqual(result["exit_reason"], "stop")
        self.assertEqual(result["gross_dollars"], -2.5)
        self.assertEqual(result["commission_dollars"], 1.0)
        self.assertEqual(result["slippage_dollars"], 1.0)
        self.assertEqual(result["net_dollars"], -3.5)

    def test_family_filters_are_interpretable_intersections(self):
        frame = pd.DataFrame({
            "direction": ["short", "long"],
            "volume_ratio": [1.2, .8],
            "five_trend_strength": [.6, .4],
            "time_bucket": ["NY early", "NY middle"],
            "setup_type": ["overnight_sweep", "vwap_exhaustion"],
            "level_type": ["prior_day", "prior_week"],
            "first_sweep": [True, False],
        })
        self.assertEqual(list(filter_mask(frame, "first_sweep&daily")), [True, False])
        self.assertEqual(list(filter_mask(frame, "overnight&volume>=1")), [True, False])
        self.assertEqual(list(filter_mask(frame, "strength>=0.5")), [True, False])


if __name__ == "__main__":
    unittest.main()
