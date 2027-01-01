from __future__ import annotations

import unittest

import pandas as pd

from experiments.analyze_first_hit_excursions import calculate_excursions


class FirstHitExcursionTests(unittest.TestCase):
    def test_target_is_capped_and_stop_bar_favorable_extreme_is_excluded(self):
        index = pd.date_range("2025-01-02T14:00:00Z", periods=4, freq="min")
        minute = pd.DataFrame({
            "open": [100.0] * 4, "high": [100.2, 100.5, 105.0, 100.0],
            "low": [99.8, 99.7, 98.5, 100.0], "close": [100.0] * 4,
        }, index=index)
        common = {
            "prospective_fill_time": index[0], "family": "X",
            "period": "validation_2025", "year": 2025, "session": "NY",
            "direction": "long", "target_r": 1.5, "selected_filter": "all",
            "side": 1, "entry_price": 100.0, "initial_r_points": 1.0,
            "elapsed_minutes": 2,
        }
        selected = pd.DataFrame([
            {**common, "opportunity_id": 1, "exit_reason": "stop",
             "target_price": 101.5, "net_dollars": -12.0},
            {**common, "opportunity_id": 2, "exit_reason": "target",
             "target_price": 101.5, "net_dollars": 12.0},
        ])
        result = calculate_excursions(minute, selected).set_index("opportunity_id")
        self.assertAlmostEqual(result.loc[1, "mfe_points"], .5)
        self.assertAlmostEqual(result.loc[1, "mfe_r"], .5)
        self.assertAlmostEqual(result.loc[2, "mfe_points"], 1.5)
        self.assertAlmostEqual(result.loc[2, "mfe_r"], 1.5)


if __name__ == "__main__":
    unittest.main()
