import unittest

import pandas as pd

from experiments.mnq_two_strategy_enhancement import (
    add_causal_features,
    filter_mask,
)


class MnqTwoStrategyEnhancementTests(unittest.TestCase):
    def test_first_sweep_resets_by_date_level_direction_and_contract(self):
        times = pd.to_datetime([
            "2025-01-02T14:00Z", "2025-01-02T14:05Z",
            "2025-01-02T14:06Z", "2025-01-03T14:00Z",
        ], utc=True)
        frame = pd.DataFrame({
            "opportunity_id": [1, 2, 3, 4],
            "prospective_fill_time": times,
            "source_available_at": times,
            "family": ["LEVEL_SWEEP"] * 4,
            "instrument_id": [1, 1, 2, 1],
            "level_type": ["prior_day"] * 4,
            "direction": ["short"] * 4,
        })
        result = add_causal_features(frame)
        self.assertEqual(list(result.first_sweep), [True, False, True, True])

    def test_compound_filters_are_intersections(self):
        frame = pd.DataFrame({
            "volume_ratio": [1.2, .9, 1.3],
            "five_trend_strength": [.7, 2.0, .2],
            "volatility_ratio": [1.1, 1.1, 1.1],
            "time_bucket": ["NY early"] * 3,
            "direction": ["long", "long", "short"],
            "first_sweep": [True, True, False],
            "trend_aligned": [True, False, True],
            "level_type": ["prior_day"] * 3,
        })
        self.assertEqual(
            list(filter_mask(frame, "volume>=1&strength>=0.5")),
            [True, False, False],
        )
        self.assertEqual(
            list(filter_mask(frame, "first_sweep&trend_aligned")),
            [True, False, False],
        )

    def test_future_source_is_rejected(self):
        frame = pd.DataFrame({
            "opportunity_id": [1],
            "prospective_fill_time": ["2025-01-02T14:00Z"],
            "source_available_at": ["2025-01-02T14:01Z"],
            "family": ["LEVEL_SWEEP"], "instrument_id": [1],
            "level_type": ["prior_day"], "direction": ["short"],
        })
        with self.assertRaisesRegex(ValueError, "future information"):
            add_causal_features(frame)


if __name__ == "__main__":
    unittest.main()
