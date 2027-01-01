import unittest

import pandas as pd

from experiments.mnq_range_rejection_refinement import variant_mask


class MnqRangeRejectionRefinementTests(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame({
            "setup_type": ["overnight_sweep", "overnight_sweep", "vwap_exhaustion"],
            "time_bucket": ["NY early", "NY late", "NY middle"],
            "direction": ["long", "long", "short"],
            "volume_ratio": [1.2, 1.3, 2.0],
        })

    def test_before_noon_rule_is_an_intersection(self):
        mask = variant_mask(
            self.rows, "overnight_long_before_noon", "volume>=1"
        )
        self.assertEqual(mask.tolist(), [True, False, False])

    def test_unknown_variant_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown"):
            variant_mask(self.rows, "future_magic", "volume>=1")


if __name__ == "__main__":
    unittest.main()
