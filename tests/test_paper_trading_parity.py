from pathlib import Path
import unittest

from paper_trading.replay_parity import PROJECT, run_parity


class CachedSignalParityTests(unittest.TestCase):
    @unittest.skipUnless(
        (PROJECT / "data" / "databento" / "MNQ_mtf_20211014_20261014"
         / "ohlcv-1m" / "candles.csv").exists(),
        "cached MNQ data is unavailable",
    )
    def test_clean_week_matches_frozen_candidate_artifacts(self):
        result = run_parity(PROJECT)
        self.assertEqual(result["status"], "PASS", result)
        self.assertEqual(result["expected_candidates"], 12)
        self.assertEqual(result["actual_candidates"], 12)
        self.assertFalse(result["uses_realized_outcomes"])


if __name__ == "__main__":
    unittest.main()
