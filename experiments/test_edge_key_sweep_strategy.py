from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from experiments.edge_key_sweep_strategy import _scan_signals


def synthetic() -> tuple[pd.DataFrame, dict, pd.Series, pd.Series]:
    index = pd.date_range("2025-01-06T13:00:00Z", periods=80, freq="min")
    frame = pd.DataFrame({
        "open": 100.2, "high": 100.4, "low": 100.0, "close": 100.2,
        "volume": 100, "instrument_id": 7, "eligible": True,
        "atr14": 1.0, "prior_high5": 100.5, "prior_low5": 99.9,
        "volume_median20": 100.0, "segment": 1,
    }, index=index)
    # Daily-low sweep/reclaim at 13:30 UTC; entry is the next minute open.
    frame.loc[index[30], ["open", "high", "low", "close", "volume"]] = [100.0, 100.3, 99.7, 100.25, 130]
    frame.loc[index[32], ["open", "high", "low", "close", "volume"]] = [100.1, 100.9, 100.0, 100.8, 150]
    daily = pd.DataFrame({"low": 100.0, "high": 110.0}, index=index)
    weekly = pd.DataFrame({"low": np.nan, "high": np.nan}, index=index)
    long = pd.Series(True, index=index)
    short = pd.Series(False, index=index)
    monthly = pd.DataFrame({"low": np.nan, "high": np.nan}, index=index)
    return frame, {"daily": daily, "weekly": weekly, "monthly": monthly}, long, short


class EdgeKeySweepTests(unittest.TestCase):
    def test_sweep_reclaim_enters_next_minute(self):
        frame, levels, long, short = synthetic()
        signals, diagnostics = _scan_signals(frame, levels, long, short)
        self.assertEqual(len(signals), 1)
        self.assertEqual(signals.index[0], pd.Timestamp("2025-01-06T13:31:00Z"))
        self.assertEqual(int(signals.side.iloc[0]), 1)
        self.assertEqual(signals.regime_id.iloc[0], "New York:daily")
        self.assertLess(float(signals.stop.iloc[0]), 99.7)
        self.assertEqual(diagnostics["daily_long_sweeps"], 1)

    def test_future_mutation_cannot_change_earlier_signal(self):
        frame, levels, long, short = synthetic()
        original, _ = _scan_signals(frame, levels, long, short)
        changed = frame.copy()
        changed.loc[changed.index >= "2025-01-06T13:32:00Z", ["open", "high", "low", "close"]] += 200
        mutated, _ = _scan_signals(changed, levels, long, short)
        pd.testing.assert_frame_equal(original, mutated)

    def test_missing_displacement_produces_no_entry(self):
        frame, levels, long, short = synthetic()
        frame.loc[frame.index[30], "volume"] = 90
        signals, _ = _scan_signals(frame, levels, long, short)
        self.assertTrue(signals.empty)

    def test_opposing_bias_blocks_entry(self):
        frame, levels, long, short = synthetic()
        signals, _ = _scan_signals(
            frame, levels, pd.Series(False, index=frame.index), short
        )
        self.assertTrue(signals.empty)


if __name__ == "__main__":
    unittest.main()
