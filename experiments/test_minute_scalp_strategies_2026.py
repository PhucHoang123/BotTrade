from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from experiments.minute_scalp_strategies_2026 import (
    ENTRY_WINDOWS,
    STRATEGIES,
    build_candidates,
)


def fixture() -> pd.DataFrame:
    index = pd.date_range("2026-01-05T00:00:00Z", periods=1500, freq="min")
    path = 2000 + np.linspace(0, 12, len(index)) + .8 * np.sin(np.arange(len(index)) / 8)
    close = pd.Series(path, index=index)
    open_ = close.shift(fill_value=close.iloc[0])
    return pd.DataFrame({
        "open": open_, "high": np.maximum(open_, close) + .3,
        "low": np.minimum(open_, close) - .3, "close": close,
        "volume": 30 + (np.arange(len(index)) % 17),
        "instrument_id": 7, "eligible": True,
    }, index=index)


class MinuteScalpStrategyTests(unittest.TestCase):
    def test_candidate_set_is_complete_and_signal_indexes_are_causal(self):
        candidates = build_candidates(fixture())
        self.assertEqual(set(candidates), set(STRATEGIES))
        for candidate in candidates.values():
            signals = candidate["signals"]
            self.assertTrue(signals.index.is_monotonic_increasing)
            self.assertFalse(signals.index.has_duplicates)
            if len(signals):
                available = pd.DatetimeIndex(signals.source_available_at)
                self.assertTrue((available == signals.index).all())
                self.assertTrue(signals.side.isin([-1, 1]).all())

    def test_all_signals_are_inside_london_or_new_york(self):
        candidates = build_candidates(fixture())
        for candidate in candidates.values():
            for stamp in candidate["signals"].index:
                inside = False
                for window in ENTRY_WINDOWS:
                    local = stamp.tz_convert(window["timezone"])
                    clock = local.hour * 60 + local.minute
                    inside |= (
                        local.dayofweek < 5
                        and window["start"] <= clock < window["end"]
                    )
                self.assertTrue(inside)

    def test_future_mutation_does_not_change_earlier_signals(self):
        minute = fixture()
        cutoff = pd.Timestamp("2026-01-05T14:00:00Z")
        original = build_candidates(minute)
        changed = minute.copy()
        mask = changed.index >= cutoff
        changed.loc[mask, ["open", "high", "low", "close"]] += 250
        mutated = build_candidates(changed)
        for strategy_id in STRATEGIES:
            left = original[strategy_id]["signals"].loc[
                original[strategy_id]["signals"].index <= cutoff
            ]
            right = mutated[strategy_id]["signals"].loc[
                mutated[strategy_id]["signals"].index <= cutoff
            ]
            pd.testing.assert_frame_equal(left, right)

    def test_invalid_input_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            build_candidates(fixture().tz_localize(None))


if __name__ == "__main__":
    unittest.main()
