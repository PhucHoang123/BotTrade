from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from experiments.technical_scalper_strategy_2026 import (
    ENTRY_WINDOWS,
    STRATEGY_ID,
    build_candidate,
)


def fixture() -> tuple[pd.DataFrame, pd.DataFrame]:
    index = pd.date_range("2026-01-05T00:00:00Z", periods=1800, freq="min")
    trend = np.linspace(0, 35, len(index))
    wave = 1.2 * np.sin(np.arange(len(index)) / 7)
    close = pd.Series(2000 + trend + wave, index=index)
    open_ = close.shift(fill_value=close.iloc[0])
    minute = pd.DataFrame({
        "open": open_, "high": np.maximum(open_, close) + .25,
        "low": np.minimum(open_, close) - .25, "close": close,
        "volume": 40 + (np.arange(len(index)) % 19),
        "instrument_id": 7, "eligible": True,
    }, index=index)

    five_raw = minute.resample("5min", label="left", closed="left").agg({
        "open": "first", "high": "max", "low": "min", "close": "last",
        "volume": "sum", "instrument_id": "first", "eligible": "all",
    })
    five_raw.index = five_raw.index + pd.Timedelta(minutes=5)
    five = five_raw.copy()
    five["available_at"] = five.index
    five["segment"] = 1
    five["ema20"] = five.close.ewm(span=20, adjust=False, min_periods=20).mean()
    five["ema50"] = five.close.ewm(span=50, adjust=False, min_periods=50).mean()
    previous = five.close.shift(1)
    tr = pd.concat([
        five.high - five.low, (five.high - previous).abs(),
        (five.low - previous).abs(),
    ], axis=1).max(axis=1)
    five["atr14"] = tr.rolling(14, min_periods=14).mean()
    return minute, five


class TechnicalScalperTests(unittest.TestCase):
    def test_signals_are_causal_and_in_entry_windows(self):
        minute, five = fixture()
        candidate = build_candidate(minute, five)
        self.assertEqual(candidate["config"]["strategy_id"], STRATEGY_ID)
        signals = candidate["signals"]
        self.assertTrue(signals.index.is_monotonic_increasing)
        self.assertFalse(signals.index.has_duplicates)
        self.assertTrue((pd.DatetimeIndex(signals.source_available_at) <= signals.index).all())
        for stamp in signals.index:
            inside = False
            for window in ENTRY_WINDOWS:
                local = stamp.tz_convert(window["timezone"])
                clock = local.hour * 60 + local.minute
                inside |= local.dayofweek < 5 and window["start"] <= clock < window["end"]
            self.assertTrue(inside)

    def test_future_mutation_cannot_change_earlier_signals(self):
        minute, five = fixture()
        cutoff = pd.Timestamp("2026-01-05T14:00:00Z")
        original = build_candidate(minute, five)["signals"].loc[:cutoff]
        changed_minute, changed_five = minute.copy(), five.copy()
        changed_minute.loc[changed_minute.index >= cutoff, ["open", "high", "low", "close"]] += 100
        changed_five.loc[changed_five.index > cutoff, ["open", "high", "low", "close", "ema20", "ema50"]] += 100
        mutated = build_candidate(changed_minute, changed_five)["signals"].loc[:cutoff]
        pd.testing.assert_frame_equal(original, mutated)

    def test_invalid_naive_minute_index_is_rejected(self):
        minute, five = fixture()
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            build_candidate(minute.tz_localize(None), five)


if __name__ == "__main__":
    unittest.main()
