from __future__ import annotations

import unittest

import pandas as pd

from experiments.intraday_momentum_strategy_2026 import build_candidate


def london_day(first_close=2001.0):
    index = pd.date_range("2026-01-05T08:00:00Z", periods=180, freq="min")
    frame = pd.DataFrame({
        "open": 2000.0, "high": 2001.0, "low": 1999.0,
        "close": 2000.0, "volume": 10, "instrument_id": 7,
        "eligible": True,
    }, index=index)
    frame.loc[index[29], "close"] = first_close
    return frame


class IntradayMomentumTests(unittest.TestCase):
    def test_first_half_hour_sign_trades_london_final_half_hour(self):
        minute = london_day(2001.0)
        candidate = build_candidate(minute, {"2026-01-05"})
        signal = candidate["signals"].iloc[0]
        self.assertEqual(len(candidate["signals"]), 1)
        self.assertEqual(candidate["signals"].index[0], pd.Timestamp("2026-01-05T10:30:00Z"))
        self.assertEqual(signal.side, 1)
        self.assertEqual(signal.source_available_at, pd.Timestamp("2026-01-05T08:30:00Z"))
        self.assertEqual(signal.hold_minutes, 30)

    def test_negative_first_half_hour_trades_short(self):
        candidate = build_candidate(london_day(1998.0), {"2026-01-05"})
        self.assertEqual(int(candidate["signals"].side.iloc[0]), -1)

    def test_missing_first_half_hour_minute_rejects_session(self):
        minute = london_day().drop(pd.Timestamp("2026-01-05T08:17:00Z"))
        candidate = build_candidate(minute, {"2026-01-05"})
        self.assertTrue(candidate["signals"].empty)

    def test_future_final_half_hour_prices_do_not_change_direction(self):
        minute = london_day(2001.0)
        original = build_candidate(minute, {"2026-01-05"})["signals"]
        mutated = minute.copy()
        mutated.loc[mutated.index >= "2026-01-05T10:30:00Z", ["open", "high", "low", "close"]] = [2500, 2501, 2499, 2500]
        changed = build_candidate(mutated, {"2026-01-05"})["signals"]
        self.assertEqual(int(original.side.iloc[0]), int(changed.side.iloc[0]))
        self.assertEqual(original.source_available_at.iloc[0], changed.source_available_at.iloc[0])


if __name__ == "__main__":
    unittest.main()
