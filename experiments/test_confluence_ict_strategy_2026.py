from __future__ import annotations

import unittest

import pandas as pd

from experiments.confluence_ict_strategy_2026 import (
    _confirmation_flags,
    _fvg_zones,
    _hourly_trend_context,
    _order_block_zones,
)


def frame(rows, frequency="5min"):
    index = pd.date_range("2026-01-05T14:00:00Z", periods=len(rows), freq=frequency)
    result = pd.DataFrame(rows, index=index)
    result["eligible"] = True
    result["instrument_id"] = 7
    result["segment"] = 1
    if "atr14" not in result:
        result["atr14"] = 2.0
    return result


def signal(source, at, side):
    return pd.DataFrame(
        {"side": [side], "instrument_id": [7]}, index=[source.index[at]]
    )


class IctConfluenceTests(unittest.TestCase):
    def test_fvg_requires_a_strictly_later_rejection(self):
        five = frame([
            {"open": 99.5, "high": 100.0, "low": 99.0, "close": 99.8},
            {"open": 100.0, "high": 100.6, "low": 99.8, "close": 100.4},
            {"open": 101.2, "high": 102.0, "low": 101.0, "close": 101.8},
            {"open": 100.8, "high": 101.8, "low": 100.5, "close": 101.2},
        ])
        zones = _fvg_zones(five, "5m", pd.Timedelta(hours=1))
        formation = _confirmation_flags(signal(five, 2, 1), five, zones)
        retest = _confirmation_flags(signal(five, 3, 1), five, zones)
        self.assertFalse(bool(formation.fvg_5m_confirmed.iloc[0]))
        self.assertTrue(bool(retest.fvg_5m_confirmed.iloc[0]))

    def test_ifvg_needs_invalidation_then_a_later_retest(self):
        five = frame([
            {"open": 99.5, "high": 100.0, "low": 99.0, "close": 99.8},
            {"open": 100.0, "high": 100.6, "low": 99.8, "close": 100.4},
            {"open": 101.2, "high": 102.0, "low": 101.0, "close": 101.8},
            {"open": 100.5, "high": 101.2, "low": 98.8, "close": 99.0},
            {"open": 100.4, "high": 100.7, "low": 99.2, "close": 99.5},
        ])
        zones = _fvg_zones(five, "5m", pd.Timedelta(hours=1))
        at_break = _confirmation_flags(signal(five, 3, -1), five, zones)
        after_break = _confirmation_flags(signal(five, 4, -1), five, zones)
        self.assertFalse(bool(at_break.ifvg_5m_confirmed.iloc[0]))
        self.assertTrue(bool(after_break.ifvg_5m_confirmed.iloc[0]))

    def test_order_block_uses_prior_opposite_candle_and_later_retest(self):
        fifteen = frame([
            {"open": 99.5, "high": 100.0, "low": 99.0, "close": 99.8},
            {"open": 99.8, "high": 101.0, "low": 99.5, "close": 100.7},
            {"open": 100.8, "high": 100.9, "low": 99.8, "close": 100.0},
            {"open": 100.0, "high": 102.2, "low": 99.9, "close": 102.0},
            {"open": 100.2, "high": 101.0, "low": 100.0, "close": 100.6},
        ], "15min")
        zones = _order_block_zones(fifteen)
        self.assertEqual(len(zones), 1)
        self.assertEqual((zones[0].lower, zones[0].upper), (99.8, 100.8))
        formation = _confirmation_flags(signal(fifteen, 3, 1), fifteen, zones)
        five = fifteen.copy()
        five["segment"] = 99  # timeframe segment IDs are independent
        retest = _confirmation_flags(signal(five, 4, 1), five, zones)
        self.assertFalse(bool(formation.order_block_confirmed.iloc[0]))
        self.assertTrue(bool(retest.order_block_confirmed.iloc[0]))

    def test_hourly_trend_requires_price_and_slope_alignment(self):
        hourly = frame([
            {"open": 100, "high": 102, "low": 99, "close": 101,
             "ema20": 100, "ema50": 99, "ema50_lag5": 98},
            {"open": 100, "high": 101, "low": 97, "close": 98,
             "ema20": 99, "ema50": 100, "ema50_lag5": 99},
        ], "1h")
        context = _hourly_trend_context(hourly)
        self.assertTrue(bool(context.trend_long.iloc[0]))
        self.assertFalse(bool(context.trend_short.iloc[0]))
        self.assertFalse(bool(context.trend_long.iloc[1]))
        self.assertFalse(bool(context.trend_short.iloc[1]))


if __name__ == "__main__":
    unittest.main()
