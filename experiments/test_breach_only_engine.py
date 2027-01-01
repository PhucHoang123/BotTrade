from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from suite_engine import ExecutionData, run_candidate


class FixedThreeBreachPolicy:
    account_buffer = 0.0
    breach_only = True

    def daily_loss_limit(self, session_start, threshold):
        return 1_000_000_000.0

    def size(self, equity, threshold, session_start, stop_distance, commission, slippage):
        unit = stop_distance * 10 + slippage * 10 + 2 * commission
        return 3, None, unit

    def fractions(self, threshold):
        return None, None

    def settings(self):
        return {"profile": "fixed_three_breach_only"}


class SignalAwareBreachPolicy(FixedThreeBreachPolicy):
    def size_for_signal(self, equity, threshold, session_start, stop_distance,
                        commission, slippage, row):
        unit = stop_distance * 10 + slippage * 10 + 2 * commission
        return int(row.desired_contracts), None, unit


class BreachOnlyEngineTests(unittest.TestCase):
    def test_breach_overlay_supports_signal_aware_flexible_sizing(self):
        index = pd.date_range("2026-03-02T15:00:00Z", periods=4, freq="min")
        minute = pd.DataFrame({
            "open": 2000.0, "high": [2000, 2002, 2001, 2001],
            "low": 1999.0, "close": 2000.0, "instrument_id": 1,
        }, index=index)
        signals = pd.DataFrame({
            "side": [1], "stop": [np.nan], "stop_distance": [1.0],
            "hold_minutes": [2], "entry_reason": ["synthetic"],
            "instrument_id": [1], "signal_time": [index[1]],
            "source_available_at": [index[1]], "strategy_id": ["TEST"],
            "desired_contracts": [5], "strength_score": [6],
            "strength_tier": ["textbook"], "entry_pattern": ["reversal"],
            "level_type": ["weekly"], "level_count": [2],
            "fib_confirmed": [True], "displacement_confirmed": [True],
            "hourly_trend_confirmed": [True],
            "fvg_5m_confirmed": [True], "fvg_15m_confirmed": [False],
            "ifvg_5m_confirmed": [False], "ifvg_15m_confirmed": [False],
            "order_block_confirmed": [True], "ict_confirmation_count": [2],
            "ict_confirmations": ["fvg_5m+order_block"],
            "momentum_session": ["New York"],
            "first_half_hour_return": [.002],
            "first_half_hour_open": [1990.0],
            "first_half_hour_close": [1994.0],
            "first_half_hour_high": [1995.0],
            "first_half_hour_low": [1989.0],
            "first_half_hour_volume": [1000],
            "final_half_hour_start": [index[1]],
        }, index=[index[1]])
        candidate = {"signals": signals, "config": {
            "entry_windows": [{"timezone": "America/New_York", "start": 0, "end": 1440}],
            "target_r": 1.0, "max_entries_per_ny_session": 100,
            "one_per_direction": False,
        }}
        result = run_candidate(
            ExecutionData(minute), candidate, mode="protected",
            risk_policy=SignalAwareBreachPolicy(), commission=1.0, slippage=.1,
        )
        trade = result["trades"][0]
        self.assertEqual(trade["quantity"], 5)
        self.assertEqual(trade["desired_contracts"], 5)
        self.assertEqual(trade["strength_tier"], "textbook")
        self.assertEqual(trade["entry_pattern"], "reversal")
        self.assertEqual(trade["ict_confirmation_count"], 2)
        self.assertTrue(trade["order_block_confirmed"])
        self.assertEqual(trade["momentum_session"], "New York")
        self.assertAlmostEqual(trade["first_half_hour_return"], .002)

    def test_three_contract_trade_is_declared_breached_without_protective_halt(self):
        index = pd.date_range("2026-03-02T15:00:00Z", periods=5, freq="min")
        minute = pd.DataFrame({
            "open": [2000, 2000, 2000, 1980, 1980],
            "high": [2001, 2001, 2001, 1981, 1981],
            "low": [1999, 1999, 1960, 1979, 1979],
            "close": [2000, 2000, 1980, 1980, 1980],
            "instrument_id": 1,
        }, index=index)
        signals = pd.DataFrame({
            "side": [1], "stop": [1900.0], "stop_distance": [np.nan],
            "hold_minutes": [90], "entry_reason": ["synthetic"],
            "instrument_id": [1], "signal_time": [index[1]],
            "source_available_at": [index[1]], "strategy_id": ["TEST"],
        }, index=[index[1]])
        candidate = {"signals": signals, "config": {
            "entry_windows": [{"timezone": "America/New_York", "start": 0, "end": 1440}],
            "target_r": 3.0, "max_entries_per_ny_session": 100,
            "one_per_direction": False,
        }}
        result = run_candidate(
            ExecutionData(minute), candidate, mode="protected",
            risk_policy=FixedThreeBreachPolicy(), commission=1.0, slippage=.1,
            profit_target=26_250.0,
        )
        self.assertEqual(result["status"], "breached")
        self.assertTrue(result["breach"])
        self.assertFalse(result["permanently_disabled"])
        self.assertEqual(len(result["trades"]), 1)
        self.assertEqual(result["trades"][0]["quantity"], 3)
        self.assertEqual(result["trades"][0]["exit_reason"], "account_breach")
        self.assertEqual(result["breach"]["phase"], "intrabar_breach_boundary")


if __name__ == "__main__":
    unittest.main()
