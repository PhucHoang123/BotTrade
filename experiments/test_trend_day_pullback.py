from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from experiments.trend_day_execution import (
    calculate_eod_drawdown,
    run_exit_model,
)
from experiments.trend_day_pullback_strategy import SESSIONS, _scan_session


def scan_fixture(crosses: float = 1.0) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    index = pd.date_range("2026-01-05T12:05:00Z", periods=10, freq="5min")
    opening = [
        (100.0, 100.5, 99.5, 100.2),
        (100.2, 100.7, 99.8, 100.4),
        (100.4, 100.8, 99.7, 100.1),
        (100.1, 100.6, 99.4, 100.3),
        (100.3, 101.0, 99.6, 100.8),
        (100.8, 100.9, 99.0, 100.7),
    ]
    later = [
        (100.8, 102.0, 100.7, 101.8),
        (101.4, 101.8, 101.45, 101.7),
        (101.7, 102.0, 101.5, 101.9),
        (101.9, 102.1, 101.6, 101.8),
    ]
    values = opening + later
    frame = pd.DataFrame(values, columns=["open", "high", "low", "close"], index=index)
    frame["volume"] = 100
    frame["volume_median20"] = 100.0
    frame["instrument_id"] = 7
    frame["eligible"] = True
    frame["atr14"] = 1.0
    frame["vwap"] = 100.5
    frame["vwap_coverage_uncertain"] = False
    frame["efficiency_60m"] = .5
    frame["vwap_crosses_60m"] = crosses
    frame["trend_long"] = True
    frame["trend_short"] = False
    positions = np.arange(len(frame), dtype=int)
    clocks = np.arange(420, 470, 5, dtype=int)
    return frame, positions, clocks


def execution_signal(index: pd.Timestamp, stop: float = 95.0) -> pd.DataFrame:
    row = {
        "side": 1, "stop": stop, "instrument_id": 7, "frozen_atr": 5.0,
        "session": "New York", "session_date": "2026-01-05",
        "strategy_id": "TREND_DAY_PULLBACK", "regime_id": "New York:trend_pullback",
        "event_id": "2026-01-05:New York:long", "chop_pass": True,
        "efficiency_60m": .5, "vwap_crosses_60m": 1,
        "opening_range_points": 2.0, "impulse_points": 3.0,
    }
    return pd.DataFrame([row], index=pd.DatetimeIndex([index], name="prospective_fill_time"))


def minute_fixture(rows: list[tuple[float, float, float, float]]) -> pd.DataFrame:
    index = pd.date_range("2026-01-05T12:00:00Z", periods=len(rows), freq="min")
    frame = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=index)
    frame["volume"] = 10
    frame["instrument_id"] = 7
    frame["eligible"] = True
    return frame


def five_fixture(last: pd.Timestamp, low: float = 100.5) -> pd.DataFrame:
    index = pd.DatetimeIndex([
        last - pd.Timedelta(minutes=10),
        last - pd.Timedelta(minutes=5),
        last,
    ])
    return pd.DataFrame({
        "high": [101.0, 102.0, 103.0], "low": [low, low, low],
        "eligible": True, "instrument_id": 7, "segment": 1,
    }, index=index)


class TrendDaySignalTests(unittest.TestCase):
    def test_completed_expansion_then_fib_pullback_signals(self):
        frame, positions, clocks = scan_fixture()
        result = _scan_session(
            frame, positions, clocks, SESSIONS[1], "2026-01-05", True,
        )
        self.assertIsNotNone(result)
        self.assertEqual(result["side"], 1)
        self.assertEqual(result["prospective_fill_time"], frame.index[7])
        self.assertTrue(result["chop_pass"])
        self.assertLessEqual(result["fib_zone_low"], frame.low.iloc[7])

    def test_chop_veto_blocks_but_control_records_event(self):
        frame, positions, clocks = scan_fixture(crosses=5)
        filtered = _scan_session(
            frame, positions, clocks, SESSIONS[1], "2026-01-05", True,
        )
        control = _scan_session(
            frame, positions, clocks, SESSIONS[1], "2026-01-05", False,
        )
        self.assertIsNone(filtered)
        self.assertIsNotNone(control)
        self.assertFalse(control["chop_pass"])

    def test_future_bars_cannot_change_earlier_signal(self):
        frame, positions, clocks = scan_fixture()
        first = _scan_session(
            frame, positions, clocks, SESSIONS[1], "2026-01-05", True,
        )
        changed = frame.copy()
        changed.loc[changed.index[8]:, ["open", "high", "low", "close"]] = 500.0
        second = _scan_session(
            changed, positions, clocks, SESSIONS[1], "2026-01-05", True,
        )
        self.assertEqual(first["prospective_fill_time"], second["prospective_fill_time"])
        self.assertEqual(first["stop"], second["stop"])


class TrendDayExecutionTests(unittest.TestCase):
    def test_fixed_thirty_point_target_and_costs(self):
        minute = minute_fixture([
            (100.0, 101.0, 99.8, 100.5),
            (100.5, 131.0, 100.4, 130.5),
        ])
        signal = execution_signal(minute.index[0], stop=95.0)
        result = run_exit_model(
            minute, signal, five_fixture(minute.index[1]),
            "2026-01-05", "2026-01-06", "fixed_30_point",
        )
        self.assertIsNone(result["error"])
        trade = result["trades"][0]
        self.assertEqual(trade["exit_reason"], "target")
        self.assertAlmostEqual(trade["net_dollars"], 297.0)
        self.assertAlmostEqual(trade["slippage_dollars"], 2.0)

    def test_stop_wins_when_stop_and_target_share_minute(self):
        minute = minute_fixture([
            (100.0, 104.0, 98.0, 101.0),
            (101.0, 101.2, 100.8, 101.0),
        ])
        signal = execution_signal(minute.index[0], stop=99.0)
        result = run_exit_model(
            minute, signal, five_fixture(minute.index[1]),
            "2026-01-05", "2026-01-06", "fixed_3r",
        )
        trade = result["trades"][0]
        self.assertEqual(trade["exit_reason"], "stop")
        self.assertLess(trade["net_dollars"], 0)

    def test_structure_trail_uses_completed_context_after_one_r(self):
        minute = minute_fixture([
            (100.0, 100.5, 99.8, 100.3),
            (100.3, 102.6, 100.2, 102.3),
            (102.3, 102.5, 100.3, 100.5),
            (100.5, 100.7, 100.4, 100.6),
        ])
        signal = execution_signal(minute.index[0], stop=98.0)
        result = run_exit_model(
            minute, signal, five_fixture(minute.index[2], low=100.5),
            "2026-01-05", "2026-01-06", "trail_5m_structure",
        )
        trade = result["trades"][0]
        self.assertEqual(trade["exit_reason"], "trailing_stop")
        self.assertGreaterEqual(trade["final_stop"], trade["entry_price"])
        self.assertTrue(trade["trail_activated"])

    def test_eod_drawdown_uses_closed_session_balances(self):
        trades = [
            {"ny_session": "2026-01-05", "net_dollars": 100.0},
            {"ny_session": "2026-01-06", "net_dollars": -150.0},
        ]
        self.assertEqual(calculate_eod_drawdown(trades), 150.0)

    def test_retrospective_coverage_gate_is_explicit(self):
        minute = minute_fixture([
            (100.0, 101.0, 99.8, 100.5),
            (100.5, 131.0, 100.4, 130.5),
        ])
        signal = execution_signal(minute.index[0], stop=95.0)
        result = run_exit_model(
            minute, signal, five_fixture(minute.index[1]),
            "2026-01-05", "2026-01-06", "fixed_30_point",
            eligible_dates=set(),
        )
        self.assertEqual(result["trades"], [])
        self.assertEqual(result["diagnostics"]["ineligible_coverage_date"], 1)


if __name__ == "__main__":
    unittest.main()

