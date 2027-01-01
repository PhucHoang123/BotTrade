from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from experiments.mnq_15m_displacement_pullback import (
    build_signals,
    build_zones,
    entry_session,
    run_backtest,
)


def context_fixture(*, valid_rejection: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    available = pd.date_range("2026-01-05T06:45:00Z", periods=22, freq="15min")
    open_ = np.where(np.arange(len(available)) % 2 == 0, 96.0, 97.0)
    close = np.where(np.arange(len(available)) % 2 == 0, 97.0, 96.0)
    high = np.full(len(available), 98.0)
    low = np.full(len(available), 95.0)
    open_[-2], close[-2], high[-2], low[-2] = 100.0, 99.0, 101.0, 98.0
    open_[-1], close[-1], high[-1], low[-1] = 99.0, 104.0, 105.0, 98.5
    fifteen = pd.DataFrame({
        "bar_start": available - pd.Timedelta(minutes=15),
        "open": open_, "high": high, "low": low, "close": close,
        "instrument_id": 7, "eligible": True, "segment": 1,
    }, index=available)

    minute_index = pd.date_range("2026-01-04T23:00:00Z", "2026-01-05T12:05:00Z", freq="min")
    minute = pd.DataFrame({
        "open": 95.0, "high": 95.25, "low": 94.75, "close": 95.0,
        "volume": 10, "instrument_id": 7, "eligible": True,
    }, index=minute_index)
    if valid_rejection:
        minute.loc[pd.Timestamp("2026-01-05T12:00:00Z"), ["open", "high", "low", "close"]] = [
            99.0, 101.5, 99.0, 101.25,
        ]
    else:
        minute.loc[pd.Timestamp("2026-01-05T12:00:00Z"), ["open", "high", "low", "close"]] = [
            100.0, 100.5, 99.0, 99.25,
        ]
    minute.loc[pd.Timestamp("2026-01-05T12:01:00Z"), ["open", "high", "low", "close"]] = [
        101.25, 102.25, 101.0, 102.0,
    ]
    # A later textbook-looking retest must not revive a failed first touch.
    minute.loc[pd.Timestamp("2026-01-05T12:02:00Z"), ["open", "high", "low", "close"]] = [
        99.0, 101.5, 99.0, 101.25,
    ]
    minute.loc[pd.Timestamp("2026-01-05T12:03:00Z"), ["open", "high", "low", "close"]] = [
        101.25, 102.25, 101.0, 102.0,
    ]

    hour_index = pd.date_range("2026-01-04T23:00:00Z", "2026-01-05T12:00:00Z", freq="h")
    hourly = pd.DataFrame({
        "close": 110.0, "ema20": 100.0, "instrument_id": 7, "eligible": True,
    }, index=hour_index)
    return minute, fifteen, hourly


def execution_signal(
    stop: float = 99.0,
    fill: str = "2026-01-05T12:02:00Z",
    side: int = 1,
) -> pd.DataFrame:
    return pd.DataFrame([{
        "prospective_fill_time": pd.Timestamp(fill),
        "side": side,
        "instrument_id": 7,
        "stop": stop,
        "entry_session": "New York",
        "zone_id": 1,
    }])


class DisplacementSignalTests(unittest.TestCase):
    def test_completed_displacement_builds_expected_zone(self):
        _, fifteen, _ = context_fixture()
        zones = build_zones(fifteen, "2026-01-05", "2026-01-06")
        self.assertEqual(len(zones), 1)
        zone = zones.iloc[0]
        self.assertEqual(zone.side, 1)
        self.assertEqual(zone.created_at, pd.Timestamp("2026-01-05T12:00:00Z"))
        self.assertEqual(zone.zone_low, 98.0)
        self.assertEqual(zone.zone_high, 101.0)

    def test_first_retest_and_confirmation_fill_next_open(self):
        minute, fifteen, hourly = context_fixture()
        signals, diagnostics = build_signals(
            minute, fifteen, hourly, "2026-01-05", "2026-01-06"
        )
        self.assertEqual(diagnostics["signals"], 1)
        signal = signals.iloc[0]
        self.assertEqual(
            signal.prospective_fill_time, pd.Timestamp("2026-01-05T12:02:00Z")
        )
        self.assertEqual(signal.retest_bar_open, pd.Timestamp("2026-01-05T12:00:00Z"))
        self.assertEqual(signal.confirmation_bar_open, pd.Timestamp("2026-01-05T12:01:00Z"))
        self.assertEqual(signal.stop, 97.5)
        self.assertEqual(signal.entry_session, "New York")

    def test_failed_first_touch_cannot_use_later_retest(self):
        minute, fifteen, hourly = context_fixture(valid_rejection=False)
        signals, diagnostics = build_signals(
            minute, fifteen, hourly, "2026-01-05", "2026-01-06"
        )
        self.assertTrue(signals.empty)
        self.assertEqual(diagnostics["failed_rejection"], 1)

    def test_missing_first_post_displacement_minute_invalidates_zone(self):
        minute, fifteen, hourly = context_fixture()
        minute = minute.drop(pd.Timestamp("2026-01-05T12:00:00Z"))
        signals, diagnostics = build_signals(
            minute, fifteen, hourly, "2026-01-05", "2026-01-06"
        )
        self.assertTrue(signals.empty)
        self.assertEqual(diagnostics["first_retest_outside_coverage"], 1)

    def test_prior_ineligible_minute_invalidates_later_session_vwap(self):
        minute, fifteen, hourly = context_fixture()
        minute.loc[pd.Timestamp("2026-01-05T11:55:00Z"), "eligible"] = False
        signals, diagnostics = build_signals(
            minute, fifteen, hourly, "2026-01-05", "2026-01-06"
        )
        self.assertTrue(signals.empty)
        self.assertEqual(diagnostics["trend_or_vwap_rejected"], 1)

    def test_missing_latest_hour_cannot_fall_back_to_stale_context(self):
        minute, fifteen, hourly = context_fixture()
        hourly = hourly.drop(pd.Timestamp("2026-01-05T12:00:00Z"))
        signals, diagnostics = build_signals(
            minute, fifteen, hourly, "2026-01-05", "2026-01-06"
        )
        self.assertTrue(signals.empty)
        self.assertEqual(diagnostics["trend_or_vwap_rejected"], 1)

    def test_future_15m_mutation_does_not_change_completed_zone(self):
        _, fifteen, _ = context_fixture()
        original = build_zones(fifteen, "2026-01-05", "2026-01-06")
        future = fifteen.copy()
        future.loc[pd.Timestamp("2026-01-05T12:00:00Z") + pd.Timedelta(minutes=15)] = future.iloc[-1]
        future = future.sort_index()
        changed = build_zones(future, "2026-01-05", "2026-01-06")
        cutoff = pd.Timestamp("2026-01-05T12:00:00Z")
        pd.testing.assert_frame_equal(
            original.loc[original.created_at <= cutoff].reset_index(drop=True),
            changed.loc[changed.created_at <= cutoff].reset_index(drop=True),
        )

    def test_dst_aware_entry_windows(self):
        self.assertEqual(entry_session(pd.Timestamp("2026-03-30T07:00:00Z")), "London")
        self.assertIsNone(entry_session(pd.Timestamp("2026-03-30T06:59:00Z")))
        self.assertEqual(entry_session(pd.Timestamp("2026-07-01T11:00:00Z")), "New York")


class DisplacementExecutionTests(unittest.TestCase):
    def test_three_contract_target_costs_reconcile(self):
        index = pd.date_range("2026-01-05T12:02:00Z", periods=2, freq="min")
        minute = pd.DataFrame({
            "open": [100.0, 100.0], "high": [103.0, 100.0],
            "low": [100.0, 100.0], "close": [102.75, 100.0],
            "instrument_id": 7, "eligible": True,
        }, index=index)
        result = run_backtest(
            minute, execution_signal(), "2026-01-05T12:00:00",
            "2026-01-05T13:00:00", 2.0,
        )
        self.assertIsNone(result["error"])
        trade = result["trades"].iloc[0]
        self.assertEqual(trade.quantity, 3)
        self.assertEqual(trade.exit_reason, "target")
        self.assertEqual(trade.gross_before_costs, 16.5)
        self.assertEqual(trade.commission_dollars, 3.0)
        self.assertEqual(trade.slippage_dollars, 3.0)
        self.assertEqual(trade.net_dollars, 10.5)

    def test_same_bar_stop_wins_over_target(self):
        index = pd.date_range("2026-01-05T12:02:00Z", periods=2, freq="min")
        minute = pd.DataFrame({
            "open": [100.0, 100.0], "high": [103.0, 100.0],
            "low": [98.5, 100.0], "close": [100.0, 100.0],
            "instrument_id": 7, "eligible": True,
        }, index=index)
        result = run_backtest(
            minute, execution_signal(), "2026-01-05T12:00:00",
            "2026-01-05T13:00:00", 2.0,
        )
        trade = result["trades"].iloc[0]
        self.assertEqual(trade.exit_reason, "stop")
        self.assertEqual(trade.gross_before_costs, -6.0)
        self.assertEqual(trade.net_dollars, -12.0)
        self.assertEqual(result["marked_max_drawdown"], 12.0)

    def test_target_gap_exits_before_later_bar_stop_for_both_directions(self):
        index = pd.date_range("2026-01-05T12:02:00Z", periods=3, freq="min")
        cases = (
            (
                1,
                99.0,
                pd.DataFrame({
                    "open": [100.0, 103.0, 100.0],
                    "high": [101.0, 103.0, 100.0],
                    "low": [99.5, 98.0, 100.0],
                    "close": [100.0, 100.0, 100.0],
                    "instrument_id": 7,
                    "eligible": True,
                }, index=index),
            ),
            (
                -1,
                101.0,
                pd.DataFrame({
                    "open": [100.0, 97.0, 100.0],
                    "high": [100.5, 102.0, 100.0],
                    "low": [99.0, 96.0, 100.0],
                    "close": [100.0, 100.0, 100.0],
                    "instrument_id": 7,
                    "eligible": True,
                }, index=index),
            ),
        )
        for side, stop, minute in cases:
            with self.subTest(side=side):
                result = run_backtest(
                    minute,
                    execution_signal(stop=stop, side=side),
                    "2026-01-05T12:00:00",
                    "2026-01-05T13:00:00",
                    2.0,
                )
                trade = result["trades"].iloc[0]
                self.assertEqual(trade.exit_reason, "target")
                self.assertEqual(trade.exit_time, "2026-01-05T12:03:00+00:00")
                self.assertEqual(trade.net_dollars, 10.5)

    def test_marked_drawdown_uses_observed_extremes_without_break_even_invention(self):
        index = pd.date_range("2026-01-05T12:02:00Z", periods=4, freq="min")
        minute = pd.DataFrame({
            "open": [100.0, 100.75, 103.0, 100.0],
            "high": [100.5, 101.0, 103.0, 100.0],
            "low": [100.0, 100.5, 98.0, 100.0],
            "close": [100.25, 100.75, 100.0, 100.0],
            "instrument_id": 7,
            "eligible": True,
        }, index=index)
        result = run_backtest(
            minute,
            execution_signal(),
            "2026-01-05T12:00:00",
            "2026-01-05T13:00:00",
            2.0,
        )
        self.assertEqual(result["trades"].iloc[0].exit_reason, "target")
        self.assertEqual(result["marked_max_drawdown"], 3.0)

    def test_fill_adjusted_stop_above_ten_points_is_skipped(self):
        index = pd.date_range("2026-01-05T12:02:00Z", periods=2, freq="min")
        minute = pd.DataFrame({
            "open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0,
            "instrument_id": 7, "eligible": True,
        }, index=index)
        result = run_backtest(
            minute, execution_signal(stop=89.0), "2026-01-05T12:00:00",
            "2026-01-05T13:00:00", 2.0,
        )
        self.assertTrue(result["trades"].empty)
        self.assertEqual(result["diagnostics"]["invalid_stop_width"], 1)

    def test_position_is_flattened_at_1645_before_bar_extremes(self):
        index = pd.date_range("2026-01-05T18:00:00Z", "2026-01-05T21:45:00Z", freq="min")
        minute = pd.DataFrame({
            "open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0,
            "instrument_id": 7, "eligible": True,
        }, index=index)
        minute.loc[pd.Timestamp("2026-01-05T21:45:00Z"), ["high", "low"]] = [110.0, 90.0]
        result = run_backtest(
            minute,
            execution_signal(stop=95.0, fill="2026-01-05T18:00:00Z"),
            "2026-01-05T17:59:00", "2026-01-05T22:00:00", 2.0,
        )
        trade = result["trades"].iloc[0]
        self.assertEqual(trade.exit_reason, "session_cutoff")
        self.assertEqual(trade.exit_time, "2026-01-05T21:45:00+00:00")


if __name__ == "__main__":
    unittest.main()
