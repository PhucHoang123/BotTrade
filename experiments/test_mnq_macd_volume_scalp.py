from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from experiments.mnq_macd_volume_scalp import (
    IMMEDIATE_CONSERVATIVE,
    IMMEDIATE_FAVORABLE,
    PRIMARY_POLICY,
    attach_indicators,
    build_bars,
    build_signals,
    closed_drawdown,
    eligible_cash_dates,
    profit_factor,
    resolve_bar,
    route_signals,
    summarize_trades,
)


def minute_fixture(index: pd.DatetimeIndex, price: float = 100.0) -> pd.DataFrame:
    return pd.DataFrame({
        "open": price,
        "high": price + 0.25,
        "low": price - 0.25,
        "close": price,
        "volume": 10,
        "instrument_id": 7,
        "eligible": True,
    }, index=index)


def signal_fixture(*fills: str, side: int = 1, timeframe: str = "1m") -> pd.DataFrame:
    stamps = pd.to_datetime(list(fills), utc=True)
    minutes = int(timeframe[:-1])
    return pd.DataFrame({
        "signal_id": np.arange(len(stamps)),
        "timeframe": timeframe,
        "signal_bar_open": stamps - pd.to_timedelta(minutes, unit="min"),
        "signal_time": stamps,
        "source_available_at": stamps,
        "prospective_fill_time": stamps,
        "side": side,
        "instrument_id": 7,
    })


def complete_day_fixture(date: str, *, premarket_hour: int = 8) -> pd.DataFrame:
    start = pd.Timestamp(f"{date} {premarket_hour:02d}:00", tz="America/New_York")
    end = pd.Timestamp(f"{date} 16:00", tz="America/New_York")
    return minute_fixture(pd.date_range(start, end, freq="min").tz_convert("UTC"))


def add_macd_cross_volume_spikes(minute: pd.DataFrame) -> pd.DataFrame:
    result = minute.copy()
    wave = 100 + np.sin(np.arange(len(result)) / 5)
    result["open"] = wave
    result["close"] = wave
    result["high"] = wave + 0.25
    result["low"] = wave - 0.25
    result["volume"] = 100
    enriched = attach_indicators(build_bars(result, 1))
    crosses = (
        enriched.prior_macd_line.le(enriched.prior_signal_line)
        & enriched.macd_line.gt(enriched.signal_line)
    ) | (
        enriched.prior_macd_line.ge(enriched.prior_signal_line)
        & enriched.macd_line.lt(enriched.signal_line)
    )
    local = enriched.index.tz_convert("America/New_York")
    cash = (local.hour * 60 + local.minute >= 9 * 60 + 30) & (
        local.hour * 60 + local.minute < 16 * 60 - 1
    )
    result.loc[enriched.index[crosses & cash], "volume"] = 1000
    return result


class MacdSignalTests(unittest.TestCase):
    def test_volume_sma20_includes_completed_current_bar(self):
        index = pd.date_range("2026-01-05T13:00:00Z", periods=30, freq="min")
        minute = minute_fixture(index)
        minute["volume"] = 1
        minute.iloc[19, minute.columns.get_loc("volume")] = 21
        enriched = attach_indicators(build_bars(minute, 1))
        self.assertEqual(enriched.volume_sma20.iloc[19], 2.0)

    def test_five_minute_bar_requires_five_contiguous_same_contract_minutes(self):
        index = pd.date_range("2026-01-05T14:30:00Z", periods=15, freq="min")
        minute = minute_fixture(index)
        minute = minute.drop(pd.Timestamp("2026-01-05T14:37:00Z"))
        minute.loc[pd.Timestamp("2026-01-05T14:42:00Z"), "instrument_id"] = 8
        bars = build_bars(minute, 5)
        self.assertTrue(bars.loc[pd.Timestamp("2026-01-05T14:30:00Z"), "eligible"])
        self.assertFalse(bars.loc[pd.Timestamp("2026-01-05T14:35:00Z"), "eligible"])
        self.assertFalse(bars.loc[pd.Timestamp("2026-01-05T14:40:00Z"), "eligible"])

    def test_signal_is_completed_bar_causal_and_fills_next_open(self):
        minute = add_macd_cross_volume_spikes(complete_day_fixture("2026-01-05"))
        signals, _ = build_signals(minute, 1, "2026-01-05", "2026-01-06")
        self.assertFalse(signals.empty)
        self.assertTrue(signals.signal_time.equals(signals.prospective_fill_time))
        self.assertTrue(signals.source_available_at.equals(signals.prospective_fill_time))
        self.assertTrue(
            (signals.prospective_fill_time - signals.signal_bar_open).eq(pd.Timedelta(minutes=1)).all()
        )
        self.assertTrue((signals.volume >= 1.5 * signals.volume_sma20).all())

    def test_five_minute_signal_fills_next_five_minute_boundary_open(self):
        minute = complete_day_fixture("2026-01-05", premarket_hour=6)
        bins = np.arange(len(minute)) // 5
        wave = 100 + np.sin(bins / 3)
        minute["open"] = wave
        minute["close"] = wave
        minute["high"] = wave + 0.25
        minute["low"] = wave - 0.25
        minute["volume"] = 20
        enriched = attach_indicators(build_bars(minute, 5))
        crosses = (
            enriched.prior_macd_line.le(enriched.prior_signal_line)
            & enriched.macd_line.gt(enriched.signal_line)
        ) | (
            enriched.prior_macd_line.ge(enriched.prior_signal_line)
            & enriched.macd_line.lt(enriched.signal_line)
        )
        local = enriched.index.tz_convert("America/New_York")
        clock = local.hour * 60 + local.minute
        candidates = enriched.index[crosses & (clock >= 9 * 60 + 30) & (clock < 15 * 60 + 55)]
        self.assertGreater(len(candidates), 0)
        for bar_open in candidates:
            minute.loc[
                (minute.index >= bar_open)
                & (minute.index < bar_open + pd.Timedelta(minutes=5)),
                "volume",
            ] = 1000
        signals, _ = build_signals(minute, 5, "2026-01-05", "2026-01-06")
        self.assertFalse(signals.empty)
        delay = signals.prospective_fill_time - signals.signal_bar_open
        self.assertTrue(delay.eq(pd.Timedelta(minutes=5)).all())
        self.assertTrue(signals.prospective_fill_time.isin(minute.index).all())
        self.assertTrue((signals.prospective_fill_time.dt.minute % 5 == 0).all())

    def test_future_mutation_does_not_change_prior_signals(self):
        minute = add_macd_cross_volume_spikes(complete_day_fixture("2026-01-05"))
        original, _ = build_signals(minute, 1, "2026-01-05", "2026-01-06")
        cutoff = pd.Timestamp("2026-01-05T17:30:00Z")
        self.assertTrue((original.prospective_fill_time < cutoff).any())
        changed = minute.copy()
        future = changed.index >= cutoff
        changed.loc[future, "close"] += 500
        changed.loc[future, "open"] = changed.loc[future, "close"]
        changed.loc[future, "high"] = changed.loc[future, "close"] + 0.25
        changed.loc[future, "low"] = changed.loc[future, "close"] - 0.25
        changed.loc[future, "volume"] = 1_000_000
        mutated, _ = build_signals(changed, 1, "2026-01-05", "2026-01-06")
        columns = list(original.columns)
        pd.testing.assert_frame_equal(
            original.loc[original.prospective_fill_time < cutoff, columns].reset_index(drop=True),
            mutated.loc[mutated.prospective_fill_time < cutoff, columns].reset_index(drop=True),
        )

    def test_signal_fill_must_be_before_1600_new_york(self):
        minute = add_macd_cross_volume_spikes(complete_day_fixture("2026-07-01"))
        signals, _ = build_signals(minute, 1, "2026-07-01", "2026-07-02")
        self.assertFalse(signals.empty)
        local = pd.DatetimeIndex(signals.prospective_fill_time).tz_convert("America/New_York")
        self.assertTrue(((local.hour * 60 + local.minute) < 16 * 60).all())

    def test_only_complete_same_contract_cash_dates_are_admitted(self):
        complete = complete_day_fixture("2026-01-05", premarket_hour=9)
        dates = eligible_cash_dates(complete, "2026-01-05", "2026-01-06")
        self.assertEqual(list(dates), [pd.Timestamp("2026-01-05")])
        missing = complete.drop(pd.Timestamp("2026-01-05T17:00:00Z"))
        self.assertTrue(eligible_cash_dates(missing, "2026-01-05", "2026-01-06").empty)
        rolled = complete.copy()
        rolled.loc[pd.Timestamp("2026-01-05T18:00:00Z"), "instrument_id"] = 8
        self.assertTrue(eligible_cash_dates(rolled, "2026-01-05", "2026-01-06").empty)


class IntrabarDecisionTests(unittest.TestCase):
    def test_primary_trigger_activates_only_for_next_minute(self):
        decision = resolve_bar(
            side=1, open_price=100.25, high=101.00, low=100.00,
            entry_fill=100.25, target=101.75, initial_stop=99.25,
            breakeven_active=False, policy=PRIMARY_POLICY,
        )
        self.assertIsNone(decision.exit_reason)
        self.assertTrue(decision.breakeven_active_next)

    def test_immediate_bounds_bracket_trigger_bar_ordering(self):
        conservative = resolve_bar(
            side=1, open_price=100.25, high=101.00, low=100.00,
            entry_fill=100.25, target=101.75, initial_stop=99.25,
            breakeven_active=False, policy=IMMEDIATE_CONSERVATIVE,
        )
        favorable = resolve_bar(
            side=1, open_price=100.25, high=101.00, low=100.00,
            entry_fill=100.25, target=101.75, initial_stop=99.25,
            breakeven_active=False, policy=IMMEDIATE_FAVORABLE,
        )
        self.assertEqual(conservative.exit_reason, "breakeven")
        self.assertIsNone(favorable.exit_reason)
        self.assertTrue(conservative.ambiguous and favorable.ambiguous)

    def test_stop_first_collision_and_favorable_sensitivity(self):
        conservative = resolve_bar(
            side=1, open_price=100.25, high=102.0, low=99.0,
            entry_fill=100.25, target=101.75, initial_stop=99.25,
            breakeven_active=False, policy=PRIMARY_POLICY,
        )
        favorable = resolve_bar(
            side=1, open_price=100.25, high=102.0, low=99.0,
            entry_fill=100.25, target=101.75, initial_stop=99.25,
            breakeven_active=False, policy=IMMEDIATE_FAVORABLE,
        )
        self.assertEqual(conservative.exit_reason, "initial_stop")
        self.assertEqual(favorable.exit_reason, "target")


class MacdExecutionTests(unittest.TestCase):
    def test_baseline_target_explicit_fills_and_cost_reconcile(self):
        index = pd.date_range("2026-01-05T14:31:00Z", periods=3, freq="min")
        minute = minute_fixture(index)
        minute.loc[index[0], ["open", "high", "low", "close"]] = [100, 101.0, 100, 100.75]
        minute.loc[index[1], ["open", "high", "low", "close"]] = [100.75, 102, 100.5, 101.75]
        trades, diagnostics = route_signals(
            minute, signal_fixture("2026-01-05T14:31:00Z"),
            slippage_points=0.25, policy=PRIMARY_POLICY,
        )
        self.assertEqual(diagnostics["filled"], 1)
        trade = trades.iloc[0]
        self.assertEqual(trade.entry_fill, 100.25)
        self.assertEqual(trade.target_order, 101.75)
        self.assertEqual(trade.exit_fill, 101.50)
        self.assertEqual(trade.reference_gross_pnl, 3.50)
        self.assertEqual(trade.fill_gross_pnl, 2.50)
        self.assertEqual(trade.commission_dollars, 1.00)
        self.assertEqual(trade.modeled_cost_dollars, 2.00)
        self.assertEqual(trade.net_pnl, 1.50)

    def test_next_minute_breakeven_still_loses_costs(self):
        index = pd.date_range("2026-01-05T14:31:00Z", periods=3, freq="min")
        minute = minute_fixture(index)
        minute.loc[index[0], ["open", "high", "low", "close"]] = [100, 101.0, 100, 100.75]
        minute.loc[index[1], ["open", "high", "low", "close"]] = [100.75, 101.0, 100.0, 100.25]
        trades, _ = route_signals(
            minute, signal_fixture("2026-01-05T14:31:00Z"),
            slippage_points=0.25, policy=PRIMARY_POLICY,
        )
        trade = trades.iloc[0]
        self.assertEqual(trade.exit_reason, "breakeven")
        self.assertEqual(trade.exit_reference, 100.25)
        self.assertEqual(trade.exit_fill, 100.00)
        self.assertEqual(trade.net_pnl, -1.50)

    def test_stop_collision_is_initial_stop_with_adverse_exit_fill(self):
        index = pd.date_range("2026-01-05T14:31:00Z", periods=2, freq="min")
        minute = minute_fixture(index)
        minute.loc[index[0], ["open", "high", "low", "close"]] = [100, 102, 99, 100]
        trades, _ = route_signals(
            minute, signal_fixture("2026-01-05T14:31:00Z"),
            slippage_points=0.25, policy=PRIMARY_POLICY,
        )
        trade = trades.iloc[0]
        self.assertEqual(trade.exit_reason, "initial_stop")
        self.assertEqual(trade.exit_reference, 99.25)
        self.assertEqual(trade.exit_fill, 99.00)
        self.assertEqual(trade.net_pnl, -3.50)

    def test_signal_at_exit_minute_is_discarded_without_queue(self):
        index = pd.date_range("2026-01-05T14:31:00Z", periods=4, freq="min")
        minute = minute_fixture(index)
        minute.loc[index[0], ["open", "high", "low", "close"]] = [100, 101, 100, 100.75]
        minute.loc[index[1], ["open", "high", "low", "close"]] = [100.75, 102, 100.5, 101.75]
        trades, diagnostics = route_signals(
            minute,
            signal_fixture("2026-01-05T14:31:00Z", "2026-01-05T14:32:00Z"),
            slippage_points=0.25, policy=PRIMARY_POLICY,
        )
        self.assertEqual(len(trades), 1)
        self.assertEqual(diagnostics["position_busy_no_queue"], 1)

    def test_1600_open_flat_ignores_1600_bar_extremes(self):
        index = pd.date_range("2026-01-05T20:59:00Z", periods=2, freq="min")
        minute = minute_fixture(index)
        minute.loc[index[0], ["open", "high", "low", "close"]] = [100, 100.5, 100, 100.25]
        minute.loc[index[1], ["open", "high", "low", "close"]] = [101, 200, 1, 150]
        trades, _ = route_signals(
            minute, signal_fixture("2026-01-05T20:59:00Z"),
            slippage_points=0.25, policy=PRIMARY_POLICY,
        )
        trade = trades.iloc[0]
        self.assertEqual(trade.exit_reason, "session_flat_1600_open")
        self.assertEqual(trade.exit_reference, 101.0)
        self.assertEqual(trade.exit_fill, 100.75)

    def test_short_target_uses_symmetric_adverse_slippage(self):
        index = pd.date_range("2026-01-05T14:31:00Z", periods=2, freq="min")
        minute = minute_fixture(index)
        minute.loc[index[0], ["open", "high", "low", "close"]] = [100, 100, 98, 98.5]
        trades, _ = route_signals(
            minute, signal_fixture("2026-01-05T14:31:00Z", side=-1),
            slippage_points=0.25, policy=PRIMARY_POLICY,
        )
        trade = trades.iloc[0]
        self.assertEqual(trade.entry_fill, 99.75)
        self.assertEqual(trade.target_order, 98.25)
        self.assertEqual(trade.exit_fill, 98.50)
        self.assertEqual(trade.net_pnl, 1.50)

    def test_long_and_short_target_gaps_get_no_price_improvement(self):
        index = pd.date_range("2026-01-05T14:31:00Z", periods=2, freq="min")
        cases = (
            (
                1,
                [[100, 100.5, 99.75, 100], [102, 102.25, 101.75, 102]],
                101.75,
                101.50,
            ),
            (
                -1,
                [[100, 100.25, 99.5, 100], [98, 98.25, 97.75, 98]],
                98.25,
                98.50,
            ),
        )
        for side, prices, expected_reference, expected_fill in cases:
            with self.subTest(side=side):
                minute = minute_fixture(index)
                minute.loc[:, ["open", "high", "low", "close"]] = prices
                trades, _ = route_signals(
                    minute, signal_fixture("2026-01-05T14:31:00Z", side=side),
                    slippage_points=0.25, policy=PRIMARY_POLICY,
                )
                trade = trades.iloc[0]
                self.assertEqual(trade.exit_reason, "target")
                self.assertEqual(trade.exit_reference, expected_reference)
                self.assertEqual(trade.exit_fill, expected_fill)

    def test_long_gap_stop_applies_slippage_beyond_gap_open(self):
        index = pd.date_range("2026-01-05T14:31:00Z", periods=2, freq="min")
        minute = minute_fixture(index)
        minute.loc[index[0], ["open", "high", "low", "close"]] = [100, 100.5, 99.75, 100]
        minute.loc[index[1], ["open", "high", "low", "close"]] = [98.5, 99, 98, 98.75]
        trades, _ = route_signals(
            minute, signal_fixture("2026-01-05T14:31:00Z"),
            slippage_points=0.25, policy=PRIMARY_POLICY,
        )
        trade = trades.iloc[0]
        self.assertEqual(trade.exit_reason, "initial_stop")
        self.assertEqual(trade.exit_reference, 98.5)
        self.assertEqual(trade.exit_fill, 98.25)
        self.assertEqual(trade.net_pnl, -5.0)

    def test_short_gap_stop_applies_slippage_beyond_gap_open(self):
        index = pd.date_range("2026-01-05T14:31:00Z", periods=2, freq="min")
        minute = minute_fixture(index)
        minute.loc[index[0], ["open", "high", "low", "close"]] = [100, 100.25, 99.5, 100]
        minute.loc[index[1], ["open", "high", "low", "close"]] = [101.5, 102, 101, 101.75]
        trades, _ = route_signals(
            minute, signal_fixture("2026-01-05T14:31:00Z", side=-1),
            slippage_points=0.25, policy=PRIMARY_POLICY,
        )
        trade = trades.iloc[0]
        self.assertEqual(trade.exit_reason, "initial_stop")
        self.assertEqual(trade.exit_reference, 101.5)
        self.assertEqual(trade.exit_fill, 101.75)
        self.assertEqual(trade.net_pnl, -5.0)


class MacdMetricTests(unittest.TestCase):
    def test_profit_factor_and_closed_drawdown(self):
        self.assertAlmostEqual(profit_factor([1.5, -3.5, 1.5]), 3 / 3.5)
        self.assertEqual(closed_drawdown([1.5, -3.5, 1.5]), 3.5)

    def test_summary_counts_scratches_as_nonwins(self):
        trades = pd.DataFrame({
            "entry_time": pd.to_datetime(["2026-01-05T15:00Z", "2026-01-06T15:00Z"]),
            "entry_date_et": ["2026-01-05", "2026-01-06"],
            "exit_reason": ["target", "breakeven"],
            "ambiguous_bars": [0, 0],
            "reference_gross_pnl": [3.5, 0.5],
            "fill_gross_pnl": [2.5, -0.5],
            "modeled_cost_dollars": [2.0, 2.0],
            "nominal_round_trip_cost": [2.0, 2.0],
            "net_pnl": [1.5, -1.5],
            "mfe_points": [1.5, 0.75],
            "mae_points": [0.0, -0.25],
        })
        result = summarize_trades(
            trades, pd.DatetimeIndex(["2026-01-05", "2026-01-06"]),
            timeframe="1m", policy=PRIMARY_POLICY,
            scenario="baseline_$2", slippage_points=0.25,
        )
        self.assertEqual(result["trades"], 2)
        self.assertEqual(result["win_rate"], 50.0)
        self.assertEqual(result["target_exits"], 1)
        self.assertEqual(result["breakeven_exits"], 1)
        self.assertEqual(result["net_pnl"], 0.0)


if __name__ == "__main__":
    unittest.main()
