from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from experiments.run_mnq_literature_edge_cycle import (
    BASELINE_SLIPPAGE,
    MOMENTUM_1530,
    MOMENTUM_FAMILY,
    MOMENTUM_PRIMARY_VARIANT,
    PERIODS,
    SLIPPAGE_SCENARIOS,
    VARIANTS,
    VWAP_15R,
    VWAP_20R,
    VWAP_FAMILY,
    _bootstrap_lower_bound,
    eligible_cash_dates,
    eligible_universe,
    execute_variant,
    gate_board,
    tick,
)


def minute_fixture(start: str, periods: int) -> pd.DataFrame:
    index = pd.date_range(start, periods=periods, freq="min")
    return pd.DataFrame({
        "open": 100.0,
        "high": 100.25,
        "low": 99.75,
        "close": 100.0,
        "volume": 10,
        "instrument_id": 7,
        "eligible": True,
    }, index=index)


def vwap_opportunity(
    fill: str = "2024-01-02T20:00:00Z",
    opportunity_id: int = 1,
    *,
    source_equals_fill: bool = False,
) -> dict:
    stamp = pd.Timestamp(fill)
    return {
        "opportunity_id": opportunity_id,
        "prospective_fill_time": stamp,
        "signal_bar_open": stamp - pd.Timedelta(minutes=1),
        "family": VWAP_FAMILY,
        "strategy_id": "fixture",
        "side": 1,
        "direction": "long",
        "stop": 99.0,
        "instrument_id": 7,
        "source_available_at": stamp if source_equals_fill else stamp - pd.Timedelta(minutes=1),
    }


def momentum_opportunity(fill: str = "2024-01-02T20:30:00Z") -> dict:
    stamp = pd.Timestamp(fill)
    return {
        "opportunity_id": 9,
        "prospective_fill_time": stamp,
        "signal_bar_open": stamp - pd.Timedelta(hours=5, minutes=30),
        "family": MOMENTUM_FAMILY,
        "strategy_id": "fixture",
        "side": 1,
        "direction": "long",
        "stop": 95.0,
        "instrument_id": 7,
        "source_available_at": stamp - pd.Timedelta(hours=5, minutes=30),
        "planned_exit_time": stamp + pd.Timedelta(minutes=30),
        "direction_variant": MOMENTUM_PRIMARY_VARIANT,
    }


class LiteratureRunnerExecutionTests(unittest.TestCase):
    def test_tick_rounding_is_directional(self):
        self.assertEqual(tick(100.13, direction="down"), 100.0)
        self.assertEqual(tick(100.13, direction="up"), 100.25)
        self.assertEqual(tick(100.13), 100.25)

    def test_stop_wins_same_minute_collision(self):
        minute = minute_fixture("2024-01-02T20:00:00Z", 31)
        minute.iloc[0, minute.columns.get_loc("high")] = 102.0
        minute.iloc[0, minute.columns.get_loc("low")] = 98.0
        trades, diagnostics = execute_variant(
            minute, pd.DataFrame([vwap_opportunity()]), VWAP_15R
        )
        self.assertEqual(diagnostics["filled"], 1)
        trade = trades.iloc[0]
        self.assertEqual(trade.exit_reason, "stop")
        self.assertEqual(trade.exit_market_price, 99.0)
        self.assertEqual(trade.exit_price, 98.75)
        self.assertEqual(trade.gross_before_costs, -2.0)
        self.assertEqual(trade.net_dollars, -4.0)

    def test_vwap_source_available_at_fill_is_causal(self):
        minute = minute_fixture("2024-01-02T20:00:00Z", 31)
        trades, diagnostics = execute_variant(
            minute,
            pd.DataFrame([vwap_opportunity(source_equals_fill=True)]),
            VWAP_15R,
        )
        self.assertEqual(len(trades), 1)
        self.assertEqual(diagnostics["noncausal"], 0)

    def test_gap_open_is_used_for_stops_and_targets(self):
        cases = ((98.0, "stop", 97.75), (103.0, "target", 102.75))
        for gap_open, reason, expected in cases:
            with self.subTest(reason=reason):
                minute = minute_fixture("2024-01-02T20:00:00Z", 31)
                minute.loc[pd.Timestamp("2024-01-02T20:01:00Z"), ["open", "high", "low", "close"]] = [
                    gap_open, gap_open, gap_open, gap_open,
                ]
                if reason == "target":
                    # The target gap wins at the open even if the same minute
                    # later trades through the stop.
                    minute.loc[pd.Timestamp("2024-01-02T20:01:00Z"), "low"] = 98.0
                trades, _ = execute_variant(
                    minute, pd.DataFrame([vwap_opportunity()]), VWAP_15R
                )
                trade = trades.iloc[0]
                self.assertEqual(trade.exit_reason, reason)
                self.assertEqual(trade.exit_price, expected)

    def test_slippage_changes_fill_adjusted_target_geometry(self):
        minute = minute_fixture("2024-01-02T20:00:00Z", 31)
        minute.iloc[0, minute.columns.get_loc("high")] = 103.0
        baseline, _ = execute_variant(
            minute, pd.DataFrame([vwap_opportunity()]), VWAP_15R,
            slippage_points_per_side=0.25,
        )
        severe, _ = execute_variant(
            minute, pd.DataFrame([vwap_opportunity()]), VWAP_15R,
            slippage_points_per_side=1.0,
        )
        self.assertEqual(baseline.exit_reason.iloc[0], "target")
        self.assertEqual(severe.exit_reason.iloc[0], "time")
        self.assertEqual(baseline.target.iloc[0], 102.75)
        self.assertEqual(severe.target.iloc[0], 106.5)

    def test_marked_offsets_do_not_invent_break_even(self):
        minute = minute_fixture("2024-01-02T20:00:00Z", 31)
        minute.loc[:, ["open", "high", "low", "close"]] = [99.75, 100.0, 99.5, 99.75]
        minute.iloc[0, minute.columns.get_loc("open")] = 100.0
        opportunity = vwap_opportunity()
        opportunity["stop"] = 95.0
        trades, _ = execute_variant(minute, pd.DataFrame([opportunity]), VWAP_20R)
        offsets = trades.marked_offsets.iloc[0]
        self.assertTrue(all(value < 0 for value in offsets))

    def test_incomplete_or_contract_crossing_path_is_rejected(self):
        cases = []
        missing = minute_fixture("2024-01-02T20:00:00Z", 31).drop(
            pd.Timestamp("2024-01-02T20:10:00Z")
        )
        cases.append(missing)
        rolled = minute_fixture("2024-01-02T20:00:00Z", 31)
        rolled.loc[pd.Timestamp("2024-01-02T20:10:00Z"), "instrument_id"] = 8
        cases.append(rolled)
        ineligible = minute_fixture("2024-01-02T20:00:00Z", 31)
        ineligible.loc[pd.Timestamp("2024-01-02T20:10:00Z"), "eligible"] = False
        cases.append(ineligible)
        for minute in cases:
            with self.subTest(rows=len(minute)):
                trades, diagnostics = execute_variant(
                    minute, pd.DataFrame([vwap_opportunity()]), VWAP_20R
                )
                self.assertTrue(trades.empty)
                self.assertEqual(diagnostics["incomplete_path"], 1)

    def test_one_open_position_skips_overlapping_signal(self):
        minute = minute_fixture("2024-01-02T20:00:00Z", 41)
        opportunities = pd.DataFrame([
            vwap_opportunity(opportunity_id=1),
            vwap_opportunity("2024-01-02T20:10:00Z", opportunity_id=2),
        ])
        trades, diagnostics = execute_variant(minute, opportunities, VWAP_15R)
        self.assertEqual(len(trades), 1)
        self.assertEqual(diagnostics["position_busy"], 1)

    def test_vwap_time_exit_occurs_at_thirty_minute_open(self):
        minute = minute_fixture("2024-01-02T20:00:00Z", 31)
        minute.iloc[-1, minute.columns.get_loc("open")] = 100.5
        trades, _ = execute_variant(
            minute, pd.DataFrame([vwap_opportunity()]), VWAP_20R
        )
        trade = trades.iloc[0]
        self.assertEqual(trade.exit_reason, "time")
        self.assertEqual(trade.exit_time, pd.Timestamp("2024-01-02T20:30:00Z"))
        self.assertEqual(trade.exit_market_price, 100.5)
        self.assertEqual(trade.exit_price, 100.25)

    def test_exact_cash_momentum_schedule_uses_1600_open(self):
        minute = minute_fixture("2024-01-02T20:30:00Z", 31)
        minute.iloc[-1, minute.columns.get_loc("open")] = 105.0
        trades, diagnostics = execute_variant(
            minute, pd.DataFrame([momentum_opportunity()]), MOMENTUM_1530
        )
        self.assertEqual(diagnostics["filled"], 1)
        trade = trades.iloc[0]
        self.assertEqual(trade.exit_reason, "cash_close")
        self.assertEqual(trade.holding_minutes, 30.0)
        self.assertEqual(trade.gross_before_costs, 10.0)

    def test_momentum_ignores_diagnostic_direction_rows(self):
        primary = momentum_opportunity()
        diagnostic = dict(primary)
        diagnostic["opportunity_id"] = 10
        diagnostic["direction_variant"] = "OPENING_30M"
        trades, diagnostics = execute_variant(
            minute_fixture("2024-01-02T20:30:00Z", 31),
            pd.DataFrame([primary, diagnostic]),
            MOMENTUM_1530,
        )
        self.assertEqual(len(trades), 1)
        self.assertEqual(diagnostics["candidate_rows"], 1)


class LiteratureRunnerMetricsTests(unittest.TestCase):
    def test_cost_scenarios_are_two_three_and_five_dollars(self):
        minute = minute_fixture("2024-01-02T20:00:00Z", 31)
        frames = [execute_variant(
            minute, pd.DataFrame([vwap_opportunity()]), VWAP_15R,
            slippage_points_per_side=slippage,
        )[0] for slippage in SLIPPAGE_SCENARIOS]
        expanded = pd.concat(frames, ignore_index=True)
        self.assertEqual(expanded.modeled_costs.tolist(), [2.0, 3.0, 5.0])
        baseline = expanded.loc[expanded.slippage_points_per_side.eq(BASELINE_SLIPPAGE)].iloc[0]
        self.assertAlmostEqual(
            baseline.net_dollars,
            baseline.gross_before_costs - baseline.modeled_costs,
        )

    def test_eligible_dates_require_complete_cash_path(self):
        complete = minute_fixture("2024-01-02T14:30:00Z", 391)
        incomplete = minute_fixture("2024-01-03T14:30:00Z", 391)
        incomplete.loc[pd.Timestamp("2024-01-03T18:00:00Z"), "eligible"] = False
        invalid_contract = minute_fixture("2024-01-04T14:30:00Z", 391)
        invalid_contract.loc[pd.Timestamp("2024-01-04T18:00:00Z"), "instrument_id"] = np.nan
        minute = pd.concat([complete, incomplete, invalid_contract])
        dates = eligible_cash_dates(minute, "2024-01-01", "2024-01-05")
        self.assertEqual(dates, ["2024-01-02"])

    def test_candidate_universe_matches_complete_day_denominator(self):
        opportunities = pd.DataFrame([
            vwap_opportunity("2024-01-02T20:00:00Z", 1),
            vwap_opportunity("2024-01-03T20:00:00Z", 2),
        ])
        chosen, keep = eligible_universe(opportunities, ["2024-01-02"])
        self.assertEqual(chosen.opportunity_id.tolist(), [1])
        self.assertEqual(keep.tolist(), [True, False])

    def test_bootstrap_is_fixed_seed_and_includes_zero_trade_days(self):
        trades = pd.DataFrame({
            "entry_time": [pd.Timestamp("2024-01-02T20:00:00Z")],
            "net_dollars": [10.0],
        })
        dates = pd.bdate_range("2024-01-02", periods=20).strftime("%Y-%m-%d").tolist()
        first = _bootstrap_lower_bound(trades, dates, seed=123)
        second = _bootstrap_lower_bound(trades, dates, seed=123)
        self.assertEqual(first, second)
        self.assertEqual(first, 0.0)

    def test_gate_fails_when_frozen_2025_is_negative(self):
        rows = []
        for variant in VARIANTS:
            for slippage in SLIPPAGE_SCENARIOS:
                for period, _, _ in PERIODS:
                    validation = period == "2025"
                    rows.append({
                        "variant": variant,
                        "slippage_points_per_side": slippage,
                        "period": period,
                        "trades": 300 if period != "2022-2024" else 900,
                        "trades_per_day": 1.2,
                        "active_day_pct": 80.0,
                        "net_pnl": -100.0 if validation else 1_000.0,
                        "profit_factor": 1.30,
                        "average_trade": 3.0,
                        "conservative_marked_drawdown": 200.0,
                        "positive_quarters": 4,
                        "best_1pct_removed_net": 500.0,
                        "bootstrap_mean_daily_lcb": 1.0,
                    })
        gates = gate_board(pd.DataFrame(rows))
        self.assertFalse(gates.passes_gate.any())
        self.assertTrue(gates.failed_checks.str.contains("validation_baseline_net").all())


if __name__ == "__main__":
    unittest.main()
