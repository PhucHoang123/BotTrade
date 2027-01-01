from __future__ import annotations

import unittest
from pathlib import Path
import tempfile

import pandas as pd

from experiments.mnq_precision_frontier_accounts import prepare_canonical_trades
from experiments.mnq_precision_frontier_safeguards import (
    SAFEGUARD_POLICIES,
    PolicyConfig,
    planned_trend_loss,
    prepare_safeguard_inputs,
    simulate_safeguarded_account,
    size_decision,
)
from experiments.run_mnq_precision_frontier_safeguards import load_signal_bars


def canonical_row(
    candidate: str,
    sleeve: str,
    source_id: int,
    entry: str,
    *,
    net: float = 10.0,
    side: int = 1,
) -> dict:
    stamp = pd.Timestamp(entry)
    return {
        "candidate_id": candidate,
        "evaluation_kind": "walk_forward_test",
        "sleeve": sleeve,
        "source_opportunity_id": source_id,
        "entry_time": stamp,
        "exit_time": stamp + pd.Timedelta(minutes=1),
        "source_available_at": stamp,
        "entry_session_date": stamp.tz_convert("America/New_York").strftime("%Y-%m-%d"),
        "side": side,
        "instrument_id": 42,
        "quantity": 1,
        "gross_before_costs": net + 2.0,
        "commission_dollars": 1.0,
        "slippage_dollars": 1.0,
        "modeled_costs": 2.0,
        "net_dollars": net,
        "marked_offsets": [-2.0, net],
    }


def prepared_trade(
    candidate: str,
    entry: str,
    net: float,
    *,
    sleeve: str = "TREND_PULLBACK",
    planned_loss: float = 40.0,
) -> dict:
    stamp = pd.Timestamp(entry)
    return {
        "candidate_id": candidate,
        "entry_time": stamp,
        "exit_time": stamp + pd.Timedelta(minutes=1),
        "entry_session_date": stamp.tz_convert("America/New_York").strftime("%Y-%m-%d"),
        "sleeve": sleeve,
        "net_dollars": net,
        "modeled_costs": 2.0,
        "marked_offsets": (-2.0, net),
        "planned_loss_per_contract": planned_loss if sleeve == "TREND_PULLBACK" else float("nan"),
        "risk_source": "synthetic",
    }


class CausalRiskTests(unittest.TestCase):
    def test_planned_loss_uses_signal_close_stop_and_declared_costs(self):
        long = planned_trend_loss({"side": 1, "signal_close": 100.0, "structural_stop": 98.0})
        short = planned_trend_loss({"side": -1, "signal_close": 100.0, "structural_stop": 102.0})
        self.assertEqual(long, 6.0)
        self.assertEqual(short, 6.0)

    def test_trend_join_is_namespaced_from_colliding_cash_id(self):
        canonical = prepare_canonical_trades(pd.DataFrame([
            canonical_row("TREND_PULLBACK:7", "TREND_PULLBACK", 7, "2026-03-02T15:00:00Z"),
            canonical_row("CASH_MOMENTUM:7", "CASH_MOMENTUM", 7, "2026-03-02T20:30:00Z"),
        ]))
        source = pd.DataFrame([{
            "opportunity_id": 7,
            "family": "TREND_PULLBACK",
            "prospective_fill_time": "2026-03-02T15:00:00Z",
            "signal_bar_open": "2026-03-02T14:59:00Z",
            "source_available_at": "2026-03-02T15:00:00Z",
            "side": 1,
            "stop": 98.0,
            "instrument_id": 42,
        }])
        bars = pd.DataFrame([{
            "timestamp": "2026-03-02T14:59:00Z", "instrument_id": 42, "close": 100.0,
        }])
        result = prepare_safeguard_inputs(canonical, source, bars)
        trend = result.loc[result.sleeve.eq("TREND_PULLBACK")].iloc[0]
        cash = result.loc[result.sleeve.eq("CASH_MOMENTUM")].iloc[0]
        self.assertEqual(trend.planned_loss_per_contract, 6.0)
        self.assertTrue(pd.isna(cash.joined_opportunity_id))
        self.assertTrue(pd.isna(cash.planned_loss_per_contract))

    def test_chunked_signal_bar_loader_normalizes_datetime_unit(self):
        source = pd.DataFrame([{
            "signal_bar_open": "2026-03-02T14:59:00Z", "instrument_id": 42,
        }])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "minute.csv"
            pd.DataFrame([
                {"timestamp": "2026-03-02T14:58:00+00:00", "close": 99.0, "instrument_id": 42},
                {"timestamp": "2026-03-02T09:59:00-05:00", "close": 100.0, "instrument_id": 42},
                {"timestamp": "2026-03-02T14:59:00+00:00", "close": 101.0, "instrument_id": 99},
            ]).to_csv(path, index=False)
            result = load_signal_bars(path, source, chunksize=1)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.close.item(), 100.0)
        self.assertEqual(result.instrument_id.item(), 42)
        self.assertEqual(result.timestamp.item(), pd.Timestamp("2026-03-02T14:59:00Z"))


class SizingDecisionTests(unittest.TestCase):
    def setUp(self):
        self.balanced = SAFEGUARD_POLICIES["balanced_reserve_v1"]
        self.fresh = {
            "cash": 25_000.0, "floor": 24_000.0,
            "session_start_cash": 25_000.0, "loss_streak": 0,
            "session_paused": False,
        }

    def test_fresh_balanced_account_can_size_five_at_40_dollar_plan(self):
        row = {"sleeve": "TREND_PULLBACK", "planned_loss_per_contract": 40.0}
        result = size_decision(self.balanced, row, self.fresh)
        self.assertEqual(result["risk_budget"], 200.0)
        self.assertEqual(result["quantity"], 5)
        self.assertEqual(result["decision"], "filled")

    def test_quantity_does_not_read_realized_outcome_fields(self):
        base = {"sleeve": "TREND_PULLBACK", "planned_loss_per_contract": 40.0}
        winner = {**base, "net_dollars": 5000.0, "exit_reason": "target", "entry_price": 1.0}
        loser = {**base, "net_dollars": -5000.0, "exit_reason": "stop", "entry_price": 99999.0}
        self.assertEqual(
            size_decision(self.balanced, winner, self.fresh)["quantity"],
            size_decision(self.balanced, loser, self.fresh)["quantity"],
        )

    def test_cash_gate_daily_pause_and_protected_halt_are_explicit(self):
        cash = {"sleeve": "CASH_MOMENTUM", "planned_loss_per_contract": float("nan")}
        self.assertEqual(size_decision(self.balanced, cash, self.fresh)["quantity"], 1)
        below_gate = {**self.fresh, "cash": 24_999.0}
        self.assertEqual(size_decision(self.balanced, cash, below_gate)["decision"], "cash_minimum_room")
        daily = {**self.fresh, "cash": 24_750.0}
        self.assertEqual(size_decision(self.balanced, cash, daily)["decision"], "daily_pause")
        protected = {**self.fresh, "cash": 24_200.0, "session_start_cash": 24_200.0}
        result = size_decision(self.balanced, cash, protected)
        self.assertEqual(result["decision"], "protected_halt")
        self.assertTrue(result["terminal"])

    def test_cluster_brake_caps_three_then_one_then_pauses(self):
        policy = SAFEGUARD_POLICIES["balanced_cluster_brake_v1"]
        row = {"sleeve": "TREND_PULLBACK", "planned_loss_per_contract": 40.0}
        expected = {1: 3, 2: 1, 3: 0}
        for streak, quantity in expected.items():
            state = {**self.fresh, "loss_streak": streak}
            result = size_decision(policy, row, state)
            self.assertEqual(result["quantity"], quantity)
            if streak == 3:
                self.assertEqual(result["decision"], "cluster_pause")


class ReplayTests(unittest.TestCase):
    def test_floor_rolls_from_prior_completed_entry_session(self):
        trades = pd.DataFrame([
            prepared_trade("a", "2026-03-02T15:00:00Z", 100.0),
            prepared_trade("b", "2026-03-03T15:00:00Z", 0.0),
        ])
        summary, decisions, ledger = simulate_safeguarded_account(
            trades,
            SAFEGUARD_POLICIES["balanced_reserve_v1"],
            eligible_dates=("2026-03-02", "2026-03-03"),
            pass_target=100_000.0,
        )
        self.assertEqual(summary["status"], "unfinished")
        self.assertEqual(decisions.quantity.tolist(), [5, 5])
        self.assertEqual(decisions.floor_before.tolist(), [24_000.0, 24_500.0])
        self.assertEqual(ledger.active_floor.tolist(), [24_000.0, 24_500.0])

    def test_three_same_session_losses_pause_remaining_candidates(self):
        trades = pd.DataFrame([
            prepared_trade(str(number), f"2026-03-02T{14 + number:02d}:00:00Z", -10.0)
            for number in range(4)
        ])
        summary, decisions, _ = simulate_safeguarded_account(
            trades,
            SAFEGUARD_POLICIES["balanced_cluster_brake_v1"],
            eligible_dates=("2026-03-02",),
            pass_target=100_000.0,
        )
        self.assertEqual(summary["trades"], 3)
        self.assertEqual(decisions.quantity.tolist(), [5, 3, 1, 0])
        self.assertEqual(decisions.decision.tolist()[-1], "cluster_pause")

    def test_zero_quantity_skip_does_not_apply_candidate_outcome(self):
        policy = PolicyConfig(
            "tiny", reserve=200.0, daily_loss_limit=1.0,
            equity_fraction=.001, usable_fraction=.01,
        )
        trades = pd.DataFrame([
            prepared_trade("huge-loss", "2026-03-02T15:00:00Z", -10_000.0,
                           planned_loss=100.0),
        ])
        summary, decisions, ledger = simulate_safeguarded_account(
            trades, policy, eligible_dates=("2026-03-02",),
            pass_target=100_000.0,
        )
        self.assertEqual(decisions.quantity.tolist(), [0])
        self.assertEqual(summary["final_balance"], 25_000.0)
        self.assertEqual(summary["status"], "unfinished")
        self.assertTrue(ledger.empty)


if __name__ == "__main__":
    unittest.main()
