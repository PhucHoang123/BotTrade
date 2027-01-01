"""Independent correctness tests for the MNQ precision-frontier safeguards.

These tests intentionally build small account paths with known answers.  They
also replay the frozen canonical control so a safeguard change cannot silently
alter the previously reported maximum-five baseline.
"""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import pandas as pd

from experiments.mnq_precision_frontier_accounts import (
    build_active_windows,
    prepare_canonical_trades,
    run_account_scenarios,
)
from experiments.mnq_precision_frontier_safeguards import (
    CASH_SLEEVE,
    TREND_SLEEVE,
    PolicyConfig,
    SAFEGUARD_POLICIES,
    planned_trend_loss,
    prepare_safeguard_inputs,
    simulate_safeguarded_account,
    size_decision,
)
from experiments.run_mnq_precision_frontier_safeguards import load_signal_bars


PROJECT = Path(__file__).resolve().parents[1]


def test_policy(*, cluster_brake: bool = False, max_contracts: int = 5) -> PolicyConfig:
    """A permissive policy used to isolate account mechanics."""
    return PolicyConfig(
        name="test_cluster" if cluster_brake else "test",
        reserve=0.0,
        daily_loss_limit=10_000.0,
        equity_fraction=1.0,
        usable_fraction=1.0,
        max_contracts=max_contracts,
        cluster_brake=cluster_brake,
    )


def account_trade(
    candidate_id: str,
    entry_time: str,
    net: float,
    *,
    sleeve: str = TREND_SLEEVE,
    planned_loss: float = 1.0,
    exit_time: str | None = None,
    session: str | None = None,
) -> dict:
    entry = pd.Timestamp(entry_time)
    if entry.tzinfo is None:
        entry = entry.tz_localize("UTC")
    else:
        entry = entry.tz_convert("UTC")
    exit_stamp = pd.Timestamp(exit_time) if exit_time else entry + pd.Timedelta(minutes=1)
    if exit_stamp.tzinfo is None:
        exit_stamp = exit_stamp.tz_localize("UTC")
    else:
        exit_stamp = exit_stamp.tz_convert("UTC")
    session = session or entry.tz_convert("America/New_York").strftime("%Y-%m-%d")
    return {
        "candidate_id": candidate_id,
        "entry_time": entry,
        "exit_time": exit_stamp,
        "entry_session_date": session,
        "sleeve": sleeve,
        "net_dollars": float(net),
        "modeled_costs": 2.0,
        "marked_offsets": (-2.0, float(net)),
        "planned_loss_per_contract": (
            float(planned_loss) if sleeve == TREND_SLEEVE else float("nan")
        ),
        "risk_source": (
            "synthetic_structural_stop" if sleeve == TREND_SLEEVE
            else "unbounded_time_exit_cash_cap_1"
        ),
    }


def account_frame(*rows: dict) -> pd.DataFrame:
    return pd.DataFrame(rows)


def raw_canonical(rows: list[dict], *, validate: bool = True) -> pd.DataFrame:
    """Build canonical-like rows, optionally bypassing the upstream validator."""
    records: list[dict] = []
    for number, row in enumerate(rows, 1):
        entry = pd.Timestamp(row["entry_time"])
        if entry.tzinfo is None:
            entry = entry.tz_localize("UTC")
        else:
            entry = entry.tz_convert("UTC")
        exit_stamp = pd.Timestamp(row.get("exit_time", entry + pd.Timedelta(minutes=1)))
        if exit_stamp.tzinfo is None:
            exit_stamp = exit_stamp.tz_localize("UTC")
        else:
            exit_stamp = exit_stamp.tz_convert("UTC")
        net = float(row.get("net_dollars", 0.0))
        session = row.get(
            "entry_session_date",
            entry.tz_convert("America/New_York").strftime("%Y-%m-%d"),
        )
        records.append({
            "candidate_id": row.get("candidate_id", f"C{number}"),
            "evaluation_kind": "walk_forward_test",
            "entry_time": entry,
            "exit_time": exit_stamp,
            "entry_session_date": session,
            "quantity": 1,
            "gross_before_costs": net + 2.0,
            "commission_dollars": 1.0,
            "slippage_dollars": 1.0,
            "modeled_costs": 2.0,
            "net_dollars": net,
            "marked_offsets": (-2.0, net),
            "sleeve": row.get("sleeve", CASH_SLEEVE),
            "source_opportunity_id": row.get("source_opportunity_id", number),
            "source_available_at": row.get("source_available_at", entry),
            "side": row.get("side", 1),
            "instrument_id": row.get("instrument_id", 123),
        })
    frame = pd.DataFrame(records)
    if validate:
        return prepare_canonical_trades(frame)
    frame["position_free_at"] = frame.exit_time
    return frame


def empty_trend_sources() -> pd.DataFrame:
    return pd.DataFrame(columns=[
        "opportunity_id", "family", "prospective_fill_time",
        "signal_bar_open", "source_available_at", "side", "stop",
        "instrument_id",
    ])


def empty_signal_bars() -> pd.DataFrame:
    return pd.DataFrame(columns=["timestamp", "instrument_id", "close"])


class PlannedRiskAndPreparationTests(unittest.TestCase):
    def test_signal_bar_loader_normalizes_timestamp_units_and_matches_instrument(self):
        target = "2026-03-02T14:59:00.123456+00:00"
        minute_rows = pd.DataFrame([
            {"timestamp": target, "instrument_id": 999, "close": 999.0},
            {"timestamp": target, "instrument_id": 123, "close": 100.0},
            {
                "timestamp": "2026-03-02T15:00:00.123456+00:00",
                "instrument_id": 123,
                "close": 101.0,
            },
        ])
        source = pd.DataFrame([{
            "signal_bar_open": target,
            "instrument_id": 123,
        }])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "minute.csv"
            minute_rows.to_csv(path, index=False)
            result = load_signal_bars(path, source, chunksize=1)
        self.assertEqual(len(result), 1)
        self.assertEqual(int(result.instrument_id.iloc[0]), 123)
        self.assertEqual(float(result.close.iloc[0]), 100.0)
        self.assertEqual(pd.Timestamp(result.timestamp.iloc[0]).value, pd.Timestamp(target).value)

    def test_planned_loss_uses_only_signal_time_structure_for_long_and_short(self):
        long = {"side": 1, "signal_close": 100.0, "structural_stop": 95.0}
        short = {"side": -1, "signal_close": 100.0, "structural_stop": 105.0}
        self.assertEqual(planned_trend_loss(long), 12.0)
        self.assertEqual(planned_trend_loss(short), 12.0)

        # The unrounded value is $2.22; risk must round upward to $2.50.
        rounded = {"side": 1, "signal_close": 100.0, "structural_stop": 99.89}
        self.assertEqual(planned_trend_loss(rounded), 2.5)

        with self.assertRaises(ValueError):
            planned_trend_loss({"side": 1, "signal_close": 100.0, "structural_stop": 101.0})

    def test_cash_and_trend_numeric_ids_are_separate_namespaces(self):
        canonical = raw_canonical([
            {
                "candidate_id": "TREND:7", "sleeve": TREND_SLEEVE,
                "source_opportunity_id": 7,
                "entry_time": "2026-03-02T15:00:00Z", "side": 1,
            },
            {
                "candidate_id": "CASH:7", "sleeve": CASH_SLEEVE,
                "source_opportunity_id": 7,
                "entry_time": "2026-03-02T15:02:00Z", "side": -1,
            },
        ])
        source = pd.DataFrame([{
            "opportunity_id": 7,
            "family": TREND_SLEEVE,
            "prospective_fill_time": "2026-03-02T15:00:00Z",
            "signal_bar_open": "2026-03-02T14:59:00Z",
            "source_available_at": "2026-03-02T15:00:00Z",
            "side": 1,
            "stop": 95.0,
            "instrument_id": 123,
        }])
        bars = pd.DataFrame([{
            "timestamp": "2026-03-02T14:59:00Z",
            "instrument_id": 123,
            "close": 100.0,
        }])
        result = prepare_safeguard_inputs(canonical, source, bars).set_index("candidate_id")
        self.assertEqual(result.loc["TREND:7", "planned_loss_per_contract"], 12.0)
        self.assertTrue(pd.isna(result.loc["CASH:7", "joined_opportunity_id"]))
        self.assertTrue(pd.isna(result.loc["CASH:7", "planned_loss_per_contract"]))

    def test_cross_session_and_overlapping_positions_are_rejected(self):
        cross_session = raw_canonical([{
            "candidate_id": "CROSS",
            "entry_time": "2026-03-02T23:59:00Z",
            "exit_time": "2026-03-03T05:01:00Z",
            "entry_session_date": "2026-03-02",
        }])
        with self.assertRaises(ValueError):
            prepare_safeguard_inputs(
                cross_session, empty_trend_sources(), empty_signal_bars()
            )

        overlap = raw_canonical([
            {
                "candidate_id": "A", "entry_time": "2026-03-02T15:00:00Z",
                "exit_time": "2026-03-02T15:10:00Z",
            },
            {
                "candidate_id": "B", "entry_time": "2026-03-02T15:05:00Z",
                "exit_time": "2026-03-02T15:06:00Z",
            },
        ], validate=False)
        with self.assertRaises(ValueError):
            prepare_safeguard_inputs(overlap, empty_trend_sources(), empty_signal_bars())


class PreEntrySizingTests(unittest.TestCase):
    def setUp(self):
        self.policy = SAFEGUARD_POLICIES["balanced_reserve_v1"]
        self.fresh = {
            "cash": 25_000.0,
            "floor": 24_000.0,
            "session_start_cash": 25_000.0,
            "loss_streak": 0,
            "session_paused": False,
        }

    def test_exact_risk_budget_and_quantity_boundaries(self):
        cases = [
            (40.0, 5),
            (40.5, 4),
            (50.0, 4),
            (66.5, 3),
            (100.0, 2),
            (200.0, 1),
            (200.5, 0),
        ]
        for risk, expected in cases:
            with self.subTest(risk=risk):
                decision = size_decision(
                    self.policy,
                    {"sleeve": TREND_SLEEVE, "planned_loss_per_contract": risk},
                    self.fresh,
                )
                self.assertEqual(decision["risk_budget"], 200.0)
                self.assertEqual(decision["quantity"], expected)
                self.assertEqual(decision["decision"], "filled" if expected else "risk_budget")

    def test_daily_room_can_reduce_quantity_to_zero(self):
        state = dict(self.fresh, cash=24_800.0)
        at_boundary = size_decision(
            self.policy,
            {"sleeve": TREND_SLEEVE, "planned_loss_per_contract": 50.0},
            state,
        )
        above_boundary = size_decision(
            self.policy,
            {"sleeve": TREND_SLEEVE, "planned_loss_per_contract": 50.5},
            state,
        )
        self.assertEqual(at_boundary["daily_room"], 50.0)
        self.assertEqual(at_boundary["quantity"], 1)
        self.assertEqual(above_boundary["quantity"], 0)
        self.assertEqual(above_boundary["decision"], "risk_budget")

    def test_cash_is_capped_at_one_and_requires_both_rooms(self):
        cash_row = {"sleeve": CASH_SLEEVE, "planned_loss_per_contract": float("nan")}
        exact = {
            "cash": 24_450.0, "floor": 24_000.0,
            "session_start_cash": 24_450.0, "loss_streak": 0,
            "session_paused": False,
        }
        accepted = size_decision(self.policy, cash_row, exact)
        self.assertEqual(accepted["usable_cushion"], 250.0)
        self.assertEqual(accepted["daily_room"], 250.0)
        self.assertEqual(accepted["quantity"], 1)

        low_usable = size_decision(
            self.policy, cash_row, dict(exact, cash=24_449.99, session_start_cash=24_449.99)
        )
        low_daily = size_decision(
            self.policy, cash_row,
            dict(self.fresh, cash=24_999.99, session_start_cash=25_000.0),
        )
        self.assertEqual(low_usable["decision"], "cash_minimum_room")
        self.assertEqual(low_usable["quantity"], 0)
        self.assertAlmostEqual(low_daily["daily_room"], 249.99)
        self.assertEqual(low_daily["decision"], "cash_minimum_room")
        self.assertEqual(low_daily["quantity"], 0)

    def test_current_and_future_realized_outcomes_cannot_change_current_size(self):
        base_row = {
            "sleeve": TREND_SLEEVE,
            "planned_loss_per_contract": 50.0,
            "net_dollars": 100.0,
            "exit_reason": "target",
            "marked_offsets": (-2.0, 100.0),
        }
        changed = dict(
            base_row,
            net_dollars=-10_000.0,
            exit_reason="stop",
            marked_offsets=(-10_000.0,),
        )
        self.assertEqual(
            size_decision(self.policy, base_row, self.fresh),
            size_decision(self.policy, changed, self.fresh),
        )

        first = account_trade("NOW", "2026-03-02T15:00:00Z", 10.0, planned_loss=50.0)
        future_win = account_trade("LATER", "2026-03-02T15:02:00Z", 500.0, planned_loss=50.0)
        future_loss = dict(future_win, net_dollars=-500.0, marked_offsets=(-2.0, -500.0))
        _, decisions_a, _ = simulate_safeguarded_account(
            account_frame(first, future_win), self.policy,
            eligible_dates=["2026-03-02"], pass_target=100_000.0,
        )
        _, decisions_b, _ = simulate_safeguarded_account(
            account_frame(first, future_loss), self.policy,
            eligible_dates=["2026-03-02"], pass_target=100_000.0,
        )
        columns = ["candidate_id", "cash_before", "floor_before", "risk_budget", "quantity"]
        self.assertEqual(
            decisions_a.loc[[0], columns].to_dict("records"),
            decisions_b.loc[[0], columns].to_dict("records"),
        )

    def test_skipped_candidate_outcome_does_not_change_account_state(self):
        skipped = account_trade(
            "SKIP", "2026-03-02T15:00:00Z", -10_000.0,
            planned_loss=200.5,
        )
        filled = account_trade(
            "FILL", "2026-03-02T15:02:00Z", 10.0,
            planned_loss=200.0,
        )
        summary, decisions, ledger = simulate_safeguarded_account(
            account_frame(skipped, filled), self.policy,
            eligible_dates=["2026-03-02"], pass_target=100_000.0,
        )
        by_id = decisions.set_index("candidate_id")
        self.assertEqual(by_id.loc["SKIP", "decision"], "risk_budget")
        self.assertEqual(by_id.loc["SKIP", "account_net_dollars"], 0.0)
        self.assertEqual(by_id.loc["FILL", "cash_before"], 25_000.0)
        self.assertEqual(by_id.loc["FILL", "loss_streak_before"], 0)
        self.assertEqual(ledger.candidate_id.tolist(), ["FILL"])
        self.assertEqual(summary["final_balance"], 25_010.0)


class AccountStateMachineTests(unittest.TestCase):
    def test_new_york_entry_session_not_utc_date_drives_eod_roll(self):
        policy = test_policy(max_contracts=1)
        trades = account_frame(
            account_trade(
                "BEFORE_UTC_MIDNIGHT", "2026-03-02T23:58:00Z", 600.0,
                session="2026-03-02",
            ),
            account_trade(
                "AFTER_UTC_MIDNIGHT", "2026-03-03T00:01:00Z", 0.0,
                session="2026-03-02",
            ),
            account_trade(
                "NEXT_NY_SESSION", "2026-03-03T15:00:00Z", 0.0,
                session="2026-03-03",
            ),
        )
        _, decisions, _ = simulate_safeguarded_account(
            trades, policy,
            eligible_dates=["2026-03-02", "2026-03-03"],
            pass_target=100_000.0,
        )
        by_id = decisions.set_index("candidate_id")
        self.assertEqual(by_id.loc["AFTER_UTC_MIDNIGHT", "floor_before"], 24_000.0)
        self.assertEqual(by_id.loc["AFTER_UTC_MIDNIGHT", "session_start_cash"], 25_000.0)
        self.assertEqual(by_id.loc["NEXT_NY_SESSION", "floor_before"], 24_600.0)
        self.assertEqual(by_id.loc["NEXT_NY_SESSION", "session_start_cash"], 25_600.0)

    def test_floor_uses_prior_session_close_and_respects_cap(self):
        policy = test_policy(max_contracts=1)
        trades = account_frame(
            account_trade("D1_WIN", "2026-03-02T15:00:00Z", 1_200.0),
            account_trade("D1_PULLBACK", "2026-03-02T15:02:00Z", -1_100.0),
            account_trade("D2_WIN", "2026-03-03T15:00:00Z", 2_000.0),
            account_trade("D3_FLAT", "2026-03-04T15:00:00Z", 0.0),
        )
        summary, decisions, _ = simulate_safeguarded_account(
            trades, policy,
            eligible_dates=["2026-03-02", "2026-03-03", "2026-03-04"],
            pass_target=100_000.0,
        )
        by_id = decisions.set_index("candidate_id")
        self.assertEqual(by_id.loc["D1_PULLBACK", "floor_before"], 24_000.0)
        self.assertEqual(by_id.loc["D2_WIN", "floor_before"], 24_100.0)
        self.assertEqual(by_id.loc["D3_FLAT", "floor_before"], 25_100.0)
        self.assertEqual(summary["active_floor_at_stop"], 25_100.0)

    def test_daily_pause_starts_at_limit_and_resets_next_entry_session(self):
        policy = SAFEGUARD_POLICIES["balanced_reserve_v1"]
        trades = account_frame(
            account_trade(
                "LOSS", "2026-03-02T15:00:00Z", -250.0,
                sleeve=CASH_SLEEVE,
            ),
            account_trade(
                "SAME_DAY", "2026-03-02T15:02:00Z", 100.0,
                sleeve=CASH_SLEEVE,
            ),
            account_trade(
                "NEXT_DAY", "2026-03-03T15:00:00Z", 100.0,
                sleeve=CASH_SLEEVE,
            ),
        )
        summary, decisions, ledger = simulate_safeguarded_account(
            trades, policy,
            eligible_dates=["2026-03-02", "2026-03-03"],
            pass_target=100_000.0,
        )
        by_id = decisions.set_index("candidate_id")
        self.assertEqual(by_id.loc["LOSS", "decision"], "filled")
        self.assertEqual(by_id.loc["SAME_DAY", "daily_room"], 0.0)
        self.assertEqual(by_id.loc["SAME_DAY", "decision"], "daily_pause")
        self.assertEqual(by_id.loc["NEXT_DAY", "daily_room"], 250.0)
        self.assertEqual(by_id.loc["NEXT_DAY", "decision"], "filled")
        self.assertEqual(ledger.candidate_id.tolist(), ["LOSS", "NEXT_DAY"])
        self.assertEqual(summary["trades"], 2)

    def test_cluster_brake_caps_three_one_then_pauses_and_resets(self):
        policy = test_policy(cluster_brake=True)
        trades = account_frame(
            account_trade("L1", "2026-03-02T15:00:00Z", -1.0),
            account_trade("L2", "2026-03-02T15:02:00Z", -1.0),
            account_trade("L3", "2026-03-02T15:04:00Z", -1.0),
            account_trade("PAUSED", "2026-03-02T15:06:00Z", 100.0),
            account_trade("RESET", "2026-03-03T15:00:00Z", 1.0),
        )
        _, decisions, ledger = simulate_safeguarded_account(
            trades, policy,
            eligible_dates=["2026-03-02", "2026-03-03"],
            pass_target=100_000.0,
        )
        by_id = decisions.set_index("candidate_id")
        self.assertEqual(by_id.loc["L1", "quantity"], 5)
        self.assertEqual(by_id.loc["L2", "quantity"], 3)
        self.assertEqual(by_id.loc["L3", "quantity"], 1)
        self.assertEqual(by_id.loc["PAUSED", "decision"], "cluster_pause")
        self.assertEqual(by_id.loc["PAUSED", "quantity"], 0)
        self.assertEqual(by_id.loc["RESET", "loss_streak_before"], 0)
        self.assertEqual(by_id.loc["RESET", "quantity"], 5)
        self.assertEqual(ledger.quantity.tolist(), [5, 3, 1, 5])

    def test_cluster_win_resets_the_loss_streak(self):
        policy = test_policy(cluster_brake=True)
        trades = account_frame(
            account_trade("LOSS", "2026-03-02T15:00:00Z", -1.0),
            account_trade("WIN", "2026-03-02T15:02:00Z", 1.0),
            account_trade("FULL_AGAIN", "2026-03-02T15:04:00Z", 0.0),
        )
        _, decisions, _ = simulate_safeguarded_account(
            trades, policy, eligible_dates=["2026-03-02"],
            pass_target=100_000.0,
        )
        by_id = decisions.set_index("candidate_id")
        self.assertEqual(by_id.loc["LOSS", "quantity"], 5)
        self.assertEqual(by_id.loc["WIN", "quantity"], 3)
        self.assertEqual(by_id.loc["WIN", "loss_streak_after"], 0)
        self.assertEqual(by_id.loc["FULL_AGAIN", "quantity"], 5)

    def test_breach_and_pass_are_terminal_before_any_later_candidate(self):
        policy = test_policy(max_contracts=1)
        breach_trades = account_frame(
            account_trade("BREACH", "2026-03-02T15:00:00Z", -1_000.0),
            account_trade("TOO_LATE", "2026-03-02T15:02:00Z", 5_000.0),
        )
        breached, decisions, ledger = simulate_safeguarded_account(
            breach_trades, policy, eligible_dates=["2026-03-02"],
        )
        self.assertEqual(breached["status"], "breached")
        self.assertEqual(breached["final_balance"], 24_000.0)
        self.assertEqual(breached["unused_candidates_after_stop"], 1)
        self.assertEqual(decisions.candidate_id.tolist(), ["BREACH"])
        self.assertEqual(ledger.candidate_id.tolist(), ["BREACH"])

        pass_trades = account_frame(
            account_trade("PASS", "2026-03-02T15:00:00Z", 1_250.0),
            account_trade("TOO_LATE", "2026-03-02T15:02:00Z", -5_000.0),
        )
        passed, decisions, _ = simulate_safeguarded_account(
            pass_trades, policy, eligible_dates=["2026-03-02"],
        )
        self.assertEqual(passed["status"], "passed")
        self.assertEqual(passed["final_balance"], 26_250.0)
        self.assertEqual(passed["unused_candidates_after_stop"], 1)
        self.assertEqual(decisions.candidate_id.tolist(), ["PASS"])

    def test_protected_halt_is_terminal_with_no_post_halt_fill(self):
        policy = SAFEGUARD_POLICIES["balanced_reserve_v1"]
        trades = account_frame(
            account_trade("FIRST", "2026-03-02T15:00:00Z", 100.0),
            account_trade("LATER", "2026-03-02T15:02:00Z", 100.0),
        )
        summary, decisions, ledger = simulate_safeguarded_account(
            trades, policy,
            eligible_dates=["2026-03-02"],
            starting_balance=24_200.0,
            initial_floor=24_000.0,
            pass_target=100_000.0,
        )
        self.assertEqual(summary["status"], "protected_halt")
        self.assertEqual(summary["trades"], 0)
        self.assertEqual(summary["candidate_decisions"], 1)
        self.assertEqual(summary["unused_candidates_after_stop"], 1)
        self.assertEqual(decisions.decision.tolist(), ["protected_halt"])
        self.assertTrue(ledger.empty)

    def test_filled_trade_can_reach_reserve_and_halt_before_later_candidates(self):
        policy = SAFEGUARD_POLICIES["balanced_reserve_v1"]
        trades = account_frame(
            account_trade(
                "TO_RESERVE", "2026-03-02T15:00:00Z", -800.0,
                sleeve=CASH_SLEEVE,
            ),
            account_trade(
                "TOO_LATE", "2026-03-02T15:02:00Z", 5_000.0,
                sleeve=CASH_SLEEVE,
            ),
        )
        summary, decisions, ledger = simulate_safeguarded_account(
            trades, policy, eligible_dates=["2026-03-02"],
            pass_target=100_000.0,
        )
        self.assertEqual(summary["status"], "protected_halt")
        self.assertEqual(summary["final_balance"], 24_200.0)
        self.assertEqual(summary["unused_candidates_after_stop"], 1)
        self.assertEqual(decisions.candidate_id.tolist(), ["TO_RESERVE"])
        self.assertTrue(decisions.filled.all())
        self.assertEqual(ledger.candidate_id.tolist(), ["TO_RESERVE"])

    def test_entry_order_is_stable_and_input_row_order_does_not_matter(self):
        policy = test_policy(max_contracts=1)
        chronological = account_frame(
            account_trade("A", "2026-03-02T15:00:00Z", 10.0),
            account_trade("B", "2026-03-03T15:00:00Z", -5.0),
        )
        reversed_rows = chronological.iloc[::-1].reset_index(drop=True)
        first = simulate_safeguarded_account(
            chronological, policy,
            eligible_dates=["2026-03-02", "2026-03-03"],
            pass_target=100_000.0,
        )
        second = simulate_safeguarded_account(
            reversed_rows, policy,
            eligible_dates=["2026-03-02", "2026-03-03"],
            pass_target=100_000.0,
        )
        self.assertEqual(first[0]["final_balance"], second[0]["final_balance"])
        self.assertEqual(first[1].candidate_id.tolist(), ["A", "B"])
        self.assertEqual(second[1].candidate_id.tolist(), ["A", "B"])


class FrozenControlRegressionTests(unittest.TestCase):
    def test_canonical_max_five_control_remains_72_pass_28_breach(self):
        source = PROJECT / "outputs" / "mnq-precision-frontier-20261021-04"
        trades = prepare_canonical_trades(pd.read_csv(source / "walk_forward_trades.csv"))
        windows = build_active_windows(pd.read_csv(source / "common_eligible_dates.csv"))
        accounts, used, _ = run_account_scenarios(
            trades, windows, policies={"cushion_max_5": 5}
        )
        self.assertEqual(len(accounts), 100)
        self.assertEqual(accounts.outcome.value_counts().to_dict(), {
            "passed": 72,
            "breached": 28,
        })
        self.assertEqual(used.quantity.astype(int).value_counts().sort_index().to_dict(), {
            1: 155,
            2: 272,
            3: 228,
            4: 145,
            5: 472,
        })


if __name__ == "__main__":
    unittest.main()
