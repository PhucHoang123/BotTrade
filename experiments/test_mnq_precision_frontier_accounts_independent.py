from __future__ import annotations

import unittest

import pandas as pd

from experiments.mnq_eod_account_overlay import simulate_account
from experiments.mnq_precision_frontier_accounts import (
    audit_account_results,
    build_active_windows,
    marked_path_diagnostics,
    prepare_canonical_trades,
    run_account_scenarios,
    slice_window_trades,
    summarize_accounts,
)


def canonical_trades(rows: list[dict]) -> pd.DataFrame:
    """Build valid one-contract source rows without using research outcomes."""
    records = []
    for number, row in enumerate(rows, 1):
        entry = pd.Timestamp(row["entry_time"])
        net = float(row["net_dollars"])
        costs = float(row.get("modeled_costs", 2.0))
        records.append({
            "candidate_id": row.get("candidate_id", f"T{number}"),
            "evaluation_kind": row.get("evaluation_kind", "walk_forward_test"),
            "entry_time": entry,
            "exit_time": pd.Timestamp(row.get("exit_time", entry + pd.Timedelta(minutes=1))),
            "entry_session_date": row.get(
                "entry_session_date",
                entry.tz_convert("America/New_York").strftime("%Y-%m-%d"),
            ),
            "quantity": row.get("quantity", 1),
            "gross_before_costs": row.get("gross_before_costs", net + costs),
            "commission_dollars": row.get("commission_dollars", 1.0),
            "slippage_dollars": row.get("slippage_dollars", costs - 1.0),
            "modeled_costs": costs,
            "net_dollars": net,
            "marked_offsets": row.get("marked_offsets", [-2.0, net]),
        })
    return prepare_canonical_trades(pd.DataFrame(records))


def overlay_trades(values: list[float], times: list[str]) -> pd.DataFrame:
    return pd.DataFrame({
        "position_free_at": pd.to_datetime(times, utc=True),
        "net_dollars": values,
        "commission_dollars": 1.0,
        "slippage_dollars": 1.0,
    })


class WindowConstructionTests(unittest.TestCase):
    def test_151_sessions_produce_exactly_100_equal_rolling_windows(self):
        dates = pd.date_range("2026-03-02", periods=151, freq="D").strftime("%Y-%m-%d")
        windows = build_active_windows(
            dates,
            start=dates[0],
            end=dates[-1],
            sessions=52,
        )
        self.assertEqual(len(windows), 100)
        self.assertEqual(windows.account.tolist(), list(range(1, 101)))
        self.assertTrue(windows.first_session.is_unique)
        for offset, window in enumerate(windows.itertuples(index=False)):
            expected = tuple(dates[offset:offset + 52])
            self.assertEqual(window.eligible_dates, expected)
            self.assertEqual(window.first_session, expected[0])
            self.assertEqual(window.last_session, expected[-1])
            self.assertEqual(window.planned_sessions, 52)

    def test_no_trade_session_remains_a_valid_start_and_window_member(self):
        dates = ["2026-03-02", "2026-03-03", "2026-03-04", "2026-03-05"]
        windows = build_active_windows(
            dates, start=dates[0], end=dates[-1], sessions=2
        )
        self.assertEqual(windows.first_session.tolist(), dates[:-1])
        self.assertEqual(windows.iloc[1].eligible_dates, (dates[1], dates[2]))

    def test_invalid_window_inventory_is_rejected(self):
        with self.assertRaises(ValueError):
            build_active_windows(["2026-03-02", "2026-03-02"], sessions=1)
        with self.assertRaises(ValueError):
            build_active_windows(["2026-03-02"], sessions=2)
        with self.assertRaises(ValueError):
            build_active_windows(["2026-03-02"], sessions=True)


class CanonicalTradePreparationTests(unittest.TestCase):
    def test_normalizes_times_and_marked_path_without_mutating_input(self):
        source = pd.DataFrame([{
            "candidate_id": "A",
            "evaluation_kind": "walk_forward_test",
            "entry_time": "2026-03-02T14:00:00-05:00",
            "exit_time": "2026-03-02T14:01:00-05:00",
            "entry_session_date": "2026-03-02",
            "quantity": 1,
            "gross_before_costs": 12.0,
            "commission_dollars": 1.0,
            "slippage_dollars": 1.0,
            "modeled_costs": 2.0,
            "net_dollars": 10.0,
            "marked_offsets": "[-2.0, 15.0, 10.0]",
        }])
        result = prepare_canonical_trades(source)
        self.assertNotIn("position_free_at", source)
        self.assertEqual(str(result.entry_time.dt.tz), "UTC")
        self.assertEqual(result.position_free_at.iloc[0], result.exit_time.iloc[0])
        self.assertEqual(result.marked_offsets.iloc[0], (-2.0, 15.0, 10.0))

    def test_rejects_nonunit_overlap_and_economic_mismatches(self):
        good = canonical_trades([
            {"entry_time": "2026-03-02T15:00:00Z", "net_dollars": 10.0},
            {"entry_time": "2026-03-02T15:02:00Z", "net_dollars": 5.0},
        ])
        cases = {}
        changed = good.copy()
        changed.loc[0, "quantity"] = 2
        cases["nonunit"] = changed
        changed = good.copy()
        changed.loc[0, "net_dollars"] = 9.0
        cases["net"] = changed
        changed = good.copy()
        changed.at[0, "marked_offsets"] = (-2.0, 9.0)
        cases["mark"] = changed
        changed = good.copy()
        changed.loc[1, "entry_time"] = changed.loc[0, "entry_time"]
        cases["overlap"] = changed
        for name, frame in cases.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                prepare_canonical_trades(frame)

    def test_rejects_session_label_that_disagrees_with_new_york_entry_date(self):
        source = canonical_trades([
            {"entry_time": "2026-03-02T23:30:00Z", "net_dollars": 10.0}
        ])
        source.loc[0, "entry_session_date"] = "2026-03-03"
        with self.assertRaises(ValueError):
            prepare_canonical_trades(source)

    def test_window_slice_uses_declared_new_york_session(self):
        trades = canonical_trades([
            {"entry_time": "2026-03-03T04:30:00Z", "net_dollars": 10.0,
             "entry_session_date": "2026-03-02"},
            {"entry_time": "2026-03-03T15:00:00Z", "net_dollars": 5.0,
             "entry_session_date": "2026-03-03"},
        ])
        selected = slice_window_trades(trades, ["2026-03-02"])
        self.assertEqual(selected.candidate_id.tolist(), ["T1"])


class AccountMechanicsTests(unittest.TestCase):
    def test_contract_ladder_exact_boundaries(self):
        cases = [
            (249.99, 1), (250.0, 2), (499.99, 2), (500.0, 3),
            (749.99, 3), (750.0, 4), (999.99, 4), (1000.0, 5),
            (2000.0, 5),
        ]
        for cushion, expected in cases:
            with self.subTest(cushion=cushion):
                summary, _, used = simulate_account(
                    overlay_trades([0.0], ["2026-03-02T15:00:00Z"]),
                    starting_balance=24_000.0 + cushion,
                    initial_floor=24_000.0,
                    pass_target=100_000.0,
                    max_contracts=5,
                )
                self.assertEqual(used.quantity.tolist(), [expected])
                self.assertEqual(summary["maximum_quantity"], expected)

    def test_eod_floor_uses_prior_session_close_not_intraday_closed_peak(self):
        summary, ledger, _ = simulate_account(
            overlay_trades(
                [1200.0, -1100.0, 0.0],
                [
                    "2026-03-02T15:00:00Z",
                    "2026-03-02T16:00:00Z",
                    "2026-03-04T15:00:00Z",
                ],
            ),
            pass_target=100_000.0,
            max_contracts=1,
        )
        self.assertEqual(summary["status"], "unfinished")
        self.assertEqual(ledger.active_floor.tolist(), [24_000.0, 24_000.0, 24_100.0])
        self.assertEqual(summary["active_floor_at_stop"], 24_100.0)
        self.assertEqual(summary["maximum_closed_drawdown"], 1100.0)

    def test_first_terminal_trade_wins_and_later_trades_are_unused(self):
        pass_summary, _, pass_used = simulate_account(overlay_trades(
            [1250.0, -5000.0],
            ["2026-03-02T15:00:00Z", "2026-03-03T15:00:00Z"],
        ))
        breach_summary, _, breach_used = simulate_account(overlay_trades(
            [-1000.0, 5000.0],
            ["2026-03-02T15:00:00Z", "2026-03-03T15:00:00Z"],
        ))
        self.assertEqual(pass_summary["status"], "passed")
        self.assertEqual(pass_summary["final_balance"], 26_250.0)
        self.assertEqual(len(pass_used), 1)
        self.assertEqual(pass_summary["unused_trades_after_stop"], 1)
        self.assertEqual(breach_summary["status"], "breached")
        self.assertEqual(breach_summary["final_balance"], 24_000.0)
        self.assertEqual(len(breach_used), 1)
        self.assertEqual(breach_summary["unused_trades_after_stop"], 1)

    def test_scaled_economics_and_marked_path_are_reconciled(self):
        account_trades = pd.DataFrame({
            "quantity": [5, 3],
            "marked_offsets": [(-2.0, 10.0, -60.0), (-2.0, 10.0, -60.0)],
            "account_net_dollars": [-300.0, -180.0],
        })
        ledger = pd.DataFrame({
            "closed_balance": [24_700.0, 24_520.0],
            "active_floor": [24_000.0, 24_000.0],
            "trade_net_pnl": [-300.0, -180.0],
        })
        result = marked_path_diagnostics(account_trades, ledger)
        self.assertEqual(result["maximum_marked_drawdown"], 530.0)
        self.assertEqual(result["minimum_marked_floor_cushion"], 520.0)
        self.assertFalse(result["intratrade_floor_crossed"])

        broken = ledger.copy()
        broken.loc[1, "closed_balance"] += 1.0
        with self.assertRaises(ValueError):
            marked_path_diagnostics(account_trades, broken)

    def test_fixed_control_and_max_five_paths_remain_isolated(self):
        trades = canonical_trades([
            {"entry_time": "2026-03-02T15:00:00Z", "net_dollars": -60.0,
             "marked_offsets": [-2.0, 10.0, -60.0]},
            {"entry_time": "2026-03-03T15:00:00Z", "net_dollars": -60.0,
             "marked_offsets": [-2.0, 10.0, -60.0],
             "evaluation_kind": "partial_monitor"},
        ])
        windows = build_active_windows(
            ["2026-03-02", "2026-03-03"],
            start="2026-03-02", end="2026-03-03", sessions=2,
        )
        accounts, used, ledgers = run_account_scenarios(trades, windows)
        fixed = used.loc[used.policy.eq("fixed_1")]
        scaled = used.loc[used.policy.eq("cushion_max_5")]
        self.assertEqual(fixed.quantity.tolist(), [1, 1])
        self.assertEqual(scaled.quantity.tolist(), [5, 3])
        self.assertEqual(fixed.account_net_dollars.tolist(), [-60.0, -60.0])
        self.assertEqual(scaled.account_net_dollars.tolist(), [-300.0, -180.0])
        self.assertEqual(fixed.account_modeled_costs.sum(), 4.0)
        self.assertEqual(scaled.account_modeled_costs.sum(), 16.0)
        fixed_account = accounts.loc[accounts.policy.eq("fixed_1")].iloc[0]
        scaled_account = accounts.loc[accounts.policy.eq("cushion_max_5")].iloc[0]
        self.assertEqual(fixed_account.final_balance, 24_880.0)
        self.assertEqual(scaled_account.final_balance, 24_520.0)
        self.assertEqual(fixed_account.maximum_marked_drawdown, 130.0)
        self.assertEqual(scaled_account.maximum_marked_drawdown, 530.0)
        self.assertEqual(len(ledgers), 4)

    def test_intratrade_floor_cross_is_diagnostic_not_a_closed_equity_breach(self):
        trades = canonical_trades([{
            "entry_time": "2026-03-02T15:00:00Z",
            "net_dollars": 10.0,
            "marked_offsets": [-300.0, 10.0],
        }])
        windows = build_active_windows(
            ["2026-03-02"], start="2026-03-02", end="2026-03-02", sessions=1
        )
        accounts, _, _ = run_account_scenarios(trades, windows)
        scaled = accounts.loc[accounts.policy.eq("cushion_max_5")].iloc[0]
        self.assertEqual(scaled.outcome, "unfinished")
        self.assertTrue(scaled.intratrade_floor_crossed)
        self.assertEqual(scaled.minimum_marked_floor_cushion, -500.0)

    def test_limited_no_trade_window_is_unfinished_not_passed_or_breached(self):
        trades = canonical_trades([{
            "entry_time": "2026-03-04T15:00:00Z",
            "net_dollars": 100.0,
        }])
        windows = build_active_windows(
            ["2026-03-02", "2026-03-03"],
            start="2026-03-02", end="2026-03-03", sessions=2,
        )
        accounts, used, ledgers = run_account_scenarios(trades, windows)
        self.assertTrue(used.empty)
        self.assertTrue(ledgers.empty)
        self.assertEqual(set(accounts.outcome), {"unfinished"})
        self.assertTrue(accounts.trades.eq(0).all())
        self.assertTrue(accounts.final_balance.eq(25_000.0).all())
        self.assertTrue(accounts.eligible_sessions_observed.eq(2).all())
        summary = summarize_accounts(accounts, used)
        self.assertTrue(summary.zero_trade_accounts.eq(1).all())
        self.assertTrue(summary.unfinished.eq(1).all())
        self.assertTrue(summary.passes.eq(0).all())
        self.assertTrue(summary.breaches.eq(0).all())


class IndependentAuditTests(unittest.TestCase):
    def build_result(self):
        trades = canonical_trades([
            {"entry_time": "2026-03-02T15:00:00Z", "net_dollars": -60.0},
            {"entry_time": "2026-03-03T15:00:00Z", "net_dollars": 20.0,
             "evaluation_kind": "partial_monitor"},
        ])
        windows = build_active_windows(
            ["2026-03-02", "2026-03-03"],
            start="2026-03-02", end="2026-03-03", sessions=2,
        )
        accounts, used, ledgers = run_account_scenarios(trades, windows)
        summary = summarize_accounts(accounts, used)
        return trades, windows, accounts, used, ledgers, summary

    def test_independent_audit_accepts_reconciled_synthetic_result(self):
        result = self.build_result()
        audit = audit_account_results(
            *result, expected_accounts=1, expected_sessions=2,
            provenance_checks={"source_hashes_match": True},
        )
        self.assertEqual(audit["status"], "PASS")
        self.assertEqual(audit["passed"], audit["total"])

    def test_independent_audit_rejects_final_balance_tampering(self):
        trades, windows, accounts, used, ledgers, summary = self.build_result()
        accounts = accounts.copy()
        accounts.loc[0, "final_balance"] += 1.0
        audit = audit_account_results(
            trades, windows, accounts, used, ledgers, summary,
            expected_accounts=1, expected_sessions=2,
        )
        self.assertEqual(audit["status"], "FAIL")
        self.assertIn("account_cash_reconciliation", audit["failed"])


if __name__ == "__main__":
    unittest.main()
