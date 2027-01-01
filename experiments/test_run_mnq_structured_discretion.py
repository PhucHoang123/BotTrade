from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from experiments.mnq_frequent_base import TREND_PULLBACK
from experiments.mnq_precision_frontier import MONITOR_MONTH, WALK_FORWARD_MONTHS
from experiments.run_mnq_structured_discretion import (
    FROZEN_GATES,
    _compare_economics,
    audit_outputs,
    executed_source_paths,
    frozen_acceptance_checks,
    reconcile_canonical_baseline,
    reconcile_overlay_baseline,
    rejection_reason_counts,
    require_canonical_reconciliation,
    run,
    run_monthly_overlay,
)


def trade(candidate_id: str, entry: str, *, net: float = 8.0) -> dict:
    stamp = pd.Timestamp(entry)
    return {
        "candidate_id": candidate_id,
        "sleeve": TREND_PULLBACK,
        "entry_time": stamp,
        "exit_time": stamp + pd.Timedelta(minutes=1),
        "decision_available_at": stamp,
        "side": 1,
        "quantity": 1,
        "direction": "long",
        "entry_price": 100.0,
        "exit_price": 105.0,
        "exit_reason": "target",
        "gross_before_costs": net + 2.0,
        "commission_dollars": 1.0,
        "slippage_dollars": 1.0,
        "modeled_costs": 2.0,
        "net_dollars": net,
        "marked_offsets": (-2.0, net),
    }


def plan_rows() -> pd.DataFrame:
    rows = []
    for month in list(WALK_FORWARD_MONTHS) + [MONITOR_MONTH]:
        rows.append({
            "plan_month": month,
            "evaluation_kind": (
                "partial_monitor" if month == MONITOR_MONTH
                else "walk_forward_test"
            ),
            "selected_config": "BASELINE",
            "training_start": "2026-01-02",
            "training_end": "2026-02-27",
            "training_dates": 39,
            "training_trades": 100,
            "selection_cadence_ok": True,
            "selection_fallback": False,
            "evaluation_candidates": 2,
            "evaluation_filtered_candidates": 2,
            "evaluation_route_rows": 2,
        })
    return pd.DataFrame(rows)


def passing_aggregate() -> dict:
    return {
        "trades": 150,
        "trades_per_day": 1.0,
        "active_day_pct": 70.0,
        "win_rate": 60.0,
        "wilson_lcb_at_2_cost": 0.55,
        "profit_factor": 1.30,
        "pf_at_3_cost": 1.20,
        "pf_at_5_cost": 1.10,
        "average_trade": 4.0,
        "net_pnl": 100.0,
        "net_at_3_cost": 50.0,
        "net_at_5_cost": 1.0,
        "net_to_marked_drawdown": 2.0,
        "net_to_marked_dd_at_5_cost": 1.0,
        "best_1pct_removed_net": 1.0,
        "best_5_days_removed_net": 1.0,
        "bootstrap_daily_mean_lcb": 0.01,
    }


def passing_monthly() -> pd.DataFrame:
    rows = []
    for number, month in enumerate(WALK_FORWARD_MONTHS):
        rows.append({
            "plan_month": month,
            "evaluation_kind": "walk_forward_test",
            "policy": "structured_discretion",
            "trades_per_day": 0.75,
            "net_pnl": -1.0 if number == 0 else 10.0,
            "net_at_5_cost": -1.0 if number in (0, 3) else 10.0,
        })
        rows.append({
            "plan_month": month,
            "evaluation_kind": "walk_forward_test",
            "policy": "precision_baseline",
            "trades_per_day": 99.0,
            "net_pnl": -999.0,
            "net_at_5_cost": -999.0,
        })
    rows.append({
        "plan_month": MONITOR_MONTH,
        "evaluation_kind": "partial_monitor",
        "policy": "structured_discretion",
        "trades_per_day": 0.0,
        "net_pnl": -99999.0,
        "net_at_5_cost": -99999.0,
    })
    return pd.DataFrame(rows)


class CanonicalReconciliationTests(unittest.TestCase):
    def test_economics_and_marked_paths_are_exact(self):
        frame = pd.DataFrame([trade("TREND_PULLBACK:1", "2026-03-02T14:00Z")])
        same = frame.copy()
        same["marked_offsets"] = same.marked_offsets.map(
            lambda values: json.dumps(list(values))
        )
        checks = _compare_economics(frame, same, label="test")
        self.assertTrue(all(item["passed"] for item in checks), checks)
        same.loc[0, "net_dollars"] += 0.01
        checks = _compare_economics(frame, same, label="test")
        failed = {item["name"] for item in checks if not item["passed"]}
        self.assertIn("test_economics_exact", failed)

        timestamp_changed = frame.copy()
        timestamp_changed.loc[0, "decision_available_at"] = (
            timestamp_changed.loc[0, "decision_available_at"]
            + pd.Timedelta(minutes=1)
        )
        checks = _compare_economics(frame, timestamp_changed, label="test")
        failed = {item["name"] for item in checks if not item["passed"]}
        self.assertIn("test_timestamps_exact", failed)

    def test_full_reconciliation_checks_pool_plans_and_selected_trades(self):
        with TemporaryDirectory() as folder:
            canonical = Path(folder)
            pool = pd.DataFrame([
                trade("TREND_PULLBACK:1", "2026-03-02T14:00Z")
            ])
            plans = plan_rows()
            selected = pool.copy()
            selected.insert(0, "evaluation_kind", "walk_forward_test")
            selected.insert(0, "plan_month", "2026-03")
            selected.insert(0, "selected_config", "BASELINE")
            pool_export = pool.copy()
            selected_export = selected.copy()
            for frame in (pool_export, selected_export):
                frame["marked_offsets"] = frame.marked_offsets.map(
                    lambda values: json.dumps(list(values))
                )
            pool_export.to_csv(canonical / "candidates.csv", index=False)
            selected_export.to_csv(
                canonical / "walk_forward_trades.csv", index=False
            )
            plans.to_csv(canonical / "monthly_plans.csv", index=False)
            (canonical / "audit.json").write_text(
                json.dumps({"status": "PASS"}), encoding="utf-8"
            )
            result = reconcile_canonical_baseline(
                pool, {"plans": plans, "trades": selected}, canonical
            )
            self.assertEqual(result["status"], "PASS", result)
            require_canonical_reconciliation(result)
            routed_result = reconcile_overlay_baseline(
                result, selected, canonical
            )
            self.assertEqual(routed_result["status"], "PASS", routed_result)
            self.assertGreater(routed_result["total"], result["total"])

            selected.loc[0, "gross_before_costs"] += 1.0
            failed = reconcile_canonical_baseline(
                pool, {"plans": plans, "trades": selected}, canonical
            )
            self.assertEqual(failed["status"], "FAIL")
            with self.assertRaisesRegex(RuntimeError, "canonical baseline"):
                require_canonical_reconciliation(failed)


class FrozenGateTests(unittest.TestCase):
    def test_threshold_boundaries_pass_and_october_is_not_gated(self):
        gate, diagnostics = frozen_acceptance_checks(
            passing_aggregate(), passing_monthly()
        )
        self.assertTrue(all(gate.values()), gate)
        self.assertEqual(diagnostics["positive_full_months_at_2_cost"], 6)
        self.assertEqual(diagnostics["positive_full_months_at_5_cost"], 5)
        self.assertTrue(diagnostics["october_partial_monitor_excluded_from_gate"])
        self.assertFalse(FROZEN_GATES["october_partial_monitor_is_gated"])

    def test_each_aggregate_threshold_is_enforced(self):
        failures = {
            "minimum_150_trades": ("trades", 149),
            "minimum_1_trade_per_day": ("trades_per_day", 0.99),
            "minimum_70pct_active_days": ("active_day_pct", 69.99),
            "win_rate_at_2_cost": ("win_rate", 59.99),
            "wilson_lcb_at_2_cost": ("wilson_lcb_at_2_cost", 0.549),
            "profit_factor_at_2_cost": ("profit_factor", 1.299),
            "profit_factor_at_3_cost": ("pf_at_3_cost", 1.199),
            "profit_factor_at_5_cost": ("pf_at_5_cost", 1.099),
            "average_trade_at_2_cost": ("average_trade", 3.99),
            "net_to_marked_drawdown_at_2_cost": (
                "net_to_marked_drawdown", 1.999
            ),
            "net_to_marked_drawdown_at_5_cost": (
                "net_to_marked_dd_at_5_cost", 0.999
            ),
            "positive_after_best_1pct_trades_removed": (
                "best_1pct_removed_net", 0.0
            ),
            "positive_after_best_5_days_removed": (
                "best_5_days_removed_net", 0.0
            ),
            "five_session_block_bootstrap_lcb_positive": (
                "bootstrap_daily_mean_lcb", 0.0
            ),
        }
        for gate_name, (field, bad_value) in failures.items():
            with self.subTest(gate=gate_name):
                aggregate = passing_aggregate()
                aggregate[field] = bad_value
                gate, _ = frozen_acceptance_checks(
                    aggregate, passing_monthly()
                )
                self.assertFalse(gate[gate_name])

    def test_monthly_inventory_cadence_and_quarters_are_enforced(self):
        monthly = passing_monthly()
        first_overlay = monthly.index[
            monthly.policy.eq("structured_discretion")
        ][0]
        monthly.loc[first_overlay, "trades_per_day"] = 0.74
        gate, _ = frozen_acceptance_checks(passing_aggregate(), monthly)
        self.assertFalse(gate["each_full_month_minimum_0_75_trade_per_day"])

        missing = passing_monthly().loc[
            ~(
                passing_monthly().policy.eq("structured_discretion")
                & passing_monthly().plan_month.eq("2026-09")
            )
        ]
        gate, _ = frozen_acceptance_checks(passing_aggregate(), missing)
        self.assertFalse(gate["minimum_6_of_7_positive_months_at_2_cost"])
        self.assertFalse(gate["q3_positive_at_5_cost"])


class MonthlyPipelineTests(unittest.TestCase):
    @staticmethod
    def fake_route(month_pool: pd.DataFrame, config) -> dict:
        filtered = month_pool.copy()
        accepted = filtered.iloc[[0]].copy()
        baseline = filtered.copy()
        discretion = accepted.copy()
        decisions = filtered[["candidate_id", "sleeve", "entry_time"]].copy()
        decisions["discretion_accept"] = [True, False]
        decisions["discretion_reason"] = ["accepted", "fresh_touch;score_below_4"]
        decisions["trend_score"] = [5, 3]
        decisions["cash_score"] = [0, 0]
        decisions["trend_mandatory_pass"] = [True, True]
        decisions["cash_mandatory_pass"] = [False, False]
        for column in (
            "point_15m_alignment", "point_trend_fresh",
            "point_signal_volatility", "point_planned_entry_quality",
            "point_level_clearance", "point_cash_30m_momentum",
            "point_cash_vwap_distance", "point_context_volatility",
        ):
            decisions[column] = [True, False]
        decisions["route_disposition"] = ["selected", "filtered"]
        decisions["route_reason"] = ["selected", "structured_discretion"]
        decisions["route_selected_candidate_id"] = [
            accepted.iloc[0].candidate_id, pd.NA
        ]
        return {
            "filtered": filtered,
            "accepted": accepted,
            "baseline_trades": baseline,
            "discretion_trades": discretion,
            "decisions": decisions,
        }

    def test_monthly_pipeline_separates_full_test_from_october_monitor(self):
        rows = []
        dates = []
        for month in list(WALK_FORWARD_MONTHS) + [MONITOR_MONTH]:
            day = f"{month}-05"
            dates.append(day)
            rows.extend([
                trade(f"{month}:a", f"{day}T14:00Z", net=8.0),
                trade(f"{month}:b", f"{day}T14:10Z", net=-4.0),
            ])
        pool = pd.DataFrame(rows)
        pool["discretion_available_at"] = pool.entry_time
        with patch(
            "experiments.run_mnq_structured_discretion.route_selected_month",
            side_effect=self.fake_route,
        ):
            result = run_monthly_overlay(pool, dates, plan_rows())
        self.assertEqual(result["baseline_aggregate"]["trades"], 14)
        self.assertEqual(result["discretion_aggregate"]["trades"], 7)
        self.assertEqual(result["baseline_monitor"]["trades"], 2)
        self.assertEqual(result["discretion_monitor"]["trades"], 1)
        self.assertEqual(len(result["attrition"]), 32)
        self.assertEqual(len(result["monthly"]), 16)
        self.assertTrue(
            result["monthly"].loc[
                result["monthly"].plan_month.eq(MONITOR_MONTH),
                "evaluation_kind",
            ].eq("partial_monitor").all()
        )
        audit = audit_outputs(
            pool, dates, plan_rows(), result,
            {"status": "PASS", "checks": []},
        )
        self.assertEqual(audit["status"], "PASS", audit)


class ReasonAndLifecycleTests(unittest.TestCase):
    def test_multi_reason_rejections_are_counted_once_per_reason(self):
        decisions = pd.DataFrame([
            {
                "plan_month": "2026-03", "evaluation_kind": "walk_forward_test",
                "sleeve": TREND_PULLBACK, "pipeline_stage": "structured_discretion",
                "discretion_accept": False,
                "discretion_reason": "fresh_touch;score_below_4",
                "route_disposition": "filtered", "route_reason": "structured_discretion",
            },
            {
                "plan_month": "2026-03", "evaluation_kind": "walk_forward_test",
                "sleeve": TREND_PULLBACK, "pipeline_stage": "precision_config",
                "discretion_accept": False,
                "discretion_reason": "precision_config_excluded",
                "route_disposition": "filtered", "route_reason": "precision_config",
            },
        ])
        result = rejection_reason_counts(decisions)
        self.assertEqual(set(result.reason), {
            "fresh_touch", "score_below_4", "precision_config_excluded"
        })
        self.assertTrue(result.candidates.eq(1).all())

    def test_run_refuses_an_existing_output_before_loading_data(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            output = root / "already-there"
            output.mkdir()
            with self.assertRaisesRegex(FileExistsError, "Refusing to overwrite"):
                run(root, output)

    def test_source_inventory_includes_overlay_and_runner(self):
        paths = executed_source_paths(Path("project"))
        self.assertIn("mnq_structured_discretion.py", paths)
        self.assertIn("run_mnq_structured_discretion.py", paths)
        self.assertIn("test_run_mnq_structured_discretion.py", paths)


if __name__ == "__main__":
    unittest.main()
