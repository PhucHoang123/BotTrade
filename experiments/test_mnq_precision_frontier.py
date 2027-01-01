from __future__ import annotations

import math
import unittest

import pandas as pd

from experiments.mnq_frequent_base import CASH_MOMENTUM, TREND_PULLBACK
from experiments.mnq_precision_frontier import (
    CONFIGS,
    PrecisionConfig,
    TUNED_THRESHOLDS,
    WALK_FORWARD_MONTHS,
    _cache_slice,
    _marked_drawdown,
    _pool_before,
    build_route_cache,
    filter_config,
    performance_metrics,
    research_acceptance_checks,
    route_config,
    run_walk_forward,
    select_config,
    validate_configs,
    wilson_lower_bound,
)


def candidate(
    candidate_id: str,
    entry: str,
    *,
    sleeve: str = TREND_PULLBACK,
    minutes: int = 1,
    net: float = 8.0,
    fresh: bool = True,
    confirmed: bool = True,
    volume: float = 1.4,
    volatility: float = 1.1,
    strength: float = 0.8,
    bucket: str = "NY early",
    direction: str = "long",
    exit_time: str | None = None,
) -> dict:
    stamp = pd.Timestamp(entry)
    exit_stamp = pd.Timestamp(exit_time) if exit_time else stamp + pd.Timedelta(minutes=minutes)
    return {
        "candidate_id": candidate_id,
        "sleeve": sleeve,
        "entry_time": stamp,
        "exit_time": exit_stamp,
        "decision_available_at": stamp,
        "net_dollars": net,
        "gross_before_costs": net + 2.0,
        "marked_offsets": (-2.0, net),
        "direction": direction,
        "cash_confirmed": confirmed,
        "trend_fresh": fresh,
        "signal_volume_ratio": volume if sleeve == TREND_PULLBACK else 0.0,
        "signal_volatility_ratio": volatility if sleeve == TREND_PULLBACK else 0.0,
        "signal_trend_strength": strength if sleeve == TREND_PULLBACK else 0.0,
        "signal_time_bucket": bucket if sleeve == TREND_PULLBACK else "cash",
    }


class GridTests(unittest.TestCase):
    def test_grid_is_small_and_preserves_exactly_three_tuned_thresholds(self):
        self.assertLessEqual(len(validate_configs(CONFIGS)), 20)
        self.assertIn("BASELINE", {config.config_id for config in CONFIGS})
        self.assertEqual(len(TUNED_THRESHOLDS), 3)

    def test_filters_use_only_declared_signal_fields(self):
        rows = pd.DataFrame([
            candidate("TREND_PULLBACK:1", "2026-01-05T14:00Z", volume=1.2),
            candidate("TREND_PULLBACK:2", "2026-01-05T14:10Z", volume=1.3),
            candidate(
                "CASH_MOMENTUM:3", "2026-01-05T20:30Z",
                sleeve=CASH_MOMENTUM, confirmed=False,
            ),
        ])
        selected = filter_config(
            rows, PrecisionConfig("TEST", "volume125", "confirmed", 2)
        )
        self.assertEqual(selected.candidate_id.tolist(), ["TREND_PULLBACK:2"])

    def test_filtering_happens_before_routing(self):
        rows = pd.DataFrame([
            candidate(
                "TREND_PULLBACK:old", "2026-01-05T14:00Z",
                minutes=10, fresh=False, net=-10,
            ),
            candidate(
                "TREND_PULLBACK:fresh", "2026-01-05T14:06Z",
                minutes=1, fresh=True, net=10,
            ),
        ])
        baseline, _ = route_config(rows, PrecisionConfig("BASE", "base"))
        filtered, _ = route_config(rows, PrecisionConfig("FRESH", "fresh", complexity=1))
        self.assertEqual(baseline.candidate_id.tolist(), ["TREND_PULLBACK:old"])
        self.assertEqual(filtered.candidate_id.tolist(), ["TREND_PULLBACK:fresh"])


class MetricTests(unittest.TestCase):
    def test_wilson_bound_is_not_a_100_percent_guarantee(self):
        self.assertAlmostEqual(wilson_lower_bound(30, 30), 0.917278, places=5)
        self.assertLess(wilson_lower_bound(250, 250), 1.0)
        self.assertIsNone(wilson_lower_bound(0, 0))

    def test_metrics_count_breakeven_as_not_a_win_and_reconcile_stress(self):
        rows = pd.DataFrame([
            candidate("TREND_PULLBACK:1", "2026-01-05T14:00Z", net=8.0),
            candidate("TREND_PULLBACK:2", "2026-01-05T14:10Z", net=0.0),
        ])
        result = performance_metrics(rows, ["2026-01-05"])
        self.assertEqual(result["wins"], 1)
        self.assertEqual(result["breakeven"], 1)
        self.assertEqual(result["win_rate"], 50.0)
        self.assertFalse(result["observed_100pct_wins"])
        self.assertEqual(result["net_pnl"], 8.0)
        self.assertEqual(result["net_at_3_cost"], 6.0)
        self.assertEqual(result["net_at_5_cost"], 2.0)
        self.assertEqual(result["wins_at_5_cost"], 1)
        self.assertEqual(result["breakeven_at_5_cost"], 0)
        self.assertEqual(result["losses_at_5_cost"], 1)
        self.assertAlmostEqual(
            result["wilson_lcb_at_5_cost"], wilson_lower_bound(1, 2)
        )

    def test_metric_denominator_rejects_an_outside_trade(self):
        rows = pd.DataFrame([
            candidate("TREND_PULLBACK:1", "2026-01-06T14:00Z")
        ])
        with self.assertRaisesRegex(ValueError, "outside the eligible"):
            performance_metrics(rows, ["2026-01-05"])

    def test_marked_drawdown_charges_extra_cost_once_per_trade(self):
        rows = pd.DataFrame([
            candidate("TREND_PULLBACK:1", "2026-01-05T14:00Z", net=10.0),
            candidate("TREND_PULLBACK:2", "2026-01-05T14:10Z", net=-4.0),
        ])
        rows.at[0, "marked_offsets"] = (-2.0, 10.0)
        rows.at[1, "marked_offsets"] = (-3.0, -4.0)
        self.assertEqual(_marked_drawdown(rows), 4.0)
        self.assertEqual(_marked_drawdown(rows, extra_cost=3.0), 7.0)
        result = performance_metrics(rows, ["2026-01-05"])
        self.assertEqual(result["marked_drawdown"], 4.0)
        self.assertEqual(result["marked_dd_at_5_cost"], 7.0)
        self.assertEqual(result["net_to_marked_drawdown"], 1.5)
        self.assertEqual(result["net_to_marked_dd_at_5_cost"], 0.0)

    def test_daily_block_bootstrap_is_deterministic(self):
        dates = [f"2026-01-{day:02d}" for day in range(5, 15)]
        rows = pd.DataFrame([
            candidate(f"TREND_PULLBACK:{day}", f"{day}T14:00Z", net=8.0)
            for day in dates
        ])
        first = performance_metrics(rows, dates, compute_robustness=True)
        second = performance_metrics(rows, dates, compute_robustness=True)
        self.assertEqual(
            first["bootstrap_daily_mean_lcb"],
            second["bootstrap_daily_mean_lcb"],
        )
        self.assertGreater(first["bootstrap_daily_mean_lcb"], 0.0)


class SelectionTests(unittest.TestCase):
    def test_predeclared_baseline_fallback_is_flagged(self):
        dates = ["2026-01-05", "2026-01-06"]
        rows = pd.DataFrame([
            candidate(f"TREND_PULLBACK:{day}", f"{day}T14:00Z")
            for day in dates
        ])
        configs = (
            PrecisionConfig("BASELINE", "base", "all", 0),
            PrecisionConfig("FRESH_ONLY", "fresh", "all", 1),
        )
        winner, board = select_config(rows, dates, configs)
        selected = board.loc[board.selected].iloc[0]
        self.assertEqual(winner.config_id, "BASELINE")
        self.assertFalse(selected.selection_cadence_ok)
        self.assertTrue(selected.selection_fallback)

    def test_selection_ranks_on_five_dollar_cost_wilson(self):
        date = "2026-01-05"
        rows = []
        for number, minute in enumerate((0, 10, 20, 30)):
            is_fresh = number % 2 == 0
            rows.append(candidate(
                f"TREND_PULLBACK:{number}",
                f"{date}T14:{minute:02d}Z",
                net=8.0 if is_fresh else 1.0,
                fresh=is_fresh,
            ))
        configs = (
            PrecisionConfig("BASELINE", "base", "all", 0),
            PrecisionConfig("FRESH_ONLY", "fresh", "all", 1),
        )
        winner, board = select_config(pd.DataFrame(rows), [date], configs)
        baseline = board.loc[board.config_id.eq("BASELINE")].iloc[0]
        fresh = board.loc[board.config_id.eq("FRESH_ONLY")].iloc[0]
        self.assertEqual(baseline.win_rate, 100.0)
        self.assertEqual(baseline.win_rate_at_5_cost, 50.0)
        self.assertEqual(fresh.win_rate_at_5_cost, 100.0)
        self.assertGreater(
            fresh.wilson_lcb_at_5_cost, baseline.wilson_lcb_at_5_cost
        )
        self.assertEqual(winner.config_id, "FRESH_ONLY")

    def test_equal_results_choose_simpler_config_deterministically(self):
        dates = ["2026-01-05", "2026-01-06"]
        rows = []
        for day in dates:
            for number, hour in enumerate((14, 16)):
                rows.append(candidate(
                    f"TREND_PULLBACK:{day}:{number}", f"{day}T{hour}:00Z"
                ))
        configs = (
            PrecisionConfig("BASELINE", "base", "all", 0),
            PrecisionConfig("SAME_BUT_COMPLEX", "base", "exclude", 1),
        )
        winner, board = select_config(pd.DataFrame(rows), dates, configs)
        self.assertEqual(winner.config_id, "BASELINE")
        self.assertEqual(int(board.selected.sum()), 1)
        self.assertTrue(board.selection_cadence_ok.all())

    def test_future_changes_do_not_change_an_earlier_month_plan(self):
        dates = []
        rows = []
        months = ("2026-01", "2026-02") + WALK_FORWARD_MONTHS + ("2026-10",)
        for month_index, month in enumerate(months, start=1):
            date = f"{month}-05"
            dates.append(date)
            for number, hour in enumerate((14, 16)):
                rows.append(candidate(
                    f"TREND_PULLBACK:{month}:{number}",
                    f"{date}T{hour}:00Z",
                    net=10.0 if number == 0 else -4.0,
                    fresh=number == 0,
                ))
        pool = pd.DataFrame(rows)
        configs = (
            PrecisionConfig("BASELINE", "base", "all", 0),
            PrecisionConfig("FRESH_ONLY", "fresh", "all", 1),
        )
        first = run_walk_forward(pool, dates, configs)
        changed = pool.copy()
        future = changed.entry_time.ge(pd.Timestamp("2026-03-01", tz="UTC"))
        changed.loc[future, "net_dollars"] *= -100
        changed.loc[future, "gross_before_costs"] = changed.loc[future, "net_dollars"] + 2.0
        changed.loc[future, "marked_offsets"] = changed.loc[future, "net_dollars"].map(
            lambda value: (-2.0, float(value))
        )
        changed.loc[future, "signal_volume_ratio"] = 999.0
        changed.loc[future, "signal_trend_strength"] = 999.0
        changed.loc[future, "trend_fresh"] = ~changed.loc[future, "trend_fresh"]
        second = run_walk_forward(changed, dates, configs)
        first_march = first["plans"].loc[
            first["plans"].plan_month.eq("2026-03")
        ].iloc[0]
        second_march = second["plans"].loc[
            second["plans"].plan_month.eq("2026-03")
        ].iloc[0]
        self.assertEqual(first_march.selected_config, second_march.selected_config)
        self.assertEqual(first_march.training_wilson_lcb, second_march.training_wilson_lcb)

    def test_walk_forward_exports_precision_frontier_and_separate_gates(self):
        dates = []
        rows = []
        months = ("2026-01", "2026-02") + WALK_FORWARD_MONTHS + ("2026-10",)
        for month in months:
            date = f"{month}-05"
            dates.append(date)
            for number, hour in enumerate((14, 16)):
                rows.append(candidate(
                    f"TREND_PULLBACK:{month}:{number}", f"{date}T{hour}:00Z"
                ))
        configs = (
            PrecisionConfig("BASELINE", "base", "all", 0),
            PrecisionConfig("FRESH_ONLY", "fresh", "all", 1),
        )
        result = run_walk_forward(pd.DataFrame(rows), dates, configs)
        self.assertEqual(len(result["precision_board"]), 4)
        levels = set(result["precision_frontier"].minimum_trades_per_day)
        self.assertEqual(levels, {0.0, 0.5, 1.0, 2.0})
        self.assertIn("observed_100pct_wins", result["requested_100pct_gate"])
        self.assertIn("pf_at_5_cost", result["research_acceptance_gate"])
        self.assertTrue(result["monthly_gate"]["full_month_inventory"])

    def test_trade_crossing_plan_boundary_is_not_training_history(self):
        dates = ["2026-01-05", "2026-02-27"]
        rows = pd.DataFrame([
            candidate("TREND_PULLBACK:a", "2026-01-05T14:00Z"),
            candidate("TREND_PULLBACK:b", "2026-01-05T16:00Z"),
            candidate(
                "TREND_PULLBACK:cross", "2026-02-28T23:58-05:00",
                exit_time="2026-03-01T00:02-05:00",
            ),
        ])
        plan = pd.Timestamp("2026-03-01", tz="America/New_York").tz_convert("UTC")
        prefix = _pool_before(rows, plan)
        self.assertNotIn("TREND_PULLBACK:cross", set(prefix.candidate_id))

    def test_cached_route_slice_matches_direct_routing(self):
        dates = ["2026-01-05", "2026-01-06"]
        rows = []
        for day in dates:
            for number, minute in enumerate((0, 3, 10, 20)):
                rows.append(candidate(
                    f"TREND_PULLBACK:{day}:{number}",
                    f"{day}T14:{minute:02d}Z",
                    minutes=1,
                    fresh=number % 2 == 0,
                ))
        pool = pd.DataFrame(rows)
        configs = (
            PrecisionConfig("BASELINE", "base", "all", 0),
            PrecisionConfig("FRESH_ONLY", "fresh", "all", 1),
        )
        cache = build_route_cache(pool, configs)
        one_day = pool.loc[
            pd.to_datetime(pool.entry_time, utc=True).dt.strftime("%Y-%m-%d")
            .eq(dates[1])
        ]
        for config in configs:
            direct, direct_audit = route_config(one_day, config)
            cached = _cache_slice(cache[config.config_id]["trades"], [dates[1]])
            cached_audit = _cache_slice(
                cache[config.config_id]["audit"], [dates[1]]
            )
            self.assertEqual(
                direct.candidate_id.tolist(), cached.candidate_id.tolist()
            )
            self.assertEqual(
                direct_audit.candidate_id.tolist(), cached_audit.candidate_id.tolist()
            )

    def test_route_cache_rejects_a_reentry_lock_crossing_dates(self):
        rows = pd.DataFrame([candidate(
            "TREND_PULLBACK:late",
            "2026-01-05T23:58-05:00",
            exit_time="2026-01-05T23:59-05:00",
        )])
        with self.assertRaisesRegex(ValueError, "reentry lock"):
            build_route_cache(rows, (PrecisionConfig("BASELINE", "base"),))


class ResearchAcceptanceTests(unittest.TestCase):
    @staticmethod
    def passing_aggregate() -> dict:
        return {
            "win_rate": 60.0,
            "wilson_lcb_at_2_cost": 0.55,
            "profit_factor": 1.30,
            "average_trade": 4.0,
            "pf_at_3_cost": 1.20,
            "net_at_3_cost": 1.0,
            "pf_at_5_cost": 1.10,
            "net_at_5_cost": 1.0,
            "net_to_marked_drawdown": 2.0,
            "net_to_marked_dd_at_5_cost": 1.0,
            "best_1pct_removed_net": 1.0,
            "best_5_days_removed_net": 1.0,
            "bootstrap_daily_mean_lcb": 0.01,
        }

    @staticmethod
    def passing_monthly() -> pd.DataFrame:
        baseline = [100.0, 100.0, -1.0, 100.0, 100.0, 100.0, 100.0]
        stress = [80.0, 80.0, -20.0, 80.0, 80.0, -20.0, 80.0]
        return pd.DataFrame({
            "plan_month": list(WALK_FORWARD_MONTHS),
            "evaluation_kind": ["walk_forward_test"] * 7,
            "net_pnl": baseline,
            "net_at_5_cost": stress,
        })

    def test_exact_frozen_research_gate_passes_at_inclusive_thresholds(self):
        gate, diagnostics = research_acceptance_checks(
            self.passing_aggregate(),
            self.passing_monthly(),
            {"a": True},
            {"b": True},
        )
        self.assertTrue(all(gate.values()), gate)
        self.assertEqual(diagnostics["positive_full_months_at_2_cost"], 6)
        self.assertEqual(diagnostics["positive_full_months_at_5_cost"], 5)
        self.assertGreater(diagnostics["q2_net_at_5_cost"], 0.0)
        self.assertGreater(diagnostics["q3_net_at_5_cost"], 0.0)

    def test_each_aggregate_robustness_threshold_is_enforced(self):
        failures = {
            "win_rate_at_2_cost": ("win_rate", 59.99),
            "wilson_lcb_at_2_cost": ("wilson_lcb_at_2_cost", 0.549),
            "pf_at_2_cost": ("profit_factor", 1.299),
            "average_trade_at_2_cost": ("average_trade", 3.99),
            "pf_at_3_cost": ("pf_at_3_cost", 1.199),
            "net_at_3_cost": ("net_at_3_cost", 0.0),
            "pf_at_5_cost": ("pf_at_5_cost", 1.099),
            "net_at_5_cost": ("net_at_5_cost", 0.0),
            "net_to_marked_dd_at_2_cost": (
                "net_to_marked_drawdown", 1.999
            ),
            "net_to_marked_dd_at_5_cost": (
                "net_to_marked_dd_at_5_cost", 0.999
            ),
            "best_1pct_trades_removed": ("best_1pct_removed_net", 0.0),
            "best_5_days_removed": ("best_5_days_removed_net", 0.0),
            "daily_block_bootstrap_lcb": (
                "bootstrap_daily_mean_lcb", 0.0
            ),
        }
        for gate_name, (metric, bad_value) in failures.items():
            with self.subTest(gate=gate_name):
                aggregate = self.passing_aggregate()
                aggregate[metric] = bad_value
                gate, _ = research_acceptance_checks(
                    aggregate, self.passing_monthly(),
                    {"a": True}, {"b": True},
                )
                self.assertFalse(gate[gate_name])

    def test_monthly_inventory_and_distribution_gates_are_enforced(self):
        monthly = self.passing_monthly()
        missing, _ = research_acceptance_checks(
            self.passing_aggregate(), monthly.iloc[:-1],
            {"a": True}, {"b": True},
        )
        for name in (
            "every_full_month_cadence",
            "positive_full_months_at_2_cost",
            "positive_full_months_at_5_cost",
            "no_two_consecutive_losing_months_at_5_cost",
            "q2_positive_at_5_cost",
            "q3_positive_at_5_cost",
        ):
            self.assertFalse(missing[name], name)

        consecutive = monthly.copy()
        consecutive.loc[consecutive.plan_month.eq("2026-06"), "net_at_5_cost"] = -100.0
        gate, _ = research_acceptance_checks(
            self.passing_aggregate(), consecutive,
            {"a": True}, {"b": True},
        )
        self.assertFalse(gate["positive_full_months_at_5_cost"])
        self.assertFalse(gate["no_two_consecutive_losing_months_at_5_cost"])
        self.assertFalse(gate["q2_positive_at_5_cost"])

    def test_cadence_gates_are_kept_separate(self):
        gate, _ = research_acceptance_checks(
            self.passing_aggregate(), self.passing_monthly(),
            {"trades": False}, {"months": False},
        )
        self.assertFalse(gate["aggregate_cadence"])
        self.assertFalse(gate["every_full_month_cadence"])


if __name__ == "__main__":
    unittest.main()

