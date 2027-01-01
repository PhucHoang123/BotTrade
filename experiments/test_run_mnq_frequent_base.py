from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments.mnq_frequent_base import (
    BASE_STATE,
    BOTH_CONFIRM,
    CASH_MOMENTUM,
    TREND_PULLBACK,
)
from experiments.run_mnq_frequent_base import (
    BASELINE_COST,
    CURRENT_EXIT_LOCK5,
    _marked_drawdown,
    classify_primary,
    normalize_current_trend_candidates,
    performance_metrics,
    primary_gate,
    reconstruct_marked_paths,
)


def minute_path(start: str, periods: int = 6) -> pd.DataFrame:
    index = pd.date_range(start, periods=periods, freq="min", tz="UTC")
    return pd.DataFrame({
        "open": np.full(periods, 100.0),
        "high": np.arange(periods, dtype=float) + 101.0,
        "low": np.full(periods, 99.0),
        "close": np.full(periods, 100.0),
        "volume": np.full(periods, 10.0),
        "instrument_id": np.full(periods, 7),
        "eligible": np.ones(periods, dtype=bool),
    }, index=index)


def candidate(
    candidate_id: str,
    entry: str,
    exit_: str,
    *,
    sleeve: str = TREND_PULLBACK,
    net: float = 5.0,
    reason: str = "time",
) -> dict:
    return {
        "candidate_id": candidate_id,
        "sleeve": sleeve,
        "entry_time": pd.Timestamp(entry),
        "exit_time": pd.Timestamp(exit_),
        "source_available_at": pd.Timestamp(entry),
        "side": 1,
        "direction": "long",
        "instrument_id": 7,
        "quantity": 1,
        "exit_reason": reason,
        "entry_price": 100.25,
        "exit_price": 103.25,
        "gross_before_costs": net + BASELINE_COST,
        "commission_dollars": 1.0,
        "slippage_dollars": 1.0,
        "modeled_costs": BASELINE_COST,
        "net_dollars": net,
    }


class MarkedPathTests(unittest.TestCase):
    def test_reconstruction_ends_at_reconciled_net(self):
        minute = minute_path("2026-01-05T14:00:00Z")
        rows = pd.DataFrame([
            candidate(
                "TREND_PULLBACK:1", "2026-01-05T14:00:00Z",
                "2026-01-05T14:03:00Z", net=5.0,
            )
        ])
        result = reconstruct_marked_paths(minute, rows)
        offsets = result.marked_offsets.iloc[0]
        self.assertEqual(offsets[-1], 5.0)
        self.assertTrue(all(np.isfinite(offsets)))
        self.assertGreater(_marked_drawdown(result), 0)

    def test_stop_terminal_does_not_credit_terminal_adverse_extreme(self):
        minute = minute_path("2026-01-05T14:00:00Z", 3)
        rows = pd.DataFrame([
            candidate(
                "TREND_PULLBACK:1", "2026-01-05T14:00:00Z",
                "2026-01-05T14:01:00Z", net=-8.0, reason="stop",
            )
        ])
        result = reconstruct_marked_paths(minute, rows)
        offsets = result.marked_offsets.iloc[0]
        self.assertEqual(offsets[-1], -8.0)
        # Initial liquidation, favorable terminal excursion, final stop.
        self.assertEqual(len(offsets), 3)


class DiagnosticNormalizationTests(unittest.TestCase):
    def test_current_exit_selects_only_10m_1r_volume_confirmed_trend(self):
        opportunities = pd.DataFrame([
            {
                "opportunity_id": 1, "prospective_fill_time": "2026-01-05T14:00Z",
                "source_available_at": "2026-01-05T14:00Z", "family": TREND_PULLBACK,
                "volume_ratio": 1.1, "side": 1, "direction": "long", "instrument_id": 7,
            },
            {
                "opportunity_id": 2, "prospective_fill_time": "2026-01-05T14:10Z",
                "source_available_at": "2026-01-05T14:10Z", "family": TREND_PULLBACK,
                "volume_ratio": 0.9, "side": 1, "direction": "long", "instrument_id": 7,
            },
        ])
        outcomes = pd.DataFrame([
            {
                "opportunity_id": opportunity, "horizon_minutes": horizon,
                "target_r": target, "exit_reason": "time", "elapsed_minutes": horizon,
                "net_dollars": 3.0, "gross_dollars": 4.0,
                "commission_dollars": 1.0, "slippage_dollars": 1.0,
                "entry_price": 100.25,
            }
            for opportunity in (1, 2)
            for horizon, target in ((10, 1.0), (15, 2.0))
        ])
        result = normalize_current_trend_candidates(opportunities, outcomes)
        self.assertEqual(result.candidate_id.tolist(), ["TREND_PULLBACK:1"])
        self.assertIn("POST_HOC_2026_MINED", result.source_rule.iloc[0])


class PerformanceTests(unittest.TestCase):
    def test_cost_scenarios_and_trend_cadence_use_correct_denominators(self):
        rows = pd.DataFrame([
            {
                **candidate(
                    "TREND_PULLBACK:1", "2026-01-05T14:00Z",
                    "2026-01-05T14:01Z", net=10.0,
                ),
                "marked_offsets": (-2.0, 10.0),
            },
            {
                **candidate(
                    "CASH_MOMENTUM:2", "2026-01-06T20:30Z",
                    "2026-01-06T21:00Z", sleeve=CASH_MOMENTUM, net=-4.0,
                ),
                "marked_offsets": (-2.0, -4.0),
            },
        ])
        calendar = pd.DataFrame({
            "session_date": ["2026-01-05", "2026-01-06"],
            "regime": ["trend_normal_vol", "balance_normal_vol"],
        })
        result = performance_metrics(
            BASE_STATE, "current_regime_2026", rows, rows,
            ["2026-01-05", "2026-01-06"], calendar,
        )
        self.assertEqual(result["net_pnl"], 6.0)
        self.assertEqual(result["net_at_3_cost"], 4.0)
        self.assertEqual(result["net_at_5_cost"], 0.0)
        self.assertEqual(result["trend_trades_per_trend_day"], 1.0)
        self.assertEqual(result["trend_active_pct"], 100.0)

    def test_bootstrap_is_opt_in_for_the_primary_summary_only(self):
        rows = pd.DataFrame([{
            **candidate(
                "TREND_PULLBACK:1", "2026-01-05T14:00Z",
                "2026-01-05T14:01Z", net=10.0,
            ),
            "marked_offsets": (-2.0, 10.0),
        }])
        calendar = pd.DataFrame({
            "session_date": ["2026-01-05"],
            "regime": ["trend_normal_vol"],
        })
        arguments = (
            BOTH_CONFIRM, "current_regime_2026", rows, rows,
            ["2026-01-05"], calendar,
        )
        with patch(
            "experiments.run_mnq_frequent_base._bootstrap_lcb",
            return_value=1.25,
        ) as bootstrap:
            default = performance_metrics(*arguments)
            self.assertIsNone(default["bootstrap_daily_lcb"])
            bootstrap.assert_not_called()

            primary = performance_metrics(*arguments, compute_bootstrap=True)
            self.assertEqual(primary["bootstrap_daily_lcb"], 1.25)
            bootstrap.assert_called_once()

    def test_primary_gate_has_separate_combined_and_trend_cadence(self):
        passing = {
            "trades_per_day": 1.0, "active_day_pct": 80.0,
            "min_completed_quarter_trades_per_day": 0.75,
            "min_completed_quarter_active_day_pct": 60.0,
            "trend_trades_per_trend_day": 1.0, "trend_active_pct": 80.0,
            "profit_factor": 1.3, "average_trade": 4.0,
            "net_to_marked_drawdown": 1.2, "net_at_3_cost": 100.0,
            "pf_at_3_cost": 1.1, "net_at_5_cost": 20.0,
            "best_1pct_removed_net": 50.0, "bootstrap_daily_lcb": 0.1,
            "positive_completed_2026_quarters": 2,
        }
        self.assertTrue(all(primary_gate(passing).values()))
        passing["trend_active_pct"] = 40.0
        checks = primary_gate(passing)
        self.assertTrue(checks["combined_active_days"])
        self.assertFalse(checks["trend_active_trend_days"])

    def test_primary_classification_boundaries(self):
        years = pd.DataFrame({
            "profit_factor": [1.1, 1.0, 1.2, 0.9],
            "net_pnl": [10.0, 5.0, 8.0, -1.0],
        })
        self.assertEqual(
            classify_primary(False, 1.1, years), "FAILED_PRIMARY"
        )
        self.assertEqual(
            classify_primary(True, 1.1, years),
            "ROBUST_RETROSPECTIVE_CANDIDATE",
        )
        weak = years.copy()
        weak.loc[3, "profit_factor"] = 0.8
        self.assertEqual(
            classify_primary(True, 1.1, weak), "CURRENT_REGIME_HYPOTHESIS"
        )
        flat = years.copy()
        flat["net_pnl"] = [-1.0, -1.0, 1.0, 1.0]
        self.assertEqual(
            classify_primary(True, 1.05, flat), "UNVALIDATED_INCONCLUSIVE"
        )


if __name__ == "__main__":
    unittest.main()
