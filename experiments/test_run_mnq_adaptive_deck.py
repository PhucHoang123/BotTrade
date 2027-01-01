from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from experiments.run_mnq_adaptive_deck import (
    build_planning_history,
    digest,
    filter_candidate_universe,
    load_daily_session,
    normalize_momentum_candidates,
    normalize_range_candidates,
    normalize_scalp_candidates,
    performance_metrics,
    route_always_on,
    validate_candidates,
    verify_range_refinement,
    verify_research_artifact,
)


def _outcomes(ids, *, horizon=15, target=2.0, mode=None):
    rows = []
    for opportunity_id in ids:
        row = {
            "opportunity_id": opportunity_id,
            "horizon_minutes": horizon,
            "target_r": target,
            "exit_reason": "target",
            "elapsed_minutes": 2,
            "entry_price": 100.25,
            "stop_price": 99.25,
            "target_price": 102.25,
            "gross_dollars": 10.0,
            "commission_dollars": 1.0,
            "slippage_dollars": 1.0,
            "net_dollars": 9.0,
        }
        if mode is not None:
            row["target_mode"] = mode
        rows.append(row)
    return pd.DataFrame(rows)


class ArtifactVerificationTests(unittest.TestCase):
    def test_saved_source_hash_must_match(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "source").mkdir()
            source = folder / "source" / "model.py"
            source.write_text("value = 1\n", encoding="utf-8")
            (folder / "audit.json").write_text(
                json.dumps({"status": "PASS"}), encoding="utf-8"
            )
            (folder / "source_hashes.json").write_text(
                json.dumps({"model.py": digest(source)}), encoding="utf-8"
            )
            result = verify_research_artifact(
                folder, "audit.json", ("audit.json", "source_hashes.json")
            )
            self.assertEqual(result["audit_status"], "PASS")
            source.write_text("value = 2\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "source hash mismatch"):
                verify_research_artifact(
                    folder, "audit.json", ("audit.json", "source_hashes.json")
                )

    def test_daily_session_manifest_and_eligibility(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            csv_path = folder / "daily_session.csv"
            pd.DataFrame([
                {
                    "bar_start": "2025-01-01T23:00:00Z",
                    "bar_end": "2025-01-02T23:00:00Z",
                    "available_at": "2025-01-02T23:00:00Z",
                    "open": 100, "high": 110, "low": 90, "close": 105,
                    "multiple_contracts": False, "partial_period": False,
                    "provider_quality_flagged": False,
                    "tradable_without_roll_review": True,
                },
                {
                    "bar_start": "2025-01-02T23:00:00Z",
                    "bar_end": "2025-01-03T23:00:00Z",
                    "available_at": "2025-01-03T23:00:00Z",
                    "open": 105, "high": 111, "low": 101, "close": 109,
                    "multiple_contracts": True, "partial_period": False,
                    "provider_quality_flagged": False,
                    "tradable_without_roll_review": False,
                },
            ]).to_csv(csv_path, index=False)
            (folder / "daily_session.manifest.json").write_text(
                json.dumps({"sha256": digest(csv_path)}), encoding="utf-8"
            )
            (folder / "independent_audit.json").write_text(
                json.dumps({"status": "PASS"}), encoding="utf-8"
            )
            frame, provenance = load_daily_session(folder)
            self.assertEqual(frame.eligible.tolist(), [True, False])
            self.assertEqual(frame.session_date.astype(str).tolist(), [
                "2025-01-02", "2025-01-03",
            ])
            self.assertEqual(provenance["eligible_rows"], 1)

    def test_range_refinement_verifies_frozen_rule_and_source_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            refinement = root / "refinement"
            source.mkdir()
            refinement.mkdir()
            for name, contents in (
                ("opportunities.csv", "id\n1\n"),
                ("outcomes.csv", "id\n1\n"),
                ("independent_audit.json", '{"status":"PASS"}\n'),
            ):
                (source / name).write_text(contents, encoding="utf-8")
            pd.DataFrame([{
                "variant": "overnight_before_noon",
                "volume_rule": "volume>=1",
                "hold_minutes": 30,
            }]).to_csv(refinement / "selected_candidate.csv", index=False)
            (refinement / "independent_audit.json").write_text(
                '{"status":"PASS"}\n', encoding="utf-8"
            )
            declared = {
                name: digest(source / name)
                for name in (
                    "opportunities.csv", "outcomes.csv", "independent_audit.json"
                )
            }
            (refinement / "input_hashes.json").write_text(
                json.dumps(declared), encoding="utf-8"
            )
            (refinement / "results.json").write_text(
                json.dumps({"source_output": str(source.resolve())}),
                encoding="utf-8",
            )
            result = verify_range_refinement(refinement, source)
            self.assertEqual(result["verified_input_hashes"], 3)
            (source / "outcomes.csv").write_text("id\n2\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "input hash mismatch"):
                verify_range_refinement(refinement, source)


class CandidateNormalizationTests(unittest.TestCase):
    def test_scalp_filters_are_exact_and_costs_are_comparable(self):
        opportunities = pd.DataFrame([
            {"opportunity_id": 1, "prospective_fill_time": "2026-01-02T15:00:00Z", "source_available_at": "2026-01-02T15:00:00Z", "family": "TREND_PULLBACK", "direction": "long", "side": 1, "instrument_id": 10, "volume_ratio": 1.2},
            {"opportunity_id": 2, "prospective_fill_time": "2026-01-02T15:10:00Z", "source_available_at": "2026-01-02T15:10:00Z", "family": "TREND_PULLBACK", "direction": "long", "side": 1, "instrument_id": 10, "volume_ratio": .9},
            {"opportunity_id": 3, "prospective_fill_time": "2026-01-02T15:20:00Z", "source_available_at": "2026-01-02T15:20:00Z", "family": "LEVEL_SWEEP", "direction": "short", "side": -1, "instrument_id": 10, "volume_ratio": 1.0},
            {"opportunity_id": 4, "prospective_fill_time": "2026-01-02T15:30:00Z", "source_available_at": "2026-01-02T15:30:00Z", "family": "LEVEL_SWEEP", "direction": "long", "side": 1, "instrument_id": 10, "volume_ratio": 1.0},
        ])
        trend = _outcomes([1, 2, 3, 4], horizon=15)
        level = _outcomes([1, 2, 3, 4], horizon=10)
        rows = normalize_scalp_candidates(
            opportunities, pd.concat([trend, level], ignore_index=True)
        )
        self.assertEqual(set(rows.candidate_id), {"TREND_PULLBACK:1", "LEVEL_SWEEP:3"})
        self.assertTrue(rows.modeled_costs.eq(2).all())
        self.assertTrue(rows.gross_before_costs.eq(11).all())
        validate_candidates(rows, require_all_sleeves=False)

    def test_range_includes_middle_bucket_but_excludes_noon(self):
        opportunities = pd.DataFrame([
            {"opportunity_id": 1, "prospective_fill_time": "2026-01-05T16:30:00Z", "source_available_at": "2026-01-05T16:30:00Z", "family": "RANGE_REJECTION", "setup_type": "overnight_sweep", "direction": "short", "side": -1, "instrument_id": 10, "volume_ratio": 1.1},
            {"opportunity_id": 2, "prospective_fill_time": "2026-01-05T17:00:00Z", "source_available_at": "2026-01-05T17:00:00Z", "family": "RANGE_REJECTION", "setup_type": "overnight_sweep", "direction": "short", "side": -1, "instrument_id": 10, "volume_ratio": 1.1},
            {"opportunity_id": 3, "prospective_fill_time": "2026-01-05T16:00:00Z", "source_available_at": "2026-01-05T16:00:00Z", "family": "RANGE_REJECTION", "setup_type": "vwap_exhaustion", "direction": "short", "side": -1, "instrument_id": 10, "volume_ratio": 1.1},
        ])
        rows = normalize_range_candidates(
            opportunities, _outcomes([1, 2, 3], horizon=30, mode="VWAP")
        )
        self.assertEqual(rows.candidate_id.tolist(), ["RANGE_REJECTION:1"])

    def test_momentum_selects_only_baseline_scenario(self):
        opportunities = pd.DataFrame({
            "opportunity_id": [7],
            "source_available_at": ["2026-01-05T15:00:00Z"],
        })
        base = {
            "variant": "CASH_MOMENTUM_1530_1600", "family": "NY_CASH_INTRADAY_MOMENTUM",
            "opportunity_id": 7, "entry_time": "2026-01-05T20:30:00Z",
            "exit_time": "2026-01-05T21:00:00Z", "side": 1,
            "direction": "long", "instrument_id": 10, "quantity": 1,
            "exit_reason": "cash_close", "entry_price": 100.25,
            "exit_price": 102.25, "commission_dollars": 1.0,
            "slippage_dollars": 1.0, "modeled_costs": 2.0,
            "gross_before_costs": 4.0, "net_dollars": 2.0,
        }
        trades = pd.DataFrame([
            {**base, "slippage_points_per_side": .25},
            {**base, "slippage_points_per_side": .50, "modeled_costs": 3.0, "net_dollars": 1.0},
        ])
        rows = normalize_momentum_candidates(opportunities, trades)
        self.assertEqual(rows.candidate_id.tolist(), ["CASH_MOMENTUM:7"])
        validate_candidates(rows, require_all_sleeves=False)


class RoutingAndMetricTests(unittest.TestCase):
    def _candidates(self):
        return pd.DataFrame([
            {"candidate_id": "b", "sleeve": "TREND_PULLBACK", "entry_time": pd.Timestamp("2026-01-02T15:00Z"), "exit_time": pd.Timestamp("2026-01-02T15:10Z"), "net_dollars": 10.0, "gross_before_costs": 12.0, "modeled_costs": 2.0},
            {"candidate_id": "a", "sleeve": "LEVEL_SWEEP", "entry_time": pd.Timestamp("2026-01-02T15:00Z"), "exit_time": pd.Timestamp("2026-01-02T15:04Z"), "net_dollars": -5.0, "gross_before_costs": -3.0, "modeled_costs": 2.0},
            {"candidate_id": "c", "sleeve": "TREND_PULLBACK", "entry_time": pd.Timestamp("2026-01-02T15:03Z"), "exit_time": pd.Timestamp("2026-01-02T15:05Z"), "net_dollars": 3.0, "gross_before_costs": 5.0, "modeled_costs": 2.0},
            {"candidate_id": "d", "sleeve": "TREND_PULLBACK", "entry_time": pd.Timestamp("2026-01-02T15:04Z"), "exit_time": pd.Timestamp("2026-01-02T15:06Z"), "net_dollars": 4.0, "gross_before_costs": 6.0, "modeled_costs": 2.0},
        ])

    def test_always_on_uses_priority_and_allows_entry_at_exit(self):
        trades, audit = route_always_on(self._candidates())
        self.assertEqual(trades.candidate_id.tolist(), ["a", "d"])
        self.assertEqual(len(audit), 4)
        reason = audit.set_index("candidate_id").loc["c", "reason"]
        self.assertEqual(reason, "position_busy")

    def test_common_universe_filter_applies_same_dates_to_all_sleeves(self):
        candidates = self._candidates().copy()
        candidates.loc[3, "entry_time"] = pd.Timestamp("2026-01-03T15:04Z")
        included, excluded = filter_candidate_universe(
            candidates, {pd.Timestamp("2026-01-02").date()}
        )
        self.assertEqual(set(included.candidate_id), {"a", "b", "c"})
        self.assertEqual(excluded.candidate_id.tolist(), ["d"])
        self.assertEqual(
            excluded.exclusion_reason.iloc[0],
            "outside_common_eligible_session",
        )

    def test_planning_history_removes_overlaps_within_each_sleeve(self):
        candidates = self._candidates()
        planning = build_planning_history(candidates)
        self.assertEqual(set(planning.candidate_id), {"a", "b"})
        trend = planning.loc[planning.sleeve.eq("TREND_PULLBACK")]
        self.assertEqual(trend.candidate_id.tolist(), ["b"])

    def test_performance_metrics_include_cost_stress(self):
        trades = pd.DataFrame({
            "candidate_id": ["a", "b", "c"],
            "entry_time": pd.to_datetime([
                "2026-01-02T15:00Z", "2026-01-02T16:00Z", "2026-01-03T15:00Z",
            ]),
            "exit_time": pd.to_datetime([
                "2026-01-02T15:10Z", "2026-01-02T16:10Z", "2026-01-03T15:10Z",
            ]),
            "net_dollars": [10.0, -5.0, -5.0],
            "gross_before_costs": [12.0, -3.0, -3.0],
            "modeled_costs": [2.0, 2.0, 2.0],
        })
        result = performance_metrics(trades, available_days=2)
        self.assertEqual(result["trades"], 3)
        self.assertEqual(result["active_days"], 2)
        self.assertAlmostEqual(result["profit_factor"], 1.0)
        self.assertAlmostEqual(result["closed_max_drawdown"], 10.0)
        self.assertAlmostEqual(result["best_trade_removed_net"], -10.0)
        self.assertEqual(result["max_consecutive_losses"], 2)
        self.assertAlmostEqual(result["stress_3_cost_net"], -3.0)
        self.assertAlmostEqual(result["stress_5_cost_net"], -9.0)


if __name__ == "__main__":
    unittest.main()
