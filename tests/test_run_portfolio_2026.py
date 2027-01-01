"""Fast integrity tests for the frozen 2026 portfolio runner."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from portfolio_strategy import COMPONENTS, EXPERIMENT_ID
from research_log import append_event
from run_portfolio_2026 import (
    END_EXCLUSIVE,
    EXPECTED_SPEC_SHA256,
    SOURCE_FILES,
    SPEC_REL,
    START_INCLUSIVE,
    _annotate_closed_equity_marker,
    _metric_row,
    _read_spec,
    _registration,
    _slice_portfolio,
    _source_snapshot,
    _strategy_contribution,
    _tier_summary,
    _validate_spec,
)
from portfolio_risk import TieredPortfolioRiskPolicy


ROOT = Path(__file__).resolve().parent.parent


def empty_signals(times=(), strategy_id="S01"):
    index = pd.DatetimeIndex(pd.to_datetime(list(times), utc=True),
                             name="prospective_fill_time")
    return pd.DataFrame({"strategy_id": [strategy_id] * len(index)}, index=index)


class PortfolioRunnerIntegrityTests(unittest.TestCase):
    def test_closed_equity_marker_is_reported_without_changing_run_status(self):
        result = {
            "status": "completed",
            "last_processed": "2026-10-13T20:00:00+00:00",
            "trades": [
                {"exit_time": "2026-02-02T15:00:00+00:00", "final_equity": 26_249.0},
                {"exit_time": "2026-03-03T15:00:00+00:00", "final_equity": 26_250.0},
                {"exit_time": "2026-04-04T15:00:00+00:00", "final_equity": 27_200.0},
            ],
        }
        annotated = _annotate_closed_equity_marker(result)
        self.assertIs(annotated, result)
        self.assertEqual(annotated["status"], "completed")
        self.assertEqual(annotated["last_processed"], "2026-10-13T20:00:00+00:00")
        self.assertTrue(annotated["target_reached"])
        self.assertEqual(annotated["target_reached_time"],
                         "2026-03-03T15:00:00+00:00")

        missed = _annotate_closed_equity_marker({"status": "completed", "trades": []})
        self.assertFalse(missed["target_reached"])
        self.assertIsNone(missed["target_reached_time"])

    def test_frozen_spec_checksum_identity_and_half_open_period(self):
        spec, digest = _read_spec(ROOT / SPEC_REL)
        self.assertEqual(digest, EXPECTED_SPEC_SHA256)
        self.assertEqual(spec["experiment_id"], EXPERIMENT_ID)
        self.assertEqual(START_INCLUSIVE, "2026-01-01")
        self.assertEqual(END_EXCLUSIVE, "2026-10-14")
        self.assertEqual(spec["evaluation_period"]["start_inclusive"],
                         START_INCLUSIVE + "T00:00:00Z")
        self.assertEqual(spec["evaluation_period"]["end_exclusive"],
                         END_EXCLUSIVE + "T00:00:00Z")

    def test_read_spec_rejects_even_nonsemantic_byte_change(self):
        raw = (ROOT / SPEC_REL).read_bytes()
        with tempfile.TemporaryDirectory() as folder:
            changed = Path(folder) / "changed.json"
            changed.write_bytes(raw + b"\n")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                _read_spec(changed)

    def test_validate_spec_rejects_period_component_and_cost_drift(self):
        spec = json.loads((ROOT / SPEC_REL).read_text(encoding="utf-8"))
        variants = []
        changed = deepcopy(spec)
        changed["evaluation_period"]["end_exclusive"] = "2026-10-15T00:00:00Z"
        variants.append(changed)
        changed = deepcopy(spec)
        changed["components"][0]["strategy_id"] = "OTHER"
        variants.append(changed)
        changed = deepcopy(spec)
        changed["execution"]["baseline_slippage_points_per_side"] = 0.2
        variants.append(changed)
        changed = deepcopy(spec)
        changed["tiered_safeguard"]["tiers"][0]["condition"] = (
            "floor locked at $25,100 and cushion at least $1,999"
        )
        variants.append(changed)
        for changed in variants:
            with self.subTest(change=changed):
                with self.assertRaises(ValueError):
                    _validate_spec(changed)

    def test_registration_requires_one_matching_nonterminal_record(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "events.jsonl"
            registered = append_event(log, {
                "experiment_id": EXPERIMENT_ID,
                "event_type": "REGISTERED",
                "spec_path": SPEC_REL.as_posix(),
                "spec_sha256": EXPECTED_SPEC_SHA256,
            })
            self.assertEqual(_registration(log, EXPECTED_SPEC_SHA256)["record_hash"],
                             registered["record_hash"])
            append_event(log, {
                "experiment_id": EXPERIMENT_ID,
                "event_type": "COMPLETED",
            })
            with self.assertRaisesRegex(ValueError, "terminal"):
                _registration(log, EXPECTED_SPEC_SHA256)

    def test_slice_portfolio_uses_half_open_period_and_recomputes_diagnostics(self):
        before = pd.Timestamp("2025-12-31T23:59:00Z")
        inside = pd.Timestamp("2026-01-02T14:00:00Z")
        at_end = pd.Timestamp("2026-10-14T00:00:00Z")
        composite = pd.DataFrame(
            {"strategy_id": ["S01", "S01", "S01"]},
            index=pd.DatetimeIndex([before, inside, at_end],
                                   name="prospective_fill_time"),
        )
        components = {
            sid: {"signals": (composite.copy() if sid == "S01" else
                              empty_signals([inside], sid) if sid == "S04" else
                              empty_signals(strategy_id=sid)),
                  "config": {}, "diagnostics": {"all_history": True}}
            for sid in COMPONENTS
        }
        audit = pd.DataFrame({
            "side": [1, 1, 1],
            "disposition": ["selected", "selected", "suppressed"],
            "planning_status": ["planned", "planned", "planned"],
        }, index=pd.DatetimeIndex([before, inside, inside],
                                  name="prospective_fill_time"))
        portfolio = {
            "signals": composite,
            "config": {},
            "diagnostics": {"selected_intents": 999},
            "suppression_audit": audit,
            "components": components,
            "component_diagnostics": {},
        }
        period = {
            "start_inclusive": "2026-01-01T00:00:00+00:00",
            "end_exclusive": "2026-10-14T00:00:00+00:00",
        }
        scoped = _slice_portfolio(portfolio, period)
        self.assertEqual(scoped["signals"].index.tolist(), [inside])
        self.assertEqual(scoped["components"]["S01"]["signals"].index.tolist(), [inside])
        self.assertEqual(len(scoped["suppression_audit"]), 2)
        self.assertEqual(scoped["diagnostics"]["selected_intents"], 1)
        self.assertEqual(scoped["diagnostics"]["suppressed_intents"], 1)
        self.assertEqual(scoped["diagnostics"]["same_direction_conflict_timestamps"], 1)
        self.assertEqual(scoped["diagnostics"]["full_history_router_diagnostics"],
                         {"selected_intents": 999})

    def test_metric_row_enforces_cash_and_trade_reconciliation(self):
        result = {
            "trades": [], "status": "completed", "error": None,
            "open_position": None, "final_equity": 25_000.0,
            "max_marked_drawdown": 0.0,
            "last_processed": "2026-01-02T21:00:00+00:00",
            "breach": None, "permanently_disabled": False,
            "diagnostics": {}, "protection_events": [],
            "loss_threshold": None, "stop_time": None,
        }
        row = _metric_row(
            "synthetic", result, scope="portfolio", strategy="PORTFOLIO",
            mode="research", risk_profile="fixed_one_contract", slippage=0.1,
            eligible_dates={"2026-01-02"},
        )
        self.assertTrue(row["accounting_reconciled"])
        self.assertEqual(row["eligible_days_processed"], 1)
        broken = dict(result, final_equity=25_001.0)
        with self.assertRaisesRegex(ValueError, "did not reconcile"):
            _metric_row(
                "broken", broken, scope="portfolio", strategy="PORTFOLIO",
                mode="research", risk_profile="fixed_one_contract", slippage=0.1,
                eligible_dates={"2026-01-02"},
            )

    def test_contribution_always_contains_all_five_components(self):
        selected = pd.DataFrame(
            {"strategy_id": pd.Series(dtype="object")},
            index=pd.DatetimeIndex([], tz="UTC", name="prospective_fill_time"),
        )
        table = _strategy_contribution([], {"2026-01-02"}, selected)
        self.assertEqual(table.strategy.tolist(), list(COMPONENTS))
        self.assertEqual(table.filled_trades.tolist(), [0] * 5)
        self.assertEqual(table.net_pnl.tolist(), [0.0] * 5)

    def test_tier_summary_attributes_and_reconciles_zero_size_intents(self):
        result = {
            "trades": [],
            "risk_suppression_audit": [
                {"risk_tier": "red", "reason": "zero_budget",
                 "strategy_id": "S08", "risk_budget": 0.,
                 "planned_one_contract_loss": 20.},
                {"risk_tier": "orange", "reason": "one_contract_exceeds_budget",
                 "strategy_id": "R17", "risk_budget": 20.,
                 "planned_one_contract_loss": 23.},
            ],
            "diagnostics": {"skipped_risk": 2},
            "protection_events": [], "final_equity": 25_000.,
            "loss_threshold": 24_000., "breach": None,
            "permanently_disabled": False, "target_reached": False,
        }
        table = _tier_summary(result, TieredPortfolioRiskPolicy())
        skips = table.loc[table.kind == "risk_suppression"].set_index("risk_tier")
        self.assertEqual(int(skips["count"].sum()), 2)
        self.assertEqual(skips.loc["red", "reason_counts"], {"zero_budget": 1})
        self.assertEqual(skips.loc["orange", "strategy_counts"], {"R17": 1})

        broken = deepcopy(result)
        broken["diagnostics"] = {"skipped_risk": 1}
        with self.assertRaisesRegex(ValueError, "do not reconcile"):
            _tier_summary(broken, TieredPortfolioRiskPolicy())

    def test_source_snapshot_is_unique_and_covers_critical_inputs(self):
        self.assertEqual(len(SOURCE_FILES), len(set(SOURCE_FILES)))
        snapshot = _source_snapshot(ROOT)
        for required in (SPEC_REL.as_posix(), "run_portfolio_2026.py",
                         "portfolio_strategy.py", "portfolio_risk.py",
                         "suite_engine.py", "research_log.py"):
            self.assertIn(required, snapshot)
            self.assertEqual(len(snapshot[required]["sha256"]), 64)
            self.assertGreater(snapshot[required]["bytes"], 0)


if __name__ == "__main__":
    unittest.main()
