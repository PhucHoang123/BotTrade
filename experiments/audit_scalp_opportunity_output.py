"""Audit an MGC scalp-opportunity study output folder."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import pandas as pd


EXPECTED_FAMILIES = {"TREND_PULLBACK", "LEVEL_SWEEP", "COMPRESSION_BREAKOUT"}


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(output: Path) -> dict:
    output = output.resolve()
    payload = json.loads((output / "results.json").read_text(encoding="utf-8"))
    opportunities = pd.read_csv(output / "opportunities.csv")
    outcomes = pd.read_csv(output / "outcomes.csv")
    paths = pd.read_csv(output / "path_audit.csv")
    selected = pd.read_csv(output / "selected_rules.csv")
    walk = pd.read_csv(output / "walk_forward.csv")
    checks: dict[str, bool] = {}
    checks["three_expected_families"] = set(opportunities.family) == EXPECTED_FAMILIES
    checks["one_selected_rule_per_family"] = (
        len(selected) == 3 and set(selected.family) == EXPECTED_FAMILIES
    )
    checks["causal_unique_family_opportunities"] = (
        not opportunities.duplicated(["family", "prospective_fill_time"]).any()
        and bool((pd.to_datetime(opportunities.source_available_at, utc=True)
                  <= pd.to_datetime(opportunities.prospective_fill_time, utc=True)).all())
    )
    checks["path_audit_reconciles"] = (
        len(paths) == len(opportunities)
        and int(paths.eligible.sum()) * 16 == len(outcomes)
        and set(outcomes.opportunity_id).issubset(set(paths.loc[paths.eligible, "opportunity_id"]))
    )
    checks["all_frozen_exit_combinations_present"] = (
        outcomes.groupby("opportunity_id").size().eq(16).all()
        and set(outcomes.horizon_minutes) == {5, 10, 15, 30}
        and set(outcomes.target_r.round(2)) == {1.0, 1.25, 1.5, 2.0}
    )
    checks["one_contract_costs_reconcile"] = bool(
        outcomes.commission_dollars.eq(2.0).all()
        and outcomes.slippage_dollars.eq(2.0).all()
        and (outcomes.gross_dollars - outcomes.commission_dollars - outcomes.net_dollars).abs().le(1e-6).all()
    )
    checks["walk_forward_periods_complete"] = (
        len(walk) == 9
        and set(walk.period) == {"discovery_2022_2024", "validation_2025", "diagnostic_2026"}
        and walk.groupby("family").size().eq(3).all()
    )
    recorded_passes = set(payload["validation_passes"])
    actual_passes = set(walk.loc[
        walk.period.eq("validation_2025") & walk.passes_validation_gate,
        "family",
    ])
    checks["validation_verdict_reconciles"] = recorded_passes == actual_passes
    hashes = json.loads((output / "source_hashes.json").read_text(encoding="utf-8"))
    checks["source_snapshot_hashes_match"] = all(
        (output / "source" / name).is_file()
        and _digest(output / "source" / name) == digest
        for name, digest in hashes.items()
    )
    checks = {key: bool(value) for key, value in checks.items()}
    result = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "passed": sum(checks.values()), "total": len(checks), "checks": checks,
    }
    (output / "audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = audit(args.output)
    print(json.dumps(result, indent=2))
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
