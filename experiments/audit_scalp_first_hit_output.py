"""Audit an MGC no-time-limit first-hit study output."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


EXPECTED_FAMILIES = {"TREND_PULLBACK", "LEVEL_SWEEP", "COMPRESSION_BREAKOUT"}


def _digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def audit(output: Path) -> dict:
    output = output.resolve()
    payload = json.loads((output / "results.json").read_text(encoding="utf-8"))
    opportunities = pd.read_csv(output / "opportunities.csv")
    outcomes = pd.read_csv(output / "outcomes.csv")
    paths = pd.read_csv(output / "path_audit.csv")
    selected = pd.read_csv(output / "selected_rules.csv")
    walk = pd.read_csv(output / "walk_forward.csv")
    checks = {}
    checks["same_three_frozen_families"] = set(opportunities.family) == EXPECTED_FAMILIES
    checks["one_rule_per_family"] = len(selected) == 3 and set(selected.family) == EXPECTED_FAMILIES
    checks["four_target_paths_per_opportunity"] = (
        len(paths) == len(opportunities) * 4
        and paths.groupby("opportunity_id").size().eq(4).all()
        and set(paths.target_r.round(2)) == {1.0, 1.25, 1.5, 2.0}
    )
    resolved_keys = set(map(tuple, paths.loc[paths.resolved, ["opportunity_id", "target_r"]].to_numpy()))
    outcome_keys = set(map(tuple, outcomes[["opportunity_id", "target_r"]].to_numpy()))
    checks["resolved_paths_reconcile"] = resolved_keys == outcome_keys
    checks["only_stop_or_target_exits"] = set(outcomes.exit_reason).issubset({"stop", "target"})
    checks["no_maximum_hold_field"] = "horizon_minutes" not in outcomes.columns
    checks["costs_reconcile"] = bool(
        outcomes.commission_dollars.eq(2.0).all()
        and outcomes.slippage_dollars.eq(2.0).all()
        and (outcomes.gross_dollars - outcomes.commission_dollars - outcomes.net_dollars).abs().le(1e-6).all()
    )
    checks["walk_forward_periods_complete"] = (
        len(walk) == 9 and walk.groupby("family").size().eq(3).all()
        and set(walk.period) == {"discovery_2022_2024", "validation_2025", "diagnostic_2026"}
    )
    passes = set(walk.loc[
        walk.period.eq("validation_2025") & walk.passes_validation_gate, "family"
    ])
    checks["validation_verdict_reconciles"] = passes == set(payload["validation_passes"])
    hashes = json.loads((output / "source_hashes.json").read_text(encoding="utf-8"))
    checks["source_hashes_match"] = all(
        (output / "source" / name).is_file()
        and _digest(output / "source" / name) == digest
        for name, digest in hashes.items()
    )
    checks = {name: bool(value) for name, value in checks.items()}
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
