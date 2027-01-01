"""Audit a causal trailing-stop study output."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


EXPECTED_POLICIES = {
    "FIXED", "BE_AT_0_50R", "BE_AT_0_75R", "BE_AT_1_00R",
    "LOCK_0_25R_AT_0_75R", "LOCK_0_50R_AT_1_00R",
}


def _digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def audit(output: Path) -> dict:
    output = output.resolve()
    payload = json.loads((output / "results.json").read_text(encoding="utf-8"))
    candidates = pd.read_csv(output / "candidates.csv")
    outcomes = pd.read_csv(output / "outcomes.csv")
    paths = pd.read_csv(output / "path_audit.csv")
    selected = pd.read_csv(output / "selected_policies.csv")
    walk = pd.read_csv(output / "walk_forward.csv")
    comparison = pd.read_csv(output / "policy_comparison.csv")
    checks = {}
    checks["six_policy_paths_per_candidate"] = (
        len(paths) == len(candidates) * 6
        and paths.groupby("opportunity_id").size().eq(6).all()
        and set(paths.policy) == EXPECTED_POLICIES
    )
    resolved_keys = set(map(tuple, paths.loc[paths.resolved, ["opportunity_id", "policy"]].to_numpy()))
    outcome_keys = set(map(tuple, outcomes[["opportunity_id", "policy"]].to_numpy()))
    checks["resolved_paths_reconcile"] = resolved_keys == outcome_keys
    checks["valid_exit_reasons"] = set(outcomes.exit_reason).issubset({"stop", "target", "trailing_stop"})
    checks["fixed_control_never_trails"] = bool(
        (~outcomes.loc[outcomes.policy.eq("FIXED"), "trail_activated"]).all()
        and ~outcomes.loc[outcomes.policy.eq("FIXED"), "exit_reason"].eq("trailing_stop").any()
    )
    checks["costs_reconcile"] = bool(
        outcomes.commission_dollars.eq(2.0).all()
        and outcomes.slippage_dollars.eq(2.0).all()
        and (outcomes.gross_dollars - outcomes.commission_dollars - outcomes.net_dollars).abs().le(1e-6).all()
    )
    checks["one_selected_policy_per_family"] = len(selected) == 3 and selected.family.nunique() == 3
    checks["walk_forward_complete"] = len(walk) == 9 and walk.groupby("family").size().eq(3).all()
    checks["comparison_complete"] = (
        len(comparison) == 3 * 6 * 3
        and set(comparison.policy) == EXPECTED_POLICIES
    )
    passes = set(walk.loc[
        walk.period.eq("validation_2025") & walk.passes_validation_gate, "family"
    ])
    checks["verdict_reconciles"] = passes == set(payload["validation_passes"])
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
