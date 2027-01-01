"""Audit the MNQ New York scalp walk-forward output."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


FAMILIES = {"TREND_PULLBACK", "LEVEL_SWEEP", "COMPRESSION_BREAKOUT"}


def _digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def audit(output: Path):
    payload = json.loads((output / "results.json").read_text(encoding="utf-8"))
    opportunities = pd.read_csv(output / "opportunities.csv")
    outcomes = pd.read_csv(output / "outcomes.csv")
    paths = pd.read_csv(output / "path_audit.csv")
    selected = pd.read_csv(output / "selected_rules.csv")
    walk = pd.read_csv(output / "walk_forward.csv")
    entry = pd.to_datetime(opportunities.prospective_fill_time, utc=True).dt.tz_convert(
        "America/New_York"
    )
    checks = {
        "three_families": set(opportunities.family) == FAMILIES,
        "new_york_only": set(opportunities.session) == {"NY"},
        "entry_window": bool(
            ((entry.dt.hour >= 7) & (entry.dt.hour < 14)).all()
        ),
        "one_rule_per_family": len(selected) == 3 and set(selected.family) == FAMILIES,
        "causal_unique_opportunities": bool(
            (pd.to_datetime(opportunities.source_available_at, utc=True)
             <= pd.to_datetime(opportunities.prospective_fill_time, utc=True)).all()
            and not opportunities.duplicated(["family", "prospective_fill_time"]).any()
        ),
        "path_counts": (
            len(paths) == len(opportunities)
            and int(paths.eligible.sum()) * 16 == len(outcomes)
            and outcomes.groupby("opportunity_id").size().eq(16).all()
        ),
        "exit_grid": (
            set(outcomes.horizon_minutes) == {5, 10, 15, 30}
            and set(outcomes.target_r.round(2)) == {1.0, 1.25, 1.5, 2.0}
        ),
        "mnq_costs": bool(
            outcomes.commission_dollars.eq(1.0).all()
            and outcomes.slippage_dollars.eq(1.0).all()
            and (
                outcomes.gross_dollars
                - outcomes.commission_dollars
                - outcomes.net_dollars
            ).abs().le(1e-6).all()
        ),
        "walk_forward_complete": (
            len(walk) == 9
            and set(walk.period)
            == {"discovery_2022_2024", "validation_2025", "final_test_2026"}
            and walk.groupby("family").size().eq(3).all()
        ),
        "validation_reconciles": set(payload["validation_passes"])
        == set(
            walk.loc[
                walk.period.eq("validation_2025") & walk.passes_validation_gate,
                "family",
            ]
        ),
        "cutoff_respected": payload["metadata"]["latest_possible_exit_et"] < "16:45",
    }
    hashes = json.loads((output / "source_hashes.json").read_text(encoding="utf-8"))
    checks["source_hashes"] = all(
        (output / "source" / name).is_file()
        and _digest(output / "source" / name) == expected
        for name, expected in hashes.items()
    )
    checks = {key: bool(value) for key, value in checks.items()}
    result = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "passed": sum(checks.values()),
        "total": len(checks),
        "checks": checks,
    }
    (output / "audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = audit(args.output.resolve())
    print(json.dumps(result, indent=2))
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
