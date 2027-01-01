"""Audit a generated MNQ range-rejection refinement output."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.mnq_range_rejection_refinement import HOLDS, VARIANTS, VOLUME_RULES


def _digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def audit(output: Path) -> dict:
    output = output.resolve()
    results = json.loads((output / "results.json").read_text(encoding="utf-8"))
    source = Path(results["source_output"])
    source_audit = json.loads(
        (source / "independent_audit.json").read_text(encoding="utf-8")
    )
    hashes = json.loads((output / "input_hashes.json").read_text(encoding="utf-8"))
    search = pd.read_csv(output / "variant_search.csv")
    selected = pd.read_csv(output / "selected_candidate.csv").iloc[0]
    trades = pd.read_csv(
        output / "trades.csv",
        parse_dates=["prospective_fill_time", "position_free_at"],
    )
    performance = pd.read_csv(output / "performance.csv")
    direction = pd.read_csv(output / "direction_breakdown.csv")

    qualified = search.loc[search.qualified_count.astype(bool)].copy()
    qualified["selection_score"] = qualified.lcb_average.fillna(-np.inf)
    expected = qualified.sort_values(
        ["positive_discovery_years", "selection_score", "trades"],
        ascending=[False, False, False],
        kind="mergesort",
    ).iloc[0]
    same_selection = all(
        selected[column] == expected[column]
        for column in ("variant", "volume_rule", "hold_minutes")
    )

    ordered = trades.sort_values("prospective_fill_time", kind="mergesort")
    non_overlap = bool(
        ordered.empty
        or (
            ordered.prospective_fill_time.iloc[1:].reset_index(drop=True)
            >= ordered.position_free_at.iloc[:-1].reset_index(drop=True)
        ).all()
    )
    years = trades.prospective_fill_time.dt.year
    reconciled = True
    period_years = {
        "discovery_2022_2024": (2022, 2023, 2024),
        "retrospective_2025": (2025,),
        "diagnostic_2026": (2026,),
    }
    for row in performance.to_dict("records"):
        chosen = trades.loc[years.isin(period_years[row["period"]])]
        reconciled &= (
            int(row["trades"]) == len(chosen)
            and abs(float(row["net_pnl"]) - float(chosen.net_dollars.sum())) < 1e-9
            and abs(
                float(row["modeled_costs"])
                - float((chosen.commission_dollars + chosen.slippage_dollars).sum())
            ) < 1e-9
        )

    direction_expected = trades.assign(year=years).groupby(
        ["year", "direction"]
    ).net_dollars.sum().sort_index()
    direction_actual = direction.set_index(["year", "direction"]).net_pnl.sort_index()
    checks = {
        "protocol": results["protocol"] == "mnq-range-rejection-refinement-v1",
        "source_audit_passed": source_audit.get("status") == "PASS",
        "source_hashes": all(
            _digest(source / name) == digest for name, digest in hashes.items()
        ),
        "declared_search_complete": len(search) == len(VARIANTS) * len(VOLUME_RULES) * len(HOLDS),
        "selection_reproducible": same_selection,
        "selection_period_declared": results["selection_period"] == "2022-2024 only",
        "holdout_warning": "already viewed" in results["holdout_status"],
        "overnight_only": trades.setup_type.eq("overnight_sweep").all(),
        "before_noon_only": ~trades.time_bucket.eq("NY late").any(),
        "volume_filter": trades.volume_ratio.ge(1.0).all(),
        "frozen_exit": (
            trades.horizon_minutes.eq(30).all()
            and trades.target_mode.eq("VWAP").all()
        ),
        "one_position": non_overlap,
        "one_contract_no_overlay": (
            results["contracts"] == 1 and results["account_overlay"] is False
        ),
        "cost_columns": (
            np.allclose(trades.commission_dollars, 1.0)
            and np.allclose(trades.slippage_dollars, 1.0)
            and np.allclose(
                trades.net_dollars,
                trades.gross_dollars - trades.commission_dollars,
            )
        ),
        "performance_reconciles": bool(reconciled),
        "direction_reconciles": (
            direction_actual.index.equals(direction_expected.index)
            and np.allclose(direction_actual, direction_expected)
        ),
    }
    checks = {name: bool(value) for name, value in checks.items()}
    return {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "passed": int(sum(checks.values())),
        "total": len(checks),
        "checks": checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = audit(args.output)
    (args.output / "independent_audit.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
