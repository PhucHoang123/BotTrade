"""Audit a completed MNQ regime-router research cycle."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


FAMILIES = {
    "OPENING_RANGE_RETEST", "RANGE_REJECTION", "KEY_LEVEL_SWEEP",
}
PERIODS = {"discovery_2022_2024", "retrospective_2025", "diagnostic_2026"}


def _digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _nonoverlapping(trades: pd.DataFrame) -> bool:
    for _, group in trades.groupby("stream", sort=False):
        group = group.sort_values("prospective_fill_time", kind="mergesort")
        entries = pd.to_datetime(group.prospective_fill_time, utc=True)
        releases = pd.to_datetime(group.position_free_at, utc=True)
        if len(group) > 1 and not (
            entries.iloc[1:].to_numpy() >= releases.iloc[:-1].to_numpy()
        ).all():
            return False
    return True


def _performance_reconciles(performance: pd.DataFrame, trades: pd.DataFrame) -> bool:
    years = {
        "discovery_2022_2024": (2022, 2023, 2024),
        "retrospective_2025": (2025,), "diagnostic_2026": (2026,),
    }
    trade_year = pd.to_datetime(trades.prospective_fill_time, utc=True).dt.year
    for row in performance.itertuples():
        selected = trades.loc[
            trades.stream.eq(row.stream) & trade_year.isin(years[row.period])
        ]
        if int(row.trades) != len(selected):
            return False
        if abs(float(row.net_pnl) - float(selected.net_dollars.sum())) > 1e-6:
            return False
        if abs(float(row.modeled_costs) - 2.0 * len(selected)) > 1e-6:
            return False
    return True


def audit(output: Path) -> dict:
    output = output.resolve()
    payload = json.loads((output / "results.json").read_text(encoding="utf-8"))
    metadata = payload["metadata"]
    opportunities = pd.read_csv(output / "opportunities.csv", low_memory=False)
    outcomes = pd.read_csv(output / "outcomes.csv", low_memory=False)
    paths = pd.read_csv(output / "path_audit.csv")
    selected = pd.read_csv(output / "selected_rules.csv")
    search = pd.read_csv(output / "discovery_search.csv")
    candidates = pd.read_csv(output / "all_selected_candidates.csv", low_memory=False)
    routing = pd.read_csv(output / "all_selected_router_audit.csv")
    trades = pd.read_csv(output / "trades.csv", low_memory=False)
    performance = pd.read_csv(output / "performance.csv")
    entry = pd.to_datetime(opportunities.prospective_fill_time, utc=True).dt.tz_convert(
        "America/New_York"
    )
    outcome_counts = outcomes.groupby("opportunity_id").size()
    eligible = paths.loc[paths.eligible.astype(bool), "opportunity_id"]
    range_ids = set(opportunities.loc[
        opportunities.family.eq("RANGE_REJECTION"), "opportunity_id"
    ]) & set(eligible)
    r_ids = set(eligible) - range_ids
    all_stream = trades.loc[trades.stream.eq("ALL_SELECTED_ROUTER")]
    source_hashes = json.loads(
        (output / "source_hashes.json").read_text(encoding="utf-8")
    )
    checks = {
        "protocol": metadata["protocol"] == "mnq-regime-cycle-v1",
        "families": set(opportunities.family) == FAMILIES and set(selected.family) == FAMILIES,
        "no_removed_families": not set(opportunities.family) & {
            "TREND_PULLBACK", "COMPRESSION_BREAKOUT"
        },
        "new_york_entry_window": bool(
            ((entry.dt.hour >= 7) & (entry.dt.hour < 14)).all()
        ),
        "cash_strategies_after_open": bool(
            ((entry.loc[opportunities.family.ne("KEY_LEVEL_SWEEP")].dt.hour > 9)
             | ((entry.loc[opportunities.family.ne("KEY_LEVEL_SWEEP")].dt.hour == 9)
                & (entry.loc[opportunities.family.ne("KEY_LEVEL_SWEEP")].dt.minute >= 30))).all()
        ),
        "causal_opportunities": bool(
            (pd.to_datetime(opportunities.source_available_at, utc=True)
             <= pd.to_datetime(opportunities.prospective_fill_time, utc=True)).all()
        ),
        "one_path_row_each": (
            len(paths) == len(opportunities)
            and not paths.opportunity_id.duplicated().any()
        ),
        "outcome_grid": (
            all(int(outcome_counts.get(identifier, 0)) == 3 for identifier in range_ids)
            and all(int(outcome_counts.get(identifier, 0)) == 9 for identifier in r_ids)
        ),
        "stop_first_and_cost_columns": bool(
            outcomes.commission_dollars.eq(1.0).all()
            and outcomes.slippage_dollars.eq(1.0).all()
            and outcomes.exit_reason.isin(("stop", "target", "time")).all()
        ),
        "selection_complete": len(selected) == 3 and set(search.family) == FAMILIES,
        "periods_complete": (
            set(performance.period) == PERIODS
            and performance.groupby("stream").size().eq(3).all()
        ),
        "router_reconciles": (
            len(candidates) == len(routing)
            and len(all_stream) == int(routing.disposition.eq("selected").sum())
            and set(all_stream.opportunity_id)
            == set(routing.loc[routing.disposition.eq("selected"), "opportunity_id"])
        ),
        "one_position": _nonoverlapping(trades),
        "one_contract_no_overlay": (
            metadata["contracts"] == 1 and metadata["position_limit"] == 1
            and not metadata["account_safeguards"]
            and not metadata["account_sizing"] and not metadata["trailing_stop"]
        ),
        "performance_reconciles": _performance_reconciles(performance, trades),
        "source_hashes": all(
            (output / "source" / name).is_file()
            and _digest(output / "source" / name) == expected
            for name, expected in source_hashes.items()
        ),
    }
    checks = {key: bool(value) for key, value in checks.items()}
    result = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "passed": sum(checks.values()), "total": len(checks), "checks": checks,
    }
    (output / "independent_audit.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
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
