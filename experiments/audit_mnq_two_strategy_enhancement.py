"""Audit a completed MNQ two-strategy enhancement output."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


EXPECTED_STREAMS = {
    "BASELINE_TWO_ROUTER", "ENHANCED_TWO_ROUTER",
    "ENHANCED_TREND_PULLBACK_ONLY", "ENHANCED_LEVEL_SWEEP_ONLY",
}
EXPECTED_FAMILIES = {"TREND_PULLBACK", "LEVEL_SWEEP"}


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
        if abs(float(row.modeled_costs) - 2 * len(selected)) > 1e-6:
            return False
    return True


def audit(output: Path) -> dict:
    output = output.resolve()
    payload = json.loads((output / "results.json").read_text(encoding="utf-8"))
    metadata = payload["metadata"]
    selected = pd.read_csv(output / "selected_rules.csv")
    search = pd.read_csv(output / "discovery_search.csv")
    trades = pd.read_csv(output / "trades.csv", low_memory=False)
    performance = pd.read_csv(output / "performance.csv")
    candidates = pd.read_csv(output / "enhanced_candidates.csv", low_memory=False)
    routing = pd.read_csv(output / "enhanced_router_audit.csv")
    enhanced = trades.loc[trades.stream.eq("ENHANCED_TWO_ROUTER")]
    entry = pd.to_datetime(trades.prospective_fill_time, utc=True).dt.tz_convert(
        "America/New_York"
    )
    input_folder = Path(metadata["input_folder"])
    source_hashes = json.loads(
        (output / "source_hashes.json").read_text(encoding="utf-8")
    )
    checks = {
        "protocol": metadata["protocol"] == "mnq-two-strategy-enhancement-v1",
        "compression_removed": (
            not metadata["compression_breakout_included"]
            and set(trades.family) == EXPECTED_FAMILIES
            and set(candidates.family) == EXPECTED_FAMILIES
        ),
        "two_selected_rules": len(selected) == 2 and set(selected.family) == EXPECTED_FAMILIES,
        "search_declared_families": set(search.family) == EXPECTED_FAMILIES,
        "streams_complete": (
            set(trades.stream) == EXPECTED_STREAMS
            and set(performance.stream) == EXPECTED_STREAMS
            and performance.groupby("stream").size().eq(3).all()
        ),
        "new_york_only": bool(((entry.dt.hour >= 7) & (entry.dt.hour < 14)).all()),
        "causal_candidates": bool(
            (pd.to_datetime(candidates.source_available_at, utc=True)
             <= pd.to_datetime(candidates.prospective_fill_time, utc=True)).all()
        ),
        "one_position": _nonoverlapping(trades),
        "router_reconciles": (
            len(candidates) == len(routing)
            and len(enhanced) == int(routing.disposition.eq("selected").sum())
            and set(enhanced.opportunity_id)
            == set(routing.loc[routing.disposition.eq("selected"), "opportunity_id"])
        ),
        "costs": bool(
            trades.commission_dollars.astype(float).eq(1.0).all()
            and trades.slippage_dollars.astype(float).eq(1.0).all()
            and metadata["round_trip_modeled_cost"] == 2.0
        ),
        "performance_reconciles": _performance_reconciles(performance, trades),
        "input_hashes": all(
            (input_folder / name).is_file()
            and _digest(input_folder / name) == values["sha256"]
            and (input_folder / name).stat().st_size == values["bytes"]
            for name, values in payload["input_hashes"].items()
        ),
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
