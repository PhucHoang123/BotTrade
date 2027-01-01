"""Audit a completed MNQ causal strategy-router output folder."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


EXPECTED_STREAMS = {
    "CAUSAL_ROUTER",
    "TREND_PULLBACK_ONLY",
    "LEVEL_SWEEP_ONLY",
}


def _digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _nonoverlapping(frame: pd.DataFrame) -> bool:
    for _, group in frame.groupby("stream", sort=False):
        group = group.sort_values("prospective_fill_time", kind="mergesort")
        entries = pd.to_datetime(group.prospective_fill_time, utc=True)
        releases = pd.to_datetime(group.position_free_at, utc=True)
        if len(group) > 1 and not (
            entries.iloc[1:].to_numpy() >= releases.iloc[:-1].to_numpy()
        ).all():
            return False
    return True


def _performance_reconciles(performance: pd.DataFrame, trades: pd.DataFrame) -> bool:
    years_by_period = {
        "discovery_2022_2024": (2022, 2023, 2024),
        "retrospective_2025": (2025,),
        "diagnostic_2026": (2026,),
    }
    trade_year = pd.to_datetime(trades.prospective_fill_time, utc=True).dt.year
    for row in performance.itertuples():
        selected = trades.loc[
            trades.stream.eq(row.stream)
            & trade_year.isin(years_by_period[row.period])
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
    trades = pd.read_csv(output / "trades.csv", low_memory=False)
    candidates = pd.read_csv(output / "router_candidates.csv", low_memory=False)
    router_audit = pd.read_csv(output / "router_audit.csv")
    performance = pd.read_csv(output / "performance.csv")
    metadata = payload["metadata"]
    entry = pd.to_datetime(trades.prospective_fill_time, utc=True).dt.tz_convert(
        "America/New_York"
    )
    router_trades = trades.loc[trades.stream.eq("CAUSAL_ROUTER")]

    input_folder = Path(metadata["input_folder"])
    input_hashes = payload["input_hashes"]
    source_hashes = json.loads(
        (output / "source_hashes.json").read_text(encoding="utf-8")
    )
    checks = {
        "protocol": metadata["protocol"] == "mnq-causal-strategy-router-v2-two-family",
        "one_contract_one_position": (
            metadata["contracts"] == 1 and metadata["position_limit"] == 1
        ),
        "no_account_overlay": not any((
            metadata["account_safeguards"], metadata["account_sizing"],
            metadata["trailing_stop"],
        )),
        "streams_complete": (
            set(trades.stream) == EXPECTED_STREAMS
            and set(performance.stream) == EXPECTED_STREAMS
            and performance.groupby("stream").size().eq(3).all()
        ),
        "periods_complete": set(performance.period) == {
            "discovery_2022_2024", "retrospective_2025", "diagnostic_2026"
        },
        "new_york_entry_window": bool(
            ((entry.dt.hour >= 7) & (entry.dt.hour < 14)).all()
        ),
        "causal_candidates": bool(
            (pd.to_datetime(candidates.source_available_at, utc=True)
             <= pd.to_datetime(candidates.prospective_fill_time, utc=True)).all()
        ),
        "one_candidate_audit_row": (
            len(candidates) == len(router_audit)
            and not router_audit.opportunity_id.duplicated().any()
            and set(candidates.opportunity_id) == set(router_audit.opportunity_id)
        ),
        "router_selection_reconciles": (
            len(router_trades) == int(router_audit.disposition.eq("selected").sum())
            and set(router_trades.opportunity_id)
            == set(router_audit.loc[
                router_audit.disposition.eq("selected"), "opportunity_id"
            ])
        ),
        "nonoverlapping_streams": _nonoverlapping(trades),
        "unique_trade_per_stream": not trades.duplicated(
            ["stream", "opportunity_id"]
        ).any(),
        "standalone_family_attribution": bool(
            trades.loc[trades.stream.eq("TREND_PULLBACK_ONLY"), "family"]
            .eq("TREND_PULLBACK").all()
            and trades.loc[trades.stream.eq("LEVEL_SWEEP_ONLY"), "family"]
            .eq("LEVEL_SWEEP").all()
        ),
        "mnq_costs": bool(
            trades.commission_dollars.astype(float).eq(1.0).all()
            and trades.slippage_dollars.astype(float).eq(1.0).all()
            and metadata["round_trip_modeled_cost"] == 2.0
        ),
        "performance_reconciles": _performance_reconciles(performance, trades),
        "input_hashes": all(
            (input_folder / name).is_file()
            and _digest(input_folder / name) == values["sha256"]
            and (input_folder / name).stat().st_size == values["bytes"]
            for name, values in input_hashes.items()
        ),
        "source_hashes": all(
            (output / "source" / name).is_file()
            and _digest(output / "source" / name) == expected
            for name, expected in source_hashes.items()
        ),
    }
    checks = {name: bool(value) for name, value in checks.items()}
    result = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "passed": sum(checks.values()),
        "total": len(checks),
        "checks": checks,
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
