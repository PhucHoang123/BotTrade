"""Run the retrospective MNQ range-rejection refinement."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from experiments.mnq_range_rejection_refinement import (
    evaluate_winner,
    search_variants,
)


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT / "outputs" / "mnq-regime-cycle-20261020-02"
DEFAULT_OUTPUT = PROJECT / "outputs" / "mnq-range-rejection-refinement-20261020-01"


def _digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _clean(record: dict) -> dict:
    clean = {}
    for key, value in record.items():
        if pd.isna(value):
            clean[key] = None
        elif hasattr(value, "item"):
            clean[key] = value.item()
        else:
            clean[key] = value
    return clean


def _report(winner: pd.Series, performance: pd.DataFrame, direction: pd.DataFrame) -> str:
    lines = [
        "# MNQ range-rejection refinement", "",
        "This is retrospective hypothesis generation from the already-viewed MNQ regime-cycle output. "
        "It is not a new holdout test.", "",
        "The search decomposes range rejection by setup type, direction, pre-noon timing, volume, and "
        "15/30/60-minute maximum hold. Selection uses 2022-2024 only. The frozen candidate then appears "
        "unchanged in 2025 and 2026.", "",
        "One MNQ contract and one open position are retained. The inherited model charges $0.50 commission "
        "and 0.25 point slippage per side. There is no account safeguard, scaling, trailing, or broker call.", "",
        "## Selected retrospective candidate", "",
        f"- Variant: {winner.variant}",
        f"- Volume: {winner.volume_rule}",
        f"- Maximum hold: {int(winner.hold_minutes)} minutes",
        "- Exit: frozen signal-time VWAP, or initial stop/time exit",
        f"- Discovery gate: {'PASS' if winner.discovery_gate_pass else 'FAIL'}", "",
        "| Period | Trades | Win rate | PF | Before costs | Costs | Net | Avg | Max closed DD | Trades/day |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in performance.to_dict("records"):
        lines.append(
            f"| {row['period']} | {int(row['trades'])} | {row['win_rate']:.1f}% | "
            f"{row['profit_factor']:.3f} | ${row['gross_before_modeled_costs']:,.2f} | "
            f"${row['modeled_costs']:,.2f} | ${row['net_pnl']:,.2f} | "
            f"${row['average_trade']:,.2f} | ${row['closed_trade_max_drawdown']:,.2f} | "
            f"{row['trades_per_available_day']:.2f} |"
        )
    lines += ["", "## Direction stability", "",
              "| Year | Direction | Trades | Net | Average |",
              "|---:|---|---:|---:|---:|"]
    for row in direction.to_dict("records"):
        lines.append(
            f"| {int(row['year'])} | {row['direction']} | {int(row['trades'])} | "
            f"${row['net_pnl']:,.2f} | ${row['average_trade']:,.2f} |"
        )
    lines += [
        "", "## Verdict", "",
        "The refinement materially improves the broad range-rejection family, but it does not establish a "
        "validated edge. Its 2025 result is slightly negative, and the profitable direction changes by year. "
        "The 2026 gain is concentrated in long trades. Freeze this candidate for genuinely unseen paper or "
        "forward data; do not add account sizing or safeguards based on this retrospective result.", "",
    ]
    return "\n".join(lines)


def run(input_dir: Path, output: Path) -> Path:
    input_dir, output = input_dir.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(output)
    audit = json.loads((input_dir / "independent_audit.json").read_text(encoding="utf-8"))
    if audit.get("status") != "PASS":
        raise ValueError("The source regime-cycle output did not pass its independent audit")
    opportunities = pd.read_csv(
        input_dir / "opportunities.csv",
        parse_dates=["prospective_fill_time", "signal_bar_open", "source_available_at"],
    )
    outcomes = pd.read_csv(input_dir / "outcomes.csv")
    search, routed, winner = search_variants(opportunities, outcomes)
    years = pd.to_datetime(opportunities.prospective_fill_time, utc=True).dt.year
    available_days = {
        int(year): int(opportunities.loc[years.eq(year), "ny_date"].nunique())
        for year in sorted(years.unique())
    }
    trades, performance, direction, monthly = evaluate_winner(
        winner, routed, available_days
    )
    output.mkdir(parents=True)
    search.to_csv(output / "variant_search.csv", index=False)
    pd.DataFrame([winner]).to_csv(output / "selected_candidate.csv", index=False)
    trades.to_csv(output / "trades.csv", index=False)
    performance.to_csv(output / "performance.csv", index=False)
    direction.to_csv(output / "direction_breakdown.csv", index=False)
    monthly.to_csv(output / "monthly_performance.csv", index=False)
    input_files = (
        input_dir / "opportunities.csv",
        input_dir / "outcomes.csv",
        input_dir / "independent_audit.json",
    )
    hashes = {path.name: _digest(path) for path in input_files}
    (output / "input_hashes.json").write_text(
        json.dumps(hashes, indent=2) + "\n", encoding="utf-8"
    )
    payload = {
        "protocol": "mnq-range-rejection-refinement-v1",
        "source_output": str(input_dir),
        "holdout_status": "retrospective; 2025 and 2026 were already viewed",
        "selection_period": "2022-2024 only",
        "contracts": 1,
        "account_overlay": False,
        "selected_candidate": _clean(winner.to_dict()),
        "performance": [_clean(row) for row in performance.to_dict("records")],
    }
    (output / "results.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (output / "RESULTS.md").write_text(
        _report(winner, performance, direction), encoding="utf-8"
    )
    print(pd.DataFrame([winner]).to_string(index=False))
    print(performance.to_string(index=False))
    print(f"REPORT {output / 'RESULTS.md'}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.input, args.output)


if __name__ == "__main__":
    main()
