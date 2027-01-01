"""Select and route causal MNQ trend/sweep enhancements from cached outcomes."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil

import pandas as pd

from experiments.mnq_strategy_router import (
    FAMILY_PRIORITY,
    FAMILY_RULES,
    FamilyRule,
    route,
)
from experiments.mnq_two_strategy_enhancement import (
    FAMILIES,
    add_causal_features,
    evaluate_rules,
    filtered_opportunities,
    select_rules,
)
from experiments.run_mnq_strategy_router import (
    PERIODS,
    _available_days,
    _clean,
    _period_mask,
    _research_gate,
    trade_metrics,
)


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT / "outputs" / "mnq-scalp-walkforward-20261020-02"
DEFAULT_OUTPUT = PROJECT / "outputs" / "mnq-two-strategy-enhancement-20261020-01"


def _digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _load_input(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = (
        "opportunities.csv", "outcomes.csv", "selected_rules.csv",
        "results.json", "audit.json",
    )
    missing = [name for name in required if not (folder / name).is_file()]
    if missing:
        raise FileNotFoundError(f"MNQ event-study input missing: {missing}")
    audit = json.loads((folder / "audit.json").read_text(encoding="utf-8"))
    if audit.get("status") != "PASS" or audit.get("passed") != audit.get("total"):
        raise ValueError("MNQ event-study input audit did not pass")
    frozen = pd.read_csv(folder / "selected_rules.csv")
    for family, rule in FAMILY_RULES.items():
        row = frozen.loc[frozen.family.eq(family)]
        if len(row) != 1:
            raise ValueError(f"Missing frozen baseline rule for {family}")
        record = row.iloc[0]
        if (
            int(record.horizon_minutes) != rule.horizon_minutes
            or not math.isclose(float(record.target_r), rule.target_r)
            or str(record["filter"]) != rule.context_filter
        ):
            raise ValueError(f"Frozen baseline rule drift for {family}")
    opportunities = pd.read_csv(
        folder / "opportunities.csv", low_memory=False,
        parse_dates=["prospective_fill_time", "signal_bar_open", "source_available_at"],
    )
    outcomes = pd.read_csv(folder / "outcomes.csv", low_memory=False)
    return opportunities, outcomes


def _metric_rows(stream: str, trades: pd.DataFrame, opportunities: pd.DataFrame) -> list[dict]:
    rows = []
    for period, years in PERIODS:
        chosen = trades.loc[_period_mask(trades.prospective_fill_time, years)]
        row = {
            "stream": stream, "period": period,
            **trade_metrics(chosen, _available_days(opportunities, years)),
        }
        row["meets_research_gate"] = (
            _research_gate(row) if period == "retrospective_2025" else False
        )
        rows.append(row)
    return rows


def _money(value) -> str:
    return "N/A" if value is None or pd.isna(value) else f"${value:,.2f}"


def _number(value, digits=2) -> str:
    return "N/A" if value is None or pd.isna(value) else f"{value:.{digits}f}"


def _write_report(
    output: Path,
    selected: pd.DataFrame,
    event_evaluation: pd.DataFrame,
    performance: pd.DataFrame,
    diagnostics: dict,
) -> None:
    lines = [
        "# MNQ two-strategy enhancement", "",
        "Compression breakout is removed. The retained router contains only level "
        "sweep and trend pullback, with one MNQ contract and one open position. "
        "Enhancement candidates were declared in code, selected only on 2022-2024, "
        "and then applied unchanged to 2025 and 2026.", "",
        "The component performance for both later years had already been viewed, so "
        "their results are retrospective evidence rather than fresh validation.", "",
        "## Selected enhancements", "",
        "| Family | Hold | Target | Context | Discovery trades | Discovery PF | Discovery net | Positive years | Passed discovery? |",
        "|---|---:|---:|---|---:|---:|---:|---:|---|",
    ]
    for row in selected.to_dict("records"):
        lines.append(
            f"| {row['family']} | {int(row['horizon_minutes'])}m | "
            f"{float(row['target_r']):g}R | {row['filter']} | "
            f"{int(row['opportunities'])} | {_number(row['profit_factor'])} | "
            f"{_money(row['net_pnl'])} | {int(row['positive_discovery_years'])}/3 | "
            f"{'Yes' if row['discovery_selection_pass'] else 'No'} |"
        )
    lines += [
        "", "## Independent opportunity results", "",
        "| Family | Period | Trades | Win rate | PF | Net | Average | Positive months |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in event_evaluation.to_dict("records"):
        lines.append(
            f"| {row['family']} | {row['period']} | {int(row['opportunities'])} | "
            f"{_number(row['win_rate'], 1)}% | {_number(row['profit_factor'])} | "
            f"{_money(row['net_pnl'])} | {_money(row['average_outcome'])} | "
            f"{int(row['positive_months'])}/{int(row['total_months'])} |"
        )
    lines += [
        "", "## One-position router comparison", "",
        "| Stream | Period | Trades | Trades/day | Win rate | PF | Before costs | Costs | Net | Avg/trade | Closed-trade max DD | Gate |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in performance.to_dict("records"):
        gate = "N/A"
        if row["period"] == "retrospective_2025":
            gate = "Yes" if row["meets_research_gate"] else "No"
        lines.append(
            f"| {row['stream']} | {row['period']} | {int(row['trades'])} | "
            f"{_number(row['trades_per_available_day'])} | {_number(row['win_rate'], 1)}% | "
            f"{_number(row['profit_factor'])} | {_money(row['gross_before_modeled_costs'])} | "
            f"{_money(row['modeled_costs'])} | {_money(row['net_pnl'])} | "
            f"{_money(row['average_trade'])} | {_money(row['closed_trade_max_drawdown'])} | {gate} |"
        )
    baseline_2025 = performance.loc[
        performance.stream.eq("BASELINE_TWO_ROUTER")
        & performance.period.eq("retrospective_2025")
    ].iloc[0]
    enhanced_2025 = performance.loc[
        performance.stream.eq("ENHANCED_TWO_ROUTER")
        & performance.period.eq("retrospective_2025")
    ].iloc[0]
    lines += ["", "## Verdict", ""]
    if bool(enhanced_2025.meets_research_gate):
        lines.append(
            "The enhanced router meets the numerical research gate on the retrospective "
            "2025 check, but it still requires new forward data before validation."
        )
    else:
        lines.append(
            "The enhanced router still fails the 2025 research gate. The changes may "
            "reduce the loss relative to the baseline, but they do not establish a "
            "stable edge."
        )
    lines += [
        "",
        f"Baseline 2025 net: {_money(baseline_2025.net_pnl)}. Enhanced 2025 net: "
        f"{_money(enhanced_2025.net_pnl)}. The enhanced router evaluated "
        f"{diagnostics['enhanced_candidates']:,} configured candidates and executed "
        f"{diagnostics['enhanced_trades']:,} non-overlapping trades across all periods.",
        "",
        "Drawdown uses cumulative closed-trade net P/L and excludes unrealized "
        "intratrade movement. No safeguards, scaling, trailing, data request or broker "
        "connection is part of this experiment.",
    ]
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(project: Path, input_folder: Path, output: Path) -> Path:
    project, input_folder, output = project.resolve(), input_folder.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    (output / "source").mkdir()
    opportunities, outcomes = _load_input(input_folder)
    selected, search, base = select_rules(opportunities, outcomes)
    event_evaluation = evaluate_rules(base, selected)
    featured = add_causal_features(opportunities)
    enhanced_opportunities = filtered_opportunities(featured, selected)
    enhanced_rules = {
        str(row.family): FamilyRule(
            int(row.horizon_minutes), float(row.target_r), "all"
        )
        for row in selected.itertuples()
    }

    baseline_trades, baseline_audit, baseline_candidates = route(opportunities, outcomes)
    enhanced_trades, enhanced_audit, enhanced_candidates = route(
        enhanced_opportunities, outcomes, rules=enhanced_rules
    )
    streams = {
        "BASELINE_TWO_ROUTER": baseline_trades,
        "ENHANCED_TWO_ROUTER": enhanced_trades,
    }
    for family in FAMILIES:
        trades, _, _ = route(
            enhanced_opportunities, outcomes, families=(family,), rules=enhanced_rules
        )
        streams[f"ENHANCED_{family}_ONLY"] = trades

    trade_frames = []
    metric_rows = []
    for stream, trades in streams.items():
        frame = trades.copy()
        frame.insert(0, "stream", stream)
        trade_frames.append(frame)
        metric_rows.extend(_metric_rows(stream, frame, opportunities))
    all_trades = pd.concat(trade_frames, ignore_index=True)
    performance = pd.DataFrame(metric_rows)
    diagnostics = {
        "compression_removed": True,
        "baseline_candidates": len(baseline_candidates),
        "baseline_trades": len(baseline_trades),
        "enhanced_candidates": len(enhanced_candidates),
        "enhanced_trades": len(enhanced_trades),
        "enhanced_position_busy": int(enhanced_audit.reason.eq("position_busy").sum()),
        "enhanced_simultaneous_suppressed": int(
            enhanced_audit.reason.eq("simultaneous_lower_priority").sum()
        ),
        "enhanced_by_family": enhanced_trades.groupby("family").size().astype(int).to_dict(),
    }

    selected.to_csv(output / "selected_rules.csv", index=False)
    search.to_csv(output / "discovery_search.csv", index=False)
    event_evaluation.to_csv(output / "event_evaluation.csv", index=False)
    all_trades.to_csv(output / "trades.csv", index=False)
    performance.to_csv(output / "performance.csv", index=False)
    baseline_candidates.to_csv(output / "baseline_candidates.csv", index=False)
    baseline_audit.to_csv(output / "baseline_router_audit.csv", index=False)
    enhanced_candidates.to_csv(output / "enhanced_candidates.csv", index=False)
    enhanced_audit.to_csv(output / "enhanced_router_audit.csv", index=False)

    input_names = (
        "opportunities.csv", "outcomes.csv", "selected_rules.csv",
        "results.json", "audit.json",
    )
    input_hashes = {
        name: {"sha256": _digest(input_folder / name), "bytes": (input_folder / name).stat().st_size}
        for name in input_names
    }
    sources = (
        Path(__file__),
        project / "experiments" / "mnq_two_strategy_enhancement.py",
        project / "experiments" / "mnq_strategy_router.py",
        project / "experiments" / "audit_mnq_two_strategy_enhancement.py",
    )
    for source in sources:
        shutil.copy2(source, output / "source" / source.name)
    source_hashes = {path.name: _digest(path) for path in (output / "source").iterdir()}
    (output / "source_hashes.json").write_text(
        json.dumps(source_hashes, indent=2), encoding="utf-8"
    )
    payload = {
        "metadata": {
            "protocol": "mnq-two-strategy-enhancement-v1",
            "input_folder": str(input_folder),
            "selection_period": "2022-2024 only",
            "retrospective_period": "2025",
            "diagnostic_period": "2026 through 2026-10-13",
            "holdout_warning": "2025 and 2026 component results were viewed before this experiment",
            "instrument": "MNQ", "contracts": 1, "position_limit": 1,
            "session": "New York 07:00-13:59 ET entries",
            "round_trip_modeled_cost": 2.0,
            "compression_breakout_included": False,
            "account_safeguards": False, "account_sizing": False,
            "trailing_stop": False,
            "drawdown_definition": "peak-to-trough cumulative closed-trade net P/L",
        },
        "input_hashes": input_hashes,
        "selected_rules": selected.to_dict("records"),
        "event_evaluation": event_evaluation.to_dict("records"),
        "performance": performance.to_dict("records"),
        "diagnostics": diagnostics,
    }
    (output / "results.json").write_text(
        json.dumps(_clean(payload), indent=2, allow_nan=False), encoding="utf-8"
    )
    _write_report(output, selected, event_evaluation, performance, diagnostics)
    print(selected.to_string(index=False), flush=True)
    print(event_evaluation.to_string(index=False), flush=True)
    print(performance.to_string(index=False), flush=True)
    print(json.dumps(_clean(diagnostics), indent=2), flush=True)
    print(f"REPORT {output / 'RESULTS.md'}", flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.project, args.input, args.output)


if __name__ == "__main__":
    main()
