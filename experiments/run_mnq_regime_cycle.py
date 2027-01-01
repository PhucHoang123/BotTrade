"""Run the causal MNQ opening-range/range-rejection/key-sweep cycle."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time

import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from experiments.mnq_regime_cycle import (  # noqa: E402
    COMMISSION,
    FAMILIES,
    POINT_VALUE,
    SLIPPAGE,
    build_opportunities,
    configured_candidates,
    evaluate_rules,
    label_opportunities,
    select_rules,
)
from experiments.mnq_strategy_router import route_candidates  # noqa: E402
from experiments.run_mnq_scalp_walkforward import (  # noqa: E402
    _latest_prepared,
    load_mnq_market,
)
from experiments.run_mnq_strategy_router import (  # noqa: E402
    PERIODS,
    _available_days,
    _clean,
    _period_mask,
    _research_gate,
    trade_metrics,
)


DEFAULT_OUTPUT = PROJECT / "outputs" / "mnq-regime-cycle-20261020-01"
START = "2022-01-01"
END = "2026-10-14"


def _digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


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
    diagnostics: dict,
    selected: pd.DataFrame,
    evaluation: pd.DataFrame,
    performance: pd.DataFrame,
) -> None:
    lines = [
        "# MNQ regime-router research cycle", "",
        "This cycle replaces the rejected trend pullback and compression breakout "
        "with a cash-opening-range breakout/retest and a flat-regime VWAP or overnight "
        "range rejection. The daily/weekly key-level sweep remains as an independent "
        "family. Every decision is formed at a completed minute and fills at the next "
        "observed open.", "",
        "One MNQ contract, one open position, $0.50 commission per side and 0.25 point "
        "slippage per side are modeled. There is no account safeguard, scaling, trailing "
        "stop, data request or broker connection.", "",
        "Candidate conditions and sample gates were declared before this run. Rules were "
        "selected on 2022-2024. The already-viewed 2025 and 2026 periods are retrospective "
        "and diagnostic evidence, not fresh holdouts.", "",
        "## Opportunity coverage", "",
        f"- Generated opportunities: {diagnostics['opportunities']:,}",
        f"- Complete 60-minute paths: {diagnostics['eligible_paths']:,}",
        f"- Excluded paths: {diagnostics['excluded_paths']:,}",
    ]
    for family, count in diagnostics["by_family"].items():
        lines.append(f"- {family}: {count:,}")
    lines += [
        "", "## Discovery selections", "",
        "| Family | Hold | Target | Context | Trades | Win rate | PF | Net | Avg | Positive years | Advances? |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in selected.to_dict("records"):
        lines.append(
            f"| {row['family']} | {int(row['horizon_minutes'])}m | {row['target_mode']} | "
            f"{row['filter']} | {int(row['opportunities'])} | {_number(row['win_rate'], 1)}% | "
            f"{_number(row['profit_factor'])} | {_money(row['net_pnl'])} | "
            f"{_money(row['average_outcome'])} | {int(row['positive_discovery_years'])}/3 | "
            f"{'Yes' if row['discovery_selection_pass'] else 'No'} |"
        )
    lines += [
        "", "## Frozen family checks", "",
        "| Family | Period | Trades | Win rate | PF | Net | Avg | Positive months |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in evaluation.to_dict("records"):
        lines.append(
            f"| {row['family']} | {row['period']} | {int(row['opportunities'])} | "
            f"{_number(row['win_rate'], 1)}% | {_number(row['profit_factor'])} | "
            f"{_money(row['net_pnl'])} | {_money(row['average_outcome'])} | "
            f"{int(row['positive_months'])}/{int(row['total_months'])} |"
        )
    lines += [
        "", "## One-position router", "",
        "`ALL_SELECTED_ROUTER` includes every selected family. "
        "`DISCOVERY_GATED_ROUTER` includes only families that passed the declared "
        "discovery gate.", "",
        "| Stream | Period | Trades | Trades/day | Win rate | PF | Before costs | Costs | Net | Avg | Closed-trade max DD | 2025 gate |",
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
    gated_2025 = performance.loc[
        performance.stream.eq("DISCOVERY_GATED_ROUTER")
        & performance.period.eq("retrospective_2025")
    ]
    lines += ["", "## Verdict", ""]
    if gated_2025.empty or int(gated_2025.iloc[0].trades) == 0:
        lines.append(
            "No family passed the discovery gate, so there is no gated router to advance."
        )
    elif bool(gated_2025.iloc[0].meets_research_gate):
        lines.append(
            "The gated router meets the numerical 2025 research gate, but a new forward "
            "period is still required before validation."
        )
    else:
        lines.append(
            "The gated router fails the 2025 research gate. The new hypotheses should not "
            "advance to account safeguards or position sizing."
        )
    lines += [
        "",
        "Closed-trade drawdown excludes intratrade unrealized movement. Same-minute stop "
        "and target ambiguity is resolved stop-first. VWAP targets are frozen at the "
        "signal close; they are not recalculated with future data.",
    ]
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(project: Path, output: Path, prepared: Path | None = None) -> Path:
    project, output = project.resolve(), output.resolve()
    prepared = _latest_prepared(project) if prepared is None else prepared.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    (output / "source").mkdir()
    started = time.perf_counter()
    print("Loading local audited MNQ data; no provider or broker call", flush=True)
    market = load_mnq_market(project, prepared)
    opportunities, generation = build_opportunities(market, START, END)
    outcomes, path_audit = label_opportunities(market["minute"], opportunities)
    selected, search, base = select_rules(opportunities, outcomes)
    evaluation = evaluate_rules(base, selected)

    all_candidates = configured_candidates(
        opportunities, outcomes, selected, passed_only=False
    )
    all_trades, all_audit = route_candidates(all_candidates)
    gated_candidates = configured_candidates(
        opportunities, outcomes, selected, passed_only=True
    )
    if gated_candidates.empty:
        gated_candidates = all_candidates.iloc[:0].copy()
        gated_trades = all_trades.iloc[:0].copy()
        gated_audit = all_audit.iloc[:0].copy()
    else:
        gated_trades, gated_audit = route_candidates(gated_candidates)

    streams = {
        "ALL_SELECTED_ROUTER": all_trades,
        "DISCOVERY_GATED_ROUTER": gated_trades,
    }
    for family in FAMILIES:
        family_candidates = all_candidates.loc[all_candidates.family.eq(family)].copy()
        trades, _ = route_candidates(family_candidates)
        streams[f"{family}_ONLY"] = trades
    trade_frames, metric_rows = [], []
    for stream, trades in streams.items():
        frame = trades.copy()
        frame.insert(0, "stream", stream)
        trade_frames.append(frame)
        metric_rows.extend(_metric_rows(stream, frame, opportunities))
    trades = pd.concat(trade_frames, ignore_index=True)
    performance = pd.DataFrame(metric_rows)
    diagnostics = {
        **generation,
        "eligible_paths": int(path_audit.eligible.sum()),
        "excluded_paths": int((~path_audit.eligible).sum()),
        "outcomes": len(outcomes),
        "all_selected_candidates": len(all_candidates),
        "all_selected_trades": len(all_trades),
        "gated_families": selected.loc[
            selected.discovery_selection_pass, "family"
        ].tolist(),
        "gated_candidates": len(gated_candidates),
        "gated_trades": len(gated_trades),
    }

    opportunities.to_csv(output / "opportunities.csv", index=False)
    outcomes.to_csv(output / "outcomes.csv", index=False)
    path_audit.to_csv(output / "path_audit.csv", index=False)
    selected.to_csv(output / "selected_rules.csv", index=False)
    search.to_csv(output / "discovery_search.csv", index=False)
    evaluation.to_csv(output / "family_evaluation.csv", index=False)
    all_candidates.to_csv(output / "all_selected_candidates.csv", index=False)
    all_audit.to_csv(output / "all_selected_router_audit.csv", index=False)
    gated_candidates.to_csv(output / "gated_candidates.csv", index=False)
    gated_audit.to_csv(output / "gated_router_audit.csv", index=False)
    trades.to_csv(output / "trades.csv", index=False)
    performance.to_csv(output / "performance.csv", index=False)

    sources = (
        Path(__file__), project / "experiments" / "mnq_regime_cycle.py",
        project / "experiments" / "mnq_strategy_router.py",
        project / "experiments" / "audit_mnq_regime_cycle.py",
        project / "experiments" / "scalp_opportunity_study.py",
        project / "experiments" / "run_mnq_scalp_walkforward.py",
        project / "suite_data.py",
    )
    for source in sources:
        shutil.copy2(source, output / "source" / source.name)
    source_hashes = {path.name: _digest(path) for path in (output / "source").iterdir()}
    (output / "source_hashes.json").write_text(
        json.dumps(source_hashes, indent=2), encoding="utf-8"
    )
    payload = {
        "metadata": {
            "protocol": "mnq-regime-cycle-v1",
            "start_inclusive": START, "end_exclusive": END,
            "selection_period": "2022-2024 only",
            "retrospective_period": "2025",
            "diagnostic_period": "2026 through 2026-10-13",
            "holdout_warning": "2025 and 2026 results were viewed in earlier research",
            "instrument": "MNQ", "contracts": 1, "position_limit": 1,
            "point_value": POINT_VALUE,
            "commission_per_side": COMMISSION,
            "slippage_points_per_side": SLIPPAGE,
            "modeled_round_trip_cost": 2 * (COMMISSION + SLIPPAGE * POINT_VALUE),
            "account_safeguards": False, "account_sizing": False,
            "trailing_stop": False,
            "runtime_seconds": time.perf_counter() - started,
            "prepared_data": str(prepared),
            "drawdown_definition": "peak-to-trough cumulative closed-trade net P/L",
        },
        "market_audit": market["audit"],
        "diagnostics": diagnostics,
        "selected_rules": selected.to_dict("records"),
        "family_evaluation": evaluation.to_dict("records"),
        "performance": performance.to_dict("records"),
    }
    (output / "results.json").write_text(
        json.dumps(_clean(payload), indent=2, allow_nan=False), encoding="utf-8"
    )
    _write_report(output, diagnostics, selected, evaluation, performance)
    print(json.dumps(_clean(diagnostics), indent=2), flush=True)
    print(selected.to_string(index=False), flush=True)
    print(evaluation.to_string(index=False), flush=True)
    print(performance.to_string(index=False), flush=True)
    print(f"REPORT {output / 'RESULTS.md'}", flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.project, args.output, args.prepared)


if __name__ == "__main__":
    main()
