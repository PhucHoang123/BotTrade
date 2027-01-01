"""Run three frozen causal scalp families on audited MNQ history."""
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
DEFAULT_OUTPUT = PROJECT / "outputs" / "mnq-scalp-walkforward-20261020-01"
START = "2022-01-01"
END = "2026-10-14"
COMMISSION = 0.50
SLIPPAGE = 0.25
POINT_VALUE = 2.0
TICK = 0.25


def _digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _clean(value):
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if hasattr(value, "item"):
        return _clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _latest_prepared(project: Path) -> Path:
    folders = sorted(
        (project / "data" / "databento" / "MNQ_mtf_20211014_20261014").glob(
            "prepared-*"
        )
    )
    if not folders:
        raise ValueError("No prepared MNQ cache found")
    return folders[-1]


def load_mnq_market(project: Path, prepared: Path) -> dict:
    """Load MNQ through the same causal eligibility path used by MGC research."""
    from suite_data import (
        _read_minute,
        _read_prepared,
        add_session_vwap,
        assign_segments,
        daily_eligibility,
        digest,
        indicators,
    )

    minute_path = (
        project
        / "data"
        / "databento"
        / "MNQ_mtf_20211014_20261014"
        / "ohlcv-1m"
        / "candles.csv"
    )
    quality_path = (
        project
        / "data"
        / "databento"
        / "MGC_v_0_20211014_20261014"
        / "dataset_conditions.json"
    )
    minute_hash = digest(minute_path)
    minute = _read_minute(minute_path)
    conditions = json.loads(quality_path.read_text(encoding="utf-8-sig"))
    flagged_dates = {
        str(item["date"])[:10]
        for item in conditions
        if item.get("condition") != "available"
    }
    minute["provider_quality_flagged"] = minute.index.strftime("%Y-%m-%d").isin(
        flagged_dates
    )
    minute["eligible"] = ~minute.provider_quality_flagged
    market = {"minute": minute}
    audit = {
        "minute": {
            "file": str(minute_path.resolve()),
            "sha256": minute_hash,
            "rows": len(minute),
            "provider_flagged_rows": int(minute.provider_quality_flagged.sum()),
        },
        "timeframes": {},
    }
    for name in ("5m", "15m", "1h", "daily_session"):
        frame, provenance = _read_prepared(prepared / f"{name}.csv", minute_hash)
        if name == "daily_session":
            frame = daily_eligibility(frame, minute)
        frame["segment"] = assign_segments(frame)
        if name != "daily_session":
            frame = indicators(frame)
        if name == "5m":
            frame = add_session_vwap(frame, minute)
        market[name] = frame
        provenance.update(
            eligible_rows=int(frame.eligible.sum()),
            invalid_rows=int((~frame.eligible).sum()),
            segments=int(frame.segment.nunique()),
        )
        audit["timeframes"][name] = provenance
    audit["quality_source"] = str(quality_path.resolve())
    audit["prepared_folder"] = str(prepared.resolve())
    market["audit"] = audit
    return market


def _format(value, kind):
    if value is None or pd.isna(value):
        return "N/A"
    if kind == "money":
        return f"${value:,.0f}"
    if kind == "small_money":
        return f"${value:,.2f}"
    if kind == "percent":
        return f"{value:.1f}%"
    return f"{value:.2f}"


def _write_report(output, diagnostics, path_audit, selected, evaluation, summary):
    lines = [
        "# MNQ New York scalp walk-forward", "",
        "Three existing causal scalp hypotheses were transferred to MNQ without "
        "changing their entry thresholds. Entries are restricted to 07:00-13:59 "
        "America/New_York. One MNQ contract uses $2 per point, a 0.25-point tick, "
        "$0.50 commission per side and one tick of adverse slippage per side.", "",
        "The search uses 2022-2024 only. It freezes one 5/10/15/30-minute exit, "
        "1R/1.25R/1.5R/2R target and at most one context filter per family. The "
        "frozen rule is validated on 2025 and then viewed once on 2026. Outcomes "
        "are independent and may overlap; this is an event study, not an account "
        "simulation.", "",
        "## Opportunity coverage", "",
        f"- Generated New York opportunities: {diagnostics['opportunities']:,}",
        f"- Complete 30-minute paths: {int(path_audit.eligible.sum()):,}",
        f"- Excluded paths: {int((~path_audit.eligible).sum()):,}",
        f"- Distinct New York entry dates: {summary['entry_dates']:,}",
        f"- Average opportunities per entry date: {summary['opportunities_per_date']:.2f}",
    ]
    for family, count in diagnostics["by_family"].items():
        lines.append(f"- {family}: {count:,}")
    lines += [
        "", "## Discovery selections", "",
        "| Family | Hold | Target | Filter | Discovery PF | Discovery net | Discovery passed? |",
        "|---|---:|---:|---|---:|---:|---|",
    ]
    for row in selected.to_dict("records"):
        lines.append(
            f"| {row['family']} | {int(row['horizon_minutes'])}m | {row['target_r']:.2f}R | "
            f"{row['filter']} | {_format(row['profit_factor'], 'decimal')} | "
            f"{_format(row['net_pnl'], 'money')} | "
            f"{'Yes' if row['discovery_selection_pass'] else 'No'} |"
        )
    lines += [
        "", "## Frozen walk-forward", "",
        "| Family | Period | Trades | Win rate | PF | Gross before modeled costs | Net | Avg/trade | Positive quarters | Gate |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in evaluation.to_dict("records"):
        cost = float(row["opportunities"]) * 2 * (
            COMMISSION + SLIPPAGE * POINT_VALUE
        )
        gross_before_costs = float(row["net_pnl"]) + cost
        gate = (
            "Yes" if bool(row["passes_validation_gate"])
            else ("No" if row["period"] == "validation_2025" else "N/A")
        )
        lines.append(
            f"| {row['family']} | {row['period']} | {int(row['opportunities'])} | "
            f"{_format(row['win_rate'], 'percent')} | {_format(row['profit_factor'], 'decimal')} | "
            f"{_format(gross_before_costs, 'money')} | {_format(row['net_pnl'], 'money')} | "
            f"{_format(row['average_outcome'], 'small_money')} | "
            f"{int(row['positive_quarters'])}/{int(row['total_quarters'])} | {gate} |"
        )
    validation = evaluation.loc[evaluation.period.eq("validation_2025")]
    passed = validation.loc[validation.passes_validation_gate]
    lines += ["", "## Verdict", ""]
    if passed.empty:
        lines.append(
            "No family passed the frozen 2025 gate. The transfer test does not yet "
            "support an MNQ account backtest, sizing, trailing stops or safeguards."
        )
    else:
        lines.append(
            f"{len(passed)} family/families passed the frozen 2025 gate. The 2026 "
            "final-test rows show whether that result persisted. A non-overlapping "
            "combined execution backtest is still required before account sizing."
        )
    lines += [
        "",
        "Validation requires at least 150 outcomes, positive net P/L, PF at least "
        "1.15, at least $2 average net outcome, and three positive quarters. Same-bar "
        "stop/target ambiguity is resolved stop-first. The latest possible modeled "
        "exit is 14:29 ET, before Lucid's 16:45 ET cutoff.",
    ]
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(project: Path, output: Path, prepared: Path | None = None) -> Path:
    import experiments.scalp_opportunity_study as study

    project, output = project.resolve(), output.resolve()
    prepared = _latest_prepared(project) if prepared is None else prepared.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    (output / "source").mkdir()
    started = time.perf_counter()
    print("Loading audited MNQ cache; no data request or broker connection", flush=True)
    market = load_mnq_market(project, prepared)

    # Configure the reusable causal signal engine for MNQ economics.
    study.TICK = TICK
    study.POINT_VALUE = POINT_VALUE
    opportunities, _ = study.build_opportunities(market, START, END)
    opportunities = opportunities.loc[opportunities.session.eq("NY")].copy()
    opportunities = opportunities.sort_values(
        ["prospective_fill_time", "family"], kind="mergesort"
    ).reset_index(drop=True)
    opportunities["opportunity_id"] = range(len(opportunities))
    stamps = pd.to_datetime(opportunities.prospective_fill_time, utc=True)
    diagnostics = {
        "opportunities": len(opportunities),
        "by_family": opportunities.groupby("family").size().astype(int).to_dict(),
        "by_year": opportunities.groupby(stamps.dt.year).size().astype(int).to_dict(),
    }
    opportunities.to_csv(output / "opportunities.csv", index=False)
    print(json.dumps(_clean(diagnostics), indent=2), flush=True)

    outcomes, path_audit = study.label_opportunities(
        market["minute"], opportunities, commission=COMMISSION, slippage=SLIPPAGE
    )
    outcomes.to_csv(output / "outcomes.csv", index=False)
    path_audit.to_csv(output / "path_audit.csv", index=False)
    selected, search = study.select_discovery_rules(opportunities, outcomes)
    evaluation = study.evaluate_selected(opportunities, outcomes, selected)
    evaluation["period"] = evaluation.period.replace(
        {"diagnostic_2026": "final_test_2026"}
    )
    selected.to_csv(output / "selected_rules.csv", index=False)
    search.to_csv(output / "discovery_search.csv", index=False)
    evaluation.to_csv(output / "walk_forward.csv", index=False)

    entry_dates = stamps.dt.tz_convert("America/New_York").dt.date.nunique()
    summary = {
        "entry_dates": int(entry_dates),
        "opportunities_per_date": len(opportunities) / entry_dates,
        "eligible_paths": int(path_audit.eligible.sum()),
        "excluded_paths": int((~path_audit.eligible).sum()),
    }
    payload = {
        "metadata": {
            "protocol": "mnq-ny-scalp-walkforward-v1",
            "start_inclusive": START,
            "end_exclusive": END,
            "discovery": "2022-2024",
            "validation": "2025 frozen",
            "final_test": "2026 viewed once after rule freeze",
            "session": "New York 07:00-13:59 entries",
            "contracts": 1,
            "point_value": POINT_VALUE,
            "tick_size": TICK,
            "costs": {
                "commission_per_side": COMMISSION,
                "slippage_points_per_side": SLIPPAGE,
                "modeled_round_trip_per_trade": 2 * (
                    COMMISSION + SLIPPAGE * POINT_VALUE
                ),
            },
            "latest_possible_exit_et": "14:29",
            "lucid_cutoff_et": "16:45",
            "overlapping_event_study": True,
            "prepared_data": str(prepared),
            "runtime_seconds": time.perf_counter() - started,
        },
        "market_audit": market["audit"],
        "opportunity_diagnostics": diagnostics,
        "summary": summary,
        "selected_rules": selected.to_dict("records"),
        "walk_forward": evaluation.to_dict("records"),
        "validation_passes": evaluation.loc[
            evaluation.period.eq("validation_2025")
            & evaluation.passes_validation_gate,
            "family",
        ].tolist(),
    }
    (output / "results.json").write_text(
        json.dumps(_clean(payload), indent=2, allow_nan=False), encoding="utf-8"
    )
    _write_report(output, diagnostics, path_audit, selected, evaluation, summary)
    sources = [
        Path(__file__),
        project / "experiments" / "scalp_opportunity_study.py",
        project / "experiments" / "audit_mnq_scalp_output.py",
        project / "experiments" / "key_level_strategies_2026.py",
        project / "suite_data.py",
        project / "audit_mnq_timeframes.py",
    ]
    for source in sources:
        shutil.copy2(source, output / "source" / source.name)
    hashes = {
        path.name: _digest(path)
        for path in (output / "source").iterdir()
        if path.is_file()
    }
    (output / "source_hashes.json").write_text(
        json.dumps(hashes, indent=2), encoding="utf-8"
    )
    print(evaluation.to_string(index=False), flush=True)
    print(f"REPORT {output / 'RESULTS.md'}", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.project, args.output, args.prepared)


if __name__ == "__main__":
    main()
