"""Run the frozen MGC trend-day pullback experiment on verified local data."""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
from pathlib import Path
import shutil
import sys
import time


WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_PROJECT = Path(r"C:\Users\phucm\OneDrive\Documents\SideProjects\BotTrade")
DEFAULT_SITE = DEFAULT_PROJECT / ".venv" / "Lib" / "site-packages"
START = "2022-01-01"
END = "2026-10-14"
COMMISSION = 1.0
SLIPPAGE = .1
FOLDS = (
    {"test_year": 2024, "train_start": "2022-01-01", "train_end": "2024-01-01",
     "test_start": "2024-01-01", "test_end": "2025-01-01", "role": "chronological_validation"},
    {"test_year": 2025, "train_start": "2022-01-01", "train_end": "2025-01-01",
     "test_start": "2025-01-01", "test_end": "2026-01-01", "role": "chronological_validation"},
    {"test_year": 2026, "train_start": "2022-01-01", "train_end": "2026-01-01",
     "test_start": "2026-01-01", "test_end": END, "role": "viewed_diagnostic"},
)


def configure_imports(project: Path) -> None:
    if DEFAULT_SITE.is_dir() and str(DEFAULT_SITE) not in sys.path:
        sys.path.insert(0, str(DEFAULT_SITE))
    for path in reversed((WORKSPACE, project)):
        value = str(path.resolve())
        while value in sys.path:
            sys.path.remove(value)
        sys.path.insert(0, value)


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


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _run(minute, five, signals, start: str, end: str, model: str,
         eligible_dates: set[str]) -> dict:
    from experiments.trend_day_execution import metrics, run_exit_model

    result = run_exit_model(
        minute, signals, five, start, end, model,
        commission=COMMISSION, slippage=SLIPPAGE,
        eligible_dates=eligible_dates,
    )
    if result["error"] is not None:
        raise RuntimeError(f"Execution failed for {start}..{end} {model}: {result['error']}")
    return {
        "result": result,
        "metrics": metrics(
            result["trades"], eod_drawdown=result["eod_drawdown"],
            marked_drawdown=result["max_marked_drawdown"],
        ),
    }


def _select_model(rows: list[dict]) -> tuple[dict, bool]:
    qualified = [
        row for row in rows
        if row["trades"] >= 20 and row["net_pnl"] > 0
        and row["profit_factor"] is not None and row["profit_factor"] > 1.0
    ]
    pool = qualified or rows
    selected = max(
        pool,
        key=lambda row: (
            row["net_pnl"],
            row["average_trade"] if row["average_trade"] is not None else -math.inf,
            row["profit_factor"] if row["profit_factor"] is not None else -math.inf,
            row["exit_model"],
        ),
    )
    return selected, bool(qualified)


def _group_metrics(trades: list[dict], field: str) -> list[dict]:
    import pandas as pd
    from experiments.trend_day_execution import calculate_eod_drawdown, metrics

    if not trades:
        return []
    frame = pd.DataFrame(trades)
    return [
        {"group": str(key), **metrics(
            group.to_dict("records"), eod_drawdown=calculate_eod_drawdown(group.to_dict("records"))
        )}
        for key, group in frame.groupby(field, sort=True)
    ]


def _monthly(trades: list[dict]) -> list[dict]:
    import pandas as pd
    from experiments.trend_day_execution import calculate_eod_drawdown, metrics

    if not trades:
        return []
    frame = pd.DataFrame(trades)
    frame["month"] = pd.to_datetime(frame.entry_time, utc=True).dt.strftime("%Y-%m")
    rows = []
    for month, group in frame.groupby("month", sort=True):
        records = group.drop(columns="month").to_dict("records")
        rows.append({"month": str(month), **metrics(
            records, eod_drawdown=calculate_eod_drawdown(records)
        )})
    return rows


def _write_reports(output: Path, full_rows: list[dict], fold_rows: list[dict],
                   validation: dict, verdict: dict) -> None:
    filtered = [row for row in full_rows if row["variant"] == "filtered"]
    control = [row for row in full_rows if row["variant"] == "control"]
    lines = [
        "# MGC trend-day pullback walk-forward", "",
        "This edge-first experiment uses one MGC contract and no evaluation-account safeguards. It tests a 1h/4h-aligned opening expansion followed by a 38.2%-61.8% 5m pullback. Entries occur only in London or New York. The candidate includes a frozen efficiency/VWAP-crossing chop veto; the no-veto path is a diagnostic control.", "",
        "## Full-period candidate", "",
        "| Exit | Trades | Win rate | PF | Net | Avg trade | Avg win | Avg loss | EOD DD | 30-point MFE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in filtered:
        lines.append(
            f'| {row["exit_model"]} | {row["trades"]} | {row["win_rate"]:.1f}% | '
            f'{row["profit_factor"]:.2f} | ${row["net_pnl"]:,.0f} | '
            f'${row["average_trade"]:,.2f} | ${row["average_winner"]:,.2f} | '
            f'${row["average_loser"]:,.2f} | ${row["eod_drawdown"]:,.0f} | '
            f'{row["hit_30_points"]} |'
        )
    lines += ["", "## No-chop-veto diagnostic control", "",
              "| Exit | Trades | Win rate | PF | Net | Avg trade | EOD DD |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for row in control:
        lines.append(
            f'| {row["exit_model"]} | {row["trades"]} | {row["win_rate"]:.1f}% | '
            f'{row["profit_factor"]:.2f} | ${row["net_pnl"]:,.0f} | '
            f'${row["average_trade"]:,.2f} | ${row["eod_drawdown"]:,.0f} |'
        )
    lines += ["", "## Walk-forward folds", "",
              "| Year | Role | Selected exit | Training qualified | Trades | Win rate | PF | Net | EOD DD |",
              "|---:|---|---|---|---:|---:|---:|---:|---:|"]
    for row in fold_rows:
        lines.append(
            f'| {row["test_year"]} | {row["role"]} | {row["selected_exit_model"]} | '
            f'{"yes" if row["training_qualified"] else "no"} | {row["test_trades"]} | '
            f'{row["test_win_rate"]:.1f}% | {row["test_profit_factor"]:.2f} | '
            f'${row["test_net_pnl"]:,.0f} | ${row["test_eod_drawdown"]:,.0f} |'
        )
    lines += [
        "", "## Edge verdict", "",
        f'- Verdict: **{verdict["verdict"]}**.',
        f'- 2024-2025 chronological trades: {validation["trades"]}; win rate {validation["win_rate"]:.2f}%; PF {validation["profit_factor"]:.3f}; net ${validation["net_pnl"]:,.0f}; EOD drawdown ${validation["eod_drawdown"]:,.0f}.',
        f'- Average winner ${validation["average_winner"]:,.2f}; average loser ${validation["average_loser"]:,.2f}; 30-point MFE on {validation["hit_30_points"]} trades.',
        f'- Sample >=60: {verdict["sample_sufficient"]}; both years positive: {verdict["both_years_positive"]}; PF >=1.20: {verdict["pf_threshold_met"]}; net positive: {verdict["positive_after_costs"]}.',
        "- 2026 is diagnostic because that market period has already been viewed in this project.",
        "- The broader historical period has also been used for earlier strategy research, so this is chronological development evidence rather than a pristine untouched trial.",
    ]
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    parts = [
        "<!doctype html><html lang='en'><meta charset='utf-8'><title>MGC trend-day pullback</title>",
        "<style>body{font:15px/1.5 system-ui;background:#f4f7fa;color:#17324d;margin:32px}main{max-width:1100px;margin:auto}.note{padding:14px;background:#fff0cf;border:1px solid #d4b871}table{width:100%;border-collapse:collapse;background:white}th,td{padding:9px;border:1px solid #d8e1e8;text-align:right}th:first-child,td:first-child{text-align:left}th{background:#eaf0f5}</style><main>",
        f"<h1>MGC trend-day pullback</h1><p class='note'><strong>{html.escape(verdict['verdict'])}</strong> — one contract, no account safeguards, EOD drawdown reported separately.</p>",
        "<table><tr><th>Exit</th><th>Trades</th><th>Win rate</th><th>PF</th><th>Net</th><th>EOD DD</th></tr>",
    ]
    for row in filtered:
        parts.append(
            f'<tr><td>{html.escape(row["exit_model"])}</td><td>{row["trades"]}</td>'
            f'<td>{row["win_rate"]:.1f}%</td><td>{row["profit_factor"]:.2f}</td>'
            f'<td>${row["net_pnl"]:,.0f}</td><td>${row["eod_drawdown"]:,.0f}</td></tr>'
        )
    parts += ["</table><p><a href='RESULTS.md'>Detailed results</a> | <a href='monthly.csv'>Monthly CSV</a> | <a href='results.json'>JSON</a></p></main></html>"]
    (output / "dashboard.html").write_text("\n".join(parts), encoding="utf-8")


def run(project: Path, output: Path) -> Path:
    project, output = project.resolve(), output.resolve()
    configure_imports(project)
    import pandas as pd

    from experiments.trend_day_execution import (
        EXIT_MODELS, calculate_eod_drawdown, metrics,
    )
    from experiments.trend_day_pullback_strategy import build_candidates
    from run_strategy_suite import PREPARED
    from suite_coverage import build_coverage
    from suite_data import _read_prepared, assign_segments, indicators, load_market

    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    (output / "trades").mkdir()
    (output / "source").mkdir()
    started = time.perf_counter()
    print("Loading verified cached data; no API or broker call", flush=True)
    prepared = project / PREPARED
    market = load_market(project, prepared)
    four, provenance = _read_prepared(
        prepared / "4h.csv", market["audit"]["minute"]["sha256"]
    )
    four["segment"] = assign_segments(four)
    four = indicators(four)
    market["4h"] = four
    provenance.update(
        eligible_rows=int(four.eligible.sum()), invalid_rows=int((~four.eligible).sum()),
        segments=int(four.segment.nunique()),
        provider_flagged=int(four.provider_quality_flagged.sum()),
        coverage_uncertain=int(four.coverage_uncertain.sum()),
    )
    market["audit"]["timeframes"]["4h"] = provenance
    candidates = build_candidates(market)
    coverage = build_coverage(market["minute"])
    coverage = coverage.loc[
        coverage.date.ge(START[:10]) & coverage.date.lt(END[:10])
    ].copy()
    eligible_dates = set(coverage.loc[coverage.eligible, "date"].astype(str))
    coverage.to_csv(output / "coverage.csv", index=False)
    filtered_signals = candidates["filtered"]["signals"].copy()
    control_signals = candidates["control"]["signals"].copy()
    for signals in (filtered_signals, control_signals):
        signal_dates = signals.index.tz_convert("America/New_York").strftime("%Y-%m-%d")
        signals["coverage_eligible"] = signal_dates.isin(eligible_dates)
    filtered_signals.to_csv(output / "signals_filtered.csv", index_label="prospective_fill_time")
    control_signals.to_csv(output / "signals_control.csv", index_label="prospective_fill_time")
    print(f"Frozen candidate signals: {len(filtered_signals)}; no-veto control: {len(control_signals)}", flush=True)

    full_rows, full_details = [], {}
    for variant, signals in (("filtered", filtered_signals), ("control", control_signals)):
        for model in EXIT_MODELS:
            value = _run(
                market["minute"], market["5m"], signals, START, END, model,
                eligible_dates,
            )
            row = {"variant": variant, "exit_model": model, **value["metrics"]}
            full_rows.append(row)
            full_details[f"{variant}:{model}"] = {
                "metrics": value["metrics"], "diagnostics": value["result"]["diagnostics"],
            }
            pd.DataFrame(value["result"]["trades"]).to_csv(
                output / "trades" / f"{variant}_{model}.csv", index=False
            )
            print(
                f"{variant} {model}: {row['trades']} trades, PF {row['profit_factor'] or 0:.3f}, "
                f"net ${row['net_pnl']:.0f}, EOD DD ${row['eod_drawdown']:.0f}", flush=True,
            )
    pd.DataFrame(full_rows).to_csv(output / "full_summary.csv", index=False)

    fold_rows, fold_details, all_wf_trades = [], [], []
    for fold in FOLDS:
        training_rows = []
        for model in EXIT_MODELS:
            value = _run(
                market["minute"], market["5m"], filtered_signals,
                fold["train_start"], fold["train_end"], model, eligible_dates,
            )
            training_rows.append({"exit_model": model, **value["metrics"]})
        selected, qualified = _select_model(training_rows)
        test = _run(
            market["minute"], market["5m"], filtered_signals,
            fold["test_start"], fold["test_end"], selected["exit_model"], eligible_dates,
        )
        for trade in test["result"]["trades"]:
            trade["walk_forward_test_year"] = fold["test_year"]
            trade["selected_exit_model"] = selected["exit_model"]
            trade["period_role"] = fold["role"]
        all_wf_trades.extend(test["result"]["trades"])
        row = {
            **fold, "selected_exit_model": selected["exit_model"],
            "training_qualified": qualified,
            **{f"test_{key}": value for key, value in test["metrics"].items()},
        }
        fold_rows.append(row)
        fold_details.append({
            "fold": fold, "training_candidates": training_rows,
            "selected": selected, "training_qualified": qualified,
            "test": test["metrics"],
        })
        print(
            f"Fold {fold['test_year']}: {selected['exit_model']} "
            f"({'qualified' if qualified else 'fallback'}), {test['metrics']['trades']} trades, "
            f"PF {test['metrics']['profit_factor'] or 0:.3f}, net ${test['metrics']['net_pnl']:.0f}",
            flush=True,
        )
    pd.DataFrame(fold_rows).to_csv(output / "walk_forward.csv", index=False)
    pd.DataFrame(all_wf_trades).to_csv(output / "walk_forward_trades.csv", index=False)

    validation_trades = [
        trade for trade in all_wf_trades
        if trade["period_role"] == "chronological_validation"
    ]
    validation = metrics(
        validation_trades, eod_drawdown=calculate_eod_drawdown(validation_trades)
    )
    validation_years = {
        int(row["test_year"]): row for row in fold_rows
        if row["role"] == "chronological_validation"
    }
    verdict = {
        "sample_sufficient": validation["trades"] >= 60,
        "both_years_positive": all(
            validation_years[year]["test_net_pnl"] > 0 for year in (2024, 2025)
        ),
        "pf_threshold_met": (
            validation["profit_factor"] is not None
            and validation["profit_factor"] >= 1.20
        ),
        "positive_after_costs": validation["net_pnl"] > 0,
    }
    verdict["verdict"] = (
        "preliminary edge found" if all(verdict.values()) else "edge not established"
    )
    monthly = _monthly(all_wf_trades)
    pd.DataFrame(monthly).to_csv(output / "monthly.csv", index=False, quoting=csv.QUOTE_MINIMAL)

    payload = {
        "metadata": {
            "protocol": "trend-day-pullback-walk-forward-v1",
            "period": {"start_inclusive": START, "end_exclusive": END},
            "position": "one MGC contract", "account_safeguards": None,
            "commission_per_contract_per_side": COMMISSION,
            "slippage_points_per_side": SLIPPAGE,
            "exit_models": EXIT_MODELS,
            "strategy_config": candidates["filtered"]["config"],
            "control_config": candidates["control"]["config"],
            "signal_diagnostics": candidates["diagnostics"],
            "coverage_audit": {
                "rule": "retrospective common data-quality eligibility: exact same-contract 1m opens from 02:00 through 14:00 America/New_York",
                "eligible_dates": len(eligible_dates),
                "total_dates": len(coverage),
                "filtered_signals_eligible": int(filtered_signals.coverage_eligible.sum()),
                "filtered_signals_excluded": int((~filtered_signals.coverage_eligible).sum()),
                "execution_cutoff": "14:00 America/New_York",
                "selection_bias": "Full-window completeness is known only retrospectively and is not a live trading filter.",
                "pre_pnl_revision": "The initial run produced no metrics because an open trade encountered an unobserved minute after 14:00. Before viewing P/L, the common coverage audit and 14:00 execution cutoff were applied to every exit model and the diagnostic control.",
            },
            "data_audit": market["audit"],
            "runtime_seconds": time.perf_counter() - started,
            "assumptions": [
                "Signal rules and exit candidates were frozen before the first P/L calculation.",
                "One contract and no loss floor, daily stop, profit target, or adaptive sizing.",
                "The no-chop-veto path is a diagnostic control and cannot be selected.",
                "Exit model selection uses only earlier folds; 2026 is excluded from the verdict.",
                "All cached years have been used in earlier project research, so chronological folds are not a pristine untouched market sample.",
                "Missing or ineligible minutes while exposed fail the run.",
                "Every exit model uses the same retrospectively complete 02:00-14:00 New York dates; this avoids inferred fills but introduces explicit coverage-selection bias.",
            ],
        },
        "full_period": full_details,
        "walk_forward": fold_details,
        "validation": validation,
        "verdict": verdict,
        "breakdowns": {
            "session": _group_metrics(validation_trades, "session"),
            "direction": _group_metrics(validation_trades, "direction"),
            "exit_reason": _group_metrics(validation_trades, "exit_reason"),
        },
        "monthly": monthly,
    }
    (output / "results.json").write_text(
        json.dumps(_clean(payload), indent=2, allow_nan=False), encoding="utf-8"
    )
    _write_reports(output, full_rows, fold_rows, validation, verdict)

    sources = [
        Path(__file__), WORKSPACE / "experiments" / "trend_day_pullback_strategy.py",
        WORKSPACE / "experiments" / "trend_day_execution.py",
        WORKSPACE / "experiments" / "test_trend_day_pullback.py",
        WORKSPACE / "experiments" / "audit_trend_day_pullback_output.py",
    ]
    for source in sources:
        if source.is_file():
            shutil.copy2(source, output / "source" / source.name)
    hashes = {
        item.name: _digest(item) for item in (output / "source").iterdir()
        if item.is_file()
    }
    (output / "source_hashes.json").write_text(
        json.dumps(hashes, indent=2), encoding="utf-8"
    )
    print(f"VERDICT {verdict['verdict']}", flush=True)
    print(f"REPORT {output / 'dashboard.html'}", flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.project, args.output)


if __name__ == "__main__":
    main()

