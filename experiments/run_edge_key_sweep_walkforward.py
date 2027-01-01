"""Edge-only walk-forward research for the frozen MGC key-level reaction setup."""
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
RR_CANDIDATES = (1.5, 2.0, 3.0)
FOLDS = (
    {"test_year": 2024, "train_start": "2022-01-01", "train_end": "2024-01-01",
     "test_start": "2024-01-01", "test_end": "2025-01-01", "role": "validation"},
    {"test_year": 2025, "train_start": "2022-01-01", "train_end": "2025-01-01",
     "test_start": "2025-01-01", "test_end": "2026-01-01", "role": "validation"},
    {"test_year": 2026, "train_start": "2023-01-01", "train_end": "2026-01-01",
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


def metrics(trades: list[dict]) -> dict:
    import pandas as pd

    if not trades:
        return {
            "trades": 0, "wins": 0, "losses": 0, "win_rate": None,
            "net_pnl": 0.0, "gross_profit": 0.0, "gross_loss": 0.0,
            "profit_factor": None, "average_trade": None,
            "expectancy_r": None, "gross_before_costs": 0.0,
            "average_gross_before_costs": None,
            "commissions": 0.0, "slippage_dollars": 0.0,
            "longest_losing_streak": 0,
        }
    frame = pd.DataFrame(trades)
    net = frame.net_dollars.astype(float)
    winners, losers = net[net > 0], net[net < 0]
    gross_profit, gross_loss = float(winners.sum()), float(losers.sum())
    commissions = float(frame.commission_dollars.sum())
    slippage = float(frame.slippage_dollars.sum())
    gross = float(net.sum()) + commissions + slippage
    streak = longest = 0
    for value in net:
        streak = streak + 1 if value < 0 else 0
        longest = max(longest, streak)
    return {
        "trades": len(frame), "wins": len(winners), "losses": len(losers),
        "win_rate": float(len(winners) / len(frame) * 100),
        "net_pnl": float(net.sum()), "gross_profit": gross_profit,
        "gross_loss": gross_loss,
        "profit_factor": (
            gross_profit / abs(gross_loss) if gross_loss < 0
            else (float("inf") if gross_profit > 0 else None)
        ),
        "average_trade": float(net.mean()),
        "expectancy_r": float(frame.r_multiple.mean()),
        "gross_before_costs": gross,
        "average_gross_before_costs": gross / len(frame),
        "commissions": commissions, "slippage_dollars": slippage,
        "longest_losing_streak": longest,
    }


def _candidate_for(candidate: dict, start: str, end: str, rr: float) -> dict:
    import pandas as pd

    left, right = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    signals = candidate["signals"].loc[
        (candidate["signals"].index >= left) & (candidate["signals"].index < right)
    ].copy()
    signals["target_r"] = rr
    config = json.loads(json.dumps(candidate["config"]))
    config["target_r"] = rr
    return {"signals": signals, "config": config,
            "diagnostics": dict(candidate["diagnostics"])}


def _run_period(data, run_candidate, candidate: dict,
                start: str, end: str, rr: float) -> dict:
    import pandas as pd

    result = run_candidate(
        data.window(pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")),
        _candidate_for(candidate, start, end, rr), mode="research",
        commission=COMMISSION, slippage=SLIPPAGE,
    )
    if result["status"] != "completed" or result["error"] is not None:
        raise RuntimeError(
            f"Execution failed for {start}..{end} at {rr}R: {result['error']}"
        )
    values = metrics(result["trades"])
    values["max_marked_drawdown"] = result["max_marked_drawdown"]
    return {"result": result, "metrics": values}


def _select_rr(rows: list[dict]) -> tuple[dict, bool]:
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
            row["profit_factor"] if row["profit_factor"] is not None else -math.inf,
            -row["rr"],
        ),
    )
    return selected, bool(qualified)


def _group_metrics(trades: list[dict], field: str) -> list[dict]:
    import pandas as pd

    if not trades:
        return []
    frame = pd.DataFrame(trades)
    return [
        {"group": str(key), **metrics(group.to_dict("records"))}
        for key, group in frame.groupby(field, sort=True)
    ]


def _month_rows(trades: list[dict]) -> list[dict]:
    import pandas as pd

    if not trades:
        return []
    frame = pd.DataFrame(trades)
    frame["month"] = pd.to_datetime(frame.entry_time, utc=True).dt.strftime("%Y-%m")
    return [
        {"month": str(month), **metrics(group.drop(columns="month").to_dict("records"))}
        for month, group in frame.groupby("month", sort=True)
    ]


def _closed_drawdown(trades: list[dict]) -> float:
    equity = peak = 25_000.0
    drawdown = 0.0
    for trade in sorted(trades, key=lambda row: row["exit_time"]):
        equity += float(trade["net_dollars"])
        peak = max(peak, equity)
        drawdown = max(drawdown, peak - equity)
    return drawdown


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_reports(output: Path, fixed_rows: list[dict], fold_rows: list[dict],
                   verdict: dict, monthly: list[dict]) -> None:
    lines = [
        "# Edge-first MGC key-level reaction — walk-forward research", "",
        "This experiment tests signal expectancy before account safeguards. It uses one MGC contract, next-minute-open execution, and no pass target, trailing loss floor, daily stop, or account termination.", "",
        "## Fixed-RR comparison, 2022 through October 13, 2026", "",
        "| Target | Trades | Win rate | PF | Net P/L | Avg/trade | Gross before costs | Max marked DD |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in fixed_rows:
        lines.append(
            f'| {row["rr"]:.1f}R | {row["trades"]} | '
            f'{row["win_rate"]:.1f}% | {row["profit_factor"]:.2f} | '
            f'${row["net_pnl"]:,.0f} | ${row["average_trade"]:,.2f} | '
            f'${row["gross_before_costs"]:,.0f} | ${row["max_marked_drawdown"]:,.0f} |'
        )
    lines += ["", "## Annual walk-forward folds", "",
              "| Test year | Role | Selected RR | Training qualified? | Test trades | Test PF | Test net |",
              "|---:|---|---:|---|---:|---:|---:|"]
    for row in fold_rows:
        pf = "—" if row["test_profit_factor"] is None else f'{row["test_profit_factor"]:.2f}'
        lines.append(
            f'| {row["test_year"]} | {row["role"]} | {row["selected_rr"]:.1f}R | '
            f'{"yes" if row["training_qualified"] else "no"} | {row["test_trades"]} | '
            f'{pf} | ${row["test_net_pnl"]:,.0f} |'
        )
    lines += [
        "", "## Edge verdict", "",
        f'- Verdict: **{verdict["verdict"]}**.',
        f'- Unseen 2024–2025 walk-forward trades: {verdict["validation_trades"]}; PF {verdict["validation_profit_factor"] if verdict["validation_profit_factor"] is not None else "N/A"}; net ${verdict["validation_net_pnl"]:,.0f}.',
        f'- Sample threshold met: {verdict["sample_sufficient"]}; both validation years positive: {verdict["both_years_positive"]}; PF ≥ 1.20: {verdict["pf_threshold_met"]}.',
        "- 2026 is shown as a viewed diagnostic period and is excluded from the verdict.",
        "", "Monthly results are in `monthly.csv`. Exact signals and trades are preserved in this output folder.",
    ]
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    parts = [
        "<!doctype html><html lang='en'><meta charset='utf-8'><title>MGC edge-first walk-forward</title>",
        "<style>body{font:15px/1.5 system-ui;background:#f3f6f9;color:#183248;margin:32px}main{max-width:1100px;margin:auto}table{border-collapse:collapse;background:white;width:100%;margin:16px 0}th,td{padding:9px;border:1px solid #d7e0e7;text-align:right}th:first-child,td:first-child{text-align:left}th{background:#e8eff5}.note{background:#fff2d5;border:1px solid #d8bd7a;padding:14px}</style><main>",
        "<h1>MGC edge-first key-level reaction</h1>",
        f"<p class='note'><strong>Verdict: {html.escape(verdict['verdict'])}</strong>. Safeguards and account pass logic are intentionally absent.</p>",
        "<h2>Fixed RR comparison</h2><table><tr><th>Target</th><th>Trades</th><th>Win rate</th><th>PF</th><th>Net</th><th>Max DD</th></tr>",
    ]
    for row in fixed_rows:
        parts.append(
            f'<tr><td>{row["rr"]:.1f}R</td><td>{row["trades"]}</td><td>{row["win_rate"]:.1f}%</td>'
            f'<td>{row["profit_factor"]:.2f}</td><td>${row["net_pnl"]:,.0f}</td><td>${row["max_marked_drawdown"]:,.0f}</td></tr>'
        )
    parts += [
        "</table><p><a href='RESULTS.md'>Detailed results</a> | <a href='monthly.csv'>Monthly CSV</a> | <a href='results.json'>JSON</a></p></main></html>"
    ]
    (output / "dashboard.html").write_text("\n".join(parts), encoding="utf-8")


def run(project: Path, output: Path) -> Path:
    project, output = project.resolve(), output.resolve()
    configure_imports(project)
    import pandas as pd

    from experiments.edge_key_sweep_strategy import build_candidate
    from run_strategy_suite import PREPARED
    from suite_data import load_market
    from suite_engine import ExecutionData, run_candidate

    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    (output / "fixed_rr").mkdir()
    (output / "source").mkdir()
    started = time.perf_counter()
    print("Loading cached data and building frozen signals; no API or broker call", flush=True)
    market = load_market(project, project / PREPARED)
    candidate = build_candidate(market)
    candidate["signals"].to_csv(output / "signals.csv", index_label="prospective_fill_time")
    print(f"Frozen signals: {len(candidate['signals'])}", flush=True)
    data = ExecutionData(market["minute"].loc[
        (market["minute"].index >= pd.Timestamp(START, tz="UTC"))
        & (market["minute"].index < pd.Timestamp(END, tz="UTC"))
    ])

    fixed_rows, fixed_details = [], {}
    for rr in RR_CANDIDATES:
        run_value = _run_period(data, run_candidate, candidate, START, END, rr)
        row = {"rr": rr, **run_value["metrics"]}
        fixed_rows.append(row)
        fixed_details[str(rr)] = {
            "metrics": run_value["metrics"],
            "engine_diagnostics": run_value["result"]["diagnostics"],
        }
        pd.DataFrame(run_value["result"]["trades"]).to_csv(
            output / "fixed_rr" / f"trades_{rr:.1f}R.csv", index=False
        )
        print(
            f"Fixed {rr:.1f}R: {row['trades']} trades, PF {row['profit_factor'] or 0:.3f}, "
            f"net ${row['net_pnl']:.0f}", flush=True,
        )
    pd.DataFrame(fixed_rows).to_csv(output / "fixed_rr_summary.csv", index=False)

    fold_rows, fold_details, all_wf_trades = [], [], []
    for fold in FOLDS:
        training = []
        for rr in RR_CANDIDATES:
            run_value = _run_period(
                data, run_candidate, candidate,
                fold["train_start"], fold["train_end"], rr,
            )
            training.append({"rr": rr, **run_value["metrics"]})
        selected, qualified = _select_rr(training)
        test_value = _run_period(
            data, run_candidate, candidate,
            fold["test_start"], fold["test_end"], selected["rr"],
        )
        test_metrics = test_value["metrics"]
        for trade in test_value["result"]["trades"]:
            trade["walk_forward_test_year"] = fold["test_year"]
            trade["selected_rr"] = selected["rr"]
            trade["period_role"] = fold["role"]
        all_wf_trades.extend(test_value["result"]["trades"])
        row = {
            **fold, "selected_rr": selected["rr"],
            "training_qualified": qualified,
            **{f"test_{key}": value for key, value in test_metrics.items()},
        }
        fold_rows.append(row)
        fold_details.append({
            "fold": fold, "training_candidates": training,
            "selected": selected, "training_qualified": qualified,
            "test": test_metrics,
            "test_max_marked_drawdown": test_value["result"]["max_marked_drawdown"],
        })
        print(
            f"Fold {fold['test_year']}: selected {selected['rr']:.1f}R "
            f"({'qualified' if qualified else 'fallback'}), test {test_metrics['trades']} trades, "
            f"PF {test_metrics['profit_factor'] or 0:.3f}, net ${test_metrics['net_pnl']:.0f}",
            flush=True,
        )
    pd.DataFrame(fold_rows).to_csv(output / "walk_forward.csv", index=False)
    pd.DataFrame(all_wf_trades).to_csv(output / "walk_forward_trades.csv", index=False)

    validation_trades = [
        trade for trade in all_wf_trades if trade["period_role"] == "validation"
    ]
    validation = metrics(validation_trades)
    validation["max_closed_equity_drawdown"] = _closed_drawdown(validation_trades)
    years = {
        int(row["test_year"]): row for row in fold_rows if row["role"] == "validation"
    }
    verdict = {
        "validation_trades": validation["trades"],
        "validation_profit_factor": validation["profit_factor"],
        "validation_net_pnl": validation["net_pnl"],
        "validation_average_trade": validation["average_trade"],
        "validation_max_closed_equity_drawdown": validation["max_closed_equity_drawdown"],
        "sample_sufficient": validation["trades"] >= 50,
        "both_years_positive": all(years[y]["test_net_pnl"] > 0 for y in (2024, 2025)),
        "pf_threshold_met": (
            validation["profit_factor"] is not None
            and validation["profit_factor"] >= 1.20
        ),
        "positive_after_costs": validation["net_pnl"] > 0,
    }
    verdict["verdict"] = (
        "preliminary edge found" if all([
            verdict["sample_sufficient"], verdict["both_years_positive"],
            verdict["pf_threshold_met"], verdict["positive_after_costs"],
        ]) else "edge not established"
    )
    monthly = _month_rows(all_wf_trades)
    pd.DataFrame(monthly).to_csv(output / "monthly.csv", index=False, quoting=csv.QUOTE_MINIMAL)

    payload = {
        "metadata": {
            "protocol": "edge-key-reaction-walk-forward-v1",
            "period": {"start_inclusive": START, "end_exclusive": END},
            "position": "one MGC contract", "rr_candidates": RR_CANDIDATES,
            "costs": {"commission_per_contract_per_side": COMMISSION,
                      "slippage_points_per_side": SLIPPAGE},
            "account_safeguards": None, "profit_target": None,
            "strategy_config": candidate["config"],
            "strategy_diagnostics": candidate["diagnostics"],
            "data_audit": market["audit"],
            "runtime_seconds": time.perf_counter() - started,
            "assumptions": [
                "No account floor, daily stop, pass target, or adaptive sizing is present.",
                "RR is the only selected parameter; each fold uses only earlier training data.",
                "2024 and 2025 are validation folds. 2026 has already been viewed and is diagnostic only.",
                "The cache starts during 2021, so 2021 is warmup and excluded from scoring.",
                "Missing minutes while exposed fail a run rather than being filled or skipped.",
            ],
        },
        "fixed_rr": fixed_details, "walk_forward": fold_details,
        "validation": validation, "verdict": verdict,
        "breakdowns": {
            "session": _group_metrics(validation_trades, "session"),
            "direction": _group_metrics(validation_trades, "direction"),
            "level_session": _group_metrics(validation_trades, "regime_id"),
        },
        "monthly": monthly,
    }
    (output / "results.json").write_text(
        json.dumps(_clean(payload), indent=2, allow_nan=False), encoding="utf-8"
    )
    _write_reports(output, fixed_rows, fold_rows, verdict, monthly)

    sources = [
        Path(__file__), WORKSPACE / "experiments" / "edge_key_sweep_strategy.py",
        WORKSPACE / "experiments" / "test_edge_key_sweep_strategy.py",
        WORKSPACE / "experiments" / "audit_edge_key_sweep_output.py",
        project / "suite_engine.py",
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
