"""Run one continuous 2026 MGC first-to-last half-hour momentum account."""
from __future__ import annotations

import argparse
import csv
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
if DEFAULT_SITE.is_dir() and str(DEFAULT_SITE) not in sys.path:
    sys.path.insert(0, str(DEFAULT_SITE))
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

import numpy as np
import pandas as pd

from experiments.run_key_level_100_accounts_2026 import clean, trade_metrics


START = "2026-01-01"
END = "2026-10-14"
TARGET = 26_250.0
COMMISSION = 1.0
SLIPPAGE = .1
SOURCE_URL = "https://doi.org/10.1002/fut.22084"


class FixedOneBreachPolicy:
    """One contract; stop only at target or observed evaluation-floor breach."""

    account_buffer = 0.0
    breach_only = True

    def daily_loss_limit(self, session_start, threshold):
        del session_start, threshold
        return 1_000_000_000.0

    def size(self, equity, threshold, session_start, stop_distance,
             commission, slippage):
        del equity, threshold, session_start
        unit = float(stop_distance) * 10 + float(slippage) * 10 + 2 * float(commission)
        return 1, None, unit

    def fractions(self, threshold):
        del threshold
        return None, None

    def settings(self):
        return {
            "profile": "fixed_one_contract_breach_only",
            "contracts": 1,
            "account_buffer": None,
            "daily_loss_stop": None,
            "protective_floor_stop": False,
            "termination": "target or first observed evaluation-floor crossing",
        }


def configure_imports(project: Path) -> Path:
    choices = [
        WORKSPACE / "verification" / "engine_breach_overlay",
        WORKSPACE / "experiments" / "engine_breach_overlay",
    ]
    overlay = next((path for path in choices if (path / "suite_engine.py").is_file()), None)
    if overlay is None:
        raise FileNotFoundError("Breach-only suite_engine overlay is missing")
    for path in (WORKSPACE, project, overlay):
        value = str(path.resolve())
        if value in sys.path:
            sys.path.remove(value)
        sys.path.insert(0, value)
    return overlay


def _extended_metrics(trades: list[dict]) -> dict:
    result = trade_metrics(trades)
    if not trades:
        return {
            **result, "gross_pnl_before_costs": 0.0, "commissions": 0.0,
            "slippage_dollars": 0.0, "longest_losing_streak": 0,
        }
    frame = pd.DataFrame(trades)
    commission = float(frame.commission_dollars.sum())
    slippage = float(frame.slippage_dollars.sum())
    streak = longest = 0
    for value in frame.net_dollars:
        streak = streak + 1 if float(value) < 0 else 0
        longest = max(longest, streak)
    return {
        **result,
        "gross_pnl_before_costs": float(frame.net_dollars.sum()) + commission + slippage,
        "commissions": commission,
        "slippage_dollars": slippage,
        "longest_losing_streak": longest,
    }


def _slice_candidate(candidate: dict, start: pd.Timestamp,
                     end: pd.Timestamp) -> dict:
    return {
        "signals": candidate["signals"].loc[
            (candidate["signals"].index >= start)
            & (candidate["signals"].index < end)
        ].copy(),
        "config": json.loads(json.dumps(candidate["config"])),
        "diagnostics": dict(candidate["diagnostics"]),
    }


def _breakdown(trades: list[dict], column: str) -> list[dict]:
    frame = pd.DataFrame(trades)
    if frame.empty:
        return []
    return [
        {"group": str(key), **_extended_metrics(group.to_dict("records"))}
        for key, group in frame.groupby(column, sort=True)
    ]


def _monthly_rows(candidate: dict, data, run_candidate,
                  eligible_dates: set[str], research_trades: list[dict]) -> list[dict]:
    frame = pd.DataFrame(research_trades)
    if not frame.empty:
        frame["month"] = pd.to_datetime(frame.entry_time, utc=True).dt.strftime("%Y-%m")
    coverage_months = pd.period_range(START, pd.Timestamp(END) - pd.Timedelta(days=1), freq="M")
    equity = 25_000.0
    rows = []
    for period in coverage_months:
        start = pd.Timestamp(period.start_time, tz="UTC")
        end = min(pd.Timestamp(period.end_time, tz="UTC") + pd.Timedelta(nanoseconds=1),
                  pd.Timestamp(END, tz="UTC"))
        month_trades = (
            frame.loc[frame.month.eq(str(period))].drop(columns="month").to_dict("records")
            if not frame.empty else []
        )
        month_candidate = _slice_candidate(candidate, start, end)
        month_result = run_candidate(
            data.window(start, end), month_candidate, mode="research",
            commission=COMMISSION, slippage=SLIPPAGE,
            eligible_dates={date for date in eligible_dates if date.startswith(str(period))},
        )
        metrics = _extended_metrics(month_trades)
        start_equity = equity
        equity += metrics["net_pnl"]
        rows.append({
            "month": str(period), "start_equity": start_equity,
            "end_equity": equity, **metrics,
            "max_marked_drawdown": month_result["max_marked_drawdown"],
        })
    return rows


def write_reports(output: Path, overall: dict, account: dict,
                  monthly: list[dict], breakdowns: dict) -> None:
    lines = [
        "# MGC first-to-last half-hour momentum - 2026", "",
        "This is a mechanical MGC adaptation of Jin, Kearney, Li, and Yang (2020). The sign of each requested session's completed first 30-minute return sets direction for a one-contract trade during its final 30 minutes. London and New York are tested separately on one continuous path; there are no monthly resets.", "",
        "| Month | Trades | Win rate | PF | Net P/L | End equity | Monthly max DD |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in monthly:
        win_rate = "-" if row["win_rate"] is None else f'{row["win_rate"]:.1f}%'
        pf = "-" if row["profit_factor"] is None else f'{row["profit_factor"]:.2f}'
        lines.append(
            f'| {row["month"]} | {row["trades"]} | {win_rate} | {pf} | '
            f'${row["net_pnl"]:,.0f} | ${row["end_equity"]:,.0f} | '
            f'${row["max_marked_drawdown"]:,.0f} |'
        )
    lines += [
        "", "## Full-period research path", "",
        f'- Trades: {overall["trades"]}; win rate: {overall["win_rate"]:.1f}%; profit factor: {overall["profit_factor"]:.3f}.',
        f'- Net P/L: ${overall["net_pnl"]:,.0f}; ending research equity: ${25_000 + overall["net_pnl"]:,.0f}.',
        f'- Costs: ${overall["commissions"]:,.0f} commissions and ${overall["slippage_dollars"]:,.0f} modeled slippage.',
        f'- Maximum marked drawdown: ${overall["max_marked_drawdown"]:,.0f}; longest losing streak: {overall["longest_losing_streak"]}.',
        "", "## One evaluation account", "",
        f'- Outcome: **{account["outcome"]}**; {account["trades"]} trades; ${account["net_pnl"]:,.0f} net P/L.',
        f'- Final equity: ${account["final_equity"]:,.0f}; maximum marked drawdown: ${account["max_marked_drawdown"]:,.0f}.',
        f'- Stop/target time: {account["terminal_time"] or "none"}.',
        "", "## Interpretation", "",
        "The cited paper documented the effect in Chinese commodity futures, including copper and steel, and tested the sign of the first half-hour return as a timing signal for the final half-hour. This run changes the instrument and defines London/New York research windows for nearly 24-hour MGC, so it is a transfer test rather than a replication.",
        "", f"Primary source: {SOURCE_URL}",
    ]
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    columns = ["month", "trades", "win_rate", "profit_factor", "net_pnl",
               "end_equity", "max_marked_drawdown"]
    parts = [
        "<!doctype html><html lang='en'><meta charset='utf-8'><title>MGC intraday momentum 2026</title>",
        "<style>body{font:15px/1.5 system-ui;background:#f4f7fa;color:#17324d;margin:32px}main{max-width:1200px;margin:auto}table{border-collapse:collapse;background:white;width:100%}th,td{padding:9px;border:1px solid #d8e1e8;text-align:right}th:first-child,td:first-child{text-align:left}th{background:#eaf0f5}.note{background:#fff1d6;border:1px solid #d9bd75;padding:14px}a{color:#175f9c}</style><main>",
        "<h1>MGC first-to-last half-hour momentum - 2026</h1>",
        f"<p class='note'><strong>One account: {html.escape(account['outcome'])}.</strong> Research path: {overall['trades']} trades, {overall['win_rate']:.1f}% wins, PF {overall['profit_factor']:.2f}, ${overall['net_pnl']:,.0f} net.</p>",
        "<table><tr>" + "".join(f"<th>{html.escape(name.replace('_', ' ').title())}</th>" for name in columns) + "</tr>",
    ]
    for row in monthly:
        shown = []
        for column in columns:
            value = row[column]
            if column == "win_rate": value = "-" if value is None else f"{value:.1f}%"
            elif column == "profit_factor": value = "-" if value is None else f"{value:.2f}"
            elif column in ("net_pnl", "end_equity", "max_marked_drawdown"): value = f"${value:,.0f}"
            shown.append(f"<td>{html.escape(str(value))}</td>")
        parts.append("<tr>" + "".join(shown) + "</tr>")
    parts += [
        "</table>",
        "<p><a href='RESULTS.md'>Detailed results</a> | <a href='monthly.csv'>Monthly CSV</a> | <a href='results.json'>Metadata</a></p>",
        "</main></html>",
    ]
    (output / "dashboard.html").write_text("\n".join(parts), encoding="utf-8")


def run(project: Path, output: Path) -> Path:
    project, output = project.resolve(), output.resolve()
    overlay = configure_imports(project)
    from experiments.intraday_momentum_strategy_2026 import build_candidate
    from run_strategy_suite import PREPARED
    from suite_coverage import build_coverage
    from suite_data import load_market
    from suite_engine import ExecutionData, run_candidate
    from suite_period import select_period, slice_coverage

    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    (output / "source").mkdir()
    started = time.perf_counter()
    print("Loading verified local cache; no data request or broker connection", flush=True)
    market = load_market(project, project / PREPARED)
    execution_minutes, period = select_period(market["minute"], START, END)
    coverage = slice_coverage(build_coverage(market["minute"]), period)
    eligible_dates = set(coverage.loc[coverage.eligible, "date"].astype(str))
    candidate = build_candidate(execution_minutes, eligible_dates)
    candidate["signals"].to_csv(output / "signals.csv", index_label="prospective_fill_time")
    print(f"Frozen signals: {len(candidate['signals'])}", flush=True)

    data = ExecutionData(execution_minutes)
    research = run_candidate(
        data, candidate, mode="research", commission=COMMISSION,
        slippage=SLIPPAGE, eligible_dates=eligible_dates,
    )
    overall = _extended_metrics(research["trades"])
    overall["max_marked_drawdown"] = research["max_marked_drawdown"]
    pd.DataFrame(research["trades"]).to_csv(output / "research_trades.csv", index=False)

    policy = FixedOneBreachPolicy()
    account_result = run_candidate(
        data, {**candidate, "_execution_cache": candidate.get("_execution_cache")},
        mode="protected", commission=COMMISSION, slippage=SLIPPAGE,
        eligible_dates=eligible_dates, risk_policy=policy, profit_target=TARGET,
    )
    account_metrics = _extended_metrics(account_result["trades"])
    outcome = (
        "passed" if account_result.get("target_reached") else
        "breached" if account_result["breach"] else "unfinished"
    )
    account = {
        "outcome": outcome, **account_metrics,
        "final_equity": account_result["final_equity"],
        "max_marked_drawdown": account_result["max_marked_drawdown"],
        "loss_threshold": account_result["loss_threshold"],
        "target_reached_time": account_result.get("target_reached_time"),
        "stop_time": account_result["stop_time"],
        "terminal_time": account_result.get("target_reached_time") or account_result["stop_time"],
        "breach": account_result["breach"],
        "status": account_result["status"],
    }
    pd.DataFrame(account_result["trades"]).to_csv(output / "account_trades.csv", index=False)
    pd.DataFrame([account]).to_csv(output / "account.csv", index=False)

    monthly = _monthly_rows(
        candidate, data, run_candidate, eligible_dates, research["trades"]
    )
    pd.DataFrame(monthly).to_csv(output / "monthly.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    research_frame = pd.DataFrame(research["trades"])
    breakdowns = {
        "session": _breakdown(research["trades"], "momentum_session"),
        "direction": _breakdown(research["trades"], "direction"),
    }
    payload = {
        "metadata": {
            "protocol": "mgc-first-last-half-hour-momentum-2026-v1",
            "period": period, "source_paper": SOURCE_URL,
            "source_scope": "Chinese commodity futures; transfer-tested on MGC",
            "starting_equity": 25_000.0, "profit_target": TARGET,
            "initial_loss_floor": 24_000.0, "trailing_distance": 1_000.0,
            "loss_floor_cap": 25_100.0,
            "eligible_dates": len(eligible_dates),
            "costs": {"commission_per_contract_per_side": COMMISSION,
                      "slippage_points_per_side": SLIPPAGE},
            "risk_policy": policy.settings(),
            "strategy_config": candidate["config"],
            "strategy_diagnostics": candidate["diagnostics"],
            "data_audit": market["audit"],
            "engine_overlay": str((overlay / "suite_engine.py").resolve()),
            "runtime_seconds": time.perf_counter() - started,
            "assumptions": [
                "London and New York are user-requested research windows, not exchange opens/closes used in the paper.",
                "The full-period research path continues after a hypothetical account breach so every 2026 month can be compared.",
                "The separate one-account path terminates at the first target or loss-floor crossing.",
                "The 1,000-point stop and 1,000R target are intentionally inert; normal exits occur at the 30-minute deadline.",
                "2026 has already been viewed in earlier strategy research and is development data.",
            ],
        },
        "overall": overall, "account": account,
        "monthly": monthly, "breakdowns": breakdowns,
        "engine_diagnostics": research["diagnostics"],
    }
    (output / "results.json").write_text(
        json.dumps(clean(payload), indent=2, allow_nan=False), encoding="utf-8"
    )
    write_reports(output, overall, account, monthly, breakdowns)
    sources = [
        Path(__file__),
        WORKSPACE / "experiments" / "intraday_momentum_strategy_2026.py",
        WORKSPACE / "experiments" / "test_intraday_momentum_strategy_2026.py",
        WORKSPACE / "experiments" / "audit_intraday_momentum_output.py",
        overlay / "suite_engine.py",
    ]
    for source in sources:
        shutil.copy2(source, output / "source" / source.name)
    print(
        f"Research: {overall['trades']} trades, WR {overall['win_rate']:.2f}%, "
        f"PF {overall['profit_factor']:.3f}, net ${overall['net_pnl']:.0f}", flush=True
    )
    print(
        f"One account: {account['outcome']}, {account['trades']} trades, "
        f"net ${account['net_pnl']:.0f}", flush=True
    )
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
