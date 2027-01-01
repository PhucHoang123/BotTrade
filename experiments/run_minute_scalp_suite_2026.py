"""Compare four frozen one-minute MGC scalp hypotheses on 2026 data."""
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
START = "2026-01-01"
END = "2026-10-14"
STARTING_EQUITY = 25_000.0
TARGET = 26_250.0
COMMISSION = 1.0
SLIPPAGE = .1
SOURCES = {
    "gold_vwap_ema": "https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6650958",
    "technical_rule_caution": "https://doi.org/10.1016/j.intfin.2021.101481",
    "intraday_gold_volatility": "https://doi.org/10.1002/1096-9934(200103)21:3%3C257::AID-FUT4%3E3.0.CO;2-W",
}


def configure_imports(project: Path) -> Path:
    if DEFAULT_SITE.is_dir() and str(DEFAULT_SITE) not in sys.path:
        sys.path.insert(0, str(DEFAULT_SITE))
    choices = [
        WORKSPACE / "verification" / "engine_breach_overlay",
        WORKSPACE / "experiments" / "engine_breach_overlay",
        project / "experiments" / "engine_breach_overlay",
    ]
    overlay = next((path for path in choices if (path / "suite_engine.py").is_file()), None)
    if overlay is None:
        raise FileNotFoundError("Breach-only suite_engine overlay is missing")
    ordered = [overlay, WORKSPACE, project]
    for path in reversed(ordered):
        value = str(path.resolve())
        while value in sys.path:
            sys.path.remove(value)
        sys.path.insert(0, value)
    return overlay


class FixedOneBreachPolicy:
    """One MGC contract; stop at target or modeled evaluation-floor breach."""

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
            "termination": "target or first observed evaluation-floor crossing",
        }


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


def _metrics(trades: list[dict]) -> dict:
    if not trades:
        return {
            "trades": 0, "wins": 0, "losses": 0, "win_rate": None,
            "net_pnl": 0.0, "gross_profit": 0.0, "gross_loss": 0.0,
            "profit_factor": None, "average_trade": None,
            "expectancy_r": None, "gross_pnl_before_costs": 0.0,
            "commissions": 0.0, "slippage_dollars": 0.0,
            "longest_losing_streak": 0,
        }
    import pandas as pd

    frame = pd.DataFrame(trades)
    net = frame.net_dollars.astype(float)
    winners = net[net > 0]
    losers = net[net < 0]
    gross_profit = float(winners.sum())
    gross_loss = float(losers.sum())
    commission = float(frame.commission_dollars.sum())
    slippage = float(frame.slippage_dollars.sum())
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
        "gross_pnl_before_costs": float(net.sum()) + commission + slippage,
        "commissions": commission, "slippage_dollars": slippage,
        "longest_losing_streak": longest,
    }


def _monthly(strategy_id: str, trades: list[dict]) -> list[dict]:
    import pandas as pd

    frame = pd.DataFrame(trades)
    if not frame.empty:
        frame["month"] = pd.to_datetime(frame.entry_time, utc=True).dt.strftime("%Y-%m")
    equity = STARTING_EQUITY
    result = []
    months = pd.period_range(START, pd.Timestamp(END) - pd.Timedelta(days=1), freq="M")
    for month in months:
        records = (
            frame.loc[frame.month.eq(str(month))].drop(columns="month").to_dict("records")
            if not frame.empty else []
        )
        metrics = _metrics(records)
        start_equity = equity
        equity += metrics["net_pnl"]
        peak = start_equity
        closed_dd = 0.0
        running = start_equity
        for trade in records:
            running += float(trade["net_dollars"])
            peak = max(peak, running)
            closed_dd = max(closed_dd, peak - running)
        result.append({
            "strategy_id": strategy_id, "month": str(month),
            "start_equity": start_equity, "end_equity": equity,
            "max_closed_equity_drawdown": closed_dd, **metrics,
        })
    return result


def _breakdown(trades: list[dict], field: str) -> list[dict]:
    import pandas as pd

    if not trades:
        return []
    frame = pd.DataFrame(trades)
    return [
        {"group": str(key), **_metrics(group.to_dict("records"))}
        for key, group in frame.groupby(field, sort=True)
    ]


def _digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _write_reports(output: Path, leaderboard: list[dict], monthly: list[dict]) -> None:
    lines = [
        "# MGC one-minute scalp suite — 2026", "",
        "Four frozen hypotheses were run independently with one MGC contract, "
        "London 08:00–11:00 local time and New York 07:00–14:00 local time, "
        "and $1 commission plus 0.1 point slippage per side. The research curve "
        "continues through 2026; each evaluation account stops at pass or breach.", "",
        "| Strategy | Trades | Win rate | PF | Net P/L | Avg/trade | Max marked DD | Account | Account trades |", 
        "|---|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for row in leaderboard:
        wr = "—" if row["win_rate"] is None else f'{row["win_rate"]:.1f}%'
        pf = "—" if row["profit_factor"] is None else f'{row["profit_factor"]:.2f}'
        avg = "—" if row["average_trade"] is None else f'${row["average_trade"]:,.2f}'
        lines.append(
            f'| {row["name"]} | {row["trades"]} | {wr} | {pf} | '
            f'${row["net_pnl"]:,.0f} | {avg} | ${row["max_marked_drawdown"]:,.0f} | '
            f'{row["account_outcome"]} | {row["account_trades"]} |'
        )
    lines += [
        "", "## Reading this result", "",
        "A positive 2026 result is a development finding because this year has "
        "already been inspected in earlier project work. It needs a frozen test "
        "on different years before it can be called validated. A high win rate "
        "without profit factor above 1 after costs is not an edge.", "",
        "Monthly detail is in `monthly.csv`; exact signals and trades are stored "
        "under each strategy folder.", "",
        "## Research basis", "",
        f'- Gold VWAP/EMA framework: {SOURCES["gold_vwap_ema"]}',
        f'- Intraday gold technical-rule caution: {SOURCES["technical_rule_caution"]}',
        f'- COMEX gold intraday volatility: {SOURCES["intraday_gold_volatility"]}',
    ]
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    columns = ["name", "trades", "win_rate", "profit_factor", "net_pnl",
               "average_trade", "max_marked_drawdown", "account_outcome"]
    parts = [
        "<!doctype html><html lang='en'><meta charset='utf-8'><title>MGC minute scalp suite</title>",
        "<style>body{font:15px/1.5 system-ui;background:#f3f6f9;color:#183248;margin:32px}main{max-width:1200px;margin:auto}table{border-collapse:collapse;background:white;width:100%}th,td{padding:9px;border:1px solid #d7e0e7;text-align:right}th:first-child,td:first-child{text-align:left}th{background:#e8eff5}.note{background:#fff2d5;border:1px solid #d8bd7a;padding:14px}</style><main>",
        "<h1>MGC one-minute scalp suite — 2026</h1>",
        "<p class='note'>One contract per strategy. London and New York only. Results include modeled commissions and slippage.</p>",
        "<table><tr>" + "".join(f"<th>{html.escape(c.replace('_', ' ').title())}</th>" for c in columns) + "</tr>",
    ]
    for row in leaderboard:
        shown = []
        for column in columns:
            value = row[column]
            if column == "win_rate": value = "—" if value is None else f"{value:.1f}%"
            elif column == "profit_factor": value = "—" if value is None else f"{value:.2f}"
            elif column in ("net_pnl", "max_marked_drawdown"): value = f"${value:,.0f}"
            elif column == "average_trade": value = "—" if value is None else f"${value:,.2f}"
            shown.append(f"<td>{html.escape(str(value))}</td>")
        parts.append("<tr>" + "".join(shown) + "</tr>")
    parts += [
        "</table><p><a href='RESULTS.md'>Detailed results</a> | "
        "<a href='leaderboard.csv'>Leaderboard CSV</a> | "
        "<a href='monthly.csv'>Monthly CSV</a></p></main></html>"
    ]
    (output / "dashboard.html").write_text("\n".join(parts), encoding="utf-8")


def run(project: Path, output: Path) -> Path:
    project, output = project.resolve(), output.resolve()
    overlay = configure_imports(project)
    import pandas as pd

    from experiments.minute_scalp_strategies_2026 import STRATEGIES, build_candidates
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
    execution, period = select_period(market["minute"], START, END)
    coverage = slice_coverage(build_coverage(market["minute"]), period)
    eligible_dates = set(coverage.loc[coverage.eligible, "date"].astype(str))
    candidates = build_candidates(execution)
    data = ExecutionData(execution)
    policy = FixedOneBreachPolicy()

    leaderboard = []
    all_monthly = []
    details = {}
    for strategy_id, candidate in candidates.items():
        print(f"Running {strategy_id}: {len(candidate['signals'])} frozen signals", flush=True)
        folder = output / strategy_id.lower()
        folder.mkdir()
        candidate["signals"].to_csv(folder / "signals.csv", index_label="prospective_fill_time")
        research = run_candidate(
            data, candidate, mode="research", commission=COMMISSION,
            slippage=SLIPPAGE, eligible_dates=eligible_dates,
        )
        metrics = _metrics(research["trades"])
        metrics["max_marked_drawdown"] = research["max_marked_drawdown"]
        pd.DataFrame(research["trades"]).to_csv(folder / "research_trades.csv", index=False)

        account_candidate = {
            "signals": candidate["signals"].copy(),
            "config": json.loads(json.dumps(candidate["config"])),
            "diagnostics": dict(candidate["diagnostics"]),
        }
        account_result = run_candidate(
            data, account_candidate, mode="protected", commission=COMMISSION,
            slippage=SLIPPAGE, eligible_dates=eligible_dates,
            risk_policy=policy, profit_target=TARGET,
        )
        account_metrics = _metrics(account_result["trades"])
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
            "status": account_result["status"],
        }
        pd.DataFrame(account_result["trades"]).to_csv(folder / "account_trades.csv", index=False)
        pd.DataFrame([account]).to_csv(folder / "account.csv", index=False)

        monthly = _monthly(strategy_id, research["trades"])
        all_monthly.extend(monthly)
        pd.DataFrame(monthly).to_csv(folder / "monthly.csv", index=False)
        row = {
            "strategy_id": strategy_id, "name": STRATEGIES[strategy_id]["name"],
            **metrics, "account_outcome": outcome,
            "account_trades": account_metrics["trades"],
            "account_net_pnl": account_metrics["net_pnl"],
            "account_final_equity": account["final_equity"],
            "account_max_marked_drawdown": account["max_marked_drawdown"],
            "account_terminal_time": account["terminal_time"],
        }
        leaderboard.append(row)
        details[strategy_id] = {
            "config": candidate["config"],
            "signal_diagnostics": candidate["diagnostics"],
            "research": metrics, "account": account,
            "breakdowns": {
                "session": _breakdown(research["trades"], "session"),
                "direction": _breakdown(research["trades"], "direction"),
            },
            "engine_diagnostics": research["diagnostics"],
            "research_status": research["status"],
            "research_error": research["error"],
        }
        print(
            f"  {metrics['trades']} trades, WR {metrics['win_rate'] or 0:.2f}%, "
            f"PF {metrics['profit_factor'] or 0:.3f}, net ${metrics['net_pnl']:.0f}; "
            f"account {outcome}", flush=True,
        )

    leaderboard.sort(key=lambda row: row["net_pnl"], reverse=True)
    pd.DataFrame(leaderboard).to_csv(
        output / "leaderboard.csv", index=False, quoting=csv.QUOTE_MINIMAL
    )
    pd.DataFrame(all_monthly).to_csv(
        output / "monthly.csv", index=False, quoting=csv.QUOTE_MINIMAL
    )
    payload = {
        "metadata": {
            "protocol": "mgc-minute-scalps-2026-v3", "period": period,
            "starting_equity": STARTING_EQUITY, "profit_target": TARGET,
            "initial_loss_floor": 24_000.0, "trailing_distance": 1_000.0,
            "loss_floor_cap": 25_100.0, "eligible_dates": len(eligible_dates),
            "costs": {"commission_per_contract_per_side": COMMISSION,
                      "slippage_points_per_side": SLIPPAGE},
            "sessions": [dict(item) for item in candidates[next(iter(candidates))]["config"]["entry_windows"]],
            "risk_policy": policy.settings(), "sources": SOURCES,
            "data_audit": market["audit"],
            "engine_overlay": str((overlay / "suite_engine.py").resolve()),
            "runtime_seconds": time.perf_counter() - started,
            "assumptions": [
                "Each strategy is tested separately on its own one-account path.",
                "The full research curves continue after hypothetical account termination for monthly comparison.",
                "2026 was already viewed in prior research and is development data, not a fresh holdout.",
                "Signals use completed one-minute bars and enter at the next observed minute open.",
                "No news-day filter is applied in this suite.",
                "V2 changes only the zero-signal exhaustion rule from V1: it uses a short-term flat-regime test and prior-bar RSI exhaustion; no V1 trade P/L existed for that rule.",
                "V3 removes signals whose next-minute fill would fall exactly outside an entry window; the V2 engine had already rejected those signals, so executed trades are unchanged.",
            ],
        },
        "leaderboard": leaderboard, "monthly": all_monthly,
        "strategies": details,
    }
    (output / "results.json").write_text(
        json.dumps(_clean(payload), indent=2, allow_nan=False), encoding="utf-8"
    )
    _write_reports(output, leaderboard, all_monthly)

    source_paths = [
        Path(__file__),
        WORKSPACE / "experiments" / "minute_scalp_strategies_2026.py",
        WORKSPACE / "experiments" / "test_minute_scalp_strategies_2026.py",
        WORKSPACE / "experiments" / "audit_minute_scalp_output.py",
        overlay / "suite_engine.py",
    ]
    for source in source_paths:
        if source.is_file():
            shutil.copy2(source, output / "source" / source.name)
    hashes = {
        path.name: _digest(path) for path in (output / "source").iterdir()
        if path.is_file()
    }
    (output / "source_hashes.json").write_text(
        json.dumps(hashes, indent=2), encoding="utf-8"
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
