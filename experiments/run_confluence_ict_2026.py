"""2026 evaluation of the causal OB/FVG/IFVG confluence strategy."""
from __future__ import annotations

from collections import Counter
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

from experiments.run_key_level_100_accounts_2026 import (
    clean, isolate_candidate, trade_metrics,
)


START = "2026-01-01"
END = "2026-10-14"
TARGET = 26_250.0
COMMISSION = 1.0
SLIPPAGE = .1
ACCOUNT_COUNT = 100
FOLLOWUP_SESSIONS = 60
ENTRY_WINDOWS = [
    {"timezone": "Europe/London", "start": 480, "end": 660, "label": "London 08:00-11:00"},
    {"timezone": "America/New_York", "start": 420, "end": 840, "label": "New York 07:00-14:00"},
]


class FlexibleCushionPolicy:
    """Trade 1-5 from setup strength, capped by the active account cushion."""

    account_buffer = 0.0
    breach_only = True
    max_contracts = 5

    def __init__(self):
        self._last = {}

    @staticmethod
    def cushion_cap(cushion: float) -> int:
        if cushion >= 1_000:
            return 5
        if cushion >= 750:
            return 4
        if cushion >= 500:
            return 3
        if cushion >= 250:
            return 2
        return 1

    def daily_loss_limit(self, session_start, threshold):
        del session_start, threshold
        return 1_000_000_000.0

    def size_for_signal(self, equity, threshold, session_start, stop_distance,
                        commission, slippage, row):
        unit = float(stop_distance) * 10 + float(slippage) * 10 + 2 * float(commission)
        if not math.isfinite(unit) or unit <= 0:
            return 0, None, unit
        cushion = float(equity) - float(threshold)
        desired = max(1, min(self.max_contracts, int(row.desired_contracts)))
        cap = self.cushion_cap(cushion)
        quantity = min(desired, cap)
        self._last = {
            "risk_phase": "flexible_cushion_breach_only",
            "risk_tier": f"cushion_cap_{cap}",
            "loss_threshold_at_entry": float(threshold),
            "equity_at_entry": float(equity),
            "session_start_cash_at_entry": float(session_start),
            "active_cushion_at_entry": cushion,
            "desired_contracts_at_entry": desired,
            "cushion_contract_cap_at_entry": cap,
            "strength_score_at_entry": int(row.strength_score),
            "strength_tier_at_entry": str(row.strength_tier),
        }
        return quantity, quantity * unit, unit

    def size(self, equity, threshold, session_start, stop_distance, commission, slippage):
        raise AssertionError("Flexible sizing requires signal context")

    def fractions(self, threshold):
        del threshold
        return None, None

    def entry_metadata(self, equity, threshold, session_start):
        del equity, threshold, session_start
        return dict(self._last)

    def settings(self):
        return {
            "profile": "flexible_strength_and_cushion_breach_only",
            "quantity_range": [1, 5],
            "desired_quantity": "confluence strength score capped to 1-5",
            "cushion_caps": [
                {"minimum": None, "maximum": 250, "maximum_contracts": 1},
                {"minimum": 250, "maximum": 500, "maximum_contracts": 2},
                {"minimum": 500, "maximum": 750, "maximum_contracts": 3},
                {"minimum": 750, "maximum": 1_000, "maximum_contracts": 4},
                {"minimum": 1_000, "maximum": None, "maximum_contracts": 5},
            ],
            "account_buffer": None,
            "daily_loss_stop": None,
            "affordability_filter": False,
            "protective_floor_stop": False,
            "termination": "first observed crossing of active evaluation loss boundary",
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


def loosen(candidate: dict, window: dict) -> dict:
    result = isolate_candidate(candidate, window)
    result["config"].update(
        one_per_direction=False,
        max_entries_per_ny_session=1_000_000,
        max_filled_entries_per_session=1_000_000,
        version="personal-confluence-ict-london-ny-v1",
    )
    result["config"]["parameters"]["frequency"] = (
        "No account-level entry or direction cap; one position at a time"
    )
    return result


def summarize(rows: list[dict], distinct: dict[str, dict]) -> list[dict]:
    frame = pd.DataFrame(rows)
    result = []
    for sid, group in frame.groupby("strategy", sort=False):
        counts = Counter(group.outcome)
        total_trades = int(group.trades.sum())
        total_wins = int(group.wins.sum())
        result.append({
            "strategy": sid,
            "name": group.name.iloc[0],
            "accounts": len(group),
            "passes": counts["passed"],
            "pass_rate": 100 * counts["passed"] / len(group),
            "breaches": counts["breached"],
            "breach_rate": 100 * counts["breached"] / len(group),
            "unfinished": counts["unfinished"],
            "pooled_account_trades": total_trades,
            "pooled_account_win_rate": 100 * total_wins / total_trades if total_trades else None,
            "mean_trades_per_account": float(group.trades.mean()),
            "median_net_pnl": float(group.net_pnl.median()),
            "mean_net_pnl": float(group.net_pnl.mean()),
            "median_marked_drawdown": float(group.max_marked_drawdown.median()),
            "largest_marked_drawdown": float(group.max_marked_drawdown.max()),
            "distinct_trades": distinct[sid]["trades"],
            "distinct_win_rate": distinct[sid]["win_rate"],
            "distinct_profit_factor": distinct[sid]["profit_factor"],
            "distinct_one_contract_net": distinct[sid]["net_pnl"],
            "distinct_expectancy_r": distinct[sid]["expectancy_r"],
        })
    return sorted(result, key=lambda row: (
        row["passes"], -(row["breaches"]), row["distinct_win_rate"] or -1,
    ), reverse=True)


def write_reports(output: Path, summary: list[dict], metadata: dict,
                  continuous: dict) -> None:
    lines = [
        "# MGC ICT-confirmed confluence strategy - 2026", "",
        "This frozen extension keeps the key-level reversal/continuation playbook and requires a completed 1h trend plus a later rejection of a previously formed 5m/15m FVG, inverted FVG, or 15m order block. Desired size is 1-5 contracts from confluence strength and is capped by remaining account cushion. There is no news filter, daily stop, account buffer, affordability filter, or protective liquidation before the loss boundary.", "",
        "| Strategy | Passes | Breaches | Unfinished | Baseline trades | Win rate | PF | One-contract net | Median account P/L | Median DD |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        wr = "—" if row["distinct_win_rate"] is None else f'{row["distinct_win_rate"]:.1f}%'
        pf = "—" if row["distinct_profit_factor"] is None else f'{row["distinct_profit_factor"]:.2f}'
        lines.append(
            f'| {row["strategy"]} — {row["name"]} | {row["passes"]}/100 | '
            f'{row["breaches"]}/100 | {row["unfinished"]}/100 | {row["distinct_trades"]} | '
            f'{wr} | {pf} | ${row["distinct_one_contract_net"]:,.0f} | '
            f'${row["median_net_pnl"]:,.0f} | ${row["median_marked_drawdown"]:,.0f} |'
        )
    lines += [
        "", "## Continuous 2026 account", "",
        f'- Outcome: **{continuous["outcome"]}**.',
        f'- Trades: {continuous["trades"]}; net P/L: ${continuous["net_pnl"]:,.0f}; final equity: ${continuous["final_equity"]:,.0f}.',
        f'- Win rate: {continuous["win_rate"]:.1f}%; profit factor: {continuous["profit_factor"]:.2f}; maximum marked drawdown: ${continuous["max_marked_drawdown"]:,.0f}.',
        f'- Filled quantity range: {continuous["minimum_quantity"]}-{continuous["maximum_quantity"]}; average: {continuous["average_quantity"]:.2f}.',
        "", "## Exact experiment", "",
        "- London: 08:00 through 10:59 Europe/London.",
        "- New York: 07:00 through 13:59 America/New_York.",
        "- All data-qualified dates are tradable; macro-news dates are not excluded.",
        "- Levels: daily/weekly/monthly, completed 4h swings, completed Asia range, prior New York range, and completed London range.",
        "- Entry pattern: level reversal or breakout followed by a retest within 12 completed 5m bars.",
        "- Existing confirmation: latest completed 6h/4h Fibonacci overlap or 5m displacement.",
        "- ICT gate: aligned completed 1h EMA20/EMA50 trend plus a strictly later rejection of a prior 5m/15m FVG, IFVG, or 15m order block.",
        "- FVGs require a three-candle gap of at least 0.1 point; 15m order blocks require an opposite candle immediately before a >=0.5 ATR displacement close through prior three-bar structure.",
        "- Flexible quantity: setup and ICT score requests 1-5; cushion below $250/$500/$750/$1,000 caps size at 1/2/3/4 before the 5-contract tier.",
        "- Fresh setups may repeat without a daily or direction cap; only one position can be open at once.",
        "- The account stops only when closed or marked equity crosses the active evaluation loss boundary, or when it reaches $26,250.",
        "", "The 100 starts overlap and must not be interpreted as independent pass probabilities.",
    ]
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    columns = [
        ("strategy", "Strategy"), ("passes", "Passes / 100"),
        ("breaches", "Breaches / 100"), ("unfinished", "Unfinished / 100"),
        ("distinct_trades", "Distinct trades"), ("distinct_win_rate", "Win rate"),
        ("distinct_profit_factor", "PF"), ("distinct_one_contract_net", "One-contract net"),
        ("median_net_pnl", "Median account P/L"),
        ("median_marked_drawdown", "Median DD"),
    ]
    parts = [
        "<!doctype html><html lang='en'><meta charset='utf-8'><title>MGC ICT-confirmed confluence strategy</title>",
        "<style>body{font:15px/1.5 system-ui;background:#f4f7fa;color:#17324d;margin:32px}main{max-width:1500px;margin:auto}table{border-collapse:collapse;background:white;width:100%}th,td{padding:9px;border:1px solid #d8e1e8;text-align:right}th:first-child,td:first-child{text-align:left}th{background:#eaf0f5}.note{background:#fff1d6;border:1px solid #d9bd75;padding:14px}.scroll{overflow:auto}a{color:#175f9c}</style><main>",
        "<h1>MGC ICT-confirmed confluence strategy - 2026</h1>",
        "<p class='note'><strong>Continuous 2026: " + html.escape(continuous["outcome"]) +
        f".</strong> {continuous['trades']} trades, ${continuous['net_pnl']:,.0f} net, ${continuous['max_marked_drawdown']:,.0f} maximum marked drawdown. The 100 historical starts overlap. Flexible 1-5 contracts; no news filter, daily stop, account buffer, affordability gate, or pre-breach protective halt.</p>",
        "<div class='scroll'><table><tr>" + "".join(f"<th>{html.escape(label)}</th>" for _, label in columns) + "</tr>",
    ]
    for row in summary:
        cells = []
        for key, _ in columns:
            value = row[key]
            if value is None:
                shown = "—"
            elif key == "distinct_win_rate":
                shown = f"{value:.1f}%"
            elif key == "distinct_profit_factor":
                shown = f"{value:.2f}"
            elif key in ("distinct_one_contract_net", "median_net_pnl", "median_marked_drawdown"):
                shown = f"${value:,.0f}"
            else:
                shown = str(value)
            cells.append("<td>" + html.escape(shown) + "</td>")
        parts.append("<tr>" + "".join(cells) + "</tr>")
    parts += [
        "</table></div>",
        "<p><a href='RESULTS.md'>Results</a> · <a href='summary.csv'>Summary</a> · <a href='accounts.csv'>Accounts</a> · <a href='account_trades.csv'>Trades</a> · <a href='results.json'>Metadata</a></p>",
        "</main></html>",
    ]
    (output / "dashboard.html").write_text("\n".join(parts), encoding="utf-8")


def run(project: Path, output: Path, accounts: int, sessions: int) -> Path:
    project, output = project.resolve(), output.resolve()
    overlay = configure_imports(project)
    from eval_accounts import account_windows
    from experiments.confluence_ict_strategy_2026 import (
        STRATEGY_ID, STRATEGY_NAME, build_candidate,
    )
    from run_strategy_suite import PREPARED
    from suite_coverage import build_coverage
    from suite_data import _read_prepared, assign_segments, indicators, load_market
    from suite_engine import ExecutionData, run_candidate
    from suite_period import select_period, slice_coverage

    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    for name in ("trades", "signals", "source"):
        (output / name).mkdir()
    started = time.perf_counter()
    print("Loading verified local cache; no data request or broker connection", flush=True)
    prepared = project / PREPARED
    market = load_market(project, prepared)
    four, four_provenance = _read_prepared(
        prepared / "4h.csv", market["audit"]["minute"]["sha256"]
    )
    four["segment"] = assign_segments(four)
    four = indicators(four)
    market["4h"] = four
    four_provenance.update(
        eligible_rows=int(four.eligible.sum()),
        invalid_rows=int((~four.eligible).sum()),
        segments=int(four.segment.nunique()),
        provider_flagged=int(four.provider_quality_flagged.sum()),
        coverage_uncertain=int(four.coverage_uncertain.sum()),
    )
    market["audit"]["timeframes"]["4h"] = four_provenance
    candidate, contexts = build_candidate(market, ENTRY_WINDOWS)
    candidates = {STRATEGY_ID: candidate}
    strategy_names = {STRATEGY_ID: STRATEGY_NAME}
    execution_minutes, period = select_period(market["minute"], START, END)
    coverage = slice_coverage(build_coverage(market["minute"]), period)
    eligible_dates = set(coverage.loc[coverage.eligible, "date"].astype(str))
    windows = account_windows(coverage, 2026, accounts, sessions)
    full_window = {"start": pd.Timestamp(START, tz="UTC"), "end": pd.Timestamp(END, tz="UTC")}
    for sid, candidate in candidates.items():
        candidate["config"].update(
            one_per_direction=False, max_entries_per_ny_session=1_000_000,
            max_filled_entries_per_session=1_000_000,
            version="personal-confluence-ict-london-ny-v1",
        )
        candidate["config"]["parameters"]["frequency"] = "No daily or direction cap"
        signals = isolate_candidate(candidate, full_window)["signals"]
        signals.to_csv(output / "signals" / f"{sid}.csv", index_label="prospective_fill_time")
        print(f"{sid}: {len(signals)} London/New York intents", flush=True)

    data = ExecutionData(execution_minutes)
    distinct = {}
    for sid, source in candidates.items():
        candidate = loosen(source, full_window)
        result = run_candidate(
            data, candidate, mode="research", commission=COMMISSION,
            slippage=SLIPPAGE, eligible_dates=eligible_dates,
        )
        metrics = trade_metrics(result["trades"])
        metrics["max_marked_drawdown"] = result["max_marked_drawdown"]
        distinct[sid] = metrics
        frame = pd.DataFrame(result["trades"])
        frame.to_csv(output / "trades" / f"{sid}-one-contract-baseline.csv", index=False)

    policy = FlexibleCushionPolicy()
    continuous_result = run_candidate(
        data, loosen(candidates[STRATEGY_ID], full_window), mode="protected",
        commission=COMMISSION, slippage=SLIPPAGE, eligible_dates=eligible_dates,
        risk_policy=policy, profit_target=TARGET,
    )
    continuous_metrics = trade_metrics(continuous_result["trades"])
    continuous_quantities = [int(trade["quantity"])
                             for trade in continuous_result["trades"]]
    continuous = {
        "outcome": ("passed" if continuous_result.get("target_reached") else
                    "breached" if continuous_result["breach"] else "unfinished"),
        **continuous_metrics,
        "minimum_quantity": (min(continuous_quantities)
                             if continuous_quantities else None),
        "final_equity": continuous_result["final_equity"],
        "max_marked_drawdown": continuous_result["max_marked_drawdown"],
        "loss_threshold": continuous_result["loss_threshold"],
        "target_reached_time": continuous_result.get("target_reached_time"),
        "stop_time": continuous_result["stop_time"],
        "breach": continuous_result["breach"],
        "status": continuous_result["status"],
    }
    pd.DataFrame(continuous_result["trades"]).to_csv(
        output / "trades" / "KL_ICT-continuous-account.csv", index=False
    )
    account_rows, account_trades = [], []
    for number, window in enumerate(windows, 1):
        execution = data.window(window["start"], window["end"])
        for sid, source in candidates.items():
            candidate = loosen(source, window)
            account_policy = FlexibleCushionPolicy()
            result = run_candidate(
                execution, candidate, mode="protected", commission=COMMISSION,
                slippage=SLIPPAGE, eligible_dates=window["eligible_dates"],
                risk_policy=account_policy, profit_target=TARGET,
            )
            metrics = trade_metrics(result["trades"])
            outcome = ("passed" if result.get("target_reached") else
                       "breached" if result["breach"] else "unfinished")
            experiment_id = f"2026-{sid}-flex-{number:03d}"
            account_trades.extend({
                "experiment_id": experiment_id, "strategy": sid,
                "account": number, **trade,
            } for trade in result["trades"])
            account_rows.append({
                "experiment_id": experiment_id, "strategy": sid,
                "name": strategy_names[sid], "account": number,
                "first_morning": window["first_morning"],
                "last_morning": window["last_morning"],
                "planned_sessions": sessions, "outcome": outcome,
                "status": result["status"], **metrics,
                "final_equity": result["final_equity"],
                "max_marked_drawdown": result["max_marked_drawdown"],
                "loss_threshold": result["loss_threshold"],
                "target_reached_time": result.get("target_reached_time"),
                "stop_time": result["stop_time"],
                "breach": result["breach"],
                "permanent_stop": result["permanently_disabled"],
                "skipped_risk": result["diagnostics"].get("skipped_risk", 0),
                "error": result["error"],
            })
        if number % 10 == 0:
            print(f"Completed {number}/{len(windows)} starts", flush=True)

    summary = summarize(account_rows, distinct)
    metadata = {
        "protocol": "personal-confluence-ict-london-ny-breach-only-2026-v1",
        "period": period, "accounts_per_strategy": accounts,
        "followup_qualified_mornings": sessions,
        "eligible_mornings": len(eligible_dates),
        "entry_windows": ENTRY_WINDOWS,
        "news_filter": None,
        "target": TARGET,
        "starting_equity": 25_000.0,
        "initial_loss_floor": 24_000.0,
        "EOD_trailing_distance": 1_000.0,
        "loss_floor_cap": 25_100.0,
        "costs": {"commission_per_contract_per_side": COMMISSION,
                  "slippage_points_per_side": SLIPPAGE},
        "risk_policy": policy.settings(),
        "strategy_configs": {sid: candidate["config"] for sid, candidate in candidates.items()},
        "candidate_diagnostics": {sid: candidate["diagnostics"] for sid, candidate in candidates.items()},
        "context_rows": {name: len(frame) for name, frame in contexts.items()},
        "engine_overlay": str((overlay / "suite_engine.py").resolve()),
        "data_audit": market["audit"],
        "assumptions": [
            "This is one frozen causal ICT-confirmed confluence playbook built from the user's described process.",
            "The ICT rules were fixed before inspecting performance: completed 1h trend and a later FVG, IFVG, or order-block rejection are required.",
            "No news exclusion, account buffer, daily loss stop, affordability gate, daily entry cap or direction cap.",
            "Signal confluence requests 1-5 contracts; remaining active account cushion can reduce that quantity. One open position maximum remains.",
            "The active evaluation floor remains only to define account breach. The run terminates at first observed boundary crossing rather than stopping protectively above it.",
            "The 100 equally spaced 60-morning paths overlap and are not independent pass probabilities.",
            "Coverage qualification is retrospective; 2026 is already-viewed development data, not validation.",
        ],
        "runtime_seconds": time.perf_counter() - started,
    }
    pd.DataFrame(account_rows).to_csv(output / "accounts.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    pd.DataFrame(account_trades).to_csv(output / "account_trades.csv", index=False)
    pd.DataFrame(summary).to_csv(output / "summary.csv", index=False)
    pd.DataFrame([continuous]).to_csv(output / "continuous_account.csv", index=False)
    pd.DataFrame([{"strategy": sid, **metrics} for sid, metrics in distinct.items()]).to_csv(
        output / "one_contract_baseline_metrics.csv", index=False
    )
    pd.DataFrame([{key: value for key, value in window.items() if key != "eligible_dates"}
                  | {"eligible_dates": ";".join(sorted(window["eligible_dates"]))}
                  for window in windows]).to_csv(output / "start_windows.csv", index=False)
    payload = {"metadata": metadata, "summary": summary, "continuous": continuous,
               "one_contract_baseline": distinct, "accounts": account_rows}
    (output / "results.json").write_text(
        json.dumps(clean(payload), indent=2, allow_nan=False), encoding="utf-8"
    )
    write_reports(output, summary, metadata, continuous)
    sources = [
        Path(__file__), WORKSPACE / "experiments" / "confluence_ict_strategy_2026.py",
        WORKSPACE / "experiments" / "test_confluence_ict_strategy_2026.py",
        WORKSPACE / "experiments" / "audit_confluence_ict_output.py",
        WORKSPACE / "experiments" / "confluence_flexible_strategy_2026.py",
        WORKSPACE / "experiments" / "confluence_strategy_2026.py",
        WORKSPACE / "experiments" / "key_level_strategies_2026.py",
        WORKSPACE / "experiments" / "test_breach_only_engine.py",
        overlay / "suite_engine.py",
    ]
    for source in sources:
        shutil.copy2(source, output / "source" / source.name)
    print("\nPerformance board", flush=True)
    for row in summary:
        print(f"{row['strategy']}: pass {row['passes']}/100; breach {row['breaches']}/100; "
              f"unfinished {row['unfinished']}; WR {row['distinct_win_rate']}; "
              f"PF {row['distinct_profit_factor']}; one-contract net ${row['distinct_one_contract_net']:.0f}", flush=True)
    print(f"REPORT {output / 'dashboard.html'}", flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--accounts", type=int, default=ACCOUNT_COUNT)
    parser.add_argument("--sessions", type=int, default=FOLLOWUP_SESSIONS)
    args = parser.parse_args()
    run(args.project, args.output, args.accounts, args.sessions)


if __name__ == "__main__":
    main()
