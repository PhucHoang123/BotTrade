"""Run the 2026 MGC key-level strategy family over 100 staggered accounts.

Offline research only: this reads existing local caches and cannot submit orders
or request data.  Each account starts at $25,000 and uses the project's modeled
$24,000 trailing loss floor and $26,250 closed-equity target.
"""
from __future__ import annotations

from collections import Counter
import argparse
import csv
import hashlib
import html
import json
from pathlib import Path
import shutil
import sys
import time


WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_PROJECT = Path(r"C:\Users\phucm\OneDrive\Documents\SideProjects\BotTrade")
DEFAULT_SITE = DEFAULT_PROJECT / ".venv" / "Lib" / "site-packages"
if DEFAULT_SITE.is_dir() and str(DEFAULT_SITE) not in sys.path:
    sys.path.insert(0, str(DEFAULT_SITE))

import numpy as np
import pandas as pd


START = "2026-01-01"
END = "2026-10-14"
TARGET = 26_250.0
COMMISSION = 1.0
SLIPPAGE = .1
FOLLOWUP_SESSIONS = 60
ACCOUNT_COUNT = 100


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def configure_imports(project: Path) -> None:
    overlay = WORKSPACE / "verification" / "engine_patch_overlay"
    # insert(0) reverses the loop order: the audited engine overlay must win,
    # followed by the project modules and then this experiment workspace.
    for path in (WORKSPACE, project, overlay):
        value = str(path.resolve())
        if value in sys.path:
            sys.path.remove(value)
        sys.path.insert(0, value)


def trade_metrics(trades: list[dict]) -> dict:
    if not trades:
        return {
            "trades": 0, "wins": 0, "win_rate": None, "net_pnl": 0.0,
            "profit_factor": None, "average_trade": None, "expectancy_r": None,
            "average_quantity": None, "maximum_quantity": 0,
        }
    frame = pd.DataFrame(trades)
    pnl = frame.net_dollars.to_numpy(dtype=float)
    gross_win = float(pnl[pnl > 0].sum())
    gross_loss = float(-pnl[pnl < 0].sum())
    return {
        "trades": len(frame),
        "wins": int((pnl > 0).sum()),
        "win_rate": float(100 * (pnl > 0).mean()),
        "net_pnl": float(pnl.sum()),
        "profit_factor": float(gross_win / gross_loss) if gross_loss else (None if not gross_win else float("inf")),
        "average_trade": float(pnl.mean()),
        "expectancy_r": float(frame.r_multiple.mean()),
        "average_quantity": float(frame.quantity.mean()),
        "maximum_quantity": int(frame.quantity.max()),
    }


def clean(value):
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [clean(item) for item in value]
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return None if np.isnan(value) else ("Infinity" if value > 0 else "-Infinity")
    return value


def news_dates(path: Path) -> tuple[set[str], pd.DataFrame]:
    frame = pd.read_csv(path)
    required = {"event_id", "event_date", "event_name", "source_url"}
    if missing := required.difference(frame.columns):
        raise ValueError(f"News calendar missing {sorted(missing)}")
    if frame.event_id.duplicated().any():
        raise ValueError("News event IDs must be unique")
    selected = frame.loc[frame.event_date.astype(str).between("2026-01-01", "2026-10-13")].copy()
    return set(selected.event_date.astype(str)), selected


def isolate_candidate(candidate: dict, window: dict) -> dict:
    result = {key: value for key, value in candidate.items() if key != "_execution_cache"}
    result["config"] = json.loads(json.dumps(candidate["config"]))
    signals = candidate["signals"]
    result["signals"] = signals.loc[(signals.index >= window["start"]) & (signals.index < window["end"])].copy()
    return result


def summarize_accounts(rows: list[dict], distinct: dict[str, dict]) -> list[dict]:
    frame = pd.DataFrame(rows)
    summaries = []
    for sid, group in frame.groupby("strategy", sort=False):
        counts = Counter(group.outcome)
        trades = int(group.trades.sum())
        wins = int(group.wins.sum())
        summaries.append({
            "strategy": sid,
            "name": group.name.iloc[0],
            "accounts": len(group),
            "passes": counts["passed"],
            "pass_rate": 100 * counts["passed"] / len(group),
            "hard_breaches": counts["hard_breach"],
            "floor_halts": counts["floor_halt"],
            "account_failures": counts["hard_breach"] + counts["floor_halt"],
            "unfinished": counts["unfinished"],
            "pooled_account_trades": trades,
            "pooled_account_win_rate": 100 * wins / trades if trades else None,
            "mean_trades_per_account": float(group.trades.mean()),
            "median_net_pnl": float(group.net_pnl.median()),
            "mean_net_pnl": float(group.net_pnl.mean()),
            "median_marked_drawdown": float(group.max_marked_drawdown.median()),
            "largest_marked_drawdown": float(group.max_marked_drawdown.max()),
            "accounts_reaching_3_contracts": int(group.maximum_quantity.ge(3).sum()),
            "accounts_reaching_4_contracts": int(group.maximum_quantity.ge(4).sum()),
            "accounts_reaching_5_contracts": int(group.maximum_quantity.ge(5).sum()),
            "distinct_2026_trades": distinct[sid]["trades"],
            "distinct_2026_win_rate": distinct[sid]["win_rate"],
            "distinct_2026_profit_factor": distinct[sid]["profit_factor"],
            "distinct_2026_net_pnl_one_contract": distinct[sid]["net_pnl"],
            "distinct_2026_expectancy_r": distinct[sid]["expectancy_r"],
        })
    return sorted(summaries, key=lambda row: (
        row["passes"], row["distinct_2026_win_rate"] or -1,
        row["distinct_2026_profit_factor"] or -1,
    ), reverse=True)


def write_markdown(output: Path, summary: list[dict], metadata: dict) -> None:
    lines = [
        "# 2026 MGC key-level strategy board", "",
        "All accounts start at $25,000, target $26,250, and run for 60 data-qualified mornings. "
        "The 100 starts overlap, so the pass rate is a historical robustness score, not a probability.", "",
        "| Strategy | Passes / 100 | Failures | Unfinished | Distinct trades | Distinct win rate | PF | 1-contract net | Median account P/L | Median DD |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        pf = "—" if row["distinct_2026_profit_factor"] is None else f'{row["distinct_2026_profit_factor"]:.2f}'
        wr = "—" if row["distinct_2026_win_rate"] is None else f'{row["distinct_2026_win_rate"]:.1f}%'
        lines.append(
            f'| {row["strategy"]} — {row["name"]} | {row["passes"]} | '
            f'{row["account_failures"]} | {row["unfinished"]} | {row["distinct_2026_trades"]} | {wr} | {pf} | '
            f'${row["distinct_2026_net_pnl_one_contract"]:,.0f} | ${row["median_net_pnl"]:,.0f} | '
            f'${row["median_marked_drawdown"]:,.0f} |'
        )
    lines += [
        "", "## Rules used", "",
        "- New York entries from 07:00 through 13:59 ET; frozen core macro news dates are skipped.",
        "- Daily/weekly/monthly levels and higher-timeframe trend use completed information only.",
        "- Every target is exactly 3R before trading costs. Stops sit beyond the rejection bar and at least 0.75 of completed 5-minute ATR away.",
        "- Sizing begins with a two-contract cap at nonnegative P/L, drops to one in drawdown, and rises to 3/4/5 at +$300/+$600/+$900 closed P/L. A full one-contract stop must fit.",
        "- Hard floor and trailing-floor accounting remain active so a pass or failure is measurable. This experiment does not optimize for zero failures.",
        "", "## Interpretation", "",
        "The distinct win rate comes from one full-period one-contract execution and avoids counting the same historical trade repeatedly across overlapping accounts. "
        "The account columns show whether path-dependent sizing reached the target before the 60-session horizon or the modeled loss floor.",
        "", f'News dates excluded: {metadata["news_dates"]}. Eligible 2026 mornings: {metadata["eligible_mornings"]}.',
    ]
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_html(output: Path, summary: list[dict]) -> None:
    columns = [
        ("strategy", "Strategy"), ("passes", "Passes / 100"),
        ("account_failures", "Failures"), ("unfinished", "Unfinished"),
        ("distinct_2026_trades", "Distinct trades"),
        ("distinct_2026_win_rate", "Win rate"),
        ("distinct_2026_profit_factor", "Profit factor"),
        ("distinct_2026_net_pnl_one_contract", "1-contract net"),
        ("median_net_pnl", "Median account P/L"),
        ("median_marked_drawdown", "Median DD"),
    ]
    parts = [
        "<!doctype html><html lang='en'><meta charset='utf-8'><title>MGC key-level 2026 board</title>",
        "<style>body{font:15px/1.5 system-ui;background:#f4f7fa;color:#17324d;margin:32px}main{max-width:1500px;margin:auto}table{border-collapse:collapse;background:white;width:100%}th,td{padding:9px;border:1px solid #d8e1e8;text-align:right}th:first-child,td:first-child{text-align:left}th{background:#eaf0f5}.note{background:#fff5d9;border:1px solid #dec980;padding:14px}.scroll{overflow:auto}a{color:#175f9c}</style><main>",
        "<h1>2026 MGC key-level strategy board</h1>",
        "<p class='note'><strong>These 100 starts overlap.</strong> They compare path robustness and are not 100 independent trials. Pass means modeled closed equity reached $26,250 before the loss floor within 60 qualified mornings.</p>",
        "<p>All setups use completed daily/weekly/monthly levels, completed hourly and daily trend, a fixed 1:3 reward/risk target, 0.1 point adverse slippage per side, and $1 commission per contract per side. Frozen core macro news dates are excluded.</p>",
        "<div class='scroll'><table><tr>" + "".join(f"<th>{html.escape(label)}</th>" for _, label in columns) + "</tr>",
    ]
    for row in summary:
        cells = []
        for key, _ in columns:
            value = row[key]
            if value is None:
                shown = "—"
            elif key == "distinct_2026_win_rate":
                shown = f"{value:.1f}%"
            elif key in ("distinct_2026_profit_factor",):
                shown = f"{value:.2f}"
            elif key in ("distinct_2026_net_pnl_one_contract", "median_net_pnl", "median_marked_drawdown"):
                shown = f"${value:,.0f}"
            else:
                shown = str(value)
            cells.append("<td>" + html.escape(shown) + "</td>")
        parts.append("<tr>" + "".join(cells) + "</tr>")
    parts += [
        "</table></div>",
        "<p><a href='RESULTS.md'>Plain-language report</a> · <a href='summary.csv'>Summary CSV</a> · <a href='accounts.csv'>All account paths</a> · <a href='account_trades.csv'>All account trades</a> · <a href='results.json'>Full metadata</a></p>",
        "</main></html>",
    ]
    (output / "dashboard.html").write_text("\n".join(parts), encoding="utf-8")


def run(project: Path, output: Path, accounts: int, sessions: int) -> Path:
    project, output = project.resolve(), output.resolve()
    configure_imports(project)
    from eval_accounts import account_windows
    from experiments.key_level_strategies_2026 import (
        CushionScalingPolicy, STRATEGY_NAMES, build_candidates,
    )
    from run_strategy_suite import PREPARED
    from suite_coverage import build_coverage
    from suite_data import load_market
    from suite_engine import ExecutionData, run_candidate
    from suite_period import select_period, slice_coverage

    if output.exists():
        raise FileExistsError(f"Use a new output folder: {output}")
    output.mkdir(parents=True)
    (output / "trades").mkdir()
    (output / "signals").mkdir()
    (output / "source").mkdir()
    started = time.perf_counter()
    print("Loading and verifying local market cache; no data or broker connection", flush=True)
    market = load_market(project, project / PREPARED)
    candidates, levels = build_candidates(market)
    execution_minutes, period = select_period(market["minute"], START, END)
    coverage = slice_coverage(build_coverage(market["minute"]), period)
    eligible_2026 = set(coverage.loc[coverage.eligible, "date"].astype(str))
    news_path = WORKSPACE / "experiments" / "us_core_macro_news_2026.csv"
    excluded_news, news_rows = news_dates(news_path)
    trading_dates = eligible_2026 - excluded_news
    windows = account_windows(coverage, 2026, accounts, sessions)
    print(f"Built {len(candidates)} candidates; {len(eligible_2026)} qualified mornings, {len(eligible_2026 & excluded_news)} news exclusions", flush=True)
    for sid, candidate in candidates.items():
        period_signals = candidate['signals'].loc[
            (candidate['signals'].index >= pd.Timestamp(START, tz='UTC'))
            & (candidate['signals'].index < pd.Timestamp(END, tz='UTC'))
        ]
        period_signals.to_csv(output / "signals" / f"{sid}.csv", index_label="prospective_fill_time")
        print(f"{sid}: {len(period_signals)} raw 2026 intents", flush=True)

    data = ExecutionData(execution_minutes)
    distinct: dict[str, dict] = {}
    distinct_trades: dict[str, list[dict]] = {}
    for sid, candidate in candidates.items():
        full = isolate_candidate(candidate, {
            "start": pd.Timestamp(START, tz="UTC"), "end": pd.Timestamp(END, tz="UTC")
        })
        result = run_candidate(data, full, mode="research", commission=COMMISSION,
                               slippage=SLIPPAGE, eligible_dates=trading_dates)
        distinct[sid] = trade_metrics(result["trades"]) | {
            "max_marked_drawdown": result["max_marked_drawdown"],
            "status": result["status"],
        }
        distinct_trades[sid] = result["trades"]
        pd.DataFrame(result["trades"]).to_csv(output / "trades" / f"{sid}-distinct.csv", index=False)

    policy = CushionScalingPolicy()
    account_rows: list[dict] = []
    account_trade_rows: list[dict] = []
    for number, window in enumerate(windows, 1):
        execution = data.window(window["start"], window["end"])
        window_dates = window["eligible_dates"] - excluded_news
        for sid, source in candidates.items():
            candidate = isolate_candidate(source, window)
            result = run_candidate(
                execution, candidate, mode="protected", commission=COMMISSION,
                slippage=SLIPPAGE, eligible_dates=window_dates,
                risk_policy=policy, profit_target=TARGET,
            )
            metrics = trade_metrics(result["trades"])
            if result.get("target_reached"):
                outcome = "passed"
            elif result["breach"]:
                outcome = "hard_breach"
            elif result["permanently_disabled"]:
                outcome = "floor_halt"
            else:
                outcome = "unfinished"
            experiment_id = f"2026-{sid}-{number:03d}"
            account_trade_rows.extend({
                "experiment_id": experiment_id, "strategy": sid,
                "account": number, **trade,
            } for trade in result["trades"])
            account_rows.append({
                "experiment_id": experiment_id,
                "strategy": sid,
                "name": STRATEGY_NAMES[sid],
                "account": number,
                "first_morning": window["first_morning"],
                "last_morning": window["last_morning"],
                "planned_sessions": sessions,
                "tradable_nonnews_sessions": len(window_dates),
                "outcome": outcome,
                "status": result["status"],
                **metrics,
                "final_equity": result["final_equity"],
                "max_marked_drawdown": result["max_marked_drawdown"],
                "loss_threshold": result["loss_threshold"],
                "target_reached_time": result.get("target_reached_time"),
                "stop_time": result["stop_time"],
                "skipped_risk": result["diagnostics"].get("skipped_risk", 0),
                "entry_signals": result["diagnostics"].get("entry_signals", 0),
                "error": result["error"],
            })
        if number % 10 == 0:
            print(f"Completed {number}/{len(windows)} staggered account starts", flush=True)

    summary = summarize_accounts(account_rows, distinct)
    metadata = {
        "protocol": "key-level-100-accounts-2026-v1",
        "period": period,
        "accounts_per_strategy": accounts,
        "followup_qualified_mornings": sessions,
        "eligible_mornings": len(eligible_2026),
        "news_dates": len(eligible_2026 & excluded_news),
        "news_calendar_sha256": sha256(news_path),
        "news_scope": sorted(news_rows.event_name.unique().tolist()),
        "target": TARGET,
        "starting_equity": 25_000.0,
        "initial_loss_floor": 24_000.0,
        "loss_floor_cap": 25_100.0,
        "costs": {"commission_per_side": COMMISSION, "slippage_points_per_side": SLIPPAGE},
        "risk_policy": policy.settings(),
        "strategy_configs": {sid: candidate["config"] for sid, candidate in candidates.items()},
        "candidate_diagnostics": {sid: candidate["diagnostics"] for sid, candidate in candidates.items()},
        "level_rows": {name: len(frame) for name, frame in levels.items()},
        "data_audit": market["audit"],
        "assumptions": [
            "The 100 distinct starts are evenly spaced and overlap; they are not independent probabilities.",
            "Every account has 60 retrospectively qualified mornings and never crosses 2026. News dates stay in the horizon but cannot enter trades.",
            "References use only completed same-contract data. Weekly levels publish Friday 18:00 New York; monthly levels publish at calendar month-end 18:00 New York.",
            "Entry is the next minute open after the completed 5-minute signal bar. Target is fixed 3R; stop-first ordering applies if stop and target touch in one minute.",
            "Hard floor accounting remains because target-versus-account-failure cannot otherwise be measured. Zero failures were not an optimization objective.",
            "Coverage qualification is retrospective and can bias outcomes. This entire 2026 sample has already been viewed and is strategy development, not validation.",
        ],
        "runtime_seconds": time.perf_counter() - started,
    }
    pd.DataFrame(account_rows).to_csv(output / "accounts.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    pd.DataFrame(account_trade_rows).to_csv(output / "account_trades.csv", index=False)
    pd.DataFrame(summary).to_csv(output / "summary.csv", index=False)
    pd.DataFrame([{**{"strategy": sid}, **metrics} for sid, metrics in distinct.items()]).to_csv(
        output / "distinct_2026_metrics.csv", index=False
    )
    pd.DataFrame([{key: value for key, value in window.items() if key != "eligible_dates"}
                  | {"eligible_dates": ";".join(sorted(window["eligible_dates"]))}
                  for window in windows]).to_csv(output / "start_windows.csv", index=False)
    news_rows.to_csv(output / "excluded_news_events.csv", index=False)
    payload = {"metadata": metadata, "summary": summary, "distinct": distinct, "accounts": account_rows}
    (output / "results.json").write_text(json.dumps(clean(payload), indent=2, allow_nan=False), encoding="utf-8")
    write_markdown(output, summary, metadata)
    write_html(output, summary)
    for source in (Path(__file__), WORKSPACE / "experiments" / "key_level_strategies_2026.py",
                   WORKSPACE / "experiments" / "test_key_level_strategies_2026.py",
                   WORKSPACE / "experiments" / "audit_key_level_output.py", news_path):
        shutil.copy2(source, output / "source" / source.name)
    print("\nPerformance board", flush=True)
    for row in summary:
        print(f"{row['strategy']}: pass {row['passes']}/100; failures {row['account_failures']}; "
              f"distinct {row['distinct_2026_trades']} trades, WR {row['distinct_2026_win_rate']}, "
              f"PF {row['distinct_2026_profit_factor']}", flush=True)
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
