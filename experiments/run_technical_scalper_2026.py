"""Run the frozen frequent technical MGC scalper on 2026 development data."""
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
DEFAULT_OUTPUT = PROJECT / "outputs" / "mgc-frequent-technical-scalper-2026"
START = "2026-01-01"
END = "2026-10-14"
COMMISSION = 1.0
SLIPPAGE = .1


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


def _eod_drawdown(trades: list[dict]) -> float:
    if not trades:
        return 0.0
    frame = pd.DataFrame(trades)
    daily = frame.groupby("ny_session", sort=True).net_dollars.sum()
    equity = 25_000.0 + daily.cumsum()
    peak = equity.cummax().clip(lower=25_000.0)
    return float((peak - equity).max())


def _metrics(trades: list[dict], marked_drawdown: float = 0.0) -> dict:
    if not trades:
        return {
            "trades": 0, "wins": 0, "losses": 0, "win_rate": None,
            "net_pnl": 0.0, "gross_profit": 0.0, "gross_loss": 0.0,
            "profit_factor": None, "average_trade": None,
            "average_winner": None, "average_loser": None,
            "payoff_ratio": None, "expectancy_r": None,
            "max_eod_drawdown": 0.0, "max_marked_drawdown": marked_drawdown,
            "commissions": 0.0, "slippage_dollars": 0.0,
            "longest_losing_streak": 0,
        }
    frame = pd.DataFrame(trades)
    pnl = frame.net_dollars.astype(float)
    winners, losers = pnl[pnl > 0], pnl[pnl < 0]
    gross_profit, gross_loss = float(winners.sum()), float(losers.sum())
    avg_win = float(winners.mean()) if len(winners) else None
    avg_loss = float(losers.mean()) if len(losers) else None
    streak = longest = 0
    for value in pnl:
        streak = streak + 1 if value < 0 else 0
        longest = max(longest, streak)
    return {
        "trades": len(frame), "wins": len(winners), "losses": len(losers),
        "win_rate": float(len(winners) / len(frame) * 100),
        "net_pnl": float(pnl.sum()), "gross_profit": gross_profit,
        "gross_loss": gross_loss,
        "profit_factor": (
            gross_profit / abs(gross_loss) if gross_loss < 0
            else (float("inf") if gross_profit > 0 else None)
        ),
        "average_trade": float(pnl.mean()), "average_winner": avg_win,
        "average_loser": avg_loss,
        "payoff_ratio": (
            avg_win / abs(avg_loss) if avg_win is not None and avg_loss not in (None, 0)
            else None
        ),
        "expectancy_r": float(frame.r_multiple.mean()),
        "max_eod_drawdown": _eod_drawdown(trades),
        "max_marked_drawdown": float(marked_drawdown),
        "commissions": float(frame.commission_dollars.sum()),
        "slippage_dollars": float(frame.slippage_dollars.sum()),
        "longest_losing_streak": longest,
    }


def _breakdown(trades: list[dict], field: str) -> list[dict]:
    if not trades:
        return []
    frame = pd.DataFrame(trades)
    return [
        {"group": str(key), **_metrics(group.to_dict("records"))}
        for key, group in frame.groupby(field, sort=True)
    ]


def _monthly(trades: list[dict]) -> list[dict]:
    frame = pd.DataFrame(trades)
    if not frame.empty:
        frame["month"] = pd.to_datetime(frame.entry_time, utc=True).dt.strftime("%Y-%m")
    rows = []
    for month in pd.period_range(START, pd.Timestamp(END) - pd.Timedelta(days=1), freq="M"):
        records = (
            frame.loc[frame.month.eq(str(month))].drop(columns="month").to_dict("records")
            if not frame.empty else []
        )
        rows.append({"month": str(month), **_metrics(records)})
    return rows


def _fmt(value, kind: str) -> str:
    if value is None:
        return "—"
    if kind == "percent":
        return f"{value:.1f}%"
    if kind == "money":
        return f"${value:,.0f}"
    if kind == "decimal":
        return f"{value:.2f}"
    return str(value)


def _write_report(output: Path, payload: dict) -> None:
    m = payload["performance"]
    f = payload["frequency"]
    lines = [
        "# Frequent technical MGC scalper — 2026 development test", "",
        "One contract, no account loss floor, no daily stop, and no adaptive sizing. "
        "The completed 5-minute EMA trend supplies direction; a completed 1-minute "
        "EMA20 pullback, VWAP alignment, and continuation break supplies the trigger. "
        "Entries use the next observed minute open in London or New York.", "",
        "## Result", "",
        "| Signals | Trades | Trades/eligible day | Win rate | PF | Net P/L | Avg/trade | EOD DD | Marked DD |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| {f['signals']} | {m['trades']} | {f['trades_per_eligible_day']:.2f} | "
        f"{_fmt(m['win_rate'], 'percent')} | {_fmt(m['profit_factor'], 'decimal')} | "
        f"{_fmt(m['net_pnl'], 'money')} | {_fmt(m['average_trade'], 'money')} | "
        f"{_fmt(m['max_eod_drawdown'], 'money')} | {_fmt(m['max_marked_drawdown'], 'money')} |", "",
        f"The engine filled {f['fill_rate_percent']:.1f}% of frozen signals. Most "
        f"unfilled signals occurred while the prior scalp was still open "
        f"({f['position_busy']} signals).", "",
        "## Monthly", "",
        "| Month | Trades | Win rate | PF | Net P/L | Avg/trade | EOD DD |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["monthly"]:
        lines.append(
            f"| {row['month']} | {row['trades']} | {_fmt(row['win_rate'], 'percent')} | "
            f"{_fmt(row['profit_factor'], 'decimal')} | {_fmt(row['net_pnl'], 'money')} | "
            f"{_fmt(row['average_trade'], 'money')} | {_fmt(row['max_eod_drawdown'], 'money')} |"
        )
    lines += [
        "", "## Interpretation", "",
        "This period has already been used repeatedly in project research. It is "
        "development data, not an untouched validation sample. The rule was frozen "
        "after signal counting and before this P/L run; no parameter was changed from "
        "the result. Costs are $1 commission and 0.1 point slippage per side.", "",
        "The data-quality eligibility gate is retrospective. It prevents execution "
        "through known incomplete windows, but it can bias results and is not a live "
        "trading signal. No news-day filter is applied.",
    ]
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(project: Path, output: Path) -> Path:
    project, output = project.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    (output / "source").mkdir()
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))

    from experiments.technical_scalper_strategy_2026 import build_candidate
    from run_strategy_suite import PREPARED
    from suite_coverage import build_coverage
    from suite_data import load_market
    from suite_engine import ExecutionData, run_candidate
    from suite_period import select_period, slice_coverage

    started = time.perf_counter()
    print("Loading verified local cache; no data request or broker connection", flush=True)
    market = load_market(project, project / PREPARED)
    execution, period = select_period(market["minute"], START, END)
    coverage = slice_coverage(build_coverage(market["minute"]), period)
    eligible_dates = set(coverage.loc[coverage.eligible, "date"].astype(str))
    candidate = build_candidate(execution, market["5m"])
    signals = candidate["signals"]
    print(f"Frozen signals before P/L: {len(signals)}", flush=True)
    signals.to_csv(output / "signals.csv", index_label="prospective_fill_time")
    coverage.to_csv(output / "coverage.csv", index=False)

    result = run_candidate(
        ExecutionData(execution), candidate, mode="research",
        commission=COMMISSION, slippage=SLIPPAGE,
        eligible_dates=eligible_dates,
    )
    if result["status"] != "completed" or result["error"] is not None:
        raise RuntimeError(f"Execution did not complete: {result['status']} {result['error']}")
    trades = result["trades"]
    pd.DataFrame(trades).to_csv(output / "trades.csv", index=False)
    monthly = _monthly(trades)
    pd.DataFrame(monthly).to_csv(output / "monthly.csv", index=False)
    performance = _metrics(trades, result["max_marked_drawdown"])
    diagnostics = result["diagnostics"]
    frequency = {
        "signals": len(signals), "executed_trades": len(trades),
        "eligible_dates": len(eligible_dates),
        "trades_per_eligible_day": len(trades) / len(eligible_dates),
        "active_trade_dates": len({trade["ny_session"] for trade in trades}),
        "trades_per_active_day": (
            len(trades) / len({trade["ny_session"] for trade in trades}) if trades else 0.0
        ),
        "fill_rate_percent": len(trades) / len(signals) * 100 if len(signals) else 0.0,
        "position_busy": int(diagnostics.get("position_busy", 0)),
        "coverage_rejected": int(diagnostics.get("rejected_data_signals", 0)),
        "invalid_initial_stop": int(diagnostics.get("invalid_initial_stop", 0)),
    }
    payload = {
        "metadata": {
            "protocol": "frequent-technical-scalper-2026-v1",
            "period": period, "costs": {
                "commission_per_contract_per_side": COMMISSION,
                "slippage_points_per_side": SLIPPAGE,
            },
            "contracts": 1, "account_safeguards": False,
            "adaptive_scaling": False, "news_filter": False,
            "eligible_dates": len(eligible_dates),
            "runtime_seconds": time.perf_counter() - started,
            "development_warning": (
                "2026 has already been inspected in prior project research; this is not a fresh holdout"
            ),
        },
        "strategy": candidate["config"],
        "signal_diagnostics": candidate["diagnostics"],
        "engine_diagnostics": diagnostics,
        "frequency": frequency, "performance": performance,
        "monthly": monthly,
        "breakdowns": {
            "session": _breakdown(trades, "session"),
            "direction": _breakdown(trades, "direction"),
        },
    }
    (output / "results.json").write_text(
        json.dumps(_clean(payload), indent=2, allow_nan=False), encoding="utf-8"
    )
    _write_report(output, payload)

    sources = [
        Path(__file__),
        project / "experiments" / "technical_scalper_strategy_2026.py",
        project / "experiments" / "test_technical_scalper_strategy_2026.py",
        project / "experiments" / "audit_technical_scalper_output.py",
        project / "suite_engine.py",
    ]
    for source in sources:
        if source.is_file():
            shutil.copy2(source, output / "source" / source.name)
    hashes = {
        path.name: _digest(path) for path in (output / "source").iterdir()
        if path.is_file()
    }
    (output / "source_hashes.json").write_text(
        json.dumps(hashes, indent=2), encoding="utf-8"
    )
    print(json.dumps(_clean({"frequency": frequency, "performance": performance}), indent=2))
    print(f"REPORT {output / 'RESULTS.md'}", flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.project, args.output)


if __name__ == "__main__":
    main()
