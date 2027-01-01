"""Run the frozen MNQ 15-minute displacement pullback on cached 2026 data."""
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

from experiments.mnq_15m_displacement_pullback import (  # noqa: E402
    BODY_LOOKBACK,
    BODY_MULTIPLIER,
    CLOSE_EXTREME_FRACTION,
    COMMISSION_PER_CONTRACT_SIDE,
    CONFIRMATION_MINUTES,
    ENTRY_WINDOWS,
    MAX_STOP_POINTS,
    POINT_VALUE,
    QUANTITY,
    SLIPPAGE_POINTS_PER_SIDE,
    STOP_BUFFER_TICKS,
    STRATEGY_ID,
    SWING_LOOKBACK,
    TARGET_RS,
    TICK,
    available_entry_dates,
    build_signals,
    entry_session,
    performance_metrics,
    run_backtest,
)
from experiments.run_mnq_scalp_walkforward import (  # noqa: E402
    _latest_prepared,
    load_mnq_market,
)


START = "2026-01-01"
END = "2026-10-14"
DEFAULT_OUTPUT = PROJECT / "outputs" / "mnq-15m-displacement-pullback-2026-20261020-06"


def _digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _clean(value):
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clean(item) for item in value]
    if isinstance(value, tuple):
        return [_clean(item) for item in value]
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "item"):
        return _clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if pd.isna(value) if not isinstance(value, (str, bytes)) else False:
        return None
    return value


def _monthly(trades: pd.DataFrame, target_r: float) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame(columns=[
            "target_r", "month", "trades", "wins", "win_rate", "profit_factor",
            "gross_before_costs", "modeled_costs", "net_pnl",
        ])
    frame = trades.copy()
    stamps = pd.to_datetime(frame.entry_time, utc=True).dt.tz_convert("America/New_York")
    frame["month"] = stamps.dt.strftime("%Y-%m")
    rows = []
    for month, group in frame.groupby("month", sort=True):
        pnl = group.net_dollars.astype(float)
        wins = pnl[pnl > 0]
        losses = pnl[pnl < 0]
        rows.append({
            "target_r": target_r,
            "month": month,
            "trades": len(group),
            "wins": len(wins),
            "win_rate": float(pnl.gt(0).mean() * 100),
            "profit_factor": (
                float(wins.sum() / abs(losses.sum()))
                if len(losses)
                else (float("inf") if len(wins) else None)
            ),
            "gross_before_costs": float(group.gross_before_costs.sum()),
            "modeled_costs": float(
                group.commission_dollars.sum() + group.slippage_dollars.sum()
            ),
            "net_pnl": float(pnl.sum()),
        })
    return pd.DataFrame(rows)


def _breakdown(trades: pd.DataFrame, target_r: float, column: str) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame(columns=[
            "target_r", column, "trades", "win_rate", "profit_factor", "net_pnl"
        ])
    rows = []
    for key, group in trades.groupby(column, sort=True):
        pnl = group.net_dollars.astype(float)
        wins = pnl[pnl > 0]
        losses = pnl[pnl < 0]
        rows.append({
            "target_r": target_r,
            column: key,
            "trades": len(group),
            "win_rate": float(pnl.gt(0).mean() * 100),
            "profit_factor": (
                float(wins.sum() / abs(losses.sum()))
                if len(losses)
                else (float("inf") if len(wins) else None)
            ),
            "net_pnl": float(pnl.sum()),
        })
    return pd.DataFrame(rows)


def _audit(
    signals: pd.DataFrame, results: dict[float, dict], available_dates: set[str]
) -> dict:
    checks: list[dict] = []

    def check(name: str, passed: bool, detail: str) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    if signals.empty:
        check(
            "empty_signal_set_is_reportable",
            True,
            "No signals were generated; zero is a valid research outcome",
        )
    else:
        fill = pd.to_datetime(signals.prospective_fill_time, utc=True)
        confirmation = pd.to_datetime(signals.confirmation_bar_open, utc=True)
        retest = pd.to_datetime(signals.retest_bar_open, utc=True)
        displacement = pd.to_datetime(signals.displacement_available_at, utc=True)
        check(
            "causal_timing",
            bool((
                (displacement <= retest)
                & (retest < confirmation)
                & (confirmation < fill)
            ).all()),
            "Displacement, retest, confirmation and fill are strictly causal",
        )
        check(
            "next_open_delay",
            bool((fill - confirmation).eq(pd.Timedelta(minutes=1)).all()),
            "Every signal waits for the next one-minute open",
        )
        check(
            "entry_windows",
            all(entry_session(stamp) is not None for stamp in fill),
            "Every prospective fill is inside London or New York",
        )
        check(
            "unique_fill_times",
            not fill.duplicated().any(),
            "Only one signal is retained at a given fill time",
        )
    for target_r, result in results.items():
        trades = result["trades"]
        diagnostics = result["diagnostics"]
        prefix = f"{target_r:g}R"
        check(f"{prefix}_completed", result["error"] is None, str(result["error"]))
        accounted = sum(int(diagnostics[key]) for key in (
            "missing_entry_minute", "position_busy", "invalid_entry",
            "invalid_stop_width", "filled",
        ))
        check(
            f"{prefix}_signal_reconciliation",
            accounted == int(diagnostics["signals"]),
            f"{accounted} terminal signal outcomes for {diagnostics['signals']} signals",
        )
        check(
            f"{prefix}_fill_reconciliation",
            int(diagnostics["filled"]) == len(trades),
            f"{diagnostics['filled']} fills and {len(trades)} completed trades",
        )
        if trades.empty:
            check(
                f"{prefix}_empty_trade_set_is_reportable",
                True,
                "No signals survived execution validation; zero is a valid outcome",
            )
            continue
        check(
            f"{prefix}_fixed_quantity",
            bool(trades.quantity.eq(QUANTITY).all()),
            f"All trades use {QUANTITY} contracts",
        )
        expected_commission = 2 * COMMISSION_PER_CONTRACT_SIDE * QUANTITY
        expected_slippage = 2 * SLIPPAGE_POINTS_PER_SIDE * POINT_VALUE * QUANTITY
        check(
            f"{prefix}_commission",
            bool(trades.commission_dollars.eq(expected_commission).all()),
            f"Expected ${expected_commission:.2f} commission per round trip",
        )
        check(
            f"{prefix}_slippage",
            bool(trades.slippage_dollars.eq(expected_slippage).all()),
            f"Expected ${expected_slippage:.2f} slippage per round trip",
        )
        check(
            f"{prefix}_stop_cap",
            bool(trades.initial_r_points.le(MAX_STOP_POINTS).all()),
            f"All fill-adjusted stops are at most {MAX_STOP_POINTS:g} points",
        )
        entries = pd.to_datetime(trades.entry_time, utc=True)
        exits = pd.to_datetime(trades.exit_time, utc=True)
        nonoverlap = bool((entries.iloc[1:].reset_index(drop=True) > exits.iloc[:-1].reset_index(drop=True)).all())
        check(
            f"{prefix}_nonoverlap",
            nonoverlap,
            "Each entry occurs after the prior position exited",
        )
        reconciliation = (
            trades.gross_before_costs
            - trades.commission_dollars
            - trades.slippage_dollars
            - trades.net_dollars
        ).abs()
        check(
            f"{prefix}_cost_reconciliation",
            bool(reconciliation.le(1e-8).all()),
            "Before-cost P/L minus commission and slippage equals net P/L",
        )
    check(
        "available_dates",
        len(available_dates) > 0,
        f"{len(available_dates)} dates contain eligible session minutes",
    )
    passed = sum(int(item["passed"]) for item in checks)
    return {
        "status": "PASS" if passed == len(checks) else "FAIL",
        "checks_passed": passed,
        "checks_total": len(checks),
        "checks": checks,
    }


def _format_number(value, digits: int = 2) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    return f"{value:,.{digits}f}"


def _report(
    performance: pd.DataFrame,
    monthly: pd.DataFrame,
    diagnostics: dict,
    execution_diagnostics: dict,
    audit: dict,
    available_days: int,
) -> str:
    lines = [
        "# MNQ 15-minute displacement pullback — 2026 construction test",
        "",
        "This is a mechanical test of the proposed 15-minute order-block idea on an already-viewed "
        "2026 period. It is development evidence, not independent validation.",
        "",
        "## Frozen rules",
        "",
        f"- Displacement body: at least {BODY_MULTIPLIER:g}× the prior-{BODY_LOOKBACK} mean body.",
        f"- Structure break: prior-{SWING_LOOKBACK} completed 15-minute high/low.",
        f"- Displacement close: outer {(1 - CLOSE_EXTREME_FRACTION) * 100:.0f}% of its range.",
        "- Zone: the immediately preceding opposite-colour 15-minute candle.",
        "- Entry: first zone retest, close back beyond the near edge, then a one-minute rejection-candle break "
        f"within {CONFIRMATION_MINUTES} completed minutes; fill at the next minute open.",
        "- Zone lifetime: the current 18:00 New York futures session only; an untouched zone expires at the next boundary.",
        "- Direction: latest eligible completed 1-hour close versus EMA20 plus current futures-session VWAP.",
        "- Sessions: London 08:00–10:59 local and New York 07:00–13:59 local.",
        f"- Risk: stop {STOP_BUFFER_TICKS} ticks beyond the zone/retest extreme; skip above "
        f"{MAX_STOP_POINTS:g} points; fixed {QUANTITY} MNQ contracts.",
        "- Exit: separate fixed 2R and 3R tests, or forced flat at 16:45 New York.",
        "- Routing: one open position at a time; a signal arriving while exposed is skipped.",
        "- Costs: $0.50 commission and 0.25 MNQ point of slippage per contract per side; "
        "$6 modeled round trip for three contracts.",
        "- No account breach/pass rule, daily stop, trailing stop, scaling, or news filter.",
        "",
        "## Performance board",
        "",
        "| Target | Trades | Trades/day | Active days | Win rate | PF | Before costs | Costs | Net | Avg/trade | Closed DD | EOD DD | Marked DD | Losing streak |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in performance.to_dict("records"):
        lines.append(
            f"| {row['target_r']:g}R | {int(row['trades'])} | "
            f"{_format_number(row['trades_per_available_day'])} | {int(row['active_trade_days'])}/{available_days} | "
            f"{_format_number(row['win_rate'], 1)}% | {_format_number(row['profit_factor'], 3)} | "
            f"${_format_number(row['gross_before_costs'])} | ${_format_number(row['modeled_costs'])} | "
            f"${_format_number(row['net_pnl'])} | ${_format_number(row['average_trade'])} | "
            f"${_format_number(row['closed_trade_max_drawdown'])} | ${_format_number(row['eod_max_drawdown'])} | "
            f"${_format_number(row['marked_max_drawdown'])} | {int(row['max_consecutive_losses'])} |"
        )
    lines += [
        "",
        "## Monthly results",
        "",
        "| Target | Month | Trades | Win rate | PF | Before costs | Costs | Net |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in monthly.to_dict("records"):
        lines.append(
            f"| {row['target_r']:g}R | {row['month']} | {int(row['trades'])} | "
            f"{_format_number(row['win_rate'], 1)}% | {_format_number(row['profit_factor'], 3)} | "
            f"${_format_number(row['gross_before_costs'])} | ${_format_number(row['modeled_costs'])} | "
            f"${_format_number(row['net_pnl'])} |"
        )
    lines += [
        "",
        "## Signal funnel",
        "",
    ]
    for key, value in diagnostics.items():
        lines.append(f"- {key.replace('_', ' ').capitalize()}: {value:,}" if isinstance(value, int) else f"- {key}: {value}")
    lines += ["", "## Execution funnel", ""]
    for variant, values in execution_diagnostics.items():
        lines.append(f"### {variant}")
        lines.append("")
        for key, value in values.items():
            lines.append(
                f"- {key.replace('_', ' ').capitalize()}: {value:,}"
                if isinstance(value, int) else f"- {key}: {value}"
            )
        lines.append("")
    lines += [
        "",
        "## Integrity and limits",
        "",
        f"- Output audit: {audit['status']} ({audit['checks_passed']}/{audit['checks_total']} checks).",
        "- Cached coverage ends at 2026-10-14 00:00 UTC, so this is January through October 13, not a full year.",
        "- Prepared 15-minute/hourly values are used only at their `available_at` timestamps.",
        "- Contract rolls reset zones and prevent positions from crossing instrument IDs.",
        "- Same-minute stop/target collisions choose the stop; gaps through stops fill at the worse open.",
        "- Marked drawdown observes favorable then adverse movement on ordinary and stop-only bars; target bars observe adverse movement before the target, while same-bar collisions and stop gaps use the immediate stop-first exit.",
        "- OHLCV data cannot measure queue position, bid/ask spread changes, or true order-flow imbalance.",
        "- The provider-quality calendar was inherited from dataset-level GLBX metadata and is not MNQ-specific proof.",
        "",
    ]
    return "\n".join(lines)


def run(project: Path, output: Path, prepared: Path | None = None) -> Path:
    project = project.resolve()
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    prepared = _latest_prepared(project) if prepared is None else prepared.resolve()
    started = time.perf_counter()
    print("Loading audited local MNQ cache; no provider or broker call", flush=True)
    market = load_mnq_market(project, prepared)
    print("Building frozen 15-minute displacement and first-retest signals", flush=True)
    signals, signal_diagnostics = build_signals(
        market["minute"], market["15m"], market["1h"], START, END
    )
    dates = available_entry_dates(market["minute"], START, END)
    print(f"Frozen signals before P/L: {len(signals):,}", flush=True)

    results: dict[float, dict] = {}
    performance_rows = []
    execution_diagnostics = {}
    monthly_frames = []
    session_frames = []
    direction_frames = []
    all_trades = []
    for target_r in TARGET_RS:
        result = run_backtest(
            market["minute"], signals, START, END, target_r, quantity=QUANTITY
        )
        if result["error"] is not None:
            raise RuntimeError(f"{target_r:g}R execution failed: {result['error']}")
        results[target_r] = result
        execution_diagnostics[f"{target_r:g}R"] = result["diagnostics"]
        metrics = performance_metrics(result, len(dates))
        metrics["target_r"] = target_r
        performance_rows.append(metrics)
        trades = result["trades"].copy()
        trades["target_variant"] = f"{target_r:g}R"
        all_trades.append(trades)
        monthly_frames.append(_monthly(trades, target_r))
        session_frames.append(_breakdown(trades, target_r, "entry_session"))
        direction_frames.append(_breakdown(trades, target_r, "direction"))

    performance = pd.DataFrame(performance_rows)
    monthly = pd.concat(monthly_frames, ignore_index=True)
    session_breakdown = pd.concat(session_frames, ignore_index=True)
    direction_breakdown = pd.concat(direction_frames, ignore_index=True)
    trades = pd.concat(all_trades, ignore_index=True)
    audit = _audit(signals, results, dates)
    if audit["status"] != "PASS":
        failed = [item for item in audit["checks"] if not item["passed"]]
        raise RuntimeError(f"Output audit failed: {failed}")

    output.mkdir(parents=True)
    (output / "source").mkdir()
    signals.to_csv(output / "signals.csv", index=False)
    trades.to_csv(output / "trades.csv", index=False)
    performance.to_csv(output / "performance.csv", index=False)
    monthly.to_csv(output / "monthly.csv", index=False)
    session_breakdown.to_csv(output / "session_breakdown.csv", index=False)
    direction_breakdown.to_csv(output / "direction_breakdown.csv", index=False)
    (output / "audit.json").write_text(
        json.dumps(_clean(audit), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    payload = {
        "metadata": {
            "protocol": "mnq-15m-displacement-pullback-2026-v1",
            "strategy_id": STRATEGY_ID,
            "start_inclusive": START,
            "end_exclusive": END,
            "data_end_warning": "Price cache ends 2026-10-14 00:00 UTC",
            "research_status": "2026 construction test; already-viewed data; not validation",
            "instrument": "MNQ",
            "quantity": QUANTITY,
            "point_value": POINT_VALUE,
            "tick": TICK,
            "commission_per_contract_side": COMMISSION_PER_CONTRACT_SIDE,
            "slippage_points_per_side": SLIPPAGE_POINTS_PER_SIDE,
            "modeled_round_trip_cost": 2 * QUANTITY * (
                COMMISSION_PER_CONTRACT_SIDE + SLIPPAGE_POINTS_PER_SIDE * POINT_VALUE
            ),
            "account_safeguards": False,
            "news_filter": False,
            "adaptive_sizing": False,
            "trailing_stop": False,
            "prepared_data": str(prepared),
            "available_entry_dates": len(dates),
            "runtime_seconds": time.perf_counter() - started,
        },
        "rules": {
            "body_lookback": BODY_LOOKBACK,
            "body_multiplier": BODY_MULTIPLIER,
            "swing_lookback": SWING_LOOKBACK,
            "close_extreme_fraction": CLOSE_EXTREME_FRACTION,
            "confirmation_minutes": CONFIRMATION_MINUTES,
            "stop_buffer_ticks": STOP_BUFFER_TICKS,
            "max_stop_points": MAX_STOP_POINTS,
            "target_rs": TARGET_RS,
            "entry_windows": ENTRY_WINDOWS,
            "zone_lifetime": "same 18:00 America/New_York futures session",
            "position_limit": 1,
            "cutoff": "16:45 America/New_York",
        },
        "market_audit": market["audit"],
        "signal_diagnostics": signal_diagnostics,
        "execution_diagnostics": execution_diagnostics,
        "performance": performance.to_dict("records"),
        "monthly": monthly.to_dict("records"),
        "session_breakdown": session_breakdown.to_dict("records"),
        "direction_breakdown": direction_breakdown.to_dict("records"),
        "output_audit": audit,
    }
    (output / "results.json").write_text(
        json.dumps(_clean(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (output / "RESULTS.md").write_text(
        _report(
            performance,
            monthly,
            signal_diagnostics,
            execution_diagnostics,
            audit,
            len(dates),
        ),
        encoding="utf-8",
    )

    sources = [
        Path(__file__),
        project / "experiments" / "mnq_15m_displacement_pullback.py",
        project / "experiments" / "test_mnq_15m_displacement_pullback.py",
        project / "experiments" / "run_mnq_scalp_walkforward.py",
        project / "suite_data.py",
    ]
    for source in sources:
        if source.is_file():
            shutil.copy2(source, output / "source" / source.name)
    hashes = {
        source.name: _digest(source)
        for source in (output / "source").iterdir()
        if source.is_file()
    }
    (output / "source_hashes.json").write_text(
        json.dumps(hashes, indent=2) + "\n", encoding="utf-8"
    )
    print(performance.to_string(index=False), flush=True)
    print(monthly.to_string(index=False), flush=True)
    print(f"AUDIT {audit['status']} {audit['checks_passed']}/{audit['checks_total']}", flush=True)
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
