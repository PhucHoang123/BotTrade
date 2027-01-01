"""Run the exact 2026 MNQ MACD/volume scalp hypothesis from cached data only."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from experiments.mnq_macd_volume_scalp import (  # noqa: E402
    BREAKEVEN_TRIGGER_TICKS,
    COMMISSION_PER_SIDE,
    IMMEDIATE_CONSERVATIVE,
    IMMEDIATE_FAVORABLE,
    NY,
    POINT_VALUE,
    POLICIES,
    PRIMARY_POLICY,
    SESSION_CLOSE_MINUTE,
    SESSION_OPEN_MINUTE,
    SLIPPAGE_SCENARIOS,
    STOP_TICKS,
    TARGET_TICKS,
    TICK_SIZE,
    VOLUME_MULTIPLIER,
    build_signals,
    eligible_cash_dates,
    monthly_summaries,
    route_signals,
    summarize_trades,
)
from suite_data import _read_minute  # noqa: E402


START = "2026-01-01"
END = "2026-10-14"
REPORTING_PERIODS = {
    "jan_sep_complete": ("2026-01-01", "2026-10-01"),
    "oct_1_13_monitor": ("2026-10-01", END),
    "ytd_through_oct13": (START, END),
}
DEFAULT_OUTPUT = PROJECT / "outputs" / "mnq-macd-volume-scalp-20261021-01"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if hasattr(value, "item"):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def load_minute(project: Path) -> tuple[pd.DataFrame, dict]:
    minute_path = (
        project / "data" / "databento" / "MNQ_mtf_20211014_20261014"
        / "ohlcv-1m" / "candles.csv"
    )
    quality_path = (
        project / "data" / "databento" / "MGC_v_0_20211014_20261014"
        / "dataset_conditions.json"
    )
    if not minute_path.exists() or not quality_path.exists():
        raise FileNotFoundError("Required cached MNQ minute data or quality metadata is missing")
    minute = _read_minute(minute_path)
    conditions = json.loads(quality_path.read_text(encoding="utf-8-sig"))
    flagged_dates = {
        str(item["date"])[:10]
        for item in conditions
        if item.get("condition") != "available"
    }
    minute["provider_quality_flagged"] = minute.index.strftime("%Y-%m-%d").isin(flagged_dates)
    minute["eligible"] = ~minute.provider_quality_flagged
    return minute, {
        "minute_file": str(minute_path.resolve()),
        "minute_sha256": digest(minute_path),
        "minute_rows": int(len(minute)),
        "minute_first": minute.index[0].isoformat(),
        "minute_last": minute.index[-1].isoformat(),
        "provider_flagged_rows": int(minute.provider_quality_flagged.sum()),
        "quality_file": str(quality_path.resolve()),
        "quality_sha256": digest(quality_path),
        "quality_scope": "Existing GLBX dataset-wide metadata; not MNQ-specific confirmation",
    }


def _fmt(value, kind="number") -> str:
    if value is None or pd.isna(value):
        return "N/A"
    if kind == "money":
        return f"${value:,.2f}"
    if kind == "percent":
        return f"{value:.2f}%"
    if math.isinf(float(value)):
        return "inf"
    return f"{value:.3f}"


def write_report(output: Path, summary: pd.DataFrame, monthly: pd.DataFrame, diagnostics: dict) -> None:
    primary = summary.loc[summary.policy.eq(PRIMARY_POLICY)].copy()
    lines = [
        "# MNQ MACD-volume scalp — exact 2026 retrospective", "",
        "This is a fixed-rule hypothesis test on already-viewed 2026 data. It is not a live-trading "
        "recommendation and does not establish a future edge.", "",
        "## Frozen rules", "",
        "- Separate 1-minute and 5-minute signal variants.",
        "- MACD uses pandas ewm(span, adjust=False, min_periods=span): recursive first-observation EMA seeding, "
        "with values withheld through each warm-up. The signal line uses the same convention after 9 finite MACD values.",
        "- Completed signal-bar volume must be at least 1.5x its current-inclusive SMA20.",
        "- Continuous eligible same-contract indicators; no daily/session reset.",
        "- Signal bar and next same-timeframe open fill are inside 09:30-16:00 America/New_York.",
        "- A date is admitted only if all 391 minute opens from 09:30 through 16:00 are eligible and same-contract.",
        "- One MNQ contract and one open position; signals while busy are discarded, not queued.",
        "- Bracket from actual entry fill: +6 ticks target, -4 ticks initial stop, +3 ticks BE trigger.",
        "- Primary BE activation begins on the minute after its trigger is observed.",
        "- Stop wins any same-minute stop/target collision. Unresolved positions flatten at the 16:00 ET open.",
        "- $0.50 commission per side. Explicit adverse slippage is applied at entry and exit, including target exits.",
        "- Cost boards use 0.25/0.50/1.00 point slippage per side: nominal $2/$3/$5 round trip including commission.",
        "", "## Primary result", "",
        "Jan-Sep is the complete-period board, Oct 1-13 is a partial monitor, and YTD is supplied for reconciliation. "
        "Win rate counts only trades with positive net P/L after the named execution costs.", "",
        "| Period | Timeframe | Cost model | Trades | Trades/day | Active days | Win rate | PF | Reference gross | Modeled costs | Net | Closed DD | Marked DD | Targets | Stops | BE | 16:00 flats |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in primary.itertuples():
        lines.append(
            f"| {row.period} | {row.timeframe} | {row.cost_scenario} | {row.trades} | {row.trades_per_eligible_day:.3f} | "
            f"{row.active_days}/{row.eligible_days} | {_fmt(row.win_rate, 'percent')} | {_fmt(row.profit_factor)} | "
            f"{_fmt(row.reference_gross_pnl, 'money')} | {_fmt(row.modeled_costs, 'money')} | "
            f"{_fmt(row.net_pnl, 'money')} | {_fmt(row.closed_max_drawdown, 'money')} | "
            f"{_fmt(row.conservative_marked_drawdown, 'money')} | {row.target_exits} | "
            f"{row.initial_stop_exits} | {row.breakeven_exits} | {row.session_flat_exits} |"
        )
    lines += [
        "", "Reference gross measures the move from the unadjusted next-bar open to the exit order reference. "
        "Modeled costs reconcile reference gross to net and therefore include both adverse fills and commissions.",
        "", "## Month-by-month primary result", "",
        "| Month | TF | Cost | Trades | Trades/day | Active days | Win rate | PF | Gross | Costs | Net | Closed DD |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    primary_monthly = monthly.loc[monthly.policy.eq(PRIMARY_POLICY)]
    for row in primary_monthly.itertuples():
        lines.append(
            f"| {row.month} | {row.timeframe} | {row.cost_scenario} | {row.trades} | "
            f"{row.trades_per_eligible_day:.3f} | {row.active_days}/{row.eligible_days} | "
            f"{_fmt(row.win_rate, 'percent')} | {_fmt(row.profit_factor)} | "
            f"{_fmt(row.reference_gross_pnl, 'money')} | {_fmt(row.modeled_costs, 'money')} | "
            f"{_fmt(row.net_pnl, 'money')} | {_fmt(row.closed_max_drawdown, 'money')} |"
        )
    lines += [
        "", "## YTD intrabar BE sensitivity", "",
        "Immediate-conservative and immediate-favorable results are diagnostic bounds only. They are not alternate "
        "strategies selected from 2026 outcomes.", "",
        "| Timeframe | Policy | Cost | Trades | Win rate | PF | Net | Closed DD | Ambiguous bars |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    sensitivity = summary.loc[
        summary.policy.ne(PRIMARY_POLICY) & summary.period.eq("ytd_through_oct13")
    ]
    for row in sensitivity.itertuples():
        lines.append(
            f"| {row.timeframe} | {row.policy} | {row.cost_scenario} | {row.trades} | "
            f"{_fmt(row.win_rate, 'percent')} | {_fmt(row.profit_factor)} | {_fmt(row.net_pnl, 'money')} | "
            f"{_fmt(row.closed_max_drawdown, 'money')} | {row.ambiguous_bars} |"
        )
    lines += ["", "## Signal and routing audit", ""]
    for timeframe, payload in diagnostics.items():
        lines.append(f"- {timeframe}: {json.dumps(clean(payload), sort_keys=True)}")
    lines += [
        "", "## Interpretation boundary", "",
        "All 2026 observations in this cache were already available during development. Results are retrospective, "
        "not untouched out-of-sample evidence. No account rules, breach logic, position scaling, broker connection, "
        "or live order path is part of this experiment.",
    ]
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def audit_artifact(output: Path) -> dict:
    signals = pd.read_csv(output / "signals.csv")
    trades = pd.read_csv(output / "trades.csv")
    summary = pd.read_csv(output / "summary.csv")
    monthly = pd.read_csv(output / "monthly.csv")
    payload = json.loads((output / "results.json").read_text(encoding="utf-8"))
    checks: dict[str, bool] = {}
    signals["signal_bar_open"] = pd.to_datetime(signals.signal_bar_open, utc=True)
    signals["signal_time"] = pd.to_datetime(signals.signal_time, utc=True)
    signals["source_available_at"] = pd.to_datetime(signals.source_available_at, utc=True)
    signals["prospective_fill_time"] = pd.to_datetime(signals.prospective_fill_time, utc=True)
    trades["entry_time"] = pd.to_datetime(trades.entry_time, utc=True)
    trades["exit_time"] = pd.to_datetime(trades.exit_time, utc=True)

    checks["signals_are_causal"] = bool(
        signals.source_available_at.le(signals.prospective_fill_time).all()
        and signals.signal_time.eq(signals.prospective_fill_time).all()
    )
    expected_delay = signals.timeframe.map({"1m": pd.Timedelta(minutes=1), "5m": pd.Timedelta(minutes=5)})
    checks["signal_to_fill_delay_exact"] = bool(
        expected_delay.notna().all()
        and (signals.prospective_fill_time - signals.signal_bar_open).eq(expected_delay).all()
    )
    signal_local = signals.signal_bar_open.dt.tz_convert(NY)
    fill_local = signals.prospective_fill_time.dt.tz_convert(NY)
    signal_clock = signal_local.dt.hour * 60 + signal_local.dt.minute
    fill_clock = fill_local.dt.hour * 60 + fill_local.dt.minute
    checks["signal_and_fill_in_cash_session"] = bool(
        signal_local.dt.dayofweek.lt(5).all()
        and fill_local.dt.dayofweek.lt(5).all()
        and signal_clock.ge(SESSION_OPEN_MINUTE).all()
        and signal_clock.lt(SESSION_CLOSE_MINUTE).all()
        and fill_clock.ge(SESSION_OPEN_MINUTE).all()
        and fill_clock.lt(SESSION_CLOSE_MINUTE).all()
    )
    checks["volume_threshold"] = bool(
        signals.volume.ge(VOLUME_MULTIPLIER * signals.volume_sma20 - 1e-9).all()
    )
    checks["directions_valid"] = set(signals.direction.unique()).issubset({"long", "short"})
    long_cross = (
        signals.prior_macd_line.le(signals.prior_signal_line)
        & signals.macd_line.gt(signals.signal_line)
    )
    short_cross = (
        signals.prior_macd_line.ge(signals.prior_signal_line)
        & signals.macd_line.lt(signals.signal_line)
    )
    checks["crossover_direction_exact"] = bool(
        ((signals.direction.eq("long") & long_cross)
         | (signals.direction.eq("short") & short_cross)).all()
    )
    complete_dates = set(payload["eligible_cash_dates"])
    signal_dates = set(fill_local.dt.strftime("%Y-%m-%d"))
    trade_dates = set(trades.entry_date_et.astype(str))
    checks["signals_on_complete_dates"] = signal_dates.issubset(complete_dates)
    checks["trades_on_complete_dates"] = trade_dates.issubset(complete_dates)

    side = trades.side.astype(float)
    slip = trades.slippage_points_per_side.astype(float)
    checks["entry_fill_exact"] = bool(np.isclose(
        trades.entry_fill - trades.entry_reference, side * slip
    ).all())
    checks["bracket_distances_exact"] = bool(
        np.isclose(
            (trades.target_order - trades.entry_fill) * side,
            TARGET_TICKS * TICK_SIZE,
        ).all()
        and np.isclose(
            (trades.entry_fill - trades.initial_stop_order) * side,
            STOP_TICKS * TICK_SIZE,
        ).all()
        and np.isclose(
            (trades.breakeven_trigger - trades.entry_fill) * side,
            BREAKEVEN_TRIGGER_TICKS * TICK_SIZE,
        ).all()
    )
    exit_local = trades.exit_time.dt.tz_convert(NY)
    exit_clock = exit_local.dt.hour * 60 + exit_local.dt.minute
    entry_local = trades.entry_time.dt.tz_convert(NY)
    checks["exit_times_valid"] = bool(
        trades.exit_time.ge(trades.entry_time).all()
        and exit_clock.le(SESSION_CLOSE_MINUTE).all()
        and entry_local.dt.strftime("%Y-%m-%d").eq(
            exit_local.dt.strftime("%Y-%m-%d")
        ).all()
    )
    trade_keys = set(zip(trades.timeframe, trades.signal_id))
    signal_keys = set(zip(signals.timeframe, signals.signal_id))
    checks["trades_link_to_signals"] = trade_keys.issubset(signal_keys)
    linked = trades[["timeframe", "signal_id", "entry_time"]].merge(
        signals[["timeframe", "signal_id", "prospective_fill_time"]],
        on=["timeframe", "signal_id"], how="left", validate="many_to_one",
    )
    checks["trade_entry_matches_signal_fill"] = bool(
        linked.prospective_fill_time.notna().all()
        and linked.entry_time.eq(linked.prospective_fill_time).all()
    )

    no_overlap = True
    for _, rows in trades.groupby(
        ["timeframe", "policy", "cost_scenario"], sort=False
    ):
        ordered = rows.sort_values("entry_time", kind="mergesort")
        if len(ordered) > 1:
            no_overlap &= bool(
                ordered.entry_time.iloc[1:].reset_index(drop=True).gt(
                    ordered.exit_time.iloc[:-1].reset_index(drop=True)
                ).all()
            )
    checks["one_position_no_overlap_or_equal_reentry"] = no_overlap

    checks["cost_reconciles"] = bool(
        np.isclose(
            trades.reference_gross_pnl - trades.modeled_cost_dollars,
            trades.net_pnl,
        ).all()
        and np.isclose(
            trades.fill_gross_pnl - trades.commission_dollars,
            trades.net_pnl,
        ).all()
        and np.isclose(
            trades.nominal_round_trip_cost,
            2 * trades.slippage_points_per_side * POINT_VALUE
            + 2 * COMMISSION_PER_SIDE,
        ).all()
    )
    checks["commission_is_round_trip"] = bool(
        np.isclose(trades.commission_dollars, 2 * COMMISSION_PER_SIDE).all()
    )
    checks["exit_slippage_exact"] = bool(np.isclose(
        trades.exit_fill,
        trades.exit_reference - trades.side * trades.slippage_points_per_side,
    ).all())
    target_rows = trades.exit_reason.eq("target")
    flat_rows = trades.exit_reason.eq("session_flat_1600_open")
    checks["target_has_no_gap_improvement"] = bool(np.isclose(
        trades.loc[target_rows, "exit_reference"],
        trades.loc[target_rows, "target_order"],
    ).all())
    checks["session_flat_is_1600_open"] = bool(
        (exit_clock.loc[flat_rows] == SESSION_CLOSE_MINUTE).all()
    )
    checks["summary_trade_counts_reconcile"] = True
    checks["summary_metrics_reconcile"] = True
    eligible_dates = pd.DatetimeIndex(pd.to_datetime(payload["eligible_cash_dates"]))
    metric_fields = [
        "eligible_days", "active_days", "active_day_rate", "trades",
        "trades_per_eligible_day", "net_wins", "net_losses", "net_breakeven",
        "win_rate", "target_exits", "initial_stop_exits", "breakeven_exits",
        "session_flat_exits", "ambiguous_bars", "reference_gross_pnl",
        "fill_gross_pnl", "modeled_costs", "net_pnl", "average_net_pnl",
        "profit_factor", "closed_max_drawdown", "conservative_marked_drawdown",
    ]

    def metrics_match(actual, expected: dict) -> bool:
        for field in metric_fields:
            observed = getattr(actual, field)
            wanted = expected[field]
            if wanted is None:
                if not pd.isna(observed):
                    return False
            elif isinstance(wanted, (int, float, np.integer, np.floating)):
                if not np.isclose(float(observed), float(wanted), equal_nan=True):
                    return False
            elif observed != wanted:
                return False
        return True

    for row in summary.itertuples():
        period_start, period_end = REPORTING_PERIODS[row.period]
        entry_dates = pd.to_datetime(trades.entry_date_et)
        selected = trades.loc[
            trades.timeframe.eq(row.timeframe)
            & trades.policy.eq(row.policy)
            & np.isclose(trades.slippage_points_per_side, row.slippage_points_per_side)
            & entry_dates.ge(pd.Timestamp(period_start))
            & entry_dates.lt(pd.Timestamp(period_end))
        ]
        checks["summary_trade_counts_reconcile"] &= len(selected) == int(row.trades)
        date_mask = (
            (eligible_dates >= pd.Timestamp(period_start))
            & (eligible_dates < pd.Timestamp(period_end))
        )
        expected = summarize_trades(
            selected.copy(), eligible_dates[date_mask], timeframe=row.timeframe,
            policy=row.policy, scenario=row.cost_scenario,
            slippage_points=float(row.slippage_points_per_side),
        )
        checks["summary_metrics_reconcile"] &= metrics_match(row, expected)

    checks["monthly_metrics_reconcile"] = True
    ytd_configs = summary.loc[summary.period.eq("ytd_through_oct13")]
    for config in ytd_configs.itertuples():
        timeframe = config.timeframe
        policy = config.policy
        scenario = config.cost_scenario
        slippage_points = float(config.slippage_points_per_side)
        rows = trades.loc[
            trades.timeframe.eq(timeframe)
            & trades.policy.eq(policy)
            & trades.cost_scenario.eq(scenario)
            & np.isclose(trades.slippage_points_per_side, slippage_points)
        ].copy()
        expected = monthly_summaries(
            rows.copy(), eligible_dates, timeframe=timeframe, policy=policy,
            scenario=scenario, slippage_points=slippage_points,
        )
        actual = monthly.loc[
            monthly.timeframe.eq(timeframe)
            & monthly.policy.eq(policy)
            & monthly.cost_scenario.eq(scenario)
        ].sort_values("month", kind="mergesort")
        expected = expected.sort_values("month", kind="mergesort")
        if list(actual.month) != list(expected.month):
            checks["monthly_metrics_reconcile"] = False
            continue
        for actual_row, expected_row in zip(actual.itertuples(), expected.to_dict("records")):
            checks["monthly_metrics_reconcile"] &= metrics_match(actual_row, expected_row)
    source_hashes = json.loads((output / "source_hashes.json").read_text(encoding="utf-8"))
    checks["source_hashes_match"] = all(
        digest(output / "source" / name) == expected for name, expected in source_hashes.items()
    )
    result = {
        "passed": bool(all(checks.values())),
        "checks": checks,
        "files": {
            name: {"sha256": digest(output / name), "bytes": (output / name).stat().st_size}
            for name in ("signals.csv", "trades.csv", "summary.csv", "monthly.csv", "results.json", "RESULTS.md")
        },
    }
    if not result["passed"]:
        failed = [name for name, passed in checks.items() if not passed]
        raise ValueError(f"Artifact audit failed: {failed}")
    return result


def run(project: Path, output: Path) -> Path:
    project, output = project.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    (output / "source").mkdir()
    started = time.perf_counter()
    print("Loading cached MNQ data only; no data request or broker connection", flush=True)
    minute, market_audit = load_minute(project)
    dates = eligible_cash_dates(minute, START, END)
    all_signals: list[pd.DataFrame] = []
    all_trades: list[pd.DataFrame] = []
    summaries: list[dict] = []
    monthly: list[pd.DataFrame] = []
    diagnostics: dict = {}

    for timeframe_minutes in (1, 5):
        signals, signal_audit = build_signals(minute, timeframe_minutes, START, END)
        all_signals.append(signals)
        timeframe = f"{timeframe_minutes}m"
        diagnostics[timeframe] = {"signals": signal_audit, "routes": {}}
        for policy in POLICIES:
            for scenario, slippage in SLIPPAGE_SCENARIOS.items():
                trades, route_audit = route_signals(
                    minute, signals, slippage_points=slippage, policy=policy
                )
                trades["cost_scenario"] = scenario
                all_trades.append(trades)
                diagnostics[timeframe]["routes"][f"{policy}|{scenario}"] = route_audit
                trade_dates = pd.to_datetime(trades.entry_date_et)
                for period, (period_start, period_end) in REPORTING_PERIODS.items():
                    date_mask = (
                        (dates >= pd.Timestamp(period_start))
                        & (dates < pd.Timestamp(period_end))
                    )
                    trade_mask = (
                        trade_dates.ge(pd.Timestamp(period_start))
                        & trade_dates.lt(pd.Timestamp(period_end))
                    )
                    period_summary = summarize_trades(
                        trades.loc[trade_mask].copy(), dates[date_mask],
                        timeframe=timeframe, policy=policy,
                        scenario=scenario, slippage_points=slippage,
                    )
                    period_summary["period"] = period
                    summaries.append(period_summary)
                monthly.append(monthly_summaries(
                    trades, dates, timeframe=timeframe, policy=policy,
                    scenario=scenario, slippage_points=slippage,
                ))

    signal_frame = pd.concat(all_signals, ignore_index=True)
    trade_frame = pd.concat(all_trades, ignore_index=True)
    summary_frame = pd.DataFrame(summaries)
    monthly_frame = pd.concat(monthly, ignore_index=True)
    signal_frame.to_csv(output / "signals.csv", index=False)
    trade_frame.to_csv(output / "trades.csv", index=False)
    summary_frame.to_csv(output / "summary.csv", index=False)
    monthly_frame.to_csv(output / "monthly.csv", index=False)

    sources = [
        Path(__file__),
        project / "experiments" / "mnq_macd_volume_scalp.py",
        project / "suite_data.py",
    ]
    for source in sources:
        shutil.copy2(source, output / "source" / source.name)
    source_hashes = {path.name: digest(path) for path in (output / "source").iterdir()}
    (output / "source_hashes.json").write_text(
        json.dumps(source_hashes, indent=2), encoding="utf-8"
    )
    payload = {
        "metadata": {
            "protocol": "MNQ_MACD_VOLUME_SCALP_2026_V1",
            "research_status": "retrospective already-viewed 2026 hypothesis test",
            "start_inclusive": START,
            "end_exclusive": END,
            "timezone": NY,
            "session": "09:30<=signal/fill<16:00; unresolved flatten at 16:00 open",
            "contracts": 1,
            "point_value": POINT_VALUE,
            "tick_size": TICK_SIZE,
            "commission_per_contract_side": COMMISSION_PER_SIDE,
            "slippage_scenarios": SLIPPAGE_SCENARIOS,
            "reporting_periods": REPORTING_PERIODS,
            "indicator_convention": {
                "ema": "pandas ewm(span, adjust=False, min_periods=span); recursive first-observation seed with output withheld through warm-up",
                "macd": "EMA12 minus EMA26",
                "signal": "EMA9 of finite MACD values using the same pandas ewm convention",
                "volume_sma20": "simple rolling mean including the completed current bar",
            },
            "primary_policy": PRIMARY_POLICY,
            "sensitivity_policies": [IMMEDIATE_CONSERVATIVE, IMMEDIATE_FAVORABLE],
            "runtime_seconds": time.perf_counter() - started,
        },
        "market_audit": market_audit,
        "eligible_cash_dates": [str(value.date()) for value in dates],
        "diagnostics": diagnostics,
        "summary": summary_frame.to_dict("records"),
        "monthly": monthly_frame.to_dict("records"),
    }
    (output / "results.json").write_text(
        json.dumps(clean(payload), indent=2, allow_nan=False), encoding="utf-8"
    )
    write_report(output, summary_frame, monthly_frame, diagnostics)
    artifact_audit = audit_artifact(output)
    (output / "audit.json").write_text(
        json.dumps(clean(artifact_audit), indent=2), encoding="utf-8"
    )
    print(summary_frame.to_string(index=False), flush=True)
    print(f"AUDIT {sum(artifact_audit['checks'].values())}/{len(artifact_audit['checks'])}", flush=True)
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
