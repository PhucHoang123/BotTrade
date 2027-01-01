"""Run the frozen frequent MNQ base-strategy experiment on cached data only."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time
import zlib

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from experiments.mnq_adaptive_deck import attach_regimes, build_daily_regimes
from experiments.mnq_frequent_base import (
    ALWAYS_ON_CONTROL,
    BASE_STATE,
    BOTH_CONFIRM,
    CASH_CONFIRM,
    CASH_MOMENTUM,
    FRESH_TREND,
    FRESH_TREND_DAILY_CAP,
    NEW_YORK,
    PREDECLARED_STREAMS,
    PRIMARY_STREAM,
    RANGE_REJECTION,
    TREND_PULLBACK,
    attach_confirmation_features,
    build_cash_confirmation_features,
    build_trend_freshness_features,
    route_candidates,
    select_stream_candidates,
)
from experiments.run_mnq_adaptive_deck import (
    _normalize_event_rows,
    filter_candidate_universe,
    load_daily_session,
    normalize_momentum_candidates,
    normalize_range_candidates,
    normalize_scalp_candidates,
    validate_candidates,
    verify_range_refinement,
    verify_research_artifact,
)
from experiments.run_mnq_scalp_walkforward import _latest_prepared, load_mnq_market


SCALP_ARTIFACT = Path("outputs/mnq-scalp-walkforward-20261020-02")
REGIME_ARTIFACT = Path("outputs/mnq-regime-cycle-20261020-02")
REFINEMENT_ARTIFACT = Path("outputs/mnq-range-rejection-refinement-20261020-01")
LITERATURE_ARTIFACT = Path("outputs/mnq-literature-edge-cycle-20261021-02")
DEFAULT_OUTPUT = PROJECT / "outputs" / "mnq-frequent-base-20261021-01"

CURRENT_EXIT_LOCK5 = "CURRENT_EXIT_LOCK5"
CURRENT_EXIT_LOCK5_RANGE = "CURRENT_EXIT_LOCK5_RANGE"
CURRENT_EXIT_LOCK5_RANGE_DAILY100 = "CURRENT_EXIT_LOCK5_RANGE_DAILY100"
POSTHOC_STREAMS = (
    CURRENT_EXIT_LOCK5,
    CURRENT_EXIT_LOCK5_RANGE,
    CURRENT_EXIT_LOCK5_RANGE_DAILY100,
)
ALL_STREAMS = PREDECLARED_STREAMS + POSTHOC_STREAMS

BASELINE_COST = 2.0
COST_SCENARIOS = (2.0, 3.0, 5.0)
POINT_VALUE = 2.0
SLIPPAGE_POINTS_PER_SIDE = 0.25
COMMISSION_ROUND_TRIP = 1.0
BOOTSTRAP_SEED = 20261021
BOOTSTRAP_SAMPLES = 5_000
BOOTSTRAP_BLOCK_DAYS = 5


def digest(path: Path) -> str:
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
    if isinstance(value, (pd.Timestamp, pd.Timedelta, Path)):
        return str(value)
    if hasattr(value, "item"):
        return _clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _profit_factor(pnl: pd.Series) -> float | None:
    values = pd.to_numeric(pnl, errors="raise").astype(float)
    gain = float(values.loc[values > 0].sum())
    loss = float(-values.loc[values < 0].sum())
    if loss > 0:
        return gain / loss
    return math.inf if gain > 0 else None


def _closed_drawdown(pnl: pd.Series) -> float:
    equity = np.r_[0.0, np.cumsum(pd.to_numeric(pnl, errors="raise").to_numpy(float))]
    return float(np.max(np.maximum.accumulate(equity) - equity)) if len(equity) else 0.0


def _marked_drawdown(trades: pd.DataFrame, extra_cost: float = 0.0) -> float:
    equity = 0.0
    peak = 0.0
    maximum = 0.0
    for row in trades.sort_values("entry_time", kind="mergesort").itertuples():
        offsets = row.marked_offsets
        if isinstance(offsets, str):
            offsets = json.loads(offsets)
        for offset in offsets:
            marked = equity + float(offset) - extra_cost
            peak = max(peak, marked)
            maximum = max(maximum, peak - marked)
        equity += float(row.net_dollars) - extra_cost
        peak = max(peak, equity)
        maximum = max(maximum, peak - equity)
    return float(maximum)


def _liquidation_offset(price: float, *, side: int, entry_fill: float) -> float:
    exit_fill = price - side * SLIPPAGE_POINTS_PER_SIDE
    return (exit_fill - entry_fill) * side * POINT_VALUE - COMMISSION_ROUND_TRIP


def reconstruct_marked_paths(
    minute: pd.DataFrame,
    candidates: pd.DataFrame,
) -> pd.DataFrame:
    """Attach conservative, causal intratrade liquidation offsets.

    Ordinary bars are ordered favorable then adverse.  On a stop bar only the
    favorable excursion before the final stopped result is credited; on a
    target bar only the adverse excursion before the target is credited.
    Time/cash-close exits mark every holding bar and then the known exit.
    """
    frame = minute.copy()
    frame.index = frame.index.tz_convert("UTC").as_unit("ns")
    eligible = frame.eligible.fillna(False).astype(bool)
    result = candidates.copy()
    offsets_by_id: dict[str, tuple[float, ...]] = {}
    for row in result.itertuples(index=False):
        entry = pd.Timestamp(row.entry_time)
        exit_ = pd.Timestamp(row.exit_time)
        if entry.tzinfo is None or exit_.tzinfo is None:
            raise ValueError("candidate timestamps must be timezone aware")
        entry = entry.tz_convert("UTC")
        exit_ = exit_.tz_convert("UTC")
        if exit_ < entry:
            raise ValueError("candidate exits before entry")
        expected = pd.date_range(
            entry, exit_ - pd.Timedelta(minutes=1), freq="min"
        ).as_unit("ns") if exit_ > entry else pd.DatetimeIndex([], tz="UTC")
        path = frame.reindex(expected)
        instruments = pd.to_numeric(path.instrument_id, errors="coerce")
        if (
            len(path) != len(expected)
            or not path.index.equals(expected)
            or path[["open", "high", "low", "close"]].isna().any().any()
            or not eligible.reindex(expected).fillna(False).all()
            or not instruments.eq(int(row.instrument_id)).all()
        ):
            raise ValueError(f"incomplete marked path for {row.candidate_id}")
        side = int(row.side)
        entry_fill = float(row.entry_price)
        entry_market = entry_fill - side * SLIPPAGE_POINTS_PER_SIDE
        offsets: list[float] = [
            _liquidation_offset(entry_market, side=side, entry_fill=entry_fill)
        ]
        reason = str(row.exit_reason)
        for position, bar in enumerate(path.itertuples()):
            terminal = position == len(path) - 1 and reason in ("stop", "target")
            favorable = float(bar.high if side == 1 else bar.low)
            adverse = float(bar.low if side == 1 else bar.high)
            if terminal and reason == "stop":
                offsets.append(_liquidation_offset(
                    favorable, side=side, entry_fill=entry_fill
                ))
            elif terminal and reason == "target":
                offsets.append(_liquidation_offset(
                    adverse, side=side, entry_fill=entry_fill
                ))
            else:
                offsets.extend((
                    _liquidation_offset(favorable, side=side, entry_fill=entry_fill),
                    _liquidation_offset(adverse, side=side, entry_fill=entry_fill),
                ))
        offsets.append(float(row.net_dollars))
        if not np.isfinite(np.asarray(offsets, dtype=float)).all():
            raise ValueError(f"nonfinite marked path for {row.candidate_id}")
        offsets_by_id[str(row.candidate_id)] = tuple(float(value) for value in offsets)
    result["marked_offsets"] = result.candidate_id.astype(str).map(offsets_by_id)
    if result.marked_offsets.isna().any():
        raise AssertionError("marked paths did not cover every candidate")
    return result


def normalize_current_trend_candidates(
    opportunities: pd.DataFrame,
    outcomes: pd.DataFrame,
) -> pd.DataFrame:
    """Normalize the explicitly post-hoc 10-minute/1R trend diagnostic."""
    opp = opportunities.copy()
    opp["volume_ratio"] = pd.to_numeric(opp.volume_ratio, errors="coerce")
    chosen_opp = opp.loc[
        opp.family.eq(TREND_PULLBACK) & opp.volume_ratio.ge(1.0)
    ]
    out = outcomes.copy()
    out["horizon_minutes"] = pd.to_numeric(out.horizon_minutes, errors="raise")
    out["target_r"] = pd.to_numeric(out.target_r, errors="raise")
    chosen_out = out.loc[
        out.horizon_minutes.eq(10) & np.isclose(out.target_r, 1.0)
    ]
    if chosen_out.opportunity_id.duplicated().any():
        raise ValueError("duplicate current-exit outcome rows")
    merged = chosen_opp.merge(
        chosen_out, on="opportunity_id", how="inner", validate="one_to_one"
    )
    return _normalize_event_rows(
        merged,
        sleeve=TREND_PULLBACK,
        artifact="mnq-scalp-walkforward-20261020-02",
        rule="POST_HOC_2026_MINED: volume_ratio>=1; 10m/1R",
    )


def _eligible_regime_calendar(
    eligible_dates: list,
    regimes: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for value in eligible_dates:
        local = pd.Timestamp(value).tz_localize(NEW_YORK) + pd.Timedelta(hours=7)
        entry = local.tz_convert("UTC")
        rows.append({
            "candidate_id": f"CALENDAR:{value}",
            "sleeve": CASH_MOMENTUM,
            "entry_time": entry,
            "source_available_at": entry,
            "exit_time": entry,
            "net_dollars": 0.0,
        })
    attached = attach_regimes(pd.DataFrame(rows), regimes)
    return attached[["entry_session_date", "regime"]].rename(
        columns={"entry_session_date": "session_date"}
    )


def _period_dates(eligible_dates: list, start: str, end: str) -> list[str]:
    return [str(value) for value in eligible_dates if start <= str(value) < end]


def _bootstrap_lcb(
    trades: pd.DataFrame,
    dates: list[str],
    *,
    seed: int,
) -> float | None:
    if not dates:
        return None
    daily = pd.Series(0.0, index=pd.Index(dates, name="session_date"))
    if not trades.empty:
        labels = pd.to_datetime(trades.entry_time, utc=True).dt.tz_convert(
            NEW_YORK
        ).dt.strftime("%Y-%m-%d")
        realized = trades.assign(_date=labels).groupby("_date").net_dollars.sum()
        common = daily.index.intersection(realized.index)
        daily.loc[common] = realized.reindex(common)
    values = daily.to_numpy(dtype=float)
    block = min(BOOTSTRAP_BLOCK_DAYS, len(values))
    blocks_needed = math.ceil(len(values) / block)
    offsets = np.arange(block, dtype=np.int64)
    rng = np.random.default_rng(seed)
    means = np.empty(BOOTSTRAP_SAMPLES, dtype=float)
    for first in range(0, BOOTSTRAP_SAMPLES, 500):
        count = min(500, BOOTSTRAP_SAMPLES - first)
        starts = rng.integers(0, len(values), size=(count, blocks_needed))
        indices = (starts[:, :, None] + offsets) % len(values)
        samples = values[indices].reshape(count, -1)[:, :len(values)]
        means[first:first + count] = samples.mean(axis=1)
    return float(np.quantile(means, 0.05))


def performance_metrics(
    stream: str,
    period: str,
    trades: pd.DataFrame,
    signals: pd.DataFrame,
    eligible_dates: list[str],
    regime_calendar: pd.DataFrame,
    *,
    compute_bootstrap: bool = False,
) -> dict:
    ordered = trades.sort_values("entry_time", kind="mergesort").copy()
    signal_dates = (
        pd.to_datetime(signals.entry_time, utc=True).dt.tz_convert(NEW_YORK)
        .dt.strftime("%Y-%m-%d") if not signals.empty else pd.Series(dtype=str)
    )
    trade_dates = (
        pd.to_datetime(ordered.entry_time, utc=True).dt.tz_convert(NEW_YORK)
        .dt.strftime("%Y-%m-%d") if not ordered.empty else pd.Series(dtype=str)
    )
    pnl = ordered.net_dollars.astype(float) if not ordered.empty else pd.Series(dtype=float)
    count = len(ordered)
    denominator = len(eligible_dates)
    trend_regime_dates = regime_calendar.loc[
        regime_calendar.session_date.isin(eligible_dates)
        & regime_calendar.regime.astype(str).str.startswith("trend_"),
        "session_date",
    ].astype(str).tolist()
    state_stream = stream in (BASE_STATE, CASH_CONFIRM, FRESH_TREND, BOTH_CONFIRM)
    all_trend = ordered.loc[ordered.sleeve.eq(TREND_PULLBACK)] if not ordered.empty else ordered
    all_trend_dates = (
        pd.to_datetime(all_trend.entry_time, utc=True).dt.tz_convert(NEW_YORK)
        .dt.strftime("%Y-%m-%d") if not all_trend.empty else pd.Series(dtype=str)
    )
    if state_stream:
        trend = all_trend.loc[all_trend_dates.isin(trend_regime_dates)].copy()
    else:
        trend = all_trend
    trend_dates = (
        pd.to_datetime(trend.entry_time, utc=True).dt.tz_convert(NEW_YORK)
        .dt.strftime("%Y-%m-%d") if not trend.empty else pd.Series(dtype=str)
    )
    remove = max(1, math.ceil(count * 0.01)) if count else 0
    best_removed = (
        float(pnl.sort_values(ascending=False).iloc[remove:].sum()) if count else 0.0
    )
    cost_pnl = {
        cost: pnl - (cost - BASELINE_COST) for cost in COST_SCENARIOS
    }
    local_entry = (
        pd.to_datetime(ordered.entry_time, utc=True).dt.tz_convert(NEW_YORK)
        if not ordered.empty else pd.Series(dtype="datetime64[ns, America/New_York]")
    )
    completed_2026 = ordered.loc[
        local_entry.dt.strftime("%Y-%m-%d").lt("2026-10-01")
    ].copy() if not ordered.empty else ordered
    completed_quarter = (
        pd.to_datetime(completed_2026.entry_time, utc=True).dt.tz_convert(NEW_YORK)
        .dt.tz_localize(None).dt.to_period("Q")
        if not completed_2026.empty else pd.Series(dtype="period[Q-DEC]")
    )
    positive_completed_quarters = int(
        completed_2026.assign(_quarter=completed_quarter.to_numpy())
        .groupby("_quarter").net_dollars.sum().gt(0).sum()
    ) if not completed_2026.empty else 0
    seed = BOOTSTRAP_SEED + (zlib.crc32(f"{stream}|{period}".encode()) & 0xFFFF)
    result = {
        "stream": stream,
        "period": period,
        "signals": len(signals),
        "signal_trades_per_day": len(signals) / denominator if denominator else None,
        "signal_active_days": int(signal_dates.nunique()),
        "signal_active_day_pct": 100 * signal_dates.nunique() / denominator if denominator else None,
        "trades": count,
        "eligible_days": denominator,
        "trades_per_day": count / denominator if denominator else None,
        "active_days": int(trade_dates.nunique()),
        "active_day_pct": 100 * trade_dates.nunique() / denominator if denominator else None,
        "trend_regime_days": len(trend_regime_dates),
        "trend_cadence_denominator": (
            "trend_regime_days" if state_stream else "all_eligible_days"
        ),
        "trend_denominator_days": (
            len(trend_regime_dates) if state_stream else denominator
        ),
        "trend_trades": len(trend),
        "trend_trades_per_trend_day": (
            len(trend) / len(trend_regime_dates)
            if state_stream and trend_regime_dates else None
        ),
        "trend_active_days": int(trend_dates.nunique()),
        "trend_active_pct": (
            100 * trend_dates.nunique() / len(trend_regime_dates)
            if state_stream and trend_regime_dates else None
        ),
        "trend_trades_per_eligible_day": (
            len(all_trend) / denominator if denominator else None
        ),
        "trend_active_pct_all_days": (
            100 * all_trend_dates.nunique() / denominator if denominator else None
        ),
        "wins": int(pnl.gt(0).sum()),
        "losses": int(pnl.lt(0).sum()),
        "win_rate": 100 * pnl.gt(0).mean() if count else None,
        "gross_before_costs": float(pnl.sum() + BASELINE_COST * count),
        "modeled_costs": BASELINE_COST * count,
        "net_pnl": float(pnl.sum()),
        "average_trade": float(pnl.mean()) if count else None,
        "profit_factor": _profit_factor(pnl),
        "closed_drawdown": _closed_drawdown(pnl),
        "marked_drawdown": _marked_drawdown(ordered),
        "net_to_marked_drawdown": (
            float(pnl.sum()) / _marked_drawdown(ordered)
            if _marked_drawdown(ordered) > 0 else None
        ),
        "best_1pct_removed_count": remove,
        "best_1pct_removed_net": best_removed,
        "bootstrap_daily_lcb": (
            _bootstrap_lcb(ordered, eligible_dates, seed=seed)
            if compute_bootstrap else None
        ),
        "positive_completed_2026_quarters": positive_completed_quarters,
        "completed_2026_quarters": 3 if period == "current_regime_2026" else None,
    }
    for cost in COST_SCENARIOS:
        label = int(cost)
        values = cost_pnl[cost]
        result[f"net_at_{label}_cost"] = float(values.sum())
        result[f"pf_at_{label}_cost"] = _profit_factor(values)
        result[f"marked_dd_at_{label}_cost"] = _marked_drawdown(
            ordered, extra_cost=cost - BASELINE_COST
        )
    return result


def primary_gate(row: pd.Series | dict) -> dict[str, bool]:
    get = row.get if isinstance(row, dict) else row.get
    checks = {
        "combined_trades_per_day": (get("trades_per_day") or 0) >= 0.75,
        "combined_active_days": (get("active_day_pct") or 0) >= 60.0,
        "each_completed_quarter_trades_per_day": (
            get("min_completed_quarter_trades_per_day") or 0
        ) >= 0.50,
        "each_completed_quarter_active_days": (
            get("min_completed_quarter_active_day_pct") or 0
        ) >= 50.0,
        "trend_trades_per_trend_day": (get("trend_trades_per_trend_day") or 0) >= 0.75,
        "trend_active_trend_days": (get("trend_active_pct") or 0) >= 60.0,
        "baseline_pf": (get("profit_factor") or 0) >= 1.15,
        "baseline_average": (get("average_trade") or -math.inf) >= 2.0,
        "net_to_marked_drawdown": (get("net_to_marked_drawdown") or -math.inf) >= 1.0,
        "three_dollar_net": (get("net_at_3_cost") or 0) > 0,
        "three_dollar_pf": (get("pf_at_3_cost") or 0) >= 1.05,
        "five_dollar_net": (get("net_at_5_cost") or 0) > 0,
        "best_one_percent_removed": (get("best_1pct_removed_net") or 0) > 0,
        "daily_block_lcb": (get("bootstrap_daily_lcb") or -math.inf) > 0,
        "positive_completed_quarters": (
            get("positive_completed_2026_quarters") or 0
        ) >= 2,
    }
    return checks


def classify_primary(
    gate_passed: bool,
    historical_profit_factor: float | None,
    historical_years: pd.DataFrame,
) -> str:
    """Classify the primary without presenting viewed data as validation."""
    if not gate_passed:
        return "FAILED_PRIMARY"
    if historical_profit_factor is None or not np.isfinite(historical_profit_factor):
        return "UNVALIDATED_INCONCLUSIVE"
    if historical_years.empty or len(historical_years) != 4:
        return "UNVALIDATED_INCONCLUSIVE"
    yearly_pf = pd.to_numeric(historical_years.profit_factor, errors="coerce")
    if yearly_pf.isna().any():
        return "UNVALIDATED_INCONCLUSIVE"
    positive_years = int(pd.to_numeric(
        historical_years.net_pnl, errors="raise"
    ).gt(0).sum())
    if historical_profit_factor < 1.0 or bool(yearly_pf.lt(0.85).any()):
        return "CURRENT_REGIME_HYPOTHESIS"
    if historical_profit_factor >= 1.0 and positive_years >= 3:
        return "ROBUST_RETROSPECTIVE_CANDIDATE"
    return "UNVALIDATED_INCONCLUSIVE"


def _period_slice(frame: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    labels = pd.to_datetime(frame.entry_time, utc=True).dt.tz_convert(
        NEW_YORK
    ).dt.strftime("%Y-%m-%d")
    return frame.loc[labels.ge(start) & labels.lt(end)].copy()


def build_performance(
    streams: dict[str, pd.DataFrame],
    signals: dict[str, pd.DataFrame],
    eligible_dates: list,
    regime_calendar: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    periods = (
        ("historical_stress_2022_2025", "2022-01-01", "2026-01-01"),
        ("current_regime_2026", "2026-01-01", "2027-01-01"),
    )
    summary_rows = []
    yearly_rows = []
    quarterly_rows = []
    monthly_rows = []
    labels = [str(value) for value in eligible_dates]
    for stream in ALL_STREAMS:
        for period, start, end in periods:
            dates = [value for value in labels if start <= value < end]
            summary_rows.append(performance_metrics(
                stream, period,
                _period_slice(streams[stream], start, end),
                _period_slice(signals[stream], start, end),
                dates, regime_calendar,
                compute_bootstrap=(
                    stream == BOTH_CONFIRM and period == "current_regime_2026"
                ),
            ))
        for year in range(2022, 2027):
            start, end = f"{year}-01-01", f"{year + 1}-01-01"
            dates = [value for value in labels if start <= value < end]
            yearly_rows.append(performance_metrics(
                stream, str(year),
                _period_slice(streams[stream], start, end),
                _period_slice(signals[stream], start, end),
                dates, regime_calendar,
            ))
        quarter_bounds = (
            ("2026-Q1", "2026-01-01", "2026-04-01", True),
            ("2026-Q2", "2026-04-01", "2026-07-01", True),
            ("2026-Q3", "2026-07-01", "2026-10-01", True),
            ("2026-Q4-partial", "2026-10-01", "2027-01-01", False),
        )
        for label, start, end, complete in quarter_bounds:
            dates = [value for value in labels if start <= value < end]
            if not dates:
                continue
            row = performance_metrics(
                stream, label,
                _period_slice(streams[stream], start, end),
                _period_slice(signals[stream], start, end),
                dates, regime_calendar,
            )
            row["complete_quarter"] = complete
            quarterly_rows.append(row)
        for month in range(1, 11):
            start = f"2026-{month:02d}-01"
            end = f"2026-{month + 1:02d}-01" if month < 12 else "2027-01-01"
            dates = [value for value in labels if start <= value < end]
            if not dates:
                continue
            monthly_rows.append(performance_metrics(
                stream, start[:7],
                _period_slice(streams[stream], start, end),
                _period_slice(signals[stream], start, end),
                dates, regime_calendar,
            ))
    summary = pd.DataFrame(summary_rows)
    quarterly = pd.DataFrame(quarterly_rows)
    completed = quarterly.loc[quarterly.complete_quarter].copy()
    minimum_tpd = completed.groupby("stream").trades_per_day.min()
    minimum_active = completed.groupby("stream").active_day_pct.min()
    summary["min_completed_quarter_trades_per_day"] = summary.stream.map(minimum_tpd)
    summary["min_completed_quarter_active_day_pct"] = summary.stream.map(minimum_active)
    return summary, pd.DataFrame(yearly_rows), quarterly, pd.DataFrame(monthly_rows)


def build_sleeve_performance(
    streams: dict[str, pd.DataFrame],
    signals: dict[str, pd.DataFrame],
    eligible_dates: list,
) -> pd.DataFrame:
    """Report signal and executed cadence separately for every sleeve."""
    periods = (
        ("historical_stress_2022_2025", "2022-01-01", "2026-01-01"),
        ("current_regime_2026", "2026-01-01", "2027-01-01"),
    )
    labels = [str(value) for value in eligible_dates]
    rows = []
    for stream in ALL_STREAMS:
        for period, start, end in periods:
            days = [value for value in labels if start <= value < end]
            denominator = len(days)
            period_trades = _period_slice(streams[stream], start, end)
            period_signals = _period_slice(signals[stream], start, end)
            for sleeve in (RANGE_REJECTION, TREND_PULLBACK, CASH_MOMENTUM):
                trade = period_trades.loc[period_trades.sleeve.eq(sleeve)].copy()
                signal = period_signals.loc[period_signals.sleeve.eq(sleeve)].copy()
                trade_dates = (
                    pd.to_datetime(trade.entry_time, utc=True).dt.tz_convert(NEW_YORK)
                    .dt.strftime("%Y-%m-%d") if not trade.empty else pd.Series(dtype=str)
                )
                signal_dates = (
                    pd.to_datetime(signal.entry_time, utc=True).dt.tz_convert(NEW_YORK)
                    .dt.strftime("%Y-%m-%d") if not signal.empty else pd.Series(dtype=str)
                )
                pnl = trade.net_dollars.astype(float) if not trade.empty else pd.Series(dtype=float)
                rows.append({
                    "stream": stream, "period": period, "sleeve": sleeve,
                    "signals": len(signal),
                    "signals_per_day": len(signal) / denominator if denominator else None,
                    "signal_active_days": int(signal_dates.nunique()),
                    "trades": len(trade),
                    "trades_per_day": len(trade) / denominator if denominator else None,
                    "active_days": int(trade_dates.nunique()),
                    "active_day_pct": 100 * trade_dates.nunique() / denominator if denominator else None,
                    "win_rate": 100 * pnl.gt(0).mean() if len(pnl) else None,
                    "profit_factor": _profit_factor(pnl),
                    "net_pnl": float(pnl.sum()),
                    "average_trade": float(pnl.mean()) if len(pnl) else None,
                })
    return pd.DataFrame(rows)


def _nonoverlap(frame: pd.DataFrame) -> bool:
    if frame.empty:
        return True
    ordered = frame.sort_values("entry_time", kind="mergesort")
    previous_exit = pd.to_datetime(ordered.exit_time, utc=True).shift(1)
    return bool((pd.to_datetime(ordered.entry_time, utc=True) >= previous_exit).iloc[1:].all())


def audit_outputs(
    raw_candidates: pd.DataFrame,
    candidates: pd.DataFrame,
    excluded: pd.DataFrame,
    eligible_dates: list,
    streams: dict[str, pd.DataFrame],
    signals: dict[str, pd.DataFrame],
    route_audits: dict[str, pd.DataFrame],
    summary: pd.DataFrame,
    quarterly: pd.DataFrame,
    regime_calendar: pd.DataFrame,
    upstream: dict,
) -> dict:
    checks = []

    def check(name: str, passed: bool, detail) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": str(detail)})

    allowed_dates = {str(value) for value in eligible_dates}
    candidate_dates = set(
        pd.to_datetime(candidates.entry_time, utc=True).dt.tz_convert(NEW_YORK)
        .dt.strftime("%Y-%m-%d")
    )
    check("upstream_audits", all(item.get("audit_status") == "PASS" for item in upstream.values()), upstream)
    check("common_universe_nonempty", bool(eligible_dates), len(eligible_dates))
    check("candidate_partition", len(raw_candidates) == len(candidates) + len(excluded), (len(raw_candidates), len(candidates), len(excluded)))
    check("candidate_dates_in_denominator", candidate_dates <= allowed_dates, sorted(candidate_dates - allowed_dates)[:5])
    check("stream_inventory", tuple(streams) == ALL_STREAMS, tuple(streams))
    check("primary_identity", PRIMARY_STREAM == BOTH_CONFIRM, PRIMARY_STREAM)
    check("one_contract", all(pd.to_numeric(frame.quantity, errors="raise").eq(1).all() for frame in streams.values()), "all streams")
    check("one_position", all(_nonoverlap(frame) for frame in streams.values()), "all streams")
    check("baseline_cost", all(np.allclose(pd.to_numeric(frame.modeled_costs, errors="raise"), BASELINE_COST) for frame in streams.values()), "$2")
    check("marked_paths", all(frame.marked_offsets.notna().all() for frame in streams.values()), "all selected trades")
    check("regime_calendar_complete", set(regime_calendar.session_date.astype(str)) == allowed_dates, len(regime_calendar))
    check("primary_cash_strictly_causal", bool((pd.to_datetime(candidates.loc[candidates.sleeve.eq(CASH_MOMENTUM), "cash_confirmation_available_at"], utc=True) < pd.to_datetime(candidates.loc[candidates.sleeve.eq(CASH_MOMENTUM), "entry_time"], utc=True)).all()), "15:29 available for 15:30 entry")
    check("primary_trend_causal", bool((pd.to_datetime(candidates.loc[candidates.sleeve.eq(TREND_PULLBACK), "trend_feature_available_at"], utc=True) <= pd.to_datetime(candidates.loc[candidates.sleeve.eq(TREND_PULLBACK), "entry_time"], utc=True)).all()), "next-open signal")
    for stream in ALL_STREAMS:
        audit = route_audits[stream]
        check(f"{stream}_audit_unique", not audit.candidate_id.duplicated().any(), len(audit))
        expected = len(candidates) if stream in PREDECLARED_STREAMS else len(signals[stream])
        check(f"{stream}_audit_coverage", len(audit) == expected, (len(audit), expected))
        check(f"{stream}_selected_reconcile", int(audit.disposition.eq("selected").sum()) == len(streams[stream]), (int(audit.disposition.eq("selected").sum()), len(streams[stream])))
    primary_row = summary.loc[
        summary.stream.eq(PRIMARY_STREAM)
        & summary.period.eq("current_regime_2026")
    ]
    check("one_primary_row", len(primary_row) == 1, len(primary_row))
    primary_quarters = quarterly.loc[
        quarterly.stream.eq(PRIMARY_STREAM) & quarterly.complete_quarter
    ]
    check(
        "primary_completed_quarter_inventory",
        set(primary_quarters.period) == {"2026-Q1", "2026-Q2", "2026-Q3"},
        primary_quarters.period.tolist(),
    )
    if len(primary_row) == 1 and len(primary_quarters) == 3:
        check(
            "primary_quarter_cadence_reconcile",
            math.isclose(
                float(primary_row.min_completed_quarter_trades_per_day.iloc[0]),
                float(primary_quarters.trades_per_day.min()),
            ) and math.isclose(
                float(primary_row.min_completed_quarter_active_day_pct.iloc[0]),
                float(primary_quarters.active_day_pct.min()),
            ),
            "summary minima equal Q1-Q3 rows",
        )
    check("daily100_subset", set(streams[CURRENT_EXIT_LOCK5_RANGE_DAILY100].candidate_id) <= set(streams[CURRENT_EXIT_LOCK5_RANGE].candidate_id), (len(streams[CURRENT_EXIT_LOCK5_RANGE_DAILY100]), len(streams[CURRENT_EXIT_LOCK5_RANGE])))
    check("performance_trade_reconcile", all(int(row.trades) == len(_period_slice(streams[row.stream], "2022-01-01" if row.period.startswith("historical") else "2026-01-01", "2026-01-01" if row.period.startswith("historical") else "2027-01-01")) for row in summary.itertuples()), len(summary))
    return {
        "status": "PASS" if all(item["passed"] for item in checks) else "FAIL",
        "passed": sum(item["passed"] for item in checks),
        "total": len(checks),
        "checks": checks,
    }


def _fmt(value, kind: str = "number") -> str:
    if value is None or pd.isna(value):
        return "N/A"
    if kind == "money":
        return f"${value:,.0f}"
    if kind == "small_money":
        return f"${value:,.2f}"
    if kind == "percent":
        return f"{value:.1f}%"
    return f"{value:.2f}"


def _write_report(
    output: Path,
    summary: pd.DataFrame,
    yearly: pd.DataFrame,
    quarterly: pd.DataFrame,
    monthly: pd.DataFrame,
    sleeve_performance: pd.DataFrame,
    gate_checks: dict,
    audit: dict,
    diagnostics: dict,
    classification: str,
) -> None:
    current = summary.loc[summary.period.eq("current_regime_2026")]
    historical = summary.loc[summary.period.eq("historical_stress_2022_2025")]
    current_frozen = current.loc[current.stream.isin(PREDECLARED_STREAMS)]
    historical_frozen = historical.loc[historical.stream.isin(PREDECLARED_STREAMS)]
    current_posthoc = current.loc[current.stream.isin(POSTHOC_STREAMS)]
    historical_posthoc = historical.loc[historical.stream.isin(POSTHOC_STREAMS)]
    passed = all(gate_checks.values())
    lines = [
        "# MNQ frequent-base causal experiment", "",
        "This experiment keeps a frequent base instead of using recent P/L to choose "
        "NO_TRADE. A completed prior futures session supplies a trend/balance regime. "
        "Cash momentum remains the daily anchor, trend pullback is available in trend "
        "regimes, and range rejection is secondary in balance regimes.", "",
        f"`{PRIMARY_STREAM}` is the sole predeclared primary. The other four frozen "
        "streams are attribution controls and cannot replace it after outcomes are seen. "
        "All cached periods were already viewed, so 2026 is a current-regime development "
        "replay and 2022-2025 is historical stress, not independent validation.", "",
        "## Frozen primary design", "",
        "- One MNQ contract and one open position.",
        "- Cash confirmation uses only the completed 15:28 New York bar and requires "
        "the original morning direction to remain on the same side of both prior RTH "
        "close and causal cash VWAP. Entry remains 15:30 and exit remains 16:00.",
        "- Fresh trend requires the existing EMA20 touch on the signal bar or the "
        "immediately previous bar, with at most three executed trend entries per New "
        "York date. Its exit remains 15 minutes/2R.",
        "- Range rejection retains the frozen pre-noon, volume-confirmed 30-minute/VWAP rule.",
        "- Simultaneous priority is RANGE_REJECTION, TREND_PULLBACK, CASH_MOMENTUM.",
        "- Baseline cost is $2 per one-MNQ round trip; $3 and $5 are total-cost stresses.", "",
        "## 2026 current-regime replay", "",
        "| Stream | Signals/day | Executed/day | Active days | Trend trades/denom day | Trend active/denom | Trades | Win | PF | Net | Avg | Marked DD | $3 net | $5 net | Primary gate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in current_frozen.to_dict("records"):
        gate = "PASS" if row["stream"] == PRIMARY_STREAM and passed else (
            "FAIL" if row["stream"] == PRIMARY_STREAM else "N/A"
        )
        state_denominator = row["trend_cadence_denominator"] == "trend_regime_days"
        trend_rate = (
            row["trend_trades_per_trend_day"] if state_denominator
            else row["trend_trades_per_eligible_day"]
        )
        trend_active_pct = (
            row["trend_active_pct"] if state_denominator
            else row["trend_active_pct_all_days"]
        )
        lines.append(
            f"| {row['stream']} | {_fmt(row['signal_trades_per_day'])} | "
            f"{_fmt(row['trades_per_day'])} | {int(row['active_days'])}/{int(row['eligible_days'])} "
            f"({_fmt(row['active_day_pct'], 'percent')}) | {_fmt(trend_rate)} | "
            f"{int(row['trend_active_days'])}/{int(row['trend_denominator_days'])} "
            f"({_fmt(trend_active_pct, 'percent')}) | {int(row['trades'])} | "
            f"{_fmt(row['win_rate'], 'percent')} | {_fmt(row['profit_factor'])} | "
            f"{_fmt(row['net_pnl'], 'money')} | {_fmt(row['average_trade'], 'small_money')} | "
            f"{_fmt(row['marked_drawdown'], 'money')} | {_fmt(row['net_at_3_cost'], 'money')} | "
            f"{_fmt(row['net_at_5_cost'], 'money')} | {gate} |"
        )
    lines += [
        "", "## 2022-2025 historical stress", "",
        "| Stream | Trades | Trades/day | Active days | Win | PF | Net | Avg | Marked DD | $3 net | $5 net |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in historical_frozen.to_dict("records"):
        lines.append(
            f"| {row['stream']} | {int(row['trades'])} | {_fmt(row['trades_per_day'])} | "
            f"{int(row['active_days'])}/{int(row['eligible_days'])} | "
            f"{_fmt(row['win_rate'], 'percent')} | {_fmt(row['profit_factor'])} | "
            f"{_fmt(row['net_pnl'], 'money')} | {_fmt(row['average_trade'], 'small_money')} | "
            f"{_fmt(row['marked_drawdown'], 'money')} | {_fmt(row['net_at_3_cost'], 'money')} | "
            f"{_fmt(row['net_at_5_cost'], 'money')} |"
        )
    lines += ["", "## Primary gate", ""]
    for name, value in gate_checks.items():
        lines.append(f"- {'PASS' if value else 'FAIL'}: `{name}`")
    lines += [
        "", "The completed-quarter cadence checks require every one of 2026 Q1, "
        "Q2, and Q3 to have at least 0.50 executed trade per eligible day and "
        "activity on at least 50% of eligible days.", "",
        "## Primary quarterly cadence", "",
        "| Quarter | Eligible days | Signals/day | Executed/day | Active days | Trend trades/trend day | Trend active | Net |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in quarterly.loc[quarterly.stream.eq(PRIMARY_STREAM)].to_dict("records"):
        lines.append(
            f"| {row['period']} | {int(row['eligible_days'])} | "
            f"{_fmt(row['signal_trades_per_day'])} | {_fmt(row['trades_per_day'])} | "
            f"{int(row['active_days'])} ({_fmt(row['active_day_pct'], 'percent')}) | "
            f"{_fmt(row['trend_trades_per_trend_day'])} | "
            f"{int(row['trend_active_days'])}/{int(row['trend_regime_days'])} "
            f"({_fmt(row['trend_active_pct'], 'percent')}) | {_fmt(row['net_pnl'], 'money')} |"
        )
    lines += [
        "", "## Primary 2026 sleeve cadence", "",
        "| Sleeve | Signals | Signals/day | Executed | Executed/day | Active days | PF | Net | Avg |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    primary_sleeves = sleeve_performance.loc[
        sleeve_performance.stream.eq(PRIMARY_STREAM)
        & sleeve_performance.period.eq("current_regime_2026")
    ]
    for row in primary_sleeves.to_dict("records"):
        lines.append(
            f"| {row['sleeve']} | {int(row['signals'])} | {_fmt(row['signals_per_day'])} | "
            f"{int(row['trades'])} | {_fmt(row['trades_per_day'])} | "
            f"{int(row['active_days'])} ({_fmt(row['active_day_pct'], 'percent')}) | "
            f"{_fmt(row['profit_factor'])} | {_fmt(row['net_pnl'], 'money')} | "
            f"{_fmt(row['average_trade'], 'small_money')} |"
        )
    lines += [
        "", "## Explicitly post-hoc diagnostics", "",
        f"`{CURRENT_EXIT_LOCK5}` and `{CURRENT_EXIT_LOCK5_RANGE}` use a "
        "10-minute/1R trend exit and a five-minute delay after the first proven flat "
        "time. Those settings were derived after viewing 2026 and are labeled "
        "2026-mined hypotheses; they cannot pass or rescue the primary gate.", "",
        f"`{CURRENT_EXIT_LOCK5_RANGE_DAILY100}` applies a $100 same-day realized "
        "one-contract stop to the range version. It suppresses later entries only "
        "after closed same-day P/L reaches -$100. It cannot prevent the open trade's "
        "intratrade loss, a gap, or slippage beyond the model. Its route is formed "
        "with baseline $2 trade P/L; the $3 and $5 columns stress that fixed trade "
        "set and do not re-trigger the daily stop under higher costs.", "",
        "### Post-hoc 2026 replay", "",
        "| Diagnostic | Signals/day | Executed/day | Active days | Trades | PF | Net | Avg | Marked DD | $3 net | $5 net |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in current_posthoc.to_dict("records"):
        lines.append(
            f"| {row['stream']} | {_fmt(row['signal_trades_per_day'])} | "
            f"{_fmt(row['trades_per_day'])} | {int(row['active_days'])}/{int(row['eligible_days'])} "
            f"({_fmt(row['active_day_pct'], 'percent')}) | {int(row['trades'])} | "
            f"{_fmt(row['profit_factor'])} | {_fmt(row['net_pnl'], 'money')} | "
            f"{_fmt(row['average_trade'], 'small_money')} | {_fmt(row['marked_drawdown'], 'money')} | "
            f"{_fmt(row['net_at_3_cost'], 'money')} | {_fmt(row['net_at_5_cost'], 'money')} |"
        )
    lines += [
        "", "### Post-hoc 2022-2025 stress", "",
        "| Diagnostic | Trades | Trades/day | Active days | PF | Net | Avg | Marked DD | $3 net | $5 net |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in historical_posthoc.to_dict("records"):
        lines.append(
            f"| {row['stream']} | {int(row['trades'])} | {_fmt(row['trades_per_day'])} | "
            f"{int(row['active_days'])}/{int(row['eligible_days'])} | "
            f"{_fmt(row['profit_factor'])} | {_fmt(row['net_pnl'], 'money')} | "
            f"{_fmt(row['average_trade'], 'small_money')} | {_fmt(row['marked_drawdown'], 'money')} | "
            f"{_fmt(row['net_at_3_cost'], 'money')} | {_fmt(row['net_at_5_cost'], 'money')} |"
        )
    lines += [
        "",
        "## Verdict", "",
        f"Classification: `{classification}`.", "",
    ]
    if passed:
        lines.append(
            "The predeclared primary passes this retrospective numerical gate. It is "
            "still only a candidate and must be frozen for genuinely unseen data."
        )
    else:
        failed = ", ".join(name for name, value in gate_checks.items() if not value)
        lines.append(
            "The predeclared primary fails this cycle and does not establish a frequent "
            f"edge. Failed checks: {failed}."
        )
    lines += [
        "",
        f"Common eligible dates: {diagnostics['eligible_dates']:,}. Output audit: "
        f"{audit['status']} ({audit['passed']}/{audit['total']}).",
        "Marked drawdown uses conservative minute-bar paths with full modeled "
        "liquidation friction. Minute OHLC cannot identify the true intrabar sequence, "
        "bid/ask spread, queue position, or actual fills.",
        "No scaling, prop-account pass/breach model, broker connection, live order, "
        "news filter, or paid data request is part of this experiment.", "",
    ]
    (output / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def run(project: Path, output: Path, prepared: Path | None = None) -> Path:
    project, output = project.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    prepared = _latest_prepared(project) if prepared is None else prepared.resolve()
    output.mkdir(parents=True)
    (output / "source").mkdir()
    started = time.perf_counter()
    print("Loading audited cached MNQ data; no provider or broker call", flush=True)

    scalp = (project / SCALP_ARTIFACT).resolve()
    regime = (project / REGIME_ARTIFACT).resolve()
    refinement = (project / REFINEMENT_ARTIFACT).resolve()
    literature = (project / LITERATURE_ARTIFACT).resolve()
    upstream = {
        "scalp": verify_research_artifact(
            scalp, "audit.json",
            ("audit.json", "source_hashes.json", "selected_rules.csv", "opportunities.csv", "outcomes.csv"),
        ),
        "regime": verify_research_artifact(
            regime, "independent_audit.json",
            ("independent_audit.json", "source_hashes.json", "selected_rules.csv", "opportunities.csv", "outcomes.csv"),
        ),
        "literature": verify_research_artifact(
            literature, "audit.json",
            ("audit.json", "source_hashes.json", "eligible_dates.csv", "opportunities.csv", "trades.csv"),
        ),
    }
    upstream["range_refinement"] = verify_range_refinement(refinement, regime)

    market = load_mnq_market(project, prepared)
    minute = market["minute"]
    daily, daily_provenance = load_daily_session(prepared)
    upstream["daily_session"] = {
        "folder": str(prepared), "audit_file": "independent_audit.json",
        "audit_status": "PASS", "source_snapshots": 0,
    }

    scalp_opportunities = pd.read_csv(scalp / "opportunities.csv", low_memory=False)
    scalp_outcomes = pd.read_csv(scalp / "outcomes.csv", low_memory=False)
    regime_opportunities = pd.read_csv(regime / "opportunities.csv", low_memory=False)
    regime_outcomes = pd.read_csv(regime / "outcomes.csv", low_memory=False)
    literature_opportunities = pd.read_csv(literature / "opportunities.csv", low_memory=False)
    literature_trades = pd.read_csv(literature / "trades.csv", low_memory=False)

    scalp_normalized = normalize_scalp_candidates(scalp_opportunities, scalp_outcomes)
    scalp_normalized = scalp_normalized.loc[scalp_normalized.sleeve.eq(TREND_PULLBACK)]
    range_normalized = normalize_range_candidates(regime_opportunities, regime_outcomes)
    cash_normalized = normalize_momentum_candidates(
        literature_opportunities, literature_trades
    )
    raw_candidates = pd.concat(
        [scalp_normalized, range_normalized, cash_normalized], ignore_index=True
    ).sort_values(["entry_time", "sleeve", "candidate_id"], kind="mergesort").reset_index(drop=True)
    validate_candidates(raw_candidates, require_all_sleeves=False)

    daily_dates = {
        value for value in daily.loc[daily.eligible, "session_date"]
        if 2022 <= value.year <= 2026
    }
    cash_dates = set(
        pd.to_datetime(
            pd.read_csv(literature / "eligible_dates.csv").session_date,
            errors="raise",
        ).dt.date
    )
    eligible_dates = sorted(daily_dates & cash_dates)
    candidates, excluded = filter_candidate_universe(raw_candidates, eligible_dates)
    validate_candidates(candidates, require_all_sleeves=False)

    regimes = build_daily_regimes(daily)
    attached = attach_regimes(candidates, regimes)
    cash_source = literature_opportunities.loc[
        literature_opportunities.family.eq("NY_CASH_INTRADAY_MOMENTUM")
    ].copy()
    trend_source = scalp_opportunities.loc[
        scalp_opportunities.family.eq(TREND_PULLBACK)
    ].copy()
    print("Building causal 15:28 cash and fresh-pullback features", flush=True)
    cash_features = build_cash_confirmation_features(minute, cash_source)
    trend_features = build_trend_freshness_features(minute, trend_source)
    featured = attach_confirmation_features(attached, cash_features, trend_features)
    featured = reconstruct_marked_paths(minute, featured)

    regime_calendar = _eligible_regime_calendar(eligible_dates, regimes)
    streams: dict[str, pd.DataFrame] = {}
    signals: dict[str, pd.DataFrame] = {}
    route_audits: dict[str, pd.DataFrame] = {}
    for stream in PREDECLARED_STREAMS:
        included, prefilter = select_stream_candidates(featured, stream)
        cap = FRESH_TREND_DAILY_CAP if stream in (FRESH_TREND, BOTH_CONFIRM) else None
        routed, route_audit = route_candidates(included, trend_daily_cap=cap)
        streams[stream] = routed
        signals[stream] = included
        route_audits[stream] = pd.concat(
            [prefilter, route_audit], ignore_index=True
        ).sort_values(["entry_time", "candidate_id"], kind="mergesort").reset_index(drop=True)

    current_trend_raw = normalize_current_trend_candidates(
        scalp_opportunities, scalp_outcomes
    )
    current_trend, _ = filter_candidate_universe(current_trend_raw, eligible_dates)
    current_trend = reconstruct_marked_paths(minute, current_trend)
    cash_pool = featured.loc[featured.sleeve.eq(CASH_MOMENTUM)].copy()
    range_pool = featured.loc[featured.sleeve.eq(RANGE_REJECTION)].copy()
    diagnostic_pools = {
        CURRENT_EXIT_LOCK5: pd.concat(
            [current_trend, cash_pool], ignore_index=True
        ),
        CURRENT_EXIT_LOCK5_RANGE: pd.concat(
            [current_trend, range_pool, cash_pool], ignore_index=True
        ),
    }
    diagnostic_pools[CURRENT_EXIT_LOCK5_RANGE_DAILY100] = diagnostic_pools[
        CURRENT_EXIT_LOCK5_RANGE
    ].copy()
    for stream in POSTHOC_STREAMS:
        pool = diagnostic_pools[stream].sort_values(
            ["entry_time", "sleeve", "candidate_id"], kind="mergesort"
        ).reset_index(drop=True)
        stop = 100.0 if stream == CURRENT_EXIT_LOCK5_RANGE_DAILY100 else None
        routed, route_audit = route_candidates(
            pool, reentry_delay_minutes=5, daily_realized_stop=stop
        )
        streams[stream] = routed
        signals[stream] = pool
        route_audits[stream] = route_audit

    summary, yearly, quarterly, monthly = build_performance(
        streams, signals, eligible_dates, regime_calendar
    )
    sleeve_performance = build_sleeve_performance(
        streams, signals, eligible_dates
    )
    primary_row = summary.loc[
        summary.stream.eq(PRIMARY_STREAM)
        & summary.period.eq("current_regime_2026")
    ].iloc[0]
    gate_checks = primary_gate(primary_row)
    historical_primary = summary.loc[
        summary.stream.eq(PRIMARY_STREAM)
        & summary.period.eq("historical_stress_2022_2025")
    ].iloc[0]
    historical_years = yearly.loc[
        yearly.stream.eq(PRIMARY_STREAM)
        & yearly.period.isin(("2022", "2023", "2024", "2025"))
    ]
    classification = classify_primary(
        all(gate_checks.values()), historical_primary.profit_factor,
        historical_years,
    )
    audit = audit_outputs(
        raw_candidates, featured, excluded, eligible_dates, streams, signals,
        route_audits, summary, quarterly, regime_calendar, upstream,
    )
    if audit["status"] != "PASS":
        failed = [item for item in audit["checks"] if not item["passed"]]
        raise RuntimeError(f"Frequent-base output audit failed: {failed}")

    input_files = {
        "scalp_audit": scalp / "audit.json",
        "scalp_source_hashes": scalp / "source_hashes.json",
        "scalp_selected_rules": scalp / "selected_rules.csv",
        "scalp_opportunities": scalp / "opportunities.csv",
        "scalp_outcomes": scalp / "outcomes.csv",
        "regime_audit": regime / "independent_audit.json",
        "regime_source_hashes": regime / "source_hashes.json",
        "regime_selected_rules": regime / "selected_rules.csv",
        "regime_opportunities": regime / "opportunities.csv",
        "regime_outcomes": regime / "outcomes.csv",
        "range_refinement_audit": refinement / "independent_audit.json",
        "range_refinement_selected": refinement / "selected_candidate.csv",
        "range_refinement_input_hashes": refinement / "input_hashes.json",
        "range_refinement_results": refinement / "results.json",
        "literature_audit": literature / "audit.json",
        "literature_source_hashes": literature / "source_hashes.json",
        "literature_eligible_dates": literature / "eligible_dates.csv",
        "literature_opportunities": literature / "opportunities.csv",
        "literature_trades": literature / "trades.csv",
        "daily_session": prepared / "daily_session.csv",
        "daily_session_manifest": prepared / "daily_session.manifest.json",
        "prepared_independent_audit": prepared / "independent_audit.json",
        "minute_data": Path(market["audit"]["minute"]["file"]),
        "quality_conditions": Path(market["audit"]["quality_source"]),
    }
    input_hashes = {
        name: {"file": str(path.resolve()), "sha256": digest(path), "bytes": path.stat().st_size}
        for name, path in input_files.items()
    }

    export_featured = featured.copy()
    export_featured["marked_offsets"] = export_featured.marked_offsets.map(
        lambda values: json.dumps(list(values))
    )
    all_trade_frames = []
    all_audit_frames = []
    for stream in ALL_STREAMS:
        trade = streams[stream].copy()
        trade.insert(0, "stream", stream)
        trade["marked_offsets"] = trade.marked_offsets.map(
            lambda values: json.dumps(list(values))
        )
        all_trade_frames.append(trade)
        routed_audit = route_audits[stream].copy()
        routed_audit.insert(0, "stream", stream)
        all_audit_frames.append(routed_audit)

    raw_candidates.to_csv(output / "raw_candidates.csv", index=False)
    export_featured.to_csv(output / "featured_candidates.csv", index=False)
    excluded.to_csv(output / "excluded_candidates.csv", index=False)
    cash_features.to_csv(output / "cash_confirmation_features.csv", index=False)
    trend_features.to_csv(output / "trend_freshness_features.csv", index=False)
    regimes.to_csv(output / "daily_regimes.csv", index=False)
    regime_calendar.to_csv(output / "eligible_regime_calendar.csv", index=False)
    pd.DataFrame({"session_date": eligible_dates}).to_csv(
        output / "common_eligible_dates.csv", index=False
    )
    pd.concat(all_trade_frames, ignore_index=True).to_csv(
        output / "trades.csv", index=False
    )
    pd.concat(all_audit_frames, ignore_index=True).to_csv(
        output / "routing_audit.csv", index=False
    )
    summary.to_csv(output / "summary_performance.csv", index=False)
    yearly.to_csv(output / "yearly_performance.csv", index=False)
    quarterly.to_csv(output / "quarterly_2026.csv", index=False)
    monthly.to_csv(output / "monthly_2026.csv", index=False)
    sleeve_performance.to_csv(output / "sleeve_performance.csv", index=False)
    (output / "audit.json").write_text(
        json.dumps(_clean(audit), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (output / "input_hashes.json").write_text(
        json.dumps(input_hashes, indent=2) + "\n", encoding="utf-8"
    )

    diagnostics = {
        "eligible_dates": len(eligible_dates),
        "raw_candidates": len(raw_candidates),
        "common_candidates": len(featured),
        "excluded_candidates": len(excluded),
        "cash_confirmed": int(cash_features.cash_confirmed.sum()),
        "cash_total": len(cash_features),
        "trend_fresh": int(trend_features.trend_fresh.sum()),
        "trend_total": len(trend_features),
        "current_exit_trend_candidates": len(current_trend),
        "runtime_seconds": time.perf_counter() - started,
    }
    results = {
        "metadata": {
            "protocol": "mnq-frequent-base-v1",
            "primary_stream": PRIMARY_STREAM,
            "predeclared_streams": PREDECLARED_STREAMS,
            "posthoc_2026_mined_streams": POSTHOC_STREAMS,
            "period_interpretation": {
                "2026": "current-regime development replay; already viewed",
                "2022-2025": "historical stress/backcast; already viewed",
                "independent_holdout": False,
            },
            "instrument": "MNQ", "contracts": 1, "position_limit": 1,
            "baseline_round_trip_cost": BASELINE_COST,
            "stress_total_round_trip_costs": [3.0, 5.0],
            "trend_daily_cap": FRESH_TREND_DAILY_CAP,
            "posthoc_reentry_delay_minutes": 5,
            "daily_stop_diagnostic": 100.0,
            "daily_stop_cost_stress": (
                "route fixed at $2 baseline; $3/$5 do not re-trigger stop"
            ),
            "account_scaling": False, "pass_breach_simulation": False,
            "broker_connection": False, "paid_data_request": False,
        },
        "market_audit": market["audit"],
        "daily_provenance": daily_provenance,
        "upstream": upstream,
        "diagnostics": diagnostics,
        "primary_gate": {
            "passed": all(gate_checks.values()), "checks": gate_checks,
            "classification": classification,
        },
        "summary_performance": summary.to_dict("records"),
        "yearly_performance": yearly.to_dict("records"),
        "quarterly_2026": quarterly.to_dict("records"),
        "monthly_2026": monthly.to_dict("records"),
        "sleeve_performance": sleeve_performance.to_dict("records"),
        "output_audit": audit,
    }
    (output / "results.json").write_text(
        json.dumps(_clean(results), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    _write_report(
        output, summary, yearly, quarterly, monthly, sleeve_performance,
        gate_checks, audit, diagnostics, classification,
    )

    sources = [
        Path(__file__),
        project / "experiments" / "mnq_frequent_base.py",
        project / "experiments" / "test_mnq_frequent_base.py",
        project / "experiments" / "test_run_mnq_frequent_base.py",
        project / "experiments" / "mnq_adaptive_deck.py",
        project / "experiments" / "run_mnq_adaptive_deck.py",
        project / "experiments" / "run_mnq_literature_edge_cycle.py",
        project / "experiments" / "run_mnq_scalp_walkforward.py",
        project / "experiments" / "scalp_opportunity_study.py",
    ]
    for source in sources:
        if source.is_file():
            shutil.copy2(source, output / "source" / source.name)
    source_hashes = {
        path.name: digest(path)
        for path in sorted((output / "source").iterdir()) if path.is_file()
    }
    (output / "source_hashes.json").write_text(
        json.dumps(source_hashes, indent=2) + "\n", encoding="utf-8"
    )
    print(summary.to_string(index=False), flush=True)
    print(json.dumps(_clean({"primary_gate": gate_checks, "diagnostics": diagnostics}), indent=2), flush=True)
    print(f"AUDIT {audit['status']} {audit['passed']}/{audit['total']}", flush=True)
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

