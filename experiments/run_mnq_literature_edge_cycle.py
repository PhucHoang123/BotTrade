"""Evaluate three frozen, literature-motivated MNQ candidates on cached data.

Every reported period is retrospective and already viewed.  This runner makes
no provider request, broker connection, or claim of out-of-sample validation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time
from typing import Iterable

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

START = "2022-01-01"
END = "2026-10-14"
DEFAULT_OUTPUT = PROJECT / "outputs" / "mnq-literature-edge-cycle-20261021-02"

POINT_VALUE = 2.0
TICK = 0.25
QUANTITY = 1
COMMISSION_PER_CONTRACT_SIDE = 0.50
SLIPPAGE_SCENARIOS = (0.25, 0.50, 1.00)
BASELINE_SLIPPAGE = 0.25
STRESS_SLIPPAGE = 0.50
VWAP_HOLD_MINUTES = 30
BOOTSTRAP_SEED = 20261021
BOOTSTRAP_SAMPLES = 5_000
BOOTSTRAP_BLOCK_DAYS = 5
MULTIPLICITY_FAMILIES = 3
BOOTSTRAP_ALPHA = 0.05 / MULTIPLICITY_FAMILIES

VWAP_FAMILY = "NY_VWAP_LIQUIDITY_REVERSAL"
MOMENTUM_FAMILY = "NY_CASH_INTRADAY_MOMENTUM"
MOMENTUM_PRIMARY_VARIANT = "PRIOR_CLOSE_TO_1000"

VWAP_15R = "VWAP_REVERSAL_30M_1.5R"
VWAP_20R = "VWAP_REVERSAL_30M_2R"
MOMENTUM_1530 = "CASH_MOMENTUM_1530_1600"
VARIANTS = (VWAP_15R, VWAP_20R, MOMENTUM_1530)
PERIODS = (
    ("2022", "2022-01-01", "2023-01-01"),
    ("2023", "2023-01-01", "2024-01-01"),
    ("2024", "2024-01-01", "2025-01-01"),
    ("2025", "2025-01-01", "2026-01-01"),
    ("2026 YTD", "2026-01-01", END),
    ("2022-2024", "2022-01-01", "2025-01-01"),
)

TRADE_COLUMNS = [
    "variant", "family", "opportunity_id", "entry_time", "exit_time",
    "side", "direction", "instrument_id", "quantity", "entry_market_price",
    "entry_price", "exit_market_price", "exit_price", "stop", "stop_fill",
    "target", "target_fill", "target_r", "exit_reason", "holding_minutes",
    "slippage_points_per_side", "commission_dollars", "slippage_dollars",
    "modeled_costs", "gross_before_costs", "net_dollars", "marked_offsets",
]


def _digest(path: Path) -> str:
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
    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        return str(value)
    if hasattr(value, "item"):
        return _clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is pd.NA:
        return None
    return value


def tick(value: float, *, direction: str = "nearest") -> float:
    """Round a price to the MNQ tick with an explicit conservative direction."""
    scaled = float(value) / TICK
    if direction == "up":
        rounded = math.ceil(scaled - 1e-10)
    elif direction == "down":
        rounded = math.floor(scaled + 1e-10)
    elif direction == "nearest":
        rounded = math.floor(scaled + 0.5)
    else:
        raise ValueError(f"Unknown tick-rounding direction: {direction}")
    return round(rounded * TICK, 10)


def _as_utc(value) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    return stamp.tz_convert("UTC")


def _validate_minute(minute: pd.DataFrame) -> pd.DataFrame:
    required = {"open", "high", "low", "close", "instrument_id", "eligible"}
    missing = sorted(required - set(minute.columns))
    if missing:
        raise ValueError(f"Minute data missing columns: {missing}")
    if not isinstance(minute.index, pd.DatetimeIndex) or minute.index.tz is None:
        raise ValueError("Minute data needs a timezone-aware index")
    if minute.empty or minute.index.has_duplicates or not minute.index.is_monotonic_increasing:
        raise ValueError("Minute index must be nonempty, unique, and increasing")
    result = minute.copy()
    result.index = result.index.tz_convert("UTC").as_unit("ns")
    return result


def _complete_path(
    minute: pd.DataFrame,
    start,
    end,
    instrument_id: int,
) -> pd.DataFrame | None:
    """Return a complete inclusive one-minute path for one eligible contract."""
    start_stamp, end_stamp = _as_utc(start), _as_utc(end)
    expected = pd.date_range(start_stamp, end_stamp, freq="min")
    path = minute.reindex(expected)
    if len(path) != len(expected) or path[list(("open", "high", "low", "close"))].isna().any().any():
        return None
    eligible = path.eligible.fillna(False).astype(bool)
    contracts = pd.to_numeric(path.instrument_id, errors="coerce")
    if not eligible.all() or contracts.isna().any() or not contracts.eq(int(instrument_id)).all():
        return None
    return path


def _direction_label(side: int) -> str:
    return "long" if int(side) == 1 else "short"


def _ordered_opportunities(opportunities: pd.DataFrame) -> pd.DataFrame:
    required = {
        "opportunity_id", "prospective_fill_time", "family", "side",
        "instrument_id", "source_available_at",
    }
    missing = sorted(required - set(opportunities.columns))
    if missing:
        raise ValueError(f"Candidate opportunities missing columns: {missing}")
    frame = opportunities.copy()
    for column in ("prospective_fill_time", "source_available_at"):
        frame[column] = pd.to_datetime(frame[column], utc=True)
    if "signal_bar_open" in frame:
        frame["signal_bar_open"] = pd.to_datetime(frame.signal_bar_open, utc=True)
    if "planned_exit_time" in frame:
        frame["planned_exit_time"] = pd.to_datetime(frame.planned_exit_time, utc=True)
    frame["side"] = pd.to_numeric(frame.side, errors="coerce")
    frame = frame.loc[frame.side.isin((-1, 1))].copy()
    return frame.sort_values(
        ["prospective_fill_time", "opportunity_id"], kind="mergesort"
    ).reset_index(drop=True)


def _liquidation_offset(
    raw_price: float,
    *,
    side: int,
    entry_fill: float,
    slippage: float,
    commission: float,
) -> float:
    """Mark a hypothetical immediate liquidation with adverse exit slippage."""
    exit_fill = tick(raw_price - side * slippage)
    return (
        (exit_fill - entry_fill) * side * POINT_VALUE * QUANTITY
        - commission
    )


def _execute_vwap_trade(
    minute: pd.DataFrame,
    row,
    *,
    target_r: float,
    slippage: float,
) -> tuple[dict | None, str]:
    entry_time = _as_utc(row.prospective_fill_time)
    local = entry_time.tz_convert("America/New_York")
    # The source bar may be 15:29, producing a final allowable 15:30 fill.
    source = _as_utc(row.source_available_at)
    if source > entry_time:
        return None, "noncausal"
    signal_bar = _as_utc(row.signal_bar_open)
    if signal_bar >= entry_time or entry_time - signal_bar != pd.Timedelta(minutes=1):
        return None, "noncausal"
    if local.dayofweek >= 5 or (local.hour * 60 + local.minute) > 15 * 60 + 30:
        return None, "outside_window"
    end_time = entry_time + pd.Timedelta(minutes=VWAP_HOLD_MINUTES)
    if end_time.tz_convert("America/New_York").hour * 60 + end_time.tz_convert(
        "America/New_York"
    ).minute > 16 * 60:
        return None, "outside_window"
    path = _complete_path(minute, entry_time, end_time, int(row.instrument_id))
    if path is None:
        return None, "incomplete_path"

    side = int(row.side)
    entry_market = tick(float(path.iloc[0].open))
    entry = tick(entry_market + side * slippage)
    raw_stop = float(row.stop)
    stop = tick(raw_stop, direction="down" if side == 1 else "up")
    stop_fill = tick(stop - side * slippage)
    risk = (entry - stop_fill) * side
    if not math.isfinite(risk) or risk <= 0:
        return None, "invalid_risk"
    desired_target_fill = tick(
        entry + side * target_r * risk,
        direction="up" if side == 1 else "down",
    )
    target = tick(
        desired_target_fill + side * slippage,
        direction="up" if side == 1 else "down",
    )
    target_fill = tick(target - side * slippage)
    if (target - entry) * side <= 0:
        return None, "invalid_risk"

    commission = 2 * COMMISSION_PER_CONTRACT_SIDE * QUANTITY
    marked = [_liquidation_offset(
        entry_market, side=side, entry_fill=entry, slippage=slippage,
        commission=commission,
    )]
    exit_time = end_time
    exit_market = tick(float(path.iloc[-1].open))
    exit_price = tick(exit_market - side * slippage)
    exit_reason = "time"
    for position, (stamp, bar) in enumerate(path.iloc[:-1].iterrows()):
        bar_open = tick(float(bar.open))
        if side == 1:
            if bar_open <= stop:
                exit_time, exit_market, exit_reason = stamp, bar_open, "stop"
                break
            if bar_open >= target:
                exit_time, exit_market, exit_reason = stamp, bar_open, "target"
                break
            hit_stop, hit_target = float(bar.low) <= stop, float(bar.high) >= target
        else:
            if bar_open >= stop:
                exit_time, exit_market, exit_reason = stamp, bar_open, "stop"
                break
            if bar_open <= target:
                exit_time, exit_market, exit_reason = stamp, bar_open, "target"
                break
            hit_stop, hit_target = float(bar.high) >= stop, float(bar.low) <= target
        if hit_stop and hit_target:
            exit_time, exit_market, exit_reason = stamp, stop, "stop"
            break
        favorable = float(bar.high if side == 1 else bar.low)
        adverse = float(bar.low if side == 1 else bar.high)
        if hit_stop:
            # With no target touch, the favorable extreme may precede the stop.
            marked.append(_liquidation_offset(
                favorable, side=side, entry_fill=entry, slippage=slippage,
                commission=commission,
            ))
            exit_time, exit_market, exit_reason = stamp, stop, "stop"
            break
        if hit_target:
            # Conservatively place the adverse extreme before the target.
            marked.append(_liquidation_offset(
                adverse, side=side, entry_fill=entry, slippage=slippage,
                commission=commission,
            ))
            exit_time, exit_market, exit_reason = stamp, target, "target"
            break
        # On an ordinary OHLC minute, favorable-before-adverse is the
        # conservative ordering for peak-to-trough marked drawdown.
        marked.extend((
            _liquidation_offset(
                favorable, side=side, entry_fill=entry, slippage=slippage,
                commission=commission,
            ),
            _liquidation_offset(
                adverse, side=side, entry_fill=entry, slippage=slippage,
                commission=commission,
            ),
        ))

    exit_price = tick(exit_market - side * slippage)
    gross = (exit_market - entry_market) * side * POINT_VALUE * QUANTITY
    slippage_dollars = (
        ((entry - entry_market) * side + (exit_market - exit_price) * side)
        * POINT_VALUE * QUANTITY
    )
    net = (exit_price - entry) * side * POINT_VALUE * QUANTITY - commission
    marked.append(net)
    return {
        "family": VWAP_FAMILY,
        "opportunity_id": row.opportunity_id,
        "entry_time": entry_time,
        "exit_time": exit_time,
        "side": side,
        "direction": _direction_label(side),
        "instrument_id": int(row.instrument_id),
        "quantity": QUANTITY,
        "entry_market_price": entry_market,
        "entry_price": entry,
        "exit_market_price": exit_market,
        "exit_price": exit_price,
        "stop": stop,
        "stop_fill": stop_fill,
        "target": target,
        "target_fill": target_fill,
        "target_r": target_r,
        "exit_reason": exit_reason,
        "holding_minutes": (exit_time - entry_time).total_seconds() / 60,
        "slippage_points_per_side": slippage,
        "commission_dollars": commission,
        "slippage_dollars": slippage_dollars,
        "modeled_costs": commission + slippage_dollars,
        "gross_before_costs": gross,
        "net_dollars": net,
        "marked_offsets": tuple(marked),
    }, "filled"


def _execute_momentum_trade(
    minute: pd.DataFrame, row, *, slippage: float
) -> tuple[dict | None, str]:
    entry_time = _as_utc(row.prospective_fill_time)
    local = entry_time.tz_convert("America/New_York")
    if local.dayofweek >= 5 or (local.hour, local.minute) != (15, 30):
        return None, "outside_window"
    source = _as_utc(row.source_available_at)
    if source >= entry_time:
        return None, "noncausal"
    planned = getattr(row, "planned_exit_time", pd.NaT)
    if pd.isna(planned):
        exit_time = entry_time + pd.Timedelta(minutes=30)
    else:
        exit_time = _as_utc(planned)
    exit_local = exit_time.tz_convert("America/New_York")
    if (exit_local.date(), exit_local.hour, exit_local.minute) != (
        local.date(), 16, 0
    ):
        return None, "outside_window"
    path = _complete_path(minute, entry_time, exit_time, int(row.instrument_id))
    if path is None:
        return None, "incomplete_path"
    side = int(row.side)
    entry_market = tick(float(path.iloc[0].open))
    entry = tick(entry_market + side * slippage)
    exit_market = tick(float(path.iloc[-1].open))
    exit_price = tick(exit_market - side * slippage)
    commission = 2 * COMMISSION_PER_CONTRACT_SIDE * QUANTITY
    marked = [_liquidation_offset(
        entry_market, side=side, entry_fill=entry, slippage=slippage,
        commission=commission,
    )]
    for bar in path.iloc[:-1].itertuples():
        favorable = float(bar.high if side == 1 else bar.low)
        adverse = float(bar.low if side == 1 else bar.high)
        marked.extend((
            _liquidation_offset(
                favorable, side=side, entry_fill=entry, slippage=slippage,
                commission=commission,
            ),
            _liquidation_offset(
                adverse, side=side, entry_fill=entry, slippage=slippage,
                commission=commission,
            ),
        ))
    gross = (exit_market - entry_market) * side * POINT_VALUE * QUANTITY
    slippage_dollars = (
        ((entry - entry_market) * side + (exit_market - exit_price) * side)
        * POINT_VALUE * QUANTITY
    )
    net = (exit_price - entry) * side * POINT_VALUE * QUANTITY - commission
    marked.append(net)
    return {
        "family": MOMENTUM_FAMILY,
        "opportunity_id": row.opportunity_id,
        "entry_time": entry_time,
        "exit_time": exit_time,
        "side": side,
        "direction": _direction_label(side),
        "instrument_id": int(row.instrument_id),
        "quantity": QUANTITY,
        "entry_market_price": entry_market,
        "entry_price": entry,
        "exit_market_price": exit_market,
        "exit_price": exit_price,
        "stop": None,
        "stop_fill": None,
        "target": None,
        "target_fill": None,
        "target_r": None,
        "exit_reason": "cash_close",
        "holding_minutes": 30.0,
        "slippage_points_per_side": slippage,
        "commission_dollars": commission,
        "slippage_dollars": slippage_dollars,
        "modeled_costs": commission + slippage_dollars,
        "gross_before_costs": gross,
        "net_dollars": net,
        "marked_offsets": tuple(marked),
    }, "filled"


def execute_variant(
    minute: pd.DataFrame,
    opportunities: pd.DataFrame,
    variant: str,
    *,
    slippage_points_per_side: float = BASELINE_SLIPPAGE,
) -> tuple[pd.DataFrame, dict]:
    """Run one frozen variant with complete paths and one open position."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown frozen variant: {variant}")
    if slippage_points_per_side not in SLIPPAGE_SCENARIOS:
        raise ValueError(f"Unknown frozen slippage scenario: {slippage_points_per_side}")
    minute = _validate_minute(minute)
    ordered = _ordered_opportunities(opportunities)
    if variant in (VWAP_15R, VWAP_20R):
        selected = ordered.loc[ordered.family.eq(VWAP_FAMILY)]
        target_r = 1.5 if variant == VWAP_15R else 2.0
    else:
        selected = ordered.loc[ordered.family.eq(MOMENTUM_FAMILY)]
        if "direction_variant" in selected:
            selected = selected.loc[
                selected.direction_variant.eq(MOMENTUM_PRIMARY_VARIANT)
            ]
        target_r = None
    diagnostics = {
        "candidate_rows": len(selected), "filled": 0, "position_busy": 0,
        "incomplete_path": 0, "noncausal": 0, "outside_window": 0,
        "invalid_risk": 0,
    }
    trades: list[dict] = []
    busy_until: pd.Timestamp | None = None
    for row in selected.itertuples(index=False):
        prospective = _as_utc(row.prospective_fill_time)
        if busy_until is not None and prospective <= busy_until:
            diagnostics["position_busy"] += 1
            continue
        if variant == MOMENTUM_1530:
            trade, outcome = _execute_momentum_trade(
                minute, row, slippage=slippage_points_per_side
            )
        else:
            trade, outcome = _execute_vwap_trade(
                minute, row, target_r=float(target_r),
                slippage=slippage_points_per_side,
            )
        diagnostics[outcome] += 1
        if trade is None:
            continue
        trade["variant"] = variant
        trades.append(trade)
        busy_until = _as_utc(trade["exit_time"])
    result = pd.DataFrame(trades, columns=TRADE_COLUMNS)
    if not result.empty:
        result = result.sort_values("entry_time", kind="mergesort").reset_index(drop=True)
    return result, diagnostics


def eligible_cash_dates(minute: pd.DataFrame, start: str, end: str) -> list[str]:
    """Find dates with a complete eligible same-contract 09:30-16:00 cash path."""
    minute = _validate_minute(minute)
    ny = minute.index.tz_convert("America/New_York")
    in_range = (minute.index >= _as_utc(start)) & (minute.index < _as_utc(end))
    weekdays = ny.dayofweek < 5
    clock = ny.hour * 60 + ny.minute
    cash = minute.loc[in_range & weekdays & (clock >= 9 * 60 + 30) & (clock <= 16 * 60)].copy()
    if cash.empty:
        return []
    cash["session_date"] = cash.index.tz_convert("America/New_York").strftime("%Y-%m-%d")
    dates: list[str] = []
    for label, group in cash.groupby("session_date", sort=True):
        local = group.index.tz_convert("America/New_York")
        clocks = local.hour * 60 + local.minute
        if len(group) != 391 or clocks.min() != 9 * 60 + 30 or clocks.max() != 16 * 60:
            continue
        if np.any(np.diff(group.index.asi8) != 60_000_000_000):
            continue
        if not group.eligible.fillna(False).astype(bool).all():
            continue
        contracts = pd.to_numeric(group.instrument_id, errors="coerce")
        if (
            not contracts.notna().all()
            or not contracts.gt(0).all()
            or contracts.nunique(dropna=False) != 1
        ):
            continue
        dates.append(str(label))
    return dates


def eligible_universe(
    opportunities: pd.DataFrame, eligible_dates: Iterable[str]
) -> tuple[pd.DataFrame, pd.Series]:
    """Restrict candidates to the same complete-day universe as every metric."""
    dates = pd.to_datetime(
        opportunities.prospective_fill_time, utc=True
    ).dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    keep = dates.isin(set(eligible_dates))
    return opportunities.loc[keep].reset_index(drop=True), keep


def _drawdown(values: Iterable[float]) -> float:
    equity = np.r_[0.0, np.cumsum(np.asarray(list(values), dtype="float64"))]
    return float(np.max(np.maximum.accumulate(equity) - equity)) if len(equity) else 0.0


def _conservative_marked_drawdown(trades: pd.DataFrame) -> float:
    equity = 0.0
    peak = 0.0
    maximum = 0.0
    for row in trades.sort_values("entry_time", kind="mergesort").itertuples():
        offsets = row.marked_offsets
        if isinstance(offsets, str):
            offsets = json.loads(offsets)
        for offset in offsets:
            marked_equity = equity + float(offset)
            peak = max(peak, marked_equity)
            maximum = max(maximum, peak - marked_equity)
        equity += float(row.net_dollars)
        peak = max(peak, equity)
        maximum = max(maximum, peak - equity)
    return float(maximum)


def _profit_factor(pnl: pd.Series) -> float | None:
    wins = float(pnl.loc[pnl > 0].sum())
    losses = float(-pnl.loc[pnl < 0].sum())
    if losses > 0:
        return wins / losses
    return float("inf") if wins > 0 else None


def _bootstrap_lower_bound(
    trades: pd.DataFrame,
    eligible_dates: list[str],
    *,
    seed: int,
) -> float | None:
    """Multiplicity-adjusted lower mean using circular five-day blocks."""
    if not eligible_dates:
        return None
    daily = pd.Series(0.0, index=pd.Index(eligible_dates, name="date"))
    if not trades.empty:
        dates = pd.to_datetime(trades.entry_time, utc=True).dt.tz_convert(
            "America/New_York"
        ).dt.strftime("%Y-%m-%d")
        realized = trades.assign(_date=dates).groupby("_date").net_dollars.sum()
        daily.loc[daily.index.intersection(realized.index)] = realized.reindex(
            daily.index.intersection(realized.index)
        )
    values = daily.to_numpy(dtype="float64")
    rng = np.random.default_rng(seed)
    means = np.empty(BOOTSTRAP_SAMPLES, dtype="float64")
    batch = 500
    block = min(BOOTSTRAP_BLOCK_DAYS, len(values))
    blocks_needed = math.ceil(len(values) / block)
    offsets = np.arange(block, dtype="int64")
    for first in range(0, BOOTSTRAP_SAMPLES, batch):
        count = min(batch, BOOTSTRAP_SAMPLES - first)
        starts = rng.integers(0, len(values), size=(count, blocks_needed))
        indices = (starts[:, :, None] + offsets) % len(values)
        samples = values[indices].reshape(count, -1)[:, :len(values)]
        means[first:first + count] = samples.mean(axis=1)
    return float(np.quantile(means, BOOTSTRAP_ALPHA))


def _period_dates(eligible_dates: list[str], start: str, end: str) -> list[str]:
    return [label for label in eligible_dates if start <= label < end]


def performance_board(
    trades: pd.DataFrame,
    eligible_dates: list[str],
) -> pd.DataFrame:
    rows: list[dict] = []
    for variant_index, variant in enumerate(VARIANTS):
        for scenario_index, slippage in enumerate(SLIPPAGE_SCENARIOS):
            variant_trades = trades.loc[
                trades.variant.eq(variant)
                & trades.slippage_points_per_side.eq(slippage)
            ].copy()
            entry_times = pd.to_datetime(variant_trades.entry_time, utc=True)
            for period_index, (period, start, end) in enumerate(PERIODS):
                start_stamp, end_stamp = _as_utc(start), _as_utc(end)
                chosen = variant_trades.loc[
                    (entry_times >= start_stamp) & (entry_times < end_stamp)
                ].copy()
                chosen = chosen.sort_values("entry_time", kind="mergesort")
                dates = _period_dates(eligible_dates, start, end)
                trade_dates = (
                    pd.to_datetime(chosen.entry_time, utc=True)
                    .dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
                    if not chosen.empty else pd.Series(dtype=str)
                )
                pnl = chosen.net_dollars.astype(float) if not chosen.empty else pd.Series(dtype=float)
                gross = float(chosen.gross_before_costs.sum()) if not chosen.empty else 0.0
                costs = float(chosen.modeled_costs.sum()) if not chosen.empty else 0.0
                remove = max(1, math.ceil(len(chosen) * 0.01)) if len(chosen) else 0
                best_removed = float(pnl.sort_values(ascending=False).iloc[remove:].sum()) if len(chosen) else 0.0
                quarter = (
                    pd.to_datetime(chosen.entry_time, utc=True)
                    .dt.tz_convert("America/New_York").dt.tz_localize(None).dt.to_period("Q")
                    if not chosen.empty else pd.Series(dtype="period[Q-DEC]")
                )
                quarter_net = (
                    chosen.assign(_quarter=quarter.to_numpy()).groupby("_quarter").net_dollars.sum()
                    if not chosen.empty else pd.Series(dtype=float)
                )
                expected_quarters = pd.period_range(
                    pd.Timestamp(start).to_period("Q"),
                    (pd.Timestamp(end) - pd.Timedelta(days=1)).to_period("Q"),
                    freq="Q",
                )
                lcb = _bootstrap_lower_bound(
                    chosen, dates,
                    seed=BOOTSTRAP_SEED + variant_index * 100 + scenario_index * 10 + period_index,
                )
                rows.append({
                    "variant": variant,
                    "slippage_points_per_side": slippage,
                    "period": period,
                    "trades": len(chosen),
                    "eligible_days": len(dates),
                    "trades_per_day": len(chosen) / len(dates) if dates else None,
                    "active_trade_days": int(trade_dates.nunique()),
                    "active_day_pct": 100 * trade_dates.nunique() / len(dates) if dates else None,
                    "win_rate": 100 * pnl.gt(0).mean() if len(pnl) else None,
                    "profit_factor": _profit_factor(pnl),
                    "gross_before_costs": gross,
                    "modeled_costs": costs,
                    "net_pnl": float(pnl.sum()),
                    "average_trade": float(pnl.mean()) if len(pnl) else None,
                    "closed_max_drawdown": _drawdown(pnl),
                    "conservative_marked_drawdown": _conservative_marked_drawdown(chosen),
                    "positive_quarters": int(quarter_net.gt(0).sum()),
                    "total_quarters": len(expected_quarters),
                    "best_1pct_removed_count": remove,
                    "best_1pct_removed_net": best_removed,
                    "bootstrap_mean_daily_lcb": lcb,
                })
    return pd.DataFrame(rows)


def gate_board(performance: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for variant in VARIANTS:
        baseline = performance.loc[
            performance.variant.eq(variant)
            & performance.slippage_points_per_side.eq(BASELINE_SLIPPAGE)
        ].set_index("period")
        stress = performance.loc[
            performance.variant.eq(variant)
            & performance.slippage_points_per_side.eq(STRESS_SLIPPAGE)
        ].set_index("period")
        discovery = baseline.loc["2022-2024"]
        validation = baseline.loc["2025"]
        validation_stress = stress.loc["2025"]
        discovery_marked = float(discovery.conservative_marked_drawdown)
        discovery_ratio = float(discovery.net_pnl) / discovery_marked if discovery_marked > 0 else (
            float("inf") if float(discovery.net_pnl) > 0 else 0.0
        )
        validation_marked = float(validation.conservative_marked_drawdown)
        validation_ratio = float(validation.net_pnl) / validation_marked if validation_marked > 0 else (
            float("inf") if float(validation.net_pnl) > 0 else 0.0
        )
        samples = {
            period: int(baseline.loc[period, "trades"])
            for period in ("2022", "2023", "2024", "2025")
        }
        checks = {
            "discovery_frequency": float(discovery.trades_per_day) >= 0.75,
            "discovery_active_days": float(discovery.active_day_pct) >= 60.0,
            "discovery_sample": int(discovery.trades) >= 750,
            "annual_samples": all(samples[year] >= 200 for year in ("2022", "2023", "2024", "2025")),
            "discovery_positive_years": all(
                float(baseline.loc[year, "net_pnl"]) > 0
                for year in ("2022", "2023", "2024")
            ),
            "discovery_baseline_pf": pd.notna(discovery.profit_factor) and float(discovery.profit_factor) >= 1.15,
            "discovery_stress_pf": pd.notna(stress.loc["2022-2024", "profit_factor"]) and float(stress.loc["2022-2024", "profit_factor"]) >= 1.05,
            "discovery_average_trade": pd.notna(discovery.average_trade) and float(discovery.average_trade) >= 2.0,
            "discovery_net_to_marked_dd": discovery_ratio >= 1.0,
            "discovery_best_1pct_removed": float(discovery.best_1pct_removed_net) > 0,
            "discovery_lcb": pd.notna(discovery.bootstrap_mean_daily_lcb) and float(discovery.bootstrap_mean_daily_lcb) > 0,
            "validation_frequency": float(validation.trades_per_day) >= 0.75,
            "validation_active_days": float(validation.active_day_pct) >= 60.0,
            "validation_baseline_net": float(validation.net_pnl) > 0,
            "validation_stress_net": float(validation_stress.net_pnl) > 0,
            "validation_baseline_pf": pd.notna(validation.profit_factor) and float(validation.profit_factor) >= 1.15,
            "validation_stress_pf": pd.notna(validation_stress.profit_factor) and float(validation_stress.profit_factor) >= 1.05,
            "validation_average_trade": pd.notna(validation.average_trade) and float(validation.average_trade) >= 2.0,
            "validation_positive_quarters": int(validation.positive_quarters) >= 3,
            "validation_net_to_marked_dd": validation_ratio >= 1.0,
            "validation_best_1pct_removed": float(validation.best_1pct_removed_net) > 0,
            "validation_lcb": pd.notna(validation.bootstrap_mean_daily_lcb) and float(validation.bootstrap_mean_daily_lcb) > 0,
        }
        rows.append({
            "variant": variant,
            "passes_gate": all(checks.values()),
            **{f"check_{key}": value for key, value in checks.items()},
            "discovery_net_to_marked_dd": discovery_ratio,
            "validation_net_to_marked_dd": validation_ratio,
            "failed_checks": ", ".join(key for key, passed in checks.items() if not passed),
        })
    return pd.DataFrame(rows)


def _audit(
    opportunities: pd.DataFrame,
    raw_trades: pd.DataFrame,
    trades: pd.DataFrame,
    performance: pd.DataFrame,
    gates: pd.DataFrame,
    execution_diagnostics: dict,
    eligible_dates: list[str],
) -> dict:
    checks: list[dict] = []

    def check(name: str, passed: bool, detail: str) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    check("exact_variants", tuple(gates.variant) == VARIANTS, str(list(gates.variant)))
    reported_scenarios = set(performance.slippage_points_per_side.unique())
    check(
        "exact_slippage_scenarios",
        reported_scenarios == set(SLIPPAGE_SCENARIOS),
        str(sorted(reported_scenarios)),
    )
    check("eligible_dates", len(eligible_dates) > 0, f"{len(eligible_dates)} complete cash-session dates")
    check(
        "performance_rows",
        len(performance) == len(VARIANTS) * len(SLIPPAGE_SCENARIOS) * len(PERIODS),
        f"{len(performance)} rows",
    )
    if not raw_trades.empty:
        entries = pd.to_datetime(raw_trades.entry_time, utc=True)
        exits = pd.to_datetime(raw_trades.exit_time, utc=True)
        entry_dates = entries.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
        check(
            "common_eligible_universe",
            bool(entry_dates.isin(set(eligible_dates)).all()),
            "Every executed trade belongs to the complete cash-session denominator",
        )
        check("positive_holding", bool((exits >= entries).all()), "Every exit is at or after its entry")
        nonoverlap = True
        for _, group in raw_trades.groupby(["variant", "slippage_points_per_side"]):
            ordered = group.sort_values("entry_time")
            later = pd.to_datetime(ordered.entry_time.iloc[1:], utc=True).reset_index(drop=True)
            prior = pd.to_datetime(ordered.exit_time.iloc[:-1], utc=True).reset_index(drop=True)
            nonoverlap &= bool((later > prior).all())
        check("one_open_position", nonoverlap, "Entries occur strictly after the prior variant exit")
        tick_columns = (
            "entry_market_price", "entry_price", "exit_market_price", "exit_price",
            "stop", "stop_fill", "target", "target_fill",
        )
        aligned = True
        for column in tick_columns:
            values = pd.to_numeric(raw_trades[column], errors="coerce").dropna()
            aligned &= bool(np.allclose(values / TICK, np.round(values / TICK)))
        check("tick_prices", aligned, "Market, execution, stop, and target prices are MNQ-tick aligned")
    reconciliation = (
        trades.gross_before_costs - trades.modeled_costs - trades.net_dollars
    ).abs() if not trades.empty else pd.Series(dtype=float)
    check("cost_reconciliation", reconciliation.le(1e-9).all(), "Gross minus modeled costs equals net")
    diagnostics_reconcile = all(
        sum(int(value) for key, value in values.items() if key != "candidate_rows") == int(values["candidate_rows"])
        for values in execution_diagnostics.values()
    )
    check("execution_reconciliation", diagnostics_reconcile, "Every candidate has one terminal outcome")
    vwap = opportunities.loc[opportunities.family.eq(VWAP_FAMILY)]
    if not vwap.empty and "signal_bar_open" in vwap:
        source = pd.to_datetime(vwap.source_available_at, utc=True)
        signal = pd.to_datetime(vwap.signal_bar_open, utc=True)
        proposed = pd.to_datetime(vwap.prospective_fill_time, utc=True)
        check("vwap_causal_availability", bool((source <= proposed).all()), "VWAP source is available no later than its next-open fill")
        check("vwap_next_open", bool((proposed - signal).eq(pd.Timedelta(minutes=1)).all()), "VWAP fills wait for the next minute open")
        local = signal.dt.tz_convert("America/New_York")
        check("vwap_latest_signal", bool((local.dt.hour * 60 + local.dt.minute).le(15 * 60 + 29).all()), "No VWAP signal occurs after 15:29 New York")
    momentum_opportunities = opportunities.loc[opportunities.family.eq(MOMENTUM_FAMILY)]
    if not momentum_opportunities.empty:
        source = pd.to_datetime(momentum_opportunities.source_available_at, utc=True)
        proposed = pd.to_datetime(momentum_opportunities.prospective_fill_time, utc=True)
        check("momentum_causal_availability", bool((source < proposed).all()), "Momentum direction is frozen before its scheduled fill")
    momentum = raw_trades.loc[raw_trades.variant.eq(MOMENTUM_1530)]
    if not momentum.empty:
        entry_local = pd.to_datetime(momentum.entry_time, utc=True).dt.tz_convert("America/New_York")
        exit_local = pd.to_datetime(momentum.exit_time, utc=True).dt.tz_convert("America/New_York")
        exact = (
            entry_local.dt.hour.eq(15) & entry_local.dt.minute.eq(30)
            & exit_local.dt.hour.eq(16) & exit_local.dt.minute.eq(0)
        )
        check("momentum_schedule", bool(exact.all()), "Cash momentum is held exactly 15:30-16:00 New York")
    passed = sum(int(item["passed"]) for item in checks)
    return {
        "status": "PASS" if passed == len(checks) else "FAIL",
        "checks_passed": passed,
        "checks_total": len(checks),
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
    if math.isinf(float(value)):
        return "Inf"
    return f"{value:.2f}"


def _write_report(
    output: Path,
    performance: pd.DataFrame,
    gates: pd.DataFrame,
    diagnostics: dict,
    execution: dict,
    audit: dict,
    eligible_dates: list[str],
) -> None:
    baseline = performance.loc[performance.slippage_points_per_side.eq(BASELINE_SLIPPAGE)]
    lines = [
        "# MNQ literature-edge cycle — retrospective cached-data test", "",
        "All periods in this report were already available and viewed when the rules were encoded. "
        "This is a retrospective screening result, not independent validation or evidence that future profits are likely.", "",
        "## Frozen candidates", "",
        "1. New York VWAP liquidity reversal, 30-minute maximum hold, 1.5R target.",
        "2. The same VWAP entry with a 2R target.",
        "3. The exact cash-session momentum direction, entered at 15:30 and exited at 16:00 New York.", "",
        "Each variant uses one MNQ contract and permits one open position at a time. VWAP entries fill at the next minute open; "
        "same-minute stop/target collisions use the stop, and gaps through an order use the opening price. Candidates are restricted "
        "to dates with a complete, eligible, same-contract 09:30-16:00 cash session so P/L, frequency, and bootstrap statistics use "
        "the same universe.", "",
        "Costs are $0.50 commission per contract per side plus 0.25, 0.50, and 1.00 MNQ points of slippage per side. "
        "Those equal $2, $3, and $5 per round trip for one MNQ.", "",
        "## Baseline performance ($2 round trip)", "",
        "| Variant | Period | Trades | Trades/day | Active days | Win rate | PF | Gross | Costs | Net | Avg | Closed DD | Marked DD | + quarters | Best 1% removed | Daily LCB |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in baseline.to_dict("records"):
        lines.append(
            f"| {row['variant']} | {row['period']} | {int(row['trades'])} | {_fmt(row['trades_per_day'])} | "
            f"{int(row['active_trade_days'])}/{int(row['eligible_days'])} ({_fmt(row['active_day_pct'], 'percent')}) | "
            f"{_fmt(row['win_rate'], 'percent')} | {_fmt(row['profit_factor'])} | {_fmt(row['gross_before_costs'], 'money')} | "
            f"{_fmt(row['modeled_costs'], 'money')} | {_fmt(row['net_pnl'], 'money')} | {_fmt(row['average_trade'], 'small_money')} | "
            f"{_fmt(row['closed_max_drawdown'], 'money')} | {_fmt(row['conservative_marked_drawdown'], 'money')} | "
            f"{int(row['positive_quarters'])}/{int(row['total_quarters'])} | {_fmt(row['best_1pct_removed_net'], 'money')} | "
            f"{_fmt(row['bootstrap_mean_daily_lcb'], 'small_money')} |"
        )
    lines += ["", "## Aggregate cost stress (2022-2024)", "",
              "| Variant | Slippage/side | Round-trip cost | Trades | PF | Net | Avg/trade | Marked DD |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    stress = performance.loc[performance.period.eq("2022-2024")]
    for row in stress.to_dict("records"):
        round_trip = 2 * (COMMISSION_PER_CONTRACT_SIDE + row["slippage_points_per_side"] * POINT_VALUE)
        lines.append(
            f"| {row['variant']} | {row['slippage_points_per_side']:.2f} pt | ${round_trip:.2f} | {int(row['trades'])} | "
            f"{_fmt(row['profit_factor'])} | {_fmt(row['net_pnl'], 'money')} | {_fmt(row['average_trade'], 'small_money')} | "
            f"{_fmt(row['conservative_marked_drawdown'], 'money')} |"
        )
    lines += ["", "## Predeclared research gate", "",
              "| Variant | Passed | Failed checks | Discovery / 2025 net-to-marked DD |",
              "|---|---|---|---:|"]
    for row in gates.to_dict("records"):
        lines.append(
            f"| {row['variant']} | {'Yes' if row['passes_gate'] else 'No'} | {row['failed_checks'] or 'None'} | "
            f"{_fmt(row['discovery_net_to_marked_dd'])} / {_fmt(row['validation_net_to_marked_dd'])} |"
        )
    lines += [
        "", "The discovery gate requires at least 0.75 trade per eligible day, 60% active days, 750 trades in 2022-2024, "
        "200 trades in each full year, and positive 2022, 2023, and 2024 baseline results. Aggregate discovery must have "
        "PF ≥1.15 at baseline, PF ≥1.05 at the $3 stress cost, average trade ≥$2, net/marked drawdown ≥1, "
        "positive net after removing the best 1% of trades, and a positive day-block bootstrap lower bound.",
        "The frozen 2025 gate independently requires the same frequency, active-day, PF, average-trade, drawdown, "
        "best-1%, and confidence conditions; at least three positive quarters; and positive net at both baseline and stress costs. "
        "The 2026 YTD rows are diagnostic only and cannot determine whether a candidate passes.",
        f"The lower bound uses {BOOTSTRAP_SAMPLES:,} fixed-seed circular {BOOTSTRAP_BLOCK_DAYS}-trading-day block resamples and a one-sided Bonferroni alpha of "
        f"0.05/{MULTIPLICITY_FAMILIES} = {BOOTSTRAP_ALPHA:.5f} across the three frozen variants. Zero-trade eligible days remain in the ordered resampling universe.",
        "", "## Coverage and integrity", "",
        f"- Complete 09:30-16:00 New York cash-session dates: {len(eligible_dates):,}.",
        f"- Candidate diagnostics: `{json.dumps(_clean(diagnostics), sort_keys=True)}`.",
        f"- Execution diagnostics: `{json.dumps(_clean(execution), sort_keys=True)}`.",
        f"- Output audit: {audit['status']} ({audit['checks_passed']}/{audit['checks_total']} checks).",
        "- Coverage is [2022-01-01, 2026-10-14) UTC; 2026 is year-to-date through the cached October 13 session.",
        "- Marked drawdown follows the simulator chronologically with full round-trip friction charged at liquidation: ordinary bars use favorable then adverse, target-only bars use adverse then target, stop-only bars use favorable then stop, and collisions or opening gaps exit immediately.",
        "- Minute OHLCV cannot establish bid/ask spread, queue position, or actual fill probability.",
        "- There is no account sizing, pass/breach overlay, safeguard, news filter, live order, or paid data request.", "",
    ]
    (output / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def run(project: Path, output: Path, prepared: Path | None = None) -> Path:
    from experiments.mnq_literature_edge_candidates import build_candidates
    from experiments.run_mnq_scalp_walkforward import _latest_prepared, load_mnq_market

    project, output = project.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(output)
    prepared = _latest_prepared(project) if prepared is None else prepared.resolve()
    started = time.perf_counter()
    print("Loading audited cached MNQ data; no provider or broker call", flush=True)
    market = load_mnq_market(project, prepared)
    minute = _validate_minute(market["minute"])
    print("Building the three frozen literature candidates", flush=True)
    all_opportunities, candidate_diagnostics = build_candidates(minute, START, END)
    all_opportunities = _ordered_opportunities(all_opportunities)
    eligible_dates = eligible_cash_dates(minute, START, END)
    opportunities, universe_mask = eligible_universe(
        all_opportunities, eligible_dates
    )
    all_opportunities = all_opportunities.copy()
    all_opportunities["eligible_cash_universe"] = universe_mask.to_numpy()
    candidate_diagnostics = dict(candidate_diagnostics)
    candidate_diagnostics.update({
        "raw_opportunities": len(all_opportunities),
        "eligible_universe_opportunities": len(opportunities),
        "excluded_outside_complete_cash_universe": int((~universe_mask).sum()),
        "eligible_by_family": opportunities.groupby("family").size().astype(int).to_dict(),
    })

    trade_frames = []
    execution_diagnostics = {}
    for variant in VARIANTS:
        for slippage in SLIPPAGE_SCENARIOS:
            frame, diagnostics = execute_variant(
                minute, opportunities, variant,
                slippage_points_per_side=slippage,
            )
            trade_frames.append(frame)
            key = f"{variant}|{slippage:.2f}pt"
            execution_diagnostics[key] = diagnostics
            print(f"{key}: {len(frame):,} fills", flush=True)
    trades = (
        pd.concat(trade_frames, ignore_index=True)
        if trade_frames else pd.DataFrame(columns=TRADE_COLUMNS)
    )
    performance = performance_board(trades, eligible_dates)
    gates = gate_board(performance)
    audit = _audit(
        opportunities, trades, trades, performance, gates,
        execution_diagnostics, eligible_dates,
    )
    if audit["status"] != "PASS":
        failed = [item for item in audit["checks"] if not item["passed"]]
        raise RuntimeError(f"Output audit failed: {failed}")

    output.mkdir(parents=True)
    (output / "source").mkdir()
    all_opportunities.to_csv(output / "opportunities.csv", index=False)
    exported_trades = trades.copy()
    if "marked_offsets" in exported_trades:
        exported_trades["marked_offsets"] = exported_trades.marked_offsets.map(
            lambda values: json.dumps(list(values))
        )
    exported_trades.to_csv(output / "trades.csv", index=False)
    performance.to_csv(output / "performance.csv", index=False)
    gates.to_csv(output / "gate.csv", index=False)
    pd.DataFrame({"session_date": eligible_dates}).to_csv(
        output / "eligible_dates.csv", index=False
    )
    (output / "audit.json").write_text(
        json.dumps(_clean(audit), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    payload = {
        "metadata": {
            "protocol": "mnq-literature-edge-cycle-v1",
            "start_inclusive": START,
            "end_exclusive": END,
            "research_status": "retrospective and already viewed; not independent validation",
            "instrument": "MNQ", "quantity": QUANTITY,
            "point_value": POINT_VALUE, "tick_size": TICK,
            "commission_per_contract_side": COMMISSION_PER_CONTRACT_SIDE,
            "slippage_scenarios_points_per_side": SLIPPAGE_SCENARIOS,
            "variants": VARIANTS,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
            "bootstrap_block_days": BOOTSTRAP_BLOCK_DAYS,
            "bootstrap_alpha": BOOTSTRAP_ALPHA,
            "prepared_data": str(prepared),
            "runtime_seconds": time.perf_counter() - started,
            "account_overlay": False, "broker_connection": False,
        },
        "market_audit": market["audit"],
        "candidate_diagnostics": candidate_diagnostics,
        "execution_diagnostics": execution_diagnostics,
        "eligible_dates": len(eligible_dates),
        "performance": performance.to_dict("records"),
        "gate": gates.to_dict("records"),
        "output_audit": audit,
    }
    (output / "results.json").write_text(
        json.dumps(_clean(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    _write_report(
        output, performance, gates, candidate_diagnostics,
        execution_diagnostics, audit, eligible_dates,
    )

    sources = [
        Path(__file__),
        project / "experiments" / "mnq_literature_edge_candidates.py",
        project / "experiments" / "test_run_mnq_literature_edge_cycle.py",
        project / "experiments" / "test_mnq_literature_edge_candidates.py",
        project / "experiments" / "run_mnq_scalp_walkforward.py",
        project / "suite_data.py",
    ]
    for source in sources:
        if source.is_file():
            shutil.copy2(source, output / "source" / source.name)
    hashes = {
        source.name: _digest(source)
        for source in (output / "source").iterdir() if source.is_file()
    }
    (output / "source_hashes.json").write_text(
        json.dumps(hashes, indent=2) + "\n", encoding="utf-8"
    )
    print(performance.to_string(index=False), flush=True)
    print(gates.to_string(index=False), flush=True)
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
