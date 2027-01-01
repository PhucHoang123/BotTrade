"""Higher-frequency causal MGC playbook with signal-aware 1-5 contract sizing.

Daily direction and non-opposing active four-hour structure are required.  A
trade may use either a level reversal or a breakout/retest continuation.  The
level set includes completed daily/weekly/monthly boundaries, four-hour swing
boundaries, the completed Asia range, the prior New York range, and the most
recent completed London range.  Fibonacci overlap OR five-minute displacement
confirms the setup; their confluence contributes to the desired size.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.confluence_strategy_2026 import _four_hour_context
from experiments.key_level_strategies_2026 import (
    SIGNAL_COLUMNS,
    _align_by_contract,
    _entry_window,
    _valid,
    build_level_context,
)


NY = "America/New_York"
STRATEGY_ID = "KL_FLEX"
STRATEGY_NAME = "Flexible key-level reversal and continuation"
ENTRY_WINDOWS = [
    {"timezone": "Europe/London", "start": 480, "end": 660,
     "label": "London 08:00-11:00"},
    {"timezone": NY, "start": 420, "end": 840,
     "label": "New York 07:00-14:00"},
]
EXTRA_SIGNAL_COLUMNS = [
    "desired_contracts", "strength_score", "strength_tier", "entry_pattern",
    "level_type", "level_count", "fib_confirmed", "displacement_confirmed",
]


def _range_context(five: pd.DataFrame, timezone: str, start: int, end: int,
                   minimum_rows: int, label: str) -> pd.DataFrame:
    """Aggregate a completed local-time range and publish at its fixed end."""
    local = pd.DatetimeIndex(five.bar_start).tz_convert(timezone)
    clock = local.hour * 60 + local.minute
    if start < end:
        selected = (clock >= start) & (clock < end)
        range_date = local.tz_localize(None).normalize()
    else:
        selected = (clock >= start) | (clock < end)
        range_date = (
            local.tz_localize(None).normalize()
            + pd.to_timedelta((clock >= start).astype(int), unit="D")
        )
    work = five.loc[selected].copy()
    work["range_date"] = range_date[selected]
    rows = []
    for (instrument, date), group in work.groupby(
            ["instrument_id", "range_date"], sort=True):
        valid = _valid(group)
        if len(group) < minimum_rows or not bool(valid.all()):
            continue
        availability = (pd.Timestamp(date) + pd.Timedelta(minutes=end))
        availability = availability.tz_localize(timezone).tz_convert("UTC")
        rows.append({
            "available_at": availability, "instrument_id": int(instrument),
            "high": float(group.high.max()), "low": float(group.low.min()),
            "period": f"{label}:{pd.Timestamp(date).date()}",
        })
    if not rows:
        return pd.DataFrame(
            columns=["instrument_id", "high", "low", "period"],
            index=pd.DatetimeIndex([], tz="UTC", name="available_at"),
        )
    result = pd.DataFrame(rows)
    result.index = pd.DatetimeIndex(
        result.pop("available_at"), name="available_at"
    ).as_unit("ns")
    return result.sort_index(kind="mergesort")


def _hourly_impulse_context(hourly: pd.DataFrame) -> pd.DataFrame:
    frame = hourly.copy()
    valid = _valid(frame)
    group = frame.groupby("segment", sort=False)
    frame["high"] = group.high.transform(
        lambda values: values.rolling(6, min_periods=6).max()
    )
    frame["low"] = group.low.transform(
        lambda values: values.rolling(6, min_periods=6).min()
    )
    valid6 = group.eligible.transform(
        lambda values: values.fillna(False).astype(int)
        .rolling(6, min_periods=6).sum().eq(6)
    )
    return frame.loc[valid & valid6, ["instrument_id", "high", "low"]].copy()


def _fib_overlap(five: pd.DataFrame, aligned: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    span = aligned.high - aligned.low
    tolerance = .15 * five.atr14
    long_low = aligned.high - .786 * span
    long_high = aligned.high - .500 * span
    short_low = aligned.low + .500 * span
    short_high = aligned.low + .786 * span
    long = (
        span.gt(0) & five.low.le(long_high + tolerance)
        & five.high.ge(long_low - tolerance) & five.close.ge(long_low)
    )
    short = (
        span.gt(0) & five.high.ge(short_low - tolerance)
        & five.low.le(short_high + tolerance) & five.close.le(short_high)
    )
    return long.fillna(False), short.fillna(False)


def _recent(group: pd.Series, bars: int = 12) -> pd.Series:
    return group.transform(
        lambda values: values.shift(1).rolling(bars, min_periods=1).max()
    ).fillna(False).astype(bool)


def _level_events(five: pd.DataFrame, aligned: pd.DataFrame) -> dict[str, pd.Series]:
    previous = five.groupby("segment", sort=False).close.shift(1)
    proximity = .25 * five.atr14
    reclaim = .10 * five.atr14

    reversal_long = (
        previous.gt(aligned.low) & five.low.le(aligned.low + proximity)
        & five.close.ge(aligned.low + reclaim)
    ).fillna(False)
    reversal_short = (
        previous.lt(aligned.high) & five.high.ge(aligned.high - proximity)
        & five.close.le(aligned.high - reclaim)
    ).fillna(False)

    breakout_long = (
        previous.le(aligned.high) & five.close.gt(aligned.high + reclaim)
    ).fillna(False)
    breakout_short = (
        previous.ge(aligned.low) & five.close.lt(aligned.low - reclaim)
    ).fillna(False)
    recent_long = _recent(breakout_long.groupby(five.segment, sort=False))
    recent_short = _recent(breakout_short.groupby(five.segment, sort=False))
    continuation_long = (
        recent_long & five.low.le(aligned.high + proximity)
        & five.close.ge(aligned.high + reclaim)
    ).fillna(False)
    continuation_short = (
        recent_short & five.high.ge(aligned.low - proximity)
        & five.close.le(aligned.low - reclaim)
    ).fillna(False)
    return {
        "reversal_long": reversal_long, "reversal_short": reversal_short,
        "continuation_long": continuation_long,
        "continuation_short": continuation_short,
    }


def _first_level(flags: dict[str, pd.Series], index: pd.Index) -> pd.Series:
    priority = ["monthly", "weekly", "daily", "four_hour", "prior_ny", "london", "asia"]
    result = pd.Series("", index=index, dtype="object")
    for name in reversed(priority):
        active = flags[name].reindex(index).fillna(False).astype(bool)
        result.loc[active] = name
    return result


def build_candidate(market: dict, entry_windows=None) -> tuple[dict, dict]:
    windows = [dict(item) for item in (entry_windows or ENTRY_WINDOWS)]
    five = market["5m"].copy()
    levels = build_level_context(market)
    four_context = _four_hour_context(market["4h"])
    four = _align_by_contract(five, four_context, max_age_days=1)

    four_levels = four_context.rename(
        columns={"swing_high": "high", "swing_low": "low"}
    )[["instrument_id", "high", "low"]]
    asia_context = _range_context(five, NY, 1080, 180, 72, "asia")
    ny_context = _range_context(five, NY, 420, 840, 56, "new_york")
    london_context = _range_context(
        five, "Europe/London", 420, 720, 40, "london"
    )
    context_frames = {
        "monthly": levels["monthly"], "weekly": levels["weekly"],
        "daily": levels["daily"], "four_hour": four_levels,
        "prior_ny": ny_context, "london": london_context,
        "asia": asia_context,
    }
    max_age = {
        "monthly": 40, "weekly": 11, "daily": 4, "four_hour": 1,
        "prior_ny": 3, "london": 2, "asia": 2,
    }
    aligned = {
        name: _align_by_contract(five, frame, max_age[name])
        for name, frame in context_frames.items()
    }

    daily_long = aligned["daily"].trend_long.fillna(False).astype(bool)
    daily_short = aligned["daily"].trend_short.fillna(False).astype(bool)
    four_long = four.trend_long.fillna(False).astype(bool)
    four_short = four.trend_short.fillna(False).astype(bool)
    four_active = four.efficiency.fillna(0).ge(.15)
    bias_long = daily_long & four_active & ~four_short
    bias_short = daily_short & four_active & ~four_long

    events = {name: _level_events(five, frame) for name, frame in aligned.items()}
    reversal_long_flags = {name: value["reversal_long"] for name, value in events.items()}
    reversal_short_flags = {name: value["reversal_short"] for name, value in events.items()}
    continuation_long_flags = {name: value["continuation_long"] for name, value in events.items()}
    continuation_short_flags = {name: value["continuation_short"] for name, value in events.items()}
    any_reversal_long = pd.concat(reversal_long_flags, axis=1).any(axis=1)
    any_reversal_short = pd.concat(reversal_short_flags, axis=1).any(axis=1)
    any_continuation_long = pd.concat(continuation_long_flags, axis=1).any(axis=1)
    any_continuation_short = pd.concat(continuation_short_flags, axis=1).any(axis=1)

    hourly = _align_by_contract(
        five, _hourly_impulse_context(market["1h"]), max_age_days=1
    )
    fib_h_long, fib_h_short = _fib_overlap(five, hourly)
    four_range = four.rename(columns={"swing_high": "high", "swing_low": "low"})
    fib_four_long, fib_four_short = _fib_overlap(five, four_range)
    fib_long = fib_h_long | fib_four_long
    fib_short = fib_h_short | fib_four_short

    bar_range = five.high - five.low
    body = (five.close - five.open).abs()
    displacement_long = (
        five.close.gt(five.open) & body.ge(.20 * five.atr14)
        & five.close.ge(five.low + .60 * bar_range)
    )
    displacement_short = (
        five.close.lt(five.open) & body.ge(.20 * five.atr14)
        & five.close.le(five.low + .40 * bar_range)
    )
    quality = (
        _valid(five)
        & pd.Series(_entry_window(five.index, windows), index=five.index)
        & five.atr14.gt(0) & bar_range.ge(.20 * five.atr14)
        & bar_range.le(2.00 * five.atr14)
    )

    reversal_long = bias_long & any_reversal_long & (fib_long | displacement_long)
    reversal_short = bias_short & any_reversal_short & (fib_short | displacement_short)
    continuation_long = bias_long & any_continuation_long & (fib_long | displacement_long)
    continuation_short = bias_short & any_continuation_short & (fib_short | displacement_short)
    raw_long = quality & (reversal_long | continuation_long)
    raw_short = quality & (reversal_short | continuation_short)
    group = five.segment
    long = raw_long & ~raw_long.groupby(group, sort=False).shift(1).fillna(False)
    short = raw_short & ~raw_short.groupby(group, sort=False).shift(1).fillna(False)
    chosen = long ^ short

    minimum_stop = .75 * five.atr14
    long_stop = pd.concat([five.low - .1, five.close - minimum_stop], axis=1).min(axis=1)
    short_stop = pd.concat([five.high + .1, five.close + minimum_stop], axis=1).max(axis=1)
    signals = pd.DataFrame(index=five.index[chosen])
    signals["side"] = np.where(long.loc[signals.index], 1, -1).astype(int)
    signals["stop"] = np.where(
        signals.side.eq(1), long_stop.loc[signals.index], short_stop.loc[signals.index]
    )
    signals["stop_distance"] = np.nan
    signals["hold_minutes"] = 240
    signals["instrument_id"] = five.loc[signals.index, "instrument_id"].astype(int)
    signals["signal_time"] = signals.index
    signals["source_available_at"] = signals.index
    signals["strategy_id"] = STRATEGY_ID
    signals.index.name = "prospective_fill_time"

    is_long = signals.side.eq(1)
    signal_reversal = pd.Series(False, index=signals.index)
    signal_reversal.loc[is_long] = reversal_long.reindex(signals.index[is_long]).fillna(False)
    signal_reversal.loc[~is_long] = reversal_short.reindex(signals.index[~is_long]).fillna(False)
    signals["entry_pattern"] = np.where(signal_reversal, "reversal", "continuation")

    relevant_flags = {}
    for name in events:
        long_flag = reversal_long_flags[name] | continuation_long_flags[name]
        short_flag = reversal_short_flags[name] | continuation_short_flags[name]
        flag = pd.Series(False, index=signals.index)
        flag.loc[is_long] = long_flag.reindex(signals.index[is_long]).fillna(False)
        flag.loc[~is_long] = short_flag.reindex(signals.index[~is_long]).fillna(False)
        relevant_flags[name] = flag
    signals["level_type"] = _first_level(relevant_flags, signals.index)
    signals["level_count"] = pd.concat(relevant_flags, axis=1).sum(axis=1).astype(int)
    signals["fib_confirmed"] = np.where(
        is_long, fib_long.reindex(signals.index), fib_short.reindex(signals.index)
    ).astype(bool)
    signals["displacement_confirmed"] = np.where(
        is_long, displacement_long.reindex(signals.index),
        displacement_short.reindex(signals.index),
    ).astype(bool)
    strict_four = pd.Series(
        np.where(is_long, four_long.reindex(signals.index),
                 four_short.reindex(signals.index)), index=signals.index,
    ).fillna(False).astype(bool)
    higher_level = signals.level_type.isin(["daily", "weekly", "monthly"])
    strength = (
        signals.fib_confirmed.astype(int)
        + signals.displacement_confirmed.astype(int)
        + strict_four.astype(int)
        + higher_level.astype(int)
        + signals.level_count.gt(1).astype(int)
        + signals.entry_pattern.eq("reversal").astype(int)
    )
    signals["strength_score"] = strength.astype(int)
    signals["desired_contracts"] = strength.clip(lower=1, upper=5).astype(int)
    tier_names = np.array(["starter", "qualified", "strong", "very_strong", "textbook"])
    signals["strength_tier"] = tier_names[signals.desired_contracts.to_numpy() - 1]
    signals["entry_reason"] = (
        "daily trend + active non-opposing 4h; " + signals.entry_pattern
        + " at " + signals.level_type
        + "; Fibonacci or displacement confirmation"
    )

    config = {
        "strategy_id": STRATEGY_ID, "name": STRATEGY_NAME,
        "version": "personal-confluence-flexible-2026-v1",
        "signal_timeframe": "5m", "hold_minutes": 240,
        "one_per_direction": False, "entry_timezone": "multi",
        "entry_windows": windows, "max_entries_per_ny_session": 1_000_000,
        "max_filled_entries_per_session": 1_000_000, "target_r": 3.0,
        "parameters": {
            "required_bias": "completed daily direction; completed 4h activity >= 0.15 efficiency and not opposite",
            "levels": list(context_frames),
            "patterns": ["level hit/sweep reversal", "breakout then retest within 12 completed 5m bars"],
            "confirmation": "50%-78.6% of latest completed 6h or 24-48h swing OR 5m displacement",
            "stop": "beyond trigger bar and at least 0.75 completed 5m ATR",
            "target": "fixed 3R from modeled next-open fill and initial stop",
            "sizing": "desired 1-5 from confluence; actual capped by active account cushion",
        },
    }
    diagnostics = {
        "signal_count": len(signals),
        "long_signals": int(signals.side.eq(1).sum()),
        "short_signals": int(signals.side.eq(-1).sum()),
        "reversals": int(signals.entry_pattern.eq("reversal").sum()),
        "continuations": int(signals.entry_pattern.eq("continuation").sum()),
        "desired_quantity_counts": {
            str(int(key)): int(value)
            for key, value in signals.desired_contracts.value_counts().sort_index().items()
        },
        "level_counts": {
            str(key): int(value)
            for key, value in signals.level_type.value_counts().items()
        },
    }
    return {
        "signals": signals[SIGNAL_COLUMNS + EXTRA_SIGNAL_COLUMNS],
        "config": config, "diagnostics": diagnostics,
    }, {**context_frames, "four_hour_trend": four_context,
        "hourly_impulse": _hourly_impulse_context(market["1h"])}

