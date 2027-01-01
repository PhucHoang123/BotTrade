"""One causal MGC setup built from the user's discretionary trading process.

The setup looks for a higher-timeframe trend, a pullback into the 50%-78.6%
zone of a completed 48-hour swing, and a sweep/reclaim of a completed daily,
weekly, or monthly boundary.  Signals form on a completed 5-minute bar and are
filled by the shared engine at the next observed one-minute open.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.key_level_strategies_2026 import (
    SIGNAL_COLUMNS,
    _align_by_contract,
    _entry_window,
    _valid,
    build_level_context,
)


STRATEGY_ID = "KL_CONFLUENCE"
STRATEGY_NAME = "HTF trend + key-level reaction + Fibonacci reclaim"
ENTRY_WINDOWS = [
    {"timezone": "Europe/London", "start": 480, "end": 660,
     "label": "London 08:00-11:00"},
    {"timezone": "America/New_York", "start": 420, "end": 840,
     "label": "New York 07:00-14:00"},
]


def _four_hour_context(four: pd.DataFrame) -> pd.DataFrame:
    """Completed 4h trend and rolling swing; calculations reset at gaps/rolls."""
    frame = four.copy()
    group_key = "segment" if "segment" in frame.columns else "instrument_id"
    group = frame.groupby(group_key, sort=False)
    valid = _valid(frame)

    frame["ema_fast"] = group.close.transform(
        lambda values: values.ewm(span=8, adjust=False, min_periods=8).mean()
    )
    frame["ema_slow"] = group.close.transform(
        lambda values: values.ewm(span=21, adjust=False, min_periods=21).mean()
    )
    frame["ema_fast_lag2"] = group.ema_fast.shift(2)
    frame["close_lag3"] = group.close.shift(3)
    frame["swing_high"] = group.high.transform(
        lambda values: values.rolling(12, min_periods=12).max()
    )
    frame["swing_low"] = group.low.transform(
        lambda values: values.rolling(12, min_periods=12).min()
    )
    frame["path"] = group.close.transform(
        lambda values: values.diff().abs().rolling(6, min_periods=6).sum()
    )
    frame["net_move"] = (frame.close - group.close.shift(6)).abs()
    frame["efficiency"] = frame.net_move.div(frame.path.where(frame.path.gt(0)))

    valid21 = group.eligible.transform(
        lambda values: values.fillna(False).astype(int)
        .rolling(21, min_periods=21).sum().eq(21)
    )
    frame["trend_long"] = (
        valid & valid21
        & frame.close.gt(frame.ema_fast)
        & frame.ema_fast.gt(frame.ema_slow)
        & frame.efficiency.ge(.15)
    )
    frame["trend_short"] = (
        valid & valid21
        & frame.close.lt(frame.ema_fast)
        & frame.ema_fast.lt(frame.ema_slow)
        & frame.efficiency.ge(.15)
    )
    columns = [
        "instrument_id", "swing_high", "swing_low", "trend_long",
        "trend_short", "efficiency",
    ]
    return frame.loc[valid & valid21, columns].copy()


def _sweep(five: pd.DataFrame, aligned: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    previous_close = five.groupby("segment", sort=False).close.shift(1)
    proximity = .25 * five.atr14
    reclaim = .10 * five.atr14
    long = (
        previous_close.gt(aligned.low)
        & five.low.le(aligned.low + proximity)
        & five.close.ge(aligned.low + reclaim)
    )
    short = (
        previous_close.lt(aligned.high)
        & five.high.ge(aligned.high - proximity)
        & five.close.le(aligned.high - reclaim)
    )
    return long.fillna(False), short.fillna(False)


def build_candidate(market: dict, entry_windows=None) -> tuple[dict, dict]:
    """Build the single confluence candidate and return diagnostic contexts."""
    windows = [dict(item) for item in (entry_windows or ENTRY_WINDOWS)]
    five = market["5m"].copy()
    levels = build_level_context(market)

    four_context = _four_hour_context(market["4h"])
    four = _align_by_contract(five, four_context, max_age_days=1)
    daily = _align_by_contract(five, levels["daily"], max_age_days=4)
    weekly = _align_by_contract(five, levels["weekly"], max_age_days=11)
    monthly = _align_by_contract(five, levels["monthly"], max_age_days=40)

    daily_long = daily.trend_long.fillna(False).astype(bool)
    daily_short = daily.trend_short.fillna(False).astype(bool)
    four_long = four.trend_long.fillna(False).astype(bool)
    four_short = four.trend_short.fillna(False).astype(bool)
    four_active = four.efficiency.fillna(0).ge(.15)
    # Daily is the directional anchor.  Four-hour structure must be active and
    # may agree or be neutral, but it may not point directly against the trade.
    bias_long = daily_long & four_active & ~four_short
    bias_short = daily_short & four_active & ~four_long

    level_frames = {"monthly": monthly, "weekly": weekly, "daily": daily}
    level_long, level_short = {}, {}
    for label, aligned in level_frames.items():
        level_long[label], level_short[label] = _sweep(five, aligned)

    any_level_long = level_long["monthly"] | level_long["weekly"] | level_long["daily"]
    any_level_short = level_short["monthly"] | level_short["weekly"] | level_short["daily"]

    span = four.swing_high - four.swing_low
    fib_long_low = four.swing_high - .786 * span
    fib_long_high = four.swing_high - .500 * span
    fib_short_low = four.swing_low + .500 * span
    fib_short_high = four.swing_low + .786 * span
    tolerance = .15 * five.atr14
    fib_long = (
        span.gt(0)
        & five.low.le(fib_long_high + tolerance)
        & five.high.ge(fib_long_low - tolerance)
        & five.close.ge(fib_long_low)
    )
    fib_short = (
        span.gt(0)
        & five.high.ge(fib_short_low - tolerance)
        & five.low.le(fib_short_high + tolerance)
        & five.close.le(fib_short_high)
    )

    bar_range = five.high - five.low
    body = (five.close - five.open).abs()
    bullish_displacement = (
        five.close.gt(five.open)
        & body.ge(.20 * five.atr14)
        & five.close.ge(five.low + .60 * bar_range)
    )
    bearish_displacement = (
        five.close.lt(five.open)
        & body.ge(.20 * five.atr14)
        & five.close.le(five.low + .40 * bar_range)
    )
    quality = (
        _valid(five)
        & pd.Series(_entry_window(five.index, windows), index=five.index)
        & five.atr14.gt(0)
        & bar_range.ge(.35 * five.atr14)
        & bar_range.le(1.75 * five.atr14)
    )
    long = quality & bias_long & any_level_long & fib_long & bullish_displacement
    short = quality & bias_short & any_level_short & fib_short & bearish_displacement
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
    signals["entry_reason"] = (
        "daily trend + active non-opposing 4h structure; completed D/W/M boundary hit or sweep; "
        "48h 50%-78.6% Fibonacci overlap; 5m displacement reclaim"
    )
    signals["instrument_id"] = five.loc[signals.index, "instrument_id"].astype(int)
    signals["signal_time"] = signals.index
    signals["source_available_at"] = signals.index
    signals["strategy_id"] = STRATEGY_ID
    signals.index.name = "prospective_fill_time"

    for label in ("monthly", "weekly", "daily"):
        mask = (level_long[label] | level_short[label]).reindex(signals.index).fillna(False)
        signals[f"swept_{label}"] = mask.astype(bool)

    config = {
        "strategy_id": STRATEGY_ID,
        "name": STRATEGY_NAME,
        "version": "personal-confluence-2026-v1",
        "signal_timeframe": "5m",
        "hold_minutes": 240,
        "one_per_direction": False,
        "entry_timezone": "multi",
        "entry_windows": windows,
        "max_entries_per_ny_session": 1_000_000,
        "max_filled_entries_per_session": 1_000_000,
        "target_r": 3.0,
        "parameters": {
            "trend": "completed daily 5-session direction; completed 4h structure must be active and not opposite",
            "range_filter": "4h six-bar directional efficiency >= 0.15",
            "key_level": "hit or sweep within 0.25 ATR of a prior completed daily, weekly, or monthly boundary, then reject by 0.10 ATR",
            "fibonacci": "5m trigger overlaps 50%-78.6% of the completed rolling 12x4h range, with 0.15 ATR tolerance",
            "confirmation": "5m body >= 0.20 ATR and close in final 40% of rejection-bar range",
            "stop": "beyond rejection bar and at least 0.75 completed 5m ATR",
            "target": "fixed 3R from modeled next-open fill and initial stop",
            "frequency": "no daily or direction cap; one open position at a time",
        },
    }
    study = pd.Series(
        (five.index >= pd.Timestamp("2026-01-01", tz="UTC"))
        & (five.index < pd.Timestamp("2026-10-14", tz="UTC")),
        index=five.index,
    )
    diagnostics = {
        "signal_count": len(signals),
        "long_signals": int(signals.side.eq(1).sum()),
        "short_signals": int(signals.side.eq(-1).sum()),
        "daily_sweeps": int(signals.swept_daily.sum()) if len(signals) else 0,
        "weekly_sweeps": int(signals.swept_weekly.sum()) if len(signals) else 0,
        "monthly_sweeps": int(signals.swept_monthly.sum()) if len(signals) else 0,
        "study_quality_bars": int((study & quality).sum()),
        "study_bias_bars": int((study & (bias_long | bias_short)).sum()),
        "study_level_sweeps": int((study & (any_level_long | any_level_short)).sum()),
        "study_fib_overlap_bars": int((study & (fib_long | fib_short)).sum()),
        "study_bias_sweep": int((study & ((bias_long & any_level_long) | (bias_short & any_level_short))).sum()),
        "study_four_hour_sweep": int((study & ((four_long & any_level_long) | (four_short & any_level_short))).sum()),
        "study_daily_sweep": int((study & ((daily_long & any_level_long) | (daily_short & any_level_short))).sum()),
        "study_daily_sweep_fib": int((study & ((daily_long & any_level_long & fib_long) | (daily_short & any_level_short & fib_short))).sum()),
        "study_daily_sweep_displacement": int((study & ((daily_long & any_level_long & bullish_displacement) | (daily_short & any_level_short & bearish_displacement))).sum()),
        "study_daily_sweep_fib_displacement": int((study & ((daily_long & any_level_long & fib_long & bullish_displacement) | (daily_short & any_level_short & fib_short & bearish_displacement))).sum()),
        "study_four_hour_sweep_fib": int((study & ((four_long & any_level_long & fib_long) | (four_short & any_level_short & fib_short))).sum()),
        "study_four_hour_sweep_displacement": int((study & ((four_long & any_level_long & bullish_displacement) | (four_short & any_level_short & bearish_displacement))).sum()),
        "study_bias_sweep_fib": int((study & ((bias_long & any_level_long & fib_long) | (bias_short & any_level_short & fib_short))).sum()),
        "study_full_before_session_quality": int((study & ((bias_long & any_level_long & fib_long & bullish_displacement) | (bias_short & any_level_short & fib_short & bearish_displacement))).sum()),
    }
    return {
        "signals": signals[SIGNAL_COLUMNS + ["swept_monthly", "swept_weekly", "swept_daily"]],
        "config": config,
        "diagnostics": diagnostics,
    }, {"daily": levels["daily"], "weekly": levels["weekly"],
        "monthly": levels["monthly"], "four_hour": four_context}

