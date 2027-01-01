"""Edge-first MGC key-level hit/sweep strategy with one-minute execution.

The setup is deliberately narrow.  A completed prior-day or prior-week level
must be hit or swept while the completed one-hour EMA50 slope agrees.  The
one-minute rejection candle itself must close with reversal displacement and
at least median volume; entry is at the next minute open.

This module contains no account safeguards, sizing logic, or parameter search.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.key_level_strategies_2026 import (
    _align_by_contract,
    build_level_context,
)
from suite_data import assign_segments, seeded_average


NY = "America/New_York"
STRATEGY_ID = "EDGE_KEY_REACTION_1M"
STRATEGY_NAME = "Hourly-trend key-level hit/sweep and one-minute rejection"
ENTRY_WINDOWS = (
    {"timezone": "Europe/London", "start": 8 * 60, "end": 11 * 60,
     "label": "London 08:00-11:00"},
    {"timezone": NY, "start": 7 * 60, "end": 14 * 60,
     "label": "New York 07:00-14:00"},
)
SIGNAL_COLUMNS = [
    "side", "stop", "stop_distance", "hold_minutes", "target_r",
    "entry_reason", "instrument_id", "signal_time", "source_available_at",
    "strategy_id", "regime_id", "event_id", "arm_time", "frozen_atr",
]


def _validate_minute(minute: pd.DataFrame) -> None:
    required = {"open", "high", "low", "close", "volume", "instrument_id", "eligible"}
    missing = sorted(required - set(minute.columns))
    if missing:
        raise ValueError(f"Minute data missing columns: {missing}")
    if not isinstance(minute.index, pd.DatetimeIndex) or minute.index.tz is None:
        raise ValueError("Minute data needs a timezone-aware index")
    if minute.empty or minute.index.has_duplicates or not minute.index.is_monotonic_increasing:
        raise ValueError("Minute data needs a nonempty unique increasing index")


def _minute_features(minute: pd.DataFrame) -> pd.DataFrame:
    _validate_minute(minute)
    frame = minute.copy()
    frame.index = frame.index.tz_convert("UTC").as_unit("ns")
    frame["bar_start"] = frame.index
    frame["bar_end"] = frame.index + pd.Timedelta(minutes=1)
    frame["segment"] = assign_segments(frame)
    segment = frame.segment.to_numpy(dtype="int64")
    close = frame.close.to_numpy(dtype="float64")
    high = frame.high.to_numpy(dtype="float64")
    low = frame.low.to_numpy(dtype="float64")
    eligible = frame.eligible.fillna(False).to_numpy(dtype=bool)
    previous = np.roll(close, 1)
    continuing = np.r_[False, segment[1:] == segment[:-1]]
    true_range = np.where(
        continuing,
        np.maximum(high - low, np.maximum(abs(high - previous), abs(low - previous))),
        high - low,
    )
    frame["atr14"] = seeded_average(
        np.where(eligible, true_range, np.nan), segment, 14, 1 / 14
    )
    count = frame.groupby("segment", sort=False).cumcount()
    frame["prior_high5"] = frame.high.shift(1).rolling(5, min_periods=5).max().where(count >= 5)
    frame["prior_low5"] = frame.low.shift(1).rolling(5, min_periods=5).min().where(count >= 5)
    frame["volume_median20"] = (
        frame.volume.shift(1).rolling(20, min_periods=20).median().where(count >= 20)
    )
    return frame


def _session_identity(index: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    names = np.full(len(index), "", dtype=object)
    dates = np.full(len(index), "", dtype=object)
    inside = np.zeros(len(index), dtype=bool)
    for window in ENTRY_WINDOWS:
        local = index.tz_convert(window["timezone"])
        clock = local.hour * 60 + local.minute
        selected = (
            (local.dayofweek < 5)
            & (clock >= window["start"])
            & (clock < window["end"])
        )
        names[selected] = "London" if window["timezone"] == "Europe/London" else "New York"
        dates[selected] = local[selected].strftime("%Y-%m-%d")
        inside |= selected
    return names, dates, inside


def _latest_context(target: pd.DataFrame, context: pd.DataFrame,
                    max_age_minutes: int) -> tuple[pd.DataFrame, pd.Series]:
    """Align exactly the latest completed context bar without skipping invalid rows."""
    location = context.index.get_indexer(target.index, method="pad")
    safe = np.maximum(location, 0)
    latest = context.iloc[safe].copy()
    latest.index = target.index
    source = context.index.take(safe)
    age = target.index - source
    good = pd.Series(
        (location >= 0) & (age >= pd.Timedelta(0))
        & (age < pd.Timedelta(minutes=max_age_minutes)),
        index=target.index,
    )
    good &= (
        latest.eligible.fillna(False).astype(bool)
        & latest.instrument_id.astype("int64").eq(target.instrument_id.astype("int64"))
    )
    return latest, good


def _scan_signals(frame: pd.DataFrame, references: dict[str, pd.DataFrame],
                  bias_long: pd.Series, bias_short: pd.Series) -> tuple[pd.DataFrame, dict]:
    names, dates, inside = _session_identity(frame.index)
    valid = (
        frame.eligible.fillna(False).astype(bool)
        & frame.atr14.gt(0) & frame.volume_median20.gt(0)
        & frame.prior_high5.notna() & frame.prior_low5.notna()
        & pd.Series(inside, index=frame.index)
    )
    previous_close = frame.groupby("segment", sort=False).close.shift(1)
    bar_range = frame.high - frame.low
    lower_wick = np.minimum(frame.open, frame.close) - frame.low
    upper_wick = frame.high - np.maximum(frame.open, frame.close)
    proximity = np.maximum(.1, .10 * frame.atr14)
    reclaim = .05 * frame.atr14
    candidates: list[tuple[int, str, int, float]] = []
    raw_counts: dict[str, int] = {}

    for level_type in ("monthly", "weekly", "daily"):
        level = references[level_type]
        body = (frame.close - frame.open).abs()
        close_long = frame.close.ge(frame.low + .55 * bar_range)
        close_short = frame.close.le(frame.low + .45 * bar_range)
        volume_ok = frame.volume.ge(frame.volume_median20)
        long = (
            valid & bias_long & level.low.notna()
            & previous_close.ge(level.low - proximity)
            & frame.low.le(level.low + proximity)
            & frame.close.ge(level.low + reclaim)
            & lower_wick.ge(.25 * bar_range)
            & frame.close.gt(frame.open) & body.ge(.20 * frame.atr14)
            & close_long & volume_ok
        )
        short = (
            valid & bias_short & level.high.notna()
            & previous_close.le(level.high + proximity)
            & frame.high.ge(level.high - proximity)
            & frame.close.le(level.high - reclaim)
            & upper_wick.ge(.25 * bar_range)
            & frame.close.lt(frame.open) & body.ge(.20 * frame.atr14)
            & close_short & volume_ok
        )
        raw_counts[f"{level_type}_long_sweeps"] = int(long.sum())
        raw_counts[f"{level_type}_short_sweeps"] = int(short.sum())
        candidates.extend(
            (int(position), level_type, 1, float(level.low.iloc[position]))
            for position in np.flatnonzero(long.to_numpy())
        )
        candidates.extend(
            (int(position), level_type, -1, float(level.high.iloc[position]))
            for position in np.flatnonzero(short.to_numpy())
        )

    rank = {"monthly": 0, "weekly": 1, "daily": 2}
    candidates.sort(key=lambda item: (item[0], rank[item[1]], -item[2]))
    attempted: set[tuple] = set()
    rows: list[dict] = []
    armed = invalidated = 0
    index_ns = frame.index.as_unit("ns").asi8
    contracts = frame.instrument_id.to_numpy(dtype="int64")
    segments = frame.segment.to_numpy(dtype="int64")

    for i, level_type, side, level_price in candidates:
        key = (names[i], dates[i], int(contracts[i]), level_type, side)
        if key in attempted:
            continue
        attempted.add(key)
        armed += 1
        if i + 1 >= len(frame):
            invalidated += 1
            continue
        fill_position = i + 1
        if (
            index_ns[fill_position] - index_ns[i] != 60_000_000_000
            or segments[fill_position] != segments[i]
            or contracts[fill_position] != contracts[i]
            or names[fill_position] != names[i]
            or dates[fill_position] != dates[i]
        ):
            invalidated += 1
            continue
        atr = float(frame.atr14.iloc[i])
        sweep_extreme = float(frame.low.iloc[i] if side == 1 else frame.high.iloc[i])
        stop = (
            min(sweep_extreme - .1, float(frame.close.iloc[i]) - .75 * atr)
            if side == 1 else
            max(sweep_extreme + .1, float(frame.close.iloc[i]) + .75 * atr)
        )
        signal_distance = (float(frame.close.iloc[i]) - stop) * side
        if signal_distance <= 0 or signal_distance > 3.0 * atr:
            invalidated += 1
            continue
        fill_time = frame.index[fill_position]
        event_id = (
            f"{dates[i]}:{names[i]}:{level_type}:"
            f"{'long' if side == 1 else 'short'}"
        )
        rows.append({
            "prospective_fill_time": fill_time,
            "side": side, "stop": stop, "stop_distance": np.nan,
            "hold_minutes": 45, "target_r": 2.0,
            "entry_reason": (
                f"{level_type} {'low' if side == 1 else 'high'} hit/sweep rejection; "
                "1h EMA50 slope; 1m wick, displacement, and volume"
            ),
            "instrument_id": int(contracts[i]),
            "signal_time": fill_time, "source_available_at": fill_time,
            "strategy_id": STRATEGY_ID,
            "regime_id": f"{names[i]}:{level_type}",
            "event_id": event_id, "arm_time": frame.index[i],
            "frozen_atr": atr,
        })

    if rows:
        signals = pd.DataFrame(rows)
        signals["_rank"] = signals.regime_id.str.endswith("daily").astype(int)
        signals = signals.sort_values(
            ["prospective_fill_time", "_rank"], kind="mergesort"
        ).drop_duplicates("prospective_fill_time", keep="first")
        signals = signals.drop(columns="_rank").set_index("prospective_fill_time")
        signals.index = pd.DatetimeIndex(
            signals.index, name="prospective_fill_time"
        ).tz_convert("UTC").as_unit("ns")
    else:
        signals = pd.DataFrame(
            columns=SIGNAL_COLUMNS,
            index=pd.DatetimeIndex([], tz="UTC", name="prospective_fill_time"),
        )
    diagnostics = {
        **raw_counts, "armed_events": armed,
        "invalidated_events": invalidated, "signal_count": len(signals),
        "long_signals": int(signals.side.eq(1).sum()) if len(signals) else 0,
        "short_signals": int(signals.side.eq(-1).sum()) if len(signals) else 0,
    }
    return signals[SIGNAL_COLUMNS], diagnostics


def math_is_finite_positive(value: float) -> bool:
    return bool(np.isfinite(value) and value > 0)


def build_candidate(market: dict) -> dict:
    minute = _minute_features(market["minute"])
    levels = build_level_context(market)
    daily = _align_by_contract(minute, levels["daily"], max_age_days=4)
    weekly = _align_by_contract(minute, levels["weekly"], max_age_days=11)
    monthly = _align_by_contract(minute, levels["monthly"], max_age_days=40)
    hourly, hourly_good = _latest_context(minute, market["1h"], 60)
    fifteen, fifteen_good = _latest_context(minute, market["15m"], 15)
    daily_long = daily.trend_long.fillna(False).astype(bool)
    daily_short = daily.trend_short.fillna(False).astype(bool)
    # The completed one-hour EMA50 slope supplies the higher-timeframe direction.
    # Daily/15m hard gates were removed before P/L because the event population
    # was too sparse to estimate expectancy.
    hourly_slope_long = hourly_good & hourly.ema50.gt(hourly.ema50_lag5)
    hourly_slope_short = hourly_good & hourly.ema50.lt(hourly.ema50_lag5)
    fifteen_pullback_long = fifteen_good & fifteen.close.le(fifteen.ema20)
    fifteen_pullback_short = fifteen_good & fifteen.close.ge(fifteen.ema20)
    bias_long = hourly_slope_long
    bias_short = hourly_slope_short
    signals, diagnostics = _scan_signals(
        minute, {"daily": daily, "weekly": weekly, "monthly": monthly},
        bias_long, bias_short
    )
    config = {
        "strategy_id": STRATEGY_ID, "name": STRATEGY_NAME,
        "version": "edge-key-reaction-1m-v6", "signal_timeframe": "1m",
        "entry_windows": [dict(item) for item in ENTRY_WINDOWS],
        "target_r": 2.0, "one_per_direction": False,
        "max_entries_per_ny_session": 2,
        "parameters": {
            "levels": "latest completed prior-day, prior-week, and prior-month high/low, same contract",
            "bias": "completed 1h EMA50 slope; daily trend and 15m pullback are diagnostic context",
            "level_zone": "hit or sweep within 0.10x 1m ATR (minimum 0.1 point), then close at least 0.05 ATR away",
            "trigger": "the 1m rejection candle has >=0.20 ATR body, >=25% reversal wick, and at least median volume",
            "stop": "beyond event extreme and at least 0.75x 1m ATR; reject above 3 ATR",
            "hold": "45 minutes maximum", "entries": "one armed event per level/direction/session; engine maximum two fills per NY futures session",
            "position": "one MGC contract; no account safeguards",
            "pre_pnl_revision": "V1-V4 delayed-confirmation variants produced 0, 2, 8, and 9 five-year signals. V5 used 1h slope plus a strict sweep/reclaim and produced 34. V6 models the user's stated hit-or-sweep rule, adds monthly levels, and relaxes only rejection-candle thresholds. No V1-V5 P/L was calculated.",
        },
    }
    return {"signals": signals, "config": config, "diagnostics": diagnostics}

