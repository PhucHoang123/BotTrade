"""Frequent, causal MGC technical scalper for London and New York.

The completed five-minute chart supplies a modest trend regime.  A completed
one-minute candle triggers after a short pullback to its EMA20 and a continuation
break.  The rule deliberately avoids daily/weekly confluence and rare ICT
patterns.  It can signal repeatedly, subject only to a five-minute same-direction
cooldown; execution still permits only one open position at a time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


STRATEGY_ID = "FREQUENT_TECHNICAL_PULLBACK"
STRATEGY_NAME = "5m trend + 1m EMA/VWAP pullback scalp"
TARGET_R = 1.25
HOLD_MINUTES = 12
COOLDOWN_MINUTES = 5
ENTRY_WINDOWS = (
    {"timezone": "Europe/London", "start": 8 * 60, "end": 11 * 60,
     "label": "London 08:00-11:00"},
    {"timezone": "America/New_York", "start": 7 * 60, "end": 14 * 60,
     "label": "New York 07:00-14:00"},
)
SIGNAL_COLUMNS = [
    "side", "stop", "stop_distance", "hold_minutes", "target_r",
    "entry_reason", "instrument_id", "signal_time", "source_available_at",
    "strategy_id", "regime_id", "frozen_atr", "entry_pattern",
]


def _validate(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    required = {"open", "high", "low", "close", "instrument_id", "eligible"}
    if label == "minute":
        required.add("volume")
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{label} data missing columns: {missing}")
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
        raise ValueError(f"{label} data needs a timezone-aware index")
    if frame.empty or frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError(f"{label} data needs a nonempty unique increasing index")
    result = frame.copy()
    result.index = result.index.tz_convert("UTC").as_unit("ns")
    return result


def _entry_window(index: pd.DatetimeIndex) -> np.ndarray:
    allowed = np.zeros(len(index), dtype=bool)
    for window in ENTRY_WINDOWS:
        local = index.tz_convert(window["timezone"])
        clock = local.hour * 60 + local.minute
        allowed |= (
            (local.dayofweek < 5)
            & (clock >= window["start"])
            & (clock < window["end"])
        )
    return allowed


def _session_dates(index: pd.DatetimeIndex) -> np.ndarray:
    local = index.tz_convert("America/New_York")
    dates = (
        local.tz_localize(None).normalize()
        + pd.to_timedelta((local.hour >= 18).astype(int), unit="D")
    )
    return dates.strftime("%Y-%m-%d").to_numpy()


def _minute_features(minute: pd.DataFrame) -> pd.DataFrame:
    frame = _validate(minute, "minute")
    eligible = frame.eligible.fillna(False).astype(bool)
    gap = frame.index.to_series().diff().ne(pd.Timedelta(minutes=1))
    roll = frame.instrument_id.ne(frame.instrument_id.shift())
    reset = gap | roll | ~eligible | ~eligible.shift(fill_value=False)
    frame["segment"] = reset.cumsum().to_numpy()
    group = frame.groupby("segment", sort=False)

    previous = group.close.shift(1)
    true_range = pd.concat([
        frame.high - frame.low,
        (frame.high - previous).abs(),
        (frame.low - previous).abs(),
    ], axis=1).max(axis=1)
    frame["atr14"] = true_range.groupby(frame.segment, sort=False).transform(
        lambda values: values.rolling(14, min_periods=14).mean()
    )
    for span in (8, 20):
        frame[f"ema{span}"] = group.close.transform(
            lambda values, span=span: values.ewm(
                span=span, adjust=False, min_periods=span
            ).mean()
        )
    frame["volume_median30"] = group.volume.transform(
        lambda values: values.shift(1).rolling(30, min_periods=20).median()
    )
    frame["prior_high"] = group.high.shift(1)
    frame["prior_low"] = group.low.shift(1)
    frame["pullback_low4"] = group.low.transform(
        lambda values: values.rolling(4, min_periods=2).min()
    )
    frame["pullback_high4"] = group.high.transform(
        lambda values: values.rolling(4, min_periods=2).max()
    )
    frame["ema_touch_long"] = (
        frame.low.le(frame.ema20 + .20 * frame.atr14)
    ).groupby(frame.segment, sort=False).transform(
        lambda values: values.rolling(4, min_periods=1).max().astype(bool)
    )
    frame["ema_touch_short"] = (
        frame.high.ge(frame.ema20 - .20 * frame.atr14)
    ).groupby(frame.segment, sort=False).transform(
        lambda values: values.rolling(4, min_periods=1).max().astype(bool)
    )

    typical = (frame.high + frame.low + frame.close) / 3.0
    volume = frame.volume.clip(lower=0).astype(float)
    keys = pd.Series(
        list(zip(_session_dates(frame.index), frame.instrument_id.to_numpy())),
        index=frame.index, dtype="object",
    )
    cumulative_volume = volume.groupby(keys, sort=False).cumsum()
    frame["vwap"] = (typical * volume).groupby(keys, sort=False).cumsum().div(
        cumulative_volume.replace(0, np.nan)
    )
    return frame


def _align_five_minute(frame: pd.DataFrame, five: pd.DataFrame) -> pd.DataFrame:
    context = _validate(five, "five-minute")
    required = {"ema20", "ema50", "atr14", "segment", "available_at"}
    missing = sorted(required - set(context.columns))
    if missing:
        raise ValueError(f"five-minute data missing columns: {missing}")
    context["available_at"] = pd.DatetimeIndex(
        pd.to_datetime(context.available_at, utc=True)
    ).as_unit("ns")
    context["ema20_lag3"] = context.groupby("segment", sort=False).ema20.shift(3)
    right = context[[
        "instrument_id", "eligible", "close", "ema20", "ema50", "ema20_lag3",
        "atr14", "available_at",
    ]].copy()
    right = right.rename(columns={
        "instrument_id": "five_instrument_id", "eligible": "five_eligible",
        "close": "five_close", "ema20": "five_ema20", "ema50": "five_ema50",
        "atr14": "five_atr14", "available_at": "five_available_at",
    }).reset_index(drop=True).sort_values("five_available_at")
    left = pd.DataFrame({
        "decision_time": frame.index + pd.Timedelta(minutes=1),
        "row_number": np.arange(len(frame)),
    })
    aligned = pd.merge_asof(
        left.sort_values("decision_time"), right,
        left_on="decision_time", right_on="five_available_at",
        direction="backward", tolerance=pd.Timedelta(minutes=10),
    ).sort_values("row_number")
    aligned.index = frame.index
    return aligned


def _cooldown(raw: pd.Series, segments: pd.Series) -> pd.Series:
    prior = raw.groupby(segments, sort=False).transform(
        lambda values: values.shift(1).rolling(
            COOLDOWN_MINUTES, min_periods=1
        ).max()
    )
    return raw & ~prior.fillna(False).astype(bool)


def build_candidate(minute: pd.DataFrame, five: pd.DataFrame) -> dict:
    """Build frozen next-open signals without calculating trade P/L."""
    frame = _minute_features(minute)
    aligned = _align_five_minute(frame, five)
    for column in aligned.columns:
        if column not in {"decision_time", "row_number"}:
            frame[column] = aligned[column]

    decision_time = frame.index + pd.Timedelta(minutes=1)
    same_contract = frame.instrument_id.eq(frame.five_instrument_id)
    finite = frame[[
        "atr14", "ema8", "ema20", "volume_median30", "vwap",
        "prior_high", "prior_low", "five_close", "five_ema20",
        "five_ema50", "ema20_lag3", "five_atr14",
    ]].notna().all(axis=1)
    quality = (
        frame.eligible.fillna(False).astype(bool)
        & frame.five_eligible.fillna(False).astype(bool)
        & same_contract & finite & frame.atr14.gt(0) & frame.five_atr14.gt(0)
        & frame.volume_median30.gt(0)
        & pd.Series(_entry_window(decision_time), index=frame.index)
    )

    five_long = (
        frame.five_ema20.gt(frame.five_ema50)
        & frame.five_close.gt(frame.five_ema20)
        & (frame.five_ema20 - frame.ema20_lag3).ge(.05 * frame.five_atr14)
        & (frame.five_ema20 - frame.five_ema50).ge(.10 * frame.five_atr14)
    )
    five_short = (
        frame.five_ema20.lt(frame.five_ema50)
        & frame.five_close.lt(frame.five_ema20)
        & (frame.ema20_lag3 - frame.five_ema20).ge(.05 * frame.five_atr14)
        & (frame.five_ema50 - frame.five_ema20).ge(.10 * frame.five_atr14)
    )
    bar_range = frame.high - frame.low
    body = (frame.close - frame.open).abs()
    volume_ok = frame.volume.ge(.70 * frame.volume_median30)
    candle_ok = body.ge(.20 * frame.atr14) & bar_range.gt(0)
    long_trigger = (
        five_long & frame.ema8.ge(frame.ema20) & frame.close.gt(frame.vwap)
        & frame.ema_touch_long & frame.close.gt(frame.prior_high)
        & frame.close.gt(frame.open) & candle_ok & volume_ok
        & frame.close.ge(frame.low + .65 * bar_range)
    )
    short_trigger = (
        five_short & frame.ema8.le(frame.ema20) & frame.close.lt(frame.vwap)
        & frame.ema_touch_short & frame.close.lt(frame.prior_low)
        & frame.close.lt(frame.open) & candle_ok & volume_ok
        & frame.close.le(frame.low + .35 * bar_range)
    )
    raw_long = quality & long_trigger
    raw_short = quality & short_trigger
    long = _cooldown(raw_long, frame.segment)
    short = _cooldown(raw_short, frame.segment)
    chosen = long ^ short

    rows = frame.loc[chosen].copy()
    sides = pd.Series(np.where(long.loc[rows.index], 1, -1), index=rows.index)
    minimum = .65 * rows.atr14
    long_stop = pd.concat([rows.pullback_low4 - .1, rows.close - minimum], axis=1).min(axis=1)
    short_stop = pd.concat([rows.pullback_high4 + .1, rows.close + minimum], axis=1).max(axis=1)
    stop = pd.Series(np.where(sides.eq(1), long_stop, short_stop), index=rows.index)
    signal_distance = (rows.close - stop) * sides
    rows = rows.loc[signal_distance.le(2.50 * rows.atr14) & signal_distance.gt(0)]
    sides = sides.loc[rows.index]
    stop = stop.loc[rows.index]

    fill_index = rows.index + pd.Timedelta(minutes=1)
    signals = pd.DataFrame(index=fill_index)
    signals.index.name = "prospective_fill_time"
    signals["side"] = sides.astype(int).to_numpy()
    signals["stop"] = stop.to_numpy()
    signals["stop_distance"] = np.nan
    signals["hold_minutes"] = HOLD_MINUTES
    signals["target_r"] = TARGET_R
    signals["entry_reason"] = (
        "completed 5m EMA20/EMA50 trend; 1m EMA20 pullback; VWAP-aligned "
        "continuation break"
    )
    signals["instrument_id"] = rows.instrument_id.astype(int).to_numpy()
    signals["signal_time"] = fill_index
    signals["source_available_at"] = fill_index
    signals["strategy_id"] = STRATEGY_ID
    signals["regime_id"] = np.where(sides.eq(1), "5m_uptrend", "5m_downtrend")
    signals["frozen_atr"] = rows.atr14.to_numpy()
    signals["entry_pattern"] = "one_minute_ema_vwap_pullback"
    signals = signals.loc[~signals.index.duplicated(keep="first")].sort_index()

    return {
        "signals": signals[SIGNAL_COLUMNS],
        "config": {
            "strategy_id": STRATEGY_ID,
            "name": STRATEGY_NAME,
            "version": "frequent-technical-scalper-2026-v1",
            "signal_timeframe": "1m",
            "context_timeframe": "5m completed bars",
            "entry_windows": [dict(window) for window in ENTRY_WINDOWS],
            "target_r": TARGET_R,
            "one_per_direction": False,
            "max_entries_per_ny_session": 1_000_000,
            "parameters": {
                "hold_minutes": HOLD_MINUTES,
                "cooldown_minutes": COOLDOWN_MINUTES,
                "contracts": 1,
                "account_safeguards": False,
                "adaptive_scaling": False,
            },
        },
        "diagnostics": {
            "raw_long": int(raw_long.sum()),
            "raw_short": int(raw_short.sum()),
            "signals_before_stop_width": int(chosen.sum()),
            "signals": len(signals),
            "long_signals": int(signals.side.eq(1).sum()),
            "short_signals": int(signals.side.eq(-1).sum()),
        },
    }
