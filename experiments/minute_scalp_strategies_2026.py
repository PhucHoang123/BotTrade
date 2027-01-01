"""Frozen one-minute MGC scalp candidates for London and New York.

The candidates represent different hypotheses rather than a parameter grid:

* VWAP/EMA trend pullback, adapted from a published gold framework.
* VWAP exhaustion reversion in a flat EMA regime.
* Twenty-minute liquidity sweep and reclaim.
* Twenty-minute momentum breakout with trend and volume confirmation.

Every signal is formed from a completed one-minute candle and is indexed at the
next minute open.  The module does not select a winner or tune parameters.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


NY = "America/New_York"
ENTRY_WINDOWS = (
    {"timezone": "Europe/London", "start": 8 * 60, "end": 11 * 60,
     "label": "London 08:00-11:00"},
    {"timezone": NY, "start": 7 * 60, "end": 14 * 60,
     "label": "New York 07:00-14:00"},
)
SIGNAL_COLUMNS = [
    "side", "stop", "stop_distance", "hold_minutes", "target_r",
    "entry_reason", "instrument_id", "signal_time", "source_available_at",
    "strategy_id", "regime_id",
]

STRATEGIES = {
    "VWAP_EMA_PULLBACK": {
        "name": "VWAP + EMA trend pullback",
        "target_r": 1.5,
        "hold_minutes": 20,
        "description": (
            "EMA50 pullback rejection aligned with EMA200 slope and futures-"
            "session VWAP"
        ),
    },
    "VWAP_EXHAUSTION": {
        "name": "Flat-regime VWAP exhaustion reversion",
        "target_r": 1.0,
        "hold_minutes": 15,
        "description": (
            "Two-sigma VWAP excursion and close-back in a flat EMA regime"
        ),
    },
    "SWEEP_RECLAIM": {
        "name": "Twenty-minute liquidity sweep reclaim",
        "target_r": 1.5,
        "hold_minutes": 15,
        "description": (
            "Sweep of the prior 20-minute extreme followed by a wick reclaim"
        ),
    },
    "MOMENTUM_BREAKOUT": {
        "name": "Trend and volume momentum breakout",
        "target_r": 1.5,
        "hold_minutes": 20,
        "description": (
            "Twenty-minute breakout with EMA stack, displacement, and volume"
        ),
    },
}


def _validate(minute: pd.DataFrame) -> pd.DataFrame:
    required = {"open", "high", "low", "close", "volume", "instrument_id", "eligible"}
    missing = sorted(required - set(minute.columns))
    if missing:
        raise ValueError(f"Minute data missing columns: {missing}")
    if not isinstance(minute.index, pd.DatetimeIndex) or minute.index.tz is None:
        raise ValueError("Minute data needs a timezone-aware index")
    if minute.empty or minute.index.has_duplicates or not minute.index.is_monotonic_increasing:
        raise ValueError("Minute data needs a nonempty unique increasing index")
    result = minute.copy()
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


def _session_labels(index: pd.DatetimeIndex) -> np.ndarray:
    local = index.tz_convert(NY)
    labels = (
        local.tz_localize(None).normalize()
        + pd.to_timedelta((local.hour >= 18).astype(int), unit="D")
    )
    return labels.strftime("%Y-%m-%d").to_numpy()


def _indicators(minute: pd.DataFrame) -> pd.DataFrame:
    frame = _validate(minute)
    eligible = frame.eligible.fillna(False).astype(bool)
    gap = frame.index.to_series().diff().ne(pd.Timedelta(minutes=1))
    roll = frame.instrument_id.ne(frame.instrument_id.shift())
    reset = gap | roll | ~eligible | ~eligible.shift(fill_value=False)
    frame["segment"] = reset.cumsum().to_numpy()
    group = frame.groupby("segment", sort=False)

    previous = group.close.shift(1)
    true_range = pd.concat(
        [frame.high - frame.low,
         (frame.high - previous).abs(),
         (frame.low - previous).abs()], axis=1,
    ).max(axis=1)
    frame["atr14"] = true_range.groupby(frame.segment, sort=False).transform(
        lambda values: values.rolling(14, min_periods=14).mean()
    )
    for span in (20, 50, 200):
        frame[f"ema{span}"] = group.close.transform(
            lambda values, span=span: values.ewm(
                span=span, adjust=False, min_periods=span
            ).mean()
        )
    frame["ema200_lag15"] = group.ema200.shift(15)
    frame["ema200_lag30"] = group.ema200.shift(30)
    frame["ema50_lag15"] = group.ema50.shift(15)
    frame["volume_median30"] = group.volume.transform(
        lambda values: values.rolling(30, min_periods=20).median()
    )
    frame["prior_high20"] = group.high.transform(
        lambda values: values.shift(1).rolling(20, min_periods=20).max()
    )
    frame["prior_low20"] = group.low.transform(
        lambda values: values.shift(1).rolling(20, min_periods=20).min()
    )

    delta = group.close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta.clip(upper=0))
    avg_gain = gain.groupby(frame.segment, sort=False).transform(
        lambda values: values.rolling(2, min_periods=2).mean()
    )
    avg_loss = loss.groupby(frame.segment, sort=False).transform(
        lambda values: values.rolling(2, min_periods=2).mean()
    )
    ratio = avg_gain / avg_loss.replace(0, np.nan)
    frame["rsi2"] = (100 - 100 / (1 + ratio)).where(avg_loss.ne(0), 100.0)
    frame.loc[avg_gain.eq(0) & avg_loss.eq(0), "rsi2"] = 50.0
    frame["rsi2_lag1"] = frame.groupby("segment", sort=False).rsi2.shift(1)

    typical = (frame.high + frame.low + frame.close) / 3.0
    volume = frame.volume.clip(lower=0).astype(float)
    session = _session_labels(frame.index)
    vwap_group = pd.Series(
        list(zip(session, frame.instrument_id.to_numpy())), index=frame.index,
        dtype="object",
    )
    weighted = typical * volume
    weighted2 = typical.pow(2) * volume
    cumulative_volume = volume.groupby(vwap_group, sort=False).cumsum()
    cumulative_value = weighted.groupby(vwap_group, sort=False).cumsum()
    cumulative_value2 = weighted2.groupby(vwap_group, sort=False).cumsum()
    frame["vwap"] = cumulative_value / cumulative_volume.replace(0, np.nan)
    variance = cumulative_value2 / cumulative_volume.replace(0, np.nan) - frame.vwap.pow(2)
    frame["vwap_sigma"] = np.sqrt(variance.clip(lower=0))
    frame["session_date"] = session
    return frame


def _cooldown(raw: pd.Series, segments: pd.Series, bars: int = 10) -> pd.Series:
    prior = raw.groupby(segments, sort=False).transform(
        lambda values: values.shift(1).rolling(bars, min_periods=1).max()
    )
    return raw & ~prior.fillna(False).astype(bool)


def _quality(frame: pd.DataFrame) -> pd.Series:
    finite = frame[[
        "atr14", "ema20", "ema50", "ema200", "volume_median30",
        "prior_high20", "prior_low20", "vwap", "vwap_sigma",
    ]].notna().all(axis=1)
    return (
        frame.eligible.fillna(False).astype(bool)
        & pd.Series(_entry_window(frame.index), index=frame.index)
        & finite & frame.atr14.gt(0) & frame.volume_median30.gt(0)
    )


def _rules(frame: pd.DataFrame) -> dict[str, tuple[pd.Series, pd.Series]]:
    atr = frame.atr14
    bar_range = frame.high - frame.low
    body = (frame.close - frame.open).abs()
    lower_wick = np.minimum(frame.open, frame.close) - frame.low
    upper_wick = frame.high - np.maximum(frame.open, frame.close)
    quality = _quality(frame)

    trend_long = (
        frame.ema50.gt(frame.ema200)
        & frame.ema200.gt(frame.ema200_lag15)
        & frame.close.gt(frame.vwap)
    )
    trend_short = (
        frame.ema50.lt(frame.ema200)
        & frame.ema200.lt(frame.ema200_lag15)
        & frame.close.lt(frame.vwap)
    )
    pullback_long = (
        trend_long & frame.low.le(frame.ema50 + .10 * atr)
        & frame.close.ge(frame.ema50 + .05 * atr)
        & frame.close.gt(frame.open)
        & frame.volume.ge(.80 * frame.volume_median30)
    )
    pullback_short = (
        trend_short & frame.high.ge(frame.ema50 - .10 * atr)
        & frame.close.le(frame.ema50 - .05 * atr)
        & frame.close.lt(frame.open)
        & frame.volume.ge(.80 * frame.volume_median30)
    )

    flat = (
        (frame.ema20 - frame.ema50).abs().le(.75 * atr)
        & (frame.ema50 - frame.ema50_lag15).abs().le(.35 * atr)
        & frame.vwap_sigma.ge(.15 * atr)
    )
    exhaustion_long = (
        flat & frame.low.le(frame.vwap - 1.75 * frame.vwap_sigma)
        & frame.close.ge(frame.vwap - 1.25 * frame.vwap_sigma)
        & frame.close.gt(frame.open) & frame.rsi2_lag1.le(20)
    )
    exhaustion_short = (
        flat & frame.high.ge(frame.vwap + 1.75 * frame.vwap_sigma)
        & frame.close.le(frame.vwap + 1.25 * frame.vwap_sigma)
        & frame.close.lt(frame.open) & frame.rsi2_lag1.ge(80)
    )

    sweep_long = (
        frame.low.lt(frame.prior_low20 - .05 * atr)
        & frame.close.gt(frame.prior_low20)
        & lower_wick.ge(.45 * bar_range)
        & frame.volume.ge(1.20 * frame.volume_median30)
        & frame.close.ge(frame.ema200 - .50 * atr)
    )
    sweep_short = (
        frame.high.gt(frame.prior_high20 + .05 * atr)
        & frame.close.lt(frame.prior_high20)
        & upper_wick.ge(.45 * bar_range)
        & frame.volume.ge(1.20 * frame.volume_median30)
        & frame.close.le(frame.ema200 + .50 * atr)
    )

    breakout_long = (
        frame.close.gt(frame.prior_high20 + .05 * atr)
        & frame.ema20.gt(frame.ema50) & frame.ema50.gt(frame.ema200)
        & frame.ema200.gt(frame.ema200_lag15)
        & bar_range.ge(1.00 * atr) & body.ge(.60 * bar_range)
        & frame.close.ge(frame.low + .80 * bar_range)
        & frame.volume.ge(1.30 * frame.volume_median30)
    )
    breakout_short = (
        frame.close.lt(frame.prior_low20 - .05 * atr)
        & frame.ema20.lt(frame.ema50) & frame.ema50.lt(frame.ema200)
        & frame.ema200.lt(frame.ema200_lag15)
        & bar_range.ge(1.00 * atr) & body.ge(.60 * bar_range)
        & frame.close.le(frame.low + .20 * bar_range)
        & frame.volume.ge(1.30 * frame.volume_median30)
    )

    return {
        "VWAP_EMA_PULLBACK": (quality & pullback_long, quality & pullback_short),
        "VWAP_EXHAUSTION": (quality & exhaustion_long, quality & exhaustion_short),
        "SWEEP_RECLAIM": (quality & sweep_long, quality & sweep_short),
        "MOMENTUM_BREAKOUT": (quality & breakout_long, quality & breakout_short),
    }


def _candidate(frame: pd.DataFrame, strategy_id: str,
               raw_long: pd.Series, raw_short: pd.Series) -> dict:
    spec = STRATEGIES[strategy_id]
    long = _cooldown(raw_long, frame.segment)
    short = _cooldown(raw_short, frame.segment)
    chosen = long ^ short
    fill_allowed = pd.Series(
        _entry_window(frame.index + pd.Timedelta(minutes=1)), index=frame.index
    )
    chosen &= fill_allowed
    signal_rows = frame.loc[chosen].copy()
    sides = pd.Series(
        np.where(long.loc[signal_rows.index], 1, -1),
        index=signal_rows.index, dtype=int,
    )

    minimum = .75 * signal_rows.atr14
    long_stop = pd.concat(
        [signal_rows.low - .1, signal_rows.close - minimum], axis=1
    ).min(axis=1)
    short_stop = pd.concat(
        [signal_rows.high + .1, signal_rows.close + minimum], axis=1
    ).max(axis=1)
    if strategy_id == "MOMENTUM_BREAKOUT":
        minimum = .90 * signal_rows.atr14
        long_stop = pd.concat(
            [signal_rows.low - .1, signal_rows.close - minimum], axis=1
        ).min(axis=1)
        short_stop = pd.concat(
            [signal_rows.high + .1, signal_rows.close + minimum], axis=1
        ).max(axis=1)

    fill_index = signal_rows.index + pd.Timedelta(minutes=1)
    signals = pd.DataFrame(index=fill_index)
    signals.index.name = "prospective_fill_time"
    signals["side"] = sides.to_numpy()
    signals["stop"] = np.where(sides.eq(1), long_stop, short_stop)
    signals["stop_distance"] = np.nan
    signals["hold_minutes"] = int(spec["hold_minutes"])
    signals["target_r"] = float(spec["target_r"])
    signals["entry_reason"] = spec["description"]
    signals["instrument_id"] = signal_rows.instrument_id.astype(int).to_numpy()
    signals["signal_time"] = fill_index
    signals["source_available_at"] = fill_index
    signals["strategy_id"] = strategy_id
    signals["regime_id"] = strategy_id
    signals = signals.loc[~signals.index.duplicated(keep="first")].sort_index()

    config = {
        "strategy_id": strategy_id,
        "name": spec["name"],
        "version": "mgc-minute-scalps-2026-v3",
        "signal_timeframe": "1m",
        "entry_windows": [dict(item) for item in ENTRY_WINDOWS],
        "target_r": float(spec["target_r"]),
        "one_per_direction": False,
        "max_entries_per_ny_session": 1_000_000,
        "parameters": {
            "hold_minutes": int(spec["hold_minutes"]),
            "cooldown_minutes": 10,
            "position": "one MGC contract in research and evaluation tests",
            "description": spec["description"],
        },
    }
    return {
        "signals": signals[SIGNAL_COLUMNS],
        "config": config,
        "diagnostics": {
            "raw_long": int(raw_long.sum()),
            "raw_short": int(raw_short.sum()),
            "signals": len(signals),
            "long_signals": int(signals.side.eq(1).sum()),
            "short_signals": int(signals.side.eq(-1).sum()),
        },
    }


def build_candidates(minute: pd.DataFrame) -> dict[str, dict]:
    frame = _indicators(minute)
    rules = _rules(frame)
    return {
        strategy_id: _candidate(frame, strategy_id, long, short)
        for strategy_id, (long, short) in rules.items()
    }

