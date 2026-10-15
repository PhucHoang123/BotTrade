"""Frozen S01-S06 research signals; all indices are completed-bar availability.

No orders, API calls, position state, or account policy live in this module.
The runner supplies deterministic, gap/roll-reset indicators and performs fills.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


NY = "America/New_York"
SIGNAL_COLUMNS = ["side", "stop", "stop_distance", "hold_minutes",
                  "entry_reason", "instrument_id", "signal_time",
                  "source_available_at"]


def _validate(frame: pd.DataFrame) -> None:
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
        raise ValueError("Candles require timezone-aware availability indices")
    if not frame.index.is_monotonic_increasing or frame.index.has_duplicates:
        raise ValueError("Candles must have unique increasing availability times")
    if "available_at" in frame:
        actual = pd.to_datetime(frame["available_at"], utc=True)
        if not np.array_equal(actual.array.asi8, frame.index.asi8):
            raise ValueError("Candle index must equal available_at")


def _window(frame, start=420, end=660, timezone=NY):
    local = frame.index.tz_convert(timezone)
    minute = local.hour * 60 + local.minute
    return pd.Series((local.dayofweek < 5) & (minute >= start) & (minute < end),
                     index=frame.index)


def _valid(frame):
    return frame["eligible"].fillna(False).astype(bool)


def _prior(frame, column, n=1):
    return frame.groupby("segment", sort=False)[column].shift(n)


def _rolling(frame, column, n, method, prior=False):
    # Segment IDs identify contiguous blocks. Mask the initial n-1 (or n prior)
    # observations, so the global rolling kernel never exposes another block.
    # This is equivalent to grouped rolling without a Python call per gap.
    values = frame[column].shift() if prior else frame[column]
    rolled = getattr(values.rolling(n, min_periods=n), method)()
    count = frame.groupby("segment", sort=False).cumcount()
    return rolled.where(count >= n - 1 + int(prior))


def _settings(name, timeframe="5m", hold=90, one=False, start=420, end=660,
              timezone=NY, **parameters):
    return dict(name=name, version="1.0", signal_timeframe=timeframe,
                hold_minutes=hold, one_per_direction=one,
                entry_timezone=timezone, entry_start_minute=start,
                entry_end_minute=end, max_entries_per_ny_session=2,
                target_r=2.0, parameters=parameters)


def _signals(frame, long, short, config, reason, stop_long=None,
             stop_short=None, distance=None):
    eligible = _valid(frame) & _window(
        frame, config["entry_start_minute"], config["entry_end_minute"],
        config["entry_timezone"])
    long = (long.fillna(False) & eligible)
    short = (short.fillna(False) & eligible)
    # Ambiguous simultaneous directional predicates cannot create an order.
    ambiguous = long & short
    long, short = long & ~ambiguous, short & ~ambiguous
    selected = long | short
    out = pd.DataFrame(index=frame.index[selected])
    out["side"] = np.where(long[selected], 1, -1).astype(int)
    out["stop"] = np.nan
    out["stop_distance"] = np.nan
    if distance is not None:
        out["stop_distance"] = distance[selected]
        out = out.loc[np.isfinite(out.stop_distance) & (out.stop_distance > 0)]
    else:
        out["stop"] = np.where(long[selected], stop_long[selected], stop_short[selected])
        out = out.loc[np.isfinite(out.stop)]
    out["hold_minutes"] = config["hold_minutes"]
    out["entry_reason"] = reason
    out["instrument_id"] = frame.loc[out.index, "instrument_id"]
    out["signal_time"] = out.index
    out["source_available_at"] = out.index
    return out[SIGNAL_COLUMNS]


def hourly_bias(five, hourly, max_age_minutes=60):
    """Use exactly the latest hourly bar; never skip invalid or wrong-contract bars."""
    _validate(hourly)
    if hourly.empty:
        empty = pd.Series(False, index=five.index)
        return empty, empty.copy()
    location = hourly.index.get_indexer(five.index, method="pad")
    latest = hourly.iloc[np.maximum(location, 0)].copy()
    latest.index = five.index
    source_times = hourly.index.take(np.maximum(location, 0))
    age = five.index - source_times
    good = pd.Series((location >= 0) & (age >= pd.Timedelta(0)) &
                     (age < pd.Timedelta(minutes=max_age_minutes)), index=five.index)
    good &= _valid(latest) & (latest.instrument_id.astype(str) == five.instrument_id.astype(str))
    long = good & (latest.close > latest.ema50) & (latest.ema50 > latest.ema50_lag5)
    short = good & (latest.close < latest.ema50) & (latest.ema50 < latest.ema50_lag5)
    return long, short


def opening_range_levels(minute, five, start, duration, timezone):
    """Exact observed minute range, available only at its completion boundary."""
    _validate(minute)
    local = minute.index.tz_convert(timezone)
    clock = local.hour * 60 + local.minute
    chosen = minute.loc[(clock >= start) & (clock < start + duration)].copy()
    chosen["_date"] = local[(clock >= start) & (clock < start + duration)].date
    summaries = []
    invalid = 0
    for day, group in chosen.groupby("_date", sort=False):
        start_stamp = pd.Timestamp(day).tz_localize(timezone) + pd.Timedelta(minutes=start)
        expected = pd.date_range(start_stamp, periods=duration, freq="min").tz_convert("UTC")
        complete = (len(group) == duration and group.index.equals(expected)
                    and group.instrument_id.nunique(dropna=False) == 1)
        if "eligible" in group:
            complete = complete and bool(_valid(group).all())
        if not complete:
            invalid += 1
            continue
        summaries.append((day, group.high.max(), group.low.min(),
                          str(group.instrument_id.iloc[0]), expected[-1] + pd.Timedelta(minutes=1)))
    levels = pd.DataFrame(summaries, columns=["date", "range_high", "range_low", "range_contract", "range_available"])
    dates = pd.Series(five.index.tz_convert(timezone).date, index=five.index, name="date")
    if levels.empty:
        result = pd.DataFrame(index=five.index, columns=levels.columns[1:])
        result["range_high"] = np.nan
        result["range_low"] = np.nan
        return result, dict(valid_range_days=0, incomplete_range_days=invalid)
    result = dates.to_frame().join(levels.set_index("date"), on="date").drop(columns="date")
    available = pd.to_datetime(result.range_available, utc=True)
    good = (available <= five.index) & (result.range_contract == five.instrument_id.astype(str))
    result.loc[~good, ["range_high", "range_low"]] = np.nan
    return result, dict(valid_range_days=len(levels), incomplete_range_days=invalid)


def _range_candidate(minute, five, sid, timezone, start, duration, end):
    config = _settings(
        "New York opening-range breakout" if sid == "S01" else "London opening-range breakout",
        one=True, start=start + duration, end=end, timezone=timezone,
        range_start_minute=start, range_minutes=duration, boundary_offset=0.1,
        stop="range_midpoint")
    levels, diagnostics = opening_range_levels(minute, five, start, duration, timezone)
    upper, lower = levels.range_high + 0.1, levels.range_low - 0.1
    previous = _prior(five, "close")
    long = (five.close > upper) & (previous <= upper)
    short = (five.close < lower) & (previous >= lower)
    midpoint = (levels.range_high + levels.range_low) / 2
    signals = _signals(five, long, short, config, sid + " opening-range crossing", midpoint, midpoint)
    diagnostics["signal_count"] = len(signals)
    return dict(signals=signals, config=config, diagnostics=diagnostics)


def _vwap_same_session(five):
    starts = pd.to_datetime(five["bar_start"], utc=True) if "bar_start" in five else five.index - pd.Timedelta(minutes=5)
    local = pd.DatetimeIndex(starts).tz_convert(NY)
    session = pd.Series((local.tz_localize(None) + pd.Timedelta(hours=6)).date, index=five.index)
    previous = session.groupby(five.segment, sort=False).shift()
    return session == previous


def build_candidates(market: dict) -> dict:
    five, fifteen, hourly, minute = (market[k] for k in ("5m", "15m", "1h", "minute"))
    for frame in (five, fifteen):
        _validate(frame)
    result = {
        "S01": _range_candidate(minute, five, "S01", NY, 510, 15, 660),
        "S02": _range_candidate(minute, five, "S02", "Europe/London", 480, 30, 630),
    }

    channel_high = _rolling(fifteen, "high", 20, "max", prior=True)
    channel_low = _rolling(fifteen, "low", 20, "min", prior=True)
    previous_close = _prior(fifteen, "close")
    previous_high = channel_high.groupby(fifteen.segment, sort=False).shift()
    previous_low = channel_low.groupby(fifteen.segment, sort=False).shift()
    warm = channel_high.notna() & channel_low.notna() & previous_high.notna() & fifteen.atr14.notna()
    config = _settings("Donchian channel breakout", "15m", hold=180,
                       channel_bars=20, boundary_offset=0.1, atr_multiple=1.5)
    signals = _signals(fifteen,
                       (fifteen.close > channel_high + .1) & (previous_close <= previous_high),
                       (fifteen.close < channel_low - .1) & (previous_close >= previous_low),
                       config, "S03 prior-20-bar Donchian crossing", distance=1.5 * fifteen.atr14)
    result["S03"] = dict(signals=signals, config=config, diagnostics={
        "signal_count": len(signals), "warmup_unavailable_bars": int((~warm & _valid(fifteen) & _window(fifteen)).sum())})

    long_bias, short_bias = hourly_bias(five, hourly)
    previous_close = _prior(five, "close")
    prior_ema = _prior(five, "ema20")
    low3 = _rolling(five, "low", 3, "min")
    high3 = _rolling(five, "high", 3, "max")
    config = _settings("Hourly trend with five-minute EMA pullback", hold=120,
                       hourly_ema=50, slope_bars=5, ema=20, stop_lookback=3,
                       hourly_max_age_minutes=60)
    signals = _signals(five,
                       long_bias & (previous_close <= prior_ema) & (five.close > five.ema20) & (five.low <= five.ema20),
                       short_bias & (previous_close >= prior_ema) & (five.close < five.ema20) & (five.high >= five.ema20),
                       config, "S04 EMA20 reclaim aligned with completed hourly trend", low3 - .1, high3 + .1)
    result["S04"] = dict(signals=signals, config=config, diagnostics={"signal_count": len(signals)})

    previous_vwap = _prior(five, "vwap")
    vwap_ready = (five.observed_minutes >= 60) & _vwap_same_session(five)
    config = _settings("Session VWAP reclaim with hourly trend", atr_multiple=1.0,
                       vwap_min_observed_minutes=60, hourly_ema=50, slope_bars=5,
                       hourly_max_age_minutes=60, vwap="1m typical-price volume proxy")
    signals = _signals(five,
                       vwap_ready & long_bias & (previous_close <= previous_vwap) & (five.close > five.vwap),
                       vwap_ready & short_bias & (previous_close >= previous_vwap) & (five.close < five.vwap),
                       config, "S05 session VWAP reclaim aligned with completed hourly trend", distance=five.atr14)
    result["S05"] = dict(signals=signals, config=config, diagnostics={"signal_count": len(signals)})

    z = (five.close - five.vwap) / five.sigma.where(five.sigma > 0)
    previous_z = z.groupby(five.segment, sort=False).shift()
    config = _settings("Session VWAP deviation reversion", hold=60,
                       vwap_min_observed_minutes=60, z_arm=2.0, z_entry_outer=2.0,
                       z_entry_inner=1.0, stop_lookback=3, mean_exit="completed 5m close touches VWAP",
                       vwap="1m typical-price volume proxy")
    signals = _signals(five,
                       vwap_ready & (previous_z < -2) & (z >= -2) & (z < -1),
                       vwap_ready & (previous_z > 2) & (z > 1) & (z <= 2),
                       config, "S06 VWAP two-sigma re-entry", low3 - .1, high3 + .1)
    mean_ready = _valid(five) & (five.observed_minutes >= 60) & five.vwap.notna()
    mean_exit = pd.DataFrame({"exit_long": mean_ready & (five.close >= five.vwap),
                              "exit_short": mean_ready & (five.close <= five.vwap)}, index=five.index)
    result["S06"] = dict(signals=signals, mean_exit=mean_exit, config=config,
                         diagnostics={"signal_count": len(signals)})
    return result
