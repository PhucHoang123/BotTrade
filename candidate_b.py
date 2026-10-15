"""Frozen handoff candidates S07--S12; completed-bar signals, no execution.

Inputs are the suite's indicator-enriched, quality-tagged market frames. Frame
indexes are UTC availability times, not source-bar starts. Invalid latest context
is a barrier: none of these builders searches backwards around it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


VERSION = "handoff-v1"
NY = "America/New_York"


def _frame(market, name):
    frame = market[name].copy()
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
        raise ValueError(f"{name} requires a timezone-aware availability index")
    if not frame.index.is_monotonic_increasing or not frame.index.is_unique:
        raise ValueError(f"{name} availability must be increasing and unique")
    frame.index = frame.index.tz_convert("UTC").as_unit("ns")
    return frame


def _previous(frame, columns):
    return frame.groupby("segment", sort=False)[columns].shift(1)


def _valid(frame):
    return frame["eligible"].fillna(False).astype(bool) & frame["instrument_id"].gt(0)


def _window(index):
    local = index.tz_convert(NY)
    minutes = local.hour * 60 + local.minute
    return np.asarray((local.weekday < 5) & (minutes >= 420) & (minutes < 660))


def _config(strategy_id, timeframe="5m", hold=90, one_per_direction=False):
    config = {
        "strategy_id": strategy_id, "version": VERSION,
        "signal_timeframe": timeframe, "hold_minutes": hold,
        "one_per_direction": one_per_direction,
        "entry_timezone": NY, "entry_start_minute": 420,
        "entry_end_minute": 660,
        "target_r": 2.0, "max_filled_entries_per_session": 2,
        "completion_assumption": "available_at equals bar_end; actual feed delay unknown",
    }
    parameters = {
        "S07": {"bb_length": 20, "bb_std_multiple": 2, "bb_std_ddof": 0,
                "stop_lookback_bars": 2, "stop_buffer_points": .1,
                "mean_exit": "completed close touches/crosses current SMA20"},
        "S08": {"bb_length": 20, "bb_std_multiple": 2, "bb_std_ddof": 0,
                "width_quantile": .2, "width_prior_count": 100,
                "width_quantile_interpolation": "linear", "exclude_prior_and_current_width": True,
                "atr_length": 14, "stop_atr_multiple": 1},
        "S09": {"reference": "latest completed NY18 session; no invalid fallback",
                "breakout_buffer_points": .1, "atr_length": 14, "stop_atr_multiple": 1},
        "S10": {"reference": "latest completed NY18 session; no invalid fallback",
                "sweep_buffer_points": .1, "stop_buffer_points": .1,
                "reject_both_boundary_sweep": True},
        "S11": {"prior_session_count": 7, "strictly_narrower_than_all_previous_six": True,
                "breakout_buffer_points": .1, "stop": "prior-session midpoint"},
        "S12": {"rsi_length": 2, "hourly_ema_length": 50, "hourly_slope_lag": 5,
                "long_arm_below": 10, "long_trigger_cross_above": 20,
                "short_arm_above": 90, "short_trigger_cross_below": 80,
                "expiry_next_bars": 3, "stop_buffer_points": .1,
                "consume_on_signal_even_if_entry_rejected": True},
    }
    config["parameters"] = parameters[strategy_id]
    return config


def _signals(frame, long, short, *, hold, reason, long_stop=None,
             short_stop=None, stop_distance=None):
    long = pd.Series(long, index=frame.index).fillna(False).astype(bool)
    short = pd.Series(short, index=frame.index).fillna(False).astype(bool)
    # Reject any ambiguous double trigger instead of relying on assignment order.
    choose = (long ^ short) & _valid(frame) & _window(frame.index)
    out = pd.DataFrame(index=frame.index[choose])
    out["side"] = np.where(long.loc[out.index], 1, -1)
    if stop_distance is not None:
        out["stop"] = np.nan
        out["stop_distance"] = pd.Series(stop_distance, index=frame.index).loc[out.index]
    else:
        out["stop"] = np.where(
            out["side"].eq(1),
            pd.Series(long_stop, index=frame.index).loc[out.index],
            pd.Series(short_stop, index=frame.index).loc[out.index],
        )
        out["stop_distance"] = np.nan
    out["hold_minutes"] = hold
    out["entry_reason"] = reason
    out["signal_time"] = out.index
    out["source_available_at"] = out.index
    out["instrument_id"] = frame.loc[out.index, "instrument_id"].astype(int)
    out.index.name = "fill_time"
    return out


def _result(frame, signals, config, eligible, **extra):
    valid = pd.Series(eligible, index=frame.index).fillna(False).astype(bool)
    result = {"signals": signals, "config": config, "diagnostics": {
        "input_bars": len(frame), "eligible_setup_bars": int(valid.sum()),
        "unavailable_setup_bars": int((~valid & _window(frame.index)).sum()),
        "signals": len(signals),
    }}
    result.update(extra)
    return result


def build_s07(market):
    frame = _frame(market, "5m")
    prev = _previous(frame, ["close", "low", "high", "bb_lower", "bb_upper", "eligible"])
    ready = (_valid(frame) & prev["eligible"].fillna(False)
             & frame[["sma20", "bb_lower", "bb_upper"]].notna().all(axis=1)
             & prev[["bb_lower", "bb_upper"]].notna().all(axis=1))
    long = (ready & prev.close.lt(prev.bb_lower) & frame.close.ge(frame.bb_lower)
            & frame.close.lt(frame.sma20))
    short = (ready & prev.close.gt(prev.bb_upper) & frame.close.le(frame.bb_upper)
             & frame.close.gt(frame.sma20))
    signals = _signals(frame, long, short, hold=60, reason="BB20 outside-to-inside re-entry",
                       long_stop=pd.concat([frame.low, prev.low], axis=1).min(axis=1)-0.1,
                       short_stop=pd.concat([frame.high, prev.high], axis=1).max(axis=1)+0.1)
    mean = pd.DataFrame(index=frame.index)
    mean["exit_long"] = _valid(frame) & frame.close.ge(frame.sma20)
    mean["exit_short"] = _valid(frame) & frame.close.le(frame.sma20)
    mean["instrument_id"] = frame.instrument_id
    return _result(frame, signals, _config("S07", hold=60), ready, mean_exit=mean)


def build_s08(market):
    frame = _frame(market, "15m")
    prev = _previous(frame, ["close", "bb_upper", "bb_lower", "bb_width", "bb_q20", "eligible"])
    ready = (_valid(frame) & prev.eligible.fillna(False)
             & prev[["bb_upper", "bb_lower", "bb_width", "bb_q20"]].notna().all(axis=1)
             & frame.bb_width.notna() & frame.atr14.gt(0))
    squeeze = ready & prev.bb_width.le(prev.bb_q20) & frame.bb_width.gt(prev.bb_width)
    long = squeeze & frame.close.gt(prev.bb_upper) & prev.close.le(prev.bb_upper)
    short = squeeze & frame.close.lt(prev.bb_lower) & prev.close.ge(prev.bb_lower)
    signals = _signals(frame, long, short, hold=180, reason="Prior BB20 squeeze then expansion",
                       stop_distance=frame.atr14)
    return _result(frame, signals, _config("S08", "15m", 180), ready)


def _session_start(index):
    """Wall-clock 18:00 reset; localization avoids a DST timedelta shift."""
    local = index.tz_convert(NY)
    day = pd.Series(local.date, index=index)
    prior = local.hour < 18
    dates = pd.to_datetime(day.astype(str))
    dates.loc[prior] -= pd.Timedelta(days=1)
    starts = pd.to_datetime(dates.dt.strftime("%Y-%m-%d") + " 18:00:00")
    return pd.Series(pd.DatetimeIndex(starts).tz_localize(NY).tz_convert("UTC"), index=index)


def _latest_context(frame, context, columns, prefix):
    right = context[columns].copy()
    right["context_clock"] = context.index
    right = right.reset_index(drop=True)
    left = pd.DataFrame({"signal_clock": frame.index})
    joined = pd.merge_asof(left, right, left_on="signal_clock", right_on="context_clock",
                           direction="backward", allow_exact_matches=True)
    joined.index = frame.index
    return joined.rename(columns={c: prefix+c for c in joined.columns if c != "signal_clock"})


def _session_reference(market, frame, nr7=False):
    daily = _frame(market, "daily_session")
    daily["reference_ok"] = _valid(daily)
    if nr7:
        ranges = daily.high-daily.low
        # Latest daily record is the candidate; preceding six records stay in
        # their original positions, including invalid sessions and contract rolls.
        earlier_min = ranges.shift(1).rolling(6, min_periods=6).min()
        all_valid = daily.reference_ok.astype(int).rolling(7, min_periods=7).sum().eq(7)
        ids = daily.instrument_id
        same_contract = ids.rolling(7, min_periods=7).min().eq(ids.rolling(7, min_periods=7).max())
        # An absent weekday record is unresolved, not a reason to select an
        # older session. The only accepted date jump is the regular weekend.
        local_days = pd.Series(daily.index.tz_convert(NY).tz_localize(None).normalize(),
                               index=daily.index)
        weekdays = local_days.dt.dayofweek
        expected_days = np.where(weekdays.shift(1).eq(4), 3, 1)
        gaps_ok = local_days.diff().dt.days.eq(expected_days) & weekdays.lt(5)
        gaps_ok.iloc[0] = True
        contiguous = gaps_ok.astype(int).rolling(6, min_periods=6).sum().eq(6)
        daily["nr7"] = ranges.lt(earlier_min) & all_valid & same_contract & contiguous
    columns = ["high", "low", "instrument_id", "reference_ok"] + (["nr7"] if nr7 else [])
    ref = _latest_context(frame, daily, columns, "ref_")
    starts = _session_start(frame.index)
    age = starts-ref.ref_context_clock
    valid = (ref.ref_reference_ok.fillna(False)
             & ref.ref_instrument_id.eq(frame.instrument_id)
             & age.ge(pd.Timedelta(0)) & age.le(pd.Timedelta(days=4)))
    if nr7:
        valid &= ref.ref_nr7.fillna(False)
    return ref, valid


def build_s09(market):
    frame = _frame(market, "5m")
    prev = _previous(frame, ["close", "eligible"])
    ref, context_ok = _session_reference(market, frame)
    ready = _valid(frame) & prev.eligible.fillna(False) & context_ok & frame.atr14.gt(0)
    upper, lower = ref.ref_high+0.1, ref.ref_low-0.1
    long = ready & frame.close.gt(upper) & prev.close.le(upper)
    short = ready & frame.close.lt(lower) & prev.close.ge(lower)
    signals = _signals(frame, long, short, hold=120, reason="Previous-session level breakout",
                       stop_distance=frame.atr14)
    return _result(frame, signals, _config("S09", hold=120, one_per_direction=True), ready)


def build_s10(market):
    frame = _frame(market, "5m")
    ref, context_ok = _session_reference(market, frame)
    ready = _valid(frame) & context_ok
    swept_low = frame.low.lt(ref.ref_low-0.1)
    swept_high = frame.high.gt(ref.ref_high+0.1)
    unambiguous = ~(swept_low & swept_high)
    long = ready & unambiguous & swept_low & frame.close.gt(ref.ref_low) & frame.close.gt(frame.open)
    short = ready & unambiguous & swept_high & frame.close.lt(ref.ref_high) & frame.close.lt(frame.open)
    signals = _signals(frame, long, short, hold=90, reason="Previous-session sweep rejection",
                       long_stop=frame.low-0.1, short_stop=frame.high+0.1)
    return _result(frame, signals, _config("S10", one_per_direction=True), ready)


def build_s11(market):
    frame = _frame(market, "5m")
    prev = _previous(frame, ["close", "eligible"])
    ref, context_ok = _session_reference(market, frame, nr7=True)
    ready = _valid(frame) & prev.eligible.fillna(False) & context_ok
    upper, lower = ref.ref_high+0.1, ref.ref_low-0.1
    long = ready & frame.close.gt(upper) & prev.close.le(upper)
    short = ready & frame.close.lt(lower) & prev.close.ge(lower)
    midpoint = (ref.ref_high+ref.ref_low)/2
    signals = _signals(frame, long, short, hold=180, reason="NR7 prior-session breakout",
                       long_stop=midpoint, short_stop=midpoint)
    return _result(frame, signals, _config("S11", hold=180, one_per_direction=True), ready)


def _hourly_bias(market, frame):
    hour = _frame(market, "1h")
    joined = _latest_context(frame, hour,
                             ["close", "ema50", "ema50_lag5", "eligible", "instrument_id"], "hour_")
    age = pd.Series(frame.index, index=frame.index)-joined.hour_context_clock
    ready = (joined.hour_eligible.fillna(False)
             & joined.hour_instrument_id.eq(frame.instrument_id)
             & age.ge(pd.Timedelta(0)) & age.lt(pd.Timedelta(hours=1)))
    long = ready & joined.hour_close.gt(joined.hour_ema50) & joined.hour_ema50.gt(joined.hour_ema50_lag5)
    short = ready & joined.hour_close.lt(joined.hour_ema50) & joined.hour_ema50.lt(joined.hour_ema50_lag5)
    return long, short


def build_s12(market):
    frame = _frame(market, "5m")
    long_bias, short_bias = _hourly_bias(market, frame)
    sessions = _session_start(frame.index)
    ready = _valid(frame) & frame.rsi2.notna()
    long_mask = np.zeros(len(frame), dtype=bool)
    short_mask = np.zeros(len(frame), dtype=bool)
    long_stops = np.full(len(frame), np.nan)
    short_stops = np.full(len(frame), np.nan)
    arm = None  # [direction, age, frozen running extreme]
    prior_rsi = None
    prior_segment = prior_session = None
    columns = ["rsi2", "low", "high", "segment"]
    values = frame[columns].itertuples(index=False, name=None)
    for i, (rsi, low, high, segment) in enumerate(values):
        session = sessions.iloc[i]
        if segment != prior_segment or session != prior_session or not ready.iloc[i]:
            arm = None
            prior_rsi = None
        prior_segment, prior_session = segment, session
        if not ready.iloc[i]:
            continue
        lb, sb = bool(long_bias.iloc[i]), bool(short_bias.iloc[i])
        if arm is not None and not (lb if arm[0] == 1 else sb):
            arm = None
        if arm is not None:
            side, age, extreme = arm
            age += 1
            extreme = min(extreme, low) if side == 1 else max(extreme, high)
            crosses = (prior_rsi is not None and
                       ((side == 1 and prior_rsi <= 20 and rsi > 20)
                        or (side == -1 and prior_rsi >= 80 and rsi < 80)))
            if age <= 3 and crosses:
                if side == 1:
                    long_mask[i], long_stops[i] = True, extreme-0.1
                else:
                    short_mask[i], short_stops[i] = True, extreme+0.1
                arm = None  # Also consumed when execution subsequently rejects it.
            elif age >= 3:
                arm = None
            else:
                arm = [side, age, extreme]
        elif lb and rsi < 10:
            arm = [1, 0, low]
        elif sb and rsi > 90:
            arm = [-1, 0, high]
        prior_rsi = rsi
    signals = _signals(frame, long_mask, short_mask, hold=60,
                       reason="RSI2 pullback recovery in hourly trend",
                       long_stop=long_stops, short_stop=short_stops)
    return _result(frame, signals, _config("S12", hold=60), ready & (long_bias | short_bias))


def build_candidates(market: dict) -> dict:
    """Return independently selectable, unchanged handoff experiments."""
    builders = (build_s07, build_s08, build_s09, build_s10, build_s11, build_s12)
    return {f"S{i:02d}": builder(market) for i, builder in enumerate(builders, 7)}
