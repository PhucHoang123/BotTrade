"""Causal MGC key-level strategy candidates for the 2026 evaluation study.

The five candidates use only completed bars.  Daily, weekly, and monthly
references are kept per instrument so a front-contract change cannot silently
compare a new contract with an old contract's price.  Weekly/monthly periods
are not available until their fixed calendar boundary has passed.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np
import pandas as pd


NY = "America/New_York"
DEFAULT_ENTRY_WINDOWS = [{"timezone": NY, "start": 420, "end": 840}]
SIGNAL_COLUMNS = [
    "side", "stop", "stop_distance", "hold_minutes", "entry_reason",
    "instrument_id", "signal_time", "source_available_at", "strategy_id",
]
STRATEGY_NAMES = {
    "KL_DLEVEL": "Prior-day level reaction with HTF trend",
    "KL_WLEVEL": "Prior-week level reaction with HTF trend",
    "KL_MLEVEL": "Prior-month level reaction with HTF trend",
    "KL_DFIB": "Prior-day 50%-61.8% Fibonacci rejection",
    "KL_H1FIB": "Completed hourly-swing 50%-61.8% Fibonacci rejection",
    "KL_ROUTER": "Key-level situation router",
}


def _validate(frame: pd.DataFrame, name: str) -> None:
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
        raise ValueError(f"{name} needs a timezone-aware index")
    if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError(f"{name} needs a unique increasing index")


def _valid(frame: pd.DataFrame) -> pd.Series:
    return frame.eligible.fillna(False).astype(bool) & frame.instrument_id.gt(0)


def _entry_window(index: pd.DatetimeIndex, windows=None) -> np.ndarray:
    selected = np.zeros(len(index), dtype=bool)
    for window in windows or DEFAULT_ENTRY_WINDOWS:
        local = index.tz_convert(window["timezone"])
        minute = local.hour * 60 + local.minute
        selected |= np.asarray(
            (local.dayofweek < 5)
            & (minute >= int(window["start"]))
            & (minute < int(window["end"]))
        )
    return selected


def _period_levels(daily: pd.DataFrame, frequency: str, minimum_sessions: int) -> pd.DataFrame:
    """Aggregate completed daily bars and publish only at a fixed period end."""
    frame = daily.copy()
    session_date = pd.DatetimeIndex(frame.bar_end).tz_convert(NY).tz_localize(None).normalize()
    frame["period"] = session_date.to_period(frequency)
    rows = []
    for (instrument, period), group in frame.groupby(["instrument_id", "period"], sort=True):
        valid = _valid(group)
        if int(valid.sum()) < minimum_sessions or not bool(valid.all()):
            continue
        boundary = (pd.Timestamp(period.end_time).normalize() + pd.Timedelta(hours=18)).tz_localize(NY).tz_convert("UTC")
        rows.append({
            "available_at": boundary,
            "instrument_id": int(instrument),
            "high": float(group.high.max()),
            "low": float(group.low.min()),
            "close": float(group.close.iloc[-1]),
            "sessions": int(len(group)),
            "period": str(period),
        })
    result = pd.DataFrame(rows)
    if result.empty:
        return pd.DataFrame(columns=["instrument_id", "high", "low", "close", "sessions", "period"],
                            index=pd.DatetimeIndex([], tz="UTC", name="available_at"))
    result.index = pd.DatetimeIndex(result.pop("available_at"), name="available_at").as_unit("ns")
    return result.sort_index(kind="mergesort")


def build_level_context(market: dict) -> dict[str, pd.DataFrame]:
    """Return completed daily/weekly/monthly references and daily trend state."""
    daily = market["daily_session"].copy()
    _validate(daily, "daily_session")
    valid = _valid(daily)
    group = daily.groupby("instrument_id", sort=False)
    lag5 = group.close.shift(5)
    mean5 = group.close.transform(lambda values: values.rolling(5, min_periods=5).mean())
    valid6 = group.eligible.transform(
        lambda values: values.fillna(False).astype(int).rolling(6, min_periods=6).sum().eq(6)
    )
    daily["trend_long"] = valid & valid6 & daily.close.gt(lag5) & daily.close.gt(mean5)
    daily["trend_short"] = valid & valid6 & daily.close.lt(lag5) & daily.close.lt(mean5)
    daily["sessions"] = 1
    daily["period"] = pd.DatetimeIndex(daily.bar_end).tz_convert(NY).strftime("%Y-%m-%d")
    columns = ["instrument_id", "high", "low", "close", "sessions", "period", "trend_long", "trend_short", "eligible"]
    return {
        "daily": daily[columns].copy(),
        "weekly": _period_levels(daily, "W-FRI", minimum_sessions=3),
        "monthly": _period_levels(daily, "M", minimum_sessions=8),
    }


def _align_by_contract(five: pd.DataFrame, context: pd.DataFrame, max_age_days: int) -> pd.DataFrame:
    """Backward availability join within a contract, with an explicit age cap."""
    output = pd.DataFrame(index=five.index)
    context_columns = [column for column in context.columns if column != "instrument_id"]
    for column in context_columns:
        if pd.api.types.is_bool_dtype(context[column].dtype):
            output[column] = pd.Series(pd.NA, index=five.index, dtype="boolean")
        elif pd.api.types.is_numeric_dtype(context[column].dtype):
            output[column] = np.nan
        else:
            output[column] = pd.Series(None, index=five.index, dtype="object")
    output["level_available_at"] = pd.Series(
        pd.NaT, index=five.index, dtype="datetime64[ns, UTC]"
    )
    for instrument, positions in five.groupby("instrument_id", sort=False).indices.items():
        subset = context.loc[context.instrument_id.eq(instrument)]
        if subset.empty:
            continue
        target = five.index.take(np.asarray(positions, dtype=int))
        location = subset.index.get_indexer(target, method="pad")
        good = location >= 0
        if not np.any(good):
            continue
        selected_positions = np.asarray(positions, dtype=int)[good]
        chosen = subset.iloc[location[good]]
        source = subset.index.take(location[good])
        age = target[good] - source
        within_age = (age >= pd.Timedelta(0)) & (age <= pd.Timedelta(days=max_age_days))
        if not np.any(within_age):
            continue
        selected_positions = selected_positions[within_age]
        chosen = chosen.iloc[np.flatnonzero(within_age)]
        source = source[within_age]
        for column in context_columns:
            output.iloc[selected_positions, output.columns.get_loc(column)] = chosen[column].to_numpy()
        output.iloc[selected_positions, output.columns.get_loc("level_available_at")] = source.array
    output["level_available_at"] = pd.to_datetime(output.level_available_at, utc=True)
    return output


def _hourly_and_daily_bias(market: dict, levels: dict, five: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    from candidate_a import hourly_bias

    hourly_long, hourly_short = hourly_bias(five, market["1h"])
    daily = _align_by_contract(five, levels["daily"], max_age_days=4)
    daily_long = daily.trend_long.fillna(False).astype(bool)
    daily_short = daily.trend_short.fillna(False).astype(bool)
    return hourly_long & daily_long, hourly_short & daily_short, daily


def _hourly_swing_context(hourly: pd.DataFrame) -> pd.DataFrame:
    """Eight completed hourly bars, reset by the project's causal segment IDs."""
    frame = hourly.copy()
    valid = _valid(frame)
    group = frame.groupby("segment", sort=False)
    frame["high"] = group.high.transform(lambda values: values.rolling(8, min_periods=8).max())
    frame["low"] = group.low.transform(lambda values: values.rolling(8, min_periods=8).min())
    valid8 = group.eligible.transform(
        lambda values: values.fillna(False).astype(int).rolling(8, min_periods=8).sum().eq(8)
    )
    frame = frame.loc[valid & valid8].copy()
    frame["sessions"] = 8
    frame["period"] = "rolling_8_completed_hours"
    return frame[["instrument_id", "high", "low", "close", "sessions", "period"]]


def _quality_mask(five: pd.DataFrame, entry_windows=None) -> pd.Series:
    bar_range = five.high - five.low
    return (_valid(five) & pd.Series(_entry_window(five.index, entry_windows), index=five.index)
            & five.atr14.gt(0) & bar_range.ge(.15 * five.atr14)
            & bar_range.le(1.75 * five.atr14))


def _stops(five: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    minimum = .75 * five.atr14
    long_stop = pd.concat([five.low - .1, five.close - minimum], axis=1).min(axis=1)
    short_stop = pd.concat([five.high + .1, five.close + minimum], axis=1).max(axis=1)
    return long_stop, short_stop


def _make_signals(five: pd.DataFrame, long: pd.Series, short: pd.Series,
                  sid: str, reason: str, entry_windows=None) -> pd.DataFrame:
    eligible = _quality_mask(five, entry_windows)
    long = long.fillna(False).astype(bool) & eligible
    short = short.fillna(False).astype(bool) & eligible
    chosen = long ^ short
    long_stop, short_stop = _stops(five)
    out = pd.DataFrame(index=five.index[chosen])
    out["side"] = np.where(long.loc[out.index], 1, -1).astype(int)
    out["stop"] = np.where(out.side.eq(1), long_stop.loc[out.index], short_stop.loc[out.index])
    out["stop_distance"] = np.nan
    out["hold_minutes"] = 240
    out["entry_reason"] = reason
    out["instrument_id"] = five.loc[out.index, "instrument_id"].astype(int)
    out["signal_time"] = out.index
    out["source_available_at"] = out.index
    out["strategy_id"] = sid
    out.index.name = "prospective_fill_time"
    return out[SIGNAL_COLUMNS]


def _level_candidate(five: pd.DataFrame, aligned: pd.DataFrame,
                     bias_long: pd.Series, bias_short: pd.Series,
                     sid: str, label: str, entry_windows=None) -> dict:
    previous_close = five.groupby("segment", sort=False).close.shift(1)
    level_low, level_high = aligned.low, aligned.high
    sweep_long = (previous_close.gt(level_low) & five.low.le(level_low + .1)
                  & five.close.ge(level_low + .1))
    breakout_long = (previous_close.le(level_high) & five.high.ge(level_high + .1)
                     & five.close.ge(level_high + .1))
    sweep_short = (previous_close.lt(level_high) & five.high.ge(level_high - .1)
                   & five.close.le(level_high - .1))
    breakout_short = (previous_close.ge(level_low) & five.low.le(level_low - .1)
                      & five.close.le(level_low - .1))
    long = bias_long & (sweep_long | breakout_long) & five.close.gt(five.open)
    short = bias_short & (sweep_short | breakout_short) & five.close.lt(five.open)
    signals = _make_signals(
        five, long, short, sid,
        f"{label} trend-aligned sweep/reclaim or breakout close",
        entry_windows,
    )
    return _candidate(sid, signals, {
        "reference": label,
        "trigger": "trend-side boundary breakout, or opposite boundary sweep and reclaim, by at least 0.1",
        "bias": "completed hourly EMA50 direction and completed daily 5-session direction agree",
    }, entry_windows)


def _fib_candidate(five: pd.DataFrame, aligned: pd.DataFrame,
                   bias_long: pd.Series, bias_short: pd.Series,
                   sid: str, label: str, entry_windows=None) -> dict:
    span = aligned.high - aligned.low
    long_lower = aligned.high - .618 * span
    long_upper = aligned.high - .500 * span
    short_lower = aligned.low + .500 * span
    short_upper = aligned.low + .618 * span
    previous_close = five.groupby("segment", sort=False).close.shift(1)
    long = (bias_long & span.gt(0) & previous_close.gt(long_upper)
            & five.low.le(long_upper) & five.high.ge(long_lower)
            & five.close.ge(long_upper) & five.close.gt(five.open))
    short = (bias_short & span.gt(0) & previous_close.lt(short_lower)
             & five.high.ge(short_lower) & five.low.le(short_upper)
             & five.close.le(short_lower) & five.close.lt(five.open))
    signals = _make_signals(
        five, long, short, sid,
        f"{label} 50%-61.8% Fibonacci touch and rejection in HTF trend",
        entry_windows,
    )
    return _candidate(sid, signals, {
        "reference": label, "fib_zone": "50%-61.8% retracement of completed reference range",
        "trigger": "first 5m zone touch closes back beyond 50% boundary",
        "bias": "completed hourly EMA50 direction and completed daily 5-session direction agree",
    }, entry_windows)


def _candidate(sid: str, signals: pd.DataFrame, parameters: dict, entry_windows=None) -> dict:
    entry_windows = [dict(window) for window in (entry_windows or DEFAULT_ENTRY_WINDOWS)]
    config = {
        "strategy_id": sid,
        "name": STRATEGY_NAMES[sid],
        "version": "key-level-2026-v1",
        "signal_timeframe": "5m",
        "hold_minutes": 240,
        "one_per_direction": True,
        "entry_timezone": NY,
        "entry_start_minute": 420,
        "entry_end_minute": 840,
        "entry_windows": entry_windows,
        "max_entries_per_ny_session": 2,
        "target_r": 3.0,
        "parameters": {
            **parameters,
            "target": "fixed 3R from modeled fill and initial stop",
            "stop": "beyond rejection bar and at least 0.75 completed 5m ATR",
            "maximum_rejection_bar": "1.75 completed 5m ATR",
        },
    }
    return {"signals": signals, "config": config,
            "diagnostics": {"signal_count": len(signals)}}


def _router(components: dict[str, dict], entry_windows=None) -> dict:
    priority = ["KL_MLEVEL", "KL_WLEVEL", "KL_DLEVEL", "KL_H1FIB", "KL_DFIB"]
    rank = {sid: value for value, sid in enumerate(priority)}
    intents = pd.concat([candidate["signals"] for candidate in components.values()], axis=0, sort=False)
    if intents.empty:
        return _candidate("KL_ROUTER", intents, {"priority": priority}, entry_windows)
    intents = intents.copy()
    intents["_priority"] = intents.strategy_id.map(rank)
    selected = []
    opposite_rejections = 0
    for _, group in intents.sort_values("_priority", kind="mergesort").groupby(level=0, sort=True):
        if group.side.nunique() > 1:
            opposite_rejections += len(group)
            continue
        selected.append(group.iloc[0])
    signals = pd.DataFrame(selected)
    if signals.empty:
        signals = intents.iloc[:0].drop(columns="_priority")
    else:
        signals.index = pd.DatetimeIndex([row.name for row in selected], name="prospective_fill_time")
        signals = signals.drop(columns="_priority").sort_index(kind="mergesort")
    result = _candidate("KL_ROUTER", signals[SIGNAL_COLUMNS], {
        "priority": priority,
        "selection": "highest-timeframe sweep, then daily sweep, then weekly/daily fib",
        "same_timestamp_opposite_side": "reject all",
    }, entry_windows)
    result["diagnostics"].update(source_intents=len(intents),
                                 opposite_side_rejections=opposite_rejections)
    return result


def build_candidates(market: dict, entry_windows=None) -> tuple[dict[str, dict], dict[str, pd.DataFrame]]:
    five = market["5m"].copy()
    _validate(five, "5m")
    levels = build_level_context(market)
    bias_long, bias_short, daily = _hourly_and_daily_bias(market, levels, five)
    weekly = _align_by_contract(five, levels["weekly"], max_age_days=11)
    monthly = _align_by_contract(five, levels["monthly"], max_age_days=40)
    hourly_swing = _align_by_contract(five, _hourly_swing_context(market["1h"]), max_age_days=1)
    components = {
        "KL_DLEVEL": _level_candidate(five, daily, bias_long, bias_short, "KL_DLEVEL", "prior day", entry_windows),
        "KL_WLEVEL": _level_candidate(five, weekly, bias_long, bias_short, "KL_WLEVEL", "prior week", entry_windows),
        "KL_MLEVEL": _level_candidate(five, monthly, bias_long, bias_short, "KL_MLEVEL", "prior month", entry_windows),
        "KL_DFIB": _fib_candidate(five, daily, bias_long, bias_short, "KL_DFIB", "prior day", entry_windows),
        "KL_H1FIB": _fib_candidate(five, hourly_swing, bias_long, bias_short, "KL_H1FIB", "rolling eight-hour swing", entry_windows),
    }
    result = dict(components)
    result["KL_ROUTER"] = _router(components, entry_windows)
    return result, levels


@dataclass(frozen=True)
class CushionScalingPolicy:
    """Research sizing from one to five contracts as closed profit grows."""

    starting_equity: float = 25_000.0
    account_buffer: float = 0.0
    daily_loss: float = 750.0
    risk_fraction_of_active_cushion: float = .45
    max_contracts: int = 5

    def tier(self, equity: float) -> dict:
        gain = float(equity) - self.starting_equity
        if gain >= 900:
            cap, name = 5, "gain_900"
        elif gain >= 600:
            cap, name = 4, "gain_600"
        elif gain >= 300:
            cap, name = 3, "gain_300"
        elif gain >= 0:
            cap, name = 2, "fresh"
        else:
            cap, name = 1, "drawdown"
        return {"name": name, "maximum_contracts": cap, "closed_gain": gain}

    def daily_loss_limit(self, session_start, threshold):
        del session_start, threshold
        return self.daily_loss

    def fractions(self, threshold):
        del threshold
        return None, None

    def size(self, equity, threshold, session_start, stop_distance, commission, slippage):
        unit = float(stop_distance) * 10.0 + float(slippage) * 10.0 + 2.0 * float(commission)
        if not math.isfinite(unit) or unit <= 0:
            return 0, 0.0, unit
        active_cushion = max(0.0, float(equity) - float(threshold))
        daily_room = max(0.0, float(equity) - (float(session_start) - self.daily_loss))
        available = min(active_cushion, daily_room)
        if available + 1e-9 < unit:
            return 0, available, unit
        budget = min(available, active_cushion * self.risk_fraction_of_active_cushion)
        quantity = math.floor((budget + 1e-9) / unit)
        # The requested minimum is one contract whenever its full modeled stop
        # fits above both the account floor and the session loss boundary.
        quantity = max(1, quantity)
        quantity = min(self.tier(equity)["maximum_contracts"], self.max_contracts, quantity)
        return quantity, budget, unit

    def entry_metadata(self, equity, threshold, session_start):
        tier = self.tier(equity)
        return {
            "risk_phase": "cushion_" + tier["name"],
            "risk_tier": tier["name"],
            "loss_threshold_at_entry": threshold,
            "equity_at_entry": equity,
            "session_start_cash_at_entry": session_start,
            "active_cushion_at_entry": equity - threshold,
            "closed_gain_at_entry": tier["closed_gain"],
            "tier_contract_cap_at_entry": tier["maximum_contracts"],
            "daily_loss_limit_at_entry": self.daily_loss,
        }

    def settings(self):
        return {
            **asdict(self),
            "profile": "key_level_cushion_1_to_5",
            "tiers": [
                {"closed_gain_below": 0, "maximum_contracts": 1},
                {"closed_gain_minimum": 0, "maximum_contracts": 2},
                {"closed_gain_minimum": 300, "maximum_contracts": 3},
                {"closed_gain_minimum": 600, "maximum_contracts": 4},
                {"closed_gain_minimum": 900, "maximum_contracts": 5},
            ],
            "minimum_contracts": "1 only when a full modeled stop fits",
            "hard_floor_unchanged": True,
        }
