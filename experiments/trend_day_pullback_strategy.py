"""Causal MGC trend-day pullback candidate.

The setup is designed to capture infrequent session-scale moves rather than
predict a reversal at every higher-timeframe level.  Completed one-hour and
four-hour trends must agree, the first 30 minutes of London or New York must
break with displacement, and a later 5-minute bar must reject a 38.2%-61.8%
pullback of that expansion.  A directional-efficiency and VWAP-crossing veto
blocks mechanically defined chop.

This module contains no P/L calculation, position sizing, or account safeguard.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from experiments.confluence_strategy_2026 import _four_hour_context
from experiments.key_level_strategies_2026 import _align_by_contract, _valid


STRATEGY_ID = "TREND_DAY_PULLBACK"
CONTROL_ID = "TREND_DAY_PULLBACK_NO_CHOP_VETO"
STRATEGY_NAME = "HTF-aligned opening expansion and Fibonacci pullback"


@dataclass(frozen=True)
class SessionSpec:
    label: str
    timezone: str
    opening_minute: int
    range_end_minute: int
    entry_end_minute: int


SESSIONS = (
    SessionSpec("London", "Europe/London", 8 * 60, 8 * 60 + 30, 11 * 60),
    SessionSpec("New York", "America/New_York", 7 * 60, 7 * 60 + 30, 14 * 60),
)

EXTRA_COLUMNS = [
    "session", "session_date", "breakout_time", "opening_range_high",
    "opening_range_low", "opening_range_points", "impulse_points",
    "fib_zone_low", "fib_zone_high", "efficiency_60m",
    "vwap_crosses_60m", "chop_pass", "arm_efficiency_60m",
    "arm_vwap_crosses_60m", "frozen_atr", "regime_id", "event_id",
    "one_attempt_key",
]


def _rolling_features(five: pd.DataFrame) -> pd.DataFrame:
    """Attach causal 5-minute quality and chop measurements by data segment."""
    frame = five.copy()
    group = frame.groupby("segment", sort=False)
    prior = group.close.shift(1)
    travel = (frame.close - prior).abs()
    path = travel.groupby(frame.segment, sort=False).transform(
        lambda values: values.rolling(12, min_periods=12).sum()
    )
    lag12 = group.close.shift(12)
    frame["efficiency_60m"] = (frame.close - lag12).abs().div(path.where(path.gt(0)))

    relation = np.sign(frame.close - frame.vwap).astype("float64")
    previous_relation = relation.groupby(frame.segment, sort=False).shift(1)
    crossing = relation.ne(previous_relation) & relation.ne(0) & previous_relation.ne(0)
    crossing &= previous_relation.notna() & relation.notna()
    frame["vwap_crosses_60m"] = crossing.astype(int).groupby(
        frame.segment, sort=False
    ).transform(lambda values: values.rolling(12, min_periods=12).sum())
    frame["volume_median20"] = group.volume.transform(
        lambda values: values.shift(1).rolling(20, min_periods=20).median()
    )
    return frame


def _trend_context(market: dict, five: pd.DataFrame) -> pd.DataFrame:
    """Return completed 1h/4h agreement with optional daily opposition flags."""
    hourly_source = market["1h"][[
        "instrument_id", "eligible", "close", "ema20", "ema50", "ema50_lag5",
    ]].copy()
    hourly = _align_by_contract(five, hourly_source, max_age_days=1)
    four_source = _four_hour_context(market["4h"])
    four = _align_by_contract(five, four_source, max_age_days=1)

    from experiments.key_level_strategies_2026 import build_level_context

    daily_source = build_level_context(market)["daily"]
    daily = _align_by_contract(five, daily_source, max_age_days=4)
    hourly_good = hourly.eligible.fillna(False).astype(bool)
    hourly_long = (
        hourly_good & hourly.close.gt(hourly.ema20)
        & hourly.ema20.gt(hourly.ema50)
        & hourly.ema50.gt(hourly.ema50_lag5)
    )
    hourly_short = (
        hourly_good & hourly.close.lt(hourly.ema20)
        & hourly.ema20.lt(hourly.ema50)
        & hourly.ema50.lt(hourly.ema50_lag5)
    )
    four_long = four.trend_long.fillna(False).astype(bool)
    four_short = four.trend_short.fillna(False).astype(bool)
    daily_long = daily.trend_long.fillna(False).astype(bool)
    daily_short = daily.trend_short.fillna(False).astype(bool)

    return pd.DataFrame({
        "trend_long": hourly_long & four_long & ~daily_short,
        "trend_short": hourly_short & four_short & ~daily_long,
        "daily_agrees_long": daily_long,
        "daily_agrees_short": daily_short,
        "four_efficiency": four.efficiency,
    }, index=five.index)


def _signal_row(frame: pd.DataFrame, position: int, side: int,
                spec: SessionSpec, date: str, opening_high: float,
                opening_low: float, arm: dict, chop_pass: bool) -> dict | None:
    row = frame.iloc[position]
    atr = float(row.atr14)
    if not np.isfinite(atr) or atr <= 0:
        return None
    if side == 1:
        stop = min(float(row.low) - .1, float(row.close) - atr)
        signal_distance = float(row.close) - stop
    else:
        stop = max(float(row.high) + .1, float(row.close) + atr)
        signal_distance = stop - float(row.close)
    if signal_distance <= 0 or signal_distance > 4 * atr:
        return None
    stamp = frame.index[position]
    event_id = f"{date}:{spec.label}:{'long' if side == 1 else 'short'}"
    return {
        "prospective_fill_time": stamp,
        "side": side,
        "stop": stop,
        "stop_distance": np.nan,
        "hold_minutes": 900,
        "entry_reason": (
            "completed 1h/4h trend agreement; 30m opening-range displacement; "
            "38.2%-61.8% expansion pullback and 5m continuation rejection"
        ),
        "instrument_id": int(row.instrument_id),
        "signal_time": stamp,
        "source_available_at": stamp,
        "strategy_id": STRATEGY_ID if chop_pass else CONTROL_ID,
        "session": spec.label,
        "session_date": date,
        "breakout_time": arm["time"],
        "opening_range_high": opening_high,
        "opening_range_low": opening_low,
        "opening_range_points": opening_high - opening_low,
        "impulse_points": arm["distance"],
        "fib_zone_low": arm["fib_low"],
        "fib_zone_high": arm["fib_high"],
        "efficiency_60m": float(row.efficiency_60m),
        "vwap_crosses_60m": int(row.vwap_crosses_60m),
        "chop_pass": bool(chop_pass),
        "arm_efficiency_60m": arm["efficiency"],
        "arm_vwap_crosses_60m": arm["vwap_crosses"],
        "frozen_atr": atr,
        "regime_id": f"{spec.label}:trend_pullback",
        "event_id": event_id,
        "one_attempt_key": event_id,
    }


def _scan_session(frame: pd.DataFrame, positions: np.ndarray, clocks: np.ndarray,
                  spec: SessionSpec, date: str, require_chop: bool) -> dict | None:
    """Scan one local session; all decisions use completed rows only."""
    opening_mask = clocks < spec.range_end_minute
    opening_positions = positions[opening_mask]
    expected_clocks = np.arange(spec.opening_minute, spec.range_end_minute, 5)
    if (
        len(opening_positions) != len(expected_clocks)
        or not np.array_equal(clocks[opening_mask], expected_clocks)
        or not bool(_valid(frame.iloc[opening_positions]).all())
    ):
        return None
    opening_high = float(frame.high.iloc[opening_positions].max())
    opening_low = float(frame.low.iloc[opening_positions].min())
    opening_width = opening_high - opening_low
    arm: dict | None = None

    for sequence, position in enumerate(positions[~opening_mask]):
        row = frame.iloc[position]
        if not bool(row.eligible) or not np.isfinite(row.atr14) or row.atr14 <= 0:
            arm = None
            continue
        atr = float(row.atr14)
        bar_range = float(row.high - row.low)
        body = abs(float(row.close - row.open))
        volume_ok = np.isfinite(row.volume_median20) and row.volume >= .75 * row.volume_median20
        base_quality = (
            bar_range > 0 and body >= .40 * atr and volume_ok
            and np.isfinite(row.vwap) and not bool(row.vwap_coverage_uncertain)
        )
        chop_now = (
            np.isfinite(row.efficiency_60m) and row.efficiency_60m >= .30
            and np.isfinite(row.vwap_crosses_60m) and row.vwap_crosses_60m <= 3
            and opening_width >= atr and opening_width <= 8 * atr
        )

        if arm is not None:
            if sequence - arm["sequence"] > 12:
                arm = None
            elif arm["side"] == 1 and row.close < (opening_high + opening_low) / 2:
                arm = None
            elif arm["side"] == -1 and row.close > (opening_high + opening_low) / 2:
                arm = None
            else:
                if arm["side"] == 1:
                    distance = arm["extreme"] - opening_high
                    fib_low = arm["extreme"] - .618 * distance
                    fib_high = arm["extreme"] - .382 * distance
                    pullback = (
                        distance >= .75 * atr and row.low <= fib_high and row.high >= fib_low
                        and row.close >= opening_high and row.close > row.open
                        and body >= .15 * atr and row.close >= row.low + .60 * bar_range
                        and row.close > row.vwap and bool(row.trend_long) and volume_ok
                    )
                else:
                    distance = opening_low - arm["extreme"]
                    fib_low = arm["extreme"] + .382 * distance
                    fib_high = arm["extreme"] + .618 * distance
                    pullback = (
                        distance >= .75 * atr and row.high >= fib_low and row.low <= fib_high
                        and row.close <= opening_low and row.close < row.open
                        and body >= .15 * atr and row.close <= row.low + .40 * bar_range
                        and row.close < row.vwap and bool(row.trend_short) and volume_ok
                    )
                entry_chop = (
                    np.isfinite(row.efficiency_60m) and row.efficiency_60m >= .25
                    and np.isfinite(row.vwap_crosses_60m) and row.vwap_crosses_60m <= 3
                )
                if pullback:
                    arm.update(distance=distance, fib_low=fib_low, fib_high=fib_high)
                    passed = bool(arm["chop_pass"] and entry_chop)
                    if not require_chop or passed:
                        return _signal_row(
                            frame, position, arm["side"], spec, date,
                            opening_high, opening_low, arm, passed,
                        )
                arm["extreme"] = (
                    max(arm["extreme"], float(row.high)) if arm["side"] == 1
                    else min(arm["extreme"], float(row.low))
                )

        if arm is None and base_quality:
            close_long = row.close >= row.low + .75 * bar_range
            close_short = row.close <= row.low + .25 * bar_range
            long_break = (
                bool(row.trend_long) and row.close > opening_high + .10 * atr
                and row.close > row.vwap and close_long
            )
            short_break = (
                bool(row.trend_short) and row.close < opening_low - .10 * atr
                and row.close < row.vwap and close_short
            )
            if long_break ^ short_break:
                side = 1 if long_break else -1
                arm = {
                    "side": side, "sequence": sequence, "time": frame.index[position],
                    "extreme": float(row.high if side == 1 else row.low),
                    "efficiency": float(row.efficiency_60m),
                    "vwap_crosses": int(row.vwap_crosses_60m),
                    "chop_pass": bool(chop_now),
                }
                if require_chop and not chop_now:
                    arm = None
    return None


def _scan(frame: pd.DataFrame, require_chop: bool) -> pd.DataFrame:
    rows: list[dict] = []
    starts = pd.DatetimeIndex(frame.bar_start)
    for spec in SESSIONS:
        local = starts.tz_convert(spec.timezone)
        clock = (local.hour * 60 + local.minute).to_numpy()
        selected = np.asarray(
            (local.dayofweek < 5)
            & (clock >= spec.opening_minute)
            & (clock < spec.entry_end_minute)
        )
        metadata = pd.DataFrame({
            "position": np.flatnonzero(selected),
            "date": local[selected].strftime("%Y-%m-%d"),
            "clock": clock[selected],
            "instrument_id": frame.instrument_id.to_numpy()[selected],
        })
        for (date, _instrument), group in metadata.groupby(
            ["date", "instrument_id"], sort=True
        ):
            positions = group.position.to_numpy(dtype=int)
            result = _scan_session(
                frame, positions, group.clock.to_numpy(dtype=int),
                spec, str(date), require_chop,
            )
            if result is not None:
                result["strategy_id"] = STRATEGY_ID if require_chop else CONTROL_ID
                rows.append(result)
    if not rows:
        columns = [
            "side", "stop", "stop_distance", "hold_minutes", "entry_reason",
            "instrument_id", "signal_time", "source_available_at", "strategy_id",
            *EXTRA_COLUMNS,
        ]
        return pd.DataFrame(
            columns=columns,
            index=pd.DatetimeIndex([], tz="UTC", name="prospective_fill_time"),
        )
    result = pd.DataFrame(rows).sort_values("prospective_fill_time", kind="mergesort")
    result = result.drop_duplicates("prospective_fill_time", keep="first")
    result.index = pd.DatetimeIndex(
        result.pop("prospective_fill_time"), name="prospective_fill_time"
    ).tz_convert("UTC").as_unit("ns")
    return result


def build_candidates(market: dict) -> dict:
    five = _rolling_features(market["5m"])
    trend = _trend_context(market, five)
    for column in trend:
        five[column] = trend[column]
    filtered = _scan(five, require_chop=True)
    control = _scan(five, require_chop=False)
    common = {
        "name": STRATEGY_NAME,
        "version": "trend-day-pullback-v1",
        "signal_timeframe": "5m",
        "entry_windows": [spec.__dict__ for spec in SESSIONS],
        "position": "one MGC contract",
        "max_entries_per_ny_session": 2,
        "account_safeguards": None,
        "parameters": {
            "trend": "latest completed 1h EMA20/EMA50 trend and completed 4h 8/21 EMA trend agree; a completed daily trend may agree or be unavailable but may not oppose",
            "directional_proof": "completed 5m close beyond the first 30-minute London or New York range with >=0.40 ATR body, directional VWAP location, close-location strength, and >=75% prior-20 median volume",
            "pullback": "within 12 completed 5m bars, reject the 38.2%-61.8% retracement of the post-breakout expansion while holding the opening-range boundary",
            "chop_veto": "60-minute directional efficiency >=0.30 at breakout and >=0.25 at entry; no more than three VWAP crossings; opening range between 1 and 8 completed 5m ATR",
            "stop": "beyond the pullback bar and at least one completed 5m ATR; reject above four ATR before fill",
            "frequency": "maximum one setup per named local session; shared execution permits at most two fills per New York futures session",
        },
    }
    return {
        "filtered": {
            "signals": filtered,
            "config": {**common, "strategy_id": STRATEGY_ID, "chop_veto": True},
        },
        "control": {
            "signals": control,
            "config": {**common, "strategy_id": CONTROL_ID, "chop_veto": False},
        },
        "five": five,
        "diagnostics": {
            "filtered_signals": len(filtered),
            "control_signals": len(control),
            "filtered_long": int(filtered.side.eq(1).sum()) if len(filtered) else 0,
            "filtered_short": int(filtered.side.eq(-1).sum()) if len(filtered) else 0,
            "filtered_london": int(filtered.session.eq("London").sum()) if len(filtered) else 0,
            "filtered_new_york": int(filtered.session.eq("New York").sum()) if len(filtered) else 0,
        },
    }

