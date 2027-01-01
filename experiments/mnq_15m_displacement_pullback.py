"""Causal MNQ 15-minute displacement/order-block pullback experiment.

This module freezes one mechanical interpretation of the discretionary idea:

* a completed 15-minute displacement breaks the prior four-bar extreme;
* the immediately preceding, opposite-colour 15-minute candle is the zone;
* the first later one-minute visit must close back beyond the near edge;
* a break of that rejection candle within three completed minutes triggers a
  next-minute-open entry when the completed one-hour trend and session VWAP
  agree; and
* an untouched zone expires at the next 18:00 New York futures-session boundary;
  only one position can be open at a time; and
* the position exits at its fixed stop, a 2R/3R target, or 16:45 New York.

There is no account floor, pass target, news filter, scaling, or broker call.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from suite_data import session_dates


STRATEGY_ID = "MNQ_15M_DISPLACEMENT_PULLBACK_V1"
POINT_VALUE = 2.0
TICK = 0.25
COMMISSION_PER_CONTRACT_SIDE = 0.50
SLIPPAGE_POINTS_PER_SIDE = 0.25
QUANTITY = 3
BODY_LOOKBACK = 20
BODY_MULTIPLIER = 1.25
SWING_LOOKBACK = 4
CLOSE_EXTREME_FRACTION = 0.75
CONFIRMATION_MINUTES = 3
STOP_BUFFER_TICKS = 2
MAX_STOP_POINTS = 10.0
TARGET_RS = (2.0, 3.0)
CUTOFF_MINUTE_NY = 16 * 60 + 45
ENTRY_WINDOWS = (
    {
        "timezone": "Europe/London",
        "start": 8 * 60,
        "end": 11 * 60,
        "label": "London",
    },
    {
        "timezone": "America/New_York",
        "start": 7 * 60,
        "end": 14 * 60,
        "label": "New York",
    },
)


def tick(value: float, *, up: bool) -> float:
    """Round to the MNQ tick in the requested direction."""
    scaled = value / TICK
    rounded = math.ceil(scaled - 1e-10) if up else math.floor(scaled + 1e-10)
    return round(rounded * TICK, 10)


def _validate_indexed(frame: pd.DataFrame, label: str, columns: set[str]) -> pd.DataFrame:
    missing = sorted(columns - set(frame.columns))
    if missing:
        raise ValueError(f"{label} data missing columns: {missing}")
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
        raise ValueError(f"{label} data needs a timezone-aware index")
    if frame.empty or frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError(f"{label} data needs a nonempty unique increasing index")
    result = frame.copy()
    result.index = result.index.tz_convert("UTC").as_unit("ns")
    return result


def entry_session(stamp: pd.Timestamp) -> str | None:
    """Return the permitted entry session for a prospective fill time."""
    stamp = pd.Timestamp(stamp)
    if stamp.tzinfo is None:
        raise ValueError("Entry timestamp must be timezone aware")
    for window in ENTRY_WINDOWS:
        local = stamp.tz_convert(window["timezone"])
        clock = local.hour * 60 + local.minute
        if local.dayofweek < 5 and window["start"] <= clock < window["end"]:
            return str(window["label"])
    return None


def _rolling_by_segment(
    values: pd.Series, segments: pd.Series, window: int, operation: str
) -> pd.Series:
    grouped = values.groupby(segments, sort=False)
    if operation == "mean":
        return grouped.transform(
            lambda part: part.shift(1).rolling(window, min_periods=window).mean()
        )
    if operation == "max":
        return grouped.transform(
            lambda part: part.shift(1).rolling(window, min_periods=window).max()
        )
    if operation == "min":
        return grouped.transform(
            lambda part: part.shift(1).rolling(window, min_periods=window).min()
        )
    raise ValueError(f"Unknown rolling operation: {operation}")


def build_zones(fifteen: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Find completed displacement bars and freeze their preceding candle zones."""
    required = {
        "open", "high", "low", "close", "instrument_id", "eligible", "segment"
    }
    frame = _validate_indexed(fifteen, "15-minute", required)
    start_stamp = pd.Timestamp(start, tz="UTC")
    end_stamp = pd.Timestamp(end, tz="UTC")
    frame = frame.loc[
        (frame.index >= start_stamp - pd.Timedelta(days=7)) & (frame.index < end_stamp)
    ].copy()
    body = (frame.close - frame.open).abs()
    bar_range = frame.high - frame.low
    body_average = _rolling_by_segment(body, frame.segment, BODY_LOOKBACK, "mean")
    prior_high = _rolling_by_segment(frame.high, frame.segment, SWING_LOOKBACK, "max")
    prior_low = _rolling_by_segment(frame.low, frame.segment, SWING_LOOKBACK, "min")
    prior = frame.groupby("segment", sort=False).shift(1)
    quality = (
        frame.eligible.fillna(False).astype(bool)
        & prior.eligible.fillna(False).astype(bool)
        & body_average.gt(0)
        & bar_range.gt(0)
    )
    displacement = body.ge(BODY_MULTIPLIER * body_average)
    close_location = (frame.close - frame.low) / bar_range.replace(0, np.nan)
    long = (
        quality & displacement & frame.close.gt(frame.open)
        & prior.close.lt(prior.open)
        & frame.close.gt(prior_high)
        & close_location.ge(CLOSE_EXTREME_FRACTION)
    )
    short = (
        quality & displacement & frame.close.lt(frame.open)
        & prior.close.gt(prior.open)
        & frame.close.lt(prior_low)
        & close_location.le(1.0 - CLOSE_EXTREME_FRACTION)
    )
    selected = frame.loc[long | short]
    sides = pd.Series(np.where(long.loc[selected.index], 1, -1), index=selected.index)
    zones = pd.DataFrame({
        "created_at": selected.index,
        "displacement_bar_start": selected.get(
            "bar_start", pd.Series(selected.index - pd.Timedelta(minutes=15), index=selected.index)
        ).to_numpy(),
        "side": sides.astype(int).to_numpy(),
        "direction": np.where(sides.eq(1), "long", "short"),
        "zone_low": prior.loc[selected.index, "low"].astype(float).to_numpy(),
        "zone_high": prior.loc[selected.index, "high"].astype(float).to_numpy(),
        "displacement_open": selected.open.astype(float).to_numpy(),
        "displacement_close": selected.close.astype(float).to_numpy(),
        "displacement_body": body.loc[selected.index].astype(float).to_numpy(),
        "prior_body_average": body_average.loc[selected.index].astype(float).to_numpy(),
        "instrument_id": selected.instrument_id.astype(int).to_numpy(),
    })
    zones = zones.loc[
        zones.created_at < end_stamp
    ].sort_values("created_at", kind="mergesort").reset_index(drop=True)
    zones.insert(0, "zone_id", np.arange(len(zones), dtype=int))
    return zones


def _minute_features(
    minute: pd.DataFrame, hourly: pd.DataFrame, start: str, end: str
) -> pd.DataFrame:
    required = {"open", "high", "low", "close", "volume", "instrument_id", "eligible"}
    frame = _validate_indexed(minute, "minute", required)
    hour = _validate_indexed(
        hourly, "hourly", {"close", "ema20", "instrument_id", "eligible"}
    )
    start_stamp = pd.Timestamp(start, tz="UTC")
    end_stamp = pd.Timestamp(end, tz="UTC")
    frame = frame.loc[
        (frame.index >= start_stamp - pd.Timedelta(days=2)) & (frame.index < end_stamp)
    ].copy()
    frame["session_key"] = session_dates(frame.index)
    group_keys = pd.Series(
        list(zip(frame.session_key, frame.instrument_id.astype(int))),
        index=frame.index,
        dtype="object",
    )
    same_group = group_keys.eq(group_keys.shift(1))
    unexplained_gap = same_group & frame.index.to_series().diff().ne(
        pd.Timedelta(minutes=1)
    )
    expected_open = pd.DatetimeIndex(
        frame.session_key - pd.Timedelta(days=1) + pd.Timedelta(hours=18)
    ).tz_localize("America/New_York").tz_convert("UTC")
    incomplete_start = ~same_group & frame.index.to_series().ne(expected_open)
    quality_break = (
        ~frame.eligible.fillna(False).astype(bool)
        | unexplained_gap
        | incomplete_start
    )
    frame["session_vwap_eligible"] = ~quality_break.groupby(
        group_keys, sort=False
    ).cummax()
    typical = (frame.high + frame.low + frame.close) / 3.0
    volume = frame.volume.clip(lower=0).astype(float)
    cumulative_volume = volume.groupby(group_keys, sort=False).cumsum()
    frame["session_vwap"] = (
        (typical * volume).groupby(group_keys, sort=False).cumsum()
        / cumulative_volume.replace(0, np.nan)
    )
    frame["decision_time"] = frame.index + pd.Timedelta(minutes=1)

    right = hour[["close", "ema20", "instrument_id", "eligible"]].copy()
    right = right.rename(columns={
        "close": "hour_close",
        "ema20": "hour_ema20",
        "instrument_id": "hour_instrument_id",
        "eligible": "hour_eligible",
    })
    right["hour_available_at"] = right.index
    right = right.reset_index(drop=True).sort_values("hour_available_at")
    left = pd.DataFrame({
        "decision_time": frame.decision_time,
        "row_number": np.arange(len(frame), dtype=int),
    }).sort_values("decision_time")
    aligned = pd.merge_asof(
        left,
        right,
        left_on="decision_time",
        right_on="hour_available_at",
        direction="backward",
        tolerance=pd.Timedelta(minutes=60),
    ).sort_values("row_number")
    aligned.index = frame.index
    for column in (
        "hour_close", "hour_ema20", "hour_instrument_id", "hour_eligible",
        "hour_available_at",
    ):
        frame[column] = aligned[column]
    frame["context_eligible"] = (
        frame.eligible.fillna(False).astype(bool)
        & frame.session_vwap_eligible
        & frame.hour_eligible.fillna(False).astype(bool)
        & frame.instrument_id.eq(frame.hour_instrument_id)
        & frame[["session_vwap", "hour_close", "hour_ema20"]].notna().all(axis=1)
        & (frame.decision_time - frame.hour_available_at).lt(pd.Timedelta(minutes=60))
    )
    return frame


def build_signals(
    minute: pd.DataFrame,
    fifteen: pd.DataFrame,
    hourly: pd.DataFrame,
    start: str,
    end: str,
) -> tuple[pd.DataFrame, dict]:
    """Build causal first-retest signals without examining trade outcomes."""
    start_stamp = pd.Timestamp(start, tz="UTC")
    end_stamp = pd.Timestamp(end, tz="UTC")
    zones = build_zones(fifteen, start, end)
    frame = _minute_features(minute, hourly, start, end)
    timestamps = frame.index
    session_values = frame.session_key.to_numpy(dtype="datetime64[ns]")
    ids = frame.instrument_id.to_numpy(dtype=np.int64)
    eligible = frame.eligible.fillna(False).to_numpy(dtype=bool)
    rows: list[dict] = []
    diagnostics = {
        "zones": len(zones),
        "zones_without_retest": 0,
        "first_retest_outside_coverage": 0,
        "failed_rejection": 0,
        "failed_confirmation": 0,
        "confirmation_outside_entry_window": 0,
        "trend_or_vwap_rejected": 0,
        "raw_signals": 0,
    }

    for zone in zones.itertuples(index=False):
        location = int(timestamps.searchsorted(zone.created_at, side="left"))
        if location >= len(frame):
            diagnostics["zones_without_retest"] += 1
            continue
        if timestamps[location] != zone.created_at:
            diagnostics["first_retest_outside_coverage"] += 1
            continue
        zone_session = pd.Timestamp(session_dates(pd.DatetimeIndex([zone.created_at]))[0])
        touch = None
        previous_time = None
        while location < len(frame):
            stamp = timestamps[location]
            if pd.Timestamp(session_values[location]) != zone_session or ids[location] != zone.instrument_id:
                break
            if previous_time is not None and stamp - previous_time != pd.Timedelta(minutes=1):
                break
            previous_time = stamp
            if not eligible[location]:
                diagnostics["first_retest_outside_coverage"] += 1
                break
            candle = frame.iloc[location]
            if float(candle.low) <= zone.zone_high and float(candle.high) >= zone.zone_low:
                touch = location
                break
            location += 1
        if touch is None:
            diagnostics["zones_without_retest"] += 1
            continue

        retest = frame.iloc[touch]
        rejection = (
            float(retest.low) <= zone.zone_high
            and float(retest.close) > zone.zone_high
            and float(retest.close) > float(retest.open)
            if zone.side == 1
            else (
                float(retest.high) >= zone.zone_low
                and float(retest.close) < zone.zone_low
                and float(retest.close) < float(retest.open)
            )
        )
        if not rejection:
            diagnostics["failed_rejection"] += 1
            continue

        confirmation = None
        for offset in range(1, CONFIRMATION_MINUTES + 1):
            candidate_location = touch + offset
            if candidate_location >= len(frame):
                break
            candidate = frame.iloc[candidate_location]
            if (
                timestamps[candidate_location] - timestamps[candidate_location - 1]
                != pd.Timedelta(minutes=1)
                or ids[candidate_location] != zone.instrument_id
                or pd.Timestamp(session_values[candidate_location]) != zone_session
                or not eligible[candidate_location]
            ):
                break
            invalidated = (
                float(candidate.close) < zone.zone_low
                if zone.side == 1
                else float(candidate.close) > zone.zone_high
            )
            if invalidated:
                break
            broke = (
                float(candidate.close) > float(retest.high)
                if zone.side == 1
                else float(candidate.close) < float(retest.low)
            )
            if broke:
                confirmation = candidate_location
                break
        if confirmation is None:
            diagnostics["failed_confirmation"] += 1
            continue

        confirm = frame.iloc[confirmation]
        fill_time = timestamps[confirmation] + pd.Timedelta(minutes=1)
        session = entry_session(fill_time)
        if session is None or fill_time < start_stamp or fill_time >= end_stamp:
            diagnostics["confirmation_outside_entry_window"] += 1
            continue
        aligned = bool(confirm.context_eligible) and (
            float(confirm.hour_close) > float(confirm.hour_ema20)
            and float(confirm.close) > float(confirm.session_vwap)
            if zone.side == 1
            else (
                float(confirm.hour_close) < float(confirm.hour_ema20)
                and float(confirm.close) < float(confirm.session_vwap)
            )
        )
        if not aligned:
            diagnostics["trend_or_vwap_rejected"] += 1
            continue

        extreme = min(zone.zone_low, float(retest.low)) if zone.side == 1 else max(
            zone.zone_high, float(retest.high)
        )
        raw_stop = extreme - STOP_BUFFER_TICKS * TICK * zone.side
        stop = tick(raw_stop, up=zone.side < 0)
        rows.append({
            "prospective_fill_time": fill_time,
            "signal_time": timestamps[confirmation] + pd.Timedelta(minutes=1),
            "confirmation_bar_open": timestamps[confirmation],
            "retest_bar_open": timestamps[touch],
            "displacement_available_at": zone.created_at,
            "zone_id": int(zone.zone_id),
            "side": int(zone.side),
            "direction": zone.direction,
            "stop": stop,
            "zone_low": float(zone.zone_low),
            "zone_high": float(zone.zone_high),
            "instrument_id": int(zone.instrument_id),
            "entry_session": session,
            "hour_close": float(confirm.hour_close),
            "hour_ema20": float(confirm.hour_ema20),
            "session_vwap": float(confirm.session_vwap),
            "confirmation_close": float(confirm.close),
            "strategy_id": STRATEGY_ID,
        })
    diagnostics["raw_signals"] = len(rows)
    if not rows:
        columns = [
            "prospective_fill_time", "signal_time", "confirmation_bar_open",
            "retest_bar_open", "displacement_available_at", "zone_id", "side",
            "direction", "stop", "zone_low", "zone_high", "instrument_id",
            "entry_session", "hour_close", "hour_ema20", "session_vwap",
            "confirmation_close", "strategy_id",
        ]
        return pd.DataFrame(columns=columns), diagnostics
    signals = pd.DataFrame(rows).sort_values(
        ["prospective_fill_time", "displacement_available_at"],
        ascending=[True, False],
        kind="mergesort",
    )
    duplicates = int(signals.prospective_fill_time.duplicated(keep="first").sum())
    signals = signals.drop_duplicates("prospective_fill_time", keep="first")
    signals = signals.sort_values("prospective_fill_time", kind="mergesort").reset_index(drop=True)
    diagnostics["same_fill_time_deduplicated"] = duplicates
    diagnostics["signals"] = len(signals)
    return signals, diagnostics


def _max_drawdown(values: pd.Series, starting_value: float = 25_000.0) -> float:
    if values.empty:
        return 0.0
    equity = starting_value + values.cumsum()
    peaks = equity.cummax().clip(lower=starting_value)
    return float((peaks - equity).max())


def run_backtest(
    minute: pd.DataFrame,
    signals: pd.DataFrame,
    start: str,
    end: str,
    target_r: float,
    *,
    quantity: int = QUANTITY,
    commission: float = COMMISSION_PER_CONTRACT_SIDE,
    slippage: float = SLIPPAGE_POINTS_PER_SIDE,
) -> dict:
    """Route one position and hold it to stop, target, or 16:45 New York."""
    if target_r not in TARGET_RS:
        raise ValueError(f"target_r must be one of {TARGET_RS}")
    if quantity <= 0 or not isinstance(quantity, int):
        raise ValueError("quantity must be a positive integer")
    if not all(math.isfinite(value) and value >= 0 for value in (commission, slippage)):
        raise ValueError("costs must be finite and nonnegative")
    frame = _validate_indexed(
        minute,
        "execution minute",
        {"open", "high", "low", "close", "instrument_id", "eligible"},
    )
    start_stamp = pd.Timestamp(start, tz="UTC")
    end_stamp = pd.Timestamp(end, tz="UTC")
    frame = frame.loc[(frame.index >= start_stamp) & (frame.index < end_stamp)].copy()
    chosen = signals.loc[
        (pd.to_datetime(signals.prospective_fill_time, utc=True) >= start_stamp)
        & (pd.to_datetime(signals.prospective_fill_time, utc=True) < end_stamp)
    ].copy()
    chosen["prospective_fill_time"] = pd.to_datetime(
        chosen.prospective_fill_time, utc=True
    ).dt.as_unit("ns")
    chosen = chosen.sort_values("prospective_fill_time", kind="mergesort")
    if chosen.prospective_fill_time.duplicated().any():
        raise ValueError("Signals must have unique prospective fill times")

    locations = frame.index.get_indexer(pd.DatetimeIndex(chosen.prospective_fill_time))
    ids = frame.instrument_id.to_numpy(dtype=np.int64)
    eligible = frame.eligible.fillna(False).to_numpy(dtype=bool)
    ns = frame.index.asi8
    session_key = session_dates(frame.index)
    local = frame.index.tz_convert("America/New_York")
    clock = (local.hour * 60 + local.minute).to_numpy()
    diagnostics = {
        "signals": len(chosen),
        "missing_entry_minute": int((locations < 0).sum()),
        "position_busy": 0,
        "invalid_entry": 0,
        "invalid_stop_width": 0,
        "filled": 0,
    }
    invalid_stop_widths: list[float] = []
    trades: list[dict] = []
    unavailable_until = -1
    cash = 25_000.0
    marked_peak = cash
    max_marked_drawdown = 0.0
    error = None

    def observe(open_profit: float) -> None:
        nonlocal marked_peak, max_marked_drawdown
        equity = cash + open_profit
        marked_peak = max(marked_peak, equity)
        max_marked_drawdown = max(max_marked_drawdown, marked_peak - equity)

    for record, location in zip(chosen.to_dict("records"), locations):
        if location < 0:
            continue
        if location <= unavailable_until:
            diagnostics["position_busy"] += 1
            continue
        side = int(record["side"])
        if (
            side not in (-1, 1)
            or not eligible[location]
            or ids[location] != int(record["instrument_id"])
            or entry_session(frame.index[location]) is None
        ):
            diagnostics["invalid_entry"] += 1
            continue
        entry_reference = float(frame.open.iloc[location])
        entry_fill = tick(entry_reference + side * slippage, up=side > 0)
        stop = tick(float(record["stop"]), up=side < 0)
        initial_r = (entry_fill - stop) * side
        if not math.isfinite(initial_r) or initial_r <= 0 or initial_r > MAX_STOP_POINTS:
            diagnostics["invalid_stop_width"] += 1
            if math.isfinite(initial_r) and initial_r > 0:
                invalid_stop_widths.append(float(initial_r))
            continue
        target = tick(entry_fill + side * target_r * initial_r, up=side < 0)
        diagnostics["filled"] += 1
        entry_commission = quantity * commission
        cash -= entry_commission
        observe(0.0)
        trade_session = session_key[location]
        exit_location = None
        exit_reference = None
        exit_reason = None
        mfe = 0.0
        mae = 0.0

        for i in range(location, len(frame)):
            if i > location:
                if ns[i] - ns[i - 1] != 60_000_000_000:
                    error = {
                        "timestamp": frame.index[i].isoformat(),
                        "reason": "Missing minute while exposed",
                    }
                    break
                if ids[i] != ids[i - 1] or ids[i] != ids[location]:
                    error = {
                        "timestamp": frame.index[i].isoformat(),
                        "reason": "Contract changed while exposed",
                    }
                    break
                if not eligible[i]:
                    error = {
                        "timestamp": frame.index[i].isoformat(),
                        "reason": "Ineligible minute while exposed",
                    }
                    break
                if session_key[i] != trade_session:
                    error = {
                        "timestamp": frame.index[i].isoformat(),
                        "reason": "Position crossed the futures-session boundary",
                    }
                    break
            o = float(frame.open.iloc[i])
            high = float(frame.high.iloc[i])
            low = float(frame.low.iloc[i])
            close = float(frame.close.iloc[i])
            if clock[i] >= CUTOFF_MINUTE_NY and clock[i] < 17 * 60:
                exit_location = i
                exit_reference = o
                exit_reason = "session_cutoff"
                break
            open_through_stop = o <= stop if side == 1 else o >= stop
            if open_through_stop:
                observe((o - entry_fill) * side * POINT_VALUE * quantity)
                mae = min(mae, (o - entry_fill) * side)
                exit_location = i
                exit_reference = o
                exit_reason = "stop"
                break
            open_through_target = o >= target if side == 1 else o <= target
            if open_through_target:
                observe((target - entry_fill) * side * POINT_VALUE * quantity)
                mfe = max(mfe, (target - entry_fill) * side)
                exit_location = i
                exit_reference = target
                exit_reason = "target"
                break
            favorable = (high - entry_fill) if side == 1 else (entry_fill - low)
            adverse = (low - entry_fill) if side == 1 else (entry_fill - high)
            stop_hit = low <= stop if side == 1 else high >= stop
            target_hit = high >= target if side == 1 else low <= target
            if stop_hit:
                if not target_hit:
                    observe(favorable * POINT_VALUE * quantity)
                    mfe = max(mfe, favorable)
                reference = min(o, stop) if side == 1 else max(o, stop)
                observe((reference - entry_fill) * side * POINT_VALUE * quantity)
                mae = min(mae, (reference - entry_fill) * side)
                exit_location = i
                exit_reference = reference
                exit_reason = "stop"
                break
            if target_hit:
                observe(adverse * POINT_VALUE * quantity)
                observe((target - entry_fill) * side * POINT_VALUE * quantity)
                mfe = max(mfe, (target - entry_fill) * side)
                mae = min(mae, adverse)
                exit_location = i
                exit_reference = target
                exit_reason = "target"
                break
            mfe = max(mfe, favorable)
            mae = min(mae, adverse)
            observe(favorable * POINT_VALUE * quantity)
            observe(adverse * POINT_VALUE * quantity)
            observe((close - entry_fill) * side * POINT_VALUE * quantity)
        if error is not None:
            break
        if exit_location is None or exit_reference is None:
            error = {
                "timestamp": frame.index[-1].isoformat(),
                "reason": "Dataset ended while exposed",
            }
            break

        exit_fill = tick(exit_reference - side * slippage, up=side < 0)
        gross_before_costs = (
            (exit_reference - entry_reference) * side * POINT_VALUE * quantity
        )
        entry_slippage = (
            (entry_fill - entry_reference) * side * POINT_VALUE * quantity
        )
        exit_slippage = (
            (exit_reference - exit_fill) * side * POINT_VALUE * quantity
        )
        commission_dollars = 2 * commission * quantity
        net = (
            (exit_fill - entry_fill) * side * POINT_VALUE * quantity
            - commission_dollars
        )
        cash += (
            (exit_fill - entry_fill) * side * POINT_VALUE * quantity
            - quantity * commission
        )
        observe(0.0)
        trades.append({
            "entry_time": frame.index[location].isoformat(),
            "exit_time": frame.index[exit_location].isoformat(),
            "entry_reference": entry_reference,
            "entry_price": entry_fill,
            "exit_reference": float(exit_reference),
            "exit_price": exit_fill,
            "stop_price": stop,
            "target_price": target,
            "target_r": target_r,
            "initial_r_points": initial_r,
            "side": side,
            "direction": "long" if side == 1 else "short",
            "quantity": quantity,
            "entry_session": record["entry_session"],
            "exit_reason": exit_reason,
            "gross_before_costs": round(gross_before_costs, 8),
            "commission_dollars": round(commission_dollars, 8),
            "slippage_dollars": round(entry_slippage + exit_slippage, 8),
            "net_dollars": round(net, 8),
            "r_multiple": net / (initial_r * POINT_VALUE * quantity),
            "mfe_points": mfe,
            "mae_points": mae,
            "elapsed_minutes": int(exit_location - location),
            "instrument_id": int(ids[location]),
            "ny_session": str(pd.Timestamp(trade_session).date()),
            "entry_date": frame.index[location].tz_convert("America/New_York").strftime("%Y-%m-%d"),
            "zone_id": int(record["zone_id"]),
            "final_equity": round(cash, 8),
        })
        unavailable_until = exit_location

    trade_frame = pd.DataFrame(trades)
    if trade_frame.empty:
        closed_dd = eod_dd = 0.0
    else:
        closed_dd = _max_drawdown(trade_frame.net_dollars.astype(float))
        daily = trade_frame.groupby("ny_session", sort=True).net_dollars.sum()
        eod_dd = _max_drawdown(daily.astype(float))
    diagnostics.update({
        "invalid_stop_min_points": min(invalid_stop_widths) if invalid_stop_widths else None,
        "invalid_stop_median_points": (
            float(np.median(invalid_stop_widths)) if invalid_stop_widths else None
        ),
        "invalid_stop_max_points": max(invalid_stop_widths) if invalid_stop_widths else None,
    })
    return {
        "trades": trade_frame,
        "diagnostics": diagnostics,
        "error": error,
        "final_equity": cash,
        "closed_trade_max_drawdown": closed_dd,
        "eod_max_drawdown": eod_dd,
        "marked_max_drawdown": max_marked_drawdown,
    }


def performance_metrics(result: dict, available_days: int) -> dict:
    """Summarize executable, non-overlapping trades after modeled costs."""
    trades = result["trades"]
    if trades.empty:
        return {
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": None,
            "profit_factor": None,
            "gross_before_costs": 0.0,
            "modeled_costs": 0.0,
            "net_pnl": 0.0,
            "average_trade": None,
            "expectancy_r": None,
            "trades_per_available_day": 0.0,
            "active_trade_days": 0,
            "max_consecutive_losses": 0,
            "closed_trade_max_drawdown": 0.0,
            "eod_max_drawdown": 0.0,
            "marked_max_drawdown": 0.0,
        }
    pnl = trades.net_dollars.astype(float)
    winners = pnl[pnl > 0]
    losers = pnl[pnl < 0]
    streak = maximum = 0
    for value in pnl:
        streak = streak + 1 if value < 0 else 0
        maximum = max(maximum, streak)
    return {
        "trades": len(trades),
        "wins": len(winners),
        "losses": len(losers),
        "win_rate": float(pnl.gt(0).mean() * 100),
        "profit_factor": (
            float(winners.sum() / abs(losers.sum()))
            if len(losers)
            else (float("inf") if len(winners) else None)
        ),
        "gross_before_costs": float(trades.gross_before_costs.sum()),
        "commissions": float(trades.commission_dollars.sum()),
        "slippage_dollars": float(trades.slippage_dollars.sum()),
        "modeled_costs": float(
            trades.commission_dollars.sum() + trades.slippage_dollars.sum()
        ),
        "net_pnl": float(pnl.sum()),
        "average_trade": float(pnl.mean()),
        "average_winner": float(winners.mean()) if len(winners) else None,
        "average_loser": float(losers.mean()) if len(losers) else None,
        "payoff_ratio": (
            float(winners.mean() / abs(losers.mean()))
            if len(winners) and len(losers)
            else None
        ),
        "expectancy_r": float(trades.r_multiple.mean()),
        "trades_per_available_day": len(trades) / available_days if available_days else 0.0,
        "active_trade_days": int(trades.entry_date.nunique()),
        "max_consecutive_losses": maximum,
        "closed_trade_max_drawdown": float(result["closed_trade_max_drawdown"]),
        "eod_max_drawdown": float(result["eod_max_drawdown"]),
        "marked_max_drawdown": float(result["marked_max_drawdown"]),
    }


def available_entry_dates(minute: pd.DataFrame, start: str, end: str) -> set[str]:
    """Count dates with at least one eligible minute in either entry window."""
    frame = _validate_indexed(minute, "minute", {"eligible"})
    start_stamp = pd.Timestamp(start, tz="UTC")
    end_stamp = pd.Timestamp(end, tz="UTC")
    frame = frame.loc[(frame.index >= start_stamp) & (frame.index < end_stamp)]
    dates = set()
    for stamp, is_eligible in zip(frame.index + pd.Timedelta(minutes=1), frame.eligible):
        if bool(is_eligible) and entry_session(stamp) is not None:
            dates.add(stamp.tz_convert("America/New_York").strftime("%Y-%m-%d"))
    return dates
