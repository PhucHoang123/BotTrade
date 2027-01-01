"""Frozen five-minute MNQ New York regime router.

``MNQ_NY_5M_REGIME_SCALPER_V1`` is a single, predeclared hypothesis.  It uses
only completed cash-session bars, fills at the next minute open (the completed
five-minute boundary), and routes at most one one-contract position.  This
module contains no account-loss rules, sizing changes, news filter, or broker
integration.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


STRATEGY_NAME = "MNQ_NY_5M_REGIME_SCALPER_V1"
NY = "America/New_York"
TICK_SIZE = 0.25
POINT_VALUE = 2.0
CONTRACTS = 1
COMMISSION_PER_SIDE = 0.50
SESSION_OPEN_MINUTE = 9 * 60 + 30
SESSION_CLOSE_MINUTE = 16 * 60
FIRST_FILL_MINUTE = 10 * 60 + 40
LAST_FILL_MINUTE = 15 * 60 + 30
ATR_LENGTH = 14
EMA_LENGTH = 9
ER_LENGTH = 12
ER_TREND_THRESHOLD = 0.35
BALANCE_BAND_ATR = 0.75
TREND_TARGET_R = 2.0
BALANCE_TARGET_R = 1.5
MAX_HOLD_MINUTES = 30
COOLDOWN_MINUTES = 10
MAX_FILLS_PER_DATE = 5
BOOTSTRAP_SEED = 1729
BOOTSTRAP_REPS = 2000
BOOTSTRAP_BLOCK_DAYS = 5
STOP_FIRST = "stop_first"
TARGET_FIRST = "target_first"
SLIPPAGE_SCENARIOS = {
    "baseline_$2": 0.25,
    "mid_$3": 0.50,
    "stress_$5": 1.00,
}
TIME_BUCKETS = (
    ("10:40-11:29", 10 * 60 + 40, 11 * 60 + 30),
    ("11:30-12:59", 11 * 60 + 30, 13 * 60),
    ("13:00-14:29", 13 * 60, 14 * 60 + 30),
    ("14:30-15:30", 14 * 60 + 30, 15 * 60 + 31),
)


def _utc_stamp(value: str | pd.Timestamp) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def _validate_minute(minute: pd.DataFrame) -> pd.DataFrame:
    required = {"open", "high", "low", "close", "volume", "instrument_id", "eligible"}
    missing = sorted(required - set(minute.columns))
    if missing:
        raise ValueError(f"Minute data missing columns: {missing}")
    if not isinstance(minute.index, pd.DatetimeIndex) or minute.index.tz is None:
        raise ValueError("Minute data needs a timezone-aware DatetimeIndex")
    if minute.empty or minute.index.has_duplicates or not minute.index.is_monotonic_increasing:
        raise ValueError("Minute data needs a nonempty unique increasing index")
    frame = minute.copy()
    frame.index = frame.index.tz_convert("UTC").as_unit("ns")
    if not frame.index.equals(frame.index.floor("min")):
        raise ValueError("Minute timestamps must be on the minute grid")
    numeric = frame[["open", "high", "low", "close", "volume", "instrument_id"]]
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Minute data contains nonfinite values")
    valid = (
        frame[["open", "high", "low", "close"]].gt(0).all(axis=1)
        & frame.low.le(frame[["open", "close"]].min(axis=1))
        & frame.high.ge(frame[["open", "close"]].max(axis=1))
        & frame.high.ge(frame.low)
        & frame.volume.ge(0)
    )
    if not valid.all():
        raise ValueError("Minute data contains invalid OHLCV relationships")
    frame["eligible"] = frame.eligible.fillna(False).astype(bool)
    frame["instrument_id"] = frame.instrument_id.astype("int64")
    return frame


def eligible_cash_dates(
    minute: pd.DataFrame, start: str | pd.Timestamp, end: str | pd.Timestamp
) -> pd.DatetimeIndex:
    """Return dates with every 09:30..16:00 minute and one eligible contract."""
    frame = _validate_minute(minute)
    start_stamp, end_stamp = _utc_stamp(start), _utc_stamp(end)
    if end_stamp <= start_stamp:
        raise ValueError("end must be later than start")
    local = frame.index.tz_convert(NY)
    clock = local.hour * 60 + local.minute
    mask = (
        (frame.index >= start_stamp)
        & (frame.index < end_stamp)
        & (local.dayofweek < 5)
        & (clock >= SESSION_OPEN_MINUTE)
        & (clock <= SESSION_CLOSE_MINUTE)
    )
    cash = frame.loc[mask].copy()
    cash["session_date"] = local[mask].tz_localize(None).normalize()
    expected = SESSION_CLOSE_MINUTE - SESSION_OPEN_MINUTE + 1
    accepted: list[pd.Timestamp] = []
    for date, rows in cash.groupby("session_date", sort=True):
        row_local = rows.index.tz_convert(NY)
        row_clock = row_local.hour * 60 + row_local.minute
        if (
            len(rows) == expected
            and int(row_clock[0]) == SESSION_OPEN_MINUTE
            and int(row_clock[-1]) == SESSION_CLOSE_MINUTE
            and np.all(np.diff(rows.index.asi8) == 60_000_000_000)
            and bool(rows.eligible.all())
            and rows.instrument_id.nunique() == 1
        ):
            accepted.append(pd.Timestamp(date))
    return pd.DatetimeIndex(accepted).sort_values()


def build_cash_bars(
    minute: pd.DataFrame, start: str | pd.Timestamp, end: str | pd.Timestamp
) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """Build exact five-minute cash bars indexed by their availability time."""
    frame = _validate_minute(minute)
    dates = eligible_cash_dates(frame, start, end)
    local = frame.index.tz_convert(NY)
    clock = local.hour * 60 + local.minute
    labels = local.tz_localize(None).normalize()
    mask = (
        labels.isin(dates)
        & (clock >= SESSION_OPEN_MINUTE)
        & (clock < SESSION_CLOSE_MINUTE)
    )
    cash = frame.loc[mask].copy()
    cash["session_date"] = labels[mask]
    cash["bucket"] = ((clock[mask] - SESSION_OPEN_MINUTE) // 5).astype(int)
    grouped = cash.groupby(["session_date", "bucket"], sort=True)
    bars = grouped.agg(
        bar_start=("open", lambda values: values.index[0]),
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        instrument_id=("instrument_id", "first"),
        observations=("open", "size"),
        contracts=("instrument_id", "nunique"),
        eligible_minutes=("eligible", "sum"),
    ).reset_index()
    if not bars.empty and not (
        bars.observations.eq(5)
        & bars.contracts.eq(1)
        & bars.eligible_minutes.eq(5)
    ).all():
        raise ValueError("An admitted cash date did not form exact five-minute bars")
    bars["bar_start"] = pd.DatetimeIndex(bars.bar_start).as_unit("ns")
    bars["source_available_at"] = bars.bar_start + pd.Timedelta(minutes=5)
    bars["bar_end"] = bars.source_available_at
    bars["instrument_id"] = bars.instrument_id.astype("int64")
    bars = bars.set_index("source_available_at", drop=False)
    bars.index.name = "decision_time"
    return bars, dates


def attach_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Attach cash-reset ATR14, EMA9, VWAP and ER12 using completed bars only."""
    required = {
        "session_date", "open", "high", "low", "close", "volume",
        "instrument_id", "bar_start", "bar_end", "source_available_at",
    }
    missing = sorted(required - set(bars.columns))
    if missing:
        raise ValueError(f"Bars missing columns: {missing}")
    result_parts: list[pd.DataFrame] = []
    for _, rows in bars.groupby("session_date", sort=True):
        rows = rows.sort_index(kind="mergesort").copy()
        previous = rows.close.shift(1)
        rows["tr"] = pd.concat(
            [
                rows.high - rows.low,
                (rows.high - previous).abs(),
                (rows.low - previous).abs(),
            ],
            axis=1,
        ).max(axis=1)
        rows["atr14"] = rows.tr.rolling(ATR_LENGTH, min_periods=ATR_LENGTH).mean()
        rows["ema9"] = rows.close.ewm(
            span=EMA_LENGTH, adjust=False, min_periods=EMA_LENGTH
        ).mean()
        rows["ema9_lag3"] = rows.ema9.shift(3)
        typical = (rows.high + rows.low + rows.close) / 3.0
        cumulative_volume = rows.volume.astype(float).cumsum()
        numerator = (typical * rows.volume.astype(float)).cumsum()
        rows["vwap"] = numerator.div(cumulative_volume.where(cumulative_volume.gt(0)))
        rows["direction_12"] = rows.close - rows.close.shift(ER_LENGTH)
        denominator = rows.close.diff().abs().rolling(
            ER_LENGTH, min_periods=ER_LENGTH
        ).sum()
        rows["er12"] = rows.direction_12.abs().div(denominator)
        rows.loc[denominator.eq(0) & denominator.notna(), "er12"] = 0.0
        result_parts.append(rows)
    if not result_parts:
        return bars.copy()
    return pd.concat(result_parts).sort_index(kind="mergesort")


def signals_from_features(features: pd.DataFrame) -> pd.DataFrame:
    """Apply the frozen exclusive trend/balance setup rules."""
    rows: list[dict] = []
    for row in features.sort_index(kind="mergesort").itertuples():
        fill_time = pd.Timestamp(row.source_available_at)
        local = fill_time.tz_convert(NY)
        clock = local.hour * 60 + local.minute
        finite = all(
            math.isfinite(float(value))
            for value in (row.atr14, row.ema9, row.ema9_lag3, row.vwap, row.er12)
        )
        if not finite or not (FIRST_FILL_MINUTE <= clock <= LAST_FILL_MINUTE):
            continue
        sleeve: str | None = None
        side = 0
        target_r = math.nan
        if row.er12 >= ER_TREND_THRESHOLD:
            sleeve = "trend"
            target_r = TREND_TARGET_R
            if (
                row.direction_12 > 0 and row.close > row.vwap
                and row.ema9 > row.ema9_lag3 and row.low <= row.ema9
                and row.close > row.ema9 and row.close > row.open
            ):
                side = 1
            elif (
                row.direction_12 < 0 and row.close < row.vwap
                and row.ema9 < row.ema9_lag3 and row.high >= row.ema9
                and row.close < row.ema9 and row.close < row.open
            ):
                side = -1
        else:
            sleeve = "balance"
            target_r = BALANCE_TARGET_R
            lower = row.vwap - BALANCE_BAND_ATR * row.atr14
            upper = row.vwap + BALANCE_BAND_ATR * row.atr14
            if row.low <= lower and lower < row.close < row.vwap and row.close > row.open:
                side = 1
            elif row.high >= upper and row.vwap < row.close < upper and row.close < row.open:
                side = -1
        if not side:
            continue
        rows.append({
            "signal_bar_start": row.bar_start,
            "signal_bar_end": row.bar_end,
            "source_available_at": fill_time,
            "prospective_fill_time": fill_time,
            "session_date": pd.Timestamp(row.session_date).strftime("%Y-%m-%d"),
            "instrument_id": int(row.instrument_id),
            "sleeve": sleeve,
            "side": side,
            "direction": "long" if side == 1 else "short",
            "target_r": target_r,
            "signal_open": float(row.open),
            "signal_high": float(row.high),
            "signal_low": float(row.low),
            "signal_close": float(row.close),
            "atr14": float(row.atr14),
            "ema9": float(row.ema9),
            "ema9_lag3": float(row.ema9_lag3),
            "vwap": float(row.vwap),
            "er12": float(row.er12),
            "direction_12": float(row.direction_12),
        })
    columns = [
        "signal_id", "signal_bar_start", "signal_bar_end", "source_available_at",
        "prospective_fill_time", "session_date", "instrument_id", "sleeve",
        "side", "direction", "target_r", "signal_open", "signal_high",
        "signal_low", "signal_close", "atr14", "ema9", "ema9_lag3",
        "vwap", "er12", "direction_12",
    ]
    signals = pd.DataFrame(rows)
    if signals.empty:
        return pd.DataFrame(columns=columns)
    signals = signals.sort_values(
        ["prospective_fill_time", "sleeve", "side"], kind="mergesort"
    ).reset_index(drop=True)
    signals.insert(0, "signal_id", np.arange(len(signals), dtype=int))
    return signals.loc[:, columns]


def build_signals(
    minute: pd.DataFrame, start: str | pd.Timestamp, end: str | pd.Timestamp
) -> tuple[pd.DataFrame, pd.DatetimeIndex, dict]:
    bars, dates = build_cash_bars(minute, start, end)
    features = attach_features(bars)
    signals = signals_from_features(features)
    audit = {
        "eligible_cash_dates": int(len(dates)),
        "cash_five_minute_bars": int(len(bars)),
        "finite_feature_bars": int(
            features[["atr14", "ema9", "ema9_lag3", "vwap", "er12"]]
            .notna().all(axis=1).sum()
        ),
        "candidates": int(len(signals)),
        "trend_candidates": int(signals.sleeve.eq("trend").sum()) if len(signals) else 0,
        "balance_candidates": int(signals.sleeve.eq("balance").sum()) if len(signals) else 0,
        "long_candidates": int(signals.side.eq(1).sum()) if len(signals) else 0,
        "short_candidates": int(signals.side.eq(-1).sum()) if len(signals) else 0,
    }
    return signals, dates, audit


def _round_up_tick(points: float) -> float:
    return math.ceil((points - 1e-12) / TICK_SIZE) * TICK_SIZE


def _time_bucket(stamp: pd.Timestamp) -> str:
    local = stamp.tz_convert(NY)
    clock = local.hour * 60 + local.minute
    for label, start, end in TIME_BUCKETS:
        if start <= clock < end:
            return label
    raise ValueError(f"Fill outside frozen time buckets: {stamp}")


def route_signals(
    minute: pd.DataFrame,
    signals: pd.DataFrame,
    *,
    slippage_points: float,
    collision_policy: str = STOP_FIRST,
) -> tuple[pd.DataFrame, dict]:
    """Route the candidates with one position, a ten-minute cooldown and cap five."""
    if collision_policy not in (STOP_FIRST, TARGET_FIRST):
        raise ValueError("Unknown collision policy")
    if not math.isfinite(slippage_points) or slippage_points < 0:
        raise ValueError("slippage_points must be finite and nonnegative")
    frame = _validate_minute(minute)
    required = {
        "signal_id", "signal_bar_start", "signal_bar_end", "source_available_at",
        "prospective_fill_time", "session_date", "instrument_id", "sleeve",
        "side", "target_r", "atr14",
    }
    missing = sorted(required - set(signals.columns))
    if missing:
        raise ValueError(f"Signals missing columns: {missing}")
    chosen = signals.copy()
    for column in (
        "signal_bar_start", "signal_bar_end", "source_available_at",
        "prospective_fill_time",
    ):
        chosen[column] = pd.to_datetime(chosen[column], utc=True).dt.as_unit("ns")
    chosen = chosen.sort_values(
        ["prospective_fill_time", "signal_id"], kind="mergesort"
    )
    if not (
        chosen.signal_bar_end.eq(chosen.source_available_at).all()
        and chosen.source_available_at.eq(chosen.prospective_fill_time).all()
    ):
        raise ValueError("Signals must fill exactly when their completed bar becomes available")
    if not (
        (chosen.signal_bar_end - chosen.signal_bar_start).eq(pd.Timedelta(minutes=5)).all()
    ):
        raise ValueError("Every signal must come from an exact five-minute bar")
    fill_local = pd.DatetimeIndex(chosen.prospective_fill_time).tz_convert(NY)
    if not fill_local.equals(fill_local.floor("5min")):
        raise ValueError("Every prospective fill must be on a five-minute New York clock boundary")
    if chosen.signal_id.duplicated().any():
        raise ValueError("signal_id must be unique")

    locations = frame.index.get_indexer(pd.DatetimeIndex(chosen.prospective_fill_time))
    diagnostics = {
        "candidates": int(len(chosen)),
        "missing_entry_minute": int((locations < 0).sum()),
        "invalid_entry": 0,
        "position_busy_no_queue": 0,
        "cooldown_no_queue": 0,
        "daily_cap_no_queue": 0,
        "coverage_errors": 0,
        "filled": 0,
        "collisions": 0,
    }
    trades: list[dict] = []
    last_exit: pd.Timestamp | None = None
    fills_by_date: dict[str, int] = {}

    for signal, location in zip(chosen.to_dict("records"), locations):
        if location < 0:
            continue
        fill_time = frame.index[location]
        local = fill_time.tz_convert(NY)
        date_label = local.strftime("%Y-%m-%d")
        clock = local.hour * 60 + local.minute
        if last_exit is not None and fill_time <= last_exit:
            diagnostics["position_busy_no_queue"] += 1
            continue
        if last_exit is not None and fill_time < last_exit + pd.Timedelta(minutes=COOLDOWN_MINUTES):
            diagnostics["cooldown_no_queue"] += 1
            continue
        if fills_by_date.get(date_label, 0) >= MAX_FILLS_PER_DATE:
            diagnostics["daily_cap_no_queue"] += 1
            continue
        side = int(signal["side"])
        sleeve = str(signal["sleeve"])
        target_r = float(signal["target_r"])
        valid_target = (
            sleeve == "trend" and math.isclose(target_r, TREND_TARGET_R)
        ) or (
            sleeve == "balance" and math.isclose(target_r, BALANCE_TARGET_R)
        )
        if (
            side not in (-1, 1)
            or not valid_target
            or not bool(frame.eligible.iloc[location])
            or int(frame.instrument_id.iloc[location]) != int(signal["instrument_id"])
            or date_label != str(signal["session_date"])
            or local.dayofweek >= 5
            or not (FIRST_FILL_MINUTE <= clock <= LAST_FILL_MINUTE)
        ):
            diagnostics["invalid_entry"] += 1
            continue
        atr = float(signal["atr14"])
        if not math.isfinite(atr) or atr <= 0:
            diagnostics["invalid_entry"] += 1
            continue

        risk_points = _round_up_tick(atr)
        target_points = _round_up_tick(risk_points * target_r)
        entry_reference = float(frame.open.iloc[location])
        entry_fill = entry_reference + side * slippage_points
        stop_order = entry_fill - side * risk_points
        target_order = entry_fill + side * target_points
        exit_time: pd.Timestamp | None = None
        exit_reference: float | None = None
        exit_reason: str | None = None
        collision = False
        target_first_reference: float | None = None

        # The stop is anchored to the modeled entry fill.  When adverse entry
        # slippage is at least R, that stop is already marketable against the
        # raw entry open as soon as it is submitted.  Exit at the observable
        # market reference rather than inventing a fill at an untraded stop.
        entry_stop_marketable = (
            stop_order >= entry_reference if side == 1 else stop_order <= entry_reference
        )
        if entry_stop_marketable:
            exit_time = fill_time
            exit_reference = entry_reference
            exit_reason = "entry_marketable_stop"
            target_first_reference = entry_reference

        for step in (range(MAX_HOLD_MINUTES) if exit_time is None else ()):
            expected = fill_time + pd.Timedelta(minutes=step)
            position = location + step
            if (
                position >= len(frame) or frame.index[position] != expected
                or not bool(frame.eligible.iloc[position])
                or int(frame.instrument_id.iloc[position]) != int(signal["instrument_id"])
            ):
                diagnostics["coverage_errors"] += 1
                raise ValueError(f"Invalid minute coverage while exposed at {expected.isoformat()}")
            raw_open = float(frame.open.iloc[position])
            high = float(frame.high.iloc[position])
            low = float(frame.low.iloc[position])
            # The bracket is created after the entry open fill.  Its gap rules
            # therefore begin with the next minute; the entry minute can only
            # touch an order through its subsequent high/low path.
            stop_gap = step > 0 and (
                raw_open <= stop_order if side == 1 else raw_open >= stop_order
            )
            target_gap = step > 0 and (
                raw_open >= target_order if side == 1 else raw_open <= target_order
            )
            if stop_gap:
                exit_time, exit_reference, exit_reason = expected, raw_open, "stop_gap"
                target_first_reference = raw_open
                break
            if target_gap:
                exit_time, exit_reference, exit_reason = expected, target_order, "target"
                target_first_reference = target_order
                break
            stop_hit = low <= stop_order if side == 1 else high >= stop_order
            target_hit = high >= target_order if side == 1 else low <= target_order
            if stop_hit and target_hit:
                collision = True
                exit_time = expected
                target_first_reference = target_order
                if collision_policy == STOP_FIRST:
                    exit_reference, exit_reason = stop_order, "stop"
                else:
                    exit_reference, exit_reason = target_order, "target_collision_sensitivity"
                break
            if stop_hit:
                exit_time, exit_reference, exit_reason = expected, stop_order, "stop"
                target_first_reference = stop_order
                break
            if target_hit:
                exit_time, exit_reference, exit_reason = expected, target_order, "target"
                target_first_reference = target_order
                break

        if exit_time is None:
            expected = fill_time + pd.Timedelta(minutes=MAX_HOLD_MINUTES)
            position = location + MAX_HOLD_MINUTES
            if (
                position >= len(frame) or frame.index[position] != expected
                or not bool(frame.eligible.iloc[position])
                or int(frame.instrument_id.iloc[position]) != int(signal["instrument_id"])
            ):
                diagnostics["coverage_errors"] += 1
                raise ValueError(f"Missing time-exit minute at {expected.isoformat()}")
            exit_time = expected
            exit_reference = float(frame.open.iloc[position])
            target_first_reference = exit_reference
            exit_clock = expected.tz_convert(NY).hour * 60 + expected.tz_convert(NY).minute
            exit_reason = (
                "session_flat_1600_open"
                if exit_clock == SESSION_CLOSE_MINUTE else "time_exit_30m"
            )

        assert exit_reference is not None and target_first_reference is not None
        exit_fill = exit_reference - side * slippage_points
        target_first_fill = target_first_reference - side * slippage_points
        raw_market_gross = (exit_reference - entry_reference) * side * POINT_VALUE
        fill_gross = (exit_fill - entry_fill) * side * POINT_VALUE
        commission = 2 * COMMISSION_PER_SIDE * CONTRACTS
        slippage_dollars = raw_market_gross - fill_gross
        modeled_cost = slippage_dollars + commission
        net = fill_gross - commission
        target_first_net = (target_first_fill - entry_fill) * side * POINT_VALUE - commission
        if not math.isclose(raw_market_gross - modeled_cost, net, abs_tol=1e-9):
            raise AssertionError("Trade economics failed to reconcile")
        trades.append({
            "signal_id": int(signal["signal_id"]),
            "entry_time": fill_time,
            "exit_time": exit_time,
            "entry_date_et": date_label,
            "time_bucket": _time_bucket(fill_time),
            "instrument_id": int(signal["instrument_id"]),
            "quantity": CONTRACTS,
            "sleeve": sleeve,
            "side": side,
            "direction": "long" if side == 1 else "short",
            "target_r": target_r,
            "atr14": atr,
            "risk_points": risk_points,
            "risk_dollars_before_cost": risk_points * POINT_VALUE,
            "target_points": target_points,
            "entry_reference": entry_reference,
            "entry_fill": entry_fill,
            "stop_order": stop_order,
            "target_order": target_order,
            "exit_reference": exit_reference,
            "exit_fill": exit_fill,
            "exit_reason": exit_reason,
            "hold_minutes": (exit_time - fill_time).total_seconds() / 60.0,
            "collision": collision,
            "slippage_points_per_side": slippage_points,
            "nominal_round_trip_cost": 2 * slippage_points * POINT_VALUE + commission,
            "raw_market_gross_pnl": raw_market_gross,
            "fill_gross_pnl": fill_gross,
            "slippage_dollars": slippage_dollars,
            "commission_dollars": commission,
            "modeled_cost_dollars": modeled_cost,
            "net_pnl": net,
            "target_first_net_pnl": target_first_net,
        })
        fills_by_date[date_label] = fills_by_date.get(date_label, 0) + 1
        last_exit = exit_time
        diagnostics["filled"] += 1
        diagnostics["collisions"] += int(collision)

    disposition_keys = (
        "missing_entry_minute", "invalid_entry", "position_busy_no_queue",
        "cooldown_no_queue", "daily_cap_no_queue", "filled",
    )
    diagnostics["disposition_total"] = int(sum(diagnostics[key] for key in disposition_keys))
    diagnostics["disposition_reconciles"] = bool(
        diagnostics["disposition_total"] == diagnostics["candidates"]
    )
    if not diagnostics["disposition_reconciles"]:
        raise AssertionError("Candidate dispositions do not reconcile")

    columns = [
        "signal_id", "entry_time", "exit_time", "entry_date_et", "time_bucket",
        "instrument_id", "quantity", "sleeve", "side", "direction", "target_r",
        "atr14", "risk_points", "risk_dollars_before_cost", "target_points",
        "entry_reference", "entry_fill", "stop_order", "target_order",
        "exit_reference", "exit_fill", "exit_reason", "hold_minutes", "collision",
        "slippage_points_per_side", "nominal_round_trip_cost",
        "raw_market_gross_pnl", "fill_gross_pnl", "slippage_dollars",
        "commission_dollars", "modeled_cost_dollars", "net_pnl",
        "target_first_net_pnl",
    ]
    return pd.DataFrame(trades, columns=columns), diagnostics


def profit_factor(values: Iterable[float]) -> float | None:
    series = pd.Series(list(values), dtype="float64")
    gains = float(series.loc[series.gt(0)].sum())
    losses = float(-series.loc[series.lt(0)].sum())
    if losses == 0:
        return math.inf if gains > 0 else None
    return gains / losses


def closed_drawdown(values: Iterable[float]) -> float:
    pnl = pd.Series(list(values), dtype="float64")
    if pnl.empty:
        return 0.0
    equity = pnl.cumsum()
    peaks = equity.cummax().clip(lower=0.0)
    return float((peaks - equity).max())


def _daily_values(trades: pd.DataFrame, eligible_dates: pd.DatetimeIndex) -> pd.Series:
    labels = pd.Index([pd.Timestamp(value).strftime("%Y-%m-%d") for value in eligible_dates])
    daily = (
        trades.groupby("entry_date_et", sort=True).net_pnl.sum()
        if not trades.empty else pd.Series(dtype=float)
    )
    return daily.reindex(labels, fill_value=0.0).astype(float)


def eod_drawdown(trades: pd.DataFrame, eligible_dates: pd.DatetimeIndex) -> float:
    return closed_drawdown(_daily_values(trades, eligible_dates))


def day_block_bootstrap_lcb(
    daily_values: Iterable[float], *, seed: int = BOOTSTRAP_SEED,
    reps: int = BOOTSTRAP_REPS, block: int = BOOTSTRAP_BLOCK_DAYS
) -> float | None:
    values = np.asarray(list(daily_values), dtype=float)
    if not len(values):
        return None
    generator = np.random.default_rng(seed)
    blocks = math.ceil(len(values) / block)
    starts = generator.integers(0, len(values), size=(reps, blocks))
    offsets = np.arange(block)
    sampled = values[(starts[..., None] + offsets) % len(values)]
    means = sampled.reshape(reps, -1)[:, : len(values)].mean(axis=1)
    return float(np.quantile(means, 0.05))


def summarize_trades(
    trades: pd.DataFrame,
    eligible_dates: pd.DatetimeIndex,
    *,
    candidates: int,
    scenario: str,
    slippage_points: float,
    compute_robustness: bool = True,
) -> dict:
    rows = trades.sort_values("entry_time", kind="mergesort").copy()
    pnl = rows.net_pnl.astype(float) if not rows.empty else pd.Series(dtype=float)
    daily = _daily_values(rows, eligible_dates)
    wins = pnl.loc[pnl.gt(0)]
    losses = pnl.loc[pnl.lt(0)]
    active_days = int(rows.entry_date_et.nunique()) if not rows.empty else 0
    eligible_count = int(len(eligible_dates))
    best_trade_removed = float(pnl.sum() - pnl.max()) if len(pnl) else 0.0
    remove_count = max(1, math.ceil(len(pnl) * 0.01)) if len(pnl) else 0
    best_1pct_removed = (
        float(pnl.drop(pnl.nlargest(remove_count).index).sum()) if remove_count else 0.0
    )
    best_days = daily.nlargest(min(5, len(daily))).index
    best_five_days_removed = float(daily.drop(best_days).sum())
    average_win = float(wins.mean()) if len(wins) else None
    average_loss = float(losses.mean()) if len(losses) else None
    payoff = (
        average_win / abs(average_loss)
        if average_win is not None and average_loss not in (None, 0.0) else None
    )
    collision_count = int(rows.collision.sum()) if not rows.empty else 0
    return {
        "cost_scenario": scenario,
        "slippage_points_per_side": slippage_points,
        "nominal_round_trip_cost": 2 * slippage_points * POINT_VALUE + 2 * COMMISSION_PER_SIDE,
        "candidates": int(candidates),
        "eligible_days": eligible_count,
        "active_days": active_days,
        "active_day_rate": 100.0 * active_days / eligible_count if eligible_count else 0.0,
        "trades": int(len(rows)),
        "trades_per_eligible_day": len(rows) / eligible_count if eligible_count else 0.0,
        "wins": int(pnl.gt(0).sum()),
        "losses": int(pnl.lt(0).sum()),
        "breakeven": int(pnl.eq(0).sum()),
        "win_rate": 100.0 * float(pnl.gt(0).mean()) if len(pnl) else 0.0,
        "profit_factor": profit_factor(pnl),
        "raw_market_gross_pnl": float(rows.raw_market_gross_pnl.sum()) if len(rows) else 0.0,
        "slippage_dollars": float(rows.slippage_dollars.sum()) if len(rows) else 0.0,
        "commission_dollars": float(rows.commission_dollars.sum()) if len(rows) else 0.0,
        "modeled_costs": float(rows.modeled_cost_dollars.sum()) if len(rows) else 0.0,
        "net_pnl": float(pnl.sum()),
        "target_first_net_pnl": float(rows.target_first_net_pnl.sum()) if len(rows) else 0.0,
        "expectancy": float(pnl.mean()) if len(pnl) else 0.0,
        "average_win": average_win,
        "average_loss": average_loss,
        "payoff_ratio": payoff,
        "closed_max_drawdown": closed_drawdown(pnl),
        "eod_max_drawdown": eod_drawdown(rows, eligible_dates),
        "average_hold_minutes": float(rows.hold_minutes.mean()) if len(rows) else None,
        "median_hold_minutes": float(rows.hold_minutes.median()) if len(rows) else None,
        "collisions": collision_count,
        "collision_rate": 100.0 * collision_count / len(rows) if len(rows) else 0.0,
        "best_trade_removed_net": best_trade_removed,
        "best_1pct_removed_count": remove_count,
        "best_1pct_removed_net": best_1pct_removed,
        "best_five_days_removed_net": best_five_days_removed,
        "day_block_bootstrap_mean_lcb_5pct": (
            day_block_bootstrap_lcb(daily) if compute_robustness else None
        ),
    }


def monthly_summaries(
    trades: pd.DataFrame,
    eligible_dates: pd.DatetimeIndex,
    signals: pd.DataFrame,
    *,
    scenario: str,
    slippage_points: float,
) -> pd.DataFrame:
    if not len(eligible_dates):
        return pd.DataFrame()
    months = pd.period_range(
        eligible_dates.min().to_period("M"), eligible_dates.max().to_period("M"), freq="M"
    )
    trade_month = (
        pd.to_datetime(trades.entry_date_et).dt.to_period("M")
        if not trades.empty else pd.Series(dtype="period[M]")
    )
    signal_month = (
        pd.to_datetime(signals.session_date).dt.to_period("M")
        if not signals.empty else pd.Series(dtype="period[M]")
    )
    date_month = eligible_dates.to_period("M")
    output: list[dict] = []
    for month in months:
        selected = trades.loc[trade_month.eq(month)].copy() if len(trades) else trades.copy()
        candidate_count = int(signal_month.eq(month).sum()) if len(signals) else 0
        summary = summarize_trades(
            selected, eligible_dates[date_month == month], candidates=candidate_count,
            scenario=scenario, slippage_points=slippage_points, compute_robustness=False,
        )
        summary["month"] = str(month)
        output.append(summary)
    monthly = pd.DataFrame(output)
    # These diagnostics are meaningful only for the period-level robustness
    # boards.  In particular the block bootstrap is intentionally disabled for
    # monthly rows, so do not serialize a misleading all-missing column.
    robustness_only = [
        "best_trade_removed_net",
        "best_1pct_removed_count",
        "best_1pct_removed_net",
        "best_five_days_removed_net",
        "day_block_bootstrap_mean_lcb_5pct",
    ]
    return monthly.drop(columns=robustness_only, errors="ignore")


def compact_group_metrics(trades: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    schema = [
        "dimension", "value", "cost_scenario", "trades", "win_rate",
        "profit_factor", "net_pnl", "expectancy",
    ]
    if trades.empty:
        return pd.DataFrame(columns=schema)
    output: list[dict] = []
    for column in columns:
        for value, rows in trades.groupby(column, sort=True):
            pnl = rows.net_pnl.astype(float)
            output.append({
                "dimension": column,
                "value": str(value),
                "cost_scenario": str(rows.cost_scenario.iloc[0]) if "cost_scenario" in rows else None,
                "trades": int(len(rows)),
                "win_rate": 100.0 * float(pnl.gt(0).mean()) if len(pnl) else 0.0,
                "profit_factor": profit_factor(pnl),
                "net_pnl": float(pnl.sum()),
                "expectancy": float(pnl.mean()) if len(pnl) else 0.0,
            })
    return pd.DataFrame(output, columns=schema)


def digest(path: Path) -> str:
    import hashlib

    value = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def verify_source_hashes(
    source_dir: Path,
    hashes: dict[str, str],
    *,
    expected_names: Iterable[str] | None = None,
) -> bool:
    source_dir = Path(source_dir)
    expected = set(expected_names) if expected_names is not None else set(hashes)
    actual_entries = {path.name for path in source_dir.iterdir()} if source_dir.is_dir() else set()
    return bool(hashes) and set(hashes) == expected == actual_entries and all(
        (source_dir / name).is_file() and digest(source_dir / name) == hash_value
        for name, hash_value in hashes.items()
    )
