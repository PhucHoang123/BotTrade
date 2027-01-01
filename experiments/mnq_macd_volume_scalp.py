"""Exact MNQ MACD/volume scalp hypothesis for a retrospective 2026 test.

The strategy is intentionally isolated from the project's existing engines.  It
forms a signal only from completed bars, enters at the next same-timeframe bar
open, and routes one position without queuing skipped signals.

Frozen signal rules
-------------------
* MACD(12, 26, 9) crossover on a completed 1-minute or 5-minute bar.
* Signal-bar volume is at least 1.5 times its current-inclusive SMA20.
* The signal bar and fill are in the 09:30-16:00 America/New_York cash session.
* One MNQ contract, +6 tick target, -4 tick initial stop, and a +3 tick
  breakeven trigger.

The primary execution rule activates breakeven on the minute after the trigger
is observed.  Two immediate-activation policies are exposed only as intrabar
ordering sensitivity bounds.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np
import pandas as pd

from suite_data import assign_segments


NY = "America/New_York"
TICK_SIZE = 0.25
POINT_VALUE = 2.0
CONTRACTS = 1
COMMISSION_PER_SIDE = 0.50
TARGET_TICKS = 6
STOP_TICKS = 4
BREAKEVEN_TRIGGER_TICKS = 3
VOLUME_MULTIPLIER = 1.5
SESSION_OPEN_MINUTE = 9 * 60 + 30
SESSION_CLOSE_MINUTE = 16 * 60

PRIMARY_POLICY = "next_minute_conservative"
IMMEDIATE_CONSERVATIVE = "immediate_conservative"
IMMEDIATE_FAVORABLE = "immediate_favorable"
POLICIES = (PRIMARY_POLICY, IMMEDIATE_CONSERVATIVE, IMMEDIATE_FAVORABLE)

SLIPPAGE_SCENARIOS = {
    "baseline_$2": 0.25,
    "mid_$3": 0.50,
    "stress_$5": 1.00,
}


@dataclass(frozen=True)
class BarDecision:
    exit_reason: str | None
    exit_reference: float | None
    breakeven_active_next: bool
    ambiguous: bool


def _validate_minute(minute: pd.DataFrame) -> pd.DataFrame:
    required = {
        "open", "high", "low", "close", "volume", "instrument_id", "eligible"
    }
    missing = sorted(required - set(minute.columns))
    if missing:
        raise ValueError(f"Minute data missing columns: {missing}")
    if not isinstance(minute.index, pd.DatetimeIndex) or minute.index.tz is None:
        raise ValueError("Minute data needs a timezone-aware index")
    if minute.empty or minute.index.has_duplicates or not minute.index.is_monotonic_increasing:
        raise ValueError("Minute data needs a nonempty unique increasing index")
    frame = minute.copy()
    frame.index = frame.index.tz_convert("UTC").as_unit("ns")
    if not frame.index.equals(frame.index.floor("min")):
        raise ValueError("Minute timestamps must be on the minute grid")
    numeric = frame[["open", "high", "low", "close", "volume", "instrument_id"]]
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Minute data contains nonfinite OHLCV or instrument values")
    valid_prices = (
        frame[["open", "high", "low", "close"]].gt(0).all(axis=1)
        & frame.low.le(frame[["open", "close"]].min(axis=1))
        & frame.high.ge(frame[["open", "close"]].max(axis=1))
        & frame.high.ge(frame.low)
        & frame.volume.ge(0)
    )
    if not valid_prices.all():
        raise ValueError("Minute data contains invalid OHLCV relationships")
    frame["eligible"] = frame.eligible.fillna(False).astype(bool)
    frame["instrument_id"] = frame.instrument_id.astype("int64")
    return frame


def _with_segments(frame: pd.DataFrame, minutes: int) -> pd.DataFrame:
    result = frame.copy()
    result["bar_start"] = result.index
    result["bar_end"] = result.index + pd.Timedelta(minutes=minutes)
    result["segment"] = assign_segments(result)
    return result


def build_bars(minute: pd.DataFrame, timeframe_minutes: int) -> pd.DataFrame:
    """Return exact eligible 1m or 5m bars indexed by bar-open time."""
    if timeframe_minutes not in (1, 5):
        raise ValueError("timeframe_minutes must be 1 or 5")
    frame = _validate_minute(minute)
    if timeframe_minutes == 1:
        return _with_segments(frame, 1)

    grouped = frame.resample("5min", label="left", closed="left")
    bars = grouped.agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        instrument_id=("instrument_id", "first"),
        observations=("open", "size"),
        eligible_minutes=("eligible", "sum"),
        contracts=("instrument_id", "nunique"),
    )
    bars = bars.loc[bars.observations.gt(0)].copy()
    bars["eligible"] = (
        bars.observations.eq(5)
        & bars.eligible_minutes.eq(5)
        & bars.contracts.eq(1)
    )
    # Invalid partial bars are retained so they break indicator continuity, but
    # placeholder prices are never used by an eligible signal.
    bars["instrument_id"] = bars.instrument_id.fillna(-1).astype("int64")
    return _with_segments(bars, 5)


def _group_ewm(series: pd.Series, segment: pd.Series, span: int, min_periods: int) -> pd.Series:
    return series.groupby(segment, sort=False).transform(
        lambda values: values.ewm(
            span=span, adjust=False, min_periods=min_periods
        ).mean()
    )


def attach_indicators(bars: pd.DataFrame) -> pd.DataFrame:
    """Attach causal standard pandas EMA MACD and current-inclusive volume SMA."""
    frame = bars.copy()
    clean_close = frame.close.where(frame.eligible)
    clean_volume = frame.volume.where(frame.eligible)
    frame["ema12"] = _group_ewm(clean_close, frame.segment, 12, 12)
    frame["ema26"] = _group_ewm(clean_close, frame.segment, 26, 26)
    frame["macd_line"] = frame.ema12 - frame.ema26
    frame["signal_line"] = _group_ewm(frame.macd_line, frame.segment, 9, 9)
    frame["volume_sma20"] = clean_volume.groupby(
        frame.segment, sort=False
    ).transform(lambda values: values.rolling(20, min_periods=20).mean())
    group = frame.groupby("segment", sort=False)
    frame["prior_macd_line"] = group.macd_line.shift(1)
    frame["prior_signal_line"] = group.signal_line.shift(1)
    return frame


def _cash_clock(index: pd.DatetimeIndex) -> tuple[pd.DatetimeIndex, np.ndarray]:
    local = index.tz_convert(NY)
    return local, (local.hour * 60 + local.minute).to_numpy()


def build_signals(
    minute: pd.DataFrame,
    timeframe_minutes: int,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
) -> tuple[pd.DataFrame, dict]:
    """Build completed-bar crossover signals with next-bar-open fill timestamps."""
    if timeframe_minutes not in (1, 5):
        raise ValueError("timeframe_minutes must be 1 or 5")
    start_stamp = pd.Timestamp(start)
    end_stamp = pd.Timestamp(end)
    if start_stamp.tzinfo is None:
        start_stamp = start_stamp.tz_localize("UTC")
    else:
        start_stamp = start_stamp.tz_convert("UTC")
    if end_stamp.tzinfo is None:
        end_stamp = end_stamp.tz_localize("UTC")
    else:
        end_stamp = end_stamp.tz_convert("UTC")
    if end_stamp <= start_stamp:
        raise ValueError("end must be later than start")

    bars = attach_indicators(build_bars(minute, timeframe_minutes))
    local, start_clock = _cash_clock(bars.index)
    bar_end = bars.index + pd.Timedelta(minutes=timeframe_minutes)
    fill_local, fill_clock = _cash_clock(bar_end)
    finite = bars[
        ["macd_line", "signal_line", "prior_macd_line", "prior_signal_line", "volume_sma20"]
    ].notna().all(axis=1)
    volume_ok = bars.volume.ge(VOLUME_MULTIPLIER * bars.volume_sma20)
    crossed_up = (
        bars.prior_macd_line.le(bars.prior_signal_line)
        & bars.macd_line.gt(bars.signal_line)
    )
    crossed_down = (
        bars.prior_macd_line.ge(bars.prior_signal_line)
        & bars.macd_line.lt(bars.signal_line)
    )
    session_ok = (
        (local.dayofweek < 5)
        & (start_clock >= SESSION_OPEN_MINUTE)
        & (start_clock < SESSION_CLOSE_MINUTE)
        & (fill_local.dayofweek < 5)
        & (fill_clock >= SESSION_OPEN_MINUTE)
        & (fill_clock < SESSION_CLOSE_MINUTE)
    )
    period_ok = (bar_end >= start_stamp) & (bar_end < end_stamp)
    complete_dates = eligible_cash_dates(minute, str(start_stamp), str(end_stamp))
    fill_dates = fill_local.tz_localize(None).normalize()
    complete_day = fill_dates.isin(complete_dates)
    mask = (
        bars.eligible & finite & volume_ok & session_ok & period_ok
        & complete_day & (crossed_up | crossed_down)
    )
    chosen = bars.loc[mask].copy()
    side = np.where(crossed_up.loc[mask], 1, -1)
    signals = pd.DataFrame({
        "timeframe": f"{timeframe_minutes}m",
        "signal_bar_open": chosen.index,
        "signal_time": chosen.index + pd.Timedelta(minutes=timeframe_minutes),
        "source_available_at": chosen.index + pd.Timedelta(minutes=timeframe_minutes),
        "prospective_fill_time": chosen.index + pd.Timedelta(minutes=timeframe_minutes),
        "side": side.astype(int),
        "direction": np.where(side == 1, "long", "short"),
        "instrument_id": chosen.instrument_id.astype("int64").to_numpy(),
        "macd_line": chosen.macd_line.to_numpy(dtype=float),
        "signal_line": chosen.signal_line.to_numpy(dtype=float),
        "prior_macd_line": chosen.prior_macd_line.to_numpy(dtype=float),
        "prior_signal_line": chosen.prior_signal_line.to_numpy(dtype=float),
        "volume": chosen.volume.to_numpy(dtype=float),
        "volume_sma20": chosen.volume_sma20.to_numpy(dtype=float),
        "volume_ratio": (chosen.volume / chosen.volume_sma20).to_numpy(dtype=float),
    }).sort_values("prospective_fill_time", kind="mergesort").reset_index(drop=True)
    signals.insert(0, "signal_id", np.arange(len(signals), dtype=int))
    diagnostics = {
        "timeframe": f"{timeframe_minutes}m",
        "bars": int(len(bars)),
        "eligible_bars": int(bars.eligible.sum()),
        "finite_indicator_bars": int(finite.sum()),
        "cash_session_bars": int(session_ok.sum()),
        "complete_cash_dates": int(len(complete_dates)),
        "crossovers": int((finite & (crossed_up | crossed_down)).sum()),
        "volume_confirmed_crossovers": int((finite & volume_ok & (crossed_up | crossed_down)).sum()),
        "signals": int(len(signals)),
    }
    return signals, diagnostics


def resolve_bar(
    *,
    side: int,
    open_price: float,
    high: float,
    low: float,
    entry_fill: float,
    target: float,
    initial_stop: float,
    breakeven_active: bool,
    policy: str,
) -> BarDecision:
    """Resolve bracket references for one minute without applying slippage.

    For the primary rule a trigger observed in this minute can only activate the
    breakeven stop in the next minute.  Stop/target collisions are always
    stop-first except in the explicitly favorable immediate sensitivity.
    """
    if side not in (-1, 1):
        raise ValueError("side must be -1 or 1")
    if policy not in POLICIES:
        raise ValueError(f"Unknown policy: {policy}")
    active_stop = entry_fill if breakeven_active else initial_stop

    stop_gap = open_price <= active_stop if side == 1 else open_price >= active_stop
    if stop_gap:
        return BarDecision(
            "breakeven" if breakeven_active else "initial_stop",
            open_price,
            breakeven_active,
            False,
        )
    target_gap = open_price >= target if side == 1 else open_price <= target
    if target_gap:
        # Do not award price improvement beyond the frozen resting target.
        return BarDecision("target", target, breakeven_active, False)

    stop_hit = low <= active_stop if side == 1 else high >= active_stop
    target_hit = high >= target if side == 1 else low <= target
    trigger = entry_fill + side * BREAKEVEN_TRIGGER_TICKS * TICK_SIZE
    trigger_hit = high >= trigger if side == 1 else low <= trigger
    ambiguous = bool(stop_hit and target_hit)

    if stop_hit and target_hit:
        if policy == IMMEDIATE_FAVORABLE:
            return BarDecision("target", target, breakeven_active, True)
        return BarDecision(
            "breakeven" if breakeven_active else "initial_stop",
            active_stop,
            breakeven_active,
            True,
        )
    if target_hit:
        return BarDecision("target", target, breakeven_active, False)
    if stop_hit:
        # If the initial stop and trigger both occur in an immediate-policy bar,
        # their ordering is unknowable from OHLC alone.
        if not breakeven_active and trigger_hit and policy != PRIMARY_POLICY:
            if policy == IMMEDIATE_FAVORABLE:
                return BarDecision("breakeven", entry_fill, True, True)
            return BarDecision("initial_stop", initial_stop, False, True)
        return BarDecision(
            "breakeven" if breakeven_active else "initial_stop",
            active_stop,
            breakeven_active,
            False,
        )

    if not breakeven_active and trigger_hit:
        if policy == PRIMARY_POLICY:
            return BarDecision(None, None, True, False)
        be_touched = low <= entry_fill if side == 1 else high >= entry_fill
        if be_touched:
            if policy == IMMEDIATE_CONSERVATIVE:
                return BarDecision("breakeven", entry_fill, True, True)
            return BarDecision(None, None, True, True)
        return BarDecision(None, None, True, False)
    return BarDecision(None, None, breakeven_active, ambiguous)


def _adverse_market_fill(reference: float, side: int, slippage_points: float) -> float:
    return reference - side * slippage_points


def _stop_market_fill(
    reference: float,
    order_stop: float,
    side: int,
    slippage_points: float,
) -> float:
    # ``reference`` is already the worse of the stop order and any gap-open.
    # The frozen execution model then applies adverse market-order slippage.
    return reference - side * slippage_points


def _session_clock(stamp: pd.Timestamp) -> int:
    local = stamp.tz_convert(NY)
    return local.hour * 60 + local.minute


def route_signals(
    minute: pd.DataFrame,
    signals: pd.DataFrame,
    *,
    slippage_points: float,
    policy: str = PRIMARY_POLICY,
) -> tuple[pd.DataFrame, dict]:
    """Execute one contract and one position with no queueing of busy signals."""
    if policy not in POLICIES:
        raise ValueError(f"Unknown policy: {policy}")
    if not math.isfinite(slippage_points) or slippage_points < 0:
        raise ValueError("slippage_points must be finite and nonnegative")
    frame = _validate_minute(minute)
    required = {
        "signal_id", "timeframe", "signal_bar_open", "signal_time",
        "source_available_at", "prospective_fill_time", "side", "instrument_id",
    }
    missing = sorted(required - set(signals.columns))
    if missing:
        raise ValueError(f"Signals missing columns: {missing}")
    chosen = signals.copy()
    for column in ("signal_bar_open", "signal_time", "source_available_at", "prospective_fill_time"):
        chosen[column] = pd.to_datetime(chosen[column], utc=True).dt.as_unit("ns")
    chosen = chosen.sort_values(["prospective_fill_time", "signal_id"], kind="mergesort")
    if (chosen.source_available_at > chosen.prospective_fill_time).any():
        raise ValueError("Signal source cannot become available after its fill")
    if chosen.prospective_fill_time.duplicated().any():
        raise ValueError("A timeframe variant must have unique prospective fills")

    locations = frame.index.get_indexer(pd.DatetimeIndex(chosen.prospective_fill_time))
    timestamps = frame.index
    ns = timestamps.asi8
    ids = frame.instrument_id.to_numpy(dtype=np.int64)
    eligible = frame.eligible.to_numpy(dtype=bool)
    diagnostics = {
        "signals": int(len(chosen)),
        "missing_entry_minute": int((locations < 0).sum()),
        "invalid_entry": 0,
        "position_busy_no_queue": 0,
        "filled": 0,
        "ambiguous_bars": 0,
        "coverage_errors": 0,
    }
    trades: list[dict] = []
    unavailable_through = -1

    for signal, location in zip(chosen.to_dict("records"), locations):
        if location < 0:
            continue
        if location <= unavailable_through:
            diagnostics["position_busy_no_queue"] += 1
            continue
        side = int(signal["side"])
        fill_time = timestamps[location]
        local = fill_time.tz_convert(NY)
        clock = local.hour * 60 + local.minute
        if (
            side not in (-1, 1)
            or not eligible[location]
            or ids[location] != int(signal["instrument_id"])
            or local.dayofweek >= 5
            or clock < SESSION_OPEN_MINUTE
            or clock >= SESSION_CLOSE_MINUTE
        ):
            diagnostics["invalid_entry"] += 1
            continue

        entry_reference = float(frame.open.iloc[location])
        entry_fill = entry_reference + side * slippage_points
        target = entry_fill + side * TARGET_TICKS * TICK_SIZE
        initial_stop = entry_fill - side * STOP_TICKS * TICK_SIZE
        breakeven_active = False
        exit_location: int | None = None
        exit_reference: float | None = None
        exit_fill: float | None = None
        exit_reason: str | None = None
        trigger_time: pd.Timestamp | None = None
        ambiguous_bars = 0
        mfe_points = 0.0
        mae_points = 0.0
        entry_date = local.date()

        for i in range(location, len(frame)):
            stamp = timestamps[i]
            stamp_local = stamp.tz_convert(NY)
            stamp_clock = stamp_local.hour * 60 + stamp_local.minute
            if stamp_local.date() != entry_date or stamp_clock > SESSION_CLOSE_MINUTE:
                diagnostics["coverage_errors"] += 1
                raise ValueError(f"Missing 16:00 New York flatten minute after {fill_time.isoformat()}")
            if i > location:
                if ns[i] - ns[i - 1] != 60_000_000_000:
                    diagnostics["coverage_errors"] += 1
                    raise ValueError(f"Missing minute while exposed at {stamp.isoformat()}")
                if ids[i] != ids[location] or not eligible[i]:
                    diagnostics["coverage_errors"] += 1
                    raise ValueError(f"Invalid/changed contract while exposed at {stamp.isoformat()}")

            # The 16:00 bar open is the frozen cash-session flatten.  Its high,
            # low, and close are never inspected.
            if stamp_clock == SESSION_CLOSE_MINUTE:
                exit_location = i
                exit_reference = float(frame.open.iloc[i])
                open_move = (exit_reference - entry_fill) * side
                mfe_points = max(mfe_points, open_move)
                mae_points = min(mae_points, open_move)
                exit_fill = _adverse_market_fill(exit_reference, side, slippage_points)
                exit_reason = "session_flat_1600_open"
                break

            open_price = float(frame.open.iloc[i])
            high = float(frame.high.iloc[i])
            low = float(frame.low.iloc[i])
            favorable = (high - entry_fill) if side == 1 else (entry_fill - low)
            adverse = (low - entry_fill) if side == 1 else (entry_fill - high)
            open_move = (open_price - entry_fill) * side
            active_stop = entry_fill if breakeven_active else initial_stop
            stop_gap = open_price <= active_stop if side == 1 else open_price >= active_stop
            target_gap = open_price >= target if side == 1 else open_price <= target
            decision = resolve_bar(
                side=side,
                open_price=open_price,
                high=high,
                low=low,
                entry_fill=entry_fill,
                target=target,
                initial_stop=initial_stop,
                breakeven_active=breakeven_active,
                policy=policy,
            )
            if decision.ambiguous:
                ambiguous_bars += 1
            if not breakeven_active and decision.breakeven_active_next:
                trigger_time = stamp
            breakeven_active = decision.breakeven_active_next
            if decision.exit_reason is None:
                mfe_points = max(mfe_points, favorable)
                mae_points = min(mae_points, adverse)
                continue
            # Never use extremes that could occur after the chosen exit. Gap
            # exits inspect only the open. For intrabar collisions, the frozen
            # stop-first/favorable ordering determines the observed path.
            if target_gap:
                target_move = (target - entry_fill) * side
                mfe_points = max(mfe_points, target_move)
                mae_points = min(mae_points, min(0.0, target_move))
            elif stop_gap:
                mfe_points = max(mfe_points, open_move)
                mae_points = min(mae_points, open_move)
            elif decision.exit_reason == "target":
                mfe_points = max(mfe_points, (target - entry_fill) * side)
                mae_points = min(
                    mae_points,
                    open_move if decision.ambiguous else adverse,
                )
            else:
                stop_move = (float(decision.exit_reference) - entry_fill) * side
                mae_points = min(mae_points, stop_move)
                mfe_points = max(
                    mfe_points,
                    open_move
                    if decision.ambiguous and policy != IMMEDIATE_FAVORABLE
                    else favorable,
                )
            exit_location = i
            exit_reference = float(decision.exit_reference)
            exit_reason = decision.exit_reason
            if exit_reason == "target":
                # No favorable gap improvement; adverse exit slippage is applied
                # even to the resting target.
                exit_fill = _adverse_market_fill(exit_reference, side, slippage_points)
            else:
                order_stop = entry_fill if exit_reason == "breakeven" else initial_stop
                exit_fill = _stop_market_fill(
                    exit_reference, order_stop, side, slippage_points
                )
            break

        if exit_location is None or exit_reference is None or exit_fill is None or exit_reason is None:
            diagnostics["coverage_errors"] += 1
            raise ValueError(f"Dataset ended while exposed after {fill_time.isoformat()}")

        unavailable_through = exit_location
        diagnostics["filled"] += 1
        diagnostics["ambiguous_bars"] += ambiguous_bars
        reference_gross = (exit_reference - entry_reference) * side * POINT_VALUE
        fill_gross = (exit_fill - entry_fill) * side * POINT_VALUE
        commission = 2 * COMMISSION_PER_SIDE * CONTRACTS
        net = fill_gross - commission
        modeled_cost = reference_gross - net
        trades.append({
            "signal_id": int(signal["signal_id"]),
            "timeframe": signal["timeframe"],
            "policy": policy,
            "slippage_points_per_side": slippage_points,
            "nominal_round_trip_cost": 2 * slippage_points * POINT_VALUE + commission,
            "entry_time": fill_time,
            "exit_time": timestamps[exit_location],
            "entry_date_et": str(entry_date),
            "side": side,
            "direction": "long" if side == 1 else "short",
            "instrument_id": ids[location],
            "entry_reference": entry_reference,
            "entry_fill": entry_fill,
            "target_order": target,
            "initial_stop_order": initial_stop,
            "breakeven_trigger": entry_fill + side * BREAKEVEN_TRIGGER_TICKS * TICK_SIZE,
            "trigger_time": trigger_time,
            "exit_reference": exit_reference,
            "exit_fill": exit_fill,
            "exit_reason": exit_reason,
            "holding_minutes": exit_location - location + (0 if exit_reason == "session_flat_1600_open" else 1),
            "ambiguous_bars": ambiguous_bars,
            "mfe_points": mfe_points,
            "mae_points": mae_points,
            "reference_gross_pnl": reference_gross,
            "fill_gross_pnl": fill_gross,
            "commission_dollars": commission,
            "modeled_cost_dollars": modeled_cost,
            "net_pnl": net,
        })

    columns = [
        "signal_id", "timeframe", "policy", "slippage_points_per_side",
        "nominal_round_trip_cost", "entry_time", "exit_time", "entry_date_et",
        "side", "direction", "instrument_id", "entry_reference", "entry_fill",
        "target_order", "initial_stop_order", "breakeven_trigger", "trigger_time",
        "exit_reference", "exit_fill", "exit_reason", "holding_minutes",
        "ambiguous_bars", "mfe_points", "mae_points", "reference_gross_pnl",
        "fill_gross_pnl", "commission_dollars", "modeled_cost_dollars", "net_pnl",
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


def conservative_marked_drawdown(trades: pd.DataFrame) -> float:
    """Conservative mark using each trade's observed favorable then adverse extremes."""
    if trades.empty:
        return 0.0
    closed_equity = 0.0
    peak = 0.0
    drawdown = 0.0
    for row in trades.sort_values("entry_time", kind="mergesort").itertuples():
        # Full nominal cost is reserved at entry.  Favorable-before-adverse is a
        # conservative within-trade ordering for drawdown measurement.
        cost = float(row.nominal_round_trip_cost)
        favorable_equity = closed_equity - cost + max(0.0, float(row.mfe_points) * POINT_VALUE)
        adverse_equity = closed_equity - cost + min(0.0, float(row.mae_points) * POINT_VALUE)
        peak = max(peak, favorable_equity)
        drawdown = max(drawdown, peak - adverse_equity)
        closed_equity += float(row.net_pnl)
        peak = max(peak, closed_equity)
        drawdown = max(drawdown, peak - closed_equity)
    return float(drawdown)


def eligible_cash_dates(minute: pd.DataFrame, start: str, end: str) -> pd.DatetimeIndex:
    frame = _validate_minute(minute)
    start_stamp = pd.Timestamp(start, tz="UTC") if pd.Timestamp(start).tzinfo is None else pd.Timestamp(start).tz_convert("UTC")
    end_stamp = pd.Timestamp(end, tz="UTC") if pd.Timestamp(end).tzinfo is None else pd.Timestamp(end).tz_convert("UTC")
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
    cash["local_date"] = local[mask].tz_localize(None).normalize()
    valid: list[pd.Timestamp] = []
    expected = SESSION_CLOSE_MINUTE - SESSION_OPEN_MINUTE + 1
    for date, rows in cash.groupby("local_date", sort=True):
        row_local = rows.index.tz_convert(NY)
        row_clock = row_local.hour * 60 + row_local.minute
        complete = (
            len(rows) == expected
            and row_clock[0] == SESSION_OPEN_MINUTE
            and row_clock[-1] == SESSION_CLOSE_MINUTE
            and np.all(np.diff(rows.index.asi8) == 60_000_000_000)
            and rows.eligible.all()
            and rows.instrument_id.nunique() == 1
        )
        if complete:
            valid.append(pd.Timestamp(date))
    return pd.DatetimeIndex(valid).sort_values()


def summarize_trades(
    trades: pd.DataFrame,
    eligible_dates: pd.DatetimeIndex,
    *,
    timeframe: str,
    policy: str,
    scenario: str,
    slippage_points: float,
) -> dict:
    rows = trades.copy()
    pnl = rows.net_pnl.astype(float) if not rows.empty else pd.Series(dtype=float)
    eligible_count = int(len(eligible_dates))
    active_days = int(rows.entry_date_et.nunique()) if not rows.empty else 0
    exits = rows.exit_reason.value_counts().to_dict() if not rows.empty else {}
    return {
        "timeframe": timeframe,
        "policy": policy,
        "cost_scenario": scenario,
        "slippage_points_per_side": slippage_points,
        "nominal_round_trip_cost": 2 * slippage_points * POINT_VALUE + 2 * COMMISSION_PER_SIDE,
        "eligible_days": eligible_count,
        "active_days": active_days,
        "active_day_rate": 100 * active_days / eligible_count if eligible_count else 0.0,
        "trades": int(len(rows)),
        "trades_per_eligible_day": len(rows) / eligible_count if eligible_count else 0.0,
        "net_wins": int(pnl.gt(0).sum()),
        "net_losses": int(pnl.lt(0).sum()),
        "net_breakeven": int(pnl.eq(0).sum()),
        "win_rate": 100 * float(pnl.gt(0).mean()) if len(pnl) else 0.0,
        "target_exits": int(exits.get("target", 0)),
        "initial_stop_exits": int(exits.get("initial_stop", 0)),
        "breakeven_exits": int(exits.get("breakeven", 0)),
        "session_flat_exits": int(exits.get("session_flat_1600_open", 0)),
        "ambiguous_bars": int(rows.ambiguous_bars.sum()) if not rows.empty else 0,
        "reference_gross_pnl": float(rows.reference_gross_pnl.sum()) if not rows.empty else 0.0,
        "fill_gross_pnl": float(rows.fill_gross_pnl.sum()) if not rows.empty else 0.0,
        "modeled_costs": float(rows.modeled_cost_dollars.sum()) if not rows.empty else 0.0,
        "net_pnl": float(pnl.sum()),
        "average_net_pnl": float(pnl.mean()) if len(pnl) else 0.0,
        "profit_factor": profit_factor(pnl),
        "closed_max_drawdown": closed_drawdown(pnl),
        "conservative_marked_drawdown": conservative_marked_drawdown(rows),
    }


def monthly_summaries(
    trades: pd.DataFrame,
    eligible_dates: pd.DatetimeIndex,
    *,
    timeframe: str,
    policy: str,
    scenario: str,
    slippage_points: float,
) -> pd.DataFrame:
    months = pd.period_range(
        eligible_dates.min().to_period("M"), eligible_dates.max().to_period("M"), freq="M"
    ) if len(eligible_dates) else pd.PeriodIndex([], freq="M")
    rows: list[dict] = []
    trade_month = pd.to_datetime(trades.entry_date_et).dt.to_period("M") if not trades.empty else pd.Series(dtype="period[M]")
    date_month = eligible_dates.to_period("M")
    for month in months:
        selected = trades.loc[trade_month.eq(month)].copy() if not trades.empty else trades.copy()
        summary = summarize_trades(
            selected,
            eligible_dates[date_month == month],
            timeframe=timeframe,
            policy=policy,
            scenario=scenario,
            slippage_points=slippage_points,
        )
        summary["month"] = str(month)
        rows.append(summary)
    columns = ["month"] + [key for key in rows[0] if key != "month"] if rows else []
    return pd.DataFrame(rows).loc[:, columns] if rows else pd.DataFrame()

