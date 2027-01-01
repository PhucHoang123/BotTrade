"""One-contract causal execution models for the trend-day pullback experiment."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from suite_data import session_dates


POINT_VALUE = 10.0
TICK = .1
EXIT_MODELS = ("fixed_30_point", "fixed_3r", "trail_5m_structure")


def tick(value: float, up: bool) -> float:
    scaled = value / TICK
    rounded = math.ceil(scaled - 1e-10) if up else math.floor(scaled + 1e-10)
    return round(rounded * TICK, 10)


def _trail_context(five: pd.DataFrame) -> dict[int, tuple[int, float, float]]:
    frame = five.copy()
    group = frame.groupby("segment", sort=False)
    frame["trail_low"] = group.low.transform(
        lambda values: values.rolling(3, min_periods=3).min()
    )
    frame["trail_high"] = group.high.transform(
        lambda values: values.rolling(3, min_periods=3).max()
    )
    valid = (
        frame.eligible.fillna(False).astype(bool)
        & frame.trail_low.notna() & frame.trail_high.notna()
    )
    return {
        int(stamp.value): (
            int(row.instrument_id), float(row.trail_low), float(row.trail_high)
        )
        for stamp, row in frame.loc[valid].iterrows()
    }


def run_exit_model(minute: pd.DataFrame, signals: pd.DataFrame, five: pd.DataFrame,
                   start: str, end: str, exit_model: str, *, commission: float = 1.0,
                   slippage: float = .1, max_entries_per_session: int = 2,
                   eligible_dates: set[str] | None = None) -> dict:
    """Execute exact signal minutes without account limits or position sizing."""
    if exit_model not in EXIT_MODELS:
        raise ValueError(f"Unknown exit model: {exit_model}")
    if commission < 0 or slippage < 0 or not all(
        math.isfinite(value) for value in (commission, slippage)
    ):
        raise ValueError("Costs must be finite and nonnegative")
    frame = minute.loc[
        (minute.index >= pd.Timestamp(start, tz="UTC"))
        & (minute.index < pd.Timestamp(end, tz="UTC"))
    ].copy()
    if frame.empty:
        return {"trades": [], "diagnostics": {"signals": 0}, "error": None,
                "max_marked_drawdown": 0.0, "eod_drawdown": 0.0}
    if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError("Minute data must be unique and increasing")
    chosen = signals.loc[
        (signals.index >= frame.index[0]) & (signals.index <= frame.index[-1])
    ].copy()
    if chosen.index.has_duplicates or not chosen.index.is_monotonic_increasing:
        raise ValueError("Signals must be unique and increasing")
    locations = frame.index.get_indexer(chosen.index)
    sessions = session_dates(frame.index)
    local = frame.index.tz_convert("America/New_York")
    clocks = (local.hour * 60 + local.minute).to_numpy()
    ns = frame.index.as_unit("ns").asi8
    ids = frame.instrument_id.to_numpy(dtype="int64")
    eligible = frame.eligible.fillna(False).to_numpy(dtype=bool)
    trail = _trail_context(five) if exit_model == "trail_5m_structure" else {}

    diagnostics = {
        "signals": len(chosen), "missing_entry_minute": int((locations < 0).sum()),
        "position_busy": 0, "session_entry_cap": 0, "invalid_entry": 0,
        "ineligible_coverage_date": 0, "filled": 0,
    }
    entries_by_session: dict[int, int] = {}
    trades: list[dict] = []
    error = None
    cash = peak = 25_000.0
    max_marked_drawdown = 0.0
    unavailable_until = -1

    def observe(value: float) -> None:
        nonlocal peak, max_marked_drawdown
        equity = cash + value * POINT_VALUE
        peak = max(peak, equity)
        max_marked_drawdown = max(max_marked_drawdown, peak - equity)

    for signal_number, ((signal_time, row), location) in enumerate(
        zip(chosen.iterrows(), locations)
    ):
        if location < 0:
            continue
        if location <= unavailable_until:
            diagnostics["position_busy"] += 1
            continue
        ny_date = frame.index[location].tz_convert("America/New_York").strftime("%Y-%m-%d")
        if eligible_dates is not None and ny_date not in eligible_dates:
            diagnostics["ineligible_coverage_date"] += 1
            continue
        session_key = int(pd.Timestamp(sessions[location]).value)
        if entries_by_session.get(session_key, 0) >= max_entries_per_session:
            diagnostics["session_entry_cap"] += 1
            continue
        side = int(row.side)
        if side not in (-1, 1) or int(row.instrument_id) != ids[location] or not eligible[location]:
            diagnostics["invalid_entry"] += 1
            continue
        reference = float(frame.open.iloc[location])
        entry = tick(reference + side * slippage, up=side > 0)
        stop = tick(float(row.stop), up=side < 0)
        initial_r = (entry - stop) * side
        if not math.isfinite(initial_r) or initial_r <= 0 or initial_r > 4 * float(row.frozen_atr):
            diagnostics["invalid_entry"] += 1
            continue
        if exit_model == "fixed_30_point":
            target = tick(entry + side * 30.0, up=side < 0)
            target_r = 30.0 / initial_r
        elif exit_model == "fixed_3r":
            target = tick(entry + side * 3.0 * initial_r, up=side < 0)
            target_r = 3.0
        else:
            target = None
            target_r = None

        entries_by_session[session_key] = entries_by_session.get(session_key, 0) + 1
        diagnostics["filled"] += 1
        cash -= commission
        observe(0.0)
        mfe = mae = 0.0
        active_stop = stop
        trail_activated = False
        exit_reference = exit_time = exit_reason = None
        exit_location = None

        for i in range(location, len(frame)):
            if i > location:
                if ns[i] - ns[i - 1] != 60_000_000_000 or ids[i] != ids[i - 1]:
                    error = {
                        "timestamp": frame.index[i].isoformat(),
                        "previous": frame.index[i - 1].isoformat(),
                        "reason": "Missing minute or contract change while exposed",
                    }
                    break
                if not eligible[i]:
                    error = {
                        "timestamp": frame.index[i].isoformat(),
                        "reason": "Ineligible minute while exposed",
                    }
                    break
            o, h, low, close = map(float, frame.iloc[i][["open", "high", "low", "close"]])
            if i > location and int(pd.Timestamp(sessions[i]).value) != session_key:
                error = {"timestamp": frame.index[i].isoformat(),
                         "reason": "Position crossed New York futures-session boundary"}
                break
            if i > location and 840 <= clocks[i] < 1080:
                exit_reference, exit_time, exit_reason, exit_location = (
                    o, frame.index[i], "session_cutoff", i,
                )
                break

            if exit_model == "trail_5m_structure" and i > location:
                context = trail.get(int(frame.index[i].value))
                if context is not None and context[0] == ids[i] and mfe >= initial_r:
                    trail_activated = True
                    proposed = (
                        max(entry, context[1] - .1) if side == 1
                        else min(entry, context[2] + .1)
                    )
                    active_stop = (
                        max(active_stop, tick(proposed, up=False)) if side == 1
                        else min(active_stop, tick(proposed, up=True))
                    )

            stop_hit = low <= active_stop if side == 1 else h >= active_stop
            target_hit = (
                False if target is None else (h >= target if side == 1 else low <= target)
            )
            if stop_hit:
                exit_reference = min(o, active_stop) if side == 1 else max(o, active_stop)
                movement = (exit_reference - entry) * side
                mae = min(mae, movement)
                observe(movement)
                exit_time, exit_reason, exit_location = frame.index[i], (
                    "trailing_stop" if trail_activated and active_stop != stop else "stop"
                ), i
                break
            if target_hit:
                adverse = (low - entry) if side == 1 else (entry - h)
                mae = min(mae, adverse)
                observe(adverse)
                favorable = (target - entry) * side
                mfe = max(mfe, favorable)
                observe(favorable)
                exit_reference, exit_time, exit_reason, exit_location = (
                    target, frame.index[i], "target", i,
                )
                break
            favorable = (h - entry) if side == 1 else (entry - low)
            adverse = (low - entry) if side == 1 else (entry - h)
            mfe, mae = max(mfe, favorable), min(mae, adverse)
            observe(favorable)
            observe(adverse)
            observe((close - entry) * side)

        if error is not None:
            break
        if exit_location is None or exit_time is None or exit_reference is None:
            error = {"timestamp": frame.index[-1].isoformat(),
                     "reason": "Dataset ended while exposed"}
            break
        exit_fill = tick(exit_reference - side * slippage, up=side < 0)
        gross = round((exit_fill - entry) * side * POINT_VALUE, 8)
        cash = round(cash + gross - commission, 8)
        net = round(gross - 2 * commission, 8)
        trade = {
            "entry_time": signal_time.isoformat(), "exit_time": exit_time.isoformat(),
            "entry_price": entry, "entry_reference": reference,
            "exit_price": exit_fill, "exit_reference": exit_reference,
            "side": side, "direction": "long" if side == 1 else "short",
            "quantity": 1, "initial_stop": stop, "final_stop": active_stop,
            "initial_r_points": initial_r, "target": target,
            "target_r": target_r, "exit_model": exit_model,
            "exit_reason": exit_reason, "gross_dollars": gross,
            "commission_dollars": 2 * commission,
            "slippage_dollars": 2 * slippage * POINT_VALUE,
            "net_dollars": net, "net_points": net / POINT_VALUE,
            "r_multiple": net / (initial_r * POINT_VALUE),
            "mfe_points": mfe, "mae_points": mae,
            "elapsed_minutes": (exit_time - signal_time).total_seconds() / 60,
            "instrument_id": ids[location], "ny_session": str(sessions[location].date()),
            "session": str(row.session), "session_date": str(row.session_date),
            "strategy_id": str(row.strategy_id), "regime_id": str(row.regime_id),
            "event_id": str(row.event_id), "chop_pass": bool(row.chop_pass),
            "efficiency_60m": float(row.efficiency_60m),
            "vwap_crosses_60m": int(row.vwap_crosses_60m),
            "opening_range_points": float(row.opening_range_points),
            "impulse_points": float(row.impulse_points),
            "trail_activated": trail_activated,
            "final_equity": cash,
        }
        trades.append(trade)
        observe(0.0)
        unavailable_until = exit_location

    eod_drawdown = calculate_eod_drawdown(trades)
    return {
        "trades": trades, "diagnostics": diagnostics, "error": error,
        "max_marked_drawdown": max_marked_drawdown,
        "eod_drawdown": eod_drawdown,
        "final_equity": cash,
    }


def calculate_eod_drawdown(trades: list[dict]) -> float:
    """Peak-to-trough drawdown of closed balance at New York session ends."""
    if not trades:
        return 0.0
    frame = pd.DataFrame(trades)
    daily = frame.groupby("ny_session", sort=True).net_dollars.sum()
    equity = 25_000.0 + daily.cumsum()
    peak = equity.cummax().clip(lower=25_000.0)
    return float((peak - equity).max())


def metrics(trades: list[dict], *, eod_drawdown: float = 0.0,
            marked_drawdown: float = 0.0) -> dict:
    if not trades:
        return {
            "trades": 0, "wins": 0, "losses": 0, "win_rate": None,
            "net_pnl": 0.0, "gross_profit": 0.0, "gross_loss": 0.0,
            "profit_factor": None, "average_trade": None,
            "average_winner": None, "average_loser": None, "payoff_ratio": None,
            "expectancy_r": None, "average_mfe_points": None,
            "average_mae_points": None, "hit_10_points": 0,
            "hit_20_points": 0, "hit_30_points": 0,
            "eod_drawdown": eod_drawdown, "max_marked_drawdown": marked_drawdown,
            "commissions": 0.0, "slippage_dollars": 0.0,
        }
    frame = pd.DataFrame(trades)
    pnl = frame.net_dollars.astype(float)
    winners, losers = pnl[pnl > 0], pnl[pnl < 0]
    gross_profit, gross_loss = float(winners.sum()), float(losers.sum())
    avg_win = float(winners.mean()) if len(winners) else None
    avg_loss = float(losers.mean()) if len(losers) else None
    return {
        "trades": len(frame), "wins": len(winners), "losses": len(losers),
        "win_rate": float(len(winners) / len(frame) * 100),
        "net_pnl": float(pnl.sum()), "gross_profit": gross_profit,
        "gross_loss": gross_loss,
        "profit_factor": (
            gross_profit / abs(gross_loss) if gross_loss < 0
            else (float("inf") if gross_profit > 0 else None)
        ),
        "average_trade": float(pnl.mean()), "average_winner": avg_win,
        "average_loser": avg_loss,
        "payoff_ratio": (
            avg_win / abs(avg_loss) if avg_win is not None and avg_loss not in (None, 0)
            else None
        ),
        "expectancy_r": float(frame.r_multiple.mean()),
        "average_mfe_points": float(frame.mfe_points.mean()),
        "average_mae_points": float(frame.mae_points.mean()),
        "hit_10_points": int(frame.mfe_points.ge(10).sum()),
        "hit_20_points": int(frame.mfe_points.ge(20).sum()),
        "hit_30_points": int(frame.mfe_points.ge(30).sum()),
        "eod_drawdown": float(eod_drawdown),
        "max_marked_drawdown": float(marked_drawdown),
        "commissions": float(frame.commission_dollars.sum()),
        "slippage_dollars": float(frame.slippage_dollars.sum()),
    }

