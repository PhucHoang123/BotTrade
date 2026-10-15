"""Legacy signal references with explicitly normalized new-engine execution.

These are not reproductions of historical SMA/ICT backtest equity curves. The
unchanged signal classes are reused, while stop/target/time/entry-count handling
is documented below and owned by the common execution engine.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ict_backtest import IctSetup, WINDOWS
from strategies import SmaStrategy

NY = "America/New_York"
COLUMNS = ["side", "stop", "stop_distance", "hold_minutes", "entry_reason",
           "instrument_id", "signal_time", "source_available_at"]


def _config(name, **parameters):
    return dict(name=name, version="normalized-reference-v1", signal_timeframe="1m",
                hold_minutes=90, one_per_direction=False, target_r=2.,
                max_entries_per_ny_session=2, entry_timezone=NY,
                entry_start_minute=420, entry_end_minute=660,
                parameters=parameters)


def _signals(rows):
    if not rows:
        return pd.DataFrame(columns=COLUMNS, index=pd.DatetimeIndex([], tz="UTC", name="decision_time"))
    frame = pd.DataFrame(rows).set_index("signal_time", drop=False)
    frame.index = pd.DatetimeIndex(frame.index).tz_convert("UTC").as_unit("ns")
    return frame[COLUMNS]


def _window_codes(index):
    """Exactly the legacy WINDOW clocks, using timezone-aware NY conversion."""
    local = index.tz_convert(NY)
    clock = np.asarray(local.hour * 60 + local.minute)
    codes = np.full(len(index), -1, dtype="int8")
    for number, (_, (start, end)) in enumerate(WINDOWS.items()):
        codes[(local.dayofweek < 5) & (clock >= start) & (clock < end)] = number
    return codes


def _sma_reference(market, resets, close_values):
    minute, five = market["minute"], market["5m"]
    availability = minute.index + pd.Timedelta(minutes=1)
    local = availability.tz_convert(NY)
    clock = np.asarray(local.hour * 60 + local.minute)
    inside = (local.dayofweek < 5) & (clock >= 420) & (clock < 660)
    # Keep the latest observation even if invalid; no fallback to an older ATR.
    locations = five.index.get_indexer(availability, method="pad")
    good_location = locations >= 0
    safe = np.maximum(locations, 0)
    if not len(five):
        atr = np.full(len(minute), np.nan)
        valid_context = np.zeros(len(minute), dtype=bool)
    else:
        atr = five.atr14.to_numpy()[safe]
        age = availability.as_unit("ns").asi8 - five.index.as_unit("ns").asi8[safe]
        valid_context = good_location & five.eligible.to_numpy(dtype=bool)[safe] & (five.instrument_id.to_numpy()[safe] == minute.instrument_id.to_numpy()) & (age >= 0) & (age < 300_000_000_000) & np.isfinite(atr) & (atr > 0)
    buy_model, exit_model = SmaStrategy(window=20), SmaStrategy(window=20)
    rows, exit_times = [], []
    all_buy, rejected_warmup = 0, 0
    ids = minute.instrument_id.to_numpy()
    for i, value in enumerate(close_values):
        if resets[i]:
            buy_model.reset()
            exit_model.reset()
        candle = {"close": float(value)}
        buy = buy_model.on_close(candle, has_position=False)
        exit_signal = exit_model.on_close(candle, has_position=True)
        if exit_signal == "EXIT":
            exit_times.append(availability[i])
        if buy != "BUY" or not inside[i]:
            continue
        all_buy += 1
        if not valid_context[i]:
            rejected_warmup += 1
            continue
        stamp = availability[i]
        rows.append(dict(side=1, stop=np.nan, stop_distance=float(atr[i]), hold_minutes=90,
            entry_reason="B_SMA20 original minute-close SMA20 upward crossing",
            instrument_id=int(ids[i]), signal_time=stamp, source_available_at=stamp))
    exits = pd.DataFrame({"exit_long": True, "exit_short": False}, index=pd.DatetimeIndex(exit_times, tz="UTC"))
    config = _config("SMA20 signal reference — normalized execution", sma_window=20,
        legacy_signal_class="strategies.SmaStrategy(window=20)", direction="long_only",
        normalized_stop="1 x latest completed eligible same-contract 5m ATR14",
        normalized_target="2R recalculated from actual fill", normalized_time_stop_minutes=90,
        normalized_entry_clock="07:00–11:00 America/New_York",
        normalized_entry_cap="2 fills per NY futures session",
        unchanged_exit_signal="SMA20 downward crossing, next minute open",
        comparability="Signal-family reference only; legacy SMA had no ATR stop/2R/90m cap.")
    return dict(signals=_signals(rows), mean_exit=exits, config=config,
        diagnostics=dict(signal_count=len(rows), upward_crossings_in_window=all_buy,
                         missing_eligible_atr=rejected_warmup, downward_crossings=len(exit_times)))


def _ict_reference(market, resets, ohlc):
    minute = market["minute"]
    availability = minute.index + pd.Timedelta(minutes=1)
    open_codes = _window_codes(minute.index)
    fill_codes = _window_codes(availability)
    ids = minute.instrument_id.to_numpy()
    setup = IctSetup()
    active = None
    rows = []
    boundary_rejected = 0
    for i, (o, h, l, c) in enumerate(ohlc):
        if resets[i]:
            setup = IctSetup()
        window = int(open_codes[i])
        if window != active:
            setup.reset()  # Legacy window change retains its rolling history.
            active = window
        signal = setup.on_close(dict(open=float(o), high=float(h), low=float(l), close=float(c)), enabled=window >= 0)
        if signal is None:
            continue
        if fill_codes[i] < 0 or fill_codes[i] != open_codes[i]:
            boundary_rejected += 1
            continue
        stamp = availability[i]
        rows.append(dict(side=int(signal["side"]), stop=float(signal["stop"]),
            stop_distance=np.nan, hold_minutes=90,
            entry_reason="B_ICT original IctSetup liquidity sweep / structure / FVG confirmation",
            instrument_id=int(ids[i]), signal_time=stamp, source_available_at=stamp))
    config = _config("ICT v1 signal reference — normalized execution",
        legacy_signal_class="ict_backtest.IctSetup", original_stop="sweep extreme plus0.1 tick buffer",
        original_signal_rules="20-minute liquidity,5-bar structure,10-bar expiry,0.1FVG,confirmation",
        normalized_target="2R with common rounding/fill conventions", normalized_time_stop_minutes=90,
        normalized_entry_cap="2 fills per NY futures session; original one-per-window cap removed",
        normalized_exit_clock="16:45 America/New_York; legacy immediate window-end flatten removed",
        comparability="Signal-family reference only; common execution differs from legacy ICT window exits and entry state.")
    config["entry_windows"] = [dict(timezone=NY, start=start, end=end) for start, end in WINDOWS.values()]
    return dict(signals=_signals(rows), config=config,
        diagnostics=dict(signal_count=len(rows), boundary_signals_rejected=boundary_rejected))


def build_baselines(market: dict) -> dict:
    """Reuse original signal classes on all native minutes; root gates coverage."""
    minute = market["minute"]
    index = minute.index.tz_convert("UTC").as_unit("ns")
    if index.empty or index.has_duplicates or not index.is_monotonic_increasing:
        raise ValueError("Baselines need nonempty ordered unique minute data")
    ids = minute.instrument_id.to_numpy()
    resets = np.r_[True, (np.diff(index.asi8) != 60_000_000_000) | (ids[1:] != ids[:-1])]
    ohlc = minute[["open", "high", "low", "close"]].to_numpy(dtype=float)
    return {"B_SMA20": _sma_reference(market, resets, ohlc[:, 3]),
            "B_ICT": _ict_reference(market, resets, ohlc)}
