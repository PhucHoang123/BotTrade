"""Causal ICT confirmation layer for the 2026 personal confluence strategy.

The module deliberately uses mechanical definitions.  It filters the existing
key-level reversal/continuation intents with a completed one-hour trend and a
later rejection of a previously formed 5m/15m FVG, inverted FVG, or 15m order
block.  Every zone is contract/segment scoped, expires, and records the exact
time at which it first became available.
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass

import numpy as np
import pandas as pd

from experiments.confluence_flexible_strategy_2026 import (
    ENTRY_WINDOWS,
    build_candidate as build_flexible_candidate,
)
from experiments.key_level_strategies_2026 import (
    SIGNAL_COLUMNS,
    _align_by_contract,
    _valid,
)


STRATEGY_ID = "KL_ICT"
STRATEGY_NAME = "Key levels + 1h trend + OB/FVG/IFVG confirmation"
ICT_COLUMNS = [
    "desired_contracts", "strength_score", "strength_tier", "entry_pattern",
    "level_type", "level_count", "fib_confirmed", "displacement_confirmed",
    "hourly_trend_confirmed", "fvg_5m_confirmed", "fvg_15m_confirmed",
    "ifvg_5m_confirmed", "ifvg_15m_confirmed", "order_block_confirmed",
    "ict_confirmation_count", "ict_confirmations",
]


@dataclass(frozen=True)
class Zone:
    kind: str
    timeframe: str
    direction: int
    lower: float
    upper: float
    available_at: pd.Timestamp
    expires_at: pd.Timestamp
    invalidated_at: pd.Timestamp | None
    instrument_id: int
    segment: int


def _validate_frame(frame: pd.DataFrame, name: str) -> None:
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
        raise ValueError(f"{name} needs a timezone-aware index")
    if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError(f"{name} needs a unique increasing index")


def _valid_triplet(frame: pd.DataFrame, index: int) -> bool:
    if index < 2:
        return False
    rows = frame.iloc[index - 2:index + 1]
    return (
        bool(_valid(rows).all())
        and rows.segment.nunique() == 1
        and rows.instrument_id.nunique() == 1
    )


def _first_invalidation(frame: pd.DataFrame, formation_index: int, direction: int,
                        lower: float, upper: float,
                        expires_at: pd.Timestamp) -> pd.Timestamp | None:
    """Return the first later source-timeframe close through a zone's far edge."""
    formation = frame.iloc[formation_index]
    contract, segment = int(formation.instrument_id), int(formation.segment)
    end = int(frame.index.searchsorted(expires_at, side="right"))
    later = frame.iloc[formation_index + 1:end]
    later = later.loc[
        (later.index <= expires_at)
        & later.instrument_id.eq(contract)
        & later.segment.eq(segment)
        & _valid(later)
    ]
    broken = later.close.lt(lower) if direction == 1 else later.close.gt(upper)
    return later.index[broken][0] if bool(broken.any()) else None


def _array_invalidation(index: pd.DatetimeIndex, close: np.ndarray,
                        valid: np.ndarray, contract: np.ndarray,
                        segment: np.ndarray, formation_index: int,
                        direction: int, lower: float, upper: float,
                        expires_at: pd.Timestamp) -> pd.Timestamp | None:
    """Fast bounded equivalent of _first_invalidation for bulk zone builds."""
    end = int(index.searchsorted(expires_at, side="right"))
    source_contract = contract[formation_index]
    source_segment = segment[formation_index]
    for i in range(formation_index + 1, end):
        if contract[i] != source_contract or segment[i] != source_segment:
            break
        if not valid[i]:
            continue
        if (direction == 1 and close[i] < lower) or (
                direction == -1 and close[i] > upper):
            return pd.Timestamp(index[i])
    return None


def _segment_expiry(index: pd.DatetimeIndex, segment: np.ndarray,
                    formation_index: int,
                    requested: pd.Timestamp) -> pd.Timestamp:
    """Do not let a source-timeframe zone survive its own data segment."""
    end = int(index.searchsorted(requested, side="right"))
    source_segment = segment[formation_index]
    for i in range(formation_index + 1, end):
        if segment[i] != source_segment:
            return pd.Timestamp(index[i - 1])
    return requested


def _fvg_zones(frame: pd.DataFrame, timeframe: str,
               lifetime: pd.Timedelta) -> list[Zone]:
    """Build three-candle FVGs and their opposite-direction inverted FVGs."""
    _validate_frame(frame, timeframe)
    zones: list[Zone] = []
    valid = _valid(frame).to_numpy(dtype=bool)
    segment_values = frame.segment.to_numpy(dtype=np.int64)
    contract_values = frame.instrument_id.to_numpy(dtype=np.int64)
    high = frame.high.to_numpy(dtype=float)
    low = frame.low.to_numpy(dtype=float)
    close = frame.close.to_numpy(dtype=float)
    eligible = (
        valid[2:] & valid[1:-1] & valid[:-2]
        & (segment_values[2:] == segment_values[1:-1])
        & (segment_values[2:] == segment_values[:-2])
        & (contract_values[2:] == contract_values[1:-1])
        & (contract_values[2:] == contract_values[:-2])
    )
    bullish = low[2:] >= high[:-2] + .1 - 1e-9
    bearish = high[2:] <= low[:-2] - .1 + 1e-9
    formations = np.flatnonzero(eligible & (bullish ^ bearish)) + 2
    for i in formations:
        first, current = frame.iloc[i - 2], frame.iloc[i]
        if bullish[i - 2]:
            direction, lower, upper = 1, float(first.high), float(current.low)
        else:
            direction, lower, upper = -1, float(current.high), float(first.low)
        available = pd.Timestamp(frame.index[i])
        expiry = _segment_expiry(
            frame.index, segment_values, i, available + lifetime
        )
        invalidated = _array_invalidation(
            frame.index, close, valid, contract_values, segment_values, i, direction,
            lower, upper, expiry,
        )
        source_contract, source_segment = int(current.instrument_id), int(current.segment)
        zones.append(Zone(
            "fvg", timeframe, direction, lower, upper, available, expiry,
            invalidated, source_contract, source_segment,
        ))
        if invalidated is None:
            continue
        inverted_direction = -direction
        invalidation_index = frame.index.get_loc(invalidated)
        inverted_expiry = _segment_expiry(
            frame.index, segment_values, int(invalidation_index),
            invalidated + lifetime,
        )
        second_invalidation = _array_invalidation(
            frame.index, close, valid, contract_values, segment_values,
            int(invalidation_index), inverted_direction, lower, upper,
            inverted_expiry,
        )
        zones.append(Zone(
            "ifvg", timeframe, inverted_direction, lower, upper,
            invalidated, inverted_expiry, second_invalidation,
            source_contract, source_segment,
        ))
    return zones


def _order_block_zones(frame: pd.DataFrame,
                       lifetime: pd.Timedelta = pd.Timedelta(hours=8)) -> list[Zone]:
    """Create 15m order blocks from an opposite candle before displacement/BOS."""
    _validate_frame(frame, "15m")
    zones: list[Zone] = []
    valid = _valid(frame).to_numpy(dtype=bool)
    segment = frame.segment.to_numpy(dtype=np.int64)
    contract = frame.instrument_id.to_numpy(dtype=np.int64)
    opening = frame.open.to_numpy(dtype=float)
    high = frame.high.to_numpy(dtype=float)
    low = frame.low.to_numpy(dtype=float)
    close = frame.close.to_numpy(dtype=float)
    atr = frame.atr14.to_numpy(dtype=float)
    prior_high = np.maximum.reduce([high[:-3], high[1:-2], high[2:-1]])
    prior_low = np.minimum.reduce([low[:-3], low[1:-2], low[2:-1]])
    contiguous = (
        valid[3:] & valid[2:-1] & valid[1:-2] & valid[:-3]
        & (segment[3:] == segment[2:-1]) & (segment[3:] == segment[1:-2])
        & (segment[3:] == segment[:-3])
        & (contract[3:] == contract[2:-1]) & (contract[3:] == contract[1:-2])
        & (contract[3:] == contract[:-3])
    )
    displaced = np.isfinite(atr[3:]) & (np.abs(close[3:] - opening[3:]) >= .50 * atr[3:])
    bullish = (
        contiguous & displaced & (close[2:-1] < opening[2:-1])
        & (close[3:] > opening[3:]) & (close[3:] > prior_high)
    )
    bearish = (
        contiguous & displaced & (close[2:-1] > opening[2:-1])
        & (close[3:] < opening[3:]) & (close[3:] < prior_low)
    )
    formations = np.flatnonzero(bullish ^ bearish) + 3
    for i in formations:
        current, previous = frame.iloc[i], frame.iloc[i - 1]
        direction = 1 if bullish[i - 3] else -1
        if direction == 1:
            lower, upper = float(previous.low), float(previous.open)
        else:
            lower, upper = float(previous.open), float(previous.high)
        available = pd.Timestamp(frame.index[i])
        expiry = _segment_expiry(
            frame.index, segment, i, available + lifetime
        )
        invalidated = _array_invalidation(
            frame.index, close, valid, contract, segment, i, direction,
            lower, upper, expiry,
        )
        zones.append(Zone(
            "order_block", "15m", direction, lower, upper, available,
            expiry, invalidated, int(current.instrument_id),
            int(current.segment),
        ))
    return zones


def _hourly_trend_context(hourly: pd.DataFrame) -> pd.DataFrame:
    """Completed 1h EMA20/EMA50 direction with a five-hour EMA50 slope."""
    frame = hourly.copy()
    valid = _valid(frame)
    long = (
        valid & frame.ema20.gt(frame.ema50) & frame.close.gt(frame.ema20)
        & frame.ema50.gt(frame.ema50_lag5)
    )
    short = (
        valid & frame.ema20.lt(frame.ema50) & frame.close.lt(frame.ema20)
        & frame.ema50.lt(frame.ema50_lag5)
    )
    frame["trend_long"] = long.fillna(False)
    frame["trend_short"] = short.fillna(False)
    return frame.loc[valid, ["instrument_id", "trend_long", "trend_short"]].copy()


def _zone_is_active(zone: Zone, timestamp: pd.Timestamp) -> bool:
    return (
        timestamp > zone.available_at
        and timestamp <= zone.expires_at
        and (zone.invalidated_at is None or timestamp < zone.invalidated_at)
    )


def _zone_rejection(zone: Zone, bar: pd.Series, side: int) -> bool:
    if zone.direction != side:
        return False
    overlaps = float(bar.low) <= zone.upper and float(bar.high) >= zone.lower
    reclaim = (
        zone.upper if zone.timeframe == "5m"
        else (zone.lower + zone.upper) / 2
    )
    if side == 1:
        return overlaps and float(bar.close) > reclaim and float(bar.close) > float(bar.open)
    return overlaps and float(bar.close) < reclaim and float(bar.close) < float(bar.open)


def _confirmation_flags(signals: pd.DataFrame, five: pd.DataFrame,
                        zones: list[Zone]) -> pd.DataFrame:
    """Match candidate bars only to zones that existed before the bar completed."""
    names = [
        "fvg_5m_confirmed", "fvg_15m_confirmed", "ifvg_5m_confirmed",
        "ifvg_15m_confirmed", "order_block_confirmed",
    ]
    output = pd.DataFrame(False, index=signals.index, columns=names)
    by_contract: dict[int, tuple[list[int], list[Zone]]] = {}
    unsorted: dict[int, list[Zone]] = {}
    for zone in zones:
        unsorted.setdefault(zone.instrument_id, []).append(zone)
    for contract, items in unsorted.items():
        items.sort(key=lambda item: item.available_at)
        by_contract[contract] = ([item.available_at.value for item in items], items)
    maximum_lifetime_ns = pd.Timedelta(hours=8).value
    for timestamp, signal in signals.iterrows():
        bar = five.loc[timestamp]
        side, contract = int(signal.side), int(signal.instrument_id)
        collection = by_contract.get(contract)
        if collection is None:
            continue
        available, items = collection
        right = bisect_left(available, timestamp.value)
        left = bisect_left(available, timestamp.value - maximum_lifetime_ns)
        for zone in items[left:right]:
            if not _zone_is_active(zone, timestamp):
                continue
            if not _zone_rejection(zone, bar, side):
                continue
            column = (
                "order_block_confirmed" if zone.kind == "order_block"
                else f"{zone.kind}_{zone.timeframe}_confirmed"
            )
            output.at[timestamp, column] = True
    return output


def build_candidate(market: dict, entry_windows=None) -> tuple[dict, dict]:
    """Filter the flexible playbook with causal ICT trend and zone evidence."""
    windows = [dict(item) for item in (entry_windows or ENTRY_WINDOWS)]
    flexible, contexts = build_flexible_candidate(market, windows)
    source = flexible["signals"].copy()
    five, fifteen = market["5m"].copy(), market["15m"].copy()

    hourly_context = _hourly_trend_context(market["1h"])
    hourly = _align_by_contract(five, hourly_context, max_age_days=1)
    fresh_hour = (five.index.to_series() - hourly.level_available_at).le(
        pd.Timedelta(hours=2)
    )
    hourly_long = hourly.trend_long.fillna(False).astype(bool) & fresh_hour
    hourly_short = hourly.trend_short.fillna(False).astype(bool) & fresh_hour
    hourly_ok = pd.Series(False, index=source.index)
    long_index = source.index[source.side.eq(1)]
    short_index = source.index[source.side.eq(-1)]
    hourly_ok.loc[long_index] = hourly_long.reindex(long_index).fillna(False)
    hourly_ok.loc[short_index] = hourly_short.reindex(short_index).fillna(False)

    fvg_5m = _fvg_zones(five, "5m", pd.Timedelta(hours=1))
    fvg_15m = _fvg_zones(fifteen, "15m", pd.Timedelta(hours=4))
    order_blocks = _order_block_zones(fifteen)
    zones = fvg_5m + fvg_15m + order_blocks
    flags = _confirmation_flags(source, five, zones)
    ict_count = flags.astype(int).sum(axis=1)
    accepted = hourly_ok & ict_count.gt(0)
    signals = source.loc[accepted].copy()
    flags = flags.loc[accepted]

    for column in flags:
        signals[column] = flags[column].astype(bool)
    signals["hourly_trend_confirmed"] = True
    signals["ict_confirmation_count"] = flags.astype(int).sum(axis=1).astype(int)
    labels = []
    for row in flags.itertuples(index=False):
        active = [name.removesuffix("_confirmed") for name, value in zip(flags.columns, row) if value]
        labels.append("+".join(active))
    signals["ict_confirmations"] = labels

    base_strength = pd.to_numeric(signals.strength_score, errors="raise")
    strength = (
        1
        + base_strength.ge(4).astype(int)
        + signals.ict_confirmation_count.ge(2).astype(int)
        + (signals.ifvg_5m_confirmed | signals.ifvg_15m_confirmed).astype(int)
        + (signals.order_block_confirmed
           & (signals.fvg_5m_confirmed | signals.fvg_15m_confirmed)).astype(int)
    )
    signals["strength_score"] = strength.astype(int)
    signals["desired_contracts"] = strength.clip(1, 5).astype(int)
    tier_names = np.array(["starter", "qualified", "strong", "very_strong", "textbook"])
    signals["strength_tier"] = tier_names[signals.desired_contracts.to_numpy() - 1]
    signals["strategy_id"] = STRATEGY_ID
    signals["entry_reason"] = (
        signals.entry_reason
        + "; aligned completed 1h EMA trend; prior ICT zone rejection: "
        + signals.ict_confirmations
    )

    config = {
        **flexible["config"],
        "strategy_id": STRATEGY_ID,
        "name": STRATEGY_NAME,
        "version": "personal-confluence-ict-2026-v1",
    }
    config["parameters"] = {
        **flexible["config"]["parameters"],
        "hourly_trend": "completed 1h EMA20/EMA50, price side, and 5h EMA50 slope; age <= 2h",
        "fvg": "strict 3-candle >=0.1 point gap; later directional rejection; 5m expires 1h and 15m expires 4h",
        "ifvg": "original FVG closes through far edge, then a strictly later directional retest/rejection",
        "order_block": "last opposite 15m candle immediately before >=0.5 ATR displacement close through prior 3-bar structure; expires 8h",
        "ict_gate": "hourly trend agrees and at least one prior FVG, IFVG, or order-block zone rejects",
        "sizing": "1-5 from base strength, multiple ICT confirmations, IFVG, and OB+FVG confluence; actual capped by cushion",
    }
    diagnostics = {
        **flexible["diagnostics"],
        "unfiltered_flexible_signals": len(source),
        "hourly_aligned_signals": int(hourly_ok.sum()),
        "ict_zone_confirmed_signals": int(ict_count.gt(0).sum()),
        "signal_count": len(signals),
        "long_signals": int(signals.side.eq(1).sum()),
        "short_signals": int(signals.side.eq(-1).sum()),
        "reversals": int(signals.entry_pattern.eq("reversal").sum()),
        "continuations": int(signals.entry_pattern.eq("continuation").sum()),
        "level_counts": {
            str(key): int(value) for key, value in
            signals.level_type.value_counts().items()
        },
        "confirmation_counts": {
            column: int(signals[column].sum()) for column in flags.columns
        },
        "desired_quantity_counts": {
            str(int(key)): int(value) for key, value in
            signals.desired_contracts.value_counts().sort_index().items()
        },
        "zone_counts": {
            "fvg_5m": sum(z.kind == "fvg" and z.timeframe == "5m" for z in zones),
            "ifvg_5m": sum(z.kind == "ifvg" and z.timeframe == "5m" for z in zones),
            "fvg_15m": sum(z.kind == "fvg" and z.timeframe == "15m" for z in zones),
            "ifvg_15m": sum(z.kind == "ifvg" and z.timeframe == "15m" for z in zones),
            "order_block_15m": len(order_blocks),
        },
    }
    contexts = {
        **contexts,
        "hourly_ict_trend": hourly_context,
    }
    return {
        "signals": signals[SIGNAL_COLUMNS + ICT_COLUMNS],
        "config": config,
        "diagnostics": diagnostics,
    }, contexts
