"""Frozen five-regime portfolio signal router.

This module combines existing causal strategy intents.  It does not execute
orders, size positions, inspect performance, or change any component rule.
The returned composite is suitable for one shared execution/account path after
the engine reads ``target_r`` from each selected signal.
"""
from __future__ import annotations

from copy import deepcopy
import math

import numpy as np
import pandas as pd

from candidate_a import build_candidates as build_a_candidates
from candidate_b import build_s08
from ict_backtest import tick
from reversal_a import build_r13
from reversal_b import build_r17


EXPERIMENT_ID = "PORTFOLIO_2026_REGIME5_V1"
NY = "America/New_York"
BASELINE_SLIPPAGE = 0.1
COMMISSION_PER_SIDE = 1.0
DOLLARS_PER_POINT = 10.0

COMPONENTS = {
    "S01": {"regime_id": "new_york_opening_expansion", "target_r": 2.0},
    "S04": {"regime_id": "hourly_trend_pullback", "target_r": 2.0},
    "S08": {"regime_id": "volatility_compression_expansion", "target_r": 2.0},
    "R13": {"regime_id": "failed_new_york_opening_breakout", "target_r": 1.0},
    "R17": {"regime_id": "low_efficiency_range_edge", "target_r": 1.0},
}

REQUIRED_SIGNAL_COLUMNS = {
    "side", "stop", "stop_distance", "hold_minutes", "entry_reason",
    "instrument_id", "signal_time", "source_available_at",
}

AUDIT_COLUMNS = [
    "strategy_id", "regime_id", "side", "target_r", "instrument_id",
    "entry_reason", "minute_open", "planned_entry_fill", "planned_stop",
    "planned_stop_distance_points", "planned_one_contract_loss",
    "planning_status", "contender_count", "disposition", "reason",
    "selected_strategy_id",
]

ROUTER_SIGNAL_COLUMNS = [
    "router_minute_open", "router_planned_entry_fill", "router_planned_stop",
    "router_planned_stop_distance_points", "planned_one_contract_loss",
    "router_planning_status", "router_contender_count",
    "router_selection_reason", "router_tie_break",
]


def _raw_components(market: dict) -> dict:
    first = build_a_candidates(market)
    missing = {"S01", "S04"}.difference(first)
    if missing:
        raise ValueError("Missing frozen component builders: " + ", ".join(sorted(missing)))
    return {
        "S01": first["S01"],
        "S04": first["S04"],
        "S08": build_s08(market),
        "R13": build_r13(market),
        "R17": build_r17(market),
    }


def _normalize_component(strategy_id: str, candidate: dict) -> dict:
    if strategy_id not in COMPONENTS:
        raise ValueError(f"Unknown portfolio component {strategy_id}")
    if not isinstance(candidate, dict) or "signals" not in candidate or "config" not in candidate:
        raise ValueError(f"{strategy_id} builder did not return signals and config")

    signals = candidate["signals"]
    if not isinstance(signals, pd.DataFrame):
        raise ValueError(f"{strategy_id} signals must be a DataFrame")
    if not isinstance(signals.index, pd.DatetimeIndex) or signals.index.tz is None:
        raise ValueError(f"{strategy_id} signals require a timezone-aware DatetimeIndex")
    if signals.index.has_duplicates or not signals.index.is_monotonic_increasing:
        raise ValueError(f"{strategy_id} signals must be unique and increasing")
    missing = REQUIRED_SIGNAL_COLUMNS.difference(signals.columns)
    if missing:
        raise ValueError(f"{strategy_id} signals missing columns: {', '.join(sorted(missing))}")

    expected = COMPONENTS[strategy_id]
    configured_target = candidate["config"].get("target_r")
    if (not isinstance(configured_target, (int, float))
            or not math.isfinite(float(configured_target))
            or float(configured_target) != expected["target_r"]):
        raise ValueError(
            f"{strategy_id} target changed from frozen {expected['target_r']:g}R"
        )

    normalized = signals.copy()
    normalized.index = normalized.index.tz_convert("UTC").as_unit("ns")
    if not normalized.empty:
        if np.any(normalized.index.asi8 % 60_000_000_000):
            raise ValueError(f"{strategy_id} signals must be minute aligned")
        sides = pd.to_numeric(normalized["side"], errors="coerce")
        if sides.isna().any() or not sides.isin((-1, 1)).all():
            raise ValueError(f"{strategy_id} signals contain an invalid side")
        available = pd.DatetimeIndex(
            pd.to_datetime(normalized["source_available_at"], utc=True)
        ).as_unit("ns")
        signal_times = pd.DatetimeIndex(
            pd.to_datetime(normalized["signal_time"], utc=True)
        ).as_unit("ns")
        if available.isna().any() or signal_times.isna().any():
            raise ValueError(f"{strategy_id} signal timestamps cannot be missing")
        if np.any(available.asi8 > normalized.index.asi8):
            raise ValueError(f"{strategy_id} signal references future source availability")
        if np.any(signal_times.asi8 > normalized.index.asi8):
            raise ValueError(f"{strategy_id} signal_time is after its prospective fill")
    normalized["strategy_id"] = strategy_id
    normalized["regime_id"] = expected["regime_id"]
    normalized["target_r"] = expected["target_r"]
    normalized.index.name = "prospective_fill_time"

    attributed = {
        key: value for key, value in candidate.items() if key != "_execution_cache"
    }
    attributed["signals"] = normalized
    attributed["config"] = deepcopy(candidate["config"])
    attributed["config"].update(
        strategy_id=strategy_id,
        regime_id=expected["regime_id"],
        frozen_portfolio_experiment=EXPERIMENT_ID,
    )
    attributed["diagnostics"] = dict(candidate.get("diagnostics", {}))
    attributed["diagnostics"]["portfolio_attributed_intents"] = len(normalized)
    return attributed


def build_components(market: dict) -> dict:
    """Build and attribute exactly the five frozen component candidates once."""
    raw = _raw_components(market)
    if set(raw) != set(COMPONENTS):
        raise ValueError("Portfolio component set differs from the frozen specification")
    return {
        strategy_id: _normalize_component(strategy_id, raw[strategy_id])
        for strategy_id in COMPONENTS
    }


def _minute_opens(market: dict) -> pd.Series:
    if "minute" not in market or not isinstance(market["minute"], pd.DataFrame):
        raise ValueError("Portfolio routing requires the native minute frame")
    minute = market["minute"]
    if "open" not in minute:
        raise ValueError("Minute frame has no open column")
    if (not isinstance(minute.index, pd.DatetimeIndex) or minute.index.tz is None
            or minute.index.has_duplicates or not minute.index.is_monotonic_increasing):
        raise ValueError("Minute opens must have a unique increasing timezone-aware index")
    opens = pd.to_numeric(minute["open"], errors="coerce").astype(float).copy()
    if (~np.isfinite(opens.to_numpy()) | (opens.to_numpy() <= 0)).any():
        raise ValueError("Minute opens must be finite and positive")
    opens.index = opens.index.tz_convert("UTC").as_unit("ns")
    return opens


def _planned_loss(row: pd.Series, minute_open: float) -> dict:
    """Mirror the suite engine's baseline one-contract entry/stop accounting."""
    result = {
        "minute_open": np.nan,
        "planned_entry_fill": np.nan,
        "planned_stop": np.nan,
        "planned_stop_distance_points": np.nan,
        "planned_one_contract_loss": np.nan,
        "planning_status": "missing_entry_open",
    }
    if not math.isfinite(minute_open) or minute_open <= 0:
        return result

    side = int(row["side"])
    fill = tick(minute_open + side * BASELINE_SLIPPAGE, up=side > 0)
    result.update(minute_open=minute_open, planned_entry_fill=fill)
    stop_distance = row.get("stop_distance", np.nan)
    absolute_stop = row.get("stop", np.nan)
    try:
        if pd.notna(stop_distance):
            specified = float(stop_distance)
            if not math.isfinite(specified) or specified <= 0:
                result["planning_status"] = "invalid_stop_distance"
                return result
            raw_stop = fill - side * specified
        elif pd.notna(absolute_stop):
            specified_stop = float(absolute_stop)
            if not math.isfinite(specified_stop):
                result["planning_status"] = "invalid_absolute_stop"
                return result
            if (minute_open - specified_stop) * side <= 0:
                result["planning_status"] = "invalid_at_entry_open"
                return result
            raw_stop = specified_stop
        else:
            result["planning_status"] = "missing_stop"
            return result
    except (TypeError, ValueError, OverflowError):
        result["planning_status"] = "invalid_stop"
        return result

    planned_stop = tick(raw_stop, up=side < 0)
    distance = (fill - planned_stop) * side
    if not math.isfinite(distance) or distance <= 0:
        result["planning_status"] = "nonpositive_planned_risk"
        return result
    loss = (
        distance * DOLLARS_PER_POINT
        + BASELINE_SLIPPAGE * DOLLARS_PER_POINT
        + 2 * COMMISSION_PER_SIDE
    )
    result.update(
        planned_stop=planned_stop,
        planned_stop_distance_points=round(distance, 8),
        planned_one_contract_loss=round(loss, 8),
        planning_status="planned",
    )
    return result


def _audit_row(row: pd.Series, plan: dict, contender_count: int,
               disposition: str, reason: str, selected: str | None) -> dict:
    return {
        "strategy_id": row["strategy_id"],
        "regime_id": row["regime_id"],
        "side": int(row["side"]),
        "target_r": float(row["target_r"]),
        "instrument_id": row["instrument_id"],
        "entry_reason": row["entry_reason"],
        **plan,
        "contender_count": contender_count,
        "disposition": disposition,
        "reason": reason,
        "selected_strategy_id": selected,
    }


def route_components(market: dict, components: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Resolve simultaneous component intents without using performance data."""
    if set(components) != set(COMPONENTS):
        raise ValueError("Router requires exactly the five frozen components")
    opens = _minute_opens(market)
    frames = [components[strategy_id]["signals"] for strategy_id in COMPONENTS]
    intents = pd.concat(frames, axis=0, sort=False).sort_index(kind="mergesort")

    selected_rows = []
    audit_rows = []
    audit_times = []
    opposite_times = same_times = invalid_plans = missing_opens = 0

    for stamp, contenders in intents.groupby(level=0, sort=True):
        contenders = contenders.sort_values("strategy_id", kind="mergesort")
        count = len(contenders)
        open_value = float(opens.loc[stamp]) if stamp in opens.index else math.nan
        planned = {}
        for _, row in contenders.iterrows():
            strategy_id = str(row["strategy_id"])
            if strategy_id in planned:
                raise ValueError(
                    f"{strategy_id} emitted duplicate intents at {stamp.isoformat()}"
                )
            planned[strategy_id] = _planned_loss(row, open_value)
        missing_opens += sum(plan["planning_status"] == "missing_entry_open"
                             for plan in planned.values())
        invalid_plans += sum(plan["planning_status"] not in ("planned", "missing_entry_open")
                             for plan in planned.values())

        if contenders["side"].nunique() > 1:
            opposite_times += 1
            for _, row in contenders.iterrows():
                sid = str(row["strategy_id"])
                audit_rows.append(_audit_row(
                    row, planned[sid], count, "suppressed",
                    "simultaneous_opposite_sides", None,
                ))
                audit_times.append(stamp)
            continue

        if count > 1:
            same_times += 1
        ranked = []
        for _, row in contenders.iterrows():
            sid = str(row["strategy_id"])
            loss = planned[sid]["planned_one_contract_loss"]
            ranked.append((float(loss) if math.isfinite(loss) else math.inf, sid, row))
        ranked.sort(key=lambda item: (item[0], item[1]))
        best_loss, winner_id, winner = ranked[0]
        tied = sum(item[0] == best_loss for item in ranked) > 1
        if count == 1:
            winner_reason = "sole_intent"
        elif tied:
            winner_reason = "same_direction_lexical_tiebreak"
        else:
            winner_reason = "same_direction_lowest_planned_loss"

        selected = winner.to_dict()
        winner_plan = planned[winner_id]
        selected.update({
            "router_minute_open": winner_plan["minute_open"],
            "router_planned_entry_fill": winner_plan["planned_entry_fill"],
            "router_planned_stop": winner_plan["planned_stop"],
            "router_planned_stop_distance_points": winner_plan["planned_stop_distance_points"],
            "planned_one_contract_loss": winner_plan["planned_one_contract_loss"],
            "router_planning_status": winner_plan["planning_status"],
            "router_contender_count": count,
            "router_selection_reason": winner_reason,
            "router_tie_break": winner_reason,
            "_prospective_fill_time": stamp,
        })
        selected_rows.append(selected)

        for loss, sid, row in ranked:
            if sid == winner_id:
                disposition, reason = "selected", winner_reason
            elif loss == best_loss:
                disposition, reason = "suppressed", "same_direction_lexical_tiebreak_lost"
            else:
                disposition, reason = "suppressed", "higher_planned_one_contract_loss"
            audit_rows.append(_audit_row(
                row, planned[sid], count, disposition, reason, winner_id,
            ))
            audit_times.append(stamp)

    if selected_rows:
        signals = pd.DataFrame(selected_rows)
        signals.index = pd.DatetimeIndex(
            pd.to_datetime(signals.pop("_prospective_fill_time"), utc=True),
            name="prospective_fill_time",
        ).as_unit("ns")
        signals = signals.sort_index(kind="mergesort")
    else:
        columns = list(dict.fromkeys(
            [column for frame in frames for column in frame.columns]
            + ROUTER_SIGNAL_COLUMNS
        ))
        signals = pd.DataFrame(
            columns=columns,
            index=pd.DatetimeIndex([], tz="UTC", name="prospective_fill_time"),
        )
    if signals.index.has_duplicates or not signals.index.is_monotonic_increasing:
        raise AssertionError("Router failed to produce unique increasing signals")

    if audit_rows:
        audit = pd.DataFrame(audit_rows, columns=AUDIT_COLUMNS)
        audit.index = pd.DatetimeIndex(
            pd.to_datetime(audit_times, utc=True), name="prospective_fill_time"
        ).as_unit("ns")
        audit = audit.sort_index(kind="mergesort")
    else:
        audit = pd.DataFrame(
            columns=AUDIT_COLUMNS,
            index=pd.DatetimeIndex([], tz="UTC", name="prospective_fill_time"),
        )

    diagnostics = {
        "component_intents": {sid: len(components[sid]["signals"]) for sid in COMPONENTS},
        "total_component_intents": len(intents),
        "selected_intents": len(signals),
        "suppressed_intents": len(intents) - len(signals),
        "opposite_conflict_timestamps": opposite_times,
        "same_direction_conflict_timestamps": same_times,
        "missing_entry_open_intents": missing_opens,
        "invalid_planned_loss_intents": invalid_plans,
    }
    return signals, audit, diagnostics


def build_portfolio(market: dict) -> dict:
    """Return the frozen composite candidate and its attributed components."""
    components = build_components(market)
    signals, audit, diagnostics = route_components(market, components)
    config = {
        "strategy_id": EXPERIMENT_ID,
        "name": "Five-regime shared MGC portfolio",
        "version": "1.0",
        "signal_timeframe": "mixed completed 5m and 15m",
        "entry_timezone": NY,
        "entry_start_minute": 420,
        "entry_end_minute": 660,
        "max_entries_per_ny_session": 3,
        "one_per_direction": False,
        "target_r": None,
        "target_r_mode": "required per signal row",
        "position_limit": 1,
        "component_ids": list(COMPONENTS),
        "simultaneous_opposite_signals": "reject all",
        "simultaneous_same_direction_signals": (
            "lowest baseline cost-inclusive one-contract planned loss; strategy_id ascending tie-break"
        ),
        "router_costs": {
            "commission_per_contract_per_side": COMMISSION_PER_SIDE,
            "slippage_points_per_side": BASELINE_SLIPPAGE,
            "dollars_per_point": DOLLARS_PER_POINT,
        },
    }
    diagnostics["shared_session_entry_cap"] = 3
    return {
        "signals": signals,
        "config": config,
        "diagnostics": diagnostics,
        "suppression_audit": audit,
        "components": components,
        "component_diagnostics": {
            sid: dict(candidate.get("diagnostics", {}))
            for sid, candidate in components.items()
        },
    }

