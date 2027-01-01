"""Frozen C01 pre-New-York momentum signals and retrospective coverage.

This module contains no networking, execution, or account state.  Native hourly
bars are indexed by ``available_at``.  The C01 decision is made from exactly the
five completed bars beginning 02:00 through 06:00 New York; the prospective
minute-open fill is delayed until 07:01.  The coverage table is a retrospective
research qualification and must not be interpreted as a live trading filter.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


NY = "America/New_York"
STRATEGY_ID = "C01_PRENY_MOMENTUM_V1"
VERSION = "pre-ny-5h-momentum-v1"
CACHE_START_DATE = "2021-10-14"
CACHE_END_DATE_EXCLUSIVE = "2026-10-14"
SIGNAL_COLUMNS = [
    "side", "stop", "stop_distance", "hold_minutes", "entry_reason",
    "instrument_id", "signal_time", "source_available_at",
]


def _hourly_frame(market: dict) -> pd.DataFrame:
    """Return a validated copy of the native hourly availability frame."""
    if "1h" not in market:
        raise ValueError("C01 requires the native 1h market frame")
    frame = market["1h"].copy()
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
        raise ValueError("C01 hourly bars require a timezone-aware availability index")
    if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError("C01 hourly availability must be unique and increasing")
    required = {
        "bar_start", "bar_end", "available_at", "open", "close", "atr14",
        "instrument_id", "eligible", "segment",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError("C01 hourly frame is missing: " + ", ".join(sorted(missing)))

    frame.index = frame.index.tz_convert("UTC").as_unit("ns")
    for column in ("bar_start", "bar_end", "available_at"):
        frame[column] = pd.to_datetime(frame[column], utc=True).dt.as_unit("ns")
    available = pd.DatetimeIndex(frame.available_at)
    if not np.array_equal(available.asi8, frame.index.asi8):
        raise ValueError("C01 hourly index must equal available_at")
    if not ((frame.bar_start < frame.bar_end) &
            (frame.available_at >= frame.bar_end)).all():
        raise ValueError("C01 hourly bars have invalid completion times")
    return frame


def _config() -> dict:
    return {
        "strategy_id": STRATEGY_ID,
        "name": "Pre-New-York five-hour momentum continuation",
        "version": VERSION,
        "signal_timeframe": "native 1h",
        "entry_timezone": NY,
        "entry_start_minute": 7 * 60 + 1,
        "entry_end_minute": 7 * 60 + 2,
        "max_entries_per_ny_session": 1,
        "max_filled_entries_per_session": 1,
        "one_per_direction": False,
        "hold_minutes": 120,
        "target_r": 1.0,
        "parameters": {
            "context_start_minute": 2 * 60,
            "context_bars": 5,
            "momentum_atr_threshold": 1.0,
            "atr_length": 14,
            "stop_atr_multiple": 1.0,
            "decision_latency_minutes": 1,
        },
        "completion_assumption": (
            "native hourly available_at equals bar_end; an additional one-minute "
            "decision latency places the prospective fill at 07:01 New York"
        ),
    }


def _expected_starts(day: pd.Timestamp) -> pd.DatetimeIndex:
    local_start = (pd.Timestamp(day).normalize() + pd.Timedelta(hours=2)).tz_localize(NY)
    return pd.date_range(local_start, periods=5, freq="h").tz_convert("UTC").as_unit("ns")


def _contexts(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build valid opportunities and an audit row for every observed 06:00 bar."""
    starts = pd.DatetimeIndex(frame.bar_start)
    local_starts = starts.tz_convert(NY)
    latest_positions = np.flatnonzero(
        (local_starts.dayofweek < 5) &
        (local_starts.hour == 6) &
        (local_starts.minute == 0) &
        (local_starts.second == 0) &
        (local_starts.microsecond == 0)
    )
    audits: list[dict] = []
    opportunities: list[dict] = []

    for position in latest_positions:
        local_day = local_starts[position].tz_localize(None).normalize()
        expected_starts = _expected_starts(local_day)
        expected_ends = expected_starts + pd.Timedelta(hours=1)
        decision_time = expected_ends[-1]
        fill_time = decision_time + pd.Timedelta(minutes=1)
        block = frame.iloc[max(0, position - 4):position + 1]
        reasons: list[str] = []

        exact_starts = len(block) == 5 and np.array_equal(
            pd.DatetimeIndex(block.bar_start).asi8, expected_starts.asi8)
        exact_ends = len(block) == 5 and np.array_equal(
            pd.DatetimeIndex(block.bar_end).asi8, expected_ends.asi8)
        exact_availability = len(block) == 5 and np.array_equal(
            block.index.asi8, expected_ends.asi8)
        if not exact_starts:
            reasons.append("missing_or_misaligned_hourly_starts")
        if not exact_ends:
            reasons.append("missing_or_misaligned_hourly_ends")
        if not exact_availability:
            reasons.append("missing_or_delayed_hourly_availability")

        valid = (block.eligible.fillna(False).astype(bool)
                 if "eligible" in block else pd.Series(False, index=block.index))
        if len(block) != 5 or not bool(valid.all()):
            reasons.append("ineligible_hourly_context")
        instrument_complete = len(block) == 5 and bool(block.instrument_id.notna().all())
        segment_complete = len(block) == 5 and bool(block.segment.notna().all())
        instruments = sorted({int(value) for value in block.instrument_id.dropna().tolist()})
        segments = sorted({str(value) for value in block.segment.dropna().tolist()})
        if not instrument_complete or len(instruments) != 1 or instruments[0] <= 0:
            reasons.append("missing_or_multiple_instruments")
        if not segment_complete or len(segments) != 1:
            reasons.append("missing_or_multiple_segments")

        first_open = float(block.open.iloc[0]) if len(block) == 5 else math.nan
        latest_close = float(block.close.iloc[-1]) if len(block) else math.nan
        atr = float(block.atr14.iloc[-1]) if len(block) else math.nan
        prices_valid = (math.isfinite(first_open) and first_open > 0 and
                        math.isfinite(latest_close) and latest_close > 0)
        if not prices_valid:
            reasons.append("invalid_context_prices")
        if not math.isfinite(atr) or atr <= 0:
            reasons.append("invalid_latest_atr14")

        move = latest_close - first_open if prices_valid else math.nan
        multiple = move / atr if prices_valid and math.isfinite(atr) and atr > 0 else math.nan
        side = 1 if math.isfinite(multiple) and multiple >= 1.0 else (
            -1 if math.isfinite(multiple) and multiple <= -1.0 else 0)
        # Keep each reason once while preserving the order in which checks ran.
        reasons = list(dict.fromkeys(reasons))
        ready = not reasons
        row = {
            "date": local_day.strftime("%Y-%m-%d"),
            "ready": ready,
            "reason": "ready" if ready else "|".join(reasons),
            "decision_time": decision_time,
            "prospective_fill_time": fill_time,
            "source_available_at": frame.index[position],
            "matched_hourly_bars": len(block),
            "instrument_ids": "|".join(map(str, instruments)),
            "segments": "|".join(segments),
            "instrument_id": instruments[0] if len(instruments) == 1 else np.nan,
            "segment": block.segment.iloc[-1] if len(block) else np.nan,
            "first_open": first_open,
            "latest_close": latest_close,
            "move_points": move,
            "atr14_points": atr,
            "move_atr_multiple": multiple,
            "strategy_side": side if ready else 0,
            "qualifies": bool(ready and side != 0),
        }
        audits.append(row)
        if ready:
            opportunities.append(row.copy())

    columns = [
        "date", "ready", "reason", "decision_time", "prospective_fill_time",
        "source_available_at", "matched_hourly_bars", "instrument_ids", "segments",
        "instrument_id", "segment", "first_open", "latest_close", "move_points",
        "atr14_points", "move_atr_multiple", "strategy_side", "qualifies",
    ]
    audit = pd.DataFrame(audits, columns=columns)
    opportunity = pd.DataFrame(opportunities, columns=columns)
    if not opportunity.empty:
        opportunity.index = pd.DatetimeIndex(
            opportunity.prospective_fill_time, name="fill_time"
        ).tz_convert("UTC").as_unit("ns")
    else:
        opportunity.index = pd.DatetimeIndex([], tz="UTC", name="fill_time")
    return opportunity, audit


def _signals(opportunities: pd.DataFrame, sides: pd.Series, reason: str) -> pd.DataFrame:
    chosen = opportunities.loc[sides.ne(0)].copy()
    if chosen.empty:
        return pd.DataFrame(index=chosen.index, columns=SIGNAL_COLUMNS).astype({"side": "int64"})
    selected_sides = sides.loc[chosen.index].astype("int64")
    out = pd.DataFrame(index=chosen.index)
    out["side"] = selected_sides
    out["stop"] = np.nan
    out["stop_distance"] = chosen.atr14_points.astype(float)
    out["hold_minutes"] = 120
    out["entry_reason"] = reason
    out["instrument_id"] = chosen.instrument_id.astype("int64")
    out["signal_time"] = pd.DatetimeIndex(chosen.decision_time)
    out["source_available_at"] = pd.DatetimeIndex(chosen.source_available_at)
    return out[SIGNAL_COLUMNS]


def build_c01(market: dict) -> dict:
    """Return the frozen directional C01 candidate and complete context audit."""
    hourly = _hourly_frame(market)
    opportunities, audit = _contexts(hourly)
    sides = opportunities.strategy_side.astype("int64")
    signals = _signals(opportunities, sides, "C01 five-hour move reached +/-1 hourly ATR14")
    config = _config()
    diagnostics = {
        "observed_0600_context_rows": len(audit),
        "ready_opportunities": len(opportunities),
        "rejected_contexts": int((~audit.ready).sum()) if len(audit) else 0,
        "signals": len(signals),
        "no_trade_below_threshold": int((opportunities.strategy_side == 0).sum()),
        "long_signals": int((signals.side == 1).sum()) if len(signals) else 0,
        "short_signals": int((signals.side == -1).sum()) if len(signals) else 0,
    }
    return {
        "signals": signals,
        "config": config,
        "diagnostics": diagnostics,
        "opportunities": opportunities,
        "context_audit": audit,
    }


def _forced_from_base(base: dict, side: int) -> dict:
    if side not in (-1, 1):
        raise ValueError("Forced C01 side must be -1 or 1")
    opportunities = base["opportunities"]
    sides = pd.Series(side, index=opportunities.index, dtype="int64")
    label = "long" if side == 1 else "short"
    signals = _signals(opportunities, sides, f"C01 randomized-control forced {label}")
    config = dict(base["config"])
    config.update(strategy_id=f"{STRATEGY_ID}_FORCED_{label.upper()}",
                  name=f"C01 all-opportunity forced {label} control surface")
    return {
        "signals": signals,
        "config": config,
        "diagnostics": {
            "ready_opportunities": len(opportunities),
            "signals": len(signals),
            "forced_side": side,
            "research_control_only": True,
        },
        "opportunities": opportunities.copy(),
        "context_audit": base["context_audit"].copy(),
    }


def build_forced_candidate(market: dict, side: int) -> dict:
    """Build one all-opportunity directional surface for randomized controls."""
    return _forced_from_base(build_c01(market), side)


def build_forced_candidates(market: dict) -> dict[str, dict]:
    """Build matched long and short outcome surfaces without duplicate analysis."""
    base = build_c01(market)
    return {
        "long": _forced_from_base(base, 1),
        "short": _forced_from_base(base, -1),
    }


def _derived_minute_segments(minute: pd.DataFrame) -> pd.Series:
    """Derive continuity IDs when the execution cache has no segment column."""
    if "segment" in minute:
        return minute.segment.copy()
    if minute.empty:
        return pd.Series([], index=minute.index, dtype="int64")
    ids = minute.instrument_id.to_numpy()
    eligible = minute.eligible.fillna(False).astype(bool).to_numpy()
    consecutive = np.r_[False, np.diff(minute.index.asi8) == 60_000_000_000]
    same_contract = np.r_[False, ids[1:] == ids[:-1]]
    both_eligible = np.r_[False, eligible[1:] & eligible[:-1]]
    reset = ~(consecutive & same_contract & both_eligible)
    return pd.Series(np.cumsum(reset), index=minute.index, dtype="int64")


def build_cycle01_coverage(
    minute: pd.DataFrame,
    start_date: str = CACHE_START_DATE,
    end_date_exclusive: str = CACHE_END_DATE_EXCLUSIVE,
) -> pd.DataFrame:
    """Audit exact 02:00--09:01 New York execution coverage for each weekday.

    The 09:01 endpoint is included because a 07:01 entry with a 120-minute hold
    exits at that minute open.  This qualification looks into the future from an
    entry decision, so reports must label it as retrospective selection.
    """
    if not isinstance(minute.index, pd.DatetimeIndex) or minute.index.tz is None:
        raise ValueError("C01 coverage requires a timezone-aware minute-open index")
    if minute.index.has_duplicates or not minute.index.is_monotonic_increasing:
        raise ValueError("C01 coverage minutes must be ordered and unique")
    if not minute.index.equals(minute.index.floor("min")):
        raise ValueError("C01 coverage requires exact minute-open timestamps")
    required = {"instrument_id", "eligible", "provider_quality_flagged"}
    missing = required.difference(minute.columns)
    if missing:
        raise ValueError("C01 coverage minute frame is missing: " + ", ".join(sorted(missing)))
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date_exclusive)
    if start.tz is not None or end.tz is not None or start >= end:
        raise ValueError("C01 coverage date bounds must be ordered timezone-naive dates")

    work = minute.copy()
    # ``DatetimeIndex.asi8`` follows the index's storage unit in recent pandas.
    # Normalize before checking one-minute nanosecond differences so an otherwise
    # valid microsecond-backed synthetic/cache index is not split on every row.
    work.index = work.index.tz_convert("UTC").as_unit("ns")
    work["_cycle01_segment"] = _derived_minute_segments(work).to_numpy()
    local = work.index.tz_convert(NY)
    labels = local.strftime("%Y-%m-%d")
    clocks = local.hour * 60 + local.minute
    selected = (local.dayofweek < 5) & (clocks >= 2 * 60) & (clocks <= 9 * 60 + 1)
    groups = work.loc[selected].groupby(labels[selected], sort=False)
    dates = pd.date_range(start, end, inclusive="left", freq="B")
    rows: list[dict] = []

    for day in dates:
        label = day.strftime("%Y-%m-%d")
        window_start = (day + pd.Timedelta(hours=2)).tz_localize(NY).tz_convert("UTC")
        window_end = (day + pd.Timedelta(hours=9, minutes=1)).tz_localize(NY).tz_convert("UTC")
        expected = pd.date_range(window_start, window_end, freq="min", inclusive="both")
        subset = groups.get_group(label) if label in groups.indices else work.iloc[:0]
        missing_minutes = len(expected.difference(subset.index))
        extra_minutes = len(subset.index.difference(expected))
        observed_minutes = len(subset.index.intersection(expected))
        instruments = sorted({int(value) for value in subset.instrument_id.dropna().tolist()})
        segments = sorted({str(value) for value in subset._cycle01_segment.dropna().tolist()})
        contract_transitions = int(
            subset.instrument_id.ne(subset.instrument_id.shift()).iloc[1:].sum()
        ) if len(subset) else 0
        segment_transitions = int(
            subset._cycle01_segment.ne(subset._cycle01_segment.shift()).iloc[1:].sum()
        ) if len(subset) else 0
        provider = int(subset.provider_quality_flagged.fillna(True).astype(bool).sum())
        ineligible = int((~subset.eligible.fillna(False).astype(bool)).sum())
        reasons: list[str] = []
        if missing_minutes:
            reasons.append("missing_or_no_trade_minutes")
        if extra_minutes:
            reasons.append("off_grid_minutes")
        if len(instruments) != 1 or (instruments and instruments[0] <= 0):
            reasons.append("missing_or_multiple_contracts")
        if len(segments) != 1:
            reasons.append("missing_or_multiple_segments")
        if contract_transitions:
            reasons.append("contract_transition")
        if segment_transitions:
            reasons.append("segment_transition")
        if provider:
            reasons.append("provider_dataset_quality_flag")
        if ineligible:
            reasons.append("ineligible_execution_minutes")
        reasons = list(dict.fromkeys(reasons))
        rows.append({
            "date": label,
            "eligible": not reasons,
            "expected_minutes": len(expected),
            "observed_minutes": observed_minutes,
            "missing_minutes": missing_minutes,
            "extra_minutes": extra_minutes,
            "contracts": len(instruments),
            "instrument_ids": "|".join(map(str, instruments)),
            "contract_transitions": contract_transitions,
            "segments": len(segments),
            "segment_ids": "|".join(segments),
            "segment_transitions": segment_transitions,
            "provider_flagged_minutes": provider,
            "ineligible_minutes": ineligible,
            "reason": "complete_same_contract_strategy_window" if not reasons else "|".join(reasons),
            "window_start": window_start,
            "window_end": window_end,
            "retrospective_selection": True,
        })
    return pd.DataFrame(rows)


def cycle01_eligible_dates(coverage: pd.DataFrame) -> frozenset[str]:
    """Return the accepted civil-date labels from a C01 coverage audit."""
    required = {"date", "eligible"}
    if not required.issubset(coverage.columns):
        raise ValueError("Coverage table requires date and eligible columns")
    return frozenset(coverage.loc[coverage.eligible.astype(bool), "date"].astype(str))


def combine_cycle01_coverage(minute_coverage: pd.DataFrame,
                             context_audit: pd.DataFrame) -> pd.DataFrame:
    """Apply every frozen C01 eligibility rule to one auditable date table.

    The minute window and five-hour context are independent requirements.  A
    missing 06:00 hourly row therefore remains an explicit rejection instead
    of silently appearing as an eligible zero-signal day.  The hourly contract
    must also match the single execution contract in the minute window.
    """
    minute_required = {"date", "eligible", "reason", "contracts", "instrument_ids"}
    context_required = {
        "date", "ready", "reason", "instrument_id", "segment",
        "decision_time", "prospective_fill_time", "atr14_points",
    }
    if not minute_required.issubset(minute_coverage):
        raise ValueError("Minute coverage is missing C01 qualification columns")
    if not context_required.issubset(context_audit):
        raise ValueError("Hourly context audit is missing C01 qualification columns")
    minute = minute_coverage.copy()
    context = context_audit.copy()
    minute["date"] = minute.date.astype(str)
    context["date"] = context.date.astype(str)
    if minute.date.duplicated().any() or context.date.duplicated().any():
        raise ValueError("C01 qualification tables require one row per civil date")
    minute = minute.rename(columns={"eligible": "minute_eligible",
                                    "reason": "minute_reason"})
    hourly = context[["date", "ready", "reason", "instrument_id", "segment",
                      "decision_time", "prospective_fill_time", "atr14_points"]].rename(
        columns={"ready": "hourly_ready", "reason": "hourly_reason",
                 "instrument_id": "hourly_instrument_id",
                 "segment": "hourly_segment"})
    result = minute.merge(hourly, on="date", how="left", validate="one_to_one")
    result["hourly_context_observed"] = result.hourly_ready.notna()
    result["hourly_ready"] = result.hourly_ready.fillna(False).astype(bool)
    result["hourly_reason"] = result.hourly_reason.fillna("missing_0600_hourly_context")
    minute_id = pd.to_numeric(
        result.instrument_ids.where(result.contracts.eq(1)), errors="coerce")
    hourly_id = pd.to_numeric(result.hourly_instrument_id, errors="coerce")
    result["hourly_minute_instrument_match"] = (
        result.hourly_ready & minute_id.notna() & hourly_id.notna() & minute_id.eq(hourly_id)
    )
    result["eligible"] = (
        result.minute_eligible.astype(bool) & result.hourly_ready &
        result.hourly_minute_instrument_match
    )
    reasons = []
    for row in result.itertuples(index=False):
        parts = []
        if not bool(row.minute_eligible):
            parts.append("minute:" + str(row.minute_reason))
        if not bool(row.hourly_ready):
            parts.append("hourly:" + str(row.hourly_reason))
        elif not bool(row.hourly_minute_instrument_match):
            parts.append("hourly_minute_instrument_mismatch")
        reasons.append("complete_minute_and_hourly_context" if not parts else "|".join(parts))
    result["reason"] = reasons
    return result

