"""Causal structured-discretion overlay for the MNQ precision candidate.

Human discretion cannot be replayed honestly unless its observations and
choices are explicit.  This module implements the frozen, pre-result V1 rules.
It performs no file I/O and never uses outcome fields in its score.
"""
from __future__ import annotations

import math
from typing import Final

import numpy as np
import pandas as pd

from experiments.mnq_frequent_base import (
    CASH_MOMENTUM,
    NEW_YORK,
    TREND_PULLBACK,
    _minute_touch_state,
    route_candidates,
)
from experiments.mnq_precision_frontier import (
    REENTRY_DELAY_MINUTES,
    PrecisionConfig,
    filter_config,
    validate_pool,
)


PROTOCOL_ID: Final = "MNQ_STRUCTURED_DISCRETION_V1"
SLIPPAGE_POINTS_PER_SIDE: Final = 0.25
TREND_REQUIRED_SCORE: Final = 4
TREND_MAX_SCORE: Final = 5
CASH_REQUIRED_SCORE: Final = 3
CASH_MAX_SCORE: Final = 4
VOLATILITY_RATIO_MIN: Final = 0.75
VOLATILITY_RATIO_MAX: Final = 1.75
TREND_MAX_EMA_DISTANCE_ATR: Final = 0.75
TREND_MIN_PLANNED_RISK_ATR: Final = 0.65
TREND_MAX_PLANNED_RISK_ATR: Final = 1.50
LEVEL_MIN_DISTANCE_R: Final = 1.25
CASH_MAX_VWAP_DISTANCE_ATR: Final = 1.50
SIGNAL_ATR_MEDIAN_LOOKBACK: Final = 240
CONTEXT_ATR_MEDIAN_LOOKBACK: Final = 20
CONTEXT_EMA_SLOPE_LAG: Final = 3

PROTOCOL: Final = {
    "protocol_id": PROTOCOL_ID,
    "base": (
        "original precision-frontier monthly-selected configuration; apply "
        "overlay after config filtering and before routing"
    ),
    "trend": {
        "required_score": 4,
        "maximum_score": 5,
        "mandatory": ("completed_15m_alignment", "planned_entry_quality"),
        "signal_volatility": "ATR14 / full prior-240 ATR14 median in [0.75,1.75]",
        "planned_entry": "signal close + side*0.25 points",
        "planned_entry_quality": (
            "trend side of signal EMA20; <=0.75 ATR from EMA20; structural "
            "stop risk in [0.65,1.50] ATR"
        ),
        "level_clearance": (
            "latest observed complete 390-minute RTH within 5 days, prior "
            "eligible futures day, and latest week with >=3 eligible observed "
            "sessions; next level absent or >=1.25 planned R"
        ),
        "rth_calendar_limitation": (
            "an entirely absent prior RTH cannot be distinguished here from "
            "a scheduled closure"
        ),
        "weekly_calendar_limitation": (
            ">=3 eligible observed sessions is not proof of exchange-calendar "
            "completeness"
        ),
    },
    "cash": {
        "mandatory": "cash_confirmed",
        "required_score": 3,
        "maximum_score": 4,
        "context_as_of": "decision_available_at (15:29 ET)",
        "momentum": (
            "complete same-contract eligible [14:59,15:29) ET block; "
            "side*(last close-first open)>0"
        ),
    },
    "execution": {
        "contracts": 1,
        "original_exits": True,
        "reentry_delay_minutes": REENTRY_DELAY_MINUTES,
        "round_trip_costs": (2.0, 3.0, 5.0),
    },
}

CONTEXT_COLUMNS: Final = {
    "context_asof_time", "context_15m_available_at", "context_15m_quality",
    "context_15m_close", "context_15m_ema20", "context_15m_ema50",
    "context_15m_ema20_lag3", "context_15m_atr14",
    "context_15m_atr_median20", "signal_feature_available_at",
    "discretion_signal_quality", "discretion_signal_close",
    "discretion_signal_ema20", "discretion_signal_atr14",
    "discretion_signal_atr_median240", "structural_stop", "planned_entry",
    "planned_risk_points", "rth_level_available_at", "rth_level_quality",
    "rth_high", "rth_low", "daily_level_available_at",
    "daily_level_quality", "daily_high", "daily_low",
    "weekly_level_available_at", "weekly_level_quality", "weekly_high",
    "weekly_low", "level_context_quality", "has_level_ahead",
    "nearest_level_ahead", "level_distance_points", "level_distance_r",
    "cash_30m_available_at", "cash_30m_quality", "cash_30m_move",
    "cash_confirmation_available_at", "applicable_context_complete",
    "discretion_available_at",
}


def _require(frame: pd.DataFrame, columns: set[str], label: str) -> None:
    missing = sorted(columns - set(frame.columns))
    if missing:
        raise ValueError(f"{label} missing columns: {missing}")


def _as_bool(values: pd.Series, label: str) -> pd.Series:
    if pd.api.types.is_bool_dtype(values):
        return values.fillna(False).astype(bool)
    if pd.api.types.is_numeric_dtype(values):
        numeric = pd.to_numeric(values, errors="coerce")
        if not numeric.dropna().isin((0, 1)).all():
            raise ValueError(f"{label} must be boolean")
        return numeric.fillna(0).astype(bool)
    normalized = values.astype("string").str.strip().str.lower()
    valid = normalized.isin(("true", "false", "1", "0")) | normalized.isna()
    if not valid.all():
        raise ValueError(f"{label} must be boolean")
    return normalized.isin(("true", "1")).fillna(False)


def _validate_market(
    frame: pd.DataFrame,
    *,
    label: str,
    required: set[str],
) -> pd.DataFrame:
    _require(frame, required | {"instrument_id", "eligible"}, label)
    if (
        not isinstance(frame.index, pd.DatetimeIndex)
        or frame.index.tz is None
        or frame.empty
        or frame.index.has_duplicates
        or not frame.index.is_monotonic_increasing
    ):
        raise ValueError(
            f"{label} needs a nonempty unique increasing timezone-aware index"
        )
    result = frame.copy()
    result.index = result.index.tz_convert("UTC").as_unit("ns")
    result["instrument_id"] = pd.to_numeric(
        result.instrument_id, errors="raise"
    ).astype("int64")
    result["eligible"] = _as_bool(result.eligible, f"{label}.eligible")
    return result


def align_by_contract(
    targets: pd.DataFrame,
    context: pd.DataFrame,
    *,
    max_age_days: int,
) -> pd.DataFrame:
    """Backward availability join by contract, retaining invalid blockers."""
    if max_age_days <= 0:
        raise ValueError("max_age_days must be positive")
    _require(targets, {"instrument_id"}, "alignment targets")
    _require(context, {"instrument_id"}, "alignment context")
    if not isinstance(targets.index, pd.DatetimeIndex) or targets.index.tz is None:
        raise ValueError("alignment targets need a timezone-aware index")
    if not isinstance(context.index, pd.DatetimeIndex) or context.index.tz is None:
        raise ValueError("alignment context needs a timezone-aware index")
    target = targets.copy()
    target.index = target.index.tz_convert("UTC").as_unit("ns")
    source = context.copy().sort_index(kind="mergesort")
    source.index = source.index.tz_convert("UTC").as_unit("ns")
    columns = [column for column in source.columns if column != "instrument_id"]
    output = pd.DataFrame(index=target.index)
    for column in columns:
        dtype = source[column].dtype
        if pd.api.types.is_bool_dtype(dtype):
            output[column] = pd.Series(pd.NA, index=target.index, dtype="boolean")
        elif pd.api.types.is_numeric_dtype(dtype):
            output[column] = np.nan
        else:
            output[column] = pd.Series(None, index=target.index, dtype="object")
    output["source_available_at"] = pd.Series(
        pd.NaT, index=target.index, dtype="datetime64[ns, UTC]"
    )
    for instrument, positions in target.groupby(
        "instrument_id", sort=False
    ).indices.items():
        subset = source.loc[source.instrument_id.eq(int(instrument))]
        if subset.empty:
            continue
        if subset.index.has_duplicates:
            raise ValueError("context duplicates a contract availability timestamp")
        times = target.index.take(np.asarray(positions, dtype=int))
        locations = subset.index.get_indexer(times, method="pad")
        available = locations >= 0
        if not np.any(available):
            continue
        selected = np.asarray(positions, dtype=int)[available]
        chosen = subset.iloc[locations[available]]
        source_times = subset.index.take(locations[available])
        ages = times[available] - source_times
        within = (ages >= pd.Timedelta(0)) & (
            ages <= pd.Timedelta(days=max_age_days)
        )
        if not np.any(within):
            continue
        selected = selected[within]
        chosen = chosen.iloc[np.flatnonzero(within)]
        source_times = source_times[within]
        for column in columns:
            output.iloc[selected, output.columns.get_loc(column)] = (
                chosen[column].to_numpy()
            )
        output.iloc[
            selected, output.columns.get_loc("source_available_at")
        ] = source_times.array
    output["source_available_at"] = pd.to_datetime(
        output.source_available_at, utc=True
    )
    return output


def build_prior_rth_levels(minute: pd.DataFrame) -> pd.DataFrame:
    """Build observed 09:30-15:59 RTH levels; damaged dates block fallback.

    A date with no RTH observations has no blocker because this module has no
    exchange calendar with which to distinguish a holiday from missing data.
    Runtime reports must disclose that limitation.
    """
    frame = _validate_market(
        minute,
        label="minute",
        required={"open", "high", "low", "close"},
    )
    local = frame.index.tz_convert(NEW_YORK)
    clock = local.hour * 60 + local.minute
    rth = frame.loc[(clock >= 570) & (clock < 960)].copy()
    rth["_local_date"] = (
        rth.index.tz_convert(NEW_YORK).tz_localize(None).normalize()
    )
    rows: list[dict] = []
    for raw_date, observed in rth.groupby("_local_date", sort=True):
        day = pd.Timestamp(raw_date)
        start = (day.tz_localize(NEW_YORK) + pd.Timedelta(minutes=570)).tz_convert("UTC")
        end = (day.tz_localize(NEW_YORK) + pd.Timedelta(minutes=960)).tz_convert("UTC")
        expected = pd.date_range(start, end, freq="min", inclusive="left").as_unit("ns")
        block = observed.drop(columns="_local_date").reindex(expected)
        instruments = sorted(set(pd.to_numeric(
            observed.instrument_id, errors="coerce"
        ).dropna().astype("int64").tolist()))
        if not instruments:
            continue
        block_ids = pd.to_numeric(block.instrument_id, errors="coerce")
        quality = bool(
            len(block) == 390
            and block.index.equals(expected)
            and block[["open", "high", "low", "close"]].notna().all().all()
            and block.eligible.fillna(False).astype(bool).all()
            and len(instruments) == 1
            and block_ids.notna().all()
            and block_ids.astype("int64").eq(instruments[0]).all()
        )
        for instrument in instruments:
            rows.append({
                "available_at": end,
                "instrument_id": instrument,
                "rth_quality": quality and instrument == instruments[0],
                "rth_high": float(block.high.max()) if quality else math.nan,
                "rth_low": float(block.low.min()) if quality else math.nan,
                "rth_date": day.strftime("%Y-%m-%d"),
            })
    if not rows:
        raise ValueError("no observed RTH rows")
    result = pd.DataFrame(rows)
    result.index = pd.DatetimeIndex(
        pd.to_datetime(result.pop("available_at"), utc=True),
        name="available_at",
    ).as_unit("ns")
    return result.sort_index(kind="mergesort")


def build_daily_levels(daily: pd.DataFrame) -> pd.DataFrame:
    """Expose every completed futures day; invalid rows block fallback."""
    frame = _validate_market(
        daily,
        label="daily_session",
        required={"high", "low", "bar_end"},
    )
    high = pd.to_numeric(frame.high, errors="coerce")
    low = pd.to_numeric(frame.low, errors="coerce")
    result = pd.DataFrame(index=frame.index)
    result["instrument_id"] = frame.instrument_id.astype("int64")
    result["daily_quality"] = frame.eligible & high.notna() & low.notna()
    result["daily_high"], result["daily_low"] = high, low
    result["daily_period"] = pd.to_datetime(
        frame.bar_end, utc=True, errors="raise"
    ).dt.tz_convert(NEW_YORK).dt.strftime("%Y-%m-%d")
    return result.sort_index(kind="mergesort")


def build_weekly_levels(daily: pd.DataFrame) -> pd.DataFrame:
    """Build observed weeks; >=3 eligible sessions is the declared quality rule."""
    frame = _validate_market(
        daily,
        label="daily_session",
        required={"high", "low", "bar_end"},
    )
    session_dates = pd.DatetimeIndex(
        pd.to_datetime(frame.bar_end, utc=True, errors="raise")
    ).tz_convert(NEW_YORK).tz_localize(None).normalize()
    work = frame.copy()
    work["_period"] = session_dates.to_period("W-FRI")
    rows: list[dict] = []
    for (instrument, period), group in work.groupby(
        ["instrument_id", "_period"], sort=True
    ):
        numeric = group[["high", "low"]].apply(pd.to_numeric, errors="coerce")
        quality = bool(
            len(group) >= 3
            and group.eligible.astype(bool).all()
            and numeric.notna().all().all()
        )
        available = (
            pd.Timestamp(period.end_time).normalize() + pd.Timedelta(hours=18)
        ).tz_localize(NEW_YORK).tz_convert("UTC")
        rows.append({
            "available_at": available,
            "instrument_id": int(instrument),
            "weekly_quality": quality,
            "weekly_high": float(numeric.high.max()) if quality else math.nan,
            "weekly_low": float(numeric.low.min()) if quality else math.nan,
            "weekly_period": str(period),
        })
    if not rows:
        raise ValueError("no weekly rows")
    result = pd.DataFrame(rows)
    result.index = pd.DatetimeIndex(
        pd.to_datetime(result.pop("available_at"), utc=True),
        name="available_at",
    ).as_unit("ns")
    return result.sort_index(kind="mergesort")


def build_completed_15m_context(fifteen: pd.DataFrame) -> pd.DataFrame:
    frame = _validate_market(
        fifteen,
        label="15m",
        required={"close", "ema20", "ema50", "atr14", "segment"},
    )
    frame["segment"] = pd.to_numeric(frame.segment, errors="raise").astype("int64")
    group = frame.groupby("segment", sort=False)
    frame["ema20_lag3"] = group.ema20.shift(CONTEXT_EMA_SLOPE_LAG)
    frame["atr_median20"] = group.atr14.transform(
        lambda values: values.shift(1).rolling(
            CONTEXT_ATR_MEDIAN_LOOKBACK,
            min_periods=CONTEXT_ATR_MEDIAN_LOOKBACK,
        ).median()
    )
    numeric = frame[[
        "close", "ema20", "ema50", "ema20_lag3", "atr14", "atr_median20"
    ]].apply(pd.to_numeric, errors="coerce")
    frame["context_quality"] = (
        frame.eligible & numeric.notna().all(axis=1) & numeric.atr14.gt(0)
    )
    return frame[[
        "instrument_id", "context_quality", "close", "ema20", "ema50",
        "ema20_lag3", "atr14", "atr_median20",
    ]].copy()


def build_trend_signal_context(
    minute: pd.DataFrame,
    opportunities: pd.DataFrame,
) -> pd.DataFrame:
    """Build planned-entry features from the completed signal bar only."""
    frame = _validate_market(
        minute,
        label="minute",
        required={"open", "high", "low", "close", "volume"},
    )
    required = {
        "opportunity_id", "family", "signal_bar_open",
        "prospective_fill_time", "side", "instrument_id", "stop",
    }
    _require(opportunities, required, "trend opportunities")
    source = opportunities.loc[
        opportunities.family.eq(TREND_PULLBACK)
    ].copy()
    if source.empty or source.opportunity_id.duplicated().any():
        raise ValueError("trend opportunity IDs must be nonempty and unique")

    state = _minute_touch_state(frame)
    eligible = frame.eligible.astype(bool)
    gap = frame.index.to_series().diff().ne(pd.Timedelta(minutes=1))
    roll = frame.instrument_id.ne(frame.instrument_id.shift())
    reset = gap | roll | ~eligible | ~eligible.shift(fill_value=False)
    segment = pd.Series(reset.cumsum().to_numpy(), index=state.index)
    median240 = state.atr14.groupby(segment, sort=False).transform(
        lambda values: values.shift(1).rolling(
            SIGNAL_ATR_MEDIAN_LOOKBACK,
            min_periods=SIGNAL_ATR_MEDIAN_LOOKBACK,
        ).median()
    )

    signal_times = pd.to_datetime(
        source.signal_bar_open, utc=True, errors="raise"
    ).dt.as_unit("ns")
    fill_times = pd.to_datetime(
        source.prospective_fill_time, utc=True, errors="raise"
    ).dt.as_unit("ns")
    expected_fill = signal_times + pd.Timedelta(minutes=1)
    if not fill_times.equals(expected_fill):
        raise ValueError("trend opportunity is not a next-minute planned fill")
    state_rows = state.reindex(pd.DatetimeIndex(signal_times))
    minute_rows = frame.reindex(pd.DatetimeIndex(signal_times))
    medians = median240.reindex(pd.DatetimeIndex(signal_times))
    rows: list[dict] = []
    for position, row in enumerate(source.itertuples(index=False)):
        feature = state_rows.iloc[position]
        bar = minute_rows.iloc[position]
        side = int(row.side)
        instrument = int(row.instrument_id)
        contract_ok = bool(
            pd.notna(feature.instrument_id)
            and pd.notna(bar.instrument_id)
            and int(feature.instrument_id) == instrument
            and int(bar.instrument_id) == instrument
        )
        atr = float(feature.atr14) if pd.notna(feature.atr14) else math.nan
        ema20 = float(feature.ema20) if pd.notna(feature.ema20) else math.nan
        close = float(bar.close) if pd.notna(bar.close) else math.nan
        median = (
            float(medians.iloc[position])
            if pd.notna(medians.iloc[position]) else math.nan
        )
        stop = float(row.stop)
        planned_entry = close + side * SLIPPAGE_POINTS_PER_SIDE
        planned_risk = side * (planned_entry - stop)
        quality = bool(
            contract_ok
            and bool(feature.feature_eligible)
            and bool(bar.eligible)
            and all(math.isfinite(value) for value in (
                atr, ema20, close, stop, planned_entry, planned_risk,
            ))
            and atr > 0
            and planned_risk > 0
        )
        rows.append({
            "candidate_id": f"{TREND_PULLBACK}:{int(row.opportunity_id)}",
            "signal_feature_available_at": expected_fill.iloc[position],
            "discretion_signal_quality": quality,
            "discretion_signal_close": close,
            "discretion_signal_ema20": ema20,
            "discretion_signal_atr14": atr,
            "discretion_signal_atr_median240": median,
            "structural_stop": stop,
            "planned_entry": planned_entry,
            "planned_risk_points": planned_risk,
        })
    return pd.DataFrame(rows)


def build_cash_30m_context(
    minute: pd.DataFrame,
    cash_candidates: pd.DataFrame,
) -> pd.DataFrame:
    """Build the complete [14:59,15:29) ET block at the cash decision."""
    frame = _validate_market(
        minute,
        label="minute",
        required={"open", "high", "low", "close", "volume"},
    )
    _require(
        cash_candidates,
        {"candidate_id", "decision_available_at", "instrument_id"},
        "cash candidates",
    )
    rows: list[dict] = []
    for row in cash_candidates.itertuples(index=False):
        decision = pd.Timestamp(row.decision_available_at)
        if decision.tzinfo is None:
            raise ValueError("cash decision must be timezone aware")
        decision = decision.tz_convert("UTC")
        local = decision.tz_convert(NEW_YORK)
        expected_decision = local.normalize() + pd.Timedelta(minutes=15 * 60 + 29)
        if local != expected_decision:
            raise ValueError("cash discretion decision must be exactly 15:29 ET")
        start = decision - pd.Timedelta(minutes=30)
        expected = pd.date_range(
            start, decision, freq="min", inclusive="left"
        ).as_unit("ns")
        block = frame.reindex(expected)
        instruments = pd.to_numeric(block.instrument_id, errors="coerce")
        quality = bool(
            len(block) == 30
            and block.index.equals(expected)
            and block[["open", "high", "low", "close"]].notna().all().all()
            and block.eligible.fillna(False).astype(bool).all()
            and instruments.notna().all()
            and instruments.eq(int(row.instrument_id)).all()
        )
        move = (
            float(block.close.iloc[-1] - block.open.iloc[0])
            if quality else math.nan
        )
        rows.append({
            "candidate_id": row.candidate_id,
            "cash_30m_available_at": decision,
            "cash_30m_quality": quality,
            "cash_30m_move": move,
        })
    return pd.DataFrame(rows)


def _put_aligned(
    target: pd.DataFrame,
    positions: np.ndarray,
    aligned: pd.DataFrame,
    mapping: tuple[tuple[str, str], ...],
) -> None:
    for source, destination in mapping:
        values = aligned[source]
        if pd.api.types.is_bool_dtype(target[destination].dtype):
            values = _as_bool(values, source).to_numpy(dtype=bool)
        elif pd.api.types.is_datetime64_any_dtype(target[destination].dtype):
            values = pd.to_datetime(values, utc=True).array
        else:
            values = values.to_numpy()
        target.iloc[positions, target.columns.get_loc(destination)] = (
            values
        )


def attach_discretion_context(
    candidates: pd.DataFrame,
    minute: pd.DataFrame,
    fifteen: pd.DataFrame,
    daily_session: pd.DataFrame,
    trend_opportunities: pd.DataFrame,
) -> pd.DataFrame:
    """Attach every V1 input and its explicit causal availability."""
    base = validate_pool(candidates)
    base["entry_time"] = pd.to_datetime(base.entry_time, utc=True)
    base["decision_available_at"] = pd.to_datetime(
        base.decision_available_at, utc=True
    )
    base["instrument_id"] = pd.to_numeric(
        base.instrument_id, errors="raise"
    ).astype("int64")
    base["side"] = pd.to_numeric(base.side, errors="raise").astype("int64")
    if not base.side.isin((-1, 1)).all():
        raise ValueError("candidate side must be -1 or 1")
    cash = base.sleeve.eq(CASH_MOMENTUM)
    trend = base.sleeve.eq(TREND_PULLBACK)

    context_asof = base.entry_time.copy()
    context_asof.loc[cash] = base.loc[cash, "decision_available_at"]
    if (context_asof > base.entry_time).any():
        raise ValueError("context as-of time is after entry")
    base["context_asof_time"] = context_asof
    targets = pd.DataFrame(
        {"instrument_id": base.instrument_id.to_numpy()},
        index=pd.DatetimeIndex(context_asof),
    )
    aligned15 = align_by_contract(
        targets, build_completed_15m_context(fifteen), max_age_days=1
    )
    base["context_15m_available_at"] = aligned15.source_available_at.to_numpy()
    mapping15 = (
        ("context_quality", "context_15m_quality"),
        ("close", "context_15m_close"),
        ("ema20", "context_15m_ema20"),
        ("ema50", "context_15m_ema50"),
        ("ema20_lag3", "context_15m_ema20_lag3"),
        ("atr14", "context_15m_atr14"),
        ("atr_median20", "context_15m_atr_median20"),
    )
    for source, destination in mapping15:
        base[destination] = aligned15[source].to_numpy()
    base["context_15m_quality"] = _as_bool(
        base.context_15m_quality, "context_15m_quality"
    )

    signal = build_trend_signal_context(minute, trend_opportunities)
    if signal.candidate_id.duplicated().any():
        raise ValueError("discretion signal IDs must be unique")
    base = base.merge(signal, on="candidate_id", how="left", validate="one_to_one")
    cash = base.sleeve.eq(CASH_MOMENTUM)
    trend = base.sleeve.eq(TREND_PULLBACK)
    if base.loc[trend, "signal_feature_available_at"].isna().any():
        raise ValueError("trend candidate is missing signal context")
    base.loc[cash, "signal_feature_available_at"] = base.loc[
        cash, "decision_available_at"
    ]
    base.loc[cash, "discretion_signal_quality"] = False
    for column in (
        "discretion_signal_close", "discretion_signal_ema20",
        "discretion_signal_atr14", "discretion_signal_atr_median240",
        "structural_stop", "planned_entry", "planned_risk_points",
    ):
        base.loc[cash, column] = np.nan
    base["signal_feature_available_at"] = pd.to_datetime(
        base.signal_feature_available_at, utc=True
    )
    base["discretion_signal_quality"] = _as_bool(
        base.discretion_signal_quality, "discretion_signal_quality"
    )

    cash_context = build_cash_30m_context(minute, base.loc[cash])
    if cash_context.candidate_id.duplicated().any():
        raise ValueError("cash context IDs must be unique")
    base = base.merge(
        cash_context, on="candidate_id", how="left", validate="one_to_one"
    )
    cash = base.sleeve.eq(CASH_MOMENTUM)
    trend = base.sleeve.eq(TREND_PULLBACK)
    base.loc[trend, "cash_30m_available_at"] = base.loc[
        trend, "decision_available_at"
    ]
    base.loc[trend, "cash_30m_quality"] = False
    base.loc[trend, "cash_30m_move"] = np.nan
    base["cash_30m_available_at"] = pd.to_datetime(
        base.cash_30m_available_at, utc=True
    )
    base["cash_30m_quality"] = _as_bool(
        base.cash_30m_quality, "cash_30m_quality"
    )

    rth = build_prior_rth_levels(minute)
    daily = build_daily_levels(daily_session)
    weekly = build_weekly_levels(daily_session)
    trend_positions = np.flatnonzero(trend.to_numpy())
    trend_targets = pd.DataFrame(
        {"instrument_id": base.loc[trend, "instrument_id"].to_numpy()},
        index=pd.DatetimeIndex(base.loc[trend, "entry_time"]),
    )
    aligned_rth = align_by_contract(trend_targets, rth, max_age_days=5)
    aligned_daily = align_by_contract(trend_targets, daily, max_age_days=5)
    aligned_weekly = align_by_contract(trend_targets, weekly, max_age_days=21)
    for column in (
        "rth_level_available_at", "daily_level_available_at",
        "weekly_level_available_at",
    ):
        base[column] = pd.Series(
            pd.NaT, index=base.index, dtype="datetime64[ns, UTC]"
        )
    defaults = {
        "rth_level_quality": False,
        "daily_level_quality": False,
        "weekly_level_quality": False,
        "rth_high": np.nan, "rth_low": np.nan,
        "daily_high": np.nan, "daily_low": np.nan,
        "weekly_high": np.nan, "weekly_low": np.nan,
    }
    for column, value in defaults.items():
        base[column] = value
    aligned_specs = (
        (aligned_rth, (
            ("source_available_at", "rth_level_available_at"),
            ("rth_quality", "rth_level_quality"),
            ("rth_high", "rth_high"), ("rth_low", "rth_low"),
        )),
        (aligned_daily, (
            ("source_available_at", "daily_level_available_at"),
            ("daily_quality", "daily_level_quality"),
            ("daily_high", "daily_high"), ("daily_low", "daily_low"),
        )),
        (aligned_weekly, (
            ("source_available_at", "weekly_level_available_at"),
            ("weekly_quality", "weekly_level_quality"),
            ("weekly_high", "weekly_high"), ("weekly_low", "weekly_low"),
        )),
    )
    for aligned, mapping in aligned_specs:
        _put_aligned(base, trend_positions, aligned, mapping)
    for column in (
        "rth_level_available_at", "daily_level_available_at",
        "weekly_level_available_at",
    ):
        base[column] = pd.to_datetime(base[column], utc=True)
    for column in (
        "rth_level_quality", "daily_level_quality", "weekly_level_quality",
    ):
        base[column] = _as_bool(base[column], column)
    base["level_context_quality"] = (
        trend & base.rth_level_quality & base.daily_level_quality
        & base.weekly_level_quality
    )
    base["has_level_ahead"] = False
    base["nearest_level_ahead"] = np.nan
    base["level_distance_points"] = np.nan
    base["level_distance_r"] = np.nan
    level_columns = (
        "rth_high", "rth_low", "daily_high", "daily_low",
        "weekly_high", "weekly_low",
    )
    for index in base.index[trend]:
        if not bool(base.at[index, "level_context_quality"]):
            continue
        side = int(base.at[index, "side"])
        entry = float(base.at[index, "planned_entry"])
        risk = float(base.at[index, "planned_risk_points"])
        ahead = []
        for column in level_columns:
            level = float(base.at[index, column])
            distance = side * (level - entry)
            if math.isfinite(distance) and distance > 0:
                ahead.append((distance, level))
        if ahead:
            distance, level = min(ahead, key=lambda item: item[0])
            base.at[index, "has_level_ahead"] = True
            base.at[index, "nearest_level_ahead"] = level
            base.at[index, "level_distance_points"] = distance
            base.at[index, "level_distance_r"] = (
                distance / risk if risk > 0 else math.nan
            )

    available = pd.concat([
        pd.to_datetime(base.decision_available_at, utc=True),
        pd.to_datetime(base.context_15m_available_at, utc=True),
    ], axis=1).max(axis=1)
    trend_available = pd.concat([
        pd.to_datetime(base.signal_feature_available_at, utc=True),
        pd.to_datetime(base.rth_level_available_at, utc=True),
        pd.to_datetime(base.daily_level_available_at, utc=True),
        pd.to_datetime(base.weekly_level_available_at, utc=True),
    ], axis=1).max(axis=1)
    cash_available = pd.concat([
        pd.to_datetime(base.cash_confirmation_available_at, utc=True),
        pd.to_datetime(base.cash_30m_available_at, utc=True),
    ], axis=1).max(axis=1)
    available.loc[trend] = pd.concat([
        available.loc[trend], trend_available.loc[trend]
    ], axis=1).max(axis=1)
    available.loc[cash] = pd.concat([
        available.loc[cash], cash_available.loc[cash]
    ], axis=1).max(axis=1)
    base["applicable_context_complete"] = False
    base.loc[trend, "applicable_context_complete"] = (
        base.loc[trend, [
            "context_15m_available_at", "signal_feature_available_at",
            "rth_level_available_at", "daily_level_available_at",
            "weekly_level_available_at",
        ]].notna().all(axis=1)
        & base.loc[trend, "level_context_quality"]
    )
    base.loc[cash, "applicable_context_complete"] = (
        base.loc[cash, [
            "context_15m_available_at", "cash_30m_available_at",
            "cash_confirmation_available_at",
        ]].notna().all(axis=1)
    )
    base["discretion_available_at"] = pd.to_datetime(available, utc=True)
    return validate_discretion_pool(base)


def validate_discretion_pool(pool: pd.DataFrame) -> pd.DataFrame:
    frame = validate_pool(pool)
    _require(frame, CONTEXT_COLUMNS, "discretion pool")
    timestamp_columns = (
        "context_asof_time", "context_15m_available_at",
        "signal_feature_available_at", "rth_level_available_at",
        "daily_level_available_at", "weekly_level_available_at",
        "cash_30m_available_at", "cash_confirmation_available_at",
        "discretion_available_at",
    )
    for column in timestamp_columns:
        frame[column] = pd.to_datetime(frame[column], utc=True, errors="coerce")
    boolean_columns = (
        "context_15m_quality", "discretion_signal_quality",
        "rth_level_quality", "daily_level_quality", "weekly_level_quality",
        "level_context_quality", "has_level_ahead", "cash_30m_quality",
        "applicable_context_complete",
    )
    for column in boolean_columns:
        frame[column] = _as_bool(frame[column], column)
    numeric_columns = (
        "context_15m_close", "context_15m_ema20", "context_15m_ema50",
        "context_15m_ema20_lag3", "context_15m_atr14",
        "context_15m_atr_median20", "discretion_signal_close",
        "discretion_signal_ema20", "discretion_signal_atr14",
        "discretion_signal_atr_median240", "structural_stop",
        "planned_entry", "planned_risk_points", "rth_high", "rth_low",
        "daily_high", "daily_low", "weekly_high", "weekly_low",
        "nearest_level_ahead", "level_distance_points", "level_distance_r",
        "cash_30m_move",
    )
    frame[list(numeric_columns)] = frame[list(numeric_columns)].apply(
        pd.to_numeric, errors="coerce"
    )
    trend = frame.sleeve.eq(TREND_PULLBACK)
    cash = frame.sleeve.eq(CASH_MOMENTUM)
    common_times = (
        "context_asof_time", "context_15m_available_at",
        "discretion_available_at",
    )
    if frame[list(common_times)].isna().any().any():
        raise ValueError("common discretion availability is missing")
    if frame.loc[trend, "signal_feature_available_at"].isna().any():
        raise ValueError("trend signal availability is missing")
    cash_times = ("cash_30m_available_at", "cash_confirmation_available_at")
    if frame.loc[cash, list(cash_times)].isna().any().any():
        raise ValueError("cash discretion availability is missing")
    if (frame.context_asof_time > frame.entry_time).any():
        raise ValueError("context as-of time is after entry")
    expected_asof = frame.entry_time.copy()
    expected_asof.loc[cash] = frame.loc[cash, "decision_available_at"]
    if not frame.context_asof_time.equals(expected_asof):
        raise ValueError("context as-of time does not match the frozen rule")
    known15 = frame.context_15m_available_at.notna()
    if (
        frame.loc[known15, "context_15m_available_at"]
        > frame.loc[known15, "context_asof_time"]
    ).any():
        raise ValueError("15-minute context is available after its as-of time")
    if (
        frame.loc[trend, "signal_feature_available_at"]
        > frame.loc[trend, "entry_time"]
    ).any():
        raise ValueError("trend signal feature is available after entry")
    if (
        frame.loc[cash, "cash_30m_available_at"]
        > frame.loc[cash, "decision_available_at"]
    ).any():
        raise ValueError("cash 30-minute context is available after decision")
    if (
        frame.loc[cash, "cash_confirmation_available_at"]
        > frame.loc[cash, "decision_available_at"]
    ).any():
        raise ValueError("cash confirmation is available after decision")
    for column in (
        "rth_level_available_at", "daily_level_available_at",
        "weekly_level_available_at",
    ):
        known = trend & frame[column].notna()
        if (frame.loc[known, column] > frame.loc[known, "entry_time"]).any():
            raise ValueError(f"{column} is after entry")
    if (frame.discretion_available_at > frame.entry_time).any():
        raise ValueError("discretion input is available after entry")
    expected_available = pd.concat([
        frame.decision_available_at,
        frame.context_15m_available_at,
    ], axis=1).max(axis=1)
    expected_trend = pd.concat([
        frame.signal_feature_available_at,
        frame.rth_level_available_at,
        frame.daily_level_available_at,
        frame.weekly_level_available_at,
    ], axis=1).max(axis=1)
    expected_cash = pd.concat([
        frame.cash_confirmation_available_at,
        frame.cash_30m_available_at,
    ], axis=1).max(axis=1)
    expected_available.loc[trend] = pd.concat([
        expected_available.loc[trend], expected_trend.loc[trend]
    ], axis=1).max(axis=1)
    expected_available.loc[cash] = pd.concat([
        expected_available.loc[cash], expected_cash.loc[cash]
    ], axis=1).max(axis=1)
    if not frame.discretion_available_at.equals(
        pd.to_datetime(expected_available, utc=True)
    ):
        raise ValueError("discretion_available_at is not the latest applicable input")

    context_numeric = frame[[
        "context_15m_close", "context_15m_ema20", "context_15m_ema50",
        "context_15m_ema20_lag3", "context_15m_atr14",
        "context_15m_atr_median20",
    ]]
    bad_context = frame.context_15m_quality & (
        ~np.isfinite(context_numeric.to_numpy(dtype=float)).all(axis=1)
        | frame.context_15m_atr14.le(0)
        | frame.context_15m_atr_median20.le(0)
    )
    if bad_context.any():
        raise ValueError("quality 15-minute context has invalid numerics")
    signal_numeric = frame[[
        "discretion_signal_close", "discretion_signal_ema20",
        "discretion_signal_atr14", "structural_stop", "planned_entry",
        "planned_risk_points",
    ]]
    bad_signal = trend & frame.discretion_signal_quality & (
        ~np.isfinite(signal_numeric.to_numpy(dtype=float)).all(axis=1)
        | frame.discretion_signal_atr14.le(0)
        | frame.planned_risk_points.le(0)
    )
    if bad_signal.any():
        raise ValueError("quality trend signal has invalid numerics")
    expected_entry = frame.discretion_signal_close + (
        pd.to_numeric(frame.side, errors="raise") * SLIPPAGE_POINTS_PER_SIDE
    )
    expected_risk = pd.to_numeric(frame.side, errors="raise") * (
        frame.planned_entry - frame.structural_stop
    )
    if not np.allclose(
        frame.loc[trend, "planned_entry"], expected_entry.loc[trend],
        equal_nan=False,
    ):
        raise ValueError("planned entry does not match signal close plus slippage")
    if not np.allclose(
        frame.loc[trend, "planned_risk_points"], expected_risk.loc[trend],
        equal_nan=False,
    ):
        raise ValueError("planned risk does not match the structural stop")

    expected_level_quality = (
        trend & frame.rth_level_quality & frame.daily_level_quality
        & frame.weekly_level_quality
    )
    if not frame.level_context_quality.equals(expected_level_quality):
        raise ValueError("level context quality is inconsistent")
    for quality, available_at in (
        ("rth_level_quality", "rth_level_available_at"),
        ("daily_level_quality", "daily_level_available_at"),
        ("weekly_level_quality", "weekly_level_available_at"),
    ):
        if (frame[quality] & frame[available_at].isna()).any():
            raise ValueError(f"{quality} lacks source availability")
    level_values = frame[[
        "rth_high", "rth_low", "daily_high", "daily_low",
        "weekly_high", "weekly_low",
    ]]
    bad_levels = frame.level_context_quality & ~np.isfinite(
        level_values.to_numpy(dtype=float)
    ).all(axis=1)
    if bad_levels.any():
        raise ValueError("quality level context has invalid numerics")
    ahead_numeric = frame[[
        "nearest_level_ahead", "level_distance_points", "level_distance_r",
    ]]
    bad_ahead = frame.has_level_ahead & (
        ~frame.level_context_quality
        | ~np.isfinite(ahead_numeric.to_numpy(dtype=float)).all(axis=1)
        | frame.level_distance_points.le(0)
        | frame.level_distance_r.le(0)
    )
    if bad_ahead.any():
        raise ValueError("ahead-level fields are inconsistent")
    if (cash & frame.level_context_quality).any():
        raise ValueError("cash candidate cannot carry trend level quality")
    if (trend & frame.cash_30m_quality).any():
        raise ValueError("trend candidate cannot carry cash 30-minute quality")
    bad_cash = cash & frame.cash_30m_quality & ~np.isfinite(
        frame.cash_30m_move.to_numpy(dtype=float)
    )
    if bad_cash.any():
        raise ValueError("quality cash 30-minute context has invalid movement")
    expected_complete = pd.Series(False, index=frame.index)
    expected_complete.loc[trend] = (
        frame.loc[trend, [
            "context_15m_available_at", "signal_feature_available_at",
            "rth_level_available_at", "daily_level_available_at",
            "weekly_level_available_at",
        ]].notna().all(axis=1)
        & frame.loc[trend, "level_context_quality"]
    )
    expected_complete.loc[cash] = frame.loc[cash, [
        "context_15m_available_at", "cash_30m_available_at",
        "cash_confirmation_available_at",
    ]].notna().all(axis=1)
    if not frame.applicable_context_complete.equals(expected_complete):
        raise ValueError("applicable context completeness is inconsistent")
    if not pd.to_numeric(frame.quantity, errors="raise").eq(1).all():
        raise ValueError("structured discretion must retain one MNQ")
    return frame


def score_discretion(pool: pd.DataFrame) -> pd.DataFrame:
    """Score causal context only; no entry fill, exit, or P/L enters a rule."""
    frame = validate_discretion_pool(pool)
    side = pd.to_numeric(frame.side, errors="raise").astype(int)
    if not side.isin((-1, 1)).all():
        raise ValueError("candidate side must be -1 or 1")
    trend = frame.sleeve.eq(TREND_PULLBACK)
    cash = frame.sleeve.eq(CASH_MOMENTUM)

    frame["point_15m_alignment"] = (
        frame.context_15m_quality
        & (side * (frame.context_15m_close - frame.context_15m_ema20)).gt(0)
        & (side * (frame.context_15m_ema20 - frame.context_15m_ema50)).gt(0)
        & (
            side * (frame.context_15m_ema20 - frame.context_15m_ema20_lag3)
        ).gt(0)
    )
    frame["point_trend_fresh"] = trend & _as_bool(
        frame.trend_fresh, "trend_fresh"
    )
    signal_ratio = (
        frame.discretion_signal_atr14
        / frame.discretion_signal_atr_median240
    )
    frame["signal_volatility_ratio_240"] = signal_ratio
    frame["point_signal_volatility"] = (
        trend
        & frame.discretion_signal_quality
        & signal_ratio.between(
            VOLATILITY_RATIO_MIN, VOLATILITY_RATIO_MAX, inclusive="both"
        )
    )
    ema_distance = side * (
        frame.planned_entry - frame.discretion_signal_ema20
    )
    frame["planned_ema_distance_atr"] = (
        ema_distance / frame.discretion_signal_atr14
    )
    frame["planned_risk_atr"] = (
        frame.planned_risk_points / frame.discretion_signal_atr14
    )
    frame["point_planned_entry_quality"] = (
        trend
        & frame.discretion_signal_quality
        & ema_distance.gt(0)
        & frame.planned_ema_distance_atr.le(TREND_MAX_EMA_DISTANCE_ATR)
        & frame.planned_risk_atr.between(
            TREND_MIN_PLANNED_RISK_ATR,
            TREND_MAX_PLANNED_RISK_ATR,
            inclusive="both",
        )
    )
    frame["point_level_clearance"] = (
        trend
        & frame.level_context_quality
        & (
            ~frame.has_level_ahead
            | frame.level_distance_r.ge(LEVEL_MIN_DISTANCE_R)
        )
    )
    trend_points = (
        "point_15m_alignment", "point_trend_fresh",
        "point_signal_volatility", "point_planned_entry_quality",
        "point_level_clearance",
    )
    frame["trend_score"] = frame[list(trend_points)].sum(axis=1).astype(int)
    frame["trend_mandatory_pass"] = (
        frame.point_15m_alignment & frame.point_planned_entry_quality
    )
    frame["trend_discretion_accept"] = (
        trend
        & frame.trend_mandatory_pass
        & frame.trend_score.ge(TREND_REQUIRED_SCORE)
    )

    cash_distance = side * (
        pd.to_numeric(frame.cash_confirmation_close, errors="coerce")
        - pd.to_numeric(frame.cash_confirmation_vwap, errors="coerce")
    )
    frame["cash_vwap_distance_atr"] = (
        cash_distance / frame.context_15m_atr14
    )
    context_ratio = frame.context_15m_atr14 / frame.context_15m_atr_median20
    frame["context_15m_volatility_ratio"] = context_ratio
    frame["point_cash_30m_momentum"] = (
        cash & frame.cash_30m_quality & (side * frame.cash_30m_move).gt(0)
    )
    frame["point_cash_vwap_distance"] = (
        cash
        & frame.context_15m_quality
        & frame.context_15m_atr14.gt(0)
        & cash_distance.ge(0)
        & frame.cash_vwap_distance_atr.le(CASH_MAX_VWAP_DISTANCE_ATR)
    )
    frame["point_context_volatility"] = (
        cash
        & frame.context_15m_quality
        & context_ratio.between(
            VOLATILITY_RATIO_MIN, VOLATILITY_RATIO_MAX, inclusive="both"
        )
    )
    cash_points = (
        "point_15m_alignment", "point_cash_30m_momentum",
        "point_cash_vwap_distance", "point_context_volatility",
    )
    frame["cash_score"] = frame[list(cash_points)].sum(axis=1).astype(int)
    cash_confirmed = _as_bool(frame.cash_confirmed, "cash_confirmed")
    frame["cash_mandatory_pass"] = cash & cash_confirmed
    frame["cash_discretion_accept"] = (
        cash & cash_confirmed & frame.cash_score.ge(CASH_REQUIRED_SCORE)
    )
    frame["discretion_accept"] = (
        frame.trend_discretion_accept | frame.cash_discretion_accept
    )

    reasons: list[str] = []
    for row in frame.itertuples(index=False):
        failed: list[str] = []
        if row.sleeve == TREND_PULLBACK:
            if not bool(row.applicable_context_complete):
                failed.append("missing_context")
            for column, label in (
                ("point_15m_alignment", "15m_alignment"),
                ("point_trend_fresh", "fresh_touch"),
                ("point_signal_volatility", "signal_volatility"),
                ("point_planned_entry_quality", "planned_entry_quality"),
                ("point_level_clearance", "level_clearance"),
            ):
                if not bool(getattr(row, column)):
                    failed.append(label)
            if int(row.trend_score) < TREND_REQUIRED_SCORE:
                failed.append("score_below_4")
        elif row.sleeve == CASH_MOMENTUM:
            if not bool(row.applicable_context_complete):
                failed.append("missing_context")
            if not bool(row.cash_mandatory_pass):
                failed.append("cash_confirmation")
            for column, label in (
                ("point_15m_alignment", "15m_alignment"),
                ("point_cash_30m_momentum", "30m_momentum"),
                ("point_cash_vwap_distance", "cash_vwap_distance"),
                ("point_context_volatility", "15m_volatility"),
            ):
                if not bool(getattr(row, column)):
                    failed.append(label)
            if int(row.cash_score) < CASH_REQUIRED_SCORE:
                failed.append("score_below_3")
        else:
            raise ValueError(f"unsupported sleeve: {row.sleeve}")
        reasons.append(
            "accepted" if bool(row.discretion_accept) else ";".join(failed)
        )
    frame["discretion_reason"] = reasons
    return frame


def route_selected_month(
    pool: pd.DataFrame,
    config: PrecisionConfig,
) -> dict[str, pd.DataFrame]:
    """Apply config, then discretion, then the existing one-position router."""
    # Literal order matters: a config-excluded candidate is never inspected by
    # the overlay, and a rejected candidate can never occupy the router.
    filtered = filter_config(pool, config)
    scored = score_discretion(filtered)
    accepted = scored.loc[scored.discretion_accept].copy()
    baseline_trades, baseline_audit = route_candidates(
        scored, reentry_delay_minutes=REENTRY_DELAY_MINUTES
    )
    discretion_trades, discretion_audit = route_candidates(
        accepted, reentry_delay_minutes=REENTRY_DELAY_MINUTES
    )
    decisions = scored[[
        "candidate_id", "sleeve", "entry_time", "discretion_accept",
        "discretion_reason", "trend_score", "cash_score",
        "trend_mandatory_pass", "cash_mandatory_pass",
        "point_15m_alignment", "point_trend_fresh",
        "point_signal_volatility", "point_planned_entry_quality",
        "point_level_clearance", "point_cash_30m_momentum",
        "point_cash_vwap_distance", "point_context_volatility",
    ]].copy()
    route_lookup = discretion_audit.rename(columns={
        "disposition": "route_disposition",
        "reason": "route_reason",
        "selected_candidate_id": "route_selected_candidate_id",
    })[[
        "candidate_id", "route_disposition", "route_reason",
        "route_selected_candidate_id",
    ]]
    decisions = decisions.merge(
        route_lookup, on="candidate_id", how="left", validate="one_to_one"
    )
    rejected = ~decisions.discretion_accept
    decisions.loc[rejected, "route_disposition"] = "filtered"
    decisions.loc[rejected, "route_reason"] = "structured_discretion"
    return {
        "scored": scored,
        "filtered": scored.reset_index(drop=True),
        "accepted": accepted.reset_index(drop=True),
        "baseline_trades": baseline_trades,
        "baseline_route_audit": baseline_audit,
        "discretion_trades": discretion_trades,
        "discretion_route_audit": discretion_audit,
        "decisions": decisions,
    }
