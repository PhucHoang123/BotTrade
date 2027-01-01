"""Causal filters and routing for the frozen MNQ frequent-base experiment.

The module contains no file I/O and does not inspect strategy P/L while
constructing signals.  It turns the already-frozen trend, range, and cash
candidate streams into five predeclared comparisons.  ``BOTH_CONFIRM`` is the
only primary research stream; the other four streams are attribution controls.
"""
from __future__ import annotations

import math
from typing import Final

import numpy as np
import pandas as pd


NEW_YORK: Final = "America/New_York"
TREND_PULLBACK: Final = "TREND_PULLBACK"
RANGE_REJECTION: Final = "RANGE_REJECTION"
CASH_MOMENTUM: Final = "CASH_MOMENTUM"

ALWAYS_ON_CONTROL: Final = "ALWAYS_ON_CONTROL"
BASE_STATE: Final = "BASE_STATE"
CASH_CONFIRM: Final = "CASH_CONFIRM"
FRESH_TREND: Final = "FRESH_TREND"
BOTH_CONFIRM: Final = "BOTH_CONFIRM"
PRIMARY_STREAM: Final = BOTH_CONFIRM

PREDECLARED_STREAMS: Final = (
    ALWAYS_ON_CONTROL,
    BASE_STATE,
    CASH_CONFIRM,
    FRESH_TREND,
    BOTH_CONFIRM,
)
SLEEVE_PRIORITY: Final = {
    RANGE_REJECTION: 0,
    TREND_PULLBACK: 1,
    CASH_MOMENTUM: 2,
}
FRESH_TREND_DAILY_CAP: Final = 3


def _require(frame: pd.DataFrame, columns: set[str], label: str) -> None:
    missing = sorted(columns - set(frame.columns))
    if missing:
        raise ValueError(f"{label} missing columns: {missing}")


def _utc(values: pd.Series, label: str) -> pd.Series:
    result = pd.to_datetime(values, utc=True, errors="raise")
    if result.isna().any():
        raise ValueError(f"{label} contains missing timestamps")
    return result


def _bool(values: pd.Series, label: str) -> pd.Series:
    if pd.api.types.is_bool_dtype(values):
        return values.fillna(False).astype(bool)
    if pd.api.types.is_numeric_dtype(values):
        numeric = pd.to_numeric(values, errors="coerce")
        if not numeric.dropna().isin((0, 1)).all():
            raise ValueError(f"{label} must contain booleans")
        return numeric.fillna(0).astype(bool)
    normalized = values.astype("string").str.strip().str.lower()
    if not (normalized.isin(("true", "false", "1", "0")) | normalized.isna()).all():
        raise ValueError(f"{label} must contain booleans")
    return normalized.isin(("true", "1")).fillna(False)


def _validate_minute(minute: pd.DataFrame) -> pd.DataFrame:
    _require(
        minute,
        {"open", "high", "low", "close", "volume", "instrument_id", "eligible"},
        "minute",
    )
    if not isinstance(minute.index, pd.DatetimeIndex) or minute.index.tz is None:
        raise ValueError("minute index must be timezone aware")
    if minute.empty or minute.index.has_duplicates or not minute.index.is_monotonic_increasing:
        raise ValueError("minute index must be nonempty, unique, and increasing")
    frame = minute.copy()
    frame.index = frame.index.tz_convert("UTC").as_unit("ns")
    numeric_columns = ["open", "high", "low", "close", "volume", "instrument_id"]
    numeric = frame[numeric_columns].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("minute values must be finite")
    if (
        numeric[["open", "high", "low", "close"]].le(0).any().any()
        or numeric.volume.lt(0).any()
        or numeric.high.lt(numeric[["open", "close", "low"]].max(axis=1)).any()
        or numeric.low.gt(numeric[["open", "close", "high"]].min(axis=1)).any()
    ):
        raise ValueError("minute OHLCV is invalid")
    frame[numeric_columns] = numeric
    frame["eligible"] = _bool(frame.eligible, "minute.eligible")
    return frame


def build_cash_confirmation_features(
    minute: pd.DataFrame,
    opportunities: pd.DataFrame,
) -> pd.DataFrame:
    """Confirm the frozen morning direction with information through 15:28 ET.

    The 15:28 bar is complete at 15:29, leaving a full minute before the
    existing 15:30 entry.  Confirmation has no magnitude threshold: the close
    must simply remain on the original side of both the prior RTH close and the
    causal cash-session VWAP.
    """
    frame = _validate_minute(minute)
    _require(
        opportunities,
        {
            "opportunity_id", "prospective_fill_time", "side",
            "instrument_id", "prior_session_close",
        },
        "cash opportunities",
    )
    rows: list[dict] = []
    ordered = opportunities.copy()
    ordered["prospective_fill_time"] = _utc(
        ordered.prospective_fill_time, "prospective_fill_time"
    )
    if ordered.opportunity_id.duplicated().any():
        raise ValueError("cash opportunity IDs must be unique")

    for row in ordered.itertuples(index=False):
        entry = pd.Timestamp(row.prospective_fill_time)
        local_entry = entry.tz_convert(NEW_YORK)
        local_midnight = local_entry.normalize()
        start = (local_midnight + pd.Timedelta(hours=9, minutes=30)).tz_convert("UTC")
        last_bar = (local_midnight + pd.Timedelta(hours=15, minutes=28)).tz_convert("UTC")
        expected = pd.date_range(start, last_bar, freq="min").as_unit("ns")
        block = frame.reindex(expected)
        instruments = pd.to_numeric(block.instrument_id, errors="coerce")
        quality = bool(
            len(block) == len(expected)
            and block.index.equals(expected)
            and block[["open", "high", "low", "close", "volume"]].notna().all().all()
            and block.eligible.fillna(False).astype(bool).all()
            and instruments.notna().all()
            and instruments.eq(int(row.instrument_id)).all()
        )
        reason = "confirmed"
        confirm_close = math.nan
        confirm_vwap = math.nan
        persists_prior = False
        persists_vwap = False
        if not quality:
            reason = "incomplete_or_mixed_cash_prefix"
        else:
            volume = block.volume.astype(float)
            total_volume = float(volume.sum())
            if total_volume <= 0:
                reason = "zero_cash_volume"
            else:
                typical = (block.high + block.low + block.close) / 3.0
                confirm_vwap = float((typical * volume).sum() / total_volume)
                confirm_close = float(block.close.iloc[-1])
                side = int(row.side)
                prior_close = float(row.prior_session_close)
                persists_prior = side * (confirm_close - prior_close) > 0
                persists_vwap = side * (confirm_close - confirm_vwap) > 0
                if not persists_prior:
                    reason = "morning_direction_did_not_persist"
                elif not persists_vwap:
                    reason = "wrong_side_of_cash_vwap"
        available_at = last_bar + pd.Timedelta(minutes=1)
        if available_at >= entry:
            raise AssertionError("cash confirmation is not strictly before entry")
        rows.append({
            "candidate_id": f"{CASH_MOMENTUM}:{int(row.opportunity_id)}",
            "source_opportunity_id": int(row.opportunity_id),
            "cash_confirmed": bool(quality and persists_prior and persists_vwap),
            "cash_confirmation_reason": reason,
            "cash_confirmation_available_at": available_at,
            "cash_confirmation_close": confirm_close,
            "cash_confirmation_vwap": confirm_vwap,
            "persists_prior_close": persists_prior,
            "persists_cash_vwap": persists_vwap,
        })
    return pd.DataFrame(rows)


def _minute_touch_state(minute: pd.DataFrame) -> pd.DataFrame:
    """Recreate the frozen one-minute EMA/ATR touch state without future data."""
    frame = _validate_minute(minute)
    eligible = frame.eligible.astype(bool)
    gap = frame.index.to_series().diff().ne(pd.Timedelta(minutes=1))
    roll = frame.instrument_id.ne(frame.instrument_id.shift())
    reset = gap | roll | ~eligible | ~eligible.shift(fill_value=False)
    frame["segment"] = reset.cumsum().to_numpy()
    group = frame.groupby("segment", sort=False)
    previous = group.close.shift(1)
    true_range = pd.concat([
        frame.high - frame.low,
        (frame.high - previous).abs(),
        (frame.low - previous).abs(),
    ], axis=1).max(axis=1)
    frame["atr14"] = true_range.groupby(frame.segment, sort=False).transform(
        lambda values: values.rolling(14, min_periods=14).mean()
    )
    frame["ema20"] = group.close.transform(
        lambda values: values.ewm(span=20, adjust=False, min_periods=20).mean()
    )
    long_touch = frame.low.le(frame.ema20 + 0.20 * frame.atr14)
    short_touch = frame.high.ge(frame.ema20 - 0.20 * frame.atr14)
    previous_long = long_touch.groupby(frame.segment, sort=False).shift(1).fillna(False)
    previous_short = short_touch.groupby(frame.segment, sort=False).shift(1).fillna(False)
    return pd.DataFrame({
        "instrument_id": frame.instrument_id.astype("int64"),
        "feature_eligible": eligible & frame.atr14.notna() & frame.ema20.notna(),
        "long_touch_now": long_touch,
        "short_touch_now": short_touch,
        "long_touch_previous": previous_long.astype(bool),
        "short_touch_previous": previous_short.astype(bool),
        "ema20": frame.ema20,
        "atr14": frame.atr14,
    }, index=frame.index)


def build_trend_freshness_features(
    minute: pd.DataFrame,
    opportunities: pd.DataFrame,
) -> pd.DataFrame:
    """Require the EMA20 touch on the signal bar or immediately prior bar."""
    _require(
        opportunities,
        {
            "opportunity_id", "signal_bar_open", "prospective_fill_time",
            "side", "instrument_id",
        },
        "trend opportunities",
    )
    if opportunities.opportunity_id.duplicated().any():
        raise ValueError("trend opportunity IDs must be unique")
    state = _minute_touch_state(minute)
    signals = _utc(opportunities.signal_bar_open, "signal_bar_open")
    fills = _utc(opportunities.prospective_fill_time, "prospective_fill_time")
    lookup = state.reindex(pd.DatetimeIndex(signals).as_unit("ns")).reset_index(drop=True)
    rows: list[dict] = []
    for index, row in enumerate(opportunities.itertuples(index=False)):
        feature = lookup.iloc[index]
        side = int(row.side)
        contract_ok = (
            pd.notna(feature.instrument_id)
            and int(feature.instrument_id) == int(row.instrument_id)
        )
        quality = bool(contract_ok and feature.feature_eligible)
        now = bool(feature.long_touch_now if side == 1 else feature.short_touch_now) if quality else False
        previous = bool(
            feature.long_touch_previous if side == 1 else feature.short_touch_previous
        ) if quality else False
        fresh = bool(quality and (now or previous))
        available_at = signals.iloc[index] + pd.Timedelta(minutes=1)
        if available_at > fills.iloc[index]:
            raise AssertionError("trend freshness becomes available after entry")
        rows.append({
            "candidate_id": f"{TREND_PULLBACK}:{int(row.opportunity_id)}",
            "source_opportunity_id": int(row.opportunity_id),
            "trend_fresh": fresh,
            "touch_bars_ago": 0 if now else (1 if previous else np.nan),
            "trend_feature_available_at": available_at,
            "signal_ema20": float(feature.ema20) if quality else np.nan,
            "signal_atr14": float(feature.atr14) if quality else np.nan,
            "trend_feature_quality": quality,
        })
    return pd.DataFrame(rows)


def attach_confirmation_features(
    candidates: pd.DataFrame,
    cash_features: pd.DataFrame,
    trend_features: pd.DataFrame,
) -> pd.DataFrame:
    """Attach signal-only feature flags to normalized candidate outcomes."""
    _require(candidates, {"candidate_id", "sleeve", "entry_time", "source_available_at"}, "candidates")
    if candidates.candidate_id.duplicated().any():
        raise ValueError("candidate IDs must be unique")
    result = candidates.copy()
    result = result.merge(
        cash_features,
        on="candidate_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_cash"),
    )
    result = result.merge(
        trend_features,
        on="candidate_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_trend"),
    )
    result["cash_confirmed"] = result.cash_confirmed.fillna(False).astype(bool)
    result["trend_fresh"] = result.trend_fresh.fillna(False).astype(bool)
    cash_rows = result.sleeve.eq(CASH_MOMENTUM)
    trend_rows = result.sleeve.eq(TREND_PULLBACK)
    if result.loc[cash_rows, "cash_confirmation_available_at"].isna().any():
        raise ValueError("cash candidate is missing confirmation features")
    if result.loc[trend_rows, "trend_feature_available_at"].isna().any():
        raise ValueError("trend candidate is missing freshness features")
    entry = _utc(result.entry_time, "entry_time")
    cash_available = pd.to_datetime(
        result.cash_confirmation_available_at, utc=True, errors="coerce"
    )
    trend_available = pd.to_datetime(
        result.trend_feature_available_at, utc=True, errors="coerce"
    )
    if (cash_rows & (cash_available >= entry)).any():
        raise ValueError("cash confirmation is not strictly before entry")
    if (trend_rows & (trend_available > entry)).any():
        raise ValueError("trend freshness is available after entry")
    source_available = _utc(result.source_available_at, "source_available_at")
    # The actual decision time is the latest applicable input.  Replacing the
    # source time with a feature time could accidentally move availability
    # backward; retaining source alone could omit a later confirmation.
    decision = source_available.copy()
    decision.loc[cash_rows] = pd.concat(
        [source_available.loc[cash_rows], cash_available.loc[cash_rows]], axis=1
    ).max(axis=1)
    decision.loc[trend_rows] = pd.concat(
        [source_available.loc[trend_rows], trend_available.loc[trend_rows]], axis=1
    ).max(axis=1)
    if (decision > entry).any():
        raise ValueError("candidate decision inputs become available after entry")
    result["decision_available_at"] = decision
    return result


def _stream_flags(stream: str) -> tuple[bool, bool, bool]:
    if stream not in PREDECLARED_STREAMS:
        raise ValueError(f"unknown predeclared stream: {stream}")
    state_router = stream != ALWAYS_ON_CONTROL
    cash_confirm = stream in (CASH_CONFIRM, BOTH_CONFIRM)
    fresh_trend = stream in (FRESH_TREND, BOTH_CONFIRM)
    return state_router, cash_confirm, fresh_trend


def select_stream_candidates(
    candidates: pd.DataFrame,
    stream: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply a predeclared market-state and confirmation policy."""
    _require(
        candidates,
        {
            "candidate_id", "sleeve", "regime", "cash_confirmed",
            "trend_fresh", "entry_time", "exit_time", "decision_available_at",
        },
        "featured candidates",
    )
    state_router, require_cash, require_fresh = _stream_flags(stream)
    frame = candidates.copy()
    frame["entry_time"] = _utc(frame.entry_time, "entry_time")
    frame["exit_time"] = _utc(frame.exit_time, "exit_time")
    frame["decision_available_at"] = _utc(
        frame.decision_available_at, "decision_available_at"
    )
    if (frame.decision_available_at > frame.entry_time).any():
        raise ValueError("stream candidate uses future information")
    allowed_sleeves = frame.sleeve.isin(SLEEVE_PRIORITY)
    reason = pd.Series("eligible", index=frame.index, dtype="object")
    reason.loc[~allowed_sleeves] = "unsupported_sleeve"
    keep = allowed_sleeves.copy()

    if state_router:
        regime_ok = (
            frame.sleeve.eq(CASH_MOMENTUM)
            | (frame.sleeve.eq(TREND_PULLBACK) & frame.regime.astype(str).str.startswith("trend_"))
            | (frame.sleeve.eq(RANGE_REJECTION) & frame.regime.astype(str).str.startswith("balance_"))
        )
        reason.loc[keep & ~regime_ok] = "regime_mismatch"
        keep &= regime_ok
    if require_cash:
        rejected = keep & frame.sleeve.eq(CASH_MOMENTUM) & ~_bool(
            frame.cash_confirmed, "cash_confirmed"
        )
        reason.loc[rejected] = "cash_not_confirmed"
        keep &= ~rejected
    if require_fresh:
        rejected = keep & frame.sleeve.eq(TREND_PULLBACK) & ~_bool(
            frame.trend_fresh, "trend_fresh"
        )
        reason.loc[rejected] = "trend_touch_not_fresh"
        keep &= ~rejected

    included = frame.loc[keep].copy().reset_index(drop=True)
    excluded = frame.loc[~keep, ["candidate_id", "entry_time", "sleeve"]].copy()
    excluded["disposition"] = "suppressed"
    excluded["reason"] = reason.loc[~keep].to_numpy()
    excluded["selected_candidate_id"] = None
    return included, excluded.reset_index(drop=True)


def route_candidates(
    candidates: pd.DataFrame,
    *,
    trend_daily_cap: int | None = None,
    reentry_delay_minutes: int = 0,
    daily_realized_stop: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Route chronologically with one position and optional causal controls.

    ``daily_realized_stop`` is evaluated only after a selected trade is known
    flat.  It therefore cannot cap that trade's intraday loss or an opening gap.
    """
    _require(
        candidates,
        {"candidate_id", "sleeve", "entry_time", "exit_time", "net_dollars"},
        "route candidates",
    )
    if trend_daily_cap is not None and trend_daily_cap <= 0:
        raise ValueError("trend_daily_cap must be positive")
    if reentry_delay_minutes < 0:
        raise ValueError("reentry delay cannot be negative")
    if daily_realized_stop is not None and daily_realized_stop <= 0:
        raise ValueError("daily realized stop must be positive")
    frame = candidates.copy()
    if frame.candidate_id.duplicated().any():
        raise ValueError("route candidate IDs must be unique")
    frame["entry_time"] = _utc(frame.entry_time, "entry_time")
    frame["exit_time"] = _utc(frame.exit_time, "exit_time")
    frame["net_dollars"] = pd.to_numeric(frame.net_dollars, errors="raise")
    frame["_priority"] = frame.sleeve.map(SLEEVE_PRIORITY)
    if frame._priority.isna().any():
        raise ValueError("missing sleeve priority")
    frame = frame.sort_values(
        ["entry_time", "_priority", "candidate_id"], kind="mergesort"
    )

    selected: list[pd.Series] = []
    audits: list[dict] = []
    free_at: pd.Timestamp | None = None
    pending_close: tuple[pd.Timestamp, str, float] | None = None
    realized_by_date: dict[str, float] = {}
    trend_count: dict[str, int] = {}

    for stamp, contenders in frame.groupby("entry_time", sort=True):
        stamp = pd.Timestamp(stamp)
        if pending_close is not None and pending_close[0] <= stamp:
            close_time, entry_date, pnl = pending_close
            realized_by_date[entry_date] = realized_by_date.get(entry_date, 0.0) + pnl
            pending_close = None
        local_date = stamp.tz_convert(NEW_YORK).strftime("%Y-%m-%d")
        contenders = contenders.sort_values(
            ["_priority", "candidate_id"], kind="mergesort"
        )
        if free_at is not None and stamp < free_at:
            for contender in contenders.itertuples():
                audits.append({
                    "candidate_id": contender.candidate_id,
                    "entry_time": stamp,
                    "sleeve": contender.sleeve,
                    "disposition": "suppressed",
                    "reason": "position_or_reentry_lock",
                    "selected_candidate_id": None,
                })
            continue
        if (
            daily_realized_stop is not None
            and realized_by_date.get(local_date, 0.0) <= -float(daily_realized_stop)
        ):
            for contender in contenders.itertuples():
                audits.append({
                    "candidate_id": contender.candidate_id,
                    "entry_time": stamp,
                    "sleeve": contender.sleeve,
                    "disposition": "suppressed",
                    "reason": "daily_realized_stop",
                    "selected_candidate_id": None,
                })
            continue

        eligible_rows: list[int] = []
        for index, contender in contenders.iterrows():
            capped = (
                trend_daily_cap is not None
                and contender.sleeve == TREND_PULLBACK
                and trend_count.get(local_date, 0) >= trend_daily_cap
            )
            if capped:
                audits.append({
                    "candidate_id": contender.candidate_id,
                    "entry_time": stamp,
                    "sleeve": contender.sleeve,
                    "disposition": "suppressed",
                    "reason": "trend_daily_cap",
                    "selected_candidate_id": None,
                })
            else:
                eligible_rows.append(index)
        if not eligible_rows:
            continue
        available = contenders.loc[eligible_rows]
        winner = available.iloc[0]
        selected.append(winner)
        if winner.sleeve == TREND_PULLBACK:
            trend_count[local_date] = trend_count.get(local_date, 0) + 1
        exit_time = pd.Timestamp(winner.exit_time)
        free_at = exit_time + pd.Timedelta(minutes=reentry_delay_minutes)
        pending_close = (exit_time, local_date, float(winner.net_dollars))
        for _, contender in available.iterrows():
            chosen = contender.candidate_id == winner.candidate_id
            audits.append({
                "candidate_id": contender.candidate_id,
                "entry_time": stamp,
                "sleeve": contender.sleeve,
                "disposition": "selected" if chosen else "suppressed",
                "reason": "available" if chosen else "simultaneous_lower_priority",
                "selected_candidate_id": winner.candidate_id,
            })
    trades = (
        pd.DataFrame(selected).drop(columns="_priority").reset_index(drop=True)
        if selected else frame.drop(columns="_priority").iloc[0:0].copy()
    )
    audit = pd.DataFrame(audits, columns=[
        "candidate_id", "entry_time", "sleeve", "disposition", "reason",
        "selected_candidate_id",
    ])
    return trades, audit


def build_predeclared_streams(
    candidates: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Build all frozen controls and the sole primary stream."""
    trades: dict[str, pd.DataFrame] = {}
    audits: dict[str, pd.DataFrame] = {}
    for stream in PREDECLARED_STREAMS:
        included, prefilter_audit = select_stream_candidates(candidates, stream)
        cap = FRESH_TREND_DAILY_CAP if stream in (FRESH_TREND, BOTH_CONFIRM) else None
        routed, route_audit = route_candidates(included, trend_daily_cap=cap)
        trades[stream] = routed
        audits[stream] = pd.concat(
            [prefilter_audit, route_audit], ignore_index=True
        ).sort_values(["entry_time", "candidate_id"], kind="mergesort").reset_index(drop=True)
    return trades, audits

