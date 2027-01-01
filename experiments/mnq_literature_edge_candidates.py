"""Causal MNQ candidates derived from published intraday effects.

The module only creates prospective opportunities.  It does not inspect P/L,
select parameters from outcomes, model an account, or place orders.

``NY_VWAP_LIQUIDITY_REVERSAL`` looks for a two-stage cash-session mean
reversion: a low-trend close beyond two causal residual standard deviations
arms the setup, and the first later close back inside 1.5 standard deviations
must be a reversal candle.  The fill is the next minute's open.

``NY_CASH_INTRADAY_MOMENTUM`` uses the sign of the previous complete New York
cash-session close to the current 09:59 close.  That direction is known at
10:00, for a 15:30-open entry and a planned 16:00-open exit.  The generator
requires the entry row but leaves future-path qualification to the evaluator.
The current 09:30-open to 09:59-close sign is exported only as a predeclared
diagnostic variant.
"""
from __future__ import annotations

import math
from typing import Final

import numpy as np
import pandas as pd


NEW_YORK: Final = "America/New_York"
TICK: Final = 0.25
VWAP_FAMILY: Final = "NY_VWAP_LIQUIDITY_REVERSAL"
MOMENTUM_FAMILY: Final = "NY_CASH_INTRADAY_MOMENTUM"
MOMENTUM_PRIMARY_VARIANT: Final = "PRIOR_CLOSE_TO_1000"
MOMENTUM_DIAGNOSTIC_VARIANT: Final = "OPENING_30M"

VWAP_SIGMA_LOOKBACK: Final = 30
VWAP_ARM_SIGMA: Final = 2.0
VWAP_REENTRY_SIGMA: Final = 1.5
EFFICIENCY_LOOKBACK: Final = 30
MAX_EFFICIENCY_RATIO: Final = 0.35
VWAP_SLOPE_LOOKBACK: Final = 15
MAX_VWAP_SLOPE_ATR: Final = 0.5
ATR_LOOKBACK: Final = 14
VWAP_COOLDOWN_MINUTES: Final = 15
VWAP_MAX_ENTRIES_PER_DAY: Final = 3

REQUIRED_COLUMNS: Final = {
    "open", "high", "low", "close", "volume", "instrument_id", "eligible"
}
STANDARD_COLUMNS: Final = [
    "opportunity_id", "prospective_fill_time", "signal_bar_open", "family",
    "strategy_id", "side", "direction", "stop", "instrument_id",
    "source_available_at", "session", "time_bucket", "trend_aligned",
    "vwap_aligned", "volume_ratio", "volatility_ratio",
    "five_trend_strength", "compression_ratio", "frozen_atr", "level_type",
]


def _timestamp_bound(value: str | pd.Timestamp | None) -> pd.Timestamp | None:
    if value is None:
        return None
    result = pd.Timestamp(value)
    if result.tzinfo is None:
        return result.tz_localize("UTC")
    return result.tz_convert("UTC")


def _validate_minute(minute: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(REQUIRED_COLUMNS - set(minute.columns))
    if missing:
        raise ValueError(f"minute data missing columns: {missing}")
    if not isinstance(minute.index, pd.DatetimeIndex) or minute.index.tz is None:
        raise ValueError("minute data needs a timezone-aware index")
    if minute.empty or minute.index.has_duplicates or not minute.index.is_monotonic_increasing:
        raise ValueError("minute data needs a nonempty unique increasing index")
    frame = minute.copy()
    frame.index = frame.index.tz_convert("UTC").as_unit("ns")
    numeric = frame[["open", "high", "low", "close", "volume"]].apply(
        pd.to_numeric, errors="coerce"
    )
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("minute OHLCV values must be finite")
    if (
        numeric[["open", "high", "low", "close"]].le(0).any().any()
        or numeric.volume.lt(0).any()
        or numeric.high.lt(numeric[["open", "close", "low"]].max(axis=1)).any()
        or numeric.low.gt(numeric[["open", "close", "high"]].min(axis=1)).any()
    ):
        raise ValueError("minute OHLCV values are invalid")
    frame[["open", "high", "low", "close", "volume"]] = numeric
    return frame


def _round_stop(value: float, *, up: bool) -> float:
    scaled = value / TICK
    result = math.ceil(scaled - 1e-10) if up else math.floor(scaled + 1e-10)
    return round(result * TICK, 10)


def _time_bucket(stamp: pd.Timestamp) -> str:
    local = stamp.tz_convert(NEW_YORK)
    clock = local.hour * 60 + local.minute
    if clock < 11 * 60 + 30:
        return "NY cash early"
    if clock < 13 * 60 + 30:
        return "NY cash middle"
    return "NY cash late"


def _empty(extra: list[str] | None = None) -> pd.DataFrame:
    columns = list(STANDARD_COLUMNS)
    for column in extra or []:
        if column not in columns:
            columns.append(column)
    return pd.DataFrame(columns=columns)


def _assign_ids_and_filter(
    rows: list[dict], start: str | pd.Timestamp | None, end: str | pd.Timestamp | None,
    *, extra: list[str] | None = None,
) -> pd.DataFrame:
    if not rows:
        return _empty(extra)
    result = pd.DataFrame(rows)
    result["prospective_fill_time"] = pd.to_datetime(
        result.prospective_fill_time, utc=True
    )
    result["signal_bar_open"] = pd.to_datetime(result.signal_bar_open, utc=True)
    result["source_available_at"] = pd.to_datetime(
        result.source_available_at, utc=True
    )
    start_stamp, end_stamp = _timestamp_bound(start), _timestamp_bound(end)
    keep = pd.Series(True, index=result.index)
    if start_stamp is not None:
        keep &= result.prospective_fill_time.ge(start_stamp)
    if end_stamp is not None:
        keep &= result.prospective_fill_time.lt(end_stamp)
    result = result.loc[keep].sort_values(
        ["prospective_fill_time", "family"], kind="mergesort"
    ).reset_index(drop=True)
    result.insert(0, "opportunity_id", np.arange(len(result), dtype=int))
    leading = [column for column in STANDARD_COLUMNS if column in result.columns]
    trailing = [column for column in result.columns if column not in leading]
    return result[leading + trailing]


def _cash_groups(frame: pd.DataFrame, *, end_minute: int) -> list[pd.DataFrame]:
    local = frame.index.tz_convert(NEW_YORK)
    clock = local.hour * 60 + local.minute
    cash = frame.loc[
        (local.dayofweek < 5) & (clock >= 9 * 60 + 30) & (clock < end_minute)
    ].copy()
    if cash.empty:
        return []
    local_cash = cash.index.tz_convert(NEW_YORK)
    cash["_cash_date"] = local_cash.tz_localize(None).normalize().to_numpy()
    return [group.drop(columns="_cash_date") for _, group in cash.groupby(
        "_cash_date", sort=True
    )]


def _vwap_features(day: pd.DataFrame) -> pd.DataFrame:
    result = day.copy()
    local_date = day.index[0].tz_convert(NEW_YORK).normalize()
    expected_start = local_date + pd.Timedelta(hours=9, minutes=30)
    expected = pd.date_range(
        expected_start, periods=len(day), freq="min"
    ).tz_convert("UTC").as_unit("ns")
    exact_prefix = day.index.equals(expected)
    if exact_prefix:
        exact = pd.Series(True, index=day.index)
    else:
        exact = pd.Series(day.index == expected, index=day.index).cummin().astype(bool)
    instrument = pd.to_numeric(day.instrument_id, errors="coerce")
    first_instrument = instrument.iloc[0]
    same_instrument = instrument.eq(first_instrument).cummin().astype(bool)
    eligible = day.eligible.fillna(False).astype(bool).cummin().astype(bool)
    result["quality_prefix"] = (
        exact & same_instrument & eligible & instrument.gt(0).cummin().astype(bool)
    )

    typical = (day.high + day.low + day.close) / 3.0
    cumulative_volume = day.volume.cumsum()
    result["vwap"] = (typical * day.volume).cumsum() / cumulative_volume.replace(0, np.nan)
    result["residual"] = day.close - result.vwap
    result["residual_sigma"] = result.residual.shift(1).rolling(
        VWAP_SIGMA_LOOKBACK, min_periods=VWAP_SIGMA_LOOKBACK
    ).std(ddof=0)

    prior_close = day.close.shift(1)
    true_range = pd.concat([
        day.high - day.low,
        (day.high - prior_close).abs(),
        (day.low - prior_close).abs(),
    ], axis=1).max(axis=1)
    result["atr14"] = true_range.rolling(
        ATR_LOOKBACK, min_periods=ATR_LOOKBACK
    ).mean()
    path = day.close.diff().abs().rolling(
        EFFICIENCY_LOOKBACK, min_periods=EFFICIENCY_LOOKBACK
    ).sum()
    displacement = (day.close - day.close.shift(EFFICIENCY_LOOKBACK)).abs()
    result["efficiency_ratio"] = displacement / path.replace(0, np.nan)
    result.loc[path.eq(0), "efficiency_ratio"] = 0.0
    result["vwap_slope15"] = result.vwap - result.vwap.shift(VWAP_SLOPE_LOOKBACK)
    result["volume_median30"] = day.volume.shift(1).rolling(
        30, min_periods=20
    ).median()
    result["atr_median120"] = result.atr14.shift(1).rolling(
        120, min_periods=30
    ).median()
    return result


def build_vwap_liquidity_reversal(
    minute: pd.DataFrame,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Build causal New York cash-session VWAP reversal opportunities.

    A data gap, contract change, or ineligible bar invalidates the rest of that
    cash session; VWAP is never silently restarted after a damaged prefix.
    Stops are one MNQ tick beyond the armed excursion.  At most three entries
    are emitted per date and prospective fills must be at least 15 minutes apart.
    """
    frame = _validate_minute(minute)
    rows: list[dict] = []
    for raw_day in _cash_groups(frame, end_minute=15 * 60 + 30):
        day = _vwap_features(raw_day)
        armed_side = 0
        arm_time: pd.Timestamp | None = None
        excursion = math.nan
        entries = 0
        last_fill: pd.Timestamp | None = None

        for stamp, bar in day.iterrows():
            if not bool(bar.quality_prefix):
                armed_side, arm_time, excursion = 0, None, math.nan
                continue
            values = (
                bar.vwap, bar.residual_sigma, bar.atr14,
                bar.efficiency_ratio, bar.vwap_slope15,
            )
            if not all(math.isfinite(float(value)) for value in values):
                continue
            sigma = float(bar.residual_sigma)
            atr = float(bar.atr14)
            if sigma <= 0 or atr <= 0:
                continue

            if armed_side:
                if armed_side == 1:
                    excursion = min(excursion, float(bar.low))
                    returned_inside = float(bar.close) >= float(bar.vwap) - VWAP_REENTRY_SIGMA * sigma
                    reversal = float(bar.close) > float(bar.open)
                else:
                    excursion = max(excursion, float(bar.high))
                    returned_inside = float(bar.close) <= float(bar.vwap) + VWAP_REENTRY_SIGMA * sigma
                    reversal = float(bar.close) < float(bar.open)
                if returned_inside and stamp > arm_time:
                    fill = stamp + pd.Timedelta(minutes=1)
                    fill_local = fill.tz_convert(NEW_YORK)
                    in_window = (
                        fill_local.date() == stamp.tz_convert(NEW_YORK).date()
                        and fill_local.hour * 60 + fill_local.minute < 15 * 60 + 30
                    )
                    cooldown_ok = (
                        last_fill is None
                        or fill - last_fill >= pd.Timedelta(minutes=VWAP_COOLDOWN_MINUTES)
                    )
                    if reversal and in_window and cooldown_ok and entries < VWAP_MAX_ENTRIES_PER_DAY:
                        side = armed_side
                        stop = _round_stop(
                            excursion - TICK if side == 1 else excursion + TICK,
                            up=side < 0,
                        )
                        volume_median = float(bar.volume_median30)
                        atr_median = float(bar.atr_median120)
                        rows.append({
                            "prospective_fill_time": fill,
                            "signal_bar_open": stamp,
                            "family": VWAP_FAMILY,
                            "strategy_id": "MNQ_NY_VWAP_LIQUIDITY_REVERSAL_V1",
                            "side": side,
                            "direction": "long" if side == 1 else "short",
                            "stop": stop,
                            "instrument_id": int(bar.instrument_id),
                            "source_available_at": fill,
                            "session": "NY cash",
                            "time_bucket": _time_bucket(fill),
                            "trend_aligned": False,
                            "vwap_aligned": False,
                            "volume_ratio": (
                                float(bar.volume) / volume_median
                                if math.isfinite(volume_median) and volume_median > 0 else np.nan
                            ),
                            "volatility_ratio": (
                                atr / atr_median
                                if math.isfinite(atr_median) and atr_median > 0 else np.nan
                            ),
                            "five_trend_strength": np.nan,
                            "compression_ratio": np.nan,
                            "frozen_atr": atr,
                            "level_type": "cash_vwap_excursion",
                            "armed_at": arm_time,
                            "armed_sigma": VWAP_ARM_SIGMA,
                            "reentry_sigma": VWAP_REENTRY_SIGMA,
                            "residual_sigma": sigma,
                            "efficiency_ratio": float(bar.efficiency_ratio),
                            "vwap_slope15": float(bar.vwap_slope15),
                            "signal_vwap": float(bar.vwap),
                            "excursion_price": excursion,
                        })
                        entries += 1
                        last_fill = fill
                    # The first close back inside consumes the armed excursion,
                    # even when the candle or entry-limit test rejects it.
                    armed_side, arm_time, excursion = 0, None, math.nan
                    continue

            low_trend = (
                float(bar.efficiency_ratio) <= MAX_EFFICIENCY_RATIO
                and abs(float(bar.vwap_slope15)) <= MAX_VWAP_SLOPE_ATR * atr
            )
            if armed_side == 0 and low_trend:
                lower = float(bar.vwap) - VWAP_ARM_SIGMA * sigma
                upper = float(bar.vwap) + VWAP_ARM_SIGMA * sigma
                if float(bar.close) < lower:
                    armed_side, arm_time, excursion = 1, stamp, float(bar.low)
                elif float(bar.close) > upper:
                    armed_side, arm_time, excursion = -1, stamp, float(bar.high)

    extras = [
        "armed_at", "armed_sigma", "reentry_sigma", "residual_sigma",
        "efficiency_ratio", "vwap_slope15", "signal_vwap", "excursion_price",
    ]
    return _assign_ids_and_filter(rows, start, end, extra=extras)


def _expected_block(
    frame: pd.DataFrame, local_date: pd.Timestamp, start_minute: int, end_minute: int
) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    day = pd.Timestamp(local_date).tz_localize(NEW_YORK)
    expected = pd.date_range(
        day + pd.Timedelta(minutes=start_minute),
        day + pd.Timedelta(minutes=end_minute),
        freq="min",
        inclusive="left",
    ).tz_convert("UTC").as_unit("ns")
    # Reindexing is both stricter and much faster than rescanning the full
    # multi-year minute index for every cash-session block. Missing minutes
    # remain explicit NaN rows and are rejected by _complete_same_contract.
    return frame.reindex(expected), expected


def _complete_same_contract(block: pd.DataFrame, expected: pd.DatetimeIndex) -> bool:
    instruments = pd.to_numeric(block.instrument_id, errors="coerce")
    return (
        len(block) == len(expected)
        and block.index.equals(expected)
        and bool(block.eligible.fillna(False).astype(bool).all())
        and bool(instruments.notna().all())
        and bool(instruments.gt(0).all())
        and instruments.nunique(dropna=False) == 1
    )


def _opening_atr(opening: pd.DataFrame, prior_close: float) -> float:
    previous = pd.Series(
        np.r_[prior_close, opening.close.to_numpy(dtype=float)[:-1]],
        index=opening.index,
    )
    true_range = pd.concat([
        opening.high - opening.low,
        (opening.high - previous).abs(),
        (opening.low - previous).abs(),
    ], axis=1).max(axis=1)
    return float(true_range.iloc[-ATR_LOOKBACK:].mean())


def build_cash_intraday_momentum(
    minute: pd.DataFrame,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Build the prior-close-to-10:00 New York intraday momentum candidate.

    The immediately preceding observed RTH block (09:30--15:59), current opening
    block (09:30--09:59), and 15:30 fill row must be complete, eligible, and use
    one unchanged contract. Weekends and full holidays are skipped, while a
    damaged prior RTH session rejects the next signal. The future 15:30--16:00
    execution path is deliberately left for the outcome audit. ``stop`` is a
    causal opening-range structural diagnostic for schema compatibility; the
    literature rule exits at 16:00 and does not use that stop.
    """
    frame = _validate_minute(minute)
    local = frame.index.tz_convert(NEW_YORK)
    dated = frame.copy()
    dated["_local_date"] = local.tz_localize(None).normalize().to_numpy()
    by_date = {
        pd.Timestamp(date): group.drop(columns="_local_date")
        for date, group in dated.groupby("_local_date", sort=True)
    }
    dates = pd.Index(by_date).sort_values()
    complete_rth: dict[pd.Timestamp, pd.DataFrame] = {}
    observed_rth: set[pd.Timestamp] = set()
    for candidate in dates:
        candidate_date = pd.Timestamp(candidate)
        block, expected = _expected_block(
            by_date[candidate_date], candidate_date, 9 * 60 + 30, 16 * 60
        )
        if bool(block.open.notna().any()):
            observed_rth.add(candidate_date)
        if _complete_same_contract(block, expected):
            complete_rth[candidate_date] = block

    # A weekend or full holiday has no RTH observations, so the latest earlier
    # observed RTH date remains the prior session. If that observed session is
    # present but damaged, reject the next signal instead of silently falling
    # back to an older close.
    prior_observed: dict[pd.Timestamp, pd.Timestamp | None] = {}
    latest_observed: pd.Timestamp | None = None
    for candidate in dates:
        candidate_date = pd.Timestamp(candidate)
        prior_observed[candidate_date] = latest_observed
        if candidate_date in observed_rth:
            latest_observed = candidate_date
    rows: list[dict] = []
    for current in dates:
        current_date = pd.Timestamp(current)
        if current_date.dayofweek >= 5:
            continue
        prior_date = prior_observed[current_date]
        if prior_date is None or prior_date not in complete_rth:
            continue
        prior = complete_rth[prior_date]
        opening, expected_opening = _expected_block(
            by_date[current_date], current_date, 9 * 60 + 30, 10 * 60
        )
        fill_block, expected_fill = _expected_block(
            by_date[current_date], current_date, 15 * 60 + 30, 15 * 60 + 31
        )
        if not all((
            _complete_same_contract(opening, expected_opening),
            _complete_same_contract(fill_block, expected_fill),
        )):
            continue
        contract = int(prior.instrument_id.iloc[0])
        if any(int(block.instrument_id.iloc[0]) != contract for block in (
            opening, fill_block
        )):
            continue

        prior_close = float(prior.close.iloc[-1])
        opening_open = float(opening.open.iloc[0])
        opening_close = float(opening.close.iloc[-1])
        primary_move = opening_close - prior_close
        if abs(primary_move) < 1e-12:
            continue
        side = 1 if primary_move > 0 else -1
        opening_move = opening_close - opening_open
        opening_side = 1 if opening_move > 0 else -1 if opening_move < 0 else 0
        atr = _opening_atr(opening, prior_close)
        if not math.isfinite(atr) or atr <= 0:
            continue
        stop = _round_stop(
            float(opening.low.min()) - TICK if side == 1
            else float(opening.high.max()) + TICK,
            up=side < 0,
        )
        fill_time = expected_fill[0]
        source_available = expected_opening[-1] + pd.Timedelta(minutes=1)
        planned_exit = (
            pd.Timestamp(current_date).tz_localize(NEW_YORK)
            + pd.Timedelta(hours=16)
        ).tz_convert("UTC")
        prior_opening, prior_expected_opening = _expected_block(
            by_date[prior_date], prior_date, 9 * 60 + 30, 10 * 60
        )
        prior_opening_volume = (
            float(prior_opening.volume.sum())
            if _complete_same_contract(prior_opening, prior_expected_opening) else math.nan
        )
        rows.append({
            "prospective_fill_time": fill_time,
            "signal_bar_open": expected_opening[-1],
            "family": MOMENTUM_FAMILY,
            "strategy_id": "MNQ_NY_PRIOR_CLOSE_TO_1000_MOMENTUM_V1",
            "side": side,
            "direction": "long" if side == 1 else "short",
            "stop": stop,
            "instrument_id": contract,
            "source_available_at": source_available,
            "session": "NY cash",
            "time_bucket": "NY cash close",
            "trend_aligned": True,
            "vwap_aligned": False,
            "volume_ratio": (
                float(opening.volume.sum()) / prior_opening_volume
                if math.isfinite(prior_opening_volume) and prior_opening_volume > 0
                else np.nan
            ),
            "volatility_ratio": np.nan,
            "five_trend_strength": np.nan,
            "compression_ratio": np.nan,
            "frozen_atr": atr,
            "level_type": "prior_rth_close",
            "direction_variant": MOMENTUM_PRIMARY_VARIANT,
            "literature_side": side,
            "opening_half_hour_side": opening_side,
            "prior_session_close": prior_close,
            "opening_half_hour_open": opening_open,
            "opening_half_hour_close": opening_close,
            "prior_close_to_opening_close_return": opening_close / prior_close - 1.0,
            "opening_half_hour_return": opening_close / opening_open - 1.0,
            "planned_exit_time": planned_exit,
            "hold_minutes": 30,
            "stop_role": "diagnostic_only_fixed_time_exit",
        })
    extras = [
        "direction_variant", "literature_side", "opening_half_hour_side",
        "prior_session_close", "opening_half_hour_open", "opening_half_hour_close",
        "prior_close_to_opening_close_return", "opening_half_hour_return",
        "planned_exit_time", "hold_minutes", "stop_role",
    ]
    result = _assign_ids_and_filter(rows, start, end, extra=extras)
    if not result.empty:
        result["planned_exit_time"] = pd.to_datetime(result.planned_exit_time, utc=True)
    return result


def build_candidates(
    minute: pd.DataFrame,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Return both frozen candidate families and count diagnostics."""
    vwap = build_vwap_liquidity_reversal(minute, start, end)
    momentum = build_cash_intraday_momentum(minute, start, end)
    combined = pd.concat([vwap, momentum], ignore_index=True, sort=False)
    if not combined.empty:
        combined = combined.sort_values(
            ["prospective_fill_time", "family"], kind="mergesort"
        ).reset_index(drop=True)
        combined["opportunity_id"] = np.arange(len(combined), dtype=int)
    diagnostics = {
        "opportunities": int(len(combined)),
        "by_family": {
            str(key): int(value)
            for key, value in combined.family.value_counts().sort_index().items()
        } if len(combined) else {},
        "vwap_parameters": {
            "arm_sigma": VWAP_ARM_SIGMA,
            "reentry_sigma": VWAP_REENTRY_SIGMA,
            "efficiency_ratio_max": MAX_EFFICIENCY_RATIO,
            "vwap_slope_atr_max": MAX_VWAP_SLOPE_ATR,
            "cooldown_minutes": VWAP_COOLDOWN_MINUTES,
            "max_entries_per_day": VWAP_MAX_ENTRIES_PER_DAY,
        },
        "momentum_primary_variant": MOMENTUM_PRIMARY_VARIANT,
        "momentum_diagnostic_variant": MOMENTUM_DIAGNOSTIC_VARIANT,
    }
    return combined, diagnostics

