"""Causal MGC scalp-opportunity generation, labeling, and walk-forward selection.

This is an event study, not an account simulation.  Each setup is evaluated
independently, so opportunity outcomes may overlap in time.  Only a setup that
survives the frozen 2025 validation gate should advance to a portfolio backtest.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from experiments.key_level_strategies_2026 import (
    _align_by_contract,
    build_level_context,
)


FAMILIES = {
    "TREND_PULLBACK": "5m trend with 1m EMA/VWAP pullback continuation",
    "LEVEL_SWEEP": "Prior-day or prior-week liquidity sweep and reclaim",
    "COMPRESSION_BREAKOUT": "20m compression followed by range and volume expansion",
}
ENTRY_WINDOWS = (
    {"timezone": "Europe/London", "start": 8 * 60, "end": 11 * 60,
     "label": "London"},
    {"timezone": "America/New_York", "start": 7 * 60, "end": 14 * 60,
     "label": "NY"},
)
HORIZONS = (5, 10, 15, 30)
TARGETS_R = (1.0, 1.25, 1.5, 2.0)
POINT_VALUE = 10.0
TICK = .1


def tick(value: float, *, up: bool) -> float:
    scaled = value / TICK
    rounded = math.ceil(scaled - 1e-10) if up else math.floor(scaled + 1e-10)
    return round(rounded * TICK, 10)


def _validate(frame: pd.DataFrame, name: str, *, volume: bool = False) -> pd.DataFrame:
    required = {"open", "high", "low", "close", "instrument_id", "eligible"}
    if volume:
        required.add("volume")
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{name} data missing columns: {missing}")
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
        raise ValueError(f"{name} data needs a timezone-aware index")
    if frame.empty or frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError(f"{name} data needs a nonempty unique increasing index")
    result = frame.copy()
    result.index = result.index.tz_convert("UTC").as_unit("ns")
    return result


def _session_dates(index: pd.DatetimeIndex) -> np.ndarray:
    local = index.tz_convert("America/New_York")
    dates = (
        local.tz_localize(None).normalize()
        + pd.to_timedelta((local.hour >= 18).astype(int), unit="D")
    )
    return dates.strftime("%Y-%m-%d").to_numpy()


def _session_and_bucket(index: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    session = np.full(len(index), "", dtype=object)
    bucket = np.full(len(index), "", dtype=object)
    allowed = np.zeros(len(index), dtype=bool)
    london = index.tz_convert("Europe/London")
    london_clock = london.hour * 60 + london.minute
    london_ok = (
        (london.dayofweek < 5) & (london_clock >= 480) & (london_clock < 660)
    )
    session[london_ok] = "London"
    bucket[london_ok & (london_clock < 570)] = "London early"
    bucket[london_ok & (london_clock >= 570)] = "London late"
    allowed |= london_ok

    ny = index.tz_convert("America/New_York")
    ny_clock = ny.hour * 60 + ny.minute
    ny_ok = (ny.dayofweek < 5) & (ny_clock >= 420) & (ny_clock < 840)
    session[ny_ok] = "NY"
    bucket[ny_ok & (ny_clock < 570)] = "NY early"
    bucket[ny_ok & (ny_clock >= 570) & (ny_clock < 690)] = "NY middle"
    bucket[ny_ok & (ny_clock >= 690)] = "NY late"
    allowed |= ny_ok
    return allowed, session, bucket


def _minute_features(minute: pd.DataFrame) -> pd.DataFrame:
    frame = _validate(minute, "minute", volume=True)
    eligible = frame.eligible.fillna(False).astype(bool)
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
    for span in (8, 20):
        frame[f"ema{span}"] = group.close.transform(
            lambda values, span=span: values.ewm(
                span=span, adjust=False, min_periods=span
            ).mean()
        )
    frame["volume_median30"] = group.volume.transform(
        lambda values: values.shift(1).rolling(30, min_periods=20).median()
    )
    frame["prior_high"] = group.high.shift(1)
    frame["prior_low"] = group.low.shift(1)
    frame["pullback_low4"] = group.low.transform(
        lambda values: values.rolling(4, min_periods=2).min()
    )
    frame["pullback_high4"] = group.high.transform(
        lambda values: values.rolling(4, min_periods=2).max()
    )
    frame["touch_long"] = frame.low.le(frame.ema20 + .20 * frame.atr14).groupby(
        frame.segment, sort=False
    ).transform(lambda values: values.rolling(4, min_periods=1).max().astype(bool))
    frame["touch_short"] = frame.high.ge(frame.ema20 - .20 * frame.atr14).groupby(
        frame.segment, sort=False
    ).transform(lambda values: values.rolling(4, min_periods=1).max().astype(bool))

    prior_high20 = group.high.transform(
        lambda values: values.shift(1).rolling(20, min_periods=20).max()
    )
    prior_low20 = group.low.transform(
        lambda values: values.shift(1).rolling(20, min_periods=20).min()
    )
    frame["prior_high20"], frame["prior_low20"] = prior_high20, prior_low20
    frame["prior_range20"] = prior_high20 - prior_low20
    frame["range_q30_120"] = frame.prior_range20.groupby(
        frame.segment, sort=False
    ).transform(
        lambda values: values.shift(1).rolling(120, min_periods=80).quantile(.30)
    )
    frame["atr_median240"] = frame.atr14.groupby(
        frame.segment, sort=False
    ).transform(lambda values: values.shift(1).rolling(240, min_periods=120).median())

    typical = (frame.high + frame.low + frame.close) / 3.0
    volume = frame.volume.clip(lower=0).astype(float)
    keys = pd.Series(
        list(zip(_session_dates(frame.index), frame.instrument_id.to_numpy())),
        index=frame.index, dtype="object",
    )
    cumulative_volume = volume.groupby(keys, sort=False).cumsum()
    frame["vwap"] = (typical * volume).groupby(keys, sort=False).cumsum().div(
        cumulative_volume.replace(0, np.nan)
    )
    return frame


def _decision_base(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame[["instrument_id"]].copy()
    result.index = result.index + pd.Timedelta(minutes=1)
    return result


def _align_context(frame: pd.DataFrame, market: dict) -> pd.DataFrame:
    base = _decision_base(frame)
    five = _validate(market["5m"], "five-minute")
    five["ema20_lag3"] = five.groupby("segment", sort=False).ema20.shift(3)
    five_context = five[[
        "instrument_id", "eligible", "close", "ema20", "ema50",
        "ema20_lag3", "atr14",
    ]].rename(columns={
        "eligible": "five_eligible", "close": "five_close",
        "ema20": "five_ema20", "ema50": "five_ema50",
        "atr14": "five_atr14",
    })
    five_aligned = _align_by_contract(base, five_context, max_age_days=1)
    levels = build_level_context(market)
    daily = _align_by_contract(
        base, levels["daily"][["instrument_id", "high", "low", "period"]]
        .rename(columns={"high": "daily_high", "low": "daily_low",
                         "period": "daily_period"}),
        max_age_days=5,
    )
    weekly = _align_by_contract(
        base, levels["weekly"][["instrument_id", "high", "low", "period"]]
        .rename(columns={"high": "weekly_high", "low": "weekly_low",
                         "period": "weekly_period"}),
        max_age_days=21,
    )
    output = pd.DataFrame(index=frame.index)
    for source in (five_aligned, daily, weekly):
        for column in source.columns:
            if column != "level_available_at":
                output[column] = source[column].to_numpy()
    return output


def _cooldown(raw: pd.Series, segments: pd.Series, bars: int = 5) -> pd.Series:
    prior = raw.groupby(segments, sort=False).transform(
        lambda values: values.shift(1).rolling(bars, min_periods=1).max()
    )
    return raw & ~prior.fillna(False).astype(bool)


def _make_family(frame: pd.DataFrame, raw_long: pd.Series, raw_short: pd.Series,
                 family: str, stop_style: str, level_type: pd.Series | None = None) -> pd.DataFrame:
    long = _cooldown(raw_long, frame.segment)
    short = _cooldown(raw_short, frame.segment)
    chosen = long ^ short
    rows = frame.loc[chosen].copy()
    sides = pd.Series(np.where(long.loc[rows.index], 1, -1), index=rows.index, dtype=int)
    minimum_multiple = .80 if family == "COMPRESSION_BREAKOUT" else .65
    minimum = minimum_multiple * rows.atr14
    if stop_style == "pullback":
        long_structure, short_structure = rows.pullback_low4 - TICK, rows.pullback_high4 + TICK
    else:
        long_structure, short_structure = rows.low - TICK, rows.high + TICK
    long_stop = pd.concat([long_structure, rows.close - minimum], axis=1).min(axis=1)
    short_stop = pd.concat([short_structure, rows.close + minimum], axis=1).max(axis=1)
    stops = pd.Series(np.where(sides.eq(1), long_stop, short_stop), index=rows.index)
    distance = (rows.close - stops) * sides
    keep = distance.gt(0) & distance.le(2.5 * rows.atr14)
    rows, sides, stops = rows.loc[keep], sides.loc[keep], stops.loc[keep]
    fill_index = rows.index + pd.Timedelta(minutes=1)
    out = pd.DataFrame({
        "prospective_fill_time": fill_index,
        "signal_bar_open": rows.index,
        "family": family,
        "side": sides.to_numpy(),
        "direction": np.where(sides.eq(1), "long", "short"),
        "stop": stops.to_numpy(),
        "instrument_id": rows.instrument_id.astype(int).to_numpy(),
        "source_available_at": fill_index,
        "session": rows.session.to_numpy(),
        "time_bucket": rows.time_bucket.to_numpy(),
        "trend_aligned": np.where(
            sides.eq(1), rows.five_trend_long, rows.five_trend_short
        ),
        "vwap_aligned": np.where(
            sides.eq(1), rows.close.gt(rows.vwap), rows.close.lt(rows.vwap)
        ),
        "volume_ratio": (rows.volume / rows.volume_median30).to_numpy(),
        "volatility_ratio": (rows.atr14 / rows.atr_median240).to_numpy(),
        "five_trend_strength": (
            (rows.five_ema20 - rows.five_ema50).abs() / rows.five_atr14
        ).to_numpy(),
        "compression_ratio": (rows.prior_range20 / rows.range_q30_120).to_numpy(),
        "frozen_atr": rows.atr14.to_numpy(),
    })
    if level_type is None:
        out["level_type"] = ""
    else:
        out["level_type"] = level_type.loc[rows.index].fillna("").to_numpy()
    return out


def build_opportunities(market: dict, start: str, end: str) -> tuple[pd.DataFrame, dict]:
    """Build three frequent setup families without calculating any outcome P/L."""
    start_stamp, end_stamp = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    warmup = start_stamp - pd.Timedelta(days=4)
    minute = market["minute"].loc[
        (market["minute"].index >= warmup) & (market["minute"].index < end_stamp)
    ]
    frame = _minute_features(minute)
    context = _align_context(frame, market)
    for column in context:
        frame[column] = context[column]
    decision_time = frame.index + pd.Timedelta(minutes=1)
    allowed, session, bucket = _session_and_bucket(decision_time)
    frame["session"], frame["time_bucket"] = session, bucket

    finite = frame[[
        "atr14", "ema8", "ema20", "volume_median30", "vwap",
        "prior_high", "prior_low", "atr_median240", "five_close",
        "five_ema20", "five_ema50", "ema20_lag3", "five_atr14",
    ]].notna().all(axis=1)
    quality = (
        frame.eligible.fillna(False).astype(bool)
        & frame.five_eligible.fillna(False).astype(bool)
        & finite & frame.atr14.gt(0) & frame.five_atr14.gt(0)
        & frame.volume_median30.gt(0) & np.asarray(allowed)
    )
    frame["five_trend_long"] = (
        frame.five_ema20.gt(frame.five_ema50)
        & frame.five_close.gt(frame.five_ema20)
        & frame.five_ema20.gt(frame.ema20_lag3)
    )
    frame["five_trend_short"] = (
        frame.five_ema20.lt(frame.five_ema50)
        & frame.five_close.lt(frame.five_ema20)
        & frame.five_ema20.lt(frame.ema20_lag3)
    )
    bar_range = frame.high - frame.low
    body = (frame.close - frame.open).abs()
    volume_ratio = frame.volume / frame.volume_median30

    trend_long = (
        quality & frame.five_trend_long & frame.ema8.ge(frame.ema20)
        & frame.close.gt(frame.vwap) & frame.touch_long
        & frame.close.gt(frame.prior_high) & frame.close.gt(frame.open)
        & body.ge(.15 * frame.atr14) & volume_ratio.ge(.60)
        & frame.close.ge(frame.low + .60 * bar_range)
    )
    trend_short = (
        quality & frame.five_trend_short & frame.ema8.le(frame.ema20)
        & frame.close.lt(frame.vwap) & frame.touch_short
        & frame.close.lt(frame.prior_low) & frame.close.lt(frame.open)
        & body.ge(.15 * frame.atr14) & volume_ratio.ge(.60)
        & frame.close.le(frame.low + .40 * bar_range)
    )

    lower_wick = np.minimum(frame.open, frame.close) - frame.low
    upper_wick = frame.high - np.maximum(frame.open, frame.close)
    daily_long = (
        frame.daily_low.notna() & frame.low.lt(frame.daily_low - .05 * frame.atr14)
        & frame.close.gt(frame.daily_low)
    )
    weekly_long = (
        frame.weekly_low.notna() & frame.low.lt(frame.weekly_low - .05 * frame.atr14)
        & frame.close.gt(frame.weekly_low)
    )
    daily_short = (
        frame.daily_high.notna() & frame.high.gt(frame.daily_high + .05 * frame.atr14)
        & frame.close.lt(frame.daily_high)
    )
    weekly_short = (
        frame.weekly_high.notna() & frame.high.gt(frame.weekly_high + .05 * frame.atr14)
        & frame.close.lt(frame.weekly_high)
    )
    sweep_long = (
        quality & (daily_long | weekly_long) & frame.close.gt(frame.open)
        & lower_wick.ge(.35 * bar_range) & volume_ratio.ge(.75)
    )
    sweep_short = (
        quality & (daily_short | weekly_short) & frame.close.lt(frame.open)
        & upper_wick.ge(.35 * bar_range) & volume_ratio.ge(.75)
    )
    level_type = pd.Series("", index=frame.index, dtype="object")
    level_type.loc[daily_long | daily_short] = "prior_day"
    level_type.loc[(weekly_long | weekly_short) & level_type.eq("")] = "prior_week"

    compression = frame.prior_range20.le(frame.range_q30_120)
    breakout_long = (
        quality & compression & frame.close.gt(frame.prior_high20 + .05 * frame.atr14)
        & frame.close.gt(frame.open) & body.ge(.45 * frame.atr14)
        & volume_ratio.ge(1.10) & frame.close.ge(frame.low + .70 * bar_range)
    )
    breakout_short = (
        quality & compression & frame.close.lt(frame.prior_low20 - .05 * frame.atr14)
        & frame.close.lt(frame.open) & body.ge(.45 * frame.atr14)
        & volume_ratio.ge(1.10) & frame.close.le(frame.low + .30 * bar_range)
    )

    families = [
        _make_family(frame, trend_long, trend_short, "TREND_PULLBACK", "pullback"),
        _make_family(frame, sweep_long, sweep_short, "LEVEL_SWEEP", "bar", level_type),
        _make_family(frame, breakout_long, breakout_short, "COMPRESSION_BREAKOUT", "bar"),
    ]
    opportunities = pd.concat(families, ignore_index=True)
    opportunities = opportunities.loc[
        (opportunities.prospective_fill_time >= start_stamp)
        & (opportunities.prospective_fill_time < end_stamp)
    ].sort_values(["prospective_fill_time", "family"], kind="mergesort").reset_index(drop=True)
    opportunities.insert(0, "opportunity_id", np.arange(len(opportunities), dtype=int))
    diagnostics = {
        "opportunities": len(opportunities),
        "by_family": opportunities.groupby("family").size().astype(int).to_dict(),
        "by_year": opportunities.groupby(
            opportunities.prospective_fill_time.dt.year
        ).size().astype(int).to_dict(),
    }
    return opportunities, diagnostics


def _simulate_path(path: pd.DataFrame, entry: float, stop: float, side: int,
                   target_r: float, horizon: int, commission: float,
                   slippage: float) -> dict:
    risk = (entry - stop) * side
    if not math.isfinite(risk) or risk <= 0:
        raise ValueError("Initial risk must be positive")
    target = tick(entry + side * target_r * risk, up=side < 0)
    for offset in range(horizon):
        row = path.iloc[offset]
        o, high, low = float(row.open), float(row.high), float(row.low)
        stop_hit = low <= stop if side == 1 else high >= stop
        target_hit = high >= target if side == 1 else low <= target
        if stop_hit:
            reference = min(o, stop) if side == 1 else max(o, stop)
            reason, elapsed = "stop", offset
            break
        if target_hit:
            reference, reason, elapsed = target, "target", offset
            break
    else:
        reference = float(path.open.iloc[horizon])
        reason, elapsed = "time", horizon
    exit_fill = tick(reference - side * slippage, up=side < 0)
    gross = (exit_fill - entry) * side * POINT_VALUE
    net = gross - 2 * commission
    return {
        "target_r": target_r, "horizon_minutes": horizon,
        "exit_reason": reason, "elapsed_minutes": elapsed,
        "entry_price": entry, "stop_price": stop, "target_price": target,
        "initial_r_points": risk, "gross_dollars": round(gross, 8),
        "commission_dollars": 2 * commission,
        "slippage_dollars": 2 * slippage * POINT_VALUE,
        "net_dollars": round(net, 8), "r_multiple": net / (risk * POINT_VALUE),
    }


def label_opportunities(minute: pd.DataFrame, opportunities: pd.DataFrame, *,
                        commission: float = 1.0, slippage: float = .1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Label independent outcomes; require a complete 30-minute future path."""
    frame = _validate(minute, "execution minute", volume=True)
    if commission < 0 or slippage < 0:
        raise ValueError("Costs must be nonnegative")
    locations = frame.index.get_indexer(
        pd.DatetimeIndex(opportunities.prospective_fill_time).as_unit("ns")
    )
    ns = frame.index.asi8
    ids = frame.instrument_id.to_numpy(dtype=np.int64)
    eligible = frame.eligible.fillna(False).to_numpy(dtype=bool)
    outcomes: list[dict] = []
    audit: list[dict] = []
    max_horizon = max(HORIZONS)

    for record, location in zip(opportunities.to_dict("records"), locations):
        reason = None
        if location < 0:
            reason = "missing_entry_minute"
        elif location + max_horizon >= len(frame):
            reason = "insufficient_future_minutes"
        else:
            end = location + max_horizon
            expected = np.arange(max_horizon + 1, dtype=np.int64) * 60_000_000_000
            if not np.array_equal(ns[location:end + 1] - ns[location], expected):
                reason = "missing_future_minute"
            elif not np.all(ids[location:end + 1] == ids[location]):
                reason = "contract_change_in_future_path"
            elif not np.all(eligible[location:end + 1]):
                reason = "ineligible_future_path"
            elif ids[location] != int(record["instrument_id"]):
                reason = "entry_contract_mismatch"
        if reason is not None:
            audit.append({"opportunity_id": record["opportunity_id"], "eligible": False,
                          "exclusion_reason": reason})
            continue
        side = int(record["side"])
        reference = float(frame.open.iloc[location])
        entry = tick(reference + side * slippage, up=side > 0)
        stop = tick(float(record["stop"]), up=side < 0)
        risk = (entry - stop) * side
        if not math.isfinite(risk) or risk <= 0 or risk > 3 * float(record["frozen_atr"]):
            audit.append({"opportunity_id": record["opportunity_id"], "eligible": False,
                          "exclusion_reason": "invalid_fill_adjusted_stop"})
            continue
        path = frame.iloc[location:location + max_horizon + 1]
        favorable = (
            path.high.to_numpy() - entry if side == 1
            else entry - path.low.to_numpy()
        )
        adverse = (
            path.low.to_numpy() - entry if side == 1
            else entry - path.high.to_numpy()
        )
        audit.append({
            "opportunity_id": record["opportunity_id"], "eligible": True,
            "exclusion_reason": "", "entry_reference": reference,
            "entry_price": entry, "initial_r_points": risk,
            "mfe_30_points": float(np.max(favorable)),
            "mae_30_points": float(np.min(adverse)),
        })
        for horizon in HORIZONS:
            for target_r in TARGETS_R:
                outcome = _simulate_path(
                    path, entry, stop, side, target_r, horizon, commission, slippage
                )
                outcome["opportunity_id"] = record["opportunity_id"]
                outcomes.append(outcome)
    return pd.DataFrame(outcomes), pd.DataFrame(audit)


def metrics(rows: pd.DataFrame) -> dict:
    if rows.empty:
        return {
            "opportunities": 0, "wins": 0, "losses": 0, "win_rate": None,
            "net_pnl": 0.0, "profit_factor": None, "average_outcome": None,
            "standard_error": None, "lcb_average": None,
        }
    pnl = rows.net_dollars.astype(float)
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    standard_error = float(pnl.std(ddof=1) / math.sqrt(len(pnl))) if len(pnl) > 1 else None
    return {
        "opportunities": len(rows), "wins": len(wins), "losses": len(losses),
        "win_rate": float((pnl > 0).mean() * 100), "net_pnl": float(pnl.sum()),
        "profit_factor": (
            float(wins.sum() / abs(losses.sum())) if len(losses) and losses.sum() < 0
            else (float("inf") if len(wins) else None)
        ),
        "average_outcome": float(pnl.mean()), "standard_error": standard_error,
        "lcb_average": (
            float(pnl.mean() - standard_error) if standard_error is not None else None
        ),
    }


def filter_mask(rows: pd.DataFrame, name: str) -> pd.Series:
    if name == "all":
        return pd.Series(True, index=rows.index)
    if name.startswith("session="):
        return rows.session.eq(name.split("=", 1)[1])
    if name.startswith("time_bucket="):
        return rows.time_bucket.eq(name.split("=", 1)[1])
    if name.startswith("direction="):
        return rows.direction.eq(name.split("=", 1)[1])
    if name == "trend_aligned":
        return rows.trend_aligned.fillna(False).astype(bool)
    if name == "vwap_aligned":
        return rows.vwap_aligned.fillna(False).astype(bool)
    if name == "volume_at_least_median":
        return rows.volume_ratio.ge(1.0)
    if name == "volatility_at_least_median":
        return rows.volatility_ratio.ge(1.0)
    raise ValueError(f"Unknown filter: {name}")


FILTERS = (
    "all", "session=London", "session=NY", "trend_aligned", "vwap_aligned",
    "volume_at_least_median", "volatility_at_least_median",
    "direction=long", "direction=short", "time_bucket=London early",
    "time_bucket=London late", "time_bucket=NY early",
    "time_bucket=NY middle", "time_bucket=NY late",
)


def select_discovery_rules(opportunities: pd.DataFrame, outcomes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Choose one simple condition per family using 2022-2024 only."""
    base = opportunities.merge(outcomes, on="opportunity_id", how="inner")
    base["year"] = pd.to_datetime(base.prospective_fill_time, utc=True).dt.year
    discovery = base.loc[base.year.between(2022, 2024)].copy()
    search_rows: list[dict] = []
    selected: list[dict] = []
    for family in FAMILIES:
        family_rows = discovery.loc[discovery.family.eq(family)]
        for horizon in HORIZONS:
            for target_r in TARGETS_R:
                configured = family_rows.loc[
                    family_rows.horizon_minutes.eq(horizon)
                    & family_rows.target_r.eq(target_r)
                ]
                for filter_name in FILTERS:
                    chosen = configured.loc[filter_mask(configured, filter_name)]
                    yearly_counts = chosen.groupby("year").size()
                    result = metrics(chosen)
                    qualified_count = (
                        result["opportunities"] >= 300
                        and all(int(yearly_counts.get(year, 0)) >= 60 for year in (2022, 2023, 2024))
                    )
                    yearly_net = chosen.groupby("year").net_dollars.sum()
                    positive_years = sum(float(yearly_net.get(year, 0.0)) > 0 for year in (2022, 2023, 2024))
                    search_rows.append({
                        "family": family, "horizon_minutes": horizon,
                        "target_r": target_r, "filter": filter_name,
                        "qualified_count": qualified_count,
                        "positive_discovery_years": positive_years, **result,
                    })
        search = pd.DataFrame(search_rows)
        candidates = search.loc[
            search.family.eq(family) & search.qualified_count
        ].copy()
        if candidates.empty:
            candidates = search.loc[search.family.eq(family)].copy()
        candidates["selection_score"] = candidates.lcb_average.fillna(-np.inf)
        candidates = candidates.sort_values(
            ["positive_discovery_years", "selection_score", "opportunities"],
            ascending=[False, False, False], kind="mergesort",
        )
        winner = candidates.iloc[0].to_dict()
        winner["discovery_selection_pass"] = bool(
            winner["qualified_count"] and winner["positive_discovery_years"] >= 2
            and winner["net_pnl"] > 0 and winner["profit_factor"] is not None
            and winner["profit_factor"] > 1.0
        )
        selected.append(winner)
    return pd.DataFrame(selected), pd.DataFrame(search_rows)


def evaluate_selected(opportunities: pd.DataFrame, outcomes: pd.DataFrame,
                      selected: pd.DataFrame) -> pd.DataFrame:
    base = opportunities.merge(outcomes, on="opportunity_id", how="inner")
    stamp = pd.to_datetime(base.prospective_fill_time, utc=True)
    base["year"], base["quarter"] = stamp.dt.year, stamp.dt.to_period("Q").astype(str)
    rows = []
    for rule in selected.to_dict("records"):
        configured = base.loc[
            base.family.eq(rule["family"])
            & base.horizon_minutes.eq(int(rule["horizon_minutes"]))
            & base.target_r.eq(float(rule["target_r"]))
        ]
        configured = configured.loc[filter_mask(configured, str(rule["filter"]))]
        for period, years in (
            ("discovery_2022_2024", (2022, 2023, 2024)),
            ("validation_2025", (2025,)),
            ("diagnostic_2026", (2026,)),
        ):
            chosen = configured.loc[configured.year.isin(years)]
            result = metrics(chosen)
            positive_quarters = int(
                (chosen.groupby("quarter").net_dollars.sum() > 0).sum()
            ) if not chosen.empty else 0
            total_quarters = int(chosen.quarter.nunique()) if not chosen.empty else 0
            rows.append({
                "family": rule["family"], "period": period,
                "horizon_minutes": int(rule["horizon_minutes"]),
                "target_r": float(rule["target_r"]), "filter": rule["filter"],
                "positive_quarters": positive_quarters,
                "total_quarters": total_quarters, **result,
            })
    result = pd.DataFrame(rows)
    validation = result.period.eq("validation_2025")
    result["passes_validation_gate"] = False
    result.loc[validation, "passes_validation_gate"] = (
        result.loc[validation, "opportunities"].ge(150)
        & result.loc[validation, "net_pnl"].gt(0)
        & result.loc[validation, "profit_factor"].fillna(0).ge(1.15)
        & result.loc[validation, "average_outcome"].fillna(-np.inf).ge(2.0)
        & result.loc[validation, "positive_quarters"].ge(3)
    )
    return result
