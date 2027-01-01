"""Causal MNQ opening-range, range-rejection, and key-level research cycle."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

import experiments.scalp_opportunity_study as study


FAMILIES = (
    "OPENING_RANGE_RETEST",
    "RANGE_REJECTION",
    "KEY_LEVEL_SWEEP",
)
PRIORITY = {
    "KEY_LEVEL_SWEEP": 0,
    "OPENING_RANGE_RETEST": 1,
    "RANGE_REJECTION": 2,
}
HORIZONS = (15, 30, 60)
R_TARGETS = (1.5, 2.0, 3.0)
POINT_VALUE = 2.0
TICK = .25
COMMISSION = .50
SLIPPAGE = .25

FILTERS = {
    "OPENING_RANGE_RETEST": (
        "all", "long", "short", "volume>=1", "strength>=0.5",
        "entry_before_11", "entry_after_11",
    ),
    "RANGE_REJECTION": (
        "all", "vwap", "overnight", "long", "short", "volume>=1",
        "NY_early", "NY_middle",
    ),
    "KEY_LEVEL_SWEEP": (
        "all", "daily", "weekly", "long", "short", "first_sweep",
        "first_sweep&daily", "first_sweep&weekly", "volume>=1",
    ),
}
MINIMUM_COUNTS = {
    "OPENING_RANGE_RETEST": {"total": 120, "per_year": 25},
    "RANGE_REJECTION": {"total": 300, "per_year": 60},
    "KEY_LEVEL_SWEEP": {"total": 180, "per_year": 30},
}


def _tick(value: float, *, up: bool) -> float:
    scaled = value / TICK
    rounded = math.ceil(scaled - 1e-10) if up else math.floor(scaled + 1e-10)
    return round(rounded * TICK, 10)


def _session_keys(frame: pd.DataFrame) -> pd.Series:
    return pd.Series(
        list(zip(study._session_dates(frame.index), frame.instrument_id.to_numpy())),
        index=frame.index, dtype="object",
    )


def _overnight_levels(frame: pd.DataFrame) -> pd.DataFrame:
    local = frame.index.tz_convert("America/New_York")
    clock = local.hour * 60 + local.minute
    overnight = (clock >= 18 * 60) | (clock < 9 * 60 + 30)
    source = frame.loc[overnight, ["high", "low", "instrument_id", "eligible"]].copy()
    source["session_date"] = study._session_dates(source.index)
    source["local_clock"] = clock[overnight]
    records = []
    for (date, instrument), rows in source.groupby(
        ["session_date", "instrument_id"], sort=False
    ):
        evening = rows.local_clock.ge(18 * 60)
        morning = rows.local_clock.lt(9 * 60 + 30)
        valid = bool(
            len(rows) >= 600
            and evening.any() and morning.any()
            and rows.loc[evening, "local_clock"].min() <= 18 * 60 + 5
            and rows.loc[morning, "local_clock"].max() >= 9 * 60 + 25
            and rows.eligible.fillna(False).astype(bool).all()
        )
        if valid:
            records.append({
                "session_date": str(date), "instrument_id": int(instrument),
                "overnight_high": float(rows.high.max()),
                "overnight_low": float(rows.low.min()),
                "overnight_observed_minutes": len(rows),
            })
    levels = pd.DataFrame(records)
    result = pd.DataFrame(index=frame.index)
    if levels.empty:
        result["overnight_high"] = np.nan
        result["overnight_low"] = np.nan
        result["overnight_observed_minutes"] = 0
        return result
    keys = pd.DataFrame({
        "session_date": study._session_dates(frame.index),
        "instrument_id": frame.instrument_id.astype(int).to_numpy(),
    }, index=frame.index)
    joined = keys.reset_index(drop=True).merge(
        levels, on=["session_date", "instrument_id"], how="left", validate="many_to_one"
    )
    for column in ("overnight_high", "overnight_low", "overnight_observed_minutes"):
        result[column] = joined[column].to_numpy()
    return result


def build_feature_frame(market: dict, start: str, end: str) -> pd.DataFrame:
    """Build completed-minute features and completed higher-timeframe context."""
    study.TICK = TICK
    start_stamp, end_stamp = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    minute = market["minute"].loc[
        (market["minute"].index >= start_stamp - pd.Timedelta(days=7))
        & (market["minute"].index < end_stamp)
    ]
    frame = study._minute_features(minute)
    context = study._align_context(frame, market)
    for column in context:
        frame[column] = context[column]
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
    frame["five_trend_strength"] = (
        (frame.five_ema20 - frame.five_ema50).abs() / frame.five_atr14
    )
    typical = (frame.high + frame.low + frame.close) / 3.0
    volume = frame.volume.clip(lower=0).astype(float)
    keys = _session_keys(frame)
    cumulative_volume = volume.groupby(keys, sort=False).cumsum()
    cumulative_two = (typical.pow(2) * volume).groupby(keys, sort=False).cumsum()
    variance = cumulative_two.div(cumulative_volume.replace(0, np.nan)) - frame.vwap.pow(2)
    frame["vwap_sigma"] = np.sqrt(variance.clip(lower=0))
    overnight = _overnight_levels(frame)
    for column in overnight:
        frame[column] = overnight[column]
    local = frame.index.tz_convert("America/New_York")
    frame["ny_clock"] = local.hour * 60 + local.minute
    frame["ny_date"] = local.strftime("%Y-%m-%d")
    finite = frame[[
        "atr14", "volume_median30", "vwap", "vwap_sigma",
        "five_ema20", "five_ema50", "five_atr14",
    ]].notna().all(axis=1)
    frame["base_quality"] = (
        frame.eligible.fillna(False).astype(bool)
        & frame.five_eligible.fillna(False).astype(bool)
        & finite & frame.atr14.gt(0) & frame.five_atr14.gt(0)
        & frame.volume_median30.gt(0)
    )
    return frame


def _opportunity(
    row: pd.Series,
    signal_time: pd.Timestamp,
    family: str,
    side: int,
    stop: float,
    *,
    setup_type: str,
    target_reference: float | None = None,
    level_type: str = "",
    opening_range_width: float | None = None,
) -> dict:
    fill_time = signal_time + pd.Timedelta(minutes=1)
    return {
        "prospective_fill_time": fill_time,
        "signal_bar_open": signal_time,
        "source_available_at": fill_time,
        "family": family,
        "setup_type": setup_type,
        "side": side,
        "direction": "long" if side == 1 else "short",
        "stop": _tick(stop, up=side < 0),
        "target_reference": target_reference,
        "instrument_id": int(row.instrument_id),
        "time_bucket": (
            "NY early" if int(row.ny_clock) < 11 * 60
            else ("NY middle" if int(row.ny_clock) < 12 * 60 else "NY late")
        ),
        "volume_ratio": float(row.volume / row.volume_median30),
        "volatility_ratio": float(row.atr14 / row.atr_median240),
        "five_trend_strength": float(row.five_trend_strength),
        "trend_aligned": bool(
            row.five_trend_long if side == 1 else row.five_trend_short
        ),
        "frozen_atr": float(row.atr14),
        "level_type": level_type,
        "ny_date": str(row.ny_date),
        "opening_range_width": opening_range_width,
    }


def _opening_range_opportunities(frame: pd.DataFrame) -> list[dict]:
    rows: list[dict] = []
    selected = frame.loc[frame.ny_clock.between(570, 719)].copy()
    for (_date, _instrument), day in selected.groupby(
        ["ny_date", "instrument_id"], sort=True
    ):
        opening = day.loc[day.ny_clock.between(570, 599)]
        if (
            len(opening) != 30
            or not np.array_equal(opening.ny_clock.to_numpy(), np.arange(570, 600))
            or opening.segment.nunique() != 1
            or not bool(opening.base_quality.all())
        ):
            continue
        high, low = float(opening.high.max()), float(opening.low.min())
        midpoint = (high + low) / 2
        arms: dict[int, dict] = {}
        used: set[int] = set()
        for stamp, row in day.loc[day.ny_clock.ge(600)].iterrows():
            if not bool(row.base_quality):
                arms.clear()
                continue
            atr = float(row.atr14)
            bar_range = float(row.high - row.low)
            body = abs(float(row.close - row.open))
            volume_ratio = float(row.volume / row.volume_median30)
            if bar_range <= 0:
                continue
            for side in list(arms):
                arm = arms[side]
                if int(row.ny_clock) - arm["clock"] > 30:
                    del arms[side]
                    continue
                if (side == 1 and row.close < midpoint) or (side == -1 and row.close > midpoint):
                    del arms[side]
                    continue
                aligned = bool(row.five_trend_long if side == 1 else row.five_trend_short)
                touched = row.low <= high + .15 * atr if side == 1 else row.high >= low - .15 * atr
                held = row.close >= high if side == 1 else row.close <= low
                directional = row.close > row.open if side == 1 else row.close < row.open
                close_location = (
                    row.close >= row.low + .60 * bar_range if side == 1
                    else row.close <= row.low + .40 * bar_range
                )
                if (
                    touched and held and directional and aligned
                    and body >= .10 * atr and close_location and volume_ratio >= .75
                ):
                    minimum = .65 * atr
                    stop = (
                        min(float(row.low) - TICK, float(row.close) - minimum)
                        if side == 1 else
                        max(float(row.high) + TICK, float(row.close) + minimum)
                    )
                    rows.append(_opportunity(
                        row, stamp, "OPENING_RANGE_RETEST", side, stop,
                        setup_type="cash_opening_range_retest",
                        opening_range_width=high - low,
                    ))
                    used.add(side)
                    del arms[side]
            long_break = (
                1 not in used and row.close > high + .05 * atr
                and row.close > row.open and body >= .35 * atr
                and row.close >= row.low + .75 * bar_range
                and volume_ratio >= 1.0 and bool(row.five_trend_long)
            )
            short_break = (
                -1 not in used and row.close < low - .05 * atr
                and row.close < row.open and body >= .35 * atr
                and row.close <= row.low + .25 * bar_range
                and volume_ratio >= 1.0 and bool(row.five_trend_short)
            )
            if long_break ^ short_break:
                side = 1 if long_break else -1
                arms[side] = {"clock": int(row.ny_clock)}
    return rows


def _cooldown(mask: pd.Series, segments: pd.Series, bars: int) -> pd.Series:
    prior = mask.groupby(segments, sort=False).transform(
        lambda values: values.shift(1).rolling(bars, min_periods=1).max()
    )
    return mask & ~prior.fillna(False).astype(bool)


def _range_rejection_opportunities(frame: pd.DataFrame) -> list[dict]:
    cash = frame.ny_clock.between(570, 809)
    bar_range = frame.high - frame.low
    lower_wick = np.minimum(frame.open, frame.close) - frame.low
    upper_wick = frame.high - np.maximum(frame.open, frame.close)
    volume_ratio = frame.volume / frame.volume_median30
    flat = frame.five_trend_strength.le(.75)
    sigma_ready = frame.vwap_sigma.ge(.20 * frame.atr14)
    vwap_long = (
        frame.base_quality & cash & flat & sigma_ready
        & frame.low.le(frame.vwap - 1.75 * frame.vwap_sigma)
        & frame.close.ge(frame.vwap - 1.25 * frame.vwap_sigma)
        & frame.close.gt(frame.open) & lower_wick.ge(.30 * bar_range)
        & volume_ratio.ge(.75)
    )
    vwap_short = (
        frame.base_quality & cash & flat & sigma_ready
        & frame.high.ge(frame.vwap + 1.75 * frame.vwap_sigma)
        & frame.close.le(frame.vwap + 1.25 * frame.vwap_sigma)
        & frame.close.lt(frame.open) & upper_wick.ge(.30 * bar_range)
        & volume_ratio.ge(.75)
    )
    overnight_long = (
        frame.base_quality & cash & frame.overnight_low.notna()
        & frame.five_trend_strength.le(1.0)
        & frame.low.lt(frame.overnight_low - .05 * frame.atr14)
        & frame.close.gt(frame.overnight_low) & frame.close.gt(frame.open)
        & lower_wick.ge(.35 * bar_range) & volume_ratio.ge(.75)
    )
    overnight_short = (
        frame.base_quality & cash & frame.overnight_high.notna()
        & frame.five_trend_strength.le(1.0)
        & frame.high.gt(frame.overnight_high + .05 * frame.atr14)
        & frame.close.lt(frame.overnight_high) & frame.close.lt(frame.open)
        & upper_wick.ge(.35 * bar_range) & volume_ratio.ge(.75)
    )
    long = _cooldown(vwap_long | overnight_long, frame.segment, 10)
    short = _cooldown(vwap_short | overnight_short, frame.segment, 10)
    chosen = long ^ short
    rows = []
    for stamp, row in frame.loc[chosen].iterrows():
        side = 1 if bool(long.loc[stamp]) else -1
        minimum = .75 * float(row.atr14)
        stop = (
            min(float(row.low) - TICK, float(row.close) - minimum)
            if side == 1 else
            max(float(row.high) + TICK, float(row.close) + minimum)
        )
        signal_risk = (float(row.close) - stop) * side
        reward = (float(row.vwap) - float(row.close)) * side
        if signal_risk <= 0 or reward < 1.0 * signal_risk:
            continue
        is_overnight = bool(
            overnight_long.loc[stamp] if side == 1 else overnight_short.loc[stamp]
        )
        rows.append(_opportunity(
            row, stamp, "RANGE_REJECTION", side, stop,
            setup_type="overnight_sweep" if is_overnight else "vwap_exhaustion",
            target_reference=float(row.vwap),
            level_type="overnight" if is_overnight else "session_vwap",
        ))
    return rows


def _key_level_opportunities(frame: pd.DataFrame) -> list[dict]:
    # The signal must finish by 13:58 ET so next-minute execution remains
    # inside the declared 07:00-13:59 ET entry window.
    cash = frame.ny_clock.between(420, 838)
    bar_range = frame.high - frame.low
    lower_wick = np.minimum(frame.open, frame.close) - frame.low
    upper_wick = frame.high - np.maximum(frame.open, frame.close)
    volume_ratio = frame.volume / frame.volume_median30
    daily_long = (
        frame.daily_low.notna()
        & frame.low.lt(frame.daily_low - .05 * frame.atr14)
        & frame.close.gt(frame.daily_low)
    )
    weekly_long = (
        frame.weekly_low.notna()
        & frame.low.lt(frame.weekly_low - .05 * frame.atr14)
        & frame.close.gt(frame.weekly_low)
    )
    daily_short = (
        frame.daily_high.notna()
        & frame.high.gt(frame.daily_high + .05 * frame.atr14)
        & frame.close.lt(frame.daily_high)
    )
    weekly_short = (
        frame.weekly_high.notna()
        & frame.high.gt(frame.weekly_high + .05 * frame.atr14)
        & frame.close.lt(frame.weekly_high)
    )
    quality = frame.base_quality & cash
    raw_long = (
        quality & (daily_long | weekly_long) & frame.close.gt(frame.open)
        & lower_wick.ge(.35 * bar_range) & volume_ratio.ge(.75)
    )
    raw_short = (
        quality & (daily_short | weekly_short) & frame.close.lt(frame.open)
        & upper_wick.ge(.35 * bar_range) & volume_ratio.ge(.75)
    )
    long = _cooldown(raw_long, frame.segment, 5)
    short = _cooldown(raw_short, frame.segment, 5)
    rows = []
    for stamp, row in frame.loc[long ^ short].iterrows():
        side = 1 if bool(long.loc[stamp]) else -1
        minimum = .65 * float(row.atr14)
        stop = (
            min(float(row.low) - TICK, float(row.close) - minimum)
            if side == 1 else
            max(float(row.high) + TICK, float(row.close) + minimum)
        )
        daily = bool((daily_long if side == 1 else daily_short).loc[stamp])
        rows.append(_opportunity(
            row, stamp, "KEY_LEVEL_SWEEP", side, stop,
            setup_type="daily_sweep" if daily else "weekly_sweep",
            level_type="prior_day" if daily else "prior_week",
        ))
    return rows


def build_opportunities(market: dict, start: str, end: str) -> tuple[pd.DataFrame, dict]:
    frame = build_feature_frame(market, start, end)
    rows = (
        _opening_range_opportunities(frame)
        + _range_rejection_opportunities(frame)
        + _key_level_opportunities(frame)
    )
    opportunities = pd.DataFrame(rows)
    if opportunities.empty:
        raise ValueError("No MNQ regime opportunities generated")
    opportunities = opportunities.loc[
        (opportunities.prospective_fill_time >= pd.Timestamp(start, tz="UTC"))
        & (opportunities.prospective_fill_time < pd.Timestamp(end, tz="UTC"))
    ].sort_values(["prospective_fill_time", "family"], kind="mergesort").reset_index(drop=True)
    opportunities.insert(0, "opportunity_id", np.arange(len(opportunities), dtype=int))
    key = opportunities.family.eq("KEY_LEVEL_SWEEP")
    opportunities["first_sweep"] = False
    first = opportunities.loc[key].groupby(
        ["ny_date", "instrument_id", "level_type", "direction"],
        sort=False, dropna=False,
    ).cumcount().eq(0)
    opportunities.loc[opportunities.index[key], "first_sweep"] = first.to_numpy()
    diagnostics = {
        "opportunities": len(opportunities),
        "by_family": opportunities.groupby("family").size().astype(int).to_dict(),
        "by_year": opportunities.groupby(
            opportunities.prospective_fill_time.dt.year
        ).size().astype(int).to_dict(),
    }
    return opportunities, diagnostics


def _simulate(
    path: pd.DataFrame,
    entry: float,
    stop: float,
    side: int,
    target: float,
    horizon: int,
) -> dict:
    risk = (entry - stop) * side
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
    exit_fill = _tick(reference - side * SLIPPAGE, up=side < 0)
    gross = (exit_fill - entry) * side * POINT_VALUE
    net = gross - 2 * COMMISSION
    return {
        "exit_reason": reason, "elapsed_minutes": elapsed,
        "entry_price": entry, "stop_price": stop, "target_price": target,
        "initial_r_points": risk, "gross_dollars": round(gross, 8),
        "commission_dollars": 2 * COMMISSION,
        "slippage_dollars": 2 * SLIPPAGE * POINT_VALUE,
        "net_dollars": round(net, 8), "r_multiple": net / (risk * POINT_VALUE),
    }


def label_opportunities(
    minute: pd.DataFrame, opportunities: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = study._validate(minute, "MNQ execution minute", volume=True)
    locations = frame.index.get_indexer(
        pd.DatetimeIndex(opportunities.prospective_fill_time).as_unit("ns")
    )
    ns = frame.index.asi8
    ids = frame.instrument_id.to_numpy(dtype=np.int64)
    eligible = frame.eligible.fillna(False).to_numpy(dtype=bool)
    outcomes, audit = [], []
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
        entry = _tick(float(frame.open.iloc[location]) + side * SLIPPAGE, up=side > 0)
        stop = _tick(float(record["stop"]), up=side < 0)
        risk = (entry - stop) * side
        if not math.isfinite(risk) or risk <= 0 or risk > 3 * float(record["frozen_atr"]):
            audit.append({"opportunity_id": record["opportunity_id"], "eligible": False,
                          "exclusion_reason": "invalid_fill_adjusted_stop"})
            continue
        modes: list[tuple[str, float]] = []
        if record["family"] == "RANGE_REJECTION":
            target = _tick(float(record["target_reference"]), up=side < 0)
            target_r = (target - entry) * side / risk
            if not math.isfinite(target_r) or target_r < 1.0:
                audit.append({"opportunity_id": record["opportunity_id"], "eligible": False,
                              "exclusion_reason": "fill_invalidated_vwap_reward"})
                continue
            modes.append(("VWAP", target))
        else:
            modes.extend((f"{target_r:g}R", _tick(
                entry + side * target_r * risk, up=side < 0
            )) for target_r in R_TARGETS)
        path = frame.iloc[location:location + max_horizon + 1]
        audit.append({"opportunity_id": record["opportunity_id"], "eligible": True,
                      "exclusion_reason": "", "entry_price": entry,
                      "initial_r_points": risk, "target_modes": len(modes)})
        for target_mode, target in modes:
            for horizon in HORIZONS:
                result = _simulate(path, entry, stop, side, target, horizon)
                result.update(
                    opportunity_id=record["opportunity_id"],
                    target_mode=target_mode,
                    horizon_minutes=horizon,
                )
                outcomes.append(result)
    return pd.DataFrame(outcomes), pd.DataFrame(audit)


def metrics(rows: pd.DataFrame) -> dict:
    if rows.empty:
        return {"opportunities": 0, "wins": 0, "losses": 0, "win_rate": None,
                "net_pnl": 0.0, "profit_factor": None, "average_outcome": None,
                "standard_error": None, "lcb_average": None}
    pnl = rows.net_dollars.astype(float)
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    se = float(pnl.std(ddof=1) / math.sqrt(len(pnl))) if len(pnl) > 1 else None
    return {
        "opportunities": len(rows), "wins": len(wins), "losses": len(losses),
        "win_rate": float(pnl.gt(0).mean() * 100), "net_pnl": float(pnl.sum()),
        "profit_factor": (
            float(wins.sum() / abs(losses.sum())) if len(losses)
            else (float("inf") if len(wins) else None)
        ),
        "average_outcome": float(pnl.mean()), "standard_error": se,
        "lcb_average": float(pnl.mean() - se) if se is not None else None,
    }


def filter_mask(rows: pd.DataFrame, name: str) -> pd.Series:
    mask = pd.Series(True, index=rows.index)
    for token in name.split("&"):
        if token == "all":
            continue
        if token in ("long", "short"):
            mask &= rows.direction.eq(token)
        elif token == "volume>=1":
            mask &= rows.volume_ratio.ge(1.0)
        elif token == "strength>=0.5":
            mask &= rows.five_trend_strength.ge(.5)
        elif token == "entry_before_11":
            mask &= rows.time_bucket.eq("NY early")
        elif token == "entry_after_11":
            mask &= ~rows.time_bucket.eq("NY early")
        elif token == "vwap":
            mask &= rows.setup_type.eq("vwap_exhaustion")
        elif token == "overnight":
            mask &= rows.setup_type.eq("overnight_sweep")
        elif token in ("NY_early", "NY_middle"):
            mask &= rows.time_bucket.eq(token.replace("_", " "))
        elif token == "daily":
            mask &= rows.level_type.eq("prior_day")
        elif token == "weekly":
            mask &= rows.level_type.eq("prior_week")
        elif token == "first_sweep":
            mask &= rows.first_sweep.fillna(False).astype(bool)
        else:
            raise ValueError(f"Unknown regime-cycle filter: {token}")
    return mask


def select_rules(
    opportunities: pd.DataFrame, outcomes: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    base = opportunities.merge(outcomes, on="opportunity_id", how="inner", validate="one_to_many")
    base["year"] = base.prospective_fill_time.dt.year
    discovery = base.loc[base.year.between(2022, 2024)]
    search_rows, selected = [], []
    for family in FAMILIES:
        family_rows = discovery.loc[discovery.family.eq(family)]
        modes = ("VWAP",) if family == "RANGE_REJECTION" else tuple(f"{r:g}R" for r in R_TARGETS)
        minimum = MINIMUM_COUNTS[family]
        for horizon in HORIZONS:
            for mode in modes:
                configured = family_rows.loc[
                    family_rows.horizon_minutes.eq(horizon)
                    & family_rows.target_mode.eq(mode)
                ]
                for filter_name in FILTERS[family]:
                    chosen = configured.loc[filter_mask(configured, filter_name)]
                    counts = chosen.groupby("year").size()
                    yearly_net = chosen.groupby("year").net_dollars.sum()
                    result = metrics(chosen)
                    search_rows.append({
                        "family": family, "horizon_minutes": horizon,
                        "target_mode": mode, "filter": filter_name,
                        "qualified_count": bool(
                            result["opportunities"] >= minimum["total"]
                            and all(int(counts.get(y, 0)) >= minimum["per_year"] for y in (2022, 2023, 2024))
                        ),
                        "positive_discovery_years": sum(
                            float(yearly_net.get(y, 0)) > 0 for y in (2022, 2023, 2024)
                        ),
                        **result,
                    })
        search = pd.DataFrame(search_rows)
        candidates = search.loc[search.family.eq(family) & search.qualified_count].copy()
        count_fallback = candidates.empty
        if count_fallback:
            candidates = search.loc[search.family.eq(family)].copy()
        candidates["selection_score"] = candidates.lcb_average.fillna(-np.inf)
        candidates = candidates.sort_values(
            ["positive_discovery_years", "selection_score", "opportunities"],
            ascending=[False, False, False], kind="mergesort",
        )
        winner = candidates.iloc[0].to_dict()
        winner["count_fallback"] = count_fallback
        winner["discovery_selection_pass"] = bool(
            not count_fallback and winner["positive_discovery_years"] >= 2
            and winner["net_pnl"] > 0 and (winner["profit_factor"] or 0) >= 1.05
            and winner["average_outcome"] >= 1.0
        )
        selected.append(winner)
    return pd.DataFrame(selected), pd.DataFrame(search_rows), base


def evaluate_rules(base: pd.DataFrame, selected: pd.DataFrame) -> pd.DataFrame:
    periods = (
        ("discovery_2022_2024", (2022, 2023, 2024)),
        ("retrospective_2025", (2025,)),
        ("diagnostic_2026", (2026,)),
    )
    rows = []
    for rule in selected.to_dict("records"):
        configured = base.loc[
            base.family.eq(rule["family"])
            & base.horizon_minutes.eq(int(rule["horizon_minutes"]))
            & base.target_mode.eq(rule["target_mode"])
        ]
        configured = configured.loc[filter_mask(configured, str(rule["filter"]))]
        for period, years in periods:
            chosen = configured.loc[configured.year.isin(years)]
            local = chosen.prospective_fill_time.dt.tz_convert("America/New_York")
            month = local.dt.tz_localize(None).dt.to_period("M")
            rows.append({
                "family": rule["family"], "period": period,
                "horizon_minutes": int(rule["horizon_minutes"]),
                "target_mode": rule["target_mode"], "filter": rule["filter"],
                "positive_months": int((chosen.net_dollars.groupby(month).sum() > 0).sum()) if len(chosen) else 0,
                "total_months": int(month.nunique()) if len(chosen) else 0,
                **metrics(chosen),
            })
    return pd.DataFrame(rows)


def configured_candidates(
    opportunities: pd.DataFrame,
    outcomes: pd.DataFrame,
    selected: pd.DataFrame,
    *,
    passed_only: bool,
) -> pd.DataFrame:
    frames = []
    for rule in selected.to_dict("records"):
        if passed_only and not bool(rule["discovery_selection_pass"]):
            continue
        opp = opportunities.loc[opportunities.family.eq(rule["family"])]
        opp = opp.loc[filter_mask(opp, str(rule["filter"]))]
        out = outcomes.loc[
            outcomes.horizon_minutes.eq(int(rule["horizon_minutes"]))
            & outcomes.target_mode.eq(rule["target_mode"])
        ]
        merged = opp.merge(out, on="opportunity_id", how="inner", validate="one_to_one")
        merged["priority"] = PRIORITY[rule["family"]]
        merged["router_rule"] = (
            f"{rule['family']}:{int(rule['horizon_minutes'])}m:"
            f"{rule['target_mode']}:{rule['filter']}"
        )
        frames.append(merged)
    if not frames:
        return pd.DataFrame()
    candidates = pd.concat(frames, ignore_index=True).sort_values(
        ["prospective_fill_time", "priority", "opportunity_id"], kind="mergesort"
    ).reset_index(drop=True)
    elapsed = candidates.elapsed_minutes.astype(int)
    release = elapsed + candidates.exit_reason.isin(("stop", "target")).astype(int)
    candidates["position_free_at"] = (
        pd.to_datetime(candidates.prospective_fill_time, utc=True)
        + pd.to_timedelta(release, unit="m")
    )
    return candidates
