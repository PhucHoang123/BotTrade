"""Causal regime features, monthly sleeve plans, and adaptive routing.

The module is deliberately independent of the individual strategy builders.
It consumes completed daily-session bars and fully specified hypothetical
candidate outcomes.  A decision for a candidate may use only:

* a daily regime feature whose ``available_at`` is strictly before entry; and
* a monthly plan built from outcomes whose ``exit_time`` is strictly before
  the start of that New York calendar month.

The guarded plan is the research decision.  The ungated diagnostic plan is
reported beside it to distinguish a weak recent leader from a genuinely
qualified sleeve; it must not be treated as an approved strategy.
"""
from __future__ import annotations

from collections.abc import Iterable
import math

import numpy as np
import pandas as pd


NEW_YORK = "America/New_York"

TREND_PULLBACK = "TREND_PULLBACK"
LEVEL_SWEEP = "LEVEL_SWEEP"
RANGE_REJECTION = "RANGE_REJECTION"
CASH_MOMENTUM = "CASH_MOMENTUM"
NO_TRADE = "NO_TRADE"

SLEEVES = (
    TREND_PULLBACK,
    LEVEL_SWEEP,
    RANGE_REJECTION,
    CASH_MOMENTUM,
)
REGIMES = (
    "trend_high_vol",
    "trend_normal_vol",
    "balance_high_vol",
    "balance_normal_vol",
    "unknown",
)
ALLOWED_SLEEVES = {
    "trend_high_vol": (TREND_PULLBACK, CASH_MOMENTUM),
    "trend_normal_vol": (TREND_PULLBACK, CASH_MOMENTUM),
    "balance_high_vol": (LEVEL_SWEEP, RANGE_REJECTION),
    "balance_normal_vol": (LEVEL_SWEEP, RANGE_REJECTION),
    "unknown": (),
}

EFFICIENCY_LOOKBACK = 20
FAST_TRUE_RANGE_LOOKBACK = 10
SLOW_TRUE_RANGE_LOOKBACK = 60
TREND_EFFICIENCY_THRESHOLD = 0.35
HIGH_VOLATILITY_THRESHOLD = 1.10
PLAN_LOOKBACK_SESSIONS = 63
MIN_CELL_TRADES = 12
MIN_ACTIVE_DATES = 8
SHRINK_TRADES = 20
# Candidate net P/L already includes the project's $2 round-trip baseline.
# The stress scenario is $3 total round-trip cost, so only $1 is subtracted.
STRESS_EXTRA_COST_DOLLARS = 1.0

PLAN_MODES = ("guarded", "diagnostic")
_SLEEVE_ORDER = {name: rank for rank, name in enumerate(SLEEVES)}


def _utc(values: pd.Series, name: str) -> pd.Series:
    result = pd.to_datetime(values, utc=True, errors="raise")
    if result.isna().any():
        raise ValueError(f"{name} contains a missing timestamp")
    return result


def _dates(values: Iterable, name: str) -> pd.Series:
    result = pd.to_datetime(pd.Series(list(values)), errors="raise")
    if result.isna().any():
        raise ValueError(f"{name} contains a missing date")
    if result.dt.tz is not None:
        result = result.dt.tz_convert(NEW_YORK).dt.tz_localize(None)
    return result.dt.normalize().dt.strftime("%Y-%m-%d")


def _eligible(values: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(values):
        return values.fillna(False).astype(bool)
    if pd.api.types.is_numeric_dtype(values):
        numeric = pd.to_numeric(values, errors="coerce")
        if not numeric.dropna().isin((0, 1)).all():
            raise ValueError("eligible must contain only boolean values")
        return numeric.fillna(0).astype(bool)
    normalized = values.astype("string").str.strip().str.lower()
    valid = normalized.isin(("true", "false", "1", "0")) | normalized.isna()
    if not valid.all():
        raise ValueError("eligible must contain only boolean values")
    return normalized.isin(("true", "1")).fillna(False)


def _require(frame: pd.DataFrame, columns: set[str], label: str) -> None:
    missing = sorted(columns - set(frame.columns))
    if missing:
        raise ValueError(f"{label} missing columns: {missing}")


def _profit_factor(pnl: pd.Series) -> float:
    values = pd.to_numeric(pnl, errors="raise").astype(float)
    gross_profit = float(values.loc[values > 0].sum())
    gross_loss = float(-values.loc[values < 0].sum())
    if gross_loss == 0:
        return math.inf if gross_profit > 0 else 0.0
    return gross_profit / gross_loss


def build_daily_regimes(daily_session: pd.DataFrame) -> pd.DataFrame:
    """Build causal regime features from completed, eligible session bars.

    Required columns are ``session_date``, ``available_at``, ``open``, ``high``,
    ``low``, ``close``, and ``eligible``.  ``available_at`` must describe when
    the completed bar became knowable.  Ineligible rows remain in the output as
    ``unknown`` availability markers but do not enter rolling histories.  A
    regime remains ``unknown`` until all 60 true ranges and the 20-session
    efficiency ratio are available.
    """
    required = {
        "session_date", "available_at", "open", "high", "low", "close",
        "eligible",
    }
    _require(daily_session, required, "daily_session")
    if daily_session.empty:
        return pd.DataFrame(columns=[
            "session_date", "available_at", "open", "high", "low", "close",
            "true_range", "efficiency_ratio_20", "median_true_range_10",
            "median_true_range_60", "volatility_ratio", "regime",
        ])

    frame = daily_session.copy()
    frame["available_at"] = _utc(frame.available_at, "available_at")
    frame["session_date"] = _dates(frame.session_date, "session_date").to_numpy()
    frame["eligible"] = _eligible(frame.eligible)
    if frame.available_at.duplicated().any():
        raise ValueError("daily bars need unique available_at timestamps")
    if frame.session_date.duplicated().any():
        raise ValueError("daily bars need unique session dates")

    numeric_columns = ["open", "high", "low", "close"]
    frame[numeric_columns] = frame[numeric_columns].apply(
        pd.to_numeric, errors="coerce"
    )
    eligible_rows = frame.loc[frame.eligible, numeric_columns]
    values = eligible_rows.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("eligible daily OHLC values must be finite")
    if (
        eligible_rows.le(0).any().any()
        or eligible_rows.high.lt(
            eligible_rows[["open", "low", "close"]].max(axis=1)
        ).any()
        or eligible_rows.low.gt(
            eligible_rows[["open", "high", "close"]].min(axis=1)
        ).any()
    ):
        raise ValueError("eligible daily OHLC values are invalid")

    frame = frame.sort_values("available_at", kind="mergesort").reset_index(drop=True)
    session_order = pd.to_datetime(frame.session_date)
    if not session_order.is_monotonic_increasing:
        raise ValueError("session dates and available_at timestamps disagree")

    # Keep every completed session as an availability marker.  Rolling history
    # uses eligible bars only, while an excluded/mixed-contract session remains
    # an explicit ``unknown`` row.  A candidate after that marker therefore
    # cannot silently fall back to an older eligible regime.
    history = frame.loc[frame.eligible].copy()
    gap_after_exclusion = history.index.to_series().diff().gt(1)
    prior_close = history.close.shift(1).mask(gap_after_exclusion)
    history["true_range"] = pd.concat([
        history.high - history.low,
        (history.high - prior_close).abs(),
        (history.low - prior_close).abs(),
    ], axis=1).max(axis=1)

    # Treat the first close-to-close change after an excluded roll bar as
    # unverifiable. A synthetic continuous path keeps the rolling history but
    # does not mistake a contract jump for directional efficiency.
    synthetic_change = history.close.diff().mask(gap_after_exclusion, 0.0)
    if history.empty:
        synthetic_close = history.close.copy()
    else:
        synthetic_close = (
            float(history.close.iloc[0]) + synthetic_change.fillna(0.0).cumsum()
        )
    path = synthetic_close.diff().abs().rolling(
        EFFICIENCY_LOOKBACK, min_periods=EFFICIENCY_LOOKBACK
    ).sum()
    displacement = (
        synthetic_close - synthetic_close.shift(EFFICIENCY_LOOKBACK)
    ).abs()
    efficiency = displacement / path.replace(0, np.nan)
    efficiency = efficiency.mask(path.eq(0), 0.0)
    history["efficiency_ratio_20"] = efficiency
    history["median_true_range_10"] = history.true_range.rolling(
        FAST_TRUE_RANGE_LOOKBACK, min_periods=FAST_TRUE_RANGE_LOOKBACK
    ).median()
    history["median_true_range_60"] = history.true_range.rolling(
        SLOW_TRUE_RANGE_LOOKBACK, min_periods=SLOW_TRUE_RANGE_LOOKBACK
    ).median()
    history["volatility_ratio"] = (
        history.median_true_range_10
        / history.median_true_range_60.replace(0, np.nan)
    )

    known = history[["efficiency_ratio_20", "volatility_ratio"]].notna().all(axis=1)
    trend = history.efficiency_ratio_20.ge(TREND_EFFICIENCY_THRESHOLD)
    high_vol = history.volatility_ratio.ge(HIGH_VOLATILITY_THRESHOLD)
    history["regime"] = "unknown"
    history.loc[known & trend & high_vol, "regime"] = "trend_high_vol"
    history.loc[known & trend & ~high_vol, "regime"] = "trend_normal_vol"
    history.loc[known & ~trend & high_vol, "regime"] = "balance_high_vol"
    history.loc[known & ~trend & ~high_vol, "regime"] = "balance_normal_vol"

    feature_columns = [
        "true_range", "efficiency_ratio_20", "median_true_range_10",
        "median_true_range_60", "volatility_ratio",
    ]
    frame[feature_columns] = np.nan
    frame["regime"] = "unknown"
    if not history.empty:
        frame.loc[history.index, feature_columns] = history[feature_columns]
        frame.loc[history.index, "regime"] = history.regime

    columns = [
        "session_date", "available_at", "open", "high", "low", "close",
        "true_range", "efficiency_ratio_20", "median_true_range_10",
        "median_true_range_60", "volatility_ratio", "regime",
    ]
    return frame[columns].copy()


def _validated_candidates(candidates: pd.DataFrame) -> pd.DataFrame:
    required = {
        "candidate_id", "sleeve", "entry_time", "source_available_at",
        "exit_time", "net_dollars",
    }
    _require(candidates, required, "candidates")
    result = candidates.copy()
    if result.candidate_id.isna().any() or result.candidate_id.duplicated().any():
        raise ValueError("candidate_id must be globally unique and nonmissing")
    unknown = set(result.sleeve.dropna().astype(str)) - set(SLEEVES)
    if result.sleeve.isna().any() or unknown:
        raise ValueError(f"unknown strategy sleeves: {sorted(unknown)}")
    for column in ("entry_time", "source_available_at", "exit_time"):
        result[column] = _utc(result[column], column)
    if (result.source_available_at > result.entry_time).any():
        raise ValueError("candidate source_available_at is after entry_time")
    if (result.exit_time < result.entry_time).any():
        raise ValueError("candidate exit_time precedes entry_time")
    result["net_dollars"] = pd.to_numeric(result.net_dollars, errors="coerce")
    if not np.isfinite(result.net_dollars.to_numpy(dtype=float)).all():
        raise ValueError("candidate net_dollars must be finite")
    return result


def attach_regimes(
    candidates: pd.DataFrame,
    regime_features: pd.DataFrame,
) -> pd.DataFrame:
    """Attach the most recent strictly prior completed regime to candidates.

    Candidates require ``candidate_id``, ``sleeve``, ``entry_time``,
    ``source_available_at``, ``exit_time``, and ``net_dollars``.  A source may
    become known exactly at entry, while a daily regime must have become known
    strictly before entry.  Candidates with no prior feature receive the
    ``unknown`` regime.
    """
    candidates = _validated_candidates(candidates)
    _require(
        regime_features,
        {
            "session_date", "available_at", "efficiency_ratio_20",
            "volatility_ratio", "regime",
        },
        "regime_features",
    )
    reserved = {
        "regime", "regime_available_at", "regime_session_date",
        "efficiency_ratio_20", "volatility_ratio", "entry_session_date",
    }
    stale = sorted(reserved & set(candidates.columns))
    if stale:
        raise ValueError(f"candidates contain reserved regime columns: {stale}")

    features = regime_features.copy()
    features["available_at"] = _utc(features.available_at, "available_at")
    if features.available_at.duplicated().any():
        raise ValueError("regime features need unique available_at timestamps")
    invalid_regimes = set(features.regime.dropna().astype(str)) - set(REGIMES)
    if features.regime.isna().any() or invalid_regimes:
        raise ValueError(f"unknown regime labels: {sorted(invalid_regimes)}")
    features = features.sort_values("available_at", kind="mergesort").rename(
        columns={
            "available_at": "regime_available_at",
            "session_date": "regime_session_date",
        }
    )
    feature_columns = [
        "regime_available_at", "regime_session_date", "efficiency_ratio_20",
        "volatility_ratio", "regime",
    ]

    ordered = candidates.assign(
        _candidate_sort_key=candidates.candidate_id.astype(str)
    ).sort_values(
        ["entry_time", "_candidate_sort_key"], kind="mergesort"
    ).drop(columns="_candidate_sort_key").reset_index(drop=True)
    if features.empty:
        merged = ordered.copy()
        merged["regime_available_at"] = pd.NaT
        merged["regime_session_date"] = pd.NA
        merged["efficiency_ratio_20"] = np.nan
        merged["volatility_ratio"] = np.nan
        merged["regime"] = "unknown"
    else:
        merged = pd.merge_asof(
            ordered,
            features[feature_columns],
            left_on="entry_time",
            right_on="regime_available_at",
            direction="backward",
            allow_exact_matches=False,
        )
        merged["regime"] = merged.regime.fillna("unknown")
    invalid = merged.regime_available_at.notna() & (
        merged.regime_available_at >= merged.entry_time
    )
    if invalid.any():
        raise AssertionError("daily regime was not strictly available before entry")
    local_entry = merged.entry_time.dt.tz_convert(NEW_YORK)
    merged["entry_session_date"] = local_entry.dt.strftime("%Y-%m-%d")
    return merged


def _coerce_eligible_session_dates(
    candidates: pd.DataFrame,
    eligible_session_dates: Iterable | pd.DataFrame | None,
) -> list[str]:
    if eligible_session_dates is None:
        source = candidates.entry_session_date
    elif isinstance(eligible_session_dates, pd.DataFrame):
        _require(eligible_session_dates, {"session_date"}, "eligible_session_dates")
        source_frame = eligible_session_dates
        if "eligible" in source_frame:
            source_frame = source_frame.loc[_eligible(source_frame.eligible)]
        source = source_frame.session_date
    else:
        source = eligible_session_dates
    return sorted(set(_dates(source, "eligible_session_dates").tolist()))


def _validated_attached_candidates(attached_candidates: pd.DataFrame) -> pd.DataFrame:
    candidates = _validated_candidates(attached_candidates)
    _require(
        attached_candidates,
        {"regime", "entry_session_date", "regime_available_at"},
        "attached_candidates",
    )
    for column in ("regime", "entry_session_date", "regime_available_at"):
        candidates[column] = attached_candidates[column].to_numpy()
    bad_regimes = set(candidates.regime.dropna().astype(str)) - set(REGIMES)
    if candidates.regime.isna().any() or bad_regimes:
        raise ValueError(f"unknown regime labels: {sorted(bad_regimes)}")

    regime_times = pd.to_datetime(
        candidates.regime_available_at, utc=True, errors="coerce"
    )
    known_without_time = candidates.regime.ne("unknown") & regime_times.isna()
    if known_without_time.any():
        raise ValueError("known regime is missing regime_available_at")
    if (regime_times.notna() & (regime_times >= candidates.entry_time)).any():
        raise ValueError("candidate contains a noncausal daily regime")
    candidates["regime_available_at"] = regime_times

    candidates["entry_session_date"] = _dates(
        candidates.entry_session_date, "entry_session_date"
    ).to_numpy()
    actual_dates = candidates.entry_time.dt.tz_convert(NEW_YORK).dt.strftime(
        "%Y-%m-%d"
    )
    if not candidates.entry_session_date.eq(actual_dates).all():
        raise ValueError("entry_session_date disagrees with New York entry date")
    return candidates


def _cell_statistics(cell: pd.DataFrame) -> dict[str, float | int | bool]:
    pnl = cell.net_dollars.astype(float)
    stress = pnl - STRESS_EXTRA_COST_DOLLARS
    count = int(len(cell))
    net = float(pnl.sum())
    average = net / count
    baseline_pf = _profit_factor(pnl)
    stress_net = float(stress.sum())
    stress_pf = _profit_factor(stress)
    best_removed_net = float(net - pnl.max())
    score = net / (count + SHRINK_TRADES)
    active_dates = int(cell.entry_session_date.nunique())
    sample_ok = count >= MIN_CELL_TRADES and active_dates >= MIN_ACTIVE_DATES
    guard_ok = bool(
        sample_ok
        and baseline_pf >= 1.05
        and average >= 1.0
        and stress_net > 0
        and stress_pf >= 1.0
        and best_removed_net > 0
    )
    return {
        "sample_trades": count,
        "active_dates": active_dates,
        "net_dollars": net,
        "average_dollars": average,
        "profit_factor": baseline_pf,
        "stress_net_dollars": stress_net,
        "stress_profit_factor": stress_pf,
        "best_trade_removed_net": best_removed_net,
        "score": score,
        "sample_ok": sample_ok,
        "guard_ok": guard_ok,
    }


def _empty_selection(reason: str) -> dict:
    return {
        "selected_sleeve": NO_TRADE,
        "score": np.nan,
        "sample_trades": 0,
        "active_dates": 0,
        "net_dollars": 0.0,
        "average_dollars": np.nan,
        "profit_factor": np.nan,
        "stress_net_dollars": 0.0,
        "stress_profit_factor": np.nan,
        "best_trade_removed_net": np.nan,
        "sample_ok": False,
        "guard_ok": False,
        "selection_reason": reason,
    }


def _empty_cell_statistics() -> dict:
    return {
        "sample_trades": 0,
        "active_dates": 0,
        "net_dollars": 0.0,
        "average_dollars": np.nan,
        "profit_factor": np.nan,
        "stress_net_dollars": 0.0,
        "stress_profit_factor": np.nan,
        "best_trade_removed_net": np.nan,
        "score": np.nan,
        "sample_ok": False,
        "guard_ok": False,
    }


def build_monthly_plan_cells(
    attached_candidates: pd.DataFrame,
    eligible_session_dates: Iterable | pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return every allowed month/regime/sleeve cell and its causal metrics.

    ``eligible_session_dates`` can be an iterable of date-like values or a
    DataFrame with ``session_date`` and optional ``eligible`` columns.  Passing
    the complete daily-session calendar is preferred; when omitted, dates are
    inferred from candidate entries and therefore omit no-opportunity days.
    """
    candidates = _validated_attached_candidates(attached_candidates)
    dates = _coerce_eligible_session_dates(candidates, eligible_session_dates)

    columns = [
        "plan_time", "plan_year", "plan_month", "regime", "sleeve",
        "score", "sample_trades", "active_dates", "net_dollars",
        "average_dollars", "profit_factor", "stress_net_dollars",
        "stress_profit_factor", "best_trade_removed_net", "sample_ok",
        "guard_ok", "lookback_start", "lookback_end",
        "lookback_session_count",
    ]
    if candidates.empty:
        return pd.DataFrame(columns=columns)

    local_entry = candidates.entry_time.dt.tz_convert(NEW_YORK)
    month_keys = sorted(set(zip(local_entry.dt.year, local_entry.dt.month)))
    date_frame = pd.DataFrame({"session_date": dates})
    if date_frame.empty:
        date_frame["year"] = pd.Series(dtype=int)
    else:
        date_frame["year"] = pd.to_datetime(date_frame.session_date).dt.year

    rows: list[dict] = []
    for year, month in month_keys:
        plan_local = pd.Timestamp(year=year, month=month, day=1, tz=NEW_YORK)
        plan_time = plan_local.tz_convert("UTC")
        prior_dates = date_frame.loc[
            date_frame.year.eq(year)
            & pd.to_datetime(date_frame.session_date).lt(plan_local.tz_localize(None)),
            "session_date",
        ].tail(PLAN_LOOKBACK_SESSIONS).tolist()
        history = candidates.loc[
            candidates.entry_session_date.isin(prior_dates)
            & candidates.exit_time.lt(plan_time)
        ]
        for regime in REGIMES:
            for sleeve in ALLOWED_SLEEVES[regime]:
                cell = history.loc[
                    history.regime.eq(regime) & history.sleeve.eq(sleeve)
                ]
                stats = (
                    _cell_statistics(cell) if not cell.empty
                    else _empty_cell_statistics()
                )
                rows.append({
                    "plan_time": plan_time,
                    "plan_year": year,
                    "plan_month": month,
                    "regime": regime,
                    "sleeve": sleeve,
                    **stats,
                    "lookback_start": prior_dates[0] if prior_dates else None,
                    "lookback_end": prior_dates[-1] if prior_dates else None,
                    "lookback_session_count": len(prior_dates),
                })
    return pd.DataFrame(rows)[columns].sort_values(
        ["plan_time", "regime", "sleeve"], kind="mergesort"
    ).reset_index(drop=True)


def build_monthly_plans(
    attached_candidates: pd.DataFrame,
    eligible_session_dates: Iterable | pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build frozen New York calendar-month plans for guarded and diagnostic use.

    Each plan uses at most the prior 63 eligible sessions from the *same
    calendar year*.  This intentional annual reset means January always starts
    with no history.  Only candidates on those dates whose exits are strictly
    before local midnight at the month boundary enter a cell.  At least 12
    trades on eight active dates are needed before either mode can select it.

    The guarded mode also requires PF >= 1.05, average >= $1, positive net and
    PF >= 1 at $3 total round-trip cost (one dollar more than the $2 baseline),
    and positive net after removing the single best trade. Qualified cells rank by
    ``net_dollars / (sample_trades + 20)``.  Diagnostic mode uses the same rank
    and sample requirement without the performance guard.
    """
    candidates = _validated_attached_candidates(attached_candidates)
    dates = _coerce_eligible_session_dates(candidates, eligible_session_dates)

    columns = [
        "plan_time", "plan_year", "plan_month", "regime", "mode",
        "selected_sleeve", "score", "sample_trades", "active_dates",
        "net_dollars", "average_dollars", "profit_factor",
        "stress_net_dollars", "stress_profit_factor",
        "best_trade_removed_net", "sample_ok", "guard_ok",
        "lookback_start", "lookback_end", "lookback_session_count",
        "eligible_cell_count", "selection_reason",
    ]
    if candidates.empty:
        return pd.DataFrame(columns=columns)

    local_entry = candidates.entry_time.dt.tz_convert(NEW_YORK)
    month_keys = sorted(set(zip(local_entry.dt.year, local_entry.dt.month)))
    date_frame = pd.DataFrame({"session_date": dates})
    if date_frame.empty:
        date_frame["year"] = pd.Series(dtype=int)
    else:
        date_frame["year"] = pd.to_datetime(date_frame.session_date).dt.year

    rows: list[dict] = []
    for year, month in month_keys:
        plan_local = pd.Timestamp(year=year, month=month, day=1, tz=NEW_YORK)
        plan_time = plan_local.tz_convert("UTC")
        prior_dates = date_frame.loc[
            date_frame.year.eq(year)
            & pd.to_datetime(date_frame.session_date).lt(plan_local.tz_localize(None)),
            "session_date",
        ].tail(PLAN_LOOKBACK_SESSIONS).tolist()
        history = candidates.loc[
            candidates.entry_session_date.isin(prior_dates)
            & candidates.exit_time.lt(plan_time)
        ].copy()
        lookback_start = prior_dates[0] if prior_dates else None
        lookback_end = prior_dates[-1] if prior_dates else None

        for regime in REGIMES:
            allowed = ALLOWED_SLEEVES[regime]
            cell_rows: list[dict] = []
            for sleeve in allowed:
                cell = history.loc[
                    history.regime.eq(regime) & history.sleeve.eq(sleeve)
                ]
                if cell.empty:
                    continue
                stats = _cell_statistics(cell)
                cell_rows.append({"sleeve": sleeve, **stats})

            for mode in PLAN_MODES:
                if not allowed:
                    selection = _empty_selection("regime_not_tradeable")
                else:
                    qualified = [
                        cell for cell in cell_rows
                        if cell["guard_ok" if mode == "guarded" else "sample_ok"]
                    ]
                    if not qualified:
                        reason = (
                            "no_guarded_cell" if mode == "guarded"
                            else "no_sampled_cell"
                        )
                        selection = _empty_selection(reason)
                    else:
                        winner = sorted(
                            qualified,
                            key=lambda cell: (
                                -float(cell["score"]),
                                -float(cell["profit_factor"]),
                                -float(cell["average_dollars"]),
                                _SLEEVE_ORDER[cell["sleeve"]],
                            ),
                        )[0]
                        selection = {
                            "selected_sleeve": winner["sleeve"],
                            **{key: value for key, value in winner.items()
                               if key != "sleeve"},
                            "selection_reason": (
                                "highest_guarded_score" if mode == "guarded"
                                else "highest_diagnostic_score"
                            ),
                        }
                rows.append({
                    "plan_time": plan_time,
                    "plan_year": year,
                    "plan_month": month,
                    "regime": regime,
                    "mode": mode,
                    **selection,
                    "lookback_start": lookback_start,
                    "lookback_end": lookback_end,
                    "lookback_session_count": len(prior_dates),
                    "eligible_cell_count": sum(
                        bool(cell["sample_ok"]) for cell in cell_rows
                    ),
                })
    result = pd.DataFrame(rows)
    return result[columns].sort_values(
        ["plan_time", "regime", "mode"], kind="mergesort"
    ).reset_index(drop=True)


def route_adaptive_deck(
    attached_candidates: pd.DataFrame,
    plans: pd.DataFrame,
    mode: str = "guarded",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Route one chronological position using the frozen monthly plan.

    A candidate may enter exactly when the prior selected candidate exits.
    Simultaneous qualified entries are ordered by the dynamic plan score, then
    the frozen sleeve order, then the string representation of candidate ID.
    Every input candidate receives one audit disposition.
    """
    if mode not in PLAN_MODES:
        raise ValueError(f"unknown plan mode: {mode}")
    candidates = _validated_attached_candidates(attached_candidates)

    plan_required = {
        "plan_time", "plan_year", "plan_month", "regime", "mode",
        "selected_sleeve", "score",
    }
    _require(plans, plan_required, "plans")
    selected_plans = plans.loc[plans["mode"].eq(mode)].copy()
    selected_plans["plan_year"] = pd.to_numeric(
        selected_plans.plan_year, errors="raise"
    ).astype(int)
    selected_plans["plan_month"] = pd.to_numeric(
        selected_plans.plan_month, errors="raise"
    ).astype(int)
    if selected_plans.duplicated(["plan_year", "plan_month", "regime"]).any():
        raise ValueError("plans contain duplicate month/regime/mode rows")
    selected_plans["plan_time"] = _utc(selected_plans.plan_time, "plan_time")
    invalid_plan_regimes = set(selected_plans.regime.dropna().astype(str)) - set(REGIMES)
    if selected_plans.regime.isna().any() or invalid_plan_regimes:
        raise ValueError(f"plans contain unknown regimes: {sorted(invalid_plan_regimes)}")
    expected_plan_times: list[pd.Timestamp] = []
    for year, month in zip(selected_plans.plan_year, selected_plans.plan_month):
        if month < 1 or month > 12:
            raise ValueError("plan_month must be between 1 and 12")
        expected_plan_times.append(
            pd.Timestamp(year=year, month=month, day=1, tz=NEW_YORK).tz_convert("UTC")
        )
    if len(selected_plans) and not selected_plans.plan_time.reset_index(drop=True).eq(
        pd.Series(expected_plan_times)
    ).all():
        raise ValueError("plan_time must equal the New York calendar-month boundary")
    bad_selections = set(selected_plans.selected_sleeve.dropna().astype(str)) - (
        set(SLEEVES) | {NO_TRADE}
    )
    if selected_plans.selected_sleeve.isna().any() or bad_selections:
        raise ValueError(f"plans contain unknown sleeve selections: {sorted(bad_selections)}")
    disallowed = selected_plans.apply(
        lambda row: (
            row.selected_sleeve != NO_TRADE
            and row.selected_sleeve not in ALLOWED_SLEEVES[row.regime]
        ),
        axis=1,
    )
    if disallowed.any():
        raise ValueError("monthly plan selects a sleeve outside its fixed regime mapping")
    selected_scores = pd.to_numeric(selected_plans.score, errors="coerce")
    missing_trade_score = selected_plans.selected_sleeve.ne(NO_TRADE) & ~np.isfinite(
        selected_scores.to_numpy(dtype=float)
    )
    if missing_trade_score.any():
        raise ValueError("a trading monthly plan needs a finite score")
    selected_plans["score"] = selected_scores

    local = candidates.entry_time.dt.tz_convert(NEW_YORK)
    candidates["plan_year"] = local.dt.year
    candidates["plan_month"] = local.dt.month
    plan_columns = [
        "plan_time", "plan_year", "plan_month", "regime",
        "selected_sleeve", "score",
    ]
    routed = candidates.merge(
        selected_plans[plan_columns].rename(columns={"score": "plan_score"}),
        on=["plan_year", "plan_month", "regime"],
        how="left",
        validate="many_to_one",
    )
    if (
        routed.plan_time.notna()
        & (pd.to_datetime(routed.plan_time, utc=True) > routed.entry_time)
    ).any():
        raise ValueError("a candidate was assigned a future monthly plan")
    routed["_candidate_key"] = routed.candidate_id.astype(str)
    routed["_sleeve_order"] = routed.sleeve.map(_SLEEVE_ORDER)
    routed = routed.sort_values(
        ["entry_time", "_candidate_key"], kind="mergesort"
    ).reset_index(drop=True)

    audit: list[dict] = []
    selected_rows: list[pd.Series] = []
    position_free_at: pd.Timestamp | None = None

    for stamp, contenders in routed.groupby("entry_time", sort=True):
        qualifying: list[pd.Series] = []
        for _, contender in contenders.iterrows():
            base = {
                "candidate_id": contender.candidate_id,
                "entry_time": stamp,
                "sleeve": contender.sleeve,
                "regime": contender.regime,
                "mode": mode,
                "plan_time": contender.plan_time,
                "selected_sleeve": contender.selected_sleeve,
                "plan_score": contender.plan_score,
                "winner_candidate_id": None,
            }
            if pd.isna(contender.plan_time):
                audit.append({**base, "disposition": "suppressed", "reason": "no_monthly_plan"})
            elif contender.regime == "unknown" or contender.sleeve not in ALLOWED_SLEEVES[contender.regime]:
                audit.append({**base, "disposition": "suppressed", "reason": "mapping_not_allowed"})
            elif contender.selected_sleeve == NO_TRADE:
                audit.append({**base, "disposition": "suppressed", "reason": "no_trade_plan"})
            elif contender.sleeve != contender.selected_sleeve:
                audit.append({**base, "disposition": "suppressed", "reason": "sleeve_not_selected"})
            else:
                qualifying.append(contender)

        if not qualifying:
            continue
        if position_free_at is not None and stamp < position_free_at:
            for contender in qualifying:
                audit.append({
                    "candidate_id": contender.candidate_id,
                    "entry_time": stamp,
                    "sleeve": contender.sleeve,
                    "regime": contender.regime,
                    "mode": mode,
                    "plan_time": contender.plan_time,
                    "selected_sleeve": contender.selected_sleeve,
                    "plan_score": contender.plan_score,
                    "winner_candidate_id": None,
                    "disposition": "suppressed",
                    "reason": "position_busy",
                })
            continue

        eligible = pd.DataFrame(qualifying).sort_values(
            ["plan_score", "_sleeve_order", "_candidate_key"],
            ascending=[False, True, True],
            kind="mergesort",
        )
        winner = eligible.iloc[0]
        winner_id = winner.candidate_id
        selected_rows.append(winner)
        position_free_at = pd.Timestamp(winner.exit_time)
        for _, contender in eligible.iterrows():
            is_winner = contender.candidate_id == winner_id
            audit.append({
                "candidate_id": contender.candidate_id,
                "entry_time": stamp,
                "sleeve": contender.sleeve,
                "regime": contender.regime,
                "mode": mode,
                "plan_time": contender.plan_time,
                "selected_sleeve": contender.selected_sleeve,
                "plan_score": contender.plan_score,
                "winner_candidate_id": winner_id,
                "disposition": "selected" if is_winner else "suppressed",
                "reason": "highest_plan_score" if is_winner else "simultaneous_lower_score",
            })

    if selected_rows:
        trades = pd.DataFrame(selected_rows).drop(
            columns=["_candidate_key", "_sleeve_order"], errors="ignore"
        ).reset_index(drop=True)
    else:
        trades = routed.iloc[0:0].drop(
            columns=["_candidate_key", "_sleeve_order"], errors="ignore"
        ).copy()
    audit_frame = pd.DataFrame(audit)
    if len(audit_frame) != len(candidates):
        raise AssertionError("adaptive router did not audit every candidate exactly once")
    if not trades.empty and len(trades) > 1:
        entries = trades.entry_time.iloc[1:].reset_index(drop=True)
        prior_exits = trades.exit_time.iloc[:-1].reset_index(drop=True)
        if not (entries >= prior_exits).all():
            raise AssertionError("adaptive router emitted overlapping positions")
    return trades, audit_frame

