"""Pure selection and walk-forward logic for the MNQ precision frontier.

The experiment deliberately keeps the candidate grid small.  Every filter is
available no later than the modeled entry, and every monthly plan uses only
trades known flat before that New York month begins.  The module performs no
file I/O and does not describe the retrospective walk-forward as validation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from typing import Final, Iterable

import numpy as np
import pandas as pd

from experiments.mnq_frequent_base import (
    CASH_MOMENTUM,
    NEW_YORK,
    TREND_PULLBACK,
    route_candidates,
)


BASELINE_COST: Final = 2.0
INTERMEDIATE_COST: Final = 3.0
STRESS_COST: Final = 5.0
REENTRY_DELAY_MINUTES: Final = 5
WILSON_Z_ONE_SIDED_95: Final = 1.6448536269514722
BOOTSTRAP_SEED: Final = 20261021
BOOTSTRAP_SAMPLES: Final = 5_000
BOOTSTRAP_BLOCK_DAYS: Final = 5

BURN_IN_MONTHS: Final = ("2026-01", "2026-02")
WALK_FORWARD_MONTHS: Final = (
    "2026-03", "2026-04", "2026-05", "2026-06",
    "2026-07", "2026-08", "2026-09",
)
MONITOR_MONTH: Final = "2026-10"

AGGREGATE_MIN_TRADES_PER_DAY: Final = 2.0
AGGREGATE_MIN_ACTIVE_DAY_PCT: Final = 85.0
AGGREGATE_MIN_TRADES: Final = 250
MONTH_MIN_TRADES_PER_DAY: Final = 1.5
MONTH_MIN_ACTIVE_DAY_PCT: Final = 75.0
MONTH_MIN_TRADES: Final = 30
RESEARCH_MIN_WIN_RATE: Final = 60.0
RESEARCH_MIN_BASELINE_WILSON_LCB: Final = 0.55
RESEARCH_MIN_BASELINE_PF: Final = 1.30
RESEARCH_MIN_AVERAGE_TRADE: Final = 4.0
RESEARCH_MIN_INTERMEDIATE_PF: Final = 1.20
RESEARCH_MIN_STRESS_PF: Final = 1.10
RESEARCH_MIN_BASELINE_NET_TO_DD: Final = 2.00
RESEARCH_MIN_STRESS_NET_TO_DD: Final = 1.00
RESEARCH_MIN_POSITIVE_MONTHS_BASELINE: Final = 6
RESEARCH_MIN_POSITIVE_MONTHS_STRESS: Final = 5
CADENCE_FRONTIER_LEVELS: Final = (2.0, 1.0, 0.5)

# The baseline volume>=1 condition is already part of the upstream 10m/1R
# candidate.  These are the only three numeric cutoffs tuned by this study.
TUNED_THRESHOLDS: Final = {
    "signal_volume_ratio": 1.25,
    "signal_trend_strength": 0.50,
    "signal_volatility_ratio": 1.00,
}


@dataclass(frozen=True)
class PrecisionConfig:
    """One interpretable filter policy for the fixed trend/cash candidate pool."""

    config_id: str
    trend_filter: str
    cash_mode: str = "all"
    complexity: int = 0


# Eighteen configurations are enough to measure the precision/cadence tradeoff
# without an open-ended search.  The first row reproduces the fast trend+cash
# diagnostic before any precision filter is added.
CONFIGS: Final = (
    PrecisionConfig("BASELINE", "base", "all", 0),
    PrecisionConfig("VOL125", "volume125", "all", 1),
    PrecisionConfig("STRENGTH050", "strength050", "all", 1),
    PrecisionConfig("VOLATILITY100", "volatility100", "all", 1),
    PrecisionConfig("FRESH", "fresh", "all", 1),
    PrecisionConfig("EARLY", "early", "all", 1),
    PrecisionConfig("MIDDLE", "middle", "all", 1),
    PrecisionConfig("LONG", "long", "all", 1),
    PrecisionConfig("SHORT", "short", "all", 1),
    PrecisionConfig("VOL125_STRENGTH050", "volume125_strength050", "all", 2),
    PrecisionConfig("FRESH_STRENGTH050", "fresh_strength050", "all", 2),
    PrecisionConfig("BASELINE_CONFIRMED_CASH", "base", "confirmed", 1),
    PrecisionConfig("FRESH_CONFIRMED_CASH", "fresh", "confirmed", 2),
    PrecisionConfig("STRENGTH050_CONFIRMED_CASH", "strength050", "confirmed", 2),
    PrecisionConfig("BASELINE_TREND_ONLY", "base", "exclude", 1),
    PrecisionConfig("FRESH_TREND_ONLY", "fresh", "exclude", 2),
    PrecisionConfig("STRENGTH050_TREND_ONLY", "strength050", "exclude", 2),
    PrecisionConfig("VOL125_TREND_ONLY", "volume125", "exclude", 2),
)

CONFIG_BY_ID: Final = {config.config_id: config for config in CONFIGS}
ALLOWED_TREND_FILTERS: Final = {
    "base", "volume125", "strength050", "volatility100", "fresh",
    "early", "middle", "long", "short", "volume125_strength050",
    "fresh_strength050",
}
ALLOWED_CASH_MODES: Final = {"all", "confirmed", "exclude"}


def _require(frame: pd.DataFrame, columns: set[str], label: str) -> None:
    missing = sorted(columns - set(frame.columns))
    if missing:
        raise ValueError(f"{label} missing columns: {missing}")


def _boolean(values: pd.Series, label: str) -> pd.Series:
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


def validate_configs(configs: Iterable[PrecisionConfig] = CONFIGS) -> tuple[PrecisionConfig, ...]:
    result = tuple(configs)
    if not result or len(result) > 20:
        raise ValueError("precision grid must contain 1 to 20 configurations")
    ids = [config.config_id for config in result]
    if len(ids) != len(set(ids)):
        raise ValueError("precision configuration IDs must be unique")
    if "BASELINE" not in ids:
        raise ValueError("precision grid must preserve BASELINE")
    for config in result:
        if config.trend_filter not in ALLOWED_TREND_FILTERS:
            raise ValueError(f"unknown trend filter: {config.trend_filter}")
        if config.cash_mode not in ALLOWED_CASH_MODES:
            raise ValueError(f"unknown cash mode: {config.cash_mode}")
        if config.complexity < 0:
            raise ValueError("configuration complexity cannot be negative")
    return result


def config_table(configs: Iterable[PrecisionConfig] = CONFIGS) -> pd.DataFrame:
    return pd.DataFrame([asdict(config) for config in validate_configs(configs)])


def validate_pool(pool: pd.DataFrame) -> pd.DataFrame:
    required = {
        "candidate_id", "sleeve", "entry_time", "exit_time",
        "decision_available_at", "net_dollars", "gross_before_costs",
        "marked_offsets", "direction", "cash_confirmed", "trend_fresh",
        "signal_volume_ratio", "signal_volatility_ratio",
        "signal_trend_strength", "signal_time_bucket",
    }
    _require(pool, required, "precision candidate pool")
    if pool.empty or pool.candidate_id.isna().any() or pool.candidate_id.duplicated().any():
        raise ValueError("precision candidate IDs must be nonempty and unique")
    frame = pool.copy()
    for column in ("entry_time", "exit_time", "decision_available_at"):
        frame[column] = pd.to_datetime(frame[column], utc=True, errors="raise")
    if (frame.decision_available_at > frame.entry_time).any():
        raise ValueError("precision feature becomes available after entry")
    if (frame.exit_time < frame.entry_time).any():
        raise ValueError("precision candidate exits before entry")
    if not set(frame.sleeve).issubset({TREND_PULLBACK, CASH_MOMENTUM}):
        raise ValueError("precision pool contains an unsupported sleeve")
    numeric = frame[["net_dollars", "gross_before_costs"]].apply(
        pd.to_numeric, errors="raise"
    )
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("precision economics must be finite")
    frame[["net_dollars", "gross_before_costs"]] = numeric
    frame["cash_confirmed"] = _boolean(frame.cash_confirmed, "cash_confirmed")
    frame["trend_fresh"] = _boolean(frame.trend_fresh, "trend_fresh")
    trend = frame.sleeve.eq(TREND_PULLBACK)
    signal_columns = [
        "signal_volume_ratio", "signal_volatility_ratio",
        "signal_trend_strength",
    ]
    frame[signal_columns] = frame[signal_columns].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(frame.loc[trend, signal_columns].to_numpy(dtype=float)).all():
        raise ValueError("trend signal features must be finite")
    return frame.sort_values(["entry_time", "sleeve", "candidate_id"], kind="mergesort").reset_index(drop=True)


def _trend_mask(rows: pd.DataFrame, name: str) -> pd.Series:
    if name not in ALLOWED_TREND_FILTERS:
        raise ValueError(f"unknown trend filter: {name}")
    mask = pd.Series(True, index=rows.index)
    if name in ("volume125", "volume125_strength050"):
        mask &= rows.signal_volume_ratio.ge(TUNED_THRESHOLDS["signal_volume_ratio"])
    if name in ("strength050", "volume125_strength050", "fresh_strength050"):
        mask &= rows.signal_trend_strength.ge(TUNED_THRESHOLDS["signal_trend_strength"])
    if name == "volatility100":
        mask &= rows.signal_volatility_ratio.ge(TUNED_THRESHOLDS["signal_volatility_ratio"])
    if name in ("fresh", "fresh_strength050"):
        mask &= rows.trend_fresh
    if name == "early":
        mask &= rows.signal_time_bucket.eq("NY early")
    if name == "middle":
        mask &= rows.signal_time_bucket.eq("NY middle")
    if name == "long":
        mask &= rows.direction.eq("long")
    if name == "short":
        mask &= rows.direction.eq("short")
    return mask


def filter_config(pool: pd.DataFrame, config: PrecisionConfig) -> pd.DataFrame:
    """Apply one causal policy before position routing."""
    if config.trend_filter not in ALLOWED_TREND_FILTERS:
        raise ValueError(f"unknown trend filter: {config.trend_filter}")
    if config.cash_mode not in ALLOWED_CASH_MODES:
        raise ValueError(f"unknown cash mode: {config.cash_mode}")
    if config.complexity < 0:
        raise ValueError("configuration complexity cannot be negative")
    frame = validate_pool(pool)
    trend = frame.sleeve.eq(TREND_PULLBACK)
    cash = frame.sleeve.eq(CASH_MOMENTUM)
    keep = pd.Series(False, index=frame.index)
    keep.loc[trend] = _trend_mask(frame.loc[trend], config.trend_filter)
    if config.cash_mode == "all":
        keep.loc[cash] = True
    elif config.cash_mode == "confirmed":
        keep.loc[cash] = frame.loc[cash, "cash_confirmed"]
    elif config.cash_mode != "exclude":
        raise ValueError(f"unknown cash mode: {config.cash_mode}")
    return frame.loc[keep].copy().reset_index(drop=True)


def route_config(
    pool: pd.DataFrame,
    config: PrecisionConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    candidates = filter_config(pool, config)
    return route_candidates(
        candidates,
        reentry_delay_minutes=REENTRY_DELAY_MINUTES,
    )


def build_route_cache(
    pool: pd.DataFrame,
    configs: Iterable[PrecisionConfig] = CONFIGS,
) -> dict[str, dict[str, pd.DataFrame]]:
    """Route every config once, safely reusable for date-aligned slices.

    All configured positions must become known flat on their New York entry
    date.  That invariant makes routing separable by date, so slicing one full
    route produces exactly the same result as rerouting an expanding prefix or
    one test month.  This removes repeated route work without changing trades.
    """
    frame = validate_pool(pool)
    grid = validate_configs(configs)
    entry_dates = _date_labels(frame)
    exit_dates = pd.to_datetime(frame.exit_time, utc=True).dt.tz_convert(
        NEW_YORK
    ).dt.strftime("%Y-%m-%d")
    if not entry_dates.equals(exit_dates):
        raise ValueError("route caching requires every candidate to close on its entry date")
    release_dates = (
        pd.to_datetime(frame.exit_time, utc=True)
        + pd.Timedelta(minutes=REENTRY_DELAY_MINUTES)
    ).dt.tz_convert(NEW_YORK).dt.strftime("%Y-%m-%d")
    if not entry_dates.equals(release_dates):
        raise ValueError(
            "route caching requires the reentry lock to end on the entry date"
        )
    cache: dict[str, dict[str, pd.DataFrame]] = {}
    for config in grid:
        filtered = filter_config(frame, config)
        trades, audit = route_candidates(
            filtered, reentry_delay_minutes=REENTRY_DELAY_MINUTES
        )
        cache[config.config_id] = {
            "filtered": filtered,
            "trades": trades,
            "audit": audit,
        }
    return cache


def _cache_slice(frame: pd.DataFrame, dates: Iterable[str]) -> pd.DataFrame:
    allowed = {str(value) for value in dates}
    return frame.loc[_date_labels(frame).isin(allowed)].copy().reset_index(drop=True)


def wilson_lower_bound(wins: int, trials: int) -> float | None:
    """Return the one-sided 95% Wilson lower bound for the win probability."""
    if trials < 0 or wins < 0 or wins > trials:
        raise ValueError("invalid Wilson counts")
    if trials == 0:
        return None
    z = WILSON_Z_ONE_SIDED_95
    p = wins / trials
    denominator = 1.0 + z * z / trials
    center = p + z * z / (2.0 * trials)
    margin = z * math.sqrt(p * (1.0 - p) / trials + z * z / (4.0 * trials * trials))
    return float((center - margin) / denominator)


def _profit_factor(pnl: pd.Series) -> float | None:
    values = pd.to_numeric(pnl, errors="raise").astype(float)
    gain = float(values.loc[values > 0].sum())
    loss = float(-values.loc[values < 0].sum())
    if loss > 0:
        return gain / loss
    return math.inf if gain > 0 else None


def _closed_drawdown(pnl: pd.Series) -> float:
    equity = np.r_[0.0, np.cumsum(pd.to_numeric(pnl, errors="raise").to_numpy(float))]
    return float(np.max(np.maximum.accumulate(equity) - equity)) if len(equity) else 0.0


def _marked_drawdown(trades: pd.DataFrame, *, extra_cost: float = 0.0) -> float:
    equity = peak = maximum = 0.0
    for row in trades.sort_values("entry_time", kind="mergesort").itertuples():
        offsets = row.marked_offsets
        if isinstance(offsets, str):
            offsets = json.loads(offsets)
        for offset in offsets:
            marked = equity + float(offset) - extra_cost
            peak = max(peak, marked)
            maximum = max(maximum, peak - marked)
        equity += float(row.net_dollars) - extra_cost
        peak = max(peak, equity)
        maximum = max(maximum, peak - equity)
    return float(maximum)


def _date_labels(trades: pd.DataFrame) -> pd.Series:
    if trades.empty:
        return pd.Series(index=trades.index, dtype="string")
    return pd.to_datetime(trades.entry_time, utc=True).dt.tz_convert(
        NEW_YORK
    ).dt.strftime("%Y-%m-%d")


def _net_to_drawdown(net: float, drawdown: float) -> float:
    if drawdown > 0:
        return float(net / drawdown)
    return math.inf if net > 0 else 0.0


def _bootstrap_daily_lcb(
    trades: pd.DataFrame,
    dates: list[str],
    *,
    seed: int = BOOTSTRAP_SEED,
) -> float | None:
    """Deterministic circular five-session block bootstrap of mean daily P/L."""
    if not dates:
        return None
    daily = pd.Series(0.0, index=pd.Index(dates, name="session_date"))
    if not trades.empty:
        realized = trades.assign(_date=_date_labels(trades).to_numpy()).groupby(
            "_date"
        ).net_dollars.sum()
        common = daily.index.intersection(realized.index)
        daily.loc[common] = realized.reindex(common)
    values = daily.to_numpy(dtype=float)
    block = min(BOOTSTRAP_BLOCK_DAYS, len(values))
    blocks_needed = math.ceil(len(values) / block)
    offsets = np.arange(block, dtype=np.int64)
    rng = np.random.default_rng(seed)
    means = np.empty(BOOTSTRAP_SAMPLES, dtype=float)
    for first in range(0, BOOTSTRAP_SAMPLES, 500):
        count = min(500, BOOTSTRAP_SAMPLES - first)
        starts = rng.integers(0, len(values), size=(count, blocks_needed))
        indices = (starts[:, :, None] + offsets) % len(values)
        samples = values[indices].reshape(count, -1)[:, :len(values)]
        means[first:first + count] = samples.mean(axis=1)
    return float(np.quantile(means, 0.05))


def performance_metrics(
    trades: pd.DataFrame,
    eligible_dates: Iterable[str],
    *,
    compute_robustness: bool = False,
) -> dict:
    dates = sorted({str(value) for value in eligible_dates})
    ordered = trades.sort_values(["entry_time", "candidate_id"], kind="mergesort").copy()
    count = len(ordered)
    labels = _date_labels(ordered)
    if not set(labels.astype(str)).issubset(set(dates)):
        raise ValueError("trade date is outside the eligible metric denominator")
    pnl = ordered.net_dollars.astype(float) if count else pd.Series(dtype=float)
    gross = ordered.gross_before_costs.astype(float) if count else pd.Series(dtype=float)
    intermediate = gross - INTERMEDIATE_COST
    stress = gross - STRESS_COST
    wins = int(pnl.gt(0).sum())
    losses = int(pnl.lt(0).sum())
    breakeven = int(pnl.eq(0).sum())
    stress_wins = int(stress.gt(0).sum())
    stress_losses = int(stress.lt(0).sum())
    stress_breakeven = int(stress.eq(0).sum())
    denominator = len(dates)
    marked = _marked_drawdown(ordered)
    intermediate_marked = _marked_drawdown(
        ordered, extra_cost=INTERMEDIATE_COST - BASELINE_COST
    )
    stress_marked = _marked_drawdown(ordered, extra_cost=STRESS_COST - BASELINE_COST)
    net = float(pnl.sum())
    intermediate_net = float(intermediate.sum())
    stress_net = float(stress.sum())
    remove_trades = max(1, math.ceil(count * 0.01)) if count else 0
    best_1pct_removed_net = (
        float(pnl.sort_values(ascending=False).iloc[remove_trades:].sum())
        if count else 0.0
    )
    daily = pd.Series(0.0, index=pd.Index(dates, name="session_date"))
    if count:
        realized = ordered.assign(_date=labels.to_numpy()).groupby("_date").net_dollars.sum()
        common = daily.index.intersection(realized.index)
        daily.loc[common] = realized.reindex(common)
    remove_days = min(5, len(daily))
    best_5_days_removed_net = float(
        daily.sort_values(ascending=False).iloc[remove_days:].sum()
    )
    return {
        "trades": count,
        "eligible_days": denominator,
        "trades_per_day": count / denominator if denominator else None,
        "active_days": int(labels.nunique()) if count else 0,
        "active_day_pct": 100.0 * labels.nunique() / denominator if denominator else None,
        "wins": wins,
        "losses": losses,
        "breakeven": breakeven,
        "win_rate": 100.0 * wins / count if count else None,
        "wilson_lcb": wilson_lower_bound(wins, count),
        "wilson_lcb_at_2_cost": wilson_lower_bound(wins, count),
        "gross_before_costs": float(gross.sum()),
        "modeled_costs": float(count * BASELINE_COST),
        "net_pnl": net,
        "average_trade": float(pnl.mean()) if count else None,
        "profit_factor": _profit_factor(pnl),
        "closed_drawdown": _closed_drawdown(pnl),
        "marked_drawdown": marked,
        "net_to_marked_drawdown": _net_to_drawdown(net, marked),
        "net_at_3_cost": intermediate_net,
        "pf_at_3_cost": _profit_factor(intermediate),
        "marked_dd_at_3_cost": intermediate_marked,
        "net_at_5_cost": stress_net,
        "pf_at_5_cost": _profit_factor(stress),
        "marked_dd_at_5_cost": stress_marked,
        "net_to_marked_dd_at_5_cost": _net_to_drawdown(stress_net, stress_marked),
        "wins_at_5_cost": stress_wins,
        "losses_at_5_cost": stress_losses,
        "breakeven_at_5_cost": stress_breakeven,
        "win_rate_at_5_cost": 100.0 * stress_wins / count if count else None,
        "wilson_lcb_at_5_cost": wilson_lower_bound(stress_wins, count),
        "best_1pct_removed_count": remove_trades,
        "best_1pct_removed_net": best_1pct_removed_net,
        "best_5_days_removed_count": remove_days,
        "best_5_days_removed_net": best_5_days_removed_net,
        "bootstrap_daily_mean_lcb": (
            _bootstrap_daily_lcb(ordered, dates) if compute_robustness else None
        ),
        "observed_100pct_wins": bool(count > 0 and wins == count),
        "observed_100pct_wins_at_5_cost": bool(count > 0 and stress_wins == count),
    }


def _rank_value(value) -> float:
    if value is None or pd.isna(value):
        return -math.inf
    return float(value)


def select_config(
    training_pool: pd.DataFrame,
    eligible_dates: Iterable[str],
    configs: Iterable[PrecisionConfig] = CONFIGS,
    *,
    route_cache: dict[str, dict[str, pd.DataFrame]] | None = None,
) -> tuple[PrecisionConfig, pd.DataFrame]:
    """Score and select one config using completed training history only.

    Training qualification uses the frozen >=2 trades/day and >=85% active-day
    screen.  The >=250-trade minimum is an aggregate March-September acceptance
    gate because the January-February burn-in cannot reach it.  BASELINE is the
    predeclared fallback when no training configuration clears both screens.
    """
    grid = validate_configs(configs)
    dates = sorted({str(value) for value in eligible_dates})
    rows = []
    for config in grid:
        if route_cache is None:
            routed, _audit = route_config(training_pool, config)
        else:
            if config.config_id not in route_cache:
                raise ValueError(f"route cache missing config: {config.config_id}")
            routed = _cache_slice(route_cache[config.config_id]["trades"], dates)
        metrics = performance_metrics(routed, dates)
        cadence_ok = bool(
            metrics["trades_per_day"] is not None
            and metrics["trades_per_day"] >= AGGREGATE_MIN_TRADES_PER_DAY
            and metrics["active_day_pct"] >= AGGREGATE_MIN_ACTIVE_DAY_PCT
        )
        rows.append({
            **asdict(config),
            **metrics,
            "selection_cadence_ok": cadence_ok,
        })
    board = pd.DataFrame(rows)
    qualified = board.loc[board.selection_cadence_ok].copy()
    if qualified.empty:
        qualified = board.loc[board.config_id.eq("BASELINE")].copy()
        qualified["selection_fallback"] = True
    else:
        qualified["selection_fallback"] = False
    qualified["_wilson"] = qualified.wilson_lcb_at_5_cost.map(_rank_value)
    qualified["_pf5"] = qualified.pf_at_5_cost.map(_rank_value)
    qualified["_ratio5"] = qualified.net_to_marked_dd_at_5_cost.map(_rank_value)
    qualified = qualified.sort_values(
        ["_wilson", "_pf5", "_ratio5", "complexity", "config_id"],
        ascending=[False, False, False, True, True],
        kind="mergesort",
    )
    winner_id = str(qualified.iloc[0].config_id)
    board["selected"] = board.config_id.eq(winner_id)
    board["selection_fallback"] = False
    board.loc[board.selected, "selection_fallback"] = bool(
        qualified.iloc[0].selection_fallback
    )
    lookup = {config.config_id: config for config in grid}
    return lookup[winner_id], board


def _month_start(month: str) -> pd.Timestamp:
    try:
        return pd.Timestamp(f"{month}-01", tz=NEW_YORK).tz_convert("UTC")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid month: {month}") from exc


def _next_month(month: str) -> str:
    value = pd.Timestamp(f"{month}-01") + pd.offsets.MonthBegin(1)
    return value.strftime("%Y-%m")


def _month_dates(eligible_dates: Iterable[str], month: str) -> list[str]:
    return sorted(str(value) for value in eligible_dates if str(value).startswith(month))


def _pool_before(pool: pd.DataFrame, plan_time: pd.Timestamp) -> pd.DataFrame:
    return pool.loc[(pool.entry_time < plan_time) & (pool.exit_time < plan_time)].copy()


def _pool_month(pool: pd.DataFrame, month: str) -> pd.DataFrame:
    labels = _date_labels(pool)
    return pool.loc[labels.str.startswith(month, na=False)].copy()


def build_precision_cadence_board(
    pool: pd.DataFrame,
    eligible_dates: Iterable[str],
    configs: Iterable[PrecisionConfig] = CONFIGS,
    *,
    route_cache: dict[str, dict[str, pd.DataFrame]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate every fixed config and summarize the win-rate/cadence frontier.

    These rows are diagnostics over already-viewed data.  They do not replace
    the expanding monthly selection result and must not be called validation.
    """
    frame = validate_pool(pool)
    grid = validate_configs(configs)
    dates = sorted({str(value) for value in eligible_dates if str(value).startswith("2026-")})
    periods = (
        (
            "walk_forward_window_2026_03_09",
            [value for value in dates if "2026-03-01" <= value < "2026-10-01"],
        ),
        ("full_2026_through_10_13", dates),
    )
    rows: list[dict] = []
    for period, period_dates in periods:
        allowed = set(period_dates)
        labels = _date_labels(frame)
        period_pool = frame.loc[labels.isin(allowed)].copy()
        for config in grid:
            if route_cache is None:
                routed, _audit = route_config(period_pool, config)
            else:
                if config.config_id not in route_cache:
                    raise ValueError(f"route cache missing config: {config.config_id}")
                routed = _cache_slice(
                    route_cache[config.config_id]["trades"], period_dates
                )
            metrics = performance_metrics(routed, period_dates)
            rows.append({
                "period": period,
                **asdict(config),
                **metrics,
                "cadence_ge_2": bool(metrics["trades_per_day"] >= 2.0),
                "cadence_ge_1": bool(metrics["trades_per_day"] >= 1.0),
                "cadence_ge_0_5": bool(metrics["trades_per_day"] >= 0.5),
            })
    board = pd.DataFrame(rows)
    frontier_rows: list[dict] = []
    for period, period_rows in board.groupby("period", sort=False):
        for minimum in CADENCE_FRONTIER_LEVELS:
            qualified = period_rows.loc[period_rows.trades_per_day.ge(minimum)].copy()
            if qualified.empty:
                frontier_rows.append({
                    "period": period,
                    "frontier_basis": "minimum_average_trades_per_day_only",
                    "minimum_trades_per_day": minimum,
                    "config_id": None,
                    "trades": 0,
                    "trades_per_day": None,
                    "active_day_pct": None,
                    "win_rate": None,
                    "wilson_lcb": None,
                    "win_rate_at_5_cost": None,
                    "wilson_lcb_at_5_cost": None,
                    "observed_100pct_wins": False,
                    "observed_100pct_wins_at_5_cost": False,
                })
                continue
            qualified["_win_rate"] = qualified.win_rate.map(_rank_value)
            qualified["_wilson"] = qualified.wilson_lcb.map(_rank_value)
            winner = qualified.sort_values(
                ["_win_rate", "_wilson", "trades", "complexity", "config_id"],
                ascending=[False, False, False, True, True],
                kind="mergesort",
            ).iloc[0]
            frontier_rows.append({
                "period": period,
                "frontier_basis": "minimum_average_trades_per_day_only",
                "minimum_trades_per_day": minimum,
                "config_id": winner.config_id,
                "trades": int(winner.trades),
                "trades_per_day": float(winner.trades_per_day),
                "active_day_pct": float(winner.active_day_pct),
                "win_rate": float(winner.win_rate),
                "wilson_lcb": float(winner.wilson_lcb),
                "win_rate_at_5_cost": float(winner.win_rate_at_5_cost),
                "wilson_lcb_at_5_cost": float(winner.wilson_lcb_at_5_cost),
                "observed_100pct_wins": bool(winner.observed_100pct_wins),
                "observed_100pct_wins_at_5_cost": bool(
                    winner.observed_100pct_wins_at_5_cost
                ),
            })
        nonempty = period_rows.loc[period_rows.trades.gt(0)]
        frontier_rows.append({
            "period": period,
            "frontier_basis": "any_nonempty_config_diagnostic",
            "minimum_trades_per_day": 0.0,
            "config_id": None,
            "trades": int(nonempty.trades.sum()),
            "trades_per_day": None,
            "active_day_pct": None,
            "win_rate": None,
            "wilson_lcb": None,
            "win_rate_at_5_cost": None,
            "wilson_lcb_at_5_cost": None,
            "observed_100pct_wins": bool(nonempty.observed_100pct_wins.any()),
            "observed_100pct_wins_at_5_cost": bool(
                nonempty.observed_100pct_wins_at_5_cost.any()
            ),
        })
    return board, pd.DataFrame(frontier_rows)


def research_acceptance_checks(
    aggregate: dict,
    monthly: pd.DataFrame,
    aggregate_cadence: dict[str, bool],
    monthly_cadence: dict[str, bool],
) -> tuple[dict[str, bool], dict]:
    """Apply the frozen robustness gates to March-September results."""
    full = monthly.loc[
        monthly.evaluation_kind.eq("walk_forward_test")
    ].sort_values("plan_month", kind="mergesort").reset_index(drop=True)
    expected = list(WALK_FORWARD_MONTHS)
    complete = full.plan_month.tolist() == expected
    positive_2 = int(full.net_pnl.gt(0).sum()) if complete else 0
    positive_5 = int(full.net_at_5_cost.gt(0).sum()) if complete else 0
    losses_5 = full.net_at_5_cost.lt(0).tolist() if complete else []
    no_consecutive_losses_5 = bool(
        complete and not any(
            losses_5[index - 1] and losses_5[index]
            for index in range(1, len(losses_5))
        )
    )
    month_net_5 = (
        full.set_index("plan_month").net_at_5_cost.astype(float)
        if complete else pd.Series(dtype=float)
    )
    q2_net_5 = float(month_net_5.reindex(
        ["2026-04", "2026-05", "2026-06"], fill_value=0.0
    ).sum()) if complete else 0.0
    q3_net_5 = float(month_net_5.reindex(
        ["2026-07", "2026-08", "2026-09"], fill_value=0.0
    ).sum()) if complete else 0.0
    gate = {
        "aggregate_cadence": all(aggregate_cadence.values()),
        "every_full_month_cadence": bool(
            complete and all(monthly_cadence.values())
        ),
        "win_rate_at_2_cost": bool(
            aggregate["win_rate"] is not None
            and aggregate["win_rate"] >= RESEARCH_MIN_WIN_RATE
        ),
        "wilson_lcb_at_2_cost": bool(
            aggregate["wilson_lcb_at_2_cost"] is not None
            and aggregate["wilson_lcb_at_2_cost"] >= RESEARCH_MIN_BASELINE_WILSON_LCB
        ),
        "pf_at_2_cost": bool(
            aggregate["profit_factor"] is not None
            and aggregate["profit_factor"] >= RESEARCH_MIN_BASELINE_PF
        ),
        "average_trade_at_2_cost": bool(
            aggregate["average_trade"] is not None
            and aggregate["average_trade"] >= RESEARCH_MIN_AVERAGE_TRADE
        ),
        "pf_at_3_cost": bool(
            aggregate["pf_at_3_cost"] is not None
            and aggregate["pf_at_3_cost"] >= RESEARCH_MIN_INTERMEDIATE_PF
        ),
        "net_at_3_cost": aggregate["net_at_3_cost"] > 0,
        "pf_at_5_cost": bool(
            aggregate["pf_at_5_cost"] is not None
            and aggregate["pf_at_5_cost"] >= RESEARCH_MIN_STRESS_PF
        ),
        "net_at_5_cost": aggregate["net_at_5_cost"] > 0,
        "net_to_marked_dd_at_2_cost": (
            aggregate["net_to_marked_drawdown"] >= RESEARCH_MIN_BASELINE_NET_TO_DD
        ),
        "net_to_marked_dd_at_5_cost": (
            aggregate["net_to_marked_dd_at_5_cost"] >= RESEARCH_MIN_STRESS_NET_TO_DD
        ),
        "best_1pct_trades_removed": aggregate["best_1pct_removed_net"] > 0,
        "best_5_days_removed": aggregate["best_5_days_removed_net"] > 0,
        "daily_block_bootstrap_lcb": bool(
            aggregate["bootstrap_daily_mean_lcb"] is not None
            and aggregate["bootstrap_daily_mean_lcb"] > 0
        ),
        "positive_full_months_at_2_cost": (
            complete and positive_2 >= RESEARCH_MIN_POSITIVE_MONTHS_BASELINE
        ),
        "positive_full_months_at_5_cost": (
            complete and positive_5 >= RESEARCH_MIN_POSITIVE_MONTHS_STRESS
        ),
        "no_two_consecutive_losing_months_at_5_cost": no_consecutive_losses_5,
        "q2_positive_at_5_cost": complete and q2_net_5 > 0,
        "q3_positive_at_5_cost": complete and q3_net_5 > 0,
    }
    diagnostics = {
        "full_month_inventory_complete": complete,
        "positive_full_months_at_2_cost": positive_2,
        "positive_full_months_at_5_cost": positive_5,
        "q2_net_at_5_cost": q2_net_5,
        "q3_net_at_5_cost": q3_net_5,
        "no_two_consecutive_losing_months_at_5_cost": no_consecutive_losses_5,
    }
    return gate, diagnostics


def run_walk_forward(
    pool: pd.DataFrame,
    eligible_dates: Iterable[str],
    configs: Iterable[PrecisionConfig] = CONFIGS,
) -> dict[str, pd.DataFrame | dict]:
    """Run expanding monthly selection, then the frozen next-month policy.

    January and February are burn-in.  March through September are full
    retrospective next-month tests.  October is kept separate because the
    cache ends on October 13.
    """
    frame = validate_pool(pool)
    grid = validate_configs(configs)
    dates = sorted({str(value) for value in eligible_dates if str(value).startswith("2026-")})
    if not dates:
        raise ValueError("walk-forward needs 2026 eligible dates")
    months = WALK_FORWARD_MONTHS + (MONITOR_MONTH,)
    route_cache = build_route_cache(frame, grid)
    plans: list[dict] = []
    searches: list[pd.DataFrame] = []
    trade_frames: list[pd.DataFrame] = []
    monthly_rows: list[dict] = []

    for month in months:
        plan_time = _month_start(month)
        training_pool = _pool_before(frame, plan_time)
        training_dates = [value for value in dates if value < f"{month}-01"]
        if not training_dates:
            raise ValueError(f"no completed training dates for {month}")
        winner, board = select_config(
            training_pool, training_dates, grid, route_cache=route_cache
        )
        board.insert(0, "plan_month", month)
        searches.append(board)

        evaluation_pool = _pool_month(frame, month)
        evaluation_dates = _month_dates(dates, month)
        selected = _cache_slice(
            route_cache[winner.config_id]["trades"], evaluation_dates
        )
        route_audit = _cache_slice(
            route_cache[winner.config_id]["audit"], evaluation_dates
        )
        filtered_evaluation = _cache_slice(
            route_cache[winner.config_id]["filtered"], evaluation_dates
        )
        kind = "partial_monitor" if month == MONITOR_MONTH else "walk_forward_test"
        selected = selected.copy()
        selected.insert(0, "evaluation_kind", kind)
        selected.insert(0, "plan_month", month)
        selected.insert(0, "selected_config", winner.config_id)
        trade_frames.append(selected)
        metrics = performance_metrics(selected, evaluation_dates)
        monthly_rows.append({
            "plan_month": month,
            "evaluation_kind": kind,
            "selected_config": winner.config_id,
            **metrics,
        })
        selected_training = board.loc[board.selected].iloc[0]
        plans.append({
            "plan_month": month,
            "plan_time": plan_time,
            "evaluation_kind": kind,
            "selected_config": winner.config_id,
            "training_start": min(training_dates),
            "training_end": max(training_dates),
            "training_dates": len(training_dates),
            "training_trades": int(selected_training.trades),
            "training_wilson_lcb": selected_training.wilson_lcb,
            "training_wilson_lcb_at_5_cost": (
                selected_training.wilson_lcb_at_5_cost
            ),
            "training_pf_at_5_cost": selected_training.pf_at_5_cost,
            "training_net_to_marked_dd_at_5_cost": (
                selected_training.net_to_marked_dd_at_5_cost
            ),
            "selection_cadence_ok": bool(selected_training.selection_cadence_ok),
            "selection_fallback": bool(selected_training.selection_fallback),
            "evaluation_candidates": len(evaluation_pool),
            "evaluation_filtered_candidates": len(filtered_evaluation),
            "evaluation_route_rows": len(route_audit),
        })

    trades = pd.concat(trade_frames, ignore_index=True) if trade_frames else pd.DataFrame()
    monthly = pd.DataFrame(monthly_rows)
    plans_frame = pd.DataFrame(plans)
    search = pd.concat(searches, ignore_index=True)
    test_trades = trades.loc[trades.evaluation_kind.eq("walk_forward_test")].copy()
    monitor_trades = trades.loc[trades.evaluation_kind.eq("partial_monitor")].copy()
    test_dates = [
        value for value in dates
        if any(value.startswith(month) for month in WALK_FORWARD_MONTHS)
    ]
    monitor_dates = _month_dates(dates, MONITOR_MONTH)
    aggregate = performance_metrics(
        test_trades, test_dates, compute_robustness=True
    )
    monitor = performance_metrics(monitor_trades, monitor_dates)
    full_month = monthly.loc[monthly.evaluation_kind.eq("walk_forward_test")]
    full_month_inventory_complete = (
        full_month.plan_month.tolist() == list(WALK_FORWARD_MONTHS)
    )
    aggregate_gate = {
        "trades_per_day": aggregate["trades_per_day"] >= AGGREGATE_MIN_TRADES_PER_DAY,
        "active_day_pct": aggregate["active_day_pct"] >= AGGREGATE_MIN_ACTIVE_DAY_PCT,
        "minimum_trades": aggregate["trades"] >= AGGREGATE_MIN_TRADES,
    }
    monthly_gate = {
        "full_month_inventory": full_month_inventory_complete,
        "trades_per_day": bool(
            full_month_inventory_complete
            and full_month.trades_per_day.ge(MONTH_MIN_TRADES_PER_DAY).all()
        ),
        "active_day_pct": bool(
            full_month_inventory_complete
            and full_month.active_day_pct.ge(MONTH_MIN_ACTIVE_DAY_PCT).all()
        ),
        "minimum_trades": bool(
            full_month_inventory_complete
            and full_month.trades.ge(MONTH_MIN_TRADES).all()
        ),
    }
    requested_100pct_gate = {
        "observed_100pct_wins": bool(aggregate["observed_100pct_wins"]),
        "aggregate_cadence": all(aggregate_gate.values()),
        "every_full_month_cadence": all(monthly_gate.values()),
    }
    research_acceptance_gate, robustness = research_acceptance_checks(
        aggregate, monthly, aggregate_gate, monthly_gate
    )
    precision_board, precision_frontier = build_precision_cadence_board(
        frame, dates, grid, route_cache=route_cache
    )
    return {
        "plans": plans_frame,
        "search": search,
        "trades": trades,
        "monthly": monthly,
        "aggregate": aggregate,
        "monitor": monitor,
        "aggregate_gate": aggregate_gate,
        "monthly_gate": monthly_gate,
        "requested_100pct_gate": requested_100pct_gate,
        "research_acceptance_gate": research_acceptance_gate,
        "robustness_diagnostics": robustness,
        "precision_board": precision_board,
        "precision_frontier": precision_frontier,
    }

