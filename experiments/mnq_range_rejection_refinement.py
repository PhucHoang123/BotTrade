"""Retrospective decomposition of the MNQ range-rejection family."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from experiments.mnq_strategy_router import route_candidates
from experiments.run_mnq_strategy_router import trade_metrics


PERIODS = (
    ("discovery_2022_2024", (2022, 2023, 2024)),
    ("retrospective_2025", (2025,)),
    ("diagnostic_2026", (2026,)),
)
HOLDS = (15, 30, 60)
MINIMUM_TOTAL = 240
MINIMUM_PER_DISCOVERY_YEAR = 60

VARIANTS = (
    "all_range_rejections",
    "overnight_all_day",
    "overnight_before_noon",
    "overnight_long_all_day",
    "overnight_long_before_noon",
)
VOLUME_RULES = ("base_volume", "volume>=1")


def variant_mask(rows: pd.DataFrame, variant: str, volume_rule: str) -> pd.Series:
    """Return an interpretable, conjunctive mask for one declared variant."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown range-rejection variant: {variant}")
    if volume_rule not in VOLUME_RULES:
        raise ValueError(f"Unknown volume rule: {volume_rule}")
    mask = pd.Series(True, index=rows.index)
    if variant != "all_range_rejections":
        mask &= rows.setup_type.eq("overnight_sweep")
    if "before_noon" in variant:
        mask &= ~rows.time_bucket.eq("NY late")
    if "long" in variant:
        mask &= rows.direction.eq("long")
    if volume_rule == "volume>=1":
        mask &= rows.volume_ratio.ge(1.0)
    else:
        mask &= rows.volume_ratio.ge(.75)
    return mask


def _configured_candidates(
    opportunities: pd.DataFrame,
    outcomes: pd.DataFrame,
    variant: str,
    volume_rule: str,
    hold: int,
) -> pd.DataFrame:
    opp = opportunities.loc[
        opportunities.family.eq("RANGE_REJECTION")
        & variant_mask(opportunities, variant, volume_rule)
    ].copy()
    out = outcomes.loc[
        outcomes.target_mode.eq("VWAP")
        & outcomes.horizon_minutes.eq(hold)
    ].copy()
    candidates = opp.merge(out, on="opportunity_id", how="inner", validate="one_to_one")
    candidates["priority"] = 0
    candidates["router_rule"] = f"{variant}:{volume_rule}:{hold}m:VWAP"
    elapsed = candidates.elapsed_minutes.astype(int)
    release = elapsed + candidates.exit_reason.isin(("stop", "target")).astype(int)
    candidates["position_free_at"] = (
        pd.to_datetime(candidates.prospective_fill_time, utc=True)
        + pd.to_timedelta(release, unit="m")
    )
    return candidates


def _selection_metrics(trades: pd.DataFrame) -> dict:
    pnl = trades.net_dollars.astype(float)
    wins = pnl.loc[pnl > 0]
    losses = pnl.loc[pnl < 0]
    standard_error = (
        float(pnl.std(ddof=1) / math.sqrt(len(pnl))) if len(pnl) > 1 else None
    )
    return {
        "trades": int(len(trades)),
        "wins": int((pnl > 0).sum()),
        "losses": int((pnl < 0).sum()),
        "win_rate": float((pnl > 0).mean() * 100) if len(pnl) else None,
        "net_pnl": float(pnl.sum()),
        "profit_factor": (
            float(wins.sum() / abs(losses.sum())) if len(losses)
            else (float("inf") if len(wins) else None)
        ),
        "average_trade": float(pnl.mean()) if len(pnl) else None,
        "standard_error": standard_error,
        "lcb_average": (
            float(pnl.mean() - standard_error) if standard_error is not None else None
        ),
    }


def search_variants(
    opportunities: pd.DataFrame,
    outcomes: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], pd.Series]:
    """Search only 2022-2024 and return the frozen retrospective candidate."""
    rows: list[dict] = []
    routed: dict[str, pd.DataFrame] = {}
    for variant in VARIANTS:
        for volume_rule in VOLUME_RULES:
            for hold in HOLDS:
                candidates = _configured_candidates(
                    opportunities, outcomes, variant, volume_rule, hold
                )
                trades, _audit = route_candidates(candidates)
                key = f"{variant}|{volume_rule}|{hold}"
                routed[key] = trades
                years = pd.to_datetime(
                    trades.prospective_fill_time, utc=True
                ).dt.year
                discovery = trades.loc[years.between(2022, 2024)]
                discovery_years = pd.to_datetime(
                    discovery.prospective_fill_time, utc=True
                ).dt.year
                counts = discovery.groupby(discovery_years).size()
                net_by_year = discovery.groupby(discovery_years).net_dollars.sum()
                result = _selection_metrics(discovery)
                rows.append({
                    "variant": variant,
                    "volume_rule": volume_rule,
                    "hold_minutes": hold,
                    "qualified_count": bool(
                        len(discovery) >= MINIMUM_TOTAL
                        and all(
                            int(counts.get(year, 0)) >= MINIMUM_PER_DISCOVERY_YEAR
                            for year in (2022, 2023, 2024)
                        )
                    ),
                    "positive_discovery_years": int(sum(
                        float(net_by_year.get(year, 0)) > 0
                        for year in (2022, 2023, 2024)
                    )),
                    "net_2022": float(net_by_year.get(2022, 0)),
                    "net_2023": float(net_by_year.get(2023, 0)),
                    "net_2024": float(net_by_year.get(2024, 0)),
                    **result,
                })
    search = pd.DataFrame(rows)
    qualified = search.loc[search.qualified_count].copy()
    if qualified.empty:
        raise ValueError("No range-rejection refinement met the declared sample gate")
    qualified["selection_score"] = qualified.lcb_average.fillna(-np.inf)
    qualified = qualified.sort_values(
        ["positive_discovery_years", "selection_score", "trades"],
        ascending=[False, False, False],
        kind="mergesort",
    )
    winner = qualified.iloc[0].copy()
    winner["discovery_gate_pass"] = bool(
        winner.positive_discovery_years >= 2
        and winner.net_pnl > 0
        and winner.profit_factor >= 1.05
        and winner.average_trade >= 1.0
    )
    return search, routed, winner


def evaluate_winner(
    winner: pd.Series,
    routed: dict[str, pd.DataFrame],
    available_days: dict[int, int],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    key = f"{winner.variant}|{winner.volume_rule}|{int(winner.hold_minutes)}"
    trades = routed[key].copy()
    timestamps = pd.to_datetime(trades.prospective_fill_time, utc=True)
    rows = []
    for period, years in PERIODS:
        selected = trades.loc[timestamps.dt.year.isin(years)]
        metrics = trade_metrics(
            selected,
            sum(int(available_days.get(year, 0)) for year in years),
        )
        rows.append({"period": period, **metrics})
    performance = pd.DataFrame(rows)
    local = timestamps.dt.tz_convert("America/New_York")
    trades["year"] = local.dt.year
    trades["month"] = local.dt.tz_localize(None).dt.to_period("M").astype(str)
    direction = trades.groupby(["year", "direction"], as_index=False).agg(
        trades=("net_dollars", "size"),
        net_pnl=("net_dollars", "sum"),
        average_trade=("net_dollars", "mean"),
    )
    monthly = trades.groupby("month", as_index=False).agg(
        trades=("net_dollars", "size"),
        net_pnl=("net_dollars", "sum"),
        average_trade=("net_dollars", "mean"),
    )
    return trades, performance, direction, monthly
