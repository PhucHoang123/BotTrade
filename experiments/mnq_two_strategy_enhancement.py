"""Predeclared causal enhancement search for MNQ trend and sweep setups."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


FAMILIES = ("TREND_PULLBACK", "LEVEL_SWEEP")
HORIZONS = (5, 10, 15, 30)
TARGETS_R = (1.0, 1.25, 1.5, 2.0)

# Small, interpretable candidate sets.  Every condition exists at the signal's
# prospective fill; no future price or outcome is used by a mask.
FILTERS = {
    "TREND_PULLBACK": (
        "volume>=1",
        "volume>=1.25",
        "volume>=1.5",
        "volume>=1&strength>=0.5",
        "volume>=1&strength>=1",
        "volume>=1&volatility>=1",
        "volume>=1&NY early",
        "volume>=1&NY middle",
        "volume>=1&long",
        "volume>=1&short",
    ),
    "LEVEL_SWEEP": (
        "short",
        "first_sweep",
        "first_sweep&short",
        "first_sweep&volume>=1",
        "first_sweep&trend_aligned",
        "first_sweep&short&trend_aligned",
        "short&trend_aligned",
        "short&volume>=1",
        "daily&short",
        "weekly&short",
        "first_sweep&daily",
        "first_sweep&weekly",
    ),
}
MINIMUM_COUNTS = {
    "TREND_PULLBACK": {"total": 600, "per_year": 150},
    "LEVEL_SWEEP": {"total": 180, "per_year": 30},
}


def _boolean(values: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(values):
        return values.fillna(False).astype(bool)
    normalized = values.astype(str).str.strip().str.lower()
    if not normalized.isin(("true", "false")).all():
        raise ValueError(f"Invalid boolean values in {values.name}")
    return normalized.eq("true")


def add_causal_features(opportunities: pd.DataFrame) -> pd.DataFrame:
    """Add the first sweep per NY date, contract, level type and direction."""
    required = {
        "opportunity_id", "prospective_fill_time", "source_available_at",
        "family", "instrument_id", "level_type", "direction",
    }
    missing = required - set(opportunities)
    if missing:
        raise ValueError(f"Enhancement opportunities missing: {sorted(missing)}")
    frame = opportunities.copy()
    frame["prospective_fill_time"] = pd.to_datetime(
        frame.prospective_fill_time, utc=True, errors="raise"
    )
    frame["source_available_at"] = pd.to_datetime(
        frame.source_available_at, utc=True, errors="raise"
    )
    if (frame.source_available_at > frame.prospective_fill_time).any():
        raise ValueError("Enhancement input uses future information")
    frame = frame.sort_values(
        ["prospective_fill_time", "family", "opportunity_id"], kind="mergesort"
    ).reset_index(drop=True)
    local = frame.prospective_fill_time.dt.tz_convert("America/New_York")
    frame["ny_date"] = local.dt.strftime("%Y-%m-%d")
    frame["first_sweep"] = False
    sweep = frame.family.eq("LEVEL_SWEEP")
    sweep_rows = frame.loc[sweep]
    group_columns = ["ny_date", "instrument_id", "level_type", "direction"]
    first = sweep_rows.groupby(group_columns, sort=False, dropna=False).cumcount().eq(0)
    frame.loc[sweep_rows.index, "first_sweep"] = first.to_numpy()
    return frame


def filter_mask(rows: pd.DataFrame, name: str) -> pd.Series:
    mask = pd.Series(True, index=rows.index)
    for token in name.split("&"):
        if token == "volume>=1":
            mask &= pd.to_numeric(rows.volume_ratio, errors="coerce").ge(1.0)
        elif token == "volume>=1.25":
            mask &= pd.to_numeric(rows.volume_ratio, errors="coerce").ge(1.25)
        elif token == "volume>=1.5":
            mask &= pd.to_numeric(rows.volume_ratio, errors="coerce").ge(1.5)
        elif token == "strength>=0.5":
            mask &= pd.to_numeric(rows.five_trend_strength, errors="coerce").ge(.5)
        elif token == "strength>=1":
            mask &= pd.to_numeric(rows.five_trend_strength, errors="coerce").ge(1.0)
        elif token == "volatility>=1":
            mask &= pd.to_numeric(rows.volatility_ratio, errors="coerce").ge(1.0)
        elif token in ("NY early", "NY middle"):
            mask &= rows.time_bucket.eq(token)
        elif token in ("long", "short"):
            mask &= rows.direction.eq(token)
        elif token == "first_sweep":
            mask &= _boolean(rows.first_sweep)
        elif token == "trend_aligned":
            mask &= _boolean(rows.trend_aligned)
        elif token == "daily":
            mask &= rows.level_type.eq("prior_day")
        elif token == "weekly":
            mask &= rows.level_type.eq("prior_week")
        else:
            raise ValueError(f"Unknown enhancement filter token: {token}")
    return mask


def metrics(rows: pd.DataFrame) -> dict:
    if rows.empty:
        return {
            "opportunities": 0, "wins": 0, "losses": 0,
            "win_rate": None, "net_pnl": 0.0, "profit_factor": None,
            "average_outcome": None, "standard_error": None,
            "lcb_average": None,
        }
    pnl = rows.net_dollars.astype(float)
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    standard_error = float(pnl.std(ddof=1) / math.sqrt(len(pnl))) if len(pnl) > 1 else None
    return {
        "opportunities": len(rows),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": float(pnl.gt(0).mean() * 100),
        "net_pnl": float(pnl.sum()),
        "profit_factor": (
            float(wins.sum() / abs(losses.sum())) if len(losses)
            else (float("inf") if len(wins) else None)
        ),
        "average_outcome": float(pnl.mean()),
        "standard_error": standard_error,
        "lcb_average": (
            float(pnl.mean() - standard_error) if standard_error is not None else None
        ),
    }


def merged_grid(opportunities: pd.DataFrame, outcomes: pd.DataFrame) -> pd.DataFrame:
    required = {
        "opportunity_id", "horizon_minutes", "target_r", "net_dollars",
    }
    missing = required - set(outcomes)
    if missing:
        raise ValueError(f"Enhancement outcomes missing: {sorted(missing)}")
    if outcomes.duplicated(["opportunity_id", "horizon_minutes", "target_r"]).any():
        raise ValueError("Duplicate outcome grid cell")
    base = add_causal_features(opportunities)
    base = base.loc[base.family.isin(FAMILIES)].copy()
    merged = base.merge(outcomes, on="opportunity_id", how="inner", validate="one_to_many")
    merged["year"] = merged.prospective_fill_time.dt.year
    return merged


def select_rules(
    opportunities: pd.DataFrame,
    outcomes: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Select one rule per family using 2022-2024 outcomes only."""
    base = merged_grid(opportunities, outcomes)
    discovery = base.loc[base.year.between(2022, 2024)].copy()
    search_rows: list[dict] = []
    selected_rows: list[dict] = []
    for family in FAMILIES:
        family_rows = discovery.loc[discovery.family.eq(family)]
        minimum = MINIMUM_COUNTS[family]
        for horizon in HORIZONS:
            for target_r in TARGETS_R:
                configured = family_rows.loc[
                    family_rows.horizon_minutes.eq(horizon)
                    & np.isclose(family_rows.target_r.astype(float), target_r)
                ]
                for name in FILTERS[family]:
                    chosen = configured.loc[filter_mask(configured, name)]
                    yearly_count = chosen.groupby("year").size()
                    yearly_net = chosen.groupby("year").net_dollars.sum()
                    result = metrics(chosen)
                    positive_years = sum(
                        float(yearly_net.get(year, 0.0)) > 0
                        for year in (2022, 2023, 2024)
                    )
                    qualified = bool(
                        result["opportunities"] >= minimum["total"]
                        and all(
                            int(yearly_count.get(year, 0)) >= minimum["per_year"]
                            for year in (2022, 2023, 2024)
                        )
                    )
                    search_rows.append({
                        "family": family,
                        "horizon_minutes": horizon,
                        "target_r": target_r,
                        "filter": name,
                        "qualified_count": qualified,
                        "positive_discovery_years": positive_years,
                        **result,
                    })
        family_search = pd.DataFrame(search_rows).loc[
            lambda frame: frame.family.eq(family) & frame.qualified_count
        ].copy()
        if family_search.empty:
            raise ValueError(f"No count-qualified enhancement for {family}")
        family_search["selection_score"] = family_search.lcb_average.fillna(-np.inf)
        family_search = family_search.sort_values(
            ["positive_discovery_years", "selection_score", "opportunities"],
            ascending=[False, False, False], kind="mergesort",
        )
        winner = family_search.iloc[0].to_dict()
        winner["discovery_selection_pass"] = bool(
            winner["positive_discovery_years"] >= 2
            and winner["net_pnl"] > 0
            and (winner["profit_factor"] or 0) > 1.0
        )
        selected_rows.append(winner)
    return pd.DataFrame(selected_rows), pd.DataFrame(search_rows), base


def filtered_opportunities(
    featured_opportunities: pd.DataFrame,
    selected: pd.DataFrame,
) -> pd.DataFrame:
    frames = []
    for rule in selected.to_dict("records"):
        rows = featured_opportunities.loc[
            featured_opportunities.family.eq(rule["family"])
        ].copy()
        frames.append(rows.loc[filter_mask(rows, str(rule["filter"]))])
    result = pd.concat(frames, ignore_index=True)
    return result.sort_values(
        ["prospective_fill_time", "family", "opportunity_id"], kind="mergesort"
    ).reset_index(drop=True)


def evaluate_rules(base: pd.DataFrame, selected: pd.DataFrame) -> pd.DataFrame:
    rows = []
    periods = (
        ("discovery_2022_2024", (2022, 2023, 2024)),
        ("retrospective_2025", (2025,)),
        ("diagnostic_2026", (2026,)),
    )
    for rule in selected.to_dict("records"):
        configured = base.loc[
            base.family.eq(rule["family"])
            & base.horizon_minutes.eq(int(rule["horizon_minutes"]))
            & np.isclose(base.target_r.astype(float), float(rule["target_r"]))
        ]
        configured = configured.loc[filter_mask(configured, str(rule["filter"]))]
        for period, years in periods:
            chosen = configured.loc[configured.year.isin(years)]
            stamp = chosen.prospective_fill_time.dt.tz_convert("America/New_York")
            month = stamp.dt.tz_localize(None).dt.to_period("M")
            result = metrics(chosen)
            rows.append({
                "family": rule["family"], "period": period,
                "horizon_minutes": int(rule["horizon_minutes"]),
                "target_r": float(rule["target_r"]), "filter": rule["filter"],
                "positive_months": int(
                    (chosen.net_dollars.groupby(month).sum() > 0).sum()
                ) if not chosen.empty else 0,
                "total_months": int(month.nunique()) if not chosen.empty else 0,
                **result,
            })
    return pd.DataFrame(rows)
