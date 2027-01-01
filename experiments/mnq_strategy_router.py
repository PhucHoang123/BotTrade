"""Causal single-position router for the retained MNQ scalp families.

The router consumes already-labeled research opportunities, but its decisions
use only columns that were available at each prospective fill.  Outcome columns
are used after routing to account for the selected trade.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FamilyRule:
    horizon_minutes: int
    target_r: float
    context_filter: str


# These are the previously frozen discovery selections.  The router does not
# search for new thresholds after seeing 2025 or 2026 performance.
FAMILY_RULES = {
    "TREND_PULLBACK": FamilyRule(15, 2.0, "volume_at_least_median"),
    "LEVEL_SWEEP": FamilyRule(10, 2.0, "direction=short"),
}

# A liquidity rejection is the most specific situation, followed by an
# established trend pullback.
FAMILY_PRIORITY = (
    "LEVEL_SWEEP",
    "TREND_PULLBACK",
)


def _boolean(values: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(values):
        return values.fillna(False).astype(bool)
    normalized = values.astype(str).str.strip().str.lower()
    if not normalized.isin(("true", "false")).all():
        raise ValueError(f"Invalid boolean values in {values.name}")
    return normalized.eq("true")


def context_mask(rows: pd.DataFrame, name: str) -> pd.Series:
    """Return a causal context mask for one frozen family rule."""
    if name == "all":
        return pd.Series(True, index=rows.index)
    if name == "volume_at_least_median":
        return pd.to_numeric(rows.volume_ratio, errors="coerce").ge(1.0)
    if name == "trend_aligned":
        return _boolean(rows.trend_aligned)
    if name.startswith("direction="):
        return rows.direction.eq(name.split("=", 1)[1])
    if name.startswith("time_bucket="):
        return rows.time_bucket.eq(name.split("=", 1)[1])
    raise ValueError(f"Unknown router context filter: {name}")


def configured_candidates(
    opportunities: pd.DataFrame,
    outcomes: pd.DataFrame,
    families: tuple[str, ...] = FAMILY_PRIORITY,
    rules: dict[str, FamilyRule] | None = None,
) -> pd.DataFrame:
    """Select each family's frozen exit and causal context configuration."""
    rules = FAMILY_RULES if rules is None else rules
    unknown = set(families) - set(rules)
    if unknown:
        raise ValueError(f"Unknown family selection: {sorted(unknown)}")
    if len(families) != len(set(families)):
        raise ValueError("Family selection contains a duplicate")
    required_opportunities = {
        "opportunity_id", "prospective_fill_time", "source_available_at",
        "family", "direction", "volume_ratio", "time_bucket",
        "trend_aligned",
    }
    required_outcomes = {
        "opportunity_id", "horizon_minutes", "target_r", "exit_reason",
        "elapsed_minutes", "net_dollars", "gross_dollars",
        "commission_dollars", "slippage_dollars",
    }
    missing_opportunities = required_opportunities - set(opportunities)
    missing_outcomes = required_outcomes - set(outcomes)
    if missing_opportunities or missing_outcomes:
        raise ValueError(
            "Router input missing columns: "
            f"opportunities={sorted(missing_opportunities)}, "
            f"outcomes={sorted(missing_outcomes)}"
        )
    if opportunities.opportunity_id.duplicated().any():
        raise ValueError("Opportunity IDs must be unique")

    opportunity_times = pd.to_datetime(
        opportunities.prospective_fill_time, utc=True, errors="raise"
    )
    source_times = pd.to_datetime(
        opportunities.source_available_at, utc=True, errors="raise"
    )
    if (source_times > opportunity_times).any():
        raise ValueError("Router opportunity uses future information")

    frames: list[pd.DataFrame] = []
    for family in families:
        rule = rules[family]
        family_opportunities = opportunities.loc[
            opportunities.family.eq(family)
        ].copy()
        family_opportunities = family_opportunities.loc[
            context_mask(family_opportunities, rule.context_filter)
        ]
        family_outcomes = outcomes.loc[
            outcomes.horizon_minutes.eq(rule.horizon_minutes)
            & np.isclose(outcomes.target_r.astype(float), rule.target_r)
        ].copy()
        if family_outcomes.opportunity_id.duplicated().any():
            raise ValueError(f"Duplicate configured outcomes for {family}")
        merged = family_opportunities.merge(
            family_outcomes, on="opportunity_id", how="inner",
            validate="one_to_one",
        )
        merged["router_rule"] = (
            f"{family}:{rule.horizon_minutes}m:{rule.target_r:g}R:"
            f"{rule.context_filter}"
        )
        frames.append(merged)
    if not frames:
        return pd.DataFrame()
    candidates = pd.concat(frames, ignore_index=True)
    candidates["prospective_fill_time"] = pd.to_datetime(
        candidates.prospective_fill_time, utc=True
    )
    candidates["source_available_at"] = pd.to_datetime(
        candidates.source_available_at, utc=True
    )
    candidates["priority"] = candidates.family.map(
        {family: rank for rank, family in enumerate(FAMILY_PRIORITY)}
    )
    if candidates.priority.isna().any():
        raise ValueError("A configured family has no router priority")

    elapsed = pd.to_numeric(candidates.elapsed_minutes, errors="raise").astype(int)
    if (elapsed < 0).any():
        raise ValueError("Elapsed minutes must be nonnegative")
    reasons = candidates.exit_reason.astype(str)
    known_reasons = reasons.isin(("stop", "target", "time"))
    if not known_reasons.all():
        raise ValueError("Unknown exit reason in configured outcome")
    # Stop/target hits occur somewhere inside their minute.  The next bar open
    # is the first known-flat moment.  A time exit fills at its named bar open.
    release_minutes = elapsed + reasons.isin(("stop", "target")).astype(int)
    candidates["position_free_at"] = (
        candidates.prospective_fill_time
        + pd.to_timedelta(release_minutes, unit="m")
    )
    if (candidates.position_free_at < candidates.prospective_fill_time).any():
        raise ValueError("Position release precedes entry")
    return candidates.sort_values(
        ["prospective_fill_time", "priority", "opportunity_id"],
        kind="mergesort",
    ).reset_index(drop=True)


def route_candidates(candidates: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Route candidates into one chronological, non-overlapping position stream."""
    if candidates.empty:
        return candidates.copy(), pd.DataFrame(columns=[
            "opportunity_id", "prospective_fill_time", "family",
            "disposition", "reason", "selected_opportunity_id",
        ])
    required = {
        "opportunity_id", "prospective_fill_time", "position_free_at",
        "family", "priority",
    }
    missing = required - set(candidates)
    if missing:
        raise ValueError(f"Router candidates missing columns: {sorted(missing)}")
    rows: list[pd.Series] = []
    audit: list[dict] = []
    position_free_at: pd.Timestamp | None = None

    for stamp, contenders in candidates.groupby("prospective_fill_time", sort=True):
        contenders = contenders.sort_values(
            ["priority", "opportunity_id"], kind="mergesort"
        )
        if position_free_at is not None and stamp < position_free_at:
            for contender in contenders.to_dict("records"):
                audit.append({
                    "opportunity_id": int(contender["opportunity_id"]),
                    "prospective_fill_time": stamp,
                    "family": contender["family"],
                    "disposition": "suppressed",
                    "reason": "position_busy",
                    "selected_opportunity_id": None,
                })
            continue

        winner = contenders.iloc[0]
        winner_id = int(winner.opportunity_id)
        rows.append(winner)
        position_free_at = pd.Timestamp(winner.position_free_at)
        for _, contender in contenders.iterrows():
            selected = int(contender.opportunity_id) == winner_id
            audit.append({
                "opportunity_id": int(contender.opportunity_id),
                "prospective_fill_time": stamp,
                "family": contender.family,
                "disposition": "selected" if selected else "suppressed",
                "reason": "highest_regime_priority" if selected else "simultaneous_lower_priority",
                "selected_opportunity_id": winner_id,
            })

    trades = pd.DataFrame(rows).reset_index(drop=True)
    if not trades.empty:
        entries = pd.to_datetime(trades.prospective_fill_time, utc=True)
        releases = pd.to_datetime(trades.position_free_at, utc=True)
        if len(trades) > 1 and not (entries.iloc[1:].to_numpy() >= releases.iloc[:-1].to_numpy()).all():
            raise AssertionError("Router emitted overlapping positions")
    return trades, pd.DataFrame(audit)


def route(
    opportunities: pd.DataFrame,
    outcomes: pd.DataFrame,
    families: tuple[str, ...] = FAMILY_PRIORITY,
    rules: dict[str, FamilyRule] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    candidates = configured_candidates(opportunities, outcomes, families, rules)
    trades, audit = route_candidates(candidates)
    return trades, audit, candidates
