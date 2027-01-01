"""No-time-limit first-hit exits for the frozen MGC scalp opportunities.

Positions close only when their initial stop or fixed-R target is observed.
Unresolved positions are censored at a missing minute, ineligible bar, contract
change, or dataset end because the continuous cache cannot prove which level
would have traded first beyond that boundary.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from experiments.scalp_opportunity_study import (
    FAMILIES,
    FILTERS,
    POINT_VALUE,
    TARGETS_R,
    _validate,
    filter_mask,
    metrics,
    tick,
)


def _resolved_row(record: dict, *, target_r: float, entry: float, stop: float,
                  target: float, reference: float, side: int, reason: str,
                  elapsed: int, commission: float, slippage: float) -> dict:
    exit_fill = tick(reference - side * slippage, up=side < 0)
    gross = (exit_fill - entry) * side * POINT_VALUE
    risk = (entry - stop) * side
    return {
        "opportunity_id": int(record["opportunity_id"]),
        "target_r": float(target_r), "exit_reason": reason,
        "elapsed_minutes": int(elapsed), "entry_price": entry,
        "stop_price": stop, "target_price": target,
        "initial_r_points": risk, "exit_reference": reference,
        "exit_price": exit_fill, "gross_dollars": round(gross, 8),
        "commission_dollars": 2 * commission,
        "slippage_dollars": 2 * slippage * POINT_VALUE,
        "net_dollars": round(gross - 2 * commission, 8),
        "r_multiple": (gross - 2 * commission) / (risk * POINT_VALUE),
    }


def label_first_hit(minute: pd.DataFrame, opportunities: pd.DataFrame, *,
                    commission: float = 1.0, slippage: float = .1,
                    targets_r: tuple[float, ...] = TARGETS_R) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return resolved SL/TP outcomes and an explicit censor audit."""
    frame = _validate(minute, "execution minute", volume=True)
    if commission < 0 or slippage < 0:
        raise ValueError("Costs must be nonnegative")
    if not targets_r or any(not math.isfinite(r) or r <= 0 for r in targets_r):
        raise ValueError("Positive finite targets are required")
    fill_index = pd.DatetimeIndex(
        pd.to_datetime(opportunities.prospective_fill_time, utc=True)
    ).as_unit("ns")
    locations = frame.index.get_indexer(fill_index)
    ns = frame.index.asi8
    ids = frame.instrument_id.to_numpy(dtype=np.int64)
    eligible = frame.eligible.fillna(False).to_numpy(dtype=bool)
    outcomes: list[dict] = []
    audit: list[dict] = []

    def censor(record: dict, unresolved: dict[float, float], reason: str,
               elapsed: int | None = None) -> None:
        for target_r in unresolved:
            audit.append({
                "opportunity_id": int(record["opportunity_id"]),
                "target_r": float(target_r), "resolved": False,
                "censor_reason": reason, "elapsed_minutes": elapsed,
            })

    for record, location in zip(opportunities.to_dict("records"), locations):
        if location < 0:
            censor(record, {r: 0.0 for r in targets_r}, "missing_entry_minute")
            continue
        side = int(record["side"])
        if (
            not eligible[location]
            or ids[location] != int(record["instrument_id"])
        ):
            censor(record, {r: 0.0 for r in targets_r}, "invalid_entry_minute")
            continue
        reference = float(frame.open.iloc[location])
        entry = tick(reference + side * slippage, up=side > 0)
        stop = tick(float(record["stop"]), up=side < 0)
        risk = (entry - stop) * side
        if not math.isfinite(risk) or risk <= 0 or risk > 3 * float(record["frozen_atr"]):
            censor(record, {r: 0.0 for r in targets_r}, "invalid_fill_adjusted_stop")
            continue
        unresolved = {
            float(target_r): tick(entry + side * float(target_r) * risk, up=side < 0)
            for target_r in targets_r
        }
        previous = None
        for i in range(location, len(frame)):
            elapsed = int((ns[i] - ns[location]) // 60_000_000_000)
            if previous is not None:
                if ns[i] - ns[previous] != 60_000_000_000:
                    censor(record, unresolved, "missing_minute_while_unresolved", elapsed)
                    unresolved.clear()
                    break
                if ids[i] != ids[previous]:
                    censor(record, unresolved, "contract_change_while_unresolved", elapsed)
                    unresolved.clear()
                    break
            if not eligible[i]:
                censor(record, unresolved, "ineligible_bar_while_unresolved", elapsed)
                unresolved.clear()
                break
            row = frame.iloc[i]
            o, high, low = float(row.open), float(row.high), float(row.low)
            stop_hit = low <= stop if side == 1 else high >= stop
            if stop_hit:
                stop_reference = min(o, stop) if side == 1 else max(o, stop)
                for target_r, target in list(unresolved.items()):
                    outcomes.append(_resolved_row(
                        record, target_r=target_r, entry=entry, stop=stop,
                        target=target, reference=stop_reference, side=side,
                        reason="stop", elapsed=elapsed, commission=commission,
                        slippage=slippage,
                    ))
                    audit.append({
                        "opportunity_id": int(record["opportunity_id"]),
                        "target_r": target_r, "resolved": True,
                        "censor_reason": "", "elapsed_minutes": elapsed,
                    })
                unresolved.clear()
                break
            for target_r, target in list(unresolved.items()):
                target_hit = high >= target if side == 1 else low <= target
                if target_hit:
                    outcomes.append(_resolved_row(
                        record, target_r=target_r, entry=entry, stop=stop,
                        target=target, reference=target, side=side,
                        reason="target", elapsed=elapsed, commission=commission,
                        slippage=slippage,
                    ))
                    audit.append({
                        "opportunity_id": int(record["opportunity_id"]),
                        "target_r": target_r, "resolved": True,
                        "censor_reason": "", "elapsed_minutes": elapsed,
                    })
                    del unresolved[target_r]
            if not unresolved:
                break
            previous = i
        if unresolved:
            elapsed = int((ns[-1] - ns[location]) // 60_000_000_000)
            censor(record, unresolved, "dataset_end_while_unresolved", elapsed)
    return pd.DataFrame(outcomes), pd.DataFrame(audit)


def _with_periods(opportunities: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    result = opportunities.merge(frame, on="opportunity_id", how="inner")
    stamp = pd.to_datetime(result.prospective_fill_time, utc=True)
    result["year"] = stamp.dt.year
    result["quarter"] = stamp.dt.tz_localize(None).dt.to_period("Q").astype(str)
    return result


def _metric_with_duration(rows: pd.DataFrame) -> dict:
    result = metrics(rows)
    result.update({
        "average_hold_minutes": (
            float(rows.elapsed_minutes.mean()) if not rows.empty else None
        ),
        "median_hold_minutes": (
            float(rows.elapsed_minutes.median()) if not rows.empty else None
        ),
        "maximum_hold_minutes": (
            int(rows.elapsed_minutes.max()) if not rows.empty else None
        ),
    })
    return result


def select_first_hit_rules(opportunities: pd.DataFrame, outcomes: pd.DataFrame,
                           audit: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select one target and one simple condition per family on 2022-2024."""
    resolved = _with_periods(opportunities, outcomes)
    audited = _with_periods(opportunities, audit)
    resolved = resolved.loc[resolved.year.between(2022, 2024)]
    audited = audited.loc[audited.year.between(2022, 2024)]
    search_rows: list[dict] = []
    selected: list[dict] = []
    for family in FAMILIES:
        for target_r in TARGETS_R:
            resolved_config = resolved.loc[
                resolved.family.eq(family) & resolved.target_r.eq(target_r)
            ]
            audit_config = audited.loc[
                audited.family.eq(family) & audited.target_r.eq(target_r)
            ]
            for filter_name in FILTERS:
                chosen = resolved_config.loc[filter_mask(resolved_config, filter_name)]
                denominator = audit_config.loc[filter_mask(audit_config, filter_name)]
                result = _metric_with_duration(chosen)
                resolution_rate = len(chosen) / len(denominator) if len(denominator) else 0.0
                yearly_counts = chosen.groupby("year").size()
                yearly_net = chosen.groupby("year").net_dollars.sum()
                positive_years = sum(float(yearly_net.get(y, 0.0)) > 0 for y in (2022, 2023, 2024))
                qualified = (
                    result["opportunities"] >= 300 and resolution_rate >= .90
                    and all(int(yearly_counts.get(y, 0)) >= 60 for y in (2022, 2023, 2024))
                )
                search_rows.append({
                    "family": family, "target_r": target_r,
                    "filter": filter_name, "total_opportunities": len(denominator),
                    "resolution_rate": resolution_rate, "qualified_count": qualified,
                    "positive_discovery_years": positive_years, **result,
                })
        search = pd.DataFrame(search_rows)
        candidates = search.loc[search.family.eq(family) & search.qualified_count].copy()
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


def evaluate_first_hit_selected(opportunities: pd.DataFrame, outcomes: pd.DataFrame,
                                audit: pd.DataFrame, selected: pd.DataFrame) -> pd.DataFrame:
    resolved = _with_periods(opportunities, outcomes)
    audited = _with_periods(opportunities, audit)
    rows = []
    for rule in selected.to_dict("records"):
        resolved_config = resolved.loc[
            resolved.family.eq(rule["family"])
            & resolved.target_r.eq(float(rule["target_r"]))
        ]
        resolved_config = resolved_config.loc[
            filter_mask(resolved_config, str(rule["filter"]))
        ]
        audit_config = audited.loc[
            audited.family.eq(rule["family"])
            & audited.target_r.eq(float(rule["target_r"]))
        ]
        audit_config = audit_config.loc[filter_mask(audit_config, str(rule["filter"]))]
        for period, years in (
            ("discovery_2022_2024", (2022, 2023, 2024)),
            ("validation_2025", (2025,)),
            ("diagnostic_2026", (2026,)),
        ):
            chosen = resolved_config.loc[resolved_config.year.isin(years)]
            denominator = audit_config.loc[audit_config.year.isin(years)]
            result = _metric_with_duration(chosen)
            positive_quarters = int(
                (chosen.groupby("quarter").net_dollars.sum() > 0).sum()
            ) if not chosen.empty else 0
            rows.append({
                "family": rule["family"], "period": period,
                "target_r": float(rule["target_r"]), "filter": rule["filter"],
                "total_opportunities": len(denominator),
                "resolution_rate": len(chosen) / len(denominator) if len(denominator) else 0.0,
                "positive_quarters": positive_quarters,
                "total_quarters": int(chosen.quarter.nunique()) if not chosen.empty else 0,
                **result,
            })
    result = pd.DataFrame(rows)
    validation = result.period.eq("validation_2025")
    result["passes_validation_gate"] = False
    result.loc[validation, "passes_validation_gate"] = (
        result.loc[validation, "opportunities"].ge(150)
        & result.loc[validation, "resolution_rate"].ge(.90)
        & result.loc[validation, "net_pnl"].gt(0)
        & result.loc[validation, "profit_factor"].fillna(0).ge(1.15)
        & result.loc[validation, "average_outcome"].fillna(-np.inf).ge(2.0)
        & result.loc[validation, "positive_quarters"].ge(3)
    )
    return result
