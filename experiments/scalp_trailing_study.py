"""Causal trailing-stop policies for frozen first-hit MGC scalp opportunities."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from experiments.scalp_first_hit_study import _resolved_row
from experiments.scalp_opportunity_study import (
    FAMILIES,
    POINT_VALUE,
    _validate,
    filter_mask,
    metrics,
    tick,
)


POLICIES = {
    "FIXED": {"trigger_r": None, "lock_r": None},
    "BE_AT_0_50R": {"trigger_r": .50, "lock_r": 0.0},
    "BE_AT_0_75R": {"trigger_r": .75, "lock_r": 0.0},
    "BE_AT_1_00R": {"trigger_r": 1.00, "lock_r": 0.0},
    "LOCK_0_25R_AT_0_75R": {"trigger_r": .75, "lock_r": .25},
    "LOCK_0_50R_AT_1_00R": {"trigger_r": 1.00, "lock_r": .50},
}


def build_selected_candidates(opportunities: pd.DataFrame,
                              selected_rules: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for rule in selected_rules.to_dict("records"):
        rows = opportunities.loc[opportunities.family.eq(rule["family"])].copy()
        rows = rows.loc[filter_mask(rows, str(rule["filter"]))]
        rows["target_r"] = float(rule["target_r"])
        rows["selected_filter"] = str(rule["filter"])
        parts.append(rows)
    result = pd.concat(parts, ignore_index=True)
    return result.sort_values(
        ["prospective_fill_time", "family"], kind="mergesort"
    ).reset_index(drop=True)


def _close_row(record: dict, *, policy: str, entry: float, initial_stop: float,
               final_stop: float, target: float, reference: float, side: int,
               reason: str, elapsed: int, trail_activated: bool,
               commission: float, slippage: float) -> dict:
    row = _resolved_row(
        record, target_r=float(record["target_r"]), entry=entry,
        stop=initial_stop, target=target, reference=reference, side=side,
        reason=reason, elapsed=elapsed, commission=commission,
        slippage=slippage,
    )
    row.update({
        "policy": policy, "initial_stop": initial_stop,
        "final_stop": final_stop, "trail_activated": trail_activated,
    })
    return row


def run_trailing_paths(minute: pd.DataFrame, candidates: pd.DataFrame, *,
                       commission: float = 1.0, slippage: float = .1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run every frozen trailing policy; updates activate on the next minute."""
    frame = _validate(minute, "execution minute", volume=True)
    fill_index = pd.DatetimeIndex(
        pd.to_datetime(candidates.prospective_fill_time, utc=True)
    ).as_unit("ns")
    locations = frame.index.get_indexer(fill_index)
    ns = frame.index.asi8
    ids = frame.instrument_id.to_numpy(dtype=np.int64)
    eligible = frame.eligible.fillna(False).to_numpy(dtype=bool)
    outcomes: list[dict] = []
    audit: list[dict] = []

    for record, location in zip(candidates.to_dict("records"), locations):
        for policy, settings in POLICIES.items():
            base_audit = {
                "opportunity_id": int(record["opportunity_id"]), "policy": policy,
            }
            if location < 0:
                audit.append({**base_audit, "resolved": False,
                              "censor_reason": "missing_entry_minute"})
                continue
            side = int(record["side"])
            if not eligible[location] or ids[location] != int(record["instrument_id"]):
                audit.append({**base_audit, "resolved": False,
                              "censor_reason": "invalid_entry_minute"})
                continue
            entry_reference = float(frame.open.iloc[location])
            entry = tick(entry_reference + side * slippage, up=side > 0)
            initial_stop = tick(float(record["stop"]), up=side < 0)
            risk = (entry - initial_stop) * side
            if not math.isfinite(risk) or risk <= 0 or risk > 3 * float(record["frozen_atr"]):
                audit.append({**base_audit, "resolved": False,
                              "censor_reason": "invalid_fill_adjusted_stop"})
                continue
            target = tick(
                entry + side * float(record["target_r"]) * risk,
                up=side < 0,
            )
            active_stop = initial_stop
            activated = False
            previous = None
            resolved = False

            for i in range(location, len(frame)):
                elapsed = int((ns[i] - ns[location]) // 60_000_000_000)
                if previous is not None:
                    if ns[i] - ns[previous] != 60_000_000_000:
                        audit.append({**base_audit, "resolved": False,
                                      "censor_reason": "missing_minute_while_unresolved",
                                      "elapsed_minutes": elapsed})
                        break
                    if ids[i] != ids[previous]:
                        audit.append({**base_audit, "resolved": False,
                                      "censor_reason": "contract_change_while_unresolved",
                                      "elapsed_minutes": elapsed})
                        break
                if not eligible[i]:
                    audit.append({**base_audit, "resolved": False,
                                  "censor_reason": "ineligible_bar_while_unresolved",
                                  "elapsed_minutes": elapsed})
                    break
                row = frame.iloc[i]
                o, high, low = float(row.open), float(row.high), float(row.low)
                stop_hit = low <= active_stop if side == 1 else high >= active_stop
                target_hit = high >= target if side == 1 else low <= target
                if stop_hit:
                    reference = min(o, active_stop) if side == 1 else max(o, active_stop)
                    outcomes.append(_close_row(
                        record, policy=policy, entry=entry,
                        initial_stop=initial_stop, final_stop=active_stop,
                        target=target, reference=reference, side=side,
                        reason="trailing_stop" if activated else "stop",
                        elapsed=elapsed, trail_activated=activated,
                        commission=commission, slippage=slippage,
                    ))
                    audit.append({**base_audit, "resolved": True,
                                  "censor_reason": "", "elapsed_minutes": elapsed})
                    resolved = True
                    break
                if target_hit:
                    outcomes.append(_close_row(
                        record, policy=policy, entry=entry,
                        initial_stop=initial_stop, final_stop=active_stop,
                        target=target, reference=target, side=side,
                        reason="target", elapsed=elapsed,
                        trail_activated=activated, commission=commission,
                        slippage=slippage,
                    ))
                    audit.append({**base_audit, "resolved": True,
                                  "censor_reason": "", "elapsed_minutes": elapsed})
                    resolved = True
                    break
                trigger_r = settings["trigger_r"]
                if trigger_r is not None and not activated:
                    favorable = high - entry if side == 1 else entry - low
                    if favorable + 1e-9 >= float(trigger_r) * risk:
                        lock_r = float(settings["lock_r"])
                        proposed = tick(entry + side * lock_r * risk, up=side < 0)
                        if (proposed - active_stop) * side > 1e-9:
                            active_stop = proposed
                            activated = True
                previous = i
            else:
                elapsed = int((ns[-1] - ns[location]) // 60_000_000_000)
                audit.append({**base_audit, "resolved": False,
                              "censor_reason": "dataset_end_while_unresolved",
                              "elapsed_minutes": elapsed})
            if resolved:
                continue
    return pd.DataFrame(outcomes), pd.DataFrame(audit)


def _merge_periods(candidates: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    merged = candidates.merge(rows, on="opportunity_id", how="inner")
    stamp = pd.to_datetime(merged.prospective_fill_time, utc=True)
    merged["year"] = stamp.dt.year
    merged["quarter"] = stamp.dt.tz_localize(None).dt.to_period("Q").astype(str)
    return merged


def _metrics(rows: pd.DataFrame) -> dict:
    result = metrics(rows)
    result.update({
        "average_hold_minutes": float(rows.elapsed_minutes.mean()) if len(rows) else None,
        "median_hold_minutes": float(rows.elapsed_minutes.median()) if len(rows) else None,
        "trail_activation_rate": float(rows.trail_activated.mean() * 100) if len(rows) else None,
        "trailing_stop_rate": float(rows.exit_reason.eq("trailing_stop").mean() * 100) if len(rows) else None,
    })
    return result


def select_trailing_policies(candidates: pd.DataFrame, outcomes: pd.DataFrame,
                             audit: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    resolved = _merge_periods(candidates, outcomes)
    audited = _merge_periods(candidates, audit)
    resolved = resolved.loc[resolved.year.between(2022, 2024)]
    audited = audited.loc[audited.year.between(2022, 2024)]
    search_rows, selected = [], []
    for family in FAMILIES:
        for policy in POLICIES:
            chosen = resolved.loc[resolved.family.eq(family) & resolved.policy.eq(policy)]
            denominator = audited.loc[audited.family.eq(family) & audited.policy.eq(policy)]
            result = _metrics(chosen)
            resolution = len(chosen) / len(denominator) if len(denominator) else 0.0
            yearly_counts = chosen.groupby("year").size()
            yearly_net = chosen.groupby("year").net_dollars.sum()
            positive_years = sum(float(yearly_net.get(y, 0.0)) > 0 for y in (2022, 2023, 2024))
            qualified = (
                result["opportunities"] >= 300 and resolution >= .90
                and all(int(yearly_counts.get(y, 0)) >= 60 for y in (2022, 2023, 2024))
            )
            search_rows.append({
                "family": family, "policy": policy,
                "total_opportunities": len(denominator), "resolution_rate": resolution,
                "qualified_count": qualified, "positive_discovery_years": positive_years,
                **result,
            })
        search = pd.DataFrame(search_rows)
        choices = search.loc[search.family.eq(family) & search.qualified_count].copy()
        if choices.empty:
            choices = search.loc[search.family.eq(family)].copy()
        choices["selection_score"] = choices.lcb_average.fillna(-np.inf)
        choices = choices.sort_values(
            ["positive_discovery_years", "selection_score", "opportunities"],
            ascending=[False, False, False], kind="mergesort",
        )
        winner = choices.iloc[0].to_dict()
        winner["discovery_selection_pass"] = bool(
            winner["qualified_count"] and winner["positive_discovery_years"] >= 2
            and winner["net_pnl"] > 0 and winner["profit_factor"] is not None
            and winner["profit_factor"] > 1.0
        )
        selected.append(winner)
    return pd.DataFrame(selected), pd.DataFrame(search_rows)


def evaluate_selected_trails(candidates: pd.DataFrame, outcomes: pd.DataFrame,
                             audit: pd.DataFrame, selected: pd.DataFrame) -> pd.DataFrame:
    resolved = _merge_periods(candidates, outcomes)
    audited = _merge_periods(candidates, audit)
    rows = []
    for rule in selected.to_dict("records"):
        selected_outcomes = resolved.loc[
            resolved.family.eq(rule["family"]) & resolved.policy.eq(rule["policy"])
        ]
        selected_audit = audited.loc[
            audited.family.eq(rule["family"]) & audited.policy.eq(rule["policy"])
        ]
        for period, years in (
            ("discovery_2022_2024", (2022, 2023, 2024)),
            ("validation_2025", (2025,)),
            ("diagnostic_2026", (2026,)),
        ):
            chosen = selected_outcomes.loc[selected_outcomes.year.isin(years)]
            denominator = selected_audit.loc[selected_audit.year.isin(years)]
            result = _metrics(chosen)
            rows.append({
                "family": rule["family"], "policy": rule["policy"], "period": period,
                "total_opportunities": len(denominator),
                "resolution_rate": len(chosen) / len(denominator) if len(denominator) else 0.0,
                "positive_quarters": int((chosen.groupby("quarter").net_dollars.sum() > 0).sum()) if len(chosen) else 0,
                "total_quarters": int(chosen.quarter.nunique()) if len(chosen) else 0,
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


def compare_all_policies(candidates: pd.DataFrame, outcomes: pd.DataFrame,
                         audit: pd.DataFrame) -> pd.DataFrame:
    resolved = _merge_periods(candidates, outcomes)
    audited = _merge_periods(candidates, audit)
    rows = []
    for family in FAMILIES:
        for policy in POLICIES:
            for period, years in (
                ("discovery_2022_2024", (2022, 2023, 2024)),
                ("validation_2025", (2025,)),
                ("diagnostic_2026", (2026,)),
            ):
                chosen = resolved.loc[
                    resolved.family.eq(family) & resolved.policy.eq(policy)
                    & resolved.year.isin(years)
                ]
                denominator = audited.loc[
                    audited.family.eq(family) & audited.policy.eq(policy)
                    & audited.year.isin(years)
                ]
                rows.append({
                    "family": family, "policy": policy, "period": period,
                    "total_opportunities": len(denominator),
                    "resolution_rate": len(chosen) / len(denominator) if len(denominator) else 0.0,
                    **_metrics(chosen),
                })
    return pd.DataFrame(rows)
