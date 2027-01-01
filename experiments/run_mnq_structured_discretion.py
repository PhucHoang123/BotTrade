"""Run the frozen structured-discretion overlay on the MNQ precision candidate.

The experiment is retrospective.  It rebuilds the precision-frontier pool and
monthly plans from cached data, proves that the unchanged baseline reconciles
to the canonical artifact, and only then applies the predeclared causal score.
It never contacts a provider or broker.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time
from typing import Iterable

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from experiments.mnq_precision_frontier import (
    CONFIG_BY_ID,
    MONITOR_MONTH,
    WALK_FORWARD_MONTHS,
    performance_metrics,
)
from experiments.mnq_structured_discretion import (
    PROTOCOL,
    PROTOCOL_ID,
    attach_discretion_context,
    route_selected_month,
)
from experiments.run_mnq_precision_frontier import (
    build_candidate_pool,
    declared_input_paths as precision_input_paths,
    executed_source_paths as precision_source_paths,
    run_walk_forward,
)
from experiments.run_mnq_scalp_walkforward import _latest_prepared, load_mnq_market


CANONICAL_ARTIFACT = Path("outputs/mnq-precision-frontier-20261021-04")
DEFAULT_OUTPUT = PROJECT / "outputs" / "mnq-structured-discretion-20261021-01"
NEW_YORK = "America/New_York"

MIN_TRADES = 150
MIN_TRADES_PER_DAY = 1.0
MIN_ACTIVE_DAY_PCT = 70.0
MIN_MONTH_TRADES_PER_DAY = 0.75
MIN_WIN_RATE = 60.0
MIN_WILSON_LCB = 0.55
MIN_PF_2 = 1.30
MIN_PF_3 = 1.20
MIN_PF_5 = 1.10
MIN_AVERAGE_TRADE = 4.0
MIN_NET_TO_DD_2 = 2.0
MIN_NET_TO_DD_5 = 1.0
MIN_POSITIVE_MONTHS_2 = 6
MIN_POSITIVE_MONTHS_5 = 5

FROZEN_GATES = {
    "minimum_trades": MIN_TRADES,
    "minimum_trades_per_eligible_day": MIN_TRADES_PER_DAY,
    "minimum_active_day_pct": MIN_ACTIVE_DAY_PCT,
    "minimum_each_full_month_trades_per_day": MIN_MONTH_TRADES_PER_DAY,
    "minimum_win_rate_at_2_cost_pct": MIN_WIN_RATE,
    "minimum_one_sided_95pct_wilson_lcb_at_2_cost": MIN_WILSON_LCB,
    "minimum_profit_factor_at_2_cost": MIN_PF_2,
    "minimum_profit_factor_at_3_cost": MIN_PF_3,
    "minimum_profit_factor_at_5_cost": MIN_PF_5,
    "minimum_average_trade_at_2_cost": MIN_AVERAGE_TRADE,
    "minimum_net_to_marked_drawdown_at_2_cost": MIN_NET_TO_DD_2,
    "minimum_net_to_marked_drawdown_at_5_cost": MIN_NET_TO_DD_5,
    "minimum_positive_full_months_at_2_cost": MIN_POSITIVE_MONTHS_2,
    "minimum_positive_full_months_at_5_cost": MIN_POSITIVE_MONTHS_5,
    "positive_net_required_at_costs": [2.0, 3.0, 5.0],
    "positive_quarters_required_at_5_cost": ["2026-Q2", "2026-Q3"],
    "positive_after_best_1pct_trades_removed": True,
    "positive_after_best_5_days_removed": True,
    "positive_five_session_block_bootstrap_lcb": True,
    "october_partial_monitor_is_gated": False,
}

ECONOMIC_COLUMNS = (
    "side", "quantity", "entry_price", "exit_price",
    "gross_before_costs", "commission_dollars", "slippage_dollars",
    "modeled_costs", "net_dollars",
)
TEXT_COLUMNS = ("sleeve", "direction", "exit_reason")
TIMESTAMP_COLUMNS = ("entry_time", "exit_time", "decision_available_at")


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def hash_inventory(paths: dict[str, Path]) -> dict[str, dict]:
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"hash inventory missing files: {missing}")
    return {
        name: {
            "file": str(path.resolve()),
            "sha256": digest(path),
            "bytes": path.stat().st_size,
        }
        for name, path in paths.items()
    }


def verify_inventory_unchanged(
    paths: dict[str, Path], before: dict[str, dict], *, label: str
) -> None:
    after = hash_inventory(paths)
    changed = [
        name for name, record in before.items()
        if name not in after
        or record["sha256"] != after[name]["sha256"]
        or record["bytes"] != after[name]["bytes"]
    ]
    if changed:
        raise RuntimeError(f"{label} changed during computation: {changed}")


def declared_input_paths(
    project: Path,
    prepared: Path,
    canonical: Path,
) -> dict[str, Path]:
    paths = dict(precision_input_paths(project, prepared))
    for name in (
        "audit.json", "candidates.csv", "monthly_plans.csv",
        "walk_forward_trades.csv", "summary_performance.csv",
        "results.json", "source_hashes.json",
    ):
        paths[f"canonical_{name.replace('.', '_')}"] = canonical / name
    return paths


def executed_source_paths(project: Path) -> dict[str, Path]:
    paths = dict(precision_source_paths(project))
    additions = {
        "mnq_structured_discretion.py": (
            project / "experiments" / "mnq_structured_discretion.py"
        ),
        "run_mnq_structured_discretion.py": (
            project / "experiments" / "run_mnq_structured_discretion.py"
        ),
        "test_mnq_structured_discretion.py": (
            project / "experiments" / "test_mnq_structured_discretion.py"
        ),
        "test_run_mnq_structured_discretion.py": (
            project / "experiments" / "test_run_mnq_structured_discretion.py"
        ),
    }
    overlap = set(paths) & set(additions)
    if overlap:
        raise ValueError(f"duplicate source inventory names: {sorted(overlap)}")
    paths.update(additions)
    return paths


def _clean(value):
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if isinstance(value, (pd.Timestamp, pd.Timedelta, Path)):
        return str(value)
    if hasattr(value, "item"):
        return _clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _parse_offsets(value) -> tuple[float, ...]:
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, (list, tuple, np.ndarray)):
        raise ValueError("marked_offsets must be a JSON array or sequence")
    return tuple(float(item) for item in value)


def _compare_economics(
    rebuilt: pd.DataFrame,
    canonical: pd.DataFrame,
    *,
    label: str,
) -> list[dict]:
    checks: list[dict] = []

    def check(name: str, passed: bool, detail) -> None:
        checks.append({
            "name": f"{label}_{name}",
            "passed": bool(passed),
            "detail": str(detail),
        })

    required = {
        "candidate_id", "marked_offsets", *ECONOMIC_COLUMNS, *TEXT_COLUMNS,
        *TIMESTAMP_COLUMNS,
    }
    missing_rebuilt = sorted(required - set(rebuilt.columns))
    missing_canonical = sorted(required - set(canonical.columns))
    check("required_columns", not missing_rebuilt and not missing_canonical,
          {"rebuilt": missing_rebuilt, "canonical": missing_canonical})
    if missing_rebuilt or missing_canonical:
        return checks

    left = rebuilt.sort_values("candidate_id", kind="mergesort").reset_index(drop=True)
    right = canonical.sort_values("candidate_id", kind="mergesort").reset_index(drop=True)
    left_ids = left.candidate_id.astype(str).tolist()
    right_ids = right.candidate_id.astype(str).tolist()
    ids_equal = left_ids == right_ids
    missing_ids = sorted(set(right_ids) - set(left_ids))[:10]
    extra_ids = sorted(set(left_ids) - set(right_ids))[:10]
    check("candidate_ids_exact", ids_equal, {
        "rebuilt_count": len(left_ids), "canonical_count": len(right_ids),
        "missing_first_10": missing_ids, "extra_first_10": extra_ids,
    })
    if not ids_equal:
        return checks

    numeric_equal = True
    numeric_mismatches: list[str] = []
    for column in ECONOMIC_COLUMNS:
        actual = pd.to_numeric(left[column], errors="coerce").to_numpy(float)
        expected = pd.to_numeric(right[column], errors="coerce").to_numpy(float)
        if not np.allclose(actual, expected, rtol=0.0, atol=1e-9, equal_nan=True):
            numeric_equal = False
            numeric_mismatches.append(column)
    check("economics_exact", numeric_equal, numeric_mismatches or "all numeric fields")

    text_mismatches = [
        column for column in TEXT_COLUMNS
        if left[column].fillna("").astype(str).tolist()
        != right[column].fillna("").astype(str).tolist()
    ]
    check("trade_labels_exact", not text_mismatches,
          text_mismatches or "all text fields")

    timestamp_mismatches = []
    for column in TIMESTAMP_COLUMNS:
        actual = pd.to_datetime(left[column], utc=True, errors="raise")
        expected = pd.to_datetime(right[column], utc=True, errors="raise")
        if not actual.equals(expected):
            timestamp_mismatches.append(column)
    check("timestamps_exact", not timestamp_mismatches,
          timestamp_mismatches or "entry, exit, and decision timestamps")

    offsets_equal = True
    bad_offsets: list[str] = []
    for candidate_id, actual, expected in zip(
        left_ids, left.marked_offsets, right.marked_offsets
    ):
        actual_values = _parse_offsets(actual)
        expected_values = _parse_offsets(expected)
        if (
            len(actual_values) != len(expected_values)
            or not np.allclose(
                actual_values, expected_values,
                rtol=0.0, atol=1e-9, equal_nan=True,
            )
        ):
            offsets_equal = False
            bad_offsets.append(candidate_id)
            if len(bad_offsets) == 10:
                break
    check("marked_paths_exact", offsets_equal, bad_offsets or "all paths")
    return checks


def reconcile_canonical_baseline(
    rebuilt_pool: pd.DataFrame,
    rebuilt_result: dict,
    canonical: Path,
) -> dict:
    """Compare rebuilt candidates, plans, and selected trades to the artifact."""
    canonical = canonical.resolve()
    candidate_csv = pd.read_csv(canonical / "candidates.csv", low_memory=False)
    plan_csv = pd.read_csv(canonical / "monthly_plans.csv")
    trade_csv = pd.read_csv(canonical / "walk_forward_trades.csv", low_memory=False)
    audit_payload = json.loads((canonical / "audit.json").read_text(encoding="utf-8"))
    checks: list[dict] = [{
        "name": "canonical_artifact_audit_pass",
        "passed": audit_payload.get("status") == "PASS",
        "detail": audit_payload.get("status"),
    }]
    checks.extend(_compare_economics(
        rebuilt_pool, candidate_csv, label="candidate_pool"
    ))
    checks.extend(_compare_economics(
        rebuilt_result["trades"], trade_csv, label="selected_trades"
    ))

    rebuilt_plans = rebuilt_result["plans"].copy()
    plan_columns = (
        "plan_month", "evaluation_kind", "selected_config",
        "training_start", "training_end", "training_dates", "training_trades",
        "selection_cadence_ok", "selection_fallback", "evaluation_candidates",
        "evaluation_filtered_candidates", "evaluation_route_rows",
    )
    missing = [
        column for column in plan_columns
        if column not in rebuilt_plans or column not in plan_csv
    ]
    plans_equal = not missing
    differing: list[str] = []
    if plans_equal:
        left = rebuilt_plans.loc[:, plan_columns].copy()
        right = plan_csv.loc[:, plan_columns].copy()
        left = left.sort_values("plan_month", kind="mergesort").reset_index(drop=True)
        right = right.sort_values("plan_month", kind="mergesort").reset_index(drop=True)
        plans_equal = len(left) == len(right)
        if plans_equal:
            for column in plan_columns:
                if column in ("selection_cadence_ok", "selection_fallback"):
                    left_values = left[column].astype(bool).tolist()
                    right_values = right[column].astype(bool).tolist()
                else:
                    left_values = left[column].astype(str).tolist()
                    right_values = right[column].astype(str).tolist()
                if left_values != right_values:
                    plans_equal = False
                    differing.append(column)
    checks.append({
        "name": "monthly_plans_exact",
        "passed": plans_equal,
        "detail": str(missing or differing or "all declared plan fields"),
    })
    passed = all(item["passed"] for item in checks)
    return {
        "status": "PASS" if passed else "FAIL",
        "passed": sum(item["passed"] for item in checks),
        "total": len(checks),
        "canonical_folder": str(canonical),
        "checks": checks,
    }


def require_canonical_reconciliation(reconciliation: dict) -> None:
    if reconciliation.get("status") != "PASS":
        failed = [
            item for item in reconciliation.get("checks", [])
            if not item.get("passed")
        ]
        raise RuntimeError(f"canonical baseline reconciliation failed: {failed}")


def reconcile_overlay_baseline(
    reconciliation: dict,
    overlay_baseline: pd.DataFrame,
    canonical: Path,
) -> dict:
    """Add a second exact check after context attachment and monthly routing."""
    result = {
        **reconciliation,
        "checks": list(reconciliation.get("checks", [])),
    }
    canonical_trades = pd.read_csv(
        canonical / "walk_forward_trades.csv", low_memory=False
    )
    result["checks"].extend(_compare_economics(
        overlay_baseline, canonical_trades, label="overlay_baseline"
    ))
    result["passed"] = sum(item["passed"] for item in result["checks"])
    result["total"] = len(result["checks"])
    result["status"] = (
        "PASS" if result["passed"] == result["total"] else "FAIL"
    )
    return result


def _entry_month(frame: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(frame.entry_time, utc=True, errors="raise").dt.tz_convert(
        NEW_YORK
    ).dt.strftime("%Y-%m")


def _month_dates(dates: Iterable[str], month: str) -> list[str]:
    return sorted({str(value) for value in dates if str(value).startswith(month)})


def _tag(
    frame: pd.DataFrame,
    *,
    month: str,
    kind: str,
    config_id: str,
    policy: str | None = None,
) -> pd.DataFrame:
    result = frame.copy()
    if policy is not None:
        result.insert(0, "policy", policy)
    result.insert(0, "evaluation_kind", kind)
    result.insert(0, "plan_month", month)
    result.insert(0, "selected_config", config_id)
    return result


def rejection_reason_counts(decisions: pd.DataFrame) -> pd.DataFrame:
    columns = ["plan_month", "evaluation_kind", "sleeve", "stage", "reason", "candidates"]
    if decisions.empty:
        return pd.DataFrame(columns=columns)
    rows: list[dict] = []
    grouped = decisions.groupby(
        ["plan_month", "evaluation_kind", "sleeve"], sort=True
    )
    for (month, kind, sleeve), group in grouped:
        for row in group.itertuples(index=False):
            if getattr(row, "pipeline_stage") == "precision_config":
                reasons = ["precision_config_excluded"]
                stage = "precision_config"
            elif not bool(getattr(row, "discretion_accept")):
                reasons = [
                    value for value in str(getattr(row, "discretion_reason")).split(";")
                    if value
                ]
                stage = "structured_discretion"
            elif getattr(row, "route_disposition") != "selected":
                reasons = [str(getattr(row, "route_reason"))]
                stage = "execution_router"
            else:
                reasons = ["selected"]
                stage = "execution_router"
            for reason in set(reasons):
                rows.append({
                    "plan_month": month,
                    "evaluation_kind": kind,
                    "sleeve": sleeve,
                    "stage": stage,
                    "reason": reason,
                    "candidates": 1,
                })
    return (
        pd.DataFrame(rows).groupby(columns[:-1], as_index=False, sort=True)
        .candidates.sum().sort_values(columns[:-1], kind="mergesort")
        .reset_index(drop=True)
    )


def run_monthly_overlay(
    pool: pd.DataFrame,
    eligible_dates: Iterable[str],
    plans: pd.DataFrame,
) -> dict:
    """Apply each already-selected config, then score, then route."""
    dates = sorted({str(value) for value in eligible_dates})
    expected = list(WALK_FORWARD_MONTHS) + [MONITOR_MONTH]
    ordered_plans = plans.sort_values("plan_month", kind="mergesort").reset_index(drop=True)
    if ordered_plans.plan_month.tolist() != expected:
        raise ValueError("monthly plan inventory does not match March-October")
    if ordered_plans.selected_config.isna().any():
        raise ValueError("monthly plan has a missing selected config")

    month_labels = _entry_month(pool)
    baseline_frames: list[pd.DataFrame] = []
    discretion_frames: list[pd.DataFrame] = []
    decision_frames: list[pd.DataFrame] = []
    attrition: list[dict] = []
    monthly_rows: list[dict] = []
    for plan in ordered_plans.itertuples(index=False):
        month = str(plan.plan_month)
        kind = str(plan.evaluation_kind)
        config_id = str(plan.selected_config)
        if config_id not in CONFIG_BY_ID:
            raise ValueError(f"unknown selected config: {config_id}")
        month_pool = pool.loc[month_labels.eq(month)].copy()
        evaluation_dates = _month_dates(dates, month)
        routed = route_selected_month(month_pool, CONFIG_BY_ID[config_id])
        baseline = _tag(
            routed["baseline_trades"], month=month, kind=kind,
            config_id=config_id, policy="precision_baseline",
        )
        discretion = _tag(
            routed["discretion_trades"], month=month, kind=kind,
            config_id=config_id, policy="structured_discretion",
        )
        baseline_frames.append(baseline)
        discretion_frames.append(discretion)

        filtered_ids = set(routed["filtered"].candidate_id.astype(str))
        excluded = month_pool.loc[
            ~month_pool.candidate_id.astype(str).isin(filtered_ids),
            ["candidate_id", "sleeve", "entry_time"],
        ].copy()
        excluded["discretion_accept"] = False
        excluded["discretion_reason"] = "precision_config_excluded"
        excluded["trend_score"] = pd.NA
        excluded["cash_score"] = pd.NA
        excluded["trend_mandatory_pass"] = False
        excluded["cash_mandatory_pass"] = False
        for column in (
            "point_15m_alignment", "point_trend_fresh",
            "point_signal_volatility", "point_planned_entry_quality",
            "point_level_clearance", "point_cash_30m_momentum",
            "point_cash_vwap_distance", "point_context_volatility",
        ):
            excluded[column] = False
        excluded["route_disposition"] = "filtered"
        excluded["route_reason"] = "precision_config"
        excluded["route_selected_candidate_id"] = pd.NA
        excluded["pipeline_stage"] = "precision_config"
        decisions = routed["decisions"].copy()
        decisions["pipeline_stage"] = np.where(
            decisions.discretion_accept,
            "execution_router", "structured_discretion",
        )
        decisions = pd.concat([excluded, decisions], ignore_index=True, sort=False)
        decisions = _tag(
            decisions, month=month, kind=kind, config_id=config_id
        )
        decision_frames.append(decisions)

        stages = (
            ("evaluation_candidates", len(month_pool)),
            ("precision_config_pass", len(routed["filtered"])),
            ("structured_discretion_pass", len(routed["accepted"])),
            ("execution_router_selected", len(discretion)),
        )
        prior = None
        for sequence, (stage, count) in enumerate(stages, start=1):
            attrition.append({
                "plan_month": month,
                "evaluation_kind": kind,
                "selected_config": config_id,
                "stage_order": sequence,
                "stage": stage,
                "candidates": int(count),
                "removed_at_stage": 0 if prior is None else int(prior - count),
                "retained_pct_of_evaluation": (
                    100.0 * count / len(month_pool) if len(month_pool) else None
                ),
            })
            prior = count

        for policy, trades in (
            ("precision_baseline", baseline),
            ("structured_discretion", discretion),
        ):
            monthly_rows.append({
                "plan_month": month,
                "evaluation_kind": kind,
                "selected_config": config_id,
                "policy": policy,
                **performance_metrics(trades, evaluation_dates),
            })

    baseline_trades = pd.concat(baseline_frames, ignore_index=True)
    discretion_trades = pd.concat(discretion_frames, ignore_index=True)
    decisions = pd.concat(decision_frames, ignore_index=True)
    monthly = pd.DataFrame(monthly_rows)
    test_dates = [
        value for value in dates
        if any(value.startswith(month) for month in WALK_FORWARD_MONTHS)
    ]
    monitor_dates = _month_dates(dates, MONITOR_MONTH)

    def period_metrics(trades: pd.DataFrame, kind: str, period_dates: list[str], robust: bool):
        selected = trades.loc[trades.evaluation_kind.eq(kind)].copy()
        return performance_metrics(
            selected, period_dates, compute_robustness=robust
        )

    baseline_aggregate = period_metrics(
        baseline_trades, "walk_forward_test", test_dates, True
    )
    discretion_aggregate = period_metrics(
        discretion_trades, "walk_forward_test", test_dates, True
    )
    baseline_monitor = period_metrics(
        baseline_trades, "partial_monitor", monitor_dates, False
    )
    discretion_monitor = period_metrics(
        discretion_trades, "partial_monitor", monitor_dates, False
    )
    gate, diagnostics = frozen_acceptance_checks(
        discretion_aggregate, monthly
    )
    return {
        "baseline_trades": baseline_trades,
        "discretion_trades": discretion_trades,
        "decisions": decisions,
        "attrition": pd.DataFrame(attrition),
        "rejection_reasons": rejection_reason_counts(decisions),
        "monthly": monthly,
        "baseline_aggregate": baseline_aggregate,
        "discretion_aggregate": discretion_aggregate,
        "baseline_monitor": baseline_monitor,
        "discretion_monitor": discretion_monitor,
        "frozen_gate": gate,
        "robustness_diagnostics": diagnostics,
    }


def frozen_acceptance_checks(
    aggregate: dict,
    monthly: pd.DataFrame,
) -> tuple[dict[str, bool], dict]:
    overlay = monthly.loc[
        monthly.policy.eq("structured_discretion")
        & monthly.evaluation_kind.eq("walk_forward_test")
    ].sort_values("plan_month", kind="mergesort").reset_index(drop=True)
    complete = overlay.plan_month.tolist() == list(WALK_FORWARD_MONTHS)
    positive_2 = int(overlay.net_pnl.gt(0).sum()) if complete else 0
    positive_5 = int(overlay.net_at_5_cost.gt(0).sum()) if complete else 0
    indexed_5 = (
        overlay.set_index("plan_month").net_at_5_cost.astype(float)
        if complete else pd.Series(dtype=float)
    )
    q2_5 = float(indexed_5.reindex(
        ["2026-04", "2026-05", "2026-06"], fill_value=0.0
    ).sum()) if complete else 0.0
    q3_5 = float(indexed_5.reindex(
        ["2026-07", "2026-08", "2026-09"], fill_value=0.0
    ).sum()) if complete else 0.0
    gate = {
        "minimum_150_trades": aggregate["trades"] >= MIN_TRADES,
        "minimum_1_trade_per_day": bool(
            aggregate["trades_per_day"] is not None
            and aggregate["trades_per_day"] >= MIN_TRADES_PER_DAY
        ),
        "minimum_70pct_active_days": bool(
            aggregate["active_day_pct"] is not None
            and aggregate["active_day_pct"] >= MIN_ACTIVE_DAY_PCT
        ),
        "each_full_month_minimum_0_75_trade_per_day": bool(
            complete
            and overlay.trades_per_day.notna().all()
            and overlay.trades_per_day.ge(MIN_MONTH_TRADES_PER_DAY).all()
        ),
        "win_rate_at_2_cost": bool(
            aggregate["win_rate"] is not None
            and aggregate["win_rate"] >= MIN_WIN_RATE
        ),
        "wilson_lcb_at_2_cost": bool(
            aggregate["wilson_lcb_at_2_cost"] is not None
            and aggregate["wilson_lcb_at_2_cost"] >= MIN_WILSON_LCB
        ),
        "profit_factor_at_2_cost": bool(
            aggregate["profit_factor"] is not None
            and aggregate["profit_factor"] >= MIN_PF_2
        ),
        "profit_factor_at_3_cost": bool(
            aggregate["pf_at_3_cost"] is not None
            and aggregate["pf_at_3_cost"] >= MIN_PF_3
        ),
        "profit_factor_at_5_cost": bool(
            aggregate["pf_at_5_cost"] is not None
            and aggregate["pf_at_5_cost"] >= MIN_PF_5
        ),
        "average_trade_at_2_cost": bool(
            aggregate["average_trade"] is not None
            and aggregate["average_trade"] >= MIN_AVERAGE_TRADE
        ),
        "positive_net_at_2_3_5_cost": bool(
            aggregate["net_pnl"] > 0
            and aggregate["net_at_3_cost"] > 0
            and aggregate["net_at_5_cost"] > 0
        ),
        "net_to_marked_drawdown_at_2_cost": (
            aggregate["net_to_marked_drawdown"] >= MIN_NET_TO_DD_2
        ),
        "net_to_marked_drawdown_at_5_cost": (
            aggregate["net_to_marked_dd_at_5_cost"] >= MIN_NET_TO_DD_5
        ),
        "minimum_6_of_7_positive_months_at_2_cost": bool(
            complete and positive_2 >= MIN_POSITIVE_MONTHS_2
        ),
        "minimum_5_of_7_positive_months_at_5_cost": bool(
            complete and positive_5 >= MIN_POSITIVE_MONTHS_5
        ),
        "q2_positive_at_5_cost": complete and q2_5 > 0,
        "q3_positive_at_5_cost": complete and q3_5 > 0,
        "positive_after_best_1pct_trades_removed": (
            aggregate["best_1pct_removed_net"] > 0
        ),
        "positive_after_best_5_days_removed": (
            aggregate["best_5_days_removed_net"] > 0
        ),
        "five_session_block_bootstrap_lcb_positive": bool(
            aggregate["bootstrap_daily_mean_lcb"] is not None
            and aggregate["bootstrap_daily_mean_lcb"] > 0
        ),
    }
    return gate, {
        "full_month_inventory_complete": complete,
        "positive_full_months_at_2_cost": positive_2,
        "positive_full_months_at_5_cost": positive_5,
        "q2_net_at_5_cost": q2_5,
        "q3_net_at_5_cost": q3_5,
        "october_partial_monitor_excluded_from_gate": True,
    }


def robustness_table(result: dict) -> pd.DataFrame:
    rows = []
    for policy, metrics in (
        ("precision_baseline", result["baseline_aggregate"]),
        ("structured_discretion", result["discretion_aggregate"]),
    ):
        rows.append({
            "policy": policy,
            "trades": metrics["trades"],
            "trades_per_day": metrics["trades_per_day"],
            "active_day_pct": metrics["active_day_pct"],
            "win_rate_at_2_cost": metrics["win_rate"],
            "wilson_lcb_at_2_cost": metrics["wilson_lcb_at_2_cost"],
            "net_at_2_cost": metrics["net_pnl"],
            "profit_factor_at_2_cost": metrics["profit_factor"],
            "average_trade_at_2_cost": metrics["average_trade"],
            "marked_drawdown_at_2_cost": metrics["marked_drawdown"],
            "net_to_marked_drawdown_at_2_cost": metrics["net_to_marked_drawdown"],
            "net_at_3_cost": metrics["net_at_3_cost"],
            "profit_factor_at_3_cost": metrics["pf_at_3_cost"],
            "marked_drawdown_at_3_cost": metrics["marked_dd_at_3_cost"],
            "win_rate_at_5_cost": metrics["win_rate_at_5_cost"],
            "wilson_lcb_at_5_cost": metrics["wilson_lcb_at_5_cost"],
            "net_at_5_cost": metrics["net_at_5_cost"],
            "profit_factor_at_5_cost": metrics["pf_at_5_cost"],
            "marked_drawdown_at_5_cost": metrics["marked_dd_at_5_cost"],
            "net_to_marked_drawdown_at_5_cost": metrics["net_to_marked_dd_at_5_cost"],
            "best_1pct_removed_net": metrics["best_1pct_removed_net"],
            "best_5_days_removed_net": metrics["best_5_days_removed_net"],
            "five_day_block_bootstrap_daily_mean_lcb": metrics["bootstrap_daily_mean_lcb"],
        })
    return pd.DataFrame(rows)


def _one_position_five_minute_lock(trades: pd.DataFrame) -> bool:
    if len(trades) <= 1:
        return True
    ordered = trades.sort_values(
        ["entry_time", "candidate_id"], kind="mergesort"
    ).reset_index(drop=True)
    entries = pd.to_datetime(ordered.entry_time, utc=True, errors="raise")
    prior_free = (
        pd.to_datetime(ordered.exit_time, utc=True, errors="raise").shift(1)
        + pd.Timedelta(minutes=5)
    )
    return bool(entries.iloc[1:].ge(prior_free.iloc[1:]).all())


def audit_outputs(
    pool: pd.DataFrame,
    eligible_dates: list[str],
    plans: pd.DataFrame,
    result: dict,
    reconciliation: dict,
) -> dict:
    checks: list[dict] = []

    def check(name: str, passed: bool, detail) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": str(detail)})

    expected_months = list(WALK_FORWARD_MONTHS) + [MONITOR_MONTH]
    baseline = result["baseline_trades"]
    discretion = result["discretion_trades"]
    decisions = result["decisions"]
    check("protocol_identity", PROTOCOL_ID == "MNQ_STRUCTURED_DISCRETION_V1", PROTOCOL_ID)
    check("canonical_baseline_reconciliation", reconciliation["status"] == "PASS", reconciliation["status"])
    check("eligible_dates_nonempty", bool(eligible_dates), len(eligible_dates))
    check("plan_inventory", plans.plan_month.tolist() == expected_months, plans.plan_month.tolist())
    check("candidate_ids_unique", not pool.candidate_id.duplicated().any(), len(pool))
    check("causal_discretion_inputs", bool(
        (pd.to_datetime(pool.discretion_available_at, utc=True)
         <= pd.to_datetime(pool.entry_time, utc=True)).all()
    ), "discretion_available_at <= entry_time")
    check("baseline_ids_unique", not baseline.candidate_id.duplicated().any(), len(baseline))
    check("discretion_ids_unique", not discretion.candidate_id.duplicated().any(), len(discretion))
    check("decision_ids_unique", not decisions.candidate_id.duplicated().any(), len(decisions))
    check("discretion_subset_of_decisions", set(discretion.candidate_id) <= set(decisions.candidate_id), len(discretion))
    accepted = set(decisions.loc[decisions.discretion_accept.fillna(False), "candidate_id"])
    check("routed_subset_of_discretion_accepts", set(discretion.candidate_id) <= accepted, len(accepted))
    routed_ids = set(decisions.loc[
        decisions.route_disposition.eq("selected"), "candidate_id"
    ])
    check("routed_trade_decision_reconciliation", routed_ids == set(discretion.candidate_id), {
        "decision_selected": len(routed_ids), "trades": len(discretion),
    })
    check("all_evaluation_candidates_have_decisions", len(decisions) == int(
        plans.evaluation_candidates.sum()
    ), {"decisions": len(decisions), "expected": int(plans.evaluation_candidates.sum())})
    evaluation_ids = set(pool.loc[
        _entry_month(pool).isin(expected_months), "candidate_id"
    ])
    check("decision_candidate_universe_exact", set(decisions.candidate_id) == evaluation_ids, {
        "decisions": len(set(decisions.candidate_id)),
        "evaluation_candidates": len(evaluation_ids),
    })
    quantity = pd.to_numeric(discretion.quantity, errors="coerce")
    check("one_contract_retained", bool(quantity.eq(1).all()), sorted(quantity.dropna().unique().tolist()))
    economics_ok = bool(np.allclose(
        pd.to_numeric(discretion.net_dollars, errors="coerce"),
        pd.to_numeric(discretion.gross_before_costs, errors="coerce") - 2.0,
        rtol=0.0, atol=1e-9, equal_nan=False,
    ))
    check("two_dollar_economics_reconcile", economics_ok, "net = gross - $2 per trade")
    check("one_position_five_minute_lock", _one_position_five_minute_lock(discretion), len(discretion))
    check("aggregate_excludes_october", not discretion.loc[
        discretion.evaluation_kind.eq("walk_forward_test"), "plan_month"
    ].eq(MONITOR_MONTH).any(), MONITOR_MONTH)
    check("october_is_monitor_only", set(discretion.loc[
        discretion.evaluation_kind.eq("partial_monitor"), "plan_month"
    ]) <= {MONITOR_MONTH}, MONITOR_MONTH)
    check("aggregate_trade_reconcile", result["discretion_aggregate"]["trades"] == int(
        discretion.evaluation_kind.eq("walk_forward_test").sum()
    ), result["discretion_aggregate"]["trades"])
    check("monitor_trade_reconcile", result["discretion_monitor"]["trades"] == int(
        discretion.evaluation_kind.eq("partial_monitor").sum()
    ), result["discretion_monitor"]["trades"])
    check("frozen_gate_inventory", len(result["frozen_gate"]) == 20, sorted(result["frozen_gate"]))
    check("reason_inventory_nonempty", not result["rejection_reasons"].empty, len(result["rejection_reasons"]))
    check("attrition_inventory", len(result["attrition"]) == 4 * len(expected_months), len(result["attrition"]))
    check("baseline_aggregate_matches_rebuilt", result["baseline_aggregate"]["trades"] == int(
        baseline.evaluation_kind.eq("walk_forward_test").sum()
    ), result["baseline_aggregate"]["trades"])
    return {
        "status": "PASS" if all(item["passed"] for item in checks) else "FAIL",
        "passed": sum(item["passed"] for item in checks),
        "total": len(checks),
        "checks": checks,
    }


def _fmt(value, kind: str = "number") -> str:
    if value is None or pd.isna(value):
        return "N/A"
    if kind == "money":
        return f"${float(value):,.2f}"
    if kind == "percent":
        return f"{float(value):.1f}%"
    return f"{float(value):.3f}"


def write_report(output: Path, result: dict, audit: dict) -> None:
    gate_passed = all(result["frozen_gate"].values())
    baseline = result["baseline_aggregate"]
    overlay = result["discretion_aggregate"]
    baseline_monitor = result["baseline_monitor"]
    overlay_monitor = result["discretion_monitor"]
    attrition = result["attrition"].groupby(
        ["stage_order", "stage"], as_index=False, sort=True
    ).agg(candidates=("candidates", "sum"), removed=("removed_at_stage", "sum"))
    reasons = (
        result["rejection_reasons"].loc[
            result["rejection_reasons"].reason.ne("selected")
        ].groupby(["stage", "reason"], as_index=False, sort=True).candidates.sum()
        .sort_values(["candidates", "stage", "reason"], ascending=[False, True, True], kind="mergesort")
        .head(10)
    )
    lines = [
        "# MNQ structured-discretion overlay", "",
        "This retrospective experiment translates human discretion into one frozen, "
        "causal score. It rebuilds the precision-frontier monthly plans, applies each "
        "selected config, scores only information available by entry, and then uses "
        "the existing one-position router.", "",
        "Every cached 2026 period in this report has already been viewed. These results "
        "are research evidence, not independent validation or a forecast. October is a "
        "separate partial monitor and does not affect the frozen gate.", "",
        "## Frozen V1 rule", "",
        "Trend candidates need at least four of five points: completed 15-minute "
        "alignment, a fresh touch, signal ATR between 0.75x and 1.75x its prior-240 "
        "median, planned entry quality, and at least 1.25R clearance to the next "
        "available prior RTH/daily/weekly level. Alignment and planned-entry quality "
        "are mandatory.", "",
        "Cash-momentum candidates must retain the original confirmation and earn at "
        "least three of four points: completed 15-minute alignment, 14:59-15:28 ET "
        "momentum, a same-side VWAP distance no greater than 1.5 ATR, and 15-minute "
        "ATR between 0.75x and 1.75x its prior-20 median. The precision config is "
        "applied first, this score second, and the one-position/five-minute router last.", "",
        "## March-September comparison", "",
        "| Policy | Trades | Trades/day | Active days | $2 WR | $2 PF | $2 net | $2 marked DD | $3 PF / net | $5 WR | $5 PF / net | $5 marked DD |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, metrics in (
        ("Precision baseline", baseline),
        ("Structured discretion", overlay),
    ):
        lines.append(
            f"| {name} | {int(metrics['trades'])} | {_fmt(metrics['trades_per_day'])} | "
            f"{int(metrics['active_days'])}/{int(metrics['eligible_days'])} "
            f"({_fmt(metrics['active_day_pct'], 'percent')}) | "
            f"{_fmt(metrics['win_rate'], 'percent')} | {_fmt(metrics['profit_factor'])} | "
            f"{_fmt(metrics['net_pnl'], 'money')} | {_fmt(metrics['marked_drawdown'], 'money')} | "
            f"{_fmt(metrics['pf_at_3_cost'])} / {_fmt(metrics['net_at_3_cost'], 'money')} | "
            f"{_fmt(metrics['win_rate_at_5_cost'], 'percent')} | "
            f"{_fmt(metrics['pf_at_5_cost'])} / {_fmt(metrics['net_at_5_cost'], 'money')} | "
            f"{_fmt(metrics['marked_dd_at_5_cost'], 'money')} |"
        )
    lines += [
        "", "## Aggregate robustness", "",
        "| Policy | $2 Wilson LCB | $2 avg/trade | $2 net/DD | $5 net/DD | Best 1% removed | Best 5 days removed | 5-session bootstrap daily-mean LCB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, metrics in (
        ("Precision baseline", baseline),
        ("Structured discretion", overlay),
    ):
        lines.append(
            f"| {name} | {_fmt(100 * metrics['wilson_lcb_at_2_cost'] if metrics['wilson_lcb_at_2_cost'] is not None else None, 'percent')} | "
            f"{_fmt(metrics['average_trade'], 'money')} | "
            f"{_fmt(metrics['net_to_marked_drawdown'])} | "
            f"{_fmt(metrics['net_to_marked_dd_at_5_cost'])} | "
            f"{_fmt(metrics['best_1pct_removed_net'], 'money')} | "
            f"{_fmt(metrics['best_5_days_removed_net'], 'money')} | "
            f"{_fmt(metrics['bootstrap_daily_mean_lcb'], 'money')} |"
        )
    lines += [
        "", "## Monthly comparison", "",
        "| Month | Config | Policy | Trades | Trades/day | Active days | $2 WR | $2 PF / net | $3 PF / net | $5 PF / net |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["monthly"].to_dict("records"):
        lines.append(
            f"| {row['plan_month']} | {row['selected_config']} | {row['policy']} | "
            f"{int(row['trades'])} | {_fmt(row['trades_per_day'])} | "
            f"{int(row['active_days'])}/{int(row['eligible_days'])} | "
            f"{_fmt(row['win_rate'], 'percent')} | "
            f"{_fmt(row['profit_factor'])} / {_fmt(row['net_pnl'], 'money')} | "
            f"{_fmt(row['pf_at_3_cost'])} / {_fmt(row['net_at_3_cost'], 'money')} | "
            f"{_fmt(row['pf_at_5_cost'])} / {_fmt(row['net_at_5_cost'], 'money')} |"
        )
    lines += ["", "## Candidate attrition", ""]
    for row in attrition.to_dict("records"):
        lines.append(
            f"- `{row['stage']}`: {int(row['candidates']):,} candidates retained; "
            f"{int(row['removed']):,} removed at this stage."
        )
    lines += ["", "Most common rejection reasons (a candidate can have several):", ""]
    for row in reasons.to_dict("records"):
        lines.append(
            f"- `{row['stage']} / {row['reason']}`: {int(row['candidates']):,}"
        )
    lines += [
        "", "## Frozen gate", "",
        f"Overall gate: {'PASS' if gate_passed else 'FAIL'}.", "",
    ]
    for name, passed in result["frozen_gate"].items():
        lines.append(f"- {'PASS' if passed else 'FAIL'}: `{name}`")
    lines += [
        "", "## October 1-13 partial monitor", "",
        f"- Precision baseline: {int(baseline_monitor['trades'])} trades, "
        f"{_fmt(baseline_monitor['win_rate'], 'percent')} wins, "
        f"{_fmt(baseline_monitor['net_pnl'], 'money')} at $2 cost.",
        f"- Structured discretion: {int(overlay_monitor['trades'])} trades, "
        f"{_fmt(overlay_monitor['win_rate'], 'percent')} wins, "
        f"{_fmt(overlay_monitor['net_pnl'], 'money')} at $2 cost.",
        "", "## Interpretation", "",
        "The baseline is an unchanged control: its candidate pool, monthly plans, "
        "selected trade IDs, economics, and marked paths must exactly reconcile to "
        "the prior canonical artifact before the overlay is evaluated.", "",
        "This score is a mechanical proxy for discretion. It cannot replay a human's "
        "chart reading, news awareness, tape reading, or judgment that was never "
        "recorded at the decision time.", "",
        "The prior-RTH lookup uses the latest observed completed RTH session within "
        "five days. An entirely absent session creates no row, so the lookup can cross "
        "that gap. A completed week means at least three eligible observed sessions; "
        "the experiment has no exchange-holiday calendar.", "",
        f"Artifact audit: {audit['status']} ({audit['passed']}/{audit['total']}).",
        "One MNQ contract is retained. There is no account sizing, prop-account "
        "safeguard, broker connection, live order, or paid data request in this run.",
    ]
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _export_trades(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    if "marked_offsets" in result:
        result["marked_offsets"] = result.marked_offsets.map(
            lambda values: json.dumps(list(values))
        )
    return result


def run(
    project: Path,
    output: Path,
    prepared: Path | None = None,
    canonical: Path | None = None,
) -> Path:
    project, output = project.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    prepared = _latest_prepared(project) if prepared is None else prepared.resolve()
    canonical = (
        (project / CANONICAL_ARTIFACT).resolve()
        if canonical is None else canonical.resolve()
    )
    inputs = declared_input_paths(project, prepared, canonical)
    sources = executed_source_paths(project)
    input_hashes = hash_inventory(inputs)
    source_inventory = hash_inventory(sources)
    started = time.perf_counter()

    print("Rebuilding audited cached MNQ precision baseline; no provider or broker call", flush=True)
    base_pool, eligible_dates, provenance, built_paths = build_candidate_pool(
        project, prepared
    )
    declared_precision = precision_input_paths(project, prepared)
    if {key: value.resolve() for key, value in built_paths.items()} != {
        key: value.resolve() for key, value in declared_precision.items()
    }:
        raise RuntimeError("computed precision inputs differ from declared inventory")
    precision_result = run_walk_forward(base_pool, eligible_dates)
    reconciliation = reconcile_canonical_baseline(
        base_pool, precision_result, canonical
    )
    require_canonical_reconciliation(reconciliation)

    print("Attaching causal context and applying frozen structured discretion", flush=True)
    market = load_mnq_market(project, prepared)
    opportunities = pd.read_csv(
        built_paths["scalp_opportunities"], low_memory=False
    )
    context_pool = attach_discretion_context(
        base_pool, market["minute"], market["15m"], market["daily_session"],
        opportunities,
    )
    result = run_monthly_overlay(
        context_pool, eligible_dates, precision_result["plans"]
    )
    reconciliation = reconcile_overlay_baseline(
        reconciliation, result["baseline_trades"], canonical
    )
    require_canonical_reconciliation(reconciliation)
    audit = audit_outputs(
        context_pool, eligible_dates, precision_result["plans"], result,
        reconciliation,
    )
    if audit["status"] != "PASS":
        failed = [item for item in audit["checks"] if not item["passed"]]
        raise RuntimeError(f"structured-discretion audit failed: {failed}")
    verify_inventory_unchanged(inputs, input_hashes, label="input files")
    verify_inventory_unchanged(sources, source_inventory, label="executed sources")

    output.mkdir(parents=True, exist_ok=False)
    (output / "source").mkdir()
    _export_trades(base_pool).to_csv(output / "precision_candidates_rebuilt.csv", index=False)
    precision_result["plans"].to_csv(output / "monthly_plans.csv", index=False)
    _export_trades(result["baseline_trades"]).to_csv(
        output / "baseline_trades.csv", index=False
    )
    _export_trades(result["discretion_trades"]).to_csv(
        output / "discretion_trades.csv", index=False
    )
    result["decisions"].to_csv(output / "candidate_decisions.csv", index=False)
    result["attrition"].to_csv(output / "attrition.csv", index=False)
    result["rejection_reasons"].to_csv(output / "rejection_reasons.csv", index=False)
    result["monthly"].to_csv(output / "monthly_comparison.csv", index=False)
    robustness_table(result).to_csv(output / "robustness.csv", index=False)
    pd.DataFrame([
        {"period": "walk_forward_2026_03_09", "policy": "precision_baseline", **result["baseline_aggregate"]},
        {"period": "walk_forward_2026_03_09", "policy": "structured_discretion", **result["discretion_aggregate"]},
        {"period": "partial_monitor_2026_10", "policy": "precision_baseline", **result["baseline_monitor"]},
        {"period": "partial_monitor_2026_10", "policy": "structured_discretion", **result["discretion_monitor"]},
    ]).to_csv(output / "summary_performance.csv", index=False)
    pd.DataFrame({"session_date": eligible_dates}).to_csv(
        output / "common_eligible_dates.csv", index=False
    )
    (output / "protocol.json").write_text(
        json.dumps(_clean({
            "protocol": PROTOCOL,
            "frozen_gates": FROZEN_GATES,
            "monthly_selected_configs_are_rebuilt_not_reselected_by_overlay": True,
        }), indent=2, allow_nan=False), encoding="utf-8"
    )
    (output / "canonical_reconciliation.json").write_text(
        json.dumps(_clean(reconciliation), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    (output / "audit.json").write_text(
        json.dumps(_clean(audit), indent=2, allow_nan=False), encoding="utf-8"
    )
    (output / "input_hashes.json").write_text(
        json.dumps(input_hashes, indent=2), encoding="utf-8"
    )
    payload = {
        "metadata": {
            "protocol": PROTOCOL_ID,
            "research_status": "retrospective; every cached 2026 period has been viewed",
            "walk_forward_test": list(WALK_FORWARD_MONTHS),
            "partial_monitor": MONITOR_MONTH,
            "future_holdout_begins": "2026-10-14; not present in cache",
            "contracts": 1,
            "cost_scenarios_round_trip_dollars": [2.0, 3.0, 5.0],
            "cached_data_only": True,
            "frozen_gate_passed": all(result["frozen_gate"].values()),
            "runtime_seconds": time.perf_counter() - started,
        },
        "protocol": PROTOCOL,
        "frozen_gate_thresholds": FROZEN_GATES,
        "frozen_gate": result["frozen_gate"],
        "robustness_diagnostics": result["robustness_diagnostics"],
        "baseline_aggregate": result["baseline_aggregate"],
        "discretion_aggregate": result["discretion_aggregate"],
        "baseline_monitor": result["baseline_monitor"],
        "discretion_monitor": result["discretion_monitor"],
        "canonical_reconciliation": reconciliation,
        "provenance": provenance,
        "input_hashes": input_hashes,
        "audit": audit,
    }
    (output / "results.json").write_text(
        json.dumps(_clean(payload), indent=2, allow_nan=False), encoding="utf-8"
    )
    for source in sources.values():
        shutil.copy2(source, output / "source" / source.name)
    (output / "source_hashes.json").write_text(
        json.dumps({
            name: record["sha256"] for name, record in source_inventory.items()
        }, indent=2), encoding="utf-8"
    )
    write_report(output, result, audit)
    verify_inventory_unchanged(inputs, input_hashes, label="input files at finalization")
    verify_inventory_unchanged(
        sources, source_inventory, label="executed sources at finalization"
    )
    print(f"REPORT {output / 'RESULTS.md'}", flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--canonical", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.project, args.output, args.prepared, args.canonical)


if __name__ == "__main__":
    main()
