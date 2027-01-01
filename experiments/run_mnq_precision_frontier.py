"""Run the retrospective 2026 MNQ precision-frontier walk-forward."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from experiments.mnq_adaptive_deck import attach_regimes, build_daily_regimes
from experiments.mnq_frequent_base import (
    CASH_MOMENTUM,
    TREND_PULLBACK,
    attach_confirmation_features,
    build_cash_confirmation_features,
    build_trend_freshness_features,
)
from experiments.mnq_precision_frontier import (
    AGGREGATE_MIN_ACTIVE_DAY_PCT,
    AGGREGATE_MIN_TRADES,
    AGGREGATE_MIN_TRADES_PER_DAY,
    BOOTSTRAP_BLOCK_DAYS,
    BOOTSTRAP_SAMPLES,
    CONFIGS,
    MONITOR_MONTH,
    MONTH_MIN_ACTIVE_DAY_PCT,
    MONTH_MIN_TRADES,
    MONTH_MIN_TRADES_PER_DAY,
    RESEARCH_MIN_AVERAGE_TRADE,
    RESEARCH_MIN_BASELINE_NET_TO_DD,
    RESEARCH_MIN_BASELINE_PF,
    RESEARCH_MIN_BASELINE_WILSON_LCB,
    RESEARCH_MIN_INTERMEDIATE_PF,
    RESEARCH_MIN_POSITIVE_MONTHS_BASELINE,
    RESEARCH_MIN_POSITIVE_MONTHS_STRESS,
    RESEARCH_MIN_STRESS_NET_TO_DD,
    RESEARCH_MIN_STRESS_PF,
    RESEARCH_MIN_WIN_RATE,
    TUNED_THRESHOLDS,
    WALK_FORWARD_MONTHS,
    config_table,
    run_walk_forward,
    validate_pool,
)
from experiments.run_mnq_adaptive_deck import (
    filter_candidate_universe,
    load_daily_session,
    normalize_momentum_candidates,
    validate_candidates,
    verify_research_artifact,
)
from experiments.run_mnq_frequent_base import (
    normalize_current_trend_candidates,
    reconstruct_marked_paths,
)
from experiments.run_mnq_scalp_walkforward import _latest_prepared, load_mnq_market


SCALP_ARTIFACT = Path("outputs/mnq-scalp-walkforward-20261020-02")
LITERATURE_ARTIFACT = Path("outputs/mnq-literature-edge-cycle-20261021-02")
DEFAULT_OUTPUT = PROJECT / "outputs" / "mnq-precision-frontier-20261021-01"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def declared_input_paths(project: Path, prepared: Path) -> dict[str, Path]:
    scalp = (project / SCALP_ARTIFACT).resolve()
    literature = (project / LITERATURE_ARTIFACT).resolve()
    paths = {
        "scalp_audit": scalp / "audit.json",
        "scalp_source_hashes": scalp / "source_hashes.json",
        "scalp_opportunities": scalp / "opportunities.csv",
        "scalp_outcomes": scalp / "outcomes.csv",
        "literature_audit": literature / "audit.json",
        "literature_source_hashes": literature / "source_hashes.json",
        "literature_eligible_dates": literature / "eligible_dates.csv",
        "literature_opportunities": literature / "opportunities.csv",
        "literature_trades": literature / "trades.csv",
        "prepared_audit": prepared / "independent_audit.json",
        "minute_data": project / "data" / "databento" / "MNQ_mtf_20211014_20261014" / "ohlcv-1m" / "candles.csv",
        "quality_conditions": project / "data" / "databento" / "MGC_v_0_20211014_20261014" / "dataset_conditions.json",
    }
    for timeframe in ("5m", "15m", "1h", "daily_session"):
        paths[f"prepared_{timeframe}"] = prepared / f"{timeframe}.csv"
        paths[f"prepared_{timeframe}_manifest"] = prepared / f"{timeframe}.manifest.json"
    return paths


def executed_source_paths(project: Path) -> dict[str, Path]:
    names = (
        "mnq_precision_frontier.py",
        "run_mnq_precision_frontier.py",
        "test_mnq_precision_frontier.py",
        "test_run_mnq_precision_frontier.py",
        "mnq_frequent_base.py",
        "run_mnq_frequent_base.py",
        "mnq_adaptive_deck.py",
        "run_mnq_adaptive_deck.py",
        "run_mnq_scalp_walkforward.py",
    )
    paths = {name: project / "experiments" / name for name in names}
    paths["suite_data.py"] = project / "suite_data.py"
    return paths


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
    paths: dict[str, Path],
    before: dict[str, dict],
    *,
    label: str,
) -> None:
    after = hash_inventory(paths)
    changed = [
        name for name in before
        if before[name]["sha256"] != after.get(name, {}).get("sha256")
        or before[name]["bytes"] != after.get(name, {}).get("bytes")
    ]
    if changed:
        raise RuntimeError(f"{label} changed during computation: {changed}")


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


def attach_signal_context(
    candidates: pd.DataFrame,
    scalp_opportunities: pd.DataFrame,
) -> pd.DataFrame:
    """Attach the whitelisted signal-time fields used by the compact grid."""
    required = {
        "opportunity_id", "family", "volume_ratio", "volatility_ratio",
        "five_trend_strength", "time_bucket", "source_available_at",
        "prospective_fill_time",
    }
    missing = sorted(required - set(scalp_opportunities))
    if missing:
        raise ValueError(f"scalp opportunities missing signal context: {missing}")
    source = scalp_opportunities.loc[
        scalp_opportunities.family.eq(TREND_PULLBACK),
        [
            "opportunity_id", "volume_ratio", "volatility_ratio",
            "five_trend_strength", "time_bucket", "source_available_at",
            "prospective_fill_time",
        ],
    ].copy()
    if source.opportunity_id.duplicated().any():
        raise ValueError("trend opportunity IDs must be unique")
    source["candidate_id"] = (
        TREND_PULLBACK + ":" + source.opportunity_id.astype("int64").astype(str)
    )
    source["source_available_at"] = pd.to_datetime(
        source.source_available_at, utc=True, errors="raise"
    )
    source["prospective_fill_time"] = pd.to_datetime(
        source.prospective_fill_time, utc=True, errors="raise"
    )
    source = source.rename(columns={
        "volume_ratio": "signal_volume_ratio",
        "volatility_ratio": "signal_volatility_ratio",
        "five_trend_strength": "signal_trend_strength",
        "time_bucket": "signal_time_bucket",
        "source_available_at": "signal_context_available_at",
        "prospective_fill_time": "signal_fill_time",
    })
    result = candidates.merge(
        source.drop(columns="opportunity_id"),
        on="candidate_id", how="left", validate="one_to_one",
    )
    trend = result.sleeve.eq(TREND_PULLBACK)
    if result.loc[trend, [
        "signal_volume_ratio", "signal_volatility_ratio",
        "signal_trend_strength", "signal_time_bucket",
        "signal_context_available_at", "signal_fill_time",
    ]].isna().any().any():
        raise ValueError("trend candidate is missing signal context")
    signal_available = pd.to_datetime(
        result.signal_context_available_at, utc=True, errors="coerce"
    )
    entry = pd.to_datetime(result.entry_time, utc=True, errors="raise")
    if (trend & (signal_available > entry)).any():
        raise ValueError("trend signal context becomes available after entry")
    fill = pd.to_datetime(result.signal_fill_time, utc=True, errors="coerce")
    if (trend & fill.ne(entry)).any():
        raise ValueError("trend signal context maps to a different fill")
    # Cash rows never use trend fields.  Finite sentinels let the pool schema
    # stay numeric while the hard-coded cash mask ignores these values.
    result.loc[~trend, "signal_volume_ratio"] = 0.0
    result.loc[~trend, "signal_volatility_ratio"] = 0.0
    result.loc[~trend, "signal_trend_strength"] = 0.0
    result.loc[~trend, "signal_time_bucket"] = "cash"
    result.loc[~trend, "signal_context_available_at"] = result.loc[
        ~trend, "decision_available_at"
    ]
    result.loc[~trend, "signal_fill_time"] = result.loc[~trend, "entry_time"]
    return result


def build_candidate_pool(
    project: Path,
    prepared: Path,
) -> tuple[pd.DataFrame, list[str], dict, dict[str, Path]]:
    scalp = (project / SCALP_ARTIFACT).resolve()
    literature = (project / LITERATURE_ARTIFACT).resolve()
    upstream = {
        "scalp": verify_research_artifact(
            scalp, "audit.json",
            ("audit.json", "source_hashes.json", "opportunities.csv", "outcomes.csv"),
        ),
        "literature": verify_research_artifact(
            literature, "audit.json",
            ("audit.json", "source_hashes.json", "eligible_dates.csv", "opportunities.csv", "trades.csv"),
        ),
    }
    market = load_mnq_market(project, prepared)
    minute = market["minute"]
    daily, daily_provenance = load_daily_session(prepared)
    upstream["daily_session"] = {
        "folder": str(prepared),
        "audit_file": "independent_audit.json",
        "audit_status": "PASS",
        "source_snapshots": 0,
    }

    scalp_opportunities = pd.read_csv(scalp / "opportunities.csv", low_memory=False)
    scalp_outcomes = pd.read_csv(scalp / "outcomes.csv", low_memory=False)
    literature_opportunities = pd.read_csv(literature / "opportunities.csv", low_memory=False)
    literature_trades = pd.read_csv(literature / "trades.csv", low_memory=False)

    scalp_available = pd.to_datetime(
        scalp_opportunities.source_available_at, utc=True, errors="raise"
    )
    scalp_fill = pd.to_datetime(
        scalp_opportunities.prospective_fill_time, utc=True, errors="raise"
    )
    literature_available = pd.to_datetime(
        literature_opportunities.source_available_at, utc=True, errors="raise"
    )
    literature_fill = pd.to_datetime(
        literature_opportunities.prospective_fill_time, utc=True, errors="raise"
    )
    baseline_cash = literature_trades.loc[
        literature_trades.variant.eq("CASH_MOMENTUM_1530_1600")
        & np.isclose(
            pd.to_numeric(
                literature_trades.slippage_points_per_side, errors="raise"
            ),
            0.25,
        )
    ]
    table_checks = {
        "scalp_opportunity_ids_unique": not scalp_opportunities.opportunity_id.duplicated().any(),
        "scalp_outcome_grid_unique": not scalp_outcomes.duplicated(
            ["opportunity_id", "horizon_minutes", "target_r"]
        ).any(),
        "scalp_sources_causal": bool((scalp_available <= scalp_fill).all()),
        "literature_opportunity_ids_unique": not literature_opportunities.opportunity_id.duplicated().any(),
        "literature_sources_causal": bool((literature_available <= literature_fill).all()),
        "baseline_cash_trade_unique": not baseline_cash.opportunity_id.duplicated().any(),
    }
    failed_table_checks = [name for name, passed in table_checks.items() if not passed]
    if failed_table_checks:
        raise ValueError(f"upstream table reconciliation failed: {failed_table_checks}")

    trend = normalize_current_trend_candidates(scalp_opportunities, scalp_outcomes)
    cash = normalize_momentum_candidates(literature_opportunities, literature_trades)
    raw = pd.concat([trend, cash], ignore_index=True).sort_values(
        ["entry_time", "sleeve", "candidate_id"], kind="mergesort"
    ).reset_index(drop=True)
    validate_candidates(raw, require_all_sleeves=False)

    daily_dates = {
        value for value in daily.loc[daily.eligible, "session_date"]
        if value.year == 2026
    }
    cash_dates = set(pd.to_datetime(
        pd.read_csv(literature / "eligible_dates.csv").session_date,
        errors="raise",
    ).dt.date)
    eligible_dates = sorted(daily_dates & cash_dates)
    selected, _excluded = filter_candidate_universe(raw, eligible_dates)
    validate_candidates(selected, require_all_sleeves=False)

    regimes = build_daily_regimes(daily)
    attached = attach_regimes(selected, regimes)
    trend_ids = set(selected.loc[
        selected.sleeve.eq(TREND_PULLBACK), "source_opportunity_id"
    ].astype(int))
    trend_source = scalp_opportunities.loc[
        scalp_opportunities.family.eq(TREND_PULLBACK)
        & scalp_opportunities.opportunity_id.astype(int).isin(trend_ids)
    ].copy()
    cash_ids = set(selected.loc[
        selected.sleeve.eq(CASH_MOMENTUM), "source_opportunity_id"
    ].astype(int))
    cash_source = literature_opportunities.loc[
        literature_opportunities.family.eq("NY_CASH_INTRADAY_MOMENTUM")
        & literature_opportunities.opportunity_id.astype(int).isin(cash_ids)
    ].copy()
    cash_features = build_cash_confirmation_features(minute, cash_source)
    trend_features = build_trend_freshness_features(minute, trend_source)
    featured = attach_confirmation_features(attached, cash_features, trend_features)
    featured = attach_signal_context(featured, scalp_opportunities)
    featured = reconstruct_marked_paths(minute, featured)
    featured = validate_pool(featured)

    paths = declared_input_paths(project, prepared)
    provenance = {
        "upstream": upstream,
        "market_audit": market["audit"],
        "daily_session": daily_provenance,
        "raw_candidates": len(raw),
        "eligible_candidates": len(featured),
        "eligible_dates": len(eligible_dates),
        "independent_table_reconciliation": table_checks,
        "lineage_limitation": (
            "Upstream output CSVs do not have a complete signed output manifest. "
            "This run hashes the exact tables before use, verifies them unchanged "
            "after computation, checks source-ID uniqueness and signal timing, "
            "and validates normalized gross-cost-net economics. It does not prove "
            "complete upstream ID coverage or original generation lineage."
        ),
    }
    return featured, [str(value) for value in eligible_dates], provenance, paths


def audit_outputs(
    pool: pd.DataFrame,
    eligible_dates: list[str],
    result: dict,
    provenance: dict | None = None,
) -> dict:
    checks: list[dict] = []

    def check(name: str, passed: bool, detail) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": str(detail)})

    plans = result["plans"]
    search = result["search"]
    trades = result["trades"]
    monthly = result["monthly"]
    expected_months = list(WALK_FORWARD_MONTHS) + [MONITOR_MONTH]
    check("grid_cap", 0 < len(CONFIGS) <= 20, len(CONFIGS))
    check("three_tuned_thresholds", len(TUNED_THRESHOLDS) == 3, TUNED_THRESHOLDS)
    check("baseline_preserved", any(x.config_id == "BASELINE" for x in CONFIGS), "BASELINE")
    check("eligible_calendar_nonempty", bool(eligible_dates), len(eligible_dates))
    check("plan_inventory", plans.plan_month.tolist() == expected_months, plans.plan_month.tolist())
    check("one_selected_per_plan", bool(search.groupby("plan_month").selected.sum().eq(1).all()), "all plans")
    check("training_strictly_prior", bool(
        (pd.to_datetime(plans.training_end) < pd.to_datetime(plans.plan_month + "-01")).all()
    ), "training_end < plan month")
    check("monthly_inventory", monthly.plan_month.tolist() == expected_months, monthly.plan_month.tolist())
    check("trade_ids_from_pool", set(trades.candidate_id) <= set(pool.candidate_id), len(trades))
    check("trade_month_matches_plan", bool(
        pd.to_datetime(trades.entry_time, utc=True).dt.tz_convert("America/New_York")
        .dt.strftime("%Y-%m").eq(trades.plan_month).all()
    ) if not trades.empty else True, "New York entry month")
    check("trade_ids_unique", not trades.candidate_id.duplicated().any(), len(trades))
    ordered = trades.sort_values(["entry_time", "candidate_id"], kind="mergesort")
    if len(ordered) > 1:
        prior_free = pd.to_datetime(ordered.exit_time, utc=True).shift(1) + pd.Timedelta(minutes=5)
        entries = pd.to_datetime(ordered.entry_time, utc=True)
        reentry_ok = bool(entries.iloc[1:].ge(prior_free.iloc[1:]).all())
    else:
        reentry_ok = True
    check("one_position_and_five_minute_lock", reentry_ok, len(ordered))
    check("causal_pool", bool((pool.decision_available_at <= pool.entry_time).all()), "decision <= entry")
    check("aggregate_months_exclude_october", set(
        trades.loc[trades.evaluation_kind.eq("walk_forward_test"), "plan_month"]
    ) <= set(WALK_FORWARD_MONTHS), "March-September")
    check("monitor_is_october", set(
        trades.loc[trades.evaluation_kind.eq("partial_monitor"), "plan_month"]
    ) <= {MONITOR_MONTH}, MONITOR_MONTH)
    check("aggregate_trade_reconcile", int(result["aggregate"]["trades"]) == int(
        trades.evaluation_kind.eq("walk_forward_test").sum()
    ), result["aggregate"]["trades"])
    check("monitor_trade_reconcile", int(result["monitor"]["trades"]) == int(
        trades.evaluation_kind.eq("partial_monitor").sum()
    ), result["monitor"]["trades"])
    check("precision_board_complete", len(result["precision_board"]) == 2 * len(CONFIGS), len(result["precision_board"]))
    check("precision_frontier_complete", len(result["precision_frontier"]) == 8, len(result["precision_frontier"]))
    check("aggregate_bootstrap_computed", result["aggregate"]["bootstrap_daily_mean_lcb"] is not None, result["aggregate"]["bootstrap_daily_mean_lcb"])
    expected_research_gates = {
        "aggregate_cadence", "every_full_month_cadence",
        "win_rate_at_2_cost", "wilson_lcb_at_2_cost", "pf_at_2_cost",
        "average_trade_at_2_cost", "pf_at_3_cost", "net_at_3_cost",
        "pf_at_5_cost", "net_at_5_cost", "net_to_marked_dd_at_2_cost",
        "net_to_marked_dd_at_5_cost", "best_1pct_trades_removed",
        "best_5_days_removed", "daily_block_bootstrap_lcb",
        "positive_full_months_at_2_cost", "positive_full_months_at_5_cost",
        "no_two_consecutive_losing_months_at_5_cost",
        "q2_positive_at_5_cost", "q3_positive_at_5_cost",
    }
    check("research_gate_inventory", set(result["research_acceptance_gate"]) == expected_research_gates, sorted(result["research_acceptance_gate"]))
    if provenance is not None:
        reconciliation = provenance.get("independent_table_reconciliation", {})
        check("independent_table_reconciliation", bool(reconciliation) and all(reconciliation.values()), reconciliation)
        check("lineage_limitation_disclosed", bool(provenance.get("lineage_limitation")), provenance.get("lineage_limitation"))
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
    aggregate = result["aggregate"]
    monitor = result["monitor"]
    monthly = result["monthly"]
    robustness = result["robustness_diagnostics"]
    requested_passed = all(result["requested_100pct_gate"].values())
    research_passed = all(result["research_acceptance_gate"].values())
    lines = [
        "# MNQ 2026 precision frontier", "",
        "This experiment asks whether a compact, causal monthly selector can raise "
        "the observed win rate while preserving useful trade frequency. January and "
        "February are burn-in; each March-September policy is selected from only "
        "earlier completed trades. October 1-13 is a separate partial monitor.", "",
        "All 2026 results remain retrospective because this market period was viewed "
        "during earlier research. A 100% historical win rate would not guarantee a "
        "future win or a never-loss system.", "",
        "## Walk-forward months", "",
        "Monthly selection ranks only cadence-qualified configs by the one-sided "
        "95% Wilson lower bound of wins after $5 total cost, followed by $5 PF, "
        "$5 net/marked drawdown, simplicity, and config ID.", "",
        "Training qualification requires at least 2 trades per eligible day and "
        "85% active days. The 250-trade minimum applies only to the aggregate "
        "March-September evaluation because January-February cannot reach it. "
        "BASELINE is the predeclared fallback if no training config qualifies.", "",
        "| Month | Config | Trades | Trades/day | Active days | $2 WR | $2 Wilson | $5 WR | $5 Wilson | $2 PF / net | $3 PF / net | $5 PF / net | Marked DD |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in monthly.to_dict("records"):
        lines.append(
            f"| {row['plan_month']} | {row['selected_config']} | {int(row['trades'])} | "
            f"{_fmt(row['trades_per_day'])} | {int(row['active_days'])}/{int(row['eligible_days'])} "
            f"| {_fmt(row['win_rate'], 'percent')} | {_fmt(100 * row['wilson_lcb_at_2_cost'] if row['wilson_lcb_at_2_cost'] is not None else None, 'percent')} "
            f"| {_fmt(row['win_rate_at_5_cost'], 'percent')} | {_fmt(100 * row['wilson_lcb_at_5_cost'] if row['wilson_lcb_at_5_cost'] is not None else None, 'percent')} "
            f"| {_fmt(row['profit_factor'])} / {_fmt(row['net_pnl'], 'money')} | "
            f"{_fmt(row['pf_at_3_cost'])} / {_fmt(row['net_at_3_cost'], 'money')} | "
            f"{_fmt(row['pf_at_5_cost'])} / {_fmt(row['net_at_5_cost'], 'money')} | "
            f"{_fmt(row['marked_drawdown'], 'money')} |"
        )
    lines += [
        "", "## Aggregate March-September", "",
        f"- Trades: {int(aggregate['trades']):,} ({_fmt(aggregate['trades_per_day'])} per eligible day)",
        f"- Active days: {int(aggregate['active_days'])}/{int(aggregate['eligible_days'])} ({_fmt(aggregate['active_day_pct'], 'percent')})",
        f"- $2 win rate / Wilson LCB: {_fmt(aggregate['win_rate'], 'percent')} / {_fmt(100 * aggregate['wilson_lcb_at_2_cost'] if aggregate['wilson_lcb_at_2_cost'] is not None else None, 'percent')}",
        f"- $5 win rate / Wilson LCB: {_fmt(aggregate['win_rate_at_5_cost'], 'percent')} / {_fmt(100 * aggregate['wilson_lcb_at_5_cost'] if aggregate['wilson_lcb_at_5_cost'] is not None else None, 'percent')}",
        f"- $2 net / PF / average: {_fmt(aggregate['net_pnl'], 'money')} / {_fmt(aggregate['profit_factor'])} / {_fmt(aggregate['average_trade'], 'money')}",
        f"- $3 net / PF: {_fmt(aggregate['net_at_3_cost'], 'money')} / {_fmt(aggregate['pf_at_3_cost'])}",
        f"- $5 net / PF: {_fmt(aggregate['net_at_5_cost'], 'money')} / {_fmt(aggregate['pf_at_5_cost'])}",
        f"- $2 marked DD / net-to-DD: {_fmt(aggregate['marked_drawdown'], 'money')} / {_fmt(aggregate['net_to_marked_drawdown'])}",
        f"- $5 marked DD / net-to-DD: {_fmt(aggregate['marked_dd_at_5_cost'], 'money')} / {_fmt(aggregate['net_to_marked_dd_at_5_cost'])}",
        f"- Net after best 1% of trades removed: {_fmt(aggregate['best_1pct_removed_net'], 'money')}",
        f"- Net after best five days removed: {_fmt(aggregate['best_5_days_removed_net'], 'money')}",
        f"- Five-day block-bootstrap daily-mean 5% LCB: {_fmt(aggregate['bootstrap_daily_mean_lcb'], 'money')}",
        f"- Positive full months at $2 / $5: {robustness['positive_full_months_at_2_cost']}/7 / {robustness['positive_full_months_at_5_cost']}/7",
        f"- Q2 / Q3 net at $5: {_fmt(robustness['q2_net_at_5_cost'], 'money')} / {_fmt(robustness['q3_net_at_5_cost'], 'money')}",
        f"- No consecutive losing months at $5: {'Yes' if robustness['no_two_consecutive_losing_months_at_5_cost'] else 'No'}",
        f"- Requested observed-100%-plus-cadence gate: {'PASS' if requested_passed else 'FAIL'}",
        f"- Research acceptance gate: {'PASS' if research_passed else 'FAIL'}",
        "", "### Frozen research checks", "",
    ]
    for name, passed in result["research_acceptance_gate"].items():
        lines.append(f"- {'PASS' if passed else 'FAIL'}: `{name}`")
    lines += [
        "", "## Precision versus cadence", "",
        "This frontier applies only an average-trades-per-eligible-day screen; it "
        "does not impose the walk-forward active-day or per-month coverage gates.", "",
        "| Period | Minimum average trades/day | Best config | Trades | Actual trades/day | Active days | $2 WR | $2 Wilson | $5 WR | $5 Wilson |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["precision_frontier"].loc[
        result["precision_frontier"].minimum_trades_per_day.gt(0)
    ].to_dict("records"):
        lines.append(
            f"| {row['period']} | {row['minimum_trades_per_day']:.1f} | {row['config_id'] or 'None'} | "
            f"{int(row['trades'])} | {_fmt(row['trades_per_day'])} | "
            f"{_fmt(row['active_day_pct'], 'percent')} | {_fmt(row['win_rate'], 'percent')} | "
            f"{_fmt(100 * row['wilson_lcb'] if row['wilson_lcb'] is not None else None, 'percent')} | "
            f"{_fmt(row['win_rate_at_5_cost'], 'percent')} | "
            f"{_fmt(100 * row['wilson_lcb_at_5_cost'] if row['wilson_lcb_at_5_cost'] is not None else None, 'percent')} |"
        )
    any_hundred = result["precision_frontier"].loc[
        result["precision_frontier"].minimum_trades_per_day.eq(0),
        "observed_100pct_wins",
    ].any()
    any_hundred_stress = result["precision_frontier"].loc[
        result["precision_frontier"].minimum_trades_per_day.eq(0),
        "observed_100pct_wins_at_5_cost",
    ].any()
    lines += [
        "",
        f"Any nonempty fixed configuration with a 100% observed win rate: {'Yes' if any_hundred else 'No'}.",
        f"Any nonempty fixed configuration with a 100% win rate at $5 total cost: {'Yes' if any_hundred_stress else 'No'}.",
        "", "## October partial monitor", "",
        f"October contains {int(monitor['eligible_days'])} eligible sessions and is not a full test month. "
        f"It produced {int(monitor['trades'])} trades, {_fmt(monitor['win_rate'], 'percent')} wins, "
        f"and {_fmt(monitor['net_pnl'], 'money')} net.", "",
        f"Artifact audit: {audit['status']} ({audit['passed']}/{audit['total']}).",
        "Lineage limitation: upstream output CSVs lack a complete signed output "
        "manifest. Exact inputs and executed sources are hashed before computation, "
        "verified unchanged at finalization, and independently reconciled, but this "
        "does not prove their original generation lineage.",
        "No account sizing, safeguard, broker connection, live order, paid data request, "
        "or claim of independent validation is part of this experiment.",
    ]
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(project: Path, output: Path, prepared: Path | None = None) -> Path:
    project, output = project.resolve(), output.resolve()
    prepared = _latest_prepared(project) if prepared is None else prepared.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    declared_inputs = declared_input_paths(project, prepared)
    declared_sources = executed_source_paths(project)
    input_hashes = hash_inventory(declared_inputs)
    live_source_hashes = hash_inventory(declared_sources)
    output.mkdir(parents=True)
    (output / "source").mkdir()
    started = time.perf_counter()
    print("Loading audited cached MNQ data; no provider or broker call", flush=True)
    pool, eligible_dates, provenance, input_paths = build_candidate_pool(project, prepared)
    if {
        name: path.resolve() for name, path in input_paths.items()
    } != {
        name: path.resolve() for name, path in declared_inputs.items()
    }:
        raise RuntimeError("computed input inventory differs from pre-hashed inventory")
    result = run_walk_forward(pool, eligible_dates)
    audit = audit_outputs(pool, eligible_dates, result, provenance)
    if audit["status"] != "PASS":
        failed = [item for item in audit["checks"] if not item["passed"]]
        raise RuntimeError(f"precision-frontier audit failed: {failed}")
    verify_inventory_unchanged(
        declared_inputs, input_hashes, label="input files"
    )
    verify_inventory_unchanged(
        declared_sources, live_source_hashes, label="executed source files"
    )

    export_pool = pool.copy()
    export_pool["marked_offsets"] = export_pool.marked_offsets.map(
        lambda values: json.dumps(list(values))
    )
    export_trades = result["trades"].copy()
    export_trades["marked_offsets"] = export_trades.marked_offsets.map(
        lambda values: json.dumps(list(values))
    )
    config_table().to_csv(output / "config_grid.csv", index=False)
    export_pool.to_csv(output / "candidates.csv", index=False)
    result["plans"].to_csv(output / "monthly_plans.csv", index=False)
    result["search"].to_csv(output / "monthly_search.csv", index=False)
    export_trades.to_csv(output / "walk_forward_trades.csv", index=False)
    result["monthly"].to_csv(output / "monthly_performance.csv", index=False)
    result["precision_board"].to_csv(output / "precision_cadence_board.csv", index=False)
    result["precision_frontier"].to_csv(output / "precision_frontier.csv", index=False)
    pd.DataFrame([
        {"period": "walk_forward_2026_03_09", **result["aggregate"]},
        {"period": "partial_monitor_2026_10", **result["monitor"]},
    ]).to_csv(output / "summary_performance.csv", index=False)
    pd.DataFrame({"session_date": eligible_dates}).to_csv(
        output / "common_eligible_dates.csv", index=False
    )
    (output / "audit.json").write_text(
        json.dumps(_clean(audit), indent=2, allow_nan=False), encoding="utf-8"
    )

    (output / "input_hashes.json").write_text(
        json.dumps(input_hashes, indent=2), encoding="utf-8"
    )
    payload = {
        "metadata": {
            "protocol": "mnq-precision-frontier-v1",
            "research_status": "retrospective monthly walk-forward; not independent validation",
            "burn_in": "2026-01 through 2026-02",
            "walk_forward_test": list(WALK_FORWARD_MONTHS),
            "partial_monitor": MONITOR_MONTH,
            "future_holdout_begins": "2026-10-14; not present in cache",
            "configurations": len(CONFIGS),
            "tuned_thresholds": TUNED_THRESHOLDS,
            "training_selection_policy": {
                "minimum_trades_per_day": AGGREGATE_MIN_TRADES_PER_DAY,
                "minimum_active_day_pct": AGGREGATE_MIN_ACTIVE_DAY_PCT,
                "minimum_trade_count": None,
                "minimum_250_trade_scope": "aggregate March-September evaluation only",
                "no_qualified_config_fallback": "BASELINE",
            },
            "candidate_base": "10m/1R volume>=1 trend plus 15:30-16:00 cash momentum",
            "contracts": 1,
            "round_trip_baseline_cost": 2.0,
            "stress_round_trip_cost": 5.0,
            "frozen_research_thresholds": {
                "aggregate_trades_per_day": AGGREGATE_MIN_TRADES_PER_DAY,
                "aggregate_active_day_pct": AGGREGATE_MIN_ACTIVE_DAY_PCT,
                "aggregate_minimum_trades": AGGREGATE_MIN_TRADES,
                "monthly_trades_per_day": MONTH_MIN_TRADES_PER_DAY,
                "monthly_active_day_pct": MONTH_MIN_ACTIVE_DAY_PCT,
                "monthly_minimum_trades": MONTH_MIN_TRADES,
                "win_rate_at_2_cost_pct": RESEARCH_MIN_WIN_RATE,
                "wilson_lcb_at_2_cost": RESEARCH_MIN_BASELINE_WILSON_LCB,
                "pf_at_2_cost": RESEARCH_MIN_BASELINE_PF,
                "average_trade_at_2_cost": RESEARCH_MIN_AVERAGE_TRADE,
                "pf_at_3_cost": RESEARCH_MIN_INTERMEDIATE_PF,
                "pf_at_5_cost": RESEARCH_MIN_STRESS_PF,
                "net_to_marked_dd_at_2_cost": RESEARCH_MIN_BASELINE_NET_TO_DD,
                "net_to_marked_dd_at_5_cost": RESEARCH_MIN_STRESS_NET_TO_DD,
                "positive_full_months_at_2_cost": RESEARCH_MIN_POSITIVE_MONTHS_BASELINE,
                "positive_full_months_at_5_cost": RESEARCH_MIN_POSITIVE_MONTHS_STRESS,
                "bootstrap_block_days": BOOTSTRAP_BLOCK_DAYS,
                "bootstrap_samples": BOOTSTRAP_SAMPLES,
            },
            "input_and_source_hashes_verified_unchanged": True,
            "lineage_limitation": provenance["lineage_limitation"],
            "runtime_seconds": time.perf_counter() - started,
        },
        "provenance": provenance,
        "input_hashes": input_hashes,
        "aggregate": result["aggregate"],
        "monitor": result["monitor"],
        "aggregate_gate": result["aggregate_gate"],
        "monthly_gate": result["monthly_gate"],
        "requested_100pct_gate": result["requested_100pct_gate"],
        "research_acceptance_gate": result["research_acceptance_gate"],
        "robustness_diagnostics": result["robustness_diagnostics"],
        "precision_frontier": result["precision_frontier"].to_dict("records"),
        "audit": audit,
    }
    (output / "results.json").write_text(
        json.dumps(_clean(payload), indent=2, allow_nan=False), encoding="utf-8"
    )
    for source in declared_sources.values():
        shutil.copy2(source, output / "source" / source.name)
    source_hashes = {
        name: record["sha256"] for name, record in live_source_hashes.items()
    }
    (output / "source_hashes.json").write_text(
        json.dumps(source_hashes, indent=2), encoding="utf-8"
    )
    write_report(output, result, audit)
    verify_inventory_unchanged(
        declared_inputs, input_hashes, label="input files at finalization"
    )
    verify_inventory_unchanged(
        declared_sources, live_source_hashes,
        label="executed source files at finalization",
    )
    print(f"REPORT {output / 'RESULTS.md'}", flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.project, args.output, args.prepared)


if __name__ == "__main__":
    main()

