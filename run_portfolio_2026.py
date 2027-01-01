"""Run the frozen 2026 five-regime MGC portfolio from local caches only.

This command never downloads data, connects to a broker, or places an order.
It builds every causal signal with the full cached history for warmup, then
starts a fresh account at the frozen 2026 execution boundary.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time
import traceback
from typing import Any

import numpy as np
import pandas as pd

from cycle01_report import calendar_tables, clean_json, research_metrics
from portfolio_report import assess_portfolio, write_portfolio_reports
from portfolio_risk import TieredPortfolioRiskPolicy
from portfolio_strategy import COMPONENTS, EXPERIMENT_ID, build_portfolio
from position_risk import RiskPolicy
from research_log import append_event, verify_log
from run_strategy_suite import PREPARED as DEFAULT_PREPARED
from suite_coverage import build_coverage
from suite_data import digest, load_market
from suite_engine import ExecutionData, run_candidate
from suite_period import select_period, slice_candidate, slice_coverage


SPEC_REL = Path("research/specs/PORTFOLIO_2026_REGIME5_V1.json")
LOG_REL = Path("research/experiment_log.jsonl")
EXPECTED_SPEC_SHA256 = "88e7725c5c17316ba315f5a08a594f0ad85a6e578ab29326b73669c4bc48e1e5"
START_INCLUSIVE = "2026-01-01"
END_EXCLUSIVE = "2026-10-14"
COMMISSION = 1.0
BASELINE_SLIPPAGE = 0.1
STRESS_SLIPPAGE = 0.3
PROFIT_TARGET = 26_250.0
STARTING_EQUITY = 25_000.0

# All local Python inputs that can affect construction, execution, accounting,
# reporting, or the frozen identity.  Data-file digests live in market["audit"].
SOURCE_FILES = (
    SPEC_REL,
    Path("run_portfolio_2026.py"),
    Path("portfolio_strategy.py"),
    Path("portfolio_risk.py"),
    Path("portfolio_report.py"),
    Path("candidate_a.py"),
    Path("candidate_b.py"),
    Path("reversal_a.py"),
    Path("reversal_b.py"),
    Path("suite_engine.py"),
    Path("suite_data.py"),
    Path("suite_coverage.py"),
    Path("suite_period.py"),
    Path("cycle01_report.py"),
    Path("position_risk.py"),
    Path("ict_backtest.py"),
    Path("risk.py"),
    Path("research_log.py"),
    Path("run_strategy_suite.py"),
    Path("suite_report.py"),
)


def _sha256(path: Path) -> str:
    return digest(Path(path))


def _read_spec(path: Path) -> tuple[dict[str, Any], str]:
    raw = Path(path).read_bytes()
    spec_hash = hashlib.sha256(raw).hexdigest()
    if spec_hash != EXPECTED_SPEC_SHA256:
        raise ValueError(
            "Frozen portfolio specification hash mismatch: "
            f"expected {EXPECTED_SPEC_SHA256}, found {spec_hash}"
        )
    spec = json.loads(raw.decode("utf-8-sig"))
    _validate_spec(spec)
    return spec, spec_hash


def _validate_spec(spec: dict[str, Any]) -> None:
    """Reject code/spec drift before any performance is computed."""
    if spec.get("experiment_id") != EXPERIMENT_ID:
        raise ValueError("Frozen specification experiment_id differs from the portfolio code")
    if spec.get("status") != "FROZEN_BEFORE_COMBINED_EXECUTION":
        raise ValueError("Portfolio specification was not frozen before combined execution")
    period = spec.get("evaluation_period", {})
    if (period.get("start_inclusive") != START_INCLUSIVE + "T00:00:00Z" or
            period.get("end_exclusive") != END_EXCLUSIVE + "T00:00:00Z"):
        raise ValueError("Runner period differs from the frozen specification")
    component_ids = [item.get("strategy_id") for item in spec.get("components", [])]
    if component_ids != list(COMPONENTS):
        raise ValueError("Runner component order differs from the frozen specification")
    execution = spec.get("execution", {})
    if (float(execution.get("commission_per_contract_per_side", -1)) != COMMISSION or
            float(execution.get("baseline_slippage_points_per_side", -1)) != BASELINE_SLIPPAGE or
            float(execution.get("stress_slippage_points_per_side", -1)) != STRESS_SLIPPAGE):
        raise ValueError("Runner costs differ from the frozen specification")
    router = spec.get("router", {})
    if int(router.get("shared_session_entry_cap", -1)) != 3:
        raise ValueError("Runner shared entry cap differs from the frozen specification")
    safeguard = spec.get("tiered_safeguard", {})
    policy = TieredPortfolioRiskPolicy()
    if (float(safeguard.get("daily_loss_dollars", -1)) != policy.daily_loss or
            float(safeguard.get("emergency_buffer_dollars", -1)) != policy.account_buffer or
            int(safeguard.get("max_contracts", -1)) != policy.max_contracts or
            policy.lock_threshold != 25_100.0):
        raise ValueError("Tiered safeguard differs from the frozen specification")
    frozen_tiers = safeguard.get("tiers", [])
    coded_tiers = {tier["name"]: tier for tier in policy.settings()["tiers"]}
    tier_order = ["locked_growth_2", "locked_growth_1", "green", "yellow", "orange", "red"]
    if [tier.get("name") for tier in frozen_tiers] != tier_order:
        raise ValueError("Frozen safeguard tier order or membership changed")
    expected_conditions = {
        "locked_growth_2": "floor locked at $25,100 and cushion at least $2,000",
        "locked_growth_1": "floor locked at $25,100 and cushion at least $1,500",
        "green": "cushion at least $800",
        "yellow": "cushion at least $600 and below $800",
        "orange": "cushion at least $400 and below $600",
        "red": "cushion below $400",
    }
    coded_boundaries = {
        "red": policy.red_boundary,
        "yellow": policy.yellow_boundary,
        "green": policy.green_boundary,
        "locked_growth_1": policy.locked_growth_1_boundary,
        "locked_growth_2": policy.locked_growth_2_boundary,
    }
    expected_boundaries = {
        "red": 400.0, "yellow": 600.0, "green": 800.0,
        "locked_growth_1": 1_500.0, "locked_growth_2": 2_000.0,
    }
    if coded_boundaries != expected_boundaries:
        raise ValueError("Coded safeguard activation boundaries changed")
    for tier in frozen_tiers:
        if tier.get("condition") != expected_conditions[tier["name"]]:
            raise ValueError(f"Frozen {tier['name']} activation condition changed")
        coded = coded_tiers[tier["name"]]
        expected = (
            float(tier["equity_fraction"]),
            float(tier["cushion_fraction"]),
            float(tier["absolute_cap_dollars"]),
        )
        actual = (
            float(coded["equity_fraction"]),
            float(coded["allowance_fraction"]),
            float(coded["absolute_cap_dollars"]),
        )
        if actual != expected:
            raise ValueError(f"Coded {tier['name']} tier differs from the frozen specification")


def _registration(log_path: Path, spec_hash: str) -> dict[str, Any]:
    events = verify_log(log_path)
    registered = [event for event in events
                  if event["experiment_id"] == EXPERIMENT_ID
                  and event["event_type"] == "REGISTERED"]
    terminal = [event for event in events
                if event["experiment_id"] == EXPERIMENT_ID
                and event["event_type"] in {"COMPLETED", "FAILED"}]
    if len(registered) != 1:
        raise ValueError("Portfolio run requires exactly one verified REGISTERED event")
    if terminal:
        raise ValueError("Portfolio experiment already has a terminal research-log event")
    event = registered[0]
    if event["spec_sha256"].lower() != spec_hash.lower():
        raise ValueError("Frozen specification hash differs from its registration")
    if Path(event["spec_path"]).as_posix() != SPEC_REL.as_posix():
        raise ValueError("Frozen specification path differs from its registration")
    return event


def _git(root: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args], cwd=root, check=True, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _git_snapshot(root: Path) -> dict[str, Any]:
    unstaged = _git(root, "diff", "--no-ext-diff", "--binary")
    staged = _git(root, "diff", "--cached", "--no-ext-diff", "--binary")
    return {
        "head": _git(root, "rev-parse", "HEAD"),
        "branch": _git(root, "branch", "--show-current"),
        "status_short": _git(root, "status", "--short"),
        "unstaged_diff_sha256": hashlib.sha256((unstaged or "").encode()).hexdigest(),
        "staged_diff_sha256": hashlib.sha256((staged or "").encode()).hexdigest(),
        "note": "Executable source hashes identify the exact inputs; the working tree was not reset.",
    }


def _source_snapshot(root: Path) -> dict[str, dict[str, Any]]:
    paths = list(SOURCE_FILES)
    if len(paths) != len(set(paths)):
        raise AssertionError("SOURCE_FILES contains a duplicate")
    missing = [path.as_posix() for path in paths if not (root / path).is_file()]
    if missing:
        raise FileNotFoundError(f"Executable source file(s) missing: {missing}")
    return {
        path.as_posix(): {
            "sha256": _sha256(root / path),
            "bytes": (root / path).stat().st_size,
        }
        for path in paths
    }


def _slice_indexed(frame: pd.DataFrame, period: dict[str, Any]) -> pd.DataFrame:
    left = pd.Timestamp(period["start_inclusive"])
    right = pd.Timestamp(period["end_exclusive"])
    return frame.loc[(frame.index >= left) & (frame.index < right)].copy()


def _slice_portfolio(portfolio: dict[str, Any], period: dict[str, Any]) -> dict[str, Any]:
    """Slice execution intents after all builders have seen full warmup history."""
    scoped = slice_candidate(portfolio, period)
    audit = _slice_indexed(portfolio["suppression_audit"], period)
    components = {
        strategy_id: slice_candidate(candidate, period)
        for strategy_id, candidate in portfolio["components"].items()
    }
    conflicts = list(audit.groupby(level=0, sort=True)) if not audit.empty else []
    period_diagnostics = {
        "component_intents": {
            sid: len(candidate["signals"]) for sid, candidate in components.items()
        },
        "total_component_intents": sum(len(candidate["signals"])
                                       for candidate in components.values()),
        "selected_intents": len(scoped["signals"]),
        "suppressed_intents": int((audit.get("disposition") == "suppressed").sum())
        if not audit.empty else 0,
        "opposite_conflict_timestamps": sum(
            group["side"].nunique() > 1 for _, group in conflicts
        ),
        "same_direction_conflict_timestamps": sum(
            len(group) > 1 and group["side"].nunique() == 1 for _, group in conflicts
        ),
        "missing_entry_open_intents": int(
            (audit.get("planning_status") == "missing_entry_open").sum()
        ) if not audit.empty else 0,
        "invalid_planned_loss_intents": int(
            (~audit["planning_status"].isin(("planned", "missing_entry_open"))).sum()
        ) if not audit.empty else 0,
        "shared_session_entry_cap": 3,
        "builder_diagnostics_scope": "Selected 2026 execution period; full-history values retained separately",
        "full_history_router_diagnostics": clean_json(portfolio.get("diagnostics", {})),
    }
    selected_audit = (int((audit["disposition"] == "selected").sum())
                      if not audit.empty else 0)
    if (period_diagnostics["total_component_intents"] != len(audit) or
            period_diagnostics["selected_intents"] != selected_audit or
            len(audit) != (period_diagnostics["selected_intents"] +
                           period_diagnostics["suppressed_intents"])):
        raise ValueError("Period router intent, selection, and suppression counts do not reconcile")
    scoped["suppression_audit"] = audit
    scoped["components"] = components
    scoped["diagnostics"] = period_diagnostics
    scoped["component_diagnostics"] = {
        sid: dict(candidate.get("diagnostics", {})) for sid, candidate in components.items()
    }
    return scoped


def _compact_result(result: dict[str, Any]) -> dict[str, Any]:
    return clean_json({key: value for key, value in result.items()
                       if key not in {"trades", "marks", "path", "risk_suppression_audit"}})


def _annotate_closed_equity_marker(
    result: dict[str, Any], target: float = PROFIT_TARGET,
) -> dict[str, Any]:
    """Report the first closed-equity marker hit without stopping the run.

    The marker is descriptive.  Ending an account when it first reaches
    $26,250 would prevent the frozen post-lock tiers at $26,600 and $27,100
    from ever being exercised and would contradict the specification's demand
    that the marker be reported separately from the portfolio screen.
    """
    hits = [trade for trade in result.get("trades", [])
            if float(trade.get("final_equity", float("-inf"))) >= target]
    result["profit_target"] = float(target)
    result["target_reached"] = bool(hits)
    result["target_reached_time"] = hits[0]["exit_time"] if hits else None
    return result


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(clean_json(value), indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


def _write_records(path: Path, records: Any) -> None:
    frame = records.copy() if isinstance(records, pd.DataFrame) else pd.DataFrame(records or [])
    frame.to_csv(path, index=False)


def _write_run(output: Path, run_id: str, result: dict[str, Any]) -> None:
    folder = output / "runs"
    folder.mkdir(exist_ok=True)
    _write_records(folder / f"{run_id}-trades.csv", result.get("trades", []))
    _write_records(folder / f"{run_id}-marks.csv", result.get("marks", []))
    _write_records(folder / f"{run_id}-path.csv", result.get("path", []))
    _write_records(
        folder / f"{run_id}-protection-events.csv",
        result.get("protection_events", []),
    )
    _write_records(
        folder / f"{run_id}-risk-suppressions.csv",
        result.get("risk_suppression_audit", []),
    )
    _write_json(folder / f"{run_id}-diagnostics.json", _compact_result(result))


def _processed_dates(eligible_dates: set[str], result: dict[str, Any]) -> set[str]:
    last = pd.Timestamp(result["last_processed"]).tz_convert("America/New_York")
    last_date = last.strftime("%Y-%m-%d")
    return {str(day) for day in eligible_dates if str(day) <= last_date}


def _metric_row(
    run_id: str,
    result: dict[str, Any],
    *,
    scope: str,
    strategy: str,
    mode: str,
    risk_profile: str,
    slippage: float,
    eligible_dates: set[str],
) -> dict[str, Any]:
    processed_dates = _processed_dates(eligible_dates, result)
    month_count = len({day[:7] for day in processed_dates})
    metrics = research_metrics(result, month_count)
    if metrics.get("accounting_reconciled") is not True:
        raise ValueError(f"Trade/cash accounting did not reconcile for {run_id}")
    diagnostics = clean_json(result.get("diagnostics", {}))
    return clean_json({
        "run_id": run_id,
        "scope": scope,
        "strategy": strategy,
        "mode": mode,
        "risk_profile": risk_profile,
        "slippage": slippage,
        "commission_per_contract_per_side": COMMISSION,
        "eligible_days": len(eligible_dates),
        "eligible_days_processed": len(processed_dates),
        "eligible_months_processed": month_count,
        **metrics,
        "loss_threshold": result.get("loss_threshold"),
        "stop_time": result.get("stop_time"),
        "protection_events": len(result.get("protection_events", [])),
        "target_reached_time": result.get("target_reached_time"),
        "entry_signals": diagnostics.get("entry_signals", 0),
        "position_busy": diagnostics.get("position_busy", 0),
        "session_entry_cap": diagnostics.get("session_entry_cap", 0),
        "skipped_risk": diagnostics.get("skipped_risk", 0),
        "rejected_data_signals": diagnostics.get("rejected_data_signals", 0),
        "diagnostics": diagnostics,
    })


def _strategy_contribution(
    trades: list[dict[str, Any]], eligible_dates: set[str], selected_signals: pd.DataFrame,
) -> pd.DataFrame:
    frame = pd.DataFrame(trades)
    if not frame.empty:
        if "strategy_id" not in frame:
            raise ValueError("Combined trades are missing portfolio strategy attribution")
        unknown = set(frame["strategy_id"].astype(str)).difference(COMPONENTS)
        if unknown:
            raise ValueError(f"Combined trades contain unknown strategy attribution: {sorted(unknown)}")
    rows = []
    months = len({day[:7] for day in eligible_dates})
    for strategy_id in COMPONENTS:
        chosen = (frame.loc[frame["strategy_id"] == strategy_id].copy()
                  if not frame.empty and "strategy_id" in frame else pd.DataFrame())
        metrics = research_metrics(chosen, months)
        signal_dates = selected_signals.index.tz_convert("America/New_York").strftime("%Y-%m-%d")
        strategy_mask = selected_signals["strategy_id"] == strategy_id
        rows.append({
            "strategy": strategy_id,
            "regime": COMPONENTS[strategy_id]["regime_id"],
            "router_selected_intents": int(strategy_mask.sum()),
            "eligible_router_selected_intents": int(
                (strategy_mask & pd.Index(signal_dates).isin(eligible_dates)).sum()
            ),
            "filled_trades": metrics["trades"],
            "wins": metrics["wins"],
            "losses": metrics["losses"],
            "win_rate": metrics["win_rate"],
            "average_net_trade": metrics["average_net_trade"],
            "profit_factor": metrics["profit_factor"],
            "net_pnl": metrics["net_pnl"],
            "commissions": metrics["commissions"],
            "slippage_dollars": metrics["slippage_dollars"],
            "total_modeled_costs": metrics["total_modeled_costs"],
            "ledger_accounting_reconciled": metrics["accounting_reconciled"],
        })
    result = pd.DataFrame(clean_json(rows))
    if int(result["filled_trades"].sum()) != len(frame):
        raise ValueError("Strategy contribution trade counts do not reconcile")
    return result


def _router_summary(
    audit: pd.DataFrame, result: dict[str, Any], builder_diagnostics: dict[str, Any],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if not audit.empty:
        grouped = audit.groupby(["disposition", "reason"], dropna=False, sort=True).size()
        rows.extend({
            "stage": "simultaneous_intent_router",
            "event": str(reason),
            "disposition": str(disposition),
            "count": int(count),
        } for (disposition, reason), count in grouped.items())
    rows.extend([
        {"stage": "simultaneous_intent_router", "event": "opposite_conflict_timestamps",
         "disposition": "timestamp_summary",
         "count": int(builder_diagnostics.get("opposite_conflict_timestamps", 0))},
        {"stage": "simultaneous_intent_router", "event": "same_direction_conflict_timestamps",
         "disposition": "timestamp_summary",
         "count": int(builder_diagnostics.get("same_direction_conflict_timestamps", 0))},
    ])
    diagnostics = result.get("diagnostics", {})
    for key in ("position_busy", "session_entry_cap", "direction_entry_cap",
                "outside_entry_window", "repeated_event_attempt", "missing_entry_minute"):
        rows.append({
            "stage": "shared_execution_engine",
            "event": key,
            "disposition": "suppressed_or_unfilled",
            "count": int(diagnostics.get(key, 0)),
        })
    return pd.DataFrame(rows)


def _tier_summary(result: dict[str, Any], policy: TieredPortfolioRiskPolicy) -> pd.DataFrame:
    frame = pd.DataFrame(result.get("trades", []))
    suppressed = pd.DataFrame(result.get("risk_suppression_audit", []))
    declared_names = {tier["name"] for tier in policy.settings()["tiers"]}
    if not frame.empty:
        if "risk_tier" not in frame:
            raise ValueError("Tiered-account trades are missing risk-tier attribution")
        unknown = set(frame["risk_tier"].astype(str)).difference(
            declared_names
        )
        if unknown:
            raise ValueError(f"Tiered-account trades contain unknown tiers: {sorted(unknown)}")
    if not suppressed.empty:
        if "risk_tier" not in suppressed:
            raise ValueError("Tiered risk suppressions are missing risk-tier attribution")
        unknown = set(suppressed["risk_tier"].astype(str)).difference(declared_names)
        if unknown:
            raise ValueError(f"Tiered risk suppressions contain unknown tiers: {sorted(unknown)}")
    rows = []
    for declared in policy.settings()["tiers"]:
        name = declared["name"]
        selected = (frame.loc[frame["risk_tier"] == name]
                    if not frame.empty and "risk_tier" in frame else pd.DataFrame())
        rows.append({
            "kind": "filled_entries",
            "risk_tier": name,
            "count": len(selected),
            "minimum_quantity": (int(selected["quantity"].min()) if len(selected) else None),
            "maximum_quantity": (int(selected["quantity"].max()) if len(selected) else None),
            "average_quantity": (float(selected["quantity"].mean()) if len(selected) else None),
            "planned_stop_loss": (float(selected["planned_stop_loss"].sum())
                                  if len(selected) and "planned_stop_loss" in selected else 0.0),
            "net_pnl": (float(selected["net_dollars"].sum())
                        if len(selected) and "net_dollars" in selected else 0.0),
            "tier_cap": declared["absolute_cap_dollars"],
            "equity_fraction": declared["equity_fraction"],
            "cushion_fraction": declared["allowance_fraction"],
        })
        rejected = (suppressed.loc[suppressed["risk_tier"] == name]
                    if not suppressed.empty else pd.DataFrame())
        reason_counts = (rejected["reason"].astype(str).value_counts().sort_index().to_dict()
                         if len(rejected) else {})
        strategy_counts = (rejected["strategy_id"].fillna("unattributed").astype(str)
                           .value_counts().sort_index().to_dict()
                           if len(rejected) and "strategy_id" in rejected else {})
        rows.append({
            "kind": "risk_suppression",
            "risk_tier": name,
            "count": len(rejected),
            "reason_counts": reason_counts,
            "strategy_counts": strategy_counts,
            "minimum_budget": (float(rejected["risk_budget"].min())
                               if len(rejected) else None),
            "maximum_budget": (float(rejected["risk_budget"].max())
                               if len(rejected) else None),
            "minimum_one_contract_loss": (
                float(rejected["planned_one_contract_loss"].min())
                if len(rejected) else None
            ),
            "maximum_one_contract_loss": (
                float(rejected["planned_one_contract_loss"].max())
                if len(rejected) else None
            ),
        })
    protection_counts = Counter(
        str(item.get("reason", "unknown")) for item in result.get("protection_events", [])
    )
    for reason, count in sorted(protection_counts.items()):
        rows.append({
            "kind": "protection_event", "risk_tier": None,
            "count": int(count), "note": reason,
        })
    rows.append({
        "kind": "account_outcome",
        "risk_tier": None,
        "count": len(frame),
        "final_equity": result.get("final_equity"),
        "active_loss_floor": result.get("loss_threshold"),
        "hard_breach": bool(result.get("breach")),
        "permanently_disabled": bool(result.get("permanently_disabled")),
        "target_reached": bool(result.get("target_reached")),
    })
    output = pd.DataFrame(clean_json(rows))
    filled = output.loc[output["kind"] == "filled_entries", "count"].sum()
    skipped = output.loc[output["kind"] == "risk_suppression", "count"].sum()
    if int(filled) != len(frame):
        raise ValueError("Tier summary entry counts do not reconcile")
    if (int(skipped) != len(suppressed) or
            len(suppressed) != int(result.get("diagnostics", {}).get("skipped_risk", 0))):
        raise ValueError("Tier summary risk suppressions do not reconcile")
    return output


def _coverage_summary(coverage: pd.DataFrame) -> dict[str, Any]:
    accepted = int(coverage["eligible"].astype(bool).sum())
    total = len(coverage)
    return {
        "candidate_weekdays": total,
        "accepted_days": accepted,
        "excluded_days": total - accepted,
        "acceptance_percent": 100.0 * accepted / total if total else None,
        "expected_minutes_per_day": 721,
        "requirement": (
            "All 721 minute opens from 02:00 through 14:00 New York inclusive, "
            "one eligible contract/segment, and no flagged or ineligible minute."
        ),
        "bias": (
            "Retrospective future-window qualification; applied identically to every "
            "component and combined run."
        ),
    }


def run(root: Path, output: Path, prepared: Path = DEFAULT_PREPARED) -> Path:
    started = time.perf_counter()
    root = Path(root).resolve()
    output = Path(output).resolve()
    spec, spec_hash = _read_spec(root / SPEC_REL)
    log_path = root / LOG_REL
    registration = _registration(log_path, spec_hash)
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")
    output.mkdir(parents=True, exist_ok=False)
    terminal_record = None
    try:
        initial_sources = _source_snapshot(root)
        prepared_path = Path(prepared)
        if not prepared_path.is_absolute():
            prepared_path = root / prepared_path
        prepared_path = prepared_path.resolve()
        if not prepared_path.is_dir():
            raise FileNotFoundError(f"Prepared cache directory does not exist: {prepared_path}")

        print("Loading verified cached data; no network request", flush=True)
        market = load_market(root, prepared_path)
        # Full history reaches every component builder before execution is gated.
        full_portfolio = build_portfolio(market)
        execution_minute, period = select_period(
            market["minute"], START_INCLUSIVE, END_EXCLUSIVE,
        )
        portfolio = _slice_portfolio(full_portfolio, period)
        coverage = slice_coverage(build_coverage(market["minute"]), period)
        eligible_dates = set(coverage.loc[coverage["eligible"].astype(bool), "date"].astype(str))
        if not eligible_dates:
            raise ValueError("Common 2026 coverage accepted no dates")

        coverage.to_csv(output / "coverage.csv", index=False)
        coverage.loc[~coverage["eligible"].astype(bool)].to_csv(
            output / "excluded_days.csv", index=False,
        )
        signal_folder = output / "signals"
        signal_folder.mkdir()
        portfolio["signals"].to_csv(
            signal_folder / "portfolio.csv", index_label="prospective_fill_time",
        )
        for strategy_id, candidate in portfolio["components"].items():
            candidate["signals"].to_csv(
                signal_folder / f"{strategy_id}.csv",
                index_label="prospective_fill_time",
            )
        portfolio["suppression_audit"].to_csv(
            output / "router_suppression_audit.csv",
            index_label="prospective_fill_time",
        )
        _write_json(output / "strategy_configs.json", {
            "portfolio": portfolio["config"],
            "components": {sid: candidate["config"]
                           for sid, candidate in portfolio["components"].items()},
        })
        _write_json(output / "builder_diagnostics.json", {
            "portfolio": portfolio["diagnostics"],
            "components": portfolio["component_diagnostics"],
        })

        data = ExecutionData(execution_minute)
        print(
            f"2026 common coverage: {len(eligible_dates)}/{len(coverage)} weekdays accepted",
            flush=True,
        )

        # This diagnostic deliberately ignores the retrospective eligibility
        # gate and is preserved even when a missing minute makes it fail.
        strict = run_candidate(
            data, portfolio, mode="research", commission=COMMISSION,
            slippage=BASELINE_SLIPPAGE, capture_path=True,
        )
        _write_run(output, "strict-unfiltered-portfolio-baseline", strict)
        _write_json(output / "strict_unfiltered_diagnostic.json", _compact_result(strict))
        print(f"Strict unfiltered portfolio diagnostic: {strict['status']}", flush=True)

        performance_rows: list[dict[str, Any]] = []
        component_results: dict[str, dict[str, dict[str, Any]]] = {}
        for strategy_id, candidate in portfolio["components"].items():
            baseline = run_candidate(
                data, candidate, mode="research", commission=COMMISSION,
                slippage=BASELINE_SLIPPAGE, eligible_dates=eligible_dates,
                capture_path=True,
            )
            stress = run_candidate(
                data, candidate, mode="research", commission=COMMISSION,
                slippage=STRESS_SLIPPAGE, eligible_dates=eligible_dates,
                capture_path=True,
            )
            component_results[strategy_id] = {"baseline": baseline, "stress": stress}
            for label, result, slip in (
                ("baseline", baseline, BASELINE_SLIPPAGE),
                ("stress", stress, STRESS_SLIPPAGE),
            ):
                run_id = f"component-{strategy_id}-research-{label}"
                performance_rows.append(_metric_row(
                    run_id, result, scope="component", strategy=strategy_id,
                    mode="research", risk_profile="fixed_one_contract",
                    slippage=slip, eligible_dates=eligible_dates,
                ))
                _write_run(output, run_id, result)

        combined_baseline = run_candidate(
            data, portfolio, mode="research", commission=COMMISSION,
            slippage=BASELINE_SLIPPAGE, eligible_dates=eligible_dates,
            capture_path=True,
        )
        combined_stress = run_candidate(
            data, portfolio, mode="research", commission=COMMISSION,
            slippage=STRESS_SLIPPAGE, eligible_dates=eligible_dates,
            capture_path=True,
        )
        combined_runs = (
            ("portfolio-research-baseline", combined_baseline, BASELINE_SLIPPAGE),
            ("portfolio-research-stress", combined_stress, STRESS_SLIPPAGE),
        )
        for run_id, result, slip in combined_runs:
            performance_rows.append(_metric_row(
                run_id, result, scope="portfolio", strategy="PORTFOLIO",
                mode="research", risk_profile="fixed_one_contract",
                slippage=slip, eligible_dates=eligible_dates,
            ))
            _write_run(output, run_id, result)

        conservative_policy = RiskPolicy()
        conservative = _annotate_closed_equity_marker(run_candidate(
            data, portfolio, mode="protected", commission=COMMISSION,
            slippage=BASELINE_SLIPPAGE, eligible_dates=eligible_dates,
            risk_policy=conservative_policy, capture_path=True,
        ))
        conservative_id = "portfolio-protected-conservative-baseline"
        performance_rows.append(_metric_row(
            conservative_id, conservative, scope="portfolio", strategy="PORTFOLIO",
            mode="protected", risk_profile="conservative",
            slippage=BASELINE_SLIPPAGE, eligible_dates=eligible_dates,
        ))
        _write_run(output, conservative_id, conservative)

        tiered_policy = TieredPortfolioRiskPolicy()
        tiered_baseline = _annotate_closed_equity_marker(run_candidate(
            data, portfolio, mode="protected", commission=COMMISSION,
            slippage=BASELINE_SLIPPAGE, eligible_dates=eligible_dates,
            risk_policy=tiered_policy, capture_path=True,
        ))
        tiered_stress = _annotate_closed_equity_marker(run_candidate(
            data, portfolio, mode="protected", commission=COMMISSION,
            slippage=STRESS_SLIPPAGE, eligible_dates=eligible_dates,
            risk_policy=tiered_policy, capture_path=True,
        ))
        for run_id, result, slip in (
            ("portfolio-protected-tiered-baseline", tiered_baseline, BASELINE_SLIPPAGE),
            ("portfolio-protected-tiered-stress", tiered_stress, STRESS_SLIPPAGE),
        ):
            performance_rows.append(_metric_row(
                run_id, result, scope="portfolio", strategy="PORTFOLIO",
                mode="protected", risk_profile="tiered_portfolio_2026_regime5",
                slippage=slip, eligible_dates=eligible_dates,
            ))
            _write_run(output, run_id, result)

        performance = pd.DataFrame(performance_rows)
        performance.to_csv(output / "performance.csv", index=False)
        _write_json(output / "performance.json", performance.to_dict("records"))

        monthly, yearly = calendar_tables(
            combined_baseline["trades"], eligible_dates,
            path=combined_baseline.get("path"),
        )
        monthly.to_csv(output / "monthly.csv", index=False)
        yearly.to_csv(output / "yearly.csv", index=False)
        tiered_dates = _processed_dates(eligible_dates, tiered_baseline)
        tiered_monthly, tiered_yearly = calendar_tables(
            tiered_baseline["trades"], tiered_dates,
            path=tiered_baseline.get("path"),
        )
        tiered_monthly.to_csv(output / "tiered_monthly.csv", index=False)
        tiered_yearly.to_csv(output / "tiered_yearly.csv", index=False)

        contribution = _strategy_contribution(
            combined_baseline["trades"], eligible_dates, portfolio["signals"],
        )
        router = _router_summary(
            portfolio["suppression_audit"], combined_baseline,
            portfolio["diagnostics"],
        )
        tiers = _tier_summary(tiered_baseline, tiered_policy)
        contribution.to_csv(output / "strategy_contribution.csv", index=False)
        router.to_csv(output / "router_summary.csv", index=False)
        tiers.to_csv(output / "tier_summary.csv", index=False)
        _write_json(output / "strategy_contribution.json", contribution.to_dict("records"))
        _write_json(output / "router_summary.json", router.to_dict("records"))
        _write_json(output / "tier_summary.json", tiers.to_dict("records"))

        assessment = assess_portfolio(performance.to_dict("records"))
        final_sources = _source_snapshot(root)
        if final_sources != initial_sources:
            raise RuntimeError("Executable source files changed while the portfolio was running")

        metadata = {
            "experiment_id": EXPERIMENT_ID,
            "evidence_status": spec["evidence_status"],
            "specification": {
                "path": SPEC_REL.as_posix(),
                "sha256": spec_hash,
                "registration_record_hash": registration["record_hash"],
                "status": spec["status"],
            },
            "period": period,
            "data_audit": market["audit"],
            "coverage": _coverage_summary(coverage),
            "portfolio_config": portfolio["config"],
            "component_configs": {
                sid: candidate["config"] for sid, candidate in portfolio["components"].items()
            },
            "builder_diagnostics": {
                "portfolio": portfolio["diagnostics"],
                "components": portfolio["component_diagnostics"],
            },
            "strict_unfiltered_diagnostic": _compact_result(strict),
            "costs": {
                "commission_per_contract_per_side": COMMISSION,
                "baseline_slippage_points_per_side": BASELINE_SLIPPAGE,
                "stress_slippage_points_per_side": STRESS_SLIPPAGE,
                "dollars_per_point_per_contract": 10.0,
            },
            "account_models": {
                "conservative": conservative_policy.settings(),
                "tiered": tiered_policy.settings(),
                "starting_equity": STARTING_EQUITY,
                "initial_loss_floor": 24_000.0,
                "floor_cap": 25_100.0,
                "closed_equity_research_marker": PROFIT_TARGET,
                "marker_behavior": (
                    "Reporting only; the first qualifying closed trade is recorded and "
                    "execution continues through the full period."
                ),
            },
            "source_files": initial_sources,
            "source_snapshot_timing": (
                "Hashed before market loading and verified unchanged after every calculation"
            ),
            "git": _git_snapshot(root),
            "software": {"numpy": np.__version__, "pandas": pd.__version__},
            "runtime_seconds": time.perf_counter() - started,
            "interpretation": (
                "Previously viewed 2026 construction data; mechanics evidence only, "
                "not untouched validation, pass-probability evidence, or live authorization."
            ),
        }
        artifacts = {
            "dashboard": "dashboard.html",
            "narrative": "RESULTS.md",
            "performance": "performance.csv",
            "monthly": "monthly.csv",
            "yearly": "yearly.csv",
            "tiered_monthly": "tiered_monthly.csv",
            "tiered_yearly": "tiered_yearly.csv",
            "coverage": "coverage.csv",
            "excluded_days": "excluded_days.csv",
            "signals": "signals/",
            "router_audit": "router_suppression_audit.csv",
            "strategy_contribution": "strategy_contribution.csv",
            "router_summary": "router_summary.csv",
            "tier_summary": "tier_summary.csv",
            "trades_marks_paths_and_diagnostics": "runs/",
        }
        results = {
            "experiment_id": EXPERIMENT_ID,
            "assessment": assessment,
            "performance": clean_json(performance.to_dict("records")),
            "monthly": clean_json(monthly.to_dict("records")),
            "yearly": clean_json(yearly.to_dict("records")),
            "strategy_contribution": clean_json(contribution.to_dict("records")),
            "router_summary": clean_json(router.to_dict("records")),
            "tier_summary": clean_json(tiers.to_dict("records")),
            "metadata": clean_json(metadata),
            "artifacts": artifacts,
        }
        results_path = output / "results.json"
        _write_json(results_path, results)
        write_portfolio_reports(
            output, performance=performance, monthly=monthly, yearly=yearly,
            contribution=contribution, router=router, tiers=tiers,
            metadata=metadata, assessment=assessment,
        )
        # Close the small reporting window too: no terminal event is appended
        # unless the same executable bytes produced every artifact.
        if _source_snapshot(root) != initial_sources:
            raise RuntimeError("Executable source files changed while reports were being written")

        results_hash = _sha256(results_path)
        terminal_record = append_event(log_path, {
            "experiment_id": EXPERIMENT_ID,
            "event_type": "COMPLETED",
            "result_path": str(results_path),
            "result_sha256": results_hash,
            "dashboard_path": str(output / "dashboard.html"),
            "screen_passed": bool(assessment["screen_passed"]),
            "decision": assessment["decision"],
        })
        shutil.copyfile(log_path, output / "experiment_log_snapshot.jsonl")
        _write_json(output / "terminal_log_record.json", terminal_record)
        print(f"Portfolio complete: {assessment['decision']}", flush=True)
        print(f"REPORT {output / 'dashboard.html'}", flush=True)
        return output
    except Exception as exc:
        failure = {
            "experiment_id": EXPERIMENT_ID,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
        _write_json(output / "FAILED.json", failure)
        if terminal_record is None:
            try:
                append_event(log_path, {
                    "experiment_id": EXPERIMENT_ID,
                    "event_type": "FAILED",
                    "output_path": str(output),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                })
                shutil.copyfile(log_path, output / "experiment_log_snapshot.jsonl")
            except Exception:
                pass
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--prepared", type=Path, default=DEFAULT_PREPARED,
                        help="Existing locally prepared cache directory")
    parser.add_argument("--output", type=Path, required=True,
                        help="New immutable output directory (must not exist)")
    args = parser.parse_args()
    run(args.root, args.output, args.prepared)


if __name__ == "__main__":
    main()
