"""Run the frozen C01 MGC research cycle from verified local caches only.

This command never downloads data, connects to a broker, or places an order.
It refuses to run unless the frozen specification has already been registered
in the append-only research log and the requested output directory is new.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time
import traceback

import numpy as np
import pandas as pd

from cycle01_momentum import (
    STRATEGY_ID,
    build_c01,
    build_cycle01_coverage,
    build_forced_candidates,
    combine_cycle01_coverage,
    cycle01_eligible_dates,
)
from cycle01_report import (
    calendar_tables,
    clean_json,
    research_metrics,
    write_dashboard,
    write_results_md,
)
from position_risk import RiskPolicy
from random_controls import build_outcome_table, run_matched_controls
from research_log import append_event, verify_log
from suite_data import digest, load_market
from suite_engine import ExecutionData, run_candidate
from suite_period import slice_candidate


SPEC_REL = Path("research/specs/C01_PRENY_MOMENTUM_V1.json")
LOG_REL = Path("research/experiment_log.jsonl")
PREPARED_REL = Path("data/databento/MGC_mtf_20211014_20261014/prepared-20261014T235124255739Z")
COMMISSION = 1.0
BASELINE_SLIPPAGE = 0.1
STRESS_SLIPPAGE = 0.3
PERIODS = [
    ("development", "2021-10-14T00:00:00Z", "2024-10-14T00:00:00Z"),
    ("reused_validation", "2024-10-14T00:00:00Z", "2025-10-14T00:00:00Z"),
    ("previously_viewed_final_year", "2025-10-14T00:00:00Z", "2026-10-14T00:00:00Z"),
]


def _sha256(path: Path) -> str:
    return digest(Path(path))


def _read_spec(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    value = json.loads(raw.decode("utf-8-sig"))
    if value.get("experiment_id") != STRATEGY_ID:
        raise ValueError("Frozen specification experiment_id does not match C01 code")
    return value, hashlib.sha256(raw).hexdigest()


def _run_identity(root: Path, correction_spec: Path | None) -> tuple[dict, str, Path, str]:
    """Return base strategy spec plus the separately registered run identity."""
    strategy, strategy_hash = _read_spec(root / SPEC_REL)
    if correction_spec is None:
        return strategy, strategy_hash, SPEC_REL, STRATEGY_ID
    path = Path(correction_spec)
    if not path.is_absolute():
        path = root / path
    path = path.resolve()
    try:
        relative = path.relative_to(root)
    except ValueError as exc:
        raise ValueError("Correction specification must be inside the project root") from exc
    raw = path.read_bytes()
    correction = json.loads(raw.decode("utf-8-sig"))
    run_id = correction.get("experiment_id")
    if not isinstance(run_id, str) or not run_id or run_id == STRATEGY_ID:
        raise ValueError("Correction specification needs a distinct experiment_id")
    if correction.get("strategy_experiment_id") != STRATEGY_ID:
        raise ValueError("Correction specification does not reference C01")
    if correction.get("strategy_spec_sha256") != strategy_hash:
        raise ValueError("Correction specification references a different strategy specification")
    if correction.get("parameters_changed") is not False:
        raise ValueError("A correction run cannot change frozen strategy parameters")
    if correction.get("status") != "FROZEN_BEFORE_EXECUTION":
        raise ValueError("Correction specification is not frozen before execution")
    return strategy, hashlib.sha256(raw).hexdigest(), relative, run_id


def _registration(log_path: Path, run_id: str, spec_rel: Path, spec_hash: str) -> dict:
    events = verify_log(log_path)
    registered = [event for event in events
                  if event["experiment_id"] == run_id and event["event_type"] == "REGISTERED"]
    terminal = [event for event in events
                if event["experiment_id"] == run_id and event["event_type"] in {"COMPLETED", "FAILED"}]
    if len(registered) != 1:
        raise ValueError("C01 requires exactly one verified REGISTERED research-log event")
    if terminal:
        raise ValueError("C01 already has a terminal research-log event")
    event = registered[0]
    if event["spec_sha256"].lower() != spec_hash.lower():
        raise ValueError("Frozen specification hash no longer matches its registration")
    recorded = Path(event["spec_path"])
    if recorded.as_posix() != spec_rel.as_posix():
        raise ValueError("Loaded run specification path differs from registration")
    return event


def _git(root: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(["git", *args], cwd=root, check=True,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, encoding="utf-8", errors="replace")
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _git_snapshot(root: Path) -> dict:
    status = _git(root, "status", "--short")
    unstaged = _git(root, "diff", "--no-ext-diff", "--binary")
    staged = _git(root, "diff", "--cached", "--no-ext-diff", "--binary")
    return {
        "head": _git(root, "rev-parse", "HEAD"),
        "branch": _git(root, "branch", "--show-current"),
        "status_short": status,
        "unstaged_diff_sha256": hashlib.sha256((unstaged or "").encode()).hexdigest(),
        "staged_diff_sha256": hashlib.sha256((staged or "").encode()).hexdigest(),
        "note": "Source hashes below identify executable inputs; the working tree was intentionally not reset.",
    }


def _source_snapshot(root: Path, run_spec_rel: Path = SPEC_REL) -> dict:
    names = [
        SPEC_REL, Path("cycle01_momentum.py"), Path("cycle01_report.py"),
        Path("random_controls.py"), Path("research_log.py"), Path("run_cycle01.py"),
        Path("suite_data.py"), Path("suite_engine.py"), Path("suite_period.py"),
        Path("position_risk.py"), Path("ict_backtest.py"),
    ]
    if run_spec_rel not in names:
        names.append(run_spec_rel)
    return {path.as_posix(): {"sha256": _sha256(root / path),
                              "bytes": (root / path).stat().st_size}
            for path in names}


def _scope_coverage(coverage: pd.DataFrame, start: str | None = None,
                    end: str | None = None) -> pd.DataFrame:
    table = coverage.copy()
    if start is not None:
        table = table.loc[pd.to_datetime(table.window_start, utc=True) >= pd.Timestamp(start)]
    if end is not None:
        table = table.loc[pd.to_datetime(table.window_end, utc=True) < pd.Timestamp(end)]
    if table.empty:
        raise ValueError("Evaluation scope has no complete C01 coverage windows")
    return table


def _scope_candidate(candidate: dict, start: str, end: str) -> dict:
    return slice_candidate(candidate, {"start_inclusive": start, "end_exclusive": end})


def _validate_frozen_inputs(root: Path, prepared: Path, spec: dict,
                            candidate: dict, policy: RiskPolicy) -> Path:
    expected_prepared = (root / Path(spec["data"]["prepared_directory"])).resolve()
    actual_prepared = Path(prepared)
    if not actual_prepared.is_absolute():
        actual_prepared = root / actual_prepared
    actual_prepared = actual_prepared.resolve()
    if actual_prepared != expected_prepared:
        raise ValueError("Prepared cache path differs from the frozen specification")
    costs = spec["costs"]
    if (float(costs["commission_dollars_per_contract_per_side"]) != COMMISSION or
            float(costs["baseline_slippage_points_per_side"]) != BASELINE_SLIPPAGE or
            float(costs["stress_slippage_points_per_side"]) != STRESS_SLIPPAGE):
        raise ValueError("Runner costs differ from the frozen specification")
    frozen_periods = [(row["name"], pd.Timestamp(row["start_inclusive"]).strftime("%Y-%m-%d"),
                       pd.Timestamp(row["end_exclusive"]).strftime("%Y-%m-%d"))
                      for row in spec["periods"]]
    code_periods = [(name, pd.Timestamp(start).strftime("%Y-%m-%d"),
                     pd.Timestamp(end).strftime("%Y-%m-%d"))
                    for name, start, end in PERIODS]
    if frozen_periods != code_periods:
        raise ValueError("Runner periods differ from the frozen specification")
    protected = spec["evaluations"]["protected_account"]
    expected_policy = {
        "equity_fraction": float(protected["equity_risk_fraction"]),
        "allowance_fraction": float(protected["remaining_allowance_fraction"]),
        "daily_loss": float(protected["daily_net_loss_limit"]),
        "account_buffer": float(protected["permanent_buffer_above_floor"]),
        "max_contracts": int(protected["maximum_contracts"]),
    }
    if policy.settings() != expected_policy:
        raise ValueError("RiskPolicy differs from the frozen specification")
    config = candidate["config"]
    checks = {
        "entry_start_minute": 421, "entry_end_minute": 422,
        "max_entries_per_ny_session": 1, "hold_minutes": 120,
        "target_r": 1.0,
    }
    if any(config.get(key) != value for key, value in checks.items()):
        raise ValueError("C01 engine configuration differs from the frozen specification")
    parameters = config["parameters"]
    if (parameters.get("context_bars") != 5 or
            float(parameters.get("momentum_atr_threshold")) != 1.0 or
            float(parameters.get("stop_atr_multiple")) != 1.0 or
            parameters.get("decision_latency_minutes") != 1):
        raise ValueError("C01 signal parameters differ from the frozen specification")
    return actual_prepared


def _compact_result(result: dict) -> dict:
    return clean_json({key: value for key, value in result.items()
                       if key not in {"trades", "marks", "path"}})


def _write_run(output: Path, name: str, result: dict) -> None:
    folder = output / "runs"
    folder.mkdir(exist_ok=True)
    pd.DataFrame(result.get("trades", [])).to_csv(folder / f"{name}-trades.csv", index=False)
    pd.DataFrame(result.get("marks", [])).to_csv(folder / f"{name}-marks.csv", index=False)
    if "path" in result:
        pd.DataFrame(result["path"]).to_csv(folder / f"{name}-path.csv", index=False)
    (folder / f"{name}-diagnostics.json").write_text(
        json.dumps(_compact_result(result), indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


def _metric_row(result: dict, *, scope: str, evaluation: str,
                slippage: float, eligible_dates, account_model: str) -> dict:
    dates = sorted(map(str, eligible_dates))
    month_count = len({date[:7] for date in dates})
    metrics = research_metrics(result, month_count)
    if metrics.get("accounting_reconciled") is not True:
        raise ValueError(f"Trade/cash accounting did not reconcile for {scope} {evaluation}")
    return {
        "period": scope, "mode": evaluation, "slippage": slippage,
        "scope": scope, "evaluation": evaluation,
        "account_model": account_model,
        "contracts": "fixed 1" if account_model == "unrestricted research" else "risk-sized 0-20",
        "commission_per_contract_per_side": COMMISSION,
        "slippage_points_per_side": slippage,
        "eligible_days": len(dates), "eligible_months": month_count,
        **metrics,
    }


def _processed_dates(dates, result: dict) -> set[str]:
    last = pd.Timestamp(result["last_processed"]).tz_convert("America/New_York").strftime("%Y-%m-%d")
    return {str(day) for day in dates if str(day) <= last}


def _trade_dates(trades) -> pd.DataFrame:
    frame = pd.DataFrame(trades)
    if frame.empty:
        return pd.DataFrame(columns=["date", "side"])
    stamps = pd.DatetimeIndex(pd.to_datetime(frame.entry_time, utc=True)).tz_convert("America/New_York")
    return pd.DataFrame({"date": stamps.strftime("%Y-%m-%d"),
                         "side": frame.side.astype(int).to_numpy()})


def _screen(performance: pd.DataFrame, control_summary: pd.DataFrame) -> dict:
    def row(evaluation: str):
        selected = performance.loc[(performance.scope == "reused_validation") &
                                   (performance.evaluation == evaluation)]
        if len(selected) != 1:
            raise ValueError(f"Expected one validation {evaluation} result")
        return selected.iloc[0]

    baseline = row("research_baseline")
    stress = row("research_stress")
    control = control_summary.loc[(control_summary.scope == "reused_validation") &
                                  (control_summary.metric == "net_pnl")]
    if set(control.control) != {"exact_time_coin", "random_entry_coin"}:
        raise ValueError("Validation randomized-control summaries are incomplete")
    thresholds = dict(zip(control.control, control.control_p95))

    criteria = [
        {"criterion": "completed trades", "observed": int(baseline.trades),
         "requirement": ">= 40", "passed": int(baseline.trades) >= 40},
        {"criterion": "net win rate", "observed": baseline.win_rate,
         "requirement": ">= 52%", "passed": pd.notna(baseline.win_rate) and baseline.win_rate >= 52},
        {"criterion": "profit factor", "observed": baseline.profit_factor,
         "requirement": ">= 1.10", "passed": pd.notna(baseline.profit_factor) and baseline.profit_factor >= 1.1},
        {"criterion": "average net trade", "observed": baseline.average_net_trade,
         "requirement": ">= $0", "passed": pd.notna(baseline.average_net_trade) and baseline.average_net_trade >= 0},
        {"criterion": "net P/L divided by marked drawdown", "observed": baseline.net_to_max_drawdown,
         "requirement": ">= 1.00", "passed": pd.notna(baseline.net_to_max_drawdown) and baseline.net_to_max_drawdown >= 1},
        {"criterion": "0.3-point slippage stress net P/L", "observed": stress.net_pnl,
         "requirement": ">= $0", "passed": stress.net_pnl >= 0},
        {"criterion": "above exact-time coin 95th percentile", "observed": baseline.net_pnl,
         "control_threshold": thresholds["exact_time_coin"],
         "requirement": "> control 95th percentile",
         "passed": baseline.net_pnl > thresholds["exact_time_coin"]},
        {"criterion": "above random-entry coin 95th percentile", "observed": baseline.net_pnl,
         "control_threshold": thresholds["random_entry_coin"],
         "requirement": "> control 95th percentile",
         "passed": baseline.net_pnl > thresholds["random_entry_coin"]},
        {"criterion": "qualified baseline/stress data completion", "observed": f"{baseline.status}/{stress.status}",
         "requirement": "both completed, no unfinished position",
         "passed": (baseline.status == "completed" and stress.status == "completed" and
                    not bool(baseline.unfinished) and not bool(stress.unfinished))},
    ]
    passed = all(bool(item["passed"]) for item in criteria)
    return {
        "primary_period": "reused_validation",
        "screen_passed": passed,
        "decision": ("RETAIN FOR FUTURE FORWARD TEST" if passed
                     else "REJECT UNDER THE PREDECLARED SCREEN"),
        "criteria": clean_json(criteria),
        "interpretation": (
            "Passing would only retain this already-viewed-history hypothesis for future paper/forward testing. "
            "It would not validate profitability, prove an edge, or authorize live trading."
        ),
    }


def _reconcile_periods(full_result: dict, period_results: dict) -> list[dict]:
    full = pd.DataFrame(full_result["trades"])
    rows = []
    for name, start, end in PERIODS:
        period = pd.DataFrame(period_results[name]["trades"])
        if full.empty:
            selected = full
        else:
            stamps = pd.to_datetime(full.entry_time, utc=True)
            selected = full.loc[(stamps >= pd.Timestamp(start)) & (stamps < pd.Timestamp(end))]
        columns = ["entry_time", "exit_time", "side", "quantity", "net_dollars", "exit_reason"]
        a = selected.reindex(columns=columns).reset_index(drop=True)
        b = period.reindex(columns=columns).reset_index(drop=True)
        # Empty period frames can have object dtypes while the filtered full
        # ledger retains typed columns; compare the recorded values, not dtype.
        equal = a.to_dict("records") == b.to_dict("records")
        rows.append({"scope": name, "full_filtered_trades": len(a),
                     "fresh_period_trades": len(b), "exact_trade_reconciliation": equal})
        if not equal:
            raise ValueError(f"Full and fresh-period fixed-contract trades differ in {name}")
    return rows


def run(root: Path, output: Path, prepared: Path,
        correction_spec: Path | None = None) -> Path:
    started = time.perf_counter()
    root, output = Path(root).resolve(), Path(output).resolve()
    log_path = root / LOG_REL
    spec, run_spec_hash, run_spec_rel, run_id = _run_identity(root, correction_spec)
    registration = _registration(log_path, run_id, run_spec_rel, run_spec_hash)
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")
    output.mkdir(parents=True, exist_ok=False)
    try:
        initial_sources = _source_snapshot(root, run_spec_rel)
        frozen_prepared = (root / Path(spec["data"]["prepared_directory"])).resolve()
        requested_prepared = Path(prepared)
        if not requested_prepared.is_absolute():
            requested_prepared = root / requested_prepared
        if requested_prepared.resolve() != frozen_prepared:
            raise ValueError("Prepared cache path differs from the frozen specification")
        print("Loading and verifying cached data; no network request", flush=True)
        market = load_market(root, frozen_prepared)
        minute = market["minute"]
        candidate = build_c01(market)
        policy = RiskPolicy()
        prepared = _validate_frozen_inputs(root, frozen_prepared, spec, candidate, policy)
        minute_coverage = build_cycle01_coverage(minute)
        coverage = combine_cycle01_coverage(minute_coverage, candidate["context_audit"])
        minute_coverage.to_csv(output / "minute_coverage.csv", index=False)
        coverage.to_csv(output / "coverage.csv", index=False)
        coverage.loc[~coverage.eligible].to_csv(output / "excluded_days.csv", index=False)
        # The audit already carries prospective_fill_time as a column; do not
        # duplicate that header by also serializing its identical index.
        candidate["opportunities"].to_csv(output / "opportunities.csv", index=False)
        candidate["context_audit"].to_csv(output / "context_audit.csv", index=False)
        candidate["signals"].to_csv(output / "signals.csv", index_label="prospective_fill_time")
        (output / "strategy_config.json").write_text(
            json.dumps(clean_json(candidate["config"]), indent=2, allow_nan=False), encoding="utf-8")

        full_dates = set(cycle01_eligible_dates(coverage))
        if not full_dates:
            raise ValueError("C01 coverage accepted no dates")
        data = ExecutionData(minute)

        # This deliberately runs before the qualified tests and is never hidden.
        strict = run_candidate(data, candidate, mode="research", commission=COMMISSION,
                               slippage=BASELINE_SLIPPAGE)
        _write_run(output, "strict-unfiltered-diagnostic", strict)
        (output / "strict_unfiltered_diagnostic.json").write_text(
            json.dumps(_compact_result(strict), indent=2, allow_nan=False), encoding="utf-8")
        print(f"Strict unfiltered diagnostic: {strict['status']}", flush=True)

        performance_rows = []
        research_results: dict[str, dict[str, dict]] = {}
        scope_dates: dict[str, set[str]] = {"full": full_dates}

        full_baseline = run_candidate(data, candidate, mode="research", commission=COMMISSION,
                                      slippage=BASELINE_SLIPPAGE, eligible_dates=full_dates,
                                      capture_path=True)
        full_stress = run_candidate(data, candidate, mode="research", commission=COMMISSION,
                                    slippage=STRESS_SLIPPAGE, eligible_dates=full_dates,
                                    capture_path=True)
        research_results["full"] = {"baseline": full_baseline, "stress": full_stress}
        for label, result, slip in (("research_baseline", full_baseline, BASELINE_SLIPPAGE),
                                    ("research_stress", full_stress, STRESS_SLIPPAGE)):
            performance_rows.append(_metric_row(result, scope="full", evaluation=label,
                                                slippage=slip, eligible_dates=full_dates,
                                                account_model="unrestricted research"))
            _write_run(output, f"full-{label}", result)

        period_baselines = {}
        for name, start, end in PERIODS:
            scoped_coverage = _scope_coverage(coverage, start, end)
            dates = set(cycle01_eligible_dates(scoped_coverage))
            scope_dates[name] = dates
            scoped_data = data.window(pd.Timestamp(start), pd.Timestamp(end))
            scoped_candidate = _scope_candidate(candidate, start, end)
            baseline = run_candidate(scoped_data, scoped_candidate, mode="research",
                                     commission=COMMISSION, slippage=BASELINE_SLIPPAGE,
                                     eligible_dates=dates, capture_path=True)
            stress = run_candidate(scoped_data, scoped_candidate, mode="research",
                                   commission=COMMISSION, slippage=STRESS_SLIPPAGE,
                                   eligible_dates=dates, capture_path=True)
            research_results[name] = {"baseline": baseline, "stress": stress}
            period_baselines[name] = baseline
            for label, result, slip in (("research_baseline", baseline, BASELINE_SLIPPAGE),
                                        ("research_stress", stress, STRESS_SLIPPAGE)):
                performance_rows.append(_metric_row(result, scope=name, evaluation=label,
                                                    slippage=slip, eligible_dates=dates,
                                                    account_model="unrestricted research"))
                _write_run(output, f"{name}-{label}", result)
            print(f"{name}: {len(baseline['trades'])} baseline trades, "
                  f"${sum(t['net_dollars'] for t in baseline['trades']):.2f}", flush=True)

        period_reconciliation = _reconcile_periods(full_baseline, period_baselines)

        protected = run_candidate(data, candidate, mode="protected", commission=COMMISSION,
                                  slippage=BASELINE_SLIPPAGE, eligible_dates=full_dates,
                                  risk_policy=policy, capture_path=True, profit_target=26250.0)
        protected_dates = _processed_dates(full_dates, protected)
        performance_rows.append(_metric_row(
            protected, scope="full_continuous", evaluation="protected_account_baseline",
            slippage=BASELINE_SLIPPAGE, eligible_dates=protected_dates,
            account_model="modeled $25K protected account"))
        _write_run(output, "full-protected-account-baseline", protected)

        # Build the two outcome surfaces once, through the same minute engine.
        accepted_opportunities = candidate["opportunities"].loc[
            candidate["opportunities"].date.astype(str).isin(full_dates)
        ].copy()
        expected_dates = set(accepted_opportunities.date.astype(str))
        forced_tables = []
        for name, side in (("long", 1), ("short", -1)):
            forced = build_forced_candidates(market)[name]
            result = run_candidate(data, forced, mode="research", commission=COMMISSION,
                                   slippage=BASELINE_SLIPPAGE, eligible_dates=full_dates,
                                   capture_path=True)
            _write_run(output, f"control-surface-{name}", result)
            forced_tables.append(build_outcome_table(result, expected_dates, side))
        outcomes = pd.concat(forced_tables, ignore_index=True)
        outcomes.to_csv(output / "control_outcomes.csv", index=False)

        actual = _trade_dates(full_baseline["trades"])
        opportunities = accepted_opportunities[["date", "segment"]].copy()
        observed_by_scope = {}
        for scope in scope_dates:
            selected = [row for row in performance_rows
                        if row["scope"] == scope and row["evaluation"] == "research_baseline"]
            if len(selected) != 1:
                raise ValueError(f"Missing baseline observations for control scope {scope}")
            observed_by_scope[scope] = selected[0]
        control_draws, control_summary = run_matched_controls(
            outcomes, actual, opportunities, scope_dates, observed_by_scope,
            draws=int(spec["randomized_controls"]["draws"]),
            master_seed=int(spec["randomized_controls"]["master_seed"]),
        )
        control_draws.to_csv(output / "randomized_control_draws.csv", index=False)
        control_summary.to_csv(output / "randomized_control_summary.csv", index=False)

        performance = pd.DataFrame(performance_rows)
        performance.to_csv(output / "performance.csv", index=False)
        (output / "performance.json").write_text(
            json.dumps(clean_json(performance.to_dict("records")), indent=2, allow_nan=False),
            encoding="utf-8")
        monthly, yearly = calendar_tables(full_baseline["trades"], full_dates,
                                          path=full_baseline.get("path"))
        monthly.to_csv(output / "monthly.csv", index=False)
        yearly.to_csv(output / "yearly.csv", index=False)
        account_monthly, account_yearly = calendar_tables(
            protected["trades"], protected_dates, path=protected.get("path"))
        account_monthly.to_csv(output / "protected_account_monthly.csv", index=False)
        account_yearly.to_csv(output / "protected_account_yearly.csv", index=False)

        assessment = _screen(performance, control_summary)
        coverage_summary = {
            "candidate_weekdays": len(coverage),
            "accepted_days": int(coverage.eligible.sum()),
            "excluded_days": int((~coverage.eligible).sum()),
            "acceptance_percent": float(coverage.eligible.mean() * 100),
            "requirement": "All 422 minute opens from 02:00 through 09:01 New York, same eligible contract/segment.",
            "bias": "Retrospective future-window qualification; apply identically to strategy and controls.",
        }
        final_sources = _source_snapshot(root, run_spec_rel)
        if final_sources != initial_sources:
            raise RuntimeError("Executable source files changed while C01 was running")
        metadata = {
            "experiment_id": run_id,
            "strategy_experiment_id": STRATEGY_ID,
            "specification": {"path": run_spec_rel.as_posix(), "sha256": run_spec_hash,
                              "registration_record_hash": registration["record_hash"],
                              "status": "FROZEN_BEFORE_EXECUTION"},
            "strategy_specification": {"path": SPEC_REL.as_posix(),
                                       "sha256": _sha256(root / SPEC_REL)},
            "data_audit": market["audit"],
            "coverage": coverage_summary,
            "strategy_config": candidate["config"],
            "builder_diagnostics": candidate["diagnostics"],
            "strict_unfiltered_diagnostic": _compact_result(strict),
            "periods": [{"name": name, "start_inclusive": start, "end_exclusive": end,
                         "eligible_days": len(scope_dates[name])} for name, start, end in PERIODS],
            "period_reconciliation": period_reconciliation,
            "costs": {"commission_per_contract_per_side": COMMISSION,
                      "baseline_slippage_points_per_side": BASELINE_SLIPPAGE,
                      "stress_slippage_points_per_side": STRESS_SLIPPAGE,
                      "dollars_per_point_per_contract": 10.0},
            "protected_account": {"risk_policy": policy.settings(), "starting_cash": 25000.0,
                                  "initial_loss_floor": 24000.0, "floor_cap": 25100.0,
                                  "modeled_target_cash": 26250.0,
                                  "rules_status": "Research model; current LucidPro rules not verified",
                                  "result": _compact_result(protected)},
            "randomized_controls": spec["randomized_controls"],
            "historical_evidence_status": (
                "All cached dates have influenced earlier research. Development, reused validation, and the "
                "previously viewed final year are retrospective evidence, not untouched holdouts."
            ),
            "unverified_rules": spec["account_rules_not_verified"],
            "source_files": initial_sources,
            "source_snapshot_timing": "Hashed before market loading and verified unchanged after all calculations",
            "git": _git_snapshot(root),
            "software": {"python_runner": "project .venv", "numpy": np.__version__,
                         "pandas": pd.__version__},
            "runtime_seconds": time.perf_counter() - started,
        }
        results = {
            "experiment_id": run_id,
            "strategy_experiment_id": STRATEGY_ID,
            "assessment": assessment,
            "performance": clean_json(performance.to_dict("records")),
            "randomized_control_summary": clean_json(control_summary.to_dict("records")),
            "metadata": clean_json(metadata),
            "artifacts": {
                "dashboard": "dashboard.html", "narrative": "RESULTS.md",
                "performance": "performance.csv", "monthly": "monthly.csv",
                "yearly": "yearly.csv", "coverage": "coverage.csv",
                "trades_and_paths": "runs/", "control_draws": "randomized_control_draws.csv",
            },
        }
        results_path = output / "results.json"
        results_path.write_text(json.dumps(clean_json(results), indent=2, ensure_ascii=False,
                                           allow_nan=False), encoding="utf-8")
        write_dashboard(output, performance, monthly, yearly, metadata, assessment,
                        controls=control_summary)
        write_results_md(output, performance, monthly, yearly, metadata, assessment,
                         controls=control_summary)

        results_hash = _sha256(results_path)
        terminal = append_event(log_path, {
            "experiment_id": run_id,
            "event_type": "COMPLETED",
            "result_path": str(results_path),
            "result_sha256": results_hash,
            "dashboard_path": str(output / "dashboard.html"),
            "screen_passed": bool(assessment["screen_passed"]),
            "decision": assessment["decision"],
        })
        shutil.copyfile(log_path, output / "experiment_log_snapshot.jsonl")
        (output / "terminal_log_record.json").write_text(
            json.dumps(terminal, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        print(f"C01 complete: {assessment['decision']}", flush=True)
        print(f"REPORT {output / 'dashboard.html'}", flush=True)
        return output
    except Exception as exc:
        failure = {"experiment_id": run_id, "strategy_experiment_id": STRATEGY_ID,
                   "error_type": type(exc).__name__,
                   "error": str(exc), "traceback": traceback.format_exc()}
        (output / "FAILED.json").write_text(json.dumps(failure, indent=2), encoding="utf-8")
        try:
            append_event(log_path, {"experiment_id": run_id, "event_type": "FAILED",
                                    "output_path": str(output), "error_type": type(exc).__name__,
                                    "error": str(exc)})
            shutil.copyfile(log_path, output / "experiment_log_snapshot.jsonl")
        except Exception:
            pass
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--prepared", type=Path, default=PREPARED_REL)
    parser.add_argument("--output", type=Path, required=True,
                        help="New immutable output directory (must not exist)")
    parser.add_argument("--correction-spec", type=Path,
                        help="Frozen registered correction spec; strategy parameters remain unchanged")
    args = parser.parse_args()
    run(args.root, args.output, args.prepared, args.correction_spec)


if __name__ == "__main__":
    main()
