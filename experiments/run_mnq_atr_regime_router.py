"""Run the frozen MNQ five-minute ATR regime router from cached data only."""
from __future__ import annotations

import argparse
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

from experiments.mnq_atr_regime_router import (  # noqa: E402
    BALANCE_BAND_ATR,
    BALANCE_TARGET_R,
    BOOTSTRAP_BLOCK_DAYS,
    BOOTSTRAP_REPS,
    BOOTSTRAP_SEED,
    COMMISSION_PER_SIDE,
    CONTRACTS,
    COOLDOWN_MINUTES,
    ER_TREND_THRESHOLD,
    FIRST_FILL_MINUTE,
    LAST_FILL_MINUTE,
    MAX_FILLS_PER_DATE,
    MAX_HOLD_MINUTES,
    NY,
    POINT_VALUE,
    SLIPPAGE_SCENARIOS,
    STOP_FIRST,
    STRATEGY_NAME,
    TICK_SIZE,
    TREND_TARGET_R,
    build_signals,
    compact_group_metrics,
    digest,
    monthly_summaries,
    profit_factor,
    route_signals,
    summarize_trades,
    verify_source_hashes,
)
from suite_data import _read_minute  # noqa: E402


START = "2022-01-01"
END = "2026-10-14"
REPORTING_PERIODS = {
    "2022": ("2022-01-01", "2023-01-01"),
    "2023": ("2023-01-01", "2024-01-01"),
    "2024": ("2024-01-01", "2025-01-01"),
    "2022_2024_aggregate": ("2022-01-01", "2025-01-01"),
    "2025": ("2025-01-01", "2026-01-01"),
    "2026_jan_sep_complete": ("2026-01-01", "2026-10-01"),
    "2026_oct_1_13_partial": ("2026-10-01", END),
    "2026_ytd_through_oct13": ("2026-01-01", END),
    "2022_through_2026_oct13": (START, END),
}
GATE_MONTHS = tuple(
    str(value) for value in pd.period_range("2022-01", "2026-09", freq="M")
)
DEFAULT_OUTPUT = PROJECT / "outputs" / "mnq-atr-regime-router-20261021-01"
SOURCE_NAMES = {
    "mnq_atr_regime_router.py",
    "run_mnq_atr_regime_router.py",
    "test_mnq_atr_regime_router.py",
    "suite_data.py",
}
EXPECTED_MANIFEST_REQUEST = {
    "dataset": "GLBX.MDP3",
    "symbols": ["MNQ.v.0"],
    "stype_in": "continuous",
    "start": "2021-10-14T00:00:00+00:00",
    "end": "2026-10-14T00:00:00+00:00",
    "schema": "ohlcv-1m",
}
DATETIME_SIGNAL_COLUMNS = {
    "signal_bar_start", "signal_bar_end", "source_available_at",
    "prospective_fill_time",
}
DATETIME_TRADE_COLUMNS = {"entry_time", "exit_time"}


def clean(value):
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, (pd.Timestamp, Path)):
        return str(value)
    if hasattr(value, "item"):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _source_paths(project: Path) -> dict[str, Path]:
    paths = {
        "mnq_atr_regime_router.py": project / "experiments" / "mnq_atr_regime_router.py",
        "run_mnq_atr_regime_router.py": Path(__file__).resolve(),
        "test_mnq_atr_regime_router.py": project / "experiments" / "test_mnq_atr_regime_router.py",
        "suite_data.py": project / "suite_data.py",
    }
    if set(paths) != SOURCE_NAMES or not all(path.is_file() for path in paths.values()):
        raise FileNotFoundError("The exact frozen source inventory is unavailable")
    return paths


def current_source_hashes(project: Path) -> dict[str, str]:
    return {name: digest(path) for name, path in _source_paths(project).items()}


def snapshot_sources(project: Path, destination: Path) -> dict[str, str]:
    destination.mkdir(parents=True, exist_ok=False)
    for name, source in _source_paths(project).items():
        shutil.copy2(source, destination / name)
    hashes = {name: digest(destination / name) for name in sorted(SOURCE_NAMES)}
    if not verify_source_hashes(destination, hashes, expected_names=SOURCE_NAMES):
        raise ValueError("Frozen source snapshot failed immediate verification")
    return hashes


def validate_minute_manifest(
    manifest: dict, minute: pd.DataFrame, minute_sha256: str
) -> None:
    """Bind the loaded execution frame to the exact frozen MNQ cache manifest."""
    if manifest.get("request") != EXPECTED_MANIFEST_REQUEST:
        raise ValueError("MNQ minute manifest request does not match the frozen cache request")
    if (
        manifest.get("prices") != "original unadjusted"
        or manifest.get("timestamp") != "UTC bar open"
        or manifest.get("source") != "Databento native"
    ):
        raise ValueError("MNQ minute manifest conventions do not match the frozen protocol")
    if manifest.get("csv_sha256") != minute_sha256:
        raise ValueError("MNQ minute CSV does not match its manifest csv_sha256")
    if int(manifest.get("rows", -1)) != len(minute):
        raise ValueError("MNQ minute row count does not match its manifest")
    if pd.Timestamp(manifest.get("first")) != minute.index[0]:
        raise ValueError("MNQ minute first timestamp does not match its manifest")
    if pd.Timestamp(manifest.get("last")) != minute.index[-1]:
        raise ValueError("MNQ minute last timestamp does not match its manifest")
    request_start = pd.Timestamp(EXPECTED_MANIFEST_REQUEST["start"])
    request_end = pd.Timestamp(EXPECTED_MANIFEST_REQUEST["end"])
    if minute.index[0] < request_start or minute.index[-1] >= request_end:
        raise ValueError("MNQ minute timestamps fall outside the manifested request")


def load_minute(project: Path) -> tuple[pd.DataFrame, dict]:
    minute_path = (
        project / "data" / "databento" / "MNQ_mtf_20211014_20261014"
        / "ohlcv-1m" / "candles.csv"
    )
    manifest_path = minute_path.with_name("manifest.json")
    quality_path = (
        project / "data" / "databento" / "MGC_v_0_20211014_20261014"
        / "dataset_conditions.json"
    )
    if not all(path.is_file() for path in (minute_path, manifest_path, quality_path)):
        raise FileNotFoundError("Required cached minute data, manifest, or quality metadata is missing")
    minute_sha256 = digest(minute_path)
    manifest_sha256 = digest(manifest_path)
    quality_sha256 = digest(quality_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    minute = _read_minute(minute_path)
    validate_minute_manifest(manifest, minute, minute_sha256)
    conditions = json.loads(quality_path.read_text(encoding="utf-8-sig"))
    flagged_dates = {
        str(item["date"])[:10]
        for item in conditions
        if item.get("condition") != "available"
    }
    minute["provider_quality_flagged"] = minute.index.strftime("%Y-%m-%d").isin(
        flagged_dates
    )
    minute["eligible"] = ~minute.provider_quality_flagged
    return minute, {
        "minute_file": str(minute_path.resolve()),
        "minute_sha256": minute_sha256,
        "minute_rows": int(len(minute)),
        "minute_first": minute.index[0].isoformat(),
        "minute_last": minute.index[-1].isoformat(),
        "manifest_file": str(manifest_path.resolve()),
        "manifest_sha256": manifest_sha256,
        "manifest_csv_sha256": str(manifest["csv_sha256"]),
        "manifest_rows": int(manifest["rows"]),
        "manifest_first": pd.Timestamp(manifest["first"]).isoformat(),
        "manifest_last": pd.Timestamp(manifest["last"]).isoformat(),
        "manifest_request": manifest["request"],
        "provider_flagged_rows": int(minute.provider_quality_flagged.sum()),
        "quality_file": str(quality_path.resolve()),
        "quality_sha256": quality_sha256,
        "quality_scope": "Existing GLBX-wide metadata stored under the MGC cache; not MNQ-specific confirmation",
    }


def _date_mask(dates: pd.DatetimeIndex, start: str, end: str) -> np.ndarray:
    return (dates >= pd.Timestamp(start)) & (dates < pd.Timestamp(end))


def _trade_mask(trades: pd.DataFrame, start: str, end: str) -> pd.Series:
    labels = pd.to_datetime(trades.entry_date_et)
    return labels.ge(pd.Timestamp(start)) & labels.lt(pd.Timestamp(end))


def _signal_mask(signals: pd.DataFrame, start: str, end: str) -> pd.Series:
    labels = pd.to_datetime(signals.session_date)
    return labels.ge(pd.Timestamp(start)) & labels.lt(pd.Timestamp(end))


def _require_route_audit(audit: dict) -> None:
    disposition = sum(
        int(audit[key])
        for key in (
            "missing_entry_minute", "invalid_entry", "position_busy_no_queue",
            "cooldown_no_queue", "daily_cap_no_queue", "filled",
        )
    )
    if disposition != int(audit["candidates"]):
        raise ValueError("Candidate disposition counts do not reconcile")
    if int(audit["disposition_total"]) != disposition or not audit["disposition_reconciles"]:
        raise ValueError("Router did not certify candidate disposition conservation")
    failed = {
        key: int(audit[key])
        for key in ("missing_entry_minute", "invalid_entry", "coverage_errors")
        if int(audit[key]) != 0
    }
    if failed:
        raise ValueError(f"Canonical routing contains invalid/missing coverage: {failed}")


def _build_artifacts(
    minute: pd.DataFrame, signals: pd.DataFrame, dates: pd.DatetimeIndex
) -> dict:
    all_trades: list[pd.DataFrame] = []
    summaries: list[dict] = []
    monthly_frames: list[pd.DataFrame] = []
    breakdown_frames: list[pd.DataFrame] = []
    exit_frames: list[pd.DataFrame] = []
    route_audits: dict[str, dict] = {}
    for scenario, slippage in SLIPPAGE_SCENARIOS.items():
        trades, route_audit = route_signals(
            minute, signals, slippage_points=slippage, collision_policy=STOP_FIRST
        )
        _require_route_audit(route_audit)
        trades["cost_scenario"] = scenario
        all_trades.append(trades)
        route_audits[scenario] = route_audit
        for period, (period_start, period_end) in REPORTING_PERIODS.items():
            selected = trades.loc[_trade_mask(trades, period_start, period_end)].copy()
            selected_signals = signals.loc[_signal_mask(signals, period_start, period_end)]
            selected_dates = dates[_date_mask(dates, period_start, period_end)]
            result = summarize_trades(
                selected, selected_dates, candidates=len(selected_signals),
                scenario=scenario, slippage_points=slippage,
            )
            result["period"] = period
            summaries.append(result)
        monthly_frames.append(monthly_summaries(
            trades, dates, signals, scenario=scenario, slippage_points=slippage
        ))
        breakdown_frames.append(compact_group_metrics(
            trades, ("sleeve", "direction", "time_bucket")
        ))
        exits = trades.groupby("exit_reason", sort=True).agg(
            trades=("net_pnl", "size"), net_pnl=("net_pnl", "sum")
        ).reset_index()
        exits.insert(0, "cost_scenario", scenario)
        exit_frames.append(exits)
    trade_frame = pd.concat(all_trades, ignore_index=True)
    summary_frame = pd.DataFrame(summaries)
    monthly_frame = pd.concat(monthly_frames, ignore_index=True)
    breakdown_frame = pd.concat(breakdown_frames, ignore_index=True)
    exit_frame = pd.concat(exit_frames, ignore_index=True)
    classification, gate_boards, gate_diagnostics = classify(dates, trade_frame)
    return {
        "trades": trade_frame,
        "summary": summary_frame,
        "monthly": monthly_frame,
        "breakdowns": breakdown_frame,
        "exit_reasons": exit_frame,
        "route_audits": route_audits,
        "classification": classification,
        "gate_boards": gate_boards,
        "gate_diagnostics": gate_diagnostics,
    }


def _pnl_sign(value: float) -> str:
    return "positive" if value > 0 else ("negative" if value < 0 else "zero")


def _gate_board(
    dates: pd.DatetimeIndex, trades: pd.DataFrame, pnl_column: str
) -> dict:
    if (trades.target_first_net_pnl < trades.net_pnl - 1e-9).any():
        raise ValueError("Target-first collision sensitivity cannot be worse than stop-first")
    scenario_metrics: dict[str, dict] = {}
    for scenario in ("baseline_$2", "mid_$3"):
        rows = trades.loc[trades.cost_scenario.eq(scenario)].copy()
        pnl = rows[pnl_column].astype(float)
        scenario_metrics[scenario] = {
            "trades": int(len(rows)),
            "trades_per_eligible_day": len(rows) / len(dates) if len(dates) else 0.0,
            "net_pnl": float(pnl.sum()),
            "profit_factor": profit_factor(pnl),
            "collision_rate": 100.0 * float(rows.collision.mean()) if len(rows) else 0.0,
        }
    baseline_rows = trades.loc[trades.cost_scenario.eq("baseline_$2")].copy()
    baseline_pnl = baseline_rows[pnl_column].astype(float)
    best_trade_removed = (
        float(baseline_pnl.sum() - baseline_pnl.max()) if len(baseline_pnl) else 0.0
    )
    baseline_month = pd.to_datetime(baseline_rows.entry_date_et).dt.to_period("M")
    monthly_pnl = baseline_rows.assign(_gate_pnl=baseline_pnl).groupby(
        baseline_month, sort=True
    )._gate_pnl.sum().reindex(pd.PeriodIndex(GATE_MONTHS, freq="M"), fill_value=0.0)
    positive_month_rate = 100.0 * float(monthly_pnl.gt(0).mean())
    sleeve_counts = baseline_rows.sleeve.value_counts().to_dict()
    baseline = scenario_metrics["baseline_$2"]
    middle = scenario_metrics["mid_$3"]
    gates = {
        "baseline_pf_at_least_1_20": bool(
            baseline["profit_factor"] is not None and baseline["profit_factor"] >= 1.20
        ),
        "baseline_net_positive": bool(baseline["net_pnl"] > 0),
        "mid_pf_above_1": bool(
            middle["profit_factor"] is not None and middle["profit_factor"] > 1.0
        ),
        "mid_net_positive": bool(middle["net_pnl"] > 0),
        "average_cadence_2_to_5": bool(
            2.0 <= baseline["trades_per_eligible_day"] <= 5.0
        ),
        "at_least_300_trades": bool(baseline["trades"] >= 300),
        "at_least_60pct_positive_pre_october_months_after_eligible_date_exclusions": bool(
            positive_month_rate >= 60.0
        ),
        "best_trade_removed_positive": bool(best_trade_removed > 0),
        "each_sleeve_at_least_30": bool(
            sleeve_counts.get("trend", 0) >= 30
            and sleeve_counts.get("balance", 0) >= 30
        ),
        "collision_rate_at_most_5pct": bool(
            baseline["collision_rate"] <= 5.0 and middle["collision_rate"] <= 5.0
        ),
    }
    return {
        "pnl_column": pnl_column,
        "gates": gates,
        "scenario_metrics": scenario_metrics,
        "pre_october_calendar_months_after_eligible_date_exclusions": len(GATE_MONTHS),
        "positive_pre_october_months": int(monthly_pnl.gt(0).sum()),
        "positive_pre_october_month_rate": positive_month_rate,
        "best_trade_removed_net": best_trade_removed,
        "baseline_sleeve_trade_counts": clean(sleeve_counts),
    }


def classify(
    dates: pd.DatetimeIndex, trades: pd.DataFrame
) -> tuple[str, dict, dict]:
    primary = _gate_board(dates, trades, "net_pnl")
    target_first = _gate_board(dates, trades, "target_first_net_pnl")
    differences = {
        name: {
            "primary": bool(primary["gates"][name]),
            "target_first": bool(target_first["gates"][name]),
        }
        for name in primary["gates"]
        if primary["gates"][name] != target_first["gates"][name]
    }
    sign_changes: dict[str, dict] = {}
    for scenario in ("baseline_$2", "mid_$3"):
        primary_net = primary["scenario_metrics"][scenario]["net_pnl"]
        target_net = target_first["scenario_metrics"][scenario]["net_pnl"]
        if _pnl_sign(primary_net) != _pnl_sign(target_net):
            sign_changes[scenario] = {
                "primary": _pnl_sign(primary_net),
                "target_first": _pnl_sign(target_net),
            }
    collision_over_5 = {
        scenario: primary["scenario_metrics"][scenario]["collision_rate"] > 5.0
        for scenario in ("baseline_$2", "mid_$3")
    }
    if differences or sign_changes or any(collision_over_5.values()):
        classification = "INCONCLUSIVE_INTRABAR_ORDERING"
    elif all(primary["gates"].values()):
        classification = "PASS_FROZEN_RESEARCH_GATES"
    else:
        classification = "FAIL_FROZEN_RESEARCH_GATES"
    boards = {"primary_stop_first": primary, "target_first_sensitivity": target_first}
    diagnostics = {
        "gate_outcome_differences": differences,
        "economic_net_sign_changes": sign_changes,
        "collision_rate_over_5pct_in_gated_scenario": collision_over_5,
        "stress_$5_is_reported_not_gated": True,
        "month_gate_label": "pre-October calendar months after eligible-date exclusions",
    }
    return classification, boards, diagnostics


def _fmt(value, kind="number") -> str:
    if value is None or pd.isna(value):
        return "N/A"
    if kind == "money":
        return f"${float(value):,.2f}"
    if kind == "percent":
        return f"{float(value):.2f}%"
    if math.isinf(float(value)):
        return "inf"
    return f"{float(value):.3f}"


def render_report(
    summary: pd.DataFrame,
    monthly: pd.DataFrame,
    classification: str,
    gate_boards: dict,
    gate_diagnostics: dict,
    signal_audit: dict,
    route_audits: dict,
) -> str:
    lines = [
        f"# {STRATEGY_NAME} - fixed retrospective test", "",
        "Every cached period had already been viewed before this rule was written. These are "
        "retrospective research results, not untouched out-of-sample evidence.", "",
        f"**Classification: {classification}**", "",
        "## Frozen protocol", "",
        "- Exact observed same-contract cash dates require all 391 minute opens from 09:30 through 16:00 New York.",
        "- Completed cash-reset 5-minute bars; fill at that completion timestamp's raw 1-minute open.",
        "- ATR14 is simple, EMA9 uses adjust=False/min_periods=9, VWAP is cash cumulative, and ER12 is causal.",
        "- ER12 >= 0.35 routes trend pullbacks; ER12 < 0.35 routes 0.75-ATR VWAP balance rejections.",
        "- One MNQ contract, 1 ATR stop, 2R trend target, 1.5R balance target, and 30-minute maximum hold.",
        "- Fill window 10:40-15:30; one position, no queue, ten elapsed minutes after exit before re-entry, maximum five fills/date.",
        "- Primary same-minute collision rule is stop-first. Target-first P/L is an ordering sensitivity bound.",
        "- Brackets anchor to the cost-dependent modeled entry fill. Scenario exits, routing, and trade counts can therefore differ.",
        "- $0.50 commission per side plus adverse entry and exit slippage; $2/$3/$5 nominal round-trip boards.",
        "- No account safeguards, daily stop, news filter, trailing stop, scaling, or live-order path.",
        "", "## Performance board", "",
        "| Period | Cost | Candidates | Trades | Trades/day | Active days | Win rate | PF | Raw gross | Costs | Primary net | Target-first net | Exp. | Closed DD | EOD DD | Collisions |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples():
        lines.append(
            f"| {row.period} | {row.cost_scenario} | {row.candidates} | {row.trades} | "
            f"{row.trades_per_eligible_day:.3f} | {row.active_days}/{row.eligible_days} | "
            f"{_fmt(row.win_rate, 'percent')} | {_fmt(row.profit_factor)} | "
            f"{_fmt(row.raw_market_gross_pnl, 'money')} | {_fmt(row.modeled_costs, 'money')} | "
            f"{_fmt(row.net_pnl, 'money')} | {_fmt(row.target_first_net_pnl, 'money')} | "
            f"{_fmt(row.expectancy, 'money')} | {_fmt(row.closed_max_drawdown, 'money')} | "
            f"{_fmt(row.eod_max_drawdown, 'money')} | {row.collisions} ({row.collision_rate:.2f}%) |"
        )
    lines += [
        "", "## Robustness diagnostics - 2022 through October 13, 2026", "",
        f"The bootstrap is deterministic: {BOOTSTRAP_REPS:,} circular resamples of "
        f"{BOOTSTRAP_BLOCK_DAYS}-eligible-session blocks, seed {BOOTSTRAP_SEED}; the table reports "
        "the 5th percentile of mean daily P/L.", "",
        "| Cost | Best trade removed | Best 1% removed | Best five eligible days removed | Daily mean 5% LCB |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in summary.loc[summary.period.eq("2022_through_2026_oct13")].itertuples():
        lines.append(
            f"| {row.cost_scenario} | {_fmt(row.best_trade_removed_net, 'money')} | "
            f"{_fmt(row.best_1pct_removed_net, 'money')} ({row.best_1pct_removed_count} removed) | "
            f"{_fmt(row.best_five_days_removed_net, 'money')} | "
            f"{_fmt(row.day_block_bootstrap_mean_lcb_5pct, 'money')} |"
        )
    lines += [
        "", "## Month-by-month", "",
        "| Month | Cost | Trades | Trades/day | Win rate | PF | Net | EOD DD |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in monthly.itertuples():
        lines.append(
            f"| {row.month} | {row.cost_scenario} | {row.trades} | "
            f"{row.trades_per_eligible_day:.3f} | {_fmt(row.win_rate, 'percent')} | "
            f"{_fmt(row.profit_factor)} | {_fmt(row.net_pnl, 'money')} | "
            f"{_fmt(row.eod_max_drawdown, 'money')} |"
        )
    lines += ["", "## Frozen gate boards", ""]
    for board_name, board in gate_boards.items():
        lines += [f"### {board_name}", ""]
        for name, passed in board["gates"].items():
            lines.append(f"- {'PASS' if passed else 'FAIL'} - {name}")
        lines += [
            "",
            "Month gate basis: pre-October calendar months after eligible-date exclusions "
            f"({board['positive_pre_october_months']}/"
            f"{board['pre_october_calendar_months_after_eligible_date_exclusions']} positive).",
            "",
        ]
    lines += [
        f"Ordering diagnostics: `{json.dumps(clean(gate_diagnostics), sort_keys=True)}`", "",
        "## Data and simulation limits", "",
        "- Completeness means every minute was observed on an admitted date; absent dates were not checked against an exchange calendar.",
        "- Early-close sessions fail the 391-minute rule and are excluded.",
        "- Continuous-contract prices are original and unadjusted.",
        "- The bar available_at timestamp models completed-data availability only; it ignores feed, decision, network, and order latency.",
        "- The provider-condition file is GLBX-wide despite being stored in the MGC cache, so it is not MNQ-specific quality confirmation.",
        "- The cache ends at October 13, 2026; October is a partial monitor.",
        "- Every reported period is retrospective and already viewed.",
        "", "## Audit diagnostics", "",
        "Detailed sleeve, direction, time-bucket, and exit-reason rows are in `breakdowns.csv` and `exit_reasons.csv`.", "",
        f"Signal audit: `{json.dumps(clean(signal_audit), sort_keys=True)}`", "",
        f"Route audits: `{json.dumps(clean(route_audits), sort_keys=True)}`", "",
        "The same rules were used in every period. No parameter was selected from these P/L results.",
    ]
    return "\n".join(lines) + "\n"


def _read_frame(path: Path, datetime_columns: set[str]) -> pd.DataFrame:
    frame = pd.read_csv(path, float_precision="round_trip")
    for column in datetime_columns & set(frame.columns):
        frame[column] = pd.to_datetime(frame[column], format="ISO8601", utc=True).dt.as_unit("ns")
    return frame


def _frames_equal(actual: pd.DataFrame, expected: pd.DataFrame) -> bool:
    if actual.columns.tolist() != expected.columns.tolist():
        return False
    left, right = actual.reset_index(drop=True).copy(), expected.reset_index(drop=True).copy()
    for column in DATETIME_SIGNAL_COLUMNS | DATETIME_TRADE_COLUMNS:
        if column in left:
            left[column] = pd.to_datetime(left[column], utc=True).dt.as_unit("ns")
            right[column] = pd.to_datetime(right[column], utc=True).dt.as_unit("ns")
    # CSV has one missing-value representation; in-memory nullable metrics can
    # arrive as either None or NaN.  Normalize only missing cells before the
    # strict value comparison.
    left = left.mask(left.isna(), np.nan)
    right = right.mask(right.isna(), np.nan)
    try:
        pd.testing.assert_frame_equal(
            left, right, check_dtype=False, check_exact=False, rtol=0.0, atol=1e-10
        )
    except AssertionError:
        return False
    return True


def _independent_economics_ok(trades: pd.DataFrame) -> bool:
    if trades.empty:
        return True
    side = trades.side.astype(float)
    quantity = trades.quantity.astype(float)
    raw = (trades.exit_reference - trades.entry_reference) * side * POINT_VALUE * quantity
    fill = (trades.exit_fill - trades.entry_fill) * side * POINT_VALUE * quantity
    commission = 2 * COMMISSION_PER_SIDE * quantity
    slippage = raw - fill
    cost = slippage + commission
    net = fill - commission
    target_first = net.copy()
    collisions = trades.collision.astype(bool)
    target_first_exit_fill = (
        trades.loc[collisions, "target_order"]
        - side.loc[collisions] * trades.loc[collisions, "slippage_points_per_side"]
    )
    target_first.loc[collisions] = (
        (target_first_exit_fill - trades.loc[collisions, "entry_fill"])
        * side.loc[collisions] * POINT_VALUE * quantity.loc[collisions]
        - commission.loc[collisions]
    )
    expected_slippage = trades.cost_scenario.map(SLIPPAGE_SCENARIOS)
    nominal = 2 * expected_slippage * POINT_VALUE * quantity + commission
    close = lambda left, right: np.isclose(left, right, rtol=0.0, atol=1e-9).all()
    return bool(
        close(trades.raw_market_gross_pnl, raw)
        and close(trades.fill_gross_pnl, fill)
        and close(trades.commission_dollars, commission)
        and close(trades.slippage_dollars, slippage)
        and close(trades.modeled_cost_dollars, cost)
        and close(trades.net_pnl, net)
        and close(trades.target_first_net_pnl, target_first)
        and expected_slippage.notna().all()
        and close(trades.slippage_points_per_side, expected_slippage)
        and close(trades.nominal_round_trip_cost, nominal)
    )


def audit_artifact(output: Path) -> dict:
    output = Path(output).resolve()
    required = {
        "signals.csv", "trades.csv", "summary.csv", "monthly.csv",
        "breakdowns.csv", "exit_reasons.csv", "results.json", "RESULTS.md",
        "source_hashes.json",
    }
    checks: dict[str, bool] = {
        "required_files_present": all((output / name).is_file() for name in required)
    }
    if not checks["required_files_present"]:
        raise ValueError("Artifact is missing required files")
    payload = json.loads((output / "results.json").read_text(encoding="utf-8"))
    project = Path(payload["metadata"]["project_root"]).resolve()
    source_hashes = json.loads((output / "source_hashes.json").read_text(encoding="utf-8"))
    checks["source_snapshot_exact"] = verify_source_hashes(
        output / "source", source_hashes, expected_names=SOURCE_NAMES
    )
    checks["current_sources_match_snapshot"] = current_source_hashes(project) == source_hashes

    minute, market_audit = load_minute(project)
    checks["input_files_rehashed_and_manifest_verified"] = clean(market_audit) == clean(
        payload["market_audit"]
    )
    regenerated_signals, regenerated_dates, regenerated_signal_audit = build_signals(
        minute, START, END
    )
    regenerated = _build_artifacts(minute, regenerated_signals, regenerated_dates)
    exported_signals = _read_frame(output / "signals.csv", DATETIME_SIGNAL_COLUMNS)
    exported_trades = _read_frame(output / "trades.csv", DATETIME_TRADE_COLUMNS)
    exported_summary = _read_frame(output / "summary.csv", set())
    exported_monthly = _read_frame(output / "monthly.csv", set())
    exported_breakdowns = _read_frame(output / "breakdowns.csv", set())
    exported_exits = _read_frame(output / "exit_reasons.csv", set())
    checks["signals_regenerate_exactly"] = _frames_equal(exported_signals, regenerated_signals)
    checks["trades_reroute_exactly"] = _frames_equal(exported_trades, regenerated["trades"])
    checks["summary_grid_exact"] = bool(
        len(exported_summary) == len(REPORTING_PERIODS) * len(SLIPPAGE_SCENARIOS)
        and not exported_summary.duplicated(["period", "cost_scenario"]).any()
        and set(zip(exported_summary.period, exported_summary.cost_scenario))
        == {(period, scenario) for period in REPORTING_PERIODS for scenario in SLIPPAGE_SCENARIOS}
    )
    checks["summary_reconstructs_including_bootstrap"] = _frames_equal(
        exported_summary, regenerated["summary"]
    )
    checks["monthly_reconstructs"] = _frames_equal(exported_monthly, regenerated["monthly"])
    checks["breakdowns_reconstruct"] = _frames_equal(
        exported_breakdowns, regenerated["breakdowns"]
    )
    checks["exit_reasons_reconstruct"] = _frames_equal(
        exported_exits, regenerated["exit_reasons"]
    )
    checks["signal_audit_exact"] = clean(payload["signal_audit"]) == clean(
        regenerated_signal_audit
    )
    checks["route_audits_exact"] = clean(payload["route_audits"]) == clean(
        regenerated["route_audits"]
    )
    checks["eligible_dates_exact"] = payload["eligible_cash_dates"] == [
        value.strftime("%Y-%m-%d") for value in regenerated_dates
    ]
    checks["economics_independently_reconstructed"] = _independent_economics_ok(
        exported_trades
    )
    checks["classification_gate_boards_exact"] = bool(
        payload["classification"] == regenerated["classification"]
        and clean(payload["gate_boards"]) == clean(regenerated["gate_boards"])
        and clean(payload["gate_diagnostics"]) == clean(regenerated["gate_diagnostics"])
    )
    checks["results_json_summary_exact"] = clean(payload["summary"]) == clean(
        regenerated["summary"].to_dict("records")
    )
    expected_report = render_report(
        regenerated["summary"], regenerated["monthly"], regenerated["classification"],
        regenerated["gate_boards"], regenerated["gate_diagnostics"],
        regenerated_signal_audit, regenerated["route_audits"],
    )
    checks["report_text_regenerates_exactly"] = (
        (output / "RESULTS.md").read_text(encoding="utf-8") == expected_report
    )
    checks["protocol_metadata_exact"] = bool(
        payload["metadata"]["protocol"] == STRATEGY_NAME
        and payload["metadata"]["reporting_periods"] == {
            key: list(value) for key, value in REPORTING_PERIODS.items()
        }
        and payload["metadata"]["slippage_scenarios"] == SLIPPAGE_SCENARIOS
        and payload["metadata"]["bootstrap"] == {
            "method": "circular eligible-session block bootstrap of mean daily P/L",
            "seed": BOOTSTRAP_SEED,
            "reps": BOOTSTRAP_REPS,
            "block_days": BOOTSTRAP_BLOCK_DAYS,
            "reported_quantile": 0.05,
        }
    )
    result = {
        "passed": bool(all(checks.values())),
        "checks": checks,
        "files": {
            name: {"sha256": digest(output / name), "bytes": (output / name).stat().st_size}
            for name in sorted(required)
        },
    }
    if not result["passed"]:
        failed = [name for name, passed in checks.items() if not passed]
        raise ValueError(f"Artifact audit failed: {failed}")
    return result


def run(project: Path, output: Path) -> Path:
    project, output = Path(project).resolve(), Path(output).resolve()
    building = output.with_name(output.name + ".building")
    if output.exists() or building.exists():
        raise FileExistsError(output if output.exists() else building)
    building.mkdir(parents=True)
    source_hashes = snapshot_sources(project, building / "source")
    (building / "source_hashes.json").write_text(
        json.dumps(source_hashes, indent=2), encoding="utf-8"
    )
    if current_source_hashes(project) != source_hashes:
        raise ValueError("Current sources changed during initial snapshot")
    started = time.perf_counter()
    print("Loading cached MNQ data only; no data request or broker connection", flush=True)
    minute, market_audit = load_minute(project)
    signals, dates, signal_audit = build_signals(minute, START, END)
    artifacts = _build_artifacts(minute, signals, dates)
    signals.to_csv(building / "signals.csv", index=False, float_format="%.17g")
    artifacts["trades"].to_csv(building / "trades.csv", index=False, float_format="%.17g")
    artifacts["summary"].to_csv(building / "summary.csv", index=False, float_format="%.17g")
    artifacts["monthly"].to_csv(building / "monthly.csv", index=False, float_format="%.17g")
    artifacts["breakdowns"].to_csv(building / "breakdowns.csv", index=False, float_format="%.17g")
    artifacts["exit_reasons"].to_csv(building / "exit_reasons.csv", index=False, float_format="%.17g")
    payload = {
        "metadata": {
            "protocol": STRATEGY_NAME,
            "research_status": "retrospective; every cached period was previously viewed",
            "project_root": str(project),
            "start_inclusive": START,
            "end_exclusive": END,
            "timezone": NY,
            "bar_timeframe": "5m cash-reset; timestamp is completed-bar availability",
            "contracts": CONTRACTS,
            "point_value": POINT_VALUE,
            "tick_size": TICK_SIZE,
            "commission_per_side": COMMISSION_PER_SIDE,
            "slippage_scenarios": SLIPPAGE_SCENARIOS,
            "reporting_periods": REPORTING_PERIODS,
            "same_minute_primary": STOP_FIRST,
            "target_first_sensitivity": True,
            "max_hold_minutes": MAX_HOLD_MINUTES,
            "cooldown_elapsed_minutes": COOLDOWN_MINUTES,
            "max_fills_per_date": MAX_FILLS_PER_DATE,
            "bootstrap": {
                "method": "circular eligible-session block bootstrap of mean daily P/L",
                "seed": BOOTSTRAP_SEED,
                "reps": BOOTSTRAP_REPS,
                "block_days": BOOTSTRAP_BLOCK_DAYS,
                "reported_quantile": 0.05,
            },
            "runtime_seconds": time.perf_counter() - started,
        },
        "market_audit": market_audit,
        "eligible_cash_dates": [value.strftime("%Y-%m-%d") for value in dates],
        "signal_audit": signal_audit,
        "route_audits": artifacts["route_audits"],
        "classification": artifacts["classification"],
        "gate_boards": artifacts["gate_boards"],
        "gate_diagnostics": artifacts["gate_diagnostics"],
        "summary": artifacts["summary"].to_dict("records"),
    }
    (building / "results.json").write_text(
        json.dumps(clean(payload), indent=2, allow_nan=False), encoding="utf-8"
    )
    report = render_report(
        artifacts["summary"], artifacts["monthly"], artifacts["classification"],
        artifacts["gate_boards"], artifacts["gate_diagnostics"], signal_audit,
        artifacts["route_audits"],
    )
    (building / "RESULTS.md").write_text(report, encoding="utf-8")
    artifact_audit = audit_artifact(building)
    (building / "audit.json").write_text(
        json.dumps(clean(artifact_audit), indent=2), encoding="utf-8"
    )
    if current_source_hashes(project) != source_hashes:
        raise ValueError("Frozen sources changed while the canonical run was executing")
    building.rename(output)
    print(artifacts["summary"].to_string(index=False), flush=True)
    print(
        f"AUDIT {sum(artifact_audit['checks'].values())}/{len(artifact_audit['checks'])}",
        flush=True,
    )
    print(f"CLASSIFICATION {artifacts['classification']}", flush=True)
    print(f"REPORT {output / 'RESULTS.md'}", flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.project, args.output)


if __name__ == "__main__":
    main()
