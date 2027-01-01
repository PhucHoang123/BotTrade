"""Replay the frozen MNQ frontier with causal safeguards and flexible sizing.

Offline research only.  The runner reads pinned cached artifacts, keeps the
strategy and its trades fixed, and cannot download data or connect to a broker.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd

from experiments.mnq_precision_frontier_accounts import (
    ACTIVE_END,
    ACTIVE_START,
    EXPECTED_ACCOUNTS,
    FOLLOWUP_SESSIONS,
    build_active_windows,
    prepare_canonical_trades,
    run_account_scenarios,
    summarize_accounts,
)
from experiments.mnq_precision_frontier_safeguards import (
    CASH_SLEEVE,
    SAFEGUARD_POLICIES,
    TREND_SLEEVE,
    ceil_half_dollar,
    prepare_safeguard_inputs,
    run_safeguard_scenarios,
    summarize_safeguards,
    transition_matrix,
)
from experiments.run_mnq_precision_frontier_accounts import (
    CANONICAL_HASHES,
    EXPECTED_ACTIVE_DATES,
    EXPECTED_TRADE_COUNTS,
    clean,
    verify_source_artifact,
)


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT / "outputs" / "mnq-precision-frontier-20261021-04"
DEFAULT_OPPORTUNITIES = (
    PROJECT / "outputs" / "mnq-scalp-walkforward-20261020-02" / "opportunities.csv"
)
DEFAULT_MINUTE = (
    PROJECT / "data" / "databento" / "MNQ_mtf_20211014_20261014"
    / "ohlcv-1m" / "candles.csv"
)
DEFAULT_MINUTE_MANIFEST = DEFAULT_MINUTE.with_name("manifest.json")
DEFAULT_OUTPUT = PROJECT / "outputs" / "mnq-precision-frontier-safeguards-20261021-01"
PROTOCOL = "mnq-precision-frontier-safeguards-v1"
PINNED_OPPORTUNITY_HASH = "e165d16ca9a519312b05ba874fc9ba997e75bf312295da446d65b8d534c31cb9"
PINNED_MINUTE_HASH = "9fbb3baeab4bc516ab9ea5d8cd67a4e2be991b6d0e62280f2448c0d1fd993b7c"
PINNED_MINUTE_MANIFEST_HASH = "cc0665cca83dc1f43d7b5160dc2c7a73d86406f73915a0549216de3068bf1bf5"
EXPECTED_CONTROL_OUTCOMES = {
    "fixed_1": {"passed": 87, "breached": 1, "unfinished": 12},
    "cushion_max_5": {"passed": 72, "breached": 28, "unfinished": 0},
}
POLICY_ORDER = [
    "fixed_1", "cushion_max_5", "balanced_reserve_v1",
    "fast_reserve_v1", "balanced_cluster_brake_v1",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_signal_bars(
    minute_path: Path,
    trend_source: pd.DataFrame,
    *,
    chunksize: int = 250_000,
) -> pd.DataFrame:
    """Read only the completed one-minute bars required by trend candidates."""
    required = {"signal_bar_open", "instrument_id"}
    if missing := required - set(trend_source):
        raise ValueError(f"trend source missing signal-bar keys: {sorted(missing)}")
    wanted_frame = trend_source[["signal_bar_open", "instrument_id"]].copy()
    wanted_frame["signal_bar_open"] = pd.to_datetime(
        wanted_frame.signal_bar_open, utc=True, errors="raise"
    )
    wanted_frame["instrument_id"] = pd.to_numeric(
        wanted_frame.instrument_id, errors="raise"
    ).astype("int64")
    if wanted_frame.duplicated().any():
        raise ValueError("requested signal-bar keys are not unique")
    wanted = {
        (int(stamp.value), int(instrument))
        for stamp, instrument in wanted_frame.itertuples(index=False, name=None)
    }
    wanted_times = {key[0] for key in wanted}
    found: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        minute_path,
        usecols=["timestamp", "close", "instrument_id"],
        chunksize=chunksize,
    ):
        stamps = pd.to_datetime(chunk.timestamp, utc=True, errors="raise")
        # Pandas may preserve a parsed microsecond unit on Windows.  Normalize
        # explicitly so these keys match Timestamp.value nanoseconds.
        nanoseconds = pd.Series(
            pd.DatetimeIndex(stamps).as_unit("ns").asi8,
            index=chunk.index,
        )
        time_mask = nanoseconds.isin(wanted_times)
        if not time_mask.any():
            continue
        selected = chunk.loc[time_mask].copy()
        selected["timestamp"] = stamps.loc[time_mask]
        selected["instrument_id"] = pd.to_numeric(
            selected.instrument_id, errors="raise"
        ).astype("int64")
        selected = selected.loc[[
            (int(stamp.value), int(instrument)) in wanted
            for stamp, instrument in selected[["timestamp", "instrument_id"]]
            .itertuples(index=False, name=None)
        ]]
        if len(selected):
            found.append(selected)
    result = pd.concat(found, ignore_index=True) if found else pd.DataFrame(
        columns=["timestamp", "close", "instrument_id"]
    )
    if result.duplicated(["timestamp", "instrument_id"]).any():
        raise ValueError("minute cache contains duplicate requested signal bars")
    actual = {
        (int(pd.Timestamp(stamp).value), int(instrument))
        for stamp, instrument in result[["timestamp", "instrument_id"]]
        .itertuples(index=False, name=None)
    }
    missing = wanted - actual
    extra = actual - wanted
    if missing or extra:
        raise ValueError(
            f"signal-bar reconstruction mismatch: missing={len(missing)}, extra={len(extra)}"
        )
    return result.sort_values(["timestamp", "instrument_id"], kind="mergesort").reset_index(drop=True)


def _augment_control_summary(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    for name in (
        "protected_halts", "total_skipped_candidates", "risk_budget_skips",
        "cash_room_skips", "daily_pause_skips", "cluster_pause_skips",
        "protected_halt_decisions", "daily_pause_sessions", "cluster_pause_sessions",
    ):
        result[name] = 0
    result["protected_halt_rate_pct"] = 0.0
    return result


def _augment_control_accounts(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["candidate_decisions"] = result.trades
    result["skipped_candidates"] = 0
    result["unused_candidates_after_stop"] = result.unused_trades_after_stop
    return result


def summarize_cohorts(accounts: pd.DataFrame) -> pd.DataFrame:
    frame = accounts.copy()
    frame["start_month"] = frame.first_session.astype(str).str[:7]
    rows = []
    for (policy, month), group in frame.groupby(["policy", "start_month"], sort=True):
        counts = group.outcome.value_counts().to_dict()
        rows.append({
            "policy": policy,
            "start_month": month,
            "accounts": int(len(group)),
            "passes": int(counts.get("passed", 0)),
            "breaches": int(counts.get("breached", 0)),
            "protected_halts": int(counts.get("protected_halt", 0)),
            "unfinished": int(counts.get("unfinished", 0)),
            "pass_rate_pct": float(100 * counts.get("passed", 0) / len(group)),
            "breach_rate_pct": float(100 * counts.get("breached", 0) / len(group)),
            "median_net_pnl": float(group.net_pnl.median()),
            "median_closed_drawdown": float(group.maximum_closed_drawdown.median()),
        })
    return pd.DataFrame(rows)


def summarize_skip_reasons(decisions: pd.DataFrame) -> pd.DataFrame:
    skipped = decisions.loc[~decisions.filled].copy()
    if skipped.empty:
        return pd.DataFrame(columns=["policy", "decision", "candidates", "accounts", "sessions"])
    return (
        skipped.groupby(["policy", "decision"], sort=True)
        .agg(
            candidates=("candidate_id", "size"),
            accounts=("experiment_id", "nunique"),
            sessions=("entry_session_date", "nunique"),
        ).reset_index()
    )


def entry_gap_diagnostic(prepared: pd.DataFrame) -> dict:
    """Compare realized stop losses with causal plans; never used for sizing."""
    stopped = prepared.loc[
        prepared.sleeve.eq(TREND_SLEEVE) & prepared.exit_reason.eq("stop")
    ].copy()
    stopped["realized_loss_per_contract"] = -stopped.net_dollars.astype(float)
    stopped["planned_loss_per_contract"] = stopped.planned_loss_per_contract.astype(float)
    stopped["excess_dollars"] = (
        stopped.realized_loss_per_contract - stopped.planned_loss_per_contract
    )
    exceeded = stopped.excess_dollars.gt(1e-9)
    return {
        "purpose": "post-entry gap diagnostic only; excluded from every size decision",
        "trend_stop_exits": int(len(stopped)),
        "realized_loss_exceeded_plan": int(exceeded.sum()),
        "maximum_excess_dollars_per_contract": (
            float(stopped.loc[exceeded, "excess_dollars"].max()) if exceeded.any() else 0.0
        ),
        "mean_excess_dollars_per_contract": (
            float(stopped.loc[exceeded, "excess_dollars"].mean()) if exceeded.any() else 0.0
        ),
    }


def audit_run(
    prepared: pd.DataFrame,
    windows: pd.DataFrame,
    accounts: pd.DataFrame,
    decisions: pd.DataFrame,
    ledgers: pd.DataFrame,
    summary: pd.DataFrame,
    transitions: pd.DataFrame,
    hashes_ok: bool,
) -> dict:
    checks: list[dict] = []

    def check(name: str, passed, detail) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": str(detail)})

    check("pinned_input_hashes", hashes_ok, hashes_ok)
    check("window_count", len(windows) == EXPECTED_ACCOUNTS, len(windows))
    check("policy_inventory", set(accounts.policy) == set(POLICY_ORDER), sorted(set(accounts.policy)))
    counts = accounts.groupby("policy").size().to_dict()
    check("one_hundred_accounts_per_policy", all(counts.get(p) == 100 for p in POLICY_ORDER), counts)
    check("trend_lineage_complete", prepared.loc[prepared.sleeve.eq(TREND_SLEEVE), "signal_close"].notna().all(),
          int(prepared.loc[prepared.sleeve.eq(TREND_SLEEVE), "signal_close"].notna().sum()))
    trend = prepared.loc[prepared.sleeve.eq(TREND_SLEEVE)]
    expected_loss = (
        ((trend.signal_close - trend.structural_stop) * trend.side.astype(int) * 2.0 + 2.0)
        .map(ceil_half_dollar)
    )
    check("planned_loss_formula", np.allclose(expected_loss, trend.planned_loss_per_contract),
          f"rows={len(trend)}")
    check("cash_has_no_fabricated_stop", prepared.loc[prepared.sleeve.eq(CASH_SLEEVE), "planned_loss_per_contract"].isna().all(),
          f"rows={int(prepared.sleeve.eq(CASH_SLEEVE).sum())}")
    gap = entry_gap_diagnostic(prepared)
    check("entry_gap_diagnostic_inventory", (
        gap["trend_stop_exits"] == 68
        and gap["realized_loss_exceeded_plan"] == 14
        and math.isclose(gap["maximum_excess_dollars_per_contract"], 1.0, abs_tol=1e-9)
    ), gap)
    check("decision_quantities_in_range", decisions.quantity.astype(int).between(0, 5).all(),
          decisions.quantity.value_counts().sort_index().to_dict())
    check("filled_iff_positive_quantity", decisions.filled.eq(decisions.quantity.astype(int).gt(0)).all(),
          len(decisions))
    cash_decisions = decisions.loc[decisions.sleeve.eq(CASH_SLEEVE)]
    check("cash_never_exceeds_one", cash_decisions.quantity.astype(int).le(1).all(),
          int(cash_decisions.quantity.max()) if len(cash_decisions) else 0)
    filled_cash = cash_decisions.loc[cash_decisions.filled]
    check("cash_room_gate", (
        (filled_cash.usable_cushion >= 250 - 1e-9)
        & (filled_cash.daily_room >= 250 - 1e-9)
    ).all(), f"fills={len(filled_cash)}")
    filled = decisions.loc[decisions.filled]
    check("scaled_net_reconciles", np.allclose(
        filled.account_net_dollars,
        filled.quantity.astype(int) * filled.per_contract_net_dollars,
    ), f"fills={len(filled)}")
    check("scaled_cost_reconciles", np.allclose(
        filled.account_modeled_costs, filled.quantity.astype(int) * 2.0,
    ), f"fills={len(filled)}")
    check("skips_do_not_change_cash", np.allclose(
        decisions.loc[~decisions.filled, "cash_after"],
        decisions.loc[~decisions.filled, "cash_before"],
    ), f"skips={int((~decisions.filled).sum())}")
    trend_decisions = decisions.loc[
        decisions.sleeve.eq(TREND_SLEEVE)
        & ~decisions.decision.isin(["protected_halt", "daily_pause", "cluster_pause"])
    ]
    expected_q = np.minimum(
        trend_decisions.cluster_cap.astype(int),
        np.floor(
            (trend_decisions.risk_budget.astype(float) + 1e-9)
            / trend_decisions.planned_loss_per_contract.astype(float)
        ).astype(int),
    )
    check("trend_quantity_formula", np.array_equal(expected_q, trend_decisions.quantity.astype(int)),
          f"decisions={len(trend_decisions)}")
    check("daily_pause_is_zero", decisions.loc[decisions.decision.eq("daily_pause"), "quantity"].eq(0).all(),
          int(decisions.decision.eq("daily_pause").sum()))
    check("cluster_pause_is_zero", decisions.loc[decisions.decision.eq("cluster_pause"), "quantity"].eq(0).all(),
          int(decisions.decision.eq("cluster_pause").sum()))
    check("protected_decisions_are_terminal_zero", (
        decisions.loc[decisions.decision.eq("protected_halt"), "quantity"].eq(0).all()
        and decisions.loc[decisions.decision.eq("protected_halt"), "terminal"].all()
    ), int(decisions.decision.eq("protected_halt").sum()))
    account_net = filled.groupby("experiment_id").account_net_dollars.sum()
    new_accounts = accounts.loc[accounts.policy.isin(SAFEGUARD_POLICIES)].set_index("experiment_id")
    expected_final = 25_000.0 + new_accounts.index.to_series().map(account_net).fillna(0.0)
    check("account_cash_reconciliation", np.allclose(expected_final, new_accounts.final_balance),
          f"accounts={len(new_accounts)}")
    check("ledger_trade_count", len(ledgers) == len(filled), f"ledger={len(ledgers)}, fills={len(filled)}")
    check("outcomes_partition", all(
        int(row.passes + row.breaches + row.protected_halts + row.unfinished) == int(row.accounts)
        for row in summary.itertuples(index=False)
    ), "all policies")
    check("transition_totals", all(
        int(group.accounts.sum()) == EXPECTED_ACCOUNTS
        for _, group in transitions.groupby("policy")
    ), transitions.groupby("policy").accounts.sum().to_dict())
    for policy, expected in EXPECTED_CONTROL_OUTCOMES.items():
        group = accounts.loc[accounts.policy.eq(policy)]
        actual = group.outcome.value_counts().to_dict()
        check(f"{policy}_exact_regression", all(actual.get(k, 0) == v for k, v in expected.items()), actual)
    failed = [item["name"] for item in checks if not item["passed"]]
    return {
        "status": "PASS" if not failed else "FAIL",
        "passed": len(checks) - len(failed),
        "total": len(checks),
        "failed": failed,
        "checks": checks,
    }


def protocol_metadata(input_dir: Path, hashes: dict[str, str], gap_diagnostic: dict) -> dict:
    return {
        "protocol": PROTOCOL,
        "source_artifact": str(input_dir),
        "source_hashes": hashes,
        "strategy_and_trade_stream_frozen": True,
        "period": {
            "active_start": ACTIVE_START,
            "active_end": ACTIVE_END,
            "eligible_sessions": EXPECTED_ACTIVE_DATES,
            "windows": EXPECTED_ACCOUNTS,
            "sessions_per_window": FOLLOWUP_SESSIONS,
            "overlap": True,
        },
        "account": {
            "starting_balance": 25_000.0,
            "initial_floor": 24_000.0,
            "trailing_distance": 1_000.0,
            "floor_cap": 25_100.0,
            "pass_target": 26_250.0,
            "floor_timing": "prior completed entry-session closed balance",
            "terminal_check": "breach first, then pass, after each close",
            "unrealized_marks_are_diagnostic_only": True,
        },
        "risk_formula": {
            "trend": (
                "ceil_to_$0.50(abs(completed_signal_close - structural_stop) "
                "* $2/MNQ-point + $2 modeled round-trip costs)"
            ),
            "entry_slippage_points": 0.25,
            "exit_slippage_points": 0.25,
            "round_trip_commission": 1.0,
            "forbidden_sizing_inputs": [
                "actual next-open entry", "exit price/reason", "realized P/L",
                "marked path", "post-entry excursion",
            ],
            "cash": "no structural stop; maximum 1 and require usable and daily room >= $250",
            "realized_entry_gap_diagnostic": gap_diagnostic,
        },
        "policies": {
            name: {
                "reserve": policy.reserve,
                "daily_loss_limit": policy.daily_loss_limit,
                "budget": (
                    f"min({policy.equity_fraction:.3f}*equity, "
                    f"{policy.usable_fraction:.2f}*usable_cushion, daily_room)"
                ),
                "max_contracts": policy.max_contracts,
                "cluster_brake": (
                    "cap 3 after one same-session loss, cap 1 after two, pause after three; "
                    "reset on win or new session"
                    if policy.cluster_brake else None
                ),
            }
            for name, policy in SAFEGUARD_POLICIES.items()
        },
        "control_policies": ["fixed_1", "cushion_max_5"],
        "broker_connection": False,
        "data_download": False,
    }


def _money(value) -> str:
    return "—" if value is None or pd.isna(value) else f"${float(value):,.2f}"


def write_report(
    output: Path,
    summary: pd.DataFrame,
    cohorts: pd.DataFrame,
    skips: pd.DataFrame,
    transitions: pd.DataFrame,
    audit: dict,
    gap_diagnostic: dict,
) -> None:
    labels = {
        "fixed_1": "Fixed 1 control",
        "cushion_max_5": "Old cushion max-5 control",
        "balanced_reserve_v1": "Balanced reserve",
        "fast_reserve_v1": "Fast reserve",
        "balanced_cluster_brake_v1": "Balanced + cluster brake",
    }
    lines = [
        "# MNQ Precision Frontier — safeguards and flexible sizing", "",
        "The strategy and its 375 one-contract candidate outcomes are unchanged. "
        "Only pre-entry account controls differ.", "",
        "## Performance board", "",
        "| Policy | Pass | Breach | Protected halt | Unfinished | Trades | Skips | Median P/L | Median closed DD | Worst closed DD | Median sessions to pass |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples(index=False):
        lines.append(
            f"| {labels.get(row.policy, row.policy)} | {row.passes} | {row.breaches} | "
            f"{row.protected_halts} | {row.unfinished} | {row.total_account_trades} | "
            f"{row.total_skipped_candidates} | {_money(row.median_net_pnl)} | "
            f"{_money(row.median_closed_drawdown)} | {_money(row.worst_closed_drawdown)} | "
            f"{row.median_sessions_to_pass if pd.notna(row.median_sessions_to_pass) else '—'} |"
        )
    lines += [
        "", "## Quantity mix", "",
        "| Policy | 1 contract | 2 | 3 | 4 | 5 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples(index=False):
        lines.append(
            f"| {labels.get(row.policy, row.policy)} | {row.trades_at_1} | "
            f"{row.trades_at_2} | {row.trades_at_3} | {row.trades_at_4} | "
            f"{row.trades_at_5} |"
        )
    lines += [
        "", "## Safeguard activity", "",
        "| Policy | Risk-budget skips | Cash-room skips | Daily-pause skips | Cluster-pause skips | Daily-pause account-sessions | Cluster-pause account-sessions |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary.loc[summary.policy.isin(SAFEGUARD_POLICIES)].itertuples(index=False):
        lines.append(
            f"| {labels[row.policy]} | {row.risk_budget_skips} | {row.cash_room_skips} | "
            f"{row.daily_pause_skips} | {row.cluster_pause_skips} | "
            f"{row.daily_pause_sessions} | {row.cluster_pause_sessions} |"
        )
    lines += [
        "", "## Rules", "",
        "- Balanced: keep a $200 floor reserve, use a $250 session loss room, and budget the smallest of 0.8% of equity, 25% of usable cushion, or remaining session room.",
        "- Fast: keep a $150 reserve, use a $300 session loss room, and budget the smallest of 1.0% of equity, 35% of usable cushion, or remaining session room.",
        "- Balanced + cluster brake also caps the next setup at 3 after one same-session loss, at 1 after two, and pauses after three. A win or new session resets the streak.",
        "- Trend size uses the completed signal close and upstream structural stop. Planned loss is signal-close-to-stop risk at $2 per MNQ point plus $2 modeled round-trip cost, rounded up to $0.50. Actual next-open gaps and outcomes do not set size.",
        f"- Diagnostic only: {gap_diagnostic['realized_loss_exceeded_plan']} of "
        f"{gap_diagnostic['trend_stop_exits']} trend stop exits exceeded the pre-entry plan; "
        f"the largest excess was {_money(gap_diagnostic['maximum_excess_dollars_per_contract'])} "
        "per contract from the next-open gap. This information is never fed into sizing.",
        "- Cash momentum has no structural stop in the source model. It is capped at one contract and admitted only with at least $250 of both usable cushion and session room. This cannot guarantee a bounded cash-trade loss.",
        "- A protected halt is terminal when closed floor cushion reaches the reserve. Breach and pass are checked first after a filled trade. The prop floor still trails only from completed New York entry-session balances.",
        "- All 100 windows overlap. This is retrospective path sensitivity on an already-viewed 2026 stream, not 100 independent trials or a future pass probability.",
        "", "## Verification", "",
        f"- Audit: **{audit['status']}** ({audit['passed']}/{audit['total']} checks).",
        "- The old controls must reproduce 87 pass / 1 breach / 12 unfinished at fixed one and 72 pass / 28 breach at cushion max five before safeguard results are written.",
        "- Canonical trades, upstream structural stops, and cached one-minute bars are SHA-256 pinned.",
        "- No broker connection, live order, or data request is present.",
        "", "## Files", "",
        "`accounts.csv`, `decisions.csv`, `account_ledger.csv`, `summary.csv`, "
        "`start_month_summary.csv`, `skip_reasons.csv`, `transition_matrix.csv`, "
        "`signal_risk_lineage.csv`, `metadata.json`, and `audit.json` provide the full replay.",
    ]
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(
    input_dir: Path = DEFAULT_INPUT,
    opportunities_path: Path = DEFAULT_OPPORTUNITIES,
    minute_path: Path = DEFAULT_MINUTE,
    output: Path = DEFAULT_OUTPUT,
) -> Path:
    started = time.perf_counter()
    input_dir = Path(input_dir).resolve()
    opportunities_path = Path(opportunities_path).resolve()
    minute_path = Path(minute_path).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"use a new output folder: {output}")
    source_audit, canonical_hashes = verify_source_artifact(
        input_dir, expected_hashes=CANONICAL_HASHES
    )
    opportunity_hash = sha256(opportunities_path)
    minute_hash = sha256(minute_path)
    minute_manifest_path = minute_path.with_name("manifest.json")
    minute_manifest_hash = sha256(minute_manifest_path)
    if opportunity_hash != PINNED_OPPORTUNITY_HASH:
        raise ValueError("upstream opportunity hash changed")
    if minute_hash != PINNED_MINUTE_HASH:
        raise ValueError("cached minute hash changed")
    if minute_manifest_hash != PINNED_MINUTE_MANIFEST_HASH:
        raise ValueError("cached minute manifest hash changed")
    minute_manifest = json.loads(minute_manifest_path.read_text(encoding="utf-8"))
    if str(minute_manifest.get("csv_sha256", "")).lower() != minute_hash.lower():
        raise ValueError("cached minute manifest does not name the pinned candle hash")

    canonical = prepare_canonical_trades(pd.read_csv(input_dir / "walk_forward_trades.csv"))
    counts = canonical.evaluation_kind.value_counts().to_dict()
    if counts != EXPECTED_TRADE_COUNTS:
        raise ValueError(f"canonical trade inventory changed: {counts}")
    eligible = pd.read_csv(input_dir / "common_eligible_dates.csv")
    windows = build_active_windows(eligible)
    if len(windows) != EXPECTED_ACCOUNTS:
        raise ValueError("rolling account inventory changed")

    opportunity_columns = [
        "opportunity_id", "prospective_fill_time", "signal_bar_open", "family",
        "side", "stop", "instrument_id", "source_available_at",
    ]
    all_opportunities = pd.read_csv(opportunities_path, usecols=opportunity_columns)
    trend_ids = set(canonical.loc[
        canonical.sleeve.eq(TREND_SLEEVE), "source_opportunity_id"
    ].astype(int))
    trend_source = all_opportunities.loc[
        all_opportunities.family.eq(TREND_SLEEVE)
        & all_opportunities.opportunity_id.astype(int).isin(trend_ids)
    ].copy()
    if len(trend_source) != int(canonical.sleeve.eq(TREND_SLEEVE).sum()):
        raise ValueError("trend source inventory does not match canonical trades")
    signal_bars = load_signal_bars(minute_path, trend_source)
    prepared = prepare_safeguard_inputs(canonical, trend_source, signal_bars)

    control_accounts, control_trades, control_ledgers = run_account_scenarios(
        canonical, windows
    )
    control_accounts = _augment_control_accounts(control_accounts)
    control_summary = _augment_control_summary(
        summarize_accounts(control_accounts, control_trades)
    )
    for policy, expected in EXPECTED_CONTROL_OUTCOMES.items():
        actual = control_accounts.loc[
            control_accounts.policy.eq(policy), "outcome"
        ].value_counts().to_dict()
        if any(actual.get(name, 0) != value for name, value in expected.items()):
            raise RuntimeError(f"{policy} control regression changed: {actual}")

    safe_accounts, decisions, safe_ledgers = run_safeguard_scenarios(prepared, windows)
    safe_summary = summarize_safeguards(safe_accounts, decisions)
    accounts = pd.concat([control_accounts, safe_accounts], ignore_index=True, sort=False)
    summary = pd.concat([control_summary, safe_summary], ignore_index=True, sort=False)
    order = {name: index for index, name in enumerate(POLICY_ORDER)}
    accounts["_order"] = accounts.policy.map(order)
    accounts = accounts.sort_values(["_order", "account"]).drop(columns="_order").reset_index(drop=True)
    summary["_order"] = summary.policy.map(order)
    summary = summary.sort_values("_order").drop(columns="_order").reset_index(drop=True)
    cohorts = summarize_cohorts(accounts)
    skips = summarize_skip_reasons(decisions)
    transitions = transition_matrix(accounts)
    hashes = {
        **canonical_hashes,
        "upstream_opportunities.csv": opportunity_hash,
        "cached_mnq_1m_candles.csv": minute_hash,
        "cached_mnq_1m_manifest.json": minute_manifest_hash,
    }
    audit = audit_run(
        prepared, windows, accounts, decisions, safe_ledgers, summary,
        transitions, hashes_ok=source_audit.get("status") == "PASS",
    )
    if audit["status"] != "PASS":
        raise RuntimeError(f"safeguard replay audit failed: {audit['failed']}")

    output.mkdir(parents=True)
    (output / "source").mkdir()
    accounts.to_csv(output / "accounts.csv", index=False)
    decisions.to_csv(output / "decisions.csv", index=False)
    safe_ledgers.to_csv(output / "account_ledger.csv", index=False)
    control_trades.to_csv(output / "control_account_trades.csv", index=False)
    control_ledgers.to_csv(output / "control_account_ledger.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    cohorts.to_csv(output / "start_month_summary.csv", index=False)
    skips.to_csv(output / "skip_reasons.csv", index=False)
    transitions.to_csv(output / "transition_matrix.csv", index=False)
    export_windows = windows.copy()
    export_windows["eligible_dates"] = export_windows.eligible_dates.map(";".join)
    export_windows.to_csv(output / "start_windows.csv", index=False)
    lineage_columns = [
        "candidate_id", "source_opportunity_id", "entry_time", "side", "instrument_id",
        "structural_signal_bar_open", "structural_available_at", "signal_close",
        "structural_stop", "planned_entry_price", "planned_loss_per_contract", "risk_source",
    ]
    prepared.loc[prepared.sleeve.eq(TREND_SLEEVE), lineage_columns].to_csv(
        output / "signal_risk_lineage.csv", index=False
    )
    gap_diagnostic = entry_gap_diagnostic(prepared)
    metadata = protocol_metadata(input_dir, hashes, gap_diagnostic)
    metadata["runtime_seconds"] = time.perf_counter() - started
    (output / "metadata.json").write_text(
        json.dumps(clean(metadata), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (output / "input_hashes.json").write_text(
        json.dumps(hashes, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output / "audit.json").write_text(
        json.dumps(clean(audit), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (output / "entry_gap_diagnostic.json").write_text(
        json.dumps(clean(gap_diagnostic), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    result = {
        "metadata": metadata,
        "summary": summary.to_dict("records"),
        "skip_reasons": skips.to_dict("records"),
        "transition_matrix": transitions.to_dict("records"),
        "audit": audit,
    }
    (output / "results.json").write_text(
        json.dumps(clean(result), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    write_report(output, summary, cohorts, skips, transitions, audit, gap_diagnostic)

    source_names = [
        "mnq_precision_frontier_safeguards.py",
        "run_mnq_precision_frontier_safeguards.py",
        "test_mnq_precision_frontier_safeguards.py",
        "test_mnq_precision_frontier_safeguards_independent.py",
    ]
    source_hashes = {}
    for name in source_names:
        path = PROJECT / "experiments" / name
        if path.is_file():
            shutil.copy2(path, output / "source" / name)
            source_hashes[name] = sha256(path)
    (output / "source_hashes.json").write_text(
        json.dumps(source_hashes, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    print("\nPerformance board", flush=True)
    for row in summary.itertuples(index=False):
        print(
            f"{row.policy}: pass {row.passes}/100; breach {row.breaches}/100; "
            f"protected {row.protected_halts}/100; unfinished {row.unfinished}/100; "
            f"median P/L ${row.median_net_pnl:,.2f}; trades {row.total_account_trades}",
            flush=True,
        )
    print(f"AUDIT {audit['status']} {audit['passed']}/{audit['total']}", flush=True)
    print(f"REPORT {output / 'RESULTS.md'}", flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--opportunities", type=Path, default=DEFAULT_OPPORTUNITIES)
    parser.add_argument("--minute", type=Path, default=DEFAULT_MINUTE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.input, args.opportunities, args.minute, args.output)


if __name__ == "__main__":
    main()
