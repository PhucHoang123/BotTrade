"""Pure account replay helpers for the frozen MNQ precision-frontier stream.

This module does not generate signals or select strategy configurations.  It
only replays already-routed, one-contract trades through the project's existing
closed-equity EOD account overlay.  The marked path is reported as a diagnostic
and never changes the overlay's pass/breach decision.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
import json
import math

import numpy as np
import pandas as pd

from experiments.mnq_eod_account_overlay import simulate_account


ACTIVE_START = "2026-03-02"
ACTIVE_END = "2026-10-13"
FOLLOWUP_SESSIONS = 52
EXPECTED_ACCOUNTS = 100
POLICIES = {"fixed_1": 1, "cushion_max_5": 5}
NEW_YORK = "America/New_York"


def _date_text(value) -> str:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert(NEW_YORK).tz_localize(None)
    return stamp.strftime("%Y-%m-%d")


def _eligible_date_values(eligible_dates) -> list[str]:
    if isinstance(eligible_dates, pd.DataFrame):
        if "session_date" in eligible_dates:
            values = eligible_dates["session_date"]
        elif "date" in eligible_dates:
            values = eligible_dates["date"]
        else:
            raise ValueError("eligible dates require session_date or date")
    elif isinstance(eligible_dates, pd.Series):
        values = eligible_dates
    else:
        values = list(eligible_dates)
    dates = [_date_text(value) for value in values]
    if len(dates) != len(set(dates)):
        raise ValueError("eligible session dates must be unique")
    return sorted(dates)


def build_active_windows(
    eligible_dates,
    *,
    start: str = ACTIVE_START,
    end: str = ACTIVE_END,
    sessions: int = FOLLOWUP_SESSIONS,
) -> pd.DataFrame:
    """Return every equal-length sliding window in the declared active period."""
    if type(sessions) is not int or sessions < 1:
        raise ValueError("sessions must be a positive integer")
    start_text, end_text = _date_text(start), _date_text(end)
    if start_text > end_text:
        raise ValueError("active start must not be after active end")
    dates = [
        value for value in _eligible_date_values(eligible_dates)
        if start_text <= value <= end_text
    ]
    if len(dates) < sessions:
        raise ValueError("not enough active eligible sessions for one window")
    rows = []
    for offset in range(len(dates) - sessions + 1):
        selected = tuple(dates[offset:offset + sessions])
        rows.append({
            "account": offset + 1,
            "first_session": selected[0],
            "last_session": selected[-1],
            "planned_sessions": sessions,
            "eligible_dates": selected,
        })
    return pd.DataFrame(rows)


def _parse_marked_offsets(value) -> tuple[float, ...]:
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, (list, tuple, np.ndarray)):
        raise ValueError("marked_offsets must be a JSON array or sequence")
    offsets = tuple(float(item) for item in value)
    if not offsets or not all(math.isfinite(item) for item in offsets):
        raise ValueError("marked_offsets must contain finite values")
    return offsets


def prepare_canonical_trades(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize the frozen one-contract trade stream."""
    required = {
        "candidate_id", "evaluation_kind", "entry_time", "exit_time",
        "entry_session_date", "quantity", "gross_before_costs",
        "commission_dollars", "slippage_dollars", "modeled_costs",
        "net_dollars", "marked_offsets",
    }
    missing = required - set(frame)
    if missing:
        raise ValueError(f"canonical trade stream missing {sorted(missing)}")
    trades = frame.copy()
    trades["entry_time"] = pd.to_datetime(trades.entry_time, utc=True, errors="raise")
    trades["exit_time"] = pd.to_datetime(trades.exit_time, utc=True, errors="raise")
    trades["position_free_at"] = trades.exit_time
    trades["entry_session_date"] = trades.entry_session_date.map(_date_text)
    derived_session_dates = trades.entry_time.dt.tz_convert(NEW_YORK).dt.strftime(
        "%Y-%m-%d"
    )
    if not trades.entry_session_date.eq(derived_session_dates).all():
        raise ValueError("entry_session_date disagrees with the New York entry date")
    for column in (
        "quantity", "gross_before_costs", "commission_dollars",
        "slippage_dollars", "modeled_costs", "net_dollars",
    ):
        trades[column] = pd.to_numeric(trades[column], errors="raise")
    if trades.candidate_id.astype(str).duplicated().any():
        raise ValueError("canonical candidate IDs must be unique")
    if not trades.quantity.eq(1).all():
        raise ValueError("canonical trades must be one-contract outcomes")
    if (trades.exit_time < trades.entry_time).any():
        raise ValueError("a canonical exit precedes its entry")
    if not np.allclose(
        trades.commission_dollars + trades.slippage_dollars,
        trades.modeled_costs,
        rtol=0.0,
        atol=1e-9,
    ):
        raise ValueError("canonical modeled costs do not reconcile")
    if not np.allclose(
        trades.gross_before_costs - trades.modeled_costs,
        trades.net_dollars,
        rtol=0.0,
        atol=1e-9,
    ):
        raise ValueError("canonical net economics do not reconcile")
    trades["marked_offsets"] = trades.marked_offsets.map(_parse_marked_offsets)
    last_marks = trades.marked_offsets.map(lambda values: values[-1]).astype(float)
    if not np.allclose(last_marks, trades.net_dollars, rtol=0.0, atol=1e-9):
        raise ValueError("the final marked offset must equal one-contract net P/L")
    trades = trades.sort_values("entry_time", kind="mergesort").reset_index(drop=True)
    prior_free = trades.position_free_at.shift()
    if (trades.entry_time.loc[prior_free.notna()] < prior_free.dropna()).any():
        raise ValueError("canonical trades overlap")
    return trades


def slice_window_trades(
    trades: pd.DataFrame,
    eligible_dates: Iterable[str],
) -> pd.DataFrame:
    """Select complete canonical trades by their New York entry session."""
    if "entry_session_date" not in trades:
        raise ValueError("prepared trades require entry_session_date")
    allowed = {_date_text(value) for value in eligible_dates}
    return trades.loc[trades.entry_session_date.isin(allowed)].copy()


def marked_path_diagnostics(
    account_trades: pd.DataFrame,
    ledger: pd.DataFrame,
    *,
    starting_balance: float = 25_000.0,
    initial_floor: float = 24_000.0,
) -> dict:
    """Measure scaled intratrade marks without changing account termination."""
    if len(account_trades) != len(ledger):
        raise ValueError("account trades and ledger must have equal lengths")
    if account_trades.empty:
        return {
            "maximum_marked_drawdown": 0.0,
            "minimum_marked_floor_cushion": float(starting_balance - initial_floor),
            "intratrade_floor_crossed": False,
        }
    required_trades = {"quantity", "marked_offsets", "account_net_dollars"}
    required_ledger = {"closed_balance", "active_floor", "trade_net_pnl"}
    if missing := required_trades - set(account_trades):
        raise ValueError(f"account trades missing marked fields: {sorted(missing)}")
    if missing := required_ledger - set(ledger):
        raise ValueError(f"ledger missing marked fields: {sorted(missing)}")
    peak = float(starting_balance)
    maximum = 0.0
    minimum_cushion = float("inf")
    crossed = False
    prior_close = float(starting_balance)
    for trade, mark in zip(
        account_trades.reset_index(drop=True).itertuples(index=False),
        ledger.reset_index(drop=True).itertuples(index=False),
    ):
        quantity = int(trade.quantity)
        offsets = _parse_marked_offsets(trade.marked_offsets)
        closed_before = float(mark.closed_balance) - float(mark.trade_net_pnl)
        floor = float(mark.active_floor)
        if not math.isclose(closed_before, prior_close, abs_tol=1e-8):
            raise ValueError("ledger closed-balance sequence is discontinuous")
        if not math.isclose(
            float(trade.account_net_dollars), float(mark.trade_net_pnl), abs_tol=1e-8
        ):
            raise ValueError("account trade P/L disagrees with ledger trade P/L")
        if not math.isclose(
            quantity * offsets[-1], float(trade.account_net_dollars), abs_tol=1e-8
        ):
            raise ValueError("scaled final marked offset disagrees with account P/L")
        for offset_number, offset in enumerate(offsets):
            marked_equity = closed_before + quantity * offset
            peak = max(peak, marked_equity)
            maximum = max(maximum, peak - marked_equity)
            minimum_cushion = min(minimum_cushion, marked_equity - floor)
            if offset_number < len(offsets) - 1:
                crossed = crossed or marked_equity <= floor + 1e-9
        expected_close = closed_before + float(trade.account_net_dollars)
        if not math.isclose(expected_close, float(mark.closed_balance), abs_tol=1e-8):
            raise ValueError("marked trade does not reconcile to ledger close")
        peak = max(peak, float(mark.closed_balance))
        maximum = max(maximum, peak - float(mark.closed_balance))
        prior_close = float(mark.closed_balance)
    return {
        "maximum_marked_drawdown": float(maximum),
        "minimum_marked_floor_cushion": float(minimum_cushion),
        "intratrade_floor_crossed": bool(crossed),
    }


def _elapsed_fields(window, summary: dict, used: pd.DataFrame) -> dict:
    dates = tuple(window.eligible_dates)
    stop_time = summary["stop_time"]
    terminal = summary["status"] in {"passed", "breached"}
    if terminal:
        if stop_time is None or used.empty:
            raise ValueError("terminal account requires a stop trade and time")
        stop_session = _date_text(pd.Timestamp(stop_time))
        if stop_session not in dates:
            raise ValueError("terminal stop falls outside its account window")
        observed_sessions = dates.index(stop_session) + 1
        observed_last = stop_session
    else:
        stop_session = None
        observed_sessions = len(dates)
        observed_last = dates[-1]
    calendar_days = (
        pd.Timestamp(observed_last) - pd.Timestamp(dates[0])
    ).days + 1
    return {
        "stop_session": stop_session,
        "eligible_sessions_observed": int(observed_sessions),
        "calendar_days_observed": int(calendar_days),
    }


def run_account_scenarios(
    trades: pd.DataFrame,
    windows: pd.DataFrame,
    *,
    policies: Mapping[str, int] = POLICIES,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Replay each window independently under fixed-one and max-five sizing."""
    required_windows = {
        "account", "first_session", "last_session", "planned_sessions",
        "eligible_dates",
    }
    if missing := required_windows - set(windows):
        raise ValueError(f"windows missing {sorted(missing)}")
    if not policies:
        raise ValueError("at least one policy is required")
    accounts: list[dict] = []
    trade_frames: list[pd.DataFrame] = []
    ledger_frames: list[pd.DataFrame] = []
    for policy, maximum in policies.items():
        if not isinstance(policy, str) or not policy:
            raise ValueError("policy names must be nonempty strings")
        if type(maximum) is not int or not 1 <= maximum <= 5:
            raise ValueError("policy maximum contracts must be in 1..5")
        for window in windows.itertuples(index=False):
            selected = slice_window_trades(trades, window.eligible_dates)
            summary, ledger, used = simulate_account(
                selected,
                max_contracts=maximum,
            )
            marked = marked_path_diagnostics(used, ledger)
            elapsed = _elapsed_fields(window, summary, used)
            experiment_id = f"{policy}-{int(window.account):03d}"
            accounts.append({
                "experiment_id": experiment_id,
                "policy": policy,
                "account": int(window.account),
                "first_session": window.first_session,
                "last_session": window.last_session,
                "planned_sessions": int(window.planned_sessions),
                "outcome": summary["status"],
                **summary,
                **elapsed,
                **marked,
            })
            if not used.empty:
                exported = used.copy()
                exported.insert(0, "experiment_id", experiment_id)
                exported.insert(1, "policy", policy)
                exported.insert(2, "account", int(window.account))
                exported.insert(3, "first_session", window.first_session)
                exported.insert(4, "last_session", window.last_session)
                trade_frames.append(exported)
            if not ledger.empty:
                exported = ledger.copy()
                exported.insert(0, "experiment_id", experiment_id)
                exported.insert(1, "policy", policy)
                exported.insert(2, "account", int(window.account))
                exported.insert(3, "first_session", window.first_session)
                exported.insert(4, "last_session", window.last_session)
                ledger_frames.append(exported)
    account_frame = pd.DataFrame(accounts)
    trade_frame = pd.concat(trade_frames, ignore_index=True) if trade_frames else pd.DataFrame()
    ledger_frame = pd.concat(ledger_frames, ignore_index=True) if ledger_frames else pd.DataFrame()
    return account_frame, trade_frame, ledger_frame


def _median_for_outcome(group: pd.DataFrame, outcome: str, column: str):
    selected = group.loc[group.outcome.eq(outcome), column]
    return float(selected.median()) if len(selected) else None


def summarize_accounts(
    accounts: pd.DataFrame,
    account_trades: pd.DataFrame,
) -> pd.DataFrame:
    """Build one reconciled performance row per account-sizing policy."""
    if accounts.empty:
        raise ValueError("account results are empty")
    rows = []
    for policy, group in accounts.groupby("policy", sort=False):
        trades = account_trades.loc[account_trades.policy.eq(policy)] if len(account_trades) else pd.DataFrame()
        total_trades = int(group.trades.sum())
        passes = int(group.outcome.eq("passed").sum())
        breaches = int(group.outcome.eq("breached").sum())
        unfinished = int(group.outcome.eq("unfinished").sum())
        quantities = (
            trades.quantity.astype(int).value_counts().to_dict()
            if len(trades) else {}
        )
        rows.append({
            "policy": policy,
            "max_contracts": int(group.max_contracts.iloc[0]),
            "accounts": int(len(group)),
            "passes": passes,
            "breaches": breaches,
            "unfinished": unfinished,
            "pass_rate_pct": float(100 * passes / len(group)),
            "breach_rate_pct": float(100 * breaches / len(group)),
            "unfinished_rate_pct": float(100 * unfinished / len(group)),
            "zero_trade_accounts": int(group.trades.eq(0).sum()),
            "total_account_trades": total_trades,
            "pooled_win_rate_pct": (
                float(100 * group.wins.sum() / total_trades) if total_trades else None
            ),
            "mean_trades_per_account": float(group.trades.mean()),
            "median_trades_per_account": float(group.trades.median()),
            "mean_net_pnl": float(group.net_pnl.mean()),
            "median_net_pnl": float(group.net_pnl.median()),
            "minimum_net_pnl": float(group.net_pnl.min()),
            "maximum_net_pnl": float(group.net_pnl.max()),
            "median_final_balance": float(group.final_balance.median()),
            "median_closed_drawdown": float(group.maximum_closed_drawdown.median()),
            "worst_closed_drawdown": float(group.maximum_closed_drawdown.max()),
            "median_marked_drawdown": float(group.maximum_marked_drawdown.median()),
            "worst_marked_drawdown": float(group.maximum_marked_drawdown.max()),
            "minimum_closed_floor_cushion": float(group.minimum_closed_floor_cushion.min()),
            "minimum_marked_floor_cushion": float(group.minimum_marked_floor_cushion.min()),
            "accounts_with_intratrade_floor_cross": int(group.intratrade_floor_crossed.sum()),
            "median_sessions_to_pass": _median_for_outcome(group, "passed", "eligible_sessions_observed"),
            "median_sessions_to_breach": _median_for_outcome(group, "breached", "eligible_sessions_observed"),
            "median_calendar_days_to_pass": _median_for_outcome(group, "passed", "calendar_days_observed"),
            "median_calendar_days_to_breach": _median_for_outcome(group, "breached", "calendar_days_observed"),
            "median_trades_to_pass": _median_for_outcome(group, "passed", "trades"),
            "median_trades_to_breach": _median_for_outcome(group, "breached", "trades"),
            "modeled_costs": float(group.modeled_costs.sum()),
            **{f"trades_at_{quantity}": int(quantities.get(quantity, 0)) for quantity in range(1, 6)},
            **{
                f"accounts_reaching_{quantity}": int(group.maximum_quantity.ge(quantity).sum())
                for quantity in range(1, 6)
            },
        })
    return pd.DataFrame(rows)


def summarize_start_cohorts(accounts: pd.DataFrame) -> pd.DataFrame:
    """Summarize outcomes by policy and account-start month."""
    if accounts.empty:
        return pd.DataFrame()
    frame = accounts.copy()
    frame["start_month"] = frame.first_session.astype(str).str[:7]
    rows = []
    for (policy, month), group in frame.groupby(["policy", "start_month"], sort=True):
        passes = int(group.outcome.eq("passed").sum())
        breaches = int(group.outcome.eq("breached").sum())
        unfinished = int(group.outcome.eq("unfinished").sum())
        rows.append({
            "policy": policy,
            "start_month": month,
            "accounts": int(len(group)),
            "passes": passes,
            "breaches": breaches,
            "unfinished": unfinished,
            "pass_rate_pct": float(100 * passes / len(group)),
            "breach_rate_pct": float(100 * breaches / len(group)),
            "median_net_pnl": float(group.net_pnl.median()),
            "median_closed_drawdown": float(group.maximum_closed_drawdown.median()),
        })
    return pd.DataFrame(rows)


def audit_account_results(
    trades: pd.DataFrame,
    windows: pd.DataFrame,
    accounts: pd.DataFrame,
    account_trades: pd.DataFrame,
    ledgers: pd.DataFrame,
    summary: pd.DataFrame,
    *,
    expected_accounts: int | None = EXPECTED_ACCOUNTS,
    expected_sessions: int = FOLLOWUP_SESSIONS,
    provenance_checks: Mapping[str, bool] | None = None,
) -> dict:
    """Reconcile account exports and return a machine-readable audit."""
    checks: list[dict] = []

    def check(name: str, passed, detail) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": str(detail)})

    if provenance_checks:
        for name, passed in provenance_checks.items():
            check(name, passed, "verified" if passed else "failed")
    check(
        "window_count",
        expected_accounts is None or len(windows) == expected_accounts,
        len(windows),
    )
    check("window_starts_unique", windows.first_session.nunique() == len(windows), len(windows))
    check(
        "equal_window_lengths",
        windows.planned_sessions.eq(expected_sessions).all()
        and windows.eligible_dates.map(len).eq(expected_sessions).all(),
        expected_sessions,
    )
    consecutive = all(
        tuple(windows.iloc[index].eligible_dates[1:])
        == tuple(windows.iloc[index + 1].eligible_dates[:-1])
        for index in range(max(0, len(windows) - 1))
    )
    check("windows_are_consecutive_slides", consecutive, len(windows))
    check("canonical_ids_unique", trades.candidate_id.astype(str).is_unique, len(trades))
    check(
        "canonical_evaluation_inventory",
        set(trades.evaluation_kind) == {"walk_forward_test", "partial_monitor"},
        dict(trades.evaluation_kind.value_counts()),
    )
    expected_rows = len(windows) * len(POLICIES)
    check("account_row_count", len(accounts) == expected_rows, len(accounts))
    policy_counts = accounts.policy.value_counts().to_dict()
    check(
        "policy_account_counts",
        all(policy_counts.get(name, 0) == len(windows) for name in POLICIES),
        policy_counts,
    )
    check(
        "outcome_inventory",
        set(accounts.outcome).issubset({"passed", "breached", "unfinished"}),
        dict(accounts.outcome.value_counts()),
    )
    if len(account_trades):
        economics = np.allclose(
            account_trades.account_net_dollars,
            account_trades.quantity * account_trades.per_contract_net_dollars,
            rtol=0.0,
            atol=1e-9,
        )
        costs = np.allclose(
            account_trades.account_modeled_costs,
            account_trades.quantity * (
                account_trades.commission_dollars + account_trades.slippage_dollars
            ),
            rtol=0.0,
            atol=1e-9,
        )
        check("scaled_trade_economics", economics and costs, len(account_trades))
        fixed = account_trades.loc[account_trades.policy.eq("fixed_1")]
        scaled = account_trades.loc[account_trades.policy.eq("cushion_max_5")]
        check("fixed_one_quantities", fixed.quantity.eq(1).all(), len(fixed))
        expected_quantity = np.minimum(
            5,
            np.maximum(1, np.floor(scaled.cushion_before_entry / 250.0).astype(int) + 1),
        )
        check(
            "max_five_cushion_ladder",
            np.array_equal(scaled.quantity.astype(int).to_numpy(), expected_quantity),
            len(scaled),
        )
        account_lookup = accounts.set_index("experiment_id")
        membership = True
        for experiment_id, group in account_trades.groupby("experiment_id", sort=False):
            account = account_lookup.loc[experiment_id]
            allowed = set(
                windows.loc[windows.account.eq(int(account.account)), "eligible_dates"].iloc[0]
            )
            if not set(group.entry_session_date.astype(str)).issubset(allowed):
                membership = False
                break
        check("trade_window_membership", membership, len(account_trades))
    else:
        check("scaled_trade_economics", accounts.trades.sum() == 0, 0)
        check("fixed_one_quantities", True, 0)
        check("max_five_cushion_ladder", True, 0)
        check("trade_window_membership", True, 0)
    grouped_trades = (
        account_trades.groupby("experiment_id").size().to_dict()
        if len(account_trades) else {}
    )
    grouped_ledger = (
        ledgers.groupby("experiment_id").size().to_dict()
        if len(ledgers) else {}
    )
    row_counts = all(
        int(row.trades) == grouped_trades.get(row.experiment_id, 0)
        == grouped_ledger.get(row.experiment_id, 0)
        for row in accounts.itertuples(index=False)
    )
    check("account_trade_ledger_counts", row_counts, int(accounts.trades.sum()))
    account_net = (
        account_trades.groupby("experiment_id").account_net_dollars.sum().to_dict()
        if len(account_trades) else {}
    )
    cash_reconciles = all(
        math.isclose(
            float(row.final_balance),
            float(row.starting_balance) + float(account_net.get(row.experiment_id, 0.0)),
            abs_tol=1e-8,
        )
        for row in accounts.itertuples(index=False)
    )
    check("account_cash_reconciliation", cash_reconciles, len(accounts))
    terminal = accounts.outcome.isin({"passed", "breached"})
    terminal_ok = accounts.loc[terminal, "stop_time"].notna().all()
    terminal_ok &= accounts.loc[~terminal, "stop_time"].isna().all()
    terminal_ok &= accounts.loc[accounts.outcome.eq("passed"), "final_balance"].ge(
        accounts.loc[accounts.outcome.eq("passed"), "pass_target"] - 1e-9
    ).all()
    terminal_ok &= accounts.loc[accounts.outcome.eq("breached"), "final_balance"].le(
        accounts.loc[accounts.outcome.eq("breached"), "active_floor_at_stop"] + 1e-9
    ).all()
    check("terminal_account_states", terminal_ok, int(terminal.sum()))
    check(
        "summary_account_counts",
        int(summary.accounts.sum()) == len(accounts)
        and int((summary.passes + summary.breaches + summary.unfinished).sum()) == len(accounts),
        len(summary),
    )
    marked_ok = np.isfinite(accounts.maximum_marked_drawdown).all()
    marked_ok &= accounts.maximum_marked_drawdown.ge(accounts.maximum_closed_drawdown - 1e-9).all()
    check("marked_diagnostics_complete", marked_ok, len(accounts))
    failed = [item["name"] for item in checks if not item["passed"]]
    return {
        "status": "PASS" if not failed else "FAIL",
        "passed": len(checks) - len(failed),
        "total": len(checks),
        "failed": failed,
        "checks": checks,
    }

