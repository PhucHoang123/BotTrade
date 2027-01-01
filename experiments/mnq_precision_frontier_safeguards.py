"""Causal safeguards and flexible sizing for the frozen MNQ frontier trades.

The strategy, candidate order, entries and exits remain frozen.  This module
decides quantity immediately before each candidate entry using only account
state and signal-time information.  It intentionally does not reuse the older
account overlay because that overlay sizes from exit-ordered rows and always
forces at least one contract.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Iterable, Mapping
import math

import numpy as np
import pandas as pd

from experiments.mnq_precision_frontier_accounts import (
    _date_text,
    marked_path_diagnostics,
    slice_window_trades,
)


NEW_YORK = "America/New_York"
TREND_SLEEVE = "TREND_PULLBACK"
CASH_SLEEVE = "CASH_MOMENTUM"
MNQ_POINT_VALUE = 2.0
ENTRY_SLIPPAGE_POINTS = 0.25
EXIT_SLIPPAGE_POINTS = 0.25
ROUND_TRIP_COMMISSION = 1.0
CANONICAL_COST_PER_CONTRACT = 2.0
CASH_MINIMUM_ROOM = 250.0


@dataclass(frozen=True)
class PolicyConfig:
    """Frozen pre-entry account-control policy."""

    name: str
    reserve: float
    daily_loss_limit: float
    equity_fraction: float
    usable_fraction: float
    max_contracts: int = 5
    cash_minimum_room: float = CASH_MINIMUM_ROOM
    cluster_brake: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("policy name is required")
        if self.reserve < 0 or self.daily_loss_limit <= 0:
            raise ValueError("reserve must be nonnegative and daily loss positive")
        if not 0 < self.equity_fraction <= 1:
            raise ValueError("equity_fraction must be in (0, 1]")
        if not 0 < self.usable_fraction <= 1:
            raise ValueError("usable_fraction must be in (0, 1]")
        if type(self.max_contracts) is not int or not 1 <= self.max_contracts <= 5:
            raise ValueError("max_contracts must be an integer from 1 through 5")
        if self.cash_minimum_room <= 0:
            raise ValueError("cash_minimum_room must be positive")


SAFEGUARD_POLICIES: dict[str, PolicyConfig] = {
    "balanced_reserve_v1": PolicyConfig(
        "balanced_reserve_v1", reserve=200.0, daily_loss_limit=250.0,
        equity_fraction=0.008, usable_fraction=0.25,
    ),
    "fast_reserve_v1": PolicyConfig(
        "fast_reserve_v1", reserve=150.0, daily_loss_limit=300.0,
        equity_fraction=0.010, usable_fraction=0.35,
    ),
    "balanced_cluster_brake_v1": PolicyConfig(
        "balanced_cluster_brake_v1", reserve=200.0, daily_loss_limit=250.0,
        equity_fraction=0.008, usable_fraction=0.25, cluster_brake=True,
    ),
}


def ceil_half_dollar(value: float) -> float:
    """Round a finite nonnegative dollar risk upward to the next $0.50."""
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError("risk must be finite and nonnegative")
    return math.ceil(value * 2.0 - 1e-12) / 2.0


def planned_trend_loss(row: Mapping) -> float:
    """Return causal one-contract stop loss from signal close and structure.

    The planned entry is the completed signal-bar close plus 0.25 point of
    adverse entry slippage.  The stop exit includes another 0.25 point of
    adverse slippage and $1 round-trip commission.  MNQ is modeled at $2 per
    point.  Actual next-open fill, exit and realized outcome are never inputs.
    """
    side = int(row["side"])
    if side not in {-1, 1}:
        raise ValueError("trend side must be -1 or 1")
    signal_close = float(row["signal_close"])
    stop = float(row["structural_stop"])
    if not math.isfinite(signal_close) or not math.isfinite(stop):
        raise ValueError("trend signal close and stop must be finite")
    planned_entry = signal_close + side * ENTRY_SLIPPAGE_POINTS
    entry_to_stop = (planned_entry - stop) * side
    if entry_to_stop <= 0:
        raise ValueError("structural stop must be adverse to planned entry")
    raw_loss = (
        (entry_to_stop + EXIT_SLIPPAGE_POINTS) * MNQ_POINT_VALUE
        + ROUND_TRIP_COMMISSION
    )
    return ceil_half_dollar(raw_loss)


def prepare_safeguard_inputs(
    canonical: pd.DataFrame,
    trend_opportunities: pd.DataFrame,
    signal_bars: pd.DataFrame,
) -> pd.DataFrame:
    """Attach causal structural-stop risk to prepared canonical trades.

    ``canonical`` must already have passed ``prepare_canonical_trades``.  The
    join is by the immutable upstream opportunity ID.  Trend signal bars are
    joined by the declared signal-bar timestamp and instrument, never by the
    realized entry or exit price.
    """
    trade_required = {
        "candidate_id", "sleeve", "source_opportunity_id", "entry_time",
        "exit_time", "entry_session_date", "source_available_at", "side",
        "instrument_id", "quantity", "modeled_costs", "net_dollars",
        "marked_offsets", "position_free_at",
    }
    if missing := trade_required - set(canonical):
        raise ValueError(f"canonical trades missing safeguard fields: {sorted(missing)}")
    source_required = {
        "opportunity_id", "family", "prospective_fill_time", "signal_bar_open",
        "source_available_at", "side", "stop", "instrument_id",
    }
    if missing := source_required - set(trend_opportunities):
        raise ValueError(f"trend opportunities missing fields: {sorted(missing)}")
    bar_required = {"timestamp", "instrument_id", "close"}
    if missing := bar_required - set(signal_bars):
        raise ValueError(f"signal bars missing fields: {sorted(missing)}")

    trades = canonical.copy()
    trades["entry_time"] = pd.to_datetime(trades.entry_time, utc=True, errors="raise")
    trades["exit_time"] = pd.to_datetime(trades.exit_time, utc=True, errors="raise")
    trades["source_available_at"] = pd.to_datetime(
        trades.source_available_at, utc=True, errors="raise"
    )
    if not trades.quantity.eq(1).all():
        raise ValueError("safeguard source trades must be one-contract outcomes")
    if not np.allclose(trades.modeled_costs.astype(float), CANONICAL_COST_PER_CONTRACT):
        raise ValueError("canonical per-contract round-trip cost changed")
    if not trades.sleeve.isin({TREND_SLEEVE, CASH_SLEEVE}).all():
        raise ValueError("unsupported sleeve in canonical stream")
    if (trades.source_available_at > trades.entry_time).any():
        raise ValueError("a canonical source becomes available after entry")
    exit_dates = trades.exit_time.dt.tz_convert(NEW_YORK).dt.strftime("%Y-%m-%d")
    if not exit_dates.eq(trades.entry_session_date.map(_date_text)).all():
        raise ValueError("cross-session canonical positions are not supported")
    ordered = trades.sort_values("entry_time", kind="mergesort")
    if (ordered.entry_time.iloc[1:].reset_index(drop=True)
            < ordered.exit_time.iloc[:-1].reset_index(drop=True)).any():
        raise ValueError("canonical positions overlap")

    source = trend_opportunities.copy()
    source = source.loc[source.family.eq(TREND_SLEEVE)].copy()
    source["opportunity_id"] = pd.to_numeric(source.opportunity_id, errors="raise").astype("int64")
    if source.opportunity_id.duplicated().any():
        raise ValueError("trend opportunity IDs must be unique")
    for column in ("prospective_fill_time", "signal_bar_open", "source_available_at"):
        source[column] = pd.to_datetime(source[column], utc=True, errors="raise")
    source["instrument_id"] = pd.to_numeric(source.instrument_id, errors="raise").astype("int64")
    source["side"] = pd.to_numeric(source.side, errors="raise").astype("int64")
    source["stop"] = pd.to_numeric(source.stop, errors="raise")
    source = source.rename(columns={
        "opportunity_id": "joined_opportunity_id",
        "prospective_fill_time": "structural_fill_time",
        "signal_bar_open": "structural_signal_bar_open",
        "source_available_at": "structural_available_at",
        "side": "structural_side",
        "stop": "structural_stop",
        "instrument_id": "structural_instrument_id",
    })

    bars = signal_bars.copy()
    bars["timestamp"] = pd.to_datetime(bars.timestamp, utc=True, errors="raise")
    bars["instrument_id"] = pd.to_numeric(bars.instrument_id, errors="raise").astype("int64")
    bars["close"] = pd.to_numeric(bars.close, errors="raise")
    if bars.duplicated(["timestamp", "instrument_id"]).any():
        raise ValueError("signal bars must be unique by timestamp and instrument")
    if (~np.isfinite(bars.close) | bars.close.le(0)).any():
        raise ValueError("signal-bar closes must be finite and positive")
    bars = bars.rename(columns={"timestamp": "structural_signal_bar_open", "close": "signal_close"})

    trades["source_opportunity_id"] = pd.to_numeric(
        trades.source_opportunity_id, errors="raise"
    ).astype("int64")
    # Opportunity IDs are local to each upstream artifact.  A cash ID may
    # numerically equal a scalp ID, so only trend rows receive a scalp join key.
    trades["trend_join_id"] = np.where(
        trades.sleeve.eq(TREND_SLEEVE), trades.source_opportunity_id, -1
    ).astype("int64")
    result = trades.merge(
        source[[
            "joined_opportunity_id", "structural_fill_time",
            "structural_signal_bar_open", "structural_available_at",
            "structural_side", "structural_stop", "structural_instrument_id",
        ]],
        left_on="trend_join_id", right_on="joined_opportunity_id",
        how="left", validate="many_to_one",
    )
    result = result.merge(
        bars[["structural_signal_bar_open", "instrument_id", "signal_close"]]
        .rename(columns={"instrument_id": "bar_instrument_id"}),
        left_on=["structural_signal_bar_open", "structural_instrument_id"],
        right_on=["structural_signal_bar_open", "bar_instrument_id"],
        how="left", validate="many_to_one",
    )
    trend = result.sleeve.eq(TREND_SLEEVE)
    required_joined = [
        "joined_opportunity_id", "structural_fill_time",
        "structural_signal_bar_open", "structural_available_at",
        "structural_side", "structural_stop", "structural_instrument_id",
        "bar_instrument_id", "signal_close",
    ]
    if result.loc[trend, required_joined].isna().any().any():
        raise ValueError("a trend trade lacks causal structural-stop lineage")
    if result.loc[~trend, "joined_opportunity_id"].notna().any():
        raise ValueError("cash opportunity ID collided with a trend source ID")
    if not result.loc[trend, "structural_fill_time"].eq(result.loc[trend, "entry_time"]).all():
        raise ValueError("trend opportunity maps to a different prospective fill")
    if not (result.loc[trend, "structural_signal_bar_open"] + pd.Timedelta(minutes=1)).eq(
        result.loc[trend, "entry_time"]
    ).all():
        raise ValueError("trend entry is not one minute after its completed signal bar")
    if (result.loc[trend, "structural_available_at"] > result.loc[trend, "entry_time"]).any():
        raise ValueError("structural trend source becomes available after entry")
    if not result.loc[trend, "structural_side"].astype(int).eq(
        result.loc[trend, "side"].astype(int)
    ).all():
        raise ValueError("trend source side disagrees with canonical trade")
    if not result.loc[trend, "structural_instrument_id"].astype(int).eq(
        result.loc[trend, "instrument_id"].astype(int)
    ).all():
        raise ValueError("trend source instrument disagrees with canonical trade")

    result["planned_entry_price"] = np.nan
    result["planned_loss_per_contract"] = np.nan
    for index in result.index[trend]:
        row = result.loc[index]
        result.at[index, "planned_entry_price"] = (
            float(row.signal_close) + int(row.side) * ENTRY_SLIPPAGE_POINTS
        )
        result.at[index, "planned_loss_per_contract"] = planned_trend_loss(row)
    result["risk_source"] = np.where(
        trend, "signal_close_plus_slippage_to_structural_stop", "unbounded_time_exit_cash_cap_1"
    )
    return result.sort_values("entry_time", kind="mergesort").reset_index(drop=True)


def size_decision(
    policy: PolicyConfig,
    row: Mapping,
    state: Mapping,
) -> dict:
    """Make one pre-entry decision without consulting the candidate outcome."""
    cash = float(state["cash"])
    floor = float(state["floor"])
    session_start_cash = float(state["session_start_cash"])
    loss_streak = int(state.get("loss_streak", 0))
    paused = bool(state.get("session_paused", False))
    cushion = cash - floor
    usable = cushion - policy.reserve
    daily_room = cash - (session_start_cash - policy.daily_loss_limit)
    equity_budget = policy.equity_fraction * cash
    usable_budget = policy.usable_fraction * max(0.0, usable)
    budget = max(0.0, min(equity_budget, usable_budget, daily_room))
    common = {
        "cash_before": cash,
        "floor_before": floor,
        "cushion_before": cushion,
        "reserve": policy.reserve,
        "usable_cushion": usable,
        "session_start_cash": session_start_cash,
        "daily_loss_limit": policy.daily_loss_limit,
        "daily_room": daily_room,
        "equity_budget": equity_budget,
        "usable_budget": usable_budget,
        "risk_budget": budget,
        "loss_streak_before": loss_streak,
        "cluster_cap": policy.max_contracts,
    }
    if cushion <= policy.reserve + 1e-9:
        return {**common, "quantity": 0, "decision": "protected_halt", "terminal": True}
    if daily_room <= 1e-9:
        return {**common, "quantity": 0, "decision": "daily_pause", "terminal": False}
    if paused:
        return {**common, "quantity": 0, "decision": "cluster_pause", "terminal": False}
    cluster_cap = policy.max_contracts
    if policy.cluster_brake:
        if loss_streak >= 3:
            return {**common, "cluster_cap": 0, "quantity": 0,
                    "decision": "cluster_pause", "terminal": False}
        if loss_streak == 2:
            cluster_cap = 1
        elif loss_streak == 1:
            cluster_cap = min(cluster_cap, 3)
    common["cluster_cap"] = cluster_cap

    sleeve = str(row["sleeve"])
    if sleeve == CASH_SLEEVE:
        if min(usable, daily_room) + 1e-9 < policy.cash_minimum_room:
            return {**common, "quantity": 0, "decision": "cash_minimum_room", "terminal": False}
        return {**common, "quantity": 1, "decision": "filled", "terminal": False}
    if sleeve != TREND_SLEEVE:
        raise ValueError(f"unsupported sleeve {sleeve!r}")
    planned_loss = float(row["planned_loss_per_contract"])
    if not math.isfinite(planned_loss) or planned_loss <= 0:
        raise ValueError("trend planned loss must be finite and positive")
    quantity = min(cluster_cap, int(math.floor((budget + 1e-9) / planned_loss)))
    if quantity < 1:
        return {**common, "quantity": 0, "decision": "risk_budget", "terminal": False}
    return {**common, "quantity": quantity, "decision": "filled", "terminal": False}


def _elapsed(window_dates: tuple[str, ...], stop_session: str | None) -> tuple[int, int]:
    final = stop_session or window_dates[-1]
    sessions = window_dates.index(final) + 1 if stop_session else len(window_dates)
    days = (pd.Timestamp(final) - pd.Timestamp(window_dates[0])).days + 1
    return int(sessions), int(days)


def simulate_safeguarded_account(
    trades: pd.DataFrame,
    policy: PolicyConfig,
    *,
    eligible_dates: Iterable[str] | None = None,
    starting_balance: float = 25_000.0,
    initial_floor: float = 24_000.0,
    trailing_distance: float = 1_000.0,
    floor_cap: float = 25_100.0,
    pass_target: float = 26_250.0,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Replay one account in entry order with causal sizing and safeguards."""
    if not initial_floor < starting_balance < pass_target:
        raise ValueError("account thresholds must satisfy floor < start < target")
    required = {
        "candidate_id", "entry_time", "exit_time", "entry_session_date", "sleeve",
        "net_dollars", "modeled_costs", "marked_offsets",
    }
    if missing := required - set(trades):
        raise ValueError(f"prepared safeguard trades missing {sorted(missing)}")
    ordered = trades.copy().sort_values("entry_time", kind="mergesort").reset_index(drop=True)
    ordered["entry_time"] = pd.to_datetime(ordered.entry_time, utc=True, errors="raise")
    ordered["exit_time"] = pd.to_datetime(ordered.exit_time, utc=True, errors="raise")
    dates = (
        tuple(_date_text(value) for value in eligible_dates)
        if eligible_dates is not None
        else tuple(sorted(ordered.entry_session_date.map(_date_text).unique()))
    )
    if not dates:
        raise ValueError("eligible_dates may not be empty")
    if tuple(sorted(set(dates))) != dates:
        raise ValueError("eligible_dates must be unique and sorted")
    if not set(ordered.entry_session_date.map(_date_text)).issubset(set(dates)):
        raise ValueError("a trade lies outside eligible_dates")

    cash = float(starting_balance)
    floor = float(initial_floor)
    highest_eod = float(starting_balance)
    peak_closed = float(starting_balance)
    session_start_cash = float(starting_balance)
    current_session: str | None = None
    loss_streak = 0
    session_paused = False
    status = "unfinished"
    stop_time: pd.Timestamp | None = None
    stop_session: str | None = None
    decisions: list[dict] = []
    ledger: list[dict] = []
    filled_count = 0
    closed_cushions = [cash - floor]

    for record in ordered.to_dict("records"):
        session = _date_text(record["entry_session_date"])
        if current_session is not None and session != current_session:
            highest_eod = max(highest_eod, cash)
            floor = max(floor, min(floor_cap, highest_eod - trailing_distance))
            session_start_cash = cash
            loss_streak = 0
            session_paused = False
            closed_cushions.append(cash - floor)
        current_session = session
        state = {
            "cash": cash, "floor": floor, "session_start_cash": session_start_cash,
            "loss_streak": loss_streak, "session_paused": session_paused,
        }
        sizing = size_decision(policy, record, state)
        decision = {
            "candidate_id": record["candidate_id"],
            "entry_time": record["entry_time"],
            "exit_time": record["exit_time"],
            "entry_session_date": session,
            "sleeve": record["sleeve"],
            "risk_source": record.get("risk_source"),
            "signal_close": record.get("signal_close"),
            "structural_stop": record.get("structural_stop"),
            "planned_entry_price": record.get("planned_entry_price"),
            "planned_loss_per_contract": record.get("planned_loss_per_contract"),
            **sizing,
            "filled": sizing["decision"] == "filled",
            "per_contract_net_dollars": float(record["net_dollars"]),
            "account_net_dollars": 0.0,
            "account_modeled_costs": 0.0,
            "cash_after": cash,
            "floor_after": floor,
            "cushion_after": cash - floor,
            "loss_streak_after": loss_streak,
        }
        decisions.append(decision)
        if sizing["terminal"]:
            status = "protected_halt"
            stop_time = record["entry_time"]
            stop_session = session
            break
        quantity = int(sizing["quantity"])
        if quantity == 0:
            continue

        filled_count += 1
        account_net = quantity * float(record["net_dollars"])
        account_costs = quantity * float(record["modeled_costs"])
        cash += account_net
        peak_closed = max(peak_closed, cash)
        closed_cushions.append(cash - floor)
        if account_net < 0:
            loss_streak += 1
        elif account_net > 0:
            loss_streak = 0
        if policy.cluster_brake and loss_streak >= 3:
            session_paused = True
        decision.update(
            account_net_dollars=account_net,
            account_modeled_costs=account_costs,
            cash_after=cash,
            floor_after=floor,
            cushion_after=cash - floor,
            loss_streak_after=loss_streak,
        )
        ledger.append({
            "candidate_id": record["candidate_id"],
            "position_free_at": record["exit_time"],
            "entry_session_date": session,
            "trade_number": filled_count,
            "quantity": quantity,
            "per_contract_net_pnl": float(record["net_dollars"]),
            "trade_net_pnl": account_net,
            "closed_balance": cash,
            "active_floor": floor,
            "floor_cushion": cash - floor,
            "closed_drawdown": peak_closed - cash,
        })
        if cash <= floor + 1e-9:
            status = "breached"
        elif cash >= pass_target - 1e-9:
            status = "passed"
        elif cash - floor <= policy.reserve + 1e-9:
            status = "protected_halt"
        if status != "unfinished":
            stop_time = record["exit_time"]
            stop_session = session
            break

    ledger_frame = pd.DataFrame(ledger)
    decisions_frame = pd.DataFrame(decisions)
    if current_session is not None and status == "unfinished":
        highest_eod = max(highest_eod, cash)
        floor = max(floor, min(floor_cap, highest_eod - trailing_distance))
        closed_cushions.append(cash - floor)
    filled = decisions_frame.loc[decisions_frame.filled].copy() if len(decisions_frame) else pd.DataFrame()
    if len(filled):
        source_by_id = ordered.set_index("candidate_id", drop=False)
        filled["marked_offsets"] = filled.candidate_id.map(source_by_id.marked_offsets)
        marked = marked_path_diagnostics(filled, ledger_frame, starting_balance=starting_balance,
                                         initial_floor=initial_floor)
    else:
        marked = marked_path_diagnostics(pd.DataFrame(), pd.DataFrame(),
                                         starting_balance=starting_balance,
                                         initial_floor=initial_floor)
    # Closed state at an EOD floor update is part of the account path even when
    # no following candidate fills.  Include it in both closed and marked
    # cushion minima so a pre-entry halt cannot disappear from diagnostics.
    marked["minimum_marked_floor_cushion"] = min(
        float(marked["minimum_marked_floor_cushion"]), min(closed_cushions)
    )
    pnl = filled.account_net_dollars.astype(float) if len(filled) else pd.Series(dtype=float)
    if stop_session is None:
        observed_sessions, calendar_days = len(dates), (
            pd.Timestamp(dates[-1]) - pd.Timestamp(dates[0])
        ).days + 1
    else:
        observed_sessions, calendar_days = _elapsed(dates, stop_session)
    summary = {
        "status": status,
        "stop_time": None if stop_time is None else stop_time.isoformat(),
        "stop_session": stop_session,
        "starting_balance": starting_balance,
        "initial_floor": initial_floor,
        "trailing_distance": trailing_distance,
        "floor_cap": floor_cap,
        "pass_target": pass_target,
        "max_contracts": policy.max_contracts,
        "maximum_quantity": int(filled.quantity.max()) if len(filled) else 0,
        "trades": int(len(filled)),
        "wins": int((pnl > 0).sum()),
        "losses": int((pnl < 0).sum()),
        "win_rate": float((pnl > 0).mean() * 100) if len(pnl) else None,
        "net_pnl": float(pnl.sum()),
        "final_balance": cash,
        "active_floor_at_stop": floor,
        "minimum_closed_floor_cushion": float(min(closed_cushions)),
        "maximum_closed_drawdown": (
            float(ledger_frame.closed_drawdown.max()) if len(ledger_frame) else 0.0
        ),
        "modeled_costs": float(filled.account_modeled_costs.sum()) if len(filled) else 0.0,
        "candidate_decisions": int(len(decisions_frame)),
        "skipped_candidates": int((~decisions_frame.filled).sum()) if len(decisions_frame) else 0,
        "unused_candidates_after_stop": int(len(ordered) - len(decisions_frame)),
        "eligible_sessions_observed": int(observed_sessions),
        "calendar_days_observed": int(calendar_days),
        "unrealized_breach_checked": False,
        **marked,
    }
    return summary, decisions_frame, ledger_frame


def run_safeguard_scenarios(
    trades: pd.DataFrame,
    windows: pd.DataFrame,
    *,
    policies: Mapping[str, PolicyConfig] = SAFEGUARD_POLICIES,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run every safeguard policy over every declared rolling account window."""
    accounts: list[dict] = []
    all_decisions: list[pd.DataFrame] = []
    all_ledgers: list[pd.DataFrame] = []
    for name, policy in policies.items():
        if name != policy.name:
            raise ValueError("policy mapping key must match PolicyConfig.name")
        for window in windows.itertuples(index=False):
            selected = slice_window_trades(trades, window.eligible_dates)
            summary, decisions, ledger = simulate_safeguarded_account(
                selected, policy, eligible_dates=window.eligible_dates,
            )
            experiment_id = f"{name}-{int(window.account):03d}"
            accounts.append({
                "experiment_id": experiment_id,
                "policy": name,
                "account": int(window.account),
                "first_session": window.first_session,
                "last_session": window.last_session,
                "planned_sessions": int(window.planned_sessions),
                "outcome": summary["status"],
                **summary,
            })
            for frame, destination in ((decisions, all_decisions), (ledger, all_ledgers)):
                if len(frame):
                    exported = frame.copy()
                    exported.insert(0, "experiment_id", experiment_id)
                    exported.insert(1, "policy", name)
                    exported.insert(2, "account", int(window.account))
                    exported.insert(3, "first_session", window.first_session)
                    exported.insert(4, "last_session", window.last_session)
                    destination.append(exported)
    return (
        pd.DataFrame(accounts),
        pd.concat(all_decisions, ignore_index=True) if all_decisions else pd.DataFrame(),
        pd.concat(all_ledgers, ignore_index=True) if all_ledgers else pd.DataFrame(),
    )


def summarize_safeguards(accounts: pd.DataFrame, decisions: pd.DataFrame) -> pd.DataFrame:
    """Build comparable policy-level performance and safeguard metrics."""
    rows: list[dict] = []
    for policy, group in accounts.groupby("policy", sort=False):
        chosen = decisions.loc[decisions.policy.eq(policy)] if len(decisions) else pd.DataFrame()
        filled = chosen.loc[chosen.filled] if len(chosen) and "filled" in chosen else pd.DataFrame()
        outcomes = group.outcome.value_counts().to_dict()
        passed = group.loc[group.outcome.eq("passed")]
        breached = group.loc[group.outcome.eq("breached")]
        quantities = filled.quantity.astype(int).value_counts().to_dict() if len(filled) else {}
        skip_counts = (
            chosen.loc[~chosen.filled, "decision"].value_counts().to_dict()
            if len(chosen) else {}
        )
        daily_pauses = chosen.loc[chosen.decision.eq("daily_pause")] if len(chosen) else pd.DataFrame()
        cluster_pauses = chosen.loc[chosen.decision.eq("cluster_pause")] if len(chosen) else pd.DataFrame()
        rows.append({
            "policy": policy,
            "max_contracts": int(group.max_contracts.max()),
            "accounts": int(len(group)),
            "passes": int(outcomes.get("passed", 0)),
            "breaches": int(outcomes.get("breached", 0)),
            "protected_halts": int(outcomes.get("protected_halt", 0)),
            "unfinished": int(outcomes.get("unfinished", 0)),
            "pass_rate_pct": float(100 * outcomes.get("passed", 0) / len(group)),
            "breach_rate_pct": float(100 * outcomes.get("breached", 0) / len(group)),
            "protected_halt_rate_pct": float(100 * outcomes.get("protected_halt", 0) / len(group)),
            "total_account_trades": int(group.trades.sum()),
            "total_skipped_candidates": int(group.skipped_candidates.sum()),
            "risk_budget_skips": int(skip_counts.get("risk_budget", 0)),
            "cash_room_skips": int(skip_counts.get("cash_minimum_room", 0)),
            "daily_pause_skips": int(skip_counts.get("daily_pause", 0)),
            "cluster_pause_skips": int(skip_counts.get("cluster_pause", 0)),
            "protected_halt_decisions": int(skip_counts.get("protected_halt", 0)),
            "daily_pause_sessions": int(
                daily_pauses[["experiment_id", "entry_session_date"]].drop_duplicates().shape[0]
            ) if len(daily_pauses) else 0,
            "cluster_pause_sessions": int(
                cluster_pauses[["experiment_id", "entry_session_date"]].drop_duplicates().shape[0]
            ) if len(cluster_pauses) else 0,
            "pooled_win_rate_pct": (
                float(100 * group.wins.sum() / group.trades.sum()) if group.trades.sum() else None
            ),
            "mean_trades_per_account": float(group.trades.mean()),
            "median_trades_per_account": float(group.trades.median()),
            "mean_net_pnl": float(group.net_pnl.mean()),
            "median_net_pnl": float(group.net_pnl.median()),
            "minimum_net_pnl": float(group.net_pnl.min()),
            "maximum_net_pnl": float(group.net_pnl.max()),
            "median_closed_drawdown": float(group.maximum_closed_drawdown.median()),
            "worst_closed_drawdown": float(group.maximum_closed_drawdown.max()),
            "median_marked_drawdown": float(group.maximum_marked_drawdown.median()),
            "worst_marked_drawdown": float(group.maximum_marked_drawdown.max()),
            "minimum_closed_floor_cushion": float(group.minimum_closed_floor_cushion.min()),
            "minimum_marked_floor_cushion": float(group.minimum_marked_floor_cushion.min()),
            "accounts_with_intratrade_floor_cross": int(group.intratrade_floor_crossed.sum()),
            "median_sessions_to_pass": (
                float(passed.eligible_sessions_observed.median()) if len(passed) else None
            ),
            "median_sessions_to_breach": (
                float(breached.eligible_sessions_observed.median()) if len(breached) else None
            ),
            "modeled_costs": float(group.modeled_costs.sum()),
            **{f"trades_at_{q}": int(quantities.get(q, 0)) for q in range(1, 6)},
        })
    return pd.DataFrame(rows)


def transition_matrix(accounts: pd.DataFrame, baseline: str = "cushion_max_5") -> pd.DataFrame:
    """Count account outcome transitions from the maximum-five control."""
    base = accounts.loc[accounts.policy.eq(baseline), ["account", "outcome"]].rename(
        columns={"outcome": "baseline_outcome"}
    )
    if base.account.duplicated().any():
        raise ValueError("baseline has duplicate accounts")
    rows = accounts.loc[~accounts.policy.eq(baseline), ["policy", "account", "outcome"]]
    merged = rows.merge(base, on="account", how="left", validate="many_to_one")
    if merged.baseline_outcome.isna().any():
        raise ValueError("a comparison account lacks a baseline outcome")
    return (
        merged.groupby(["policy", "baseline_outcome", "outcome"], sort=True)
        .size().rename("accounts").reset_index()
    )
