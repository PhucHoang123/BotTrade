"""Closed-equity EOD-trailing evaluation overlay for frozen MNQ trades."""
from __future__ import annotations

import pandas as pd


def simulate_account(
    trades: pd.DataFrame,
    *,
    starting_balance: float = 25_000.0,
    initial_floor: float = 24_000.0,
    trailing_distance: float = 1_000.0,
    floor_cap: float = 25_100.0,
    pass_target: float = 26_250.0,
    max_contracts: int = 1,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Stop at the first closed-equity pass or active-floor breach.

    The active floor is based on the highest completed New York session balance.
    It changes only when the next session is observed. Account checks occur after
    each closed trade; this overlay does not reconstruct unrealized minute marks.
    """
    required = {"position_free_at", "net_dollars", "commission_dollars", "slippage_dollars"}
    missing = required - set(trades)
    if missing:
        raise ValueError(f"Missing account-overlay columns: {sorted(missing)}")
    if not initial_floor < starting_balance < pass_target:
        raise ValueError("Account thresholds must satisfy floor < start < target")
    if type(max_contracts) is not int or not 1 <= max_contracts <= 5:
        raise ValueError("max_contracts must be an integer from 1 through 5")
    ordered = trades.copy()
    ordered["position_free_at"] = pd.to_datetime(
        ordered.position_free_at, utc=True
    )
    ordered = ordered.sort_values("position_free_at", kind="mergesort").reset_index(drop=True)
    ordered["account_date"] = ordered.position_free_at.dt.tz_convert(
        "America/New_York"
    ).dt.strftime("%Y-%m-%d")

    cash = float(starting_balance)
    floor = float(initial_floor)
    highest_eod = float(starting_balance)
    peak_closed = float(starting_balance)
    status = "unfinished"
    stop_time = None
    current_date = None
    ledger: list[dict] = []
    used_rows: list[dict] = []
    for record in ordered.to_dict("records"):
        date = record["account_date"]
        if current_date is not None and date != current_date:
            highest_eod = max(highest_eod, cash)
            floor = max(
                floor,
                min(floor_cap, highest_eod - trailing_distance),
            )
        current_date = date
        cushion_before = cash - floor
        quantity = min(max_contracts, max(1, int(cushion_before // 250.0) + 1))
        per_contract_net = float(record["net_dollars"])
        account_net = quantity * per_contract_net
        cash += account_net
        peak_closed = max(peak_closed, cash)
        used = dict(record)
        used.update(
            quantity=quantity,
            cushion_before_entry=cushion_before,
            per_contract_net_dollars=per_contract_net,
            account_net_dollars=account_net,
            account_modeled_costs=quantity * (
                float(record["commission_dollars"])
                + float(record["slippage_dollars"])
            ),
        )
        used_rows.append(used)
        ledger.append({
            "position_free_at": record["position_free_at"],
            "account_date": date,
            "trade_number": len(used_rows),
            "quantity": quantity,
            "per_contract_net_pnl": per_contract_net,
            "trade_net_pnl": account_net,
            "closed_balance": cash,
            "active_floor": floor,
            "floor_cushion": cash - floor,
            "closed_drawdown": peak_closed - cash,
        })
        if cash <= floor:
            status = "breached"
            stop_time = record["position_free_at"]
            break
        if cash >= pass_target:
            status = "passed"
            stop_time = record["position_free_at"]
            break

    ledger_frame = pd.DataFrame(ledger)
    account_trades = pd.DataFrame(used_rows)
    if current_date is not None and status == "unfinished":
        highest_eod = max(highest_eod, cash)
        floor = max(floor, min(floor_cap, highest_eod - trailing_distance))
    pnl = (
        account_trades.account_net_dollars.astype(float)
        if len(account_trades) else pd.Series(dtype=float)
    )
    summary = {
        "status": status,
        "stop_time": None if stop_time is None else stop_time.isoformat(),
        "starting_balance": starting_balance,
        "initial_floor": initial_floor,
        "trailing_distance": trailing_distance,
        "floor_cap": floor_cap,
        "pass_target": pass_target,
        "max_contracts": max_contracts,
        "maximum_quantity": int(account_trades.quantity.max()) if len(account_trades) else 0,
        "quantity_counts": {
            str(int(quantity)): int(count)
            for quantity, count in account_trades.quantity.value_counts().sort_index().items()
        } if len(account_trades) else {},
        "trades": int(len(account_trades)),
        "wins": int((pnl > 0).sum()),
        "losses": int((pnl < 0).sum()),
        "win_rate": float((pnl > 0).mean() * 100) if len(pnl) else None,
        "net_pnl": float(pnl.sum()),
        "final_balance": cash,
        "active_floor_at_stop": floor,
        "minimum_closed_floor_cushion": (
            float(ledger_frame.floor_cushion.min()) if len(ledger_frame) else starting_balance - initial_floor
        ),
        "maximum_closed_drawdown": (
            float(ledger_frame.closed_drawdown.max()) if len(ledger_frame) else 0.0
        ),
        "modeled_costs": float(
            account_trades.account_modeled_costs.sum()
        ) if len(account_trades) else 0.0,
        "unused_trades_after_stop": int(len(ordered) - len(account_trades)),
        "unrealized_breach_checked": False,
    }
    return summary, ledger_frame, account_trades
