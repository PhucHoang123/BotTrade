"""Frozen Balanced + cluster-brake account controls for paper intents."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any


TREND_SLEEVE = "TREND_PULLBACK"
CASH_SLEEVE = "CASH_MOMENTUM"
MNQ_POINT_VALUE = 2.0
ENTRY_SLIPPAGE_POINTS = 0.25
EXIT_SLIPPAGE_POINTS = 0.25
ROUND_TRIP_COMMISSION = 1.0


@dataclass(frozen=True)
class SafeguardPolicy:
    name: str = "balanced_cluster_brake_v1"
    reserve: float = 200.0
    daily_loss_limit: float = 250.0
    equity_fraction: float = 0.008
    usable_fraction: float = 0.25
    max_contracts: int = 5
    cash_minimum_room: float = 250.0
    cluster_brake: bool = True

    def __post_init__(self) -> None:
        frozen = {
            "name": "balanced_cluster_brake_v1", "reserve": 200.0,
            "daily_loss_limit": 250.0, "equity_fraction": 0.008,
            "usable_fraction": 0.25, "max_contracts": 5,
            "cash_minimum_room": 250.0, "cluster_brake": True,
        }
        actual = asdict(self)
        if actual != frozen:
            raise ValueError("safeguard values differ from balanced_cluster_brake_v1")


BALANCED_CLUSTER_BRAKE_V1 = SafeguardPolicy()


@dataclass(frozen=True)
class SizingDecision:
    quantity: int
    decision: str
    terminal: bool
    cash: float
    floor: float
    cushion: float
    usable_cushion: float
    daily_room: float
    equity_budget: float
    usable_budget: float
    risk_budget: float
    loss_streak: int
    cluster_cap: int
    planned_loss_per_contract: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def ceil_half_dollar(value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError("risk must be finite and nonnegative")
    return math.ceil(value * 2.0 - 1e-12) / 2.0


def planned_trend_loss(signal_close: float, structural_stop: float, side: int) -> float:
    """Match the research safeguard's pre-entry one-contract loss plan."""
    if side not in (-1, 1):
        raise ValueError("trend side must be -1 or 1")
    signal_close = float(signal_close)
    structural_stop = float(structural_stop)
    if not math.isfinite(signal_close) or not math.isfinite(structural_stop):
        raise ValueError("signal close and structural stop must be finite")
    planned_entry = signal_close + side * ENTRY_SLIPPAGE_POINTS
    entry_to_stop = (planned_entry - structural_stop) * side
    if entry_to_stop <= 0:
        raise ValueError("structural stop must be adverse to the planned entry")
    raw = (
        (entry_to_stop + EXIT_SLIPPAGE_POINTS) * MNQ_POINT_VALUE
        + ROUND_TRIP_COMMISSION
    )
    return ceil_half_dollar(raw)


def size_candidate(
    policy: SafeguardPolicy,
    *,
    sleeve: str,
    cash: float,
    floor: float,
    session_start_cash: float,
    loss_streak: int,
    session_paused: bool,
    planned_loss_per_contract: float | None,
) -> SizingDecision:
    """Size from pre-entry state only; no fill, exit, or future outcome is accepted."""
    values = (cash, floor, session_start_cash)
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("account values must be finite")
    if type(loss_streak) is not int or loss_streak < 0:
        raise ValueError("loss_streak must be a nonnegative integer")
    cash, floor, session_start_cash = map(float, values)
    cushion = cash - floor
    usable = cushion - policy.reserve
    daily_room = cash - (session_start_cash - policy.daily_loss_limit)
    equity_budget = policy.equity_fraction * cash
    usable_budget = policy.usable_fraction * max(0.0, usable)
    budget = max(0.0, min(equity_budget, usable_budget, daily_room))
    cluster_cap = policy.max_contracts

    def result(
        quantity: int,
        decision: str,
        *,
        terminal: bool = False,
        cap: int | None = None,
    ) -> SizingDecision:
        return SizingDecision(
            quantity=quantity,
            decision=decision,
            terminal=terminal,
            cash=cash,
            floor=floor,
            cushion=cushion,
            usable_cushion=usable,
            daily_room=daily_room,
            equity_budget=equity_budget,
            usable_budget=usable_budget,
            risk_budget=budget,
            loss_streak=loss_streak,
            cluster_cap=cluster_cap if cap is None else cap,
            planned_loss_per_contract=planned_loss_per_contract,
        )

    if cushion <= policy.reserve + 1e-9:
        return result(0, "protected_halt", terminal=True)
    if daily_room <= 1e-9:
        return result(0, "daily_pause")
    if session_paused or loss_streak >= 3:
        return result(0, "cluster_pause", cap=0)
    if loss_streak == 2:
        cluster_cap = 1
    elif loss_streak == 1:
        cluster_cap = min(cluster_cap, 3)

    if sleeve == CASH_SLEEVE:
        if min(usable, daily_room) + 1e-9 < policy.cash_minimum_room:
            return result(0, "cash_minimum_room", cap=cluster_cap)
        return result(1, "filled", cap=cluster_cap)
    if sleeve != TREND_SLEEVE:
        raise ValueError(f"unsupported sleeve: {sleeve!r}")
    if planned_loss_per_contract is None:
        raise ValueError("trend sizing requires planned loss")
    planned = float(planned_loss_per_contract)
    if not math.isfinite(planned) or planned <= 0:
        raise ValueError("planned trend loss must be finite and positive")
    quantity = min(cluster_cap, int(math.floor((budget + 1e-9) / planned)))
    if quantity < 1:
        return result(0, "risk_budget", cap=cluster_cap)
    return result(quantity, "filled", cap=cluster_cap)
