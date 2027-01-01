"""Typed, broker-agnostic messages for paper trading.

The objects in this module describe completed market bars and order *intents*.
They do not contain a broker client and cannot place an order.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
import math
from typing import Any


UTC = timezone.utc


def utc_datetime(value: datetime, label: str) -> datetime:
    """Return an aware datetime normalized to UTC."""
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ValueError(f"{label} must be a timezone-aware datetime")
    return value.astimezone(UTC)


def timestamp_text(value: datetime | None) -> str | None:
    return None if value is None else utc_datetime(value, "timestamp").isoformat()


def parse_timestamp(value: str | None) -> datetime | None:
    if value is None:
        return None
    parsed = datetime.fromisoformat(value)
    return utc_datetime(parsed, "serialized timestamp")


@dataclass(frozen=True)
class CompletedBar:
    """One final one-minute OHLCV bar.

    ``timestamp`` is the bar-open time. ``received_at`` is when the consumer
    learned that the bar was final. Both must be timezone aware. The kernel
    rejects bars delivered before their end and fails closed on stale bars.
    """

    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int
    instrument_id: str | int
    received_at: datetime
    eligible: bool = True

    def __post_init__(self) -> None:
        stamp = utc_datetime(self.timestamp, "timestamp")
        received = utc_datetime(self.received_at, "received_at")
        if stamp.second or stamp.microsecond:
            raise ValueError("bar timestamp must be on an exact minute")
        prices = tuple(float(value) for value in (self.open, self.high, self.low, self.close))
        if not all(math.isfinite(value) and value > 0 for value in prices):
            raise ValueError("bar prices must be finite and positive")
        opening, high, low, close = prices
        if high < max(opening, close, low) or low > min(opening, close, high):
            raise ValueError("invalid OHLC range")
        if isinstance(self.volume, bool) or int(self.volume) != self.volume or self.volume < 0:
            raise ValueError("volume must be a nonnegative integer")
        if type(self.eligible) is not bool:
            raise ValueError("eligible must be boolean")
        instrument = str(self.instrument_id).strip()
        if not instrument:
            raise ValueError("instrument_id is required")
        if received < stamp + timedelta(minutes=1):
            raise ValueError("a completed bar cannot arrive before its bar end")
        object.__setattr__(self, "timestamp", stamp)
        object.__setattr__(self, "received_at", received)
        object.__setattr__(self, "open", opening)
        object.__setattr__(self, "high", high)
        object.__setattr__(self, "low", low)
        object.__setattr__(self, "close", close)
        object.__setattr__(self, "volume", int(self.volume))
        object.__setattr__(self, "instrument_id", instrument)

    @property
    def bar_end(self) -> datetime:
        return self.timestamp + timedelta(minutes=1)

    def fingerprint(self) -> str:
        values = (
            self.timestamp.isoformat(), self.instrument_id,
            format(self.open, ".12g"), format(self.high, ".12g"),
            format(self.low, ".12g"), format(self.close, ".12g"),
            str(self.volume), "1" if self.eligible else "0",
        )
        return "|".join(values)


@dataclass(frozen=True)
class SignalCandidate:
    """A causal MIDDLE candidate before account routing and sizing."""

    event_id: str
    sleeve: str
    side: int
    instrument_id: str
    signal_bar_open: datetime
    decision_available_at: datetime
    execute_at: datetime
    structural_stop: float | None
    target_r: float | None
    maximum_hold_minutes: int | None
    timed_exit_at: datetime | None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.side not in (-1, 1):
            raise ValueError("candidate side must be -1 or 1")
        if not self.event_id or not self.sleeve or not self.instrument_id:
            raise ValueError("candidate identifiers are required")
        for name in ("signal_bar_open", "decision_available_at", "execute_at"):
            object.__setattr__(self, name, utc_datetime(getattr(self, name), name))
        if self.timed_exit_at is not None:
            object.__setattr__(
                self, "timed_exit_at", utc_datetime(self.timed_exit_at, "timed_exit_at")
            )
        if self.decision_available_at > self.execute_at:
            raise ValueError("candidate decision cannot become available after execution")
        if self.structural_stop is not None and not math.isfinite(self.structural_stop):
            raise ValueError("structural stop must be finite")

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        for name in (
            "signal_bar_open", "decision_available_at", "execute_at", "timed_exit_at"
        ):
            result[name] = timestamp_text(getattr(self, name))
        return result

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "SignalCandidate":
        data = dict(values)
        for name in ("signal_bar_open", "decision_available_at", "execute_at", "timed_exit_at"):
            data[name] = parse_timestamp(data.get(name))
        return cls(**data)


@dataclass(frozen=True)
class EntryIntent:
    """A sized paper/shadow entry request emitted by the reference kernel."""

    event_id: str
    strategy_id: str
    policy_id: str
    mode: str
    sleeve: str
    instrument_id: str
    side: int
    quantity: int
    order_type: str
    execute_at: datetime
    signal_bar_open: datetime
    decision_available_at: datetime
    structural_stop: float | None
    target_r: float | None
    maximum_hold_minutes: int | None
    timed_exit_at: datetime | None
    planned_loss_per_contract: float | None
    risk_budget: float
    account_cash: float
    active_floor: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mode not in {"shadow", "paper"}:
            raise ValueError("entry intents are restricted to shadow or paper mode")
        if not all((self.event_id, self.strategy_id, self.policy_id, self.sleeve,
                    self.instrument_id)):
            raise ValueError("intent identifiers are required")
        if self.order_type != "MARKET":
            raise ValueError("the frozen reference uses market entries")
        if (
            self.side not in (-1, 1)
            or type(self.quantity) is not int
            or not 1 <= self.quantity <= 5
        ):
            raise ValueError("invalid side or quantity")
        for name in ("execute_at", "signal_bar_open", "decision_available_at"):
            object.__setattr__(self, name, utc_datetime(getattr(self, name), name))
        if self.timed_exit_at is not None:
            object.__setattr__(
                self, "timed_exit_at", utc_datetime(self.timed_exit_at, "timed_exit_at")
            )
        if self.decision_available_at > self.execute_at:
            raise ValueError("intent decision becomes available after execution")
        numeric = (self.risk_budget, self.account_cash, self.active_floor)
        if not all(math.isfinite(float(value)) for value in numeric):
            raise ValueError("intent account and risk values must be finite")
        if self.planned_loss_per_contract is not None and (
            not math.isfinite(float(self.planned_loss_per_contract))
            or self.planned_loss_per_contract <= 0
        ):
            raise ValueError("planned loss must be finite and positive")

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        for name in (
            "execute_at", "signal_bar_open", "decision_available_at", "timed_exit_at"
        ):
            result[name] = timestamp_text(getattr(self, name))
        return result

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "EntryIntent":
        data = dict(values)
        for name in ("execute_at", "signal_bar_open", "decision_available_at", "timed_exit_at"):
            data[name] = parse_timestamp(data.get(name))
        return cls(**data)


@dataclass(frozen=True)
class OpenPosition:
    event_id: str
    execution_id: str
    sleeve: str
    instrument_id: str
    side: int
    quantity: int
    fill_price: float
    fill_time: datetime

    def __post_init__(self) -> None:
        if not self.event_id or not self.execution_id or not self.sleeve or not self.instrument_id:
            raise ValueError("position identifiers are required")
        if self.side not in (-1, 1) or type(self.quantity) is not int or not 1 <= self.quantity <= 5:
            raise ValueError("invalid open-position side or quantity")
        if not math.isfinite(float(self.fill_price)) or self.fill_price <= 0:
            raise ValueError("fill price must be finite and positive")
        object.__setattr__(self, "fill_price", float(self.fill_price))
        object.__setattr__(self, "fill_time", utc_datetime(self.fill_time, "fill_time"))

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["fill_time"] = timestamp_text(self.fill_time)
        return result

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "OpenPosition":
        data = dict(values)
        data["fill_time"] = parse_timestamp(data["fill_time"])
        return cls(**data)
