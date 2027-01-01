"""Broker-free Precision Frontier paper/shadow execution reference.

``PrecisionFrontierKernel`` emits deterministic entry intents and records fill
callbacks supplied by an adapter. It has no network code, broker dependency, or
live mode. Persisted state includes every feature accumulator needed to resume
without silently warming up from future data.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
import json
import math
from pathlib import Path
from typing import Any

from paper_trading.models import (
    CompletedBar,
    EntryIntent,
    OpenPosition,
    parse_timestamp,
    timestamp_text,
    utc_datetime,
)
from paper_trading.safeguards import (
    BALANCED_CLUSTER_BRAKE_V1,
    CASH_SLEEVE,
    TREND_SLEEVE,
    SafeguardPolicy,
    planned_trend_loss,
    size_candidate,
)
from paper_trading.signals import (
    STRATEGY_ID,
    MiddleSignalEngine,
    SignalEngineConfig,
    _futures_session,
)


@dataclass(frozen=True)
class KernelConfig:
    """Frozen strategy plus operational paper/shadow settings."""

    mode: str = "shadow"
    max_delivery_lag_seconds: float = 30.0
    starting_balance: float = 25_000.0
    initial_floor: float = 24_000.0
    trailing_distance: float = 1_000.0
    floor_cap: float = 25_100.0
    pass_target: float = 26_250.0
    reentry_delay_minutes: int = 5
    entry_ack_timeout_seconds: float = 30.0

    def __post_init__(self) -> None:
        if self.mode not in {"shadow", "paper"}:
            raise ValueError("mode must be shadow or paper; live mode is unavailable")
        values = (
            self.max_delivery_lag_seconds, self.starting_balance, self.initial_floor,
            self.trailing_distance, self.floor_cap, self.pass_target,
            self.entry_ack_timeout_seconds,
        )
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("kernel limits must be finite")
        if self.max_delivery_lag_seconds < 0:
            raise ValueError("bar lag limit cannot be negative")
        if not self.initial_floor < self.starting_balance < self.pass_target:
            raise ValueError("account thresholds require floor < start < pass target")
        if self.trailing_distance <= 0 or self.floor_cap < self.initial_floor:
            raise ValueError("invalid trailing-floor settings")
        if self.reentry_delay_minutes != 5:
            raise ValueError("the frozen MIDDLE router requires a five-minute lock")
        if self.entry_ack_timeout_seconds <= 0:
            raise ValueError("entry acknowledgement timeout must be positive")


@dataclass
class AccountState:
    cash: float
    floor: float
    highest_eod_cash: float
    session_start_cash: float
    current_session: str | None = None
    loss_streak: int = 0
    session_paused: bool = False
    status: str = "active"
    locked_until: datetime | None = None
    pending_intent: EntryIntent | None = None
    open_position: OpenPosition | None = None
    processed_executions: dict[str, str] = field(default_factory=dict)

    def validate(self, config: KernelConfig) -> None:
        numeric = (self.cash, self.floor, self.highest_eod_cash, self.session_start_cash)
        if any(isinstance(value, bool) for value in numeric) or not all(
            math.isfinite(float(value)) for value in numeric
        ):
            raise ValueError("account state contains nonfinite values")
        if self.floor < config.initial_floor - 1e-9 or self.floor > config.floor_cap + 1e-9:
            raise ValueError("account floor lies outside configured limits")
        if self.highest_eod_cash < config.starting_balance - 1e-9:
            raise ValueError("highest EOD cash cannot be below starting balance")
        expected_floor = max(
            config.initial_floor,
            min(config.floor_cap, self.highest_eod_cash - config.trailing_distance),
        )
        if not math.isclose(self.floor, expected_floor, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("account floor disagrees with highest EOD cash")
        if type(self.loss_streak) is not int or not 0 <= self.loss_streak <= 3:
            raise ValueError("invalid loss streak")
        if type(self.session_paused) is not bool:
            raise ValueError("session_paused must be boolean")
        if self.current_session is not None:
            if not isinstance(self.current_session, str):
                raise ValueError("current_session must be an ISO date string")
            try:
                parsed_session = datetime.strptime(self.current_session, "%Y-%m-%d")
            except ValueError as exc:
                raise ValueError("current_session must be an ISO date string") from exc
            if parsed_session.strftime("%Y-%m-%d") != self.current_session:
                raise ValueError("current_session is not canonical")
        if self.status not in {
            "active", "passed", "breached", "protected_halt", "execution_halt"
        }:
            raise ValueError("unknown account status")
        if self.session_paused != (self.loss_streak >= 3):
            raise ValueError("cluster pause and loss streak disagree")
        if self.pending_intent is not None and self.open_position is not None:
            raise ValueError("state cannot have both a pending entry and open position")
        if self.pending_intent is not None:
            if config.mode != "paper" or self.pending_intent.mode != "paper":
                raise ValueError("pending intent requires paper mode")
        if self.open_position is not None and config.mode != "paper":
            raise ValueError("open position requires paper mode")
        if self.open_position is not None and self.open_position.quantity > 5:
            raise ValueError("open position exceeds the frozen contract cap")
        if (
            (self.pending_intent is not None or self.open_position is not None)
            and self.current_session is None
        ):
            raise ValueError("paper execution state requires an account session")
        if self.locked_until is not None:
            self.locked_until = utc_datetime(self.locked_until, "locked_until")
        if not isinstance(self.processed_executions, dict):
            raise ValueError("execution dedupe state must be an object")
        for key, value in self.processed_executions.items():
            if not isinstance(key, str) or not isinstance(value, str) or not key or not value:
                raise ValueError("execution dedupe records must be nonempty")
        if self.open_position is not None:
            fingerprint = self.processed_executions.get(self.open_position.execution_id, "")
            if not fingerprint.startswith(f"fill|{self.open_position.event_id}|"):
                raise ValueError("open position lacks its recorded fill")
        if self.status in {"passed", "breached", "protected_halt"} and (
            self.pending_intent is not None or self.open_position is not None
        ):
            raise ValueError("terminal account status cannot retain an execution")
        cushion = self.cash - self.floor
        if self.status == "active" and (
            self.cash <= self.floor + 1e-9
            or self.cash >= config.pass_target - 1e-9
            or cushion <= BALANCED_CLUSTER_BRAKE_V1.reserve + 1e-9
        ):
            raise ValueError("active status contradicts account thresholds")
        if self.status == "passed" and self.cash < config.pass_target - 1e-9:
            raise ValueError("passed status is below the pass target")
        if self.status == "breached" and self.cash > self.floor + 1e-9:
            raise ValueError("breached status is above the active floor")
        if (
            self.status == "protected_halt"
            and cushion > BALANCED_CLUSTER_BRAKE_V1.reserve + 1e-9
        ):
            raise ValueError("protected halt is above the reserve boundary")

    def to_dict(self) -> dict[str, Any]:
        return {
            "cash": self.cash, "floor": self.floor,
            "highest_eod_cash": self.highest_eod_cash,
            "session_start_cash": self.session_start_cash,
            "current_session": self.current_session, "loss_streak": self.loss_streak,
            "session_paused": self.session_paused, "status": self.status,
            "locked_until": timestamp_text(self.locked_until),
            "pending_intent": (
                None if self.pending_intent is None else self.pending_intent.to_dict()
            ),
            "open_position": (
                None if self.open_position is None else self.open_position.to_dict()
            ),
            "processed_executions": dict(self.processed_executions),
        }

    @classmethod
    def from_dict(cls, values: dict[str, Any], config: KernelConfig) -> "AccountState":
        required = {
            "cash", "floor", "highest_eod_cash", "session_start_cash",
            "current_session", "loss_streak", "session_paused", "status",
            "locked_until", "pending_intent", "open_position", "processed_executions",
        }
        if set(values) != required:
            missing = sorted(required - set(values))
            extra = sorted(set(values) - required)
            raise ValueError(f"account state schema mismatch; missing={missing}, extra={extra}")
        if not isinstance(values["processed_executions"], dict):
            raise ValueError("processed_executions must be an object")
        if values["pending_intent"] is not None and not isinstance(
            values["pending_intent"], dict
        ):
            raise ValueError("pending_intent must be an object or null")
        if values["open_position"] is not None and not isinstance(
            values["open_position"], dict
        ):
            raise ValueError("open_position must be an object or null")
        result = cls(
            cash=float(values["cash"]), floor=float(values["floor"]),
            highest_eod_cash=float(values["highest_eod_cash"]),
            session_start_cash=float(values["session_start_cash"]),
            current_session=values["current_session"],
            loss_streak=values["loss_streak"],
            session_paused=values["session_paused"], status=values["status"],
            locked_until=parse_timestamp(values["locked_until"]),
            pending_intent=(
                None if values["pending_intent"] is None
                else EntryIntent.from_dict(values["pending_intent"])
            ),
            open_position=(
                None if values["open_position"] is None
                else OpenPosition.from_dict(values["open_position"])
            ),
            processed_executions=dict(values["processed_executions"]),
        )
        result.validate(config)
        return result


class PrecisionFrontierKernel:
    """Causal MIDDLE strategy and Balanced+cluster paper-intent state machine."""

    STATE_VERSION = 1

    def __init__(
        self,
        config: KernelConfig | None = None,
        *,
        policy: SafeguardPolicy = BALANCED_CLUSTER_BRAKE_V1,
    ) -> None:
        self.config = config or KernelConfig()
        if policy != BALANCED_CLUSTER_BRAKE_V1:
            raise ValueError("only the frozen balanced_cluster_brake_v1 policy is supported")
        self.policy = policy
        self.signals = MiddleSignalEngine(SignalEngineConfig(
            max_delivery_lag_seconds=self.config.max_delivery_lag_seconds
        ))
        self.account = AccountState(
            cash=self.config.starting_balance,
            floor=self.config.initial_floor,
            highest_eod_cash=self.config.starting_balance,
            session_start_cash=self.config.starting_balance,
        )
        self.last_decision: dict[str, Any] | None = None

    def _advance_account_session(self, bar: CompletedBar) -> None:
        session = _futures_session(bar.timestamp)
        if session == self.account.current_session:
            return
        if self.account.current_session is not None:
            if self.account.open_position is not None or self.account.pending_intent is not None:
                self.account.status = "execution_halt"
                return
            self.account.highest_eod_cash = max(
                self.account.highest_eod_cash, self.account.cash
            )
            self.account.floor = max(
                self.account.floor,
                min(
                    self.config.floor_cap,
                    self.account.highest_eod_cash - self.config.trailing_distance,
                ),
            )
        self.account.current_session = session
        self.account.session_start_cash = self.account.cash
        self.account.loss_streak = 0
        self.account.session_paused = False

    def on_bar(self, bar: CompletedBar) -> list[EntryIntent]:
        """Return sized intents. The caller must explicitly report execution."""
        if self.expire_pending(now=bar.received_at):
            return []
        previous_signal_time = self.signals.last_timestamp
        candidates = self.signals.on_bar(bar)
        # Duplicate, out-of-order, stale, and explicitly ineligible bars must
        # not move account-session state. A later accepted bar can perform the
        # EOD transition after the signal engine has failed the session closed.
        accepted_new_bar = bool(
            self.signals.last_accepted
            and self.signals.last_timestamp == bar.timestamp
            and (
                previous_signal_time is None
                or self.signals.last_timestamp > previous_signal_time
            )
        )
        if not accepted_new_bar:
            return []
        self._advance_account_session(bar)
        if self.account.status != "active":
            return []
        if self.account.pending_intent is not None or self.account.open_position is not None:
            return []
        intents: list[EntryIntent] = []
        for candidate in candidates:
            if (
                self.account.locked_until is not None
                and candidate.execute_at < self.account.locked_until
            ):
                self.last_decision = {
                    "event_id": candidate.event_id, "decision": "post_exit_lock"
                }
                continue
            planned_loss = None
            if candidate.sleeve == TREND_SLEEVE:
                signal_close = float(candidate.metadata["signal_close"])
                assert candidate.structural_stop is not None
                planned_loss = planned_trend_loss(
                    signal_close, candidate.structural_stop, candidate.side
                )
            decision = size_candidate(
                self.policy, sleeve=candidate.sleeve, cash=self.account.cash,
                floor=self.account.floor,
                session_start_cash=self.account.session_start_cash,
                loss_streak=self.account.loss_streak,
                session_paused=self.account.session_paused,
                planned_loss_per_contract=planned_loss,
            )
            self.last_decision = {"event_id": candidate.event_id, **decision.to_dict()}
            if decision.terminal:
                self.account.status = "protected_halt"
                break
            if decision.quantity == 0:
                continue
            intent = EntryIntent(
                event_id=candidate.event_id, strategy_id=STRATEGY_ID,
                policy_id=self.policy.name, mode=self.config.mode,
                sleeve=candidate.sleeve, instrument_id=candidate.instrument_id,
                side=candidate.side, quantity=decision.quantity, order_type="MARKET",
                execute_at=candidate.execute_at,
                signal_bar_open=candidate.signal_bar_open,
                decision_available_at=candidate.decision_available_at,
                structural_stop=(
                    candidate.structural_stop if candidate.sleeve == TREND_SLEEVE else None
                ),
                target_r=candidate.target_r,
                maximum_hold_minutes=candidate.maximum_hold_minutes,
                timed_exit_at=candidate.timed_exit_at,
                planned_loss_per_contract=planned_loss,
                risk_budget=decision.risk_budget, account_cash=self.account.cash,
                active_floor=self.account.floor,
                metadata={**candidate.metadata, "cash_stop_is_diagnostic_only": (
                    candidate.sleeve == CASH_SLEEVE
                )},
            )
            # Shadow mode is observation-only and never waits on a broker
            # callback. Paper mode reserves the single position slot until the
            # adapter reports a full fill or an explicit rejection.
            if self.config.mode == "paper":
                self.account.pending_intent = intent
            intents.append(intent)
            break
        return intents

    def expire_pending(self, *, now: datetime) -> bool:
        """Halt a paper entry whose fill/reject acknowledgement did not arrive.

        The pending intent remains available for reconciliation. This method
        can be called from a clock while the market is quiet; it returns
        ``True`` only when it performs the active-to-halted transition.
        """
        now = utc_datetime(now, "now")
        intent = self.account.pending_intent
        if self.config.mode != "paper" or intent is None:
            return False
        deadline = intent.execute_at + timedelta(
            seconds=self.config.entry_ack_timeout_seconds
        )
        if now <= deadline or self.account.status == "execution_halt":
            return False
        self.account.status = "execution_halt"
        self.last_decision = {
            "event_id": intent.event_id,
            "decision": "missing_entry_acknowledgement",
            "deadline": timestamp_text(deadline),
        }
        return True

    def _execution_fingerprint(self, kind: str, values: tuple[Any, ...]) -> str:
        return "|".join((kind, *(str(value) for value in values)))

    def _dedupe_execution(self, execution_id: str, fingerprint: str) -> bool:
        if not isinstance(execution_id, str) or not execution_id.strip():
            raise ValueError("execution_id is required")
        previous = self.account.processed_executions.get(execution_id)
        if previous is not None:
            if previous != fingerprint:
                self.account.status = "execution_halt"
                raise ValueError("execution_id was reused with different data")
            return True
        return False

    def record_fill(
        self,
        *,
        event_id: str,
        execution_id: str,
        quantity: int,
        fill_price: float,
        fill_time: datetime,
    ) -> bool:
        """Record a paper fill. Returns False for an exact duplicate callback.

        Every malformed or inconsistent adapter callback halts execution before
        the exception is returned to the caller. A bad callback must never leave
        a paper intent looking active and eligible for another order.
        """
        try:
            return self._record_fill_validated(
                event_id=event_id,
                execution_id=execution_id,
                quantity=quantity,
                fill_price=fill_price,
                fill_time=fill_time,
            )
        except Exception:
            self.account.status = "execution_halt"
            raise

    def _record_fill_validated(
        self,
        *,
        event_id: str,
        execution_id: str,
        quantity: int,
        fill_price: float,
        fill_time: datetime,
    ) -> bool:
        fill_time = utc_datetime(fill_time, "fill_time")
        fingerprint = self._execution_fingerprint(
            "fill", (event_id, quantity, format(float(fill_price), ".12g"), fill_time.isoformat())
        )
        if self._dedupe_execution(execution_id, fingerprint):
            return False
        intent = self.account.pending_intent
        if intent is None or intent.event_id != event_id:
            self.account.status = "execution_halt"
            raise ValueError("fill does not match the pending intent")
        if type(quantity) is not int or quantity != intent.quantity:
            self.account.status = "execution_halt"
            raise ValueError("partial fills are unsupported; reconcile only a complete fill")
        if not math.isfinite(float(fill_price)) or fill_price <= 0:
            self.account.status = "execution_halt"
            raise ValueError("fill price must be finite and positive")
        if fill_time < intent.execute_at:
            self.account.status = "execution_halt"
            raise ValueError("fill precedes the intended execution time")
        self.account.open_position = OpenPosition(
            event_id=event_id, execution_id=execution_id, sleeve=intent.sleeve,
            instrument_id=intent.instrument_id, side=intent.side, quantity=quantity,
            fill_price=float(fill_price), fill_time=fill_time,
        )
        self.account.pending_intent = None
        self.account.processed_executions[execution_id] = fingerprint
        self.account.validate(self.config)
        return True

    def record_rejection(
        self, *, event_id: str, execution_id: str, reason: str, rejected_at: datetime
    ) -> bool:
        """Clear a rejected paper entry without changing cash."""
        try:
            return self._record_rejection_validated(
                event_id=event_id,
                execution_id=execution_id,
                reason=reason,
                rejected_at=rejected_at,
            )
        except Exception:
            self.account.status = "execution_halt"
            raise

    def _record_rejection_validated(
        self, *, event_id: str, execution_id: str, reason: str, rejected_at: datetime
    ) -> bool:
        rejected_at = utc_datetime(rejected_at, "rejected_at")
        fingerprint = self._execution_fingerprint(
            "reject", (event_id, reason, rejected_at.isoformat())
        )
        if self._dedupe_execution(execution_id, fingerprint):
            return False
        intent = self.account.pending_intent
        if intent is None or intent.event_id != event_id or not reason.strip():
            self.account.status = "execution_halt"
            raise ValueError("rejection does not match a pending intent")
        self.account.pending_intent = None
        self.account.processed_executions[execution_id] = fingerprint
        return True

    def record_exit(
        self,
        *,
        event_id: str,
        execution_id: str,
        realized_net_pnl: float,
        exit_time: datetime,
    ) -> bool:
        """Record final net P/L (including costs) for the open paper position."""
        try:
            return self._record_exit_validated(
                event_id=event_id,
                execution_id=execution_id,
                realized_net_pnl=realized_net_pnl,
                exit_time=exit_time,
            )
        except Exception:
            self.account.status = "execution_halt"
            raise

    def _record_exit_validated(
        self,
        *,
        event_id: str,
        execution_id: str,
        realized_net_pnl: float,
        exit_time: datetime,
    ) -> bool:
        exit_time = utc_datetime(exit_time, "exit_time")
        pnl = float(realized_net_pnl)
        fingerprint = self._execution_fingerprint(
            "exit", (event_id, format(pnl, ".12g"), exit_time.isoformat())
        )
        if self._dedupe_execution(execution_id, fingerprint):
            return False
        position = self.account.open_position
        if position is None or position.event_id != event_id:
            self.account.status = "execution_halt"
            raise ValueError("exit does not match the open position")
        if not math.isfinite(pnl) or exit_time < position.fill_time:
            self.account.status = "execution_halt"
            raise ValueError("invalid paper exit")
        if self.account.current_session != _futures_session(exit_time):
            self.account.status = "execution_halt"
            raise ValueError("the frozen strategy does not hold across futures sessions")
        self.account.cash += pnl
        if pnl < 0:
            self.account.loss_streak += 1
        elif pnl > 0:
            self.account.loss_streak = 0
        self.account.session_paused = self.account.loss_streak >= 3
        self.account.locked_until = exit_time + timedelta(
            minutes=self.config.reentry_delay_minutes
        )
        self.account.open_position = None
        self.account.processed_executions[execution_id] = fingerprint
        if self.account.cash <= self.account.floor + 1e-9:
            self.account.status = "breached"
        elif self.account.cash >= self.config.pass_target - 1e-9:
            self.account.status = "passed"
        elif self.account.cash - self.account.floor <= self.policy.reserve + 1e-9:
            self.account.status = "protected_halt"
        self.account.validate(self.config)
        return True

    def to_state(self) -> dict[str, Any]:
        self.account.validate(self.config)
        return {
            "state_version": self.STATE_VERSION,
            "kernel": "PrecisionFrontierKernel",
            "config": asdict(self.config), "policy": asdict(self.policy),
            "signals": self.signals.to_state(), "account": self.account.to_dict(),
            "last_decision": self.last_decision,
        }

    @classmethod
    def from_state(cls, values: dict[str, Any]) -> "PrecisionFrontierKernel":
        required = {
            "state_version", "kernel", "config", "policy", "signals",
            "account", "last_decision",
        }
        if set(values) != required:
            raise ValueError("kernel state schema mismatch")
        if values.get("state_version") != cls.STATE_VERSION:
            raise ValueError("unsupported kernel state version")
        if values.get("kernel") != "PrecisionFrontierKernel":
            raise ValueError("kernel state type mismatch")
        config = KernelConfig(**values["config"])
        policy = SafeguardPolicy(**values["policy"])
        result = cls(config, policy=policy)
        result.signals = MiddleSignalEngine.from_state(values["signals"])
        if not math.isclose(
            result.signals.config.max_delivery_lag_seconds,
            config.max_delivery_lag_seconds,
            abs_tol=0.0,
        ):
            raise ValueError("signal and kernel lag settings disagree")
        result.account = AccountState.from_dict(values["account"], config)
        if result.account.current_session != result.signals.current_session:
            raise ValueError("account and signal sessions disagree")
        active_execution = (
            result.account.pending_intent or result.account.open_position
        )
        if active_execution is not None:
            if active_execution.instrument_id != result.signals.last_instrument:
                raise ValueError("paper execution instrument disagrees with signal feed")
            if active_execution.event_id not in result.signals.emitted_event_ids:
                raise ValueError("paper execution event is absent from signal history")
        result.last_decision = values["last_decision"]
        return result

    def save_state(self, path: str | Path) -> Path:
        """Atomically write restart state; credentials are never part of it."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(
            json.dumps(self.to_state(), sort_keys=True, separators=(",", ":")),
            encoding="utf-8",
        )
        temporary.replace(destination)
        return destination

    @classmethod
    def load_state(cls, path: str | Path) -> "PrecisionFrontierKernel":
        source = Path(path)
        try:
            values = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"unable to load valid kernel state: {exc}") from exc
        if not isinstance(values, dict):
            raise ValueError("kernel state root must be an object")
        try:
            return cls.from_state(values)
        except (KeyError, TypeError, ValueError, AssertionError) as exc:
            raise ValueError(f"invalid kernel state: {exc}") from exc
