"""Forward-only signal engine for the frozen Precision Frontier ``MIDDLE`` rule.

The engine consumes final one-minute bars in chronological order. It recreates
the research signal formulas without loading outcome tables: NY-middle trend
pullbacks plus the daily 15:30 New York cash-momentum entry. It deliberately
does not place orders or calculate a realized result.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
import hashlib
import math
from statistics import median
from typing import Any
from zoneinfo import ZoneInfo

from paper_trading.models import CompletedBar, SignalCandidate, parse_timestamp, timestamp_text
from paper_trading.safeguards import CASH_SLEEVE, TREND_SLEEVE


UTC = timezone.utc
NEW_YORK = ZoneInfo("America/New_York")
LONDON = ZoneInfo("Europe/London")
STRATEGY_ID = "MNQ_PRECISION_FRONTIER_MIDDLE_V1"
TICK = 0.25


def _require_keys(values: Any, expected: set[str], label: str) -> dict[str, Any]:
    if not isinstance(values, dict) or set(values) != expected:
        raise ValueError(f"{label} schema mismatch")
    return values


def _strict_integer(value: Any, label: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def _number(
    value: Any, label: str, *, positive: bool = False, nonnegative: bool = False
) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be numeric")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be numeric") from exc
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    if positive and result <= 0:
        raise ValueError(f"{label} must be positive")
    if nonnegative and result < 0:
        raise ValueError(f"{label} must be nonnegative")
    return result


def _date_text(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be an ISO date")
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{label} must be an ISO date") from exc
    if parsed.isoformat() != value:
        raise ValueError(f"{label} must be a canonical ISO date")
    return value


def _finite(value: float | None) -> bool:
    return value is not None and math.isfinite(float(value))


def _median(values: list[float | None], minimum: int) -> float | None:
    clean = [float(value) for value in values if _finite(value)]
    return float(median(clean)) if len(clean) >= minimum else None


def _futures_session(stamp: datetime) -> str:
    local = stamp.astimezone(NEW_YORK)
    label = local.date() + (timedelta(days=1) if local.hour >= 18 else timedelta(0))
    return label.isoformat()


def _minute_of_day(stamp: datetime, zone: ZoneInfo) -> tuple[int, int]:
    local = stamp.astimezone(zone)
    return local.weekday(), local.hour * 60 + local.minute


def _allowed_and_bucket(decision_time: datetime) -> tuple[bool, str, str]:
    allowed = False
    session = ""
    bucket = ""
    weekday, clock = _minute_of_day(decision_time, LONDON)
    if weekday < 5 and 480 <= clock < 660:
        allowed = True
        session = "London"
        bucket = "London early" if clock < 570 else "London late"
    weekday, clock = _minute_of_day(decision_time, NEW_YORK)
    if weekday < 5 and 420 <= clock < 840:
        allowed = True
        session = "NY"
        if clock < 570:
            bucket = "NY early"
        elif clock < 690:
            bucket = "NY middle"
        else:
            bucket = "NY late"
    return allowed, session, bucket


def _known_closed_gap(start: datetime, end: datetime) -> bool:
    """Match the research model's regular CME maintenance/weekend closure test."""
    if end <= start:
        return True
    local = start.astimezone(NEW_YORK)
    day = datetime.combine(local.date(), time(), NEW_YORK)
    weekday = local.weekday()
    if weekday < 4 and local.hour == 17:
        reopening = day + timedelta(hours=18)
    elif weekday == 4 and local.hour >= 17:
        reopening = day + timedelta(days=2, hours=18)
    elif weekday == 5:
        reopening = day + timedelta(days=1, hours=18)
    elif weekday == 6 and local.hour < 18:
        reopening = day + timedelta(hours=18)
    else:
        return False
    return end <= reopening.astimezone(UTC)


def _round_tick(value: float, *, up: bool) -> float:
    scaled = value / TICK
    rounded = math.ceil(scaled - 1e-10) if up else math.floor(scaled + 1e-10)
    return round(rounded * TICK, 10)


def _event_id(
    sleeve: str, execute_at: datetime, instrument_id: str, side: int, stop: float | None
) -> str:
    payload = "|".join((
        STRATEGY_ID, sleeve, execute_at.astimezone(UTC).isoformat(),
        instrument_id, str(side), "" if stop is None else format(stop, ".12g"),
    ))
    return f"middle-v1-{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:24]}"


@dataclass
class _Ewm:
    length: int
    alpha: float
    count: int = 0
    current: float | None = None

    def update(self, value: float) -> float | None:
        self.count += 1
        self.current = value if self.current is None else (
            self.alpha * value + (1.0 - self.alpha) * self.current
        )
        return self.current if self.count >= self.length else None

    def to_dict(self) -> dict[str, Any]:
        return {"length": self.length, "alpha": self.alpha,
                "count": self.count, "current": self.current}

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "_Ewm":
        _require_keys(values, {"length", "alpha", "count", "current"}, "EWM state")
        length = _strict_integer(values["length"], "EWM length", minimum=1)
        alpha = _number(values["alpha"], "EWM alpha", positive=True)
        if alpha > 1:
            raise ValueError("EWM alpha cannot exceed one")
        count = _strict_integer(values["count"], "EWM count")
        current = values["current"]
        if count == 0:
            if current is not None:
                raise ValueError("empty EWM state cannot have a current value")
        else:
            current = _number(current, "EWM current", positive=True)
        return cls(length=length, alpha=alpha, count=count, current=current)


@dataclass
class _SeededAverage:
    length: int
    alpha: float
    count: int = 0
    total: float = 0.0
    current: float | None = None

    def update(self, value: float) -> float | None:
        self.count += 1
        if self.count <= self.length:
            self.total += value
            if self.count == self.length:
                self.current = self.total / self.length
        else:
            assert self.current is not None
            self.current = self.alpha * value + (1.0 - self.alpha) * self.current
        return self.current

    def to_dict(self) -> dict[str, Any]:
        return {"length": self.length, "alpha": self.alpha, "count": self.count,
                "total": self.total, "current": self.current}

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "_SeededAverage":
        _require_keys(
            values, {"length", "alpha", "count", "total", "current"},
            "seeded-average state",
        )
        length = _strict_integer(values["length"], "seeded-average length", minimum=1)
        alpha = _number(values["alpha"], "seeded-average alpha", positive=True)
        if alpha > 1:
            raise ValueError("seeded-average alpha cannot exceed one")
        count = _strict_integer(values["count"], "seeded-average count")
        total = _number(values["total"], "seeded-average total", nonnegative=True)
        current = values["current"]
        if count < length:
            if current is not None:
                raise ValueError("unseeded average cannot have a current value")
        else:
            current = _number(current, "seeded-average current", nonnegative=True)
            if count == length and not math.isclose(
                current, total / length, rel_tol=1e-12, abs_tol=1e-12
            ):
                raise ValueError("seeded-average seed is inconsistent")
        if count == 0 and total != 0:
            raise ValueError("empty seeded average cannot have a total")
        return cls(
            length=length, alpha=alpha, count=count, total=total, current=current
        )


@dataclass
class _MinuteFeatures:
    ema8: _Ewm = field(default_factory=lambda: _Ewm(8, 2.0 / 9.0))
    ema20: _Ewm = field(default_factory=lambda: _Ewm(20, 2.0 / 21.0))
    tr_window: deque[float] = field(default_factory=lambda: deque(maxlen=14))
    volume_history: deque[float] = field(default_factory=lambda: deque(maxlen=30))
    atr_history: deque[float | None] = field(default_factory=lambda: deque(maxlen=240))
    low_history: deque[float] = field(default_factory=lambda: deque(maxlen=4))
    high_history: deque[float] = field(default_factory=lambda: deque(maxlen=4))
    touch_long_history: deque[bool] = field(default_factory=lambda: deque(maxlen=4))
    touch_short_history: deque[bool] = field(default_factory=lambda: deque(maxlen=4))
    raw_long_history: deque[bool] = field(default_factory=lambda: deque(maxlen=5))
    raw_short_history: deque[bool] = field(default_factory=lambda: deque(maxlen=5))
    previous_close: float | None = None
    previous_high: float | None = None
    previous_low: float | None = None
    vwap_key: str | None = None
    vwap_volume: float = 0.0
    vwap_numerator: float = 0.0

    def reset_segment(self) -> None:
        self.ema8 = _Ewm(8, 2.0 / 9.0)
        self.ema20 = _Ewm(20, 2.0 / 21.0)
        for values in (
            self.tr_window, self.volume_history, self.atr_history,
            self.low_history, self.high_history, self.touch_long_history,
            self.touch_short_history, self.raw_long_history, self.raw_short_history,
        ):
            values.clear()
        self.previous_close = None
        self.previous_high = None
        self.previous_low = None

    def reset_vwap(self) -> None:
        self.vwap_key = None
        self.vwap_volume = 0.0
        self.vwap_numerator = 0.0

    def update(self, bar: CompletedBar) -> dict[str, Any]:
        prior_high, prior_low = self.previous_high, self.previous_low
        tr = bar.high - bar.low
        if self.previous_close is not None:
            tr = max(tr, abs(bar.high - self.previous_close), abs(bar.low - self.previous_close))
        self.tr_window.append(float(tr))
        atr14 = sum(self.tr_window) / 14.0 if len(self.tr_window) == 14 else None
        ema8 = self.ema8.update(bar.close)
        ema20 = self.ema20.update(bar.close)
        volume_median30 = (
            float(median(self.volume_history)) if len(self.volume_history) >= 20 else None
        )
        atr_median240 = _median(list(self.atr_history), 120)

        self.low_history.append(bar.low)
        self.high_history.append(bar.high)
        pullback_low4 = min(self.low_history) if len(self.low_history) >= 2 else None
        pullback_high4 = max(self.high_history) if len(self.high_history) >= 2 else None
        raw_touch_long = bool(
            _finite(ema20) and _finite(atr14) and bar.low <= float(ema20) + 0.20 * float(atr14)
        )
        raw_touch_short = bool(
            _finite(ema20) and _finite(atr14) and bar.high >= float(ema20) - 0.20 * float(atr14)
        )
        self.touch_long_history.append(raw_touch_long)
        self.touch_short_history.append(raw_touch_short)

        vwap_key = f"{_futures_session(bar.timestamp)}|{bar.instrument_id}"
        if vwap_key != self.vwap_key:
            self.vwap_key = vwap_key
            self.vwap_volume = 0.0
            self.vwap_numerator = 0.0
        typical = (bar.high + bar.low + bar.close) / 3.0
        self.vwap_volume += float(bar.volume)
        self.vwap_numerator += typical * float(bar.volume)
        vwap = (
            self.vwap_numerator / self.vwap_volume if self.vwap_volume > 0 else None
        )

        result = {
            "atr14": atr14, "ema8": ema8, "ema20": ema20,
            "volume_median30": volume_median30,
            "atr_median240": atr_median240,
            "prior_high": prior_high, "prior_low": prior_low,
            "pullback_low4": pullback_low4, "pullback_high4": pullback_high4,
            "touch_long": any(self.touch_long_history),
            "touch_short": any(self.touch_short_history),
            "vwap": vwap,
        }
        self.volume_history.append(float(bar.volume))
        self.atr_history.append(atr14)
        self.previous_close = bar.close
        self.previous_high = bar.high
        self.previous_low = bar.low
        return result

    def cooldown(self, raw_long: bool, raw_short: bool) -> tuple[bool, bool]:
        long_signal = bool(raw_long and not any(self.raw_long_history))
        short_signal = bool(raw_short and not any(self.raw_short_history))
        self.raw_long_history.append(bool(raw_long))
        self.raw_short_history.append(bool(raw_short))
        return long_signal, short_signal

    def to_dict(self) -> dict[str, Any]:
        return {
            "ema8": self.ema8.to_dict(), "ema20": self.ema20.to_dict(),
            "tr_window": list(self.tr_window), "volume_history": list(self.volume_history),
            "atr_history": list(self.atr_history), "low_history": list(self.low_history),
            "high_history": list(self.high_history),
            "touch_long_history": list(self.touch_long_history),
            "touch_short_history": list(self.touch_short_history),
            "raw_long_history": list(self.raw_long_history),
            "raw_short_history": list(self.raw_short_history),
            "previous_close": self.previous_close, "previous_high": self.previous_high,
            "previous_low": self.previous_low, "vwap_key": self.vwap_key,
            "vwap_volume": self.vwap_volume, "vwap_numerator": self.vwap_numerator,
        }

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "_MinuteFeatures":
        expected = {
            "ema8", "ema20", "tr_window", "volume_history", "atr_history",
            "low_history", "high_history", "touch_long_history",
            "touch_short_history", "raw_long_history", "raw_short_history",
            "previous_close", "previous_high", "previous_low", "vwap_key",
            "vwap_volume", "vwap_numerator",
        }
        _require_keys(values, expected, "minute-feature state")
        result = cls()
        result.ema8 = _Ewm.from_dict(values["ema8"])
        result.ema20 = _Ewm.from_dict(values["ema20"])
        if (
            (result.ema8.length, result.ema8.alpha) != (8, 2.0 / 9.0)
            or (result.ema20.length, result.ema20.alpha) != (20, 2.0 / 21.0)
            or result.ema8.count != result.ema20.count
        ):
            raise ValueError("minute EMA constants or counts differ from the frozen strategy")
        count = result.ema8.count
        for name, maximum in (
            ("tr_window", 14), ("volume_history", 30), ("atr_history", 240),
            ("low_history", 4), ("high_history", 4),
            ("touch_long_history", 4), ("touch_short_history", 4),
            ("raw_long_history", 5), ("raw_short_history", 5),
        ):
            raw = values[name]
            if not isinstance(raw, list) or len(raw) != min(count, maximum):
                raise ValueError(f"{name} length is inconsistent with minute count")
            setattr(result, name, deque(raw, maxlen=maximum))
        result.tr_window = deque(
            (_number(value, "true range", nonnegative=True)
             for value in result.tr_window), maxlen=14
        )
        result.volume_history = deque(
            (_number(value, "minute volume", nonnegative=True)
             for value in result.volume_history), maxlen=30
        )
        checked_atr: list[float | None] = []
        for value in result.atr_history:
            checked_atr.append(
                None if value is None else _number(value, "minute ATR", nonnegative=True)
            )
        result.atr_history = deque(checked_atr, maxlen=240)
        result.low_history = deque(
            (_number(value, "minute low", positive=True) for value in result.low_history),
            maxlen=4,
        )
        result.high_history = deque(
            (_number(value, "minute high", positive=True) for value in result.high_history),
            maxlen=4,
        )
        if any(low > high for low, high in zip(result.low_history, result.high_history)):
            raise ValueError("minute high/low history is inconsistent")
        for name, maximum in (
            ("touch_long_history", 4), ("touch_short_history", 4),
            ("raw_long_history", 5), ("raw_short_history", 5),
        ):
            raw = getattr(result, name)
            if not all(type(value) is bool for value in raw):
                raise ValueError(f"{name} must contain booleans")
            setattr(result, name, deque(raw, maxlen=maximum))

        previous = [values[name] for name in (
            "previous_close", "previous_high", "previous_low"
        )]
        if count == 0:
            if any(value is not None for value in previous):
                raise ValueError("empty minute state cannot have previous prices")
            result.previous_close = result.previous_high = result.previous_low = None
        else:
            result.previous_close = _number(
                values["previous_close"], "previous close", positive=True
            )
            result.previous_high = _number(
                values["previous_high"], "previous high", positive=True
            )
            result.previous_low = _number(
                values["previous_low"], "previous low", positive=True
            )
            if not result.previous_low <= result.previous_close <= result.previous_high:
                raise ValueError("previous minute OHLC values are inconsistent")

        result.vwap_volume = _number(
            values["vwap_volume"], "VWAP volume", nonnegative=True
        )
        result.vwap_numerator = _number(
            values["vwap_numerator"], "VWAP numerator", nonnegative=True
        )
        result.vwap_key = values["vwap_key"]
        if result.vwap_key is None:
            if result.vwap_volume != 0 or result.vwap_numerator != 0:
                raise ValueError("VWAP totals require a VWAP key")
        elif not isinstance(result.vwap_key, str) or not result.vwap_key.strip():
            raise ValueError("VWAP key must be a nonempty string")
        if result.vwap_volume == 0 and result.vwap_numerator != 0:
            raise ValueError("zero VWAP volume requires a zero numerator")
        return result


@dataclass
class _FiveIndicators:
    ema20: _SeededAverage = field(default_factory=lambda: _SeededAverage(20, 2.0 / 21.0))
    ema50: _SeededAverage = field(default_factory=lambda: _SeededAverage(50, 2.0 / 51.0))
    atr14: _SeededAverage = field(default_factory=lambda: _SeededAverage(14, 1.0 / 14.0))
    ema20_outputs: deque[float | None] = field(default_factory=lambda: deque(maxlen=3))
    previous_close: float | None = None
    last_end: datetime | None = None
    instrument_id: str | None = None

    def reset(self) -> None:
        self.ema20 = _SeededAverage(20, 2.0 / 21.0)
        self.ema50 = _SeededAverage(50, 2.0 / 51.0)
        self.atr14 = _SeededAverage(14, 1.0 / 14.0)
        self.ema20_outputs.clear()
        self.previous_close = None
        self.last_end = None
        self.instrument_id = None

    def update(
        self, *, start: datetime, end: datetime, high: float, low: float,
        close: float, instrument_id: str,
    ) -> dict[str, Any]:
        continuing = bool(
            self.instrument_id == instrument_id
            and self.last_end is not None
            and (start == self.last_end or _known_closed_gap(self.last_end, start))
        )
        if not continuing:
            self.reset()
        tr = high - low
        if self.previous_close is not None:
            tr = max(tr, abs(high - self.previous_close), abs(low - self.previous_close))
        ema20 = self.ema20.update(close)
        ema50 = self.ema50.update(close)
        atr14 = self.atr14.update(tr)
        ema20_lag3 = self.ema20_outputs[0] if len(self.ema20_outputs) == 3 else None
        self.ema20_outputs.append(ema20)
        self.previous_close = close
        self.last_end = end
        self.instrument_id = instrument_id
        return {
            "available_at": end, "instrument_id": instrument_id, "eligible": True,
            "close": close, "ema20": ema20, "ema50": ema50,
            "ema20_lag3": ema20_lag3, "atr14": atr14,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "ema20": self.ema20.to_dict(), "ema50": self.ema50.to_dict(),
            "atr14": self.atr14.to_dict(), "ema20_outputs": list(self.ema20_outputs),
            "previous_close": self.previous_close, "last_end": timestamp_text(self.last_end),
            "instrument_id": self.instrument_id,
        }

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "_FiveIndicators":
        expected = {
            "ema20", "ema50", "atr14", "ema20_outputs", "previous_close",
            "last_end", "instrument_id",
        }
        _require_keys(values, expected, "five-minute indicator state")
        result = cls()
        result.ema20 = _SeededAverage.from_dict(values["ema20"])
        result.ema50 = _SeededAverage.from_dict(values["ema50"])
        result.atr14 = _SeededAverage.from_dict(values["atr14"])
        expected_constants = (
            (result.ema20.length, result.ema20.alpha, 20, 2.0 / 21.0),
            (result.ema50.length, result.ema50.alpha, 50, 2.0 / 51.0),
            (result.atr14.length, result.atr14.alpha, 14, 1.0 / 14.0),
        )
        if any(length != wanted_length or alpha != wanted_alpha
               for length, alpha, wanted_length, wanted_alpha in expected_constants):
            raise ValueError("five-minute indicator constants differ from frozen strategy")
        counts = {result.ema20.count, result.ema50.count, result.atr14.count}
        if len(counts) != 1:
            raise ValueError("five-minute indicator counts disagree")
        count = result.ema20.count
        raw_outputs = values["ema20_outputs"]
        if not isinstance(raw_outputs, list) or len(raw_outputs) != min(count, 3):
            raise ValueError("five-minute EMA output history has the wrong length")
        outputs: list[float | None] = []
        for value in raw_outputs:
            outputs.append(
                None if value is None else _number(value, "five-minute EMA output", positive=True)
            )
        result.ema20_outputs = deque(outputs, maxlen=3)
        if count < 20 and any(value is not None for value in outputs):
            raise ValueError("unseeded five-minute EMA output must be null")
        result.last_end = parse_timestamp(values["last_end"])
        if count == 0:
            if any(values[name] is not None for name in (
                "previous_close", "last_end", "instrument_id"
            )):
                raise ValueError("empty five-minute indicators contain prior-bar state")
            result.previous_close = None
            result.instrument_id = None
        else:
            result.previous_close = _number(
                values["previous_close"], "five-minute previous close", positive=True
            )
            result.instrument_id = values["instrument_id"]
            if not isinstance(result.instrument_id, str) or not result.instrument_id.strip():
                raise ValueError("five-minute instrument must be a nonempty string")
            if result.last_end is None or result.last_end.second or result.last_end.microsecond:
                raise ValueError("five-minute last end must be an exact timestamp")
            if result.last_end.minute % 5:
                raise ValueError("five-minute last end is off boundary")
        return result


@dataclass
class _FiveAggregator:
    indicators: _FiveIndicators = field(default_factory=_FiveIndicators)
    pending: list[dict[str, Any]] = field(default_factory=list)
    pending_start: datetime | None = None
    latest: dict[str, Any] | None = None

    def hard_reset(self) -> None:
        self.indicators.reset()
        self.pending.clear()
        self.pending_start = None
        self.latest = None

    def add(self, bar: CompletedBar) -> dict[str, Any] | None:
        minute = bar.timestamp.minute
        start = bar.timestamp.replace(minute=minute - minute % 5)
        if self.pending_start is not None and start != self.pending_start:
            self.hard_reset()
        if self.pending_start is None:
            self.pending_start = start
        self.pending.append({
            "timestamp": bar.timestamp, "open": bar.open, "high": bar.high,
            "low": bar.low, "close": bar.close, "volume": bar.volume,
            "instrument_id": bar.instrument_id, "eligible": bar.eligible,
        })
        if bar.timestamp != start + timedelta(minutes=4):
            return None
        expected = [start + timedelta(minutes=value) for value in range(5)]
        valid = bool(
            len(self.pending) == 5
            and [row["timestamp"] for row in self.pending] == expected
            and all(row["eligible"] for row in self.pending)
            and len({row["instrument_id"] for row in self.pending}) == 1
        )
        rows = self.pending
        self.pending = []
        self.pending_start = None
        if not valid:
            self.indicators.reset()
            self.latest = None
            return None
        end = start + timedelta(minutes=5)
        self.latest = self.indicators.update(
            start=start, end=end, high=max(row["high"] for row in rows),
            low=min(row["low"] for row in rows), close=float(rows[-1]["close"]),
            instrument_id=str(rows[0]["instrument_id"]),
        )
        return self.latest

    def to_dict(self) -> dict[str, Any]:
        pending = []
        for row in self.pending:
            item = dict(row)
            item["timestamp"] = timestamp_text(item["timestamp"])
            pending.append(item)
        latest = None if self.latest is None else dict(self.latest)
        if latest is not None:
            latest["available_at"] = timestamp_text(latest["available_at"])
        return {
            "indicators": self.indicators.to_dict(), "pending": pending,
            "pending_start": timestamp_text(self.pending_start), "latest": latest,
        }

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "_FiveAggregator":
        _require_keys(
            values, {"indicators", "pending", "pending_start", "latest"},
            "five-minute aggregator state",
        )
        result = cls(indicators=_FiveIndicators.from_dict(values["indicators"]))
        if not isinstance(values["pending"], list) or len(values["pending"]) > 4:
            raise ValueError("five-minute pending rows must contain zero to four bars")
        result.pending = []
        pending_fields = {
            "timestamp", "open", "high", "low", "close", "volume",
            "instrument_id", "eligible",
        }
        for raw_row in values["pending"]:
            _require_keys(raw_row, pending_fields, "pending five-minute row")
            row = dict(raw_row)
            row["timestamp"] = parse_timestamp(row["timestamp"])
            if row["timestamp"] is None:
                raise ValueError("pending five-minute timestamp is required")
            for name in ("open", "high", "low", "close"):
                row[name] = _number(row[name], f"pending {name}", positive=True)
            if (
                row["high"] < max(row["open"], row["close"], row["low"])
                or row["low"] > min(row["open"], row["close"], row["high"])
            ):
                raise ValueError("pending five-minute OHLC is invalid")
            row["volume"] = _strict_integer(row["volume"], "pending volume")
            if not isinstance(row["instrument_id"], str) or not row["instrument_id"].strip():
                raise ValueError("pending instrument must be a nonempty string")
            if type(row["eligible"]) is not bool:
                raise ValueError("pending eligibility must be boolean")
            result.pending.append(row)
        result.pending_start = parse_timestamp(values["pending_start"])
        if bool(result.pending) != (result.pending_start is not None):
            raise ValueError("pending five-minute rows and start disagree")
        if result.pending_start is not None:
            if result.pending_start.second or result.pending_start.microsecond:
                raise ValueError("pending five-minute start must be exact")
            if result.pending_start.minute % 5:
                raise ValueError("pending five-minute start is off boundary")
            expected_times = [
                result.pending_start + timedelta(minutes=offset)
                for offset in range(len(result.pending))
            ]
            if [row["timestamp"] for row in result.pending] != expected_times:
                raise ValueError("pending five-minute timestamps are not consecutive")
            if len({row["instrument_id"] for row in result.pending}) != 1:
                raise ValueError("pending five-minute rows cross instruments")

        result.latest = values["latest"]
        if result.latest is not None:
            latest_fields = {
                "available_at", "instrument_id", "eligible", "close", "ema20",
                "ema50", "ema20_lag3", "atr14",
            }
            _require_keys(result.latest, latest_fields, "latest five-minute snapshot")
            result.latest = dict(result.latest)
            result.latest["available_at"] = parse_timestamp(result.latest["available_at"])
            if result.latest["available_at"] is None:
                raise ValueError("latest five-minute timestamp is required")
            if type(result.latest["eligible"]) is not bool or not result.latest["eligible"]:
                raise ValueError("latest five-minute snapshot must be eligible")
            if (
                not isinstance(result.latest["instrument_id"], str)
                or not result.latest["instrument_id"].strip()
            ):
                raise ValueError("latest five-minute instrument is required")
            result.latest["close"] = _number(
                result.latest["close"], "latest five-minute close", positive=True
            )
            for name in ("ema20", "ema50", "ema20_lag3", "atr14"):
                if result.latest[name] is not None:
                    result.latest[name] = _number(
                        result.latest[name], f"latest five-minute {name}",
                        nonnegative=True,
                    )
            if (
                result.indicators.last_end != result.latest["available_at"]
                or result.indicators.instrument_id != result.latest["instrument_id"]
                or result.indicators.previous_close != result.latest["close"]
            ):
                raise ValueError("latest five-minute snapshot disagrees with indicators")
        if (result.indicators.ema20.count == 0) != (result.latest is None):
            raise ValueError("latest five-minute snapshot presence is inconsistent")
        return result


@dataclass
class _RthTracker:
    calendar_date: str | None = None
    current: dict[str, Any] | None = None
    last_observed: dict[str, Any] | None = None

    def _finalize(self) -> None:
        if self.current is None:
            return
        current = self.current
        complete = bool(
            current["complete"] and current["count"] == 390
            and current["first_clock"] == 570 and current["last_clock"] == 959
            and current["last_close"] is not None and current["instrument_id"] is not None
        )
        self.last_observed = {
            "date": current["date"], "complete": complete,
            "instrument_id": current["instrument_id"],
            "close": current["last_close"] if complete else None,
        }
        self.current = None

    def _roll_date(self, local_date: str) -> None:
        if self.calendar_date is not None and local_date != self.calendar_date:
            self._finalize()
        self.calendar_date = local_date

    def update(self, bar: CompletedBar, *, accepted: bool) -> dict[str, Any] | None:
        local = bar.timestamp.astimezone(NEW_YORK)
        date_text = local.date().isoformat()
        self._roll_date(date_text)
        clock = local.hour * 60 + local.minute
        if not 570 <= clock < 960:
            return None
        if self.current is None:
            self.current = {
                "date": date_text, "complete": clock == 570 and accepted,
                "count": 0, "first_clock": clock, "last_clock": None,
                "expected_clock": 570, "instrument_id": bar.instrument_id,
                "last_close": None, "opening": [],
            }
        current = self.current
        assert current is not None
        current["count"] += 1
        if (
            not accepted or clock != current["expected_clock"]
            or bar.instrument_id != current["instrument_id"]
        ):
            current["complete"] = False
        current["last_clock"] = clock
        current["expected_clock"] = clock + 1
        if accepted:
            current["last_close"] = bar.close
        if 570 <= clock < 600:
            current["opening"].append({
                "clock": clock, "open": bar.open, "high": bar.high,
                "low": bar.low, "close": bar.close, "volume": bar.volume,
                "instrument_id": bar.instrument_id, "accepted": accepted,
            })
        pending = None
        if clock == 599:
            pending = self._opening_signal(bar)
        if clock == 959:
            self._finalize()
        return pending

    def _opening_signal(self, bar: CompletedBar) -> dict[str, Any] | None:
        current, prior = self.current, self.last_observed
        if current is None or prior is None or not prior.get("complete"):
            return None
        opening = current["opening"]
        if (
            len(opening) != 30
            or [row["clock"] for row in opening] != list(range(570, 600))
            or not all(row["accepted"] for row in opening)
            or len({row["instrument_id"] for row in opening}) != 1
            or str(prior["instrument_id"]) != str(opening[0]["instrument_id"])
        ):
            return None
        prior_close = float(prior["close"])
        opening_open = float(opening[0]["open"])
        opening_close = float(opening[-1]["close"])
        move = opening_close - prior_close
        if abs(move) < 1e-12:
            return None
        side = 1 if move > 0 else -1
        previous = prior_close
        true_ranges: list[float] = []
        for row in opening:
            true_ranges.append(max(
                row["high"] - row["low"], abs(row["high"] - previous),
                abs(row["low"] - previous),
            ))
            previous = row["close"]
        atr = sum(true_ranges[-14:]) / 14.0
        if not math.isfinite(atr) or atr <= 0:
            return None
        stop = _round_tick(
            min(row["low"] for row in opening) - TICK if side == 1
            else max(row["high"] for row in opening) + TICK,
            up=side < 0,
        )
        return {
            "date": current["date"], "instrument_id": str(opening[0]["instrument_id"]),
            "side": side, "stop": stop, "signal_bar_open": bar.timestamp,
            "source_available_at": bar.bar_end, "prior_session_close": prior_close,
            "opening_half_hour_open": opening_open,
            "opening_half_hour_close": opening_close, "frozen_atr": atr,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "calendar_date": self.calendar_date, "current": self.current,
            "last_observed": self.last_observed,
        }

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "_RthTracker":
        _require_keys(values, {"calendar_date", "current", "last_observed"}, "RTH state")
        calendar_date = values["calendar_date"]
        if calendar_date is not None:
            calendar_date = _date_text(calendar_date, "RTH calendar date")

        last_observed = values["last_observed"]
        if last_observed is not None:
            observed_fields = {"date", "complete", "instrument_id", "close"}
            _require_keys(last_observed, observed_fields, "last observed RTH session")
            last_observed = dict(last_observed)
            last_observed["date"] = _date_text(
                last_observed["date"], "last observed RTH date"
            )
            if type(last_observed["complete"]) is not bool:
                raise ValueError("last observed RTH complete flag must be boolean")
            if (
                not isinstance(last_observed["instrument_id"], str)
                or not last_observed["instrument_id"].strip()
            ):
                raise ValueError("last observed RTH instrument is required")
            if last_observed["complete"]:
                last_observed["close"] = _number(
                    last_observed["close"], "last observed RTH close", positive=True
                )
            elif last_observed["close"] is not None:
                raise ValueError("incomplete RTH session cannot retain a close")

        current = values["current"]
        if current is not None:
            current_fields = {
                "date", "complete", "count", "first_clock", "last_clock",
                "expected_clock", "instrument_id", "last_close", "opening",
            }
            _require_keys(current, current_fields, "current RTH session")
            current = dict(current)
            current["date"] = _date_text(current["date"], "current RTH date")
            if calendar_date != current["date"]:
                raise ValueError("current RTH date differs from calendar date")
            if type(current["complete"]) is not bool:
                raise ValueError("current RTH complete flag must be boolean")
            current["count"] = _strict_integer(
                current["count"], "current RTH count", minimum=1
            )
            if current["count"] > 389:
                raise ValueError("a completed RTH session must already be finalized")
            for name in ("first_clock", "last_clock", "expected_clock"):
                current[name] = _strict_integer(current[name], f"current RTH {name}")
            if not 570 <= current["first_clock"] <= current["last_clock"] < 959:
                raise ValueError("current RTH clock bounds are invalid")
            if current["expected_clock"] != current["last_clock"] + 1:
                raise ValueError("current RTH expected clock is inconsistent")
            if current["complete"] and (
                current["first_clock"] != 570
                or current["count"] != current["last_clock"] - 569
            ):
                raise ValueError("complete in-progress RTH state contains a gap")
            if (
                not isinstance(current["instrument_id"], str)
                or not current["instrument_id"].strip()
            ):
                raise ValueError("current RTH instrument is required")
            if current["last_close"] is not None:
                current["last_close"] = _number(
                    current["last_close"], "current RTH last close", positive=True
                )
            if not isinstance(current["opening"], list) or len(current["opening"]) > 30:
                raise ValueError("current RTH opening rows are invalid")
            opening_fields = {
                "clock", "open", "high", "low", "close", "volume",
                "instrument_id", "accepted",
            }
            checked_opening: list[dict[str, Any]] = []
            for raw_row in current["opening"]:
                _require_keys(raw_row, opening_fields, "RTH opening row")
                row = dict(raw_row)
                row["clock"] = _strict_integer(row["clock"], "RTH opening clock")
                if not 570 <= row["clock"] < 600:
                    raise ValueError("RTH opening clock lies outside opening half hour")
                for name in ("open", "high", "low", "close"):
                    row[name] = _number(row[name], f"RTH opening {name}", positive=True)
                if (
                    row["high"] < max(row["open"], row["close"], row["low"])
                    or row["low"] > min(row["open"], row["close"], row["high"])
                ):
                    raise ValueError("RTH opening OHLC is invalid")
                row["volume"] = _strict_integer(row["volume"], "RTH opening volume")
                if row["instrument_id"] != current["instrument_id"]:
                    raise ValueError("RTH opening rows cross instruments")
                if type(row["accepted"]) is not bool:
                    raise ValueError("RTH opening accepted flag must be boolean")
                checked_opening.append(row)
            clocks = [row["clock"] for row in checked_opening]
            if clocks != sorted(set(clocks)):
                raise ValueError("RTH opening clocks must be unique and ordered")
            current["opening"] = checked_opening

        if current is not None and last_observed is not None:
            if last_observed["date"] >= current["date"]:
                raise ValueError("last observed RTH date must precede current date")
        if calendar_date is None and (current is not None or last_observed is not None):
            raise ValueError("RTH observations require a calendar date")
        return cls(
            calendar_date=calendar_date, current=current,
            last_observed=last_observed,
        )


@dataclass(frozen=True)
class SignalEngineConfig:
    max_delivery_lag_seconds: float = 30.0
    recent_bar_cache: int = 2_048

    def __post_init__(self) -> None:
        if not math.isfinite(self.max_delivery_lag_seconds) or self.max_delivery_lag_seconds < 0:
            raise ValueError("max_delivery_lag_seconds must be finite and nonnegative")
        if type(self.recent_bar_cache) is not int or self.recent_bar_cache < 2:
            raise ValueError("recent_bar_cache must be an integer of at least two")


class MiddleSignalEngine:
    """Stateful, deterministic candidate generator with no execution capability."""

    STATE_VERSION = 1

    def __init__(self, config: SignalEngineConfig | None = None) -> None:
        self.config = config or SignalEngineConfig()
        self.minute = _MinuteFeatures()
        self.five = _FiveAggregator()
        self.rth = _RthTracker()
        self.pending_cash: dict[str, Any] | None = None
        self.last_timestamp: datetime | None = None
        self.last_instrument: str | None = None
        self.last_accepted = False
        self.current_session: str | None = None
        self.session_blocked = False
        self.block_reason: str | None = None
        self._seen: dict[str, str] = {}
        self._seen_order: deque[str] = deque()
        self.emitted_event_ids: set[str] = set()
        self.last_status = "initialized"

    def _remember(self, bar: CompletedBar) -> None:
        key = bar.timestamp.isoformat()
        self._seen[key] = bar.fingerprint()
        self._seen_order.append(key)
        while len(self._seen_order) > self.config.recent_bar_cache:
            expired = self._seen_order.popleft()
            self._seen.pop(expired, None)

    def _advance_session(self, bar: CompletedBar) -> None:
        session = _futures_session(bar.timestamp)
        if session != self.current_session:
            self.current_session = session
            self.session_blocked = False
            self.block_reason = None
            self.pending_cash = None

    def _block(self, reason: str) -> None:
        self.session_blocked = True
        self.block_reason = reason
        self.pending_cash = None
        self.last_status = reason

    def _break_features(self, *, reset_five: bool) -> None:
        self.minute.reset_segment()
        self.minute.reset_vwap()
        if reset_five:
            self.five.hard_reset()

    def on_bar(self, bar: CompletedBar) -> list[SignalCandidate]:
        """Consume one completed bar and return zero or more new candidates."""
        if not isinstance(bar, CompletedBar):
            raise TypeError("on_bar requires CompletedBar")
        key = bar.timestamp.isoformat()
        prior_fingerprint = self._seen.get(key)
        if prior_fingerprint is not None:
            if prior_fingerprint == bar.fingerprint():
                self.last_status = "duplicate_ignored"
                return []
            self._block("conflicting_duplicate")
            return []
        if self.last_timestamp is not None and bar.timestamp <= self.last_timestamp:
            self._block("out_of_order_bar")
            return []

        self._advance_session(bar)
        gap = None if self.last_timestamp is None else bar.timestamp - self.last_timestamp
        roll = self.last_instrument is not None and bar.instrument_id != self.last_instrument
        if gap is not None and gap != timedelta(minutes=1):
            closed = _known_closed_gap(self.last_timestamp + timedelta(minutes=1), bar.timestamp)
            self._break_features(reset_five=not closed)
            if not closed:
                self._block("unexplained_gap")
        elif not self.last_accepted and self.last_timestamp is not None:
            self._break_features(reset_five=True)
        if roll:
            self._break_features(reset_five=True)
            self.pending_cash = None

        stale = (bar.received_at - bar.bar_end).total_seconds() > self.config.max_delivery_lag_seconds
        accepted = bool(bar.eligible and not stale)
        self._remember(bar)
        pending = self.rth.update(bar, accepted=accepted)
        if pending is not None:
            self.pending_cash = pending
        if not accepted:
            self._break_features(reset_five=True)
            self._block("stale_bar" if stale else "ineligible_bar")
            self.last_timestamp = bar.timestamp
            self.last_instrument = bar.instrument_id
            self.last_accepted = False
            return []

        snapshot = self.minute.update(bar)
        self.five.add(bar)
        candidates: list[SignalCandidate] = []
        trend = self._trend_candidate(bar, snapshot)
        if trend is not None:
            candidates.append(trend)
        cash = self._cash_candidate(bar)
        if cash is not None:
            candidates.append(cash)

        self.last_timestamp = bar.timestamp
        self.last_instrument = bar.instrument_id
        self.last_accepted = True
        unique: list[SignalCandidate] = []
        for candidate in candidates:
            if candidate.event_id not in self.emitted_event_ids:
                self.emitted_event_ids.add(candidate.event_id)
                unique.append(candidate)
        self.last_status = "candidate" if unique else (
            f"blocked:{self.block_reason}" if self.session_blocked else "accepted"
        )
        return unique

    def _trend_candidate(
        self, bar: CompletedBar, values: dict[str, Any]
    ) -> SignalCandidate | None:
        decision_time = bar.bar_end
        allowed, session, bucket = _allowed_and_bucket(decision_time)
        five = self.five.latest
        five_ready = bool(
            five is not None
            and five["instrument_id"] == bar.instrument_id
            and five["available_at"] <= decision_time
            and decision_time - five["available_at"] <= timedelta(days=1)
            and all(_finite(five[name]) for name in ("close", "ema20", "ema50", "ema20_lag3", "atr14"))
            and float(five["atr14"]) > 0
        )
        required = (
            "atr14", "ema8", "ema20", "volume_median30", "vwap",
            "prior_high", "prior_low", "atr_median240",
        )
        quality = bool(
            allowed and five_ready and all(_finite(values[name]) for name in required)
            and float(values["atr14"]) > 0
            and float(values["volume_median30"]) > 0
        )
        raw_long = raw_short = False
        volume_ratio = math.nan
        if quality:
            atr = float(values["atr14"])
            bar_range = bar.high - bar.low
            body = abs(bar.close - bar.open)
            volume_ratio = bar.volume / float(values["volume_median30"])
            five_long = bool(
                float(five["ema20"]) > float(five["ema50"])
                and float(five["close"]) > float(five["ema20"])
                and float(five["ema20"]) > float(five["ema20_lag3"])
            )
            five_short = bool(
                float(five["ema20"]) < float(five["ema50"])
                and float(five["close"]) < float(five["ema20"])
                and float(five["ema20"]) < float(five["ema20_lag3"])
            )
            raw_long = bool(
                five_long and float(values["ema8"]) >= float(values["ema20"])
                and bar.close > float(values["vwap"]) and values["touch_long"]
                and bar.close > float(values["prior_high"]) and bar.close > bar.open
                and body >= 0.15 * atr and volume_ratio >= 0.60
                and bar.close >= bar.low + 0.60 * bar_range
            )
            raw_short = bool(
                five_short and float(values["ema8"]) <= float(values["ema20"])
                and bar.close < float(values["vwap"]) and values["touch_short"]
                and bar.close < float(values["prior_low"]) and bar.close < bar.open
                and body >= 0.15 * atr and volume_ratio >= 0.60
                and bar.close <= bar.low + 0.40 * bar_range
            )
        long_signal, short_signal = self.minute.cooldown(raw_long, raw_short)
        if (
            self.session_blocked or session != "NY" or bucket != "NY middle"
            or not (long_signal ^ short_signal) or volume_ratio < 1.0
        ):
            return None
        side = 1 if long_signal else -1
        atr = float(values["atr14"])
        minimum = 0.65 * atr
        if side == 1:
            structure = float(values["pullback_low4"]) - TICK
            stop = min(structure, bar.close - minimum)
        else:
            structure = float(values["pullback_high4"]) + TICK
            stop = max(structure, bar.close + minimum)
        distance = (bar.close - stop) * side
        if distance <= 0 or distance > 2.5 * atr:
            return None
        event_id = _event_id(TREND_SLEEVE, decision_time, bar.instrument_id, side, stop)
        return SignalCandidate(
            event_id=event_id, sleeve=TREND_SLEEVE, side=side,
            instrument_id=bar.instrument_id, signal_bar_open=bar.timestamp,
            decision_available_at=decision_time, execute_at=decision_time,
            structural_stop=float(stop), target_r=1.0, maximum_hold_minutes=10,
            timed_exit_at=None,
            metadata={
                "strategy_id": STRATEGY_ID, "signal_close": bar.close,
                "signal_volume_ratio": volume_ratio,
                "signal_volatility_ratio": atr / float(values["atr_median240"]),
                "signal_time_bucket": bucket, "frozen_atr": atr,
                "base_raw_volume_threshold": 0.60,
                "frozen_candidate_volume_threshold": 1.0,
            },
        )

    def _cash_candidate(self, bar: CompletedBar) -> SignalCandidate | None:
        local = bar.timestamp.astimezone(NEW_YORK)
        if local.hour != 15 or local.minute != 29:
            return None
        pending = self.pending_cash
        self.pending_cash = None
        if (
            pending is None or self.session_blocked
            or pending["date"] != local.date().isoformat()
            or pending["instrument_id"] != bar.instrument_id
        ):
            return None
        execute_at = bar.bar_end
        timed_exit = datetime.combine(local.date(), time(16, 0), NEW_YORK).astimezone(UTC)
        side = int(pending["side"])
        stop = float(pending["stop"])
        event_id = _event_id(CASH_SLEEVE, execute_at, bar.instrument_id, side, stop)
        return SignalCandidate(
            event_id=event_id, sleeve=CASH_SLEEVE, side=side,
            instrument_id=bar.instrument_id,
            signal_bar_open=pending["signal_bar_open"],
            decision_available_at=pending["source_available_at"], execute_at=execute_at,
            structural_stop=stop, target_r=None, maximum_hold_minutes=None,
            timed_exit_at=timed_exit,
            metadata={
                "strategy_id": STRATEGY_ID,
                "stop_role": "diagnostic_only_fixed_time_exit",
                "prior_session_close": pending["prior_session_close"],
                "opening_half_hour_open": pending["opening_half_hour_open"],
                "opening_half_hour_close": pending["opening_half_hour_close"],
                "frozen_atr": pending["frozen_atr"],
            },
        )

    def to_state(self) -> dict[str, Any]:
        pending_cash = None if self.pending_cash is None else dict(self.pending_cash)
        if pending_cash is not None:
            pending_cash["signal_bar_open"] = timestamp_text(pending_cash["signal_bar_open"])
            pending_cash["source_available_at"] = timestamp_text(
                pending_cash["source_available_at"]
            )
        return {
            "state_version": self.STATE_VERSION,
            "strategy_id": STRATEGY_ID,
            "config": {
                "max_delivery_lag_seconds": self.config.max_delivery_lag_seconds,
                "recent_bar_cache": self.config.recent_bar_cache,
            },
            "minute": self.minute.to_dict(), "five": self.five.to_dict(),
            "rth": self.rth.to_dict(), "pending_cash": pending_cash,
            "last_timestamp": timestamp_text(self.last_timestamp),
            "last_instrument": self.last_instrument, "last_accepted": self.last_accepted,
            "current_session": self.current_session,
            "session_blocked": self.session_blocked, "block_reason": self.block_reason,
            "seen": dict(self._seen), "seen_order": list(self._seen_order),
            "emitted_event_ids": sorted(self.emitted_event_ids),
            "last_status": self.last_status,
        }

    @classmethod
    def from_state(cls, values: dict[str, Any]) -> "MiddleSignalEngine":
        required = {
            "state_version", "strategy_id", "config", "minute", "five", "rth",
            "pending_cash", "last_timestamp", "last_instrument", "last_accepted",
            "current_session", "session_blocked", "block_reason", "seen",
            "seen_order", "emitted_event_ids", "last_status",
        }
        if set(values) != required:
            raise ValueError("signal-engine state schema mismatch")
        if values.get("state_version") != cls.STATE_VERSION:
            raise ValueError("unsupported signal-engine state version")
        if values.get("strategy_id") != STRATEGY_ID:
            raise ValueError("signal-engine strategy mismatch")
        result = cls(SignalEngineConfig(**values["config"]))
        result.minute = _MinuteFeatures.from_dict(values["minute"])
        result.five = _FiveAggregator.from_dict(values["five"])
        result.rth = _RthTracker.from_dict(values["rth"])
        result.pending_cash = values["pending_cash"]
        if result.pending_cash is not None:
            pending_fields = {
                "date", "instrument_id", "side", "stop", "signal_bar_open",
                "source_available_at", "prior_session_close",
                "opening_half_hour_open", "opening_half_hour_close", "frozen_atr",
            }
            _require_keys(result.pending_cash, pending_fields, "pending cash signal")
            result.pending_cash = dict(result.pending_cash)
            result.pending_cash["date"] = _date_text(
                result.pending_cash["date"], "pending cash date"
            )
            if (
                not isinstance(result.pending_cash["instrument_id"], str)
                or not result.pending_cash["instrument_id"].strip()
            ):
                raise ValueError("pending cash instrument is required")
            if result.pending_cash["side"] not in (-1, 1):
                raise ValueError("pending cash side must be -1 or 1")
            for name in (
                "stop", "prior_session_close", "opening_half_hour_open",
                "opening_half_hour_close", "frozen_atr",
            ):
                result.pending_cash[name] = _number(
                    result.pending_cash[name], f"pending cash {name}", positive=True
                )
            result.pending_cash["signal_bar_open"] = parse_timestamp(
                result.pending_cash["signal_bar_open"]
            )
            result.pending_cash["source_available_at"] = parse_timestamp(
                result.pending_cash["source_available_at"]
            )
            if (
                result.pending_cash["signal_bar_open"] is None
                or result.pending_cash["source_available_at"]
                != result.pending_cash["signal_bar_open"] + timedelta(minutes=1)
                or result.pending_cash["signal_bar_open"].astimezone(NEW_YORK).date().isoformat()
                != result.pending_cash["date"]
            ):
                raise ValueError("pending cash timestamps are inconsistent")
        result.last_timestamp = parse_timestamp(values["last_timestamp"])
        result.last_instrument = values["last_instrument"]
        if type(values["last_accepted"]) is not bool:
            raise ValueError("last_accepted must be boolean")
        result.last_accepted = values["last_accepted"]
        result.current_session = values["current_session"]
        if result.current_session is not None:
            result.current_session = _date_text(
                result.current_session, "signal current session"
            )
        if type(values["session_blocked"]) is not bool:
            raise ValueError("session_blocked must be boolean")
        result.session_blocked = values["session_blocked"]
        result.block_reason = values["block_reason"]
        if result.block_reason is not None and (
            not isinstance(result.block_reason, str) or not result.block_reason
        ):
            raise ValueError("signal block reason must be null or a nonempty string")
        if not isinstance(values["seen"], dict) or not isinstance(values["seen_order"], list):
            raise ValueError("invalid duplicate-bar cache containers")
        result._seen = dict(values["seen"])
        result._seen_order = deque(values["seen_order"])
        if not isinstance(values["emitted_event_ids"], list):
            raise ValueError("emitted-event cache must be a list")
        result.emitted_event_ids = set(values["emitted_event_ids"])
        result.last_status = values["last_status"]
        if (
            len(result._seen_order) != len(set(result._seen_order))
            or set(result._seen_order) != set(result._seen)
            or len(result._seen_order) > result.config.recent_bar_cache
            or not all(isinstance(key, str) and isinstance(value, str)
                       for key, value in result._seen.items())
        ):
            raise ValueError("invalid duplicate-bar cache in restored state")
        if not all(isinstance(value, str) and value for value in result.emitted_event_ids):
            raise ValueError("invalid emitted-event cache in restored state")
        if result.session_blocked and not result.block_reason:
            raise ValueError("blocked signal state needs a reason")
        if not result.session_blocked and result.block_reason is not None:
            raise ValueError("unblocked signal state cannot retain a block reason")
        if result.last_instrument is not None and not isinstance(result.last_instrument, str):
            raise ValueError("last instrument must be a string")
        if not isinstance(result.last_status, str):
            raise ValueError("last signal status must be a string")
        if result.last_timestamp is None:
            if (
                result.last_instrument is not None or result.current_session is not None
                or result._seen or result.rth.calendar_date is not None
            ):
                raise ValueError("empty signal state contains last-bar metadata")
        else:
            if not result.last_instrument:
                raise ValueError("last signal instrument is required")
            if result.current_session != _futures_session(result.last_timestamp):
                raise ValueError("signal session differs from last bar")
            expected_calendar = result.last_timestamp.astimezone(NEW_YORK).date().isoformat()
            if result.rth.calendar_date != expected_calendar:
                raise ValueError("RTH calendar differs from last bar")
            last_key = result.last_timestamp.isoformat()
            if not result._seen_order or result._seen_order[-1] != last_key:
                raise ValueError("duplicate cache does not end at the last bar")
        if result.pending_cash is not None:
            pending = result.pending_cash
            if (
                result.last_timestamp is None
                or pending["source_available_at"] > result.last_timestamp + timedelta(minutes=1)
                or pending["instrument_id"] != result.last_instrument
                or _futures_session(pending["signal_bar_open"]) != result.current_session
            ):
                raise ValueError("pending cash signal disagrees with feed state")
        if result.five.pending:
            if (
                result.last_timestamp != result.five.pending[-1]["timestamp"]
                or result.last_instrument != result.five.pending[-1]["instrument_id"]
                or not result.last_accepted
            ):
                raise ValueError("pending five-minute rows disagree with last bar")
        if result.minute.ema8.count > 0 and not result.last_accepted:
            raise ValueError("rejected last bar requires reset minute features")
        return result
