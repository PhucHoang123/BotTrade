from __future__ import annotations

from datetime import datetime, timedelta, timezone
import copy
import json
import tempfile
import unittest

from paper_trading import (
    BALANCED_CLUSTER_BRAKE_V1,
    CompletedBar,
    EntryIntent,
    KernelConfig,
    MiddleSignalEngine,
    PrecisionFrontierKernel,
    SignalCandidate,
    SignalEngineConfig,
    planned_trend_loss,
    size_candidate,
)
from paper_trading.safeguards import CASH_SLEEVE, TREND_SLEEVE
from paper_trading.signals import _RthTracker


UTC = timezone.utc


def stamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)


def minute_bar(
    when: datetime,
    *,
    opening: float = 100.0,
    high: float = 101.0,
    low: float = 99.0,
    close: float = 100.5,
    volume: int = 100,
    instrument: str = "MNQ 03-26",
    lag_seconds: float = 0.0,
    eligible: bool = True,
) -> CompletedBar:
    return CompletedBar(
        timestamp=when, open=opening, high=high, low=low, close=close,
        volume=volume, instrument_id=instrument,
        received_at=when + timedelta(minutes=1, seconds=lag_seconds),
        eligible=eligible,
    )


def candidate(when: datetime, *, suffix: str = "1") -> SignalCandidate:
    return SignalCandidate(
        event_id=f"test-{suffix}", sleeve=TREND_SLEEVE, side=1,
        instrument_id="MNQ 03-26", signal_bar_open=when - timedelta(minutes=1),
        decision_available_at=when, execute_at=when, structural_stop=95.0,
        target_r=1.0, maximum_hold_minutes=10, timed_exit_at=None,
        metadata={"signal_close": 100.0},
    )


class FrozenSizingTests(unittest.TestCase):
    def test_planned_loss_matches_research_formula_and_half_dollar_rounding(self):
        self.assertEqual(planned_trend_loss(100.0, 90.0, 1), 22.0)
        self.assertEqual(planned_trend_loss(100.0, 110.0, -1), 22.0)

    def test_balanced_budget_and_cluster_caps(self):
        base = dict(
            policy=BALANCED_CLUSTER_BRAKE_V1, sleeve=TREND_SLEEVE,
            cash=25_000.0, floor=24_000.0, session_start_cash=25_000.0,
            session_paused=False, planned_loss_per_contract=30.0,
        )
        fresh = size_candidate(loss_streak=0, **base)
        self.assertEqual(fresh.risk_budget, 200.0)
        self.assertEqual(fresh.quantity, 5)
        self.assertEqual(size_candidate(loss_streak=1, **base).quantity, 3)
        self.assertEqual(size_candidate(loss_streak=2, **base).quantity, 1)
        paused = size_candidate(loss_streak=3, **base)
        self.assertEqual((paused.quantity, paused.decision, paused.cluster_cap),
                         (0, "cluster_pause", 0))

    def test_cash_is_one_contract_and_requires_full_room(self):
        decision = size_candidate(
            BALANCED_CLUSTER_BRAKE_V1, sleeve=CASH_SLEEVE,
            cash=25_000.0, floor=24_000.0, session_start_cash=25_000.0,
            loss_streak=0, session_paused=False, planned_loss_per_contract=None,
        )
        self.assertEqual((decision.quantity, decision.decision), (1, "filled"))
        no_room = size_candidate(
            BALANCED_CLUSTER_BRAKE_V1, sleeve=CASH_SLEEVE,
            cash=24_449.0, floor=24_000.0, session_start_cash=24_500.0,
            loss_streak=0, session_paused=False, planned_loss_per_contract=None,
        )
        self.assertEqual((no_room.quantity, no_room.decision), (0, "cash_minimum_room"))

    def test_reserve_and_daily_room_fail_closed(self):
        protected = size_candidate(
            BALANCED_CLUSTER_BRAKE_V1, sleeve=TREND_SLEEVE,
            cash=24_200.0, floor=24_000.0, session_start_cash=25_000.0,
            loss_streak=0, session_paused=False, planned_loss_per_contract=20.0,
        )
        self.assertTrue(protected.terminal)
        self.assertEqual(protected.decision, "protected_halt")
        daily = size_candidate(
            BALANCED_CLUSTER_BRAKE_V1, sleeve=TREND_SLEEVE,
            cash=24_750.0, floor=24_000.0, session_start_cash=25_000.0,
            loss_streak=0, session_paused=False, planned_loss_per_contract=20.0,
        )
        self.assertEqual(daily.decision, "daily_pause")


class SignalTests(unittest.TestCase):
    def test_exact_middle_trend_formula_and_structural_stop(self):
        engine = MiddleSignalEngine()
        decision = stamp("2026-01-05T15:00:00Z")  # 10:00 New York
        engine.five.latest = {
            "available_at": decision, "instrument_id": "MNQ 03-26",
            "eligible": True, "close": 110.0, "ema20": 108.0,
            "ema50": 100.0, "ema20_lag3": 105.0, "atr14": 5.0,
        }
        bar = minute_bar(
            decision - timedelta(minutes=1), opening=100.0, high=104.0,
            low=99.0, close=103.0, volume=200,
        )
        values = {
            "atr14": 10.0, "ema8": 102.0, "ema20": 101.0,
            "volume_median30": 100.0, "vwap": 101.0,
            "prior_high": 102.0, "prior_low": 98.0,
            "atr_median240": 8.0, "pullback_low4": 95.0,
            "pullback_high4": 105.0, "touch_long": True,
            "touch_short": False,
        }
        result = engine._trend_candidate(bar, values)
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual((result.sleeve, result.side, result.execute_at),
                         (TREND_SLEEVE, 1, decision))
        self.assertAlmostEqual(result.structural_stop, 94.75)
        self.assertEqual(result.target_r, 1.0)
        self.assertEqual(result.maximum_hold_minutes, 10)

    def test_base_raw_signal_below_one_volume_still_starts_cooldown(self):
        engine = MiddleSignalEngine()
        decision = stamp("2026-01-05T15:00:00Z")
        engine.five.latest = {
            "available_at": decision, "instrument_id": "MNQ 03-26",
            "eligible": True, "close": 110.0, "ema20": 108.0,
            "ema50": 100.0, "ema20_lag3": 105.0, "atr14": 5.0,
        }
        values = {
            "atr14": 10.0, "ema8": 102.0, "ema20": 101.0,
            "volume_median30": 100.0, "vwap": 101.0,
            "prior_high": 102.0, "prior_low": 98.0,
            "atr_median240": 8.0, "pullback_low4": 95.0,
            "pullback_high4": 105.0, "touch_long": True,
            "touch_short": False,
        }
        low_volume = minute_bar(
            decision - timedelta(minutes=1), opening=100.0, high=104.0,
            low=99.0, close=103.0, volume=80,
        )
        self.assertIsNone(engine._trend_candidate(low_volume, values))
        engine.five.latest["available_at"] = decision + timedelta(minutes=1)
        higher_volume = minute_bar(
            decision, opening=100.0, high=104.0, low=99.0,
            close=103.0, volume=200,
        )
        self.assertIsNone(engine._trend_candidate(higher_volume, values))

    def test_cash_signal_uses_prior_complete_rth_and_opening_direction(self):
        tracker = _RthTracker()
        prior_start = stamp("2026-01-05T14:30:00Z")
        for offset in range(390):
            when = prior_start + timedelta(minutes=offset)
            tracker.update(minute_bar(
                when, opening=99.5, high=100.5, low=99.0,
                close=100.0, volume=10,
            ), accepted=True)
        self.assertTrue(tracker.last_observed["complete"])
        opening_start = stamp("2026-01-06T14:30:00Z")
        pending = None
        for offset in range(30):
            when = opening_start + timedelta(minutes=offset)
            pending = tracker.update(minute_bar(
                when, opening=100.0 + offset * 0.05,
                high=101.5 + offset * 0.05, low=99.75 + offset * 0.05,
                close=101.0 + offset * 0.05, volume=10,
            ), accepted=True)
        self.assertIsNotNone(pending)
        engine = MiddleSignalEngine()
        engine.pending_cash = pending
        fill_boundary_bar = minute_bar(
            stamp("2026-01-06T20:29:00Z"), opening=103.0,
            high=103.5, low=102.5, close=103.0,
        )
        result = engine._cash_candidate(fill_boundary_bar)
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual((result.side, result.execute_at),
                         (1, stamp("2026-01-06T20:30:00Z")))
        self.assertEqual(result.timed_exit_at, stamp("2026-01-06T21:00:00Z"))
        self.assertIsNone(result.target_r)


class FeedSafetyAndPersistenceTests(unittest.TestCase):
    def test_stale_missing_duplicate_and_roll_are_fail_closed(self):
        start = stamp("2026-01-05T14:30:00Z")

        stale_engine = MiddleSignalEngine(SignalEngineConfig(max_delivery_lag_seconds=1))
        stale_engine.on_bar(minute_bar(start, lag_seconds=2))
        self.assertTrue(stale_engine.session_blocked)
        self.assertEqual(stale_engine.block_reason, "stale_bar")

        gap_engine = MiddleSignalEngine()
        gap_engine.on_bar(minute_bar(start))
        gap_engine.on_bar(minute_bar(start + timedelta(minutes=2)))
        self.assertTrue(gap_engine.session_blocked)
        self.assertEqual(gap_engine.block_reason, "unexplained_gap")

        duplicate_engine = MiddleSignalEngine()
        first = minute_bar(start)
        duplicate_engine.on_bar(first)
        self.assertEqual(duplicate_engine.on_bar(first), [])
        self.assertEqual(duplicate_engine.last_status, "duplicate_ignored")
        conflicting = minute_bar(start, high=102.0, close=101.0)
        self.assertEqual(duplicate_engine.on_bar(conflicting), [])
        self.assertEqual(duplicate_engine.block_reason, "conflicting_duplicate")

        roll_engine = MiddleSignalEngine()
        roll_engine.on_bar(minute_bar(start, instrument="MNQ 03-26"))
        self.assertEqual(roll_engine.on_bar(minute_bar(
            start + timedelta(minutes=1), instrument="MNQ 06-26"
        )), [])
        self.assertEqual(roll_engine.minute.previous_close, 100.5)
        self.assertIsNone(roll_engine.five.latest)

    def test_signal_state_round_trip_is_deterministic(self):
        engine = MiddleSignalEngine()
        start = stamp("2026-01-05T08:00:00Z")
        for offset in range(310):
            price = 100.0 + 0.02 * offset
            engine.on_bar(minute_bar(
                start + timedelta(minutes=offset), opening=price,
                high=price + 0.5, low=price - 0.25,
                close=price + 0.25, volume=100,
            ))
        restored = MiddleSignalEngine.from_state(
            json.loads(json.dumps(engine.to_state()))
        )
        for offset in range(310, 330):
            price = 100.0 + 0.02 * offset
            bar = minute_bar(
                start + timedelta(minutes=offset), opening=price,
                high=price + 0.5, low=price - 0.25,
                close=price + 0.25, volume=100,
            )
            self.assertEqual(
                [item.to_dict() for item in engine.on_bar(bar)],
                [item.to_dict() for item in restored.on_bar(bar)],
            )
        self.assertEqual(engine.to_state(), restored.to_state())


class KernelLifecycleTests(unittest.TestCase):
    class StubSignals:
        def __init__(self, batches):
            self.batches = list(batches)
            self.last_timestamp = None
            self.last_accepted = False

        def on_bar(self, bar):
            self.last_timestamp = bar.timestamp
            self.last_accepted = True
            return self.batches.pop(0) if self.batches else []

    def test_default_is_shadow_only_and_does_not_stall_waiting_for_fill(self):
        kernel = PrecisionFrontierKernel()
        first_time = stamp("2026-01-05T15:00:00Z")
        second_time = first_time + timedelta(minutes=1)
        kernel.signals = self.StubSignals([
            [candidate(first_time, suffix="a")],
            [candidate(second_time, suffix="b")],
        ])
        first = kernel.on_bar(minute_bar(first_time - timedelta(minutes=1)))
        second = kernel.on_bar(minute_bar(second_time - timedelta(minutes=1)))
        self.assertEqual((len(first), len(second)), (1, 1))
        self.assertEqual(first[0].mode, "shadow")
        self.assertIsNone(kernel.account.pending_intent)
        self.assertIsNone(kernel.account.open_position)

    def test_paper_fill_exit_lock_and_full_fill_requirement(self):
        kernel = PrecisionFrontierKernel(KernelConfig(mode="paper"))
        first_time = stamp("2026-01-05T15:00:00Z")
        kernel.signals = self.StubSignals([[candidate(first_time)]])
        intent = kernel.on_bar(minute_bar(first_time - timedelta(minutes=1)))[0]
        with self.assertRaisesRegex(ValueError, "partial fills"):
            kernel.record_fill(
                event_id=intent.event_id, execution_id="fill-partial", quantity=1,
                fill_price=100.25, fill_time=first_time,
            )
        self.assertEqual(kernel.account.status, "execution_halt")

        kernel = PrecisionFrontierKernel(KernelConfig(mode="paper"))
        kernel.signals = self.StubSignals([[candidate(first_time)]])
        intent = kernel.on_bar(minute_bar(first_time - timedelta(minutes=1)))[0]
        self.assertTrue(kernel.record_fill(
            event_id=intent.event_id, execution_id="fill-1", quantity=intent.quantity,
            fill_price=100.25, fill_time=first_time,
        ))
        self.assertFalse(kernel.record_fill(
            event_id=intent.event_id, execution_id="fill-1", quantity=intent.quantity,
            fill_price=100.25, fill_time=first_time,
        ))
        exit_time = first_time + timedelta(minutes=2)
        self.assertTrue(kernel.record_exit(
            event_id=intent.event_id, execution_id="exit-1",
            realized_net_pnl=-20.0, exit_time=exit_time,
        ))
        self.assertEqual(kernel.account.loss_streak, 1)
        self.assertEqual(kernel.account.locked_until, exit_time + timedelta(minutes=5))

        before_lock = exit_time + timedelta(minutes=4)
        at_lock = exit_time + timedelta(minutes=5)
        kernel.signals = self.StubSignals([
            [candidate(before_lock, suffix="before")],
            [candidate(at_lock, suffix="at")],
        ])
        self.assertEqual(kernel.on_bar(minute_bar(
            before_lock - timedelta(minutes=1)
        )), [])
        allowed = kernel.on_bar(minute_bar(at_lock - timedelta(minutes=1)))
        self.assertEqual(len(allowed), 1)
        self.assertLessEqual(allowed[0].quantity, 3)

    def test_missing_paper_acknowledgement_halts_instead_of_stalling(self):
        config = KernelConfig(mode="paper", entry_ack_timeout_seconds=10)
        kernel = PrecisionFrontierKernel(config)
        execution = stamp("2026-01-05T15:00:00Z")
        kernel.signals = self.StubSignals([[candidate(execution)], []])
        self.assertEqual(len(kernel.on_bar(minute_bar(
            execution - timedelta(minutes=1)
        ))), 1)
        later = minute_bar(
            execution, lag_seconds=11,
        )
        self.assertEqual(kernel.on_bar(later), [])
        self.assertEqual(kernel.account.status, "execution_halt")
        self.assertEqual(kernel.last_decision["decision"], "missing_entry_acknowledgement")

    def test_pending_can_expire_without_a_market_bar(self):
        config = KernelConfig(mode="paper", entry_ack_timeout_seconds=10)
        kernel = PrecisionFrontierKernel(config)
        execution = stamp("2026-01-05T15:00:00Z")
        kernel.signals = self.StubSignals([[candidate(execution)]])
        kernel.on_bar(minute_bar(execution - timedelta(minutes=1)))
        intent = kernel.account.pending_intent
        self.assertIsNotNone(intent)
        self.assertFalse(kernel.expire_pending(
            now=execution + timedelta(seconds=10)
        ))
        self.assertTrue(kernel.expire_pending(
            now=execution + timedelta(seconds=11)
        ))
        self.assertEqual(kernel.account.status, "execution_halt")
        self.assertIs(kernel.account.pending_intent, intent)

    def test_rejected_feed_events_do_not_move_account_session(self):
        kernel = PrecisionFrontierKernel()
        first = minute_bar(stamp("2026-01-05T14:30:00Z"))
        kernel.on_bar(first)
        original_session = kernel.account.current_session
        original_session_cash = kernel.account.session_start_cash

        stale = minute_bar(
            stamp("2026-01-06T14:30:00Z"), lag_seconds=300
        )
        kernel.on_bar(stale)
        self.assertEqual(kernel.account.current_session, original_session)
        self.assertEqual(kernel.account.session_start_cash, original_session_cash)

        floor = kernel.account.floor
        kernel.on_bar(first)
        self.assertEqual(kernel.account.current_session, original_session)
        self.assertEqual(kernel.account.floor, floor)

    def test_eod_floor_trails_only_when_futures_session_changes(self):
        kernel = PrecisionFrontierKernel()
        first = minute_bar(stamp("2026-01-05T23:00:00Z"))
        kernel.on_bar(first)
        kernel.account.cash = 25_500.0
        same_session = minute_bar(stamp("2026-01-06T22:59:00Z"))
        kernel.on_bar(same_session)
        self.assertEqual(kernel.account.floor, 24_000.0)
        next_session = minute_bar(stamp("2026-01-06T23:00:00Z"))
        kernel.on_bar(next_session)
        self.assertEqual(kernel.account.floor, 24_500.0)
        self.assertEqual(kernel.account.session_start_cash, 25_500.0)

    def test_state_file_round_trip_and_corruption_rejected(self):
        kernel = PrecisionFrontierKernel()
        kernel.on_bar(minute_bar(stamp("2026-01-05T14:30:00Z")))
        with tempfile.TemporaryDirectory() as folder:
            path = kernel.save_state(f"{folder}/kernel.json")
            restored = PrecisionFrontierKernel.load_state(path)
            self.assertEqual(restored.to_state(), kernel.to_state())
            damaged = copy.deepcopy(kernel.to_state())
            damaged["account"]["cash"] = 23_900.0
            damaged_path = f"{folder}/damaged.json"
            with open(damaged_path, "w", encoding="utf-8") as target:
                json.dump(damaged, target)
            with self.assertRaisesRegex(ValueError, "active status contradicts"):
                PrecisionFrontierKernel.load_state(damaged_path)
            with open(damaged_path, "w", encoding="utf-8") as target:
                target.write("not json")
            with self.assertRaisesRegex(ValueError, "unable to load"):
                PrecisionFrontierKernel.load_state(damaged_path)

    def test_restored_kernel_rejects_cross_state_session_and_execution_mismatch(self):
        kernel = PrecisionFrontierKernel(KernelConfig(mode="paper"))
        when = stamp("2026-01-05T14:30:00Z")
        kernel.on_bar(minute_bar(when))

        mismatched_session = copy.deepcopy(kernel.to_state())
        mismatched_session["account"]["current_session"] = "2026-01-07"
        with self.assertRaisesRegex(ValueError, "sessions disagree"):
            PrecisionFrontierKernel.from_state(mismatched_session)

        event_id = "restored-test-event"
        intent = EntryIntent(
            event_id=event_id, strategy_id="precision_frontier_middle_v1",
            policy_id=BALANCED_CLUSTER_BRAKE_V1.name, mode="paper",
            sleeve=TREND_SLEEVE, instrument_id="MNQ 06-26", side=1,
            quantity=1, order_type="MARKET", execute_at=when + timedelta(minutes=1),
            signal_bar_open=when, decision_available_at=when + timedelta(minutes=1),
            structural_stop=95.0, target_r=1.0, maximum_hold_minutes=10,
            timed_exit_at=None, planned_loss_per_contract=12.0,
            risk_budget=200.0, account_cash=25_000.0, active_floor=24_000.0,
        )
        kernel.account.pending_intent = intent
        kernel.signals.emitted_event_ids.add(event_id)
        mismatched_instrument = kernel.to_state()
        with self.assertRaisesRegex(ValueError, "instrument disagrees"):
            PrecisionFrontierKernel.from_state(mismatched_instrument)

    def test_malformed_adapter_callbacks_always_halt_and_preserve_exposure(self):
        execution = stamp("2026-01-05T15:00:00Z")

        fill_kernel = PrecisionFrontierKernel(KernelConfig(mode="paper"))
        fill_kernel.signals = self.StubSignals([[candidate(execution, suffix="bad-fill")]])
        fill_intent = fill_kernel.on_bar(minute_bar(
            execution - timedelta(minutes=1)
        ))[0]
        with self.assertRaises((TypeError, ValueError)):
            fill_kernel.record_fill(
                event_id=fill_intent.event_id, execution_id="bad-fill",
                quantity=fill_intent.quantity, fill_price="bad", fill_time=execution,
            )
        self.assertEqual(fill_kernel.account.status, "execution_halt")
        self.assertIs(fill_kernel.account.pending_intent, fill_intent)

        reject_kernel = PrecisionFrontierKernel(KernelConfig(mode="paper"))
        reject_kernel.signals = self.StubSignals([[candidate(execution, suffix="bad-reject")]])
        reject_intent = reject_kernel.on_bar(minute_bar(
            execution - timedelta(minutes=1)
        ))[0]
        with self.assertRaises((AttributeError, TypeError, ValueError)):
            reject_kernel.record_rejection(
                event_id=reject_intent.event_id, execution_id="bad-reject",
                reason=None, rejected_at=execution,
            )
        self.assertEqual(reject_kernel.account.status, "execution_halt")
        self.assertIs(reject_kernel.account.pending_intent, reject_intent)

        exit_kernel = PrecisionFrontierKernel(KernelConfig(mode="paper"))
        exit_kernel.signals = self.StubSignals([[candidate(execution, suffix="bad-exit")]])
        exit_intent = exit_kernel.on_bar(minute_bar(
            execution - timedelta(minutes=1)
        ))[0]
        exit_kernel.record_fill(
            event_id=exit_intent.event_id, execution_id="good-fill",
            quantity=exit_intent.quantity, fill_price=100.25, fill_time=execution,
        )
        open_position = exit_kernel.account.open_position
        cash = exit_kernel.account.cash
        with self.assertRaises((TypeError, ValueError)):
            exit_kernel.record_exit(
                event_id=exit_intent.event_id, execution_id="bad-exit",
                realized_net_pnl="bad", exit_time=execution + timedelta(minutes=1),
            )
        self.assertEqual(exit_kernel.account.status, "execution_halt")
        self.assertIs(exit_kernel.account.open_position, open_position)
        self.assertEqual(exit_kernel.account.cash, cash)


class ModelValidationTests(unittest.TestCase):
    def test_completed_bar_rejects_future_and_invalid_prices(self):
        when = stamp("2026-01-05T14:30:00Z")
        with self.assertRaisesRegex(ValueError, "before its bar end"):
            CompletedBar(
                timestamp=when, open=100, high=101, low=99, close=100,
                volume=1, instrument_id="MNQ", received_at=when,
            )
        with self.assertRaisesRegex(ValueError, "invalid OHLC"):
            minute_bar(when, opening=100, high=99, low=98, close=100)

    def test_live_mode_and_modified_frozen_policy_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "live mode"):
            KernelConfig(mode="live")
        values = BALANCED_CLUSTER_BRAKE_V1.__dict__.copy()
        values["reserve"] = 199.0
        from paper_trading.safeguards import SafeguardPolicy
        with self.assertRaisesRegex(ValueError, "differ"):
            SafeguardPolicy(**values)


if __name__ == "__main__":
    unittest.main()
