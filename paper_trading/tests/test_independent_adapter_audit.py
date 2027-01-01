"""Independent safety/conformance audit for the paper-trading adapters.

Expected boundaries come directly from the frozen research contract rather
than importing its replay implementation. NinjaScript checks are static because
NinjaTrader assemblies are unavailable in the project test environment.
"""
from __future__ import annotations

import copy
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
import unittest
from zoneinfo import ZoneInfo


PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from paper_trading import (  # noqa: E402
    BALANCED_CLUSTER_BRAKE_V1,
    CompletedBar,
    KernelConfig,
    PrecisionFrontierKernel,
    SignalCandidate,
    planned_trend_loss,
    size_candidate,
)
from paper_trading.replay_parity import run_parity  # noqa: E402
from paper_trading.safeguards import CASH_SLEEVE, TREND_SLEEVE  # noqa: E402
from paper_trading.signals import (  # noqa: E402
    MiddleSignalEngine,
    SignalEngineConfig,
    _allowed_and_bucket,
    _known_closed_gap,
)


UTC = timezone.utc
NEW_YORK = ZoneInfo("America/New_York")
NATIVE_SOURCE = PROJECT / "ninjatrader" / "LucidProPrecisionFrontierPaper.cs"
CACHED_MINUTES = (
    PROJECT / "data" / "databento" / "MNQ_mtf_20211014_20261014"
    / "ohlcv-1m" / "candles.csv"
)


def utc(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)


def bar(
    when: datetime,
    *,
    instrument: str = "MNQ 03-26",
    lag_seconds: float = 0.0,
    eligible: bool = True,
) -> CompletedBar:
    return CompletedBar(
        timestamp=when,
        open=100.0,
        high=101.0,
        low=99.0,
        close=100.5,
        volume=100,
        instrument_id=instrument,
        received_at=when + timedelta(minutes=1, seconds=lag_seconds),
        eligible=eligible,
    )


def candidate(when: datetime, suffix: str = "audit") -> SignalCandidate:
    return SignalCandidate(
        event_id=f"audit-{suffix}",
        sleeve=TREND_SLEEVE,
        side=1,
        instrument_id="MNQ 03-26",
        signal_bar_open=when - timedelta(minutes=1),
        decision_available_at=when,
        execute_at=when,
        structural_stop=95.0,
        target_r=1.0,
        maximum_hold_minutes=10,
        timed_exit_at=None,
        metadata={"signal_close": 100.0},
    )


class _StubSignals:
    def __init__(self, batches: list[list[SignalCandidate]]) -> None:
        self.batches = list(batches)
        self.last_timestamp: datetime | None = None
        self.last_accepted = False

    def on_bar(self, completed: CompletedBar) -> list[SignalCandidate]:
        self.last_timestamp = completed.timestamp
        self.last_accepted = True
        return self.batches.pop(0) if self.batches else []


class FrozenSizingBoundaryAudit(unittest.TestCase):
    def trend(self, planned: float, *, loss_streak: int = 0):
        return size_candidate(
            BALANCED_CLUSTER_BRAKE_V1,
            sleeve=TREND_SLEEVE,
            cash=25_000.0,
            floor=24_000.0,
            session_start_cash=25_000.0,
            loss_streak=loss_streak,
            session_paused=False,
            planned_loss_per_contract=planned,
        )

    def test_exact_fresh_account_quantity_boundaries(self):
        expected = {
            40.0: 5,
            40.5: 4,
            50.0: 4,
            66.5: 3,
            100.0: 2,
            200.0: 1,
            200.5: 0,
        }
        for planned, quantity in expected.items():
            with self.subTest(planned_loss=planned):
                decision = self.trend(planned)
                self.assertEqual(decision.risk_budget, 200.0)
                self.assertEqual(decision.quantity, quantity)

    def test_cluster_reserve_daily_and_cash_edges(self):
        self.assertEqual(self.trend(1.0, loss_streak=1).quantity, 3)
        self.assertEqual(self.trend(1.0, loss_streak=2).quantity, 1)
        self.assertEqual(self.trend(1.0, loss_streak=3).decision, "cluster_pause")

        protected = size_candidate(
            BALANCED_CLUSTER_BRAKE_V1,
            sleeve=TREND_SLEEVE,
            cash=24_200.0,
            floor=24_000.0,
            session_start_cash=25_000.0,
            loss_streak=0,
            session_paused=False,
            planned_loss_per_contract=1.0,
        )
        self.assertEqual((protected.quantity, protected.decision, protected.terminal),
                         (0, "protected_halt", True))

        daily = size_candidate(
            BALANCED_CLUSTER_BRAKE_V1,
            sleeve=TREND_SLEEVE,
            cash=24_750.0,
            floor=24_000.0,
            session_start_cash=25_000.0,
            loss_streak=0,
            session_paused=False,
            planned_loss_per_contract=1.0,
        )
        self.assertEqual((daily.quantity, daily.decision), (0, "daily_pause"))

        cash_at_boundary = size_candidate(
            BALANCED_CLUSTER_BRAKE_V1,
            sleeve=CASH_SLEEVE,
            cash=25_000.0,
            floor=24_550.0,
            session_start_cash=25_000.0,
            loss_streak=0,
            session_paused=False,
            planned_loss_per_contract=None,
        )
        cash_below_boundary = size_candidate(
            BALANCED_CLUSTER_BRAKE_V1,
            sleeve=CASH_SLEEVE,
            cash=25_000.0,
            floor=24_550.01,
            session_start_cash=25_000.0,
            loss_streak=0,
            session_paused=False,
            planned_loss_per_contract=None,
        )
        self.assertEqual(cash_at_boundary.quantity, 1)
        self.assertEqual(
            (cash_below_boundary.quantity, cash_below_boundary.decision),
            (0, "cash_minimum_room"),
        )

    def test_planned_loss_uses_raw_structure_and_half_dollar_ceiling(self):
        self.assertEqual(planned_trend_loss(100.0, 99.0, 1), 4.0)
        self.assertEqual(planned_trend_loss(100.0, 101.0, -1), 4.0)
        self.assertEqual(planned_trend_loss(100.0, 98.99, 1), 4.5)


class KernelLifecycleAudit(unittest.TestCase):
    def pending_kernel(self) -> tuple[PrecisionFrontierKernel, SignalCandidate, object]:
        execution = utc("2026-01-05T15:00:00Z")
        signal = candidate(execution)
        kernel = PrecisionFrontierKernel(KernelConfig(mode="paper"))
        kernel.signals = _StubSignals([[signal]])
        intent = kernel.on_bar(bar(execution - timedelta(minutes=1)))[0]
        return kernel, signal, intent

    def test_shadow_default_never_reserves_execution_state(self):
        execution = utc("2026-01-05T15:00:00Z")
        kernel = PrecisionFrontierKernel()
        kernel.signals = _StubSignals([[candidate(execution)]])
        intents = kernel.on_bar(bar(execution - timedelta(minutes=1)))
        self.assertEqual(len(intents), 1)
        self.assertEqual(intents[0].mode, "shadow")
        self.assertIsNone(kernel.account.pending_intent)
        self.assertIsNone(kernel.account.open_position)

    def test_paper_callbacks_are_idempotent_and_conflicts_halt(self):
        execution = utc("2026-01-05T15:00:00Z")
        kernel = PrecisionFrontierKernel(KernelConfig(mode="paper"))
        kernel.signals = _StubSignals([[candidate(execution)]])
        intent = kernel.on_bar(bar(execution - timedelta(minutes=1)))[0]
        kwargs = dict(
            event_id=intent.event_id,
            execution_id="audit-fill-1",
            quantity=intent.quantity,
            fill_price=100.25,
            fill_time=execution,
        )
        self.assertTrue(kernel.record_fill(**kwargs))
        self.assertFalse(kernel.record_fill(**kwargs))
        conflicting = dict(kwargs)
        conflicting["fill_price"] = 100.50
        with self.assertRaisesRegex(ValueError, "reused with different data"):
            kernel.record_fill(**conflicting)
        self.assertEqual(kernel.account.status, "execution_halt")

    def test_every_malformed_callback_halts_before_leaving_active_state(self):
        execution = utc("2026-01-05T15:00:00Z")
        bad_fills = (
            {"execution_id": "bad-price", "fill_price": "invalid"},
            {"execution_id": "bad-time", "fill_time": datetime(2026, 1, 5, 15, 0)},
            {"execution_id": "", "fill_price": 100.25},
        )
        for override in bad_fills:
            with self.subTest(override=override):
                kernel, signal, intent = self.pending_kernel()
                callback = {
                    "event_id": signal.event_id,
                    "execution_id": "audit-fill",
                    "quantity": intent.quantity,
                    "fill_price": 100.25,
                    "fill_time": execution,
                    **override,
                }
                with self.assertRaises((TypeError, ValueError)):
                    kernel.record_fill(**callback)
                self.assertEqual(kernel.account.status, "execution_halt")
                self.assertIs(kernel.account.pending_intent, intent)
                self.assertIsNone(kernel.account.open_position)

        rejected, signal, intent = self.pending_kernel()
        with self.assertRaises((AttributeError, TypeError, ValueError)):
            rejected.record_rejection(
                event_id=signal.event_id,
                execution_id="bad-rejection",
                reason=None,
                rejected_at=execution,
            )
        self.assertEqual(rejected.account.status, "execution_halt")
        self.assertIs(rejected.account.pending_intent, intent)

        exited, signal, intent = self.pending_kernel()
        exited.record_fill(
            event_id=signal.event_id,
            execution_id="good-fill",
            quantity=intent.quantity,
            fill_price=100.25,
            fill_time=execution,
        )
        starting_cash = exited.account.cash
        with self.assertRaises((TypeError, ValueError)):
            exited.record_exit(
                event_id=signal.event_id,
                execution_id="bad-exit",
                realized_net_pnl=None,
                exit_time=execution + timedelta(minutes=1),
            )
        self.assertEqual(exited.account.status, "execution_halt")
        self.assertEqual(exited.account.cash, starting_cash)
        self.assertIsNotNone(exited.account.open_position)

    def test_restart_rejects_cross_component_session_and_instrument_mixes(self):
        first = utc("2026-01-05T15:00:00Z")
        kernel = PrecisionFrontierKernel(KernelConfig(mode="paper"))
        kernel.on_bar(bar(first))
        baseline = kernel.to_state()

        wrong_session = copy.deepcopy(baseline)
        wrong_session["account"]["current_session"] = "2026-01-06"
        with self.assertRaisesRegex(ValueError, "account and signal sessions disagree"):
            PrecisionFrontierKernel.from_state(wrong_session)

        _, signal, intent = self.pending_kernel()
        wrong_instrument = copy.deepcopy(baseline)
        wrong_instrument["account"]["pending_intent"] = intent.to_dict()
        wrong_instrument["account"]["pending_intent"]["instrument_id"] = "MNQ 06-26"
        wrong_instrument["signals"]["emitted_event_ids"].append(signal.event_id)
        with self.assertRaisesRegex(ValueError, "execution instrument disagrees"):
            PrecisionFrontierKernel.from_state(wrong_instrument)

    def test_stale_bar_cannot_roll_account_session(self):
        kernel = PrecisionFrontierKernel(
            KernelConfig(max_delivery_lag_seconds=1.0)
        )
        first = utc("2026-01-05T23:00:00Z")
        kernel.on_bar(bar(first))
        prior_session = kernel.account.current_session
        kernel.account.cash = 25_500.0
        next_session = utc("2026-01-06T23:00:00Z")
        self.assertEqual(kernel.on_bar(bar(next_session, lag_seconds=2.0)), [])
        self.assertEqual(kernel.account.current_session, prior_session)
        self.assertEqual(kernel.account.floor, 24_000.0)


class SessionAndFeedAudit(unittest.TestCase):
    def test_new_york_middle_boundaries_survive_dst(self):
        cases = (
            ("2026-01-05T14:30:00Z", "NY middle"),
            ("2026-01-05T16:29:00Z", "NY middle"),
            ("2026-01-05T16:30:00Z", "NY late"),
            ("2026-07-06T13:30:00Z", "NY middle"),
            ("2026-07-06T15:29:00Z", "NY middle"),
            ("2026-07-06T15:30:00Z", "NY late"),
        )
        for text, expected_bucket in cases:
            with self.subTest(timestamp=text):
                allowed, session, bucket = _allowed_and_bucket(utc(text))
                self.assertTrue(allowed)
                self.assertEqual(session, "NY")
                self.assertEqual(bucket, expected_bucket)

    def test_regular_closures_are_known_but_holiday_early_close_is_not(self):
        self.assertTrue(_known_closed_gap(
            datetime(2026, 1, 5, 17, 0, tzinfo=NEW_YORK),
            datetime(2026, 1, 5, 18, 0, tzinfo=NEW_YORK),
        ))
        self.assertTrue(_known_closed_gap(
            datetime(2026, 1, 9, 17, 0, tzinfo=NEW_YORK),
            datetime(2026, 1, 11, 18, 0, tzinfo=NEW_YORK),
        ))
        self.assertFalse(_known_closed_gap(
            datetime(2026, 5, 25, 13, 0, tzinfo=NEW_YORK),
            datetime(2026, 5, 25, 18, 0, tzinfo=NEW_YORK),
        ))

    def test_stale_gap_duplicate_and_roll_fail_closed_or_reset(self):
        start = utc("2026-01-05T14:30:00Z")
        stale = MiddleSignalEngine(SignalEngineConfig(max_delivery_lag_seconds=1.0))
        stale.on_bar(bar(start, lag_seconds=2.0))
        self.assertEqual(stale.block_reason, "stale_bar")

        gap = MiddleSignalEngine()
        gap.on_bar(bar(start))
        gap.on_bar(bar(start + timedelta(minutes=2)))
        self.assertEqual(gap.block_reason, "unexplained_gap")

        duplicate = MiddleSignalEngine()
        original = bar(start)
        duplicate.on_bar(original)
        self.assertEqual(duplicate.on_bar(original), [])
        self.assertEqual(duplicate.last_status, "duplicate_ignored")

        roll = MiddleSignalEngine()
        roll.on_bar(bar(start, instrument="MNQ 03-26"))
        roll.on_bar(bar(start + timedelta(minutes=1), instrument="MNQ 06-26"))
        self.assertIsNone(roll.five.latest)
        self.assertEqual(roll.minute.previous_close, 100.5)


@unittest.skipUnless(CACHED_MINUTES.exists(), "cached MNQ minute data is unavailable")
class ExtendedCachedParityAudit(unittest.TestCase):
    def test_extended_replay_has_only_eight_documented_fail_closed_omissions(self):
        result = run_parity(
            PROJECT,
            compare_start="2026-03-01T00:00:00+00:00",
            compare_end="2026-10-14T00:00:00+00:00",
        )
        self.assertEqual(result["expected_candidates"], 391, result)
        self.assertEqual(result["actual_candidates"], 383, result)
        self.assertEqual(result["unexpected"], [], result)
        self.assertEqual(len(result["missing"]), 8, result)
        self.assertEqual(
            {row[1][:10] for row in result["missing"]},
            {"2026-03-17", "2026-04-06", "2026-05-26", "2026-07-06"},
        )


@unittest.skipUnless(NATIVE_SOURCE.exists(), "NinjaScript source is unavailable")
class NinjaScriptStaticSafetyAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = NATIVE_SOURCE.read_text(encoding="utf-8-sig")

    @classmethod
    def method_body(cls, signature: str) -> str:
        start = cls.source.index(signature)
        opening = cls.source.index("{", start)
        depth = 0
        for index in range(opening, len(cls.source)):
            char = cls.source[index]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return cls.source[opening:index + 1]
        raise AssertionError(f"unterminated method: {signature}")

    def constant(self, name: str) -> float:
        match = re.search(
            rf"public const (?:double|int) {re.escape(name)} = ([0-9.]+);",
            self.source,
        )
        self.assertIsNotNone(match, name)
        return float(match.group(1))

    def test_native_constants_match_frozen_python_policy(self):
        expected = {
            "StartingBalance": 25_000.0,
            "InitialFloor": 24_000.0,
            "TrailingDistance": 1_000.0,
            "FloorCap": 25_100.0,
            "PassTarget": 26_250.0,
            "Reserve": 200.0,
            "DailyLossLimit": 250.0,
            "EquityFraction": 0.008,
            "UsableFraction": 0.25,
            "CashMinimumRoom": 250.0,
            "PerSideCommission": 0.50,
            "MaximumContracts": 5.0,
            "BaseRawVolumeThreshold": 0.60,
            "FrozenCandidateVolumeThreshold": 1.0,
        }
        self.assertEqual({name: self.constant(name) for name in expected}, expected)
        self.assertIn(
            "public const double RoundTripCommission = 2.0 * PerSideCommission;",
            self.source,
        )

    def test_native_self_tests_sizing_and_rejects_contradictory_restart_state(self):
        parity = self.method_body("public static void AssertParityInvariants()")
        self.assertIn(
            "double[] losses = { 40.0, 40.5, 50.0, 66.5, 100.0, 200.0, 200.5 };",
            parity,
        )
        self.assertIn("int[] expectedQuantities = { 5, 4, 4, 3, 2, 1, 0 };", parity)
        self.assertIn("Loss-cluster cap parity check failed", parity)
        self.assertIn("Cash-sleeve boundary parity check failed", parity)
        self.assertIn("EOD trailing-floor parity check failed", parity)

        validation = self.method_body(
            "private static void ValidateLoadedLedger(PaperLedgerState state)"
        )
        self.assertIn("state.SessionPaused != (state.LossStreak == 3)", validation)
        self.assertIn("Paper ledger re-entry time is not UTC", validation)
        self.assertIn("Paper ledger floor disagrees with highest EOD equity", validation)
        self.assertIn("Paper ledger terminal state contradicts cash and floor", validation)

    def test_native_defaults_and_exact_account_instrument_chart_gates(self):
        defaults = self.method_body("protected override void OnStateChange()")
        self.assertIn("ShadowMode = true;", defaults)
        self.assertIn("EnablePaperOrders = false;", defaults)
        self.assertIn("AllDayTrendEntries = false;", defaults)
        self.assertIn("Calculate = Calculate.OnBarClose;", defaults)
        self.assertIn("IgnoreOverfill = true;", defaults)
        self.assertIn(
            "ConnectionLossHandling = ConnectionLossHandling.KeepRunning;",
            defaults,
        )
        self.assertIn('public const string StandardPaperAccount = "Sim101";', self.source)
        self.assertIn('public const string AllDayPaperAccount = "SimAllDay";', self.source)
        self.assertIn(
            "PrecisionFrontierPaperPolicy.AccountMatchesMode(",
            self.source,
        )
        self.assertIn(
            'String.Equals(Instrument.MasterInstrument.Name, "MNQ", StringComparison.Ordinal)',
            self.source,
        )
        self.assertIn("BarsPeriod.BarsPeriodType != BarsPeriodType.Minute", self.source)
        self.assertIn("BarsPeriod.Value != 1", self.source)

    def test_native_all_day_mode_is_account_session_and_storage_isolated(self):
        parity = self.method_body("public static void AssertParityInvariants()")
        for required in (
            'AccountMatchesMode("Sim101", false)',
            'AccountMatchesMode("SimAllDay", true)',
            'AccountMatchesMode("SimAllDay", false)',
            'AccountMatchesMode("Sim101", true)',
            'AccountMatchesMode("sim101", false)',
            'StateFileName(false, true, false) != "Sim101.paper.state"',
            'StateFileName(false, true, true) != "SimAllDay.paper.state"',
            'EventFileName(false) != "events.csv"',
            'EventFileName(true) != "SimAllDay.events.csv"',
            'InstanceLockFileName(false) != "Sim101.instance.lock"',
            'InstanceLockFileName(true) != "SimAllDay.instance.lock"',
            "All-day entry-window gate failed",
            "Futures-session date gate failed",
        ):
            self.assertIn(required, parity)

        on_bar = self.method_body("protected override void OnBarUpdate()")
        self.assertIn("FuturesSessionDate(barStartEt)", on_bar)
        self.assertIn("IsAllDayTrendEntryTime(barEndEt)", on_bar)
        self.assertIn('"16:55_ET_ALL_DAY_CUTOFF"', on_bar)
        self.assertIn('"16:00_ET_SESSION_CUTOFF"', on_bar)
        self.assertIn("barClock < new TimeSpan(18, 0, 0)", on_bar)

        initialization = self.method_body("private void InitializeRealtimeSafety()")
        identity = initialization.index("AccountMatchesMode(")
        storage_create = initialization.index("Directory.CreateDirectory(storageFolder)")
        ledger_load = initialization.index("ledger = LoadLedger();")
        self.assertLess(identity, storage_create)
        self.assertLess(identity, ledger_load)
        self.assertIn("InstanceLockFileName(", initialization)

        defaults = self.method_body("protected override void OnStateChange()")
        self.assertIn("StateFileName(", defaults)
        self.assertIn("EventFileName(AllDayTrendEntries)", defaults)

    def test_every_native_order_path_has_the_realtime_paper_gate(self):
        entry = self.method_body("private void SubmitPaperEntry(")
        protection = self.method_body("private void SubmitProtectionForEntryExecution(")
        flatten = self.method_body("private void MaybeSubmitPaperMarketExit(")
        for body in (entry, flatten):
            self.assertIn("CanSubmitPaperOrder(", body)
            self.assertIn("SubmitOrderUnmanaged(", body)
        self.assertIn("CanSubmitPaperProtection(", protection)
        self.assertIn("SubmitOrderUnmanaged(", protection)
        gate = self.method_body("private bool CanSubmitPaperOrder(")
        self.assertIn("State == State.Realtime", gate)
        self.assertIn("!ShadowMode", gate)
        self.assertIn("EnablePaperOrders", gate)
        self.assertIn("ConnectionStatus.Connected", gate)
        self.assertIn("emergency || (stableConnectionObserved", gate)
        on_bar = self.method_body("protected override void OnBarUpdate()")
        self.assertNotIn("SubmitOrderUnmanaged(", on_bar)
        self.assertNotIn("TryConfirmStableConnection(", on_bar)
        self.assertIn("|| !stableConnectionObserved || runtimeLocked", on_bar)

    def test_native_rejects_manual_activity_and_reconciles_cash(self):
        self.assertIn("HasAnyAccountExposure()", self.source)
        self.assertIn("Unexpected/manual active order", self.source)
        self.assertIn("Unexpected/manual current-MNQ quantity", self.source)
        self.assertIn("AccountItem.CashValue", self.source)
        self.assertIn("ACCOUNT_CASH_MISMATCH", self.source)
        self.assertIn("ORDER_REJECTED", self.source)
        self.assertIn("Persistent ledger validation failed", self.source)

        account_order = self.method_body(
            "private void HandleAccountOrderObservation(object state)"
        )
        self.assertLess(
            account_order.index("String.Equals(observation.InstrumentFullName"),
            account_order.index("EnterPaperQuarantine("),
        )
        account_position = self.method_body(
            "private void HandleAccountPositionObservation(object state)"
        )
        self.assertLess(
            account_position.index("AccountQuantityMatchesTrackedOrCurrentExecution("),
            account_position.index("EnterPaperQuarantine("),
        )
        periodic = self.method_body(
            "private bool CheckAccountStillDedicated(DateTime nowEt)"
        )
        self.assertIn("IsCurrentInstrument(order.Instrument)", periodic)
        self.assertGreaterEqual(periodic.count("EnterPaperQuarantine("), 2)

        quarantine = self.method_body("private void EnterPaperQuarantine(")
        self.assertIn("quantityQuarantine = true;", quarantine)
        self.assertIn("ownershipCompromised = true;", quarantine)
        self.assertIn("ledger.InPosition = true;", quarantine)
        self.assertIn("CancelKnownBotOrdersForQuarantine();", quarantine)
        self.assertIn("PersistLedger();", quarantine)
        self.assertNotIn("SubmitOrderUnmanaged(", quarantine)
        self.assertNotIn("RequestPaperFlatten(", quarantine)

        quarantine_cancel = self.method_body(
            "private void CancelKnownBotOrdersForQuarantine()"
        )
        self.assertIn("RequestCancelOnce(entryOrder);", quarantine_cancel)
        self.assertIn("RequestCancelOnce(marketExitOrder);", quarantine_cancel)
        self.assertIn("protectiveOrders.ToArray()", quarantine_cancel)
        self.assertIn("expectedOrderNames.Contains", quarantine_cancel)
        self.assertNotIn("SubmitOrderUnmanaged(", quarantine_cancel)
        self.assertNotIn("RequestPaperFlatten(", quarantine_cancel)

        recovery = self.method_body("private void AttemptFailClosedRecovery()")
        quarantine_branch = recovery.index("if (quantityQuarantine)")
        quarantine_cancel_call = recovery.index(
            "CancelKnownBotOrdersForQuarantine();", quarantine_branch
        )
        ownership_branch = recovery.index("else if (ownershipCompromised)")
        self.assertLess(quarantine_branch, quarantine_cancel_call)
        self.assertLess(quarantine_cancel_call, ownership_branch)
        self.assertIn("RequestCancelOnce(entryOrder);", recovery)
        self.assertIn("unrelated account activity preserved existing MNQ protection", recovery)
        ownership_gate = self.method_body("private bool CanMutateOwnedExposure(")
        self.assertIn("ownershipCompromised", ownership_gate)
        self.assertIn("AccountQuantityMatchesTrackedOrCurrentExecution(", ownership_gate)
        self.assertGreaterEqual(ownership_gate.count("EnterPaperQuarantine("), 2)
        self.assertIn("unexpected current-MNQ order requires quarantine", ownership_gate)

    def test_native_defers_cancel_for_reported_fills_and_blocks_orders_in_quarantine(self):
        flatten = self.method_body("private void RequestPaperFlatten(")
        latch = flatten.index("flattenRequested = true;")
        pending = flatten.index("HasAnyUnprocessedReportedFills()")
        cancel = flatten.index("RequestCancelOnce(entryOrder);")
        self.assertLess(latch, pending)
        self.assertLess(pending, cancel)
        self.assertIn("HasExpectedAccountFillAwaitingProcessing()", flatten)

        execution = self.method_body("protected override void OnExecutionUpdate(")
        entry_quarantine = execution.index("if (quantityQuarantine)")
        protection = execution.index("SubmitProtectionForEntryExecution(")
        quarantined_entry = execution[entry_quarantine:protection]
        self.assertIn("CancelKnownBotOrdersForQuarantine();", quarantined_entry)
        self.assertIn("return;", quarantined_entry)
        self.assertNotIn("SubmitOrderUnmanaged(", quarantined_entry)
        self.assertNotIn("RequestPaperFlatten(", quarantined_entry)
        self.assertIn("knownExecutionPositionWindow = true;", execution)
        self.assertIn("knownExecutionSignedBefore = signedBeforeExecution;", execution)
        self.assertIn("knownExecutionSignedAfter = strategySignedQuantity;", execution)
        exposure_delta = execution.index("NewlyOpenedCandidateQuantity(")
        protection_call = execution.index("SubmitProtectionForEntryExecution(")
        self.assertLess(exposure_delta, protection_call)
        self.assertIn("if (newlyOpenedCandidateQuantity > 0)", execution)
        self.assertIn(
            "price, newlyOpenedCandidateQuantity, signedBeforeExecution",
            execution,
        )
        self.assertIn("ENTRY_FILL_NETTED_OPPOSITE_EXPOSURE", execution)

        protection_submit = self.method_body(
            "private void SubmitProtectionForEntryExecution("
        )
        self.assertLess(
            protection_submit.index("CanSubmitPaperProtection(signedBeforeExecution)"),
            protection_submit.index("SubmitOrderUnmanaged("),
        )
        protection_gate = self.method_body("private bool CanSubmitPaperProtection(")
        self.assertIn("IsKnownExecutionPositionState(", protection_gate)
        self.assertIn("EnterPaperQuarantine(", protection_gate)
        parity = self.method_body("public static void AssertParityInvariants()")
        self.assertIn("IsKnownExecutionPositionState(0, 1, 0)", parity)
        self.assertIn("IsKnownExecutionPositionState(0, 1, 1)", parity)
        self.assertIn("IsKnownExecutionPositionState(0, 1, -1)", parity)
        self.assertIn("NewlyOpenedCandidateQuantity(1, -2, -1) != 0", parity)
        self.assertIn("NewlyOpenedCandidateQuantity(1, -2, 0) != 0", parity)
        self.assertIn("NewlyOpenedCandidateQuantity(1, -2, 1) != 1", parity)

    def test_native_handles_partial_fills_oco_time_exit_and_deduplication(self):
        execution = self.method_body("protected override void OnExecutionUpdate(")
        self.assertIn("processedExecutionIds.Add(executionKey)", execution)
        self.assertIn("SubmitProtectionForEntryExecution(", execution)
        self.assertIn("price, newlyOpenedCandidateQuantity, signedBeforeExecution", execution)
        self.assertRegex(
            execution,
            r"cumulativeEntryQuantity > (?:activeCandidate|candidate)\.Quantity",
        )
        self.assertIn("ENTRY_OVERFILL", execution)
        self.assertIn("CancelActiveOrders()", execution)
        self.assertRegex(execution, r"open(?:Entry)?QuantityBefore")
        self.assertIn("strategySignedQuantity", execution)
        self.assertRegex(
            self.source,
            r"string oco = (?:activeCandidate|candidate)\.SignalId",
        )
        self.assertIn("OrderType.StopMarket", self.source)
        self.assertIn("OrderType.Limit", self.source)
        self.assertIn("PLANNED_TIME_EXIT", self.source)
        self.assertIn("16:00_ET_SESSION_CUTOFF", self.source)
        self.assertIn("16:55_ET_ALL_DAY_CUTOFF", self.source)
        active = self.method_body("private static bool IsOrderActive(Order order)")
        self.assertIn("case OrderState.Unknown:", active)
        self.assertIn("case OrderState.Suspended:", active)
        cancel = self.method_body("private void RequestCancelOnce(Order order)")
        self.assertIn("cancelRequestedNames.Contains(name)", cancel)
        self.assertIn("order.OrderState == OrderState.Unknown", cancel)

    def test_only_consistent_all_day_protective_partials_avoid_emergency_lock(self):
        execution = self.method_body("protected override void OnExecutionUpdate(")
        self.assertIn("bool routinePartialProtectiveFill = AllDayTrendEntries", execution)
        self.assertIn("&& !overfill && !executionExceededReport", execution)
        self.assertIn('&& !name.EndsWith("_X", StringComparison.Ordinal)', execution)
        self.assertIn("RequestPaperFlatten(reason, !routinePartialProtectiveFill)", execution)
        flatten = self.method_body("private void RequestPaperFlatten(")
        self.assertIn("if (emergency)", flatten)
        self.assertIn("runtimeLocked = true", flatten)
        self.assertIn("HasAnyUnprocessedReportedFills()", flatten)
        self.assertIn("CanMutateOwnedExposure(out ownershipDetail)", flatten)

    def test_native_rejects_stale_bar_before_state_or_feature_mutation(self):
        on_bar = self.method_body("protected override void OnBarUpdate()")
        freshness = on_bar.index("CheckRealtimeFreshness(barEndEt)")
        self.assertLess(freshness, on_bar.index("BeginLedgerSessionIfNeeded(ledgerSessionDate)"))
        self.assertLess(freshness, on_bar.index("UpdateFiveMinuteAggregate(barEndEt)"))
        self.assertLess(freshness, on_bar.index("UpdateMinuteFeatures(barStartEt, barEndEt)"))
        self.assertLess(freshness, on_bar.index("UpdateCashState(barStartEt, barEndEt)"))

    def test_native_connection_loss_pauses_only_when_provably_flat(self):
        body = self.method_body("protected override void OnConnectionStatusUpdate(")
        self.assertIn("connectionStatusUpdate.Connection", body)
        self.assertIn("Account.Connection", body)
        self.assertIn("connectionStatusUpdate.Status == ConnectionStatus.Connected", body)
        self.assertIn("connectionStatusUpdate.PriceStatus == ConnectionStatus.Connected", body)
        self.assertIn("if (!stableConnectionObserved)", body)
        self.assertIn("TryConfirmStableConnection(orderConnected, priceConnected", body)
        self.assertIn('WriteEvent("CONNECTION_WAIT"', body)
        self.assertIn("if (connectionRecoveryPending)", body)
        self.assertIn("CanBeginFlatConnectionRecovery(out eligibilityDetail)", body)
        self.assertIn("ShouldFailLockConnection(", body)
        self.assertIn("FailLock(", body)
        self.assertIn("BeginFlatConnectionRecovery(", body)

        pure_gate = self.method_body("public static bool ShouldFailLockConnection(")
        self.assertIn("flatRecoveryEligible", pure_gate)
        self.assertIn("&& !flatRecoveryEligible", pure_gate)
        parity = self.method_body("public static void AssertParityInvariants()")
        self.assertIn("ShouldFailLockConnection(false, false, false, false)", parity)
        self.assertIn("ShouldFailLockConnection(true, false, true, true)", parity)
        self.assertIn("!ShouldFailLockConnection(true, false, true, false)", parity)
        self.assertIn("!ConnectionDownTimedOut(10.0)", parity)
        self.assertIn("!ConnectionStableLongEnough(10.0)", parity)
        self.assertIn("!ConnectionIncidentTimedOut(30.0)", parity)

        confirmation = self.method_body("private void TryConfirmStableConnection(")
        self.assertIn("HasAnyAccountExposure()", confirmation)
        self.assertIn("stableConnectionObserved = true;", confirmation)
        self.assertIn('WriteEvent("CONNECTION_READY"', confirmation)

        flat_gate = self.method_body("private bool CanBeginFlatConnectionRecovery(")
        for required in (
            "ledger.InPosition",
            "pendingShadowCandidate",
            "shadowPosition",
            "activeCandidate",
            "strategySignedQuantity",
            "entryOrder",
            "marketExitOrder",
            "protectiveOrders.Count",
            "flattenRequested",
            "paperCompletionPending",
            "HasAnyUnprocessedReportedFills()",
            "HasExpectedAccountFillAwaitingProcessing()",
            "Account.Positions == null",
            "Account.Orders == null",
            "IsOrderActive(order)",
        ):
            self.assertIn(required, flat_gate)

        recovery = self.method_body("private void AdvanceConnectionRecovery(")
        self.assertIn("Account.ConnectionStatus == ConnectionStatus.Connected", recovery)
        self.assertIn("Account.Connection.Status == ConnectionStatus.Connected", recovery)
        self.assertIn("Account.Connection.PriceStatus == ConnectionStatus.Connected", recovery)
        self.assertIn("ConnectionDownTimedOut(", recovery)
        self.assertIn("ConnectionStableLongEnough(", recovery)
        self.assertIn("ConnectionIncidentTimedOut(", recovery)
        self.assertIn("TryReconcileFlatConnection(out reconciliationDetail)", recovery)
        self.assertIn('WriteEvent("CONNECTION_STABILIZING"', recovery)
        self.assertIn('WriteEvent("CONNECTION_RECOVERED"', recovery)

        timer = self.method_body("private void HandleConnectionRecoveryTimerElapsed(")
        self.assertIn("TriggerCustomEvent(HandleConnectionRecoveryTimer, null)", timer)

        on_bar = self.method_body("protected override void OnBarUpdate()")
        self.assertIn("suppressEntryForConnectionRecovery = true", on_bar)
        self.assertIn("connectionRecoveryPending || suppressEntryForConnectionRecovery", on_bar)

        order_gate = self.method_body("private bool CanSubmitPaperOrder(")
        self.assertIn("!connectionRecoveryPending", order_gate)

        protection_gate = self.method_body("private bool CanSubmitPaperProtection(")
        self.assertIn("Account.Connection.Status == ConnectionStatus.Connected", protection_gate)
        self.assertNotIn("stableConnectionObserved", protection_gate)
        self.assertNotIn("PriceStatus", protection_gate)


if __name__ == "__main__":
    unittest.main()
