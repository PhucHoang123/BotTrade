from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from experiments.mnq_atr_regime_router import (
    NY,
    STOP_FIRST,
    attach_features,
    build_cash_bars,
    compact_group_metrics,
    digest,
    eligible_cash_dates,
    monthly_summaries,
    route_signals,
    signals_from_features,
    summarize_trades,
    verify_source_hashes,
)
from experiments.run_mnq_atr_regime_router import (
    EXPECTED_MANIFEST_REQUEST,
    GATE_MONTHS,
    SOURCE_NAMES,
    _frames_equal,
    _independent_economics_ok,
    _read_frame,
    _require_route_audit,
    classify,
    validate_minute_manifest,
)


def minute_fixture(index: pd.DatetimeIndex, price: float = 100.0) -> pd.DataFrame:
    return pd.DataFrame({
        "open": price,
        "high": price + 0.25,
        "low": price - 0.25,
        "close": price,
        "volume": 10,
        "instrument_id": 7,
        "eligible": True,
    }, index=index)


def complete_day(date: str, price: float = 100.0) -> pd.DataFrame:
    index = pd.date_range(
        pd.Timestamp(f"{date} 09:30", tz=NY),
        pd.Timestamp(f"{date} 16:00", tz=NY),
        freq="min",
    ).tz_convert("UTC")
    return minute_fixture(index, price)


def execution_minutes(fill: str, periods: int = 31, price: float = 100.0) -> pd.DataFrame:
    return minute_fixture(pd.date_range(fill, periods=periods, freq="min", tz="UTC"), price)


def signal_fixture(*fills: str, sleeve: str = "trend", side: int = 1) -> pd.DataFrame:
    stamps = pd.to_datetime(list(fills), utc=True)
    target_r = 2.0 if sleeve == "trend" else 1.5
    return pd.DataFrame({
        "signal_id": np.arange(len(stamps), dtype=int),
        "signal_bar_start": stamps - pd.Timedelta(minutes=5),
        "signal_bar_end": stamps,
        "source_available_at": stamps,
        "prospective_fill_time": stamps,
        "session_date": [stamp.tz_convert(NY).strftime("%Y-%m-%d") for stamp in stamps],
        "instrument_id": 7,
        "sleeve": sleeve,
        "side": side,
        "direction": "long" if side == 1 else "short",
        "target_r": target_r,
        "atr14": 1.0,
    })


def feature_rows() -> pd.DataFrame:
    stamps = pd.to_datetime(["2026-01-05T15:40:00Z", "2026-01-05T15:45:00Z"])
    return pd.DataFrame({
        "bar_start": stamps - pd.Timedelta(minutes=5),
        "bar_end": stamps,
        "source_available_at": stamps,
        "session_date": pd.to_datetime(["2026-01-05", "2026-01-05"]),
        "instrument_id": 7,
        "open": [100.0, 99.40],
        "high": [101.25, 99.75],
        "low": [99.50, 99.00],
        "close": [101.0, 99.50],
        "volume": 10,
        "tr": [1.75, 0.75],
        "atr14": [1.0, 1.0],
        "ema9": [100.0, 99.60],
        "ema9_lag3": [99.0, 99.50],
        "vwap": [99.0, 100.0],
        "direction_12": [2.0, 0.1],
        "er12": [0.50, 0.20],
    }, index=stamps)


class FeatureAndSignalTests(unittest.TestCase):
    def test_complete_date_requires_all_391_same_contract_minutes(self):
        day = complete_day("2026-01-05")
        self.assertEqual(
            list(eligible_cash_dates(day, "2026-01-05", "2026-01-06")),
            [pd.Timestamp("2026-01-05")],
        )
        missing = day.drop(pd.Timestamp("2026-01-05T17:00:00Z"))
        self.assertTrue(eligible_cash_dates(missing, "2026-01-05", "2026-01-06").empty)
        rolled = day.copy()
        rolled.loc[pd.Timestamp("2026-01-05T18:00:00Z"), "instrument_id"] = 8
        self.assertTrue(eligible_cash_dates(rolled, "2026-01-05", "2026-01-06").empty)
        ineligible = day.copy()
        ineligible.loc[pd.Timestamp("2026-01-05T17:00:00Z"), "eligible"] = False
        self.assertTrue(eligible_cash_dates(ineligible, "2026-01-05", "2026-01-06").empty)

    def test_cash_bars_are_completed_and_features_reset_each_date(self):
        minute = pd.concat([complete_day("2026-01-05", 100), complete_day("2026-01-06", 110)])
        bars, dates = build_cash_bars(minute, "2026-01-05", "2026-01-07")
        self.assertEqual(len(dates), 2)
        self.assertEqual(len(bars), 156)
        self.assertTrue((bars.bar_end - bars.bar_start).eq(pd.Timedelta(minutes=5)).all())
        features = attach_features(bars)
        first = features.groupby("session_date", sort=True).head(1)
        self.assertTrue(first.atr14.isna().all())
        self.assertTrue(first.ema9.isna().all())
        self.assertTrue(np.allclose(first.tr, 0.5))
        self.assertTrue(np.allclose(first.vwap, [100.0, 110.0]))

    def test_simple_atr_ema_and_zero_path_er_conventions(self):
        bars, _ = build_cash_bars(complete_day("2026-01-05"), "2026-01-05", "2026-01-06")
        features = attach_features(bars)
        self.assertTrue(features.atr14.iloc[:13].isna().all())
        self.assertEqual(features.atr14.iloc[13], 0.5)
        self.assertTrue(features.ema9.iloc[:8].isna().all())
        self.assertEqual(features.ema9.iloc[8], 100.0)
        self.assertEqual(features.er12.iloc[12], 0.0)

    def test_prefix_invariance_under_future_bar_mutation(self):
        bars, _ = build_cash_bars(complete_day("2026-01-05"), "2026-01-05", "2026-01-06")
        original = attach_features(bars)
        cutoff = original.index[30]
        mutated = bars.copy()
        future = mutated.index > cutoff
        mutated.loc[future, ["open", "high", "low", "close"]] += 500
        mutated.loc[future, "volume"] = 1_000_000
        changed = attach_features(mutated)
        columns = ["tr", "atr14", "ema9", "ema9_lag3", "vwap", "direction_12", "er12"]
        pd.testing.assert_frame_equal(
            original.loc[:cutoff, columns], changed.loc[:cutoff, columns]
        )

    def test_exclusive_regime_rules_and_completed_bar_fill_time(self):
        signals = signals_from_features(feature_rows())
        self.assertEqual(signals.sleeve.tolist(), ["trend", "balance"])
        self.assertEqual(signals.direction.tolist(), ["long", "long"])
        self.assertEqual(signals.target_r.tolist(), [2.0, 1.5])
        self.assertTrue(signals.signal_bar_end.equals(signals.prospective_fill_time))
        self.assertTrue(signals.source_available_at.equals(signals.prospective_fill_time))

    def test_future_feature_mutation_cannot_change_prior_signal(self):
        features = feature_rows()
        original = signals_from_features(features)
        changed = features.copy()
        changed.loc[changed.index[1], ["open", "high", "low", "close"]] = [500, 600, 400, 550]
        changed.loc[changed.index[1], ["atr14", "vwap", "er12"]] = [50, 520, 0.9]
        mutated = signals_from_features(changed)
        cutoff = features.index[0]
        pd.testing.assert_frame_equal(
            original.loc[original.prospective_fill_time.le(cutoff)].reset_index(drop=True),
            mutated.loc[mutated.prospective_fill_time.le(cutoff)].reset_index(drop=True),
        )


class ExecutionTests(unittest.TestCase):
    def test_target_fill_one_contract_and_cost_reconciliation(self):
        minute = execution_minutes("2026-01-05T15:40:00Z")
        minute.loc[minute.index[0], ["open", "high", "low", "close"]] = [100, 102.5, 100, 102]
        trades, audit = route_signals(
            minute, signal_fixture("2026-01-05T15:40:00Z"),
            slippage_points=0.25,
        )
        self.assertEqual(audit["filled"], 1)
        trade = trades.iloc[0]
        self.assertEqual(trade.quantity, 1)
        self.assertEqual(trade.entry_fill, 100.25)
        self.assertEqual(trade.target_order, 102.25)
        self.assertEqual(trade.exit_fill, 102.00)
        self.assertEqual(trade.raw_market_gross_pnl, 4.50)
        self.assertEqual(trade.modeled_cost_dollars, 2.00)
        self.assertEqual(trade.net_pnl, 2.50)

    def test_gap_stop_fills_worse_than_gap_open(self):
        minute = execution_minutes("2026-01-05T15:40:00Z")
        minute.loc[minute.index[1], ["open", "high", "low", "close"]] = [98.5, 99, 98, 98.75]
        trades, _ = route_signals(
            minute, signal_fixture("2026-01-05T15:40:00Z"),
            slippage_points=0.25,
        )
        trade = trades.iloc[0]
        self.assertEqual(trade.exit_reason, "stop_gap")
        self.assertEqual(trade.exit_reference, 98.5)
        self.assertEqual(trade.exit_fill, 98.25)

    def test_entry_marketable_stop_uses_raw_open_not_untraded_stop(self):
        minute = execution_minutes("2026-01-05T15:40:00Z")
        trades, _ = route_signals(
            minute, signal_fixture("2026-01-05T15:40:00Z"),
            slippage_points=1.50,
        )
        trade = trades.iloc[0]
        self.assertEqual(trade.entry_fill, 101.50)
        self.assertEqual(trade.stop_order, 100.50)
        self.assertEqual(trade.exit_reason, "entry_marketable_stop")
        self.assertEqual(trade.exit_reference, 100.00)
        self.assertEqual(trade.exit_fill, 98.50)

    def test_target_gap_has_no_price_improvement(self):
        minute = execution_minutes("2026-01-05T15:40:00Z")
        minute.loc[minute.index[1], ["open", "high", "low", "close"]] = [103, 103.25, 102.75, 103]
        trades, _ = route_signals(
            minute, signal_fixture("2026-01-05T15:40:00Z"),
            slippage_points=0.25,
        )
        trade = trades.iloc[0]
        self.assertEqual(trade.exit_reason, "target")
        self.assertEqual(trade.exit_reference, trade.target_order)
        self.assertEqual(trade.exit_fill, trade.target_order - 0.25)

    def test_short_target_and_slippage_are_symmetric(self):
        minute = execution_minutes("2026-01-05T15:40:00Z")
        minute.loc[minute.index[0], ["open", "high", "low", "close"]] = [100, 100, 97.5, 98]
        trades, _ = route_signals(
            minute, signal_fixture("2026-01-05T15:40:00Z", side=-1),
            slippage_points=0.25,
        )
        trade = trades.iloc[0]
        self.assertEqual(trade.entry_fill, 99.75)
        self.assertEqual(trade.target_order, 97.75)
        self.assertEqual(trade.exit_fill, 98.00)
        self.assertEqual(trade.raw_market_gross_pnl, 4.50)
        self.assertEqual(trade.modeled_cost_dollars, 2.00)
        self.assertEqual(trade.net_pnl, 2.50)

    def test_non_tick_atr_and_balance_target_round_outward(self):
        minute = execution_minutes("2026-01-05T15:40:00Z")
        minute.loc[minute.index[0], ["open", "high", "low", "close"]] = [100, 102.5, 100, 102]
        signals = signal_fixture("2026-01-05T15:40:00Z", sleeve="balance")
        signals.loc[0, "atr14"] = 1.01
        trades, _ = route_signals(minute, signals, slippage_points=0.25)
        trade = trades.iloc[0]
        self.assertEqual(trade.risk_points, 1.25)
        self.assertEqual(trade.target_points, 2.00)
        self.assertEqual(trade.target_order, 102.25)

    def test_collision_is_stop_first_with_target_first_sensitivity(self):
        minute = execution_minutes("2026-01-05T15:40:00Z")
        minute.loc[minute.index[0], ["open", "high", "low", "close"]] = [100, 103, 99, 100]
        trades, audit = route_signals(
            minute, signal_fixture("2026-01-05T15:40:00Z"),
            slippage_points=0.25, collision_policy=STOP_FIRST,
        )
        trade = trades.iloc[0]
        self.assertEqual(trade.exit_reason, "stop")
        self.assertTrue(trade.collision)
        self.assertEqual(audit["collisions"], 1)
        self.assertGreater(trade.target_first_net_pnl, trade.net_pnl)

    def test_time_exit_and_1530_fill_uses_1600_open(self):
        ordinary = execution_minutes("2026-01-05T15:40:00Z")
        trades, _ = route_signals(
            ordinary, signal_fixture("2026-01-05T15:40:00Z"), slippage_points=0.25
        )
        self.assertEqual(trades.iloc[0].exit_reason, "time_exit_30m")
        self.assertEqual(trades.iloc[0].hold_minutes, 30)

        cutoff = execution_minutes("2026-01-05T20:30:00Z")
        cutoff.loc[cutoff.index[-1], ["open", "high", "low", "close"]] = [101, 200, 1, 150]
        trades, _ = route_signals(
            cutoff, signal_fixture("2026-01-05T20:30:00Z"), slippage_points=0.25
        )
        trade = trades.iloc[0]
        self.assertEqual(trade.exit_reason, "session_flat_1600_open")
        self.assertEqual(trade.exit_reference, 101)
        self.assertEqual(trade.exit_fill, 100.75)

    def test_t29_checks_bracket_but_t30_uses_open_only(self):
        at_t29 = execution_minutes("2026-01-05T15:40:00Z")
        at_t29.loc[at_t29.index[29], ["open", "high", "low", "close"]] = [100, 102.5, 100, 102]
        trades, _ = route_signals(
            at_t29, signal_fixture("2026-01-05T15:40:00Z"), slippage_points=0.25
        )
        self.assertEqual(trades.iloc[0].exit_reason, "target")
        self.assertEqual(trades.iloc[0].exit_time, at_t29.index[29])

        at_t30 = execution_minutes("2026-01-05T15:40:00Z")
        at_t30.loc[at_t30.index[30], ["open", "high", "low", "close"]] = [100, 200, 1, 150]
        trades, _ = route_signals(
            at_t30, signal_fixture("2026-01-05T15:40:00Z"), slippage_points=0.25
        )
        self.assertEqual(trades.iloc[0].exit_reason, "time_exit_30m")
        self.assertEqual(trades.iloc[0].exit_reference, 100)

    def test_one_position_discards_busy_signal(self):
        minute = execution_minutes("2026-01-05T15:40:00Z", periods=40)
        trades, audit = route_signals(
            minute,
            signal_fixture("2026-01-05T15:40:00Z", "2026-01-05T15:45:00Z"),
            slippage_points=0.25,
        )
        self.assertEqual(len(trades), 1)
        self.assertEqual(audit["position_busy_no_queue"], 1)

    def test_cooldown_allows_equality_at_ten_elapsed_minutes(self):
        minute = execution_minutes("2026-01-05T15:40:00Z", periods=25)
        for stamp in (minute.index[0], minute.index[10]):
            minute.loc[stamp, ["open", "high", "low", "close"]] = [100, 102.5, 100, 102]
        signals = signal_fixture(
            "2026-01-05T15:40:00Z",
            "2026-01-05T15:45:00Z",
            "2026-01-05T15:50:00Z",
        )
        trades, audit = route_signals(minute, signals, slippage_points=0.25)
        self.assertEqual(len(trades), 2)
        self.assertEqual(audit["cooldown_no_queue"], 1)
        self.assertEqual(trades.entry_time.tolist(), [minute.index[0], minute.index[10]])

    def test_five_fill_cap_resets_on_next_new_york_date(self):
        first = execution_minutes("2026-01-05T15:40:00Z", periods=70)
        second = execution_minutes("2026-01-06T15:40:00Z", periods=15)
        minute = pd.concat([first, second])
        first_fills = pd.date_range("2026-01-05T15:40:00Z", periods=6, freq="10min")
        second_fill = pd.Timestamp("2026-01-06T15:40:00Z")
        for stamp in [*first_fills, second_fill]:
            minute.loc[stamp, ["open", "high", "low", "close"]] = [100, 102.5, 100, 102]
        signals = signal_fixture(
            *[stamp.isoformat() for stamp in [*first_fills, second_fill]]
        )
        trades, audit = route_signals(minute, signals, slippage_points=0.25)
        self.assertEqual(len(trades), 6)
        self.assertEqual(audit["daily_cap_no_queue"], 1)
        self.assertEqual(trades.groupby("entry_date_et").size().to_dict(), {
            "2026-01-05": 5, "2026-01-06": 1,
        })
        self.assertEqual(audit["disposition_total"], audit["candidates"])
        self.assertTrue(audit["disposition_reconciles"])

    def test_dispositions_conserve_missing_invalid_and_filled_candidates(self):
        minute = execution_minutes("2026-01-05T15:40:00Z", periods=31)
        minute.loc[minute.index[0], ["open", "high", "low", "close"]] = [100, 102.5, 100, 102]
        signals = signal_fixture(
            "2026-01-05T15:40:00Z",
            "2026-01-05T15:50:00Z",
            "2026-01-05T16:15:00Z",
        )
        signals.loc[1, "instrument_id"] = 8
        _, audit = route_signals(minute, signals, slippage_points=0.25)
        self.assertEqual(audit["filled"], 1)
        self.assertEqual(audit["invalid_entry"], 1)
        self.assertEqual(audit["missing_entry_minute"], 1)
        self.assertEqual(audit["disposition_total"], 3)
        with self.assertRaisesRegex(ValueError, "invalid/missing coverage"):
            _require_route_audit(audit)

    def test_non_five_minute_signal_timing_is_rejected(self):
        minute = execution_minutes("2026-01-05T15:40:00Z", periods=35)
        wrong_duration = signal_fixture("2026-01-05T15:40:00Z")
        wrong_duration.loc[0, "signal_bar_start"] += pd.Timedelta(minutes=1)
        with self.assertRaisesRegex(ValueError, "exact five-minute bar"):
            route_signals(minute, wrong_duration, slippage_points=0.25)
        wrong_boundary = signal_fixture("2026-01-05T15:41:00Z")
        with self.assertRaisesRegex(ValueError, "five-minute New York clock boundary"):
            route_signals(minute, wrong_boundary, slippage_points=0.25)


class MetricAndIntegrityTests(unittest.TestCase):
    def test_metrics_reconstruct_costs_drawdowns_and_outlier_removal(self):
        minute = execution_minutes("2026-01-05T15:40:00Z", periods=40)
        minute.loc[minute.index[0], ["open", "high", "low", "close"]] = [100, 102.5, 100, 102]
        trades, _ = route_signals(
            minute, signal_fixture("2026-01-05T15:40:00Z"), slippage_points=0.25
        )
        summary = summarize_trades(
            trades, pd.DatetimeIndex(["2026-01-05", "2026-01-06"]),
            candidates=2, scenario="baseline_$2", slippage_points=0.25,
        )
        self.assertEqual(summary["candidates"], 2)
        self.assertEqual(summary["trades"], 1)
        self.assertEqual(summary["trades_per_eligible_day"], 0.5)
        self.assertEqual(summary["raw_market_gross_pnl"] - summary["modeled_costs"], summary["net_pnl"])
        self.assertEqual(summary["best_trade_removed_net"], 0.0)
        self.assertIsNotNone(summary["day_block_bootstrap_mean_lcb_5pct"])

    def test_source_hash_verification_detects_mutation(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)
            path = source / "frozen.py"
            path.write_text("value = 1\n", encoding="utf-8")
            hashes = {path.name: digest(path)}
            self.assertTrue(verify_source_hashes(source, hashes))
            path.write_text("value = 2\n", encoding="utf-8")
            self.assertFalse(verify_source_hashes(source, hashes))

    def test_source_hash_verification_requires_exact_filename_inventory(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)
            for name in SOURCE_NAMES:
                (source / name).write_text(name + "\n", encoding="utf-8")
            hashes = {name: digest(source / name) for name in SOURCE_NAMES}
            self.assertTrue(
                verify_source_hashes(source, hashes, expected_names=SOURCE_NAMES)
            )
            (source / "unexpected.py").write_text("x\n", encoding="utf-8")
            self.assertFalse(
                verify_source_hashes(source, hashes, expected_names=SOURCE_NAMES)
            )

    def test_csv_roundtrip_and_independent_economics_reject_tick_corruption(self):
        minute = execution_minutes("2026-01-05T15:40:00Z")
        minute.loc[minute.index[0], ["open", "high", "low", "close"]] = [100, 102.5, 100, 102]
        trades, _ = route_signals(
            minute, signal_fixture("2026-01-05T15:40:00Z"), slippage_points=0.25
        )
        trades["cost_scenario"] = "baseline_$2"
        self.assertTrue(_independent_economics_ok(trades))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trades.csv"
            trades.to_csv(path, index=False, float_format="%.17g")
            loaded = _read_frame(path, {"entry_time", "exit_time"})
            self.assertTrue(_frames_equal(loaded, trades))
        corrupted = trades.copy()
        corrupted.loc[0, "raw_market_gross_pnl"] += 0.50
        self.assertFalse(_independent_economics_ok(corrupted))

    def test_monthly_csv_roundtrip_with_trade_and_zero_trade_month(self):
        minute = execution_minutes("2026-01-05T15:40:00Z")
        minute.loc[minute.index[0], ["open", "high", "low", "close"]] = [100, 102.5, 100, 102]
        signals = signal_fixture("2026-01-05T15:40:00Z")
        trades, _ = route_signals(minute, signals, slippage_points=0.25)
        monthly = monthly_summaries(
            trades,
            pd.DatetimeIndex(["2026-01-05", "2026-02-02"]),
            signals,
            scenario="baseline_$2",
            slippage_points=0.25,
        )
        self.assertEqual(monthly.month.tolist(), ["2026-01", "2026-02"])
        self.assertEqual(monthly.trades.tolist(), [1, 0])
        self.assertNotIn("day_block_bootstrap_mean_lcb_5pct", monthly.columns)
        self.assertNotIn("best_trade_removed_net", monthly.columns)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "monthly.csv"
            monthly.to_csv(path, index=False, float_format="%.17g")
            loaded = _read_frame(path, set())
            self.assertTrue(_frames_equal(loaded, monthly))

    def test_zero_trade_breakdown_has_explicit_csv_schema(self):
        breakdown = compact_group_metrics(
            pd.DataFrame(), ("sleeve", "direction", "time_bucket")
        )
        expected = [
            "dimension", "value", "cost_scenario", "trades", "win_rate",
            "profit_factor", "net_pnl", "expectancy",
        ]
        self.assertEqual(breakdown.columns.tolist(), expected)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "breakdowns.csv"
            breakdown.to_csv(path, index=False)
            loaded = pd.read_csv(path)
            self.assertEqual(loaded.columns.tolist(), expected)
            self.assertTrue(loaded.empty)

    def test_manifest_binds_hash_rows_range_and_request(self):
        minute = execution_minutes("2021-10-14T00:00:00Z", periods=2)
        manifest = {
            "request": EXPECTED_MANIFEST_REQUEST.copy(),
            "rows": 2,
            "first": minute.index[0].isoformat(),
            "last": minute.index[-1].isoformat(),
            "csv_sha256": "abc",
            "prices": "original unadjusted",
            "timestamp": "UTC bar open",
            "source": "Databento native",
        }
        validate_minute_manifest(manifest, minute, "abc")
        mutations = (
            ("csv_sha256", "wrong"),
            ("rows", 3),
            ("first", "2021-10-14T00:01:00+00:00"),
        )
        for field, value in mutations:
            with self.subTest(field=field):
                changed = json.loads(json.dumps(manifest))
                changed[field] = value
                with self.assertRaises(ValueError):
                    validate_minute_manifest(changed, minute, "abc")
        changed = json.loads(json.dumps(manifest))
        changed["request"]["symbols"] = ["NQ.v.0"]
        with self.assertRaisesRegex(ValueError, "request"):
            validate_minute_manifest(changed, minute, "abc")

    @staticmethod
    def _classification_fixture(collisions: int = 17) -> tuple[pd.DatetimeIndex, pd.DataFrame]:
        rows = []
        months = list(GATE_MONTHS)
        for scenario in ("baseline_$2", "mid_$3"):
            index = 0
            collision_losses = 0
            for month in months:
                date = f"{month}-15"
                for outcome in (1.0, 1.0, 1.0, -0.9, -0.9, -0.9):
                    is_collision = outcome < 0 and collision_losses < collisions
                    collision_losses += int(is_collision)
                    rows.append({
                        "cost_scenario": scenario,
                        "entry_date_et": date,
                        "sleeve": "trend" if index % 2 else "balance",
                        "collision": is_collision,
                        "net_pnl": outcome,
                        "target_first_net_pnl": 0.0 if is_collision else outcome,
                    })
                    index += 1
        # 342 trades / 100 eligible dates = 3.42 trades/day.
        dates = pd.bdate_range("2022-01-03", periods=100)
        return pd.DatetimeIndex(dates), pd.DataFrame(rows)

    def test_target_first_gate_change_makes_classification_inconclusive(self):
        dates, trades = self._classification_fixture(collisions=17)
        classification, boards, diagnostics = classify(dates, trades)
        self.assertEqual(classification, "INCONCLUSIVE_INTRABAR_ORDERING")
        self.assertFalse(
            boards["primary_stop_first"]["gates"]["baseline_pf_at_least_1_20"]
        )
        self.assertTrue(
            boards["target_first_sensitivity"]["gates"]["baseline_pf_at_least_1_20"]
        )
        self.assertIn("baseline_pf_at_least_1_20", diagnostics["gate_outcome_differences"])
        self.assertEqual(
            boards["primary_stop_first"][
                "pre_october_calendar_months_after_eligible_date_exclusions"
            ],
            57,
        )

    def test_collision_above_five_percent_is_inconclusive_in_either_gated_cost(self):
        dates, trades = self._classification_fixture(collisions=18)
        # Remove the ordering benefit so only the collision-rate rule drives this verdict.
        trades["target_first_net_pnl"] = trades.net_pnl
        classification, _, diagnostics = classify(dates, trades)
        self.assertEqual(classification, "INCONCLUSIVE_INTRABAR_ORDERING")
        self.assertTrue(
            diagnostics["collision_rate_over_5pct_in_gated_scenario"]["baseline_$2"]
        )


if __name__ == "__main__":
    unittest.main()
