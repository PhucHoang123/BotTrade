from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from experiments.mnq_frequent_base import CASH_MOMENTUM, TREND_PULLBACK
from experiments.mnq_precision_frontier import PrecisionConfig
from experiments.mnq_structured_discretion import (
    PROTOCOL_ID,
    align_by_contract,
    build_cash_30m_context,
    build_completed_15m_context,
    build_prior_rth_levels,
    build_trend_signal_context,
    route_selected_month,
    score_discretion,
)


def context_candidate(
    candidate_id: str = "TREND_PULLBACK:1",
    entry: str = "2026-01-05T14:01Z",
    *,
    sleeve: str = TREND_PULLBACK,
    side: int = 1,
    minutes: int = 1,
) -> dict:
    stamp = pd.Timestamp(entry)
    decision = (
        stamp - pd.Timedelta(minutes=1)
        if sleeve == CASH_MOMENTUM else stamp
    )
    cash = sleeve == CASH_MOMENTUM
    return {
        "candidate_id": candidate_id,
        "sleeve": sleeve,
        "entry_time": stamp,
        "exit_time": stamp + pd.Timedelta(minutes=minutes),
        "decision_available_at": decision,
        "net_dollars": 8.0,
        "gross_before_costs": 10.0,
        "marked_offsets": (-2.0, 8.0),
        "direction": "long" if side == 1 else "short",
        "side": side,
        "instrument_id": 7,
        "quantity": 1,
        "entry_price": 99999.0,
        "exit_price": -99999.0,
        "exit_reason": "test",
        "cash_confirmed": cash,
        "trend_fresh": not cash,
        "signal_volume_ratio": 1.4 if not cash else 0.0,
        "signal_volatility_ratio": 999.0 if not cash else 0.0,
        "signal_trend_strength": 0.8 if not cash else 0.0,
        "signal_time_bucket": "NY early" if not cash else "cash",
        "context_asof_time": decision if cash else stamp,
        "context_15m_available_at": (
            decision - pd.Timedelta(minutes=14) if cash
            else stamp - pd.Timedelta(minutes=1)
        ),
        "context_15m_quality": True,
        "context_15m_close": 102.0 if side == 1 else 98.0,
        "context_15m_ema20": 101.0 if side == 1 else 99.0,
        "context_15m_ema50": 100.0,
        "context_15m_ema20_lag3": 100.5 if side == 1 else 99.5,
        "context_15m_atr14": 2.0,
        "context_15m_atr_median20": 2.0,
        "signal_feature_available_at": stamp if not cash else decision,
        "discretion_signal_quality": not cash,
        "discretion_signal_close": 101.0 if not cash else np.nan,
        "discretion_signal_ema20": 100.5 if not cash else np.nan,
        "discretion_signal_atr14": 2.0 if not cash else np.nan,
        "discretion_signal_atr_median240": 2.0 if not cash else np.nan,
        "structural_stop": 99.25 if not cash else np.nan,
        "planned_entry": 101.25 if not cash else np.nan,
        "planned_risk_points": 2.0 if not cash else np.nan,
        "rth_level_available_at": stamp - pd.Timedelta(days=1),
        "rth_level_quality": not cash,
        "rth_high": 95.0 if not cash else np.nan,
        "rth_low": 90.0 if not cash else np.nan,
        "daily_level_available_at": stamp - pd.Timedelta(days=1),
        "daily_level_quality": not cash,
        "daily_high": 94.0 if not cash else np.nan,
        "daily_low": 89.0 if not cash else np.nan,
        "weekly_level_available_at": stamp - pd.Timedelta(days=3),
        "weekly_level_quality": not cash,
        "weekly_high": 93.0 if not cash else np.nan,
        "weekly_low": 88.0 if not cash else np.nan,
        "level_context_quality": not cash,
        "has_level_ahead": False,
        "nearest_level_ahead": np.nan,
        "level_distance_points": np.nan,
        "level_distance_r": np.nan,
        "cash_30m_available_at": decision,
        "cash_30m_quality": cash,
        "cash_30m_move": 1.0 if cash and side == 1 else (
            -1.0 if cash else np.nan
        ),
        "cash_confirmation_close": 102.0 if cash and side == 1 else (
            98.0 if cash else np.nan
        ),
        "cash_confirmation_vwap": 101.0 if cash and side == 1 else (
            99.0 if cash else np.nan
        ),
        "cash_confirmation_available_at": decision if cash else pd.NaT,
        "applicable_context_complete": True,
        "discretion_available_at": decision if cash else stamp,
    }


class ProtocolScoringTests(unittest.TestCase):
    def test_protocol_identity_is_frozen(self):
        self.assertEqual(PROTOCOL_ID, "MNQ_STRUCTURED_DISCRETION_V1")

    def test_trend_accepts_four_of_five_when_mandatory_points_pass(self):
        row = context_candidate()
        row["trend_fresh"] = False
        scored = score_discretion(pd.DataFrame([row])).iloc[0]
        self.assertEqual(scored.trend_score, 4)
        self.assertTrue(scored.trend_mandatory_pass)
        self.assertTrue(scored.discretion_accept)

    def test_trend_rejects_score_four_when_alignment_mandatory_fails(self):
        row = context_candidate()
        row["context_15m_close"] = 100.0
        # Keep four other points true; the mandatory alignment still blocks it.
        scored = score_discretion(pd.DataFrame([row])).iloc[0]
        self.assertEqual(scored.trend_score, 4)
        self.assertFalse(scored.trend_mandatory_pass)
        self.assertFalse(scored.discretion_accept)

    def test_missing_level_context_does_not_masquerade_as_no_level(self):
        row = context_candidate()
        row["weekly_level_quality"] = False
        row["weekly_high"] = np.nan
        row["weekly_low"] = np.nan
        row["level_context_quality"] = False
        row["applicable_context_complete"] = False
        scored = score_discretion(pd.DataFrame([row])).iloc[0]
        self.assertFalse(scored.point_level_clearance)
        self.assertEqual(scored.trend_score, 4)
        self.assertTrue(scored.discretion_accept)
        self.assertEqual(scored.discretion_reason, "accepted")

    def test_planned_entry_boundaries_are_inclusive(self):
        row = context_candidate()
        row["discretion_signal_close"] = 101.75
        row["planned_entry"] = 102.0
        row["discretion_signal_ema20"] = 100.5
        row["structural_stop"] = 99.0
        row["planned_risk_points"] = 3.0
        scored = score_discretion(pd.DataFrame([row])).iloc[0]
        self.assertEqual(scored.planned_ema_distance_atr, 0.75)
        self.assertEqual(scored.planned_risk_atr, 1.50)
        self.assertTrue(scored.point_planned_entry_quality)

    def test_outcome_mutation_cannot_change_discretion_decision(self):
        original = pd.DataFrame([context_candidate()])
        changed = original.copy()
        changed.loc[0, "entry_price"] = -1_000_000.0
        changed.loc[0, "exit_price"] = 1_000_000.0
        changed.loc[0, "net_dollars"] = -777_777.0
        changed.loc[0, "gross_before_costs"] = 888_888.0
        changed.at[0, "marked_offsets"] = (12345.0, -777777.0)
        changed.loc[0, "exit_reason"] = "mutated_future"
        changed.loc[0, "exit_time"] = (
            pd.Timestamp(changed.loc[0, "entry_time"]) + pd.Timedelta(hours=2)
        )
        first = score_discretion(original).iloc[0]
        second = score_discretion(changed).iloc[0]
        columns = [
            "discretion_accept", "trend_score", "trend_mandatory_pass",
            "point_15m_alignment", "point_trend_fresh",
            "point_signal_volatility", "point_planned_entry_quality",
            "point_level_clearance",
        ]
        self.assertEqual(first[columns].tolist(), second[columns].tolist())

    def test_cash_requires_confirmation_even_with_four_points(self):
        row = context_candidate(
            "CASH_MOMENTUM:1", "2026-01-05T20:30Z",
            sleeve=CASH_MOMENTUM,
        )
        row["cash_confirmed"] = False
        scored = score_discretion(pd.DataFrame([row])).iloc[0]
        self.assertEqual(scored.cash_score, 4)
        self.assertFalse(scored.cash_mandatory_pass)
        self.assertFalse(scored.discretion_accept)

    def test_cash_accepts_three_of_four_with_confirmation(self):
        row = context_candidate(
            "CASH_MOMENTUM:1", "2026-01-05T20:30Z",
            sleeve=CASH_MOMENTUM,
        )
        row["cash_30m_move"] = -1.0
        scored = score_discretion(pd.DataFrame([row])).iloc[0]
        self.assertEqual(scored.cash_score, 3)
        self.assertTrue(scored.discretion_accept)

    def test_cash_15m_context_after_1529_is_rejected(self):
        row = context_candidate(
            "CASH_MOMENTUM:1", "2026-01-05T20:30Z",
            sleeve=CASH_MOMENTUM,
        )
        row["context_15m_available_at"] = pd.Timestamp("2026-01-05T20:30Z")
        with self.assertRaisesRegex(ValueError, "after its as-of"):
            score_discretion(pd.DataFrame([row]))

    def test_missing_context_rejects_one_candidate_without_stopping_another(self):
        missing = context_candidate("TREND_PULLBACK:missing")
        missing["weekly_level_available_at"] = pd.NaT
        missing["weekly_level_quality"] = False
        missing["weekly_high"] = np.nan
        missing["weekly_low"] = np.nan
        missing["level_context_quality"] = False
        missing["applicable_context_complete"] = False
        missing["trend_fresh"] = False
        valid = context_candidate(
            "TREND_PULLBACK:valid", "2026-01-05T14:10Z"
        )
        scored = score_discretion(pd.DataFrame([missing, valid])).set_index(
            "candidate_id"
        )
        self.assertFalse(scored.at["TREND_PULLBACK:missing", "discretion_accept"])
        self.assertTrue(scored.at["TREND_PULLBACK:valid", "discretion_accept"])
        self.assertIn(
            "missing_context",
            scored.at["TREND_PULLBACK:missing", "discretion_reason"],
        )

    def test_declared_latest_availability_must_reconcile(self):
        row = context_candidate()
        row["discretion_available_at"] = (
            pd.Timestamp(row["entry_time"]) - pd.Timedelta(minutes=1)
        )
        with self.assertRaisesRegex(ValueError, "latest applicable input"):
            score_discretion(pd.DataFrame([row]))

    def test_context_quality_requires_finite_positive_atr(self):
        row = context_candidate()
        row["context_15m_atr14"] = 0.0
        with self.assertRaisesRegex(ValueError, "15-minute context"):
            score_discretion(pd.DataFrame([row]))

    def test_ahead_level_requires_positive_finite_distance(self):
        row = context_candidate()
        row["has_level_ahead"] = True
        row["nearest_level_ahead"] = 103.0
        row["level_distance_points"] = -1.0
        row["level_distance_r"] = -0.5
        with self.assertRaisesRegex(ValueError, "ahead-level"):
            score_discretion(pd.DataFrame([row]))


class RoutingOrderTests(unittest.TestCase):
    def test_discretion_filters_before_routing_and_unblocks_later_setup(self):
        early = context_candidate(
            "TREND_PULLBACK:early", "2026-01-05T14:01Z", minutes=20
        )
        early["trend_fresh"] = False
        early["weekly_level_quality"] = False
        early["weekly_high"] = np.nan
        early["weekly_low"] = np.nan
        early["level_context_quality"] = False
        early["applicable_context_complete"] = False
        later = context_candidate(
            "TREND_PULLBACK:later", "2026-01-05T14:06Z", minutes=1
        )
        result = route_selected_month(
            pd.DataFrame([early, later]),
            PrecisionConfig("TEST", "base", "all", 0),
        )
        self.assertEqual(
            result["baseline_trades"].candidate_id.tolist(),
            ["TREND_PULLBACK:early"],
        )
        self.assertEqual(
            result["discretion_trades"].candidate_id.tolist(),
            ["TREND_PULLBACK:later"],
        )

    def test_config_exclusion_occurs_before_discretion_validation(self):
        excluded = context_candidate(
            "TREND_PULLBACK:excluded", "2026-01-05T14:01Z"
        )
        excluded["trend_fresh"] = False
        excluded["context_15m_available_at"] = pd.NaT
        included = context_candidate(
            "TREND_PULLBACK:included", "2026-01-05T14:10Z"
        )
        result = route_selected_month(
            pd.DataFrame([excluded, included]),
            PrecisionConfig("FRESH_TEST", "fresh", "all", 1),
        )
        self.assertEqual(
            result["filtered"].candidate_id.tolist(),
            ["TREND_PULLBACK:included"],
        )

    def test_cash_vwap_point_requires_quality_15m_context(self):
        row = context_candidate(
            "CASH_MOMENTUM:1", "2026-01-05T20:30Z",
            sleeve=CASH_MOMENTUM,
        )
        row["context_15m_quality"] = False
        # Missing context fields remain a valid rejected context, not a point.
        scored = score_discretion(pd.DataFrame([row])).iloc[0]
        self.assertFalse(scored.point_cash_vwap_distance)


class ContextConstructionTests(unittest.TestCase):
    @staticmethod
    def minute_frame(start: str, periods: int, instrument: int = 7) -> pd.DataFrame:
        index = pd.date_range(start, periods=periods, freq="min", tz="UTC")
        close = np.linspace(100.0, 101.0, periods)
        return pd.DataFrame({
            "open": close - 0.02,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": np.full(periods, 10),
            "instrument_id": np.full(periods, instrument),
            "eligible": np.full(periods, True),
        }, index=index)

    def test_signal_atr_median_requires_all_240_prior_values(self):
        minute = self.minute_frame("2026-01-05T10:00Z", 270)
        times = minute.index[[252, 253]]
        opportunities = pd.DataFrame({
            "opportunity_id": [1, 2],
            "family": [TREND_PULLBACK, TREND_PULLBACK],
            "signal_bar_open": times,
            "prospective_fill_time": times + pd.Timedelta(minutes=1),
            "side": [1, 1],
            "instrument_id": [7, 7],
            "stop": [99.0, 99.0],
        })
        result = build_trend_signal_context(minute, opportunities)
        self.assertTrue(pd.isna(result.iloc[0].discretion_signal_atr_median240))
        self.assertTrue(np.isfinite(result.iloc[1].discretion_signal_atr_median240))

    def test_cash_block_excludes_the_1529_minute(self):
        # Jan 5, 2026 is EST: 19:59-20:28 UTC is 14:59-15:28 ET.
        minute = self.minute_frame("2026-01-05T19:59Z", 31)
        minute.loc[pd.Timestamp("2026-01-05T20:29Z"), "close"] = 9999.0
        candidates = pd.DataFrame([{
            "candidate_id": "CASH_MOMENTUM:1",
            "decision_available_at": pd.Timestamp("2026-01-05T20:29Z"),
            "instrument_id": 7,
        }])
        result = build_cash_30m_context(minute, candidates).iloc[0]
        expected = minute.loc[pd.Timestamp("2026-01-05T20:28Z"), "close"] - (
            minute.loc[pd.Timestamp("2026-01-05T19:59Z"), "open"]
        )
        self.assertTrue(result.cash_30m_quality)
        self.assertAlmostEqual(result.cash_30m_move, expected)

    def test_damaged_rth_blocks_fallback_to_older_clean_session(self):
        first = self.minute_frame("2026-01-05T14:30Z", 390)
        second = self.minute_frame("2026-01-06T14:30Z", 390).drop(
            pd.Timestamp("2026-01-06T16:00Z")
        )
        minute = pd.concat([first, second]).sort_index()
        levels = build_prior_rth_levels(minute)
        target = pd.DataFrame(
            {"instrument_id": [7]},
            index=pd.DatetimeIndex([pd.Timestamp("2026-01-07T14:00Z")]),
        )
        aligned = align_by_contract(target, levels, max_age_days=5).iloc[0]
        self.assertFalse(bool(aligned.rth_quality))
        self.assertEqual(aligned.rth_date, "2026-01-06")

    def test_15m_rolling_context_resets_at_segment(self):
        index = pd.date_range("2026-01-05T14:00Z", periods=30, freq="15min")
        frame = pd.DataFrame({
            "instrument_id": [7] * 30,
            "eligible": [True] * 30,
            "segment": [1] * 24 + [2] * 6,
            "close": np.arange(30, dtype=float) + 100,
            "ema20": np.arange(30, dtype=float) + 99,
            "ema50": np.arange(30, dtype=float) + 98,
            "atr14": [2.0] * 30,
        }, index=index)
        result = build_completed_15m_context(frame)
        self.assertTrue(pd.isna(result.iloc[-1].atr_median20))
        self.assertFalse(bool(result.iloc[-1].context_quality))


if __name__ == "__main__":
    unittest.main()
