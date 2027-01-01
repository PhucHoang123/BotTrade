from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from experiments.mnq_frequent_base import (
    ALWAYS_ON_CONTROL,
    BASE_STATE,
    BOTH_CONFIRM,
    CASH_CONFIRM,
    CASH_MOMENTUM,
    FRESH_TREND,
    RANGE_REJECTION,
    TREND_PULLBACK,
    attach_confirmation_features,
    build_cash_confirmation_features,
    build_predeclared_streams,
    build_trend_freshness_features,
    route_candidates,
    select_stream_candidates,
)


NY = "America/New_York"


def minute_frame(start: str, periods: int) -> pd.DataFrame:
    index = pd.date_range(start, periods=periods, freq="min", tz=NY).tz_convert("UTC")
    base = 100 + np.arange(periods) * 0.02
    return pd.DataFrame({
        "open": base,
        "high": base + 0.15,
        "low": base - 0.15,
        "close": base + 0.05,
        "volume": np.full(periods, 10.0),
        "instrument_id": np.full(periods, 7),
        "eligible": np.ones(periods, dtype=bool),
    }, index=index)


def route_row(
    candidate_id: str,
    sleeve: str,
    entry: str,
    exit_: str,
    *,
    regime: str = "trend_normal_vol",
    net: float = 10.0,
    cash_confirmed: bool = True,
    trend_fresh: bool = True,
) -> dict:
    stamp = pd.Timestamp(entry)
    return {
        "candidate_id": candidate_id,
        "sleeve": sleeve,
        "entry_time": stamp,
        "exit_time": pd.Timestamp(exit_),
        "source_available_at": stamp,
        "decision_available_at": stamp,
        "net_dollars": net,
        "regime": regime,
        "cash_confirmed": cash_confirmed,
        "trend_fresh": trend_fresh,
    }


class FeatureTests(unittest.TestCase):
    def test_cash_confirmation_uses_only_completed_1528_prefix(self):
        minute = minute_frame("2026-01-05 09:30", 361)
        entry = pd.Timestamp("2026-01-05 15:30", tz=NY).tz_convert("UTC")
        opportunity = pd.DataFrame([{
            "opportunity_id": 4,
            "prospective_fill_time": entry,
            "side": 1,
            "instrument_id": 7,
            "prior_session_close": 99.0,
        }])
        first = build_cash_confirmation_features(minute, opportunity).iloc[0]
        self.assertTrue(first.cash_confirmed)
        self.assertLess(first.cash_confirmation_available_at, entry)

        changed = minute.copy()
        later = changed.index.tz_convert(NY).strftime("%H:%M").isin(["15:29", "15:30"])
        changed.loc[later, ["open", "high", "low", "close"]] += 1000
        second = build_cash_confirmation_features(changed, opportunity).iloc[0]
        self.assertEqual(first.cash_confirmed, second.cash_confirmed)
        self.assertAlmostEqual(first.cash_confirmation_vwap, second.cash_confirmation_vwap)
        self.assertAlmostEqual(first.cash_confirmation_close, second.cash_confirmation_close)

    def test_cash_confirmation_rejects_wrong_side_of_prior_close(self):
        minute = minute_frame("2026-01-05 09:30", 361)
        entry = pd.Timestamp("2026-01-05 15:30", tz=NY).tz_convert("UTC")
        opportunity = pd.DataFrame([{
            "opportunity_id": 9,
            "prospective_fill_time": entry,
            "side": -1,
            "instrument_id": 7,
            "prior_session_close": 99.0,
        }])
        result = build_cash_confirmation_features(minute, opportunity).iloc[0]
        self.assertFalse(result.cash_confirmed)
        self.assertEqual(result.cash_confirmation_reason, "morning_direction_did_not_persist")

    def test_trend_freshness_is_prefix_invariant(self):
        minute = minute_frame("2026-01-05 09:00", 80)
        signal = minute.index[50]
        opportunity = pd.DataFrame([{
            "opportunity_id": 3,
            "signal_bar_open": signal,
            "prospective_fill_time": signal + pd.Timedelta(minutes=1),
            "side": 1,
            "instrument_id": 7,
        }])
        first = build_trend_freshness_features(minute, opportunity).iloc[0]
        self.assertTrue(first.trend_fresh)
        changed = minute.copy()
        changed.loc[changed.index > signal, ["open", "high", "low", "close"]] += 500
        second = build_trend_freshness_features(changed, opportunity).iloc[0]
        self.assertEqual(first.trend_fresh, second.trend_fresh)
        self.assertEqual(first.touch_bars_ago, second.touch_bars_ago)

    def test_attach_features_requires_every_relevant_candidate(self):
        entry = pd.Timestamp("2026-01-05T15:00:00Z")
        candidates = pd.DataFrame([
            {
                "candidate_id": "TREND_PULLBACK:1", "source_opportunity_id": 1,
                "sleeve": TREND_PULLBACK, "entry_time": entry,
                "source_available_at": entry,
            },
            {
                "candidate_id": "CASH_MOMENTUM:2", "source_opportunity_id": 2,
                "sleeve": CASH_MOMENTUM, "entry_time": entry + pd.Timedelta(hours=5),
                "source_available_at": entry,
            },
        ])
        cash = pd.DataFrame([{
            "candidate_id": "CASH_MOMENTUM:2", "source_opportunity_id": 2,
            "cash_confirmed": True, "cash_confirmation_reason": "confirmed",
            "cash_confirmation_available_at": entry + pd.Timedelta(hours=4),
        }])
        trend = pd.DataFrame([{
            "candidate_id": "TREND_PULLBACK:1", "source_opportunity_id": 1,
            "trend_fresh": True, "trend_feature_available_at": entry,
        }])
        result = attach_confirmation_features(candidates, cash, trend)
        self.assertTrue(result.loc[result.sleeve.eq(CASH_MOMENTUM), "cash_confirmed"].item())
        self.assertTrue(result.loc[result.sleeve.eq(TREND_PULLBACK), "trend_fresh"].item())

    def test_decision_availability_is_rowwise_latest_input(self):
        trend_entry = pd.Timestamp("2026-01-05T15:00:00Z")
        cash_entry = pd.Timestamp("2026-01-05T20:30:00Z")
        candidates = pd.DataFrame([
            {
                "candidate_id": "TREND_PULLBACK:1", "source_opportunity_id": 1,
                "sleeve": TREND_PULLBACK, "entry_time": trend_entry,
                "source_available_at": trend_entry - pd.Timedelta(minutes=1),
            },
            {
                "candidate_id": "CASH_MOMENTUM:2", "source_opportunity_id": 2,
                "sleeve": CASH_MOMENTUM, "entry_time": cash_entry,
                "source_available_at": cash_entry - pd.Timedelta(seconds=30),
            },
        ])
        cash = pd.DataFrame([{
            "candidate_id": "CASH_MOMENTUM:2", "source_opportunity_id": 2,
            "cash_confirmed": True, "cash_confirmation_reason": "confirmed",
            "cash_confirmation_available_at": cash_entry - pd.Timedelta(minutes=1),
        }])
        trend = pd.DataFrame([{
            "candidate_id": "TREND_PULLBACK:1", "source_opportunity_id": 1,
            "trend_fresh": True, "trend_feature_available_at": trend_entry,
        }])
        result = attach_confirmation_features(candidates, cash, trend)
        trend_decision = result.loc[
            result.sleeve.eq(TREND_PULLBACK), "decision_available_at"
        ].item()
        cash_decision = result.loc[
            result.sleeve.eq(CASH_MOMENTUM), "decision_available_at"
        ].item()
        self.assertEqual(trend_decision, trend_entry)
        self.assertEqual(cash_decision, cash_entry - pd.Timedelta(seconds=30))


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame([
            route_row(
                "TREND_PULLBACK:1", TREND_PULLBACK,
                "2026-01-05T14:00:00Z", "2026-01-05T14:05:00Z",
                regime="trend_normal_vol",
            ),
            route_row(
                "RANGE_REJECTION:2", RANGE_REJECTION,
                "2026-01-05T14:00:00Z", "2026-01-05T14:06:00Z",
                regime="balance_normal_vol",
            ),
            route_row(
                "CASH_MOMENTUM:3", CASH_MOMENTUM,
                "2026-01-05T20:30:00Z", "2026-01-05T21:00:00Z",
                regime="balance_normal_vol",
            ),
        ])

    def test_state_router_maps_sleeves_without_performance_learning(self):
        included, excluded = select_stream_candidates(self.rows, BASE_STATE)
        self.assertEqual(
            set(included.candidate_id),
            {"TREND_PULLBACK:1", "RANGE_REJECTION:2", "CASH_MOMENTUM:3"},
        )
        self.assertTrue(excluded.empty)

        wrong = self.rows.copy()
        wrong.loc[wrong.sleeve.eq(TREND_PULLBACK), "regime"] = "balance_high_vol"
        included, excluded = select_stream_candidates(wrong, BASE_STATE)
        self.assertNotIn("TREND_PULLBACK:1", set(included.candidate_id))
        self.assertEqual(
            excluded.loc[excluded.candidate_id.eq("TREND_PULLBACK:1"), "reason"].item(),
            "regime_mismatch",
        )

    def test_confirmation_streams_are_fixed_two_by_two_ablation(self):
        rows = self.rows.copy()
        rows.loc[rows.sleeve.eq(CASH_MOMENTUM), "cash_confirmed"] = False
        rows.loc[rows.sleeve.eq(TREND_PULLBACK), "trend_fresh"] = False
        expected = {
            ALWAYS_ON_CONTROL: 3,
            BASE_STATE: 3,
            CASH_CONFIRM: 2,
            FRESH_TREND: 2,
            BOTH_CONFIRM: 1,
        }
        for stream, count in expected.items():
            included, _ = select_stream_candidates(rows, stream)
            self.assertEqual(len(included), count, stream)

    def test_router_allows_exact_exit_reentry_and_uses_priority(self):
        routed, audit = route_candidates(self.rows)
        self.assertEqual(
            routed.candidate_id.tolist(),
            ["RANGE_REJECTION:2", "CASH_MOMENTUM:3"],
        )
        self.assertEqual(
            audit.loc[audit.candidate_id.eq("TREND_PULLBACK:1"), "reason"].item(),
            "simultaneous_lower_priority",
        )
        exact = pd.DataFrame([
            route_row("TREND_PULLBACK:a", TREND_PULLBACK, "2026-01-05T14:00Z", "2026-01-05T14:05Z"),
            route_row("TREND_PULLBACK:b", TREND_PULLBACK, "2026-01-05T14:05Z", "2026-01-05T14:10Z"),
        ])
        selected, _ = route_candidates(exact)
        self.assertEqual(len(selected), 2)

    def test_trend_daily_cap_counts_only_selected_trades(self):
        rows = []
        for index in range(5):
            entry = pd.Timestamp("2026-01-05T14:00Z") + pd.Timedelta(minutes=index * 5)
            rows.append(route_row(
                f"TREND_PULLBACK:{index}", TREND_PULLBACK,
                str(entry), str(entry + pd.Timedelta(minutes=1)),
            ))
        selected, audit = route_candidates(pd.DataFrame(rows), trend_daily_cap=3)
        self.assertEqual(len(selected), 3)
        self.assertEqual(int(audit.reason.eq("trend_daily_cap").sum()), 2)

    def test_reentry_delay_is_measured_from_first_known_flat(self):
        rows = pd.DataFrame([
            route_row("TREND_PULLBACK:a", TREND_PULLBACK, "2026-01-05T14:00Z", "2026-01-05T14:05Z"),
            route_row("TREND_PULLBACK:b", TREND_PULLBACK, "2026-01-05T14:09Z", "2026-01-05T14:10Z"),
            route_row("TREND_PULLBACK:c", TREND_PULLBACK, "2026-01-05T14:10Z", "2026-01-05T14:11Z"),
        ])
        selected, audit = route_candidates(rows, reentry_delay_minutes=5)
        self.assertEqual(selected.candidate_id.tolist(), ["TREND_PULLBACK:a", "TREND_PULLBACK:c"])
        self.assertEqual(
            audit.loc[audit.candidate_id.eq("TREND_PULLBACK:b"), "reason"].item(),
            "position_or_reentry_lock",
        )

    def test_daily_realized_stop_triggers_only_after_trade_closes(self):
        rows = pd.DataFrame([
            route_row(
                "TREND_PULLBACK:a", TREND_PULLBACK,
                "2026-01-05T14:00Z", "2026-01-05T14:05Z", net=-110,
            ),
            route_row(
                "TREND_PULLBACK:b", TREND_PULLBACK,
                "2026-01-05T14:05Z", "2026-01-05T14:06Z", net=50,
            ),
            route_row(
                "TREND_PULLBACK:c", TREND_PULLBACK,
                "2026-01-06T14:00Z", "2026-01-06T14:01Z", net=20,
            ),
        ])
        selected, audit = route_candidates(rows, daily_realized_stop=100)
        self.assertEqual(selected.candidate_id.tolist(), ["TREND_PULLBACK:a", "TREND_PULLBACK:c"])
        self.assertEqual(
            audit.loc[audit.candidate_id.eq("TREND_PULLBACK:b"), "reason"].item(),
            "daily_realized_stop",
        )

    def test_build_streams_keeps_primary_identity(self):
        trades, audits = build_predeclared_streams(self.rows)
        self.assertEqual(set(trades), {
            ALWAYS_ON_CONTROL, BASE_STATE, CASH_CONFIRM, FRESH_TREND, BOTH_CONFIRM,
        })
        self.assertEqual(set(audits), set(trades))


if __name__ == "__main__":
    unittest.main()

