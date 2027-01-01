import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from experiments.mnq_adaptive_deck import (
    CASH_MOMENTUM,
    LEVEL_SWEEP,
    NO_TRADE,
    RANGE_REJECTION,
    TREND_PULLBACK,
    attach_regimes,
    build_daily_regimes,
    build_monthly_plan_cells,
    build_monthly_plans,
    route_adaptive_deck,
)


NY = "America/New_York"


def daily_bars(count=75, start="2025-01-02"):
    dates = pd.bdate_range(start, periods=count)
    increments = np.resize(np.array([1.0, .5, 1.5, -.25]), count)
    close = 100.0 + np.cumsum(increments)
    available = [
        (date.tz_localize(NY) + pd.Timedelta(hours=17)).tz_convert("UTC")
        for date in dates
    ]
    return pd.DataFrame({
        "session_date": dates.strftime("%Y-%m-%d"),
        "available_at": available,
        "open": close - .25,
        "high": close + 1.0,
        "low": close - 1.0,
        "close": close,
        "eligible": True,
    })


def raw_candidate(identifier, sleeve, entry, exit_time=None, net=6.0):
    entry = pd.Timestamp(entry)
    if entry.tzinfo is None:
        entry = entry.tz_localize("UTC")
    else:
        entry = entry.tz_convert("UTC")
    if exit_time is None:
        exit_stamp = entry + pd.Timedelta(minutes=5)
    else:
        exit_stamp = pd.Timestamp(exit_time)
        if exit_stamp.tzinfo is None:
            exit_stamp = exit_stamp.tz_localize("UTC")
        else:
            exit_stamp = exit_stamp.tz_convert("UTC")
    return {
        "candidate_id": identifier,
        "sleeve": sleeve,
        "entry_time": entry,
        "source_available_at": entry,
        "exit_time": exit_stamp,
        "net_dollars": net,
    }


def attached_candidate(
    identifier,
    sleeve,
    local_date,
    regime,
    net=6.0,
    *,
    local_clock="10:00",
    exit_time=None,
):
    entry = pd.Timestamp(f"{local_date} {local_clock}", tz=NY).tz_convert("UTC")
    row = raw_candidate(identifier, sleeve, entry, exit_time=exit_time, net=net)
    row.update({
        "regime": regime,
        "regime_available_at": entry - pd.Timedelta(hours=12),
        "regime_session_date": (
            pd.Timestamp(local_date) - pd.Timedelta(days=1)
        ).strftime("%Y-%m-%d"),
        "efficiency_ratio_20": .5,
        "volatility_ratio": 1.2,
        "entry_session_date": local_date,
    })
    return row


def plan_row(year, month, regime, sleeve, score, mode="guarded"):
    local = pd.Timestamp(year=year, month=month, day=1, tz=NY)
    return {
        "plan_time": local.tz_convert("UTC"),
        "plan_year": year,
        "plan_month": month,
        "regime": regime,
        "mode": mode,
        "selected_sleeve": sleeve,
        "score": score,
    }


class DailyRegimeTests(unittest.TestCase):
    def test_features_are_prefix_invariant(self):
        source = daily_bars()
        full = build_daily_regimes(source)
        prefix = build_daily_regimes(source.iloc[:68])
        assert_frame_equal(
            full.iloc[:68].reset_index(drop=True),
            prefix.reset_index(drop=True),
            check_dtype=True,
        )
        self.assertTrue(full.iloc[:59].regime.eq("unknown").all())
        self.assertNotEqual(full.iloc[59].regime, "unknown")

    def test_attachment_uses_strictly_prior_feature(self):
        features = pd.DataFrame([
            {
                "session_date": "2025-01-02",
                "available_at": "2025-01-02T22:00:00Z",
                "efficiency_ratio_20": .50,
                "volatility_ratio": 1.2,
                "regime": "trend_high_vol",
            },
            {
                "session_date": "2025-01-03",
                "available_at": "2025-01-03T22:00:00Z",
                "efficiency_ratio_20": .10,
                "volatility_ratio": .9,
                "regime": "balance_normal_vol",
            },
        ])
        candidates = pd.DataFrame([
            raw_candidate(1, TREND_PULLBACK, "2025-01-03T22:00:00Z"),
            raw_candidate(2, RANGE_REJECTION, "2025-01-03T22:00:01Z"),
        ])
        attached = attach_regimes(candidates, features).set_index("candidate_id")
        self.assertEqual(attached.loc[1, "regime"], "trend_high_vol")
        self.assertEqual(attached.loc[2, "regime"], "balance_normal_vol")
        self.assertTrue(
            (attached.regime_available_at < attached.entry_time).all()
        )

    def test_future_candidate_source_is_rejected(self):
        candidate = raw_candidate(1, TREND_PULLBACK, "2025-01-03T15:00:00Z")
        candidate["source_available_at"] = pd.Timestamp("2025-01-03T15:00:01Z")
        with self.assertRaisesRegex(ValueError, "after entry_time"):
            attach_regimes(pd.DataFrame([candidate]), pd.DataFrame(columns=[
                "session_date", "available_at", "efficiency_ratio_20",
                "volatility_ratio", "regime",
            ]))

    def test_ineligible_session_blocks_stale_regime_and_roll_jump(self):
        source = daily_bars(66)
        source.loc[64, "eligible"] = False
        control = source.copy()
        # Simulate the first eligible bar after a contract-roll exclusion.  Its
        # own range is unchanged, while every price is 1,000 points higher.
        shifted = source.copy()
        shifted.loc[65, ["open", "high", "low", "close"]] += 1000.0

        features = build_daily_regimes(shifted)
        control_features = build_daily_regimes(control)
        self.assertEqual(len(features), len(shifted))
        marker = features.iloc[64]
        after_gap = features.iloc[65]
        self.assertEqual(marker.regime, "unknown")
        self.assertTrue(pd.isna(marker.efficiency_ratio_20))
        self.assertTrue(pd.isna(marker.volatility_ratio))
        self.assertAlmostEqual(float(after_gap.true_range), 2.0)
        self.assertAlmostEqual(
            float(after_gap.efficiency_ratio_20),
            float(control_features.iloc[65].efficiency_ratio_20),
        )

        entry = pd.Timestamp(source.loc[64, "available_at"]) + pd.Timedelta(seconds=1)
        candidate = pd.DataFrame([
            raw_candidate(99, TREND_PULLBACK, entry)
        ])
        attached = attach_regimes(candidate, features).iloc[0]
        self.assertEqual(attached.regime, "unknown")
        self.assertEqual(
            attached.regime_available_at,
            pd.Timestamp(source.loc[64, "available_at"]),
        )


class MonthlyPlanTests(unittest.TestCase):
    def test_month_boundary_exit_is_strictly_purged(self):
        january_dates = pd.bdate_range("2025-01-02", periods=13).strftime("%Y-%m-%d")
        rows = [
            attached_candidate(i, TREND_PULLBACK, date, "trend_high_vol")
            for i, date in enumerate(january_dates[:12])
        ]
        boundary = pd.Timestamp("2025-02-01 00:00", tz=NY).tz_convert("UTC")
        rows.append(attached_candidate(
            12,
            TREND_PULLBACK,
            january_dates[12],
            "trend_high_vol",
            exit_time=boundary,
        ))
        rows.append(attached_candidate(
            99, TREND_PULLBACK, "2025-02-03", "trend_high_vol"
        ))
        candidates = pd.DataFrame(rows)
        eligible = list(january_dates) + ["2025-02-03"]

        cells = build_monthly_plan_cells(candidates, eligible)
        feb_cell = cells.loc[
            cells.plan_month.eq(2)
            & cells.regime.eq("trend_high_vol")
            & cells.sleeve.eq(TREND_PULLBACK)
        ].iloc[0]
        self.assertEqual(int(feb_cell.sample_trades), 12)
        # Baseline outcomes already include $2 round trip.  A $3 total-cost
        # stress removes one additional dollar from each of 12 trades.
        self.assertAlmostEqual(float(feb_cell.net_dollars), 72.0)
        self.assertAlmostEqual(float(feb_cell.stress_net_dollars), 60.0)
        self.assertTrue(bool(feb_cell.guard_ok))

        plans = build_monthly_plans(candidates, eligible)
        feb_guarded = plans.loc[
            plans.plan_month.eq(2)
            & plans.regime.eq("trend_high_vol")
            & plans["mode"].eq("guarded")
        ].iloc[0]
        self.assertEqual(feb_guarded.selected_sleeve, TREND_PULLBACK)
        self.assertEqual(int(feb_guarded.sample_trades), 12)

    def test_calendar_year_reset_excludes_prior_december(self):
        december_dates = pd.bdate_range("2025-12-01", periods=12).strftime("%Y-%m-%d")
        rows = [
            attached_candidate(i, CASH_MOMENTUM, date, "trend_normal_vol")
            for i, date in enumerate(december_dates)
        ]
        rows.append(attached_candidate(
            100, CASH_MOMENTUM, "2026-01-05", "trend_normal_vol"
        ))
        candidates = pd.DataFrame(rows)
        plans = build_monthly_plans(
            candidates, list(december_dates) + ["2026-01-05"]
        )
        january = plans.loc[
            plans.plan_year.eq(2026)
            & plans.plan_month.eq(1)
            & plans.regime.eq("trend_normal_vol")
        ]
        self.assertEqual(set(january.selected_sleeve), {NO_TRADE})
        self.assertTrue(january.lookback_session_count.eq(0).all())

    def test_fixed_mapping_and_guarded_diagnostic_fallback(self):
        dates = pd.bdate_range("2025-01-02", periods=12).strftime("%Y-%m-%d")
        rows = []
        for i, date in enumerate(dates):
            # This attractive trend sleeve is forbidden in a balance regime.
            rows.append(attached_candidate(
                f"trend-{i}", TREND_PULLBACK, date, "balance_high_vol", net=100.0
            ))
            # Two dollars per trade has a positive baseline, but fails the
            # $3 total-cost stress (one dollar above baseline) and average gate.
            rows.append(attached_candidate(
                f"level-{i}", LEVEL_SWEEP, date, "balance_high_vol", net=.5
            ))
        rows.append(attached_candidate(
            "feb", LEVEL_SWEEP, "2025-02-03", "balance_high_vol", net=.5
        ))
        candidates = pd.DataFrame(rows)
        plans = build_monthly_plans(candidates, list(dates) + ["2025-02-03"])
        february = plans.loc[
            plans.plan_month.eq(2)
            & plans.regime.eq("balance_high_vol")
        ].set_index("mode")
        self.assertEqual(february.loc["guarded", "selected_sleeve"], NO_TRADE)
        self.assertEqual(
            february.loc["diagnostic", "selected_sleeve"], LEVEL_SWEEP
        )
        unknown = plans.loc[
            plans.plan_month.eq(2) & plans.regime.eq("unknown")
        ]
        self.assertEqual(set(unknown.selected_sleeve), {NO_TRADE})


class AdaptiveRoutingTests(unittest.TestCase):
    def test_dynamic_score_is_deterministic_and_position_is_exclusive(self):
        first = pd.Timestamp("2025-01-10T15:00:00Z")
        rows = [
            attached_candidate(
                "trend", TREND_PULLBACK, "2025-01-10", "trend_high_vol",
                local_clock="10:00",
                exit_time=first + pd.Timedelta(minutes=5),
            ),
            attached_candidate(
                "balance", LEVEL_SWEEP, "2025-01-10", "balance_high_vol",
                local_clock="10:00",
                exit_time=first + pd.Timedelta(minutes=3),
            ),
            attached_candidate(
                "busy", LEVEL_SWEEP, "2025-01-10", "balance_high_vol",
                local_clock="10:02",
                exit_time=first + pd.Timedelta(minutes=4),
            ),
            attached_candidate(
                "exact", LEVEL_SWEEP, "2025-01-10", "balance_high_vol",
                local_clock="10:03",
                exit_time=first + pd.Timedelta(minutes=4),
            ),
        ]
        candidates = pd.DataFrame(rows)
        plans = pd.DataFrame([
            plan_row(2025, 1, "trend_high_vol", TREND_PULLBACK, 2.0),
            plan_row(2025, 1, "balance_high_vol", LEVEL_SWEEP, 5.0),
        ])
        trades, audit = route_adaptive_deck(candidates, plans)
        self.assertEqual(list(trades.candidate_id), ["balance", "exact"])
        reasons = audit.set_index("candidate_id").reason
        self.assertEqual(reasons["trend"], "simultaneous_lower_score")
        self.assertEqual(reasons["busy"], "position_busy")
        self.assertEqual(reasons["exact"], "highest_plan_score")
        self.assertEqual(len(audit), len(candidates))

    def test_no_trade_plan_suppresses_candidate(self):
        candidate = attached_candidate(
            1, RANGE_REJECTION, "2025-01-10", "balance_normal_vol"
        )
        plans = pd.DataFrame([
            plan_row(2025, 1, "balance_normal_vol", NO_TRADE, np.nan)
        ])
        trades, audit = route_adaptive_deck(pd.DataFrame([candidate]), plans)
        self.assertTrue(trades.empty)
        self.assertEqual(audit.iloc[0].reason, "no_trade_plan")


if __name__ == "__main__":
    unittest.main()

