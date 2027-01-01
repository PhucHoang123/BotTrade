import unittest

import pandas as pd

from experiments.mnq_strategy_router import configured_candidates, route_candidates


def opportunity(identifier, stamp, family, **overrides):
    row = {
        "opportunity_id": identifier,
        "prospective_fill_time": stamp,
        "source_available_at": stamp,
        "family": family,
        "direction": "long",
        "volume_ratio": 1.2,
        "time_bucket": "NY middle",
        "trend_aligned": True,
    }
    row.update(overrides)
    return row


def outcomes_for(identifier):
    rows = []
    for horizon, target in ((15, 2.0), (10, 2.0)):
        rows.append({
            "opportunity_id": identifier,
            "horizon_minutes": horizon,
            "target_r": target,
            "exit_reason": "target",
            "elapsed_minutes": 0,
            "net_dollars": 4.0,
            "gross_dollars": 5.0,
            "commission_dollars": 1.0,
            "slippage_dollars": 1.0,
        })
    return rows


class MnqStrategyRouterTests(unittest.TestCase):
    def test_specific_regime_wins_simultaneous_conflict(self):
        stamp = "2025-01-02T14:00:00Z"
        opportunities = pd.DataFrame([
            opportunity(1, stamp, "TREND_PULLBACK"),
            opportunity(2, stamp, "LEVEL_SWEEP", direction="short"),
        ])
        outcomes = pd.DataFrame(sum((outcomes_for(i) for i in (1, 2)), []))
        candidates = configured_candidates(opportunities, outcomes)
        trades, audit = route_candidates(candidates)
        self.assertEqual(list(trades.family), ["LEVEL_SWEEP"])
        self.assertEqual(int(audit.disposition.eq("selected").sum()), 1)
        self.assertEqual(int(audit.reason.eq("simultaneous_lower_priority").sum()), 1)

    def test_position_busy_suppresses_until_known_flat(self):
        opportunities = pd.DataFrame([
            opportunity(1, "2025-01-02T14:00:00Z", "TREND_PULLBACK"),
            opportunity(2, "2025-01-02T14:00:00Z", "LEVEL_SWEEP", direction="short"),
            opportunity(3, "2025-01-02T14:01:00Z", "TREND_PULLBACK"),
        ])
        outcomes = pd.DataFrame(sum((outcomes_for(i) for i in (1, 2, 3)), []))
        # The selected level sweep is known flat at 14:01 after an intrabar exit,
        # so the 14:01 breakout may enter.
        candidates = configured_candidates(opportunities, outcomes)
        trades, _ = route_candidates(candidates)
        self.assertEqual(list(trades.opportunity_id), [2, 3])

        candidates.loc[candidates.opportunity_id.eq(2), "elapsed_minutes"] = 1
        candidates.loc[candidates.opportunity_id.eq(2), "position_free_at"] = pd.Timestamp(
            "2025-01-02T14:02:00Z"
        )
        trades, audit = route_candidates(candidates)
        self.assertEqual(list(trades.opportunity_id), [2])
        self.assertEqual(int(audit.reason.eq("position_busy").sum()), 1)

    def test_context_filters_are_applied_before_routing(self):
        stamp = "2025-01-02T14:00:00Z"
        opportunities = pd.DataFrame([
            opportunity(1, stamp, "TREND_PULLBACK", volume_ratio=.9),
            opportunity(2, stamp, "LEVEL_SWEEP", direction="long"),
        ])
        outcomes = pd.DataFrame(sum((outcomes_for(i) for i in (1, 2)), []))
        candidates = configured_candidates(opportunities, outcomes)
        self.assertTrue(candidates.empty)

    def test_future_source_is_rejected(self):
        opportunities = pd.DataFrame([
            opportunity(
                1, "2025-01-02T14:00:00Z", "TREND_PULLBACK",
                source_available_at="2025-01-02T14:01:00Z",
            )
        ])
        outcomes = pd.DataFrame(outcomes_for(1))
        with self.assertRaisesRegex(ValueError, "future information"):
            configured_candidates(opportunities, outcomes)


if __name__ == "__main__":
    unittest.main()
