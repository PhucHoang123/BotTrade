import unittest

import pandas as pd

from random_controls import compose_marked_drawdown, run_matched_controls, selection_metrics


def outcome(day, side, net, low, high):
    return dict(date=day, side=side, net_dollars=net, path_low=low,
                path_high=high, path_internal_drawdown=high-low,
                path_end=net, r_multiple=net/10, commission_dollars=2,
                slippage_dollars=2, exit_reason="synthetic")


class RandomControlTests(unittest.TestCase):
    def setUp(self):
        self.days = ["2025-01-02", "2025-01-03", "2025-02-03", "2025-02-04"]
        rows = []
        for i, day in enumerate(self.days):
            rows.append(outcome(day, 1, 10+i, -4, 12+i))
            rows.append(outcome(day, -1, -8-i, -10-i, 3))
        self.outcomes = pd.DataFrame(rows)
        self.opportunities = pd.DataFrame({"date": self.days, "segment": [1, 1, 2, 2]})
        self.actual = pd.DataFrame({"date": [self.days[0], self.days[2]], "side": [1, 1]})
        self.observed = {"full": selection_metrics([
            self.outcomes.loc[(self.outcomes.date == day) & (self.outcomes.side == 1)].iloc[0].to_dict()
            for day in self.actual.date])}

    def test_drawdown_composes_intraday_blocks(self):
        blocks = [(5, -2, 7, 4), (3, -6, 9, -5)]
        # The second block's internal peak-to-trough path is the binding loss.
        self.assertEqual(compose_marked_drawdown(blocks), 9)

    def test_metrics_include_losing_streak_and_marked_path(self):
        rows = [outcome("2025-01-01", 1, 5, -2, 7),
                outcome("2025-01-02", -1, -4, -6, 1),
                outcome("2025-01-03", -1, -3, -5, 0)]
        metrics = selection_metrics(rows)
        self.assertEqual(metrics["trades"], 3)
        self.assertEqual(metrics["net_pnl"], -2)
        self.assertEqual(metrics["longest_losing_streak"], 2)
        self.assertGreaterEqual(metrics["max_marked_drawdown"], 9)

    def test_controls_are_deterministic_and_match_trade_counts(self):
        args = (self.outcomes, self.actual, self.opportunities,
                {"full": set(self.days)}, self.observed)
        a_draws, a_summary = run_matched_controls(*args, draws=30, master_seed=7)
        b_draws, b_summary = run_matched_controls(*args, draws=30, master_seed=7)
        pd.testing.assert_frame_equal(a_draws, b_draws)
        pd.testing.assert_frame_equal(a_summary, b_summary)
        self.assertEqual(set(a_draws.control), {"exact_time_coin", "random_entry_coin"})
        self.assertTrue((a_draws.trades == 2).all())
        self.assertEqual(len(a_draws), 60)
        net = a_summary.loc[a_summary.metric.eq("net_pnl")]
        self.assertTrue(net.empirical_one_sided_p.between(0, 1).all())

    def test_bucket_matching_rejects_dates_outside_pool(self):
        actual = pd.DataFrame({"date": ["2025-03-01"], "side": [1]})
        with self.assertRaisesRegex(ValueError, "outside opportunity"):
            run_matched_controls(self.outcomes, actual, self.opportunities,
                                 {"full": set(self.days) | {"2025-03-01"}},
                                 {"full": {}}, draws=1)


if __name__ == "__main__":
    unittest.main()
