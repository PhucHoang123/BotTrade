"""Statistical reports preserve losses, zero days and modeled path ordering."""
import unittest
from reversal_metrics import win_interval, net_metrics, session_uncertainty, screen


def trade(day, net, risk_r, entry='2025-01-02T12:00:00+00:00'):
    return dict(ny_session=day, net_dollars=net, r_multiple=risk_r, entry_time=entry,
                elapsed_minutes=1, commission_dollars=2, slippage_dollars=2)


class ReversalMetricsTests(unittest.TestCase):
    def test_wilson_interval_handles_all_loss_all_win_and_empty(self):
        self.assertEqual(win_interval(0, 0), (None, None))
        low, high = win_interval(0, 100)
        self.assertAlmostEqual(low, 0.)
        self.assertAlmostEqual(high, 3.6993498207)
        low, high = win_interval(100, 100)
        self.assertAlmostEqual(low, 96.3006501793)
        self.assertAlmostEqual(high, 100.)

    def test_net_win_loss_breakeven_denominator_and_average_loss(self):
        metrics = net_metrics([trade('2025-01-02', 8, .8), trade('2025-01-02', -12, -1.2),
                               trade('2025-01-03', 0, 0)])
        self.assertEqual((metrics['wins'], metrics['losses'], metrics['breakevens']), (1, 1, 1))
        self.assertEqual(metrics['average_win'], 8)
        self.assertEqual(metrics['average_loss'], -12)
        low, high = win_interval(1, 3)
        self.assertEqual((metrics['win_rate_ci_low'], metrics['win_rate_ci_high']), (low, high))

    def test_session_bootstrap_preserves_intraday_drawdown_order(self):
        trades = [trade('2025-01-02', 10, 1.)]
        path = [dict(ny_session='2025-01-02', equity=value) for value in (25000, 25030, 24980, 25010)]
        result = session_uncertainty(trades, path, {'2025-01-02'}, draws=50)
        self.assertEqual((result['marked_dd_ci_low'], result['marked_dd_ci_high']), (50., 50.))
        self.assertEqual((result['expectancy_dollars_ci_low'], result['expectancy_dollars_ci_high']), (10., 10.))
        self.assertEqual((result['session_win_rate_ci_low'], result['session_win_rate_ci_high']), (100., 100.))

    def test_repeated_sessions_compose_drawdown_across_loss_days(self):
        trades = [trade('2025-01-02', -10, -1.), trade('2025-01-03', -10, -1.)]
        path = [dict(ny_session=day, equity=value) for day, values in
                [('2025-01-02', [25000, 25005, 24990]), ('2025-01-03', [24990, 24995, 24980])]
                for value in values]
        result = session_uncertainty(trades, path, {'2025-01-02', '2025-01-03'}, draws=50)
        self.assertEqual((result['marked_dd_ci_low'], result['marked_dd_ci_high']), (25., 25.))
        self.assertEqual((result['expectancy_r_ci_low'], result['expectancy_r_ci_high']), (-1., -1.))

    def test_sparse_positive_validation_is_low_sample_not_validation_proof(self):
        trades = [trade('2025-01-02', 8, .8), trade('2025-01-03', 8, .8)]
        result = screen(trades, 'completed')
        self.assertTrue(result['screening_pass'])
        self.assertIn('LOW SAMPLE', result['assessment'])
        self.assertFalse(screen(trades, 'failed_data')['screening_pass'])
        self.assertIn('no validation trades', screen([], 'completed')['assessment'])


if __name__ == '__main__':
    unittest.main()
