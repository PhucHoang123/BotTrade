"""Selection and aggregation checks for the paired scaling experiment."""
import unittest

import pandas as pd

from run_buffer_scaling import build_pairs, select_two_safest, summarize


class BufferScalingRunnerTests(unittest.TestCase):
    def test_safety_selection_requires_zero_failures_then_uses_worst_drawdown(self):
        rows = []
        specs = {'R14': ('blown', 100), 'R15': ('unfinished', 640),
                 'R17': ('unfinished', 425), 'R19': ('unfinished', 935)}
        for year in (2025, 2026):
            for strategy, (status, drawdown) in specs.items():
                rows.append(dict(condition='loosened', year=year, strategy=strategy,
                                 outcome=status, max_marked_drawdown=drawdown))
        selected, ranking = select_two_safest(pd.DataFrame(rows))
        self.assertEqual(selected, ['R17', 'R15'])
        self.assertEqual(ranking[-1]['strategy'], 'R14')

    def test_summary_keeps_blow_halt_and_scaled_activity_separate(self):
        common = dict(year=2026, strategy='R15', condition='banked_scale',
                      unfinished_no_trades=0, invalid_data=0)
        rows = [dict(common, outcome='blown', trades=2, winning_trades=1,
                     gross_profit=100., gross_loss=50., net_pnl=50.,
                     max_marked_drawdown=900., higher_tier_entries=1,
                     quantity_above_flat_same_state_entries=1, base_entries=1,
                     gain_250_entries=1, gain_500_entries=0, gain_1000_entries=0,
                     maximum_contracts=6, skipped_risk=2),
                dict(common, outcome='floor_halt', trades=1, winning_trades=0,
                     gross_profit=0., gross_loss=25., net_pnl=-25.,
                     max_marked_drawdown=800., higher_tier_entries=0,
                     quantity_above_flat_same_state_entries=0, base_entries=1,
                     gain_250_entries=0, gain_500_entries=0, gain_1000_entries=0,
                     maximum_contracts=5, skipped_risk=1)]
        result = summarize(rows)[0]
        self.assertEqual((result['blows'], result['account_halts'],
                          result['practical_failures']), (1, 1, 2))
        self.assertEqual((result['accounts_higher_tier'], result['higher_tier_entries']), (1, 1))
        self.assertEqual((result['accounts_quantity_above_flat_same_state'],
                          result['quantity_above_flat_same_state_entries']), (1, 1))
        self.assertAlmostEqual(result['trade_win_rate'], 100/3)
        self.assertAlmostEqual(result['profit_factor'], 100/75)

    def test_pairs_require_and_compare_the_same_account_keys(self):
        rows = []
        for condition, pnl, drawdown, trades in (
                ('flat_loosened', 10., 100., 2), ('banked_scale', 30., 120., 3)):
            rows.append(dict(year=2025, strategy='R17', account=1, condition=condition,
                             first_morning='2025-01-02', last_morning='2025-04-02',
                             outcome='unfinished', net_pnl=pnl,
                             max_marked_drawdown=drawdown, trades=trades,
                             higher_tier_entries=int(condition == 'banked_scale'),
                             quantity_above_flat_same_state_entries=int(
                                 condition == 'banked_scale')))
        pair = build_pairs(rows)[0]
        self.assertEqual((pair['pnl_change'], pair['drawdown_change']), (20., 20.))
        self.assertEqual((pair['higher_tier_entries'],
                          pair['quantity_above_flat_same_state_entries']), (1, 1))


if __name__ == '__main__':
    unittest.main()
