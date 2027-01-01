"""Evaluation cohorts preserve hard rules, chronological outcomes and fresh state."""
import unittest
import numpy as np
import pandas as pd
from eval_accounts import (BankedProfitScalingRiskPolicy, EvaluationStressRiskPolicy,
                           account_windows, account_candidate, shared_stream_factory, outcome)
from position_risk import RiskPolicy, HigherStartRiskPolicy
from suite_engine import ExecutionData, run_candidate
from tests.test_suite_engine import minute_frame, candidate
from tests.test_locked_floor_risk import profitable_fixture
from tests.test_reversal_a import shock_market, range_market
from tests.test_reversal_b import r17_market
from tests.test_candidate_b import bars
from reversal_a import build_r14, build_r19
from reversal_b import build_r17


class EvaluationPolicyTests(unittest.TestCase):
    def test_banked_profit_tiers_use_only_session_start_closed_profit(self):
        policy = BankedProfitScalingRiskPolicy()
        expected = [(24999, 'base', .01, None, 300., 5),
                    (25249.99, 'base', .01, None, 300., 5),
                    (25250, 'gain_250', .0125, .30, 350., 6),
                    (25500, 'gain_500', .015, .35, 400., 7),
                    (26000, 'gain_1000', .02, .40, 500., 8)]
        for session_start, name, equity_fraction, allowance_fraction, daily_loss, cap in expected:
            with self.subTest(session_start=session_start):
                tier = policy.tier(session_start)
                self.assertEqual((tier['name'], tier['equity_fraction'], tier['allowance_fraction'],
                                  tier['daily_loss'], tier['max_contracts']),
                                 (name, equity_fraction, allowance_fraction, daily_loss, cap))
                self.assertEqual(policy.daily_loss_limit(session_start, 24000), daily_loss)
        self.assertEqual(policy.settings()['profile'], 'banked_profit_scale')
        with self.assertRaises(ValueError):
            BankedProfitScalingRiskPolicy(starting_equity=0)
        with self.assertRaises(ValueError):
            BankedProfitScalingRiskPolicy(max_contracts=6)

    def test_banked_profit_base_exactly_matches_flat_loosened_policy(self):
        flat, scaled = EvaluationStressRiskPolicy(), BankedProfitScalingRiskPolicy()
        cases = [(25000, 24000, 25000, 5.7, 1, .1),
                 (24750, 24000, 25000, 5.7, 1, .1),
                 (24040, 24000, 24040, 5.7, 1, .1),
                 (25249, 24249, 25249, .1, 1, .3)]
        for arguments in cases:
            with self.subTest(arguments=arguments):
                self.assertEqual(flat.size(*arguments), scaled.size(*arguments))

    def test_banked_profit_base_produces_the_same_account_path(self):
        frame = minute_frame()
        spec = candidate(frame)
        flat = run_candidate(ExecutionData(frame), dict(spec), mode='protected',
                             risk_policy=EvaluationStressRiskPolicy())
        scaled = run_candidate(ExecutionData(frame), dict(spec), mode='protected',
                               risk_policy=BankedProfitScalingRiskPolicy())
        self.assertLess(scaled['final_equity'], 25250)
        self.assertEqual(outcome(flat), outcome(scaled))
        self.assertEqual(flat['final_equity'], scaled['final_equity'])
        self.assertEqual(flat['max_marked_drawdown'], scaled['max_marked_drawdown'])
        fields = ('entry_time', 'exit_time', 'entry_price', 'exit_price', 'quantity',
                  'exit_reason', 'gross_dollars', 'net_dollars', 'planned_stop_loss')
        self.assertEqual([{key: trade[key] for key in fields} for trade in flat['trades']],
                         [{key: trade[key] for key in fields} for trade in scaled['trades']])

    def test_banked_profit_sizing_scales_and_shrinks_with_allowance(self):
        policy = BankedProfitScalingRiskPolicy()
        # $60 modeled loss per contract; the allowance fraction binds every tier.
        cases = [(25000, 24000, 25000, 4, 250.),
                 (25250, 24250, 25250, 5, 300.),
                 (25500, 24500, 25500, 5, 350.),
                 (26000, 25000, 26000, 6, 400.)]
        for equity, threshold, session_start, quantity, budget in cases:
            with self.subTest(session_start=session_start):
                self.assertEqual(policy.size(equity, threshold, session_start, 5.7, 1, .1)[:2],
                                 (quantity, budget))
        # A profitable tier cannot override depleted hard-floor room.
        self.assertEqual(policy.size(25000, 24950, 25250, 5.7, 1, .1)[:2], (0, 15.))

    def test_banked_profit_tier_is_frozen_for_each_session(self):
        frame, spec, _ = profitable_fixture(days=8)
        result = run_candidate(ExecutionData(frame), spec, mode='protected',
                               risk_policy=BankedProfitScalingRiskPolicy())
        self.assertIsNone(result['breach'])
        phases = {}
        for trade in result['trades']:
            phases.setdefault(trade['ny_session'], set()).add(trade['risk_phase'])
            self.assertEqual(trade['daily_loss_limit_at_entry'],
                             BankedProfitScalingRiskPolicy().tier(
                                 25000+trade['banked_profit_at_session_start'])['daily_loss'])
        self.assertTrue(all(len(values) == 1 for values in phases.values()))
        self.assertEqual(result['trades'][0]['risk_phase'], 'banked_profit_base')
        self.assertTrue(any(t['risk_phase'] == 'banked_profit_gain_250' for t in result['trades']))
        self.assertTrue(any(t['risk_phase'] == 'banked_profit_gain_1000' for t in result['trades']))

    def test_only_stress_profile_removes_allowance_cap_and_buffer(self):
        policy = EvaluationStressRiskPolicy()
        q, budget, unit = policy.size(25000, 24000, 25000, 5.7, 1, .1)
        self.assertEqual((q, budget, unit), (4, 250., 60.))
        # Planned risk can exceed remaining allowance; unchanged hard floor must stop it.
        q, budget, unit = policy.size(24040, 24000, 24040, 5.7, 1, .1)
        self.assertEqual(q, 4)
        self.assertGreater(q*unit, 40)
        self.assertEqual(HigherStartRiskPolicy().size(24040, 24000, 24040, 5.7, 1, .1)[0], 0)
        with self.assertRaises(ValueError):
            RiskPolicy(account_buffer=0)
        self.assertIsNone(policy.settings()['allowance_fraction'])

    def test_contract_and_daily_caps_still_apply_without_forcing_a_lot(self):
        policy = EvaluationStressRiskPolicy()
        self.assertEqual(policy.size(25000, 24000, 25000, .1, 1, .1)[0], 5)
        self.assertEqual(policy.size(25000, 24000, 25000, 25., 1, .1)[0], 0)
        self.assertEqual(policy.size(24750, 24000, 25000, 5.7, 1, .1)[:2], (0, 50.))
        self.assertEqual(policy.size(24000, 24000, 24000, .1, 1, .1)[0], 0)

    def test_hard_breach_on_gap_remains_a_blow_not_a_buffer_halt(self):
        frame = minute_frame()
        frame.loc[frame.index[2], ['open', 'high', 'low', 'close']] = [1970, 1971, 1969, 1970]
        result = run_candidate(ExecutionData(frame), candidate(frame, stops=[1994.4]),
                               mode='protected', risk_policy=EvaluationStressRiskPolicy())
        self.assertEqual(outcome(result), 'blown')
        self.assertEqual(result['breach']['threshold'], 24000)
        self.assertLess(result['final_equity'], 24000)
        self.assertEqual(result['trades'][0]['quantity'], 4)

    def test_eod_trail_and_final_floor_cap_are_identical_for_same_cash_path(self):
        frame, spec, _ = profitable_fixture(days=40)
        old = run_candidate(ExecutionData(frame), dict(spec), mode='protected',
                            risk_policy=HigherStartRiskPolicy(max_contracts=1))
        new = run_candidate(ExecutionData(frame), dict(spec), mode='protected',
                            risk_policy=EvaluationStressRiskPolicy(max_contracts=1))
        self.assertEqual(old['final_equity'], new['final_equity'])
        self.assertEqual(new['loss_threshold'], 25100)
        self.assertEqual(old['loss_threshold'], new['loss_threshold'])
        self.assertEqual([m['loss_threshold'] for m in old['marks']], [m['loss_threshold'] for m in new['marks']])


class EvaluationExecutionTests(unittest.TestCase):
    def test_closed_target_ends_account_and_default_keeps_trading(self):
        frame, spec, _ = profitable_fixture(days=3)
        policy = EvaluationStressRiskPolicy(max_contracts=1)
        whole = run_candidate(ExecutionData(frame), dict(spec), mode='protected', risk_policy=policy)
        stopped = run_candidate(ExecutionData(frame), dict(spec), mode='protected', risk_policy=policy, profit_target=25020.)
        self.assertEqual(len(whole['trades']), 6)
        self.assertEqual(len(stopped['trades']), 2)
        self.assertEqual(stopped['status'], 'target_reached')
        self.assertEqual(outcome(stopped), 'target_reached')
        self.assertIsNone(stopped['stop_time'])
        self.assertIsNotNone(stopped['target_reached_time'])
        self.assertEqual(stopped['final_equity'], 25038)
        self.assertEqual(stopped['trades'], whole['trades'][:2])

    def test_target_uses_net_closed_cash_not_gross_or_open_profit(self):
        frame = minute_frame()
        frame.loc[frame.index[2], 'high'] = 2005.
        spec = candidate(frame)
        result = run_candidate(ExecutionData(frame), spec, profit_target=25040.)
        self.assertEqual(result['final_equity'], 25039)
        self.assertFalse(result['target_reached'])
        frame.loc[frame.index[2], 'high'] = 2004.
        result = run_candidate(ExecutionData(frame), dict(spec), profit_target=25030.)
        self.assertEqual(result['status'], 'failed_data')
        self.assertFalse(result['target_reached'])

    def test_shared_data_window_matches_validated_constructor_and_reindexes_sessions(self):
        frame = minute_frame('2024-10-31 21:55', periods=20)
        data = ExecutionData(frame)
        view = data.window(frame.index[6], frame.index[15])
        expected = ExecutionData(frame.iloc[6:15])
        for field in ('ns', 'ohlc', 'ids', 'dates', 'clock', 'sessions', 'session_events'):
            np.testing.assert_array_equal(getattr(view, field), getattr(expected, field))
        self.assertTrue(np.shares_memory(view.ohlc, data.ohlc))
        self.assertEqual(view.session_event_set, {0})
        with self.assertRaises(ValueError):
            data.window(frame.index[1], frame.index[1])

    def test_account_configuration_and_stream_state_are_not_shared(self):
        spec = build_r14(shock_market())
        shared = shared_stream_factory(spec)
        first, second = shared['signal_stream_factory'](), shared['signal_stream_factory']()
        first.diagnostics['fake'] += 1
        first.arm = {'only': 'first'}
        self.assertIsNone(second.arm)
        self.assertNotIn('fake', second.diagnostics)
        self.assertIs(first.values, second.values)
        window = dict(start=spec['signals'].index[0], end=spec['signals'].index[-1]+pd.Timedelta(minutes=1))
        cloned = account_candidate(shared, window, loosen=True)
        cloned['config']['parameters']['test'] = True
        self.assertNotIn('test', spec['config']['parameters'])
        self.assertFalse(cloned['config']['one_per_direction'])

    def test_floor_halts_and_unfinished_accounts_are_not_reported_as_passes(self):
        base = dict(status='completed', breach=None, permanently_disabled=False, trades=[])
        self.assertEqual(outcome(base), 'unfinished_no_trades')
        self.assertEqual(outcome(dict(base, permanently_disabled=True)), 'floor_halt')
        self.assertEqual(outcome(dict(base, trades=[{}])), 'unfinished')
        self.assertEqual(outcome(dict(base, status='failed_data')), 'invalid_data')


class EvaluationCohortTests(unittest.TestCase):
    def test_100_distinct_equal_horizons_never_cross_the_year(self):
        coverage = pd.DataFrame({'date': pd.bdate_range('2025-01-01', periods=200).strftime('%Y-%m-%d'), 'eligible': True})
        starts = account_windows(coverage, 2025)
        self.assertEqual(len(starts), 100)
        self.assertEqual(len({s['first_morning'] for s in starts}), 100)
        self.assertTrue(all(len(s['eligible_dates']) == 60 for s in starts))
        self.assertTrue(all(s['first_morning'].startswith('2025') and s['last_morning'].startswith('2025') for s in starts))
        self.assertEqual(starts[-1]['last_morning'], coverage.date.iloc[-1])
        self.assertLess(starts[1]['start'], starts[0]['end'])  # explicitly overlapping, not independent

    def test_insufficient_distinct_starts_are_rejected_not_duplicated(self):
        coverage = pd.DataFrame({'date': pd.bdate_range('2026-01-01', periods=120).strftime('%Y-%m-%d'), 'eligible': True})
        with self.assertRaises(ValueError):
            account_windows(coverage, 2026)

    def test_r19_repeat_variant_adds_new_events_and_preserves_original_default(self):
        market = range_market(london=True)
        frame = market['5m']
        frame.loc[frame.index[4], ['open', 'high', 'low', 'close']] = [103, 106, 102, 105]
        frame.loc[frame.index[5], ['open', 'high', 'low', 'close']] = [104, 105, 102, 103]
        original = build_r19(market)
        repeated = build_r19(market, repeat_events=True)
        self.assertEqual(len(original['signals']), 1)
        self.assertEqual(len(repeated['signals']), 2)
        self.assertEqual(original['config']['entry_end_minute'], 930)
        self.assertEqual(repeated['config']['entry_end_minute'], 945)
        self.assertTrue(repeated['signals'].one_attempt_key.is_unique)

    def test_r17_requires_a_fresh_rejection_and_three_bar_cooldown(self):
        market = r17_market()
        frame = market['5m']
        extra = bars(pd.date_range(frame.index[-1]+pd.Timedelta(minutes=5), periods=3, freq='5min'))
        extra[['open', 'high', 'low', 'close']] = [12., 13.5, 11., 12.]
        extra['atr14'] = 1.
        extra.loc[extra.index[-1], ['open', 'high', 'low', 'close']] = [10.2, 11., 10.1, 10.5]
        market['5m'] = pd.concat([frame, extra])
        original = build_r17(market)
        repeated = build_r17(market, repeat_events=True)
        self.assertEqual(len(original['signals']), 1)
        self.assertEqual(len(repeated['signals']), 2)
        self.assertEqual(repeated['signals'].index[-1]-repeated['signals'].index[0], pd.Timedelta(minutes=15))


if __name__ == '__main__':
    unittest.main()
