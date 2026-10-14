import unittest
from unittest.mock import patch
from datetime import datetime,timedelta
from position_risk import RiskPolicy
from ict_backtest import run_ict_backtest
from report import build_report


def row(i,low=100,high=100,price=100,day=5):
    return dict(timestamp=(datetime(2026,10,day,2)+timedelta(minutes=i)).isoformat(),
                open=price,high=max(high,price),low=min(low,price),close=price)


class PositionRiskTests(unittest.TestCase):
    def test_initial_budget_and_integer_size_include_costs(self):
        q,budget,unit=RiskPolicy().size(25000,24000,25000,2,1,.1)
        self.assertEqual(budget,50)
        self.assertEqual(unit,23)
        self.assertEqual(q,2)
        self.assertLessEqual(q*unit,budget)

    def test_small_allowance_and_daily_room_reduce_size(self):
        policy=RiskPolicy()
        self.assertEqual(policy.size(24300,24000,24300,2,1,.1)[0],0)
        self.assertEqual(policy.size(24910,24000,25000,.1,1,.1)[0],2)
        self.assertEqual(policy.size(24200,24000,24200,.1,1,.1)[0],0)

    def test_wide_stop_skips_and_cap_limits(self):
        self.assertEqual(RiskPolicy().size(25000,24000,25000,10,1,.1)[0],0)
        policy=RiskPolicy(equity_fraction=1,allowance_fraction=1,daily_loss=1000)
        self.assertEqual(policy.size(25000,24000,25000,.1,1,.1)[0],20)

    def test_invalid_policy_rejected(self):
        for kwargs in ({'equity_fraction':0},{'allowance_fraction':float('nan')},
                       {'daily_loss':-1},{'account_buffer':1000},{'max_contracts':True}):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):RiskPolicy(**kwargs)


class ProtectedIctTests(unittest.TestCase):
    def run_mock(self,rows,signals,policy=None,**kwargs):
        with patch('ict_backtest.IctSetup.on_close',side_effect=signals):
            return run_ict_backtest(rows,unlimited_entries=True,risk_policy=policy or RiskPolicy(),**kwargs)

    def test_reentry_and_two_contract_accounting(self):
        rows=[row(0),row(1,low=97),row(2,low=97)]
        result=self.run_mock(rows,[dict(side=1,stop=98.1),dict(side=1,stop=98.1),None])
        self.assertEqual(len(result['trades']),2)
        self.assertTrue(all(t['quantity']==2 for t in result['trades']))
        self.assertAlmostEqual(sum(t['net_dollars'] for t in result['trades']),-92)
        self.assertAlmostEqual(result['risk']['final_marked_equity'],24908)
        for trade in result['trades']:self.assertLessEqual(trade['planned_stop_loss'],trade['risk_budget']+1e-8)

    def test_risk_too_wide_is_skipped(self):
        result=self.run_mock([row(0),row(1)],[dict(side=1,stop=90),None])
        self.assertEqual(result['trades'],[])
        self.assertEqual(result['diagnostics']['skipped_risk'],1)

    def test_daily_stop_resets_next_futures_session(self):
        policy=RiskPolicy(daily_loss=46)
        rows=[row(0),row(1,low=97),row(2),row(0,day=6),row(1,low=97,day=6)]
        signals=[dict(side=1,stop=98.1),None,dict(side=1,stop=98.1),dict(side=1,stop=98.1),None]
        result=self.run_mock(rows,signals,policy)
        self.assertEqual(len(result['trades']),2)
        self.assertEqual([t['entry_time'][:10] for t in result['trades']],['2026-10-05','2026-10-06'])
        self.assertTrue(all(t['exit_reason']=='daily_limit' for t in result['trades']))
        self.assertFalse(result['diagnostics']['permanently_disabled'])

    def test_gap_can_overshoot_daily_stop(self):
        rows=[row(0),row(1),row(2,low=80,high=80,price=80)]
        result=self.run_mock(rows,[dict(side=1,stop=98.1),None,None])
        self.assertLess(result['risk']['final_marked_equity'],24900)
        self.assertIsNone(result['risk']['breach'])
        self.assertEqual(result['trades'][0]['exit_reason'],'daily_limit')

    def test_gap_can_still_breach_despite_protection(self):
        rows=[row(0),row(1),row(2,low=1,high=1,price=1)]
        result=self.run_mock(rows,[dict(side=1,stop=98.1),None])
        self.assertIsNotNone(result['risk']['breach'])
        self.assertLess(result['risk']['final_marked_equity'],24000)

    def test_account_buffer_stop_permanently_halts(self):
        # Planned risk fits $800 room, but a gap exits with only $200 left.
        policy=RiskPolicy(equity_fraction=1,allowance_fraction=1,daily_loss=2000)
        rows=[row(0),row(1),row(2,low=60.4,high=60.4,price=60.4),row(0,day=6)]
        result=self.run_mock(rows,[dict(side=1,stop=61),None],policy)
        self.assertTrue(result['diagnostics']['permanently_disabled'])
        self.assertIn('permanently disabled',result['risk']['status'])
        self.assertEqual(len(result['risk']['timeline']),3)
        self.assertIsNone(result['risk']['breach'])
        self.assertGreaterEqual(result['risk']['final_marked_equity'],24200-1e-8)

    def test_report_uses_per_trade_quantity(self):
        with patch('ict_backtest.IctSetup.on_close',side_effect=[dict(side=1,stop=98.1),None]):
            result=build_report([row(0),row(1,low=97)],strategy='ict_protected')
        self.assertAlmostEqual(result['realized_net'],-46)
        self.assertEqual(result['trades'][0]['commission_dollars'],4)
        self.assertEqual(result['settings']['quantity'],'dynamic')

    def test_cannot_disable_account_limits_in_protected_mode(self):
        with self.assertRaises(ValueError):
            run_ict_backtest([],risk_policy=RiskPolicy(),enforce_account_limit=False)
