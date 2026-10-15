import unittest
from unittest.mock import patch
from ict_backtest import run_ict_backtest
from position_risk import RiskPolicy


class MtfIntegrationTests(unittest.TestCase):
    def test_custom_factory_supplies_signals_and_preserves_context_trace(self):
        class Setup:
            calls=0
            def reset(self):pass
            def on_close(self,row,enabled=True):
                self.calls+=1
                if self.calls==1:
                    return dict(side=1,stop=98.1,signal_time='2026-10-05T02:01:00',
                                context_available_at={'5m':'2026-10-05T02:00:00'})
                return None
        rows=[dict(timestamp='2026-10-05T02:00:00',open=100,high=100,low=100,close=100),
              dict(timestamp='2026-10-05T02:01:00',open=100,high=100,low=97,close=100)]
        with patch('ict_backtest.IctSetup',side_effect=AssertionError('Default strategy should not be constructed')):
            result=run_ict_backtest(rows,unlimited_entries=True,risk_policy=RiskPolicy(),setup_factory=Setup)
        trade=result['trades'][0]
        self.assertEqual(trade['quantity'],2)
        self.assertAlmostEqual(trade['net_dollars'],-46)
        self.assertEqual(trade['signal_time'],trade['entry_time'])
        self.assertEqual(trade['context_available_at'],{'5m':'2026-10-05T02:00:00'})

    def test_custom_factory_recreated_on_flat_data_gap(self):
        created=[]
        class Setup:
            def __init__(self):created.append(self)
            def reset(self):pass
            def on_close(self,row,enabled=True):return None
        rows=[dict(timestamp=f'2026-10-05T02:0{i}:00',open=100,high=100,low=100,close=100) for i in (0,2)]
        result=run_ict_backtest(rows,setup_factory=Setup)
        self.assertEqual(len(created),2)
        self.assertEqual(result['trades'],[])
