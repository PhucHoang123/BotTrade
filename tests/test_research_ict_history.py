import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from datetime import datetime,timedelta
from research_ict_history import select_complete_windows, summary
from ict_backtest import run_ict_backtest


class HistoryResearchTests(unittest.TestCase):
    def fixture(self):
        return [dict(timestamp=(datetime(2021,10,14,1,40)+timedelta(minutes=i)).isoformat(),
                     open=100,high=100,low=100,close=100,instrument_id='A') for i in range(201)]

    def select(self,rows):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'bars.csv'
            with path.open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            return select_complete_windows(path)

    def test_requires_warmup_and_exact_window_end(self):
        selected,coverage=self.select(self.fixture())
        self.assertEqual(len(selected),201)
        self.assertEqual(sum(r['eligible'] for r in coverage),1)
        for rows in (self.fixture()[1:],self.fixture()[:-1]):
            selected,coverage=self.select(rows)
            self.assertEqual(selected,[])
            self.assertTrue(all(not r['eligible'] for r in coverage))

    def test_missing_interior_bar_excludes_whole_window(self):
        rows=self.fixture();del rows[100]
        selected,_=self.select(rows)
        self.assertEqual(selected,[])

    def test_contract_switch_excludes_window(self):
        rows=self.fixture();rows[50]['instrument_id']='B'
        selected,coverage=self.select(rows)
        self.assertEqual(selected,[])
        self.assertEqual(coverage[0]['reason'],'contract change')

    def test_research_mode_does_not_reset_account_or_stop_at_breach(self):
        rows=[dict(timestamp=f'2026-10-05T02:0{i}:00',open=p,high=p,low=p,close=p)
              for i,p in enumerate([100,100,1,100])]
        signals=[dict(side=1,stop=95),None,None,None]
        with patch('ict_backtest.IctSetup.on_close',side_effect=signals):
            result=run_ict_backtest(rows,slippage=1,enforce_account_limit=False)
        self.assertEqual(len(result['risk']['timeline']),4)
        self.assertIsNone(result['risk']['loss_threshold'])
        self.assertIn('Research only',result['risk']['status'])
        self.assertLess(result['risk']['final_marked_equity'],24000)
        self.assertIsNone(result['risk']['timeline'][-1]['remaining_allowance'])

    def test_summary_counts_costs_and_drawdown(self):
        trades=[dict(net_dollars=p,entry_time='x',exit_time='y') for p in [10,-20,-5,15]]
        result=summary(trades)
        self.assertEqual(result['net_pnl'],0)
        self.assertEqual(result['closed_trade_drawdown'],25)
        self.assertEqual(result['profit_factor'],1)
        self.assertEqual(result['max_consecutive_losses'],2)
        self.assertEqual(result['commission_dollars'],8)
