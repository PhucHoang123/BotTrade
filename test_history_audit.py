import csv
import tempfile
import unittest
from pathlib import Path
from audit_history import audit_file
from account_backtest import run_account_backtest


class HistoryAuditTests(unittest.TestCase):
    def test_contract_roll_cancels_pending_signal(self):
        candles=[]
        for i,close in enumerate([100,99,102,102]):
            candles.append(dict(timestamp=f'2026-10-05T09:0{i}:00',open=close,high=close,low=close,close=close,instrument_id=1 if i<3 else 2))
        result=run_account_backtest(candles,window=2)
        self.assertEqual(result['trades'],[])
        self.assertIsNone(result['open_position'])

    def test_contract_roll_while_exposed_rejected(self):
        candles=[]
        for i,close in enumerate([100,99,102,102,103]):
            candles.append(dict(timestamp=f'2026-10-05T09:0{i}:00',open=close,high=close,low=close,close=close,instrument_id=1 if i<4 else 2))
        with self.assertRaisesRegex(ValueError,'contract change while exposed'):
            run_account_backtest(candles,window=2)

    def test_audit_detects_gap_and_roll(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'data.csv'
            path.write_text('timestamp,open,high,low,close,volume,instrument_id\n2026-10-05T11:00:00+00:00,100,100,100,100,1,1\n2026-10-05T11:02:00+00:00,101,101,101,101,1,2\n',encoding='utf-8')
            summary,issues=audit_file(path)
            self.assertEqual(summary['rows'],2)
            self.assertEqual(summary['contract_changes'],1)
            self.assertEqual(summary['gaps_with_both_endpoints_in_same_trading_window'],1)

    def test_duplicate_timestamp_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'data.csv'
            row='2026-10-05T11:00:00+00:00,100,100,100,100,1,1\n'
            path.write_text('timestamp,open,high,low,close,volume,instrument_id\n'+row+row,encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'duplicate'):
                audit_file(path)
