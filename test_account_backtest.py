import unittest
from account_backtest import run_account_backtest


def row(time,close,low=None):
    return dict(timestamp=time,open=close,high=close,low=close if low is None else low,close=close)


class AccountTests(unittest.TestCase):
    def setup_candles(self):
        return [row('2026-10-05T16:41:00',100),row('2026-10-05T16:42:00',99),row('2026-10-05T16:43:00',102),row('2026-10-05T16:44:00',102)]

    def test_cutoff_closes_and_blocks_reentry(self):
        candles=self.setup_candles()+[row('2026-10-05T16:45:00',103),row('2026-10-05T16:46:00',110)]
        result=run_account_backtest(candles,window=2)
        self.assertEqual(len(result['trades']),1)
        self.assertEqual(result['trades'][0]['exit_reason'],'session_cutoff')
        self.assertIsNone(result['open_position'])
        self.assertIsNone(result['pending_order'])

    def test_breach_stops_before_later_candles(self):
        candles=self.setup_candles()
        candles[-1]['low']=1
        candles += [row('2026-10-05T16:45:00',103)]
        result=run_account_backtest(candles,window=2,quantity=2)
        self.assertEqual(len(result['risk']['timeline']),4)
        self.assertEqual(result['risk']['breach']['phase'],'candle_low')
        self.assertEqual(result['trades'][0]['exit_reason'],'loss_limit')
        self.assertIsNone(result['open_position'])

    def test_missing_cutoff_session_is_rejected(self):
        candles=self.setup_candles()+[row('2026-10-05T18:00:00',103)]
        with self.assertRaisesRegex(ValueError,'Missing session-cutoff'):
            run_account_backtest(candles,window=2)

    def test_offset_timestamp_cutoff(self):
        candles=self.setup_candles()+[row('2026-10-05T20:45:00+00:00',103)]
        result=run_account_backtest(candles,window=2)
        self.assertEqual(result['trades'][0]['exit_reason'],'session_cutoff')
