import unittest
from unittest.mock import patch
from report import build_report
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
        candles=self.setup_candles()
        for candle in candles:
            candle['timestamp'] += '-04:00'
        candles += [row('2026-10-05T20:45:00+00:00',103)]
        result=run_account_backtest(candles,window=2)
        self.assertEqual(result['trades'][0]['exit_reason'],'session_cutoff')


class AccountingRegressionTests(unittest.TestCase):
    def run_signals(self, candles, signals, **kwargs):
        with patch('account_backtest.create_strategy') as factory:
            factory.return_value.on_close.side_effect = signals
            return build_report(candles, **kwargs)

    def test_next_open_fills_and_cash_reconcile(self):
        candles = [row('2026-10-05T10:00:00',100),
                   row('2026-10-05T10:01:00',110),
                   row('2026-10-05T10:02:00',120)]
        result = self.run_signals(candles, ['BUY','EXIT',None], quantity=2,
                                  commission=1.25, slippage=.1)
        trade = result['trades'][0]
        self.assertEqual(trade['entry_time'], candles[1]['timestamp'])
        self.assertAlmostEqual(trade['entry_price'],110.1)
        self.assertAlmostEqual(trade['exit_price'],119.9)
        self.assertAlmostEqual(result['realized_net'],191)
        self.assertAlmostEqual(result['risk']['final_marked_equity'],25191)
        self.assertAlmostEqual(result['marked_balance_after_entry_fee'],25191)

    def test_open_position_entry_fee_is_charged_once(self):
        candles = [row('2026-10-05T10:00:00',100),row('2026-10-05T10:01:00',110)]
        result = self.run_signals(candles,['BUY',None],quantity=2,commission=1.25)
        self.assertEqual(result['realized_net'],0)
        self.assertAlmostEqual(result['marked_balance_after_entry_fee'],24995.5)
        self.assertAlmostEqual(result['risk']['final_marked_equity'],24995.5)

    def test_exit_fee_can_trigger_breach_and_stop(self):
        candles = [row('2026-10-05T10:00:00',100),row('2026-10-05T10:01:00',100),
                   row('2026-10-05T10:02:00',.15),row('2026-10-05T10:03:00',100)]
        result = self.run_signals(candles,['BUY','EXIT'],slippage=0)
        self.assertEqual(result['risk']['breach']['phase'],'fill_after_fee')
        self.assertEqual(len(result['risk']['timeline']),3)
        self.assertAlmostEqual(result['risk']['final_marked_equity'],23999.5)
        self.assertAlmostEqual(result['marked_balance_after_entry_fee'],23999.5)

    def test_missing_cutoff_rejected_in_same_session(self):
        candles=AccountTests().setup_candles()+[row('2026-10-05T16:46:00',103)]
        with self.assertRaisesRegex(ValueError,'Missing session-cutoff'):
            run_account_backtest(candles,window=2)

    def test_eod_threshold_trails_cash_and_locks(self):
        candles=[row('2026-10-05T16:43:00',100),row('2026-10-05T16:44:00',100),
                 row('2026-10-05T16:45:00',220),row('2026-10-05T18:00:00',220),
                 row('2026-10-06T18:00:00',100)]
        result=self.run_signals(candles,['BUY',None,None,None],commission=0,slippage=0)
        self.assertEqual([t['loss_threshold'] for t in result['risk']['timeline']],
                         [24000,24000,24000,25100,25100])

    def test_engine_rejects_invalid_direct_inputs(self):
        for kwargs in ({'quantity':0},{'quantity':True},{'commission':-1},
                       {'slippage':float('nan')}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                run_account_backtest([],**kwargs)
        with self.assertRaisesRegex(ValueError,'strictly increasing'):
            run_account_backtest([row('2026-10-05T10:00:00',100)]*2)
        with self.assertRaisesRegex(ValueError,'positive'):
            run_account_backtest([row('2026-10-05T10:00:00',float('nan'))])
        with self.assertRaisesRegex(ValueError,'consistently'):
            run_account_backtest([row('2026-10-05T10:00:00',100),
                                  row('2026-10-05T15:01:00+00:00',100)])

    def test_signal_exit_avoids_later_exit_candle_low(self):
        candles=[row('2026-10-05T10:00:00',100),row('2026-10-05T10:01:00',100),
                 row('2026-10-05T10:02:00',100,low=1)]
        result=self.run_signals(candles,['BUY','EXIT',None],quantity=2)
        self.assertIsNone(result['risk']['breach'])
        self.assertAlmostEqual(result['realized_net'],-8)
        self.assertAlmostEqual(result['risk']['final_marked_equity'],24992)

    def test_entry_fee_breach_liquidates_and_stops(self):
        candles=[row('2026-10-05T10:00:00',100),row('2026-10-05T10:01:00',100),
                 row('2026-10-05T10:02:00',110)]
        result=self.run_signals(candles,['BUY'],quantity=20,commission=50,slippage=0)
        self.assertEqual(result['risk']['breach']['phase'],'fill_after_fee')
        self.assertEqual(len(result['risk']['timeline']),2)
        self.assertEqual(result['trades'][0]['exit_reason'],'loss_limit')
        self.assertAlmostEqual(result['realized_net'],-2000)
        self.assertAlmostEqual(result['risk']['final_marked_equity'],23000)
