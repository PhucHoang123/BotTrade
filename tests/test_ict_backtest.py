import unittest
from datetime import datetime, timedelta
from unittest.mock import patch
from ict_backtest import IctSetup, trading_window, local_time
from report import build_report


def candle(minute, o=100, h=100, l=100, c=100):
    return dict(timestamp=(datetime(2026,10,5,2)+timedelta(minutes=minute)).isoformat(),
                open=o,high=h,low=l,close=c)


class IctTests(unittest.TestCase):
    def controlled(self, candles, side=1, stop=95, **kwargs):
        signals = [dict(side=side,stop=stop)] + [None]*len(candles)
        with patch('ict_backtest.IctSetup.on_close',side_effect=signals):
            return build_report(candles,strategy='ict',**kwargs)

    def test_long_target_next_open_and_costs(self):
        result=self.controlled([candle(0),candle(1,h=110,l=99,c=105)],slippage=0)
        trade=result['trades'][0]
        self.assertEqual(trade['entry_time'],candle(1)['timestamp'])
        self.assertEqual(trade['exit_reason'],'target')
        self.assertAlmostEqual(result['realized_net'],98)
        self.assertAlmostEqual(result['risk']['final_marked_equity'],25098)

    def test_short_target_has_correct_dollar_sign(self):
        result=self.controlled([candle(0),candle(1,h=101,l=90,c=95)],side=-1,stop=105,slippage=0)
        self.assertEqual(result['trades'][0]['direction'],'short')
        self.assertAlmostEqual(result['realized_net'],98)
        self.assertAlmostEqual(result['risk']['final_marked_equity'],25098)

    def test_stop_first_when_both_touch(self):
        result=self.controlled([candle(0),candle(1,h=111,l=94)],slippage=0)
        self.assertEqual(result['trades'][0]['exit_reason'],'stop')
        self.assertEqual(result['realized_net'],-52)

    def test_short_stop_first_when_both_touch(self):
        result=self.controlled([candle(0),candle(1,h=106,l=89)],side=-1,stop=105,slippage=0)
        self.assertEqual(result['realized_net'],-52)

    def test_gap_stop_fills_at_open(self):
        result=self.controlled([candle(0),candle(1),candle(2,o=90,h=91,l=89,c=90)],slippage=0)
        self.assertEqual(result['trades'][0]['exit_price'],90)
        self.assertEqual(result['realized_net'],-102)

    def test_window_end_closes_and_blocks_new_entry(self):
        rows=[candle(m) for m in range(181)]
        result=self.controlled(rows,slippage=0)
        self.assertEqual(len(result['trades']),1)
        self.assertEqual(result['trades'][0]['exit_reason'],'window_end')
        self.assertEqual(result['trades'][0]['exit_time'],candle(180)['timestamp'])

    def test_missing_minute_while_exposed_rejected(self):
        with self.assertRaisesRegex(ValueError,'Missing minute'):
            self.controlled([candle(0),candle(1),candle(3)],slippage=0)

    def test_open_position_at_end_rejected(self):
        with self.assertRaisesRegex(ValueError,'ends with ICT position'):
            self.controlled([candle(0),candle(1)],slippage=0)

    def test_large_gap_breaches_and_stops(self):
        result=self.controlled([candle(0),candle(1),candle(2,o=1,h=1,l=1,c=1),candle(3)],slippage=1)
        self.assertIsNotNone(result['risk']['breach'])
        self.assertEqual(len(result['risk']['timeline']),3)
        self.assertAlmostEqual(result['risk']['final_marked_equity'],25000+result['realized_net'])

    def test_setup_sequence_no_entry_on_formation_bar(self):
        setup=IctSetup()
        for i in range(20):
            self.assertIsNone(setup.on_close(candle(i,h=101,l=99)))
        self.assertIsNone(setup.on_close(candle(20,h=101,l=98)))
        self.assertIsNone(setup.on_close(candle(21,o=102,h=104,l=101.2,c=103)))
        signal=setup.on_close(candle(22,o=102,h=103,l=101.1,c=102))
        self.assertEqual(signal['side'],1)
        self.assertAlmostEqual(signal['stop'],97.9)

    def test_setup_invalidated_by_new_sweep_extreme(self):
        setup=IctSetup()
        for i in range(20): setup.on_close(candle(i,h=101,l=99))
        setup.on_close(candle(20,h=101,l=98))
        setup.on_close(candle(21,o=102,h=104,l=101.2,c=103))
        self.assertIsNone(setup.on_close(candle(22,h=103,l=97,c=102)))
        self.assertIsNone(setup.sweep)

    def test_windows_use_new_york_dst_and_exclude_weekends(self):
        self.assertEqual(trading_window(local_time('2026-10-05T06:00:00Z'))[1],'London')
        self.assertIsNone(trading_window(local_time('2026-10-05T09:00:00Z')))
        self.assertEqual(trading_window(local_time('2026-10-05T11:00:00Z'))[1],'NY')
        self.assertIsNone(trading_window(local_time('2026-10-05T14:00:00Z')))
        self.assertEqual(trading_window(local_time('2026-01-05T07:00:00Z'))[1],'London')
        self.assertIsNone(trading_window(local_time('2026-10-04T06:00:00Z')))

    def test_quantity_and_alignment_rejected(self):
        with self.assertRaises(ValueError): build_report([],strategy='ict',quantity=2)
        row=candle(0); row['timestamp']='2026-10-05T02:00:30'
        with self.assertRaisesRegex(ValueError,'minute-aligned'): build_report([row],strategy='ict')

    def test_targets_are_exactly_two_r_on_tick_grid(self):
        long=self.controlled([candle(0),candle(1,h=112,l=99)],slippage=.1)
        self.assertAlmostEqual(long['trades'][0]['target'],110.3)
        short=self.controlled([candle(0),candle(1,h=101,l=88)],side=-1,stop=105,slippage=.1)
        self.assertAlmostEqual(short['trades'][0]['target'],89.7)

    def test_bearish_setup_sequence(self):
        setup=IctSetup()
        rows=[candle(i,h=101,l=99) for i in range(20)]
        rows += [candle(20,h=102,l=99),candle(21,o=98,h=98.8,l=96,c=97),
                 candle(22,o=98,h=98.9,l=97,c=98)]
        signals=[setup.on_close(row) for row in rows]
        self.assertTrue(all(signal is None for signal in signals[:-1]))
        self.assertEqual(signals[-1]['side'],-1)
        self.assertAlmostEqual(signals[-1]['stop'],102.1)

    def test_contract_change_while_exposed_rejected(self):
        rows=[candle(0),candle(1),candle(2)]
        for i,row in enumerate(rows): row['instrument_id']='A' if i < 2 else 'B'
        with self.assertRaisesRegex(ValueError,'contract change'):
            self.controlled(rows,slippage=0)

    def test_no_entries_outside_windows(self):
        rows=[candle(200+i) for i in range(40)]
        self.assertEqual(build_report(rows,strategy='ict')['trades'],[])
