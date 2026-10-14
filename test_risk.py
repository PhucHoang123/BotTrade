import unittest
from risk import audit_risk


def candle(time, close=100, low=100, high=100):
    return dict(timestamp=time, open=100, high=high, low=low, close=close)


class RiskTests(unittest.TestCase):
    def test_intrabar_loss_detected_even_if_close_recovers(self):
        time = '2026-01-05T09:00:00'
        result = audit_risk([candle(time, low=1)], [], {'entry_time':time,'entry_price':100}, 2, 1)
        self.assertEqual(result['breach']['phase'], 'low')
        self.assertAlmostEqual(result['final_marked_equity'],24998)

    def test_eod_trail_locks_and_does_not_fall(self):
        first='2026-01-05T09:00:00'
        candles=[candle(first,close=220,high=220),candle('2026-01-05T18:00:00',close=210,high=210),candle('2026-01-06T18:00:00',close=210,high=210)]
        result=audit_risk(candles,[],{'entry_time':first,'entry_price':100},1,0)
        self.assertEqual(result['timeline'][0]['loss_threshold'],24000)
        self.assertEqual(result['timeline'][1]['loss_threshold'],25100)
        self.assertEqual(result['timeline'][2]['loss_threshold'],25100)

    def test_touching_threshold_is_breach(self):
        time='2026-01-05T09:00:00'
        result=audit_risk([candle(time,low=50)],[],{'entry_time':time,'entry_price':100},2,0)
        self.assertEqual(result['breach']['equity'],24000)

    def test_exit_candle_low_is_not_applied_after_exit(self):
        first='2026-01-05T09:00:00'
        last='2026-01-05T10:00:00'
        trade={'entry_time':first,'exit_time':last,'entry_price':100,'exit_price':100}
        result=audit_risk([candle(first),candle(last,low=1)],[trade],None,2,1)
        self.assertIsNone(result['breach'])
        self.assertEqual(result['final_marked_equity'],24996)

    def test_empty(self):
        result=audit_risk([],[],None,1,1)
        self.assertEqual(result['remaining_allowance'],1000)
        self.assertIsNone(result['breach'])
