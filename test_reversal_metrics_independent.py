"""Brute-force bootstrap comparison independent of block-DD composition."""
import unittest
import numpy as np

from reversal_metrics import session_uncertainty, screen, win_interval


class IndependentReversalMetricsTests(unittest.TestCase):
    def test_block_summary_drawdown_matches_bruteforce_every_resampled_path(self):
        days=['2024-01-02','2024-01-03','2024-01-04']
        relative=[np.array([0.,5.,-2.,3.]),np.array([0.,-4.,2.,-1.]),np.array([0.])]
        net=np.array([3.,-1.,0.])
        trades=[dict(ny_session=days[0],net_dollars=3.,r_multiple=.3),
                dict(ny_session=days[1],net_dollars=-1.,r_multiple=-.1)]
        path=[]
        cash=25000.
        for day,values in zip(days,relative):
            path.extend(dict(ny_session=day,equity=cash+v) for v in values)
            cash+=values[-1]
        result=session_uncertainty(trades,path,set(days),draws=500)
        sampled=np.random.default_rng(20261014).integers(0,len(days),size=(500,len(days)))
        dd=[]
        for sequence in sampled:
            equity=[0.]
            cash=0.
            for day in sequence:
                equity.extend((cash+relative[day]).tolist())
                cash+=net[day]
            equity=np.array(equity)
            dd.append(float((np.maximum.accumulate(equity)-equity).max()))
        expected=np.quantile(dd,[.025,.975])
        np.testing.assert_allclose([result['marked_dd_ci_low'],result['marked_dd_ci_high']],expected)
        count=np.isin(sampled,[0,1]).sum(axis=1)
        total=net[sampled].sum(axis=1)
        expected_mean=np.quantile(total[count>0]/count[count>0],[.025,.975])
        np.testing.assert_allclose([result['expectancy_dollars_ci_low'],result['expectancy_dollars_ci_high']],expected_mean)

    def test_validation_boundary_uses_entry_time_not_final_year_or_exit(self):
        def trade(time,net):
            return dict(entry_time=time,ny_session=time[:10],net_dollars=net,
                        r_multiple=net/10,elapsed_minutes=1,commission_dollars=2,
                        slippage_dollars=2)
        trades=[trade('2024-10-13T12:00:00+00:00',-100),
                trade('2024-10-14T12:00:00+00:00',10),
                trade('2025-10-14T12:00:00+00:00',-100)]
        result=screen(trades,'completed')
        self.assertEqual(result['validation_trades'],1)
        self.assertEqual(result['validation_net_pnl'],10.)
        self.assertTrue(result['validation_low_sample'])
        self.assertTrue(result['screening_pass'])
        self.assertFalse(screen(trades,'failed_data')['screening_pass'])

    def test_wilson_extremes_and_empty(self):
        self.assertEqual(win_interval(0,0),(None,None))
        low,high=win_interval(0,10)
        self.assertAlmostEqual(low,0.)
        self.assertAlmostEqual(high,27.7532799863,places=7)
        low,high=win_interval(100,100)
        self.assertAlmostEqual(low,96.3006501793,places=7)
        self.assertAlmostEqual(high,100.)


if __name__=='__main__':unittest.main()
