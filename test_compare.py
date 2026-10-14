import tempfile
import unittest
from pathlib import Path
from compare import metrics, compare, save_comparison
from report import build_report


class ComparisonTests(unittest.TestCase):
    def test_profit_factor_uses_net_dollars(self):
        report=build_report([])
        report['trades']=[{'net_dollars':100},{'net_dollars':-40},{'net_dollars':0}]
        row=metrics(report)
        self.assertAlmostEqual(row['profit_factor'],2.5)
        self.assertAlmostEqual(row['avg_trade'],20)

    def test_undefined_and_infinite_factor(self):
        report=build_report([])
        self.assertIsNone(metrics(report)['profit_factor'])
        report['trades']=[{'net_dollars':10}]
        self.assertEqual(metrics(report)['profit_factor'],'inf')

    def test_same_costs_for_each_window_and_exports(self):
        rows,reports=compare([], [3,5], quantity=2, commission=1.25)
        self.assertEqual([r['window'] for r in rows],[3,5])
        for r in reports:
            self.assertEqual(r['settings']['quantity'],2)
            self.assertEqual(r['settings']['commission_per_side_dollars'],1.25)
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'comparison'
            save_comparison(rows,reports,folder,'fixture.csv','Invented')
            self.assertTrue((folder/'comparison.html').exists())
            self.assertEqual(len((folder/'comparison.csv').read_text().splitlines()),3)

    def test_duplicate_windows_rejected(self):
        with self.assertRaises(ValueError):
            compare([], [3,3])
