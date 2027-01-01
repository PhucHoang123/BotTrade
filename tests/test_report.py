import tempfile
import unittest
from pathlib import Path
from report import build_report, save_report
from main import load_candles


class ReportTests(unittest.TestCase):
    def test_dollar_conversion_and_costs(self):
        candles = load_candles(Path(__file__).resolve().parent.parent/'data'/'sample_prices.csv')
        result = build_report(candles, bar_minutes=5)
        self.assertEqual(len(result['trades']), 2)
        self.assertAlmostEqual(result['realized_net'], -28)
        self.assertAlmostEqual(result['closed_trade_max_drawdown'], 34)

    def test_empty_report_exports_headers(self):
        result = build_report([])
        result.update(data_file='empty.csv', data_label='Test fixture')
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)/'run'
            save_report(result, folder)
            self.assertTrue((folder/'report.html').exists())
            self.assertEqual(len((folder/'trades.csv').read_text().splitlines()), 1)

    def test_invalid_costs_and_quantity(self):
        for cost in (-1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                build_report([], commission=cost)
        with self.assertRaises(ValueError):
            build_report([], quantity=21)


if __name__ == '__main__':
    unittest.main()
