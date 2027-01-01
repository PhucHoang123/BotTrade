import unittest

from main import run_backtest


def sample_candles():
    # Invented prices, independent of the CSV file.
    opens = [100, 102, 103, 101, 99, 102, 104, 99, 100, 104, 106, 105]
    closes = [102, 103, 101, 99, 101, 104, 100, 100, 103, 106, 103, 104]

    return [
        {
            "timestamp": f"candle-{index}",
            "open": open_price,
            "close": close_price,
        }
        for index, (open_price, close_price) in enumerate(zip(opens, closes))
    ]


class BacktestTests(unittest.TestCase):
    def test_preserves_both_trades_and_applies_costs(self):
        result = run_backtest(
            sample_candles(),
            window=3,
            slippage=0.10,
            commission_per_side=0.05,
        )
        trades = result["trades"]

        self.assertEqual(len(trades), 2)

        first, second = trades

        self.assertEqual(first["entry_time"], "candle-5")
        self.assertEqual(first["exit_time"], "candle-7")
        self.assertAlmostEqual(first["entry_price"], 102.10)
        self.assertAlmostEqual(first["exit_price"], 98.90)
        self.assertAlmostEqual(first["net_profit"], -3.30)

        self.assertEqual(second["entry_time"], "candle-9")
        self.assertEqual(second["exit_time"], "candle-11")
        self.assertAlmostEqual(second["entry_price"], 104.10)
        self.assertAlmostEqual(second["exit_price"], 104.90)
        self.assertAlmostEqual(second["net_profit"], 0.70)

        self.assertIsNone(result["open_position"])
        self.assertIsNone(result["pending_order"])

    def test_final_candle_signal_stays_pending(self):
        closes = [102, 103, 101, 99, 101]
        candles = [
            {
                "timestamp": f"candle-{index}",
                "open": close,
                "close": close,
            }
            for index, close in enumerate(closes)
        ]

        result = run_backtest(candles)

        self.assertEqual(result["trades"], [])
        self.assertIsNone(result["open_position"])
        self.assertEqual(result["pending_order"], "BUY")

    def test_empty_data_returns_empty_result(self):
        result = run_backtest([])

        self.assertEqual(result["trades"], [])
        self.assertIsNone(result["open_position"])
        self.assertIsNone(result["pending_order"])

    def test_invalid_window_is_rejected(self):
        for window in [0, -1, 2.5, "3", True]:
            with self.subTest(window=window):
                with self.assertRaisesRegex(
                    ValueError,
                    "window must be a positive integer",
                ):
                    run_backtest([], window=window)

    def test_reports_open_position_without_closing_it(self):
        result = run_backtest(sample_candles(), window=5)

        self.assertEqual(len(result["trades"]), 1)
        self.assertAlmostEqual(result["trades"][0]["net_profit"], -5.30)

        position = result["open_position"]
        self.assertIsNotNone(position)
        self.assertEqual(position["entry_time"], "candle-9")
        self.assertAlmostEqual(position["entry_price"], 104.10)
        self.assertAlmostEqual(position["last_close"], 104.00)
        self.assertAlmostEqual(position["unrealized_profit"], -0.10)
        self.assertIsNone(result["pending_order"])


if __name__ == "__main__":
    unittest.main()
