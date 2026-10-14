import unittest
from strategies import create_strategy


class StrategyTests(unittest.TestCase):
    def test_crossings_and_position_filter(self):
        strategy=create_strategy('sma',2)
        self.assertIsNone(strategy.on_close({'close':100},False))
        self.assertIsNone(strategy.on_close({'close':99},False))
        self.assertEqual(strategy.on_close({'close':102},False),'BUY')
        self.assertIsNone(strategy.on_close({'close':103},True))
        self.assertEqual(strategy.on_close({'close':98},True),'EXIT')

    def test_reset_requires_new_warmup(self):
        strategy=create_strategy('sma',2)
        strategy.on_close({'close':100},False)
        strategy.on_close({'close':99},False)
        strategy.reset()
        self.assertIsNone(strategy.on_close({'close':102},False))

    def test_unknown_strategy_rejected(self):
        with self.assertRaises(ValueError):
            create_strategy('unknown')
