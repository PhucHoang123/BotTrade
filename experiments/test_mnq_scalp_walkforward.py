import unittest

import pandas as pd

import experiments.scalp_opportunity_study as study
from experiments.run_mnq_scalp_walkforward import (
    COMMISSION,
    POINT_VALUE,
    SLIPPAGE,
    TICK,
)


class MnqScalpWalkForwardTests(unittest.TestCase):
    def test_mnq_stop_buffer_uses_configured_tick(self):
        original = study.TICK
        try:
            study.TICK = TICK
            frame = pd.DataFrame(
                {
                    "segment": [1], "atr14": [10.0], "low": [100.0],
                    "high": [110.0], "close": [108.0], "pullback_low4": [101.0],
                    "pullback_high4": [109.0], "instrument_id": [1],
                    "session": ["NY"], "time_bucket": ["NY early"],
                    "five_trend_long": [True], "five_trend_short": [False],
                    "vwap": [105.0], "volume": [100], "volume_median30": [100.0],
                    "atr_median240": [10.0], "five_ema20": [110.0],
                    "five_ema50": [100.0], "five_atr14": [10.0],
                    "prior_range20": [20.0], "range_q30_120": [20.0],
                }, index=pd.DatetimeIndex(["2025-01-02T15:00:00Z"]),
            )
            out = study._make_family(
                frame,
                pd.Series([True], index=frame.index),
                pd.Series([False], index=frame.index),
                "LEVEL_SWEEP",
                "bar",
            )
            self.assertEqual(float(out.stop.iloc[0]), 99.75)
        finally:
            study.TICK = original

    def test_mnq_cost_model_is_two_dollars_round_trip(self):
        self.assertEqual(2 * (COMMISSION + SLIPPAGE * POINT_VALUE), 2.0)


if __name__ == "__main__":
    unittest.main()
