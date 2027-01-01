import unittest

import numpy as np
import pandas as pd

from ict_backtest import IctSetup, local_time, trading_window
from strategies import SmaStrategy
from suite_baselines import build_baselines, _window_codes


def market(values, start="2024-01-02T12:00Z"):
    index = pd.date_range(start, periods=len(values), freq="min")
    close = np.asarray(values, dtype=float)
    minute = pd.DataFrame(dict(open=close, high=close+1, low=close-1, close=close,
        volume=1, instrument_id=1, eligible=True), index=index)
    five_index = pd.date_range(index[0].floor("5min"), index[-1]+pd.Timedelta(minutes=5), freq="5min")
    five = pd.DataFrame(dict(atr14=1.5, eligible=True, instrument_id=1), index=five_index)
    return {"minute":minute, "5m":five}


class SuiteBaselineTests(unittest.TestCase):
    def test_sma_original_crossings_next_open_and_atr_adapter(self):
        data = market([100.]*20 + [101.,100.,100.])
        candidate = build_baselines(data)["B_SMA20"]
        self.assertEqual(len(candidate["signals"]), 1)
        row = candidate["signals"].iloc[0]
        self.assertEqual(row.signal_time, data["minute"].index[20]+pd.Timedelta(minutes=1))
        self.assertEqual(row.stop_distance, 1.5)
        self.assertTrue(np.isnan(row.stop))
        self.assertIn(data["minute"].index[21]+pd.Timedelta(minutes=1), candidate["mean_exit"].index)
        original = SmaStrategy(window=20)
        signals = [original.on_close(dict(close=v), has_position=False) for v in data["minute"].close]
        self.assertEqual(signals[20], "BUY")
        self.assertEqual(candidate["config"]["version"], "normalized-reference-v1")
        self.assertIn("legacy", candidate["config"]["parameters"]["comparability"])

    def test_sma_no_atr_fallback_around_invalid_latest(self):
        data = market([100.]*20 + [101.])
        data["5m"].loc[pd.Timestamp("2024-01-02T12:20Z"), "eligible"] = False
        candidate = build_baselines(data)["B_SMA20"]
        self.assertEqual(len(candidate["signals"]), 0)
        self.assertEqual(candidate["diagnostics"]["missing_eligible_atr"], 1)

    def test_sma_gap_and_roll_reset(self):
        for mode in ("gap", "roll"):
            data = market([100.]*20 + [101.])
            if mode == "gap":
                data["minute"].index = data["minute"].index[:-1].append(pd.DatetimeIndex([data["minute"].index[-1]+pd.Timedelta(minutes=1)]))
            else:
                data["minute"].iloc[-1, data["minute"].columns.get_loc("instrument_id")] = 2
            self.assertTrue(build_baselines(data)["B_SMA20"]["signals"].empty)

    def test_ict_original_numerical_sequence_reused(self):
        data = market([100.]*23)
        data["minute"].iloc[20, :4] = [100.,101.,98.,100.]
        data["minute"].iloc[21, :4] = [102.,104.,101.2,103.]
        data["minute"].iloc[22, :4] = [102.,103.,101.1,102.]
        candidate = build_baselines(data)["B_ICT"]
        original = IctSetup()
        emitted = []
        for row in data["minute"].to_dict("records"):
            emitted.append(original.on_close(row, enabled=True))
        self.assertEqual(emitted[-1], {"side":1, "stop":97.9})
        self.assertEqual(len(candidate["signals"]), 1)
        self.assertEqual(candidate["signals"].iloc[0].stop, emitted[-1]["stop"])
        self.assertEqual(candidate["signals"].index[0], data["minute"].index[-1]+pd.Timedelta(minutes=1))
        self.assertEqual(candidate["config"]["entry_windows"][0]["start"], 120)

    def test_future_prices_and_unfinished_context_do_not_change_prior_signals(self):
        data = market([100.]*20+[101.,100.,100.,105.,100.,100.])
        earlier = build_baselines({"minute":data["minute"].iloc[:23], "5m":data["5m"]})
        changed = {k:v.copy() for k,v in data.items()}
        changed["minute"].iloc[23:, :4] *= 10
        changed["5m"].loc[changed["5m"].index >= pd.Timestamp("2024-01-02T12:25Z"), "atr14"] = 500
        later = build_baselines(changed)
        cutoff = data["minute"].index[22]+pd.Timedelta(minutes=1)
        for name in earlier:
            pd.testing.assert_frame_equal(earlier[name]["signals"], later[name]["signals"].loc[:cutoff])

    def test_ict_window_codes_match_legacy_in_dst_weeks(self):
        index = pd.to_datetime(["2024-03-08T07:00Z", "2024-03-11T06:00Z", "2024-03-11T09:00Z", "2024-03-11T11:00Z", "2024-11-04T12:00Z", "2024-11-03T12:00Z"], utc=True)
        code = _window_codes(index)
        for stamp, actual in zip(index, code):
            original = trading_window(local_time(stamp.isoformat()))
            expected = -1 if original is None else {"London":0, "NY":1}[original[1]]
            self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
