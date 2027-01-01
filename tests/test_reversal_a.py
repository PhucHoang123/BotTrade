"""Causal range/shock reversal state tests; synthetic candles only."""
import unittest

import numpy as np
import pandas as pd

from reversal_a import build_r13, build_r14, build_r19, R14Processor


def bars(index):
    frame = pd.DataFrame(index=pd.DatetimeIndex(index))
    for name, value in {"open": 100., "high": 101., "low": 99., "close": 100.,
                        "volume": 10., "instrument_id": 1, "eligible": True,
                        "segment": 1, "atr14": 2.}.items():
        frame[name] = value
    frame["available_at"] = frame.index
    frame["bar_end"] = frame.index
    frame["bar_start"] = frame.index-pd.Timedelta(minutes=5)
    return frame


def range_market(day="2026-10-05", london=False):
    zone = "Europe/London" if london else "America/New_York"
    start = pd.Timestamp(day + (" 14:30" if london else " 08:30")).tz_localize(zone)
    minute = bars(pd.date_range(start, periods=30 if london else 15, freq="min").tz_convert("UTC"))
    minute["high"], minute["low"] = 104., 96.
    minute = minute.drop(columns=["available_at", "bar_start", "bar_end"])
    first = start+pd.Timedelta(minutes=25 if london else 10)
    five = bars(pd.date_range(first, periods=10, freq="5min").tz_convert("UTC"))
    five.loc[five.index[2], ["open", "high", "low", "close", "atr14"]] = [104., 106., 103., 105., 999.]
    five.loc[five.index[3], ["open", "high", "low", "close"]] = [104., 105., 102., 103.]
    return {"minute": minute, "5m": five}


def shock_market():
    five = bars(pd.date_range("2026-10-05T11:45Z", periods=9, freq="5min"))
    five["atr14"] = 1.
    for i in (1, 2, 3):
        five.loc[five.index[i], ["open", "high", "low", "close"]] = [99.+i, 100.2+i, 98.8+i, 100.+i]
    five.loc[five.index[3], "atr14"] = 999.
    five.loc[five.index[4], ["open", "high", "low", "close"]] = [103., 103.5, 101.8, 102.]
    five.loc[five.index[5]:, ["open", "high", "low", "close"]] = [102., 102.2, 101.8, 102.]
    return {"5m": five}


def mirror(frame):
    opposite = frame.copy()
    opposite["open"], opposite["close"] = 200-frame.open, 200-frame.close
    opposite["high"], opposite["low"] = 200-frame.low, 200-frame.high
    return opposite


class ReversalATests(unittest.TestCase):
    def test_r13_short_long_freeze_prior_atr_and_range_room(self):
        for side in (-1, 1):
            market = range_market()
            if side == 1:
                market = {k: mirror(v) for k, v in market.items()}
            result = build_r13(market)
            signals = result["signals"]
            self.assertEqual(list(signals.index), [market["5m"].index[3]])
            row = signals.iloc[0]
            self.assertEqual(row.side, side)
            self.assertEqual(row.frozen_atr, 2.)
            self.assertEqual(row.min_stop_distance, 1.)
            self.assertEqual(row.atr_available_at, market["5m"].index[1])
            self.assertAlmostEqual(row.stop, 106.1 if side == -1 else 93.9)
            self.assertEqual(row.target_floor if side == -1 else row.target_ceiling, 96. if side == -1 else 104.)
            self.assertEqual(result["config"]["target_r"], 1.)

    def test_r13_expired_boundary_cannot_rearm_same_day(self):
        market = range_market()
        five = market["5m"]
        five.loc[five.index[3:7], ["open", "high", "low", "close"]] = [105., 106., 104., 105.]
        five.loc[five.index[7], ["open", "high", "low", "close"]] = [104., 105., 102., 103.]
        result = build_r13(market)
        self.assertTrue(result["signals"].empty)
        self.assertEqual(result["diagnostics"]["armed"], 1)
        self.assertEqual(result["diagnostics"]["expired"], 1)

    def test_r13_opposite_close_cancels_but_wick_alone_does_not(self):
        market = range_market()
        five = market["5m"]
        five.loc[five.index[3], "low"] = 95.
        self.assertEqual(len(build_r13(market)["signals"]), 1)
        five.loc[five.index[3], "close"] = 95.5
        result = build_r13(market)
        self.assertTrue(result["signals"].empty)
        self.assertEqual(result["diagnostics"]["opposite_boundary_cancel"], 1)

    def test_r13_requires_exact_range_and_resets_armed_gap_roll(self):
        market = range_market()
        missing_range = dict(market, minute=market["minute"].iloc[1:])
        self.assertTrue(build_r13(missing_range)["signals"].empty)
        missing_trigger = market["5m"].drop(market["5m"].index[3])
        self.assertTrue(build_r13(dict(market, **{"5m": missing_trigger}))["signals"].empty)
        roll = market["5m"].copy()
        roll.loc[roll.index[3]:, "instrument_id"] = 2
        roll.loc[roll.index[3]:, "segment"] = 2
        self.assertTrue(build_r13(dict(market, **{"5m": roll}))["signals"].empty)

    def test_r13_final_allowed_trigger_and_window_end(self):
        market = range_market()
        five = market["5m"]
        five.loc[five.index[3:5], ["open", "high", "low", "close"]] = [105., 106., 104., 105.]
        five.loc[five.index[5], ["open", "high", "low", "close"]] = [104., 105., 102., 103.]
        self.assertEqual(list(build_r13(market)["signals"].index), [five.index[5]])
        shifted = range_market()
        shifted["5m"] = shifted["5m"].copy()
        # Move the arm to10:25 and confirmation to10:30, outside fill window.
        shifted["5m"].index += pd.Timedelta(minutes=95)
        for column in ("available_at", "bar_end", "bar_start"):
            shifted["5m"][column] += pd.Timedelta(minutes=95)
        self.assertTrue(build_r13(shifted)["signals"].empty)

    def test_r14_mirrors_three_bar_shock_prior_atr_and_stop_extreme(self):
        for side in (-1, 1):
            market = shock_market()
            if side == 1:
                market["5m"] = mirror(market["5m"])
            signals = build_r14(market)["signals"]
            self.assertEqual(list(signals.index), [market["5m"].index[4]])
            row = signals.iloc[0]
            self.assertEqual(row.side, side)
            self.assertEqual(row.frozen_atr, 1.)
            self.assertEqual(row.atr_available_at, market["5m"].index[0])
            self.assertEqual(row.min_stop_distance, .5)
            self.assertAlmostEqual(row.stop, 103.6 if side == -1 else 96.4)
            self.assertEqual(row.target_floor if side == -1 else row.target_ceiling, 100.)
            self.assertEqual(row.require_flat_since, market["5m"].index[3])

    def test_r14_full_retracement_and_gap_cancel(self):
        market = shock_market()
        market["5m"].loc[market["5m"].index[4], ["close", "low"]] = [100., 99.9]
        result = build_r14(market)
        self.assertTrue(result["signals"].empty)
        self.assertEqual(result["diagnostics"]["full_retracement_cancel"], 1)
        market = shock_market()
        market["5m"] = market["5m"].drop(market["5m"].index[4])
        self.assertTrue(build_r14(market)["signals"].empty)

    def test_r14_expires_after_three_subsequent_bars(self):
        market = shock_market()
        five = market["5m"]
        five.loc[five.index[4:7], ["open", "high", "low", "close"]] = [103., 103.2, 102.8, 103.]
        five.loc[five.index[7]:, ["open", "high", "low", "close"]] = [102., 102.2, 101.8, 102.]
        result = build_r14(market)
        self.assertTrue(result["signals"].empty)
        self.assertEqual(result["diagnostics"]["expired"], 1)

    def test_r14_runtime_unallowed_arm_does_not_block_later_flat_shock(self):
        market = shock_market()
        five = market["5m"]
        five.loc[five.index[3], "atr14"] = 1.
        five.loc[five.index[4], ["open", "high", "low", "close"]] = [103., 104.2, 102.8, 104.]
        five.loc[five.index[5], ["open", "high", "low", "close"]] = [104., 104.3, 102.8, 103.]
        processor = R14Processor(five)
        emitted = []
        for i, stamp in enumerate(five.index):
            row = processor.step(stamp, flat=(i != 3))
            if row is not None:
                emitted.append(row)
        self.assertEqual(len(emitted), 1)
        self.assertEqual(emitted[0].arm_time, five.index[4])
        self.assertEqual(emitted[0].signal_time, five.index[5])
        self.assertEqual(processor.diagnostics["shock_not_armed_while_exposed"], 1)

    def test_r14_stream_factory_has_fresh_state_and_no_preperiod_arm(self):
        candidate = build_r14(shock_market())
        first, second = candidate["signal_stream_factory"](), candidate["signal_stream_factory"]()
        self.assertIsNot(first, second)
        frame = shock_market()["5m"]
        for stamp in frame.index[:4]:
            first.step(stamp, flat=True)
        self.assertIsNotNone(first.arm)
        self.assertIsNone(second.arm)
        # Execution beginning at a would-be trigger cannot inherit an old setup.
        self.assertIsNone(second.step(frame.index[4], flat=True))

    def test_r14_filtered_decisions_equal_full_traversal_with_missing_cancel_bar(self):
        indices = [pd.date_range(day+"T10:00Z", day+"T16:00Z", freq="5min")
                   for day in ("2026-10-05", "2026-10-06")]
        five = bars(indices[0].append(indices[1]))
        five["atr14"] = 1.
        for day in ("2026-10-05", "2026-10-06"):
            for offset, hour in enumerate(("11:50", "11:55", "12:00")):
                five.loc[pd.Timestamp(day+"T"+hour+"Z"), ["open", "high", "low", "close"]] = [100.+offset, 101.2+offset, 99.8+offset, 101.+offset]
            five.loc[pd.Timestamp(day+"T12:05Z"), ["open", "high", "low", "close"]] = [103., 103.5, 101.8, 102.]
        # Arm immediately before11NY; the11:00 source bar is absent.
        for offset, hour in enumerate(("14:45", "14:50", "14:55")):
            five.loc[pd.Timestamp("2026-10-05T"+hour+"Z"), ["open", "high", "low", "close"]] = [100.+offset, 101.2+offset, 99.8+offset, 101.+offset]
        five = five.drop(pd.Timestamp("2026-10-05T15:00Z"))
        full, filtered = R14Processor(five), R14Processor(five)
        def run(processor, index):
            rows = []
            for stamp in index:
                row = processor.step(stamp, flat=True)
                if row is not None:
                    rows.append(row.to_dict())
            return pd.DataFrame(rows)
        all_rows = run(full, full.index)
        selected_rows = run(filtered, filtered.decision_index)
        self.assertEqual(len(all_rows), 2)
        pd.testing.assert_frame_equal(all_rows, selected_rows)
        self.assertLess(len(filtered.decision_index), len(full.index))
        self.assertIn(pd.Timestamp("2026-10-05T15:05Z"), filtered.decision_index)
        self.assertIsNone(full.arm)
        self.assertIsNone(filtered.arm)
        full_cancels = [(x["timestamp"], x["reason"]) for x in full.audits if x["action"] == "cancel"]
        filtered_cancels = [(x["timestamp"], x["reason"]) for x in filtered.audits if x["action"] == "cancel"]
        self.assertEqual(full_cancels, filtered_cancels)

    def test_r19_london_clock_handles_dst_mismatch_week(self):
        for day, arm_hour_utc in (("2025-10-20", 14), ("2025-10-27", 15)):
            market = range_market(day=day, london=True)
            candidate = build_r19(market)
            self.assertEqual(len(candidate["signals"]), 1)
            row = candidate["signals"].iloc[0]
            self.assertEqual(row.arm_time.hour, arm_hour_utc)
            self.assertEqual(row.arm_time.tz_convert("Europe/London").strftime("%H:%M"), "15:05")
            self.assertEqual(row.hold_minutes, 30)
            self.assertEqual(candidate["config"]["max_entries_per_ny_session"], 1)

    def test_future_changes_do_not_change_earlier_range_or_shock_intents(self):
        for builder, market, cutoff in ((build_r13, range_market(), 3), (build_r14, shock_market(), 4)):
            with self.subTest(builder=builder.__name__):
                before = builder(market)["signals"]
                t = market["5m"].index[cutoff]
                changed = {key: value.copy() for key, value in market.items()}
                changed["5m"].loc[changed["5m"].index > t, ["open", "high", "low", "close", "atr14"]] = [300., 400., 200., 350., 1000.]
                after = builder(changed)["signals"]
                pd.testing.assert_frame_equal(before.loc[before.index <= t], after.loc[after.index <= t])


if __name__ == "__main__":
    unittest.main()
