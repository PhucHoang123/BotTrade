import json
import hashlib
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from reversal_events import build_r20


def fixture(side=-1):
    T = pd.Timestamp("2024-01-11T13:30Z")
    minute_index = pd.date_range(T-pd.Timedelta(minutes=15), T+pd.Timedelta(minutes=21), freq="min")
    minute = pd.DataFrame(dict(open=100., high=101., low=99., close=100., volume=1,
                              instrument_id=1, eligible=True), index=minute_index)
    index = pd.date_range(T-pd.Timedelta(minutes=5), T+pd.Timedelta(minutes=20), freq="5min")
    five = pd.DataFrame(dict(open=100., high=101., low=99., close=100., volume=5,
                            instrument_id=1, eligible=True, atr14=2.), index=index)
    five["bar_start"] = index-pd.Timedelta(minutes=5)
    five["bar_end"] = index
    five["available_at"] = index
    if side == -1:
        five.loc[T+pd.Timedelta(minutes=5), ["open","high","low","close"]] = [100.,103.,100.,102.]
        five.loc[T+pd.Timedelta(minutes=10), ["open","high","low","close"]] = [102.,104.,99.5,100.]
    else:
        five.loc[T+pd.Timedelta(minutes=5), ["open","high","low","close"]] = [100.,100.,97.,98.]
        five.loc[T+pd.Timedelta(minutes=10), ["open","high","low","close"]] = [98.,100.5,96.,100.]
    calendar = pd.DataFrame([dict(timestamp=T.isoformat(), event="CPI", releaseperiod="2023-12",
        sourceURL="https://www.bls.gov/news.release/archives/cpi_01112024.htm",
        verification="official_archived_release_embargo_header", event_id="CPI_2024-01-11")])
    return {"minute":minute,"5m":five}, calendar, T


class ReversalEventTests(unittest.TestCase):
    def test_short_impulse_then_first_completed_reversal(self):
        m,c,T = fixture()
        result = build_r20(m,c)
        self.assertEqual(len(result["signals"]), 1)
        row = result["signals"].iloc[0]
        self.assertEqual(row.signal_time, T+pd.Timedelta(minutes=10))
        self.assertEqual(row.side, -1)
        self.assertAlmostEqual(row.stop, 104.1)
        self.assertEqual(row.min_stop_distance, 1.)
        self.assertEqual(row.atr_available_at, T)
        self.assertEqual(row.pre_release_close, 100.)
        self.assertEqual(row.hold_minutes, 30)
        self.assertEqual(result["config"]["target_r"], 1.)
        self.assertEqual(row.one_attempt_key, "CPI_2024-01-11")

    def test_long_exact_mirror_and_no_initial_impulse_entry(self):
        m,c,T = fixture(1)
        result = build_r20(m,c)
        row = result["signals"].iloc[0]
        self.assertEqual(row.side, 1)
        self.assertAlmostEqual(row.stop, 95.9)
        self.assertNotIn(T+pd.Timedelta(minutes=5), result["signals"].index)

    def test_gap_and_roll_cancel_event(self):
        for which in ("pre_gap", "trigger_gap", "roll"):
            m,c,T = fixture()
            if which == "pre_gap":
                m["minute"] = m["minute"].drop(T-pd.Timedelta(minutes=1))
            elif which == "trigger_gap":
                m["5m"] = m["5m"].drop(T+pd.Timedelta(minutes=10))
            else:
                m["5m"].loc[T+pd.Timedelta(minutes=10):, "instrument_id"] = 2
            self.assertTrue(build_r20(m,c)["signals"].empty)

    def test_reversal_deadline_includes_twenty_but_not_twentyfive(self):
        m,c,T = fixture()
        for elapsed in (10,15):
            m["5m"].loc[T+pd.Timedelta(minutes=elapsed), ["open","high","low","close"]] = [102.,104.,101.5,102.]
        m["5m"].loc[T+pd.Timedelta(minutes=20), ["open","high","low","close"]] = [102.,104.,99.5,100.]
        row = build_r20(m,c)["signals"].iloc[0]
        self.assertEqual(row.signal_time, T+pd.Timedelta(minutes=20))
        m["5m"].loc[T+pd.Timedelta(minutes=20), "close"] = 102.
        self.assertTrue(build_r20(m,c)["signals"].empty)

    def test_future_post_release_data_cannot_change_earlier_decision(self):
        m,c,T = fixture()
        earlier = build_r20(m,c)["signals"]
        # Later bars and their ATRs are unavailable to theT+10decision.
        m["5m"].loc[T+pd.Timedelta(minutes=15):, ["open","high","low","close","atr14"]] *= 50
        m["minute"].loc[T+pd.Timedelta(minutes=11):, ["open","high","low","close"]] *= 20
        later = build_r20(m,c)["signals"]
        pd.testing.assert_frame_equal(earlier, later)

    def test_latest_invalid_atr_is_barrier_and_unverified_calendar_rejected(self):
        m,c,T = fixture()
        m["5m"].loc[T, "eligible"] = False
        self.assertTrue(build_r20(m,c)["signals"].empty)
        c["verification"] = "guessed_first_friday"
        with self.assertRaisesRegex(ValueError, "Unverified"):
            build_r20(m,c)

    def test_actual_calendar_shutdown_exceptions_dst_and_completeness(self):
        folder = Path(__file__).resolve().parent.parent/'data'/'reference'
        c = pd.read_csv(folder/"reversal_calendar.csv")
        meta = json.loads((folder/"reversal_calendar.json").read_text())
        self.assertEqual(hashlib.sha256((folder/"reversal_calendar.csv").read_bytes()).hexdigest(), meta["csv_sha256"])
        self.assertEqual(len(c), 117)
        self.assertEqual(meta["status"], "COMPLETE_VERIFIED_FOR_CACHED_REQUEST")
        self.assertEqual(c.event.value_counts().to_dict(), {"NFP":59,"CPI":58})
        self.assertTrue(c.verification.eq("official_archived_release_embargo_header").all())
        stamps = pd.to_datetime(c.timestamp, utc=True)
        local = stamps.dt.tz_convert("America/New_York")
        self.assertTrue(((local.dt.hour == 8) & (local.dt.minute == 30)).all())
        for row, stamp in zip(c.itertuples(), local):
            self.assertIn(stamp.strftime("%m%d%Y"), row.sourceURL)
        self.assertFalse(c.releaseperiod.eq("2025-10").any())
        for event,expected in (("CPI","2025-10-24"),("NFP","2025-11-20")):
            row = c.loc[(c.event == event) & (c.releaseperiod == "2025-09")].iloc[0]
            self.assertTrue(row.timestamp.startswith(expected))


if __name__ == "__main__":
    unittest.main()
