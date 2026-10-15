import unittest
import pandas as pd
from prepare_mgc_timeframes import native_bars, aggregate, enrich, validate


def fixture(times,ids=None):
    n=len(times)
    return pd.DataFrame(dict(timestamp=pd.to_datetime(times,utc=True),
        open=[100+i for i in range(n)],high=[102+i for i in range(n)],
        low=[99+i for i in range(n)],close=[101+i for i in range(n)],
        volume=[10]*n,instrument_id=ids or [1]*n))


class TimeframeAggregationTests(unittest.TestCase):
    def test_five_minute_ohlcv_and_availability(self):
        f=fixture(pd.date_range('2026-10-05T12:00:00Z',periods=5,freq='min'))
        out=aggregate(native_bars(f,60),5,60)
        self.assertEqual(len(out),1)
        r=out.iloc[0]
        self.assertEqual((r.open,r.high,r.low,r.close,r.volume),(100,106,99,105,50))
        self.assertEqual(r.available_at,pd.Timestamp('2026-10-05T12:05:00Z'))
        self.assertEqual(r.unobserved_slots,0)

    def test_missing_minute_not_filled_and_roll_flagged(self):
        f=fixture(['2026-10-05T12:00:00Z','2026-10-05T12:02:00Z'],[1,2])
        r=aggregate(native_bars(f,60),5,60).iloc[0]
        self.assertEqual(r.volume,20)
        self.assertEqual(r.unobserved_slots,3)
        self.assertTrue(r.multiple_contracts)
        self.assertEqual(r.instrument_ids,'1|2')

    def test_dst_session_uses_calendar_boundaries(self):
        f=fixture(['2026-03-08T12:00:00Z'])
        r=aggregate(native_bars(f,60),'daily_session',60).iloc[0]
        self.assertEqual(r.bar_start,pd.Timestamp('2026-03-07T23:00:00Z'))
        self.assertEqual(r.bar_end,pd.Timestamp('2026-03-08T22:00:00Z'))
        self.assertEqual(r.source_grid_slots,23*60)

    def test_partial_year_cannot_be_available_early(self):
        f=fixture(['2026-10-13T12:00:00Z'])
        day=aggregate(native_bars(f,60),'daily_session',60)
        yearly=enrich(aggregate(day,'yearly_session'),[])
        r=yearly.iloc[0]
        self.assertTrue(r.partial_period)
        self.assertEqual(r.available_at,pd.Timestamp('2026-12-31T23:00:00Z'))

    def test_quality_flags_overlap_utc_dates(self):
        f=fixture(['2026-10-05T12:00:00Z'])
        r=enrich(native_bars(f,60),[dict(date='2026-10-05',condition='degraded')]).iloc[0]
        self.assertTrue(r.provider_quality_flagged)

    def test_native_duplicates_rejected(self):
        f=fixture(['2026-10-05T12:00:00Z','2026-10-05T12:00:00Z'])
        with self.assertRaises(ValueError):
            validate(f,60)
