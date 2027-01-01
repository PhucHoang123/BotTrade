import unittest
import pandas as pd

from suite_coverage import build_coverage


def minutes_for(day, contract=1):
    start = (pd.Timestamp(day) + pd.Timedelta(hours=2)).tz_localize("America/New_York")
    end = (pd.Timestamp(day) + pd.Timedelta(hours=14)).tz_localize("America/New_York")
    index = pd.date_range(start, end, freq="min").tz_convert("UTC")
    return pd.DataFrame(dict(open=100., high=101., low=99., close=100., volume=1, instrument_id=contract, eligible=True, provider_quality_flagged=False), index=index)


class SuiteCoverageTests(unittest.TestCase):
    def test_full_morning_and_missing_last_execution_bar(self):
        minute = minutes_for("2024-03-11")
        row = build_coverage(minute).set_index("date").loc["2024-03-11"]
        self.assertTrue(row.eligible)
        self.assertEqual(row.expected_minutes, 721)
        row = build_coverage(minute.iloc[:-1]).set_index("date").loc["2024-03-11"]
        self.assertFalse(row.eligible)
        self.assertEqual(row.missing_minutes, 1)

    def test_dst_and_same_contract(self):
        before = minutes_for("2024-03-08")
        after = minutes_for("2024-03-11")
        after.loc[after.index[360]:, "instrument_id"] = 2
        table = build_coverage(pd.concat([before, after])).set_index("date")
        self.assertEqual(table.loc["2024-03-08", "window_start"], pd.Timestamp("2024-03-08T07:00Z"))
        self.assertEqual(table.loc["2024-03-11", "window_start"], pd.Timestamp("2024-03-11T06:00Z"))
        self.assertFalse(table.loc["2024-03-11", "eligible"])
        self.assertEqual(table.loc["2024-03-11", "contract_transitions"], 1)

    def test_provider_flags_and_arbitrary_eligibility(self):
        minute = minutes_for("2024-01-02")
        minute.iloc[5, minute.columns.get_loc("provider_quality_flagged")] = True
        minute.iloc[6, minute.columns.get_loc("eligible")] = False
        row = build_coverage(minute).set_index("date").loc["2024-01-02"]
        self.assertFalse(row.eligible)
        self.assertEqual(row.provider_flagged_minutes, 1)
        self.assertEqual(row.ineligible_minutes, 1)

    def test_empty_dates_are_explicit_rejections(self):
        minute = minutes_for("2024-01-02").iloc[:0]
        table = build_coverage(minute)
        self.assertTrue((~table.eligible).all())
        self.assertTrue((table.missing_minutes == 721).all())
        self.assertTrue((pd.to_datetime(table.date).dt.dayofweek < 5).all())


if __name__ == "__main__":
    unittest.main()
