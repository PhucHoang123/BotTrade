"""Focused tests for the London/New York MIDDLE session diagnostic."""
from __future__ import annotations

import unittest

import pandas as pd

from experiments.run_mnq_london_ny_middle_diagnostic import (
    _routing_is_nonoverlapping,
    london_full_mask,
    london_primary_mask,
    metrics,
    ny_middle_mask,
)


class WindowTests(unittest.TestCase):
    def rows(self) -> pd.DataFrame:
        local = pd.to_datetime([
            "2026-01-05 07:59", "2026-01-05 08:00", "2026-01-05 09:59",
            "2026-01-05 10:00", "2026-01-05 10:59", "2026-01-05 11:00",
        ]).tz_localize("Europe/London").tz_convert("UTC")
        return pd.DataFrame({
            "prospective_fill_time": local,
            "session": ["London"] * len(local),
            "time_bucket": ["London early"] * 3 + ["London late"] * 3,
        })

    def test_primary_is_exact_first_two_london_hours(self):
        self.assertEqual(
            london_primary_mask(self.rows()).tolist(),
            [False, True, True, False, False, False],
        )

    def test_full_window_is_exact_existing_three_hours(self):
        self.assertEqual(
            london_full_mask(self.rows()).tolist(),
            [False, True, True, True, True, False],
        )

    def test_ny_middle_uses_frozen_bucket(self):
        local = pd.to_datetime([
            "2026-01-05 09:29", "2026-01-05 09:30",
            "2026-01-05 11:29", "2026-01-05 11:30",
        ]).tz_localize("America/New_York").tz_convert("UTC")
        rows = pd.DataFrame({
            "prospective_fill_time": local,
            "session": ["NY"] * 4,
            "time_bucket": ["NY early", "NY middle", "NY middle", "NY late"],
        })
        self.assertEqual(ny_middle_mask(rows).tolist(), [False, True, True, False])

    def test_london_window_uses_london_clock_across_dst_mismatch_weeks(self):
        # The US and UK change clocks on different dates. Both local 08:00
        # timestamps must remain eligible even though their UTC offsets differ.
        local = pd.DatetimeIndex([
            pd.Timestamp("2026-03-16 08:00", tz="Europe/London"),
            pd.Timestamp("2026-03-30 08:00", tz="Europe/London"),
        ]).tz_convert("UTC")
        rows = pd.DataFrame({
            "prospective_fill_time": local,
            "session": ["London", "London"],
            "time_bucket": ["London early", "London early"],
        })
        self.assertNotEqual(local[0].hour, local[1].hour)
        self.assertEqual(london_primary_mask(rows).tolist(), [True, True])


class MetricAndRoutingTests(unittest.TestCase):
    def test_cost_stress_and_month_denominators_reconcile(self):
        trades = pd.DataFrame({
            "candidate_id": ["a", "b"],
            "entry_time": pd.to_datetime(["2026-01-05T14:30Z", "2026-02-05T14:30Z"]),
            "exit_time": pd.to_datetime(["2026-01-05T14:31Z", "2026-02-05T14:31Z"]),
            "net_dollars": [8.0, -2.0],
            "gross_before_costs": [10.0, 0.0],
        })
        result = metrics("test", "test", trades, ["2026-01-05", "2026-02-05"])
        self.assertEqual(result["gross_before_costs"], 10.0)
        self.assertEqual(result["net_at_2"], 6.0)
        self.assertEqual(result["net_at_5"], 0.0)
        self.assertEqual(result["positive_months_at_2"], 1)
        self.assertEqual(result["months"], 2)

    def test_nonoverlap_requires_full_five_minute_release(self):
        base = pd.DataFrame({
            "entry_time": pd.to_datetime(["2026-01-05T10:00Z", "2026-01-05T10:10Z"]),
            "exit_time": pd.to_datetime(["2026-01-05T10:05Z", "2026-01-05T10:11Z"]),
        })
        self.assertTrue(_routing_is_nonoverlapping(base))
        base.loc[1, "entry_time"] = pd.Timestamp("2026-01-05T10:09Z")
        self.assertFalse(_routing_is_nonoverlapping(base))


if __name__ == "__main__":
    unittest.main()
