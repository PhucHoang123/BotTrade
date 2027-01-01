import unittest
from unittest.mock import Mock

from prepare_mnq_timeframes import (
    BASE_REQUEST,
    NATIVE,
    PREPARED_TIMEFRAMES,
    enforce_cost_cap,
    enforce_total_cost_cap,
    estimate_missing,
)


class MnqDataPlanTests(unittest.TestCase):
    def test_request_and_outputs_match_required_mnq_scope(self):
        self.assertEqual(BASE_REQUEST["symbols"], ["MNQ.v.0"])
        self.assertEqual(
            set(NATIVE), {"ohlcv-1m", "ohlcv-1h", "ohlcv-1d"}
        )
        self.assertEqual(
            PREPARED_TIMEFRAMES,
            (
                "5m",
                "15m",
                "30m",
                "1h",
                "4h",
                "daily_utc_native",
                "daily_session",
                "monthly_session",
                "yearly_session",
            ),
        )

    def test_estimate_uses_metadata_only_for_requested_schemas(self):
        client = Mock()
        client.metadata.get_dataset_range.return_value = {
            "schema": {
                schema: {"start": "2019-01-01", "end": "2027-01-01"}
                for schema in NATIVE
            }
        }
        client.metadata.get_cost.side_effect = [1.25, 0.1]
        estimates, _ = estimate_missing(client, ["ohlcv-1m", "ohlcv-1h"])
        self.assertEqual(estimates, {"ohlcv-1m": 1.25, "ohlcv-1h": 0.1})
        self.assertEqual(client.metadata.get_cost.call_count, 2)
        self.assertFalse(hasattr(client, "timeseries") and client.timeseries.called)

    def test_download_requires_explicit_sufficient_cap(self):
        estimates = {"ohlcv-1m": 1.0, "ohlcv-1h": 0.2, "ohlcv-1d": 0.03}
        with self.assertRaises(ValueError):
            enforce_cost_cap(estimates, None)
        with self.assertRaises(ValueError):
            enforce_cost_cap(estimates, 1.22)
        self.assertAlmostEqual(enforce_cost_cap(estimates, 1.23), 1.23)

    def test_recovery_uses_conservative_worst_case_cap(self):
        original = {"ohlcv-1m": 6.462896, "ohlcv-1h": 0.292472, "ohlcv-1d": 0.015429}
        with self.assertRaises(ValueError):
            enforce_total_cost_cap(original, 0.011792, 6.78)
        self.assertAlmostEqual(
            enforce_total_cost_cap(original, 0.011792, 6.79), 6.782589
        )


if __name__ == "__main__":
    unittest.main()
