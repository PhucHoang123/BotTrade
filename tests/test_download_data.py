import unittest
from unittest.mock import Mock
from download_data import fetch, request_parameters


class DownloaderTests(unittest.TestCase):
    def test_estimate_never_downloads(self):
        client=Mock()
        client.metadata.get_cost.return_value=0.1
        cost, data=fetch(client, request_parameters('MGCZ6','2026-10-05','2026-10-06'))
        self.assertEqual(cost,0.1)
        self.assertIsNone(data)
        client.timeseries.get_range.assert_not_called()

    def test_cost_limit_blocks_download(self):
        client=Mock()
        client.metadata.get_cost.return_value=2
        with self.assertRaises(ValueError):
            fetch(client, {}, download=True, max_cost=1)
        client.timeseries.get_range.assert_not_called()

    def test_download_uses_same_parameters(self):
        client=Mock()
        client.metadata.get_cost.return_value=0.01
        params=request_parameters('MGCZ6','2026-10-05','2026-10-06')
        fetch(client,params,download=True)
        client.timeseries.get_range.assert_called_once_with(**params)

    def test_rejects_bad_ranges_and_continuous_symbol(self):
        for symbol,start,end in [('MGC1!','2026-10-05','2026-10-06'),('MGCZ6','2026-10-06','2026-10-05'),('MGCZ6','2026-10-01','2026-11-01')]:
            with self.subTest(symbol=symbol,start=start):
                with self.assertRaises(ValueError):
                    request_parameters(symbol,start,end)
