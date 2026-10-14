import unittest
from unittest.mock import Mock
from estimate_history import estimate


class HistoryEstimateTests(unittest.TestCase):
    def client(self):
        client=Mock()
        client.metadata.get_dataset_range.return_value={'schema':{'ohlcv-1m':{'start':'2020-01-01T00:00:00Z','end':'2026-10-14T00:00:00Z'}}}
        client.metadata.get_cost.return_value=.25
        return client

    def test_five_year_estimate_never_downloads(self):
        client=self.client()
        result=estimate(client)
        self.assertEqual(result['estimated_cost_usd'],.25)
        self.assertEqual(result['request']['symbols'],['MGC.v.0'])
        self.assertEqual(result['request']['stype_in'],'continuous')
        self.assertFalse(result['downloaded'])
        client.timeseries.get_range.assert_not_called()
        client.batch.submit_job.assert_not_called()

    def test_outside_available_interval_does_not_estimate(self):
        client=self.client()
        with self.assertRaises(ValueError): estimate(client,start='2019-01-01')
        client.metadata.get_cost.assert_not_called()

    def test_invalid_provider_cost_rejected(self):
        for value in (-1,float('nan'),float('inf')):
            client=self.client();client.metadata.get_cost.return_value=value
            with self.assertRaises(ValueError): estimate(client)
