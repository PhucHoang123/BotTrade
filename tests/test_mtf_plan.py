import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from plan_mgc_timeframes import BASE_REQUEST, cached_minute, plan


class TimeframePlanTests(unittest.TestCase):
    def fixture(self, root):
        folder=root/'data/databento/MGC_v_0_20211014_20261014'
        folder.mkdir(parents=True)
        meta=dict(request=dict(BASE_REQUEST,schema='ohlcv-1m'),rows=1,
                  first_timestamp='2021-10-14T00:00:00+00:00',last_timestamp='2021-10-14T00:00:00+00:00')
        (folder/'manifest.json').write_text(json.dumps(meta))
        (folder/'audit_summary.json').write_text(json.dumps(dict(rows=1,first=meta['first_timestamp'],last=meta['last_timestamp'])))
        (folder/'history.dbn').write_bytes(b'fixture')
        (folder/'candles.csv').write_text('fixture')

    def test_reuses_minutes_and_only_estimates_other_schemas(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            self.fixture(root)
            client=Mock()
            available=dict(start='2020-01-01T00:00:00Z',end='2026-10-15T00:00:00Z')
            client.metadata.get_dataset_range.return_value={'schema':{s:available for s in ('ohlcv-1s','ohlcv-1m','ohlcv-1h','ohlcv-1d')}}
            client.metadata.get_cost.side_effect=[10,.2,.01]
            result=plan(client,root)
            self.assertAlmostEqual(result['total_estimated_new_cost_usd'],10.21)
            self.assertEqual(client.metadata.get_cost.call_count,3)
            self.assertEqual(result['native_requests'][1]['action'],'REUSE')
            client.timeseries.get_range.assert_not_called()
            client.batch.submit_job.assert_not_called()

    def test_incomplete_cache_blocks_duplicate_purchase(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                cached_minute(Path(tmp))
