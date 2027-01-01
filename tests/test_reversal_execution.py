"""Fill-dependent eligibility and position-aware reversal event processing."""
import unittest
import pandas as pd
from suite_engine import ExecutionData, run_candidate
from tests.test_suite_engine import minute_frame, candidate


class ReversalExecutionTests(unittest.TestCase):
    def test_minimum_atr_risk_and_target_room_use_actual_rounded_fill(self):
        frame = minute_frame()
        spec = candidate(frame, stops=[1998.], target_r=1.)
        spec['signals']['min_stop_distance'] = 2.2
        result = run_candidate(ExecutionData(frame), spec)
        self.assertEqual(result['diagnostics']['minimum_risk_rejected'], 1)
        spec['signals']['min_stop_distance'] = 2.
        spec.pop('_execution_cache', None)
        spec['signals']['target_ceiling'] = 2002.1
        result = run_candidate(ExecutionData(frame), spec)
        self.assertEqual(result['diagnostics']['insufficient_target_room'], 1)
        spec['signals']['target_ceiling'] = 2002.2
        spec.pop('_execution_cache', None)
        frame.loc[frame.index[2], 'high'] = 2003.
        result = run_candidate(ExecutionData(frame), spec, capture_path=True)
        trade = result['trades'][0]
        self.assertAlmostEqual(trade['target'], 2002.2)
        path = pd.DataFrame(result['path'])
        self.assertAlmostEqual((path.equity.cummax()-path.equity).max(), result['max_marked_drawdown'])

    def test_rejected_event_consumes_attempt_key(self):
        frame = minute_frame()
        spec = candidate(frame, positions=(1, 3), stops=[1998., 1998.], target_r=1.)
        spec['signals']['one_attempt_key'] = 'one-edge-one-session'
        spec['signals']['min_stop_distance'] = [3., 1.]
        result = run_candidate(ExecutionData(frame), spec)
        self.assertEqual(result['trades'], [])
        self.assertEqual(result['diagnostics']['minimum_risk_rejected'], 1)
        self.assertEqual(result['diagnostics']['repeated_event_attempt'], 1)

    def test_stream_is_fresh_per_run_and_observes_exposure_before_open_exit(self):
        frame = minute_frame(periods=9)
        spec = candidate(frame, positions=(1,), hold=2)
        recorded = []
        class Stream:
            index = frame.index
            def step(self, stamp, flat):
                recorded.append((stamp, flat))
                if stamp == frame.index[1]:
                    return spec['signals'].iloc[0]
                return None
        spec['signal_stream_factory'] = Stream
        for _ in range(2):
            result = run_candidate(ExecutionData(frame), spec)
            self.assertEqual(len(result['trades']), 1)
            self.assertEqual(result['diagnostics']['entry_signals'], 1)
        self.assertEqual(recorded[:9], recorded[9:])
        self.assertFalse(dict(recorded[:9])[frame.index[3]])  # still held before time-stop open
        self.assertTrue(dict(recorded[:9])[frame.index[4]])

    def test_stream_consumes_missing_execution_open_without_moving_fill(self):
        full = minute_frame(periods=8)
        missing = full.index[1]
        spec = candidate(full, positions=(1,))
        class Stream:
            index = full.index
            def step(self, stamp, flat):
                return spec['signals'].iloc[0] if stamp == missing else None
        spec['signal_stream_factory'] = Stream
        result = run_candidate(ExecutionData(full.drop(missing)), spec)
        self.assertEqual(result['trades'], [])
        self.assertEqual(result['diagnostics']['missing_entry_minute'], 1)
        self.assertEqual(result['diagnostics']['entry_signals'], 1)
        self.assertEqual(result['emitted_signals'][0]['prospective_fill_time'], missing.isoformat())


if __name__ == '__main__':
    unittest.main()
