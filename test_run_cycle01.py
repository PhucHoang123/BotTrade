import unittest

import pandas as pd

from run_cycle01 import _reconcile_periods, _scope_coverage


class Cycle01RunnerHelperTests(unittest.TestCase):
    def test_scope_coverage_uses_complete_half_open_windows(self):
        table = pd.DataFrame({
            "date": ["2024-12-31", "2025-01-01", "2025-01-02"],
            "eligible": [True, True, False],
            "window_start": pd.to_datetime([
                "2024-12-31 07:00Z", "2025-01-01 07:00Z", "2025-01-02 07:00Z"]),
            "window_end": pd.to_datetime([
                "2024-12-31 14:01Z", "2025-01-01 14:01Z", "2025-01-02 14:01Z"]),
        })
        selected = _scope_coverage(table, "2025-01-01T00:00:00Z", "2025-01-02T00:00:00Z")
        self.assertEqual(selected.date.tolist(), ["2025-01-01"])

    def test_period_reconciliation_detects_changed_trades(self):
        trade = dict(entry_time="2024-11-01T12:01:00Z", exit_time="2024-11-01T13:01:00Z",
                     side=1, quantity=1, net_dollars=10.0, exit_reason="target")
        full = {"trades": [trade]}
        periods = {name: {"trades": ([trade] if name == "reused_validation" else [])}
                   for name, _, _ in __import__("run_cycle01").PERIODS}
        rows = _reconcile_periods(full, periods)
        self.assertTrue(all(row["exact_trade_reconciliation"] for row in rows))
        periods["reused_validation"] = {"trades": [{**trade, "net_dollars": 9.0}]}
        with self.assertRaisesRegex(ValueError, "differ"):
            _reconcile_periods(full, periods)


if __name__ == "__main__":
    unittest.main()
