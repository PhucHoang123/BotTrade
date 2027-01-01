import unittest

import pandas as pd

from experiments.mnq_eod_account_overlay import simulate_account


def trades(values):
    return pd.DataFrame({
        "position_free_at": pd.date_range("2026-01-02T15:00:00Z", periods=len(values), freq="D"),
        "net_dollars": values,
        "commission_dollars": 1.0,
        "slippage_dollars": 1.0,
    })


class MnqEodAccountOverlayTests(unittest.TestCase):
    def test_pass_stops_later_trades(self):
        summary, ledger, used = simulate_account(trades([500.0, 800.0, -1000.0]))
        self.assertEqual(summary["status"], "passed")
        self.assertEqual(summary["trades"], 2)
        self.assertEqual(len(ledger), 2)
        self.assertEqual(len(used), 2)
        self.assertEqual(summary["final_balance"], 26_300.0)

    def test_prior_eod_balance_trails_floor_then_breaches(self):
        summary, _, _ = simulate_account(trades([600.0, -1100.0]))
        self.assertEqual(summary["status"], "breached")
        self.assertEqual(summary["active_floor_at_stop"], 24_600.0)
        self.assertEqual(summary["final_balance"], 24_500.0)

    def test_cushion_scaling_starts_at_five_and_decreases(self):
        summary, ledger, used = simulate_account(
            trades([-60.0, -60.0]), max_contracts=5
        )
        self.assertEqual(used.quantity.tolist(), [5, 3])
        self.assertEqual(ledger.trade_net_pnl.tolist(), [-300.0, -180.0])
        self.assertEqual(summary["maximum_quantity"], 5)


if __name__ == "__main__":
    unittest.main()
