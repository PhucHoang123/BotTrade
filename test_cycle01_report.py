"""Synthetic accounting and rendering tests for the C01 report helpers."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from cycle01_report import (calendar_tables, clean_json, research_metrics,
                            write_dashboard, write_results_md)


def trade(day, net, commission=2.0, slippage=2.0, entry_hour=12):
    # gross_dollars is after fill slippage and before commission, matching the
    # suite engine.  The pre-cost reference is net + commission + slippage.
    return {
        "ny_session": day,
        "entry_time": f"{day}T{entry_hour:02d}:01:00+00:00",
        "exit_time": f"{day}T{entry_hour:02d}:31:00+00:00",
        "net_dollars": net,
        "gross_dollars": net + commission,
        "commission_dollars": commission,
        "slippage_dollars": slippage,
    }


class Cycle01ReportTests(unittest.TestCase):
    def test_research_metrics_reconcile_costs_and_exact_drawdown(self):
        trades = [trade("2025-01-02", 18), trade("2025-01-03", -12),
                  trade("2025-02-03", -4)]
        result = {
            "trades": trades, "status": "completed", "error": None,
            "open_position": None, "final_equity": 25002,
            "max_marked_drawdown": 25, "last_processed": "2025-02-03T14:00:00+00:00",
            "breach": None, "permanently_disabled": False,
        }
        metrics = research_metrics(result, 2)
        self.assertEqual(metrics["trades"], 3)
        self.assertEqual(metrics["trades_per_eligible_month"], 1.5)
        self.assertEqual(metrics["net_pnl"], 2)
        self.assertEqual(metrics["reference_pnl_before_costs"], 14)
        self.assertEqual(metrics["commissions"], 6)
        self.assertEqual(metrics["slippage_dollars"], 6)
        self.assertEqual(metrics["total_modeled_costs"], 12)
        self.assertTrue(metrics["accounting_reconciled"])
        self.assertTrue(metrics["cash_to_trade_ledger_reconciled"])
        self.assertAlmostEqual(metrics["win_rate"], 100 / 3)
        self.assertEqual(metrics["average_win"], 18)
        self.assertEqual(metrics["average_loss"], -8)
        self.assertAlmostEqual(metrics["expectancy_dollars"], 2 / 3)
        self.assertAlmostEqual(metrics["profit_factor"], 18 / 16)
        self.assertEqual(metrics["longest_losing_streak"], 2)
        self.assertEqual(metrics["max_marked_drawdown"], 25)
        self.assertAlmostEqual(metrics["net_to_max_drawdown"], 2 / 25)
        self.assertEqual(metrics["final_equity"], 25002)
        self.assertFalse(metrics["unfinished"])

    def test_failed_open_result_is_explicit_and_override_drawdown_wins(self):
        result = {"trades": [], "status": "failed_data", "error": {"reason": "gap"},
                  "open_position": {"side": 1}, "final_equity": 25000,
                  "max_marked_drawdown": 99}
        metrics = research_metrics(result, 0, max_marked_drawdown=7)
        self.assertIsNone(metrics["trades_per_eligible_month"])
        self.assertIsNone(metrics["win_rate"])
        self.assertIsNone(metrics["expectancy_dollars"])
        self.assertTrue(metrics["open_position"])
        self.assertTrue(metrics["unfinished"])
        self.assertEqual(metrics["error"], {"reason": "gap"})
        self.assertEqual(metrics["max_marked_drawdown"], 7)
        self.assertIsNone(metrics["cash_to_trade_ledger_reconciled"])

    def test_result_cash_mismatch_is_not_called_reconciled(self):
        result = {"trades": [trade("2025-01-02", 8)], "status": "completed",
                  "error": None, "open_position": None, "final_equity": 25009,
                  "max_marked_drawdown": 2}
        metrics = research_metrics(result, 1)
        self.assertFalse(metrics["cash_to_trade_ledger_reconciled"])
        self.assertFalse(metrics["accounting_reconciled"])

    def test_calendar_tables_keep_zero_months_and_use_captured_path(self):
        trades = [trade("2025-01-02", 8)]
        eligible = ["2025-01-02", "2025-02-03", "2026-01-02"]
        path = [
            {"timestamp": "2025-01-02T12:00:00Z", "ny_session": "2025-01-02", "equity": 25000},
            {"timestamp": "2025-01-02T12:01:00Z", "ny_session": "2025-01-02", "equity": 25010},
            {"timestamp": "2025-01-02T12:02:00Z", "ny_session": "2025-01-02", "equity": 24990},
            {"timestamp": "2025-01-02T12:03:00Z", "ny_session": "2025-01-02", "equity": 25008},
            {"timestamp": "2025-02-03T12:00:00Z", "ny_session": "2025-02-03", "equity": 25008},
        ]
        monthly, yearly = calendar_tables(trades, eligible, path=path)
        self.assertEqual(monthly.period.tolist(), ["2025-01", "2025-02", "2026-01"])
        february = monthly.loc[monthly.period.eq("2025-02")].iloc[0]
        self.assertEqual(february.trades, 0)
        self.assertEqual(february.net_pnl, 0)
        self.assertEqual(february.max_marked_drawdown, 0)
        january = monthly.loc[monthly.period.eq("2025-01")].iloc[0]
        self.assertEqual(january.max_marked_drawdown, 20)
        no_path = monthly.loc[monthly.period.eq("2026-01")].iloc[0]
        self.assertTrue(pd.isna(no_path.max_marked_drawdown))
        self.assertEqual(yearly.period.tolist(), ["2025", "2026"])
        self.assertEqual(yearly.loc[yearly.period.eq("2025"), "trades"].iloc[0], 1)
        self.assertEqual(yearly.loc[yearly.period.eq("2025"), "max_marked_drawdown"].iloc[0], 20)

    def test_trade_outside_eligible_dates_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "outside eligible"):
            calendar_tables([trade("2025-01-03", 5)], ["2025-01-02"])

    def test_datetime_index_is_accepted_as_eligible_calendar(self):
        dates = pd.DatetimeIndex(["2025-01-02", "2025-02-03"])
        monthly, yearly = calendar_tables([], dates)
        self.assertEqual(monthly.period.tolist(), ["2025-01", "2025-02"])
        self.assertEqual(yearly.period.tolist(), ["2025"])

    def test_clean_json_is_strict_and_recursive(self):
        value = clean_json({"nan": np.nan, "inf": np.inf, "n": np.int64(3),
                            "time": pd.Timestamp("2025-01-02", tz="UTC"),
                            "set": {"b", "a"}})
        self.assertEqual(value["nan"], None)
        self.assertEqual(value["inf"], None)
        self.assertEqual(value["n"], 3)
        self.assertEqual(value["set"], ["a", "b"])
        json.dumps(value, allow_nan=False)

    def test_writers_state_scope_and_escape_metadata(self):
        performance = [{"period": "full", "mode": "research", "trades": 1,
                        "net_pnl": 8, "status": "completed"},
                       {"period": "full", "mode": "protected", "trades": 0,
                        "net_pnl": 0, "status": "completed"}]
        monthly = [{"period": "2025-01", "eligible_days": 1, "trades": 1, "net_pnl": 8}]
        yearly = [{"period": "2025", "eligible_days": 1, "trades": 1, "net_pnl": 8}]
        with tempfile.TemporaryDirectory() as folder:
            dashboard = write_dashboard(folder, performance, monthly, yearly,
                                        {"unsafe": "<tag>"}, "screen failed")
            results = write_results_md(folder, performance, monthly, yearly,
                                       {"cache": "previously viewed"}, "screen failed")
            page = dashboard.read_text(encoding="utf-8")
            text = results.read_text(encoding="utf-8")
            self.assertIn("C01 pre-New-York", page)
            self.assertIn("fixed-one-contract research", page)
            self.assertIn("account-constrained", page)
            self.assertIn("Retrospective, previously viewed data", page)
            self.assertNotIn("<tag>", page)
            self.assertIn("Every eligible calendar month", text)
            self.assertIn("previously viewed historical data", text)


if __name__ == "__main__":
    unittest.main()
