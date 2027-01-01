from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from experiments.mnq_frequent_base import CASH_MOMENTUM, TREND_PULLBACK
from experiments.run_mnq_precision_frontier import (
    attach_signal_context,
    executed_source_paths,
    hash_inventory,
    verify_inventory_unchanged,
)


def normalized_rows() -> pd.DataFrame:
    entry = pd.Timestamp("2026-01-05T14:01Z")
    cash_entry = pd.Timestamp("2026-01-05T20:30Z")
    return pd.DataFrame([
        {
            "candidate_id": "TREND_PULLBACK:7",
            "sleeve": TREND_PULLBACK,
            "entry_time": entry,
            "decision_available_at": entry,
        },
        {
            "candidate_id": "CASH_MOMENTUM:8",
            "sleeve": CASH_MOMENTUM,
            "entry_time": cash_entry,
            "decision_available_at": cash_entry - pd.Timedelta(minutes=1),
        },
    ])


def opportunities(*, available: str = "2026-01-05T14:01Z", fill: str = "2026-01-05T14:01Z") -> pd.DataFrame:
    return pd.DataFrame([{
        "opportunity_id": 7,
        "family": TREND_PULLBACK,
        "volume_ratio": 1.4,
        "volatility_ratio": 1.1,
        "five_trend_strength": 0.7,
        "time_bucket": "NY early",
        "source_available_at": available,
        "prospective_fill_time": fill,
    }])


class SignalContextTests(unittest.TestCase):
    def test_context_is_attached_by_candidate_id_and_cash_gets_neutral_values(self):
        result = attach_signal_context(normalized_rows(), opportunities())
        trend = result.loc[result.sleeve.eq(TREND_PULLBACK)].iloc[0]
        cash = result.loc[result.sleeve.eq(CASH_MOMENTUM)].iloc[0]
        self.assertEqual(trend.signal_volume_ratio, 1.4)
        self.assertEqual(trend.signal_time_bucket, "NY early")
        self.assertEqual(cash.signal_volume_ratio, 0.0)
        self.assertEqual(cash.signal_time_bucket, "cash")

    def test_context_after_entry_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "after entry"):
            attach_signal_context(
                normalized_rows(), opportunities(available="2026-01-05T14:02Z")
            )

    def test_context_for_a_different_fill_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "different fill"):
            attach_signal_context(
                normalized_rows(), opportunities(fill="2026-01-05T14:02Z")
            )

    def test_missing_context_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing signal context"):
            attach_signal_context(normalized_rows(), opportunities().iloc[0:0])


class InventoryHashTests(unittest.TestCase):
    def test_executed_source_inventory_is_the_frozen_dependency_set(self):
        paths = executed_source_paths(Path("project"))
        self.assertEqual(set(paths), {
            "mnq_precision_frontier.py",
            "run_mnq_precision_frontier.py",
            "test_mnq_precision_frontier.py",
            "test_run_mnq_precision_frontier.py",
            "mnq_frequent_base.py",
            "run_mnq_frequent_base.py",
            "mnq_adaptive_deck.py",
            "run_mnq_adaptive_deck.py",
            "run_mnq_scalp_walkforward.py",
            "suite_data.py",
        })

    def test_inventory_hash_records_exact_file_and_detects_mutation(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "input.csv"
            path.write_text("a,b\n1,2\n", encoding="utf-8")
            paths = {"input": path}
            before = hash_inventory(paths)
            self.assertEqual(before["input"]["file"], str(path.resolve()))
            self.assertEqual(before["input"]["bytes"], path.stat().st_size)
            verify_inventory_unchanged(paths, before, label="test input")
            path.write_text("a,b\n1,3\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "changed during computation"):
                verify_inventory_unchanged(paths, before, label="test input")

    def test_inventory_hash_rejects_a_missing_declared_file(self):
        with TemporaryDirectory() as folder:
            missing = Path(folder) / "missing.csv"
            with self.assertRaisesRegex(FileNotFoundError, "missing files"):
                hash_inventory({"missing": missing})


if __name__ == "__main__":
    unittest.main()

