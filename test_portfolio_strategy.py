"""Focused tests for the frozen five-regime portfolio router."""
from contextlib import contextmanager
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from portfolio_strategy import COMPONENTS, build_portfolio


def minute_market(times, opens=None):
    index = pd.DatetimeIndex(times).tz_convert("UTC")
    values = opens if opens is not None else [2000.0] * len(index)
    return {"minute": pd.DataFrame({"open": values}, index=index)}


def component_candidate(strategy_id, rows=(), *, target_r=None):
    columns = [
        "side", "stop", "stop_distance", "hold_minutes", "entry_reason",
        "instrument_id", "signal_time", "source_available_at",
    ]
    records = []
    index = []
    for item in rows:
        stamp = pd.Timestamp(item["time"])
        index.append(stamp)
        records.append({
            "side": item.get("side", 1),
            "stop": item.get("stop", np.nan),
            "stop_distance": item.get("stop_distance", np.nan),
            "hold_minutes": item.get("hold_minutes", 45),
            "entry_reason": item.get("entry_reason", strategy_id + " synthetic"),
            "instrument_id": item.get("instrument_id", 1),
            "signal_time": stamp,
            "source_available_at": item.get("source_available_at", stamp),
        })
    signals = pd.DataFrame(records, columns=columns)
    signals.index = pd.DatetimeIndex(index, tz="UTC", name="fill_time")
    return {
        "signals": signals,
        "config": {"target_r": COMPONENTS[strategy_id]["target_r"]
                   if target_r is None else target_r},
        "diagnostics": {"source_intents": len(signals)},
    }


@contextmanager
def frozen_builders(candidates):
    with (
        patch("portfolio_strategy.build_a_candidates", return_value={
            "S01": candidates["S01"], "S04": candidates["S04"],
        }),
        patch("portfolio_strategy.build_s08", return_value=candidates["S08"]),
        patch("portfolio_strategy.build_r13", return_value=candidates["R13"]),
        patch("portfolio_strategy.build_r17", return_value=candidates["R17"]),
    ):
        yield


def empty_components():
    return {strategy_id: component_candidate(strategy_id) for strategy_id in COMPONENTS}


class PortfolioStrategyTests(unittest.TestCase):
    def test_attributes_components_and_returns_unique_sorted_composite(self):
        times = pd.to_datetime([
            "2026-01-05T15:00:00Z", "2026-01-05T13:00:00Z",
            "2026-01-05T14:00:00Z", "2026-01-05T12:00:00Z",
            "2026-01-05T16:00:00Z",
        ], utc=True)
        candidates = empty_components()
        for strategy_id, stamp in zip(COMPONENTS, times):
            candidates[strategy_id] = component_candidate(
                strategy_id, [{"time": stamp, "stop_distance": 1.0}],
            )
        market = minute_market(sorted(times))

        with frozen_builders(candidates):
            result = build_portfolio(market)

        signals = result["signals"]
        self.assertEqual(list(result["components"]), list(COMPONENTS))
        self.assertTrue(signals.index.is_monotonic_increasing)
        self.assertTrue(signals.index.is_unique)
        self.assertEqual(len(signals), 5)
        self.assertEqual(set(signals.strategy_id), set(COMPONENTS))
        for strategy_id, component in result["components"].items():
            row = component["signals"].iloc[0]
            self.assertEqual(row.strategy_id, strategy_id)
            self.assertEqual(row.regime_id, COMPONENTS[strategy_id]["regime_id"])
            self.assertEqual(row.target_r, COMPONENTS[strategy_id]["target_r"])
        self.assertIsNone(result["config"]["target_r"])
        self.assertEqual(result["config"]["entry_start_minute"], 420)
        self.assertEqual(result["config"]["entry_end_minute"], 660)
        self.assertEqual(result["config"]["max_entries_per_ny_session"], 3)
        self.assertEqual(set(result["suppression_audit"].disposition), {"selected"})

    def test_opposite_simultaneous_intents_are_all_suppressed(self):
        stamp = pd.Timestamp("2026-01-05T14:00:00Z")
        candidates = empty_components()
        candidates["S01"] = component_candidate(
            "S01", [{"time": stamp, "side": 1, "stop": 1998.0}],
        )
        candidates["S04"] = component_candidate(
            "S04", [{"time": stamp, "side": -1, "stop": 2002.0}],
        )
        with frozen_builders(candidates):
            result = build_portfolio(minute_market([stamp]))

        self.assertTrue(result["signals"].empty)
        audit = result["suppression_audit"]
        self.assertEqual(len(audit), 2)
        self.assertEqual(set(audit.disposition), {"suppressed"})
        self.assertEqual(set(audit.reason), {"simultaneous_opposite_sides"})
        self.assertTrue(audit.selected_strategy_id.isna().all())
        self.assertEqual(result["diagnostics"]["opposite_conflict_timestamps"], 1)

    def test_same_direction_selects_lowest_baseline_planned_loss(self):
        stamp = pd.Timestamp("2026-01-05T14:00:00Z")
        candidates = empty_components()
        candidates["S01"] = component_candidate(
            "S01", [{"time": stamp, "side": 1, "stop": 1995.0}],
        )
        candidates["S04"] = component_candidate(
            "S04", [{"time": stamp, "side": 1, "stop": 1999.0}],
        )
        candidates["S08"] = component_candidate(
            "S08", [{"time": stamp, "side": 1, "stop_distance": 1.0}],
        )
        with frozen_builders(candidates):
            result = build_portfolio(minute_market([stamp], [2000.0]))

        selected = result["signals"].iloc[0]
        self.assertEqual(selected.strategy_id, "S08")
        self.assertAlmostEqual(selected.router_planned_entry_fill, 2000.1)
        self.assertAlmostEqual(selected.router_planned_stop, 1999.1)
        self.assertAlmostEqual(selected.planned_one_contract_loss, 13.0)
        self.assertEqual(selected.router_selection_reason,
                         "same_direction_lowest_planned_loss")
        self.assertEqual(selected.router_tie_break,
                         "same_direction_lowest_planned_loss")
        audit = result["suppression_audit"].set_index("strategy_id")
        self.assertEqual(audit.loc["S08", "disposition"], "selected")
        self.assertEqual(audit.loc["S04", "reason"],
                         "higher_planned_one_contract_loss")
        self.assertEqual(audit.loc["S01", "reason"],
                         "higher_planned_one_contract_loss")

    def test_exact_planned_loss_tie_uses_lexical_strategy_id(self):
        stamp = pd.Timestamp("2026-01-05T14:00:00Z")
        candidates = empty_components()
        for strategy_id in ("R17", "R13"):
            candidates[strategy_id] = component_candidate(
                strategy_id, [{"time": stamp, "side": -1, "stop": 2002.0}],
            )
        with frozen_builders(candidates):
            result = build_portfolio(minute_market([stamp], [2000.0]))

        self.assertEqual(result["signals"].iloc[0].strategy_id, "R13")
        audit = result["suppression_audit"].set_index("strategy_id")
        self.assertEqual(audit.loc["R13", "reason"],
                         "same_direction_lexical_tiebreak")
        self.assertEqual(audit.loc["R17", "reason"],
                         "same_direction_lexical_tiebreak_lost")

    def test_missing_entry_open_is_visible_and_uses_lexical_fallback(self):
        signal_time = pd.Timestamp("2026-01-05T14:00:00Z")
        observed_time = signal_time + pd.Timedelta(minutes=1)
        candidates = empty_components()
        for strategy_id in ("S04", "S01"):
            candidates[strategy_id] = component_candidate(
                strategy_id, [{"time": signal_time, "side": 1, "stop": 1998.0}],
            )
        with frozen_builders(candidates):
            result = build_portfolio(minute_market([observed_time]))

        selected = result["signals"].iloc[0]
        self.assertEqual(selected.strategy_id, "S01")
        self.assertEqual(selected.router_planning_status, "missing_entry_open")
        self.assertTrue(pd.isna(selected.planned_one_contract_loss))
        self.assertEqual(result["diagnostics"]["missing_entry_open_intents"], 2)

    def test_rejects_component_target_drift(self):
        candidates = empty_components()
        candidates["S08"] = component_candidate("S08", target_r=1.5)
        with frozen_builders(candidates):
            with self.assertRaisesRegex(ValueError, "target changed"):
                build_portfolio(minute_market([
                    pd.Timestamp("2026-01-05T14:00:00Z")
                ]))

    def test_rejects_future_source_availability(self):
        stamp = pd.Timestamp("2026-01-05T14:00:00Z")
        candidates = empty_components()
        candidates["S01"] = component_candidate("S01", [{
            "time": stamp,
            "stop_distance": 1.0,
            "source_available_at": stamp + pd.Timedelta(minutes=1),
        }])
        with frozen_builders(candidates):
            with self.assertRaisesRegex(ValueError, "future source"):
                build_portfolio(minute_market([stamp]))

    def test_rejects_missing_signal_timestamp(self):
        stamp = pd.Timestamp("2026-01-05T14:00:00Z")
        candidates = empty_components()
        candidates["S01"] = component_candidate("S01", [{
            "time": stamp,
            "stop_distance": 1.0,
            "source_available_at": pd.NaT,
        }])
        with frozen_builders(candidates):
            with self.assertRaisesRegex(ValueError, "timestamps cannot be missing"):
                build_portfolio(minute_market([stamp]))


if __name__ == "__main__":
    unittest.main()

