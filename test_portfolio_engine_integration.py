"""End-to-end checks for the frozen portfolio router and tiered safeguard."""
import unittest

import pandas as pd

from portfolio_risk import TieredPortfolioRiskPolicy
from portfolio_strategy import COMPONENTS, route_components
from suite_engine import ExecutionData, run_candidate


def winning_sessions():
    """Three synthetic NY sessions with three deterministic winners each."""
    timestamps = []
    for day in ("2026-01-05", "2026-01-06", "2026-01-07"):
        timestamps.extend(pd.date_range(
            f"{day} 14:00", periods=3, freq="min", tz="UTC",
        ))
    index = pd.DatetimeIndex(timestamps)
    minute = pd.DataFrame({
        "open": 2000.0,
        "high": 2020.0,
        "low": 1999.5,
        "close": 2000.0,
        "instrument_id": 1,
    }, index=index)
    signals = pd.DataFrame({
        "side": 1,
        "stop": float("nan"),
        "stop_distance": 1.0,
        "hold_minutes": 30,
        "entry_reason": "synthetic tier progression",
        "instrument_id": 1,
        "signal_time": index,
        "source_available_at": index,
        "target_r": 10.0,
        "strategy_id": "S01",
        "regime_id": COMPONENTS["S01"]["regime_id"],
        "router_tie_break": "sole_intent",
    }, index=index)
    candidate = {
        "signals": signals,
        "config": {
            "entry_timezone": "America/New_York",
            "entry_start_minute": 420,
            "entry_end_minute": 660,
            "target_r": None,
            "max_entries_per_ny_session": 3,
            "one_per_direction": False,
        },
    }
    return minute, candidate


def component_signals(strategy_id, stamp=None, stop_distance=None):
    columns = [
        "side", "stop", "stop_distance", "hold_minutes", "entry_reason",
        "instrument_id", "signal_time", "source_available_at", "target_r",
        "strategy_id", "regime_id",
    ]
    if stamp is None:
        frame = pd.DataFrame(columns=columns)
        frame.index = pd.DatetimeIndex([], tz="UTC")
        return frame
    frame = pd.DataFrame([{
        "side": 1,
        "stop": float("nan"),
        "stop_distance": stop_distance,
        "hold_minutes": 30,
        "entry_reason": f"{strategy_id} router parity",
        "instrument_id": 1,
        "signal_time": stamp,
        "source_available_at": stamp,
        "target_r": COMPONENTS[strategy_id]["target_r"],
        "strategy_id": strategy_id,
        "regime_id": COMPONENTS[strategy_id]["regime_id"],
    }], index=pd.DatetimeIndex([stamp]))
    return frame[columns]


class PortfolioEngineIntegrationTests(unittest.TestCase):
    def test_winning_sessions_lock_floor_and_activate_growth_tiers(self):
        minute, candidate = winning_sessions()
        result = run_candidate(
            ExecutionData(minute), candidate, mode="protected",
            commission=1.0, slippage=0.1,
            risk_policy=TieredPortfolioRiskPolicy(), capture_path=True,
        )

        self.assertEqual(result["status"], "completed")
        self.assertIsNone(result["error"])
        self.assertIsNone(result["breach"])
        self.assertFalse(result["permanently_disabled"])
        self.assertIsNone(result["open_position"])
        self.assertEqual(result["candles_processed"], len(minute))
        self.assertEqual(result["last_processed"], minute.index[-1].isoformat())
        self.assertEqual(result["loss_threshold"], 25100.0)

        trades = result["trades"]
        self.assertEqual(len(trades), 9)
        self.assertAlmostEqual(
            result["final_equity"],
            25000.0 + sum(trade["net_dollars"] for trade in trades),
        )
        self.assertEqual([trade["risk_tier"] for trade in trades],
                         ["green"] * 6
                         + ["locked_growth_1"]
                         + ["locked_growth_2"] * 2)
        self.assertEqual([trade["quantity"] for trade in trades],
                         [3] * 6 + [5] * 3)
        self.assertFalse(any(trade["floor_locked_at_entry"]
                             for trade in trades[:6]))
        self.assertTrue(all(trade["floor_locked_at_entry"]
                            for trade in trades[6:]))

        caps = {"green": 50.0, "locked_growth_1": 75.0,
                "locked_growth_2": 100.0}
        for trade in trades:
            with self.subTest(entry_time=trade["entry_time"]):
                self.assertEqual(trade["absolute_cap_dollars_at_entry"],
                                 caps[trade["risk_tier"]])
                self.assertLessEqual(trade["planned_stop_loss"],
                                     trade["risk_budget"] + 1e-8)
                self.assertLessEqual(trade["risk_budget"],
                                     caps[trade["risk_tier"]] + 1e-8)
                self.assertLessEqual(trade["quantity"], 5)

    def test_router_planned_cost_matches_protected_engine_entry(self):
        stamp = pd.Timestamp("2026-01-05T14:00:00Z")
        minute = pd.DataFrame({
            "open": [2000.0], "high": [2003.0], "low": [1999.5],
            "close": [2000.0], "instrument_id": [1],
        }, index=pd.DatetimeIndex([stamp]))
        components = {
            strategy_id: {"signals": component_signals(strategy_id)}
            for strategy_id in COMPONENTS
        }
        components["S01"] = {
            "signals": component_signals("S01", stamp, 1.0),
        }
        components["S04"] = {
            "signals": component_signals("S04", stamp, 2.0),
        }

        signals, audit, diagnostics = route_components(
            {"minute": minute}, components,
        )
        self.assertEqual(diagnostics["selected_intents"], 1)
        self.assertEqual(audit.disposition.value_counts().to_dict(),
                         {"selected": 1, "suppressed": 1})
        selected = signals.iloc[0]
        self.assertEqual(selected["strategy_id"], "S01")

        candidate = {
            "signals": signals,
            "config": {
                "entry_timezone": "America/New_York",
                "entry_start_minute": 420,
                "entry_end_minute": 660,
                "target_r": None,
                "max_entries_per_ny_session": 3,
                "one_per_direction": False,
            },
        }
        result = run_candidate(
            ExecutionData(minute), candidate, mode="protected",
            commission=1.0, slippage=0.1,
            risk_policy=TieredPortfolioRiskPolicy(),
        )
        self.assertEqual(result["status"], "completed")
        self.assertEqual(len(result["trades"]), 1)
        trade = result["trades"][0]
        self.assertAlmostEqual(trade["entry_price"],
                               selected["router_planned_entry_fill"])
        self.assertAlmostEqual(trade["stop"], selected["router_planned_stop"])
        self.assertAlmostEqual(trade["initial_r"],
                               selected["router_planned_stop_distance_points"])
        self.assertAlmostEqual(
            trade["planned_stop_loss"] / trade["quantity"],
            selected["planned_one_contract_loss"],
        )
        self.assertEqual(trade["router_tie_break"],
                         "same_direction_lowest_planned_loss")


if __name__ == "__main__":
    unittest.main()
