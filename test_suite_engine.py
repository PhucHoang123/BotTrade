"""Independent accounting/risk/timing checks for the shared candidate engine."""
import unittest

import numpy as np
import pandas as pd

from ict_backtest import run_ict_backtest
from position_risk import RiskPolicy
from suite_engine import ExecutionData, run_candidate


def minute_frame(start="2024-10-31 11:00", periods=8):
    index = pd.date_range(start, periods=periods, freq="min", tz="UTC")
    return pd.DataFrame({"open": 2000., "high": 2000.5, "low": 1999.5,
                         "close": 2000., "volume": 10, "instrument_id": 1}, index=index)


def candidate(frame, positions=(1,), sides=None, stops=None, hold=90, **config):
    times = frame.index[list(positions)]
    signals = pd.DataFrame(index=times)
    signals["side"] = sides if sides is not None else 1
    signals["stop"] = stops if stops is not None else 1998.
    signals["stop_distance"] = np.nan
    signals["hold_minutes"] = hold
    signals["entry_reason"] = "synthetic deterministic setup"
    signals["signal_time"] = times
    signals["source_available_at"] = times
    signals["instrument_id"] = 1
    cfg = {"entry_timezone": "America/New_York", "entry_start_minute": 420,
           "entry_end_minute": 660, "target_r": 2.,
           "max_filled_entries_per_session": 2, "one_per_direction": False}
    cfg.update(config)
    return {"signals": signals, "config": cfg}


def run(frame, spec, **kwargs):
    return run_candidate(ExecutionData(frame), spec, **kwargs)


class SuiteExecutionTests(unittest.TestCase):
    def test_entry_at_availability_open_and_same_minute_stops_active(self):
        f = minute_frame()
        f.loc[f.index[1], ["open", "high", "low", "close"]] = [2001, 2002, 1997, 2001]
        result = run(f, candidate(f))
        trade = result["trades"][0]
        self.assertEqual(trade["entry_time"], f.index[1].isoformat())
        self.assertAlmostEqual(trade["entry_price"], 2001.1)
        self.assertAlmostEqual(trade["initial_r"], 3.1)
        self.assertEqual(trade["exit_time"], trade["entry_time"])
        self.assertEqual(trade["exit_reason"], "stop")
        self.assertAlmostEqual(trade["net_dollars"], -34)

    def test_same_minute_stop_target_stop_first_for_long_and_short(self):
        f = minute_frame()
        f.loc[f.index[1], ["high", "low"]] = [2005, 1995]
        for side, stop in ((1, 1998.), (-1, 2002.)):
            trade = run(f, candidate(f, sides=[side], stops=[stop]))["trades"][0]
            self.assertEqual(trade["exit_reason"], "stop")
            self.assertEqual(trade["quantity"], 1)
            self.assertAlmostEqual(trade["net_dollars"], -24)
            self.assertAlmostEqual(trade["commission_dollars"], 2)
            self.assertAlmostEqual(trade["slippage_dollars"], 2)

    def test_target_is_2r_from_actual_fill_and_costs_reconcile(self):
        f = minute_frame()
        f.loc[f.index[2], "high"] = 2005
        result = run(f, candidate(f))
        trade = result["trades"][0]
        self.assertAlmostEqual(trade["entry_price"], 2000.1)
        self.assertAlmostEqual(trade["target"], 2004.3)
        self.assertAlmostEqual(trade["exit_price"], 2004.2)
        self.assertAlmostEqual(trade["gross_dollars"], 41)
        self.assertAlmostEqual(trade["net_dollars"], 39)
        self.assertAlmostEqual(result["final_equity"], 25039)
        self.assertAlmostEqual(trade["r_multiple"], 39/21)

    def test_per_signal_target_r_and_portfolio_attribution_are_preserved(self):
        f = minute_frame()
        f.loc[f.index[2], "high"] = 2003
        spec = candidate(f)
        spec["signals"]["target_r"] = 1.0
        spec["signals"]["strategy_id"] = "R13"
        spec["signals"]["regime_id"] = "failed_opening_breakout"
        trade = run(f, spec)["trades"][0]
        self.assertEqual(trade["exit_reason"], "target")
        self.assertAlmostEqual(trade["target_r"], 1.0)
        self.assertAlmostEqual(trade["target"], 2002.2)
        self.assertEqual(trade["strategy_id"], "R13")
        self.assertEqual(trade["regime_id"], "failed_opening_breakout")

    def test_invalid_per_signal_target_r_rejects_entry(self):
        f = minute_frame()
        spec = candidate(f)
        spec["signals"]["target_r"] = 0.0
        result = run(f, spec)
        self.assertEqual(result["trades"], [])
        self.assertEqual(result["diagnostics"]["invalid_target_r"], 1)

    def test_per_signal_target_r_controls_structural_target_room(self):
        f = minute_frame()
        f.loc[f.index[2], "high"] = 2003.
        one_r = candidate(f)
        one_r["signals"]["target_r"] = 1.0
        one_r["signals"]["target_ceiling"] = 2003.0
        accepted = run(f, one_r)
        self.assertEqual(len(accepted["trades"]), 1)
        self.assertAlmostEqual(accepted["trades"][0]["target"], 2002.2)

        two_r = candidate(f)
        two_r["signals"]["target_ceiling"] = 2003.0
        rejected = run(f, two_r)
        self.assertEqual(rejected["trades"], [])
        self.assertEqual(rejected["diagnostics"]["insufficient_target_room"], 1)

    def test_stop_gap_uses_adverse_open_and_slippage(self):
        f = minute_frame()
        f.loc[f.index[2], ["open", "high", "low", "close"]] = [1997, 1997.5, 1996.5, 1997]
        trade = run(f, candidate(f))["trades"][0]
        self.assertEqual(trade["exit_reason"], "stop")
        self.assertAlmostEqual(trade["exit_reference"], 1997)
        self.assertAlmostEqual(trade["exit_price"], 1996.9)
        self.assertAlmostEqual(trade["net_dollars"], -34)

    def test_open_at_absolute_stop_cannot_be_rescued_by_entry_slippage(self):
        for side, stop in ((1, 1998.), (-1, 2002.)):
            with self.subTest(side=side):
                f = minute_frame()
                f.loc[f.index[1], ["open", "high", "low", "close"]] = [stop, stop+.5, stop-.5, stop]
                result = run(f, candidate(f, sides=[side], stops=[stop]))
                self.assertEqual(result["trades"], [])
                self.assertEqual(result["status"], "completed")
                self.assertAlmostEqual(result["final_equity"], 25000)

    def test_mean_exit_executes_at_open_before_that_minutes_extremes(self):
        f = minute_frame()
        f.loc[f.index[2], ["high", "low"]] = [2005, 1997]
        spec = candidate(f)
        spec["mean_exit"] = pd.DataFrame({"exit_long": [True], "exit_short": [False],
                                          "instrument_id": [1]}, index=[f.index[2]])
        trade = run(f, spec)["trades"][0]
        self.assertEqual(trade["exit_reason"], "mean_exit")
        self.assertEqual(trade["exit_time"], f.index[2].isoformat())
        self.assertAlmostEqual(trade["exit_price"], 1999.9)
        self.assertAlmostEqual(trade["net_dollars"], -4)

    def test_time_stop_and_missing_deadline_bar(self):
        f = minute_frame()
        spec = candidate(f, hold=2)
        trade = run(f, spec)["trades"][0]
        self.assertEqual(trade["exit_reason"], "time_stop")
        self.assertEqual(trade["exit_time"], f.index[3].isoformat())
        missing = run(f.drop(f.index[3]), spec)
        self.assertEqual(missing["status"], "failed_data")
        self.assertEqual(missing["trades"], [])
        self.assertIsNotNone(missing["open_position"])

    def test_cutoff_precedes_intrabar_stop_and_outside_fill_is_rejected(self):
        f = minute_frame("2024-10-31 20:43", 5)
        f.loc[f.index[2], ["high", "low"]] = [2005, 1997]
        spec = candidate(f, entry_start_minute=0, entry_end_minute=1005)
        trade = run(f, spec)["trades"][0]
        self.assertEqual(trade["exit_reason"], "session_cutoff")
        self.assertEqual(trade["exit_time"], f.index[2].isoformat())
        result = run(f, candidate(f, positions=(2,), entry_start_minute=0, entry_end_minute=1005))
        self.assertEqual(result["trades"], [])
        self.assertEqual(result["diagnostics"]["outside_entry_window"], 1)

    def test_missing_entry_is_rejected_not_moved_to_later_minute(self):
        f = minute_frame()
        result = run(f.drop(f.index[1]), candidate(f))
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["trades"], [])
        self.assertEqual(result["diagnostics"]["missing_entry_minute"], 1)

    def test_exposed_gap_and_roll_fail_without_fabricated_exit(self):
        f = minute_frame()
        spec = candidate(f)
        self.assertEqual(run(f.drop(f.index[2]), spec)["status"], "failed_data")
        f.loc[f.index[2]:, "instrument_id"] = 2
        result = run(f, spec)
        self.assertEqual(result["status"], "failed_data")
        self.assertEqual(result["trades"], [])

    def test_position_and_filled_entry_direction_caps(self):
        f = minute_frame()
        f.loc[f.index[[1, 3, 5]], "low"] = 1997
        spec = candidate(f, positions=(1, 3, 5))
        result = run(f, spec)
        self.assertEqual(len(result["trades"]), 2)
        self.assertEqual(result["diagnostics"]["session_entry_cap"], 1)
        spec["config"]["one_per_direction"] = True
        result = run(f, spec)
        self.assertEqual(len(result["trades"]), 1)
        self.assertEqual(result["diagnostics"]["direction_entry_cap"], 2)

    def test_protected_budget_skips_if_one_contract_does_not_fit(self):
        f = minute_frame()
        result = run(f, candidate(f, stops=[1990.]), mode="protected")
        self.assertEqual(result["trades"], [])
        self.assertEqual(result["diagnostics"]["skipped_risk"], 1)
        self.assertAlmostEqual(result["final_equity"], 25000)
        self.assertEqual(len(result["risk_suppression_audit"]), 1)
        audit = result["risk_suppression_audit"][0]
        self.assertEqual(audit["reason"], "one_contract_exceeds_budget")
        self.assertEqual(audit["risk_tier"], "constant")
        self.assertAlmostEqual(audit["risk_budget"], 50.)
        self.assertGreater(audit["planned_one_contract_loss"], audit["risk_budget"])

    def test_protective_gap_permanently_stops_and_drawdown_includes_liquidation_costs(self):
        f = minute_frame()
        f.loc[f.index[2], ["open", "high", "low", "close"]] = [1960, 1960.5, 1959.5, 1960]
        result = run(f, candidate(f, positions=(1, 4)), mode="protected")
        self.assertEqual(result["status"], "protective_stop")
        self.assertEqual(len(result["trades"]), 1)
        self.assertEqual(result["trades"][0]["exit_reason"], "account_protection")
        self.assertGreater(result["final_equity"], 24000)
        self.assertLess(result["final_equity"], 24200)
        self.assertGreaterEqual(result["max_marked_drawdown"]+1e-8, 25000-result["final_equity"])

    def test_protected_trade_sizing_and_accounting_match_existing_engine(self):
        for side, stop, outcome in ((1, 1998., "target"), (1, 1998., "stop"),
                                    (-1, 2002., "target"), (-1, 2002., "stop")):
            with self.subTest(side=side, outcome=outcome):
                f = minute_frame()
                if (side == 1 and outcome == "target") or (side == -1 and outcome == "stop"):
                    f.loc[f.index[2], "high"] = 2005
                else:
                    f.loc[f.index[2], "low"] = 1995
                spec = candidate(f, sides=[side], stops=[stop])
                result = run(f, spec, mode="protected")
                signal_close = f.index[0].isoformat()

                class InjectSetup:
                    def reset(self):
                        pass

                    def on_close(self, candle, enabled=True):
                        if enabled and candle["timestamp"] == signal_close:
                            return {"side": side, "stop": stop}
                        return None

                candles = [dict(row, timestamp=stamp.isoformat()) for stamp, row in f.to_dict("index").items()]
                old = run_ict_backtest(candles, risk_policy=RiskPolicy(), unlimited_entries=True,
                                       setup_factory=InjectSetup)
                a, b = result["trades"][0], old["trades"][0]
                for field in ("quantity", "entry_price", "stop", "target", "exit_price", "net_dollars"):
                    self.assertAlmostEqual(a[field], b[field], places=7, msg=field)
                self.assertAlmostEqual(result["final_equity"], old["risk"]["final_marked_equity"])

    def test_future_minute_mutation_cannot_change_earlier_trade(self):
        f = minute_frame()
        f.loc[f.index[2], "high"] = 2005
        spec = candidate(f)
        before = run(f, spec)
        f.loc[f.index[3]:, ["open", "high", "low", "close"]] = [4000, 5000, 3000, 4500]
        after = run(f, spec)
        self.assertEqual(before["trades"], after["trades"])
        self.assertEqual(before["final_equity"], after["final_equity"])

    def test_future_source_availability_is_rejected(self):
        f = minute_frame()
        spec = candidate(f)
        spec["signals"]["source_available_at"] = f.index[2]
        with self.assertRaisesRegex(ValueError, "future source"):
            run(f, spec)


if __name__ == "__main__":
    unittest.main()
