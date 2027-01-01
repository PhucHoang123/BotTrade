"""Higher starting budgets preserve loss limits and never require a contract."""
import unittest

from position_risk import RiskPolicy, HigherStartRiskPolicy
from suite_engine import ExecutionData, run_candidate
from tests.test_suite_engine import minute_frame, candidate
from tests.test_locked_floor_risk import profitable_fixture


class HigherStartPolicyTests(unittest.TestCase):
    def test_previously_unaffordable_one_contract_fits_from_start_after_costs(self):
        old = RiskPolicy()
        new = HigherStartRiskPolicy()
        arguments = (25000, 24000, 25000, 5.7, 1, .1)
        self.assertEqual(old.size(*arguments)[0], 0)
        quantity, budget, unit = new.size(*arguments)
        self.assertEqual(quantity, 1)
        self.assertAlmostEqual(budget, 100.)
        self.assertAlmostEqual(unit, 60.)
        self.assertLessEqual(quantity*unit, budget)
        # Price risk alone$98 fits, but$101 with costs cannot force a contract.
        self.assertEqual(new.size(25000, 24000, 25000, 9.8, 1, .1)[0], 0)

    def test_shrinking_allowance_and_daily_room_reduce_budget(self):
        policy = HigherStartRiskPolicy()
        # Half the initial remaining allowance restores a$50 ceiling.
        quantity, budget, unit = policy.size(24500, 24000, 24500, 5.7, 1, .1)
        self.assertEqual(quantity, 0)
        self.assertAlmostEqual(budget, 50.)
        self.assertAlmostEqual(unit, 60.)
        # After a$60 loss today, only$40 of the unchanged daily room remains.
        quantity, budget, _ = policy.size(24940, 24000, 25000, 5.7, 1, .1)
        self.assertEqual(quantity, 0)
        self.assertAlmostEqual(budget, 40.)

    def test_reserved_buffer_and_twenty_contract_cap_still_bind(self):
        policy = HigherStartRiskPolicy()
        self.assertEqual(policy.size(24200, 24000, 24200, .1, 1, .1)[:2], (0, 0.))
        quantity, budget, unit = policy.size(24210, 24000, 24210, .7, 1, .1)
        self.assertEqual(quantity, 1)
        self.assertAlmostEqual(budget, 10.)
        self.assertAlmostEqual(unit, 10.)
        quantity, budget, unit = policy.size(100000, 25100, 100000, .1, 1, .1)
        self.assertEqual(quantity, 20)
        self.assertAlmostEqual(budget, 100.)
        self.assertAlmostEqual(unit, 4.)
        self.assertLessEqual(quantity*unit, budget)

    def test_floor_lock_does_not_increase_fractions_again_and_metadata_is_explicit(self):
        policy = HigherStartRiskPolicy()
        self.assertEqual(policy.fractions(24000), (.005, .10))
        self.assertEqual(policy.fractions(25099.9999), (.005, .10))
        self.assertEqual(policy.fractions(25100), (.005, .10))
        before = policy.size(25000, 24000, 25000, 5.7, 1, .1)
        locked = policy.size(26100, 25100, 26100, 5.7, 1, .1)
        self.assertEqual(before, locked)
        settings = policy.settings()
        self.assertEqual(settings["profile"], "higher_start")
        self.assertIn("first", settings["activation"].lower())
        self.assertIn("unchanged", settings["activation"].lower())
        self.assertEqual(settings["daily_loss"], 100.)
        self.assertEqual(settings["account_buffer"], 200.)
        self.assertEqual(settings["max_contracts"], 20)


class HigherStartIntegrationTests(unittest.TestCase):
    def test_first_entry_uses_higher_budget_and_records_actual_sizing_evidence(self):
        frame = minute_frame()
        frame.loc[frame.index[2], "high"] = 2012.
        spec = candidate(frame, stops=[1994.4])
        original = run_candidate(ExecutionData(frame), spec, mode="protected", risk_policy=RiskPolicy())
        result = run_candidate(ExecutionData(frame), spec, mode="protected", risk_policy=HigherStartRiskPolicy())
        self.assertEqual(original["trades"], [])
        self.assertEqual(original["diagnostics"]["skipped_risk"], 1)
        self.assertEqual(len(result["trades"]), 1)
        trade = result["trades"][0]
        self.assertEqual(trade["quantity"], 1)
        self.assertEqual(trade["entry_time"], frame.index[1].isoformat())
        self.assertEqual(trade["risk_phase"], "constant")
        self.assertEqual(trade["loss_threshold_at_entry"], 24000.)
        self.assertEqual(trade["equity_fraction_at_entry"], .005)
        self.assertEqual(trade["allowance_fraction_at_entry"], .10)
        self.assertAlmostEqual(trade["risk_budget"], 100.)
        self.assertAlmostEqual(trade["planned_stop_loss"], 60.)
        self.assertLessEqual(trade["planned_stop_loss"], trade["risk_budget"]+1e-8)
        self.assertAlmostEqual(trade["net_dollars"], 111.)
        self.assertAlmostEqual(result["final_equity"], 25111.)
        self.assertEqual(result["risk_policy"]["profile"], "higher_start")
        self.assertNotIn("scaling", result)

    def test_loss_leaves_insufficient_daily_room_and_second_setup_is_skipped(self):
        frame = minute_frame()
        frame.loc[frame.index[2], "low"] = 1994.
        spec = candidate(frame, positions=(1, 4), stops=[1994.4, 1994.4])
        result = run_candidate(ExecutionData(frame), spec, mode="protected", risk_policy=HigherStartRiskPolicy())
        self.assertEqual(len(result["trades"]), 1)
        self.assertEqual(result["trades"][0]["exit_reason"], "stop")
        self.assertAlmostEqual(result["trades"][0]["net_dollars"], -60.)
        self.assertEqual(result["diagnostics"]["skipped_risk"], 1)
        self.assertAlmostEqual(result["final_equity"], 24940.)
        self.assertFalse(result["breach"])
        self.assertFalse(result["permanently_disabled"])

    def test_end_to_end_floor_lock_retains_static_fractions_and_all_losses_fit_budget(self):
        frame, spec, _ = profitable_fixture(days=6)
        result = run_candidate(ExecutionData(frame), spec, mode="protected", risk_policy=HigherStartRiskPolicy())
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["loss_threshold"], 25100.)
        self.assertTrue(any(t["loss_threshold_at_entry"] == 25100 for t in result["trades"]))
        self.assertEqual(result["trades"][0]["quantity"], 7)
        for trade in result["trades"]:
            self.assertEqual(trade["risk_phase"], "constant")
            self.assertEqual(trade["equity_fraction_at_entry"], .005)
            self.assertEqual(trade["allowance_fraction_at_entry"], .10)
            self.assertLessEqual(trade["planned_stop_loss"], trade["risk_budget"]+1e-8)
            actual_planned = (trade["initial_r"]*10+1+2)*trade["quantity"]
            self.assertAlmostEqual(trade["planned_stop_loss"], actual_planned)
            self.assertGreaterEqual(trade["quantity"], 1)
            self.assertLessEqual(trade["quantity"], 20)
        self.assertNotIn("scaling", result)


if __name__ == "__main__":
    unittest.main()
