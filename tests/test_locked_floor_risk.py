"""Post-lock sizing preserves the original limits and causal EOD activation."""
import unittest

import numpy as np
import pandas as pd

from position_risk import RiskPolicy, LockedFloorRiskPolicy
from suite_engine import ExecutionData, run_candidate


def profitable_fixture(days=12):
    dates = pd.bdate_range("2024-10-14", periods=days)
    minute_parts, signal_rows = [], []
    first_times = []
    for date in dates:
        start = (date+pd.Timedelta(hours=7)).tz_localize("America/New_York").tz_convert("UTC")
        index = pd.date_range(start, periods=7, freq="min")
        first_times.append(index[0])
        frame = pd.DataFrame({"open": 2000., "high": 2000.5, "low": 1999.5,
                              "close": 2000., "volume": 10, "instrument_id": 1}, index=index)
        frame.loc[index[[2, 5]], ["high", "low", "close"]] = [2003., 1999.8, 2000.5]
        minute_parts.append(frame)
        for position in (1, 4):
            stamp = index[position]
            signal_rows.append(dict(fill_time=stamp, side=1, stop=1999., stop_distance=np.nan,
                                    hold_minutes=90, entry_reason="synthetic causal target fixture",
                                    signal_time=stamp, source_available_at=stamp, instrument_id=1))
    signals = pd.DataFrame(signal_rows).set_index("fill_time")
    config = dict(entry_timezone="America/New_York", entry_start_minute=420,
                  entry_end_minute=660, max_filled_entries_per_session=2,
                  one_per_direction=False, target_r=2.)
    return pd.concat(minute_parts), {"signals": signals, "config": config}, first_times


def run(frame, spec, policy=None):
    return run_candidate(ExecutionData(frame), spec, mode="protected",
                         risk_policy=policy or LockedFloorRiskPolicy())


class LockedFloorPolicyTests(unittest.TestCase):
    def test_gate_exact_boundary_and_settings(self):
        policy = LockedFloorRiskPolicy()
        self.assertEqual(policy.lock_threshold, 25100)
        self.assertEqual(policy.phase(25099.999999), "before_lock")
        self.assertEqual(policy.phase(25100), "after_lock")
        self.assertEqual(policy.fractions(25099.999999), (.0025, .05))
        self.assertEqual(policy.fractions(25100), (.005, .10))
        settings = policy.settings()
        for key, expected in {"equity_fraction": .0025, "allowance_fraction": .05,
                              "locked_equity_fraction": .005, "locked_allowance_fraction": .10,
                              "daily_loss": 100., "account_buffer": 200.,
                              "max_contracts": 20}.items():
            self.assertEqual(settings[key], expected)

    def test_before_lock_is_exact_existing_sizing_for_varied_capital_and_risk(self):
        old, new = RiskPolicy(), LockedFloorRiskPolicy()
        cases = [(25000, 24000, 25000, 1.1, 1, .1),
                 (26100, 25099.9, 26100, 1.1, 1, .1),
                 (24500, 24000, 24580, 1.8, 1, .2),
                 (24200, 24000, 24200, .1, 1, .1),
                 (30000, 25000, 29900, .1, 1, .3)]
        for arguments in cases:
            with self.subTest(arguments=arguments):
                self.assertEqual(old.size(*arguments), new.size(*arguments))

    def test_after_lock_doubles_fractions_but_costs_must_fit(self):
        policy = LockedFloorRiskPolicy()
        self.assertEqual(policy.size(26100, 25100, 26100, 1.1, 1, .1), (7, 100., 14.))
        # Raw price risk$98 fits$100, but exit slippage+both fees make$101.
        self.assertEqual(policy.size(26100, 25100, 26100, 9.8, 1, .1)[0], 0)
        q, budget, unit = policy.size(26100, 25100, 26100, 9.7, 1, .1)
        self.assertEqual(q, 1)
        self.assertAlmostEqual(budget, 100)
        self.assertAlmostEqual(unit, 100)

    def test_daily_room_and_account_buffer_remain_binding_after_lock(self):
        policy = LockedFloorRiskPolicy()
        # Session opened26140; cash26050 leaves$10 before the unchanged daily stop.
        q, budget, unit = policy.size(26050, 25100, 26140, 1.1, 1, .1)
        self.assertEqual(q, 0)
        self.assertEqual(budget, 10)
        self.assertEqual(unit, 14)
        self.assertEqual(policy.size(26050, 25100, 26140, .7, 1, .1)[0], 1)
        # No remaining room outside the reserved$200 account buffer.
        self.assertEqual(policy.size(25300, 25100, 25300, .1, 1, .1)[0], 0)
        self.assertEqual(policy.size(25300, 25100, 25300, .1, 1, .1)[1], 0)

    def test_contract_cap_remains_twenty_after_lock(self):
        policy = LockedFloorRiskPolicy()
        quantity, budget, unit = policy.size(100000, 25100, 100000, .1, 1, .1)
        self.assertEqual(quantity, 20)
        self.assertEqual(budget, 100)
        self.assertEqual(unit, 4)
        self.assertLessEqual(quantity*unit, budget)


class LockedFloorIntegrationTests(unittest.TestCase):
    def test_intraday_crossing_does_not_scale_until_next_session_floor_lock(self):
        frame, spec, first = profitable_fixture()
        result = run(frame, spec)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(len(result["trades"]), 24)
        before, after = result["trades"][:20], result["trades"][20:]
        self.assertTrue(all(t["risk_phase"] == "before_lock" for t in before))
        self.assertTrue(all(t["quantity"] == 3 for t in before))
        self.assertAlmostEqual(before[-1]["final_equity"], 26140)
        self.assertAlmostEqual(before[-1]["loss_threshold_at_entry"], 25026)
        self.assertTrue(all(t["risk_phase"] == "after_lock" for t in after))
        self.assertTrue(all(t["loss_threshold_at_entry"] == 25100 for t in after))
        self.assertEqual(after[0]["quantity"], 7)
        self.assertEqual(after[1]["quantity"], 8)
        self.assertTrue(all(t["equity_fraction_at_entry"] == .0025 and
                            t["allowance_fraction_at_entry"] == .05 for t in before))
        self.assertTrue(all(t["equity_fraction_at_entry"] == .005 and
                            t["allowance_fraction_at_entry"] == .10 for t in after))
        self.assertEqual(result["scaling"]["first_lock_time"], first[10].isoformat())
        self.assertEqual(result["scaling"]["scaled_entries"], 4)
        self.assertEqual(result["scaling"]["eligible_after_lock"], 4)
        self.assertEqual(result["scaling"]["skipped_risk_after_lock"], 0)
        self.assertEqual(result["loss_threshold"], 25100)
        self.assertTrue(all(t["planned_stop_loss"] <= t["risk_budget"]+1e-8 for t in result["trades"]))

    def test_prelock_profile_matches_baseline_and_future_does_not_change_past(self):
        frame, spec, first = profitable_fixture()
        full = run(frame, spec)
        prefix = frame.loc[frame.index < first[10]]
        prefix_spec = {"signals": spec["signals"].loc[lambda f: f.index < first[10]],
                       "config": spec["config"]}
        truncated = run(prefix, prefix_spec)
        baseline = run(prefix, prefix_spec, RiskPolicy())
        self.assertEqual(full["trades"][:20], truncated["trades"])
        self.assertIsNone(truncated["scaling"]["first_lock_time"])
        self.assertEqual(truncated["scaling"]["scaled_entries"], 0)
        self.assertEqual(truncated["final_equity"], baseline["final_equity"])
        self.assertNotIn("scaling", baseline)
        for new, old in zip(truncated["trades"], baseline["trades"]):
            for field in ("quantity", "entry_price", "exit_price", "net_dollars", "stop", "target"):
                self.assertEqual(new[field], old[field])
        changed = frame.copy()
        changed.loc[changed.index >= first[10], ["open", "high", "low", "close"]] = [3000, 3001, 2999, 3000]
        altered = run(changed, spec)
        self.assertEqual(full["trades"][:20], altered["trades"][:20])

    def test_lock_is_retained_after_loss_and_risk_cannot_ignore_daily_room(self):
        frame, spec, first = profitable_fixture()
        target_minute = first[10]+pd.Timedelta(minutes=2)
        frame.loc[target_minute, ["high", "low", "close"]] = [2000.5, 1998., 1999.5]
        result = run(frame, spec)
        loss = [t for t in result["trades"] if t["entry_time"] == (first[10]+pd.Timedelta(minutes=1)).isoformat()][0]
        self.assertEqual(loss["risk_phase"], "after_lock")
        self.assertEqual(loss["quantity"], 7)
        self.assertAlmostEqual(loss["net_dollars"], -98)
        self.assertAlmostEqual(loss["final_equity"], 26042)
        # The second setup on that day has only$2 daily room and cannot force1contract.
        self.assertFalse(any(t["entry_time"] == (first[10]+pd.Timedelta(minutes=4)).isoformat()
                             for t in result["trades"]))
        resumed = [t for t in result["trades"] if t["entry_time"] == (first[11]+pd.Timedelta(minutes=1)).isoformat()][0]
        self.assertEqual(resumed["risk_phase"], "after_lock")
        self.assertEqual(resumed["loss_threshold_at_entry"], 25100)
        self.assertEqual(resumed["quantity"], 6)
        self.assertEqual(result["scaling"]["first_lock_time"], first[10].isoformat())
        self.assertEqual(result["scaling"]["eligible_after_lock"], 4)
        self.assertEqual(result["scaling"]["scaled_entries"], 3)
        self.assertEqual(result["scaling"]["skipped_risk_after_lock"], 1)
        self.assertEqual(result["loss_threshold"], 25100)
        self.assertFalse(result["breach"])


if __name__ == "__main__":
    unittest.main()
