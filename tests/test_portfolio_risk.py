"""Boundary and whole-contract tests for the frozen portfolio safeguard."""
import unittest

from portfolio_risk import TieredPortfolioRiskPolicy


class TieredPortfolioRiskPolicyTests(unittest.TestCase):
    def setUp(self):
        self.policy = TieredPortfolioRiskPolicy()

    def test_every_cushion_boundary_is_inclusive_at_its_higher_tier(self):
        threshold = 24000.
        cases = [
            (399.999999, "red", 0.),
            (400., "orange", 20.),
            (599.999999, "orange", 20.),
            (600., "yellow", 30.),
            (799.999999, "yellow", 30.),
            (800., "green", 50.),
        ]
        for cushion, name, cap in cases:
            with self.subTest(cushion=cushion):
                active = self.policy.tier(threshold+cushion, threshold)
                self.assertEqual(active["name"], name)
                self.assertEqual(active["absolute_cap_dollars"], cap)

    def test_growth_tiers_require_both_locked_floor_and_cushion(self):
        cases = [
            (25099.999999, 2000., "green", .0025, .05, 50.),
            (25100., 1499.999999, "green", .0025, .05, 50.),
            (25100., 1500., "locked_growth_1", .005, .10, 75.),
            (25100., 1999.999999, "locked_growth_1", .005, .10, 75.),
            (25100., 2000., "locked_growth_2", .005, .10, 100.),
        ]
        for threshold, cushion, name, equity_fraction, allowance_fraction, cap in cases:
            with self.subTest(threshold=threshold, cushion=cushion):
                active = self.policy.tier(threshold+cushion, threshold)
                self.assertEqual(active["name"], name)
                self.assertEqual(active["equity_fraction"], equity_fraction)
                self.assertEqual(active["allowance_fraction"], allowance_fraction)
                self.assertEqual(active["absolute_cap_dollars"], cap)

    def test_tier_caps_and_fractions_all_enter_the_budget_minimum(self):
        # At exactly $400, allowance fraction and the orange cap both produce $20.
        self.assertEqual(self.policy.size(24400, 24000, 24400, .1, 1, .1),
                         (5, 20., 4.))
        # Yellow is capped at $30 even though the other limits have more room.
        self.assertEqual(self.policy.size(24700, 24000, 24700, .4, 1, .1),
                         (4, 30., 7.))
        # Green at $800 is still limited to 5% of cushion ($40), below its $50 cap.
        self.assertEqual(self.policy.size(24800, 24000, 24800, .5, 1, .1),
                         (5, 40., 8.))
        # Green reaches its absolute cap once the cushion reaches $1,000.
        self.assertEqual(self.policy.size(25000, 24000, 25000, .7, 1, .1),
                         (5, 50., 10.))
        # The two locked growth caps bind at their exact activation points.
        self.assertEqual(self.policy.size(26600, 25100, 26600, 1.2, 1, .1),
                         (5, 75., 15.))
        self.assertEqual(self.policy.size(27100, 25100, 27100, 1.7, 1, .1),
                         (5, 100., 20.))

    def test_red_daily_room_and_emergency_buffer_can_all_disable_entry(self):
        self.assertEqual(self.policy.size(24399.99, 24000, 24399.99, .1, 1, .1)[:2],
                         (0, 0.))
        # A $95 realized session loss leaves only $5 of the fixed daily room.
        self.assertEqual(self.policy.size(24905, 24000, 25000, .1, 1, .1)[:2],
                         (1, 5.))
        # Even a custom lower red boundary cannot consume the emergency reserve.
        custom = TieredPortfolioRiskPolicy(red_boundary=100., yellow_boundary=300.,
                                           green_boundary=800.)
        self.assertEqual(custom.size(24200, 24000, 24200, .1, 1, .1)[:2],
                         (0, 0.))

    def test_planned_loss_uses_stop_slippage_and_round_trip_commission(self):
        quantity, budget, unit = self.policy.size(25000, 24000, 25000, 2., 1., .1)
        self.assertEqual(unit, 23.)
        self.assertEqual(budget, 50.)
        self.assertEqual(quantity, 2)
        self.assertLessEqual(quantity*unit, budget)
        # $49.90 fits once; $50.10 does not.  No fractional contract is forced.
        self.assertEqual(self.policy.size(25000, 24000, 25000, 4.69, 1., .1)[0], 1)
        self.assertEqual(self.policy.size(25000, 24000, 25000, 4.71, 1., .1)[0], 0)

    def test_maximum_five_whole_contracts_applies_in_largest_tier(self):
        quantity, budget, unit = self.policy.size(100000, 25100, 100000, .1, 1., .1)
        self.assertEqual((quantity, budget, unit), (5, 100., 4.))
        self.assertLessEqual(quantity*unit, budget)

    def test_entry_metadata_and_settings_make_the_active_limits_auditable(self):
        metadata = self.policy.entry_metadata(26600, 25100, 26625)
        self.assertEqual(metadata["risk_phase"], "portfolio_locked_growth_1")
        self.assertEqual(metadata["risk_tier"], "locked_growth_1")
        self.assertEqual(metadata["cushion_at_entry"], 1500.)
        self.assertTrue(metadata["floor_locked_at_entry"])
        self.assertEqual(metadata["equity_fraction_at_entry"], .005)
        self.assertEqual(metadata["allowance_fraction_at_entry"], .10)
        self.assertEqual(metadata["absolute_cap_dollars_at_entry"], 75.)
        self.assertEqual(metadata["daily_loss_limit_at_entry"], 100.)
        self.assertEqual(metadata["account_buffer_at_entry"], 200.)
        self.assertEqual(metadata["max_contracts_at_entry"], 5)

        settings = self.policy.settings()
        self.assertEqual(settings["profile"], "tiered_portfolio_2026_regime5")
        self.assertEqual(settings["max_contracts"], 5)
        self.assertEqual(settings["lock_threshold"], 25100.)
        self.assertEqual([tier["name"] for tier in settings["tiers"]],
                         ["red", "orange", "yellow", "green",
                          "locked_growth_1", "locked_growth_2"])

    def test_invalid_tier_configuration_is_rejected(self):
        for kwargs in ({"locked_equity_fraction": 0.},
                       {"red_boundary": 600.},
                       {"locked_growth_1_boundary": float("inf")},
                       {"yellow_cap": 20.},
                       {"lock_threshold": float("nan")},
                       {"max_contracts": True}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    TieredPortfolioRiskPolicy(**kwargs)


if __name__ == "__main__":
    unittest.main()
