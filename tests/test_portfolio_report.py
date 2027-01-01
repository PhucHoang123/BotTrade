import unittest

from portfolio_report import assess_portfolio


def row(run_id, **values):
    base = dict(run_id=run_id, status="completed", unfinished=False,
                accounting_reconciled=True, trades=50, net_pnl=500.,
                profit_factor=1.5, average_net_trade=10.,
                net_to_max_drawdown=1.2, final_equity=25500.,
                breached=False, target_reached=False)
    base.update(values)
    return base


class PortfolioReportTests(unittest.TestCase):
    def performance(self):
        rows = [
            row("portfolio-research-baseline", scope="portfolio", mode="research", slippage=.1),
            row("portfolio-research-stress", scope="portfolio", mode="research", slippage=.3),
            row("portfolio-protected-conservative-baseline", scope="portfolio", mode="protected",
                risk_profile="conservative", slippage=.1),
            row("portfolio-protected-tiered-baseline", scope="portfolio", mode="protected",
                risk_profile="tiered", slippage=.1),
            row("portfolio-protected-tiered-stress", scope="portfolio", mode="protected",
                risk_profile="tiered", slippage=.3),
        ]
        for sid in ("S01", "S04", "S08", "R13", "R17"):
            rows.append(row(f"component-{sid}-research-baseline", scope="component", strategy=sid,
                            mode="research", slippage=.1))
            rows.append(row(f"component-{sid}-research-stress", scope="component", strategy=sid,
                            mode="research", slippage=.3))
        return rows

    def test_predeclared_screen_passes_only_when_every_criterion_passes(self):
        result = assess_portfolio(self.performance())
        self.assertTrue(result["screen_passed"])
        self.assertEqual(len(result["criteria"]), 9)

        failed = self.performance()
        failed[0]["net_pnl"] = -1.
        self.assertFalse(assess_portfolio(failed)["screen_passed"])

    def test_fewer_than_three_profitable_components_fails(self):
        values = self.performance()
        baseline_components = [item for item in values
                               if item.get("scope") == "component"
                               and item.get("slippage") == .1]
        for component in baseline_components[-3:]:
            component["net_pnl"] = -1.
        self.assertFalse(assess_portfolio(values)["screen_passed"])

    def test_missing_or_failed_stress_and_control_runs_fail_cleanliness(self):
        values = self.performance()
        values = [item for item in values
                  if item["run_id"] != "component-R17-research-stress"]
        result = assess_portfolio(values)
        self.assertFalse(result["criteria"][0]["passed"])

        values = self.performance()
        failed = next(item for item in values
                      if item["run_id"] == "portfolio-protected-tiered-stress")
        failed.update(status="failed_data", unfinished=True,
                      accounting_reconciled=False)
        self.assertFalse(assess_portfolio(values)["criteria"][0]["passed"])

    def test_duplicate_run_id_is_rejected(self):
        values = self.performance()
        values.append(dict(values[0]))
        with self.assertRaisesRegex(ValueError, "run_id"):
            assess_portfolio(values)

    def test_missing_core_or_unexpected_extra_scenario_fails_matrix(self):
        missing = [item for item in self.performance()
                   if item["run_id"] != "portfolio-research-baseline"]
        self.assertFalse(assess_portfolio(missing)["criteria"][0]["passed"])

        extra = self.performance()
        extra.append(row("post-hoc-extra", scope="portfolio", mode="research",
                         slippage=.2))
        self.assertFalse(assess_portfolio(extra)["criteria"][0]["passed"])

    def test_infinite_profit_factor_passes_the_profit_factor_criterion(self):
        values = self.performance()
        baseline = next(item for item in values
                        if item["run_id"] == "portfolio-research-baseline")
        baseline.update(profit_factor=None, profit_factor_infinite=True)
        result = assess_portfolio(values)
        criterion = next(item for item in result["criteria"]
                         if item["criterion"] == "combined baseline profit factor")
        self.assertTrue(criterion["passed"])


if __name__ == "__main__":
    unittest.main()
