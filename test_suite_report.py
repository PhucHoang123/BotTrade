"""Report export regressions; no APIs, market data, or browser required."""
import csv
import json
from pathlib import Path
import re
import tempfile
import unittest

from suite_report import write_report


class SuiteReportTests(unittest.TestCase):
    def test_higher_start_visible_note_has_immediate_activation_and_no_second_increase(self):
        with tempfile.TemporaryDirectory() as directory:
            files = write_report(Path(directory), [], {}, {"risk_profile": "higher_start"})
            page = files["dashboard"].read_text(encoding="utf-8")
            self.assertIn("Selected protected risk profile: higher_start", page)
            self.assertIn("from the first entry onward", page)
            self.assertIn("do not increase again", page)
            self.assertIn("not a fixed dollar cap", page)
            self.assertNotIn("Selected protected risk profile: scale_after_lock", page)

    def test_recent_period_is_visible_and_matches_exported_metadata(self):
        period = {"start_inclusive": "2025-01-01T00:00:00+00:00",
                  "end_exclusive": "2026-10-14T00:00:00+00:00"}
        with tempfile.TemporaryDirectory() as directory:
            files = write_report(Path(directory), [], {}, {"evaluation_period": period})
            page = files["dashboard"].read_text(encoding="utf-8")
            self.assertIn("2025-01-01T00:00:00+00:00 inclusive", page)
            self.assertIn("2026-10-14T00:00:00+00:00 exclusive", page)
            self.assertIn("One fresh $25,000 account", page)
            self.assertNotIn("__PERIOD_NOTE__", page)
            payload = json.loads(files["performance_json"].read_text(encoding="utf-8"))
            self.assertEqual(payload["metadata"]["evaluation_period"], period)

    def test_all_attempts_kept_and_strict_json_nonfinite_null(self):
        rows = [dict(strategy="S01", mode="research", slippage=.1,
                     status="complete", trades=1, net_pnl=-5., profit_factor=float("inf")),
                dict(strategy="S01", mode="protected", slippage=.3,
                     status="data_error", trades=0, net_pnl=float("nan")),
                dict(strategy="NO_TRADE", mode="research", slippage=.1,
                     status="complete", trades=0, net_pnl=0.)]
        with tempfile.TemporaryDirectory() as directory:
            files = write_report(Path(directory), rows, {}, {"source": "local"})
            def reject_nonfinite(value):
                raise AssertionError("Nonstandard JSON token: " + value)
            payload = json.loads(files["performance_json"].read_text(encoding="utf-8"),
                                 parse_constant=reject_nonfinite)
            self.assertEqual(len(payload["experiments"]), 3)
            self.assertIsNone(payload["experiments"][0]["profit_factor"])
            self.assertIsNone(payload["experiments"][1]["net_pnl"])
            with files["experiment_ledger"].open(encoding="utf-8", newline="") as stream:
                ledger = list(csv.DictReader(stream))
            self.assertEqual([r["status"] for r in ledger], ["complete", "data_error", "complete"])
            self.assertEqual(files["performance_csv"].read_bytes(), files["experiment_ledger"].read_bytes())

    def test_script_strings_and_metadata_are_escaped(self):
        injection = '</script><img src=x onerror="alert(1)">'
        with tempfile.TemporaryDirectory() as directory:
            files = write_report(Path(directory), [{"strategy": "S01", "name": injection}], {}, {"note": injection})
            page = files["dashboard"].read_text(encoding="utf-8")
            self.assertNotIn(injection, page)
            self.assertIn("\\u003c/script\\u003e", page)
            self.assertIn("&lt;/script&gt;", page)
            self.assertIn('id="mode"', page)
            self.assertIn('id="slippage"', page)
            self.assertIn("textContent", page)
            self.assertNotIn("__ROWS__", page)
            self.assertNotIn("__METADATA__", page)

    def test_flattened_breakdowns_keep_experiment_type_and_all_rows(self):
        breakdowns = {"S01_research_0.1": {
            "segment": [{"segment": "development", "trades": 2, "net_pnl": -10}],
            "direction": [{"direction": "long", "trades": 1}, {"direction": "short", "trades": 1}],
        }, "S01_protected_0.1": {"year": [{"year": 2022, "trades": 0}]}}
        with tempfile.TemporaryDirectory() as directory:
            files = write_report(Path(directory), [], breakdowns, {})
            with files["breakdowns_csv"].open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 4)
            self.assertEqual(rows[0]["experiment_id"], "S01_research_0.1")
            self.assertEqual(rows[0]["breakdown_type"], "segment")
            self.assertEqual(rows[-1]["year"], "2022")

    def test_template_tokens_inside_input_are_plain_data(self):
        with tempfile.TemporaryDirectory() as directory:
            files = write_report(Path(directory), [{"name": "__METADATA__"}], {}, {"note": "__ROWS__"})
            page = files["dashboard"].read_text(encoding="utf-8")
            self.assertIn('"name": "__METADATA__"', page)
            self.assertIn("&quot;note&quot;: &quot;__ROWS__&quot;", page)

    def test_positive_results_without_losses_display_infinite_profit_factor(self):
        rows = [{"strategy": "WIN_ONLY", "profit_factor": None, "profit_factor_infinite": True},
                {"strategy": "NO_TRADE", "profit_factor": None, "profit_factor_infinite": False},
                {"strategy": "FINITE", "profit_factor": .75}]
        with tempfile.TemporaryDirectory() as directory:
            files = write_report(Path(directory), rows, {}, {})
            page = files["dashboard"].read_text(encoding="utf-8")
            embedded = json.loads(re.search(r"const rows=(.*?);\nconst columns", page).group(1))
            self.assertEqual([row["profit_factor_display"] for row in embedded], ["∞", "—", "0.750"])
            self.assertIn('key==="profit_factor"?row.profit_factor_display', page)
            exported = json.loads(files["performance_json"].read_text(encoding="utf-8"))
            self.assertIsNone(exported["experiments"][0]["profit_factor"])
            self.assertTrue(exported["experiments"][0]["profit_factor_infinite"])

    def test_selected_profile_note_and_after_lock_metrics_match_metadata(self):
        rows = [{"strategy": "S08", "mode": "protected", "risk_profile": "scale_after_lock",
                 "floor_lock_time": None, "scaled_entries": 0}]
        with tempfile.TemporaryDirectory() as directory:
            files = write_report(Path(directory), rows, {}, {"risk_profile": "scale_after_lock"})
            page = files["dashboard"].read_text(encoding="utf-8")
            self.assertIn("Selected protected risk profile: scale_after_lock", page)
            self.assertIn("An intraday equity peak does not activate scaling", page)
            self.assertIn('"floor_lock_time","Floor lock time"', page)
            self.assertIn('"scaled_entries","After-lock entries"', page)
            self.assertNotIn("use the unchanged 25K risk policy", page)
            with files["performance_csv"].open(encoding="utf-8", newline="") as stream:
                exported = list(csv.DictReader(stream))
            self.assertEqual(exported[0]["risk_profile"], "scale_after_lock")
            self.assertEqual(exported[0]["scaled_entries"], "0")
            self.assertEqual(exported[0]["floor_lock_time"], "")

    def test_unknown_profile_name_is_escaped_in_visible_note(self):
        malicious = '<img src=x onerror="alert(1)">'
        with tempfile.TemporaryDirectory() as directory:
            files = write_report(Path(directory), [], {}, {"risk_profile": malicious})
            page = files["dashboard"].read_text(encoding="utf-8")
            self.assertNotIn(malicious, page)
            self.assertIn("Selected protected risk profile: &lt;img", page)


if __name__ == "__main__":
    unittest.main()
