"""Reporting for the frozen 2026 five-regime MGC portfolio experiment."""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from cycle01_report import clean_json


def assess_portfolio(performance: list[dict[str, Any]]) -> dict[str, Any]:
    """Apply the exact screen frozen in PORTFOLIO_2026_REGIME5_V1."""
    if len({row.get("run_id") for row in performance}) != len(performance):
        raise ValueError("Portfolio performance run_id values must be unique")
    rows = {row["run_id"]: row for row in performance}
    baseline = rows.get("portfolio-research-baseline", {})
    stress = rows.get("portfolio-research-stress", {})
    protected = rows.get("portfolio-protected-tiered-baseline", {})
    component_ids = {"S01", "S04", "S08", "R13", "R17"}
    components = [row for row in performance
                  if row.get("scope") == "component"
                  and row.get("mode") == "research"
                  and row.get("slippage") == 0.1]
    component_stress = [row for row in performance
                        if row.get("scope") == "component"
                        and row.get("mode") == "research"
                        and row.get("slippage") == 0.3]
    expected_run_ids = {
        "portfolio-research-baseline",
        "portfolio-research-stress",
        "portfolio-protected-conservative-baseline",
        "portfolio-protected-tiered-baseline",
        "portfolio-protected-tiered-stress",
        *(f"component-{strategy_id}-research-{cost_case}"
          for strategy_id in component_ids
          for cost_case in ("baseline", "stress")),
    }
    complete_matrix = (
        set(rows) == expected_run_ids
        and {row.get("strategy") for row in components} == component_ids
        and {row.get("strategy") for row in component_stress} == component_ids
        and len(components) == len(component_ids)
        and len(component_stress) == len(component_ids)
    )
    # The runner only puts qualified component, portfolio, and account-control
    # scenarios in this table.  Requiring every row here prevents a clean main
    # portfolio result from hiding a failed component stress/control run.
    required = list(performance)
    clean = all(row.get("status") in {"completed", "target_reached"}
                and not row.get("unfinished")
                and row.get("accounting_reconciled") is True
                for row in required) and complete_matrix
    positive_components = sum(float(row.get("net_pnl") or 0) > 0 for row in components)
    criteria = [
        {"criterion": "qualified runs complete and reconcile",
         "observed": {"clean": clean, "reported_runs": len(performance),
                      "complete_required_matrix": complete_matrix},
         "requirement": "all 15 required runs present, clean, and reconciled",
         "passed": clean},
        {"criterion": "combined baseline trades", "observed": baseline.get("trades"),
         "requirement": ">= 40", "passed": int(baseline.get("trades") or 0) >= 40},
        {"criterion": "combined baseline net P/L", "observed": baseline.get("net_pnl"),
         "requirement": "> $0", "passed": float(baseline.get("net_pnl") or 0) > 0},
        {"criterion": "combined baseline profit factor", "observed": baseline.get("profit_factor"),
         "requirement": ">= 1.10", "passed": (
             bool(baseline.get("profit_factor_infinite"))
             or (baseline.get("profit_factor") or 0) >= 1.10
         )},
        {"criterion": "combined baseline average net trade", "observed": baseline.get("average_net_trade"),
         "requirement": "> $0", "passed": float(baseline.get("average_net_trade") or 0) > 0},
        {"criterion": "combined baseline net / marked drawdown", "observed": baseline.get("net_to_max_drawdown"),
         "requirement": ">= 1.0", "passed": (baseline.get("net_to_max_drawdown") or 0) >= 1.0},
        {"criterion": "0.3-point stress net P/L", "observed": stress.get("net_pnl"),
         "requirement": "> $0", "passed": float(stress.get("net_pnl") or 0) > 0},
        {"criterion": "profitable component baselines", "observed": positive_components,
         "requirement": ">= 3 of 5", "passed": positive_components >= 3},
        {"criterion": "tiered account survival and positive finish",
         "observed": {"breached": protected.get("breached"),
                      "final_equity": protected.get("final_equity")},
         "requirement": "no hard breach and final equity > $25,000",
         "passed": not protected.get("breached") and float(protected.get("final_equity") or 0) > 25_000},
    ]
    passed = all(item["passed"] for item in criteria)
    return clean_json({
        "screen_passed": passed,
        "decision": ("RETAIN FOR PROSPECTIVE PAPER TEST" if passed
                     else "REJECT UNDER THE PREDECLARED CONSTRUCTION SCREEN"),
        "criteria": criteria,
        "target_marker_reached": bool(protected.get("target_reached")),
        "interpretation": (
            "This already-viewed 2026 construction sample can assess portfolio mechanics only. "
            "Passing would not validate an edge, estimate a pass probability, or authorize live trading."
        ),
    })


def _records(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    if isinstance(value, pd.DataFrame):
        return clean_json(value.to_dict("records"))
    if isinstance(value, Mapping):
        return [clean_json(value)]
    return clean_json(list(value))


def _fields(rows: list[dict[str, Any]], preferred: tuple[str, ...]) -> list[str]:
    fields: list[str] = []
    for name in preferred:
        if any(name in row for row in rows):
            fields.append(name)
    for row in rows:
        for name in row:
            if name not in fields:
                fields.append(name)
    return fields


def _display(value: Any) -> str:
    value = clean_json(value)
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, float):
        return f"{value:,.3f}".rstrip("0").rstrip(".")
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def _html_table(value: Any, preferred: tuple[str, ...] = ()) -> str:
    rows = _records(value)
    if not rows:
        return "<p>No rows.</p>"
    fields = _fields(rows, preferred)
    head = "".join(f"<th>{html.escape(name.replace('_', ' ').title())}</th>" for name in fields)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(_display(row.get(name)))}</td>" for name in fields) + "</tr>"
        for row in rows
    )
    return f"<div class='table'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def _markdown_table(value: Any, preferred: tuple[str, ...] = ()) -> str:
    rows = _records(value)
    if not rows:
        return "_No rows._"
    fields = _fields(rows, preferred)
    cell = lambda value: _display(value).replace("|", "\\|").replace("\n", " ")
    lines = ["| " + " | ".join(name.replace("_", " ").title() for name in fields) + " |",
             "| " + " | ".join("---" for _ in fields) + " |"]
    lines.extend("| " + " | ".join(cell(row.get(name)) for name in fields) + " |" for row in rows)
    return "\n".join(lines)


def write_portfolio_reports(output: str | Path, *, performance: Any, monthly: Any,
                            yearly: Any, contribution: Any, router: Any,
                            tiers: Any, metadata: Mapping[str, Any],
                            assessment: Mapping[str, Any]) -> tuple[Path, Path]:
    """Write standalone HTML and Markdown reports without external assets."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    preferred = ("run_id", "scope", "strategy", "mode", "slippage", "status", "trades",
                 "net_pnl", "win_rate", "average_win", "average_loss", "average_net_trade",
                 "profit_factor", "max_marked_drawdown", "net_to_max_drawdown",
                 "final_equity", "breached", "permanently_disabled", "target_reached")
    meta = html.escape(json.dumps(clean_json(metadata), indent=2, ensure_ascii=False, allow_nan=False))
    decision = html.escape(str(assessment["decision"]))
    dashboard = output / "dashboard.html"
    dashboard.write_text(f"""<!doctype html><html lang='en'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width,initial-scale=1'><title>2026 MGC five-regime portfolio</title>
<style>body{{font:14px/1.5 system-ui;background:#f3f6f8;color:#173047;margin:0}}main{{max-width:1500px;margin:auto;padding:28px}}.notice{{background:#fff2cf;border:1px solid #dbc477;padding:14px;border-radius:8px}}.table{{overflow:auto;background:#fff;border:1px solid #d8e1e8;border-radius:8px}}table{{border-collapse:collapse;min-width:100%}}th,td{{padding:8px 10px;border-bottom:1px solid #e6ecef;text-align:right;white-space:nowrap}}th:first-child,td:first-child{{text-align:left}}th{{background:#e9f0f4}}details{{margin-top:24px;background:#fff;padding:14px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}</style></head>
<body><main><h1>2026 MGC five-regime portfolio</h1><p class='notice'><strong>{decision}</strong><br>Previously viewed 2026 data: mechanics and construction evidence only, not an untouched validation.</p>
<h2>Performance</h2>{_html_table(performance, preferred)}
<h2>Combined baseline monthly results</h2>{_html_table(monthly)}
<h2>Combined baseline yearly result</h2>{_html_table(yearly)}
<h2>Portfolio strategy contribution</h2>{_html_table(contribution)}
<h2>Router audit</h2>{_html_table(router)}
<h2>Safeguard tiers</h2>{_html_table(tiers)}
<h2>Predeclared screen</h2>{_html_table(assessment.get('criteria'))}
<details><summary>Metadata and limitations</summary><pre>{meta}</pre></details>
<p>No broker connection or live order is represented. Gaps, latency, rejected orders, and worse fills can exceed modeled stops.</p></main></body></html>""", encoding="utf-8")
    results = output / "RESULTS.md"
    results.write_text(f"""# 2026 MGC five-regime portfolio

**Decision: {assessment['decision']}**

This is a retrospective construction test on previously viewed 2026 data. It measures routing, shared-account execution, and safeguard behavior; it does not validate an edge or authorize live trading.

## Performance

{_markdown_table(performance, preferred)}

## Combined baseline monthly results

{_markdown_table(monthly)}

## Combined baseline yearly result

{_markdown_table(yearly)}

## Portfolio strategy contribution

{_markdown_table(contribution)}

## Router audit

{_markdown_table(router)}

## Safeguard tiers

{_markdown_table(tiers)}

## Predeclared screen

{_markdown_table(assessment.get('criteria'))}

## Interpretation limits

- Every component and the 2026 period had influenced earlier research.
- One MGC market means the five strategies are different setup rules, not independent asset diversification.
- The full-day coverage gate is retrospective and cannot be used as a live feed safeguard.
- A protected account that avoids breach by rejecting trades has not demonstrated profitability.
- Current firm rules must be verified before purchase or automation.
- No broker connection, paid request, or live order is represented.

## Metadata

```json
{json.dumps(clean_json(metadata), indent=2, ensure_ascii=False, allow_nan=False)}
```
""", encoding="utf-8")
    return dashboard, results


__all__ = ["assess_portfolio", "write_portfolio_reports"]
