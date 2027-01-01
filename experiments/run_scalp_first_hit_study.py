"""Run no-time-limit SL/TP exits on the frozen MGC scalp opportunities."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time

import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT / "outputs" / "mgc-scalp-first-hit-study"
START = "2022-01-01"
END = "2026-10-14"


def _clean(value):
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if hasattr(value, "item"):
        return _clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _fmt(value, kind: str) -> str:
    if value is None or pd.isna(value):
        return "—"
    if kind == "money":
        return f"${value:,.0f}"
    if kind == "small":
        return f"${value:,.2f}"
    if kind == "percent":
        return f"{value:.1f}%"
    if kind == "decimal":
        return f"{value:.2f}"
    return str(value)


def _write_report(output: Path, diagnostics: dict, audit: pd.DataFrame,
                  selected: pd.DataFrame, evaluation: pd.DataFrame) -> None:
    lines = [
        "# MGC scalp first-hit study", "",
        "This reruns the same frozen entry families with no maximum holding time. "
        "Each independent opportunity remains open until its initial stop or fixed-R "
        "target is observed. It is never closed merely because a clock expires.", "",
        "An unresolved opportunity is censored at a missing minute, ineligible bar, "
        "contract change, or dataset end. That avoids inventing which level traded "
        "first, but censoring is retrospective and can bias the result.", "",
        "## Coverage", "",
        f"- Frozen opportunities: {diagnostics['opportunities']:,}",
        f"- Opportunity/target paths: {len(audit):,}",
        f"- Resolved by SL or TP: {int(audit.resolved.sum()):,}",
        f"- Censored unresolved: {int((~audit.resolved).sum()):,}", "",
        "## Frozen discovery choices", "",
        "| Family | Target | Condition | Resolution | PF | Avg | Discovery passed? |",
        "|---|---:|---|---:|---:|---:|---|",
    ]
    for row in selected.to_dict("records"):
        lines.append(
            f"| {row['family']} | {row['target_r']:.2f}R | {row['filter']} | "
            f"{row['resolution_rate']*100:.1f}% | {_fmt(row['profit_factor'], 'decimal')} | "
            f"{_fmt(row['average_outcome'], 'small')} | "
            f"{'Yes' if row['discovery_selection_pass'] else 'No'} |"
        )
    lines += ["", "## Walk-forward results", "",
              "| Family | Period | Resolved/total | Win rate | PF | Net | Avg | Median hold | Maximum hold | Pass |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for row in evaluation.to_dict("records"):
        gate = "Yes" if bool(row["passes_validation_gate"]) else ("No" if row["period"] == "validation_2025" else "—")
        lines.append(
            f"| {row['family']} | {row['period']} | {int(row['opportunities'])}/{int(row['total_opportunities'])} | "
            f"{_fmt(row['win_rate'], 'percent')} | {_fmt(row['profit_factor'], 'decimal')} | "
            f"{_fmt(row['net_pnl'], 'money')} | {_fmt(row['average_outcome'], 'small')} | "
            f"{_fmt(row['median_hold_minutes'], 'decimal')}m | {_fmt(row['maximum_hold_minutes'], 'decimal')}m | {gate} |"
        )
    passes = evaluation.loc[
        evaluation.period.eq("validation_2025") & evaluation.passes_validation_gate
    ]
    lines += ["", "## Verdict", ""]
    if passes.empty:
        lines.append(
            "No family passed the frozen 2025 first-hit validation gate. Removing the "
            "time exit did not produce a validated candidate."
        )
    else:
        lines.append(
            f"{len(passes)} family/families passed the 2025 opportunity gate. A "
            "separate non-overlapping execution backtest is required next."
        )
    lines += ["", "This is an overlapping event study with one-contract outcomes, "
              "$1 commission and 0.1 point slippage per side. It has no account "
              "safeguards, scaling, paid data request, or broker connection."]
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(project: Path, output: Path) -> Path:
    project, output = project.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    (output / "source").mkdir()
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))

    from experiments.scalp_first_hit_study import (
        evaluate_first_hit_selected, label_first_hit, select_first_hit_rules,
    )
    from experiments.scalp_opportunity_study import build_opportunities
    from run_strategy_suite import PREPARED
    from suite_data import load_market

    started = time.perf_counter()
    print("Loading verified local cache; no data request or broker connection", flush=True)
    market = load_market(project, project / PREPARED)
    opportunities, diagnostics = build_opportunities(market, START, END)
    opportunities.to_csv(output / "opportunities.csv", index=False)
    print(json.dumps(_clean(diagnostics), indent=2), flush=True)
    print("Running no-time-limit first-hit paths", flush=True)
    outcomes, path_audit = label_first_hit(market["minute"], opportunities)
    outcomes.to_csv(output / "outcomes.csv", index=False)
    path_audit.to_csv(output / "path_audit.csv", index=False)
    print(
        f"Resolved: {int(path_audit.resolved.sum())}/{len(path_audit)} target paths; "
        f"outcome rows: {len(outcomes)}", flush=True,
    )

    selected, search = select_first_hit_rules(opportunities, outcomes, path_audit)
    evaluation = evaluate_first_hit_selected(
        opportunities, outcomes, path_audit, selected
    )
    selected.to_csv(output / "selected_rules.csv", index=False)
    search.to_csv(output / "discovery_search.csv", index=False)
    evaluation.to_csv(output / "walk_forward.csv", index=False)
    payload = {
        "metadata": {
            "protocol": "mgc-scalp-first-hit-v1",
            "start_inclusive": START, "end_exclusive": END,
            "discovery": "2022-2024", "validation": "2025",
            "diagnostic": "2026 already viewed", "contracts": 1,
            "exit": "initial SL or fixed-R TP only; no maximum holding time",
            "censoring": "missing minute, ineligible bar, contract change, or dataset end",
            "costs": {"commission_per_side": 1.0, "slippage_points_per_side": .1},
            "account_safeguards": False, "scaling": False,
            "overlapping_event_study": True,
            "runtime_seconds": time.perf_counter() - started,
        },
        "opportunity_diagnostics": diagnostics,
        "path_resolution": {
            "resolved": int(path_audit.resolved.sum()),
            "censored": int((~path_audit.resolved).sum()),
            "reasons": path_audit.loc[~path_audit.resolved, "censor_reason"].value_counts().to_dict(),
        },
        "selected_rules": selected.to_dict("records"),
        "walk_forward": evaluation.to_dict("records"),
        "validation_passes": evaluation.loc[
            evaluation.period.eq("validation_2025") & evaluation.passes_validation_gate,
            "family",
        ].tolist(),
    }
    (output / "results.json").write_text(
        json.dumps(_clean(payload), indent=2, allow_nan=False), encoding="utf-8"
    )
    _write_report(output, diagnostics, path_audit, selected, evaluation)

    sources = [
        Path(__file__), project / "experiments" / "scalp_first_hit_study.py",
        project / "experiments" / "test_scalp_first_hit_study.py",
        project / "experiments" / "audit_scalp_first_hit_output.py",
        project / "experiments" / "scalp_opportunity_study.py",
        project / "experiments" / "key_level_strategies_2026.py",
        project / "suite_data.py",
    ]
    for source in sources:
        if source.is_file():
            shutil.copy2(source, output / "source" / source.name)
    hashes = {
        path.name: _digest(path) for path in (output / "source").iterdir()
        if path.is_file()
    }
    (output / "source_hashes.json").write_text(
        json.dumps(hashes, indent=2), encoding="utf-8"
    )
    print(evaluation.to_string(index=False), flush=True)
    print(f"REPORT {output / 'RESULTS.md'}", flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.project, args.output)


if __name__ == "__main__":
    main()
