"""Run the causal MGC scalp-opportunity study on cached 2022-2026 data."""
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
DEFAULT_OUTPUT = PROJECT / "outputs" / "mgc-scalp-opportunity-study"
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


def _format(value, kind: str) -> str:
    if value is None or pd.isna(value):
        return "—"
    if kind == "money":
        return f"${value:,.0f}"
    if kind == "small_money":
        return f"${value:,.2f}"
    if kind == "percent":
        return f"{value:.1f}%"
    if kind == "decimal":
        return f"{value:.2f}"
    return str(value)


def _write_report(output: Path, diagnostics: dict, audit: pd.DataFrame,
                  selected: pd.DataFrame, evaluation: pd.DataFrame) -> None:
    eligible = int(audit.eligible.sum())
    excluded = len(audit) - eligible
    lines = [
        "# MGC scalp opportunity study", "",
        "This event study evaluates three causal one-minute setup families during "
        "London and New York. Each opportunity is labeled independently, so outcomes "
        "can overlap and are not yet a tradable combined-account backtest.", "",
        "The search used 2022-2024 only. For each family it selected one target, one "
        "holding horizon, and at most one simple context condition. The chosen rule "
        "was then frozen for 2025 validation. The repeatedly viewed 2026 period is "
        "reported separately as a diagnostic.", "",
        "## Coverage and frequency", "",
        f"- Generated opportunities: {diagnostics['opportunities']:,}",
        f"- Complete 30-minute outcome paths: {eligible:,}",
        f"- Excluded incomplete paths: {excluded:,}",
    ]
    for family, count in diagnostics["by_family"].items():
        lines.append(f"- {family}: {count:,} generated opportunities")
    lines += ["", "## Frozen rule selection", "",
              "| Family | Horizon | Target | Simple condition | Discovery PF | Discovery avg | Discovery passed? |",
              "|---|---:|---:|---|---:|---:|---|"]
    for row in selected.to_dict("records"):
        lines.append(
            f"| {row['family']} | {int(row['horizon_minutes'])}m | {row['target_r']:.2f}R | "
            f"{row['filter']} | {_format(row['profit_factor'], 'decimal')} | "
            f"{_format(row['average_outcome'], 'small_money')} | "
            f"{'Yes' if row['discovery_selection_pass'] else 'No'} |"
        )
    lines += ["", "## Walk-forward results", "",
              "| Family | Period | Opportunities | Win rate | PF | Net | Avg/opportunity | Positive quarters | Pass |",
              "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for row in evaluation.to_dict("records"):
        gate = "Yes" if bool(row["passes_validation_gate"]) else ("No" if row["period"] == "validation_2025" else "—")
        lines.append(
            f"| {row['family']} | {row['period']} | {int(row['opportunities'])} | "
            f"{_format(row['win_rate'], 'percent')} | {_format(row['profit_factor'], 'decimal')} | "
            f"{_format(row['net_pnl'], 'money')} | {_format(row['average_outcome'], 'small_money')} | "
            f"{int(row['positive_quarters'])}/{int(row['total_quarters'])} | {gate} |"
        )
    passes = evaluation.loc[
        evaluation.period.eq("validation_2025") & evaluation.passes_validation_gate
    ]
    lines += ["", "## Verdict", ""]
    if passes.empty:
        lines.append(
            "No setup family passed the frozen 2025 opportunity gate. The study does "
            "not support promoting any candidate to account sizing or safeguards."
        )
    else:
        lines.append(
            f"{len(passes)} setup family/families passed the frozen 2025 opportunity "
            "gate. A separate non-overlapping execution backtest is still required "
            "before treating the result as a tradable strategy."
        )
    lines += ["", "Validation requires at least 150 opportunities, positive net P/L, "
              "profit factor at least 1.15, average outcome at least $2 after costs, "
              "and at least three positive quarters. Costs are $1 commission and "
              "0.1 point slippage per side for one MGC contract.", "",
              "The complete-future-path gate is retrospective and can bias results. "
              "No paid data request, broker connection, account safeguard, or scaling "
              "is part of this study."]
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(project: Path, output: Path) -> Path:
    project, output = project.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    (output / "source").mkdir()
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))

    from experiments.scalp_opportunity_study import (
        build_opportunities, evaluate_selected, label_opportunities,
        select_discovery_rules,
    )
    from run_strategy_suite import PREPARED
    from suite_data import load_market

    started = time.perf_counter()
    print("Loading verified local cache; no data request or broker connection", flush=True)
    market = load_market(project, project / PREPARED)
    print("Generating causal setup opportunities without viewing outcomes", flush=True)
    opportunities, diagnostics = build_opportunities(market, START, END)
    opportunities.to_csv(output / "opportunities.csv", index=False)
    print(json.dumps(_clean(diagnostics), indent=2), flush=True)

    print("Labeling frozen opportunities with complete future paths", flush=True)
    outcomes, path_audit = label_opportunities(market["minute"], opportunities)
    outcomes.to_csv(output / "outcomes.csv", index=False)
    path_audit.to_csv(output / "path_audit.csv", index=False)
    print(
        f"Eligible paths: {int(path_audit.eligible.sum())}/{len(path_audit)}; "
        f"outcome rows: {len(outcomes)}", flush=True,
    )

    selected, search = select_discovery_rules(opportunities, outcomes)
    evaluation = evaluate_selected(opportunities, outcomes, selected)
    selected.to_csv(output / "selected_rules.csv", index=False)
    search.to_csv(output / "discovery_search.csv", index=False)
    evaluation.to_csv(output / "walk_forward.csv", index=False)

    payload = {
        "metadata": {
            "protocol": "mgc-scalp-opportunity-study-v1",
            "start_inclusive": START, "end_exclusive": END,
            "discovery": "2022-2024", "validation": "2025",
            "diagnostic": "2026 already viewed",
            "contracts": 1,
            "costs": {"commission_per_side": 1.0, "slippage_points_per_side": .1},
            "account_safeguards": False, "scaling": False,
            "overlapping_event_study": True,
            "runtime_seconds": time.perf_counter() - started,
        },
        "opportunity_diagnostics": diagnostics,
        "path_eligibility": {
            "eligible": int(path_audit.eligible.sum()),
            "excluded": int((~path_audit.eligible).sum()),
            "reasons": path_audit.loc[~path_audit.eligible, "exclusion_reason"].value_counts().to_dict(),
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
        Path(__file__), project / "experiments" / "scalp_opportunity_study.py",
        project / "experiments" / "test_scalp_opportunity_study.py",
        project / "experiments" / "audit_scalp_opportunity_output.py",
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
