"""Compare causal trailing stops on frozen first-hit MGC candidates."""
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
DEFAULT_INPUT = PROJECT / "outputs" / "mgc-scalp-first-hit-study-20261020-01"
DEFAULT_OUTPUT = PROJECT / "outputs" / "mgc-scalp-trailing-study-20261020-01"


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
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _fmt(value, kind: str) -> str:
    if value is None or pd.isna(value):
        return "—"
    if kind == "money":
        return f"${value:,.0f}"
    if kind == "small":
        return f"${value:,.2f}"
    if kind == "percent":
        return f"{value:.1f}%"
    return f"{value:.2f}"


def _write_report(output: Path, selected: pd.DataFrame, evaluation: pd.DataFrame,
                  comparison: pd.DataFrame) -> None:
    validation_comparison = comparison.loc[comparison.period.eq("validation_2025")]
    lines = [
        "# MGC causal trailing-stop study", "",
        "The entry rules, family-specific target, and no-time-limit first-hit model "
        "are unchanged. This study compares one fixed-stop control and five trailing "
        "policies. A trail triggered inside a one-minute candle becomes active on the "
        "next candle, preventing an impossible same-candle ordering advantage.", "",
        "Policies: break-even after 0.50R, 0.75R, or 1.00R; lock 0.25R after 0.75R; "
        "or lock 0.50R after 1.00R. The search uses 2022-2024 and freezes one policy "
        "per family for 2025 validation.", "",
        "## Discovery selections", "",
        "| Family | Selected policy | PF | Avg | Positive years | Discovery passed? |",
        "|---|---|---:|---:|---:|---|",
    ]
    for row in selected.to_dict("records"):
        lines.append(
            f"| {row['family']} | {row['policy']} | {_fmt(row['profit_factor'], 'decimal')} | "
            f"{_fmt(row['average_outcome'], 'small')} | {int(row['positive_discovery_years'])}/3 | "
            f"{'Yes' if row['discovery_selection_pass'] else 'No'} |"
        )
    lines += ["", "## Frozen walk-forward results", "",
              "| Family | Period | Policy | Outcomes | Win rate | PF | Net | Avg | Trail triggered | Trailing exits | Pass |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for row in evaluation.to_dict("records"):
        gate = "Yes" if bool(row["passes_validation_gate"]) else ("No" if row["period"] == "validation_2025" else "—")
        lines.append(
            f"| {row['family']} | {row['period']} | {row['policy']} | {int(row['opportunities'])} | "
            f"{_fmt(row['win_rate'], 'percent')} | {_fmt(row['profit_factor'], 'decimal')} | "
            f"{_fmt(row['net_pnl'], 'money')} | {_fmt(row['average_outcome'], 'small')} | "
            f"{_fmt(row['trail_activation_rate'], 'percent')} | {_fmt(row['trailing_stop_rate'], 'percent')} | {gate} |"
        )
    lines += ["", "## 2025 policy comparison", "",
              "| Family | Policy | PF | Net | Avg | Win rate |",
              "|---|---|---:|---:|---:|---:|"]
    for row in validation_comparison.sort_values(["family", "net_pnl"], ascending=[True, False]).to_dict("records"):
        lines.append(
            f"| {row['family']} | {row['policy']} | {_fmt(row['profit_factor'], 'decimal')} | "
            f"{_fmt(row['net_pnl'], 'money')} | {_fmt(row['average_outcome'], 'small')} | "
            f"{_fmt(row['win_rate'], 'percent')} |"
        )
    passes = evaluation.loc[
        evaluation.period.eq("validation_2025") & evaluation.passes_validation_gate
    ]
    lines += ["", "## Verdict", ""]
    if passes.empty:
        lines.append(
            "No discovery-selected trailing policy passed the frozen 2025 validation "
            "gate. Trailing stops therefore do not yet justify account sizing."
        )
    else:
        lines.append(
            f"{len(passes)} selected trailing policy/policies passed 2025 validation. "
            "A non-overlapping account execution test is still required."
        )
    lines += ["", "Outcomes remain independent and can overlap. The study uses one "
              "MGC contract, $1 commission and 0.1 point slippage per side, no maximum "
              "hold, no account safeguard, and no scaling."]
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(project: Path, input_folder: Path, output: Path) -> Path:
    project, input_folder, output = project.resolve(), input_folder.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    (output / "source").mkdir()
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))
    source_audit = json.loads((input_folder / "audit.json").read_text(encoding="utf-8"))
    if source_audit.get("status") != "PASS":
        raise ValueError("First-hit source output must pass its audit")

    from experiments.scalp_trailing_study import (
        POLICIES, build_selected_candidates, compare_all_policies,
        evaluate_selected_trails, run_trailing_paths, select_trailing_policies,
    )
    from run_strategy_suite import PREPARED
    from suite_data import load_market

    started = time.perf_counter()
    opportunities = pd.read_csv(input_folder / "opportunities.csv", parse_dates=[
        "prospective_fill_time", "signal_bar_open", "source_available_at",
    ])
    first_hit_rules = pd.read_csv(input_folder / "selected_rules.csv")
    candidates = build_selected_candidates(opportunities, first_hit_rules)
    candidates.to_csv(output / "candidates.csv", index=False)
    print(f"Frozen selected candidates: {len(candidates)}", flush=True)
    print("Loading verified local cache; no data request or broker connection", flush=True)
    market = load_market(project, project / PREPARED)
    outcomes, path_audit = run_trailing_paths(market["minute"], candidates)
    outcomes.to_csv(output / "outcomes.csv", index=False)
    path_audit.to_csv(output / "path_audit.csv", index=False)
    print(
        f"Resolved: {int(path_audit.resolved.sum())}/{len(path_audit)} policy paths",
        flush=True,
    )
    selected, search = select_trailing_policies(candidates, outcomes, path_audit)
    evaluation = evaluate_selected_trails(candidates, outcomes, path_audit, selected)
    comparison = compare_all_policies(candidates, outcomes, path_audit)
    selected.to_csv(output / "selected_policies.csv", index=False)
    search.to_csv(output / "discovery_search.csv", index=False)
    evaluation.to_csv(output / "walk_forward.csv", index=False)
    comparison.to_csv(output / "policy_comparison.csv", index=False)
    payload = {
        "metadata": {
            "protocol": "mgc-scalp-causal-trailing-v1",
            "source_first_hit_output": str(input_folder),
            "source_audit_status": source_audit["status"],
            "trail_activation": "trigger observed in completed minute; revised stop active next minute",
            "policies": POLICIES, "contracts": 1, "maximum_hold": None,
            "costs": {"commission_per_side": 1.0, "slippage_points_per_side": .1},
            "account_safeguards": False, "scaling": False,
            "runtime_seconds": time.perf_counter() - started,
        },
        "selected_policies": selected.to_dict("records"),
        "walk_forward": evaluation.to_dict("records"),
        "validation_passes": evaluation.loc[
            evaluation.period.eq("validation_2025") & evaluation.passes_validation_gate,
            "family",
        ].tolist(),
    }
    (output / "results.json").write_text(
        json.dumps(_clean(payload), indent=2, allow_nan=False), encoding="utf-8"
    )
    _write_report(output, selected, evaluation, comparison)

    sources = [
        Path(__file__), project / "experiments" / "scalp_trailing_study.py",
        project / "experiments" / "test_scalp_trailing_study.py",
        project / "experiments" / "audit_scalp_trailing_output.py",
        project / "experiments" / "scalp_first_hit_study.py",
        project / "experiments" / "scalp_opportunity_study.py",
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
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.project, args.input, args.output)


if __name__ == "__main__":
    main()
