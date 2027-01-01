"""Measure conservative pre-exit MFE for frozen first-hit opportunity rules."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT / "outputs" / "mgc-scalp-first-hit-study-20261020-01"
DEFAULT_OUTPUT = PROJECT / "outputs" / "mgc-scalp-first-hit-excursions-20261020-01"
THRESHOLDS_R = (.25, .50, .75, 1.0, 1.5, 2.0)


def _period(year: int) -> str:
    if year <= 2024:
        return "discovery_2022_2024"
    if year == 2025:
        return "validation_2025"
    return "diagnostic_2026"


def _selected_rows(opportunities: pd.DataFrame, outcomes: pd.DataFrame,
                   selected: pd.DataFrame) -> pd.DataFrame:
    from experiments.scalp_opportunity_study import filter_mask

    merged = opportunities.merge(outcomes, on="opportunity_id", how="inner")
    parts = []
    for rule in selected.to_dict("records"):
        rows = merged.loc[
            merged.family.eq(rule["family"])
            & merged.target_r.eq(float(rule["target_r"]))
        ].copy()
        rows = rows.loc[filter_mask(rows, str(rule["filter"]))]
        rows["selected_filter"] = str(rule["filter"])
        parts.append(rows)
    result = pd.concat(parts, ignore_index=True)
    timestamp = pd.to_datetime(result.prospective_fill_time, utc=True)
    result["year"] = timestamp.dt.year
    result["period"] = result.year.map(_period)
    return result.sort_values(["prospective_fill_time", "family"], kind="mergesort")


def calculate_excursions(minute: pd.DataFrame, selected_rows: pd.DataFrame) -> pd.DataFrame:
    """Use only price observed before a resolved exit; stop bars are conservative."""
    frame = minute.copy()
    frame.index = frame.index.tz_convert("UTC").as_unit("ns")
    locations = frame.index.get_indexer(
        pd.DatetimeIndex(pd.to_datetime(selected_rows.prospective_fill_time, utc=True)).as_unit("ns")
    )
    records = []
    for row, location in zip(selected_rows.to_dict("records"), locations):
        if location < 0:
            raise ValueError(f"Missing entry minute for opportunity {row['opportunity_id']}")
        elapsed = int(row["elapsed_minutes"])
        exit_location = location + elapsed
        if exit_location >= len(frame):
            raise ValueError("Exit location exceeds cached data")
        side = int(row["side"])
        entry = float(row["entry_price"])
        risk = float(row["initial_r_points"])
        if row["exit_reason"] == "target":
            mfe_points = (float(row["target_price"]) - entry) * side
        else:
            # Same-minute OHLC ordering is unknown. Excluding the stop bar avoids
            # claiming a favorable excursion that may have occurred after the stop.
            before_stop = frame.iloc[location:exit_location]
            if before_stop.empty:
                mfe_points = 0.0
            elif side == 1:
                mfe_points = max(0.0, float(before_stop.high.max()) - entry)
            else:
                mfe_points = max(0.0, entry - float(before_stop.low.min()))
        record = {
            "opportunity_id": int(row["opportunity_id"]),
            "prospective_fill_time": row["prospective_fill_time"],
            "family": row["family"], "period": row["period"],
            "year": int(row["year"]), "session": row["session"],
            "direction": row["direction"], "target_r": float(row["target_r"]),
            "selected_filter": row["selected_filter"],
            "exit_reason": row["exit_reason"], "elapsed_minutes": elapsed,
            "initial_r_points": risk, "net_dollars": float(row["net_dollars"]),
            "mfe_points": mfe_points, "mfe_r": mfe_points / risk,
            "peak_unrealized_gross_dollars": mfe_points * 10.0,
        }
        for threshold in THRESHOLDS_R:
            record[f"reached_{str(threshold).replace('.', '_')}r"] = mfe_points + 1e-9 >= threshold * risk
        records.append(record)
    return pd.DataFrame(records)


def summarize(excursions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (family, period), group in excursions.groupby(["family", "period"], sort=True):
        losers = group.loc[group.net_dollars < 0]
        record = {
            "family": family, "period": period, "outcomes": len(group),
            "winners": int(group.net_dollars.gt(0).sum()),
            "losers": int(group.net_dollars.lt(0).sum()),
            "average_mfe_r": float(group.mfe_r.mean()),
            "median_mfe_r": float(group.mfe_r.median()),
            "average_peak_unrealized_gross_dollars": float(group.peak_unrealized_gross_dollars.mean()),
            "median_peak_unrealized_gross_dollars": float(group.peak_unrealized_gross_dollars.median()),
            "average_hold_minutes": float(group.elapsed_minutes.mean()),
        }
        for threshold in THRESHOLDS_R:
            key = f"reached_{str(threshold).replace('.', '_')}r"
            record[f"percent_reached_{threshold:g}r"] = float(group[key].mean() * 100)
            record[f"loser_percent_reached_{threshold:g}r"] = (
                float(losers[key].mean() * 100) if len(losers) else None
            )
        rows.append(record)
    return pd.DataFrame(rows)


def _write_report(output: Path, summary: pd.DataFrame) -> None:
    validation = summary.loc[summary.period.eq("validation_2025")]
    lines = [
        "# First-hit maximum favorable excursion", "",
        "This report measures each selected opportunity's peak unrealized profit "
        "before its SL/TP exit. Target exits use the target itself. For stop exits, "
        "the stop candle's favorable extreme is excluded because one-minute OHLC "
        "cannot prove whether it occurred before or after the stop.", "",
        "These are independent, overlapping opportunities rather than simultaneous "
        "account-level unrealized P/L. Dollar MFE is gross for one MGC contract.", "",
        "## 2025 validation", "",
        "| Family | Outcomes | Avg MFE | Median MFE | Avg peak $ | Reached 0.5R | Reached 1R | Losing trades that reached 0.5R |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in validation.to_dict("records"):
        lines.append(
            f"| {row['family']} | {int(row['outcomes'])} | {row['average_mfe_r']:.2f}R | "
            f"{row['median_mfe_r']:.2f}R | ${row['average_peak_unrealized_gross_dollars']:,.2f} | "
            f"{row['percent_reached_0.5r']:.1f}% | {row['percent_reached_1r']:.1f}% | "
            f"{row['loser_percent_reached_0.5r']:.1f}% |"
        )
    lines += ["", "Scaling is not tested here. Reaching an unrealized threshold does "
              "not prove that adding contracts there improves expectancy. A separate "
              "causal add-on simulation must charge a new entry commission and "
              "slippage and must keep total stop risk explicit."]
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(project: Path, input_folder: Path, output: Path) -> Path:
    project, input_folder, output = project.resolve(), input_folder.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))
    from run_strategy_suite import PREPARED
    from suite_data import load_market

    opportunities = pd.read_csv(input_folder / "opportunities.csv", parse_dates=[
        "prospective_fill_time", "signal_bar_open", "source_available_at",
    ])
    outcomes = pd.read_csv(input_folder / "outcomes.csv")
    selected = pd.read_csv(input_folder / "selected_rules.csv")
    chosen = _selected_rows(opportunities, outcomes, selected)
    market = load_market(project, project / PREPARED)
    excursions = calculate_excursions(market["minute"], chosen)
    summary = summarize(excursions)
    excursions.to_csv(output / "excursions.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    payload = {
        "metadata": {
            "source_first_hit_output": str(input_folder),
            "definition": "conservative maximum favorable excursion before resolved exit",
            "contracts": 1, "account_level": False,
        },
        "summary": summary.to_dict("records"),
    }
    (output / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _write_report(output, summary)
    print(validation_text(summary), flush=True)
    print(f"REPORT {output / 'RESULTS.md'}", flush=True)
    return output


def validation_text(summary: pd.DataFrame) -> str:
    columns = [
        "family", "outcomes", "average_mfe_r", "median_mfe_r",
        "average_peak_unrealized_gross_dollars", "percent_reached_0.5r",
        "percent_reached_1r", "loser_percent_reached_0.5r",
        "loser_percent_reached_1r",
    ]
    return summary.loc[summary.period.eq("validation_2025"), columns].to_string(index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.project, args.input, args.output)


if __name__ == "__main__":
    main()
