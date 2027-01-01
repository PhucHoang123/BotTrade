"""Run the causal MNQ regime router from the audited scalp event study.

This command reads local files only.  It does not request data, connect to a
broker, size an account, or place orders.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from experiments.mnq_strategy_router import (
    FAMILY_PRIORITY,
    FAMILY_RULES,
    route,
)


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT / "outputs" / "mnq-scalp-walkforward-20261020-02"
DEFAULT_OUTPUT = PROJECT / "outputs" / "mnq-strategy-router-two-family-new"
PERIODS = (
    ("discovery_2022_2024", (2022, 2023, 2024)),
    ("retrospective_2025", (2025,)),
    ("diagnostic_2026", (2026,)),
)
STREAMS = {
    "CAUSAL_ROUTER": FAMILY_PRIORITY,
    "TREND_PULLBACK_ONLY": ("TREND_PULLBACK",),
    "LEVEL_SWEEP_ONLY": ("LEVEL_SWEEP",),
}


def _digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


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


def _verify_input(input_folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = (
        "opportunities.csv", "outcomes.csv", "selected_rules.csv",
        "results.json", "audit.json",
    )
    missing = [name for name in required if not (input_folder / name).is_file()]
    if missing:
        raise FileNotFoundError(f"MNQ event-study input missing: {missing}")
    audit = json.loads((input_folder / "audit.json").read_text(encoding="utf-8"))
    if audit.get("status") != "PASS" or audit.get("passed") != audit.get("total"):
        raise ValueError("MNQ event-study input audit did not pass")

    selected = pd.read_csv(input_folder / "selected_rules.csv")
    if not set(FAMILY_RULES).issubset(set(selected.family)):
        raise ValueError("Retained frozen family selection is missing from input")
    for family, rule in FAMILY_RULES.items():
        matching = selected.loc[selected.family.eq(family)]
        if len(matching) != 1:
            raise ValueError(f"Expected one frozen rule for {family}")
        row = matching.iloc[0]
        if (
            int(row["horizon_minutes"]) != rule.horizon_minutes
            or not math.isclose(float(row["target_r"]), rule.target_r)
            or str(row["filter"]) != rule.context_filter
        ):
            raise ValueError(f"Frozen rule drift for {family}")
    opportunities = pd.read_csv(
        input_folder / "opportunities.csv",
        parse_dates=["prospective_fill_time", "signal_bar_open", "source_available_at"],
    )
    outcomes = pd.read_csv(input_folder / "outcomes.csv")
    return opportunities, outcomes


def _max_consecutive_losses(pnl: pd.Series) -> int:
    longest = current = 0
    for value in pnl.astype(float):
        if value < 0:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def trade_metrics(trades: pd.DataFrame, available_days: int) -> dict:
    if trades.empty:
        return {
            "trades": 0, "wins": 0, "losses": 0, "breakeven": 0,
            "win_rate": None, "net_pnl": 0.0,
            "gross_before_modeled_costs": 0.0, "modeled_costs": 0.0,
            "profit_factor": None, "average_trade": None,
            "average_winner": None, "average_loser": None,
            "closed_trade_max_drawdown": 0.0,
            "positive_months": 0, "total_months": 0,
            "positive_quarters": 0, "total_quarters": 0,
            "max_consecutive_losses": 0,
            "available_days": available_days,
            "trades_per_available_day": 0.0 if available_days else None,
        }
    pnl = trades.net_dollars.astype(float)
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    equity = np.r_[0.0, pnl.cumsum().to_numpy()]
    drawdown = np.maximum.accumulate(equity) - equity
    stamps = pd.to_datetime(trades.prospective_fill_time, utc=True).dt.tz_convert(
        "America/New_York"
    )
    months = stamps.dt.tz_localize(None).dt.to_period("M")
    quarters = stamps.dt.tz_localize(None).dt.to_period("Q")
    monthly = pnl.groupby(months).sum()
    quarterly = pnl.groupby(quarters).sum()
    modeled_costs = (
        trades.commission_dollars.astype(float)
        + trades.slippage_dollars.astype(float)
    ).sum()
    return {
        "trades": len(trades),
        "wins": len(wins),
        "losses": len(losses),
        "breakeven": int(pnl.eq(0).sum()),
        "win_rate": float(pnl.gt(0).mean() * 100),
        "net_pnl": float(pnl.sum()),
        "gross_before_modeled_costs": float(pnl.sum() + modeled_costs),
        "modeled_costs": float(modeled_costs),
        "profit_factor": (
            float(wins.sum() / abs(losses.sum())) if len(losses)
            else (float("inf") if len(wins) else None)
        ),
        "average_trade": float(pnl.mean()),
        "average_winner": float(wins.mean()) if len(wins) else None,
        "average_loser": float(losses.mean()) if len(losses) else None,
        "closed_trade_max_drawdown": float(drawdown.max()),
        "positive_months": int(monthly.gt(0).sum()),
        "total_months": len(monthly),
        "positive_quarters": int(quarterly.gt(0).sum()),
        "total_quarters": len(quarterly),
        "max_consecutive_losses": _max_consecutive_losses(pnl),
        "available_days": available_days,
        "trades_per_available_day": len(trades) / available_days if available_days else None,
    }


def _period_mask(stamps: pd.Series, years: tuple[int, ...]) -> pd.Series:
    return pd.to_datetime(stamps, utc=True).dt.year.isin(years)


def _available_days(opportunities: pd.DataFrame, years: tuple[int, ...]) -> int:
    selected = opportunities.loc[
        _period_mask(opportunities.prospective_fill_time, years),
        "prospective_fill_time",
    ]
    local = pd.to_datetime(selected, utc=True).dt.tz_convert("America/New_York")
    return int(local.dt.date.nunique())


def _monthly_rows(stream: str, trades: pd.DataFrame) -> list[dict]:
    if trades.empty:
        return []
    frame = trades.copy()
    stamp = pd.to_datetime(frame.prospective_fill_time, utc=True).dt.tz_convert(
        "America/New_York"
    )
    frame["month"] = stamp.dt.tz_localize(None).dt.to_period("M").astype(str)
    rows = []
    for month, group in frame.groupby("month", sort=True):
        metrics = trade_metrics(group, int(stamp.loc[group.index].dt.date.nunique()))
        rows.append({"stream": stream, "month": month, **metrics})
    return rows


def _research_gate(row: dict) -> bool:
    return bool(
        row["trades"] >= 150
        and row["net_pnl"] > 0
        and (row["profit_factor"] or 0) >= 1.15
        and (row["average_trade"] or -math.inf) >= 2.0
        and row["positive_quarters"] >= 3
    )


def _money(value) -> str:
    return "N/A" if value is None or pd.isna(value) else f"${value:,.2f}"


def _number(value, digits=2) -> str:
    return "N/A" if value is None or pd.isna(value) else f"{value:.{digits}f}"


def _write_report(
    output: Path,
    metrics: pd.DataFrame,
    contribution: pd.DataFrame,
    diagnostics: dict,
) -> None:
    lines = [
        "# MNQ causal strategy-router result", "",
        "The router executes one MNQ contract and holds only one position at a time. "
        "It uses the previously frozen exit and context rule for each retained family, then "
        "prioritizes level sweep over trend pullback when signals "
        "share a timestamp. It makes no data request and applies no account safeguard, "
        "scaling or trailing rule.", "",
        "Because the component results for 2025 and 2026 were already viewed before "
        "this router was built, these periods are retrospective and diagnostic checks. "
        "They are not fresh holdouts.", "",
        "## Router rules", "",
        "| Priority | Family | Hold | Target | Context |", "|---:|---|---:|---:|---|",
    ]
    for rank, family in enumerate(FAMILY_PRIORITY, start=1):
        rule = FAMILY_RULES[family]
        lines.append(
            f"| {rank} | {family} | {rule.horizon_minutes}m | "
            f"{rule.target_r:g}R | {rule.context_filter} |"
        )
    lines += [
        "", "## Performance", "",
        "| Stream | Period | Trades | Trades/day | Win rate | PF | Gross before costs | Costs | Net | Avg/trade | Closed-trade max DD | Positive months | Gate |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in metrics.to_dict("records"):
        gate = "Yes" if row["meets_research_gate"] else "No"
        if row["period"] != "retrospective_2025":
            gate = "N/A"
        lines.append(
            f"| {row['stream']} | {row['period']} | {int(row['trades'])} | "
            f"{_number(row['trades_per_available_day'])} | "
            f"{_number(row['win_rate'], 1)}% | {_number(row['profit_factor'])} | "
            f"{_money(row['gross_before_modeled_costs'])} | "
            f"{_money(row['modeled_costs'])} | {_money(row['net_pnl'])} | "
            f"{_money(row['average_trade'])} | "
            f"{_money(row['closed_trade_max_drawdown'])} | "
            f"{int(row['positive_months'])}/{int(row['total_months'])} | {gate} |"
        )
    lines += ["", "## Router contribution", "",
              "| Period | Family | Trades | Net | Average |", "|---|---|---:|---:|---:|"]
    for row in contribution.to_dict("records"):
        lines.append(
            f"| {row['period']} | {row['family']} | {int(row['trades'])} | "
            f"{_money(row['net_pnl'])} | {_money(row['average_trade'])} |"
        )
    router_2025 = metrics.loc[
        metrics.stream.eq("CAUSAL_ROUTER") & metrics.period.eq("retrospective_2025")
    ].iloc[0]
    lines += ["", "## Interpretation", ""]
    if bool(router_2025.meets_research_gate):
        lines.append(
            "The combined stream meets the numerical research gate on the already-viewed "
            "2025 period. It still needs genuinely new forward data before it can be "
            "called validated."
        )
    else:
        lines.append(
            "The combined stream does not meet the research gate on 2025. Routing reduces "
            "collisions and overlapping exposure, but it does not create an edge when the "
            "underlying entries remain weak."
        )
    lines += [
        "",
        f"The router considered {diagnostics['configured_candidates']:,} configured "
        f"candidates and executed {diagnostics['router_trades']:,}. It suppressed "
        f"{diagnostics['position_busy']:,} while a position was open and "
        f"{diagnostics['simultaneous_lower_priority']:,} simultaneous lower-priority "
        "signals. Maximum drawdown is measured from closed trades only; it excludes "
        "intratrade unrealized movement.",
    ]
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(project: Path, input_folder: Path, output: Path) -> Path:
    project = project.resolve()
    input_folder = input_folder.resolve()
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    (output / "source").mkdir()
    opportunities, outcomes = _verify_input(input_folder)

    all_trades: list[pd.DataFrame] = []
    router_audit = router_candidates = None
    metric_rows: list[dict] = []
    monthly_rows: list[dict] = []
    for stream, families in STREAMS.items():
        trades, audit, candidates = route(opportunities, outcomes, families)
        trades.insert(0, "stream", stream)
        all_trades.append(trades)
        monthly_rows.extend(_monthly_rows(stream, trades))
        for period, years in PERIODS:
            chosen = trades.loc[_period_mask(trades.prospective_fill_time, years)]
            row = {
                "stream": stream,
                "period": period,
                **trade_metrics(chosen, _available_days(opportunities, years)),
            }
            row["meets_research_gate"] = (
                _research_gate(row) if period == "retrospective_2025" else False
            )
            metric_rows.append(row)
        if stream == "CAUSAL_ROUTER":
            router_audit, router_candidates = audit, candidates

    assert router_audit is not None and router_candidates is not None
    trades_frame = pd.concat(all_trades, ignore_index=True)
    metrics = pd.DataFrame(metric_rows)
    monthly = pd.DataFrame(monthly_rows)
    router_trades = trades_frame.loc[trades_frame.stream.eq("CAUSAL_ROUTER")].copy()

    contribution_rows = []
    for period, years in PERIODS:
        scoped = router_trades.loc[
            _period_mask(router_trades.prospective_fill_time, years)
        ]
        for family in FAMILY_PRIORITY:
            group = scoped.loc[scoped.family.eq(family)]
            result = trade_metrics(group, _available_days(opportunities, years))
            contribution_rows.append({
                "period": period, "family": family,
                "trades": result["trades"], "net_pnl": result["net_pnl"],
                "average_trade": result["average_trade"],
            })
    contribution = pd.DataFrame(contribution_rows)
    diagnostics = {
        "configured_candidates": len(router_candidates),
        "router_trades": len(router_trades),
        "position_busy": int(router_audit.reason.eq("position_busy").sum()),
        "simultaneous_lower_priority": int(
            router_audit.reason.eq("simultaneous_lower_priority").sum()
        ),
        "selected_by_family": router_trades.groupby("family").size().astype(int).to_dict(),
    }

    trades_frame.to_csv(output / "trades.csv", index=False)
    router_candidates.to_csv(output / "router_candidates.csv", index=False)
    router_audit.to_csv(output / "router_audit.csv", index=False)
    metrics.to_csv(output / "performance.csv", index=False)
    monthly.to_csv(output / "monthly.csv", index=False)
    contribution.to_csv(output / "router_contribution.csv", index=False)

    input_files = (
        "opportunities.csv", "outcomes.csv", "selected_rules.csv",
        "results.json", "audit.json",
    )
    input_hashes = {
        name: {"sha256": _digest(input_folder / name), "bytes": (input_folder / name).stat().st_size}
        for name in input_files
    }
    sources = (
        Path(__file__),
        project / "experiments" / "mnq_strategy_router.py",
        project / "experiments" / "audit_mnq_strategy_router.py",
    )
    for source in sources:
        shutil.copy2(source, output / "source" / source.name)
    source_hashes = {
        path.name: _digest(path) for path in (output / "source").iterdir()
    }
    (output / "source_hashes.json").write_text(
        json.dumps(source_hashes, indent=2), encoding="utf-8"
    )
    payload = {
        "metadata": {
            "protocol": "mnq-causal-strategy-router-v2-two-family",
            "input_folder": str(input_folder),
            "instrument": "MNQ",
            "contracts": 1,
            "position_limit": 1,
            "entry_session": "New York 07:00-13:59 ET",
            "commission_per_side": 0.50,
            "slippage_points_per_side": 0.25,
            "point_value": 2.0,
            "round_trip_modeled_cost": 2.0,
            "family_priority": list(FAMILY_PRIORITY),
            "family_rules": {
                family: {
                    "horizon_minutes": rule.horizon_minutes,
                    "target_r": rule.target_r,
                    "context_filter": rule.context_filter,
                }
                for family, rule in FAMILY_RULES.items()
            },
            "account_safeguards": False,
            "account_sizing": False,
            "trailing_stop": False,
            "holdout_warning": "2025 and 2026 component results were viewed before router construction",
            "drawdown_definition": "peak-to-trough cumulative closed-trade net P/L",
        },
        "input_hashes": input_hashes,
        "diagnostics": diagnostics,
        "performance": metrics.to_dict("records"),
        "router_contribution": contribution.to_dict("records"),
    }
    (output / "results.json").write_text(
        json.dumps(_clean(payload), indent=2, allow_nan=False), encoding="utf-8"
    )
    _write_report(output, metrics, contribution, diagnostics)
    print(metrics.to_string(index=False), flush=True)
    print(json.dumps(_clean(diagnostics), indent=2), flush=True)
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
