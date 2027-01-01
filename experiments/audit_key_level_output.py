"""Independent consistency checks for a key-level 100-account output."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_SITE = Path(r"C:\Users\phucm\OneDrive\Documents\SideProjects\BotTrade\.venv\Lib\site-packages")
if PROJECT_SITE.is_dir() and str(PROJECT_SITE) not in sys.path:
    sys.path.insert(0, str(PROJECT_SITE))

import pandas as pd


NY = "America/New_York"


def audit(output: Path) -> dict:
    output = Path(output).resolve()
    payload = json.loads((output / "results.json").read_text(encoding="utf-8"))
    accounts = pd.read_csv(output / "accounts.csv")
    trades = pd.read_csv(output / "account_trades.csv")
    summary = pd.read_csv(output / "summary.csv")
    news = set(pd.read_csv(output / "excluded_news_events.csv").event_date.astype(str))
    errors = []

    expected_strategies = set(payload["metadata"]["strategy_configs"])
    if set(accounts.strategy) != expected_strategies:
        errors.append("strategy set does not reconcile")
    counts = accounts.groupby("strategy").size()
    if not counts.eq(payload["metadata"]["accounts_per_strategy"]).all():
        errors.append("account count does not reconcile")
    if len(accounts) != len(expected_strategies) * payload["metadata"]["accounts_per_strategy"]:
        errors.append("total account rows do not reconcile")
    if set(trades.experiment_id) - set(accounts.experiment_id):
        errors.append("account trade references an unknown experiment")
    if len(trades) != int(accounts.trades.sum()):
        errors.append("account trade rows do not reconcile")
    if len(trades) and (not trades.quantity.between(1, 5).all()
                        or not trades.quantity.mod(1).eq(0).all()):
        errors.append("quantity outside whole-number 1..5")
    if not accounts.loc[accounts.outcome.eq("passed"), "final_equity"].ge(26_250).all():
        errors.append("a pass ended below target")
    if accounts.loc[~accounts.outcome.eq("passed"), "target_reached_time"].notna().any():
        errors.append("a non-pass has a target time")
    if len(trades):
        entry = pd.to_datetime(trades.entry_time, utc=True)
        local = entry.dt.tz_convert(NY)
        minutes = local.dt.hour * 60 + local.dt.minute
        if not minutes.between(420, 839).all():
            errors.append("trade outside 07:00-13:59 New York")
        if set(local.dt.strftime("%Y-%m-%d")) & news:
            errors.append("trade occurred on an excluded news date")
        if not trades.target_r.eq(3.0).all():
            errors.append("trade without fixed 3R target")
    for sid, config in payload["metadata"]["strategy_configs"].items():
        if config["target_r"] != 3.0:
            errors.append(f"{sid} config target is not 3R")
    for row in payload["summary"]:
        actual = accounts.loc[accounts.strategy.eq(row["strategy"])]
        if int(actual.outcome.eq("passed").sum()) != row["passes"]:
            errors.append(f"{row['strategy']} pass summary mismatch")
    if len(summary) != len(payload["summary"]):
        errors.append("summary CSV/JSON length mismatch")

    result = {
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "strategies": len(expected_strategies),
        "accounts": len(accounts),
        "account_trades": len(trades),
        "passes": int(accounts.outcome.eq("passed").sum()),
        "news_dates": len(news),
        "quantity_min": int(trades.quantity.min()) if len(trades) else None,
        "quantity_max": int(trades.quantity.max()) if len(trades) else None,
        "target_r_values": sorted(trades.target_r.unique().tolist()) if len(trades) else [],
    }
    (output / "audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if errors:
        raise AssertionError("; ".join(errors))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.output), indent=2))


if __name__ == "__main__":
    main()
