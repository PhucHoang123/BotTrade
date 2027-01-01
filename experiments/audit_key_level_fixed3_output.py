"""Consistency audit for the fixed-three London/New York evaluation output."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_SITE = Path(r"C:\Users\phucm\OneDrive\Documents\SideProjects\BotTrade\.venv\Lib\site-packages")
if PROJECT_SITE.is_dir() and str(PROJECT_SITE) not in sys.path:
    sys.path.insert(0, str(PROJECT_SITE))

import pandas as pd


def audit(output: Path) -> dict:
    output = Path(output).resolve()
    payload = json.loads((output / "results.json").read_text(encoding="utf-8"))
    accounts = pd.read_csv(output / "accounts.csv")
    trades = pd.read_csv(output / "account_trades.csv")
    errors = []
    strategies = set(payload["metadata"]["strategy_configs"])
    expected = int(payload["metadata"]["accounts_per_strategy"])

    if set(accounts.strategy) != strategies:
        errors.append("strategy set mismatch")
    if not accounts.groupby("strategy").size().eq(expected).all():
        errors.append("account count mismatch")
    if len(trades) != int(accounts.trades.sum()):
        errors.append("trade rows do not reconcile")
    if set(trades.experiment_id) - set(accounts.experiment_id):
        errors.append("unknown experiment in trades")
    if len(trades) and not trades.quantity.eq(3).all():
        errors.append("a trade did not use exactly three contracts")
    if len(trades) and not trades.target_r.eq(3.0).all():
        errors.append("a trade did not use a 3R target")
    if accounts.skipped_risk.ne(0).any():
        errors.append("a setup was suppressed by risk sizing")
    if accounts.permanent_stop.astype(str).str.lower().eq("true").any():
        errors.append("a protective account halt occurred")
    if not accounts.loc[accounts.outcome.eq("passed"), "final_equity"].ge(26_250).all():
        errors.append("pass below target")
    if accounts.loc[accounts.outcome.eq("breached"), "stop_time"].isna().any():
        errors.append("breach without stop time")
    if not set(accounts.outcome).issubset({"passed", "breached", "unfinished"}):
        errors.append("unexpected outcome")

    if len(trades):
        stamps = pd.to_datetime(trades.entry_time, utc=True)
        london = stamps.dt.tz_convert("Europe/London")
        new_york = stamps.dt.tz_convert("America/New_York")
        london_clock = london.dt.hour * 60 + london.dt.minute
        ny_clock = new_york.dt.hour * 60 + new_york.dt.minute
        valid_session = (
            (london.dt.dayofweek.lt(5) & london_clock.between(480, 659))
            | (new_york.dt.dayofweek.lt(5) & ny_clock.between(420, 839))
        )
        if not valid_session.all():
            errors.append("trade outside London/New York windows")

    for row in payload["summary"]:
        group = accounts.loc[accounts.strategy.eq(row["strategy"])]
        if int(group.outcome.eq("passed").sum()) != row["passes"]:
            errors.append(f"{row['strategy']} pass mismatch")
        if int(group.outcome.eq("breached").sum()) != row["breaches"]:
            errors.append(f"{row['strategy']} breach mismatch")
    result = {
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "strategies": len(strategies),
        "accounts": len(accounts),
        "account_trades": len(trades),
        "passes": int(accounts.outcome.eq("passed").sum()),
        "breaches": int(accounts.outcome.eq("breached").sum()),
        "unfinished": int(accounts.outcome.eq("unfinished").sum()),
        "quantity_values": sorted(trades.quantity.unique().tolist()) if len(trades) else [],
        "target_r_values": sorted(trades.target_r.unique().tolist()) if len(trades) else [],
        "risk_suppressions": int(accounts.skipped_risk.sum()),
        "protective_halts": int(accounts.permanent_stop.astype(str).str.lower().eq("true").sum()),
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
