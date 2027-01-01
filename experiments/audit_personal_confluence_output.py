"""Audit the exported personal-confluence experiment and add breakdowns."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd


def _metrics(group: pd.DataFrame) -> dict:
    net = group.net_dollars.astype(float)
    wins = net[net > 0]
    losses = net[net < 0]
    return {
        "trades": len(group),
        "wins": int((net > 0).sum()),
        "win_rate": 100 * float((net > 0).mean()) if len(group) else None,
        "net_pnl": float(net.sum()),
        "profit_factor": (float(wins.sum() / -losses.sum()) if len(losses)
                          else None),
        "average_trade": float(net.mean()) if len(group) else None,
    }


def audit(output: Path) -> dict:
    output = output.resolve()
    summary = pd.read_csv(output / "summary.csv")
    accounts = pd.read_csv(output / "accounts.csv")
    account_trades = pd.read_csv(output / "account_trades.csv")
    continuous = pd.read_csv(output / "continuous_account.csv")
    distinct = pd.read_csv(
        output / "trades" / "KL_CONFLUENCE-distinct-fixed3-equivalent.csv"
    )
    signals = pd.read_csv(output / "signals" / "KL_CONFLUENCE.csv")

    checks = {
        "one_strategy": len(summary) == 1 and summary.strategy.iloc[0] == "KL_CONFLUENCE",
        "one_hundred_paths": len(accounts) == 100,
        "account_outcomes_complete": int(summary.passes.iloc[0] + summary.breaches.iloc[0]
                                         + summary.unfinished.iloc[0]) == 100,
        "all_filled_quantities_are_three": (
            distinct.quantity.astype(float).eq(3).all()
            and (account_trades.empty or account_trades.quantity.astype(float).eq(3).all())
        ),
        "all_targets_are_three_r": (
            distinct.target_r.astype(float).eq(3).all()
            and (account_trades.empty or account_trades.target_r.astype(float).eq(3).all())
        ),
        "signals_match_distinct_trades": len(signals) == len(distinct),
        "no_risk_suppression": int(accounts.skipped_risk.astype(float).sum()) == 0,
        "no_protective_halts": not accounts.permanent_stop.astype(bool).any(),
        "continuous_row_present": len(continuous) == 1,
        "finite_trade_prices_and_pnl": bool(
            distinct[["entry_price", "exit_price", "net_dollars"]]
            .apply(pd.to_numeric, errors="coerce").map(math.isfinite).all().all()
        ),
    }

    entry = pd.to_datetime(distinct.entry_time, utc=True)
    london = entry.dt.tz_convert("Europe/London")
    new_york = entry.dt.tz_convert("America/New_York")
    london_mask = (london.dt.hour >= 8) & (london.dt.hour < 11)
    ny_mask = (new_york.dt.hour >= 7) & (new_york.dt.hour < 14)
    checks["all_entries_in_london_or_new_york"] = bool((london_mask | ny_mask).all())
    distinct = distinct.copy()
    distinct["entry_session"] = pd.Series(
        ["London" if value else "New York" for value in london_mask],
        index=distinct.index,
    )

    session = {
        name: _metrics(group) for name, group in distinct.groupby("entry_session", sort=True)
    }
    direction = {
        name: _metrics(group) for name, group in distinct.groupby("direction", sort=True)
    }
    exit_reason = {
        name: _metrics(group) for name, group in distinct.groupby("exit_reason", sort=True)
    }
    checks = {name: bool(value) for name, value in checks.items()}
    payload = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "rows": {
            "strategies": len(summary), "account_paths": len(accounts),
            "account_trade_rows": len(account_trades),
            "distinct_trades": len(distinct), "signals": len(signals),
        },
        "breakdown": {"session": session, "direction": direction,
                      "exit_reason": exit_reason},
    }
    (output / "audit.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8"
    )
    if payload["status"] != "PASS":
        failed = [name for name, passed in checks.items() if not passed]
        raise AssertionError("Audit failed: " + ", ".join(failed))
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = audit(args.output)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
