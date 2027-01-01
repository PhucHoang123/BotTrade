"""Audit the first-to-last half-hour MGC experiment exports."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd


def audit(output: Path) -> dict:
    output = output.resolve()
    signals = pd.read_csv(output / "signals.csv")
    trades = pd.read_csv(output / "research_trades.csv")
    account_trades = pd.read_csv(output / "account_trades.csv")
    account = pd.read_csv(output / "account.csv")
    monthly = pd.read_csv(output / "monthly.csv")
    results = json.loads((output / "results.json").read_text(encoding="utf-8"))

    signal_fill = pd.to_datetime(signals.prospective_fill_time, utc=True)
    signal_source = pd.to_datetime(signals.source_available_at, utc=True)
    entry = pd.to_datetime(trades.entry_time, utc=True)
    london_entry = entry.dt.tz_convert("Europe/London")
    ny_entry = entry.dt.tz_convert("America/New_York")
    london_rows = trades.momentum_session.eq("London")
    ny_rows = trades.momentum_session.eq("New York")
    expected_london = (london_entry.dt.hour.eq(10) & london_entry.dt.minute.eq(30))
    expected_ny = (ny_entry.dt.hour.eq(13) & ny_entry.dt.minute.eq(30))

    account_prefix = trades.entry_time.iloc[:len(account_trades)].reset_index(drop=True)
    account_actual = account_trades.entry_time.reset_index(drop=True)
    monthly_trades = int(pd.to_numeric(monthly.trades, errors="raise").sum())
    monthly_net = float(pd.to_numeric(monthly.net_pnl, errors="raise").sum())
    research_net = float(pd.to_numeric(trades.net_dollars, errors="raise").sum())
    finite = trades[["entry_price", "exit_price", "net_dollars"]].apply(
        pd.to_numeric, errors="coerce"
    ).map(math.isfinite).all().all()

    per_day = pd.Series(
        entry.dt.tz_convert("America/New_York").dt.date
    ).value_counts()
    checks = {
        "strategy_id": set(signals.strategy_id) == {"MGC_FLHM"},
        "source_known_before_fill": signal_source.lt(signal_fill).all(),
        "one_contract_research": pd.to_numeric(trades.quantity).eq(1).all(),
        "one_contract_account": pd.to_numeric(account_trades.quantity).eq(1).all(),
        "london_entries_at_final_half_hour": expected_london.loc[london_rows].all(),
        "ny_entries_at_final_half_hour": expected_ny.loc[ny_rows].all(),
        "only_requested_sessions": (london_rows | ny_rows).all(),
        "maximum_two_trades_per_day": bool(per_day.le(2).all()),
        "research_exits_at_deadline": set(trades.exit_reason).issubset(
            {"time_stop", "session_cutoff"}
        ),
        "thirty_minute_holding_period": pd.to_numeric(
            trades.elapsed_minutes, errors="raise"
        ).eq(30).all(),
        "monthly_trades_reconcile": monthly_trades == len(trades),
        "monthly_pnl_reconciles": abs(monthly_net - research_net) < 1e-8,
        "continuous_monthly_equity": abs(
            float(monthly.end_equity.iloc[-1]) - (25_000 + research_net)
        ) < 1e-8,
        "account_is_research_prefix": account_prefix.equals(account_actual),
        "one_account_row": len(account) == 1,
        "valid_account_outcome": account.outcome.iloc[0] in {
            "passed", "breached", "unfinished"
        },
        "commission_cost_reconciles": abs(
            pd.to_numeric(trades.commission_dollars).sum() - 2 * len(trades)
        ) < 1e-8,
        "slippage_cost_reconciles": abs(
            pd.to_numeric(trades.slippage_dollars).sum() - 2 * len(trades)
        ) < 1e-8,
        "finite_trade_values": bool(finite),
        "paper_source_recorded": results["metadata"]["source_paper"]
            == "https://doi.org/10.1002/fut.22084",
    }
    checks = {key: bool(value) for key, value in checks.items()}
    payload = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "rows": {
            "signals": len(signals), "research_trades": len(trades),
            "account_trades": len(account_trades), "months": len(monthly),
        },
        "session_counts": {
            str(key): int(value) for key, value in
            trades.momentum_session.value_counts().items()
        },
        "direction_counts": {
            str(key): int(value) for key, value in
            trades.direction.value_counts().items()
        },
    }
    (output / "audit.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8"
    )
    if payload["status"] != "PASS":
        failed = [name for name, value in checks.items() if not value]
        raise AssertionError("Audit failed: " + ", ".join(failed))
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.output), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
