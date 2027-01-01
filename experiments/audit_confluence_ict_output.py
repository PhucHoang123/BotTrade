"""Audit the ICT-confirmed confluence exports and performance breakdowns."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd


def _metrics(group: pd.DataFrame) -> dict:
    net = pd.to_numeric(group.net_dollars, errors="raise")
    wins, losses = net[net > 0], net[net < 0]
    quantity = pd.to_numeric(group.quantity, errors="raise")
    return {
        "trades": len(group), "wins": int(net.gt(0).sum()),
        "win_rate": 100 * float(net.gt(0).mean()) if len(group) else None,
        "net_pnl": float(net.sum()),
        "profit_factor": float(wins.sum() / -losses.sum()) if len(losses) else None,
        "average_trade": float(net.mean()) if len(group) else None,
        "average_quantity": float(quantity.mean()) if len(group) else None,
    }


def _groups(frame: pd.DataFrame, column: str) -> dict:
    return {
        str(name): _metrics(group)
        for name, group in frame.groupby(column, sort=True, dropna=False)
    }


def _entry_sessions(frame: pd.DataFrame) -> pd.Series:
    entry = pd.to_datetime(frame.entry_time, utc=True)
    london = entry.dt.tz_convert("Europe/London")
    london_mask = (london.dt.hour >= 8) & (london.dt.hour < 11)
    return pd.Series(
        ["London" if value else "New York" for value in london_mask],
        index=frame.index,
    )


def _booleans(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().eq("true")


def audit(output: Path) -> dict:
    output = output.resolve()
    summary = pd.read_csv(output / "summary.csv")
    accounts = pd.read_csv(output / "accounts.csv")
    account_trades = pd.read_csv(output / "account_trades.csv")
    continuous_row = pd.read_csv(output / "continuous_account.csv")
    continuous = pd.read_csv(output / "trades" / "KL_ICT-continuous-account.csv")
    baseline = pd.read_csv(output / "trades" / "KL_ICT-one-contract-baseline.csv")
    signals = pd.read_csv(output / "signals" / "KL_ICT.csv")

    confirmation_columns = [
        "fvg_5m_confirmed", "fvg_15m_confirmed", "ifvg_5m_confirmed",
        "ifvg_15m_confirmed", "order_block_confirmed",
    ]
    signal_confirmation_total = sum(
        _booleans(signals[column]).astype(int) for column in confirmation_columns
    )

    account_quantity = pd.to_numeric(account_trades.quantity, errors="raise")
    account_desired = pd.to_numeric(account_trades.desired_contracts, errors="raise")
    account_cap = pd.to_numeric(
        account_trades.cushion_contract_cap_at_entry, errors="raise"
    )
    all_entry = pd.concat(
        [account_trades[["entry_time"]], continuous[["entry_time"]]],
        ignore_index=True,
    )
    entry_time = pd.to_datetime(all_entry.entry_time, utc=True)
    london = entry_time.dt.tz_convert("Europe/London")
    ny = entry_time.dt.tz_convert("America/New_York")
    in_session = (
        ((london.dt.hour >= 8) & (london.dt.hour < 11))
        | ((ny.dt.hour >= 7) & (ny.dt.hour < 14))
    )
    checks = {
        "one_strategy": len(summary) == 1 and summary.strategy.iloc[0] == "KL_ICT",
        "one_hundred_paths": len(accounts) == 100,
        "outcomes_complete": int(summary.passes.iloc[0] + summary.breaches.iloc[0]
                                 + summary.unfinished.iloc[0]) == 100,
        "signals_request_one_to_five": pd.to_numeric(
            signals.desired_contracts, errors="raise"
        ).between(1, 5).all(),
        "signals_require_hourly_trend": _booleans(
            signals.hourly_trend_confirmed
        ).all(),
        "signals_require_ict_zone": signal_confirmation_total.ge(1).all(),
        "ict_count_reconciles": signal_confirmation_total.eq(
            pd.to_numeric(signals.ict_confirmation_count, errors="raise")
        ).all(),
        "all_requested_ict_types_participate": all(
            _booleans(signals[column]).any() for column in confirmation_columns
        ),
        "filled_quantities_one_to_five": account_quantity.between(1, 5).all(),
        "actual_never_exceeds_desired": account_quantity.le(account_desired).all(),
        "actual_never_exceeds_cushion_cap": account_quantity.le(account_cap).all(),
        "filled_trades_have_ict_evidence": pd.to_numeric(
            account_trades.ict_confirmation_count, errors="raise"
        ).ge(1).all(),
        "targets_are_three_r": (
            pd.to_numeric(account_trades.target_r, errors="raise").eq(3).all()
            and pd.to_numeric(continuous.target_r, errors="raise").eq(3).all()
        ),
        "no_risk_suppression": int(accounts.skipped_risk.sum()) == 0,
        "no_protective_halts": not accounts.permanent_stop.astype(bool).any(),
        "continuous_row_present": len(continuous_row) == 1,
        "all_entries_in_requested_sessions": in_session.all(),
        "finite_trade_values": account_trades[
            ["entry_price", "exit_price", "net_dollars"]
        ].apply(pd.to_numeric, errors="coerce").map(math.isfinite).all().all(),
    }
    checks = {name: bool(value) for name, value in checks.items()}

    baseline = baseline.copy()
    baseline["entry_session"] = _entry_sessions(baseline)
    continuous = continuous.copy()
    continuous["entry_session"] = _entry_sessions(continuous)
    payload = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "rows": {
            "signals": len(signals), "baseline_trades": len(baseline),
            "continuous_trades": len(continuous), "account_paths": len(accounts),
            "account_trade_rows": len(account_trades),
        },
        "signal_desired_quantity_counts": {
            str(int(key)): int(value) for key, value in
            pd.to_numeric(signals.desired_contracts).value_counts().sort_index().items()
        },
        "account_filled_quantity_counts": {
            str(int(key)): int(value) for key, value in
            account_quantity.value_counts().sort_index().items()
        },
        "baseline_breakdown": {
            "session": _groups(baseline, "entry_session"),
            "direction": _groups(baseline, "direction"),
            "pattern": _groups(baseline, "entry_pattern"),
            "level": _groups(baseline, "level_type"),
            "ict_combination": _groups(baseline, "ict_confirmations"),
            "ict_type": {
                column.removesuffix("_confirmed"): _metrics(
                    baseline.loc[_booleans(baseline[column])]
                ) for column in confirmation_columns
            },
        },
        "continuous_breakdown": {
            "session": _groups(continuous, "entry_session"),
            "direction": _groups(continuous, "direction"),
            "pattern": _groups(continuous, "entry_pattern"),
            "level": _groups(continuous, "level_type"),
            "ict_combination": _groups(continuous, "ict_confirmations"),
            "quantity": _groups(continuous.assign(quantity_group=continuous.quantity),
                                "quantity_group"),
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
