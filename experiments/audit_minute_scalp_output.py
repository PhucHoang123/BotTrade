"""Independent consistency checks for a minute-scalp suite output folder."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import pandas as pd


EXPECTED = {
    "VWAP_EMA_PULLBACK", "VWAP_EXHAUSTION", "SWEEP_RECLAIM",
    "MOMENTUM_BREAKOUT",
}


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(output: Path) -> dict:
    output = output.resolve()
    payload = json.loads((output / "results.json").read_text(encoding="utf-8"))
    board = pd.read_csv(output / "leaderboard.csv")
    monthly = pd.read_csv(output / "monthly.csv")
    checks: dict[str, bool] = {}
    checks["four_expected_strategies"] = set(board.strategy_id) == EXPECTED
    checks["ten_month_rows_each"] = (
        len(monthly) == 10 * len(EXPECTED)
        and monthly.groupby("strategy_id").size().eq(10).all()
    )
    checks["research_finished_without_data_error"] = all(
        value["research_status"] == "completed" and value["research_error"] is None
        for value in payload["strategies"].values()
    )

    session_ok = causal_ok = one_contract = costs_ok = deadline_ok = True
    reconciliation_ok = account_ok = true_scalps = True
    for strategy_id in EXPECTED:
        folder = output / strategy_id.lower()
        signals = pd.read_csv(folder / "signals.csv")
        trades = pd.read_csv(folder / "research_trades.csv")
        account = pd.read_csv(folder / "account.csv").iloc[0]
        account_trades = pd.read_csv(folder / "account_trades.csv")

        if len(signals):
            fill = pd.to_datetime(signals.prospective_fill_time, utc=True)
            source = pd.to_datetime(signals.source_available_at, utc=True)
            causal_ok &= bool((source <= fill).all())
            in_window = []
            for stamp in fill:
                london = stamp.tz_convert("Europe/London")
                new_york = stamp.tz_convert("America/New_York")
                london_clock = london.hour * 60 + london.minute
                ny_clock = new_york.hour * 60 + new_york.minute
                in_window.append(
                    (london.dayofweek < 5 and 480 <= london_clock < 660)
                    or (new_york.dayofweek < 5 and 420 <= ny_clock < 840)
                )
            session_ok &= all(in_window)

        if len(trades):
            one_contract &= bool(trades.quantity.eq(1).all())
            costs_ok &= bool(
                (trades.commission_dollars - 2.0).abs().le(1e-8).all()
                and (trades.slippage_dollars - 2.0).abs().le(1e-6).all()
                and (
                    trades.gross_dollars - trades.commission_dollars
                    - trades.net_dollars
                ).abs().le(1e-6).all()
            )
            deadline_ok &= bool(
                trades.elapsed_minutes.le(
                    20 if strategy_id in {"VWAP_EMA_PULLBACK", "MOMENTUM_BREAKOUT"}
                    else 15
                ).all()
            )
            true_scalps &= bool(trades.elapsed_minutes.le(20).all())
        row = board.loc[board.strategy_id.eq(strategy_id)].iloc[0]
        month_rows = monthly.loc[monthly.strategy_id.eq(strategy_id)]
        reconciliation_ok &= math.isclose(
            float(month_rows.net_pnl.sum()), float(row.net_pnl), abs_tol=1e-6
        )
        reconciliation_ok &= int(month_rows.trades.sum()) == int(row.trades)
        account_ok &= str(account.outcome) in {"passed", "breached", "unfinished"}
        account_ok &= int(account.trades) == len(account_trades)
        if len(account_trades):
            account_ok &= bool(account_trades.quantity.eq(1).all())

    checks["signals_are_causal"] = causal_ok
    checks["signals_only_london_or_new_york"] = session_ok
    checks["research_uses_one_contract"] = one_contract
    checks["round_trip_costs_reconcile"] = costs_ok
    checks["exits_respect_time_deadline"] = deadline_ok
    checks["all_positions_are_twenty_minutes_or_less"] = true_scalps
    checks["monthly_reconciles_to_leaderboard"] = reconciliation_ok
    checks["one_account_outputs_reconcile"] = account_ok

    expected_hashes = json.loads(
        (output / "source_hashes.json").read_text(encoding="utf-8")
    )
    checks["source_snapshot_hashes_match"] = all(
        (output / "source" / name).is_file()
        and _hash(output / "source" / name) == digest
        for name, digest in expected_hashes.items()
    )
    checks = {name: bool(value) for name, value in checks.items()}
    result = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "passed": sum(checks.values()), "total": len(checks),
    }
    (output / "audit.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = audit(args.output)
    print(json.dumps(result, indent=2))
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
