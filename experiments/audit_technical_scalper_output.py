"""Audit a frequent technical-scalper result folder."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import pandas as pd


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(output: Path) -> dict:
    output = output.resolve()
    payload = json.loads((output / "results.json").read_text(encoding="utf-8"))
    signals = pd.read_csv(output / "signals.csv")
    trades = pd.read_csv(output / "trades.csv")
    monthly = pd.read_csv(output / "monthly.csv")

    checks: dict[str, bool] = {}
    checks["one_contract_no_safeguards_or_scaling"] = (
        payload["metadata"]["contracts"] == 1
        and payload["metadata"]["account_safeguards"] is False
        and payload["metadata"]["adaptive_scaling"] is False
        and (trades.empty or trades.quantity.eq(1).all())
    )
    fill = pd.to_datetime(signals.prospective_fill_time, utc=True)
    available = pd.to_datetime(signals.source_available_at, utc=True)
    checks["signals_are_causal_and_unique"] = (
        fill.is_monotonic_increasing and fill.is_unique and bool((available <= fill).all())
    )
    in_window = []
    for stamp in fill:
        london, ny = stamp.tz_convert("Europe/London"), stamp.tz_convert("America/New_York")
        lc, nc = london.hour * 60 + london.minute, ny.hour * 60 + ny.minute
        in_window.append(
            (london.dayofweek < 5 and 480 <= lc < 660)
            or (ny.dayofweek < 5 and 420 <= nc < 840)
        )
    checks["signals_are_inside_london_or_new_york"] = all(in_window)
    checks["true_scalp_holding_period"] = trades.empty or trades.elapsed_minutes.le(12).all()
    checks["costs_reconcile"] = trades.empty or bool(
        trades.commission_dollars.eq(2.0).all()
        and (trades.slippage_dollars - 2.0).abs().le(1e-6).all()
        and (trades.gross_dollars - trades.commission_dollars - trades.net_dollars).abs().le(1e-6).all()
    )
    metrics = payload["performance"]
    checks["trade_metrics_reconcile"] = (
        int(metrics["trades"]) == len(trades)
        and math.isclose(float(metrics["net_pnl"]), float(trades.net_dollars.sum()), abs_tol=1e-6)
    )
    checks["monthly_reconciles"] = (
        len(monthly) == 10
        and int(monthly.trades.sum()) == len(trades)
        and math.isclose(float(monthly.net_pnl.sum()), float(trades.net_dollars.sum()), abs_tol=1e-6)
    )
    hashes = json.loads((output / "source_hashes.json").read_text(encoding="utf-8"))
    checks["source_snapshot_hashes_match"] = all(
        (output / "source" / name).is_file()
        and _digest(output / "source" / name) == digest
        for name, digest in hashes.items()
    )
    checks = {name: bool(value) for name, value in checks.items()}
    result = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "passed": sum(checks.values()), "total": len(checks), "checks": checks,
    }
    (output / "audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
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
