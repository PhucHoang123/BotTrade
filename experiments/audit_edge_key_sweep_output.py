"""Audit causal timing and reconciliation for edge-first walk-forward output."""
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
    fixed = pd.read_csv(output / "fixed_rr_summary.csv")
    folds = pd.read_csv(output / "walk_forward.csv")
    wf = pd.read_csv(output / "walk_forward_trades.csv")
    monthly = pd.read_csv(output / "monthly.csv")
    checks: dict[str, bool] = {}

    checks["only_rr_parameter_selected"] = set(fixed.rr.round(1)) == {1.5, 2.0, 3.0}
    checks["no_account_safeguards"] = (
        payload["metadata"]["account_safeguards"] is None
        and payload["metadata"]["profit_target"] is None
        and payload["metadata"]["position"] == "one MGC contract"
    )
    fill = pd.to_datetime(signals.prospective_fill_time, utc=True)
    source = pd.to_datetime(signals.source_available_at, utc=True)
    checks["signals_causal_and_unique"] = (
        bool((source <= fill).all()) and fill.is_unique and fill.is_monotonic_increasing
    )
    in_window = []
    for stamp in fill:
        london, new_york = stamp.tz_convert("Europe/London"), stamp.tz_convert("America/New_York")
        london_clock = london.hour * 60 + london.minute
        ny_clock = new_york.hour * 60 + new_york.minute
        in_window.append(
            (london.dayofweek < 5 and 480 <= london_clock < 660)
            or (new_york.dayofweek < 5 and 420 <= ny_clock < 840)
        )
    checks["signals_london_or_new_york"] = all(in_window)

    fixed_ok = True
    for rr in (1.5, 2.0, 3.0):
        trades = pd.read_csv(output / "fixed_rr" / f"trades_{rr:.1f}R.csv")
        row = fixed.loc[fixed.rr.round(1).eq(rr)].iloc[0]
        fixed_ok &= len(trades) == int(row.trades)
        if len(trades):
            fixed_ok &= bool(trades.quantity.eq(1).all())
            fixed_ok &= bool(trades.target_r.round(8).eq(rr).all())
            fixed_ok &= bool(trades.elapsed_minutes.le(45).all())
            fixed_ok &= bool(
                (trades.commission_dollars - 2.0).abs().le(1e-8).all()
                and (trades.slippage_dollars - 2.0).abs().le(1e-6).all()
                and (trades.gross_dollars - trades.commission_dollars - trades.net_dollars).abs().le(1e-6).all()
            )
            fixed_ok &= math.isclose(trades.net_dollars.sum(), float(row.net_pnl), abs_tol=1e-6)
    checks["fixed_rr_trades_reconcile"] = fixed_ok

    fold_ok = len(folds) == 3 and set(folds.test_year) == {2024, 2025, 2026}
    for row in folds.itertuples():
        fold_ok &= pd.Timestamp(row.train_end, tz="UTC") <= pd.Timestamp(row.test_start, tz="UTC")
        selected = wf.loc[wf.walk_forward_test_year.eq(row.test_year)]
        fold_ok &= len(selected) == int(row.test_trades)
        if len(selected):
            fold_ok &= bool(selected.selected_rr.round(8).eq(float(row.selected_rr)).all())
            years = pd.to_datetime(selected.entry_time, utc=True).dt.year
            fold_ok &= bool(years.eq(int(row.test_year)).all())
    checks["walk_forward_folds_reconcile"] = fold_ok
    validation = wf.loc[wf.period_role.eq("validation")]
    checks["2026_excluded_from_validation"] = (
        validation.empty or bool(pd.to_datetime(validation.entry_time, utc=True).dt.year.le(2025).all())
    )
    checks["monthly_reconciles"] = (
        int(monthly.trades.sum()) == len(wf)
        and math.isclose(float(monthly.net_pnl.sum()), float(wf.net_dollars.sum()), abs_tol=1e-6)
    )
    validation_metrics = payload["validation"]
    checks["validation_reconciles"] = (
        int(validation_metrics["trades"]) == len(validation)
        and math.isclose(float(validation_metrics["net_pnl"]), float(validation.net_dollars.sum()), abs_tol=1e-6)
    )
    verdict = payload["verdict"]
    expected_edge = all([
        verdict["sample_sufficient"], verdict["both_years_positive"],
        verdict["pf_threshold_met"], verdict["positive_after_costs"],
    ])
    checks["verdict_rule_recomputes"] = (
        verdict["verdict"] == ("preliminary edge found" if expected_edge else "edge not established")
    )
    expected_hashes = json.loads((output / "source_hashes.json").read_text(encoding="utf-8"))
    checks["source_hashes_match"] = all(
        (output / "source" / name).is_file()
        and _digest(output / "source" / name) == digest
        for name, digest in expected_hashes.items()
    )
    checks = {name: bool(value) for name, value in checks.items()}
    result = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks, "passed": sum(checks.values()), "total": len(checks),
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
