"""Independent reconciliation checks for trend-day pullback research output."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import pandas as pd


MODELS = {"fixed_30_point", "fixed_3r", "trail_5m_structure"}


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _eod_drawdown(frame: pd.DataFrame) -> float:
    if frame.empty:
        return 0.0
    daily = frame.groupby("ny_session", sort=True).net_dollars.sum()
    equity = 25_000.0 + daily.cumsum()
    peak = equity.cummax().clip(lower=25_000.0)
    return float((peak - equity).max())


def audit(output: Path) -> dict:
    output = output.resolve()
    payload = json.loads((output / "results.json").read_text(encoding="utf-8"))
    filtered = pd.read_csv(output / "signals_filtered.csv")
    control = pd.read_csv(output / "signals_control.csv")
    summary = pd.read_csv(output / "full_summary.csv")
    folds = pd.read_csv(output / "walk_forward.csv")
    wf = pd.read_csv(output / "walk_forward_trades.csv")
    monthly = pd.read_csv(output / "monthly.csv")
    coverage = pd.read_csv(output / "coverage.csv")
    checks: dict[str, bool] = {}

    metadata = payload["metadata"]
    checks["one_contract_no_account_safeguards"] = (
        metadata["position"] == "one MGC contract"
        and metadata["account_safeguards"] is None
    )
    checks["frozen_exit_set"] = set(metadata["exit_models"]) == MODELS
    fill = pd.to_datetime(filtered.prospective_fill_time, utc=True)
    source = pd.to_datetime(filtered.source_available_at, utc=True)
    checks["filtered_signals_causal_unique_and_chop_qualified"] = (
        len(filtered) > 0 and bool((source <= fill).all())
        and fill.is_unique and fill.is_monotonic_increasing
        and bool(filtered.chop_pass.astype(bool).all())
        and filtered.groupby(["session", "session_date"]).size().max() <= 1
    )
    checks["control_is_diagnostic_superset_in_count"] = len(control) >= len(filtered)
    eligible_dates = set(coverage.loc[coverage.eligible.astype(bool), "date"].astype(str))
    filtered_dates = fill.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    checks["coverage_flags_reconcile"] = bool(
        filtered.coverage_eligible.astype(bool).eq(filtered_dates.isin(eligible_dates)).all()
    )

    full_ok = set(summary.exit_model) == MODELS and set(summary.variant) == {"filtered", "control"}
    for row in summary.itertuples():
        trades = pd.read_csv(output / "trades" / f"{row.variant}_{row.exit_model}.csv")
        full_ok &= len(trades) == int(row.trades)
        if trades.empty:
            continue
        full_ok &= bool(trades.quantity.eq(1).all())
        full_ok &= bool(trades.exit_model.eq(row.exit_model).all())
        full_ok &= bool(
            (trades.commission_dollars - 2.0).abs().le(1e-8).all()
            and (trades.slippage_dollars - 2.0).abs().le(1e-6).all()
            and (trades.gross_dollars - trades.commission_dollars - trades.net_dollars).abs().le(1e-6).all()
        )
        full_ok &= math.isclose(float(trades.net_dollars.sum()), float(row.net_pnl), abs_tol=1e-6)
        full_ok &= math.isclose(_eod_drawdown(trades), float(row.eod_drawdown), abs_tol=1e-6)
        full_ok &= bool(trades.groupby("ny_session").size().le(2).all())
        entry_dates = pd.to_datetime(trades.entry_time, utc=True).dt.tz_convert(
            "America/New_York"
        ).dt.strftime("%Y-%m-%d")
        full_ok &= bool(entry_dates.isin(eligible_dates).all())
        if row.exit_model == "fixed_30_point":
            full_ok &= bool(
                ((trades.target - trades.entry_price) * trades.side - 30.0).abs().le(1e-6).all()
            )
        elif row.exit_model == "fixed_3r":
            full_ok &= bool(
                (((trades.target - trades.entry_price) * trades.side)
                 - 3 * trades.initial_r_points).abs().le(1e-6).all()
            )
        else:
            full_ok &= set(trades.exit_reason).issubset({"stop", "trailing_stop", "session_cutoff"})
    checks["full_trade_files_reconcile"] = full_ok

    fold_ok = len(folds) == 3 and set(folds.test_year) == {2024, 2025, 2026}
    for row in folds.itertuples():
        fold_ok &= row.selected_exit_model in MODELS
        fold_ok &= pd.Timestamp(row.train_end, tz="UTC") <= pd.Timestamp(row.test_start, tz="UTC")
        trades = wf.loc[wf.walk_forward_test_year.eq(row.test_year)]
        fold_ok &= len(trades) == int(row.test_trades)
        if len(trades):
            fold_ok &= bool(trades.selected_exit_model.eq(row.selected_exit_model).all())
            fold_ok &= bool(pd.to_datetime(trades.entry_time, utc=True).dt.year.eq(row.test_year).all())
    checks["walk_forward_folds_reconcile"] = fold_ok

    validation = wf.loc[wf.period_role.eq("chronological_validation")]
    checks["2026_excluded_from_verdict"] = (
        validation.empty
        or bool(pd.to_datetime(validation.entry_time, utc=True).dt.year.le(2025).all())
    )
    stated = payload["validation"]
    checks["validation_and_eod_drawdown_reconcile"] = (
        len(validation) == int(stated["trades"])
        and math.isclose(float(validation.net_dollars.sum()), float(stated["net_pnl"]), abs_tol=1e-6)
        and math.isclose(_eod_drawdown(validation), float(stated["eod_drawdown"]), abs_tol=1e-6)
    )
    checks["monthly_reconciles"] = (
        int(monthly.trades.sum()) == len(wf)
        and math.isclose(float(monthly.net_pnl.sum()), float(wf.net_dollars.sum()), abs_tol=1e-6)
    )
    verdict = payload["verdict"]
    expected = all([
        verdict["sample_sufficient"], verdict["both_years_positive"],
        verdict["pf_threshold_met"], verdict["positive_after_costs"],
    ])
    checks["verdict_recomputes"] = verdict["verdict"] == (
        "preliminary edge found" if expected else "edge not established"
    )
    hashes = json.loads((output / "source_hashes.json").read_text(encoding="utf-8"))
    checks["source_hashes_match"] = all(
        (output / "source" / name).is_file()
        and _digest(output / "source" / name) == digest
        for name, digest in hashes.items()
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

