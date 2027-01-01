"""Replay the frozen MNQ precision frontier over 100 staggered 25K accounts.

Offline research only.  This runner reads the exact canonical -04 artifact,
does not rebuild signals, and cannot connect to a broker or request data.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd

from experiments.mnq_precision_frontier_accounts import (
    ACTIVE_END,
    ACTIVE_START,
    EXPECTED_ACCOUNTS,
    FOLLOWUP_SESSIONS,
    POLICIES,
    audit_account_results,
    build_active_windows,
    prepare_canonical_trades,
    run_account_scenarios,
    summarize_accounts,
    summarize_start_cohorts,
)


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT / "outputs" / "mnq-precision-frontier-20261021-04"
DEFAULT_OUTPUT = PROJECT / "outputs" / "mnq-precision-frontier-accounts-20261021-01"
PROTOCOL = "mnq-precision-frontier-100-accounts-active-v1"
EXPECTED_ACTIVE_DATES = 151
EXPECTED_TRADE_COUNTS = {"walk_forward_test": 354, "partial_monitor": 21}
CANONICAL_HASHES = {
    "walk_forward_trades.csv": "92fa75a38baca8afa7a6088a460146d9ea75095295f456a36d8f683f0dc5aed1",
    "common_eligible_dates.csv": "58d78158db5cc594705b6e7ffa837fb95bf60070803ac001eb6fd52f02a14c25",
    "monthly_plans.csv": "550354f7f0a0210343242737028842a29ea4ff02ff87e79f4f07558f3e74443c",
    "audit.json": "211d4e9ff1468c909659af1a2887579e5dba80b5be7219bdd818e30ccfe43aff",
    "results.json": "f30819adce6cf8e9e435e8085995fa104ccb22c745dfe45a24407c766fdf855d",
}


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [clean(item) for item in value]
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def verify_source_artifact(
    input_dir: Path,
    *,
    expected_hashes: dict[str, str] = CANONICAL_HASHES,
) -> tuple[dict, dict[str, str]]:
    """Pin the account replay to the exact audited canonical artifact."""
    input_dir = Path(input_dir).resolve()
    actual = {}
    for name, expected in expected_hashes.items():
        path = input_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"canonical input is missing {path}")
        actual[name] = sha256(path)
        if actual[name].lower() != expected.lower():
            raise ValueError(f"canonical hash mismatch for {name}")
    audit = json.loads((input_dir / "audit.json").read_text(encoding="utf-8"))
    if audit.get("status") != "PASS" or audit.get("passed") != audit.get("total"):
        raise ValueError("canonical precision-frontier audit is not a complete PASS")
    return audit, actual


def protocol_metadata(input_dir: Path, input_hashes: dict[str, str]) -> dict:
    return {
        "protocol": PROTOCOL,
        "source_artifact": str(Path(input_dir).resolve()),
        "source_hashes": input_hashes,
        "period": {
            "active_start": ACTIVE_START,
            "active_end": ACTIVE_END,
            "eligible_sessions": EXPECTED_ACTIVE_DATES,
            "walk_forward_test": "2026-03 through 2026-09",
            "partial_monitor": "2026-10-01 through 2026-10-13",
        },
        "windows": {
            "method": "every possible consecutive equal-length window",
            "accounts": EXPECTED_ACCOUNTS,
            "eligible_sessions_per_account": FOLLOWUP_SESSIONS,
            "overlap": True,
            "independent_trials": False,
        },
        "account": {
            "starting_balance": 25_000.0,
            "initial_floor": 24_000.0,
            "trailing_distance": 1_000.0,
            "floor_update": "highest completed New York session closed balance",
            "floor_cap": 25_100.0,
            "pass_target": 26_250.0,
            "terminal_check": "closed balance after each completed trade",
            "unrealized_breach_changes_outcome": False,
        },
        "policies": {
            "fixed_1": "one MNQ contract control",
            "cushion_max_5": (
                "1/2/3/4/5 MNQ when active closed-equity floor cushion is "
                "below $250 / at least $250 / $500 / $750 / $1,000"
            ),
        },
        "costs": {
            "canonical_round_trip_per_contract": 2.0,
            "scaling": "canonical one-contract net and costs multiplied linearly by quantity",
        },
        "strategy_changes": False,
        "signal_reselection": False,
        "account_safeguards": False,
        "daily_stop": False,
        "news_filter_added": False,
        "broker_connection": False,
    }


def _money(value) -> str:
    return "—" if value is None or pd.isna(value) else f"${float(value):,.2f}"


def _number(value, digits=1) -> str:
    return "—" if value is None or pd.isna(value) else f"{float(value):,.{digits}f}"


def write_markdown(
    output: Path,
    summary: pd.DataFrame,
    cohorts: pd.DataFrame,
    metadata: dict,
    audit: dict,
) -> None:
    lines = [
        "# MNQ Precision Frontier — 100 staggered accounts", "",
        "This is an account-path replay of the exact audited `mnq-precision-frontier-20261021-04` trade stream. "
        "It does not rebuild or retune the strategy.", "",
        "## Performance board", "",
        "| Sizing | Passed | Breached | Unfinished | Pass rate | Breach rate | Median P/L | Median closed DD | Worst closed DD | Median sessions to pass |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples(index=False):
        label = "Cushion scaled, maximum 5" if row.policy == "cushion_max_5" else "Fixed 1 control"
        lines.append(
            f"| {label} | {row.passes} | {row.breaches} | {row.unfinished} | "
            f"{row.pass_rate_pct:.1f}% | {row.breach_rate_pct:.1f}% | "
            f"{_money(row.median_net_pnl)} | {_money(row.median_closed_drawdown)} | "
            f"{_money(row.worst_closed_drawdown)} | {_number(row.median_sessions_to_pass)} |"
        )
    lines += [
        "", "## Position-size and path diagnostics", "",
        "| Sizing | Trades at 1 | At 2 | At 3 | At 4 | At 5 | Worst marked DD | Lowest marked floor cushion | Intratrade floor crosses* |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples(index=False):
        label = "Max 5" if row.policy == "cushion_max_5" else "Fixed 1"
        lines.append(
            f"| {label} | {row.trades_at_1} | {row.trades_at_2} | {row.trades_at_3} | "
            f"{row.trades_at_4} | {row.trades_at_5} | {_money(row.worst_marked_drawdown)} | "
            f"{_money(row.minimum_marked_floor_cushion)} | {row.accounts_with_intratrade_floor_cross} |"
        )
    lines += [
        "", "*Intratrade marked paths are a separate diagnostic. They do not change pass/breach outcomes in this closed-equity EOD overlay.*",
        "", "## Maximum-five outcomes by start month", "",
        "| Start month | Accounts | Passed | Breached | Unfinished | Pass rate | Median P/L | Median closed DD |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    selected = cohorts.loc[cohorts.policy.eq("cushion_max_5")]
    for row in selected.itertuples(index=False):
        lines.append(
            f"| {row.start_month} | {row.accounts} | {row.passes} | {row.breaches} | "
            f"{row.unfinished} | {row.pass_rate_pct:.1f}% | {_money(row.median_net_pnl)} | "
            f"{_money(row.median_closed_drawdown)} |"
        )
    lines += [
        "", "## Rules and interpretation", "",
        f"- The {EXPECTED_ACCOUNTS} starts are every possible {FOLLOWUP_SESSIONS}-eligible-session window from "
        f"{ACTIVE_START} through {ACTIVE_END}. The windows overlap and are not independent pass probabilities.",
        "- March through September uses the canonical monthly walk-forward stream. October 1–13 is the already-viewed partial monitor and is included because the requested active period runs through the cached endpoint.",
        "- A fresh account has a $1,000 active cushion and therefore starts at five MNQ contracts in the maximum-five policy. It de-scales to four, three, two, and one as cushion falls below $1,000, $750, $500, and $250.",
        "- The floor trails only from completed New York session balances. The reused overlay checks pass or breach after each closed trade and does not terminate on an unrealized intratrade mark.",
        "- The fixed-one control uses identical trades and windows. The only difference is account quantity.",
        "- This entire period has already been viewed and the source strategy was built from 2026 research. The result measures historical path sensitivity, not an independent probability or live authorization.",
        "", "## Verification", "",
        f"- Output audit: **{audit['status']}** ({audit['passed']}/{audit['total']} checks).",
        "- The canonical inputs are pinned by SHA-256 and the source artifact audit must be a complete PASS before the replay runs.",
        "- No data download, broker connection, or order placement occurs.",
    ]
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_html(output: Path, summary: pd.DataFrame, cohorts: pd.DataFrame) -> None:
    rows = []
    for row in summary.itertuples(index=False):
        label = "Cushion scaled, maximum 5" if row.policy == "cushion_max_5" else "Fixed 1 control"
        rows.append(
            "<tr>" + "".join([
                f"<td>{html.escape(label)}</td>",
                f"<td>{row.passes}</td>", f"<td>{row.breaches}</td>",
                f"<td>{row.unfinished}</td>", f"<td>{row.pass_rate_pct:.1f}%</td>",
                f"<td>{row.breach_rate_pct:.1f}%</td>",
                f"<td>{html.escape(_money(row.median_net_pnl))}</td>",
                f"<td>{html.escape(_money(row.median_closed_drawdown))}</td>",
                f"<td>{html.escape(_money(row.worst_closed_drawdown))}</td>",
            ]) + "</tr>"
        )
    cohort_rows = []
    for row in cohorts.loc[cohorts.policy.eq("cushion_max_5")].itertuples(index=False):
        cohort_rows.append(
            f"<tr><td>{html.escape(row.start_month)}</td><td>{row.accounts}</td>"
            f"<td>{row.passes}</td><td>{row.breaches}</td><td>{row.unfinished}</td>"
            f"<td>{row.pass_rate_pct:.1f}%</td></tr>"
        )
    page = f"""<!doctype html><html lang='en'><meta charset='utf-8'>
<title>MNQ Precision Frontier — 100 accounts</title>
<style>body{{font:15px/1.5 system-ui;background:#f4f7fa;color:#18324a;margin:32px}}main{{max-width:1200px;margin:auto}}table{{border-collapse:collapse;background:white;width:100%}}th,td{{padding:9px;border:1px solid #d7e0e8;text-align:right}}th:first-child,td:first-child{{text-align:left}}th{{background:#e9f0f6}}.note{{background:#fff5d9;border:1px solid #dec980;padding:14px}}a{{color:#175f9c}}</style>
<main><h1>MNQ Precision Frontier — 100 staggered accounts</h1>
<p class='note'>Every path covers 52 eligible sessions. The 100 starts overlap; they are historical sensitivity tests, not independent probabilities.</p>
<table><tr><th>Sizing</th><th>Passed</th><th>Breached</th><th>Unfinished</th><th>Pass rate</th><th>Breach rate</th><th>Median P/L</th><th>Median closed DD</th><th>Worst closed DD</th></tr>{''.join(rows)}</table>
<h2>Maximum-five outcomes by start month</h2><table><tr><th>Start month</th><th>Accounts</th><th>Passed</th><th>Breached</th><th>Unfinished</th><th>Pass rate</th></tr>{''.join(cohort_rows)}</table>
<p><a href='RESULTS.md'>Full report</a> · <a href='accounts.csv'>Account paths</a> · <a href='summary.csv'>Summary CSV</a> · <a href='audit.json'>Audit</a></p>
</main></html>"""
    (output / "dashboard.html").write_text(page, encoding="utf-8")


def run(input_dir: Path, output: Path) -> Path:
    input_dir, output = Path(input_dir).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"use a new output folder: {output}")
    started = time.perf_counter()
    source_audit, input_hashes = verify_source_artifact(input_dir)
    raw_trades = pd.read_csv(input_dir / "walk_forward_trades.csv")
    trades = prepare_canonical_trades(raw_trades)
    counts = trades.evaluation_kind.value_counts().to_dict()
    if counts != EXPECTED_TRADE_COUNTS:
        raise ValueError(f"canonical trade inventory changed: {counts}")
    eligible = pd.read_csv(input_dir / "common_eligible_dates.csv")
    windows = build_active_windows(eligible)
    active_dates = sorted({date for values in windows.eligible_dates for date in values})
    if len(active_dates) != EXPECTED_ACTIVE_DATES:
        raise ValueError(f"expected {EXPECTED_ACTIVE_DATES} active dates, found {len(active_dates)}")
    if len(windows) != EXPECTED_ACCOUNTS:
        raise ValueError(f"expected {EXPECTED_ACCOUNTS} windows, found {len(windows)}")
    if active_dates[0] != ACTIVE_START or active_dates[-1] != ACTIVE_END:
        raise ValueError("active date endpoints changed")
    print(
        f"Replaying {len(trades)} frozen trades over {len(windows)} "
        f"x {FOLLOWUP_SESSIONS}-session windows; no signal rebuild or broker connection",
        flush=True,
    )
    accounts, account_trades, ledgers = run_account_scenarios(trades, windows)
    summary = summarize_accounts(accounts, account_trades)
    cohorts = summarize_start_cohorts(accounts)
    provenance = {
        "canonical_hashes_match": True,
        "canonical_source_audit_pass": source_audit.get("status") == "PASS",
        "canonical_trade_counts_match": counts == EXPECTED_TRADE_COUNTS,
        "active_date_inventory_match": len(active_dates) == EXPECTED_ACTIVE_DATES,
    }
    audit = audit_account_results(
        trades, windows, accounts, account_trades, ledgers, summary,
        provenance_checks=provenance,
    )
    if audit["status"] != "PASS":
        raise RuntimeError(f"account replay audit failed: {audit['failed']}")

    output.mkdir(parents=True)
    source_dir = output / "source"
    source_dir.mkdir()
    accounts.to_csv(output / "accounts.csv", index=False)
    account_trades.to_csv(output / "account_trades.csv", index=False)
    ledgers.to_csv(output / "account_ledger.csv", index=False)
    export_windows = windows.copy()
    export_windows["eligible_dates"] = export_windows.eligible_dates.map(";".join)
    export_windows.to_csv(output / "start_windows.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    cohorts.to_csv(output / "start_month_summary.csv", index=False)
    (output / "audit.json").write_text(
        json.dumps(clean(audit), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (output / "input_hashes.json").write_text(
        json.dumps(input_hashes, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    metadata = protocol_metadata(input_dir, input_hashes)
    metadata["runtime_seconds"] = time.perf_counter() - started
    result = {
        "metadata": metadata,
        "summary": summary.to_dict("records"),
        "start_month_summary": cohorts.to_dict("records"),
        "audit": audit,
    }
    (output / "results.json").write_text(
        json.dumps(clean(result), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    write_markdown(output, summary, cohorts, metadata, audit)
    write_html(output, summary, cohorts)

    source_names = [
        "mnq_eod_account_overlay.py",
        "mnq_precision_frontier_accounts.py",
        "run_mnq_precision_frontier_accounts.py",
        "test_mnq_eod_account_overlay.py",
        "test_mnq_precision_frontier_accounts_independent.py",
    ]
    source_hashes = {}
    for name in source_names:
        source = PROJECT / "experiments" / name
        if source.is_file():
            shutil.copy2(source, source_dir / name)
            source_hashes[name] = sha256(source)
    (output / "source_hashes.json").write_text(
        json.dumps(source_hashes, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print("\nPerformance board", flush=True)
    for row in summary.itertuples(index=False):
        print(
            f"{row.policy}: pass {row.passes}/{row.accounts}; breach "
            f"{row.breaches}/{row.accounts}; unfinished {row.unfinished}; "
            f"median P/L ${row.median_net_pnl:,.2f}",
            flush=True,
        )
    print(f"AUDIT {audit['status']} {audit['passed']}/{audit['total']}", flush=True)
    print(f"REPORT {output / 'RESULTS.md'}", flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.input, args.output)


if __name__ == "__main__":
    main()

