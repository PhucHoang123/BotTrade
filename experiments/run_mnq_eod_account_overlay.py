"""Apply the 25K EOD-trailing evaluation account to frozen 2026 MNQ trades."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from experiments.mnq_eod_account_overlay import simulate_account


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT / "outputs" / "mnq-range-rejection-refinement-20261020-01"
DEFAULT_OUTPUT = PROJECT / "outputs" / "mnq-range-rejection-breach-2026-20261020-01"


def run(input_dir: Path, output: Path, max_contracts: int = 1) -> Path:
    input_dir, output = input_dir.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(output)
    source_audit = json.loads(
        (input_dir / "independent_audit.json").read_text(encoding="utf-8")
    )
    if source_audit.get("status") != "PASS":
        raise ValueError("The frozen refinement output did not pass its audit")
    trades = pd.read_csv(
        input_dir / "trades.csv",
        parse_dates=["prospective_fill_time", "position_free_at"],
    )
    years = pd.to_datetime(trades.prospective_fill_time, utc=True).dt.year
    trades_2026 = trades.loc[years.eq(2026)].copy()
    summary, ledger, account_trades = simulate_account(
        trades_2026, max_contracts=max_contracts
    )
    output.mkdir(parents=True)
    ledger.to_csv(output / "account_ledger.csv", index=False)
    account_trades.to_csv(output / "account_trades.csv", index=False)
    payload = {
        "protocol": "mnq-range-rejection-eod-account-v1",
        "source_output": str(input_dir),
        "period": "2026-01-01 through 2026-10-13",
        "contracts": "cushion-scaled" if max_contracts > 1 else "fixed one",
        "max_contracts": max_contracts,
        "safeguards": False,
        "sizing": (
            "1/2/3/4/5 MNQ at $0/$250/$500/$750/$1,000 active cushion"
            if max_contracts == 5 else "fixed one MNQ contract"
        ),
        "account": summary,
        "limitation": (
            "The overlay checks closed balance after each trade against the active floor "
            "derived from prior completed New York sessions. It does not reconstruct "
            "unrealized minute-by-minute account equity."
        ),
    }
    (output / "results.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    report = f"""# MNQ 2026 EOD-trailing account overlay

The frozen overnight-sweep candidate is run on one fresh $25,000 evaluation account.
The initial floor is $24,000, trails the highest completed New York session balance by
$1,000, caps at $25,100, and uses a $26,250 pass target. Maximum position size is
{max_contracts} MNQ. Cushion scaling uses 1/2/3/4/5 contracts at
$0/$250/$500/$750/$1,000 when the maximum is five.

## Result

- Outcome: **{summary['status'].upper()}**
- Stop time: {summary['stop_time']}
- Trades executed: {summary['trades']} of {len(trades_2026)}
- Maximum quantity: {summary['maximum_quantity']} MNQ
- Quantity counts: {summary['quantity_counts']}
- Wins: {summary['wins']} ({summary['win_rate']:.1f}%)
- Net P/L at stop: ${summary['net_pnl']:,.2f}
- Final closed balance: ${summary['final_balance']:,.2f}
- Active floor at stop: ${summary['active_floor_at_stop']:,.2f}
- Minimum observed closed-equity cushion: ${summary['minimum_closed_floor_cushion']:,.2f}
- Maximum closed-equity drawdown before stop: ${summary['maximum_closed_drawdown']:,.2f}
- Modeled fees plus slippage: ${summary['modeled_costs']:,.2f}

The overlay stops when the target or active floor is first reached, so later research
trades are not counted in the account result. It checks closed equity after each trade;
the frozen trade output does not contain minute-by-minute unrealized account marks.
"""
    (output / "RESULTS.md").write_text(report, encoding="utf-8")
    print(json.dumps(payload, indent=2, allow_nan=False))
    print(f"REPORT {output / 'RESULTS.md'}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-contracts", type=int, choices=range(1, 6), default=1)
    args = parser.parse_args()
    run(args.input, args.output, args.max_contracts)


if __name__ == "__main__":
    main()
