r"""Research-only replay of the current NY bot and two isolated improvements.

The strategies are applied to the existing one-contract candidate pool before
position routing. They do not modify NinjaTrader, place orders, or connect to
Discord. The optional account replay uses the existing balance/cluster model.

From the project directory, use a new output folder for each run:

    .\.venv\Scripts\python.exe -B -m experiments.run_mnq_ny_improvement_research --output outputs\ny-improvement-new --accounts

Omit ``--accounts`` for the one-contract comparison alone. Both improved
variants retain the existing trend entry, 1R target and ten-minute exit.
The report is retrospective and is not an executable NinjaTrader strategy.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from experiments.mnq_frequent_base import route_candidates
from experiments.mnq_precision_frontier import validate_pool
from experiments.mnq_precision_frontier_accounts import build_active_windows, prepare_canonical_trades
from experiments.mnq_precision_frontier_safeguards import (
    SAFEGUARD_POLICIES, prepare_safeguard_inputs, run_safeguard_scenarios,
    summarize_safeguards,
)
from experiments.run_mnq_precision_frontier_safeguards import (
    DEFAULT_MINUTE, DEFAULT_OPPORTUNITIES, load_signal_bars,
)

DEFAULT_INPUT = PROJECT / 'outputs' / 'mnq-precision-frontier-20261021-04'
VARIANTS = ('baseline', 'trend_only', 'opening_30')


def select_candidates(pool: pd.DataFrame, variant: str) -> pd.DataFrame:
    """Apply only pre-entry signals; the cash sleeve is excluded in variants."""
    if variant not in VARIANTS:
        raise ValueError(f'Unknown variant: {variant}')
    frame = validate_pool(pool)
    trend = frame.sleeve.eq('TREND_PULLBACK') & frame.signal_time_bucket.eq('NY middle')
    if variant == 'baseline':
        keep = trend | frame.sleeve.eq('CASH_MOMENTUM')
    elif variant == 'trend_only':
        keep = trend
    else:
        local = frame.entry_time.dt.tz_convert('America/New_York')
        minutes = local.dt.hour * 60 + local.dt.minute
        keep = trend & minutes.between(570, 599)
    return frame.loc[keep].copy().reset_index(drop=True)


def trade_metrics(trades: pd.DataFrame, variant: str, period: str) -> dict:
    pnl = trades.net_dollars.astype(float)
    gains = float(pnl[pnl > 0].sum())
    losses = float(-pnl[pnl < 0].sum())
    equity = pd.concat([pd.Series([0.0]), pnl.reset_index(drop=True).cumsum()], ignore_index=True)
    return {
        'variant': variant, 'period': period, 'trades': len(trades),
        'win_rate_pct': float(pnl.gt(0).mean() * 100) if len(pnl) else None,
        'net_dollars': float(pnl.sum()),
        'profit_factor': gains / losses if losses else None,
        'average_trade': float(pnl.mean()) if len(pnl) else None,
        'max_closed_drawdown': float((equity.cummax() - equity).max()),
        'trend_trades': int(trades.sleeve.eq('TREND_PULLBACK').sum()),
        'cash_trades': int(trades.sleeve.eq('CASH_MOMENTUM').sum()),
    }


def run(input_dir: Path, output: Path, *, accounts: bool = False) -> None:
    input_dir = input_dir.resolve()
    output = output.resolve()
    if output.exists():
        raise FileExistsError('Choose a new output directory; existing results are never overwritten.')
    raw = pd.read_csv(input_dir / 'candidates.csv', low_memory=False)
    raw['marked_offsets'] = raw.marked_offsets.map(json.loads)
    pool = validate_pool(raw)
    streams = {}
    board = []
    periods = {
        '2026_01_to_05': ('2026-01-01', '2026-06-01'),
        '2026_06_to_10_13': ('2026-06-01', '2026-10-14'),
        '2026_available': ('2026-01-01', '2026-10-14'),
    }
    for variant in VARIANTS:
        candidates = select_candidates(pool, variant)
        routed, _ = route_candidates(candidates, reentry_delay_minutes=5)
        routed['evaluation_kind'] = 'research'
        streams[variant] = routed
        for label, (start, end) in periods.items():
            part = routed.loc[(routed.entry_time >= pd.Timestamp(start, tz='UTC'))
                              & (routed.entry_time < pd.Timestamp(end, tz='UTC'))]
            board.append(trade_metrics(part, variant, label))

    account_results = {}
    if accounts:
        canonical = {name: prepare_canonical_trades(stream) for name, stream in streams.items()}
        trend_ids = set().union(*(set(frame.loc[frame.sleeve.eq('TREND_PULLBACK'),
                                               'source_opportunity_id'].astype(int))
                                  for frame in canonical.values()))
        columns = ['opportunity_id', 'prospective_fill_time', 'signal_bar_open', 'family',
                   'side', 'stop', 'instrument_id', 'source_available_at']
        source = pd.read_csv(DEFAULT_OPPORTUNITIES, usecols=columns)
        source = source.loc[source.family.eq('TREND_PULLBACK')
                            & source.opportunity_id.astype(int).isin(trend_ids)].copy()
        bars = load_signal_bars(DEFAULT_MINUTE, source)
        windows = build_active_windows(pd.read_csv(input_dir / 'common_eligible_dates.csv'))
        policy = {'balanced_cluster_brake_v1': SAFEGUARD_POLICIES['balanced_cluster_brake_v1']}
        for name, frame in canonical.items():
            prepared = prepare_safeguard_inputs(frame, source, bars)
            account_rows, decisions, ledger = run_safeguard_scenarios(prepared, windows, policies=policy)
            summary = summarize_safeguards(account_rows, decisions)
            summary.insert(0, 'variant', name)
            account_results[name] = (account_rows, decisions, ledger, summary)

    output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(board).to_csv(output / 'performance.csv', index=False)
    for name, stream in streams.items():
        stream.to_csv(output / f'trades_{name}.csv', index=False)
    for name, (account_rows, decisions, ledger, summary) in account_results.items():
        account_rows.to_csv(output / f'accounts_{name}.csv', index=False)
        decisions.to_csv(output / f'decisions_{name}.csv', index=False)
        ledger.to_csv(output / f'ledger_{name}.csv', index=False)
        summary.to_csv(output / f'account_summary_{name}.csv', index=False)
    notes = {
        'purpose': 'Exploratory NY strategy comparison. No order or live-broker capability.',
        'source': str(input_dir / 'candidates.csv'),
        'variants': {
            'baseline': 'Existing NY-middle trend plus afternoon cash sleeve.',
            'trend_only': 'NY-middle trend only; excludes the afternoon cash sleeve.',
            'opening_30': 'Trend entries 09:30 through 09:59 New York time; excludes cash sleeve.',
        },
        'assumptions': 'One MNQ contract; $2 modeled round-trip cost; existing 1R and 10-minute outcomes; 5-minute re-entry lock.',
        'limitations': 'All data was previously inspected. The account replay uses pre-routed research outcomes, not NinjaTrader fills; the research cash sleeve lacks the adapter emergency stop. Drawdown and pass/breach statistics are model-dependent.',
        'account_windows': '100 overlapping 52-eligible-session windows, starting March 2 through July 30, 2026.' if accounts else 'Not run.',
    }
    (output / 'README.json').write_text(json.dumps(notes, indent=2) + '\n', encoding='utf-8')
    print(pd.DataFrame(board).to_string(index=False))
    if accounts:
        print('\nAccount summary:')
        print(pd.concat([value[3] for value in account_results.values()], ignore_index=True)[
            ['variant', 'accounts', 'passes', 'breaches', 'unfinished', 'median_sessions_to_pass']
        ].to_string(index=False))
    print(f'\nResults saved to {output}')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output', type=Path, required=True, help='New result folder; must not already exist')
    parser.add_argument('--accounts', action='store_true', help='Also run the overlapping 100-account simulation')
    args = parser.parse_args()
    run(args.input_dir, args.output, accounts=args.accounts)


if __name__ == '__main__':
    main()
