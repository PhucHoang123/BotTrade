"""100 staggered historical evaluation starts per strategy/year; no orders/data API."""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import html
import json
from pathlib import Path
import shutil
import time
import numpy as np
import pandas as pd
from eval_accounts import (EvaluationStressRiskPolicy, account_windows,
                           account_candidate, shared_stream_factory, outcome)
from position_risk import HigherStartRiskPolicy
from reversal_a import build_r14, build_r19
from reversal_b import build_r15, build_r17
from suite_data import load_market, digest
from suite_coverage import build_coverage
from suite_engine import ExecutionData, run_candidate
from suite_report import _clean

PREPARED = Path("data/databento/MGC_mtf_20211014_20261014/prepared-20261014T235124255739Z")


def group_results(rows):
    frame = pd.DataFrame(rows)
    results = []
    for (year, strategy, condition), group in frame.groupby(['year', 'strategy', 'condition'], sort=False):
        counts = Counter(group.outcome)
        results.append(dict(year=int(year), strategy=strategy, condition=condition,
                            accounts=len(group), blows=counts['blown'], floor_halts=counts['floor_halt'],
                            targets=counts['target_reached'], unfinished=counts['unfinished'],
                            unfinished_no_trades=counts['unfinished_no_trades'], invalid_data=counts['invalid_data'],
                            mean_trades=float(group.trades.mean()), median_trades=float(group.trades.median()),
                            mean_net_pnl=float(group.net_pnl.mean()), median_net_pnl=float(group.net_pnl.median()),
                            median_marked_drawdown=float(group.max_marked_drawdown.median()),
                            largest_marked_drawdown=float(group.max_marked_drawdown.max()),
                            total_risk_skips=int(group.skipped_risk.sum())))
    return results


def write_board(output, summary, metadata):
    columns = [('strategy', 'Strategy'), ('accounts', 'Accounts'), ('blows', 'Hard breaches'),
               ('floor_halts', 'Account halts'), ('targets', '+$1,250 target'),
               ('unfinished', 'Unfinished'), ('unfinished_no_trades', 'No trades'),
               ('invalid_data', 'Invalid data'), ('mean_trades', 'Mean trades/account'),
               ('mean_net_pnl', 'Mean net P/L'), ('median_marked_drawdown', 'Median marked DD')]
    parts = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>MGC 100-account evaluation experiments</title>',
             '<style>body{font:15px/1.5 system-ui;background:#f5f7fa;color:#183047;margin:32px}main{max-width:1500px;margin:auto}table{border-collapse:collapse;background:white;width:100%;font-size:13px}th,td{border:1px solid #d8e1e8;padding:9px;text-align:right}th:first-child,td:first-child{text-align:left}th{background:#eaf0f5}.scroll{overflow:auto}pre{white-space:pre-wrap;overflow-wrap:anywhere}a{color:#155d9b}.note{background:#fff5dd;padding:15px;border:1px solid #dccb9c}</style><main>',
             '<h1>MGC — 100 evaluation starts per strategy per year</h1>',
             '<p class="note"><strong>Historical starts overlap; these are not 100 independent probabilities.</strong> '
             'Every account starts at $25,000 and is followed for 60 eligible sessions, until the unchanged hard loss floor is breached, '
             'a near-floor liquidation stops it, or closed equity reaches the existing modeled $26,250 marker. '
             'This marker is not verified firm qualification. Unfinished accounts are not passes.</p>',
             '<p>2025 uses cached 2025 mornings; 2026 ends October 13. Signals retain prior indicator warmup. '
             'Coverage qualification is retrospective and can bias outcomes. No account crosses the year boundary.</p>',
             '<p>Loosened test: 1% equity risk, remaining $300 daily room, no shrinking allowance sizing cap or $200 reserve, '
             'maximum 5 contracts. One position, frozen 1R target/stops, actual-cost affordability and hard breach rules remain. '
             'R19 allows fresh impulse arms until 15:30 London and entries before 15:45; R17 requires fresh edge rejection plus 15-minute same-edge cooldown. '
             'Other frequency limits are removed for fresh events. Initial hard floor $24,000; EOD trail $1,000; final floor cap $25,100.</p>',
             '<p>Baseline commission $1 per contract per side and slippage 0.1 points/side. Separate loosened stress uses 0.3. '
             'Current control uses the old risk profile and original entry caps. The control reserves $200 above the floor. A loosened near-floor halt may finish a few ticks above '
             'the hard floor because of existing conservative rounding; it is separately recorded, not mislabeled as a breach.</p>']
    for condition, title in [('current_control', 'Current safeguards and original frequency — control'),
                             ('loosened', 'Loosened safeguards and fresh repeat entries'),
                             ('loosened_stress', 'Loosened — 0.3-point slippage stress')]:
        parts.append('<h2>'+title+'</h2>')
        for year in (2025, 2026):
            parts.append(f'<h3>{year}</h3><div class="scroll"><table><tr>'+''.join('<th>'+label+'</th>' for _, label in columns)+'</tr>')
            for row in summary:
                if row['condition'] != condition or row['year'] != year:
                    continue
                values = []
                for key, _ in columns:
                    value = row[key]
                    if isinstance(value, float):
                        value = f'${value:,.2f}' if key in ('mean_net_pnl', 'median_marked_drawdown') else f'{value:.2f}'
                    values.append('<td>'+html.escape(str(value))+'</td>')
                parts.append('<tr>'+''.join(values)+'</tr>')
            parts.append('</table></div>')
    parts += ['<p><a href="accounts.csv">All account outcomes</a> · <a href="summary.csv">Summary CSV</a> · '
              '<a href="results.json">Results and metadata</a> · <a href="start_windows.csv">Exact start windows</a></p>',
              '<details><summary>Frozen methodology and source provenance</summary><pre>'+html.escape(json.dumps(_clean(metadata), indent=2))+'</pre></details></main></html>']
    (output/'dashboard.html').write_text('\n'.join(parts), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ranking-board', type=Path, required=True)
    parser.add_argument('--accounts', type=int, default=100)
    parser.add_argument('--sessions', type=int, default=60)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    args = parser.parse_args()
    root, output = Path(__file__).resolve().parent, args.output.resolve()
    if output.exists():
        raise SystemExit('Use a new output directory to preserve every experiment')
    previous = json.loads((args.ranking_board/'performance.json').read_text(encoding='utf-8'))
    ranking = sorted([r for r in previous['experiments'] if r['period'] == 'recent' and r['mode'] == 'research'
                      and r['slippage'] == .1 and r['strategy'].startswith('R') and r['trades'] > 0],
                     key=lambda row: row['win_rate'], reverse=True)[:4]
    selected = [r['strategy'] for r in ranking]
    if set(selected) != {'R19', 'R15', 'R17', 'R14'}:
        raise ValueError('Ranking changed; this frozen implementation covers the selected R19/R15/R17/R14 experiment only')
    started = time.perf_counter()
    print('Loading verified existing cache. No data API requests or live orders.', flush=True)
    market = load_market(root, args.prepared)
    coverage = build_coverage(market['minute'])
    data = ExecutionData(market['minute'])
    original = {'R19': build_r19(market), 'R15': build_r15(market),
                'R17': build_r17(market), 'R14': build_r14(market)}
    repeat = dict(original)
    repeat['R19'] = build_r19(market, repeat_events=True)
    repeat['R17'] = build_r17(market, repeat_events=True)
    original['R14'] = shared_stream_factory(original['R14'])
    repeat['R14'] = original['R14']
    windows = {year: account_windows(coverage, year, args.accounts, args.sessions) for year in (2025, 2026)}
    output.mkdir(parents=True)
    (output/'trades').mkdir()
    (output/'source').mkdir()
    source_hashes = {}
    for name in ('run_eval_accounts.py', 'eval_accounts.py', 'suite_engine.py', 'position_risk.py',
                 'reversal_a.py', 'reversal_b.py', 'suite_data.py', 'suite_coverage.py',
                 'candidate_a.py', 'candidate_b.py', 'ict_backtest.py', 'risk.py',
                 'suite_report.py'):
        source_hashes[name] = digest(root/name)
        shutil.copyfile(root/name, output/'source'/name)
    window_rows = [{k: v for k, v in window.items() if k != 'eligible_dates'} |
                   {'eligible_dates': ';'.join(sorted(window['eligible_dates']))}
                   for group in windows.values() for window in group]
    pd.DataFrame(window_rows).to_csv(output/'start_windows.csv', index=False)
    rows = []
    control, loose = HigherStartRiskPolicy(), EvaluationStressRiskPolicy()
    for year, starts in windows.items():
        for number, window in enumerate(starts, 1):
            execution = data.window(window['start'], window['end'])
            for sid in selected:
                for condition, policy, source, slip in (
                    ('current_control', control, original[sid], .1),
                    ('loosened', loose, repeat[sid], .1),
                    ('loosened_stress', loose, repeat[sid], .3)):
                    candidate = account_candidate(source, window, loosen=condition != 'current_control')
                    result = run_candidate(execution, candidate, mode='protected', commission=1., slippage=slip,
                                           eligible_dates=window['eligible_dates'], risk_policy=policy, profit_target=26250.)
                    eid = f'{year}-{sid}-{condition}-{number:03d}'
                    trade_file = 'trades/'+eid+'.csv'
                    trades = pd.DataFrame(result['trades'])
                    if trades.empty:
                        trades = pd.DataFrame(columns=['entry_time', 'exit_time', 'quantity', 'net_dollars', 'final_equity'])
                    trades.to_csv(output/trade_file, index=False)
                    counts = Counter(t['ny_session'] for t in result['trades'])
                    rows.append(dict(experiment_id=eid, year=year, strategy=sid, condition=condition,
                                     account=number, first_morning=window['first_morning'], last_morning=window['last_morning'],
                                     execution_start=window['start'].isoformat(), execution_end_exclusive=window['end'].isoformat(),
                                     planned_sessions=window['planned_sessions'], outcome=outcome(result),
                                     status=result['status'], trades=len(result['trades']),
                                     win_rate=100*sum(t['net_dollars'] > 0 for t in result['trades'])/len(result['trades']) if result['trades'] else None,
                                     net_pnl=sum(t['net_dollars'] for t in result['trades']), final_equity=result['final_equity'],
                                     max_marked_drawdown=result['max_marked_drawdown'], loss_threshold=result['loss_threshold'],
                                     last_processed=result['last_processed'], stop_time=result['stop_time'],
                                     target_reached_time=result.get('target_reached_time'),
                                     breach=result['breach'], permanent_stop=result['permanently_disabled'],
                                     open_positions=int(result['open_position'] is not None), error=result['error'],
                                     skipped_risk=result['diagnostics'].get('skipped_risk', 0),
                                     entry_signals=result['diagnostics'].get('entry_signals', 0),
                                     maximum_fills_in_session=max(counts.values(), default=0),
                                     maximum_contracts=max((t['quantity'] for t in result['trades']), default=0),
                                     diagnostics=result['diagnostics'], protection_events=result['protection_events'],
                                     slippage=slip, commission=1., trades_file=trade_file))
            if number % 10 == 0:
                print(f'{year}: {number}/{len(starts)} starts completed, {len(rows)} account/scenario records', flush=True)
    summary = group_results(rows)
    metadata = dict(protocol='staggered-historical-evals-v1', selected=selected,
                    ranking=[{key: row[key] for key in ('strategy', 'trades', 'win_rate', 'net_pnl')} for row in ranking],
                    ranking_source_sha256=digest(args.ranking_board/'performance.json'), data_audit=market['audit'],
                    accounts_per_strategy_per_year=args.accounts, followup_eligible_sessions=args.sessions,
                    hard_account_rules={'starting_cash': 25000., 'initial_loss_floor': 24000., 'EOD_trail': 1000., 'floor_cap': 25100.},
                    modeled_closed_equity_target=26250., target_is_verified_firm_qualification=False,
                    controls=control.settings(), loosened=loose.settings(),
                    original_configs={sid: c['config'] for sid, c in original.items()},
                    repeated_configs={sid: account_candidate(c, windows[2025][0], True)['config'] for sid, c in repeat.items()},
                    code_sha256=source_hashes, runtime_seconds=time.perf_counter()-started,
                    assumptions=[
                        '100 distinct equally spaced start dates per year, each followed for 60 eligible mornings. Windows overlap and are not independent probabilities.',
                        'No account crosses its civil year. 2026 cache ends October 13; no later data requested or invented.',
                        'Fresh 25000/24000 state per declared account. Full prior indicator context; no earlier positions or account P/L carried into starts.',
                        'Account ends at unchanged hard breach, separately reported near-floor halt, existing modeled +1250 closed-equity marker, or fixed horizon. Unfinished is not a pass.',
                        'Hard breach definition/trailing floor/tick handling unchanged. With zero reserve, existing conservative liquidation rounding can stop a few ticks above the floor; these halts are not mislabeled breaches.',
                        'Loosened planned stop risk may exceed remaining allowance; actual hard-floor protections remain active. No averaging down, widening stops, simultaneous positions or forced minimum contracts.',
                        'R17 fresh false-to-true edges and three-bar same-edge cooldown; R19 fresh crossings with arms until 15:30/entries before 15:45 London. Other original signals, 1R stops/targets, minimum ATR/room gates retained; extra daily caps removed.',
                        'Commission $1/side and adverse slippage 0.1 baseline/0.3 stress. OHLC stop-first and target-touch fill assumptions, not measured execution.',
                        'Coverage requires complete same-contract 721-minute mornings 02:00–14:00 NY, is retrospective, and can bias outcomes. Missing/no-trade bars and holidays unresolved.',
                        'Selection used already viewed 2025–2026 winning percentages; no fresh holdout or real evaluation pass probability is claimed.',
                        'All costs/account paths are separately labeled; control retains old frequency and risk, so differences reflect a joint risk/frequency experiment, not isolated causes.'])
    pd.DataFrame(rows).to_csv(output/'accounts.csv', index=False)
    pd.DataFrame(summary).to_csv(output/'summary.csv', index=False)
    (output/'results.json').write_text(json.dumps(_clean(dict(metadata=metadata, summary=summary, accounts=rows)), indent=2, allow_nan=False), encoding='utf-8')
    write_board(output, summary, metadata)
    for row in summary:
        if row['condition'] == 'loosened':
            print(f'{row["year"]} {row["strategy"]}: blows{row["blows"]}/{row["accounts"]}; floorhalts{row["floor_halts"]}; targets{row["targets"]}; unfinished{row["unfinished"]+row["unfinished_no_trades"]}', flush=True)
    print(f'REPORT {output/"dashboard.html"}; elapsed{time.perf_counter()-started:.1f}s', flush=True)


if __name__ == '__main__':
    main()

