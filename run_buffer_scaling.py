"""Paired realized-profit scaling experiment for the two safest MGC candidates."""
from __future__ import annotations

import argparse
from collections import Counter
import html
import json
import math
from pathlib import Path
import shutil
import time

import pandas as pd

from eval_accounts import (BankedProfitScalingRiskPolicy, EvaluationStressRiskPolicy,
                           account_candidate, account_windows, outcome)
from reversal_b import build_r15, build_r17
from suite_coverage import build_coverage
from suite_data import digest, load_market
from suite_engine import ExecutionData, run_candidate
from suite_report import _clean


PREPARED = Path("data/databento/MGC_mtf_20211014_20261014/prepared-20261014T235124255739Z")
CONDITIONS = (
    ('flat_loosened', .1),
    ('banked_scale', .1),
    ('banked_scale_stress', .3),
)
TIER_ORDER = {'banked_profit_base': 0, 'banked_profit_gain_250': 1,
              'banked_profit_gain_500': 2, 'banked_profit_gain_1000': 3}


def select_two_safest(prior_accounts):
    """Select zero-failure strategies by their worst marked drawdown."""
    frame = prior_accounts.loc[prior_accounts.condition.eq('loosened')].copy()
    if set(frame.year.astype(int)) != {2025, 2026}:
        raise ValueError('Prior report must contain loosened 2025 and 2026 cohorts')
    rows = []
    for strategy, group in frame.groupby('strategy'):
        failures = int(group.outcome.isin(['blown', 'floor_halt']).sum())
        rows.append(dict(strategy=strategy, failures=failures,
                         worst_marked_drawdown=float(group.max_marked_drawdown.max()),
                         accounts=len(group)))
    ranking = sorted(rows, key=lambda row: (row['failures'] != 0,
                                             row['worst_marked_drawdown'], row['strategy']))
    selected = [row['strategy'] for row in ranking if row['failures'] == 0][:2]
    if set(selected) != {'R15', 'R17'}:
        raise ValueError(f'Frozen safety selection changed: {selected}')
    return selected, ranking


def summarize(rows):
    frame = pd.DataFrame(rows)
    result = []
    for (year, strategy, condition), group in frame.groupby(
            ['year', 'strategy', 'condition'], sort=False):
        counts = Counter(group.outcome)
        trades = int(group.trades.sum())
        gross_profit = float(group.gross_profit.sum())
        gross_loss = float(group.gross_loss.sum())
        result.append(dict(
            year=int(year), strategy=strategy, condition=condition, accounts=len(group),
            blows=counts['blown'], account_halts=counts['floor_halt'],
            practical_failures=counts['blown']+counts['floor_halt'],
            targets=counts['target_reached'], unfinished=counts['unfinished'],
            unfinished_no_trades=counts['unfinished_no_trades'], invalid_data=counts['invalid_data'],
            trades=trades, mean_trades=float(group.trades.mean()),
            median_trades=float(group.trades.median()),
            trade_win_rate=100*float(group.winning_trades.sum())/trades if trades else None,
            profit_factor=gross_profit/gross_loss if gross_loss else None,
            mean_net_pnl=float(group.net_pnl.mean()), median_net_pnl=float(group.net_pnl.median()),
            median_marked_drawdown=float(group.max_marked_drawdown.median()),
            largest_marked_drawdown=float(group.max_marked_drawdown.max()),
            accounts_higher_tier=int((group.higher_tier_entries > 0).sum()),
            higher_tier_entries=int(group.higher_tier_entries.sum()),
            accounts_quantity_above_flat_same_state=int(
                (group.quantity_above_flat_same_state_entries > 0).sum()),
            quantity_above_flat_same_state_entries=int(
                group.quantity_above_flat_same_state_entries.sum()),
            base_entries=int(group.base_entries.sum()), gain_250_entries=int(group.gain_250_entries.sum()),
            gain_500_entries=int(group.gain_500_entries.sum()),
            gain_1000_entries=int(group.gain_1000_entries.sum()),
            maximum_contracts=int(group.maximum_contracts.max()),
            total_risk_skips=int(group.skipped_risk.sum())))
    return result


def build_pairs(rows):
    frame = pd.DataFrame(rows)
    flat = frame.loc[frame.condition.eq('flat_loosened')].set_index(['year', 'strategy', 'account'])
    scaled = frame.loc[frame.condition.eq('banked_scale')].set_index(['year', 'strategy', 'account'])
    if set(flat.index) != set(scaled.index):
        raise AssertionError('Flat and scaled account keys differ')
    paired = []
    for key in sorted(flat.index):
        left, right = flat.loc[key], scaled.loc[key]
        paired.append(dict(year=int(key[0]), strategy=key[1], account=int(key[2]),
                           first_morning=left.first_morning, last_morning=left.last_morning,
                           flat_outcome=left.outcome, scaled_outcome=right.outcome,
                           flat_net_pnl=left.net_pnl, scaled_net_pnl=right.net_pnl,
                           pnl_change=right.net_pnl-left.net_pnl,
                           flat_drawdown=left.max_marked_drawdown,
                           scaled_drawdown=right.max_marked_drawdown,
                           drawdown_change=right.max_marked_drawdown-left.max_marked_drawdown,
                           flat_trades=int(left.trades), scaled_trades=int(right.trades),
                           higher_tier_entries=int(right.higher_tier_entries),
                           quantity_above_flat_same_state_entries=int(
                               right.quantity_above_flat_same_state_entries)))
    return paired


def tier_summary(tier_rows):
    if not tier_rows:
        return []
    frame = pd.DataFrame(tier_rows)
    result = []
    for (year, strategy, condition, tier), group in frame.groupby(
            ['year', 'strategy', 'condition', 'tier'], sort=False):
        result.append(dict(year=int(year), strategy=strategy, condition=condition, tier=tier,
                           accounts=int(group.experiment_id.nunique()), entries=len(group),
                           contracts=int(group.quantity.sum()), max_contracts=int(group.quantity.max()),
                           net_pnl=float(group.net_dollars.sum()),
                           quantity_above_flat_same_state_entries=int(
                               group.quantity_increased_vs_flat.sum()),
                           win_rate=100*float((group.net_dollars > 0).sum())/len(group)))
    return result


def audit(rows, tier_rows, prior_accounts, windows):
    errors = []
    frame = pd.DataFrame(rows)
    tiers = pd.DataFrame(tier_rows)
    if len(frame) != 1200 or frame.experiment_id.nunique() != 1200:
        errors.append('expected 1,200 unique account-condition records')
    for year in (2025, 2026):
        starts = windows[year]
        if len(starts) != 100 or len({row['first_morning'] for row in starts}) != 100:
            errors.append(f'{year} start-window count/uniqueness failed')
        if any(len(row['eligible_dates']) != 60 or not row['last_morning'].startswith(str(year))
               for row in starts):
            errors.append(f'{year} session horizon/year boundary failed')
    expected_groups = frame.groupby(['year', 'strategy', 'condition']).size()
    if len(expected_groups) != 12 or not expected_groups.eq(100).all():
        errors.append('each year/strategy/condition group must contain 100 accounts')
    if frame.error.fillna('').astype(str).ne('').any() or frame.open_positions.ne(0).any():
        errors.append('error or open position found')
    if frame.outcome.eq('invalid_data').any():
        errors.append('invalid-data account found')
    if not ((frame.final_equity-(25000+frame.net_pnl)).abs() <= 1e-7).all():
        errors.append('account cash does not reconcile')
    if not frame.loc[frame.outcome.eq('target_reached'), 'final_equity'].ge(26250).all():
        errors.append('target outcome below closed-equity marker')
    if not frame.loc[frame.outcome.eq('blown'), 'breach'].fillna('').astype(str).ne('').all():
        errors.append('blow without breach record')
    if len(tiers):
        if not ((tiers.planned_stop_loss <= tiers.risk_budget+1e-7).all() and
                tiers.quantity.ge(1).all()):
            errors.append('planned loss exceeds budget or nonpositive quantity')
        expected_cap = tiers.max_contracts_at_entry.fillna(5)
        if not tiers.quantity.le(expected_cap).all():
            errors.append('quantity exceeds active tier cap')
        scaled = tiers.loc[tiers.condition.ne('flat_loosened')]
        if not (scaled.tier.map(TIER_ORDER).notna().all() and
                scaled.banked_profit_at_session_start.notna().all()):
            errors.append('scaled entry lacks tier/session-start provenance')
        policy = BankedProfitScalingRiskPolicy()
        for _, trade in scaled.iterrows():
            equity = float(trade.equity_at_entry)
            threshold = float(trade.loss_threshold_at_entry)
            session_start = float(trade.session_start_cash_at_entry)
            allowance = equity-threshold
            tier = policy.tier(session_start)
            expected_name = 'banked_profit_'+tier['name']
            if (trade.tier != expected_name or
                    abs(float(trade.banked_profit_at_session_start)-
                        (session_start-policy.starting_equity)) > 1e-7):
                errors.append('entry tier disagrees with frozen session-start profit')
                break
            expected_allowance_fraction = tier['allowance_fraction']
            actual_allowance_fraction = trade.allowance_fraction_at_entry
            allowance_fraction_matches = (
                pd.isna(actual_allowance_fraction) if expected_allowance_fraction is None else
                abs(float(actual_allowance_fraction)-expected_allowance_fraction) <= 1e-12)
            if (abs(float(trade.remaining_allowance_at_entry)-allowance) > 1e-7 or
                    abs(float(trade.equity_fraction_at_entry)-tier['equity_fraction']) > 1e-12 or
                    not allowance_fraction_matches or
                    abs(float(trade.daily_loss_limit_at_entry)-tier['daily_loss']) > 1e-7 or
                    int(trade.max_contracts_at_entry) != tier['max_contracts']):
                errors.append('entry metadata disagrees with declared tier')
                break
            limits = [equity*tier['equity_fraction'],
                      equity-(session_start-tier['daily_loss'])]
            if expected_allowance_fraction is not None:
                limits.append(allowance*expected_allowance_fraction)
            expected_budget = max(0., min(limits)) if equity > threshold else 0.
            if abs(float(trade.risk_budget)-expected_budget) > 1e-7:
                errors.append('entry risk budget does not reproduce from independent limits')
                break
            unit_loss = float(trade.planned_stop_loss)/int(trade.quantity)
            expected_quantity = min(tier['max_contracts'],
                                    math.floor((expected_budget+1e-9)/unit_loss))
            if int(trade.quantity) != expected_quantity:
                errors.append('entry quantity does not reproduce from budget and unit loss')
                break
            flat_quantity, _, _ = EvaluationStressRiskPolicy().size(
                equity, threshold, session_start, float(trade.initial_r_at_entry),
                float(trade.commission_per_side), float(trade.slippage_per_side))
            if (int(trade.flat_comparator_quantity_at_same_state) != flat_quantity or
                    bool(trade.quantity_increased_vs_flat) !=
                    (int(trade.quantity) > flat_quantity)):
                errors.append('same-state flat quantity comparator does not reproduce')
                break
    prior = prior_accounts.loc[(prior_accounts.condition == 'loosened') &
                               prior_accounts.strategy.isin(['R15', 'R17'])].copy()
    current = frame.loc[frame.condition.eq('flat_loosened')].copy()
    prior_groups = prior.groupby(['year', 'strategy']).account.agg(['size', 'nunique'])
    if (len(prior_groups) != 4 or not prior_groups['size'].eq(100).all() or
            not prior_groups['nunique'].eq(100).all()):
        errors.append('prior report must have 100 unique accounts per selected strategy/year')
    prior['key'] = prior.year.astype(str)+'-'+prior.strategy+'-'+prior.account.astype(int).astype(str)
    current['key'] = current.year.astype(str)+'-'+current.strategy+'-'+current.account.astype(int).astype(str)
    compare = prior.set_index('key').join(current.set_index('key'), lsuffix='_prior', rsuffix='_current')
    if len(compare) != 400:
        errors.append('flat reproduction did not match 400 prior account keys')
    else:
        for field in ('first_morning', 'last_morning', 'outcome', 'trades', 'net_pnl',
                      'final_equity', 'max_marked_drawdown'):
            left, right = compare[field+'_prior'], compare[field+'_current']
            same = (left.fillna('').astype(str).eq(right.fillna('').astype(str))
                    if field in ('first_morning', 'last_morning', 'outcome') else
                    (left.astype(float)-right.astype(float)).abs().le(1e-7))
            if not same.all():
                errors.append(f'flat reproduction differs for {field}')
    for pair in build_pairs(rows):
        if pair['higher_tier_entries'] == 0 and not (
                pair['flat_outcome'] == pair['scaled_outcome'] and
                pair['flat_trades'] == pair['scaled_trades'] and
                abs(pair['pnl_change']) <= 1e-7 and
                abs(pair['drawdown_change']) <= 1e-7):
            errors.append('account changed before any higher profit tier was used')
            break
    if errors:
        raise AssertionError('; '.join(errors))
    return dict(status='passed', checks=18, errors=[])


def write_board(output, summary, metadata):
    columns = [('strategy', 'Strategy'), ('blows', 'Hard blows'),
               ('account_halts', 'Account halts'), ('practical_failures', 'Practical failures'),
               ('targets', 'Targets'), ('unfinished', 'Unfinished'),
               ('unfinished_no_trades', 'No trades'), ('mean_trades', 'Avg trades'),
               ('trade_win_rate', 'Trade win rate'), ('profit_factor', 'Profit factor'),
               ('mean_net_pnl', 'Mean P/L'), ('median_marked_drawdown', 'Median DD'),
               ('accounts_higher_tier', 'Higher-tier accounts'),
               ('higher_tier_entries', 'Higher-tier entries'),
               ('accounts_quantity_above_flat_same_state', 'Accounts with qty > flat*'),
               ('quantity_above_flat_same_state_entries', 'Entries with qty > flat*'),
               ('maximum_contracts', 'Max contracts')]
    titles = [('flat_loosened', 'Flat loosened control - 1% / $300 / max 5'),
              ('banked_scale', 'Realized-profit scale - 0.1-point slippage'),
              ('banked_scale_stress', 'Realized-profit scale - 0.3-point slippage stress')]
    parts = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>MGC realized-profit scaling</title>',
             '<style>body{font:15px/1.5 system-ui;background:#f5f7fa;color:#183047;margin:32px}main{max-width:1500px;margin:auto}table{border-collapse:collapse;background:#fff;width:100%;font-size:13px}th,td{border:1px solid #d8e1e8;padding:8px;text-align:right}th:first-child,td:first-child{text-align:left}th{background:#eaf0f5}.scroll{overflow:auto}.note{padding:14px;background:#fff5dd;border:1px solid #dccb9c}pre{white-space:pre-wrap}</style><main>',
             '<h1>MGC realized-profit scaling - R17 and R15</h1>',
             '<p class="note">The base tier exactly matches the flat control. Realized session-start cash selects the tier; current closed cash and daily room still determine size within that tier. Higher tiers add a remaining-allowance cap. Before the trailing floor locks, session-start profit is not a permanent drawdown buffer. This is a joint risk-policy comparison rather than a contract-cap-only change.</p>',
             '<p>Each cell represents 100 overlapping 60-eligible-session historical starts. Targets are a modeled $26,250 closed-equity marker, not verified evaluation passes. Unfinished accounts are not passes. *Quantity comparisons use the same scaled-account cash, floor and session state; after paths diverge, they are not necessarily matched control trades at the same timestamp.</p>']
    for condition, title in titles:
        parts.append('<h2>'+html.escape(title)+'</h2>')
        for year in (2025, 2026):
            parts.append(f'<h3>{year}</h3><div class="scroll"><table><tr>'+''.join(
                '<th>'+label+'</th>' for _, label in columns)+'</tr>')
            for row in summary:
                if row['condition'] != condition or row['year'] != year:
                    continue
                cells = []
                for key, _ in columns:
                    value = row[key]
                    if isinstance(value, float):
                        if key in ('mean_net_pnl', 'median_marked_drawdown'):
                            value = f'${value:,.2f}'
                        elif key == 'trade_win_rate':
                            value = f'{value:.2f}%'
                        else:
                            value = f'{value:.3f}'
                    cells.append('<td>'+html.escape(str(value))+'</td>')
                parts.append('<tr>'+''.join(cells)+'</tr>')
            parts.append('</table></div>')
    parts += ['<p><a href="summary.csv">Summary CSV</a> | <a href="accounts.csv">Accounts</a> | <a href="paired.csv">Paired comparison</a> | <a href="tier_summary.csv">Tier summary</a> | <a href="results.json">Metadata</a></p>',
              '<details><summary>Frozen methodology</summary><pre>'+html.escape(json.dumps(_clean(metadata), indent=2))+'</pre></details></main></html>']
    (output/'dashboard.html').write_text('\n'.join(parts), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior-evals', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--accounts', type=int, default=100)
    parser.add_argument('--sessions', type=int, default=60)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    args = parser.parse_args()
    if args.accounts != 100 or args.sessions != 60:
        raise ValueError('This frozen comparison requires exactly 100 starts and 60 eligible sessions')
    root, output = Path(__file__).resolve().parent, args.output.resolve()
    if output.exists():
        raise SystemExit('Use a new output directory to preserve every experiment')
    prior_accounts = pd.read_csv(args.prior_evals/'accounts.csv')
    selected, safety_ranking = select_two_safest(prior_accounts)
    started = time.perf_counter()
    print('Loading verified cache. No data API requests or live orders.', flush=True)
    market = load_market(root, args.prepared)
    coverage = build_coverage(market['minute'])
    execution_data = ExecutionData(market['minute'])
    candidates = {'R15': build_r15(market), 'R17': build_r17(market, repeat_events=True)}
    windows = {year: account_windows(coverage, year, args.accounts, args.sessions)
               for year in (2025, 2026)}
    output.mkdir(parents=True)
    (output/'trades').mkdir()
    (output/'source').mkdir()
    source_names = ('run_buffer_scaling.py', 'eval_accounts.py', 'suite_engine.py',
                    'position_risk.py', 'reversal_b.py', 'candidate_b.py', 'suite_data.py',
                    'suite_coverage.py', 'ict_backtest.py', 'risk.py', 'suite_report.py')
    source_hashes = {}
    for name in source_names:
        source_hashes[name] = digest(root/name)
        shutil.copyfile(root/name, output/'source'/name)
    window_rows = [{key: value for key, value in window.items() if key != 'eligible_dates'} |
                   {'eligible_dates': ';'.join(sorted(window['eligible_dates']))}
                   for group in windows.values() for window in group]
    pd.DataFrame(window_rows).to_csv(output/'start_windows.csv', index=False)
    flat_policy, scaled_policy = EvaluationStressRiskPolicy(), BankedProfitScalingRiskPolicy()
    rows, tiers = [], []
    for year, starts in windows.items():
        for number, window in enumerate(starts, 1):
            execution = execution_data.window(window['start'], window['end'])
            for strategy in selected:
                for condition, slip in CONDITIONS:
                    policy = flat_policy if condition == 'flat_loosened' else scaled_policy
                    candidate = account_candidate(candidates[strategy], window, loosen=True)
                    result = run_candidate(execution, candidate, mode='protected', commission=1.,
                                           slippage=slip, eligible_dates=window['eligible_dates'],
                                           risk_policy=policy, profit_target=26250.)
                    experiment_id = f'{year}-{strategy}-{condition}-{number:03d}'
                    trade_file = 'trades/'+experiment_id+'.csv'
                    trades = pd.DataFrame(result['trades'])
                    if trades.empty:
                        trades = pd.DataFrame(columns=['entry_time', 'exit_time', 'quantity',
                                                       'net_dollars', 'final_equity'])
                    trades.to_csv(output/trade_file, index=False)
                    phases = Counter(trade.get('risk_phase', 'constant') for trade in result['trades'])
                    quantity = Counter(int(trade['quantity']) for trade in result['trades'])
                    quantity_above_flat_same_state_entries = 0
                    for trade in result['trades']:
                        tier = trade.get('risk_phase', 'constant')
                        is_scaled_condition = condition != 'flat_loosened'
                        flat_quantity = None
                        quantity_increased = False
                        if is_scaled_condition:
                            flat_quantity = flat_policy.size(
                                float(trade['equity_at_entry']),
                                float(trade['loss_threshold_at_entry']),
                                float(trade['session_start_cash_at_entry']),
                                float(trade['initial_r']), 1., slip)[0]
                            quantity_increased = int(trade['quantity']) > flat_quantity
                            if tier != 'banked_profit_base' and quantity_increased:
                                quantity_above_flat_same_state_entries += 1
                        tiers.append(dict(experiment_id=experiment_id, year=year, strategy=strategy,
                                          condition=condition, account=number, tier=tier,
                                          entry_time=trade['entry_time'], quantity=int(trade['quantity']),
                                          net_dollars=float(trade['net_dollars']),
                                          risk_budget=trade.get('risk_budget'),
                                          planned_stop_loss=trade.get('planned_stop_loss'),
                                          initial_r_at_entry=trade.get('initial_r'),
                                          commission_per_side=1., slippage_per_side=slip,
                                          flat_comparator_quantity_at_same_state=flat_quantity,
                                          quantity_increased_vs_flat=quantity_increased,
                                          loss_threshold_at_entry=trade.get('loss_threshold_at_entry'),
                                          equity_at_entry=trade.get('equity_at_entry'),
                                          session_start_cash_at_entry=trade.get('session_start_cash_at_entry'),
                                          remaining_allowance_at_entry=trade.get('remaining_allowance_at_entry'),
                                          equity_fraction_at_entry=trade.get('equity_fraction_at_entry'),
                                          allowance_fraction_at_entry=trade.get('allowance_fraction_at_entry'),
                                          daily_loss_limit_at_entry=trade.get('daily_loss_limit_at_entry'),
                                          max_contracts_at_entry=trade.get('max_contracts_at_entry'),
                                          banked_profit_at_session_start=trade.get('banked_profit_at_session_start')))
                    net_values = [float(trade['net_dollars']) for trade in result['trades']]
                    higher_tier_entries = sum(phases[name] for name in TIER_ORDER
                                              if name != 'banked_profit_base')
                    rows.append(dict(
                        experiment_id=experiment_id, year=year, strategy=strategy, condition=condition,
                        account=number, first_morning=window['first_morning'],
                        last_morning=window['last_morning'], execution_start=window['start'].isoformat(),
                        execution_end_exclusive=window['end'].isoformat(), planned_sessions=args.sessions,
                        outcome=outcome(result), status=result['status'], trades=len(result['trades']),
                        winning_trades=sum(value > 0 for value in net_values),
                        gross_profit=sum(value for value in net_values if value > 0),
                        gross_loss=-sum(value for value in net_values if value < 0),
                        net_pnl=sum(net_values), final_equity=result['final_equity'],
                        max_marked_drawdown=result['max_marked_drawdown'],
                        loss_threshold=result['loss_threshold'], last_processed=result['last_processed'],
                        stop_time=result['stop_time'], target_reached_time=result.get('target_reached_time'),
                        breach=result['breach'], permanent_stop=result['permanently_disabled'],
                        open_positions=int(result['open_position'] is not None), error=result['error'],
                        skipped_risk=result['diagnostics'].get('skipped_risk', 0),
                        entry_signals=result['diagnostics'].get('entry_signals', 0),
                        higher_tier_entries=higher_tier_entries,
                        quantity_above_flat_same_state_entries=(
                            quantity_above_flat_same_state_entries),
                        base_entries=phases['banked_profit_base'],
                        gain_250_entries=phases['banked_profit_gain_250'],
                        gain_500_entries=phases['banked_profit_gain_500'],
                        gain_1000_entries=phases['banked_profit_gain_1000'],
                        maximum_contracts=max(quantity, default=0),
                        quantity_distribution=dict(sorted(quantity.items())),
                        diagnostics=result['diagnostics'], protection_events=result['protection_events'],
                        slippage=slip, commission=1., trades_file=trade_file))
            if number % 10 == 0:
                print(f'{year}: {number}/{len(starts)} starts; {len(rows)} records', flush=True)
    summary = summarize(rows)
    pairs = build_pairs(rows)
    tiers_summary = tier_summary(tiers)
    audit_result = audit(rows, tiers, prior_accounts, windows)
    metadata = dict(
        protocol='banked-profit-scaling-v3', selected=selected,
        selection_method='Zero hard breaches/account halts, then lowest worst marked drawdown in the prior loosened cohorts',
        safety_ranking=safety_ranking, prior_accounts_sha256=digest(args.prior_evals/'accounts.csv'),
        data_audit=market['audit'], accounts_per_strategy_per_year=args.accounts,
        followup_eligible_sessions=args.sessions, modeled_closed_equity_target=26250.,
        hard_account_rules={'starting_cash': 25000., 'initial_loss_floor': 24000.,
                            'EOD_trail': 1000., 'floor_cap': 25100.},
        flat_policy=flat_policy.settings(), scaled_policy=scaled_policy.settings(),
        conditions=[{'name': name, 'slippage_per_side': slip} for name, slip in CONDITIONS],
        source_sha256=source_hashes, audit=audit_result,
        runtime_seconds=time.perf_counter()-started,
        assumptions=[
            'Realized session-start cash selects the tier; unrealized and same-session gains cannot activate a higher tier.',
            'Within the selected tier, each entry still uses current closed cash and remaining daily room.',
            'Quantity-above-flat counts compare sizing at the same scaled-account state; they are not timestamp-matched flat-control trades after paths diverge.',
            'The below-$250 base tier exactly matches the flat loosened policy; allowance sizing caps begin only after a gain tier activates.',
            'Before the $25,100 floor cap locks, realized profit is not a durable extra drawdown buffer because the EOD floor trails it.',
            'The tiered policy changes equity fraction, remaining-allowance fraction, daily limit and contract cap together; it is not a contract-size-only test.',
            'A lower session-start cash balance de-scales on the next session. No minimum contract is forced.',
            'Flat and scaled conditions use identical repeated-event signals and 100 matched overlapping start windows.',
            'Historical windows overlap and are descriptive, not independent pass/blow probabilities.',
            '2026 cached data ends October 13. No later prices are requested or invented.',
            'Commission is $1 per contract per side; adverse slippage is 0.1 baseline and 0.3 stress.',
            'No broker connection, live order, data download or paid request occurs.'])
    pd.DataFrame(rows).to_csv(output/'accounts.csv', index=False)
    pd.DataFrame(summary).to_csv(output/'summary.csv', index=False)
    pd.DataFrame(pairs).to_csv(output/'paired.csv', index=False)
    pd.DataFrame(tiers).to_csv(output/'tier_entries.csv', index=False)
    pd.DataFrame(tiers_summary).to_csv(output/'tier_summary.csv', index=False)
    (output/'results.json').write_text(json.dumps(_clean(dict(metadata=metadata, summary=summary,
                                                               accounts=rows, paired=pairs,
                                                               tier_summary=tiers_summary)),
                                                 indent=2, allow_nan=False), encoding='utf-8')
    write_board(output, summary, metadata)
    for row in summary:
        if row['condition'] == 'banked_scale':
            print(f'{row["year"]} {row["strategy"]}: blows {row["blows"]}; halts {row["account_halts"]}; '
                  f'targets {row["targets"]}; mean P/L {row["mean_net_pnl"]:.2f}; '
                  f'higher-tier accounts {row["accounts_higher_tier"]}; '
                  f'quantity-above-flat same-state entries '
                  f'{row["quantity_above_flat_same_state_entries"]}', flush=True)
    print(f'REPORT {output/"dashboard.html"}; elapsed {time.perf_counter()-started:.1f}s', flush=True)


if __name__ == '__main__':
    main()
