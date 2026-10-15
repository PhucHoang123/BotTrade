"""Frozen R13–R20 comparisons on verified cached MGC; no data purchases/orders."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd

from candidate_b import build_s08
from position_risk import RiskPolicy, LockedFloorRiskPolicy, HigherStartRiskPolicy
from suite_data import load_market, digest
from suite_coverage import build_coverage
from suite_engine import ExecutionData, run_candidate
from suite_period import select_period, slice_candidate, slice_coverage
from suite_report import write_report, _clean
from run_strategy_suite import PREPARED, SPLITS, summarize, breakdowns, trade_metrics
from reversal_metrics import net_metrics, session_uncertainty, screen, previous_exit_audit

NAMES = {'R13': 'Failed morning opening-range breakout', 'R14': 'Confirmed shock retracement',
         'R15': 'Volume-climax rejection wick', 'R16': 'Abnormal prior-session reversal',
         'R17': 'Repeated range-edge rejection', 'R18': 'Late-morning expansion reversal',
         'R19': 'London PM clock failed impulse', 'R20': 'CPI/NFP failed-release impulse',
         'S08': 'Original S08 / 2R control'}


def export_json(path, value):
    path.write_text(json.dumps(_clean(value), indent=2, allow_nan=False), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--strategies', nargs='+', choices=list(NAMES), default=[f'R{i}' for i in range(13, 21)])
    parser.add_argument('--periods', nargs='+', choices=['full', 'recent'], default=['full', 'recent'])
    parser.add_argument('--risk-profile', choices=['conservative', 'scale_after_lock', 'higher_start'], default='higher_start')
    parser.add_argument('--calendar', type=Path, default=Path('data/reference/reversal_calendar.csv'))
    parser.add_argument('--prior-board', type=Path)
    args = parser.parse_args()
    root, output = Path(__file__).resolve().parent, args.output.resolve()
    if output.exists():
        raise SystemExit('Use a new output folder to preserve all prior experiments')
    policy = {'conservative': RiskPolicy, 'scale_after_lock': LockedFloorRiskPolicy,
              'higher_start': HigherStartRiskPolicy}[args.risk_profile]()
    started = time.perf_counter()
    source_hashes = {name: digest(root/name) for name in
                     ('run_reversal_suite.py', 'suite_engine.py', 'reversal_metrics.py',
                      'reversal_a.py', 'reversal_b.py', 'reversal_events.py', 'position_risk.py')}
    print('Verifying existing full cache; no network requests', flush=True)
    market = load_market(root, args.prepared)
    coverage_all = build_coverage(market['minute'])
    candidates, unavailable, calendar_audit = {}, {}, None
    selected = set(args.strategies)
    for module, identifiers in [('reversal_a', {'R13', 'R14', 'R19'}),
                                ('reversal_b', {'R15', 'R16', 'R17', 'R18'})]:
        wanted = selected & identifiers
        if wanted:
            builder = __import__(module, fromlist=['build_candidates']).build_candidates
            candidates.update(builder(market, strategies=sorted(wanted)))
    if 'R20' in selected:
        calendar = args.calendar if args.calendar.is_absolute() else root/args.calendar
        manifest = calendar.with_suffix('.json')
        if calendar.exists() and manifest.exists():
            calendar_audit = json.loads(manifest.read_text(encoding='utf-8'))
            if (calendar_audit.get('status') != 'COMPLETE_VERIFIED_FOR_CACHED_REQUEST'
                    or calendar_audit.get('csv_sha256') != digest(calendar)
                    or calendar_audit.get('request_start') != '2021-10-14T00:00:00Z'
                    or calendar_audit.get('request_end_exclusive') != '2026-10-14T00:00:00Z'):
                raise ValueError('Official calendar manifest/hash/request mismatch')
            if len(pd.read_csv(calendar)) != calendar_audit.get('rows'):
                raise ValueError('Official calendar manifest row count mismatch')
            from reversal_events import build_r20
            candidates['R20'] = build_r20(market, calendar)
        else:
            unavailable['R20'] = 'Complete verified official BLS event calendar unavailable; dates were not invented'
    # Always retain the unchanged original as a clearly labeled payoff control.
    candidates['S08'] = build_s08(market)
    output.mkdir(parents=True)
    configs = {sid: candidate['config'] for sid, candidate in candidates.items()}
    export_json(output/'strategy_configs.json', configs)
    if args.prior_board:
        prior = previous_exit_audit(args.prior_board)
        pd.DataFrame(prior).to_csv(output/'first_batch_exit_audit.csv', index=False)
        prior_summary = pd.read_csv(args.prior_board/'performance.csv')
        prior_summary.loc[prior_summary.slippage.eq(.1)].to_csv(output/'first_batch_summary.csv', index=False)
    rows, details, strict, periods = [], {}, [], {}
    for scope in args.periods:
        minute, period = select_period(market['minute'], '2025-01-01' if scope == 'recent' else None,
                                      '2026-10-14' if scope == 'recent' else None)
        coverage = slice_coverage(coverage_all, period) if scope == 'recent' else coverage_all
        dates = set(coverage.loc[coverage.eligible, 'date'].astype(str))
        rejected = int((~coverage.eligible).sum())
        period.update(accepted_mornings=len(dates), candidate_weekdays=len(coverage), excluded_mornings=rejected)
        periods[scope] = period
        folder = output/scope
        for child in ('trades', 'signals', 'marks', 'strict'):
            (folder/child).mkdir(parents=True, exist_ok=True)
        coverage.to_csv(folder/'coverage.csv', index=False)
        coverage.loc[~coverage.eligible].to_csv(folder/'excluded_days.csv', index=False)
        data = ExecutionData(minute)
        print(f'{scope}: {len(dates)}/{len(coverage)} complete mornings; fresh $25000 account', flush=True)
        for sid, original in candidates.items():
            candidate = slice_candidate(original, period) if scope == 'recent' else dict(original)
            candidate.pop('_execution_cache', None)
            candidate['signals'].to_csv(folder/'signals'/f'{sid}-theoretical.csv', index_label='prospective_fill_time')
            if 'signal_audit' in candidate:
                candidate['signal_audit'].to_csv(folder/'signals'/f'{sid}-audit.csv', index_label='prospective_fill_time')
            for mode in ('research', 'protected'):
                result = run_candidate(data, candidate, mode=mode, risk_policy=policy if mode == 'protected' else None)
                eid = f'{scope}-{sid}-strict-{mode}-s01'
                record = dict(experiment_id=eid, period=scope, strategy=sid, mode='strict_'+mode, slippage=.1,
                              status=result['status'], error=result['error'], **trade_metrics(result['trades']),
                              final_equity=result['final_equity'], max_marked_drawdown=result['max_marked_drawdown'],
                              breached=bool(result['breach']), permanent_stop=result['permanently_disabled'],
                              last_processed=result['last_processed'], open_position=result['open_position'],
                              risk_profile=args.risk_profile if mode == 'protected' else 'fixed_one_contract',
                              diagnostics=result['diagnostics'])
                strict.append(record)
                pd.DataFrame(result['trades']).to_csv(folder/'strict'/f'{eid}.csv', index=False)
                print(f'{eid}: {result["status"]}; {len(result["trades"])} trades', flush=True)
            for slip in ((.1, .3, .6) if sid == 'R20' else (.1, .2, .3)):
                for mode in ('research', 'protected'):
                    eid = f'{scope}-{sid}-{mode}-s{round(slip*10):02d}'
                    result = run_candidate(data, candidate, mode=mode, slippage=slip, eligible_dates=dates,
                                           risk_policy=policy if mode == 'protected' else None,
                                           capture_path=mode == 'research')
                    row = summarize(sid, candidate, result, mode, slip, dates, rejected, eid)
                    row.update(period=scope, name=NAMES[sid], **net_metrics(result['trades']),
                               validation_scope='Full predefined validation window' if scope == 'full' else 'Partial intersection with recent execution period',
                               validation_start_effective=max(period['start_inclusive'], pd.Timestamp(SPLITS[1][1], tz='UTC').isoformat()),
                               validation_end_exclusive_effective=min(period['end_exclusive'], pd.Timestamp(SPLITS[1][2], tz='UTC').isoformat()),
                               open_positions=int(result['open_position'] is not None),
                               exit_reasons=dict(pd.Series([t['exit_reason'] for t in result['trades']]).value_counts()),
                               **screen(result['trades'], result['status']))
                    if mode == 'research' and result['status'] == 'completed':
                        row.update(session_uncertainty(result['trades'], result.get('path'), dates))
                        vstart, vend = pd.Timestamp(SPLITS[1][1], tz='UTC'), pd.Timestamp(SPLITS[1][2], tz='UTC')
                        vtrades = [t for t in result['trades'] if vstart <= pd.Timestamp(t['entry_time']) < vend]
                        vdates = {day for day in dates if SPLITS[1][1] <= day < SPLITS[1][2]}
                        vpath = [p for p in result.get('path', []) if vstart <= pd.Timestamp(p['timestamp']) < vend]
                        row.update({'validation_'+key: value for key, value in session_uncertainty(vtrades, vpath, vdates).items()})
                    elif mode == 'protected':
                        row['screening_pass'] = None
                        row['assessment'] = ('INVALID DATA' if result['status'] == 'failed_data' else
                                             'ACCOUNT BREACHED' if result['breach'] else
                                             'ACCOUNT STOPPED' if result['permanently_disabled'] else
                                             'ACCOUNT DIAGNOSTIC — not an independent strategy validation')
                    if sid == 'S08':
                        row['screening_pass'] = None
                        row['assessment'] = '2R CONTROL — reversal hit-rate screen not applicable'
                    rows.append(row)
                    details[eid] = breakdowns(result['trades'])
                    pd.DataFrame(result['trades']).to_csv(folder/'trades'/f'{eid}.csv', index=False)
                    if 'emitted_signals' in result:
                        pd.DataFrame(result['emitted_signals']).to_csv(folder/'signals'/f'{eid}-actual.csv', index=False)
                        pd.DataFrame(result['setup_audit']).to_csv(folder/'signals'/f'{eid}-setup-audit.csv', index=False)
                    if slip == .1:
                        pd.DataFrame(result['marks']).to_csv(folder/'marks'/f'{eid}.csv', index=False)
                    export_json(folder/'trades'/f'{eid}-diagnostics.json',
                                {key: value for key, value in result.items() if key not in ('trades', 'marks', 'path', 'emitted_signals', 'setup_audit')})
                    print(f'{eid}: {row["status"]}, {row["trades"]} trades, ${row["net_pnl"]:.2f}, win {row["win_rate"]}', flush=True)
            for row in rows:
                if row['period'] == scope and row['strategy'] == sid:
                    row['trades_file'] = f'{scope}/trades/{row["experiment_id"]}.csv'
        for sid, reason in unavailable.items():
            for mode in ('research', 'protected'):
                rows.append(dict(experiment_id=f'{scope}-{sid}-{mode}-not-run', period=scope,
                                 strategy=sid, name=NAMES[sid], mode=mode, slippage=.1, status='not_run',
                                 trades=0, net_pnl=None, win_rate=None, profit_factor=None,
                                 assessment='NOT RUN', error=reason))
    metadata = dict(data_audit=market['audit'], evaluation_periods=periods, splits=SPLITS,
                    risk_profile=args.risk_profile, risk_policy=policy.settings(), strategy_configs=configs,
                    candidate_diagnostics={sid: candidate['diagnostics'] for sid, candidate in candidates.items()},
                    unavailable=unavailable, calendar_audit=calendar_audit, baseline_target_r=1., s08_control_target_r=2.,
                    costs={'commission_per_contract_per_side': 1., 'baseline_slippage_per_side': .1,
                           'price_only_stress_slippage_per_side': [.2, .3],
                           'R20_stress_slippage_per_side': [.3, .6], 'dollars_per_point': 10., 'tick': .1},
                    screening={'period': '2024-10-14 inclusive to 2025-10-14 exclusive UTC, reused validation',
                               'target': 'Net win rate >50%, positive net dollars and mean net R; below100validation trades low sample',
                               'optimization': 'No parameter sweeps, target changes, combinations or risk relaxation',
                               'deployment': 'No candidate validated for deployment; fresh future evidence still required'},
                    assumptions=[
                        'Each period/scenario is one separately declared fresh account; there are no resets within a run.',
                        'Full verified past bars warm indicators. Prospective fills use source availability and exact native minute opens.',
                        'Actual adverse fill and rounded stop determine minimum0.5priorATR risk and 1R target-room eligibility.',
                        'R14 arms only while flat using a fresh causal event processor per account/cost scenario; theoretical all-flat intents differ from actual emissions.',
                        'Events and one-attempt rules are consumed even when entry execution or affordability rejects a trigger.',
                        'Coverage requires all721 same-contract eligible minute opens02:00..14:00NY. Selection is retrospective and can bias results; holidays/early-close verification unresolved.',
                        'All allowed entries/holds finish before14NY under these clock specifications; no holiday prices or news exclusions are invented.',
                        'Targets are assumed touch fills; stop-first ordering and gap slippage are conservative OHLC assumptions, not measured tick fills.',
                        'Wilson95% intervals use completed net wins including all time/risk exits and breakevens; correlated trades make binomial intervals optimistic.',
                        'Bootstrap2000 iid NY-session blocks include eligible zero days; modeled intraday path order is preserved for research drawdown. Serial dependence and model-selection correction are absent.',
                        'Protected accounts are not bootstrapped because resampling trades does not recreate chronological sizing/protection decisions.',
                        'The full historical cache and final year were previously inspected. Splits and recent tests reuse history, not untouched holdouts.',
                        'R20 uses verified official release archives, not first-Friday rules; stress scenarios are assumptions rather than observed event spreads.',
                        'Account target and loss-floor diagnostics are existing simulation rules, not verified firm qualification or payout compliance.'],
                    strict_audits_file='strict_audits.csv', runtime_seconds=time.perf_counter()-started,
                    software_versions={'numpy': np.__version__, 'pandas': pd.__version__}, implementation_sha256=source_hashes)
    pd.DataFrame(strict).to_csv(output/'strict_audits.csv', index=False)
    export_json(output/'strict_audits.json', strict)
    write_report(output, rows, details, metadata)
    ledger = pd.read_csv(output/'experiment_ledger.csv')
    pd.concat([ledger, pd.DataFrame(strict)], ignore_index=True).to_csv(output/'experiment_ledger.csv', index=False)
    pd.DataFrame([row for row in rows if row['mode'] == 'research' and row['slippage'] == .1]).to_csv(output/'screening.csv', index=False)
    print(f'REPORT {output/"dashboard.html"}; {time.perf_counter()-started:.1f}s', flush=True)


if __name__ == '__main__':
    main()
