"""Backtest frozen ICT MTF v3 using cached completed context and 1m execution."""
import argparse
import csv
import html
import json
from pathlib import Path
from collections import Counter
from ict_backtest import run_ict_backtest, local_time, trading_window
from mtf_ict import load_context, MtfIctSetup, epoch, verify_execution_source
from position_risk import RiskPolicy
from research_ict_history import select_complete_windows, dollar_trades, summary, write_csv, table
from main import load_candles

FIELDS=['entry_time','exit_time','direction','session','quantity','risk_budget','planned_stop_loss',
        'entry_price','exit_price','stop','target','exit_reason','gross_dollars','commission_dollars','net_dollars',
        'signal_time','sweep_time','liquidity_reference','structure_reference','context_available_at','context_bar_starts']


def save_trades(path,trades):
    rows=[]
    for trade in trades:
        row=dict(trade)
        for field in ('context_available_at','context_bar_starts'):
            if field in row:row[field]=json.dumps(row[field],sort_keys=True)
        rows.append(row)
    write_csv(path,rows,FIELDS)


def metrics(result,name):
    trades=dollar_trades(result)
    timeline=result['risk']['timeline']
    return dict(model=name,**summary(trades),max_marked_drawdown=round(result['risk']['max_marked_drawdown'],2),
                final_equity=round(result['risk']['final_marked_equity'],2),breached=result['risk']['breach'] is not None,
                permanently_disabled=result['diagnostics']['permanently_disabled'],
                first_close_equity_at_1250_profit=next((r['timestamp'] for r in timeline if r['equity']>=26250),None),
                last_processed=timeline[-1]['timestamp'] if timeline else None,
                skipped_risk=result['diagnostics']['skipped_risk'])


def validate_trades(trades,final_equity,series):
    for t in trades:
        assert t['planned_stop_loss']<=t['risk_budget']+1e-7
        assert 1<=t['quantity']<=20
        entry=epoch(t['entry_time']);signal=epoch(t['signal_time']);sweep=epoch(t['sweep_time'])
        assert entry==signal,'Entry must equal next contiguous open after 1m close'
        assert trading_window(local_time(t['entry_time']))[1]==t['session']
        for frame,time in t['context_available_at'].items():
            assert epoch(time)<=signal
            if frame!='5m':assert epoch(time)<=sweep-300
            else:assert epoch(time)<=signal-60
            # Confirm traced records were actually present in the audited context.
            assert epoch(time) in series[frame].times
        q=t['quantity']
        assert abs((t['net_profit']*10-2)*q-t['net_dollars'])<1e-7
    assert abs(25000+sum(t['net_dollars'] for t in trades)-final_equity)<1e-6
    return dict(trades_checked=len(trades),timing_and_costs_reconciled=True,risk_budgets_checked=True)


def main():
    base=Path(__file__).parent
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=base/'data/databento/MGC_v_0_20211014_20261014/candles.csv')
    parser.add_argument('--prepared',type=Path,default=base/'data/databento/MGC_mtf_20211014_20261014/prepared-20261014T235124255739Z')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    print('Loading audited completed higher-timeframe candles...',flush=True)
    series,provenance=load_context(args.prepared)
    execution_source=verify_execution_source(args.data,provenance)
    policy=RiskPolicy()
    print('Attempting strict unfiltered MTF account backtest...',flush=True)
    raw=load_candles(args.data)
    strict_stats={}
    try:
        strict=run_ict_backtest(raw,unlimited_entries=True,risk_policy=policy,
                               setup_factory=lambda:MtfIctSetup(series,strict_stats))
        strict_status=dict(status='completed or stopped by account protection',metrics=metrics(strict,'MTF strict unfiltered'),
                           diagnostics=strict['diagnostics'],setup_counts=strict_stats)
        strict_trades=dollar_trades(strict)
        strict_status['verification']=validate_trades(strict_trades,strict['risk']['final_marked_equity'],series)
        save_trades(args.output/'strict_mtf_trades.csv',strict_trades)
        del strict
    except ValueError as exc:
        strict_status=dict(status='FAILED: no valid unfiltered performance result',error=str(exc),setup_counts=strict_stats)
    del raw
    print('Selecting identical complete-window subset for comparison...',flush=True)
    candles,coverage=select_complete_windows(args.data)
    write_csv(args.output/'coverage.csv',coverage)
    write_csv(args.output/'excluded_windows.csv',[r for r in coverage if not r['eligible']],list(coverage[0]))
    rows=[]
    models={}
    for key,name in [('baseline','Previous protected 1m ICT'),('mtf','New protected MTF ICT')]:
        print('Running',name,flush=True)
        stats={}
        factory=(lambda:MtfIctSetup(series,stats)) if key=='mtf' else None
        result=run_ict_backtest(candles,unlimited_entries=True,risk_policy=policy,setup_factory=factory)
        trades=dollar_trades(result)
        row=metrics(result,name)
        rows.append(row)
        save_trades(args.output/(key+'_trades.csv'),trades)
        yearly=[dict(year=year,**summary([t for t in trades if local_time(t['entry_time']).year==year])) for year in range(2021,2027)]
        sessions=[dict(session=session,**summary([t for t in trades if t['session']==session])) for session in ('London','NY')]
        models[key]=dict(metrics=row,yearly=yearly,sessions=sessions,
                        risk={k:v for k,v in result['risk'].items() if k!='timeline'},diagnostics=result['diagnostics'],
                        setup_counts=stats,quantity_distribution=dict(sorted(Counter(t['quantity'] for t in trades).items())))
        if key=='mtf':
            models[key]['verification']=validate_trades(trades,result['risk']['final_marked_equity'],series)
            write_csv(args.output/'mtf_yearly.csv',yearly)
            write_csv(args.output/'mtf_sessions.csv',sessions)
            write_csv(args.output/'mtf_equity.csv',result['risk']['timeline'],['timestamp','equity','worst_observed_equity','loss_threshold','remaining_allowance'])
    coverage_info=dict(candidate_windows=len(coverage),eligible_windows=sum(r['eligible'] for r in coverage),excluded_windows=sum(not r['eligible'] for r in coverage))
    notes=[
        'Frozen first MTF experiment. No parameter search/tuning. Historical data already examined in earlier strategies; not a fresh out-of-sample validation.',
        'Comparison uses retrospectively complete minute windows; quality flags and this selection are not live filters and can bias results. Exclusions are listed.',
        'Daily bias uses native UTC daily, not New York session daily. Monthly/yearly are not used due to mixed contracts and few samples.',
        'Only completed context with matching current contract is visible. FVG confirmation is strictly after formation and entry is next minute open.',
        'Prepared available_at is theoretical completion, not observed feed arrival. Zero extra processing latency is assumed; historical revisions may matter.',
        'Native hour/day coverage is native-level only. For 5m/15m/4h uncertain child coverage, partial periods and provider-flagged context are rejected conservatively.',
        'Approved risk: smaller of 0.25% equity/5% allowance plus daily/buffer room; $100 daily cap and $200 permanent buffer; no automatic reset.',
        'Stop-first OHLC path, $1/side commission and 0.1-point adverse slippage. Actual gaps/execution failures can still breach; no never-blow guarantee.',
        'Observed close equity reaching $1250 profit is a diagnostic, not verified Lucid evaluation passing. No margin/payout/holiday/news modeling.',
        'No new paid data requests, broker connections, live orders or commits.'
    ]
    payload=dict(strategy='ICT MTF v3',risk_policy=policy.settings(),execution_source=execution_source,context_provenance=provenance,
                 strict_unfiltered=strict_status,coverage=coverage_info,comparison=rows,models=models,limitations=notes)
    (args.output/'summary.json').write_text(json.dumps(payload,indent=2,allow_nan=False),encoding='utf-8')
    viewkeys=['model','trades','net_pnl','win_rate','profit_factor','average_trade','max_marked_drawdown','final_equity','breached','permanently_disabled','last_exit','skipped_risk']
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ICT multi-timeframe experiment</title><style>body{font:16px system-ui;background:#101827;color:#e2e8f0;max-width:1300px;margin:32px auto;padding:20px}table{border-collapse:collapse}th,td{padding:10px;border-bottom:1px solid #475569;text-align:right;white-space:nowrap}.scroll{overflow:auto}pre{white-space:pre-wrap}li{margin:12px 0}</style><h1>ICT MTF v3: frozen first experiment</h1><p>Cached October 14, 2021â€“October 13, 2026. Protected account simulation; history reused from prior research.</p>'''
    page+='<h2>Performance on identical complete windows</h2>'+table([{k:r[k] for k in viewkeys} for r in rows])
    page+='<h2>Coverage</h2>'+table([coverage_info])+'<h2>MTF session results</h2>'+table(models['mtf']['sessions'])
    page+='<h2>MTF annual results</h2>'+table(models['mtf']['yearly'])
    page+='<h2>Strict full-data attempt</h2><pre>'+html.escape(json.dumps(strict_status,indent=2))+'</pre>'
    page+='<h2>MTF setup counts and account state</h2><pre>'+html.escape(json.dumps(dict(setup_counts=models['mtf']['setup_counts'],risk=models['mtf']['risk'],diagnostics=models['mtf']['diagnostics']),indent=2))+'</pre>'
    page+='<h2>Limitations</h2><ul>'+''.join('<li>'+html.escape(n)+'</li>' for n in notes)+'</ul></html>'
    (args.output/'report.html').write_text(page,encoding='utf-8')
    print(json.dumps(dict(strict_unfiltered=strict_status,coverage=coverage_info,comparison=rows,mtf=models['mtf']),indent=2),flush=True)


if __name__=='__main__':main()
