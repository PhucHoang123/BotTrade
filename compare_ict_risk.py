"""Compare original and protected ICT on identical complete cached windows."""
import argparse
import json
from pathlib import Path
from collections import Counter
from ict_backtest import run_ict_backtest,local_time
from position_risk import RiskPolicy
from research_ict_history import select_complete_windows,dollar_trades,summary,write_csv,table
from main import load_candles


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('data/databento/MGC_v_0_20211014_20261014/candles.csv'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    policy=RiskPolicy()
    print('Checking strict protected run on unfiltered candles...',flush=True)
    raw=load_candles(args.data)
    try:
        strict=run_ict_backtest(raw,unlimited_entries=True,risk_policy=policy)
        strict_status=dict(status='completed or stopped by risk policy',metrics=summary(dollar_trades(strict)),risk={k:v for k,v in strict['risk'].items() if k!='timeline'},diagnostics=strict['diagnostics'])
    except ValueError as exc:
        strict_status=dict(status='FAILED: no valid unfiltered performance result',error=str(exc))
    del raw
    print('Selecting the same complete windows as the previous test...',flush=True)
    candles,coverage=select_complete_windows(args.data)
    write_csv(args.output/'coverage.csv',coverage)
    write_csv(args.output/'excluded_windows.csv',[c for c in coverage if not c['eligible']],list(coverage[0]))
    results=[]
    models={}
    for name,kwargs in [('Original one-entry account',{}),('Protected dynamic-size account',dict(unlimited_entries=True,risk_policy=policy))]:
        print('Running',name,flush=True)
        result=run_ict_backtest(candles,**kwargs)
        trades=dollar_trades(result)
        metrics=summary(trades)
        metrics.update(model=name,max_marked_drawdown=round(result['risk']['max_marked_drawdown'],2),
                       final_equity=round(result['risk']['final_marked_equity'],2),breached=result['risk']['breach'] is not None,
                       permanently_disabled=result['diagnostics']['permanently_disabled'],
                       last_processed=result['risk']['timeline'][-1]['timestamp'],
                       skipped_risk=result['diagnostics']['skipped_risk'])
        first_pass=next((r['timestamp'] for r in result['risk']['timeline'] if r['equity']>=26250),None)
        metrics['first_close_equity_at_1250_profit']=first_pass
        results.append(metrics)
        key='protected' if kwargs else 'original'
        models[key]=dict(metrics=metrics,risk={k:v for k,v in result['risk'].items() if k!='timeline'},diagnostics=result['diagnostics'])
        fields=['entry_time','exit_time','direction','session','quantity','risk_budget','planned_stop_loss','entry_price','exit_price','stop','target','exit_reason','gross_dollars','commission_dollars','net_dollars']
        write_csv(args.output/(key+'_trades.csv'),trades,fields)
        if kwargs:
            write_csv(args.output/'protected_equity.csv',result['risk']['timeline'],['timestamp','equity','worst_observed_equity','loss_threshold','remaining_allowance'])
            events=result['diagnostics']['protection_events']
            write_csv(args.output/'protection_events.csv',events,['timestamp','reason','equity','threshold'])
            by_session=[dict(session=session,**summary([t for t in trades if t['session']==session])) for session in ('London','NY')]
            by_year=[dict(year=year,**summary([t for t in trades if local_time(t['entry_time']).year==year])) for year in range(2021,2027)]
            size_distribution=dict(sorted(Counter(t['quantity'] for t in trades).items()))
            write_csv(args.output/'protected_yearly.csv',by_year)
            write_csv(args.output/'protected_sessions.csv',by_session)
            # Verify sizing and dollar accounting on every actual filled trade.
            for t in trades:
                assert 1<=t['quantity']<=policy.max_contracts
                assert t['planned_stop_loss']<=t['risk_budget']+1e-7
                assert abs(t['net_dollars']-(t['net_profit']*10-2)*t['quantity'])<1e-7
            assert abs(25000+sum(t['net_dollars'] for t in trades)-result['risk']['final_marked_equity'])<1e-6
            models[key]['yearly']=by_year
            models[key]['sessions']=by_session
            models[key]['quantity_distribution']=size_distribution
            models[key]['verified_trade_count']=len(trades)
    payload=dict(settings=policy.settings(),unlimited_entries=True,one_position_at_a_time=True,
                 strict_unfiltered_protected=strict_status,
                 coverage=dict(candidate_windows=len(coverage),eligible_windows=sum(c['eligible'] for c in coverage),excluded_windows=sum(not c['eligible'] for c in coverage)),
                 comparison=results,models=models,
                 limitations=[
                     'Only complete-window subset is comparable. Coverage is selected retrospectively and can bias results; skipped windows are not zero-P/L observations.',
                     'Risk policy is fixed from user-approved settings, not optimized. This is a changed strategy and previous historical results are not a fresh holdout.',
                     'Daily loss is bot policy measured from futures-session starting equity; it resets at the next observed futures-session boundary. Account shutdown is permanent.',
                     'Unlimited means no entry-count cap, one position at a time, fresh setups only, subject to risk budget and protective locks.',
                     'Planned stop risk includes stop distance, round-trip commissions and assumed exit slippage; entry slippage is included in fill-to-stop distance.',
                     'No trading if one contract cannot fit. Contract cap 20; margin and platform limits are not separately modeled.',
                     'Gaps, worse-than-assumed slippage, execution failure and missing data prevent any never-blow guarantee. A simulated no-breach is not a guarantee.',
                     'No automatic account resets. If permanently stopped, later years are untraded, not validated. Observed $1250 equity profit is not verified evaluation passing.',
                     'No news/holiday filters, payouts or broker connections. No paid data API requests.'
                 ])
    (args.output/'summary.json').write_text(json.dumps(payload,indent=2,allow_nan=False),encoding='utf-8')
    import html
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Protected ICT comparison</title><style>body{font:16px system-ui;max-width:1250px;margin:32px auto;padding:20px;background:#101827;color:#e2e8f0}table{border-collapse:collapse}th,td{padding:10px;border-bottom:1px solid #475569;text-align:right;white-space:nowrap}.scroll{overflow:auto}pre{white-space:pre-wrap}li{margin:12px 0}</style><h1>ICT: dynamic sizing and protective risk controls</h1><p>Cached 2021-10-14 through 2026-10-13; complete-window subset only. Protection is not a never-blow guarantee.</p>'''
    page+='<h2>Settings</h2>'+table([policy.settings()])+'<h2>Coverage</h2>'+table([payload['coverage']])
    page+='<h2>Account comparison</h2>'+table(results)
    page+='<h2>Protected session results</h2>'+table(models['protected']['sessions'])
    page+='<h2>Protected yearly results</h2>'+table(models['protected']['yearly'])
    page+='<h2>Position sizes</h2><pre>'+html.escape(json.dumps(models['protected']['quantity_distribution'],indent=2))+'</pre>'
    page+='<h2>Risk events and status</h2><pre>'+html.escape(json.dumps(models['protected']['diagnostics'],indent=2))+'</pre>'
    page+='<h2>Strict unfiltered attempt</h2><pre>'+html.escape(json.dumps(strict_status,indent=2))+'</pre>'
    page+='<h2>Limitations</h2><ul>'+''.join('<li>'+html.escape(v)+'</li>' for v in payload['limitations'])+'</ul></html>'
    (args.output/'report.html').write_text(page,encoding='utf-8')
    print(json.dumps(payload,indent=2),flush=True)


if __name__=='__main__':main()
