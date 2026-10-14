"""Run fixed ICT rules on cached history, with explicit coverage exclusions."""
import argparse
import csv
import html
import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from ict_backtest import local_time, WINDOWS, run_ict_backtest
from main import load_candles
from audit_history import audit_file


def select_complete_windows(path):
    buckets = defaultdict(list)
    first = last = None
    with path.open(newline='',encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            stamp=local_time(row['timestamp'])
            first=first or stamp
            last=stamp
            if stamp.weekday() >= 5: continue
            minute=stamp.hour*60+stamp.minute
            for name,(start,end) in WINDOWS.items():
                if start-20 <= minute <= end:
                    buckets[(stamp.date().isoformat(),name)].append(row)
    if first is None: raise ValueError('No candles')
    selected, coverage=[],[]
    day=first.date()
    while day <= last.date():
        if day.weekday() < 5:
            for name,(start,end) in WINDOWS.items():
                begin=first.replace(year=day.year,month=day.month,day=day.day,hour=start//60,minute=start%60,second=0,microsecond=0)
                end_stamp=begin+timedelta(minutes=end-start)
                if end_stamp < first or begin > last:
                    continue
                key=(day.isoformat(),name)
                rows=buckets.get(key,[])
                expected=end-start+21
                minutes=[local_time(r['timestamp']).hour*60+local_time(r['timestamp']).minute for r in rows]
                contracts={r['instrument_id'] for r in rows}
                complete=(minutes == list(range(start-20,end+1)) and len(contracts)==1)
                reason='complete' if complete else ('contract change' if len(contracts)>1 else 'absent or noncontiguous minutes')
                coverage.append(dict(date=key[0],session=name,eligible=complete,observed=len(rows),required=expected,reason=reason))
                if complete: selected.extend(rows)
        day+=timedelta(days=1)
    return selected,coverage


def dollar_trades(result):
    return [dict(t,gross_dollars=t['net_profit']*10*t.get('quantity',1),commission_dollars=t.get('commission_dollars',2.),net_dollars=t.get('net_dollars',t['net_profit']*10-2.)) for t in result['trades']]


def summary(trades):
    profits=[t['net_dollars'] for t in trades]
    gains=sum(p for p in profits if p>0)
    losses=-sum(p for p in profits if p<0)
    balance=peak=dd=0.
    streak=longest=0
    for p in profits:
        balance+=p;peak=max(peak,balance);dd=max(dd,peak-balance)
        streak=streak+1 if p<0 else 0
        longest=max(longest,streak)
    return dict(trades=len(trades),net_pnl=round(sum(profits),2),win_rate=round(100*sum(p>0 for p in profits)/len(profits),2) if profits else None,
                profit_factor=round(gains/losses,4) if losses else ('inf' if gains else None),
                average_trade=round(sum(profits)/len(profits),2) if profits else None,
                closed_trade_drawdown=round(dd,2),max_consecutive_losses=longest,
                commission_dollars=round(sum(t.get('commission_dollars',2.) for t in trades),2),first_entry=trades[0]['entry_time'] if trades else None,
                last_exit=trades[-1]['exit_time'] if trades else None)


def write_csv(path,rows,fields=None):
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields or list(rows[0]),extrasaction='ignore')
        writer.writeheader();writer.writerows(rows)


def table(rows):
    if not rows:return '<p>No rows</p>'
    keys=list(rows[0])
    return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in keys)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(row[k]))+'</td>' for k in keys)+'</tr>' for row in rows)+'</table></div>'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('data/databento/MGC_v_0_20211014_20261014/candles.csv'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    print('Auditing source structure...',flush=True)
    audit,_=audit_file(args.data)
    print('Running strict unfiltered account simulation...',flush=True)
    raw=load_candles(args.data)
    try:
        strict=run_ict_backtest(raw)
        strict_status=dict(status='completed or stopped at breach',breach=strict['risk']['breach'],metrics=summary(dollar_trades(strict)))
    except ValueError as exc:
        strict_status=dict(status='FAILED: no valid unfiltered performance result',error=str(exc))
    del raw
    print('Selecting complete windows; no filling of missing candles...',flush=True)
    candles,coverage=select_complete_windows(args.data)
    if not candles: raise ValueError('No complete windows')
    write_csv(args.output/'coverage.csv',coverage)
    write_csv(args.output/'excluded_windows.csv',[r for r in coverage if not r['eligible']],list(coverage[0]))
    print('Running research curve (account limit explicitly disabled)...',flush=True)
    research=run_ict_backtest(candles,enforce_account_limit=False)
    trades=dollar_trades(research)
    overall=summary(trades)
    overall['max_marked_drawdown']=round(research['risk']['max_marked_drawdown'],2)
    by_year=[]
    for year in range(2021,2027):
        subset=[t for t in trades if local_time(t['exit_time']).year==year]
        cov=[c for c in coverage if c['date'].startswith(str(year))]
        by_year.append(dict(year=year,eligible_windows=sum(c['eligible'] for c in cov),excluded_windows=sum(not c['eligible'] for c in cov),**summary(subset)))
    by_session=[dict(session=name,**summary([t for t in trades if t['session']==name])) for name in WINDOWS]
    by_month=[]
    for month in sorted({local_time(t['exit_time']).strftime('%Y-%m') for t in trades}):
        by_month.append(dict(month=month,**summary([t for t in trades if local_time(t['exit_time']).strftime('%Y-%m')==month])))
    by_direction=[dict(direction=name,**summary([t for t in trades if t['direction']==name])) for name in ('long','short')]
    for name,rows in [('yearly',by_year),('sessions',by_session),('monthly',by_month),('directions',by_direction)]:
        write_csv(args.output/(name+'.csv'),rows)
    write_csv(args.output/'trades.csv',trades,['entry_time','exit_time','direction','session','entry_price','exit_price','stop','target','exit_reason','gross_dollars','commission_dollars','net_dollars'])
    print('Running complete-window account simulation (stops at breach)...',flush=True)
    account=run_ict_backtest(candles)
    account_trades=dollar_trades(account)
    account_summary=dict(**summary(account_trades),max_marked_drawdown=round(account['risk']['max_marked_drawdown'],2),
                         breach=account['risk']['breach'],loss_threshold=account['risk']['loss_threshold'],
                         final_equity=account['risk']['final_marked_equity'],last_processed=account['risk']['timeline'][-1]['timestamp'])
    write_csv(args.output/'account_trades.csv',account_trades,['entry_time','exit_time','direction','session','entry_price','exit_price','exit_reason','net_dollars'])
    first_pass=next((r['timestamp'] for r in account['risk']['timeline'] if r['equity']>=26250),None)
    account_summary['first_close_sample_at_1250_profit']=first_pass
    account_summary['pass_note']='Equity observation only, not verified Lucid eligibility or completed evaluation.'
    eligible=sum(c['eligible'] for c in coverage)
    notes=[
        'Unfiltered strict simulation failed on an exposed gap; no full-data performance claim.',
        'Research curve uses complete windows only and explicitly disables account loss-limit stopping; it is not a surviving account.',
        'Coverage selection requires every minute from 20-minute warmup through window-end bar with one contract ID. Weekday windows include holidays; absence is listed, not imputed.',
        'This retrospective quality selection uses knowledge of window completeness and can bias results; it is not an implementable live filter. Incomplete windows are not zero-P/L trades.',
        'Complete-window account simulation applies loss-limit stopping to the same subset; skipped windows mean its survival/pass outcome is not a real five-year account result.',
        'Provider dataset degraded flags, holiday calendars and no-trade-minute interpretation remain unresolved. No new data API requests were made.',
        'Frozen ICT-inspired proxy; one MGC contract, $1 per side commission, 0.1-point adverse slippage, 2R target, no news filter or parameter optimization.',
        'OHLC stop-first and drawdown paths are assumptions; these results do not certify live profitability or Lucid rules.'
    ]
    payload=dict(source=str(args.data.resolve()),source_audit=audit,strict_unfiltered=strict_status,
                 coverage=dict(candidate_windows=len(coverage),eligible_windows=eligible,excluded_windows=len(coverage)-eligible,
                               eligible_percent=round(100*eligible/len(coverage),2)),
                 research=overall,yearly=by_year,sessions=by_session,directions=by_direction,
                 account_subset=account_summary,limitations=notes)
    (args.output/'summary.json').write_text(json.dumps(payload,indent=2,allow_nan=False),encoding='utf-8')
    values=[25000.]+[r['equity'] for r in research['risk']['timeline']]
    # Downsample only for display; numeric drawdown uses all observations.
    step=max(1,len(values)//1500); sample=values[::step]+[values[-1]]
    lo,hi=min(values),max(values)
    points=' '.join(f'{i*1000/max(1,len(sample)-1):.2f},{220-(v-lo)*200/max(1,hi-lo):.2f}' for i,v in enumerate(sample))
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ICT five-year coverage-qualified research</title><style>body{font:16px system-ui;max-width:1200px;margin:32px auto;padding:20px;background:#101827;color:#e2e8f0}table{border-collapse:collapse}th,td{padding:10px;border-bottom:1px solid #475569;text-align:right;white-space:nowrap}.scroll{overflow:auto}li{margin:12px 0}svg{width:100%;background:#1e293b}pre{white-space:pre-wrap}</style><h1>ICT MGC: five-year coverage-qualified research</h1>'''
    page+='<p>2021-10-14 through 2026-10-13 UTC. These are subset results, not a valid unfiltered five-year account test.</p>'
    page+='<h2>Coverage</h2>'+table([payload['coverage']])+'<h2>Research totals: account limit disabled</h2>'+table([overall])
    page+=f'<h2>Research marked equity</h2><p>Range ${lo:,.2f}–${hi:,.2f}; observed-bar sequence, display downsampled.</p><svg viewBox="0 0 1000 240" role="img" aria-label="Coverage-qualified research equity"><polyline points="{points}" fill="none" stroke="#38bdf8" stroke-width="2"/></svg>'
    page+='<h2>By year (2021 and 2026 partial)</h2>'+table(by_year)+'<h2>By session</h2>'+table(by_session)+'<h2>By direction</h2>'+table(by_direction)
    page+='<h2>Account simulation on subset</h2><pre>'+html.escape(json.dumps(account_summary,indent=2))+'</pre>'
    page+='<h2>Strict unfiltered attempt</h2><pre>'+html.escape(json.dumps(strict_status,indent=2))+'</pre>'
    page+='<h2>Limitations</h2><ul>'+''.join('<li>'+html.escape(n)+'</li>' for n in notes)+'</ul></html>'
    (args.output/'report.html').write_text(page,encoding='utf-8')
    print(json.dumps(payload,indent=2),flush=True)


if __name__=='__main__': main()
