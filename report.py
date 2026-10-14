"""Saved dollar-denominated reports around the existing SMA engine."""
import argparse
import csv
import html
import json
from datetime import datetime, timezone
from pathlib import Path
from main import load_candles
from account_backtest import run_account_backtest
from strategies import STRATEGIES


def build_report(candles, window=3, quantity=1, commission=1.0, slippage=0.1, strategy="sma", bar_minutes=1, risk_policy=None):
    result = run_account_backtest(candles, window=window, quantity=quantity, commission=commission, slippage=slippage, strategy=strategy, bar_minutes=bar_minutes, risk_policy=risk_policy)
    trades = []
    balance = peak = 25000.0
    drawdown = 0.0
    equity = [{'timestamp': 'Start', 'balance': balance}]
    daily = {}
    for trade in result['trades']:
        trade_quantity = trade.get('quantity', quantity)
        gross = (trade['exit_price'] - trade['entry_price']) * trade.get('side', 1) * 10 * trade_quantity
        fees = commission * 2 * trade_quantity
        net = gross - fees
        item = dict(trade, gross_dollars=gross, commission_dollars=fees, net_dollars=net)
        trades.append(item)
        balance += net
        peak = max(peak, balance)
        drawdown = max(drawdown, peak - balance)
        equity.append({'timestamp': trade['exit_time'], 'balance': balance})
        day = trade['exit_time'][:10]
        daily[day] = daily.get(day, 0) + net
    position = result['open_position']
    unrealized = 0.0 if position is None else position['unrealized_profit'] * 10 * quantity
    open_entry_fee = 0.0 if position is None else commission * quantity
    payload = {
        'settings': {'bar_minutes': bar_minutes, 'strategy': strategy, 'symbol': 'MGC', 'window': window if strategy == 'sma' else None, 'quantity': quantity,
                     'dollars_per_point': 10, 'commission_per_side_dollars': commission,
                     'slippage_points_per_side': slippage},
        'risk': result['risk'],
        'trades': trades, 'equity': equity, 'daily_realized': daily,
        'realized_net': balance - 25000, 'closed_trade_balance': balance,
        'closed_trade_max_drawdown': drawdown,
        'win_rate': 100 * sum(t['net_dollars'] > 0 for t in trades) / len(trades) if trades else None,
        'open_position': position, 'unrealized_gross': unrealized,
        'marked_balance_after_entry_fee': balance + unrealized - open_entry_fee,
        'pending_order': result['pending_order'],
        'limitations': [
            'Research example strategy; no profitability claim.',
            'Drawdown chart samples completed trades only, not intrabar or full marked equity.',
            'Risk audit uses candle-open timestamps, New York sessions starting 18:00; naive times assumed New York. Last observed session close proxies EOD; incomplete sessions may be inaccurate.',
            'Risk audit checks long-position lows, fills and fees. High-before-low assumes conservative drawdown; exact intrabar order and breach time are unknown.',
            'Simulation halts on first breach. Candle-low liquidation uses the low minus slippage, a conservative estimate; actual intrabar fills and timing are unknown.',
            'Positions close at the first observed bar open at/after 16:45 New York time; entries resume at 18:00. Holidays and early closes, DLL and payouts remain unimplemented. Require one-minute data around cutoff; missing cutoff bars while exposed are rejected.',
            'Commission is a user-supplied assumption, not a verified broker fee.',
            'Daily realized results group by CSV exit date; not exchange session dates.',
            'Open-position mark excludes future exit commission and slippage.',
        ],
    }

    if strategy in ('ict','ict_protected'):
        payload['diagnostics'] = result['diagnostics']
        payload['settings']['windows_new_york'] = {'London': ['02:00','05:00'], 'NY': ['07:00','10:00']}
        payload['settings']['reward_risk'] = 2
        payload['settings']['sweep_lookback'] = 20
        payload['settings']['structure_lookback'] = 5
        payload['settings']['setup_expiry_bars'] = 10
        payload['limitations'] = [
            'Mechanical ICT-inspired proxy, not discretionary ICT or a profitability claim.',
            'Entry follows a completed retracement confirmation at next open, not an assumed limit fill.',
            'Both directions; one MGC contract and at most one trade per New York window/date.',
            'Stop first when stop and target touch in the same bar. Gaps use adverse open fills; target fills subtract slippage.',
            'Marked drawdown uses a conservative OHLC path; ticks and exact order are unknown.',
            'Missing minutes or contract changes while exposed are rejected; flat gaps reset setup history.',
            'No holiday/news filters, payouts, DLL or pre-breach protective kill switch.',
            'Account stops permanently at first loss-limit breach; later dates are not simulated.',
            'One-day data is a debugging run, not strategy validation.',
        ]
    if strategy == 'ict_protected':
        payload['settings']['quantity'] = 'dynamic'
        payload['settings']['risk_policy'] = result['diagnostics']['risk_policy']
        payload['settings']['max_entries_per_window'] = None
        payload['limitations'] = [line for line in payload['limitations'] if 'one MGC contract' not in line and 'pre-breach' not in line]
        payload['limitations'] += [
            'Dynamic integer MGC size from equity, remaining account allowance and daily room; fees/slippage included in planned stop risk.',
            'Unlimited fresh setups while flat; one position at a time. Daily stop resets at futures session change; trading stays disabled after an account safety stop.',
            'Protective stops cannot guarantee account survival: gaps, slippage and execution failures can overshoot. Missing exposed data remains an error.',
            'Daily cap and account buffer are bot policies, not verified Lucid DLL or payout rules.'
        ]
    return payload



def save_report(report, folder):
    folder.mkdir(parents=True, exist_ok=False)
    (folder / 'result.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    for filename, rows, fields in (
        ('trades.csv', report['trades'], ['entry_time','exit_time','entry_price','exit_price','quantity','risk_budget','planned_stop_loss','direction','session','stop','target','exit_reason','gross_dollars','commission_dollars','net_dollars']),
        ('equity.csv', report['equity'], ['timestamp','balance']),
        ('risk.csv', report['risk']['timeline'], ['timestamp','equity','worst_observed_equity','loss_threshold','remaining_allowance']),
        ('daily.csv', [{'date': k, 'net_dollars': v} for k,v in report['daily_realized'].items()], ['date','net_dollars']),
    ):
        with (folder / filename).open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
            w.writeheader()
            w.writerows(rows)
    values = [r['balance'] for r in report['equity']]
    low, high = min(values), max(values)
    spread = max(high-low, 1)
    points = ' '.join(f'{20+i*760/max(len(values)-1,1):.1f},{180-(v-low)*150/spread:.1f}' for i,v in enumerate(values))
    rows = ''.join('<tr>'+''.join(f'<td>{html.escape(str(t[k]))}</td>' for k in ('entry_time','exit_time','net_dollars'))+'</tr>' for t in report['trades'])
    warnings = ''.join(f'<li>{html.escape(s)}</li>' for s in report['limitations'])
    page = f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>Backtest report</title>
<style>body{{font:16px system-ui;max-width:1000px;margin:40px auto;padding:20px;background:#101827;color:#e2e8f0}}table{{border-collapse:collapse;width:100%}}td,th{{text-align:left;padding:12px;border-bottom:1px solid #475569}}svg{{width:100%;background:#1e293b}}li{{margin:8px 0}}</style>
<h1>MGC {html.escape(report["settings"]["strategy"].upper())} backtest</h1><p>Data: {html.escape(report['data_file'])} | {html.escape(report['data_label'])}</p>
<p>Settings: {html.escape(str(report['settings']))}</p>
<h2>Results</h2><p>Completed trades: {len(report['trades'])} | Net realized: ${report['realized_net']:.2f} | Closed-trade max drawdown: ${report['closed_trade_max_drawdown']:.2f}</p>
<p>Win rate: {report['win_rate']}% | Open gross P/L: ${report['unrealized_gross']:.2f} | Marked balance after entry fee: ${report['marked_balance_after_entry_fee']:.2f}</p>
<h2>Balance after completed trades</h2><p>Range: ${low:.2f} to ${high:.2f}; horizontal axis is completed trade count.</p>
<svg viewBox="0 0 800 200" role="img" aria-label="Closed trade balance"><polyline points="{points}" fill="none" stroke="#38bdf8" stroke-width="3"/></svg>
<h2>Lucid 25K drawdown audit</h2><p>{html.escape(report["risk"]["status"])}</p><p>Loss threshold: ${report["risk"]["loss_threshold"]:.2f} | Remaining allowance: ${report["risk"]["remaining_allowance"]:.2f} | Conservative marked drawdown: ${report["risk"]["max_marked_drawdown"]:.2f}</p><p>First breach: {html.escape(str(report["risk"]["breach"]))}</p><h2>Trades</h2><table><tr><th>Entry</th><th>Exit</th><th>Net USD</th></tr>{rows}</table>
<h2>Scope and limitations</h2><ul>{warnings}</ul></html>'''
    (folder / 'report.html').write_text(page, encoding='utf-8')


def main():
    base = Path(__file__).parent
    p = argparse.ArgumentParser(description='Generate a saved MGC research report')
    p.add_argument('--data', type=Path, default=base/'data'/'sample_prices.csv')
    p.add_argument('--strategy', choices=sorted([*STRATEGIES, 'ict', 'ict_protected']), default='sma')
    p.add_argument('--bar-minutes', type=int, default=1, help='Expected candle interval; use 5 for the invented sample CSV')
    p.add_argument('--window', type=int, default=3)
    p.add_argument('--quantity', type=int, default=1)
    p.add_argument('--commission', type=float, default=1.0, help='Assumed USD per contract per side')
    p.add_argument('--slippage', type=float, default=0.1, help='Price points per side')
    p.add_argument('--data-label', default='Unverified input; bundled sample_prices.csv is invented')
    p.add_argument('--equity-risk-percent',type=float,help='Protected ICT: percent of current equity; default 0.25')
    p.add_argument('--allowance-risk-percent',type=float,help='Protected ICT: percent of remaining allowance; default 5')
    p.add_argument('--daily-loss',type=float,help='Protected ICT bot daily cap in USD; default 100')
    p.add_argument('--account-buffer',type=float,help='Protected ICT safety allowance in USD; default 200')
    p.add_argument('--max-contracts',type=int,help='Protected ICT maximum MGC contracts; default 20')
    args = p.parse_args()
    try:
        overrides = {}
        for field,value in [('equity_fraction',args.equity_risk_percent),('allowance_fraction',args.allowance_risk_percent),
                            ('daily_loss',args.daily_loss),('account_buffer',args.account_buffer),('max_contracts',args.max_contracts)]:
            if value is not None:
                overrides[field]=value/100 if field.endswith('_fraction') else value
        if overrides and args.strategy!='ict_protected':
            raise ValueError('Risk options require --strategy ict_protected')
        policy=None
        if args.strategy=='ict_protected':
            from position_risk import RiskPolicy
            policy=RiskPolicy(**overrides)
        report = build_report(load_candles(args.data), args.window, args.quantity, args.commission, args.slippage, strategy=args.strategy, bar_minutes=args.bar_minutes, risk_policy=policy)
    except (ValueError, KeyError, OSError) as exc:
        p.error(str(exc))
    report['data_file'] = str(args.data.resolve())
    report['data_label'] = args.data_label
    folder = base/'outputs'/datetime.now(timezone.utc).strftime('run-%Y%m%dT%H%M%S%fZ')
    save_report(report, folder)
    print(f"Realized net: ${report['realized_net']:.2f}")
    print(f"Open report: {folder / 'report.html'}")


if __name__ == '__main__':
    main()
