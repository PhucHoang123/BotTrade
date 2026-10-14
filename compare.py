"""Compare SMA windows on one cached dataset; never calls a data API."""
import argparse
import csv
import html
import json
from datetime import datetime, timezone
from pathlib import Path
from main import load_candles
from report import build_report


FIELDS = ['strategy', 'window', 'trades', 'net_pnl', 'win_rate', 'profit_factor',
          'avg_trade', 'max_marked_drawdown', 'breached', 'open_position',
          'marked_pnl', 'candles_processed', 'last_processed']


def metrics(report):
    profits = [t['net_dollars'] for t in report['trades']]
    gains = sum(p for p in profits if p > 0)
    losses = -sum(p for p in profits if p < 0)
    # None means undefined: distinguish no losses from no trades in display.
    factor = gains / losses if losses else ('inf' if gains else None)
    timeline = report['risk']['timeline']
    return dict(strategy=report['settings']['strategy'], window=report['settings']['window'],
                trades=len(profits), net_pnl=report['realized_net'], win_rate=report['win_rate'],
                profit_factor=factor, avg_trade=sum(profits)/len(profits) if profits else None,
                max_marked_drawdown=report['risk']['max_marked_drawdown'],
                breached=report['risk']['breach'] is not None,
                open_position=report['open_position'] is not None,
                marked_pnl=report['marked_balance_after_entry_fee']-25000,
                candles_processed=len(timeline), last_processed=timeline[-1]['timestamp'] if timeline else None)


def display(value):
    if value is None:
        return 'N/A'
    if isinstance(value, bool):
        return 'Yes' if value else 'No'
    if isinstance(value, float):
        return f'{value:.2f}'
    return str(value)


def compare(candles, windows, quantity=1, commission=1.0, slippage=0.1):
    if not windows or len(set(windows)) != len(windows):
        raise ValueError('Provide at least one window, without duplicates')
    reports = [build_report(candles, window=w, quantity=quantity, commission=commission,
                            slippage=slippage, strategy='sma') for w in windows]
    return [metrics(r) for r in reports], reports


def save_comparison(rows, reports, folder, source, label):
    folder.mkdir(parents=True, exist_ok=False)
    with (folder/'comparison.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    payload = dict(data_file=str(source), data_label=label, metrics=rows, runs=reports)
    (folder/'comparison.json').write_text(json.dumps(payload, indent=2, allow_nan=False), encoding='utf-8')
    notes = ('Net P/L, win rate, average trade and profit factor use completed trades after costs. '
             'Marked P/L includes open positions and entry fees, but excludes future exit costs. '
             'Marked drawdown uses the conservative high-before-low candle assumption. '
             'Breached runs stop early; compare candles processed and last timestamp. '
             'Profit factor is winning net dollars / absolute losing net dollars; inf means wins with no losses; N/A means neither. '
             'One dataset is exploratory, not out-of-sample validation. Holiday schedules, DLL and payout rules are not enforced.')
    header = ''.join(f'<th>{html.escape(k)}</th>' for k in FIELDS)
    body = ''.join('<tr>'+''.join(f'<td>{html.escape(display(row[k]))}</td>' for k in FIELDS)+'</tr>' for row in rows)
    page = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Backtest comparison</title>
<style>body{{font:15px system-ui;background:#101827;color:#e2e8f0;margin:32px}}.scroll{{overflow:auto}}table{{border-collapse:collapse}}th,td{{padding:12px;text-align:right;border-bottom:1px solid #475569;white-space:nowrap}}th{{background:#1e293b}}p{{max-width:1100px;line-height:1.6}}</style>
<h1>MGC SMA performance comparison</h1><p>{html.escape(str(source))}<br>{html.escape(label)}</p><p>Settings: {html.escape(str(reports[0]['settings'])) if reports else ''} (window varies per row)</p>
<div class="scroll"><table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div><p>{html.escape(notes)}</p></html>'''
    (folder/'comparison.html').write_text(page, encoding='utf-8')


def main():
    base = Path(__file__).parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--windows', nargs='+', type=int, default=[3, 5, 10, 20])
    p.add_argument('--quantity', type=int, default=1)
    p.add_argument('--commission', type=float, default=1.0)
    p.add_argument('--slippage', type=float, default=0.1)
    p.add_argument('--data-label', default='Unverified input; confirm data provenance')
    args = p.parse_args()
    try:
        rows,reports = compare(load_candles(args.data), args.windows, args.quantity, args.commission, args.slippage)
        folder = base/'outputs'/datetime.now(timezone.utc).strftime('comparison-%Y%m%dT%H%M%S%fZ')
        save_comparison(rows,reports,folder,args.data.resolve(),args.data_label)
    except (ValueError,KeyError,OSError) as exc:
        p.error(str(exc))
    columns = ['window','trades','net_pnl','win_rate','profit_factor','max_marked_drawdown','breached','candles_processed']
    print(' | '.join(columns))
    for row in rows:
        print(' | '.join(display(row[k]) for k in columns))
    print(f'Open comparison: {folder / "comparison.html"}')


if __name__ == '__main__':
    main()
