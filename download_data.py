"""Estimate first; download one MGC expiration only with --download."""
import argparse
import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path


def request_parameters(symbol, start, end):
    if not re.fullmatch(r'MGC[FGHJKMNQUVXZ]\d{1,2}', symbol):
        raise ValueError('Use one MGC expiration, for example MGCZ6; not MGC1!')
    dates = []
    for value in (start, end):
        stamp = datetime.fromisoformat(value.replace('Z', '+00:00'))
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        dates.append(stamp.astimezone(timezone.utc))
    if dates[1] <= dates[0]:
        raise ValueError('End must be after start (end is exclusive)')
    if (dates[1]-dates[0]).total_seconds() > 7*86400:
        raise ValueError('First downloads are limited to 7 days per request')
    return dict(dataset='GLBX.MDP3', schema='ohlcv-1m', stype_in='raw_symbol',
                symbols=[symbol], start=dates[0].isoformat(), end=dates[1].isoformat())


def fetch(client, params, download=False, max_cost=1.0):
    if not math.isfinite(max_cost) or max_cost < 0:
        raise ValueError('max-cost must be finite and nonnegative')
    cost = float(client.metadata.get_cost(**params))
    if not math.isfinite(cost) or cost < 0:
        raise ValueError('Provider returned an invalid cost estimate')
    print(f'Estimated data usage cost: ${cost:.6f} USD (before credits)')
    if not download:
        return cost, None
    if cost > max_cost:
        raise ValueError(f'Estimate exceeds your ${max_cost:.2f} limit; no data requested')
    return cost, client.timeseries.get_range(**params)


def normalize(store):
    frame = store.to_df(price_type='float', pretty_ts=True, tz='UTC').reset_index()
    required = ['ts_event', 'open', 'high', 'low', 'close', 'volume']
    if frame.empty:
        raise ValueError('No candles returned; check symbol and dates')
    if not set(required).issubset(frame.columns):
        raise ValueError('Unexpected response columns')
    if 'instrument_id' in frame and frame['instrument_id'].nunique() != 1:
        raise ValueError('Expected exactly one instrument')
    frame = frame.sort_values('ts_event')
    if frame['ts_event'].duplicated().any():
        raise ValueError('Duplicate candle timestamps')
    for key in ('open', 'high', 'low', 'close'):
        if not frame[key].map(lambda v: math.isfinite(v) and v > 0).all():
            raise ValueError('Invalid candle prices')
    if not ((frame.low <= frame[['open','close']].min(axis=1)) &
            (frame.high >= frame[['open','close']].max(axis=1))).all():
        raise ValueError('Invalid high/low range')
    if not frame.volume.map(lambda v: math.isfinite(v) and v >= 0).all():
        raise ValueError('Invalid volume')
    frame = frame[required].rename(columns={'ts_event':'timestamp'})
    frame['timestamp'] = frame.timestamp.map(lambda v: v.isoformat())
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--symbol', default='MGCZ6')
    parser.add_argument('--start', default='2026-10-05', help='UTC date/time inclusive')
    parser.add_argument('--end', default='2026-10-06', help='UTC date/time exclusive')
    parser.add_argument('--download', action='store_true', help='Request billable data after checking estimate')
    parser.add_argument('--max-cost', type=float, default=1.0, help='Maximum accepted usage estimate in USD')
    args = parser.parse_args()
    try:
        params = request_parameters(args.symbol, args.start, args.end)
        if not os.environ.get('DATABENTO_API_KEY'):
            raise ValueError('DATABENTO_API_KEY is missing; set it in this terminal first')
        import databento as db
        folder = Path(__file__).parent/'data'/'databento'
        name = f"{args.symbol}_{params['start'][:10]}_{params['end'][:10]}_1m"
        output = folder/f'{name}.csv'
        manifest = folder/f'{name}.json'
        if args.download and (output.exists() or manifest.exists()):
            raise ValueError('Output already exists; use the cached CSV instead of downloading again')
        print(f"Request: {args.symbol}, {params['start']} to {params['end']} (UTC, end exclusive)")
        cost, store = fetch(db.Historical(), params, args.download, args.max_cost)
        if store is None:
            print('Estimate only. No candle download. Add --download to the same command to fetch data.')
            return
        frame = normalize(store)
        folder.mkdir(parents=True, exist_ok=True)
        frame.to_csv(output, index=False, mode='x')
        manifest.write_text(json.dumps(dict(provider='Databento', request=params,
            estimated_cost_usd=cost, rows=len(frame), timezone='UTC', timestamp_meaning='bar open',
            downloaded_at=datetime.now(timezone.utc).isoformat()), indent=2), encoding='utf-8')
        print(f'Saved {len(frame)} candles: {output}')
        print(f"Range: {frame.timestamp.iloc[0]} to {frame.timestamp.iloc[-1]}")
    except Exception as exc:
        # Do not print raw SDK exceptions: they may contain request details.
        if isinstance(exc, (ValueError, ImportError, OSError)):
            message = str(exc)
            key = os.environ.get('DATABENTO_API_KEY')
            if key:
                message = message.replace(key, '[REDACTED]')
            parser.exit(1, f'Error: {message}\n')
        parser.exit(1, f'Databento request failed ({type(exc).__name__}). Check key, entitlements, dates and account status.\n')


if __name__ == '__main__':
    main()
