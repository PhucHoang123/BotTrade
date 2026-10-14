"""OHLC risk audit. Does not place orders or simulate liquidation fills."""
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


def session_key(timestamp):
    stamp = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
    if stamp.tzinfo is not None:
        try:
            stamp = stamp.astimezone(ZoneInfo('America/New_York'))
        except ZoneInfoNotFoundError as exc:
            raise ValueError('Install timezone data: python -m pip install tzdata') from exc
    # Naive timestamps are explicitly interpreted as New York local time.
    return (stamp.date() + timedelta(days=stamp.hour >= 18)).isoformat()


def audit_risk(candles, trades, open_position, quantity, commission):
    entries = {t['entry_time']: t for t in trades}
    exits = {t['exit_time']: t for t in trades}
    if open_position is not None:
        entries[open_position['entry_time']] = open_position
    cash = peak = highest_eod = 25000.0
    threshold = 24000.0
    active = None
    current_session = None
    last_equity = cash
    timeline = []
    breach = None
    maximum_drawdown = 0.0
    for candle in candles:
        timestamp = candle['timestamp']
        session = session_key(timestamp)
        if current_session is not None and session != current_session:
            # Last observed close proxies EOD; partial sessions are disclosed.
            highest_eod = max(highest_eod, last_equity)
            threshold = max(threshold, min(25100.0, highest_eod - 1000.0))
        current_session = session
        observations = []
        if active is not None:
            observations.append(('open_before_exit', cash + (float(candle['open'])-active['entry_price'])*10*quantity))
        if timestamp in exits:
            trade = exits[timestamp]
            cash += (trade['exit_price']-active['entry_price'])*10*quantity - commission*quantity
            active = None
            observations.append(('exit_after_fee', cash))
        if timestamp in entries:
            active = entries[timestamp]
            cash -= commission*quantity
            observations.append(('entry_after_fee', cash + (float(candle['open'])-active['entry_price'])*10*quantity))
        if active is not None:
            # Conservative OHLC path: high before low, then close.
            for label, field in [('high','high'), ('low','low'), ('close','close')]:
                observations.append((label, cash+(float(candle[field])-active['entry_price'])*10*quantity))
        else:
            observations.append(('close', cash))
        for phase, value in observations:
            peak = max(peak, value)
            maximum_drawdown = max(maximum_drawdown, peak-value)
            if breach is None and value <= threshold:
                breach = {'timestamp': timestamp, 'phase': phase, 'equity': value, 'threshold': threshold}
        last_equity = observations[-1][1]
        timeline.append({'timestamp': timestamp, 'equity': last_equity,
                         'worst_observed_equity': min(v for _,v in observations),
                         'loss_threshold': threshold, 'remaining_allowance': last_equity-threshold})
    return {'timeline': timeline, 'breach': breach, 'loss_threshold': threshold,
            'remaining_allowance': last_equity-threshold, 'max_marked_drawdown': maximum_drawdown,
            'final_marked_equity': last_equity,
            'status': 'BREACH DETECTED — later strategy results are hypothetical' if breach else 'No breach detected under stated candle assumptions'}
