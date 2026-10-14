"""Long-only SMA simulation with dollar risk and New York session guards."""
import math
from datetime import datetime
from zoneinfo import ZoneInfo
from risk import session_key
from strategies import create_strategy


def run_account_backtest(candles, window=3, quantity=1, commission=1.0, slippage=0.1, strategy="sma", bar_minutes=1, risk_policy=None):
    if type(window) is not int or window < 1:
        raise ValueError('window must be a positive integer')
    if type(bar_minutes) is not int or bar_minutes < 1:
        raise ValueError('bar_minutes must be a positive integer')
    validate_inputs(candles, quantity, commission, slippage)
    if strategy in ('ict','ict_protected') and bar_minutes != 1:
        raise ValueError('ICT requires one-minute candles')
    if strategy in ('ict','ict_protected'):
        from ict_backtest import run_ict_backtest
        if strategy == 'ict_protected':
            from position_risk import RiskPolicy
            return run_ict_backtest(candles, quantity, commission, slippage,
                                    unlimited_entries=True,risk_policy=risk_policy or RiskPolicy())
        return run_ict_backtest(candles, quantity, commission, slippage)
    if risk_policy is not None:
        raise ValueError('RiskPolicy is supported only by ict_protected')
    signal_strategy = create_strategy(strategy, window)
    cash = peak = highest_eod = 25000.0
    threshold = 24000.0
    entry = None
    pending = None
    trades, timeline = [], []
    breach = None
    maximum_drawdown = 0.0
    current_session = None
    last_local = None
    previous_contract = None

    def finish(price, timestamp, reason):
        nonlocal cash, entry
        gross_points = price-entry['entry_price']
        cash += gross_points*10*quantity-commission*quantity
        trades.append(dict(entry, exit_time=timestamp, exit_price=price,
                           net_profit=gross_points, exit_reason=reason))
        entry = None

    for row in candles:
        timestamp=row['timestamp']
        local=datetime.fromisoformat(timestamp.replace('Z','+00:00'))
        if local.tzinfo is not None:
            local=local.astimezone(ZoneInfo('America/New_York'))
        minute=local.hour*60+local.minute
        session=session_key(timestamp)
        if current_session is not None and session != current_session:
            if entry is not None:
                raise ValueError('Missing session-cutoff candles while holding a position; use complete one-minute sessions')
            highest_eod=max(highest_eod,cash)
            threshold=max(threshold,min(25100,highest_eod-1000))
            pending=None
            signal_strategy.reset()
        if last_local is not None:
            cutoff = last_local.replace(hour=16, minute=45, second=0, microsecond=0)
            if last_local < cutoff < local:
                if entry is not None:
                    raise ValueError('Missing session-cutoff candle while holding a position')
                # A close-time order cannot survive an unobserved cutoff.
                pending = None
                signal_strategy.reset()
        contract = row.get('instrument_id')
        if last_local is not None and (
            local.timestamp() - last_local.timestamp() != 60 * bar_minutes or contract != previous_contract
        ):
            if entry is not None:
                raise ValueError('Missing minute or contract change while exposed; cannot infer fills')
            pending = None
            signal_strategy.reset()
        previous_contract = contract
        current_session=session
        last_local=local
        o,h,l,c=(float(row[k]) for k in ('open','high','low','close'))
        observations=[]
        def observe(value):
            nonlocal peak, maximum_drawdown
            observations.append(value)
            peak=max(peak,value)
            maximum_drawdown=max(maximum_drawdown,peak-value)

        def check(price, phase):
            nonlocal breach, pending
            value=cash if entry is None else cash+(price-entry['entry_price'])*10*quantity
            observe(value)
            if value <= threshold:
                breach=dict(timestamp=timestamp,phase=phase,equity=value,threshold=threshold)
                if entry is not None:
                    finish(price-slippage,timestamp,'loss_limit')
                    observe(cash)
                pending=None
                return True
            return False

        stopped=check(o,'open')
        blocked=16*60+45 <= minute < 18*60 or local.weekday()==5 or (local.weekday()==6 and minute<18*60) or (local.weekday()==4 and minute>=16*60+45)
        if not stopped and blocked:
            if entry is not None:
                finish(o-slippage,timestamp,'session_cutoff')
            pending=None
            signal_strategy.reset()
            stopped=check(o,'session_exit')
        elif not stopped:
            if pending=='EXIT' and entry is not None:
                finish(o-slippage,timestamp,'signal')
            elif pending=='BUY' and entry is None:
                entry=dict(entry_time=timestamp,entry_price=o+slippage)
                cash-=commission*quantity
            pending=None
            stopped=check(o,'fill_after_fee')
            if not stopped and entry is not None:
                observe(cash+(h-entry['entry_price'])*10*quantity)
                # Conservative liquidation at the observed low, not an invented threshold fill.
                stopped=check(l,'candle_low')
            if not stopped:
                check_close=check(c,'close')
                stopped=check_close
            if not stopped:
                pending=signal_strategy.on_close(row, entry is not None)
        value=cash if entry is None else cash+(c-entry['entry_price'])*10*quantity
        if stopped:
            value=cash
        observe(value)
        timeline.append(dict(timestamp=timestamp,equity=value,worst_observed_equity=min(observations),loss_threshold=threshold,remaining_allowance=value-threshold))
        if stopped:
            break
    position=None
    if entry is not None:
        last_close=float(candles[len(timeline)-1]['close'])
        position=dict(entry,last_close=last_close,unrealized_profit=last_close-entry['entry_price'])
    risk=dict(timeline=timeline,breach=breach,loss_threshold=threshold,
              remaining_allowance=(timeline[-1]['equity'] if timeline else cash)-threshold,
              max_marked_drawdown=maximum_drawdown,final_marked_equity=timeline[-1]['equity'] if timeline else cash,
              status='BREACHED — simulation stopped' if breach else 'No breach detected under stated candle assumptions')
    return dict(trades=trades,open_position=position,pending_order=pending,risk=risk)


def validate_inputs(candles, quantity, commission, slippage):
    if type(quantity) is not int or not 1 <= quantity <= 20:
        raise ValueError('quantity must be an integer from 1 to 20')
    if any(not math.isfinite(v) or v < 0 for v in (commission, slippage)):
        raise ValueError('Costs must be finite and nonnegative')
    previous = None
    for row in candles:
        stamp = datetime.fromisoformat(row['timestamp'].replace('Z', '+00:00'))
        if previous is not None and (stamp.tzinfo is None) != (previous.tzinfo is None):
            raise ValueError('Use consistently timezone-aware or naive timestamps')
        if previous is not None and stamp <= previous:
            raise ValueError('Timestamps must be strictly increasing')
        previous = stamp
        for key in ('open', 'high', 'low', 'close'):
            if not math.isfinite(float(row[key])) or float(row[key]) <= 0:
                raise ValueError('Prices must be finite and positive')
        o, h, l, c = (float(row[k]) for k in ('open', 'high', 'low', 'close'))
        if not l <= min(o, c) <= max(o, c) <= h:
            raise ValueError('Invalid candle high/low range')
