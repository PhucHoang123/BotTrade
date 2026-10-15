"""Deterministic ICT-inspired research model; no broker or data API calls."""
from collections import deque
from datetime import datetime, timedelta
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from zoneinfo import ZoneInfo
from risk import session_key

WINDOWS = {'London': (120, 300), 'NY': (420, 600)}


def local_time(timestamp):
    stamp = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=ZoneInfo('America/New_York'))
    return stamp.astimezone(ZoneInfo('America/New_York'))


def trading_window(stamp):
    minute = stamp.hour * 60 + stamp.minute
    if stamp.weekday() >= 5:
        return None
    for name, (start, end) in WINDOWS.items():
        if start <= minute < end:
            return (stamp.date().isoformat(), name)
    return None


def tick(price, up):
    mode = ROUND_CEILING if up else ROUND_FLOOR
    return float((Decimal(str(round(price, 8))) * 10).to_integral_value(rounding=mode) / 10)


class IctSetup:
    """All observations use completed bars; confirmation queues next-open entry."""
    def __init__(self):
        self.history = deque(maxlen=20)
        self.reset()

    def reset(self):
        self.sweep = None
        self.gap = None
        self.age = 0

    def on_close(self, candle, enabled=True):
        o, h, l, c = (float(candle[k]) for k in ('open','high','low','close'))
        signal = None
        previous = list(self.history)
        if not enabled:
            self.reset()
        elif len(previous) == 20:
            self.age += 1
            if self.age > 10:
                self.reset()
            if self.sweep is None:
                prior_low = min(r['low'] for r in previous)
                prior_high = max(r['high'] for r in previous)
                bull = l < prior_low and c > prior_low
                bear = h > prior_high and c < prior_high
                # Ambiguous two-sided sweeps are ignored.
                if bull != bear:
                    side = 1 if bull else -1
                    level = max(r['high'] for r in previous[-5:]) if bull else min(r['low'] for r in previous[-5:])
                    self.sweep = dict(side=side, extreme=l if bull else h, structure=level)
                    self.age = 0
            elif self.gap is not None:
                side = self.sweep['side']
                invalid = l <= self.sweep['extreme'] if side == 1 else h >= self.sweep['extreme']
                if invalid:
                    self.reset()
                elif l <= self.gap[1] and h >= self.gap[0] and (c > self.gap[1] if side == 1 else c < self.gap[0]):
                    signal = dict(side=side, stop=tick(self.sweep['extreme'] - side * .1, up=side < 0))
                    self.reset()
            else:
                side = self.sweep['side']
                invalid = l <= self.sweep['extreme'] if side == 1 else h >= self.sweep['extreme']
                if invalid:
                    self.reset()
                else:
                    shifted = c > self.sweep['structure'] if side == 1 else c < self.sweep['structure']
                    # Three-bar gap: current low > first high, or current high < first low.
                    first = previous[-2]
                    gap = (first['high'], l) if side == 1 else (h, first['low'])
                    if shifted and gap[1] - gap[0] >= .1 - 1e-9:
                        self.gap = gap
        self.history.append(dict(open=o,high=h,low=l,close=c))
        return signal


def run_ict_backtest(candles, quantity=1, commission=1., slippage=.1, *, enforce_account_limit=True, unlimited_entries=False, risk_policy=None, setup_factory=None):
    from account_backtest import validate_inputs
    validate_inputs(candles, quantity, commission, slippage)
    if risk_policy is not None and not enforce_account_limit:
        raise ValueError('Protected position sizing requires account risk enforcement')
    if quantity != 1:
        raise ValueError('ICT v1 uses exactly one MGC contract')
    if any(local_time(r['timestamp']).second or local_time(r['timestamp']).microsecond for r in candles):
        raise ValueError('ICT requires minute-aligned bar-open timestamps')
    cash = peak = highest_eod = 25000.
    threshold = 24000.
    max_dd = 0.
    position = pending = breach = None
    trades, timeline = [], []
    make_setup = setup_factory or IctSetup
    setup = make_setup()
    previous_time = previous_contract = current_session = active_window = None
    used = set()
    gaps = 0
    session_start = cash
    daily_locked = False
    permanent_locked = False
    protection_events = []
    skipped_risk = 0

    def finish(price, timestamp, reason):
        nonlocal cash, position
        points = (price-position['entry_price'])*position['side']
        cash += points*10*position.get('quantity',1) - commission*position.get('quantity',1)
        trades.append(dict(position, exit_time=timestamp, exit_price=price,
                           net_profit=points, exit_reason=reason,
                           gross_dollars=points*10*position.get('quantity',1),
                           commission_dollars=2*commission*position.get('quantity',1),
                           net_dollars=(points*10-2*commission)*position.get('quantity',1)))
        position = None

    for row in candles:
        stamp = local_time(row['timestamp'])
        timestamp = row['timestamp']
        window = trading_window(stamp)
        contract = row.get('instrument_id')
        discontinuity = previous_time is not None and (
            stamp.timestamp()-previous_time.timestamp() != 60 or contract != previous_contract)
        if discontinuity:
            gaps += 1
            if position is not None:
                raise ValueError(f'Missing minute or contract change while exposed: {previous_time.isoformat()} to {timestamp}; cannot infer fills')
            pending = None
            setup = make_setup()
        session = session_key(timestamp)
        if current_session is not None and session != current_session:
            if position is not None:
                raise ValueError('Position crossed an unobserved trading-window exit')
            session_start = cash
            daily_locked = False
            highest_eod = max(highest_eod, cash)
            threshold = max(threshold, min(25100., highest_eod-1000))
        current_session = session
        previous_time, previous_contract = stamp, contract
        o,h,l,c = (float(row[k]) for k in ('open','high','low','close'))
        observations = []

        def observe(price):
            nonlocal peak, max_dd
            value = cash if position is None else cash+(price-position['entry_price'])*10*position['side']*position.get('quantity',1)
            observations.append(value)
            peak = max(peak, value)
            max_dd = max(max_dd, peak-value)
            return value

        def check(price, phase):
            nonlocal breach, pending, daily_locked, permanent_locked
            value = observe(price)
            if enforce_account_limit and value <= threshold:
                breach = dict(timestamp=timestamp,phase=phase,equity=value,threshold=threshold)
                if position is not None:
                    finish(price-position['side']*slippage,timestamp,'loss_limit')
                    observe(price)
                pending = None
                return True
            if risk_policy is not None:
                q = position.get('quantity',1) if position is not None else 0
                liquidation_value = value - q*(commission+slippage*10)
                reason = None
                if liquidation_value <= threshold+risk_policy.account_buffer+1e-8:
                    reason = 'account_protection'
                    permanent_locked = True
                elif liquidation_value <= session_start-risk_policy.daily_loss+1e-8:
                    reason = 'daily_limit'
                    if not daily_locked:
                        daily_locked = True
                    else:
                        reason = None
                if reason is not None:
                    if position is not None:
                        finish(price-position['side']*slippage,timestamp,reason)
                        observe(price)
                    pending = None
                    protection_events.append(dict(timestamp=timestamp,reason=reason,equity=cash,threshold=threshold))
                    if cash <= threshold:
                        breach = dict(timestamp=timestamp,phase=reason+'_overshoot',equity=cash,threshold=threshold)
                        return True
            return permanent_locked

        stopped = check(o,'open')
        if not stopped and window != active_window:
            if position is not None:
                finish(o-position['side']*slippage,timestamp,'window_end')
            pending = None
            setup.reset()
            active_window = window
            stopped = check(o,'window_exit')
        if not stopped and pending is not None:
            side, stop = pending['side'], pending['stop']
            fill = tick(o+side*slippage, up=side > 0)
            distance = (fill-stop)*side
            if window is not None and (unlimited_entries or window not in used) and distance > 0 and not daily_locked and not permanent_locked:
                target = tick(fill+side*2*distance, up=side > 0)
                contracts,budget,unit_risk = (1,None,None) if risk_policy is None else risk_policy.size(
                    cash,threshold,session_start,distance,commission,slippage)
                if contracts == 0:
                    skipped_risk += 1
                position = dict(entry_time=timestamp, entry_price=fill, side=side,
                                direction='long' if side == 1 else 'short', stop=stop,
                                target=target, session=window[1], quantity=contracts,
                                risk_budget=budget,planned_stop_loss=unit_risk*contracts if unit_risk is not None else None) if contracts else None
                if position is not None:
                    for field in ('signal_time','context_available_at','context_bar_starts','liquidity_reference','structure_reference','sweep_time'):
                        if field in pending:
                            position[field]=pending[field]
                    cash -= commission*contracts
                    used.add(window)
            pending = None
            stopped = check(o,'fill_after_fee')
        if not stopped and position is not None:
            side, stop, target = position['side'],position['stop'],position['target']
            effective_stop = stop
            protective_reason = None
            if risk_policy is not None:
                account_floor=threshold+risk_policy.account_buffer
                daily_floor=session_start-risk_policy.daily_loss
                floor=max(account_floor,daily_floor)
                protective_reason='account_protection' if account_floor >= daily_floor else 'daily_limit'
                q=position['quantity']
                trigger_equity=floor+q*(commission+slippage*10)
                protective_price=tick(position['entry_price']+(trigger_equity-cash)/(10*q*side),up=side>0)
                effective_stop=max(stop,protective_price) if side==1 else min(stop,protective_price)
                if effective_stop == stop:
                    protective_reason=None
            stop_touch = l <= effective_stop if side == 1 else h >= effective_stop
            target_touch = h >= target if side == 1 else l <= target
            # Stop-first resolves unknown OHLC order conservatively. No target gain is
            # counted first when both are touched; a subsequent bar extreme is ignored.
            if stop_touch:
                price = min(o,effective_stop) if side == 1 else max(o,effective_stop)
                stopped = check(price,'stop_before_fill')
                if not stopped and position is not None:
                    finish(price-side*slippage,timestamp,protective_reason or 'stop')
                    if protective_reason is not None:
                        if protective_reason=='account_protection': permanent_locked=True
                        else: daily_locked=True
                        protection_events.append(dict(timestamp=timestamp,reason=protective_reason,equity=cash,threshold=threshold))
                        pending=None
                    stopped = check(price,'stop_after_fee')
            elif target_touch:
                # Observe the adverse extreme before a favorable target fill.
                stopped = check(l if side == 1 else h,'adverse_before_target')
                if not stopped and position is not None:
                    observe(target)
                    finish(target-side*slippage,timestamp,'target')
                    stopped = check(target,'target_after_fee')
            else:
                observe(h if side == 1 else l)
                stopped = check(l if side == 1 else h,'candle_extreme')
        if not stopped:
            stopped = check(c,'close')
        if not stopped:
            signal = setup.on_close(row, enabled=window is not None and (unlimited_entries or window not in used) and position is None and not daily_locked and not permanent_locked)
            # A signal at the last close cannot open outside the trading window.
            if signal is not None and trading_window(stamp+timedelta(minutes=1)) == window:
                pending = signal
        value = observe(c)
        timeline.append(dict(timestamp=timestamp,equity=value,worst_observed_equity=min(observations),
                             loss_threshold=threshold if enforce_account_limit else None,remaining_allowance=value-threshold if enforce_account_limit else None))
        if stopped:
            break
    if position is not None:
        raise ValueError('Dataset ends with ICT position open; supply the window-end bar')
    risk = dict(timeline=timeline,breach=breach,loss_threshold=threshold,
                remaining_allowance=cash-threshold,max_marked_drawdown=max_dd,
                final_marked_equity=cash,
                status='BREACHED â€” simulation stopped' if breach else 'No breach detected under stated candle assumptions')
    if permanent_locked and breach is None:
        risk['status']='Protective account stop: trading permanently disabled'
    if not enforce_account_limit:
        risk.update(loss_threshold=None, remaining_allowance=None, status='Research only: account loss limit disabled; no account survival claim')
    return dict(trades=trades,open_position=None,pending_order=pending,risk=risk,
                diagnostics=dict(data_discontinuities=gaps,skipped_risk=skipped_risk,protection_events=protection_events,
                                 permanently_disabled=permanent_locked,unlimited_entries=unlimited_entries,
                                 risk_policy=risk_policy.settings() if risk_policy is not None else None))
