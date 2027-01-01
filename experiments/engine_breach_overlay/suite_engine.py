"""Minute execution for frozen research candidates; no network or live orders.

Flat periods jump between entry/session events. Exposed periods always visit every
native minute and reject a missing bar or contract roll. RiskPolicy is the existing
project policy by default. An optional profile raises risk fractions only after
the loss floor locks; daily and account liquidation floors remain unchanged.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter
import math

import numpy as np
import pandas as pd

from ict_backtest import tick
from position_risk import RiskPolicy, LockedFloorRiskPolicy, FLOOR_LOCK_LEVEL

NY = "America/New_York"


class ExecutionData:
    def __init__(self, minute):
        self.index = minute.index.tz_convert("UTC").as_unit("ns")
        if self.index.has_duplicates or not self.index.is_monotonic_increasing:
            raise ValueError("Execution minutes must be unique and increasing")
        if len(minute) == 0 or np.any(self.index.asi8 % 60_000_000_000):
            raise ValueError("Nonempty minute-aligned execution data required")
        self.ns = self.index.asi8
        self.ohlc = minute[["open", "high", "low", "close"]].to_numpy(dtype=float)
        o, h, l, c = self.ohlc.T
        if (not np.isfinite(self.ohlc).all() or (self.ohlc <= 0).any()
                or (h < np.maximum(o, c)).any() or (l > np.minimum(o, c)).any() or (l > h).any()):
            raise ValueError("Invalid OHLC execution data")
        self.ids = minute.instrument_id.to_numpy(dtype=np.int64)
        local = self.index.tz_convert(NY)
        self.dates = local.strftime("%Y-%m-%d").to_numpy()
        self.clock = (local.hour * 60 + local.minute).to_numpy()
        session = local.tz_localize(None).normalize() + pd.to_timedelta((local.hour >= 18).astype(int), unit="D")
        self.sessions = session.strftime("%Y-%m-%d").to_numpy()
        self.session_events = np.r_[0, np.flatnonzero(self.sessions[1:] != self.sessions[:-1]) + 1]
        self.session_event_set = set(map(int, self.session_events))

    def window(self, start, end):
        """Share validated arrays for a nonempty half-open UTC execution window.

        Account state is still initialized fresh by run_candidate. Re-index
        session events, including the first observed row, for every account.
        """
        left, right = pd.Timestamp(start), pd.Timestamp(end)
        if left.tz is None or right.tz is None or left >= right:
            raise ValueError('Execution window needs ordered timezone-aware bounds')
        begin, finish = self.index.searchsorted(left), self.index.searchsorted(right)
        if begin >= finish:
            raise ValueError('Execution window contains no observed minutes')
        view = object.__new__(ExecutionData)
        for name in ('index', 'ns', 'ohlc', 'ids', 'dates', 'clock', 'sessions'):
            setattr(view, name, getattr(self, name)[begin:finish])
        view.session_events = np.r_[0, np.flatnonzero(view.sessions[1:] != view.sessions[:-1])+1]
        view.session_event_set = set(map(int, view.session_events))
        return view


def _window(time, config):
    windows = config.get("entry_windows", [{"timezone": config.get("entry_timezone", NY),
                "start": config.get("entry_start_minute", 420), "end": config.get("entry_end_minute", 660)}])
    for window in windows:
        local = time.tz_convert(window["timezone"])
        clock = local.hour * 60 + local.minute
        if local.dayofweek < 5 and window["start"] <= clock < window["end"]:
            return True
    return False


def run_candidate(data, candidate, *, mode="research", commission=1., slippage=.1,
                  eligible_dates=None, risk_policy=None, capture_path=False, profit_target=None):
    """Return completed trades plus explicit success/partial-failure diagnostics.

    Signals are indexed by their prospective next-minute OPEN/availability time.
    Missing execution opens never move the order to a later observed minute.
    Research fixes one contract and disables account limits. Protected mode uses
    the selected RiskPolicy; neither mode silently resets an account.
    """
    if mode not in ("research", "protected"):
        raise ValueError("Unknown mode")
    if not math.isfinite(commission) or commission < 0 or not math.isfinite(slippage) or slippage < 0:
        raise ValueError("Costs must be finite and nonnegative")
    if profit_target is not None and (not math.isfinite(profit_target) or profit_target <= 25000):
        raise ValueError('Optional closed-equity target must exceed initial equity')
    target_reached_time = None
    policy = (risk_policy or RiskPolicy()) if mode == "protected" else None
    scaling = (dict(first_lock_time=None, scaled_entries=0, eligible_after_lock=0,
                    skipped_risk_after_lock=0, profile='scale_after_lock',
                    lock_threshold=policy.lock_threshold)
               if isinstance(policy, LockedFloorRiskPolicy) else None)
    config, signals = candidate["config"], candidate["signals"].copy()
    signals.index = signals.index.tz_convert("UTC").as_unit("ns")
    if signals.index.has_duplicates or not signals.index.is_monotonic_increasing:
        raise ValueError("Signals must be unique and increasing")
    if "source_available_at" in signals:
        available = pd.DatetimeIndex(pd.to_datetime(signals.source_available_at, utc=True)).as_unit("ns")
        if np.any(available.asi8 > signals.index.asi8):
            raise ValueError("Signal references future source availability")
    factory = candidate.get("signal_stream_factory")
    stream = factory() if factory is not None else None
    cache = candidate.get("_execution_cache")
    if cache is None or cache["data_id"] != id(data):
        locations = data.index.get_indexer(signals.index)
        signal_at = {int(i): row for i, (_, row) in zip(locations, signals.iterrows()) if i >= 0}
        stream_index = (getattr(stream, 'decision_index', stream.index).tz_convert('UTC').as_unit('ns') if stream is not None
                        else pd.DatetimeIndex([], tz='UTC'))
        stream_index = stream_index[(stream_index >= data.index[0]) & (stream_index <= data.index[-1])]
        stream_events = data.index.searchsorted(stream_index)
        events = sorted(set(signal_at if stream is None else ()) | set(map(int, stream_events))
                        | data.session_event_set | {len(data.index)-1})
        mean = candidate.get("mean_exit")
        mean_at = {}
        if mean is not None and len(mean):
            chosen = mean.loc[mean.exit_long | mean.exit_short]
            for i, (_, row) in zip(data.index.get_indexer(chosen.index), chosen.iterrows()):
                if i >= 0:
                    mean_at[int(i)] = row
        cache = dict(data_id=id(data), signal_at=signal_at, events=events,
                     mean_at=mean_at, missing_entry_minute=int((locations < 0).sum()),
                     stream_index=stream_index)
        candidate["_execution_cache"] = cache
    signal_at, events, mean_at = cache["signal_at"], cache["events"], cache["mean_at"]
    diagnostics = Counter(entry_signals=len(signals) if stream is None else 0,
                          missing_entry_minute=cache["missing_entry_minute"] if stream is None else 0)
    stream_index = cache['stream_index']
    stream_cursor = 0
    emitted_signals, path = [], []
    attempted = set()

    cash = peak = highest_eod = 25000.
    threshold, max_dd = 24000., 0.
    position = None
    current_session = None
    session_start = cash
    entries = 0
    used_directions = set()
    daily_locked = permanent = False
    breach = error = stop_time = None
    trades, protections, marks, risk_suppressions = [], [], [], []
    previous_exposed = None
    i = 0

    def observe(price, stamp):
        nonlocal peak, max_dd
        value = cash
        if position is not None:
            movement = (price-position["entry_price"])*position["side"]
            value += movement*10*position["quantity"]
            position["mae_points"] = min(position["mae_points"], movement)
            position["mfe_points"] = max(position["mfe_points"], movement)
        peak = max(peak, value)
        max_dd = max(max_dd, peak-value)
        if capture_path and (not path or value != path[-1]['equity'] or str(current_session) != path[-1]['ny_session']):
            path.append(dict(timestamp=stamp.isoformat(), equity=value, ny_session=str(current_session)))
        return value

    def close(reference, stamp, reason):
        nonlocal cash, position, breach, target_reached_time
        side, q = position["side"], position["quantity"]
        fill = tick(reference-side*slippage, up=side < 0)
        gross = round((fill-position["entry_price"])*side*10*q, 8)
        cash = round(cash+gross-commission*q, 8)
        trade = dict(position)
        trade.update(exit_time=stamp.isoformat(), exit_price=fill, exit_reference=reference,
                     exit_reason=reason, gross_dollars=gross, commission_dollars=2*commission*q,
                     net_dollars=round(gross-2*commission*q, 8),
                     slippage_dollars=position["entry_slippage_dollars"]+abs(fill-reference)*10*q,
                     r_multiple=(gross-2*commission*q)/(position["initial_r"]*10*q),
                     elapsed_minutes=(stamp-pd.Timestamp(position["entry_time"])).total_seconds()/60,
                     final_equity=cash)
        trades.append(trade)
        position = None
        observe(fill, stamp)
        if policy is not None and cash <= threshold+1e-8 and breach is None:
            breach = {"timestamp": stamp.isoformat(), "phase": "exit_after_fee", "equity": cash, "threshold": threshold}
        if profit_target is not None and cash >= profit_target and target_reached_time is None:
            target_reached_time = stamp.isoformat()
            marks.append(dict(timestamp=stamp.isoformat(), equity=cash,
                              loss_threshold=threshold if policy else None))

    def protect_at_open(price, stamp):
        nonlocal permanent, daily_locked, breach, stop_time
        value = observe(price, stamp)
        if policy is None:
            return
        if value <= threshold+1e-8:
            if breach is None:
                breach = {"timestamp": stamp.isoformat(), "phase": "open", "equity": value, "threshold": threshold}
            if position is not None:
                close(price, stamp, "loss_limit")
            stop_time = stamp.isoformat()
            return
        # A breach-only experiment has no pre-emptive account or daily
        # liquidation. The loss threshold is used solely as the point where
        # the evaluation is declared failed.
        if getattr(policy, "breach_only", False):
            return
        q = position["quantity"] if position else 0
        liquidation = value-q*(commission+slippage*10)
        reason = None
        if liquidation <= threshold+policy.account_buffer+1e-8:
            permanent, reason = True, "account_protection"
        elif (not daily_locked and
              liquidation <= session_start-policy.daily_loss_limit(session_start, threshold)+1e-8):
            daily_locked, reason = True, "daily_limit"
        if reason:
            if position is not None:
                close(price, stamp, reason)
            protections.append({"timestamp": stamp.isoformat(), "reason": reason, "equity": cash, "threshold": threshold})
            if permanent:
                stop_time = stamp.isoformat()

    while i < len(data.index):
        stamp = data.index[i]
        o, h, l, c = map(float, data.ohlc[i])
        contract = int(data.ids[i])
        held_at_open = position is not None
        if held_at_open and previous_exposed is not None:
            if data.ns[i]-data.ns[previous_exposed] != 60_000_000_000 or contract != int(data.ids[previous_exposed]):
                error = {"timestamp": stamp.isoformat(), "previous": data.index[previous_exposed].isoformat(),
                         "reason": "Missing minute or contract change while exposed; no inferred fill"}
                break
        if current_session != data.sessions[i]:
            if position is not None:
                error = {"timestamp": stamp.isoformat(), "reason": "Position crossed session boundary"}
                break
            if current_session is not None:
                highest_eod = max(highest_eod, cash)
                threshold = max(threshold, min(FLOOR_LOCK_LEVEL, highest_eod-1000.))
            current_session = data.sessions[i]
            session_start = cash
            entries, used_directions, daily_locked = 0, set(), False
        if scaling is not None and scaling['first_lock_time'] is None and policy.phase(threshold) == 'after_lock':
            scaling['first_lock_time'] = stamp.isoformat()
        protect_at_open(o, stamp)
        if breach or permanent or target_reached_time:
            break
        if position is not None:
            mean_signal = mean_at.get(i)
            mean_exit = (mean_signal is not None and
                         ("instrument_id" not in mean_signal or int(mean_signal.instrument_id) == contract) and
                         bool(mean_signal.exit_long if position["side"] == 1 else mean_signal.exit_short))
            if data.clock[i] >= 1005 and data.clock[i] < 1080:
                close(o, stamp, "session_cutoff")
            elif data.ns[i] >= position["deadline_ns"]:
                close(o, stamp, "time_stop")
            elif mean_exit:
                close(o, stamp, "mean_exit")
            protect_at_open(o, stamp)
        if breach or permanent or target_reached_time:
            break
        row = signal_at.get(i) if stream is None else None
        if stream is not None:
            while stream_cursor < len(stream_index) and stream_index[stream_cursor] <= stamp:
                decision_time = stream_index[stream_cursor]
                intent = stream.step(decision_time, flat=not held_at_open and position is None)
                stream_cursor += 1
                if intent is not None:
                    intent = pd.Series(intent)
                    if pd.Timestamp(intent.source_available_at) > decision_time:
                        raise ValueError('Stream signal references future source availability')
                    diagnostics['entry_signals'] += 1
                    emitted_signals.append(dict(intent, prospective_fill_time=decision_time.isoformat()))
                    if decision_time == stamp:
                        row = intent
                    else:
                        diagnostics['missing_entry_minute'] += 1
        if row is not None:
            side = int(row.side)
            attempt_key = row.get('one_attempt_key')
            repeat_attempt = pd.notna(attempt_key) and attempt_key in attempted
            if pd.notna(attempt_key):
                attempted.add(attempt_key)
            if repeat_attempt:
                diagnostics['repeated_event_attempt'] += 1
            elif held_at_open:
                diagnostics["position_busy"] += 1
            elif eligible_dates is not None and data.dates[i] not in eligible_dates:
                diagnostics["rejected_data_signals"] += 1
            elif not _window(stamp, config):
                diagnostics["outside_entry_window"] += 1
            elif int(row.instrument_id) != contract:
                diagnostics["entry_contract_mismatch"] += 1
            elif daily_locked:
                diagnostics["daily_locked_entries"] += 1
            elif entries >= config.get("max_entries_per_ny_session", config.get("max_filled_entries_per_session", 2)):
                diagnostics["session_entry_cap"] += 1
            elif config.get("one_per_direction", False) and side in used_directions:
                diagnostics["direction_entry_cap"] += 1
            else:
                fill = tick(o+side*slippage, up=side > 0)
                raw_stop = (fill-side*float(row.stop_distance) if pd.notna(row.stop_distance) else float(row.stop))
                stop = tick(raw_stop, up=side < 0)
                distance = (fill-stop)*side
                row_target_r = row.get("target_r", np.nan)
                target_r = (float(row_target_r) if pd.notna(row_target_r)
                            else float(config.get("target_r", 2.)))
                opening_invalid = pd.isna(row.stop_distance) and (o-stop)*side <= 0
                if side not in (-1, 1) or not math.isfinite(distance) or distance <= 0 or opening_invalid:
                    diagnostics["invalid_initial_stop"] += 1
                elif not math.isfinite(target_r) or target_r <= 0:
                    diagnostics["invalid_target_r"] += 1
                elif (pd.notna(row.get('min_stop_distance')) and
                      (not math.isfinite(float(row.min_stop_distance)) or distance+1e-8 < float(row.min_stop_distance))):
                    diagnostics['minimum_risk_rejected'] += 1
                elif ((pd.notna(row.get('target_floor')) and
                       tick(fill+side*target_r*distance, up=side < 0) < float(row.target_floor)-1e-8)
                      or (pd.notna(row.get('target_ceiling')) and
                          tick(fill+side*target_r*distance, up=side < 0) > float(row.target_ceiling)+1e-8)):
                    diagnostics['insufficient_target_room'] += 1
                else:
                    after_lock = scaling is not None and policy.phase(threshold) == 'after_lock'
                    if after_lock:
                        scaling['eligible_after_lock'] += 1
                    if policy is None:
                        q, budget, unit = 1, None, None
                    elif hasattr(policy, "size_for_signal"):
                        q, budget, unit = policy.size_for_signal(
                            cash, threshold, session_start, distance,
                            commission, slippage, row,
                        )
                    else:
                        q, budget, unit = policy.size(
                            cash, threshold, session_start, distance,
                            commission, slippage,
                        )
                    if not q:
                        diagnostics["skipped_risk"] += 1
                        metadata = (policy.entry_metadata(cash, threshold, session_start)
                                    if hasattr(policy, "entry_metadata") else {})
                        if not metadata:
                            equity_fraction, allowance_fraction = policy.fractions(threshold)
                            phase = (policy.phase(threshold)
                                     if hasattr(policy, "phase") else "constant")
                            metadata = {
                                "risk_phase": phase,
                                "risk_tier": phase,
                                "loss_threshold_at_entry": threshold,
                                "equity_at_entry": cash,
                                "session_start_cash_at_entry": session_start,
                                "equity_fraction_at_entry": equity_fraction,
                                "allowance_fraction_at_entry": allowance_fraction,
                            }
                        reason = ("zero_budget" if budget <= 1e-9
                                  else "one_contract_exceeds_budget")
                        suppressed = {
                            "timestamp": stamp.isoformat(),
                            "reason": reason,
                            "strategy_id": (str(row.get("strategy_id"))
                                            if pd.notna(row.get("strategy_id")) else None),
                            "regime_id": (str(row.get("regime_id"))
                                          if pd.notna(row.get("regime_id")) else None),
                            "side": side,
                            "entry_reference": o,
                            "modeled_entry_fill": fill,
                            "modeled_stop": stop,
                            "stop_distance_points": distance,
                            "risk_budget": budget,
                            "planned_one_contract_loss": unit,
                            "commission_per_side": commission,
                            "slippage_points_per_side": slippage,
                            **metadata,
                        }
                        risk_suppressions.append(suppressed)
                        if after_lock:
                            scaling['skipped_risk_after_lock'] += 1
                    else:
                        target = tick(fill+side*target_r*distance, up=side < 0)
                        local = stamp.tz_convert(NY)
                        session_name = "London" if local.hour < 7 else "NY"
                        position = dict(entry_time=stamp.isoformat(), entry_price=fill, entry_reference=o,
                            side=side, direction="long" if side == 1 else "short", quantity=q,
                            stop=stop, target=target, initial_r=distance,
                            target_r=target_r,
                            risk_budget=budget, planned_stop_loss=unit*q if unit is not None else None,
                            signal_time=pd.Timestamp(row.signal_time).isoformat(),
                            source_available_at=pd.Timestamp(row.source_available_at).isoformat(),
                            instrument_id=contract, entry_reason=row.entry_reason,
                            session=session_name, ny_session=str(current_session),
                            deadline_ns=int(data.ns[i]+float(row.hold_minutes)*60_000_000_000),
                            entry_slippage_dollars=abs(fill-o)*10*q, mae_points=0., mfe_points=0.,
                            excursion_assumption="Conservative OHLC path; stop-minute favorable excursion unknown")
                        if policy is not None and hasattr(policy, 'entry_metadata'):
                            position.update(policy.entry_metadata(cash, threshold, session_start))
                        elif policy is not None:
                            eq_fraction, allowance_fraction = policy.fractions(threshold)
                            position.update(risk_phase=policy.phase(threshold) if scaling is not None else 'constant',
                                            loss_threshold_at_entry=threshold,
                                            equity_fraction_at_entry=eq_fraction,
                                            allowance_fraction_at_entry=allowance_fraction)
                        for audit_key in ('strategy_id', 'regime_id', 'router_tie_break',
                                          'event_id', 'arm_time', 'frozen_atr', 'atr_available_at', 'min_stop_distance',
                                          'target_floor', 'target_ceiling', 'one_attempt_key',
                                          'desired_contracts', 'strength_score', 'strength_tier',
                                          'entry_pattern', 'level_type', 'level_count',
                                          'fib_confirmed', 'displacement_confirmed',
                                          'hourly_trend_confirmed',
                                          'fvg_5m_confirmed', 'fvg_15m_confirmed',
                                          'ifvg_5m_confirmed', 'ifvg_15m_confirmed',
                                          'order_block_confirmed',
                                          'ict_confirmation_count', 'ict_confirmations',
                                          'momentum_session', 'first_half_hour_return',
                                          'first_half_hour_open', 'first_half_hour_close',
                                          'first_half_hour_high', 'first_half_hour_low',
                                          'first_half_hour_volume', 'final_half_hour_start',
                                          'pre_release_high', 'pre_release_low', 'pre_release_close',
                                          'publication_time', 'release_event', 'releaseperiod', 'calendar_sourceURL'):
                            if audit_key in row and pd.notna(row[audit_key]):
                                position[audit_key] = row[audit_key]
                        if scaling is not None:
                            if after_lock:
                                scaling['scaled_entries'] += 1
                        cash -= commission*q
                        entries += 1
                        used_directions.add(side)
                        protect_at_open(o, stamp)
        if breach or permanent or target_reached_time:
            break
        if position is not None:
            side, q = position["side"], position["quantity"]
            effective_stop = position["stop"]
            protective_reason = None
            if policy is not None:
                breach_only = getattr(policy, "breach_only", False)
                account_floor = threshold if breach_only else threshold+policy.account_buffer
                daily_floor = (-math.inf if breach_only else
                               session_start-policy.daily_loss_limit(session_start, threshold))
                floor = max(account_floor, daily_floor)
                protective = tick(position["entry_price"]+(floor+q*(commission+slippage*10)-cash)/(10*q*side), up=side > 0)
                if (protective-effective_stop)*side > 1e-8:
                    effective_stop = protective
                    protective_reason = ("account_breach" if breach_only else
                                         "account_protection" if account_floor >= daily_floor else "daily_limit")
            stop_hit = l <= effective_stop if side == 1 else h >= effective_stop
            target_hit = h >= position["target"] if side == 1 else l <= position["target"]
            if stop_hit:
                ref = min(o, effective_stop) if side == 1 else max(o, effective_stop)
                observe(ref, stamp)
                close(ref, stamp, protective_reason or "stop")
                if protective_reason:
                    if protective_reason == "account_breach":
                        breach = breach or {"timestamp": stamp.isoformat(),
                                            "phase": "intrabar_breach_boundary",
                                            "equity": cash, "threshold": threshold}
                        stop_time = stamp.isoformat()
                    permanent = protective_reason == "account_protection"
                    daily_locked = protective_reason == "daily_limit"
                    protections.append({"timestamp": stamp.isoformat(), "reason": protective_reason,
                                        "equity": cash, "threshold": threshold})
                    if permanent:
                        stop_time = stamp.isoformat()
            elif target_hit:
                observe(l if side == 1 else h, stamp)
                ref = position["target"]
                observe(ref, stamp)
                close(ref, stamp, "target")
            else:
                observe(h if side == 1 else l, stamp)
                observe(l if side == 1 else h, stamp)
            if position is not None:
                observe(c, stamp)
        if position is None:
            protect_at_open(c, stamp)
        observe(c, stamp)
        # Sparse close marks suffice for a flat-equity plot; drawdown uses every
        # exposed minute and conservative intrabar observations above.
        if held_at_open or row is not None or i in data.session_event_set:
            marks.append({"timestamp": stamp.isoformat(), "equity": cash if position is None else cash+(c-position["entry_price"])*10*position["side"]*position["quantity"],
                          "loss_threshold": threshold if policy else None})
        if breach or permanent or target_reached_time:
            if breach or permanent:
                stop_time = stop_time or stamp.isoformat()
            break
        previous_exposed = i if position is not None else None
        if position is not None:
            i += 1
        else:
            e = bisect_right(events, i)
            if e >= len(events):
                break
            i = events[e]
    if position is not None and error is None:
        error = {"timestamp": data.index[min(i, len(data.index)-1)].isoformat(), "reason": "Dataset ended while exposed"}
    last = min(i, len(data.index)-1)
    status = ("failed_data" if error else "breached" if breach else "protective_stop" if permanent
              else "target_reached" if target_reached_time else "completed")
    if len(risk_suppressions) != diagnostics.get("skipped_risk", 0):
        raise AssertionError("Risk-suppression audit does not reconcile to diagnostics")
    result = dict(trades=trades, marks=marks, status=status, error=error, breach=breach,
                permanently_disabled=permanent, protection_events=protections,
                risk_suppression_audit=risk_suppressions,
                stop_time=stop_time, final_equity=cash, max_marked_drawdown=max_dd,
                loss_threshold=threshold if policy else None,
                last_processed=data.index[last].isoformat(), candles_processed=last+1,
                days_processed=len(set(data.sessions[:last+1])),
                open_position=position, diagnostics=dict(diagnostics),
                risk_policy=policy.settings() if policy else None)
    if scaling is not None:
        result['scaling'] = scaling
    if stream is not None:
        result['emitted_signals'] = emitted_signals
        result['setup_diagnostics'] = dict(getattr(stream, 'diagnostics', {}))
        result['setup_audit'] = getattr(stream, 'audits', [])
    if capture_path:
        result['path'] = path
    if profit_target is not None:
        result.update(profit_target=profit_target, target_reached=target_reached_time is not None,
                      target_reached_time=target_reached_time)
    return result
