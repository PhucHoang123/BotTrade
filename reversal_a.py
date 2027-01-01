"""Frozen R13/R14/R19 reversal hypotheses; causal signals, no execution or APIs."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from candidate_a import opening_range_levels
from candidate_b import _frame

NY = "America/New_York"
SIGNAL_COLUMNS = ["side", "stop", "stop_distance", "hold_minutes", "entry_reason",
                  "instrument_id", "signal_time", "source_available_at",
                  "frozen_atr", "atr_available_at", "min_stop_distance",
                  "target_floor", "target_ceiling", "arm_time", "require_flat_since",
                  "event_id", "one_attempt_key"]


def _config(sid, name, start=420, end=660, timezone=NY, hold=45, entries=2):
    return dict(strategy_id=sid, name=name, version="reversal-v1", signal_timeframe="5m",
                target_r=1., hold_minutes=hold, max_entries_per_ny_session=entries,
                one_per_direction=False, entry_timezone=timezone,
                entry_start_minute=start, entry_end_minute=end,
                min_initial_risk_atr_multiple=.5,
                completion_assumption="available_at=bar_end is earliest completion, not measured feed delay",
                parameters={})


def _usable(frame):
    prices = frame[["open", "high", "low", "close"]]
    return (frame.eligible.fillna(False).astype(bool)
            & frame.instrument_id.gt(0) & np.isfinite(prices).all(axis=1)
            & prices.gt(0).all(axis=1)
            & frame.high.ge(frame[["open", "close"]].max(axis=1))
            & frame.low.le(frame[["open", "close"]].min(axis=1)))


def _row(stamp, contract, side, stop, arm, reason, hold, floor=np.nan,
         ceiling=np.nan, require_flat=False):
    return dict(side=side, stop=stop, stop_distance=np.nan, hold_minutes=hold,
                entry_reason=reason, instrument_id=int(contract), signal_time=stamp,
                source_available_at=stamp, frozen_atr=arm["atr"],
                atr_available_at=arm["atr_time"], min_stop_distance=.5*arm["atr"],
                target_floor=floor, target_ceiling=ceiling, arm_time=arm["time"],
                require_flat_since=arm["time"] if require_flat else pd.NaT,
                event_id=arm["event_id"], one_attempt_key=arm["attempt_key"])


def _result(rows, audits, config, diagnostics):
    signals = pd.DataFrame(rows)
    if signals.empty:
        signals = pd.DataFrame(columns=SIGNAL_COLUMNS,
                               index=pd.DatetimeIndex([], tz="UTC", name="fill_time"))
    else:
        signals.index = pd.DatetimeIndex(signals.signal_time, name="fill_time")
        signals = signals[SIGNAL_COLUMNS].sort_index()
    audit = pd.DataFrame(audits)
    if audit.empty:
        audit = pd.DataFrame(columns=["event_id", "side", "action", "reason"],
                             index=pd.DatetimeIndex([], tz="UTC", name="decision_time"))
    else:
        audit.index = pd.DatetimeIndex(audit.pop("timestamp"), name="decision_time")
    diagnostics.update(signals=len(signals), incremental_parameter_tuning=False)
    return dict(signals=signals, signal_audit=audit, config=config,
                diagnostics=dict(diagnostics))


def _audit(audits, stamp, arm, action, reason):
    audits.append(dict(timestamp=stamp, event_id=arm["event_id"], side=arm["side"],
                       arm_time=arm["time"], frozen_atr=arm["atr"], action=action,
                       reason=reason))


def _range_reversal(market, sid, timezone, range_start, range_minutes,
                    arm_start, arm_end, entry_end, trigger_bars, hold,
                    consume_on_arm, entries, fresh_crossing, repeat_events=False):
    frame = _frame(market, "5m")
    levels, range_diagnostics = opening_range_levels(
        market["minute"], frame, range_start, range_minutes, timezone)
    config = _config(sid, "Failed morning opening-range breakout" if sid == "R13"
                     else "London PM auction-clock failed impulse", arm_start,
                     entry_end, timezone, hold, entries)
    config["parameters"] = dict(range_start_minute=range_start,
        range_minutes=range_minutes, arm_start_minute=arm_start, arm_end_minute=arm_end,
        arm_clock_interpretation=(
            "completed-bar decision timestamps in [start,end); "
            f"arm end minute {arm_end} is excluded"
        ),
        trigger_next_bars=trigger_bars, breakout_buffer=.1, stop_buffer=.1,
        target_must_remain_inside_range=True, atr_freeze="completed 5m bar before arm",
        consume_boundary_at_first_arm=consume_on_arm,
        opposite_boundary_cancellation="completed close beyond opposite boundary before trigger" if sid == "R13" else "not separately added",
        fresh_crossing_required=fresh_crossing,
        attempt_policy="one arm per boundary/day, including expired/cancelled arms" if consume_on_arm
                       else "one entry intent/day; rejected entry consumes; expired arms may rearm on fresh crossing")
    usable = _usable(frame).to_numpy()
    ids, segments = frame.instrument_id.to_numpy(), frame.segment.to_numpy()
    values = frame[["open", "high", "low", "close", "atr14"]].to_numpy(dtype=float)
    upper = levels.range_high.to_numpy(dtype=float)
    lower = levels.range_low.to_numpy(dtype=float)
    local = frame.index.tz_convert(timezone)
    clocks = local.hour*60 + local.minute
    dates, weekdays = local.strftime("%Y-%m-%d"), local.dayofweek
    rows, audits, diagnostics = [], [], Counter(range_diagnostics)
    arm = None
    used_boundaries, used_days = set(), set()
    last_day = None
    for i, stamp in enumerate(frame.index):
        day, clock = dates[i], clocks[i]
        discontinuity = i > 0 and (segments[i] != segments[i-1] or ids[i] != ids[i-1]
                                   or stamp-frame.index[i-1] != pd.Timedelta(minutes=5))
        if arm is not None and (day != last_day or discontinuity or not usable[i]):
            reason = "gap_or_roll_or_ineligible" if day == last_day else "day_boundary"
            diagnostics[reason + "_cancel"] += 1
            _audit(audits, stamp, arm, "cancel", reason)
            arm = None
        last_day = day
        if weekdays[i] >= 5 or not arm_start <= clock < entry_end:
            if arm is not None:
                diagnostics["window_end_cancel"] += 1
                _audit(audits, stamp, arm, "cancel", "entry_window_end")
                arm = None
            continue
        if not usable[i] or not np.isfinite(upper[i]) or not np.isfinite(lower[i]):
            continue
        o, h, l, c, _ = values[i]
        H, L = upper[i], lower[i]
        if arm is not None:
            arm["age"] += 1
            arm["high"], arm["low"] = max(arm["high"], h), min(arm["low"], l)
            side = arm["side"]
            if sid == "R13" and ((side == -1 and c < L) or (side == 1 and c > H)):
                diagnostics["opposite_boundary_cancel"] += 1
                _audit(audits, stamp, arm, "cancel", "completed close crossed opposite boundary")
                arm = None
                continue
            triggered = L < c < H and ((side == -1 and c < o) or (side == 1 and c > o))
            if triggered and arm["age"] <= trigger_bars:
                stop = arm["low"]-.1 if side == 1 else arm["high"]+.1
                rows.append(_row(stamp, ids[i], side, stop, arm,
                    sid + " completed range re-entry", hold,
                    floor=L if side == -1 else np.nan,
                    ceiling=H if side == 1 else np.nan))
                diagnostics["triggered"] += 1
                _audit(audits, stamp, arm, "intent", "re-entry; actual-fill minimum risk and target room checked by engine")
                if not repeat_events:
                    used_days.add(day)
                arm = None
            elif arm["age"] >= trigger_bars:
                diagnostics["expired"] += 1
                _audit(audits, stamp, arm, "expire", "no qualifying re-entry in allowed subsequent bars")
                arm = None
            continue
        if not arm_start <= clock < arm_end or (not consume_on_arm and day in used_days):
            continue
        if i < 1 or discontinuity or not usable[i-1] or not np.isfinite(values[i-1, 4]) or values[i-1, 4] <= 0:
            diagnostics["prior_atr_unavailable"] += 1
            continue
        short = c > H+.1
        long = c < L-.1
        if fresh_crossing:
            short &= values[i-1, 3] <= H+.1
            long &= values[i-1, 3] >= L-.1
        if long and short:
            diagnostics["contradictory_rejected"] += 1
            continue
        if not (long or short):
            continue
        side = 1 if long else -1
        boundary = (day, side)
        if consume_on_arm and boundary in used_boundaries:
            diagnostics["boundary_already_attempted"] += 1
            continue
        event_id = f"{sid}:{day}:{side}:{stamp.isoformat()}"
        arm = dict(time=stamp, side=side, high=h, low=l, age=0,
                   atr=values[i-1, 4], atr_time=frame.index[i-1],
                   event_id=event_id, attempt_key=event_id if repeat_events else
                   f"{sid}:{day}:{side}" if consume_on_arm else f"{sid}:{day}")
        if consume_on_arm:
            used_boundaries.add(boundary)
        diagnostics["armed"] += 1
        _audit(audits, stamp, arm, "arm", "completed close outside range; frozen prior ATR")
    if arm is not None:
        diagnostics["dataset_end_pending"] += 1
        _audit(audits, frame.index[-1], arm, "pending", "dataset ended before setup resolution; no entry")
    return _result(rows, audits, config, diagnostics)


def build_r13(market):
    return _range_reversal(market, "R13", NY, 510, 15, 525, 630, 630, 3, 45,
                           consume_on_arm=True, entries=2, fresh_crossing=False)


def build_r19(market, repeat_events=False):
    result = _range_reversal(market, "R19", "Europe/London", 870, 30, 900,
                            930 if repeat_events else 915, 945 if repeat_events else 930,
                            2, 30, consume_on_arm=False, entries=1, fresh_crossing=True,
                            repeat_events=repeat_events)
    if repeat_events:
        result['config']['parameters']['attempt_policy'] = 'Repeated distinct fresh-crossing events; rejected intent consumes only its event'
    return result


class R14Processor:
    """Fresh causal setup state per run; actual flatness controls shock arming."""
    def __init__(self, frame):
        self.frame = frame
        self.index = frame.index.tz_convert("UTC").as_unit("ns")
        self.usable = _usable(frame).to_numpy()
        self.values = frame[["open", "high", "low", "close", "atr14"]].to_numpy(dtype=float)
        self.ids, self.segments = frame.instrument_id.to_numpy(), frame.segment.to_numpy()
        local = frame.index.tz_convert(NY)
        self.days = local.strftime("%Y-%m-%d")
        self.clocks, self.weekdays = local.hour*60+local.minute, local.dayofweek
        inside = np.asarray((self.weekdays < 5) & (self.clocks >= 420) & (self.clocks < 660))
        decisions = np.asarray((self.weekdays < 5) & (self.clocks >= 420) & (self.clocks <= 660))
        # Retain the first observed bar after each active window as well. This
        # normally is11:00; if it is absent, the full traversal would cancel at
        #11:05 or the next actual source observation, without an invented bar.
        if inside.any():
            last_inside = pd.Series(np.flatnonzero(inside)).groupby(
                np.asarray(self.days)[inside], sort=False).last().to_numpy(dtype=int)
            successor = last_inside+1
            decisions[successor[successor < len(self.index)]] = True
        self.decision_index = self.index[decisions]
        self.arm = None
        self.audits, self.diagnostics = [], Counter()
        self.last_step = None

    def step(self, stamp, flat):
        stamp = pd.Timestamp(stamp)
        if self.last_step is not None and stamp <= self.last_step:
            raise ValueError("R14 setup decisions require strictly increasing timestamps")
        i = self.index.get_loc(stamp)
        self.last_step = stamp
        values, ids, segments, usable = self.values, self.ids, self.segments, self.usable
        arm, diagnostics, audits = self.arm, self.diagnostics, self.audits
        discontinuity = i > 0 and (segments[i] != segments[i-1] or ids[i] != ids[i-1]
            or stamp-self.index[i-1] != pd.Timedelta(minutes=5) or self.days[i] != self.days[i-1])
        if arm is not None:
            discontinuity |= arm["time"].tz_convert(NY).date() != stamp.tz_convert(NY).date()
        if arm is not None and (discontinuity or not usable[i]):
            diagnostics["gap_or_roll_or_ineligible_cancel"] += 1
            _audit(audits, stamp, arm, "cancel", "gap/roll/ineligible/session boundary")
            self.arm = arm = None
        if self.weekdays[i] >= 5 or not 420 <= self.clocks[i] < 660:
            if arm is not None:
                diagnostics["window_end_cancel"] += 1
                _audit(audits, stamp, arm, "cancel", "entry_window_end")
                self.arm = None
            return None
        if not usable[i]:
            return None
        o, h, l, c, _ = values[i]
        if arm is not None:
            arm["age"] += 1
            arm["high"], arm["low"] = max(arm["high"], h), min(arm["low"], l)
            side = arm["side"]
            if (c <= arm["origin"] if side == -1 else c >= arm["origin"]):
                diagnostics["full_retracement_cancel"] += 1
                _audit(audits, stamp, arm, "cancel", "close fully retraced block before valid entry")
                self.arm = None
                return None
            triggered = ((side == -1 and c <= arm["block_high"]-.25*arm["block_range"]
                          and c < values[i-1, 3] and c > arm["block_low"])
                         or (side == 1 and c >= arm["block_low"]+.25*arm["block_range"]
                             and c > values[i-1, 3] and c < arm["block_high"]))
            if triggered and arm["age"] <= 3:
                stop = arm["low"]-.1 if side == 1 else arm["high"]+.1
                intent = _row(stamp, ids[i], side, stop, arm,
                    "R14 confirmed shock retracement", 45,
                    floor=arm["origin"] if side == -1 else np.nan,
                    ceiling=arm["origin"] if side == 1 else np.nan, require_flat=True)
                diagnostics["triggered"] += 1
                _audit(audits, stamp, arm, "intent", "first confirmed retracement; consumed even if fill rejected")
                self.arm = None
                return pd.Series(intent, name=stamp)
            if arm["age"] >= 3:
                diagnostics["expired"] += 1
                _audit(audits, stamp, arm, "expire", "no confirmation in next three bars")
                self.arm = None
            return None
        if i < 3 or not usable[i-3:i+1].all() or not (segments[i-3:i+1] == segments[i]).all() or not (ids[i-3:i+1] == ids[i]).all():
            diagnostics["block_warmup_unavailable"] += 1
            return None
        if not (np.diff(self.index[i-3:i+1].asi8) == 300_000_000_000).all():
            diagnostics["block_gap_unavailable"] += 1
            return None
        A = values[i-3, 4]
        if not np.isfinite(A) or A <= 0:
            diagnostics["prior_atr_unavailable"] += 1
            return None
        block, origin = values[i-2:i+1], values[i-2, 0]
        up = (block[-1, 3]-origin >= 2.5*A) and (block[:, 3] > block[:, 0]).all()
        down = (origin-block[-1, 3] >= 2.5*A) and (block[:, 3] < block[:, 0]).all()
        if up and down:
            diagnostics["contradictory_rejected"] += 1
            return None
        if not (up or down):
            return None
        if not flat:
            diagnostics["shock_not_armed_while_exposed"] += 1
            return None
        side = -1 if up else 1
        H, L = block[:, 1].max(), block[:, 2].min()
        event = f"R14:{stamp.isoformat()}:{side}"
        self.arm = dict(time=stamp, side=side, age=0, high=H, low=L, block_high=H,
            block_low=L, block_range=H-L, origin=origin, atr=A,
            atr_time=self.index[i-3], event_id=event, attempt_key=event)
        diagnostics["armed"] += 1
        _audit(audits, stamp, self.arm, "arm", "flat at completed three-bar shock; prior ATR frozen")
        return None


def build_r14(market):
    frame = _frame(market, "5m")
    config = _config("R14", "Confirmed multi-bar shock retracement")
    config["parameters"] = dict(block_bars=3, shock_atr_multiple=2.5,
        retracement_fraction=.25, trigger_next_bars=3, stop_buffer=.1,
        atr_freeze="completed 5m bar before first block bar",
        flat_requirement="runtime causal stream arms only while actually flat at block completion",
        target_must_not_pass_first_block_open=True,
        no_overlapping_rearming_while_armed=True,
        cancel_full_retracement="completed close to/beyond initiating first open before trigger")
    processor = R14Processor(frame)
    rows = []
    for stamp in frame.index:
        intent = processor.step(stamp, flat=True)
        if intent is not None:
            rows.append(intent.to_dict())
    if processor.arm is not None:
        processor.diagnostics["dataset_end_pending"] += 1
        _audit(processor.audits, frame.index[-1], processor.arm, "pending", "dataset ended before resolution")
    result = _result(rows, processor.audits, config, processor.diagnostics)
    result["diagnostics"]["static_signals_are_all_flat_theoretical_intents"] = True
    result["signal_stream_factory"] = lambda: R14Processor(frame)
    return result


def build_candidates(market, strategies=None):
    builders = {"R13": build_r13, "R14": build_r14, "R19": build_r19}
    selected = list(builders) if strategies is None else list(strategies)
    unknown = set(selected)-set(builders)
    if unknown:
        raise ValueError(f"Unknown reversal IDs: {sorted(unknown)}")
    return {sid: builders[sid](market) for sid in selected}
