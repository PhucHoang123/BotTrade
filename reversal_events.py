"""R20 failed CPI/Employment release impulse; verified calendars only.

No event dates are inferred by this module. The supplied calendar must contain
official archived-release embargo-header verification. Minute execution and
actual-fill risk/target checks remain in the shared engine.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

NY = "America/New_York"
COLUMNS = ["side", "stop", "stop_distance", "hold_minutes", "entry_reason",
           "instrument_id", "signal_time", "source_available_at", "target_r",
           "frozen_atr", "atr_available_at", "min_stop_distance", "target_floor",
           "target_ceiling", "arm_time", "require_flat_since", "event_id",
           "one_attempt_key", "pre_release_high", "pre_release_low",
           "pre_release_close", "publication_time", "release_event",
           "releaseperiod", "calendar_sourceURL", "impulse_available_at"]


def _calendar(calendar):
    if isinstance(calendar, (str, Path)):
        calendar = pd.read_csv(calendar)
    calendar = calendar.copy()
    required = {"timestamp", "event", "releaseperiod", "sourceURL", "verification"}
    if not required.issubset(calendar):
        raise ValueError("R20 requires verified official historical calendar fields")
    calendar["timestamp"] = pd.to_datetime(calendar.timestamp, utc=True, format="ISO8601").dt.as_unit("ns")
    if not calendar.verification.eq("official_archived_release_embargo_header").all():
        raise ValueError("Unverified publication timestamps are not admissible")
    if not calendar.event.isin(["CPI", "NFP"]).all():
        raise ValueError("Only verified CPI/Employment events supported")
    if not calendar.sourceURL.str.match(r"^https://www\.bls\.gov/news\.release/archives/(cpi|empsit)_\d{8}\.htm$").all():
        raise ValueError("R20 requires official archived BLS source provenance")
    if calendar.duplicated(["timestamp", "event"]).any():
        raise ValueError("Duplicate calendar event")
    if "event_id" not in calendar:
        calendar["event_id"] = calendar.event + "_" + calendar.timestamp.dt.strftime("%Y-%m-%d")
    if calendar.event_id.duplicated().any():
        raise ValueError("Calendar event IDs must be unique")
    return calendar.sort_values(["timestamp", "event"])


def _valid_bar(row, contract):
    return bool(row.eligible) and int(row.instrument_id) == contract and contract > 0


def build_r20(market: dict, calendar) -> dict:
    """Return one conditional release-reversal candidate, indexed by fill time."""
    calendar = _calendar(calendar)
    minute, five = market["minute"], market["5m"]
    if minute.index.tz is None or five.index.tz is None:
        raise ValueError("R20 requires timezone-aware native/context data")
    if not minute.index.is_unique or not minute.index.is_monotonic_increasing or not five.index.is_unique or not five.index.is_monotonic_increasing:
        raise ValueError("R20 requires unique ordered market timestamps")
    rows, audits, diagnostics = [], [], Counter(calendar_events=len(calendar))
    for event in calendar.itertuples(index=False):
        T = event.timestamp
        if T < minute.index[0] or T >= minute.index[-1] + pd.Timedelta(minutes=1):
            diagnostics["event_outside_market_request"] += 1
            continue
        def audit(stamp, action, reason, **extra):
            audits.append(dict(timestamp=stamp, event_id=event.event_id,
                release_event=event.event, releaseperiod=event.releaseperiod,
                calendar_sourceURL=event.sourceURL, action=action, reason=reason, **extra))
        pre_times = pd.date_range(T-pd.Timedelta(minutes=15), T, freq="min", inclusive="left")
        pre = minute.reindex(pre_times)
        if pre.instrument_id.isna().any() or pre["close"].isna().any():
            diagnostics["incomplete_pre_release_minutes"] += 1
            audit(T, "reject", "incomplete_pre_release_minutes")
            continue
        contract = int(pre.instrument_id.iloc[0])
        if pre.instrument_id.nunique() != 1 or contract <= 0 or ("eligible" in pre and not pre.eligible.fillna(False).all()):
            diagnostics["ineligible_pre_release_minutes"] += 1
            audit(T, "reject", "ineligible_or_mixed_pre_release_minutes")
            continue
        H, L, P = float(pre.high.max()), float(pre.low.min()), float(pre.close.iloc[-1])
        location = five.index.get_indexer([T], method="pad")[0]
        if location < 0:
            diagnostics["atr_warmup_unavailable"] += 1
            audit(T, "reject", "no_prior_completed_atr")
            continue
        prior = five.iloc[location]
        atr_time = five.index[location]
        A = float(prior.atr14)
        if not _valid_bar(prior, contract) or not np.isfinite(A) or A <= 0 or T-atr_time >= pd.Timedelta(minutes=5):
            diagnostics["atr_warmup_unavailable"] += 1
            audit(T, "reject", "invalid_or_stale_latest_prior_atr")
            continue
        impulse_time = T + pd.Timedelta(minutes=5)
        if impulse_time not in five.index:
            diagnostics["missing_impulse_bar"] += 1
            audit(impulse_time, "reject", "missing_initial_five_minute_bar")
            continue
        impulse = five.loc[impulse_time]
        if not _valid_bar(impulse, contract) or pd.Timestamp(impulse.bar_start) != T or pd.Timestamp(impulse.bar_end) != impulse_time:
            diagnostics["ineligible_impulse_bar"] += 1
            audit(impulse_time, "reject", "ineligible_or_wrong_bounds_impulse")
            continue
        up = float(impulse.close) > H+.1+1e-9
        down = float(impulse.close) < L-.1-1e-9
        if not (up ^ down):
            diagnostics["no_initial_impulse"] += 1
            audit(impulse_time, "reject", "no_release_range_breakout")
            continue
        side = -1 if up else 1
        extreme_high, extreme_low = float(impulse.high), float(impulse.low)
        audit(impulse_time, "arm", "up_impulse" if up else "down_impulse",
              side=side, frozen_atr=A, pre_release_high=H,
              pre_release_low=L, pre_release_close=P)
        triggered = False
        for elapsed in (10, 15, 20):
            stamp = T + pd.Timedelta(minutes=elapsed)
            if stamp not in five.index:
                diagnostics["missing_trigger_bar_cancel"] += 1
                audit(stamp, "cancel", "missing_required_five_minute_bar")
                break
            trigger = five.loc[stamp]
            if not _valid_bar(trigger, contract) or pd.Timestamp(trigger.bar_start) != stamp-pd.Timedelta(minutes=5) or pd.Timestamp(trigger.bar_end) != stamp:
                diagnostics["ineligible_trigger_bar_cancel"] += 1
                audit(stamp, "cancel", "ineligible_or_roll_trigger_bar")
                break
            extreme_high = max(extreme_high, float(trigger.high))
            extreme_low = min(extreme_low, float(trigger.low))
            c, o = float(trigger.close), float(trigger.open)
            reverses = (L < c < H) and (c < o if side == -1 else c > o)
            if not reverses:
                continue
            stop = extreme_high+.1 if side == -1 else extreme_low-.1
            rows.append(dict(side=side, stop=stop, stop_distance=np.nan,
                hold_minutes=30, entry_reason="R20 verified BLS release failed impulse",
                instrument_id=contract, signal_time=stamp, source_available_at=stamp,
                target_r=1., frozen_atr=A, atr_available_at=atr_time,
                min_stop_distance=.5*A, target_floor=np.nan, target_ceiling=np.nan,
                arm_time=impulse_time, require_flat_since=pd.NaT,
                event_id=event.event_id, one_attempt_key=event.event_id,
                pre_release_high=H, pre_release_low=L, pre_release_close=P,
                publication_time=T, release_event=event.event,
                releaseperiod=event.releaseperiod, calendar_sourceURL=event.sourceURL,
                impulse_available_at=impulse_time))
            diagnostics["entry_intents"] += 1
            audit(stamp, "entry_intent", "first_completed_range_reentry", side=side, stop=stop)
            triggered = True
            break
        else:
            diagnostics["event_expired"] += 1
            audit(T+pd.Timedelta(minutes=20), "expire", "no_reversal_by_twenty_minutes")
        if triggered:
            diagnostics["consumed_events"] += 1
    signals = pd.DataFrame(rows)
    if signals.empty:
        signals = pd.DataFrame(columns=COLUMNS, index=pd.DatetimeIndex([], tz="UTC", name="fill_time"))
    else:
        signals.index = pd.DatetimeIndex(signals.signal_time, name="fill_time").as_unit("ns")
        signals = signals[COLUMNS].sort_index()
        if signals.index.has_duplicates:
            raise ValueError("Simultaneous calendar event entry intents need an explicit conflict policy")
    audit_frame = pd.DataFrame(audits)
    if len(audit_frame):
        audit_frame.index = pd.DatetimeIndex(audit_frame.pop("timestamp"), name="decision_time").as_unit("ns")
    else:
        audit_frame = pd.DataFrame(columns=["event_id", "action", "reason"], index=pd.DatetimeIndex([], tz="UTC"))
    config = dict(strategy_id="R20", name="CPI/NFP failed-release impulse", version="reversal-v1",
        signal_timeframe="5m", target_r=1., hold_minutes=30,
        max_entries_per_ny_session=2, one_per_direction=False, entry_timezone=NY,
        entry_start_minute=420, entry_end_minute=660,
        min_initial_risk_atr_multiple=.5,
        completion_assumption="bar_end is earliest completion; scheduled publication is not measured delivery",
        parameters=dict(calendar_source="official BLS archived release embargo headers",
            calendar_events=len(calendar), pre_release_minutes=15,
            impulse_minutes=5, trigger_completed_minutes=[10,15,20],
            breakout_buffer=.1, stop_buffer=.1, one_attempt_per_event=True,
            atr_freeze="latest completed eligible5m bar ending at/before publication, never after",
            initial_bar_entry_forbidden=True, baseline_target_r=1.,
            required_additional_slippage_stress_points_per_side=[.2,.5],
            publication_latency="unknown; embargo timestamp does not guarantee contemporaneous market receipt"))
    return dict(signals=signals, signal_audit=audit_frame, config=config,
                diagnostics=dict(diagnostics))
