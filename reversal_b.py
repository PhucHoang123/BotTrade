"""Frozen reversal candidates R15--R18, implemented in staged screens.

Completed availability timestamps index every source frame. These builders
create prospective next-minute-open intents and never execute orders.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NY = "America/New_York"


def _frame(market, name):
    frame = market[name].copy()
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
        raise ValueError("Sources require timezone-aware availability timestamps")
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError("Source availability must be unique and increasing")
    frame.index = frame.index.tz_convert("UTC").as_unit("ns")
    return frame


def _valid(frame):
    return frame.eligible.fillna(False).astype(bool) & frame.instrument_id.gt(0)


def _prior(frame, column, count=1):
    return frame.groupby("segment", sort=False)[column].shift(count)


def _rolling_prior(frame, column, count, function):
    return frame.groupby("segment", sort=False)[column].transform(
        lambda series: getattr(series.shift(1).rolling(count, min_periods=count), function)())


def _window(index, start=420, end=660):
    local = index.tz_convert(NY)
    clock = local.hour*60+local.minute
    return pd.Series((local.dayofweek < 5) & (clock >= start) & (clock < end), index=index)


def _session_labels(index):
    local = index.tz_convert(NY).tz_localize(None)
    return pd.Series((local+pd.Timedelta(hours=6)).strftime("%Y-%m-%d"), index=index)


def _config(strategy_id, hold=45, start=420, end=660, entries=2, one=False, **parameters):
    return dict(strategy_id=strategy_id, version="reversal-v1", signal_timeframe="5m",
                target_r=1., hold_minutes=hold, entry_timezone=NY,
                entry_start_minute=start, entry_end_minute=end,
                max_entries_per_ny_session=entries, max_filled_entries_per_session=entries,
                one_per_direction=one, parameters=parameters,
                availability_assumption="Bar end is earliest completion, not measured publication latency")


def _signals(frame, sides, eligible, frozen_atr, config, reason, *, stops=None,
             distances=None, floors=None, ceilings=None, event_keys=None,
             arm_times=None, extra=None):
    selected = pd.Series(eligible, index=frame.index).fillna(False) & _valid(frame)
    selected &= _window(frame.index, config["entry_start_minute"], config["entry_end_minute"])
    selected &= pd.Series(frozen_atr, index=frame.index).gt(0)
    out = pd.DataFrame(index=frame.index[selected])
    out["side"] = pd.Series(sides, index=frame.index).loc[out.index].astype(int)
    out["stop"] = np.nan if stops is None else pd.Series(stops, index=frame.index).loc[out.index]
    out["stop_distance"] = np.nan if distances is None else pd.Series(distances, index=frame.index).loc[out.index]
    out["frozen_atr"] = pd.Series(frozen_atr, index=frame.index).loc[out.index]
    out["min_stop_distance"] = .5*out.frozen_atr
    out["target_floor"] = np.nan if floors is None else pd.Series(floors, index=frame.index).loc[out.index]
    out["target_ceiling"] = np.nan if ceilings is None else pd.Series(ceilings, index=frame.index).loc[out.index]
    out["hold_minutes"] = config["hold_minutes"]
    out["entry_reason"] = reason
    out["signal_time"] = out.index
    out["source_available_at"] = out.index
    out["instrument_id"] = frame.loc[out.index, "instrument_id"].astype(int)
    out["event_id"] = pd.Series(event_keys, index=frame.index).loc[out.index]
    out["one_attempt_key"] = out.event_id
    out["arm_time"] = out.index if arm_times is None else pd.Series(arm_times, index=frame.index).loc[out.index]
    if extra:
        for key, values in extra.items():
            out[key] = pd.Series(values, index=frame.index).loc[out.index]
    out.index.name = "prospective_fill_time"
    return out


def _daily_context(market, five):
    daily = _frame(market, "daily_session")
    daily["session_return"] = daily.close/daily.open-1
    historical = daily.session_return.shift(1).rolling(20, min_periods=20)
    daily["return_mean"] = historical.mean()
    daily["return_sigma"] = historical.std(ddof=0)
    all_valid = _valid(daily).astype(int).rolling(21, min_periods=21).sum().eq(21)
    same = daily.instrument_id.rolling(21, min_periods=21).min().eq(
        daily.instrument_id.rolling(21, min_periods=21).max())
    dates = pd.Series(daily.index.tz_convert(NY).tz_localize(None).normalize(), index=daily.index)
    weekday = dates.dt.dayofweek
    expected = np.where(weekday.shift(1).eq(4), 3, 1)
    adjacent = dates.diff().dt.days.eq(expected) & weekday.lt(5)
    if len(adjacent):
        adjacent.iloc[0] = True
    contiguous = adjacent.astype(int).rolling(20, min_periods=20).sum().eq(20)
    daily["context_ready"] = all_valid & same & contiguous & daily.return_sigma.gt(0)
    daily["abnormal_up"] = daily.context_ready & daily.session_return.gt(daily.return_mean+2*daily.return_sigma)
    daily["abnormal_down"] = daily.context_ready & daily.session_return.lt(daily.return_mean-2*daily.return_sigma)
    right = daily[["instrument_id", "context_ready", "abnormal_up", "abnormal_down",
                   "session_return", "return_mean", "return_sigma"]].copy()
    right["daily_available_at"] = daily.index
    right["daily_session_date"] = dates.to_numpy()
    joined = pd.merge_asof(pd.DataFrame({"clock": five.index}), right.reset_index(drop=True),
                           left_on="clock", right_on="daily_available_at", direction="backward")
    joined.index = five.index
    # Do not call an older session 'prior' when a weekday record is absent.
    local_dates = pd.Series(five.index.tz_convert(NY).tz_localize(None).normalize(), index=five.index)
    lookup = {value: value-pd.offsets.BDay(1) for value in local_dates.unique()}
    expected_date = local_dates.map(lookup)
    ready = (joined.context_ready.fillna(False) & joined.instrument_id.eq(five.instrument_id)
             & joined.daily_session_date.eq(expected_date))
    diagnostics = dict(daily_session_rows=len(daily),
                       eligible_21_session_contexts=int(daily.context_ready.sum()),
                       lost_21_session_contexts=int((~daily.context_ready).sum()),
                       abnormal_up_sessions=int(daily.abnormal_up.sum()),
                       abnormal_down_sessions=int(daily.abnormal_down.sum()))
    return joined, ready, diagnostics


def build_r16(market):
    """Abnormal completed-session context, first next-session intraday reversal."""
    five = _frame(market, "5m")
    prior_low, prior_high = _prior(five, "low"), _prior(five, "high")
    atr = _prior(five, "atr14")
    context, context_ready, diagnostics = _daily_context(market, five)
    previous_times = pd.Series(five.index, index=five.index).groupby(five.segment, sort=False).shift(1)
    previous_local = previous_times.dt.tz_convert(NY)
    current_local = five.index.tz_convert(NY)
    previous_clock = previous_local.dt.hour*60+previous_local.dt.minute
    # A previous completed07:00--07:05 bar must exist; earliest fill07:10.
    prior_after_open = previous_clock.ge(425) & previous_local.dt.date.eq(pd.Series(current_local.date, index=five.index))
    ready = (_valid(five) & context_ready & atr.gt(0) & prior_after_open
             & _window(five.index, 420, 540))
    long = ready & context.abnormal_down.fillna(False) & five.close.gt(five.open) & five.close.gt(prior_high)
    short = ready & context.abnormal_up.fillna(False) & five.close.lt(five.open) & five.close.lt(prior_low)
    trigger = long ^ short
    labels = _session_labels(five.index)
    selected = pd.Series(False, index=five.index)
    selected.loc[trigger] = ~labels.loc[trigger].duplicated()
    keys = "R16:"+labels+":prior_abnormal_session"
    config = _config("R16", hold=60, end=540, entries=1,
                     prior_session_count=21, earlier_return_observations=20, sigma_multiple=2.,
                     population_standard_deviation=True, stop_atr_multiple=1., minimum_stop_atr_multiple=.5,
                     adjacent_weekday_sessions_required=True, allow_regular_weekend=True,
                     prior_atr_choice="Last completed5m bar immediately before trigger",
                     earliest_trigger_choice="07:10; preceding07:00--07:05 bar must be completed",
                     attempts="First qualifying reversal per NY session, consumed on intent")
    signals = _signals(five, np.where(long, 1, -1), selected, atr, config,
                       "Abnormal prior-session move reverses through previous5m extreme",
                       distances=atr, event_keys=keys, arm_times=context.daily_available_at,
                       extra={"daily_reference_available_at": context.daily_available_at,
                              "prior_session_return": context.session_return,
                              "historical_return_mean": context.return_mean,
                              "historical_return_sigma": context.return_sigma})
    diagnostics.update(input_bars=len(five), signals=len(signals),
                       context_unavailable_entry_bars=int((~context_ready & _window(five.index, 420, 540)).sum()),
                       eligible_context_entry_bars=int((context_ready & _window(five.index, 420, 540)).sum()))
    return dict(signals=signals, config=config, diagnostics=diagnostics)


def build_r17(market, repeat_events=False):
    """Prior12-bar range with exact13-close efficiency and repeated edge touches."""
    five = _frame(market, "5m")
    high = _rolling_prior(five, "high", 12, "max")
    low = _rolling_prior(five, "low", 12, "min")
    atr = _prior(five, "atr14")
    previous_close, oldest_close = _prior(five, "close"), _prior(five, "close", 13)
    changes = five.groupby("segment", sort=False).close.diff().abs().round(8)
    denominator = changes.groupby(five.segment, sort=False).transform(
        lambda values: values.shift(1).rolling(12, min_periods=12).sum())
    efficiency = (previous_close-oldest_close).abs().round(8)/denominator.where(denominator.gt(0))
    width = (high-low).round(8)
    ready = (_valid(five) & atr.gt(0) & oldest_close.notna() & efficiency.notna()
             & width.ge(2*atr) & width.le(5*atr) & efficiency.le(.25))
    lower_repeats = np.zeros(len(five), dtype=bool)
    upper_repeats = np.zeros(len(five), dtype=bool)
    if len(five) > 12:
        lows = np.lib.stride_tricks.sliding_window_view(five.low.to_numpy(), 12)[:-1]
        highs = np.lib.stride_tricks.sliding_window_view(five.high.to_numpy(), 12)[:-1]
        offsets = np.arange(12)
        lower_touch = lows <= (low+.15*atr).to_numpy()[12:, None]
        upper_touch = highs >= (high-.15*atr).to_numpy()[12:, None]
        lower_repeats[12:] = (np.where(lower_touch, offsets, -100).max(axis=1)
                              -np.where(lower_touch, offsets, 100).min(axis=1)) >= 3
        upper_repeats[12:] = (np.where(upper_touch, offsets, -100).max(axis=1)
                              -np.where(upper_touch, offsets, 100).min(axis=1)) >= 3
    touches_low, touches_high = five.low.le(low+.15*atr), five.high.ge(high-.15*atr)
    unambiguous = ~(touches_low & touches_high)
    long = (ready & lower_repeats & unambiguous & touches_low & five.close.ge(low+.30*atr)
            & five.close.gt(five.open) & five.low.ge(low-.25*atr))
    short = (ready & upper_repeats & unambiguous & touches_high & five.close.le(high-.30*atr)
             & five.close.lt(five.open) & five.high.le(high+.25*atr))
    labels = _session_labels(five.index)
    sides = np.where(long, 1, -1)
    keys = "R17:"+labels+pd.Series(np.where(long, ":lower", ":upper"), index=five.index)
    triggered = (long ^ short) & _window(five.index)
    selected = pd.Series(False, index=five.index)
    if repeat_events:
        # Require a fresh false-to-true rejection and at least three completed
        # bars between same-edge attempts. Rejected/busy intents consume it too.
        last_attempt = {}
        for i in np.flatnonzero(triggered.to_numpy()):
            same_previous = i > 0 and bool(triggered.iloc[i-1]) and keys.iloc[i-1] == keys.iloc[i]
            if not same_previous and i-last_attempt.get(keys.iloc[i], -100) >= 3:
                selected.iloc[i] = True
                last_attempt[keys.iloc[i]] = i
        keys = keys+':'+pd.Series(five.index.astype(str), index=five.index)
    else:
        selected.loc[triggered] = ~keys.loc[triggered].duplicated()
    midpoint = (high+low)/2
    stops = pd.Series(np.where(long, np.minimum(five.low, low)-.1,
                               np.maximum(five.high, high)+.1), index=five.index)
    config = _config("R17", one=True, range_prior_bars=12, efficiency_prior_closes=13,
                     efficiency_changes=12, maximum_efficiency=.25,
                     minimum_range_atr=2., maximum_range_atr=5., prior_touch_zone_atr=.15,
                     touch_separation_bars=3, close_rejection_atr=.30, maximum_edge_overshoot_atr=.25,
                     stop_buffer_points=.1, minimum_stop_atr_multiple=.5,
                     target_room="Actual-fill1R target cannot pass prior-range midpoint",
                     attempts="One intent per edge per NY futures session, including rejected entries")
    if repeat_events:
        config['parameters']['attempts'] = 'Fresh false-to-true rejection events; minimum three bars between same-edge attempts'
    signals = _signals(five, sides, selected, atr, config,
                       "Low-efficiency prior range edge rejects after separated touches",
                       stops=stops, event_keys=keys,
                       floors=pd.Series(np.where(short, midpoint, np.nan), index=five.index),
                       ceilings=pd.Series(np.where(long, midpoint, np.nan), index=five.index),
                       extra={"range_high": high, "range_low": low, "efficiency_ratio": efficiency})
    diagnostics = dict(input_bars=len(five), signals=len(signals),
                       qualified_range_efficiency_bars=int((ready & _window(five.index)).sum()),
                       unavailable_13_close_history_entry_bars=int((oldest_close.isna() & _window(five.index)).sum()),
                       lower_touch_qualified_bars=int((ready & lower_repeats & _window(five.index)).sum()),
                       upper_touch_qualified_bars=int((ready & upper_repeats & _window(five.index)).sum()))
    return dict(signals=signals, config=config, diagnostics=diagnostics)


def build_r15(market):
    """A completed volume/range climax gets exactly its next bar to confirm."""
    five = _frame(market, "5m")
    atr_before_event = _prior(five, "atr14")
    previous_close = _prior(five, "close")
    median = _rolling_prior(five, "volume", 60, "median")
    width = (five.high-five.low).round(8)
    true_range = pd.concat([width, (five.high-previous_close).abs().round(8),
                            (five.low-previous_close).abs().round(8)], axis=1).max(axis=1)
    upper_wick = (five.high-five[["open", "close"]].max(axis=1)).round(8)
    lower_wick = (five[["open", "close"]].min(axis=1)-five.low).round(8)
    close_above_low = (five.close-five.low).round(8)
    event_ready = (_valid(five) & _window(five.index) & atr_before_event.gt(0)
                   & median.gt(0) & five.volume.ge(2*median)
                   & true_range.ge(2*atr_before_event) & width.gt(0))
    climax_short = event_ready & upper_wick.ge(.5*width) & close_above_low.le(.4*width)
    climax_long = event_ready & lower_wick.ge(.5*width) & close_above_low.ge(.6*width)
    contradictory = climax_long & climax_short
    climax_short &= ~contradictory
    climax_long &= ~contradictory
    prior_short = climax_short.groupby(five.segment, sort=False).shift(1).fillna(False)
    prior_long = climax_long.groupby(five.segment, sort=False).shift(1).fillna(False)
    prior_high, prior_low = _prior(five, "high"), _prior(five, "low")
    atr = atr_before_event.groupby(five.segment, sort=False).shift(1)
    previous_time = pd.Series(five.index, index=five.index).groupby(five.segment, sort=False).shift(1)
    labels = _session_labels(five.index)
    previous_labels = labels.groupby(five.segment, sort=False).shift(1)
    next_bar = ((pd.Series(five.index, index=five.index)-previous_time).eq(pd.Timedelta(minutes=5))
                & previous_labels.eq(labels))
    long = (_valid(five) & next_bar & prior_long & five.close.gt(previous_close)
            & five.low.ge(prior_low))
    short = (_valid(five) & next_bar & prior_short & five.close.lt(previous_close)
             & five.high.le(prior_high))
    keys = pd.Series(["R15:"+str(time)+":"+str(side) for time, side in
                      zip(previous_time, np.where(long, 1, -1))], index=five.index)
    stops = pd.Series(np.where(long, prior_low-.1, prior_high+.1), index=five.index)
    config = _config("R15", hold=30, prior_volume_bars=60, volume_median_multiple=2.,
                     true_range_atr_multiple=2., wick_minimum_range_fraction=.5,
                     short_close_max_range_fraction=.4, long_close_min_range_fraction=.6,
                     trigger_next_bars=1, stop_buffer_points=.1, minimum_stop_atr_multiple=.5,
                     prior_atr_choice="Last completed5m bar before the climax",
                     attempts="One intent per climax event; immediately next bar only",
                     overlapping_climaxes="Distinct completed climax bars are separate events; common engine enforces one position")
    signal = _signals(five, np.where(long, 1, -1), long ^ short, atr, config,
                      "Next5m close confirms volume-climax rejection wick", stops=stops,
                      event_keys=keys, arm_times=previous_time,
                      extra={"climax_available_at": previous_time,
                             "atr_available_at": pd.Series(five.index, index=five.index).groupby(five.segment, sort=False).shift(2),
                             "climax_volume": _prior(five, "volume"),
                             "prior_volume_median": median.groupby(five.segment, sort=False).shift(1),
                             "climax_true_range": true_range.groupby(five.segment, sort=False).shift(1)})
    diagnostics = dict(input_bars=len(five), signals=len(signal),
                       prior_volume_warmup_unavailable=int((median.isna() & _window(five.index)).sum()),
                       eligible_climax_bars=int(event_ready.sum()),
                       short_climaxes=int(climax_short.sum()), long_climaxes=int(climax_long.sum()),
                       contradictory_climaxes=int(contradictory.sum()))
    return dict(signals=signal, config=config, diagnostics=diagnostics)


def build_r18(market):
    """Freeze the exact24-bar morning, then require its structural reversal."""
    five = _frame(market, "5m")
    observed_days = sorted(set(five.index.tz_convert(NY).strftime("%Y-%m-%d")))
    records = []
    diagnostics = dict(observed_weekday_mornings=0, incomplete_mornings=0,
                       prior_atr_unavailable_mornings=0, valid_mornings=0,
                       up_expansion_mornings=0, down_expansion_mornings=0)
    for label in observed_days:
        date = pd.Timestamp(label)
        if date.dayofweek >= 5:
            continue
        diagnostics["observed_weekday_mornings"] += 1
        start = (date+pd.Timedelta(hours=8, minutes=30)).tz_localize(NY).tz_convert("UTC")
        finish = (date+pd.Timedelta(hours=10, minutes=30)).tz_localize(NY).tz_convert("UTC")
        expected = pd.date_range(start+pd.Timedelta(minutes=5), finish, freq="5min").as_unit("ns")
        if not expected.isin(five.index).all():
            diagnostics["incomplete_mornings"] += 1
            continue
        morning = five.loc[expected]
        bounds_ok = True
        if "bar_start" in morning:
            bounds_ok &= pd.DatetimeIndex(pd.to_datetime(morning.bar_start, utc=True)).as_unit("ns").equals(expected-pd.Timedelta(minutes=5))
        if "bar_end" in morning:
            bounds_ok &= pd.DatetimeIndex(pd.to_datetime(morning.bar_end, utc=True)).as_unit("ns").equals(expected)
        if "available_at" in morning:
            bounds_ok &= pd.DatetimeIndex(pd.to_datetime(morning.available_at, utc=True)).as_unit("ns").equals(expected)
        if (not bounds_ok or not _valid(morning).all() or morning.instrument_id.nunique() != 1
                or morning.segment.nunique() != 1):
            diagnostics["incomplete_mornings"] += 1
            continue
        if start not in five.index:
            diagnostics["prior_atr_unavailable_mornings"] += 1
            continue
        preceding = five.loc[start]
        A = preceding.atr14
        if (not preceding.eligible or preceding.instrument_id != morning.instrument_id.iloc[0]
                or preceding.segment != morning.segment.iloc[0] or not np.isfinite(A) or A <= 0):
            diagnostics["prior_atr_unavailable_mornings"] += 1
            continue
        origin, end_close = float(morning.open.iloc[0]), float(morning.close.iloc[-1])
        closes = morning.close.to_numpy(dtype=float)
        previous = np.r_[origin, closes[:-1]]
        denominator = np.abs(np.round(closes-previous, 8)).sum()
        move = round(end_close-origin, 8)
        efficiency = abs(move)/denominator if denominator > 0 else np.nan
        up = move >= 3*A and efficiency >= .70
        down = -move >= 3*A and efficiency >= .70
        diagnostics["valid_mornings"] += 1
        diagnostics["up_expansion_mornings"] += int(up)
        diagnostics["down_expansion_mornings"] += int(down)
        records.append(dict(session=label, morning_available_at=finish, frozen_atr=float(A),
                            contract=int(morning.instrument_id.iloc[0]), segment_ref=morning.segment.iloc[-1],
                            direction=-1 if up else 1 if down else 0,
                            origin=origin, close_ref=end_close, efficiency=efficiency,
                            atr_available_at=start))
    columns = ["session", "morning_available_at", "frozen_atr", "contract", "segment_ref",
               "direction", "origin", "close_ref", "efficiency", "atr_available_at"]
    contexts = pd.DataFrame(records, columns=columns).set_index("session")
    labels = _session_labels(five.index)
    joined = labels.to_frame("session").join(contexts, on="session")
    available = pd.to_datetime(joined.morning_available_at, utc=True)
    ready = (_valid(five) & available.le(pd.Series(five.index, index=five.index))
             & joined.contract.eq(five.instrument_id) & joined.segment_ref.eq(five.segment)
             & _window(five.index, 630, 720))
    prior_low, prior_high = _rolling_prior(five, "low", 3, "min"), _rolling_prior(five, "high", 3, "max")
    long = ready & joined.direction.eq(1) & five.close.gt(five.open) & five.close.gt(prior_high)
    short = ready & joined.direction.eq(-1) & five.close.lt(five.open) & five.close.lt(prior_low)
    triggered = long ^ short
    selected = pd.Series(False, index=five.index)
    selected.loc[triggered] = ~labels.loc[triggered].duplicated()
    stops = pd.Series(np.where(long, np.minimum(five.low, prior_low)-.1,
                               np.maximum(five.high, prior_high)+.1), index=five.index)
    config = _config("R18", hold=45, start=630, end=720, entries=1,
                     morning_start_minute=510, morning_end_minute=630, morning_bars=24,
                     expansion_atr_multiple=3., minimum_morning_efficiency=.70,
                     structure_prior_bars=3, stop_buffer_points=.1, minimum_stop_atr_multiple=.5,
                     prior_atr_choice="Completed08:25--08:30 bar ending08:30, before morning range",
                     first_trigger_choice="10:30 inclusive; completed10:25--10:30 bar can trigger at morning availability",
                     attempts="First structural reversal intent per NY session, including rejected entries",
                     clock_difference="Entry window extends to12:00 NY instead of earlier11:00 default")
    signal = _signals(five, np.where(long, 1, -1), selected,
                      pd.to_numeric(joined.frozen_atr, errors="coerce"), config,
                      "Efficient morning expansion reverses prior-three-bar structure",
                      stops=stops, event_keys="R18:"+labels+":morning_expansion",
                      arm_times=available,
                      extra={"morning_available_at": available,
                             "atr_available_at": pd.to_datetime(joined.atr_available_at, utc=True),
                             "morning_open": joined.origin, "morning_close": joined.close_ref,
                             "morning_efficiency": joined.efficiency})
    diagnostics.update(input_bars=len(five), signals=len(signal))
    return dict(signals=signal, config=config, diagnostics=diagnostics)


def build_candidates(market, strategies=None):
    builders = {"R15": build_r15, "R16": build_r16, "R17": build_r17, "R18": build_r18}
    requested = set(builders) if strategies is None else set(strategies)
    return {sid: builder(market) for sid, builder in builders.items() if sid in requested}
