"""One counted S08 variant: retain only signals aligned with completed H1 trend.

This module filters the frozen baseline's entry intents. It does not change
ATR, stops, targets, execution clocks, holding periods, entry caps, or sizing.
"""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd

from candidate_b import build_s08, _frame, _latest_context


def build_s08_hourly(market: dict) -> dict:
    """Return S08_H1 with latest-hour barriers and auditable causal context."""
    baseline = build_s08(market)
    signals = baseline["signals"]
    hour = _frame(market, "1h")
    columns = ["close", "ema50", "ema50_lag5", "eligible", "instrument_id"]
    if "bar_start" in hour:
        columns.append("bar_start")
    # Retain invalid rows in the join. No search around an ineligible, stale,
    # wrong-contract, or indicator-warmup latest bar is permitted.
    context = _latest_context(signals, hour, columns, "hour_")
    age = pd.Series(signals.index, index=signals.index) - context.hour_context_clock
    finite = np.isfinite(context[["hour_close", "hour_ema50", "hour_ema50_lag5"]]).all(axis=1)
    ready = (context.hour_eligible.fillna(False).astype(bool)
             & context.hour_instrument_id.eq(signals.instrument_id)
             & age.ge(pd.Timedelta(0)) & age.lt(pd.Timedelta(hours=1))
             & finite)
    long = (ready & context.hour_close.gt(context.hour_ema50)
            & context.hour_ema50.gt(context.hour_ema50_lag5))
    short = (ready & context.hour_close.lt(context.hour_ema50)
             & context.hour_ema50.lt(context.hour_ema50_lag5))
    allowed = ((signals.side.eq(1) & long) | (signals.side.eq(-1) & short))
    kept = signals.loc[allowed].copy()
    kept["hourly_available_at"] = context.loc[kept.index, "hour_context_clock"]
    if "hour_bar_start" in context:
        kept["hourly_bar_start"] = context.loc[kept.index, "hour_bar_start"]
    for name in ("close", "ema50", "ema50_lag5", "instrument_id"):
        kept["hourly_" + name] = context.loc[kept.index, "hour_" + name]

    config = deepcopy(baseline["config"])
    config.update(strategy_id="S08_H1", version="hourly-trend-v1",
                  parent_strategy="S08", parent_version=baseline["config"]["version"])
    config["hourly_trend_filter"] = {
        "timeframe": "1h", "ema_length": 50, "slope_lag_completed_bars": 5,
        "long": "latest close > EMA50 and EMA50 > EMA50 lag5",
        "short": "latest close < EMA50 and EMA50 < EMA50 lag5",
        "join": "latest available_at <= signal availability; exact matches allowed",
        "context_age": "0 <= age < 60 elapsed minutes",
        "same_contract_required": True, "latest_eligible_required": True,
        "full_indicator_warmup_required": True,
        "invalid_latest_blocks": True,
        "scope": "entry-intent filter only; baseline stops/2R/holds/caps/clocks unchanged",
        "selection": "one predeclared variant; no incremental parameter tuning",
    }
    diagnostics = dict(baseline["diagnostics"])
    diagnostics.update(
        parent_strategy="S08", baseline_intents=len(signals),
        trend_unavailable=int((~ready).sum()),
        rejected_opposed=int((ready & ~allowed).sum()),
        signals=len(kept), hourly_filter_accepted=len(kept),
        incremental_parameter_tuning=False,
    )
    result = dict(baseline)
    audit = signals.copy()
    audit['hourly_available_at'] = context.hour_context_clock
    if 'hour_bar_start' in context:
        audit['hourly_bar_start'] = context.hour_bar_start
    for name in ('close', 'ema50', 'ema50_lag5', 'instrument_id'):
        audit['hourly_' + name] = context['hour_' + name]
    audit['hourly_context_ready'] = ready
    audit['accepted'] = allowed
    audit['filter_reason'] = np.where(~ready, 'hourly_context_unavailable',
                                      np.where(allowed, 'aligned', 'opposed_or_flat'))
    result.update(signals=kept, config=config, diagnostics=diagnostics, signal_audit=audit)
    return result
