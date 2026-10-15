"""Two separately counted S08 experiments; no combinations or risk changes.

S08_R15 changes only the configured target from 2R to 1.5R. S08_BODY retains
baseline execution rules and filters intents by the completed signal candle's
directional body as a fraction of its high-low range.
"""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd

from candidate_b import build_s08, _frame


def _config(baseline, strategy_id, version):
    config = deepcopy(baseline["config"])
    config.update(strategy_id=strategy_id, version=version,
                  parent_strategy="S08", parent_version=baseline["config"]["version"])
    return config


def build_s08_target15(market: dict) -> dict:
    """Keep every S08 intent and change the actual-fill target multiplier only."""
    baseline = build_s08(market)
    config = _config(baseline, "S08_R15", "target-1p5r-v1")
    config["target_r"] = 1.5
    signals = baseline["signals"].copy()
    audit = signals.copy()
    audit["accepted"] = True
    audit["reason"] = "Original S08 intent retained; target multiplier is 1.5R"
    diagnostics = dict(baseline["diagnostics"])
    diagnostics.update(baseline_intents=len(signals), accepted_intents=len(signals),
                       rejected_intents=0, incremental_parameter_tuning=False)
    result = dict(baseline)
    result.update(signals=signals, config=config, diagnostics=diagnostics,
                  signal_audit=audit)
    return result


def build_s08_body(market: dict) -> dict:
    """Require directional body / completed signal-candle range >= 0.50."""
    baseline = build_s08(market)
    signals = baseline["signals"]
    frame = _frame(market, "15m")
    source = frame.reindex(signals.index)
    present = pd.Series(signals.index.isin(frame.index), index=signals.index)
    available = (pd.to_datetime(source.available_at, utc=True)
                 if "available_at" in source else pd.Series(source.index, index=source.index))
    complete = available.eq(pd.Series(signals.index, index=signals.index))
    if "bar_end" in source:
        complete &= pd.to_datetime(source.bar_end, utc=True).le(available)
    same_contract = source.instrument_id.eq(signals.instrument_id)
    eligible = source.eligible.fillna(False).astype(bool)
    prices = source[["open", "high", "low", "close"]]
    finite = np.isfinite(prices).all(axis=1)
    valid_ohlc = (finite & prices.gt(0).all(axis=1)
                  & source.high.ge(source[["open", "close"]].max(axis=1))
                  & source.low.le(source[["open", "close"]].min(axis=1))
                  & source.high.ge(source.low))
    # Preserve inclusive decimal-price boundaries despite binary subtraction.
    # Eight decimals is finer than the MGC 0.1-point tick; this is not a filter
    # tolerance or a changed threshold.
    candle_range = (source.high - source.low).round(8)
    direction_body = ((source.close - source.open) * signals.side).round(8)
    fraction = direction_body / candle_range.where(candle_range.gt(0))
    data_ready = present & complete & same_contract & eligible & valid_ohlc
    accepted = data_ready & candle_range.gt(0) & fraction.ge(.50)
    reasons = np.select([
        ~present, ~complete, ~same_contract, ~eligible, ~valid_ohlc,
        candle_range.le(0), ~fraction.ge(.50),
    ], [
        "source_missing", "source_not_completed_at_signal", "source_contract_mismatch",
        "source_ineligible", "invalid_source_ohlc", "zero_source_range",
        "directional_body_below_0.50",
    ], default="accepted")

    audit = signals.copy()
    audit["accepted"] = accepted
    audit["reason"] = reasons
    audit["directional_body_fraction"] = fraction
    audit["audit_source_available_at"] = available
    audit["source_instrument_id"] = source.instrument_id
    for column in ("open", "high", "low", "close"):
        audit["source_" + column] = source[column]
    kept = signals.loc[accepted].copy()
    kept["directional_body_fraction"] = fraction.loc[kept.index]
    config = _config(baseline, "S08_BODY", "directional-body-v1")
    config["directional_body_filter"] = {
        "timeframe": "15m", "minimum_fraction": .50, "threshold_inclusive": True,
        "long_fraction": "(close - open) / (high - low)",
        "short_fraction": "(open - close) / (high - low)",
        "source": "same signal availability, completed eligible 15m candle, same contract",
        "reject_zero_range": True, "reject_invalid_ohlc": True,
        "scope": "entry-intent filter only; baseline ATR/stop/2R/hold/caps/clocks unchanged",
        "selection": "one predeclared variant; no combinations or incremental tuning",
    }
    diagnostics = dict(baseline["diagnostics"])
    diagnostics.update(
        baseline_intents=len(signals), signals=len(kept), accepted_intents=len(kept),
        rejected_intents=int((~accepted).sum()),
        rejected_source=int((~data_ready).sum()),
        rejected_zero_range=int((data_ready & candle_range.le(0)).sum()),
        rejected_body=int((data_ready & candle_range.gt(0) & ~fraction.ge(.50)).sum()),
        incremental_parameter_tuning=False,
    )
    result = dict(baseline)
    result.update(signals=kept, config=config, diagnostics=diagnostics,
                  signal_audit=audit)
    return result


def build_variants(market: dict) -> dict:
    return {"S08_R15": build_s08_target15(market), "S08_BODY": build_s08_body(market)}
