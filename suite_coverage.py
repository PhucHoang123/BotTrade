"""Retrospective common morning eligibility; never a proposed live filter.

Requiring an entire future morning to be observed selects on future coverage.
Every strategy must be gated by the identical resulting dates, and reports must
name that selection bias. Absent zero-trade minutes and holidays remain unknown.
"""
from __future__ import annotations

import pandas as pd

NY = "America/New_York"


def build_coverage(minute: pd.DataFrame) -> pd.DataFrame:
    """Weekday civil dates, with exact same-contract opens02:00..14:00 NY."""
    if not isinstance(minute.index, pd.DatetimeIndex) or minute.index.tz is None:
        raise ValueError("Coverage requires timezone-aware minute-open index")
    if minute.index.has_duplicates or not minute.index.is_monotonic_increasing:
        raise ValueError("Coverage minutes must be ordered and unique")
    if "instrument_id" not in minute:
        raise ValueError("Coverage requires instrument IDs")
    dates = pd.date_range("2021-10-14", "2026-10-14", inclusive="left", freq="B")
    local = minute.index.tz_convert(NY)
    minute_dates = local.strftime("%Y-%m-%d")
    selected = (local.hour >= 2) & ((local.hour < 14) | ((local.hour == 14) & (local.minute == 0)))
    groups = minute.loc[selected].groupby(minute_dates[selected], sort=False)
    rows = []
    for day in dates:
        label = day.strftime("%Y-%m-%d")
        start = (day + pd.Timedelta(hours=2)).tz_localize(NY).tz_convert("UTC")
        finish = (day + pd.Timedelta(hours=14)).tz_localize(NY).tz_convert("UTC")
        expected = pd.date_range(start, finish, freq="min", inclusive="both")
        subset = groups.get_group(label) if label in groups.indices else minute.iloc[:0]
        # Equality tests both presence and exact grid alignment; no jumping gaps.
        observed = subset.index.intersection(expected)
        missing = len(expected.difference(subset.index))
        extra = len(subset.index.difference(expected))
        contracts = subset.instrument_id.astype("int64")
        ids = sorted(set(contracts.tolist()))
        rolls = int((contracts.diff().iloc[1:] != 0).sum())
        provider = int(subset.provider_quality_flagged.astype(bool).sum()) if "provider_quality_flagged" in subset else 0
        ineligible = int((~subset.eligible.astype(bool)).sum()) if "eligible" in subset else 0
        reasons = []
        if missing: reasons.append("missing_or_no_trade_minutes")
        if extra: reasons.append("off_grid_minutes")
        if len(ids) != 1: reasons.append("missing_or_multiple_contracts")
        if provider: reasons.append("provider_dataset_quality_flag")
        if ineligible: reasons.append("ineligible_execution_minutes")
        rows.append(dict(date=label, eligible=not reasons, expected_minutes=len(expected),
            observed_minutes=len(observed), missing_minutes=missing, extra_minutes=extra,
            contracts=len(ids), instrument_ids="|".join(map(str, ids)),
            contract_transitions=rolls, provider_flagged_minutes=provider,
            ineligible_minutes=ineligible, reason="|".join(reasons) if reasons else "complete_same_contract_morning",
            window_start=start, window_end=finish))
    return pd.DataFrame(rows)
