"""Explicit execution periods; strategy builders retain all causal warmup data."""
from __future__ import annotations

from datetime import date

import pandas as pd


def _utc_date(value):
    try:
        parsed = date.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("Period bounds must be ISO dates YYYY-MM-DD (UTC)") from exc
    if parsed.isoformat() != value:
        raise ValueError("Period bounds must be ISO dates YYYY-MM-DD (UTC)")
    return pd.Timestamp(parsed, tz="UTC")


def select_period(minute, start=None, end=None):
    """Return execution minutes and provenance for [start, end) UTC dates.

    The full market must be used to build indicators/signals BEFORE this call.
    Omitted bounds use the actual cached minute span. Explicit dates cannot
    extend beyond the UTC calendar days represented by the native cache.
    """
    index = minute.index
    if (not isinstance(index, pd.DatetimeIndex) or index.tz is None
            or index.empty or index.has_duplicates or not index.is_monotonic_increasing):
        raise ValueError("Period selection requires nonempty ordered unique timezone-aware minutes")
    index = index.tz_convert("UTC")
    first, last = index[0], index[-1]
    left = _utc_date(start) if start is not None else first
    right = _utc_date(end) if end is not None else last + pd.Timedelta(minutes=1)
    if left >= right:
        raise ValueError("Period start must precede exclusive end")
    if left < first.normalize() or right > last.normalize() + pd.Timedelta(days=1):
        raise ValueError("Requested period extends beyond cached UTC calendar days")
    selected = minute.loc[(index >= left) & (index < right)].copy()
    if selected.empty:
        raise ValueError("Requested period contains no cached execution minutes")
    return selected, dict(
        limited=start is not None or end is not None,
        start_inclusive=left.isoformat(), end_exclusive=right.isoformat(),
        boundary_timezone="UTC", execution_first=selected.index[0].isoformat(),
        execution_last=selected.index[-1].isoformat(), execution_minutes=len(selected),
        warmup_first=first.isoformat(), warmup_minutes_before_start=int((index < left).sum()),
        indicator_context="Full verified market retained before execution slicing; no pre-period trades or account state carried",
        account_initial_equity=25000., account_initial_loss_floor=24000.,
        account_reset="Fresh account once at selected execution start; no resets within the run",
    )


def slice_candidate(candidate, period):
    """Copy and gate dated execution intents, never rebuild/reset indicators."""
    left, right = pd.Timestamp(period["start_inclusive"]), pd.Timestamp(period["end_exclusive"])
    result = {key: value for key, value in candidate.items() if key != "_execution_cache"}
    for key in ("signals", "mean_exit", "signal_audit"):
        if key in result:
            frame = result[key]
            result[key] = frame.loc[(frame.index >= left) & (frame.index < right)].copy()
    result["diagnostics"] = dict(candidate.get("diagnostics", {}))
    result["diagnostics"].update(
        full_context_signals=len(candidate["signals"]),
        execution_period_signals=len(result["signals"]),
        builder_diagnostics_scope="Full warmup context; execution_period_signals counts selected intents",
    )
    return result


def slice_coverage(coverage, period):
    """Keep only complete NY qualification windows inside execution bounds."""
    left, right = pd.Timestamp(period["start_inclusive"]), pd.Timestamp(period["end_exclusive"])
    starts = pd.to_datetime(coverage["window_start"], utc=True)
    ends = pd.to_datetime(coverage["window_end"], utc=True)
    selected = coverage.loc[(starts >= left) & (ends < right)].copy()
    if selected.empty:
        raise ValueError("Requested period contains no complete coverage qualification windows")
    return selected
