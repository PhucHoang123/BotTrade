"""First-to-last half-hour intraday momentum adaptation for MGC.

The research rule follows Jin, Kearney, Li, and Yang (2020): use the sign of
the first half-hour return as the direction for a trade in the last half-hour.
Here the rule is applied separately to the requested London and New York
windows.  It is an adaptation, not a claim that their Chinese-futures result
already establishes an edge in MGC.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


STRATEGY_ID = "MGC_FLHM"
STRATEGY_NAME = "First-to-last half-hour session momentum"
SESSIONS = (
    {
        "name": "London", "timezone": "Europe/London",
        "start": 8 * 60, "end": 11 * 60,
    },
    {
        "name": "New York", "timezone": "America/New_York",
        "start": 7 * 60, "end": 14 * 60,
    },
)
SIGNAL_COLUMNS = [
    "side", "stop", "stop_distance", "hold_minutes", "entry_reason",
    "instrument_id", "signal_time", "source_available_at", "strategy_id",
    "momentum_session", "first_half_hour_return", "first_half_hour_open",
    "first_half_hour_close", "first_half_hour_high", "first_half_hour_low",
    "first_half_hour_volume", "final_half_hour_start",
]


def _complete_block(block: pd.DataFrame, expected: pd.DatetimeIndex) -> bool:
    return (
        len(block) == len(expected)
        and block.index.equals(expected)
        and bool(block.eligible.fillna(False).all())
        and block.instrument_id.nunique() == 1
        and int(block.instrument_id.iloc[0]) > 0
    )


def _session_signals(minute: pd.DataFrame, session: dict,
                     eligible_dates: set[str] | None) -> list[dict]:
    timezone = session["timezone"]
    local = minute.index.tz_convert(timezone)
    clock = local.hour * 60 + local.minute
    weekday = local.dayofweek < 5
    inside = weekday & (clock >= session["start"]) & (clock < session["end"])
    work = minute.loc[inside].copy()
    work["local_date"] = local[inside].tz_localize(None).normalize()
    rows: list[dict] = []
    for local_date, group in work.groupby("local_date", sort=True):
        date_text = pd.Timestamp(local_date).date().isoformat()
        if eligible_dates is not None and date_text not in eligible_dates:
            continue
        day = pd.Timestamp(local_date).tz_localize(timezone)
        first_start = day + pd.Timedelta(minutes=session["start"])
        first_end = first_start + pd.Timedelta(minutes=30)
        final_start = day + pd.Timedelta(minutes=session["end"] - 30)
        final_end = day + pd.Timedelta(minutes=session["end"])
        expected_first = pd.date_range(
            first_start, first_end, freq="min", inclusive="left"
        ).tz_convert("UTC").as_unit("ns")
        expected_final = pd.date_range(
            final_start, final_end, freq="min", inclusive="left"
        ).tz_convert("UTC").as_unit("ns")
        first = group.loc[group.index.isin(expected_first)]
        final = group.loc[group.index.isin(expected_final)]
        if not _complete_block(first, expected_first):
            continue
        if not _complete_block(final, expected_final):
            continue
        if int(first.instrument_id.iloc[0]) != int(final.instrument_id.iloc[0]):
            continue
        opening = float(first.open.iloc[0])
        closing = float(first.close.iloc[-1])
        move = closing - opening
        if abs(move) < 1e-12:
            continue
        fill_time = expected_final[0]
        source_available = expected_first[-1] + pd.Timedelta(minutes=1)
        rows.append({
            "prospective_fill_time": fill_time,
            "side": 1 if move > 0 else -1,
            "stop": np.nan,
            "stop_distance": 1_000.0,
            "hold_minutes": 30,
            "entry_reason": (
                f"{session['name']} first-half-hour return sign; "
                "trade final half-hour"
            ),
            "instrument_id": int(first.instrument_id.iloc[0]),
            "signal_time": source_available,
            "source_available_at": source_available,
            "strategy_id": STRATEGY_ID,
            "momentum_session": session["name"],
            "first_half_hour_return": closing / opening - 1,
            "first_half_hour_open": opening,
            "first_half_hour_close": closing,
            "first_half_hour_high": float(first.high.max()),
            "first_half_hour_low": float(first.low.min()),
            "first_half_hour_volume": int(first.volume.sum()),
            "final_half_hour_start": fill_time,
        })
    return rows


def build_candidate(minute: pd.DataFrame,
                    eligible_dates: set[str] | None = None) -> dict:
    if not isinstance(minute.index, pd.DatetimeIndex) or minute.index.tz is None:
        raise ValueError("Minute data needs a timezone-aware index")
    if minute.index.has_duplicates or not minute.index.is_monotonic_increasing:
        raise ValueError("Minute data needs a unique increasing index")
    rows = []
    for session in SESSIONS:
        rows.extend(_session_signals(minute, session, eligible_dates))
    if rows:
        signals = pd.DataFrame(rows).set_index("prospective_fill_time")
        signals.index = pd.DatetimeIndex(
            signals.index, name="prospective_fill_time"
        ).tz_convert("UTC").as_unit("ns")
        signals = signals.sort_index(kind="mergesort")
    else:
        signals = pd.DataFrame(
            columns=SIGNAL_COLUMNS,
            index=pd.DatetimeIndex([], tz="UTC", name="prospective_fill_time"),
        )
    if signals.index.has_duplicates:
        raise ValueError("Session definitions produced duplicate fill times")
    entry_windows = [
        {
            "timezone": item["timezone"],
            "start": item["end"] - 30,
            "end": item["end"],
            "label": f"{item['name']} final half-hour",
        }
        for item in SESSIONS
    ]
    return {
        "signals": signals[SIGNAL_COLUMNS],
        "config": {
            "strategy_id": STRATEGY_ID,
            "name": STRATEGY_NAME,
            "version": "mgc-first-last-half-hour-momentum-2026-v1",
            "entry_windows": entry_windows,
            "target_r": 1_000.0,
            "one_per_direction": False,
            "max_entries_per_ny_session": 2,
            "max_filled_entries_per_session": 2,
            "parameters": {
                "direction": "sign of completed first 30-minute return",
                "entry": "open of final 30-minute interval",
                "exit": "open at 30-minute deadline; no research stop/target expected",
                "sessions": [
                    "London 08:00-11:00 Europe/London",
                    "New York 07:00-14:00 America/New_York",
                ],
                "position": "one MGC contract",
            },
        },
        "diagnostics": {
            "signal_count": len(signals),
            "long_signals": int(signals.side.eq(1).sum()) if len(signals) else 0,
            "short_signals": int(signals.side.eq(-1).sum()) if len(signals) else 0,
            "session_counts": {
                str(key): int(value) for key, value in
                signals.momentum_session.value_counts().items()
            } if len(signals) else {},
        },
    }
