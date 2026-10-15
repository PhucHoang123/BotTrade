"""Cached MGC data and causal indicators for the frozen candidate comparison.

No networking. Prepared bars remain in the table even when ineligible, so a
backward availability join cannot silently skip a bad latest observation.
Only regular CME maintenance/weekend closures are classified here. Holidays,
early closes and absent no-trade minutes remain unresolved, conservatively.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

NY = "America/New_York"
OHLCV = ["open", "high", "low", "close", "volume"]
MINUTE_REL = Path("data/databento/MGC_v_0_20211014_20261014/candles.csv")


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def regular_market_open(times: pd.DatetimeIndex) -> np.ndarray:
    """Expected one-minute opens, excluding regular 17–18 and weekend closure."""
    local = times.tz_convert(NY)
    weekday, hour = local.dayofweek.to_numpy(), local.hour.to_numpy()
    return ((weekday < 4) & (hour != 17)) | ((weekday == 4) & (hour < 17)) | ((weekday == 6) & (hour >= 18))


def known_closed_gap(start: pd.Timestamp, end: pd.Timestamp) -> bool:
    """True only if [start,end) lies entirely in a regular closed interval."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if end <= start:
        return True
    local = start.tz_convert(NY)
    day = local.normalize()
    weekday = local.dayofweek
    if weekday < 4 and local.hour == 17:
        reopening = day + pd.DateOffset(hours=18)
    elif weekday == 4 and local.hour >= 17:
        reopening = day + pd.DateOffset(days=2, hours=18)
    elif weekday == 5:
        reopening = day + pd.DateOffset(days=1, hours=18)
    elif weekday == 6 and local.hour < 18:
        reopening = day + pd.DateOffset(hours=18)
    else:
        return False
    return end <= reopening.tz_convert("UTC")


def session_dates(times: pd.DatetimeIndex) -> pd.DatetimeIndex:
    local = times.tz_convert(NY)
    dates = local.tz_localize(None).normalize()
    return (dates + pd.to_timedelta((local.hour >= 18).astype("int64"), unit="D")).as_unit("ns")


def assign_segments(frame: pd.DataFrame) -> pd.Series:
    """Reset at invalid bars, a contract change, or an unexplained missing bar."""
    n = len(frame)
    if not n:
        return pd.Series([], index=frame.index, dtype="int64")
    starts = pd.DatetimeIndex(frame.bar_start)
    ends = pd.DatetimeIndex(frame.bar_end)
    eligible = frame.eligible.to_numpy(dtype=bool)
    contracts = frame.instrument_id.to_numpy(dtype="int64")
    reset = np.ones(n, dtype=bool)
    reset[1:] = (~eligible[1:]) | (~eligible[:-1]) | (contracts[1:] != contracts[:-1])
    gaps = np.flatnonzero(starts.asi8[1:] != ends.asi8[:-1]) + 1
    for i in gaps:
        if starts[i] < ends[i - 1] or not known_closed_gap(ends[i - 1], starts[i]):
            reset[i] = True
    return pd.Series(np.cumsum(reset), index=frame.index, dtype="int64")


def seeded_average(values: np.ndarray, segments: np.ndarray, length: int, alpha: float) -> np.ndarray:
    """SMA seed, then recursive EMA/Wilder update, never across a segment."""
    out = np.full(len(values), np.nan)
    total = 0.0
    count = 0
    previous = None
    current = np.nan
    for i, (value, segment) in enumerate(zip(values, segments)):
        if segment != previous or not np.isfinite(value):
            total, count, current = 0.0, 0, np.nan
            previous = segment
        if not np.isfinite(value):
            continue
        count += 1
        if count <= length:
            total += value
            if count == length:
                current = total / length
                out[i] = current
        else:
            current = alpha * value + (1 - alpha) * current
            out[i] = current
    return out


def indicators(frame: pd.DataFrame) -> pd.DataFrame:
    """Attach exact handoff EMA, ATR14, RSI2 and population Bollinger values."""
    frame = frame.copy()
    segment = frame.segment.to_numpy(dtype="int64")
    close = frame.close.to_numpy(dtype="float64")
    high = frame.high.to_numpy(dtype="float64")
    low = frame.low.to_numpy(dtype="float64")
    eligible = frame.eligible.to_numpy(dtype=bool)
    clean = np.where(eligible, close, np.nan)
    for length in (20, 50):
        frame[f"ema{length}"] = seeded_average(clean, segment, length, 2 / (length + 1))
    lag = np.roll(frame.ema50.to_numpy(), 5)
    lag[:5] = np.nan
    if len(frame) > 5:
        lag[5:] = np.where(segment[5:] == segment[:-5], lag[5:], np.nan)
    frame["ema50_lag5"] = lag
    previous = np.roll(close, 1)
    continuing = np.r_[False, segment[1:] == segment[:-1]]
    tr = np.where(continuing, np.maximum(high - low, np.maximum(abs(high - previous), abs(low - previous))), high - low)
    frame["atr14"] = seeded_average(np.where(eligible, tr, np.nan), segment, 14, 1 / 14)
    change = np.where(continuing & eligible, close - previous, np.nan)
    gain = seeded_average(np.maximum(change, 0), segment, 2, .5)
    loss = seeded_average(np.maximum(-change, 0), segment, 2, .5)
    with np.errstate(divide="ignore", invalid="ignore"):
        rsi = 100 - 100 / (1 + gain / loss)
    rsi = np.where((gain == 0) & (loss == 0), 50, rsi)
    rsi = np.where((gain > 0) & (loss == 0), 100, rsi)
    rsi = np.where((gain == 0) & (loss > 0), 0, rsi)
    frame["rsi2"] = rsi
    # Global rolling kernels are fast; a segment-boundary mask is equivalent to
    # grouped rolling because segment IDs are monotonically increasing.
    series = pd.Series(clean, index=frame.index)
    full_twenty = np.zeros(len(frame), dtype=bool)
    if len(frame) >= 20:
        full_twenty[19:] = segment[19:] == segment[:-19]
    frame["sma20"] = series.rolling(20, min_periods=20).mean().where(full_twenty)
    deviation = series.rolling(20, min_periods=20).std(ddof=0).where(full_twenty)
    frame["bb_upper"] = frame.sma20 + 2 * deviation
    frame["bb_lower"] = frame.sma20 - 2 * deviation
    frame["bb_width"] = (frame.bb_upper - frame.bb_lower) / frame.sma20
    full_hundred = np.zeros(len(frame), dtype=bool)
    if len(frame) > 100:
        full_hundred[100:] = segment[100:] == segment[:-100]
    frame["bb_q20"] = frame.bb_width.shift(1).rolling(100, min_periods=100).quantile(.2, interpolation="linear").where(full_hundred)
    return frame


def _validate_prices(frame: pd.DataFrame) -> None:
    values = frame[OHLCV + ["instrument_id"]].to_numpy()
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite market data")
    if not ((frame[["open", "high", "low", "close"]] > 0).all(axis=1) &
            (frame.low <= frame[["open", "close"]].min(axis=1)) &
            (frame.high >= frame[["open", "close"]].max(axis=1)) &
            (frame.high >= frame.low) & (frame.volume >= 0)).all():
        raise ValueError("Invalid OHLCV")


def _read_minute(path: Path) -> pd.DataFrame:
    names = ["timestamp", *OHLCV, "instrument_id"]
    frame = pd.read_csv(path, usecols=names, dtype={**{x: "float64" for x in OHLCV[:4]}, "volume": "int64", "instrument_id": "int64"})
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.pop("timestamp"), utc=True, format="ISO8601"), name="timestamp").as_unit("ns")
    if frame.empty or frame.index.has_duplicates or not frame.index.is_monotonic_increasing or not frame.index.equals(frame.index.floor("min")):
        raise ValueError("Empty, unordered, duplicate, or off-grid execution minutes")
    _validate_prices(frame)
    return frame


def _read_prepared(path: Path, minute_hash: str) -> tuple[pd.DataFrame, dict]:
    manifest = json.loads(path.with_suffix(".manifest.json").read_text(encoding="utf-8-sig"))
    actual = digest(path)
    if actual != manifest["sha256"]:
        raise ValueError("Prepared data hash mismatch: " + path.name)
    if manifest["source_schema_hashes"]["ohlcv-1m"] != minute_hash:
        raise ValueError("Minute/context provenance mismatch: " + path.name)
    names = ["bar_start", "bar_end", "available_at", *OHLCV, "instrument_ids", "multiple_contracts", "partial_period", "provider_quality_flagged", "coverage_uncertain"]
    frame = pd.read_csv(path, usecols=names, dtype={**{x: "float64" for x in OHLCV[:4]}, "volume": "int64", "instrument_ids": "string", **{x: "bool" for x in names[-4:]}})
    for column in ("bar_start", "bar_end", "available_at"):
        frame[column] = pd.to_datetime(frame[column], utc=True, format="ISO8601").dt.as_unit("ns")
    frame.index = pd.DatetimeIndex(frame.available_at, name="decision_time")
    if frame.empty or frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError("Invalid context availability sequence: " + path.name)
    if not ((frame.bar_start < frame.bar_end) & (frame.available_at >= frame.bar_end)).all():
        raise ValueError("Availability before bar completion")
    frame["instrument_id"] = pd.to_numeric(frame.instrument_ids.where(~frame.multiple_contracts, "0"), errors="raise").astype("int64")
    frame["eligible"] = ~(frame.multiple_contracts | frame.partial_period | frame.provider_quality_flagged)
    if path.stem in ("5m", "15m"):
        frame["eligible"] &= ~frame.coverage_uncertain
    _validate_prices(frame)
    return frame, {"file": str(path.resolve()), "sha256": actual, "rows": len(frame), "source_schema_hashes": manifest["source_schema_hashes"]}


def daily_eligibility(frame: pd.DataFrame, minute: pd.DataFrame) -> pd.DataFrame:
    """Require observed regular-open minutes; do not count scheduled closures."""
    frame = frame.copy()
    observed_labels = session_dates(minute.index)
    observed_open = regular_market_open(minute.index)
    observed = pd.Series(observed_open.astype("int64"), index=observed_labels).groupby(level=0).sum()
    expected = []
    labels = session_dates(pd.DatetimeIndex(frame.bar_start))
    for row in frame.itertuples():
        slots = pd.date_range(row.bar_start, row.bar_end, freq="min", inclusive="left")
        expected.append(int(regular_market_open(slots).sum()))
    frame["expected_open_minutes"] = expected
    frame["observed_open_minutes"] = observed.reindex(labels, fill_value=0).to_numpy()
    frame["unobserved_open_minutes"] = (frame.expected_open_minutes - frame.observed_open_minutes).clip(lower=0)
    frame["eligible"] &= (frame.unobserved_open_minutes == 0) & (frame.expected_open_minutes > 0)
    return frame


def add_session_vwap(five: pd.DataFrame, minute: pd.DataFrame) -> pd.DataFrame:
    """Minute typical-price VWAP snapshots available only after observed minutes."""
    five = five.copy()
    labels = session_dates(minute.index).asi8
    contracts = minute.instrument_id.to_numpy()
    reset = np.r_[True, (labels[1:] != labels[:-1]) | (contracts[1:] != contracts[:-1])]
    group = np.cumsum(reset)
    volume = minute.volume.to_numpy(dtype="float64")
    typical = (minute.high.to_numpy() + minute.low.to_numpy() + minute.close.to_numpy()) / 3
    def cumulative(value):
        return pd.Series(value).groupby(group, sort=False).cumsum().to_numpy()
    total = cumulative(volume)
    numerator = cumulative(volume * typical)
    squared = cumulative(volume * typical * typical)
    observed = cumulative(np.ones(len(minute), dtype="int64"))
    with np.errstate(divide="ignore", invalid="ignore"):
        vwap = np.where(total > 0, numerator / total, np.nan)
        sigma = np.sqrt(np.maximum(squared / total - vwap * vwap, 0))
    # Missing regular-open observations within a session are quality uncertainty.
    uncertain = np.zeros(len(minute), dtype=bool)
    new_sessions = np.r_[True, labels[1:] != labels[:-1]]
    for i in np.flatnonzero(new_sessions):
        label = pd.Timestamp(labels[i])
        opening = (label - pd.Timedelta(days=1) + pd.Timedelta(hours=18)).tz_localize(NY).tz_convert("UTC")
        if minute.index[i] > opening and not known_closed_gap(opening, minute.index[i]):
            uncertain[i] = True
    minute_ns = minute.index.as_unit("ns").asi8
    discontinuities = np.flatnonzero(np.diff(minute_ns) != 60_000_000_000) + 1
    for i in discontinuities:
        if not reset[i] and not known_closed_gap(minute.index[i - 1] + pd.Timedelta(minutes=1), minute.index[i]):
            uncertain[i] = True
    uncertain = pd.Series(uncertain).groupby(group, sort=False).cummax().to_numpy()
    positions = np.searchsorted(minute_ns + 60_000_000_000, five.index.as_unit("ns").asi8, side="right") - 1
    valid = positions >= 0
    for name, values in (("vwap", vwap), ("sigma", sigma), ("observed_minutes", observed)):
        output = np.full(len(five), np.nan)
        output[valid] = values[positions[valid]]
        five[name] = output
    five["vwap_coverage_uncertain"] = False
    five.loc[valid, "vwap_coverage_uncertain"] = uncertain[positions[valid]]
    # Never carry the previous session/contract's final snapshot into a new bar.
    snapshots_same = valid.copy()
    snapshots_same[valid] &= (contracts[positions[valid]] == five.instrument_id.to_numpy()[valid]) & (labels[positions[valid]] == session_dates(pd.DatetimeIndex(five.bar_start)).asi8[valid])
    five.loc[~snapshots_same, ["vwap", "sigma", "observed_minutes"]] = np.nan
    return five


def load_market(root: Path, prepared: Path) -> dict:
    """Read verified local caches, returning minute opens and completed contexts."""
    root, prepared = Path(root), Path(prepared)
    if not prepared.is_absolute():
        prepared = root / prepared
    minute_path = root / MINUTE_REL
    minute_hash = digest(minute_path)
    minute = _read_minute(minute_path)
    quality_path = minute_path.parent / "dataset_conditions.json"
    if not quality_path.exists():
        raise ValueError("Cached provider quality metadata missing")
    conditions = json.loads(quality_path.read_text(encoding="utf-8-sig"))
    flagged_dates = {str(item["date"])[:10] for item in conditions if item.get("condition") != "available"}
    minute["provider_quality_flagged"] = minute.index.strftime("%Y-%m-%d").isin(flagged_dates)
    minute["eligible"] = ~minute.provider_quality_flagged
    market = {"minute": minute}
    audit = {"minute": {"file": str(minute_path.resolve()), "sha256": minute_hash, "rows": len(minute), "provider_flagged_rows": int(minute.provider_quality_flagged.sum()), "provider_flagged_utc_dates": sorted(flagged_dates)}, "timeframes": {}}
    for name in ("5m", "15m", "1h", "daily_session"):
        frame, provenance = _read_prepared(prepared / (name + ".csv"), minute_hash)
        if name == "daily_session":
            frame = daily_eligibility(frame, minute)
        frame["segment"] = assign_segments(frame)
        if name != "daily_session":
            frame = indicators(frame)
        if name == "5m":
            frame = add_session_vwap(frame, minute)
        market[name] = frame
        provenance.update(eligible_rows=int(frame.eligible.sum()), invalid_rows=int((~frame.eligible).sum()), segments=int(frame.segment.nunique()), provider_flagged=int(frame.provider_quality_flagged.sum()), coverage_uncertain=int(frame.coverage_uncertain.sum()))
        audit["timeframes"][name] = provenance
    audit["assumptions"] = [
        "All context rows, including invalid latest rows, retained; backward joins by available_at only.",
        "available_at=bar_end is earliest theoretical completion, not measured publication latency.",
        "5m/15m reject any unobserved source slot; native hour retains native-level coverage eligibility.",
        "Daily references require all regular-open minute observations, excluding only daily maintenance and weekends.",
        "Holidays, early closes and zero-trade absent minutes remain unresolved; session rejection is conservative.",
        "Indicators reset at invalid observations, unexplained gaps and contract changes; normal closures preserve history.",
        "VWAP uses minute typical price, resets at18NY and roll; observed missing minutes are flagged, never zero-filled.",
        "Minute eligibility rejects cached dataset-level degraded UTC dates; these flags do not establish instrument-specific corruption.",
    ]
    market["audit"] = audit
    return market
