"""Replay cached MNQ bars against the frozen upstream candidate artifacts.

This is a read-only, no-network diagnostic. It compares the forward signal
engine's timestamps, sides, contracts, and structural stops with the original
research generators. It intentionally compares candidates before account
sizing or realized outcomes.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
from typing import Iterable


PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from paper_trading.models import CompletedBar
from paper_trading.safeguards import CASH_SLEEVE, TREND_SLEEVE
from paper_trading.signals import MiddleSignalEngine


DEFAULT_REPLAY_START = "2025-12-01T00:00:00+00:00"
DEFAULT_COMPARE_START = "2026-01-05T00:00:00+00:00"
DEFAULT_COMPARE_END = "2026-01-10T00:00:00+00:00"


def _time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("parity timestamps must include a timezone")
    return parsed.astimezone(timezone.utc)


def _key(
    sleeve: str, execute_at: datetime, signal_at: datetime, side: int,
    instrument: str, stop: float,
) -> tuple:
    return (
        sleeve, execute_at.isoformat(), signal_at.isoformat(), int(side),
        str(instrument), round(float(stop), 9),
    )


def _expected_rows(project: Path, start: datetime, end: datetime) -> list[tuple]:
    rows: list[tuple] = []
    trend_path = (
        project / "outputs" / "mnq-scalp-walkforward-20261020-02"
        / "opportunities.csv"
    )
    with trend_path.open("r", encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            if row["family"] != TREND_SLEEVE or row["time_bucket"] != "NY middle":
                continue
            if float(row["volume_ratio"]) < 1.0:
                continue
            execute = _time(row["prospective_fill_time"])
            if start <= execute < end:
                rows.append(_key(
                    TREND_SLEEVE, execute, _time(row["signal_bar_open"]),
                    int(row["side"]), row["instrument_id"], float(row["stop"]),
                ))
    cash_path = (
        project / "outputs" / "mnq-literature-edge-cycle-20261021-02"
        / "opportunities.csv"
    )
    with cash_path.open("r", encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            if row["family"] != "NY_CASH_INTRADAY_MOMENTUM":
                continue
            execute = _time(row["prospective_fill_time"])
            if start <= execute < end:
                rows.append(_key(
                    CASH_SLEEVE, execute, _time(row["signal_bar_open"]),
                    int(row["side"]), row["instrument_id"], float(row["stop"]),
                ))
    return sorted(rows, key=lambda item: (item[1], item[0], item[2:]))


def _flagged_dates(project: Path) -> set[str]:
    path = (
        project / "data" / "databento" / "MGC_v_0_20211014_20261014"
        / "dataset_conditions.json"
    )
    conditions = json.loads(path.read_text(encoding="utf-8-sig"))
    return {
        str(row["date"])[:10] for row in conditions
        if row.get("condition") != "available"
    }


def _bars(
    project: Path, replay_start: datetime, replay_end: datetime,
) -> Iterable[CompletedBar]:
    path = (
        project / "data" / "databento" / "MNQ_mtf_20211014_20261014"
        / "ohlcv-1m" / "candles.csv"
    )
    flagged = _flagged_dates(project)
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            when = _time(row["timestamp"])
            if when < replay_start:
                continue
            if when >= replay_end:
                break
            yield CompletedBar(
                timestamp=when, open=float(row["open"]), high=float(row["high"]),
                low=float(row["low"]), close=float(row["close"]),
                volume=int(row["volume"]), instrument_id=row["instrument_id"],
                received_at=when + timedelta(minutes=1),
                eligible=when.strftime("%Y-%m-%d") not in flagged,
            )


def run_parity(
    project: Path = PROJECT,
    *,
    replay_start: str = DEFAULT_REPLAY_START,
    compare_start: str = DEFAULT_COMPARE_START,
    compare_end: str = DEFAULT_COMPARE_END,
) -> dict:
    replay, start, end = map(_time, (replay_start, compare_start, compare_end))
    if not replay < start < end:
        raise ValueError("parity dates require replay_start < compare_start < compare_end")
    engine = MiddleSignalEngine()
    actual: list[tuple] = []
    bars = 0
    for bar in _bars(project, replay, end):
        bars += 1
        for item in engine.on_bar(bar):
            if start <= item.execute_at < end:
                assert item.structural_stop is not None
                actual.append(_key(
                    item.sleeve, item.execute_at, item.signal_bar_open, item.side,
                    item.instrument_id, item.structural_stop,
                ))
    actual.sort(key=lambda item: (item[1], item[0], item[2:]))
    expected = _expected_rows(project, start, end)
    missing = sorted(set(expected) - set(actual), key=str)
    unexpected = sorted(set(actual) - set(expected), key=str)
    return {
        "status": "PASS" if not missing and not unexpected else "FAIL",
        "replay_start": replay.isoformat(), "compare_start": start.isoformat(),
        "compare_end": end.isoformat(), "bars_replayed": bars,
        "expected_candidates": len(expected), "actual_candidates": len(actual),
        "expected_by_sleeve": {
            sleeve: sum(row[0] == sleeve for row in expected)
            for sleeve in (TREND_SLEEVE, CASH_SLEEVE)
        },
        "actual_by_sleeve": {
            sleeve: sum(row[0] == sleeve for row in actual)
            for sleeve in (TREND_SLEEVE, CASH_SLEEVE)
        },
        "missing": [list(row) for row in missing],
        "unexpected": [list(row) for row in unexpected],
        "comparison_fields": [
            "sleeve", "execute_at", "signal_bar_open", "side",
            "instrument_id", "structural_stop",
        ],
        "uses_realized_outcomes": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--replay-start", default=DEFAULT_REPLAY_START)
    parser.add_argument("--compare-start", default=DEFAULT_COMPARE_START)
    parser.add_argument("--compare-end", default=DEFAULT_COMPARE_END)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run_parity(
        args.project.resolve(), replay_start=args.replay_start,
        compare_start=args.compare_start, compare_end=args.compare_end,
    )
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
