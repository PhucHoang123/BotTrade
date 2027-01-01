"""Append-only, hash-chained experiment event log.

The log is JSON Lines: each line is one complete event.  A record's SHA-256
digest covers every field except ``record_hash``, including the preceding
record's digest.  This makes edits, insertion, deletion from the middle, and
reordering detectable when the log is verified.

This module assumes a single writer.  It deliberately opens the file in
append mode and flushes each appended event to disk, but it does not provide a
cross-process lock.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


LOG_VERSION = 1
TERMINAL_EVENT_TYPES = frozenset({"COMPLETED", "FAILED"})
_RESERVED_FIELDS = frozenset(
    {"log_version", "sequence", "previous_hash", "record_hash"}
)
_SHA256_PATTERN = re.compile(r"[0-9a-fA-F]{64}")


class ResearchLogError(ValueError):
    """Raised when an experiment log or proposed event is invalid."""


def canonical_json(value: Any) -> str:
    """Return the stable UTF-8 JSON representation used for hashing.

    NaN and infinity are rejected because they are not valid JSON values and
    different JSON implementations do not handle them consistently.
    """

    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as exc:
        raise ResearchLogError(f"Value is not canonical JSON: {exc}") from exc


def compute_record_hash(record: Mapping[str, Any]) -> str:
    """Compute a record digest, ignoring an existing ``record_hash`` field."""

    if not isinstance(record, Mapping):
        raise ResearchLogError("A log record must be a JSON object")
    payload = dict(record)
    payload.pop("record_hash", None)
    encoded = canonical_json(payload).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _timestamp_now() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def _validate_event_fields(event: Mapping[str, Any], *, line_number: int | None) -> None:
    location = f" at line {line_number}" if line_number is not None else ""

    experiment_id = event.get("experiment_id")
    if not isinstance(experiment_id, str) or not experiment_id.strip():
        raise ResearchLogError(f"Missing or invalid experiment_id{location}")

    event_type = event.get("event_type")
    if (
        not isinstance(event_type, str)
        or not event_type
        or event_type != event_type.strip().upper()
    ):
        raise ResearchLogError(
            f"event_type must be a non-empty uppercase string{location}"
        )

    timestamp = event.get("timestamp")
    if not isinstance(timestamp, str) or not timestamp.strip():
        raise ResearchLogError(f"Missing or invalid timestamp{location}")

    if event_type == "REGISTERED":
        spec_path = event.get("spec_path")
        spec_sha256 = event.get("spec_sha256")
        if not isinstance(spec_path, str) or not spec_path.strip():
            raise ResearchLogError(
                f"REGISTERED event requires a non-empty spec_path{location}"
            )
        if (
            not isinstance(spec_sha256, str)
            or _SHA256_PATTERN.fullmatch(spec_sha256) is None
        ):
            raise ResearchLogError(
                f"REGISTERED event requires a 64-character spec_sha256{location}"
            )


def _validate_record_shape(record: Mapping[str, Any], line_number: int) -> None:
    if record.get("log_version") != LOG_VERSION:
        raise ResearchLogError(
            f"Unsupported or missing log_version at line {line_number}"
        )

    sequence = record.get("sequence")
    if isinstance(sequence, bool) or not isinstance(sequence, int):
        raise ResearchLogError(f"Invalid sequence at line {line_number}")

    previous_hash = record.get("previous_hash")
    if previous_hash is not None and (
        not isinstance(previous_hash, str)
        or _SHA256_PATTERN.fullmatch(previous_hash) is None
    ):
        raise ResearchLogError(f"Invalid previous_hash at line {line_number}")

    record_hash = record.get("record_hash")
    if (
        not isinstance(record_hash, str)
        or _SHA256_PATTERN.fullmatch(record_hash) is None
    ):
        raise ResearchLogError(f"Invalid record_hash at line {line_number}")

    _validate_event_fields(record, line_number=line_number)


def _verify_records(records: list[dict[str, Any]]) -> None:
    expected_previous: str | None = None
    registered: set[str] = set()
    terminal: set[str] = set()

    for line_number, record in enumerate(records, start=1):
        _validate_record_shape(record, line_number)

        if record["sequence"] != line_number:
            raise ResearchLogError(
                f"Sequence mismatch at line {line_number}: "
                f"expected {line_number}, found {record['sequence']}"
            )
        if record["previous_hash"] != expected_previous:
            raise ResearchLogError(f"previous_hash mismatch at line {line_number}")

        expected_hash = compute_record_hash(record)
        if record["record_hash"] != expected_hash:
            raise ResearchLogError(f"record_hash mismatch at line {line_number}")

        experiment_id = record["experiment_id"]
        event_type = record["event_type"]
        if event_type == "REGISTERED":
            if experiment_id in registered:
                raise ResearchLogError(
                    f"Duplicate REGISTERED event for {experiment_id!r} "
                    f"at line {line_number}"
                )
            registered.add(experiment_id)
        elif event_type in TERMINAL_EVENT_TYPES:
            if experiment_id not in registered:
                raise ResearchLogError(
                    f"Terminal event for unregistered experiment "
                    f"{experiment_id!r} at line {line_number}"
                )
            if experiment_id in terminal:
                raise ResearchLogError(
                    f"Duplicate terminal event for {experiment_id!r} "
                    f"at line {line_number}"
                )
            terminal.add(experiment_id)

        expected_previous = record["record_hash"]


def load_events(
    path: str | os.PathLike[str], *, verify: bool = True
) -> list[dict[str, Any]]:
    """Load JSONL events from ``path`` and verify them by default.

    A missing path represents an empty log.  Blank lines, malformed JSON, and
    non-object JSON values are always rejected, even when chain verification
    is disabled.
    """

    log_path = Path(path)
    if not log_path.exists():
        return []
    if not log_path.is_file():
        raise ResearchLogError(f"Research log is not a file: {log_path}")

    records: list[dict[str, Any]] = []
    try:
        with log_path.open("r", encoding="utf-8", newline="") as stream:
            for line_number, line in enumerate(stream, start=1):
                text = line.rstrip("\r\n")
                if not text:
                    raise ResearchLogError(f"Blank JSONL record at line {line_number}")
                try:
                    value = json.loads(text)
                except json.JSONDecodeError as exc:
                    raise ResearchLogError(
                        f"Malformed JSON at line {line_number}: {exc.msg}"
                    ) from exc
                if not isinstance(value, dict):
                    raise ResearchLogError(
                        f"JSONL record at line {line_number} is not an object"
                    )
                records.append(value)
    except UnicodeDecodeError as exc:
        raise ResearchLogError(f"Research log is not valid UTF-8: {exc}") from exc

    if verify:
        _verify_records(records)
    return records


def verify_log(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Verify ``path`` and return its records, or raise ``ResearchLogError``."""

    return load_events(path, verify=True)


def append_event(
    path: str | os.PathLike[str], event: Mapping[str, Any]
) -> dict[str, Any]:
    """Validate and durably append one event, returning the stored record.

    Caller-supplied chain fields are refused.  ``timestamp`` is added in UTC
    when omitted.  REGISTERED events must name ``spec_path`` and
    ``spec_sha256``.  A given experiment may have one registration and at most
    one terminal event (COMPLETED or FAILED).
    """

    if not isinstance(event, Mapping):
        raise ResearchLogError("An event must be a JSON object")
    supplied_reserved = _RESERVED_FIELDS.intersection(event)
    if supplied_reserved:
        names = ", ".join(sorted(supplied_reserved))
        raise ResearchLogError(f"Event contains reserved chain field(s): {names}")

    proposed = dict(event)
    proposed.setdefault("timestamp", _timestamp_now())
    _validate_event_fields(proposed, line_number=None)
    # Validate nested values before the existing log or filesystem is touched.
    canonical_json(proposed)

    log_path = Path(path)
    existing = load_events(log_path, verify=True)
    experiment_id = proposed["experiment_id"]
    event_type = proposed["event_type"]

    same_experiment = [
        record for record in existing if record["experiment_id"] == experiment_id
    ]
    if event_type == "REGISTERED" and any(
        record["event_type"] == "REGISTERED" for record in same_experiment
    ):
        raise ResearchLogError(
            f"Duplicate REGISTERED event for {experiment_id!r}"
        )
    if event_type in TERMINAL_EVENT_TYPES:
        if not any(record["event_type"] == "REGISTERED" for record in same_experiment):
            raise ResearchLogError(
                f"Cannot append terminal event for unregistered experiment "
                f"{experiment_id!r}"
            )
        if any(
            record["event_type"] in TERMINAL_EVENT_TYPES
            for record in same_experiment
        ):
            raise ResearchLogError(
                f"Duplicate terminal event for {experiment_id!r}"
            )

    record = {
        **proposed,
        "log_version": LOG_VERSION,
        "sequence": len(existing) + 1,
        "previous_hash": existing[-1]["record_hash"] if existing else None,
    }
    record["record_hash"] = compute_record_hash(record)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(canonical_json(record))
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())

    return record


__all__ = [
    "LOG_VERSION",
    "ResearchLogError",
    "append_event",
    "canonical_json",
    "compute_record_hash",
    "load_events",
    "verify_log",
]
