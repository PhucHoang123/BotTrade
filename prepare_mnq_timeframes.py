"""Estimate first, then acquire and prepare MNQ history matching the MGC cache.

Without --download-approved this program performs metadata/cost calls only. A
billable request additionally requires an explicit --max-cost no lower than the
fresh provider estimate. Existing completed raw files are always reused.
"""
import argparse
import importlib.metadata
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from prepare_mgc_timeframes import (
    aggregate,
    audit_native,
    digest,
    dump,
    enrich,
    native_bars,
    reconcile,
    validate,
    write_csv,
)


BASE_REQUEST = dict(
    dataset="GLBX.MDP3",
    symbols=["MNQ.v.0"],
    stype_in="continuous",
    start="2021-10-14T00:00:00+00:00",
    end="2026-10-14T00:00:00+00:00",
)
NATIVE = {"ohlcv-1m": 60, "ohlcv-1h": 3600, "ohlcv-1d": 86400}
PREPARED_TIMEFRAMES = (
    "5m",
    "15m",
    "30m",
    "1h",
    "4h",
    "daily_utc_native",
    "daily_session",
    "monthly_session",
    "yearly_session",
)


def _utc(value):
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def _matching_request(actual, expected):
    fields = ("dataset", "schema", "symbols", "stype_in")
    return all(actual.get(field) == expected[field] for field in fields) and all(
        _utc(actual[field]) == _utc(expected[field]) for field in ("start", "end")
    )


def _coverage_check(client):
    coverage = client.metadata.get_dataset_range(dataset=BASE_REQUEST["dataset"])
    for schema in NATIVE:
        available = coverage["schema"].get(schema)
        if (
            not available
            or _utc(BASE_REQUEST["start"]) < _utc(available["start"])
            or _utc(BASE_REQUEST["end"]) > _utc(available["end"])
        ):
            raise ValueError(f"{schema} lacks full requested dataset coverage")
    return coverage


def estimate_missing(client, missing_schemas):
    """Return provider estimates without requesting candle data."""
    coverage = _coverage_check(client)
    estimates = {}
    for schema in missing_schemas:
        request = dict(BASE_REQUEST, schema=schema)
        cost = float(client.metadata.get_cost(**request))
        if not math.isfinite(cost) or cost < 0:
            raise ValueError(f"Invalid provider estimate for {schema}")
        estimates[schema] = cost
    return estimates, coverage


def enforce_cost_cap(estimates, max_cost):
    total = sum(estimates.values())
    if max_cost is None:
        raise ValueError("--download-approved requires an explicit --max-cost")
    if not math.isfinite(max_cost) or max_cost < 0:
        raise ValueError("--max-cost must be a finite nonnegative amount")
    if total > max_cost:
        raise ValueError(
            f"Fresh estimate ${total:.6f} exceeds approved cap ${max_cost:.6f}; "
            "no candle request made"
        )
    return total


def _cache_state(home):
    completed = {}
    missing = []
    for schema in NATIVE:
        folder = home / schema
        raw = folder / "history.dbn"
        marker = folder / "download_complete.json"
        if raw.exists() != marker.exists():
            raise ValueError(
                f"Incomplete download state at {folder}; inspect it before any repeat purchase"
            )
        request = dict(BASE_REQUEST, schema=schema)
        if marker.exists():
            saved = json.loads(marker.read_text(encoding="utf-8-sig"))
            if not _matching_request(saved["request"], request):
                raise ValueError(f"Cached request mismatch: {schema}")
            if "raw_parts" in saved:
                for part in saved["raw_parts"]:
                    part_path = folder / part["file"]
                    if not part_path.is_file() or digest(part_path) != part["sha256"]:
                        raise ValueError(f"Cached segmented raw hash mismatch: {schema}")
            elif digest(raw) != saved["raw_sha256"]:
                raise ValueError(f"Cached raw hash mismatch: {schema}")
            completed[schema] = saved
        else:
            missing.append(schema)
    return completed, missing


def _latest_full_plan(root):
    plans = sorted((root / "outputs").glob("mnq-mtf-plan-*/plan.json"))
    for path in reversed(plans):
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        estimates = payload.get("estimated_costs_usd", {})
        if set(estimates) == set(NATIVE):
            return path, payload
    raise ValueError("Cannot find the original complete MNQ cost plan")


def enforce_total_cost_cap(original_estimates, recovery_estimate, total_cost_cap):
    if total_cost_cap is None or not math.isfinite(total_cost_cap) or total_cost_cap < 0:
        raise ValueError("Daily recovery requires a finite --total-cost-cap")
    worst_case = sum(float(value) for value in original_estimates.values()) + recovery_estimate
    if worst_case > total_cost_cap:
        raise ValueError(
            f"Worst-case estimate ${worst_case:.6f} exceeds approved total cap "
            f"${total_cost_cap:.6f}; no recovery request made"
        )
    return worst_case


def resume_partial_daily(root, total_cost_cap):
    """Complete an inspected interrupted daily stream without repeating its rows."""
    import databento as db

    folder = root / "data" / "databento" / "MNQ_mtf_20211014_20261014" / "ohlcv-1d"
    head_path = folder / "history.dbn"
    marker = folder / "download_complete.json"
    if marker.exists():
        print("Daily recovery already completed; no data request made.")
        return
    if not head_path.is_file():
        raise ValueError("Expected inspected partial daily raw file is missing")
    existing_tails = list(folder.glob("history.resume-*.dbn"))
    if existing_tails:
        raise ValueError(
            "An uncommitted daily recovery file already exists; inspect it before retrying"
        )
    if not os.environ.get("DATABENTO_API_KEY"):
        raise ValueError("DATABENTO_API_KEY is not available to this process")

    head_store = db.DBNStore.from_file(head_path)
    head = head_store.to_df(
        price_type="float", pretty_ts=True, tz="UTC", map_symbols=True
    ).reset_index().rename(columns={"ts_event": "timestamp"})
    keep = ["timestamp", "open", "high", "low", "close", "volume", "instrument_id"]
    if "symbol" in head:
        keep.append("symbol")
    head = validate(head[keep], NATIVE["ohlcv-1d"])
    expected_start = _utc(BASE_REQUEST["start"])
    if head.timestamp.iloc[0] != expected_start:
        raise ValueError("Partial daily file does not begin at the requested start")
    resume_start = head.timestamp.iloc[-1] + pd.Timedelta(days=1)
    if resume_start >= _utc(BASE_REQUEST["end"]):
        raise ValueError("Partial daily file already reaches the requested end; inspect manually")

    request = dict(BASE_REQUEST, schema="ohlcv-1d", start=resume_start.isoformat())
    client = db.Historical()
    recovery_estimate = float(client.metadata.get_cost(**request))
    if not math.isfinite(recovery_estimate) or recovery_estimate < 0:
        raise ValueError("Invalid provider estimate for missing daily segment")
    plan_path, original_plan = _latest_full_plan(root)
    worst_case = enforce_total_cost_cap(
        original_plan["estimated_costs_usd"], recovery_estimate, total_cost_cap
    )
    print(f"Missing daily start: {resume_start.isoformat()}")
    print(f"Recovery estimate before credits: USD {recovery_estimate:.6f}")
    print(f"Worst-case combined estimate: USD {worst_case:.6f}")
    print(f"Approved total cap: USD {total_cost_cap:.6f}")
    print(f"Original cost plan: {plan_path}")

    tail_path = folder / f"history.resume-{resume_start.strftime('%Y%m%d')}.dbn"
    print("Downloading missing ohlcv-1d segment only...", flush=True)
    client.timeseries.get_range(**request, path=tail_path)
    tail_store = db.DBNStore.from_file(tail_path)
    tail = tail_store.to_df(
        price_type="float", pretty_ts=True, tz="UTC", map_symbols=True
    ).reset_index().rename(columns={"ts_event": "timestamp"})
    tail_keep = keep if "symbol" in tail else [field for field in keep if field != "symbol"]
    tail = validate(tail[tail_keep], NATIVE["ohlcv-1d"])
    if tail.empty or tail.timestamp.iloc[0] < resume_start:
        raise ValueError("Recovered daily segment begins before its requested boundary")
    combined = pd.concat([head, tail], ignore_index=True, sort=False)
    combined = validate(combined, NATIVE["ohlcv-1d"])
    if combined.timestamp.duplicated().any() or not combined.timestamp.is_monotonic_increasing:
        raise ValueError("Recovered daily segments overlap or are unordered")
    if combined.timestamp.iloc[-1] < _utc(BASE_REQUEST["end"]) - pd.Timedelta(days=3):
        raise ValueError("Recovered daily segment does not approach the requested end")

    dump(
        marker,
        dict(
            request=dict(BASE_REQUEST, schema="ohlcv-1d"),
            estimated_cost_usd=float(original_plan["estimated_costs_usd"]["ohlcv-1d"]),
            recovery_estimated_cost_usd=recovery_estimate,
            conservative_combined_estimate_usd=worst_case,
            completed_at=datetime.now(timezone.utc).isoformat(),
            sdk_version=importlib.metadata.version("databento"),
            recovery="Initial provider stream interrupted; only the undelivered date range was requested.",
            raw_parts=[
                dict(
                    file=head_path.name,
                    sha256=digest(head_path),
                    delivered_first=head.timestamp.iloc[0].isoformat(),
                    delivered_last=head.timestamp.iloc[-1].isoformat(),
                ),
                dict(
                    file=tail_path.name,
                    sha256=digest(tail_path),
                    request=request,
                    delivered_first=tail.timestamp.iloc[0].isoformat(),
                    delivered_last=tail.timestamp.iloc[-1].isoformat(),
                ),
            ],
        ),
    )


def _write_plan(root, estimates, coverage):
    folder = root / "outputs" / datetime.now(timezone.utc).strftime(
        "mnq-mtf-plan-%Y%m%dT%H%M%S%fZ"
    )
    folder.mkdir(parents=True, exist_ok=False)
    payload = dict(
        created_at=datetime.now(timezone.utc).isoformat(),
        request=BASE_REQUEST,
        schemas=list(NATIVE),
        estimated_costs_usd=estimates,
        total_estimated_cost_usd=sum(estimates.values()),
        coverage=coverage,
        downloaded=False,
        note="Metadata/cost calls only; estimates are before credits and are not billing guarantees.",
    )
    dump(folder / "plan.json", payload)
    return folder / "plan.json"


def acquire(root, allow_download, max_cost):
    """Estimate missing schemas, optionally download them, then load all raw frames."""
    import databento as db

    home = root / "data" / "databento" / "MNQ_mtf_20211014_20261014"
    _, missing = _cache_state(home)
    if missing:
        if not os.environ.get("DATABENTO_API_KEY"):
            raise ValueError("DATABENTO_API_KEY is not available to this process")
        client = db.Historical()
        estimates, coverage = estimate_missing(client, missing)
        plan_path = _write_plan(root, estimates, coverage)
        print("Schema | Action | Estimated new cost USD (before credits)")
        for schema in NATIVE:
            action = "DOWNLOAD" if schema in missing else "REUSE"
            print(f"{schema} | {action} | ${estimates.get(schema, 0.0):.6f}")
        print(f"TOTAL NEW | ${sum(estimates.values()):.6f}")
        print(f"Plan: {plan_path}")
        if not allow_download:
            print("Estimate only. No candle data requested.")
            return home, None
        enforce_cost_cap(estimates, max_cost)
        for schema in missing:
            folder = home / schema
            folder.mkdir(parents=True, exist_ok=True)
            raw = folder / "history.dbn"
            request = dict(BASE_REQUEST, schema=schema)
            print(f"Downloading {schema}...", flush=True)
            client.timeseries.get_range(**request, path=raw)
            dump(
                folder / "download_complete.json",
                dict(
                    request=request,
                    estimated_cost_usd=estimates[schema],
                    raw_sha256=digest(raw),
                    completed_at=datetime.now(timezone.utc).isoformat(),
                    sdk_version=importlib.metadata.version("databento"),
                ),
            )

    completed, _ = _cache_state(home)
    frames = {}
    for schema, seconds in NATIVE.items():
        folder = home / schema
        saved = completed[schema]
        raw_paths = (
            [folder / part["file"] for part in saved["raw_parts"]]
            if "raw_parts" in saved
            else [folder / "history.dbn"]
        )
        pieces = []
        for raw in raw_paths:
            store = db.DBNStore.from_file(raw)
            piece = store.to_df(
                price_type="float", pretty_ts=True, tz="UTC", map_symbols=True
            ).reset_index()
            pieces.append(piece.rename(columns={"ts_event": "timestamp"}))
        frame = pd.concat(pieces, ignore_index=True, sort=False)
        keep = [
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "instrument_id",
        ] + (["symbol"] if "symbol" in frame else [])
        frame = validate(frame[keep], seconds)
        write_csv(frame, folder / "candles.csv")
        request = dict(BASE_REQUEST, schema=schema)
        dump(
            folder / "manifest.json",
            dict(
                request=request,
                rows=len(frame),
                first=frame.timestamp.iloc[0].isoformat(),
                last=frame.timestamp.iloc[-1].isoformat(),
                raw_sha256=(digest(raw_paths[0]) if len(raw_paths) == 1 else None),
                raw_parts=(saved.get("raw_parts") if len(raw_paths) > 1 else None),
                csv_sha256=digest(folder / "candles.csv"),
                prices="original unadjusted",
                timestamp="UTC bar open",
                source="Databento native",
            ),
        )
        frames[schema] = frame
    return home, frames


def prepare(root, home, frames):
    quality_path = (
        root
        / "data"
        / "databento"
        / "MGC_v_0_20211014_20261014"
        / "dataset_conditions.json"
    )
    if not quality_path.exists():
        raise ValueError(
            "Dataset-wide quality conditions are missing; run the existing quality metadata audit"
        )
    conditions = json.loads(quality_path.read_text(encoding="utf-8-sig"))
    output = home / datetime.now(timezone.utc).strftime("prepared-%Y%m%dT%H%M%S%fZ")
    output.mkdir(exist_ok=False)

    audits = {}
    for schema, frame in frames.items():
        folder = output / schema
        folder.mkdir()
        audits[schema] = audit_native(frame, NATIVE[schema], folder)
    cross = reconcile(
        frames["ohlcv-1m"], frames["ohlcv-1h"], frames["ohlcv-1d"], output
    )

    minute = native_bars(frames["ohlcv-1m"], 60)
    hour = native_bars(frames["ohlcv-1h"], 3600)
    session = aggregate(minute, "daily_session", 60)
    tables = [
        ("5m", lambda: aggregate(minute, 5, 60), "native 1m; UTC grid"),
        ("15m", lambda: aggregate(minute, 15, 60), "native 1m; UTC grid"),
        ("30m", lambda: aggregate(minute, 30, 60), "native 1m; UTC grid"),
        ("1h", lambda: hour, "native ohlcv-1h; UTC hourly grid"),
        ("4h", lambda: aggregate(hour, 240, 3600), "native 1h; UTC 4-hour grid"),
        (
            "daily_utc_native",
            lambda: native_bars(frames["ohlcv-1d"], 86400),
            "native ohlcv-1d; UTC midnight",
        ),
        (
            "daily_session",
            lambda: session,
            "native 1m; 18:00 America/New_York boundaries",
        ),
        (
            "monthly_session",
            lambda: aggregate(session, "monthly_session"),
            "session daily; calendar month",
        ),
        (
            "yearly_session",
            lambda: aggregate(session, "yearly_session"),
            "session daily; calendar year",
        ),
    ]

    inventory = []
    for name, make, source in tables:
        print(f"Preparing {name}...", flush=True)
        result = enrich(make(), conditions)
        path = output / f"{name}.csv"
        write_csv(result, path)
        row = dict(
            timeframe=name,
            source=source,
            first_observed=result.observed_first.iloc[0].isoformat(),
            last_observed=result.observed_last.iloc[-1].isoformat(),
            rows=len(result),
            file=str(path.resolve()),
            sha256=digest(path),
            mixed_contract_bars=int(result.multiple_contracts.sum()),
            partial_periods=int(result.partial_period.sum()),
            uncertain_coverage_bars=int(result.coverage_uncertain.sum()),
            provider_flagged_bars=int(result.provider_quality_flagged.sum()),
            known_issues=(
                "Unobserved slots are not confirmed missing; inspect cross-schema differences; "
                "mixed-contract bars require roll handling"
            ),
        )
        inventory.append(row)
        dump(
            output / f"{name}.manifest.json",
            dict(
                **row,
                request=BASE_REQUEST,
                interval_convention="[bar_start,bar_end)",
                available_at="earliest theoretical bar_end, not actual feed arrival",
                prices="Original unadjusted; mixed contracts flagged; no gap filling",
                source_schema_hashes={
                    schema: digest(home / schema / "candles.csv") for schema in frames
                },
            ),
        )
    write_csv(pd.DataFrame(inventory), output / "inventory.csv")
    dump(
        output / "audit.json",
        dict(
            native=audits,
            cross_schema=cross,
            inventory=inventory,
            quality_scope="Provider flags are GLBX dataset-wide, not MNQ-specific confirmation",
            quality_source=str(quality_path.resolve()),
            boundary_rules="New York DST-aware 18:00 session boundaries",
        ),
    )
    print(
        pd.DataFrame(inventory)[
            [
                "timeframe",
                "rows",
                "mixed_contract_bars",
                "partial_periods",
                "uncertain_coverage_bars",
            ]
        ].to_string(index=False)
    )
    print(f"Inventory and audit: {output}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-approved", action="store_true")
    parser.add_argument(
        "--max-cost",
        type=float,
        help="Maximum approved total for the currently missing schemas, in USD",
    )
    parser.add_argument(
        "--resume-partial-daily",
        action="store_true",
        help="Resume the inspected interrupted native daily file from its next date",
    )
    parser.add_argument(
        "--total-cost-cap",
        type=float,
        help="Worst-case total authorization including an interrupted request",
    )
    args = parser.parse_args()
    root = Path(__file__).parent
    try:
        if args.resume_partial_daily:
            resume_partial_daily(root, args.total_cost_cap)
        home, frames = acquire(root, args.download_approved, args.max_cost)
        if frames is not None:
            prepare(root, home, frames)
    except Exception as exc:
        if isinstance(exc, ValueError):
            message = str(exc)
            key = os.environ.get("DATABENTO_API_KEY")
            if key:
                message = message.replace(key, "[REDACTED]")
            parser.exit(1, f"Error: {message}\n")
        parser.exit(
            1,
            f"Failed ({type(exc).__name__}); preserve any raw files and inspect before retrying.\n",
        )


if __name__ == "__main__":
    main()
