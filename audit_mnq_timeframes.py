"""Independent structural and hash audit for a prepared MNQ timeframe cache."""
import argparse
import json
import math
from pathlib import Path

import pandas as pd

from prepare_mgc_timeframes import digest
from prepare_mnq_timeframes import BASE_REQUEST, NATIVE, PREPARED_TIMEFRAMES


def _valid_csv(path, timestamp_field, expected_rows):
    rows = 0
    first = last = previous = None
    identifiers = set()
    for chunk in pd.read_csv(path, chunksize=200_000):
        required = {timestamp_field, "open", "high", "low", "close", "volume"}
        if not required.issubset(chunk):
            return False, {}
        stamp = pd.to_datetime(chunk[timestamp_field], utc=True, format="ISO8601")
        if stamp.duplicated().any() or not stamp.is_monotonic_increasing:
            return False, {}
        if previous is not None and stamp.iloc[0] <= previous:
            return False, {}
        prices = chunk[["open", "high", "low", "close"]].apply(
            pd.to_numeric, errors="coerce"
        )
        volume = pd.to_numeric(chunk.volume, errors="coerce")
        valid = (
            prices.notna().all(axis=1)
            & volume.notna()
            & (prices > 0).all(axis=1)
            & (prices.low <= prices[["open", "close"]].min(axis=1))
            & (prices.high >= prices[["open", "close"]].max(axis=1))
            & (volume >= 0)
        )
        if not valid.all():
            return False, {}
        if "instrument_id" in chunk:
            identifiers.update(pd.to_numeric(chunk.instrument_id).dropna().astype(int))
        elif "instrument_ids" in chunk:
            for value in chunk.instrument_ids.dropna().astype(str):
                identifiers.update(int(item) for item in value.split("|"))
        if first is None:
            first = stamp.iloc[0]
        last = stamp.iloc[-1]
        previous = last
        rows += len(chunk)
    return rows == int(expected_rows), dict(
        rows=rows,
        first=first.isoformat() if first is not None else None,
        last=last.isoformat() if last is not None else None,
        instrument_count=len(identifiers),
    )


def audit(root, prepared):
    home = root / "data" / "databento" / "MNQ_mtf_20211014_20261014"
    source_audit = json.loads((prepared / "audit.json").read_text(encoding="utf-8-sig"))
    inventory = pd.read_csv(prepared / "inventory.csv")
    details = {}
    checks = {}

    checks["timeframe_set"] = set(inventory.timeframe) == set(PREPARED_TIMEFRAMES)
    checks["one_inventory_row_per_timeframe"] = (
        len(inventory) == len(PREPARED_TIMEFRAMES) and not inventory.timeframe.duplicated().any()
    )

    native_hashes = {}
    for schema in NATIVE:
        folder = home / schema
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8-sig"))
        candle_path = folder / "candles.csv"
        native_hashes[schema] = digest(candle_path)
        okay, info = _valid_csv(candle_path, "timestamp", manifest["rows"])
        details[f"native_{schema}"] = info
        checks[f"native_{schema}_valid"] = okay
        checks[f"native_{schema}_hash"] = native_hashes[schema] == manifest["csv_sha256"]
        checks[f"native_{schema}_request"] = (
            manifest["request"]["symbols"] == ["MNQ.v.0"]
            and manifest["request"]["schema"] == schema
        )
        checks[f"native_{schema}_audit_rows"] = (
            int(source_audit["native"][schema]["rows"]) == int(manifest["rows"])
        )

    for row in inventory.itertuples(index=False):
        path = Path(row.file)
        manifest_path = prepared / f"{row.timeframe}.manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        okay, info = _valid_csv(path, "bar_start", row.rows)
        details[f"prepared_{row.timeframe}"] = info
        checks[f"prepared_{row.timeframe}_valid"] = okay
        checks[f"prepared_{row.timeframe}_hash"] = (
            digest(path) == row.sha256 == manifest["sha256"]
        )
        checks[f"prepared_{row.timeframe}_rows"] = int(row.rows) == int(manifest["rows"])
        checks[f"prepared_{row.timeframe}_sources"] = (
            manifest["source_schema_hashes"] == native_hashes
        )
        checks[f"prepared_{row.timeframe}_request"] = (
            manifest["request"]["symbols"] == ["MNQ.v.0"]
        )

    checks["cross_schema_hour_exact"] = (
        source_audit["cross_schema"][0]["native"] == "hour"
        and source_audit["cross_schema"][0]["differences"] == 0
        and (prepared / "hour_cross_schema_differences.csv").is_file()
    )
    checks["cross_schema_day_exact"] = (
        source_audit["cross_schema"][1]["native"] == "day"
        and source_audit["cross_schema"][1]["differences"] == 0
        and (prepared / "day_cross_schema_differences.csv").is_file()
    )

    recovery = json.loads(
        (home / "ohlcv-1d" / "download_complete.json").read_text(encoding="utf-8-sig")
    )
    parts = recovery.get("raw_parts", [])
    checks["daily_recovery_two_parts"] = len(parts) == 2
    if len(parts) == 2:
        checks["daily_recovery_hashes"] = all(
            digest(home / "ohlcv-1d" / part["file"]) == part["sha256"] for part in parts
        )
        checks["daily_recovery_boundary"] = (
            pd.Timestamp(parts[0]["delivered_last"]) + pd.Timedelta(days=1)
            == pd.Timestamp(parts[1]["delivered_first"])
        )
    else:
        checks["daily_recovery_hashes"] = False
        checks["daily_recovery_boundary"] = False
    total = float(recovery.get("conservative_combined_estimate_usd", math.inf))
    checks["authorized_cost_cap"] = total <= 6.79

    passed = sum(bool(value) for value in checks.values())
    result = dict(
        status="PASS" if passed == len(checks) else "FAIL",
        passed=passed,
        total=len(checks),
        checks=checks,
        details=details,
        prepared_folder=str(prepared.resolve()),
        request=BASE_REQUEST,
        conservative_combined_estimate_usd=total,
    )
    (prepared / "independent_audit.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", nargs="?", type=Path)
    args = parser.parse_args()
    root = Path(__file__).parent
    prepared = args.prepared
    if prepared is None:
        folders = sorted(
            (root / "data" / "databento" / "MNQ_mtf_20211014_20261014").glob(
                "prepared-*"
            )
        )
        if not folders:
            parser.error("No prepared MNQ folder found")
        prepared = folders[-1]
    result = audit(root, prepared.resolve())
    print(json.dumps(result, indent=2, allow_nan=False))
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
