"""Build and evaluate a causal, monthly-adaptive four-sleeve MNQ deck.

This runner consumes only existing audited research artifacts.  It does not
request market data, connect to a broker, size a prop account, or place orders.
The adaptive policy is developed as a 2026/current-regime replay.  Earlier
years are historical stress tests because all cached years have already been
viewed during prior research.
"""
from __future__ import annotations

import argparse
from datetime import date
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

DEFAULT_OUTPUT = PROJECT / "outputs" / "mnq-adaptive-deck-20261021-05"
SCALP_ARTIFACT = Path("outputs/mnq-scalp-walkforward-20261020-02")
REGIME_ARTIFACT = Path("outputs/mnq-regime-cycle-20261020-02")
REFINEMENT_ARTIFACT = Path("outputs/mnq-range-rejection-refinement-20261020-01")
LITERATURE_ARTIFACT = Path("outputs/mnq-literature-edge-cycle-20261021-02")
PREPARED_FOLDER = Path(
    "data/databento/MNQ_mtf_20211014_20261014/"
    "prepared-20261020T210458983098Z"
)

NY = ZoneInfo("America/New_York")
BASELINE_ROUND_TRIP_COST = 2.0
SLEEVE_PRIORITY = {
    "LEVEL_SWEEP": 0,
    "TREND_PULLBACK": 1,
    "RANGE_REJECTION": 2,
    "CASH_MOMENTUM": 3,
}
SLEEVE_RULES = {
    "TREND_PULLBACK": "15m/2R; volume_ratio>=1",
    "LEVEL_SWEEP": "10m/2R; short only",
    "RANGE_REJECTION": (
        "overnight sweep; entry before 12:00 America/New_York; "
        "volume_ratio>=1; 30m/VWAP"
    ),
    "CASH_MOMENTUM": "15:30-16:00 cash momentum; 0.25 point/side baseline",
}


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _clean(value):
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if isinstance(value, (pd.Timestamp, date)):
        return value.isoformat()
    if isinstance(value, np.generic):
        return _clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _bool_series(values: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(values):
        return values.fillna(False).astype(bool)
    normalized = values.astype(str).str.strip().str.lower()
    if not normalized.isin(("true", "false")).all():
        raise ValueError(f"Invalid boolean values in {values.name}")
    return normalized.eq("true")


def verify_research_artifact(
    folder: Path,
    audit_name: str,
    required_files: tuple[str, ...],
) -> dict:
    """Require a passing audit and matching saved source snapshots."""
    missing = [name for name in required_files if not (folder / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing files in {folder}: {missing}")
    audit = _read_json(folder / audit_name)
    if audit.get("status") != "PASS":
        raise ValueError(f"Upstream artifact audit is not PASS: {folder}")
    hashes = _read_json(folder / "source_hashes.json")
    if not hashes:
        raise ValueError(f"Empty source hash inventory: {folder}")
    mismatches = []
    for name, expected in hashes.items():
        snapshot = folder / "source" / name
        if not snapshot.is_file() or digest(snapshot) != expected:
            mismatches.append(name)
    if mismatches:
        raise ValueError(f"Upstream source hash mismatch in {folder}: {mismatches}")
    return {
        "folder": str(folder.resolve()),
        "audit_file": audit_name,
        "audit_status": "PASS",
        "source_snapshots": len(hashes),
    }


def verify_range_refinement(folder: Path, source_folder: Path) -> dict:
    """Verify the artifact that froze the retained RANGE_REJECTION rule."""
    required = (
        "selected_candidate.csv", "independent_audit.json",
        "input_hashes.json", "results.json",
    )
    missing = [name for name in required if not (folder / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing files in {folder}: {missing}")
    audit = _read_json(folder / "independent_audit.json")
    if audit.get("status") != "PASS":
        raise ValueError("Range-refinement artifact audit is not PASS")
    selected = pd.read_csv(folder / "selected_candidate.csv")
    if len(selected) != 1:
        raise ValueError("Range-refinement selection must contain one row")
    row = selected.iloc[0]
    exact = (
        str(row.variant) == "overnight_before_noon"
        and str(row.volume_rule) == "volume>=1"
        and int(row.hold_minutes) == 30
    )
    if not exact:
        raise ValueError("Range-refinement frozen rule changed")
    declared = _read_json(folder / "input_hashes.json")
    source_files = {
        "opportunities.csv": source_folder / "opportunities.csv",
        "outcomes.csv": source_folder / "outcomes.csv",
        "independent_audit.json": source_folder / "independent_audit.json",
    }
    mismatches = [
        name for name, path in source_files.items()
        if declared.get(name) != digest(path)
    ]
    if mismatches:
        raise ValueError(f"Range-refinement input hash mismatch: {mismatches}")
    results = _read_json(folder / "results.json")
    if Path(results.get("source_output", "")).resolve() != source_folder.resolve():
        raise ValueError("Range-refinement source output changed")
    return {
        "folder": str(folder.resolve()),
        "audit_file": "independent_audit.json",
        "audit_status": "PASS",
        "source_snapshots": 0,
        "frozen_rule": "overnight_before_noon|volume>=1|30m|VWAP",
        "verified_input_hashes": len(source_files),
    }


def load_daily_session(prepared: Path) -> tuple[pd.DataFrame, dict]:
    """Load the audited prepared futures-session bars used for regimes."""
    csv_path = prepared / "daily_session.csv"
    manifest_path = prepared / "daily_session.manifest.json"
    audit_path = prepared / "independent_audit.json"
    for path in (csv_path, manifest_path, audit_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    manifest = _read_json(manifest_path)
    if digest(csv_path) != manifest.get("sha256"):
        raise ValueError("Prepared daily_session.csv hash does not match manifest")
    prepared_audit = _read_json(audit_path)
    if prepared_audit.get("status") != "PASS":
        raise ValueError("Prepared MNQ timeframe audit is not PASS")

    frame = pd.read_csv(csv_path)
    required = {
        "bar_start", "bar_end", "available_at", "open", "high", "low",
        "close", "multiple_contracts", "partial_period",
        "provider_quality_flagged", "tradable_without_roll_review",
    }
    missing = required - set(frame)
    if missing:
        raise ValueError(f"daily_session.csv missing columns: {sorted(missing)}")
    for column in ("bar_start", "bar_end", "available_at"):
        frame[column] = pd.to_datetime(frame[column], utc=True, errors="raise")
    for column in (
        "multiple_contracts", "partial_period", "provider_quality_flagged",
        "tradable_without_roll_review",
    ):
        frame[column] = _bool_series(frame[column])
    for column in ("open", "high", "low", "close"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    if frame.empty or frame.available_at.duplicated().any():
        raise ValueError("Invalid daily session availability sequence")
    if not frame.available_at.is_monotonic_increasing:
        raise ValueError("Daily sessions are not chronological")
    if (frame.available_at < frame.bar_end).any():
        raise ValueError("Daily feature availability precedes bar completion")
    if not (
        frame.high.ge(frame[["open", "close"]].max(axis=1))
        & frame.low.le(frame[["open", "close"]].min(axis=1))
        & frame.low.gt(0)
    ).all():
        raise ValueError("Invalid daily OHLC")

    frame["eligible"] = (
        frame.tradable_without_roll_review
        & ~frame.multiple_contracts
        & ~frame.partial_period
        & ~frame.provider_quality_flagged
    )
    frame["session_date"] = frame.bar_end.dt.tz_convert(NY).dt.date
    provenance = {
        "file": str(csv_path.resolve()),
        "sha256": digest(csv_path),
        "manifest": str(manifest_path.resolve()),
        "independent_audit": str(audit_path.resolve()),
        "rows": int(len(frame)),
        "eligible_rows": int(frame.eligible.sum()),
        "excluded_rows": int((~frame.eligible).sum()),
        "eligibility": (
            "tradable_without_roll_review and not mixed-contract, partial, "
            "or provider-quality-flagged"
        ),
    }
    return frame, provenance


def _known_flat_times(
    entry_time: pd.Series,
    elapsed_minutes: pd.Series,
    exit_reason: pd.Series,
) -> pd.Series:
    elapsed = pd.to_numeric(elapsed_minutes, errors="raise").astype(int)
    if (elapsed < 0).any():
        raise ValueError("Negative elapsed minutes")
    reasons = exit_reason.astype(str)
    if not reasons.isin(("stop", "target", "time")).all():
        raise ValueError("Unknown event-study exit reason")
    # Stop/target timestamps identify a minute, not the unknown intraminute hit.
    # The next minute open is the first time the artifact proves the position flat.
    release = elapsed + reasons.isin(("stop", "target")).astype(int)
    return pd.to_datetime(entry_time, utc=True) + pd.to_timedelta(release, unit="m")


def _normalize_event_rows(
    rows: pd.DataFrame,
    *,
    sleeve: str,
    artifact: str,
    rule: str,
) -> pd.DataFrame:
    if rows.empty:
        raise ValueError(f"Configured sleeve produced no candidates: {sleeve}")
    rows = rows.copy()
    rows["entry_time"] = pd.to_datetime(
        rows["prospective_fill_time"], utc=True, errors="raise"
    )
    rows["source_available_at"] = pd.to_datetime(
        rows["source_available_at"], utc=True, errors="raise"
    )
    rows["exit_time"] = _known_flat_times(
        rows.entry_time, rows.elapsed_minutes, rows.exit_reason
    )
    for column in (
        "net_dollars", "gross_dollars", "commission_dollars",
        "slippage_dollars", "entry_price",
    ):
        rows[column] = pd.to_numeric(rows[column], errors="raise")
    rows["modeled_costs"] = rows.commission_dollars + rows.slippage_dollars
    rows["gross_before_costs"] = rows.net_dollars + rows.modeled_costs
    rows["exit_price"] = (
        rows.entry_price
        + pd.to_numeric(rows.side, errors="raise")
        * rows.gross_dollars / 2.0
    )
    rows["candidate_id"] = (
        sleeve + ":" + rows.opportunity_id.astype("int64").astype(str)
    )
    rows["sleeve"] = sleeve
    rows["source_artifact"] = artifact
    rows["source_rule"] = rule
    rows["source_opportunity_id"] = rows.opportunity_id.astype("int64")
    rows["quantity"] = 1
    columns = [
        "candidate_id", "sleeve", "family", "source_artifact",
        "source_opportunity_id", "source_rule", "entry_time", "exit_time",
        "source_available_at", "side", "direction", "instrument_id",
        "quantity", "exit_reason", "entry_price", "exit_price",
        "gross_before_costs", "commission_dollars", "slippage_dollars",
        "modeled_costs", "net_dollars",
    ]
    return rows[columns].copy()


def normalize_scalp_candidates(
    opportunities: pd.DataFrame,
    outcomes: pd.DataFrame,
) -> pd.DataFrame:
    """Freeze the two configured scalp sleeves from the audited event grid."""
    opp = opportunities.copy()
    out = outcomes.copy()
    opp["volume_ratio"] = pd.to_numeric(opp.volume_ratio, errors="coerce")
    out["horizon_minutes"] = pd.to_numeric(out.horizon_minutes, errors="raise")
    out["target_r"] = pd.to_numeric(out.target_r, errors="raise")

    specs = (
        (
            "TREND_PULLBACK",
            opp.family.eq("TREND_PULLBACK") & opp.volume_ratio.ge(1.0),
            15,
            "15m/2R; volume_ratio>=1",
        ),
        (
            "LEVEL_SWEEP",
            opp.family.eq("LEVEL_SWEEP") & opp.direction.eq("short"),
            10,
            "10m/2R; short only",
        ),
    )
    frames = []
    for sleeve, mask, horizon, rule in specs:
        chosen_out = out.loc[
            out.horizon_minutes.eq(horizon) & np.isclose(out.target_r, 2.0)
        ]
        if chosen_out.opportunity_id.duplicated().any():
            raise ValueError(f"Duplicate configured outcomes for {sleeve}")
        merged = opp.loc[mask].merge(
            chosen_out, on="opportunity_id", how="inner", validate="one_to_one"
        )
        frames.append(
            _normalize_event_rows(
                merged,
                sleeve=sleeve,
                artifact="mnq-scalp-walkforward-20261020-02",
                rule=rule,
            )
        )
    return pd.concat(frames, ignore_index=True)


def normalize_range_candidates(
    opportunities: pd.DataFrame,
    outcomes: pd.DataFrame,
) -> pd.DataFrame:
    """Freeze the overnight rejection before noon, with volume confirmation."""
    opp = opportunities.copy()
    entry = pd.to_datetime(opp.prospective_fill_time, utc=True, errors="raise")
    local = entry.dt.tz_convert(NY)
    before_noon = (local.dt.hour * 60 + local.dt.minute).lt(12 * 60)
    volume = pd.to_numeric(opp.volume_ratio, errors="coerce")
    chosen_opp = opp.loc[
        opp.family.eq("RANGE_REJECTION")
        & opp.setup_type.eq("overnight_sweep")
        & before_noon
        & volume.ge(1.0)
    ]
    out = outcomes.copy()
    out["horizon_minutes"] = pd.to_numeric(out.horizon_minutes, errors="raise")
    chosen_out = out.loc[
        out.horizon_minutes.eq(30) & out.target_mode.eq("VWAP")
    ]
    if chosen_out.opportunity_id.duplicated().any():
        raise ValueError("Duplicate configured RANGE_REJECTION outcomes")
    merged = chosen_opp.merge(
        chosen_out, on="opportunity_id", how="inner", validate="one_to_one"
    )
    return _normalize_event_rows(
        merged,
        sleeve="RANGE_REJECTION",
        artifact="mnq-regime-cycle-20261020-02",
        rule="overnight sweep; entry before 12:00 ET; volume_ratio>=1; 30m/VWAP",
    )


def normalize_momentum_candidates(
    opportunities: pd.DataFrame,
    trades: pd.DataFrame,
) -> pd.DataFrame:
    """Freeze the one-contract, baseline-cost cash momentum counterfactual."""
    selected = trades.loc[
        trades.variant.eq("CASH_MOMENTUM_1530_1600")
        & np.isclose(
            pd.to_numeric(trades.slippage_points_per_side, errors="raise"), 0.25
        )
    ].copy()
    if selected.opportunity_id.duplicated().any():
        raise ValueError("Duplicate baseline cash-momentum trade")
    availability = opportunities[["opportunity_id", "source_available_at"]].copy()
    if availability.opportunity_id.duplicated().any():
        raise ValueError("Duplicate literature opportunity IDs")
    selected = selected.merge(
        availability, on="opportunity_id", how="left", validate="one_to_one"
    )
    if selected.source_available_at.isna().any():
        raise ValueError("Cash-momentum source availability is missing")
    selected["entry_time"] = pd.to_datetime(
        selected.entry_time, utc=True, errors="raise"
    )
    selected["exit_time"] = pd.to_datetime(
        selected.exit_time, utc=True, errors="raise"
    )
    selected["source_available_at"] = pd.to_datetime(
        selected.source_available_at, utc=True, errors="raise"
    )
    for column in (
        "gross_before_costs", "modeled_costs", "net_dollars",
        "commission_dollars", "slippage_dollars", "entry_price", "exit_price",
    ):
        selected[column] = pd.to_numeric(selected[column], errors="raise")
    selected["candidate_id"] = (
        "CASH_MOMENTUM:" + selected.opportunity_id.astype("int64").astype(str)
    )
    selected["sleeve"] = "CASH_MOMENTUM"
    selected["source_artifact"] = "mnq-literature-edge-cycle-20261021-02"
    selected["source_rule"] = SLEEVE_RULES["CASH_MOMENTUM"]
    selected["source_opportunity_id"] = selected.opportunity_id.astype("int64")
    columns = [
        "candidate_id", "sleeve", "family", "source_artifact",
        "source_opportunity_id", "source_rule", "entry_time", "exit_time",
        "source_available_at", "side", "direction", "instrument_id",
        "quantity", "exit_reason", "entry_price", "exit_price",
        "gross_before_costs", "commission_dollars", "slippage_dollars",
        "modeled_costs", "net_dollars",
    ]
    return selected[columns].copy()


def validate_candidates(
    candidates: pd.DataFrame,
    *,
    require_all_sleeves: bool = True,
) -> None:
    required = {
        "candidate_id", "sleeve", "entry_time", "exit_time",
        "source_available_at", "quantity", "gross_before_costs",
        "modeled_costs", "net_dollars",
    }
    missing = required - set(candidates)
    if missing:
        raise ValueError(f"Normalized candidates missing columns: {sorted(missing)}")
    if candidates.empty or candidates.candidate_id.duplicated().any():
        raise ValueError("Candidate IDs must be nonempty and globally unique")
    observed_sleeves = set(candidates.sleeve)
    if observed_sleeves - set(SLEEVE_PRIORITY):
        raise ValueError(f"Unexpected sleeve set: {sorted(set(candidates.sleeve))}")
    if require_all_sleeves and observed_sleeves != set(SLEEVE_PRIORITY):
        raise ValueError(f"Incomplete sleeve set: {sorted(observed_sleeves)}")
    for column in ("entry_time", "exit_time", "source_available_at"):
        candidates[column] = pd.to_datetime(candidates[column], utc=True, errors="raise")
    if (candidates.source_available_at > candidates.entry_time).any():
        raise ValueError("Candidate uses information unavailable at entry")
    if (candidates.exit_time < candidates.entry_time).any():
        raise ValueError("Candidate exits before entry")
    if not pd.to_numeric(candidates.quantity, errors="raise").eq(1).all():
        raise ValueError("Adaptive research must use exactly one MNQ")
    numeric = candidates[["gross_before_costs", "modeled_costs", "net_dollars"]].apply(
        pd.to_numeric, errors="raise"
    )
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("Nonfinite normalized economics")
    if not np.allclose(
        numeric.gross_before_costs - numeric.modeled_costs,
        numeric.net_dollars,
        atol=1e-8,
    ):
        raise ValueError("Normalized gross-cost-net reconciliation failed")
    if not np.allclose(numeric.modeled_costs, BASELINE_ROUND_TRIP_COST):
        raise ValueError("Candidate baseline is not the common $2 round-trip cost")


def filter_candidate_universe(
    candidates: pd.DataFrame,
    eligible_dates: list[date] | set[date],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply one shared eligible-session denominator to every sleeve."""
    allowed = set(eligible_dates)
    local_dates = pd.to_datetime(
        candidates.entry_time, utc=True, errors="raise"
    ).dt.tz_convert(NY).dt.date
    mask = local_dates.isin(allowed)
    included = candidates.loc[mask].copy().reset_index(drop=True)
    excluded = candidates.loc[~mask].copy().reset_index(drop=True)
    excluded["exclusion_reason"] = "outside_common_eligible_session"
    return included, excluded


def route_always_on(
    candidates: pd.DataFrame,
    *,
    priority: dict[str, int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Take every available candidate subject to one open position."""
    priority = SLEEVE_PRIORITY if priority is None else priority
    frame = candidates.copy()
    if frame.empty:
        return frame, pd.DataFrame(columns=[
            "candidate_id", "entry_time", "sleeve", "disposition", "reason",
            "selected_candidate_id",
        ])
    frame["_priority"] = frame.sleeve.map(priority)
    if frame._priority.isna().any():
        raise ValueError("Always-on priority missing a sleeve")
    frame = frame.sort_values(
        ["entry_time", "_priority", "candidate_id"], kind="mergesort"
    )
    selected: list[pd.Series] = []
    audit: list[dict] = []
    free_at: pd.Timestamp | None = None
    for stamp, contenders in frame.groupby("entry_time", sort=True):
        contenders = contenders.sort_values(
            ["_priority", "candidate_id"], kind="mergesort"
        )
        if free_at is not None and stamp < free_at:
            for contender in contenders.itertuples():
                audit.append({
                    "candidate_id": contender.candidate_id,
                    "entry_time": stamp,
                    "sleeve": contender.sleeve,
                    "disposition": "suppressed",
                    "reason": "position_busy",
                    "selected_candidate_id": None,
                })
            continue
        winner = contenders.iloc[0]
        selected.append(winner)
        free_at = pd.Timestamp(winner.exit_time)
        for contender in contenders.itertuples():
            is_winner = contender.candidate_id == winner.candidate_id
            audit.append({
                "candidate_id": contender.candidate_id,
                "entry_time": stamp,
                "sleeve": contender.sleeve,
                "disposition": "selected" if is_winner else "suppressed",
                "reason": "available" if is_winner else "simultaneous_lower_priority",
                "selected_candidate_id": winner.candidate_id,
            })
    trades = pd.DataFrame(selected).drop(columns="_priority").reset_index(drop=True)
    return trades, pd.DataFrame(audit)


def build_planning_history(attached_candidates: pd.DataFrame) -> pd.DataFrame:
    """Create the causal, one-position history used to score each sleeve."""
    frames = []
    for sleeve in SLEEVE_PRIORITY:
        trades, _ = route_always_on(
            attached_candidates.loc[attached_candidates.sleeve.eq(sleeve)],
            priority={sleeve: 0},
        )
        frames.append(trades)
    return pd.concat(frames, ignore_index=True).sort_values(
        ["entry_time", "candidate_id"], kind="mergesort"
    ).reset_index(drop=True)


def _profit_factor(pnl: pd.Series) -> float | None:
    gains = float(pnl.loc[pnl > 0].sum())
    losses = float(-pnl.loc[pnl < 0].sum())
    if losses == 0:
        return None
    return gains / losses


def _closed_drawdown(pnl: pd.Series) -> float:
    if pnl.empty:
        return 0.0
    equity = np.r_[0.0, pnl.astype(float).cumsum().to_numpy()]
    return float(np.max(np.maximum.accumulate(equity) - equity))


def _max_loss_streak(pnl: pd.Series) -> int:
    best = current = 0
    for value in pnl.astype(float):
        current = current + 1 if value < 0 else 0
        best = max(best, current)
    return best


def performance_metrics(
    trades: pd.DataFrame,
    available_days: int,
) -> dict:
    ordered = trades.sort_values(["exit_time", "candidate_id"], kind="mergesort")
    pnl = pd.to_numeric(ordered.net_dollars, errors="raise").astype(float)
    gross = pd.to_numeric(ordered.gross_before_costs, errors="raise").astype(float)
    costs = pd.to_numeric(ordered.modeled_costs, errors="raise").astype(float)
    n = len(ordered)
    local_dates = (
        pd.to_datetime(ordered.entry_time, utc=True).dt.tz_convert(NY).dt.date
        if n else pd.Series(dtype="object")
    )
    stress3 = gross - 3.0
    stress5 = gross - 5.0
    return {
        "trades": n,
        "available_days": int(available_days),
        "trades_per_day": n / available_days if available_days else None,
        "active_days": int(local_dates.nunique()) if n else 0,
        "active_day_pct": (
            100.0 * local_dates.nunique() / available_days if available_days else None
        ),
        "wins": int((pnl > 0).sum()),
        "losses": int((pnl < 0).sum()),
        "breakeven": int((pnl == 0).sum()),
        "win_rate": 100.0 * (pnl > 0).sum() / n if n else None,
        "profit_factor": _profit_factor(pnl),
        "gross_before_costs": float(gross.sum()),
        "modeled_costs": float(costs.sum()),
        "net_pnl": float(pnl.sum()),
        "average_trade": float(pnl.mean()) if n else None,
        "closed_max_drawdown": _closed_drawdown(pnl),
        "best_trade_removed_net": float(pnl.sum() - pnl.max()) if n else 0.0,
        "max_consecutive_losses": _max_loss_streak(pnl),
        "stress_3_cost_net": float(stress3.sum()),
        "stress_3_cost_profit_factor": _profit_factor(stress3),
        "stress_5_cost_net": float(stress5.sum()),
        "stress_5_cost_profit_factor": _profit_factor(stress5),
    }


def _period_rows(
    streams: dict[str, pd.DataFrame],
    eligible_dates: list[date],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dates = pd.Series(pd.to_datetime(eligible_dates), dtype="datetime64[ns]")
    summary_specs = (
        ("historical_stress_2022_2025", pd.Timestamp("2022-01-01"), pd.Timestamp("2026-01-01")),
        ("development_replay_2026", pd.Timestamp("2026-01-01"), pd.Timestamp("2027-01-01")),
    )
    summary, yearly, monthly = [], [], []
    for stream, trades in streams.items():
        local = pd.to_datetime(trades.entry_time, utc=True).dt.tz_convert(NY).dt.tz_localize(None)
        for period, start, end in summary_specs:
            chosen = trades.loc[(local >= start) & (local < end)]
            days = int(((dates >= start) & (dates < end)).sum())
            summary.append({
                "stream": stream, "granularity": "summary", "period": period,
                **performance_metrics(chosen, days),
            })
        for year in range(2022, 2027):
            start, end = pd.Timestamp(year, 1, 1), pd.Timestamp(year + 1, 1, 1)
            chosen = trades.loc[(local >= start) & (local < end)]
            days = int(((dates >= start) & (dates < end)).sum())
            yearly.append({
                "stream": stream, "granularity": "year", "period": str(year),
                **performance_metrics(chosen, days),
            })
        for month in range(1, 13):
            start = pd.Timestamp(2026, month, 1)
            end = start + pd.offsets.MonthBegin(1)
            days = int(((dates >= start) & (dates < end)).sum())
            if days == 0:
                continue
            chosen = trades.loc[(local >= start) & (local < end)]
            monthly.append({
                "stream": stream, "granularity": "month",
                "period": start.strftime("%Y-%m"),
                **performance_metrics(chosen, days),
            })
    return pd.DataFrame(summary), pd.DataFrame(yearly), pd.DataFrame(monthly)


def _nonoverlap(frame: pd.DataFrame) -> bool:
    if len(frame) < 2:
        return True
    ordered = frame.sort_values(["entry_time", "candidate_id"], kind="mergesort")
    entries = pd.to_datetime(ordered.entry_time, utc=True).iloc[1:].to_numpy()
    exits = pd.to_datetime(ordered.exit_time, utc=True).iloc[:-1].to_numpy()
    return bool((entries >= exits).all())


def audit_outputs(
    raw_candidates: pd.DataFrame,
    candidates: pd.DataFrame,
    excluded_candidates: pd.DataFrame,
    daily: pd.DataFrame,
    eligible_dates: list[date],
    attached: pd.DataFrame,
    planning_history: pd.DataFrame,
    regimes: pd.DataFrame,
    plans: pd.DataFrame,
    streams: dict[str, pd.DataFrame],
    performance: pd.DataFrame,
    upstream: dict,
) -> dict:
    candidate_ids = set(candidates.candidate_id)
    trade_ids = {name: set(rows.candidate_id) for name, rows in streams.items()}
    allowed_dates = set(eligible_dates)
    candidate_dates = set(
        pd.to_datetime(candidates.entry_time, utc=True).dt.tz_convert(NY).dt.date
    )
    trade_dates = {
        pd.Timestamp(stamp).tz_convert(NY).date()
        for rows in streams.values()
        for stamp in pd.to_datetime(rows.entry_time, utc=True)
    }
    ordered_daily = daily.sort_values("available_at", kind="mergesort").reset_index(drop=True)
    ordered_regimes = regimes.sort_values("available_at", kind="mergesort").reset_index(drop=True)
    same_markers = (
        len(ordered_daily) == len(ordered_regimes)
        and pd.to_datetime(ordered_daily.available_at, utc=True).equals(
            pd.to_datetime(ordered_regimes.available_at, utc=True)
        )
    )
    feature_columns = [
        "true_range", "efficiency_ratio_20", "median_true_range_10",
        "median_true_range_60", "volatility_ratio",
    ]
    ineligible_mask = ~ordered_daily.eligible.astype(bool)
    ineligible_markers_ok = bool(
        same_markers
        and ordered_regimes.loc[ineligible_mask, "regime"].eq("unknown").all()
        and ordered_regimes.loc[ineligible_mask, feature_columns].isna().all().all()
    )
    checks = [
        ("upstream_audits", all(x["audit_status"] == "PASS" for x in upstream.values()), f"{len(upstream)} verified upstream inputs"),
        ("four_raw_sleeves", set(raw_candidates.sleeve) == set(SLEEVE_PRIORITY), str(raw_candidates.groupby("sleeve").size().to_dict())),
        ("common_universe_partition", len(raw_candidates) == len(candidates) + len(excluded_candidates), f"{len(candidates):,} eligible + {len(excluded_candidates):,} excluded"),
        ("candidate_dates_in_denominator", candidate_dates <= allowed_dates, f"{len(candidate_dates)} active candidate dates / {len(allowed_dates)} eligible dates"),
        ("unique_global_candidate_ids", not candidates.candidate_id.duplicated().any(), f"{len(candidates):,} candidates"),
        ("causal_candidate_sources", bool((candidates.source_available_at <= candidates.entry_time).all()), "source_available_at <= entry_time"),
        ("known_flat_exit_times", bool((candidates.exit_time >= candidates.entry_time).all()), "conservative first-known-flat timestamps"),
        ("one_contract", bool(pd.to_numeric(candidates.quantity).eq(1).all()), "all counterfactuals use one MNQ"),
        ("common_baseline_cost", bool(np.allclose(candidates.modeled_costs, 2.0)), "$2 round trip"),
        ("candidate_cost_reconciliation", bool(np.allclose(candidates.gross_before_costs - candidates.modeled_costs, candidates.net_dollars)), "gross - costs = net"),
        ("daily_regime_rows_preserved", same_markers, f"{len(regimes):,} regime availability markers"),
        ("ineligible_regime_markers", ineligible_markers_ok, f"{int(ineligible_mask.sum()):,} excluded daily sessions remain unknown"),
        ("candidate_regime_causality", bool((attached.regime_available_at < attached.entry_time).all()), "strictly prior completed session"),
        ("planning_history_is_candidate_subset", set(planning_history.candidate_id) <= candidate_ids, f"{len(planning_history):,} executable fixed-sleeve rows"),
        ("planning_history_one_position_per_sleeve", all(
            _nonoverlap(planning_history.loc[planning_history.sleeve.eq(sleeve)])
            for sleeve in SLEEVE_PRIORITY
        ), "monthly cells use causal fixed-sleeve histories"),
        ("monthly_plans_nonempty", not plans.empty, f"{len(plans):,} plan rows"),
        ("routed_ids_are_candidates", all(ids <= candidate_ids for ids in trade_ids.values()), "every selected trade maps to a normalized candidate"),
        ("trade_dates_in_denominator", trade_dates <= allowed_dates, f"{len(trade_dates)} routed trade dates"),
        ("one_position_per_stream", all(_nonoverlap(rows) for rows in streams.values()), f"{len(streams)} streams"),
        ("performance_streams_complete", set(performance.stream) == set(streams), str(sorted(streams))),
        ("active_days_within_denominator", bool((performance.active_days <= performance.available_days).all()), "all summary active-day counts <= available days"),
        ("performance_trade_reconciliation", all(
            int(performance.loc[(performance.stream.eq(name)) & performance.period.eq("historical_stress_2022_2025"), "trades"].iloc[0])
            + int(performance.loc[(performance.stream.eq(name)) & performance.period.eq("development_replay_2026"), "trades"].iloc[0])
            == len(rows)
            for name, rows in streams.items()
        ), "2022-2026 summary counts equal stream trades"),
    ]
    items = [{"name": name, "passed": bool(passed), "detail": detail} for name, passed, detail in checks]
    return {
        "status": "PASS" if all(item["passed"] for item in items) else "FAIL",
        "checks_passed": sum(item["passed"] for item in items),
        "checks_total": len(items),
        "checks": items,
    }


def _fmt(value, kind: str = "number") -> str:
    if value is None or pd.isna(value):
        return "N/A"
    if kind == "money":
        return f"${float(value):,.0f}"
    if kind == "percent":
        return f"{float(value):.1f}%"
    if kind == "small_money":
        return f"${float(value):,.2f}"
    return f"{float(value):.2f}"


def _write_report(
    output: Path,
    raw_candidates: pd.DataFrame,
    candidates: pd.DataFrame,
    excluded_candidates: pd.DataFrame,
    planning_history: pd.DataFrame,
    plans: pd.DataFrame,
    summary: pd.DataFrame,
    yearly: pd.DataFrame,
    monthly: pd.DataFrame,
    audit: dict,
) -> None:
    lines = [
        "# MNQ causal adaptive-deck research", "",
        "This experiment combines four already-defined one-contract MNQ sleeves. "
        "A completed futures-session bar classifies the next session. At each "
        "month boundary, the router uses only prior same-year outcomes from at "
        "most 63 eligible sessions to choose a sleeve separately for each regime. "
        "The monthly cell statistics come from a causal, one-open-position history "
        "for each fixed sleeve, so overlapping counterfactual signals are not "
        "double-counted during selection.", "",
        "The guarded stream can choose NO_TRADE when its prior sample and quality "
        "requirements are not met. Once the minimum sample is available, the "
        "diagnostic stream chooses the top sampled sleeve without the performance "
        "gates, so it measures the cost of removing that guard. Fixed "
        "sleeves and an always-on deck are controls. All streams enforce one open "
        "position and use one MNQ with the artifacts' common $2 round-trip cost.", "",
        "## Interpretation boundary", "",
        "2026 is the development/current-regime replay requested for this cycle. "
        "The 2022-2025 rows are historical stress tests. Every cached year has "
        "already been viewed, so none of these rows is a fresh out-of-sample test. "
        "The first genuine validation must use later, untouched data.", "",
        "## Frozen sleeves", "",
        "| Sleeve | Raw configured | Common eligible | Planning executable | Excluded | Exact frozen rule |",
        "|---|---:|---:|---:|---:|---|",
    ]
    raw_counts = raw_candidates.groupby("sleeve").size().to_dict()
    counts = candidates.groupby("sleeve").size().to_dict()
    planning_counts = planning_history.groupby("sleeve").size().to_dict()
    excluded_counts = excluded_candidates.groupby("sleeve").size().to_dict()
    for sleeve in SLEEVE_PRIORITY:
        lines.append(
            f"| {sleeve} | {int(raw_counts.get(sleeve, 0)):,} | "
            f"{int(counts.get(sleeve, 0)):,} | "
            f"{int(planning_counts.get(sleeve, 0)):,} | "
            f"{int(excluded_counts.get(sleeve, 0)):,} | {SLEEVE_RULES[sleeve]} |"
        )
    lines += [
        "", "## Historical stress and current-regime replay", "",
        "| Stream | Period | Trades | Trades/day | Active days | Win rate | PF | Gross | Costs | Net | Avg | Closed DD | Best trade removed | $3 cost net | $5 cost net |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary.to_dict("records"):
        lines.append(
            f"| {row['stream']} | {row['period']} | {int(row['trades'])} | "
            f"{_fmt(row['trades_per_day'])} | {int(row['active_days'])} | "
            f"{_fmt(row['win_rate'], 'percent')} | {_fmt(row['profit_factor'])} | "
            f"{_fmt(row['gross_before_costs'], 'money')} | {_fmt(row['modeled_costs'], 'money')} | "
            f"{_fmt(row['net_pnl'], 'money')} | {_fmt(row['average_trade'], 'small_money')} | "
            f"{_fmt(row['closed_max_drawdown'], 'money')} | {_fmt(row['best_trade_removed_net'], 'money')} | "
            f"{_fmt(row['stress_3_cost_net'], 'money')} | {_fmt(row['stress_5_cost_net'], 'money')} |"
        )
    lines += [
        "", "## Adaptive streams by year", "",
        "| Stream | Year | Trades | Trades/day | Win rate | PF | Net | Avg | Closed DD | Loss streak |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    adaptive = yearly.loc[yearly.stream.isin(("ADAPTIVE_GUARDED", "ADAPTIVE_DIAGNOSTIC"))]
    for row in adaptive.to_dict("records"):
        lines.append(
            f"| {row['stream']} | {row['period']} | {int(row['trades'])} | "
            f"{_fmt(row['trades_per_day'])} | {_fmt(row['win_rate'], 'percent')} | "
            f"{_fmt(row['profit_factor'])} | {_fmt(row['net_pnl'], 'money')} | "
            f"{_fmt(row['average_trade'], 'small_money')} | "
            f"{_fmt(row['closed_max_drawdown'], 'money')} | {int(row['max_consecutive_losses'])} |"
        )
    lines += [
        "", "## 2026 adaptive replay by month", "",
        "| Stream | Month | Trades | Trades/day | Active days | Win rate | PF | Net | $3 cost net | $5 cost net |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    adaptive_monthly = monthly.loc[
        monthly.stream.isin(("ADAPTIVE_GUARDED", "ADAPTIVE_DIAGNOSTIC"))
    ]
    for row in adaptive_monthly.to_dict("records"):
        lines.append(
            f"| {row['stream']} | {row['period']} | {int(row['trades'])} | "
            f"{_fmt(row['trades_per_day'])} | {int(row['active_days'])} | "
            f"{_fmt(row['win_rate'], 'percent')} | {_fmt(row['profit_factor'])} | "
            f"{_fmt(row['net_pnl'], 'money')} | {_fmt(row['stress_3_cost_net'], 'money')} | "
            f"{_fmt(row['stress_5_cost_net'], 'money')} |"
        )
    plan_counts = (
        plans.groupby(["mode", "selected_sleeve"]).size().to_dict()
        if not plans.empty else {}
    )
    lines += [
        "", "## Routing diagnostics", "",
        f"- Monthly regime-plan selections: {plan_counts}",
        "- Event-study stop/target exits use the next minute open as the first "
        "provable flat timestamp when preventing overlapping positions.",
        "- A $3 or $5 stress column means total round-trip modeled cost per one "
        "MNQ trade, replacing the $2 baseline.",
        f"- Output audit: {audit['status']} "
        f"({audit['checks_passed']}/{audit['checks_total']} checks).", "",
        "This replay can generate a current-regime hypothesis. It cannot establish "
        "a live edge because the strategy deck, regime labels, and cached outcomes "
        "were all designed after historical results had been observed.",
    ]
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(project: Path, output: Path) -> Path:
    from experiments.mnq_adaptive_deck import (
        attach_regimes,
        build_daily_regimes,
        build_monthly_plan_cells,
        build_monthly_plans,
        route_adaptive_deck,
    )

    project, output = project.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    output.mkdir(parents=True)
    (output / "source").mkdir()
    started = time.perf_counter()
    print("Loading audited cached MNQ artifacts; no provider or broker call", flush=True)

    scalp = (project / SCALP_ARTIFACT).resolve()
    regime = (project / REGIME_ARTIFACT).resolve()
    refinement = (project / REFINEMENT_ARTIFACT).resolve()
    literature = (project / LITERATURE_ARTIFACT).resolve()
    prepared = (project / PREPARED_FOLDER).resolve()
    upstream = {
        "scalp": verify_research_artifact(
            scalp, "audit.json",
            ("audit.json", "source_hashes.json", "selected_rules.csv", "opportunities.csv", "outcomes.csv"),
        ),
        "regime": verify_research_artifact(
            regime, "independent_audit.json",
            ("independent_audit.json", "source_hashes.json", "selected_rules.csv", "opportunities.csv", "outcomes.csv"),
        ),
        "literature": verify_research_artifact(
            literature, "audit.json",
            (
                "audit.json", "source_hashes.json", "eligible_dates.csv",
                "opportunities.csv", "trades.csv",
            ),
        ),
    }
    upstream["range_refinement"] = verify_range_refinement(refinement, regime)

    scalp_selected = pd.read_csv(scalp / "selected_rules.csv")
    expected_scalp = {
        ("TREND_PULLBACK", 15, 2.0, "volume_at_least_median"),
        ("LEVEL_SWEEP", 10, 2.0, "direction=short"),
    }
    observed_scalp = {
        (str(row.family), int(row.horizon_minutes), float(row.target_r), str(row["filter"]))
        for _, row in scalp_selected.iterrows()
    }
    if not expected_scalp <= observed_scalp:
        raise ValueError("Scalp artifact no longer contains the frozen sleeve rules")

    raw_candidates = pd.concat(
        [
            normalize_scalp_candidates(
                pd.read_csv(scalp / "opportunities.csv"),
                pd.read_csv(scalp / "outcomes.csv"),
            ),
            normalize_range_candidates(
                pd.read_csv(regime / "opportunities.csv"),
                pd.read_csv(regime / "outcomes.csv"),
            ),
            normalize_momentum_candidates(
                pd.read_csv(literature / "opportunities.csv"),
                pd.read_csv(literature / "trades.csv"),
            ),
        ],
        ignore_index=True,
    )
    raw_candidates = raw_candidates.sort_values(
        ["entry_time", "sleeve", "candidate_id"], kind="mergesort"
    ).reset_index(drop=True)
    validate_candidates(raw_candidates)

    daily, daily_provenance = load_daily_session(prepared)
    upstream["daily_session"] = {
        "folder": str(prepared),
        "audit_file": "independent_audit.json",
        "audit_status": "PASS",
        "source_snapshots": 0,
    }
    daily_dates = {
        value for value in daily.loc[daily.eligible, "session_date"]
        if 2022 <= value.year <= 2026
    }
    cash_date_frame = pd.read_csv(literature / "eligible_dates.csv")
    if list(cash_date_frame.columns) != ["session_date"]:
        raise ValueError("Literature eligible_dates.csv schema changed")
    cash_dates = set(
        pd.to_datetime(cash_date_frame.session_date, errors="raise").dt.date
    )
    eligible_dates = sorted(daily_dates & cash_dates)
    if not eligible_dates:
        raise ValueError("Common eligible session intersection is empty")
    candidates, excluded_candidates = filter_candidate_universe(
        raw_candidates, eligible_dates
    )
    validate_candidates(candidates)
    regimes = build_daily_regimes(daily)
    attached = attach_regimes(candidates, regimes)
    planning_history = build_planning_history(attached)
    cells = build_monthly_plan_cells(planning_history, eligible_dates)
    plans = build_monthly_plans(planning_history, eligible_dates)

    guarded, guarded_audit = route_adaptive_deck(attached, plans, mode="guarded")
    diagnostic, diagnostic_audit = route_adaptive_deck(attached, plans, mode="diagnostic")
    always, always_audit = route_always_on(attached)
    streams: dict[str, pd.DataFrame] = {
        "ADAPTIVE_GUARDED": guarded,
        "ADAPTIVE_DIAGNOSTIC": diagnostic,
        "ALWAYS_ON_DECK": always,
    }
    route_audits = []
    for stream, rows in (
        ("ADAPTIVE_GUARDED", guarded_audit),
        ("ADAPTIVE_DIAGNOSTIC", diagnostic_audit),
        ("ALWAYS_ON_DECK", always_audit),
    ):
        rows = rows.copy()
        rows.insert(0, "stream", stream)
        route_audits.append(rows)
    for sleeve in SLEEVE_PRIORITY:
        name = f"FIXED_{sleeve}"
        fixed, fixed_audit = route_always_on(
            attached.loc[attached.sleeve.eq(sleeve)], priority={sleeve: 0}
        )
        streams[name] = fixed
        fixed_audit.insert(0, "stream", name)
        route_audits.append(fixed_audit)

    stream_frames = []
    for name, rows in streams.items():
        frame = rows.copy()
        frame.insert(0, "stream", name)
        stream_frames.append(frame)
    all_trades = pd.concat(stream_frames, ignore_index=True)
    routing_audit = pd.concat(route_audits, ignore_index=True)
    summary, yearly, monthly = _period_rows(streams, eligible_dates)
    performance = pd.concat([summary, yearly, monthly], ignore_index=True)
    audit = audit_outputs(
        raw_candidates, candidates, excluded_candidates, daily, eligible_dates,
        attached, planning_history, regimes, plans, streams, summary, upstream
    )
    if audit["status"] != "PASS":
        failed = [item for item in audit["checks"] if not item["passed"]]
        raise RuntimeError(f"Adaptive output audit failed: {failed}")

    input_files = {
        "scalp_audit": scalp / "audit.json",
        "scalp_source_hashes": scalp / "source_hashes.json",
        "scalp_selected_rules": scalp / "selected_rules.csv",
        "scalp_opportunities": scalp / "opportunities.csv",
        "scalp_outcomes": scalp / "outcomes.csv",
        "regime_audit": regime / "independent_audit.json",
        "regime_source_hashes": regime / "source_hashes.json",
        "regime_selected_rules": regime / "selected_rules.csv",
        "regime_opportunities": regime / "opportunities.csv",
        "regime_outcomes": regime / "outcomes.csv",
        "range_refinement_audit": refinement / "independent_audit.json",
        "range_refinement_selected": refinement / "selected_candidate.csv",
        "range_refinement_input_hashes": refinement / "input_hashes.json",
        "range_refinement_results": refinement / "results.json",
        "literature_audit": literature / "audit.json",
        "literature_source_hashes": literature / "source_hashes.json",
        "literature_eligible_dates": literature / "eligible_dates.csv",
        "literature_opportunities": literature / "opportunities.csv",
        "literature_trades": literature / "trades.csv",
        "daily_session": prepared / "daily_session.csv",
        "daily_session_manifest": prepared / "daily_session.manifest.json",
        "prepared_independent_audit": prepared / "independent_audit.json",
    }
    input_hashes = {
        name: {"file": str(path.resolve()), "sha256": digest(path)}
        for name, path in input_files.items()
    }

    raw_candidates.to_csv(output / "raw_candidates.csv", index=False)
    candidates.to_csv(output / "candidates.csv", index=False)
    excluded_candidates.to_csv(output / "excluded_candidates.csv", index=False)
    pd.DataFrame({"session_date": eligible_dates}).to_csv(
        output / "common_eligible_dates.csv", index=False
    )
    regimes.to_csv(output / "daily_regimes.csv", index=False)
    planning_history.to_csv(output / "planning_history.csv", index=False)
    cells.to_csv(output / "cell_stats.csv", index=False)
    plans.to_csv(output / "monthly_plans.csv", index=False)
    all_trades.to_csv(output / "trades.csv", index=False)
    routing_audit.to_csv(output / "routing_audit.csv", index=False)
    summary.to_csv(output / "summary_performance.csv", index=False)
    yearly.to_csv(output / "yearly_performance.csv", index=False)
    monthly.to_csv(output / "monthly_2026.csv", index=False)
    performance.to_csv(output / "performance.csv", index=False)
    (output / "input_hashes.json").write_text(
        json.dumps(input_hashes, indent=2) + "\n", encoding="utf-8"
    )
    (output / "audit.json").write_text(
        json.dumps(_clean(audit), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    results = {
        "metadata": {
            "protocol": "mnq-causal-adaptive-deck-v1",
            "baseline_round_trip_cost": BASELINE_ROUND_TRIP_COST,
            "quantity": 1,
            "historical_stress": "2022-2025",
            "development_replay": "2026 through cached end",
            "fresh_holdout": False,
            "elapsed_seconds": time.perf_counter() - started,
        },
        "upstream": upstream,
        "daily_session": daily_provenance,
        "raw_candidate_counts": raw_candidates.groupby("sleeve").size().astype(int).to_dict(),
        "eligible_candidate_counts": candidates.groupby("sleeve").size().astype(int).to_dict(),
        "excluded_candidate_counts": excluded_candidates.groupby("sleeve").size().astype(int).to_dict(),
        "planning_history_counts": planning_history.groupby("sleeve").size().astype(int).to_dict(),
        "common_eligible_dates": len(eligible_dates),
        "regime_counts": regimes.groupby("regime").size().astype(int).to_dict(),
        "plan_selection_counts": {
            f"{mode}|{sleeve}": int(count)
            for (mode, sleeve), count in plans.groupby(["mode", "selected_sleeve"]).size().items()
        },
        "stream_trade_counts": {name: len(rows) for name, rows in streams.items()},
        "summary_performance": summary.to_dict("records"),
        "yearly_performance": yearly.to_dict("records"),
        "monthly_2026": monthly.to_dict("records"),
        "output_audit": audit,
    }
    (output / "results.json").write_text(
        json.dumps(_clean(results), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    _write_report(
        output, raw_candidates, candidates, excluded_candidates,
        planning_history, plans,
        summary, yearly, monthly, audit,
    )

    source_files = (
        project / "experiments" / "mnq_adaptive_deck.py",
        project / "experiments" / "run_mnq_adaptive_deck.py",
        project / "experiments" / "test_mnq_adaptive_deck.py",
        project / "experiments" / "test_run_mnq_adaptive_deck.py",
    )
    for path in source_files:
        if not path.is_file():
            raise FileNotFoundError(path)
        shutil.copy2(path, output / "source" / path.name)
    source_hashes = {
        path.name: digest(output / "source" / path.name) for path in source_files
    }
    (output / "source_hashes.json").write_text(
        json.dumps(source_hashes, indent=2) + "\n", encoding="utf-8"
    )
    print(f"AUDIT {audit['status']} {audit['checks_passed']}/{audit['checks_total']}")
    print(f"Open report: {output / 'RESULTS.md'}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.project, args.output)


if __name__ == "__main__":
    main()
