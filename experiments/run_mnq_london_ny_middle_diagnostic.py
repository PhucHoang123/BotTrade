"""Reproducible session-transfer diagnostic for the fixed MNQ MIDDLE strategy.

This research-only runner leaves the NinjaTrader adapter untouched.  It
regenerates the existing causal trend-pullback opportunities for London and
New York, applies the already-frozen volume>=1 and 10-minute/1R rules, and
compares them on one common eligible-date calendar.  The London primary is
fixed before seeing results at 08:00-09:59 Europe/London; the existing full
08:00-10:59 London window is reported separately as a sensitivity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import experiments.scalp_opportunity_study as study
from experiments.mnq_frequent_base import (
    CASH_MOMENTUM,
    TREND_PULLBACK,
    route_candidates,
)
from experiments.mnq_precision_frontier import PrecisionConfig, route_config
from experiments.run_mnq_adaptive_deck import (
    filter_candidate_universe,
    load_daily_session,
    normalize_momentum_candidates,
    validate_candidates,
)
from experiments.run_mnq_frequent_base import normalize_current_trend_candidates
from experiments.run_mnq_scalp_walkforward import _latest_prepared, load_mnq_market


START = "2022-01-01"
END = "2026-10-14"
NY = "America/New_York"
LONDON = "Europe/London"
POINT_VALUE = 2.0
TICK = 0.25
COMMISSION_PER_SIDE = 0.50
SLIPPAGE_POINTS_PER_SIDE = 0.25
BASELINE_COST = 2.0
STRESS_COST = 5.0
REENTRY_DELAY_MINUTES = 5
LITERATURE = Path("outputs/mnq-literature-edge-cycle-20261021-02")
CANONICAL = Path("outputs/mnq-precision-frontier-20261021-04")
DEFAULT_OUTPUT = PROJECT / "outputs" / "mnq-london-ny-middle-diagnostic-20261022-03"

STREAMS = (
    "LONDON_PRIMARY_TREND_0800_0959",
    "LONDON_FULL_TREND_0800_1059_SENSITIVITY",
    "NY_MIDDLE_TREND_0930_1129",
    "FIXED_MIDDLE_NY_TREND_PLUS_CASH",
    "COMBINED_LONDON_PRIMARY_PLUS_FIXED_MIDDLE_NY",
)
PERIODS = {
    "historical_stress_2022_2025": ("2022-01-01", "2026-01-01"),
    "current_2026_ytd": ("2026-01-01", "2026-10-14"),
}


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, (pd.Timestamp, Path)):
        return str(value)
    if hasattr(value, "item"):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def period_dates(dates: list[str], start: str, end: str) -> list[str]:
    return [date for date in dates if start <= date < end]


def london_primary_mask(opportunities: pd.DataFrame) -> pd.Series:
    stamps = pd.to_datetime(
        opportunities.prospective_fill_time, utc=True, errors="raise"
    ).dt.tz_convert(LONDON)
    clock = stamps.dt.hour * 60 + stamps.dt.minute
    return opportunities.session.eq("London") & clock.between(8 * 60, 10 * 60 - 1)


def london_full_mask(opportunities: pd.DataFrame) -> pd.Series:
    stamps = pd.to_datetime(
        opportunities.prospective_fill_time, utc=True, errors="raise"
    ).dt.tz_convert(LONDON)
    clock = stamps.dt.hour * 60 + stamps.dt.minute
    return opportunities.session.eq("London") & clock.between(8 * 60, 11 * 60 - 1)


def ny_middle_mask(opportunities: pd.DataFrame) -> pd.Series:
    stamps = pd.to_datetime(
        opportunities.prospective_fill_time, utc=True, errors="raise"
    ).dt.tz_convert(NY)
    clock = stamps.dt.hour * 60 + stamps.dt.minute
    return opportunities.session.eq("NY") & clock.between(9 * 60 + 30, 11 * 60 + 29)


def _date_labels(frame: pd.DataFrame) -> pd.Series:
    if frame.empty:
        return pd.Series(index=frame.index, dtype="string")
    return pd.to_datetime(frame.entry_time, utc=True).dt.tz_convert(NY).dt.strftime(
        "%Y-%m-%d"
    )


def _profit_factor(values: pd.Series) -> float | None:
    pnl = pd.to_numeric(values, errors="raise").astype(float)
    gains = float(pnl.loc[pnl > 0].sum())
    losses = float(-pnl.loc[pnl < 0].sum())
    if losses > 0:
        return gains / losses
    return math.inf if gains > 0 else None


def _closed_drawdown(values: pd.Series) -> float:
    pnl = pd.to_numeric(values, errors="raise").to_numpy(dtype=float)
    equity = np.r_[0.0, np.cumsum(pnl)]
    return float(np.max(np.maximum.accumulate(equity) - equity))


def metrics(
    stream: str,
    period: str,
    trades: pd.DataFrame,
    eligible_dates: list[str],
) -> dict:
    ordered = trades.sort_values(["entry_time", "candidate_id"], kind="mergesort")
    labels = _date_labels(ordered)
    if not set(labels.astype(str)).issubset(set(eligible_dates)):
        raise ValueError("trade date falls outside the common eligible denominator")
    baseline = ordered.net_dollars.astype(float)
    gross = ordered.gross_before_costs.astype(float)
    stress = gross - STRESS_COST
    months = sorted({date[:7] for date in eligible_dates})

    def positive_months(values: pd.Series) -> int:
        monthly = pd.Series(0.0, index=months, dtype=float)
        if len(values):
            realized = pd.DataFrame({"month": labels.str[:7], "pnl": values.to_numpy()})
            summed = realized.groupby("month").pnl.sum()
            common = monthly.index.intersection(summed.index)
            monthly.loc[common] = summed.reindex(common)
        return int(monthly.gt(0).sum())

    count = len(ordered)
    return {
        "stream": stream,
        "period": period,
        "trades": count,
        "eligible_days": len(eligible_dates),
        "trades_per_day": count / len(eligible_dates) if eligible_dates else None,
        "active_days": int(labels.nunique()) if count else 0,
        "gross_before_costs": float(gross.sum()),
        "modeled_costs_at_2": BASELINE_COST * count,
        "net_at_2": float(baseline.sum()),
        "win_rate_at_2": 100.0 * float(baseline.gt(0).mean()) if count else None,
        "profit_factor_at_2": _profit_factor(baseline),
        "average_trade_at_2": float(baseline.mean()) if count else None,
        "max_closed_drawdown_at_2": _closed_drawdown(baseline),
        "net_at_5": float(stress.sum()),
        "win_rate_at_5": 100.0 * float(stress.gt(0).mean()) if count else None,
        "profit_factor_at_5": _profit_factor(stress),
        "average_trade_at_5": float(stress.mean()) if count else None,
        "max_closed_drawdown_at_5": _closed_drawdown(stress),
        "positive_months_at_2": positive_months(baseline),
        "positive_months_at_5": positive_months(stress),
        "months": len(months),
    }


def _filter_dates(frame: pd.DataFrame, dates: list[str]) -> pd.DataFrame:
    return frame.loc[_date_labels(frame).isin(set(dates))].copy().reset_index(drop=True)


def _route(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    return route_candidates(frame, reentry_delay_minutes=REENTRY_DELAY_MINUTES)


def build_common_eligible_dates(prepared: Path, literature: Path) -> list[str]:
    daily, _ = load_daily_session(prepared)
    daily_dates = {
        str(value) for value in daily.loc[daily.eligible, "session_date"]
    }
    cash_dates = set(
        pd.to_datetime(
            pd.read_csv(literature / "eligible_dates.csv").session_date,
            errors="raise",
        ).dt.strftime("%Y-%m-%d")
    )
    return sorted(
        date for date in daily_dates & cash_dates if START <= date < END
    )


def build_stream_candidates(
    project: Path,
    prepared: Path,
) -> tuple[dict[str, pd.DataFrame], list[str], dict, pd.DataFrame]:
    market = load_mnq_market(project, prepared)
    study.TICK = TICK
    study.POINT_VALUE = POINT_VALUE
    opportunities, generation = study.build_opportunities(market, START, END)
    trend_opportunities = opportunities.loc[
        opportunities.family.eq(TREND_PULLBACK)
        & pd.to_numeric(opportunities.volume_ratio, errors="coerce").ge(1.0)
        & (
            london_full_mask(opportunities)
            | ny_middle_mask(opportunities)
        )
    ].copy()
    outcomes, path_audit = study.label_opportunities(
        market["minute"],
        trend_opportunities,
        commission=COMMISSION_PER_SIDE,
        slippage=SLIPPAGE_POINTS_PER_SIDE,
    )
    trend = normalize_current_trend_candidates(trend_opportunities, outcomes)
    context = trend_opportunities[[
        "opportunity_id", "session", "time_bucket", "prospective_fill_time"
    ]].copy()
    london_primary_ids = set(
        context.loc[london_primary_mask(context), "opportunity_id"].astype(int)
    )
    london_full_ids = set(
        context.loc[london_full_mask(context), "opportunity_id"].astype(int)
    )
    ny_ids = set(context.loc[ny_middle_mask(context), "opportunity_id"].astype(int))
    london_primary = trend.loc[
        trend.source_opportunity_id.astype(int).isin(london_primary_ids)
    ].copy()
    london_full = trend.loc[
        trend.source_opportunity_id.astype(int).isin(london_full_ids)
    ].copy()
    ny_middle = trend.loc[
        trend.source_opportunity_id.astype(int).isin(ny_ids)
    ].copy()
    for frame, label in (
        (london_primary, "London 08:00-09:59 Europe/London"),
        (london_full, "London 08:00-10:59 Europe/London"),
        (ny_middle, "New York 09:30-11:29 America/New_York"),
    ):
        frame["source_artifact"] = "mnq-london-ny-middle-diagnostic-20261022-03"
        frame["source_rule"] = f"{label}; volume_ratio>=1; 10m/1R; stop-first"

    literature = project / LITERATURE
    literature_opportunities = pd.read_csv(literature / "opportunities.csv", low_memory=False)
    literature_trades = pd.read_csv(literature / "trades.csv", low_memory=False)
    cash = normalize_momentum_candidates(literature_opportunities, literature_trades)
    common_dates = build_common_eligible_dates(prepared, literature)
    allowed = {pd.Timestamp(date).date() for date in common_dates}
    streams = {}
    for name, frame in (
        (STREAMS[0], london_primary),
        (STREAMS[1], london_full),
        (STREAMS[2], ny_middle),
    ):
        streams[name], _ = filter_candidate_universe(frame, allowed)
    cash, _ = filter_candidate_universe(cash, allowed)
    streams[STREAMS[3]] = pd.concat(
        [streams[STREAMS[2]], cash], ignore_index=True
    ).sort_values(["entry_time", "candidate_id"], kind="mergesort")
    streams[STREAMS[4]] = pd.concat(
        [streams[STREAMS[0]], streams[STREAMS[2]], cash], ignore_index=True
    ).sort_values(["entry_time", "candidate_id"], kind="mergesort")
    for frame in streams.values():
        validate_candidates(frame, require_all_sleeves=False)
    diagnostics = {
        "opportunity_generation": generation,
        "trend_opportunities_labeled": len(trend_opportunities),
        "eligible_trend_paths": int(path_audit.eligible.sum()),
        "excluded_trend_paths": int((~path_audit.eligible).sum()),
        "common_eligible_dates": len(common_dates),
    }
    return streams, common_dates, diagnostics, path_audit


def canonical_2026_parity(
    project: Path,
    generated_trades: pd.DataFrame,
    eligible_dates: list[str],
) -> tuple[dict, pd.DataFrame]:
    candidates = pd.read_csv(project / CANONICAL / "candidates.csv", low_memory=False)
    candidates["marked_offsets"] = candidates.marked_offsets.map(json.loads)
    canonical, _ = route_config(candidates, PrecisionConfig("MIDDLE", "middle", "all", 1))
    canonical = _filter_dates(canonical, eligible_dates)
    generated = generated_trades.sort_values("entry_time", kind="mergesort").reset_index(drop=True)
    canonical = canonical.sort_values("entry_time", kind="mergesort").reset_index(drop=True)
    identity_columns = [
        "entry_time", "exit_time", "source_available_at", "sleeve", "family",
        "side", "direction", "instrument_id", "quantity", "exit_reason",
    ]
    numeric_columns = [
        "entry_price", "exit_price", "gross_before_costs",
        "commission_dollars", "slippage_dollars", "modeled_costs", "net_dollars",
    ]
    left = generated[["candidate_id", "source_opportunity_id", *identity_columns, *numeric_columns]].copy()
    right = canonical[["candidate_id", "source_opportunity_id", *identity_columns, *numeric_columns]].copy()
    for frame in (left, right):
        for column in ("entry_time", "exit_time", "source_available_at"):
            frame[column] = pd.to_datetime(frame[column], utc=True).astype(str)
        frame[numeric_columns] = frame[numeric_columns].apply(pd.to_numeric, errors="raise")
    same_length = len(left) == len(right)
    field_checks = {
        column: bool(
            same_length
            and left[column].astype(str).equals(right[column].astype(str))
        )
        for column in identity_columns
    }
    field_checks.update({
        column: bool(
            same_length
            and np.allclose(left[column], right[column], rtol=0.0, atol=1e-8)
        )
        for column in numeric_columns
    })
    exact = same_length and all(field_checks.values())
    mapping = pd.DataFrame({
        "sequence": np.arange(len(left), dtype=int),
        "generated_candidate_id": left.candidate_id,
        "generated_source_opportunity_id": left.source_opportunity_id,
        "canonical_candidate_id": right.candidate_id,
        "canonical_source_opportunity_id": right.source_opportunity_id,
        "entry_time": left.entry_time,
        "exit_time": left.exit_time,
        "sleeve": left.sleeve,
        "net_dollars": left.net_dollars,
    }) if len(left) == len(right) else pd.DataFrame()
    return {
        "exact_trade_sequence": exact,
        "compared_fields": identity_columns + numeric_columns,
        "field_checks": field_checks,
        "id_namespace_note": (
            "Candidate/source IDs are exported as a positional mapping but are not "
            "required to match: the canonical NY artifact renumbered after filtering, "
            "while this generator preserves IDs from the joint London/NY opportunity pool."
        ),
        "generated_trades": len(left),
        "canonical_trades": len(right),
        "generated_net": float(left.net_dollars.sum()),
        "canonical_net": float(right.net_dollars.sum()),
    }, mapping


def _routing_is_nonoverlapping(trades: pd.DataFrame) -> bool:
    ordered = trades.sort_values("entry_time", kind="mergesort")
    if len(ordered) < 2:
        return True
    entries = pd.to_datetime(ordered.entry_time, utc=True).iloc[1:].reset_index(drop=True)
    releases = (
        pd.to_datetime(ordered.exit_time, utc=True).iloc[:-1].reset_index(drop=True)
        + pd.Timedelta(minutes=REENTRY_DELAY_MINUTES)
    )
    return bool((entries >= releases).all())


def declared_inputs(project: Path, prepared: Path) -> dict[str, Path]:
    literature = project / LITERATURE
    canonical = project / CANONICAL
    return {
        "minute": project / "data/databento/MNQ_mtf_20211014_20261014/ohlcv-1m/candles.csv",
        "prepared_5m": prepared / "5m.csv",
        "prepared_5m_manifest": prepared / "5m.manifest.json",
        "prepared_15m": prepared / "15m.csv",
        "prepared_15m_manifest": prepared / "15m.manifest.json",
        "prepared_1h": prepared / "1h.csv",
        "prepared_1h_manifest": prepared / "1h.manifest.json",
        "prepared_daily": prepared / "daily_session.csv",
        "prepared_daily_manifest": prepared / "daily_session.manifest.json",
        "prepared_audit": prepared / "independent_audit.json",
        "quality_conditions": project / "data/databento/MGC_v_0_20211014_20261014/dataset_conditions.json",
        "literature_opportunities": literature / "opportunities.csv",
        "literature_trades": literature / "trades.csv",
        "literature_dates": literature / "eligible_dates.csv",
        "canonical_candidates": canonical / "candidates.csv",
        "canonical_audit": canonical / "audit.json",
    }


def source_paths(project: Path) -> dict[str, Path]:
    names = (
        "run_mnq_london_ny_middle_diagnostic.py",
        "test_run_mnq_london_ny_middle_diagnostic.py",
        "scalp_opportunity_study.py",
        "key_level_strategies_2026.py",
        "mnq_frequent_base.py",
        "mnq_precision_frontier.py",
        "run_mnq_frequent_base.py",
        "run_mnq_adaptive_deck.py",
        "run_mnq_scalp_walkforward.py",
    )
    paths = {name: project / "experiments" / name for name in names}
    paths["suite_data.py"] = project / "suite_data.py"
    return paths


def hash_inventory(paths: dict[str, Path]) -> dict[str, dict]:
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing declared inputs: {missing}")
    return {
        name: {"file": str(path.resolve()), "bytes": path.stat().st_size, "sha256": digest(path)}
        for name, path in paths.items()
    }


def write_report(output: Path, summary: pd.DataFrame, parity: dict, audit: dict) -> None:
    lines = [
        "# MNQ London versus fixed-MIDDLE New York diagnostic",
        "",
        "This is a retrospective session-transfer diagnostic, not a strategy change or independent validation. The deployed NinjaTrader adapter remains New-York-only.",
        "",
        "The London primary was frozen before calculation at 08:00-09:59 Europe/London, the first two hours after the London cash open and the direct duration analogue of the fixed 09:30-11:29 New York window. The existing full 08:00-10:59 London research window is shown only as a sensitivity; the better result is not selected after inspection. The 15:30-16:00 cash sleeve remains New-York-only.",
        "",
        "Trend trades use one MNQ contract, the same causal signal, volume ratio at least 1, next-minute-open entry, a structural stop, a 1R target, a ten-minute maximum hold, and conservative stop-first same-bar handling. The New York cash sleeve enters at 15:30 and exits at 16:00 without a research stop. Every stream uses one open position and a five-minute post-exit re-entry delay. Baseline cost is $2 per round trip; $5 is the stress case.",
        "",
        "| Period | Stream | Trades | Trades/day | Active days | Gross | Net $2 | WR $2 | PF $2 | Avg $2 | Closed DD $2 | Net $5 | WR $5 | PF $5 | Closed DD $5 | Positive months $2 | Positive months $5 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary.to_dict("records"):
        lines.append(
            f"| {row['period']} | {row['stream']} | {int(row['trades'])} | "
            f"{row['trades_per_day']:.2f} | {int(row['active_days'])}/{int(row['eligible_days'])} | "
            f"${row['gross_before_costs']:,.2f} | ${row['net_at_2']:,.2f} | "
            f"{row['win_rate_at_2']:.1f}% | {row['profit_factor_at_2']:.3f} | "
            f"${row['average_trade_at_2']:,.2f} | ${row['max_closed_drawdown_at_2']:,.2f} | "
            f"${row['net_at_5']:,.2f} | {row['win_rate_at_5']:.1f}% | "
            f"{row['profit_factor_at_5']:.3f} | ${row['max_closed_drawdown_at_5']:,.2f} | "
            f"{int(row['positive_months_at_2'])}/{int(row['months'])} | "
            f"{int(row['positive_months_at_5'])}/{int(row['months'])} |"
        )
    lines += [
        "",
        "## Controls and limitations",
        "",
        f"- Exact 2026 fixed-MIDDLE reconciliation: {'PASS' if parity['exact_trade_sequence'] else 'FAIL'}; generated {parity['generated_trades']} trades/${parity['generated_net']:,.2f}, canonical {parity['canonical_trades']} trades/${parity['canonical_net']:,.2f}.",
        f"- Artifact audit: {audit['status']} ({audit['passed']}/{audit['total']}).",
        "- The 2022-2025 rows are historical stress. The rule family and the London translation were defined after these cached years were already available, so neither period is untouched validation.",
        "- The canonical research cash sleeve has no structural stop. The deployed shadow adapter later added a $250-per-contract emergency paper stop. Rows containing cash therefore reproduce canonical research behavior, not an exact replay of that adapter safety divergence.",
        "- Closed-trade drawdown omits intratrade excursions and account trailing-floor behavior. There is no sizing, safeguard, news filter, evaluation-account simulation, broker connection, or order submission here.",
    ]
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(project: Path, output: Path, prepared: Path | None = None) -> Path:
    project = project.resolve()
    final_output = output.resolve()
    prepared = _latest_prepared(project) if prepared is None else prepared.resolve()
    if final_output.exists():
        raise FileExistsError(f"Refusing to overwrite {final_output}")
    final_output.parent.mkdir(parents=True, exist_ok=True)
    inputs = declared_inputs(project, prepared)
    input_hashes = hash_inventory(inputs)
    sources = source_paths(project)
    source_hashes = hash_inventory(sources)
    output = Path(tempfile.mkdtemp(
        prefix=f".{final_output.name}.partial-", dir=final_output.parent
    ))
    (output / "source").mkdir()

    print("Loading cached MNQ data; no provider, broker, or NinjaTrader call", flush=True)
    candidate_streams, common_dates, diagnostics, path_audit = build_stream_candidates(
        project, prepared
    )
    rows = []
    routed: dict[tuple[str, str], pd.DataFrame] = {}
    route_audits = []
    for period, (start, end) in PERIODS.items():
        dates = period_dates(common_dates, start, end)
        for stream in STREAMS:
            candidates = _filter_dates(candidate_streams[stream], dates)
            trades, route_audit = _route(candidates)
            routed[(period, stream)] = trades
            tagged = route_audit.copy()
            tagged.insert(0, "period", period)
            tagged.insert(1, "stream", stream)
            route_audits.append(tagged)
            rows.append(metrics(stream, period, trades, dates))
    summary = pd.DataFrame(rows)

    parity_period = "current_2026_ytd"
    parity, parity_mapping = canonical_2026_parity(
        project,
        routed[(parity_period, "FIXED_MIDDLE_NY_TREND_PLUS_CASH")],
        period_dates(common_dates, *PERIODS[parity_period]),
    )
    checks = {
        "path_labeling_has_eligible_rows": diagnostics["eligible_trend_paths"] > 0,
        "path_audit_reconciles": len(path_audit) == diagnostics["trend_opportunities_labeled"],
        "common_denominator_nonempty": bool(common_dates),
        "two_periods_complete": len(summary) == len(STREAMS) * len(PERIODS),
        "all_candidate_inputs_causal": all(
            bool((pd.to_datetime(frame.source_available_at, utc=True) <= pd.to_datetime(frame.entry_time, utc=True)).all())
            for frame in candidate_streams.values()
        ),
        "every_route_nonoverlapping": all(
            _routing_is_nonoverlapping(frame) for frame in routed.values()
        ),
        "one_contract_only": all(
            pd.to_numeric(frame.quantity, errors="raise").eq(1).all()
            for frame in candidate_streams.values()
        ),
        "baseline_cost_exactly_two": all(
            np.allclose(pd.to_numeric(frame.modeled_costs), BASELINE_COST)
            for frame in candidate_streams.values()
        ),
        "ny_fixed_middle_exact_canonical_parity": parity["exact_trade_sequence"],
        "inputs_unchanged": hash_inventory(inputs) == input_hashes,
        "sources_unchanged": hash_inventory(sources) == source_hashes,
    }
    audit = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "passed": sum(checks.values()),
        "total": len(checks),
        "checks": checks,
    }
    if audit["status"] != "PASS":
        raise RuntimeError(f"diagnostic audit failed: {audit}")

    summary.to_csv(output / "performance_board.csv", index=False)
    pd.DataFrame({"session_date": common_dates}).to_csv(
        output / "common_eligible_dates.csv", index=False
    )
    pd.concat(route_audits, ignore_index=True).to_csv(output / "routing_audit.csv", index=False)
    path_audit.to_csv(output / "trend_path_audit.csv", index=False)
    parity_mapping.to_csv(output / "canonical_parity_mapping.csv", index=False)
    membership = []
    for stream, frame in candidate_streams.items():
        tagged = frame.copy()
        tagged.insert(0, "stream", stream)
        membership.append(tagged)
    pd.concat(membership, ignore_index=True).to_csv(
        output / "candidate_stream_membership.csv", index=False
    )
    for (period, stream), frame in routed.items():
        frame.to_csv(output / f"trades__{period}__{stream}.csv", index=False)
    (output / "input_hashes.json").write_text(
        json.dumps(input_hashes, indent=2), encoding="utf-8"
    )
    (output / "source_hashes.json").write_text(
        json.dumps({name: row["sha256"] for name, row in source_hashes.items()}, indent=2),
        encoding="utf-8",
    )
    (output / "audit.json").write_text(
        json.dumps(clean(audit), indent=2, allow_nan=False), encoding="utf-8"
    )
    payload = {
        "metadata": {
            "protocol": "mnq-london-ny-middle-diagnostic-v1",
            "research_status": "retrospective session-transfer diagnostic; not validation",
            "data_end_exclusive": END,
            "london_primary": "08:00-09:59 Europe/London, frozen before results",
            "london_sensitivity": "08:00-10:59 Europe/London, not eligible for post-hoc selection",
            "new_york_middle": "09:30-11:29 America/New_York",
            "cash_sleeve": "15:30-16:00 America/New_York only",
            "cash_adapter_divergence": "canonical research has no stop; deployed shadow adapter adds a $250-per-contract emergency paper stop",
            "execution": "next-minute open; stop-first; 10m/1R trend; one position; 5m reentry",
            "contracts": 1,
            "baseline_round_trip_cost": BASELINE_COST,
            "stress_round_trip_cost": STRESS_COST,
            "prepared_data": str(prepared),
        },
        "diagnostics": diagnostics,
        "canonical_parity": parity,
        "performance": summary.to_dict("records"),
        "audit": audit,
    }
    (output / "results.json").write_text(
        json.dumps(clean(payload), indent=2, allow_nan=False), encoding="utf-8"
    )
    for path in sources.values():
        shutil.copy2(path, output / "source" / path.name)
    write_report(output, summary, parity, audit)
    output.replace(final_output)
    print(summary.to_string(index=False), flush=True)
    print(f"REPORT {final_output / 'RESULTS.md'}", flush=True)
    return final_output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.project, args.output, args.prepared)


if __name__ == "__main__":
    main()
