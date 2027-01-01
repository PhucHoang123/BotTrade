"""Independent artifact replay for the MNQ precision-frontier safeguards.

This module deliberately does not import either safeguard implementation
module.  It rebuilds the causal trend risk inputs from the pinned opportunity
and one-minute files, replays all account paths from the written protocol, and
compares the result with the exported artifact.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
CANONICAL = PROJECT / "outputs" / "mnq-precision-frontier-20261021-04"
DEFAULT_OUTPUT = PROJECT / "outputs" / "mnq-precision-frontier-safeguards-20261021-01"
OPPORTUNITIES = PROJECT / "outputs" / "mnq-scalp-walkforward-20261020-02" / "opportunities.csv"
MINUTE = PROJECT / "data" / "databento" / "MNQ_mtf_20211014_20261014" / "ohlcv-1m" / "candles.csv"
MINUTE_MANIFEST = MINUTE.parent / "manifest.json"
NEW_YORK = "America/New_York"

PINNED_INPUTS = {
    "walk_forward_trades.csv": (CANONICAL / "walk_forward_trades.csv", "92fa75a38baca8afa7a6088a460146d9ea75095295f456a36d8f683f0dc5aed1"),
    "common_eligible_dates.csv": (CANONICAL / "common_eligible_dates.csv", "58d78158db5cc594705b6e7ffa837fb95bf60070803ac001eb6fd52f02a14c25"),
    "monthly_plans.csv": (CANONICAL / "monthly_plans.csv", "550354f7f0a0210343242737028842a29ea4ff02ff87e79f4f07558f3e74443c"),
    "audit.json": (CANONICAL / "audit.json", "211d4e9ff1468c909659af1a2887579e5dba80b5be7219bdd818e30ccfe43aff"),
    "results.json": (CANONICAL / "results.json", "f30819adce6cf8e9e435e8085995fa104ccb22c745dfe45a24407c766fdf855d"),
    "upstream_opportunities.csv": (OPPORTUNITIES, "e165d16ca9a519312b05ba874fc9ba997e75bf312295da446d65b8d534c31cb9"),
    "cached_mnq_1m_candles.csv": (MINUTE, "9fbb3baeab4bc516ab9ea5d8cd67a4e2be991b6d0e62280f2448c0d1fd993b7c"),
    "cached_mnq_1m_manifest.json": (MINUTE_MANIFEST, "cc0665cca83dc1f43d7b5160dc2c7a73d86406f73915a0549216de3068bf1bf5"),
}


@dataclass(frozen=True)
class Policy:
    reserve: float
    daily_limit: float
    equity_fraction: float
    usable_fraction: float
    cluster: bool = False


POLICIES = {
    "balanced_reserve_v1": Policy(200.0, 250.0, 0.008, 0.25),
    "fast_reserve_v1": Policy(150.0, 300.0, 0.010, 0.35),
    "balanced_cluster_brake_v1": Policy(200.0, 250.0, 0.008, 0.25, True),
}


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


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


def bool_series(values: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(values):
        return values.astype(bool)
    normalized = values.astype("string").str.strip().str.lower()
    if not normalized.isin(("true", "false", "1", "0")).all():
        raise ValueError("invalid boolean artifact field")
    return normalized.isin(("true", "1"))


def ceil_half(value: float) -> float:
    return math.ceil(float(value) * 2.0 - 1e-12) / 2.0


def parse_marks(value) -> tuple[float, ...]:
    if isinstance(value, str):
        value = json.loads(value)
    return tuple(float(item) for item in value)


def load_signal_closes(wanted: set[tuple[int, int]]) -> dict[tuple[int, int], float]:
    wanted_times = {stamp for stamp, _ in wanted}
    found: dict[tuple[int, int], float] = {}
    for chunk in pd.read_csv(
        MINUTE, usecols=["timestamp", "instrument_id", "close"], chunksize=250_000
    ):
        stamps = pd.to_datetime(chunk.timestamp, utc=True, errors="raise")
        # Pandas 3 may retain microsecond resolution after CSV parsing on
        # Windows, while Timestamp.value is always nanoseconds.  Normalize the
        # unit explicitly before comparing integer timestamps.
        nanoseconds = pd.Series(
            pd.DatetimeIndex(stamps).as_unit("ns").asi8,
            index=chunk.index,
        )
        selected = chunk.loc[nanoseconds.isin(wanted_times)].copy()
        if selected.empty:
            continue
        selected["_stamp"] = nanoseconds.loc[selected.index]
        for stamp, instrument, close in selected[["_stamp", "instrument_id", "close"]].itertuples(index=False, name=None):
            key = (int(stamp), int(instrument))
            if key in wanted:
                if key in found:
                    raise ValueError(f"duplicate signal bar {key}")
                found[key] = float(close)
    if set(found) != wanted:
        raise ValueError(f"signal close inventory mismatch: {len(found)} != {len(wanted)}")
    return found


def build_risk_lineage(canonical: pd.DataFrame) -> pd.DataFrame:
    source = pd.read_csv(OPPORTUNITIES, usecols=[
        "opportunity_id", "family", "prospective_fill_time", "signal_bar_open",
        "source_available_at", "side", "stop", "instrument_id",
    ])
    trend = canonical.loc[canonical.sleeve.eq("TREND_PULLBACK")].copy()
    ids = set(trend.source_opportunity_id.astype(int))
    source = source.loc[
        source.family.eq("TREND_PULLBACK") & source.opportunity_id.astype(int).isin(ids)
    ].copy()
    if len(source) != len(trend) or source.opportunity_id.duplicated().any():
        raise ValueError("trend source inventory is not one-to-one")
    for column in ("prospective_fill_time", "signal_bar_open", "source_available_at"):
        source[column] = pd.to_datetime(source[column], utc=True, errors="raise")
    source["opportunity_id"] = source.opportunity_id.astype(int)
    source["instrument_id"] = source.instrument_id.astype(int)
    wanted = {
        (int(row.signal_bar_open.value), int(row.instrument_id))
        for row in source.itertuples(index=False)
    }
    closes = load_signal_closes(wanted)
    source["signal_close"] = [
        closes[(int(row.signal_bar_open.value), int(row.instrument_id))]
        for row in source.itertuples(index=False)
    ]
    source["planned_entry_price"] = source.signal_close + source.side.astype(int) * 0.25
    source["planned_loss_per_contract"] = [
        ceil_half(((row.signal_close - row.stop) * int(row.side)) * 2.0 + 2.0)
        for row in source.itertuples(index=False)
    ]
    merged = trend.merge(
        source,
        left_on="source_opportunity_id", right_on="opportunity_id",
        how="left", validate="one_to_one", suffixes=("", "_source"),
    )
    if not pd.to_datetime(merged.entry_time, utc=True).eq(merged.prospective_fill_time).all():
        raise ValueError("opportunity fill does not match canonical entry")
    if not (merged.signal_bar_open + pd.Timedelta(minutes=1)).eq(
        pd.to_datetime(merged.entry_time, utc=True)
    ).all():
        raise ValueError("signal bar is not the completed prior minute")
    if (merged.source_available_at_source > pd.to_datetime(merged.entry_time, utc=True)).any():
        raise ValueError("structural stop became available after entry")
    if not merged.side.astype(int).eq(merged.side_source.astype(int)).all():
        raise ValueError("source side mismatch")
    if not merged.instrument_id.astype(int).eq(merged.instrument_id_source.astype(int)).all():
        raise ValueError("source instrument mismatch")
    return merged[[
        "candidate_id", "source_opportunity_id", "entry_time", "side", "instrument_id",
        "signal_bar_open", "source_available_at_source", "signal_close", "stop",
        "planned_entry_price", "planned_loss_per_contract",
    ]].rename(columns={
        "signal_bar_open": "structural_signal_bar_open",
        "source_available_at_source": "structural_available_at",
        "stop": "structural_stop",
    }).sort_values("candidate_id").reset_index(drop=True)


def build_windows() -> pd.DataFrame:
    dates = pd.read_csv(CANONICAL / "common_eligible_dates.csv").session_date.astype(str)
    active = sorted(value for value in dates if "2026-03-02" <= value <= "2026-10-13")
    if len(active) != 151:
        raise ValueError(f"expected 151 active dates, got {len(active)}")
    rows = []
    for offset in range(len(active) - 52 + 1):
        selected = tuple(active[offset:offset + 52])
        rows.append({
            "account": offset + 1,
            "first_session": selected[0],
            "last_session": selected[-1],
            "planned_sessions": 52,
            "eligible_dates": selected,
        })
    return pd.DataFrame(rows)


def marked_update(state: dict, before: float, floor: float, quantity: int,
                  offsets: tuple[float, ...]) -> None:
    for position, offset in enumerate(offsets):
        marked = before + quantity * float(offset)
        state["marked_peak"] = max(state["marked_peak"], marked)
        state["marked_dd"] = max(state["marked_dd"], state["marked_peak"] - marked)
        state["marked_min_cushion"] = min(state["marked_min_cushion"], marked - floor)
        if position < len(offsets) - 1 and marked <= floor + 1e-9:
            state["intratrade_cross"] = True


def replay_safe(canonical: pd.DataFrame, lineage: pd.DataFrame, window, name: str,
                policy: Policy) -> tuple[dict, list[dict], list[dict]]:
    allowed = set(window.eligible_dates)
    trades = canonical.loc[canonical.entry_session_date.isin(allowed)].copy()
    trades = trades.sort_values("entry_time", kind="mergesort").reset_index(drop=True)
    risk = lineage.set_index("candidate_id")
    cash, floor, highest_eod = 25_000.0, 24_000.0, 25_000.0
    peak_closed = 25_000.0
    session_start = 25_000.0
    current = None
    streak = 0
    paused = False
    status = "unfinished"
    stop_time = None
    stop_session = None
    decisions: list[dict] = []
    ledgers: list[dict] = []
    cushions = [1_000.0]
    marks = {
        "marked_peak": 25_000.0,
        "marked_dd": 0.0,
        "marked_min_cushion": 1_000.0,
        "intratrade_cross": False,
    }
    wins = losses = 0
    costs = net_total = 0.0
    max_quantity = 0
    experiment = f"{name}-{int(window.account):03d}"
    for record in trades.to_dict("records"):
        session = str(record["entry_session_date"])
        if current is not None and session != current:
            highest_eod = max(highest_eod, cash)
            floor = max(floor, min(25_100.0, highest_eod - 1_000.0))
            session_start = cash
            streak = 0
            paused = False
            cushions.append(cash - floor)
            marks["marked_min_cushion"] = min(marks["marked_min_cushion"], cash - floor)
        current = session
        cushion = cash - floor
        usable = cushion - policy.reserve
        daily_room = cash - (session_start - policy.daily_limit)
        equity_budget = policy.equity_fraction * cash
        usable_budget = policy.usable_fraction * max(0.0, usable)
        budget = max(0.0, min(equity_budget, usable_budget, daily_room))
        cluster_cap = 5
        terminal = False
        if cushion <= policy.reserve + 1e-9:
            quantity, decision, terminal = 0, "protected_halt", True
        elif daily_room <= 1e-9:
            quantity, decision = 0, "daily_pause"
        elif paused:
            quantity, decision = 0, "cluster_pause"
        else:
            if policy.cluster:
                if streak >= 3:
                    cluster_cap, quantity, decision = 0, 0, "cluster_pause"
                else:
                    if streak == 2:
                        cluster_cap = 1
                    elif streak == 1:
                        cluster_cap = 3
                    quantity = decision = None
            else:
                quantity = decision = None
            if quantity is None:
                if record["sleeve"] == "CASH_MOMENTUM":
                    if min(usable, daily_room) + 1e-9 < 250.0:
                        quantity, decision = 0, "cash_minimum_room"
                    else:
                        quantity, decision = 1, "filled"
                else:
                    planned_loss = float(risk.loc[record["candidate_id"], "planned_loss_per_contract"])
                    quantity = min(cluster_cap, math.floor((budget + 1e-9) / planned_loss))
                    decision = "filled" if quantity >= 1 else "risk_budget"
        trend = record["sleeve"] == "TREND_PULLBACK"
        if trend:
            risk_row = risk.loc[record["candidate_id"]]
            signal_close = float(risk_row.signal_close)
            structural_stop = float(risk_row.structural_stop)
            planned_entry = float(risk_row.planned_entry_price)
            planned_loss = float(risk_row.planned_loss_per_contract)
            risk_source = "signal_close_plus_slippage_to_structural_stop"
        else:
            signal_close = structural_stop = planned_entry = planned_loss = np.nan
            risk_source = "unbounded_time_exit_cash_cap_1"
        account_net = account_cost = 0.0
        cash_after = cash
        streak_after = streak
        filled = decision == "filled"
        row = {
            "experiment_id": experiment, "policy": name, "account": int(window.account),
            "first_session": window.first_session, "last_session": window.last_session,
            "candidate_id": record["candidate_id"], "entry_time": record["entry_time"],
            "exit_time": record["exit_time"], "entry_session_date": session,
            "sleeve": record["sleeve"], "risk_source": risk_source,
            "signal_close": signal_close, "structural_stop": structural_stop,
            "planned_entry_price": planned_entry,
            "planned_loss_per_contract": planned_loss,
            "cash_before": cash, "floor_before": floor, "cushion_before": cushion,
            "reserve": policy.reserve, "usable_cushion": usable,
            "session_start_cash": session_start, "daily_loss_limit": policy.daily_limit,
            "daily_room": daily_room, "equity_budget": equity_budget,
            "usable_budget": usable_budget, "risk_budget": budget,
            "loss_streak_before": streak, "cluster_cap": cluster_cap,
            "quantity": int(quantity), "decision": decision, "terminal": terminal,
            "filled": filled, "per_contract_net_dollars": float(record["net_dollars"]),
            "account_net_dollars": account_net, "account_modeled_costs": account_cost,
            "cash_after": cash_after, "floor_after": floor,
            "cushion_after": cash_after - floor, "loss_streak_after": streak_after,
        }
        decisions.append(row)
        if terminal:
            status, stop_time, stop_session = "protected_halt", record["entry_time"], session
            break
        if not filled:
            continue
        before = cash
        account_net = int(quantity) * float(record["net_dollars"])
        account_cost = int(quantity) * float(record["modeled_costs"])
        marked_update(marks, before, floor, int(quantity), parse_marks(record["marked_offsets"]))
        cash += account_net
        net_total += account_net
        costs += account_cost
        max_quantity = max(max_quantity, int(quantity))
        peak_closed = max(peak_closed, cash)
        cushions.append(cash - floor)
        marks["marked_peak"] = max(marks["marked_peak"], cash)
        marks["marked_dd"] = max(marks["marked_dd"], marks["marked_peak"] - cash)
        if account_net < 0:
            streak += 1
            losses += 1
        elif account_net > 0:
            streak = 0
            wins += 1
        if policy.cluster and streak >= 3:
            paused = True
        row.update(
            account_net_dollars=account_net, account_modeled_costs=account_cost,
            cash_after=cash, cushion_after=cash - floor, loss_streak_after=streak,
        )
        ledgers.append({
            "experiment_id": experiment, "policy": name, "account": int(window.account),
            "first_session": window.first_session, "last_session": window.last_session,
            "candidate_id": record["candidate_id"], "position_free_at": record["exit_time"],
            "entry_session_date": session, "trade_number": len(ledgers) + 1,
            "quantity": int(quantity), "per_contract_net_pnl": float(record["net_dollars"]),
            "trade_net_pnl": account_net, "closed_balance": cash,
            "active_floor": floor, "floor_cushion": cash - floor,
            "closed_drawdown": peak_closed - cash,
        })
        if cash <= floor + 1e-9:
            status = "breached"
        elif cash >= 26_250.0 - 1e-9:
            status = "passed"
        elif cash - floor <= policy.reserve + 1e-9:
            status = "protected_halt"
        if status != "unfinished":
            stop_time, stop_session = record["exit_time"], session
            break
    if current is not None and status == "unfinished":
        highest_eod = max(highest_eod, cash)
        floor = max(floor, min(25_100.0, highest_eod - 1_000.0))
        cushions.append(cash - floor)
        marks["marked_min_cushion"] = min(marks["marked_min_cushion"], cash - floor)
    stop_index = tuple(window.eligible_dates).index(stop_session) + 1 if stop_session else 52
    final_session = stop_session or window.last_session
    calendar_days = (pd.Timestamp(final_session) - pd.Timestamp(window.first_session)).days + 1
    account = {
        "experiment_id": experiment, "policy": name, "account": int(window.account),
        "first_session": window.first_session, "last_session": window.last_session,
        "planned_sessions": 52, "outcome": status, "status": status,
        "stop_time": None if stop_time is None else pd.Timestamp(stop_time).isoformat(),
        "stop_session": stop_session,
        "starting_balance": 25_000.0, "initial_floor": 24_000.0,
        "trailing_distance": 1_000.0, "floor_cap": 25_100.0,
        "pass_target": 26_250.0, "max_contracts": 5,
        "maximum_quantity": max_quantity, "trades": len(ledgers), "wins": wins,
        "losses": losses, "net_pnl": net_total, "final_balance": cash,
        "active_floor_at_stop": floor,
        "minimum_closed_floor_cushion": min(cushions),
        "maximum_closed_drawdown": max((row["closed_drawdown"] for row in ledgers), default=0.0),
        "modeled_costs": costs, "stop_session": stop_session,
        "eligible_sessions_observed": stop_index, "calendar_days_observed": calendar_days,
        "maximum_marked_drawdown": marks["marked_dd"],
        "minimum_marked_floor_cushion": min(marks["marked_min_cushion"], min(cushions)),
        "intratrade_floor_crossed": marks["intratrade_cross"],
        "candidate_decisions": len(decisions),
        "skipped_candidates": sum(not row["filled"] for row in decisions),
        "unused_candidates_after_stop": len(trades) - len(decisions),
    }
    return account, decisions, ledgers


def replay_control(canonical: pd.DataFrame, window, name: str, maximum: int):
    allowed = set(window.eligible_dates)
    trades = canonical.loc[canonical.entry_session_date.isin(allowed)].copy()
    trades = trades.sort_values("exit_time", kind="mergesort").reset_index(drop=True)
    cash, floor, highest_eod, peak_closed = 25_000.0, 24_000.0, 25_000.0, 25_000.0
    current = None
    status = "unfinished"
    stop_time = stop_session = None
    rows, ledgers = [], []
    cushions: list[float] = []
    marks = {"marked_peak": 25_000.0, "marked_dd": 0.0,
             "marked_min_cushion": 1_000.0, "intratrade_cross": False}
    experiment = f"{name}-{int(window.account):03d}"
    for record in trades.to_dict("records"):
        session = pd.Timestamp(record["exit_time"]).tz_convert(NEW_YORK).strftime("%Y-%m-%d")
        if current is not None and session != current:
            highest_eod = max(highest_eod, cash)
            floor = max(floor, min(25_100.0, highest_eod - 1_000.0))
        current = session
        before = cash
        cushion = cash - floor
        quantity = min(maximum, max(1, int(cushion // 250.0) + 1))
        pnl = quantity * float(record["net_dollars"])
        marked_update(marks, before, floor, quantity, parse_marks(record["marked_offsets"]))
        cash += pnl
        peak_closed = max(peak_closed, cash)
        cushions.append(cash - floor)
        marks["marked_peak"] = max(marks["marked_peak"], cash)
        marks["marked_dd"] = max(marks["marked_dd"], marks["marked_peak"] - cash)
        rows.append({
            "experiment_id": experiment, "candidate_id": record["candidate_id"],
            "quantity": quantity, "cushion_before_entry": cushion,
            "account_net_dollars": pnl, "account_modeled_costs": quantity * 2.0,
        })
        ledgers.append({
            "experiment_id": experiment, "trade_number": len(ledgers) + 1,
            "quantity": quantity, "trade_net_pnl": pnl, "closed_balance": cash,
            "active_floor": floor, "floor_cushion": cash - floor,
            "closed_drawdown": peak_closed - cash,
        })
        if cash <= floor:
            status = "breached"
        elif cash >= 26_250.0:
            status = "passed"
        if status != "unfinished":
            stop_time, stop_session = record["exit_time"], session
            break
    if current is not None and status == "unfinished":
        highest_eod = max(highest_eod, cash)
        floor = max(floor, min(25_100.0, highest_eod - 1_000.0))
    pnl_values = [row["account_net_dollars"] for row in rows]
    stop_index = tuple(window.eligible_dates).index(stop_session) + 1 if stop_session else 52
    final_session = stop_session or window.last_session
    account = {
        "experiment_id": experiment, "policy": name, "account": int(window.account),
        "outcome": status, "status": status,
        "stop_time": None if stop_time is None else pd.Timestamp(stop_time).isoformat(),
        "stop_session": stop_session, "trades": len(rows),
        "wins": sum(value > 0 for value in pnl_values),
        "losses": sum(value < 0 for value in pnl_values),
        "net_pnl": sum(pnl_values), "final_balance": cash,
        "active_floor_at_stop": floor,
        "minimum_closed_floor_cushion": min(cushions) if cushions else 1_000.0,
        "maximum_closed_drawdown": max((row["closed_drawdown"] for row in ledgers), default=0.0),
        "modeled_costs": sum(row["account_modeled_costs"] for row in rows),
        "maximum_quantity": max((row["quantity"] for row in rows), default=0),
        "eligible_sessions_observed": stop_index,
        "calendar_days_observed": (pd.Timestamp(final_session) - pd.Timestamp(window.first_session)).days + 1,
        "maximum_marked_drawdown": marks["marked_dd"],
        "minimum_marked_floor_cushion": marks["marked_min_cushion"],
        "intratrade_floor_crossed": marks["intratrade_cross"],
        "candidate_decisions": len(rows), "skipped_candidates": 0,
        "unused_candidates_after_stop": len(trades) - len(rows),
    }
    return account, rows, ledgers


def compare_frame(expected: pd.DataFrame, actual: pd.DataFrame, keys: list[str],
                  numeric: list[str], text: list[str], boolean: list[str] = ()) -> list[str]:
    mismatches: list[str] = []
    if expected.duplicated(keys).any() or actual.duplicated(keys).any():
        return ["duplicate comparison keys"]
    merged = expected.merge(actual, on=keys, how="outer", suffixes=("_expected", "_actual"), indicator=True)
    if not merged._merge.eq("both").all():
        mismatches.append(f"key inventory {merged._merge.value_counts().to_dict()}")
        merged = merged.loc[merged._merge.eq("both")]
    for column in numeric:
        left = pd.to_numeric(merged[f"{column}_expected"], errors="coerce")
        right = pd.to_numeric(merged[f"{column}_actual"], errors="coerce")
        bad = ~np.isclose(left, right, rtol=0.0, atol=1e-8, equal_nan=True)
        if bad.any():
            mismatches.append(f"{column}: {int(bad.sum())}")
    for column in text:
        left = merged[f"{column}_expected"].fillna("<NA>").astype(str)
        right = merged[f"{column}_actual"].fillna("<NA>").astype(str)
        bad = ~left.eq(right)
        if bad.any():
            mismatches.append(f"{column}: {int(bad.sum())}")
    for column in boolean:
        left = bool_series(merged[f"{column}_expected"])
        right = bool_series(merged[f"{column}_actual"])
        bad = ~left.eq(right)
        if bad.any():
            mismatches.append(f"{column}: {int(bad.sum())}")
    return mismatches


def run(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output).resolve()
    checks: list[dict] = []

    def check(name: str, passed: bool, detail) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": clean(detail)})

    hashes = {name: digest(path) for name, (path, _) in PINNED_INPUTS.items()}
    check("pinned_source_hashes", all(hashes[name] == expected for name, (_, expected) in PINNED_INPUTS.items()), hashes)
    exported_hashes = json.loads((output / "input_hashes.json").read_text(encoding="utf-8"))
    check("exported_input_hashes", exported_hashes == hashes, exported_hashes)
    source_hashes = json.loads((output / "source_hashes.json").read_text(encoding="utf-8"))
    source_ok = all(
        digest(output / "source" / name) == value
        for name, value in source_hashes.items()
    )
    check("source_snapshot_hashes", source_ok, source_hashes)
    source_audit = json.loads((CANONICAL / "audit.json").read_text(encoding="utf-8"))
    check("canonical_source_audit", source_audit.get("status") == "PASS", source_audit.get("status"))

    canonical = pd.read_csv(CANONICAL / "walk_forward_trades.csv")
    for column in ("entry_time", "exit_time"):
        canonical[column] = pd.to_datetime(canonical[column], utc=True, errors="raise")
    canonical["entry_session_date"] = canonical.entry_session_date.astype(str)
    canonical["marked_offsets"] = canonical.marked_offsets.map(parse_marks)
    counts = canonical.evaluation_kind.value_counts().to_dict()
    inventory_ok = len(canonical) == 375 and counts == {"walk_forward_test": 354, "partial_monitor": 21}
    check("canonical_trade_inventory", inventory_ok, counts)
    nonoverlap = canonical.sort_values("entry_time").entry_time.iloc[1:].reset_index(drop=True).ge(
        canonical.sort_values("entry_time").exit_time.iloc[:-1].reset_index(drop=True)
    ).all()
    exit_dates = canonical.exit_time.dt.tz_convert(NEW_YORK).dt.strftime("%Y-%m-%d")
    check("canonical_order_and_same_session", bool(nonoverlap and exit_dates.eq(canonical.entry_session_date).all()), len(canonical))

    windows = build_windows()
    exported_windows = pd.read_csv(output / "start_windows.csv")
    exported_windows["eligible_dates"] = exported_windows.eligible_dates.map(lambda value: tuple(str(value).split(";")))
    window_mismatch = compare_frame(
        windows, exported_windows, ["account"], ["planned_sessions"],
        ["first_session", "last_session", "eligible_dates"],
    )
    check("rolling_window_reconstruction", not window_mismatch and len(windows) == 100, window_mismatch or "100 x 52")

    lineage = build_risk_lineage(canonical)
    artifact_lineage = pd.read_csv(output / "signal_risk_lineage.csv")
    lineage_mismatch = compare_frame(
        lineage, artifact_lineage, ["candidate_id"],
        ["source_opportunity_id", "side", "instrument_id", "signal_close", "structural_stop", "planned_entry_price", "planned_loss_per_contract"],
        ["entry_time", "structural_signal_bar_open", "structural_available_at"],
    )
    check("causal_risk_lineage_reconstruction", not lineage_mismatch and len(lineage) == 248, lineage_mismatch or "248 exact rows")
    check("planned_risk_is_not_atr_proxy", int((
        ((canonical.loc[canonical.sleeve.eq("TREND_PULLBACK")].set_index("candidate_id").signal_atr14.astype(float) * 2.0 + 2.0)
         < lineage.set_index("candidate_id").planned_loss_per_contract - 1e-9)
    ).sum()) == 242, "242/248 ATR proxies understate pre-fill structural risk")

    expected_accounts, expected_decisions, expected_ledgers = [], [], []
    for name, policy in POLICIES.items():
        for window in windows.itertuples(index=False):
            account, decision_rows, ledger_rows = replay_safe(canonical, lineage, window, name, policy)
            expected_accounts.append(account)
            expected_decisions.extend(decision_rows)
            expected_ledgers.extend(ledger_rows)
    exp_accounts = pd.DataFrame(expected_accounts)
    exp_decisions = pd.DataFrame(expected_decisions)
    exp_ledgers = pd.DataFrame(expected_ledgers)
    act_accounts_all = pd.read_csv(output / "accounts.csv")
    act_accounts = act_accounts_all.loc[act_accounts_all.policy.isin(POLICIES)].copy()
    act_decisions = pd.read_csv(output / "decisions.csv")
    act_ledgers = pd.read_csv(output / "account_ledger.csv")

    decision_numeric = [
        "account", "signal_close", "structural_stop", "planned_entry_price",
        "planned_loss_per_contract", "cash_before", "floor_before", "cushion_before",
        "reserve", "usable_cushion", "session_start_cash", "daily_loss_limit",
        "daily_room", "equity_budget", "usable_budget", "risk_budget",
        "loss_streak_before", "cluster_cap", "quantity", "per_contract_net_dollars",
        "account_net_dollars", "account_modeled_costs", "cash_after", "floor_after",
        "cushion_after", "loss_streak_after",
    ]
    decision_text = [
        "policy", "first_session", "last_session", "entry_time", "exit_time",
        "entry_session_date", "sleeve", "risk_source", "decision",
    ]
    decision_mismatch = compare_frame(
        exp_decisions, act_decisions, ["experiment_id", "candidate_id"],
        decision_numeric, decision_text, ["terminal", "filled"],
    )
    check("all_safeguard_decisions_exact", not decision_mismatch, decision_mismatch or f"{len(exp_decisions)} decisions")
    check("all_safeguard_quantities_exact", not any(item.startswith("quantity:") for item in decision_mismatch), Counter(exp_decisions.quantity))
    check("skipped_candidates_do_not_change_state", bool(
        np.isclose(exp_decisions.loc[~exp_decisions.filled, "cash_before"],
                   exp_decisions.loc[~exp_decisions.filled, "cash_after"]).all()
    ), int((~exp_decisions.filled).sum()))

    ledger_mismatch = compare_frame(
        exp_ledgers, act_ledgers, ["experiment_id", "candidate_id"],
        ["account", "trade_number", "quantity", "per_contract_net_pnl", "trade_net_pnl", "closed_balance", "active_floor", "floor_cushion", "closed_drawdown"],
        ["policy", "first_session", "last_session", "position_free_at", "entry_session_date"],
    )
    check("all_safeguard_ledgers_exact", not ledger_mismatch, ledger_mismatch or f"{len(exp_ledgers)} fills")

    account_numeric = [
        "account", "trades", "wins", "losses", "net_pnl", "final_balance",
        "active_floor_at_stop", "minimum_closed_floor_cushion", "maximum_closed_drawdown",
        "modeled_costs", "maximum_quantity", "eligible_sessions_observed",
        "calendar_days_observed", "maximum_marked_drawdown",
        "minimum_marked_floor_cushion", "candidate_decisions", "skipped_candidates",
        "unused_candidates_after_stop",
    ]
    account_text = ["policy", "outcome", "status", "stop_time", "stop_session"]
    account_mismatch = compare_frame(
        exp_accounts, act_accounts, ["experiment_id"], account_numeric,
        account_text, ["intratrade_floor_crossed"],
    )
    check("all_safeguard_accounts_exact", not account_mismatch, account_mismatch or "300 accounts")
    check("safeguard_terminal_halts_exact", not any(
        item.startswith(("outcome:", "status:", "stop_time:", "stop_session:"))
        for item in account_mismatch
    ), exp_accounts.groupby(["policy", "outcome"]).size().to_dict())
    no_post_terminal = all(
        int(row.candidate_decisions + row.unused_candidates_after_stop)
        == int(canonical.entry_session_date.isin(set(windows.loc[windows.account.eq(row.account), "eligible_dates"].iloc[0])).sum())
        for row in exp_accounts.itertuples(index=False)
    )
    check("no_post_terminal_candidate", no_post_terminal, len(exp_accounts))

    control_accounts, control_rows, control_ledgers = [], [], []
    for name, maximum in (("fixed_1", 1), ("cushion_max_5", 5)):
        for window in windows.itertuples(index=False):
            account, rows, ledgers = replay_control(canonical, window, name, maximum)
            control_accounts.append(account)
            control_rows.extend(rows)
            control_ledgers.extend(ledgers)
    exp_control_accounts = pd.DataFrame(control_accounts)
    exp_control_rows = pd.DataFrame(control_rows)
    exp_control_ledgers = pd.DataFrame(control_ledgers)
    act_control_accounts = act_accounts_all.loc[act_accounts_all.policy.isin(("fixed_1", "cushion_max_5"))]
    control_account_mismatch = compare_frame(
        exp_control_accounts, act_control_accounts, ["experiment_id"], account_numeric,
        account_text, ["intratrade_floor_crossed"],
    )
    check("control_accounts_exact", not control_account_mismatch, control_account_mismatch or "200 accounts")
    act_control_rows = pd.read_csv(output / "control_account_trades.csv")
    control_trade_mismatch = compare_frame(
        exp_control_rows, act_control_rows, ["experiment_id", "candidate_id"],
        ["quantity", "cushion_before_entry", "account_net_dollars", "account_modeled_costs"], [],
    )
    check("control_quantities_and_economics_exact", not control_trade_mismatch, control_trade_mismatch or f"{len(exp_control_rows)} fills")
    act_control_ledgers = pd.read_csv(output / "control_account_ledger.csv")
    control_ledger_mismatch = compare_frame(
        exp_control_ledgers, act_control_ledgers, ["experiment_id", "trade_number"],
        ["quantity", "trade_net_pnl", "closed_balance", "active_floor", "floor_cushion", "closed_drawdown"], [],
    )
    check("control_floor_and_cash_paths_exact", not control_ledger_mismatch, control_ledger_mismatch or f"{len(exp_control_ledgers)} ledger rows")
    control_outcomes = exp_control_accounts.groupby(["policy", "outcome"]).size().to_dict()
    control_q = exp_control_rows.loc[exp_control_rows.experiment_id.str.startswith("cushion_max_5")].quantity.value_counts().sort_index().to_dict()
    check("old_control_regression", control_outcomes == {
        ("fixed_1", "passed"): 87, ("fixed_1", "breached"): 1,
        ("fixed_1", "unfinished"): 12, ("cushion_max_5", "passed"): 72,
        ("cushion_max_5", "breached"): 28,
    } and control_q == {1: 155, 2: 272, 3: 228, 4: 145, 5: 472},
          {"outcomes": control_outcomes, "quantities": control_q})

    all_expected_accounts = pd.concat([exp_control_accounts, exp_accounts], ignore_index=True)
    all_expected_fills = pd.concat([
        exp_control_rows.assign(policy=exp_control_rows.experiment_id.str.rsplit("-", n=1).str[0], filled=True),
        exp_decisions.loc[exp_decisions.filled],
    ], ignore_index=True, sort=False)
    artifact_summary = pd.read_csv(output / "summary.csv")
    summary_mismatches = []
    for policy, group in all_expected_accounts.groupby("policy"):
        row = artifact_summary.loc[artifact_summary.policy.eq(policy)].iloc[0]
        outcomes = group.outcome.value_counts().to_dict()
        fills = all_expected_fills.loc[all_expected_fills.policy.eq(policy)]
        expected_values = {
            "accounts": len(group), "passes": outcomes.get("passed", 0),
            "breaches": outcomes.get("breached", 0),
            "protected_halts": outcomes.get("protected_halt", 0),
            "unfinished": outcomes.get("unfinished", 0),
            "total_account_trades": group.trades.sum(),
            "median_net_pnl": group.net_pnl.median(),
            "median_closed_drawdown": group.maximum_closed_drawdown.median(),
            "worst_closed_drawdown": group.maximum_closed_drawdown.max(),
            "minimum_closed_floor_cushion": group.minimum_closed_floor_cushion.min(),
            "minimum_marked_floor_cushion": group.minimum_marked_floor_cushion.min(),
            "accounts_with_intratrade_floor_cross": group.intratrade_floor_crossed.sum(),
            "modeled_costs": group.modeled_costs.sum(),
        }
        if policy in POLICIES:
            expected_values["total_skipped_candidates"] = group.skipped_candidates.sum()
        for quantity in range(1, 6):
            expected_values[f"trades_at_{quantity}"] = int((pd.to_numeric(fills.quantity) == quantity).sum())
        for column, expected in expected_values.items():
            actual = row[column]
            if not math.isclose(float(actual), float(expected), abs_tol=1e-8):
                summary_mismatches.append(f"{policy}.{column}")
    check("performance_summary_recomputed", not summary_mismatches, summary_mismatches or "all key fields")

    expected_skips = (
        exp_decisions.loc[~exp_decisions.filled]
        .groupby(["policy", "decision"], sort=True)
        .agg(candidates=("candidate_id", "size"), accounts=("experiment_id", "nunique"),
             sessions=("entry_session_date", "nunique")).reset_index()
    )
    actual_skips = pd.read_csv(output / "skip_reasons.csv")
    skip_mismatch = compare_frame(expected_skips, actual_skips, ["policy", "decision"],
                                  ["candidates", "accounts", "sessions"], [])
    check("skip_reason_summary_recomputed", not skip_mismatch, skip_mismatch or len(expected_skips))

    baseline = all_expected_accounts.loc[all_expected_accounts.policy.eq("cushion_max_5"), ["account", "outcome"]].rename(columns={"outcome": "baseline_outcome"})
    expected_transitions = (
        all_expected_accounts.loc[~all_expected_accounts.policy.eq("cushion_max_5"), ["policy", "account", "outcome"]]
        .merge(baseline, on="account", validate="many_to_one")
        .groupby(["policy", "baseline_outcome", "outcome"], sort=True).size()
        .rename("accounts").reset_index()
    )
    actual_transitions = pd.read_csv(output / "transition_matrix.csv")
    transition_mismatch = compare_frame(
        expected_transitions, actual_transitions,
        ["policy", "baseline_outcome", "outcome"], ["accounts"], [],
    )
    check("transition_matrix_recomputed", not transition_mismatch, transition_mismatch or len(expected_transitions))

    output_audit = json.loads((output / "audit.json").read_text(encoding="utf-8"))
    check("internal_audit_was_pass", output_audit.get("status") == "PASS" and output_audit.get("failed") == [], output_audit.get("status"))
    failed = [item["name"] for item in checks if not item["passed"]]
    payload = {
        "status": "PASS" if not failed else "FAIL",
        "passed": len(checks) - len(failed),
        "total": len(checks),
        "failed": failed,
        "checks": checks,
        "method": (
            "Independent replay from pinned CSV inputs. The audit module does not import "
            "the safeguard decision or runner modules."
        ),
        "limitations": (
            "The 100 account windows overlap heavily and use an already-viewed retrospective "
            "2026 trade stream; passing this audit establishes arithmetic and timing "
            "consistency, not future strategy validity or loss guarantees."
        ),
    }
    (output / "independent_audit.json").write_text(
        json.dumps(clean(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = run(args.output)
    print(f"INDEPENDENT AUDIT {result['status']} {result['passed']}/{result['total']}")
    if result["failed"]:
        print("FAILED", ", ".join(result["failed"]))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
