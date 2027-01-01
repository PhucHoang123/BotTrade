"""Deterministic matched-entry controls for fixed-one-contract research.

These controls deliberately do not recreate protected-account sizing.  They
compare a strategy with fair-coin directions under the same eligible sessions,
entry minute, frozen stop distance, target, holding period, costs, and minute
execution path.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
import pandas as pd


NY = "America/New_York"
DRAW_METRICS = (
    "net_pnl", "win_rate", "profit_factor", "average_win", "average_loss",
    "average_net_trade", "longest_losing_streak", "max_marked_drawdown",
)


def _seed(master_seed: int, scope: str, control: str) -> int:
    payload = f"{int(master_seed)}|{scope}|{control}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _block(values) -> tuple[float, float, float, float]:
    equity = np.asarray(values, dtype=float)
    if not len(equity) or not np.isfinite(equity).all():
        raise ValueError("A control path block needs finite equity observations")
    relative = equity - equity[0]
    internal = float(np.max(np.maximum.accumulate(relative) - relative))
    return float(relative.max()), float(relative.min()), internal, float(relative[-1])


def build_outcome_table(result: dict, expected_dates, side: int) -> pd.DataFrame:
    """Reduce one forced-direction engine run to one exact session block/date."""
    if side not in (-1, 1):
        raise ValueError("Control side must be -1 or 1")
    if result.get("status") != "completed" or result.get("error") or result.get("open_position"):
        raise ValueError("Forced control run did not complete cleanly")
    dates = sorted(map(str, expected_dates))
    trades = pd.DataFrame(result.get("trades", []))
    path = pd.DataFrame(result.get("path", []))
    if len(trades) != len(dates):
        raise ValueError(f"Expected one control trade on {len(dates)} dates; got {len(trades)}")
    if path.empty or not {"ny_session", "equity"}.issubset(path):
        raise ValueError("Forced control run did not capture an equity path")
    if trades.ny_session.astype(str).duplicated().any():
        raise ValueError("Forced control run has multiple trades in one session")
    by_trade = trades.assign(ny_session=trades.ny_session.astype(str)).set_index("ny_session")
    if set(by_trade.index) != set(dates):
        raise ValueError("Forced control trade dates do not match eligible opportunities")
    groups = {str(day): group for day, group in path.groupby(path.ny_session.astype(str), sort=False)}
    rows = []
    for day in dates:
        if day not in groups:
            raise ValueError(f"Missing captured path for control date {day}")
        trade = by_trade.loc[day]
        high, low, internal, end = _block(groups[day].equity)
        net = float(trade.net_dollars)
        if not math.isclose(end, net, abs_tol=1e-7):
            raise ValueError(f"Control session path does not reconcile on {day}: {end} versus {net}")
        rows.append({
            "date": day, "side": side, "direction": "long" if side == 1 else "short",
            "net_dollars": net, "r_multiple": float(trade.r_multiple),
            "commission_dollars": float(trade.commission_dollars),
            "slippage_dollars": float(trade.slippage_dollars),
            "path_high": high, "path_low": low,
            "path_internal_drawdown": internal, "path_end": end,
            "exit_reason": str(trade.exit_reason),
        })
    return pd.DataFrame(rows)


def compose_marked_drawdown(blocks) -> float:
    """Compose ordered session blocks without losing intraday excursions."""
    cumulative = peak = drawdown = 0.0
    for high, low, internal, end in blocks:
        high, low, internal, end = map(float, (high, low, internal, end))
        drawdown = max(drawdown, peak - (cumulative + low), internal)
        peak = max(peak, cumulative + high)
        cumulative += end
    return float(drawdown)


def selection_metrics(rows) -> dict:
    """Metrics for an ordered list of precomputed direction/session outcomes."""
    if not rows:
        return {
            "trades": 0, "net_pnl": 0.0, "win_rate": None, "profit_factor": None,
            "average_win": None, "average_loss": None, "average_net_trade": None,
            "longest_losing_streak": 0, "max_marked_drawdown": 0.0,
        }
    rows = sorted(rows, key=lambda row: row["date"])
    pnl = np.asarray([row["net_dollars"] for row in rows], dtype=float)
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    streak = longest = 0
    for value in pnl:
        streak = streak + 1 if value < 0 else 0
        longest = max(longest, streak)
    blocks = [(row["path_high"], row["path_low"], row["path_internal_drawdown"], row["path_end"])
              for row in rows]
    return {
        "trades": int(len(rows)),
        "net_pnl": float(pnl.sum()),
        "win_rate": float((pnl > 0).mean() * 100),
        "profit_factor": float(wins.sum() / -losses.sum()) if len(losses) else None,
        "average_win": float(wins.mean()) if len(wins) else None,
        "average_loss": float(losses.mean()) if len(losses) else None,
        "average_net_trade": float(pnl.mean()),
        "longest_losing_streak": int(longest),
        "max_marked_drawdown": compose_marked_drawdown(blocks),
    }


def _summary(draw_frame: pd.DataFrame, observed_by_scope: dict) -> pd.DataFrame:
    rows = []
    lower_is_better = {"longest_losing_streak", "max_marked_drawdown"}
    for (scope, control), group in draw_frame.groupby(["scope", "control"], sort=False):
        observed = observed_by_scope[scope]
        for metric in DRAW_METRICS:
            values = pd.to_numeric(group[metric], errors="coerce").dropna().to_numpy(dtype=float)
            actual = observed.get(metric)
            if actual is None or not len(values):
                median = low = p95 = high = percentile = p_value = None
            else:
                median, low, p95, high = map(
                    float, (np.median(values), *np.quantile(values, [.025, .95, .975])))
                actual = float(actual)
                percentile = float(100 * np.mean(values <= actual))
                if metric in lower_is_better:
                    p_value = float((1 + np.sum(values <= actual)) / (len(values) + 1))
                else:
                    p_value = float((1 + np.sum(values >= actual)) / (len(values) + 1))
            rows.append({
                "scope": scope, "control": control, "metric": metric,
                "observed": actual, "control_median": median,
                "control_p2_5": low, "control_p95": p95, "control_p97_5": high,
                "observed_percentile_rank": percentile,
                "empirical_one_sided_p": p_value,
                "better_direction": "lower" if metric in lower_is_better else "higher",
            })
    return pd.DataFrame(rows)


def run_matched_controls(outcomes: pd.DataFrame, actual: pd.DataFrame,
                         opportunities: pd.DataFrame, scope_dates: dict,
                         observed_by_scope: dict, *, draws: int = 2000,
                         master_seed: int = 20261017):
    """Run exact-time and bucket-matched random-entry fair-coin controls.

    ``opportunities`` must contain one row per eligible date with its causal
    continuity ``segment``. ``actual`` contains the strategy's completed
    ``date`` and ``side`` rows. Scope values are sets of eligible dates.
    """
    if type(draws) is not int or draws <= 0:
        raise ValueError("draws must be a positive integer")
    required_outcomes = {"date", "side", "net_dollars", "path_high", "path_low",
                         "path_internal_drawdown", "path_end"}
    if not required_outcomes.issubset(outcomes):
        raise ValueError("Outcome table is missing required columns")
    if not {"date", "segment"}.issubset(opportunities) or "date" not in actual:
        raise ValueError("Controls require dated opportunities and actual trades")
    outcomes = outcomes.copy()
    outcomes["date"] = outcomes.date.astype(str)
    lookup = {(row.date, int(row.side)): row._asdict() for row in outcomes.itertuples(index=False)}
    opportunities = opportunities.copy()
    opportunities["date"] = opportunities.date.astype(str)
    opportunities["month"] = opportunities.date.str[:7]
    if opportunities.date.duplicated().any():
        raise ValueError("Opportunity dates must be unique")
    actual = actual.copy()
    actual["date"] = actual.date.astype(str)
    if actual.date.duplicated().any():
        raise ValueError("Actual strategy has multiple completed trades on one date")
    rows = []
    for scope, included in scope_dates.items():
        included = set(map(str, included))
        pool = opportunities.loc[opportunities.date.isin(included)].copy()
        chosen = actual.loc[actual.date.isin(included)].copy()
        if not set(chosen.date).issubset(set(pool.date)):
            raise ValueError(f"Actual dates fall outside opportunity pool for {scope}")
        joined = chosen[["date"]].merge(pool[["date", "segment", "month"]], on="date", how="left", validate="one_to_one")
        counts = joined.groupby(["segment", "month"], dropna=False).size().to_dict()
        pools = {key: group.date.to_numpy(dtype=str) for key, group in pool.groupby(["segment", "month"], dropna=False)}
        exact_dates = np.sort(chosen.date.to_numpy(dtype=str))
        for control in ("exact_time_coin", "random_entry_coin"):
            rng = np.random.default_rng(_seed(master_seed, scope, control))
            for draw in range(draws):
                if control == "exact_time_coin":
                    selected_dates = exact_dates
                else:
                    parts = []
                    for key in sorted(counts, key=lambda x: (str(x[0]), str(x[1]))):
                        count = int(counts[key])
                        candidates = pools.get(key, np.array([], dtype=str))
                        if count > len(candidates):
                            raise ValueError(f"Insufficient random-entry pool in {scope} bucket {key}")
                        if count:
                            parts.append(rng.choice(candidates, size=count, replace=False))
                    selected_dates = np.sort(np.concatenate(parts)) if parts else np.array([], dtype=str)
                sides = np.where(rng.integers(0, 2, size=len(selected_dates)), 1, -1)
                selected = []
                for day, side in zip(selected_dates, sides):
                    key = (str(day), int(side))
                    if key not in lookup:
                        raise ValueError(f"Missing forced outcome for {key}")
                    selected.append(lookup[key])
                rows.append({"scope": scope, "control": control, "draw": draw,
                             **selection_metrics(selected)})
    draw_frame = pd.DataFrame(rows)
    return draw_frame, _summary(draw_frame, observed_by_scope)
