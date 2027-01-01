"""Reporting helpers for the frozen C01 MGC research cycle.

The module only summarizes supplied results.  It never loads market data, runs a
strategy, connects to a broker, or requests data.  Calendar tables use New York
session dates and retain eligible zero-trade periods so sparse strategies are not
made to look more active than they were.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import date, datetime
import html
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


NY = "America/New_York"
STRATEGY_NAME = "C01 pre-New-York five-hour momentum continuation"


def clean_json(value: Any) -> Any:
    """Return *value* as strict, JSON-compatible Python objects.

    Non-finite numeric values and pandas missing scalars become ``None``.  The
    conversion is recursive and keeps timestamps in ISO-8601 form.
    """
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, Mapping):
        return {str(key): clean_json(item) for key, item in value.items()}
    if isinstance(value, pd.DataFrame):
        return clean_json(value.to_dict("records"))
    if isinstance(value, pd.Series):
        return clean_json(value.to_dict())
    if isinstance(value, np.ndarray):
        return clean_json(value.tolist())
    if isinstance(value, (list, tuple)):
        return [clean_json(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [clean_json(item) for item in sorted(value, key=str)]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if hasattr(value, "item"):
        try:
            return clean_json(value.item())
        except (TypeError, ValueError):
            pass
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def _frame(records: Any) -> pd.DataFrame:
    if records is None:
        return pd.DataFrame()
    if isinstance(records, pd.DataFrame):
        return records.copy()
    if isinstance(records, Mapping):
        return pd.DataFrame([records])
    return pd.DataFrame(list(records))


def _finite_column(frame: pd.DataFrame, name: str, default: float = 0.0) -> np.ndarray:
    if name not in frame:
        return np.full(len(frame), default, dtype=float)
    values = pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"Trade column {name!r} contains a non-finite value")
    return values


def _longest_losing_streak(values: Iterable[float]) -> int:
    longest = streak = 0
    for value in values:
        streak = streak + 1 if value < 0 else 0
        longest = max(longest, streak)
    return longest


def _trade_summary(trades: Any, eligible_month_count: int) -> dict[str, Any]:
    if isinstance(eligible_month_count, bool) or not isinstance(eligible_month_count, (int, np.integer)):
        raise TypeError("eligible_month_count must be an integer")
    if eligible_month_count < 0:
        raise ValueError("eligible_month_count cannot be negative")
    frame = _frame(trades)
    count = len(frame)
    if count:
        required = {"net_dollars", "commission_dollars", "slippage_dollars"}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"Trades are missing accounting columns: {sorted(missing)}")
    net_values = _finite_column(frame, "net_dollars")
    commissions = float(_finite_column(frame, "commission_dollars").sum())
    slippage = float(_finite_column(frame, "slippage_dollars").sum())
    net = float(net_values.sum())
    total_costs = commissions + slippage
    reference = net + total_costs
    wins = net_values[net_values > 0]
    losses = net_values[net_values < 0]
    gross_wins = float(wins.sum())
    gross_losses = float(-losses.sum())
    profit_factor = gross_wins / gross_losses if gross_losses else None
    ledger_reconciled = True
    reference_reconciled = None
    if count and "gross_dollars" in frame:
        gross = _finite_column(frame, "gross_dollars")
        ledger_reconciled = bool(np.allclose(
            gross - _finite_column(frame, "commission_dollars"), net_values,
            rtol=0, atol=1e-7))
    reference_fields = {"entry_reference", "exit_reference", "side", "quantity"}
    if count and reference_fields.issubset(frame):
        reference_values = (
            (_finite_column(frame, "exit_reference") -
             _finite_column(frame, "entry_reference")) *
            _finite_column(frame, "side") * 10 * _finite_column(frame, "quantity")
        )
        reference_reconciled = bool(np.allclose(
            reference_values,
            net_values + _finite_column(frame, "commission_dollars") +
            _finite_column(frame, "slippage_dollars"),
            rtol=0, atol=1e-7))
        ledger_reconciled = ledger_reconciled and reference_reconciled
    return {
        "trades": count,
        "eligible_months": int(eligible_month_count),
        "trades_per_eligible_month": count / eligible_month_count if eligible_month_count else None,
        "net_pnl": net,
        "reference_pnl_before_costs": reference,
        "commissions": commissions,
        "slippage_dollars": slippage,
        "total_modeled_costs": total_costs,
        "ledger_accounting_reconciled": ledger_reconciled,
        "reference_fill_reconciled": reference_reconciled,
        "accounting_reconciled": ledger_reconciled,
        "wins": int(len(wins)),
        "losses": int(len(losses)),
        "breakevens": int((net_values == 0).sum()),
        "win_rate": float(100 * len(wins) / count) if count else None,
        "average_win": float(wins.mean()) if len(wins) else None,
        "average_loss": float(losses.mean()) if len(losses) else None,
        "average_net_trade": float(net_values.mean()) if count else None,
        "expectancy_dollars": float(net_values.mean()) if count else None,
        "profit_factor": float(profit_factor) if profit_factor is not None else None,
        "profit_factor_infinite": bool(len(wins) and not len(losses)),
        "longest_losing_streak": _longest_losing_streak(net_values),
    }


def research_metrics(
    result_or_trades: Any,
    eligible_month_count: int,
    *,
    max_marked_drawdown: float | None = None,
    initial_equity: float = 25_000.0,
) -> dict[str, Any]:
    """Summarize a suite-engine result or a trade collection.

    ``max_marked_drawdown`` should be the engine/path result for the exact scope
    being reported.  Passing it explicitly takes precedence over a result's
    top-level value.  It is never reconstructed from closed trades.
    """
    is_result = isinstance(result_or_trades, Mapping) and "trades" in result_or_trades
    result = result_or_trades if is_result else {}
    trades = result.get("trades", []) if is_result else result_or_trades
    metrics = _trade_summary(trades, eligible_month_count)
    supplied_dd = max_marked_drawdown
    if supplied_dd is None and is_result:
        supplied_dd = result.get("max_marked_drawdown")
    if supplied_dd is not None:
        supplied_dd = float(supplied_dd)
        if not math.isfinite(supplied_dd) or supplied_dd < 0:
            raise ValueError("max_marked_drawdown must be finite and nonnegative")
    final_equity = result.get("final_equity") if is_result else None
    if final_equity is None:
        final_equity = float(initial_equity) + metrics["net_pnl"]
    final_equity = float(final_equity)
    if not math.isfinite(final_equity):
        raise ValueError("final_equity must be finite")
    status = result.get("status", "completed") if is_result else "completed"
    open_detail = result.get("open_position") if is_result else None
    error = result.get("error") if is_result else None
    clean_close = is_result and open_detail is None and error is None
    cash_reconciled = (math.isclose(final_equity, float(initial_equity) + metrics["net_pnl"],
                                    rel_tol=0, abs_tol=1e-7)
                       if clean_close else None)
    if clean_close:
        metrics["accounting_reconciled"] = bool(
            metrics["ledger_accounting_reconciled"] and cash_reconciled)
    metrics.update({
        "max_marked_drawdown": supplied_dd,
        "net_to_max_drawdown": metrics["net_pnl"] / supplied_dd if supplied_dd else None,
        "final_equity": final_equity,
        "status": status,
        "error": clean_json(error),
        "open_position": open_detail is not None,
        "open_position_detail": clean_json(open_detail),
        "unfinished": bool(open_detail is not None or error is not None or status == "failed_data"),
        "last_processed": result.get("last_processed") if is_result else None,
        "breached": bool(result.get("breach")) if is_result else False,
        "permanently_disabled": bool(result.get("permanently_disabled")) if is_result else False,
        "target_reached": bool(result.get("target_reached")) if is_result else False,
        "cash_to_trade_ledger_reconciled": cash_reconciled,
    })
    return clean_json(metrics)


def _eligible_frame(eligible_dates: Any) -> pd.DataFrame:
    if isinstance(eligible_dates, pd.DataFrame):
        if "date" not in eligible_dates:
            raise ValueError("Eligible-date frame must contain a date column")
        eligible = eligible_dates
        if "eligible" in eligible:
            eligible = eligible.loc[eligible["eligible"].astype(bool)]
        raw = eligible["date"]
    elif isinstance(eligible_dates, pd.Series):
        raw = eligible_dates
    else:
        raw = pd.Series([] if eligible_dates is None else list(eligible_dates), dtype=object)
    stamps = pd.to_datetime(raw, errors="raise")
    if getattr(stamps.dt, "tz", None) is not None:
        stamps = stamps.dt.tz_convert(NY).dt.tz_localize(None)
    days = stamps.dt.normalize().drop_duplicates().sort_values().reset_index(drop=True)
    return pd.DataFrame({"date": days, "date_text": days.dt.strftime("%Y-%m-%d"),
                         "month": days.dt.strftime("%Y-%m"), "year": days.dt.strftime("%Y")})


def _session_dates(frame: pd.DataFrame) -> pd.Series:
    if frame.empty:
        return pd.Series(dtype="object", index=frame.index)
    if "ny_session" in frame:
        stamps = pd.to_datetime(frame["ny_session"], errors="raise")
        if getattr(stamps.dt, "tz", None) is not None:
            stamps = stamps.dt.tz_convert(NY).dt.tz_localize(None)
        return stamps.dt.strftime("%Y-%m-%d")
    if "entry_time" not in frame:
        raise ValueError("Trades need ny_session or entry_time for calendar tables")
    stamps = pd.to_datetime(frame["entry_time"], utc=True, errors="raise").dt.tz_convert(NY)
    return stamps.dt.strftime("%Y-%m-%d")


def _path_with_dates(path: Any) -> pd.DataFrame:
    frame = _frame(path)
    if frame.empty:
        return frame.assign(date_text=pd.Series(dtype="object"))
    if "equity" not in frame:
        raise ValueError("Captured path needs an equity column")
    equities = pd.to_numeric(frame["equity"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(equities).all():
        raise ValueError("Captured path contains non-finite equity")
    frame["equity"] = equities
    if "ny_session" in frame:
        dates = pd.to_datetime(frame["ny_session"], errors="raise")
        if getattr(dates.dt, "tz", None) is not None:
            dates = dates.dt.tz_convert(NY).dt.tz_localize(None)
        frame["date_text"] = dates.dt.strftime("%Y-%m-%d")
    elif "timestamp" in frame:
        frame["date_text"] = pd.to_datetime(frame["timestamp"], utc=True, errors="raise").dt.tz_convert(NY).dt.strftime("%Y-%m-%d")
    else:
        raise ValueError("Captured path needs ny_session or timestamp")
    if "timestamp" in frame:
        frame = frame.assign(_timestamp=pd.to_datetime(frame["timestamp"], utc=True, errors="raise")).sort_values("_timestamp", kind="stable")
    return frame


def _marked_drawdown(path: pd.DataFrame, dates: set[str]) -> tuple[float | None, float | None, float | None, int]:
    if path.empty:
        return None, None, None, 0
    selected = path.loc[path["date_text"].isin(dates)]
    if selected.empty:
        return None, None, None, 0
    equity = selected["equity"].to_numpy(dtype=float)
    drawdown = float((np.maximum.accumulate(equity) - equity).max())
    return drawdown, float(equity[0]), float(equity[-1]), len(equity)


def _period_row(label: str, dates: set[str], trades: pd.DataFrame, path: pd.DataFrame) -> dict[str, Any]:
    selected = trades.loc[trades["_date_text"].isin(dates)].drop(columns="_date_text", errors="ignore")
    months = len({day[:7] for day in dates})
    row = {"period": label, "eligible_days": len(dates), **_trade_summary(selected, months)}
    dd, starting, ending, observations = _marked_drawdown(path, dates)
    row.update(max_marked_drawdown=dd,
               net_to_max_drawdown=row["net_pnl"] / dd if dd else None,
               starting_marked_equity=starting, ending_marked_equity=ending,
               path_observations=observations)
    if len(selected) and "entry_time" in selected:
        entries = pd.to_datetime(selected["entry_time"], utc=True, errors="raise")
        row.update(first_trade=entries.min().isoformat(), last_trade=entries.max().isoformat())
    else:
        row.update(first_trade=None, last_trade=None)
    return clean_json(row)


def calendar_tables(trades: Any, eligible_dates: Any, *, path: Any = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build complete eligible-month and eligible-year performance tables.

    Captured path values are optional.  When supplied, marked drawdown is
    calculated from those observations for each calendar scope.  A period with
    no path observations receives ``None`` rather than a fabricated zero.
    """
    eligible = _eligible_frame(eligible_dates)
    trade_frame = _frame(trades)
    if trade_frame.empty:
        trade_frame = trade_frame.assign(_date_text=pd.Series(dtype="object"))
    else:
        trade_frame["_date_text"] = _session_dates(trade_frame).to_numpy()
        outside = set(trade_frame["_date_text"]) - set(eligible["date_text"])
        if outside:
            raise ValueError(f"Trades fall outside eligible dates: {sorted(outside)[:3]}")
    path_frame = _path_with_dates(path)
    monthly = []
    for label, group in eligible.groupby("month", sort=True):
        monthly.append(_period_row(str(label), set(group["date_text"]), trade_frame, path_frame))
    yearly = []
    for label, group in eligible.groupby("year", sort=True):
        yearly.append(_period_row(str(label), set(group["date_text"]), trade_frame, path_frame))
    return pd.DataFrame(monthly), pd.DataFrame(yearly)


def _records(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    if isinstance(value, pd.DataFrame):
        return clean_json(value.to_dict("records"))
    if isinstance(value, Mapping):
        return [clean_json(value)]
    return clean_json(list(value))


def _display(value: Any) -> str:
    value = clean_json(value)
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, float):
        return f"{value:,.3f}".rstrip("0").rstrip(".")
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def _table(records: Any, preferred: tuple[str, ...] = ()) -> str:
    rows = _records(records)
    if not rows:
        return '<p class="empty">No rows.</p>'
    fields = []
    seen = set()
    for field in preferred:
        if any(field in row for row in rows):
            fields.append(field)
            seen.add(field)
    for row in rows:
        for field in row:
            if field not in seen:
                fields.append(field)
                seen.add(field)
    head = "".join(f"<th>{html.escape(field.replace('_', ' ').title())}</th>" for field in fields)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(_display(row.get(field)))}</td>" for field in fields) + "</tr>" for row in rows)
    return f'<div class="table"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _assessment_text(assessment: Any) -> str:
    if isinstance(assessment, str):
        return assessment
    if assessment is None:
        return "No assessment supplied."
    return json.dumps(clean_json(assessment), ensure_ascii=False, sort_keys=True)


def write_dashboard(
    output: str | Path,
    performance: Any,
    monthly: Any,
    yearly: Any,
    metadata: Mapping[str, Any],
    assessment: Any,
    controls: Any = None,
) -> Path:
    """Write a standalone, offline C01 dashboard and return its path."""
    output = Path(output)
    target = output if output.suffix.lower() == ".html" else output / "dashboard.html"
    target.parent.mkdir(parents=True, exist_ok=True)
    metadata_text = html.escape(json.dumps(clean_json(metadata), indent=2, ensure_ascii=False, allow_nan=False))
    assessment_text = html.escape(_assessment_text(assessment))
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>C01 MGC research cycle</title><style>
:root{{--ink:#172b3a;--muted:#536777;--line:#d7e0e6;--paper:#fff;--bg:#f3f6f8;--accent:#185f92;--warn:#fff4d8}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,"Segoe UI",sans-serif}}
main{{max-width:1500px;margin:auto;padding:28px}}h1{{margin:0 0 8px;font-size:32px}}h2{{margin:28px 0 8px;font-size:19px}}p{{color:var(--muted)}}
.label{{color:var(--accent);font-size:11px;font-weight:700;letter-spacing:.12em;text-transform:uppercase}}.notice{{background:var(--warn);border:1px solid #dbc99a;padding:13px 16px;border-radius:8px}}
.table{{overflow:auto;border:1px solid var(--line);background:var(--paper);border-radius:8px}}table{{border-collapse:collapse;min-width:100%;font-variant-numeric:tabular-nums}}th,td{{padding:8px 10px;border-bottom:1px solid #e8edf0;text-align:right;white-space:nowrap}}th{{background:#eaf0f4;color:#294b63}}th:first-child,td:first-child{{text-align:left}}details{{margin-top:24px;background:white;border:1px solid var(--line);border-radius:8px;padding:12px 16px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}.empty{{padding:12px}}
</style></head><body><main><div class="label">Historical MGC research · C01</div>
<h1>{html.escape(STRATEGY_NAME)}</h1>
<div class="notice"><strong>Retrospective, previously viewed data.</strong> This result is a screening experiment, not an untouched holdout or evidence that a live account cannot fail. All fills and costs are modeled.</div>
<p><strong>Assessment:</strong> {assessment_text}</p>
<p><strong>Two evaluations are kept separate:</strong> fixed-one-contract research measures the signal without account limits; account-constrained results apply the modeled 25K safeguards and may stop early. Do not combine their P&amp;L or trade counts.</p>
<h2>Performance</h2>{_table(performance, ('period','mode','slippage','status','trades','trades_per_eligible_month','net_pnl','reference_pnl_before_costs','total_modeled_costs','win_rate','average_win','average_loss','expectancy_dollars','profit_factor','max_marked_drawdown','net_to_max_drawdown','final_equity','unfinished'))}
<h2>Monthly results, including eligible zero-trade months</h2>{_table(monthly, ('period','eligible_days','trades','net_pnl','total_modeled_costs','win_rate','profit_factor','max_marked_drawdown'))}
<h2>Yearly results</h2>{_table(yearly, ('period','eligible_days','trades','net_pnl','total_modeled_costs','win_rate','profit_factor','max_marked_drawdown'))}
<h2>Matched randomized-entry controls</h2>{_table(controls, ('scope','control','metric','observed','control_median','control_p2_5','control_p95','control_p97_5','observed_percentile_rank','empirical_one_sided_p'))}
<details><summary>Run metadata and assumptions</summary><pre>{metadata_text}</pre></details>
<p>Stops cannot guarantee a loss ceiling through gaps, latency, rejected orders, disconnections, or fills worse than the historical model. No broker orders are represented here.</p>
</main></body></html>"""
    target.write_text(page, encoding="utf-8")
    return target


def _markdown_table(records: Any, preferred: tuple[str, ...] = ()) -> str:
    rows = _records(records)
    if not rows:
        return "_No rows._"
    fields = []
    seen = set()
    for field in preferred:
        if any(field in row for row in rows):
            fields.append(field)
            seen.add(field)
    for row in rows:
        for field in row:
            if field not in seen:
                fields.append(field)
                seen.add(field)
    def cell(value: Any) -> str:
        return _display(value).replace("|", "\\|").replace("\n", " ")
    header = "| " + " | ".join(field.replace("_", " ").title() for field in fields) + " |"
    divider = "| " + " | ".join("---" for _ in fields) + " |"
    body = ["| " + " | ".join(cell(row.get(field)) for field in fields) + " |" for row in rows]
    return "\n".join([header, divider, *body])


def write_results_md(
    output: str | Path,
    performance: Any,
    monthly: Any,
    yearly: Any,
    metadata: Mapping[str, Any],
    assessment: Any,
    controls: Any = None,
) -> Path:
    """Write a plain-language C01 ``RESULTS.md`` summary and return its path."""
    output = Path(output)
    target = output if output.suffix.lower() == ".md" else output / "RESULTS.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    text = f"""# {STRATEGY_NAME}

**Assessment:** {_assessment_text(assessment)}

This is a retrospective screening experiment on previously viewed historical data. It is not an untouched holdout, a live result, or a guarantee that an account will survive.

The fixed-one-contract research result measures the strategy signal across the requested history. The account-constrained result separately applies the modeled 25K safeguards and can stop before the historical period ends. Their results must not be combined.

## Performance

{_markdown_table(performance, ('period','mode','slippage','status','trades','trades_per_eligible_month','net_pnl','reference_pnl_before_costs','commissions','slippage_dollars','total_modeled_costs','win_rate','average_win','average_loss','expectancy_dollars','profit_factor','max_marked_drawdown','net_to_max_drawdown','final_equity','unfinished'))}

## Monthly results

Every eligible calendar month appears, including months with no completed trade.

{_markdown_table(monthly, ('period','eligible_days','trades','net_pnl','total_modeled_costs','win_rate','profit_factor','max_marked_drawdown'))}

## Yearly results

{_markdown_table(yearly, ('period','eligible_days','trades','net_pnl','total_modeled_costs','win_rate','profit_factor','max_marked_drawdown'))}

## Matched randomized-entry controls

{_markdown_table(controls, ('scope','control','metric','observed','control_median','control_p2_5','control_p95','control_p97_5','observed_percentile_rank','empirical_one_sided_p'))}

## Interpretation limits

- All current cached history had already been viewed before this cycle, so passing a frozen screen would only justify future forward observation.
- The before-cost reference P&L adds recorded commission and slippage back to net P&L. It does not claim those costs can be avoided.
- Marked drawdown comes from the supplied modeled path, including open positions when the engine captured them. A blank value means the path was unavailable; it is not zero.
- Historical stops cannot cap real losses through gaps, latency, rejected orders, disconnections, or worse fills.
- This report contains no broker connection or live order authorization.

## Run metadata

```json
{json.dumps(clean_json(metadata), indent=2, ensure_ascii=False, allow_nan=False)}
```
"""
    target.write_text(text, encoding="utf-8")
    return target


# Explicit names are convenient for the cycle runner while the shorter names
# remain pleasant for direct use and tests.
write_cycle01_dashboard = write_dashboard
write_cycle01_results_md = write_results_md

