"""Self-contained, offline performance board for the frozen strategy suite."""
from __future__ import annotations

import csv
from datetime import date, datetime
import html
import json
import math
from pathlib import Path
import re


FIELDS = [
    "experiment_id", "strategy", "name", "version", "timeframe", "mode",
    "slippage", "status", "trades", "net_pnl", "win_rate", "profit_factor",
    "profit_factor_infinite",
    "average_trade", "expectancy_r", "max_marked_drawdown", "worst_day",
    "longest_losing_streak", "exposure_minutes", "commissions",
    "slippage_dollars", "skipped_risk", "rejected_data_signals", "entry_signals",
    "first_trade", "last_trade", "last_processed", "days_processed", "breached",
    "permanent_stop", "stop_time", "final_equity", "account_target_reached",
    "bootstrap_low", "bootstrap_high",
    "risk_profile", "floor_lock_time", "scaled_entries",
]


def _clean(value):
    """Convert standard/numpy/pandas scalar values to strict JSON-compatible data."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    # Pandas NaT also behaves like datetime, so check it before date conversion.
    if type(value).__name__ in ("NAType", "NaTType"):
        return None
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        try:
            return _clean(value.item())
        except (TypeError, ValueError):
            pass
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def _fieldnames(records, preferred=()):
    seen = set()
    names = []
    for key in preferred:
        if key not in seen:
            seen.add(key)
            names.append(key)
    for record in records:
        for key in record:
            if key not in seen:
                seen.add(key)
                names.append(key)
    return names


def _csv(path, records, preferred=()):
    names = _fieldnames(records, preferred)
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=names, extrasaction="raise")
        writer.writeheader()
        for record in records:
            writer.writerow({key: json.dumps(value, ensure_ascii=False, allow_nan=False)
                             if isinstance(value, (dict, list)) else value
                             for key, value in record.items()})


def _flatten_breakdowns(breakdowns):
    records = []
    for experiment, groups in breakdowns.items():
        if isinstance(groups, list):
            groups = {"unspecified": groups}
        for kind, items in groups.items():
            if not isinstance(items, list):
                raise TypeError("Breakdowns must contain lists of records")
            for item in items:
                if not isinstance(item, dict):
                    raise TypeError("Each breakdown row must be a dictionary")
                row = {"experiment_id": experiment, "breakdown_type": kind}
                row.update({key: value for key, value in item.items()
                            if key not in ("experiment_id", "breakdown_type")})
                records.append(row)
    return records


def _profit_factor_display(row):
    if row.get("profit_factor_infinite") is True:
        return "∞"
    value = row.get("profit_factor")
    if value is None:
        return "—"
    return f"{value:.3f}" if isinstance(value, (int, float)) else str(value)


def _profile_note(metadata):
    profile = metadata.get("risk_profile")
    if profile is None:
        profile = metadata.get("risk_policy", {}).get("profile", "conservative")
    if profile == "scale_after_lock":
        text = ("Selected protected risk profile: scale_after_lock. Before the observed EOD loss floor "
                "locks at $25,100, risk fractions are 0.25% of equity / 5% of allowance; after that "
                "actual floor update, they are 0.50% / 10%. The daily $100 stop, $200 buffer, and "
                "20-contract cap remain unchanged. An intraday equity peak does not activate scaling. "
                "Check floor-lock time and after-lock entries; a selected profile may never activate. "
                "Research remains fixed at one contract.")
    elif profile == "higher_start":
        text = ("Selected protected risk profile: higher_start. Risk fractions are 0.50% of equity / "
                "10% of remaining loss allowance from the first entry onward, and do not increase again "
                "after the floor locks. The daily $100 net-loss floor, $200 buffer, and 20-contract cap "
                "remain unchanged. The initial trade budget is $100, subject to all limits and whole-contract "
                "costs; it varies with account state and is not a fixed dollar cap. Research remains fixed "
                "at one contract.")
    elif profile == "conservative":
        text = ("Selected protected risk profile: conservative. Equity / allowance fractions remain "
                "0.25% / 5%, with the existing $100 daily stop, $200 buffer, and 20-contract cap. "
                "Research remains fixed at one contract.")
    else:
        text = (f"Selected protected risk profile: {profile}. Read the complete policy settings and "
                "activation diagnostics in the run metadata. Research remains fixed at one contract.")
    return html.escape(text)


PAGE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MGC strategy research performance board</title>
<style>
:root{color-scheme:light;--ink:#172c3d;--muted:#536b7e;--line:#d8e1e8;--paper:#fff;--bg:#f4f7fa;--blue:#1761a0;--red:#a33c3c}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1600px;margin:auto;padding:28px 24px 48px}header{max-width:1000px}h1{font-size:clamp(25px,3vw,38px);line-height:1.15;margin:0 0 12px;font-weight:700}h2{font-size:18px;margin:24px 0 8px}p{margin:8px 0;color:var(--muted)}
.eyebrow{text-transform:uppercase;font-size:11px;letter-spacing:.14em;font-weight:700;color:var(--blue);margin-bottom:8px}.note{background:#fff8e8;border:1px solid #e2d4ae;border-radius:8px;padding:14px 18px;margin:18px 0;max-width:1200px}.note p{color:#68542e;margin:4px 0}
.toolbar{display:flex;align-items:end;gap:14px;flex-wrap:wrap;margin:22px 0 12px}label{display:flex;flex-direction:column;gap:5px;font-size:12px;font-weight:600;color:var(--muted)}select,input{font:inherit;font-size:14px;min-height:38px;border:1px solid #b8c8d4;border-radius:5px;background:white;padding:6px 10px;color:var(--ink)}.counter{margin-left:auto;color:var(--muted);font-size:13px}
.tablebox{border:1px solid var(--line);border-radius:8px;background:var(--paper);overflow:auto;max-height:75vh;box-shadow:0 3px 12px #1b405309}table{border-collapse:separate;border-spacing:0;font-size:12px;width:max-content;min-width:100%}th,td{border-bottom:1px solid #e6ecf1;padding:10px 12px;text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}th{position:sticky;top:0;background:#eaf0f5;z-index:2;color:#294d68;border-bottom:1px solid #c7d5e1}th button{font:inherit;font-weight:650;cursor:pointer;border:0;padding:0;background:none;color:inherit;white-space:nowrap}th:first-child,td:first-child{text-align:left;position:sticky;left:0;z-index:1;background:#fff;min-width:90px}th:first-child{z-index:3;background:#eaf0f5}td:nth-child(2),th:nth-child(2),td:nth-child(4),th:nth-child(4){text-align:left}tbody tr:nth-child(even) td{background:#f8fafc}tbody tr:hover td{background:#edf4fa}.negative{color:var(--red)}.positive{color:var(--blue)}.empty{padding:24px;color:var(--muted)}
.downloads{display:flex;flex-wrap:wrap;gap:14px;margin:16px 0}a{color:var(--blue);text-decoration:none}a:hover{text-decoration:underline}details{border:1px solid var(--line);border-radius:8px;background:white;padding:12px 16px;margin-top:12px}summary{cursor:pointer;font-weight:600}pre{font:12px/1.5 ui-monospace,Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere;max-height:450px;overflow:auto}.foot{font-size:12px;max-width:1100px;margin-top:20px}noscript p{color:var(--red)}@media(max-width:600px){main{padding:20px 12px}.counter{margin-left:0;width:100%}th,td{padding:9px}}
</style></head><body><main>
<header><div class="eyebrow">MGC strategy experiment · historical research</div>
<h1>Strategy research performance board</h1>
<p>Selected predeclared candidates, existing baselines, and a no-trade reference where supplied. These are experimental mechanical rules. No ranking establishes a profitable or deployable bot.</p></header>
<div class="note">
<p>__PERIOD_NOTE__</p>
<p><strong>Research and protected accounts answer different questions.</strong> Research uses one contract and continues without account limits. Protected accounts use the configured 25K policy and stop at their actual permanent stop or breach; their truncated results may not cover the full evaluation period. Accounts are never silently reset.</p>
<p>__PROFILE_NOTE__</p>
<p><strong>Data exclusions can bias results.</strong> Retrospective coverage qualification is not a live signal. Read the reported exclusions, last processed time, and days processed. Holidays, missing/no-trade minutes, feed latency, and intrabar order remain model limitations.</p>
<p><strong>The final historical year has already been inspected.</strong> Development/validation/holdout labels are descriptive chronological slices, not untouched validation. Selecting the best of twelve or more correlated trials creates selection bias; new paper-trading observations are needed for fresh evidence.</p>
<p><strong>Costs are explicit.</strong> The 0.1-point adverse slippage scenario is the baseline; 0.2 and 0.3 points per side are separate stress diagnostics. Commission and execution assumptions appear in the run metadata. A historical stop cannot guarantee survival through execution failures.</p>
</div>
<div class="toolbar">
<label>Evaluation<select id="mode"><option value="research">One-contract research</option><option value="protected">Protected 25K account</option><option value="all">All evaluations</option></select></label>
<label>Slippage per side<select id="slippage"></select></label>
<label>Find strategy<input id="search" type="search" placeholder="ID or strategy name" autocomplete="off"></label>
<div id="counter" class="counter" aria-live="polite"></div>
</div>
<p style="font-size:12px;margin:0 0 10px">Click a column heading to sort. Scroll horizontally for costs, coverage, account stops, and uncertainty. Empty metrics mean unavailable, rather than zero.</p>
<div class="tablebox"><table id="performance"><thead><tr id="head"></tr></thead><tbody id="body"></tbody></table><div id="empty" class="empty" hidden>No matching experiments.</div></div>
<div class="downloads"><a href="performance.csv">Performance CSV</a><a href="performance.json">Performance JSON</a><a href="experiment_ledger.csv">All-attempt experiment ledger</a><a href="breakdowns.csv">Segment / calendar / direction / session breakdowns</a></div>
<details><summary>Metric definitions and limitations</summary>
<p>Net P/L, average trade, win rate, and profit factor use closed trades after modeled costs. Expectancy in R uses frozen initial price risk; check metadata for exact denominator and treatment of costs. Marked drawdown includes open positions under the recorded conservative OHLC ordering.</p>
<p>Exposure is elapsed minutes in a position. Fee and slippage totals are modeled dollars. Daily results use NY futures-session grouping. A profitable few trades or positive block-bootstrap interval is insufficient evidence after a multi-strategy search. Bootstrap intervals, where supplied, are descriptive uncertainty, not guarantees.</p>
<p>The trade logs and detailed breakdown files are necessary to inspect execution and sparse samples. No-trade reference has zero return and zero exposure; it does not demonstrate an ability to meet a profit target. An inactive protected account may survive while never qualifying another affordable entry.</p>
</details>
<details><summary>Full run metadata, assumptions, and diagnostics</summary><pre>__METADATA__</pre></details>
<p class="foot">Completed bars use theoretical availability timestamps, not measured feed arrival. OHLC bars cannot reveal exact intrabar path; target touches assume fills without queue evidence. Contract rolls and unexplained exposure gaps must be handled explicitly. No broker connection, live trading, additional paid data, automatic resets, parameter optimization, or candidate combinations occur in this report.</p>
<noscript><p>Enable JavaScript to use the local interactive table, or open the performance CSV.</p></noscript>
</main><script>
"use strict";
const rows=__ROWS__;
const columns=[
 ["period","Period"],
 ["strategy","Strategy"],["name","Name"],["timeframe","Signal TF"],["status","Status"],
 ["mode","Mode"],["slippage","Slip / side","points"],["trades","Trades","integer"],
 ["net_pnl","Net P/L","money"],["win_rate","Win %","percent"],["profit_factor","Profit factor","number"],
 ["win_rate_interval","Win 95% Wilson CI"],["wins","Wins","integer"],["losses","Losses","integer"],["breakevens","Breakevens","integer"],
 ["average_win","Avg win","money"],["average_loss","Avg loss","money"],["assessment","Assessment"],
 ["validation_trades","Validation trades","integer"],["validation_net_pnl","Validation net","money"],
 ["average_trade","Avg trade","money"],["expectancy_r","Expectancy R","number"],
 ["max_marked_drawdown","Marked max DD","money"],["worst_day","Worst day","money"],
 ["longest_losing_streak","Losing streak","integer"],["exposure_minutes","Exposure min","integer"],
 ["commissions","Commission","money"],["slippage_dollars","Slip dollars","money"],
 ["skipped_risk","Risk skips","integer"],["rejected_data_signals","Data rejects","integer"],
 ["entry_signals","Signals","integer"],["days_processed","Days processed","integer"],
 ["final_equity","Final equity","money"],["breached","Breached","bool"],
 ["permanent_stop","Permanent stop","bool"],["account_target_reached","Target reached","bool"],
 ["stop_time","Account stop time"],["first_trade","First trade"],["last_trade","Last trade"],
 ["last_processed","Last processed"],["bootstrap_low","Day bootstrap low","money"],
 ["bootstrap_high","Day bootstrap high","money"],["version","Version"],
 ["risk_profile","Risk profile"],["floor_lock_time","Floor lock time"],
 ["scaled_entries","After-lock entries","integer"]
];
let sortKey="strategy",ascending=true;
const mode=document.getElementById("mode"),slippage=document.getElementById("slippage"),search=document.getElementById("search");
const values=[...new Set(rows.map(r=>r.slippage).filter(v=>v!==null&&v!==undefined))].sort((a,b)=>Number(a)-Number(b));
for(const value of values){const option=document.createElement("option");option.value=String(value);option.textContent=String(value)+" points";slippage.appendChild(option);}
const allOption=document.createElement("option");allOption.value="all";allOption.textContent="All cost scenarios";slippage.appendChild(allOption);
slippage.value=values.some(v=>Number(v)===0.1)?String(values.find(v=>Number(v)===0.1)):"all";
const head=document.getElementById("head");
for(const [key,label] of columns){const th=document.createElement("th"),button=document.createElement("button");button.type="button";button.textContent=label;button.addEventListener("click",()=>{ascending=sortKey===key?!ascending:true;sortKey=key;render();});th.appendChild(button);head.appendChild(th);}
const money=new Intl.NumberFormat("en-US",{style:"currency",currency:"USD",minimumFractionDigits:2,maximumFractionDigits:2});
function format(value,type){if(value===null||value===undefined||value==="")return "—";if(type==="bool")return value?"Yes":"No";if(type==="money"&&typeof value==="number")return money.format(value);if(type==="percent"&&typeof value==="number")return value.toFixed(2)+"%";if(type==="points"&&typeof value==="number")return value.toFixed(1);if(type==="integer"&&typeof value==="number")return value.toLocaleString("en-US",{maximumFractionDigits:0});if(type==="number"&&typeof value==="number")return value.toFixed(3);return String(value);}
function render(){const term=search.value.trim().toLowerCase();let selected=rows.filter(r=>(mode.value==="all"||r.mode===mode.value)&&(slippage.value==="all"||String(r.slippage)===slippage.value)&&(!term||(String(r.strategy)+" "+String(r.name)+" "+String(r.period||"")).toLowerCase().includes(term)));
 selected=selected.slice().sort((a,b)=>{let x=a[sortKey],y=b[sortKey];if(x===null||x===undefined)return y===null||y===undefined?0:1;if(y===null||y===undefined)return -1;let cmp=typeof x==="number"&&typeof y==="number"?x-y:String(x).localeCompare(String(y),"en",{numeric:true});return ascending?cmp:-cmp;});
 const body=document.getElementById("body");body.replaceChildren();for(const row of selected){const tr=document.createElement("tr");for(const [key,label,type]of columns){const td=document.createElement("td");td.textContent=key==="profit_factor"?row.profit_factor_display:format(row[key],type);if(key==="net_pnl"&&typeof row[key]==="number")td.className=row[key]<0?"negative":row[key]>0?"positive":"";tr.appendChild(td);}body.appendChild(tr);}
 document.getElementById("counter").textContent=selected.length+" of "+rows.length+" experiments shown";document.getElementById("empty").hidden=selected.length>0;
 for(let i=0;i<columns.length;i++){const key=columns[i][0];head.children[i].setAttribute("aria-sort",key===sortKey?(ascending?"ascending":"descending"):"none");}
}
mode.addEventListener("change",render);slippage.addEventListener("change",render);search.addEventListener("input",render);render();
</script></body></html>'''


def write_report(output: Path, rows: list[dict], breakdowns: dict, metadata: dict):
    """Write a local interactive report and machine-readable all-attempt exports."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    clean_rows, clean_breakdowns, clean_metadata = map(_clean, (rows, breakdowns, metadata))
    files = {name: output / filename for name, filename in (
        ("performance_csv", "performance.csv"),
        ("performance_json", "performance.json"),
        ("experiment_ledger", "experiment_ledger.csv"),
        ("breakdowns_csv", "breakdowns.csv"),
        ("dashboard", "dashboard.html"),
    )}
    _csv(files["performance_csv"], clean_rows, FIELDS)
    _csv(files["experiment_ledger"], clean_rows, FIELDS)
    _csv(files["breakdowns_csv"], _flatten_breakdowns(clean_breakdowns),
         ("experiment_id", "breakdown_type"))
    payload = dict(metadata=clean_metadata, experiments=clean_rows,
                   breakdowns=clean_breakdowns)
    files["performance_json"].write_text(json.dumps(payload, indent=2,
        ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    # Escaping '<' prevents a string containing </script> from ending the script.
    dashboard_rows = [dict(row, profit_factor_display=_profit_factor_display(row)) for row in clean_rows]
    embedded = json.dumps(dashboard_rows, ensure_ascii=False, allow_nan=False)
    embedded = embedded.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    embedded = embedded.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    metadata_text = html.escape(json.dumps(clean_metadata, indent=2,
        ensure_ascii=False, allow_nan=False))
    period = clean_metadata.get("evaluation_period")
    period_note = (f"Execution period: {period['start_inclusive']} inclusive to {period['end_exclusive']} exclusive (UTC). "
                   "One fresh $25,000 account starts at the selected period; earlier cached bars only warm indicators. "
                   "No account resets occur within the run.") if period else "Execution period and account assumptions are recorded in run metadata."
    replacements = {"__METADATA__": metadata_text, "__ROWS__": embedded,
                    "__PERIOD_NOTE__": html.escape(period_note),
                    "__PROFILE_NOTE__": _profile_note(clean_metadata)}
    page = re.sub(r"__METADATA__|__ROWS__|__PROFILE_NOTE__|__PERIOD_NOTE__", lambda match: replacements[match.group()], PAGE)
    files["dashboard"].write_text(page, encoding="utf-8")
    return files
