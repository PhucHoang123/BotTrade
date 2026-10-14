# Trading Bot

Historical MGC strategy research in Python. No broker connection or live orders.
Backtests do not establish profitability or certify prop-firm compliance.

## Setup and tests

Run from this directory with Python 3.13:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install tzdata
.\.venv\Scripts\python.exe -B -m unittest -v
```

Timezone-aware inputs require America/New_York data; tzdata supplies this on
Windows. Other reporting dependencies are standard-library modules. If sandbox
temp permissions fail, set TEMP and TMP to a writable directory before tests.

## Files

| File | Purpose |
|---|---|
| account_backtest.py | Next-open execution, dollar accounting, session exits and loss-limit stops |
| strategies.py | Close-time BUY/EXIT signals; currently long-only SMA |
| risk.py | New York futures-session date helper |
| report.py | Individual HTML/CSV/JSON reports |
| compare.py | SMA-window comparisons using cached data |
| download_data.py | Estimate-first Databento importer |
| main.py | Original learning example with separate point-based accounting |
| test_*.py | Unit and regression tests |
| data/sample_prices.csv | Invented sample and test fixture |

Use report.py or compare.py for account research. main.py preserves the original
lesson and does not enforce account risk controls.

## Reports and comparisons

```powershell
.\.venv\Scripts\python.exe report.py --window 3 --quantity 1 --commission 1 --slippage 0.1
.\.venv\Scripts\python.exe compare.py --data data/databento/MGCZ6_2026-10-05_2026-10-06_1m.csv --windows 3 5 10 20 --data-label "Cached Databento MGCZ6 one-minute bars"
```

For reports, add --data PATH and --data-label to use another CSV. The default
sample is invented. Inputs require strictly increasing ISO bar-open timestamps
and finite positive open/high/low/close with valid candle ranges. Use consistently
naive New York times or consistently timezone-aware timestamps, never mixed.

Unique outputs/run-... folders contain report.html, result.json, trades.csv,
equity.csv, daily.csv and risk.csv. Comparison folders contain HTML, CSV and JSON.
Neither command calls a data API.

MGC accounting uses $10 per price point per contract. Commission is assumed USD
per contract per side; slippage is points per side. Fees are charged on entry
and exit. Open marks exclude future exit costs. Net P/L, win rate, average trade
and profit factor use completed trades after costs. Profit factor is winning net
dollars / absolute losing net dollars; inf means wins without losses, N/A means
neither. Breached runs stop early: compare candles_processed and last_processed.

## Account model and limitations

Starting balance is $25,000, with a $24,000 loss threshold. On observing a new
session, the threshold trails the highest prior-session cash balance minus
$1,000, capped at $25,100. Touching the threshold stops the simulation permanently;
liquidation at the observed price minus slippage and exit fees can finish below it.

Signals form at close and fill at the next observed open. New York cutoff is
16:45, reopening at 18:00; weekends are blocked. Exposure crossing a missing
cutoff bar or session boundary is rejected. Pending signals and indicator state
reset across an unobserved cutoff when flat, or at a new session.

- Candle-low liquidation and high-before-low drawdown are conservative OHLC assumptions.
- General missing bars can conceal risk; use complete one-minute sessions.
- Holidays, early closes, daily loss limits and payouts are not enforced.
- A protective kill switch before account breach is not implemented.
- Final incomplete-session EOD is not finalized without a subsequent session.
- Closed-trade charts omit intrabar swings; daily P/L groups by CSV exit date.
- Commission is an assumption, not a verified broker fee.
- No strategy is validated; one-day parameter comparisons are exploratory.

## Databento historical data

```powershell
.\.venv\Scripts\python.exe -m pip install databento==0.87.0
.\.venv\Scripts\python.exe download_data.py --symbol MGCZ6 --start 2026-10-05 --end 2026-10-06
```

Set DATABENTO_API_KEY privately in the process environment. This command obtains
an estimate only. Review the estimate and authorize paid data before adding
--download --max-cost 1. Local cost checks are not provider billing guarantees.
Requests are limited to seven days and one expiration; confirm availability.

CSV and source metadata go under data/databento/. Existing filenames are refused.
Timestamps are UTC bar opens; missing minutes are not filled. Multiple expirations
require an explicit contract-roll policy. Cached data, generated reports, virtual
environments, bytecode and local secrets are ignored by Git. Never commit keys.


## ICT-inspired research v1

See ICT_STRATEGY.md for exact mechanical rules and modeling assumptions.

```powershell
.\.venv\Scripts\python.exe report.py --strategy ict --data data/databento/MGCZ6_2026-10-05_2026-10-06_1m.csv --data-label "One-day debugging run"
.\.venv\Scripts\python.exe estimate_history.py --start 2021-10-14 --end 2026-10-14
```

estimate_history.py makes metadata-only availability/cost requests, never a candle
download. A privately configured DATABENTO_API_KEY is required. Review the real
estimate and authorize payment before any separate download work. The old
single-expiration downloader does not implement multi-year continuous importing.
The ICT model uses ict_backtest.py; the existing SMA execution path is preserved.

## Five-year cached-data audit

Five-year MGC.v.0 candles are cached in data/databento/MGC_v_0_20211014_20261014/candles.csv with UTC bar-open timestamps and instrument IDs. Run `python audit_history.py --fetch-quality` in the project virtual environment. This scans CSV structure, OHLCV, chronological ordering, minute alignment, rolls, and London/NY window gaps. Optional API use is metadata only: dataset quality conditions are saved, not candle data. Provider flags apply to the entire GLBX dataset and do not prove individual MGC bars are wrong. No dates are silently deleted or filled. An exchange calendar/no-trade audit remains necessary.

Both ICT and SMA now cancel pending signals and reset history across missing minutes or changed contract IDs when flat. Both reject discontinuities while exposed instead of inventing fills. A five-year run can therefore halt with an actionable data error; do not bypass it by forward filling prices. Account simulations stop permanently on breach and do not measure subsequent years unless explicitly designed as separate research trials.


## Coverage-qualified ICT history research

```powershell
.\.venv\Scripts\python.exe -B research_ict_history.py --output outputs/ict-history-research
```

Use a new output folder for each run. The runner audits cached CSV structure,
attempts the unfiltered strict account run, and lists all excluded trading windows.
Its separate research curve requires complete 20-minute warmup, window and exit
bar coverage with a single contract ID, and explicitly disables account stopping.
The account simulation uses the same eligible subset and stops on breach. This
retrospective coverage filter can bias results and is not a live trading rule.
Outputs include HTML, summary JSON, trades, annual/monthly/session/direction tables,
coverage.csv and excluded_windows.csv. No data API requests are made.


## Protected ICT with dynamic sizing

```powershell
.\.venv\Scripts\python.exe -B report.py --strategy ict_protected --data PATH --equity-risk-percent 0.25 --allowance-risk-percent 5 --daily-loss 100 --account-buffer 200 --max-contracts 20
.\.venv\Scripts\python.exe -B compare_ict_risk.py --output outputs/ict-protected-comparison
```

ict_protected allows unlimited fresh setups while flat, with one position at a time.
It sizes integer MGC contracts using the smaller of 0.25% current equity, 5% remaining
loss allowance, remaining daily budget, and room above the account safety buffer.
Planned stop loss includes both commissions and assumed slippage. Skip when one
contract cannot fit; never force a minimum position. Position cap is 20.

The $100 bot daily stop resets at the next futures session (18:00 New York), while
the protective account stop with $200 remaining allowance permanently disables
trading. These are bot policies, not verified Lucid DLL rules. Stops can overshoot
on gaps or execution failure; this is not a never-blow guarantee. Daily and buffer
stops use modeled liquidation equity including assumed exit costs.

The comparison uses the same retrospective complete-window subset as earlier
research. It applies account risk limits to both models and does not reset accounts.
Actual trade sizes, planned risk, skipped entries, protective events and last trade
are exported. Survival may mean no affordable entries remain, not profitability.
The original ict strategy remains available with one contract and one entry/window.
