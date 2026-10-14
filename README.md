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
