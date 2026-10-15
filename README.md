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

## Multi-timeframe data preparation

See MTF_DATA_PLAN.md for native purchase planning, cache reuse, UTC vs New York
session boundaries, contract and quality flags, and earliest-completion timestamps.
Run `python plan_mgc_timeframes.py` for metadata-only estimates. Explicit approval
is required before any new candle downloads. This stage changes no trading logic.

## Authorized reduced timeframe preparation

User selected 5m, 15m, 30m, 1h, 4h, daily, monthly and yearly; no 1s.
New native purchases authorized: ohlcv-1h and ohlcv-1d, combined estimated cap $0.35.
Cached ohlcv-1m is reused. Run:

```powershell
.\.venv\Scripts\python.exe -B -m unittest test_prepare_mgc_timeframes -v
.\.venv\Scripts\python.exe prepare_mgc_timeframes.py --download-approved
```

prepare_mgc_timeframes.py rechecks prices before either purchase, preserves DBN
files and request/hash manifests, and refuses incomplete-download state to avoid
blind repeat billing. Reuse completed raw downloads on retry. Cache directory:
data/databento/MGC_mtf_20211014_20261014/. Each prepared-* folder contains timeframe
CSVs, per-file manifests, inventory.csv and audit.json plus native gap/transition
lists and native-hour/day vs minute cross-schema difference files.

Sources: 5m/15m/30m from minutes; 1h native; 4h from native hours on UTC 4-hour grid;
daily_utc_native native; daily_session from minutes on 18:00 New York boundaries;
monthly_session/yearly_session from session daily on session-date calendar periods.
UTC daily and session daily remain separate. All aggregation uses first/max/min/
last/sum and retains all source contract IDs. Mixed-contract bars are flagged and
must not be used for ordinary returns without a roll policy. No prices are filled.
Unobserved grid slots include closures and possible no-trade intervals: they are
not automatically confirmed missing data. Calendar completeness and trade-level
verification remain unresolved; provider quality flags are dataset-wide.

available_at equals theoretical bar_end, not observed publication arrival. It is
an earliest completion bound; a future backtest must model latency/revisions.
Partial initial/final calendar periods stay flagged, and availability never gets
moved earlier to the request end. New York boundaries use calendar wall times and
IANA DST conversion. Final partial yearly/monthly bars are not completed bars.
This pipeline does not alter strategies/risk or call broker/order endpoints.


## Multi-timeframe ICT v3 experiment

See MTF_ICT_STRATEGY.md for the frozen first-test rules. Completed daily/4h bias,
1h liquidity, 15m structure and 5m FVG feed 1m confirmation and next-open execution.
Use the same approved protective RiskPolicy, London/NY windows and 2R target.

```powershell
.\.venv\Scripts\python.exe -B backtest_mtf_ict.py --output outputs/ict-mtf-first-test
```

Use a new output folder for every run. Optional --data and --prepared paths must
match the context source hashes; alternate unmatched execution data is refused.
No data requests occur. The strict unfiltered run is reported separately from
retrospective complete-window comparisons. This is reused history, not a fresh
holdout. No parameter optimization is performed by the command.

## Frozen twelve-strategy research suite

See STRATEGY_SUITE.md for the supplied S01-S12 recipes and SUITE_IMPLEMENTATION.md
for the execution, data eligibility, normalized references and report definitions.
This suite requires numpy and pandas in addition to tzdata. It reads existing
caches only, preserves the existing engines and risk settings, and places no orders.

```powershell
.\.venv\Scripts\python.exe -m pip install numpy pandas tzdata
.\.venv\Scripts\python.exe -B -m unittest -q
.\.venv\Scripts\python.exe -B run_strategy_suite.py --output outputs/suite-new-run
```

The default comparison runs all twelve independently, normalized SMA/ICT signal
references, and no trade. It reports one-contract research separately from the
protected continuous account, plus 0.1/0.2/0.3-point slippage scenarios. Optional
`--strategies S01 S03 S04 S07` selects recipes. Use a new output folder each time.
The offline dashboard links to all-attempt ledger, coverage, strict raw-data
audits, trades and segment/year/month/direction/session tables. Complete-morning
selection is retrospective and can bias results; the previously viewed final
year is not an untouched holdout. No parameter tuning or combinations are made
by the initial runner.

## Optional scaling after the modeled drawdown floor locks

See POST_LOCK_SCALING.md. The conservative default remains available. The optional
scale_after_lock profile keeps 0.25% equity / 5% remaining loss allowance before
the actual loss floor reaches its $25,100 cap. Only then it uses 0.5% / 10%.
The $100 daily stop, $200 buffer, integer sizing and 20-contract cap still apply.
The trigger uses the observed session-end floor update, not an intraday equity high.

```powershell
.\.venv\Scripts\python.exe -B run_strategy_suite.py --strategies S08 --risk-profile scale_after_lock --output outputs/s08-scaled-new
```

The research simulation continues to use one contract; the selected profile applies
to protected simulations and is recorded in the report. Phase and floor snapshots
are logged on trades, and diagnostics show when the floor locked and how many
entries used the higher percentages. S08's prior protected history never reached
the lock, so post-lock-only scaling is expected to leave that history unchanged.

## S08 with completed hourly trend alignment

See S08_HOURLY_TREND.md for the one additional hypothesis S08_H1. It retains S08's
15m squeeze, one-ATR stop, 2R target, 180m hold and entry caps, and filters entries
using the latest eligible same-contract completed hour: close above rising EMA50
for longs, below falling EMA50 for shorts, slope over five completed hours.
Hour age must be less than 60 minutes; an invalid latest hour blocks entries.

```powershell
.\.venv\Scripts\python.exe -B run_strategy_suite.py --strategies S08 S08_H1 --risk-profile scale_after_lock --output outputs/s08-hourly-new
```

The original S08 remains selectable. The default twelve-candidate suite does not
automatically include this variant. Both strategies use the same coverage, costs
and selected risk profile. Accepted hourly context and all parent filter decisions
are exported under signals/ for timing audits. This is an additional experiment
on previously viewed history; its result requires fresh validation.

## Additional standalone S08 experiments

See S08_RESEARCH_VARIANTS.md. S08_R15 changes only the profit target from 2R to
1.5R. S08_BODY keeps 2R and requires the completed 15m breakout candle's body in
the trade direction to be at least 50% of its high-low range. Both retain original
stops, holds, caps, coverage, costs and selected account controls. They are tested
separately, with original S08 and the rejected hourly variant retained as controls.

```powershell
.\.venv\Scripts\python.exe -B run_strategy_suite.py --strategies S08 S08_H1 S08_R15 S08_BODY --risk-profile scale_after_lock --output outputs/s08-next-batch
```

Variants must be explicitly selected; the default original suite is preserved.
All source prices, accepted/rejected intents, configurations and failed/loss-making
results remain in the ledger. Previously viewed history is research, not a new
holdout. Win-rate gains must be evaluated alongside net payoff, drawdown and costs.

## Testing a selected recent period

The suite accepts `--start YYYY-MM-DD` (inclusive) and `--end YYYY-MM-DD`
(exclusive), both UTC dates within the cached calendar days. Omitting them keeps
the original full-cache run. For original S08 on 2025 through the latest cached
2026 data:

```powershell
.\.venv\Scripts\python.exe -B run_strategy_suite.py --strategies S08 --risk-profile scale_after_lock --start 2025-01-01 --end 2026-10-14 --output outputs/s08-recent-new
```

All verified earlier bars remain available for causal indicator warmup. Execution
minutes, entry intents, mean exits and coverage windows are restricted to the
selected period. Every scenario starts one fresh $25,000 account with its initial
$24,000 floor; it carries no earlier trades, fees or risk state and never resets
within the run. This differs from filtering trades out of a five-year continuous
protected account. A position still open at the requested end remains a failed
data run rather than receiving an invented liquidation. Requested/observed bounds,
warmup counts and fresh-account assumptions are exported in report metadata.
Previously inspected recent history is still descriptive research, not a fresh
holdout. Cached coverage currently ends at 2026-10-14 exclusive.

## Optional higher risk budget from the start

`--risk-profile higher_start` is a separate account experiment using 0.5% of
equity or 10% of remaining loss allowance, whichever is smaller, from the first
entry. The same fractions apply after the floor locks; there is no second
increase. The original `conservative` default and `scale_after_lock` remain
available with their original limits.

The $100 daily net-loss floor, $200 account buffer, 20-contract cap, modeled
costs and whole-contract affordability checks still bind. The initial budget is
$100, but losses shrink it and same-session gains can increase remaining daily
room. It is not a fixed $100 per-trade cap. Unaffordable trades are still skipped;
a higher budget does not guarantee fills, profit or account survival. Original
S08 stops, targets, entry hours, maximum hold and entry caps are unchanged.

```powershell
.\.venv\Scripts\python.exe -B run_strategy_suite.py --strategies S08 --risk-profile higher_start --start 2025-01-01 --end 2026-10-14 --output outputs/s08-higher-risk-new
```

Reports record the selected profile and actual equity/allowance fractions,
loss floor, planned stop loss and budget at each protected entry. Research
continues to use exactly one contract and ignores account limits.

## Higher-hit-rate reversal research R13–R20

See REVERSAL_SUITE.md for the supplied fixed hypotheses and
REVERSAL_IMPLEMENTATION.md for timing interpretations, provenance and limitations.
These remain separate from all original S01–S12 recipes and S08 variants.

```powershell
.\.venv\Scripts\python.exe -B run_reversal_suite.py --strategies R13 R14 R16 R17 --risk-profile higher_start --output outputs/reversal-stage1-new
.\.venv\Scripts\python.exe -B run_reversal_suite.py --risk-profile higher_start --output outputs/reversal-all-new
```

The runner reports full cached history and a separate fresh-account 2025–2026
period, one-contract research versus protected accounts, strict raw-data failures,
cost stress, net win/loss/breakeven counts, Wilson and session-bootstrap intervals,
and the predefined reused validation screen. Every candidate uses the supplied 1R
target, with unchanged S08 retained as a labeled 2R control. No target optimization
or filter combinations occur. R20 requires the verified public BLS calendar and
checksum manifest under data/reference/; unavailable calendars cause NOT RUN.
Its event slippage stresses are 0.3/0.6 points per side versus the 0.1 baseline.
Use a new output folder each time. All runs read existing candles and place no orders.
