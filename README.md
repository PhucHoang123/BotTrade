# Trading Bot

Research and backtesting tools for MNQ and MGC futures, including session-based strategy experiments, evaluation-account risk models, a paper-trading kernel, and NinjaTrader adapters. Historical results are simulations and do not establish future performance or provider qualification.

The `experiments/` directory contains MNQ strategy studies and tests. `research/` contains experiment specifications and a research log. `paper_trading/` contains the isolated replay kernel. `ninjatrader/` contains adapter source and setup documentation. `discord_reporter.py` provides local status reporting. Historical market data, generated outputs, credentials, and local account state are excluded from Git.

The current Eval 003 EQ25_1 deployment and its latest research are maintained separately in the local NinjaTrader and Trading bot research directories. They are not included in this repository snapshot.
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

## MNQ multi-timeframe data

The MNQ cache mirrors the MGC research inputs for `MNQ.v.0` over
`[2021-10-14, 2026-10-14)` UTC. Native Databento `ohlcv-1m`, `ohlcv-1h` and
`ohlcv-1d` files are preserved with contract IDs. Prepared outputs contain 5m,
15m, 30m, native 1h, derived 4h, native UTC daily, New York session daily,
monthly-session and yearly-session candles. No prices are adjusted or gap-filled.

```powershell
.\.venv\Scripts\python.exe -B -m unittest -v test_prepare_mnq_timeframes test_prepare_mgc_timeframes
.\.venv\Scripts\python.exe -B prepare_mnq_timeframes.py
.\.venv\Scripts\python.exe -B audit_mnq_timeframes.py data\databento\MNQ_mtf_20211014_20261014\prepared-20261020T210458983098Z
```

The completed cache has 1,770,276 one-minute rows, 29,515 native hourly rows and
1,557 native daily rows across 21 mapped contracts. The first daily provider
stream stopped after December 18, 2022; the preserved raw file was joined with a
separately requested non-overlapping remainder beginning December 19. The
conservative worst-case estimate, counting the interrupted full-daily quote plus
the recovery quote, was $6.782589 before credits under the authorized $6.79 cap.

The independent audit passes 65 checks covering hashes, row counts, ordering,
OHLC validity, requests, recovery boundaries, source provenance and cost cap.
Native hourly and daily values have zero differences from matching minute-derived
UTC periods. Dataset-level reduced-quality dates and all unobserved intervals are
flagged rather than removed. Mixed-contract session/month/year bars require roll
review before strategies use them.

## MNQ New York scalp transfer test

`experiments/run_mnq_scalp_walkforward.py` transfers the causal trend-pullback,
prior-day/week sweep-reclaim and compression-breakout families to MNQ. Entries
are restricted to 07:00-13:59 America/New_York. The engine uses one MNQ contract,
$2 per point, a 0.25-point tick, $0.50 commission per side and one tick of adverse
slippage per side. The latest 30-minute exit is 14:29 ET, before Lucid's 16:45 ET
cutoff. Independent opportunities can overlap, so this is an edge study rather
than a combined account simulation.

```powershell
.\.venv\Scripts\python.exe -B -m unittest -v experiments.test_mnq_scalp_walkforward experiments.test_scalp_opportunity_study
.\.venv\Scripts\python.exe -B experiments\run_mnq_scalp_walkforward.py --output outputs\mnq-scalp-walkforward-new
.\.venv\Scripts\python.exe -B experiments\audit_mnq_scalp_output.py outputs\mnq-scalp-walkforward-new
```

The run generated 23,822 New York opportunities over 1,230 entry dates. Rules
were chosen using 2022-2024 only, frozen for 2025 validation, and then viewed once
on 2026. No family passed validation. Trend pullback lost $5,937/PF 0.844 over
1,588 validation outcomes; short level sweeps lost $454/PF 0.829 over 151; and
compression breakout lost $660/PF 0.815 over 229. The frozen short level-sweep
rule made $534.50/PF 1.299 over 98 final-test outcomes in 2026, but its negative
2025 result prevents treating that isolated year as a validated edge. The output
audit passes all 12 checks. No account safeguards, sizing or trailing rules should
be fitted to these entries yet.

## MNQ causal strategy router

`experiments/run_mnq_strategy_router.py` converts the overlapping MNQ event study
into one chronological one-contract stream. Compression breakout was removed
after its negative discovery, 2025 and 2026 results. The active router retains
only level sweep and trend pullback, gives sweep priority when both signal at the
same time, and keeps only one position open. It uses cached outputs only and
applies no account safeguard, scaling or trailing rule.

```powershell
.\.venv\Scripts\python.exe -B -m unittest -v experiments.test_mnq_strategy_router
.\.venv\Scripts\python.exe -B -m experiments.run_mnq_strategy_router --output outputs\mnq-strategy-router-new
.\.venv\Scripts\python.exe -B -m experiments.audit_mnq_strategy_router outputs\mnq-strategy-router-new
```

The active two-family run is reported in
`outputs/mnq-strategy-router-two-family-20261020-02`; its enhancement comparison is
in `outputs/mnq-two-strategy-enhancement-20261020-01`. Removing compression changed
the already-viewed 2026 result from +$193/PF 1.006 to +$1,222.50/PF 1.041 over
1,130 trades, but 2025 remained -$6,420.50/PF 0.827. It therefore still fails the
research gate.

`experiments/run_mnq_two_strategy_enhancement.py` tests a predeclared small set of
volume, trend-strength, volatility, direction, timing, first-sweep and level-type
contexts. It selects using 2022-2024 only, then reports 2025 and 2026 without
changing the selected rules.

```powershell
.\.venv\Scripts\python.exe -B -m unittest -v experiments.test_mnq_two_strategy_enhancement
.\.venv\Scripts\python.exe -B -m experiments.run_mnq_two_strategy_enhancement --output outputs\mnq-two-strategy-enhancement-new
.\.venv\Scripts\python.exe -B -m experiments.audit_mnq_two_strategy_enhancement outputs\mnq-two-strategy-enhancement-new
```

The selected trend rule still failed discovery and lost in both later periods.
The selected prior-day short sweep passed its weak discovery check but lost in
2025. The enhanced combined router lost $6,190 in 2025 and $45.50 in 2026, so
those fitted rules are research artifacts and are not the active router defaults.
The audit passes all 13 checks. Closed-trade drawdown excludes unrealized
intratrade loss.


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

## Staggered evaluation-account experiment

`run_eval_accounts.py` selects R19, R15, R17 and R14 from the latest reversal
ranking by recent fixed-one-contract win rate. It runs 100 distinct, evenly
spaced historical starts in each of 2025 and 2026. Each fresh $25,000 account is
followed for 60 eligible sessions within its civil year. These windows overlap,
so the counts measure sensitivity to account start date; they are not 100
independent trials or an estimated probability of passing an evaluation.

The separately labeled loosened profile risks at most the smaller of 1% of
equity or the remaining $300 daily loss room, removes the shrinking allowance
sizing cap and $200 reserve, and caps size at five MGC contracts. The hard loss
floor, end-of-session trailing rule, final $25,100 floor cap, costs, stop logic
and one-position limit are unchanged. R17 and R19 may emit additional fresh
events; the original strategy builders remain unchanged by default.

```powershell
.\.venv\Scripts\python.exe -B run_eval_accounts.py `
  --ranking-board <existing-reversal-report-folder> `
  --output <new-output-folder>
```

The report separates strict hard-floor breaches, protective account halts,
modeled $26,250 closed-equity targets and unfinished accounts. A target is a
research marker, not a verified prop-firm pass. The runner also includes the old
safeguards as a control and a 0.3-point-per-side slippage stress. It uses cached
data only and never submits an order.

## Realized-profit scaling experiment

`run_buffer_scaling.py` selects the two zero-failure candidates with the lowest
worst marked drawdown from an existing evaluation-account report. The frozen
experiment selects R17 and R15, then compares identical signals and start
windows under flat loosened sizing, realized-profit scaling and a higher-cost
scaling stress.

The scaling tier is fixed from closed cash at the start of each futures session.
Same-session and unrealized gains cannot activate a higher tier, and a lower
session-start balance de-scales on the following session. Within the active
tier, current closed cash and remaining daily room still determine size. The
four tiers are:

| Session-start gain | Equity cap | Remaining allowance cap | Daily net-loss limit | Contract cap |
|---:|---:|---:|---:|---:|
| Below $250 | 1.00% | Disabled | $300 | 5 |
| At least $250 | 1.25% | 30% | $350 | 6 |
| At least $500 | 1.50% | 35% | $400 | 7 |
| At least $1,000 | 2.00% | 40% | $500 | 8 |

The below-$250 tier exactly matches the flat loosened control. Allowance sizing
caps begin only when a gain tier activates. Before the trailing floor reaches
its fixed $25,100 cap, closed profit is not a durable extra drawdown cushion
because the floor can trail that profit. This is therefore a joint tiered-risk
experiment, not a guarantee that the account has become safe enough to increase
size. The original strategy and risk-policy defaults remain unchanged.

```powershell
.\.venv\Scripts\python.exe -B run_buffer_scaling.py `
  --prior-evals <existing-100-start-report-folder> `
  --output <new-output-folder>
```

## Frozen 2026 five-regime shared-account experiment

`PORTFOLIO_2026_REGIME5_V1` routes five existing causal setups through one MGC
position and one account: S01 New York opening expansion, S04 hourly-trend
pullback, S08 volatility compression/expansion, R13 failed New York opening
breakout, and R17 low-efficiency range-edge rejection. Each setup is its own
market-condition gate. Same-minute opposite signals are all rejected; same-side
collisions select the lowest baseline cost-inclusive one-contract loss, with a
strategy-ID tie-break. The shared account allows at most three fills per New
York session and never queues a signal that arrived while another trade was open.

The tiered account policy sizes whole MGC contracts from closed equity minus the
active end-of-day trailing floor:

| Cushion and floor state | Planned-loss cap | Equity / cushion fraction |
|---|---:|---:|
| Below $400 | No entry | 0% / 0% |
| $400 to below $600 | $20 | 0.25% / 5% |
| $600 to below $800 | $30 | 0.25% / 5% |
| At least $800 before growth activation | $50 | 0.25% / 5% |
| Locked floor and at least $1,500 cushion | $75 | 0.50% / 10% |
| Locked floor and at least $2,000 cushion | $100 | 0.50% / 10% |

The smaller of those limits, remaining $100 session-loss room, and room above
the $200 emergency buffer determines size, with a five-contract maximum. Gaps
and worse fills can still exceed a planned loss; this policy cannot guarantee
that an account will never breach.

The frozen run used full earlier history only for causal warmup and started a
fresh account for `[2026-01-01, 2026-10-14)` UTC. Common coverage accepted 194
of 204 weekdays. All 351 project tests and all 15 qualified scenarios completed
and reconciled. The predeclared screen rejected the portfolio: the combined
one-contract baseline made 510 trades for -$4,094, PF 0.887, and $6,321 maximum
marked drawdown; 0.3-point-per-side stress lost $7,613. The tiered account made
32 trades, skipped 1,114 entries that could not fit one contract, had no hard
breach, and finished at $24,785. It never reached the floor-locked growth tiers
or the descriptive $26,250 closed-equity marker.

The immutable report is outside the repository at
`C:\Users\phucm\Documents\Codex\2026-10-14\im-x20\outputs\mgc-portfolio-2026-regime5-20261018-01`.
The registered runner refuses a second terminal run under the same experiment
ID. Any changed strategy, safeguard, period, or rerun must use a new frozen and
registered experiment rather than overwriting this result. This 2026 period and
the component strategies were already viewed, so the result is construction
evidence, not an untouched validation or live-trading authorization.

## Personal confluence strategy experiment

`experiments/run_personal_confluence_2026.py` contains one mechanical setup built
from the described discretionary process: completed daily trend, active 4-hour
structure that is not opposite, prior daily/weekly/monthly level hit or sweep,
50%-78.6% retracement context, and a 5-minute rejection close. Entries are limited
to London 08:00-10:59 and New York 07:00-13:59 local time. The experiment uses
three MGC contracts, a structural stop, a 3R target, and the breach-only engine
overlay. It includes no news filter or pre-breach account safeguard.

```powershell
.\.venv\Scripts\python.exe -B experiments\run_personal_confluence_2026.py `
  --output <new-output-folder>
.\.venv\Scripts\python.exe -B experiments\audit_personal_confluence_output.py `
  <new-output-folder>
```

The frozen 2026 development run is construction evidence rather than independent
validation. Its 100 sixty-session starts overlap.

## Flexible confluence frequency experiment

`experiments/run_confluence_flexible_2026.py` broadens the personal confluence
playbook with two entry patterns: a key-level reversal and a breakout/retest
continuation. Recognized levels include completed daily/weekly/monthly and 4-hour
boundaries, the completed Asia range, the prior New York range, and the completed
London range. Daily direction and active non-opposing 4-hour structure remain
required; Fibonacci overlap or 5-minute displacement confirms the setup.

Signals request one to five MGC contracts from confluence strength. Actual size is
capped at 1/2/3/4/5 contracts as active account cushion reaches
$0/$250/$500/$750/$1,000. The profile has no daily stop, buffer, affordability
gate, or pre-breach protective halt. Structural stops, 3R targets, one-position
execution, and London/New York entry windows remain.

```powershell
.\.venv\Scripts\python.exe -B experiments\run_confluence_flexible_2026.py `
  --output <new-output-folder>
.\.venv\Scripts\python.exe -B experiments\audit_confluence_flexible_output.py `
  <new-output-folder>
```

The frozen `[2026-01-01, 2026-10-14)` construction run produced 334 executed
one-contract baseline trades, -$3,053 net, PF 0.818, and 23.35% wins. The
flexible continuous account breached after 13 trades. Of 100 overlapping
60-session starts, 4 reached the descriptive $26,250 target and 96 breached.
This period is development evidence rather than independent validation.

## ICT-confirmed confluence experiment

`experiments/run_confluence_ict_2026.py` adds mechanical ICT-style confirmation
to the flexible key-level playbook. Every entry still requires the completed
daily/4-hour context and a level reversal or breakout/retest. It also requires:

- an aligned completed 1-hour EMA20/EMA50 trend with a five-hour EMA50 slope;
- a later rejection of a previously formed 5-minute or 15-minute fair-value gap,
  inverted fair-value gap, or 15-minute order block;
- contract- and data-segment-scoped zones with fixed expiry and no formation-bar
  self-confirmation.

The FVG definition is a three-candle gap of at least 0.1 MGC point. An IFVG is
created only after a source-timeframe close invalidates the original gap, and its
retest must occur later. A 15-minute order block is the opposite candle immediately
before a candle with a body of at least 0.5 ATR that closes through the previous
three-bar structure. Flexible 1-5 contract requests and the existing cushion caps
remain unchanged.

```powershell
.\.venv\Scripts\python.exe -B experiments\run_confluence_ict_2026.py `
  --output <new-output-folder>
.\.venv\Scripts\python.exe -B experiments\audit_confluence_ict_output.py `
  <new-output-folder>
```

The frozen `[2026-01-01, 2026-10-14)` run produced 71 executed one-contract
trades, -$377 net, PF 0.907, and 26.76% wins. The continuous account encountered
eight consecutive losing fills and breached on February 11. Across 100 overlapping
60-session starts, 41 reached the descriptive $26,250 target, 53 breached, and six
were unfinished. The prior flexible version had 23.35% wins, PF 0.818, and 4/100
target observations, so the ICT gate improved selectivity but did not establish a
positive full-sample edge.

Confirmation diagnostics matter: trades with a 5-minute FVG had 33.33% wins and
PF 1.293, while the mechanical order-block subset had 7.14% wins and PF 0.203.
Those are already-viewed development results, not independently validated filters.
The immutable report is outside the repository at
`C:\Users\phucm\Documents\Codex\2026-10-14\im-x20\outputs\mgc-confluence-ict-2026-20261020-01`.


## First-to-last half-hour momentum transfer test

`experiments/run_intraday_momentum_2026.py` implements a mechanical adaptation of
Jin, Kearney, Li, and Yang (2020), *Intraday Time-series Momentum: Evidence from
China* (`https://doi.org/10.1002/fut.22084`). For each requested session, the sign
of the completed first 30-minute return sets the direction of one MGC contract
traded during the final 30 minutes. The experiment applies the rule separately to
London 08:00-11:00 Europe/London and New York 07:00-14:00 America/New_York.

Only complete, eligible 30-minute opening and closing blocks from one contract are
accepted. Direction is known hours before entry, the fill occurs at the final
half-hour open with 0.1-point adverse slippage, and the position exits 30 minutes
later with the same modeled slippage and $1 commission per side. The paper studied
Chinese commodity futures, so this is a transfer test on MGC rather than a
replication of its published result.

```powershell
.\.venv\Scripts\python.exe -B experiments\run_intraday_momentum_2026.py `
  --output <new-output-folder>
.\.venv\Scripts\python.exe -B experiments\audit_intraday_momentum_output.py `
  <new-output-folder>
```

The frozen `[2026-01-01, 2026-10-14)` research path made 384 one-contract trades:
48.18% wins, PF 0.924, -$961 net, and $2,310 maximum marked drawdown. Before
modeled costs it made $575, but $768 of commissions and $768 of slippage reversed
the result. New York finished at -$14 after costs while London lost $947. The one
evaluation account breached on January 30 after 39 trades and finished at $24,103;
the full research path continues after that hypothetical breach solely to provide
the requested month-by-month comparison. The immutable report is outside the
repository at
`C:\Users\phucm\Documents\Codex\2026-10-14\im-x20\outputs\mgc-intraday-momentum-2026-20261020-01`.


## One-minute scalp suite (2026 development test)

Four separate one-minute hypotheses are frozen in `experiments/minute_scalp_strategies_2026.py`: VWAP/EMA trend pullback, flat-regime VWAP exhaustion, 20-minute liquidity sweep/reclaim, and trend/volume momentum breakout. Signals use a completed one-minute bar and the next observed minute open. Tests use one MGC contract, London 08:00-11:00 local time, New York 07:00-14:00 local time, 15-20 minute maximum holds, $1 commission per side, and 0.1 point slippage per side.

```powershell
.\.venv\Scripts\python.exe -B experiments\run_minute_scalp_suite_2026.py --output outputs\mgc-minute-scalps-2026-20261020-03
.\.venv\Scripts\python.exe -B experiments\audit_minute_scalp_output.py outputs\mgc-minute-scalps-2026-20261020-03
```

The final V3 output audit passes 12 checks. None of the four hypotheses produced a positive after-cost edge on January 1 through October 13, 2026. The research curves continue after a hypothetical evaluation-account stop so every month can be compared; each separate evaluation path stops at its pass or breach boundary. No news-day filter is applied. This already-viewed period is development data and cannot validate a strategy.

## Edge-first key-level reaction walk-forward

`experiments/edge_key_sweep_strategy.py` tests the discretionary idea as one
mechanical setup before applying evaluation-account safeguards. It reacts to the
latest completed prior-day, prior-week, or prior-month high/low when the completed
one-hour EMA50 slope agrees. The one-minute trigger must hit or sweep the level,
close back away from it with a rejection wick and displacement, and have at least
the rolling median volume. Entry is at the next minute open. Tests use one MGC
contract, a 45-minute maximum hold, $1 commission per side, and 0.1 point of
slippage per side. There is no account floor, daily stop, pass target, or adaptive
sizing in this experiment.

The rule was revised through V6 using signal counts only; no P/L was calculated
for V1-V5. The frozen V6 rule compares 1.5R, 2R, and 3R targets using annual
walk-forward selection. The 2024 and 2025 folds determine the edge verdict, while
2026 is reported as an already-viewed diagnostic period.

```powershell
.\.venv\Scripts\python.exe -B experiments\run_edge_key_sweep_walkforward.py --output outputs\mgc-edge-key-reaction-wf-20261020-01
.\.venv\Scripts\python.exe -B experiments\audit_edge_key_sweep_output.py outputs\mgc-edge-key-reaction-wf-20261020-01
```

The audit passes 11 checks. The two validation folds produced 32 trades, 34.38%
wins, PF 0.688, -$188 net, and a $194 maximum closed-equity drawdown. The 2024
fold lost $20 and the 2025 fold lost $168. It therefore failed every frozen edge
criterion: at least 50 validation trades, positive results in both years, PF at
least 1.20, and positive combined net P/L. The positive 2026 diagnostic (+$158,
PF 1.929, nine trades) is too small and was excluded from the verdict. The result
is **edge not established**, so account safeguards and position scaling should not
be optimized around this rule.

## Trend-day opening-expansion pullback experiment

`experiments/trend_day_pullback_strategy.py` models the user's large-move style
rather than the earlier short-lived key-level reversal. The latest completed 1h
and 4h trends must agree. London or New York must then break its first 30-minute
range with 5m displacement, after which a completed 5m bar must reject a
38.2%-61.8% retracement of the expansion while holding the broken boundary.
The candidate also freezes a 60-minute directional-efficiency and VWAP-crossing
chop veto. The no-veto version is preserved only as a diagnostic control.

Entries use one MGC contract with $1 commission and 0.1 point slippage per side.
There is no loss floor, daily stop, pass target, or adaptive sizing. Three exits
were frozen before the first P/L calculation: a 30-point target, fixed 3R, and a
causal 5m structure trail that activates after 1R. Positions close by 14:00 New
York time. Every model uses the same retrospective data-quality gate requiring
exact same-contract one-minute observations from 02:00 through 14:00 New York.
That full-window gate prevents inferred fills but is known only retrospectively
and therefore introduces explicit sample-selection bias.

```powershell
.\.venv\Scripts\python.exe -B experiments\run_trend_day_pullback_walkforward.py --output outputs\mgc-trend-day-pullback-wf-20261020-02
.\.venv\Scripts\python.exe -B experiments\audit_trend_day_pullback_output.py outputs\mgc-trend-day-pullback-wf-20261020-02
```

The output audit passes 12 checks. The fixed-3R candidate made 146 full-period
trades, 32.88% wins, PF 1.219, +$1,317 net, and $1,091 maximum EOD drawdown.
The chronological 2024-2025 folds made 86 trades, 32.56% wins, PF 1.319, +$846
net, and $356 maximum EOD drawdown; both years were positive, so the frozen
screen labels this **preliminary edge found**. The already-viewed 2026 fold lost
$31 with PF 0.991 and $1,091 EOD drawdown, so the candidate is not ready for
account safeguards or evaluation trading.

The 30-point target lost $270 over the full period, and only one 2024-2025 trade
reached 30 points of favorable excursion. The result therefore supports the 3R
exit rather than the original belief that most of the edge comes from 30-point
runs. The no-chop-veto 3R control made +$3,083 with PF 1.372, outperforming the
candidate; because that control was viewed only as a diagnostic, it is a future
hypothesis rather than a validated replacement.

## Frequent technical scalper experiment

`experiments/technical_scalper_strategy_2026.py` removes the rare higher-timeframe
checklist. A completed 5-minute EMA20/EMA50 trend supplies direction, while a
completed 1-minute EMA20 pullback, futures-session VWAP alignment, and a
continuation break trigger the next-minute-open entry. The rule can enter
repeatedly with a five-minute same-direction cooldown. It uses a 1.25R target,
12-minute maximum hold, one MGC contract, and no account safeguard or scaling.

```powershell
.\.venv\Scripts\python.exe -B -m unittest -v experiments.test_technical_scalper_strategy_2026
.\.venv\Scripts\python.exe -B experiments\run_technical_scalper_2026.py --output outputs\mgc-frequent-technical-scalper-2026-20261020-01
.\.venv\Scripts\python.exe -B experiments\audit_technical_scalper_output.py outputs\mgc-frequent-technical-scalper-2026-20261020-01
```

The frozen 2026 development run produced 2,342 signals and executed 2,042 trades,
or 10.53 trades per eligible date. Frequency was achieved, but edge was not:
43.19% wins, 0.842 profit factor, -$8,801 after costs, -$4.31 per trade, and
$10,188 maximum EOD drawdown. Before modeled commissions and slippage, the same
trades lost $633 total. This indicates a nearly flat raw trigger whose small
negative expectancy becomes materially worse at scalp frequency. The audited
output passes eight consistency checks. No parameter was revised after viewing
P/L. The retrospective coverage gate can bias the sample, and the repeatedly
viewed 2026 period is development data rather than a holdout.

## Scalp opportunity study

`experiments/scalp_opportunity_study.py` evaluates three common one-minute event
families independently: a 5m-trend/1m-pullback continuation, a prior-day or
prior-week sweep/reclaim, and a 20-minute compression breakout. It labels frozen
1R/1.25R/1.5R/2R exits over 5/10/15/30-minute horizons. The study uses 2022-2024
to choose one exit and no more than one simple context condition per family,
freezes that choice for 2025 validation, and reports already-viewed 2026 only as
a diagnostic. Independent outcomes may overlap; this is not an account backtest.

```powershell
.\.venv\Scripts\python.exe -B -m unittest -v experiments.test_scalp_opportunity_study
.\.venv\Scripts\python.exe -B experiments\run_scalp_opportunity_study.py --output outputs\mgc-scalp-opportunity-study-20261020-01
.\.venv\Scripts\python.exe -B experiments\audit_scalp_opportunity_output.py outputs\mgc-scalp-opportunity-study-20261020-01
```

The run generated 24,033 opportunities and obtained complete 30-minute paths for
23,796. Across 448 discovery configurations meeting the minimum sample rule,
none was profitable after modeled costs. The selected representatives also all
lost in frozen 2025 validation: trend pullback -$1,581/PF 0.893 over 786 events,
level sweep -$1,878/PF 0.550 over 218, and compression breakout -$4,821/PF 0.575
over 886. No family passed the validation gate, so none advances to account
safeguards, scaling, or combined execution. The output audit passes nine checks.

## No-time-limit scalp exits

`experiments/scalp_first_hit_study.py` keeps the same 24,033 frozen opportunities
from the scalp opportunity study but removes every 5/10/15/30-minute deadline.
Each independent position closes only when its initial stop or fixed 1R, 1.25R,
1.5R, or 2R target is observed. An unresolved path is censored rather than
time-exited when the cache reaches a missing minute, ineligible bar, contract
change, or dataset end. This avoids invented fills but creates retrospective
censoring bias.

```powershell
.\.venv\Scripts\python.exe -B -m unittest -v experiments.test_scalp_first_hit_study
.\.venv\Scripts\python.exe -B experiments\run_scalp_first_hit_study.py --output outputs\mgc-scalp-first-hit-study-20261020-01
.\.venv\Scripts\python.exe -B experiments\audit_scalp_first_hit_output.py outputs\mgc-scalp-first-hit-study-20261020-01
```

The run resolved 95,682 of 96,132 opportunity/target paths and censored 450. None
of the 112 discovery configurations meeting the minimum sample and 90% resolution
requirements was profitable after costs. The frozen 2025 representatives all
failed: trend pullback -$483/PF 0.975 over 786 outcomes, level sweep -$1,939/PF
0.546 over 218, and compression breakout -$6,999/PF 0.598 over 1,240. The trend
pullback improved when the clock exit was removed but remained negative; it had a
7-minute median and 146-minute maximum hold in 2025. The output audit passes ten
checks, and no candidate advances to account execution or sizing.

`experiments/analyze_first_hit_excursions.py` separately measures conservative
maximum favorable excursion for the selected first-hit rules. Target outcomes are
capped at their actual target; stop outcomes exclude the stop candle's favorable
extreme because OHLC does not reveal whether that price occurred before the stop.
In 2025, trend pullbacks averaged 0.91R/$37.14 peak unrealized gross P/L, with
66.9% reaching 0.5R and 51.7% reaching 1R. However, 43.4% of eventual trend
losers first reached 0.5R and 17.2% first reached 1R. These reversals motivated a
separate causal trailing-stop test rather than a position-scaling change.

## Causal trailing-stop study

`experiments/scalp_trailing_study.py` keeps one MGC contract and the selected
first-hit entries and targets. It compares the fixed stop with break-even after
0.5R, 0.75R, or 1R and profit locks of 0.25R after 0.75R or 0.5R after 1R. A
trigger observed within a one-minute candle changes the stop on the next candle,
which avoids assuming an unknown intrabar price order. There is no maximum hold.

```powershell
.\.venv\Scripts\python.exe -B -m unittest -v experiments.test_scalp_trailing_study
.\.venv\Scripts\python.exe -B experiments\run_scalp_trailing_study.py --output outputs\mgc-scalp-trailing-study-20261020-01
.\.venv\Scripts\python.exe -B experiments\audit_scalp_trailing_output.py outputs\mgc-scalp-trailing-study-20261020-01
```

The 2022-2024 discovery search selected the fixed stop for all three families,
because every trailing rule produced a worse discovery result. None passed the
frozen 2025 gate. Trend pullback remained the closest to break-even with its
fixed stop: 786 outcomes, 41.6% wins, PF 0.975, and -$483. A 0.25R lock after
0.75R reduced the level-sweep loss from -$1,939 to -$1,281, but its PF remained
only 0.539. The same lock changed compression breakout from -$6,999 to -$6,977,
also without a usable edge. The audit passes all ten checks. Trailing may change
the shape of losses and the reported win rate, but it does not repair these entry
signals' negative expectancy.

## MNQ regime-router cycle

`experiments/mnq_regime_cycle.py` tests three replacement entry families on the
cached MNQ minute data: a cash-opening-range breakout and retest, a flat-regime
VWAP or overnight-range rejection, and the retained prior-day/prior-week level
sweep. All signals use completed information and enter at the next minute open.
The router permits one open position and uses one MNQ contract with $0.50
commission and 0.25 point slippage per side. It has no account loss limit,
scaling, trailing stop, pass target, or broker connection.

```powershell
.\.venv\Scripts\python.exe -B -m unittest -v experiments.test_mnq_regime_cycle
.\.venv\Scripts\python.exe -B -m experiments.run_mnq_regime_cycle --output outputs\mnq-regime-cycle-20261020-02
.\.venv\Scripts\python.exe -B -m experiments.audit_mnq_regime_cycle outputs\mnq-regime-cycle-20261020-02
```

The study generated 2,773 opportunities. Rules and simple context filters were
selected only on 2022-2024; 2025 is retrospective because it had already been
viewed, and 2026 remains diagnostic. No family passed the discovery gate. The
unrestricted one-position router made 1.50 trades per available day in discovery
with PF 0.992 and -$146.50 net, then lost $1,432.50 in 2025 with PF 0.825. It
made 1.35 trades per available day in 2026 with PF 0.984 and -$113 net. The
2026 range-rejection result was positive (+$889.50/PF 1.325 as a standalone
stream), but the same frozen family was negative in 2025 and essentially flat
in discovery, so it is a hypothesis rather than an established edge. The output
passes all 16 audit checks. Nothing from this cycle advances to account sizing or
safeguards.

## MNQ range-rejection refinement

`experiments/mnq_range_rejection_refinement.py` retrospectively decomposes the
range-rejection family by setup type, direction, time bucket, volume, and maximum
hold. The search uses 2022-2024 only, but every period has already been viewed,
so this is hypothesis generation rather than a fresh holdout.

```powershell
.\.venv\Scripts\python.exe -B -m unittest -v experiments.test_mnq_range_rejection_refinement
.\.venv\Scripts\python.exe -B -m experiments.run_mnq_range_rejection_refinement --output outputs\mnq-range-rejection-refinement-20261020-01
.\.venv\Scripts\python.exe -B -m experiments.audit_mnq_range_rejection_refinement outputs\mnq-range-rejection-refinement-20261020-01
```

The discovery search selected overnight-range sweeps before noon New York time,
volume at least its 30-minute median, a frozen VWAP target, and a 30-minute
maximum hold. With one MNQ contract and one-position routing, it made $339/PF
1.053 over 278 discovery trades, lost $32/PF 0.987 over 79 trades in 2025, and
made $998/PF 1.467 over 52 trades in 2026. All 16 refinement audits pass. The
filter materially improves the broad family, but the slightly negative 2025
result and year-to-year direction reversal mean it remains an unvalidated
candidate. Freeze it for unseen forward evidence before adding account sizing.

## MNQ range-rejection 25K account overlay

`experiments/mnq_eod_account_overlay.py` applies the existing $25K evaluation
shape to the frozen 2026 refinement trades: $24,000 initial floor, $1,000 EOD
trail, $25,100 floor cap, and $26,250 pass target. It retains fixed one-contract
sizing and stops at the first pass or breach.

```powershell
.\.venv\Scripts\python.exe -B -m unittest -v experiments.test_mnq_eod_account_overlay
.\.venv\Scripts\python.exe -B -m experiments.run_mnq_eod_account_overlay --output outputs\mnq-range-rejection-breach-2026-20261020-01
```

The modeled account passed on June 29, 2026 after 30 trades, with 10 wins,
$1,394.50 net P/L, and a $26,394.50 final closed balance. The active floor was
$24,947.50, the minimum observed closed-equity cushion was $684, and maximum
closed-equity drawdown before passing was $316. This overlay derives the active
floor from completed New York sessions and checks it after each closed trade. It
does not reconstruct minute-by-minute unrealized account equity, so it is less
conservative than the full marked-equity engine and must not be treated as a live
guarantee.

The separate max-five experiment uses the existing cushion cap: 1/2/3/4/5 MNQ
when active closed-equity cushion is below $250 / at least $250 / $500 / $750 /
$1,000. A fresh account therefore begins at five contracts and de-scales after
losses.

```powershell
.\.venv\Scripts\python.exe -B -m experiments.run_mnq_eod_account_overlay --max-contracts 5 --output outputs\mnq-range-rejection-breach-max5-2026-20261020-01
```

The scaled account passed on June 12 after 28 trades with $1,977 net P/L and a
$26,977 final closed balance. Quantity distribution was 10 trades at one, 10 at
two, four at three, one at four, and three at five contracts. The faster pass
came with $979.50 maximum closed drawdown and only $20.50 minimum closed-equity
cushion. It survived this historical ordering but was one ordinary losing trade
from breach, making it materially less robust than the fixed-one run.

## MNQ 15-minute displacement pullback construction test

`experiments/run_mnq_15m_displacement_pullback_2026.py` converts the proposed
15-minute order-block idea into causal rules. A completed displacement candle
must break the prior four-bar extreme with a body at least 1.25 times the prior
20-bar average. The immediately preceding opposite candle defines the zone. The
first later touch must close back beyond the near edge, a one-minute break of the
rejection candle must occur within three completed minutes, and the latest
completed hourly close/EMA20 plus futures-session VWAP must agree. Entries fill
at the next minute open during London 08:00-10:59 or New York 07:00-13:59 local
time. An untouched zone expires at the next 18:00 New York futures-session
boundary, and only one position can be open at a time. Stops sit two MNQ ticks
beyond the zone/retest extreme and are rejected
above 10 points. Separate 2R and 3R variants use three contracts and force flat
at 16:45 New York. Modeled round-trip cost is $6: $3 commission and $3 slippage.

```powershell
.\.venv\Scripts\python.exe -B -m unittest -v experiments.test_mnq_15m_displacement_pullback
.\.venv\Scripts\python.exe -B -m experiments.run_mnq_15m_displacement_pullback_2026
```

The `[2026-01-01, 2026-10-14)` construction run found 755 displacement zones
and 15 causal signals over 201 eligible entry dates. None executed: every
fill-adjusted stop exceeded the frozen 10-point cap. Stop widths ranged from
30.25 to 184.25 points, with an 85.25-point median. Both the 2R and 3R boards
therefore contain zero trades and no edge measurement. The output audit passes
13/13 checks in
`outputs/mnq-15m-displacement-pullback-2026-20261020-06`.

Before any P/L was calculated, a literal midpoint-rejection interpretation was
discarded because it generated zero signals. The near-edge close-back rule above
matches the written proposal more directly and was then frozen. No parameter was
changed after viewing trade outcomes. This result shows that a full 15-minute
zone stop is incompatible with the requested fixed three-contract, ten-point
risk cap on 2026 MNQ. A separate lower-timeframe stop-refinement hypothesis or
risk-based quantity model would be needed before another P/L test. This period
has already been viewed and cannot validate such a revision.

## MNQ literature-based edge cycle

`experiments/mnq_literature_edge_candidates.py` freezes three higher-frequency
candidates: New York cash-session VWAP liquidity reversals with 1.5R and 2R
targets and a 30-minute maximum hold, plus cash-session momentum entered at
15:30 and exited at 16:00 New York. Each variant uses one MNQ contract, permits
one open position, and is restricted to complete, eligible, same-contract
09:30-16:00 cash sessions.

```powershell
.\.venv\Scripts\python.exe -B -m unittest -v experiments.test_mnq_literature_edge_candidates experiments.test_run_mnq_literature_edge_cycle
.\.venv\Scripts\python.exe -B -m experiments.run_mnq_literature_edge_cycle --output outputs\mnq-literature-edge-cycle-20261021-02
```

The period split is 2022-2024 discovery, a frozen 2025 gate, and 2026 YTD as a
diagnostic only. All periods had already been viewed, so the cycle is
retrospective rather than independent validation. Costs include $0.50
commission per contract per side and 0.25, 0.50, or 1.00 MNQ point of slippage
per side, equal to $2, $3, or $5 per one-contract round trip.

The VWAP variants produced about 2.2 trades per eligible day, but their
2022-2024 baseline profit factors were only 1.039 and 1.035 and both lost in
2025 and 2026 YTD. The momentum variant produced about 0.96 trade per day and
had a 0.838 discovery profit factor; its positive 2026 result is diagnostic
only. No candidate passed the predeclared discovery and 2025 gates, so none
advances to sizing, safeguards, or account simulation. The canonical report is
`outputs/mnq-literature-edge-cycle-20261021-02/RESULTS.md`, and its output audit
passes all 15 checks.

## MNQ causal adaptive deck

`experiments/mnq_adaptive_deck.py` and
`experiments/run_mnq_adaptive_deck.py` combine four frozen one-contract
sleeves: trend pullback, level sweep, range rejection, and cash momentum. A
completed futures-session bar assigns the next session to a trend/balance and
normal/high-volatility regime. At each New York calendar-month boundary, the
router scores only exited outcomes from at most 63 prior eligible sessions in
the same year and freezes one sleeve, or `NO_TRADE`, for each regime. Monthly
scores use a causal one-open-position history for each sleeve, so overlapping
counterfactual signals are not counted as executable trades.

```powershell
.\.venv\Scripts\python.exe -B -m unittest -v experiments.test_mnq_adaptive_deck experiments.test_run_mnq_adaptive_deck
.\.venv\Scripts\python.exe -B -m experiments.run_mnq_adaptive_deck --output outputs\mnq-adaptive-deck-20261021-05
```

The guarded 2026 development replay made 103 trades on 23 of 190 eligible
days: 47.6% wins, PF 1.227, +$638.50 net after the $2 round-trip baseline cost,
+$6.20 per trade, and $721 closed-equity drawdown. It remained positive at $3
and $5 total round-trip costs, but removing its best $748 trade changed net to
-$109.50. Two cash-momentum trades supplied +$925 while the other 101 trades
lost $286.50. The same guarded policy lost $1,229.50 with PF 0.633 in the
2022-2025 historical stress replay.

The ungated diagnostic replay made +$1,527/PF 1.680 in 2026, but lost $3,290.50
with PF 0.710 in 2022-2025. It is included to diagnose the guard, not as an
approved strategy. All cached years have already influenced research, so these
are development and historical-stress results rather than fresh out-of-sample
evidence. The deck does not advance to sizing or account safeguards. The
canonical report is `outputs/mnq-adaptive-deck-20261021-05/RESULTS.md`; its
output audit passes all 22 checks.

## MNQ frequent-base causal experiment

`experiments/mnq_frequent_base.py` and
`experiments/run_mnq_frequent_base.py` test whether causal confirmations can
keep useful trade frequency without relying on a P/L-based `NO_TRADE` router.
Cash momentum is the daily anchor. Trend pullbacks are enabled after a completed
prior session is classified as trending, while range rejection is enabled in a
balance regime. The primary also requires cash direction to persist through the
completed 15:28 New York bar and requires a trend pullback to touch EMA20 on the
signal bar or immediately prior bar. It uses one MNQ, one open position, and a
$2 modeled round-trip cost.

```powershell
.\.venv\Scripts\python.exe -B -m unittest -v experiments.test_mnq_frequent_base experiments.test_run_mnq_frequent_base
.\.venv\Scripts\python.exe -B -m experiments.run_mnq_frequent_base --output outputs\mnq-frequent-base-20261021-02
```

The sole predeclared primary, `BOTH_CONFIRM`, made 252 trades over 190 eligible
2026 dates: 1.33 trades per day, activity on 132 dates, 43.3% wins, PF 1.132,
+$1,140.50 net, and $1,587.50 maximum marked drawdown. It remained positive at
$3 and $5 total round-trip costs, but failed the frozen edge gate: PF was below
1.15, net/marked-drawdown was 0.718, removing the best 1% of trades changed net
to -$449.50, and the five-day block-bootstrap lower bound was -$9.07 per day.
The same primary lost $5,514 with PF 0.853 over 1,406 trades in the 2022-2025
historical stress replay. Its classification is `FAILED_PRIMARY`.

An explicitly post-hoc 2026 diagnostic shortened trend exits to 10 minutes/1R
and imposed a five-minute re-entry delay. It made 1,179 trades, traded on all
190 eligible dates, and produced +$5,493.50/PF 1.192 in 2026. Adding range
rejection made +$5,381/PF 1.179 over 1,206 trades. A $100 realized daily-stop
diagnostic still took 1,058 trades and made +$3,332/PF 1.130, but it reduced
profit more than marked drawdown. These three variants lost $14,096 to $16,346
in the 2022-2025 stress period, so their 2026 results are current-regime ideas,
not validated edges. The canonical report is
`outputs/mnq-frequent-base-20261021-02/RESULTS.md`; its output audit passes all
42 checks.


## MNQ 2026 precision frontier

`experiments/mnq_precision_frontier.py` and
`experiments/run_mnq_precision_frontier.py` test a compact 18-configuration
precision grid around the frequent 10-minute/1R trend candidate and the
15:30-16:00 New York cash-momentum candidate. January-February are burn-in.
Before each later month, the selector uses only completed prior-month trades,
requires at least two trades per eligible day and 85% active-day coverage, then
ranks configurations by the one-sided 95% Wilson lower bound of wins after $5
total round-trip cost. March-September are the complete monthly test window;
October 1-13 is a separate partial monitor.

```powershell
.\.venv\Scripts\python.exe -B -m unittest -v experiments.test_mnq_precision_frontier experiments.test_run_mnq_precision_frontier
.\.venv\Scripts\python.exe -u -B -m experiments.run_mnq_precision_frontier --output outputs\mnq-precision-frontier-20261021-04
```

The monthly walk-forward made 354 one-contract trades across 142 eligible
March-September dates: 2.49 trades per day, activity on 139 dates, 56.8% wins,
PF 1.641, +$6,676.50 net after the $2 baseline cost, and $877.50 maximum marked
drawdown. At $5 total cost it retained 55.9% wins, PF 1.516, +$5,614.50 net, and
$917 maximum marked drawdown. It remained +$4,980 after removing the best 1% of
trades, +$4,500 after removing the best five days, and its deterministic
five-session block-bootstrap daily-mean 5% lower bound was +$23.76.

The requested 100%-win gate failed. The stricter research gate also failed
because the 56.8% baseline win rate missed the frozen 60% target and its 52.4%
Wilson lower bound missed 55%; all other frozen cadence, cost, drawdown,
outlier, bootstrap, month, and quarter checks passed. The best fixed-grid
diagnostic was `MIDDLE`: 09:30-11:29 New York trend entries plus all cash
entries. It produced 333 March-September trades with 59.8% baseline wins, but
choosing that fixed rule after viewing the entire period is hindsight selection.

October's partial monitor exposed the instability: the selected `MIDDLE`
configuration made 21 trades, won 23.8%, and lost $741 after baseline costs.
No configuration in the fixed grid had a 100% observed win rate. Cached data
ends October 13, so genuinely unseen evidence begins October 14, 2026. These
results remain retrospective development evidence and do not advance to
account sizing, safeguards, or live trading. The canonical report is
`outputs/mnq-precision-frontier-20261021-04/RESULTS.md`; its output audit
passes all 23 checks.

## MNQ exact MACD-volume scalp resolution test

`experiments/mnq_macd_volume_scalp.py` and
`experiments/run_mnq_macd_volume_scalp.py` implement the supplied rule without
a parameter search: completed-bar MACD(12,26,9) crossover, volume at least 1.5
times its current-inclusive SMA20, next-open entry, one MNQ, a six-tick target,
four-tick stop, and price-breakeven activation after three favorable ticks.
The 1-minute and 5-minute signal charts are separate hypotheses. Entries use
complete 09:30-16:00 New York cash sessions, one open position, and explicit
$2/$3/$5 execution models. No account safeguards or sizing layer is present.

```powershell
.\.venv\Scripts\python.exe -B -m unittest -v experiments.test_mnq_macd_volume_scalp
.\.venv\Scripts\python.exe -u -B -m experiments.run_mnq_macd_volume_scalp --output outputs\mnq-macd-volume-scalp-20261021-02
```

The exact bracket is too small to resolve with the cached one-minute OHLC data.
Every 2026 trade reached an exit condition during its entry minute. At the $2
baseline, the stop/target lower bound had 748 of 946 M1 trades (79.1%) and 232
of 260 M5 trades (89.2%) with conflicting levels. Including the intended
same-minute breakeven trigger raises the unknown-order counts to 817 (86.4%)
and 236 (90.8%). A stop-first lower bound lost $3,041 on M1 (5.7% wins, PF
0.026) and $820 on M5 (6.9% wins, PF 0.032). An explicitly unrealistic
favorable-order upper bound made $837 on M1 and $348 on M5. Because the bounds
cross zero, neither result identifies the strategy's actual P/L.

The fully non-conflicting subset lost $181.50 on 129 M1 trades but made only $6
on 24 M5 trades. That small, outcome-selected subset is a diagnostic rather
than a tradable filter. The price-breakeven rule could not be evaluated in the
primary path because no trade survived its entry minute long enough for
next-minute activation. Classification: `INCONCLUSIVE_AT_ONE_MINUTE_RESOLUTION`;
do not advance it to account sizing or live execution. Trade- or quote-level
data is required to determine the event sequence. The canonical report is
`outputs/mnq-macd-volume-scalp-20261021-02/RESULTS.md`; its artifact audit passes
all 23 checks. The period is retrospective and ends October 13, 2026.

## MNQ five-minute ATR regime router

`experiments/mnq_atr_regime_router.py` and
`experiments/run_mnq_atr_regime_router.py` implement the frozen
`MNQ_NY_5M_REGIME_SCALPER_V1` hypothesis. It uses complete 09:30-16:00 New
York cash dates, completed cash-reset five-minute bars, causal ATR14/EMA9/VWAP
and ER12 features, and native one-minute execution. ER12 at least 0.35 routes
EMA pullbacks in directional flow; lower ER routes 0.75-ATR VWAP rejection
setups. Entries fill at the next bar boundary, one MNQ contract at a time,
with a ten-minute cooldown and at most five fills per date. Stops are 1 ATR;
trend targets are 2R, balance targets are 1.5R, and unresolved positions close
at the 30-minute open. There are no account safeguards, sizing changes, news
filter, trailing stop, or live-order path.

```powershell
.\.venv\Scripts\python.exe -B -m unittest -v experiments.test_mnq_atr_regime_router
.\.venv\Scripts\python.exe -u -B -m experiments.run_mnq_atr_regime_router --output outputs\mnq-atr-regime-router-20261021-01
```

The fixed replay used 1,185 complete observed cash dates from January 2022
through October 13, 2026. The $2 round-trip model produced 4,306 trades, 3.634
trades per eligible date, 44.12% wins, PF 0.948, $1,464 gross market P/L,
$8,612 modeled costs, -$7,148 net, and $8,648.50 maximum EOD drawdown. Annual
$2 net results were +$301.50 in 2022, -$1,444.50 in 2023, -$1,848 in 2024,
+$1,595 in 2025, and -$5,752 through October 13, 2026. The full-period $3 and
$5 models lost $11,645 and $20,090. Only 22 of 57 pre-October calendar months
were positive. Removing the best trade left -$7,612.50, and the five-session
block-bootstrap 5% lower bound of mean daily P/L was -$12.77.

Frequency, sample-size, sleeve-count, and intrabar-ambiguity gates passed.
Profitability, positive-month, and best-trade-removed gates failed. Both
sleeves lost money; shorts and the 10:40-11:29 bucket caused most of the loss.
Only three trades had same-minute stop/target ambiguity, and the target-first
sensitivity remained negative, so resolution does not explain the failure.
Classification: `FAIL_FROZEN_RESEARCH_GATES`. This version solved the trade
frequency problem but did not show a usable edge and should not advance to
account safeguards or live trading.

The canonical artifact is
`outputs/mnq-atr-regime-router-20261021-01/RESULTS.md`. Its independent replay,
input/source hashes, economics, summaries, and report audit pass all 19 checks.
The focused suite passes 29 tests. The complete 578-test suite retains two
pre-existing `experiments.test_breach_only_engine` expectation failures and
introduces no new failure. Every cached period is retrospective because it was
viewed during earlier research; no parameter was selected from this result.

## MNQ structured-discretion overlay

`experiments/mnq_structured_discretion.py` and
`experiments/run_mnq_structured_discretion.py` apply the frozen
`STRUCTURED_DISCRETION_V1` score after the precision-frontier monthly config
filter and before its existing one-position, five-minute-lock router. Trend
candidates require four of five causal checks, with completed 15-minute trend
alignment and planned-entry quality mandatory. Cash-momentum candidates retain
their original confirmation and require three of four checks covering completed
15-minute alignment, 30-minute momentum, VWAP distance, and volatility. The run
uses one MNQ contract and the same exits and $2/$3/$5 round-trip cost models as
the precision baseline.

```powershell
.\.venv\Scripts\python.exe -B -m unittest -v experiments.test_mnq_structured_discretion experiments.test_run_mnq_structured_discretion
.\.venv\Scripts\python.exe -u -B -m experiments.run_mnq_structured_discretion --output outputs\mnq-structured-discretion-new
```

| March-September policy | Trades | Trades/day | Active days | $2 WR | $2 PF | $2 net | $2 marked DD | $5 WR | $5 PF | $5 net | $5 marked DD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Precision baseline | 354 | 2.493 | 139/142 (97.9%) | 56.8% | 1.641 | $6,676.50 | $877.50 | 55.9% | 1.516 | $5,614.50 | $917.00 |
| Structured discretion | 67 | 0.472 | 61/142 (43.0%) | 53.7% | 1.485 | $1,054.50 | $710.50 | 53.7% | 1.377 | $853.50 | $731.50 |

The overlay failed 10 of 20 frozen checks. It cut 81% of the baseline trades,
missed the trade-count, cadence, active-day, 60% win-rate, 55% Wilson-bound,
month-consistency, and $2 net/drawdown requirements. Removing its best five
days changed net to -$641, and its five-session bootstrap daily-mean lower bound
was -$4.39. The score therefore reduced the candidate's frequency, win rate,
profit, and robustness rather than improving it, despite retaining positive net
results and passing the profit-factor checks at all three cost levels.

The October 1-13 partial monitor was also weak. The unchanged precision
baseline took 21 trades, won 23.8%, and lost $741 at $2 cost; the overlay took
five trades, had no wins, and lost $227.50. October is excluded from the frozen
gate.

The focused suite passes 29 tests, canonical baseline reconciliation passes all
20 checks, and the artifact audit passes all 25 checks. The canonical report is
`outputs/mnq-structured-discretion-20261021-01/RESULTS.md`. This is a mechanical
proxy for discretion; one-minute OHLCV cannot replay unrecorded chart judgment,
news awareness, or tape reading. All cached 2026 periods have already been
viewed, so the result is retrospective research rather than independent
validation and does not advance to sizing, safeguards, or live trading.

The complete project suite ran 623 tests: 621 passed, while the same two
pre-existing `experiments.test_breach_only_engine` expectation failures remain.

## Discord reporting for the NinjaTrader paper adapter

`discord_reporter.py` can report an allow-list of adapter events from
NinjaTrader's `events.csv` to a private Discord channel. It runs as a separate
read-only process, defaults to dry run, keeps its DPAPI-encrypted webhook and
delivery state under `%LOCALAPPDATA%`, and has no order-control dependency.
See [DISCORD_REPORTER.md](DISCORD_REPORTER.md) for secure configuration,
dry-run verification, supervised startup, delivery semantics, and the native
adapter's no-heartbeat limitation.

## MNQ Precision Frontier 100-account EOD replay

`experiments/mnq_precision_frontier_accounts.py` and
`experiments/run_mnq_precision_frontier_accounts.py` replay the exact audited
Precision Frontier `-04` trade stream without rebuilding or reselecting the
strategy. The 151 active eligible sessions from March 2 through October 13
produce exactly 100 consecutive 52-session windows, so every account has a
different start date and equal follow-up. These windows overlap and are not 100
independent probability trials.

```powershell
.\.venv\Scripts\python.exe -B -m unittest -v experiments.test_mnq_eod_account_overlay experiments.test_mnq_precision_frontier_accounts_independent
.\.venv\Scripts\python.exe -u -B -m experiments.run_mnq_precision_frontier_accounts --output outputs\mnq-precision-frontier-accounts-new
```

Every account starts at $25,000 with a $24,000 initial floor, a $1,000 trail
from the highest completed New York session balance, a $25,100 floor cap, and a
descriptive $26,250 pass target. The maximum-five policy uses 1/2/3/4/5 MNQ when
closed-equity cushion is below $250 / at least $250 / $500 / $750 / $1,000. A
fresh account therefore starts at five contracts and de-scales after losses.
The fixed-one control uses identical trades and windows.

| Sizing | Passed | Breached | Unfinished | Median trades | Median net | Median closed DD | Worst closed DD | Median sessions to pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed one | 87 | 1 | 12 | 46.5 | $1,309.50 | $491.50 | $1,034.00 | 15.0 |
| Cushion scaled, maximum five | 72 | 28 | 0 | 10.0 | $1,383.50 | $642.75 | $1,864.50 | 3.0 |

Maximum-five sizing executed 1,272 trades across the overlapping paths: 155 at
one contract, 272 at two, 228 at three, 145 at four, and 472 at five. Outcomes
were strongly start-dependent. April starts passed 6 of 20 and breached 14;
June starts passed all 20. Increasing size accelerated both outcomes but reduced
the observed pass count and increased breaches compared with fixed one.

The floor trails only from completed session balances. The reused overlay checks
the active floor after each closed trade and does not terminate on an unrealized
intratrade mark. Thirty maximum-five paths crossed the floor on an intermediate
marked point, including four that later passed under the closed-equity rule.
Those marks remain a separately labeled diagnostic. The $26,250 marker is not a
verified firm qualification rule.

Focused tests pass 19/19, the generated audit passes 22/22, and an independent
replay completed 119,323 reconciliation checks with no mismatch. The canonical
report is
`outputs/mnq-precision-frontier-accounts-20261021-01/RESULTS.md`. All windows
use already-viewed 2026 data, so 72/100 is historical start-date sensitivity,
not an estimated future pass probability.

## MNQ Precision Frontier safeguards and flexible sizing

`experiments/mnq_precision_frontier_safeguards.py` adds an isolated causal
account-control replay. It does not change the frozen strategy, candidate order,
entries, exits, or the older account overlay. The runner compares the exact
fixed-one and cushion-max-five controls with three predeclared maximum-five
policies over the same 100 rolling 52-session accounts:

- `balanced_reserve_v1` keeps $200 above the active floor, limits same-session
  closed loss room to $250, and budgets the smallest of 0.8% of current equity,
  25% of usable cushion, or remaining session room.
- `fast_reserve_v1` uses a $150 reserve, $300 session room, 1.0% of equity, and
  35% of usable cushion.
- `balanced_cluster_brake_v1` adds a same-session loss-streak brake to the
  balanced policy: maximum three contracts after one loss, one after two, and
  no more entries after three until the next session. A win before the pause,
  or a new session, resets the streak.

Trend size is based only on information available before entry. The runner
joins the upstream structural stop, reconstructs the completed one-minute
signal close, adds the declared 0.25-point adverse slippage on each side and $1
round-trip commission, then rounds planned one-contract loss up to $0.50. This
is equivalent to signal-close-to-stop distance times the $2 MNQ point value
plus $2 modeled round-trip cost. It does not use the actual next-open fill,
exit, realized P/L, or marked excursion to set quantity. As a diagnostic, 14 of
68 canonical trend stop exits exceeded that pre-entry plan because of the
next-open gap; the largest excess was $1 per contract.

The cash-momentum sleeve has a timed exit and no structural stop. It is capped
at one contract and requires at least $250 of both usable cushion and remaining
session room. That gate is not a bounded-loss calculation; a cash trade can
lose more than $250. A closed-balance breach remains terminal. Reaching the
policy reserve produces the separately reported `protected_halt` outcome.
The floor still trails only from completed New York entry-session balances,
and unrealized marked paths remain diagnostic.

```powershell
.\.venv\Scripts\python.exe -B -m unittest -v experiments.test_mnq_precision_frontier_safeguards experiments.test_mnq_precision_frontier_safeguards_independent
.\.venv\Scripts\python.exe -u -B -m experiments.run_mnq_precision_frontier_safeguards --output outputs\mnq-precision-frontier-safeguards-new
.\.venv\Scripts\python.exe -u -B -m experiments.audit_mnq_precision_frontier_safeguards_independent --output outputs\mnq-precision-frontier-safeguards-new
```

The runner pins the canonical frontier files, upstream opportunity table,
cached one-minute candles, and their manifest by SHA-256. It refuses to write a
report unless the old controls reproduce 87 pass / 1 breach / 12 unfinished at
fixed one and 72 pass / 28 breach at cushion max five. Outputs include every
pre-entry decision, filled-trade ledger, quantity mix, skip and pause reasons,
start-month cohorts, outcome transitions from the old max-five control, causal
risk lineage, metadata, and a machine-readable audit. The windows overlap and
all use already-viewed 2026 data; they are path-sensitivity tests rather than
independent future pass probabilities.

The canonical replay at
`outputs/mnq-precision-frontier-safeguards-20261021-01/RESULTS.md` produced:

| Policy | Passed | Breached | Protected halt | Unfinished | Account trades | Median net | Median closed DD | Worst closed DD | Median sessions to pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Balanced reserve | 70 | 0 | 0 | 30 | 3,608 | $1,288.50 | $430.50 | $877.50 | 16 |
| Fast reserve | 67 | 0 | 0 | 33 | 3,771 | $1,277.00 | $496.00 | $1,063.00 | 12 |
| Balanced plus cluster brake | 71 | 0 | 0 | 29 | 3,567 | $1,297.50 | $430.50 | $877.50 | 17 |

The cluster-brake version had the best safeguard pass count. Its 3,567 filled
trades used one through five contracts 2,391 / 664 / 308 / 156 / 48 times.
It removed all 28 closed-equity breaches seen in the old cushion-max-five
control, while passing 71 rather than 72 accounts and taking a median 17 rather
than 3 eligible sessions to pass. No safeguarded path crossed the active floor
on the reconstructed intratrade marks.

The protection came with substantial inactivity. The cluster policy skipped
2,973 candidates, chiefly because planned risk or the unbounded cash gate did
not fit the available room; only 38 skips came from the loss-cluster brake.
None of the 29 unfinished paths reached the explicit $200 protected-halt line.
They survived because the sizing gates stopped admitting candidates before a
closed-floor breach. This distinction matters: unfinished is not passed.

Start date remained the largest weakness. All three safeguard policies passed
only 1 of the 21 July-start accounts. The result therefore improves survival
on this viewed path but does not remove regime or start-date dependence. The
generated audit passes 25/25 checks. The separate
`experiments/audit_mnq_precision_frontier_safeguards_independent.py` replay
imports neither safeguard implementation module nor the runner. It reproduced
all decisions, fills, account paths, summaries, skips, transitions, and old
controls with zero mismatches; its audit passes 24/24 checks at
`outputs/mnq-precision-frontier-safeguards-20261021-01/independent_audit.json`.

