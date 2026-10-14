# ICT-inspired MGC v1 — frozen initial research specification

This is a mechanical interpretation of sweep / structure shift / fair value gap,
not a reproduction of discretionary ICT judgment. Parameters were selected before
the first cached-data run and were not tuned to its results.

## Inputs and hours

- One-minute MGC OHLC bar-open timestamps; one contract, both directions.
- London window 02:00 inclusive to 05:00 exclusive, New York local time.
- NY window 07:00 inclusive to 10:00 exclusive, New York local time.
- Follow America/New_York daylight saving, not London-local DST. These are fixed
  New York kill-zone proxies, not full exchange sessions.
- Weekdays only. At most one filled trade per window per New York date.
- Require 20 prior contiguous bars for sweep detection. Pre-window bars can warm
  the history; setup state resets when the trading window changes.

## Setup, in order

1. Bullish sweep: bar low is below every prior 20-bar low and close is above that
   prior minimum. Bearish: high above prior maximum, close below it. Ignore bars
   sweeping both sides. Freeze the sweep extreme and prior five-bar structure.
2. On a subsequent completed bar, bullish close exceeds the frozen prior five-bar
   maximum high (bearish close falls below minimum low). On that same bar require
   a three-candle FVG: current low exceeds the high two bars earlier by at least
   0.1 point, or current high is below the earlier low by at least 0.1 point.
3. On a later bar, price overlaps that FVG and closes above its upper boundary
   for a long, or below its lower boundary for a short. This confirms retracement.
4. Queue market entry for the next contiguous bar open. No fill on the confirmation
   bar; no optimistic midpoint limit fill. Cancel if the window ends first.

New touch of the sweep extreme invalidates an unfilled setup. Expire the setup
10 bars after its sweep. No higher-timeframe bias, displacement-body filter,
order-block logic, news filter or discretionary target selection is implied.

## Execution

- Entry open plus adverse 0.1-point slippage, rounded adversely to the 0.1 tick.
- Stop one tick beyond the frozen sweep extreme. Reject an entry already beyond
  its stop. Target 2 times entry-to-stop distance, rounded out to a valid tick.
- $1 commission per contract per side. No per-trade dollar-risk cap is implemented.
- Stop fills at stop minus adverse slippage, or adverse gap open minus slippage.
- Target fills at target minus adverse slippage; no favorable gap improvement.
- If stop and target both touch, stop wins. No later exit-candle extreme contributes
  to risk. Otherwise use conservative adverse-before-target / favorable-before-
  adverse OHLC marking. These paths are assumptions, not observed ticks.
- Close at first window-end bar open and cancel pending setups. Missing one-minute
  data while exposed is an error, including a missing window-end bar.
- Flat gaps and instrument-ID changes reset history. Preserve instrument_id in
  any continuous-contract import; never trade across a contract rollover.

## Account simulation

Existing $25,000 start / $1,000 initial allowance / $25,100 threshold cap applies.
EOD trails at the next observed futures session. Stop permanently at first breach;
a stop/exit fee can cause a breach and liquidation can overshoot the threshold.
No automatic account resets, payout rules, DLL or pre-breach safety kill switch.

## Five-year evaluation plan

Requested UTC interval: 2021-10-14 inclusive to 2026-10-14 exclusive, subject to
provider availability. Proposed source GLBX.MDP3 ohlcv-1m, MGC.v.0 with continuous
volume-based provider mapping. Preserve unadjusted prices and instrument IDs;
reset signals across rolls rather than interpreting price jumps as market moves.

Five-year continuous-contract history is now cached with instrument IDs.

Report total, year/month and London/NY results, net costs, profit factor, drawdown,
trades and missing-data issues. Account simulation reports time/coverage to first
breach. If a breach occurs, full-period strategy research and repeated account
trials must be labeled separately; never silently reset the account to continue.
Reserve the final year as a chronological holdout if parameters are later changed.

## Current status

Five-year data is cached (1,724,562 candles, 26 contracts). The unfiltered strict
simulation fails on an exposed gap on 2021-12-21. research_ict_history.py reports
an explicitly coverage-qualified complete-window subset and lists exclusions.
Its research curve disables account stopping; the separate subset account run
stops at first breach. No parameter tuning was performed. Results cannot be
represented as an unfiltered five-year account result.
