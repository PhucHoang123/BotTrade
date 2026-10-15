# Reversal research batch R13–R20

The supplied fixed specifications are preserved in REVERSAL_SUITE.md. These are
eight research hypotheses, not proven high-hit-rate systems. Original S01–S12,
S08 variants and legacy engines remain independently available. No parameter
search, combined filters, 0.75R targets, risk relaxation, data purchase or live
orders are part of the first comparison.

The first stage evaluates R13/R14/R16/R17 before the remaining candidates. The
reversal runner always retains original S08 as a clearly labeled 2R control;
reversal candidates use their supplied 1R target. All candidates use exact
native-minute fill opens, actual adverse fills, outward-rounded stops and
toward-entry targets. After the fill is calculated, the engine enforces the
minimum 0.5 frozen-prior-ATR price risk and any target-room boundary. Those gates
precede sizing. Rejected or unaffordable entry attempts are consumed.

## Reproduce

Run in the project environment, using a new output folder:

```powershell
.\.venv\Scripts\python.exe -B -m unittest -q
.\.venv\Scripts\python.exe -B run_reversal_suite.py --strategies R13 R14 R16 R17 --risk-profile higher_start --output outputs/reversal-stage1-new
.\.venv\Scripts\python.exe -B run_reversal_suite.py --risk-profile higher_start --output outputs/reversal-all-new
```

Default scopes are full cache [2021-10-14,2026-10-14) UTC and recent
[2025-01-01,2026-10-14) UTC. Each explicitly separate scope/cost/candidate/mode
starts one fresh $25,000 account. There are no resets inside a run. Indicators
retain all earlier verified context; pre-period trades or account state do not
carry into the recent run. Use `--periods full` or `--periods recent` for one
scope. Current protected policy is `higher_start`: smaller of 0.5% equity, 10%
remaining allowance, remaining $100 net daily room and room above the $200
account buffer, with whole contracts capped at 20. No second increase after lock.
Original policies remain explicitly selectable. Research always uses one contract.

## Explicit implementation choices

- R13 consumes a boundary on its first ARM of the day, including expiry or
  cancellation. Opposite-boundary invalidation means a completed close beyond
  that boundary; a wick alone does not cancel. This is the strict interpretation
  of one attempt per boundary/day and the close-based breakout rule.
- R14 freezes ATR before the first bar of its three-bar block. Its fresh event
  processor arms only when the actual account is flat at block completion,
  before that minute's open exits/entries. It does not require being flat
  throughout the historical price block. A shock observed while exposed cannot
  suppress a later valid flat shock. Missing required execution opens consume
  the trigger and never move its fill. Theoretical all-flat intents and actual
  account-specific emissions/setup audits are exported separately.
- R16 requires 21 original adjacent eligible weekday session records, one
  unchanged contract and no invalid-record fallback. Regular Friday→Monday is
  permitted; unresolved missing weekdays are conservative barriers. Earliest
  trigger is 07:10: the preceding 07:00–07:05 bar must already be completed.
  Its ATR stop uses the completed 5m bar immediately before the trigger. Both
  choices resolve the supplied timing wording and are recorded in configuration.
- R17 boundaries use exactly 12 preceding bars; efficiency uses 13 preceding
  closes/12 changes. Current trigger bars never enter either historical window.
  Edge attempts are consumed on the first emitted intent, including rejection.
- R19 arm decision timestamps use London [15:00,15:15), so 15:15 is excluded.
  Trigger fills must remain before 15:30 and within the next two bars. Expired
  arms can rearm only on a fresh crossing; the first entry intent consumes the
  day. IANA London/NY clocks retain DST mismatch weeks.
- R20 uses public official BLS archived embargo headers, not inferred calendar
  dates. CSV plus provenance manifest live under data/reference/. The runner
  verifies the manifest status/request span and CSV checksum. Its 117 events
  include actual 2025 shutdown delays and explicitly exclude unpublished reports.
  The event's completed pre-release 5m ATR can be available exactly at T, using
  only prices before T. Initial impulse ends T+5; trigger decisions are T+10/15/20,
  including T+20. No entry occurs during the initial impulse.

## Costs, coverage and reporting

Commission is $1/contract/side. Price-only slippage scenarios are 0.1, 0.2, 0.3
points/side. R20 uses 0.1, 0.3, 0.6: baseline plus 0.2/0.5 event stresses. These are
assumptions, not observed spreads. Targets assume touch fills; same-minute
stop/target ambiguity remains stop-first. Minute gaps or contract changes while
exposed fail explicitly, with open exposure reported rather than invented exits.

The same retrospective complete-morning filter requires all 721 eligible native
minute opens 02:00 through 14:00 NY, one contract and no cached provider flag.
Missing/no-trade bars, holiday schedules and publication latency remain
uncertain. Full raw-data strict audits are kept separately. Every allowed hold
ends before 14:00 NY under these candidate clocks; no early-close prices are invented.

Completed net wins, losses and breakevens include time/risk/cutoff exits. Reports
include average winner/loss, mean net R, profit factor, marked drawdown, worst
day, losing streaks, yearly/session breakdowns, risk skips, coverage and stops.
Wilson 95% intervals describe the net winning proportion. A separate 2000-draw
session bootstrap reports win rate, dollar/R expectancy and modeled marked
drawdown uncertainty, including eligible zero-trade days and preserving modeled
intraday path order. It does not correct serial dependence or strategy selection.
Protected account paths are not recreated by shuffled-trade bootstraps.

The predefined reused validation period remains [2024-10-14,2025-10-14) UTC.
Screening asks for >50% net wins, positive net P/L and positive mean net R.
Fewer than 100 validation trades is explicitly low sample, even when the numeric
screen passes. Recent-run validation intersects that window and is labeled
partial. Neither previously viewed final-year nor recent data is a fresh holdout.
A screening pass only warrants further research; it does not authorize deployment.
