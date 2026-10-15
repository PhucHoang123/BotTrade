# Frozen MGC strategy suite: implementation and reproducibility

The supplied twelve recipes are preserved in STRATEGY_SUITE.md. This initial
comparison does not combine recipes, search parameter grids, or select filters
after seeing results. Versioned numeric parameters are exported with each run.
Original SMA, ICT, protected ICT and MTF ICT code paths remain available.

Run from BotTrade using the project environment:

```powershell
.\.venv\Scripts\python.exe -m pip install numpy pandas tzdata
.\.venv\Scripts\python.exe -B -m unittest -q
.\.venv\Scripts\python.exe -B run_strategy_suite.py --output outputs/suite-new-run
```

The output folder must be new. No command in this suite requests data, opens a
broker connection, or sends orders. `--strategies S01 S03 S04 S07` runs selected
recipes; the default runs all twelve plus normalized SMA/ICT and cash references.

| Module | Responsibility |
|---|---|
| suite_data.py | Verify cache provenance, attach causal indicators and eligibility |
| suite_coverage.py | Audit common retrospective 02:00–14:00 NY morning coverage |
| candidate_a.py / candidate_b.py | Independent S01–S12 completed-bar signal recipes |
| suite_engine.py | Next-minute fills, costs, stops, caps and unchanged RiskPolicy |
| suite_baselines.py | Clearly labeled normalized existing SMA/ICT signal references |
| run_strategy_suite.py | Reproducible strict audits, cost scenarios and metrics |
| suite_report.py | Offline performance board, ledger and CSV/JSON exports |

Signal indices are prospective fill times: the completed source candle's
`available_at`, never its opening timestamp. Availability equals theoretical
bar completion; real publication latency is unknown. A required absent entry
minute is rejected. Missing minutes or contract changes while exposed fail the
strict audit with an actionable timestamp, never a fabricated liquidation.

Every eligible morning requires all 721 native minute opens from 02:00 through
14:00 NY inclusive, with one contract and no cached dataset-level provider flag.
All historical data remains available for causal warmup; only entries are gated.
This is a retrospective completeness selection, not a deployable live rule. A
missing minute may be a no-trade minute rather than an outage. Holidays and early
closes are unresolved and conservatively excluded when expected observations are
absent. All permitted entries/maximum holds finish by 14:00 on this subset.

5m/15m signal bars reject unobserved source slots. Native hourly bars use their
native completeness policy. Hourly context must be the latest observed row and
less than an hour old; an absent expected hour cannot silently carry stale bias.
Session daily references require all regular open minutes, excluding only regular
17:00–18:00 NY maintenance and Friday–Sunday closure. An invalid latest session
blocks a reference; NR7 requires seven adjacent weekday session records and one
unchanged contract. This conservative daily policy makes some candidates sparse.
VWAP remains a minute typical-price/volume approximation. Its unresolved missing
volume is flagged and is not filled with zeros.

Research always uses one MGC contract. Protected mode uses the existing policy:
minimum of 0.25% equity, 5% remaining loss allowance, remaining $100 daily room,
and room above a $200 account buffer. Integer contracts are never forced. The
initial $24,000 threshold trails highest prior-session cash minus $1,000, capped
at $25,100. Touching it breaches; account protection stops permanently without
resets. The $100 bot daily stop resets at 18:00 NY. These are modeled bot rules,
not a claim about current Lucid qualification or payout rules.

Commission is $1/contract/side; baseline adverse slippage is 0.1 point/side;
0.2 and 0.3 are diagnostic stresses. Stops gap to adverse open, same-minute
stop/target ambiguity resolves stop first, targets round toward entry, and mean
exits execute at the next minute open. MAE/MFE describe a conservative modeled
path; the favorable excursion on a stop minute is unknown. Exposure uses elapsed
minute-resolution timestamps, so intraminute trade duration is unresolved.

The normalized references reuse existing signal classes without modifying them:
SMA20 adds a completed-5m ATR stop, 2R, 90-minute hold and two-entry cap so the
same risk engine can size it; its original down-cross exit remains active. ICT
retains original windows/stops but uses the suite's 90-minute hold/two-entry cap
instead of original window-end exits. These are additional declared experiments,
not numerical reproductions of the legacy engines. Protected engine equivalence
tests compare original/new sizing and accounting on controlled long/short trades.

Reports include all twelve candidates, losing/sparse candidates, normalized
references, all cost scenarios, strict failures, trade logs, coverage exclusions,
and chronological/calendar/direction/session breakdowns. Segments allocate trades
by entry time and preserve continuous state. The final historical year was
previously inspected, so it is not a fresh holdout. The existing +$1,250 closed
equity marker is only a diagnostic, not verified evaluation passing.

Research uncertainty intervals resample whole NY-session blocks, including
eligible zero-trade days, 2,000 times with a fixed seed. They do not correct the
search across candidates or dependence between days. Protected path-dependent
runs are not bootstrapped. Survival can mean no affordable entries, and stops
cannot guarantee an account will survive gaps or execution failure.
