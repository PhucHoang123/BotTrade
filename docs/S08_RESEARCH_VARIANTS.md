# S08 research: two additional predeclared experiments

The user authorized continued improvement after S08_H1 failed its comparison.
This batch tests the two remaining previously discussed ideas separately. There
is no parameter grid, no combination selected after viewing results, no wider
stop to inflate win rate, and no relaxed account protection.

## S08_R15 — target-only change

Version target-1p5r-v1. Reuse all original S08 entry intents and the one-ATR stop,
but set the target to 1.5 times frozen initial risk instead of 2R. Recalculate the
target from actual next-minute fill and rounded initial stop. Long targets round
down and short targets up to the tick. Every other entry, hold, cap, cost and risk
rule is unchanged.

The closer target may turn some reversals into winners but reduces average winning
payoff. Earlier exits may also change which later entry intents can be filled.
A higher win rate alone does not establish an improvement after costs.

## S08_BODY — stronger completed breakout candle

Version directional-body-v1. Reuse original S08 signals, 2R target and all other
rules. The completed 15-minute signal bar must have directional body at least
50% of its full high-low range:

- Long: (close - open) / (high - low) >= 0.50.
- Short: (open - close) / (high - low) >= 0.50.

Require a valid eligible exact source bar, same contract and positive range.
Reject zero-range, unavailable, invalid or opposing/weak-body candles. The 50%
threshold was fixed before this batch; it is a hypothesis, not an optimized value.
Source prices, computed fraction and every accepted/rejected parent intent are
exported under signals/ for audit.

## Paired comparison

```powershell
.\.venv\Scripts\python.exe -B run_strategy_suite.py --strategies S08 S08_H1 S08_R15 S08_BODY --risk-profile scale_after_lock --output outputs/s08-next-batch
```

The original and rejected hourly variant remain visible as controls. Default
all-candidate runs still use the original twelve recipes and reference baselines;
these variants must be explicitly selected.

Compare one-contract research separately from the continuous protected account.
Use identical retrospective coverage, $1 commission per contract per side and
0.1/0.2/0.3 points adverse slippage. Retain the latest-approved scale_after_lock
profile: before lock 0.25% equity / 5% allowance, after lock 0.5% / 10%, with $100
daily stop, $200 buffer, integer sizing and cap20. No starting profits or resets.

Report win rate alongside net P/L, expectancy, profit factor, drawdown, trade
count, affordability and actual activation. Preserve every loss and sparse sample.
The ledger now includes 15 strategy hypotheses: original twelve plus S08_H1 and
these two standalone changes. Cost scenarios and risk profiles are diagnostics
and must remain explicit; neither adds independent market observations.

All historical years were already viewed. These experiments can generate ideas
for fresh validation but cannot restore an untouched holdout. Selecting the best
new historical row is insufficient evidence of a persistent edge. The runner
reads cached data only and makes no paid requests or live orders.
