# S08_H1: one additional hourly-trend hypothesis

Version: hourly-trend-v1. Parent: S08, handoff-v1. This implements the first
recommended experiment: filter S08 entries by the latest completed hourly trend.

The baseline Bollinger squeeze and all stops, targets, clocks, holds, entry caps,
costs, coverage and risk controls remain the same. Signal construction stays on
completed 15-minute bars, stop distance is one frozen ATR14, target is 2R, maximum
hold is 180 minutes, entry window is 07:00–11:00 NY, with at most two filled entries
per NY futures session. Execution remains native-minute next-open.

## Exact filter

- Long: latest completed hourly close strictly above its EMA50, with EMA50 strictly
  above its value five completed hourly bars earlier.
- Short: exact mirror, with both comparisons strictly below.
- Select the latest hourly row by available_at <= signal availability. Equality is
  allowed; available_at equals theoretical completion, not measured feed arrival.
- Require eligible context, same contract, full indicator warmup and age strictly
  less than 60 elapsed minutes. An invalid latest row blocks the signal; do not
  skip it to find an older valid hour. Unfinished hours cannot enter the decision.
- No other entry filter or numerical threshold is selected after viewing results.

EMA uses the suite's SMA seed and recursive update. Its history resets under the
existing gap/roll/quality policy. The original S08 remains independently selectable;
the default twelve-candidate comparison does not automatically add this variant.

## Reproduce the paired comparison

```powershell
.\.venv\Scripts\python.exe -B run_strategy_suite.py --strategies S08 S08_H1 --risk-profile scale_after_lock --output outputs/s08-hourly-new
```

Both strategies receive the same latest-approved protected profile: 0.25% equity /
5% remaining allowance before the loss floor locks at $25,100, then 0.5% / 10%,
with the $100 daily stop, $200 buffer, integer sizing and cap20 retained. Research
fixes one contract. No balances are rebased or automatically reset.

The report includes research and protected comparisons at 0.1/0.2/0.3 points
slippage per side, with $1 commission per contract per side. Inspect trade count,
win rate, net expectancy, profit factor, drawdown, affordability and actual scaling
activation. A higher win rate alone is insufficient to establish improvement.

`signals/S08_H1.csv` preserves accepted intents with hourly source/value evidence.
`signals/S08_H1-audit.csv` preserves all original S08 intents and each filter
decision. Join trade entry_time to prospective_fill_time to audit hourly timing.
All evidence is causal; the common whole-morning coverage filter is retrospective.

This is one additional counted hypothesis after inspecting the historical data.
The previously viewed final year is not fresh validation. Small samples, missing
or no-trade minutes, provider flags, theoretical latency and OHLC fill assumptions
remain limitations. Keep the original and variant results in the experiment ledger,
including losses. No paid requests or live orders are part of the runner.
