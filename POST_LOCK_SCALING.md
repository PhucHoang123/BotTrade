# Optional position scaling after the modeled loss floor locks

This is a separate risk-policy experiment. It changes position sizing after a
specific account milestone; it does not change S08's entry, stop, target, or
session rules. The default profile remains `conservative`.

| Setting | Before the floor locks | After the floor locks |
|---|---:|---:|
| Maximum equity fraction per trade | 0.25% | 0.50% |
| Maximum remaining-loss-allowance fraction | 5% | 10% |
| Daily loss stop | $100 | $100 |
| Reserved account buffer | $200 | $200 |
| Contract cap | 20 | 20 |

The trade budget is still the smallest of the equity-fraction budget,
allowance-fraction budget, remaining daily budget, and room above the account
buffer. Stop distance and modeled costs determine how many whole MGC contracts
fit. An unaffordable one-contract trade is skipped. Scaling does not force a
larger position, double every quantity, or override a stop.

## Exact phase transition

Our account model starts at $25,000 with a $24,000 loss floor. When the next NY
futures session is first observed, the engine updates the floor from the highest
completed-session cash balance minus $1,000, capped at $25,100. The larger risk
fractions activate only after that updated floor has actually reached $25,100.

That requires a completed-session cash high of at least **$26,100** in this
model. An intraday equity spike, unrealized profit, or temporarily reaching
$26,100 does not activate scaling. A qualifying session's close only affects the
phase at the subsequent session update. With no subsequent observed session,
the model has not performed that update yet. The floor never moves down, so a
locked floor remains locked if the balance later falls.

These are our simulation rules, not a verification of current Lucid account,
qualification, or payout rules. The existing $26,250 profit marker is a separate
reporting diagnostic; it is not the phase trigger.

At a $26,100 balance with the $25,100 floor locked, the starting allowance is
$1,000. The allowance fraction would permit $100 of planned risk under scaling,
versus $50 under the conservative profile, subject to all other budgets and
costs. Subsequent losses shrink the allowance and permitted size again.

## Reproduce the separate experiment

Run from the project directory using the existing virtual environment, choosing
a new output folder each time:

```powershell
.\.venv\Scripts\python.exe -B run_strategy_suite.py --strategies S08 --risk-profile scale_after_lock --output outputs/s08-scaled-new
```

Use `--risk-profile conservative` for the unchanged default comparison. The
one-contract research run ignores account sizing; this option applies to the
protected account evaluation. Inspect the exported risk profile, any phase
transition, actual quantities, last processed time, and account-stop diagnostics.

The existing historical S08 protected run never locks the floor. Therefore this
policy should produce the same trades and results on that history: its larger
risk fractions never activate. A synthetic threshold-transition test can verify
the feature, but an artificial starting balance or forced phase reset would not
be evidence that S08 reached the milestone historically.

No automatic account resets, invented starting profits, broker connection,
orders, or paid data requests are part of this experiment. A risk buffer can
reduce modeled losses, but it cannot guarantee that live execution never exceeds
a loss threshold.
