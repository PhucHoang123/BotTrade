# Protected ICT v2 — user-approved initial risk settings

The ICT setup and London/NY hours are unchanged. Entry-count cap is removed:
accept fresh setups whenever flat and risk controls allow. No pyramiding.

Position risk budget before entry:
min(current equity * 0.0025, remaining account allowance * 0.05,
    equity - active loss threshold - 200,
    equity - futures-session starting equity + 100).

Per-contract planned stop risk:
(entry fill - stop) * direction * $10 + exit slippage * $10 + 2 * commission.
Entry fill already includes adverse entry slippage. Divide risk budget by this
amount and round down to an integer, capped at 20 MGC contracts. Skip zero size.

Daily loss cap $100 is measured from futures-session starting equity and resets
on the next observed session change (18:00 New York). Safety buffer $200 is measured
above the active account loss threshold and permanently disables trading on touch.
Protective trigger prices include assumed exit fees/slippage; gaps may overshoot.

No account resets or guaranteed survival. Reject exposed data gaps/contract changes.
Keep original ict v1 unchanged as a named profile for comparison. Test results are
from a retrospective complete-window subset, not an unfiltered five-year account.
The full dataset contains exposed gaps; original and protected strict runs fail.

Defaults were selected by the user before this v2 historical run; they were not
optimized against its result. This is historical reuse, not a fresh holdout.
