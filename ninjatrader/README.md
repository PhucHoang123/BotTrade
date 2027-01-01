# NinjaTrader local-simulation forward adapter

`LucidProPrecisionFrontierPaper.cs` is a NinjaTrader 8.1 NinjaScript strategy
for forward observation on two explicitly isolated local accounts. The normal
NY-middle mode requires the **exact account name `Sim101`**; the exploratory
all-day mode requires the **exact account name `SimAllDay`**. It implements
the frozen `MIDDLE` Precision Frontier signal set and the
`balanced_cluster_brake_v1` sizing policy from this repository. It has no
credential handling, broker SDK, `NTDirect.dll`, or supported live-account
route.

The source defaults to `Shadow mode=true` and `Enable paper orders=false`.
That combination computes signals and maintains a local shadow ledger without
submitting orders. The only order-enabled combination is `Shadow mode=false`,
`Enable paper orders=true`, while attached to the exact account required by
the selected entry-window mode. Every submission also rechecks those
conditions. No arbitrary account name or live-account route is supported.

## Frozen behavior

- Input is one completed MNQ one-minute bar at a time. The chart must use an
  individual MNQ futures contract and `CME US Index Futures ETH` hours.
- Trend entries are limited to 09:30 through 11:29 New York time. The adapter
  reconstructs causal completed five-minute trend context, the one-minute
  EMA/VWAP/pullback breakout, the raw five-bar family cooldown, the frozen
  volume filter, and the structural stop. Trend positions use a 1R target and
  a ten-minute maximum hold.
- `All-day trend entries=True` is a separate forward experiment, not part of
  the frozen historical parity result. It evaluates the same trend setup from
  the Sunday 18:00 ET futures open through Friday, excluding the daily
  17:00-18:00 maintenance window. New entries stop at 16:45 ET and any
  remaining exposure is flattened at 16:55 ET. Its daily loss and EOD trail
  reset on the CME futures-session boundary at 18:00 ET, not at midnight.
- The cash sleeve derives direction from the prior complete 09:30-16:00 RTH
  close to the current 09:59 close, enters at 15:30, and exits at 16:00 New
  York time. It is capped at one contract.
- Risk starts from a $25,000 strategy ledger with a $24,000 floor, $1,000 EOD
  trail capped at $25,100, a $1,250 pass target, $200 reserve, and $250 daily
  realized-loss allowance. Trend risk is the smaller of 0.8% of ledger cash,
  25% of usable cushion, and remaining daily room. Quantity is capped at five.
- A same-session losing-trade cluster reduces the cap from 5 to 3 to 1, then
  pauses entries after the third loss. A win resets the streak. A five-minute
  lock follows every completed trade.
- The trailing floor updates only when a new New York calendar date begins.
  It is an EOD model, matching the audited research assumption.
- The cash sleeve's research stream had no stop. This adapter adds a frozen
  **$250-per-contract emergency paper stop**. This is a safety divergence and
  can change forward results.

The earlier headline result of **71 passes out of 100 start dates** came from
a monthly walk-forward stream: March used `VOL125_TREND_ONLY`, while April
through October used `MIDDLE`. It did **not** come from this fixed-`MIDDLE`
adapter. An extended causal signal-parity replay matched 383 of 391 research
candidates with zero unexpected adapter candidates; the eight omissions were
conservative blocks around holidays, early closes, or degraded data gaps.
Those checks validate signal translation, not future profitability.

For partial entry fills, the strategy submits one stop/target OCO pair for
each confirmed fill. It never places protection before an entry execution.
Cancels, rejects, overfills, missing protection, an unexpected account
position/order, or a failed flatten lock the adapter and initiate a Sim101
cancel/flatten only when the tracked MNQ quantity exactly matches the account.
A partial protective exit cancels its sibling and flattens the remainder. In
the all-day SimAllDay experiment, a consistent partial protective fill does not
lock the strategy after that cleanup; it resumes after the normal cooldown.
Partial market exits, overfills, inconsistent fill reports, and the Sim101
campaign retain their fail-closed handling.
Unknown or suspended order state blocks all offsets until it is reconciled.
Reported fills are reconciled before any cancellation begins.

Manual activity on the current MNQ contract uses a stricter quarantine. A
current-MNQ quantity mismatch or unexpected current-MNQ order immediately
locks the adapter and cancels only its clearly identified entry, stop, target,
and flatten orders. It submits no replacement and no offset. This prevents a
stale bot exit from crossing a manually reduced or flat account and opening a
reverse position. Unrelated-instrument activity with an exactly matching MNQ
quantity locks new activity but preserves existing MNQ protection; any
unfilled bot entry is cancelled. In either case, an operator must reconcile
the account manually.

Order names and OCO IDs are deterministic from the signal minute and
partial-fill sequence.

## Required setup

Before compiling or enabling:

1. Use NinjaTrader Desktop 8.1 and connect only to a simulation data feed.
2. Reset `Sim101` to exactly **$25,000**, with no positions and no working
   orders in any instrument. Treat it as a dedicated bot account; do not place
   manual orders there while this strategy is enabled.
3. Assign a commission template that produces **$0.50 per side per MNQ
   contract ($1.00 round trip)**. The strategy reconciles flat Sim101
   `CashValue` against its ledger and locks after two mismatched audits. Before
   enabling paper orders, manually complete one one-contract MNQ round trip in
   Sim101 and confirm **Total PnL is exactly $1.00 below Gross realized PnL**.
   The observed account result is authoritative; a saved XML value alone does
   not prove NinjaTrader applied the template.
4. Open the current front-month MNQ contract on a one-minute chart. Select
   `CME US Index Futures ETH`; the RTH tracker requires the complete ETH-fed
   chart. Do not use `MNQ ##-##`, an expired contract, or a contract within
   eight days of expiry.
5. Confirm NinjaTrader's chart clock is correct. The adapter reads the
   platform timezone from `Core.Globals.GeneralOptions.TimeZoneInfo` and
   converts it to `Eastern Standard Time`, including DST.

## Install and compile

1. In Control Center, choose **New > NinjaScript Editor**.
2. Under **Strategies**, create a strategy named
   `LucidProPrecisionFrontierPaper`.
3. Replace the generated source with
   `ninjatrader/LucidProPrecisionFrontierPaper.cs`. An alternative is to copy
   that file into the NinjaTrader user-data `bin\Custom\Strategies` folder.
4. Press **F5** in NinjaScript Editor and require a clean compile.
5. Add the strategy to the MNQ one-minute chart and select account `Sim101`.

Do not rename `Sim101` or `SimAllDay`. A mismatched mode/account pairing,
`DEMO...`, Playback, evaluation, funded, and live account names fail the
startup gate. The wall-clock freshness gate also makes this adapter unsuitable
for Market Replay.

## First run: shadow only

Keep these properties at their defaults:

| Property | Value |
|---|---:|
| Shadow mode | `True` |
| Enable paper orders | `False` |
| Reset ledger this enable | `False` |
| Maximum real-time bar age | `90` seconds |
| Block before expiry | `8` days |
| All-day trend entries | `False` |

For a new shadow campaign, set `Reset ledger this enable=True` for one enable,
then disable the strategy and return it to `False`. Reset is destructive to
the selected local ledger, so use it only at the start of a deliberate new
campaign.

Run shadow mode through at least one complete session before order-enabled
paper testing. Inspect NinjaTrader's Output window and:

```text
<NinjaTrader user data>\BotTrade\LucidProPrecisionFrontierPaper\events.csv
<NinjaTrader user data>\BotTrade\LucidProPrecisionFrontierPaper\Sim101.shadow.state
```

During activation, NinjaTrader can briefly report both order and price status
as `Connecting` even though the Control Center already shows a green
connection. The adapter treats that pre-ready handshake as a wait state. It
prints `initialized ... waiting` first and prints `ready on Sim101` only after
it observes both channels as `Connected` and rechecks that Sim101 is dedicated,
flat, and (for order-enabled paper mode) reconciled to the ledger. Normal
decisions and new entries remain blocked until that ready state.

After readiness, a connection degradation while the adapter and the entire
Sim101 account are provably flat pauses entries instead of immediately ending
the run. Each disconnected interval may last at most 10 seconds, both order and
price channels must then remain continuously connected for 10 seconds, and the
whole incident is capped at 30 seconds. Before resuming, the adapter rechecks
account identity, every position and active order, all local order/fill state,
and exact paper-ledger cash. The bar that completes recovery cannot enter.
`CONNECTION_PAUSED`, `CONNECTION_STABILIZING`, and
`CONNECTION_RECOVERED` record this sequence.

Any connection change while a candidate, order, fill, or position may be active
still permanently fail-locks. A timeout, flap beyond the incident cap,
unavailable account state, manual exposure, or cash mismatch also permanently
fail-locks. After a confirmed fill, protection and emergency flattening may
still use a connected order channel even if the price channel has dropped.

Verify that a one-minute bar labeled 10:00 on the chart is treated as the bar
ending at 10:00 New York time. NinjaTrader minute bars normally use end
timestamps; this assumption drives the 09:30-11:29 entry window, next-bar
shadow fill, and 15:30/16:00 cash timings. If the first-session event times do
not match the chart, disable the strategy rather than shifting parameters.

## Enable Sim101 orders

Only after reviewing the shadow log:

1. Disable the strategy and cancel/flatten everything in `Sim101`.
2. Reset `Sim101` to $25,000 and confirm the commission template.
3. Set `Shadow mode=False`, `Enable paper orders=True`, and leave
   `Reset ledger this enable=False` for a continuing paper campaign. Use a
   one-enable reset only when both the Sim101 account and the paper campaign
   are intentionally starting over.
4. Enable the strategy and watch the Output window. It must print that it is
   ready on `Sim101`; any `LOCKED` or `CRITICAL` message means it must not be
   re-enabled until the account and ledger are reconciled.

Shadow and order-enabled paper runs use separate state files. This prevents
shadow P/L from changing paper order sizing:

```text
Sim101.shadow.state
Sim101.paper.state
```

## Isolated all-day experiment

Create a separate local simulation account named exactly `SimAllDay` with
$25,000 initial cash, the same `MNQ_LUCID` commission template ($0.50 per side
per contract), maximum order size 5, and maximum position size 5. Use a second
strategy instance with:

| Property | Value |
|---|---:|
| Account | `SimAllDay` |
| Input series | current `MNQ` contract, `1 Minute` |
| Shadow mode | `False` |
| Enable paper orders | `True` |
| Reset ledger this enable | `False` |
| Maximum real-time bar age | `90` seconds |
| Block before expiry | `8` days |
| All-day trend entries | `True` |

The second campaign uses `SimAllDay.paper.state`,
`SimAllDay.instance.lock`, and `SimAllDay.events.csv`. The primary Sim101
ledger, lock, `events.csv`, strategy instance, and Discord reporter remain
independent. The all-day mode is exploratory because the original candidate
selection was tuned and audited for the NY-middle window.

## Restart and recovery

The strategy never adopts a position or working order after restart. It also
does not silently discard an in-position state file.

If NinjaTrader, the data connection, or the strategy stops while an order or
position may exist:

1. Leave the strategy disabled.
2. Inspect all `Sim101` positions and orders. Cancel working orders and flatten
   positions manually in NinjaTrader.
3. Review `events.csv`, the NinjaTrader Log tab, and the Output window to
   identify the last accepted entry, protection, and exit.
4. Compare Sim101 `CashValue` with `cash` in `Sim101.paper.state`.
5. If they cannot be reconciled exactly, reset Sim101 and begin a new paper
   campaign with the one-enable ledger reset. Never edit the state file around
   validation.

If the Output window prints `MNQ PAPER QUARANTINE`, disable the strategy,
cancel every remaining Sim101 order, and manually flatten every Sim101
position. Compare account cash with `Sim101.paper.state`. Because quarantine
persists `in_position=True`, the adapter will refuse a normal restart. After
the account is flat and reconciled, either restore the matching campaign state
or deliberately reset both Sim101 and the paper ledger with the one-enable
reset procedure. Do not re-enable against an unresolved quarantine.

State writes are atomic and schema/range/relationship checked. A
single-instance file lock prevents two copies from managing the dedicated
account. The strategy stays running after a connection event, immediately
blocks new entries, and tries to cancel/flatten only its recognized orders and
exactly matched tracked MNQ quantity when the Sim101 order channel is
available. Only the strictly flat, bounded reconnect path described above can
resume automatically. Every exposure-bearing or ambiguous disconnect remains
locked after recovery and requires the manual inspection above.

## Verification hooks and limits

`PrecisionFrontierPaperPolicy` exposes pure methods for independent checks:

- `PlannedTrendLoss`
- `TrendQuantity` and `CashQuantity`
- `ClusterCap` and `TrailFloor`
- `RawStructuralStop`
- `BaseRawVolumeEligible` and `FrozenCandidateVolumeEligible`
- `OwnedQuantityMatches`, `RequiresQuantityQuarantine`, and
  `IsKnownExecutionPositionState`
- `NewlyOpenedCandidateQuantity`
- `IsKnownClosedGap`
- `AssertParityInvariants`

`AssertParityInvariants` runs automatically at `State.DataLoaded`. The source
has also been compiled against the installed NinjaTrader 8.1 Core, Gui, and
Custom assemblies before delivery.

Material limits remain:

- `MIDDLE` was selected after inspecting historical alternatives. Its reported
  backtest is research evidence, not proof of a durable edge.
- The research stream used cached continuous-contract data. This adapter uses
  one current contract, blocks near expiry, and does not automate rollover.
- An unexplained missing or stale bar blocks new entries for the rest of that
  futures session. Known 17:00-18:00 weekday maintenance and the normal weekend
  closure are handled explicitly. Open positions still receive stop, target,
  timed-exit, and 16:00-cutoff handling.
- Research sizing uses the raw structural stop. Exchange orders round that
  stop outward to the MNQ 0.25 tick. Real Sim101 fills replace the research
  model's fixed 0.25-point entry and exit slippage, so results will differ.
- Shadow execution uses one-minute OHLC and resolves a same-bar stop/target
  collision stop-first. It cannot reconstruct tick order.
- There is no economic-news filter. Holiday and early-close calendars are not
  embedded; unexpected closures conservatively block that session.
- A stop, daily allowance, reserve, or trailing floor cannot guarantee that an
  account will never breach. Gaps, slippage, rejected orders, disconnects, and
  platform failures can exceed modeled risk.

This adapter is for forward paper evaluation. Only `Sim101` and `SimAllDay`
are permitted, and neither campaign should be treated as evidence of a usable
edge until enough unseen trades and difficult market conditions have been
observed.
