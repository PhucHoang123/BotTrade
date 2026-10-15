# MTF ICT v3 — frozen first experiment

User authorized a new multi-timeframe ICT-inspired strategy. These rules are fixed
before the first backtest; no search or selection of parameters is performed.
This is a mechanical proxy, not discretionary ICT judgment.

## Timeframes and setup

- Completed native UTC daily close above open plus completed 4h close above its
  high/low midpoint permits longs; opposite alignment permits shorts. Dojis skip.
- Use the previous completed 1h high/low as the liquidity pool. It must be known
  before the sweep candle starts, as must daily/4h bias and two prior 15m bars.
- A completed 5m candle sweeps below/reclaims hourly low for long, or sweeps above/
  reclaims hourly high for short, aligned with bias. Two-sided sweeps are ignored.
- Freeze structure: maximum high of the two preceding contiguous 15m bars for a
  long, minimum low for a short. This is an explicit structure proxy.
- A later completed 5m close breaks that structure and creates a three-bar FVG of
  at least 0.1 point. All three 5m bars must be contiguous, quality-valid and from
  the current contract.
- A strictly later 1m candle overlaps the FVG and closes above its upper edge for
  long, below its lower edge for short. Enter next contiguous 1m open.
- Invalidate on any completed 1m touch of sweep extreme, loss/change of bias,
  window or contract change. Expire 60 minutes after sweep completion.
- Stop one tick beyond sweep extreme. Target 2R; stop first on ambiguous OHLC bars.

## Timing and quality rules

All higher frames require available_at <= decision time; available_at is the
prepared theoretical bar end. A 1m bar closes at its open timestamp + one minute.
No bar whose interval includes future data is used. Retracement bar must start
at/after FVG completion. Actual feed publication latency/revisions remain unmodeled.

Use latest context only; never search backward past an invalid/latest bar. Reject
mixed-contract, request-partial and provider-flagged context. Reject uncertain
underlying coverage on 5m, 15m and 4h. Native 1h/daily validity is only native-level
coverage. All context must share current execution contract. Higher-frame age caps:
daily 4 days, 4h 8 hours, 1h 2 hours, 15m 30 minutes, 5m 5 minutes. 15m structure and
5m FVG histories must be contiguous. Data-quality flags/exclusions are retrospective.

Daily UTC is deliberately distinct from 18:00 NY session daily. Monthly/yearly
bars are omitted because they can mix contracts and offer very few observations.

## Execution and approved risk

London 02:00–05:00 and NY 07:00–10:00 New York time, weekdays; flat at window end.
Unlimited fresh flat setups; one position at a time. Next-open market entry,
$1/contract/side commission and 0.1-point/side adverse slippage. Same approved
RiskPolicy: min(0.25% equity, 5% remaining allowance, daily room, buffer room),
integer contracts up to 20, skip if one cannot fit; $100 daily cap and $200 permanent
account buffer. $25K account model/EOD threshold unchanged; no account resets.

## Evaluation

Attempt unfiltered minute account simulation. Reject exposed discontinuities.
Separately compare on the same 2,099 retrospectively complete windows as previous
strategies; list 509 exclusions. If strict run fails, only subset results are valid.
Report trades, costs, net P/L, win rate, profit factor, average trade, drawdown,
losing streak, account breach/disable/target observation, yearly/session results,
last trade and risk-rejected signals. History has already been examined in previous
experiments; no fresh out-of-sample claim. A losing result is reported unchanged.

No paid data downloads, broker connections or live orders.
