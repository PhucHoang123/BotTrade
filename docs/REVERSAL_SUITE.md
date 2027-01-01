# MGC strategy research — second batch aimed at a higher hit rate

Prepared October 14, 2026. Copy this document to the implementation/backtest chat.

## Why this batch differs

The user wants a win rate above 50%. The earlier batch's frequent 2R targets were designed around payoff as well as hit rate. Below 50% wins alone does not prove a strategy is unprofitable: 40% wins at +2R versus -1R produces +0.20R per trade before costs. Conversely, 60% wins at +0.5R versus -1R produces -0.10R before costs.

This batch emphasizes price rejection and reversal, with ONE predeclared baseline: a +1R gross price target and -1R initial price stop. Costs make its breakeven win rate higher than 50%. The goal is BOTH >50% net winning trades AND positive net expectancy after costs, not making the win-rate number look attractive. No strategy below has been backtested by the author of this handoff or shown to meet that goal on MGC.

These are eight operational hypotheses, not eight independently proven edges. Several share a reversal mechanism and their results will be correlated. Exact parameter values, clocks and entry triggers are our proposed experiments; citations support the motivation only. Do not sell these as published profitable systems.

## Instructions for the implementation chat

Project: C:\Users\phucm\OneDrive\Documents\SideProjects\BotTrade.
Read README.md, AGENTS.md if any, STRATEGY_SUITE.md, current suite/coverage/engine code, and results from the first batch. Implement independently selectable R13–R20 without overwriting S01–S12 or their variants.

Implement R13, R14, R16 and R17 first. Evaluate one fixed specification each before expanding. Do not change risk profiles to rescue a candidate, optimize stops/targets until one crosses 50%, or combine filters based on the same five-year sample. Preserve the full experiment ledger including failures. No new paid downloads, broker connections or live orders are authorized.

## Shared implementation contract

- Native one-minute data drives fills; completed five-minute bars drive signals unless specified. Source is cached MGC.v.0, UTC timestamps, original unadjusted prices and contract IDs.
- Signal at a bar close can fill only at the following minute's open (same timestamp as the higher-timeframe bar end), with existing adverse slippage/commissions. No fills at the signal bar open or at an assumed closing price. Require the execution minute.
- All clocks are America/New_York unless a strategy explicitly says Europe/London. Bar intervals are [start,end). Prospective fill must remain inside the entry window. Default entry window 07:00–11:00 NY weekdays. Default time stop 45 elapsed minutes, executed at the first observed 1m open at/after the deadline. Flatten before the existing cutoff or earlier verified holiday close.
- ATR14 uses Wilder smoothing with SMA seed; unless specified, freeze ATR from the last completed 5m bar BEFORE the initiating event. Candidate initiation requires adequate warmup and an unchanged contract.
- Long stop rounds down to tick 0.1; short stop rounds up. With actual entry E and stop S, R=abs(E-S). Require valid loss-side stop and R>=0.5*the frozen prior ATR; otherwise skip. This avoids tiny price risks overwhelmed by costs. Existing integer sizing and risk limits may reject the trade too.
- Baseline target is E+R for longs or E-R for shorts; targets round toward entry. Freeze stop/target and R. No partial profit taking, stop widening, averaging down, martingale, trailing stop or discretionary breakeven in this batch.
- One position at a time, at most two filled entries per candidate per NY futures session. Event/range candidates allow one attempt per specific event/direction as stated. Armed states are consumed on a fill or rejected entry and cannot silently retrigger from the same pattern.
- When both stop and target are touched in one minute, keep conservative stop-first execution. Gap stops fill adversely at the open plus slippage. Document target-touch fill assumptions and publication latency limitations.
- Win means COMPLETED trade net dollars >0 after all fees; loss <0, breakeven=0. Report all three counts. Denominator includes every completed trade, including time stops, risk exits and cutoff exits. Report open positions separately; don't hide losers by leaving them unclosed or excluding time exits.
- Preserve existing protections for minute gaps, missing exit bars and contract changes while exposed. Reset setup/indicator history while flat after a gap or roll. Never carry previous-contract levels into new-contract fills. Higher-timeframe data must be same-contract and already available; partial/mixed-contract periods are ineligible.
- Keep the current risk profile and account rules fixed for a comparable protected evaluation. Also report the same clearly labeled fixed-one-contract research evaluation used for the first batch. Do not silently reset breached accounts. A stopped account run does not represent full five-year trading.
- Preserve data exclusions and source-quality flags; report coverage and bias from retrospective complete-window selection. No forward filling absent market prices. Don't automatically classify scheduled closures as missing data.
- Short rules are exact directional mirrors except where explicitly specified. Reject bars that simultaneously satisfy contradictory long and short setups.

## R13 — Failed morning opening-range breakout

Mechanism: fade a breakout only after it actually returns inside a known range. This is the opposite of the original breakout direction, not another breakout filter.

1. Build H/L from all 1m bars opening 08:30–08:45 NY, same contract and eligible coverage.
2. Between 08:45 and 10:30, arm SHORT after a completed 5m close >H+0.1. Save the arm bar and extreme high. Arm LONG after a close <L-0.1 and save extreme low.
3. Within the NEXT three 5m bars, SHORT triggers on first close <H but >L and close<open; LONG triggers on first close >L but <H and close>open.
4. For short stop=max high from arm through trigger +0.1. Long stop=min low over that interval -0.1.
5. Baseline 1R target. Require it to lie inside the original range (short target>=L, long target<=H), otherwise skip. This is a fixed eligibility rule, not an optimized target.
6. Cancel if no re-entry within three bars, if opposite boundary is broken first, at 10:30, or on gap/roll. One attempt per boundary/day. Maximum hold 45m.

## R14 — Confirmed multi-bar shock retracement

Mechanism: avoid blindly fading a large move; require a completed reversal before entry.

1. On each completed 5m bar, examine the three-bar block ending now. Let O0=first open, C2=last close, H=max highs, L=min lows. A=ATR14 from before the block.
2. Shock UP requires C2-O0>=2.5*A and all three bodies positive; shock DOWN requires O0-C2>=2.5*A and all bodies negative. Arm only while flat.
3. For UP, freeze H/L and wait up to three subsequent 5m bars for first close <=H-0.25*(H-L), below previous close, but still >L. Trigger short. DOWN mirrors using L+0.25*(H-L) and higher close.
4. Short stop=max high from the initiating block through trigger +0.1; long stop=min low -0.1.
5. Target 1R. Require target not to go beyond O0 in the reversal direction: short target>=O0; long target<=O0. Otherwise skip.
6. Cancel on a close that completes full retracement to/beyond O0 before a valid fill, after three trigger bars, gap/roll, or entry-window end. Consume the shock; no overlapping rearming until its state ends. Max hold 45m.

## R15 — Volume-climax rejection wick

Mechanism: unusually large activity combined with a rejection, not volume alone. We cannot prove order-flow exhaustion from OHLCV; this is a proxy.

1. At a 5m close, compare its volume to the median volume of the PRIOR 60 eligible 5m bars and its true range to frozen prior ATR14.
2. Require volume>=2*prior median, median>0, true range>=2*ATR, and H>L.
3. Arm short if upper wick H-max(O,C)>=0.5*(H-L) and C<=L+0.4*(H-L). Arm long if lower wick min(O,C)-L>=0.5*(H-L) and C>=L+0.6*(H-L).
4. On the NEXT completed 5m bar only, short triggers if close<climax close AND high<=climax high. Long mirrors. Otherwise cancel.
5. Stop beyond the climax extreme by 0.1; 1R target; max hold 30m. One entry per climax event. Use only the shared 07:00–11:00 window.

## R16 — Abnormal prior-session move reversal

Mechanism: a large completed-session move may reverse next session, but published gold contrarian trading evidence is mixed. This is a hypothesis, not a replication of a proven result.

1. Use NY futures-session bars, not UTC daily. Need the prior completed session plus 20 earlier eligible completed sessions, all within the current unchanged contract. No mixed-contract returns.
2. For each session, x=close/open-1 (within-session return). Compute population mean mu and standard deviation sigma of the 20 sessions BEFORE the prior session. Require sigma>0.
3. Prior-session abnormal UP if x_prev>mu+2*sigma; abnormal DOWN if x_prev<mu-2*sigma. Decide only after that session is complete.
4. On the following session during 07:00–09:00 NY, after at least one completed 5m bar since 07:00, short on first bar with C<O AND C<previous bar low for abnormal UP. Long mirrors C>O and C>previous high for abnormal DOWN.
5. Stop 1*ATR14(5m) from actual fill; target 1R; maximum hold 60m. Only one entry per day.
6. Report sample loss from requiring 21 same-contract sessions. Do not loosen it by computing returns through an unadjusted contract jump.

## R17 — Low-efficiency repeated range-edge rejection

Mechanism: fade an established oscillating price path, rather than fade an ongoing trend.

1. At a completed 5m signal bar t, calculate boundaries H/L using ONLY the previous 12 5m bars. A=frozen ATR14 before t. Require H-L>=2*A and <=5*A.
2. Efficiency ratio uses the 12 price changes ending at t-1: ER=abs(C[t-1]-C[t-13])/sum(abs(C[i]-C[i-1]),i=t-12..t-1). Require nonzero denominator and ER<=0.25.
3. Require at least two prior lower-edge touches with low<=L+0.15*A, separated by at least three bar indices, for a long. For short, prior highs>=H-0.15*A with same separation.
4. Long trigger: signal low<=L+0.15*A, close>=L+0.30*A, close>open, and signal low>=L-0.25*A. Short mirrors upper edge. Reject a signal bar touching both edge zones.
5. Long stop=min(signal low,L)-0.1; short stop=max(signal high,H)+0.1. Target 1R must be on the near side of range midpoint (long target<=midpoint, short target>=midpoint), otherwise skip.
6. Maximum hold 45m. One attempt per edge/session. This may have few trades; report that outcome instead of silently broadening the range criteria.

## R18 — Late-morning reversal after an efficient expansion

Mechanism: a directional morning becomes eligible for a later reversal only after a structural failure. Do not fade it merely because it moved a lot.

1. At 10:30 NY, freeze all 5m bars opening 08:30–10:30 (24 bars), same contract and complete under the recorded policy. O=08:30 open, C=10:25 bar close. A=ATR14 from before 08:30.
2. Morning UP requires C-O>=3*A and path ER>=0.70; DOWN mirrors. ER numerator=abs(C-O); denominator=sum(abs(C_i-C_previous)), with the first previous value O and subsequent previous 5m closes.
3. In 10:30–12:00, short after a completed 5m close breaks below the lows of the PRIOR three 5m bars and close<open; long mirrors for morning DOWN.
4. Short stop=max high of trigger and prior three 5m bars+0.1; long stop=min lows-0.1. Target 1R; maximum hold 45m; one entry/day.
5. This explicitly extends the research entry window beyond the earlier 11:00 default. Keep account risk limits unchanged and label this clock difference in results.

## R19 — LBMA PM auction-clock failed impulse

Mechanism: test rejection around a gold-specific benchmark clock. Auction timing is documented, but a profitable reversal is not. The actual auction can last beyond its start; a fixed interval is only a clock proxy.

1. Use Europe/London local time. Build pre-window H/L from 14:30–15:00 1m candles (30 required, same contract). The benchmark auction is scheduled to start at 15:00 London time.
2. During 15:00–15:15, arm short when a completed 5m close >H+0.1, or long when close<L-0.1.
3. Within the next TWO 5m bars and with prospective entry before 15:30, short triggers on close back below H but above L, close<open. Long mirrors.
4. Stop beyond the maximum/minimum extreme from arm through trigger plus/minus 0.1. Baseline 1R target must lie within the pre-window range; otherwise skip. Maximum hold 30m; one entry/day.
5. We do not require benchmark-price data or claim fills at the auction price. No licensed LBMA price feed is included. Distinguish NY/London DST mismatch weeks and overlapping US news; do not invent news exclusions.

## R20 — CPI/NFP failed-release impulse (conditional on calendar availability)

Mechanism: test an observed failed price response after a known scheduled release; no macro surprise or consensus forecasts are assumed.

1. This candidate needs verified historical BLS CPI and Employment Situation publication dates/times for 2021–2026. Do not substitute 'first Friday' or assume every date is regular. Use official archives and preserve provenance, postponements and timestamps. If a complete verified calendar isn't available without payment, mark this candidate NOT RUN; never invent event dates.
2. Let T=actual scheduled publication timestamp from that calendar. Build a pre-release high H, low L and baseline close P from [T-15m,T), using eligible same-contract 1m bars.
3. At T+5m, UP impulse if the completed [T,T+5m) close>H+0.1; DOWN if <L-0.1. Freeze the impulse extreme. Do not enter during the initial five minutes.
4. By T+20m, short on first completed 5m close<H but >L following UP; long mirrors following DOWN. Require reversal-direction candle body and prospective next-minute fill no later than T+20m.
5. Short stop=max high from T through trigger+0.1; long stop=min lows-0.1. Target 1R, max hold 30m, one trade/event. Record P for analysis but do not assume an exit at P.
6. Keep this separate from price-only candidates. Baseline assumed slippage may severely understate event costs. Diagnostic runs must include +0.2 and +0.5 POINTS additional adverse slippage per side, labeled model stress rather than observed spreads. No live deployment based only on these event simulations.

## Evaluation and acceptance report

1. First audit why the earlier batch fell below 50%: distinguish target exits, stop exits, time exits, costs changing small gross wins to net losses, missing-window exclusions, and risk sizing that prevents entries. Preserve original outcomes; no rewriting them into successes.
2. Baseline exactly the above 1R specification, unchanged account risk profile and costs. Do not sweep targets or mix multiple entry filters in the first pass. R13/R14/R17/R19 can reject entries if structural room is insufficient; report these rejects.
3. Reuse existing chronological development/validation structure. The five-year data has already been viewed and repeatedly used; don't relabel its final year an untouched holdout. Where no genuinely fresh period remains, report validation as reused research and seek future paper-trading evidence.
4. Initial screening target: net win rate>50% AND positive net expectancy in a predefined validation period, with more than a handful of trades. Report Wilson 95% intervals for net win rate plus a session-block bootstrap interval; correlated trades make the binomial interval optimistic. Fewer than 100 validation trades is explicitly low-sample, not automatically a reject or proof of success.
5. Report profit factor, average winner/loss, expectancy in R after costs, marked drawdown, worst day, longest loss streak, trades/year, time coverage, costs, data exclusions, risk skips and protected-account stop/breach. Do not rank on win rate alone. Report breakevens and uncertain/unclosed exposures.
6. Use day/session bootstrap for expectancy/drawdown uncertainty and report all candidate counts. Test chronology and no-look-ahead: future data alterations must not change earlier signals; unfinished higher-timeframe bars and post-release data must not leak into event decisions.
7. Stress all price-only candidates at existing baseline slippage plus 0.1 and plus 0.2 POINTS per side; keep cost scenarios separate, never pick the most flattering. R20 has extra event stress as above. Trade-suppression and risk stops are part of account results, not strategy profit.
8. Optional later experiment ONLY if the user requests: target 0.75R with the same initial stop, independently counted. Gross breakeven is then 1/(1+0.75)=57.14%, higher after fees/slippage. A target of 0.5R needs 66.67% before costs. Smaller targets do not create an edge or guarantee a higher observed win rate.
9. Final table: candidate/version | completed trades | net win rate with CI | avg win | avg loss | net expectancy R | net P/L | profit factor | marked DD | account survival/stop | coverage/exclusions | assessment. Explicitly mark NOT RUN, INVALID DATA, INCONCLUSIVE and REJECTED rather than omitting them.
10. If none passes, say so. The next research direction may require different markets, additional covariates or different time horizons. Do not generate endless parameter variants of the same MGC sample and call the top one validated.

## Sources and what they do—and do not—establish

- Smales (2015), [Asymmetric volatility response to news sentiment in gold futures](https://research-repository.uwa.edu.au/en/publications/asymmetric-volatility-response-to-news-sentiment-in-gold-futures/). The author repository reports initial overreaction and subsequent reversal linked to news sentiment. Motivates examining conditional rejection; our price-only R14/R15 and scheduled-event R20 are NOT replications, and price candles contain no news sentiment.
- Caporale & Plastun (2021), [Gold and oil prices: abnormal returns, momentum and contrarian effects](https://link.springer.com/article/10.1007/s11408-021-00380-w). Supports investigating next-day contrarian patterns, but the study uses a different data source/session convention and its gold contrarian simulation does not establish robust superiority over random trading. R16 is explicitly a new adaptation, not a proven 60% MGC method.
- Iwatsubo, Watkins & Xu, [Intraday seasonality in efficiency, liquidity, volatility and volume](https://www.rieti.go.jp/jp/publications/dp/17e120.pdf). Studies gold/platinum intraday market characteristics across sessions. Motivates separate clock/regime analysis; does not prove R17/R18 have a profitable hit rate.
- [LBMA official daily auction explanation](https://www.lbma.org.uk/prices-and-data/about-lbma-daily-auction-prices). Confirms gold benchmark auctions at 10:30 and 15:00 London local time. Only the schedule is sourced; R19's rejection rule is our proposed hypothesis.
- [BLS CPI release schedule](https://www.bls.gov/schedule/news_release/cpi.htm) and [Employment Situation schedule](https://www.bls.gov/schedule/news_release/empsit.htm). Official event-calendar starting points; the present schedule alone is not a complete five-year archive.
- [Bailey et al., The Probability of Backtest Overfitting](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf). Repeated selection across many models requires caution; expanding the search does not create fresh validation data.

No source establishes these exact recipes as profitable, 50%+ hit-rate MGC algorithms. That must be measured with transparent fills, costs, exclusions and independent validation.
