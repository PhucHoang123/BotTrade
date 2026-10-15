# MGC strategy research handoff — 12 testable candidates

Prepared October 14, 2026. Paste this entire document into the implementation chat.

## Task for the implementation chat

Work in C:\Users\phucm\OneDrive\Documents\SideProjects\BotTrade.
Read README.md, AGENTS.md if present, ICT_STRATEGY.md, and the current engines/tests first.
Implement the candidates below incrementally as independent selectable strategies. Preserve existing strategies and risk settings. Run meaningful tests and backtests yourself when the environment allows; never claim execution without evidence. No broker connection, live orders, additional paid data, or automatic account resets are authorized.

These are RESEARCH HYPOTHESES, not proven MGC edges. The exact clocks, thresholds, stops, targets and parameter values below are proposed experimental definitions, not published profitable systems. Educational indicator explanations and academic trend research motivate the families; neither validates these intraday recipes. Report losing and rejected candidates as prominently as winners.

Start with S01, S03, S04 and S07. They cover distinct mechanisms with relatively few moving parts. Add the remaining eight in small batches. Do not combine candidates, optimize parameters, add filters, or change account risk limits in the initial comparison. Document a proposed implementation choice if a rule is impossible to execute as specified.

## Available data and scope

UTC request: [2021-10-14T00:00:00Z, 2026-10-14T00:00:00Z).
Dataset GLBX.MDP3, continuous symbol MGC.v.0, original unadjusted prices.
Minute cache: data/databento/MGC_v_0_20211014_20261014/candles.csv.
Prepared interval inventory: data/databento/MGC_mtf_20211014_20261014/prepared-20261014T235124255739Z/inventory.csv.
Available selected intervals: 5m, 15m, 30m, 1h, 4h, native UTC daily, session daily, session monthly, session yearly. Native hourly/daily DBNs and the original minute DBN are preserved.
Execute on native one-minute candles even when signals use larger bars. The daily session is [18:00 previous calendar day, 18:00 labeled date) America/New_York. Native UTC daily is different; do not substitute it.

Known limitations: 13 provider dataset-level degraded dates; 2,322 minute gaps with both endpoints in the same London/NY window; 25 contract changes. These counts are not proof of instrument-specific corruption. All six yearly bars and some session daily/monthly bars mix contracts; do not use their raw cross-contract differences as returns. Cross-schema hourly/daily OHLCV reconciliation matched minute aggregation, but this does not establish tick completeness.

## Shared deterministic rules

### Time, indicators and fills

- All intervals are half-open [start,end). All NY clocks use IANA America/New_York. Only S02 uses Europe/London for its range/entry clocks. Never use fixed UTC offsets.
- Signals use completed candles and completed higher-timeframe bars only. Join higher-timeframe values backward by available_at, never by bar_start. available_at=bar_end is an earliest completion bound, not actual measured feed arrival; record this assumption.
- Unless explicitly specified otherwise, evaluate signals at 5m closes and enter at the first available 1m open at that close boundary, applying adverse slippage. That timestamp is the next bar, not the signal candle's open. Reject a missing required execution minute rather than jumping across a gap.
- EMA(n): seed with SMA of first n closes, then alpha=2/(n+1). ATR14: Wilder smoothing, seeded with 14 true ranges; true range=max(H-L, abs(H-prevClose), abs(L-prevClose)). RSI2: Wilder average gain/loss over two changes; RSI=50 for both zero, 100 for zero loss with positive gain, 0 for zero gain with positive loss. BB20: SMA20 +/-2 population standard deviations (ddof=0). No signals before full warmup.
- Prior highs/lows/channels EXCLUDE the current signal candle. Slopes compare the last completed indicator value to its value five completed bars earlier unless otherwise specified.
- Indicator history can span sessions within one unchanged contract, except session VWAP and range states that explicitly reset. Missing required signal bars or contract changes reset indicator/setup history. Reject gaps or rolls while exposed under the current strict execution model; log the affected run/time and do not fabricate fills.
- A contract change invalidates previous-contract levels, ranges, VWAP and pending entries. Prior-session references are eligible only if both sessions use the same contract. Require warmup again.
- OHLC aggregation cannot classify every absent minute as a data outage. Preserve uncertainty flags. If using the project's retrospective complete-window filter, label the selection bias, exclusions and lost coverage; do not advertise that filter as a live signal.
- Reject partial input/period bars and mixed-contract higher-timeframe bars for signals. For unobserved-source flags, retain the current explicitly documented eligibility policy; do not delete every session bar just because scheduled closures exist. Explain any unresolved completeness assumption.
- Tick size 0.1 point, $10 per full price point per MGC contract. Round long stops down/short stops up to tick; round long targets down/short targets up. Use existing commissions/slippage assumptions unchanged and print them.
- Record signal time, source-bar availability, fill time, instrument ID, planned stop/target, actual quantity, reason for entry/exit, fees, MAE/MFE where identifiable, and skipped entries.

### Stops, targets and eligibility

- For a long: entry fill E, initial stop S<E, initial price risk R=E-S. For a short: S>E and R=S-E. Reject nonpositive risk or entries whose opening gap invalidates the setup. Recalculate R and target from ACTUAL fill. Freeze R thereafter.
- Fixed 2R target means E+2R long / E-2R short. Stops and targets become active after the fill; evaluate using the 1m engine, not higher-timeframe highs/lows before entry.
- Stop gaps fill at the adverse opening price plus adverse slippage, not magically at the stop. If stop and target are both reachable in one minute and order is unknown, use the current conservative stop-first convention. A target touch is an assumed fill without order-book evidence; document it.
- Mean/indicator exits are close-time signals executed next 1m open; they are NOT assumed fills at the indicator value.
- One position at a time, no pyramiding, averaging down or martingale. Limit two filled entries per strategy per NY session; one per direction for range/level strategies. Independent strategies are tested in separate runs, not simultaneously in one account.
- All positions flat by 16:45 New York or earlier documented holiday close; entry windows may be shorter. For signals formed at the entry-window boundary, accept only if the prospective fill time is inside the entry window. Default time stop 90 elapsed minutes from entry unless overridden. Time stops fill at the first 1m open at/after the deadline; reject unobserved deadline exposure.
- Keep existing protected risk sizing/daily stop/account buffer unchanged in account-mode comparisons. If the existing risk engine cannot attach its controls to a new strategy, refactor common execution/risk behavior without changing numerical policy. Test equivalence first. Never force a contract when one MGC cannot fit the budget.
- An account breach/protective permanent stop ends that account run. Do not call its truncated results full five-year strategy performance. A separate explicitly labeled fixed-one-contract research simulation may continue without account limits; its P/L does not represent a survivable Lucid account. Do not silently reset balances.

## Candidate specifications

Short rules are the exact directional mirror of long rules unless an exception is stated. Default entry window for S03–S08 and S12: 07:00–11:00 NY on weekdays. Default maximum hold: 90 minutes.

### S01 — New York 08:30 opening-range breakout

Hypothesis: a defined morning range can precede directional expansion. 08:30 is a chosen research clock, not the market's sole official opening.
- Build high H and low L from all 1m bars opening 08:30–08:45 NY. Require all 15 bars, one contract.
- From 08:45 to 11:00, first completed 5m close >H+0.1 triggers long; <L-0.1 triggers short.
- Long stop at (H+L)/2, target 2R. Short mirrors. Skip if midpoint is not beyond the actual fill on the loss side.
- Require the previous completed 5m close not already beyond the same boundary; one breakout entry per direction per session. Max hold 90m.

### S02 — London opening-range breakout

Hypothesis: test expansion following the London clock rather than assuming the NY opening effect transfers.
- Build H/L from all 1m opens 08:00–08:30 Europe/London; require all 30 bars and one contract.
- First 5m close >H+0.1 long, <L-0.1 short; entry window 08:30–10:30 Europe/London.
- Stop at range midpoint; fixed target 2R; 90m time stop; one entry per direction.
- Europe/London vs America/New_York DST transition weeks must be explicitly tested. This is a separate strategy, not a tuning variation hidden inside S01.

### S03 — Donchian channel breakout

Hypothesis: short-term directional persistence after leaving a recent trading channel.
- Signal timeframe 15m. H=max high of previous 20 completed 15m bars; L=min low of same bars.
- Long when current close >H+0.1 and previous close <=its own prior-channel upper boundary. Short mirrors lower boundary.
- Freeze ATR14 from signal close. Stop 1.5 ATR from actual fill; fixed target 2R; time stop 180m.
- No trailing stop in v1. Report the number of signals skipped because full 20-bar and ATR warmup was unavailable.

### S04 — Hourly trend with five-minute EMA pullback

Hypothesis: pullbacks may provide entries in an established larger-timeframe trend.
- Long bias: latest completed 1h close >1h EMA50, and EMA50 >its value five 1h bars ago. Short bias mirrors.
- On 5m, long signal when previous close <=previous EMA20, current close >current EMA20, current low <=current EMA20, and hourly long bias holds.
- Long stop=min low of the signal bar and previous two completed 5m bars minus 0.1. Short uses max highs plus 0.1.
- Fixed 2R target, time stop 120m. Do not add an EMA crossover, VWAP or extra momentum filter.

### S05 — Session VWAP reclaim with hourly trend

Hypothesis: a return above an intraday volume-weighted reference may mark trend continuation.
- Approximate bar VWAP from native 1m typical price P=(H+L+C)/3 and volume: sum(P*V)/sum(V). Reset at 18:00 NY and on roll. This is a bar-based proxy, not true trade-by-trade VWAP; skip zero cumulative volume.
- Use 5m close snapshots. Long: previous close <=previous VWAP, current close >current VWAP; latest completed 1h close >EMA50 and EMA50 slope positive. Short mirrors.
- Stop 1 ATR14(5m) from actual fill; fixed 2R target; 90m time stop.
- Require at least 60 observed 1m bars since VWAP reset; flag coverage quality instead of assuming missing volume is zero.

### S06 — Session VWAP deviation reversion

Hypothesis: sufficiently extended intraday prices sometimes revert toward a volume-weighted reference.
- Use S05's approximate VWAP and volume-weighted standard deviation sigma=sqrt(max(sum(V*P^2)/sum(V)-VWAP^2,0)); reset identically. Require >=60 observed bars and sigma>0.
- At 5m closes, z=(C-VWAP)/sigma. Long if prior z<-2 and current -2<=z<-1. Short if prior z>2 and current 1<z<=2.
- Long initial stop=min low of signal and prior two 5m bars minus 0.1; short mirror. Initial target fixed 2R.
- Additional mean exit: long signal when a 5m close >=current VWAP; short when <=VWAP; execute next 1m open. Earliest of stop, target, mean exit, 60m time stop or session cutoff wins under known ordering.
- Record as mean reversion, not combine with S05's hourly trend filter.

### S07 — Bollinger Band re-entry mean reversion

Hypothesis: a failed extension outside recent volatility bands can revert toward the mean.
- 5m BB20. Long when prior close <prior lower band, current close >=current lower band AND current close <current SMA20. Short mirrors upper band, closing above SMA20.
- Stop at two-bar minimum low minus 0.1 (long) or maximum high plus 0.1 (short).
- Fixed 2R target plus mean exit at a completed 5m close crossing/touching SMA20; next-open fill for mean exit. Maximum hold 60m.
- No low-ADX or trend filter in baseline; a future filter is a new counted experiment.

### S08 — Bollinger squeeze breakout

Hypothesis: volatility compression followed by a range expansion may favor continuation rather than reversion.
- Signal timeframe 15m; BB20 width W=(upper-lower)/SMA20.
- Prior bar must have width <=20th percentile of the 100 width values preceding that prior bar (exclude prior and current width). Percentile uses linear interpolation. Require complete warmup.
- Long if current width >prior width, current close >the PRIOR bar's upper band, and prior close <=prior upper band. Short mirrors prior lower band.
- Stop 1 ATR14(15m) from actual fill; target 2R; maximum hold 180m.
- Do not retroactively select the tightest squeeze in a later window.

### S09 — Previous-session high/low breakout

Hypothesis: established prior-session extremes can identify expansion levels.
- Obtain previous eligible completed NY futures-session H/L, same contract as current session. Use only information available after that session's end. Exclude a prior session with unresolved coverage under the documented eligibility policy; do not use partial/mixed bars.
- Entry window 07:00–11:00 NY. First 5m close >H+0.1 long, <L-0.1 short; prior close must be on the non-breakout side.
- Stop 1 ATR14(5m) from actual fill; target 2R; max hold 120m; one entry per boundary per session.

### S10 — Previous-session failed breakout / sweep reversal

Hypothesis: a rejected break of a known extreme can reverse rather than continue.
- Same prior-session reference requirements as S09.
- Long: signal 5m low <L-0.1, close >L, and close >open. Short: high >H+0.1, close <H, close <open.
- If the same bar breaches BOTH prior-session extremes, reject as ambiguous.
- Long stop=signal low-0.1; short stop=signal high+0.1; target 2R; max hold 90m. Entry window 07:00–11:00 NY; one entry per boundary.
- No vague order-block or discretionary sweep classification: only these numerical rules.

### S11 — Narrow-range session breakout (NR7-inspired)

Hypothesis: a compressed prior session may precede an expanded following session.
- Use seven prior eligible completed session bars, single unchanged contract throughout. Prior session qualifies if its H-L is strictly less than the range of EACH of the six sessions before it. Ties do not qualify.
- On the next session, entry window 07:00–11:00 NY. First completed 5m close >prior H+0.1 long, <prior L-0.1 short; prior close must be on the non-breakout side.
- Stop at prior-session midpoint; fixed 2R target; max hold 180m; one entry per direction.
- The signal-day session range cannot enter its own NR7 qualification.

### S12 — RSI2 pullback in an hourly trend

Hypothesis: a brief momentum reversal within a larger trend can identify a pullback entry.
- Long bias: latest completed 1h close >EMA50 and EMA50 slope positive. Short mirrors.
- 5m RSI2: arm long when RSI2<10 while long bias holds. Within the next THREE 5m bars, trigger on first RSI2 cross above 20 while bias still holds. Short arms >90 and triggers cross below 80. Expire after three bars, bias loss, gap, roll or session boundary. Consume the armed setup on fill or invalid entry; do not repeat it.
- Long stop=min low over the arming bar through trigger bar minus 0.1; short mirror maximum plus 0.1.
- Target 2R; maximum hold 60m. No discretionary divergence interpretation.

## Implementation and evaluation requirements

1. Preserve numerical specifications in versioned strategy configs. Indicator formulas, state expiry and clock assumptions need deterministic tests; integration tests must check next-open fills, shorts, costs, simultaneous touches, DST, roll resets, missing data and bar availability.
2. Prove a no-look-ahead property: altering candles after a decision time must not change earlier signals/fills. Changing an unfinished higher-timeframe candle must not leak into prior decisions.
3. First run baseline specs once with the same input eligibility, costs and risk policies. Record all attempted candidates and failures in an experiment ledger. Do not quietly remove insufficient-trade or unprofitable strategies.
4. Suggested chronological design: development [2021-10-14,2024-10-14), validation [2024-10-14,2025-10-14), holdout [2025-10-14,2026-10-14), all UTC. Check the existing chat/results first: if holdout results have already been inspected, it is NOT untouched. Label prior exposure and reserve future paper trading/new data for genuine fresh validation. No parameter changes after viewing final holdout.
5. If tuning is later authorized, use small predeclared grids and rolling/expanding time splits, with sufficient warmup and no overlapping-trade leakage. Never random-split candles. Count correlated variants and failed trials when assessing selection bias.
6. Report two clearly separate evaluations: (A) constant-one-contract research results, with no account-resets fiction, and (B) unchanged protected 25K account simulation, stopping at its actual breach/protective stop. Current risk architecture may require refactoring to share controls; do not tune risk by strategy to make survival look better.
7. Run execution sensitivity with the baseline commission and adverse slippage of 0.1/0.2/0.3 points per side as separately labeled diagnostic scenarios; do not change the stored default or pick the most favorable cost assumption. If baseline differs, print the discrepancy before running scenarios.
8. Report total and per development/validation/holdout segment; year/month; long/short; London/NY where applicable; accepted and rejected windows; provider-quality exposure; and contract transitions. Do not overinterpret sparse yearly/monthly bars as independent evidence.
9. Metrics table: strategy ID/version, signal timeframe, date coverage, trades, net P/L, win rate, profit factor, average net trade, expectancy in frozen initial-risk R, marked max drawdown, worst day, longest losing streak, exposure, fee/slippage totals, skipped-risk entries, rejected-data windows, account breach/protective stop time, last processed timestamp and days actually processed.
10. Use block bootstrap by trading day/session for uncertainty where practical; report low sample counts. The top row in a 12-strategy search is not automatically statistically persuasive. Compare to the existing SMA and ICT baselines under the SAME execution/coverage conditions; include a no-trade zero-P/L reference.
11. Final handoff: concise comparison table, links to local HTML/CSV/JSON artifacts, unresolved model/data issues, and a recommendation to reject, retain for validation, or paper test. Do not deploy or promise a profitable bot.

## Evidence and source boundaries

These links support concepts, not the specific parameter recipes above:

- [AQR / Moskowitz, Ooi and Pedersen — Time Series Momentum](https://www.aqr.com/Insights/Research/Journal-Article/Time-Series-Momentum): research on trend persistence across futures/forwards at much longer horizons. It does not validate a 5m MGC strategy, any listed stop/target, or prop-firm survival.
- [Charles Schwab — The Ins and Outs of a Swing Trade](https://www.schwab.com/learn/story/ins-and-outs-swing-trade): educational examples of trend, support/resistance bounces, breakout entries, and stop execution risk. The intraday MGC adaptations here are proposed experiments.
- [Fidelity — Bollinger Bands](https://www.fidelity.com/learning-center/trading-investing/technical-analysis/technical-indicator-guide/bollinger-bands): volatility-band concept underlying the deliberately separate reversion and compression-breakout hypotheses.
- [Fidelity — Average True Range](https://www.fidelity.com/learning-center/trading-investing/technical-analysis/technical-indicator-guide/atr): volatility measurement used to define some risk distances; ATR is not a directional forecast.
- [Fidelity — Technical Indicator Guide](https://www.fidelity.com/learning-center/trading-investing/technical-analysis/technical-indicator-guide): indicator references; parameters and operational rules in this handoff are independently specified.
- [Bailey, Borwein, Lopez de Prado and Zhu — The Probability of Backtest Overfitting](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf): selecting among many backtested alternatives creates substantial overfitting concerns. Keep an experiment ledger and separate validation from selection.

VWAP recipes use an explicitly defined candle-price approximation because this project has bars, not tick-by-tick trades. ORB, session sweep and NR7 specifications are engineering hypotheses, not claims of results from these sources. News, order-flow imbalance, footprint absorption and cross-asset pairs strategies are deferred: the current dataset alone cannot faithfully implement them.
