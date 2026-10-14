# Trading Bot

A learning project for researching and testing trading strategies.

## First milestone

Load historical price data, simulate a simple strategy,
and report trades and performance.
## Saved research reports

Run from the repository terminal:

```powershell
.\.venv\Scripts\python.exe report.py --window 3 --quantity 1 --commission 1.00 --slippage 0.10
.\.venv\Scripts\python.exe -m unittest -v
```

Each run creates its own outputs/run-... folder containing report.html (open in a browser), result.json, trades.csv, equity.csv and daily.csv. No packages or API key are needed. Use --data PATH for another CSV with strictly increasing ISO timestamps and open/high/low/close columns. Prices must be finite and positive with valid candle ranges.

The included sample data is invented. MGC conversion uses $10 per price point per contract. Commission defaults to an illustrative $1 per side per contract, not a verified fee. Slippage is in price points. The strategy remains long-only SMA crossover with next-open execution.

This first reporting milestone is not a full Lucid account simulator. The drawdown chart samples completed trades only. It does not enforce intrabar loss breaches, EOD trailing thresholds, session flattening, daily limits, or payouts. Daily results use the CSV exit date rather than exchange trading sessions. Open positions remain open; their marked value excludes future exit costs. Do not interpret the report as prop-firm compliance or strategy validation.

## Lucid drawdown audit

Reports now include risk.csv and a risk section in HTML/JSON. The audit starts with $25,000 equity and a $24,000 loss threshold; it raises the threshold from the highest observed end-of-session equity minus $1,000, capped at $25,100. It checks long exposure at the open, execution prices/fees, candle high/low and close. Entry commissions are charged immediately. First threshold touch is a breach.

Timestamps mean candle OPEN time. Naive timestamps are assumed America/New_York. Offset-aware timestamps are converted to that timezone (Windows may require `python -m pip install tzdata`). Sessions change at 18:00 local time. The last available close of a previous session proxies EOD, so missing or incomplete sessions reduce accuracy. High-before-low is a conservative marked-drawdown assumption, not a reconstructed tick path. Exited positions are not exposed to the remainder of the exit candle.

This is an audit, not forced liquidation: the strategy continues after breach and subsequent results are hypothetical. Session flattening, optional DLL, payouts, and actual liquidation fills still need implementation. The threshold displayed at the end is the threshold active during the final observed session; the final incomplete session is not treated as an EOD update.

## Databento historical import

Install with `.\.venv\Scripts\python.exe -m pip install databento==0.87.0`. Set DATABENTO_API_KEY privately in the terminal environment; never commit keys. Run `.\.venv\Scripts\python.exe download_data.py` for an estimate only. Add `--download --max-cost 1` to request candles if the estimate is acceptable. Default request: MGCZ6, 2026-10-05 through 2026-10-06 exclusive, UTC, one-minute bars. Symbol/date availability must be confirmed by the provider response. Estimate limits are local checks, not provider billing guarantees; configure account spending limits too.

CSV plus source metadata are saved under data/databento/. Downloads refuse existing filenames. Timestamps are UTC bar-open times; missing minutes are not filled. Run reports with `report.py --data data/databento/MGCZ6_2026-10-05_2026-10-06_1m.csv --data-label "Databento MGCZ6 one-minute candles"`. This does not fix the outstanding session-flattening and breach-stop limitations in the backtester.

## Account-aware execution

report.py now uses account_backtest.py, while main.py preserves the earlier learning engine. The account engine checks the active loss threshold at the open, after fills/fees, and at the long position's candle low. On breach it exits conservatively at the observed price minus slippage, charges the exit commission and stops permanently. No later trades contribute results. This is an OHLC liquidation assumption, not an actual broker fill or threshold-price guarantee.

New York local cutoff is 16:45, reopening at 18:00; timezone-aware input converts using America/New_York, naive input assumes that zone. Positions close on the first observed cutoff bar open. Use complete one-minute data: missing cutoff bars may delay flattening, and crossing a session boundary with an open position is rejected. Weekends are blocked. Holiday early closes, DLL and payout rules are not implemented. Strategy indicators reset after the blocked period/session boundary. EOD trailing uses the prior session cash balance, capped at $25,100, and threshold touches stop the simulation.
