# NY 1.25R paper research adapter — prepared, not enabled

`LucidProNY125ResearchPaper.cs` is a **separate research candidate**. It has
been externally compiled against the installed NinjaTrader assemblies and its
pure policy boundaries have been tested; it has not been compiled within the
running NinjaTrader application, shadow-tested there, or approved for live
orders. It is not installed in the NinjaTrader strategy folder yet.

It retains the existing NY trend entry, 10-minute maximum hold and five-minute
cooldown, changes the target to 1.25R, removes the afternoon cash entry, and
stops new entries for the NY calendar session once realized net session P/L
reaches $300. It uses the existing $250 daily loss budget, $200 cushion reserve,
0.8% balance and 25% usable-cushion sizing limits, loss-streak brake and
maximum five contracts. A gap or slippage may exceed a planned stop loss.

The account gate accepts only exact `SimNY125`, the NY-only mode, MNQ, and a
connection reporting `Mode.Simulation`; shadow mode is the default and paper
orders are off. The ledger, instance lock and event file live beneath the
separate `BotTrade\LucidProNY125ResearchPaper` directory. This adapter is
funded-style and does not stop at the evaluation profit target. Its inherited
ledger also stops on a realized intraday floor breach, which is stricter than
the historical EOD-only simulation. It is not a full prop-firm account model.

## News schedule: manual review required before every trading day

The research window blocks entries 30 minutes before through 120 minutes after
**CPI and Employment Situation/NFP** only. It does not include FOMC or other
releases. The BLS calendar refused automated retrieval in this environment, so
there is **no automatic updater**. The adapter fails closed for new entries if
the reviewed schedule is missing, malformed, for the wrong NY date, in the
future, or older than 18 hours. Existing positions remain managed by their
ordinary exit/protection code. A manually reviewed calendar can still become
outdated if BLS changes a release time; monitor changes and refresh it.

Source: https://www.bls.gov/schedule/news_release/bls.ics or the official BLS
monthly schedule: https://www.bls.gov/schedule/2026/ . Before each session, the
operator must independently check both releases for that New York date.

After reviewing the BLS schedule, the helper requires a separate answer for
each release, and an explicit confirmation. For example, **only if BLS confirms
there are no CPI or Employment Situation releases that day**, from the BotTrade
directory run:

```powershell
.\.venv\Scripts\python.exe .\ninjatrader\review_ny125_news.py --date YYYY-MM-DD --no-cpi --no-nfp --confirmed-bls-review
```

Replace `YYYY-MM-DD` with the reviewed current or next New York date. If a
release is scheduled, replace `--no-cpi` with `--cpi HH:MM` and/or `--no-nfp`
with `--nfp HH:MM`, using **New York local time**. The helper atomically writes
the reviewed file under this adapter's own storage directory. Do not claim a
review happened unless you checked the source. The file expires 18 hours after
the review, even if the session has not finished.

## Installation and supervised first run

1. In Control Center > Accounts, choose **Add Simulation Account**. NinjaTrader
   displays the `Sim` prefix separately: enter `NY125` so the actual name is
   exactly `SimNY125`. Set initial cash to $25,000, a position limit that
   permits five MNQ, and the same confirmed $1 round-trip MNQ commission model.
   Confirm there are no positions or active orders. Do not reset or alter
   `Sim101` or `SimAllDay`.
2. Place the new source in NinjaTrader's `bin\Custom\Strategies` and compile
   through the NinjaScript Editor. Compilation/reloading may affect the running
   NinjaScript environment; choose a suitable time and verify the two existing
   bots afterward. This workspace's external compilation is not a substitute.
3. Review the official schedule and generate the daily file as described
   above. On a one-minute front-month MNQ chart select the ETH trading-hours
   template and the new account. Begin with `Shadow mode=True`,
   `Enable paper orders=False`, `All-day trend entries=False`, and no ledger
   reset. Confirm output shows the correct account, simulation connection,
   fresh calendar and intended signals. The strategy name and file are separate
   from the existing paper bots.
4. Before any paper orders, independently reconcile the $25,000 paper balance,
   flat position, working orders, commission template and account mode. Confirm
   the adapter's fills, exits, session profit stop, and news blocks in shadow
   operation. No live account or live orders are authorized.

The Discord reporter source understands this third account, its separate card,
calendar warnings and profit-stop notices. The two existing reporter processes
do not automatically read this third bot's event file; a third reporter must
be started only after the new bot's event file exists. Existing running
reporters also need a restart to load the updated reporter source.
