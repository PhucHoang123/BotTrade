# 25K Flex evaluation profit gate — development only

`FlexEvalProfitGate.cs` is a standalone, tested decision function, not a
NinjaTrader strategy. It does not connect to an account, store state, monitor
fills, send notifications, submit orders, or protect positions. Do not treat
its presence as an operational profit stop.

The requested policy stops new entries at $1,250 cumulative net realized
evaluation profit. Once triggered, a caller must persist the paused state and
reload it on restart; missing or unreconciled data must block new entries.
Existing protective and exit orders must continue to be managed. An operator
must check the Lucid dashboard before any deliberate resumption, because the
40% consistency requirement can mean $1,250 is insufficient for a pass.

The source of cumulative net realized profit, including commissions, must be
verified against the actual evaluation account and Lucid dashboard. A daily
NinjaTrader P/L value cannot be assumed to be lifetime evaluation profit, and
the existing research ledger's assumed commissions do not establish actual
provider accounting. Order fills, delayed commission updates, pending entries,
partial fills, startup reconciliation, disconnects, and durable pause state
need integration tests before deployment. The profit gate must be checked at
the actual entry submission boundary, not only at signal generation.

Existing NY125 research has a $250 realized daily budget, $200 reserve, five
contract cap, and $300 daily profit stop. The purchased 25K Flex has an
independently enforced $600 firm daily limit, according to the user. Its exact
measurement and reset should be checked against the account's provider rules;
the strategy's model is not a substitute. A stop order does not guarantee a
maximum loss. No account, session calendar, commission, or strategy setting
has been changed by this standalone policy.

Run the pure boundary tests from this directory:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\ninjatrader\test_flex_eval_profit_gate.ps1
```
