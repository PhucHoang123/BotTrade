// Standalone policy only: not a NinjaScript strategy and cannot submit orders.
// Integration must obtain a verified cumulative net realized evaluation P/L.
using System;

namespace BotTrade.FlexEvaluation
{
    public static class ProfitGate
    {
        public const decimal Target = 1250m;

        // The caller must persist paused after a target is reached and must
        // recheck the account immediately before submitting any new entry.
        // Existing positions and their protective exits must remain managed.
        public static bool CanSubmitEntry(
            decimal? cumulativeNetRealizedProfit,
            bool accountIdentityVerified,
            bool accountingReconciled,
            bool paused,
            out bool pauseNow,
            out string reason)
        {
            pauseNow = paused;
            if (paused) { reason = "profit_target_paused"; return false; }
            if (!accountIdentityVerified) { reason = "account_not_verified"; return false; }
            if (!accountingReconciled || !cumulativeNetRealizedProfit.HasValue)
            { reason = "realized_profit_unavailable"; return false; }
            if (cumulativeNetRealizedProfit.Value >= Target)
            {
                pauseNow = true;
                reason = "profit_target_paused";
                return false;
            }
            reason = "clear";
            return true;
        }
    }
}
