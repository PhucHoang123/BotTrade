// LucidProNY125ResearchPaper.cs
// NinjaTrader 8.1 strategy for forward-only local simulation observation.
// This file intentionally has no live-account path.

#region Using declarations
using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.ComponentModel.DataAnnotations;
using System.Globalization;
using System.IO;
using System.Linq;
using NinjaTrader.Cbi;
using NinjaTrader.Core;
using NinjaTrader.Data;
using NinjaTrader.NinjaScript;
#endregion

namespace NinjaTrader.NinjaScript.Strategies
{
    /// <summary>
    /// Pure policy functions kept public so the important sizing boundaries can
    /// be parity-tested without sending an order.
    /// </summary>

    /// <summary>Fresh, explicitly reviewed CPI/NFP schedule; missing means no entry.</summary>
    public static class NY125NewsPolicy
    {
        public static bool CanEnter(DateTime signalEt, DateTime nowUtc, string path, out string reason)
        {
            reason = "calendar_invalid";
            try
            {
                if (nowUtc.Kind != DateTimeKind.Utc || !File.Exists(path))
                { reason = "calendar_missing"; return false; }
                FileInfo info = new FileInfo(path);
                if (info.Length <= 0 || info.Length > 16384)
                { reason = "calendar_invalid"; return false; }
                string[] lines = File.ReadAllLines(path);
                var fields = new Dictionary<string, string>(StringComparer.Ordinal);
                var events = new List<string>();
                foreach (string raw in lines)
                {
                    string line = raw.Trim();
                    if (line.Length == 0) continue;
                    int at = line.IndexOf('=');
                    if (at <= 0) return false;
                    string key = line.Substring(0, at);
                    string value = line.Substring(at + 1);
                    if (key == "event") events.Add(value);
                    else
                    {
                        if (fields.ContainsKey(key)) return false;
                        fields.Add(key, value);
                    }
                }
                if (fields.Count != 4 || !fields.ContainsKey("schema")
                    || !fields.ContainsKey("for_date") || !fields.ContainsKey("verified_utc")
                    || !fields.ContainsKey("reviewed") || fields["schema"] != "1"
                    || fields["reviewed"] != "CPI,NFP") return false;
                DateTime day;
                if (!DateTime.TryParseExact(fields["for_date"], "yyyy-MM-dd", CultureInfo.InvariantCulture,
                        DateTimeStyles.None, out day) || day.Date != signalEt.Date)
                { reason = "calendar_wrong_date"; return false; }
                DateTime verified;
                if (!DateTime.TryParseExact(fields["verified_utc"], "yyyy-MM-ddTHH:mm:ssZ",
                    CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal | DateTimeStyles.AdjustToUniversal,
                    out verified)) return false;
                if (verified > nowUtc.AddMinutes(1) || nowUtc - verified > TimeSpan.FromHours(18))
                { reason = "calendar_stale"; return false; }
                TimeZoneInfo eastern = TimeZoneInfo.FindSystemTimeZoneById("Eastern Standard Time");
                DateTime signalUtc = TimeZoneInfo.ConvertTimeToUtc(DateTime.SpecifyKind(signalEt, DateTimeKind.Unspecified), eastern);
                var seen = new HashSet<string>(StringComparer.Ordinal);
                foreach (string item in events)
                {
                    string[] parts = item.Split('|');
                    DateTime release;
                    if (parts.Length != 2 || (parts[0] != "CPI" && parts[0] != "NFP")
                        || !seen.Add(item) || !DateTime.TryParseExact(parts[1], "yyyy-MM-ddTHH:mm:ssZ",
                            CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal | DateTimeStyles.AdjustToUniversal,
                            out release) || TimeZoneInfo.ConvertTimeFromUtc(release, eastern).Date != day.Date)
                        return false;
                    if (signalUtc >= release.AddMinutes(-30) && signalUtc <= release.AddMinutes(120))
                    { reason = "news_window"; return false; }
                }
                reason = "clear"; return true;
            }
            catch (Exception) { reason = "calendar_unreadable"; return false; }
        }
    }

    public static class NY125PaperPolicy
    {
        public const double StartingBalance = 25000.0;
        public const double InitialFloor = 24000.0;
        public const double TrailingDistance = 1000.0;
        public const double FloorCap = 25100.0;
        public const double PassTarget = 26250.0;
        public const double Reserve = 200.0;
        public const double DailyLossLimit = 250.0;
        public const double EquityFraction = 0.008;
        public const double UsableFraction = 0.25;
        public const double CashMinimumRoom = 250.0;
        public const double CashEmergencyStopDollars = 250.0;
        public const double MnqPointValue = 2.0;
        public const double EntrySlippagePoints = 0.25;
        public const double ExitSlippagePoints = 0.25;
        public const double PerSideCommission = 0.50;
        public const double RoundTripCommission = 2.0 * PerSideCommission;
        public const int MaximumContracts = 5;
        public const double BaseRawVolumeThreshold = 0.60;
        public const double FrozenCandidateVolumeThreshold = 1.0;
        public const string StandardPaperAccount = "SimNY125";
        public const string AllDayPaperAccount = "SimAllDay";

        public static bool ProfitStopReached(double cash, double sessionStartCash)
        {
            if (Double.IsNaN(cash) || Double.IsInfinity(cash) || Double.IsNaN(sessionStartCash) || Double.IsInfinity(sessionStartCash))
                throw new ArgumentOutOfRangeException("Account amounts must be finite.");
            return cash - sessionStartCash >= 300.0 - 1e-9;
        }

        public static double TrendTarget(double fill, double stop, int side, double tickSize)
        {
            if ((side != 1 && side != -1) || tickSize <= 0
                || new[] { fill, stop, tickSize }.Any(x => Double.IsNaN(x) || Double.IsInfinity(x))
                || (fill - stop) * side <= 0) throw new ArgumentOutOfRangeException("Invalid target inputs.");
            double target = fill + side * 1.25 * (fill - stop) * side;
            return (side > 0 ? Math.Floor(target / tickSize + 1e-10)
                : Math.Ceiling(target / tickSize - 1e-10)) * tickSize;
        }

        public static double CeilHalfDollar(double value)
        {
            if (Double.IsNaN(value) || Double.IsInfinity(value) || value < 0)
                throw new ArgumentOutOfRangeException("value");
            return Math.Ceiling(value * 2.0 - 1e-12) / 2.0;
        }

        public static double PlannedTrendLoss(int side, double signalClose, double structuralStop)
        {
            if (side != 1 && side != -1)
                throw new ArgumentOutOfRangeException("side");
            double plannedEntry = signalClose + side * EntrySlippagePoints;
            double entryToStop = (plannedEntry - structuralStop) * side;
            if (entryToStop <= 0)
                throw new ArgumentException("The structural stop must be adverse to the planned entry.");
            return CeilHalfDollar(
                (entryToStop + ExitSlippagePoints) * MnqPointValue
                + RoundTripCommission);
        }

        public static bool BaseRawVolumeEligible(double volumeRatio)
        {
            return !Double.IsNaN(volumeRatio) && !Double.IsInfinity(volumeRatio)
                && volumeRatio >= BaseRawVolumeThreshold;
        }

        public static bool FrozenCandidateVolumeEligible(double volumeRatio)
        {
            return !Double.IsNaN(volumeRatio) && !Double.IsInfinity(volumeRatio)
                && volumeRatio >= FrozenCandidateVolumeThreshold;
        }

        public static bool OwnedQuantityMatches(int adapterSignedQuantity, int accountSignedQuantity)
        {
            return adapterSignedQuantity == accountSignedQuantity;
        }

        public static bool RequiresQuantityQuarantine(
            int adapterSignedQuantity,
            int accountSignedQuantity)
        {
            return adapterSignedQuantity != accountSignedQuantity;
        }

        public static bool IsKnownExecutionPositionState(
            int signedBeforeExecution,
            int signedAfterExecution,
            int accountSignedQuantity)
        {
            return accountSignedQuantity == signedBeforeExecution
                || accountSignedQuantity == signedAfterExecution;
        }

        public const int ConnectionDownGraceSeconds = 10;
        public const int ConnectionStableSeconds = 10;
        public const int ConnectionIncidentLimitSeconds = 30;

        public static bool ShouldFailLockConnection(
            bool stableConnectionObserved,
            bool orderConnected,
            bool priceConnected,
            bool flatRecoveryEligible)
        {
            return stableConnectionObserved
                && (!orderConnected || !priceConnected)
                && !flatRecoveryEligible;
        }

        public static bool ConnectionDownTimedOut(double downSeconds)
        {
            return downSeconds >= ConnectionDownGraceSeconds;
        }

        public static bool ConnectionStableLongEnough(double stableSeconds)
        {
            return stableSeconds >= ConnectionStableSeconds;
        }

        public static bool ConnectionIncidentTimedOut(double incidentSeconds)
        {
            return incidentSeconds >= ConnectionIncidentLimitSeconds;
        }

        public static int NewlyOpenedCandidateQuantity(
            int candidateSide,
            int signedBeforeExecution,
            int signedAfterExecution)
        {
            if (candidateSide != 1 && candidateSide != -1)
                throw new ArgumentOutOfRangeException("candidateSide");
            int beforeInCandidateDirection = Math.Max(0, candidateSide * signedBeforeExecution);
            int afterInCandidateDirection = Math.Max(0, candidateSide * signedAfterExecution);
            return Math.Max(0, afterInCandidateDirection - beforeInCandidateDirection);
        }

        public static double RawStructuralStop(
            int side,
            double pullbackLow4,
            double pullbackHigh4,
            double signalClose,
            double atr,
            double tickSize)
        {
            if (side != 1 && side != -1)
                throw new ArgumentOutOfRangeException("side");
            if (atr <= 0 || tickSize <= 0 || new[]
                {
                    pullbackLow4, pullbackHigh4, signalClose, atr, tickSize
                }.Any(value => Double.IsNaN(value) || Double.IsInfinity(value)))
                throw new ArgumentOutOfRangeException("The stop inputs must be finite and positive where required.");
            double minimum = 0.65 * atr;
            return side == 1
                ? Math.Min(pullbackLow4 - tickSize, signalClose - minimum)
                : Math.Max(pullbackHigh4 + tickSize, signalClose + minimum);
        }

        public static bool IsKnownClosedGap(DateTime previousEndEt, DateTime currentStartEt)
        {
            if (currentStartEt <= previousEndEt)
                return false;
            DateTime reopening;
            switch (previousEndEt.DayOfWeek)
            {
                case DayOfWeek.Monday:
                case DayOfWeek.Tuesday:
                case DayOfWeek.Wednesday:
                case DayOfWeek.Thursday:
                    if (previousEndEt.TimeOfDay != new TimeSpan(17, 0, 0))
                        return false;
                    reopening = previousEndEt.Date.AddHours(18);
                    break;
                case DayOfWeek.Friday:
                    if (previousEndEt.TimeOfDay < new TimeSpan(17, 0, 0))
                        return false;
                    reopening = previousEndEt.Date.AddDays(2).AddHours(18);
                    break;
                case DayOfWeek.Saturday:
                    reopening = previousEndEt.Date.AddDays(1).AddHours(18);
                    break;
                case DayOfWeek.Sunday:
                    if (previousEndEt.TimeOfDay >= new TimeSpan(18, 0, 0))
                        return false;
                    reopening = previousEndEt.Date.AddHours(18);
                    break;
                default:
                    return false;
            }
            return currentStartEt == reopening;
        }

        public static void AssertParityInvariants()
        {
            if (!BaseRawVolumeEligible(0.75) || FrozenCandidateVolumeEligible(0.75))
                throw new InvalidOperationException("Raw/candidate volume thresholds lost parity.");
            double stop = RawStructuralStop(1, 95.0, 105.0, 103.0, 10.0, 0.25);
            if (Math.Abs(stop - 94.75) > 1e-9)
                throw new InvalidOperationException("Structural-stop parity check failed.");
            if (!IsKnownClosedGap(
                    new DateTime(2026, 1, 5, 17, 0, 0),
                    new DateTime(2026, 1, 5, 18, 0, 0))
                || !IsKnownClosedGap(
                    new DateTime(2026, 1, 9, 17, 0, 0),
                    new DateTime(2026, 1, 11, 18, 0, 0))
                || IsKnownClosedGap(
                    new DateTime(2026, 1, 5, 17, 0, 0),
                    new DateTime(2026, 1, 6, 18, 0, 0)))
                throw new InvalidOperationException("Known-closure parity check failed.");
            if (!AccountMatchesMode("SimNY125", false)
                || AccountMatchesMode("Sim101", false) || AccountMatchesMode("SimAllDay", false)
                || AccountMatchesMode("SimNY125", true) || AccountMatchesMode("simny125", false)
                || StateFileName(false, true, false) != "SimNY125.paper.state"
                || StateFileName(true, false, false) != "SimNY125.shadow.state"
                || EventFileName(false) != "SimNY125.events.csv"
                || InstanceLockFileName(false) != "SimNY125.instance.lock")
                throw new InvalidOperationException("Paper-account isolation gate failed.");
            if (IsAllDayTrendEntryTime(new DateTime(2026, 1, 4, 17, 59, 0))
                || !IsAllDayTrendEntryTime(new DateTime(2026, 1, 4, 18, 0, 0))
                || !IsAllDayTrendEntryTime(new DateTime(2026, 1, 5, 0, 0, 0))
                || !IsAllDayTrendEntryTime(new DateTime(2026, 1, 5, 16, 44, 0))
                || IsAllDayTrendEntryTime(new DateTime(2026, 1, 5, 16, 45, 0))
                || IsAllDayTrendEntryTime(new DateTime(2026, 1, 5, 17, 0, 0))
                || !IsAllDayTrendEntryTime(new DateTime(2026, 1, 5, 18, 0, 0))
                || !IsAllDayTrendEntryTime(new DateTime(2026, 1, 9, 16, 44, 0))
                || IsAllDayTrendEntryTime(new DateTime(2026, 1, 9, 16, 45, 0))
                || IsAllDayTrendEntryTime(new DateTime(2026, 1, 9, 18, 0, 0))
                || IsAllDayTrendEntryTime(new DateTime(2026, 1, 10, 10, 0, 0)))
                throw new InvalidOperationException("All-day entry-window gate failed.");
            if (FuturesSessionDate(new DateTime(2026, 1, 4, 18, 0, 0))
                    != new DateTime(2026, 1, 5)
                || FuturesSessionDate(new DateTime(2026, 1, 5, 0, 0, 0))
                    != new DateTime(2026, 1, 5)
                || FuturesSessionDate(new DateTime(2026, 1, 5, 17, 59, 0))
                    != new DateTime(2026, 1, 5)
                || FuturesSessionDate(new DateTime(2026, 1, 5, 18, 0, 0))
                    != new DateTime(2026, 1, 6))
                throw new InvalidOperationException("Futures-session date gate failed.");

            string decision;
            double[] losses = { 40.0, 40.5, 50.0, 66.5, 100.0, 200.0, 200.5 };
            int[] expectedQuantities = { 5, 4, 4, 3, 2, 1, 0 };
            for (int index = 0; index < losses.Length; index++)
                if (TrendQuantity(25000.0, 24000.0, 25000.0, 0, false,
                        losses[index], out decision) != expectedQuantities[index])
                    throw new InvalidOperationException("Fresh-account sizing parity check failed.");
            if (ClusterCap(0, false) != 5 || ClusterCap(1, false) != 3
                || ClusterCap(2, false) != 1 || ClusterCap(3, true) != 0
                || ClusterCap(0, true) != 0)
                throw new InvalidOperationException("Loss-cluster cap parity check failed.");
            if (CashQuantity(25000.0, 24000.0, 25000.0, 0, false, out decision) != 1
                || CashQuantity(24999.0, 24000.0, 25000.0, 0, false, out decision) != 0)
                throw new InvalidOperationException("Cash-sleeve boundary parity check failed.");
            if (Math.Abs(TrailFloor(24000.0, 26050.0, 26050.0) - 25050.0) > 1e-9
                || Math.Abs(TrailFloor(24000.0, 27000.0, 27000.0) - 25100.0) > 1e-9
                || Math.Abs(TrailFloor(24000.0, 25000.0, 25000.0) - 24000.0) > 1e-9)
                throw new InvalidOperationException("EOD trailing-floor parity check failed.");
            if (!OwnedQuantityMatches(2, 2) || OwnedQuantityMatches(2, 3)
                || OwnedQuantityMatches(0, -1)
                || RequiresQuantityQuarantine(2, 2)
                || !RequiresQuantityQuarantine(2, 1)
                || !RequiresQuantityQuarantine(-1, 0)
                || !IsKnownExecutionPositionState(0, 1, 0)
                || !IsKnownExecutionPositionState(0, 1, 1)
                || IsKnownExecutionPositionState(0, 1, -1)
                || !IsKnownExecutionPositionState(1, 0, 1)
                || !IsKnownExecutionPositionState(1, 0, 0)
                || IsKnownExecutionPositionState(1, 0, -1))
                throw new InvalidOperationException("Owned-position recovery gate failed.");
            if (NewlyOpenedCandidateQuantity(1, -2, -1) != 0
                || NewlyOpenedCandidateQuantity(1, -2, 0) != 0
                || NewlyOpenedCandidateQuantity(1, -2, 1) != 1)
                throw new InvalidOperationException("Late-entry net-exposure protection gate failed.");
            if (ShouldFailLockConnection(false, false, false, false)
                || ShouldFailLockConnection(false, true, false, false)
                || ShouldFailLockConnection(false, false, true, true)
                || ShouldFailLockConnection(false, true, true, false)
                || ShouldFailLockConnection(true, true, true, false)
                || ShouldFailLockConnection(true, false, true, true)
                || ShouldFailLockConnection(true, true, false, true)
                || ShouldFailLockConnection(true, false, false, true)
                || !ShouldFailLockConnection(true, false, true, false)
                || !ShouldFailLockConnection(true, true, false, false)
                || !ShouldFailLockConnection(true, false, false, false)
                || ConnectionDownTimedOut(9.999)
                || !ConnectionDownTimedOut(10.0)
                || ConnectionStableLongEnough(9.999)
                || !ConnectionStableLongEnough(10.0)
                || ConnectionIncidentTimedOut(29.999)
                || !ConnectionIncidentTimedOut(30.0))
                throw new InvalidOperationException("Connection startup/degradation gate failed.");
        }

        public static int ClusterCap(int lossStreak, bool sessionPaused)
        {
            if (sessionPaused || lossStreak >= 3)
                return 0;
            if (lossStreak == 2)
                return 1;
            if (lossStreak == 1)
                return 3;
            return MaximumContracts;
        }

        public static double TrendRiskBudget(
            double cash,
            double floor,
            double sessionStartCash)
        {
            if (new[] { cash, floor, sessionStartCash }
                .Any(value => Double.IsNaN(value) || Double.IsInfinity(value)))
                throw new ArgumentOutOfRangeException("Account amounts must be finite.");
            double usable = cash - floor - Reserve;
            double dailyRoom = cash - (sessionStartCash - DailyLossLimit);
            return Math.Max(0.0, Math.Min(
                Math.Min(EquityFraction * cash, UsableFraction * Math.Max(0.0, usable)),
                dailyRoom));
        }

        public static int TrendQuantity(
            double cash,
            double floor,
            double sessionStartCash,
            int lossStreak,
            bool sessionPaused,
            double plannedLoss,
            out string decision)
        {
            double cushion = cash - floor;
            double dailyRoom = cash - (sessionStartCash - DailyLossLimit);
            if (cushion <= Reserve + 1e-9)
            {
                decision = "protected_halt";
                return 0;
            }
            if (dailyRoom <= 1e-9)
            {
                decision = "daily_pause";
                return 0;
            }
            int cap = ClusterCap(lossStreak, sessionPaused);
            if (cap == 0)
            {
                decision = "cluster_pause";
                return 0;
            }
            if (plannedLoss <= 0 || Double.IsNaN(plannedLoss) || Double.IsInfinity(plannedLoss))
                throw new ArgumentOutOfRangeException("plannedLoss");
            double budget = TrendRiskBudget(cash, floor, sessionStartCash);
            int quantity = Math.Min(cap, (int)Math.Floor((budget + 1e-9) / plannedLoss));
            decision = quantity > 0 ? "filled" : "risk_budget";
            return Math.Max(0, quantity);
        }

        public static int CashQuantity(
            double cash,
            double floor,
            double sessionStartCash,
            int lossStreak,
            bool sessionPaused,
            out string decision)
        {
            double cushion = cash - floor;
            double usable = cushion - Reserve;
            double dailyRoom = cash - (sessionStartCash - DailyLossLimit);
            if (cushion <= Reserve + 1e-9)
            {
                decision = "protected_halt";
                return 0;
            }
            if (dailyRoom <= 1e-9)
            {
                decision = "daily_pause";
                return 0;
            }
            if (ClusterCap(lossStreak, sessionPaused) == 0)
            {
                decision = "cluster_pause";
                return 0;
            }
            if (Math.Min(usable, dailyRoom) + 1e-9 < CashMinimumRoom)
            {
                decision = "cash_minimum_room";
                return 0;
            }
            decision = "filled";
            return 1;
        }

        public static bool IsMiddleEntryTime(DateTime easternEntryTime)
        {
            TimeSpan clock = easternEntryTime.TimeOfDay;
            return easternEntryTime.DayOfWeek != DayOfWeek.Saturday
                && easternEntryTime.DayOfWeek != DayOfWeek.Sunday
                && clock >= new TimeSpan(9, 30, 0)
                && clock < new TimeSpan(11, 30, 0);
        }

        public static string ExpectedAccountName(bool allDayTrendEntries)
        {
            return StandardPaperAccount;
        }

        public static bool AccountMatchesMode(string accountName, bool allDayTrendEntries)
        {
            return !allDayTrendEntries && String.Equals(accountName, StandardPaperAccount, StringComparison.Ordinal);
        }

        public static string StateFileName(
            bool shadowMode,
            bool enablePaperOrders,
            bool allDayTrendEntries)
        {
            return ExpectedAccountName(allDayTrendEntries)
                + (shadowMode || !enablePaperOrders ? ".shadow.state" : ".paper.state");
        }

        public static string EventFileName(bool allDayTrendEntries)
        {
            return "SimNY125.events.csv";
        }

        public static string InstanceLockFileName(bool allDayTrendEntries)
        {
            return ExpectedAccountName(allDayTrendEntries) + ".instance.lock";
        }

        public static DateTime FuturesSessionDate(DateTime easternBarStart)
        {
            return easternBarStart.TimeOfDay >= new TimeSpan(18, 0, 0)
                ? easternBarStart.Date.AddDays(1)
                : easternBarStart.Date;
        }

        public static bool IsAllDayTrendEntryTime(DateTime easternEntryTime)
        {
            TimeSpan clock = easternEntryTime.TimeOfDay;
            DayOfWeek day = easternEntryTime.DayOfWeek;
            TimeSpan lastEntry = new TimeSpan(16, 45, 0);
            TimeSpan reopen = new TimeSpan(18, 0, 0);
            if (day == DayOfWeek.Saturday)
                return false;
            if (day == DayOfWeek.Sunday)
                return clock >= reopen;
            if (day == DayOfWeek.Friday)
                return clock < lastEntry;
            return clock < lastEntry || clock >= reopen;
        }

        public static double TrailFloor(double priorFloor, double priorHighestEod, double completedSessionCash)
        {
            double highest = Math.Max(priorHighestEod, completedSessionCash);
            return Math.Max(priorFloor, Math.Min(FloorCap, highest - TrailingDistance));
        }
    }

    internal sealed class NY125SeededAverage
    {
        private readonly int length;
        private readonly double alpha;
        private int count;
        private double seedTotal;
        private double current;

        public NY125SeededAverage(int length, double alpha)
        {
            this.length = length;
            this.alpha = alpha;
            Reset();
        }

        public bool IsReady { get { return count >= length; } }
        public double Value { get { return IsReady ? current : Double.NaN; } }

        public double Add(double value)
        {
            count++;
            if (count <= length)
            {
                seedTotal += value;
                if (count == length)
                    current = seedTotal / length;
            }
            else
                current = alpha * value + (1.0 - alpha) * current;
            return Value;
        }

        public void Reset()
        {
            count = 0;
            seedTotal = 0.0;
            current = Double.NaN;
        }
    }

    internal sealed class NY125LedgerState
    {
        public double Cash = NY125PaperPolicy.StartingBalance;
        public double Floor = NY125PaperPolicy.InitialFloor;
        public double HighestEod = NY125PaperPolicy.StartingBalance;
        public double SessionStartCash = NY125PaperPolicy.StartingBalance;
        public DateTime SessionDate = DateTime.MinValue;
        public int LossStreak;
        public bool SessionPaused;
        public DateTime FreeAtUtc = DateTime.MinValue;
        public string Terminal = "unfinished";
        public bool InPosition;
        public string LastInstrument = String.Empty;
    }

    internal sealed class NY125Candidate
    {
        public string Sleeve;
        public int Side;
        public int Quantity;
        public DateTime DecisionEt;
        public DateTime PlannedExitEt;
        public double SignalClose;
        public double StructuralStop;
        public double PlannedLoss;
        public string SignalId;
    }

    internal sealed class NY125ShadowPosition
    {
        public NY125Candidate NY125Candidate;
        public double EntryPrice;
        public double StopPrice;
        public double TargetPrice;
        public bool HasTarget;
        public DateTime ExitAtEt = DateTime.MinValue;
    }

    internal sealed class NY125AccountOrderObservation
    {
        public string Name;
        public string InstrumentFullName;
        public OrderState State;
        public int Filled;
    }

    /// <summary>
    /// Frozen MIDDLE Precision Frontier signal set plus balanced_cluster_brake_v1.
    /// It is deliberately restricted to one of two exact local paper-account
    /// names, with the selected entry window determining the required account.
    /// </summary>
    public class LucidProNY125ResearchPaper : Strategy
    {
        private const string StrategyCode = "PFN";
        private const int ReentryMinutes = 5;
        private string lastNewsNotification = String.Empty;
        private DateTime lastProfitStopDate = DateTime.MinValue;

        private string ExpectedAccountName
        {
            get
            {
                return NY125PaperPolicy.ExpectedAccountName(
                    AllDayTrendEntries);
            }
        }

        private TimeZoneInfo easternZone;
        private TimeZoneInfo platformZone;
        private bool realtimeInitialized;
        private bool stableConnectionObserved;
        private bool startupConnectionWaitLogged;
        private bool connectionRecoveryPending;
        private DateTime connectionIncidentStartedUtc;
        private DateTime connectionDownStartedUtc;
        private DateTime connectionBothConnectedSinceUtc;
        private System.Threading.Timer connectionRecoveryTimer;
        private int connectionRecoveryDispatchPending;
        private int connectionRecoveryDispatchFailed;
        private string connectionRecoveryDispatchFailure;
        private bool runtimeLocked;
        private string lockReason;
        private bool recoveryRequired;
        private bool recoveryInProgress;
        private bool lockEventPending;
        private bool ownershipCompromised;
        private bool quantityQuarantine;
        private bool quarantineCancelInProgress;
        private bool accountEventsSubscribed;
        private bool knownExecutionPositionWindow;
        private int knownExecutionSignedBefore;
        private int knownExecutionSignedAfter;
        private bool storageFault;
        private FileStream instanceLock;
        private string storageFolder;
        private string statePath;
        private string eventPath;
        private NY125LedgerState ledger;

        // One-minute causal feature state. A missing minute resets this block,
        // matching the research signal generator's segment behavior.
        private DateTime previousBarEndEt;
        private int minuteCount;
        private double minuteEma8;
        private double minuteEma20;
        private double previousMinuteClose;
        private double previousMinuteHigh;
        private double previousMinuteLow;
        private readonly Queue<double> trueRanges = new Queue<double>();
        private readonly Queue<double> volumes = new Queue<double>();
        private readonly Queue<double> lows4 = new Queue<double>();
        private readonly Queue<double> highs4 = new Queue<double>();
        private readonly Queue<bool> longTouches4 = new Queue<bool>();
        private readonly Queue<bool> shortTouches4 = new Queue<bool>();
        private readonly Queue<double> atrHistory240 = new Queue<double>();
        private readonly Queue<bool> priorRawLong5 = new Queue<bool>();
        private readonly Queue<bool> priorRawShort5 = new Queue<bool>();
        private string vwapSessionLabel;
        private double vwapVolume;
        private double vwapNumerator;
        private string currentDataSessionLabel;
        private bool dataSessionBlocked;
        private string dataSessionBlockReason;

        // Completed five-minute context reconstructed from the one-minute chart.
        private int fiveAggregateCount;
        private double fiveOpen;
        private double fiveHigh;
        private double fiveLow;
        private double fiveClose;
        private double priorFiveClose;
        private bool hasPriorFiveClose;
        private NY125SeededAverage fiveEma20;
        private NY125SeededAverage fiveEma50;
        private NY125SeededAverage fiveAtr14;
        private readonly Queue<double> fiveEma20Lag = new Queue<double>();
        private bool latestFiveReady;
        private bool latestFiveTrendLong;
        private bool latestFiveTrendShort;
        private double latestFiveAtr;
        private double latestFiveStrength;

        // Cash-sleeve causal state.
        private DateTime rthDate;
        private int rthBarCount;
        private bool rthContinuous;
        private DateTime priorRthDate;
        private double priorRthClose;
        private bool priorRthValid;
        private int openingBarCount;
        private bool openingContinuous;
        private int cashSide;
        private DateTime cashSignalDate;

        // Real and shadow execution state.
        private NY125Candidate pendingShadowCandidate;
        private NY125ShadowPosition shadowPosition;
        private NY125Candidate activeCandidate;
        private Order entryOrder;
        private Order marketExitOrder;
        private readonly List<Order> protectiveOrders = new List<Order>();
        private int bracketSequence;
        private int strategySignedQuantity;
        private int cumulativeEntryQuantity;
        private int openEntryQuantity;
        private double openEntryNotional;
        private double tradeNetPnl;
        private bool flattenRequested;
        private string flattenReason;
        private bool emergencyFlatten;
        private bool paperCompletionPending;
        private bool paperAbandonPending;
        private DateTime pendingPaperExitEt;
        private string pendingPaperExitSource;
        private bool marketExitSubmissionAttempted;
        private readonly HashSet<string> expectedOrderNames = new HashSet<string>(StringComparer.Ordinal);
        private readonly HashSet<string> cancelRequestedNames = new HashSet<string>(StringComparer.Ordinal);
        private readonly HashSet<string> processedExecutionIds = new HashSet<string>(StringComparer.Ordinal);
        private readonly Dictionary<string, int> reportedOrderFills = new Dictionary<string, int>(StringComparer.Ordinal);
        private readonly Dictionary<string, int> processedOrderFills = new Dictionary<string, int>(StringComparer.Ordinal);
        private DateTime lastCashAuditEt;
        private int accountCashMismatchAudits;

        [NinjaScriptProperty]
        [Display(Name = "Shadow mode", Description = "Logs and simulates signals locally; never submits an order.", Order = 1, GroupName = "Safety")]
        public bool ShadowMode { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enable paper orders", Description = "Must be true together with Shadow mode=false. The exact mode-specific local simulation account is mandatory.", Order = 2, GroupName = "Safety")]
        public bool EnablePaperOrders { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Reset ledger this enable", Description = "Deletes the flat strategy ledger on this enable. Return to false afterward.", Order = 3, GroupName = "Safety")]
        public bool ResetLedgerThisEnable { get; set; }

        [NinjaScriptProperty]
        [Range(30, 600)]
        [Display(Name = "Maximum real-time bar age (seconds)", Order = 4, GroupName = "Safety")]
        public int MaximumRealtimeBarAgeSeconds { get; set; }

        [NinjaScriptProperty]
        [Range(0, 30)]
        [Display(Name = "Block this many days before expiry", Order = 5, GroupName = "Safety")]
        public int RolloverBlockDays { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "All-day trend entries", Description = "False requires Sim101 and preserves the NY-middle campaign. True requires SimAllDay and permits trend entries throughout valid CME streaming hours.", Order = 6, GroupName = "Experiment")]
        public bool AllDayTrendEntries { get; set; }

        protected override void OnStateChange()
        {
            if (State == State.SetDefaults)
            {
                Description = "Research-only NY trend 1.25R with profit stop and reviewed BLS news gate; separate simulation account.";
                Name = "LucidProNY125ResearchPaper";
                Calculate = Calculate.OnBarClose;
                IsUnmanaged = true;
                IgnoreOverfill = true;
                IsExitOnSessionCloseStrategy = false;
                BarsRequiredToTrade = 0;
                StartBehavior = StartBehavior.WaitUntilFlat;
                RealtimeErrorHandling = RealtimeErrorHandling.IgnoreAllErrors;
                ConnectionLossHandling = ConnectionLossHandling.KeepRunning;
                TimeInForce = TimeInForce.Day;
                TraceOrders = true;
                IsInstantiatedOnEachOptimizationIteration = true;
                ShadowMode = true;
                EnablePaperOrders = false;
                ResetLedgerThisEnable = false;
                MaximumRealtimeBarAgeSeconds = 90;
                RolloverBlockDays = 8;
                AllDayTrendEntries = false;
            }
            else if (State == State.DataLoaded)
            {
                NY125PaperPolicy.AssertParityInvariants();
                easternZone = TimeZoneInfo.FindSystemTimeZoneById("Eastern Standard Time");
                platformZone = Core.Globals.GeneralOptions.TimeZoneInfo;
                fiveEma20 = new NY125SeededAverage(20, 2.0 / 21.0);
                fiveEma50 = new NY125SeededAverage(50, 2.0 / 51.0);
                fiveAtr14 = new NY125SeededAverage(14, 1.0 / 14.0);
                ledger = new NY125LedgerState();
                storageFolder = Path.Combine(Core.Globals.UserDataDir, "BotTrade", Name);
                statePath = Path.Combine(storageFolder,
                    NY125PaperPolicy.StateFileName(
                        ShadowMode, EnablePaperOrders, AllDayTrendEntries));
                eventPath = Path.Combine(storageFolder,
                    NY125PaperPolicy.EventFileName(AllDayTrendEntries));
                ResetMinuteFeatures();
                ResetCashDay(DateTime.MinValue);
            }
            else if (State == State.Realtime)
            {
                InitializeRealtimeSafety();
            }
            else if (State == State.Terminated)
            {
                DisposeConnectionRecoveryTimer();
                UnsubscribeAccountEvents();
                try
                {
                    if (realtimeInitialized && ledger != null)
                        PersistLedger();
                }
                catch { }
                if (instanceLock != null)
                {
                    instanceLock.Dispose();
                    instanceLock = null;
                }
            }
        }

        protected override void OnBarUpdate()
        {
            if (BarsInProgress != 0 || CurrentBar < 0)
                return;

            DateTime barEndEt = ToEastern(Time[0]);
            DateTime barStartEt = barEndEt.AddMinutes(-1);
            string dataSessionLabel = FuturesSessionLabel(barStartEt);
            if (!String.Equals(dataSessionLabel, currentDataSessionLabel, StringComparison.Ordinal))
            {
                currentDataSessionLabel = dataSessionLabel;
                dataSessionBlocked = false;
                dataSessionBlockReason = String.Empty;
            }
            bool gap = previousBarEndEt != DateTime.MinValue
                && barEndEt - previousBarEndEt != TimeSpan.FromMinutes(1);
            bool expectedClosure = gap && IsExpectedClosure(previousBarEndEt, barStartEt);

            if (gap)
            {
                ResetMinuteFeatures();
                ResetFiveAggregate();
                if (!expectedClosure)
                {
                    ResetFiveIndicators();
                    BlockDataSession("unexplained_gap", previousBarEndEt.ToString("o")
                        + " -> " + barEndEt.ToString("o"));
                }
            }

            bool suppressEntryForConnectionRecovery = false;
            if (State == State.Realtime && realtimeInitialized)
            {
                if (!CheckRealtimeFreshness(barEndEt))
                {
                    ResetMinuteFeatures();
                    ResetFiveAggregate();
                    ResetFiveIndicators();
                    InvalidateCashContinuity(barStartEt.Date);
                    previousBarEndEt = barEndEt;
                    return;
                }
                if (connectionRecoveryPending)
                {
                    suppressEntryForConnectionRecovery = true;
                    AdvanceConnectionRecovery(DateTime.UtcNow, "bar");
                }
                if (runtimeLocked)
                {
                    AttemptFailClosedRecovery();
                    previousBarEndEt = barEndEt;
                    return;
                }
                if (!connectionRecoveryPending
                    && stableConnectionObserved && !CheckAccountStillDedicated(barEndEt))
                {
                    AttemptFailClosedRecovery();
                    previousBarEndEt = barEndEt;
                    return;
                }
                if (!connectionRecoveryPending && stableConnectionObserved)
                {
                    DateTime ledgerSessionDate = AllDayTrendEntries
                        ? NY125PaperPolicy.FuturesSessionDate(barStartEt)
                        : barEndEt.Date;
                    BeginLedgerSessionIfNeeded(ledgerSessionDate);
                    if (runtimeLocked)
                    {
                        AttemptFailClosedRecovery();
                        previousBarEndEt = barEndEt;
                        return;
                    }
                    ProcessShadowBar(barStartEt, barEndEt);
                }
            }

            UpdateFiveMinuteAggregate(barEndEt);
            TrendSignalSnapshot trend = UpdateMinuteFeatures(barStartEt, barEndEt);
            UpdateCashState(barStartEt, barEndEt);
            previousBarEndEt = barEndEt;

            // Historical bars only warm causal features. No order method is
            // reachable before State.Realtime.
            if (State != State.Realtime || !realtimeInitialized
                || !stableConnectionObserved || runtimeLocked
                || connectionRecoveryPending || suppressEntryForConnectionRecovery)
                return;

            if (activeCandidate != null
                && barEndEt >= activeCandidate.PlannedExitEt
                && (strategySignedQuantity != 0 || IsOrderActive(entryOrder)))
            {
                RequestPaperFlatten("PLANNED_TIME_EXIT", false);
                return;
            }

            TimeSpan barClock = barEndEt.TimeOfDay;
            bool atSessionCutoff = AllDayTrendEntries
                ? barClock >= new TimeSpan(16, 55, 0)
                    && barClock < new TimeSpan(18, 0, 0)
                : barClock >= new TimeSpan(16, 0, 0);
            if (atSessionCutoff)
            {
                if (shadowPosition != null && shadowPosition.ExitAtEt == DateTime.MinValue)
                    shadowPosition.ExitAtEt = barEndEt;
                if (strategySignedQuantity != 0 || IsOrderActive(entryOrder))
                    RequestPaperFlatten(
                        AllDayTrendEntries
                            ? "16:55_ET_ALL_DAY_CUTOFF"
                            : "16:00_ET_SESSION_CUTOFF",
                        false);
                return;
            }

            if (dataSessionBlocked)
                return;

            if (IsBusy() || ToUtc(barEndEt) < ledger.FreeAtUtc || !IsRolloverSafe(barEndEt))
                return;

            bool trendEntryTime = AllDayTrendEntries
                ? NY125PaperPolicy.IsAllDayTrendEntryTime(barEndEt)
                : NY125PaperPolicy.IsMiddleEntryTime(barEndEt);
            if (trendEntryTime && trend.HasSignal)
            {
                if (NY125PaperPolicy.ProfitStopReached(ledger.Cash, ledger.SessionStartCash))
                {
                    if (lastProfitStopDate != barEndEt.Date)
                    {
                        lastProfitStopDate = barEndEt.Date;
                        WriteEvent("PROFIT_STOP", String.Empty, "realized_session_profit_reached_300");
                    }
                    return;
                }
                string newsReason;
                string newsPath = Path.Combine(storageFolder, "reviewed-news.txt");
                if (!NY125NewsPolicy.CanEnter(barEndEt, DateTime.UtcNow, newsPath, out newsReason))
                {
                    string key = barEndEt.ToString("yyyyMMdd", CultureInfo.InvariantCulture) + "|" + newsReason;
                    if (!String.Equals(lastNewsNotification, key, StringComparison.Ordinal))
                    {
                        lastNewsNotification = key;
                        WriteEvent("NEWS_BLOCKED", String.Empty, newsReason);
                    }
                    return;
                }
                lastNewsNotification = String.Empty;
                TryCandidate(NewTrendCandidate(trend, barEndEt));
            }
        }

        protected override void OnOrderUpdate(
            Order order,
            double limitPrice,
            double stopPrice,
            int quantity,
            int filled,
            double averageFillPrice,
            OrderState orderState,
            DateTime time,
            ErrorCode error,
            string comment)
        {
            if (order == null || State != State.Realtime)
                return;
            try
            {
                string name = order.Name ?? String.Empty;
                if (activeCandidate == null)
                {
                    if (name.StartsWith(StrategyCode + "_", StringComparison.Ordinal))
                        EnterPaperQuarantine("An adapter order update arrived without an active trade context: " + name);
                    return;
                }
                if (!expectedOrderNames.Contains(name))
                {
                    EnterPaperQuarantine("An unrecognized strategy order update arrived: " + name);
                    return;
                }
                int priorReported;
                reportedOrderFills.TryGetValue(name, out priorReported);
                reportedOrderFills[name] = Math.Max(priorReported, Math.Max(0, filled));

                if (name == activeCandidate.SignalId)
                    entryOrder = order;
                else if (name.EndsWith("_X", StringComparison.Ordinal))
                    marketExitOrder = order;
                else if ((name.Contains("_S") || name.Contains("_T"))
                    && !protectiveOrders.Contains(order))
                    protectiveOrders.Add(order);

                if (quantityQuarantine)
                {
                    CancelKnownBotOrdersForQuarantine();
                    return;
                }

                if (orderState == OrderState.Unknown || orderState == OrderState.Suspended)
                {
                    FailLock("Owned order entered an indeterminate state and requires reconciliation: "
                        + name + ";state=" + orderState);
                    return;
                }

            if (error != ErrorCode.NoError || orderState == OrderState.Rejected)
            {
                string rejectionDetail = error + ":" + comment;
                if (name == activeCandidate.SignalId)
                {
                    if (HasUnprocessedReportedFills(name) || strategySignedQuantity != 0
                        || cumulativeEntryQuantity != 0)
                        RequestPaperFlatten("ENTRY_REJECTED_WITH_FILL", true);
                    else
                    {
                        paperAbandonPending = true;
                        FailLock("Entry order rejected; strategy is fail-closed.");
                        MaybeFinalizePaperTrade();
                    }
                    WriteEvent("ORDER_REJECTED", name, rejectionDetail);
                    return;
                }
                if (name.EndsWith("_X", StringComparison.Ordinal))
                {
                    FailLock("Emergency/time exit rejected. Manually flatten "
                        + ExpectedAccountName + ".");
                    AttemptFailClosedRecovery();
                    WriteEvent("ORDER_REJECTED", name, rejectionDetail);
                    return;
                }
                RequestPaperFlatten("PROTECTIVE_ORDER_REJECTED", true);
                WriteEvent("ORDER_REJECTED", name, rejectionDetail);
                return;
            }

            if (name == activeCandidate.SignalId
                && orderState == OrderState.Cancelled)
            {
                if (HasUnprocessedReportedFills(name))
                {
                    RequestPaperFlatten("ENTRY_CANCELLED_WITH_PENDING_FILL", true);
                    return;
                }
                if (strategySignedQuantity == 0 && cumulativeEntryQuantity == 0)
                {
                    paperAbandonPending = true;
                    WriteEvent("ENTRY_CANCELLED_FLAT", name, flattenReason ?? String.Empty);
                    if (!flattenRequested)
                        FailLock("Entry order was cancelled unexpectedly before any fill.");
                }
                else if (strategySignedQuantity != 0 && !flattenRequested)
                {
                    RequestPaperFlatten("PARTIAL_ENTRY_CANCELLED", true);
                    return;
                }
            }

            if ((name.Contains("_S") || name.Contains("_T"))
                && orderState == OrderState.Cancelled
                && strategySignedQuantity != 0
                && !flattenRequested
                && !HasFilledOcoSibling(order))
            {
                RequestPaperFlatten("UNEXPECTED_PROTECTIVE_CANCELLATION", true);
                return;
            }

            if (name.EndsWith("_X", StringComparison.Ordinal)
                && orderState == OrderState.Cancelled
                && strategySignedQuantity != 0)
            {
                FailLock("Flatten order was cancelled while " + ExpectedAccountName
                    + " was still in-position. Manually flatten the account.");
                return;
            }

                if (flattenRequested)
                    MaybeSubmitPaperMarketExit();
                MaybeFinalizePaperTrade();
            }
            finally
            {
                if (recoveryRequired)
                    AttemptFailClosedRecovery();
            }
        }

        protected override void OnExecutionUpdate(
            Execution execution,
            string executionId,
            double price,
            int quantity,
            MarketPosition marketPosition,
            string orderId,
            DateTime time)
        {
            if (State != State.Realtime || execution == null || execution.Order == null)
                return;
            bool priorKnownExecutionPositionWindow = knownExecutionPositionWindow;
            int priorKnownExecutionSignedBefore = knownExecutionSignedBefore;
            int priorKnownExecutionSignedAfter = knownExecutionSignedAfter;
            try
            {
                string name = execution.Order.Name ?? String.Empty;
                string executionKey = String.IsNullOrEmpty(executionId)
                    ? orderId + "|" + time.Ticks.ToString(CultureInfo.InvariantCulture) + "|"
                        + price.ToString("R", CultureInfo.InvariantCulture) + "|"
                        + quantity.ToString(CultureInfo.InvariantCulture)
                    : executionId;
                if (!processedExecutionIds.Add(executionKey))
                {
                    WriteEvent("DUPLICATE_EXECUTION_IGNORED", name, executionKey);
                    return;
                }
                if (activeCandidate == null)
                {
                    EnterPaperQuarantine("An execution arrived without an active trade context: " + name
                        + ". Manually inspect and flatten " + ExpectedAccountName
                        + " if needed.");
                    return;
                }
                if (!expectedOrderNames.Contains(name))
                {
                    EnterPaperQuarantine("Unexpected execution while the adapter was active: " + name);
                    return;
                }
                if (quantity <= 0 || Double.IsNaN(price) || Double.IsInfinity(price))
                {
                    FailLock("Execution contained an invalid quantity or price: " + name);
                    return;
                }
                int processedBefore;
                processedOrderFills.TryGetValue(name, out processedBefore);
                processedOrderFills[name] = checked(processedBefore + quantity);
                int reportedFilled;
                reportedOrderFills.TryGetValue(name, out reportedFilled);
                bool executionExceededReport = processedOrderFills[name] > reportedFilled;
                if (executionExceededReport)
                    FailLock("Execution quantity exceeded the preceding order-update fill report: " + name);
                DateTime fillEt = ToEastern(time);
                NY125Candidate candidate = activeCandidate;
                if (name == candidate.SignalId)
                {
                    bool lateDuringClose = flattenRequested || paperCompletionPending;
                    int signedBeforeExecution = strategySignedQuantity;
                    cumulativeEntryQuantity = checked(cumulativeEntryQuantity + quantity);
                    if (!ApplyPaperExecution(execution.Order.OrderAction, price, quantity))
                    {
                        Print(Name + " CRITICAL: entry execution could not be reconciled. Manually flatten "
                            + ExpectedAccountName + ".");
                        return;
                    }
                    knownExecutionPositionWindow = true;
                    knownExecutionSignedBefore = signedBeforeExecution;
                    knownExecutionSignedAfter = strategySignedQuantity;
                    ledger.InPosition = strategySignedQuantity != 0;
                    paperAbandonPending = false;

                    if (quantityQuarantine)
                    {
                        ledger.InPosition = true;
                        CancelKnownBotOrdersForQuarantine();
                        PersistLedger();
                        Print(Name + " CRITICAL: an entry filled during MNQ quarantine; no new protection or offset was submitted. Reconcile "
                            + ExpectedAccountName + " manually.");
                        return;
                    }

                    // A late entry fill can net against an opposite position created by
                    // an exit race. Protect only the exposure newly opened in the
                    // candidate direction; protecting the full execution could reverse it.
                    int newlyOpenedCandidateQuantity =
                        NY125PaperPolicy.NewlyOpenedCandidateQuantity(
                            candidate.Side, signedBeforeExecution, strategySignedQuantity);
                    if (newlyOpenedCandidateQuantity > 0)
                        SubmitProtectionForEntryExecution(
                            price, newlyOpenedCandidateQuantity, signedBeforeExecution);
                    if (activeCandidate != candidate)
                        return;
                    if (executionExceededReport)
                        RequestPaperFlatten("EXECUTION_EXCEEDED_ORDER_REPORT", true);
                    else if (cumulativeEntryQuantity > candidate.Quantity)
                        RequestPaperFlatten("ENTRY_OVERFILL", true);
                    else if (newlyOpenedCandidateQuantity < quantity)
                        RequestPaperFlatten("ENTRY_FILL_NETTED_OPPOSITE_EXPOSURE", true);
                    else if (candidate.Sleeve == "TREND" && !ActualTrendRiskWithinBudget())
                        RequestPaperFlatten("ACTUAL_FILL_RISK_EXCEEDED_BUDGET", true);
                    else if (lateDuringClose)
                        RequestPaperFlatten("LATE_ENTRY_FILL_DURING_CLOSE", true);

                    if (activeCandidate != candidate)
                        return;
                    PersistLedger();
                    WriteEvent("ENTRY_FILL", name,
                        quantity + "@" + price.ToString("0.00", CultureInfo.InvariantCulture));
                    if (storageFault && activeCandidate == candidate && strategySignedQuantity != 0)
                        RequestPaperFlatten("STORAGE_FAILURE_AFTER_ENTRY_FILL", true);
                    return;
                }

                if (name.Contains("_S") || name.Contains("_T")
                    || name.EndsWith("_X", StringComparison.Ordinal))
                {
                    int signedBeforeExecution = strategySignedQuantity;
                    int openQuantityBefore = Math.Abs(signedBeforeExecution);
                    bool overfill = openQuantityBefore == 0 || quantity > openQuantityBefore;
                    if (!ApplyPaperExecution(execution.Order.OrderAction, price, quantity))
                    {
                        Print(Name + " CRITICAL: exit execution could not be reconciled. Manually flatten "
                            + ExpectedAccountName + ".");
                        return;
                    }
                    knownExecutionPositionWindow = true;
                    knownExecutionSignedBefore = signedBeforeExecution;
                    knownExecutionSignedAfter = strategySignedQuantity;
                    ledger.InPosition = strategySignedQuantity != 0;

                    if (quantityQuarantine)
                    {
                        ledger.InPosition = true;
                        CancelKnownBotOrdersForQuarantine();
                        PersistLedger();
                        Print(Name + " CRITICAL: an exit filled during MNQ quarantine; no offset was submitted. Reconcile "
                            + ExpectedAccountName + " manually.");
                        return;
                    }

                    // Cancel every possible over-exit path and request the remaining
                    // flatten before persistence; order callbacks may be reentrant.
                    if (strategySignedQuantity == 0)
                    {
                        paperCompletionPending = true;
                        pendingPaperExitEt = fillEt;
                        pendingPaperExitSource = "paper:" + name;
                        flattenRequested = true;
                        if (String.IsNullOrEmpty(flattenReason))
                            flattenReason = "POSITION_ZERO_CLEANUP";
                        CancelActiveOrders();
                        MaybeFinalizePaperTrade();
                    }
                    else
                    {
                        string reason = overfill
                            ? "EXIT_OVERFILL_REVERSED_POSITION"
                            : (name.EndsWith("_X", StringComparison.Ordinal)
                                ? "PARTIAL_MARKET_EXIT_FILL" : "PARTIAL_PROTECTIVE_FILL");
                        if (executionExceededReport)
                            reason = "EXECUTION_EXCEEDED_ORDER_REPORT";
                        // In the all-day paper experiment, an ordinary partial
                        // protective fill closes the remainder without locking.
                        // Keep fail-closed behavior for overfills, inconsistent
                        // reports, partial market exits, and the Sim101 strategy.
                        bool routinePartialProtectiveFill = AllDayTrendEntries
                            && !overfill && !executionExceededReport
                            && !name.EndsWith("_X", StringComparison.Ordinal);
                        RequestPaperFlatten(reason, !routinePartialProtectiveFill);
                    }

                    if (activeCandidate != candidate)
                        return;
                    PersistLedger();
                    WriteEvent("EXIT_FILL", name,
                        quantity + "@" + price.ToString("0.00", CultureInfo.InvariantCulture));
                    if (storageFault && strategySignedQuantity != 0)
                        RequestPaperFlatten("STORAGE_FAILURE_DURING_EXIT_RECONCILIATION", true);
                }
            }
            finally
            {
                try
                {
                    if (recoveryRequired)
                        AttemptFailClosedRecovery();
                }
                finally
                {
                    knownExecutionPositionWindow = priorKnownExecutionPositionWindow;
                    knownExecutionSignedBefore = priorKnownExecutionSignedBefore;
                    knownExecutionSignedAfter = priorKnownExecutionSignedAfter;
                }
            }
        }

        protected override void OnConnectionStatusUpdate(ConnectionStatusEventArgs connectionStatusUpdate)
        {
            if (State != State.Realtime || !realtimeInitialized || connectionStatusUpdate == null)
                return;
            if (Account == null || Account.Connection == null
                || !Object.ReferenceEquals(connectionStatusUpdate.Connection, Account.Connection))
                return;
            bool orderConnected = connectionStatusUpdate.Status == ConnectionStatus.Connected;
            bool priceConnected = connectionStatusUpdate.PriceStatus == ConnectionStatus.Connected;
            if (!stableConnectionObserved)
            {
                if (orderConnected && priceConnected)
                {
                    TryConfirmStableConnection(orderConnected, priceConnected, "status_event");
                    return;
                }
                if (!startupConnectionWaitLogged)
                {
                    startupConnectionWaitLogged = true;
                    WriteEvent("CONNECTION_WAIT", String.Empty,
                        "order=" + connectionStatusUpdate.Status
                        + ";price=" + connectionStatusUpdate.PriceStatus);
                    Print(Name + " waiting for stable " + ExpectedAccountName
                        + " order and price connections.");
                }
                return;
            }
            if (runtimeLocked)
            {
                AttemptFailClosedRecovery();
                return;
            }
            if (connectionRecoveryPending)
            {
                AdvanceConnectionRecovery(DateTime.UtcNow, "status_event");
                return;
            }
            if (orderConnected && priceConnected)
                return;

            string eligibilityDetail;
            bool flatRecoveryEligible = CanBeginFlatConnectionRecovery(out eligibilityDetail);
            if (NY125PaperPolicy.ShouldFailLockConnection(
                    stableConnectionObserved, orderConnected, priceConnected,
                    flatRecoveryEligible))
            {
                FailLock("Connection changed while flat recovery was unsafe: "
                    + eligibilityDetail + " Existing server-side state must be checked manually.");
                AttemptFailClosedRecovery();
                WriteEvent("CONNECTION_LOSS", String.Empty,
                    "order=" + connectionStatusUpdate.Status
                    + ";price=" + connectionStatusUpdate.PriceStatus
                    + ";recovery=locked");
                return;
            }

            BeginFlatConnectionRecovery(
                DateTime.UtcNow,
                connectionStatusUpdate.Status,
                connectionStatusUpdate.PriceStatus);
        }

        private bool CanBeginFlatConnectionRecovery(out string detail)
        {
            detail = String.Empty;
            if (runtimeLocked || recoveryRequired || recoveryInProgress)
                detail = "a prior fail-lock or recovery is active.";
            else if (storageFault || ownershipCompromised || quantityQuarantine)
                detail = "storage, ownership, or quantity safety is compromised.";
            else if (Account == null || Account.Connection == null
                || Account.Positions == null || Account.Orders == null)
                detail = "the account or its position/order collections are unavailable.";
            else if (!NY125PaperPolicy.AccountMatchesMode(
                    Account.Name, AllDayTrendEntries)
                || Instrument == null || Instrument.MasterInstrument == null
                || !String.Equals(Instrument.MasterInstrument.Name, "MNQ", StringComparison.Ordinal))
                detail = "the " + ExpectedAccountName + "/MNQ identity gate failed.";
            else if (ledger == null || ledger.InPosition)
                detail = "the persistent ledger is not provably flat.";
            else if (pendingShadowCandidate != null || shadowPosition != null
                || activeCandidate != null || strategySignedQuantity != 0)
                detail = "candidate or position state is active.";
            else if (entryOrder != null || marketExitOrder != null
                || protectiveOrders.Count != 0 || expectedOrderNames.Count != 0)
                detail = "adapter order state has not been fully released.";
            else if (flattenRequested || emergencyFlatten || paperCompletionPending
                || paperAbandonPending || marketExitSubmissionAttempted
                || knownExecutionPositionWindow)
                detail = "an execution, flatten, or completion transition is pending.";
            else if (reportedOrderFills.Count != 0 || processedOrderFills.Count != 0
                || HasAnyUnprocessedReportedFills()
                || HasExpectedAccountFillAwaitingProcessing())
                detail = "an order fill is not fully reconciled.";
            else
            {
                foreach (Position position in SnapshotAccountPositions())
                {
                    if (position != null && position.MarketPosition != MarketPosition.Flat
                        && position.Quantity != 0)
                    {
                        detail = ExpectedAccountName + " has an account position.";
                        break;
                    }
                }
                if (String.IsNullOrEmpty(detail))
                {
                    foreach (Order order in SnapshotAccountOrders())
                    {
                        if (IsOrderActive(order))
                        {
                            detail = ExpectedAccountName
                                + " has an active, suspended, or unknown order.";
                            break;
                        }
                    }
                }
            }
            return String.IsNullOrEmpty(detail);
        }

        private void BeginFlatConnectionRecovery(
            DateTime nowUtc,
            ConnectionStatus orderStatus,
            ConnectionStatus priceStatus)
        {
            connectionRecoveryPending = true;
            connectionIncidentStartedUtc = nowUtc;
            connectionDownStartedUtc = nowUtc;
            connectionBothConnectedSinceUtc = DateTime.MinValue;
            connectionRecoveryDispatchFailure = String.Empty;
            System.Threading.Interlocked.Exchange(ref connectionRecoveryDispatchFailed, 0);
            WriteEvent("CONNECTION_PAUSED", String.Empty,
                "order=" + orderStatus + ";price=" + priceStatus);
            WriteEvent("CONNECTION_LOSS", String.Empty,
                "order=" + orderStatus + ";price=" + priceStatus
                + ";recovery=flat_grace");
            Print(Name + " paused: " + ExpectedAccountName
                + " connection changed while flat; waiting for a stable reconnect.");
            ScheduleConnectionRecoveryCheck();
        }

        private void AdvanceConnectionRecovery(DateTime nowUtc, string source)
        {
            if (!connectionRecoveryPending || runtimeLocked)
                return;
            if (System.Threading.Interlocked.Exchange(
                    ref connectionRecoveryDispatchFailed, 0) != 0)
            {
                FailConnectionRecovery("Connection recovery timer dispatch failed: "
                    + (connectionRecoveryDispatchFailure ?? String.Empty));
                return;
            }
            if (connectionIncidentStartedUtc == DateTime.MinValue
                || NY125PaperPolicy.ConnectionIncidentTimedOut(
                    (nowUtc - connectionIncidentStartedUtc).TotalSeconds))
            {
                FailConnectionRecovery("The connection recovery incident exceeded 30 seconds.");
                return;
            }
            if (Account == null || Account.Connection == null)
            {
                FailConnectionRecovery("The " + ExpectedAccountName
                    + " connection became unavailable during recovery.");
                return;
            }

            bool orderConnected = Account.ConnectionStatus == ConnectionStatus.Connected
                && Account.Connection.Status == ConnectionStatus.Connected;
            bool priceConnected =
                Account.Connection.PriceStatus == ConnectionStatus.Connected;
            if (!orderConnected || !priceConnected)
            {
                connectionBothConnectedSinceUtc = DateTime.MinValue;
                if (connectionDownStartedUtc == DateTime.MinValue)
                    connectionDownStartedUtc = nowUtc;
                if (NY125PaperPolicy.ConnectionDownTimedOut(
                        (nowUtc - connectionDownStartedUtc).TotalSeconds))
                {
                    FailConnectionRecovery("An order or price channel remained down for 10 seconds.");
                    return;
                }
                ScheduleConnectionRecoveryCheck();
                return;
            }

            connectionDownStartedUtc = DateTime.MinValue;
            if (connectionBothConnectedSinceUtc == DateTime.MinValue)
            {
                connectionBothConnectedSinceUtc = nowUtc;
                WriteEvent("CONNECTION_STABILIZING", String.Empty,
                    "source=" + source);
                Print(Name + " reconnect observed; requiring 10 continuous stable seconds.");
            }
            if (!NY125PaperPolicy.ConnectionStableLongEnough(
                    (nowUtc - connectionBothConnectedSinceUtc).TotalSeconds))
            {
                ScheduleConnectionRecoveryCheck();
                return;
            }

            string reconciliationDetail;
            if (!TryReconcileFlatConnection(out reconciliationDetail))
            {
                FailConnectionRecovery("Stable reconnect reconciliation failed: "
                    + reconciliationDetail);
                return;
            }

            connectionRecoveryPending = false;
            connectionIncidentStartedUtc = DateTime.MinValue;
            connectionDownStartedUtc = DateTime.MinValue;
            connectionBothConnectedSinceUtc = DateTime.MinValue;
            DisposeConnectionRecoveryTimer();
            WriteEvent("CONNECTION_RECOVERED", String.Empty,
                "source=" + source + ";flat_reconciled=true");
            Print(Name + " recovered on flat " + ExpectedAccountName
                + " after a stable reconnect; entries resume on the next fresh bar.");
        }

        private bool TryReconcileFlatConnection(out string detail)
        {
            detail = String.Empty;
            if (Account == null || Account.Connection == null
                || Account.ConnectionStatus != ConnectionStatus.Connected
                || Account.Connection.Status != ConnectionStatus.Connected
                || Account.Connection.PriceStatus != ConnectionStatus.Connected)
            {
                detail = "both authoritative connection channels are not connected.";
                return false;
            }
            if (!CanBeginFlatConnectionRecovery(out detail))
                return false;
            if (!ShadowMode && EnablePaperOrders)
            {
                double accountCash;
                if (!TryGetAccountCash(out accountCash))
                {
                    detail = ExpectedAccountName + " CashValue is unavailable or invalid.";
                    return false;
                }
                if (Math.Abs(accountCash - ledger.Cash) > 0.05)
                {
                    detail = ExpectedAccountName + " CashValue does not match the paper ledger. Account="
                        + accountCash.ToString("0.00", CultureInfo.InvariantCulture)
                        + ", ledger=" + ledger.Cash.ToString("0.00", CultureInfo.InvariantCulture) + ".";
                    return false;
                }
            }
            accountCashMismatchAudits = 0;
            lastCashAuditEt = DateTime.MinValue;
            return true;
        }

        private void FailConnectionRecovery(string reason)
        {
            connectionRecoveryPending = false;
            DisposeConnectionRecoveryTimer();
            FailLock(reason);
            AttemptFailClosedRecovery();
            WriteEvent("CONNECTION_RECOVERY_FAILED", String.Empty, reason);
        }

        private void ScheduleConnectionRecoveryCheck()
        {
            if (!connectionRecoveryPending || runtimeLocked
                || State != State.Realtime || !realtimeInitialized)
                return;
            DisposeConnectionRecoveryTimer();
            connectionRecoveryTimer = new System.Threading.Timer(
                HandleConnectionRecoveryTimerElapsed,
                null,
                1000,
                System.Threading.Timeout.Infinite);
        }

        private void HandleConnectionRecoveryTimerElapsed(object state)
        {
            if (System.Threading.Interlocked.CompareExchange(
                    ref connectionRecoveryDispatchPending, 1, 0) != 0)
                return;
            try
            {
                TriggerCustomEvent(HandleConnectionRecoveryTimer, null);
            }
            catch (Exception exception)
            {
                connectionRecoveryDispatchFailure = exception.Message;
                System.Threading.Interlocked.Exchange(
                    ref connectionRecoveryDispatchFailed, 1);
                System.Threading.Interlocked.Exchange(
                    ref connectionRecoveryDispatchPending, 0);
            }
        }

        private void HandleConnectionRecoveryTimer(object state)
        {
            System.Threading.Interlocked.Exchange(
                ref connectionRecoveryDispatchPending, 0);
            if (State == State.Realtime && realtimeInitialized
                && connectionRecoveryPending)
                AdvanceConnectionRecovery(DateTime.UtcNow, "timer");
        }

        private void DisposeConnectionRecoveryTimer()
        {
            System.Threading.Timer timer = connectionRecoveryTimer;
            connectionRecoveryTimer = null;
            if (timer != null)
                timer.Dispose();
        }

        private void TryConfirmStableConnection(
            bool orderConnected,
            bool priceConnected,
            string source)
        {
            if (stableConnectionObserved || runtimeLocked || !realtimeInitialized
                || !orderConnected || !priceConnected)
                return;
            if (Account == null || Account.Connection == null
                || !NY125PaperPolicy.AccountMatchesMode(
                    Account.Name, AllDayTrendEntries))
                return;
            if (Account.Provider != NinjaTrader.Cbi.Provider.Simulator)
            {
                FailLock("Account provider must be Simulator; live routes are disabled. account_provider=" + Account.Provider);
                return;
            }
            if (HasAnyAccountExposure())
            {
                FailLock(ExpectedAccountName
                    + " must have no positions or active orders when this adapter starts. It never adopts or cancels unrelated exposure.");
                return;
            }
            string startupFlatDetail;
            if (!CanBeginFlatConnectionRecovery(out startupFlatDetail))
            {
                FailLock(ExpectedAccountName + " startup state was not provably flat: "
                    + startupFlatDetail);
                return;
            }
            if (!ShadowMode && EnablePaperOrders)
            {
                double accountCash;
                if (!TryGetAccountCash(out accountCash))
                {
                    FailLock(ExpectedAccountName
                        + " CashValue was unavailable or invalid after the connection became ready.");
                    return;
                }
                if (Math.Abs(accountCash - ledger.Cash) > 0.05)
                {
                    FailLock(ExpectedAccountName
                        + " CashValue does not match the paper ledger. Account="
                        + accountCash.ToString("0.00", CultureInfo.InvariantCulture)
                        + ", ledger=" + ledger.Cash.ToString("0.00", CultureInfo.InvariantCulture)
                        + ". Reset/reconcile both before enabling orders.");
                    return;
                }
            }
            stableConnectionObserved = true;
            startupConnectionWaitLogged = false;
            WriteEvent("CONNECTION_READY", String.Empty, "source=" + source);
            if (storageFault)
                return;
            DateTime newsCheckUtc = DateTime.UtcNow;
            DateTime newsCheckEt = TimeZoneInfo.ConvertTimeFromUtc(newsCheckUtc, easternZone);
            string startupNewsReason;
            if (!NY125NewsPolicy.CanEnter(newsCheckEt, newsCheckUtc,
                    Path.Combine(storageFolder, "reviewed-news.txt"), out startupNewsReason))
            {
                lastNewsNotification = newsCheckEt.ToString("yyyyMMdd", CultureInfo.InvariantCulture)
                    + "|" + startupNewsReason;
                WriteEvent("NEWS_BLOCKED", String.Empty, startupNewsReason);
                if (storageFault)
                    return;
            }
            Print(Name + " ready on " + ExpectedAccountName + ". ShadowMode=" + ShadowMode
                + ", EnablePaperOrders=" + EnablePaperOrders);
        }

        private void InitializeRealtimeSafety()
        {
            if (AllDayTrendEntries)
            {
                FailLock("This research adapter permits NY entries only.");
                return;
            }
            if (Account == null || !NY125PaperPolicy.AccountMatchesMode(
                    Account.Name, AllDayTrendEntries))
            {
                FailLock("Account.Name must be exactly " + ExpectedAccountName
                    + " for the selected entry-window mode.");
                return;
            }
            try
            {
                Directory.CreateDirectory(storageFolder);
                instanceLock = new FileStream(
                    Path.Combine(storageFolder,
                        NY125PaperPolicy.InstanceLockFileName(
                            AllDayTrendEntries)),
                    FileMode.OpenOrCreate,
                    FileAccess.ReadWrite,
                    FileShare.None);
            }
            catch (Exception exception)
            {
                FailLock("Another adapter instance may be running, or the lock file is unavailable: " + exception.Message);
                return;
            }
            if (Instrument == null || Instrument.MasterInstrument == null
                || !String.Equals(Instrument.MasterInstrument.Name, "MNQ", StringComparison.Ordinal))
            {
                FailLock("The strategy requires an MNQ futures contract.");
                return;
            }
            if (BarsPeriod == null || BarsPeriod.BarsPeriodType != BarsPeriodType.Minute || BarsPeriod.Value != 1)
            {
                FailLock("The strategy requires a one-minute chart.");
                return;
            }
            if (Math.Abs(TickSize - 0.25) > 1e-9)
            {
                FailLock("The MNQ tick size must be exactly 0.25 point.");
                return;
            }
            try
            {
                if (ResetLedgerThisEnable && File.Exists(statePath))
                    File.Delete(statePath);
            }
            catch (Exception exception)
            {
                LatchStorageFault("reset ledger", exception);
                return;
            }
            try
            {
                ledger = LoadLedger();
            }
            catch (Exception exception)
            {
                FailLock("Persistent ledger validation failed: " + exception.Message);
                return;
            }
            if (ledger.InPosition)
            {
                FailLock("The persisted ledger says an earlier run ended in-position. Reconcile "
                    + ExpectedAccountName + " manually before resetting the ledger.");
                return;
            }
            if (!String.Equals(ledger.Terminal, "unfinished", StringComparison.Ordinal))
            {
                FailLock("The persisted ledger is terminal: " + ledger.Terminal
                    + ". Reset " + ExpectedAccountName
                    + " and explicitly reset the ledger before another run.");
                return;
            }
            try
            {
                if (!File.Exists(eventPath))
                    File.WriteAllText(eventPath, "utc_time,event,signal,detail" + Environment.NewLine);
            }
            catch (Exception exception)
            {
                LatchStorageFault("initialize event log", exception);
                return;
            }
            realtimeInitialized = true;
            SubscribeAccountEvents();
            WriteEvent("START", String.Empty,
                "mode=" + (ShadowMode ? "shadow" : (EnablePaperOrders ? "paper" : "signals_only"))
                + ";account=" + ExpectedAccountName
                + ";entry_window=" + (AllDayTrendEntries ? "all_day" : "ny_middle")
                + ";instrument=" + Instrument.FullName
                + ";connection=awaiting_stable"
                + ";partial_protective_policy=" + (AllDayTrendEntries ? "flatten_no_lock_v1" : "fail_closed"));
            if (storageFault)
                return;
            Print(Name + " initialized on " + ExpectedAccountName
                + "; waiting for stable order and price connections.");
        }

        private void TryCandidate(NY125Candidate candidate)
        {
            if (candidate == null || runtimeLocked || IsBusy())
                return;
            string decision;
            int quantity;
            if (candidate.Sleeve == "TREND")
                quantity = NY125PaperPolicy.TrendQuantity(
                    ledger.Cash, ledger.Floor, ledger.SessionStartCash,
                    ledger.LossStreak, ledger.SessionPaused,
                    candidate.PlannedLoss, out decision);
            else
                quantity = NY125PaperPolicy.CashQuantity(
                    ledger.Cash, ledger.Floor, ledger.SessionStartCash,
                    ledger.LossStreak, ledger.SessionPaused, out decision);

            candidate.Quantity = Math.Min(NY125PaperPolicy.MaximumContracts, quantity);
            WriteEvent("DECISION", candidate.SignalId,
                candidate.Sleeve + ";decision=" + decision
                + ";qty=" + candidate.Quantity
                + ";cash=" + ledger.Cash.ToString("0.00", CultureInfo.InvariantCulture)
                + ";floor=" + ledger.Floor.ToString("0.00", CultureInfo.InvariantCulture)
                + ";planned_loss=" + candidate.PlannedLoss.ToString("0.00", CultureInfo.InvariantCulture));
            if (storageFault)
                return;

            if (decision == "protected_halt")
            {
                ledger.Terminal = "protected_halt";
                PersistLedger();
                return;
            }
            if (candidate.Quantity < 1)
                return;

            if (ShadowMode || !EnablePaperOrders)
            {
                pendingShadowCandidate = candidate;
                return;
            }
            SubmitPaperEntry(candidate);
        }

        private void SubmitPaperEntry(NY125Candidate candidate)
        {
            if (!CanSubmitPaperOrder(false))
                return;
            activeCandidate = candidate;
            bracketSequence = 0;
            strategySignedQuantity = 0;
            cumulativeEntryQuantity = 0;
            openEntryQuantity = 0;
            openEntryNotional = 0;
            tradeNetPnl = 0;
            flattenRequested = false;
            emergencyFlatten = false;
            paperCompletionPending = false;
            paperAbandonPending = false;
            pendingPaperExitEt = DateTime.MinValue;
            pendingPaperExitSource = String.Empty;
            marketExitSubmissionAttempted = false;
            protectiveOrders.Clear();
            expectedOrderNames.Clear();
            cancelRequestedNames.Clear();
            reportedOrderFills.Clear();
            processedOrderFills.Clear();
            OrderAction action = candidate.Side == 1 ? OrderAction.Buy : OrderAction.SellShort;
            expectedOrderNames.Add(candidate.SignalId);
            Order submittedEntry = SubmitOrderUnmanaged(
                0, action, OrderType.Market, candidate.Quantity,
                0.0, 0.0, String.Empty, candidate.SignalId);
            if (activeCandidate != candidate)
                return;
            if (submittedEntry == null)
            {
                paperAbandonPending = true;
                FailLock("Entry submission returned null; no order was accepted.");
                MaybeFinalizePaperTrade();
                return;
            }
            if (entryOrder == null)
                entryOrder = submittedEntry;
        }

        private void SubmitProtectionForEntryExecution(
            double fillPrice,
            int fillQuantity,
            int signedBeforeExecution)
        {
            if (!CanSubmitPaperProtection(signedBeforeExecution)
                || activeCandidate == null || fillQuantity <= 0)
                return;
            NY125Candidate candidate = activeCandidate;
            bracketSequence++;
            string suffix = bracketSequence.ToString("00", CultureInfo.InvariantCulture);
            string oco = candidate.SignalId + "_O" + suffix;
            string stopName = candidate.SignalId + "_S" + suffix;
            string targetName = candidate.SignalId + "_T" + suffix;
            OrderAction exitAction = candidate.Side == 1 ? OrderAction.Sell : OrderAction.BuyToCover;
            double stop;
            double trendRisk = Double.NaN;
            double trendTarget = Double.NaN;
            if (candidate.Sleeve == "TREND")
            {
                stop = RoundExitAdverse(candidate.StructuralStop, candidate.Side);
                trendRisk = (fillPrice - stop) * candidate.Side;
                if (trendRisk <= 0)
                {
                    RequestPaperFlatten("INVALID_FILL_ADJUSTED_RISK", true);
                    return;
                }
                trendTarget = NY125PaperPolicy.TrendTarget(fillPrice, stop, candidate.Side, TickSize);
            }
            else
            {
                double riskPoints = Math.Max(
                    TickSize,
                    (NY125PaperPolicy.CashEmergencyStopDollars - NY125PaperPolicy.RoundTripCommission)
                    / NY125PaperPolicy.MnqPointValue);
                stop = RoundExitAdverse(fillPrice - candidate.Side * riskPoints, candidate.Side);
            }
            expectedOrderNames.Add(stopName);
            Order stopOrder = SubmitOrderUnmanaged(
                0, exitAction, OrderType.StopMarket, fillQuantity,
                0.0, stop, candidate.Sleeve == "TREND" ? oco : String.Empty, stopName);
            if (stopOrder == null)
            {
                RequestPaperFlatten("STOP_SUBMISSION_RETURNED_NULL", true);
                return;
            }
            if (activeCandidate != candidate || strategySignedQuantity == 0)
                return;
            if (!protectiveOrders.Contains(stopOrder))
                protectiveOrders.Add(stopOrder);

            if (candidate.Sleeve == "TREND")
            {
                if (flattenRequested || runtimeLocked)
                    return;
                expectedOrderNames.Add(targetName);
                Order targetOrder = SubmitOrderUnmanaged(
                    0, exitAction, OrderType.Limit, fillQuantity,
                    trendTarget, 0.0, oco, targetName);
                if (targetOrder == null)
                {
                    RequestPaperFlatten("TARGET_SUBMISSION_RETURNED_NULL", true);
                    return;
                }
                if (activeCandidate != candidate || strategySignedQuantity == 0)
                    return;
                if (!protectiveOrders.Contains(targetOrder))
                    protectiveOrders.Add(targetOrder);
            }
            WriteEvent("PROTECTION_SUBMITTED", candidate.SignalId,
                "qty=" + fillQuantity + ";stop=" + stop.ToString("0.00", CultureInfo.InvariantCulture));
            if (storageFault && activeCandidate == candidate && strategySignedQuantity != 0)
                RequestPaperFlatten("STORAGE_FAILURE_AFTER_PROTECTION", true);
        }

        private bool ActualTrendRiskWithinBudget()
        {
            if (activeCandidate == null || activeCandidate.Sleeve != "TREND"
                || openEntryQuantity <= 0 || openEntryQuantity != Math.Abs(strategySignedQuantity))
                return false;
            double averageEntry = openEntryNotional / openEntryQuantity;
            double stop = RoundExitAdverse(activeCandidate.StructuralStop, activeCandidate.Side);
            double riskPoints = (averageEntry - stop) * activeCandidate.Side;
            if (riskPoints <= 0 || Double.IsNaN(riskPoints) || Double.IsInfinity(riskPoints))
                return false;
            double riskPerContract = NY125PaperPolicy.CeilHalfDollar(
                (riskPoints + NY125PaperPolicy.ExitSlippagePoints)
                * NY125PaperPolicy.MnqPointValue
                + NY125PaperPolicy.RoundTripCommission);
            double actualRisk = riskPerContract * openEntryQuantity;
            double budget = NY125PaperPolicy.TrendRiskBudget(
                ledger.Cash, ledger.Floor, ledger.SessionStartCash);
            return actualRisk <= budget + 1e-9;
        }

        private bool ApplyPaperExecution(OrderAction action, double price, int quantity)
        {
            int signedDelta;
            switch (action)
            {
                case OrderAction.Buy:
                case OrderAction.BuyToCover:
                    signedDelta = quantity;
                    break;
                case OrderAction.Sell:
                case OrderAction.SellShort:
                    signedDelta = -quantity;
                    break;
                default:
                    FailLock("Unsupported paper execution action: " + action);
                    return false;
            }

            int oldSigned = strategySignedQuantity;
            if (openEntryQuantity != Math.Abs(oldSigned))
            {
                FailLock("Tracked quantity and open-cost basis diverged before an execution.");
                return false;
            }
            tradeNetPnl -= NY125PaperPolicy.PerSideCommission * quantity;
            if (oldSigned == 0 || Math.Sign(oldSigned) == Math.Sign(signedDelta))
            {
                openEntryNotional += price * quantity;
                openEntryQuantity += quantity;
            }
            else
            {
                int closingQuantity = Math.Min(Math.Abs(oldSigned), quantity);
                double averageEntry = openEntryQuantity > 0
                    ? openEntryNotional / openEntryQuantity : price;
                tradeNetPnl += (price - averageEntry) * Math.Sign(oldSigned)
                    * NY125PaperPolicy.MnqPointValue * closingQuantity;
                openEntryQuantity -= closingQuantity;
                openEntryNotional -= averageEntry * closingQuantity;
                int openingQuantity = quantity - closingQuantity;
                if (openEntryQuantity == 0)
                    openEntryNotional = 0.0;
                if (openingQuantity > 0)
                {
                    openEntryQuantity = openingQuantity;
                    openEntryNotional = price * openingQuantity;
                }
            }
            strategySignedQuantity = checked(oldSigned + signedDelta);
            if (openEntryQuantity != Math.Abs(strategySignedQuantity))
            {
                FailLock("Tracked quantity and open-cost basis diverged after an execution.");
                return false;
            }
            return true;
        }

        private void RequestPaperFlatten(string reason, bool emergency)
        {
            if (activeCandidate == null)
                return;
            if (emergency)
            {
                if (!runtimeLocked || String.IsNullOrEmpty(lockReason))
                    lockReason = reason;
                runtimeLocked = true;
                recoveryRequired = true;
            }
            flattenRequested = true;
            flattenReason = reason;
            emergencyFlatten = emergencyFlatten || emergency;
            if (quantityQuarantine)
            {
                CancelKnownBotOrdersForQuarantine();
                return;
            }
            // OnOrderUpdate precedes OnExecutionUpdate. Preserve all orders until
            // every fill already reported by NinjaTrader has updated local quantity.
            if (HasAnyUnprocessedReportedFills() || HasExpectedAccountFillAwaitingProcessing())
                return;
            string ownershipDetail;
            if (!CanMutateOwnedExposure(out ownershipDetail))
            {
                FailLock("Automated cancel/flatten was refused before touching protection: "
                    + ownershipDetail + " Reconcile " + ExpectedAccountName
                    + " manually.");
                return;
            }
            RequestCancelOnce(entryOrder);
            foreach (Order order in protectiveOrders.ToArray())
                RequestCancelOnce(order);
            MaybeSubmitPaperMarketExit();
        }

        private void MaybeSubmitPaperMarketExit()
        {
            if (quantityQuarantine || ownershipCompromised
                || !flattenRequested || activeCandidate == null || strategySignedQuantity == 0
                || IsOrderActive(marketExitOrder) || marketExitSubmissionAttempted)
                return;
            if (HasAnyUnprocessedReportedFills() || HasExpectedAccountFillAwaitingProcessing())
                return;
            if (IsOrderActive(entryOrder) || protectiveOrders.Any(IsOrderActive))
                return;
            if (!CanSubmitPaperOrder(true))
                return;
            string ownershipDetail;
            if (!CanMutateOwnedExposure(out ownershipDetail))
            {
                FailLock("Recovery will not submit an offset: " + ownershipDetail
                    + " Reconcile " + ExpectedAccountName + " manually.");
                return;
            }
            int quantity = Math.Abs(strategySignedQuantity);
            OrderAction action = strategySignedQuantity > 0 ? OrderAction.Sell : OrderAction.BuyToCover;
            NY125Candidate candidate = activeCandidate;
            string exitName = candidate.SignalId + "_X";
            expectedOrderNames.Add(exitName);
            marketExitSubmissionAttempted = true;
            Order submittedExit = SubmitOrderUnmanaged(
                0, action, OrderType.Market, quantity,
                0.0, 0.0, String.Empty, exitName);
            if (activeCandidate != candidate)
                return;
            if (submittedExit == null)
            {
                FailLock("Flatten submission returned null. Manually flatten "
                    + ExpectedAccountName + ".");
                return;
            }
            if (marketExitOrder == null)
                marketExitOrder = submittedExit;
        }

        private void ProcessShadowBar(DateTime barStartEt, DateTime barEndEt)
        {
            if (!ShadowMode && EnablePaperOrders)
                return;

            if (shadowPosition != null && shadowPosition.ExitAtEt != DateTime.MinValue
                && barStartEt >= shadowPosition.ExitAtEt)
            {
                double exitFill = RoundExitAdverse(Open[0] - shadowPosition.NY125Candidate.Side
                    * NY125PaperPolicy.ExitSlippagePoints,
                    shadowPosition.NY125Candidate.Side);
                CloseShadow(exitFill, shadowPosition.ExitAtEt, "time");
            }

            if (pendingShadowCandidate != null && shadowPosition == null)
            {
                if (barStartEt == pendingShadowCandidate.DecisionEt)
                {
                    OpenShadow(Open[0], pendingShadowCandidate);
                    pendingShadowCandidate = null;
                }
                else if (barStartEt > pendingShadowCandidate.DecisionEt)
                {
                    WriteEvent("SHADOW_ENTRY_MISSED", pendingShadowCandidate.SignalId, "data gap or restart");
                    pendingShadowCandidate = null;
                }
            }

            if (shadowPosition == null)
                return;

            int side = shadowPosition.NY125Candidate.Side;
            bool stopHit = side == 1 ? Low[0] <= shadowPosition.StopPrice : High[0] >= shadowPosition.StopPrice;
            bool targetHit = shadowPosition.HasTarget
                && (side == 1 ? High[0] >= shadowPosition.TargetPrice : Low[0] <= shadowPosition.TargetPrice);
            if (stopHit)
            {
                double reference = side == 1
                    ? Math.Min(Open[0], shadowPosition.StopPrice)
                    : Math.Max(Open[0], shadowPosition.StopPrice);
                double exitFill = RoundExitAdverse(
                    reference - side * NY125PaperPolicy.ExitSlippagePoints,
                    side);
                CloseShadow(exitFill, barEndEt, "stop_first");
                return;
            }
            if (targetHit)
            {
                double exitFill = RoundExitAdverse(
                    shadowPosition.TargetPrice - side * NY125PaperPolicy.ExitSlippagePoints,
                    side);
                CloseShadow(exitFill, barEndEt, "target");
                return;
            }
            if (barEndEt >= shadowPosition.NY125Candidate.PlannedExitEt)
                shadowPosition.ExitAtEt = shadowPosition.NY125Candidate.PlannedExitEt;
        }

        private void OpenShadow(double openPrice, NY125Candidate candidate)
        {
            double entry = RoundEntryAdverse(
                openPrice + candidate.Side * NY125PaperPolicy.EntrySlippagePoints,
                candidate.Side);
            double stop;
            double target = Double.NaN;
            bool hasTarget = candidate.Sleeve == "TREND";
            if (hasTarget)
            {
                stop = RoundExitAdverse(candidate.StructuralStop, candidate.Side);
                double risk = (entry - stop) * candidate.Side;
                if (risk <= 0)
                {
                    WriteEvent("SHADOW_REJECT", candidate.SignalId, "invalid fill-adjusted risk");
                    return;
                }
                target = NY125PaperPolicy.TrendTarget(entry, stop, candidate.Side, TickSize);
            }
            else
            {
                double riskPoints = Math.Max(
                    TickSize,
                    (NY125PaperPolicy.CashEmergencyStopDollars - NY125PaperPolicy.RoundTripCommission)
                    / NY125PaperPolicy.MnqPointValue);
                stop = RoundExitAdverse(entry - candidate.Side * riskPoints, candidate.Side);
            }
            shadowPosition = new NY125ShadowPosition
            {
                NY125Candidate = candidate,
                EntryPrice = entry,
                StopPrice = stop,
                TargetPrice = target,
                HasTarget = hasTarget
            };
            ledger.InPosition = true;
            PersistLedger();
            WriteEvent("SHADOW_ENTRY", candidate.SignalId,
                candidate.Quantity + "@" + entry.ToString("0.00", CultureInfo.InvariantCulture));
        }

        private void CloseShadow(double exitPrice, DateTime exitEt, string reason)
        {
            if (shadowPosition == null)
                return;
            NY125Candidate candidate = shadowPosition.NY125Candidate;
            double net = ((exitPrice - shadowPosition.EntryPrice) * candidate.Side
                * NY125PaperPolicy.MnqPointValue
                - NY125PaperPolicy.RoundTripCommission)
                * candidate.Quantity;
            WriteEvent("SHADOW_EXIT", candidate.SignalId,
                reason + ";" + candidate.Quantity + "@" + exitPrice.ToString("0.00", CultureInfo.InvariantCulture)
                + ";net=" + net.ToString("0.00", CultureInfo.InvariantCulture));
            CompleteTrade(net, exitEt, "shadow:" + reason);
            shadowPosition = null;
        }

        private void CompleteTrade(double netPnl, DateTime exitEt, string source)
        {
            ledger.Cash += netPnl;
            if (netPnl < 0)
                ledger.LossStreak++;
            else if (netPnl > 0)
                ledger.LossStreak = 0;
            if (ledger.LossStreak >= 3)
                ledger.SessionPaused = true;
            ledger.FreeAtUtc = ToUtc(exitEt.AddMinutes(ReentryMinutes));
            ledger.InPosition = false;

            if (ledger.Cash <= ledger.Floor + 1e-9)
                ledger.Terminal = "breached";
            else if (ledger.Cash - ledger.Floor <= NY125PaperPolicy.Reserve + 1e-9)
                ledger.Terminal = "protected_halt";
            PersistLedger();
            WriteEvent("LEDGER_CLOSE", String.Empty,
                source + ";net=" + netPnl.ToString("0.00", CultureInfo.InvariantCulture)
                + ";cash=" + ledger.Cash.ToString("0.00", CultureInfo.InvariantCulture)
                + ";floor=" + ledger.Floor.ToString("0.00", CultureInfo.InvariantCulture)
                + ";terminal=" + ledger.Terminal);
            if (NY125PaperPolicy.ProfitStopReached(ledger.Cash, ledger.SessionStartCash)
                && lastProfitStopDate != exitEt.Date)
            {
                lastProfitStopDate = exitEt.Date;
                WriteEvent("PROFIT_STOP", String.Empty, "realized_session_profit_reached_300");
            }
            if (ledger.Terminal != "unfinished")
            {
                runtimeLocked = true;
                lockReason = "Ledger reached terminal state " + ledger.Terminal;
                Print(Name + ": " + lockReason);
            }
        }

        private NY125Candidate NewTrendCandidate(TrendSignalSnapshot trend, DateTime decisionEt)
        {
            string signal = BuildSignalId(decisionEt, "T", trend.Side);
            return new NY125Candidate
            {
                Sleeve = "TREND",
                Side = trend.Side,
                DecisionEt = decisionEt,
                PlannedExitEt = decisionEt.AddMinutes(10),
                SignalClose = trend.SignalClose,
                StructuralStop = trend.StructuralStop,
                PlannedLoss = NY125PaperPolicy.PlannedTrendLoss(
                    trend.Side, trend.SignalClose, trend.StructuralStop),
                SignalId = signal
            };
        }

        private NY125Candidate NewCashCandidate(DateTime decisionEt)
        {
            return new NY125Candidate
            {
                Sleeve = "CASH",
                Side = cashSide,
                DecisionEt = decisionEt,
                PlannedExitEt = decisionEt.Date.AddHours(16),
                SignalClose = Close[0],
                StructuralStop = Double.NaN,
                PlannedLoss = NY125PaperPolicy.CashEmergencyStopDollars,
                SignalId = BuildSignalId(decisionEt, "C", cashSide)
            };
        }

        private string BuildSignalId(DateTime decisionEt, string sleeve, int side)
        {
            return StrategyCode + "_" + decisionEt.ToString("yyyyMMdd_HHmm", CultureInfo.InvariantCulture)
                + "_" + sleeve + (side == 1 ? "L" : "S");
        }

        private struct TrendSignalSnapshot
        {
            public bool HasSignal;
            public int Side;
            public double SignalClose;
            public double StructuralStop;
        }

        private TrendSignalSnapshot UpdateMinuteFeatures(DateTime barStartEt, DateTime barEndEt)
        {
            double open = Open[0];
            double high = High[0];
            double low = Low[0];
            double close = Close[0];
            double volume = Volume[0];
            double priorHigh = previousMinuteHigh;
            double priorLow = previousMinuteLow;

            double volumeMedian = volumes.Count >= 20 ? MedianValue(volumes) : Double.NaN;
            double atrMedian = atrHistory240.Count >= 120 ? MedianValue(atrHistory240) : Double.NaN;

            minuteCount++;
            if (minuteCount == 1)
            {
                minuteEma8 = close;
                minuteEma20 = close;
            }
            else
            {
                minuteEma8 = (2.0 / 9.0) * close + (7.0 / 9.0) * minuteEma8;
                minuteEma20 = (2.0 / 21.0) * close + (19.0 / 21.0) * minuteEma20;
            }
            double tr = minuteCount == 1
                ? high - low
                : Math.Max(high - low, Math.Max(Math.Abs(high - previousMinuteClose), Math.Abs(low - previousMinuteClose)));
            EnqueueLimited(trueRanges, tr, 14);
            double atr = trueRanges.Count == 14 ? trueRanges.Average() : Double.NaN;

            EnqueueLimited(lows4, low, 4);
            EnqueueLimited(highs4, high, 4);
            bool indicatorReady = minuteCount >= 20 && !Double.IsNaN(atr);
            bool rawLongTouch = indicatorReady && low <= minuteEma20 + 0.20 * atr;
            bool rawShortTouch = indicatorReady && high >= minuteEma20 - 0.20 * atr;
            EnqueueLimited(longTouches4, rawLongTouch, 4);
            EnqueueLimited(shortTouches4, rawShortTouch, 4);

            string sessionLabel = FuturesSessionLabel(barStartEt);
            if (!String.Equals(sessionLabel, vwapSessionLabel, StringComparison.Ordinal))
            {
                vwapSessionLabel = sessionLabel;
                vwapVolume = 0.0;
                vwapNumerator = 0.0;
            }
            double typical = (high + low + close) / 3.0;
            vwapVolume += Math.Max(0.0, volume);
            vwapNumerator += Math.Max(0.0, volume) * typical;
            double vwap = vwapVolume > 0 ? vwapNumerator / vwapVolume : Double.NaN;

            bool finite = indicatorReady && minuteCount >= 20 && lows4.Count >= 2
                && highs4.Count >= 2 && !Double.IsNaN(volumeMedian) && volumeMedian > 0
                && !Double.IsNaN(atrMedian) && atrMedian > 0
                && latestFiveReady && !Double.IsNaN(vwap);
            double barRange = high - low;
            double body = Math.Abs(close - open);
            double volumeRatio = finite ? volume / volumeMedian : Double.NaN;
            bool longRaw = finite && latestFiveTrendLong && minuteEma8 >= minuteEma20
                && close > vwap && longTouches4.Any(value => value)
                && close > priorHigh && close > open
                && body >= 0.15 * atr
                && NY125PaperPolicy.BaseRawVolumeEligible(volumeRatio)
                && barRange > 0 && close >= low + 0.60 * barRange;
            bool shortRaw = finite && latestFiveTrendShort && minuteEma8 <= minuteEma20
                && close < vwap && shortTouches4.Any(value => value)
                && close < priorLow && close < open
                && body >= 0.15 * atr
                && NY125PaperPolicy.BaseRawVolumeEligible(volumeRatio)
                && barRange > 0 && close <= low + 0.40 * barRange;
            bool longSignal = longRaw && !priorRawLong5.Any(value => value);
            bool shortSignal = shortRaw && !priorRawShort5.Any(value => value);
            EnqueueLimited(priorRawLong5, longRaw, 5);
            EnqueueLimited(priorRawShort5, shortRaw, 5);

            TrendSignalSnapshot snapshot = new TrendSignalSnapshot();
            if ((longSignal ^ shortSignal)
                && NY125PaperPolicy.FrozenCandidateVolumeEligible(volumeRatio))
            {
                int side = longSignal ? 1 : -1;
                double stop = NY125PaperPolicy.RawStructuralStop(
                    side, lows4.Min(), highs4.Max(), close, atr, TickSize);
                double distance = (close - stop) * side;
                if (distance > 0 && distance <= 2.5 * atr)
                {
                    snapshot.HasSignal = true;
                    snapshot.Side = side;
                    snapshot.SignalClose = close;
                    snapshot.StructuralStop = stop;
                }
            }

            if (!Double.IsNaN(atr))
                EnqueueLimited(atrHistory240, atr, 240);
            EnqueueLimited(volumes, volume, 30);
            previousMinuteClose = close;
            previousMinuteHigh = high;
            previousMinuteLow = low;
            return snapshot;
        }

        private void UpdateFiveMinuteAggregate(DateTime barEndEt)
        {
            if (fiveAggregateCount == 0)
            {
                fiveOpen = Open[0];
                fiveHigh = High[0];
                fiveLow = Low[0];
            }
            else
            {
                fiveHigh = Math.Max(fiveHigh, High[0]);
                fiveLow = Math.Min(fiveLow, Low[0]);
            }
            fiveClose = Close[0];
            fiveAggregateCount++;
            if (barEndEt.Minute % 5 != 0)
                return;
            if (fiveAggregateCount != 5)
            {
                ResetFiveAggregate();
                latestFiveReady = false;
                return;
            }

            double tr = hasPriorFiveClose
                ? Math.Max(fiveHigh - fiveLow,
                    Math.Max(Math.Abs(fiveHigh - priorFiveClose), Math.Abs(fiveLow - priorFiveClose)))
                : fiveHigh - fiveLow;
            double ema20 = fiveEma20.Add(fiveClose);
            double ema50 = fiveEma50.Add(fiveClose);
            double atr14 = fiveAtr14.Add(tr);
            double lag3 = fiveEma20Lag.Count >= 3 ? fiveEma20Lag.Peek() : Double.NaN;
            EnqueueLimited(fiveEma20Lag, ema20, 3);
            latestFiveReady = !Double.IsNaN(ema20) && !Double.IsNaN(ema50)
                && !Double.IsNaN(atr14) && !Double.IsNaN(lag3) && atr14 > 0;
            latestFiveTrendLong = latestFiveReady && ema20 > ema50 && fiveClose > ema20 && ema20 > lag3;
            latestFiveTrendShort = latestFiveReady && ema20 < ema50 && fiveClose < ema20 && ema20 < lag3;
            latestFiveAtr = atr14;
            latestFiveStrength = latestFiveReady ? Math.Abs(ema20 - ema50) / atr14 : Double.NaN;
            priorFiveClose = fiveClose;
            hasPriorFiveClose = true;
            ResetFiveAggregate();
        }

        private void UpdateCashState(DateTime barStartEt, DateTime barEndEt)
        {
            if (rthDate != barStartEt.Date)
                ResetCashDay(barStartEt.Date);
            TimeSpan startClock = barStartEt.TimeOfDay;
            bool inRth = startClock >= new TimeSpan(9, 30, 0) && startClock < new TimeSpan(16, 0, 0);
            if (!inRth)
                return;
            if (rthBarCount == 0)
                rthContinuous = startClock == new TimeSpan(9, 30, 0);
            else
                rthContinuous = rthContinuous && startClock == new TimeSpan(9, 30, 0).Add(TimeSpan.FromMinutes(rthBarCount));
            rthBarCount++;

            if (startClock >= new TimeSpan(9, 30, 0) && startClock < new TimeSpan(10, 0, 0))
            {
                if (openingBarCount == 0)
                    openingContinuous = startClock == new TimeSpan(9, 30, 0);
                else
                    openingContinuous = openingContinuous
                        && startClock == new TimeSpan(9, 30, 0).Add(TimeSpan.FromMinutes(openingBarCount));
                openingBarCount++;
                if (barEndEt.TimeOfDay == new TimeSpan(10, 0, 0))
                {
                    if (openingContinuous && openingBarCount == 30 && priorRthValid)
                    {
                        double move = Close[0] - priorRthClose;
                        cashSide = move > 0 ? 1 : (move < 0 ? -1 : 0);
                        cashSignalDate = cashSide == 0 ? DateTime.MinValue : barStartEt.Date;
                    }
                }
            }
            if (barEndEt.TimeOfDay == new TimeSpan(16, 0, 0))
            {
                priorRthDate = barStartEt.Date;
                priorRthValid = rthContinuous && rthBarCount == 390;
                if (priorRthValid)
                    priorRthClose = Close[0];
            }
        }

        private void ResetMinuteFeatures()
        {
            minuteCount = 0;
            minuteEma8 = Double.NaN;
            minuteEma20 = Double.NaN;
            previousMinuteClose = Double.NaN;
            previousMinuteHigh = Double.NaN;
            previousMinuteLow = Double.NaN;
            trueRanges.Clear();
            volumes.Clear();
            lows4.Clear();
            highs4.Clear();
            longTouches4.Clear();
            shortTouches4.Clear();
            atrHistory240.Clear();
            priorRawLong5.Clear();
            priorRawShort5.Clear();
            vwapSessionLabel = String.Empty;
            vwapVolume = 0.0;
            vwapNumerator = 0.0;
        }

        private void ResetFiveAggregate()
        {
            fiveAggregateCount = 0;
            fiveOpen = fiveHigh = fiveLow = fiveClose = Double.NaN;
        }

        private void ResetFiveIndicators()
        {
            fiveEma20.Reset();
            fiveEma50.Reset();
            fiveAtr14.Reset();
            fiveEma20Lag.Clear();
            hasPriorFiveClose = false;
            latestFiveReady = false;
        }

        private void ResetCashDay(DateTime date)
        {
            rthDate = date;
            rthBarCount = 0;
            rthContinuous = true;
            openingBarCount = 0;
            openingContinuous = true;
            cashSide = 0;
            cashSignalDate = DateTime.MinValue;
        }

        private void InvalidateCashContinuity(DateTime date)
        {
            if (rthDate != date)
                ResetCashDay(date);
            rthContinuous = false;
            openingContinuous = false;
            cashSide = 0;
            cashSignalDate = DateTime.MinValue;
        }

        private void BeginLedgerSessionIfNeeded(DateTime sessionDate)
        {
            if (ledger.SessionDate == DateTime.MinValue)
            {
                ledger.SessionDate = sessionDate;
                ledger.SessionStartCash = ledger.Cash;
                PersistLedger();
                return;
            }
            if (ledger.SessionDate == sessionDate)
                return;
            if (ledger.InPosition || shadowPosition != null || strategySignedQuantity != 0)
            {
                FailLock("A position crossed a New York calendar-date boundary.");
                return;
            }
            ledger.HighestEod = Math.Max(ledger.HighestEod, ledger.Cash);
            ledger.Floor = NY125PaperPolicy.TrailFloor(
                ledger.Floor, ledger.HighestEod, ledger.Cash);
            ledger.SessionDate = sessionDate;
            ledger.SessionStartCash = ledger.Cash;
            ledger.LossStreak = 0;
            ledger.SessionPaused = false;
            PersistLedger();
            WriteEvent("SESSION_ROLLOVER", String.Empty,
                "cash=" + ledger.Cash.ToString("0.00", CultureInfo.InvariantCulture)
                + ";floor=" + ledger.Floor.ToString("0.00", CultureInfo.InvariantCulture));
        }

        private bool CheckRealtimeFreshness(DateTime barEndEt)
        {
            DateTime barUtc = ToUtc(barEndEt);
            double age = (DateTime.UtcNow - barUtc).TotalSeconds;
            if (age > MaximumRealtimeBarAgeSeconds || age < -30)
            {
                BlockDataSession("stale_bar", "age_seconds="
                    + age.ToString("0", CultureInfo.InvariantCulture));
                return false;
            }
            return true;
        }

        private void BlockDataSession(string reason, string detail)
        {
            dataSessionBlocked = true;
            dataSessionBlockReason = reason;
            if (State == State.Realtime && realtimeInitialized)
                WriteEvent("DATA_SESSION_BLOCKED", String.Empty, reason + ";" + detail);
        }

        private bool CheckAccountStillDedicated(DateTime nowEt)
        {
            foreach (Position position in SnapshotAccountPositions())
            {
                if (position == null)
                    continue;
                if (position.MarketPosition == MarketPosition.Flat || position.Quantity == 0)
                    continue;
                if (!IsCurrentInstrument(position.Instrument))
                {
                    ownershipCompromised = true;
                    FailLock("Unexpected position in another instrument on the dedicated "
                        + ExpectedAccountName + " account.");
                    return false;
                }
            }
            foreach (Order order in SnapshotAccountOrders())
            {
                if (!IsOrderActive(order))
                    continue;
                bool ours = order != null
                    && expectedOrderNames.Contains(order.Name ?? String.Empty);
                if (!ours)
                {
                    if (order != null && IsCurrentInstrument(order.Instrument))
                        EnterPaperQuarantine("Unexpected/manual active order detected on the current MNQ contract: "
                            + (order.Name ?? String.Empty) + ".");
                    else
                    {
                        ownershipCompromised = true;
                        FailLock("Unexpected/manual active order detected outside the current MNQ contract.");
                    }
                    return false;
                }
            }
            if (HasAnyUnprocessedReportedFills() || HasExpectedAccountFillAwaitingProcessing())
                return true;
            int accountSigned = GetAccountSignedPosition(Instrument);
            if (!AccountQuantityMatchesTrackedOrCurrentExecution(accountSigned))
            {
                EnterPaperQuarantine("Unexpected/manual current-MNQ quantity detected. Adapter tracked="
                    + strategySignedQuantity + ", account=" + accountSigned + ".");
                return false;
            }
            if (!ShadowMode && EnablePaperOrders && activeCandidate == null
                && strategySignedQuantity == 0
                && (lastCashAuditEt == DateTime.MinValue
                    || (nowEt - lastCashAuditEt).TotalSeconds >= 30))
            {
                lastCashAuditEt = nowEt;
                double accountCash;
                if (!TryGetAccountCash(out accountCash))
                {
                    FailLock(ExpectedAccountName
                        + " CashValue became unavailable or invalid.");
                    return false;
                }
                if (Math.Abs(accountCash - ledger.Cash) > 0.05)
                {
                    accountCashMismatchAudits++;
                    WriteEvent("ACCOUNT_CASH_MISMATCH", String.Empty,
                        "account=" + accountCash.ToString("0.00", CultureInfo.InvariantCulture)
                        + ";ledger=" + ledger.Cash.ToString("0.00", CultureInfo.InvariantCulture)
                        + ";count=" + accountCashMismatchAudits);
                    if (accountCashMismatchAudits >= 2)
                    {
                        FailLock(ExpectedAccountName
                            + " CashValue and the paper ledger remained different for two audits.");
                        return false;
                    }
                }
                else
                    accountCashMismatchAudits = 0;
            }
            return true;
        }

        private bool TryGetAccountCash(out double accountCash)
        {
            accountCash = Double.NaN;
            if (Account == null)
                return false;
            accountCash = Account.Get(AccountItem.CashValue, Currency.UsDollar);
            return !Double.IsNaN(accountCash) && !Double.IsInfinity(accountCash)
                && accountCash > 0;
        }

        private void SubscribeAccountEvents()
        {
            if (accountEventsSubscribed || Account == null)
                return;
            Account.OrderUpdate += HandleAccountOrderUpdate;
            Account.PositionUpdate += HandleAccountPositionUpdate;
            accountEventsSubscribed = true;
        }

        private void UnsubscribeAccountEvents()
        {
            if (!accountEventsSubscribed || Account == null)
                return;
            Account.OrderUpdate -= HandleAccountOrderUpdate;
            Account.PositionUpdate -= HandleAccountPositionUpdate;
            accountEventsSubscribed = false;
        }

        private void HandleAccountOrderUpdate(object sender, OrderEventArgs eventArgs)
        {
            if (State != State.Realtime || !realtimeInitialized
                || eventArgs == null || eventArgs.Order == null)
                return;
            NY125AccountOrderObservation observation = new NY125AccountOrderObservation
            {
                Name = eventArgs.Order.Name ?? String.Empty,
                InstrumentFullName = eventArgs.Order.Instrument == null
                    ? String.Empty : eventArgs.Order.Instrument.FullName,
                State = eventArgs.OrderState,
                Filled = Math.Max(0, eventArgs.Filled)
            };
            try
            {
                TriggerCustomEvent(HandleAccountOrderObservation, observation);
            }
            catch (Exception exception)
            {
                FailLock("Account order audit dispatch failed: " + exception.Message);
            }
        }

        private void HandleAccountPositionUpdate(object sender, PositionEventArgs eventArgs)
        {
            if (State != State.Realtime || !realtimeInitialized || eventArgs == null)
                return;
            try
            {
                TriggerCustomEvent(HandleAccountPositionObservation, null);
            }
            catch (Exception exception)
            {
                FailLock("Account position audit dispatch failed: " + exception.Message);
            }
        }

        private void HandleAccountOrderObservation(object state)
        {
            if (State != State.Realtime || !realtimeInitialized)
                return;
            NY125AccountOrderObservation observation = state as NY125AccountOrderObservation;
            if (observation == null || expectedOrderNames.Contains(observation.Name))
                return;
            bool meaningful = observation.Filled > 0
                || IsOrderStateActiveForAudit(observation.State);
            if (!meaningful)
                return;
            if (Instrument != null
                && String.Equals(observation.InstrumentFullName,
                    Instrument.FullName, StringComparison.Ordinal))
            {
                EnterPaperQuarantine("Manual or unexpected current-MNQ order observed: "
                    + observation.Name + ";state=" + observation.State
                    + ";filled=" + observation.Filled + ".");
                return;
            }
            ownershipCompromised = true;
            FailLock("Unrelated account order observed while MNQ protection remains active: "
                + observation.Name + ". Reconcile " + ExpectedAccountName
                + " manually.");
            AttemptFailClosedRecovery();
        }

        private void HandleAccountPositionObservation(object state)
        {
            if (State != State.Realtime || !realtimeInitialized)
                return;
            Position[] positions = SnapshotAccountPositions();
            if (!HasExpectedAccountFillAwaitingProcessing())
            {
                int accountSigned = GetAccountSignedPosition(Instrument, positions);
                if (!AccountQuantityMatchesTrackedOrCurrentExecution(accountSigned))
                {
                    EnterPaperQuarantine("Current-MNQ account quantity changed. Adapter="
                        + strategySignedQuantity + ", account=" + accountSigned + ".");
                    return;
                }
            }
            foreach (Position position in positions)
            {
                if (position == null || position.MarketPosition == MarketPosition.Flat
                    || position.Quantity == 0 || IsCurrentInstrument(position.Instrument))
                    continue;
                ownershipCompromised = true;
                FailLock("Unrelated account position observed while MNQ protection remains active. Reconcile "
                    + ExpectedAccountName + " manually.");
                AttemptFailClosedRecovery();
                return;
            }
        }

        private Position[] SnapshotAccountPositions()
        {
            if (Account == null || Account.Positions == null)
                return new Position[0];
            lock (Account.Positions)
                return Account.Positions.ToArray();
        }

        private Order[] SnapshotAccountOrders()
        {
            if (Account == null || Account.Orders == null)
                return new Order[0];
            lock (Account.Orders)
                return Account.Orders.ToArray();
        }

        private bool IsCurrentInstrument(Instrument instrument)
        {
            return Instrument != null && instrument != null
                && String.Equals(instrument.FullName, Instrument.FullName, StringComparison.Ordinal);
        }

        private bool HasExpectedAccountFillAwaitingProcessing()
        {
            foreach (Order order in SnapshotAccountOrders())
            {
                if (order == null || !expectedOrderNames.Contains(order.Name ?? String.Empty))
                    continue;
                int processed;
                processedOrderFills.TryGetValue(order.Name ?? String.Empty, out processed);
                if (Math.Max(0, order.Filled) > processed)
                    return true;
            }
            return false;
        }

        private static bool IsOrderStateActiveForAudit(OrderState state)
        {
            switch (state)
            {
                case OrderState.Initialized:
                case OrderState.Submitted:
                case OrderState.Accepted:
                case OrderState.AcceptedByRisk:
                case OrderState.Working:
                case OrderState.PartFilled:
                case OrderState.TriggerPending:
                case OrderState.CancelPending:
                case OrderState.CancelSubmitted:
                case OrderState.ChangePending:
                case OrderState.ChangeSubmitted:
                case OrderState.Unknown:
                case OrderState.Suspended:
                    return true;
                default:
                    return false;
            }
        }

        private bool CanMutateOwnedExposure(out string detail)
        {
            detail = String.Empty;
            if (quantityQuarantine)
            {
                detail = "current-MNQ quantity is quarantined.";
                return false;
            }
            if (ownershipCompromised)
            {
                detail = "exclusive ownership was already invalidated by manual or unexpected account activity.";
                return false;
            }
            if (Account == null
                || !NY125PaperPolicy.AccountMatchesMode(
                    Account.Name, AllDayTrendEntries))
            {
                detail = "the selected account is not exactly "
                    + ExpectedAccountName + ".";
                return false;
            }
            if (Instrument == null || Instrument.MasterInstrument == null
                || !String.Equals(Instrument.MasterInstrument.Name, "MNQ", StringComparison.Ordinal))
            {
                detail = "the strategy instrument is not MNQ.";
                return false;
            }
            if (Account.ConnectionStatus != ConnectionStatus.Connected)
            {
                detail = "the " + ExpectedAccountName
                    + " order channel is disconnected.";
                return false;
            }
            if (HasAnyUnprocessedReportedFills() || HasExpectedAccountFillAwaitingProcessing())
            {
                detail = "a reported bot fill is awaiting execution reconciliation.";
                return false;
            }
            foreach (Position position in SnapshotAccountPositions())
            {
                if (position == null)
                    continue;
                if (position.MarketPosition == MarketPosition.Flat || position.Quantity == 0)
                    continue;
                if (!IsCurrentInstrument(position.Instrument))
                {
                    ownershipCompromised = true;
                    detail = "a non-current-instrument account position makes ownership ambiguous.";
                    return false;
                }
            }
            foreach (Order order in SnapshotAccountOrders())
            {
                if (!IsOrderActive(order))
                    continue;
                if (order == null || !expectedOrderNames.Contains(order.Name ?? String.Empty))
                {
                    if (order != null && IsCurrentInstrument(order.Instrument))
                    {
                        EnterPaperQuarantine("An unexpected active order exists on the current MNQ contract: "
                            + (order.Name ?? String.Empty) + ".");
                        detail = "an unexpected current-MNQ order requires quarantine.";
                    }
                    else
                    {
                        ownershipCompromised = true;
                        detail = "an unrelated active account order makes ownership ambiguous.";
                    }
                    return false;
                }
            }
            int accountSigned = GetAccountSignedPosition(Instrument);
            if (!AccountQuantityMatchesTrackedOrCurrentExecution(accountSigned))
            {
                EnterPaperQuarantine(ExpectedAccountName
                    + " MNQ quantity does not match the adapter. Adapter="
                    + strategySignedQuantity + ", account=" + accountSigned + ".");
                detail = ExpectedAccountName
                    + " MNQ quantity does not match the adapter (adapter="
                    + strategySignedQuantity + ", account=" + accountSigned + ").";
                return false;
            }
            return true;
        }

        private bool AccountQuantityMatchesTrackedOrCurrentExecution(int accountSigned)
        {
            if (knownExecutionPositionWindow)
                return NY125PaperPolicy.IsKnownExecutionPositionState(
                    knownExecutionSignedBefore, knownExecutionSignedAfter, accountSigned);
            return NY125PaperPolicy.OwnedQuantityMatches(
                strategySignedQuantity, accountSigned);
        }

        private bool HasAnyAccountExposure()
        {
            if (Account == null)
                return true;
            foreach (Position position in SnapshotAccountPositions())
                if (position != null && position.MarketPosition != MarketPosition.Flat
                    && position.Quantity != 0)
                    return true;
            foreach (Order order in SnapshotAccountOrders())
                if (IsOrderActive(order))
                    return true;
            return false;
        }

        private int GetAccountSignedPosition(Instrument instrument)
        {
            return GetAccountSignedPosition(instrument, SnapshotAccountPositions());
        }

        private static int GetAccountSignedPosition(Instrument instrument, Position[] positions)
        {
            if (instrument == null || positions == null)
                return 0;
            foreach (Position position in positions)
            {
                if (position != null && position.Instrument != null
                    && String.Equals(position.Instrument.FullName, instrument.FullName, StringComparison.Ordinal))
                {
                    if (position.MarketPosition == MarketPosition.Long)
                        return position.Quantity;
                    if (position.MarketPosition == MarketPosition.Short)
                        return -position.Quantity;
                }
            }
            return 0;
        }

        private bool IsRolloverSafe(DateTime nowEt)
        {
            if (Instrument == null || Instrument.Expiry == DateTime.MinValue)
                return false;
            return (Instrument.Expiry.Date - nowEt.Date).TotalDays >= RolloverBlockDays;
        }

        private bool IsBusy()
        {
            return pendingShadowCandidate != null || shadowPosition != null
                || activeCandidate != null || strategySignedQuantity != 0
                || IsOrderActive(entryOrder);
        }

        private bool CanSubmitPaperOrder(bool emergency)
        {
            bool allowed = State == State.Realtime
                && realtimeInitialized
                && !ShadowMode
                && EnablePaperOrders
                && !ownershipCompromised
                && !quantityQuarantine
                && (emergency || (!runtimeLocked && !dataSessionBlocked
                    && !connectionRecoveryPending))
                && Account != null
                && Account.Connection != null
                && Account.Provider == NinjaTrader.Cbi.Provider.Simulator
                && NY125PaperPolicy.AccountMatchesMode(
                    Account.Name, AllDayTrendEntries)
                && Instrument != null
                && Instrument.MasterInstrument != null
                && String.Equals(Instrument.MasterInstrument.Name, "MNQ", StringComparison.Ordinal)
                && Account.ConnectionStatus == ConnectionStatus.Connected
                && Account.Connection.Status == ConnectionStatus.Connected
                && (emergency || (stableConnectionObserved
                    && Account.Connection.PriceStatus == ConnectionStatus.Connected));
            if (!allowed)
            {
                if (emergency)
                {
                    FailLock("Emergency paper order gate failed. Manually flatten and reconcile "
                        + ExpectedAccountName + ".");
                    Print(Name + " CRITICAL: emergency paper order could not be submitted. Manually flatten "
                        + ExpectedAccountName + ".");
                }
                else
                    FailLock("Paper-order gate rejected submission.");
            }
            return allowed;
        }

        private bool CanSubmitPaperProtection(int signedBeforeExecution)
        {
            bool allowed = State == State.Realtime
                && realtimeInitialized
                && !ShadowMode
                && EnablePaperOrders
                && !quantityQuarantine
                && Account != null
                && Account.Connection != null
                && Account.Provider == NinjaTrader.Cbi.Provider.Simulator
                && NY125PaperPolicy.AccountMatchesMode(
                    Account.Name, AllDayTrendEntries)
                && Instrument != null
                && Instrument.MasterInstrument != null
                && String.Equals(Instrument.MasterInstrument.Name, "MNQ", StringComparison.Ordinal)
                && Account.ConnectionStatus == ConnectionStatus.Connected
                && Account.Connection.Status == ConnectionStatus.Connected;
            if (!allowed)
            {
                FailLock("A confirmed entry fill could not pass the protective-order gate. Reconcile "
                    + ExpectedAccountName + " manually.");
                return false;
            }

            foreach (Order accountOrder in SnapshotAccountOrders())
            {
                if (!IsOrderActive(accountOrder)
                    || expectedOrderNames.Contains(accountOrder.Name ?? String.Empty))
                    continue;
                if (IsCurrentInstrument(accountOrder.Instrument))
                {
                    EnterPaperQuarantine("A current-MNQ manual order made new protection unsafe.");
                    return false;
                }
            }
            if (!HasExpectedAccountFillAwaitingProcessing())
            {
                int accountSigned = GetAccountSignedPosition(Instrument);
                if (!NY125PaperPolicy.IsKnownExecutionPositionState(
                        signedBeforeExecution, strategySignedQuantity, accountSigned))
                {
                    EnterPaperQuarantine(ExpectedAccountName
                        + " MNQ quantity changed before protection. Adapter="
                        + strategySignedQuantity + ", account=" + accountSigned + ".");
                    return false;
                }
            }
            return true;
        }

        private static bool IsOrderActive(Order order)
        {
            if (order == null)
                return false;
            switch (order.OrderState)
            {
                case OrderState.Initialized:
                case OrderState.Submitted:
                case OrderState.Accepted:
                case OrderState.AcceptedByRisk:
                case OrderState.Working:
                case OrderState.PartFilled:
                case OrderState.TriggerPending:
                case OrderState.CancelPending:
                case OrderState.CancelSubmitted:
                case OrderState.ChangePending:
                case OrderState.ChangeSubmitted:
                case OrderState.Unknown:
                case OrderState.Suspended:
                    return true;
                default:
                    return false;
            }
        }

        private bool HasUnprocessedReportedFills(string orderName)
        {
            int reported;
            int processed;
            reportedOrderFills.TryGetValue(orderName ?? String.Empty, out reported);
            processedOrderFills.TryGetValue(orderName ?? String.Empty, out processed);
            return reported > processed;
        }

        private bool HasAnyUnprocessedReportedFills()
        {
            foreach (KeyValuePair<string, int> item in reportedOrderFills)
                if (HasUnprocessedReportedFills(item.Key))
                    return true;
            return false;
        }

        private void CancelActiveOrders()
        {
            RequestCancelOnce(entryOrder);
            RequestCancelOnce(marketExitOrder);
            foreach (Order order in protectiveOrders.ToArray())
                RequestCancelOnce(order);
        }

        private void RequestCancelOnce(Order order)
        {
            if (order == null || !IsOrderActive(order))
                return;
            string name = order.Name ?? String.Empty;
            if (order.OrderState == OrderState.Unknown)
            {
                cancelRequestedNames.Remove(name);
                return;
            }
            if (cancelRequestedNames.Contains(name))
                return;
            if (order.OrderState == OrderState.CancelPending
                || order.OrderState == OrderState.CancelSubmitted)
            {
                cancelRequestedNames.Add(name);
                return;
            }
            cancelRequestedNames.Add(name);
            try
            {
                CancelOrder(order);
            }
            catch (Exception exception)
            {
                cancelRequestedNames.Remove(name);
                FailLock("CancelOrder failed for " + name + ": " + exception.Message);
            }
        }

        private bool HasFilledOcoSibling(Order order)
        {
            if (order == null || activeCandidate == null || String.IsNullOrEmpty(order.Name))
                return false;
            string stopPrefix = activeCandidate.SignalId + "_S";
            string targetPrefix = activeCandidate.SignalId + "_T";
            string siblingName;
            if (order.Name.StartsWith(stopPrefix, StringComparison.Ordinal))
                siblingName = targetPrefix + order.Name.Substring(stopPrefix.Length);
            else if (order.Name.StartsWith(targetPrefix, StringComparison.Ordinal))
                siblingName = stopPrefix + order.Name.Substring(targetPrefix.Length);
            else
                return false;
            return protectiveOrders.Any(other => other != null
                && String.Equals(other.Name, siblingName, StringComparison.Ordinal)
                && other.OrderState == OrderState.Filled);
        }

        private bool AllExpectedOrdersTerminal()
        {
            if (HasAnyUnprocessedReportedFills()
                || IsOrderActive(entryOrder) || IsOrderActive(marketExitOrder)
                || protectiveOrders.Any(IsOrderActive))
                return false;
            if (Account != null)
            {
                foreach (Order order in SnapshotAccountOrders())
                    if (order != null && expectedOrderNames.Contains(order.Name ?? String.Empty)
                        && IsOrderActive(order))
                        return false;
            }
            return true;
        }

        private void MaybeFinalizePaperTrade()
        {
            if (activeCandidate == null || strategySignedQuantity != 0
                || !AllExpectedOrdersTerminal())
                return;
            if (paperCompletionPending)
            {
                if (cumulativeEntryQuantity <= 0 || pendingPaperExitEt == DateTime.MinValue)
                {
                    FailLock("Paper completion state was internally inconsistent.");
                    return;
                }
                double finalNet = tradeNetPnl;
                DateTime finalExit = pendingPaperExitEt;
                string finalSource = String.IsNullOrEmpty(pendingPaperExitSource)
                    ? "paper:unknown" : pendingPaperExitSource;
                CompleteTrade(finalNet, finalExit, finalSource);
                ClearActiveTradeState();
                return;
            }
            if (paperAbandonPending)
            {
                WriteEvent("FLAT_ORDER_CONTEXT_RELEASED", activeCandidate.SignalId,
                    flattenReason ?? String.Empty);
                ClearActiveTradeState();
            }
        }

        private void ClearActiveTradeState()
        {
            activeCandidate = null;
            entryOrder = null;
            marketExitOrder = null;
            protectiveOrders.Clear();
            bracketSequence = 0;
            strategySignedQuantity = 0;
            cumulativeEntryQuantity = 0;
            openEntryQuantity = 0;
            openEntryNotional = 0;
            tradeNetPnl = 0;
            flattenRequested = false;
            flattenReason = String.Empty;
            emergencyFlatten = false;
            paperCompletionPending = false;
            paperAbandonPending = false;
            pendingPaperExitEt = DateTime.MinValue;
            pendingPaperExitSource = String.Empty;
            marketExitSubmissionAttempted = false;
            expectedOrderNames.Clear();
            cancelRequestedNames.Clear();
            reportedOrderFills.Clear();
            processedOrderFills.Clear();
            recoveryRequired = false;
        }

        private void EnterPaperQuarantine(string reason)
        {
            quantityQuarantine = true;
            ownershipCompromised = true;
            if (ledger != null)
                ledger.InPosition = true;
            FailLock("MNQ PAPER QUARANTINE: " + reason
                + " Known bot orders will be cancelled without an offset. Manually flatten and reconcile "
                + ExpectedAccountName + ".");

            // Cancellation is the only automated action in quarantine. It is
            // performed before persistence so stale exits cannot cross flat.
            CancelKnownBotOrdersForQuarantine();
            PersistLedger();
        }

        private void CancelKnownBotOrdersForQuarantine()
        {
            if (quarantineCancelInProgress || Account == null
                || Account.ConnectionStatus != ConnectionStatus.Connected)
                return;
            quarantineCancelInProgress = true;
            try
            {
                RequestCancelOnce(entryOrder);
                RequestCancelOnce(marketExitOrder);
                foreach (Order order in protectiveOrders.ToArray())
                    RequestCancelOnce(order);
                foreach (Order order in SnapshotAccountOrders())
                    if (order != null
                        && expectedOrderNames.Contains(order.Name ?? String.Empty))
                        RequestCancelOnce(order);
            }
            finally
            {
                quarantineCancelInProgress = false;
            }
        }

        private void FailLock(string reason)
        {
            runtimeLocked = true;
            lockReason = reason;
            recoveryRequired = true;
            lockEventPending = true;
            Print(Name + " LOCKED: " + reason);
        }

        private void AttemptFailClosedRecovery()
        {
            if (!recoveryRequired || recoveryInProgress
                || State != State.Realtime || !realtimeInitialized)
                return;

            bool safetyAttempted = false;
            recoveryInProgress = true;
            try
            {
                if (quantityQuarantine)
                {
                    if (Account != null
                        && Account.ConnectionStatus == ConnectionStatus.Connected)
                    {
                        CancelKnownBotOrdersForQuarantine();
                        safetyAttempted = true;
                    }
                }
                else if (ownershipCompromised)
                {
                    // An unrelated instrument does not make current MNQ exits
                    // unsafe, but no new entry quantity may remain working.
                    if (!HasAnyUnprocessedReportedFills()
                        && !HasExpectedAccountFillAwaitingProcessing())
                        RequestCancelOnce(entryOrder);
                    safetyAttempted = true;
                    Print(Name + " CRITICAL: unrelated account activity preserved existing MNQ protection. Reconcile "
                        + ExpectedAccountName + " manually.");
                }
                else if (activeCandidate == null)
                {
                    recoveryRequired = false;
                    safetyAttempted = true;
                }
                else if (Account != null
                    && Account.ConnectionStatus == ConnectionStatus.Connected)
                {
                    string ownershipDetail;
                    if (!CanMutateOwnedExposure(out ownershipDetail))
                    {
                        if (quantityQuarantine)
                            CancelKnownBotOrdersForQuarantine();
                        else
                            Print(Name + " CRITICAL: recovery preserved existing protection because "
                                + ownershipDetail + " Reconcile "
                                + ExpectedAccountName + " manually.");
                        safetyAttempted = true;
                    }
                    else
                    {
                        int accountSigned = strategySignedQuantity;
                        safetyAttempted = true;
                        RequestPaperFlatten("FAIL_LOCK_RECOVERY", true);
                        if (activeCandidate != null && strategySignedQuantity == 0
                            && !HasAnyUnprocessedReportedFills()
                            && !IsOrderActive(entryOrder)
                            && !protectiveOrders.Any(IsOrderActive)
                            && !IsOrderActive(marketExitOrder))
                        {
                            if (accountSigned == 0)
                            {
                                paperAbandonPending = cumulativeEntryQuantity == 0;
                                MaybeFinalizePaperTrade();
                            }
                            else
                                Print(Name + " CRITICAL: recovery found untracked MNQ exposure; reconcile "
                                    + ExpectedAccountName + " manually.");
                        }
                    }
                }
            }
            finally
            {
                recoveryInProgress = false;
            }

            // Logging follows cancel/protect/flatten actions so disk latency cannot
            // leave an owned position exposed while an order callback is blocked.
            if (safetyAttempted && lockEventPending)
            {
                lockEventPending = false;
                WriteEvent("LOCKED", String.Empty, lockReason ?? String.Empty);
            }
        }

        private NY125LedgerState LoadLedger()
        {
            NY125LedgerState state = new NY125LedgerState();
            if (!File.Exists(statePath))
                return state;
            Dictionary<string, string> values = File.ReadAllLines(statePath)
                .Where(line => !String.IsNullOrWhiteSpace(line) && line.Contains("="))
                .Select(line => line.Split(new[] { '=' }, 2))
                .ToDictionary(parts => parts[0], parts => parts[1], StringComparer.Ordinal);
            if (!values.ContainsKey("version") || values["version"] != "1")
                throw new InvalidDataException("Unsupported paper-ledger version.");
            state.Cash = ParseDouble(values, "cash");
            state.Floor = ParseDouble(values, "floor");
            state.HighestEod = ParseDouble(values, "highest_eod");
            state.SessionStartCash = ParseDouble(values, "session_start_cash");
            state.SessionDate = ParseDate(values, "session_date");
            state.LossStreak = Int32.Parse(values["loss_streak"], CultureInfo.InvariantCulture);
            state.SessionPaused = Boolean.Parse(values["session_paused"]);
            state.FreeAtUtc = ParseDate(values, "free_at_utc");
            state.Terminal = values["terminal"];
            state.InPosition = Boolean.Parse(values["in_position"]);
            state.LastInstrument = values.ContainsKey("last_instrument") ? values["last_instrument"] : String.Empty;
            ValidateLoadedLedger(state);
            return state;
        }

        private static void ValidateLoadedLedger(NY125LedgerState state)
        {
            double[] finite =
            {
                state.Cash, state.Floor, state.HighestEod, state.SessionStartCash
            };
            if (finite.Any(value => Double.IsNaN(value) || Double.IsInfinity(value)))
                throw new InvalidDataException("Paper ledger contains a non-finite amount.");
            if (state.Cash <= 0 || state.Cash > 1000000
                || state.Floor < NY125PaperPolicy.InitialFloor
                || state.Floor > NY125PaperPolicy.FloorCap
                || state.HighestEod < NY125PaperPolicy.StartingBalance
                || state.SessionStartCash <= 0)
                throw new InvalidDataException("Paper ledger amount is outside its allowed range.");
            if (state.LossStreak < 0 || state.LossStreak > 3)
                throw new InvalidDataException("Paper ledger loss streak is invalid.");
            if (state.SessionPaused != (state.LossStreak == 3))
                throw new InvalidDataException("Paper ledger pause and loss streak disagree.");
            if (state.Terminal != "unfinished" && state.Terminal != "passed"
                && state.Terminal != "breached" && state.Terminal != "protected_halt")
                throw new InvalidDataException("Paper ledger terminal state is unknown.");
            if (state.SessionDate != DateTime.MinValue && state.SessionDate.TimeOfDay != TimeSpan.Zero)
                throw new InvalidDataException("Paper ledger session date is not a date boundary.");
            if (state.FreeAtUtc != DateTime.MinValue && state.FreeAtUtc.Kind != DateTimeKind.Utc)
                throw new InvalidDataException("Paper ledger re-entry time is not UTC.");
            double expectedFloor = NY125PaperPolicy.TrailFloor(
                NY125PaperPolicy.InitialFloor,
                state.HighestEod,
                state.HighestEod);
            if (Math.Abs(state.Floor - expectedFloor) > 1e-9)
                throw new InvalidDataException("Paper ledger floor disagrees with highest EOD equity.");
            string expectedTerminal = state.Cash <= state.Floor + 1e-9
                ? "breached"
                : (state.Cash - state.Floor <= NY125PaperPolicy.Reserve + 1e-9
                    ? "protected_halt" : "unfinished");
            if (!String.Equals(state.Terminal, expectedTerminal, StringComparison.Ordinal))
                throw new InvalidDataException("Paper ledger terminal state contradicts cash and floor.");
            if (!String.IsNullOrEmpty(state.LastInstrument)
                && !state.LastInstrument.StartsWith("MNQ ", StringComparison.Ordinal))
                throw new InvalidDataException("Paper ledger was written by a non-MNQ instrument.");
        }

        private void PersistLedger()
        {
            if (storageFault || ledger == null || String.IsNullOrEmpty(statePath))
                return;
            try
            {
                ledger.LastInstrument = Instrument == null ? ledger.LastInstrument : Instrument.FullName;
                string[] lines =
                {
                    "version=1",
                    "cash=" + ledger.Cash.ToString("R", CultureInfo.InvariantCulture),
                    "floor=" + ledger.Floor.ToString("R", CultureInfo.InvariantCulture),
                    "highest_eod=" + ledger.HighestEod.ToString("R", CultureInfo.InvariantCulture),
                    "session_start_cash=" + ledger.SessionStartCash.ToString("R", CultureInfo.InvariantCulture),
                    "session_date=" + FormatDate(ledger.SessionDate),
                    "loss_streak=" + ledger.LossStreak.ToString(CultureInfo.InvariantCulture),
                    "session_paused=" + ledger.SessionPaused,
                    "free_at_utc=" + FormatDate(ledger.FreeAtUtc),
                    "terminal=" + ledger.Terminal,
                    "in_position=" + ledger.InPosition,
                    "last_instrument=" + ledger.LastInstrument
                };
                Directory.CreateDirectory(storageFolder);
                string temporary = statePath + ".tmp";
                File.WriteAllLines(temporary, lines);
                if (File.Exists(statePath))
                    File.Replace(temporary, statePath, statePath + ".bak", true);
                else
                    File.Move(temporary, statePath);
            }
            catch (Exception exception)
            {
                LatchStorageFault("persist ledger", exception);
            }
        }

        private void WriteEvent(string eventName, string signal, string detail)
        {
            if (storageFault || String.IsNullOrEmpty(eventPath))
                return;
            try
            {
                Directory.CreateDirectory(storageFolder);
                string line = DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture) + ","
                    + Csv(eventName) + "," + Csv(signal) + "," + Csv(detail) + Environment.NewLine;
                File.AppendAllText(eventPath, line);
            }
            catch (Exception exception)
            {
                LatchStorageFault("write event log", exception);
            }
        }

        private void LatchStorageFault(string operation, Exception exception)
        {
            storageFault = true;
            runtimeLocked = true;
            recoveryRequired = true;
            lockEventPending = false;
            lockReason = "Storage failure during " + operation + ": " + exception.Message;
            Print(Name + " CRITICAL: " + lockReason);
        }

        private DateTime ToEastern(DateTime platformTime)
        {
            DateTime unspecified = DateTime.SpecifyKind(platformTime, DateTimeKind.Unspecified);
            return TimeZoneInfo.ConvertTime(unspecified, platformZone, easternZone);
        }

        private DateTime ToUtc(DateTime easternTime)
        {
            if (easternTime == DateTime.MinValue)
                return DateTime.MinValue;
            return TimeZoneInfo.ConvertTimeToUtc(
                DateTime.SpecifyKind(easternTime, DateTimeKind.Unspecified), easternZone);
        }

        private bool IsExpectedClosure(DateTime previousEnd, DateTime currentStart)
        {
            return NY125PaperPolicy.IsKnownClosedGap(previousEnd, currentStart);
        }

        private static string FuturesSessionLabel(DateTime barStartEt)
        {
            DateTime label = barStartEt.TimeOfDay >= new TimeSpan(18, 0, 0)
                ? barStartEt.Date.AddDays(1)
                : barStartEt.Date;
            return label.ToString("yyyy-MM-dd", CultureInfo.InvariantCulture);
        }

        private double RoundEntryAdverse(double value, int side)
        {
            // A long entry rounds up and a short entry rounds down.
            return side > 0
                ? Math.Ceiling(value / TickSize - 1e-10) * TickSize
                : Math.Floor(value / TickSize + 1e-10) * TickSize;
        }

        private double RoundExitAdverse(double value, int side)
        {
            // A long exit/stop rounds down and a short exit/stop rounds up.
            return side > 0
                ? Math.Floor(value / TickSize + 1e-10) * TickSize
                : Math.Ceiling(value / TickSize - 1e-10) * TickSize;
        }

        private double RoundFavorable(double value, int side)
        {
            // Conservative target rounding is also toward the entry.
            return RoundExitAdverse(value, side);
        }

        private static void EnqueueLimited<T>(Queue<T> queue, T value, int maximum)
        {
            queue.Enqueue(value);
            while (queue.Count > maximum)
                queue.Dequeue();
        }

        private static double MedianValue(IEnumerable<double> values)
        {
            double[] ordered = values.OrderBy(value => value).ToArray();
            if (ordered.Length == 0)
                return Double.NaN;
            int middle = ordered.Length / 2;
            return ordered.Length % 2 == 1
                ? ordered[middle]
                : 0.5 * (ordered[middle - 1] + ordered[middle]);
        }

        private static double ParseDouble(Dictionary<string, string> values, string key)
        {
            return Double.Parse(values[key], NumberStyles.Float, CultureInfo.InvariantCulture);
        }

        private static DateTime ParseDate(Dictionary<string, string> values, string key)
        {
            string value = values[key];
            return value == "MIN" ? DateTime.MinValue
                : DateTime.Parse(value, CultureInfo.InvariantCulture, DateTimeStyles.RoundtripKind);
        }

        private static string FormatDate(DateTime value)
        {
            return value == DateTime.MinValue ? "MIN" : value.ToString("o", CultureInfo.InvariantCulture);
        }

        private static string Csv(string value)
        {
            value = value ?? String.Empty;
            return "\"" + value.Replace("\"", "\"\"") + "\"";
        }
    }
}
