"""Run all frozen MGC hypotheses on existing caches. Never requests paid data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from candidate_a import build_candidates as build_a
from candidate_b import build_candidates as build_b
from suite_coverage import build_coverage
from suite_data import load_market
from suite_engine import ExecutionData, run_candidate
from suite_report import write_report, _clean
from suite_period import select_period, slice_candidate, slice_coverage
from position_risk import RiskPolicy, LockedFloorRiskPolicy, HigherStartRiskPolicy

PREPARED = Path("data/databento/MGC_mtf_20211014_20261014/prepared-20261014T235124255739Z")
NAMES = {
    "S01": "NY opening-range breakout", "S02": "London opening-range breakout",
    "S03": "Donchian breakout", "S04": "Hourly trend / EMA pullback",
    "S05": "Hourly trend / VWAP reclaim", "S06": "VWAP deviation reversion",
    "S07": "Bollinger re-entry", "S08": "Bollinger squeeze breakout",
    "S08_H1": "Bollinger squeeze / hourly trend",
    "S08_R15": "Bollinger squeeze / 1.5R target",
    "S08_BODY": "Bollinger squeeze / directional body",
    "S09": "Previous-session breakout", "S10": "Previous-session sweep reversal",
    "S11": "NR7 session breakout", "S12": "Hourly trend / RSI2 pullback",
    "B_SMA20": "SMA20 signals / normalized risk exits",
    "B_ICT": "Existing ICT signals / normalized exits", "B_CASH": "No trade",
}
SPLITS = [("development", "2021-10-14", "2024-10-14"),
          ("validation", "2024-10-14", "2025-10-14"),
          ("previously_viewed_final_year", "2025-10-14", "2026-10-14")]


def trade_metrics(trades):
    frame = pd.DataFrame(trades) if not isinstance(trades, pd.DataFrame) else trades
    if frame.empty:
        return dict(trades=0, net_pnl=0., win_rate=None, profit_factor=None,
                    average_trade=None, expectancy_r=None, worst_day=0.,
                    longest_losing_streak=0, exposure_minutes=0., commissions=0., slippage_dollars=0.)
    pnl = frame.net_dollars.to_numpy(dtype=float)
    wins, losses = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
    streak = longest = 0
    for value in pnl:
        streak = streak+1 if value < 0 else 0
        longest = max(streak, longest)
    daily = frame.groupby("ny_session").net_dollars.sum()
    return dict(trades=len(frame), net_pnl=float(pnl.sum()), win_rate=float((pnl > 0).mean()*100),
                profit_factor=float(wins/losses) if losses else None,
                profit_factor_infinite=bool(wins and not losses),
                profit_factor_definition="Infinite (wins and no losses)" if not losses and wins else "net wins / absolute net losses",
                average_trade=float(pnl.mean()), expectancy_r=float(frame.r_multiple.mean()),
                worst_day=float(min(0., daily.min())), longest_losing_streak=longest,
                exposure_minutes=float(frame.elapsed_minutes.sum()),
                commissions=float(frame.commission_dollars.sum()), slippage_dollars=float(frame.slippage_dollars.sum()))


def breakdowns(trades):
    frame = pd.DataFrame(trades)
    if frame.empty:
        return {"segment": [dict(group=name, **trade_metrics([])) for name, _, _ in SPLITS]}
    stamps = pd.to_datetime(frame.entry_time, utc=True)
    frame["year"] = stamps.dt.year.astype(str)
    frame["month"] = stamps.dt.strftime("%Y-%m")
    result = {}
    for kind in ("year", "month", "direction", "session"):
        result[kind] = [dict(group=str(key), **trade_metrics(group)) for key, group in frame.groupby(kind, sort=True)]
    result["segment"] = [dict(group=name, **trade_metrics(frame.loc[(stamps >= pd.Timestamp(start, tz="UTC")) &
                                                                  (stamps < pd.Timestamp(end, tz="UTC"))]))
                         for name, start, end in SPLITS]
    result["quantity"] = [dict(group=str(key), **trade_metrics(group)) for key, group in frame.groupby("quantity")]
    return result


def bootstrap(trades, eligible_dates, draws=2000):
    """Descriptive iid NY-session block resampling including eligible zero days.

    Each draw resamples whole trading days; serial dependence across days and
    searching many strategies are not corrected. This is not a trading guarantee.
    """
    if not trades or not eligible_dates:
        return None, None
    frame = pd.DataFrame(trades)
    values = frame.groupby("ny_session").net_dollars.sum().reindex(sorted(eligible_dates), fill_value=0).to_numpy()
    rng = np.random.default_rng(20261014)
    sampled = values[rng.integers(0, len(values), size=(draws, len(values)))].sum(axis=1)
    return tuple(map(float, np.quantile(sampled, [.025, .975])))


def summarize(sid, candidate, result, mode, slip, dates, rejected_days, experiment_id):
    trades = result["trades"]
    row = dict(experiment_id=experiment_id, strategy=sid, name=NAMES.get(sid, sid),
               version=candidate["config"].get("version", "handoff-v1"),
               timeframe=candidate["config"].get("signal_timeframe", "none"), mode=mode,
               slippage=slip, commission_per_side=1., status=result["status"],
               **trade_metrics(trades), max_marked_drawdown=result["max_marked_drawdown"],
               last_processed=result["last_processed"], days_processed=result["days_processed"],
               candles_processed=result["candles_processed"], final_equity=result["final_equity"],
               breached=bool(result["breach"]), permanent_stop=result["permanently_disabled"],
               stop_time=result["stop_time"], error=result["error"],
               rejected_data_days=rejected_days, accepted_data_days=len(dates),
               first_trade=trades[0]["entry_time"] if trades else None,
               last_trade=trades[-1]["exit_time"] if trades else None,
               account_target_reached=any(t["final_equity"] >= 26250 for t in trades),
               target_definition="Existing +$1250 closed-equity diagnostic only; no assertion of current firm qualification",
               skipped_risk=result["diagnostics"].get("skipped_risk", 0),
               rejected_data_signals=result["diagnostics"].get("rejected_data_signals", 0)+result["diagnostics"].get("missing_entry_minute", 0),
               entry_signals=result["diagnostics"].get("entry_signals", 0), diagnostics=result["diagnostics"])
    row['risk_profile'] = result['risk_policy'].get('profile', 'conservative') if result['risk_policy'] else 'fixed_one_contract'
    if 'scaling' in result:
        row.update(floor_lock_time=result['scaling']['first_lock_time'],
                   scaled_entries=result['scaling']['scaled_entries'],
                   eligible_after_lock=result['scaling']['eligible_after_lock'],
                   skipped_risk_after_lock=result['scaling']['skipped_risk_after_lock'])
    until = pd.Timestamp(result["last_processed"]).tz_convert("America/New_York").strftime("%Y-%m-%d")
    processed_dates = {day for day in dates if day <= until}
    row["eligible_days_processed"] = len(processed_dates)
    # Bootstrap is meaningful for research on the selected mornings. Protected
    # path-dependent risk/early-stopping is not re-created by shuffled daily P/L.
    row["bootstrap_low"], row["bootstrap_high"] = bootstrap(trades, processed_dates) if mode == "research" else (None, None)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, default=PREPARED)
    parser.add_argument("--strategies", nargs="*", help="Optional independently selectable IDs; default all twelve plus references")
    parser.add_argument("--skip-strict-audit", action="store_true")
    parser.add_argument("--start", help="Inclusive UTC date YYYY-MM-DD; earlier data retained for indicator warmup")
    parser.add_argument("--end", help="Exclusive UTC date YYYY-MM-DD; default cached end")
    parser.add_argument("--risk-profile", choices=("conservative", "scale_after_lock", "higher_start"),
                        default="conservative", help="Protected account policy; research remains one contract")
    args = parser.parse_args()
    protected_policy = {"conservative": RiskPolicy, "scale_after_lock": LockedFloorRiskPolicy,
                        "higher_start": HigherStartRiskPolicy}[args.risk_profile]()
    root = Path(__file__).resolve().parent
    output = args.output.resolve()
    if output.exists():
        raise SystemExit("Output already exists; use a new folder to preserve prior experiments")
    started = time.perf_counter()
    print("Loading and verifying existing caches; no network requests", flush=True)
    market = load_market(root, args.prepared)
    execution_minute, period = select_period(market["minute"], args.start, args.end)
    coverage = build_coverage(market["minute"])
    if period['limited']:
        coverage = slice_coverage(coverage, period)
    output.mkdir(parents=True)
    coverage.to_csv(output / "coverage.csv", index=False)
    coverage.loc[~coverage.eligible].to_csv(output / "excluded_days.csv", index=False)
    dates = set(coverage.loc[coverage.eligible, "date"].astype(str))
    rejected = int((~coverage.eligible).sum())
    print(f"Common mornings {len(dates)}/{len(coverage)}; {rejected} excluded", flush=True)
    candidates = {**build_a(market), **build_b(market)}
    if args.strategies and 'S08_H1' in args.strategies:
        from s08_trend import build_s08_hourly
        candidates['S08_H1'] = build_s08_hourly(market)
    requested_variants = set(args.strategies or ()) & {'S08_R15', 'S08_BODY'}
    if requested_variants:
        from s08_variants import build_variants
        candidates.update({sid: candidate for sid, candidate in build_variants(market).items()
                           if sid in requested_variants})
    if not args.strategies or any(s.startswith("B_") for s in args.strategies):
        from suite_baselines import build_baselines
        candidates.update(build_baselines(market))
    if args.strategies:
        missing = set(args.strategies)-set(candidates)-{"B_CASH"}
        if missing:
            raise ValueError(f"Unknown strategy IDs: {sorted(missing)}")
        candidates = {k: v for k, v in candidates.items() if k in args.strategies}
    # Builders above see every verified past bar. Only execution intents and
    # account state are restricted to the requested period; no cold indicators.
    if period['limited']:
        candidates = {sid: slice_candidate(candidate, period) for sid, candidate in candidates.items()}
    print(f"Execution [{period['start_inclusive']}, {period['end_exclusive']}); fresh $25,000 account", flush=True)
    for sid, candidate in candidates.items():
        print(f"{sid}: {len(candidate['signals'])} causal entry intents", flush=True)
    configs = {sid: candidate["config"] for sid, candidate in candidates.items()}
    (output / "strategy_configs.json").write_text(json.dumps(_clean(configs), indent=2, allow_nan=False), encoding="utf-8")
    data = ExecutionData(execution_minute)
    rows, detail, strict = [], {}, []
    (output / "trades").mkdir()
    (output / "marks").mkdir()
    (output / "signals").mkdir()
    for sid, candidate in candidates.items():
        candidate['signals'].to_csv(output / 'signals' / (sid+'.csv'),
                                    index_label='prospective_fill_time')
        if 'signal_audit' in candidate:
            candidate['signal_audit'].to_csv(output / 'signals' / (sid+'-audit.csv'),
                                           index_label='prospective_fill_time')
        if not args.skip_strict_audit and sid.startswith("S"):
            for mode in ("research", "protected"):
                result = run_candidate(data, candidate, mode=mode,
                                       risk_policy=protected_policy if mode == 'protected' else None)
                experiment = f"{sid}-strict-{mode}-s01"
                strict.append(dict(experiment_id=experiment, strategy=sid, mode=mode,
                                   status=result["status"], error=result["error"], breach=result["breach"],
                                   last_processed=result["last_processed"], trades=len(result["trades"]),
                                   final_equity=result["final_equity"], diagnostics=result["diagnostics"],
                                   risk_profile=args.risk_profile if mode == 'protected' else 'fixed_one_contract',
                                   scaling=result.get('scaling')))
                print(f"{experiment}: {result['status']} at {result['last_processed']}", flush=True)
        for slip in (.1, .2, .3):
            for mode in ("research", "protected"):
                experiment = f"{sid}-{mode}-s{round(slip*10):02d}"
                result = run_candidate(data, candidate, mode=mode, slippage=slip, eligible_dates=dates,
                                       risk_policy=protected_policy if mode == 'protected' else None)
                row = summarize(sid, candidate, result, mode, slip, dates, rejected, experiment)
                rows.append(row)
                detail[experiment] = breakdowns(result["trades"])
                pd.DataFrame(result["trades"]).to_csv(output / "trades" / (experiment+".csv"), index=False)
                if slip == .1:
                    pd.DataFrame(result["marks"]).to_csv(output / "marks" / (experiment+".csv"), index=False)
                (output / "trades" / (experiment+"-diagnostics.json")).write_text(
                    json.dumps(_clean({k: v for k, v in result.items() if k not in ("marks", "trades")}), indent=2, allow_nan=False), encoding="utf-8")
                print(f"{experiment}: {row['status']}; {row['trades']} trades, ${row['net_pnl']:.2f}, PF {row['profit_factor']}", flush=True)
    for slip in (.1, .2, .3):
        for mode in ("research", "protected"):
            experiment = f"B_CASH-{mode}-s{round(slip*10):02d}"
            rows.append(dict(experiment_id=experiment, strategy="B_CASH", name="No trade", version="1", timeframe="none", mode=mode,
                             slippage=slip, status="completed", **trade_metrics([]), max_marked_drawdown=0.,
                             skipped_risk=0, rejected_data_signals=0, entry_signals=0, last_processed=data.index[-1].isoformat(),
                             days_processed=len(set(data.sessions)), eligible_days_processed=len(dates), final_equity=25000.,
                             breached=False, permanent_stop=False, account_target_reached=False,
                             risk_profile=args.risk_profile if mode == 'protected' else 'no_trade',
                             bootstrap_low=None, bootstrap_high=None))
    strict_frame = pd.DataFrame(strict)
    strict_frame.to_csv(output / "strict_audits.csv", index=False)
    (output / "strict_audits.json").write_text(json.dumps(_clean(strict), indent=2, allow_nan=False), encoding="utf-8")
    metadata = dict(data_audit=market["audit"], evaluation_period=period,
                    coverage={"accepted": len(dates), "candidate_weekdays": len(coverage),
                    "excluded": rejected, "percent": len(dates)/len(coverage)*100,
                    "requirement": "All 721 same-contract eligible minute opens 02:00 through14:00 NY inclusive. Retrospective; holidays/no-trade unresolved."},
                    costs={"commission_per_contract_per_side": 1., "slippage_points_per_side": [.1, .2, .3], "dollars_per_point": 10., "tick": .1},
                    splits=SPLITS, strategy_configs=configs,
                    risk_profile=args.risk_profile, risk_policy=protected_policy.settings(),
                    candidate_diagnostics={sid: candidate['diagnostics'] for sid, candidate in candidates.items()},
                    experiment_scope={"selected_strategies": list(candidates),
                                      "new_hourly_variant": 'S08_H1' in candidates,
                                      "s08_variants": [sid for sid in candidates if sid.startswith('S08_')],
                                      "selection": "Standalone predeclared S08 changes only: H1 trend gate, 1.5R target, or directional body >=50% of range. No combinations, grid search, stop widening or risk relaxation.",
                                      "data_status": "Previously viewed history; additional hypothesis test, not untouched validation"},
                    assumptions=["Original signal recipes are retained; protected policy is explicitly selected by --risk-profile. Reference signal adapters normalize stops/exits and are distinct experiments.",
                    "Scale-after-lock profile, when selected: before $25100 floor, 0.25% equity / 5% allowance; after floor locks, 0.5% / 10%. Daily $100 stop, $200 buffer, cap20 unchanged. Trigger uses the observed EOD loss floor, never an intraday peak.",
                    "Higher-start profile, when selected: 0.5% equity / 10% remaining allowance from the first entry onward. No further fraction increase after floor lock. Daily $100 net-loss floor, $200 buffer, cap20 and all strategy rules unchanged. These are fractions, not a fixed dollar budget; available daily room can increase following same-session gains.",
                    "Original twelve recipes remain unchanged. Selected S08 variants are explicit counted experiments: H1 hourly-trend filter, R15 target-only change, BODY completed-bar directional body gate. Each runs separately; all specifications, intents and rejected filter decisions are recorded. No further tuning is performed by this run.",
                    "Market orders modeled with adverse slippage, stop-first same-minute ordering, target touches assumed fills; no tick/order-book queue evidence.",
                    "All positions have maximum180min holds and entry before11NY; common complete coverage extends through14NY. No late holiday positions inferred.",
                    "Mean exits use completed5m closes then next-minute open. Entries never jump an absent required minute.",
                    "MAE/MFE are conservative modeled-path excursions; favorable excursion on stop minute is unknown and not fabricated.",
                    "Exposure is elapsed time between minute-resolution fill timestamps; intraminute entry/exit duration is unresolved.",
                    "Expectancy R = mean net dollars / (frozen initial price risk * $10 * contracts); commissions included in numerator.",
                    "Bootstrap is 2000 whole NY-session iid resamples including eligible zero days; no multiple-testing correction or cross-day serial dependence adjustment; protected paths not bootstrapped.",
                    "The selected execution period starts with one fresh $25000 account/$24000 floor. Earlier verified bars only warm indicators. No positions, P/L, fees or risk state are carried in, and no resets occur within the run. Calendar/legacy segments allocate trades by entry timestamp and carry account state across their boundaries; segments outside the execution period were not evaluated.",
                    "The final-year data has previously been viewed. No untouched historical holdout remains.",
                    "+$1250 closed-equity marker preserves existing research; no verified prop-firm pass/payout compliance is inferred."],
                    software_versions={"numpy": np.__version__, "pandas": pd.__version__},
                    strict_audits_file="strict_audits.csv", runtime_seconds=time.perf_counter()-started)
    write_report(output, rows, detail, metadata)
    # Complete ledger contains strict failed attempts as well as qualified runs.
    ledger = pd.read_csv(output / "experiment_ledger.csv")
    strict_ledger = pd.DataFrame([dict(r, mode="strict_"+r["mode"], name=NAMES[r["strategy"]], slippage=.1) for r in strict])
    pd.concat([ledger, strict_ledger], ignore_index=True).to_csv(output / "experiment_ledger.csv", index=False)
    print(f"REPORT {output / 'dashboard.html'}; elapsed {time.perf_counter()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
