"""Independent read-only reconciliation of reversal-suite report artifacts.

Usage: python audit_reversal_outputs.py BOARD [--reference PRIOR_BOARD]
No project engine/metric functions are imported. JSON report goes to stdout or
--output; all financial checks independently recompute from exported trades.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

TOL = 1e-6


def csv(path):
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def rounded(value, up):
    scaled = np.round(np.asarray(value, dtype=float)*10, 7)
    return np.where(up, np.ceil(scaled), np.floor(scaled))/10


def independent_metrics(trades):
    if trades.empty:
        return dict(trades=0, net_pnl=0., wins=0, losses=0, breakevens=0,
                    win_rate=None, expectancy_r=None, longest_losing_streak=0,
                    average_trade=None, average_win=None, average_loss=None,
                    profit_factor=None, worst_day=0., commissions=0.,slippage_dollars=0.,exposure_minutes=0.)
    net = trades.net_dollars.to_numpy(dtype=float)
    streak = longest = 0
    for value in net:
        streak = streak+1 if value < 0 else 0
        longest = max(longest, streak)
    positive,negative=net[net>0],net[net<0]
    return dict(trades=len(net), net_pnl=float(net.sum()), wins=int((net>0).sum()),
                losses=int((net<0).sum()), breakevens=int((net==0).sum()),
                win_rate=float(100*(net>0).mean()), expectancy_r=float(trades.r_multiple.mean()),
                longest_losing_streak=longest,average_trade=float(net.mean()),
                average_win=float(positive.mean()) if len(positive) else None,
                average_loss=float(negative.mean()) if len(negative) else None,
                profit_factor=float(positive.sum()/-negative.sum()) if len(negative) else None,
                worst_day=float(min(0.,trades.groupby('ny_session').net_dollars.sum().min())),
                commissions=float(trades.commission_dollars.sum()),
                slippage_dollars=float(trades.slippage_dollars.sum()),
                exposure_minutes=float(trades.elapsed_minutes.sum()))


def audit(board, references=()):
    board = Path(board)
    payload = json.loads((board/"performance.json").read_text(encoding="utf-8"))
    metadata, experiments = payload["metadata"], payload["experiments"]
    configs = metadata["strategy_configs"]
    periods = metadata.get("evaluation_periods", {})
    issues, notices, counts = [], [], []
    trade_frames = {}
    def check(value, exp, reason):
        if not bool(value):
            issues.append(dict(experiment=exp, issue=reason))
    for row in experiments:
        exp, sid = row["experiment_id"], row["strategy"]
        if sid == 'B_CASH':
            check(row['trades']==0 and row['net_pnl']==0 and row['final_equity']==25000,exp,'No-trade reference accounting')
            continue
        if row["status"] == "not_run":
            check(row.get("assessment") == "NOT RUN", exp, "Unavailable candidate not labeled NOT RUN")
            continue
        scope = row.get("period", "full")
        folder = board/scope if (board/scope).exists() else board
        frame = csv(folder/"trades"/(exp+".csv"))
        trade_frames[exp] = frame
        diag = json.loads((folder/"trades"/(exp+"-diagnostics.json")).read_text())
        coverage = csv(folder/"coverage.csv")
        accepted = set(coverage.loc[coverage.eligible, "date"].astype(str))
        metrics = independent_metrics(frame)
        counts.append(dict(experiment=exp, **metrics))
        for key, value in metrics.items():
            if key not in row:
                continue
            actual = row[key]
            check(actual is None if value is None else actual is not None and abs(float(actual)-float(value)) < TOL,
                  exp, "Summary mismatch: "+key)
        check(row["status"] == diag["status"], exp, "Status differs from diagnostic")
        open_position = diag.get("open_position")
        open_fee = 0 if open_position is None else open_position["quantity"]*row.get("commission_per_side",1.)
        check(abs(25000+metrics["net_pnl"]-open_fee-row["final_equity"]) < TOL, exp, "Final cash versus closed trade net/open entry fee")
        check(abs(diag["final_equity"]-row["final_equity"]) < TOL, exp, "Diagnostic final equity")
        check(row.get("open_positions", int(open_position is not None)) == int(open_position is not None), exp, "Open exposure count")
        if row["status"] == "completed":
            check(open_position is None, exp, "Completed run retains exposure")
        period = periods.get(scope, metadata.get("evaluation_period", {}))
        last = pd.Timestamp(row["last_processed"])
        if period:
            check(pd.Timestamp(period["start_inclusive"]) <= last < pd.Timestamp(period["end_exclusive"]), exp, "Last processed outside declared dates")
        if frame.empty:
            continue
        entry, exit = pd.to_datetime(frame.entry_time,utc=True), pd.to_datetime(frame.exit_time,utc=True)
        signal, available = pd.to_datetime(frame.signal_time,utc=True), pd.to_datetime(frame.source_available_at,utc=True)
        check(entry.is_monotonic_increasing and (exit >= entry).all(), exp, "Trade chronology")
        check((signal == entry).all() and (available <= entry).all(), exp, "Next-open/source availability")
        elapsed=(exit-entry).dt.total_seconds()/60
        check(np.allclose(elapsed,frame.elapsed_minutes,atol=TOL),exp,"Elapsed exposure minutes")
        check((elapsed<=configs[sid].get('hold_minutes',90)+TOL).all(),exp,"Time stop exceeded")
        check((entry.iloc[1:].to_numpy() >= exit.iloc[:-1].to_numpy()).all(), exp, "Overlapping trades")
        check((exit <= last).all(), exp, "Trade after last processed timestamp")
        if period:
            check(((entry >= pd.Timestamp(period["start_inclusive"])) & (exit < pd.Timestamp(period["end_exclusive"]))).all(), exp, "Trade outside requested period")
        civil = entry.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
        check(civil.isin(accepted).all(), exp, "Entry outside identical qualified mornings")
        config = configs[sid]
        windows = config.get("entry_windows", [dict(timezone=config.get("entry_timezone","America/New_York"), start=config.get("entry_start_minute",420), end=config.get("entry_end_minute",660))])
        allowed = np.zeros(len(frame),dtype=bool)
        for window in windows:
            local = entry.dt.tz_convert(window["timezone"])
            clock = local.dt.hour*60+local.dt.minute
            allowed |= ((local.dt.dayofweek < 5) & (clock >= window["start"]) & (clock < window["end"])).to_numpy()
        check(allowed.all(), exp, "Entry outside specified half-open clock")
        q, side = frame.quantity.to_numpy(), frame.side.to_numpy()
        check(((q>=1)&(q<=20)&(q%1==0)).all(), exp, "Invalid contract quantity")
        check(np.isin(side,[-1,1]).all(),exp,"Invalid direction")
        if row["mode"] == "research":
            check((q==1).all(),exp,"Research quantity differs from one")
        risk = (frame.entry_price-frame.stop)*frame.side
        check((risk>0).all() and np.allclose(risk,frame.initial_r,atol=TOL), exp, "Frozen risk/stop side")
        expected_r = 2. if sid == "S08" else 1.
        check(config.get("target_r") == expected_r, exp, "Frozen candidate target ratio changed")
        target = rounded(frame.entry_price+side*expected_r*risk, side<0)
        check(np.allclose(target,frame.target,atol=TOL),exp,"Actual-fill rounded target ratio")
        check(np.allclose(frame.stop*10,np.round(frame.stop*10),atol=TOL),exp,"Off-tick stop")
        if sid.startswith("R"):
            check("frozen_atr" in frame and "min_stop_distance" in frame,exp,"Missing frozen risk audit")
            if "frozen_atr" in frame:
                check((frame.frozen_atr>0).all() and (risk+TOL>=.5*frame.frozen_atr).all(),exp,"Actual-fill risk below0.5priorATR")
                check(np.allclose(frame.min_stop_distance,.5*frame.frozen_atr,atol=TOL),exp,"Minimum risk gate changed")
            if "target_floor" in frame:
                check((frame.target_floor.isna() | (frame.target+TOL>=frame.target_floor)).all(),exp,"Target beyond permitted lower room")
            if "target_ceiling" in frame:
                check((frame.target_ceiling.isna() | (frame.target-TOL<=frame.target_ceiling)).all(),exp,"Target beyond permitted upper room")
        fee = 2*row.get("commission_per_side",1.)*q
        gross = (frame.exit_price-frame.entry_price)*side*10*q
        net = gross-fee
        check(np.allclose(gross,frame.gross_dollars,atol=TOL),exp,"Gross dollars")
        check(np.allclose(fee,frame.commission_dollars,atol=TOL),exp,"Round-trip commissions")
        check(np.allclose(net,frame.net_dollars,atol=TOL),exp,"Net dollars")
        check(np.allclose(net/(risk*10*q),frame.r_multiple,atol=TOL),exp,"Net initial-risk expectancy")
        check(np.allclose(25000+frame.net_dollars.cumsum(),frame.final_equity,atol=TOL),exp,"Running account reconciliation/no resets")
        expected_entry = rounded(frame.entry_reference+side*row["slippage"],side>0)
        expected_exit = rounded(frame.exit_reference-side*row["slippage"],side<0)
        check(np.allclose(expected_entry,frame.entry_price,atol=TOL),exp,"Adverse entry fill")
        check(np.allclose(expected_exit,frame.exit_price,atol=TOL),exp,"Adverse exit fill")
        slippage = (abs(frame.entry_price-frame.entry_reference)+abs(frame.exit_price-frame.exit_reference))*10*q
        check(np.allclose(slippage,frame.slippage_dollars,atol=TOL),exp,"Slippage total accounting")
        cap = config.get("max_entries_per_ny_session",config.get("max_filled_entries_per_session",2))
        check(frame.groupby("ny_session").size().le(cap).all(),exp,"Filled-entry daily cap")
        if "one_attempt_key" in frame:
            keys = frame.one_attempt_key.dropna()
            check(keys.is_unique,exp,"Repeated event attempt accepted")
        if row["mode"] == "protected":
            check((frame.planned_stop_loss<=frame.risk_budget+TOL).all(),exp,"Planned stop risk exceeds sizing budget")
            unit = risk*10+row["slippage"]*10+2*row.get("commission_per_side",1.)
            check(np.allclose(unit*q,frame.planned_stop_loss,atol=TOL),exp,"Sizing omits fees/adverse stop slippage")
            if all(column in frame for column in ('loss_threshold_at_entry','equity_fraction_at_entry','allowance_fraction_at_entry')):
                settings=metadata.get('risk_policy',{})
                cash_before=25000.+frame.net_dollars.cumsum()-frame.net_dollars
                session_start=cash_before.groupby(frame.ny_session).transform('first')
                floor=frame.loss_threshold_at_entry
                budget=np.maximum(0.,np.minimum.reduce([
                    (cash_before*frame.equity_fraction_at_entry).to_numpy(),
                    ((cash_before-floor)*frame.allowance_fraction_at_entry).to_numpy(),
                    (cash_before-floor-settings.get('account_buffer',200.)).to_numpy(),
                    (cash_before-session_start+settings.get('daily_loss',100.)).to_numpy()]))
                quantity=np.minimum(settings.get('max_contracts',20),np.floor((budget+1e-9)/unit))
                check(np.allclose(budget,frame.risk_budget,atol=TOL),exp,"Capital/allowance/daily sizing budget")
                check(np.allclose(quantity,q,atol=TOL),exp,"Integer sizing from approved budget")
                highest,expected_floor=25000.,24000.
                for session,group in frame.groupby('ny_session',sort=False):
                    expected_floor=max(expected_floor,min(25100.,highest-1000.))
                    check(np.allclose(group.loss_threshold_at_entry,expected_floor,atol=TOL),exp,"EOD trailing floor at entry")
                    highest=max(highest,float(group.final_equity.iloc[-1]))
            if row.get("stop_time"):
                check((exit<=pd.Timestamp(row["stop_time"])).all(),exp,"Entry/exit after permanent stop")
        if row.get("max_marked_drawdown") is not None and open_position is None:
            cash_path = np.r_[25000.,25000.+frame.net_dollars.cumsum().to_numpy()]
            cash_dd = float((np.maximum.accumulate(cash_path)-cash_path).max())
            check(row["max_marked_drawdown"]+TOL>=cash_dd,exp,"Marked drawdown below closed-cash drawdown")
        if "R20" == sid:
            check(frame.event_id.is_unique,exp,"Multiple fills per release event")
            publication = pd.to_datetime(frame.publication_time,utc=True)
            delay = (entry-publication).dt.total_seconds()/60
            check(delay.isin([10,15,20]).all(),exp,"Event entry before confirmation or beyond expiry")
    # Exact S08 comparisons require the same execution period and risk profile.
    reference_matches = []
    all_reference_matches = []
    for reference in references:
        reference = Path(reference)
        prior = json.loads((reference/"performance.json").read_text())
        for row in experiments:
            if row["strategy"] not in {'S08','R13','R14','R16','R17'} or row["status"] == "not_run": continue
            scope = row.get("period","full")
            period = periods.get(scope,metadata.get("evaluation_period",{}))
            prior_period = prior['metadata'].get('evaluation_periods',{}).get(scope,prior['metadata'].get('evaluation_period',{}))
            if period.get("start_inclusive") != prior_period.get("start_inclusive") or period.get("end_exclusive") != prior_period.get("end_exclusive"): continue
            matching = [x for x in prior["experiments"] if x["strategy"] == row['strategy'] and x.get('period',scope)==scope and x["mode"] == row["mode"] and x["slippage"] == row["slippage"] and (row["mode"] == "research" or x.get("risk_profile") == row.get("risk_profile"))]
            for old in matching:
                current = trade_frames[row["experiment_id"]]
                before = csv(reference/old.get('trades_file','trades/'+old["experiment_id"]+".csv"))
                keys = [x for x in ["entry_time","exit_time","side","quantity","entry_price","exit_price","stop","target","net_dollars","exit_reason"] if x in before]
                try:
                    pd.testing.assert_frame_equal(current[keys].reset_index(drop=True),before[keys].reset_index(drop=True),check_dtype=False,atol=TOL,rtol=0)
                    same = True
                except AssertionError:
                    same = False
                economic_same=True
                for field in ('trades','net_pnl','win_rate','profit_factor','expectancy_r','max_marked_drawdown','final_equity','last_processed','stop_time','status','skipped_risk','entry_signals'):
                    if field not in old or field not in row:continue
                    a,b=row[field],old[field]
                    same_field=(abs(a-b)<TOL if isinstance(a,(float,int)) and isinstance(b,(float,int)) else a==b)
                    economic_same&=same_field
                    check(same_field,row['experiment_id'],'Stage/control economic field changed:'+field)
                check(same,row["experiment_id"],"Original stage/control trades changed against "+str(reference))
                record=dict(experiment=row["experiment_id"],reference=str(reference),identical=same,economic_fields_identical=economic_same)
                all_reference_matches.append(record)
                if row['strategy']=='S08':reference_matches.append(record)
    if not reference_matches:
        notices.append("No matching-period original S08 reference was supplied/found; control equivalence not assessed.")
    strict_records=[]
    strict_path=board/'strict_audits.json'
    if strict_path.exists():
        strict_records=json.loads(strict_path.read_text())
        for row in strict_records:
            exp,sid=row['experiment_id'],row['strategy']
            folder=board/row.get('period','full')
            if not folder.exists():folder=board
            frame=csv(folder/'strict'/(exp+'.csv'))
            metric=independent_metrics(frame)
            for key,value in metric.items():
                if key not in row:continue
                actual=row[key]
                check(actual is None if value is None else actual is not None and abs(float(actual)-float(value))<TOL,exp,'Strict summary mismatch:'+key)
            open_position=row.get('open_position')
            open_fee=0 if open_position is None else open_position['quantity']
            check(abs(25000+metric['net_pnl']-open_fee-row['final_equity'])<TOL,exp,'Strict final cash reconciliation')
            check(row['status']!='completed' or open_position is None,exp,'Strict completed with exposure')
            check(row['status']!='failed_data' or row.get('error') is not None,exp,'Strict failed without data diagnostic')
            if frame.empty:continue
            entry,exit=pd.to_datetime(frame.entry_time,utc=True),pd.to_datetime(frame.exit_time,utc=True)
            check((entry<=exit).all() and entry.is_monotonic_increasing,exp,'Strict trade chronology')
            check((exit<=pd.Timestamp(row['last_processed'])).all(),exp,'Strict trade after processed endpoint')
            risk=(frame.entry_price-frame.stop)*frame.side
            check((risk>0).all() and np.allclose(risk,frame.initial_r,atol=TOL),exp,'Strict frozen risk')
            target_r=2. if sid=='S08' else 1.
            target=rounded(frame.entry_price+frame.side*target_r*risk,frame.side<0)
            check(np.allclose(target,frame.target,atol=TOL),exp,'Strict target ratio')
            if sid.startswith('R'):
                check((risk+TOL>=.5*frame.frozen_atr).all(),exp,'Strict minimum risk gate')
                if 'target_floor' in frame:check((frame.target_floor.isna()|(frame.target+TOL>=frame.target_floor)).all(),exp,'Strict target floor')
                if 'target_ceiling' in frame:check((frame.target_ceiling.isna()|(frame.target-TOL<=frame.target_ceiling)).all(),exp,'Strict target ceiling')
            gross=(frame.exit_price-frame.entry_price)*frame.side*10*frame.quantity
            check(np.allclose(gross-2*frame.quantity,frame.net_dollars,atol=TOL),exp,'Strict net accounting')
            check(np.allclose(25000+frame.net_dollars.cumsum(),frame.final_equity,atol=TOL),exp,'Strict running balance/no resets')
            if row['mode']=='strict_research':check(frame.quantity.eq(1).all(),exp,'Strict research contract size')
        ledger=csv(board/'experiment_ledger.csv')
        expected_ids={r['experiment_id'] for r in experiments+strict_records}
        check(len(ledger)==len(experiments)+len(strict_records),'ledger','Experiment row count')
        check(set(ledger.experiment_id)==expected_ids and ledger.experiment_id.is_unique,'ledger','Missing/duplicate qualified or strict experiments')
    provenance=metadata.get('calendar_audit')
    if provenance is not None:
        check(provenance.get('status')=='COMPLETE_VERIFIED_FOR_CACHED_REQUEST','calendar','Incomplete manifest')
        check(provenance.get('rows')==117 and provenance.get('event_counts')=={'CPI':58,'NFP':59},'calendar','Verified publication inventory')
        check(provenance.get('csv_sha256')=='c74bd5637399814240484a0377e0b6a640aa6a0481ae468fdbbc1d3e94b24030','calendar','Verified CSV checksum')
    source_hashes=metadata.get('implementation_sha256',{})
    if source_hashes:
        project=Path(metadata['data_audit']['minute']['file']).parents[3]
        for name,expected in source_hashes.items():
            actual=hashlib.sha256((project/name).read_bytes()).hexdigest()
            check(actual==expected,'implementation','Source changed since recorded run:'+name)
        calendar_file=project/'data/reference/reversal_calendar.csv'
        if provenance is not None and calendar_file.exists():
            check(hashlib.sha256(calendar_file.read_bytes()).hexdigest()==provenance['csv_sha256'],'calendar','Runtime calendar differs from recorded provenance')
    for row in experiments:
        if row['status']=='not_run':continue
        scope=row.get('period','full')
        if 'validation_start_effective' in row:
            period=periods[scope]
            check(row['validation_start_effective']==max(period['start_inclusive'],'2024-10-14T00:00:00+00:00'),row['experiment_id'],'Effective validation start')
            check(row['validation_end_exclusive_effective']==min(period['end_exclusive'],'2025-10-14T00:00:00+00:00'),row['experiment_id'],'Effective validation end')
            if row['mode']=='protected' or row['strategy']=='S08':
                check(row.get('screening_pass') is None,row['experiment_id'],'Account/control improperly treated as reversal validation')
            frame=trade_frames[row['experiment_id']]
            if len(frame):
                stamps=pd.to_datetime(frame.entry_time,utc=True)
                validation=frame.loc[(stamps>=pd.Timestamp('2024-10-14',tz='UTC'))&(stamps<pd.Timestamp('2025-10-14',tz='UTC'))]
            else:validation=frame
            metrics=independent_metrics(validation)
            for field in ('trades','net_pnl','win_rate','expectancy_r'):
                actual=row.get('validation_'+field)
                expected=metrics[field]
                check(actual is None if expected is None else actual is not None and abs(actual-expected)<TOL,row['experiment_id'],'Independent validation:'+field)
        if row['mode']=='research' and row['status']=='completed' and row.get('trades',0)>0 and 'session_win_rate_ci_low' in row:
            frame=trade_frames[row['experiment_id']].copy()
            folder=board/scope if (board/scope).exists() else board
            coverage=csv(folder/'coverage.csv')
            dates=sorted(coverage.loc[coverage.eligible,'date'].astype(str))
            frame['won']=(frame.net_dollars>0).astype(int)
            group=frame.groupby('ny_session').agg(count=('net_dollars','size'),wins=('won','sum'),net=('net_dollars','sum'),risk=('r_multiple','sum')).reindex(dates,fill_value=0)
            sampled=np.random.default_rng(20261014).integers(0,len(dates),size=(2000,len(dates)))
            count=group['count'].to_numpy()[sampled].sum(axis=1)
            keep=count>0
            for field,values in [('session_win_rate',100*group.wins.to_numpy()[sampled].sum(axis=1)),('expectancy_dollars',group.net.to_numpy()[sampled].sum(axis=1)),('expectancy_r',group.risk.to_numpy()[sampled].sum(axis=1))]:
                interval=np.quantile(values[keep]/count[keep],[.025,.975])
                check(np.allclose(interval,[row[field+'_ci_low'],row[field+'_ci_high']],atol=TOL),row['experiment_id'],'Independent whole-session bootstrap:'+field)
    return dict(board=str(board),experiments_checked=len(experiments),trade_rows_checked=sum(x["trades"] for x in counts),
                strict_experiments_checked=len(strict_records),
                strict_trade_rows_checked=sum(x['trades'] for x in strict_records),
                issues=issues,notices=notices,s08_reference_comparisons=reference_matches,
                stage_reference_comparisons=all_reference_matches,recomputed_counts=counts)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("board",type=Path)
    parser.add_argument("--reference",type=Path,action="append",default=[])
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    result=audit(args.board,args.reference)
    text=json.dumps(result,indent=2,allow_nan=False)
    if args.output: args.output.write_text(text,encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="recomputed_counts"},indent=2))
    raise SystemExit(bool(result["issues"]))


if __name__ == "__main__": main()
