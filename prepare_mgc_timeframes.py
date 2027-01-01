"""Authorized native hourly/daily acquisition and local MGC timeframe preparation."""
import argparse
import importlib.metadata
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
from plan_mgc_timeframes import BASE_REQUEST, cached_minute, digest, matching_request

START=pd.Timestamp(BASE_REQUEST['start'])
END=pd.Timestamp(BASE_REQUEST['end'])
NATIVE={'ohlcv-1h':3600,'ohlcv-1d':86400}


def dump(path,value):
    tmp=path.with_suffix(path.suffix+'.partial')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(path)


def write_csv(frame,path):
    tmp=path.with_suffix(path.suffix+'.partial')
    frame.to_csv(tmp,index=False)
    tmp.replace(path)


def validate(frame,seconds):
    required={'timestamp','open','high','low','close','volume','instrument_id'}
    if not required.issubset(frame):
        raise ValueError('Required native columns missing')
    frame=frame.copy()
    frame['timestamp']=pd.to_datetime(frame.timestamp,utc=True,format='ISO8601')
    t=frame.timestamp
    if frame.empty or not t.is_monotonic_increasing or t.duplicated().any():
        raise ValueError('Empty, duplicate or unordered native candles')
    if (t<START).any() or (t>=END).any() or not t.eq(t.dt.floor(f'{seconds}s')).all():
        raise ValueError('Native timestamp outside request or interval grid')
    for field in ['open','high','low','close','volume','instrument_id']:
        frame[field]=pd.to_numeric(frame[field],errors='raise')
        if not frame[field].map(math.isfinite).all():
            raise ValueError(f'Nonfinite {field}')
    if not ((frame[['open','high','low','close']]>0).all(axis=1)&
            (frame.low<=frame[['open','close']].min(axis=1))&
            (frame.high>=frame[['open','close']].max(axis=1))&
            (frame.volume>=0)&(frame.volume%1==0)&(frame.instrument_id%1==0)).all():
        raise ValueError('Invalid native OHLCV or contract ID')
    frame['instrument_id']=frame.instrument_id.astype('int64')
    frame['volume']=frame.volume.astype('int64')
    return frame


def acquire(root,allow_download):
    import databento as db
    cache=cached_minute(root)
    home=root/'data/databento/MGC_mtf_20211014_20261014'
    home.mkdir(parents=True,exist_ok=True)
    paths={}
    missing=[]
    already_committed=0.0
    for schema in NATIVE:
        folder=home/schema
        folder.mkdir(exist_ok=True)
        raw=folder/'history.dbn'
        marker=folder/'download_complete.json'
        request=dict(BASE_REQUEST,schema=schema)
        if raw.exists() != marker.exists():
            raise ValueError(f'Incomplete download state at {folder}; inspect before any repeat purchase')
        if marker.exists():
            saved=json.loads(marker.read_text(encoding='utf-8'))
            already_committed+=float(saved['estimated_cost_usd'])
            if not matching_request(saved['request'],request) or digest(raw)!=saved['raw_sha256']:
                raise ValueError(f'Cached raw request/hash mismatch: {schema}')
        else:
            missing.append((schema,request,folder))
        paths[schema]=folder
    if missing:
        if not os.environ.get('DATABENTO_API_KEY'):
            raise ValueError('DATABENTO_API_KEY missing in this terminal')
        client=db.Historical()
        estimates={s:float(client.metadata.get_cost(**req)) for s,req,_ in missing}
        if any(not math.isfinite(v) or v<0 for v in estimates.values()):
            raise ValueError('Invalid provider estimates')
        total=sum(estimates.values())
        print('New estimates:',estimates,flush=True)
        print(f'Total before credits: ${total:.6f}; authorized cap: $0.35',flush=True)
        if total+already_committed>0.35:
            raise ValueError('Updated combined estimate exceeds authorization; no downloads made')
        if not allow_download:
            raise ValueError('Missing native files; add --download-approved to perform authorized downloads')
        for schema,req,folder in missing:
            print(f'Downloading {schema} only...',flush=True)
            raw=folder/'history.dbn'
            # Raw path remains on interruption; refuse repeat billing until inspected.
            client.timeseries.get_range(**req,path=raw)
            dump(folder/'download_complete.json',dict(request=req,estimated_cost_usd=estimates[schema],
                raw_sha256=digest(raw),completed_at=datetime.now(timezone.utc).isoformat(),
                sdk_version=importlib.metadata.version('databento')))
    frames={'ohlcv-1m':validate(pd.read_csv(cache['csv']),60)}
    for schema,folder in paths.items():
        raw=folder/'history.dbn'
        store=db.DBNStore.from_file(raw)
        df=store.to_df(price_type='float',pretty_ts=True,tz='UTC',map_symbols=True).reset_index()
        df=df.rename(columns={'ts_event':'timestamp'})
        keep=['timestamp','open','high','low','close','volume','instrument_id']+(['symbol'] if 'symbol' in df else [])
        df=validate(df[keep],NATIVE[schema])
        write_csv(df,folder/'candles.csv')
        request=dict(BASE_REQUEST,schema=schema)
        dump(folder/'manifest.json',dict(request=request,rows=len(df),first=df.timestamp.iloc[0].isoformat(),
            last=df.timestamp.iloc[-1].isoformat(),raw_sha256=digest(raw),csv_sha256=digest(folder/'candles.csv'),
            prices='original unadjusted',timestamp='UTC bar open',source='Databento native'))
        frames[schema]=df
    return home,frames,cache


def native_bars(frame,seconds):
    out=frame.rename(columns={'timestamp':'bar_start'}).copy()
    out['bar_end']=out.bar_start+pd.Timedelta(seconds=seconds)
    out['available_at']=out.bar_end
    out['observed_first']=out.bar_start
    out['observed_last']=out.bar_start
    out['instrument_ids']=out.instrument_id.astype(str)
    out['multiple_contracts']=False
    out['source_rows']=1
    out['source_grid_slots']=1
    out['unobserved_slots']=0
    out['partial_request_boundary']=(out.bar_start<START)|(out.bar_end>END)
    return out


def session_labels(timestamps):
    local=timestamps.dt.tz_convert('America/New_York')
    dates=local.dt.tz_localize(None).dt.normalize()
    return dates+pd.to_timedelta((local.dt.hour>=18).astype(int),unit='D')


def session_boundary(labels):
    # Build calendar wall times before timezone conversion, preserving DST.
    return (labels-pd.Timedelta(days=1)+pd.Timedelta(hours=18)).dt.tz_localize('America/New_York').dt.tz_convert('UTC')


def bounds(frame,kind):
    t=frame.bar_start
    if isinstance(kind,int):
        start=t.dt.floor(f'{kind}min')
        return start,start+pd.Timedelta(minutes=kind)
    if kind=='daily_session':
        labels=session_labels(t)
        return session_boundary(labels),session_boundary(labels+pd.Timedelta(days=1))
    # Daily session source labels refer to the calendar date at bar_end in NY.
    labels=frame.bar_end.dt.tz_convert('America/New_York').dt.tz_localize(None).dt.normalize()
    freq={'monthly_session':'M','yearly_session':'Y'}[kind]
    periods=labels.dt.to_period(freq)
    begin=periods.dt.start_time
    finish=(periods+1).dt.start_time
    return session_boundary(begin),session_boundary(finish)


def aggregate(frame,kind,source_seconds=None):
    work=frame.copy()
    work['_start'],work['_end']=bounds(work,kind)
    groups=work.groupby('_start',sort=True)
    out=groups.agg(bar_end=('_end','first'),open=('open','first'),high=('high','max'),
        low=('low','min'),close=('close','last'),volume=('volume','sum'),
        observed_first=('observed_first','min'),observed_last=('observed_last','max'),
        source_rows=('source_rows','sum'),partial_child=('partial_request_boundary','max')).reset_index().rename(columns={'_start':'bar_start'})
    ids=groups.instrument_ids.agg(lambda values:'|'.join(sorted(set('|'.join(values).split('|')),key=int)))
    out['instrument_ids']=ids.to_numpy()
    out['multiple_contracts']=out.instrument_ids.str.contains('|',regex=False)
    if source_seconds:
        out['source_grid_slots']=((out.bar_end-out.bar_start).dt.total_seconds()/source_seconds).astype('int64')
        # source_rows counts native observations for fixed and session daily sources.
        out['unobserved_slots']=(out.source_grid_slots-out.source_rows).clip(lower=0)
    else:
        begin=out.bar_start.dt.tz_convert('America/New_York').dt.tz_localize(None).dt.normalize()
        end=out.bar_end.dt.tz_convert('America/New_York').dt.tz_localize(None).dt.normalize()
        out['source_grid_slots']=(end-begin).dt.days
        out['unobserved_slots']=(out.source_grid_slots-groups.size().to_numpy()).clip(lower=0)
    out['partial_request_boundary']=out.pop('partial_child')|(out.bar_start<START)|(out.bar_end>END)
    out['available_at']=out.bar_end
    # Preserve gap uncertainty from children (including session maintenance).
    out['has_unobserved_child_slots']=groups.unobserved_slots.max().to_numpy()>0
    return out


def enrich(frame,conditions):
    frame=frame.copy()
    flag=pd.Series(False,index=frame.index)
    for day in conditions:
        if day.get('condition')!='available':
            start=pd.Timestamp(day['date'],tz='UTC')
            flag|=(frame.bar_start<start+pd.Timedelta(days=1))&(frame.bar_end>start)
    frame['provider_quality_flagged']=flag
    if 'has_unobserved_child_slots' not in frame:
        frame['has_unobserved_child_slots']=False
    frame['coverage_uncertain']=(frame.unobserved_slots>0)|frame.has_unobserved_child_slots
    frame['partial_period']=frame.partial_request_boundary
    frame['incomplete_or_unobserved']=frame.partial_period|frame.coverage_uncertain
    frame['tradable_without_roll_review']=~frame.multiple_contracts
    frame['availability_basis']='bar_end_only; actual publication latency/revisions unknown'
    return frame


def audit_native(frame,seconds,folder):
    delta=frame.timestamp.diff().dt.total_seconds()
    gap=frame.loc[delta>seconds,['timestamp']].copy()
    gap['previous_timestamp']=frame.timestamp.shift()[delta>seconds]
    gap['unobserved_grid_slots']=(delta[delta>seconds]/seconds-1).astype('int64')
    gap['classification']='unresolved: closure, no-trade or missing data'
    write_csv(gap,folder/'gaps.csv')
    roll=frame.loc[frame.instrument_id.ne(frame.instrument_id.shift()),['timestamp','instrument_id']].copy()
    roll['previous_instrument_id']=frame.instrument_id.shift()[roll.index]
    write_csv(roll,folder/'contract_transitions.csv')
    return dict(rows=len(frame),gaps=len(gap),instruments=int(frame.instrument_id.nunique()),
                contract_changes=max(len(roll)-1,0),duplicate_timestamps=0,ohlcv_valid=True)


def reconcile(minute,hour,daily,folder):
    summaries=[]
    for name,native,freq in [('hour',hour,'h'),('day',daily,'D')]:
        a=minute.assign(bucket=minute.timestamp.dt.floor(freq)).groupby('bucket').agg(
            open=('open','first'),high=('high','max'),low=('low','min'),close=('close','last'),volume=('volume','sum'),
            contracts=('instrument_id','nunique'))
        b=native.set_index('timestamp')[['open','high','low','close','volume']]
        joined=a.join(b,how='outer',lsuffix='_minute',rsuffix='_native')
        match=pd.Series(True,index=joined.index)
        for field in ['open','high','low','close','volume']:
            tolerance=0 if field=='volume' else 1e-7
            match&=(joined[field+'_minute']-joined[field+'_native']).abs()<=tolerance
        bad=joined.loc[~match].reset_index()
        write_csv(bad,folder/f'{name}_cross_schema_differences.csv')
        summaries.append(dict(native=name,compared_periods=len(joined),differences=len(bad),
            interpretation='Confirmed cross-schema inconsistency, not proof which schema is wrong; differing contract mapping, revisions or missing data require investigation.'))
    return summaries


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download-approved',action='store_true')
    args=parser.parse_args()
    root=Path(__file__).parent
    try:
        home,frames,cache=acquire(root,args.download_approved)
        # Cache quality metadata; this program never silently discards a flagged day.
        quality_path=Path(cache['csv']).parent/'dataset_conditions.json'
        if not quality_path.exists():
            raise ValueError('dataset_conditions.json missing; run audit_history.py --fetch-quality first')
        conditions=json.loads(quality_path.read_text(encoding='utf-8'))
        output=home/datetime.now(timezone.utc).strftime('prepared-%Y%m%dT%H%M%S%fZ')
        output.mkdir(exist_ok=False)
        audits={}
        for schema,frame in frames.items():
            folder=output/schema
            folder.mkdir()
            seconds={'ohlcv-1m':60,'ohlcv-1h':3600,'ohlcv-1d':86400}[schema]
            audits[schema]=audit_native(frame,seconds,folder)
        cross=reconcile(frames['ohlcv-1m'],frames['ohlcv-1h'],frames['ohlcv-1d'],output)
        minute=native_bars(frames['ohlcv-1m'],60)
        hour=native_bars(frames['ohlcv-1h'],3600)
        session=aggregate(minute,'daily_session',60)
        tables=[('5m',lambda:aggregate(minute,5,60),'cached native 1m; UTC midnight grid'),
                ('15m',lambda:aggregate(minute,15,60),'cached native 1m; UTC midnight grid'),
                ('30m',lambda:aggregate(minute,30,60),'cached native 1m; UTC midnight grid'),
                ('1h',lambda:hour,'native ohlcv-1h; UTC hourly grid'),
                ('4h',lambda:aggregate(hour,240,3600),'native 1h; UTC 00/04/08/12/16/20 boundaries'),
                ('daily_utc_native',lambda:native_bars(frames['ohlcv-1d'],86400),'native ohlcv-1d; UTC midnight'),
                ('daily_session',lambda:session,'cached native 1m; 18:00 America/New_York calendar boundaries'),
                ('monthly_session',lambda:aggregate(session,'monthly_session'),'session daily; calendar session-date month'),
                ('yearly_session',lambda:aggregate(session,'yearly_session'),'session daily; calendar session-date year')]
        inventory=[]
        for name,make,source in tables:
            print(f'Preparing {name}...',flush=True)
            result=enrich(make(),conditions)
            path=output/f'{name}.csv'
            write_csv(result,path)
            row=dict(timeframe=name,source=source,first_observed=result.observed_first.iloc[0].isoformat(),
                last_observed=result.observed_last.iloc[-1].isoformat(),rows=len(result),file=str(path.resolve()),
                sha256=digest(path),mixed_contract_bars=int(result.multiple_contracts.sum()),
                partial_periods=int(result.partial_period.sum()),uncertain_coverage_bars=int(result.coverage_uncertain.sum()),
                provider_flagged_bars=int(result.provider_quality_flagged.sum()),
                known_issues='Unobserved slots not confirmed missing; feed arrival/revisions unknown; inspect cross-schema differences; mixed-contract bars need roll handling')
            inventory.append(row)
            dump(output/f'{name}.manifest.json',dict(**row,request=BASE_REQUEST,
                interval_convention='[bar_start,bar_end)',available_at='earliest theoretical bar_end, not actual feed arrival',
                prices='Original unadjusted; mixed contracts explicitly flagged; no gap filling',
                source_schema_hashes={k:digest(Path(cache['csv'])) if k=='ohlcv-1m' else digest(home/k/'candles.csv') for k in frames}))
        write_csv(pd.DataFrame(inventory),output/'inventory.csv')
        dump(output/'audit.json',dict(native=audits,cross_schema=cross,inventory=inventory,
            quality_scope='Provider flags dataset-level, not MGC-specific confirmation',
            boundary_rules='See docs/MTF_DATA_PLAN.md; New York DST-aware calendar session boundaries',
            native_minute_reused=cache))
        print(pd.DataFrame(inventory)[['timeframe','rows','mixed_contract_bars','partial_periods','uncertain_coverage_bars']].to_string(index=False))
        print(f'Inventory and audit: {output}')
    except Exception as exc:
        # SDK errors can contain sensitive request material; only disclose safe class.
        if isinstance(exc,ValueError):
            message=str(exc)
            key=os.environ.get('DATABENTO_API_KEY')
            if key: message=message.replace(key,'[REDACTED]')
            parser.exit(1,f'Error: {message}\n')
        parser.exit(1,f'Preparation failed ({type(exc).__name__}). Existing raw downloads retained; do not delete cache or repeat paid requests blindly.\n')


if __name__=='__main__':
    main()
