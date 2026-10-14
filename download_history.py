"""Download approved MGC continuous history, preserving IDs and raw DBN."""
import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from estimate_history import PARAMS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--download',action='store_true',help='Authorize data usage, up to the estimate cap')
    p.add_argument('--max-cost',type=float,default=7.0)
    args=p.parse_args()
    if not math.isfinite(args.max_cost) or not 0 <= args.max_cost <= 7:
        p.error('max-cost must be between 0 and the approved $7 cap')
    if not os.environ.get('DATABENTO_API_KEY'):
        p.error('Set DATABENTO_API_KEY privately in this terminal')
    import databento as db
    import pandas as pd
    folder=Path(__file__).parent/'data'/'databento'/'MGC_v_0_20211014_20261014'
    raw=folder/'history.dbn'
    output=folder/'candles.csv'
    manifest=folder/'manifest.json'
    marker=folder/'download_complete.json'
    try:
        if output.exists():
            p.error(f'CSV already exists: {output}. No repeated request made.')
        if raw.exists() and not marker.exists():
            p.error('An incomplete raw download exists. Do not retry blindly; inspect it before requesting more paid data.')
        client=db.Historical()
        if raw.exists():
            print('Reusing completed local DBN. No data request.')
            info=json.loads(marker.read_text(encoding='utf-8'))
            cost=info['estimated_cost_usd']
            store=db.DBNStore.from_file(raw)
        else:
            cost=float(client.metadata.get_cost(**PARAMS))
            print(f'Estimated usage before credits: ${cost:.6f}')
            if not math.isfinite(cost) or cost < 0 or cost > args.max_cost:
                p.error('Estimate invalid or above cap. No candle request made.')
            if not args.download:
                print('Estimate only. Add --download to request data.')
                return
            folder.mkdir(parents=True,exist_ok=True)
            print('Downloading five years of one-minute candles; this may take several minutes.',flush=True)
            store=client.timeseries.get_range(**PARAMS,path=raw)
            marker.write_text(json.dumps(dict(request=PARAMS,estimated_cost_usd=cost,
                completed_at=datetime.now(timezone.utc).isoformat()),indent=2),encoding='utf-8')
        frame=store.to_df(price_type='float',pretty_ts=True,tz='UTC',map_symbols=True).reset_index()
        required=['ts_event','open','high','low','close','volume','instrument_id']
        if frame.empty or not set(required).issubset(frame.columns):
            raise ValueError('Empty or unexpected data; raw file retained')
        frame=frame.sort_values('ts_event')
        if frame.ts_event.duplicated().any():
            raise ValueError('Duplicate timestamps; raw file retained for inspection')
        for field in ['open','high','low','close','volume']:
            if not frame[field].map(math.isfinite).all():
                raise ValueError(f'Nonfinite {field}')
        if not ((frame[['open','high','low','close']]>0).all(axis=1) &
                (frame.low<=frame[['open','close']].min(axis=1)) &
                (frame.high>=frame[['open','close']].max(axis=1)) & (frame.volume>=0)).all():
            raise ValueError('Invalid OHLCV data; raw file retained')
        delta=frame.ts_event.diff().dt.total_seconds()
        gaps=frame.loc[delta>60,['ts_event']].copy()
        gaps['gap_seconds']=delta[delta>60]
        gaps['previous_timestamp']=frame.ts_event.shift()[delta>60]
        gaps.to_csv(folder/'gaps.csv',index=False)
        transitions=frame.loc[frame.instrument_id.ne(frame.instrument_id.shift()),['ts_event','instrument_id']].copy()
        transitions['previous_instrument_id']=frame.instrument_id.shift()[transitions.index]
        transitions.to_csv(folder/'contract_transitions.csv',index=False)
        daily=frame.groupby(frame.ts_event.dt.strftime('%Y-%m-%d')).size()
        daily.rename('bars').to_csv(folder/'daily_counts.csv',index_label='utc_date')
        keep=required+(['symbol'] if 'symbol' in frame.columns else [])
        clean=frame[keep].rename(columns={'ts_event':'timestamp'})
        clean['timestamp']=clean.timestamp.map(lambda x:x.isoformat())
        temporary=folder/'candles.csv.partial'
        clean.to_csv(temporary,index=False)
        temporary.replace(output)
        audit=dict(provider='Databento',request=PARAMS,estimated_cost_usd=cost,
            rows=len(frame),first_timestamp=clean.timestamp.iloc[0],last_timestamp=clean.timestamp.iloc[-1],
            instrument_count=int(frame.instrument_id.nunique()),contract_transitions=max(len(transitions)-1,0),
            gaps_over_one_minute=len(gaps),timezone='UTC',timestamp_meaning='bar open',
            prices='Original unadjusted prices; do not carry trades or indicators blindly across contract changes',
            completeness='Gaps listed, not classified: closures and no-trade minutes are not necessarily missing data. Full exchange-calendar audit still required.',
            note='Estimate cap checks provider quote; not a billing guarantee. Account credits are applied by provider.')
        manifest.write_text(json.dumps(audit,indent=2),encoding='utf-8')
        print(f'Saved {len(frame):,} candles: {output}')
        print(f"Range: {audit['first_timestamp']} to {audit['last_timestamp']}")
        print(f"Instruments: {audit['instrument_count']}; contract changes: {audit['contract_transitions']}; gaps >1 minute: {len(gaps)}")
        print('Audit files: manifest.json, gaps.csv, daily_counts.csv, contract_transitions.csv')
    except Exception as exc:
        # Avoid exposing credentials through SDK error messages.
        if isinstance(exc,ValueError):
            message=str(exc).replace(os.environ['DATABENTO_API_KEY'],'[REDACTED]')
            sys.exit(message)
        sys.exit(f'Failed ({type(exc).__name__}); raw files retained. Do not repeat a paid request without checking the files.')


if __name__=='__main__':
    main()
