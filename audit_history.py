"""Stream-audit cached MGC candles; optional metadata-only quality lookup."""
import argparse
import csv
import json
import math
import os
from collections import Counter
from datetime import datetime
from pathlib import Path
from ict_backtest import local_time, trading_window


def audit_file(path):
    counts=Counter()
    instruments=set()
    previous=None
    first=last=None
    transitions=gaps=window_gaps=0
    issues=[]
    with path.open(newline='',encoding='utf-8-sig') as f:
        reader=csv.DictReader(f)
        required={'timestamp','open','high','low','close','volume','instrument_id'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError('Required columns missing, including instrument_id')
        for number,row in enumerate(reader,2):
            stamp=datetime.fromisoformat(row['timestamp'].replace('Z','+00:00'))
            if stamp.tzinfo is None or stamp.utcoffset().total_seconds()!=0:
                raise ValueError(f'Expected UTC-aware timestamp at line {number}')
            if stamp.second or stamp.microsecond:
                raise ValueError(f'Non-minute timestamp at line {number}')
            prices=[float(row[k]) for k in ('open','high','low','close')]
            o,h,l,c=prices
            if not all(math.isfinite(p) and p>0 for p in prices) or not l<=min(o,c)<=max(o,c)<=h:
                raise ValueError(f'Invalid OHLC at line {number}')
            volume=float(row['volume'])
            if not math.isfinite(volume) or volume<0 or not volume.is_integer():
                raise ValueError(f'Invalid volume at line {number}')
            contract=int(row['instrument_id'])
            if previous is not None:
                delta=(stamp-previous[0]).total_seconds()
                if delta<=0 or delta%60:
                    raise ValueError(f'Out-of-order, duplicate or off-grid timestamp at line {number}')
                roll=contract!=previous[1]
                transitions+=roll
                if delta>60:
                    gaps+=1
                    start_window=trading_window(local_time(previous[0].isoformat()))
                    end_window=trading_window(local_time(stamp.isoformat()))
                    same_window=start_window is not None and start_window==end_window
                    window_gaps+=same_window
                    if same_window:
                        issues.append(dict(previous=previous[0].isoformat(),timestamp=stamp.isoformat(),gap_minutes=delta/60,window=start_window[1],contract_change=roll))
            counts[stamp.date().isoformat()]+=1
            instruments.add(contract)
            first=first or stamp.isoformat()
            last=stamp.isoformat()
            previous=(stamp,contract)
    return dict(rows=sum(counts.values()),first=first,last=last,instruments=len(instruments),contract_changes=transitions,
                gaps_over_one_minute=gaps,gaps_with_both_endpoints_in_same_trading_window=window_gaps,
                coverage_status='Structural audit only; gaps do not prove missing data. Exchange-calendar and no-trade checks are unresolved.'),issues


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path(__file__).parent/'data/databento/MGC_v_0_20211014_20261014/candles.csv')
    p.add_argument('--fetch-quality',action='store_true',help='Metadata only, no candle download')
    args=p.parse_args()
    summary,issues=audit_file(args.data)
    folder=args.data.parent
    quality_path=folder/'dataset_conditions.json'
    if args.fetch_quality:
        if not os.environ.get('DATABENTO_API_KEY'):
            p.error('Set DATABENTO_API_KEY for the metadata quality lookup')
        import databento as db
        try:
            quality=db.Historical().metadata.get_dataset_condition(dataset='GLBX.MDP3',start_date='2021-10-14',end_date='2026-10-13')
        except Exception as exc:
            p.exit(1,f'Quality metadata request failed ({type(exc).__name__}); no candle download attempted.\n')
        quality_path.write_text(json.dumps(quality,indent=2),encoding='utf-8')
    if quality_path.exists():
        quality=json.loads(quality_path.read_text(encoding='utf-8'))
        flagged=[q for q in quality if q.get('condition')!='available']
        summary['provider_flagged_days']=flagged
        summary['quality_scope']='Dataset-level flags; not proof of MGC-specific corruption. No days silently removed.'
    else:
        summary['provider_quality_status']='Not fetched; run --fetch-quality to obtain full provider flag list'
    (folder/'audit_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    with (folder/'trading_window_gaps.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['previous','timestamp','gap_minutes','window','contract_change'])
        writer.writeheader()
        writer.writerows(issues)
    print(json.dumps(summary,indent=2))
    print('Saved audit_summary.json and trading_window_gaps.csv; no candle API requests.')


if __name__=='__main__':
    main()
