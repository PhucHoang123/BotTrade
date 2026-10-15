"""Metadata-only multi-timeframe purchase plan. Contains no download endpoint."""
import argparse
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

BASE_REQUEST=dict(dataset='GLBX.MDP3', symbols=['MGC.v.0'], stype_in='continuous',
                  start='2021-10-14T00:00:00+00:00', end='2026-10-14T00:00:00+00:00')
SCHEMAS=('ohlcv-1s','ohlcv-1m','ohlcv-1h','ohlcv-1d')


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def utc(value):
    stamp=datetime.fromisoformat(value.replace('Z','+00:00'))
    return stamp.replace(tzinfo=timezone.utc) if stamp.tzinfo is None else stamp.astimezone(timezone.utc)


def matching_request(actual,expected):
    return all(actual.get(k)==expected[k] for k in ('dataset','schema','symbols','stype_in')) and all(
        utc(actual[k])==utc(expected[k]) for k in ('start','end'))


def cached_minute(root):
    folder=root/'data/databento/MGC_v_0_20211014_20261014'
    paths={k:folder/v for k,v in dict(manifest='manifest.json',raw='history.dbn',csv='candles.csv',audit='audit_summary.json').items()}
    if not all(p.is_file() for p in paths.values()):
        raise ValueError('Expected minute cache incomplete. Stop for inspection; do not purchase duplicate minute history.')
    manifest=json.loads(paths['manifest'].read_text(encoding='utf-8-sig'))
    expected=dict(BASE_REQUEST,schema='ohlcv-1m')
    if not matching_request(manifest['request'],expected):
        raise ValueError('Existing minute cache request mismatch; inspect before estimating duplicate purchase')
    audit=json.loads(paths['audit'].read_text(encoding='utf-8-sig'))
    if audit['rows']!=manifest['rows'] or audit['first']!=manifest['first_timestamp'] or audit['last']!=manifest['last_timestamp']:
        raise ValueError('Minute audit and manifest disagree')
    return dict(status='reuse structurally audited cache',rows=audit['rows'],first=audit['first'],last=audit['last'],
                csv=str(paths['csv']),raw=str(paths['raw']),manifest=str(paths['manifest']),
                csv_sha256=digest(paths['csv']),raw_sha256=digest(paths['raw']),
                quality='13 provider dataset-level flagged days; 21,213 >1m gaps; closure/no-trade classification unresolved')


def plan(client,root):
    cache=cached_minute(root)
    coverage=client.metadata.get_dataset_range(dataset=BASE_REQUEST['dataset'])
    rows=[]
    for schema in SCHEMAS:
        request=dict(BASE_REQUEST,schema=schema)
        available=coverage['schema'].get(schema)
        if not available or utc(request['start'])<utc(available['start']) or utc(request['end'])>utc(available['end']):
            raise ValueError(f'{schema} lacks full requested dataset coverage; no downloads attempted')
        if schema=='ohlcv-1m':
            rows.append(dict(schema=schema,request=request,action='REUSE',estimated_new_cost_usd=0.0,cache=cache))
        else:
            cost=float(client.metadata.get_cost(**request))
            if not math.isfinite(cost) or cost<0:
                raise ValueError(f'Invalid estimate for {schema}')
            rows.append(dict(schema=schema,request=request,action='AWAIT AUTHORIZATION',estimated_new_cost_usd=cost))
    return dict(created_at=datetime.now(timezone.utc).isoformat(),native_requests=rows,
                total_estimated_new_cost_usd=sum(r['estimated_new_cost_usd'] for r in rows),
                coverage=coverage,downloaded=False,authorization='Required before billable calls',
                notes=['Estimates before credits, not billing guarantees.','No candle API requests made.',
                       'Known cache is reused; inspect this plan again before download and refuse existing output paths.',
                       'Metadata availability does not certify instrument-level completeness.'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--offline',action='store_true',help='Verify minute cache only; no API key needed')
    args=p.parse_args()
    root=Path(__file__).parent
    if args.offline:
        print(json.dumps(cached_minute(root),indent=2))
        return
    if not os.environ.get('DATABENTO_API_KEY'):
        p.error('Set DATABENTO_API_KEY privately in this terminal')
    import databento as db
    try:
        result=plan(db.Historical(),root)
    except Exception as exc:
        p.exit(1,f'Plan failed ({type(exc).__name__}); no candle requests made.\n')
    folder=root/'outputs'/datetime.now(timezone.utc).strftime('mtf-plan-%Y%m%dT%H%M%S%fZ')
    folder.mkdir(parents=True,exist_ok=False)
    (folder/'plan.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('Schema | Action | Estimated new cost USD (before credits)')
    for row in result['native_requests']:
        print(f"{row['schema']} | {row['action']} | ${row['estimated_new_cost_usd']:.6f}")
    print(f"TOTAL | ${result['total_estimated_new_cost_usd']:.6f}")
    print(f'Plan: {folder / "plan.json"}')
    print('No billable data requested. Review estimates and authorize before downloads.')


if __name__=='__main__':
    main()
