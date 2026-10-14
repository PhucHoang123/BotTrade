"""Metadata-only historical availability and usage estimate."""
import argparse
import math
import os
from datetime import datetime, timezone

PARAMS=dict(dataset='GLBX.MDP3',schema='ohlcv-1m',symbols=['MGC.v.0'],stype_in='continuous',
            start='2021-10-14T00:00:00+00:00',end='2026-10-14T00:00:00+00:00')


def utc(value):
    stamp=datetime.fromisoformat(value.replace('Z','+00:00'))
    return stamp.replace(tzinfo=timezone.utc) if stamp.tzinfo is None else stamp.astimezone(timezone.utc)


def estimate(client,start='2021-10-14',end='2026-10-14'):
    begin,finish=utc(start),utc(end)
    if begin>=finish:
        raise ValueError('End must be after start')
    coverage=client.metadata.get_dataset_range(dataset=PARAMS['dataset'])
    schema=coverage['schema']['ohlcv-1m']
    if begin<utc(schema['start']) or finish>utc(schema['end']):
        raise ValueError('Requested dates fall outside available one-minute dataset coverage')
    request=dict(PARAMS,start=begin.isoformat(),end=finish.isoformat())
    cost=float(client.metadata.get_cost(**request))
    if not math.isfinite(cost) or cost<0:
        raise ValueError('Provider returned an invalid cost estimate')
    return dict(request=request,coverage=coverage,estimated_cost_usd=cost,downloaded=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--start',default='2021-10-14')
    p.add_argument('--end',default='2026-10-14')
    args=p.parse_args()
    if not os.environ.get('DATABENTO_API_KEY'):
        p.error('Set DATABENTO_API_KEY privately in this terminal')
    import databento as db
    try:
        result=estimate(db.Historical(),args.start,args.end)
    except Exception as exc:
        p.exit(1,f'Estimate failed ({type(exc).__name__}); no candle download attempted.\n')
    print(f"Estimated usage before credits: ${result['estimated_cost_usd']:.6f}")
    print('Estimate only; no candle data requested.')


if __name__=='__main__':
    main()
