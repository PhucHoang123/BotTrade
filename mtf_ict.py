"""Completed-bar multi-timeframe ICT proxy; no data downloads or broker calls."""
import bisect
import csv
import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from ict_backtest import trading_window, local_time, tick


@dataclass(frozen=True)
class Bar:
    start: int
    end: int
    available: int
    open: float
    high: float
    low: float
    close: float
    contract: str
    valid: bool = True


def epoch(text):
    stamp=datetime.fromisoformat(str(text).replace('Z','+00:00'))
    if stamp.tzinfo is None:
        raise ValueError('Context timestamps must be timezone-aware')
    return int(stamp.timestamp())


def iso(seconds):
    return datetime.fromtimestamp(seconds,timezone.utc).isoformat()


def flag(value):
    if value not in ('True','False'):
        raise ValueError('Expected explicit True/False context quality flag')
    return value=='True'


class BarSeries:
    def __init__(self,bars):
        self.bars=tuple(bars)
        self.times=tuple(b.available for b in bars)
        if any(a>=b for a,b in zip(self.times,self.times[1:])):
            raise ValueError('Context availability must be strictly increasing')
        if any(b.start>=b.end or b.available<b.end for b in bars):
            raise ValueError('Invalid bar bounds or availability before completion')

    def latest(self,decision,contract,max_age):
        index=bisect.bisect_right(self.times,decision)-1
        if index<0:return None
        bar=self.bars[index]
        # Never search back to hide invalid/stale/wrong-contract context.
        if not bar.valid or bar.contract!=str(contract) or decision-bar.end>max_age:
            return None
        return bar

    def preceding(self,decision,contract,count,seconds,max_age):
        index=bisect.bisect_right(self.times,decision)
        bars=self.bars[max(0,index-count):index]
        if len(bars)!=count:return None
        if any(not b.valid or b.contract!=str(contract) or b.end-b.start!=seconds for b in bars):return None
        if decision-bars[-1].end>max_age:return None
        if any(a.end!=b.start for a,b in zip(bars,bars[1:])):return None
        return bars


def load_context(folder):
    series={}
    provenance={}
    files={'daily':'daily_utc_native','4h':'4h','1h':'1h','15m':'15m','5m':'5m'}
    for name,filename in files.items():
        path=Path(folder)/(filename+'.csv')
        manifest_path=Path(folder)/(filename+'.manifest.json')
        import json
        manifest=json.loads(manifest_path.read_text(encoding='utf-8-sig'))
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if digest!=manifest['sha256']:raise ValueError('Context file hash mismatch: '+filename)
        bars=[]
        with path.open(newline='',encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                valid=not (flag(row['multiple_contracts']) or flag(row['partial_period']) or flag(row['provider_quality_flagged']))
                # Native hour/day rows have native-level coverage only. Other
                # context rejects unobserved underlying slots conservatively.
                if name in ('5m','15m','4h'):
                    valid=valid and not flag(row['coverage_uncertain'])
                bars.append(Bar(epoch(row['bar_start']),epoch(row['bar_end']),epoch(row['available_at']),
                                *(float(row[k]) for k in ('open','high','low','close')),
                                row['instrument_ids'],valid))
        series[name]=BarSeries(bars)
        provenance[name]=dict(file=str(path.resolve()),sha256=digest,rows=len(bars),valid_rows=sum(b.valid for b in bars),source_schema_hashes=manifest['source_schema_hashes'])
    return series,provenance


class MtfIctSetup:
    def __init__(self,series,stats=None):
        self.series=series
        self.stats=stats if stats is not None else {}
        self.last_five_end=None
        self.current_window=None
        self.current_contract=None
        self.reset()

    def count(self,key):
        self.stats[key]=self.stats.get(key,0)+1

    def reset(self):
        self.sweep=None
        self.gap=None
        self.formation_time=None

    def bias(self,decision,contract):
        day=self.series['daily'].latest(decision,contract,4*86400)
        four=self.series['4h'].latest(decision,contract,8*3600)
        if day is None or four is None:return None
        direction=1 if day.close>day.open else (-1 if day.close<day.open else 0)
        four_direction=1 if four.close>(four.high+four.low)/2 else (-1 if four.close<(four.high+four.low)/2 else 0)
        if not direction or direction!=four_direction:return None
        return direction,day,four

    def on_close(self,candle,enabled=True):
        # timestamp is bar OPEN; its close becomes observable one minute later.
        decision=epoch(candle['timestamp'])+60
        contract=str(candle.get('instrument_id',''))
        window=trading_window(local_time(candle['timestamp']))
        if window!=self.current_window or contract!=self.current_contract:
            self.reset()
            self.current_window=window
            self.current_contract=contract
        five=self.series['5m'].latest(decision,contract,5*60)
        new_five=five is not None and five.end!=self.last_five_end
        if five is not None:self.last_five_end=five.end
        if not enabled or window is None:
            self.reset()
            return None
        context=self.bias(decision,contract)
        if context is None:
            self.count('minutes_without_bias')
            self.reset()
            return None
        direction,day,four=context
        h,l,c=(float(candle[k]) for k in ('high','low','close'))
        if self.sweep is not None:
            invalid=(l<=self.sweep['extreme'] if self.sweep['side']==1 else h>=self.sweep['extreme'])
            if invalid or direction!=self.sweep['side'] or decision-self.sweep['time']>60*60:
                self.count('invalidated_or_expired')
                self.reset()
        if self.sweep is None:
            if not new_five or trading_window(local_time(iso(five.start)))!=window:return None
            # Frozen liquidity/structure must exist before the sweep candle opens.
            hour=self.series['1h'].latest(five.start,contract,2*3600)
            structure=self.series['15m'].preceding(five.start,contract,2,15*60,30*60)
            frozen_bias=self.bias(five.start,contract)
            if hour is None or structure is None or frozen_bias is None or frozen_bias[0]!=direction:return None
            bull=five.low<hour.low and five.close>hour.low
            bear=five.high>hour.high and five.close<hour.high
            if bull==bear or (direction==1 and not bull) or (direction==-1 and not bear):return None
            self.sweep=dict(side=direction,extreme=five.low if direction==1 else five.high,time=five.end,
                            structure=max(b.high for b in structure) if direction==1 else min(b.low for b in structure),
                            liquidity=hour.low if direction==1 else hour.high,
                            context_available_at={'daily':iso(frozen_bias[1].available),'4h':iso(frozen_bias[2].available),
                                                  '1h':iso(hour.available),'15m':iso(structure[-1].available)},
                            context_bar_starts={'daily':iso(frozen_bias[1].start),'4h':iso(frozen_bias[2].start),
                                                '1h':iso(hour.start),'15m':iso(structure[-1].start)})
            self.count('sweeps')
            return None
        side=self.sweep['side']
        if self.gap is None:
            if not new_five or five.end<=self.sweep['time']:return None
            shifted=five.close>self.sweep['structure'] if side==1 else five.close<self.sweep['structure']
            triplet=self.series['5m'].preceding(five.end,contract,3,5*60,0)
            if not shifted or triplet is None:return None
            first=triplet[0]
            gap=(first.high,five.low) if side==1 else (five.high,first.low)
            if gap[1]-gap[0]<.1-1e-8:return None
            self.gap=gap
            self.formation_time=decision
            self.sweep['context_available_at']['5m']=iso(five.available)
            self.sweep['context_bar_starts']['5m']=iso(five.start)
            self.count('formed_gaps')
            return None
        # The 1m confirmation bar must START after or at FVG completion. Its
        # entire high/low then belongs to a period after the setup was known.
        if decision-60<self.formation_time:return None
        touched=l<=self.gap[1] and h>=self.gap[0]
        reclaimed=c>self.gap[1] if side==1 else c<self.gap[0]
        if not (touched and reclaimed):return None
        signal=dict(side=side,stop=tick(self.sweep['extreme']-side*.1,up=side<0),signal_time=iso(decision),
                    context_available_at=dict(self.sweep['context_available_at']),
                    context_bar_starts=dict(self.sweep['context_bar_starts']),
                    liquidity_reference=self.sweep['liquidity'],structure_reference=self.sweep['structure'],sweep_time=iso(self.sweep['time']))
        self.count('signals')
        self.reset()
        return signal


def verify_execution_source(path,provenance):
    digest=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            digest.update(block)
    actual=digest.hexdigest()
    for name,item in provenance.items():
        if item['source_schema_hashes']['ohlcv-1m']!=actual:
            raise ValueError('Execution minute source differs from '+name+' context provenance')
    return dict(file=str(Path(path).resolve()),sha256=actual)
