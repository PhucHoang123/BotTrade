"""Synthetic completed-bar and ICT setup regressions; no data/API calls."""
import hashlib
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from mtf_ict import Bar, BarSeries, MtfIctSetup, epoch, iso, verify_execution_source

BASE = epoch('2026-10-05T06:00:00Z')
CONTRACT = 'MGCZ6'


def bar(start, end, o=100, h=103, l=98, c=102, available=None):
    return Bar(BASE+start*60, BASE+end*60,
               BASE+(end if available is None else available)*60,
               o, h, l, c, CONTRACT)


def minute(start, h=102, l=100.8, c=101.5):
    return dict(timestamp=iso(BASE+start*60), open=c, high=h, low=l,
                close=c, instrument_id=CONTRACT)


def context():
    bars = {
        'daily': [bar(-1800, -360, h=104, l=96)],
        '4h': [bar(-360, -120, h=104, l=96)],
        '1h': [bar(-60, 0, h=103, l=99, c=100)],
        '15m': [bar(-30, -15, h=101, l=99.5, c=100),
                bar(-15, 0, h=101.5, l=99.4, c=100)],
        '5m': [bar(-5, 0, h=100, l=99.3, c=99.5),
               bar(0, 5, h=100.5, l=98.8, c=99.4),
               bar(5, 10, o=101, h=103, l=101, c=102.5)],
    }
    return {key: BarSeries(values) for key, values in bars.items()}


def setup_with_gap():
    setup = MtfIctSetup(context())
    setup.on_close(minute(4, h=100.2, l=99.1, c=99.4))
    setup.on_close(minute(9, h=103, l=101, c=102.5))
    return setup


class MtfTests(unittest.TestCase):
    def test_available_at_prevents_future_or_delayed_context(self):
        older, delayed = bar(-10, -5), bar(-5, 0, available=2)
        series = BarSeries([older, delayed])
        self.assertIsNone(series.latest(BASE-301, CONTRACT, 600))
        self.assertEqual(series.latest(BASE, CONTRACT, 600), older)
        self.assertEqual(series.latest(BASE+120, CONTRACT, 600), delayed)
        full = context()
        full = {key: BarSeries(list(values.bars)+[bar(120, 1440, h=999, l=1, c=500)])
                for key, values in full.items()}
        setup = MtfIctSetup(full)
        setup.on_close(minute(4, h=100.2, l=99.1, c=99.4))
        setup.on_close(minute(9, h=103, l=101, c=102.5))
        self.assertEqual(setup.on_close(minute(10)), setup_with_gap().on_close(minute(10)))

    def test_latest_never_falls_back_behind_invalid_or_wrong_contract(self):
        older, latest = bar(-10, -5), bar(-5, 0)
        for changed in (replace(latest, valid=False), replace(latest, contract='MGCG7')):
            self.assertIsNone(BarSeries([older, changed]).latest(BASE, CONTRACT, 600))
        self.assertIsNone(BarSeries([older]).latest(BASE, CONTRACT, 299))

    def test_contiguous_five_and_fifteen_minute_histories_required(self):
        for duration, count in ((5, 3), (15, 2)):
            good = [bar(-duration*i, -duration*(i-1)) for i in range(count, 0, -1)]
            self.assertEqual(BarSeries(good).preceding(BASE, CONTRACT, count, duration*60, 0), tuple(good))
            variants = [good[:-1], [replace(good[0], valid=False)]+good[1:],
                        [replace(good[0], contract='OTHER')]+good[1:],
                        [replace(good[0], start=good[0].start-60)]+good[1:],
                        [replace(good[0], start=good[0].start-60, end=good[0].end-60)]+good[1:]]
            for changed in variants:
                self.assertIsNone(BarSeries(changed).preceding(BASE, CONTRACT, count, duration*60, 0))

    def test_long_short_sequences_and_frozen_references(self):
        for side in (1, -1):
            series = context()
            if side < 0:
                series = {key: BarSeries([replace(b, open=200-b.open, high=200-b.low,
                                                   low=200-b.high, close=200-b.close)
                                           for b in values.bars]) for key, values in series.items()}
            setup = MtfIctSetup(series)
            rows = [minute(4, h=100.2, l=99.1, c=99.4),
                    minute(9, h=103, l=101, c=102.5), minute(10)]
            if side < 0:
                rows = [dict(row, open=200-row['open'], high=200-row['low'],
                             low=200-row['high'], close=200-row['close']) for row in rows]
            self.assertIsNone(setup.on_close(rows[0]))
            self.assertIsNone(setup.on_close(rows[1]))
            signal = setup.on_close(rows[2])
            self.assertEqual(signal['side'], side)
            self.assertAlmostEqual(signal['stop'], 98.7 if side > 0 else 101.3)
            self.assertAlmostEqual(signal['liquidity_reference'], 99 if side > 0 else 101)
            self.assertAlmostEqual(signal['structure_reference'], 101.5 if side > 0 else 98.5)
            self.assertEqual(signal['context_available_at']['1h'], iso(BASE))
            self.assertEqual(signal['context_available_at']['15m'], iso(BASE))
            self.assertEqual(signal['context_available_at']['5m'], iso(BASE+600))
            self.assertEqual(signal['signal_time'], iso(BASE+660))

    def test_formation_minute_cannot_confirm_and_sweep_extreme_invalidates(self):
        setup = MtfIctSetup(context())
        setup.on_close(minute(4, h=100.2, l=99.1, c=99.4))
        self.assertIsNone(setup.on_close(minute(9, h=103, l=101, c=102.5)))
        self.assertIsNotNone(setup.gap)
        self.assertIsNone(setup.on_close(minute(9)))
        self.assertEqual(setup.stats.get('signals', 0), 0)
        self.assertIsNotNone(setup.on_close(minute(10)))
        setup = setup_with_gap()
        self.assertIsNone(setup.on_close(minute(10, l=98.8)))
        self.assertIsNone(setup.sweep)

    def test_disable_window_contract_expiry_and_bias_changes_reset(self):
        for mode in ('disabled', 'window', 'contract', 'expired', 'bias'):
            setup = setup_with_gap()
            row = minute(10)
            if mode == 'window': row = minute(300)
            if mode == 'contract': row['instrument_id'] = 'MGCG7'
            if mode == 'expired': row = minute(65)
            if mode == 'bias':
                setup.series['4h'] = BarSeries([bar(-240, 0, available=11, h=104, l=96, c=98)])
            self.assertIsNone(setup.on_close(row, enabled=mode != 'disabled'))
            self.assertIsNone(setup.sweep, mode)
            self.assertIsNone(setup.gap, mode)

    def test_execution_source_hash_match_and_mismatch(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'minute.csv'
            path.write_bytes(b'timestamp,open,high,low,close\n')
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            provenance = {'5m': {'source_schema_hashes': {'ohlcv-1m': digest}}}
            self.assertEqual(verify_execution_source(path, provenance)['sha256'], digest)
            provenance['15m'] = {'source_schema_hashes': {'ohlcv-1m': '0'*64}}
            with self.assertRaisesRegex(ValueError, 'differs from 15m'):
                verify_execution_source(path, provenance)


if __name__ == '__main__':
    unittest.main()
