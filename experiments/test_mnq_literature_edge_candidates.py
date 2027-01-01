from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from experiments.mnq_literature_edge_candidates import (
    MOMENTUM_DIAGNOSTIC_VARIANT,
    MOMENTUM_PRIMARY_VARIANT,
    STANDARD_COLUMNS,
    build_candidates,
    build_cash_intraday_momentum,
    build_vwap_liquidity_reversal,
)
from experiments.scalp_opportunity_study import label_opportunities


def _frame(index: pd.DatetimeIndex, price: float = 100.0) -> pd.DataFrame:
    return pd.DataFrame({
        "open": price,
        "high": price + 0.5,
        "low": price - 0.5,
        "close": price,
        "volume": 10,
        "instrument_id": 7,
        "eligible": True,
    }, index=index)


def _vwap_day(excursions: list[tuple[int, int]] | None = None) -> pd.DataFrame:
    index = pd.date_range("2026-01-05T14:30:00Z", periods=180, freq="min")
    frame = _frame(index)
    for i, stamp in enumerate(index):
        close = 100.4 if i % 2 == 0 else 99.6
        frame.loc[stamp, ["open", "high", "low", "close"]] = [
            close, close + 0.4, close - 0.4, close
        ]
    for arm, side in excursions or [(40, 1)]:
        if side == 1:
            frame.loc[index[arm], ["open", "high", "low", "close"]] = [
                99.0, 99.1, 97.5, 98.0
            ]
            frame.loc[index[arm + 1], ["open", "high", "low", "close"]] = [
                99.2, 100.4, 99.0, 100.2
            ]
        else:
            frame.loc[index[arm], ["open", "high", "low", "close"]] = [
                101.0, 102.5, 100.9, 102.0
            ]
            frame.loc[index[arm + 1], ["open", "high", "low", "close"]] = [
                100.8, 101.0, 99.6, 99.8
            ]
    return frame


def _momentum_days(current_close: float = 102.0, current_open: float = 103.0) -> pd.DataFrame:
    prior_index = pd.date_range("2026-01-05T14:30:00Z", periods=390, freq="min")
    opening_index = pd.date_range("2026-01-06T14:30:00Z", periods=30, freq="min")
    final_index = pd.date_range("2026-01-06T20:30:00Z", periods=31, freq="min")
    prior = _frame(prior_index)
    opening = _frame(opening_index, current_open)
    opening.loc[:, ["open", "high", "low", "close"]] = [
        current_open, max(current_open, current_close) + 0.5,
        min(current_open, current_close) - 0.5, current_open,
    ]
    opening.loc[opening.index[-1], "close"] = current_close
    final = _frame(final_index, current_close)
    return pd.concat([prior, opening, final]).sort_index()


class VwapLiquidityReversalTests(unittest.TestCase):
    def test_long_reversal_uses_next_minute_and_structural_stop(self):
        opportunities = build_vwap_liquidity_reversal(_vwap_day())
        self.assertEqual(len(opportunities), 1)
        row = opportunities.iloc[0]
        self.assertEqual(int(row.side), 1)
        self.assertEqual(row.signal_bar_open, pd.Timestamp("2026-01-05T15:11:00Z"))
        self.assertEqual(row.prospective_fill_time, pd.Timestamp("2026-01-05T15:12:00Z"))
        self.assertEqual(row.source_available_at, row.prospective_fill_time)
        self.assertEqual(float(row.stop), 97.25)
        self.assertGreater(float(row.frozen_atr), 0)
        self.assertTrue(set(STANDARD_COLUMNS).issubset(opportunities.columns))

    def test_short_is_mirrored(self):
        opportunities = build_vwap_liquidity_reversal(_vwap_day([(40, -1)]))
        self.assertEqual(len(opportunities), 1)
        row = opportunities.iloc[0]
        self.assertEqual(int(row.side), -1)
        self.assertEqual(float(row.stop), 102.75)

    def test_output_is_accepted_by_shared_labeler(self):
        minute = _vwap_day()
        opportunities = build_vwap_liquidity_reversal(minute)
        outcomes, audit = label_opportunities(
            minute, opportunities, commission=0.50, slippage=0.25
        )
        self.assertEqual(len(outcomes), 16)
        self.assertTrue(bool(audit.eligible.iloc[0]))

    def test_future_prices_do_not_change_existing_signal(self):
        minute = _vwap_day()
        original = build_vwap_liquidity_reversal(minute).iloc[0]
        mutated = minute.copy()
        future = mutated.index >= original.prospective_fill_time
        mutated.loc[future, ["open", "high", "low", "close"]] += 20.0
        changed = build_vwap_liquidity_reversal(mutated)
        same = changed.loc[
            changed.prospective_fill_time.eq(original.prospective_fill_time)
        ].iloc[0]
        for column in (
            "side", "stop", "signal_bar_open", "source_available_at",
            "frozen_atr", "signal_vwap",
        ):
            self.assertEqual(original[column], same[column])

    def test_gap_roll_or_ineligible_prefix_rejects_signal(self):
        base = _vwap_day()
        cases = []
        cases.append(base.drop(base.index[20]))
        rolled = base.copy()
        rolled.loc[rolled.index[20]:, "instrument_id"] = 8
        cases.append(rolled)
        ineligible = base.copy()
        ineligible.loc[ineligible.index[20], "eligible"] = False
        cases.append(ineligible)
        for damaged in cases:
            with self.subTest(kind=len(cases)):
                self.assertTrue(build_vwap_liquidity_reversal(damaged).empty)

    def test_cooldown_and_daily_cap(self):
        minute = _vwap_day([(35, 1), (40, -1), (55, 1), (75, -1), (95, 1)])
        opportunities = build_vwap_liquidity_reversal(minute)
        self.assertEqual(len(opportunities), 3)
        fills = pd.DatetimeIndex(opportunities.prospective_fill_time)
        self.assertTrue((fills.to_series().diff().dropna() >= pd.Timedelta(minutes=15)).all())


class CashIntradayMomentumTests(unittest.TestCase):
    def test_primary_direction_uses_prior_close_not_opening_return(self):
        # Prior close 100 -> 09:59 close 102 is long, while 09:30 open 103 ->
        # 09:59 close 102 is short.  The primary side must remain long.
        opportunities = build_cash_intraday_momentum(_momentum_days(102.0, 103.0))
        self.assertEqual(len(opportunities), 1)
        row = opportunities.iloc[0]
        self.assertEqual(int(row.side), 1)
        self.assertEqual(int(row.literature_side), 1)
        self.assertEqual(int(row.opening_half_hour_side), -1)
        self.assertEqual(row.direction_variant, MOMENTUM_PRIMARY_VARIANT)
        self.assertEqual(row.source_available_at, pd.Timestamp("2026-01-06T15:00:00Z"))
        self.assertEqual(row.prospective_fill_time, pd.Timestamp("2026-01-06T20:30:00Z"))
        self.assertEqual(row.planned_exit_time, pd.Timestamp("2026-01-06T21:00:00Z"))
        self.assertEqual(int(row.hold_minutes), 30)

    def test_short_is_mirrored_and_diagnostic_variant_is_exposed(self):
        opportunities = build_cash_intraday_momentum(_momentum_days(98.0, 97.0))
        row = opportunities.iloc[0]
        self.assertEqual(int(row.side), -1)
        self.assertEqual(int(row.opening_half_hour_side), 1)
        self.assertEqual(MOMENTUM_DIAGNOSTIC_VARIANT, "OPENING_30M")
        self.assertGreater(float(row.stop), 98.0)

    def test_missing_minute_roll_or_ineligible_block_rejects_day(self):
        base = _momentum_days()
        cases = []
        cases.append(base.drop(pd.Timestamp("2026-01-05T16:00:00Z")))
        rolled = base.copy()
        rolled.loc[pd.Timestamp("2026-01-06T20:30:00Z"), "instrument_id"] = 8
        cases.append(rolled)
        ineligible = base.copy()
        ineligible.loc[pd.Timestamp("2026-01-06T14:45:00Z"), "eligible"] = False
        cases.append(ineligible)
        missing_contract = base.copy()
        missing_contract.loc[
            pd.Timestamp("2026-01-06T14:45:00Z"), "instrument_id"
        ] = np.nan
        cases.append(missing_contract)
        for damaged in cases:
            with self.subTest(rows=len(damaged)):
                self.assertTrue(build_cash_intraday_momentum(damaged).empty)

    def test_post_entry_prices_and_missing_rows_cannot_change_signal(self):
        minute = _momentum_days()
        original = build_cash_intraday_momentum(minute).iloc[0]
        mutated = minute.copy()
        final = mutated.index > pd.Timestamp("2026-01-06T20:30:00Z")
        mutated.loc[final, ["open", "high", "low", "close"]] += 100.0
        mutated = mutated.drop(mutated.index[final][::2])
        changed = build_cash_intraday_momentum(mutated).iloc[0]
        for column in (
            "side", "direction", "source_available_at",
            "prior_close_to_opening_close_return", "frozen_atr", "stop",
        ):
            self.assertEqual(original[column], changed[column])

    def test_overnight_only_date_does_not_replace_prior_rth_session(self):
        friday_index = pd.date_range(
            "2026-01-09T14:30:00Z", periods=390, freq="min"
        )
        sunday_overnight = _frame(pd.DatetimeIndex([
            pd.Timestamp("2026-01-12T00:00:00Z")
        ]))
        monday_opening = _frame(pd.date_range(
            "2026-01-12T14:30:00Z", periods=30, freq="min"
        ), 102.0)
        monday_final = _frame(pd.date_range(
            "2026-01-12T20:30:00Z", periods=31, freq="min"
        ), 102.0)
        minute = pd.concat([
            _frame(friday_index), sunday_overnight, monday_opening, monday_final
        ]).sort_index()
        opportunities = build_cash_intraday_momentum(minute)
        self.assertEqual(len(opportunities), 1)
        self.assertEqual(int(opportunities.side.iloc[0]), 1)

    def test_holiday_gap_uses_latest_earlier_complete_rth(self):
        friday_index = pd.date_range(
            "2026-01-16T14:30:00Z", periods=390, freq="min"
        )
        tuesday_opening = _frame(pd.date_range(
            "2026-01-20T14:30:00Z", periods=30, freq="min"
        ), 102.0)
        tuesday_fill = _frame(pd.DatetimeIndex([
            pd.Timestamp("2026-01-20T20:30:00Z")
        ]), 102.0)
        minute = pd.concat([
            _frame(friday_index), tuesday_opening, tuesday_fill
        ]).sort_index()
        opportunities = build_cash_intraday_momentum(minute)
        self.assertEqual(len(opportunities), 1)
        self.assertEqual(int(opportunities.side.iloc[0]), 1)

    def test_damaged_prior_rth_does_not_fall_back_to_older_close(self):
        friday = _frame(pd.date_range(
            "2026-01-23T14:30:00Z", periods=390, freq="min"
        ))
        monday = _frame(pd.date_range(
            "2026-01-26T14:30:00Z", periods=390, freq="min"
        ), 102.0).drop(pd.Timestamp("2026-01-26T18:00:00Z"))
        tuesday_opening = _frame(pd.date_range(
            "2026-01-27T14:30:00Z", periods=30, freq="min"
        ), 103.0)
        tuesday_fill = _frame(pd.DatetimeIndex([
            pd.Timestamp("2026-01-27T20:30:00Z")
        ]), 103.0)
        minute = pd.concat([
            friday, monday, tuesday_opening, tuesday_fill
        ]).sort_index()
        opportunities = build_cash_intraday_momentum(minute)
        tuesday = pd.Timestamp("2026-01-27T20:30:00Z")
        self.assertFalse(opportunities.prospective_fill_time.eq(tuesday).any())

    def test_combined_api_reassigns_unique_ids(self):
        minute = pd.concat([_vwap_day(), _momentum_days()]).sort_index()
        minute = minute.loc[~minute.index.duplicated(keep="last")]
        opportunities, diagnostics = build_candidates(minute)
        self.assertEqual(
            opportunities.opportunity_id.tolist(), list(range(len(opportunities)))
        )
        self.assertEqual(diagnostics["opportunities"], len(opportunities))
        self.assertEqual(
            diagnostics["momentum_primary_variant"], MOMENTUM_PRIMARY_VARIANT
        )


if __name__ == "__main__":
    unittest.main()
