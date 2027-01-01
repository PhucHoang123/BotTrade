"""Separately declared historical evaluation-account stress experiments."""
from __future__ import annotations
from collections import Counter
from copy import copy, deepcopy
from dataclasses import dataclass, asdict
import math
import numpy as np
import pandas as pd
from position_risk import RiskPolicy


@dataclass(frozen=True)
class EvaluationStressRiskPolicy(RiskPolicy):
    """Allow failure at the unchanged hard floor, rather than reserve a buffer.

    Planned stop risk is equity/daily-room limited and can exceed remaining
    account allowance. The existing engine still liquidates at its hard floor.
    This is a research-only stress profile, never the project default.
    """
    equity_fraction: float = .01
    allowance_fraction: float = 1.
    daily_loss: float = 300.
    account_buffer: float = 0.
    max_contracts: int = 5

    def __post_init__(self):
        if not math.isfinite(self.equity_fraction) or not 0 < self.equity_fraction <= 1:
            raise ValueError('Equity fraction must be finite and in (0,1]')
        if not math.isfinite(self.daily_loss) or self.daily_loss <= 0:
            raise ValueError('Daily limit must be positive and finite')
        if self.account_buffer != 0 or self.allowance_fraction != 1:
            raise ValueError('Stress profile explicitly disables the reserved buffer and allowance cap')
        if type(self.max_contracts) is not int or not 1 <= self.max_contracts <= 20:
            raise ValueError('Whole-contract cap must remain in1..20')

    def fractions(self, threshold):
        return self.equity_fraction, None

    def size(self, equity, threshold, session_start, stop_distance, commission, slippage):
        daily_room = equity-(session_start-self.daily_loss_limit(session_start, threshold))
        budget = max(0., min(equity*self.equity_fraction, daily_room)) if equity > threshold else 0.
        unit = stop_distance*10+slippage*10+2*commission
        quantity = min(self.max_contracts, math.floor((budget+1e-9)/unit)) if unit > 0 else 0
        return quantity, budget, unit

    def settings(self):
        return dict(asdict(self), profile='evaluation_stress', allowance_fraction=None,
                    allowance_sizing_cap=False, planned_stop_may_exceed_remaining_allowance=True,
                    activation='1% equity and remaining $300 daily room from first entry; no account buffer; hard floor unchanged')


@dataclass(frozen=True)
class BankedProfitScalingRiskPolicy(EvaluationStressRiskPolicy):
    """Scale only from realized profit carried into a later session.

    The tier is frozen from session-start cash, so unrealized or same-session
    gains cannot activate a higher tier. Within a tier, sizing still uses current
    closed cash and remaining daily room. Falling below a tier de-scales the next
    session. A tiered allowance cap keeps planned risk tied to hard-floor room.
    """
    starting_equity: float = 25000.

    def __post_init__(self):
        super().__post_init__()
        if (self.equity_fraction, self.allowance_fraction, self.daily_loss,
                self.account_buffer, self.max_contracts) != (.01, 1., 300., 0., 5):
            raise ValueError('Banked-profit base settings are frozen; use the declared tiers')
        if not math.isfinite(self.starting_equity) or self.starting_equity <= 0:
            raise ValueError('Starting equity must be positive and finite')

    def tier(self, session_start):
        gain = session_start-self.starting_equity
        if gain >= 1000:
            return dict(name='gain_1000', minimum_gain=1000., equity_fraction=.02,
                        allowance_fraction=.40, daily_loss=500., max_contracts=8)
        if gain >= 500:
            return dict(name='gain_500', minimum_gain=500., equity_fraction=.015,
                        allowance_fraction=.35, daily_loss=400., max_contracts=7)
        if gain >= 250:
            return dict(name='gain_250', minimum_gain=250., equity_fraction=.0125,
                        allowance_fraction=.30, daily_loss=350., max_contracts=6)
        return dict(name='base', minimum_gain=0., equity_fraction=.01,
                    allowance_fraction=None, daily_loss=300., max_contracts=5)

    def daily_loss_limit(self, session_start, threshold):
        return self.tier(session_start)['daily_loss']

    def size(self, equity, threshold, session_start, stop_distance, commission, slippage):
        tier = self.tier(session_start)
        allowance = equity-threshold
        daily_room = equity-(session_start-tier['daily_loss'])
        limits = [equity*tier['equity_fraction'], daily_room]
        if tier['allowance_fraction'] is not None:
            limits.append(allowance*tier['allowance_fraction'])
        budget = max(0., min(limits)) if equity > threshold else 0.
        unit = stop_distance*10+slippage*10+2*commission
        quantity = min(tier['max_contracts'], math.floor((budget+1e-9)/unit)) if unit > 0 else 0
        return quantity, budget, unit

    def entry_metadata(self, equity, threshold, session_start):
        tier = self.tier(session_start)
        return dict(risk_phase='banked_profit_'+tier['name'],
                    loss_threshold_at_entry=threshold,
                    equity_at_entry=equity,
                    session_start_cash_at_entry=session_start,
                    remaining_allowance_at_entry=equity-threshold,
                    equity_fraction_at_entry=tier['equity_fraction'],
                    allowance_fraction_at_entry=tier['allowance_fraction'],
                    daily_loss_limit_at_entry=tier['daily_loss'],
                    max_contracts_at_entry=tier['max_contracts'],
                    banked_profit_at_session_start=session_start-self.starting_equity)

    def settings(self):
        return dict(asdict(self), profile='banked_profit_scale',
                    allowance_fraction=None, allowance_sizing_cap='gain tiers only',
                    tier_basis='realized session-start cash minus $25,000; same-session gains cannot activate a higher tier',
                    de_scales=True, account_buffer=0., hard_floor_unchanged=True,
                    tiers=[self.tier(self.starting_equity), self.tier(self.starting_equity+250),
                           self.tier(self.starting_equity+500), self.tier(self.starting_equity+1000)])


def account_windows(coverage, year, count=100, sessions=60):
    """Distinct evenly spaced starts with equal eligible-session follow-up.

    Windows never cross a civil year. They overlap and are not independent
    statistical trials. Coverage is the existing retrospective qualification.
    """
    eligible = coverage.loc[coverage.eligible & coverage.date.astype(str).str.startswith(str(year))].copy()
    eligible = eligible.sort_values('date')
    dates = eligible.date.astype(str).tolist()
    possible = len(dates)-sessions+1
    if count < 1 or sessions < 1 or possible < count:
        raise ValueError('Not enough distinct starts for the requested equal-length follow-up')
    indices = np.rint(np.linspace(0, possible-1, count)).astype(int)
    if len(set(indices)) != count:
        raise ValueError('Historical start selection produced duplicate starts')
    rows = []
    for account, begin in enumerate(indices, 1):
        window_dates = dates[begin:begin+sessions]
        left = pd.Timestamp(window_dates[0]).tz_localize('America/New_York').tz_convert('UTC')
        right = (pd.Timestamp(window_dates[-1])+pd.Timedelta(hours=17)).tz_localize('America/New_York').tz_convert('UTC')
        rows.append(dict(account=account, year=year, first_morning=window_dates[0],
                         last_morning=window_dates[-1], start=left, end=right,
                         eligible_dates=set(window_dates), planned_sessions=sessions))
    return rows


def account_candidate(original, window, loosen=False):
    """Isolate intents/config/cache; full indicator warmup and stream arrays stay shared."""
    result = {key: value for key, value in original.items() if key != '_execution_cache'}
    result['config'] = deepcopy(original['config'])
    result['signals'] = original['signals'].loc[(original['signals'].index >= window['start']) &
                                               (original['signals'].index < window['end'])].copy()
    if loosen:
        result['config'].update(max_entries_per_ny_session=1_000_000,
                                max_filled_entries_per_session=1_000_000, one_per_direction=False,
                                version='evaluation-repeat-v1')
        result['config']['parameters']['frequency_experiment'] = 'No extra daily filled-entry cap; consume only each distinct event'
    return result


def shared_stream_factory(candidate):
    """Share immutable R14 source arrays, but never share armed/account state."""
    if 'signal_stream_factory' not in candidate:
        return candidate
    original = candidate['signal_stream_factory']()
    def factory():
        stream = copy(original)
        stream.arm, stream.last_step = None, None
        stream.audits, stream.diagnostics = [], Counter()
        return stream
    result = dict(candidate)
    result['signal_stream_factory'] = factory
    return result


def outcome(result):
    if result['status'] == 'failed_data':
        return 'invalid_data'
    if result['breach']:
        return 'blown'
    if result['permanently_disabled']:
        return 'floor_halt'  # May stop a few ticks above hard floor; do not relabel as breach.
    if result.get('target_reached'):
        return 'target_reached'
    if not result['trades']:
        return 'unfinished_no_trades'
    return 'unfinished'
