"""Frozen tiered account safeguard for the 2026 five-regime portfolio.

This module only sizes prospective entries.  The execution engine continues to
own the hard loss-floor, daily liquidation, and gap behavior.  Consequently the
policy reduces planned risk near the floor, but cannot guarantee that a gap or
execution failure will not breach it.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from position_risk import FLOOR_LOCK_LEVEL, RiskPolicy


@dataclass(frozen=True)
class TieredPortfolioRiskPolicy(RiskPolicy):
    """Size whole MGC contracts from the active closed-equity cushion tier.

    The ordinary orange/yellow/green tiers use the original conservative risk
    fractions.  The two growth tiers become available only after the engine's
    observed loss floor has locked at $25,100 and closed equity has built the
    specified cushion above that floor.
    """

    equity_fraction: float = .0025
    allowance_fraction: float = .05
    daily_loss: float = 100.
    account_buffer: float = 200.
    max_contracts: int = 5

    locked_equity_fraction: float = .005
    locked_allowance_fraction: float = .10
    lock_threshold: float = FLOOR_LOCK_LEVEL

    red_boundary: float = 400.
    yellow_boundary: float = 600.
    green_boundary: float = 800.
    locked_growth_1_boundary: float = 1500.
    locked_growth_2_boundary: float = 2000.

    orange_cap: float = 20.
    yellow_cap: float = 30.
    green_cap: float = 50.
    locked_growth_1_cap: float = 75.
    locked_growth_2_cap: float = 100.

    def __post_init__(self):
        super().__post_init__()
        for value in (self.locked_equity_fraction, self.locked_allowance_fraction):
            if not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError("Locked risk fractions must be finite and in (0, 1]")
        boundaries = (self.red_boundary, self.yellow_boundary, self.green_boundary,
                      self.locked_growth_1_boundary, self.locked_growth_2_boundary)
        if (not all(math.isfinite(value) for value in boundaries)
                or not 0 < self.red_boundary < self.yellow_boundary < self.green_boundary
                < self.locked_growth_1_boundary < self.locked_growth_2_boundary):
            raise ValueError("Cushion boundaries must be finite, positive, and strictly increasing")
        caps = (self.orange_cap, self.yellow_cap, self.green_cap,
                self.locked_growth_1_cap, self.locked_growth_2_cap)
        if (not all(math.isfinite(value) for value in caps)
                or not 0 < self.orange_cap < self.yellow_cap < self.green_cap
                < self.locked_growth_1_cap < self.locked_growth_2_cap):
            raise ValueError("Tier caps must be finite, positive, and strictly increasing")
        if not math.isfinite(self.lock_threshold) or self.lock_threshold <= 0:
            raise ValueError("Lock threshold must be finite and positive")

    def tier(self, equity, threshold):
        """Return the active tier from current closed equity and active floor."""
        cushion = equity-threshold
        floor_locked = threshold >= self.lock_threshold
        if floor_locked and cushion >= self.locked_growth_2_boundary:
            return self._tier("locked_growth_2", self.locked_growth_2_boundary,
                              self.locked_equity_fraction, self.locked_allowance_fraction,
                              self.locked_growth_2_cap, cushion, floor_locked)
        if floor_locked and cushion >= self.locked_growth_1_boundary:
            return self._tier("locked_growth_1", self.locked_growth_1_boundary,
                              self.locked_equity_fraction, self.locked_allowance_fraction,
                              self.locked_growth_1_cap, cushion, floor_locked)
        if cushion >= self.green_boundary:
            return self._tier("green", self.green_boundary, self.equity_fraction,
                              self.allowance_fraction, self.green_cap, cushion, floor_locked)
        if cushion >= self.yellow_boundary:
            return self._tier("yellow", self.yellow_boundary, self.equity_fraction,
                              self.allowance_fraction, self.yellow_cap, cushion, floor_locked)
        if cushion >= self.red_boundary:
            return self._tier("orange", self.red_boundary, self.equity_fraction,
                              self.allowance_fraction, self.orange_cap, cushion, floor_locked)
        return self._tier("red", 0., 0., 0., 0., cushion, floor_locked)

    @staticmethod
    def _tier(name, minimum_cushion, equity_fraction, allowance_fraction,
              absolute_cap_dollars, cushion, floor_locked):
        return dict(name=name, minimum_cushion=minimum_cushion,
                    equity_fraction=equity_fraction,
                    allowance_fraction=allowance_fraction,
                    absolute_cap_dollars=absolute_cap_dollars,
                    cushion=cushion, floor_locked=floor_locked)

    def size(self, equity, threshold, session_start, stop_distance, commission, slippage):
        active = self.tier(equity, threshold)
        cushion = active["cushion"]
        account_room = cushion-self.account_buffer
        daily_room = equity-(session_start-self.daily_loss_limit(session_start, threshold))
        budget = max(0., min(active["absolute_cap_dollars"],
                             equity*active["equity_fraction"],
                             cushion*active["allowance_fraction"],
                             account_room, daily_room))
        per_contract = stop_distance*10+slippage*10+2*commission
        quantity = (min(self.max_contracts, math.floor((budget+1e-9)/per_contract))
                    if per_contract > 0 else 0)
        return quantity, budget, per_contract

    def entry_metadata(self, equity, threshold, session_start):
        """Record the causal sizing state used for an accepted entry."""
        active = self.tier(equity, threshold)
        return dict(risk_phase="portfolio_"+active["name"],
                    risk_tier=active["name"],
                    loss_threshold_at_entry=threshold,
                    equity_at_entry=equity,
                    session_start_cash_at_entry=session_start,
                    cushion_at_entry=active["cushion"],
                    floor_locked_at_entry=active["floor_locked"],
                    equity_fraction_at_entry=active["equity_fraction"],
                    allowance_fraction_at_entry=active["allowance_fraction"],
                    absolute_cap_dollars_at_entry=active["absolute_cap_dollars"],
                    daily_loss_limit_at_entry=self.daily_loss_limit(session_start, threshold),
                    account_buffer_at_entry=self.account_buffer,
                    max_contracts_at_entry=self.max_contracts)

    def settings(self):
        def declared(name, minimum, maximum, equity_fraction, allowance_fraction, cap,
                     requires_locked_floor=False):
            return dict(name=name, minimum_cushion=minimum, maximum_cushion=maximum,
                        equity_fraction=equity_fraction,
                        allowance_fraction=allowance_fraction,
                        absolute_cap_dollars=cap,
                        requires_locked_floor=requires_locked_floor)

        return dict(super().settings(), profile="tiered_portfolio_2026_regime5",
                    cushion_definition="current closed equity minus active loss floor",
                    lock_threshold=self.lock_threshold,
                    hard_floor_unchanged=True,
                    tiers=[
                        declared("red", None, self.red_boundary, 0., 0., 0.),
                        declared("orange", self.red_boundary, self.yellow_boundary,
                                 self.equity_fraction, self.allowance_fraction, self.orange_cap),
                        declared("yellow", self.yellow_boundary, self.green_boundary,
                                 self.equity_fraction, self.allowance_fraction, self.yellow_cap),
                        declared("green", self.green_boundary, None, self.equity_fraction,
                                 self.allowance_fraction, self.green_cap),
                        declared("locked_growth_1", self.locked_growth_1_boundary,
                                 self.locked_growth_2_boundary, self.locked_equity_fraction,
                                 self.locked_allowance_fraction, self.locked_growth_1_cap, True),
                        declared("locked_growth_2", self.locked_growth_2_boundary, None,
                                 self.locked_equity_fraction, self.locked_allowance_fraction,
                                 self.locked_growth_2_cap, True),
                    ])
