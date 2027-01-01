"""Position sizing from equity and remaining Lucid research loss allowance."""
from dataclasses import dataclass, asdict
import math

FLOOR_LOCK_LEVEL = 25100.


@dataclass(frozen=True)
class RiskPolicy:
    equity_fraction: float = .0025
    allowance_fraction: float = .05
    daily_loss: float = 100.
    account_buffer: float = 200.
    max_contracts: int = 20

    def __post_init__(self):
        for value in (self.equity_fraction,self.allowance_fraction):
            if not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError('Risk fractions must be finite and in (0, 1]')
        if not math.isfinite(self.daily_loss) or self.daily_loss <= 0:
            raise ValueError('Daily loss must be finite and positive')
        if not math.isfinite(self.account_buffer) or not 0 < self.account_buffer < 1000:
            raise ValueError('Account buffer must be between zero and initial $1000 allowance')
        if type(self.max_contracts) is not int or not 1 <= self.max_contracts <= 20:
            raise ValueError('Contract cap must be an integer from 1 to 20')

    def settings(self):
        return asdict(self)

    def fractions(self, threshold):
        return self.equity_fraction, self.allowance_fraction

    def daily_loss_limit(self, session_start, threshold):
        """Return the fixed net-loss limit for the current session."""
        return self.daily_loss

    def size(self, equity, threshold, session_start, stop_distance, commission, slippage):
        equity_fraction, allowance_fraction = self.fractions(threshold)
        allowance=equity-threshold
        account_room=allowance-self.account_buffer
        daily_room=equity-(session_start-self.daily_loss_limit(session_start, threshold))
        budget=max(0.,min(equity*equity_fraction,allowance*allowance_fraction,
                          account_room,daily_room))
        per_contract=stop_distance*10 + slippage*10 + 2*commission
        quantity=min(self.max_contracts,math.floor((budget+1e-9)/per_contract)) if per_contract>0 else 0
        return quantity,budget,per_contract


@dataclass(frozen=True)
class HigherStartRiskPolicy(RiskPolicy):
    """Separate experiment: higher fractions from the first entry onward.

    The floor still trails normally; locking it does not increase these
    fractions again. Daily room, account buffer and contract costs still bind.
    """
    equity_fraction: float = .005
    allowance_fraction: float = .10

    def settings(self):
        return dict(super().settings(), profile='higher_start',
                    activation='Higher fractions apply from the first entry; unchanged after floor lock')


@dataclass(frozen=True)
class LockedFloorRiskPolicy(RiskPolicy):
    """Opt-in higher risk fractions after the actual loss floor has locked.

    Current cash or an intraday peak never activates this policy. The engine
    supplies its observed EOD-trailing threshold; the same daily room, account
    buffer, costs and integer contract cap apply in both phases.
    """
    locked_equity_fraction: float = .005
    locked_allowance_fraction: float = .10
    lock_threshold = FLOOR_LOCK_LEVEL

    def __post_init__(self):
        super().__post_init__()
        for value in (self.locked_equity_fraction, self.locked_allowance_fraction):
            if not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError('Locked risk fractions must be finite and in (0, 1]')

    def phase(self, threshold):
        return 'after_lock' if threshold >= self.lock_threshold else 'before_lock'

    def fractions(self, threshold):
        if self.phase(threshold) == 'after_lock':
            return self.locked_equity_fraction, self.locked_allowance_fraction
        return super().fractions(threshold)

    def settings(self):
        return dict(super().settings(), profile='scale_after_lock',
                    lock_threshold=self.lock_threshold,
                    activation='Observed loss threshold reaches its fixed cap; no current-equity or intraday-peak trigger')
