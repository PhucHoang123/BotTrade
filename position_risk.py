"""Position sizing from equity and remaining Lucid research loss allowance."""
from dataclasses import dataclass, asdict
import math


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

    def size(self, equity, threshold, session_start, stop_distance, commission, slippage):
        allowance=equity-threshold
        account_room=allowance-self.account_buffer
        daily_room=equity-(session_start-self.daily_loss)
        budget=max(0.,min(equity*self.equity_fraction,allowance*self.allowance_fraction,
                          account_room,daily_room))
        per_contract=stop_distance*10 + slippage*10 + 2*commission
        quantity=min(self.max_contracts,math.floor((budget+1e-9)/per_contract)) if per_contract>0 else 0
        return quantity,budget,per_contract
