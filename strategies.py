"""Strategies emit close-time signals; the engine owns fills and risk."""
from collections import deque


class SmaStrategy:
    def __init__(self, window=3):
        if type(window) is not int or window < 1:
            raise ValueError('window must be a positive integer')
        self.window = window
        self.reset()

    def reset(self):
        self.closes = deque(maxlen=self.window)
        self.previous_difference = None

    def on_close(self, candle, has_position):
        close = float(candle['close'])
        self.closes.append(close)
        if len(self.closes) < self.window:
            return None
        difference = close - sum(self.closes) / self.window
        previous = self.previous_difference
        self.previous_difference = difference
        if previous is None:
            return None
        if previous <= 0 and difference > 0 and not has_position:
            return 'BUY'
        if previous >= 0 and difference < 0 and has_position:
            return 'EXIT'
        return None


STRATEGIES = {'sma': SmaStrategy}


def create_strategy(name, window=3):
    if name not in STRATEGIES:
        raise ValueError(f'Unknown strategy: {name}')
    return STRATEGIES[name](window=window)
