"""Paper-only forward reference for the frozen MNQ Precision Frontier strategy."""

from paper_trading.kernel import AccountState, KernelConfig, PrecisionFrontierKernel
from paper_trading.models import CompletedBar, EntryIntent, OpenPosition, SignalCandidate
from paper_trading.safeguards import (
    BALANCED_CLUSTER_BRAKE_V1,
    SafeguardPolicy,
    SizingDecision,
    planned_trend_loss,
    size_candidate,
)
from paper_trading.signals import MiddleSignalEngine, SignalEngineConfig

__all__ = [
    "AccountState", "BALANCED_CLUSTER_BRAKE_V1", "CompletedBar", "EntryIntent",
    "KernelConfig", "MiddleSignalEngine", "OpenPosition", "PrecisionFrontierKernel",
    "SafeguardPolicy", "SignalCandidate", "SignalEngineConfig", "SizingDecision",
    "planned_trend_loss", "size_candidate",
]
