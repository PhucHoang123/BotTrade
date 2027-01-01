# Precision Frontier paper reference

This package is a forward-only reference implementation of the frozen
`MIDDLE` Precision Frontier strategy and `balanced_cluster_brake_v1` account
controls. It has no broker client, network calls, credentials, or live mode.

`MiddleSignalEngine.on_bar(CompletedBar)` accepts final one-minute bars and
returns causal `SignalCandidate` values. It implements:

- Trend-pullback formulas from `experiments/scalp_opportunity_study.py`, with
  the frozen volume-at-least-1, 10-minute/1R exit and 09:30-11:29 New York
  entry-time filter.
- All 15:30 New York cash-momentum entries from
  `experiments/mnq_literature_edge_candidates.py`, with a timed 16:00 exit.
- The original raw-signal five-bar cooldown, same-contract feature resets,
  UTC-aligned completed five-minute context, and deterministic event IDs.

`PrecisionFrontierKernel.on_bar(CompletedBar)` applies one-position routing,
the five-minute post-exit lock and the frozen safeguard sizing. Its default is
`KernelConfig(mode="shadow")`. Shadow mode emits observations and never waits
for an execution callback or changes account P/L. Use `mode="paper"` only with
an adapter that calls one of these methods for every emitted intent:

- `record_fill(...)` after the complete requested quantity fills.
- `record_rejection(...)` after the platform confirms there was no fill.
- `record_exit(...)` with realized net P/L after the paper position is flat.
- `expire_pending(now=...)` from an independent clock if no new market bar
  arrives before the entry acknowledgement deadline.

Partial-fill callbacks deliberately trigger `execution_halt`; the adapter must
reconcile or flatten the simulator before restarting. A missing fill/rejection
callback also changes the account to `execution_halt` after the configured
acknowledgement timeout. This prevents a lost callback from silently allowing a
second position. The reference never sends, changes, or cancels an order.

State can be persisted atomically with `save_state(path)` and restored with
`load_state(path)`. Schema, frozen policy, timestamps, account thresholds,
deduplication caches, and active status are validated on load. Invalid state is
rejected rather than partially restored. State files contain no credentials.

Run the focused tests:

```powershell
.\.venv\Scripts\python.exe -B -m unittest -v test_paper_trading_kernel test_paper_trading_parity
```

The real-data parity command is read-only and uses no realized outcome table:

```powershell
.\.venv\Scripts\python.exe -u -B -m paper_trading.replay_parity
```

Its default diagnostic replays 38,355 cached MNQ minute bars from December 1,
2025 and compares January 5-9, 2026 candidates with the frozen upstream
artifacts. The checked fields are sleeve, execution time, signal-bar time,
side, contract and structural stop.

The clean-week comparison matches 12 of 12 candidates. An extended
March 1-October 13 comparison matches 383 of 391 candidates, with no
unexpected candidates. The eight conservative omissions occur after holiday,
early-close, or degraded-data gaps that the forward engine deliberately treats
as unsafe because it does not embed a full exchange holiday calendar. This is
a known fail-closed difference from the historical research pipeline, not
global exact parity.
