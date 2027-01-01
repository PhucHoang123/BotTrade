# MGC multi-timeframe data preparation specification

Status: reduced selection prepared. The user selected 5m, 15m, 30m, 1h, 4h,
daily, monthly and yearly, without 1s. Native 1h/1d purchases were authorized with
a combined $0.35 estimate cap; cached 1m was reused. Prepared output and the native
hour/day reconciliation were independently verified. Weekly and other intervals
below describe the original broader design, not files delivered in this run.
Request interval: [2021-10-14T00:00:00Z, 2026-10-14T00:00:00Z).
Dataset GLBX.MDP3; continuous volume-ranked MGC.v.0; original unadjusted prices.
Original broad native scope: ohlcv-1s, ohlcv-1m, ohlcv-1h, ohlcv-1d.
Completed native sources: cached ohlcv-1m plus downloaded ohlcv-1h and ohlcv-1d.
The matching five-year minute CSV/DBN/audit already exists and must be reused.

Run `python plan_mgc_timeframes.py` with DATABENTO_API_KEY privately set.
It checks native dataset availability, verifies minute request/audit metadata,
computes cache SHA-256 hashes, and estimates uncached schemas from the original
broad scope. It remains a planner; 1s was excluded from the completed selection. Its code has no time-series or batch download endpoint. Review each
estimate and the total, then obtain explicit purchase authorization.
`--offline` verifies the minute cache without API use.

## Output source and boundary rules

All bars use [bar_start, bar_end) and timestamps serialize in UTC.
- Native 1s, 1m, 1h: provider UTC grid; retain raw DBN, instrument ID and raw symbol.
- 2m, 3m, 5m, 10m, 15m, 30m: aggregate cached 1m, grid anchored at UTC midnight.
- 2h, 4h, 8h, 12h: aggregate native 1h, grid anchored at UTC midnight.
- daily_utc_native: native ohlcv-1d, [00:00Z, next 00:00Z); never relabel as session daily.
- daily_session: aggregate 1m between 18:00 America/New_York on the previous
  calendar day and 18:00 on the labeled session date. Maintenance and weekend
  closures contain no fabricated bars. Empty periods produce no OHLC values.
- weekly_session: Monday-labeled futures session through Friday, bounded by Sunday
  18:00 New York to the following Sunday 18:00; closure periods remain explicit.
- monthly_session: session-date calendar months, from 18:00 on the day before
  the first of the month to 18:00 on the day before the next month's first.
- quarterly_session: session-date calendar quarters Jan/Apr/Jul/Oct, same 18:00 rule.
- yearly_session: session-date calendar years, Dec 31 18:00 to next Dec 31 18:00.

Use IANA America/New_York timezone, not a fixed EST offset. Construct local calendar
boundaries then convert to UTC; DST creates 23/25-hour calendar session intervals.
Weekly/monthly/quarterly/yearly rollups use session daily source with volume summed
and OHLC first/max/min/last, preserving all contributing contract IDs and flags.
These are calendar-window definitions, not claims of continuous exchange opening.

## Required record/provenance fields

Each derived record: bar_start, bar_end, available_at, observed_first, observed_last,
OHLCV, instrument_ids, multiple_contracts, source_rows, source_grid_slots,
unobserved_slots, partial_request_boundary, provider_quality_flagged,
coverage_status, and tradable_without_roll_review. Preserve instrument IDs as
integers; multiple-contract periods must not masquerade as a single contract.
Mixed-contract OHLC values, if exported for inspection, are explicitly flagged and
excluded from direct return calculations pending a documented roll policy.
No interpolation/forward fill. No artificial rollover return or fill.

available_at is the earliest theoretical completion bound (bar_end), NOT measured
feed arrival. Record availability_basis='bar_end_only; provider latency/revisions
unknown'. A backtest must wait until this bound plus its explicit latency model;
final historical revisions do not establish what was known live. Partial request
periods remain flagged and are not treated as complete at request end.

## Quality audit requirements

Ordering, duplicate timestamps, minute/second alignment, finite valid OHLCV,
coverage, instrument transitions, and daily source counts must be audited per
native schema. Persist provider dataset condition metadata and distinguish it from
instrument-specific evidence. Missing source-grid slots are unobserved, NOT all
confirmed missing data: venue closures and no-trade intervals can explain them.
Use cross-schema volume/presence reconciliation where available to flag confirmed
inconsistency, without claiming tick-level completeness. Retain unresolved cases
and data-degraded days; do not silently drop or fill them. Record full vs partial
period coverage separately from session/calendar closure status.

## Delivery and provenance requirements

Preserve raw DBNs and manifests with exact requests, estimates, download timestamps,
SDK version, SHA-256 hashes, schema/row counts and mapping provenance. Refuse
identical repeated purchases and retain interrupted-download state for inspection.
Generate native and derived files in ignored data/databento/, quality outputs in
ignored outputs/. Final inventory includes timeframe, source, boundary convention,
first/last observed timestamp, row count, absolute path and known quality issues.
No strategy/risk edits, broker connections or orders belong to this work.
