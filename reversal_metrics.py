"""Net hit-rate screening and descriptive session-block uncertainty."""
from __future__ import annotations
import math
from pathlib import Path
import numpy as np
import pandas as pd
from run_strategy_suite import trade_metrics, SPLITS


def win_interval(wins, total):
    if not total:
        return None, None
    z = 1.959963984540054
    p = wins/total
    denominator = 1+z*z/total
    centre = (p+z*z/(2*total))/denominator
    radius = z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/denominator
    return 100*max(0., centre-radius), 100*min(1., centre+radius)


def net_metrics(trades):
    frame = pd.DataFrame(trades)
    values = frame.net_dollars.to_numpy() if len(frame) else np.array([])
    wins, losses = values[values > 0], values[values < 0]
    low, high = win_interval(len(wins), len(values))
    return dict(wins=len(wins), losses=len(losses), breakevens=int((values == 0).sum()),
                average_win=float(wins.mean()) if len(wins) else None,
                average_loss=float(losses.mean()) if len(losses) else None,
                win_rate_ci_low=low, win_rate_ci_high=high,
                win_rate_interval=f'{low:.1f}–{high:.1f}%' if low is not None else None)


def session_uncertainty(trades, path, eligible_dates, draws=2000):
    """Resample whole sessions, preserving each modeled intraday path's order.

    High/low/internal-DD/end-return summaries compose exact marked drawdown for
    concatenated session paths. Protected policy paths are NOT re-created here.
    This descriptive bootstrap is for fixed-one-contract research only.
    """
    empty = dict(session_win_rate_ci_low=None, session_win_rate_ci_high=None,
                 expectancy_dollars_ci_low=None, expectancy_dollars_ci_high=None,
                 expectancy_r_ci_low=None, expectancy_r_ci_high=None,
                 marked_dd_ci_low=None, marked_dd_ci_high=None)
    if not trades or not path or not eligible_dates:
        return empty
    dates = sorted(eligible_dates)
    frame = pd.DataFrame(trades)
    frame['won'] = frame.net_dollars.gt(0).astype(int)
    groups = frame.groupby('ny_session').agg(net=('net_dollars', 'sum'), count=('net_dollars', 'size'),
                                             wins=('won', 'sum'), rsum=('r_multiple', 'sum')).reindex(dates, fill_value=0)
    blocks = {day: (0., 0., 0.) for day in dates}
    observations = pd.DataFrame(path)
    for day, values in observations.groupby('ny_session', sort=False):
        if day not in blocks:
            continue
        equity = values.equity.to_numpy(dtype=float)
        relative = equity-equity[0]
        blocks[day] = (max(0., float(relative.max())), min(0., float(relative.min())),
                       float((np.maximum.accumulate(relative)-relative).max()))
    high, low, internal = np.array([blocks[day] for day in dates]).T
    net, count, rsum = groups.net.to_numpy(), groups['count'].to_numpy(), groups.rsum.to_numpy()
    sampled = np.random.default_rng(20261014).integers(0, len(dates), size=(draws, len(dates)))
    total_count = count[sampled].sum(axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        dollars = net[sampled].sum(axis=1)/total_count
        risk_r = rsum[sampled].sum(axis=1)/total_count
        win_rate = 100*groups.wins.to_numpy()[sampled].sum(axis=1)/total_count
    cumulative, peak, dd = np.zeros(draws), np.zeros(draws), np.zeros(draws)
    for column in sampled.T:
        dd = np.maximum(dd, np.maximum(peak-(cumulative+low[column]), internal[column]))
        peak = np.maximum(peak, cumulative+high[column])
        cumulative += net[column]
    def interval(values):
        values = values[np.isfinite(values)]
        return tuple(map(float, np.quantile(values, [.025, .975]))) if len(values) else (None, None)
    a, b = interval(dollars); c, d = interval(risk_r); e, f = interval(dd); g, h = interval(win_rate)
    return dict(session_win_rate_ci_low=g, session_win_rate_ci_high=h,
                expectancy_dollars_ci_low=a, expectancy_dollars_ci_high=b,
                expectancy_r_ci_low=c, expectancy_r_ci_high=d, marked_dd_ci_low=e, marked_dd_ci_high=f)


def screen(trades, status):
    frame = pd.DataFrame(trades)
    if len(frame):
        stamps = pd.to_datetime(frame.entry_time, utc=True)
        validation = frame.loc[(stamps >= pd.Timestamp(SPLITS[1][1], tz='UTC')) &
                               (stamps < pd.Timestamp(SPLITS[1][2], tz='UTC'))]
    else:
        validation = frame
    metrics = trade_metrics(validation)
    ci = net_metrics(validation)
    n = metrics['trades']
    passed = (n > 0 and metrics['win_rate'] > 50 and metrics['net_pnl'] > 0
              and metrics['expectancy_r'] > 0)
    assessment = ('INVALID DATA' if status == 'failed_data' else
                  'INCONCLUSIVE — no validation trades' if n == 0 else
                  'SCREEN PASSED — LOW SAMPLE' if passed and n < 100 else
                  'SCREEN PASSED — REUSED HISTORY' if passed else
                  'INCONCLUSIVE — LOW SAMPLE / SCREEN FAILED' if n < 100 else 'REJECTED — SCREEN FAILED')
    return dict(validation_trades=n, validation_net_pnl=metrics['net_pnl'],
                validation_win_rate=metrics['win_rate'], validation_expectancy_r=metrics['expectancy_r'],
                validation_win_rate_ci_low=ci['win_rate_ci_low'], validation_win_rate_ci_high=ci['win_rate_ci_high'],
                validation_low_sample=n < 100, screening_pass=passed and status != 'failed_data', assessment=assessment)


def previous_exit_audit(board: Path):
    rows = []
    for path in sorted((board/'trades').glob('S*-research-s01.csv')):
        frame = pd.read_csv(path)
        if frame.empty:
            continue
        for reason, group in frame.groupby('exit_reason'):
            rows.append(dict(strategy=path.name.split('-')[0], exit_reason=reason,
                             **trade_metrics(group), **net_metrics(group),
                             gross_positive_became_net_nonpositive=int(((group.gross_dollars > 0) & (group.net_dollars <= 0)).sum()),
                             positive_reference_gross_became_net_nonpositive=int((((group.gross_dollars+group.slippage_dollars) > 1e-8) & (group.net_dollars <= 0)).sum())))
    return rows
