"""Write a short-lived NY125 CPI/NFP snapshot after manual BLS review.

This helper does not fetch a calendar and cannot verify the operator's answers.
It never reads credentials, controls NinjaTrader, or submits an order.
"""
from __future__ import annotations
import argparse
from datetime import date, datetime, time, timedelta, timezone
import os
from pathlib import Path
import tempfile
from zoneinfo import ZoneInfo

ET = ZoneInfo('America/New_York')
DEFAULT = Path.home() / 'OneDrive' / 'Documents' / 'NinjaTrader 8' / 'BotTrade' / 'LucidProNY125ResearchPaper' / 'reviewed-news.txt'

def build_snapshot(day: date, cpi: str | None, nfp: str | None, now: datetime) -> str:
    if now.tzinfo is None:
        raise ValueError('Review time must have a timezone')
    today = now.astimezone(ET).date()
    if day not in {today, today + timedelta(days=1)}:
        raise ValueError('Review only the current or next New York calendar day')
    lines = ['schema=1', f'for_date={day.isoformat()}',
             'verified_utc=' + now.astimezone(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
             'reviewed=CPI,NFP']
    for label, value in [('CPI', cpi), ('NFP', nfp)]:
        if value is None:
            continue
        try:
            parsed = datetime.strptime(value, '%H:%M').time()
        except ValueError as exc:
            raise ValueError(f'{label} time must be HH:MM New York time') from exc
        local = datetime.combine(day, time(parsed.hour, parsed.minute), ET)
        if local.replace(fold=1).utcoffset() != local.utcoffset():
            raise ValueError('The specified local time is ambiguous or falls in a clock change')
        utc = local.astimezone(timezone.utc)
        if utc.astimezone(ET).replace(tzinfo=None) != local.replace(tzinfo=None):
            raise ValueError('The specified local time does not exist')
        lines.append(f'event={label}|{utc.strftime("%Y-%m-%dT%H:%M:%SZ")}')
    return '\n'.join(lines) + '\n'

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--date', type=date.fromisoformat, required=True, help='Reviewed New York date YYYY-MM-DD')
    for name in ('cpi', 'nfp'):
        group = parser.add_mutually_exclusive_group(required=True)
        group.add_argument('--' + name, metavar='HH:MM', help='Scheduled release time in New York time')
        group.add_argument('--no-' + name, action='store_true', help='Confirmed no release of this type on the date')
    parser.add_argument('--confirmed-bls-review', action='store_true', required=True,
                        help='Confirm you personally checked both events against the official BLS schedule')
    parser.add_argument('--output', type=Path, default=DEFAULT)
    args = parser.parse_args()
    text = build_snapshot(args.date, args.cpi, args.nfp, datetime.now(timezone.utc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # A reader sees the previous complete file or the new complete file.
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='\n',
                prefix='reviewed-news-', suffix='.tmp', dir=args.output.parent, delete=False) as f:
            temp_name = f.name
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp_name, args.output)
    finally:
        if temp_name and os.path.exists(temp_name):
            os.unlink(temp_name)
    print(f'Reviewed schedule written for {args.date}. Expires 18 hours after review; refresh if schedules change.')

if __name__ == '__main__':
    main()
