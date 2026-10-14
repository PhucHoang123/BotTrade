"""New York futures-session date helper."""
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


def session_key(timestamp):
    stamp = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
    if stamp.tzinfo is not None:
        try:
            stamp = stamp.astimezone(ZoneInfo('America/New_York'))
        except ZoneInfoNotFoundError as exc:
            raise ValueError('Install timezone data: python -m pip install tzdata') from exc
    # Naive timestamps are explicitly interpreted as New York local time.
    return (stamp.date() + timedelta(days=stamp.hour >= 18)).isoformat()
