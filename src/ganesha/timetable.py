"""Правила задаются по местным часам. Слоты и сравнения — целые секунды UTC."""

import re
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from croniter import croniter

from .tools import Rejected

INTERVAL = re.compile(r"every ([1-9]\d{0,6})([smhd])")
ONCE = re.compile(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d(?::\d\d)?(?:Z|[+-]\d\d:\d\d)?")


def timezone(name: str) -> ZoneInfo:
    try:
        return ZoneInfo(name)
    except (ValueError, ZoneInfoNotFoundError):
        raise Rejected("Укажите часовой пояс IANA, например Europe/Vienna.") from None


def local(stamp: int, zone: str) -> str:
    return datetime.fromtimestamp(stamp, timezone(zone)).isoformat(" ", "seconds")


def once(rule: str, zone: ZoneInfo) -> int:
    date = datetime.fromisoformat(rule)
    if date.tzinfo:
        return int(date.timestamp())
    possible = set()
    for fold in (0, 1):
        stamp = int(date.replace(tzinfo=zone, fold=fold).timestamp())
        if datetime.fromtimestamp(stamp, zone).replace(tzinfo=None) == date:
            possible.add(stamp)
    if len(possible) != 1:
        raise Rejected("Местное время пропущено или неоднозначно. Уточните время и смещение UTC.")
    return possible.pop()


def next_due(rule: str, zone: ZoneInfo, origin: int) -> int:
    """Первый срок строго позже origin. При повторе часа берём только первое вхождение."""
    try:
        if delta := INTERVAL.fullmatch(rule):
            stamp = origin + int(delta[1]) * {"s": 1, "m": 60, "h": 3600, "d": 86400}[delta[2]]
            datetime.fromtimestamp(stamp, zone)
            return stamp
        if ONCE.fullmatch(rule):
            stamp = once(rule, zone)
            datetime.fromtimestamp(stamp, zone)
            if stamp <= origin:
                raise Rejected("Разовый срок уже прошёл. Уточните дату и время.")
            return stamp
        if len(rule.split()) == 5 and re.fullmatch(r"[0-9*/ ,\-]{9,120}", rule):
            # Сначала календарные минуты. Для почасового cron на aware datetime
            # croniter может сразу перескочить несуществующую минуту.
            wall = datetime.fromtimestamp(origin, zone).replace(tzinfo=None)
            slots = croniter(rule, wall, max_years_between_matches=8)
            while True:
                due = slots.get_next(datetime)
                while True:
                    stamp = int(due.replace(tzinfo=zone, fold=0).timestamp())
                    if datetime.fromtimestamp(stamp, zone).replace(tzinfo=None) == due:
                        break
                    due += timedelta(minutes=1)
                if stamp > origin:
                    return stamp
    except (ValueError, OverflowError, OSError):
        pass
    raise Rejected(
        "Нужна разовая дата ISO с временем, интервал every 30m или пять числовых полей cron."
    )
