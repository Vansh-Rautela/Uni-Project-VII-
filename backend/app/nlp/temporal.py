"""Deterministic temporal normalisation.

Lifecycle role: turns "next Friday" into an absolute timestamp.

**The LLM never does date arithmetic.** It may identify that a phrase is
temporal; converting that phrase to a timestamp is this module's job, because
a model asked to compute a date gets it wrong in ways that are invisible until
a reminder fires on the wrong day. Every conversion here is a pure function of
(expression, reference time, timezone) and is table-tested.

``dateparser`` handles the common forms; the rules in front of it cover the
cases it gets wrong or ambiguously for this domain -- in particular the
difference between "this Friday" and "next Friday", and bare day-of-month
("the 14th"), which must resolve forward rather than to a past date.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

DEFAULT_TIMEZONE = "Asia/Kolkata"

WEEKDAYS = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
    "mon": 0,
    "tue": 1,
    "tues": 1,
    "wed": 2,
    "thu": 3,
    "thur": 3,
    "thurs": 3,
    "fri": 4,
    "sat": 5,
    "sun": 6,
}

#: Named times of day, as (hour, minute).
DAY_PARTS: dict[str, tuple[int, int]] = {
    "morning": (9, 0),
    "noon": (12, 0),
    "midday": (12, 0),
    "afternoon": (14, 0),
    "evening": (18, 0),
    "night": (20, 0),
    "end of day": (17, 0),
    "eod": (17, 0),
    "close of business": (17, 0),
    "cob": (17, 0),
}

#: Default clock time when an expression names a day but not a time.
DEFAULT_TIME = time(9, 0)

_LEADING = re.compile(r"^\s*(?:by|on|at|in|before|after|due|until|till|from|for|the)\s+", re.I)
_CLOCK = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", re.I)
_CLOCK_24 = re.compile(r"\b(\d{1,2}):(\d{2})\b")
_DAY_OF_MONTH = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)\b", re.I)
_IN_N = re.compile(
    r"\bin\s+(\d+|a|an|one|two|three|four|five|six|seven)\s+"
    r"(minute|hour|day|week|month)s?\b",
    re.I,
)
_N_FROM_NOW = re.compile(
    r"\b(\d+|a|an|one|two|three|four|five|six|seven)\s+"
    r"(minute|hour|day|week|month)s?\s+from\s+now\b",
    re.I,
)
_WORD_NUMBERS = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
}


@dataclass
class Normalised:
    """The outcome of normalising one expression.

    ``resolved`` is False when the expression is genuinely not resolvable --
    "later", "sometime", "soon". That is a signal the ambiguity detector
    consumes, not a failure to paper over with a guess.
    """

    expression: str
    iso: str | None
    resolved: bool
    note: str | None = None
    grain: str = "unknown"  # minute | hour | day | week | month | unknown


def _tz(timezone: str) -> ZoneInfo:
    try:
        return ZoneInfo(timezone)
    except Exception:
        return ZoneInfo(DEFAULT_TIMEZONE)


def _with_time(day: date, clock: time, tz: ZoneInfo) -> datetime:
    return datetime.combine(day, clock, tzinfo=tz)


def _extract_clock(text: str) -> tuple[time | None, str]:
    """Pull an explicit clock time out, returning it and the remaining text."""
    match = _CLOCK.search(text)
    if match:
        hour = int(match.group(1)) % 12
        minute = int(match.group(2) or 0)
        if match.group(3).lower() == "pm":
            hour += 12
        return time(hour, minute), text[: match.start()] + text[match.end() :]
    match = _CLOCK_24.search(text)
    if match:
        hour, minute = int(match.group(1)), int(match.group(2))
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            return time(hour, minute), text[: match.start()] + text[match.end() :]
    for name, (hour, minute) in DAY_PARTS.items():
        if re.search(rf"\b{re.escape(name)}\b", text, re.I):
            return time(hour, minute), re.sub(rf"\b{re.escape(name)}\b", "", text, flags=re.I)
    return None, text


def normalise(expression: str, now: datetime, timezone: str = DEFAULT_TIMEZONE) -> Normalised:
    """Convert a temporal expression to an absolute timestamp.

    ``now`` is passed in rather than read from the clock so every test is
    deterministic and every trace is reproducible.
    """
    raw = expression.strip()
    if not raw:
        return Normalised(expression, None, False, "empty expression")

    tz = _tz(timezone)
    now = now.astimezone(tz)
    text = _LEADING.sub("", raw).strip().rstrip(".,;")
    lowered = text.lower()

    # Deliberately unresolvable: the ambiguity detector needs to know.
    if re.fullmatch(r"(later|sometime|soon|some time|whenever|asap|shortly)", lowered):
        return Normalised(
            expression, None, False, f"{lowered!r} does not name a specific time", "unknown"
        )

    clock, remainder = _extract_clock(text)
    remainder_lower = remainder.lower().strip()

    # --- relative offsets -------------------------------------------------
    # Matched against the *raw* expression: the leading-preposition stripper
    # removes the "in" that "in three days" depends on.
    raw_lower = raw.lower()
    for pattern in (_IN_N, _N_FROM_NOW):
        match = pattern.search(raw_lower)
        if match:
            amount_text, unit = match.group(1), match.group(2)
            amount = _WORD_NUMBERS.get(amount_text)
            amount = int(amount_text) if amount is None and amount_text.isdigit() else amount
            if amount is None:
                continue
            delta = {
                "minute": timedelta(minutes=amount),
                "hour": timedelta(hours=amount),
                "day": timedelta(days=amount),
                "week": timedelta(weeks=amount),
                "month": timedelta(days=30 * amount),
            }[unit]
            target = now + delta
            if unit in ("day", "week", "month"):
                target = _with_time(target.date(), clock or DEFAULT_TIME, tz)
            return Normalised(expression, target.isoformat(), True, None, unit)

    # --- today / tomorrow / yesterday -------------------------------------
    if re.search(r"\btoday\b", remainder_lower):
        return Normalised(
            expression,
            _with_time(now.date(), clock or DEFAULT_TIME, tz).isoformat(),
            True,
            None,
            "day",
        )
    if re.search(r"\btomorrow\b", remainder_lower):
        return Normalised(
            expression,
            _with_time(now.date() + timedelta(days=1), clock or DEFAULT_TIME, tz).isoformat(),
            True,
            None,
            "day",
        )
    if re.search(r"\byesterday\b", remainder_lower):
        return Normalised(
            expression,
            _with_time(now.date() - timedelta(days=1), clock or DEFAULT_TIME, tz).isoformat(),
            True,
            "a past date",
            "day",
        )

    # --- weekdays, with the this/next distinction -------------------------
    weekday_match = re.search(
        r"\b(this|next|last|coming)?\s*(" + "|".join(WEEKDAYS) + r")\b", remainder_lower
    )
    if weekday_match:
        qualifier = (weekday_match.group(1) or "").strip()
        target_weekday = WEEKDAYS[weekday_match.group(2)]
        return _resolve_weekday(
            expression, now, tz, qualifier, target_weekday, clock or DEFAULT_TIME
        )

    # --- end / start of month or week -------------------------------------
    if re.search(r"\bend of (the )?month\b", remainder_lower):
        last = _last_day_of_month(now.date())
        return Normalised(
            expression, _with_time(last, clock or time(17, 0), tz).isoformat(), True, None, "month"
        )
    if re.search(r"\b(first|start) of (the )?(next )?month\b", remainder_lower):
        first = _first_of_next_month(now.date())
        return Normalised(
            expression,
            _with_time(first, clock or DEFAULT_TIME, tz).isoformat(),
            True,
            None,
            "month",
        )
    if re.search(r"\bend of (the )?week\b", remainder_lower):
        friday = now.date() + timedelta(days=(4 - now.weekday()) % 7)
        return Normalised(
            expression, _with_time(friday, clock or time(17, 0), tz).isoformat(), True, None, "week"
        )
    if re.search(r"\bnext week\b", remainder_lower):
        monday = now.date() + timedelta(days=(7 - now.weekday()))
        return Normalised(
            expression,
            _with_time(monday, clock or DEFAULT_TIME, tz).isoformat(),
            True,
            None,
            "week",
        )

    # --- bare day of month: resolves forward ------------------------------
    day_match = _DAY_OF_MONTH.search(remainder_lower)
    if day_match and not re.search(
        r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)", remainder_lower
    ):
        day = int(day_match.group(1))
        resolved = _next_day_of_month(now.date(), day)
        if resolved is None:
            return Normalised(expression, None, False, f"no month has a {day}th day", "day")
        note = None if resolved.month == now.month else "resolved into next month"
        return Normalised(
            expression,
            _with_time(resolved, clock or DEFAULT_TIME, tz).isoformat(),
            True,
            note,
            "day",
        )

    # --- a clock time with no date: today, or tomorrow if already past ----
    if clock and not remainder_lower:
        candidate = _with_time(now.date(), clock, tz)
        if candidate <= now:
            candidate = _with_time(now.date() + timedelta(days=1), clock, tz)
            return Normalised(
                expression,
                candidate.isoformat(),
                True,
                "that time has passed today; resolved to tomorrow",
                "hour",
            )
        return Normalised(expression, candidate.isoformat(), True, None, "hour")

    return _dateparser_fallback(expression, text, now, tz, clock)


def _resolve_weekday(
    expression: str,
    now: datetime,
    tz: ZoneInfo,
    qualifier: str,
    target_weekday: int,
    clock: time,
) -> Normalised:
    """ "this Friday" is the one in the current week; "next Friday" is the one after.

    This distinction is the single most common source of off-by-seven errors,
    and the two readings differ by a week -- enough to make a reminder useless.
    """
    today = now.date()
    ahead = (target_weekday - now.weekday()) % 7

    if qualifier == "last":
        behind = (now.weekday() - target_weekday) % 7 or 7
        return Normalised(
            expression,
            _with_time(today - timedelta(days=behind), clock, tz).isoformat(),
            True,
            "a past date",
            "day",
        )
    if qualifier == "next":
        # "next Friday" = the Friday of next week, never the one in this week.
        days = ahead + 7 if ahead != 0 else 7
        if now.weekday() < target_weekday:
            days = ahead + 7
        return Normalised(
            expression,
            _with_time(today + timedelta(days=days), clock, tz).isoformat(),
            True,
            None,
            "day",
        )
    # "this Friday" / bare "Friday": the next occurrence, today excluded.
    days = ahead if ahead != 0 else 7
    return Normalised(
        expression,
        _with_time(today + timedelta(days=days), clock, tz).isoformat(),
        True,
        None,
        "day",
    )


def _last_day_of_month(day: date) -> date:
    if day.month == 12:
        return date(day.year, 12, 31)
    return date(day.year, day.month + 1, 1) - timedelta(days=1)


def _first_of_next_month(day: date) -> date:
    if day.month == 12:
        return date(day.year + 1, 1, 1)
    return date(day.year, day.month + 1, 1)


def _next_day_of_month(today: date, day: int) -> date | None:
    """The next occurrence of a day-of-month, searching forward.

    "the 14th" on the 20th means next month's 14th, not a date in the past.
    Months without that day are skipped, which is why February and the 31st
    need the loop rather than a single increment.
    """
    if not 1 <= day <= 31:
        return None
    year, month = today.year, today.month
    for _ in range(14):
        try:
            candidate = date(year, month, day)
        except ValueError:
            month, year = (month % 12) + 1, year + (month == 12)
            continue
        if candidate >= today:
            return candidate
        month, year = (month % 12) + 1, year + (month == 12)
    return None


def _dateparser_fallback(
    expression: str, text: str, now: datetime, tz: ZoneInfo, clock: time | None
) -> Normalised:
    try:
        import dateparser
    except ImportError:  # pragma: no cover
        return Normalised(expression, None, False, "dateparser is not installed")

    parsed = dateparser.parse(
        text,
        settings={
            "RELATIVE_BASE": now.replace(tzinfo=None),
            "PREFER_DATES_FROM": "future",
            "RETURN_AS_TIMEZONE_AWARE": False,
            "TIMEZONE": str(tz),
        },
    )
    if parsed is None:
        return Normalised(expression, None, False, "could not be parsed", "unknown")
    if clock is not None:
        parsed = parsed.replace(hour=clock.hour, minute=clock.minute, second=0, microsecond=0)
    elif parsed.hour == 0 and parsed.minute == 0:
        parsed = parsed.replace(hour=DEFAULT_TIME.hour, minute=DEFAULT_TIME.minute)
    return Normalised(
        expression, parsed.replace(tzinfo=tz).isoformat(), True, "parsed by dateparser", "day"
    )
