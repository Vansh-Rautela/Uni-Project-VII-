"""Table-driven tests for temporal normalisation.

The reference time is fixed, so every case is deterministic. ``NOW`` is a
**Monday** at 14:30 — chosen because the weekday rules and the
"already past today" rule both need a mid-week, mid-afternoon reference to be
exercised at all.

The expensive mistakes in this module are off-by-seven ("this Friday" vs
"next Friday") and resolving backwards ("the 3rd" landing in the past), so
those get the most cases.
"""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from app.nlp.temporal import DEFAULT_TIMEZONE, normalise

TZ = ZoneInfo(DEFAULT_TIMEZONE)
#: Monday 5 October 2026, 14:30.
NOW = datetime(2026, 10, 5, 14, 30, tzinfo=TZ)


def iso(expression: str, now: datetime = NOW) -> str | None:
    return normalise(expression, now).iso


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("today", "2026-10-05T09:00"),
        ("tomorrow", "2026-10-06T09:00"),
        ("tomorrow morning", "2026-10-06T09:00"),
        ("tomorrow evening", "2026-10-06T18:00"),
        ("by tomorrow", "2026-10-06T09:00"),
    ],
)
def test_relative_days(expression: str, expected: str) -> None:
    assert iso(expression).startswith(expected)


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        # "this Friday" is the Friday of the current week.
        ("this Friday", "2026-10-09"),
        ("Friday", "2026-10-09"),
        ("on Friday", "2026-10-09"),
        # "next Friday" is the Friday of the following week -- a week later.
        ("next Friday", "2026-10-16"),
        # Today is Monday, so "next Monday" is seven days away, not today.
        ("next Monday", "2026-10-12"),
        ("Monday", "2026-10-12"),
        ("this Wednesday", "2026-10-07"),
        ("next Wednesday", "2026-10-14"),
        # Sunday is the end of this week.
        ("Sunday", "2026-10-11"),
    ],
)
def test_weekdays_distinguish_this_from_next(expression: str, expected: str) -> None:
    """The single most expensive error class: the two readings differ by a
    week, which is enough to make a reminder useless."""
    assert iso(expression).startswith(expected)


def test_bare_weekday_never_resolves_to_today() -> None:
    """On a Monday, "Monday" means next Monday. Resolving to today would fire
    a reminder for a moment that has already passed."""
    assert iso("Monday").startswith("2026-10-12")


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        # Still ahead this month.
        ("the 14th", "2026-10-14"),
        ("by the 14th", "2026-10-14"),
        ("the 31st", "2026-10-31"),
        # Already past this month -> next month, never backwards.
        ("the 3rd", "2026-11-03"),
        ("the 1st", "2026-11-01"),
        # Today's own date resolves to today, not next month.
        ("the 5th", "2026-10-05"),
    ],
)
def test_day_of_month_resolves_forward(expression: str, expected: str) -> None:
    assert iso(expression).startswith(expected)


def test_day_of_month_skips_months_without_that_day() -> None:
    """From 30 January, "the 31st" cannot be February."""
    january = datetime(2026, 1, 30, 9, 0, tzinfo=TZ)
    assert iso("the 31st", january).startswith("2026-01-31")
    february = datetime(2026, 2, 5, 9, 0, tzinfo=TZ)
    assert iso("the 31st", february).startswith("2026-03-31")


def test_impossible_day_of_month_is_unresolved() -> None:
    result = normalise("the 32nd", NOW)
    assert result.resolved is False


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("in three days", "2026-10-08"),
        ("in 3 days", "2026-10-08"),
        ("three days from now", "2026-10-08"),
        ("in two weeks", "2026-10-19"),
        ("in a week", "2026-10-12"),
        ("in 5 hours", "2026-10-05T19:30"),
        ("in 30 minutes", "2026-10-05T15:00"),
    ],
)
def test_relative_offsets(expression: str, expected: str) -> None:
    assert iso(expression).startswith(expected)


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("at 5:30pm", "2026-10-05T17:30"),
        ("at 17:30", "2026-10-05T17:30"),
        ("end of day", "2026-10-05T17:00"),
        ("by close of business", "2026-10-05T17:00"),
    ],
)
def test_clock_times_today(expression: str, expected: str) -> None:
    assert iso(expression).startswith(expected)


def test_a_time_already_past_rolls_to_tomorrow() -> None:
    """At 14:30, "at 9am" cannot mean nine o'clock this morning."""
    result = normalise("at 9am", NOW)
    assert result.iso.startswith("2026-10-06T09:00")
    assert "passed today" in result.note


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("by the end of the month", "2026-10-31T17:00"),
        ("the first of next month", "2026-11-01"),
        ("next week", "2026-10-12"),
        ("end of the week", "2026-10-09T17:00"),
    ],
)
def test_month_and_week_boundaries(expression: str, expected: str) -> None:
    assert iso(expression).startswith(expected)


def test_end_of_month_handles_december() -> None:
    december = datetime(2026, 12, 10, 9, 0, tzinfo=TZ)
    assert iso("end of the month", december).startswith("2026-12-31")


def test_first_of_next_month_rolls_the_year() -> None:
    december = datetime(2026, 12, 10, 9, 0, tzinfo=TZ)
    assert iso("the first of next month", december).startswith("2027-01-01")


def test_leap_day_resolves() -> None:
    before = datetime(2028, 2, 1, 9, 0, tzinfo=TZ)
    assert iso("the 29th", before).startswith("2028-02-29")


@pytest.mark.parametrize("expression", ["later", "sometime", "soon", "whenever", "asap", ""])
def test_vague_expressions_are_honestly_unresolved(expression: str) -> None:
    """Not a failure to paper over: an unresolvable time is a signal the
    ambiguity detector consumes."""
    result = normalise(expression, NOW)
    assert result.resolved is False
    assert result.iso is None
    assert result.note


def test_timezone_is_respected() -> None:
    utc_now = datetime(2026, 10, 5, 14, 30, tzinfo=ZoneInfo("UTC"))
    london = normalise("tomorrow", utc_now, "Europe/London")
    assert london.iso.startswith("2026-10-06T09:00")
    assert "+01:00" in london.iso or "+00:00" in london.iso


def test_an_unknown_timezone_falls_back_rather_than_crashing() -> None:
    assert normalise("tomorrow", NOW, "Mars/Olympus_Mons").resolved is True


def test_normalisation_is_pure() -> None:
    """Same inputs, same output -- the trace must be reproducible."""
    assert normalise("next Friday", NOW).iso == normalise("next Friday", NOW).iso
