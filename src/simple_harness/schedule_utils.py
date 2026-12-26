"""Small, dependency-free parser for five-field cron expressions."""

from __future__ import annotations

from datetime import datetime

FIELD_SPECS = (
    (0, 59, "minute"),
    (0, 23, "hour"),
    (1, 31, "day of month"),
    (1, 12, "month"),
    (0, 7, "day of week"),
)


def _parse_field(expression: str, minimum: int, maximum: int, label: str) -> tuple[set[int], bool]:
    values: set[int] = set()
    is_wildcard = expression == "*"
    for item in expression.split(","):
        if not item:
            raise ValueError(f"Empty item in cron {label} field.")
        base, slash, step_text = item.partition("/")
        if slash:
            try:
                step = int(step_text)
            except ValueError as exc:
                raise ValueError(f"Invalid step in cron {label} field.") from exc
            if step < 1:
                raise ValueError(f"Cron {label} step must be at least 1.")
        else:
            step = 1

        if base == "*":
            start, end = minimum, maximum
        elif "-" in base:
            pieces = base.split("-", maxsplit=1)
            try:
                start, end = int(pieces[0]), int(pieces[1])
            except ValueError as exc:
                raise ValueError(f"Invalid range in cron {label} field.") from exc
        else:
            try:
                start = int(base)
            except ValueError as exc:
                raise ValueError(f"Invalid value in cron {label} field.") from exc
            end = maximum if slash else start

        if start < minimum or end > maximum or start > end:
            raise ValueError(f"Cron {label} values must be between {minimum} and {maximum}.")
        values.update(range(start, end + 1, step))

    if not values:
        raise ValueError(f"Cron {label} field cannot be empty.")
    if label == "day of week" and 7 in values:
        values.discard(7)
        values.add(0)
    return values, is_wildcard


def parse_cron(expression: str) -> tuple[tuple[set[int], bool], ...]:
    """Parse the supported five-field cron syntax, raising ValueError if invalid."""
    fields = expression.split()
    if len(fields) != 5:
        raise ValueError("Cron expression must have five fields: minute hour day month weekday.")
    return tuple(
        _parse_field(field, minimum, maximum, label)
        for field, (minimum, maximum, label) in zip(fields, FIELD_SPECS, strict=True)
    )


def cron_matches(expression: str, when: datetime) -> bool:
    """Return whether a local datetime matches a five-field cron expression."""
    minute, hour, day, month, weekday = parse_cron(expression)
    day_of_week = (when.weekday() + 1) % 7  # cron: Sunday=0 (also accepts 7)
    matches = (
        when.minute in minute[0]
        and when.hour in hour[0]
        and when.month in month[0]
    )
    if not matches:
        return False
    cron_dom = when.day in day[0]
    cron_dow = day_of_week in weekday[0]
    if not day[1] and not weekday[1]:
        return cron_dom or cron_dow
    return cron_dom and cron_dow
