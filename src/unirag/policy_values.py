from __future__ import annotations

import re
from datetime import date


MONTHS = {name: i for i, name in enumerate((
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
), 1)}
DATE = re.compile(
    rf"\b({'|'.join(MONTHS)})\s+(\d{{1,2}}),?\s+(\d{{4}})\b"
    r"(?:\s+(?:at\s+)?(?:(\d{1,2})(?::(\d{2}))?\s*([ap])\.?m\.?|(?P<noon>noon)))?",
    re.I,
)
QUANTITY = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:semester hours?|credits?|q-drops?|gpa)\b", re.I)


def policy_values(text: str, kind: str | None) -> tuple[str, ...]:
    """Read comparable values from English calendar entries or numeric rule passages."""
    if kind == "date":
        values = []
        for match in DATE.finditer(text):
            month, day, year, hour, minutes, meridiem, noon = match.groups()
            try:
                value = date(int(year), MONTHS[month.lower()], int(day)).isoformat()
            except ValueError:
                continue
            if hour:
                value += f"T{int(hour) % 12 + (12 if meridiem.lower() == 'p' else 0):02}:{int(minutes or 0):02}"
            elif noon:
                value += "T12:00"
            values.append(value)
        return tuple(sorted(set(values)))
    if kind == "quantity":
        return tuple(sorted({str(float(value)) for value in QUANTITY.findall(text)}))
    return ()
