import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from nebulith.spec.data import PiiKind

_PATTERNS: dict[PiiKind, re.Pattern[str]] = {
    PiiKind.EMAIL: re.compile(
        r"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,24}\b"
    ),
    PiiKind.IBAN: re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?\b"),
    PiiKind.CREDIT_CARD: re.compile(r"(?<![\d-])\d(?:[ -]?\d){12,18}(?![\d-])"),
    PiiKind.US_SSN: re.compile(r"(?<![\d-])\d{3}-\d{2}-\d{4}(?![\d-])"),
    PiiKind.IP_ADDRESS: re.compile(
        r"(?<![\w.])(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}"
        r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?![\d.])"
    ),
    PiiKind.PHONE: re.compile(
        r"(?<![\w+])(?:"
        r"\+\d{1,3}[ .-]?(?:\(\d{1,4}\)[ .-]?)?\d{1,4}(?:[ .-]?\d{2,4}){1,4}"
        r"|\(\d{2,4}\)[ .-]?\d{3,4}[ .-]?\d{3,4}"
        r"|\d{3}[.-]\d{3}[.-]\d{4}"
        r")(?!\w)"
    ),
}
_ORDER = (
    PiiKind.EMAIL,
    PiiKind.IBAN,
    PiiKind.CREDIT_CARD,
    PiiKind.US_SSN,
    PiiKind.IP_ADDRESS,
    PiiKind.PHONE,
)
_PHONE_DIGITS = range(8, 16)


@dataclass(frozen=True, slots=True)
class PiiMatch:
    kind: PiiKind
    start: int
    end: int


def find_pii(text: str, kinds: Iterable[PiiKind]) -> list[PiiMatch]:
    """Non-overlapping matches in text order; earlier kinds in _ORDER win overlaps."""
    wanted = set(kinds)
    taken: list[PiiMatch] = []
    for kind in _ORDER:
        if kind not in wanted:
            continue
        for found in _PATTERNS[kind].finditer(text):
            match = PiiMatch(kind, found.start(), found.end())
            if _CHECKS[kind](found.group()) and not _overlaps(match, taken):
                taken.append(match)
    return sorted(taken, key=lambda match: match.start)


def redact_text(text: str, kinds: Iterable[PiiKind], placeholder: str) -> tuple[str, Counter[str]]:
    counts: Counter[str] = Counter()
    pieces: list[str] = []
    position = 0
    for match in find_pii(text, kinds):
        pieces += [text[position : match.start], placeholder.replace("{kind}", match.kind.upper())]
        position = match.end
        counts[match.kind.value] += 1
    if not counts:
        return text, counts
    return "".join([*pieces, text[position:]]), counts


def redact_value(
    value: Any, kinds: Iterable[PiiKind], placeholder: str
) -> tuple[Any, Counter[str]]:
    """Redacts every string in a sample, also inside message lists and nested records."""
    kinds = tuple(kinds)
    counts: Counter[str] = Counter()

    def walk(item: Any) -> Any:
        if isinstance(item, str):
            redacted, found = redact_text(item, kinds, placeholder)
            counts.update(found)
            return redacted
        if isinstance(item, Mapping):
            mapping: Mapping[str, Any] = item  # pyright: ignore[reportUnknownVariableType]
            return {key: walk(element) for key, element in mapping.items()}
        if isinstance(item, list):
            return [walk(element) for element in item]  # pyright: ignore[reportUnknownVariableType]
        return item

    return walk(value), counts


def count_pii(
    rows: Iterable[Mapping[str, Any]], kinds: Iterable[PiiKind]
) -> tuple[int, Counter[str]]:
    """Rows with any match, and matches per kind."""
    kinds = tuple(kinds)
    affected = 0
    totals: Counter[str] = Counter()
    for row in rows:
        _redacted, found = redact_value(dict(row), kinds, "")
        affected += bool(found)
        totals.update(found)
    return affected, totals


def _overlaps(match: PiiMatch, taken: list[PiiMatch]) -> bool:
    return any(match.start < other.end and other.start < match.end for other in taken)


def _luhn(text: str) -> bool:
    digits = [int(character) for character in text if character.isdigit()]
    if not 13 <= len(digits) <= 19 or len(set(digits)) == 1:
        return False
    total = 0
    for index, digit in enumerate(reversed(digits)):
        doubled = digit * 2 if index % 2 else digit
        total += doubled - 9 if doubled > 9 else doubled
    return total % 10 == 0


def _iban(text: str) -> bool:
    compact = text.replace(" ", "")
    if not 15 <= len(compact) <= 34:
        return False
    rotated = compact[4:] + compact[:4]
    number = "".join(str(int(character, 36)) for character in rotated)
    return int(number) % 97 == 1


def _ssn(text: str) -> bool:
    area, group, serial = text.split("-")
    return (
        area not in {"000", "666"}
        and not area.startswith("9")
        and group != "00"
        and serial != "0000"
    )


def _phone(text: str) -> bool:
    return sum(character.isdigit() for character in text) in _PHONE_DIGITS


def _always(_text: str) -> bool:
    return True


_CHECKS: dict[PiiKind, Callable[[str], bool]] = {
    PiiKind.EMAIL: _always,
    PiiKind.IBAN: _iban,
    PiiKind.CREDIT_CARD: _luhn,
    PiiKind.US_SSN: _ssn,
    PiiKind.IP_ADDRESS: _always,
    PiiKind.PHONE: _phone,
}
