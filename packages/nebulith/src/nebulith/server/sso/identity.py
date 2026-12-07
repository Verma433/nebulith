from collections.abc import Iterable
from dataclasses import dataclass, field


class SsoError(RuntimeError):
    """Single sign-on failed; the message is safe to show to the user."""


@dataclass(frozen=True, slots=True)
class ExternalIdentity:
    provider: str
    subject: str
    username: str
    display_name: str = ""
    groups: frozenset[str] = field(default_factory=frozenset[str])


def group_names(values: Iterable[str]) -> frozenset[str]:
    """Group values as given, case-folded, plus the CN of distinguished names."""
    names: set[str] = set()
    for value in values:
        folded = value.strip().casefold()
        if not folded:
            continue
        names.add(folded)
        first = folded.split(",", 1)[0]
        if first.startswith("cn="):
            names.add(first.removeprefix("cn=").strip())
    return frozenset(names)
