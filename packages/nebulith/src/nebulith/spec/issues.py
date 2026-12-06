from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum


class Severity(StrEnum):
    ERROR = "error"
    WARNING = "warning"


@dataclass(frozen=True, slots=True)
class SpecIssue:
    path: str
    message: str
    code: str
    severity: Severity = Severity.ERROR

    def __str__(self) -> str:
        location = self.path or "<root>"
        return f"{self.severity}: {location}: {self.message}"


class SpecValidationError(ValueError):
    def __init__(self, issues: Iterable[SpecIssue]) -> None:
        self.issues = tuple(issues)
        super().__init__("\n".join(str(issue) for issue in self.issues))
