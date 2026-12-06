from typing import Any

from nebulith.protocol import Issue
from nebulith.server.schemas import ValidationReport
from nebulith.spec import SpecIssue, SpecValidationError, TrainingJob, read_yaml, validate_spec


class SpecRejectedError(ValueError):
    def __init__(self, issues: list[Issue]) -> None:
        self.issues = issues
        super().__init__("; ".join(f"{issue.path}: {issue.message}" for issue in issues))


def validation_report(spec: dict[str, Any] | str) -> ValidationReport:
    try:
        result = validate_spec(_as_mapping(spec))
    except SpecValidationError as exc:
        return ValidationReport(valid=False, issues=_issues(exc.issues))
    return ValidationReport(
        valid=result.job is not None and result.ok, issues=_issues(result.issues)
    )


def accepted_job(spec: dict[str, Any] | str) -> TrainingJob:
    try:
        result = validate_spec(_as_mapping(spec))
    except SpecValidationError as exc:
        raise SpecRejectedError(_issues(exc.issues)) from exc
    if result.job is None or not result.ok:
        raise SpecRejectedError(_issues(result.errors))
    return result.job


def _as_mapping(spec: dict[str, Any] | str) -> dict[str, Any]:
    return read_yaml(spec) if isinstance(spec, str) else spec


def _issues(issues: tuple[SpecIssue, ...]) -> list[Issue]:
    return [Issue.of(issue) for issue in issues]
