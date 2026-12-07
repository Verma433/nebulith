from typing import Any, cast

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
        return ValidationReport(valid=False, issues=issues_of(exc.issues))
    return ValidationReport(
        valid=result.job is not None and result.ok, issues=issues_of(result.issues)
    )


def accepted_job(spec: dict[str, Any] | str, target: str | None = None) -> TrainingJob:
    """A valid job; a given target replaces resources.target, so the rules see where it runs."""
    data = _as_mapping(spec)
    if target is not None:
        raw = data.get("resources")
        resources = cast("dict[str, Any]", raw) if isinstance(raw, dict) else {}
        data = data | {"resources": resources | {"target": target}}
    try:
        result = validate_spec(data)
    except SpecValidationError as exc:
        raise SpecRejectedError(issues_of(exc.issues)) from exc
    if result.job is None or not result.ok:
        raise SpecRejectedError(issues_of(result.errors))
    return result.job


def _as_mapping(spec: dict[str, Any] | str) -> dict[str, Any]:
    return read_yaml(spec) if isinstance(spec, str) else spec


def issues_of(issues: tuple[SpecIssue, ...]) -> list[Issue]:
    return [Issue.of(issue) for issue in issues]
