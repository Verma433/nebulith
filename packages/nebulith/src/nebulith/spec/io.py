from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Any, cast

from pydantic import ValidationError
from pydantic_core import ErrorDetails
from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

from nebulith.spec.issues import Severity, SpecIssue, SpecValidationError
from nebulith.spec.job import TrainingJob
from nebulith.spec.rules import check

_DISCRIMINATORS = ("source", "type")

_FRIENDLY_MESSAGES = {
    "extra_forbidden": "unknown field",
    "missing": "required field is missing",
}


@dataclass(frozen=True, slots=True)
class ValidationResult:
    job: TrainingJob | None
    issues: tuple[SpecIssue, ...]

    @property
    def errors(self) -> tuple[SpecIssue, ...]:
        return tuple(i for i in self.issues if i.severity is Severity.ERROR)

    @property
    def warnings(self) -> tuple[SpecIssue, ...]:
        return tuple(i for i in self.issues if i.severity is Severity.WARNING)

    @property
    def ok(self) -> bool:
        return self.job is not None and not self.errors


def validate_spec(data: Mapping[str, Any]) -> ValidationResult:
    try:
        job = TrainingJob.model_validate(data)
    except ValidationError as exc:
        return ValidationResult(None, tuple(_to_issue(e, data) for e in exc.errors()))
    return ValidationResult(job, tuple(check(job)))


def parse_spec(data: Mapping[str, Any]) -> TrainingJob:
    result = validate_spec(data)
    if result.job is None or result.errors:
        raise SpecValidationError(result.errors)
    return result.job


def read_yaml(text: str) -> dict[str, Any]:
    try:
        loaded: object = _yaml().load(text)  # pyright: ignore[reportUnknownMemberType]
    except YAMLError as exc:
        raise SpecValidationError([SpecIssue("", f"invalid YAML: {exc}", "yaml_syntax")]) from exc
    if not isinstance(loaded, dict):
        raise SpecValidationError([SpecIssue("", "document must be a mapping", "yaml_structure")])
    return {str(key): value for key, value in cast(dict[object, Any], loaded).items()}


def loads_spec(text: str) -> TrainingJob:
    return parse_spec(read_yaml(text))


def load_spec(path: Path) -> TrainingJob:
    return loads_spec(path.read_text(encoding="utf-8"))


def dumps_spec(job: TrainingJob, *, exclude_defaults: bool = False) -> str:
    return dump_yaml(job.model_dump(mode="json", by_alias=True, exclude_defaults=exclude_defaults))


def dump_yaml(data: Mapping[str, Any]) -> str:
    buffer = StringIO()
    _yaml().dump(_discriminators_first(dict(data)), buffer)  # pyright: ignore[reportUnknownMemberType]
    return buffer.getvalue()


def _discriminators_first(node: object) -> object:
    if isinstance(node, list):
        return [_discriminators_first(item) for item in cast(list[object], node)]
    if not isinstance(node, dict):
        return node
    items = {k: _discriminators_first(v) for k, v in cast(dict[str, object], node).items()}
    leading = {k: items.pop(k) for k in _DISCRIMINATORS if k in items}
    return leading | items


def _yaml() -> YAML:
    yaml = YAML(typ="safe", pure=True)
    yaml.default_flow_style = False
    yaml.sort_base_mapping_type_on_output = False  # pyright: ignore[reportAttributeAccessIssue]
    return yaml


def _to_issue(error: ErrorDetails, data: Mapping[str, Any]) -> SpecIssue:
    message = _FRIENDLY_MESSAGES.get(error["type"], error["msg"].removeprefix("Value error, "))
    return SpecIssue(_format_location(error["loc"], error["type"], data), message, error["type"])


def _format_location(loc: Sequence[str | int], error_type: str, data: Mapping[str, Any]) -> str:
    path = ""
    node: object = data
    last = len(loc) - 1
    for position, key in enumerate(loc):
        if isinstance(key, int):
            path += f"[{key}]"
            items = cast(list[object], node) if isinstance(node, list) else []
            node = items[key] if key < len(items) else None
            continue
        if not isinstance(node, Mapping):
            continue
        mapping = cast(Mapping[str, object], node)
        missing_leaf = position == last and error_type == "missing"
        if key not in mapping and not missing_leaf:
            continue
        path = f"{path}.{key}" if path else key
        node = mapping.get(key)
    return path
