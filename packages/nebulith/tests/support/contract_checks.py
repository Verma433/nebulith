"""Backward-compatibility checks of the 1.x contracts against their snapshots (ADR-0030).

Run as a script to write the current contracts into a snapshot folder:

    python packages/nebulith/tests/support/contract_checks.py packages/nebulith/tests/contracts/v1.1
"""

import dataclasses
import enum
import inspect
import json
import sys
import tomllib
from pathlib import Path
from typing import Any, cast

import nebulith.plugins as sdk
from nebulith.server.openapi import openapi_document
from nebulith.spec import job_spec_schema

Schema = dict[str, Any]
PACKAGE = Path(__file__).resolve().parents[2]
SPEC = "job-spec.schema.json"
API = "openapi.json"
PLUGINS = "plugins.json"
_LOWER = ("minimum", "exclusiveMinimum", "minLength", "minItems", "minProperties")
_UPPER = ("maximum", "exclusiveMaximum", "maxLength", "maxItems", "maxProperties")


def current() -> dict[str, Any]:
    return {SPEC: job_spec_schema(), API: openapi_document(), PLUGINS: plugin_surface()}


def plugin_surface() -> dict[str, Any]:
    """The public names of the plugin SDK, with signatures, fields and members."""
    surface: dict[str, Any] = {}
    for name in sorted(sdk.__all__):
        value: object = getattr(sdk, name)
        if isinstance(value, type) and dataclasses.is_dataclass(value):
            fields = [field.name for field in dataclasses.fields(value)]
            surface[name] = {"kind": "dataclass", "fields": fields}
        elif isinstance(value, type) and issubclass(value, enum.Enum):
            members = [str(member.value) for member in cast(type[enum.Enum], value)]
            surface[name] = {"kind": "enum", "members": members}
        elif isinstance(value, type):
            methods = {
                attribute: str(inspect.signature(member))
                for attribute, member in vars(value).items()
                if callable(member) and not attribute.startswith("_")
            }
            surface[name] = {"kind": "class", "methods": methods}
        elif callable(value):
            surface[name] = {"kind": "function", "signature": str(inspect.signature(value))}
        elif isinstance(value, frozenset | set):
            surface[name] = {"kind": "values", "values": sorted(str(item) for item in value)}
        else:
            surface[name] = {"kind": "value", "value": value}
    return surface


class _Walker:
    """Compares an old JSON Schema with a new one; each method records what the new one breaks."""

    def __init__(self, old_root: Schema, new_root: Schema, seen: set[tuple[int, int, str]]) -> None:
        self.old_root = old_root
        self.new_root = new_root
        self.seen = seen
        self.problems: list[str] = []

    def accepts(self, old: Schema, new: Schema, path: str) -> None:
        """The new schema accepts every value the old one accepted."""
        old, new = _resolve(old, self.old_root), _resolve(new, self.new_root)
        if not new or self._visited(old, new, "in"):
            return
        if len(_variants(old)) > 1 or len(_variants(new)) > 1:
            self._union(old, new, path, "accepts")
            return
        self._scalar(old, new, path)
        old_properties: Schema = old.get("properties", {})
        new_properties: Schema = new.get("properties", {})
        for name, schema in old_properties.items():
            if name in new_properties:
                self.accepts(schema, new_properties[name], f"{path}.{name}")
            else:
                self._report(f"{path}.{name}", "was removed")
        added = set(new.get("required", [])) - set(old.get("required", []))
        if added:
            self._report(path, f"now requires {sorted(added)}")
        self._children(old, new, path, self.accepts)

    def _scalar(self, old: Schema, new: Schema, path: str) -> None:
        old_types, new_types = _types(old), _types(new)
        if "number" in new_types:
            new_types |= {"integer"}
        if old_types and new_types and not old_types <= new_types:
            self._report(path, f"accepts {sorted(new_types)} instead of {sorted(old_types)}")
        old_values, new_values = _values(old), _values(new)
        if new_values is not None and old_values is None:
            self._report(path, "is now limited to fixed values")
        elif new_values is not None and old_values is not None:
            missing = [value for value in old_values if value not in new_values]
            if missing:
                self._report(path, f"no longer accepts {missing}")
        for key in _LOWER:
            if key in new and (key not in old or new[key] > old[key]):
                self._report(path, f"{key} raised to {new[key]}")
        for key in _UPPER:
            if key in new and (key not in old or new[key] < old[key]):
                self._report(path, f"{key} lowered to {new[key]}")

    def keeps(self, old: Schema, new: Schema, path: str) -> None:
        """The new schema still produces every field the old one produced."""
        old, new = _resolve(old, self.old_root), _resolve(new, self.new_root)
        if self._visited(old, new, "out"):
            return
        if len(_variants(old)) > 1 or len(_variants(new)) > 1:
            self._union(old, new, path, "keeps")
            return
        new_properties: Schema = new.get("properties", {})
        for name, schema in old.get("properties", {}).items():
            if name in new_properties:
                self.keeps(schema, new_properties[name], f"{path}.{name}")
            else:
                self._report(f"{path}.{name}", "was removed")
        self._children(old, new, path, self.keeps)

    def _children(self, old: Schema, new: Schema, path: str, compare: Any) -> None:
        if isinstance(old.get("items"), dict) and isinstance(new.get("items"), dict):
            compare(old["items"], new["items"], f"{path}[]")
        old_values, new_values = old.get("additionalProperties"), new.get("additionalProperties")
        if isinstance(old_values, dict) and isinstance(new_values, dict):
            compare(old_values, new_values, f"{path}.*")

    def _union(self, old: Schema, new: Schema, path: str, mode: str) -> None:
        for variant in _variants(old):
            trials = [self._trial(variant, candidate, path, mode) for candidate in _variants(new)]
            if all(trials):
                closest = min(trials, key=len)
                self._report(path, f"lost a variant ({closest[0]})")

    def _trial(self, old: Schema, new: Schema, path: str, mode: str) -> list[str]:
        child = _Walker(self.old_root, self.new_root, set(self.seen))
        getattr(child, mode)(old, new, path)
        return child.problems

    def _visited(self, old: Schema, new: Schema, mode: str) -> bool:
        key = (id(old), id(new), mode)
        if key in self.seen:
            return True
        self.seen.add(key)
        return False

    def _report(self, path: str, message: str) -> None:
        self.problems.append(f"{path} {message}")


def _resolve(schema: Schema, root: Schema) -> Schema:
    while "$ref" in schema:
        node: Any = root
        for part in schema["$ref"].removeprefix("#/").split("/"):
            node = node[part]
        siblings = {key: value for key, value in schema.items() if key != "$ref"}
        schema = cast(Schema, node) | siblings if siblings else cast(Schema, node)
    return schema


def _variants(schema: Schema) -> list[Schema]:
    variants = schema.get("oneOf") or schema.get("anyOf")
    return list(variants) if variants else [schema]


def _types(schema: Schema) -> set[str]:
    kind = schema.get("type")
    if kind is None:
        return set()
    return {kind} if isinstance(kind, str) else set(kind)


def _values(schema: Schema) -> list[Any] | None:
    if "const" in schema:
        return [schema["const"]]
    return schema.get("enum")


def spec_problems(old: Schema, new: Schema) -> list[str]:
    walker = _Walker(old, new, set())
    walker.accepts(old, new, "spec")
    return walker.problems


def api_problems(old: Schema, new: Schema) -> list[str]:
    walker = _Walker(old, new, set())
    for route, methods in old["paths"].items():
        current = new["paths"].get(route, {})
        for method, operation in methods.items():
            label = f"{method.upper()} {route}"
            replacement = current.get(method)
            if replacement is None:
                walker.problems.append(f"{label} was removed")
                continue
            _compare_operation(walker, label, operation, replacement)
    return walker.problems


def _compare_operation(walker: _Walker, label: str, old: Schema, new: Schema) -> None:
    before = {(item["in"], item["name"]): item for item in old.get("parameters", [])}
    for parameter in new.get("parameters", []):
        key = (parameter["in"], parameter["name"])
        previous = before.get(key)
        if previous is None:
            if parameter.get("required"):
                walker.problems.append(f"{label} requires the new parameter {key[1]}")
            continue
        walker.accepts(previous.get("schema", {}), parameter.get("schema", {}), f"{label} {key[1]}")
    old_body, new_body = _json_schema(old.get("requestBody")), _json_schema(new.get("requestBody"))
    if old_body is not None and new_body is not None:
        walker.accepts(old_body, new_body, f"{label} body")
    elif new_body is not None and new.get("requestBody", {}).get("required"):
        walker.problems.append(f"{label} requires a body")
    for status, response in old.get("responses", {}).items():
        if not status.startswith("2"):
            continue
        replacement = new.get("responses", {}).get(status)
        if replacement is None:
            walker.problems.append(f"{label} no longer answers {status}")
            continue
        old_schema, new_schema = _json_schema(response), _json_schema(replacement)
        if old_schema is not None and new_schema is not None:
            walker.keeps(old_schema, new_schema, f"{label} {status}")


def _json_schema(part: Schema | None) -> Schema | None:
    if not part:
        return None
    return part.get("content", {}).get("application/json", {}).get("schema")


def plugin_problems(old: Schema, new: Schema) -> list[str]:
    problems: list[str] = []
    for name, entry in old.items():
        replacement = new.get(name)
        if replacement is None or replacement["kind"] != entry["kind"]:
            problems.append(f"nebulith.plugins.{name} was removed or changed kind")
            continue
        match entry["kind"]:
            case "dataclass" | "enum" | "values":
                key = {"dataclass": "fields", "enum": "members", "values": "values"}[entry["kind"]]
                lost = [item for item in entry[key] if item not in replacement[key]]
                if lost:
                    problems.append(f"nebulith.plugins.{name} lost {lost}")
            case "class":
                for method, signature in entry["methods"].items():
                    if replacement["methods"].get(method) != signature:
                        problems.append(f"nebulith.plugins.{name}.{method}{signature} changed")
            case "function":
                if replacement["signature"] != entry["signature"]:
                    problems.append(f"nebulith.plugins.{name}{entry['signature']} changed")
            case _:
                if replacement["value"] != entry["value"]:
                    problems.append(f"nebulith.plugins.{name} changed from {entry['value']!r}")
    return problems


def write(folder: Path) -> None:
    documents = current()
    project = tomllib.loads((PACKAGE / "pyproject.toml").read_text(encoding="utf-8"))
    documents[API]["info"]["version"] = project["project"]["version"]
    folder.mkdir(parents=True, exist_ok=True)
    for name, document in documents.items():
        text = json.dumps(document, indent=2, ensure_ascii=False) + "\n"
        (folder / name).write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    write(Path(sys.argv[1]))
