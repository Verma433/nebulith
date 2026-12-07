import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
from contract_checks import (
    API,
    PLUGINS,
    SPEC,
    api_problems,
    current,
    plugin_problems,
    spec_problems,
)

SNAPSHOTS = sorted((Path(__file__).parents[1] / "contracts").iterdir())

OBJECT: dict[str, Any] = {
    "type": "object",
    "properties": {
        "steps": {"type": "integer", "minimum": 1, "maximum": 100},
        "mode": {"enum": ["fast", "slow"]},
        "note": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "tags": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["steps"],
    "additionalProperties": False,
}


@pytest.fixture(scope="module")
def contracts_now() -> dict[str, Any]:
    return current()


def _load(folder: Path, name: str) -> dict[str, Any]:
    return json.loads((folder / name).read_text(encoding="utf-8"))


def test_1_0_is_frozen() -> None:
    assert [folder.name for folder in SNAPSHOTS][:1] == ["v1.0"]


@pytest.mark.parametrize("folder", SNAPSHOTS, ids=lambda folder: folder.name)
def test_the_job_spec_accepts_every_earlier_spec(
    folder: Path, contracts_now: dict[str, Any]
) -> None:
    assert spec_problems(_load(folder, SPEC), contracts_now[SPEC]) == []


@pytest.mark.parametrize("folder", SNAPSHOTS, ids=lambda folder: folder.name)
def test_the_api_keeps_every_earlier_route_and_field(
    folder: Path, contracts_now: dict[str, Any]
) -> None:
    assert api_problems(_load(folder, API), contracts_now[API]) == []


@pytest.mark.parametrize("folder", SNAPSHOTS, ids=lambda folder: folder.name)
def test_the_plugin_api_keeps_every_earlier_name(
    folder: Path, contracts_now: dict[str, Any]
) -> None:
    assert plugin_problems(_load(folder, PLUGINS), contracts_now[PLUGINS]) == []


def _changed(edit: dict[str, Any]) -> dict[str, Any]:
    schema = deepcopy(OBJECT)
    for path, value in edit.items():
        *parents, last = path.split(".")
        node = schema
        for part in parents:
            node = node[part]
        if value is None:
            del node[last]
        else:
            node[last] = value
    return schema


@pytest.mark.parametrize(
    ("edit", "problem"),
    [
        ({"properties.tags": None}, "spec.tags was removed"),
        ({"required": ["steps", "mode"]}, "spec now requires ['mode']"),
        ({"properties.steps.maximum": 50}, "spec.steps maximum lowered to 50"),
        ({"properties.steps.minimum": 2}, "spec.steps minimum raised to 2"),
        ({"properties.mode.enum": ["fast"]}, "spec.mode no longer accepts ['slow']"),
        ({"properties.note": {"type": "string"}}, "spec.note lost a variant"),
        ({"properties.tags.items": {"type": "integer"}}, "spec.tags[] accepts ['integer']"),
    ],
)
def test_breaking_spec_changes_are_found(edit: dict[str, Any], problem: str) -> None:
    (found,) = spec_problems(OBJECT, _changed(edit))
    assert found.startswith(problem)


def test_additions_and_relaxed_limits_are_compatible() -> None:
    relaxed = _changed(
        {
            "properties.steps.maximum": 1000,
            "properties.mode.enum": ["fast", "slow", "auto"],
            "properties.seed": {"type": "integer", "default": 0},
            "properties.note": {
                "anyOf": [{"type": "string"}, {"type": "null"}, {"type": "integer"}]
            },
        }
    )
    assert spec_problems(OBJECT, relaxed) == []


def test_breaking_api_changes_are_found(contracts_now: dict[str, Any]) -> None:
    old = contracts_now[API]
    new = deepcopy(old)
    del new["paths"]["/api/v1/health"]
    new["components"]["schemas"]["RunOut"]["properties"].pop("status")

    problems = api_problems(old, new)

    assert "GET /api/v1/health was removed" in problems
    assert "POST /api/v1/runs 201.status was removed" in problems


def test_breaking_plugin_changes_are_found(contracts_now: dict[str, Any]) -> None:
    old = contracts_now[PLUGINS]
    new = deepcopy(old)
    new["Scheduler"]["methods"]["poll"] = "(self, job_id: str) -> int | None"
    new["TrainingContext"]["fields"].remove("resume_from")
    new["PLUGIN_API_VERSION"]["value"] = 2

    assert plugin_problems(old, new) == [
        "nebulith.plugins.PLUGIN_API_VERSION changed from 1",
        "nebulith.plugins.Scheduler.poll(self, job_id: str, options: Any) -> int | None changed",
        "nebulith.plugins.TrainingContext lost ['resume_from']",
    ]
