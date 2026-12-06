from typing import Any

import pytest

from nebulith.spec import TrainingJob, job_spec_schema, with_changes


@pytest.fixture(scope="module")
def schema() -> dict[str, Any]:
    return job_spec_schema()


def test_schema_declares_dialect_and_identity(schema: dict[str, Any]) -> None:
    assert schema["$schema"].endswith("2020-12/schema")
    assert schema["$id"] == "urn:nebulith:v1:training-job"


def test_schema_uses_yaml_field_names(schema: dict[str, Any]) -> None:
    assert "apiVersion" in schema["properties"]
    assert "schema" in schema["$defs"]["DataConfig"]["properties"]


def test_every_parameter_is_documented(schema: dict[str, Any]) -> None:
    undocumented = [
        f"{name}.{field}"
        for name, definition in schema["$defs"].items()
        for field, spec in definition.get("properties", {}).items()
        if "description" not in spec
    ]

    assert undocumented == []


def test_parameters_link_to_upstream_docs(schema: dict[str, Any]) -> None:
    learning_rate = schema["$defs"]["Hyperparameters"]["properties"]["learning_rate"]

    assert learning_rate["docs"].startswith("https://huggingface.co/docs/transformers")
    assert learning_rate["exclusiveMinimum"] == 0


def test_with_changes_creates_new_job(job: TrainingJob) -> None:
    changed = with_changes(job, {"training.hyperparameters.learning_rate": 1e-5})

    assert changed.training.hyperparameters.learning_rate == 1e-5
    assert job.training.hyperparameters.learning_rate == 2e-4


def test_schema_publishes_factory_defaults_of_unions_and_lists() -> None:
    definitions = job_spec_schema()["$defs"]

    assert definitions["Training"]["properties"]["objective"]["default"] == {"type": "sft"}
    assert definitions["Resources"]["properties"]["environment"]["default"] == {"type": "managed"}
    assert definitions["Metadata"]["properties"]["tags"]["default"] == []
    assert "default" not in job_spec_schema()["properties"]["training"]
