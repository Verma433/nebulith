from pathlib import Path
from typing import Any

import pytest

from nebulith.spec import (
    SpecValidationError,
    TrainingJob,
    dumps_spec,
    load_spec,
    loads_spec,
    parse_spec,
    read_yaml,
    validate_spec,
)
from nebulith.spec.model import HubModel
from nebulith.spec.resources import KubernetesScheduler, PbsScheduler, SlurmScheduler
from nebulith.spec.secrets import secret_name
from nebulith.spec.training import AdapterType, Dpo, Sft

EXAMPLES = sorted((Path(__file__).parents[5] / "examples" / "specs").glob("*.yaml"))


def _single_error(data: dict[str, Any]) -> tuple[str, str]:
    result = validate_spec(data)
    assert len(result.errors) == 1, result.errors
    return result.errors[0].path, result.errors[0].code


def test_minimal_spec_gets_defaults(job: TrainingJob) -> None:
    assert isinstance(job.training.objective, Sft)
    assert job.training.adapter.type is AdapterType.LORA
    assert job.resources.target == "local"
    assert job.data.preprocessing.max_seq_length == 2048


def test_objective_accepts_shorthand_and_parameters(spec_data: dict[str, Any]) -> None:
    spec_data["data"]["schema"] = "preference"
    spec_data["training"] = {"objective": {"type": "dpo", "beta": 0.2}}

    objective = parse_spec(spec_data).training.objective

    assert isinstance(objective, Dpo)
    assert objective.beta == 0.2


def test_unknown_field_is_rejected_with_its_path(spec_data: dict[str, Any]) -> None:
    spec_data["training"] = {"hyperparameters": {"learning_rat": 0.1}}

    assert _single_error(spec_data) == ("training.hyperparameters.learning_rat", "extra_forbidden")


def test_union_tags_are_hidden_from_error_paths(spec_data: dict[str, Any]) -> None:
    del spec_data["model"]["id"]

    assert _single_error(spec_data) == ("model.id", "missing")


def test_list_indices_appear_in_error_paths(spec_data: dict[str, Any]) -> None:
    spec_data["data"]["train"][0]["format"] = "xlsx"

    path, _ = _single_error(spec_data)

    assert path == "data.train[0].format"


def test_raw_credentials_are_rejected(spec_data: dict[str, Any]) -> None:
    spec_data["model"]["token"] = "hf_live_token"

    path, _ = _single_error(spec_data)

    assert path == "model.token"
    assert "secret reference" in validate_spec(spec_data).errors[0].message


def test_secret_references_are_accepted(spec_data: dict[str, Any]) -> None:
    spec_data["model"]["token"] = "${secret:hf_token}"

    job = parse_spec(spec_data)

    assert isinstance(job.model, HubModel)
    assert job.model.token is not None
    assert secret_name(job.model.token) == "hf_token"


def test_validation_split_allows_one_strategy(spec_data: dict[str, Any]) -> None:
    spec_data["data"]["validation"] = {
        "split_ratio": 0.1,
        "sources": [{"path": "val.jsonl", "format": "jsonl"}],
    }

    path, _ = _single_error(spec_data)

    assert path == "data.validation"


def test_parse_spec_raises_with_all_errors(spec_data: dict[str, Any]) -> None:
    spec_data["kind"] = "Pipeline"
    spec_data["metadata"]["name"] = "Has Spaces"

    with pytest.raises(SpecValidationError) as error:
        parse_spec(spec_data)

    assert {issue.path for issue in error.value.issues} == {"kind", "metadata.name"}


@pytest.mark.parametrize(
    ("text", "code"),
    [("key: [unclosed", "yaml_syntax"), ("- a list\n- not a mapping", "yaml_structure")],
)
def test_malformed_yaml_is_reported(text: str, code: str) -> None:
    with pytest.raises(SpecValidationError) as error:
        read_yaml(text)

    assert error.value.issues[0].code == code


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_examples_round_trip(path: Path) -> None:
    job = load_spec(path)

    assert loads_spec(dumps_spec(job)) == job
    assert loads_spec(dumps_spec(job, exclude_defaults=True)) == job


def test_examples_are_present() -> None:
    assert len(EXAMPLES) >= 3


def test_dump_puts_discriminators_first(job: TrainingJob) -> None:
    model_section = dumps_spec(job, exclude_defaults=True).split("model:\n", 1)[1]

    assert model_section.lstrip().startswith("source: hf")


@pytest.mark.parametrize(
    ("scheduler", "kind"),
    [
        ({"partition": "gpu"}, SlurmScheduler),
        ({"type": "slurm"}, SlurmScheduler),
        ({"type": "pbs", "queue": "gpu"}, PbsScheduler),
        ({"type": "kubernetes", "volumes": [{"claim": "c", "path": "/c"}]}, KubernetesScheduler),
    ],
)
def test_schedulers_are_told_apart_by_type(
    spec_data: dict[str, Any], scheduler: dict[str, Any], kind: type
) -> None:
    container = {"type": "container", "image": "trainer:1"}
    resources = {"scheduler": scheduler, "environment": container}
    parsed = parse_spec(spec_data | {"resources": resources})

    assert isinstance(parsed.resources.scheduler, kind)
    assert loads_spec(dumps_spec(parsed)) == parsed


def test_an_unknown_scheduler_is_refused(spec_data: dict[str, Any]) -> None:
    path, code = _single_error(spec_data | {"resources": {"scheduler": {"type": "lsf"}}})
    assert (path, code) == ("resources.scheduler", "union_tag_invalid")
