from typing import Any

import pytest

from nebulith.spec import Severity, TrainingJob, with_changes
from nebulith.spec.rules import check

TINY_CONFIG = {"source": "config", "config": "/models/tiny/config.json"}


@pytest.mark.parametrize(
    ("changes", "path", "code"),
    [
        ({"training.objective": "dpo"}, "data.schema", "schema_mismatch"),
        ({"training.objective": "kto"}, "data.schema", "schema_mismatch"),
        ({"training.objective": "continued_pretrain"}, "data.schema", "schema_mismatch"),
        ({"data.schema": "preference"}, "data.schema", "schema_mismatch"),
        (
            {"data.train": [{"path": "a", "format": "jsonl", "columns": {"text": "body"}}]},
            "data.train[0].columns.text",
            "unknown_column_mapping",
        ),
        (
            {
                "data.schema": "text",
                "training.objective": "continued_pretrain",
                "data.preprocessing.completion_only_loss": True,
            },
            "data.preprocessing.completion_only_loss",
            "invalid_option",
        ),
        (
            {
                "data.schema": "text",
                "training.objective": "pretrain",
                "training.adapter.type": "none",
            },
            "model.source",
            "conflict",
        ),
        ({"model": TINY_CONFIG, "training.adapter.type": "none"}, "training.objective", "conflict"),
        (
            {"model.quantization.method": "bitsandbytes", "training.adapter.type": "none"},
            "model.quantization.method",
            "conflict",
        ),
        ({"training.precision": "fp16"}, "training.precision", "conflict"),
        ({"model.dtype": "float16"}, "training.precision", "conflict"),
        (
            {"resources.gpus_per_node": 4, "resources.distribution": "none"},
            "resources.distribution",
            "conflict",
        ),
        (
            {"resources.gpus_per_node": 0, "resources.distribution": "fsdp"},
            "resources.distribution",
            "conflict",
        ),
        ({"resources.fsdp": {"sharding": "full_shard"}}, "resources.fsdp", "unused_section"),
        (
            {
                "resources.distribution": "deepspeed",
                "resources.deepspeed": {"stage": 2, "offload_parameters": True},
            },
            "resources.deepspeed.offload_parameters",
            "conflict",
        ),
        ({"resources.nodes": 2}, "resources.nodes", "conflict"),
        ({"evaluation.strategy": "steps"}, "evaluation.strategy", "missing_dependency"),
        (
            {"checkpointing.keep_best": {"metric": "eval_loss"}},
            "checkpointing.keep_best.metric",
            "missing_dependency",
        ),
        (
            {"training.adapter.type": "none", "output.exports": [{"type": "merged"}]},
            "output.exports[0].type",
            "conflict",
        ),
    ],
)
def test_rule_reports_conflict(
    job: TrainingJob, changes: dict[str, Any], path: str, code: str
) -> None:
    issues = check(with_changes(job, changes))

    assert (path, code) in {(issue.path, issue.code) for issue in issues}


def test_valid_spec_has_no_issues(job: TrainingJob) -> None:
    assert check(job) == []


def test_pretraining_from_config_is_consistent(job: TrainingJob) -> None:
    pretraining = with_changes(
        job,
        {
            "model": TINY_CONFIG,
            "tokenizer.path": "/models/tiny",
            "data.schema": "text",
            "training.objective": "pretrain",
            "training.adapter.type": "none",
        },
    )

    assert check(pretraining) == []


def test_pretraining_from_config_needs_a_tokenizer(job: TrainingJob) -> None:
    pretraining = with_changes(
        job,
        {
            "model": TINY_CONFIG,
            "data.schema": "text",
            "training.objective": "pretrain",
            "training.adapter.type": "none",
        },
    )

    assert [(issue.path, issue.code) for issue in check(pretraining)] == [
        ("tokenizer.path", "missing_dependency")
    ]


def test_hub_kernels_is_a_warning(job: TrainingJob) -> None:
    issues = check(with_changes(job, {"model.hub_kernels": True}))

    assert [(issue.path, issue.severity) for issue in issues] == [
        ("model.hub_kernels", Severity.WARNING)
    ]


def test_remote_code_is_a_warning_not_an_error(job: TrainingJob) -> None:
    issues = check(with_changes(job, {"model.trust_remote_code": True}))

    assert [issue.severity for issue in issues] == [Severity.WARNING]
