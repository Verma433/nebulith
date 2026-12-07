import tomllib
from pathlib import Path
from typing import Any

import pytest

from nebulith.events import NullSink
from nebulith.plugins import Group, TrainingContext, check, load
from nebulith.plugins.engines.megatron import (
    MegatronOptions,
    megatron_arguments,
    model_arguments,
    parse_megatron_line,
)
from nebulith.plugins.engines.torchtitan import (
    TorchTitanOptions,
    parse_torchtitan_line,
    toml_document,
    torchtitan_config,
)
from nebulith.spec import Severity, TrainingJob, with_changes

LLAMA = {
    "model_type": "llama",
    "hidden_size": 256,
    "intermediate_size": 688,
    "num_hidden_layers": 4,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "max_position_embeddings": 2048,
    "vocab_size": 32000,
}

PRETRAIN = {
    "model": {"source": "config", "config": LLAMA},
    "tokenizer.path": "/models/tokenizer",
    "data.schema": "text",
    "data.train": [{"path": "/data/corpus", "format": "text"}],
    "training.objective": "pretrain",
    "training.adapter": {"type": "none"},
    "training.hyperparameters.max_steps": 100,
    "training.hyperparameters.per_device_batch_size": 4,
    "training.hyperparameters.gradient_accumulation_steps": 2,
    "training.hyperparameters.warmup_steps": 10,
    "resources.gpus_per_node": 8,
    "resources.distribution": "fsdp",
    "checkpointing.strategy": "steps",
    "checkpointing.every": 25,
    "checkpointing.keep_last": 3,
}


def _context(job: TrainingJob, options: Any, tmp_path: Path) -> TrainingContext:
    return TrainingContext(
        job=job,
        options=options,
        run_directory=tmp_path,
        checkpoints=tmp_path / "checkpoints",
        artifacts=tmp_path / "artifacts",
        resume_from=None,
        events=NullSink(),
    )


def _titan(job: TrainingJob, options: dict[str, Any]) -> TrainingJob:
    return with_changes(
        job, PRETRAIN | {"training.engine": "torchtitan", "training.engine_options": options}
    )


def test_torchtitan_config_follows_the_spec(job: TrainingJob, tmp_path: Path) -> None:
    options = TorchTitanOptions(
        flavor="debugmodel", tensor_parallel_degree=2, config={"training": {"dataset": "c4_test"}}
    )
    spec = _titan(job, options.model_dump())

    config = tomllib.loads(
        toml_document(torchtitan_config(_context(spec, options, tmp_path), options))
    )

    assert config["job"]["dump_folder"] == str(tmp_path)
    assert config["model"] == {
        "name": "llama3",
        "flavor": "debugmodel",
        "hf_assets_path": "/models/tokenizer",
    }
    assert config["training"]["steps"] == 100
    assert config["training"]["local_batch_size"] == 4
    assert config["training"]["global_batch_size"] == 4 * 2 * 4
    assert config["training"]["dataset"] == "c4_test"
    assert config["training"]["dataset_path"] == "/data/corpus"
    assert config["lr_scheduler"] == {"warmup_steps": 10}
    assert config["checkpoint"]["folder"] == "checkpoints"
    assert config["checkpoint"]["interval"] == 25
    assert config["checkpoint"]["keep_latest_k"] == 3
    assert config["parallelism"]["tensor_parallel_degree"] == 2


def test_torchtitan_log_lines_become_metrics() -> None:
    line = (
        "step: 10  loss:  7.1234  grad_norm:  1.5000  memory:  2.34GiB(5.12%)  "
        "tps: 12,345  tflops: 45.60  mfu: 12.30%"
    )
    assert parse_torchtitan_line(line) == (
        10,
        {
            "loss": 7.1234,
            "grad_norm": 1.5,
            "gpu_memory_gib": 2.34,
            "tokens_per_second": 12345.0,
            "tflops": 45.6,
            "mfu_percent": 12.3,
        },
    )
    assert parse_torchtitan_line("Building llama3 debugmodel with step: 3") is None


@pytest.mark.parametrize(
    ("changes", "path"),
    [
        ({"training.objective": "sft", "data.schema": "chat"}, "training.objective"),
        ({"training.hyperparameters.max_steps": None}, "training.hyperparameters.max_steps"),
        ({"training.precision": "fp16"}, "training.precision"),
        ({"tokenizer.path": None}, "tokenizer.path"),
        ({"data.validation.split_ratio": 0.1}, "data.train"),
        ({"resources.distribution": "deepspeed"}, "resources.distribution"),
    ],
)
def test_torchtitan_refuses_what_it_cannot_train(
    job: TrainingJob, changes: dict[str, Any], path: str
) -> None:
    spec = with_changes(_titan(job, {"flavor": "8B"}), changes)
    errors = {issue.path for issue in check(spec) if issue.severity is Severity.ERROR}
    assert path in errors


def test_torchtitan_warns_that_the_model_config_is_unused(job: TrainingJob) -> None:
    issues = check(_titan(job, {"flavor": "8B"}))
    assert [(i.path, i.severity) for i in issues] == [("model", Severity.WARNING)]
    hub = with_changes(_titan(job, {"flavor": "8B"}), {"model": {"source": "hf", "id": "a/b"}})
    assert [i.path for i in check(hub)] == ["model"]


def test_megatron_arguments_follow_the_spec(job: TrainingJob, tmp_path: Path) -> None:
    options = MegatronOptions(
        megatron_path="/opt/Megatron-LM",
        tensor_model_parallel_size=2,
        arguments=["--use-flash-attn"],
    )
    spec = with_changes(
        job,
        PRETRAIN | {"training.engine": "megatron", "training.engine_options": options.model_dump()},
    )

    arguments = megatron_arguments(_context(spec, options, tmp_path), options)

    def value(flag: str) -> str:
        return arguments[arguments.index(flag) + 1]

    assert value("--num-layers") == "4"
    assert value("--num-query-groups") == "2"
    assert value("--micro-batch-size") == "4"
    assert value("--global-batch-size") == str(4 * 2 * 4)
    assert value("--train-iters") == "100"
    assert value("--save") == value("--load") == str(tmp_path / "checkpoints")
    assert value("--save-interval") == "25"
    assert value("--data-path") == "/data/corpus"
    assert value("--tokenizer-model") == "/models/tokenizer"
    assert "--bf16" in arguments
    assert "--untie-embeddings-and-output-weights" in arguments
    assert arguments[-1] == "--use-flash-attn"


def test_tied_embeddings_and_full_attention_drop_their_flags() -> None:
    arguments = model_arguments(LLAMA | {"num_key_value_heads": 8, "tie_word_embeddings": True})
    assert "--group-query-attention" not in arguments
    assert "--untie-embeddings-and-output-weights" not in arguments


def test_megatron_log_lines_become_metrics() -> None:
    line = (
        " [2026-12-07 10:00:00] iteration       20/     100 | consumed samples: 640 | "
        "elapsed time per iteration (ms): 123.4 | throughput per GPU (TFLOP/s/GPU): 98.7 | "
        "learning rate: 1.000000E-04 | global batch size:    32 | lm loss: 6.543210E+00 | "
        "loss scale: 1.0 | grad norm: 0.876 | number of skipped iterations:   0 |"
    )
    assert parse_megatron_line(line) == (
        20,
        {
            "step_time_ms": 123.4,
            "tflops_per_gpu": 98.7,
            "learning_rate": 1e-4,
            "loss": 6.54321,
            "grad_norm": 0.876,
        },
    )
    assert parse_megatron_line("> building GPT model ...") is None


def test_megatron_needs_gpus_and_its_checkout(job: TrainingJob) -> None:
    spec = with_changes(
        job,
        PRETRAIN | {"training.engine": "megatron", "resources.gpus_per_node": 0},
    )
    paths = {issue.path for issue in check(spec)}
    assert "training.engine_options.megatron_path" in paths
    spec = with_changes(spec, {"training.engine_options": {"megatron_path": "/opt/m"}})
    assert {issue.path for issue in check(spec)} == {"resources.gpus_per_node"}


def test_the_built_in_engines_are_training_engines() -> None:
    assert load(Group.ENGINES, "torchtitan").description
    assert load(Group.ENGINES, "megatron").description
