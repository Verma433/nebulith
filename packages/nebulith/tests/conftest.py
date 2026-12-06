import json
import os
from collections.abc import Callable
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from nebulith.hardware import (
    Accelerator,
    CpuInfo,
    GpuInfo,
    HardwareSnapshot,
    MemoryInfo,
    ModelProfile,
)
from nebulith.hardware.nvml import probe_nvidia
from nebulith.spec import TrainingJob, parse_spec, resolve_paths

GIB = 1024**3

LLAMA3_8B_CONFIG: dict[str, Any] = {
    "model_type": "llama",
    "hidden_size": 4096,
    "intermediate_size": 14336,
    "num_hidden_layers": 32,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "vocab_size": 128256,
    "tie_word_embeddings": False,
}


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    needs_gpu = any("gpu" in item.keywords for item in items)
    has_gpu = needs_gpu and bool(probe_nvidia().gpus)
    has_ssh_target = bool(os.environ.get("NEBULITH_TEST_SSH_TARGET"))
    for item in items:
        if "gpu" in item.keywords and not has_gpu:
            item.add_marker(pytest.mark.skip(reason="no NVIDIA GPU detected"))
        if "remote" in item.keywords and not has_ssh_target:
            item.add_marker(pytest.mark.skip(reason="NEBULITH_TEST_SSH_TARGET is not set"))


@pytest.fixture
def spec_data() -> dict[str, Any]:
    return {
        "apiVersion": "nebulith/v1",
        "kind": "TrainingJob",
        "metadata": {"name": "test-run"},
        "model": {"source": "hf", "id": "org/model"},
        "data": {"schema": "chat", "train": [{"path": "train.jsonl", "format": "jsonl"}]},
    }


@pytest.fixture
def job(spec_data: dict[str, Any]) -> TrainingJob:
    return parse_spec(spec_data)


@pytest.fixture
def llama3_8b() -> ModelProfile:
    return ModelProfile.from_config(LLAMA3_8B_CONFIG)


def make_snapshot(
    *,
    gpus: int = 1,
    gpu_memory_gib: float = 24,
    compute_capability: tuple[int, int] = (8, 9),
    os_name: str = "Linux",
) -> HardwareSnapshot:
    return HardwareSnapshot(
        hostname="test-host",
        os=os_name,
        os_version="test",
        python_version="3.12.0",
        cpu=CpuInfo(name="Test CPU", architecture="x86_64", physical_cores=8, logical_cores=16),
        memory=MemoryInfo(total_bytes=64 * GIB, available_bytes=48 * GIB),
        disks=[],
        gpus=[
            GpuInfo(
                index=index,
                name="Test GPU",
                accelerator=Accelerator.CUDA,
                memory_total_bytes=int(gpu_memory_gib * GIB),
                compute_capability=compute_capability,
            )
            for index in range(gpus)
        ],
        captured_at=datetime.now(UTC),
    )


@pytest.fixture
def snapshot() -> Callable[..., HardwareSnapshot]:
    return make_snapshot


SUPPORT = Path(__file__).parent / "support"
FAKE_RUNNER = "nebulith_fake_runner"


@pytest.fixture
def fake_runner_path(monkeypatch: pytest.MonkeyPatch) -> None:
    existing = os.environ.get("PYTHONPATH")
    paths = [str(SUPPORT), *([existing] if existing else [])]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(paths))


@pytest.fixture
def runnable_spec(spec_data: dict[str, Any], tmp_path: Path) -> Callable[[str], dict[str, Any]]:
    def build(behaviour: str) -> dict[str, Any]:
        data = deepcopy(spec_data)
        data["metadata"]["name"] = behaviour
        data["data"]["train"][0]["path"] = str(tmp_path / "train.jsonl")
        data["resources"] = {"gpus_per_node": 0}
        return data

    return build


EXAMPLES = Path(__file__).parents[3] / "examples"
CHAT_TEMPLATE = (
    "{% for message in messages %}{{ message['role'] }}: {{ message['content'] }}\n"
    "{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"
)
TINY_LLAMA = {
    "model_type": "llama",
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "vocab_size": 512,
    "max_position_embeddings": 128,
    "tie_word_embeddings": True,
}


def _example_rows(name: str) -> list[dict[str, Any]]:
    lines = (EXAMPLES / "datasets" / name).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


@pytest.fixture(scope="session")
def offline_tokenizer(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers  # noqa: PLC0415
    from transformers import PreTrainedTokenizerFast  # noqa: PLC0415

    corpus = [row["text"] for row in _example_rows("tiny-text.jsonl")]
    corpus += [m["content"] for row in _example_rows("tiny-chat.jsonl") for m in row["messages"]]
    tokenizer = Tokenizer(models.WordLevel(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.train_from_iterator(
        [*corpus, CHAT_TEMPLATE, "system user assistant :"],
        trainers.WordLevelTrainer(special_tokens=["[UNK]", "[PAD]", "</s>"]),
    )
    wrapped = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]", eos_token="</s>"
    )
    wrapped.chat_template = CHAT_TEMPLATE
    directory = tmp_path_factory.mktemp("tokenizer")
    wrapped.save_pretrained(directory)
    return directory


@pytest.fixture
def tiny_job(offline_tokenizer: Path) -> Callable[[dict[str, Any], str], TrainingJob]:
    def build(data: dict[str, Any], name: str) -> TrainingJob:
        job = parse_spec(
            {
                "apiVersion": "nebulith/v1",
                "kind": "TrainingJob",
                "metadata": {"name": f"tiny-{name}"},
                "model": {"source": "config", "dtype": "float32", "config": TINY_LLAMA},
                "tokenizer": {"path": str(offline_tokenizer)},
                "data": data,
                "training": {
                    "objective": "pretrain",
                    "adapter": {"type": "none"},
                    "hyperparameters": {
                        "max_steps": 4,
                        "learning_rate": 1e-3,
                        "per_device_batch_size": 4,
                        "optimizer": "adamw_torch",
                    },
                    "precision": "fp32",
                    "memory": {"gradient_checkpointing": False},
                },
                "resources": {"target": "local", "gpus_per_node": 0},
                "tracking": {"log_every": 1},
            }
        )
        return resolve_paths(job, EXAMPLES / "specs")

    return build
