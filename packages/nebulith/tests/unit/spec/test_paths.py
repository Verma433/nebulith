from pathlib import Path
from typing import Any

from nebulith.spec import TrainingJob, parse_spec
from nebulith.spec.model import ConfigModel, LocalModel
from nebulith.spec.paths import relative_paths, resolve_paths
from nebulith.spec.training import Grpo


def test_relative_paths_resolve_against_base(spec_data: dict[str, Any], tmp_path: Path) -> None:
    spec_data["model"] = {"source": "local", "path": "models/base"}
    spec_data["tokenizer"] = {"path": "./tokenizer"}
    spec_data["data"]["train"].append({"path": "org/dataset", "format": "hf"})
    spec_data["data"]["validation"] = {"sources": [{"path": "eval.jsonl", "format": "jsonl"}]}
    spec_data["output"] = {"dir": "out"}

    job = resolve_paths(parse_spec(spec_data), tmp_path)

    assert isinstance(job.model, LocalModel)
    assert Path(job.model.path) == tmp_path / "models" / "base"
    assert job.tokenizer.path is not None
    assert Path(job.tokenizer.path) == tmp_path / "tokenizer"
    assert Path(job.data.train[0].path) == tmp_path / "train.jsonl"
    assert job.data.train[1].path == "org/dataset"
    assert Path(job.data.validation.sources[0].path) == tmp_path / "eval.jsonl"
    assert job.output.dir is not None
    assert Path(job.output.dir) == tmp_path / "out"


def test_hub_names_and_absolute_paths_are_kept(job: TrainingJob, tmp_path: Path) -> None:
    absolute = tmp_path / "train.jsonl"
    job = job.model_copy(
        update={
            "data": job.data.model_copy(
                update={"train": [job.data.train[0].model_copy(update={"path": str(absolute)})]}
            )
        }
    )

    resolved = resolve_paths(job, tmp_path / "elsewhere")

    assert resolved.data.train[0].path == str(absolute)
    assert resolved.model == job.model


def test_tokenizer_hub_id_is_not_treated_as_path(spec_data: dict[str, Any], tmp_path: Path) -> None:
    spec_data["model"] = {"source": "config", "config": "config.json"}
    spec_data["tokenizer"] = {"path": "openai-community/gpt2"}
    spec_data["data"]["schema"] = "text"
    spec_data["training"] = {"objective": "pretrain", "adapter": {"type": "none"}}

    job = resolve_paths(parse_spec(spec_data), tmp_path)

    assert job.tokenizer.path == "openai-community/gpt2"
    assert isinstance(job.model, ConfigModel)
    assert job.model.config == str(tmp_path / "config.json")


def test_relative_paths_are_reported(spec_data: dict[str, Any], tmp_path: Path) -> None:
    spec_data["model"] = {"source": "local", "path": str(tmp_path / "model")}
    spec_data["tokenizer"] = {"path": "./tokenizer"}
    spec_data["data"]["train"].append({"path": "org/dataset", "format": "hf"})
    spec_data["data"]["train"].append({"path": "~/data.jsonl", "format": "jsonl"})
    spec_data["output"] = {"dir": "out"}

    issues = relative_paths(parse_spec(spec_data))

    assert [(issue.path, issue.code) for issue in issues] == [
        ("data.train[0].path", "relative_path"),
        ("tokenizer.path", "relative_path"),
        ("output.dir", "relative_path"),
    ]


def test_evaluation_sets_and_llama_cpp_resolve_too(
    spec_data: dict[str, Any], tmp_path: Path
) -> None:
    spec_data["evaluation"] = {"sets": [{"name": "qa", "path": "eval/qa.jsonl"}]}
    spec_data["output"] = {
        "exports": [{"type": "adapter"}, {"type": "gguf", "llama_cpp": "tools/llama.cpp"}]
    }

    job = resolve_paths(parse_spec(spec_data), tmp_path)
    gguf = job.output.exports[1]

    assert Path(job.evaluation.sets[0].path) == tmp_path / "eval" / "qa.jsonl"
    assert getattr(gguf, "llama_cpp", None) == str(tmp_path / "tools" / "llama.cpp")
    assert {issue.path for issue in relative_paths(parse_spec(spec_data))} >= {
        "evaluation.sets[0].path",
        "output.exports[1].llama_cpp",
    }


def test_remote_urls_are_neither_resolved_nor_checked(
    spec_data: dict[str, Any], tmp_path: Path
) -> None:
    urls = ["https://example.org/train-{0..9}.jsonl", "hf://datasets/org/set/data/*.parquet"]
    spec_data["data"]["train"] = [{"path": url, "format": "jsonl"} for url in urls]

    job = resolve_paths(parse_spec(spec_data), tmp_path)

    assert [source.path for source in job.data.train] == urls
    assert relative_paths(parse_spec(spec_data)) == []


def test_reward_files_resolve_and_reward_hub_ids_are_kept(
    spec_data: dict[str, Any], tmp_path: Path
) -> None:
    spec_data["data"]["schema"] = "prompt"
    spec_data["training"] = {
        "hyperparameters": {"per_device_batch_size": 8},
        "objective": {
            "type": "grpo",
            "rewards": [
                {"type": "python", "path": "rewards/score.py", "function": "score"},
                {"type": "model", "path": "./reward-model"},
                {"type": "model", "path": "org/reward-model"},
            ],
        },
    }

    job = resolve_paths(parse_spec(spec_data), tmp_path)
    objective = job.training.objective
    assert isinstance(objective, Grpo)
    paths = [getattr(reward, "path", None) for reward in objective.rewards]

    assert paths == [
        str(tmp_path / "rewards" / "score.py"),
        str(tmp_path / "reward-model"),
        "org/reward-model",
    ]
    assert {issue.path for issue in relative_paths(parse_spec(spec_data))} >= {
        "training.objective.rewards[0].path",
        "training.objective.rewards[1].path",
    }
