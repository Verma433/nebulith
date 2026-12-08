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


def test_pins_must_match_the_dataset_source(spec_data: dict[str, Any]) -> None:
    spec_data["data"]["train"] = [
        {"path": "org/data", "format": "hf", "sha256": "a" * 64},
        {"path": "train.jsonl", "format": "jsonl", "revision": "main"},
        {"path": "org/data", "format": "hf", "revision": "main"},
        {"path": "other.jsonl", "format": "jsonl", "sha256": "b" * 64},
    ]

    issues = check(TrainingJob.model_validate(spec_data))

    assert [issue.path for issue in issues] == ["data.train[0].sha256", "data.train[1].revision"]


def test_more_than_one_node_needs_a_scheduler(job: TrainingJob) -> None:
    remote = {"resources.target": "cluster", "resources.nodes": 2}
    unscheduled = check(with_changes(job, remote))
    scheduled = check(with_changes(job, remote | {"resources.scheduler": {"partition": "gpu"}}))

    assert [(issue.path, issue.code) for issue in unscheduled] == [
        ("resources.nodes", "missing_dependency")
    ]
    assert scheduled == []


def test_sharded_checkpoints_need_fsdp(job: TrainingJob) -> None:
    issues = check(with_changes(job, {"checkpointing.sharded": True}))
    assert [(issue.path, issue.code) for issue in issues] == [
        ("checkpointing.sharded", "unused_section")
    ]


def test_restart_budget(job: TrainingJob) -> None:
    resumable = with_changes(
        job, {"checkpointing.auto_resume": True, "checkpointing.max_restarts": 2}
    )

    assert resumable.checkpointing.may_restart(1)
    assert not resumable.checkpointing.may_restart(2)
    assert not job.checkpointing.may_restart(0)


def _issues(job: TrainingJob) -> set[tuple[str, str]]:
    return {(issue.path, issue.code) for issue in check(job)}


def test_exports_need_what_they_build_on(job: TrainingJob) -> None:
    ollama_only = with_changes(job, {"output.exports": [{"type": "ollama"}]})
    twice = with_changes(job, {"output.exports": [{"type": "vllm"}, {"type": "vllm"}]})
    gguf_upload = with_changes(
        job, {"output.exports": [{"type": "hub", "repo": "me/m", "artifact": "gguf"}]}
    )
    full_upload = with_changes(
        job,
        {
            "training.adapter.type": "none",
            "model.quantization.method": "none",
            "output.exports": [{"type": "hub", "repo": "me/m", "artifact": "adapter"}],
        },
    )
    packaged = with_changes(
        job,
        {
            "output.exports": [
                {"type": "ollama"},
                {"type": "gguf", "quantization": "q8_0"},
                {"type": "hub", "repo": "me/m"},
            ]
        },
    )

    assert ("output.exports[0].type", "missing_dependency") in _issues(ollama_only)
    assert ("output.exports[1].type", "conflict") in _issues(twice)
    assert ("output.exports[0].artifact", "conflict") in _issues(gguf_upload)
    assert ("output.exports[0].artifact", "conflict") in _issues(full_upload)
    assert not [issue for issue in check(packaged) if issue.path.startswith("output")]


def test_evaluation_sets_are_checked(job: TrainingJob) -> None:
    sets = with_changes(
        job,
        {
            "evaluation.sets": [
                {"name": "qa", "path": "/data/qa.jsonl", "metrics": ["regex"]},
                {"name": "qa", "path": "/data/qa2.jsonl", "regex": r"\d+"},
            ]
        },
    )

    issues = {(issue.path, issue.code, issue.severity) for issue in check(sets)}

    assert ("evaluation.sets[0].regex", "missing_dependency", Severity.ERROR) in issues
    assert ("evaluation.sets[1].name", "conflict", Severity.ERROR) in issues
    assert ("evaluation.sets[1].regex", "unused_section", Severity.WARNING) in issues


def test_evaluation_set_patterns_must_compile(job: TrainingJob) -> None:
    with pytest.raises(ValueError, match="regular expression"):
        with_changes(
            job, {"evaluation.sets": [{"name": "qa", "path": "/q.jsonl", "regex": "(unclosed"}]}
        )


def test_documents_need_the_text_schema(job: TrainingJob) -> None:
    documents = with_changes(job, {"data.train": [{"path": "/docs", "format": "documents"}]})
    assert ("data.schema", "schema_mismatch") in _issues(documents)


SEQ2SEQ = {
    "model.architecture": "seq2seq",
    "data.schema": "prompt_completion",
    "training.objective": "sft",
}
SCRATCH = {
    "model": TINY_CONFIG | {"config": {"model_type": "llama", "vocab_size": 8000}},
    "data.schema": "text",
    "training.objective": "pretrain",
    "training.adapter.type": "none",
    "tokenizer.train": {"vocab_size": 8000},
}
STREAMED = {
    "data.streaming": True,
    "data.schema": "text",
    "training.objective": "continued_pretrain",
    "training.hyperparameters.max_steps": 1000,
}


def _changed_issues(job: TrainingJob, changes: dict[str, Any]) -> set[tuple[str, str]]:
    return {(issue.path, issue.code) for issue in check(with_changes(job, changes))}


def test_a_seq2seq_spec_trains_on_pairs(job: TrainingJob) -> None:
    assert check(with_changes(job, SEQ2SEQ)) == []
    assert check(with_changes(job, SEQ2SEQ | {"data.schema": "instruction"})) == []


@pytest.mark.parametrize(
    ("changes", "path"),
    [
        ({"training.objective": "dpo", "data.schema": "preference"}, "training.objective"),
        ({"data.schema": "chat"}, "data.schema"),
        ({"data.preprocessing.packing": True}, "data.preprocessing.packing"),
        ({"output.exports": [{"type": "gguf"}]}, "output.exports[0].type"),
    ],
)
def test_seq2seq_conflicts(job: TrainingJob, changes: dict[str, Any], path: str) -> None:
    assert (path, "conflict") in _changed_issues(job, SEQ2SEQ | changes)


def test_a_new_model_may_train_its_own_tokenizer(job: TrainingJob) -> None:
    assert check(with_changes(job, SCRATCH)) == []
    overridden = SCRATCH | {"model": SCRATCH["model"] | {"overrides": {"num_hidden_layers": 2}}}
    assert check(with_changes(job, overridden)) == []


@pytest.mark.parametrize(
    ("changes", "path"),
    [
        ({"tokenizer.path": "/tok"}, "tokenizer.path"),
        ({"tokenizer.train": {"vocab_size": 16000}}, "tokenizer.train.vocab_size"),
        (
            {"model": SCRATCH["model"] | {"overrides": {"vocab_size": 1000}}},
            "tokenizer.train.vocab_size",
        ),
    ],
)
def test_tokenizer_training_conflicts(job: TrainingJob, changes: dict[str, Any], path: str) -> None:
    assert (path, "conflict") in _changed_issues(job, SCRATCH | changes)


def test_a_pretrained_model_keeps_its_tokenizer(job: TrainingJob) -> None:
    issues = _changed_issues(job, {"tokenizer.train": {}})
    assert ("tokenizer.train", "conflict") in issues


def test_streaming_reads_sharded_remote_data(job: TrainingJob) -> None:
    remote = [{"path": "https://example.org/c4/train-{00000..00099}.json.gz", "format": "jsonl"}]
    assert check(with_changes(job, STREAMED | {"data.train": remote})) == []


@pytest.mark.parametrize(
    ("changes", "path", "code"),
    [
        (
            {"training.hyperparameters.max_steps": None},
            "training.hyperparameters.max_steps",
            "missing_dependency",
        ),
        ({"data.validation.split_ratio": 0.1}, "data.validation.split_ratio", "conflict"),
        ({"data.preprocessing.deduplicate": True}, "data.preprocessing.deduplicate", "conflict"),
        ({"training.objective": "dpo", "data.schema": "preference"}, "data.streaming", "conflict"),
        (
            {"data.train": [{"path": "/docs", "format": "documents"}]},
            "data.train[0].format",
            "conflict",
        ),
    ],
)
def test_streaming_conflicts(
    job: TrainingJob, changes: dict[str, Any], path: str, code: str
) -> None:
    assert (path, code) in _changed_issues(job, STREAMED | changes)


def test_remote_files_cannot_be_pinned_by_hash(job: TrainingJob) -> None:
    remote = {"path": "hf://datasets/org/set/train.parquet", "format": "parquet"}
    issues = _changed_issues(job, {"data.train": [remote | {"sha256": "0" * 64}]})
    assert ("data.train[0].sha256", "invalid_option") in issues


def test_benchmark_limits_are_counts_or_fractions(job: TrainingJob) -> None:
    def limited(limit: float) -> set[tuple[str, str]]:
        return _changed_issues(
            job, {"evaluation.benchmarks": {"tasks": ["arc_easy"], "limit": limit}}
        )

    assert limited(0.25) == set()
    assert limited(100) == set()
    assert ("evaluation.benchmarks.limit", "invalid_option") in limited(2.5)


VISION = {
    "model.architecture": "vision",
    "data.schema": "chat",
    "training.objective": "sft",
}


def test_a_vision_spec_fine_tunes_on_chats(job: TrainingJob) -> None:
    assert check(with_changes(job, VISION)) == []
    assert check(with_changes(job, VISION | {"output.exports": [{"type": "merged"}]})) == []


@pytest.mark.parametrize(
    ("changes", "path"),
    [
        ({"training.objective": "dpo", "data.schema": "preference"}, "training.objective"),
        ({"data.schema": "prompt_completion"}, "data.schema"),
        ({"data.preprocessing.packing": True}, "data.preprocessing.packing"),
        ({"output.exports": [{"type": "gguf"}]}, "output.exports[0].type"),
        ({"evaluation.benchmarks": {"tasks": ["hellaswag"]}}, "evaluation"),
        ({"model": TINY_CONFIG | {"architecture": "vision"}}, "model.source"),
    ],
)
def test_vision_conflicts(job: TrainingJob, changes: dict[str, Any], path: str) -> None:
    assert (path, "conflict") in _changed_issues(job, VISION | changes)


MULTIMODAL = VISION | {"model.architecture": "multimodal"}
SPEECH = {
    "model.architecture": "speech",
    "data.schema": "transcription",
    "training.objective": "sft",
}


def test_multimodal_and_speech_specs_fine_tune_pretrained_models(job: TrainingJob) -> None:
    assert check(with_changes(job, MULTIMODAL)) == []
    assert check(with_changes(job, SPEECH)) == []
    translated = SPEECH | {"data.transcription": {"language": "hindi", "task": "translate"}}
    assert check(with_changes(job, translated)) == []
    assert check(with_changes(job, VISION | {"data.media.video_frames": 16})) == []


@pytest.mark.parametrize("spec", [MULTIMODAL, SPEECH])
@pytest.mark.parametrize(
    ("changes", "path"),
    [
        ({"training.objective": "dpo", "data.schema": "preference"}, "training.objective"),
        ({"data.preprocessing.packing": True}, "data.preprocessing.packing"),
        ({"output.exports": [{"type": "ollama"}]}, "output.exports[0].type"),
        ({"evaluation.benchmarks": {"tasks": ["hellaswag"]}}, "evaluation"),
    ],
)
def test_media_model_conflicts(
    job: TrainingJob, spec: dict[str, Any], changes: dict[str, Any], path: str
) -> None:
    assert (path, "conflict") in _changed_issues(job, spec | changes)


def test_speech_models_train_on_transcripts(job: TrainingJob) -> None:
    issues = _changed_issues(job, SPEECH | {"data.schema": "chat"})

    assert ("data.schema", "conflict") in issues


def test_transcripts_train_only_speech_models(job: TrainingJob) -> None:
    issues = _changed_issues(job, {"data.schema": "transcription", "training.objective": "sft"})

    assert ("data.schema", "conflict") in issues


def test_transcripts_have_no_prompt_to_leave_out(job: TrainingJob) -> None:
    issues = _changed_issues(job, SPEECH | {"data.preprocessing.completion_only_loss": True})

    assert ("data.preprocessing.completion_only_loss", "invalid_option") in issues


def test_transcription_settings_need_a_speech_model(job: TrainingJob) -> None:
    issues = _changed_issues(job, MULTIMODAL | {"data.transcription.language": "en"})

    assert ("data.transcription", "conflict") in issues


GRPO = {
    "data.schema": "prompt",
    "training.objective": {
        "type": "grpo",
        "num_generations": 4,
        "rewards": [{"type": "match"}, {"type": "length", "target": 20}],
    },
    "training.hyperparameters.per_device_batch_size": 4,
    "training.hyperparameters.gradient_accumulation_steps": 1,
    "resources.gpus_per_node": 1,
}


def test_online_rl_learns_from_prompts(job: TrainingJob) -> None:
    assert check(with_changes(job, GRPO)) == []
    rloo = GRPO | {"training.objective": {"type": "rloo", "rewards": [{"type": "match"}]}}
    rloo |= {"training.objective.num_generations": 2}
    assert check(with_changes(job, rloo)) == []


@pytest.mark.parametrize(
    ("changes", "path", "code"),
    [
        ({"data.schema": "chat"}, "data.schema", "schema_mismatch"),
        (
            {"training.objective.num_generations": 3},
            "training.objective.num_generations",
            "conflict",
        ),
        (
            {"resources.gpus_per_node": 0, "training.hyperparameters.per_device_batch_size": 2},
            "training.objective.num_generations",
            "conflict",
        ),
        ({"data.preprocessing.packing": True}, "data.preprocessing.packing", "conflict"),
        (
            {"data.preprocessing.completion_only_loss": True},
            "data.preprocessing.completion_only_loss",
            "unused_section",
        ),
        ({"model": TINY_CONFIG}, "training.objective", "conflict"),
        (
            {"data.streaming": True, "training.hyperparameters.max_steps": 10},
            "data.streaming",
            "conflict",
        ),
    ],
)
def test_online_rl_conflicts(
    job: TrainingJob, changes: dict[str, Any], path: str, code: str
) -> None:
    assert (path, code) in _changed_issues(job, GRPO | changes)


def test_gpus_count_towards_the_generation_batch(job: TrainingJob) -> None:
    eight_gpus = GRPO | {
        "training.objective.num_generations": 8,
        "training.hyperparameters.per_device_batch_size": 1,
        "resources.gpus_per_node": 8,
        "resources.distribution": "ddp",
    }
    assert check(with_changes(job, eight_gpus)) == []


def test_prompt_data_needs_online_rl(job: TrainingJob) -> None:
    assert ("data.schema", "schema_mismatch") in _changed_issues(job, {"data.schema": "prompt"})


def test_prompt_data_maps_any_column(job: TrainingJob) -> None:
    source = {"path": "a.jsonl", "format": "jsonl", "columns": {"prompt": "q", "answer": "a"}}
    assert check(with_changes(job, GRPO | {"data.train": [source]})) == []


REWARD = {"data.schema": "preference", "training.objective": "reward"}


def test_a_reward_model_trains_on_preference_pairs(job: TrainingJob) -> None:
    assert check(with_changes(job, REWARD | {"output.exports": [{"type": "merged"}]})) == []
    assert ("data.schema", "schema_mismatch") in _changed_issues(
        job, REWARD | {"data.schema": "chat"}
    )


@pytest.mark.parametrize(
    ("changes", "path"),
    [
        ({"output.exports": [{"type": "gguf"}]}, "output.exports[0].type"),
        ({"evaluation.benchmarks": {"tasks": ["hellaswag"]}}, "evaluation"),
        ({"model.architecture": "seq2seq"}, "model.architecture"),
    ],
)
def test_reward_model_conflicts(job: TrainingJob, changes: dict[str, Any], path: str) -> None:
    assert (path, "conflict") in _changed_issues(job, REWARD | changes)


PLUGIN_SOURCE = {"path": "/data/notes.db", "format": "plugin", "loader": "sqlite"}


@pytest.mark.parametrize(
    ("changes", "path", "code"),
    [
        (
            {"data.train": [{"path": "/data/x", "format": "plugin"}]},
            "data.train[0].loader",
            "missing_dependency",
        ),
        (
            {"data.train": [{"path": "/data/x.jsonl", "format": "jsonl", "loader": "sqlite"}]},
            "data.train[0].loader",
            "unused_section",
        ),
        (
            {"data.train": [PLUGIN_SOURCE | {"sha256": "0" * 64}]},
            "data.train[0].sha256",
            "invalid_option",
        ),
        (
            {"training.engine_options": {"flavor": "8B"}},
            "training.engine_options",
            "unused_section",
        ),
        (
            {
                "output.exports": [
                    {"type": "plugin", "plugin": "a"},
                    {"type": "plugin", "plugin": "a"},
                ]
            },
            "output.exports[1].type",
            "conflict",
        ),
    ],
)
def test_plugin_references_are_complete(
    job: TrainingJob, changes: dict[str, Any], path: str, code: str
) -> None:
    assert (path, code) in _changed_issues(job, changes)


def test_two_different_exporter_plugins_may_run(job: TrainingJob) -> None:
    exports = [{"type": "plugin", "plugin": "a"}, {"type": "plugin", "plugin": "b"}]
    assert check(with_changes(job, {"output.exports": exports})) == []


def test_plugin_engines_export_through_plugins_only(job: TrainingJob) -> None:
    engine = {"training.engine": "custom"}
    assert ("output.exports[0].type", "conflict") in _changed_issues(
        job, engine | {"output.exports": [{"type": "merged"}]}
    )
    assert ("evaluation", "conflict") in _changed_issues(
        job, engine | {"evaluation.benchmarks": {"tasks": ["hellaswag"]}}
    )
    plugin_export = {"output.exports": [{"type": "plugin", "plugin": "checksums"}]}
    assert check(with_changes(job, engine | plugin_export)) == []
