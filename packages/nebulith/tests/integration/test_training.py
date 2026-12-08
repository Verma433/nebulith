import hashlib
import json
import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest

from nebulith.agent.launchers import LocalLauncher, LocalRun
from nebulith.events import Event, EventType
from nebulith.protocol import Provenance
from nebulith.spec import TrainingJob, load_spec, with_changes
from nebulith.spec.paths import resolve_paths

EXAMPLES = Path(__file__).parents[4] / "examples"

pytestmark = pytest.mark.slow

TinyJob = Callable[[dict[str, Any], str], TrainingJob]


def _run(job: TrainingJob, runs: Path) -> tuple[list[Event], Path]:
    run = LocalLauncher(runs).submit(job)
    events = list(run.follow(interval=0.2))
    return events, run.directory.root


PREEMPT_STEPS = 60


def test_preemption_saves_restarts_and_resumes_the_same_run(
    tiny_job: TinyJob, tmp_path: Path
) -> None:
    job = with_changes(
        tiny_job(
            {
                "schema": "text",
                "train": [{"path": "../datasets/tiny-text.jsonl", "format": "jsonl"}],
                "preprocessing": {"max_seq_length": 64},
            },
            "preempt",
        ),
        {
            "training.hyperparameters.max_steps": PREEMPT_STEPS,
            "checkpointing.every": 100,
            "checkpointing.auto_resume": True,
        },
    )
    launcher = LocalLauncher(tmp_path / "runs")
    directory = launcher.prepare(job)

    preempted = _until_training(launcher.start(job, directory), directory.preempt_request.touch)
    marker = directory.restart_marker.exists()
    resumed = [
        event
        for event in launcher.start(job, directory, resume_from="latest").follow(interval=0.2)
        if event.seq > preempted[-1].seq
    ]

    assert preempted[-1].type is EventType.RUN_RESTARTING, _log(directory.root)
    assert preempted[-1].data["reason"] == "the scheduler's time limit is near"
    stopped_at = int(preempted[-1].data["checkpoint"].rsplit("-", 1)[1])
    assert 1 <= stopped_at < PREEMPT_STEPS
    assert marker
    assert not directory.preempt_request.exists()
    assert resumed[-1].type is EventType.RUN_FINISHED, _log(directory.root)
    assert resumed[-1].data["global_step"] == PREEMPT_STEPS
    resumed_steps = [e.step for e in resumed if e.type is EventType.METRIC and "loss" in e.data]
    assert resumed_steps[0] == stopped_at + 1
    assert EventType.RUN_PROVENANCE not in _types(resumed)
    assert EventType.RUN_RESTARTING not in _types(resumed)


@pytest.mark.skipif(sys.platform == "win32", reason="SIGTERM is POSIX-only; Slurm runs on Linux")
def test_a_scheduler_stop_is_a_restart_but_a_cancel_is_final(
    tiny_job: TinyJob, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = with_changes(
        tiny_job(
            {
                "schema": "text",
                "train": [{"path": "../datasets/tiny-text.jsonl", "format": "jsonl"}],
                "preprocessing": {"max_seq_length": 64},
            },
            "requeued",
        ),
        {"training.hyperparameters.max_steps": 6, "checkpointing.auto_resume": True},
    )
    monkeypatch.setenv("SLURM_JOB_ID", "42")
    launcher = LocalLauncher(tmp_path / "runs")
    first = launcher.prepare(job)
    second = launcher.prepare(job)
    second.cancel_request.touch()

    stopped_run = launcher.start(job, first)
    stopped = _until_training(stopped_run, stopped_run.process.terminate)
    cancelled_run = launcher.start(job, second)
    cancelled = _until_training(cancelled_run, cancelled_run.process.terminate)

    assert stopped[-1].type is EventType.RUN_RESTARTING, _log(first.root)
    assert stopped[-1].data["reason"] == "the scheduler stopped the job"
    assert cancelled[-1].type is EventType.RUN_CANCELLED, _log(second.root)


def _until_training(run: LocalRun, action: Callable[[], object]) -> list[Event]:
    events: list[Event] = []
    for event in run.follow(interval=0.1):
        events.append(event)
        if event.type is EventType.TRAIN_STARTED:
            action()
    return events


def _types(events: list[Event]) -> list[EventType]:
    return [event.type for event in events]


def _log(root: Path) -> str:
    return (root / "logs" / "runner.log").read_text(encoding="utf-8", errors="replace")


def test_tiny_pretraining_runs_end_to_end_on_cpu(tiny_job: TinyJob, tmp_path: Path) -> None:
    job = tiny_job(
        {
            "schema": "text",
            "train": [{"path": "../datasets/tiny-text.jsonl", "format": "jsonl"}],
            "preprocessing": {"max_seq_length": 64},
        },
        "pretrain",
    )

    events, root = _run(job, tmp_path / "runs")

    assert events[-1].type is EventType.RUN_FINISHED, _log(root)
    assert _types(events)[:3] == [
        EventType.RUN_STARTED,
        EventType.RUN_PROVENANCE,
        EventType.TRAIN_STARTED,
    ]
    provenance = Provenance.model_validate_json((root / "provenance.json").read_text("utf-8"))
    dataset = (EXAMPLES / "datasets" / "tiny-text.jsonl").read_bytes()
    assert provenance.datasets[0].sha256 == hashlib.sha256(dataset).hexdigest()
    assert provenance.model.source == "config"
    assert provenance.hardware is not None
    losses = [e.data["loss"] for e in events if e.type is EventType.METRIC and "loss" in e.data]
    assert len(losses) >= 4
    artifacts = [e.data for e in events if e.type is EventType.ARTIFACT_CREATED]
    assert [artifact["kind"] for artifact in artifacts] == ["model"]
    assert (Path(artifacts[0]["path"]) / "config.json").is_file()
    assert [e.seq for e in events] == list(range(1, len(events) + 1))


def test_tensorboard_receives_the_metrics(tiny_job: TinyJob, tmp_path: Path) -> None:
    pytest.importorskip("tensorboard")
    job = with_changes(
        tiny_job(
            {
                "schema": "text",
                "train": [{"path": "../datasets/tiny-text.jsonl", "format": "jsonl"}],
                "preprocessing": {"max_seq_length": 64},
            },
            "tensorboard",
        ),
        {"tracking.tensorboard": True, "training.hyperparameters.max_steps": 4},
    )

    events, root = _run(job, tmp_path / "runs")

    assert events[-1].type is EventType.RUN_FINISHED, _log(root)
    assert list(root.rglob("events.out.tfevents.*")), _log(root)


FAKE_CONVERTER = """
import sys
from pathlib import Path
args = sys.argv[1:]
assert (Path(args[0]) / "config.json").is_file()
out = Path(args[args.index("--outfile") + 1])
out.write_bytes(b"GGUF" + args[args.index("--outtype") + 1].encode())
"""


def test_evaluation_sets_and_packages_are_produced_after_training(
    tiny_job: TinyJob, tmp_path: Path
) -> None:
    llama_cpp = tmp_path / "llama.cpp"
    llama_cpp.mkdir()
    (llama_cpp / "convert_hf_to_gguf.py").write_text(FAKE_CONVERTER, encoding="utf-8")
    questions = tmp_path / "qa.jsonl"
    questions.write_text(
        '{"prompt": "The cat", "reference": "sat on the mat"}\n'
        '{"prompt": "Once upon", "reference": "a time"}\n',
        encoding="utf-8",
    )
    job = with_changes(
        tiny_job(
            {
                "schema": "text",
                "train": [{"path": "../datasets/tiny-text.jsonl", "format": "jsonl"}],
                "preprocessing": {"max_seq_length": 64},
            },
            "packaged",
        ),
        {
            "evaluation.sets": [
                {
                    "name": "qa",
                    "path": str(questions),
                    "metrics": ["exact_match", "bleu", "rouge_l", "regex"],
                    "regex": ".",
                    "max_new_tokens": 4,
                }
            ],
            "output.exports": [
                {"type": "vllm"},
                {"type": "ollama"},
                {"type": "gguf", "quantization": "q8_0", "llama_cpp": str(llama_cpp)},
            ],
            "output.license": "apache-2.0",
        },
    )

    events, root = _run(job, tmp_path / "runs")

    assert events[-1].type is EventType.RUN_FINISHED, _log(root)
    scores = next(e.data for e in events if e.type is EventType.METRIC and "eval_qa_bleu" in e.data)
    assert set(scores) >= {"eval_qa_exact_match", "eval_qa_rouge_l", "eval_qa_regex"}
    assert scores["eval_qa_examples"] == 2
    kinds = {
        e.data["kind"]: Path(e.data["path"]) for e in events if e.type is EventType.ARTIFACT_CREATED
    }
    assert list(kinds) == ["evaluation", "model", "gguf", "ollama", "vllm"]
    answers = (kinds["evaluation"] / "qa.jsonl").read_text("utf-8").splitlines()
    assert len(answers) == 2
    assert "license: apache-2.0" in (kinds["model"] / "README.md").read_text("utf-8")
    assert (kinds["gguf"] / "tiny-packaged-q8_0.gguf").read_bytes() == b"GGUFq8_0"
    assert "FROM ../gguf/tiny-packaged-q8_0.gguf" in (kinds["ollama"] / "Modelfile").read_text()
    assert "--served-model-name tiny-packaged" in (kinds["vllm"] / "serve.sh").read_text()


def test_missing_data_fails_with_a_diagnosis(tiny_job: TinyJob, tmp_path: Path) -> None:
    job = tiny_job(
        {"schema": "text", "train": [{"path": str(tmp_path / "absent.jsonl"), "format": "jsonl"}]},
        "missing",
    )

    events, _ = _run(job, tmp_path / "runs")

    assert _types(events)[-2:] == [EventType.DIAGNOSIS, EventType.RUN_FAILED]
    assert events[-2].data["code"] == "data_error"


def test_changed_pinned_data_stops_before_training(tiny_job: TinyJob, tmp_path: Path) -> None:
    data = tmp_path / "train.jsonl"
    data.write_bytes(b'{"text": "edited"}\n')
    job = tiny_job(
        {"schema": "text", "train": [{"path": str(data), "format": "jsonl", "sha256": "0" * 64}]},
        "pinned",
    )

    events, _ = _run(job, tmp_path / "runs")

    assert _types(events) == [EventType.RUN_STARTED, EventType.DIAGNOSIS, EventType.RUN_FAILED]
    assert events[1].data["code"] == "dataset_changed"


@pytest.mark.gpu
def test_qlora_sft_trains_and_exports_adapter(tmp_path: Path) -> None:
    spec = EXAMPLES / "specs" / "qlora-sft-small-gpu.yaml"
    job = with_changes(
        resolve_paths(load_spec(spec), spec.parent),
        {
            "training.hyperparameters.max_steps": 4,
            "evaluation.strategy": "no",
            "checkpointing.every": 1000,
            "output.exports": [{"type": "adapter"}],
        },
    )

    events, root = _run(job, tmp_path / "runs")

    assert events[-1].type is EventType.RUN_FINISHED, _log(root)
    started = next(e.data for e in events if e.type is EventType.TRAIN_STARTED)
    assert 0 < started["trainable_parameters"] < started["total_parameters"] / 10
    artifacts = [e.data for e in events if e.type is EventType.ARTIFACT_CREATED]
    assert [artifact["kind"] for artifact in artifacts] == ["adapter"]
    assert (Path(artifacts[0]["path"]) / "adapter_config.json").is_file()


def test_paused_training_resumes_and_warm_starts_from_its_checkpoint(
    tiny_job: TinyJob, tmp_path: Path
) -> None:
    job = with_changes(
        tiny_job(
            {
                "schema": "text",
                "train": [{"path": "../datasets/tiny-text.jsonl", "format": "jsonl"}],
                "preprocessing": {"max_seq_length": 64},
            },
            "pause",
        ),
        {"training.hyperparameters.max_steps": 6, "checkpointing.every": 100},
    )
    launcher = LocalLauncher(tmp_path / "runs")
    directory = launcher.prepare(job)
    directory.pause_request.touch()

    paused = list(launcher.start(job, directory).follow(interval=0.2))
    checkpoint = paused[-1].data.get("checkpoint")
    resumed = list(launcher.start(job, directory, resume_from=checkpoint).follow(interval=0.2))
    warm = with_changes(
        job,
        {"checkpointing.resume_from": checkpoint, "checkpointing.resume_mode": "weights"},
    )
    warm_events, warm_root = _run(warm, tmp_path / "runs")

    assert paused[-1].type is EventType.RUN_PAUSED, _log(directory.root)
    assert paused[-1].step == 1
    assert not directory.pause_request.exists()
    assert resumed[-1].type is EventType.RUN_FINISHED, _log(directory.root)
    assert resumed[-1].data["global_step"] == 6
    resumed_steps = [
        e.step
        for e in resumed
        if e.seq > paused[-1].seq and e.type is EventType.METRIC and "loss" in e.data
    ]
    assert resumed_steps[0] == 2
    assert warm_events[-1].type is EventType.RUN_FINISHED, _log(warm_root)
    warm_steps = [e.step for e in warm_events if e.type is EventType.METRIC and "loss" in e.data]
    assert warm_steps[0] == 1
    assert warm_events[-1].data["global_step"] == 6


def test_pretraining_from_scratch_streams_shards_and_trains_its_tokenizer(
    tiny_job: TinyJob, tmp_path: Path
) -> None:
    rows = (EXAMPLES / "datasets" / "tiny-text.jsonl").read_text(encoding="utf-8").splitlines()
    for shard in range(2):
        (tmp_path / f"part-{shard}.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    base = tiny_job({"schema": "text", "train": [{"path": "x", "format": "jsonl"}]}, "scratch")
    job = with_changes(
        base,
        {
            "model.config": {
                "model_type": "llama",
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "max_position_embeddings": 128,
            },
            "model.overrides": {"num_hidden_layers": 2},
            "tokenizer.path": None,
            "tokenizer.train": {"vocab_size": 400, "min_frequency": 1},
            "data.streaming": True,
            "data.train": [{"path": str(tmp_path / "part-{0..1}.jsonl"), "format": "jsonl"}],
            "data.preprocessing.max_seq_length": 64,
        },
    )

    events, root = _run(job, tmp_path / "runs")

    assert events[-1].type is EventType.RUN_FINISHED, _log(root)
    model = next(Path(e.data["path"]) for e in events if e.type is EventType.ARTIFACT_CREATED)
    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    assert config["num_hidden_layers"] == 2
    assert 256 < config["vocab_size"] <= 400
    assert (root / "tokenizer" / "tokenizer.json").is_file()
    assert (model / "tokenizer.json").is_file()
    provenance = Provenance.model_validate_json((root / "provenance.json").read_text("utf-8"))
    assert provenance.tokenizer == str(root / "tokenizer")


def test_seq2seq_models_fine_tune_on_prompt_completion_pairs(
    tiny_job: TinyJob, tmp_path: Path
) -> None:
    from transformers import T5Config, T5ForConditionalGeneration  # noqa: PLC0415

    from nebulith.engine.tokenizer_training import train_tokenizer  # noqa: PLC0415
    from nebulith.spec.model import TokenizerAlgorithm, TokenizerTraining  # noqa: PLC0415

    pairs = [{"prompt": f"translate {n}", "completion": f"number {n}"} for n in range(32)]
    data = tmp_path / "pairs.jsonl"
    data.write_text("\n".join(json.dumps(pair) for pair in pairs) + "\n", encoding="utf-8")
    model_dir = tmp_path / "tiny-t5"
    texts = [f"{pair['prompt']} {pair['completion']}" for pair in pairs]
    tokenizer = train_tokenizer(
        texts, TokenizerTraining(algorithm=TokenizerAlgorithm.UNIGRAM, vocab_size=300), model_dir
    )
    config = T5Config(
        vocab_size=len(tokenizer),
        d_model=32,
        d_ff=64,
        d_kv=8,
        num_layers=1,
        num_heads=2,
        pad_token_id=int(cast("int", tokenizer.pad_token_id)),
        eos_token_id=int(cast("int", tokenizer.eos_token_id)),
    )
    config.decoder_start_token_id = tokenizer.pad_token_id
    T5ForConditionalGeneration(config).save_pretrained(model_dir)
    evaluation = tmp_path / "eval.jsonl"
    evaluation.write_text(
        json.dumps({"prompt": "translate 3", "reference": "number 3"}) + "\n", encoding="utf-8"
    )
    base = tiny_job({"schema": "text", "train": [{"path": "x", "format": "jsonl"}]}, "seq2seq")
    job = with_changes(
        base,
        {
            "model": {
                "source": "local",
                "path": str(model_dir),
                "architecture": "seq2seq",
                "dtype": "float32",
            },
            "tokenizer.path": None,
            "data.schema": "prompt_completion",
            "data.train": [{"path": str(data), "format": "jsonl"}],
            "training.objective": "sft",
            "training.adapter": {"type": "lora", "r": 4, "target_modules": ["q", "v"]},
            "evaluation.sets": [{"name": "numbers", "path": str(evaluation), "max_new_tokens": 4}],
            "output.exports": [{"type": "adapter"}, {"type": "merged"}],
        },
    )

    events, root = _run(job, tmp_path / "runs")

    assert events[-1].type is EventType.RUN_FINISHED, _log(root)
    losses = [e.data["loss"] for e in events if e.type is EventType.METRIC and "loss" in e.data]
    assert losses
    kinds = [e.data["kind"] for e in events if e.type is EventType.ARTIFACT_CREATED]
    assert kinds[-2:] == ["adapter", "merged"]
    adapter = json.loads(next(root.rglob("adapter_config.json")).read_text(encoding="utf-8"))
    assert adapter["task_type"] == "SEQ_2_SEQ_LM"
    card = (root / "artifacts" / "merged" / "README.md").read_text(encoding="utf-8")
    assert "AutoModelForSeq2SeqLM" in card
    answers = list((root / "artifacts" / "evaluations").iterdir())
    assert answers


def _tiny_vision_model(offline_tokenizer: Path, directory: Path) -> Path:
    from tokenizers import Tokenizer  # noqa: PLC0415
    from transformers import (  # noqa: PLC0415
        CLIPImageProcessor,
        CLIPVisionConfig,
        LlamaConfig,
        LlavaConfig,
        LlavaForConditionalGeneration,
        LlavaProcessor,
        PreTrainedTokenizerFast,
    )

    words = Tokenizer.from_file(str(offline_tokenizer / "tokenizer.json"))
    words.add_special_tokens(["<image>"])
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=words,
        unk_token="[UNK]",
        pad_token="[PAD]",
        eos_token="</s>",
        extra_special_tokens={"image_token": "<image>"},
    )
    template = (
        "{% for message in messages %}{{ message['role'] }}: "
        "{% if message['content'] is string %}{{ message['content'] }}{% else %}"
        "{% for part in message['content'] %}{% if part['type'] == 'image' %}<image>"
        "{% else %}{{ part['text'] }}{% endif %}{% endfor %}{% endif %}\n{% endfor %}"
        "{% if add_generation_prompt %}assistant: {% endif %}"
    )
    tokenizer.chat_template = template
    vision = CLIPVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        image_size=32,
        patch_size=8,
    )
    text = LlamaConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        vocab_size=len(tokenizer),
        max_position_embeddings=256,
    )
    config = LlavaConfig(
        vision_config=vision.to_dict(),
        text_config=text.to_dict(),
        image_token_index=cast("int", tokenizer.convert_tokens_to_ids("<image>")),
        vision_feature_select_strategy="default",
        vision_feature_layer=-1,
    )
    LlavaForConditionalGeneration(config).save_pretrained(directory)
    LlavaProcessor(
        image_processor=CLIPImageProcessor(
            size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32}
        ),
        tokenizer=tokenizer,
        patch_size=8,
        vision_feature_select_strategy="default",
        chat_template=template,
        num_additional_image_tokens=1,
    ).save_pretrained(directory)
    return directory


@pytest.mark.parametrize("completion_only", [False, True])
def test_vision_language_models_fine_tune_on_chats_with_images(
    tiny_job: TinyJob, offline_tokenizer: Path, tmp_path: Path, *, completion_only: bool
) -> None:
    model_dir = _tiny_vision_model(offline_tokenizer, tmp_path / "tiny-llava")
    base = tiny_job({"schema": "text", "train": [{"path": "x", "format": "jsonl"}]}, "vision")
    job = with_changes(
        base,
        {
            "model": {
                "source": "local",
                "path": str(model_dir),
                "architecture": "vision",
                "dtype": "float32",
            },
            "tokenizer.path": None,
            "data.schema": "chat",
            "data.train": [
                {"path": str(EXAMPLES / "datasets" / "tiny-vision.jsonl"), "format": "jsonl"}
            ],
            "training.objective": "sft",
            "training.adapter": {"type": "lora", "r": 4},
            "training.hyperparameters.per_device_batch_size": 2,
            "data.preprocessing.completion_only_loss": completion_only,
            "output.exports": [{"type": "adapter"}, {"type": "merged"}],
        },
    )

    events, root = _run(job, tmp_path / "runs")

    assert events[-1].type is EventType.RUN_FINISHED, _log(root)
    losses = [e.data["loss"] for e in events if e.type is EventType.METRIC and "loss" in e.data]
    assert losses
    kinds = [e.data["kind"] for e in events if e.type is EventType.ARTIFACT_CREATED]
    assert kinds[-2:] == ["adapter", "merged"]
    merged = root / "artifacts" / "merged"
    assert (merged / "processor_config.json").is_file()
    assert "AutoModelForImageTextToText" in (merged / "README.md").read_text(encoding="utf-8")


def _media_run(
    tiny_job: TinyJob,
    model_dir: Path,
    architecture: str,
    schema: str,
    dataset: str,
    **changes: Any,
) -> TrainingJob:
    base = tiny_job({"schema": "text", "train": [{"path": "x", "format": "jsonl"}]}, architecture)
    return with_changes(
        base,
        {
            "model": {
                "source": "local",
                "path": str(model_dir),
                "architecture": architecture,
                "dtype": "float32",
            },
            "tokenizer.path": None,
            "data.schema": schema,
            "data.train": [{"path": str(EXAMPLES / "datasets" / dataset), "format": "jsonl"}],
            "data.validation.split_ratio": 0.25,
            "training.objective": "sft",
            "training.adapter": {"type": "lora", "r": 4},
            "training.hyperparameters.per_device_batch_size": 2,
            "output.exports": [{"type": "adapter"}, {"type": "merged"}],
        }
        | changes,
    )


def _finished_with_exports(events: list[Event], root: Path) -> Path:
    assert events[-1].type is EventType.RUN_FINISHED, _log(root)
    losses = [e.data["loss"] for e in events if e.type is EventType.METRIC and "loss" in e.data]
    assert losses
    assert all(math.isfinite(loss) for loss in losses)
    kinds = [e.data["kind"] for e in events if e.type is EventType.ARTIFACT_CREATED]
    assert kinds[-2:] == ["adapter", "merged"]
    merged = root / "artifacts" / "merged"
    assert (merged / "processor_config.json").is_file()
    return merged


def test_speech_models_fine_tune_on_transcribed_recordings(
    tiny_job: TinyJob, tmp_path: Path
) -> None:
    from media_models import tiny_whisper  # noqa: PLC0415

    model_dir = tiny_whisper(tmp_path / "tiny-whisper")
    job = _media_run(
        tiny_job,
        model_dir,
        "speech",
        "transcription",
        "tiny-transcription.jsonl",
        **{"evaluation.strategy": "steps", "evaluation.every": 2},
    )

    events, root = _run(job, tmp_path / "runs")

    merged = _finished_with_exports(events, root)
    assert "AutoModelForSpeechSeq2Seq" in (merged / "README.md").read_text(encoding="utf-8")
    assert any(e.type is EventType.METRIC and "eval_loss" in e.data for e in events)


@pytest.mark.parametrize("completion_only", [False, True])
def test_multimodal_models_fine_tune_on_chats_with_audio(
    tiny_job: TinyJob, tmp_path: Path, *, completion_only: bool
) -> None:
    from media_models import tiny_qwen2_audio  # noqa: PLC0415

    model_dir = tiny_qwen2_audio(tmp_path / "tiny-qwen2-audio")
    job = _media_run(
        tiny_job,
        model_dir,
        "multimodal",
        "chat",
        "tiny-audio-chat.jsonl",
        **{"data.preprocessing.completion_only_loss": completion_only},
    )

    events, root = _run(job, tmp_path / "runs")

    merged = _finished_with_exports(events, root)
    assert "AutoModelForMultimodalLM" in (merged / "README.md").read_text(encoding="utf-8")


def test_vision_models_fine_tune_on_chats_with_videos(tiny_job: TinyJob, tmp_path: Path) -> None:
    from media_models import tiny_qwen2_vl  # noqa: PLC0415

    model_dir = tiny_qwen2_vl(tmp_path / "tiny-qwen2-vl")
    job = _media_run(
        tiny_job,
        model_dir,
        "vision",
        "chat",
        "tiny-video.jsonl",
        **{"data.media.video_frames": 4},
    )

    events, root = _run(job, tmp_path / "runs")

    _finished_with_exports(events, root)


def _tiny_causal_model(offline_tokenizer: Path, directory: Path) -> Path:
    from transformers import (  # noqa: PLC0415
        AutoTokenizer,
        LlamaConfig,
        LlamaForCausalLM,
    )

    tokenizer = AutoTokenizer.from_pretrained(offline_tokenizer)
    config = LlamaConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        vocab_size=len(tokenizer),
        max_position_embeddings=256,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    LlamaForCausalLM(config).save_pretrained(directory)
    tokenizer.save_pretrained(directory)
    return directory


def _pretrained_job(tiny_job: TinyJob, model_dir: Path, name: str) -> TrainingJob:
    base = tiny_job({"schema": "text", "train": [{"path": "x", "format": "jsonl"}]}, name)
    return with_changes(
        base,
        {
            "model": {"source": "local", "path": str(model_dir), "dtype": "float32"},
            "tokenizer.path": None,
            "training.hyperparameters.max_steps": 2,
        },
    )


def _metrics(events: list[Event]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for event in events:
        if event.type is EventType.METRIC:
            merged |= event.data
    return merged


def test_a_reward_model_trains_on_preferences_and_rewards_grpo(
    tiny_job: TinyJob, offline_tokenizer: Path, tmp_path: Path
) -> None:
    model_dir = _tiny_causal_model(offline_tokenizer, tmp_path / "tiny-llama")
    reward_job = with_changes(
        _pretrained_job(tiny_job, model_dir, "reward"),
        {
            "data.schema": "preference",
            "data.train": [
                {"path": str(EXAMPLES / "datasets" / "tiny-preference.jsonl"), "format": "jsonl"}
            ],
            "training.objective": {"type": "reward", "center_rewards_coefficient": 0.01},
            "training.adapter": {"type": "lora", "r": 4},
            "output.exports": [{"type": "adapter"}, {"type": "merged"}],
        },
    )

    events, root = _run(reward_job, tmp_path / "runs")

    assert events[-1].type is EventType.RUN_FINISHED, _log(root)
    adapter = json.loads(next(root.rglob("adapter_config.json")).read_text(encoding="utf-8"))
    assert adapter["task_type"] == "SEQ_CLS"
    reward_model = root / "artifacts" / "merged"
    config = json.loads((reward_model / "config.json").read_text(encoding="utf-8"))
    assert config["architectures"] == ["LlamaForSequenceClassification"]
    assert "AutoModelForSequenceClassification" in (reward_model / "README.md").read_text(
        encoding="utf-8"
    )

    grpo_job = with_changes(
        _pretrained_job(tiny_job, model_dir, "grpo"),
        {
            "data.schema": "prompt",
            "data.train": [
                {
                    "path": str(EXAMPLES / "datasets" / "tiny-math-prompts.jsonl"),
                    "format": "jsonl",
                }
            ],
            "training.objective": {
                "type": "grpo",
                "num_generations": 4,
                "max_completion_length": 6,
                "rewards": [
                    {"type": "length", "target": 4},
                    {"type": "format", "pattern": r"\d"},
                    {"type": "match", "column": "answer", "weight": 2.0},
                    {
                        "type": "python",
                        "path": str(EXAMPLES / "rewards" / "arithmetic.py"),
                        "function": "final_answer",
                    },
                    {"type": "model", "path": str(reward_model), "weight": 0.5},
                ],
            },
            "training.adapter": {"type": "lora", "r": 4},
            "output.exports": [{"type": "adapter"}],
        },
    )

    events, root = _run(grpo_job, tmp_path / "runs")

    assert events[-1].type is EventType.RUN_FINISHED, _log(root)
    metrics = _metrics(events)
    for name in ("0_length", "1_format", "2_match", "3_final_answer"):
        assert f"rewards/{name}/mean" in metrics, sorted(metrics)
    assert "rewards/4_model/mean" in metrics, sorted(metrics)
    assert "reward" in metrics
    assert next(root.rglob("adapter_model.safetensors")).is_file()


def test_rloo_learns_from_rewards_with_a_kl_penalty(
    tiny_job: TinyJob, offline_tokenizer: Path, tmp_path: Path
) -> None:
    model_dir = _tiny_causal_model(offline_tokenizer, tmp_path / "tiny-llama")
    job = with_changes(
        _pretrained_job(tiny_job, model_dir, "rloo"),
        {
            "data.schema": "prompt",
            "data.train": [
                {
                    "path": str(EXAMPLES / "datasets" / "tiny-math-prompts.jsonl"),
                    "format": "jsonl",
                }
            ],
            "training.objective": {
                "type": "rloo",
                "num_generations": 2,
                "max_completion_length": 6,
                "beta": 0.05,
                "rewards": [{"type": "length", "target": 3}],
            },
            "training.adapter": {"type": "none"},
        },
    )

    events, root = _run(job, tmp_path / "runs")

    assert events[-1].type is EventType.RUN_FINISHED, _log(root)
    metrics = _metrics(events)
    assert "rewards/0_length/mean" in metrics, sorted(metrics)
    assert any(
        e.data.get("kind") == "model" for e in events if e.type is EventType.ARTIFACT_CREATED
    )


TINY_TASK = """task: nebulith_tiny
dataset_path: json
dataset_kwargs:
  data_files:
    test: {data}
test_split: test
output_type: multiple_choice
doc_to_text: "{{{{question}}}}"
doc_to_choice: "{{{{choices}}}}"
doc_to_target: "{{{{answer}}}}"
metric_list:
  - metric: acc
    aggregation: mean
    higher_is_better: true
"""


def test_benchmarks_run_offline_from_a_custom_task(tiny_job: TinyJob, tmp_path: Path) -> None:
    tasks = tmp_path / "tasks"
    tasks.mkdir()
    data = tasks / "questions.jsonl"
    questions = [
        {"question": "The cat sat on the", "choices": ["mat", "sky"], "answer": 0},
        {"question": "Models learn from", "choices": ["data", "nothing"], "answer": 0},
    ]
    data.write_text("\n".join(json.dumps(q) for q in questions) + "\n", encoding="utf-8")
    (tasks / "tiny.yaml").write_text(TINY_TASK.format(data=data.as_posix()), encoding="utf-8")
    job = with_changes(
        tiny_job(
            {
                "schema": "text",
                "train": [{"path": "../datasets/tiny-text.jsonl", "format": "jsonl"}],
                "preprocessing": {"max_seq_length": 64},
            },
            "benchmarks",
        ),
        {
            "evaluation.benchmarks": {
                "tasks": ["nebulith_tiny"],
                "include_path": str(tasks),
                "offline": True,
                "batch_size": 2,
            }
        },
    )

    events, root = _run(job, tmp_path / "runs")

    assert events[-1].type is EventType.RUN_FINISHED, _log(root)
    metrics = {k: v for e in events if e.type is EventType.METRIC for k, v in e.data.items()}
    assert 0 <= metrics["bench_nebulith_tiny_acc"] <= 1
    results = json.loads((root / "artifacts" / "benchmarks" / "results.json").read_text("utf-8"))
    assert "nebulith_tiny" in results["results"]
    kinds = [e.data["kind"] for e in events if e.type is EventType.ARTIFACT_CREATED]
    assert "benchmarks" in kinds


def test_personal_data_is_reported_and_redacted_before_training(
    tiny_job: TinyJob, tmp_path: Path
) -> None:
    corpus = tmp_path / "pii.jsonl"
    lines = [f'{{"text": "the cat sat with user{index}@example.com"}}' for index in range(16)]
    corpus.write_text("\n".join(lines), encoding="utf-8")
    job = tiny_job(
        {
            "schema": "text",
            "train": [{"path": str(corpus), "format": "jsonl"}],
            "preprocessing": {"max_seq_length": 32, "pii": {"kinds": ["email"]}},
        },
        "pii",
    )

    events, root = _run(job, tmp_path / "runs")

    assert events[-1].type is EventType.RUN_FINISHED, _log(root)
    diagnosis = next(e.data for e in events if e.type is EventType.DIAGNOSIS)
    assert diagnosis["code"] == "pii_redacted"
    assert diagnosis["rows_affected"] == 16
    assert diagnosis["matches"] == {"email": 16}
