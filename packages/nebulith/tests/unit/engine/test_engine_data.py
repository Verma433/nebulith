import json
import re
from pathlib import Path
from typing import Any, cast

import pytest
from datasets import Dataset, IterableDataset

from nebulith.engine.data import (
    attach_media,
    deduplicate,
    load_splits,
    pii_summary,
    raw_rows,
    read_source,
    to_trainer_format,
    training_rows,
)
from nebulith.engine.errors import DataError
from nebulith.spec import TrainingJob, with_changes
from nebulith.spec.data import DataFormat, DataSchema, DatasetSource, PiiFilter
from nebulith.spec.model import ModelArchitecture

EXAMPLES = Path(__file__).parents[5] / "examples" / "datasets"
CHAT = [
    {"role": "user", "content": "What is 2 plus 2?"},
    {"role": "assistant", "content": "4."},
]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def test_read_source_applies_column_mapping(tmp_path: Path) -> None:
    path = _write_jsonl(tmp_path / "data.jsonl", [{"conversation": CHAT, "extra": 1}])
    source = DatasetSource(
        path=str(path), format=DataFormat.JSONL, columns={"messages": "conversation"}
    )

    dataset = read_source(source, DataSchema.CHAT)

    assert dataset.column_names == ["messages"]
    assert dataset[0]["messages"] == CHAT


def test_read_source_reads_tsv(tmp_path: Path) -> None:
    path = tmp_path / "data.tsv"
    path.write_text("text\nfirst line\nsecond line\n", encoding="utf-8")

    dataset = read_source(DatasetSource(path=str(path), format=DataFormat.TSV), DataSchema.TEXT)

    assert dataset["text"] == ["first line", "second line"]


@pytest.mark.parametrize(
    ("columns", "message"),
    [({"messages": "dialog"}, "do not exist"), ({}, "needs ['messages']")],
)
def test_read_source_explains_column_problems(
    tmp_path: Path, columns: dict[str, str], message: str
) -> None:
    path = _write_jsonl(tmp_path / "data.jsonl", [{"conversation": CHAT}])
    source = DatasetSource(path=str(path), format=DataFormat.JSONL, columns=columns)

    with pytest.raises(DataError, match=re.escape(message)):
        read_source(source, DataSchema.CHAT)


def test_missing_file_is_a_data_error(tmp_path: Path) -> None:
    source = DatasetSource(path=str(tmp_path / "absent.jsonl"), format=DataFormat.JSONL)

    with pytest.raises(DataError, match="cannot read"):
        read_source(source, DataSchema.CHAT)


@pytest.mark.parametrize("conversational", [True, False])
def test_instruction_rows_become_prompt_completion(*, conversational: bool) -> None:
    dataset = Dataset.from_list([{"instruction": "Add", "input": "2 and 2", "output": "4"}])

    row = to_trainer_format(
        dataset, DataSchema.INSTRUCTION, conversational=conversational, completion_only=False
    )[0]

    if conversational:
        assert row["prompt"] == [{"role": "user", "content": "Add\n\n2 and 2"}]
        assert row["completion"] == [{"role": "assistant", "content": "4"}]
    else:
        assert row == {"prompt": "Add\n\n2 and 2", "completion": "4"}


def test_completion_only_chat_splits_last_assistant_turn() -> None:
    dataset = Dataset.from_list([{"messages": CHAT}])

    row = to_trainer_format(dataset, DataSchema.CHAT, conversational=True, completion_only=True)[0]

    assert row == {"prompt": CHAT[:1], "completion": CHAT[1:]}


def test_completion_only_chat_rejects_trailing_user_turn() -> None:
    dataset = Dataset.from_list([{"messages": CHAT[:1]}])

    with pytest.raises(DataError, match="assistant turn"):
        to_trainer_format(dataset, DataSchema.CHAT, conversational=True, completion_only=True)


def test_unpaired_preference_labels_are_booleans() -> None:
    dataset = Dataset.from_list([{"prompt": "p", "completion": "c", "label": 1}])

    row = to_trainer_format(
        dataset, DataSchema.UNPAIRED_PREFERENCE, conversational=False, completion_only=False
    )[0]

    assert row["label"] is True


def test_deduplicate_keeps_first_occurrence() -> None:
    dataset = Dataset.from_list([{"text": "a"}, {"text": "b"}, {"text": "a"}])

    assert deduplicate(dataset)["text"] == ["a", "b"]


def test_deduplicate_compares_images_by_their_file(tmp_path: Path) -> None:
    from datasets import Image as ImageFeature  # noqa: PLC0415
    from datasets import List as FeatureList  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    red, blue = tmp_path / "red.png", tmp_path / "blue.png"
    Image.new("RGB", (4, 4), (255, 0, 0)).save(red)
    Image.new("RGB", (4, 4), (0, 0, 255)).save(blue)
    rows = [{"messages": CHAT, "images": [str(path)]} for path in (red, blue, red)]
    dataset = Dataset.from_list(rows).cast_column("images", FeatureList(ImageFeature()))

    kept = deduplicate(dataset)

    assert len(kept) == 2
    assert {image.size for row in kept for image in cast(dict[str, Any], row)["images"]} == {(4, 4)}


def test_load_splits_dedupes_and_holds_out_validation(job: TrainingJob, tmp_path: Path) -> None:
    rows = [{"text": f"row {index}"} for index in range(20)] + [{"text": "row 0"}]
    path = _write_jsonl(tmp_path / "text.jsonl", rows)
    job = with_changes(
        job,
        {
            "data.schema": "text",
            "data.train": [{"path": str(path), "format": "jsonl"}],
            "data.validation.split_ratio": 0.25,
            "data.preprocessing.deduplicate": True,
            "training.objective": "continued_pretrain",
        },
    )

    train, evaluation = load_splits(job, conversational=False)

    assert isinstance(train, Dataset)
    assert isinstance(evaluation, Dataset)
    assert (len(train), len(evaluation)) == (15, 5)
    assert set(train["text"]).isdisjoint(evaluation["text"])


def test_documents_become_text_rows(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("# Notes\n\nalpha", encoding="utf-8")
    (tmp_path / "b.html").write_text("<p>beta</p>", encoding="utf-8")
    (tmp_path / "blank.txt").write_text("", encoding="utf-8")
    source = DatasetSource(path=str(tmp_path), format=DataFormat.DOCUMENTS)

    dataset = read_source(source, DataSchema.TEXT)

    assert dataset.column_names == ["text"]
    assert dataset["text"] == ["Notes\n\nalpha", "beta"]


def test_streamed_shards_are_read_lazily_and_mapped(job: TrainingJob, tmp_path: Path) -> None:
    for shard in range(3):
        rows = [{"body": f"shard {shard} row {row}", "id": row} for row in range(4)]
        _write_jsonl(tmp_path / f"part-{shard:02d}.jsonl", rows)
    streamed = with_changes(
        job,
        {
            "data.schema": "text",
            "data.streaming": True,
            "data.train": [
                {
                    "path": str(tmp_path / "part-{00..02}.jsonl"),
                    "format": "jsonl",
                    "columns": {"text": "body"},
                }
            ],
            "training.objective": "continued_pretrain",
            "training.hyperparameters.max_steps": 10,
        },
    )

    train, evaluation = load_splits(streamed, conversational=False)

    assert isinstance(train, IterableDataset)
    assert evaluation is None
    texts = sorted(row["text"] for row in train)
    assert len(texts) == 12
    assert texts[0] == "shard 0 row 0"
    assert set(next(iter(train))) == {"text"}


def test_raw_rows_and_training_rows_stream_the_samples(job: TrainingJob, tmp_path: Path) -> None:
    path = _write_jsonl(tmp_path / "data.jsonl", [{"text": "a"}, {"text": "b"}])
    source = DatasetSource(path=str(path), format=DataFormat.JSONL)
    text_job = with_changes(job, {"data.schema": "text", "data.train": [source.model_dump()]})

    assert list(raw_rows(source)) == [{"text": "a"}, {"text": "b"}]
    assert list(training_rows(text_job)) == [{"text": "a"}, {"text": "b"}]


@pytest.mark.parametrize("streaming", [False, True])
def test_personal_data_is_redacted_before_training(
    job: TrainingJob, tmp_path: Path, *, streaming: bool
) -> None:
    rows = [{"text": f"row {index} from user{index}@example.com"} for index in range(4)]
    path = _write_jsonl(tmp_path / "pii.jsonl", rows)
    changes: dict[str, Any] = {
        "data.schema": "text",
        "data.train": [{"path": str(path), "format": "jsonl"}],
        "data.preprocessing.pii": {"action": "redact", "placeholder": "<{kind}>"},
        "training.objective": "continued_pretrain",
    }
    if streaming:
        changes |= {"data.streaming": True, "training.hyperparameters.max_steps": 2}
    job = with_changes(job, changes)

    train, _evaluation = load_splits(job, conversational=False)

    texts = sorted(str(cast("dict[str, Any]", row)["text"]) for row in train)
    assert texts == [f"row {index} from <EMAIL>" for index in range(4)]


def test_the_summary_counts_personal_data_before_redaction(
    job: TrainingJob, tmp_path: Path
) -> None:
    rows = [{"text": "a@b.io and 10.0.0.1"}, {"text": "clean"}]
    path = _write_jsonl(tmp_path / "pii.jsonl", rows)
    job = with_changes(
        job, {"data.schema": "text", "data.train": [{"path": str(path), "format": "jsonl"}]}
    )

    summary = pii_summary(job, PiiFilter())

    assert summary == {
        "rows_scanned": 2,
        "rows_affected": 1,
        "matches": {"email": 1, "ip_address": 1},
    }


def _vision_data(tmp_path: Path) -> Path:
    from PIL import Image  # noqa: PLC0415

    (tmp_path / "images").mkdir()
    Image.new("RGB", (8, 8), (255, 0, 0)).save(tmp_path / "images" / "red.png")
    rows = [{"messages": CHAT, "images": ["images/red.png"]}, {"messages": CHAT, "images": []}]
    return _write_jsonl(tmp_path / "vision.jsonl", rows)


def test_vision_runs_load_images_relative_to_the_dataset(job: TrainingJob, tmp_path: Path) -> None:
    data = _vision_data(tmp_path)
    text_only_job = with_changes(
        job, {"data.schema": "chat", "data.train": [{"path": str(data), "format": "jsonl"}]}
    )
    vision = with_changes(text_only_job, {"model.architecture": "vision"})

    train, _ = load_splits(vision, conversational=True)
    text_only, _ = load_splits(text_only_job, conversational=True)

    rows = [cast(dict[str, Any], row) for row in cast(Dataset, train)]
    assert sorted(len(row["images"]) for row in rows) == [0, 1]
    loaded = next(row["images"][0] for row in rows if row["images"])
    assert loaded.size == (8, 8)
    assert "images" not in cast(Dataset, text_only).column_names


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("https://example.com/a.png", "files on the compute target"),
        ("missing.png", "does not exist"),
    ],
)
def test_vision_runs_refuse_remote_or_missing_images(
    job: TrainingJob, tmp_path: Path, name: str, message: str
) -> None:
    data = _write_jsonl(tmp_path / "vision.jsonl", [{"messages": CHAT, "images": [name]}])
    vision = with_changes(
        job,
        {
            "model.architecture": "vision",
            "data.schema": "chat",
            "data.train": [{"path": str(data), "format": "jsonl"}],
        },
    )

    with pytest.raises(DataError, match=message):
        load_splits(vision, conversational=True)


def _media_job(job: TrainingJob, name: str, architecture: str, schema: str = "chat") -> TrainingJob:
    return with_changes(
        job,
        {
            "model.architecture": architecture,
            "data.schema": schema,
            "data.train": [{"path": str(EXAMPLES / name), "format": "jsonl"}],
        },
    )


def test_audio_and_video_paths_resolve_against_the_dataset_folder(job: TrainingJob) -> None:
    audio, _ = load_splits(
        _media_job(job, "tiny-audio-chat.jsonl", "multimodal"), conversational=True
    )
    video, _ = load_splits(_media_job(job, "tiny-video.jsonl", "vision"), conversational=True)

    recordings = [cast(dict[str, Any], row)["audio"][0] for row in cast(Dataset, audio)]
    clips = [cast(dict[str, Any], row)["videos"][0] for row in cast(Dataset, video)]
    assert all(Path(path).is_absolute() and Path(path).is_file() for path in recordings + clips)
    assert "messages" in cast(Dataset, audio).column_names


def test_transcripts_keep_one_recording_per_row(job: TrainingJob) -> None:
    speech = _media_job(job, "tiny-transcription.jsonl", "speech", "transcription")

    train, _ = load_splits(speech, conversational=False)

    row = cast(dict[str, Any], cast(Dataset, train)[0])
    assert sorted(row) == ["audio", "text"]
    assert Path(row["audio"]).is_file()


def test_media_chats_keep_whole_conversations_for_completion_only_loss(job: TrainingJob) -> None:
    audio = with_changes(
        _media_job(job, "tiny-audio-chat.jsonl", "multimodal"),
        {"data.preprocessing.completion_only_loss": True},
    )

    train, _ = load_splits(audio, conversational=True)

    assert sorted(cast(Dataset, train).column_names) == ["audio", "messages"]


def test_a_model_that_cannot_take_a_column_is_a_data_error(job: TrainingJob) -> None:
    vision = _media_job(job, "tiny-audio-chat.jsonl", "vision")

    with pytest.raises(DataError, match="vision models do not take audio; set model"):
        load_splits(vision, conversational=True)


def test_text_models_drop_audio_and_video_columns(job: TrainingJob) -> None:
    text_only = _media_job(job, "tiny-video.jsonl", "causal")

    train, _ = load_splits(text_only, conversational=True)

    assert cast(Dataset, train).column_names == ["messages"]


def test_hub_audio_stays_undecoded_for_the_collator() -> None:
    from datasets import Audio  # noqa: PLC0415

    from nebulith.engine.data import attach_files  # noqa: PLC0415

    recording = str(EXAMPLES / "audio" / "low-tone.wav")
    dataset = Dataset.from_dict({"audio": [recording], "text": ["a low tone"]})
    dataset = dataset.cast_column("audio", Audio())
    source = DatasetSource(path="org/speech", format=DataFormat.HF)

    attached = attach_files(dataset, source, "audio")

    value = cast(dict[str, Any], attached[0])["audio"]
    assert value["path"] == recording


def _with_recording(folder: Path) -> Path:
    (folder / "tone.wav").write_bytes((EXAMPLES / "audio" / "low-tone.wav").read_bytes())
    return folder / "tone.wav"


def _attached(path: Path, schema: DataSchema, architecture: ModelArchitecture) -> Dataset:
    source = DatasetSource(path=str(path), format=DataFormat.JSONL)
    accepted = frozenset({"audio"})
    return attach_media(read_source(source, schema), source, accepted, architecture)


def test_chat_rows_may_leave_out_their_media(tmp_path: Path) -> None:
    recording = _with_recording(tmp_path)
    rows = [{"messages": CHAT, "audio": "tone.wav"}, {"messages": CHAT}]
    path = _write_jsonl(tmp_path / "chat.jsonl", rows)

    attached = _attached(path, DataSchema.CHAT, ModelArchitecture.MULTIMODAL)

    assert attached["audio"] == [[str(recording)], []]


def test_media_may_be_named_as_a_mapping_with_a_path(tmp_path: Path) -> None:
    recording = _with_recording(tmp_path)
    path = _write_jsonl(
        tmp_path / "chat.jsonl", [{"messages": CHAT, "audio": {"path": "tone.wav"}}]
    )

    attached = _attached(path, DataSchema.CHAT, ModelArchitecture.MULTIMODAL)

    assert attached["audio"] == [[str(recording)]]


def test_a_transcript_needs_exactly_one_recording(tmp_path: Path) -> None:
    _with_recording(tmp_path)
    path = _write_jsonl(tmp_path / "speech.jsonl", [{"audio": ["tone.wav"], "text": "a tone"}])

    with pytest.raises(DataError, match="one audio recording, not a list"):
        _attached(path, DataSchema.TRANSCRIPTION, ModelArchitecture.SPEECH)


def test_hub_lists_of_audio_stay_undecoded() -> None:
    from datasets import Audio  # noqa: PLC0415
    from datasets import List as FeatureList  # noqa: PLC0415

    from nebulith.engine.data import attach_files  # noqa: PLC0415

    recording = str(EXAMPLES / "audio" / "low-tone.wav")
    dataset = Dataset.from_dict({"messages": [CHAT], "audio": [[recording]]})
    dataset = dataset.cast_column("audio", FeatureList(Audio()))
    source = DatasetSource(path="org/audio-chats", format=DataFormat.HF)

    attached = attach_files(dataset, source, "audio")

    assert cast(dict[str, Any], attached[0])["audio"][0]["path"] == recording


def test_prompt_data_keeps_every_column_for_the_rewards(tmp_path: Path) -> None:
    path = _write_jsonl(tmp_path / "data.jsonl", [{"question": "What is 2 plus 2?", "answer": "4"}])
    source = DatasetSource(path=str(path), format=DataFormat.JSONL, columns={"prompt": "question"})

    dataset = read_source(source, DataSchema.PROMPT)
    chat = to_trainer_format(dataset, DataSchema.PROMPT, conversational=True, completion_only=False)
    plain = to_trainer_format(
        dataset, DataSchema.PROMPT, conversational=False, completion_only=False
    )

    assert sorted(dataset.column_names) == ["answer", "prompt"]
    assert chat[0] == {"prompt": [{"role": "user", "content": "What is 2 plus 2?"}], "answer": "4"}
    assert plain[0] == {"prompt": "What is 2 plus 2?", "answer": "4"}
