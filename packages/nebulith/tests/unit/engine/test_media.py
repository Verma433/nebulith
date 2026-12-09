from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile
from media_models import (
    EXAMPLE_DATASETS,
    qwen2_audio_processor,
    qwen2_vl_processor,
    whisper_processor,
)

from nebulith.data import DataError
from nebulith.engine.media import (
    IGNORE_INDEX,
    MediaChatCollator,
    SpeechCollator,
    apply_transcription,
    check_media_support,
    decode_audio,
    decode_video,
    media_token_ids,
    transcript_limit,
)
from nebulith.spec.data import TranscriptionSettings, TranscriptionTask

AUDIO = EXAMPLE_DATASETS / "audio"
VIDEOS = EXAMPLE_DATASETS / "videos"


def _chat(answer: str = "a low tone") -> list[dict[str, Any]]:
    return [
        {"role": "user", "content": "what do you hear"},
        {"role": "assistant", "content": answer},
    ]


def test_audio_is_mixed_to_mono_and_resampled(tmp_path: Path) -> None:
    stereo = np.stack([np.ones(22_050), -np.ones(22_050) * 0.5], axis=1) * 0.2
    path = tmp_path / "stereo.wav"
    soundfile.write(path, stereo, 22_050)

    samples = decode_audio(str(path), 16_000)

    assert samples.dtype == np.float32
    assert samples.ndim == 1
    assert abs(len(samples) - 16_000) <= 1
    assert np.allclose(samples[100:-100], 0.05, atol=1e-3)


def test_audio_decodes_from_dataset_bytes() -> None:
    raw = (AUDIO / "low-tone.wav").read_bytes()

    samples = decode_audio({"bytes": raw, "path": "low-tone.wav"}, 16_000)

    assert len(samples) == 16_000


def test_undecodable_audio_is_a_data_error(tmp_path: Path) -> None:
    path = tmp_path / "notes.wav"
    path.write_text("not audio", encoding="utf-8")

    with pytest.raises(DataError, match="cannot decode audio"):
        decode_audio(str(path), 16_000)


def test_video_frames_are_taken_at_even_intervals() -> None:
    clip = decode_video(str(VIDEOS / "red-fade.mp4"), 4)
    frames = clip.frames

    assert frames.shape == (4, 48, 64, 3)
    assert clip.metadata == {
        "total_num_frames": 16,
        "fps": 8.0,
        "duration": 2.0,
        "frames_indices": [0, 5, 10, 15],
    }
    brightness = frames[..., 0].mean(axis=(1, 2))
    assert list(brightness) == sorted(brightness)
    assert brightness[0] < brightness[-1]


def test_short_videos_spread_their_frames_evenly() -> None:
    clip = decode_video(str(VIDEOS / "blue-fade.mp4"), 32)

    assert clip.frames.shape[0] == 32
    assert clip.indices == [index for index in range(16) for _ in range(2)]
    assert np.array_equal(clip.frames[0], clip.frames[1])


def test_undecodable_video_is_a_data_error(tmp_path: Path) -> None:
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"\x00" * 64)

    with pytest.raises(DataError, match="cannot decode video"):
        decode_video(str(path), 4)


def _audio_collator(**options: Any) -> MediaChatCollator:
    return MediaChatCollator(
        qwen2_audio_processor(),
        max_length=options.pop("max_length", 512),
        video_frames=2,
        **options,
    )


def test_media_join_the_first_user_turn_when_content_is_text() -> None:
    collator = _audio_collator()
    messages = [{"role": "system", "content": "listen"}, *_chat()]

    conversation = collator.conversation(
        {"messages": messages, "audio": [str(AUDIO / "low-tone.wav")]}
    )

    assert conversation[0]["content"] == [{"type": "text", "text": "listen"}]
    first_user = conversation[1]["content"]
    assert [part["type"] for part in first_user] == ["audio", "text"]
    assert isinstance(first_user[0]["audio"], np.ndarray)


def test_placeholders_are_filled_in_order() -> None:
    collator = _audio_collator()
    content = [
        {"type": "text", "text": "first"},
        {"type": "audio"},
        {"type": "text", "text": "then"},
        {"type": "audio"},
    ]
    row = {
        "messages": [{"role": "user", "content": content}, {"role": "assistant", "content": "ok"}],
        "audio": [str(AUDIO / "low-tone.wav"), str(AUDIO / "high-tone.wav")],
    }

    parts = collator.conversation(row)[0]["content"]

    assert [part["type"] for part in parts] == ["text", "audio", "text", "audio"]
    assert not np.array_equal(parts[1]["audio"], parts[3]["audio"])


def test_more_placeholders_than_media_is_a_data_error() -> None:
    row = {
        "messages": [
            {"role": "user", "content": [{"type": "audio"}, {"type": "audio"}]},
            {"role": "assistant", "content": "ok"},
        ],
        "audio": [str(AUDIO / "low-tone.wav")],
    }

    with pytest.raises(DataError, match="more audio parts"):
        _audio_collator().conversation(row)


def test_parts_that_name_their_own_file_are_refused() -> None:
    row = {
        "messages": [
            {"role": "user", "content": [{"type": "audio", "path": "clip.wav"}]},
            {"role": "assistant", "content": "ok"},
        ],
    }

    with pytest.raises(DataError, match="names its own file"):
        _audio_collator().conversation(row)


def test_placeholders_are_filled_after_a_dataset_round_trip() -> None:
    from datasets import Dataset  # noqa: PLC0415

    placeholder = [{"type": "audio"}, {"type": "text", "text": "what do you hear"}]
    rows = [
        {
            "messages": [{"role": "user", "content": placeholder}],
            "audio": [str(AUDIO / "low-tone.wav")],
        },
        {
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "hi", "path": None}]}
            ],
            "audio": [],
        },
    ]
    stored = Dataset.from_list(rows)[0]

    parts = _audio_collator().conversation(stored)[0]["content"]

    assert stored["messages"][0]["content"][0]["path"] is None
    assert isinstance(parts[0]["audio"], np.ndarray)


def test_processors_must_take_each_media_column() -> None:
    check_media_support(qwen2_audio_processor(), ["messages", "audio"])
    check_media_support(qwen2_vl_processor(), ["messages", "images", "videos"])

    with pytest.raises(DataError, match="does not take videos"):
        check_media_support(qwen2_audio_processor(), ["messages", "videos"])


def test_labels_leave_out_padding_and_audio_tokens() -> None:
    collator = _audio_collator()
    rows = [
        {"messages": _chat(), "audio": [str(AUDIO / "low-tone.wav")]},
        {"messages": _chat("a high tone indeed"), "audio": str(AUDIO / "high-tone.wav")},
    ]

    batch = collator(rows)

    labels, ids = batch["labels"], batch["input_ids"]
    audio_ids = media_token_ids(collator.processor)
    assert audio_ids
    assert not np.isin(labels.numpy(), audio_ids).any()
    assert np.isin(ids.numpy(), audio_ids).any()
    assert (labels[batch["attention_mask"] == 0] == IGNORE_INDEX).all()
    assert "input_features" in batch


def test_completion_only_loss_keeps_only_the_answer() -> None:
    collator = _audio_collator(completion_only=True)
    batch = collator([{"messages": _chat(), "audio": [str(AUDIO / "low-tone.wav")]}])

    trained = batch["input_ids"][batch["labels"] != IGNORE_INDEX]
    text = collator.processor.tokenizer.decode(trained)
    assert text.split() == ["a", "low", "tone"]


def test_completion_only_loss_needs_a_final_answer() -> None:
    collator = _audio_collator(completion_only=True)
    row = {"messages": [{"role": "user", "content": "hi"}], "audio": []}

    with pytest.raises(DataError, match="end with an assistant turn"):
        collator([row])


def test_long_samples_lose_their_end() -> None:
    collator = _audio_collator(max_length=2048)
    full = collator([{"messages": _chat(), "audio": [str(AUDIO / "low-tone.wav")]}])
    length = full["input_ids"].shape[1]

    cut = _audio_collator(max_length=length - 2)(
        [{"messages": _chat(), "audio": [str(AUDIO / "low-tone.wav")]}]
    )

    assert cut["input_ids"].shape[1] == length - 2
    assert cut["labels"].shape == cut["attention_mask"].shape == cut["input_ids"].shape


def test_cutting_into_media_tokens_is_a_data_error() -> None:
    with pytest.raises(DataError, match="max_seq_length"):
        _audio_collator(max_length=16)(
            [{"messages": _chat(), "audio": [str(AUDIO / "low-tone.wav")]}]
        )


def test_videos_become_frames_of_the_processor() -> None:
    collator = MediaChatCollator(qwen2_vl_processor(), max_length=512, video_frames=4)

    batch = collator([{"messages": _chat("red"), "videos": [str(VIDEOS / "red-fade.mp4")]}])

    assert "pixel_values_videos" in batch
    assert batch["video_grid_thw"][0, 0] == 2
    assert not np.isin(batch["labels"].numpy(), media_token_ids(collator.processor)).any()


def test_speech_labels_are_padded_with_the_ignore_index() -> None:
    processor = whisper_processor()
    collator = SpeechCollator(processor, max_length=32, decoder_start_token_id=None)

    batch = collator(
        [
            {"audio": str(AUDIO / "low-tone.wav"), "text": "a low tone"},
            {"audio": str(AUDIO / "rising-chirp.wav"), "text": "a rising chirp to high"},
        ]
    )

    assert batch["input_features"].shape[:2] == (2, 80)
    assert batch["labels"].shape[0] == 2
    assert (batch["labels"][0, 3:] == IGNORE_INDEX).all()


def test_recordings_longer_than_the_model_hears_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "meeting.wav"
    soundfile.write(path, np.zeros(16_000 * 45, dtype=np.float32), 16_000)
    collator = SpeechCollator(whisper_processor(), max_length=32, decoder_start_token_id=None)

    with pytest.raises(DataError, match="lasts 45 s; this model hears at most 30 s"):
        collator([{"audio": str(path), "text": "a long meeting"}])


def test_transcripts_stop_at_the_decoder_positions() -> None:
    class Whisper:
        max_target_positions = 448

    assert transcript_limit(Whisper(), 2048) == 448
    assert transcript_limit(Whisper(), 128) == 128
    assert transcript_limit(object(), 2048) == 2048


def test_a_leading_decoder_start_is_left_to_the_model() -> None:
    processor = whisper_processor()
    start = processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
    plain = SpeechCollator(processor, max_length=32, decoder_start_token_id=None)
    row = {"audio": str(AUDIO / "low-tone.wav"), "text": "<|startoftranscript|> a low tone"}

    stripped = SpeechCollator(processor, max_length=32, decoder_start_token_id=start)([row])

    assert plain([row])["labels"][0, 0] == start
    assert stripped["labels"][0].tolist() == plain([row])["labels"][0, 1:].tolist()


class _PrefixTokenizer:
    def __init__(self) -> None:
        self.prefix: dict[str, Any] = {}

    def set_prefix_tokens(self, **prefix: Any) -> None:
        self.prefix = prefix


class _Generation:
    language: str | None = None
    task: str | None = None


def test_language_and_task_set_the_prefix_and_generation() -> None:
    tokenizer, generation = _PrefixTokenizer(), _Generation()
    settings = TranscriptionSettings(language="hindi", task=TranscriptionTask.TRANSLATE)

    apply_transcription(settings, tokenizer, generation)  # pyright: ignore[reportArgumentType]

    assert tokenizer.prefix == {"language": "hindi", "task": "translate"}
    assert (generation.language, generation.task) == ("hindi", "translate")


def test_a_language_needs_a_model_with_language_prefixes() -> None:
    with pytest.raises(DataError, match="no language or task prefix"):
        apply_transcription(
            TranscriptionSettings(language="en"),
            whisper_processor().tokenizer,
            None,
        )


def test_default_transcription_changes_nothing() -> None:
    tokenizer = _PrefixTokenizer()

    apply_transcription(TranscriptionSettings(), tokenizer, None)  # pyright: ignore[reportArgumentType]

    assert tokenizer.prefix == {}
