"""Decoding audio and video, and batching chats and recordings for models that take them."""

import io
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, BinaryIO, cast

import numpy as np
import torch
from transformers import PreTrainedTokenizerBase, ProcessorMixin

from nebulith.data import DataError, Row
from nebulith.spec.data import TranscriptionSettings, TranscriptionTask

IGNORE_INDEX = -100
DEFAULT_SAMPLING_RATE = 16_000
PART_TYPES = {"images": "image", "audio": "audio", "videos": "video"}
PLACEMENT_ORDER = ("images", "videos", "audio")
VIDEO_METADATA = "video_metadata"
PROCESSOR_PARTS = {
    "images": ("image_processor",),
    "videos": ("video_processor",),
    "audio": ("feature_extractor", "audio_processor"),
}

Message = dict[str, Any]
Media = Any


def decode_audio(source: object, sampling_rate: int) -> np.ndarray:
    """Mono float32 samples at `sampling_rate`, from a path or a Hub audio value."""
    import soundfile  # noqa: PLC0415 - engine dependency, imported when audio is used
    import soxr  # noqa: PLC0415

    try:
        samples, rate = soundfile.read(_open(source), dtype="float32", always_2d=True)
    except RuntimeError as exc:
        raise DataError(
            f"cannot decode audio {_name(source)}: {exc}. Use WAV, FLAC, MP3 or OGG files"
        ) from exc
    mono = samples.mean(axis=1)
    if rate != sampling_rate:
        mono = soxr.resample(mono, rate, sampling_rate)
    return np.asarray(mono, dtype=np.float32)


@dataclass(frozen=True)
class Clip:
    """Frames shaped (frames, height, width, 3), and where they come from in the video."""

    frames: np.ndarray
    fps: float | None
    total_frames: int
    indices: list[int]

    @property
    def metadata(self) -> dict[str, Any]:
        """The processor's video metadata, for models that write frame timestamps."""
        duration = self.total_frames / self.fps if self.fps else None
        return {
            "total_num_frames": self.total_frames,
            "fps": self.fps,
            "duration": duration,
            "frames_indices": self.indices,
        }


def decode_video(source: object, frames: int) -> Clip:
    """`frames` RGB frames taken at even intervals."""
    import av  # noqa: PLC0415 - engine dependency, imported when video is used
    from av.error import FFmpegError  # noqa: PLC0415

    try:
        total = _frame_count(source)
        positions = np.linspace(0, max(total - 1, 0), frames).round().astype(int).tolist()
        wanted = set(positions)
        decoded: dict[int, np.ndarray] = {}
        with av.open(_open(source), mode="r") as container:
            stream = container.streams.video[0]
            rate = stream.average_rate or stream.guessed_rate
            for index, frame in enumerate(container.decode(stream)):
                if index in wanted:
                    decoded[index] = frame.to_ndarray(format="rgb24")
                if index >= positions[-1]:
                    break
    except (FFmpegError, IndexError) as exc:
        raise DataError(f"cannot decode video {_name(source)}: {exc}") from exc
    if not decoded:
        raise DataError(f"video {_name(source)} has no frames")
    last = max(decoded)
    indices = [position if position in decoded else last for position in positions]
    return Clip(
        frames=np.stack([decoded[index] for index in indices]),
        fps=float(rate) if rate else None,
        total_frames=max(total, last + 1),
        indices=indices,
    )


def media_token_ids(processor: ProcessorMixin) -> list[int]:
    """Placeholder tokens that the processor expands into image, audio or video features."""
    tokenizer = processor_tokenizer(processor)
    ids: set[int] = set()
    for kind in ("image", "audio", "video"):
        value = getattr(processor, f"{kind}_token_id", None)
        if isinstance(value, int):
            ids.add(value)
            continue
        token = getattr(processor, f"{kind}_token", None)
        if isinstance(token, str):
            converted = tokenizer.convert_tokens_to_ids(token)
            if isinstance(converted, int) and converted != tokenizer.unk_token_id:
                ids.add(converted)
    return sorted(ids)


def processor_tokenizer(processor: ProcessorMixin) -> PreTrainedTokenizerBase:
    return cast(PreTrainedTokenizerBase, processor.tokenizer)  # pyright: ignore[reportAttributeAccessIssue]


def sampling_rate(processor: ProcessorMixin) -> int:
    for name in PROCESSOR_PARTS["audio"]:
        rate = getattr(getattr(processor, name, None), "sampling_rate", None)
        if isinstance(rate, int):
            return rate
    return DEFAULT_SAMPLING_RATE


def check_media_support(processor: ProcessorMixin, columns: Sequence[str]) -> None:
    """Fail before training when the model's processor cannot take a media column."""
    for column in columns:
        parts = PROCESSOR_PARTS.get(column)
        if parts and not any(getattr(processor, name, None) is not None for name in parts):
            raise DataError(
                f"this model's processor does not take {column}; "
                f"remove the {column} column or choose a model that takes {column}"
            )


@dataclass
class MediaChatCollator:
    """Renders, tokenizes and extracts features of chats with images, audio and videos."""

    processor: ProcessorMixin
    max_length: int
    video_frames: int
    completion_only: bool = False
    _media_ids: list[int] = field(init=False)
    _rate: int = field(init=False)

    def __post_init__(self) -> None:
        processor_tokenizer(self.processor).padding_side = "right"
        self._media_ids = media_token_ids(self.processor)
        self._rate = sampling_rate(self.processor)

    def __call__(self, rows: Sequence[Row]) -> dict[str, torch.Tensor]:
        conversations = [self.conversation(row) for row in rows]
        batch = self._encode(conversations, generation=False)
        labels = batch["input_ids"].clone()
        labels[batch["attention_mask"] == 0] = IGNORE_INDEX
        for token in self._media_ids:
            labels[labels == token] = IGNORE_INDEX
        if self.completion_only:
            prompts = [_prompt(conversation) for conversation in conversations]
            lengths = self._encode(prompts, generation=True)["attention_mask"].sum(dim=1)
            for row, length in enumerate(lengths.tolist()):
                labels[row, :length] = IGNORE_INDEX
        batch["labels"] = labels
        return self._truncate(batch)

    def conversation(self, row: Row) -> list[Message]:
        media = {
            column: deque(self._decode(column, value) for value in _values(row.get(column)))
            for column in PART_TYPES
        }
        messages = [_with_parts(message) for message in row["messages"]]
        for message in messages:
            message["content"] = [_fill(part, media) for part in message["content"]]
        leftover = [
            _part(PART_TYPES[column], value)
            for column in PLACEMENT_ORDER
            for value in media[column]
        ]
        if leftover:
            first = next((m for m in messages if m.get("role") == "user"), None)
            if first is None:
                raise DataError("a conversation with media needs a user turn to place them in")
            first["content"] = [*leftover, *first["content"]]
        return messages

    def _decode(self, column: str, value: object) -> Media:
        match column:
            case "audio":
                return decode_audio(value, self._rate)
            case "videos":
                return decode_video(value, self.video_frames)
            case _:
                return value

    def _encode(self, conversations: list[list[Message]], *, generation: bool) -> Any:
        options: dict[str, Any] = {"padding": True}
        parts = {
            part["type"] for messages in conversations for m in messages for part in m["content"]
        }
        if "video" in parts:
            options["do_sample_frames"] = False
            options["video_metadata"] = [
                part[VIDEO_METADATA]
                for messages in conversations
                for m in messages
                for part in m["content"]
                if part["type"] == "video" and VIDEO_METADATA in part
            ]
        if "audio" in parts:
            options["sampling_rate"] = self._rate
        return self.processor.apply_chat_template(
            cast("Any", conversations),
            add_generation_prompt=generation,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs=options,
        )

    def _truncate(self, batch: Any) -> dict[str, torch.Tensor]:
        input_ids = batch["input_ids"]
        length = input_ids.shape[1]
        if length <= self.max_length:
            return dict(batch)
        cut = input_ids[:, self.max_length :]
        if self._media_ids and torch.isin(cut, torch.tensor(self._media_ids)).any():
            raise DataError(
                f"a sample needs more than {self.max_length} tokens to hold its media; "
                "raise data.preprocessing.max_seq_length or use fewer video frames"
            )
        rows = input_ids.shape[0]
        return {
            key: value[:, : self.max_length]
            if isinstance(value, torch.Tensor) and tuple(value.shape) == (rows, length)
            else value
            for key, value in batch.items()
        }


@dataclass
class SpeechCollator:
    """Turns recordings into the feature extractor's inputs and transcripts into labels."""

    processor: ProcessorMixin
    max_length: int
    decoder_start_token_id: int | None
    _rate: int = field(init=False)

    def __post_init__(self) -> None:
        processor_tokenizer(self.processor).padding_side = "right"
        self._rate = sampling_rate(self.processor)

    def __call__(self, rows: Sequence[Row]) -> dict[str, torch.Tensor]:
        extractor: Any = getattr(self.processor, "feature_extractor")  # noqa: B009
        recordings = [decode_audio(row["audio"], self._rate) for row in rows]
        limit = getattr(extractor, "n_samples", None)
        for row, recording in zip(rows, recordings, strict=True):
            if isinstance(limit, int) and len(recording) > limit:
                raise DataError(
                    f"recording {_name(row['audio'])} lasts {len(recording) / self._rate:.0f} s; "
                    f"this model hears at most {limit / self._rate:.0f} s, so the rest of its "
                    "transcript would be learned without audio. Split it into shorter clips"
                )
        batch = dict(extractor(recordings, sampling_rate=self._rate, return_tensors="pt"))
        tokenizer = processor_tokenizer(self.processor)
        encoded = tokenizer(
            [str(row["text"]) for row in rows],
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        labels = encoded["input_ids"].masked_fill(encoded["attention_mask"] == 0, IGNORE_INDEX)
        start = self.decoder_start_token_id
        if start is not None and labels.shape[1] > 1 and bool((labels[:, 0] == start).all()):
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch


def transcript_limit(config: object, max_seq_length: int) -> int:
    """Transcript tokens a speech model can learn: its decoder positions bound the spec's limit."""
    positions = getattr(config, "max_target_positions", None)
    return min(max_seq_length, positions) if isinstance(positions, int) else max_seq_length


def apply_transcription(
    settings: TranscriptionSettings, tokenizer: PreTrainedTokenizerBase, generation: Any
) -> None:
    """Set the language and task prefix of multilingual speech models such as Whisper."""
    if settings.language is None and settings.task is TranscriptionTask.TRANSCRIBE:
        return
    prefix = getattr(tokenizer, "set_prefix_tokens", None)
    if prefix is None:
        raise DataError(
            "this speech model has no language or task prefix; leave data.transcription unset"
        )
    prefix(language=settings.language, task=settings.task.value)
    if generation is not None:
        generation.language = settings.language
        generation.task = settings.task.value


def _values(value: object) -> list[object]:
    if value is None:
        return []
    if isinstance(value, str | Mapping) or not isinstance(value, Sequence):
        return [value]
    return list(cast("Sequence[object]", value))


def _with_parts(message: Mapping[str, Any]) -> Message:
    content = message.get("content")
    parts = (
        [{"type": "text", "text": content}]
        if isinstance(content, str)
        else [dict(part) for part in cast("Sequence[Mapping[str, Any]]", content or [])]
    )
    return dict(message) | {"content": parts}


def _fill(part: Message, media: dict[str, deque[Media]]) -> Message:
    kind = str(part.get("type"))
    column = next((name for name, value in PART_TYPES.items() if value == kind), None)
    if column is None:
        return part
    if any(part.get(key) is not None for key in (kind, "path", "url")):
        raise DataError(
            f"this {kind} part names its own file; put the file in the row's {column} column "
            f'and leave the part as {{"type": "{kind}"}}'
        )
    if not media[column]:
        raise DataError(f"a message has more {kind} parts than the row's {column} column holds")
    return part | _part(kind, media[column].popleft())


def _part(kind: str, value: Media) -> Message:
    if isinstance(value, Clip):
        return {"type": kind, kind: value.frames, VIDEO_METADATA: value.metadata}
    return {"type": kind, kind: value}


def _prompt(conversation: list[Message]) -> list[Message]:
    if not conversation or conversation[-1].get("role") != "assistant":
        raise DataError(
            "completion_only_loss needs each conversation to end with an assistant turn"
        )
    return conversation[:-1]


def _open(source: object) -> str | BinaryIO:
    if isinstance(source, str):
        return source
    if isinstance(source, Mapping):
        value = cast("Mapping[str, Any]", source)
        if value.get("bytes"):
            return io.BytesIO(value["bytes"])
        if value.get("path"):
            return str(value["path"])
    raise DataError(f"media must be a file path, not {type(source).__name__}")


def _name(source: object) -> str:
    if isinstance(source, Mapping):
        return str(cast("Mapping[str, Any]", source).get("path") or "from the dataset")
    return str(source)


def _frame_count(source: object) -> int:
    import av  # noqa: PLC0415

    with av.open(_open(source), mode="r") as container:
        stream = container.streams.video[0]
        if stream.frames:
            return int(stream.frames)
        return sum(1 for packet in container.demux(stream) if packet.size)
