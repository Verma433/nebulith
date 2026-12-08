import pytest

from nebulith.data import (
    DataError,
    detect_schema,
    normalize_messages,
    parse_label,
    plan_columns,
    suggest_columns,
    to_trainer_row,
)
from nebulith.spec.data import DataSchema


@pytest.mark.parametrize(
    ("columns", "schema"),
    [
        (["text", "id"], DataSchema.TEXT),
        (["messages"], DataSchema.CHAT),
        (["conversations"], DataSchema.CHAT),
        (["prompt", "completion"], DataSchema.PROMPT_COMPLETION),
        (["instruction", "input", "output"], DataSchema.INSTRUCTION),
        (["question", "answer"], DataSchema.PROMPT_COMPLETION),
        (["prompt", "chosen", "rejected"], DataSchema.PREFERENCE),
        (["prompt", "completion", "label"], DataSchema.UNPAIRED_PREFERENCE),
        (["audio", "text"], DataSchema.TRANSCRIPTION),
        (["recording", "transcript"], DataSchema.TRANSCRIPTION),
        (["messages", "audio", "videos"], DataSchema.CHAT),
        (["a", "b"], None),
    ],
)
def test_detect_schema(columns: list[str], schema: DataSchema | None) -> None:
    assert detect_schema(columns) == schema


def test_suggest_columns_uses_each_column_once() -> None:
    suggestion = suggest_columns(DataSchema.INSTRUCTION, ["Question", "context", "answer"])

    assert suggestion == {"instruction": "Question", "input": "context", "output": "answer"}


def test_plan_columns_reports_unknown_and_missing() -> None:
    plan = plan_columns(["dialog"], {"messages": "conversation"}, DataSchema.CHAT)

    assert (plan.unknown, plan.missing, plan.ok) == (["conversation"], ["messages"], False)


def test_sharegpt_turns_become_chat_messages() -> None:
    turns = [{"from": "human", "value": "Hi"}, {"from": "gpt", "value": "Hello", "weight": 1}]

    assert normalize_messages(turns) == [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello", "weight": 1},
    ]


def test_tool_calls_may_have_no_content() -> None:
    turn = {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]}

    assert normalize_messages([turn]) == [turn]


@pytest.mark.parametrize("messages", ["text", [{"role": "user"}], ["turn"]])
def test_malformed_messages_are_rejected(messages: object) -> None:
    with pytest.raises(DataError):
        normalize_messages(messages)


@pytest.mark.parametrize(
    ("value", "expected"), [(True, True), (0, False), ("Yes", True), ("false", False)]
)
def test_parse_label(value: object, expected: bool) -> None:
    assert parse_label(value) is expected


def test_parse_label_rejects_other_values() -> None:
    with pytest.raises(DataError, match="label"):
        parse_label("maybe")


def test_completion_only_chat_splits_the_last_turn() -> None:
    row = {"messages": [{"from": "human", "value": "Hi"}, {"from": "gpt", "value": "Hello"}]}

    prepared = to_trainer_row(row, DataSchema.CHAT, conversational=True, completion_only=True)

    assert prepared == {
        "prompt": [{"role": "user", "content": "Hi"}],
        "completion": [{"role": "assistant", "content": "Hello"}],
    }


def test_media_columns_are_optional_in_chats_but_audio_is_required_in_transcripts() -> None:
    chat = plan_columns(["messages"], {}, DataSchema.CHAT)
    transcripts = plan_columns(["text"], {}, DataSchema.TRANSCRIPTION)

    assert chat.ok
    assert transcripts.missing == ["audio"]


def test_media_columns_are_suggested_from_common_names() -> None:
    suggestion = suggest_columns(DataSchema.CHAT, ["conversation", "clip", "recording", "image"])

    assert suggestion == {
        "messages": "conversation",
        "videos": "clip",
        "audio": "recording",
        "images": "image",
    }
