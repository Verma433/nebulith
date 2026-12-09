import json
from pathlib import Path
from typing import Any

import pytest

from nebulith.inspection import inspect_dataset
from nebulith.protocol import DatasetInspection, DatasetReport

CHAT = [
    {"role": "system", "content": "You are a concise arithmetic tutor."},
    {"role": "user", "content": "What is 2 plus 2?"},
    {"role": "assistant", "content": "4."},
]


def _jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return str(path)


def _inspect(path: str, tokenizer: Path | None = None, **fields: Any) -> DatasetReport:
    request: dict[str, Any] = {"source": {"path": path, "format": "jsonl"}} | fields
    if tokenizer is not None:
        request["tokenizer"] = {"path": str(tokenizer)}
    return inspect_dataset(DatasetInspection.model_validate(request))


def _codes(report: DatasetReport) -> dict[str, int]:
    return {finding.code: finding.count for finding in report.findings}


def test_chat_preview_marks_the_trained_turn(tmp_path: Path, offline_tokenizer: Path) -> None:
    path = _jsonl(tmp_path / "chat.jsonl", [{"messages": CHAT}] * 3)

    report = _inspect(
        path, offline_tokenizer, preprocessing={"completion_only_loss": True}, preview_rows=1
    )

    assert (report.dataset_schema, report.schema_detected, report.conversational) == (
        "chat",
        True,
        True,
    )
    view = report.samples[0].views[0]
    assert [(segment.text, segment.trained) for segment in view.segments] == [
        (
            "system: You are a concise arithmetic tutor.\nuser: What is 2 plus 2?\nassistant: ",
            False,
        ),
        ("4.\n", True),
    ]
    assert report.tokens is not None
    assert view.tokens == report.tokens.max
    assert _codes(report) == {"duplicate": 2}
    assert "</s>" in report.special_tokens


def test_columns_are_suggested_and_used_for_the_preview(
    tmp_path: Path, offline_tokenizer: Path
) -> None:
    path = _jsonl(tmp_path / "qa.jsonl", [{"question": "What is 2 plus 2?", "answer": "4."}])

    report = _inspect(path, offline_tokenizer)

    assert report.dataset_schema == "prompt_completion"
    assert report.suggested_columns == {"prompt": "question", "completion": "answer"}
    assert report.columns_used == {}
    assert {"missing:prompt", "missing:completion"} <= set(_codes(report))
    segments = report.samples[0].views[0].segments
    assert [segment.text for segment in segments] == ["What is 2 plus 2?", "4.</s>"]
    assert all(segment.trained for segment in segments)


def test_explicit_mapping_is_what_training_uses(tmp_path: Path) -> None:
    path = _jsonl(tmp_path / "qa.jsonl", [{"q": "a", "a": "b"}])

    report = _inspect(
        path,
        source={"path": path, "format": "jsonl", "columns": {"prompt": "q", "completion": "a"}},
        schema="prompt_completion",
    )

    assert report.columns_used == {"prompt": "q", "completion": "a"}
    assert report.suggested_columns == {}
    assert report.tokens is None
    assert report.tokenizer_error is not None
    assert not [f for f in report.findings if f.severity == "error"]


def test_token_lengths_and_truncation(tmp_path: Path, offline_tokenizer: Path) -> None:
    rows = [{"text": " ".join(["first"] * n)} for n in (2, 4, 30)]
    path = _jsonl(tmp_path / "text.jsonl", rows)

    report = _inspect(path, offline_tokenizer, preprocessing={"max_seq_length": 16})

    assert report.tokens is not None
    assert (report.tokens.count, report.tokens.min, report.tokens.max) == (3, 3, 31)
    assert report.tokens.truncated == 1
    assert sum(item.count for item in report.tokens.histogram) == 3
    assert _codes(report)["truncated"] == 1
    assert report.samples[2].views[0].truncated is True


@pytest.mark.parametrize(
    ("rows", "schema", "code"),
    [
        ([{"messages": "hello"}], "chat", "messages_type"),
        ([{"messages": [{"role": "user"}]}], "chat", "invalid:each turn needs role and content"),
        ([{"text": ""}], "text", "empty:text"),
        ([{"prompt": "p", "chosen": "x", "rejected": "x"}], "preference", "identical_pair"),
        ([{"prompt": "p", "completion": "c", "label": "maybe"}], "unpaired_preference", None),
    ],
)
def test_record_problems_are_reported(
    tmp_path: Path, rows: list[dict[str, Any]], schema: str, code: str | None
) -> None:
    report = _inspect(_jsonl(tmp_path / "data.jsonl", rows), schema=schema)

    codes = _codes(report)
    if code is None:
        assert any(item.startswith("invalid:label") for item in codes)
    else:
        assert code in codes
    assert all(finding.rows == [1] for finding in report.findings)


def test_completion_only_needs_a_final_assistant_turn(
    tmp_path: Path, offline_tokenizer: Path
) -> None:
    path = _jsonl(tmp_path / "chat.jsonl", [{"messages": CHAT[:2]}])

    report = _inspect(path, offline_tokenizer, preprocessing={"completion_only_loss": True})

    assert any("assistant turn" in finding.message for finding in report.findings)
    assert report.samples == []


def test_unknown_layout_asks_for_a_schema(tmp_path: Path) -> None:
    report = _inspect(_jsonl(tmp_path / "data.jsonl", [{"a": 1, "b": [1]}]))

    assert report.dataset_schema is None
    assert "schema_unknown" in _codes(report)
    assert [column.types for column in report.columns] == [["integer"], ["list"]]
    assert report.samples[0].raw == {"a": 1, "b": [1]}


def test_personal_data_is_a_warning_until_it_is_redacted(tmp_path: Path) -> None:
    rows = [{"text": "mail jane@example.com"}, {"text": "call +44 20 7946 0958"}, {"text": "ok"}]
    path = _jsonl(tmp_path / "pii.jsonl", rows)

    found = _inspect(path, schema="text")
    redacted = _inspect(path, schema="text", preprocessing={"pii": {"action": "redact"}})

    warning = next(finding for finding in found.findings if finding.code == "pii")
    assert (warning.severity, warning.count) == ("warning", 2)
    assert "1 email, 1 phone" in warning.message
    info = next(finding for finding in redacted.findings if finding.code == "pii")
    assert info.severity == "info"


def test_transcripts_with_several_recordings_are_errors(tmp_path: Path) -> None:
    rows = [
        {"audio": "audio/a.wav", "text": "first"},
        {"audio": ["audio/b.wav", "audio/c.wav"], "text": "second"},
    ]
    path = _jsonl(tmp_path / "speech.jsonl", rows)

    report = _inspect(path, schema="transcription")

    assert _codes(report).get("list:audio") == 1
