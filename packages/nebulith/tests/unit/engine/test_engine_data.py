import json
import re
from pathlib import Path
from typing import Any

import pytest
from datasets import Dataset

from nebulith.engine.data import deduplicate, load_splits, read_source, to_trainer_format
from nebulith.engine.errors import DataError
from nebulith.spec import TrainingJob, with_changes
from nebulith.spec.data import DataFormat, DataSchema, DatasetSource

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

    assert evaluation is not None
    assert (len(train), len(evaluation)) == (15, 5)
    assert set(train["text"]).isdisjoint(evaluation["text"])
