import pytest

from nebulith.data import DataError
from nebulith.data.sources import builder_arguments, expand_shards, row_text
from nebulith.spec.data import DataFormat, DatasetSource


def test_a_path_without_a_range_is_one_file() -> None:
    assert expand_shards("/data/train.jsonl") == ["/data/train.jsonl"]


def test_zero_padded_ranges_keep_their_width() -> None:
    assert expand_shards("https://x.org/train-{00008..00011}.parquet") == [
        "https://x.org/train-00008.parquet",
        "https://x.org/train-00009.parquet",
        "https://x.org/train-00010.parquet",
        "https://x.org/train-00011.parquet",
    ]
    assert expand_shards("part-{9..11}.txt") == ["part-9.txt", "part-10.txt", "part-11.txt"]


@pytest.mark.parametrize(
    ("path", "message"),
    [
        ("a-{5..1}", "ends before it starts"),
        ("a-{0..100000}", "more than"),
        ("a-{0..1}-{0..1}", "only one shard range"),
    ],
)
def test_bad_ranges_are_refused(path: str, message: str) -> None:
    with pytest.raises(DataError, match=message):
        expand_shards(path)


def test_builder_arguments_follow_the_format() -> None:
    tsv = DatasetSource(path="/d/a.tsv", format=DataFormat.TSV)
    shards = DatasetSource(path="hf://datasets/o/d/{0..1}.parquet", format=DataFormat.PARQUET)

    assert builder_arguments(tsv) == ("csv", {"data_files": "/d/a.tsv", "delimiter": "\t"})
    assert builder_arguments(shards) == (
        "parquet",
        {"data_files": ["hf://datasets/o/d/0.parquet", "hf://datasets/o/d/1.parquet"]},
    )


def test_remote_sources_are_not_on_the_target() -> None:
    assert DatasetSource(path="https://x.org/a.jsonl", format=DataFormat.JSONL).remote
    assert not DatasetSource(path="/a.jsonl", format=DataFormat.JSONL).remote
    assert not DatasetSource(path="org/set", format=DataFormat.HF).on_target


def test_row_text_collects_every_schema() -> None:
    chat = {"messages": [{"role": "user", "content": "hi"}, {"from": "gpt", "value": "hello"}]}
    assert row_text(chat) == "hi\nhello"
    assert row_text({"prompt": "a", "completion": "b", "label": True}) == "a\nb"
