from datetime import UTC, datetime
from typing import Any

from nebulith.protocol import DatasetDigest, ModelProvenance, Provenance, SoftwareVersions
from nebulith.server.provenance import pinned_spec
from nebulith.spec import parse_spec

COMMIT = "f" * 40


def _provenance(datasets: list[DatasetDigest], model: ModelProvenance) -> Provenance:
    return Provenance(
        recorded_at=datetime.now(UTC),
        spec_sha256="0" * 64,
        seed=42,
        data_seed=42,
        full_determinism=False,
        datasets=datasets,
        model=model,
        software=SoftwareVersions(nebulith="0", python="3.12", platform="test"),
    )


def test_pinning_fixes_the_model_commit_and_each_dataset(spec_data: dict[str, Any]) -> None:
    spec_data["data"]["train"] = [
        {"path": "train.jsonl", "format": "jsonl"},
        {"path": "org/data", "format": "hf"},
        {"path": "unhashed.jsonl", "format": "jsonl"},
    ]
    spec_data["data"]["validation"] = {"sources": [{"path": "eval.jsonl", "format": "jsonl"}]}
    provenance = _provenance(
        [
            DatasetDigest(
                split="train", index=0, path="train.jsonl", format="jsonl", sha256="a" * 64
            ),
            DatasetDigest(split="train", index=1, path="org/data", format="hf", commit=COMMIT),
            DatasetDigest(split="train", index=2, path="unhashed.jsonl", format="jsonl"),
            DatasetDigest(
                split="validation", index=0, path="eval.jsonl", format="jsonl", sha256="b" * 64
            ),
        ],
        ModelProvenance(source="hf", name="org/model", revision="main", commit=COMMIT),
    )

    job = pinned_spec(parse_spec(spec_data), provenance)
    train = job.data.train

    assert job.model.model_dump()["revision"] == COMMIT
    assert (train[0].sha256, train[1].revision, train[2].sha256) == ("a" * 64, COMMIT, None)
    assert job.data.validation.sources[0].sha256 == "b" * 64


def test_pinning_skips_records_that_no_longer_match(spec_data: dict[str, Any]) -> None:
    provenance = _provenance(
        [DatasetDigest(split="train", index=0, path="old.jsonl", format="jsonl", sha256="a" * 64)],
        ModelProvenance(source="hf", name="org/model", revision="main"),
    )

    job = pinned_spec(parse_spec(spec_data), provenance)

    assert job.data.train[0].sha256 is None
    assert job.model.model_dump()["revision"] == "main"
