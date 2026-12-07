import hashlib
from pathlib import Path
from typing import Any

import pytest

from nebulith.common.runs import RunDirectory
from nebulith.data.digest import DatasetChangedError
from nebulith.engine import provenance as recorder
from nebulith.engine.provenance import build_provenance, hash_datasets, resolve_commit
from nebulith.spec import dumps_spec, parse_spec


def _job(spec_data: dict[str, Any], train: Path, **tracking: Any) -> Any:
    spec_data["data"]["train"][0]["path"] = str(train)
    spec_data["tracking"] = tracking
    return parse_spec(spec_data)


def test_local_datasets_are_hashed_and_pins_are_checked(
    spec_data: dict[str, Any], tmp_path: Path
) -> None:
    train = tmp_path / "train.jsonl"
    train.write_bytes(b"rows")
    digest = hashlib.sha256(b"rows").hexdigest()

    hashed = hash_datasets(_job(spec_data, train))
    skipped = hash_datasets(_job(spec_data, train, hash_datasets=False))
    spec_data["data"]["train"][0]["sha256"] = "0" * 64

    assert (hashed[0].sha256, hashed[0].bytes) == (digest, 4)
    assert skipped[0].sha256 is None
    with pytest.raises(DatasetChangedError):
        hash_datasets(_job(spec_data, train, hash_datasets=False))


def test_provenance_records_seeds_model_software_and_spec(
    spec_data: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(recorder, "resolve_commit", lambda *args, **kwargs: "c" * 40)
    train = tmp_path / "train.jsonl"
    train.write_bytes(b"rows")
    job = _job(spec_data, train)
    directory = RunDirectory(tmp_path / "run").create()
    directory.spec.write_text(dumps_spec(job), encoding="utf-8")

    provenance = build_provenance(job, directory, hash_datasets(job))

    assert provenance.seed == job.training.hyperparameters.seed
    assert provenance.model.commit == "c" * 40
    assert provenance.spec_sha256 == hashlib.sha256(directory.spec.read_bytes()).hexdigest()
    assert "torch" in provenance.software.packages
    assert "transformers" in provenance.software.libraries
    assert provenance.hardware is None


def test_unresolvable_revisions_are_recorded_as_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    class Offline:
        def resolve_revision(self, *args: Any, **kwargs: Any) -> Any:
            raise OSError("no network")

    monkeypatch.setattr(recorder, "HfApi", Offline)

    assert resolve_commit("org/model", "main", repo_type="model") is None
