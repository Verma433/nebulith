import os

import datasets.config
import huggingface_hub.constants
import pytest

from nebulith.engine.benchmarks import (
    MissingBenchmarkHarnessError,
    benchmark_scores,
    offline,
    require_harness,
)
from nebulith.engine.diagnosis import diagnose
from nebulith.spec import TrainingJob, with_changes


def test_scores_keep_numeric_metrics_without_standard_errors() -> None:
    results = {
        "arc_easy": {
            "alias": "arc_easy",
            "acc,none": 0.61234,
            "acc_stderr,none": 0.01,
            "acc_norm,none": 0.58,
            "samples": 40,
        },
        "mmlu_high_school_math": {"exact_match,strict-match": 0.25, "flag,none": True},
        "broken": {"acc,none": float("nan")},
    }

    assert benchmark_scores(results) == {
        "bench_arc_easy_acc": 0.6123,
        "bench_arc_easy_acc_norm": 0.58,
        "bench_mmlu_high_school_math_exact_match": 0.25,
    }


def test_offline_mode_is_restored_afterwards(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    before = huggingface_hub.constants.HF_HUB_OFFLINE

    with offline(enabled=True):
        assert os.environ["HF_DATASETS_OFFLINE"] == "1"
        assert huggingface_hub.constants.HF_HUB_OFFLINE is True
        assert datasets.config.HF_HUB_OFFLINE is True

    assert "HF_HUB_OFFLINE" not in os.environ
    assert before == huggingface_hub.constants.HF_HUB_OFFLINE


def test_a_missing_harness_stops_before_the_model_loads(
    job: TrainingJob, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("nebulith.engine.benchmarks.find_spec", lambda _name: None)
    benchmarked = with_changes(job, {"evaluation.benchmarks": {"tasks": ["hellaswag"]}})

    require_harness(job)
    with pytest.raises(MissingBenchmarkHarnessError) as raised:
        require_harness(benchmarked)

    diagnosis = diagnose(raised.value)
    assert diagnosis is not None
    assert diagnosis.code == "missing_package"
