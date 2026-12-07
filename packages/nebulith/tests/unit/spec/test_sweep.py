from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from nebulith.cli.app import app
from nebulith.spec import TrainingJob, dump_yaml, load_spec
from nebulith.spec.sweep import MAX_TRIALS, SweepError, SweepPlan, combinations, expand

LR = "training.hyperparameters.learning_rate"
RANK = "training.adapter.r"


def plan(**fields: object) -> SweepPlan:
    return SweepPlan.model_validate(fields)


def test_a_grid_tries_every_combination_in_order() -> None:
    grid = plan(
        parameters=[{"path": LR, "values": [1e-4, 2e-4]}, {"path": RANK, "values": [8, 16]}]
    )

    assert grid.size == 4
    assert combinations(grid) == [
        {LR: 1e-4, RANK: 8},
        {LR: 1e-4, RANK: 16},
        {LR: 2e-4, RANK: 8},
        {LR: 2e-4, RANK: 16},
    ]


def test_random_sweeps_sample_reproducibly_within_their_ranges() -> None:
    sampled = plan(
        method="random",
        trials=50,
        seed=7,
        parameters=[
            {"path": LR, "min": 1e-5, "max": 1e-3, "scale": "log"},
            {"path": RANK, "values": [4, 8, 16]},
            {
                "path": "training.hyperparameters.warmup_steps",
                "min": 0,
                "max": 100,
                "integer": True,
            },
        ],
    )

    first, second = combinations(sampled), combinations(sampled)

    assert first == second
    assert len(first) == 50
    rates = [float(trial[LR]) for trial in first]
    assert all(1e-5 <= rate <= 1e-3 for rate in rates)
    assert min(rates) < 1e-4 < max(rates)
    assert {trial[RANK] for trial in first} == {4, 8, 16}
    assert all(isinstance(trial["training.hyperparameters.warmup_steps"], int) for trial in first)
    assert combinations(sampled.model_copy(update={"seed": 8})) != first


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"parameters": [{"path": LR, "min": 1, "max": 2}]}, "grid sweeps need values"),
        ({"method": "random", "parameters": [{"path": LR, "values": [1]}]}, "need trials"),
        ({"parameters": [{"path": LR, "values": [1]}, {"path": LR, "values": [2]}]}, "once"),
        ({"parameters": [{"path": LR, "min": 2, "max": 1}]}, "below max"),
        ({"parameters": [{"path": LR, "min": 0, "max": 1, "scale": "log"}]}, "above 0"),
        ({"parameters": [{"path": LR, "values": [1], "min": 0, "max": 1}]}, "either values"),
        ({"parameters": [{"path": "metadata.name", "values": ["x"]}]}, "cannot be swept"),
        ({"parameters": [{"path": "learning_rate", "values": [1]}]}, "pattern"),
        (
            {"parameters": [{"path": f"a.p{n}", "values": list(range(10))} for n in range(4)]},
            f"at most {MAX_TRIALS}",
        ),
    ],
)
def test_impossible_plans_are_refused(fields: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        plan(**fields)


def test_trials_are_validated_specs_named_and_tagged(job: TrainingJob) -> None:
    grid = plan(parameters=[{"path": LR, "values": [1e-4, 2e-4]}])

    trials = expand(job, grid, name="lr")

    assert [trial.job.metadata.name for trial in trials] == ["lr-01", "lr-02"]
    assert [trial.job.training.hyperparameters.learning_rate for trial in trials] == [1e-4, 2e-4]
    assert trials[0].job.metadata.tags == ["sweep", "sweep:lr"]
    assert job.metadata.tags == []


def test_a_trial_that_breaks_the_rules_stops_the_sweep(job: TrainingJob) -> None:
    broken = plan(parameters=[{"path": "training.objective", "values": ["sft", "dpo"]}])

    with pytest.raises(SweepError, match=r"trial 2 \(training.objective='dpo'\)"):
        expand(job, broken)


def test_the_cli_writes_one_spec_per_trial(job: TrainingJob, tmp_path: Path) -> None:
    (tmp_path / "base.yaml").write_text(dump_yaml(job.model_dump(mode="json", by_alias=True)))
    (tmp_path / "sweep.yaml").write_text(
        "apiVersion: nebulith/v1\nkind: Sweep\nname: ranks\nbase: base.yaml\n"
        f"parameters:\n  - path: {RANK}\n    values: [4, 8, 16]\n"
    )

    result = CliRunner().invoke(
        app, ["sweep", "expand", str(tmp_path / "sweep.yaml"), "-o", str(tmp_path / "out")]
    )

    assert result.exit_code == 0, result.output
    written = sorted((tmp_path / "out").glob("*.yaml"))
    assert [path.name for path in written] == ["ranks-01.yaml", "ranks-02.yaml", "ranks-03.yaml"]
    assert load_spec(written[2]).training.adapter.r == 16
    assert Path(load_spec(written[0]).data.train[0].path).is_absolute()


@pytest.mark.parametrize(
    "sweep", sorted((Path(__file__).parents[5] / "examples" / "sweeps").glob("*.yaml"))
)
def test_example_sweeps_expand(sweep: Path, tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["sweep", "expand", str(sweep), "-o", str(tmp_path)])

    assert result.exit_code == 0, result.output
    assert list(tmp_path.glob("*.yaml"))
