import json
from pathlib import Path

from typer.testing import CliRunner

from nebulith import __version__
from nebulith.cli import app

EXAMPLES = Path(__file__).parents[4] / "examples" / "specs"
runner = CliRunner()


def test_version() -> None:
    result = runner.invoke(app, ["--version"])

    assert result.exit_code == 0
    assert __version__ in result.output


def test_validate_accepts_example() -> None:
    result = runner.invoke(app, ["validate", str(EXAMPLES / "qlora-sft-local.yaml")])

    assert result.exit_code == 0
    assert "is valid" in result.output


def test_validate_rejects_invalid_spec(tmp_path: Path) -> None:
    spec = tmp_path / "bad.yaml"
    spec.write_text("apiVersion: nebulith/v1\nkind: TrainingJob\n", encoding="utf-8")

    result = runner.invoke(app, ["validate", str(spec)])

    assert result.exit_code == 1
    assert "metadata" in result.output


def test_schema_writes_json(tmp_path: Path) -> None:
    target = tmp_path / "schema.json"

    result = runner.invoke(app, ["schema", "--output", str(target)])

    assert result.exit_code == 0
    assert json.loads(target.read_text(encoding="utf-8"))["title"] == "TrainingJob"


def test_hw_json_lists_cpu() -> None:
    result = runner.invoke(app, ["hw", "--json"])

    assert result.exit_code == 0
    assert json.loads(result.output)["cpu"]["logical_cores"] >= 1


def test_hw_renders_tables() -> None:
    result = runner.invoke(app, ["hw"])

    assert result.exit_code == 0
    assert "System" in result.output
    assert "CPU" in result.output


def test_estimate_renders_breakdown_and_advice() -> None:
    result = runner.invoke(app, ["estimate", str(EXAMPLES / "pretrain-tiny-cpu.yaml")])

    assert result.exit_code == 0
    assert "Peak" in result.output
    assert "3.31M parameters" in result.output


def test_estimate_inline_config_offline() -> None:
    result = runner.invoke(app, ["estimate", str(EXAMPLES / "pretrain-tiny-cpu.yaml"), "--json"])

    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["estimate"]["trainable_parameters"] == payload["estimate"]["total_parameters"]
    assert payload["estimate"]["per_device_bytes"] > 0


def test_estimate_reports_unreadable_model_config(tmp_path: Path) -> None:
    missing = tmp_path / "config.json"
    missing.write_text("not json", encoding="utf-8")

    result = runner.invoke(
        app,
        ["estimate", str(EXAMPLES / "qlora-sft-local.yaml"), "--model-config", str(missing)],
    )

    assert result.exit_code == 2
