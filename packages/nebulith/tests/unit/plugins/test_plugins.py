import logging
import sqlite3
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import pytest

from nebulith.engine.data import read_source
from nebulith.engine.export import run_plugin_exports
from nebulith.events import EventType, NullSink
from nebulith.plugins import (
    CloudProvider,
    EngineExitError,
    Group,
    InstanceRequest,
    InstanceState,
    PluginError,
    TrackerSink,
    check,
    follow_output,
    installed,
    load,
    refresh,
    run_entry_point,
)
from nebulith.spec import Severity, TrainingJob, with_changes
from nebulith.spec.data import DataFormat, DataSchema, DatasetSource


class RecordingSink(NullSink):
    def __init__(self) -> None:
        self.events: list[tuple[EventType, dict[str, Any], int | None]] = []

    def emit(
        self,
        event_type: EventType,
        data: Mapping[str, Any] | None = None,
        *,
        step: int | None = None,
    ) -> None:
        self.events.append((event_type, dict(data or {}), step))


def _database(path: Path) -> Path:
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE notes (body TEXT, kept INTEGER)")
        connection.executemany(
            "INSERT INTO notes VALUES (?, ?)", [("first note", 1), ("second note", 0)]
        )
    return path


def test_installed_lists_built_in_engines_and_packaged_plugins(example_plugins: Path) -> None:
    del example_plugins
    found = {(info.group, info.name): info for info in installed()}

    assert found[Group.ENGINES, "torchtitan"].builtin
    assert found[Group.ENGINES, "megatron"].builtin
    csv = found[Group.TRACKERS, "csv"]
    assert (csv.distribution, csv.version, csv.builtin) == (
        "nebulith-example-plugins",
        "1.0.0",
        False,
    )
    assert csv.description
    assert {name for group, name in found if group is Group.SCHEDULERS} >= {"background"}
    assert found[Group.PROVIDERS, "loopback"].error is None


def test_a_missing_plugin_warns_unless_its_group_is_required(job: TrainingJob) -> None:
    exporting = with_changes(
        job, {"output.exports": [{"type": "plugin", "plugin": "absent", "options": {}}]}
    )

    (lenient,) = check(exporting)
    (strict,) = check(exporting, require={Group.EXPORTERS})

    assert lenient.severity is Severity.WARNING
    assert "the compute target must have it" in lenient.message
    assert strict.severity is Severity.ERROR
    assert strict.path == "output.exports[0].plugin"


def test_plugin_options_are_validated_by_the_plugin(
    example_plugins: Path, job: TrainingJob
) -> None:
    del example_plugins
    source = {"path": "/data/notes.db", "format": "plugin", "loader": "sqlite"}
    missing = with_changes(job, {"data.train": [source | {"options": {}}]})
    wrong = with_changes(
        job, {"data.train": [source | {"options": {"query": "DELETE FROM notes"}}]}
    )

    assert [(i.path, i.code) for i in check(missing)] == [
        ("data.train[0].options.query", "invalid_option")
    ]
    assert [(i.path, i.code) for i in check(wrong)] == [("data.train", "invalid_option")]


def test_plugins_must_derive_from_their_base_and_target_this_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "odd_plugins.py").write_text(
        "from nebulith.plugins import Exporter\n"
        "class Old(Exporter):\n    api_version = 0\n"
        "class NotOne:\n    pass\n",
        encoding="utf-8",
    )
    metadata = tmp_path / "odd_plugins-0.1.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: odd-plugins\nVersion: 0.1\n", encoding="utf-8")
    (metadata / "entry_points.txt").write_text(
        "[nebulith.exporters]\nold = odd_plugins:Old\nnot-one = odd_plugins:NotOne\n"
        "[nebulith.engines]\ntransformers = odd_plugins:Old\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    refresh()
    try:
        with pytest.raises(PluginError, match="plugin API 0"):
            load(Group.EXPORTERS, "old")
        with pytest.raises(PluginError, match="subclass of Exporter"):
            load(Group.EXPORTERS, "not-one")
        with pytest.raises(PluginError, match="not installed"):
            load(Group.ENGINES, "transformers")
        errors = {info.name: info.error for info in installed() if info.group is Group.EXPORTERS}
        assert errors["old"]
    finally:
        refresh()


def test_data_loader_plugins_read_sources(example_plugins: Path, tmp_path: Path) -> None:
    del example_plugins
    source = DatasetSource(
        path=str(_database(tmp_path / "notes.db")),
        format=DataFormat.PLUGIN,
        loader="sqlite",
        options={"query": "SELECT body AS text FROM notes WHERE kept = 1"},
    )

    dataset = read_source(source, DataSchema.TEXT)

    assert dataset["text"] == ["first note"]
    assert not source.on_target
    assert not source.remote


def test_tracker_plugins_receive_every_metric_and_the_outcome(
    example_plugins: Path, job: TrainingJob, tmp_path: Path
) -> None:
    del example_plugins
    log = tmp_path / "metrics.csv"
    tracked = with_changes(
        job, {"tracking.plugins": [{"plugin": "csv", "options": {"path": str(log)}}]}
    )
    sink = RecordingSink()

    events = TrackerSink(sink, tracked, "run-1")
    events.emit(EventType.METRIC, {"loss": 1.5, "epoch": 0.5, "note": "text"}, step=3)
    events.emit(EventType.RUN_FINISHED, {})

    rows = log.read_text(encoding="utf-8").splitlines()
    assert rows == ["run-1,3,loss,1.5", "run-1,3,epoch,0.5", "run-1,,outcome_finished,1.0"]
    assert [event for event, _, _ in sink.events] == [EventType.METRIC, EventType.RUN_FINISHED]


def test_a_failing_tracker_is_turned_off_with_a_diagnosis(
    example_plugins: Path, job: TrainingJob, tmp_path: Path
) -> None:
    del example_plugins
    folder = tmp_path / "taken"
    folder.mkdir()
    tracked = with_changes(
        job, {"tracking.plugins": [{"plugin": "csv", "options": {"path": str(folder)}}]}
    )
    sink = RecordingSink()

    events = TrackerSink(sink, tracked, "run-1")
    events.emit(EventType.METRIC, {"loss": 1.0}, step=1)
    events.emit(EventType.METRIC, {"loss": 0.5}, step=2)

    diagnoses = [data for event, data, _ in sink.events if event is EventType.DIAGNOSIS]
    assert len(diagnoses) == 1
    assert diagnoses[0]["code"] == "tracker_failed"


def test_exporter_plugins_package_the_weights_and_failures_are_diagnosed(
    example_plugins: Path, job: TrainingJob, tmp_path: Path
) -> None:
    del example_plugins
    weights = tmp_path / "model"
    weights.mkdir()
    (weights / "model.safetensors").write_bytes(b"weights")
    exporting = with_changes(
        job,
        {
            "output.exports": [
                {"type": "plugin", "plugin": "checksums"},
                {"type": "plugin", "plugin": "absent"},
            ]
        },
    )
    sink = RecordingSink()

    run_plugin_exports(exporting, sink, tmp_path / "artifacts", weights=weights, merged=None)

    created = [data for event, data, _ in sink.events if event is EventType.ARTIFACT_CREATED]
    manifest = tmp_path / "artifacts" / "checksums" / "SHA256SUMS"
    assert created == [
        {"kind": "checksums", "path": str(manifest), "bytes": manifest.stat().st_size}
    ]
    assert manifest.read_text(encoding="utf-8").endswith("  model.safetensors\n")
    (diagnosis,) = [data for event, data, _ in sink.events if event is EventType.DIAGNOSIS]
    assert diagnosis["code"] == "export_failed"


def test_followed_output_reaches_the_handler_without_colours(
    capsys: pytest.CaptureFixture[str],
) -> None:
    lines: list[str] = []
    logger = logging.getLogger("nebulith.test.follow")
    logger.setLevel(logging.INFO)

    with follow_output(lines.append):
        print("\x1b[31mstep: 1\x1b[39m  loss: 2.0")
        logger.info("step: 2  loss: 1.0")

    assert lines == ["step: 1  loss: 2.0", "step: 2  loss: 1.0"]
    assert "loss: 2.0" in capsys.readouterr().out


def test_handler_errors_reach_the_engine() -> None:
    def stop(_line: str) -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt), follow_output(stop):
        print("any line")


def test_entry_points_run_as_their_command_line_would(tmp_path: Path) -> None:
    script = tmp_path / "train.py"
    script.write_text(
        "import sys\nif __name__ == '__main__':\n"
        "    sys.exit(0 if sys.argv[1:] == ['--steps', '2'] else 4)\n",
        encoding="utf-8",
    )
    run_entry_point(["--steps", "2"], script=script)
    with pytest.raises(EngineExitError, match="status 4"):
        run_entry_point(["--steps", "3"], script=script)


def test_provider_plugins_hand_out_instances(example_plugins: Path) -> None:
    del example_plugins
    provider = cast(CloudProvider, load(Group.PROVIDERS, "loopback"))
    options = provider.parse_options({"host": "127.0.0.1", "port": 2222})
    request = InstanceRequest(target="t", name="n", ssh_public_key="ssh-ed25519 A", options=options)

    instance = provider.launch(request)
    provider.terminate(instance.id, options)

    assert (instance.state, instance.host, instance.port) == (
        InstanceState.RUNNING,
        "127.0.0.1",
        2222,
    )
    assert provider.describe(instance.id, options).state is InstanceState.TERMINATED
