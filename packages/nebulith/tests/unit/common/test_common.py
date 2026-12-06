import subprocess
import sys
import threading
import uuid
from pathlib import Path

import pytest

from nebulith.common.ids import new_id
from nebulith.common.lifetime import exit_with_parent
from nebulith.common.locks import ExclusiveLock, LockHeldError
from nebulith.common.runs import HOME_ENV, RunDirectory, default_runs_root, nebulith_home


def test_new_id_is_a_time_ordered_uuid7() -> None:
    ids = [new_id() for _ in range(50)]
    parsed = [uuid.UUID(value) for value in ids]

    assert all(value.version == 7 for value in parsed)
    assert all(value.variant == uuid.RFC_4122 for value in parsed)
    assert len(set(ids)) == len(ids)
    assert [value.int >> 80 for value in parsed] == sorted(value.int >> 80 for value in parsed)


def test_home_honours_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(HOME_ENV, str(tmp_path))

    assert nebulith_home() == tmp_path
    assert default_runs_root() == tmp_path / "runs"


def test_home_defaults_to_user_directory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(HOME_ENV, raising=False)

    assert nebulith_home() == Path.home() / ".nebulith"


def test_run_directory_layout(tmp_path: Path) -> None:
    directory = RunDirectory(tmp_path / "run-1").create()

    assert directory.run_id == "run-1"
    assert directory.logs.is_dir()
    assert directory.log_file == tmp_path / "run-1" / "logs" / "runner.log"
    assert directory.output_root(None) == directory.root
    assert directory.output_root(str(tmp_path / "out")) == tmp_path / "out"


def test_exclusive_lock_admits_one_holder(tmp_path: Path) -> None:
    path = tmp_path / "locks" / ".agent.lock"
    with ExclusiveLock(path), pytest.raises(LockHeldError):
        ExclusiveLock(path).acquire()

    with ExclusiveLock(path):
        pass


def test_exit_with_parent_stops_when_the_parent_is_gone() -> None:
    stopped = threading.Event()
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.3)"])

    exit_with_parent(child.pid, stopped.set, interval=0.05)
    child.wait()

    assert stopped.wait(timeout=5)


def test_exit_with_parent_stops_at_once_for_a_missing_parent() -> None:
    stopped = threading.Event()
    exit_with_parent(2**22 + 12345, stopped.set)
    assert stopped.is_set()
