import logging
import re
import runpy
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TextIO

ANSI_CODES = re.compile(r"\x1b\[[0-9;]*m")

LineHandler = Callable[[str], None]


class EngineExitError(RuntimeError):
    def __init__(self, code: object) -> None:
        super().__init__(f"the engine exited with status {code}")
        self.code = code


class _Tee:
    def __init__(self, stream: TextIO, on_line: LineHandler) -> None:
        self._stream = stream
        self._on_line = on_line
        self._pending = ""

    def write(self, text: str) -> int:
        written = self._stream.write(text)
        self._pending += text
        *lines, self._pending = self._pending.split("\n")
        for line in lines:
            self._on_line(ANSI_CODES.sub("", line))
        return written

    def flush(self) -> None:
        self._stream.flush()

    def __getattr__(self, name: str) -> object:
        return getattr(self._stream, name)


class _LineLogger(logging.Handler):
    """Hands each log record to the line handler; its errors reach the code that logged."""

    def __init__(self, on_line: LineHandler) -> None:
        super().__init__()
        self._on_line = on_line

    def emit(self, record: logging.LogRecord) -> None:
        self._on_line(ANSI_CODES.sub("", record.getMessage()))


@contextmanager
def follow_output(on_line: LineHandler) -> Iterator[None]:
    """Passes every line an engine prints or logs, without colour codes, to on_line."""
    stdout, stderr = sys.stdout, sys.stderr
    handler = _LineLogger(on_line)
    root = logging.getLogger()
    root.addHandler(handler)
    sys.stdout = _Tee(stdout, on_line)  # pyright: ignore[reportAttributeAccessIssue]
    sys.stderr = _Tee(stderr, on_line)  # pyright: ignore[reportAttributeAccessIssue]
    try:
        yield
    finally:
        sys.stdout, sys.stderr = stdout, stderr
        root.removeHandler(handler)


def run_entry_point(
    argv: Sequence[str], *, module: str | None = None, script: Path | None = None
) -> None:
    """Runs a module or script as its command line would, in this process."""
    saved_argv, saved_path = sys.argv, list(sys.path)
    sys.argv = [module or str(script), *argv]
    try:
        if script is not None:
            sys.path.insert(0, str(script.parent))
            runpy.run_path(str(script), run_name="__main__")
        elif module is not None:
            runpy.run_module(module, run_name="__main__", alter_sys=True)
    except SystemExit as exc:
        if exc.code not in (None, 0):
            raise EngineExitError(exc.code) from exc
    finally:
        sys.argv, sys.path[:] = saved_argv, saved_path
