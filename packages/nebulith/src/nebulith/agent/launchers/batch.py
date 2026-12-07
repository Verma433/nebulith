import json
import re
import shlex
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

from nebulith.agent.launchers.local import LaunchError
from nebulith.common.runs import LATEST_CHECKPOINT, RunDirectory

Commands = Callable[[list[str]], subprocess.CompletedProcess[str]]

POLL_CACHE_SECONDS = 10.0
COMMAND_TIMEOUT_SECONDS = 60.0
RENDEZVOUS_PORT = 29500
UNKNOWN_EXIT_CODE = -1
CANCELLED_EXIT_CODE = 143
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]")


def run_command(argv: list[str]) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(  # noqa: S603
            argv, capture_output=True, text=True, check=False, timeout=COMMAND_TIMEOUT_SECONDS
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return subprocess.CompletedProcess(argv, 127, "", str(exc))


@dataclass(frozen=True, slots=True)
class Expand:
    """A command token that the batch shell expands, such as a scheduler variable."""

    text: str


Token = str | Expand


def join(tokens: list[Token]) -> str:
    return " ".join(
        f'"{token.text}"' if isinstance(token, Expand) else shlex.quote(token) for token in tokens
    )


def job_name(name: str) -> str:
    return f"nebulith-{_SAFE_NAME.sub('-', name)[:64]}"


def record_job(directory: RunDirectory, scheduler: str, **fields: Any) -> None:
    directory.scheduler_job.write_text(
        json.dumps({"scheduler": scheduler, **fields}), encoding="utf-8"
    )


def read_job(directory: RunDirectory) -> dict[str, Any] | None:
    try:
        record: object = json.loads(directory.scheduler_job.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict):
        return None
    fields = {str(key): value for key, value in cast(dict[object, Any], record).items()}
    fields.setdefault("scheduler", "slurm")
    return fields


def resume_lines(resume_from: str | None, restarted: str) -> str:
    """Bash that fills RESUME; `restarted` is a shell test that is true after a requeue."""
    if resume_from is not None:
        return f"RESUME=(--resume-from {shlex.quote(resume_from)})"
    latest = shlex.quote(LATEST_CHECKPOINT)
    return f"RESUME=()\nif {restarted}; then RESUME=(--resume-from {latest}); fi"


def no_spaces(directory: RunDirectory, scheduler: str) -> None:
    if any(character.isspace() for character in str(directory.root)):
        raise LaunchError(f"{scheduler} runs need a runs directory without spaces in its path")
