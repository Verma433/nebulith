import asyncio
import importlib
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from fastapi import APIRouter, status

from nebulith.agent.registry import RunRegistry, RunStateError
from nebulith.events import RunStatus
from nebulith.hardware import probe
from nebulith.protocol import (
    AgentRun,
    EngineInstall,
    EngineInstallRequest,
    EngineStatus,
    InstallState,
    TorchVariant,
)
from nebulith.provision import engine_status

ENGINE_DIR = ".engine"
LOG_TAIL_BYTES = 16_384

InstallCommand = Callable[[TorchVariant | None], list[str]]


class EngineBusyError(RuntimeError):
    pass


def install_command(variant: TorchVariant | None) -> list[str]:
    choice = variant.value if variant is not None else "auto"
    return [sys.executable, "-m", "nebulith", "engine", "install", "--torch", choice]


class EngineInstaller:
    """Runs `nebulith engine install` in the background and reports its progress."""

    def __init__(self, runs_root: Path, *, command: InstallCommand = install_command) -> None:
        self._log = runs_root / ENGINE_DIR / "install.log"
        self._command = command
        self._process: subprocess.Popen[bytes] | None = None
        self._variant: TorchVariant | None = None
        self._started_at: datetime | None = None
        self._finished_at: datetime | None = None
        self._exit_code: int | None = None

    @property
    def running(self) -> bool:
        return self._poll() is InstallState.RUNNING

    def start(self, variant: TorchVariant | None) -> EngineInstall:
        if self.running:
            raise EngineBusyError("the training engine is already being installed")
        self._log.parent.mkdir(parents=True, exist_ok=True)
        with self._log.open("wb") as log:
            self._process = subprocess.Popen(  # noqa: S603 - fixed nebulith command
                self._command(variant), stdout=log, stderr=subprocess.STDOUT
            )
        self._variant = variant
        self._started_at = datetime.now(UTC)
        self._finished_at = None
        self._exit_code = None
        return self.progress()

    def progress(self) -> EngineInstall:
        return EngineInstall(
            state=self._poll(),
            variant=self._variant,
            started_at=self._started_at,
            finished_at=self._finished_at,
            exit_code=self._exit_code,
            log_tail=self._tail(),
        )

    def status(self, runs_root: Path) -> EngineStatus:
        importlib.invalidate_caches()
        report = engine_status(probe([runs_root]))
        return report.model_copy(update={"install": self.progress()})

    def _poll(self) -> InstallState:
        process = self._process
        if process is None:
            return InstallState.IDLE
        code = process.poll()
        if code is None:
            return InstallState.RUNNING
        if self._exit_code is None:
            self._exit_code = code
            self._finished_at = datetime.now(UTC)
        return InstallState.SUCCEEDED if code == 0 else InstallState.FAILED

    def _tail(self) -> str:
        try:
            with self._log.open("rb") as log:
                size = log.seek(0, 2)
                log.seek(max(0, size - LOG_TAIL_BYTES))
                return log.read().decode("utf-8", errors="replace")
        except FileNotFoundError:
            return ""


def engine_router(registry: RunRegistry, engine: EngineInstaller) -> APIRouter:
    router = APIRouter()

    @router.get("/engine")
    async def status_of_engine() -> EngineStatus:
        return await asyncio.to_thread(engine.status, registry.runs_root)

    @router.post("/engine/install", status_code=status.HTTP_202_ACCEPTED)
    async def install_engine(request: EngineInstallRequest) -> EngineInstall:
        active = [run.name for run in registry.list_runs() if _occupies_engine(run)]
        if active:
            raise RunStateError(f"wait for the active runs to stop: {', '.join(active)}")
        return engine.start(request.variant)

    return router


def _occupies_engine(run: AgentRun) -> bool:
    return not run.state.terminal and run.state.status is not RunStatus.PAUSED
