import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

from nebulith import __version__
from nebulith.server.agents import AgentError

WHEEL_ENV = "NEBULITH_WHEEL"
CONSTRAINTS_ENV = "NEBULITH_ENGINE_CONSTRAINTS"
_SOURCE = Path(__file__).resolve().parents[4]


class WheelSource:
    """Finds the wheel of the running Nebulith to install on remote targets (ADR-0014).

    In order: `NEBULITH_WHEEL`, the `wheels` folder of the desktop runtime, then a wheel built
    once from the source checkout into `cache_dir`.
    """

    def __init__(self, cache_dir: Path, version: str = __version__) -> None:
        self._cache = cache_dir
        self._version = version
        self._lock = threading.Lock()

    @property
    def filename(self) -> str:
        return f"nebulith-{self._version}-py3-none-any.whl"

    def __call__(self) -> Path:
        configured = os.environ.get(WHEEL_ENV)
        if configured and Path(configured).is_file():
            return Path(configured)
        bundled = Path(sys.base_prefix).parent / "wheels" / self.filename
        if bundled.is_file():
            return bundled
        with self._lock:
            return self._built()

    def _built(self) -> Path:
        wheel = self._cache / self.filename
        if wheel.is_file():
            return wheel
        uv = shutil.which("uv")
        if uv is None or not (_SOURCE / "pyproject.toml").is_file():
            raise AgentError(
                f"no Nebulith wheel to install on the target; set {WHEEL_ENV} to {self.filename}"
            )
        self._cache.mkdir(parents=True, exist_ok=True)
        completed = subprocess.run(  # noqa: S603
            [uv, "build", "--wheel", "--out-dir", str(self._cache), str(_SOURCE)],
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0 or not wheel.is_file():
            raise AgentError(f"building the Nebulith wheel failed: {completed.stderr[-2000:]}")
        return wheel


def engine_constraints() -> Path | None:
    configured = os.environ.get(CONSTRAINTS_ENV)
    return Path(configured) if configured and Path(configured).is_file() else None
