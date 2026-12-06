import os
from dataclasses import dataclass
from pathlib import Path

HOME_ENV = "NEBULITH_HOME"


def nebulith_home() -> Path:
    configured = os.environ.get(HOME_ENV)
    return Path(configured).expanduser() if configured else Path.home() / ".nebulith"


def default_runs_root() -> Path:
    return nebulith_home() / "runs"


@dataclass(frozen=True, slots=True)
class RunDirectory:
    root: Path

    @property
    def run_id(self) -> str:
        return self.root.name

    @property
    def spec(self) -> Path:
        return self.root / "spec.yaml"

    @property
    def events(self) -> Path:
        return self.root / "events.jsonl"

    @property
    def hardware(self) -> Path:
        return self.root / "hardware.json"

    @property
    def process(self) -> Path:
        return self.root / "runner.json"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    @property
    def log_file(self) -> Path:
        return self.logs / "runner.log"

    def output_root(self, configured: str | None) -> Path:
        return Path(configured) if configured else self.root

    def create(self) -> "RunDirectory":
        self.logs.mkdir(parents=True, exist_ok=True)
        return self
