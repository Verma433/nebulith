import os
from dataclasses import dataclass
from pathlib import Path

HOME_ENV = "NEBULITH_HOME"
LATEST_CHECKPOINT = "latest"
SCHEDULER_ENV = "NEBULITH_SCHEDULER"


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
    def provenance(self) -> Path:
        return self.root / "provenance.json"

    @property
    def process(self) -> Path:
        return self.root / "runner.json"

    @property
    def pause_request(self) -> Path:
        return self.root / "pause.request"

    @property
    def preempt_request(self) -> Path:
        return self.root / "preempt.request"

    @property
    def restart_marker(self) -> Path:
        return self.root / "restart.request"

    @property
    def cancel_request(self) -> Path:
        return self.root / "cancel.request"

    @property
    def scheduler_job(self) -> Path:
        return self.root / "slurm.json"

    @property
    def batch_script(self) -> Path:
        return self.root / "job.sbatch"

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
