from pathlib import Path

import uvicorn

from nebulith.agent.api import create_app
from nebulith.agent.launchers import RUNNER_MODULE, Launcher
from nebulith.agent.registry import RunRegistry
from nebulith.common.lifetime import exit_with_parent
from nebulith.common.locks import ExclusiveLock
from nebulith.common.net import announce, bind
from nebulith.inspection import Inspector
from nebulith.playground import Playground

LOCK_FILE = ".agent.lock"


def serve(
    *,
    runs_root: Path,
    token: str,
    host: str = "127.0.0.1",
    port: int = 0,
    ready_file: Path | None = None,
    parent_pid: int | None = None,
    runner: str = RUNNER_MODULE,
) -> None:
    runs_root.mkdir(parents=True, exist_ok=True)
    with ExclusiveLock(runs_root / LOCK_FILE):
        registry = RunRegistry(Launcher(runs_root, runner=runner))
        inspector = Inspector()
        playground = Playground()
        app = create_app(registry, token=token, inspector=inspector, playground=playground)
        listener = bind(host, port)
        if ready_file is not None:
            announce(ready_file, host, listener.getsockname()[1])
        config = uvicorn.Config(app, log_level="info", access_log=False, lifespan="off")
        server = uvicorn.Server(config)
        if parent_pid is not None:
            exit_with_parent(parent_pid, lambda: setattr(server, "should_exit", True))
        try:
            server.run(sockets=[listener])
        finally:
            inspector.close()
            playground.close()
