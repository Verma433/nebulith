from collections.abc import Callable
from pathlib import Path

import uvicorn

from nebulith.common.lifetime import exit_with_parent
from nebulith.common.net import announce, bind
from nebulith.server.app import create_app
from nebulith.server.settings import ServerSettings


def serve(
    settings: ServerSettings,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    ready_file: Path | None = None,
    parent_pid: int | None = None,
    started: Callable[[str], None] | None = None,
    forwarded_allow_ips: str | None = None,
) -> None:
    listener = bind(host, port)
    bound = listener.getsockname()[1]
    if ready_file is not None:
        announce(ready_file, host, bound)
    if started is not None:
        started(f"http://{host}:{bound}")
    config = uvicorn.Config(
        create_app(settings),
        log_level="info",
        proxy_headers=forwarded_allow_ips is not None,
        forwarded_allow_ips=forwarded_allow_ips,
    )
    server = uvicorn.Server(config)
    if parent_pid is not None:
        exit_with_parent(parent_pid, lambda: setattr(server, "should_exit", True))
    server.run(sockets=[listener])
