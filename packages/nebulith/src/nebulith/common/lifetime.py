import threading
from collections.abc import Callable

import psutil

PARENT_CHECK_SECONDS = 2.0


def exit_with_parent(
    parent_pid: int, stop: Callable[[], None], interval: float = PARENT_CHECK_SECONDS
) -> None:
    try:
        parent = psutil.Process(parent_pid)
    except psutil.NoSuchProcess:
        stop()
        return

    def watch() -> None:
        while parent.is_running():
            threading.Event().wait(interval)
        stop()

    threading.Thread(target=watch, name="parent-watch", daemon=True).start()
