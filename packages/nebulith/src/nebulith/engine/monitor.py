import os
import threading
from types import TracebackType
from typing import Self

import psutil

from nebulith.events import EventSink, EventType
from nebulith.hardware.nvml import GpuSampler
from nebulith.protocol.hardware import SystemSample


class SystemMonitor:
    def __init__(self, events: EventSink, interval: float) -> None:
        self._events = events
        self._interval = interval
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="system-monitor", daemon=True)

    def __enter__(self) -> Self:
        if self._interval > 0:
            self._thread.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=5)

    def _run(self) -> None:
        sampler = GpuSampler(os.environ.get("CUDA_VISIBLE_DEVICES"))
        psutil.cpu_percent(interval=None)
        try:
            while not self._stop.wait(self._interval):
                self._events.emit(EventType.SYSTEM, sample(sampler).model_dump(mode="json"))
        finally:
            sampler.close()


def sample(sampler: GpuSampler) -> SystemSample:
    memory = psutil.virtual_memory()
    return SystemSample(
        gpus=sampler.sample(),
        cpu_percent=psutil.cpu_percent(interval=None),
        memory_used_bytes=int(memory.total - memory.available),
        memory_total_bytes=int(memory.total),
    )
