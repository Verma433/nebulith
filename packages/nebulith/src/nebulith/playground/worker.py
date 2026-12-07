import asyncio
import contextlib
import itertools
import multiprocessing
import queue
import threading
from collections.abc import AsyncIterator
from dataclasses import dataclass
from multiprocessing.context import SpawnProcess
from multiprocessing.queues import Queue
from multiprocessing.sharedctypes import Synchronized
from typing import Any

from nebulith.protocol import ChunkType, GenerationChunk, GenerationRequest

POLL_SECONDS = 0.5
STOP_SECONDS = 5.0


@dataclass(frozen=True)
class _Waiter:
    loop: asyncio.AbstractEventLoop
    chunks: asyncio.Queue[GenerationChunk]
    process: SpawnProcess

    def deliver(self, chunk: GenerationChunk) -> None:
        with contextlib.suppress(RuntimeError):
            self.loop.call_soon_threadsafe(self.chunks.put_nowait, chunk)


@dataclass(frozen=True)
class _Worker:
    process: SpawnProcess
    requests: "Queue[Any]"
    cancelled: "Synchronized[int]"


class Playground:
    """Generates text in one worker process, one request at a time.

    Models stay loaded between requests so that side-by-side comparisons do not reload them.
    Chunks stream back through a queue that a dispatcher thread routes to the waiting request.
    """

    def __init__(self) -> None:
        self._context = multiprocessing.get_context("spawn")
        self._worker: _Worker | None = None
        self._pending: dict[int, _Waiter] = {}
        self._ids = itertools.count(1)
        self._lock = threading.Lock()

    async def generate(
        self,
        spec: dict[str, Any],
        weights: str | None,
        *,
        adapter: bool,
        request: GenerationRequest,
    ) -> AsyncIterator[GenerationChunk]:
        request_id = next(self._ids)
        chunks: asyncio.Queue[GenerationChunk] = asyncio.Queue()
        payload = {
            "spec": spec,
            "weights": weights,
            "adapter": adapter,
            "request": request.model_dump(mode="json"),
        }
        with self._lock:
            worker = self._running()
            ahead = len(self._pending)
            self._pending[request_id] = _Waiter(asyncio.get_running_loop(), chunks, worker.process)
            worker.requests.put((request_id, payload))
        finished = False
        try:
            yield GenerationChunk(type=ChunkType.QUEUED, position=ahead)
            while not finished:
                chunk = await chunks.get()
                finished = chunk.final
                yield chunk
        finally:
            with self._lock:
                self._pending.pop(request_id, None)
            if not finished:
                worker.cancelled.value = request_id

    def close(self) -> None:
        with self._lock:
            worker, self._worker = self._worker, None
        if worker is None:
            return
        with contextlib.suppress(OSError, ValueError):
            worker.requests.put(None)
        worker.process.join(STOP_SECONDS)
        if worker.process.is_alive():
            worker.process.terminate()
            worker.process.join(STOP_SECONDS)

    @property
    def loaded(self) -> bool:
        return self._worker is not None and self._worker.process.is_alive()

    def _running(self) -> _Worker:
        if self._worker is not None and self._worker.process.is_alive():
            return self._worker
        requests: Queue[Any] = self._context.Queue()
        responses: Queue[Any] = self._context.Queue()
        cancelled = self._context.Value("q", 0)
        process = self._context.Process(
            target=_serve,
            args=(requests, responses, cancelled),
            name="nebulith-playground",
            daemon=True,
        )
        process.start()
        threading.Thread(
            target=self._dispatch,
            args=(process, responses),
            name="playground-dispatch",
            daemon=True,
        ).start()
        self._worker = _Worker(process, requests, cancelled)
        return self._worker

    def _dispatch(self, process: SpawnProcess, responses: "Queue[Any]") -> None:
        while True:
            try:
                request_id, payload = responses.get(timeout=POLL_SECONDS)
            except queue.Empty:
                if not process.is_alive():
                    break
                continue
            except (EOFError, OSError):
                break
            with self._lock:
                waiter = self._pending.get(request_id)
            if waiter is not None:
                waiter.deliver(GenerationChunk.model_validate(payload))
        with self._lock:
            orphans = [waiter for waiter in self._pending.values() if waiter.process is process]
        failure = GenerationChunk(type=ChunkType.ERROR, message="the playground worker stopped")
        for waiter in orphans:
            waiter.deliver(failure)


def _serve(requests: "Queue[Any]", responses: "Queue[Any]", cancelled: "Synchronized[int]") -> None:
    from nebulith.playground.generation import serve  # noqa: PLC0415 - heavy, worker only

    serve(requests, responses, cancelled)
