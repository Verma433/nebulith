import asyncio
import multiprocessing
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool


class InspectionError(RuntimeError):
    pass


class Inspector:
    """Runs inspections in a worker process.

    Tokenizers may execute repository code and tokenizing a sample holds the GIL, so neither
    belongs in the agent process that supervises runs. The worker is reused between calls to
    keep heavy imports warm, and replaced if it dies.
    """

    def __init__(self) -> None:
        self._pool: ProcessPoolExecutor | None = None

    async def run[T, R](self, function: Callable[[T], R], argument: T) -> R:
        pool = self._pool or self._start()
        try:
            return await asyncio.get_running_loop().run_in_executor(pool, function, argument)
        except BrokenProcessPool as exc:
            self._pool = None
            raise InspectionError("the inspection worker stopped unexpectedly") from exc

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None

    def _start(self) -> ProcessPoolExecutor:
        self._pool = ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("spawn")
        )
        return self._pool
