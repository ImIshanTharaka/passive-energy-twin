"""
workers.py - runs searches in their own processes, so that a search of some seconds does not block the quick questions (ADR-2).

A fixed number of workers starts once, each with the models already loaded. When all are busy a search waits for a limited time and
then gets `Busy`. If a worker dies (for example too little memory) the workers are started again and the user is asked to retry.
"""

from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import get_context

from web.backend.service import load_models, suggest_answer

log = logging.getLogger("web.backend")


class Busy(RuntimeError):
    """No worker became free in time, or the worker stopped."""


def _ready() -> bool:
    return True


class SearchWorkers:
    def __init__(self, workers: int, wait_s: float, search=suggest_answer, prepare=load_models):
        if workers < 1:
            raise ValueError("at least one search worker is needed")
        self.workers, self.wait_s, self._search, self._prepare = workers, wait_s, search, prepare
        self._free = asyncio.Semaphore(workers)
        self._pool = self._new_pool()

    def _new_pool(self) -> ProcessPoolExecutor:
        # "spawn" = a clean new process; a copy of a running one ("fork") can hang once the numeric libraries have started threads
        return ProcessPoolExecutor(self.workers, mp_context=get_context("spawn"), initializer=self._prepare)

    async def start(self) -> None:
        """Waits until the workers are loaded; raises if the models cannot be opened, and then the tool does not start."""
        loop = asyncio.get_running_loop()
        await asyncio.gather(*(loop.run_in_executor(self._pool, _ready) for _ in range(self.workers)))

    async def run(self, question: dict) -> dict:
        try:
            await asyncio.wait_for(self._free.acquire(), self.wait_s)
        except TimeoutError:
            raise Busy from None
        pool = self._pool
        try:
            return await asyncio.get_running_loop().run_in_executor(pool, self._search, question)
        except BrokenProcessPool:
            log.error("a search worker stopped; starting new ones")
            if self._pool is pool:
                self._pool = self._new_pool()
            raise Busy from None
        finally:
            self._free.release()

    def stop(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
