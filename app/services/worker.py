"""Own one native inference subprocess and at most one in-flight exchange."""

import asyncio
import contextlib
import json
import os
import sys
from pathlib import Path


class WorkerError(RuntimeError):
    pass


class Worker:
    def __init__(self, kind: str, *, python: Path | None = None, cpu: bool = False):
        self.kind = kind
        self.python = str(python or sys.executable)
        self.env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                        HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
        if cpu:
            self.env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
        self.process: asyncio.subprocess.Process | None = None
        self.lock = asyncio.Lock()
        self.pending: asyncio.Task | None = None

    async def start(self, **settings):
        self.process = await asyncio.create_subprocess_exec(
            self.python, "-u", "-m", "app.services.worker_main", self.kind,
            env=self.env, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            limit=4 * 1024 * 1024,
        )
        try:
            return await self.call("load", timeout=150, **settings)
        except BaseException:
            await self.close()
            raise

    async def call(self, op: str, *, timeout: float = 60, **data):
        await self.lock.acquire()
        task = asyncio.create_task(self._exchange(op, timeout, data))
        self.pending = task
        task.add_done_callback(self._finished)
        # AICODE-NOTE: Cancellation drops the answer, but the worker stays occupied until
        # native inference returns or the supervisor kills the process on timeout.
        return await asyncio.shield(task)

    def _finished(self, task: asyncio.Task):
        self.pending = None
        self.lock.release()
        if not task.cancelled():
            task.exception()

    async def _exchange(self, op: str, timeout: float, data: dict):
        process = self.process
        if not process or process.returncode is not None:
            raise WorkerError(f"{self.kind} worker is unavailable")
        try:
            async with asyncio.timeout(timeout):
                request = json.dumps({"op": op, **data}, ensure_ascii=False).encode()
                process.stdin.write(request + b"\n")
                await process.stdin.drain()
                response = await process.stdout.readline()
        except (TimeoutError, OSError, ValueError) as exc:
            await self._stop(process)
            raise WorkerError(f"{self.kind} worker stopped during {op}: {exc}") from exc
        if not response:
            raise WorkerError(f"{self.kind} worker exited during {op}")
        result = json.loads(response)
        if "error" in result:
            raise WorkerError(result["error"])
        return result

    async def idle(self):
        if self.pending:
            await asyncio.gather(asyncio.shield(self.pending), return_exceptions=True)

    @staticmethod
    async def _stop(process: asyncio.subprocess.Process):
        if process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
        await process.wait()

    async def close(self):
        process, self.process = self.process, None
        if process:
            await self._stop(process)
        await self.idle()
