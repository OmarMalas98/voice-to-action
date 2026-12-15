import asyncio
from contextlib import suppress
import json
import logging

from redis.asyncio import Redis

from app.mcp.actions import Actions
from app.mcp.host import MCPHost
from app.services.gpu import HEADROOM, GpuMemory, calibrate, error_text
from app.services.history import History
from app.services.llm import Ollama
from app.services.tts import CUE, TextToSpeech
from app.services.vad import Silero
from app.services.worker import Worker

LOG = logging.getLogger(f"uvicorn.error.{__name__}")


class Runtime:
    def __init__(self, settings):
        self.settings = settings
        self.profile = None
        self.problem = "Local models are loading and the GPU is being calibrated."
        self.active = False
        self.gpu = self.stt = self.tts = self.vad = self.llm = None
        self.redis = self.history = self.mcp = self.actions = self.diacritizer = None
        self.tts_worker = None

    async def start(self):
        settings = self.settings
        try:
            self.redis = Redis.from_url(settings.redis_url, socket_timeout=3, socket_connect_timeout=3)
            await self.redis.ping()
            self.history = History(self.redis)
            self.mcp = MCPHost(settings.mcp_config)
            await self.mcp.start()
            self.actions = Actions(self.mcp.tools)
            assets = settings.assets
            self.vad = await asyncio.to_thread(Silero, assets / "silero_vad.onnx")
            tts_python = settings.tts_worker_python if (assets / "syrian_voice_ref.wav").is_file() else None
            if tts_python and not tts_python.is_file():
                raise RuntimeError("Rebuild the gateway with WITH_SILMA=1 to use the Syrian voice reference.")
            self.tts_worker = Worker("tts", python=tts_python, cpu=True)
            label = (await self.tts_worker.start(directory=str(assets)))["label"]
            self.tts = TextToSpeech(self.tts_worker, label)
            self.tts.cue = await self.tts.synthesize(CUE)
            self.llm = Ollama(settings)
            self.gpu = GpuMemory()
            self.stt, self.profile = await calibrate(settings, self.gpu, self.llm, self.tts)
            self.llm.check_catalog([tool.definition() for tool in self.mcp.tools.values()])
            if settings.stt_tashkeel and self.stt.name != "jais":
                from app.services.diacritics import Diacritizer

                self.diacritizer = await asyncio.to_thread(Diacritizer)
            self.problem = None
            LOG.info("voice_ready %s", json.dumps(self.profile.fields()))
        except Exception as exc:
            self.problem = error_text(exc)
            LOG.error("readiness_failed %s", self.problem)
            await self.close()

    def check_memory(self):
        if self.gpu and self.gpu.free() < HEADROOM:
            raise RuntimeError("Available GPU memory is below the 512 MiB headroom. Close other GPU workloads.")

    def health(self):
        if self.problem is not None or self.profile is None:
            return {"ready": False, "detail": self.problem}
        try:
            for worker in (self.stt.worker, self.tts_worker):
                if not worker.process or worker.process.returncode is not None:
                    raise RuntimeError(f"The {worker.kind} worker stopped. Restart the gateway.")
            self.check_memory()
        except Exception as exc:
            return {"ready": False, "detail": error_text(exc)}
        return {"ready": True, "profile": self.profile.fields()}

    async def close(self):
        if self.actions:
            await self.actions.close()
        if self.mcp:
            with suppress(Exception):
                await self.mcp.close()
        if self.stt:
            await self.stt.worker.close()
        if self.tts_worker:
            await self.tts_worker.close()
        if self.llm:
            with suppress(Exception):
                await asyncio.wait_for(self.llm.unload(), 5)
            await self.llm.close()
        if self.redis:
            await self.redis.aclose()
        if self.gpu:
            self.gpu.close()
        self.actions = self.mcp = self.stt = self.tts_worker = self.llm = self.redis = self.gpu = None
