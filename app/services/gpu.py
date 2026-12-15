import asyncio
from contextlib import suppress
from dataclasses import asdict, dataclass
import logging
from pathlib import Path

import numpy as np

from app.config import Settings
from app.services.audio import pcm16, resample
from app.services.stt import STT_CEILING, SpeechToText, candidates
from app.services.worker import Worker

LOG = logging.getLogger(f"uvicorn.error.{__name__}")
MIB = 1024 * 1024
HEADROOM = 512 * MIB


class GpuMemory:
    def __init__(self):
        import pynvml as nv

        self.nv = nv
        nv.nvmlInit()
        try:
            if nv.nvmlDeviceGetCount() != 1:
                raise RuntimeError("expose exactly one NVIDIA GPU to the gateway")
            self.handle = nv.nvmlDeviceGetHandleByIndex(0)
            self.free()
        except BaseException:
            nv.nvmlShutdown()
            raise

    def free(self):
        info = self.nv.nvmlDeviceGetMemoryInfo(self.handle)
        if not 0 < info.free <= info.total:
            raise RuntimeError("NVIDIA device free-memory reading is unavailable")
        return info.free

    async def measure(self, operation, *, minimum):
        async with asyncio.TaskGroup() as group:
            task = group.create_task(operation)
            free = self.free()
            while not task.done():
                await asyncio.wait({task}, timeout=0.025)
                free = min(free, self.free())
                if free < minimum:
                    raise RuntimeError(f"GPU probe breached its reserve with {free // MIB} MiB free")
        return task.result(), free

    async def baseline(self):
        readings = []
        for _ in range(5):
            readings.append(self.free())
            await asyncio.sleep(0.05)
        if max(readings) - min(readings) > 64 * MIB:
            raise RuntimeError("GPU baseline is unstable; close competing GPU workloads")
        return max(readings)

    def close(self):
        self.nv.nvmlShutdown()


@dataclass(frozen=True)
class Profile:
    stt: str
    gpu_layers: int
    stt_peak_bytes: int
    ollama_peak_bytes: int
    combined_free_min_bytes: int
    tool_routing: str
    tts: str

    def fields(self):
        return asdict(self)


def test_audio(cue):
    samples, rate = cue
    signal = resample(samples, rate, 16000)
    if not len(signal):
        raise ValueError("local TTS produced no audio for calibration")
    count = int(np.ceil(240000 / len(signal)))
    return pcm16(np.tile(signal, count)[:240000])


def layer_candidates(initial: int):
    return [initial, *[value for value in (16, 12, 8, 4) if value < initial]]


def error_text(exc: BaseException) -> str:
    if isinstance(exc, BaseExceptionGroup):
        return "; ".join(error_text(item) for item in exc.exceptions)
    return str(exc) or type(exc).__name__


async def calibrate(settings: Settings, gpu: GpuMemory, llm, tts):
    if settings.stt_model == "jais":
        LOG.info("stt_fallback reason=jais_6b_exceeds_stt_ceiling")
    audio = test_audio(tts.cue)
    await llm.verify_model()
    failures = []
    for name in candidates(settings.stt_model):
        model_path = Path(settings.assets, "whisper", name)
        if not model_path.is_dir():
            failures.append(f"stage assets/whisper/{name}")
            continue
        worker = Worker("stt")
        retain = False
        try:
            await llm.unload()
            baseline = await gpu.baseline()
            if baseline < STT_CEILING + HEADROOM:
                raise RuntimeError("insufficient VRAM to probe STT")
            stt = SpeechToText(name, worker)

            async def warm_stt():
                await worker.start(model=name, directory=str(model_path), tashkeel=settings.stt_tashkeel)
                await stt.transcribe(audio[:64000], warm=True)
                await stt.transcribe(audio, warm=True)

            _, isolated = await gpu.measure(warm_stt(), minimum=baseline - STT_CEILING)
            peak = baseline - isolated
            if not 0 < peak <= STT_CEILING:
                raise RuntimeError(f"{name} sampled STT peak {peak // MIB} MiB exceeded ceiling or was unreadable")
            for layers in layer_candidates(settings.ollama_num_gpu):
                llm.layers = layers
                try:
                    stt_only_free = await gpu.baseline()
                    if stt_only_free < HEADROOM + 256 * MIB:
                        raise RuntimeError("insufficient capacity for a partially offloaded Jais")
                    # AICODE-NOTE: Re-sample when both runners are resident. An
                    # isolated STT test or Ollama's scheduler estimate misses combined peaks.
                    async def warm_pair():
                        await llm.warm()
                        await stt.transcribe(audio, warm=True)
                        await llm.probe_routing()

                    _, lowest = await gpu.measure(warm_pair(), minimum=HEADROOM)
                    if lowest < HEADROOM:
                        raise RuntimeError(f"combined free VRAM fell to {lowest // MIB} MiB")
                    resident = await llm.model_vram()
                    if resident <= 0:
                        raise RuntimeError("Ollama did not place Jais on NVIDIA GPU")
                    profile = Profile(name, layers, peak, max(stt_only_free - lowest, resident),
                                      lowest, llm.routing, tts.label)
                    retain = True
                    return stt, profile
                except Exception as exc:
                    failures.append(f"{name}/{layers}: {error_text(exc)}")
                    LOG.warning("rejected_gpu_candidate stt=%s layers=%d", name, layers)
                    await llm.unload()
        except Exception as exc:
            failures.append(f"{name}: {error_text(exc)}")
        finally:
            if not retain:
                await worker.close()
                with suppress(Exception):
                    await llm.unload()
    raise RuntimeError("No safe local GPU profile. " + " | ".join(failures))
