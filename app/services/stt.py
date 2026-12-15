import base64
import gc
from pathlib import Path

import numpy as np

from app.services.worker import Worker

STT_CEILING = 1_200_000_000
WHISPER_CONTEXT = "محادثة باللهجة السورية. شو رصيد الحساب؟ رقم الحساب. ملخص الحساب. سجّل قيد بالليرة السورية."
# The manufacturer's 6B checkpoint is larger than this ceiling even at ideal 4-bit packing.
JAIS_ASR_MINIMUM = 3_000_000_000


class Whisper:
    def __init__(self, path: Path):
        from faster_whisper import WhisperModel

        self.model = WhisperModel(str(path), device="cuda", compute_type="int8_float16",
                                  local_files_only=True, num_workers=1, cpu_threads=2)

    def transcribe(self, audio: np.ndarray, *, warm: bool = False) -> str:
        segments, _ = self.model.transcribe(
            audio, language="ar", task="transcribe", beam_size=3, best_of=1,
            condition_on_previous_text=False, vad_filter=False, temperature=0,
            initial_prompt=WHISPER_CONTEXT,
            max_new_tokens=224, no_speech_threshold=None if warm else 0.6,
        )
        return "".join(segment.text for segment in segments).strip()


class JaisASR:
    def __init__(self, path: Path, tashkeel: bool):
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor, BitsAndBytesConfig

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(str(path), local_files_only=True,
                                                       trust_remote_code=True)
        self.model = None
        failed = False
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                str(path), local_files_only=True, trust_remote_code=True,
                device_map={"": 0}, dtype=torch.float16,
                quantization_config=BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4",
                ),
            ).eval()
        except (torch.cuda.OutOfMemoryError, RuntimeError):
            failed = True
        if failed:
            self.model = None
            gc.collect()
            torch.cuda.empty_cache()
            raise RuntimeError("could not load the local 4-bit Jais-ASR checkpoint on CUDA")
        self.prompt = self.processor.tokenizer.apply_chat_template(
            [{"role": "user", "content": [{"type": "audio"}]}],
            tokenize=False, add_generation_prompt=True, diacritics=tashkeel,
        )

    def transcribe(self, audio: np.ndarray, *, warm: bool = False) -> str:
        with self.torch.inference_mode():
            inputs = self.processor(text=[self.prompt], audio=[audio], sampling_rate=[16000],
                                    return_tensors="pt").to(self.model.device)
            output = self.model.generate(**inputs, do_sample=False, max_new_tokens=224,
                                         language="SY")
            transcript = self.processor.post_process_transcription(
                output, input_lengths=inputs["input_ids"].shape[1],
            )[0]
        return "" if transcript.refused else transcript.text.strip()


def load_model(model: str, directory: str, tashkeel: bool = False):
    path = Path(directory)
    if not path.is_dir():
        raise FileNotFoundError(f"missing local speech model directory: {path}")
    return JaisASR(path, tashkeel) if model == "jais" else Whisper(path)


class SpeechToText:
    def __init__(self, name: str, worker: Worker):
        self.name = name
        self.worker = worker

    async def transcribe(self, pcm: bytes, *, warm: bool = False) -> str:
        response = await self.worker.call(
            "transcribe", pcm=base64.b64encode(pcm).decode("ascii"), warm=warm,
        )
        return response["text"]


def decode_pcm(value: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(value, validate=True), dtype="<i2").astype(np.float32) / 32768


def candidates(requested: str) -> list[str]:
    if requested == "jais" and JAIS_ASR_MINIMUM > STT_CEILING:
        return ["small", "base"]
    return [requested] if requested == "base" else [requested, "base"]
