import base64
from contextlib import redirect_stdout
import json
import os
from pathlib import Path

import numpy as np

from app.services.worker import Worker

CUE = "لحظة شوي عم شوف النظام..."
SILMA_LABEL = "صوت سوري · SILMA"
PIPER_LABEL = "صوت عربي تجريبي · Arabic demo voice"


class Silma:
    def __init__(self, assets: Path, reference: Path, transcript: str):
        import torch

        torch.set_num_threads(4)
        from importlib.resources import files
        from hydra.utils import get_class
        from omegaconf import OmegaConf
        from silma_tts.infer.utils_infer import load_model, load_vocoder, preprocess_ref_audio_text

        model_dir = assets / "silma"
        checkpoint = model_dir / "model.pt"
        vocabulary = model_dir / "vocab.txt"
        vocoder_dir = model_dir / "vocos"
        for asset in (checkpoint, vocabulary, vocoder_dir / "config.yaml", vocoder_dir / "pytorch_model.bin"):
            if not asset.is_file():
                raise FileNotFoundError(f"missing SILMA asset: {asset}")
        cfg = OmegaConf.load(str(files("silma_tts").joinpath("config.yaml")))
        self.mel = cfg.model.mel_spec.mel_spec_type
        backbone = get_class(f"silma_tts.model.{cfg.model.backbone}")
        # AICODE-NOTE: The public SilmaTTS initializer resolves hf:// weights even when
        # local arguments are supplied. Its inference primitives accept explicit paths.
        self.model = load_model(backbone, cfg.model.arch, str(checkpoint), self.mel,
                                str(vocabulary), "euler", False, "cpu")
        if torch.backends.quantized.engine in {"x86", "fbgemm"}:
            # AICODE-NOTE: Quantize linear layers on x86 to reduce the CPU wait
            # while retaining the 16 synthesis steps needed for clear numbers.
            from torch.ao.quantization import quantize_dynamic

            self.model = quantize_dynamic(self.model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
        self.vocoder = load_vocoder(self.mel, True, str(vocoder_dir), "cpu")
        self.reference, self.transcript = preprocess_ref_audio_text(str(reference), transcript)
        self.torch = torch

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        from silma_tts.infer.utils_infer import infer_process

        with self.torch.inference_mode(), open(os.devnull, "w", encoding="utf-8") as sink, redirect_stdout(sink):
            audio, rate, _ = infer_process(
                self.reference, self.transcript, text, self.model, self.vocoder, self.mel,
                device="cpu", nfe_step=16, cross_fade_duration=0,
                show_info=lambda *_: None, progress=None, force_tashkeel=False,
            )
        return np.asarray(audio, dtype=np.float32).reshape(-1), rate


class Piper:
    def __init__(self, assets: Path):
        import onnxruntime as ort
        from piper import PiperVoice
        from piper.config import PiperConfig

        path = assets / "piper" / "ar_JO-kareem-low.onnx"
        config = path.with_suffix(".onnx.json")
        if not path.is_file() or not config.is_file():
            raise FileNotFoundError("stage the Piper model and .onnx.json in assets/piper/")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.voice = PiperVoice(
            session=ort.InferenceSession(str(path), sess_options=options,
                                         providers=["CPUExecutionProvider"]),
            config=PiperConfig.from_dict(json.loads(config.read_text(encoding="utf-8"))),
        )

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        parts = list(self.voice.synthesize(text))
        if not parts:
            return np.empty(0, dtype=np.float32), self.voice.config.sample_rate
        return np.concatenate([part.audio_float_array for part in parts]), parts[0].sample_rate


def load_model(directory: str):
    assets = Path(directory)
    reference = assets / "syrian_voice_ref.wav"
    if not reference.is_file():
        return Piper(assets), PIPER_LABEL
    transcript_path = reference.with_suffix(".txt")
    if not transcript_path.is_file():
        raise FileNotFoundError("add assets/syrian_voice_ref.txt with the exact spoken words")
    transcript = transcript_path.read_text(encoding="utf-8").strip()
    if not transcript:
        raise ValueError("the Syrian reference transcript is empty")
    return Silma(assets, reference, transcript), SILMA_LABEL


class TextToSpeech:
    def __init__(self, worker: Worker, label: str):
        self.worker = worker
        self.label = label
        self.cue = None

    async def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        result = await self.worker.call("synthesize", text=text)
        data = np.frombuffer(base64.b64decode(result["audio"], validate=True), dtype="<f4")
        return data, result["rate"]
