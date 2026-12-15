from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

WINDOW = 512
CONTEXT = 64
SILENCE_WINDOWS = 21
MAX_WINDOWS = 468


class Silero:
    def __init__(self, path: Path):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.inter_op_num_threads = options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        names = {item.name for item in self.session.get_inputs()}
        if names != {"input", "state", "sr"}:
            raise ValueError("expected Silero v6 ONNX with input, state and sr inputs")

    def detector(self):
        state = np.zeros((2, 1, 128), dtype=np.float32)
        context = np.zeros((1, CONTEXT), dtype=np.float32)

        def probability(frame: bytes) -> float:
            nonlocal state, context
            chunk = np.frombuffer(frame, dtype="<i2").astype(np.float32)[None, :] / 32768
            audio = np.concatenate((context, chunk), axis=1)
            result, state = self.session.run(None, {
                "input": audio, "state": state, "sr": np.array(16000, dtype=np.int64),
            })
            context = audio[:, -CONTEXT:]
            return float(result.item())

        return VoiceActivity(probability)


@dataclass(frozen=True)
class VadEvent:
    active: bool
    audio: bytes = b""


class VoiceActivity:
    def __init__(self, probability):
        self.probability = probability
        self.pending = bytearray()
        self.pre_roll = deque(maxlen=5)
        self.utterance: list[bytes] = []
        self.voiced = 0
        self.silent = 0
        self.active = False

    def feed(self, data: bytes, *, interrupt=False):
        self.pending.extend(data)
        while len(self.pending) >= WINDOW * 2:
            frame = bytes(self.pending[: WINDOW * 2])
            del self.pending[: WINDOW * 2]
            score = self.probability(frame)
            if not self.active:
                self.pre_roll.append(frame)
                # A short burst of noise should not cut off an answer.
                threshold, windows = (0.65, 3) if interrupt else (0.5, 2)
                self.voiced = self.voiced + 1 if score >= threshold else 0
                if self.voiced >= windows:
                    self.active = True
                    self.utterance = list(self.pre_roll)
                    self.pre_roll.clear()
                    yield VadEvent(True)
                continue

            self.utterance.append(frame)
            self.silent = self.silent + 1 if score < 0.35 else 0
            if self.silent >= SILENCE_WINDOWS or len(self.utterance) >= MAX_WINDOWS:
                trim = max(0, self.silent - 3)
                audio = b"".join(self.utterance[:-trim] if trim else self.utterance)
                self.utterance.clear()
                self.active = False
                self.silent = self.voiced = 0
                yield VadEvent(False, audio)
