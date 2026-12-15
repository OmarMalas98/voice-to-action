import ctypes as c
from ctypes.util import find_library
import os

import numpy as np

from app.ws.protocol import Codec, HEADER


def pcm16(samples: np.ndarray) -> bytes:
    return np.rint(np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()


def resample(samples: np.ndarray, source: int, target: int) -> np.ndarray:
    if source == target or not len(samples):
        return samples
    from scipy.signal import resample_poly
    from math import gcd

    divisor = gcd(source, target)
    return resample_poly(samples, target // divisor, source // divisor).astype(np.float32)


def load_opus():
    path = os.environ.get("OPUS_LIBRARY") or find_library("opus")
    lib = c.CDLL(path or "libopus.so.0")
    lib.opus_decoder_create.argtypes = [c.c_int32, c.c_int, c.POINTER(c.c_int)]
    lib.opus_decoder_create.restype = c.c_void_p
    lib.opus_encoder_create.argtypes = [c.c_int32, c.c_int, c.c_int, c.POINTER(c.c_int)]
    lib.opus_encoder_create.restype = c.c_void_p
    lib.opus_decode.argtypes = [c.c_void_p, c.c_char_p, c.c_int32, c.c_void_p, c.c_int, c.c_int]
    lib.opus_encode.argtypes = [c.c_void_p, c.c_void_p, c.c_int, c.c_void_p, c.c_int32]
    lib.opus_decoder_destroy.argtypes = [c.c_void_p]
    lib.opus_encoder_destroy.argtypes = [c.c_void_p]
    lib.opus_decoder_destroy.restype = None
    lib.opus_encoder_destroy.restype = None
    return lib


class AudioCodec:
    def __init__(self, codec: Codec):
        self.codec = codec
        self.lib = load_opus() if codec == "opus" else None
        self.decoder = None
        self.encoder = None
        self.generation = None
        if self.lib:
            error = c.c_int()
            # libopus can decode directly at 16 kHz with its own anti-aliasing filter.
            self.decoder = self.lib.opus_decoder_create(16000, 1, c.byref(error))
            if error.value or not self.decoder:
                raise RuntimeError("could not initialize Opus decoder")

    def decode(self, payload: bytes) -> bytes:
        if not self.lib:
            return payload
        decoded = (c.c_int16 * 320)()
        count = self.lib.opus_decode(self.decoder, payload, len(payload), decoded, 320, 0)
        if count != 320:
            raise ValueError("expected a valid 20 ms mono Opus packet")
        return np.ctypeslib.as_array(decoded).astype("<i2", copy=False).tobytes()

    def prepare(self, samples: np.ndarray, rate: int) -> bytes:
        output_rate = 48000 if self.lib else 24000
        return pcm16(resample(samples, rate, output_rate))

    def frames(self, turn: int, sequence: int, samples: np.ndarray, rate: int):
        return self.encode_frames(turn, sequence, self.prepare(samples, rate))

    def encode_frames(self, turn: int, sequence: int, output: bytes):
        output_rate = 48000 if self.lib else 24000
        frame_bytes = output_rate // 50 * 2
        if self.lib and self.generation != turn:
            if self.encoder:
                self.lib.opus_encoder_destroy(self.encoder)
            error = c.c_int()
            self.encoder = self.lib.opus_encoder_create(48000, 1, 2048, c.byref(error))
            if error.value or not self.encoder:
                raise RuntimeError("could not initialize Opus encoder")
            self.generation = turn
        for offset in range(0, len(output), frame_bytes):
            frame = output[offset:offset + frame_bytes].ljust(frame_bytes, b"\0")
            if self.lib:
                packet = c.create_string_buffer(1275)
                length = self.lib.opus_encode(self.encoder, frame, frame_bytes // 2, packet, len(packet))
                if length <= 0:
                    raise ValueError("could not encode Opus audio")
                frame = packet.raw[:length]
            yield HEADER.pack(turn, sequence) + frame
            sequence += 1

    def close(self):
        if self.encoder:
            self.lib.opus_encoder_destroy(self.encoder)
            self.encoder = None
        if self.decoder:
            self.lib.opus_decoder_destroy(self.decoder)
            self.decoder = None
