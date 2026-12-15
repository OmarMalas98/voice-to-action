"""Private stdin/stdout exchange. Native library messages go to stderr."""

import base64
import json
import os
import sys


def serve(kind: str):
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "wb", buffering=0)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    model = None
    for line in sys.stdin.buffer:
        try:
            request = json.loads(line)
            op = request.pop("op")
            if kind == "stt":
                from app.services.stt import decode_pcm, load_model

                if op == "load":
                    model = load_model(**request)
                    result = {}
                elif op == "transcribe" and model is not None:
                    result = {"text": model.transcribe(decode_pcm(request["pcm"]),
                                                       warm=request["warm"])}
                else:
                    raise ValueError("invalid STT operation")
            elif kind == "tts":
                from app.services.tts import load_model

                if op == "load":
                    model, label = load_model(**request)
                    result = {"label": label}
                elif op == "synthesize" and model is not None:
                    samples, rate = model.synthesize(request["text"])
                    result = {"audio": base64.b64encode(samples.astype("<f4").tobytes()).decode(),
                              "rate": rate}
                else:
                    raise ValueError("invalid TTS operation")
            else:
                raise ValueError("unknown worker")
        except Exception as exc:
            # Do not write request text or audio to inference logs.
            result = {"error": f"{kind}: {type(exc).__name__}: {exc}"}
        protocol.write(json.dumps(result, ensure_ascii=True).encode("ascii") + b"\n")
    protocol.close()


if __name__ == "__main__":
    serve(sys.argv[1])
