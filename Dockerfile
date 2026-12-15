FROM ollama/ollama:0.40.17@sha256:ccc42bcd3d5fcf7ab0d532b300382154e1a4da56fc666bdb313b78ebdd912754 AS cuda_libraries

FROM python:3.12.12-slim-bookworm@sha256:593bd06efe90efa80dc4eee3948be7c0fde4134606dd40d8dd8dbcade98e669c AS silma_build
ARG WITH_SILMA=0
COPY requirements-silma.txt /tmp/requirements-silma.txt
# AICODE-FIX: SILMA's cdifflib dependency compiles against Python.h. The
# compiler and libc headers stay in this stage. Only the venv is copied out.
RUN if [ "$WITH_SILMA" = 1 ]; then \
      apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev && \
      rm -rf /var/lib/apt/lists/*; \
    fi
RUN --mount=type=cache,id=syrian-voice-gateway-pip,target=/root/.cache/pip,sharing=locked \
    mkdir -p /opt/silma && if [ "$WITH_SILMA" = 1 ]; then \
      python -m venv /opt/silma && \
      /opt/silma/bin/pip install --index-url https://download.pytorch.org/whl/cpu \
        torch==2.8.0+cpu torchaudio==2.8.0+cpu torchvision==0.23.0+cpu && \
      /opt/silma/bin/pip install -r /tmp/requirements-silma.txt; \
    fi

FROM python:3.12.12-slim-bookworm@sha256:593bd06efe90efa80dc4eee3948be7c0fde4134606dd40d8dd8dbcade98e669c

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libgomp1 libopus0 && rm -rf /var/lib/apt/lists/*
WORKDIR /srv/voice

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    PATH=/opt/voice/bin:$PATH \
    LD_LIBRARY_PATH=/opt/cuda12/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64

COPY requirements.txt requirements-silma.txt ./
RUN --mount=type=cache,id=syrian-voice-gateway-pip,target=/root/.cache/pip,sharing=locked \
    python -m venv /opt/voice && /opt/voice/bin/pip install -r requirements.txt

# AICODE-NOTE: CTranslate2 4.6.3 implements Whisper's convolution in CUDA.
# Reuse the pinned Ollama image's CUDA 12 runtime and cuBLAS libraries.
COPY --from=cuda_libraries /usr/lib/ollama/cuda_v12/libcublas*.so* /usr/lib/ollama/cuda_v12/libcudart.so* /opt/cuda12/lib/
RUN /opt/voice/bin/python -c 'import ctypes; ctypes.CDLL("libcublas.so.12"); import ctranslate2'

ARG WITH_TASHKEEL=false
RUN --mount=type=cache,id=syrian-voice-gateway-pip,target=/root/.cache/pip,sharing=locked \
    case "$(printf '%s' "$WITH_TASHKEEL" | tr '[:upper:]' '[:lower:]')" in \
      1|on|t|true|y|yes) /opt/voice/bin/pip install --no-deps catt-tashkeel==1.0.2 ;; \
    esac

COPY --from=silma_build /opt/silma /opt/silma

COPY app app
COPY mcp_servers mcp_servers
COPY frontend frontend
COPY mcp_config.json .
RUN mkdir -p /srv/voice/data /srv/voice/assets && chown -R 10001:10001 /srv/voice/data
USER 10001:10001
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--ws-max-size", "4096", "--ws-max-queue", "16"]
