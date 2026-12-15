# Offline Syrian Arabic Voice-to-Action

A loopback-only voice assistant. Speak Syrian Arabic, see the transcript after a
pause, and hear the answer as phrases are synthesized. Speak again to cut off the
answer, even while a tool is running. The Arabic browser interface shows the
actual local voice and the outcome of each action.

| Stage | 4 GB profile |
| --- | --- |
| VAD | Silero v6 ONNX, CPU |
| Transcription | CUDA faster-whisper small, INT8 weights and FP16 compute, measured base fallback |
| Conversation and tools | Jais 3 3.7B Q4_K_M through Ollama, 2,048-token context, starts at 20 GPU layers |
| Speech | SILMA v1, CPU, with a Syrian reference. Arabic Piper demo if the reference is absent |
| Storage | Last six completed messages in Redis. Demo ledger in SQLite |

The official Jais-ASR checkpoint has 6B parameters. Its ideal 4-bit weights alone
would occupy about 3 GB. The adapter exists, and the strict 1.2 GB profile skips
that checkpoint before CUDA allocation. Whisper displays its original Arabic
transcript by default. Set STT_TASHKEEL=true and rebuild the gateway to add
best-effort CATT diacritics on CPU. The gateway always uses the original Whisper
text to interpret requests.

## 1. Provision once with internet access

Use Linux with the NVIDIA Container Toolkit, or Docker Desktop with the WSL2
backend and an up-to-date NVIDIA Windows driver. Allow WSL enough RAM to run
the containers alongside the host. Use a 4 GB NVIDIA GPU and at least 16 GB of
system RAM. Close other GPU inference workloads for calibration.

From the directory containing this README, using Python 3.11 or later:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
python -m pip install "huggingface-hub==1.4.1"
python -m pip install --no-deps "silero-vad==6.2.1"
python scripts/stage_assets.py --ollama-cache "$env:USERPROFILE/.ollama/models"

docker compose pull --policy missing redis web ollama
docker compose build gateway
```

On Linux use cp .env.example .env and pass --ollama-cache ~/.ollama/models.
Omit --ollama-cache if the official Jais quantization is not already cached.
The staging script prepares Whisper small and base, Silero, Piper, and the
Jais GGUF and tokenizer. It skips complete local files, records the upstream
snapshot revision for downloads, and uses the existing Ollama blob when available.
The latter may be hard-linked
to assets/jais.gguf and should be treated as read-only. Set STAGED_ASSETS to an
absolute path in .env to keep model files outside the project. STT_MODEL=medium
requires staging with --medium and must pass the same VRAM ceiling.

For SILMA, also run the staging command with --silma. Place a short, clean WAV of
a Syrian speaker you have permission to use in assets/syrian_voice_ref.wav.
Put its exact spoken transcript in assets/syrian_voice_ref.txt as UTF-8.
The audio and transcript can live under your STAGED_ASSETS directory instead.
Set WITH_SILMA=1 in .env and rebuild the gateway to include SILMA's CPU
dependencies. The default build uses Piper. The demo voice is Jordanian Arabic, and
its accent and pronunciation differ from the Syrian reference profile.

Provisioning is a first-time step. The gateway reuses the pinned Ollama
image's CUDA 12 libraries. Its Python packages include CTranslate2 4.6.3,
which uses a CUDA kernel for Whisper's convolution. Docker caches completed
package downloads for retries and subsequent builds.
Once the assets and images are available, use the offline commands below.

A fully disconnected machine can receive the prebuilt Docker images via
docker save and docker load and the same staged assets directory via local media.

## 2. Start offline

Staged files and built images are sufficient for these commands. Use the same
Docker Compose project name for subsequent runs.

```text
docker compose up -d --wait --no-build --pull never ollama redis
docker compose exec ollama sh -c 'ollama show jais-3-syrian:q4_k_m >/dev/null 2>&1 || ollama create jais-3-syrian:q4_k_m -f /import/Modelfile'
docker compose up -d --no-build --pull never
docker compose logs -f gateway
```

Open http://127.0.0.1:8000 in Chrome or Edge. Type a message and press Enter or
click إرسال. Shift+Enter inserts a new line. Typed turns show text replies and
can use the same tools and conversation history without microphone access.
Click شغّل الميكروفون and grant permission whenever you want to switch to voice.
If you use another VOICE_PORT, open the same loopback IP with that port.
PCM works by default. Opus is enabled only when browser encoding and decoding
are available. Headphones can improve interruption detection on a speaker setup.

GET /healthz reports liveness. GET /readyz reports the selected STT, Jais
offload, tool routing, voice, sampled isolated STT peak, sampled combined free
VRAM, and any startup error. Calibration tests STT in isolation and together
with Jais. It rejects STT above 1,200,000,000 bytes and profiles below 512 MiB
of measured free VRAM. Free memory comes from NVIDIA NVML. If measurements are
unavailable or unstable, check that the GPU and the NVIDIA utility capability
are available in the container. The sampled peak cannot guarantee that another
process will leave the GPU budget available later. The gateway checks headroom
before inference and stops admitting work when it falls below the reserve.

Try these requests against the fictional demo ledger:

- دوّرلي على مكتبة القلعة بحلب.
- شو ملخص الحساب رقم مية واثنين؟
- سجّل قيد خمس مية ليرة على الحساب مية واثنين، ملاحظته دفعة تجريبية.
- After the account is identified in the conversation, say سجّل له في هذا الحساب عشرة ليرة.
  If you omit the note, the demo entry uses `قيد صوتي`.

Stop the Compose project with docker compose down. It retains the Redis
history, SQLite ledger, and imported Jais model volumes.

## Local connectors and wire protocol

### Excel

Copy `.xlsx` or `.xlsm` workbooks into the project's `excel/` folder, or set
`EXCEL_FOLDER` in `.env` to a dedicated existing directory. The folder is
mounted read-only. The connector sees files directly in that directory and
reads their latest saved contents on each request. It opens worksheets
and reads cached formula results without recalculating or running macros.
Legacy `.xls` files can be saved as `.xlsx` in Excel.

Try `شو ملفات إكسل الموجودة؟` or `فتّش عن مكتبة القلعة بورقة العملاء بملف مبيعات.xlsx`.
For more precise results, name both the workbook and the sheet. The connector
searches the first 10,000 rows and 24 columns, and returns up to 10 rows at a time.

Edit mcp_config.json or set MCP_CONFIG_FILE. A stdio entry contains name,
transport=stdio, command, args, and optional env. {python} selects the
gateway's Python. Commands must be installed in the gateway image. For SSE use
transport=sse and a local URL. Attach the connector to the same private Compose
network to use its service name. Supply tools as an optional allowlist keyed by
the connector's tool names. Use read_only=true for read-only tools and
idempotency_field for an input field that supports a gateway-supplied write key.
Tools without a policy are treated as writes. The gateway never automatically
replays an uncertain write. Connectors are trusted local programs. Keep their
schemas and responses short, and expose only the tools needed by this assistant.

Clients first load / to obtain a same-origin session cookie and then open
/v1/voice/live with that Origin. Send {"type":"hello","version":1,"codec":"pcm_s16le"}
or choose opus. The ready event confirms the negotiated codec and restored text.
For a typed turn, send {"type":"text","text":"شو ملخص الحساب رقم 102؟"} after ready.
The gateway accepts up to 1,000 characters per message and sends the same
transcript and tool events as a voice turn. A typed turn ends with Listening
status and sends no audio frames. Send the next message after that status.
All audio frames start with little-endian uint32 turn ID and sequence number.
Uplink turn IDs are zero and sequences start at zero. Each downstream turn starts
its sequence at zero. PCM packets hold 20 ms at 16 kHz upstream and 24 kHz
downstream. Opus packets hold 20 ms of raw mono Opus at 48 kHz on the wire.
The server grants an initial 20 frames of downstream credit. Send a credit event
for played frames. On control/interrupt, immediately drop the named turn's queued
audio and send interrupt_ack after clearing the playback queue. On
control/audio_end, send playback_done once that turn is drained.
Speech, transcript, status, tool, and error events are JSON. Readiness errors use
the separate /readyz response.

The runtime containers are on an internal network and the web proxy only
forwards to the gateway. The browser client uses no hosted scripts or fonts.
A custom MCP process can access its own installed local software. Place any
networked connector on the internal network to keep the same offline boundary.

## Verify

Install pytest and Playwright for development and provide Chrome or Edge.
Run python -m pytest from the project directory. Set RUN_BROWSER_TESTS=1
to include the microphone-fixture browser checks. The browser fixtures use
synthetic audio and deterministic inference so they can test streaming and
barge-in without a model stack. The integration tests also exercise the
actual MCP SDK and SQLite.

For hardware acceptance:

1. Start the provisioned Compose stack with external network access disabled.
   Confirm ready=true and record the startup VRAM readings from /readyz.
2. Run the three Arabic requests above, plus sustained speech that reaches the
   15-second cap. Verify one new ledger entry. For example, inspect the ledger
   from the gateway with Python's sqlite3 module.
3. While a multi-phrase response plays, say another request. Check that the old
   audio stops while the new microphone stream continues. The browser records
   performance marks voice-interrupt-received and voice-worklet-cleared.
   Their difference measures client clearing. The voice_barge_in gateway log
   measures the round trip from confirmed VAD start through the playback-clear
   acknowledgement, on one clock.
4. Use the voice_latency JSON lines in docker compose logs gateway to calculate
   p50 and p95 for each stage over at least 20 warm turns. All timestamps are
   milliseconds relative to VAD end. Compare first_tts_audio_ms with
   reply_complete_ms on multi-phrase answers. Check both voice profiles for
   label and pronunciation. SILMA requires the reference described above.

If Jais fails the startup tool probe, check the pinned Ollama version and the
imported Q4_K_M model. If speech assets are missing, stage them separately and
restart only the gateway. If no GPU profile passes, check free VRAM, ensure the
base checkpoint is available, and review the candidate diagnostics in the
gateway logs.

## License

The application source is available under the [MIT License](LICENSE).
Third-party dependencies, models, and voice assets follow their respective licenses.
