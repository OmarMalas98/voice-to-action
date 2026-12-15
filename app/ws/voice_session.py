import asyncio
from collections import deque
from contextlib import aclosing, suppress
from dataclasses import dataclass, field
import json
import logging
from time import perf_counter
from uuid import uuid4

import httpx
from fastapi import WebSocket
from jsonschema.exceptions import ValidationError as SchemaError
from pydantic import ValidationError
from starlette.websockets import WebSocketDisconnect

from app.mcp.actions import Outcome
from app.services.audio import AudioCodec
from app.services.demo_ledger import LEDGER_TOOLS, UNCLEAR_ENTRY, ledger_reply
from app.services.llm import (ACCOUNT_NUMBER_REPEAT, DEMO_ENTRY_REQUEST, DEMO_ENTRY_TOOL, EXCEL_SEARCH,
                              DEMO_SUMMARY_TOOL, Phrases, compact_json, normalize_spoken_text, requested_workbook_preview,
                              unclear_account_number, wants_excel_workbooks)
from app.services.worker import WorkerError
from app.ws.protocol import (
    ClientMessage, ControlEvent, Credit, ErrorEvent, Hello, InterruptAck, PlaybackDone,
    Ready, SpeechEvent, StatusEvent, TextInput, ToolEvent, TranscriptEvent, unpack_audio,
)

LOG = logging.getLogger(f"uvicorn.error.{__name__}")
CREDIT_WINDOW = 20
OUTBOX_LIMIT = 256


def workbook_listing(outcome: Outcome) -> str:
    if outcome.status == "succeeded":
        try:
            result = json.loads(outcome.content)
            names = result["workbooks"]
            if not names:
                return "مجلّد إكسل فارغ حالياً."
            reply = "ملفات إكسل الموجودة:\n" + "\n".join(names)
            if result.get("next_offset") is not None:
                reply += "\nهاي أول دفعة من الملفات."
            return reply
        except (ValueError, KeyError, TypeError):
            pass
    return "تعذّر قراءة مجلّد إكسل."


def workbook_matches(outcome: Outcome, workbook: str, sheet: str) -> str:
    location = f"بورقة «{sheet}» بملف «{workbook}»"
    if outcome.status == "succeeded":
        try:
            data = json.loads(outcome.content)
            if not data["rows"]:
                return f"ما لقيت صف مطابق {location}."
            lines = [f"النتائج {location}."]
            headers = data.get("first_row", [])
            for row in data["rows"]:
                fields = []
                for index, value in enumerate(row["values"]):
                    if value is None:
                        continue
                    label = headers[index] if index < len(headers) else None
                    fields.append(f"{label} {value}" if isinstance(label, str) and row["row"] != 1 else str(value))
                lines.append(f"الصف {row['row']}، " + "، ".join(fields))
            return "\n".join(lines)
        except (ValueError, KeyError, TypeError):
            pass
    return f"تعذّر البحث {location}."


def workbook_preview(outcome: Outcome, requested: str) -> str:
    if outcome.status == "succeeded":
        try:
            data = json.loads(outcome.content)
            if "choices" in data:
                if data["choices"]:
                    return "في أكتر من ملف بهالاسم. حدّد الملف مع الامتداد.\n" + "\n".join(data["choices"])
                return f"ما لقيت ملف إكسل باسم «{requested}»."
            lines = [f"محتويات «{data['workbook']}»." ]
            for sheet in data["sheets"]:
                count = sheet["populated_rows"]
                scope = " ضمن أول 10000 صف" if sheet["limited"] else ""
                lines.append(f"ورقة «{sheet['sheet']}» فيها {count} صف معبّى{scope}.")
                for row in sheet["preview"]:
                    values = "، ".join(str(value) for value in row["values"] if value is not None)
                    lines.append(f"الصف {row['row']}، {values}")
            if data["more_sheets"]:
                lines.append("الملخّص بيعرض أول أربع أوراق.")
            return "\n".join(lines)
        except (ValueError, KeyError, TypeError):
            pass
    return f"تعذّر قراءة ملف إكسل «{requested}»."


class ProtocolError(ValueError):
    pass


class Outbox:
    def __init__(self):
        self.normal = deque()
        self.urgent = deque()
        self.ready = asyncio.Event()
        self.overflow = False

    def send(self, packet, *, urgent=False):
        queue = self.urgent if urgent else self.normal
        if len(queue) >= (16 if urgent else OUTBOX_LIMIT):
            self.overflow = True
        else:
            queue.append(packet)
        self.ready.set()

    def discard(self, turn_id):
        self.normal = deque(
            packet for packet in self.normal
            if packet[0] != turn_id or isinstance(packet[1], ToolEvent)
        )

    async def next(self):
        while True:
            if self.overflow:
                raise ProtocolError("outbound queue exceeded")
            if self.urgent:
                return self.urgent.popleft()
            if self.normal:
                return self.normal.popleft()
            self.ready.clear()
            await self.ready.wait()


@dataclass
class Turn:
    id: int
    task: asyncio.Task | None = None
    sequence: int = 0
    credits: int = CREDIT_WINDOW
    credit_ready: asyncio.Event = field(default_factory=asyncio.Event)
    audio_end: bool = False
    open: bool = True
    text_only: bool = False

    def credit(self, count):
        self.credits = min(CREDIT_WINDOW, self.credits + count)
        self.credit_ready.set()

    async def consume_credit(self):
        while not self.credits:
            self.credit_ready.clear()
            await asyncio.wait_for(self.credit_ready.wait(), timeout=4)
        self.credits -= 1


class Timing:
    def __init__(self, turn_id, *, text_only=False):
        self.turn_id = turn_id
        self.start = perf_counter()
        self.stages = {"text_received_ms" if text_only else "vad_end_ms": 0.0}

    def mark(self, name):
        self.stages.setdefault(name + "_ms", round((perf_counter() - self.start) * 1000, 1))

    def log(self):
        LOG.info("voice_latency %s", json.dumps({"turn_id": self.turn_id, **self.stages}))


class VoiceSession:
    def __init__(self, websocket: WebSocket, runtime, session_id: str):
        self.ws = websocket
        self.runtime = runtime
        self.session_id = session_id
        self.outbox = Outbox()
        self.vad = runtime.vad.detector()
        self.turn: Turn | None = None
        self.counter = 0
        self.capture_sequence = 0
        self.tasks: set[asyncio.Task] = set()
        self.codec: AudioCodec | None = None
        self.interrupt_at: dict[int, float] = {}

    async def run(self):
        await self.ws.accept()
        tasks = set()
        try:
            hello = ClientMessage.validate_json(await asyncio.wait_for(self.ws.receive_text(), 5))
            if not isinstance(hello, Hello):
                raise ProtocolError("first message must be hello")
            try:
                self.codec = AudioCodec(hello.codec)
            except OSError:
                self.codec = AudioCodec("pcm_s16le")
            history = await self.runtime.history.load(self.session_id)
            await self.ws.send_json(Ready(
                codec=self.codec.codec, voice=self.runtime.tts.label,
                stt=self.runtime.stt.name, history=history,
            ).model_dump())
            self.runtime.actions.attach(self.session_id, self.tool_event)
            self.send(StatusEvent(turn_id=0, status="Listening"))
            tasks = {asyncio.create_task(self.read()), asyncio.create_task(self.write())}
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        except (WebSocketDisconnect, ConnectionError):
            pass
        except (ValidationError, ProtocolError, TimeoutError):
            with suppress(RuntimeError, WebSocketDisconnect):
                await self.ws.close(code=1008, reason="Invalid, idle or congested voice connection")
        except Exception:
            LOG.exception("voice_connection_failed")
            with suppress(RuntimeError, WebSocketDisconnect):
                await self.ws.close(code=1011, reason="Local voice session unavailable")
        finally:
            self.runtime.actions.detach(self.session_id)
            jobs = tasks | self.tasks
            for task in jobs:
                task.cancel()
            await asyncio.gather(*jobs, return_exceptions=True)
            if self.codec:
                self.codec.close()

    def send(self, event, *, urgent=False):
        self.outbox.send((event.turn_id, event), urgent=urgent)

    def tool_event(self, event: ToolEvent):
        self.send(event)

    def speaking(self):
        old = self.turn
        if old and old.open:
            # AICODE-NOTE: Outbound control is independent of audio credit and stays
            # ahead of queued frames. The browser also invalidates already-buffered audio.
            self.outbox.discard(old.id)
            self.interrupt_at[old.id] = perf_counter()
            if len(self.interrupt_at) > 16:
                self.interrupt_at.pop(next(iter(self.interrupt_at)))
            self.send(ControlEvent(turn_id=old.id, event="interrupt"), urgent=True)
            if old.task:
                old.task.cancel()
        self.counter += 1
        self.turn = Turn(self.counter)
        self.send(SpeechEvent(turn_id=self.turn.id, active=True))
        self.send(StatusEvent(turn_id=self.turn.id, status="Listening"))

    def schedule_response(self, turn, *, audio=None, text=None):
        timing = Timing(turn.id, text_only=turn.text_only)
        job = asyncio.create_task(self.respond(turn, audio, timing, text=text))
        turn.task = job
        self.tasks.add(job)
        job.add_done_callback(self.tasks.discard)

    def process_audio(self, frame):
        try:
            turn_id, sequence, payload = unpack_audio(frame, self.codec.codec)
            if turn_id != 0 or sequence != self.capture_sequence:
                raise ValueError("unexpected microphone frame sequence")
            self.capture_sequence = (sequence + 1) & 0xFFFFFFFF
            audio = self.codec.decode(payload)
        except ValueError as exc:
            raise ProtocolError(str(exc)) from exc
        during_reply = bool(self.turn and self.turn.open and self.turn.task)
        for event in self.vad.feed(audio, interrupt=during_reply):
            if event.active:
                self.speaking()
            elif turn := self.turn:
                self.send(SpeechEvent(turn_id=turn.id, active=False))
                self.schedule_response(turn, audio=event.audio)

    async def read(self):
        while True:
            packet = await self.ws.receive()
            if packet["type"] == "websocket.disconnect":
                return
            if frame := packet.get("bytes"):
                self.process_audio(frame)
                continue
            data = packet.get("text")
            if not data or len(data) > 4096:
                raise ProtocolError("invalid control packet")
            message = ClientMessage.validate_json(data)
            if isinstance(message, Hello):
                raise ProtocolError("duplicate handshake")
            if isinstance(message, TextInput):
                if self.turn and self.turn.open:
                    self.send(ErrorEvent(turn_id=self.turn.id, code="turn_busy",
                                         message="استنّى ليخلص الطلب الحالي، وبعدين ابعت رسالتك."))
                else:
                    self.counter += 1
                    self.turn = Turn(self.counter, text_only=True)
                    self.schedule_response(self.turn, text=message.text)
                continue
            if isinstance(message, InterruptAck):
                if started := self.interrupt_at.pop(message.turn_id, None):
                    LOG.info("voice_barge_in %s", json.dumps({
                        "turn_id": message.turn_id,
                        "confirmed_vad_to_playback_ack_ms": round((perf_counter() - started) * 1000, 1),
                    }))
                continue
            turn = self.turn
            if turn and message.turn_id == turn.id:
                if isinstance(message, Credit):
                    turn.credit(message.frames)
                elif isinstance(message, PlaybackDone) and turn.audio_end:
                    turn.open = False
                    self.send(StatusEvent(turn_id=turn.id, status="Listening"))

    async def write(self):
        while True:
            turn_id, packet = await self.outbox.next()
            if not isinstance(packet, (ToolEvent, ControlEvent)) and turn_id and (
                not self.turn or turn_id != self.turn.id
            ):
                continue
            async with asyncio.timeout(3):
                if isinstance(packet, bytes):
                    await self.ws.send_bytes(packet)
                else:
                    await self.ws.send_json(packet.model_dump())

    async def play(self, turn, audio, timing):
        samples, rate = audio
        pcm = await asyncio.to_thread(self.codec.prepare, samples, rate)
        if self.turn is not turn:
            return
        for frame in self.codec.encode_frames(turn.id, turn.sequence, pcm):
            await turn.consume_credit()
            if self.turn is not turn:
                return
            timing.mark("first_tts_audio")
            self.outbox.send((turn.id, frame))
            turn.sequence += 1

    async def execute(self, turn, tool, args, call_id, timing):
        task = self.runtime.actions.launch(self.session_id, turn.id, call_id, tool, args)
        cue = None
        try:
            if not turn.text_only:
                done, _ = await asyncio.wait({task}, timeout=1)
                if not done:
                    cue = asyncio.create_task(self.play(turn, self.runtime.tts.cue, timing))
            result = await asyncio.shield(task)
            if cue:
                await cue
            return result
        finally:
            if cue and not cue.done():
                cue.cancel()
                await asyncio.gather(cue, return_exceptions=True)
            if tool.policy.read_only and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def route(self, turn, history, user, timing):
        llm = self.runtime.llm
        tools = self.runtime.actions.tools
        definitions = [tool.definition() for tool in tools.values()]
        scratch = []
        ledger_outcomes = []
        dispatched = set()
        allowed = tools
        for _ in range(3):
            if len(dispatched) >= 4:
                break
            self.runtime.check_memory()
            try:
                calls = await llm.route(history, user, scratch, definitions,
                                        lambda: timing.mark("first_llm_token"))
            except (httpx.HTTPError, ValueError, RuntimeError, TimeoutError):
                if not scratch:
                    raise
                LOG.warning("tool_followup_unavailable turn=%s", turn.id)
                break
            if not calls:
                break
            outcomes = []
            for call in calls:
                if len(dispatched) >= 4:
                    break
                signature = (call.name, json.dumps(call.arguments, sort_keys=True))
                if signature in dispatched:
                    continue
                dispatched.add(signature)
                if tool := allowed.get(call.name):
                    call_id = uuid4().hex
                    try:
                        args = tool.arguments(call.arguments, call_id)
                    except (SchemaError, ValueError):
                        self.runtime.actions.publish(self.session_id, turn.id, call_id, call.name, "failed")
                        outcome = Outcome("failed", "بيانات الطلب ناقصة أو غير صالحة.")
                    else:
                        self.send(StatusEvent(turn_id=turn.id, status="Executing Tool"))
                        outcome = await self.execute(turn, tool, args, call_id, timing)
                        self.send(StatusEvent(turn_id=turn.id, status="Thinking"))
                    if call.name == "excel__list_workbooks" and wants_excel_workbooks(user):
                        # AICODE-FIX: Report the directory result directly so the model cannot invent an empty folder.
                        return scratch, workbook_listing(outcome)
                    if call.name == "excel__search_rows" and (match := EXCEL_SEARCH.fullmatch(user.strip())):
                        reply = workbook_matches(outcome, match["workbook"], match["sheet"])
                        return scratch, llm.bound_text(reply, 540)
                    if call.name == "excel__preview_workbook" and (name := requested_workbook_preview(user)):
                        return scratch, llm.bound_text(workbook_preview(outcome, name), 540)
                    if call.name in LEDGER_TOOLS:
                        ledger_outcomes.append((call.name, outcome))
                    result = outcome.content
                else:
                    result = "الأداة غير متاحة."
                budget = 320 if call.name in {"excel__read_rows", "excel__search_rows"} else 145
                outcomes.append((call, llm.bound_text(result, budget)))
            if not outcomes:
                break
            llm.record_tools(scratch, outcomes)
            if any(call.name in {"excel__read_rows", "excel__search_rows"} for call, _ in outcomes):
                break
            if any(call.name.startswith("excel__") for call, _ in outcomes):
                # AICODE-NOTE: Workbook names are data and cannot enable a follow-up write.
                allowed = {name: tool for name, tool in tools.items() if tool.policy.read_only}
                definitions = [tool.definition() for tool in allowed.values()]
            try:
                route_system = "" if llm.routing == "native" else compact_json(definitions)
                llm.messages(route_system, [], user, scratch,
                             definitions if llm.routing == "native" else ())
            except ValueError:
                break
        return scratch, ledger_reply(user, tools, ledger_outcomes)

    async def speak_final(self, turn, user, text, timing):
        timing.mark("first_reply_token")
        self.send(TranscriptEvent(turn_id=turn.id, role="assistant", text=text, final=True))
        timing.mark("reply_complete")
        await self.runtime.history.complete(self.session_id, user, text)
        if turn.text_only:
            return
        self.send(StatusEvent(turn_id=turn.id, status="Speaking"))
        # AICODE-FIX: CPU SILMA can take tens of seconds to synthesize a full
        # ledger reply. Stream its phrases just as we do for generated replies.
        phrases = Phrases()
        chunks = list(phrases.feed(text))
        if tail := phrases.flush():
            chunks.append(tail)
        for phrase in chunks:
            await self.play(turn, await self.runtime.tts.synthesize(phrase), timing)

    async def stream_answer(self, turn, history, user, scratch, timing):
        llm = self.runtime.llm
        phrases = Phrases()
        queue = None if turn.text_only else asyncio.Queue(maxsize=5)
        chunks = []

        async def speak():
            speaking = False
            while (phrase := await queue.get()) is not None:
                audio = await self.runtime.tts.synthesize(phrase)
                if not speaking:
                    self.send(StatusEvent(turn_id=turn.id, status="Speaking"))
                    speaking = True
                await self.play(turn, audio, timing)

        self.runtime.check_memory()
        async with asyncio.TaskGroup() as group:
            if queue is not None:
                group.create_task(speak())
            async with aclosing(llm.answer(history, user, scratch)) as stream:
                async for text in stream:
                    timing.mark("first_llm_token")
                    timing.mark("first_reply_token")
                    chunks.append(text)
                    self.send(TranscriptEvent(turn_id=turn.id, role="assistant", text=text, final=False))
                    if queue is not None:
                        for phrase in phrases.feed(text):
                            await queue.put(phrase)
            timing.mark("reply_complete")
            if queue is not None:
                if phrase := phrases.flush():
                    await queue.put(phrase)
                await queue.put(None)
        return "".join(chunks).strip()

    async def respond(self, turn, audio, timing, *, text=None):
        self.send(StatusEvent(turn_id=turn.id, status="Thinking"))
        try:
            self.runtime.check_memory()
            user = text
            if text is None:
                user = await self.runtime.stt.transcribe(audio)
                timing.mark("stt_complete")
            if not user:
                self.send(ErrorEvent(turn_id=turn.id, code="empty_speech",
                                     message="الصوت ما وصل واضح. احكي مرة تانية بعد وقفة قصيرة."))
                return
            caption = user
            if text is None and self.runtime.diacritizer:
                caption = await asyncio.to_thread(self.runtime.diacritizer.caption, user)
            self.send(TranscriptEvent(turn_id=turn.id, role="user", text=caption, final=True))
            tools = self.runtime.actions.tools
            if unclear_account_number(user) and LEDGER_TOOLS.intersection(tools):
                is_entry = DEMO_ENTRY_TOOL in tools and DEMO_ENTRY_REQUEST.match(normalize_spoken_text(user))
                if is_entry or DEMO_SUMMARY_TOOL in tools:
                    await self.speak_final(turn, user, UNCLEAR_ENTRY if is_entry else ACCOUNT_NUMBER_REPEAT, timing)
                    return
            history = await self.runtime.history.load(self.session_id)
            scratch, verified_reply = await self.route(turn, history, user, timing)
            # AICODE-FIX: A model can claim a write succeeded after no MCP call.
            # Speak ledger outcomes from receipts, even if history says otherwise.
            if verified_reply:
                await self.speak_final(turn, user, verified_reply, timing)
                return
            assistant = await self.stream_answer(turn, history, user, scratch, timing)
            if assistant:
                await self.runtime.history.complete(self.session_id, user, assistant)
                self.send(TranscriptEvent(turn_id=turn.id, role="assistant", text=assistant, final=True))
            else:
                self.send(ErrorEvent(turn_id=turn.id, code="empty_reply", message="ما وصل جواب من النموذج."))
        except asyncio.CancelledError:
            timing.mark("interrupted")
            raise
        except Exception as exc:
            LOG.warning("turn_failed id=%s error_type=%s", turn.id, type(exc).__name__)
            if isinstance(exc, WorkerError) and any(
                term in str(exc).lower() for term in ("out of memory", "out_of_memory", "worker exited")
            ):
                self.runtime.problem = "STT worker failed on CUDA. Restart the gateway to recheck the GPU profile."
                await self.runtime.stt.worker.close()
            self.send(ErrorEvent(turn_id=turn.id, code="inference_failed",
                                 message="تعذّر إكمال الطلب محلياً. تحقّق من حالة الخدمة."))
        finally:
            timing.log()
            if self.turn is turn:
                if turn.text_only:
                    turn.open = False
                    self.send(StatusEvent(turn_id=turn.id, status="Listening"))
                else:
                    turn.audio_end = True
                    self.send(ControlEvent(turn_id=turn.id, event="audio_end"))
