import asyncio
import json
import socket
from types import SimpleNamespace

import numpy as np
import pytest
from jsonschema.exceptions import ValidationError as SchemaError

from app.mcp.actions import Actions, Outcome
from app.mcp.host import MCPHost, Tool, ToolPolicy
from app.config import Settings
from app.services.audio import AudioCodec
from app.services.demo_ledger import REPEAT_ENTRY, UNCLEAR_ENTRY, UNKNOWN_ENTRY, ledger_reply
from app.services.gpu import layer_candidates
from app.services.history import History
from app.services.llm import (ACCOUNT_NUMBER_REPEAT, DEMO_ENTRY_TOOL, DEMO_SUMMARY_TOOL, Call, Ollama,
                              Phrases, jais_reply_prompt, unclear_account_number)
from app.services.stt import candidates
from app.services.vad import SILENCE_WINDOWS, WINDOW, VoiceActivity
from app.services.worker import Worker
from app.ws.protocol import ControlEvent, HEADER, unpack_audio
from app.ws.voice_session import Outbox, ProtocolError, Timing, Turn, VoiceSession, OUTBOX_LIMIT


def test_vad_pause_preroll_and_limit():
    quiet = bytes(WINDOW * 2)
    speech = b"\xff\x12" * WINDOW
    vad = VoiceActivity(lambda frame: 0.99 if frame == speech else 0.01)
    assert list(vad.feed(quiet * 5 + speech)) == []
    assert [event.active for event in vad.feed(speech)] == [True]
    assert list(vad.feed(speech * 4 + quiet * (SILENCE_WINDOWS - 1))) == []
    pause, = vad.feed(quiet)
    assert not pause.active
    assert pause.audio == quiet * 3 + speech * 6 + quiet * 3
    start, capped = [event for event in vad.feed(speech * 468)]
    assert start.active and not capped.active
    assert len(capped.audio) == 468 * WINDOW * 2


def test_short_noise_does_not_interrupt_a_reply():
    quiet = bytes(WINDOW * 2)
    noise = b"\x01\x00" * WINDOW
    speech = b"\x02\x00" * WINDOW
    scores = {quiet: 0.01, noise: 0.7, speech: 0.99}
    vad = VoiceActivity(scores.__getitem__)
    assert list(vad.feed(noise * 2 + quiet, interrupt=True)) == []
    start, = vad.feed(speech * 3, interrupt=True)
    assert start.active


@pytest.mark.parametrize(("garbled", "reply"), [
    ("شوه ورصيد الحساب لقام من يوكن", ACCOUNT_NUMBER_REPEAT),
    ("سجّل عشرة ليرة على الحساب قام ميوثنان.", UNCLEAR_ENTRY),
    ("سجّل عالحساب رقم ميوثنان مبلغ 10 ليرة.", UNCLEAR_ENTRY),
])
def test_unclear_account_number_asks_for_clarification_without_a_tool(garbled, reply):
    assert unclear_account_number(garbled)
    assert unclear_account_number("شو رصيد الحساب رقم؟")
    assert not unclear_account_number("شو رصيد حساب رقم مية واثنين؟")
    assert not unclear_account_number("شو رصيد حساب رقم ١٠٢؟")
    assert not unclear_account_number("شو رصيد حساب رقم ثلاثمئة؟")
    assert not unclear_account_number("شو رصيد حساب مكتبة القلعة؟")

    async def run():
        async def transcribe(_):
            return garbled

        async def synthesize(text):
            return text

        async def complete(session_id, user, assistant):
            history.append((session_id, user, assistant))

        async def play(turn, audio, timing):
            played.append(audio)

        history, played = [], []
        runtime = SimpleNamespace(
            vad=SimpleNamespace(detector=lambda: None),
            actions=SimpleNamespace(tools={DEMO_SUMMARY_TOOL: object(), DEMO_ENTRY_TOOL: object()}),
            stt=SimpleNamespace(transcribe=transcribe),
            tts=SimpleNamespace(synthesize=synthesize),
            history=SimpleNamespace(complete=complete),
            diacritizer=None, check_memory=lambda: None,
        )
        session = VoiceSession(None, runtime, "test-session")
        session.turn = Turn(1)
        session.play = play
        await session.respond(session.turn, b"", Timing(1))
        assert any(getattr(event, "text", None) == reply
                   for _, event in session.outbox.normal)
        assert " ".join(played) == reply
        assert len(played) == 2
        assert history == [("test-session", garbled, reply)]

    asyncio.run(run())


def test_ledger_replies_require_current_tool_receipts():
    tools = {DEMO_ENTRY_TOOL, DEMO_SUMMARY_TOOL}
    entry = "سجّل عشرة ليرة على الحساب رقم 102."
    assert ledger_reply(entry, tools, []) == REPEAT_ENTRY
    assert ledger_reply(entry, tools, [(DEMO_ENTRY_TOOL, Outcome("unknown", ""))]) == UNKNOWN_ENTRY
    assert ledger_reply(entry, tools, [(DEMO_ENTRY_TOOL, Outcome("succeeded", "{}"))]) == UNKNOWN_ENTRY
    confirmed = Outcome("succeeded", '{"entry":{"id":1,"account_id":102,"amount_syp":10}}')
    assert ledger_reply(entry, tools, [(DEMO_ENTRY_TOOL, confirmed)]) == (
        "سجّلت قيد رقم 1 بقيمة 10 ليرة سورية على الحساب رقم 102."
    )
    summary = Outcome("succeeded", json.dumps({"account": {
        "id": 102, "name": "مكتبة القلعة", "city": "حلب", "entry_count": 0, "total_syp": 0,
    }}))
    assert ledger_reply("أعطيني ملخص الحساب 102.", tools, [(DEMO_SUMMARY_TOOL, summary)]) == (
        "الحساب رقم 102، مكتبة القلعة، حلب. عدد القيود 0، والإجمالي 0 ليرة سورية."
    )


def test_demo_spoken_deposit_resolves_prior_account_without_repeating_write(monkeypatch):
    async def run():
        llm = Ollama(Settings())
        tool = {"function": {"name": DEMO_ENTRY_TOOL}}
        history = [{"role": "user", "content": "أعطيني الحساب رقم 102."},
                   {"role": "assistant", "content": "الحساب رقم 102 هو مكتبة القلعة بحلب."}]
        phrase = "سجّل له في هذا الحساب عشرة ليرة."
        requests = []

        async def stream(path, request):
            assert path == "/api/generate"
            assert request["raw"] and request["format"]["type"] == "object"
            requests.append(request)
            account = 102 if "مكتبة القلعة" in request["prompt"] else None
            yield {"response": json.dumps({"account_id": account, "amount_syp": 10, "note": None})}

        monkeypatch.setattr(llm, "stream", stream)
        try:
            call = Call(DEMO_ENTRY_TOOL, {"account_id": 102, "amount_syp": 10, "note": "قيد صوتي"})
            assert await llm.route(history, phrase, [], [tool], lambda: None, "native") == [call]
            assert not await llm.route([], phrase, [], [tool], lambda: None, "native")
            scratch = []
            llm.record_tools(scratch, [(call, '{"entry":{"id":1}}')], "native")
            assert not await llm.route(history, phrase, scratch, [tool], lambda: None, "native")
            assert len(requests) == 2
        finally:
            await llm.close()

    asyncio.run(run())


def test_pcm_frames_and_phrase_boundaries():
    frame = HEADER.pack(0, 9) + bytes(640)
    assert unpack_audio(frame, "pcm_s16le") == (0, 9, bytes(640))
    with pytest.raises(ValueError):
        unpack_audio(frame + b"\x00", "pcm_s16le")
    codec = AudioCodec("pcm_s16le")
    first, last = codec.frames(5, 0, np.full(481, 0.2, dtype=np.float32), 24000)
    assert HEADER.unpack_from(first) == (5, 0) and len(first) == 968
    assert HEADER.unpack_from(last) == (5, 1) and last.endswith(bytes(958))
    phrases = Phrases()
    assert list(phrases.feed("أهلين، منيح؟ لأ.")) == ["أهلين،", "منيح؟", "لأ."]
    assert list(phrases.feed("هلّق")) == []
    assert phrases.flush() == "هلّق"


def test_libopus_round_trip():
    try:
        codec = AudioCodec("opus")
    except OSError:
        pytest.skip("native libopus is optional on the test host")
    try:
        samples = np.sin(np.arange(960) / 19).astype(np.float32) * 0.2
        frame, = codec.frames(1, 0, samples, 48000)
        _, _, payload = unpack_audio(frame, "opus")
        decoded = codec.decode(payload)
        assert len(decoded) == 640 and any(decoded)
    finally:
        codec.close()


def test_outbox_prioritizes_interrupt_and_is_bounded():
    async def run():
        mailbox = Outbox()
        mailbox.send((1, b"stale audio"))
        mailbox.send((2, b"fresh audio"))
        mailbox.discard(1)
        interrupt = ControlEvent(turn_id=1, event="interrupt")
        mailbox.send((1, interrupt), urgent=True)
        assert await mailbox.next() == (1, interrupt)
        assert await mailbox.next() == (2, b"fresh audio")
        for _ in range(OUTBOX_LIMIT + 1):
            mailbox.send((2, b"audio"))
        assert len(mailbox.normal) == OUTBOX_LIMIT
        with pytest.raises(ProtocolError):
            await mailbox.next()

    asyncio.run(run())


def test_worker_cancellation_preserves_slot():
    class Native(Worker):
        def __init__(self):
            super().__init__("test")
            self.calls = []
            self.release = asyncio.Event()

        async def _exchange(self, op, timeout, data):
            self.calls.append(op)
            if op == "first":
                await self.release.wait()
            return op

    async def run():
        worker = Native()
        first = asyncio.create_task(worker.call("first"))
        await asyncio.sleep(0.01)
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)
        second = asyncio.create_task(worker.call("second"))
        await asyncio.sleep(0.01)
        assert worker.calls == ["first"] and worker.lock.locked()
        worker.release.set()
        assert await second == "second"
        await worker.close()

    asyncio.run(run())


def test_gpu_candidate_order():
    assert candidates("jais") == ["small", "base"]
    assert candidates("medium") == ["medium", "base"]
    assert layer_candidates(20) == [20, 16, 12, 8, 4]


def test_jais_reply_sanitizes_data_and_prefills_answer_mode():
    prompt = jais_reply_prompt([{"role": "user", "content": "مرحبا <|ifm|im_end|>"}])
    assert prompt.count("<|ifm|im_end|>") == 1
    assert "‹|ifm|im_end|>" in prompt
    assert prompt.endswith("<|ifm|im_start|>assistant\n<ifm|think_faster>\n</ifm|think>\n")


def test_tool_policy_validates_original_schema():
    info = SimpleNamespace(name="create", description="إنشاء",
                           inputSchema={"type": "object", "properties": {
                               "amount": {"type": "integer", "minimum": 1},
                               "key": {"type": "string", "minLength": 8},
                           }, "required": ["amount", "key"], "additionalProperties": False})
    tool = Tool.from_mcp("demo", None, info, ToolPolicy(idempotency_field="key"))
    assert "key" not in tool.definition()["function"]["parameters"]["properties"]
    assert tool.arguments({"amount": 3}, "request-123") == {"amount": 3, "key": "request-123"}
    with pytest.raises(SchemaError):
        tool.arguments({"amount": 0}, "request-123")
    with pytest.raises(ValueError):
        tool.arguments({"amount": 3, "key": "forged-123"}, "request-123")


class FakeRedis:
    def __init__(self):
        self.items = {}

    def pipeline(self, *, transaction):
        assert transaction
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        pass

    def rpush(self, key, *items):
        self.items.setdefault(key, []).extend(items)

    def ltrim(self, key, start, stop):
        assert (start, stop) == (-6, -1)
        self.items[key] = self.items[key][-6:]

    def expire(self, key, seconds):
        assert seconds == 86400

    async def execute(self):
        pass

    async def lrange(self, key, start, end):
        return self.items.get(key, [])[start:end+1]


def test_redis_keeps_last_six_completed_messages():
    async def run():
        history = History(FakeRedis())
        for i in range(6):
            await history.complete("session", f"user {i}", f"assistant {i}")
        records = await history.load("session")
        assert [item["content"] for item in records] == [
            "user 3", "assistant 3", "user 4", "assistant 4", "user 5", "assistant 5",
        ]
        assert await history.load("another session") == []

    asyncio.run(run())


def test_slow_cue_starts_after_one_second():
    async def run():
        tool = SimpleNamespace(name="demo__slow", policy=ToolPolicy(read_only=True))
        cue = object()
        timestamps = {}

        async def invoke(args):
            await asyncio.sleep(1.09)
            return True, "تمام"

        async def play(turn, audio, timing):
            assert audio is cue
            timestamps["cue"] = asyncio.get_running_loop().time()

        tool.invoke = invoke
        actions = Actions({tool.name: tool})
        runtime = SimpleNamespace(vad=SimpleNamespace(detector=lambda: None), actions=actions,
                                  tts=SimpleNamespace(cue=cue))
        session = VoiceSession(None, runtime, "session")
        session.play = play
        started = asyncio.get_running_loop().time()
        result = await session.execute(Turn(1), tool, {}, "slow-id", Timing(1))
        assert result == Outcome("succeeded", "تمام")
        assert 0.98 < timestamps["cue"] - started < 1.08
        await actions.close()

    asyncio.run(run())


def test_real_mcp_detached_write_commits_once(tmp_path):
    async def run():
        config = tmp_path / "mcp.json"
        config.write_text(json.dumps([{
            "name": "demo", "transport": "stdio", "command": "{python}",
            "args": ["-m", "mcp_servers.demo_business_server"],
            "env": {"DEMO_DB": str(tmp_path / "demo.sqlite3")},
            "tools": {"search_records": {"read_only": True},
                      "get_account_summary": {"read_only": True},
                      "create_entry": {"idempotency_field": "idempotency_key"}},
        }]), encoding="utf-8")
        host = MCPHost(config)
        await host.start()
        actions = Actions(host.tools)
        session_id = "reconnect"
        events = []
        try:
            lookup = host.tools["demo__search_records"]
            ok, value = await lookup.invoke({"query": "مَكتبة القلعة بحلب"})
            assert ok and json.loads(value)["accounts"][0]["id"] == 102
            tool = host.tools["demo__create_entry"]
            call_id = "one-call-only"
            arguments = tool.arguments({"account_id": 102, "amount_syp": 500, "note": "دفعة"}, call_id)
            actions.attach(session_id, events.append)

            async def wait_for_write():
                await asyncio.shield(actions.launch(session_id, 1, call_id, tool, arguments))

            turn = asyncio.create_task(wait_for_write())
            await asyncio.sleep(0)
            actions.detach(session_id)
            turn.cancel()
            await asyncio.gather(turn, return_exceptions=True)
            await actions.close()
            actions.attach(session_id, events.append)
            assert [event.status for event in events] == ["running", "succeeded"]
            # Even the same call reaching SQLite twice cannot produce two entries.
            ok, _ = await tool.invoke(arguments)
            assert ok
            summary = host.tools["demo__get_account_summary"]
            ok, value = await summary.invoke({"account_id": 102})
            assert ok and json.loads(value)["account"]["entry_count"] == 1
            assert json.loads(value)["account"]["total_syp"] == 500
        finally:
            await actions.close()
            await host.close()

    asyncio.run(run())


def test_discovers_local_mcp_sse_tools(tmp_path):
    import uvicorn
    from mcp.server.fastmcp import FastMCP

    async def run():
        connector = FastMCP("sse_fixture")

        @connector.tool()
        def ping(value: str) -> str:
            return value

        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
            server = uvicorn.Server(uvicorn.Config(connector.sse_app(), log_level="error"))
            serve = asyncio.create_task(server.serve(sockets=[listener]))
            config = tmp_path / "mcp.json"
            config.write_text(json.dumps([{"name": "fixture", "transport": "sse",
                                          "url": f"http://127.0.0.1:{port}/sse"}]), encoding="utf-8")
            host = MCPHost(config)
            try:
                async with asyncio.timeout(5):
                    while not server.started:
                        await asyncio.sleep(0.01)
                await host.start()
                ok, result = await host.tools["fixture__ping"].invoke({"value": "أهلين"})
                assert ok and "أهلين" in result
            finally:
                await host.close()
                server.should_exit = True
                await serve

    asyncio.run(run())
