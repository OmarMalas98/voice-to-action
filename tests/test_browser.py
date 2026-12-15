"""Local browser/audio regression. Models are deterministic; capture and playback are real."""

import asyncio
from contextlib import contextmanager
import math
import os
from pathlib import Path
import socket
import threading
import time
from types import SimpleNamespace
import wave

import numpy as np
import pytest
import uvicorn

from app.config import Settings
from app.main import create_app
from app.mcp.actions import Actions
from app.services.audio import AudioCodec
from app.services.llm import Call
from app.services.vad import VoiceActivity

pytestmark = pytest.mark.skipif(os.environ.get("RUN_BROWSER_TESTS") != "1",
                                reason="enable local headless microphone/browser QA explicitly")


class LocalTool:
    name = "demo__search_records"
    policy = SimpleNamespace(read_only=True)

    def definition(self):
        return {"function": {"name": self.name}}

    def arguments(self, args, call_id):
        return args

    async def invoke(self, args):
        return True, "مكتبة القلعة"


class LocalModel:
    routing = "native"

    async def route(self, history, user, scratch, tools, first_token):
        first_token()
        if not scratch and "مكتبة" in user:
            return [Call(LocalTool.name, {})]
        return []

    def bound_text(self, text, budget):
        return text

    def record_tools(self, scratch, result):
        scratch.extend(result)

    def messages(self, *args):
        return []

    async def answer(self, history, user, scratch):
        if "مكتبة" in user:
            yield "لقيت مكتبة القلعة بحلب."
            await asyncio.sleep(0.7)
            yield "رقم الحساب مية واثنين."
        elif user == "شو كتبت قبل؟":
            yield history[-2]["content"]
        else:
            yield "أكيد، سامعك منيح."


class LocalHistory:
    def __init__(self):
        self.items = []

    async def load(self, session):
        return self.items

    async def complete(self, session, user, assistant):
        self.items = (self.items + [{"role": "user", "content": user},
                                    {"role": "assistant", "content": assistant}])[-6:]


class FixtureRuntime:
    def __init__(self, settings):
        self.active = False
        self.count = 0
        self.vad = SimpleNamespace(detector=lambda: VoiceActivity(
            lambda frame: float(np.max(np.abs(np.frombuffer(frame, dtype="<i2").astype("f4"))) > 60)
        ))
        self.stt = SimpleNamespace(name="test fixture", transcribe=self.transcribe)
        self.tts = SimpleNamespace(label="صوت الاختبار المحلّي", cue=self.sound(0.2), synthesize=self.synthesize)
        self.history = LocalHistory()
        self.llm = LocalModel()
        self.actions = Actions({LocalTool.name: LocalTool()})
        self.diacritizer = None

    def health(self):
        return {"ready": True, "profile": {"tts": self.tts.label}}

    async def start(self):
        pass

    async def close(self):
        await self.actions.close()

    def check_memory(self):
        pass

    async def transcribe(self, audio):
        self.count += 1
        return "وين مكتبة القلعة؟" if self.count == 1 else "اسمعني هلّق."

    @staticmethod
    def sound(seconds):
        return (np.sin(np.arange(int(seconds * 24000)) / 18).astype("f4") * 0.025, 24000)

    async def synthesize(self, phrase):
        return self.sound(2 if "مكتبة" in phrase else 0.2)


@contextmanager
def gateway():
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    origin = f"http://127.0.0.1:{listener.getsockname()[1]}"
    app = create_app(Settings(allowed_origin=origin), FixtureRuntime)
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", access_log=False))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
    thread.start()
    try:
        for _ in range(200):
            if server.started:
                break
            time.sleep(0.02)
        assert server.started
        yield origin
    finally:
        server.should_exit = True
        thread.join(5)
        listener.close()


def microphone(path: Path):
    rate = 48000
    with wave.open(str(path), "wb") as file:
        file.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        for active, seconds in [(False, 0.35), (True, 0.85), (False, 1.10),
                                 (True, 0.85), (False, 4)]:
            x = np.arange(int(rate * seconds)) / rate
            carrier = np.sin(2 * math.pi * 137 * x) + 0.48 * np.sin(2 * math.pi * 251 * x)
            envelope = np.sin(2 * math.pi * 3.1 * x) ** 2
            data = carrier * envelope * 8500 if active else np.zeros_like(x)
            file.writeframes(data.astype("<i2").tobytes())


@pytest.mark.parametrize("width,height", [(1440, 900), (375, 812)])
def test_text_without_microphone(width, height):
    from playwright.sync_api import expect, sync_playwright

    with gateway() as origin, sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=os.environ.get("BROWSER_CHANNEL", "chrome"))
        try:
            page = browser.new_page(viewport={"width": width, "height": height})
            page.add_init_script("""
                window.microphoneRequests = 0;
                navigator.mediaDevices.getUserMedia = () => {
                    window.microphoneRequests++;
                    throw new Error('Microphone unavailable');
                };
                window.AudioContext = class {
                    constructor() { throw new Error('Audio context unavailable'); }
                };
            """)
            errors, requests, failed, frames = [], [], [], []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on("console", lambda message: errors.append(message.text) if message.type == "error" else None)
            page.on("request", lambda request: requests.append(request.url))
            page.on("response", lambda response: failed.append(response.status) if response.status >= 400 else None)
            page.on("websocket", lambda socket: socket.on("framereceived", lambda frame: frames.append(frame)))
            page.goto(origin)
            message = page.get_by_label("رسالتك")
            send = page.get_by_role("button", name="إرسال")
            expect(send).to_be_disabled()
            message.fill("وين مكتبة القلعة؟")
            expect(send).to_be_enabled()
            message.press("Enter")
            expect(page.get_by_text("رقم الحساب مية واثنين.", exact=False)).to_be_visible()
            expect(page.get_by_text("demo__search_records")).to_be_visible()
            expect(page.get_by_text("تمّ", exact=True)).to_be_visible()
            expect(page.get_by_text("جاهز للكتابة")).to_be_visible()
            message.fill("شو كتبت قبل؟")
            send.click()
            expect(page.locator("#transcript .assistant p").last).to_have_text("وين مكتبة القلعة؟")
            assert page.evaluate("window.microphoneRequests === 0")
            assert frames and all(isinstance(frame, str) for frame in frames)
            assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
            if directory := os.environ.get("BROWSER_SCREENSHOTS"):
                directory = Path(directory)
                directory.mkdir(parents=True, exist_ok=True)
                page.screenshot(path=directory / f"text-{width}.png", full_page=True)
            assert not errors and not failed
            assert requests and all(url.startswith(origin) for url in requests)
        finally:
            browser.close()


@pytest.mark.parametrize("width,height,codec", [(1440, 900, "pcm_s16le"), (375, 812, "pcm_s16le"),
                                               (1050, 850, "opus")])
def test_duplex_browser(width, height, codec, tmp_path):
    from playwright.sync_api import expect, sync_playwright

    if codec == "opus":
        try:
            opus = AudioCodec("opus")
        except OSError:
            pytest.skip("native libopus is optional on the browser test host")
        opus.close()
    mock_wav = tmp_path / "microphone.wav"
    microphone(mock_wav)
    with gateway() as origin, sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            channel=os.environ.get("BROWSER_CHANNEL", "chrome"),
            args=["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
                  f"--use-file-for-fake-audio-capture={mock_wav}%noloop"],
        )
        try:
            context = browser.new_context(viewport={"width": width, "height": height},
                                          permissions=["microphone"])
            page = context.new_page()
            errors, requests, failed = [], [], []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on("console", lambda message: errors.append(message.text) if message.type == "error" else None)
            page.on("request", lambda request: requests.append(request.url))
            page.on("response", lambda response: failed.append(response.status) if response.status >= 400 else None)
            page.goto(origin)
            expect(page.locator("#start")).to_be_enabled()
            if codec == "opus":
                if page.locator('#codec option[value="opus"]').is_disabled():
                    pytest.skip("browser Opus encoding and decoding are unavailable")
                page.locator("#codec").select_option("opus")
            if directory := os.environ.get("BROWSER_SCREENSHOTS"):
                directory = Path(directory)
                directory.mkdir(parents=True, exist_ok=True)
                page.screenshot(path=directory / f"voice-{width}.png", full_page=True)
            if width == 1440:
                page.get_by_label("رسالتك").fill("مرحبا من الكتابة")
                page.get_by_role("button", name="إرسال").click()
                expect(page.get_by_text("أكيد، سامعك منيح.")).to_be_visible()
                expect(page.locator("#start")).to_be_enabled()
            page.locator("#start").click()
            expect(page.get_by_text("وين مكتبة القلعة؟")).to_be_visible(timeout=8000)
            expect(page.get_by_text("لقيت مكتبة القلعة بحلب.", exact=False)).to_be_visible()
            expect(page.get_by_text("اسمعني هلّق.")).to_be_visible(timeout=6000)
            if width == 1440:
                expect(page.get_by_text("مرحبا من الكتابة")).to_be_visible()
            expect(page.get_by_text("demo__search_records")).to_be_visible()
            expect(page.get_by_text("تمّ", exact=True)).to_be_visible()
            page.wait_for_function("performance.getEntriesByName('voice-worklet-cleared').length > 0")
            elapsed = page.evaluate("""
                performance.getEntriesByName('voice-worklet-cleared')[0].startTime -
                performance.getEntriesByName('voice-interrupt-received')[0].startTime
            """)
            assert 0 <= elapsed < 150
            assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
            page.locator("#stop").click()
            expect(page.locator("#start")).to_be_enabled()
            assert not errors and not failed
            assert requests and all(url.startswith(origin) for url in requests)
        finally:
            browser.close()
