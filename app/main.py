import asyncio
from contextlib import asynccontextmanager
import re
from urllib.parse import urlsplit
from uuid import uuid4

from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.config import ROOT, Settings
from app.runtime import Runtime
from app.ws.voice_session import VoiceSession

COOKIE = "voice_session"
VALID_ID = re.compile("[a-f0-9]{32}")
FRONTEND = ROOT / "frontend"


def create_app(settings: Settings | None = None, runtime_factory=Runtime):
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app):
        runtime = runtime_factory(settings)
        app.state.runtime = runtime
        startup = asyncio.create_task(runtime.start())
        try:
            yield
        finally:
            if not startup.done():
                startup.cancel()
            await asyncio.gather(startup, return_exceptions=True)
            await runtime.close()

    app = FastAPI(title="Syrian Arabic Voice-to-Action", lifespan=lifespan,
                  docs_url=None, redoc_url=None, openapi_url=None)
    origin = urlsplit(settings.allowed_origin)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=[origin.hostname or "127.0.0.1"])
    app.mount("/static", StaticFiles(directory=FRONTEND, check_dir=False), name="static")

    @app.get("/")
    async def index(request: Request):
        response = FileResponse(FRONTEND / "index.html", headers={
            "Cache-Control": "no-store",
            "Content-Security-Policy": (
                "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; "
                f"connect-src 'self' {settings.allowed_origin.replace('http', 'ws', 1)}"
            ),
            "Permissions-Policy": "microphone=(self)",
        })
        if not VALID_ID.fullmatch(request.cookies.get(COOKIE, "")):
            response.set_cookie(COOKIE, uuid4().hex, httponly=True, samesite="strict",
                                secure=origin.scheme == "https", max_age=86400)
        return response

    @app.get("/healthz")
    async def health():
        return {"ok": True}

    @app.get("/readyz")
    async def ready(request: Request):
        health = request.app.state.runtime.health()
        return JSONResponse(health, status_code=200 if health["ready"] else 503)

    @app.websocket("/v1/voice/live")
    async def voice(websocket: WebSocket):
        runtime = websocket.app.state.runtime
        session_id = websocket.cookies.get(COOKIE, "")
        if websocket.headers.get("origin") != settings.allowed_origin or not VALID_ID.fullmatch(session_id):
            await websocket.close(code=1008)
            return
        if runtime.active or not runtime.health()["ready"]:
            await websocket.accept()
            await websocket.close(code=1013, reason="Voice gateway is busy or not ready")
            return
        runtime.active = True
        try:
            await VoiceSession(websocket, runtime, session_id).run()
        finally:
            runtime.active = False

    return app


app = create_app()
