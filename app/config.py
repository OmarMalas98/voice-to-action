from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    assets: Path = ROOT / "assets"
    mcp_config: Path = ROOT / "mcp_config.json"
    redis_url: str = "redis://redis:6379/0"
    allowed_origin: str = "http://127.0.0.1:8000"
    ollama_url: str = "http://ollama:11434"
    ollama_model: str = "jais-3-syrian:q4_k_m"
    ollama_num_gpu: int = Field(20, ge=4, le=20)
    ollama_num_ctx: Literal[2048] = 2048
    stt_model: Literal["jais", "small", "medium", "base"] = "small"
    stt_tashkeel: bool = False
    tts_device: Literal["cpu"] = "cpu"
    tts_worker_python: Path | None = None

    @field_validator("ollama_num_ctx", mode="before")
    @classmethod
    def context_length(cls, value):
        return int(value)

    @field_validator("ollama_url")
    @classmethod
    def local_ollama(cls, value: str) -> str:
        url = urlsplit(value)
        if url.scheme != "http" or url.hostname not in {"ollama", "localhost", "127.0.0.1", "::1"}:
            raise ValueError("Ollama must use the local service or loopback")
        if url.path not in {"", "/"} or url.username or url.query or url.fragment:
            raise ValueError("OLLAMA_URL must be an HTTP origin")
        return value.rstrip("/")

    @field_validator("redis_url")
    @classmethod
    def local_redis(cls, value: str) -> str:
        url = urlsplit(value)
        if url.scheme != "redis" or url.hostname not in {"redis", "localhost", "127.0.0.1", "::1"}:
            raise ValueError("Redis must use the local service or loopback")
        return value


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=6000)
