import struct
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter

Codec = Literal["pcm_s16le", "opus"]
Status = Literal["Listening", "Thinking", "Executing Tool", "Speaking"]
HEADER = struct.Struct("<II")
MAX_UPLINK = HEADER.size + 1275


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Hello(Message):
    type: Literal["hello"] = "hello"
    version: Literal[1] = 1
    codec: Codec = "pcm_s16le"


class Credit(Message):
    type: Literal["credit"] = "credit"
    turn_id: int = Field(ge=1, le=0xFFFFFFFF)
    frames: int = Field(ge=1, le=20)


class PlaybackDone(Message):
    type: Literal["playback_done"] = "playback_done"
    turn_id: int = Field(ge=1, le=0xFFFFFFFF)


class InterruptAck(Message):
    type: Literal["interrupt_ack"] = "interrupt_ack"
    turn_id: int = Field(ge=1, le=0xFFFFFFFF)


class TextInput(Message):
    type: Literal["text"] = "text"
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


ClientMessage = TypeAdapter(Annotated[Hello | Credit | PlaybackDone | InterruptAck | TextInput,
                                      Field(discriminator="type")])


class Ready(Message):
    type: Literal["ready"] = "ready"
    version: Literal[1] = 1
    codec: Codec
    voice: str
    stt: str
    history: list[dict]


class TurnEvent(Message):
    turn_id: int


class StatusEvent(TurnEvent):
    type: Literal["status"] = "status"
    status: Status


class SpeechEvent(TurnEvent):
    type: Literal["speech"] = "speech"
    active: bool


class ControlEvent(TurnEvent):
    type: Literal["control"] = "control"
    event: Literal["interrupt", "audio_end"]


class TranscriptEvent(TurnEvent):
    type: Literal["transcript"] = "transcript"
    role: Literal["user", "assistant"]
    text: str
    final: bool


class ToolEvent(TurnEvent):
    type: Literal["tool"] = "tool"
    call_id: str
    name: str
    status: Literal["running", "succeeded", "failed", "unknown"]


class ErrorEvent(TurnEvent):
    type: Literal["error"] = "error"
    code: str
    message: str


def unpack_audio(data: bytes, codec: Codec) -> tuple[int, int, bytes]:
    if not HEADER.size < len(data) <= MAX_UPLINK:
        raise ValueError("invalid audio frame length")
    turn, sequence = HEADER.unpack_from(data)
    payload = data[HEADER.size:]
    if codec == "pcm_s16le" and len(payload) != 640:
        raise ValueError("expected 20 ms of mono 16 kHz PCM")
    return turn, sequence, payload
