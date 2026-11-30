"""Request and response shapes for the OpenAI-compatible endpoints.

Unknown fields are ignored rather than rejected: Home Assistant's OpenAI TTS
component sends `instructions`, and other clients add their own extras. A 422
for a field we simply do not need would be a worse outcome than dropping it.
"""

from __future__ import annotations

import unicodedata
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

SPEED_MIN = 0.25
SPEED_MAX = 4.0

# Categories that carry nothing an engine can voice: zero-width spaces and the
# BOM (Cf), combining marks (M*), whitespace (Z*), and control characters (Cc).
# `str.strip()` leaves the first two families in place, so `input` of a lone
# zero-width space would reach the engine as "text".
_SILENT_CATEGORIES = frozenset(
    {"Cf", "Cc", "Mc", "Me", "Mn", "Zs", "Zl", "Zp"},
)


def has_speech(text: str) -> bool:
    """True when at least one character is not invisible."""
    return any(unicodedata.category(char) not in _SILENT_CATEGORIES for char in text)


class SpeechRequest(BaseModel):
    """Body of `POST /v1/audio/speech`."""

    model_config = ConfigDict(extra="ignore", protected_namespaces=())

    input: str
    model: str | None = None
    voice: str | None = None
    response_format: str | None = None
    speed: float = 1.0
    # Accepted and ignored: it steers delivery on OpenAI's own models, and we
    # have no equivalent knob. Rejecting it would break Home Assistant.
    instructions: str | None = None
    # Not part of the OpenAI schema. Present so a caller can reproduce a clip
    # exactly, which is how output is checked against the eval harness.
    seed: int | None = Field(default=None, ge=0, le=2**63 - 1)
    # Also non-standard. Unset follows VOX_STREAM; the override exists for
    # parity checks and for clients that would rather have a Content-Length.
    stream: bool | None = None

    @field_validator("speed")
    @classmethod
    def _clamp_speed(cls, value: float) -> float:
        # `min`/`max` on a NaN return the NaN, which reaches the engine as a
        # garbage duration. Infinities clamp to the ends like any other out of
        # range value.
        if value != value:
            raise ValueError("speed must be a number")
        return min(max(value, SPEED_MIN), SPEED_MAX)


class ModelInfo(BaseModel):
    """One catalog entry, shaped like OpenAI's model object plus `voices`."""

    model_config = ConfigDict(protected_namespaces=())

    id: str
    object: str = "model"
    owned_by: str = "vox"
    display_name: str = ""
    backend: str = ""
    voices: list[str] = Field(default_factory=list)
    default_voice: str = ""
    # Servable now, which for every bundle sharing this server's engine means
    # after a checkpoint swap rather than a restart. `active` is the one loaded
    # at this instant; a bundle needing a different engine reports both false.
    loaded: bool = False
    active: bool = False


class ModelList(BaseModel):
    object: str = "list"
    data: list[ModelInfo] = Field(default_factory=list)


class WorkerHealth(BaseModel):
    """One synthesis worker: which card, which bundle, how it is doing."""

    index: int
    device: str
    # The CUDA_VISIBLE_DEVICES entry the worker runs on (an index or a UUID);
    # null for a CPU worker. `device` is the engine's view, always `cuda:0`.
    gpu: str | None = None
    pinned: bool = False
    state: str
    model: str
    committed_model: str
    detail: str | None = None
    last_synthesis_s: float | None = None
    # Time to the first fragment of the last streamed request. Read against
    # last_synthesis_s, this is what streaming bought. It includes a checkpoint
    # swap when the request triggered one, because that is what the caller
    # waited for; last_retarget_s is how much of it the swap was.
    last_first_chunk_s: float | None = None
    last_retarget_s: float | None = None


class HealthResponse(BaseModel):
    # `ready` when any worker is serving: one worker on one card answers for the
    # whole server, and the entries below say what every worker is doing.
    status: str
    workers: list[WorkerHealth] = Field(default_factory=list)


class RetargetResponse(BaseModel):
    """The result of pre-warming a bundle via `/v1/models/{id}/load`."""

    model_config = ConfigDict(protected_namespaces=())

    model: str
    retargeted: bool
    took_s: float | None = None
    # Which worker took it, so a caller can see a bundle pinned to one card.
    worker: int = 0


class InputTooLong(ValueError):
    def __init__(self, length: int, limit: int) -> None:
        super().__init__(f"input is {length} characters, over the {limit} character limit")
        self.length = length
        self.limit = limit


def validate_input(text: str, max_chars: int) -> str:
    """Reject empty and oversized input before any GPU time is spent."""
    stripped = text.strip()
    if not has_speech(stripped):
        raise ValueError("input must not be empty")
    if len(text) > max_chars:
        raise InputTooLong(len(text), max_chars)
    return stripped


def error_body(
    message: str,
    *,
    type_: str = "invalid_request_error",
    param: str | None = None,
    code: str | None = None,
) -> dict[str, Any]:
    """OpenAI's error envelope, which clients parse for the message."""
    return {"error": {"message": message, "type": type_, "param": param, "code": code}}
