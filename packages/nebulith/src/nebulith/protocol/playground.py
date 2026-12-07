from enum import StrEnum
from typing import Literal

from pydantic import Field

from nebulith.protocol.agent import WireModel

MAX_NEW_TOKENS = 32_768


class GenerationSettings(WireModel):
    system_prompt: str | None = Field(
        default=None, description="Instruction placed before the chat."
    )
    max_new_tokens: int = Field(default=256, ge=1, le=MAX_NEW_TOKENS)
    temperature: float = Field(default=0.7, ge=0, le=5, description="0 picks the likeliest token.")
    top_p: float = Field(default=0.95, gt=0, le=1)
    top_k: int = Field(default=50, ge=0, le=10_000, description="0 turns top-k filtering off.")
    repetition_penalty: float = Field(default=1.0, ge=0.5, le=3)
    seed: int | None = Field(
        default=None, ge=0, description="Fixes sampling for repeatable output."
    )
    chat_template: bool = Field(
        default=True, description="Format the chat with the tokenizer's template when it has one."
    )


class ChatMessage(WireModel):
    role: Literal["user", "assistant"]
    content: str


class GenerationRequest(WireModel):
    checkpoint: str | None = Field(
        default=None,
        description="A checkpoint or artifact path of the run. null uses the base model.",
    )
    messages: list[ChatMessage] = Field(min_length=1)
    settings: GenerationSettings = Field(default_factory=GenerationSettings)


class ChunkType(StrEnum):
    QUEUED = "queued"
    LOADING = "loading"
    STARTED = "started"
    TEXT = "text"
    DONE = "done"
    ERROR = "error"


class FinishReason(StrEnum):
    STOP = "stop"
    LENGTH = "length"
    CANCELLED = "cancelled"


class GenerationChunk(WireModel):
    type: ChunkType
    text: str = ""
    position: int | None = None
    prompt_tokens: int | None = None
    load_seconds: float | None = None
    completion_tokens: int | None = None
    seconds: float | None = None
    finish_reason: FinishReason | None = None
    message: str | None = None

    @property
    def final(self) -> bool:
        return self.type in {ChunkType.DONE, ChunkType.ERROR}
