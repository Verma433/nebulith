import asyncio
import json
import secrets
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal, cast, override

import torch
from fastapi import Depends, FastAPI, Header, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    StoppingCriteria,
    TextIteratorStreamer,
)

DEFAULT_MAX_TOKENS = 256
MAX_TOKENS = 8192
ADAPTER_CONFIG = "adapter_config.json"


class ModelLoadError(ValueError):
    pass


class ContentPart(BaseModel):
    model_config = ConfigDict(extra="ignore")
    type: str = "text"
    text: str = ""


class Message(BaseModel):
    model_config = ConfigDict(extra="ignore")
    role: Literal["system", "user", "assistant", "developer", "tool"]
    content: str | list[ContentPart] | None = None

    @property
    def text(self) -> str:
        if isinstance(self.content, list):
            return "".join(part.text for part in self.content if part.type == "text")
        return self.content or ""


class Sampling(BaseModel):
    model_config = ConfigDict(extra="ignore")
    model: str | None = None
    max_tokens: int | None = Field(default=None, ge=1, le=MAX_TOKENS)
    max_completion_tokens: int | None = Field(default=None, ge=1, le=MAX_TOKENS)
    temperature: float = Field(default=1.0, ge=0, le=2)
    top_p: float = Field(default=1.0, gt=0, le=1)
    stop: str | list[str] | None = None
    seed: int | None = None
    stream: bool = False
    n: Literal[1] = 1

    @property
    def limit(self) -> int:
        return self.max_completion_tokens or self.max_tokens or DEFAULT_MAX_TOKENS

    @property
    def stops(self) -> list[str]:
        if self.stop is None:
            return []
        return [self.stop] if isinstance(self.stop, str) else [text for text in self.stop if text]


class ChatRequest(Sampling):
    messages: list[Message] = Field(min_length=1)


class CompletionRequest(Sampling):
    prompt: str


@dataclass
class Generated:
    text: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: Literal["stop", "length"]


@dataclass
class ServedModel:
    """A model folder loaded once and answered one request at a time."""

    name: str
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    created: int = field(default_factory=lambda: int(time.time()))
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def encoder_decoder(self) -> bool:
        return bool(getattr(self.model.config, "is_encoder_decoder", False))

    def chat_prompt(self, messages: list[Message]) -> str:
        turns = [
            {
                "role": "system" if message.role == "developer" else message.role,
                "content": message.text,
            }
            for message in messages
        ]
        if self.tokenizer.chat_template:
            rendered = self.tokenizer.apply_chat_template(
                turns, tokenize=False, add_generation_prompt=True
            )
            return str(rendered)
        return "\n\n".join(turn["content"] for turn in turns)

    def stream(
        self, prompt: str, sampling: Sampling
    ) -> tuple[Iterator[str], Callable[[], Generated]]:
        """Text pieces as they are produced, and the final result once they are exhausted."""
        chat = bool(self.tokenizer.chat_template)
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=not chat)
        inputs = inputs.to(self.model.device)
        prompt_tokens = int(inputs["input_ids"].shape[-1])
        streamer = TextIteratorStreamer(
            cast(Any, self.tokenizer), skip_prompt=True, skip_special_tokens=True
        )
        stops = sampling.stops
        sampled = sampling.temperature > 0
        options: dict[str, Any] = {
            **inputs,
            "max_new_tokens": sampling.limit,
            "do_sample": sampled,
            "temperature": sampling.temperature if sampled else None,
            "top_p": sampling.top_p if sampled else None,
            "streamer": streamer,
            "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
        }
        if stops:
            options["stopping_criteria"] = [_StopOnText(self.tokenizer, stops, prompt_tokens)]
        outcome: dict[str, Any] = {}

        def work() -> None:
            with self.lock:
                if sampling.seed is not None:
                    torch.manual_seed(sampling.seed)
                try:
                    with torch.inference_mode():
                        outcome["output"] = cast(Any, self.model).generate(**options)
                except Exception as error:
                    outcome["error"] = error
                    streamer.end()

        worker = threading.Thread(target=work, name="openai-generate", daemon=True)
        worker.start()
        produced: list[str] = []

        def pieces() -> Iterator[str]:
            emitted = 0
            for piece in streamer:
                produced.append(piece)
                text = _until_stop("".join(produced), stops)
                if len(text) > emitted:
                    yield text[emitted:]
                    emitted = len(text)

        def result() -> Generated:
            worker.join()
            if "error" in outcome:
                raise outcome["error"]
            length = int(outcome["output"].shape[-1])
            completion = length - (1 if self.encoder_decoder else prompt_tokens)
            full = "".join(produced)
            text = _until_stop(full, stops)
            stopped = text != full or completion < sampling.limit
            return Generated(text, prompt_tokens, completion, "stop" if stopped else "length")

        return pieces(), result


def load_served_model(
    path: Path, *, name: str | None = None, device: str | None = None
) -> ServedModel:
    """Loads a merged model folder, or an adapter folder on top of its base model."""
    if not (path / "config.json").is_file() and not (path / ADAPTER_CONFIG).is_file():
        raise ModelLoadError(f"{path} has neither config.json nor {ADAPTER_CONFIG}")
    target = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if target != "cpu" else torch.float32
    tokenizer_source = str(path)
    if (path / ADAPTER_CONFIG).is_file():
        from peft import (  # noqa: PLC0415
            AutoPeftModelForCausalLM,
            AutoPeftModelForSeq2SeqLM,
            PeftConfig,
        )

        adapter = PeftConfig.from_pretrained(str(path))
        seq2seq = str(adapter.task_type) in {"SEQ_2_SEQ_LM", "TaskType.SEQ_2_SEQ_LM"}
        loader: Any = AutoPeftModelForSeq2SeqLM if seq2seq else AutoPeftModelForCausalLM
        model = loader.from_pretrained(str(path), dtype=dtype).merge_and_unload()
        if not any(path.glob("tokenizer*")):
            tokenizer_source = str(adapter.base_model_name_or_path)
    else:
        config = AutoConfig.from_pretrained(path)
        loader = AutoModelForSeq2SeqLM if config.is_encoder_decoder else AutoModelForCausalLM
        model = loader.from_pretrained(path, dtype=dtype)
    model = model.to(target)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
    return ServedModel(name or path.name, cast(PreTrainedModel, model), tokenizer)


def create_openai_app(served: ServedModel, *, api_key: str | None = None) -> FastAPI:
    """/v1/models, /v1/chat/completions and /v1/completions, streaming or not (ADR-0023)."""
    app = FastAPI(title="Nebulith model server", docs_url=None, redoc_url=None, openapi_url=None)

    def authorize(authorization: Annotated[str | None, Header()] = None) -> None:
        if api_key is None:
            return
        expected = f"Bearer {api_key}"
        if authorization is None or not secrets.compare_digest(authorization, expected):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid API key")

    guarded = [Depends(authorize)]

    @app.get("/v1/models", dependencies=guarded)
    async def models() -> dict[str, Any]:
        entry = {
            "id": served.name,
            "object": "model",
            "created": served.created,
            "owned_by": "nebulith",
        }
        return {"object": "list", "data": [entry]}

    @app.post("/v1/chat/completions", dependencies=guarded, response_model=None)
    async def chat(request: ChatRequest) -> dict[str, Any] | StreamingResponse:
        prompt = served.chat_prompt(request.messages)
        return await _respond(served, prompt, request, chat=True)

    @app.post("/v1/completions", dependencies=guarded, response_model=None)
    async def completions(request: CompletionRequest) -> dict[str, Any] | StreamingResponse:
        return await _respond(served, request.prompt, request, chat=False)

    return app


async def _respond(
    served: ServedModel, prompt: str, sampling: Sampling, *, chat: bool
) -> dict[str, Any] | StreamingResponse:
    identifier = f"{'chatcmpl' if chat else 'cmpl'}-{uuid.uuid4().hex}"
    created = int(time.time())
    kind = "chat.completion" if chat else "text_completion"
    pieces, result = await asyncio.to_thread(served.stream, prompt, sampling)
    if not sampling.stream:
        await asyncio.to_thread(lambda: list(pieces))
        generated = await asyncio.to_thread(result)
        choice: dict[str, Any] = {"index": 0, "finish_reason": generated.finish_reason}
        if chat:
            choice["message"] = {"role": "assistant", "content": generated.text}
        else:
            choice |= {"text": generated.text, "logprobs": None}
        return {
            "id": identifier,
            "object": kind,
            "created": created,
            "model": served.name,
            "choices": [choice],
            "usage": _usage(generated),
        }

    async def events() -> AsyncIterator[str]:
        chunk_kind = "chat.completion.chunk" if chat else "text_completion"

        def chunk(delta: dict[str, Any] | str, finish: str | None = None) -> str:
            body: dict[str, Any] = {"index": 0, "finish_reason": finish}
            body |= {"delta": delta} if chat else {"text": delta, "logprobs": None}
            payload = {
                "id": identifier,
                "object": chunk_kind,
                "created": created,
                "model": served.name,
                "choices": [body],
            }
            return f"data: {json.dumps(payload)}\n\n"

        if chat:
            yield chunk({"role": "assistant", "content": ""})
        iterator = iter(pieces)
        while (piece := await asyncio.to_thread(next, iterator, None)) is not None:
            yield chunk({"content": piece} if chat else piece)
        generated = await asyncio.to_thread(result)
        yield chunk({} if chat else "", generated.finish_reason)
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


def _usage(generated: Generated) -> dict[str, int]:
    return {
        "prompt_tokens": generated.prompt_tokens,
        "completion_tokens": generated.completion_tokens,
        "total_tokens": generated.prompt_tokens + generated.completion_tokens,
    }


def _until_stop(text: str, stops: list[str]) -> str:
    cut = min((text.find(stop) for stop in stops if stop in text), default=-1)
    return text if cut < 0 else text[:cut]


class _StopOnText(StoppingCriteria):
    def __init__(self, tokenizer: PreTrainedTokenizerBase, stops: list[str], prompt: int) -> None:
        self._tokenizer = tokenizer
        self._stops = stops
        self._prompt = prompt

    @override
    def __call__(
        self, input_ids: torch.LongTensor, scores: tuple[torch.Tensor] | None, **kwargs: Any
    ) -> torch.BoolTensor:
        new = input_ids[0, self._prompt :] if input_ids.shape[-1] > self._prompt else input_ids[0]
        text = self._tokenizer.decode(new, skip_special_tokens=True)
        done = any(stop in text for stop in self._stops)
        return cast("torch.BoolTensor", torch.full((input_ids.shape[0],), done, dtype=torch.bool))
