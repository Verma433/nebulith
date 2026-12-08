import contextlib
import gc
import queue
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from multiprocessing.queues import Queue
from multiprocessing.sharedctypes import Synchronized
from typing import Any, cast, override

import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoModelForMultimodalLM,
    AutoModelForSeq2SeqLM,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    StoppingCriteria,
    TextIteratorStreamer,
)

from nebulith.data.tokenizer import load_tokenizer, model_source
from nebulith.data.weights import quantization_config, torch_dtype
from nebulith.protocol import ChunkType, FinishReason, GenerationChunk, GenerationRequest
from nebulith.spec import TrainingJob
from nebulith.spec.model import DType, ModelArchitecture

MAX_LOADED_MODELS = 2
IDLE_UNLOAD_SECONDS = 600.0

Emit = Callable[[GenerationChunk], None]


class PlaygroundModelError(ValueError):
    pass


@dataclass
class Loaded:
    model: PreTrainedModel | PeftModel
    tokenizer: PreTrainedTokenizerBase
    adapters: dict[str, str] = field(default_factory=dict[str, str])


class Models:
    def __init__(self, capacity: int = MAX_LOADED_MODELS) -> None:
        self._capacity = capacity
        self._entries: OrderedDict[str, Loaded] = OrderedDict()

    def get(
        self, job: TrainingJob, weights: str | None, *, adapter: bool
    ) -> tuple[Loaded, str | None]:
        if weights is not None and not adapter:
            return self._entry(f"full:{weights}", lambda: _load(job, weights)), None
        entry = self._entry(f"base:{_base_key(job)}", lambda: _load(job, None))
        if weights is None:
            return entry, None
        name = entry.adapters.get(weights)
        if name is None:
            name = f"checkpoint_{len(entry.adapters)}"
            if isinstance(entry.model, PeftModel):
                entry.model.load_adapter(weights, adapter_name=name)
            else:
                entry.model = PeftModel.from_pretrained(entry.model, weights, adapter_name=name)
            entry.model.eval()
            entry.adapters[weights] = name
        return entry, name

    def clear(self) -> None:
        self._entries.clear()
        _free_memory()

    def _entry(self, key: str, load: Callable[[], Loaded]) -> Loaded:
        if key in self._entries:
            self._entries.move_to_end(key)
            return self._entries[key]
        while len(self._entries) >= self._capacity:
            self._entries.popitem(last=False)
            _free_memory()
        self._entries[key] = entry = load()
        return entry


def serve(requests: "Queue[Any]", responses: "Queue[Any]", cancelled: "Synchronized[int]") -> None:
    models = Models()
    while True:
        try:
            message = requests.get(timeout=IDLE_UNLOAD_SECONDS)
        except queue.Empty:
            models.clear()
            continue
        if message is None:
            return
        request_id, payload = message

        def emit(chunk: GenerationChunk, request_id: int = request_id) -> None:
            responses.put((request_id, chunk.model_dump(mode="json")))

        def stopped(request_id: int = request_id) -> bool:
            return cancelled.value == request_id

        handle(models, payload, emit, stopped)


def handle(
    models: Models, payload: dict[str, Any], emit: Emit, stopped: Callable[[], bool]
) -> None:
    if stopped():
        emit(GenerationChunk(type=ChunkType.DONE, finish_reason=FinishReason.CANCELLED))
        return
    emit(GenerationChunk(type=ChunkType.LOADING))
    started = time.perf_counter()
    try:
        job = TrainingJob.model_validate(payload["spec"])
        request = GenerationRequest.model_validate(payload["request"])
        entry, adapter = models.get(job, payload["weights"], adapter=payload["adapter"])
        generate(entry, adapter, request, emit, stopped, load_seconds=time.perf_counter() - started)
    except torch.OutOfMemoryError:
        models.clear()
        emit(
            GenerationChunk(
                type=ChunkType.ERROR,
                message="Out of GPU memory. Close other columns, lower max tokens, or pause "
                "training on this target.",
            )
        )
    except Exception as error:
        emit(GenerationChunk(type=ChunkType.ERROR, message=f"{type(error).__name__}: {error}"))


def generate(
    entry: Loaded,
    adapter: str | None,
    request: GenerationRequest,
    emit: Emit,
    stopped: Callable[[], bool],
    *,
    load_seconds: float,
) -> None:
    settings = request.settings
    tokenizer, model = entry.tokenizer, entry.model
    inputs = encode(tokenizer, request).to(model.device)
    prompt_tokens = int(inputs["input_ids"].shape[-1])
    emit(
        GenerationChunk(
            type=ChunkType.STARTED, prompt_tokens=prompt_tokens, load_seconds=load_seconds
        )
    )

    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    sampling = settings.temperature > 0
    options: dict[str, Any] = {
        **inputs,
        "max_new_tokens": settings.max_new_tokens,
        "do_sample": sampling,
        "temperature": settings.temperature if sampling else None,
        "top_p": settings.top_p if sampling else None,
        "top_k": settings.top_k if sampling else None,
        "repetition_penalty": settings.repetition_penalty,
        "streamer": streamer,
        "stopping_criteria": [_Stopped(stopped)],
        "pad_token_id": tokenizer.pad_token_id,
    }
    if settings.seed is not None:
        torch.manual_seed(settings.seed)
    outcome: dict[str, Any] = {}

    def work() -> None:
        try:
            with _active(model, adapter):
                outcome["output"] = cast("Any", model).generate(**options)
        except Exception as error:
            outcome["error"] = error
            streamer.end()

    begun = time.perf_counter()
    worker = threading.Thread(target=work, name="generate", daemon=True)
    worker.start()
    for text in streamer:
        if text:
            emit(GenerationChunk(type=ChunkType.TEXT, text=text))
    worker.join()
    if "error" in outcome:
        raise outcome["error"]
    encoder_decoder = bool(getattr(model.config, "is_encoder_decoder", False))
    completion = int(outcome["output"].shape[-1]) - (1 if encoder_decoder else prompt_tokens)
    if stopped():
        reason = FinishReason.CANCELLED
    elif completion >= settings.max_new_tokens:
        reason = FinishReason.LENGTH
    else:
        reason = FinishReason.STOP
    emit(
        GenerationChunk(
            type=ChunkType.DONE,
            completion_tokens=completion,
            seconds=time.perf_counter() - begun,
            finish_reason=reason,
        )
    )


def encode(tokenizer: PreTrainedTokenizerBase, request: GenerationRequest) -> Any:
    settings = request.settings
    messages = (
        [{"role": "system", "content": settings.system_prompt}] if settings.system_prompt else []
    )
    messages += [message.model_dump() for message in request.messages]
    if settings.chat_template and tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
    return tokenizer("\n\n".join(message["content"] for message in messages), return_tensors="pt")


class _Stopped(StoppingCriteria):
    def __init__(self, stopped: Callable[[], bool]) -> None:
        self._stopped = stopped

    @override
    def __call__(
        self, input_ids: torch.LongTensor, scores: tuple[torch.Tensor] | None, **kwargs: Any
    ) -> torch.BoolTensor:
        done = torch.full((input_ids.shape[0],), self._stopped(), device=input_ids.device)
        return cast("torch.BoolTensor", done)


@contextlib.contextmanager
def _active(model: PreTrainedModel | PeftModel, adapter: str | None) -> Iterator[None]:
    if not isinstance(model, PeftModel):
        yield
    elif adapter is None:
        with model.disable_adapter():
            yield
    else:
        model.set_adapter(adapter)
        yield


def _load(job: TrainingJob, checkpoint: str | None) -> Loaded:
    spec = job.model
    if checkpoint is not None:
        source, kwargs = checkpoint, {"trust_remote_code": spec.trust_remote_code}
    elif (resolved := model_source(spec)) is not None:
        source, kwargs = resolved
    else:
        raise PlaygroundModelError("a model built from a config has no base weights")
    device: int | str = 0 if torch.cuda.is_available() else "cpu"
    dtype = DType.FLOAT32 if device == "cpu" and spec.dtype is DType.FLOAT16 else spec.dtype
    arguments: dict[str, Any] = kwargs | {
        "dtype": torch_dtype(dtype),
        "attn_implementation": spec.attn_implementation.value,
        "device_map": {"": device},
        "use_kernels": spec.hub_kernels,
    }
    if spec.quantization.enabled and checkpoint is None and device != "cpu":
        arguments["quantization_config"] = quantization_config(spec.quantization)
    if spec.architecture is ModelArchitecture.SPEECH:
        raise PlaygroundModelError(
            "speech models transcribe recordings; the playground chats in text"
        )
    model_class: Any = {
        ModelArchitecture.SEQ2SEQ: AutoModelForSeq2SeqLM,
        ModelArchitecture.VISION: AutoModelForImageTextToText,
        ModelArchitecture.MULTIMODAL: AutoModelForMultimodalLM,
    }.get(spec.architecture, AutoModelForCausalLM)
    model = model_class.from_pretrained(source, **arguments)
    model.eval()
    tokenizer = load_tokenizer(spec, job.tokenizer)
    text_config = model.config.get_text_config()
    if getattr(text_config, "pad_token_id", None) is None:
        text_config.pad_token_id = tokenizer.pad_token_id
    return Loaded(model, tokenizer)


def _base_key(job: TrainingJob) -> str:
    return job.model.model_dump_json() + job.tokenizer.model_dump_json()


def _free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
