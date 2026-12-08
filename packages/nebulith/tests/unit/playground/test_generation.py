import asyncio
import itertools
from pathlib import Path
from typing import Any

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from nebulith.playground import Playground
from nebulith.playground.generation import Models, encode, handle
from nebulith.protocol import (
    ChatMessage,
    ChunkType,
    FinishReason,
    GenerationChunk,
    GenerationRequest,
    GenerationSettings,
)
from nebulith.spec import TrainingJob, parse_spec, with_changes

TINY_LLAMA = {
    "model_type": "llama",
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "vocab_size": 512,
    "max_position_embeddings": 128,
    "tie_word_embeddings": True,
}
GREEDY = GenerationSettings(temperature=0, max_new_tokens=6)


@pytest.fixture(scope="module")
def weights(tmp_path_factory: pytest.TempPathFactory, offline_tokenizer: Path) -> dict[str, Path]:
    torch.manual_seed(0)
    root = tmp_path_factory.mktemp("playground")
    config = AutoConfig.for_model(**TINY_LLAMA)
    base = AutoModelForCausalLM.from_config(config)
    base.save_pretrained(root / "base")
    AutoTokenizer.from_pretrained(offline_tokenizer).save_pretrained(root / "base")
    adapted = get_peft_model(base, LoraConfig(r=2, target_modules=["q_proj", "v_proj"]))
    with torch.no_grad():
        for name, parameter in adapted.named_parameters():
            if "lora_B" in name:
                parameter.normal_(std=2.0)
    adapted.save_pretrained(str(root / "adapter"))
    return {"base": root / "base", "adapter": root / "adapter"}


@pytest.fixture
def job(weights: dict[str, Path]) -> TrainingJob:
    return parse_spec(
        {
            "apiVersion": "nebulith/v1",
            "kind": "TrainingJob",
            "metadata": {"name": "playground"},
            "model": {"source": "local", "path": str(weights["base"]), "dtype": "float32"},
            "data": {"schema": "chat", "train": [{"path": "/data.jsonl", "format": "jsonl"}]},
        }
    )


def _request(
    content: str = "hello world", settings: GenerationSettings = GREEDY
) -> GenerationRequest:
    return GenerationRequest(
        messages=[ChatMessage(role="user", content=content)], settings=settings
    )


def _run(
    models: Models,
    job: TrainingJob,
    request: GenerationRequest,
    weights: Path | None = None,
    *,
    adapter: bool = False,
    stopped: Any = lambda: False,
) -> list[GenerationChunk]:
    chunks: list[GenerationChunk] = []
    payload = {
        "spec": job.model_dump(mode="json", by_alias=True),
        "weights": str(weights) if weights else None,
        "adapter": adapter,
        "request": request.model_dump(mode="json"),
    }
    handle(models, payload, chunks.append, stopped)
    return chunks


def _text(chunks: list[GenerationChunk]) -> str:
    return "".join(chunk.text for chunk in chunks if chunk.type is ChunkType.TEXT)


def test_generation_streams_loading_start_text_and_done(job: TrainingJob) -> None:
    chunks = _run(Models(), job, _request())

    done = chunks[-1]
    assert [chunk.type for chunk in chunks[:2]] == [ChunkType.LOADING, ChunkType.STARTED]
    assert done.type is ChunkType.DONE, chunks
    assert chunks[1].prompt_tokens
    assert done.completion_tokens == GREEDY.max_new_tokens
    assert done.finish_reason is FinishReason.LENGTH


def test_adapters_share_the_base_model_and_can_be_switched_off(
    job: TrainingJob, weights: dict[str, Path]
) -> None:
    models = Models()
    before = _text(_run(models, job, _request()))

    adapted = _text(_run(models, job, _request(), weights["adapter"], adapter=True))
    after = _text(_run(models, job, _request()))
    entry, name = models.get(job, str(weights["adapter"]), adapter=True)

    assert adapted != before
    assert after == before
    assert entry.adapters == {str(weights["adapter"]): name}


def test_full_checkpoints_load_as_their_own_model(
    job: TrainingJob, weights: dict[str, Path]
) -> None:
    models = Models(capacity=1)

    base = _text(_run(models, job, _request()))
    full = _text(_run(models, job, _request(), weights["base"]))

    assert full == base


def test_a_stopped_request_ends_early_as_cancelled(job: TrainingJob) -> None:
    calls = itertools.count()
    settings = GenerationSettings(temperature=0, max_new_tokens=50)

    chunks = _run(Models(), job, _request(settings=settings), stopped=lambda: next(calls) >= 3)

    assert chunks[-1].finish_reason is FinishReason.CANCELLED
    assert (chunks[-1].completion_tokens or 0) < settings.max_new_tokens


def test_load_failures_are_reported_as_errors(job: TrainingJob, tmp_path: Path) -> None:
    chunks = _run(Models(), job, _request(), tmp_path / "absent")

    assert chunks[-1].type is ChunkType.ERROR
    assert chunks[-1].message


def test_the_chat_template_can_be_turned_off(weights: dict[str, Path]) -> None:
    tokenizer = AutoTokenizer.from_pretrained(weights["base"])
    templated = GenerationSettings(system_prompt="be brief")
    plain = GenerationSettings(system_prompt="be brief", chat_template=False)

    with_template = tokenizer.decode(
        encode(tokenizer, _request(settings=templated))["input_ids"][0]
    )
    without = tokenizer.decode(encode(tokenizer, _request(settings=plain))["input_ids"][0])

    assert "assistant" in with_template
    assert "assistant" not in without
    assert without == tokenizer.decode(tokenizer("be brief hello world")["input_ids"])


def test_the_worker_process_streams_and_queues_requests(job: TrainingJob) -> None:
    playground = Playground()

    async def collect() -> list[list[GenerationChunk]]:
        async def one(content: str) -> list[GenerationChunk]:
            spec = job.model_dump(mode="json", by_alias=True)
            stream = playground.generate(spec, None, adapter=False, request=_request(content))
            return [chunk async for chunk in stream]

        return list(await asyncio.gather(one("hello"), one("world")))

    try:
        first, second = asyncio.run(collect())
    finally:
        playground.close()

    assert first[0].type is ChunkType.QUEUED
    assert {first[0].position, second[0].position} == {0, 1}
    assert first[-1].type is second[-1].type is ChunkType.DONE
    assert not playground.loaded


def test_speech_models_are_not_loaded_for_chat(job: TrainingJob) -> None:
    speech = with_changes(job, {"model.architecture": "speech"})

    chunks = _run(Models(), speech, _request())

    assert chunks[-1].type is ChunkType.ERROR
    assert "transcribe" in (chunks[-1].message or "")
