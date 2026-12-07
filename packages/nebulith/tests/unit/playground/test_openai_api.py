import json
from pathlib import Path
from typing import Any

import pytest
import torch
from fastapi.testclient import TestClient
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from typer.testing import CliRunner

from nebulith.cli import app
from nebulith.cli.model_server import is_loopback
from nebulith.playground.openai_api import (
    ModelLoadError,
    ServedModel,
    create_openai_app,
    load_served_model,
)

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
CHAT = {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 5, "temperature": 0}


@pytest.fixture(scope="module")
def folders(tmp_path_factory: pytest.TempPathFactory, offline_tokenizer: Path) -> dict[str, Path]:
    torch.manual_seed(0)
    root = tmp_path_factory.mktemp("served")
    tokenizer = AutoTokenizer.from_pretrained(offline_tokenizer)
    sizes: dict[str, Any] = TINY_LLAMA | {"vocab_size": len(tokenizer)}
    base = AutoModelForCausalLM.from_config(AutoConfig.for_model(**sizes))
    base.generation_config.suppress_tokens = list(tokenizer.all_special_ids)
    base.save_pretrained(root / "model")
    tokenizer.save_pretrained(root / "model")
    base.name_or_path = str(root / "model")
    adapted = get_peft_model(base, LoraConfig(r=2, target_modules=["q_proj", "v_proj"]))
    adapted.save_pretrained(str(root / "adapter"))
    return {"model": root / "model", "adapter": root / "adapter"}


@pytest.fixture(scope="module")
def served(folders: dict[str, Path]) -> ServedModel:
    return load_served_model(folders["model"], name="tiny", device="cpu")


def test_models_lists_the_served_model(served: ServedModel) -> None:
    body = TestClient(create_openai_app(served)).get("/v1/models").json()

    assert [model["id"] for model in body["data"]] == ["tiny"]


def test_chat_completions_answer_in_the_openai_format(served: ServedModel) -> None:
    body = TestClient(create_openai_app(served)).post("/v1/chat/completions", json=CHAT).json()

    assert body["object"] == "chat.completion"
    assert body["model"] == "tiny"
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert body["choices"][0]["finish_reason"] in {"stop", "length"}
    usage = body["usage"]
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    assert 0 < usage["completion_tokens"] <= 5


def test_greedy_completions_are_repeatable(served: ServedModel) -> None:
    client = TestClient(create_openai_app(served))
    request = {"prompt": "the cat", "max_tokens": 4, "temperature": 0}

    first = client.post("/v1/completions", json=request).json()
    second = client.post("/v1/completions", json=request).json()

    assert first["object"] == "text_completion"
    assert first["choices"][0]["text"] == second["choices"][0]["text"]


def test_streamed_chat_sends_chunks_and_done(served: ServedModel) -> None:
    client = TestClient(create_openai_app(served))
    with client.stream("POST", "/v1/chat/completions", json=CHAT | {"stream": True}) as response:
        lines = [line for line in response.iter_lines() if line]
    streamed = client.post("/v1/chat/completions", json=CHAT).json()

    assert lines[-1] == "data: [DONE]"
    chunks: list[dict[str, Any]] = [json.loads(line.removeprefix("data: ")) for line in lines[:-1]]
    assert all(chunk["object"] == "chat.completion.chunk" for chunk in chunks)
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    assert chunks[-1]["choices"][0]["finish_reason"] in {"stop", "length"}
    text = "".join(chunk["choices"][0]["delta"].get("content", "") for chunk in chunks)
    assert text == streamed["choices"][0]["message"]["content"]


def test_stop_sequences_cut_the_answer(served: ServedModel) -> None:
    client = TestClient(create_openai_app(served))
    request = {"prompt": "the cat", "max_tokens": 8, "temperature": 0}
    full = client.post("/v1/completions", json=request).json()["choices"][0]["text"]
    assert len(full) >= 2
    stop = full[len(full) // 2 :]

    cut = client.post("/v1/completions", json=request | {"stop": stop}).json()

    assert cut["choices"][0]["text"] == full[: full.find(stop)]
    assert cut["choices"][0]["finish_reason"] == "stop"


def test_api_key_is_required_when_set(served: ServedModel) -> None:
    client = TestClient(create_openai_app(served, api_key="secret"))

    assert client.get("/v1/models").status_code == 401
    assert client.get("/v1/models", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/v1/models", headers={"Authorization": "Bearer secret"}).status_code == 200


def test_requests_for_several_choices_are_refused(served: ServedModel) -> None:
    client = TestClient(create_openai_app(served))

    assert client.post("/v1/chat/completions", json=CHAT | {"n": 2}).status_code == 422


def test_adapter_folders_load_on_their_base_model(folders: dict[str, Path]) -> None:
    adapted = load_served_model(folders["adapter"], device="cpu")
    body = TestClient(create_openai_app(adapted)).post("/v1/chat/completions", json=CHAT).json()

    assert adapted.name == "adapter"
    assert body["usage"]["completion_tokens"] > 0


def test_folders_without_a_model_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ModelLoadError):
        load_served_model(tmp_path)


def test_binding_off_loopback_needs_an_api_key(tmp_path: Path) -> None:
    command = ["serve-model", str(tmp_path), "--host", "192.0.2.1"]
    result = CliRunner().invoke(app, command, env={"NEBULITH_MODEL_API_KEY": ""})

    assert result.exit_code == 2
    assert "--api-key" in result.output


@pytest.mark.parametrize(
    ("host", "loopback"),
    [
        ("127.0.0.1", True),
        ("localhost", True),
        ("::1", True),
        ("0.0.0.0", False),  # noqa: S104
        ("box", False),
    ],
)
def test_loopback_hosts(host: str, loopback: bool) -> None:
    assert is_loopback(host) is loopback
