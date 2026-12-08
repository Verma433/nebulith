import json
import struct
from pathlib import Path
from typing import Any

import pytest

from nebulith.inspection import inspect_model
from nebulith.protocol import ModelInspection, ModelReport

LLAMA = {
    "model_type": "llama",
    "architectures": ["LlamaForCausalLM"],
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "vocab_size": 100,
    "max_position_embeddings": 512,
    "torch_dtype": "float32",
}


def _model_dir(root: Path, config: dict[str, Any] | None = LLAMA, **files: bytes) -> Path:
    root.mkdir()
    if config is not None:
        (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    for name, content in files.items():
        (root / name.replace("__", ".")).write_bytes(content)
    return root


def _safetensors(shapes: dict[str, list[int]]) -> bytes:
    header = {
        name: {"dtype": "BF16", "shape": shape, "data_offsets": [0, 0]}
        for name, shape in shapes.items()
    }
    encoded = json.dumps(header | {"__metadata__": {"format": "pt"}}).encode()
    return struct.pack("<Q", len(encoded)) + encoded


def _inspect(model: dict[str, Any]) -> ModelReport:
    return inspect_model(ModelInspection.model_validate({"model": model}))


def _local(path: Path, **extra: Any) -> ModelReport:
    return _inspect({"source": "local", "path": str(path)} | extra)


def _codes(report: ModelReport) -> list[str]:
    return [finding.code for finding in report.findings]


def test_local_model_reads_exact_parameters_and_metadata(tmp_path: Path) -> None:
    root = _model_dir(
        tmp_path / "model",
        model__safetensors=_safetensors({"a": [10, 20], "b": [5]}),
        tokenizer_config__json=json.dumps({"chat_template": "{{ x }}"}).encode(),
        README__md=b"---\nlicense: apache-2.0\n---\n# Model\n",
    )

    report = _local(root)

    assert (report.parameters, report.parameters_exact, report.dtype) == (205, True, "bfloat16")
    assert (report.context_length, report.vocab_size, report.num_layers) == (512, 100, 2)
    assert (report.license, report.chat_template, report.weights) == (
        "apache-2.0",
        True,
        "safetensors",
    )
    assert (report.causal_lm, report.trainable, report.findings) == (True, True, [])


def test_gguf_files_cannot_be_trained(tmp_path: Path) -> None:
    path = tmp_path / "model.Q4_K_M.gguf"
    path.write_bytes(b"GGUF")

    report = _local(path)

    assert (report.weights, report.trainable) == ("gguf", False)
    assert _codes(report) == ["gguf"]


@pytest.mark.parametrize(
    ("config", "files", "code"),
    [
        (
            LLAMA | {"quantization_config": {"quant_method": "gptq"}},
            {"model__safetensors": b""},
            "prequantized",
        ),
        (LLAMA, {}, "no_weights"),
        (None, {"model__safetensors": b""}, "no_config"),
        (
            LLAMA | {"architectures": ["BertForMaskedLM"], "model_type": "bert"},
            {"model__safetensors": b""},
            "not_causal_lm",
        ),
        (
            LLAMA | {"auto_map": {"AutoModelForCausalLM": "x.Y"}},
            {"model__safetensors": b""},
            "remote_code",
        ),
    ],
)
def test_untrainable_models_explain_why(
    tmp_path: Path, config: dict[str, Any] | None, files: dict[str, bytes], code: str
) -> None:
    report = _local(_model_dir(tmp_path / "model", config, **files))

    assert code in _codes(report)
    assert report.trainable is False


def test_remote_code_is_a_warning_once_trusted(tmp_path: Path) -> None:
    config = LLAMA | {"auto_map": {"AutoModelForCausalLM": "x.Y"}}
    root = _model_dir(tmp_path / "model", config, model__safetensors=b"")

    report = _local(root, trust_remote_code=True)

    assert (report.remote_code, report.trainable) == (True, True)
    assert [f.severity for f in report.findings if f.code == "remote_code"] == ["warning"]


def test_pickled_weights_are_flagged(tmp_path: Path) -> None:
    report = _local(_model_dir(tmp_path / "model", pytorch_model__bin=b"x"))

    assert (report.weights, report.parameters_exact) == ("pytorch", False)
    assert report.parameters is not None
    assert "pickle_weights" in _codes(report)


def test_config_models_have_estimated_parameters() -> None:
    report = _inspect({"source": "config", "config": LLAMA})

    assert (report.weights, report.parameters_exact, report.trainable) == ("none", False, True)
    assert (report.parameters or 0) > 0


def test_missing_directory(tmp_path: Path) -> None:
    report = _local(tmp_path / "absent")

    assert _codes(report) == ["not_found"]


def test_vision_language_models_suggest_the_vision_architecture(tmp_path: Path) -> None:
    config = {
        "model_type": "llava",
        "architectures": ["LlavaForConditionalGeneration"],
        "text_config": LLAMA,
        "vision_config": {"model_type": "clip_vision_model", "hidden_size": 32},
    }
    root = _model_dir(tmp_path / "model", config, model__safetensors=_safetensors({"a": [4]}))

    report = _local(root)

    assert "vision_language" in _codes(report)
    assert "not_causal_lm" not in _codes(report)


def test_audio_models_suggest_the_multimodal_architecture(tmp_path: Path) -> None:
    config = {
        "model_type": "qwen2_audio",
        "architectures": ["Qwen2AudioForConditionalGeneration"],
        "text_config": LLAMA,
        "audio_config": {"model_type": "qwen2_audio_encoder", "d_model": 32},
    }
    root = _model_dir(tmp_path / "model", config, model__safetensors=_safetensors({"a": [4]}))

    assert "audio_language" in _codes(_local(root))


def test_speech_recognizers_suggest_the_speech_architecture(tmp_path: Path) -> None:
    config = {
        "model_type": "whisper",
        "architectures": ["WhisperForConditionalGeneration"],
        "is_encoder_decoder": True,
        "num_mel_bins": 80,
        "d_model": 32,
    }
    root = _model_dir(tmp_path / "model", config, model__safetensors=_safetensors({"a": [4]}))

    codes = _codes(_local(root))
    assert "speech_recognition" in codes
    assert "encoder_decoder" not in codes
