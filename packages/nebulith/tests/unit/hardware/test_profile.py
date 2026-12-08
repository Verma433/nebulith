import json
from pathlib import Path

import pytest

from nebulith.hardware import ModelProfile, ProfileError, load_profile
from nebulith.spec import TrainingJob, with_changes

GPT2_CONFIG = {
    "model_type": "gpt2",
    "n_embd": 768,
    "n_layer": 12,
    "n_head": 12,
    "n_inner": None,
    "vocab_size": 50257,
}


def test_llama3_8b_parameter_count_is_exact(llama3_8b: ModelProfile) -> None:
    assert llama3_8b.parameters == 8_030_261_248


def test_grouped_query_attention_dimensions(llama3_8b: ModelProfile) -> None:
    assert llama3_8b.head_dim == 128
    assert llama3_8b.kv_dim == 1024
    assert llama3_8b.gated_mlp


def test_gpt2_aliases_and_defaults() -> None:
    profile = ModelProfile.from_config(GPT2_CONFIG)

    assert profile.intermediate_size == 4 * 768
    assert profile.tie_word_embeddings
    assert not profile.gated_mlp
    assert profile.parameters == pytest.approx(124_439_808, rel=0.02)


def test_mixture_of_experts_uses_expert_dimensions() -> None:
    profile = ModelProfile.from_config(
        {
            "model_type": "qwen3_moe",
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "moe_intermediate_size": 768,
            "num_hidden_layers": 48,
            "num_attention_heads": 32,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "num_experts": 128,
            "num_experts_per_tok": 8,
            "vocab_size": 151936,
            "tie_word_embeddings": False,
        }
    )

    assert profile.intermediate_size == 768
    assert profile.parameters == pytest.approx(30.5e9, rel=0.02)


def test_nested_text_config_is_used() -> None:
    profile = ModelProfile.from_config({"model_type": "llava", "text_config": GPT2_CONFIG})

    assert profile.model_type == "gpt2"


def test_missing_dimensions_raise() -> None:
    with pytest.raises(ProfileError, match="hidden_size"):
        ModelProfile.from_config({"model_type": "mystery"})


def test_local_model_reads_config_json(tmp_path: Path, job: TrainingJob) -> None:
    (tmp_path / "config.json").write_text(json.dumps(GPT2_CONFIG), encoding="utf-8")
    local = with_changes(job, {"model": {"source": "local", "path": str(tmp_path)}})

    assert load_profile(local.model).model_type == "gpt2"


def test_inline_config_needs_no_files(job: TrainingJob) -> None:
    inline = with_changes(job, {"model": {"source": "config", "config": GPT2_CONFIG}})

    assert load_profile(inline.model).num_layers == 12


def test_unreadable_config_raises(tmp_path: Path, job: TrainingJob) -> None:
    with pytest.raises(ProfileError, match="cannot read"):
        load_profile(job.model, tmp_path / "missing.json")


def test_speech_models_count_encoder_and_decoder_layers() -> None:
    whisper = {
        "model_type": "whisper",
        "d_model": 384,
        "encoder_attention_heads": 6,
        "encoder_ffn_dim": 1536,
        "encoder_layers": 4,
        "decoder_layers": 4,
        "num_hidden_layers": 4,
        "vocab_size": 51865,
    }

    profile = ModelProfile.from_config(whisper)

    assert (profile.num_layers, profile.num_attention_heads, profile.intermediate_size) == (
        8,
        6,
        1536,
    )
