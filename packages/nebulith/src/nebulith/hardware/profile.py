import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from huggingface_hub import hf_hub_download  # pyright: ignore[reportUnknownVariableType]
from huggingface_hub.errors import HfHubHTTPError

from nebulith.spec.model import ConfigModel, HubModel, LocalModel

NON_GATED_MLP = frozenset(
    {
        "gpt2",
        "gpt_neox",
        "gptj",
        "gpt_bigcode",
        "opt",
        "bloom",
        "falcon",
        "phi",
        "codegen",
        "mpt",
        "whisper",
        "bart",
        "mbart",
        "marian",
        "pegasus",
        "m2m_100",
        "blenderbot",
    }
)
QKV_BIAS_BY_DEFAULT = frozenset({"qwen2", "qwen2_moe"})


class ProfileError(ValueError):
    pass


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelProfile:
    model_type: str
    hidden_size: int
    num_layers: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    tie_word_embeddings: bool
    gated_mlp: bool
    num_experts: int = 1
    experts_per_token: int = 1
    attention_bias: bool = False

    @property
    def q_dim(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.num_kv_heads * self.head_dim

    def linear_modules(self) -> dict[str, tuple[int, int, int]]:
        h, i, experts = self.hidden_size, self.intermediate_size, self.num_experts
        modules = {
            "q_proj": (h, self.q_dim, 1),
            "k_proj": (h, self.kv_dim, 1),
            "v_proj": (h, self.kv_dim, 1),
            "o_proj": (self.q_dim, h, 1),
            "up_proj": (h, i, experts),
            "down_proj": (i, h, experts),
        }
        if self.gated_mlp:
            modules["gate_proj"] = (h, i, experts)
        return modules

    @property
    def parameters(self) -> int:
        h = self.hidden_size
        linear = sum(i * o * n for i, o, n in self.linear_modules().values())
        bias = (self.q_dim + 2 * self.kv_dim) if self.attention_bias else 0
        router = h * self.num_experts if self.num_experts > 1 else 0
        layer = linear + bias + router + 2 * h
        embeddings = self.vocab_size * h * (1 if self.tie_word_embeddings else 2)
        return self.num_layers * layer + embeddings + h

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "ModelProfile":
        text_config = config.get("text_config")
        source = (
            cast(Mapping[str, Any], text_config) if isinstance(text_config, Mapping) else config
        )
        model_type = str(source.get("model_type") or config.get("model_type") or "unknown")

        def pick(*keys: str, default: Any = None) -> Any:
            for key in keys:
                if source.get(key) is not None:
                    return source[key]
            if default is None:
                raise ProfileError(f"model config has none of: {', '.join(keys)}")
            return default

        hidden = int(pick("hidden_size", "n_embd", "d_model"))
        heads = int(pick("num_attention_heads", "n_head", "num_heads", "encoder_attention_heads"))
        experts = int(pick("num_local_experts", "num_experts", "n_routed_experts", default=1))
        dense_intermediate = pick(
            "intermediate_size", "n_inner", "ffn_dim", "encoder_ffn_dim", default=4 * hidden
        )
        intermediate = (
            pick("moe_intermediate_size", default=dense_intermediate)
            if experts > 1
            else dense_intermediate
        )
        return cls(
            model_type=model_type,
            hidden_size=hidden,
            num_layers=_layers(source, pick),
            num_attention_heads=heads,
            num_kv_heads=int(pick("num_key_value_heads", "num_kv_heads", default=heads)),
            head_dim=int(pick("head_dim", default=hidden // heads)),
            intermediate_size=int(intermediate),
            vocab_size=int(pick("vocab_size")),
            tie_word_embeddings=bool(config.get("tie_word_embeddings", True)),
            gated_mlp=model_type not in NON_GATED_MLP,
            num_experts=experts,
            experts_per_token=int(
                pick("num_experts_per_tok", "num_experts_per_token", "moe_topk", default=1)
            ),
            attention_bias=bool(source.get("attention_bias", model_type in QKV_BIAS_BY_DEFAULT)),
        )

    @classmethod
    def from_file(cls, path: Path) -> "ModelProfile":
        try:
            config: object = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ProfileError(f"cannot read model config {path}: {exc}") from exc
        if not isinstance(config, dict):
            raise ProfileError(f"{path} is not a JSON object")
        return cls.from_config(cast(dict[str, Any], config))


def load_profile(
    model: HubModel | LocalModel | ConfigModel, config_path: Path | None = None
) -> ModelProfile:
    if config_path is not None:
        return ModelProfile.from_file(config_path)
    match model:
        case LocalModel(path=path):
            return ModelProfile.from_file(Path(path) / "config.json")
        case ConfigModel(config=config):
            if isinstance(config, str):
                return ModelProfile.from_file(Path(config))
            return ModelProfile.from_config(config)
        case HubModel(id=repo_id, revision=revision):
            try:
                downloaded = hf_hub_download(repo_id, "config.json", revision=revision)
            except (HfHubHTTPError, OSError, ValueError) as exc:
                raise ProfileError(f"cannot fetch config.json for {repo_id}: {exc}") from exc
            return ModelProfile.from_file(Path(downloaded))


def _layers(source: Mapping[str, Any], pick: Callable[..., Any]) -> int:
    """Decoder-only layers, or encoder and decoder layers of speech models such as Whisper."""
    encoder, decoder = source.get("encoder_layers"), source.get("decoder_layers")
    if isinstance(encoder, int) and isinstance(decoder, int):
        return encoder + decoder
    return int(pick("num_hidden_layers", "n_layer", "num_layers"))
