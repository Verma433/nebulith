import json
import math
import os
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from huggingface_hub import HfApi, hf_hub_download  # pyright: ignore[reportUnknownVariableType]
from huggingface_hub.errors import (
    EntryNotFoundError,
    GatedRepoError,
    HfHubHTTPError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)

from nebulith.hardware import ModelProfile, ProfileError
from nebulith.protocol.inspection import (
    Finding,
    ModelInspection,
    ModelReport,
    Severity,
    WeightsFormat,
)
from nebulith.spec.model import ConfigModel, HubModel, LocalModel
from nebulith.spec.secrets import secret_env_var

CONTEXT_KEYS = (
    "max_position_embeddings",
    "n_positions",
    "max_sequence_length",
    "seq_length",
    "model_max_length",
)
WEIGHT_SUFFIXES = {
    ".safetensors": WeightsFormat.SAFETENSORS,
    ".bin": WeightsFormat.PYTORCH,
    ".pt": WeightsFormat.PYTORCH,
    ".pth": WeightsFormat.PYTORCH,
    ".gguf": WeightsFormat.GGUF,
}
SAFETENSORS_DTYPES = {"BF16": "bfloat16", "F16": "float16", "F32": "float32", "F8_E4M3": "float8"}
MAX_HEADER_BYTES = 100 * 1024 * 1024
GENERATIVE_HEADS = ("ForCausalLM", "LMHeadModel", "ForConditionalGeneration")
LICENSE_LINE = re.compile(r"^license:\s*['\"]?([^'\"\s]+)", re.MULTILINE)


@dataclass(slots=True)
class _Facts:
    name: str
    source: str
    config: dict[str, Any] | None = None
    files: dict[str, int | None] = field(default_factory=dict)
    parameters: int | None = None
    dtype: str | None = None
    license: str | None = None
    chat_template: bool | None = None
    gated: bool | None = None
    findings: list[Finding] = field(default_factory=list)

    def add(self, severity: Severity, code: str, message: str) -> None:
        self.findings.append(Finding(severity=severity, code=code, message=message))


def inspect_model(request: ModelInspection) -> ModelReport:
    model = request.model
    match model:
        case HubModel():
            facts = _hub(model)
        case LocalModel():
            facts = _local(model)
        case ConfigModel():
            facts = _from_config(model)
    if request.tokenizer.chat_template:
        facts.chat_template = True
    return _report(facts, trust_remote_code=model.trust_remote_code)


def _hub(model: HubModel) -> _Facts:
    facts = _Facts(name=f"{model.id}@{model.revision}", source="hf")
    token = os.environ.get(secret_env_var(model.token)) if model.token else None
    try:
        info = HfApi().model_info(
            model.id, revision=model.revision, token=token, files_metadata=True
        )
    except GatedRepoError:
        facts.gated = True
        facts.add(
            Severity.ERROR,
            "gated",
            f"{model.id} is gated. Accept its license on huggingface.co, then set model.token "
            "to a secret reference or export HF_TOKEN on the target.",
        )
        return facts
    except RevisionNotFoundError:
        facts.add(
            Severity.ERROR, "revision_not_found", f"{model.id} has no revision {model.revision}."
        )
        return facts
    except RepositoryNotFoundError:
        facts.add(
            Severity.ERROR,
            "not_found",
            f"{model.id} was not found on the Hub, or it is private and no token is set.",
        )
        return facts
    except (HfHubHTTPError, OSError, ValueError) as exc:
        facts.add(Severity.WARNING, "hub_unreachable", f"The Hub could not be reached: {exc}")
        facts.config = _cached_json(model, "config.json", token)
        return facts

    facts.gated = bool(info.gated)
    facts.files = {item.rfilename: item.size for item in info.siblings or []}
    card = info.card_data
    facts.license = str(card.get("license")) if card and card.get("license") else None
    if info.safetensors:
        facts.parameters = info.safetensors.total
        by_dtype = info.safetensors.parameters
        if by_dtype:
            facts.dtype = SAFETENSORS_DTYPES.get(max(by_dtype, key=by_dtype.__getitem__))
    facts.config = _download_json(model, "config.json", token, facts)
    if "chat_template.jinja" in facts.files:
        facts.chat_template = True
    elif "tokenizer_config.json" in facts.files:
        tokenizer_config = _download_json(model, "tokenizer_config.json", token, facts)
        facts.chat_template = bool(tokenizer_config and tokenizer_config.get("chat_template"))
    else:
        facts.chat_template = False
    return facts


def _download_json(
    model: HubModel, filename: str, token: str | None, facts: _Facts
) -> dict[str, Any] | None:
    try:
        path = hf_hub_download(model.id, filename, revision=model.revision, token=token)
    except EntryNotFoundError:
        return None
    except GatedRepoError:
        if not any(item.code == "gated" for item in facts.findings):
            facts.add(
                Severity.ERROR,
                "gated",
                f"{model.id} is gated and this target has no access. Accept its license on "
                "huggingface.co, then set model.token or export HF_TOKEN on the target.",
            )
        return None
    except (HfHubHTTPError, OSError, ValueError) as exc:
        facts.add(Severity.WARNING, f"download:{filename}", f"Could not download {filename}: {exc}")
        return None
    return _read_json(Path(path))


def _cached_json(model: HubModel, filename: str, token: str | None) -> dict[str, Any] | None:
    try:
        path = hf_hub_download(
            model.id, filename, revision=model.revision, token=token, local_files_only=True
        )
    except (HfHubHTTPError, OSError, ValueError):
        return None
    return _read_json(Path(path))


def _local(model: LocalModel) -> _Facts:
    root = Path(model.path).expanduser()
    facts = _Facts(name=str(root), source="local")
    if root.is_file():
        facts.files = {root.name: root.stat().st_size}
        return facts
    if not root.is_dir():
        facts.add(Severity.ERROR, "not_found", f"{root} does not exist on the compute target.")
        return facts
    facts.files = {item.name: item.stat().st_size for item in root.iterdir() if item.is_file()}
    facts.config = _read_json(root / "config.json")
    facts.parameters, facts.dtype = _safetensors_parameters(
        root / name for name in facts.files if name.endswith(".safetensors")
    )
    tokenizer_config = _read_json(root / "tokenizer_config.json") or {}
    facts.chat_template = (root / "chat_template.jinja").is_file() or bool(
        tokenizer_config.get("chat_template")
    )
    facts.license = _readme_license(root / "README.md")
    return facts


def _from_config(model: ConfigModel) -> _Facts:
    facts = _Facts(name="config", source="config")
    if isinstance(model.config, dict):
        facts.config = dict(model.config)
    else:
        path = Path(model.config).expanduser()
        facts.name = str(path)
        facts.config = _read_json(path)
        if facts.config is None:
            facts.add(Severity.ERROR, "no_config", f"{path} is not a readable config.json.")
    facts.chat_template = False
    return facts


def _report(facts: _Facts, *, trust_remote_code: bool) -> ModelReport:
    config = facts.config or {}
    text = cast(Mapping[str, Any], config.get("text_config") or config)
    model_type = _string(config.get("model_type")) or _string(text.get("model_type"))
    weights = _weights_format(facts.files)
    quantization = _quantization(config)
    remote_code = "auto_map" in config
    architectures = [str(item) for item in config.get("architectures") or []]
    causal = _causal(model_type, _string(text.get("model_type")), config, architectures)

    if facts.source != "config" and not facts.findings:
        _weight_findings(facts, weights, quantization, has_config=bool(facts.config))
    if facts.config is not None:
        if remote_code:
            if trust_remote_code:
                facts.add(
                    Severity.WARNING,
                    "remote_code",
                    "This model runs Python code from its repository (trust_remote_code is on).",
                )
            else:
                facts.add(
                    Severity.ERROR,
                    "remote_code",
                    "This model ships its own Python code. Training needs trust_remote_code: "
                    "enable it only if you trust the source and have reviewed the code.",
                )
        elif (hint := _architecture_hint(config, model_type, causal=causal)) is not None:
            facts.add(*hint)
        if facts.chat_template is False:
            facts.add(
                Severity.INFO,
                "no_chat_template",
                "No chat template. Chat datasets need tokenizer.chat_template.",
            )

    parameters, exact = facts.parameters, facts.parameters is not None and quantization is None
    if parameters is None and facts.config:
        try:
            parameters = ModelProfile.from_config(facts.config).parameters
        except ProfileError:
            parameters = None
    weight_bytes = [
        size
        for name, size in facts.files.items()
        if size is not None
        and weights is not WeightsFormat.GGUF
        and _suffix_format(name) is weights
    ]
    return ModelReport(
        name=facts.name,
        source=cast(Any, facts.source),
        model_type=model_type,
        architectures=architectures,
        parameters=parameters,
        parameters_exact=exact,
        context_length=_first_int(text, CONTEXT_KEYS),
        vocab_size=_first_int(text, ("vocab_size",)),
        hidden_size=_first_int(text, ("hidden_size", "n_embd", "d_model")),
        num_layers=_first_int(text, ("num_hidden_layers", "n_layer", "num_layers")),
        dtype=facts.dtype or _string(config.get("torch_dtype") or config.get("dtype")),
        license=facts.license,
        chat_template=facts.chat_template,
        weights=weights,
        size_bytes=sum(weight_bytes) if weight_bytes else None,
        quantization=quantization,
        remote_code=remote_code,
        causal_lm=causal,
        gated=facts.gated,
        trainable=not any(item.severity is Severity.ERROR for item in facts.findings),
        findings=facts.findings,
    )


def _architecture_hint(
    config: Mapping[str, Any], model_type: str | None, *, causal: bool | None
) -> tuple[Severity, str, str] | None:
    if "audio_config" in config:
        return (
            Severity.INFO,
            "audio_language",
            "A model that takes audio: set model.architecture to multimodal and train it "
            "with sft on chats with an audio column.",
        )
    if "vision_config" in config:
        return (
            Severity.INFO,
            "vision_language",
            "A vision-language model: set model.architecture to vision and train it with "
            "sft on chats with an images or videos column.",
        )
    if config.get("is_encoder_decoder") is True and "num_mel_bins" in config:
        return (
            Severity.INFO,
            "speech_recognition",
            "A speech recognizer: set model.architecture to speech and train it with sft on "
            "transcription data, recordings with their transcripts.",
        )
    if config.get("is_encoder_decoder") is True:
        return (
            Severity.INFO,
            "encoder_decoder",
            "An encoder-decoder model: set model.architecture to seq2seq and train it with "
            "sft on prompt and completion pairs.",
        )
    if causal is False:
        return (
            Severity.ERROR,
            "not_causal_lm",
            f"{model_type or 'This model'} is not a causal language model "
            "that this release can train.",
        )
    return None


def _weight_findings(
    facts: _Facts, weights: WeightsFormat, quantization: str | None, *, has_config: bool
) -> None:
    if weights is WeightsFormat.GGUF:
        facts.add(
            Severity.ERROR,
            "gguf",
            "GGUF is an inference format for llama.cpp and cannot be trained. "
            "Use the original Hugging Face weights (safetensors).",
        )
        return
    if not has_config:
        facts.add(Severity.ERROR, "no_config", "No config.json was found next to the weights.")
    if weights is WeightsFormat.NONE:
        facts.add(
            Severity.ERROR, "no_weights", "No model weights (.safetensors or .bin) were found."
        )
    elif weights is WeightsFormat.PYTORCH:
        facts.add(
            Severity.WARNING,
            "pickle_weights",
            "The weights are PyTorch pickles (.bin), which can execute code when loaded. "
            "Prefer a safetensors copy.",
        )
    if quantization == "bitsandbytes":
        facts.add(
            Severity.WARNING,
            "prequantized_bnb",
            "The weights are stored quantized with bitsandbytes: train adapters (QLoRA), "
            "not the full model.",
        )
    elif quantization is not None:
        facts.add(
            Severity.ERROR,
            "prequantized",
            f"This is a pre-quantized {quantization} build for inference. "
            "Train from the original, unquantized weights.",
        )


def _causal(
    model_type: str | None,
    text_type: str | None,
    config: Mapping[str, Any],
    architectures: list[str],
) -> bool | None:
    auto_map = config.get("auto_map")
    if isinstance(auto_map, Mapping) and "AutoModelForCausalLM" in auto_map:
        return True
    if model_type is None:
        return None
    if architectures and not any(name.endswith(GENERATIVE_HEADS) for name in architectures):
        return False
    try:
        from transformers.models.auto.modeling_auto import (  # noqa: PLC0415
            MODEL_FOR_CAUSAL_LM_MAPPING_NAMES,
        )
    except ImportError:
        return None
    return model_type in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES or (
        text_type is not None and text_type in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
    )


def _weights_format(files: Mapping[str, int | None]) -> WeightsFormat:
    found = {_suffix_format(name) for name in files} - {WeightsFormat.NONE}
    for preferred in (WeightsFormat.SAFETENSORS, WeightsFormat.PYTORCH, WeightsFormat.GGUF):
        if preferred in found:
            return preferred
    return WeightsFormat.NONE


def _suffix_format(name: str) -> WeightsFormat:
    lowered = name.lower()
    if lowered.startswith(("optimizer", "scheduler", "rng_state", "training_args")):
        return WeightsFormat.NONE
    return WEIGHT_SUFFIXES.get(Path(lowered).suffix, WeightsFormat.NONE)


def _quantization(config: Mapping[str, Any]) -> str | None:
    settings = config.get("quantization_config")
    if not isinstance(settings, Mapping):
        return None
    method = cast(Mapping[str, Any], settings).get("quant_method")
    return str(method) if method else "unknown"


def _safetensors_parameters(paths: Iterable[Path]) -> tuple[int | None, str | None]:
    total = 0
    dtypes: Counter[str] = Counter()
    for path in paths:
        try:
            with path.open("rb") as handle:
                size = int.from_bytes(handle.read(8), "little")
                if not 0 < size <= MAX_HEADER_BYTES:
                    return None, None
                header: dict[str, Any] = json.loads(handle.read(size))
        except (OSError, ValueError):
            return None, None
        for name, tensor in header.items():
            if name == "__metadata__" or not isinstance(tensor, dict):
                continue
            count = math.prod(cast(list[int], tensor.get("shape", [])))
            total += count
            dtypes[str(tensor.get("dtype"))] += count
    if not dtypes:
        return None, None
    return total, SAFETENSORS_DTYPES.get(dtypes.most_common(1)[0][0])


def _readme_license(path: Path) -> str | None:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    if not text.startswith("---"):
        return None
    front, _, _ = text[3:].partition("\n---")
    match = LICENSE_LINE.search(front)
    return match.group(1) if match else None


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        value: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return cast(dict[str, Any], value) if isinstance(value, dict) else None


def _first_int(source: Mapping[str, Any], keys: Iterable[str]) -> int | None:
    for key in keys:
        value = source.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    return None


def _string(value: object) -> str | None:
    return str(value) if value else None
