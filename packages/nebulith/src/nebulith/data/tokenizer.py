import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from nebulith.data.errors import DataError
from nebulith.spec.model import ConfigModel, HubModel, LocalModel, ModelSpec, Tokenizer
from nebulith.spec.secrets import secret_env_var

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


def model_source(model: ModelSpec) -> tuple[str, dict[str, Any]] | None:
    common: dict[str, Any] = {"trust_remote_code": model.trust_remote_code}
    match model:
        case HubModel(id=repo_id, revision=revision, token=token):
            secret = os.environ.get(secret_env_var(token)) if token else None
            return repo_id, common | {"revision": revision, "token": secret}
        case LocalModel(path=path):
            return path, common
        case ConfigModel():
            return None


def resolve_chat_template(value: str) -> str:
    looks_like_file = "{%" not in value and "{{" not in value
    candidate = Path(value).expanduser()
    if looks_like_file and candidate.is_file():
        return candidate.read_text(encoding="utf-8")
    return value


def load_tokenizer(
    model: ModelSpec | None, settings: Tokenizer, *, truncation_side: str = "right"
) -> "PreTrainedTokenizerBase":
    from transformers import AutoTokenizer  # noqa: PLC0415 - heavy, needed only here

    trust = model.trust_remote_code if model else False
    if settings.path:
        source, kwargs = settings.path, {"trust_remote_code": trust}
    elif model is None:
        raise DataError("choose a model or set tokenizer.path to load a tokenizer")
    elif (resolved := model_source(model)) is None:
        raise DataError("a model built from a config needs tokenizer.path")
    else:
        source, kwargs = resolved
    tokenizer = AutoTokenizer.from_pretrained(source, **kwargs)
    return configure_tokenizer(tokenizer, settings, truncation_side=truncation_side)


def configure_tokenizer(
    tokenizer: "PreTrainedTokenizerBase", settings: Tokenizer, *, truncation_side: str = "right"
) -> "PreTrainedTokenizerBase":
    """Apply the spec's chat template, padding and truncation settings."""
    tokenizer.truncation_side = truncation_side
    if settings.chat_template:
        tokenizer.chat_template = resolve_chat_template(settings.chat_template)
    if settings.pad_token:
        tokenizer.pad_token = settings.pad_token
    elif tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer
