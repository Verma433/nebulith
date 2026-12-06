import re
from typing import Annotated

from pydantic import AfterValidator

_SECRET_REF = re.compile(r"^\$\{secret:(?P<name>[A-Za-z0-9_.-]+)\}$")


def _require_reference(value: str) -> str:
    if not _SECRET_REF.fullmatch(value):
        raise ValueError(
            "must be a secret reference such as ${secret:hf_token}; "
            "raw credentials are not allowed in job specs"
        )
    return value


SecretRef = Annotated[str, AfterValidator(_require_reference)]


def secret_name(reference: str) -> str:
    match = _SECRET_REF.fullmatch(reference)
    if match is None:
        raise ValueError(f"not a secret reference: {reference!r}")
    return match["name"]


def secret_env_var(reference: str) -> str:
    name = re.sub(r"[^A-Za-z0-9]", "_", secret_name(reference)).upper()
    return f"NEBULITH_SECRET_{name}"
