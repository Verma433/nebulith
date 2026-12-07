import os
import shlex
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import HfApi

from nebulith.engine.errors import EngineError
from nebulith.spec.output import GgufQuantization, HubExport
from nebulith.spec.secrets import secret_env_var

LLAMA_CPP_ENV = "LLAMA_CPP_DIR"
CONVERTER = "convert_hf_to_gguf.py"
QUANTIZER = "llama-quantize"
DIRECT_TYPES = frozenset({GgufQuantization.F16, GgufQuantization.BF16, GgufQuantization.Q8_0})
LLAMA_CPP_HINT = (
    "Clone and build llama.cpp (https://github.com/ggml-org/llama.cpp) on the target, then set "
    f"llama_cpp in the gguf export or {LLAMA_CPP_ENV} to its folder."
)
LOG_TAIL_CHARACTERS = 2000

Which = Callable[[str], str | None]


class PackagingError(EngineError):
    def __init__(self, code: str, message: str, suggestion: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.suggestion = suggestion


@dataclass(frozen=True, slots=True)
class LlamaCpp:
    converter: Path
    quantizer: Path | None


def find_llama_cpp(
    configured: str | None,
    *,
    environ: dict[str, str] | None = None,
    which: Which = shutil.which,
) -> LlamaCpp:
    environment = os.environ if environ is None else environ
    folder = configured or environment.get(LLAMA_CPP_ENV)
    if folder:
        root = Path(folder).expanduser()
        converter = root / CONVERTER
        if not converter.is_file():
            raise PackagingError("missing_tool", f"{converter} does not exist.", LLAMA_CPP_HINT)
        return LlamaCpp(converter, _quantizer_in(root) or _on_path(QUANTIZER, which))
    found = which(CONVERTER)
    if found is None:
        raise PackagingError(
            "missing_tool", "llama.cpp's convert_hf_to_gguf.py was not found.", LLAMA_CPP_HINT
        )
    return LlamaCpp(Path(found), _on_path(QUANTIZER, which))


def gguf_commands(
    tool: LlamaCpp,
    weights: Path,
    destination: Path,
    quantization: GgufQuantization,
    *,
    python: str = sys.executable,
) -> list[list[str]]:
    if quantization in DIRECT_TYPES:
        return [_convert(tool, weights, destination, str(quantization), python)]
    if tool.quantizer is None:
        raise PackagingError(
            "missing_tool",
            f"{QUANTIZER} is needed for {quantization} and was not found.",
            f"Build llama.cpp's tools, or choose f16, bf16 or q8_0. {LLAMA_CPP_HINT}",
        )
    intermediate = _intermediate(destination)
    return [
        _convert(tool, weights, intermediate, "f16", python),
        [str(tool.quantizer), str(intermediate), str(destination), str(quantization).upper()],
    ]


def to_gguf(
    tool: LlamaCpp, weights: Path, destination: Path, quantization: GgufQuantization
) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    log = destination.parent / "convert.log"
    with log.open("w", encoding="utf-8") as output:
        for command in gguf_commands(tool, weights, destination, quantization):
            output.write(f"$ {shlex.join(command)}\n")
            output.flush()
            finished = subprocess.run(  # noqa: S603
                command, stdout=output, stderr=subprocess.STDOUT, check=False
            )
            if finished.returncode != 0:
                raise PackagingError(
                    "export_failed",
                    f"GGUF conversion failed with exit code {finished.returncode}: {_tail(log)}",
                    f"See {log}. The merged weights are unchanged and can be converted again.",
                )
    _intermediate(destination).unlink(missing_ok=True)
    if not destination.is_file():
        raise PackagingError(
            "export_failed", f"llama.cpp did not write {destination}.", f"See {log}."
        )
    return destination


def ollama_modelfile(gguf: Path, *, context: int, stops: list[str]) -> str:
    lines = [f"FROM ../gguf/{gguf.name}", f"PARAMETER num_ctx {context}"]
    lines += [f"PARAMETER stop {_quoted(stop)}" for stop in dict.fromkeys(stops) if stop]
    return "\n".join(lines) + "\n"


def ollama_readme(name: str) -> str:
    return (
        f"# {name} for Ollama\n\n"
        "Keep this folder next to the `gguf` folder, then run:\n\n"
        f"```sh\nollama create {name} -f Modelfile\nollama run {name}\n```\n\n"
        "Ollama reads the chat template stored in the GGUF file.\n"
    )


def vllm_script(weights: Path, *, name: str, max_length: int) -> str:
    command = shlex.join(
        [
            "vllm",
            "serve",
            weights.as_posix(),
            "--served-model-name",
            name,
            "--max-model-len",
            str(max_length),
        ]
    )
    return f'#!/usr/bin/env bash\nset -euo pipefail\nexec {command} "$@"\n'


def vllm_readme(name: str, weights: Path) -> str:
    return (
        f"# {name} for vLLM\n\n"
        f"`serve.sh` starts an OpenAI-compatible server for `{weights}` on port 8000. "
        "vLLM runs on Linux with a supported GPU:\n\n"
        "```sh\npip install vllm\nbash serve.sh --port 8000\n```\n\n"
        "Extra arguments are passed to `vllm serve`.\n"
    )


def push_to_hub(
    export: HubExport,
    folder: Path,
    *,
    message: str,
    api: Callable[[str | None], HfApi] = lambda token: HfApi(token=token),
) -> str:
    token = None
    if export.token is not None:
        token = os.environ.get(secret_env_var(export.token))
    client = api(token or os.environ.get("HF_TOKEN"))
    try:
        url = client.create_repo(export.repo, private=export.private, exist_ok=True)
        client.upload_folder(repo_id=export.repo, folder_path=str(folder), commit_message=message)
    except Exception as exc:
        raise PackagingError(
            "hub_push_failed",
            f"Uploading to {export.repo} failed: {exc}",
            "Check that the token can write to the repository. The local artifacts are complete.",
        ) from exc
    return str(url)


def _convert(tool: LlamaCpp, weights: Path, out: Path, kind: str, python: str) -> list[str]:
    return [python, str(tool.converter), str(weights), "--outfile", str(out), "--outtype", kind]


def _intermediate(destination: Path) -> Path:
    return destination.with_name(f"{destination.stem}.f16-intermediate.gguf")


def _quantizer_in(root: Path) -> Path | None:
    names = [QUANTIZER, f"{QUANTIZER}.exe"]
    for folder in (root / "build" / "bin", root / "build" / "bin" / "Release", root):
        for name in names:
            if (folder / name).is_file():
                return folder / name
    return None


def _on_path(name: str, which: Which) -> Path | None:
    found = which(name)
    return Path(found) if found else None


def _tail(log: Path) -> str:
    return log.read_text(encoding="utf-8", errors="replace")[-LOG_TAIL_CHARACTERS:].strip()


def _quoted(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
