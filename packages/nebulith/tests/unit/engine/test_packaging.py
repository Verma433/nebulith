import sys
from pathlib import Path
from typing import Any

import pytest

from nebulith.engine.packaging import (
    LlamaCpp,
    PackagingError,
    find_llama_cpp,
    gguf_commands,
    ollama_modelfile,
    push_to_hub,
    to_gguf,
    vllm_script,
)
from nebulith.spec.output import GgufQuantization, HubArtifact, HubExport

FAKE_CONVERTER = """
import sys
from pathlib import Path
args = sys.argv[1:]
if "fail" in Path(args[0]).name:
    print("converter crashed")
    sys.exit(3)
out = Path(args[args.index("--outfile") + 1])
out.write_bytes(b"GGUF" + args[args.index("--outtype") + 1].encode())
"""
FAKE_QUANTIZER = """
import sys
from pathlib import Path
source, destination, kind = sys.argv[1:4]
Path(destination).write_bytes(Path(source).read_bytes() + kind.encode())
"""


def _executable(folder: Path, name: str, code: str) -> Path:
    script = folder / f"{name}.py"
    script.write_text(code, encoding="utf-8")
    if sys.platform == "win32":
        launcher = folder / f"{name}.cmd"
        launcher.write_text(f'@"{sys.executable}" "{script}" %*\n', encoding="utf-8")
    else:
        launcher = folder / name
        launcher.write_text(f"#!{sys.executable}\n{code}", encoding="utf-8")
        launcher.chmod(0o755)
    return launcher


@pytest.fixture
def llama_cpp(tmp_path: Path) -> LlamaCpp:
    root = tmp_path / "llama.cpp"
    root.mkdir()
    converter = root / "convert_hf_to_gguf.py"
    converter.write_text(FAKE_CONVERTER, encoding="utf-8")
    return LlamaCpp(converter, _executable(root, "llama-quantize", FAKE_QUANTIZER))


def test_llama_cpp_is_found_in_the_configured_folder_then_the_environment(
    tmp_path: Path,
) -> None:
    root = tmp_path / "llama.cpp"
    (root / "build" / "bin").mkdir(parents=True)
    (root / "convert_hf_to_gguf.py").write_text("", encoding="utf-8")
    (root / "build" / "bin" / "llama-quantize").write_text("", encoding="utf-8")

    configured = find_llama_cpp(str(root), environ={}, which=lambda _name: None)
    from_env = find_llama_cpp(None, environ={"LLAMA_CPP_DIR": str(root)}, which=lambda _: None)

    assert configured.converter == root / "convert_hf_to_gguf.py"
    assert configured.quantizer == root / "build" / "bin" / "llama-quantize"
    assert from_env == configured


def test_a_missing_llama_cpp_says_how_to_get_it(tmp_path: Path) -> None:
    with pytest.raises(PackagingError) as missing:
        find_llama_cpp(None, environ={}, which=lambda _name: None)
    with pytest.raises(PackagingError) as wrong_folder:
        find_llama_cpp(str(tmp_path), environ={}, which=lambda _name: None)

    assert missing.value.code == "missing_tool"
    assert "llama.cpp" in missing.value.suggestion
    assert wrong_folder.value.code == "missing_tool"


def test_direct_types_convert_once_and_k_quants_quantize_an_f16_file(tmp_path: Path) -> None:
    tool = LlamaCpp(Path("convert_hf_to_gguf.py"), Path("llama-quantize"))
    out = tmp_path / "model-q4_k_m.gguf"

    direct = gguf_commands(tool, Path("w"), out, GgufQuantization.Q8_0, python="py")
    quantized = gguf_commands(tool, Path("w"), out, GgufQuantization.Q4_K_M, python="py")

    assert direct == [
        ["py", "convert_hf_to_gguf.py", "w", "--outfile", str(out), "--outtype", "q8_0"]
    ]
    assert quantized[0][-1] == "f16"
    assert quantized[1][0] == "llama-quantize"
    assert quantized[1][-1] == "Q4_K_M"
    with pytest.raises(PackagingError):
        gguf_commands(LlamaCpp(Path("c"), None), Path("w"), out, GgufQuantization.Q4_K_M)


def test_conversion_runs_the_tools_and_removes_the_intermediate_file(
    llama_cpp: LlamaCpp, tmp_path: Path
) -> None:
    out = tmp_path / "gguf" / "tiny-q4_k_m.gguf"

    written = to_gguf(llama_cpp, tmp_path / "merged", out, GgufQuantization.Q4_K_M)

    assert written.read_bytes() == b"GGUFf16Q4_K_M"
    assert sorted(path.name for path in out.parent.iterdir()) == ["convert.log", out.name]


def test_a_failed_conversion_is_reported_with_the_log(llama_cpp: LlamaCpp, tmp_path: Path) -> None:
    with pytest.raises(PackagingError) as failed:
        to_gguf(llama_cpp, tmp_path / "fail", tmp_path / "out.gguf", GgufQuantization.F16)

    assert failed.value.code == "export_failed"
    assert "converter crashed" in failed.value.message


def test_ollama_and_vllm_files_quote_their_values(tmp_path: Path) -> None:
    modelfile = ollama_modelfile(
        tmp_path / "tiny-q4_k_m.gguf", context=2048, stops=["<|im_end|>", 'say "end"']
    )
    script = vllm_script(Path("/runs/my run/merged"), name="tiny", max_length=2048)

    assert modelfile.splitlines() == [
        "FROM ../gguf/tiny-q4_k_m.gguf",
        "PARAMETER num_ctx 2048",
        'PARAMETER stop "<|im_end|>"',
        'PARAMETER stop "say \\"end\\""',
    ]
    assert (
        "vllm serve '/runs/my run/merged' --served-model-name tiny --max-model-len 2048" in script
    )


class FakeHub:
    def __init__(self, fail: bool = False) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.fail = fail

    def create_repo(self, repo: str, **options: Any) -> str:
        self.calls.append(("create_repo", {"repo": repo, **options}))
        return f"https://huggingface.co/{repo}"

    def upload_folder(self, **options: Any) -> None:
        if self.fail:
            raise RuntimeError("403 Forbidden")
        self.calls.append(("upload_folder", options))


def test_hub_push_creates_a_private_repository_and_uploads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NEBULITH_SECRET_HF_WRITE", "token-value")
    hub = FakeHub()
    tokens: list[str | None] = []
    export = HubExport(type="hub", repo="me/tiny", token="${secret:hf-write}")

    def api(token: str | None) -> Any:
        tokens.append(token)
        return hub

    url = push_to_hub(export, tmp_path, message="Upload", api=api)

    assert url == "https://huggingface.co/me/tiny"
    assert tokens == ["token-value"]
    assert hub.calls[0] == ("create_repo", {"repo": "me/tiny", "private": True, "exist_ok": True})
    assert hub.calls[1][1]["folder_path"] == str(tmp_path)
    assert export.artifact is HubArtifact.AUTO


def test_a_failed_upload_is_a_diagnosis_not_a_crash(tmp_path: Path) -> None:
    export = HubExport(type="hub", repo="me/tiny")
    with pytest.raises(PackagingError) as failed:
        push_to_hub(export, tmp_path, message="Upload", api=lambda _token: FakeHub(fail=True))  # pyright: ignore[reportArgumentType]

    assert failed.value.code == "hub_push_failed"
    assert "403" in failed.value.message
