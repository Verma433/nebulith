"""Build the Python runtime the desktop installer bundles (ADR-0013).

Installs a relocatable CPython from python-build-standalone, installs Nebulith with its
`server` extra at the versions in uv.lock, removes parts of the standard library a server
does not use, and copies uv next to it for installing the training engine later. The
engine's locked versions go to engine-constraints.txt so that `nebulith engine install`
reproduces the tested set with whichever PyTorch build matches the machine.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL_VERSION = re.compile(r"^(torch==[^+ ;]+)\+[^ ;]+")
DEFAULT_OUTPUT = ROOT / "dist" / "desktop-runtime"
PRUNED = (
    "Lib/test",
    "Lib/idlelib",
    "Lib/tkinter",
    "Lib/turtledemo",
    "Lib/ensurepip",
    "tcl",
    "DLLs/_tkinter.pyd",
    "DLLs/tcl86t.dll",
    "DLLs/tk86t.dll",
    "lib/python3.12/test",
    "lib/python3.12/idlelib",
    "lib/python3.12/tkinter",
    "lib/python3.12/turtledemo",
    "lib/python3.12/ensurepip",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, help="Nebulith wheel to install; built if omitted.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--python", default=python_request(), help="Python version to bundle.")
    args = parser.parse_args()

    uv = shutil.which("uv")
    if uv is None:
        sys.exit("uv is required on PATH")
    output: Path = args.output.resolve()
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)

    with tempfile.TemporaryDirectory(prefix="nebulith-runtime-") as scratch:
        work = Path(scratch)
        wheel = args.wheel.resolve() if args.wheel else build_wheel(uv, work)
        python_root = install_python(uv, args.python, work / "pythons")
        shutil.move(python_root, output / "python")
        python = interpreter(output / "python")
        install_nebulith(uv, python, wheel, work)
        (output / "wheels").mkdir()
        shutil.copy2(wheel, output / "wheels" / wheel.name)

    removed = prune(output / "python")
    write_constraints(uv, output / "engine-constraints.txt")
    shutil.copy2(uv, output / ("uv.exe" if sys.platform == "win32" else "uv"))
    manifest = describe(python, removed)
    (output / "runtime.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


def python_request() -> str:
    pinned = ROOT / ".python-version"
    return pinned.read_text(encoding="utf-8").strip() if pinned.is_file() else "3.12"


def build_wheel(uv: str, work: Path) -> Path:
    out = work / "wheel"
    run([uv, "build", "--package", "nebulith", "--wheel", "--out-dir", str(out)])
    return next(out.glob("nebulith-*.whl"))


def install_python(uv: str, version: str, directory: Path) -> Path:
    run([uv, "python", "install", version, "--install-dir", str(directory), "--no-bin"])
    found = sorted(path for path in directory.glob("cpython-*") if path.is_dir())
    if not found:
        sys.exit(f"uv did not install a CPython into {directory}")
    return found[-1]


def interpreter(root: Path) -> Path:
    windows = root / "python.exe"
    return windows if windows.is_file() else root / "bin" / "python3"


def install_nebulith(uv: str, python: Path, wheel: Path, work: Path) -> None:
    requirements = work / "requirements.txt"
    run(
        [
            uv,
            "export",
            "--frozen",
            "--package",
            "nebulith",
            "--extra",
            "server",
            "--no-dev",
            "--no-emit-workspace",
            "--no-hashes",
            "--output-file",
            str(requirements),
        ]
    )
    pip = [uv, "pip", "install", "--python", str(python), "--compile-bytecode"]
    run([*pip, "--break-system-packages", "--requirements", str(requirements)])
    run([*pip, "--break-system-packages", "--no-deps", str(wheel)])
    run([str(python), "-m", "nebulith", "--version"])


def write_constraints(uv: str, path: Path) -> None:
    exported = run(
        [
            uv,
            "export",
            "--frozen",
            "--package",
            "nebulith",
            "--extra",
            "engine",
            "--no-dev",
            "--no-emit-workspace",
            "--no-hashes",
            "--no-annotate",
            "--no-header",
        ],
        capture=True,
    )
    lines = [
        LOCAL_VERSION.sub(r"\1", line)
        for line in exported.splitlines()
        if line and not line.startswith(("#", "-"))
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def prune(root: Path) -> list[str]:
    removed: list[str] = []
    for relative in PRUNED:
        path = root / relative
        if path.is_dir():
            shutil.rmtree(path)
        elif path.is_file():
            path.unlink()
        else:
            continue
        removed.append(relative)
    return removed


def describe(python: Path, removed: list[str]) -> dict[str, object]:
    probe = (
        "import json, platform, importlib.metadata as m; "
        "print(json.dumps({'python': platform.python_version(), "
        "'nebulith': m.version('nebulith'), "
        "'packages': {d.metadata['Name']: d.version for d in m.distributions()}}))"
    )
    found = json.loads(run([str(python), "-c", probe], capture=True))
    return found | {"removed": removed}


def run(command: list[str], *, capture: bool = False) -> str:
    print("$", " ".join(command), flush=True)
    completed = subprocess.run(command, check=True, text=True, capture_output=capture)  # noqa: S603
    return completed.stdout if capture else ""


if __name__ == "__main__":
    sys.exit(main())
