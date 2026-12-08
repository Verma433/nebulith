import importlib.metadata
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from packaging.requirements import Requirement

from nebulith.protocol import EngineStatus, HardwareSnapshot, TorchBuild
from nebulith.provision.torch_builds import recommend

UV_ENV = "NEBULITH_UV"
CONSTRAINTS_ENV = "NEBULITH_ENGINE_CONSTRAINTS"
ENGINE_EXTRA = "engine"
TORCH_FAMILY = frozenset({"torch", "torchvision"})


def engine_requirements() -> list[Requirement]:
    """The `engine` extra of the installed Nebulith, with markers evaluated for this platform."""
    declared = importlib.metadata.requires("nebulith") or []
    found: list[Requirement] = []
    for line in declared:
        requirement = Requirement(line)
        marker = requirement.marker
        if marker is None or not marker.evaluate({"extra": ENGINE_EXTRA}):
            continue
        if marker.evaluate({"extra": ""}):
            continue
        requirement.marker = None
        found.append(requirement)
    return found


def engine_status(snapshot: HardwareSnapshot) -> EngineStatus:
    packages = {req.name: installed_version(req.name) for req in engine_requirements()}
    torch = packages.get("torch")
    return EngineStatus(
        ready=bool(packages) and all(packages.values()),
        torch=torch,
        variant=torch.split("+", 1)[1] if torch and "+" in torch else None,
        packages=packages,
        recommended=recommend(snapshot),
    )


def installed_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def find_uv() -> str | None:
    configured = os.environ.get(UV_ENV)
    if configured and Path(configured).is_file():
        return configured
    return shutil.which("uv")


def find_constraints() -> Path | None:
    configured = os.environ.get(CONSTRAINTS_ENV)
    return Path(configured) if configured and Path(configured).is_file() else None


def install_plan(
    build: TorchBuild,
    *,
    python: str = sys.executable,
    uv: str | None = None,
    wheelhouse: Path | None = None,
    constraints: Path | None = None,
) -> list[list[str]]:
    """Commands that install PyTorch and torchvision from their variant index, then the rest.

    `constraints` pins every package to the versions a release was tested with.
    """
    installer = (
        [uv, "pip", "install", "--python", python] if uv else [python, "-m", "pip", "install"]
    )
    if constraints is not None:
        installer += ["--constraint", str(constraints)]
    requirements = engine_requirements()
    torch = [str(req) for req in requirements if req.name in TORCH_FAMILY]
    others = [str(req) for req in requirements if req.name not in TORCH_FAMILY]
    if wheelhouse is not None:
        offline = ["--no-index", "--find-links", str(wheelhouse)]
        return [[*installer, *torch, *offline], [*installer, *others, *offline]]
    torch_source = ["--index-url", build.index_url] if build.index_url else []
    return [[*installer, *torch, *torch_source], [*installer, *others]]


def run_install(plan: Sequence[Sequence[str]], log: TextIO) -> int:
    for command in plan:
        log.write(f"$ {' '.join(command)}\n")
        log.flush()
        completed = subprocess.run(  # noqa: S603 - commands built by install_plan
            list(command),
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
            env=os.environ | {"PYTHONUTF8": "1"},
        )
        if completed.returncode != 0:
            log.write(f"exited with code {completed.returncode}\n")
            return completed.returncode
    log.write("The training engine is installed.\n")
    return 0
