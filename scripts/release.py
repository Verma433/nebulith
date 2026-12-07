"""Build a Nebulith release into dist/release/<version>/ (ADR-0013).

Builds the Python wheel and source distribution, the bundled desktop runtime and the Windows
installers, then writes CycloneDX SBOMs for the Python, JavaScript and Rust dependencies and a
SHA256SUMS file covering every artifact.

Signing uses the publisher's Authenticode certificate when NEBULITH_SIGN_THUMBPRINT names one
in the Windows certificate store; otherwise the installers are built unsigned.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
import uuid
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "packages" / "nebulith"
DESKTOP = ROOT / "apps" / "desktop"
TAURI = DESKTOP / "src-tauri"
RUNTIME = ROOT / "dist" / "desktop-runtime"
CHART = ROOT / "deploy" / "helm" / "nebulith" / "Chart.yaml"
DOCKERFILE = ROOT / "Dockerfile"
BUNDLES = ("nsis", "msi")
SIGN_ENV = "NEBULITH_SIGN_THUMBPRINT"
TIMESTAMP_URL = "http://timestamp.digicert.com"
CHECKSUMS = "SHA256SUMS"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-installer", action="store_true", help="Build only the Python artifacts."
    )
    args = parser.parse_args()

    version = package_version()
    out = ROOT / "dist" / "release" / version
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    run(["uv", "build", "--package", "nebulith", "--out-dir", str(out)])
    (out / ".gitignore").unlink(missing_ok=True)
    signed = False
    if not args.skip_installer:
        wheel = next(out.glob("nebulith-*.whl"))
        run([sys.executable, str(ROOT / "scripts" / "desktop_runtime.py"), "--wheel", str(wheel)])
        signed = build_installers(version, out)

    write_sboms(out, version)
    write_checksums(out)
    summary = {
        "version": version,
        "signed": signed,
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "artifacts": sorted(path.name for path in out.iterdir()),
    }
    print(json.dumps(summary, indent=2))
    if not args.skip_installer and not signed:
        print(f"The installers are unsigned; set {SIGN_ENV} to sign them.", file=sys.stderr)
    return 0


def package_version() -> str:
    project = tomllib.loads((PACKAGE / "pyproject.toml").read_text(encoding="utf-8"))
    version: str = project["project"]["version"]
    tauri = json.loads((TAURI / "tauri.conf.json").read_text(encoding="utf-8"))
    mismatches = [
        f"{name} has version {found}"
        for name, found in (
            ("tauri.conf.json", tauri["version"]),
            *declared_versions(),
        )
        if found != version
    ]
    if mismatches:
        sys.exit(f"the package has version {version}, but " + "; ".join(mismatches))
    return version


def declared_versions() -> list[tuple[str, str | None]]:
    """Versions the Helm chart and the container image declare for the release."""
    chart = CHART.read_text(encoding="utf-8")
    dockerfile = DOCKERFILE.read_text(encoding="utf-8")
    return [
        ("Chart.yaml version", _match(r'(?m)^version:\s*"?([^"\s]+)', chart)),
        ("Chart.yaml appVersion", _match(r'(?m)^appVersion:\s*"?([^"\s]+)', chart)),
        ("Dockerfile", _match(r'org\.opencontainers\.image\.version="([^"]+)"', dockerfile)),
    ]


def _match(pattern: str, text: str) -> str | None:
    found = re.search(pattern, text)
    return found.group(1) if found else None


def build_installers(version: str, out: Path) -> bool:
    thumbprint = os.environ.get(SIGN_ENV)
    command = ["pnpm", "--filter", "@nebulith/desktop", "build:release"]
    if thumbprint:
        signing = {
            "bundle": {
                "windows": {
                    "certificateThumbprint": thumbprint,
                    "digestAlgorithm": "sha256",
                    "timestampUrl": TIMESTAMP_URL,
                }
            }
        }
        command += ["--", "--config", json.dumps(signing)]
    run(command)
    for kind in BUNDLES:
        for artifact in (TAURI / "target" / "release" / "bundle" / kind).glob(f"*{version}*"):
            if artifact.is_file():
                shutil.copy2(artifact, out / artifact.name)
    return thumbprint is not None


def write_sboms(out: Path, version: str) -> None:
    python = run(
        [
            "uv",
            "export",
            "--frozen",
            "--format",
            "cyclonedx1.5",
            "--preview-features",
            "sbom-export",
            "--all-packages",
            "--all-extras",
            "--no-dev",
        ],
        capture=True,
    )
    (out / f"nebulith-{version}-python.cdx.json").write_text(python, encoding="utf-8")
    javascript = run(["pnpm", "sbom", "--sbom-format", "cyclonedx", "--prod"], capture=True)
    (out / f"nebulith-{version}-javascript.cdx.json").write_text(javascript, encoding="utf-8")
    rust = rust_sbom(version)
    (out / f"nebulith-{version}-rust.cdx.json").write_text(
        json.dumps(rust, indent=2) + "\n", encoding="utf-8"
    )


def rust_sbom(version: str) -> dict[str, object]:
    metadata = json.loads(
        run(
            [
                "cargo",
                "metadata",
                "--format-version",
                "1",
                "--locked",
                "--manifest-path",
                str(TAURI / "Cargo.toml"),
                "--filter-platform",
                "x86_64-pc-windows-msvc",
            ],
            capture=True,
        )
    )
    resolved = {node["id"] for node in metadata["resolve"]["nodes"]}
    workspace = set(metadata["workspace_members"])
    components = [
        {
            "type": "library",
            "bom-ref": package["id"],
            "name": package["name"],
            "version": package["version"],
            "purl": f"pkg:cargo/{package['name']}@{package['version']}",
            **({"licenses": [{"expression": package["license"]}]} if package["license"] else {}),
        }
        for package in sorted(
            metadata["packages"], key=lambda item: (item["name"], item["version"])
        )
        if package["id"] in resolved and package["id"] not in workspace
    ]
    return {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "serialNumber": f"urn:uuid:{uuid.uuid4()}",
        "version": 1,
        "metadata": {
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "tools": [{"name": "nebulith scripts/release.py"}],
            "component": {"type": "application", "name": "nebulith-desktop", "version": version},
        },
        "components": components,
    }


def write_checksums(out: Path) -> None:
    lines = [
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}"
        for path in sorted(out.iterdir())
        if path.is_file() and path.name != CHECKSUMS
    ]
    (out / CHECKSUMS).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def run(command: list[str], *, capture: bool = False) -> str:
    print("$", " ".join(command), flush=True, file=sys.stderr)
    executable = shutil.which(command[0]) or command[0]
    completed = subprocess.run(  # noqa: S603
        [executable, *command[1:]],
        check=True,
        text=True,
        encoding="utf-8",
        capture_output=capture,
        cwd=ROOT,
    )
    return completed.stdout if capture else ""


if __name__ == "__main__":
    sys.exit(main())
