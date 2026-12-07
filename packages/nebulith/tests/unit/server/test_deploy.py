import json
import re
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import pytest
from ruamel.yaml import YAML

ROOT = Path(__file__).resolve().parents[5]
CHART = ROOT / "deploy" / "helm" / "nebulith"
DOCKERFILE = ROOT / "Dockerfile"
VALUE_REFERENCE = re.compile(r"\.Values((?:\.[A-Za-z_][A-Za-z0-9_]*)+)")


def _yaml(path: Path) -> Any:
    return YAML(typ="safe").load(path.read_text(encoding="utf-8"))


def _has(values: Any, path: list[str]) -> bool:
    for key in path:
        if not isinstance(values, dict) or key not in values:
            return False
        values = values[key]
    return True


def test_the_chart_and_image_carry_one_version() -> None:
    chart = _yaml(CHART / "Chart.yaml")
    label = re.search(
        r'org\.opencontainers\.image\.version="([^"]+)"', DOCKERFILE.read_text("utf-8")
    )

    package = tomllib.loads((ROOT / "packages" / "nebulith" / "pyproject.toml").read_text("utf-8"))
    desktop = json.loads(
        (ROOT / "apps" / "desktop" / "src-tauri" / "tauri.conf.json").read_text("utf-8")
    )

    assert label is not None
    assert chart["version"] == chart["appVersion"] == label[1]
    assert label[1] == package["project"]["version"] == desktop["version"]


def test_every_value_the_templates_use_is_defined() -> None:
    values = _yaml(CHART / "values.yaml")
    missing = sorted(
        {
            f"{template.name}: .Values{reference}"
            for template in (CHART / "templates").rglob("*")
            if template.is_file()
            for reference in VALUE_REFERENCE.findall(template.read_text(encoding="utf-8"))
            if not _has(values, reference.strip(".").split("."))
        }
    )

    assert missing == []


def test_the_deployment_runs_one_hardened_replica() -> None:
    deployment = (CHART / "templates" / "deployment.yaml").read_text(encoding="utf-8")
    values = _yaml(CHART / "values.yaml")

    assert "replicas: 1" in deployment
    assert "type: Recreate" in deployment
    assert "--multi-user" in deployment
    assert values["podSecurityContext"]["runAsNonRoot"] is True
    assert values["securityContext"]["readOnlyRootFilesystem"] is True
    assert values["securityContext"]["allowPrivilegeEscalation"] is False
    assert values["securityContext"]["capabilities"]["drop"] == ["ALL"]


def test_the_image_installs_the_server_extras_from_the_lock_and_runs_unprivileged() -> None:
    dockerfile = DOCKERFILE.read_text(encoding="utf-8")
    extras = tomllib.loads((ROOT / "packages" / "nebulith" / "pyproject.toml").read_text("utf-8"))
    declared = set(extras["project"]["optional-dependencies"])

    installed = set(re.findall(r"--extra (\w+)", dockerfile))
    assert installed == {"server", "sso", "postgres"}
    assert installed <= declared
    assert "--frozen" in dockerfile
    assert "--require-hashes" in dockerfile
    assert "USER 10001:10001" in dockerfile
    assert "NEBULITH_MULTI_USER=1" in dockerfile


@pytest.mark.skipif(shutil.which("helm") is None, reason="helm is not installed")
def test_the_chart_renders_with_postgresql_and_single_sign_on(tmp_path: Path) -> None:
    overrides = tmp_path / "values.yaml"
    overrides.write_text(
        "publicUrl: https://nebulith.example.org\n"
        "database: {url: postgresql://nebulith@db/nebulith}\n"
        "ingress: {enabled: true}\n"
        "auth:\n  config:\n    providers:\n"
        "      - {id: corp, kind: oidc, label: Corp, issuer: https://idp.example.org,"
        " client_id: nebulith}\n",
        encoding="utf-8",
    )
    helm = shutil.which("helm") or "helm"
    lint = subprocess.run(  # noqa: S603 - helm found on PATH
        [helm, "lint", str(CHART), "-f", str(overrides)],
        capture_output=True,
        text=True,
        check=False,
    )
    rendered = subprocess.run(  # noqa: S603 - helm found on PATH
        [helm, "template", "nebulith", str(CHART), "-f", str(overrides)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    documents = [item for item in YAML(typ="safe").load_all(rendered) if item]
    kinds = {item["kind"]: item for item in documents}
    container = kinds["Deployment"]["spec"]["template"]["spec"]["containers"][0]
    auth = YAML(typ="safe").load(kinds["ConfigMap"]["data"]["auth.yaml"])

    assert lint.returncode == 0, lint.stdout + lint.stderr
    assert "--auth-config=/etc/nebulith/auth.yaml" in container["args"]
    assert {"name": "NEBULITH_DATABASE_URL"}.items() <= container["env"][1].items()
    assert auth["public_url"] == "https://nebulith.example.org"
    assert {"Secret", "Service", "Ingress", "PersistentVolumeClaim"} <= set(kinds)
