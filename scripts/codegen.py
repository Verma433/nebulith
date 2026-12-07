"""Write the web UI's API and job spec contracts from the Python source.

Run with --check to fail when the committed files are out of date.
"""

import argparse
import json
import sys
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

from nebulith.server.openapi import openapi_document
from nebulith.spec import job_spec_schema

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / "apps" / "web" / "src" / "lib"
PYPROJECT = ROOT / "packages" / "nebulith" / "pyproject.toml"


def api_document() -> dict[str, Any]:
    """The OpenAPI document, versioned from pyproject.toml rather than the installed metadata."""
    document = openapi_document()
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    document["info"]["version"] = project["project"]["version"]
    return document


OUTPUTS: dict[Path, Callable[[], dict[str, Any]]] = {
    LIB / "api" / "openapi.json": api_document,
    LIB / "spec" / "job-spec.schema.json": job_spec_schema,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Only report stale files.")
    check = parser.parse_args().check
    stale: list[Path] = []
    for path, build in OUTPUTS.items():
        text = json.dumps(build(), indent=2, ensure_ascii=False) + "\n"
        current = path.read_text(encoding="utf-8") if path.is_file() else None
        if current == text:
            continue
        stale.append(path)
        if not check:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
    for path in stale:
        print(f"{'stale' if check else 'wrote'} {path.relative_to(LIB.parents[3]).as_posix()}")
    return 1 if check and stale else 0


if __name__ == "__main__":
    sys.exit(main())
