"""Write the web UI's API and job spec contracts from the Python source.

Run with --check to fail when the committed files are out of date.
"""

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from nebulith.server.openapi import openapi_document
from nebulith.spec import job_spec_schema

LIB = Path(__file__).resolve().parents[1] / "apps" / "web" / "src" / "lib"
OUTPUTS: dict[Path, Callable[[], dict[str, Any]]] = {
    LIB / "api" / "openapi.json": openapi_document,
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
