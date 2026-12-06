import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from nebulith.cli.app import app

__all__ = ["app"]
