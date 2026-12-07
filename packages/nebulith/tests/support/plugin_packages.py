"""Plugin packages and engine stand-ins that tests make importable without installing them."""

import shutil
import tomllib
from pathlib import Path

EXAMPLE_PLUGINS = Path(__file__).parents[4] / "examples" / "plugins" / "nebulith-example-plugins"

TORCHTITAN_TRAIN = """
import logging
import sys
import tomllib
from pathlib import Path

if __name__ == "__main__":
    arguments = sys.argv[1:]
    path = Path(arguments[arguments.index("--job.config_file") + 1])
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    steps = config["training"]["steps"]
    folder = Path(config["job"]["dump_folder"]) / config["checkpoint"]["folder"]
    for step in range(1, steps + 1):
        if step == 1 or step % config["metrics"]["log_freq"] == 0:
            logger.info(
                f"\\x1b[31mstep: {step:2}  \\x1b[32mloss: {8 - step * 0.5:7.4f}  "
                "grad_norm:  1.2000  memory:  1.50GiB(5.00%)  tps: 1,234  tflops: 2.50  "
                "mfu: 1.00%\\x1b[39m"
            )
        if step % config["checkpoint"]["interval"] == 0 or step == steps:
            saved = folder / f"step-{step}"
            saved.mkdir(parents=True, exist_ok=True)
            (saved / "model.pt").write_bytes(b"0" * 100)
"""

MEGATRON_PRETRAIN = """
import json
import sys
from pathlib import Path

def value(name):
    return sys.argv[sys.argv.index(name) + 1]

if __name__ == "__main__":
    save = Path(value("--save"))
    save.mkdir(parents=True, exist_ok=True)
    (save.parent / "megatron-arguments.json").write_text(json.dumps(sys.argv[1:]))
    iterations = int(value("--train-iters"))
    for iteration in range(1, iterations + 1):
        if iteration % int(value("--log-interval")) == 0:
            print(
                f" [2026-12-07 10:00:00] iteration {iteration:8d}/{iterations:8d} | "
                "consumed samples: 8 | elapsed time per iteration (ms): 12.5 | "
                "learning rate: 1.000000E-04 | global batch size:     4 | "
                f"lm loss: {7.5 - iteration * 0.25:.6E} | loss scale: 1.0 | grad norm: 1.234 | "
                "number of skipped iterations:   0 |"
            )
        if iteration % int(value("--save-interval")) == 0 or iteration == iterations:
            folder = save / f"iter_{iteration:07d}"
            folder.mkdir(exist_ok=True)
            (folder / "model_optim_rng.pt").write_bytes(b"0" * 100)
            (save / "latest_checkpointed_iteration.txt").write_text(str(iteration))
"""


def install_example_plugins(directory: Path) -> Path:
    """Copies the example plugin package into a folder, with the metadata that registers it."""
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        EXAMPLE_PLUGINS / "src" / "nebulith_example_plugins",
        directory / "nebulith_example_plugins",
        dirs_exist_ok=True,
    )
    project = tomllib.loads((EXAMPLE_PLUGINS / "pyproject.toml").read_text(encoding="utf-8"))
    metadata = directory / "nebulith_example_plugins-1.0.0.dist-info"
    metadata.mkdir(exist_ok=True)
    (metadata / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: nebulith-example-plugins\nVersion: 1.0.0\n",
        encoding="utf-8",
    )
    sections = [
        f"[{group}]\n" + "".join(f"{name} = {target}\n" for name, target in entries.items())
        for group, entries in project["project"]["entry-points"].items()
    ]
    (metadata / "entry_points.txt").write_text("\n".join(sections), encoding="utf-8")
    return directory


def install_engine_stubs(directory: Path) -> tuple[Path, Path]:
    """A torchtitan package and a Megatron-LM checkout that log and save like the real ones."""
    package = directory / "torchtitan"
    package.mkdir(parents=True, exist_ok=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "train.py").write_text(TORCHTITAN_TRAIN, encoding="utf-8")
    megatron = directory / "Megatron-LM"
    megatron.mkdir(exist_ok=True)
    (megatron / "pretrain_gpt.py").write_text(MEGATRON_PRETRAIN, encoding="utf-8")
    return directory, megatron
