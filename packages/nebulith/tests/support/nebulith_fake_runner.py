import argparse
import os
import sys
import time
from pathlib import Path

from nebulith.common.runs import RunDirectory
from nebulith.events import EventType, EventWriter
from nebulith.spec import load_spec

CRASH_EXIT_CODE = 3


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    directory = RunDirectory(parser.parse_args().run_dir)
    behaviour = load_spec(directory.spec).metadata.name
    with EventWriter(directory.events) as events:
        events.emit(EventType.RUN_STARTED, {"pid": os.getpid()})
        if behaviour == "crash":
            return CRASH_EXIT_CODE
        if behaviour == "hang":
            time.sleep(600)
            return 0
        events.emit(EventType.TRAIN_STARTED, {"max_steps": 3})
        for step in range(1, 4):
            events.emit(EventType.METRIC, {"loss": 1.0 / step}, step=step)
        events.emit(EventType.RUN_FINISHED, {"global_step": 3})
    return 0


if __name__ == "__main__":
    sys.exit(main())
