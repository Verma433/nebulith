from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from nebulith.events import EventTail, EventType, EventWriter, read_events


def test_writer_numbers_events_and_marks_terminal(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    with EventWriter(path) as writer:
        writer.emit(EventType.RUN_STARTED)
        writer.emit(EventType.METRIC, {"loss": 1.5}, step=3)
        finished = writer.write(EventType.RUN_FINISHED)

    events = read_events(path)

    assert [event.seq for event in events] == [1, 2, 3]
    assert events[1].step == 3
    assert events[1].data == {"loss": 1.5}
    assert finished.terminal
    assert not events[0].terminal


def test_writer_resumes_sequence_from_existing_log(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    with EventWriter(path) as writer:
        writer.emit(EventType.RUN_STARTED)
        writer.emit(EventType.METRIC)

    with EventWriter(path) as writer:
        resumed = writer.write(EventType.RUN_FAILED)

    assert resumed.seq == 3


def test_read_events_filters_by_sequence(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    with EventWriter(path) as writer:
        for _ in range(4):
            writer.emit(EventType.METRIC)

    assert [event.seq for event in read_events(path, after_seq=2)] == [3, 4]


def test_tail_waits_for_complete_lines(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    with EventWriter(path) as writer:
        line = writer.write(EventType.METRIC, {"loss": 2.0}).model_dump_json()
    path.write_text("", encoding="utf-8")
    tail = EventTail(path)

    with path.open("a", encoding="utf-8") as file:
        file.write(line[:10])
        file.flush()
        assert tail.poll() == []
        file.write(line[10:] + "\n")
        file.flush()

    events = tail.poll()
    assert [event.data for event in events] == [{"loss": 2.0}]
    assert tail.poll() == []


def test_tail_skips_corrupt_lines_and_missing_files(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    tail = EventTail(path)
    assert tail.poll() == []

    with EventWriter(path) as writer:
        writer.emit(EventType.RUN_STARTED)
    with path.open("a", encoding="utf-8") as file:
        file.write("not json\n\n")
    with EventWriter(path) as writer:
        writer.emit(EventType.RUN_FINISHED)

    assert [event.type for event in tail.poll()] == [
        EventType.RUN_STARTED,
        EventType.RUN_FINISHED,
    ]


def test_writer_numbers_concurrent_events_uniquely(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"

    with EventWriter(path) as writer, ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda step: writer.emit(EventType.METRIC, step=step), range(400)))

    assert sorted(event.seq for event in read_events(path)) == list(range(1, 401))
