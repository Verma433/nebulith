import asyncio
import base64
import json
import os
import shutil
import subprocess
import sys
import threading
import warnings
from collections.abc import Callable, Iterator
from copy import deepcopy
from datetime import UTC, datetime
from itertools import count
from pathlib import Path
from typing import Any

import pytest

from nebulith.hardware import (
    Accelerator,
    CpuInfo,
    GpuInfo,
    HardwareSnapshot,
    MemoryInfo,
    ModelProfile,
)
from nebulith.hardware.nvml import probe_nvidia
from nebulith.spec import TrainingJob, parse_spec, resolve_paths

GIB = 1024**3

LLAMA3_8B_CONFIG: dict[str, Any] = {
    "model_type": "llama",
    "hidden_size": 4096,
    "intermediate_size": 14336,
    "num_hidden_layers": 32,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "vocab_size": 128256,
    "tie_word_embeddings": False,
}


REMOTE_ENV = "NEBULITH_TEST_REMOTE"
WSL_DISTRO = os.environ.get("NEBULITH_TEST_WSL_DISTRO", "Ubuntu")
WSL_HOME = "/tmp/nebulith-remote-test"  # noqa: S108
_DATABASES = count()


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--postgres",
        action="store_true",
        help="Run the server tests against PostgreSQL (started with pgserver) instead of SQLite.",
    )


@pytest.fixture(scope="session")
def postgres_server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Any]:
    pgserver = pytest.importorskip("pgserver")
    server = pgserver.get_server(tmp_path_factory.mktemp("postgres"), cleanup_mode="stop")
    yield server
    server.cleanup()


@pytest.fixture
def postgres_url(postgres_server: Any) -> str:
    """A fresh, empty PostgreSQL database for one test."""
    asyncpg = pytest.importorskip("asyncpg")
    name = f"nebulith_{os.getpid()}_{next(_DATABASES)}"

    async def create() -> None:
        connection = await asyncpg.connect(postgres_server.get_uri())
        try:
            await connection.execute(f"CREATE DATABASE {name}")
        finally:
            await connection.close()

    asyncio.run(create())
    uri: str = postgres_server.get_uri(name)
    return uri


@pytest.fixture
def database_url(request: pytest.FixtureRequest) -> str | None:
    """The database server tests use: SQLite by default, PostgreSQL with --postgres."""
    if request.config.getoption("--postgres"):
        url: str = request.getfixturevalue("postgres_url")
        return url
    return None


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    needs_gpu = any("gpu" in item.keywords for item in items)
    has_gpu = needs_gpu and bool(probe_nvidia().gpus)
    wants_remote = bool(os.environ.get(REMOTE_ENV))
    for item in items:
        if "gpu" in item.keywords and not has_gpu:
            item.add_marker(pytest.mark.skip(reason="no NVIDIA GPU detected"))
        if "remote" in item.keywords and not wants_remote:
            item.add_marker(pytest.mark.skip(reason=f"{REMOTE_ENV} is not set"))


@pytest.fixture
def spec_data() -> dict[str, Any]:
    return {
        "apiVersion": "nebulith/v1",
        "kind": "TrainingJob",
        "metadata": {"name": "test-run"},
        "model": {"source": "hf", "id": "org/model"},
        "data": {"schema": "chat", "train": [{"path": "train.jsonl", "format": "jsonl"}]},
    }


@pytest.fixture
def job(spec_data: dict[str, Any]) -> TrainingJob:
    return parse_spec(spec_data)


@pytest.fixture
def llama3_8b() -> ModelProfile:
    return ModelProfile.from_config(LLAMA3_8B_CONFIG)


def make_snapshot(
    *,
    gpus: int = 1,
    gpu_memory_gib: float = 24,
    compute_capability: tuple[int, int] = (8, 9),
    os_name: str = "Linux",
) -> HardwareSnapshot:
    return HardwareSnapshot(
        hostname="test-host",
        os=os_name,
        os_version="test",
        python_version="3.12.0",
        cpu=CpuInfo(name="Test CPU", architecture="x86_64", physical_cores=8, logical_cores=16),
        memory=MemoryInfo(total_bytes=64 * GIB, available_bytes=48 * GIB),
        disks=[],
        gpus=[
            GpuInfo(
                index=index,
                name="Test GPU",
                accelerator=Accelerator.CUDA,
                memory_total_bytes=int(gpu_memory_gib * GIB),
                compute_capability=compute_capability,
            )
            for index in range(gpus)
        ],
        captured_at=datetime.now(UTC),
    )


@pytest.fixture
def snapshot() -> Callable[..., HardwareSnapshot]:
    return make_snapshot


SUPPORT = Path(__file__).parent / "support"
FAKE_RUNNER = "nebulith_fake_runner"


@pytest.fixture
def fake_runner_path(monkeypatch: pytest.MonkeyPatch) -> None:
    existing = os.environ.get("PYTHONPATH")
    paths = [str(SUPPORT), *([existing] if existing else [])]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(paths))


@pytest.fixture
def runnable_spec(spec_data: dict[str, Any], tmp_path: Path) -> Callable[[str], dict[str, Any]]:
    def build(behaviour: str) -> dict[str, Any]:
        data = deepcopy(spec_data)
        data["metadata"]["name"] = behaviour
        data["data"]["train"][0]["path"] = str(tmp_path / "train.jsonl")
        data["resources"] = {"gpus_per_node": 0}
        return data

    return build


EXAMPLES = Path(__file__).parents[3] / "examples"
CHAT_TEMPLATE = (
    "{% for message in messages %}{{ message['role'] }}: {{ message['content'] }}\n"
    "{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"
)
TINY_LLAMA = {
    "model_type": "llama",
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "vocab_size": 512,
    "max_position_embeddings": 128,
    "tie_word_embeddings": True,
}


def _example_rows(name: str) -> list[dict[str, Any]]:
    lines = (EXAMPLES / "datasets" / name).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


@pytest.fixture(scope="session")
def offline_tokenizer(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers  # noqa: PLC0415
    from transformers import PreTrainedTokenizerFast  # noqa: PLC0415

    corpus = [row["text"] for row in _example_rows("tiny-text.jsonl")]
    corpus += [m["content"] for row in _example_rows("tiny-chat.jsonl") for m in row["messages"]]
    tokenizer = Tokenizer(models.WordLevel(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.train_from_iterator(
        [*corpus, CHAT_TEMPLATE, "system user assistant :"],
        trainers.WordLevelTrainer(special_tokens=["[UNK]", "[PAD]", "</s>"]),
    )
    wrapped = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]", eos_token="</s>"
    )
    wrapped.chat_template = CHAT_TEMPLATE
    directory = tmp_path_factory.mktemp("tokenizer")
    wrapped.save_pretrained(directory)
    return directory


@pytest.fixture
def tiny_job(offline_tokenizer: Path) -> Callable[[dict[str, Any], str], TrainingJob]:
    def build(data: dict[str, Any], name: str) -> TrainingJob:
        job = parse_spec(
            {
                "apiVersion": "nebulith/v1",
                "kind": "TrainingJob",
                "metadata": {"name": f"tiny-{name}"},
                "model": {"source": "config", "dtype": "float32", "config": TINY_LLAMA},
                "tokenizer": {"path": str(offline_tokenizer)},
                "data": data,
                "training": {
                    "objective": "pretrain",
                    "adapter": {"type": "none"},
                    "hyperparameters": {
                        "max_steps": 4,
                        "learning_rate": 1e-3,
                        "per_device_batch_size": 4,
                        "optimizer": "adamw_torch",
                    },
                    "precision": "fp32",
                    "memory": {"gradient_checkpointing": False},
                },
                "resources": {"target": "local", "gpus_per_node": 0},
                "tracking": {"log_every": 1},
            }
        )
        return resolve_paths(job, EXAMPLES / "specs")

    return build


ShellCommand = Callable[[str], list[str]]


class SshTestServer:
    """An SSH server on 127.0.0.1 that runs each command in a local Linux shell.

    It accepts any client without authentication and allows local port forwarding, so the SSH
    connector's bootstrap and tunnel run against it as against a real host.
    """

    def __init__(self, shell: ShellCommand, host_key: Any = None) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import asyncssh  # noqa: PLC0415

        self._asyncssh = asyncssh
        self._shell = shell
        self.host_key = host_key or asyncssh.generate_private_key("ssh-ed25519")
        self.port = 0
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._server: Any = None

    def __enter__(self) -> "SshTestServer":
        self._thread.start()
        future = asyncio.run_coroutine_threadsafe(self._start(), self._loop)
        self._server = future.result(timeout=30)
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    def __exit__(self, *_exc: object) -> None:
        async def stop() -> None:
            self._server.close()
            await self._server.wait_closed()

        asyncio.run_coroutine_threadsafe(stop(), self._loop).result(timeout=30)
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=10)

    @property
    def fingerprint(self) -> str:
        return self.host_key.get_fingerprint("sha256")

    async def _start(self) -> Any:
        asyncssh = self._asyncssh

        class Server(asyncssh.SSHServer):
            def begin_auth(self, username: str) -> bool:
                return False

            def connection_requested(
                self, dest_host: str, dest_port: int, orig_host: str, orig_port: int
            ) -> bool:
                del dest_host, dest_port, orig_host, orig_port
                return True

        return await asyncssh.create_server(
            Server,
            "127.0.0.1",
            0,
            server_host_keys=[self.host_key],
            process_factory=self._handle,
            encoding=None,
        )

    async def _handle(self, process: Any) -> None:
        local = await asyncio.create_subprocess_exec(
            *self._shell(process.command or "true"),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        await process.redirect(stdin=local.stdin, stdout=local.stdout, stderr=local.stderr)
        process.exit(await local.wait())
        await process.wait_closed()


def linux_shell(home: str) -> ShellCommand | None:
    """Runs commands in bash with HOME set to a scratch folder: natively or through WSL."""
    if sys.platform == "linux" and shutil.which("bash"):
        return lambda command: ["env", f"HOME={home}", "bash", "-c", command]
    if sys.platform == "win32" and shutil.which("wsl.exe"):

        def through_wsl(command: str) -> list[str]:
            encoded = base64.b64encode(command.encode()).decode()
            script = f'eval "$(echo {encoded} | base64 -d)"'
            return ["wsl.exe", "-d", WSL_DISTRO, "-e", "env", f"HOME={home}", "bash", "-c", script]

        return through_wsl
    return None


@pytest.fixture
def ssh_server() -> Iterator[Callable[..., SshTestServer]]:
    servers: list[SshTestServer] = []

    def start(shell: ShellCommand | None = None, host_key: Any = None) -> SshTestServer:
        server = SshTestServer(shell or (lambda _command: ["true"]), host_key)
        servers.append(server.__enter__())
        return server

    yield start
    for server in servers:
        server.__exit__()


@pytest.fixture
def remote_home(tmp_path: Path) -> Iterator[tuple[ShellCommand, str]]:
    """A Linux shell whose home folder is private to the test run, kept alive while it runs."""
    home = str(tmp_path / "home") if sys.platform == "linux" else WSL_HOME
    shell = linux_shell(home)
    if shell is None:
        pytest.skip("remote tests need bash on Linux or WSL on Windows")
    keepalive = None
    if sys.platform == "win32":
        keepalive = subprocess.Popen(shell("sleep infinity"))  # noqa: S603
    stop_agents = shell(f'pkill -f "{home}/[.]nebulith/runs"; true')
    subprocess.run(stop_agents, check=False)  # noqa: S603
    subprocess.run(shell(f'mkdir -p "{home}" && rm -rf "{home}/.nebulith"'), check=True)  # noqa: S603
    try:
        yield shell, home
    finally:
        subprocess.run(stop_agents, check=False)  # noqa: S603
        if keepalive is not None:
            keepalive.kill()


@pytest.fixture
def bash() -> tuple[ShellCommand, str]:
    """A Linux shell and a scratch folder in it: natively, or in WSL on Windows."""
    base = "/tmp/nebulith-shell-test"  # noqa: S108
    shell = linux_shell(base)
    if shell is None:
        pytest.skip("needs bash on Linux or WSL on Windows")
    subprocess.run(shell(f'rm -rf "{base}" && mkdir -p "{base}"'), check=True)  # noqa: S603
    return shell, base


@pytest.fixture
def example_plugins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """The example plugin package, importable here and in the runs this test starts."""
    from plugin_packages import install_example_plugins  # noqa: PLC0415

    from nebulith.plugins import refresh  # noqa: PLC0415

    folder = install_example_plugins(tmp_path / "site")
    monkeypatch.syspath_prepend(str(folder))
    existing = os.environ.get("PYTHONPATH")
    monkeypatch.setenv(
        "PYTHONPATH", os.pathsep.join([str(folder), *([existing] if existing else [])])
    )
    refresh()
    yield folder
    refresh()
