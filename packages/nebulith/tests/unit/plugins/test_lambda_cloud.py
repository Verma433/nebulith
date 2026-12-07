import json
from typing import Any

import httpx
import pytest

from nebulith.plugins import (
    CloudProviderError,
    Group,
    InstanceRequest,
    InstanceState,
    installed,
    load,
)
from nebulith.plugins.providers.lambda_cloud import LambdaCloud, LambdaCloudOptions

PUBLIC_KEY = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIExampleKey nebulith"
OPTIONS = LambdaCloudOptions(
    region="us-east-1",
    instance_type="gpu_1x_a100",
    image_family="lambda-stack-24-04",
    file_systems=["runs"],
)


def _error(status: int, code: str, message: str) -> httpx.Response:
    return httpx.Response(status, json={"error": {"code": code, "message": message}})


class FakeApi:
    """Lambda Cloud's API v1 as its reference documents it, for one account."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, Any]] = []
        self.keys: list[dict[str, str]] = []
        self.instance: dict[str, Any] = {"id": "inst-1", "status": "booting"}
        self.capacity = True

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body: dict[str, Any] = json.loads(request.content) if request.content else {}
        path = request.url.path.removeprefix("/api/v1")
        self.calls.append((request.method, path, body))
        if request.headers.get("Authorization") != "Bearer secret":
            return _error(401, "global/invalid-api-key", "API key was invalid")
        match request.method, path:
            case "GET", "/ssh-keys":
                return httpx.Response(200, json={"data": self.keys})
            case "POST", "/ssh-keys":
                self.keys.append({"id": f"key-{len(self.keys)}", **body})
                return httpx.Response(200, json={"data": self.keys[-1]})
            case "POST", "/instance-operations/launch":
                if not self.capacity:
                    return _error(
                        400,
                        "instance-operations/launch/insufficient-capacity",
                        "Not enough capacity to fulfill launch request.",
                    )
                return httpx.Response(200, json={"data": {"instance_ids": ["inst-1"]}})
            case "GET", "/instances/inst-1":
                return httpx.Response(200, json={"data": self.instance})
            case "POST", "/instance-operations/terminate" if body["instance_ids"] == ["inst-1"]:
                return httpx.Response(200, json={"data": {"terminated_instances": []}})
            case _:
                return _error(404, "global/object-does-not-exist", "Specified instance not found")


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> FakeApi:
    monkeypatch.setenv("LAMBDA_API_KEY", "secret")
    return FakeApi()


@pytest.fixture
def provider(api: FakeApi) -> LambdaCloud:
    lambda_cloud = LambdaCloud()
    lambda_cloud.transport = httpx.MockTransport(api)
    return lambda_cloud


def _request(name: str = "nebulith-gpu-20261207120000") -> InstanceRequest:
    return InstanceRequest(target="gpu", name=name, ssh_public_key=PUBLIC_KEY, options=OPTIONS)


def test_launch_registers_the_key_once_and_requests_the_instance(
    api: FakeApi, provider: LambdaCloud
) -> None:
    first = provider.launch(_request())
    provider.launch(_request("nebulith-gpu-20261207130000"))

    assert (first.id, first.state, first.user) == ("inst-1", InstanceState.PENDING, "ubuntu")
    (key,) = api.keys
    assert key["public_key"] == PUBLIC_KEY
    assert key["name"].startswith("nebulith-gpu-")
    launches = [body for method, path, body in api.calls if path == "/instance-operations/launch"]
    assert launches[0] == {
        "region_name": "us-east-1",
        "instance_type_name": "gpu_1x_a100",
        "name": "nebulith-gpu-20261207120000",
        "file_system_names": ["runs"],
        "image": {"family": "lambda-stack-24-04"},
        "ssh_key_names": [key["name"]],
    }


@pytest.mark.parametrize(
    ("instance", "expected"),
    [
        ({"status": "booting"}, (InstanceState.PENDING, None, "booting")),
        ({"status": "active"}, (InstanceState.PENDING, None, "active")),
        ({"status": "active", "ip": "198.51.100.7"}, (InstanceState.RUNNING, "198.51.100.7", None)),
        ({"status": "unhealthy", "ip": "198.51.100.7"}, (InstanceState.PENDING, None, "unhealthy")),
        ({"status": "preempted"}, (InstanceState.TERMINATED, None, "the instance is preempted")),
        ({"status": "terminated"}, (InstanceState.TERMINATED, None, "the instance is terminated")),
    ],
)
def test_instance_states_follow_lambda_statuses(
    api: FakeApi,
    provider: LambdaCloud,
    instance: dict[str, Any],
    expected: tuple[InstanceState, str | None, str | None],
) -> None:
    api.instance = {"id": "inst-1", "instance_type": {"price_cents_per_hour": 129}} | instance

    described = provider.describe("inst-1", OPTIONS)

    assert (described.state, described.host, described.message) == expected
    assert described.hourly_price == 1.29
    assert described.user == "ubuntu"


def test_a_missing_instance_is_terminated(provider: LambdaCloud) -> None:
    described = provider.describe("inst-404", OPTIONS)
    assert described.state is InstanceState.TERMINATED


def test_terminate_names_the_instance_and_ignores_missing_ones(
    api: FakeApi, provider: LambdaCloud
) -> None:
    provider.terminate("inst-1", OPTIONS)
    provider.terminate("inst-404", OPTIONS)

    terminations = [body for _, path, body in api.calls if path.endswith("/terminate")]
    assert terminations == [{"instance_ids": ["inst-1"]}, {"instance_ids": ["inst-404"]}]


def test_refusals_carry_lambdas_message_and_code(api: FakeApi, provider: LambdaCloud) -> None:
    api.capacity = False

    with pytest.raises(CloudProviderError) as raised:
        provider.launch(_request())

    assert str(raised.value) == (
        "Lambda Cloud refused the request: Not enough capacity to fulfill launch request. "
        "(instance-operations/launch/insufficient-capacity)"
    )


def test_the_api_key_comes_from_the_environment(
    provider: LambdaCloud, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LAMBDA_API_KEY")
    with pytest.raises(CloudProviderError, match="set LAMBDA_API_KEY"):
        provider.describe("inst-1", OPTIONS)
    monkeypatch.setenv("LAMBDA_API_KEY", "wrong")
    with pytest.raises(CloudProviderError, match="global/invalid-api-key"):
        provider.describe("inst-1", OPTIONS)


def test_lambda_cloud_is_a_built_in_provider() -> None:
    assert isinstance(load(Group.PROVIDERS, "lambda-cloud"), LambdaCloud)
    (info,) = [p for p in installed() if p.group is Group.PROVIDERS and p.name == "lambda-cloud"]
    assert info.builtin
    assert info.error is None
