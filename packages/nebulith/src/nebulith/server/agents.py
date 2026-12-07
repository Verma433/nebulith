from collections.abc import AsyncIterator
from typing import Any

import httpx

from nebulith.protocol import (
    AgentInfo,
    AgentRun,
    CheckpointInfo,
    DatasetInspection,
    DatasetReport,
    DirectoryListing,
    EngineInstall,
    EngineInstallRequest,
    EngineStatus,
    EstimateReport,
    EventPage,
    FileScope,
    GenerationRequest,
    HardwareSnapshot,
    InstalledPlugin,
    LogTail,
    ModelInspection,
    ModelReport,
    RunSubmission,
    RunUsage,
)

REQUEST_TIMEOUT_SECONDS = 30.0
INSPECTION_TIMEOUT_SECONDS = 900.0
HTTP_NO_CONTENT = 204
GENERATION_TIMEOUT = httpx.Timeout(REQUEST_TIMEOUT_SECONDS, read=INSPECTION_TIMEOUT_SECONDS)


class AgentError(RuntimeError):
    pass


class AgentUnavailableError(AgentError):
    pass


class HostKeyUntrustedError(AgentError):
    def __init__(self, host: str, fingerprint: str) -> None:
        self.fingerprint = fingerprint
        super().__init__(f"the host key of {host} is not trusted yet ({fingerprint})")


class HostKeyChangedError(AgentError):
    pass


class AgentRejectedError(AgentError):
    def __init__(self, status_code: int, detail: Any) -> None:
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"agent answered {status_code}: {detail}")


class AgentClient:
    def __init__(self, http: httpx.AsyncClient) -> None:
        self._http = http

    async def info(self) -> AgentInfo:
        return AgentInfo.model_validate(await self._request("GET", "/v1/info"))

    async def hardware(self) -> HardwareSnapshot:
        payload = await self._request("GET", "/v1/hardware", timeout=120)
        return HardwareSnapshot.model_validate(payload)

    async def plugins(self) -> list[InstalledPlugin]:
        payload = await self._request("GET", "/v1/plugins", timeout=120)
        return [InstalledPlugin.model_validate(item) for item in payload]

    async def estimate(self, spec: dict[str, Any]) -> EstimateReport:
        payload = await self._request("POST", "/v1/estimate", json={"spec": spec}, timeout=300)
        return EstimateReport.model_validate(payload)

    async def files(self, path: str | None) -> DirectoryListing:
        params = {"path": path} if path else None
        return DirectoryListing.model_validate(
            await self._request("GET", "/v1/files", params=params)
        )

    async def inspect_dataset(self, request: DatasetInspection) -> DatasetReport:
        payload = await self._request(
            "POST",
            "/v1/datasets/inspect",
            json=request.model_dump(mode="json", by_alias=True, exclude_unset=True),
            timeout=INSPECTION_TIMEOUT_SECONDS,
        )
        return DatasetReport.model_validate(payload)

    async def inspect_model(self, request: ModelInspection) -> ModelReport:
        payload = await self._request(
            "POST",
            "/v1/models/inspect",
            json=request.model_dump(mode="json", by_alias=True, exclude_unset=True),
            timeout=INSPECTION_TIMEOUT_SECONDS,
        )
        return ModelReport.model_validate(payload)

    async def engine(self) -> EngineStatus:
        return EngineStatus.model_validate(await self._request("GET", "/v1/engine", timeout=120))

    async def install_engine(self, request: EngineInstallRequest) -> EngineInstall:
        payload = await self._request(
            "POST", "/v1/engine/install", json=request.model_dump(mode="json")
        )
        return EngineInstall.model_validate(payload)

    async def submit(self, run_id: str, spec: dict[str, Any]) -> AgentRun:
        body = RunSubmission(run_id=run_id, spec=spec).model_dump(mode="json")
        return AgentRun.model_validate(await self._request("POST", "/v1/runs", json=body))

    async def run(self, run_id: str) -> AgentRun:
        return AgentRun.model_validate(await self._request("GET", f"/v1/runs/{run_id}"))

    async def cancel(self, run_id: str) -> AgentRun:
        return AgentRun.model_validate(await self._request("POST", f"/v1/runs/{run_id}/cancel"))

    async def pause(self, run_id: str) -> AgentRun:
        return AgentRun.model_validate(await self._request("POST", f"/v1/runs/{run_id}/pause"))

    async def resume(self, run_id: str) -> AgentRun:
        return AgentRun.model_validate(await self._request("POST", f"/v1/runs/{run_id}/resume"))

    async def usage(self, run_id: str) -> RunUsage:
        return RunUsage.model_validate(await self._request("GET", f"/v1/runs/{run_id}/usage"))

    async def delete_files(self, run_id: str, scope: FileScope) -> RunUsage:
        payload = await self._request(
            "DELETE", f"/v1/runs/{run_id}/files", params={"scope": scope.value}
        )
        return RunUsage.model_validate(payload)

    async def checkpoints(self, run_id: str) -> list[CheckpointInfo]:
        payload = await self._request("GET", f"/v1/runs/{run_id}/checkpoints")
        return [CheckpointInfo.model_validate(item) for item in payload]

    async def generate(self, run_id: str, request: GenerationRequest) -> AsyncIterator[bytes]:
        outgoing = self._http.build_request(
            "POST",
            f"/v1/runs/{run_id}/generate",
            json=request.model_dump(mode="json"),
            timeout=GENERATION_TIMEOUT,
        )
        try:
            response = await self._http.send(outgoing, stream=True)
        except httpx.TransportError as exc:
            raise AgentUnavailableError(f"agent unreachable: {exc!r}") from exc
        if response.is_error:
            await response.aread()
            await response.aclose()
            raise AgentRejectedError(response.status_code, _detail(response))
        return _relay(response)

    async def unload_playground(self) -> None:
        await self._request("POST", "/v1/playground/unload")

    async def events(self, run_id: str, *, after_seq: int, wait: float = 0) -> EventPage:
        payload = await self._request(
            "GET",
            f"/v1/runs/{run_id}/events",
            params={"after_seq": after_seq, "wait": wait},
            timeout=wait + REQUEST_TIMEOUT_SECONDS,
        )
        return EventPage.model_validate(payload)

    async def logs(self, run_id: str, tail_bytes: int) -> LogTail:
        payload = await self._request(
            "GET", f"/v1/runs/{run_id}/logs", params={"tail_bytes": tail_bytes}
        )
        return LogTail.model_validate(payload)

    async def close(self) -> None:
        await self._http.aclose()

    async def _request(
        self, method: str, path: str, *, timeout: float = REQUEST_TIMEOUT_SECONDS, **kwargs: Any
    ) -> Any:
        try:
            response = await self._http.request(method, path, timeout=timeout, **kwargs)
        except httpx.TransportError as exc:
            raise AgentUnavailableError(f"agent unreachable: {exc!r}") from exc
        if response.is_error:
            raise AgentRejectedError(response.status_code, _detail(response))
        if response.status_code == HTTP_NO_CONTENT:
            return None
        return response.json()


def _detail(response: httpx.Response) -> Any:
    try:
        return response.json().get("detail", response.text)
    except ValueError:
        return response.text


async def _relay(response: httpx.Response) -> AsyncIterator[bytes]:
    try:
        async for line in response.aiter_lines():
            if line:
                yield line.encode() + b"\n"
    except httpx.TransportError:
        yield b'{"type":"error","message":"the agent closed the stream"}\n'
    finally:
        await response.aclose()
