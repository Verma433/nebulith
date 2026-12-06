import platform
import socket
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import psutil

from nebulith.hardware.nvml import probe_nvidia
from nebulith.protocol.hardware import (
    Accelerator,
    CpuInfo,
    DiskInfo,
    GpuInfo,
    HardwareSnapshot,
    MemoryInfo,
)

if sys.platform == "win32":
    import winreg


def probe(disk_paths: Sequence[Path] = ()) -> HardwareSnapshot:
    memory = psutil.virtual_memory()
    nvidia = probe_nvidia()
    cpu = _cpu()
    return HardwareSnapshot(
        hostname=socket.gethostname(),
        os=platform.system(),
        os_version=platform.version(),
        python_version=platform.python_version(),
        cpu=cpu,
        memory=MemoryInfo(total_bytes=memory.total, available_bytes=memory.available),
        disks=[_disk(path) for path in (disk_paths or [Path.home()])],
        gpus=nvidia.gpus or _apple_gpu(cpu, memory.total),
        gpu_driver_version=nvidia.driver_version,
        cuda_driver_version=nvidia.cuda_driver_version,
        captured_at=datetime.now(UTC),
    )


def _cpu() -> CpuInfo:
    return CpuInfo(
        name=_cpu_name(),
        architecture=platform.machine(),
        physical_cores=psutil.cpu_count(logical=False) or 1,
        logical_cores=psutil.cpu_count(logical=True) or 1,
    )


def _cpu_name() -> str:
    if sys.platform == "win32":
        key_path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as key:
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
    if sys.platform == "darwin":
        result = subprocess.run(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            check=False,
        )
        return result.stdout.strip() or platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()


def _apple_gpu(cpu: CpuInfo, unified_memory: int) -> list[GpuInfo]:
    if sys.platform != "darwin" or cpu.architecture != "arm64":
        return []
    return [
        GpuInfo(
            index=0,
            name=cpu.name,
            accelerator=Accelerator.MPS,
            memory_total_bytes=unified_memory,
        )
    ]


def _disk(path: Path) -> DiskInfo:
    existing = next((candidate for candidate in (path, *path.parents) if candidate.exists()), path)
    usage = psutil.disk_usage(str(existing))
    return DiskInfo(path=str(path), total_bytes=usage.total, free_bytes=usage.free)
