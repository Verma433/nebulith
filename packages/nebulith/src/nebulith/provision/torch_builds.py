from nebulith.protocol import Accelerator, HardwareSnapshot, TorchBuild, TorchVariant

PYTORCH_INDEX = "https://download.pytorch.org/whl"
CUDA_13 = (13, 0)
CUDA_12 = (12, 0)
CUDA_13_MIN_CAPABILITY = (7, 5)
BLACKWELL = (10, 0)


def build_for(variant: TorchVariant, reason: str) -> TorchBuild:
    index = None if variant is TorchVariant.PYPI else f"{PYTORCH_INDEX}/{variant.value}"
    return TorchBuild(variant=variant, index_url=index, reason=reason)


def recommend(snapshot: HardwareSnapshot) -> TorchBuild:
    """The PyTorch build that matches the target's accelerator and driver (ADR-0013)."""
    os_name = snapshot.os.lower()
    if os_name == "darwin":
        return build_for(TorchVariant.PYPI, "macOS uses the default PyTorch build with Metal")
    match snapshot.accelerator:
        case Accelerator.CUDA:
            return _cuda(snapshot)
        case Accelerator.ROCM if os_name == "linux":
            return build_for(TorchVariant.ROCM, "AMD GPU on Linux")
        case _:
            return build_for(TorchVariant.CPU, "no supported GPU was detected")


def _cuda(snapshot: HardwareSnapshot) -> TorchBuild:
    driver = _version(snapshot.cuda_driver_version)
    capabilities = [gpu.compute_capability for gpu in snapshot.gpus if gpu.compute_capability]
    oldest = min(capabilities, default=None)
    newest = max(capabilities, default=None)
    supports = f"the driver supports CUDA {snapshot.cuda_driver_version}"
    if driver is None:
        return build_for(TorchVariant.CPU, "the NVIDIA driver did not report its CUDA version")
    if driver >= CUDA_13 and (oldest is None or oldest >= CUDA_13_MIN_CAPABILITY):
        return build_for(TorchVariant.CU130, supports)
    if driver >= CUDA_12 and newest is not None and newest >= BLACKWELL and driver < CUDA_13:
        return build_for(
            TorchVariant.CPU,
            f"{supports}, but this GPU needs CUDA 13; update the driver to 580 or newer",
        )
    if driver >= CUDA_12:
        detail = (
            f"{supports} and a GPU of compute capability {oldest[0]}.{oldest[1]} needs CUDA 12"
            if oldest is not None and oldest < CUDA_13_MIN_CAPABILITY and driver >= CUDA_13
            else supports
        )
        return build_for(TorchVariant.CU126, detail)
    return build_for(
        TorchVariant.CPU, f"{supports}, older than CUDA 12; update the driver to use the GPU"
    )


def _version(text: str | None) -> tuple[int, int] | None:
    if not text:
        return None
    parts = text.split(".")
    try:
        return int(parts[0]), int(parts[1]) if len(parts) > 1 else 0
    except ValueError:
        return None
