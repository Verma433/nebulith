from dataclasses import dataclass

from nebulith.protocol.hardware import Accelerator, GpuInfo

UNKNOWN_CAPABILITY: tuple[int, int] = (0, 0)
AMPERE: tuple[int, int] = (8, 0)
ADA_LOVELACE: tuple[int, int] = (8, 9)


@dataclass(frozen=True, slots=True, kw_only=True)
class Capabilities:
    accelerator: Accelerator
    bf16: bool
    fp16: bool
    fp8: bool = False
    flash_attention_2: bool = False
    bitsandbytes: bool = False
    deepspeed: bool = False


def capabilities(gpu: GpuInfo | None, os_name: str) -> Capabilities:
    linux = os_name == "Linux"
    accelerator = gpu.accelerator if gpu else Accelerator.CPU
    match accelerator:
        case Accelerator.CUDA:
            cc = (gpu.compute_capability if gpu else None) or UNKNOWN_CAPABILITY
            return Capabilities(
                accelerator=accelerator,
                bf16=cc >= AMPERE,
                fp16=True,
                fp8=cc >= ADA_LOVELACE,
                flash_attention_2=cc >= AMPERE,
                bitsandbytes=True,
                deepspeed=linux,
            )
        case Accelerator.ROCM:
            return Capabilities(
                accelerator=accelerator,
                bf16=True,
                fp16=True,
                flash_attention_2=True,
                bitsandbytes=True,
                deepspeed=linux,
            )
        case Accelerator.MPS:
            return Capabilities(accelerator=accelerator, bf16=True, fp16=True)
        case Accelerator.CPU:
            return Capabilities(accelerator=accelerator, bf16=True, fp16=False, deepspeed=linux)
