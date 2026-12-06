from typing import Any

import pytest

from nebulith.hardware import ModelProfile, estimate_memory, trainable_parameters
from nebulith.spec import TrainingJob, with_changes

FULL_FP32: dict[str, Any] = {
    "model.dtype": "float32",
    "training.precision": "fp32",
    "training.adapter.type": "none",
    "training.hyperparameters.optimizer": "adamw_torch",
}


def test_lora_trainable_parameters_match_peft(job: TrainingJob, llama3_8b: ModelProfile) -> None:
    assert trainable_parameters(job.training.adapter, llama3_8b) == 41_943_040


def test_lora_on_selected_modules(job: TrainingJob, llama3_8b: ModelProfile) -> None:
    adapter = with_changes(
        job, {"training.adapter.target_modules": ["q_proj", "v_proj"]}
    ).training.adapter

    assert trainable_parameters(adapter, llama3_8b) == 16 * (4096 + 4096 + 4096 + 1024) * 32


def test_full_fine_tuning_in_fp32_uses_sixteen_bytes_per_parameter(
    job: TrainingJob, llama3_8b: ModelProfile
) -> None:
    estimate = estimate_memory(with_changes(job, FULL_FP32), llama3_8b)
    params = llama3_8b.parameters

    assert estimate.trainable_parameters == params
    assert estimate.weights_bytes == params * 4
    assert estimate.gradients_bytes == params * 4
    assert estimate.optimizer_bytes == params * 8


def test_qlora_stores_base_weights_in_about_half_a_byte(
    job: TrainingJob, llama3_8b: ModelProfile
) -> None:
    qlora = with_changes(job, {"model.quantization.method": "bitsandbytes"})
    estimate = estimate_memory(qlora, llama3_8b)
    base_bytes = estimate.weights_bytes - estimate.trainable_parameters * 4

    assert base_bytes / llama3_8b.parameters == pytest.approx(0.55)


@pytest.mark.parametrize(
    ("resources", "divisors"),
    [
        ({"distribution": "fsdp"}, (8, 8, 8)),
        ({"distribution": "fsdp", "fsdp": {"sharding": "shard_grad_op"}}, (1, 8, 8)),
        ({"distribution": "deepspeed", "deepspeed": {"stage": 1}}, (1, 1, 8)),
        ({"distribution": "deepspeed", "deepspeed": {"stage": 2}}, (1, 8, 8)),
        ({"distribution": "deepspeed", "deepspeed": {"stage": 3}}, (8, 8, 8)),
        ({"distribution": "ddp"}, (1, 1, 1)),
    ],
)
def test_sharding_divides_model_state(
    job: TrainingJob,
    llama3_8b: ModelProfile,
    resources: dict[str, Any],
    divisors: tuple[int, int, int],
) -> None:
    single = estimate_memory(with_changes(job, FULL_FP32), llama3_8b)
    changes = (
        FULL_FP32
        | {"resources.target": "cluster", "resources.gpus_per_node": 8}
        | {f"resources.{key}": value for key, value in resources.items()}
    )
    sharded = estimate_memory(with_changes(job, changes), llama3_8b)

    assert single.weights_bytes / sharded.weights_bytes == pytest.approx(divisors[0])
    assert single.gradients_bytes / sharded.gradients_bytes == pytest.approx(divisors[1])
    assert single.optimizer_bytes / sharded.optimizer_bytes == pytest.approx(divisors[2])


def test_cpu_offload_moves_optimizer_states(job: TrainingJob, llama3_8b: ModelProfile) -> None:
    on_gpu = estimate_memory(with_changes(job, FULL_FP32), llama3_8b)
    offloaded = estimate_memory(
        with_changes(job, FULL_FP32 | {"training.memory.cpu_offload": True}), llama3_8b
    )

    assert offloaded.optimizer_bytes == 0
    assert offloaded.cpu_offload_bytes == on_gpu.optimizer_bytes


def test_gradient_checkpointing_reduces_activations(
    job: TrainingJob, llama3_8b: ModelProfile
) -> None:
    with_checkpointing = estimate_memory(job, llama3_8b)
    without = estimate_memory(
        with_changes(job, {"training.memory.gradient_checkpointing": False}), llama3_8b
    )

    assert without.activations_bytes > 3 * with_checkpointing.activations_bytes


def test_eager_attention_costs_more_than_sdpa(job: TrainingJob, llama3_8b: ModelProfile) -> None:
    sdpa = estimate_memory(job, llama3_8b)
    eager = estimate_memory(with_changes(job, {"model.attn_implementation": "eager"}), llama3_8b)

    assert eager.activations_bytes > sdpa.activations_bytes


def test_full_dpo_holds_a_reference_model(job: TrainingJob, llama3_8b: ModelProfile) -> None:
    sft = estimate_memory(with_changes(job, {"training.adapter.type": "none"}), llama3_8b)
    dpo = estimate_memory(
        with_changes(
            job,
            {
                "training.adapter.type": "none",
                "training.objective": "dpo",
                "data.schema": "preference",
            },
        ),
        llama3_8b,
    )

    assert dpo.weights_bytes == 2 * sft.weights_bytes
    assert dpo.activations_bytes > sft.activations_bytes


def test_cpu_runs_have_no_cuda_context(job: TrainingJob, llama3_8b: ModelProfile) -> None:
    gpu = estimate_memory(job, llama3_8b)
    cpu = estimate_memory(with_changes(job, {"resources.gpus_per_node": 0}), llama3_8b)

    assert gpu.overhead_bytes > cpu.overhead_bytes
