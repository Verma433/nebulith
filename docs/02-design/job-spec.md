# Job Specification Design

| Field | Value |
| --- | --- |
| Document | Job spec format, `apiVersion: nebulith/v1` |
| Version | 0.1 (Draft) |
| Date | 2026-12-06 |
| Related | [Architecture](architecture.md), [ADR-0006](adr/0006-declarative-job-spec.md) |

---

## 1. Principles

1. **Complete.** A job spec alone reproduces a run. Nothing comes from GUI state or hidden defaults.
2. **Explicit over clever.** Every technical parameter is a visible field. Nebulith suggests values; it never silently changes them.
3. **Strict.** Unknown keys are errors. Types and ranges are checked before submission.
4. **Portable.** Moving a run from a laptop to a cluster changes only `resources`.
5. **Secret-free.** Credentials appear only as references: `${secret:hf_token}`.
6. **Versioned.** `apiVersion` is required; older versions are migrated on load.

## 2. Submitted vs. resolved spec

| Form | Produced by | Contents |
| --- | --- | --- |
| Submitted | User (GUI form, YAML editor, CLI file) | Only the fields the user set |
| Resolved | Control plane at submission | Every field filled with its effective value, `auto` values replaced by concrete ones, dataset hashes and model revision pinned |

The resolved spec is stored with the run and written to `runs/<id>/spec.yaml`. Re-running uses the resolved spec (PRJ-3).

Relative paths in a spec file resolve against the directory that contains the file, not the working directory. This applies to dataset paths (except `format: hf`), `model.path`, a `model.config` file, `output.dir` and a `tokenizer.path` that starts with `.` or `~`; any other `tokenizer.path` is read as a Hub repository ID.

## 3. Top-level structure

| Section | Purpose | SRS |
| --- | --- | --- |
| `apiVersion`, `kind` | Format version and document type | MNT-5 |
| `metadata` | Name, project, tags, description | PRJ-1 |
| `model` | Base model source, loading, quantization | MOD-* |
| `tokenizer` | Tokenizer overrides and chat template | MOD-9 |
| `data` | Datasets, schema, mapping, splits, preprocessing | DAT-* |
| `training` | Objective, adapter, hyperparameters, precision, memory | CFG-* |
| `evaluation` | Evaluation schedule and metrics | EVL-* |
| `checkpointing` | Save schedule, retention, resume | CKP-* |
| `resources` | Target, GPUs, distribution, scheduler, environment | EXE-* |
| `output` | Output location and exports | EXP-* |
| `tracking` | Optional tracker integrations | MON-6 |

## 4. Full example

QLoRA supervised fine-tuning of an 8B model on a single GPU:

```yaml
apiVersion: nebulith/v1
kind: TrainingJob

metadata:
  name: support-assistant-sft
  project: customer-support
  tags: [sft, qlora]
  description: Fine-tune on anonymized support transcripts.

model:
  source: hf                       # hf | local | config
  id: Qwen/Qwen3-8B
  revision: main
  trust_remote_code: false
  hub_kernels: false              # opt-in: downloads compiled kernels from the Hub
  dtype: bfloat16                  # float32 | float16 | bfloat16
  attn_implementation: sdpa        # eager | sdpa | flash_attention_2
  quantization:
    method: bitsandbytes           # none | bitsandbytes
    bits: 4                        # 4 | 8
    quant_type: nf4                # nf4 | fp4
    double_quant: true
    compute_dtype: bfloat16

tokenizer:
  path: null                       # null = same as model
  chat_template: null              # null = model's template; or inline Jinja / file path
  pad_token: null

data:
  schema: chat                     # text | prompt_completion | instruction | chat | preference
  train:
    - path: ./data/transcripts.jsonl
      format: jsonl                # jsonl | json | csv | tsv | parquet | arrow | text | hf
      weight: 1.0
      columns:
        messages: conversation
  validation:
    split_ratio: 0.05              # or: files: [...]
  preprocessing:
    max_seq_length: 4096
    truncation_side: right         # left | right
    packing: true
    deduplicate: true
    shuffle_seed: 42
    completion_only_loss: true

training:
  objective: sft                   # shorthand for {type: sft}; pretrain | continued_pretrain | sft | dpo | orpo | kto | simpo
                                   # with parameters: {type: dpo, beta: 0.1, loss_type: sigmoid}
  adapter:
    type: lora                     # none | lora | dora | ia3
    r: 16
    alpha: 32
    dropout: 0.05
    target_modules: all-linear
    use_rslora: false
  hyperparameters:
    epochs: 3
    max_steps: null
    learning_rate: 2.0e-4
    lr_scheduler: cosine           # linear | cosine | cosine_with_restarts | constant | constant_with_warmup | wsd
    warmup_ratio: 0.03
    optimizer: paged_adamw_8bit    # adamw_torch | adamw_torch_fused | adamw_bnb_8bit | paged_adamw_8bit | paged_adamw_32bit | adafactor | lion_32bit | lion_8bit | sgd
    weight_decay: 0.0
    per_device_batch_size: 2
    gradient_accumulation_steps: 8
    max_grad_norm: 1.0
    seed: 42
  precision: bf16                  # fp32 | fp16 | bf16 | fp8
  memory:
    gradient_checkpointing: true
    cpu_offload: false

evaluation:
  strategy: steps                  # no | steps | epoch
  every: 200
  metrics: [loss, perplexity]

checkpointing:
  strategy: steps                  # steps | epoch | minutes
  every: 500
  keep_last: 3
  keep_best:
    metric: eval_loss
    mode: min
  resume_from: null                # null | latest | <checkpoint id>

early_stopping: null               # or: {metric: eval_loss, patience: 3, min_delta: 0.001}

resources:
  target: local                    # name of a registered compute target
  nodes: 1
  gpus_per_node: 1
  distribution: auto               # auto | none | ddp | fsdp | deepspeed
  environment:
    type: managed                  # managed | existing | container

output:
  dir: null                        # null = <target home>/runs/<run id>
  exports:
    - type: adapter
    - type: merged
      dtype: bfloat16
    - type: gguf
      quantization: q4_k_m

tracking:
  log_every: 10                    # optimizer steps between metric events
  tensorboard: false
  mlflow: null
  wandb: null
```

## 5. Cluster variant

Only `resources` changes to run the same job on 2 Slurm nodes with 4 GPUs each:

```yaml
resources:
  target: lab-cluster
  nodes: 2
  gpus_per_node: 4
  distribution: fsdp
  fsdp:
    sharding: full_shard
    auto_wrap: transformer_layer
    cpu_offload: false
  scheduler:
    partition: gpu-a100
    account: proj-1234
    qos: normal
    time_limit: "24:00:00"
    modules: [cuda/12.4]
    extra_directives: ["--exclusive"]
  environment:
    type: container
    image: /shared/images/nebulith-engine-cu124.sif
```

## 6. Field metadata

Each field in the Pydantic models carries metadata that drives the UI (CFG-9):

```python
learning_rate: float = Field(
    gt=0,
    le=1,
    description="Peak learning rate after warmup.",
    json_schema_extra={
        "ui": {"section": "Hyperparameters", "widget": "scientific"},
        "docs": "https://huggingface.co/docs/transformers/main_classes/trainer#transformers.TrainingArguments.learning_rate",
    },
)
```

The same models produce:

- runtime validation in the control plane, agent and runner;
- the JSON Schema published at `/api/v1/schema/job-spec`;
- generated TypeScript types and Zod schemas for the UI forms;
- schema-aware completion in the YAML editor.

## 7. Validation layers

| Layer | When | Examples |
| --- | --- | --- |
| Schema | On every edit | Types, ranges, enum values, unknown keys |
| Semantic | On every edit | `preference` schema requires a preference objective; quantization requires an adapter; `pretrain` requires `source: config`; evaluation requires validation data |
| Target-aware | Before submission | `fp8` needs compute capability ≥ 8.9; `flash_attention_2` needs the package and a supported GPU; DeepSpeed not available on native Windows |
| Resource advisory | Before submission | Estimated memory exceeds VRAM → **warning with suggestions**; the user may still submit (HW-5) |

Errors block submission. Warnings never do.

## 8. Secrets

```yaml
model:
  source: hf
  id: meta-llama/Llama-3.1-8B
  token: ${secret:hf_token}
```

The control plane resolves references from the secret store at launch time and passes values to the agent in memory or through environment variables. Resolved values are never written to the stored spec, the run directory or logs.
