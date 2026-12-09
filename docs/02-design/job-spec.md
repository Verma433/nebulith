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
| Resolved | Control plane at submission | Every field filled with its effective value |
| Pinned | Control plane when reproducing a run | The resolved spec with `model.revision` set to the recorded commit, Hub dataset `revision`s set to their commits and local dataset `sha256`s set to the recorded hashes |

The resolved spec is stored with the run and written to `runs/<id>/spec.yaml`. Dataset hashes and the model commit cannot be known before the data and model are read on the target, so the runner records them in the run's provenance record ([ADR-0012](adr/0012-projects-presets-and-provenance.md)). Restart resubmits the resolved spec; Reproduce submits the pinned spec (PRJ-3). Pinned values are ordinary fields, so a pinned spec also runs from the CLI.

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
  project: customer-support       # created on submission if it does not exist
  tags: [sft, qlora]
  description: Fine-tune on anonymized support transcripts.

model:
  source: hf                       # hf | local | config
  id: Qwen/Qwen3-8B
  revision: main
  architecture: causal             # causal | seq2seq (encoder-decoder, e.g. T5) | vision (images and video) | multimodal (audio, images, video) | speech (speech recognition)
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
  train: null                      # learn a new tokenizer; only for source: config (section 5a)

data:
  schema: chat                     # text | prompt_completion | instruction | chat | preference | unpaired_preference | prompt | transcription
  train:
    - path: ./data/transcripts.jsonl   # also https:// or hf:// URLs, and shard ranges {000..099}
      format: jsonl                # jsonl | json | csv | tsv | parquet | arrow | text | documents | hf
      sha256: null                 # pin a local dataset: the run fails if the content differs
      revision: null               # pin a Hub dataset (format: hf) to a branch, tag or commit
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
    pii:                           # optional; finds personal data before training
      action: redact               # redact | report
      kinds: [email, phone, ip_address, credit_card, iban, us_ssn]
      placeholder: "[{kind}]"      # becomes [EMAIL], [PHONE], ...
  streaming: false                 # read as a stream; needs max_steps (section 5a)
  media:
    video_frames: 8                # frames sampled from each video (section 5a)
  transcription:                   # speech models only (section 5a)
    language: null                 # e.g. hindi; null = the model's default
    task: transcribe               # transcribe | translate

training:
  objective: sft                   # shorthand for {type: sft}; pretrain | continued_pretrain | sft | dpo | orpo | kto | simpo | reward | grpo | rloo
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
    full_determinism: false        # deterministic kernels for bit-identical reruns; slower
  precision: bf16                  # fp32 | fp16 | bf16 | fp8
  memory:
    gradient_checkpointing: true
    cpu_offload: false

evaluation:
  strategy: steps                  # no | steps | epoch
  every: 200
  metrics: [loss, perplexity]
  sets:                            # your own sets, answered by the trained model after training
    - name: support_qa             # metrics are named eval_<name>_<metric>
      path: /data/eval/support.jsonl
      prompt_field: prompt
      reference_field: reference
      metrics: [exact_match, rouge_l, bleu, regex]
      regex: 'ticket #\d+'        # the regex metric counts answers this pattern matches
      max_new_tokens: 128
      limit: 200                   # null = every example
  benchmarks:                      # lm-evaluation-harness after training; needs nebulith[benchmarks]
    tasks: [hellaswag, arc_easy]   # metrics are named bench_<task>_<metric>
    num_fewshot: 0
    limit: 500                     # examples per task, or a fraction below 1
    include_path: /data/tasks      # custom task YAML files
    offline: true                  # no downloads: tasks read the cache or local files

checkpointing:
  strategy: steps                  # steps | epoch | minutes
  every: 500
  keep_last: 3
  keep_best:
    metric: eval_loss
    mode: min
  resume_from: null                # null | latest | <checkpoint id>
  resume_mode: full                # full = weights, optimizer, schedule and step | weights = weights only, new schedule
  auto_resume: false               # restart from the latest checkpoint after preemption, time limit or node failure
  max_restarts: 3
  sharded: null                    # FSDP: null or true = one shard per GPU, false = full state dicts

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
  model_card: true                 # README.md with base model, data, configuration, metrics, license
  license: apache-2.0              # null = the base model's license applies
  exports:                         # built in this order whatever the order here
    - type: adapter
    - type: merged
      dtype: bfloat16
    - type: gguf
      quantization: q4_k_m         # f16 | bf16 | q8_0 | q6_k | q5_k_m | q4_k_m | q3_k_m | q2_k
      llama_cpp: /opt/llama.cpp    # null = LLAMA_CPP_DIR, then PATH
    - type: ollama                 # Modelfile for the GGUF file; needs a gguf export
    - type: vllm                   # serve.sh that runs vllm serve on the full weights
    - type: hub                    # opt-in upload to the Hugging Face Hub
      repo: my-org/support-model
      private: true
      artifact: auto               # auto | adapter | model | merged | gguf
      token: ${secret:hf_write}    # null = HF_TOKEN

tracking:
  log_every: 10                    # optimizer steps between metric events
  system_metrics_every: 10         # seconds between GPU and host samples; 0 = off
  hash_datasets: true              # record a SHA-256 of every local dataset in the provenance record
  tensorboard: false               # trackers need the tracking extra: pip install "nebulith[tracking]"
  mlflow: null                     # {tracking_uri, experiment}
  wandb: null                      # {project, entity, api_key: secret reference}

notifications:
  email: [ana@example.org]         # needs NEBULITH_SMTP_HOST on the server; at most 10
  on: [succeeded, failed]          # succeeded | failed | cancelled
```

- **Personal data** ([ADR-0024](adr/0024-lineage-bundles-notifications-and-pii.md)). `data.preprocessing.pii` matches structured identifiers with checksums where they exist (Luhn, IBAN mod-97). It does not find names or postal addresses. The run reports how many of the first 10,000 samples contained each kind; `nebulith data pii FILE --redact OUT` cleans a file outside a run.

`format: documents` reads a PDF, DOCX, HTML, Markdown or text file, or every such file under a folder, as one `text` row per document; it needs the text schema. `nebulith data extract <path> -o corpus.jsonl` writes the same rows to a file for review first ([ADR-0018](adr/0018-model-registry-and-document-corpora.md)).

Exports that need full weights (`merged`, `gguf`, `ollama`, `vllm`) merge an adapter first and announce the merged folder too. A missing llama.cpp, a failed conversion or a failed upload is reported as a diagnosis; the run still succeeds with the artifacts that were built ([ADR-0017](adr/0017-evaluation-sets-and-model-packaging.md)).

A tracker that is turned on but not installed in the training environment stops the run before the model loads, with a `missing_package` diagnosis naming the package.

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
    type: slurm                    # slurm | pbs | kubernetes; slurm when omitted
    partition: gpu-a100
    account: proj-1234
    qos: normal
    time_limit: "24:00:00"
    modules: [cuda/12.4]
    extra_directives: ["--exclusive"]
  environment:
    type: container
    image: /shared/images/nebulith-engine-cu124.sif
    runtime: apptainer             # apptainer | docker
    python: python3                # interpreter inside the image, with nebulith[engine]
    binds: [/shared/datasets]      # extra host folders; run and spec paths are mounted already
checkpointing:
  auto_resume: true                # requeue on preemption and before the time limit
```

- **Scheduler values.** Partition, account, QoS and module names are restricted to safe characters, and each extra directive must be a single `--option` or `--option=value`, because they become lines of the batch script.
- **Shared filesystem.** The runs directory on the target must be on a filesystem the compute nodes share with the login node, and its path must not contain spaces.
- **Managed environment.** It uses the agent's own interpreter, so the agent's environment must also be on the shared filesystem.

On PBS Professional, OpenPBS or Torque, only the scheduler block changes:

```yaml
  scheduler:
    type: pbs
    flavor: pbspro                 # pbspro (also OpenPBS) | torque
    queue: gpu
    account: proj-1234
    time_limit: "24:00:00"
    modules: [cuda/12.4]
    extra_directives: ["-l place=excl"]
```

On Kubernetes the run is a Job, or a Kubeflow PyTorchJob for more than one node, and the environment must be a container ([ADR-0021](adr/0021-pbs-and-kubernetes-launchers.md)):

```yaml
resources:
  target: k8s-agent
  nodes: 2
  gpus_per_node: 8
  scheduler:
    type: kubernetes
    namespace: ml
    volumes:                       # claims mounted at the same path in the pods and the agent
      - {claim: nebulith-shared, path: /shared}
      - {claim: datasets, path: /datasets, read_only: true}
    gpu_resource: nvidia.com/gpu
    cpu: "32"
    memory: 512Gi
    shm_size: 64Gi
    node_selector: {nvidia.com/gpu.product: NVIDIA-H100-80GB-HBM3}
    tolerations: [{key: nvidia.com/gpu, effect: NoSchedule}]
    service_account: trainer
    time_limit: "2-00:00:00"
  environment:
    type: container
    image: ghcr.io/example/nebulith-engine:cu124
    python: python3
```

- **PBS values.** Queue, account and module names use safe characters, and each extra directive must be a single `-x` or `-x value`.
- **Kubernetes storage.** The runs directory must be on a writable claim from `volumes`, at the same path where the agent sees it.
- **Kubernetes names.** Namespace, claims, service account, priority class and pull secrets must be DNS-1123 names. Node-selector and toleration keys must be label keys.

## 5a. Pretraining from scratch, seq2seq, media and streamed data

A model built from a configuration can train its own tokenizer and read a corpus larger than disk ([ADR-0022](adr/0022-seq2seq-scratch-models-tokenizers-and-streaming.md)):

```yaml
model:
  source: config
  config: /shared/configs/llama-1b.json   # or inline, with model_type
  overrides: {num_hidden_layers: 12}      # replaces values of the configuration
tokenizer:
  train:
    algorithm: bpe                 # bpe (byte-level) | unigram | wordpiece
    vocab_size: 32000
    min_frequency: 2
    max_samples: 2000000           # null reads every sample
    special_tokens: ["<|user|>"]   # bos <s>, eos </s>, pad <pad> and unk <unk> are added first
data:
  schema: text
  streaming: true
  train:
    - path: hf://datasets/org/corpus/data/train-{00000..00255}.parquet
      format: parquet
training:
  objective: pretrain
  hyperparameters:
    max_steps: 100000
```

- **Tokenizer.** The tokenizer is trained before the model is built and saved to `tokenizer/` in the run's output folder. The model takes its vocabulary size and special token IDs from it, unless the configuration sets them. `nebulith data train-tokenizer` trains one from files for use with `tokenizer.path`.
- **Streaming.** It requires `max_steps`. It cannot be combined with `validation.split_ratio` (give validation sources instead), `deduplicate` or `documents`. It works with `pretrain`, `continued_pretrain` and `sft`.
- **Remote files.** They are not pinned with `sha256`. Pin an `hf://` URL with `@revision` in the path.

An encoder-decoder model is fine-tuned on prompt and completion pairs:

```yaml
model: {source: hf, id: google-t5/t5-base, architecture: seq2seq}
data: {schema: prompt_completion, train: [{path: /data/pairs.jsonl, format: jsonl}]}
training: {objective: sft, adapter: {type: lora, target_modules: [q, v]}}
```

- **Seq2seq limits.** Seq2seq accepts `sft` with `prompt_completion` or `instruction` data, no packing, and adapter, merged or Hub exports.

A vision-language model is fine-tuned on chats whose rows name their images ([ADR-0026](adr/0026-vision-language-models.md)):

```yaml
model: {source: hf, id: HuggingFaceTB/SmolVLM-256M-Instruct, architecture: vision}
data: {schema: chat, train: [{path: /data/shapes.jsonl, format: jsonl}]}
training: {objective: sft, adapter: {type: lora}}
```

```json
{"messages": [{"role": "user", "content": "What is in the picture?"}, {"role": "assistant", "content": "A red square."}], "images": ["images/red-square.png"]}
```

- **Images.** `images` is an optional column of the `chat` schema, mapped like any other (`columns: {images: photos}`). It holds a list of paths, or a single path. Relative paths are resolved against the dataset's folder. URLs are refused, so a run never downloads images.
- **Placement.** Content may be a string or a list of parts with `{"type": "image"}` placeholders. With strings, the images are placed in the first user turn.
- **Model and processor.** The model loads as an image-text-to-text model, with its processor from the model folder, or from `tokenizer.path`.
- **Vision limits.**
  - Training: `sft` on `chat` data, from `hf` or `local` weights, without packing or tokenizer training.
  - Evaluation: no evaluation sets or benchmarks.
  - Exports: adapter, merged or Hub.
  - Context length: keep `max_seq_length` above the image tokens plus the text, because truncating image tokens fails the step.
- **Text-only models.** Causal and seq2seq runs ignore an `images` column.

Audio and video train the same way ([ADR-0031](adr/0031-audio-and-video-data.md)). A speech recognizer learns from recordings and their transcripts:

```yaml
model: {source: hf, id: openai/whisper-small, architecture: speech}
data:
  schema: transcription
  train: [{path: /data/calls.jsonl, format: jsonl}]
  transcription: {language: hindi, task: transcribe}
training: {objective: sft, adapter: {type: lora, target_modules: [q_proj, v_proj]}}
```

```json
{"audio": "audio/call-0001.wav", "text": "Thank you for calling."}
```

A chat model that hears audio uses `multimodal`, and a vision model also takes videos:

```yaml
model: {source: hf, id: HuggingFaceTB/SmolVLM2-256M-Video-Instruct, architecture: vision}
data:
  schema: chat
  train: [{path: /data/clips.jsonl, format: jsonl}]
  media: {video_frames: 8}
  preprocessing: {max_seq_length: 8192, completion_only_loss: true}
```

```json
{"messages": [{"role": "user", "content": "What happens in this clip?"}, {"role": "assistant", "content": "The screen fades in to red."}], "videos": ["videos/red-fade.mp4"]}
```

- **Columns.** `chat` takes optional `audio` and `videos` columns next to `images`, with the same paths, mapping and placement. A value is a path, a list of paths, or `{"path": ...}`, and rows may leave the column out. `{"type": "audio"}` and `{"type": "video"}` parts place them inside a message; a part that names its own file is refused, so every file goes through the same checks. The `transcription` schema needs `audio`, one recording per row, and `text`.
- **Which model takes what.**
  - `vision`: images and videos.
  - `multimodal`: audio, images and videos, as far as the model supports them. Loads with `AutoModelForMultimodalLM`, e.g. Qwen2-Audio or Qwen2.5-Omni.
  - `speech`: `transcription` data only. Loads with `AutoModelForSpeechSeq2Seq`, e.g. Whisper.
  - Causal and seq2seq runs ignore every media column. Another mismatch is a data error.
- **Decoding.** Audio is mixed to mono and resampled to the model's rate. `media.video_frames` frames are taken at even intervals from each video, with their timestamps. Hub audio and video features are decoded by Nebulith, so targets need no FFmpeg.
- **Transcription.** `language` and `task` set the prefix of multilingual speech models such as Whisper, and are saved with exported models. Models without such a prefix refuse them. A recording longer than the model hears (30 s for Whisper) stops the run, because the rest of its transcript would be learned without audio. Transcripts are cut at the model's decoder length (448 tokens for Whisper) as well as at `max_seq_length`.
- **Model support.** A media column the model's processor cannot take, such as `videos` for an image-only model, stops the run before training.
- **Limits.** As for vision models: `sft` from `hf` or `local` weights, no packing, no evaluation sets or benchmarks, and adapter, merged or Hub exports. `completion_only_loss` does not apply to transcripts. Keep `max_seq_length` above the media tokens: each video adds its frames' tokens.

## 5b. Sweeps

A sweep starts one run per combination of values from a base spec ([ADR-0023](adr/0023-benchmarks-sweeps-and-openai-compatible-serving.md)). The New run page builds the plan; `nebulith sweep expand` reads it from a file:

```yaml
apiVersion: nebulith/v1
kind: Sweep
name: lr-search                    # trials are lr-search-01, lr-search-02, ...
base: support-bot.yaml             # relative to this file
method: random                     # grid | random
trials: 12
seed: 0
parameters:
  - path: training.hyperparameters.learning_rate
    min: 1.0e-5
    max: 1.0e-3
    scale: log
  - path: training.adapter.r
    values: [8, 16, 32]
```

- **Grid sweeps** need `values` for every parameter and try every combination, up to 1,000.
- **Validation.** Every trial is validated with all rules. One invalid trial refuses the sweep.
- **Tags.** Trials are tagged `sweep` and `sweep:<name>`.

## 5c. Reward models and online RL

A reward model learns to score responses from preference pairs ([ADR-0027](adr/0027-reward-models-and-online-rl.md)):

```yaml
data: {schema: preference, train: [{path: /data/pairs.jsonl, format: jsonl}]}
training: {objective: {type: reward, center_rewards_coefficient: 0.01}, adapter: {type: lora}}
output: {exports: [{type: merged}]}
```

`grpo` and `rloo` sample completions for each prompt and learn from their rewards. They read the `prompt` schema; every other column stays available to the rewards:

```yaml
data: {schema: prompt, train: [{path: /data/questions.jsonl, format: jsonl}]}
training:
  objective:
    type: grpo                     # grpo | rloo
    num_generations: 4             # completions per prompt
    max_completion_length: 256
    temperature: 1.0
    beta: 0.0                      # KL penalty; above 0 keeps a reference model
    loss_type: dapo                # grpo only: dapo | grpo | dr_grpo | bnpo
    scale_rewards: group           # grpo only: group | batch | none
    rewards:
      - {type: match, column: answer, mode: contains}
      - {type: format, pattern: "<answer>.+</answer>", weight: 0.5}
      - {type: length, target: 120, weight: 0.1}
      - {type: model, path: /runs/reward-model/artifacts/merged}
      - {type: python, path: /code/rewards.py, function: correctness}
  hyperparameters: {per_device_batch_size: 4}
```

- **Rewards.** Each completion's reward is the weighted sum of its rewards. Each one is logged as `rewards/<index>_<name>/mean`.
  - `length` gives 0 on target, down to -1.
  - `format` gives 1 when the regular expression matches.
  - `match` gives 1 when the completion contains, or equals, the column's value, ignoring case.
  - `model` uses a reward model's score.
  - `python` calls `function(prompts=..., completions=..., <column>=..., ...)`. It returns one float per completion, or `None` to skip one.
- **Prompts.** Text prompts become a user turn when the model has a chat template, so the model generates with it.
- **Limits.**
  - The batch size times gradient accumulation times GPUs must be a multiple of `num_generations`.
  - RL starts from `hf` or `local` weights, without packing, streaming or `completion_only_loss`.
  - Reward models train causal models on `preference` data. They export as adapter, merged or Hub, without evaluation sets or benchmarks.

## 5d. Plugins and engine adapters

Plugins extend Nebulith without changing it ([ADR-0028](adr/0028-plugin-sdk-and-engine-adapters.md); writing one: [plugins.md](plugins.md)). A spec names them with their options:

```yaml
data:
  train:
    - {path: /data/notes.db, format: plugin, loader: sqlite, options: {query: "SELECT body AS text FROM notes"}}
training:
  engine: torchtitan               # transformers (default) | torchtitan | megatron | an engine plugin
  engine_options: {flavor: 8B, tensor_parallel_degree: 2}
tracking:
  plugins: [{plugin: csv, options: {path: /logs/metrics.csv}}]
output:
  exports: [{type: plugin, plugin: checksums}]
resources:
  scheduler: {type: plugin, plugin: background}
```

- **Options.** Each plugin validates its own options. Errors name their path, such as `training.engine_options.flavor`.
- **Where plugins are checked.**
  - The agent requires scheduler plugins.
  - The runner requires engines, loaders, exporters and trackers before training starts.
  - `nebulith validate` warns about plugins it cannot find locally.
- **Plugin engines.** They export through exporter plugins only, run no evaluation sets or benchmarks, and do not pause.
- **torchtitan.**
  - It pretrains, or continues pretraining from local Hugging Face weights.
  - The model comes from `engine_options.model` and `flavor`. The dataset comes from torchtitan's loader named by `dataset`, reading `data.train[0].path`.
  - The other options are the parallelism degrees, `activation_checkpoint`, `compile`, and `config` for further TOML sections.
- **Megatron-LM.**
  - It pretrains from a checkout named by `engine_options.megatron_path`. The model sizes come from `model.config`.
  - It reads data already preprocessed into its indexed format: the `.bin` and `.idx` prefixes in `data.train` or `engine_options.data_path`.
  - The other options are the parallel sizes, `sequence_parallel`, `use_distributed_optimizer`, and `arguments` for further flags.
- **Shared by both.** Steps, batch size and accumulation, learning rate, warmup, clipping, precision, sequence length, seed and checkpointing come from the spec. Both need `max_steps` and full training (`adapter: none`).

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
| Semantic | On every edit | `preference` schema requires a preference objective; quantization requires an adapter; `pretrain` requires `source: config`; evaluation requires validation data; streaming requires `max_steps`; seq2seq and vision require `sft`; `grpo` and `rloo` read the `prompt` schema in whole groups of `num_generations`; a benchmark `limit` is a count or a fraction |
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
