# ADR-0027: Reward models and online RL

- **Status:** Accepted
- **Date:** 2026-12-07
- **Refines:** [ADR-0004](0004-wrap-existing-training-engines.md), [ADR-0006](0006-declarative-job-spec.md)

## Context

CFG-4 asks for reward modeling and RL-based methods, naming PPO and GRPO. Until now Nebulith offered supervised objectives (`sft`) and offline preference objectives (`dpo`, `orpo`, `kto`, `simpo`), which learn from fixed data.

Online RL differs in three ways:

- **Generation.** The model generates completions during training, and learns from how they score.
- **Data.** A dataset holds prompts, and often a reference answer, but no completions.
- **Rewards.** Scores come from functions or from a reward model trained beforehand.

TRL 1.19, the version Nebulith wraps, provides `RewardTrainer`, `GRPOTrainer` and `RLOOTrainer`. **PPO was removed from TRL**; it is no longer even in `trl.experimental`. A prototype on CPU confirmed that the three trainers train tiny Llama models. RLOO keeps a reference model when its KL penalty is above zero, and that model loads from the policy's folder or Hub ID.

## Decision

### Objectives

- **`reward`** trains a reward model from `preference` data, chosen and rejected pairs. The model is loaded for sequence classification with a single output, so it gives one score per sequence. `center_rewards_coefficient` keeps the scores near zero.
- **`grpo`** is Group Relative Policy Optimization. Each prompt gets `num_generations` completions, and each completion's advantage is its reward relative to the others of its group. `loss_type` defaults to `dapo`, TRL's default, which avoids the length bias of the original loss. `scale_rewards` divides by the standard deviation of the group, of the batch, or not at all.
- **`rloo`** is REINFORCE Leave-One-Out. Each completion's baseline is the mean reward of the other completions of its prompt.
- **Shared settings.** `grpo` and `rloo` take `num_generations`, `max_completion_length`, `temperature`, `top_p`, `beta` (the KL penalty), `epsilon` (clipping) and `num_iterations`, mapped one to one to TRL. `beta` defaults to 0, so no reference model is kept unless asked.
- **PPO is not offered.** GRPO and RLOO need no value model and cover PPO's use cases with less memory. If PPO returns to TRL, it can be added as another objective without changing the others.

### The `prompt` schema

- **Fields.** It requires only `prompt`, a string or a list of chat turns.
- **Other columns.** They are kept, unlike other schemas, because rewards read them, for example a reference `answer`. Column mappings may therefore name any field.
- **Chat models.** When the model has a chat template, a text prompt becomes a user turn, so the model generates as it would in use.
- **Inspection.** The dataset inspector shows the templated prompt with its token count.

### Rewards are typed, weighted and composable

A run lists one or more rewards. A completion's reward is their weighted sum, through TRL's `reward_weights`.

| Type | Score |
| --- | --- |
| `length` | 0 at `target` words, falling linearly to -1 at twice or zero the target |
| `format` | 1 when a regular expression matches the completion, else 0 |
| `match` | 1 when the completion contains, or equals, a column's value, ignoring case and surrounding spaces |
| `model` | The score of a reward model, from a folder on the target or the Hub |
| `python` | A function in a file on the target, called with the prompts, the completions and every other column |

- **Built-in rewards** cover the common needs without code, and the form can edit them.
- **Python rewards** are loaded from a file on the compute target when the run starts. They are named after their function, and may return `None` to skip a completion. The code runs with the run's permissions, as any training code does. The spec names the file; nothing is uploaded.
- **Names.** Each reward is named `<index>_<type or function>`, so the logged `rewards/<name>/mean` and `std` metrics stay distinct when two rewards share a type.
- **Chaining.** A reward run's merged export is a reward model that a later RL run names with a `model` reward.

### Rules

- `grpo` and `rloo` need the `prompt` schema, and the `prompt` schema needs one of them.
- **Whole groups.** TRL samples a batch of size batch × accumulation × GPUs per optimizer step, and each prompt's group must fit in it whole. The rule refuses a batch that is not a multiple of `num_generations`, naming the numbers.
- **Not for RL.** Packing, streaming and `completion_only_loss` do not apply. RL starts from pretrained weights, as other fine-tuning objectives do.
- **Reward models** are causal models, trained on `preference` data. They export as adapter, merged or Hub. GGUF, Ollama and vLLM serve generators, not scorers, and evaluation sets and benchmarks score generated text.
- **Paths.** Relative paths of Python rewards and local reward models resolve against the spec's folder, like data paths, and must be absolute on submission.

### Engine

- **Reward runs.** They load `AutoModelForSequenceClassification` with `num_labels=1`. Adapters use PEFT's `SEQ_CLS` task, which also trains and saves the score head. A merge reloads the base with the same head. The model card shows how to score a text.
- **RL runs.** They pass the reward functions to the trainer as `reward_funcs`. Reward models are loaded by Nebulith with their tokenizer, so their metrics are named `<index>_model` rather than after the folder path. The evaluation batch is the generation batch, so evaluation also samples whole groups.
- **Estimates.** The memory and time estimates count a reference model for `grpo` and `rloo` only when `beta` is above zero. They count the reward model's pairs as preference objectives do.

## Consequences

- Teams can train a reward model on their own preference data, then improve a model against it, or against their own checks, with the same form, queue, targets and exports as other runs.
- **Generation speed.** It dominates online RL, and generation runs in the trainer's process. TRL's vLLM generation server is not wired in this release.
- **Estimates.** Time estimates for RL are rough. They do not model generation length, which depends on what the model writes.
- **Tests.**
  - A CPU integration test trains a tiny Llama reward model with LoRA on the example preference pairs. It checks the `SEQ_CLS` adapter, the merged sequence classifier and its card. It then trains GRPO with all five reward types, including the new reward model and the example Python reward, and checks that each reward is logged.
  - A second test trains RLOO with a KL penalty, so with a reference model, as full fine-tuning.
  - On the RTX 4060, Qwen3-0.6B trained a reward model on the example pairs, then GRPO with LoRA against the example rewards and that reward model.
  - Unit tests cover the built-in rewards, Python loading and its errors, invalid regular expressions, prompt data with extra columns, path resolution, and the rules.
