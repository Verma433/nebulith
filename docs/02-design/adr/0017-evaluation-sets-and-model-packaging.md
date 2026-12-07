# ADR-0017: Evaluation sets and model packaging

- **Status:** Accepted
- **Date:** 2026-12-06

## Context

v0.2 adds what happens after training:

- **EVL-2:** run the user's own evaluation sets with exact match, BLEU, ROUGE and regular-expression metrics.
- **EXP-3:** convert to GGUF at a chosen quantization.
- **EXP-4:** package for Ollama and vLLM.
- **EXP-5:** push to the Hugging Face Hub, opt-in.
- **EXP-6:** write a model card.

Until now the runner saved the adapter or model, optionally merged it, and reported GGUF as unsupported.

## Decision

### Evaluation sets run in the runner after training

- **Spec.** `evaluation.sets` lists sets. Each has a `name`, a local JSONL `path`, the `prompt` and `reference` fields, `metrics` (`exact_match`, `bleu`, `rouge_l`, `regex`), a `regex` when that metric is used, `max_new_tokens` and an optional `limit`.
- **Generation.** The trained model answers each prompt greedily, in batches, through the tokenizer's chat template when it has one.
- **Metrics.** They are computed in pure Python with no extra packages:
  - **Exact match** compares the answer with the reference after trimming, lowercasing and collapsing whitespace.
  - **BLEU** is corpus BLEU-4 on whitespace tokens, with add-one smoothing for the higher orders.
  - **ROUGE-L** is the F1 score of the longest common token subsequence.
  - **Regex** is the share of answers the pattern matches.
- **Results.** Each score is a `metric` event at the final step, named `eval_<set>_<metric>`, so the run page and the comparison page show it with no new event type. The answers and per-example scores are saved to `artifacts/evaluations/<set>.jsonl` and announced as an `evaluation` artifact.
- **Paths.** Set paths resolve against the spec file like dataset paths and are mounted into containers.

### Exports are ordered by what they need

The runner processes exports in a fixed order, whatever their order in the spec:

1. **The trained weights** (`adapter` or `model`), as before.
2. **`merged`.** It is also produced, and announced, when a later export needs full weights from an adapter run.
3. **`gguf`.** It uses llama.cpp:
   - **Conversion.** `convert_hf_to_gguf.py` writes F16, BF16 or Q8_0 directly.
   - **Quantization.** The other types are quantized from an F16 file with `llama-quantize`, and the intermediate file is then removed.
   - **Finding llama.cpp.** The checkout comes from `llama_cpp` in the export, then `LLAMA_CPP_DIR`, then `PATH`.
   - **Missing tool.** A missing converter or quantizer is diagnosed as `missing_tool` with what to install. The run still succeeds with its other artifacts.
4. **`ollama`.** It writes `ollama/Modelfile` with `FROM` the GGUF file, the context length and the tokenizer's stop tokens. Ollama reads the chat template stored in the GGUF. It requires a `gguf` export; the spec rules report its absence.
5. **`vllm`.** It writes `vllm/serve.sh` and a README that start `vllm serve` on the full weights, with the served model name and `--max-model-len`.
6. **The model card.** `README.md` is written into each Hugging Face-format folder, with front matter for the Hub and these sections:
   - the base model and its revision;
   - the training data, with formats, row counts and hashes;
   - the configuration;
   - the final metrics, including evaluation sets;
   - the license.
   `output.license` sets the license; otherwise the card says the base model's license applies. The card is on by default (`output.model_card`).
7. **`hub`.** It is the only export that sends data off the target, and it is opt-in:
   - **Destination.** It uploads the chosen folder (`auto`: the merged weights when present, otherwise the trained weights; or `adapter`, `model`, `merged` or `gguf`) to `repo`.
   - **Visibility.** The repository is private unless `private: false`.
   - **Token.** It comes from the export's secret reference or `HF_TOKEN`.
   - **Failure.** A failed upload is diagnosed as `hub_push_failed`, and the run still succeeds.

### What stays out

- **Packaging after the run.** Exports are not rebuilt after the run ends; changing exports means a new run from the final checkpoint with `resume_mode: weights` and `max_steps` reached.
- **Templates and runtimes.** Ollama `TEMPLATE` conversion from Jinja is left to Ollama. vLLM itself is not installed or started.

## Consequences

- **Evaluation time.** Evaluation sets add generation time at the end of a run, roughly the number of examples times `max_new_tokens` divided by the generation speed. `limit` bounds it.
- **llama.cpp.** GGUF depends on a llama.cpp checkout on the compute target, which Nebulith does not install. The error says how to get one.
- **Verification.** Tests cover the commands and files with stand-in tools. A real conversion runs only where llama.cpp is present.
