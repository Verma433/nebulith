# Support matrix for Nebulith 1.0

This page reviews the target in [SRS §6](../01-requirements/SRS.md#6-support-matrix-target-for-v10) against what Nebulith 1.0 offers and how each entry is verified. It is for administrators choosing hardware and for contributors deciding where tests are thin.

## How entries are verified

| Mark | Meaning |
| --- | --- |
| **Run** | Automated tests train or run it end to end, on CPU with tiny models unless the row says otherwise. They are part of every full test run. |
| **GPU** | Automated `gpu` tests, or checks made during development, on the development machine: one NVIDIA RTX 4060 (8 GB), Windows and WSL2. |
| **Configured** | Tests check what Nebulith generates: launcher commands, scheduler scripts, manifests, engine arguments, the rules that accept or refuse a spec. The external system itself is not run. |
| **Stand-in** | Tests run against a stand-in that behaves like the external program or service: same inputs, outputs and messages. |
| **Not verified** | Offered, but not exercised on the hardware or service. Reports from users are welcome. |

## The matrix

| Dimension | SRS target | 1.0 | Verification |
| --- | --- | --- | --- |
| Model sources | Local path, Hugging Face Hub, model config | All three | Run: local and config. Hub IDs are resolved and validated; downloads are not part of the tests |
| Weight formats | safetensors, PyTorch `.bin`, sharded | All three, through Transformers. GGUF is recognized and refused for training | Run: safetensors. Inspection covers all formats |
| Model types | Causal LM, seq2seq, vision-language | All three, plus speech recognition and multimodal (audio) chat models in 1.1 | Run: all five, with images, audio and video. GPU: causal LM, Whisper tiny (speech) and SmolVLM2 256M (video). Not verified on hardware: a real audio chat model, the smallest being 7B |
| Methods | Full FT, LoRA, QLoRA, DoRA, SFT, continued pretraining, pretraining, DPO, ORPO, KTO, SimPO, reward modeling, PPO/GRPO | All except PPO. GRPO and RLOO are the online methods. IA³ is added | Run: all offered methods. GPU: QLoRA SFT, reward model then GRPO |
| Data formats | JSONL, JSON, CSV, TSV, Parquet, Arrow, TXT, HF datasets, PDF/DOCX/HTML/MD | All, plus data loader plugins | Run: file formats, document extraction and an SQLite loader plugin. HF datasets as for Hub models |
| Data schemas | Raw text, prompt–completion, instruction, chat, preference | All, plus unpaired preference (KTO), prompts (RL), chat with images, and in 1.1 chat with audio or video and transcriptions | Run |
| Precision | fp32, fp16, bf16, fp8, 8-bit, 4-bit (NF4) | All | Run: fp32. GPU: bf16 and NF4. Configured: fp16, fp8 and 8-bit |
| Distribution | Single GPU, DDP, FSDP, DeepSpeed ZeRO 1/2/3, multi-node | All | GPU: single GPU. Configured: DDP, FSDP, DeepSpeed and multi-node launch. Not verified: execution across several GPUs or nodes |
| Compute targets | Local, SSH, Slurm, PBS, Kubernetes, cloud | All six | Run: local. Stand-in: SSH bootstrap, Slurm and PBS commands, cloud provider API. Configured: Kubernetes manifests. The SSH integration test runs against a real host when `NEBULITH_TEST_REMOTE` is set |
| Accelerators | NVIDIA CUDA, AMD ROCm, Apple Metal, CPU | All four, detected with their capabilities | GPU: CUDA. Run: CPU. Configured: ROCm and Metal detection and rules. Not verified: training on ROCm and Metal |
| Export | Adapter, merged safetensors, GGUF, Ollama, vLLM, HF Hub | All, plus exporter plugins | Run: adapter, merged, Ollama and vLLM files, and an exporter plugin. Stand-in: GGUF converter and Hub uploads |

The matrix also has entries beyond the SRS target:

- **Engine adapters.** torchtitan and Megatron-LM engines, verified against stand-ins: they read the same configuration and command line, and log in the engines' formats ([ADR-0028](adr/0028-plugin-sdk-and-engine-adapters.md)).
- **Cloud provider.** Lambda Cloud, verified against a stand-in of its API v1 ([ADR-0029](adr/0029-cloud-gpu-instances-through-provider-plugins.md)).

## Where 1.0 differs from the target

- **PPO is not offered.** TRL, the library Nebulith wraps for preference and RL training, removed its PPO trainer. GRPO and RLOO cover online RL from rewards, without a value model ([ADR-0027](adr/0027-reward-models-and-online-rl.md)). If TRL offers PPO again, it can return as another objective without breaking specs.
- **Multi-GPU, multi-node, ROCm and Metal training are not verified on hardware.** Nebulith generates the launch configuration and its tests check it, but the development machine has one NVIDIA GPU. These are the first places to test on new hardware.
- **External systems are verified against stand-ins:**
  - Slurm, PBS, Kubernetes, llama.cpp's GGUF converter and the Hugging Face Hub;
  - Lambda Cloud, torchtitan and Megatron-LM.

  The stand-ins follow the documented interfaces, but option names in third-party releases may change.

## Platforms

| Component | Supported |
| --- | --- |
| Control plane and agent | Python 3.12 on Linux, Windows and macOS. The CI workflow tests all three; the development machine runs Windows and WSL2. Remote and cloud targets run Linux |
| Training engine | Linux and Windows (WSL2 recommended for DeepSpeed). macOS with Metal or CPU |
| Desktop app | Windows installer built and checked on the development machine. Linux and macOS builds use the same Tauri configuration and are not verified |
| Web interface | Current Chromium-based browsers, verified with Playwright. Firefox and Safari are expected to work and are not part of the tests |
| Server database | SQLite, and PostgreSQL with the whole server test suite run against it |
