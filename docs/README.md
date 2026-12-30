# Docs

Install, quick start and the headline numbers are in the [README](../README.md).

## Guides

- [USAGE.md](USAGE.md): every command and flag, the chat page, the server API, prompt caching, several GPUs.
- [MODELS.md](MODELS.md): supported models and GGUF types, and the notes for each model.
- [HOSTING.md](HOSTING.md): running a server for other people (keys, TLS, systemd, usage log).
- [CALIBRATION.md](CALIBRATION.md): `rustingstrata calibrate` and the file it writes.
- [VISION.md](VISION.md): image input.
- [LORA.md](LORA.md): LoRA and abliteration adapters.
- [SUPPORTED_GPUS.md](SUPPORTED_GPUS.md): every GPU tried so far.
- [AMD.md](AMD.md): known AMD issues and what to send in a report.
- [HIP.md](HIP.md): the HIP (ROCm) backend for AMD cards.
- [DEEPSEEK_L40S.md](DEEPSEEK_L40S.md): settings for DeepSeek-V4.1 on 2x L40S, not yet measured on that machine.

## Benchmark history

- [BENCHMARKS.md](BENCHMARKS.md): every model against llama.cpp, and other engines where measured.

Raw results of single runs:

- [baseline.md](baseline.md): llama.cpp baseline and `--n-cpu-moe` sweep on the RTX 3060.
- [m2-results.md](m2-results.md): GPU forward and parity.
- [m4-results.md](m4-results.md): chunked prefill.
- [m6-results.md](m6-results.md): v1.0 gate run against llama.cpp.
- [V100-results.md](V100-results.md): V100 parity and benchmarks, written by `tools/bench_v100.sh`.
- [datacenter-nvidia-results.md](datacenter-nvidia-results.md): A100, A30, L40S and H100 test runs and benchmarks.
- [qwen4-long-context-results.md](qwen4-long-context-results.md): community run, Qwen4-35B-A3B tool calls and code from
  64K to 512K context on an RTX 4070 Ti 12 GB.

## NemoChonk (Apple M1 Max / Borealis Vulkan)

- [NEMOCHONK_ARCHITECTURE.md](NEMOCHONK_ARCHITECTURE.md): NemoChonk architecture overview.
- [NEMOCHONK_STATUS.md](NEMOCHONK_STATUS.md): working optimization log (through Round 54: `56.7-58.1 tok/s` DFlash2 `Q4_B2`).
- [NEMOCHONK_HANDOFF.md](NEMOCHONK_HANDOFF.md): 180k context handoff, ordering contract, and memory admission rules.
- `hardware/VP_VULKANINFO_Apple_M1_Max_(G13C_C0)_26_99_99.json`: captured Vulkan device/capability profile.
