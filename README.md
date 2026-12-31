<p align="center">
  <img src="assets/banner.png" alt="Silver Bullet - M1 — a RustingStrata fork for Apple M1 Max on Aurora Linux" width="100%">
</p>

<p align="center">
  <a href="LICENSE.md"><img alt="License: RustingStrata 1.0" src="https://img.shields.io/badge/license-RustingStrata%201.0-64748b"></a>
  <img alt="Platform: Linux aarch64 / Aurora" src="https://img.shields.io/badge/platform-Linux%20aarch64%20%C2%B7%20Aurora-0e7490">
  <img alt="Status: experimental" src="https://img.shields.io/badge/status-experimental%20%C2%B7%20not%20production%20ready-f97316">
</p>

# Silver Bullet - M1

**A RustingStrata fork for Apple M1 Max running Aurora Linux.**

> **Experimental — not production ready.** This is a research fork tuned on one 62 GiB M1 Max
> running Aurora Linux (aarch64, Vulkan / Borealis AGX, no CUDA). Expect rough edges, breaking
> changes, and model-dependent numerics. Do not deploy it as a production service without your
> own validation. Upstream RustingStrata supports more hardware and models; see
> [RustingStudio/RustingStrata](https://github.com/RustingStudio/RustingStrata).

Silver Bullet - M1 focuses on serving **NemoChonk Nano 95B-A7B** on unified memory: adaptive MoE
residency, DFlash2 + suffix speculative decoding, 180k context, session parking/caching, and a
lifecycle launcher. It also includes a tested Vibe 3.2.9 configuration.

**Made with digital frens: [DeepSeek](https://www.deepseek.com/), Helium, and Astra.** 🤝

## [Version 1.8.10](CHANGELOG.md)

For prose on the 64 GB M1 Max, run `nemo-launcher restart --profile m1-prose`.
The profile keeps **180,000 context and 2,048-token chunks**. Two runs averaged
**43.46 and 43.19 tokens/s** across three short greedy essays, with 23 resident
expert layers, two mapped and three staged. About 8 GiB remained available at
startup. These [measurements](AUDIT.md#m1-max-prose-tuning) cover short prompts
with the full context capacity configured. Performance at a full window is untested.

## What this fork adds

- **NemoChonk expert coverage** varies by memory profile. The engine can keep
  weights resident, map them read-only or stage experts on demand.
- **DFlash2 + suffix speculation**: TensorFold DFlash2 drafter (Q8_0 checkpoint, Q4_0 in-memory
  repack for Vulkan) plus context suffix decoding capped at 15 tokens, with adaptive plain fallback.
- **Long-context serving**: 180 000-token context configured; 32k cold prefill measured at
  ~407 tok/s, cached replay ~0.13 s; over-limit requests fail with a clear 400.
- **Session features**: prefix/anchor cache, RAM + NVMe session parking, side cache, streaming,
  OpenAI tools, JSON object mode, reasoning controls, `/v1/messages/count_tokens`, and
  `return_progress` prompt-progress chunks.
- **`nemo-launcher`**: start/stop/restart/status/logs, TUI dashboard, config validation + atomic
  saves, occupied-port/early-exit detection, 16 MiB log rotation, stale-PID cleanup, and graceful
  SIGTERM draining.
- **Vibe 3.2.9 integration** verified headless, with tool use, session resume across restart,
  concurrent sessions, and image-less local model config (`vibe/config.example.toml`).
- **Optional/experimental**: MTP head drafts, direct expert streaming, hot-expert cache.

## Measured numbers (M1 Max, 62 GiB, Aurora Linux, Vulkan)

These historical short-prompt measurements used the earlier residency and speculation settings.
Use the effective coverage in the startup log when comparing new runs.

| Metric | Result |
|---|---|
| Historical profile, 23 resident + 5 staged | ~41.8 GiB peak vs ~48.8 GiB full 28/28 (~6.9 GiB freed) |
| CODE / PROSE / REPEAT greedy, ctx 2048 | **43.9 / 40.5 / 46.3 tok/s** (full 28/28: 46.9 / 44.0 / 49.3) |
| 32k prompt cold prefill | ~407 tok/s; warm replay 0.13 s (fully cached) |
| DFlash2 + suffix draft acceptance (stress sample) | ~53% (338/636) |
| Vibe headless / tool call / resume after restart | passed; tool file bytes exact; resume ~30 s |

Staged layers can change near-tie greedy tokens; outputs are not guaranteed byte-identical across
ambient runs or against full residency. See [docs/SILVER_BULLET_M1.md](docs/SILVER_BULLET_M1.md) for
the full audit, API matrix, stress results, and caveats.

## Install

Requires Aurora Linux on Apple M1 Max (Linux aarch64), ~60 GB free disk for source + models, and
`python3`. The engine installer bootstraps Rust via rustup if needed; no CUDA is used.

### 1. Engine (one line)

```bash
curl -fsSL https://raw.githubusercontent.com/catalinb13/Silver-Bullet-M1/main/install.sh | bash
```

This fetches the repo into `~/.local/share/silver-bullet-m1` (or builds the checkout the script
lives in), builds with Forge when installed at `~/.forge/bin/forge` (otherwise Cargo), and links `rustingstrata` + `nemo-launcher` into
`~/.local/bin`. If passwordless `sudo` is available it also installs the optional `CAP_SYS_NICE`
wrapper for high Vulkan priority.

### 2. Model + drafter (one line)

```bash
curl -fsSL https://raw.githubusercontent.com/catalinb13/Silver-Bullet-M1/main/fetch-models.sh | bash
```

Downloads and SHA-256-verifies the pinned files (~51.8 GB total), resumable:

- `NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf` (~49.9 GB, Unsloth)
- TensorFold `NemoChonk-Nano-95B-A7B-DFlash2` `model.safetensors` + `config.json` (~1.84 GB)

They land in `~/.local/share/rusting_strata/models/nemochonk/`. The first launch converts the
DFlash2 checkpoint to `model-dflash-q8_0.gguf` once using the engine's native Rust converter.
Add the optional 3.5 GB MTP head with:

```bash
curl -fsSL https://raw.githubusercontent.com/catalinb13/Silver-Bullet-M1/main/fetch-models.sh | bash -s -- --with-mtp
```

Use `--dir DIR` or `STRATA_MODELS_DIR=...` for another location; `NEMO_MODEL` / `NEMO_DRAFT_MODEL`
override paths at runtime. Model files keep their own licenses (Mistral 5 Ecosystem Open-Weight,
TensorFold drafter terms).

### 3. Start serving

```bash
nemo-launcher start
nemo-launcher status
nemo-launcher logs -f
```

OpenAI-compatible endpoint: `http://127.0.0.1:8080/v1` (model alias `nemochonk-q3`; Vibe alias
`nemochonk`). Fresh settings use a 180k context, 2048-token chunks, 8 threads, a 0.78 GPU
fraction and adaptive Q4 DFlash2 with block size 8.

| Profile | Preload cap | Mapped MiB | Hot MiB | Suffix cap |
|---|---:|---:|---:|---:|
| tuned | 28 | 4096 | 0 | 15 |
| throughput | 28 | 6144 | 0 | 15 |
| staged | 23 | 0 | 0 | 3 |

The M1 Max profiles also set context, prefill chunk size and GPU fraction.
Use `nemo-launcher start --profile m1-32k` for short sessions, or
`nemo-launcher start --profile m1-180k` for long sessions. These favor decode
speed and leave less RAM for other applications. A smaller chunk can slow long
prefills. Restore the original context and memory settings with
`nemo-launcher restart --profile m1-desktop`.

| Profile | Preload cap | Mapped MiB | Hot MiB | Suffix cap | Context | Chunk | GPU fraction |
|---|---:|---:|---:|---:|---:|---:|---:|
| m1-prose | 23 | 3072 | 0 | 15 | 180000 | 2048 | 0.82 |
| m1-32k | 28 | 6144 | 0 | 15 | 32768 | 512 | 0.90 |
| m1-180k | 28 | 6144 | 0 | 15 | 180000 | 512 | 0.81 |
| m1-desktop | 28 | 4096 | 0 | 15 | 180000 | 2048 | 0.78 |

Use `nemo-launcher restart --profile m1-prose` for 180000 context and chunk
2048 on the 64 GB M1 Max. With the default Q4 DFlash settings it covered 23
resident and two mapped layers, staging three. It enables the greedy draft
scorer, uses 512 MiB staging buffers and disables prefetch. Explicit environment
overrides take precedence. For more free memory, set `STRATA_NEMO_ZERO_COPY_MB=0`
when selecting the profile. This kept pooled prose above 40 tokens/s but dropped
navigation below 40. See [measurements](AUDIT.md#m1-max-prose-tuning).
Switch back with `nemo-launcher restart --profile m1-desktop`.

The tuned profile is the default. Actual residency depends on free memory and the
context reservation. A 180k run on the 62 GiB M1 Max covered 22 resident and two
mapped layers, with four staged. Check `nemo-launcher status` for current coverage.
Use `nemo-launcher start --profile throughput` on a quiet machine. In a short
180k-configured [M1 Max probe](AUDIT.md#gpu-memory-and-driver-probe), this covered
26 layers and left 6.56 GiB available at readiness. Use `--profile tuned` to
restore desktop headroom. The tuned, throughput and staged profiles preserve context, chunk and GPU fraction. Existing settings persist across launches.
`STRATA_NEMO_PRELOAD_LAYERS`, `STRATA_NEMO_ZERO_COPY_MB` and `STRATA_NEMO_HOT_MB`
override the profile for CLI start and restart. Use `--dry-run` to preview without saving.

```bash
nemo-launcher start --dry-run
nemo-launcher restart --profile tuned
nemo-launcher restart --profile staged --dry-run
```

The launcher saves settings to `~/.local/state/rustingstrata/launcher.json` after the
initial startup check. TUI changes stay pending until launch. Stop and restart allow
180 seconds for draining by default. On timeout the engine stays tracked and restart
aborts. Use `stop --timeout 30 --force` only if interrupting remaining work is acceptable.
`logs -f` follows live rotation with one 16 MiB backup.

## Pi

Merge the `providers.rustingstrata` entry from [pi/models.example.json](pi/models.example.json)
into `~/.pi/agent/models.json`. The example uses the launcher's default address, alias and
180k context, with a 16,384-token reply limit. The `local` key is a placeholder for Pi.

With the server running, select the model for one session with
`pi --model rustingstrata/nemochonk-q3` or use `/model` inside Pi.

## Vibe 3.2.9

Merge [vibe/config.example.toml](vibe/config.example.toml) into `~/.vibe/config.toml` (provider
`rustingstrata` at `http://127.0.0.1:8080/v1`, model `nemochonk-q3` alias `nemochonk`, and
`[session_logging] generate_titles = false`). Titles are disabled because Vibe's background titler
uses a 6 s first-output timeout that a cold NemoChonk prefill can miss.

## API notes

- Works for NemoChonk: `/v1/chat/completions` (streaming/non-streaming, tools, JSON mode, stop,
  `max_tokens`, reasoning effort, `thinking_budget`, `return_progress`),
  `/v1/messages/count_tokens`, `/tokenize`, `/detokenize`, `/health`, `/api/stats`, `/metrics`.
- Not available for NemoChonk: `/v1/messages` returns 400 with a pointer to
  `/v1/chat/completions`; `/slots` returns 501.
- `think: false` can still emit reasoning unless `thinking_budget` is set (e.g. `8`).
- Requests are serialized by the single serving slot; concurrent clients queue.

## Caveats and limitations

- **Not production ready.** Single-machine experimental fork; APIs, defaults, and model numerics
  may change.
- Tested on **Apple M1 Max 62 GiB + Aurora Linux + Vulkan/Borealis AGX** only; no CUDA path was
  exercised here. Other machines/arches are unsupported.
- Vibe title timeout root cause is client-side; the config workaround is required for clean logs.
- Staged expert layers can alter near-tie greedy tokens; staged vs full residency outputs may differ.
- `/v1/messages` is not implemented for NemoChonk; use the OpenAI-compatible chat endpoint.
- Upstream supports many more models/backends; use upstream unless you specifically want this
  M1 Max / NemoChonk stack.

## Docs

- [docs/SILVER_BULLET_M1.md](docs/SILVER_BULLET_M1.md) — technical deep dive, measurements, production serving notes
- [docs/NEMOCHONK_ARCHITECTURE.md](docs/NEMOCHONK_ARCHITECTURE.md) — NemoChonk path and memory design
- [docs/NEMOCHONK_SPEED.md](docs/NEMOCHONK_SPEED.md) — speed audit
- [docs/USAGE.md](docs/USAGE.md) — commands, server API, flags
- [docs/MODELS.md](docs/MODELS.md) — supported GGUF models and formats
- [LICENSE.md](LICENSE.md) — RustingStrata License 1.0
- [THANKS.md](THANKS.md) — upstream contributors

## Development

```bash
forge build --llvm --release --locked -j2 --bin rustingstrata
forge test --lib -j2
forge test --test serve -j2
forge test --test nemo_staging -j2 short_expert_batches
STRATA_REQUIRE_VULKAN=1 STRATA_TEST_BACKENDS=vulkan STRATA_DS_GPU=1 STRATA_DS_BACKEND=vulkan \
  forge test -j2 --test nemochonk_dev --test nemo_staging -- --test-threads=1 --skip cuda_nemo_iq --skip short_expert_batches
python3 -B tests/launcher.py
python3 -B tools/nemo_speed.py --probe
```

The benchmark reports the observed `cache_source` and request ID. Exclude rows with
`eligible=false` from tier comparisons. Run the manual Vulkan CI job on a trusted
ARM64 Linux runner labeled `vulkan`.

This repo uses upstream's RustingStrata engine and local M1/NemoChonk modifications. Build and
test commands, benchmark tables, and the branch history are in
[docs/SILVER_BULLET_M1.md](docs/SILVER_BULLET_M1.md).

## License and credit

Silver Bullet - M1 is a modified fork of [RustingStrata](https://github.com/RustingStudio/RustingStrata)
by **Vasyl Trefilov**, distributed under the [RustingStrata License 1.0](LICENSE.md). The fork adds
NemoChonk partial residency, DFlash2 + suffix decoding, 180k serving, launcher hardening, and Vibe
integration. **Uses RustingStrata by Vasyl Trefilov.** Not affiliated with or endorsed by the
original author.

Models are separate works: NemoChonk Nano by Mistral AI / Unsloth quantization; TensorFold DFlash2
drafter by TensorFold. Thanks to the upstream RustingStrata contributors listed in
[THANKS.md](THANKS.md).
