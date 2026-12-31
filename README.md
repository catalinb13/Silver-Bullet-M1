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

Silver Bullet - M1 focuses on serving **NemoChonk Nano 95B-A7B** on unified memory: partial MoE
residency, DFlash2 + suffix speculative decoding, 180k context, session parking/caching, and a
lifecycle launcher. It also includes a tested Vibe 3.2.9 configuration.

**Made with digital frens: [DeepSeek](https://www.deepseek.com/), Helium, and Astra.** 🤝

## What this fork adds

- **NemoChonk partial residency**: 23 MoE layers resident + 5 staged by default (`PRELOAD_LAYERS=23`,
  `ZERO_COPY_MB=0`, `HOT_MB=0`), with staged-page warming and route-history prefetch.
- **DFlash2 + suffix speculation**: TensorFold DFlash2 drafter (Q8_0 checkpoint, Q4_0 in-memory
  repack for Vulkan) plus context suffix decoding capped at 3 tokens, with adaptive plain fallback.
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

One machine, short-prompt HTTP serving tests; treat these as orientation, not guarantees.

| Metric | Result |
|---|---|
| Default 23 resident + 5 staged | ~41.8 GiB peak vs ~48.8 GiB full 28/28 (~6.9 GiB freed) |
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
lives in), runs `cargo build --release --locked`, and links `rustingstrata` + `nemo-launcher` into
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
`nemochonk`). Defaults: 180k context, chunk 2048, 8 threads, DFlash2 + suffix cap 3, 23 resident
+ 5 staged layers.

**Full 28/28 residency override** (more VRAM, slightly faster):

```bash
STRATA_NEMO_PRELOAD_LAYERS=999 STRATA_NEMO_ZERO_COPY_MB=999999 STRATA_NEMO_HOT_MB=0 nemo-launcher restart
```

`nemo-launcher` settings persist in `~/.local/state/rustingstrata/launcher.json`. `nemo-launcher
stop` and `restart` wait for active requests; `logs -f` follows rotation (`nemo.log` → `nemo.log.1`
at 16 MiB).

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

- [docs/SILVER_BULLET_M1.md](docs/SILVER_BULLET_M1.md) — fork session log, production serving notes, measurements
- [docs/NEMOCHONK_ARCHITECTURE.md](docs/NEMOCHONK_ARCHITECTURE.md) — NemoChonk path and memory design
- [docs/NEMOCHONK_SPEED.md](docs/NEMOCHONK_SPEED.md) — speed audit
- [docs/NEMOCHONK_HANDOFF.md](docs/NEMOCHONK_HANDOFF.md) — handoff and history
- [docs/NEMOCHONK_STATUS.md](docs/NEMOCHONK_STATUS.md) — detailed working log
- [docs/USAGE.md](docs/USAGE.md) — commands, server API, flags
- [docs/MODELS.md](docs/MODELS.md) — supported GGUF models and formats
- [LICENSE.md](LICENSE.md) — RustingStrata License 1.0
- [THANKS.md](THANKS.md) — upstream contributors

## Development

```bash
cargo build --release --locked
cargo test --lib
cargo test --test serve --test nemochonk_dev
python3 -B tests/launcher.py
python3 -B tools/nemo_speed.py --probe
```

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
