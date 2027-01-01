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
lifecycle launcher. It also includes a tested Vibe configuration.

**Made with digital frens: [DeepSeek](https://www.deepseek.com/), Helium, and Astra.** 🤝

## What this fork adds

- **NemoChonk expert coverage** varies by memory profile. The engine can keep
  weights resident, map them read-only or stage experts on demand.
- **DFlash2** uses a Q4 repack and fixed two-token verification, plus Splash-style
  compressed-trie prompt lookup draft-skip (`STRATA_DFLASH_LOOKUP=1`, **+44%** on verbatim
  code edits) and coupled Gumbel-max sampling (`STRATA_NEMO_COUPLED=1`, `kDraftNoise=0.5`,
  **+6.4–7.5%** on sampled `T=1` decode; launcher default ON, engine default OFF). The wrapper prefers
  `nemochonk/dflash2-tlwu/model-dflash-q8_0.gguf` when installed and otherwise uses
  TensorFold. Override with `NEMO_DRAFT_MODEL`. Suffix speculation is optional.
- **Desktop-safe defaults**: `STRATA_VK_PRIORITY=low`, `gpu_fraction=0.82` (for `ctx > 32768`),
  `SAFETY_HEADROOM_MB=3072`, `ADAPTIVE_MARGIN_MB=512` (engine default `256`), and proactive NVMe spill below
  `PARK_HEADROOM_MB=6144`.
- **Long-context serving**: 180 000-token context configured; 32k cold prefill measured at
  ~407 tok/s, cached replay ~0.13 s; over-limit requests fail with a clear 400.
- **Session features**: prefix/anchor cache, RAM + NVMe session parking, side cache, streaming,
  OpenAI tools, JSON object mode, reasoning controls, `/v1/messages/count_tokens`, and
  `return_progress` prompt-progress chunks.
- **`nemo-launcher`**: start/stop/restart/status/logs, TUI dashboard, config validation + atomic
  saves, occupied-port/early-exit detection, 16 MiB log rotation, stale-PID cleanup, and graceful
  SIGTERM draining.
- **Vibe integration** verified headless, with tool use, session resume across restart,
  concurrent sessions, and image-less local model config (`vibe/config.example.toml`).
- **Optional/experimental**: MTP head drafts, direct expert streaming, hot-expert cache.

## Measured numbers (M1 Max, 62 GiB, Aurora Linux, Vulkan)

The default `m1-verify` profile targets the 64 GB M1 Max. With 25 resident and
three mapped layers, fixed Q4/B2 verification measured 53.89 tok/s on prose and
51.80 tok/s on code with short greedy prompts and 180k context capacity.
[Verification measurements](docs/SILVER_BULLET_M1.md#target-verification-on-the-m1-max)
include the settings and limitations. - **Measured in v1.8.13 (`m1-verify`, `180k` ctx, DFlash `q4/B2`, `28/28` covered, desktop load):**
  `prose_greedy` **49.40 tok/s**, `code_greedy` **52.61 tok/s**, `prose_sampled` **51.42 tok/s**.
- **Older v1.8.12 / B4 results below** cover other profiles and earlier settings.
See [docs/AURORA_UMA.md](docs/AURORA_UMA.md#free-ram-vs-40-toks-pareto-frontier-180k-ctx-mxfp4-first-preload)
for the full Pareto table, kernel/Mesa notes, and reproduction commands.

| Profile (180k ctx, DFlash q4/B4) | Split (GPU / RO / staged) | Free `MemAvailable` | `unreclaimable` | `--prose` pooled (min) | `code` | `prose` | `repeat` | `stream` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`m1-prose` (`stage=256`)** | **26 / 0 / 2** | **11.60–11.75 GiB** | **411 MiB** | **44.31 (42.03)** | **44.97** | **41.20** | **54.25** | **50.62** |
| `m1-adaptive` (opt-in `28p/15360m`) | 26 / 2 / 0 | 9.60–9.67 GiB | 3,219 MiB | 46.77–47.10 (42.42–43.11) | 48.32 | 44.40 | 59.37 | 55.05 |
| Old `m1-prose` (`23p/3072m`) | 23 / 2 / 3 | 12.7–13.5 GiB | 3,219–3,334 MiB | 40.98 (37.82) | 38.19 | 35.92 | 49.26 | 46.57 |

Historical short-prompt measurements (earlier residency and speculation settings):

| Metric | Result |
|---|---|
| Historical profile, 23 resident + 5 staged | ~41.8 GiB peak vs ~48.8 GiB full 28/28 (~6.9 GiB freed) |
| CODE / PROSE / REPEAT greedy, ctx 2048 | **43.9 / 40.5 / 46.3 tok/s** (full 28/28: 46.9 / 44.0 / 49.3) |
| 32k prompt cold prefill | ~407 tok/s; warm replay 0.13 s (fully cached) |
| DFlash2 + suffix draft acceptance (stress sample) | ~53% (338/636) |
| Vibe headless / tool call / resume after restart | passed; tool file bytes exact; resume ~30 s |

Staged layers can change near-tie greedy tokens; outputs are not guaranteed byte-identical across
ambient runs or against full residency. Performance at a deeply filled 180k window is untested.
See [docs/SILVER_BULLET_M1.md](docs/SILVER_BULLET_M1.md) for the full audit, API matrix, stress results, and caveats.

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
`nemochonk`). Fresh settings use a 180k context, 2048-token chunks, 8 threads, a 0.82 GPU
fraction and fixed Q4 DFlash2 with block size 2. Use
`nemo-launcher restart --profile m1-verify --dry-run` to preview the defaults
on an existing installation, then omit `--dry-run` to apply them.
`m1-prose` restores the previous block-4 preset with suffix drafting and no
mapped experts. The suffix cap below only applies when suffix drafting is enabled.

On Apple integrated GPUs (**v1.8.13**), Strata automatically selects `VK_SHARING_MODE_EXCLUSIVE`
buffers (`STRATA_VK_TQ=1` opts back into a transfer queue), lossless MXFP4 2-bit E8M0 packing
(`STRATA_VK_MXFP4_E2=0` disables), lossless MXFP4 `E3_DN` packing (`428 MiB` saved across 15
`ffn_down_exps` layers), AoS / `PAIR10` / `MAX_M=4` FP16-dot kernels, `defer_mode` up to `nt <= 4`,
`nt==1` split-KV GQA-16 sparse attention, lock-free `min_p` pack, `GuidedForced` JSON/tool-call
literal drafting, cached readback, single-dispatch top-1 selection, and driver-assisted zero
initialization when supported. `STRATA_DFLASH_LOOKUP=1` and `STRATA_NEMO_COUPLED=1` are ON by
default in `nemo-launcher` and `run-nemochonk-q3.sh` (engine defaults: `STRATA_NEMO_COUPLED` OFF).
`STRATA_VK_NEMO_HEAD_SCREEN=1`, `STRATA_NEMO_ROUTE_EARLY=1`, `STRATA_VK_NEMO_INDEX_FILTER=1`,
and `STRATA_VK_NEMO_ROUTE_RANK=1` remain opt-in. Existing launcher profiles work unchanged;
`nemo-launcher status` and `--dry-run` now display the active runtime toggles. See
[Aurora unified memory](docs/AURORA_UMA.md#strata-implementation-and-controls) for overrides,
fallback behavior, and benchmark results.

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
| m1-verify | 25 | 15360 | 0 | 15 | 180000 | 2048 | 0.82 |
| m1-prose | 26 | 0 | 0 | 15 | 180000 | 2048 | 0.82 |
| m1-adaptive | 28 | 15360 | 0 | 15 | 180000 | 2048 | 0.82 |
| m1-prose-27 | 22 | 7680 | 0 | 15 | 180000 | 2048 | 0.82 |
| m1-32k | 28 | 6144 | 0 | 15 | 32768 | 512 | 0.90 |
| m1-180k | 28 | 6144 | 0 | 15 | 180000 | 512 | 0.81 |
| m1-desktop | 28 | 4096 | 0 | 15 | 180000 | 2048 | 0.78 |

The default disables the draft scorer, adaptive depth, plain fallback and suffix
drafting. It uses automatic draft vocabulary sizing and the Apple matrix sparse
index scan, which can change target numerics. Set `STRATA_VK_NEMO_INDEX_CM=0`
to use the original scoring path. The default caps each of two staging slots at
256 MiB and disables prefetch. The direct Q3 wrapper applies these settings
to `serve` and `generate`. With its default model, `serve` also supplies context
and chunk sizes when omitted. Set `STRATA_NEMO_STAGE_MB` to override the slot cap. For more free memory, set `STRATA_NEMO_ZERO_COPY_MB=0`
when selecting the profile. This kept pooled prose above 40 tokens/s but dropped
navigation below 40. See [measurements](AUDIT.md#fixed-25-layer-heap-comparison).
Short verification batches reuse aligned cache cells sized to the largest
staged matrix seen in the current cache. On the M1 Max this reduced copies per
requested matrix by about 14% at the same staging cap. Add `--stage-prof` to
`tools/nemo_speed.py` to [compare staging traffic](AUDIT.md#expert-staging-traffic-at-25-layers).
Switch back with `nemo-launcher restart --profile m1-desktop`.

Preview adaptive mapping with `nemo-launcher start --profile m1-adaptive --dry-run`.
This profile sets `preload_layers=28` (MXFP4-first, auto-sizing to the live GPU
weight budget), then imports remaining expert pairs read-only up to `15,360 MiB`
total (engine default `STRATA_NEMO_ADAPTIVE_MARGIN_MB=256`, clamped `0..=16384`;
launcher default `512`). Layers that do not fit
use staging. Mapping decisions happen at load time. Use `m1-prose` to disable mapping. See [adaptive mapping](docs/AURORA_UMA.md#adaptive-expert-mapping).

On a quiet machine, `nemo-launcher restart --profile m1-prose-27` targets 22
resident plus five mapped layers. A short run reached 45.52 tokens/s pooled with
5.46 GiB available at readiness. Use `m1-prose` for more desktop headroom.

For `serve`, the wrapper requests a transient systemd user scope with
`MemorySwapMax=0` and `MemoryLow=8G`. Check `nemo-launcher status` for the
actual scope and limits. The low threshold is best effort and depends on parent
cgroups. File-backed weights can still be reclaimed. Preventing anonymous swap
can increase pressure on other apps and the risk of out-of-memory termination.
The launcher saves this choice as `swap_policy`. The environment variable
`NEMO_SWAP_POLICY` overrides it for one launch. The default `auto` warns when the user manager is unavailable.
Use `NEMO_SWAP_POLICY=required` to refuse startup without verified protection or
`NEMO_SWAP_POLICY=inherit` to use the calling session's policy.

Actual residency depends on free memory and the context reservation. Check
`nemo-launcher status` for coverage, staging cap and swap policy. When stopped,
it labels the previous run's coverage separately. The `tuned`, `throughput` and
`staged` profiles preserve context, chunk and GPU fraction, select block 8 and
disable prose-specific overrides. Use `m1-desktop` to restore the 0.78 fraction.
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

## Vibe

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
