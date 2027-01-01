<p align="center">
  <img src="assets/banner.png" alt="Silver Bullet - M1 — a RustingStrata fork for Apple M1 Max on Aurora Linux" width="100%">
</p>

<p align="center">
  <a href="LICENSE.md"><img alt="License: RustingStrata 1.0" src="https://img.shields.io/badge/license-RustingStrata%201.0-64748b"></a>
  <img alt="Platform: Linux aarch64 / Aurora" src="https://img.shields.io/badge/platform-Linux%20aarch64%20%C2%B7%20Aurora-0e7490">
  <img alt="Status: experimental" src="https://img.shields.io/badge/status-experimental%20%C2%B7%20not%20production%20ready-f97316">
</p>

# Silver Bullet - M1

Run **NemoChonk Nano 95B** locally on a **64 GB Apple M1 Max** under **Aurora Linux** — fast, with a **180k context window**, tool calling, and a simple launcher.

> **Experimental.** Tuned on a single 62 GiB M1 Max running Aurora Linux (Vulkan, no CUDA).
> Expect rough edges and breaking changes. For other GPUs and models, use upstream
> [RustingStrata](https://github.com/RustingStudio/RustingStrata).

**Made with digital frens: [DeepSeek](https://www.deepseek.com/), Helium, and Astra.** 🤝

## Speed on M1 Max (`v1.8.13`, 180k context)

| Task | Speed |
|---|---|
| Code (greedy) | **52.6 tok/s** |
| Prose (sampled) | **51.4 tok/s** |
| Prose (greedy) | **49.4 tok/s** |
| 32k prompt cold prefill | **~407 tok/s** (cached replay **~0.13 s**) |

Measured with the default `m1-verify` profile (`28/28` layers covered, desktop apps open, `5.4 GiB` RAM free). Verbatim code edits can jump ~44% faster thanks to prompt-lookup skipping. Deeply filled 180k windows are still untested.

## Quick start

Requires Aurora Linux on Apple M1 Max, ~60 GB free disk, and `python3`.

```bash
# 1. Install the engine and launcher
curl -fsSL https://raw.githubusercontent.com/catalinb13/Silver-Bullet-M1/main/install.sh | bash

# 2. Download NemoChonk 95B Q3 + DFlash2 drafter (~52 GB, resumable, SHA-256 checked)
curl -fsSL https://raw.githubusercontent.com/catalinb13/Silver-Bullet-M1/main/fetch-models.sh | bash

# 3. Start the OpenAI-compatible server at http://127.0.0.1:8080/v1
nemo-launcher start
nemo-launcher status
nemo-launcher logs -f
```

Add `--with-mtp` to `fetch-models.sh` if you also want the optional 3.5 GB MTP drafter. Override paths with `STRATA_MODELS_DIR`, `NEMO_MODEL`, or `NEMO_DRAFT_MODEL`.

`install.sh` builds with Forge if present at `~/.forge/bin/forge` (otherwise Cargo) and links `rustingstrata` and `nemo-launcher` into `~/.local/bin`.

## Picking a profile

The default works well for everyday coding and chat while keeping your desktop responsive (low GPU priority, automatic memory headroom checks, and swap protection).

| Goal | Command |
|---|---|
| **Everyday default** (180k ctx, fast verify) | `nemo-launcher start` |
| **More free RAM** (no mapped layers, B4 draft) | `nemo-launcher restart --profile m1-prose` |
| **Max layers** (fills remaining memory up to cap) | `nemo-launcher restart --profile m1-adaptive` |
| **Short sessions** (32k ctx, extra decode speed) | `nemo-launcher restart --profile m1-32k` |
| **Extra desktop headroom** | `nemo-launcher restart --profile m1-desktop` |

Preview any change without restarting using `--dry-run`. Run `nemo-launcher status` to see actual layers loaded, free RAM, cache hits, and draft acceptance. See [docs/AURORA_UMA.md](docs/AURORA_UMA.md) for the full profile table and memory knobs.

## What's built in

- **Fits 95B on 64 GB unified memory:** packs expert weights losslessly and mixes GPU-resident, read-only mapped, and on-demand staged layers based on live free RAM.
- **Fast speculative decoding:** uses a Q4-repacked DFlash2 drafter, prompt-lookup skipping for repeated code/text, grammar-forced literal drafting for JSON/tool calls, and smart sampling.
- **Long-context session caching:** keeps recent prompts in RAM, parks older sessions to NVMe when RAM gets tight, and replays matching prefixes almost instantly.
- **OpenAI-compatible server:** supports streaming, tool calling, JSON mode, reasoning controls, and prompt-progress updates on `/v1/chat/completions` (model alias `nemochonk-q3`).
- **`nemo-launcher`:** start/stop/restart/status/logs, TUI dashboard, safe config saves, 16 MiB log rotation, and graceful request draining.
- **Desktop-safe by default:** runs at low Vulkan priority so your cursor and compositor stay smooth.

## Connect an app

- **Pi:** merge [pi/models.example.json](pi/models.example.json) into `~/.pi/agent/models.json`, then run `pi --model rustingstrata/nemochonk-q3`.
- **Vibe:** merge [vibe/config.example.toml](vibe/config.example.toml) into `~/.vibe/config.toml` (keeps background title generation off so Vibe's 6 s timeout doesn't trip on cold prefills).

## Good to know

- Only tested on **Apple M1 Max 62 GiB + Aurora Linux + Vulkan**. Other hardware is unsupported.
- One serving slot at a time; concurrent requests queue.
- Use `/v1/chat/completions` — `/v1/messages` is not available for NemoChonk.
- Near-tie greedy outputs can vary slightly when some layers are staged instead of fully resident.
- All engine flags and env overrides (`STRATA_VK_TQ`, `STRATA_VK_MXFP4_E2`, `STRATA_NEMO_COUPLED`, `NEMO_SWAP_POLICY`, etc.) are documented in [docs/AURORA_UMA.md](docs/AURORA_UMA.md) and [docs/USAGE.md](docs/USAGE.md).

## Docs

- [docs/SILVER_BULLET_M1.md](docs/SILVER_BULLET_M1.md) — deep dive, benchmarks, and serving notes
- [docs/AURORA_UMA.md](docs/AURORA_UMA.md) — memory design, profiles, and environment flags
- [docs/NEMOCHONK_SPEED.md](docs/NEMOCHONK_SPEED.md) — speed tuning log
- [docs/NEMOCHONK_ARCHITECTURE.md](docs/NEMOCHONK_ARCHITECTURE.md) — model path overview
- [docs/USAGE.md](docs/USAGE.md) — CLI flags and server API reference
- [AUDIT.md](AUDIT.md) — engineering audit and kernel/driver findings
- [CHANGELOG.md](CHANGELOG.md) — release notes

## Development

```bash
forge build --llvm --release --locked -j2 --bin rustingstrata
forge test --lib -j2
python3 -B tests/launcher.py
python3 -B tools/nemo_speed.py --probe
```

## License and credit

Silver Bullet - M1 is a modified fork of [RustingStrata](https://github.com/RustingStudio/RustingStrata)
by **Vasyl Trefilov**, under the [RustingStrata License 1.0](LICENSE.md). Not affiliated with or
endorsed by the original author. Models keep their own licenses (Mistral AI / Unsloth quantization,
TensorFold DFlash2 drafter). Thanks to the upstream contributors in [THANKS.md](THANKS.md).
