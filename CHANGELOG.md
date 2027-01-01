# Silver Bullet M1 changelog

## 1.8.11 — 2027-01-01

### M1 Max defaults and adaptive mapping

- Changed the fresh default (`m1-prose`, `nemo-launcher`, and `run-nemochonk-q3.sh`)
  to **26 resident / 0 mapped / 2 staged** (`stage_mb=256`, `MXFP4`-first preload).
  On `7.4.0-aurora29` with `agx_vote_hold` at 180k context, this keeps
  **11.60–11.75 GiB free `MemAvailable`**, **zero pinned expert pages**
  (`user_unreclaimable = 411 MiB` vs `3,219 MiB`), and **41.2–54.3 tok/s** across
  every tested `--prose` and `--probe` prompt (`44.31` pooled prose, `42.03` min,
  `44.97` code, `54.25` repeat, `50.62` stream).
- Expanded opt-in `m1-adaptive` to `preload_layers=28, zero_copy_mb=15360`:
  preloads **MXFP4 / largest layers first** (`preload_sort_key`), imports
  remaining layers **non-MXFP4 smallest-first** (`ro_import_sort_key`: `IQ3_XXS`
  before `IQ3_S` before `MXFP4`), skips oversized layers on `Headroom`, and adds
  configurable single-counted `STRATA_NEMO_ADAPTIVE_MARGIN_MB` (default `256`
  MiB). Reaches **26/2/0 = 28/28** at 180k context (`46.77–47.10` pooled prose,
  `48.32` code, `59.37` repeat, `55.05` stream, `9.60–9.67 GiB` free).
- Documented the full free-RAM vs ≥40 tok/s Pareto frontier (including
  `25p/0m/3s, stage_mb=512` at `12.76 GiB` free / `40.17` min) in
  [docs/AURORA_UMA.md](docs/AURORA_UMA.md#free-ram-vs-40-toks-pareto-frontier-180k-ctx-mxfp4-first-preload).

### Aurora / Borealis UMA symbiosis

- Added `AuroraGpuMem` dual-ledger parser for `/sys/class/drm/card0/device/gpu_memory`
  and capped RO import admission against `unreclaimable_free()`.
- Added cached Vulkan readback buffers (`STRATA_VK_DIRECT_READBACK`), top-1
  `topk_rows` specialization (`STRATA_VK_SINGLE_TOP1`), `HOST` support for
  `VK_EXT_zero_initialize_device_memory` (`STRATA_VK_ZERO_ALLOC`), and direct
  memcpy `htod()` bypass for `HOST_COHERENT | HOST_CACHED` buffers.
- Added `PinAccounting::observe()` 1.25× overshoot tolerance for UAT/btrfs
  `MAP_POPULATE` overhead while still revoking credit on larger noise.
- Isolated the `7.4.0-aurora29` bandwidth/decode regression to the missing
  out-of-tree `agx_vote_hold.ko` (T6001 AGX PS-REQ bit 9 PMP vote); added
  reproducible source and `LLVM=1` `Makefile` under `tools/agx-vote-hold/`
  (tracked upstream in `aurora-silicon/linux#9080`).
- Added `tools/aurora-drirc-borealis.conf`, `tools/aurora-sysctl-uma.conf`,
  `tools/aurora-symbiosis-bench.sh`, `tools/aurora-tile-bench.sh`,
  `tools/aurora-uma-bench.sh`, `tools/aurora-high-memory.*`, and reference notes
  in `tools/patches/`.

### Staging and launcher

- Packed verification matrices into aligned staging cells and reused allocated
  buffers without repeated RAM checks (~14% fewer bytes copied per requested
  matrix during short-prose verification). Added `--stage-prof` to
  `tools/nemo_speed.py` for [reproduction](AUDIT.md#expert-staging-traffic-at-25-layers).
- Added per-engine swap protection through systemd user scopes. The dashboard
  and status command show staging and swap settings and distinguish historical
  layer coverage when stopped.

## 1.8.10 — 2026-12-31

### M1 Max inference

- Added `m1-prose` for NemoChonk Q3 on Aurora Linux. It keeps a 180,000-token
  context and 2,048-token chunks, caps resident expert layers at 23 and allows
  3,072 MiB for read-only mappings. The measured configuration mapped two
  additional layers and staged three.
- Added DFlash2 tracing, a learned draft scorer and adaptive verification depth.
  The prose profile enables the scorer, uses 512 MiB staging buffers and turns
  off prefetch. Other profiles retain their own staging settings.
- Specialized Vulkan verification kernels for three-row batches and reduced
  work during expert cache eviction. Cache sizing now accounts for staging.

### Serving and launcher

- Serialized launcher restarts, preserved saved settings after failed starts
  and required explicit force after a drain timeout. Active logs now rotate.
- Improved session backup coverage and graceful shutdown for pending writes.
  Responses identify the cache source, and streaming benchmarks measure the
  first generated content.
- Added named M1 memory profiles, configuration previews and a Pi client
  example. Existing installations can opt in with
  `nemo-launcher restart --profile m1-prose`. Use `--profile m1-desktop`
  to return to the desktop memory settings.

### Verification

- Added launcher regression tests, ARM64 CI checks and a manually triggered
  Vulkan test job that requires a real device.
- Added `python3 -B tools/nemo_speed.py --prose --profile m1-prose --ctx 180000 --chunk 2048`.
  Two M1 Max runs pooled 43.46 and 43.19 tokens/s across three short greedy
  essays. The slowest result was 40.23 tokens/s. The prompts did not fill
  the context window. See the [benchmark table](AUDIT.md#m1-max-prose-tuning)
  for per-prompt results and memory use.
