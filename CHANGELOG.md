# Silver Bullet M1 changelog

## 1.8.13 — 2027-01-02

### NemoChonk performance, Splash DFlash2, & desktop-safe defaults

- **Sparse prefill & DFlash2 verification defaults (`m1-verify`):** updated
  `nemo-launcher` and `run-nemochonk-q3.sh` to default to `m1-verify` (`q4/B2`,
  `STRATA_VK_NEMO_INDEX_CM=1`, `nemo_scores_cm_f16`, `nemo_select_bound`, and
  `nemo_gdp_verify2`).
- **Splash DFlash2 cherry-picks:** added compressed reversed-suffix trie prompt
  lookup draft-skip (`src/nemochonk/lookup.rs`, `STRATA_DFLASH_LOOKUP=1`,
  `copy_edit` **+44.2%**), `VerifyBudget` calibration solver in
  `src/nemochonk/controller.rs`, and re-enabled coupled Gumbel-max sampling in
  the launcher with `kDraftNoise = 0.5` plus `steer.ban` support (`+6.4%`–`+7.5%`
  on sampled prose/code; engine default stays OFF unless `STRATA_NEMO_COUPLED=1`).
- **Bandwidth & kernel optimizations:** lossless MXFP4 `E3_DN` packing (saves
  **428 MiB** across 15 `ffn_down_exps` layers), AoS `IQ3_S`/`IQ3_XXS`/`MXFP4`
  FP16-dot mapped-layer kernels, upgraded `PAIR10` FP16-dot kernels, `MAX_M=4`
  shared-`s_x` magic-bias FP16 kernels, and `defer_mode` extended to `nt <= 4`.
- **Desktop-safe OOM defaults:** `STRATA_VK_PRIORITY=low` by default in the
  launcher and run script, long-context `STRATA_DS_GPU_FRACTION=0.82`,
  `STRATA_NEMO_SAFETY_HEADROOM_MB=3072`, `STRATA_NEMO_ADAPTIVE_MARGIN_MB=512`,
  and `STRATA_NEMO_PARK_HEADROOM_MB=6144` with proactive NVMe spill.

### Repository cleanup & structural refactoring

- **Extracted shared matrix engine:** moved `src/deepseek/mat.rs` → `src/mat.rs`
  (imported across all 11 model architectures) and updated all 37 files and
  module visibility (`pub(in crate::deepseek)` → `pub(crate)`).
- **Split inline tests out of monoliths:** extracted test suites into
  `src/main_tests.rs` (`main.rs` 10,059 → 7,889 lines), `src/vulkan/tests.rs`
  (`vulkan/mod.rs` 7,017 → 5,131 lines, moving 1,357 lines of stray top-level
  `#[test]` functions into `mod tests`), `src/cpu_moe_tests.rs` (6,665 → 5,520),
  and `src/gpu_model/tests.rs` (6,639 → 6,017).
- **Deduplicated shared helpers:** added `ops::trace_vec`, `serve::tool_calls_value`,
  `serve::tool_calls_json`, and `src/env.rs` (`flag`, `flag_on`, `is_set`, `parse`,
  `parse_or`), replacing verbatim duplicates across model modules, `nemochonk/`,
  and `vulkan/mod.rs`.
- **Shader, artifact & doc hygiene:** stopped `tools/gen_spirv.sh` from building
  13 unreferenced unspecialized template `.comp` shaders (`470 → 457` `.spv`
  files, byte-for-byte `spirv_is_fresh` verified), fixed a duplicate unreachable
  `"gemvn"` arm in `examples/vk_sweep.rs` (0 warnings across `--all-targets`),
  removed stale `tools/glm_ref/server_llama*.err` dumps, and reconciled
  `STRATA_NEMO_COUPLED` and `STRATA_NEMO_ADAPTIVE_MARGIN_MB` docs/comments.

### Verification

- `forge build --release` & `forge check --all-targets`: 0 errors, 0 warnings.
- Unit & integration tests: `681` lib, `121` bin, `73` serve, `27` quant,
  `21` nemochonk_dev, `17` backend (incl. `spirv_is_fresh`), `16` ops, `7` model,
  `2` nemo_staging, `33` launcher — all passing. *(Pre-existing
  `tests/vulkan_split_kv.rs` remains gated on Vulkan TurboQuant support.)*
- Live M1 Max check (`m1-verify`, `180k` ctx, DFlash `q4/B2`, `28/28` covered):
  `prose_greedy` **49.40 tok/s**, `code_greedy` **52.61 tok/s**,
  `prose_sampled` **51.42 tok/s** with identical draft acceptance (`42/85`,
  `46/81`, `42/85`).

## 1.8.12 — 2027-01-01

### Default-ON Apple/Borealis & NemoChonk optimizations

- **Lossless MXFP4 2-bit E8M0 packing (`STRATA_VK_MXFP4_E2`, default ON):**
  adapted from Gufo (MIT). Verified lossless across 100% of all 58,720,256 rows
  (`28/28` `ffn_up_exps`, `max_span <= 3`), saving **32 MiB/layer (`896 MiB` total)**.
  Added `src/nemochonk/mxfp4_e2.rs`, single-pass `repack_soa_mxfp4_e2.comp` with
  outlier fallback, 17 `*_e2.spv` kernel variants, and 3-bucket (`AoS`/`SoA`/`SoA+E2`)
  adaptive tile-bucket prefill dispatch. On M1 Max this saved an exact `768 MiB` at
  24 resident layers and gained **`+1` resident layer** (`23/28 → 24/28`).
- **`VK_SHARING_MODE_EXCLUSIVE` buffers on Apple iGPUs (default ON, `STRATA_VK_TQ=1` opts back in):**
  disables the separate transfer queue on `apple && igpu` so Borealis stops forcing
  all buffers into `CONCURRENT` mode (`271.3` vs `331.2 GB/s` copies). Verified
  **`+3.0%` to `+4.2%`** end-to-end on NemoChonk Q3 (`38.05 → 39.20` pooled
  back-to-back with identical digests; `libraries` `+4.8%`, `warmup` `+15.5%`).
- **Split-KV GQA-16 sparse attention at `nt == 1` (`STRATA_VK_NEMO_ATTEND_SPLIT`, default ON):**
  `nemo_attend_split_f16` + `nemo_attend_combine` reads each selected `f16` K/V row
  once across all 16 query heads (**`1.46×` faster**: `458.3 → 313.7 µs`).
- **Lock-free `min_p` pack (`nemo_minp_pack.comp`, default ON, `STRATA_VK_OLD_MINP=1` disables):**
  subgroup-prefix bucket compaction with automatic overflow fallback (`0.6 ms` total
  CPU sampling across 81 rounds).
- **`GuidedForced` JSON/tool-call literal drafting (`STRATA_NEMO_GUIDED_FORCED`, default ON):**
  drafts 4–7 unambiguous grammar-forced literal tokens (including tentative empty-branch
  skipping of optional `ws` in `json_schema`) with exact per-row masked verification.
- **Coding-agent cache controls & telemetry:** added `cache_prompt`, `cache_persist`,
  and `cache_capture` (default `true`) plus `cache_common_prefix_tokens` and
  `cache_miss_reason`.

### Opt-in & foundation additions (default OFF)

- **`STRATA_NEMO_COUPLED=1` (`src/nemochonk/coupled.rs`, MIT):** exact counter-based
  Gumbel-max sampling. Flipped to opt-in default OFF after live tool-enabled `temp=1`
  A/B testing showed independent-draft coupling lowered acceptance (`47.6% → 40.4%`,
  `38.97 → 37.53 tok/s`).
- **`STRATA_VK_NEMO_HEAD_SCREEN=1`:** RaBitQ 2-bit screened `Q5_K` LM head with shared-memory
  query bit-planes (`+~200 MiB` VRAM, slightly slower at matched 24/28 residency).
- **`STRATA_NEMO_ROUTE_EARLY=1`:** mid-layer router readback prefetch for staged layers
  (stalled `prose` on M1 Max).
- **`STRATA_VK_NEMO_INDEX_FILTER=1`:** exact sampled-threshold filtered Lightning Indexer
  with overflow fallback (overflowed to dense on `0.0` ReLU ties under uniform keys).
- **`STRATA_VK_NEMO_ROUTE_RANK=1`:** rank-pass router (`nemo_route_w128` is `2.6×` faster).
- **Pixtral vision foundation (`src/vision/pixtral.rs`):** `ProjectorKind::Pixtral` encoder
  graph scaffolding (no `mmproj` downloaded yet).

### Launcher & docs

- `nemo-launcher status`, `dry-run`, and TUI now show active runtime toggles
  (`e2`, `vk`, `forced`, and any enabled opt-in flags) without changing saved JSON.
- Updated `run-nemochonk-q3.sh`, `docs/README.md`, `docs/USAGE.md`,
  `docs/AURORA_UMA.md`, `AUDIT.md`, and `README.md`.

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
