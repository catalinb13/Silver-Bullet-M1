# Silver Bullet - M1 — technical notes and measurements

This is the technical deep dive behind Silver Bullet - M1: what the fork changes,
how it performs on an Apple M1 Max running Aurora Linux with Vulkan/Borealis, and
the serving behavior verified for NemoChonk. Install and quick start are in the
[README](../README.md).

The sweeps below document earlier configurations. See the [launcher profiles](../README.md#3-start-serving)
for current defaults and use `nemo-launcher start --dry-run` to check saved overrides.

## Goal and constraints

- Original question: how does [`erfanzar/inferrax`](https://github.com/erfanzar/inferrax)
  load only part of a model and still decode quickly, and can rustingstrata do
  the same for **NemoChonk**?
- Follow-up target: find a memory/speed sweet spot on NemoChonk, then optimize
  the 16-mapped-layer configuration toward a steady 35+ tok/s decode by choosing
  which experts stay resident.
- Scope kept to NemoChonk. DeepSeek model/forward/chat changes were avoided.
- Host: Apple M1 Max (52.85 GiB unified heap), Linux 7.3.0-96.fc45.aurora.aarch64,
  Vulkan Aurora/Borealis AGX, **no CUDA**. inferrax is macOS/Metal-only and could
  only be analyzed from source.
- Model: `~/.local/share/rusting_strata/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf`
  (~47.6 GiB mapped; compressed btrfs).
- MTP file: `~/.local/share/rusting_strata/models/nemochonk/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`.
- Benchmarks: `forge build --release --bin rustingstrata`, then
  `taskset -c 2-9` with the common environment below and
  `bench --gpu --backend vulkan --ctx 2048 --pp 64 --tg 32 --threads 8`
  (or `--tg 128` where noted).

Common benchmark environment used in the sweeps:

```bash
COMMON="STRATA_PRELOAD=0 STRATA_NEMO_FAST=1 STRATA_VK_MM=1 STRATA_VK_COOP_A8=1 \
STRATA_DS_GPU_FRACTION=0.78 STRATA_NEMO_PRESSURE_SOME_MAX=25 \
STRATA_NEMO_PRESSURE_FULL_MAX=25 STRATA_NEMO_SWAP_DELTA_MAX_MB=1024 \
STRATA_NEMO_PRELOAD_LAYERS=7"
```

## Upstream/inferrax findings

- Inferrax uses GPU-only demand streaming: per-expert keys
  `(projection, expert)` over weight/scale/bias planes; exact per-plane byte
  ranges read by background threads (`FileExt::read_exact_at`) into preallocated
  Metal/host slabs; `F_RDAHEAD=0`/`F_NOCACHE=1`; SLRU + LFU admission; active
  layer pinning; prompt/prefill frequency seeding; router-first miss scheduling
  overlapped with shared/resident expert compute; and a next-layer gate
  prediction (~78% R@8) that schedules top missing experts early.
- Rustingstrata already had partial paths: generic `expert_cache.rs` +
  `gpu_model.rs` (CPU misses, blocking uploads), DeepSeek-family `Dev` per-expert
  VRAM cache (synchronous `htod` from mmap slices), and NemoChonk layer-level
  partition into resident VRAM preload, private read-only zero-copy host imports,
  and host staging.
- Decision: do not copy inferrax wholesale and do not port upstream's
  `Lend`/`ChunkDev`/`ways.rs`/`route.rs` refactor stack (#521/#531/#594/#698/#699/#702);
  local equivalents are faster and simpler.
- Local vs upstream M1 Max check (Q3_K_XL, `--pp 64 --tg 32 --threads 8`,
  `taskset -c 2-9`): upstream v1.9.2 `7badb0ae` measured **22.5–30.9 pp /
  3.2–4.2 tg tok/s**; local fork measured **181.7 / 43.5 tok/s**.

## Detailed results

### 1. MTP heads

- Added optional `--mtp-model` (and auto-discovery near the model) with
  `STRATA_NEMO_MTP_TRACE`, `STRATA_NEMO_CHECK_MTP`, `STRATA_NEMO_MTP_MIN_CTX`,
  `STRATA_NEMO_MTP_MIN_P`.
- Fixed nondeterminism in `verify_pair`/rollback (`be.sync()`, guarded rollback);
  deterministic decode improved from `1547 ms` to `1352–1356 ms`.
- Bench check with `--mtp-model $MTP --mtp 1` did not improve the prose
  benchmark and did not widen the memory sweet spot:
  - uncapped: pp 176.8 / tg 42.4
  - `ZERO_COPY_MB=29000`: pp 170.7 / tg 36.9
  - `ZERO_COPY_MB=24576`: pp 163.6 / tg 28.6
- DFlash2 (`--draft-model`, `spec_decode`, `src/nemochonk/dflash.rs`) remains
  independent and takes precedence over `--mtp-model`.

### 2. Prompt expert cache reseed

- `Dev::reseed` + prompt use counts (`NemoModel.uses`) re-seed the per-expert
  cache from actual prompt expert usage. Smoke test:
  `PROF reseed: 0 experts in 1 ms` (no-op when cache already covered).
- This became the foundation for the hot-expert cache below.

### 3. Expert stream foundation and NemoChonk wiring

- `src/expert_stream.rs` (~600 lines): exact byte spans, power-of-two slab
  classes, reader threads (`STRATA_EXPERT_STREAM_THREADS`, default 4), SLRU-ish
  protected/probationary promotion, layer/key pins, in-flight byte budget,
  stats; 6 unit tests.
- The stream path registers 56 MoE expert tensors when `STRATA_NEMO_STREAM=1`
  (`STRATA_NEMO_STREAM_MB`, default 512) and feeds slab slices via `overrides`
  to `Dev::nemo_moe_chunk_experts_dev`.
- Runtime checks:
  - default: `28/28 (0 staged)`, no pool.
  - forced staging (`STRATA_NEMO_PRELOAD_EXPERTS=0 STRATA_NEMO_RO_ZERO_COPY=0`):
    `20/28 (8 staged)`, output parity `OUT_SAME`, stats:
    `sources=56 entries=256 hits=289 requests=678 bytes_read=1024524288
    evictions=422 refused=0 errors=0 wait_ns=305368274
    resident=536870912 inflight=0`.
  - **Warm-cache prefill was slower with the stream**: `PROF 6 at 0: 934/872 ms`
    vs `680 ms` off (double copy, no GPU overlap), so the feature stays opt-in
    and default off; cold-storage evidence still missing.

### 4. Decode staging fallback fix

- Problem: when a decode-selected expert was missing from cache, the fallback
  called the whole-layer CPU `moe()` path, costing ~5–15 tok/s.
- Fix: use `Mat::staged()` plus `nemo_moe_finish_dev` `stage_weights` GPU path;
  `STRATA_NEMO_NO_DEV_STAGE` restores the old path.
- 1-staged-layer decode recovered from **33.1 → 38.8 tok/s**.

### 5. Memory/speed sweep (16-layer vs 28-layer sweet spot)

Setup: `STRATA_NEMO_PRELOAD_LAYERS=7`, stream off, `bench --pp 64 --tg 32`,
all runs `rc=0`; memory polled from `MemAvailable` every 0.2 s. `ZERO_COPY_MB`
caps mapped read-only layers; lowering it makes more layers staged.

| Config | Mapped / resident / staged | Peak delta | pp tok/s | tg tok/s | Approx freed |
|---|---|---:|---:|---:|---:|
| uncapped | 21 / 7 / 0 (28/28) | 47,600 MiB | 176.7 | 42.7 | baseline |
| `ZERO_COPY_MB=31000` | 20 / 7 / 1 | 46,342 MiB | 174.4 | 38.8 | ~1.6 GiB |
| `ZERO_COPY_MB=29000` | 19 / 7 / 2 | 44,447 MiB | 173.1 | 36.6 | ~3.2 GiB |
| `ZERO_COPY_MB=28000` | 18 / 7 / 3 | 43,060 MiB | 168.9 | 32.5 | ~4.9 GiB |
| `ZERO_COPY_MB=26000` | 17 / 7 / 4 | 41,466 MiB | ~163.5 | ~30.8 | ~6.5 GiB |
| `ZERO_COPY_MB=24576` | 16 / 7 / 5 (23/28) | 39,892 MiB | 162.6 | 28.3 | ~8.2 GiB |

Notes:

- `26000` log was truncated mid-line; treat its pp/tg/resident pair count as
  approximate.
- `STRATA_NEMO_PRELOAD_LAYERS=5` (21 mapped, 26/28, 2 staged) measured
  pp 164.5 / tg 36.0, worse than 19 mapped + 7 resident (pp 173.1 / tg 36.6):
  reduce mapped layers, not resident preload layers.
- MTP did not widen the sweet spot (see §1).
- Recommended balanced config before hot-cache work:
  `STRATA_NEMO_PRELOAD_LAYERS=7 STRATA_NEMO_ZERO_COPY_MB=29000` (2 staged,
  ~3.2 GiB freed, prefill ~98%/decode ~86% of baseline).
- Historical default briefly set `PRELOAD_LAYERS=7 ZERO_COPY_MB=24576
  HOT_MB=3072` (16 mapped + 7 resident + 5 staged); the combined DFlash2 +
  suffix sweep in §10 superseded it with `PRELOAD_LAYERS=23`,
  `ZERO_COPY_MB=0`, `HOT_MB=0` (23 resident + 5 staged, hot cache off, ~7 GiB
  freed, ~5-7% decode delta vs 28/28). Override via env or launcher config keys
  `preload_layers`, `zero_copy_mb`, `hot_mb`; for full 28/28 use
  `PRELOAD_LAYERS=999 ZERO_COPY_MB=999999 HOT_MB=0`.

### 6. Bounded hot-expert cache for staged layers

User insight: speed depends not only on how many experts fit, but **which**
experts are resident at each moment.

- Implementation:
  - `Dev` gained `fill_cap`, `set_fill_cap`, `expert_cache_bytes()` (excludes
    pinned bulk entries after fixing a bug where pinned experts consumed the
    cap) and refuses dynamic uploads past the cap.
  - `NemoModel` gained `hot_uses`, `hot_seeded`, `hot_enabled`, `hot_mb`,
    `hot_every`, `hot_swaps`, `hot_gain`.
  - First prompt seeds slots by per-layer expert use counts
    (`seed_hot_experts`); remaining capacity auto-fills missed routed experts on
    first decode use; `maybe_adapt_hot` periodically calls `Dev::reseed` with
    decode counts.
  - Env: `STRATA_NEMO_HOT_MB` (cap in MiB; **opt-in**, default 0),
    `STRATA_NEMO_HOT_EVERY` (default 16 tokens; 0 disables swaps),
    `STRATA_NEMO_HOT_SWAPS` (default 8), `STRATA_NEMO_HOT_GAIN` (default 0.02),
    `STRATA_NEMO_HOT_TRACE=1` (HOT_SEED/HOT_ADAPT/HOT_ROUTES).
- Prompt skew observed with `pp 64`: only **560 unique experts across the 5
  staged layers** (112 of 512 per layer), so prompt-top seeding covers a large
  fraction of routes.
- Measurements (`ZERO_COPY_MB=24576`, 16 mapped + 5 staged; `--pp 64 --tg 32`
  unless noted):

| Config | Seeded | tg tok/s (range) | Notes |
|---|---:|---:|---|
| no hot cache (`nohot_final`) | — | 31.1 (28.0–32.8) | prefill 169.2 |
| `HOT_MB=512` | 160 | 34.8 (33.5–35.6) | prefill 161.1 |
| `HOT_MB=1024` | 321 | 31.7 (22.3–36.6) | prefill 167.9 |
| `HOT_MB=1536` | — | 34.3 / 38.5 | variance |
| `HOT_MB=2048` | 560 | 37.9 (37.2–38.3) | prefill 174.5 |
| `HOT_MB=3072` tg128 | 560 | 39.4 (36.7–40.8) | prefill 178.3; 0 routed misses |
| `HOT_MB=2432` tg128 | — | 39.4 (37.1–40.8) | prefill 184.1; 153 miss events |
| `final_3072` tg32 | — | 35.0 (23.8–40.9) | prefill 180.8; 0 misses; one cold rep |

- HOT_SEED for 3072: `seeded=560 uploaded=1785.0MiB candidates=560`;
  `HOT_ROUTES` at tg128: `hits=19050 misses=0`.
- Memory: `delta_peak` roughly 39.8–41.9 GiB; `min_avail` roughly 15.5–18.2 GiB
  (baseline un-cached ~47.6 GiB peak).
- Rejected/corrected experiments:
  - `STRATA_NEMO_HOT_WARM=1` (`madvise(WILLNEED)`) reported
    `8160.0MiB in 263 ms` with no clear throughput gain.
  - `STRATA_NEMO_HOT_WARM=2` (touch every page) took ~10.4 s single-threaded;
    initially rejected, later made default in parallel form.
  - Early adaptive swaps (`HOT_EVERY=8`) showed no clear gain over static seeding
    and high variance.
  - Initial `fill_cap` bug gave `HOT_SEED seeded=0`; fixed by excluding pinned
    bulk entries.
- Parity: `generate -n 48` hot on/off identical; `forge test --lib
  deepseek::mat` 51/51 and `nemochonk` 71/71 passed after final tuning.

### 7. Default page-cache warm + async route-history prefetch

- **`warm_staged_pages`** runs by default during model load when any MoE layer
  is staged (`STRATA_NEMO_WARM=0` disables; `STRATA_NEMO_WARM_THREADS` overrides
  width, default min(available,8)):
  - issues `weights::will_need` (whole staged expert tensor ranges), then
  - touches every page in parallel 2 MiB work segments.
  - Warmed **8,160 MiB in 4.4–4.6 s** on M1 Max (down from 10.4 s single-thread).
  - Pages remain clean reclaimable OS page cache; not pinned device/host memory.
    With `STRATA_PRELOAD=0` the existing whole-file preload path is disabled, so
    this targeted warm is what loads only the staged layers.
- **`prefetch_predicted`** at the start of each `forward_dev` token sends ranges
  for the previous token's routed experts in staged layers to
  `weights::Prefetch` background thread **only if not VRAM-resident**. It records
  routes via `record_route` during the decode fallback; `STRATA_NEMO_PREFETCH=0`
  disables. It skips resident/cached experts, so hot-cache configs do almost no
  extra work; it is route-history prediction (previous token/upcoming layers),
  not an actual next-layer gate prediction.
- Historical 16-layer measured config (superseded by §10's combined sweep):
  `STRATA_NEMO_PRELOAD_LAYERS=7 STRATA_NEMO_ZERO_COPY_MB=24576
  STRATA_NEMO_HOT_MB=3072` (warm + prefetch on):
  - `bench --pp 64 --tg 32`: **prefill 188.3 tok/s; decode 41.2 (37.3–43.2) tok/s**
    (best run; another tg32 run measured 37.9 (31.1–42.2) under host load).
  - `bench --pp 64 --tg 128`: **prefill 182.4 tok/s; decode 38.2 (32.2–41.5)
    tok/s**, `HOT_ROUTES hits=19050 misses=0`.
  - Peak memory `delta_peak` ~40.96–42.16 GiB; `MemAvailable` min ~14.5–15.7 GiB;
    still frees ~5.7–6.6 GiB versus 28/28 baseline while keeping 16 mapped layers.
  - Warm startup adds ~4.5 s to model load.
- Caveat: page warm removes cold **file page** faults, but a long first decode
  still pays a one-time GPU auto-fill copy for experts not seen in the prompt
  (e.g. `--tg 128` first rep can dip below 35 while later reps run ~40–43).
  True async VRAM upload / next-layer gate prediction remains a larger follow-up.
- Parity/validation after the page-warm/prefetch change:
  - `generate -n 32` with hot cache off vs on: identical output.
  - `forge test --lib nemochonk`: 71 passed.
  - `forge test --lib deepseek::mat`: 51 passed.
  - Known pre-existing timing-sensitive test in full lib runs:
    `serve::progress_tests::failed_prefill_keeps_the_count_it_really_read`
    (flaky in batch; passes alone unless otherwise noted).

### 8. MTP drafter tuning vs optimized DFlash2

Measured on the 28/28-layer model (`--ctx 2048 --threads 8 -n 128`) with the
common env from the DFlash/MTP head-to-head and no layer caps:
`STRATA_PRELOAD=0 STRATA_NEMO_FAST=1 STRATA_VK_MM=1 STRATA_VK_COOP_A8=1
STRATA_DS_GPU_FRACTION=0.78 STRATA_NEMO_PRESSURE_SOME_MAX=25
STRATA_NEMO_PRESSURE_FULL_MAX=25 STRATA_NEMO_SWAP_DELTA_MAX_MB=1024`.
Prompts: CODE = LRU-cache implementation; PROSE = ocean-navigation essay.
Sampled flags: `--temp 1 --top-p 1 --min-p 0.005 --seed 713`. DFlash2 used
`STRATA_DFLASH_Q4=1 BLOCK=2 HEAD_ROWS=65536 HISTORY=4096 MASK_RMS=3e-05
NEMO_FUSE_VERIFY=1` (plus `Q_MODE=minp Q_SCALE=1.0` on sampled PROSE).

What profiling found in MTP (`STRATA_NEMO_MTP_TRACE=1`):
- verify dominates: **~32 ms per verified pair**;
- per-draft head cost (~5 ms with a truncated head) splits into prep ~0.7 ms,
  attention ~0.8 ms, head MoE ~2.1 ms, head GEMV ~0.8 ms, draft-prob ~0.3 ms;
- the full 262144-row head GEMV cost ~1.9 ms and the host argmax/prob ~1.4 ms;
- every rejected draft paid a separate **~33 ms single-token rollback forward**;
- verify-snapshot allocation was refused 10–19 times per 100 rounds on PROSE
  sampled/greedy under swap-counter churn (`swap I/O ... above per-check
  threshold`), wasting a draft and shrinking accepted drafts.

Changes now carried on `main` (originally developed on `experiment`):
- **Deterministic chunked draft probability** (`par_chunks(4096)` with ordered
  reduction): parallel `exp`, reproducible min-p admission and greedy stream.
- **MTP draft head vocabulary-row truncation**: default 65536 rows
  (`STRATA_NEMO_MTP_HEAD_ROWS=N`; `0` = full 262144). Target always verifies
  against the full vocabulary; only proposals are restricted. Cuts head GEMV
  ~1.9 → ~0.8 ms and draft-prob ~1.4 → ~0.3 ms per draft.
- **Rejection re-draft protocol** (`Head::reject_draft` + `mtp_feed`): on a
  rejected draft, restore the trunk to the anchor state, retain the anchor's
  hidden row, and immediately draft for the correction token and verify that
  pair, instead of a separate single-token correction forward. Greedy and
  sampled token streams at the same config are byte-identical to the old
  rejection protocol; fewer wasted forwards cuts ~300 ms of rejection cost.
- **MTP pair snapshot reserve + relaxed admission**: `ReserveOptions::
  from_env_runtime_mtp` reserves `max_verify_nt=2`; relaxed optional admission
  (`check_optional_headroom_relaxed`) still enforces live headroom/telemetry
  but ignores transient PSI and unrelated swap-counter churn for the small
  pair snapshot. Verified failures on the measured prompts dropped to 0.
- **MTP head MoE GPU routing** with host router bias (`nemo_moe_chunk_route`
  supports `bias_host`, `gemvn` for `nt <= 4`), plus a generic deterministic
  parallel `ops::argmax` (ordered chunk reduction) that cut ~80–100 ms from
  greedy MTP decode sampling over 262144 logits.

Measured comparison (representative runs; host load alone caused ±5–10%
run-to-run variation, so treat single runs as approximate):

| Case | MTP before tuning (old flow, full head) | MTP tuned (`main`) | DFlash2 HR65536 |
|---|---|---|---|
| CODE greedy | 2992.5 ms (42.8 tok/s) | **2656–2750 ms (48.2–46.6 tok/s)** | 2676.1 ms (47.5 tok/s) |
| CODE sampled | 2993.7 ms (42.8) | **2782.8 ms (46.0)** | 2842.2 ms (45.0) |
| PROSE greedy | 3321.7 ms (38.5) | **3054.3 ms (41.9)** | 2816.7 ms (45.1) |
| PROSE sampled | 3385.3 ms (37.8) | **2939.6 ms (43.5)** | 3826.2 ms (33.2) |

Result: tuned MTP is ahead of optimized DFlash2 on CODE greedy (within run
noise; best run ahead), CODE sampled, and PROSE sampled (large win, where
DFlash's sampled draft acceptance collapses); DFlash2 still wins PROSE greedy
because its draft acceptance is higher (60.8% vs MTP's ~55% at this head
truncation) and its per-draft overhead is lower.

Validation after the tuning changes:
- `forge test --lib nemochonk`: 71/71; `deepseek::mat`: 51/51; `ops` tests
  18/18; full `forge test --lib`: 639 passed, 1 known flaky
  `serve::progress_tests::failed_prefill_keeps_the_count_it_really_read`
  (passes alone).
- `STRATA_NEMO_CHECK_MTP=8` on CODE: verify argmax matches host forward on all
  checked pairs (rel err ~4e-4–1.6e-3).
- Old vs new rejection protocol at identical config: identical output bytes on
  CODE greedy, PROSE greedy and PROSE sampled; fail count 0.

Remaining MTP gaps / next levers:
- Fused greedy verification (`verify_block_argmax` + `read_verify_argmax`, as
  DFlash uses) instead of full two-row logits readback + host argmax in
  `decode` (~0.7 ms/pair and avoids full-logit scans on greedy).
- Head MoE `relu2_chunk` Q8_0 SoA grouped GEMM is ~1.2 ms/draft; a Q8→MXFP4
  repack or a fast Q8_0 SoA MoE kernel could cut ~0.5–0.7 ms/draft.
- Adaptive plain fallback if MTP acceptance/low min-p skips make speculative
  decode slower than single-token decode on an unusual prompt.

## 9. NemoChonk context suffix / n-gram decoding

Implemented `--spec-type` for NemoChonk and ported it to `main`;
This sweep used DFlash2 with suffix cap 3.

- `src/ngram.rs` `NgramDrafter` is now wired into NemoChonk. `suffix_decode`
  handles standalone context suffix/ngram drafting; `spec_decode` accepts a
  `NgramDrafter` and prefers its draft when non-empty, falling back to DFlash2
  on no match. Standalone `--spec-type` takes precedence over `--mtp-model`
  (warned in `own_warn`); suffix + DFlash2 is supported in `generate` and
  `serve`.
- Exact sampled verification treats the deterministic suffix proposal as
  `q(d)=1`: `verify_ngram_draft` uses `Sampler::accept_topk` / `accept` and new
  `Sampler::accept_filtered`; greedy verification uses top-1 logits (or fused
  argmax at widths two/four). `NgramDrafter` history is begun from `m.toks`
  after prefill and advanced with accepted tokens on every path.
- Snapshot reservation is sized by new
  `ReserveOptions::from_env_runtime_mtp_spec` /
  `NemoModel::new_with_draft_mtp_spec`: width `min(draft_max + 1,
  MAX_VERIFY_NT=16)`. At default `--spec-draft-n-max 16` this adds about 444
  MiB of verify snapshot/reserve; at `--spec-draft-n-max 3` about 108 MiB.
- Verification width matters on NemoChonk: `forward_prefill_dev_ex` uses the
  direct GPU MoE route only for `nt <= 4` unless `STRATA_NEMO_DIRECT_WIDE=1`;
  wider suffix blocks go through grouped verify (slower, and batched numerics
  can move a near-tie greedy token). DFlash2's `STRATA_NEMO_FUSE_VERIFY=1`
  path handled wider suffix rounds with output parity in measurements.

Measured (COMMON env, `--ctx 2048 --threads 8 -n 128`, greedy unless noted):

- Prompt repeating a sentence (`Repeat the following sentence three times...`)
  DFlash2 alone: 78 rounds, 50/78 drafts accepted, total 2638.6 ms (48.5
  tok/s). DFlash2 + `--spec-type suffix --spec-draft-n-max 3`: 51 rounds,
  77/103 drafts accepted, 27 suffix rounds accepting 64/79 suffix drafts,
  draft 95.1 ms, verify 2191.9 ms, total 2291.9 ms
  (**55.85 tok/s**, +15%), greedy output byte-identical to plain/DFlash2.
  Default suffix width 16: 33 rounds, 95/144 drafts accepted, 10 suffix rounds
  82/121 accepted, total 2497.7 ms (**51.25 tok/s**), same output.
- Standalone suffix on the same prompt: `--spec-draft-n-max 1` (nt=2 direct)
  decoded 128 tokens in 2656.5 ms vs plain 2857.7 ms, output byte-identical;
  cap 3 ended at EOS after 86 tokens in 1860.7 ms; default cap 16 was
  3035.7 ms vs plain 2857.7 ms because wide grouped verify plus rejected draft
  rows outweighed acceptance. Standalone suffix is therefore modest on its own;
  DFlash2 hybrid is the useful mode.
- DFlash2 + suffix cap 3 on ordinary prompts: CODE greedy 2642.5 ms (48.06
  tok/s; 2 suffix rounds), CODE sampled 2752.5 ms (46.50; 1 suffix round),
  PROSE greedy 2973.9 ms vs DFlash2-only 2951.2 ms (same 85 rounds / 42
  accepted; within noise), PROSE sampled 2901.6 ms (43.77; 2 suffix rounds).
- Server smoke tests passed for standalone suffix (`done` timing) and
  DFlash2+suffix (`timings.draft_n=10, draft_n_accepted=8`, label
  `FlashCascade (DFlash + suffix/ngram)`).

Tests: `forge test --lib nemochonk` 72/72; `ops` new filtered-accept parity
test passes; `memory` reserve-width test extended and passes.

### Default DFlash2 + suffix + target-residency configuration

- Later tuning (adaptive Dinkelbach controller, adaptive suffix probing, direct-wide
  verify, and full expert coverage) supersedes the historical §10 sweep below.
  Current defaults: `STRATA_DFLASH_BLOCK=8` with `STRATA_DFLASH_CONTROLLER=1`,
  `STRATA_NEMO_DIRECT_WIDE=1`, `STRATA_NEMO_SUFFIX_MAX=15`, and full expert coverage via
  `STRATA_NEMO_PRELOAD_LAYERS=28`, `STRATA_NEMO_ZERO_COPY_MB=4096`, `STRATA_NEMO_HOT_MB=0`.
  On the 62 GiB M1 Max this preloads 26 resident MoE layers and maps the remaining 2
  read-only (28/28 coverage, 0 staged). Measured greedy, ctx 2048, 8 threads, n=128:
  prose verify ~32.5 -> ~25.5 ms/round (~41 -> ~50 tok/s base, ~52 with scorer), fib/list
  ~88-89 tok/s. Mapped layers are file-backed/reclaimable; `PRELOAD_LAYERS=23
  ZERO_COPY_MB=0` restores the older ~5.8 GiB-smaller partial-residency footprint.
- Depth-controller and 3-row verify fixes (2026-12-31): `request_draft_k` now ramps
  requested width `1 -> 2 -> 4 -> max_k` after 2/4/6 fully-accepted requested-width
  rounds (previously a 6-round gate was unreachable because the streak was capped at 4);
  verify observations use the actual verified width, and truncated narrow rounds do not
  ramp requested width. `verify_cost_ms` anchors unseen row widths to the nearest measured
  EMA and uses the measured target curve (~27 ms at 2 rows, ~34 ms at 3, ~42 ms at 4).
  New `MAX_M=3` Vulkan kernels specialize the 3-row verify path for Q6_K/Q5_K/Q8_0/F32/BF16
  GEMVs, fused `relu_sqr`/`add`, and fused Q5_K argmax, avoiding the unused 4th padded row
  of the old m4 fallback. On a block-3 probe (`n=32`, greedy, ctx 2048): rows-3 verify
  mean **37.77 -> 34.34 ms (-9.1%)**, stage total **48.0 -> 44.1 ms/pass**, decode
  **32.40 -> 34.44 tok/s (+6.3%)**; greedy text was identical with the new kernels on/off.
  Residual: 3-row verify still costs ~7 ms more than 2-row, and prose acceptance ~50-58%
  keeps Dinkelbach mostly at depth 1; further gains need 3-row GDN/attention/route work or
  higher drafter acceptance.
- `run-nemochonk-q3.sh` auto-attaches DFlash2 and `--spec-type suffix
  --spec-draft-n-max 15` for both `generate` and `serve` when no draft/MTP/spec-type
  was supplied. Overrides: `STRATA_DFLASH=0` disables DFlash2 and the default suffix
  attachment; `--spec-type none` or `STRATA_NEMO_SUFFIX=0` disables suffix;
  `STRATA_NEMO_SUFFIX_MAX=N` changes the auto cap; `STRATA_DFLASH_CONTROLLER=0` falls
  back to fixed-width drafting/verification.
- `nemo-launcher` defaults `suffix=True`, `suffix_draft_max=15`, `dflash_block=8`,
  `preload_layers=28`, and `zero_copy_mb=4096`, forwards
  `--spec-type suffix --spec-draft-n-max 15` in `build_cmd` (or `--spec-type none` when
  disabled), shows suffix state in status/TUI/logs, and supports `--no-suffix`,
  `--suffix-max N`, and TUI key `u` cycling off/3/15 (persisted in `launcher.json`;
  older configs inherit the new defaults via `load_cfg`).
- `tools/nemo_speed.py --plain` disables both DFlash2 and suffix.

The earlier cap of 3 reflected a direct verify path limited to four rows.
The current controller can use direct GPU MoE verification through 16 rows.

### 10. Combined DFlash2 + suffix + partial-residency sweep (2026-12-31)

All runs used the serving HTTP chat API through `run-nemochonk-q3.sh serve`
with the default DFlash2 (`q4/B2/HR131072/H4096/adapt1/fuse_verify1`) and
suffix cap 3 (unless noted), `--ctx 2048 --chunk 2048 --threads 8`,
`STRATA_DS_GPU_FRACTION=0.78`, reload-or-warm per config, then a warmup and two
measured 128-token requests per prompt. Prompts: CODE greedy/sampled, PROSE
greedy/sampled, REPEAT greedy. Peak memory is the minimum `MemAvailable`
polled every 0.1 s minus the pre-launch baseline; baseline full 28/28 was
~48.8 GiB. `HOT_MB=0`, `ZERO_COPY_MB=0` except where noted; profiles differ by
resident preload vs read-only mapped split.

| Profile (`PRELOAD_LAYERS` / `ZERO_COPY_MB` / `HOT_MB`) | Mapped/resident/staged | Peak delta MiB (freed) | code_g | prose_g | repeat_g | code_s | prose_s |
|---|---|---:|---:|---:|---:|---:|---:|
| `999/999999/0` (28/28) | 21 / 7 / 0 | 48,827 (0) | 46.87 | 44.01 | 49.28 | 46.48 | 44.05 |
| `999/0/0` (23 resident) | 0 / 23 / 5 | 41,766 (~6.9 GiB) | 43.86 | 40.52 | 46.34 | 40.16 | 44.23 |
| `22/0/0` | 0 / 22 / 6 | 40,277 (~8.3 GiB) | 42.12 | 39.01 | 44.70 | — | — |
| `21/0/0` | 0 / 21 / 7 | 38,677 (~9.9 GiB) | 39.37 | 37.35 | 42.09 | — | — |
| `20/0/0` | 0 / 20 / 8 | 37,233 (~11.3 GiB) | 37.80 | 36.45 | 39.75 | — | — |
| `7/31000/0` | 20 / 7 / 1 | 47,464 (~1.3 GiB) | 44.43 | 41.45 | 46.97 | — | — |
| `7/29000/0` | 19 / 7 / 2 | 45,621 (~3.1 GiB) | 42.64 | 39.53 | 44.86 | — | — |
| `7/28000/0` | 18 / 7 / 3 | 43,836 (~4.9 GiB) | 40.04 | 37.87 | 45.18 | — | — |
| `7/26000/0` | 17 / 7 / 4 | 42,485 (~6.2 GiB) | 38.87 | 36.88 | 42.16 | — | — |
| `7/24576/0` | 16 / 7 / 5 | 40,923 (~7.7 GiB) | 37.78 | 36.02 | 41.87 | 36.70 | 38.85 |
| `7/24576/3072` (previous default) | 16 / 7 / 5 + hot | 43,709 (~5.0 GiB) | 24.41 | 33.12 | 35.80 | 24.53 | 35.39 |

Key findings:

- **Resident preload-first dominates the mapped/resident split** under combined
  speculative decode: at 23/28 layers resident, decode is 43.9/40.5/46.3 on
  CODE/PROSE/REPEAT with ~6.9 GiB freed, whereas the previous 16 mapped + 7
  resident + 5 staged profile gets 37.8/36.0/41.9 at ~7.7 GiB freed and the
  previous `HOT_MB=3072` default collapses to 24.4-35.8 tok/s while freeing
  only ~5.0 GiB. The hot cache caused high miss/staging churn in speculative
  verify (`HOT_ROUTES hits=746 misses=854`); static `HOT_EVERY=0` was equally
  slow, so the hot cache is off by default again.
- At the same ~7 GiB freed target, 23 resident + 5 staged is ~6 tok/s faster
  than 16 mapped + 7 resident + 5 staged; 22 resident + 6 staged frees ~8.4
  GiB at ~42/39/45 tok/s. This sweep selected `PRELOAD_LAYERS=23`,
  `ZERO_COPY_MB=0`, `HOT_MB=0` (23 resident + 5 staged, ~7 GiB freed, ~93% of
  full-resident decode).
- DFlash2-only vs DFlash2+suffix on 23 resident: CODE greedy 44.19 vs 43.86
  (within noise), PROSE 40.22 vs 40.52, REPEAT 44.14 vs 46.34, CODE sampled
  41.34 vs 40.16, PROSE sampled 40.67 vs 44.23. On REPEAT the prior 28/28
  suffix gain (48.5 -> 55.85 tok/s on raw `generate`) remains clear; under
  the chat API template the suffix gain is smaller/noisier.
- HR65536 vs HR131072 was within noise on both 28/28 (45.84/44.78/49.83 vs
  46.87/44.01/49.28) and 16 mapped (37.08/36.54/42.09 vs 37.78/36.02/41.87);
  keep `HEAD_ROWS=131072`.
- Outputs match full 28/28 where the staged path is numerically equivalent, but
  5 staged layers can change near-tie greedy tokens (e.g. REPEAT digest differs
  between 28/28 and 23-resident). This is the expected paired-verify/staged
  numeric sensitivity documented earlier, not a load failure.
- Earlier `PRELOAD_LAYERS=999 ZERO_COPY_MB=0 HOT_MB=0` suggestion was **wrong**
  for restoring 28/28: with `ZERO_COPY_MB=0` and unlimited preload it becomes
  23 resident + 5 staged. Use `ZERO_COPY_MB=999999` (or both `999/999999/0`) for
  full 28/28.

Validation after updating defaults: `bash -n run-nemochonk-q3.sh`;
`python3 -B -m py_compile nemo-launcher tests/launcher.py`;
`python3 -B tests/launcher.py` 11/11; the 0.78 sweeps above confirm 23/28
coverage (5 staged), and a cold-start `run-nemochonk-q3.sh generate` smoke
with the new defaults logged `11776 of 14336 expert pairs resident`, `expert
coverage 23/28 layers (5 staged)`, `warmed 7248 MiB`, and DFlash2 loaded;
`git diff --check` clean.

## Recommended production invocation

```bash
STRATA_PRELOAD=0 STRATA_NEMO_FAST=1 STRATA_VK_MM=1 STRATA_VK_COOP_A8=1 \
STRATA_DS_GPU_FRACTION=0.78 \
STRATA_NEMO_PRESSURE_SOME_MAX=25 STRATA_NEMO_PRESSURE_FULL_MAX=25 \
STRATA_NEMO_SWAP_DELTA_MAX_MB=1024 \
STRATA_NEMO_PRELOAD_LAYERS=23 \
STRATA_NEMO_ZERO_COPY_MB=0 \
STRATA_NEMO_HOT_MB=0 \
taskset -c 2-9 ./target/release/rustingstrata bench \
  --model "$MODEL" --gpu --backend vulkan --ctx 2048 \
  --pp 64 --tg 128 --threads 8
```

Defaults now active: staged page-cache warm on (`STRATA_NEMO_WARM=0` to
disable), async route-history prefetch on (`STRATA_NEMO_PREFETCH=0` to
disable), hot cache off (`STRATA_NEMO_HOT_MB=0`; it is opt-in and regressed
combined DFlash2+suffix decode in the sweep). For ~8.4 GiB freed use
`STRATA_NEMO_PRELOAD_LAYERS=22`; for 28/28 use
`STRATA_NEMO_PRELOAD_LAYERS=999 STRATA_NEMO_ZERO_COPY_MB=999999
STRATA_NEMO_HOT_MB=0`.

### Production serving (nemo-launcher + Vibe 3.2.9)

```bash
nemo-launcher start          # detached, targets 28-layer coverage
nemo-launcher status         # PID, coverage, cache hit, DFlash2 acceptance, VRAM/RAM/PSI
nemo-launcher restart        # relaunch only after successful drain
nemo-launcher stop
nemo-launcher logs -f        # follows rotation (tail -F)
```

Start and restart reject corrupt configuration before stopping the engine.
The launcher serializes launches and saves settings atomically after its startup check.
SIGTERM drains requests and lets the model close its session writer. The launcher
returns an error after 180 seconds unless an explicit `--force` permits interruption.
The log sink rotates at 16 MiB and retains one backup. Startup defaults to
`STRATA_NO_UPDATE_CHECK=1`.

Vibe config (`~/.vibe/config.toml`) uses provider `rustingstrata` at `http://127.0.0.1:8080/v1`, model
`nemochonk-q3` alias `nemochonk`, and `[session_logging] generate_titles = false`: Vibe's session-title utility has a
6 s first-output timeout, while a cold ~2.4k-token title prefill takes ~6.1 s on NemoChonk; disabling titles avoids
the failed background call and its wasted prefill. Headless/structured sessions work without titles.

Verified serving surface for NemoChonk: `/v1/chat/completions` (streaming/non-streaming, tools and `tool_choice`,
parallel tool calls off, JSON object mode, stop sequences, `max_tokens`, reasoning effort low/high/max and
`thinking_budget`, `return_progress` prompt-progress chunks including cancellation), `/v1/messages/count_tokens`
(Anthropic-shaped count rendered with the same NemoChonk prompt/tool paging), `/tokenize`, `/detokenize`, `/props`,
`/health`, `/api/stats`, `/metrics`; `/v1/messages` remains 400 with a pointer to `/v1/chat/completions` and `/slots`
is 501. Requests are serialized by the single slot; prefix/anchor caching, RAM/NVMe park restore, side requests,
disconnect cancellation at prefill chunk boundaries, and 32k+ prompt progress were verified. A 32k cold prompt
prefilled at ~407 tok/s and replayed from cache in ~0.13 s; the 180k context boundary rejects over-limit prompts with
the clear `prompt is too long` 400.

## Experimental long-context prefill and DFlash calibration

Both switches default off. Rebuild with `forge build --release --bin rustingstrata`.
For a controlled comparison, keep the same launcher profile, prompt, context,
sampling settings and chunk ceiling. Enable one switch per run.

- `STRATA_NEMO_AUTO_CHUNK=1` uses the configured 2048 or 4096 chunk as the
  workspace ceiling. Once the cached position reaches 2048, each prefill
  segment times full, half, half and full chunks in each 32,768-token band.
  Half wins if its measured time per token is over 5% lower. Other ceilings
  stay fixed. Short segments may end before a decision. A cache restore
  starts probing at the restored position. Different batch shapes may
  change floating-point rounding.
- `STRATA_DFLASH_CALIBRATE=1` with `STRATA_DFLASH_CONTROLLER=1` adjusts the
  estimated acceptance odds using a shared slope and seven position offsets.
  Every 64 chain rounds it refits on up to 4096 labels from this request. Only
  matched tokens and the first rejection train the estimate. Suffix, copied
  and tree paths are excluded. Target verification and sampling stay intact.

Measure prefill using differences between prompt progress timestamps and
processed counts after 150,000 uncached tokens. Exclude cache hits and compare
against fixed 1024 and 2048. In `Dev::nemo_attn_chunk_dev`, 16,777,216 score
elements fit only 110 queries at an end position of 152,048. A 2048-row
chunk therefore needs 19 selection tiles per sparse layer. Outer chunk
tuning cannot remove the growing index scan. For decoding compare committed
tokens per second, draft and verify time with `STRATA_DFLASH_PROF=1`, including
a plain decoding baseline.

[Splash M1](https://paperniuk.com/splash-m1/) benchmarks Qwen on Metal.
Its [verification budget](https://github.com/paperniuk/splash/blob/f34f610b267bd6a275e04fabdf6841d0f7193b66/runtime/model/VerifyBudget.hpp)
fits a shared slope and position intercepts for tree candidates. Strata
fits chain probabilities with the same prior and a damped Newton update.
The first experiment below used a simpler intercept-only update.
[Splash's drafter](https://github.com/paperniuk/splash/blob/f34f610b267bd6a275e04fabdf6841d0f7193b66/runtime/model/DFlashDraft.cpp)
also chooses vocabulary subsets from recent tokens and the anchor.

### M1 Max verification and upstream comparison

Release build on Aurora Linux, M1 Max Borealis Mesa 27.0.0-devel, 180,000
context, 2048 ceiling, 8 threads, Q3_K_XL. Each configuration ran in its
own local HTTP server with parking disabled and a 32-token warmup. One
greedy 256-token response per prompt, using server decode timings. Both
speculative configurations used the launcher defaults including suffix
drafting. Short prompts fit a single chunk, isolating calibration.

| Prompt | Plain tok/s | Stock DFlash + suffix | Calibrated + suffix |
| --- | ---: | ---: | ---: |
| Explain the physical processes behind ocean currents in 500 words. | 34.65 | 42.86 | 42.86 |
| Write a complete Python implementation of a weighted LRU cache with TTL and unit tests. | 33.44 | 42.92 | 42.73 |

The streamed reasoning and content concatenated to the same text across
both speculative runs. Plain matched prose but differed on code. Stock
accepted 95/176 drafts on prose and 93/180 on code. Calibration yielded
95/176 and 94/178. Stock target verification took 31.9 and 31.6 ms per
round versus 5.1 and 4.9 ms drafting. On code the stock path proposed
180 tokens over 162 rounds including suffix. The controller requests only
one proposal until two full accepts, leaving little width for calibration
to change. Keep calibration off for now.

[Splash 1.9.3](https://github.com/incoai/splash/blob/1.9.3/docs/release-notes/1.9.3.md#mistral-5-nano)
reports single-request greedy HTTP results for Mistral 5 Nano (NemoChonk).
These use different GPUs, quants and prompts. They provide no M1 or 150k
baseline.

| Hardware and file | 8k–30k prefill tok/s | Prose tok/s | Code tok/s |
| --- | ---: | ---: | ---: |
| M5 Pro 16 GPU cores, 48 GB, IQ3_XXS, 28G limit | 1950–2100 | 80 | 105–115 |
| M5 Max 32 GPU cores, 36 GB, UD-IQ2_XXS, language only | 4100–4150 | 145–155 | 200–205 |

Two upstream details matter for a port.

1. [tlwu's checkpoint](https://huggingface.co/tlwu/NemoChonk-Nano-95B-A7B-DFlash2)
   uses causal draft attention, five sliding-window layers and normalized
   mixer inputs 5, 21, 39, 57 plus final readout 72. The installed TensorFold
   GGUF lists 0, 10, 19, 29, 39. The converter now marks causal readouts.
   The loader maps them to fused block ends 2, 11, 21, 31, 39. The next
   normalized mixer input or final normalized head supplies the tap. This
   path uses Vulkan split attention, a 2048-token window, 16 query heads,
   two KV heads and no FP8 simulation. Full checkpoint activation parity
   with the training implementation remains unverified.
2. Splash's [indexer](https://github.com/incoai/splash/blob/0f6074d4fb75d46f692ba410fe993916ae7b6cec/runtime/ops/TokenIndexer.cpp)
   samples scores and bounds candidate counts beyond 6144 tokens. Its
   [selection kernel](https://github.com/incoai/splash/blob/0f6074d4fb75d46f692ba410fe993916ae7b6cec/runtime/metal/kernels/shared/token_indexer.metal#L410-L420)
   handles missed bounds on device per row. The new Vulkan selector samples
   every 16th score, then counts and compacts a conservative shortlist.
   For fewer than 2048 or more than 3072 survivors it uses dense radix on
   that row. Both paths break ties by earliest ID and emit ascending IDs.
   No overflow flag crosses to the CPU. The earlier opt-in index filter
   remains separate and takes precedence when enabled.

### Cold prefill through 172,819 tokens

Initial run with dynamic chunks and intercept-only calibration. The prompt repeated ` The rain fell softly on the roof.`
21,600 times followed by ` Describe the weather.` This synthetic input
measures context scaling and has unusually repetitive expert routing.
No cached tokens. Prefill took 459.60 s (376.0 tok/s). HTTP progress
timestamps give 425.4 tok/s through 32,768 and 329.8 tok/s from 151,552
to completion. The subsequent 64 tokens decoded at 34.1 tok/s.

| Context band start | 2048 probe tok/s | 1024 probe tok/s |
| ---: | ---: | ---: |
| 0 (after dense prefix) | 447.0 | 423.8 |
| 32768 | 419.4 | 397.0 |
| 65536 | 392.2 | 373.7 |
| 98304 | 370.2 | 353.3 |
| 131072 | 350.2 | 333.5 |
| 163840 | 330.1 | 317.7 |

These are interleaved probe timings in one run. The controller stayed at
2048 after every comparison. Keep fixed 2048 as the default.

### DFlash2 checkpoint and depth sweep

The alternative draft comes from tlwu revision
`9ab9d4aa5aa89e631f4f2e8b640e96e03943abd6`. Point `NEMO_DRAFT_MODEL`
at the converted `model-dflash-q8_0.gguf` file. Older conversions without
`dflash.causal_readout` need reconversion from the original safetensors
and config. The Q3 launcher repacks to Q4 in memory by default.

Use `STRATA_DFLASH_SCORER=''` to disable the TensorFold scorer for tlwu.
`STRATA_DFLASH_AUTO_VOCAB=1` limits the draft head to a power-of-two
prefix covering the anchor and 63 preceding IDs, subject to a 32768 floor
and the configured head ceiling. The target still uses its full head.
With `STRATA_DFLASH_TREE=3`, a greedy rejection at the first proposal can
reuse the anchor's recurrent state and taps and verify one reachable
alternative. This avoids replaying the anchor or running impossible
siblings. It does not evaluate a parallel multi-level tree.

Before enabling fused argmax for requests with a banned token. Same short
prompts as above, one run each, block 4, controller on, adaptive
plain fallback off, automatic vocabulary on, suffix cap 15.

| Draft | Prose tok/s | Code tok/s | Accepted drafts, prose and code |
| --- | ---: | ---: | --- |
| tlwu Q4 | 42.99 | 42.09 | 104/170 and 101/176 |
| tlwu Q8 | 42.45 | 41.82 | 106/169 and 106/174 |
| TensorFold Q4 with launcher scorer | 40.11 | 40.02 | 97/178 and 94/178 |

The prose outputs matched across these runs. Code outputs differed, so
these are throughput comparisons on the same prompts, not identical
token streams. The stock launcher in the earlier run was competitive.
Keep TensorFold and the fixed vocabulary default.

The full calibration fit produced 43.19 and 42.78 tok/s in a separate
run at a 4096 ceiling before the fused head change. A cold 18419-token
probe at that ceiling timed 4096 at 415.6 and 2048 at 411.5 tok/s.
This small early-context difference does not establish a long-context
advantage for 4096.

Ordinary chat disables the tool-call token without a tools list. Greedy
verification now uses fused argmax for these requests too. If the banned
token wins, recompute the output projection from the saved normalized
rows and take the best allowed token from the top two. The older path
always computed the full logits. Use `STRATA_VK_NO_HEAD_ARGMAX=1` to
disable the fused Q5_K path.

With tlwu Q4 and the adaptive controller, fused argmax ran in 318/320
traced rounds including warmup. Prose reached 43.43 tok/s and code
45.54 tok/s. Turning on tree width 3 at adaptive depth produced zero
alternate branches on these prompts. Forcing block 4 with the controller
off produced 16 alternate branches over 106 rounds on two 128-token
runs. All 16 matched the recorded target prefix and correction. The
fixed-width runs delivered only 35.49 and 36.75 tok/s. Leave the tree off.

### Sparse index measurements on M1 Max

`STRATA_VK_NEMO_BOUND` defaults to the GPU shortlist for Apple Vulkan
F16 KV with 65536 or more keys and up to eight queries, when the device
supports the wide selector, subgroup ballots and enough shared memory.
Use 0 for dense selection and 1 to try the shortlist on wider batches.
The 150013-key, three-query sweep compared every returned ID with CPU
selection over the same score bits.

| Input | Wide radix µs | Shortlist µs |
| --- | ---: | ---: |
| Random | 288.2 | 138.6 |
| 2500 tied winners | 365.3 | 158.0 |
| All equal | 595.5 | 664.1 |
| Mixed ties | 510.6 | 594.6 |
| Biased sample, underfilled | 584.2 | 661.4 |

At 160000 keys and 96 queries the exact selector took 952.4 versus
1039.4 µs. The smaller gain and fallback cost favor the old wide path
for prefill. The separate cooperative matrix scan took 4634.8 versus
8239.0 µs on synthetic random half keys. It preserved 196544/196608
top IDs. **It can change target output** because the matrix instruction
rounds queries to half. Enable with `STRATA_VK_NEMO_INDEX_CM=1` on
Apple Vulkan with 8×8 cooperative matrices, for at least 16 queries.

Reproduce with the Vulkan example on this device.

```sh
forge build --release --example vk_sweep
STRATA_SWEEP_INDEX_CM=1 target/release/examples/vk_sweep nemo-sparse 160000 96
STRATA_SWEEP_SELECT=nemo_select_bound target/release/examples/vk_sweep nemo-sparse 150013 3
# Add STRATA_SWEEP_TIES=equal, mixed, compact or under to exercise tie and fallback cases.
```

With fixed 2048 chunks, tlwu Q4, automatic vocabulary, the new selector
and matrix scan, the same cold 172819-token prompt took 439.14 seconds
(393.5 tok/s). The final 21267 tokens took 59.531 seconds (357.2 tok/s).
The 64-token continuation ran at 37.37 tok/s, accepting 26 of 38 drafts.
This comparison changes several settings together. It predates rounding
full matrix tile heights down to a multiple of 16 for scratch reuse.

### Reproducing the final release run

On this M1 Max, with the converted tlwu file already installed, the
following launches the measured experimental profile. The matrix scan
is optional and affects target numerics. Set `STRATA_VK_NEMO_INDEX_CM=0`
to keep the original score calculation. Parking and automatic fallback
were disabled for benchmarking.

```sh
NEMO_DRAFT_MODEL="${STRATA_MODELS_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/rusting_strata/models}/nemochonk/dflash2-tlwu/model-dflash-q8_0.gguf" \
NEMO_SWAP_POLICY=inherit STRATA_NEMO_PARK_MB=0 STRATA_NEMO_PARK_DISK_GB=0 \
STRATA_DFLASH_SCORER='' STRATA_DFLASH_AUTO_VOCAB=1 STRATA_DFLASH_ADAPT=0 \
STRATA_DFLASH_CONTROLLER=1 STRATA_DFLASH_BLOCK=4 STRATA_DFLASH_PROF=1 STRATA_NEMO_SUFFIX=1 \
STRATA_DS_GPU_FRACTION=0.82 STRATA_NEMO_PRELOAD_LAYERS=26 STRATA_NEMO_ZERO_COPY_MB=0 \
STRATA_VK_NEMO_INDEX_CM=1 STRATA_VERBOSE=1 \
./run-nemochonk-q3.sh serve --addr 127.0.0.1:19847 --ctx 180000 \
  --chunk 2048 --gpu --backend vulkan --threads 8
```

Send separate streaming chat requests with temperature zero and
`return_progress=true`. Warm up with 32 tokens on “Write a poem about
sand.” Then run the two short prompts above for 256 tokens each and the
repeated weather prompt for 64. Use prompt progress timestamps for prefill
and the server's predicted tokens per second for decode.

Final release with aligned matrix tiles and fused greedy verification,
zero prompt cache hits. Prose and code reached 44.91 and 45.54 tok/s
(104/170 and 106/170 drafts accepted). The cold prompt took 428.561 s
for 172819 tokens, averaging 403.3 tok/s. From 151552 at 371.106 s to
completion, the average was 370.2 tok/s, 12.2% above the original 329.8.
The 64-token continuation ran at 36.06 tok/s with 27/40 drafts accepted.
It matched the earlier matrix run's streamed text hash. The verifier
averaged 41.82 ms per round at this depth versus 6.64 ms drafting.
These results cover one repetitive prompt on this machine.

### Target verification on the M1 Max

The Apple Vulkan backend specializes two-row recurrent verification for
the committed anchor plus one draft. Set `STRATA_VK_NEMO_VERIFY2=0` to
compare with the generic scan. Longer blocks retain the tiled scan.
On the 24-head test the warm median across seven batches of 512 calls
was 18.70 µs per layer versus 20.48 µs with the generic scan. The
first-token snapshot, final recurrent state and normalized outputs
matched exactly. Combining RMS normalization with the scan did not
improve warm timings.

Verification keeps the anchor even on a tree retry. Only intermediate
prefixes need recurrent snapshots. For a block capacity of at least two,
this frees two 24 MiB states across the 32 recurrent layers and removes
the pre-block copy when tree verification is configured.

The larger end-to-end gain came from the existing adaptive expert mapping
option. For the short prompts and command above, add
`STRATA_NEMO_PRELOAD_LAYERS=28 STRATA_NEMO_ZERO_COPY_MB=15360`
before the script. These are the residency settings of `m1-adaptive`.
The admission checks still decide how many layers can be mapped.

| Before scan specialization, 180k capacity | Prose ms/round | Code ms/round | Prose tok/s | Code tok/s |
|---|---:|---:|---:|---:|
| 25 resident, 3 staged | 33.46 | 33.68 | 42.07 | 44.23 |
| 25 resident, 3 mapped (4212 MiB) | 28.02 | 28.79 | 51.74 | 51.74 |

These runs used short prompts. The depth controller can change the number
of verified rows and accepted drafts across runs. Memory headroom also
varies, so check the startup coverage line. The optional m1-prose profile
keeps expert pages reclaimable.

For a fixed-width comparison set `STRATA_DFLASH_BLOCK=2`,
`STRATA_DFLASH_CONTROLLER=0` and `STRATA_NEMO_SUFFIX=0`. Both scan paths
produced identical streamed text hashes and accepted 103/153 prose drafts
and 97/159 code drafts. A separate tree run exercised 16 alternate branches
in 106 traced rounds. The verification reserve for the block-4 configuration
with suffix cap 15 fell from 468 to 420 MiB.

With the preload cap fixed at 25, GPU fraction 0.86 and three mapped
layers, the fixed-width comparison measured 27.03 → 27.07 ms per prose
round and 27.38 → 27.09 ms per code round. Streamed throughput was
53.92 → 53.89 and 51.10 → 51.80 tok/s respectively. The overall difference
is small. Other runs with partial coverage were slower and are excluded
from this matched comparison.
