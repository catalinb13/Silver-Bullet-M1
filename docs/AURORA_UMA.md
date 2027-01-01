# Unified memory on Aurora and M1 Max

Measured 2027-01-01 on G13C C0, 7.4.0-aurora29 with a locally patched high-memory GPU module, mesa-aurora-vulkan-drivers 27.0.0-22, Borealis 2529224ca8. The 60.19 GiB ceiling is specific to this machine. The Strata optimizations work independently of the kernel patch.

## Where the memory goes

The OS sees 62.64 GiB. One Vulkan heap exposes 60.19 GiB. The kernel reports 60.68 GiB global commitment and 60.19 GiB per client. Other clients compete for that same pool. Per-client unreclaimable memory is capped separately at 31.32 GiB and global unreclaimable memory at 41.97 GiB. The Vulkan heap size cannot tell us how much file-backed memory can be imported. Measure changes to user_unreclaimable for each import path.

At capture, MemAvailable was about 57.4 GiB, zram had 8 GiB free, and a fresh Vulkan process saw a 52.89 GiB budget with zero reported usage. These are separate samples. [Borealis budget reporting](https://github.com/aurora-silicon/mesa/blob/2529224ca8/src/aurora/vulkan/hk_physical_device.c#L3128-L3244) accounts for live internal allocations, cached objects, cgroups and a reserve. [The available-memory helper](https://github.com/aurora-silicon/mesa/blob/2529224ca8/src/aurora/vulkan/hk_memory_budget.c#L279-L317) credits at most half of free swap and half of occupied RAM, subject to a physical floor. For an unconstrained fresh process the rough calculation in GiB is

    (57.4 + min(8/2, (62.64-57.4)/2) - 0.02*62.64) * 0.90 ≈ 52.89

This explains why a larger kernel limit alone need not increase the initial budget. The driver applies the factor to additional headroom. Retain the reserve and admission checks. Zram shares physical RAM and compressed model weights may compress poorly. Sample budget minus usage throughout load and decode. A single startup estimate can be conservative, and adding later budget samples together would double count free space.

## Lessons from other systems

| Platform | Mechanism | Consequence for Aurora |
| --- | --- | --- |
| [Steam Deck](https://partner.steamgames.com/doc/steamhardware/steamdeck/faq) | Valve describes 1 GB dedicated and up to 8 GB GPU access from 16 GB depending on workload. | Size the live working set dynamically. Leave room for the rest of the system. |
| [ROG Ally](https://rog.asus.com/us/support/faq/1050046/) | Auto and fixed graphics allocations accommodate different games. | Investigate game-specific VRAM detection before changing global reporting. |
| [BC-250 community RADV guide](https://elektricm.github.io/amd-bc250-docs/drivers/radv/) | 512 MB firmware split with up to about 14.4 GiB dynamic GTT on the documented configuration. | Small reservation and a large shared pool are already natural on Aurora. |
| [Ryzen AI Max+ Linux](https://www.amd.com/en/developer/resources/technical-articles/2026/how-to-run-a-one-trillion-parameter-llm-locally-an-amd.html) | AMD demonstrates 512 MB firmware reservation and 120 GB GTT on a 128 GB Framework system. [Windows VGM](https://www.amd.com/en/blogs/2025/faqs-amd-variable-graphics-memory-vram-ai-model-sizes-quantization-mcp-more.html) uses different accounting. | AMD TTM page limits do not control drm_aurora. Compare resident workload capacity separately from advertised limits. |
| [Mesa RADV](https://chromium.googlesource.com/external/gitlab.freedesktop.org/mesa/mesa/+/4cfe08e583893bed58879450d98d8627be78868f/src/amd/vulkan/radv_physical_device.c#2925) | Can expose one unified APU heap. | Borealis already does this. A synthetic second heap risks apps counting shared bytes twice. |

[Apple](https://www.apple.com/newsroom/2021/10/introducing-m1-pro-and-m1-max-the-most-powerful-chips-apple-has-ever-built/) quotes 400 GB/s. [AMD's 256-bit LPDDR5X-8000 configuration](https://www.amd.com/en/products/processors/laptop/ryzen/ai-300-series/amd-ryzen-ai-max-plus-395.html) gives 256 GB/s theoretical. The M1 Max has 56% higher peak bandwidth in this comparison. The 128 GB Ryzen wins on capacity. Neither spec predicts compiler quality, GPU execution time, sustained clocks or end-to-end throughput.

## Local measurements

Run `bash tools/aurora-uma-bench.sh` with glslc, g++, Vulkan headers and loader. The script selects the local Aurora ICD and checks memory flags. It uses five 128 MiB buffers, one queue, a 128-thread workgroup and a streaming vector XOR. It times submit through queue idle and counts both shader reads and writes. CPU memcpy counts payload once. Medians use 15 observations after warmup. Round trips and CPU copies are checked. The CPU test maps ordinary allocations, not imported files. Memory type numbers below are local to this driver.

| Memory type | CPU write GB/s | CPU read GB/s | Shader to private GB/s | Shader from private GB/s |
| --- | ---: | ---: | ---: | ---: |
| 0 private | — | — | 198.83 | 198.83 |
| 1 coherent, no HOST_CACHED | 37.56 | 0.231 | 198.03 | 200.68 |
| 2 coherent, HOST_CACHED | 36.66 | 35.11 | 197.14 | 197.12 |

Cached to cached reached 197.79 GB/s. Individual shader samples ranged from 121.75 to 211.55 GB/s. The small differences between medians do not establish a GPU winner. These are effective rates including submission time, not hardware DRAM counters. Sequential access says little about repeated reads of a small working set. [Borealis allocation code](https://github.com/aurora-silicon/mesa/blob/2529224ca8/src/aurora/vulkan/hk_device_memory.c#L682-L702) explicitly gives private buffers GPU L2 and system cache write-back. Keep them for GPU-only intermediates. Avoid CPU reads from type 1, including accidental read-modify-write loops. Select by flags and resource compatibility.

## Initial findings and experiment design

1. **Avoid redundant initialization.** [Strata's Vulkan backend](../src/vulkan/mod.rs) in the allocation path (see `fn buf`) currently clears mapped allocations on CPU and issues a fill and barrier for private buffers. Borealis advertises [zero-initialized allocations](https://docs.vulkan.org/refpages/latest/refpages/source/VK_EXT_zero_initialize_device_memory.html) and handles cache reuse. Enable the feature and allocation flag together for eligible new allocations. Keep explicit clearing for suballocation reuse and unsupported devices. Verify zero contents after dirty reuse. Count fills, barriers, startup time and first-token latency. A driver clear may still cost time.
2. **Eliminate copies at the producer or consumer.** Strata already prefers cached host memory, supports 16 KiB aligned imports and has Apple read-only import configuration. Count successful imports, fallback bytes and live pinned bytes first. For CPU-consumed logits or other frequent outputs, write directly into persistent cached slots. Current `dtoh` copies via a shared 64 MiB staging buffer and flushes each chunk. Preserve shader-to-host visibility and wait for completion before reading or recycling a slot. Measure against existing staged transfers. For weights, compare imported pages with one private copy over many tokens. Avoid pinning the whole model by default.
3. **Improve pressure handling.** Deduplicate retries by memory type in `Inner::buffer`. All three types satisfy DEVICE, so HOST fallback can revisit failed types on the same heap. Log actual type and fallback reason. Gate incremental cache growth on budget, MemAvailable, kernel counters and memory PSI. Evict cold experts first. [Borealis priority](https://github.com/aurora-silicon/mesa/blob/2529224ca8/src/aurora/vulkan/hk_device_memory.c#L291-L320) treats 1.0 as a keep-longer hint and lower values alike. Test it only for small, repeatedly reused state. More priority levels would need support below Mesa.
4. **Profile the driver and shaders.** Use timestamp queries around dispatch groups alongside CPU submission and wait time. Compare single-queue and overlapping transfers with dependency checks. Strata already has Apple 8×8 cooperative matrix and shape-specific kernels. Sweep real prompt and decode shapes separately. Investigate Mesa lowering with a minimal reproducer only where the trace shows a bottleneck. Keep required synchronization intact.
5. **Graphics needs its own workload.** Borealis exposes dynamic rendering local read, host image copy and pipeline binaries. Check actual format support and use by the game or translation layer. On [Apple tile GPUs](https://developer.apple.com/documentation/metal/tailor-your-apps-for-apple-gpus-and-tile-based-deferred-rendering), test [local attachment reads and fewer stores](https://docs.vulkan.org/samples/latest/samples/performance/subpasses/README.html) in a renderer we control. Separate cold pipeline compilation from warm runs. Driver support alone cannot change an application's render graph.

For a cross-machine win, run the same shader workload with flags matched to each driver and the same Strata model hash, quantization, context, batch and output length. Alternate baseline and candidate at steady power and temperature. Record time to first token, prompt and decode tokens/s, peak resident memory, swap and PSI. Check deterministic output or numerical tolerances. For games use the same scene, resolution, quality and translation stack, reporting median and 99th-percentile frame times. Require a reproducible gain beyond run variability with correct output and no desktop stalls. No AMD machine or game was measured here.

## Strata implementation and controls

The release binary picks the new paths when opening an Apple integrated GPU. Each process can override the defaults before startup. These options require no changes to system Mesa, the kernel or the desktop session.

| Variable | Default on this machine | Effect |
| --- | --- | --- |
| `STRATA_VK_DIRECT_READBACK` | 1 | Dedicated coherent, cached buffers for NemoChonk decode and verify logits and Vulkan top-k results. Other buffers keep their existing allocation policy. |
| `STRATA_VK_SINGLE_TOP1` | 1 | When direct readback succeeds, reduce to 32 pairs per row in one GPU dispatch. CPU selects the largest finite winning value with the lowest index on ties. A nonfinite winner triggers the existing fallback. |
| `STRATA_VK_ZERO_ALLOC` | 1 | Use the Vulkan zero-initialization feature for fresh device allocations when supported. Mapped buffers keep their CPU clear. |
| `STRATA_VK_KEEP_TABLES` | 0 | Experiment with priority 1.0 on the shared IQ lookup tables. Requires memory priority support. No performance benefit established. |

### Launcher behavior

`nemo-launcher` passes the environment through `run-nemochonk-q3.sh` to the release binary. The four switches above apply to each newly launched process. They leave the saved launcher profile unchanged. For example, start a stopped server with `STRATA_VK_SINGLE_TOP1=0 nemo-launcher start` to test two-pass selection. A subsequent start without the override restores the automatic choice. Use `nemo-launcher status` to inspect the saved memory settings and `nemo-launcher restart --dry-run` to preview a launch.

For a comparison with staged readback and explicit buffer fills, prefix the same launcher command with `STRATA_VK_DIRECT_READBACK=0 STRATA_VK_ZERO_ALLOC=0`. Use `STRATA_VK_SINGLE_TOP1=0` alone to isolate the extra dispatch. These switches leave the new allocation retry and budget checks in place.

Only dedicated cached allocations use direct readback. The GPU writes into the mapped allocation, a host visibility barrier and completion wait precede the CPU read, and a final CPU copy fills the caller's slice. Allocation failure falls back to the existing staging path. The model loader already maps eligible file-backed expert pages. It now also checks each additional aligned layer pair against current Vulkan headroom before pinning. Existing Linux pressure, reserve, swap and post-pin checks still apply.

Run the hardware tests serially with `STRATA_VK_COOP_A8=1 forge test --power eco -j 2 --lib vulkan:: -- --test-threads=1 --include-ignored --nocapture`. The top-1 test uses four rows of 248,320 logits with ties and checks the results against sorted CPU output. The readback test alternates execution order, verifies every value, then checks a write through a subview. The dirty allocation test checks the full buffer after reuse. Rerun with the environment switches above to test fallback paths.

## Local results with the changes

The cached 512 KiB add and read took 202 µs versus 218 µs staged in one alternating run. Single-dispatch top-1 took 195 µs versus 276 µs with staged two-pass selection in separate runs. Timings include synchronization. All 33 Vulkan tests including the hardware-only case passed with the launcher cooperative matrix setting, and 34 memory and import tests passed. The staged and explicit-clear fallback passed the top-k and dirty reuse checks.

The following command tests the installed 47 GiB NemoChonk Q3 model with a reduced preload cap and normal queue priority. The launcher defaults remain unchanged. The two comparisons used the same updated release executable. The control added `STRATA_VK_DIRECT_READBACK=0 STRATA_VK_ZERO_ALLOC=0`.

```bash
NEMO_CAP_WRAPPER=/dev/null STRATA_NEMO_PRELOAD_LAYERS=18 \
STRATA_NEMO_ZERO_COPY_MB=3072 STRATA_VK_PRIORITY=medium \
bash run-nemochonk-q3.sh bench --gpu --backend vulkan --ctx 2048 --pp 32 --tg 48 --reps 3
```

| Path | Prefill tokens/s | Decode tokens/s |
| --- | ---: | ---: |
| Control | 114.4 (113.5–115.6) | 23.7 (22.8–24.4) |
| Updated defaults | 115.6 (114.3–117.1) | 24.2 (23.7–24.5) |

Both runs used 18 preloaded layers, two read-only mapped layers (2,952 MiB), and eight staged layers. The ranges overlap. An earlier single 12-token smoke run favored the control at 23.0 versus 20.9 tokens/s. There is no established whole-model speedup. The benchmark reports rates and does not compare the generated token streams. System swap usage reached 718 MiB after the series and memory pressure rose during loading. Do not extrapolate these short runs to long-context serving or treat zram as additional physical memory.

### Headless graphics check

Run `bash tools/aurora-tile-bench.sh` to compare storing versus discarding an unused second RGBA8 color attachment at 1920×1080. The first attachment is always stored. The test verifies every pixel in that image after each variant outside the timed samples. It alternates order and measures submit through queue idle over 21 measured draws per variant. The medians were 357.46 µs with STORE and 326.96 µs with DONT_CARE. Only discard attachments whose contents will never be consumed. The test does not measure a game or establish which hardware counters changed. Strata has a compute backend and does not own any game render passes.

## Adaptive expert mapping

Preview with `nemo-launcher start --profile m1-adaptive --dry-run`. Use
`nemo-launcher start --profile m1-adaptive` when stopped or `restart` when
running. Return to the standard profile with `nemo-launcher restart --profile m1-prose`.

The profile preloads up to 18 layers and then imports read-only file-backed
expert pairs up to a cumulative 15,360 MiB. Live headroom already accounts for
previous imports. Only the cumulative cap needs to subtract them again.
The loader keeps an additional 1 GiB in reserve, checks host and Vulkan
headroom, and requires memory pressure and swap I/O telemetry. It retries
transient pressure for up to one second per admission phase. Remaining layers
use staging. This decision happens at startup and stays fixed during inference.

Reproduce the short M1 Max Q3 benchmark with

```sh
NEMO_CAP_WRAPPER=/dev/null STRATA_NEMO_PRELOAD_LAYERS=18 \
STRATA_NEMO_ADAPTIVE_MAP=1 STRATA_NEMO_ZERO_COPY_MB=15360 \
STRATA_VK_PRIORITY=medium bash run-nemochonk-q3.sh bench \
  --gpu --backend vulkan --ctx 2048 --pp 32 --tg 48 --reps 3
```

| 18 preloaded layers | Mapped | Staged | Prefill tokens/s | Decode tokens/s |
| --- | ---: | ---: | ---: | ---: |
| 3,072 MiB fixed cap | 2 | 8 | 115.6 | 24.2 |
| 15,360 MiB fixed cap | 10 | 0 | 136.6 | 35.5 |
| 15,360 MiB adaptive | 10 | 0 | 139.1 | 36.1 |

The main gain came from eliminating staging. Adaptive mapping used 14,785 MiB
and left 10,303 MiB available at the end of mapping. The two larger-budget
decode ranges overlap. A separate launcher run with a 180,000-token context
limit and DFlash enabled reached 35.3 tokens/s on prose and 36.3 on code
with short prompts. Full-context throughput and coverage remain unverified.

The [matched launcher comparison](../AUDIT.md#open-m1-max-prose-throughput-regression)
found a throughput regression even with adaptive mapping disabled. Keep the
profile experimental until the historical 25-layer baseline is reproducible.

## Full-stack symbiosis findings (Borealis + `drm_aurora` + Linux MM)

Measured and source-verified on G13C C0 (`7.4.0-aurora29`, Borealis `git-2529224ca8`,
plus cloned `aurora-silicon/mesa` and `aurora-silicon/linux` HEADs). Reproduce with
`bash tools/aurora-symbiosis-bench.sh`.

### Dual-ledger limits (`drm_aurora`)

`high_memory=1` raises `client_limit` to 60.19 GiB and `limit` to 60.68 GiB, while
the two sub-ledgers in `drivers/gpu/drm/aurora/gem.rs` stay capped independently at
31.32 GiB (`ram / 2`):

- Regular Vulkan allocations (types 0, 1, 2) increment `private_held` (note: live
  NemoChonk runs reached `private_held` = 42.68 GiB even with `held_limit` printed
  at 31.32 GiB, so `held_limit` does not hard-cap `private_held` in `aurora29`).
- `VK_EXT_external_memory_host` imports (both anonymous RW and `MAP_SHARED PROT_READ`
  with `hk_host_memory_read_only=true`) charge `user_unreclaimable`
  (`client_unreclaimable_limit` = 31.32 GiB).

Strata now parses `/sys/class/drm/card0/device/gpu_memory` via `AuroraGpuMem` in
`src/vulkan/mod.rs` and caps read-only import admission in `src/nemochonk/forward.rs`
against `unreclaimable_free()`.

### 48 MiB SLC vs DRAM bandwidth (and the T6001 PMP AGX vote!)

Without `agx_vote_hold.ko` (on `7.4.0-aurora29`), M1 Max is starved at low PMP
fabric/DCS bandwidth (~246 GB/s DRAM, ~355 GB/s SLC). With `agx_vote_hold.ko`
asserting T6001 AGX PS-REQ bit 9 via `apple_pmp_agx_activity_begin()` (on
`7.4.0-aurora27`, same Mesa `2529224ca8`):

| Working set | Memory type | Operation | Without vote (`aurora29`) | **With vote (`aurora27`)** |
| --- | --- | --- | ---: | ---: |
| 32 MiB (in SLC) | Type 0 | `READ4x` / `XOR4x` | 352.7 / 342.5 GB/s | **592.2 / 500.6 GB/s** |
| 32 MiB (in SLC) | Type 2 (cached) | `READ4x` / `XOR4x` | 355.8 / 336.4 GB/s | **616.0 / 522.3 GB/s** |
| 256 MiB (DRAM) | Type 0 | `READ4x` / `XOR4x` | 246.7 / 235.7 GB/s | **368.3 / 365.4 GB/s** |
| 256 MiB (DRAM) | Type 2 (cached) | `READ4x` / `XOR4x` | 245.3 / 236.4 GB/s | **368.0 / 365.9 GB/s** |

On full-bandwidth `aurora27`, M1 Max + Borealis reaches **368.3 GB/s DRAM**
(92% of 400 GB/s theoretical peak — matching macOS Metal and **1.44×** Strix
Halo's 256 GB/s peak) and **616.0 GB/s SLC** on `mt=2`. Copy wall bandwidth
(256 MiB) at full speed: `Q0 EXCLUSIVE` **331.2 GB/s**, `Q2 TRANSFER`
**324.9 GB/s**, and `Q0 CONCURRENT` **271.3 GB/s** (-18.1%).
`tools/aurora-tile-bench.sh` measured **254.0 µs** with `DONT_CARE` vs **307.8 µs**
with `STORE` (-17.5%) on an unused 1080p RGBA8 color attachment.
See `tools/agx-vote-hold/README.md` to build `agx_vote_hold.ko` for new kernels.

### Submit latency & CPU placement

Using a real 1-word compute write (preventing empty-dispatch elision):

- E-cores (`0-1`): **99.8–112.6 µs** median (1-in-flight)
- P-cores (`2-9`): **74.1–79.1 µs** median (1-in-flight)
- P-cores + `MESA_VK_ENABLE_SUBMIT_THREAD=1`: **95.4–95.7 µs** median (p90 **189.6 µs**) — avoid for 1-in-flight decode
- 16-in-flight floor: **54–60 µs / submit** (dominated by kernel ioctl / firmware / completion workqueue)

### Deliverables added

- `tools/aurora-symbiosis-bench.sh` — reproducible SLC/DRAM, copy, `ZERO_ALLOC`, and submit-latency suite.
- `tools/aurora-drirc-borealis.conf` (installed to `~/.drirc`) — sets `hk_host_memory_read_only=true` for `rustingstrata`.
- `tools/aurora-sysctl-uma.conf` — ready-to-install sysctl tuning (`vm.page-cluster=0` fixes 128 KiB swap-in read-ahead on 16 KiB pages + zram, dirty writeback bounds, `watermark_scale_factor=30`).
- `tools/patches/mesa-borealis-zram-budget.patch` — excludes in-RAM `/dev/zram*` swap from Borealis `hk_get_free_memory()` swap credit (applied cleanly against `aurora-silicon/mesa` HEAD and unit-tested).
- `tools/patches/drm-aurora-g13-symbiosis.md` — source-backed notes on `gem.rs` dual-ledger caps, `fw/boot.rs:340` Tier-3 G13 `agx_stats` gating, completion workqueue affinity, and MGLRU.
