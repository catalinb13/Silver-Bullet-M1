# Silver Bullet M1 changelog

## Unreleased

- Made `m1-prose` the fresh launcher default for the M1 Max. It targets 23
  resident and two mapped layers at 180k context, chunk 2048, adaptive Q4
  block 4 and two 256 MiB staging slots. Existing saved settings take priority.
- Packed verification matrices into aligned staging cells and reused allocated
  buffers without repeated RAM checks. The short prose benchmark copied about
  14% less data per requested matrix during verification. Added `--stage-prof`
  to `tools/nemo_speed.py` for [reproduction](AUDIT.md#expert-staging-traffic-at-25-layers).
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
