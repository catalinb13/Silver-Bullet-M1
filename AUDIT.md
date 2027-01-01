# Silver Bullet M1 engineering audit

Reviewed the working tree at `f2a80d37`, including local README edits. The focus is the documented Aurora Linux deployment, from launch through NemoChonk inference, replay, shutdown and performance measurement. This is a risk-ranked source review with isolated launcher tests. It does not certify kernel numerics, throughput, model quality, or other backends.

## Remediation status

The findings below describe the original review. The working tree now includes these changes.

| Findings | Implementation | Verification |
|---|---|---|
| 1–3 | Launch lock covers restart and publication. Failed launches preserve settings. Explicit force is required after a drain timeout. Named profiles, source-aware dry runs and effective startup limits document the active configuration. | 26 launcher tests and 73 HTTP tests passed. |
| 4–5 | Cache selection includes the staging budget. Side backups cover all live rows at risk or use normal parking. | Library tests and live RAM/NVMe replay, including checksum rejection. A 10,421-token replay after a side request hit every token in 15 ms. |
| 6–7 | Responses identify the cache source. Benchmark rows carry request IDs and eligibility. Stream timing excludes empty deltas. The controller measures whole rounds and removes context cost before learning residuals. | 81 NemoChonk library tests passed. A live probe measured 319 ms to first generated delta. |
| 8 | ARM64 checks, CPU staging and a manually dispatched Vulkan job with required device access. | Locally, one CPU staging case, one Vulkan staging case and 20 Vulkan kernel cases passed on the M1 Max. Hosted CI was not run. |
| 9 | A pipe reader rotates the active log and exits at engine EOF. | Rotation and immediate-exit tests passed. |

The isolated Q3 run used the default 180k context, Q4 draft, block 8 and suffix cap 15.
The test harness set one RAM parking slot, a 2 GiB disk limit and verbose logging.
It ran without the optional priority wrapper. The weight budget allowed 22 resident
layers plus two read-only mapped layers. Four layers used staging. Single samples
measured 42.4 tokens/s for code, 37.4 for prose and 48.6 for repetitive output.
These are observations from this run. They do not establish an optimal configuration
or a speedup over the original revision.

## GPU memory and driver probe

The M1 Max exposed 62.64 GiB of Linux RAM on kernel 7.4.0-aurora27 with drm_aurora.
The engine logged Borealis Mesa 6e98bc6c87. The system Vulkan RPM passed verification.
The separate user build bbc5b0c232 exposed the same 52.85 GiB heap through its ICD.
Idle budgets were 49.63 and 50.50 GiB respectively. These snapshots fluctuate.
The heap matches the earlier Tier-3 measurement. Its exact patch provenance remains
unverified. Neither a driver replacement nor a larger heap was needed for this gain.

With 4,096 MiB of mappings allowed, the driver reported 50,478 MiB free at engine
startup. After the 11,629 MiB reserve, the weight cap was 38,849 MiB, already below
the 0.78 fraction request. Raising the fraction alone would leave this cap unchanged.
Read-only imports have a separate admission check against live RAM and pressure.

Run `python3 tools/nemo_speed.py --probe --zero-copy-mb 6144` and substitute 4096
for the baseline. Each row represents one isolated startup with 180k context configured,
one RAM parking slot and short prompts. Rates are generated tokens per second.

| Mapping cap MiB | Resident / mapped / staged | Available GiB at readiness | Code | Prose | Repetition |
|---:|---|---:|---:|---:|---:|
| 4096 | 22 / 2 / 4 | 9.21 | 42.45 | 37.53 | 54.22 |
| 6144 | 22 / 4 / 2 | 6.56 | 46.35 | 40.81 | 58.13 |
| 9216 | 21 / 6 / 1 | exited before ready | — | — | — |

The 9,216 MiB run stopped preloading for insufficient headroom. The subsequent
startup exit cause was not captured. The benchmark now prints the log tail on early
exit. Code and repetition response hashes matched between successful runs. Prose
diverged and draft acceptance changed. Keep 4,096 MiB for desktop use until the
higher setting is validated with sustained long prompts and concurrent sessions.

## Aurora M1 Max deployment

On the installed 7.4.0-aurora27 kernel, [Aurora's GEM ledger](https://github.com/aurora-silicon/linux/blob/ec75a78e48849ad98960676830301ac0a168686d/drivers/gpu/drm/aurora/gem.rs#L234-L245)
keeps 1/8 of RAM outside private GEM capacity. The per-client capacity deducts
another 1/16 of the client pin limit. The machine reported 58,851,889,152 bytes
globally and 56,750,035,968 per client. Mesa's heap is only 53 KiB below that
client ceiling. The existing limit left enough space for the measured workloads.
The separate 31.32 GiB per-client pin ceiling remains in place.

The native release selected subgroup FP16 8×8×8 with FP32 accumulation on
both drivers. The previous diagnostic only checked the 16×16×16 flag.
The smaller 512-token chunk lowered the prefill reserve from 693 to 173 MiB.
At 180k the alternate driver with a 2048-token chunk admitted 27 layers but
then refused the verification snapshot with 5,794 MiB available against 6,107
MiB reserved. The 512-token runs passed with all admission guards enabled.

| Mesa revision | Profile | Resident / mapped / staged | Host available at readiness (GiB) | Code | Prose | Repetition |
|---|---|---|---:|---:|---:|---:|
| 6e98bc6c87 | m1-32k | 24 / 4 / 0 | 5.52 | 50.39 | 44.52 | 62.55 |
| 6e98bc6c87 | m1-180k | 23 / 4 / 1 | 5.08 | 48.34 | 42.15 | 60.31 |
| bbc5b0c232 | m1-180k | 23 / 4 / 1 | 5.02 | 46.29 | 43.21 | 54.00 |

Rates are generated tokens/s, one short probe per configuration, with the
configured context limit and one parking slot. Code and prose hashes matched
between the two system-driver rows. Repetition differed. Cross-driver hashes
differed on all three prompts. The system driver remains the deployment choice.
No full-window latency, sustained multi-session stability or numerical equivalence
claim follows from these probes. Use m1-desktop when running other heavy apps.

Run `python3 -B tools/nemo_speed.py --probe --profile m1-180k` to reproduce.
Pass `--icd /absolute/path/to/manifest.json` for an isolated comparison.
Confirm the driver revision in the engine output. The aurora_before and
aurora_ready counters are device-wide byte counts. `nemo-launcher status`
also shows the global commitment and per-client ceiling on Aurora.

## Original release priorities

Fix configuration persistence and shutdown first. Both can surprise an operator during ordinary use. Next, establish what configuration actually ran and which cache path served each request. Those two facts determine whether benchmark comparisons support tuning decisions.

### 1. High · A rejected start changes the next restart

**Reproduced.** In an isolated state directory, I saved defaults, stubbed `read_pid` to return 1234 and invoked the real CLI entry point with `start --addr 127.0.0.1:8888`. It returned 1 for an already running server. Reloading the config returned port 8888 instead of 8080. Status and stop now consult the wrong address.

`nemo-launcher:1214–1241` saves before acquiring the launch lock or checking for a running process. The fixed temporary filename at lines 184–191 also lets concurrent saves interfere. Save errors only print a warning. A malformed config falls back to defaults at lines 162–181, so a restart can stop a working custom deployment and replace it with defaults.

Move persistence into the serialized launch operation after success. Keep active and pending settings distinct, use a unique temporary file, and propagate save errors. Test that duplicate starts, occupied ports, invalid saved JSON and immediate child exits preserve the last working config byte for byte.

### 2. High · A normal restart can interrupt long requests

`src/main.rs:4040–4079,6185` drains accepted work on SIGTERM. `nemo-launcher:480–542` sends SIGKILL after 15 seconds, including during restart. README lines 118–120 promise waiting without mentioning this cutoff. At the README's historical 407 tokens/s, a cold 32,000-token prefill alone would take about 79 seconds. This is an illustration, not a fresh measurement.

Expose a drain timeout and explicit force option. Report remaining work and leave the old instance tracked if graceful stop times out. Test with a disposable child whose drain exceeds a shortened test deadline. Verify that a replacement cannot start until the child exits.

The independent three-second watchdog at `src/main.rs:4046–4060` calls process exit when connections reach zero. That can bypass the spill join and directory cleanup at `src/nemochonk/parking.rs:374–380,630–660`. Coordinate teardown with an explicit completion signal. Stale directory pruning on a later launch already mitigates leftover files.

### 3. High · Documented memory and speculation settings do not describe the launch

| Setting | README lines 29–32, 51–54, 109–116 | Fresh launcher and shell |
|---|---|---|
| Preload cap | 23 | 28 |
| Mapped budget | 0 MiB | 4096 MiB |
| Suffix draft cap | 3 | 15 |

See `nemo-launcher:55–69,292–310,344–360` and `run-nemochonk-q3.sh:27–31,99–109`. These are limits. Actual residency and chosen depth depend on runtime conditions. I passed the README override values 999 and 999999 through the real launcher environment builder with fresh defaults and got 28 and 4096. The launcher overwrites both variables. Historical memory numbers should stay attached to their measured profiles.

Publish named profiles and a dry-run command that prints resolved arguments, environment and value sources. Generate the README table from the same definitions. Log actual resident, mapped and staged counts separately. Until then, set `preload_layers` and `zero_copy_mb` in launcher JSON or use the shell script directly.

Additional drift makes experiments hard to reproduce.

- The CLI accepts block sizes 2, 3 and 4, while the default is 8 and validation allows 2 through 16 (`nemo-launcher:56,136,1196`). The engine clamps to the loaded draft model at `chat.rs:1963`.
- Launcher validation accepted a proposal scale of 21 and context of 1,000,000 in an isolated probe. DFlash silently substitutes 1.0 outside 0.05–20 (`dflash.rs:1087–1089`). NemoChonk serving enforces a host context ceiling of 262,144 (`chat.rs:1467–1473,1947,2545–2552`). Report effective limits and reject unsupported settings before stopping the old instance.

### 4. Medium · The best disk match can hide a usable RAM hit

`src/nemochonk/parking.rs:438–474` chooses one winner across tiers. `chat.rs:2075–2084` then discards it if staging memory is unavailable. With a matching 4k RAM prefix, a matching 8k disk prefix and insufficient staging space, the RAM candidate disappears from consideration. Without a live checkpoint the request can repeat the entire prefill. A second memory check at lines 2096–2109 can also defer a selected entry.

Rank only eligible candidates, or retain the best candidate per tier. Add a deterministic test with an injected memory budget. Expect 4k reused under pressure and 8k when staging fits. Preserve the existing exact-match logits requirement.

### 5. Medium · Side requests can displace the long session they were meant to protect

`chat.rs:2024–2065` backs up at most prompt length plus 1,024 generated rows, then bypasses ordinary parking. At lines 2523–2534 a write beyond that backup switches sessions and clears checkpoints. This correctly avoids restoring overwritten state. It can still turn a short unrelated prompt with a long answer into a costly cold replay. The 12,288-row admission check cannot reject anything under the current 8,192 + 1,024 limits.

Use the side path when the write bound fits, otherwise consider parking or extending the backup within budget. Count discarded backups and replayed tokens. Test plain and speculative writes just below and above the boundary, including verification rows later rolled back.

### 6. Medium · Benchmark labels can misidentify what was measured

`tools/nemo_speed.py:20–88` labels requests RAM, disk and exact by sequence. Only the separate retry sweep asserts exact reuse. A spill refusal, replay from another tier or cold miss can produce valid HTTP 200 timing rows under the same labels. The JSON and tool probes print digests without checking the response contract. Logs are printed separately after shutdown.

Expose cache source, matched rows, spill outcome and request ID in benchmark telemetry. Fail or mark a sample ineligible if the intended tier was missed. Record the revision, model identifiers, resolved profile and hardware alongside results. Compare cold prefill, time to first streamed token, decode speed and mixed-session tail latency separately. Check JSON validity on completed answers and verify that tool choice none emits no calls.

### 7. Medium · Controller measurements need clearer timing boundaries

`chat.rs:938–1021,1318–1359,1400–1405` stops draft timing before depth selection and starts verification timing afterward. The reported round sum omits that interval. `controller.rs:210–226,279–287` learns observed verification time including context cost, then adds a context term to the estimate. The coefficient defaults to zero, so double counting only arises when users opt in.

Measure wall time around the full round and expose selection time separately. For nonzero context scaling, learn residual cost or compare against a reference context. Test repeated observations at a fixed context before tuning the slope. No speedup is implied by these source findings.

### 8. Medium · CI can stay green without exercising the fork's target

`.github/workflows/ci.yml:10–38` builds x86-64-v3 Linux and Windows and runs library tests plus four Rust integration targets and the launcher suite. It omits the dedicated Nemo integration targets. `tests/nemo_staging.rs:5–10` returns successfully when the backend or device is absent. Its CPU comparison at line 39 can run independently.

Add CPU staging coverage and an aarch64 build check. On a dedicated, serial Vulkan run, require a device and report executed case counts. Gate changes to verification kernels on batch versus single-row agreement, rollback and replay consistency. Keep large model runs separate from normal pull requests.

The launcher suite also inherits the installed capability wrapper (`tests/launcher.py:258–274`, `run-nemochonk-q3.sh:40–44`). Explicitly disable it in ordinary tests and cover wrapper dispatch with a fixture.

### 9. Medium · The log threshold does not bound disk usage

`nemo-launcher:215–225,410–430` checks size only at launch and redirects both child streams to an open file. A long-running verbose process can exceed 16 MiB indefinitely. Rotation errors are swallowed. Set a live retention policy using a bounded log sink or service manager. Test crossing the threshold without restarting and verify continued log following and bounded total bytes.

## Original audit verification and limits

- The first launcher run encountered five sandbox socket errors and one local wrapper failure. With local sockets permitted and `NEMO_CAP_WRAPPER=/nonexistent python3 -B tests/launcher.py`, all 21 tests passed.
- The failed-start, override and validation probes used temporary state and no inference process. Other findings are source-derived. No Rust build, GPU workload or model benchmark was run.
- Start regression coverage with failed-start persistence, drain timeout, profile resolution and memory-constrained cache selection. These provide deterministic checks without loading the 95B model.

## M1 Max prose tuning

Reproduce with `python3 -B tools/nemo_speed.py --prose --profile m1-prose --ctx 180000 --chunk 2048`.
Use `--preload-layers` and `--zero-copy-mb` to vary coverage. The Forge release
build defers the host staging cache's layer histogram until same-layer eviction
fails. Results measure the combined engine and profile. Each run used one parking
slot, a 48-token warmup, three cold 128-token greedy essays and one sampled
navigation response. Pooled throughput divides total greedy tokens by total
decode time. The context setting reserves capacity. These short prompts do
not measure decoding after filling the window.

| Resident + mapped | Staged | Navigation | Climate | Libraries | Pooled | Sampled | Available GiB at readiness |
|---|---:|---:|---:|---:|---:|---:|---:|
| 22 + 0 | 6 | 37.36 | 38.56 | 42.71 | 39.42 | 36.75 | 12.26 |
| 23 + 0 | 5 | 37.90 | 41.07 | 44.47 | 40.97 | 40.23 | 10.57 |
| 23 + 1 | 4 | 38.63 | 42.38 | 45.92 | 42.10 | 41.44 | 9.41 |
| 23 + 2 | 3 | 40.33 | 43.44 | 47.13 | 43.46 | 43.71 | 7.82 |
| 23 + 2 repeat | 3 | 40.23 | 43.30 | 46.50 | 43.19 | 43.37 | 7.98 |

Navigation output digests differed between 24 and 25 covered layers. The two
25-layer runs agreed. Treat these as workload measurements, not identical token
traces. The historical 50+ result in docs/SILVER_BULLET_M1.md used 2048 context
and all 28 layers covered. A version regression remains unconfirmed.

## Heap and swap follow-up

The running Aurora 7.4.0-aurora27 driver reported 58,851,889,152 bytes global
and 56,750,035,968 bytes per client. Vulkan reported 56,749,981,696 bytes,
only 54,272 bytes below the client ceiling. The [installed Mesa revision](https://github.com/aurora-silicon/mesa/blob/6e98bc6c8765cdc25fcf0a51d140827123203449/src/aurora/vulkan/hk_physical_device.c)
uses both kernel limits when sizing the unified heap. A 56 GiB client would
exceed the current global ceiling. The build source for the local kernel
modifications was not verified. No system limits were changed.

With swap disabled for the engine scope, a 7,680 MiB mapping cap and two
512 MiB staging slots, verification admission failed at 6,278 MiB available
against a 6,747 MiB reserve. Shrinking each slot to 128 MiB removed 768 MiB
from the planned reserve. During the next 28-layer attempt, preload stopped
with 6,955 MiB available, 1 MiB pinned, a 6,235 MiB reserve and a 1,404 MiB
request. The engine finished with one staged layer. A larger advertised heap
would not supply the missing RAM.

| Resident + mapped | Pooled greedy tokens/s | Slowest essay | Sampled | Available GiB at readiness |
|---|---:|---:|---:|---:|
| 23 + 2 | 43.66 | 40.19 | 43.65 | 8.21 |
| 22 + 4 | 43.79 | 41.25 | 47.19 | 7.15 |
| 22 + 5 (28 attempted) | 45.92 | 43.00 | 46.04 | 5.33 |
| 22 + 5 (m1-prose-27) | 45.52 | 41.11 | 44.17 | 5.46 |

These are short prose probes at 180000 configured context and chunk 2048.
Use the command above with `NEMO_SWAP_POLICY=required`. Set
`STRATA_NEMO_STAGE_MB=512` to reproduce the earlier staging size.
The scope showed zero swap usage and a zero swap limit during live inspection.
GPU backing, file cache reclamation and system-wide swap remain separate.

## Fixed 25-layer heap comparison

All runs kept 23 resident and two read-only mapped expert layers with the
remaining three staged. Context capacity was 180000, chunk 2048 and swap
protection required. Each staging cap applies to two slots. The driver reports
commitments for the entire GPU, so these snapshots include the desktop.

| Slot MiB | DFlash block | Hot cache MiB | Navigation | Pooled | Sampled | GPU committed GiB at readiness |
|---|---:|---:|---:|---:|---:|---:|
| 128 | 8 | 0 | 38.56 | 42.14 | 42.72 | 47.25 |
| 128 | 8 | 768 | 26.36 | 26.90 | 30.09 | 47.99 |
| 64 | 8 | 0 | 38.10 | 41.45 | 41.64 | 47.12 |
| 128 | 4 | 0 | 39.91 | 42.98 | 42.70 | 47.24 |
| 256 | 4 | 0 | 41.02 | 43.70 | 43.40 | 47.37 |
| 256 repeat | 4 | 0 | 40.79 | 43.49 | 43.29 | 47.36 |

Reproduce with `NEMO_SWAP_POLICY=required python3 -B tools/nemo_speed.py --prose --profile m1-prose --stage-mb 256 --block 4`.
The hot-cache experiment also set `STRATA_NEMO_RUNTIME_CACHE=1` and `--hot-mb 768`.
The selected settings use 256 MiB more planned staging space than two 128 MiB
slots. Throughput varies with load and draft acceptance. These short probes
do not establish a sustained speedup over the earlier 43.66 tokens/s run.

## Expert staging traffic at 25 layers

The M1 Max ran the original engine, the packed cache and the original engine
again, serially with swap protection required. All runs used 23 resident and two
mapped layers, three staged layers, 180000 context capacity, chunk 2048, DFlash
block 4 and two 256 MiB staging caps. Run with
`NEMO_SWAP_POLICY=required python3 -B tools/nemo_speed.py --prose --profile m1-prose --ctx 180000 --chunk 2048 --stage-prof`.

| Run | Requested matrices | Hit rate | Copied GiB | Upload µs per requested matrix | Greedy tokens/s | Slowest essay tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 2 MiB cells | 33378 | 70.24% | 14.03 | 16.28 | 44.40 | 41.91 |
| Aligned cells | 33878 | 74.54% | 12.19 | 10.42 | 45.34 | 42.51 |
| Fixed cells repeat | 33482 | 70.31% | 14.05 | 17.17 | 42.08 | 38.62 |

Traffic and time sum rounded counters for staged batches of two and three rows
across the entire run, including warmup and sampled generation. Upload includes
host bookkeeping and waits. The packed cache copied about 14% fewer bytes per
requested matrix. These counters do not measure total DRAM bandwidth. Larger
prefill batches still stream the same weight volume. The five response hashes
matched between the packed run and the fixed repeat. The first baseline's
sampled hash differed. Greedy speed covers three short prompts with 128 output
tokens each. Run variability limits conclusions about sustained speed and
performance at a filled context.

With profiling disabled, the installed build reached 44.05 tokens/s pooled,
41.35 on navigation, 44.02 on climate, 47.17 on libraries and 42.76 sampled.

A fresh-default check with `python3 -B tools/nemo_speed.py --prose` and no
profile override confirmed 25/28 coverage and 180000 context. Greedy throughput
was 43.74 tokens/s pooled with a 40.87 minimum. Sampled prose reached 43.80.
The benchmark uses one parking slot to isolate cold requests.

## Open M1 Max prose throughput regression

Keep `m1-adaptive` opt-in while investigating. On Aurora 7.4.0-aurora29
with the adaptive changes on top of `77210471`, the standard preset fell
22.5% below the historical fresh-default result despite identical coverage.
The cause remains open. Both current runs used the same release binary.

| Run | Preloaded / mapped / staged | Pooled greedy tok/s | Slowest essay | Sampled tok/s |
| --- | --- | ---: | ---: | ---: |
| Historical fresh defaults (above) | 23 / 2 / 3 | 43.74 | 40.87 | 43.80 |
| Current m1-prose | 23 / 2 / 3 | 33.89 | 32.15 | 34.14 |
| Current m1-adaptive | 18 / 9 / 1 | 35.53 | 32.92 | 37.97 |

Run serially with the engine stopped. Each run pools three 128-token greedy
essays by total decode time. DFlash block 4, context capacity 180000, chunk
2048 and 256 MiB staging were common to both. The prompts were short.

```sh
NEMO_SWAP_POLICY=required python3 -B tools/nemo_speed.py --prose --profile m1-prose
NEMO_SWAP_POLICY=required python3 -B tools/nemo_speed.py --prose --profile m1-adaptive
```

Adaptive mapped 13,152 MiB. The last layer needed 1,632 MiB and only
455 MiB remained after pinned memory and reserves. Raising the cap alone
would not admit it. Memory PSI some avg10 at readiness differed substantially
(11.13% standard, 0.70% adaptive). The observed 4.8% advantage is a single
pair of runs. The 49% short-context gain in the direct benchmark compares
against 20 covered layers and cannot establish a gain over the 25-layer preset.

### Bisect result (2027-01-01, same `7.4.0-aurora29` / Borealis `2529224ca8` / `schedutil`)

Rebuilt `fe927c21` in a detached worktree with Forge and ran the identical
`NEMO_SWAP_POLICY=required python3 -B tools/nemo_speed.py --prose --profile m1-prose`
command serially across `fe927c21`, `4d0091d` (defaults ON), and `4d0091d`
(with `STRATA_VK_DIRECT_READBACK=0 STRATA_VK_SINGLE_TOP1=0 STRATA_VK_ZERO_ALLOC=0`).
All three produced identical greedy digests (`d2f262293a268528`,
`2919965bf11d599f`, `b209814c33513385`) and 25/28 coverage (23 + 2 + 3).

| Binary | Flags | Pooled greedy tok/s | Slowest essay | Sampled tok/s | `psi_some` | `idle_reclaimed` Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `fe927c21` (historical on `aurora27` / Mesa `6e98bc6c87`) | stock | **43.74** | 40.87 | 43.80 | — | — |
| `fe927c21` (rebuilt on `aurora29` / Mesa `2529224ca8`) | stock | **32.88** | 30.54 | 33.26 | 7.87% | +35.8 GiB |
| `4d0091d` (on `aurora29` / Mesa `2529224ca8`) | ON | **32.34** | 30.60 | 34.61 | 8.18% | +21.4 GiB |
| `4d0091d` (on `aurora29` / Mesa `2529224ca8`) | OFF | **33.90** | 32.57 | 33.22 | 2.81% | +8.4 GiB |

**Conclusion:** There is **no regression in `rusting-strata`** (`77210471`,
`ec2cc442`, or `4d0091d`). The entire ~25% drop (`43.74 → 32.88 tok/s`)
reproduces identically on the historical `fe927c21` binary.

- **Mesa `6e98bc6c8765...2529224ca8`:** only 4 files changed (a defensive
  fallback in `agx_emit_extract()` plus 3 regression tests) — not the cause.
- **Linux `ec75a78...9a13b0f009c1` (`7.4.0-aurora27` → `7.4.0-aurora29`):**
  contains major `drivers/gpu/drm/aurora/` changes including:
  - `3e61f66083` (`do not take sleeping locks in the mailbox's hard interrupt`)
  - `1a76c87c60` (`eliminate ClpcBusyShare 1 ms wakeup storm and stale SKSM lift deadlines`)
  - `6207701676` (`prevent render handover starvation on Tier 3 and Classic GPUs`)
  - `d0d3ba65cb` (`restore idle buffers after a reclaim that freed nothing`)
  - `d235ae012b` (`arm the backlog when its previous fence just signalled`)
- Note: `private_held` reached **42.68 GiB** (`45,828,603,904` bytes) in
  `aurora_ready` despite `held_limit` printing 31.32 GiB; `held_limit` does
  not hard-refuse `private_held` allocations.
### Root cause confirmed (2027-01-01, pure A/B reboot `aurora29` vs `aurora27`)

Rebooting into `7.4.0-aurora27` with the **exact same** `205e225` binary, Mesa
`2529224ca8`, `high_memory` limits, `schedutil`, `vm.page-cluster=0`, `~/.drirc`,
0B swap, and 56 GiB free RAM immediately recovered **+23.3% NemoChonk throughput**
and **+49% to +73% GPU bandwidth**:

| Metric | `7.4.0-aurora29` (no `agx_vote_hold`) | `7.4.0-aurora27` (with `agx_vote_hold`) | Delta |
| --- | ---: | ---: | ---: |
| `m1-prose` pooled greedy | 33.18 tok/s | **40.92 tok/s** | **+23.3%** |
| `prose` / `climate` / `libraries` | 31.47 / 32.82 / 35.51 | **37.77 / 41.21 / 44.31** | **+20.0% to +25.6%** |
| 32 MiB `mt=2` `READ4x` (SLC) | 355.8 GB/s | **616.0 GB/s** | **+73.1%** |
| 32 MiB `mt=0` `READ4x` (SLC) | 352.7 GB/s | **592.2 GB/s** | **+67.9%** |
| 256 MiB `mt=0` `READ4x` (DRAM) | 246.7 GB/s | **368.3 GB/s** | **+49.3%** |
| 256 MiB `mt=0` `XOR4x` (DRAM) | 235.7 GB/s | **365.4 GB/s** | **+55.0%** |
| 256 MiB `Q0 EXCLUSIVE` copy | 223.6 GB/s | **331.2 GB/s** | **+48.1%** |
| 256 MiB `Q0 CONCURRENT` copy | 223.0 GB/s | **271.3 GB/s** | **+21.7%** |

**Exact root cause:** `/etc/modules-load.d/agx_vote_hold.conf` requests the
out-of-tree module `agx_vote_hold.ko`, which calls
`apple_pmp_agx_activity_begin()` to assert the **T6001 AGX PS-REQ bit 9** PMP
bandwidth vote (since `pmp_report.agx_vote=Y` is enabled with
`agx_vote_idle_ms=250`, but `drm_aurora` never calls
`apple_pmp_agx_activity_begin()`/`end()` in upstream source). That module was
only built in `/lib/modules/7.4.0-aurora27/extra/agx_vote_hold.ko` and was
**missing from `/lib/modules/7.4.0-aurora29/extra/`**.

- **There is no regression in `rusting-strata`, Mesa `2529224ca8`, or `drm_aurora`'s code.**
- Reproducible source and `Makefile` are now committed in `tools/agx-vote-hold/`
  so `agx_vote_hold.ko` can be rebuilt for `7.4.0-aurora29` and every future
  Aurora kernel until `drm_aurora` calls `apple_pmp_agx_activity_begin()`/`end()`
  directly.
- Bonus finding at full bandwidth on `aurora27`: `Q0 CONCURRENT` copy is
  **18.1% slower** than `Q0 EXCLUSIVE` (`271.3` vs `331.2 GB/s`), making
  `STRATA_VK_NO_TQ` worth A/B testing on real NemoChonk runs.

### Adaptive mapping expansion (2027-01-01, `7.4.0-aurora29` + `agx_vote_hold`)

With `agx_vote_hold` restored and `m1-adaptive` expanded (`preload_layers=28`,
MXFP4-first preload, smallest-first non-MXFP4 RO import, `Headroom` skip,
single-counted `STRATA_NEMO_ADAPTIVE_MARGIN_MB=256`, `PinAccounting` 1.25×
overshoot tolerance):

- **`m1-adaptive` (`26 + 2 + 0 = 28/28`):** **`47.10` / `46.77` tok/s** pooled
  prose (`prose` 43.11 / 42.42, `climate` 47.52 / 46.89, `libraries` 51.39 / 51.99,
  `sample_prose` 50.28 / 49.04); `--probe`: `code` **48.32**, `prose` **44.40**,
  `repeat` **59.37**, `stream` **55.05**, `sample` **47.32**, `tool_auto` **47.52**,
  `tool_none` **48.51**. `ram_avail` 9.60–9.67 GiB, `user_unreclaimable` 3,219 MiB,
  `private_held` 46.6 GiB.
- **Matched `m1-prose` (`23 + 2 + 3 = 25/28`):** `40.98` tok/s pooled prose;
  `--probe`: `code` 38.19, `prose` 35.92, `repeat` 49.26, `stream` 46.57,
  `sample` 38.03, `tool_auto` 41.02, `tool_none` 41.15.
- See [docs/AURORA_UMA.md](docs/AURORA_UMA.md#adaptive-expert-mapping) for the
  full comparison table including `23p/4608m`, `23p/6144m`, `22p/7680m`,
  `23p/9216m` (RO-first), and `23p/10240m`. Keep `m1-adaptive` opt-in until
  validated on sustained full-context prompts.

### Filled-context validation under desktop load (2027-01-01, `7.4.0-aurora29` + `agx_vote_hold`)

Measured with `~6.7 GiB` desktop RAM in use (`57.4 GiB` `MemAvailable` before
launch, `1.14 GiB` zram swap used, `psi=0.00/0.00`, `180k` ctx configured,
DFlash `q4/B4`, non-repetitive code+prose prompts):

| Profile (effective split) | `ram_avail` (ready → 32k → 2nd 32k) | `unrec` | `swap` Δ | `psi` after 32k | Short prose | `16k` (pp / tg) | `32k` (pp / tg) | 2nd `32k` (pp / tg) |
| --- | --- | ---: | ---: | --- | ---: | --- | --- | --- |
| `m1-prose` (`24/0/4`, capped from `26/0/2`) | 9.87 → 9.41 → 8.87 GiB | 683 MiB | 0 MiB | 0.00 / 0.00 | 38.25 | 378.3 / 33.70 | 386.2 / 32.23 | 383.4 / 29.42 |
| `m1-adaptive` (`25/2/1`, capped from `28/15360`) | 5.97 → 5.12 → 4.50 GiB | 3,491 MiB | +1 MiB | 0.00 / 0.00 | 41.07 | 387.2 / 37.55 | 400.4 / 38.14 | 398.6 / 34.60 |

Both profiles stayed completely stable across `~84k` cold prefilled tokens with
zero PSI stalls, essentially zero swap growth, and identical greedy digests for
`warmup`, `short_prose`, `ctx_16k`, and `ctx_32k`. `m1-adaptive` safely rolled
back layer 37 after pinning pushed `MemAvailable` from `8,286 → 6,382 MiB`
(drop `1,904 MiB` > `1.25×` of `1,404 MiB`), keeping desktop headroom intact.
Both `2nd 32k` requests ran cold (`cache_n: 0`), confirming two full 33.9k
prefills back-to-back. Note: under `~6.7 GiB` desktop load, `m1-prose` drops
below 40 tok/s at 16k–32k (`32.2–33.7 tok/s`), while `m1-adaptive` stays
`+11% to +18%` faster (`37.6–38.1 tok/s`, `400.4 tok/s` prefill) at `4.5–6.0 GiB`
free RAM.

## v1.8.12 audit and M1 Max tuning pass (2027-01-01)

Full review of commit history, docs, `run-nemochonk-q3.sh`, `nemo-launcher`, and
working-tree feature additions under live desktop load (`~53 GiB` free RAM,
`3.3 GiB` zram swap used, `7.4.0-aurora29` + `agx_vote_hold`, `180k` ctx,
DFlash2 `q4/B4`):

1. **`STRATA_NEMO_COUPLED` flipped to opt-in (`=1`, default OFF):** Because
   `dflash.rs` drafts independently from `q` rather than sharing the Gumbel
   key, default-ON coupled verification bypassed `accept_filtered_dist` and
   dropped acceptance on real tool-enabled `temp=1, top_p=1, min_p=0.005`
   requests from **`121/254` (47.6%) → `112/277` (40.4%)**
   (**`38.97 → 37.53 tok/s`**). *(Non-tool `nemo_speed.py --prose` probes had
   `steer.ban = Some([TOOL_CALLS])`, which already disabled `coupled_key`.)*
2. **`VK_SHARING_MODE_EXCLUSIVE` default on Apple iGPUs (`STRATA_VK_TQ=1` opts back in):**
   Creating a separate transfer queue forced all Vulkan buffers into
   `VK_SHARING_MODE_CONCURRENT` (`src/vulkan/mod.rs:1411`). Disabling it by
   default on `apple && igpu` delivered a repeatable **`+3.0%` to `+4.2%`** gain
   at matched `24/28` residency (`38.05 → 39.20` pooled back-to-back with
   identical digests; `libraries` `41.11 → 43.07`, `warmup` `41.32 → 47.71`,
   `sample_prose` `40.13`; earlier paired sweep `39.23–39.53 → 40.27–40.87`).
3. **Lossless MXFP4 2-bit E8M0 packing (`STRATA_VK_MXFP4_E2`, default ON):**
   Saved **exact `768 MiB`** across 24 resident layers (`36,996 MiB` vs
   `37,764 MiB` unpacked), admitting **`+1` resident layer** (`23/28 → 24/28`,
   `38.31 → 39.23–39.53` greedy, `35.16 → 39.63–39.88` sampled).
4. **Confirmed defaults (no drift):** `agx_vote_hold` loaded, `vm.page-cluster=0`,
   `vm.watermark_scale_factor=30`, `vm.swappiness=10`, `rustingstrata-cap`
   (`cap_sys_nice=eip`, `STRATA_VK_PRIORITY=high`), and
   `hk_host_memory_read_only=true` auto-set in `src/vulkan/mod.rs`. `m1-prose`
   (`26p/0m, stage_mb=256, PREFETCH=0, block=4, head=131072`) beat or tied
   `stage=512` (`40.40`), `PREFETCH=1` (`40.29`), `HEAD_SCREEN=1` (`40.12`),
   `SCHED2=1` (`37.34`), `block=8` (`38.73`), and `head=65536` (`40.80` /
   `39.38` sampled). `m1-adaptive` (`28p/15360m`) hit **`41.36` pooled**
   (`24/1/3 = 25/28`, `8.85 GiB` free).
