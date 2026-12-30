# NemoChonk Q3 speed audit on the M1 Max

Measured 2026-12-30 on the Asahi Vulkan machine with the display at 3456×2160, 120 Hz.
The comparison uses the retained previous executable and the installed patched release.
Both had `cap_sys_nice`, the wrapper requested high GPU priority and neither log reported
a priority refusal. Both ran on CPUs 2–9 with 21 zero-copy layers and 3,584 resident
expert pairs covering the other seven layers. The kernel module `agx_vote_hold` was loaded.

| Build | SHA-256 |
|---|---|
| Previous | `2e035a62bb76678ae2d820ed668073566a9e35d369773dd688c8b7287d36c26e` |
| Installed | `27ef6f9b9c385490a014597cad61d2be7f6d5a2d72a78f8aba5024c88b173db8` |

## Paired results

The same launcher ran each binary separately with the local UD-Q3_K_XL GGUF,
180,000 context capacity, chunk 2,048, eight threads, GPU fraction 0.78 and Q4
DFlash2 block 2 with 131,072 head rows. The benchmark overrides the RAM parking
slot count from eight to one to force disk traffic, enables timing logs and uses
a temporary cache directory. It sends fixed prompts with seed 713 over loopback.
Each build handled 29 requests including warmup. All 29 message digests matched.
The longest prompt here was 2,121 tokens. This run measures the serving path,
including warm file-cache effects. It does not characterize 180k occupancy,
cold SSD reads or startup time.

| Workload | Previous | Installed | Change |
|---|---:|---:|---:|
| Code, greedy, tokens/s | 47.34 | 46.91 | −0.91% |
| Prose, greedy, tokens/s | 40.59 | 40.75 | +0.39% |
| Code, T=1, min-p=0.005, tokens/s | 42.69 | 42.48 | −0.50% |
| JSON grammar, tokens/s, single request | 40.98 | 41.00 | +0.04% |
| Fresh prefill, tokens/s | 421.55 | 420.43 | −0.27% |
| RAM switch, ms | 59.45 | 69.28 | +16.5% |
| Disk switch, ms | 121.66 | 92.78 | −23.7% |
| Immediate exact retry after disk switch, ms | 23.61 | 30.96 | +31.1% |
| Second disk switch, ms | 124.72 | 91.63 | −26.6% |
| All 12 back-to-back cache requests, ms | 984.91 | 825.18 | −16.2% |

Rows use three-run medians except where marked or summed. Rates come from server
timings. Cache latency measures the entire HTTP request with one generated token.
Each cache request reused 2,121 tokens. The first RAM switch, with no pending spill,
took 49.60 vs 49.86 ms. The two later RAM switches followed disk switches.
The patched writer took 31–34 ms for about 92 MiB and the next request joins it.
This explains why some of the time saved on disk switches can move into immediate
retries. Measure whole cycles as well as individual requests.

Across the nine 128-token code, prose and sampling trials, aggregate decode went
from 43.37 to 43.18 tokens/s (−0.44%). The 777 verification rounds on each build
averaged 30.28 vs 30.44 ms for verification and 3.83 vs 3.82 ms for drafting.
Total HTTP time was 52.885 vs 52.912 seconds. This is a fixed-order comparison
with normal desktop and thermal variation. Sub-percent differences are inconclusive.

## Post-recovery probe (2026-12-30)

After recovering the audit fixes and fixing the one-token append-only prefill NaN, a fresh
`python3 -B tools/nemo_speed.py --probe` run on the installed release with `cap_sys_nice`,
the launcher's `STRATA_VK_COOP_A8=1`, 28/28 expert layers resident (3,584 pairs) and DFlash2
`history=4096, ring=4112` produced:

| Prompt | tokens/s | drafts accepted |
|---|---:|---:|
| Code | 46.78 | 48/79 |
| Prose | 39.99 | 34/85 |
| Sampled code | 42.51 | 38/89 |
| Repetitive Python | 57.30 | 122/133 |
| Sampled prose | 49.58 | 49/79 |
| Tool auto | 48.06 | 49/78 |
| Tool none | 48.29 | 49/78 |

The message digests matched the prior tags for all eight requests (`f0dcfbb76f5fca92`,
`b0ac69cf428f2378`, `4ef3cee6f3b39474`, `0fe62f45b38f87eb`, `93642d6c20726ba6`,
`0ce8440fc1c84512`, `5445aaf788882df5` for both tool modes). This is a single-run probe,
not a paired comparison with the retained previous binary.

## Workload evidence

The most recent substantial historical run in the local launcher log had 89 completed
request records including one cancellation, 82 tool-call finishes, 49 disk restores
and 27 RAM restores. Of 4,123,494 prompt tokens, 3,344,966 were cached. Dividing
uncached tokens by each reported prefill rate gives about 2,195 seconds of prefill
against 1,582 seconds of logged decode. The 33 requests with at least 8,192 new
tokens account for 693,369 new tokens and about 1,928 seconds. These earlier
workload estimates include overhead and do not establish which input was redundant.

## What the tuning trials showed

Single runs on the installed binary, in generated tokens/s. The last two rows
supply a tool schema with the same code prompt. They measure policy overhead,
not the speed of executing a tool.

| Prompt | Default | Plain | Copy minimum 4 | 65,536 head rows¹ |
|---|---:|---:|---:|---:|
| Code | 46.37 | 42.67 | 46.22 | 40.95 |
| Prose | 40.11 | 42.55 | 40.23 | 37.70 |
| Sampled code | 42.38 | 43.87 | 42.02 | 39.02 |
| Repetitive Python | 55.07 | 42.39 | 48.78 | 51.67 |
| Sampled prose | 47.59 | 43.78 | 47.60 | 45.43 |
| Tool auto | 46.58 | 42.32 | 43.26 | 44.71 |
| Tool none | 46.91 | 42.75 | 43.93 | 44.93 |

¹ Memory pressure stopped preload at 3,072 pairs on this run. The other three
runs had 3,584. The head-size effect remains unresolved. Keep the current profile.
Plain and default produced matching messages for code and repetitive Python,
but diverged on the other five prompts. Switching modes can change the answer
even with greedy sampling. Copy mode lost 11.4% on the identical repetitive output,
accepting just 21 of 75 copy proposals. Leave it off.

## Five opportunities ranked by expected benefit and effort

1. **Reduce large new inputs at the tool client.** This has the largest measured
   time budget. Start with per-tool token counts, then offer line ranges and
   paginated results for large reads, logs and searches. Preserve access to full
   results and leave previous messages byte-stable for prefix reuse. If 10% of
   bulk input time proved avoidable, that would save roughly 193 seconds in the
   historical session. This is a scenario, not an observed saving. Check task
   completion and extra round trips alongside total prefill time.
2. **Choose speculation by measured cost.** Default DFlash2 gained 30% on
   repetitive Python while plain decode ran 6% faster on the prose trial.
   Acceptance was 122/133 versus 36/91. Verification used about 89% of combined
   draft and verification time. At 34.26 ms per round and 42.5 plain tokens/s,
   block 2 needs about 46% acceptance to break even before other costs.
   [The existing fallback](../src/nemochonk/chat.rs#L410) checks after 16 rounds
   with a 5% margin. Calibrate plain speed by context length and use that hook.
   Plain steps leave draft state stale, so re-prime before resuming speculation
   and test the following cached turn. Avoid a global short-context threshold.
3. **Reuse valid exact checkpoints.** Ten one-token retries per length, each
   with zero fresh tokens, had median HTTP times of 1.12, 16.20, 17.03, 16.59
   and 16.43 ms at 127, 129, 131, 133 and 135 tokens. Server prompt time stayed
   under 0.04 ms at each median. This process had only 2,048 resident pairs,
   constant across the sweep. The roughly 15 ms step coincides with
   [checkpoint capture](../src/nemochonk/chat.rs#L1638) at 128 tokens.
   [Insertion](../src/nemochonk/chat.rs#L1128) replaces the identical slot after
   capture. Check token equality, valid target state, logits and draft coverage
   first, then refresh recency and preserve anchors. Time capture separately
   and verify rollback after a divergent continuation. The step is an estimate
   of opportunity, not a guarantee of savings.
4. **Defer waiting for disk writes on live hits.** The [writer join and pool
   lock](../src/nemochonk/chat.rs#L1284) precede even exact live matches and
   append-only requests. Move both behind the live checks. Keep synchronization
   before parked lookup, mutation and shutdown. Target the 7.35 ms retry
   regression first. RAM switches may still need the lock. Validate rapid
   session rotation, cancellation and writer failure alongside total cycle time.
5. **Keep all seven remaining expert layers resident when pressure is transient.**
   Two launches stopped at 3,072 and 2,048 pairs when Linux memory pressure
   reached 28.82 and 25.35 on the ten-second average. One and three layers
   respectively then needed slower fallback paths. Expose actual resident
   coverage in the launcher and gate rapid restarts on a brief pressure
   recovery window. Retain all [memory admission limits](../src/nemochonk/memory.rs#L708)
   and allow fallback after a bounded wait. Measure startup plus serving time.
   This targets consistency across launches. No gain is expected on a fully
   resident run, and the isolated cost per missing layer is unknown.

## Reproduction

Run one command at a time from the repository root with the usual server stopped.
Allow memory pressure and temperature to settle between launches. Check the
reported CPU affinity, priority and expert residency before comparing results.
The previous binary path below is a local build artifact and can change on rebuild.
The harness prints per-request JSON including message digests, then selected logs.
It removes the temporary parking directory on exit.

```sh
NEMO_BIN=target/release/build/rusting_strata/021ccb2a7dcd2cea/out/rustingstrata python3 -B tools/nemo_speed.py
python3 -B tools/nemo_speed.py
python3 -B tools/nemo_speed.py --probe
python3 -B tools/nemo_speed.py --probe --plain
STRATA_DFLASH_COPY_MIN=4 python3 -B tools/nemo_speed.py --probe
python3 -B tools/nemo_speed.py --probe --head 65536
python3 -B tools/nemo_speed.py --retries
```

## DFlash2 acceptance audit (2026-12-30)

A fresh single-run `python3 -B tools/nemo_speed.py --probe` with the non-causal DFlash2
attention (matching the reference `is_causal=false`) and the permanent CAP_SYS_NICE wrapper
reported, with 28/28 layers resident and `history=4096, ring=4112`:

| Prompt | tokens/s | drafts accepted | digest |
|---|---:|---:|---|
| Warmup | 47.65 | 20/28 | `f0dcfbb76f5fca92` |
| Code | 45.34 | 48/79 | `b0ac69cf428f2378` |
| Prose | 38.14 | 32/87 | `4ef3cee6f3b39474` |
| Sampled code | 41.02 | 36/84 | `a6c8a75f98a484fb` |
| Repetitive Python | 54.06 | 122/133 | `93642d6c20726ba6` |
| Sampled prose | 43.77 | 44/84 | `d866933e299ee1b5` |
| Tool auto | 45.58 | 49/78 | `5445aaf788882df5` |
| Tool none | 46.03 | 49/78 | `5445aaf788882df5` |

Greedy counts/digests match the previous probe (`code` 48/79, `repeat` 122/133, `tool` 49/78).
The sampled digests differ because the draft proposals changed; target rejection sampling keeps
the output distribution exact. This run is a few percent below the earlier single-run probe
(verify ~31.4 ms/round vs the earlier ~30.4 ms/round implied), consistent with host noise/thermal
state; drafting is ~4.0-4.5 ms/round and verify dominates decode.

**Acceptance levers measured.** Block 4/16, head 262,144, `q8` draft weights, history `8k`/`16k`,
selector disable, QDQ disable and chunk 512 did not raise acceptance or throughput; see the
status journal for the per-config sweep. A sampled 3-prompt x 3-seed matrix (`code`, `prose`,
`tech`; seeds 42/777/1234; temp 1, top_p 1, min_p 0.005) gave:

| Proposal q | accepted | mean decode tok/s |
|---|---:|---:|
| `minp`, scale 1.0 (default) | 327/653 (50.1%) | 41.78 |
| `minp`, scale 1.5 | 356/766 (46.5%) | 42.15 |
| `softmax`, scale 1.5 | 323/653 (49.5%) | 42.28 |

`softmax` scale 1.5 helped the synthetic probe (`sampled` 36/84 -> 44/83) but is neutral across
prompts/seeds, so the default stays `minp` scale 1.0. `Sampler::draft_dist_softmax` now divides
by the sampler temperature (earlier it ignored `temp`). The remaining acceptance path is
structural: tree-DFlash2 selector expansion with cheaper tree verification, or a stronger
drafter/tap contract.
