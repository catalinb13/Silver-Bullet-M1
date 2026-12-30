# A design test for 80 single-stream tokens/s on the M1 Max

The working constraint is unchanged greedy target verification with the local
NemoChonk Q3_K_XL. Training a proposer is allowed in the design. Changing the
target weights, pruning experts or trusting unverified predictions changes
the experiment. None of those changes was made here.

## What was measured

Two passages contain the France and Python merge prompts followed by their
128-token greedy outputs, retokenized together. A grouped prefill records
the actual ten expert IDs per token in each of 28 routed layers. For each
sliding window we count a pair once per distinct (layer, expert), weighted
by its actual up and down tensor sizes. This models ideal reuse on a correct
linear continuation. Branches or rejected proposals can have different routes.

The verifier replay uses the same passages. After a four-token prefix it
rotates widths 2, 4, 8 and 16, moving forward by one known token after each
test. It skips one warm-up per width. The timer includes embeddings, target
layers, recurrent state snapshots, taps, full target head and GPU top-1
readback. It excludes draft, rollback, draft KV commit and streaming. The
reported rate divides width by mean latency, granting perfect proposals
at zero cost. It is a diagnostic on this workload, not generated throughput
or a hardware ceiling. Widths visit different positions.

| Width | Expert GB, prose / Python | Repeated expert bytes | Verify ms, prose / Python | Free perfect proposals, tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.888 / 0.888 | 0% | — | — |
| 2 | 1.418 / 1.460 | 20% / 18% | 40.81 / 40.87 | 49.0 / 48.9 |
| 4 | 2.237 / 2.424 | 37% / 32% | 57.16 / 57.58 | 70.0 / 69.5 |
| 8 | 3.536 / 4.009 | 50% / 44% | 121.09 / 122.42 | 66.1 / 65.3 |
| 16 | 5.485 / 6.469 | 61% / 54% | 203.72 / 206.26 | 78.5 / 77.6 |

The target GGUF contains 3.739 GB outside input embeddings and routed
weights. The draft adds 0.838 GB excluding sparse codebooks and another
0.554 GB pass through the shared output head. Assuming a single read of
each and perfect within-window expert reuse, width four costs 7.37–7.55 GB
and width eight costs 8.67–9.14 GB. At the project's 302 GB/s streaming
reference those are 24–25 and 29–30 ms. This model omits activation traffic,
repeated projections, launch overhead and cache effects. It is a weight
budget, not a DRAM counter. At width two even eliminating all duplicated
expert fetches saves only about 0.32–0.36 GB, roughly 1 ms at that bandwidth.

## What the GPU experiment isolates

STRATA_NEMO_DIRECT_WIDE=1 extends direct GPU slot dispatch through 16
tokens. Default routing goes through the host above four. Direct dispatch
avoids 28 router readbacks but repeats expert work. Mean width-eight time
went to 104.39 / 94.80 ms and width-16 time to 203.48 / 183.84 ms. Python
also ran faster at unchanged width two (37.19 vs 40.87 ms), so attributing
its entire improvement to routing would overstate the result. Prose stayed
near 41 ms at width two. Direct wide routing is experimental and may change
floating-point order. STRATA_NEMO_GROUP_VERIFY still takes precedence.

At width eight, 94.80 ms already needs 7.58 committed tokens for 80 tok/s.
Even a perfect eight-token round leaves just 5.20 ms for everything else.
The fast Vulkan GEMVN path splits Q6_K, Q8_0 and fp16-input Q5_K at four
rows. Thus eligible projections issue two weight sweeps for eight tokens.
Simply increasing the unroll count previously exhausted registers (Round 4).
A speculative tree still pays for every visited node, including siblings
that cannot both be committed. A linear replay gives no free tree speedup.

## Would a better selector rescue this draft?

Reconstruct greedy output IDs from verified prefixes and corrections. At
each observed anchor, count how far the true continuation lies inside
the precomputed top-32 sets, even after the first rejection. Rankings
depend on the previous candidate, but set membership does not. This
grants hindsight and zero search cost. It is local to the observed anchors,
not a bound on a different drafter or different histories.

| Width | Full windows, prose / Python | Actual tokens/round | Perfect shortlist choice |
| ---: | ---: | ---: | ---: |
| 4 | 78 / 76 | 1.60 / 1.64 | 2.62 / 2.46 |
| 8 | 76 / 74 | 1.59 / 1.65 | 2.68 / 2.50 |

Width four uses earlier Round 13 traces. At width eight with direct GPU
routing and rank logging enabled, actual 128-token runs reached 13.03 /
13.71 tok/s. Outputs matched the two-token controls byte for byte. Even
the hindsight choices at those anchors would need total round times of
33.6 / 31.3 ms for 80 tok/s. The optimistic weight budget alone is
28.7 / 30.3 ms. This is why a bigger selector search is a low priority.

## Proposed first build

Start with a four-position verifier and a proposer trained specifically on
this quantized target. A falsifiable budget is **3.2 committed tokens in
40 ms**, split into 3 ms for proposing, 36 ms for verifying and 1 ms for
commit and control. These are engineering targets. At 6.0–6.2 GB of target
weights with perfect route reuse the verifier alone needs 166–171 GB/s
of useful weight throughput including its stalls. Actual traffic is higher.
If each successive draft has the same conditional hit probability p, then
1 + p + p² + p³ = 3.2 requires p around 85%. Measure the three conditional
hit rates separately. A high first-slot score alone is insufficient.

1. **Test predictability before training a large model.** Extract the last
   committed target feature rows, anchor ID and next three greedy target IDs
   on real tasks. Split by document before sampling windows. First test a
   small recurrent proposer that ingests compressed target features once
   and then consumes its own predicted token embedding at each step. Give
   it a small learned candidate vocabulary plus copy candidates from the
   prefix and exact repeated code spans. Avoid an extra 554 MB full-head
   sweep. Measure free-running accepted prefixes on held-out documents,
   including vocabulary misses. Distill against the local Q3 target. Train
   on the target's own continuations as well as forced prefixes. Always
   verify every committed proposal. Only the proposer may be approximate.
2. **Build a GPU-only expert scheduler.** Start with 40 routed slots per
   layer, one workgroup constructing a 512-entry expert-to-token bit mask
   and an inverse slot map. Compact active IDs by popcount into one-, two-
   and three/four-use lists. Use bounded dispatch with an early return or
   indirect counts. A multi-use workgroup should load an expert weight tile
   once and apply it to the indicated token rows. Scatter outputs back in
   original slot order for the weighted sum. Compare against direct slots
   on the same recorded routes, including all-unique and all-shared cases.
   At four tokens this alone cannot close the latency gap.
3. **Attack dense work and dispatch together.** Prototype a fixed four-row
   kernel that decodes one quantized tile and streams small activation
   fragments across it, keeping f32 accumulators. Benchmark actual Q6_K
   K/V and Q8_0 shapes. Keep a reusable command sequence and scratch buffers
   across rounds. Fuse exact target argmax with head projection via per-tile
   maxima and a final reduction. Preserve tie-breaking and rollback state.
   Require a verified replay improvement before expanding to eight rows.

If either gate misses, recompute committed tokens / total ms. For example,
2.5 tokens at 40 ms gives 62.5 tok/s. Additional tree branches are justified
only when extra committed tokens divided by extra milliseconds beats the
existing rate. A tree also needs parent-indexed convolution history, recurrent
state and ancestor-masked attention. The current linear rollback is inadequate.

## Reproduction

Run from the repo with a single saved passage of 32–512 tokens. The first
two commands use known text. The last uses the original short prompt.
Replay exits without generating. Run each trace in a separate process.

```bash
draft=../nemochonk-aurora/runtime-nocow/dflash2-nemochonk/model-dflash-q8_0.gguf
args=(generate --gpu --backend vulkan --temp 0 --ctx 2048 --chunk 512 --threads 7 --vram-margin 0)
passage="$(cat passage.txt)"
STRATA_NEMO_ROUTE_TRACE=1 ./run-nemochonk-q3.sh "${args[@]}" --prompt "$passage" -n 1 2>routes.log
STRATA_NEMO_VERIFY_REPLAY=1 ./run-nemochonk-q3.sh "${args[@]}" --draft-model "$draft" --prompt "$passage" -n 1 2>verify.log
python3 tools/nemo_replay.py routes.log verify.log
STRATA_NEMO_DIRECT_WIDE=1 STRATA_DFLASH_BLOCK=8 STRATA_DFLASH_RANKS=1 STRATA_DFLASH_PROF=1 ./run-nemochonk-q3.sh "${args[@]}" --draft-model "$draft" --prompt "The capital of France is" -n 128 2>ranks.log
python3 -B tools/dflash_coverage.py <ranks.log
```

For direct replay add STRATA_NEMO_DIRECT_WIDE=1 to the second command.
The byte model is specific to these two GGUFs. Route and rank logs contain
model decisions and token IDs. Keep traces local for private prompts.
