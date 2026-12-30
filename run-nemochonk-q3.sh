#!/usr/bin/env bash
# RustingStrata on NemoChonk Q3 (M1 Max / Borealis). Pins to the 8 performance cores (CPU2-9; CPU0-1 are E-cores),
# keeps the routed experts resident within the weight budget, and enables NemoChonk's grouped Vulkan decode path.
# Usage: ./run-nemochonk-q3.sh bench --model "$MODEL" --gpu --backend vulkan --ctx 2048 --pp 64 --tg 16
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "$0")" && pwd)"
BIN="${NEMO_BIN:-$ROOT/target/release/rustingstrata}"
MODEL="${NEMO_MODEL:-~/Projects/nemochonk-aurora/runtime-nocow/NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf}"
export STRATA_PRELOAD=0
export STRATA_NEMO_FAST=1
export STRATA_VK_MM=1
export STRATA_VK_COOP_A8=1
# The one-time preload decompression can briefly raise PSI or swap a page out;
# keep all MoE layers resident instead of stranding layers on CPU/staging.
export STRATA_NEMO_SWAP_DELTA_MAX_MB="${STRATA_NEMO_SWAP_DELTA_MAX_MB:-1024}"
export STRATA_NEMO_PRESSURE_SOME_MAX="${STRATA_NEMO_PRESSURE_SOME_MAX:-25}"
export STRATA_NEMO_PRESSURE_FULL_MAX="${STRATA_NEMO_PRESSURE_FULL_MAX:-25}"
# Keep CAP_SYS_NICE independent of rebuilt target binaries: prefer the
# one-time-installed capability wrapper, then fall back to a capped BIN.
CAP_WRAPPER="${NEMO_CAP_WRAPPER:-$HOME/.local/bin/rustingstrata-cap}"
RUN_BIN=("$BIN")
if [[ -x "$CAP_WRAPPER" ]] && command -v getcap >/dev/null 2>&1 \
    && getcap "$CAP_WRAPPER" 2>/dev/null | grep -q cap_sys_nice; then
    RUN_BIN=("$CAP_WRAPPER" "$BIN")
    if [[ -z ${STRATA_VK_PRIORITY+x} ]]; then
        export STRATA_VK_PRIORITY=high
    fi
elif [[ -z ${STRATA_VK_PRIORITY+x} ]] && command -v getcap >/dev/null 2>&1 \
    && getcap "$BIN" 2>/dev/null | grep -q cap_sys_nice; then
    export STRATA_VK_PRIORITY=high
fi
# On UMA an absolute weight budget can exceed available desktop memory.
# Leave room for cache, draft and working buffers. An omitted context can
# use the full trained length, so treat it like a long-context request.
ctx=
prev=
for arg in "$@"; do
    if [[ $prev == --ctx ]]; then ctx=$arg; fi
    case "$arg" in --ctx=*) ctx=${arg#--ctx=};; esac
    prev=$arg
done
if [[ $ctx =~ ^[1-9][0-9]*$ ]] && (( ctx <= 32768 )); then
    export STRATA_DS_GPU_FRACTION="${STRATA_DS_GPU_FRACTION:-0.90}"
else
    export STRATA_DS_GPU_FRACTION="${STRATA_DS_GPU_FRACTION:-0.78}"
fi
# Default sampling comes from the GGUF (temp=1, top_p=1, min_p=0.005); pass --temp 0 for greedy.
# Optimal verified DFlash2 setup: Q4_0 draft + non-causal attention + block 2 + 131,072-row
# draft head + 4096-token KV window + mask-RMS repair + adaptive plain fallback.
#   Prior full-clock measurements: CODE_G ~58 tok/s, PROSE_G ~47 tok/s; post-recovery probe
#   (28/28 MoE layers, Q4_0/B2/HR131k): code ~45 tok/s, prose ~38 tok/s, repeat ~54 tok/s.
# Overrides:
#   STRATA_DFLASH_Q6=1 (or Q5=1) for higher-precision draft weights, or STRATA_DFLASH_Q4=0 for raw Q8_0.
#   STRATA_DFLASH_Q_MODE=softmax STRATA_DFLASH_Q_SCALE=1.5 for the opt-in sampled proposal calibration.
#   STRATA_VK_PRIORITY=medium|low to override the auto-enabled high priority (requires cap_sys_nice+ep).
if [[ ${1:-} == generate || ${1:-} == serve ]]; then
    export STRATA_NEMO_FUSE_VERIFY="${STRATA_NEMO_FUSE_VERIFY:-1}"
    if [[ -n ${STRATA_DFLASH_Q6:-} && ${STRATA_DFLASH_Q6} != 0 ]]; then
        unset STRATA_DFLASH_Q4 STRATA_DFLASH_Q5
        export STRATA_DFLASH_Q6=1
    elif [[ -n ${STRATA_DFLASH_Q5:-} && ${STRATA_DFLASH_Q5} != 0 ]]; then
        unset STRATA_DFLASH_Q4 STRATA_DFLASH_Q6
        export STRATA_DFLASH_Q5=1
    elif [[ ${STRATA_DFLASH_Q4:-1} == 0 ]]; then
        unset STRATA_DFLASH_Q4 STRATA_DFLASH_Q5 STRATA_DFLASH_Q6
    else
        unset STRATA_DFLASH_Q5 STRATA_DFLASH_Q6
        export STRATA_DFLASH_Q4=1
    fi
    export STRATA_DFLASH_BLOCK="${STRATA_DFLASH_BLOCK:-2}"
    export STRATA_DFLASH_HEAD_ROWS="${STRATA_DFLASH_HEAD_ROWS:-131072}"
    export STRATA_DFLASH_HISTORY="${STRATA_DFLASH_HISTORY:-4096}"
    export STRATA_DFLASH_Q_MODE="${STRATA_DFLASH_Q_MODE:-minp}"
    export STRATA_DFLASH_Q_SCALE="${STRATA_DFLASH_Q_SCALE:-1.0}"
    if [[ ${1:-} == serve ]]; then
        export STRATA_DFLASH_ADAPT="${STRATA_DFLASH_ADAPT:-1}"
        export STRATA_NEMO_READ_LINES="${STRATA_NEMO_READ_LINES:-256}"
        # Under pressure uploads can shrink to one expert. Pace those
        # transfers briefly, then recheck the same admission limits.
        export STRATA_NEMO_PACE_MS="${STRATA_NEMO_PACE_MS:-1}"
        export STRATA_NEMO_PRELOAD_RETRY_MS="${STRATA_NEMO_PRELOAD_RETRY_MS:-2000}"
    fi
    # The Q3 target's Q6_K mask row has signed zero scales. The draft-only
    # direction estimate repairs it for greedy and sampled proposals alike.
    # Set STRATA_DFLASH_MASK_RMS=0 to use the original embedding.
    export STRATA_DFLASH_MASK_RMS="${STRATA_DFLASH_MASK_RMS:-0.00003}"
fi
# In serve mode, auto-attach the DFlash2 drafter unless caller passed --draft-model or set STRATA_DFLASH=0.
DRAFT_MODEL="${NEMO_DRAFT_MODEL:-~/Projects/nemochonk-aurora/runtime-nocow/dflash2-nemochonk/model-dflash-q8_0.gguf}"
extra_args=()
if [[ ${1:-} == serve && ${STRATA_DFLASH:-1} != 0 && -r "$DRAFT_MODEL" ]]; then
    has_draft=0
    for a in "$@"; do case "$a" in --draft-model|--draft-model=*) has_draft=1;; esac; done
    if (( ! has_draft )); then extra_args+=(--draft-model "$DRAFT_MODEL"); fi
fi
# Inject the default model unless the caller passed one.
has_model=0
for a in "$@"; do case "$a" in --model|--model=*) has_model=1;; esac; done
if [ "$#" -ge 1 ] && [ "${1#-}" = "$1" ]; then
    sub="$1"; shift
    if (( ! has_model )); then extra_args+=(--model "$MODEL"); fi
    exec taskset -c 2-9 "${RUN_BIN[@]}" "$sub" "${extra_args[@]}" "$@"
fi
exec taskset -c 2-9 "${RUN_BIN[@]}" "${extra_args[@]}" "$@"
