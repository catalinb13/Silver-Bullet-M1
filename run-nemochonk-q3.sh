#!/usr/bin/env bash
# RustingStrata on NemoChonk Q3 (M1 Max / Borealis). Pins to the 8 performance cores (CPU2-9; CPU0-1 are E-cores),
# keeps the routed experts resident within the weight budget, and enables NemoChonk's grouped Vulkan decode path.
# Usage: ./run-nemochonk-q3.sh bench --model "$MODEL" --gpu --backend vulkan --ctx 2048 --pp 64 --tg 16
set -euo pipefail
ROOT="~/Projects/rusting-strata"
MODEL="${NEMO_MODEL:-~/Projects/nemochonk-aurora/runtime-nocow/NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf}"
export STRATA_PRELOAD=0
export STRATA_NEMO_FAST=1
export STRATA_VK_MM=1
export STRATA_VK_COOP_A8=1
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
    # When all 28 MoE layers fit in VRAM, a one-time swap-out or PSI spike from decompressing
    # the GGUF during preload must not abort and strand 20 layers on CPU/staging.
    export STRATA_NEMO_SWAP_DELTA_MAX_MB="${STRATA_NEMO_SWAP_DELTA_MAX_MB:-1024}"
    export STRATA_NEMO_PRESSURE_SOME_MAX="${STRATA_NEMO_PRESSURE_SOME_MAX:-25}"
    export STRATA_NEMO_PRESSURE_FULL_MAX="${STRATA_NEMO_PRESSURE_FULL_MAX:-25}"
else
    export STRATA_DS_GPU_FRACTION="${STRATA_DS_GPU_FRACTION:-0.78}"
fi
# Default sampling comes from the GGUF (temp=1, top_p=1, min_p=0.005); pass --temp 0 for greedy.
# DFlash verifies fewer rows per round at block 2, which also wins with sampled decoding.
if [[ ${1:-} == generate ]]; then
    export STRATA_NEMO_FUSE_VERIFY="${STRATA_NEMO_FUSE_VERIFY:-1}"
    # Requantize only the Q8 draft matrices. The engine checks presence, so
    # translate an explicit 0 to an absent variable for the original draft.
    if [[ ${STRATA_DFLASH_Q6:-1} == 0 ]]; then
        unset STRATA_DFLASH_Q6
    else
        export STRATA_DFLASH_Q6=1
    fi
    export STRATA_DFLASH_BLOCK="${STRATA_DFLASH_BLOCK:-2}"
    # The Q3 target's Q6_K mask row has signed zero scales. The draft-only
    # direction estimate repairs it for greedy and sampled proposals alike.
    # Set STRATA_DFLASH_MASK_RMS=0 to use the original embedding.
    export STRATA_DFLASH_MASK_RMS="${STRATA_DFLASH_MASK_RMS:-0.00003}"
fi
# Inject the default model unless the caller passed one.
has_model=0
for a in "$@"; do case "$a" in --model|--model=*) has_model=1;; esac; done
if [ "$#" -ge 1 ] && [ "${1#-}" = "$1" ] && [ "$has_model" -eq 0 ]; then
    sub="$1"; shift
    exec taskset -c 2-9 "$ROOT/target/release/rustingstrata" "$sub" --model "$MODEL" "$@"
fi
exec taskset -c 2-9 "$ROOT/target/release/rustingstrata" "$@"
