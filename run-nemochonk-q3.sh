#!/usr/bin/env bash
# RustingStrata on NemoChonk Q3 (M1 Max / Borealis). Pins to the 8 performance cores (CPU2-9; CPU0-1 are E-cores),
# keeps the routed experts resident within the weight budget, and enables NemoChonk's grouped Vulkan decode path.
# Usage: ./run-nemochonk-q3.sh bench --model "$MODEL" --gpu --backend vulkan --ctx 2048 --pp 64 --tg 16
set -euo pipefail
ROOT="~/Projects/rusting-strata"
MODEL="${NEMO_MODEL:-~/Projects/nemochonk-aurora/runtime/NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf}"
export STRATA_PRELOAD=0
export STRATA_NEMO_FAST=1
export STRATA_VK_MM=1
export STRATA_VK_COOP_A8=1
# 48 GB leaves one MoE layer (512 of 14,336 expert pairs) on the host and about 1.4 GiB more system RAM for Firefox
# and the desktop than 54 GB, which keeps all experts resident. Override with 54 for maximum decode speed, or 47/46
# for more browser headroom.
if [ -z "${STRATA_DS_GPU_EXPERTS:-}" ]; then export STRATA_DS_GPU_EXPERTS=48; fi
# Default sampling comes from the GGUF (temp=1, top_p=1, min_p=0.005); pass --temp 0 for greedy.
# DFlash verifies fewer rows per round at block 2, which also wins with sampled decoding.
if [[ ${1:-} == generate ]]; then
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
