#!/usr/bin/env bash
# RustingStrata on NemoChonk Q3 (M1 Max / Borealis). Pins to the 8 performance cores (CPU2-9; CPU0-1 are E-cores),
# keeps all routed experts resident on the unified GPU heap, and enables NemoChonk's grouped Vulkan decode path.
# Usage: ./run-nemochonk-q3.sh bench --model "$MODEL" --gpu --backend vulkan --ctx 2048 --pp 64 --tg 16
set -euo pipefail
ROOT="~/Projects/rusting-strata"
MODEL="${NEMO_MODEL:-~/Projects/nemochonk-aurora/runtime/NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf}"
export STRATA_PRELOAD=0
export STRATA_NEMO_FAST=1
export STRATA_VK_MM=1
export STRATA_VK_COOP_A8=1
# 54 GB explicit weight budget (all 14,336 expert pairs + dense weights fit the 52.85 GiB Borealis heap).
if [ -z "${STRATA_DS_GPU_EXPERTS:-}" ]; then export STRATA_DS_GPU_EXPERTS=54; fi
# Inject the default model unless the caller passed one.
has_model=0
for a in "$@"; do case "$a" in --model|--model=*) has_model=1;; esac; done
if [ "$#" -ge 1 ] && [ "${1#-}" = "$1" ] && [ "$has_model" -eq 0 ]; then
    sub="$1"; shift
    exec taskset -c 2-9 "$ROOT/target/release/rustingstrata" "$sub" --model "$MODEL" "$@"
fi
exec taskset -c 2-9 "$ROOT/target/release/rustingstrata" "$@"
