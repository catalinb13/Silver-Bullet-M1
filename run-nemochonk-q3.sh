#!/usr/bin/env bash
# Silver Bullet - M1: RustingStrata on NemoChonk Q3 (M1 Max / Aurora Linux / Borealis AGX).
# Pins to the 8 performance cores (CPU2-9 unless NEMO_CPUS is set; CPU0-1 are E-cores), keeps routed experts resident
# within the weight budget, and enables NemoChonk's grouped Vulkan decode path.
# Usage: ./run-nemochonk-q3.sh bench --model "$MODEL" --gpu --backend vulkan --ctx 2048 --pp 64 --tg 16
# Models live under ${STRATA_MODELS_DIR:-$XDG_DATA_HOME/rusting_strata/models}/nemochonk (see fetch-models.sh);
# override with NEMO_MODEL / NEMO_DRAFT_MODEL.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "$0")" && pwd)"
BIN="${NEMO_BIN:-$ROOT/target/release/rustingstrata}"
MODELS_DIR="${STRATA_MODELS_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/rusting_strata/models}/nemochonk"
MODEL="${NEMO_MODEL:-$MODELS_DIR/NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf}"
export STRATA_PRELOAD=0
export STRATA_NEMO_FAST=1
export STRATA_VK_MM=1
export STRATA_VK_COOP_A8=1
# Serving startup should not wait on a GitHub update check; set STRATA_NO_UPDATE_CHECK=0 to opt in.
export STRATA_NO_UPDATE_CHECK="${STRATA_NO_UPDATE_CHECK:-1}"
# Full expert-coverage default on NemoChonk Q3 (swept with DFlash2 + adaptive suffix):
# preload fills the device weight budget with resident MoE layers (26 of 28, ~40.4 GiB
# on a 62 GiB M1 Max) and a 4096 MiB read-only zero-copy mapping covers the remaining
# two cold MoE layers. That gives 28/28 layer coverage with 0 staged layers: target
# verify drops from ~32.5 to ~25.5 ms/round on prose (~41 -> ~50 tok/s), and repeat/code
# prompts reach ~88-89 tok/s. Mapped layers stay file-backed/reclaimable, and the
# preload gate backs off automatically under memory pressure. The hot-expert cache
# stays off (HOT_MB=0; HOT_MB=3072 measured slower with speculative verify).
# Overrides: STRATA_NEMO_PRELOAD_LAYERS=23 STRATA_NEMO_ZERO_COPY_MB=0 restores the old
# partial-residency default (23 resident + 5 staged, ~5.8 GiB lower resident footprint);
# STRATA_NEMO_PRELOAD_LAYERS=0 disables expert preloading.
export STRATA_NEMO_PRELOAD_LAYERS="${STRATA_NEMO_PRELOAD_LAYERS:-28}"
export STRATA_NEMO_ZERO_COPY_MB="${STRATA_NEMO_ZERO_COPY_MB:-4096}"
export STRATA_NEMO_HOT_MB="${STRATA_NEMO_HOT_MB:-0}"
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
# Tuned verified DFlash2 + adaptive suffix setup: Q4_0 draft + non-causal attention + block 8
# (controller grows depth after a full-accept streak) + 131,072-row draft head + 4096-token KV
# window + mask-RMS repair + adaptive plain fallback, plus context suffix drafting whose depth is
# chosen by the Dinkelbach controller/probe (max 15, direct GPU MoE verify for rows 5..16).
#   Greedy code/list repeat prompts: wide suffix raises throughput ~15-20% over suffix cap 3;
#   ordinary prompts neutral/within noise; false suffix matches are truncated by the probe/controller.
# Overrides:
#   STRATA_DFLASH=0 disables the DFlash2 drafter (and the default suffix attachment).
#   --spec-type none, STRATA_NEMO_SUFFIX=0, or --spec-draft-n-max N override suffix drafting
#   (STRATA_NEMO_SUFFIX_MAX=N sets the auto-attached cap; default 15).
#   STRATA_DFLASH_CONTROLLER=0 disables adaptive depth and suffix truncation (fixed width/block).
#   STRATA_DFLASH_Q6=1 (or Q5=1) for higher-precision draft weights, or STRATA_DFLASH_Q4=0 for raw Q8_0.
#   STRATA_DFLASH_Q_MODE=softmax STRATA_DFLASH_Q_SCALE=1.5 for the opt-in sampled proposal calibration.
#   STRATA_VK_PRIORITY=medium|low to override the auto-enabled high priority (requires cap_sys_nice+ep).
if [[ ${1:-} == generate || ${1:-} == serve ]]; then
    export STRATA_NEMO_FUSE_VERIFY="${STRATA_NEMO_FUSE_VERIFY:-1}"
    # A .safetensors DFlash2 checkpoint is converted natively on first use. Keep Q8_0 as the
    # on-disk conversion (the in-memory Q4/Q5/Q6 repack is controlled by STRATA_DFLASH_Q4/Q5/Q6).
    export STRATA_DFLASH_Q8="${STRATA_DFLASH_Q8:-1}"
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
    export STRATA_DFLASH_BLOCK="${STRATA_DFLASH_BLOCK:-8}"
    export STRATA_DFLASH_HEAD_ROWS="${STRATA_DFLASH_HEAD_ROWS:-131072}"
    export STRATA_DFLASH_HISTORY="${STRATA_DFLASH_HISTORY:-4096}"
    export STRATA_DFLASH_Q_MODE="${STRATA_DFLASH_Q_MODE:-minp}"
    export STRATA_DFLASH_Q_SCALE="${STRATA_DFLASH_Q_SCALE:-1.0}"
    # Adaptive speculative depth (Dinkelbach controller + suffix depth pricing) is on by default for
    # NemoChonk Q3. Wide verify blocks (rows 5..16) use the direct GPU MoE path, which is faster
    # than grouped verify on this model.
    export STRATA_DFLASH_CONTROLLER="${STRATA_DFLASH_CONTROLLER:-1}"
    export STRATA_NEMO_DIRECT_WIDE="${STRATA_NEMO_DIRECT_WIDE:-1}"
    export STRATA_NEMO_SUFFIX_MAX="${STRATA_NEMO_SUFFIX_MAX:-15}"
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
# In generate/serve mode, auto-attach DFlash2 unless the caller passed a draft/MTP model
# or set STRATA_DFLASH=0; also auto-attach adaptive suffix (cap 15) when no --spec-type was given.
DRAFT_MODEL="${NEMO_DRAFT_MODEL:-$MODELS_DIR/dflash2-nemochonk}"
extra_args=()
has_draft=0
has_mtp=0
has_spec=0
has_spec_max=0
for a in "$@"; do
    case "$a" in
        --draft-model|--draft-model=*) has_draft=1;;
        --mtp|--mtp=*|--mtp-model|--mtp-model=*) has_mtp=1;;
        --spec-type|--spec-type=*) has_spec=1;;
        --spec-draft-n-max|--spec-draft-n-max=*) has_spec_max=1;;
    esac
done
if [[ ${1:-} == generate || ${1:-} == serve ]] && [[ ${STRATA_DFLASH:-1} != 0 ]]; then
    if (( ! has_draft && ! has_mtp )); then
        if [[ ! -e "$DRAFT_MODEL" ]]; then
            echo "run-nemochonk-q3.sh: draft model not found: $DRAFT_MODEL (set STRATA_DFLASH=0 to run without DFlash2)" >&2
            exit 2
        fi
        if [[ ! -r "$DRAFT_MODEL" ]]; then
            echo "run-nemochonk-q3.sh: draft model not readable: $DRAFT_MODEL (set STRATA_DFLASH=0 to run without DFlash2)" >&2
            exit 2
        fi
        extra_args+=(--draft-model "$DRAFT_MODEL")
        has_draft=1
    fi
    if (( has_draft )) && [[ ${STRATA_NEMO_SUFFIX:-1} != 0 ]] && (( ! has_spec )); then
        extra_args+=(--spec-type suffix)
        if (( ! has_spec_max )); then
            extra_args+=(--spec-draft-n-max "${STRATA_NEMO_SUFFIX_MAX:-15}")
        fi
    fi
fi
# Inject the default model unless the caller passed one.
has_model=0
for a in "$@"; do case "$a" in --model|--model=*) has_model=1;; esac; done
# Pin to the performance cores on M1 Max Aurora Linux when taskset and that CPU range exist.
CPUS="${NEMO_CPUS:-2-9}"
PIN=()
if [[ -n "$CPUS" ]] && command -v taskset >/dev/null 2>&1 && taskset -c "$CPUS" true 2>/dev/null; then
    PIN=(taskset -c "$CPUS")
fi
if [ "$#" -ge 1 ] && [ "${1#-}" = "$1" ]; then
    sub="$1"; shift
    if (( ! has_model )); then extra_args+=(--model "$MODEL"); fi
    exec "${PIN[@]}" "${RUN_BIN[@]}" "$sub" "${extra_args[@]}" "$@"
fi
exec "${PIN[@]}" "${RUN_BIN[@]}" "${extra_args[@]}" "$@"
