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
# m1-verify caps preload at 25 layers. Mapping remaining experts depends
# on live admission. Set STRATA_NEMO_ZERO_COPY_MB=0 for reclaimable staging.
# Engine defaults on Apple Borealis AGX (v1.8.12): lossless MXFP4 2-bit E8M0 packing
# (STRATA_VK_MXFP4_E2=0 disables), EXCLUSIVE buffers (STRATA_VK_TQ=1 re-enables transfer queue),
# nt==1 split-KV GQA-16 attention (STRATA_VK_NEMO_ATTEND_SPLIT=0 disables), lock-free min_p pack
# (STRATA_VK_OLD_MINP=1 disables), and GuidedForced literal drafting (STRATA_NEMO_GUIDED_FORCED=0 disables).
export STRATA_NEMO_PRELOAD_LAYERS="${STRATA_NEMO_PRELOAD_LAYERS:-25}"
export STRATA_NEMO_ADAPTIVE_MAP="${STRATA_NEMO_ADAPTIVE_MAP:-1}"
export STRATA_NEMO_ZERO_COPY_MB="${STRATA_NEMO_ZERO_COPY_MB:-15360}"
export STRATA_NEMO_HOT_MB="${STRATA_NEMO_HOT_MB:-0}"
# The one-time preload decompression can briefly raise PSI or swap a page out;
# keep all MoE layers resident instead of stranding layers on CPU/staging.
export STRATA_NEMO_SWAP_DELTA_MAX_MB="${STRATA_NEMO_SWAP_DELTA_MAX_MB:-1024}"
export STRATA_NEMO_PRESSURE_SOME_MAX="${STRATA_NEMO_PRESSURE_SOME_MAX:-25}"
export STRATA_NEMO_PRESSURE_FULL_MAX="${STRATA_NEMO_PRESSURE_FULL_MAX:-25}"
# Keep CAP_SYS_NICE independent of rebuilt target binaries: prefer the
# one-time-installed capability wrapper, then fall back to a capped BIN.
# Default to low GPU global priority so desktop compositing and mouse input stay
# responsive on unified-memory systems (measured identical throughput to high on
# M1 Max: 44.4 vs 44.2 tok/s). Set STRATA_VK_PRIORITY=high explicitly to opt in.
CAP_WRAPPER="${NEMO_CAP_WRAPPER:-$HOME/.local/bin/rustingstrata-cap}"
RUN_BIN=("$BIN")
if [[ -x "$CAP_WRAPPER" ]] && command -v getcap >/dev/null 2>&1 \
    && getcap "$CAP_WRAPPER" 2>/dev/null | grep -q cap_sys_nice; then
    RUN_BIN=("$CAP_WRAPPER" "$BIN")
    if [[ -z ${STRATA_VK_PRIORITY+x} ]]; then
        export STRATA_VK_PRIORITY=low
    fi
elif [[ -z ${STRATA_VK_PRIORITY+x} ]] && command -v getcap >/dev/null 2>&1 \
    && getcap "$BIN" 2>/dev/null | grep -q cap_sys_nice; then
    export STRATA_VK_PRIORITY=low
elif [[ -z ${STRATA_VK_PRIORITY+x} ]]; then
    export STRATA_VK_PRIORITY=low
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
    export STRATA_DS_GPU_FRACTION="${STRATA_DS_GPU_FRACTION:-0.82}"
fi
# Default sampling comes from the GGUF (temp=1, top_p=1, min_p=0.005); pass --temp 0 for greedy.
# Fixed-width DFlash2 verifies the anchor plus one draft. Explicit suffix
# options still enable suffix drafting. The launcher selects legacy behavior
# for profiles such as m1-prose.
suffix_default=1
if [[ ${NEMO_VERIFY_TUNING:-1} == 1 ]]; then
    suffix_default=0
    if [[ -n ${STRATA_NEMO_SUFFIX_MAX:-} ]]; then suffix_default=1; fi
fi
#   STRATA_DFLASH_Q6=1 (or Q5=1) for higher-precision draft weights, or STRATA_DFLASH_Q4=0 for raw Q8_0.
#   STRATA_DFLASH_Q_MODE=softmax STRATA_DFLASH_Q_SCALE=1.5 for the opt-in sampled proposal calibration.
#   STRATA_VK_PRIORITY=medium|high to override the default low priority (high requires cap_sys_nice+ep).
if [[ ${1:-} == generate || ${1:-} == serve ]]; then
    if [[ ${NEMO_VERIFY_TUNING:-1} == 1 ]]; then
        export STRATA_DFLASH_BLOCK="${STRATA_DFLASH_BLOCK:-2}"
        export STRATA_DFLASH_CONTROLLER="${STRATA_DFLASH_CONTROLLER:-0}"
        export STRATA_DFLASH_ADAPT="${STRATA_DFLASH_ADAPT:-0}"
        export STRATA_DFLASH_AUTO_VOCAB="${STRATA_DFLASH_AUTO_VOCAB:-1}"
        export STRATA_DFLASH_SCORER="${STRATA_DFLASH_SCORER-}"
        export STRATA_VK_NEMO_INDEX_CM="${STRATA_VK_NEMO_INDEX_CM:-1}"
    fi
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
    if [[ ${NEMO_PROSE_TUNING:-1} == 1 ]]; then
        export STRATA_DFLASH_SCORER="${STRATA_DFLASH_SCORER-$ROOT/tools/df_scorer.json}"
        export STRATA_NEMO_STAGE_MB="${STRATA_NEMO_STAGE_MB:-256}"
        export STRATA_NEMO_PREFETCH="${STRATA_NEMO_PREFETCH:-0}"
    fi
    export STRATA_DFLASH_BLOCK="${STRATA_DFLASH_BLOCK:-4}"
    export STRATA_DFLASH_HEAD_ROWS="${STRATA_DFLASH_HEAD_ROWS:-131072}"
    export STRATA_DFLASH_HISTORY="${STRATA_DFLASH_HISTORY:-4096}"
    export STRATA_DFLASH_Q_MODE="${STRATA_DFLASH_Q_MODE:-minp}"
    export STRATA_DFLASH_Q_SCALE="${STRATA_DFLASH_Q_SCALE:-1.0}"
    export STRATA_DFLASH_LOOKUP="${STRATA_DFLASH_LOOKUP:-1}"
    export STRATA_NEMO_COUPLED="${STRATA_NEMO_COUPLED:-1}"
    export STRATA_DFLASH_CONTROLLER="${STRATA_DFLASH_CONTROLLER:-1}"
    export STRATA_NEMO_DIRECT_WIDE="${STRATA_NEMO_DIRECT_WIDE:-1}"
    export STRATA_NEMO_SUFFIX_MAX="${STRATA_NEMO_SUFFIX_MAX:-15}"
    if [[ ${1:-} == serve ]]; then
        export STRATA_DFLASH_ADAPT="${STRATA_DFLASH_ADAPT:-1}"
        export STRATA_NEMO_READ_LINES="${STRATA_NEMO_READ_LINES:-256}"
        # Keep desktop headroom free during long-context serving so browser/terminal
        # spikes do not push swap >90% and trigger systemd-oomd against other apps.
        # Parked KV sessions spill losslessly to NVMe below PARK_HEADROOM_MB; keep
        # SAFETY_HEADROOM_MB and ADAPTIVE_MARGIN_MB balanced so 25p stays resident.
        export STRATA_NEMO_SAFETY_HEADROOM_MB="${STRATA_NEMO_SAFETY_HEADROOM_MB:-3072}"
        export STRATA_NEMO_ADAPTIVE_MARGIN_MB="${STRATA_NEMO_ADAPTIVE_MARGIN_MB:-512}"
        export STRATA_NEMO_PARK_HEADROOM_MB="${STRATA_NEMO_PARK_HEADROOM_MB:-6144}"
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
# or set STRATA_DFLASH=0. The regular fetch-models.sh installation remains usable.
DRAFT_MODEL="$MODELS_DIR/dflash2-nemochonk"
tlwu="$MODELS_DIR/dflash2-tlwu/model-dflash-q8_0.gguf"
if [[ ${NEMO_VERIFY_TUNING:-1} == 1 && -f $tlwu && -r $tlwu ]]; then
    DRAFT_MODEL="$tlwu"
fi
DRAFT_MODEL="${NEMO_DRAFT_MODEL:-$DRAFT_MODEL}"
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
        --spec-draft-n-max|--spec-draft-n-max=*) has_spec_max=1; suffix_default=1;;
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
    if (( has_draft )) && [[ ${STRATA_NEMO_SUFFIX:-$suffix_default} != 0 ]] && (( ! has_spec )); then
        extra_args+=(--spec-type suffix)
        if (( ! has_spec_max )); then
            extra_args+=(--spec-draft-n-max "${STRATA_NEMO_SUFFIX_MAX:-15}")
        fi
    fi
fi
# Inject the default model unless the caller passed one.
has_model=0
has_chunk=0
for a in "$@"; do
    case "$a" in
        --model|--model=*) has_model=1;;
        --chunk|--chunk=*) has_chunk=1;;
    esac
done
if [[ ${1:-} == serve && $has_model == 0 ]]; then
    [[ -n $ctx ]] || extra_args+=(--ctx 180000)
    (( has_chunk )) || extra_args+=(--chunk 2048)
fi
# Pin to the performance cores on M1 Max Aurora Linux when taskset and that CPU range exist.
CPUS="${NEMO_CPUS:-2-9}"
PIN=()
if [[ -n "$CPUS" ]] && command -v taskset >/dev/null 2>&1 && taskset -c "$CPUS" true 2>/dev/null; then
    PIN=(taskset -c "$CPUS")
fi
# A transient scope keeps the serving PID and its descendants together. Do
# not change global swappiness or apply memory policy to the launcher/log sink.
SCOPE=()
if [[ ${1:-} == serve ]]; then
    case "${NEMO_SWAP_POLICY:-auto}" in
        auto|required)
            if [[ -e /sys/fs/cgroup/cgroup.controllers ]] &&
               command -v systemd-run >/dev/null && systemctl --user show -p Version >/dev/null 2>&1; then
                SCOPE=(systemd-run --user --scope --quiet --collect --unit="nemo-engine-$$.scope"
                       -p MemorySwapMax=0 -p MemoryLow=8G -- bash -c '
                    if ! IFS= read -r line < /proc/self/cgroup ||
                       [[ $line != 0::/* ]] ||
                       ! IFS= read -r limit < "/sys/fs/cgroup${line#0::}/memory.swap.max" ||
                       [[ $limit != 0 ]]; then
                        echo "Could not verify zero engine swap limit" >&2
                        [[ ${NEMO_SWAP_POLICY:-auto} != required ]] || exit 1
                    fi
                    exec "$@"
                ' nemo-scope)
            elif [[ ${NEMO_SWAP_POLICY:-auto} == required ]]; then
                echo "Nemo swap protection requires cgroup v2 and a systemd user manager" >&2
                exit 1
            else
                echo "Nemo swap protection unavailable, inheriting session policy" >&2
            fi ;;
        inherit) ;;
        *) echo "NEMO_SWAP_POLICY must be auto, required or inherit" >&2; exit 2 ;;
    esac
fi
if [ "$#" -ge 1 ] && [ "${1#-}" = "$1" ]; then
    sub="$1"; shift
    if (( ! has_model )); then extra_args+=(--model "$MODEL"); fi
    exec "${SCOPE[@]}" "${PIN[@]}" "${RUN_BIN[@]}" "$sub" "${extra_args[@]}" "$@"
fi
exec "${PIN[@]}" "${RUN_BIN[@]}" "${extra_args[@]}" "$@"
