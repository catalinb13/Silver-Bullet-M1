#!/bin/sh
# Compile every Vulkan kernel (src/vulkan/shaders/*.comp) to SPIR-V. Usage: tools/gen_spirv.sh [absolute out dir]
# (default src/vulkan/spv, which is committed; tests/backend.rs checks that it is up to date).
# Set GLSLC to override the compiler binary (verified with Vulkan SDK 1.4.370.0 / Shaderc v2026.5-rc1, SPIRV-Tools v2026.5).
set -e
glslc=${GLSLC:-glslc}
cd "$(dirname "$0")/../src/vulkan/shaders"
out=${1:-../spv}
mkdir -p "$out"
"$glslc" --target-env=vulkan1.3 -O -DPAIRED=1 -o "$out/nemo_read_pair.spv" nemo_read_batch.comp
"$glslc" --target-env=vulkan1.3 -O -DPAIRED=1 -o "$out/nemo_write_read_pair.spv" nemo_write_read.comp
# Template-only shaders compiled below with explicit -D specializations (skip unspecialized defaults).
for f in *.comp; do
    case "${f%.comp}" in
        gemv_f_fast|gemv_f_soa|gemvn_pair_m2|gemvn_q4_f16_m2_sx|gemvn_q6k_f16_m2_sx|gemvn_q6k_m2_sx|\
        moe_gemm_small|moe_gemv_f_fast|moe_gemv_f_soa|moe_gemv_tiles_mxfp4|\
        moe_gemv_um_iq3s_h_soa|moe_gemv_um_iq3xxs_h_soa|moe_gemv_um_mxfp4_soa)
            continue ;;
    esac
    "$glslc" --target-env=vulkan1.3 -O -o "$out/${f%.comp}.spv" "$f"
done
"$glslc" --target-env=vulkan1.3 -O -DDRAFT=1 -o "$out/dflash_attn_rows.spv" nemo_attn_rows.comp
for f in rms_norm dflash2_conv dflash_attn swiglu dflash_fp8_qdq; do
    "$glslc" --target-env=vulkan1.3 -O -DOUT16=1 -o "$out/${f}_f16.spv" "$f.comp"
done
# The kernels that use `double` again without it (`-DNO_FP64`, see common.glsl), for devices without shaderFloat64.
for n in attn_merge ink_clip kv_store norm_gate qsa_pool quant_q8 quant_xq rms_norm rope_neox situ_q vit_rope; do
    "$glslc" --target-env=vulkan1.3 -O -DNO_FP64 -o "$out/${n}_nofp64.spv" "$n.comp"
done
# Compile-time fixed quant specializations (see fixed_gemm_kernel in src/vulkan/mod.rs).
# Dense cooperative GEMM: f16 accumulators for quantized types, f32 for F32.
for spec in "q6k 14 210" "q8 8 272" "q5k 13 176" "q4k 12 144"; do
    set -- $spec
    "$glslc" --target-env=vulkan1.3 -O -DF16ACC=1 -DFIXED_T=$2 -DFIXED_SBB=$3 -o "$out/gemm_f_a8_$1.spv" gemm_f_a8.comp
done
"$glslc" --target-env=vulkan1.3 -O -DFIXED_T=0 -DFIXED_SBB=1024 -o "$out/gemm_f_a8_f32.spv" gemm_f_a8.comp
"$glslc" --target-env=vulkan1.3 -O -DF16ACC=1 -DFIXED_T=30 -DFIXED_SBB=512 -o "$out/gemm_f_a8_bf16.spv" gemm_f_a8.comp
"$glslc" --target-env=vulkan1.3 -O -DF16ACC=1 -DFIXED_T=39 -DFIXED_SBB=136 -o "$out/gemm_f_a8_mxfp4.spv" gemm_f_a8.comp
"$glslc" --target-env=vulkan1.3 -O -DF16ACC=1 -DFIXED_T=21 -DFIXED_SBB=110 -o "$out/gemm_f_a8_iq3s.spv" gemm_f_a8.comp
"$glslc" --target-env=vulkan1.3 -O -DF16ACC=1 -DFIXED_T=18 -DFIXED_SBB=98 -o "$out/gemm_f_a8_iq3xxs.spv" gemm_f_a8.comp
# BN=64 dense cooperative GEMMs (2x row tiles for 1.5-wave / underfilled pp128 and short-row launches).
"$glslc" --target-env=vulkan1.3 -O -DF16ACC=1 -DFIXED_T=14 -DFIXED_SBB=210 -o "$out/gemm_f_a8_bn64_q6k.spv" gemm_f_a8_bn64.comp
"$glslc" --target-env=vulkan1.3 -O -DF16ACC=1 -DFIXED_T=8 -DFIXED_SBB=272 -o "$out/gemm_f_a8_bn64_q8.spv" gemm_f_a8_bn64.comp
"$glslc" --target-env=vulkan1.3 -O -DFIXED_T=0 -DFIXED_SBB=1024 -o "$out/gemm_f_a8_bn64_f32.spv" gemm_f_a8_bn64.comp
# XM=128, BN=64 dense cooperative GEMMs (halves Q6_K/Q8_0 dequant ALU per FLOP).
"$glslc" --target-env=vulkan1.3 -O -DF16ACC=1 -DFIXED_T=14 -DFIXED_SBB=210 -o "$out/gemm_f_a8_xm128_q6k.spv" gemm_f_a8_xm128.comp
"$glslc" --target-env=vulkan1.3 -O -DF16ACC=1 -DFIXED_T=8 -DFIXED_SBB=272 -o "$out/gemm_f_a8_xm128_q8.spv" gemm_f_a8_xm128.comp
"$glslc" --target-env=vulkan1.3 -O -DF16ACC=1 -DF16X=1 -DFIXED_T=14 -DFIXED_SBB=210 -o "$out/gemm_f_a8_xm128_q6k_f16x.spv" gemm_f_a8_xm128.comp
"$glslc" --target-env=vulkan1.3 -O -DF16ACC=1 -DF16X=1 -DFIXED_T=8 -DFIXED_SBB=272 -o "$out/gemm_f_a8_xm128_q8_f16x.spv" gemm_f_a8_xm128.comp
"$glslc" --target-env=vulkan1.3 -O -DXM_TILE=8 -DFIXED_T=0 -DFIXED_SBB=1024 -o "$out/gemm_f_a8s8_f32.spv" gemm_f_a8s.comp
# Narrow expert cooperative GEMM (XM_TILE=32) and its 8/16-position variants, f32 accumulators.
for spec in "mxfp4 39 136" "iq3s 21 110" "iq3xxs 18 98" "q6k 14 210" "q8 8 272"; do
    set -- $spec
    "$glslc" --target-env=vulkan1.3 -O -DFIXED_T=$2 -DFIXED_SBB=$3 -o "$out/gemm_f_a8s_$1.spv" gemm_f_a8s.comp
    "$glslc" --target-env=vulkan1.3 -O -DXM_TILE=8 -DFIXED_T=$2 -DFIXED_SBB=$3 -o "$out/gemm_f_a8s8_$1.spv" gemm_f_a8s.comp
    "$glslc" --target-env=vulkan1.3 -O -DXM_TILE=16 -DFIXED_T=$2 -DFIXED_SBB=$3 -o "$out/gemm_f_a8s16_$1.spv" gemm_f_a8s.comp
done
"$glslc" --target-env=vulkan1.3 -O -DXM_TILE=8 -o "$out/gemm_f_a8s8.spv" gemm_f_a8s.comp
"$glslc" --target-env=vulkan1.3 -O -DXM_TILE=16 -o "$out/gemm_f_a8s16.spv" gemm_f_a8s.comp
# Apple AGX / UMA float-activation GEMV specializations (no dotPacked4x8EXT, no quant_xq).
for spec in "q6k 14 64 4" "q5k 13 64 4" "q8 8 128 2" "bf16 30 256 1" "f32 0 128 1"; do
    set -- $spec
    "$glslc" --target-env=vulkan1.3 -O -DFAST_T=$2 -DFAST_WG=$3 -DFAST_ROWS=$4 -o "$out/gemv_f_$1.spv" gemv_f_fast.comp
done
"$glslc" --target-env=vulkan1.3 -O -DFAST_T=8 -DFAST_WG=128 -DFAST_ROWS=4 -o "$out/gemv_f_q8_big.spv" gemv_f_fast.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_T=39 -DFAST_WG=128 -DFAST_ROWS=4 -o "$out/moe_gemv_f_mxfp4_dn.spv" moe_gemv_f_fast.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_T=21 -DAOS_H=1 -DFAST_WG=128 -DFAST_ROWS=4 -o "$out/moe_gemv_f_iq3s.spv" moe_gemv_f_fast.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_T=18 -DAOS_H=1 -DFAST_WG=64 -DFAST_ROWS=4 -o "$out/moe_gemv_f_iq3xxs.spv" moe_gemv_f_fast.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_T=39 -DAOS_H=1 -DFAST_WG=256 -DLPR=4 -DS_COLS_V4=192 -o "$out/moe_gemv_f_mxfp4.spv" moe_gemv_f_fast.comp
for spec in "iq3s 21 64 2 1" "iq3xxs 18 64 2 1"; do
    set -- $spec
    "$glslc" --target-env=vulkan1.3 -O -DFAST_T=$2 -DFAST_WG=$3 -DFAST_ROWS=$4 -DMAX_M=$5 -o "$out/moe_gemm_u1_$1.spv" moe_gemm_small.comp
done
for spec in "iq3s 21 64 2 2" "iq3xxs 18 64 2 2"; do
    set -- $spec
    "$glslc" --target-env=vulkan1.3 -O -DFAST_T=$2 -DFAST_WG=$3 -DFAST_ROWS=$4 -DMAX_M=$5 -o "$out/moe_gemm_u2_$1.spv" moe_gemm_small.comp
done
# u=4 IQ3: one warp per workgroup over 4 rows (FAST_WG=32 FAST_ROWS=4) is 10-12% faster than two warps over
# two rows at nt=4 (768x4096, 40 experts: 0.99 -> 0.87 ms for IQ3_S, 1.03 -> 0.90 ms for IQ3_XXS).
for spec in "iq3s 21 32 4" "iq3xxs 18 32 4"; do
    set -- $spec
    "$glslc" --target-env=vulkan1.3 -O -DFAST_T=$2 -DFAST_WG=$3 -DFAST_ROWS=$4 -DMAX_M=4 -o "$out/moe_gemm_u4_$1.spv" moe_gemm_small.comp
done
# High-parallelism dense GEMM for short-row BF16 prefill projections (fills all 32 AGX cores).
"$glslc" --target-env=vulkan1.3 -O -DFAST_T=30 -DTILE_M=8 -DTILE_N=4 -o "$out/gemm_f_tiny_bf16.spv" gemm_f_tiny.comp
# Fast MXFP4 u=1 and u=2 pointer-list prefill MoE GEMVs (1.6-2.1x faster than gemm_f_a8s8_mxfp4).
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=32 -DFAST_ROWS=4 -DMAX_M=1 -o "$out/moe_gemv_u1_mxfp4.spv" moe_gemv_tiles_mxfp4.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=64 -DFAST_ROWS=4 -DMAX_M=1 -o "$out/moe_gemv_u1_mxfp4_dn.spv" moe_gemv_tiles_mxfp4.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=32 -DFAST_ROWS=4 -DMAX_M=2 -o "$out/moe_gemv_u2_mxfp4.spv" moe_gemv_tiles_mxfp4.comp
# Small per-invocation tiles (gemm_f_mm and its 32-position pp<=32 variant).
for spec in "mxfp4 39 136" "iq3s 21 110" "iq3xxs 18 98" "q6k 14 210" "q8 8 272" "q5k 13 176" "q4k 12 144" "f32 0 1024"; do
    set -- $spec
    "$glslc" --target-env=vulkan1.3 -O -DFIXED_T=$2 -DFIXED_SBB=$3 -o "$out/gemm_f_mm_$1.spv" gemm_f_mm.comp
done
for spec in "q6k 14 210" "q8 8 272"; do
    set -- $spec
    "$glslc" --target-env=vulkan1.3 -O -DFIXED_T=$2 -DFIXED_SBB=$3 -o "$out/gemm_f_mm32_$1.spv" gemm_f_mm32.comp
done
# Matrix-level SoA (in-place, zero extra bytes, 100% aligned loads) decode & prefill specializations.
for spec in "q6k 14 256 8" "q6k_dn 14 256 4" "q8 8 256 8" "q8_sm 8 128 16" "q8_xs 8 128 32"; do
    set -- $spec
    "$glslc" --target-env=vulkan1.3 -O -DFAST_T=$2 -DFAST_WG=$3 -DLPR=$4 -o "$out/gemv_f_${1}_soa.spv" gemv_f_soa.comp
done
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=256 -DLPR=4 -DPAIR10=1 -DS_COLS_V4=192 -o "$out/nemo_pair128.spv" moe_gemv_f_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=256 -DLPR=4 -DPAIR10=1 -DS_COLS_V4=1024 -o "$out/nemo_pair256.spv" moe_gemv_f_soa.comp
for spec in "mxfp4 39 64 8" "mxfp4_dn 39 256 8"; do
    set -- $spec
    "$glslc" --target-env=vulkan1.3 -O -DFAST_T=$2 -DFAST_WG=$3 -DLPR=$4 -o "$out/moe_gemv_f_${1}_soa.spv" moe_gemv_f_soa.comp
done
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=128 -DLPR=4 -DS_COLS_V4=192  -o "$out/moe_gemv_f_mxfp4_h_soa.spv"    moe_gemv_f_mxfp4_h_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=256 -DLPR=8 -DS_COLS_V4=1024 -o "$out/moe_gemv_f_mxfp4_dn_h_soa.spv" moe_gemv_f_mxfp4_h_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=256 -DLPR=2 -DS_COLS_V4=192  -o "$out/moe_gemv_f_iq3s_h_soa.spv"      moe_gemv_f_iq3s_h_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=256 -DLPR=4 -DS_COLS_V4=1024 -o "$out/moe_gemv_f_iq3s_dn_h_soa.spv"   moe_gemv_f_iq3s_h_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=256 -DLPR=2 -DS_COLS_V4=192  -o "$out/moe_gemv_f_iq3xxs_h_soa.spv"    moe_gemv_f_iq3xxs_h_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=256 -DLPR=4 -DS_COLS_V4=1024 -o "$out/moe_gemv_f_iq3xxs_dn_h_soa.spv" moe_gemv_f_iq3xxs_h_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=256 -DLPR=4 -DMAX_M=1 -DS_COLS_V4=1024 -o "$out/moe_gemv_u1_iq3s_h_soa.spv"   moe_gemv_um_iq3s_h_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=256 -DLPR=4 -DMAX_M=2 -DS_COLS_V4=1024 -o "$out/moe_gemv_u2_iq3s_h_soa.spv"   moe_gemv_um_iq3s_h_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=256 -DLPR=4 -DMAX_M=4 -DS_COLS_V4=1024 -o "$out/moe_gemv_u4_iq3s_h_soa.spv"   moe_gemv_um_iq3s_h_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=256 -DLPR=4 -DMAX_M=1 -DS_COLS_V4=1024 -o "$out/moe_gemv_u1_iq3xxs_h_soa.spv" moe_gemv_um_iq3xxs_h_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=256 -DLPR=4 -DMAX_M=2 -DS_COLS_V4=1024 -o "$out/moe_gemv_u2_iq3xxs_h_soa.spv" moe_gemv_um_iq3xxs_h_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=256 -DLPR=4 -DMAX_M=4 -DS_COLS_V4=1024 -o "$out/moe_gemv_u4_iq3xxs_h_soa.spv" moe_gemv_um_iq3xxs_h_soa.comp
for spec in "iq3s 21 64 4" "iq3xxs 18 64 4"; do
    set -- $spec
    "$glslc" --target-env=vulkan1.3 -O -DFAST_T=$2 -DFAST_WG=$3 -DFAST_ROWS=$4 -o "$out/moe_gemv_f_${1}_soa.spv" moe_gemv_f_soa.comp
done
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=256 -DLPR=4 -DMAX_M=1 -o "$out/moe_gemv_u1_mxfp4_soa.spv" moe_gemv_um_mxfp4_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=128 -DLPR=4 -DMAX_M=2 -o "$out/moe_gemv_u2_mxfp4_soa.spv" moe_gemv_um_mxfp4_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=256 -DLPR=4 -DMAX_M=2 -o "$out/moe_gemv_u2_mxfp4_dn_soa.spv" moe_gemv_um_mxfp4_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=64 -DLPR=4 -DMAX_M=4 -o "$out/moe_gemv_u4_mxfp4_soa.spv" moe_gemv_um_mxfp4_soa.comp
# GPU expert scheduler and descriptor-driven multi-use verify GEMVs (1-, 2- and 3/4-use lists).
# moe_gemv_sched.spv is the IQ3_S 1-use variant (defaults).
"$glslc" --target-env=vulkan1.3 -O -DFAST_T=21 -DFAST_WG=64 -DFAST_ROWS=2 -DMAX_M=2 -o "$out/moe_gemv_sched_iq3s_m2.spv" moe_gemv_sched.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_T=21 -DFAST_WG=64 -DFAST_ROWS=2 -DMAX_M=4 -o "$out/moe_gemv_sched_iq3s_m4.spv" moe_gemv_sched.comp
for m in 1 2 4; do
    "$glslc" --target-env=vulkan1.3 -O -DFAST_T=18 -DFAST_WG=64 -DFAST_ROWS=4 -DMAX_M=$m -o "$out/moe_gemv_sched_iq3xxs_m${m}.spv" moe_gemv_sched.comp
    "$glslc" --target-env=vulkan1.3 -O -DAOS_W=1 -DFAST_T=21 -DFAST_WG=64 -DFAST_ROWS=2 -DMAX_M=$m -o "$out/moe_gemv_sched_iq3s_aos_m${m}.spv" moe_gemv_sched.comp
    "$glslc" --target-env=vulkan1.3 -O -DAOS_W=1 -DFAST_T=18 -DFAST_WG=64 -DFAST_ROWS=2 -DMAX_M=$m -o "$out/moe_gemv_sched_iq3xxs_aos_m${m}.spv" moe_gemv_sched.comp
    "$glslc" --target-env=vulkan1.3 -O -DFAST_T=39 -DFAST_WG=64 -DLPR=4 -DMAX_M=$m -o "$out/moe_gemv_sched_mxfp4_m${m}.spv" moe_gemv_sched.comp
done
# Multi-use MXFP4 down keeps LPR=8 for direct parity but uses 64-thread workgroups for occupancy; the 1-use bucket keeps 256.
"$glslc" --target-env=vulkan1.3 -O -DFAST_T=39 -DFAST_WG=256 -DLPR=8 -DMAX_M=1 -o "$out/moe_gemv_sched_mxfp4_dn_m1.spv" moe_gemv_sched.comp
for m in 2 4; do
    "$glslc" --target-env=vulkan1.3 -O -DFAST_T=39 -DFAST_WG=128 -DLPR=8 -DMAX_M=$m -o "$out/moe_gemv_sched_mxfp4_dn_m${m}.spv" moe_gemv_sched.comp
done
"$glslc" --target-env=vulkan1.3 -O -DSOA_W=1 -DFAST_WG=64 -DFAST_ROWS=4 -DMAX_M=4 -o "$out/moe_gemv_u4_mxfp4_dn_soa.spv" moe_gemv_tiles_mxfp4.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=128 -DLPR=4 -o "$out/gemv_f_q5k_u4.spv" gemv_f_q5k_u4.comp
for spec in "iq3s 21 64 2" "iq3xxs 18 64 2"; do
    set -- $spec
    "$glslc" --target-env=vulkan1.3 -O -DSOA_W=1 -DFAST_T=$2 -DFAST_WG=$3 -DFAST_ROWS=$4 -DMAX_M=4 -o "$out/moe_gemm_u4_${1}_soa.spv" moe_gemm_small.comp
done
for spec in "q6k 14 210" "q8 8 272" "mxfp4 39 136" "iq3s 21 110" "iq3xxs 18 98"; do
    set -- $spec
    if [ "$1" = "mxfp4" ]; then
        "$glslc" --target-env=vulkan1.3 -O -DSOA_W=1 -DB_ROW=1 -DF16ACC=1 -DFIXED_T=$2 -DFIXED_SBB=$3 -o "$out/gemm_f_a8_${1}_soa.spv" gemm_f_a8.comp
    else
        "$glslc" --target-env=vulkan1.3 -O -DSOA_W=1 -DF16ACC=1 -DFIXED_T=$2 -DFIXED_SBB=$3 -o "$out/gemm_f_a8_${1}_soa.spv" gemm_f_a8.comp
    fi
done
for spec in "q6k 14 210" "q8 8 272"; do
    set -- $spec
    "$glslc" --target-env=vulkan1.3 -O -DSOA_W=1 -DF16ACC=1 -DFIXED_T=$2 -DFIXED_SBB=$3 -o "$out/gemm_f_a8_bn64_${1}_soa.spv" gemm_f_a8_bn64.comp
    "$glslc" --target-env=vulkan1.3 -O -DSOA_W=1 -DF16ACC=1 -DFIXED_T=$2 -DFIXED_SBB=$3 -o "$out/gemm_f_a8_xm128_${1}_soa.spv" gemm_f_a8_xm128.comp
    "$glslc" --target-env=vulkan1.3 -O -DSOA_W=1 -DF16ACC=1 -DF16X=1 -DFIXED_T=$2 -DFIXED_SBB=$3 -o "$out/gemm_f_a8_xm128_${1}_soa_f16x.spv" gemm_f_a8_xm128.comp
done
for spec in "mxfp4 39 136" "iq3s 21 110" "iq3xxs 18 98" "q8 8 272"; do
    set -- $spec
    if [ "$1" = "mxfp4" ] || [ "$1" = "iq3xxs" ]; then
        "$glslc" --target-env=vulkan1.3 -O -DSOA_W=1 -DB_ROW=1 -DFIXED_T=$2 -DFIXED_SBB=$3 -o "$out/gemm_f_a8s_${1}_soa.spv" gemm_f_a8s.comp
    else
        "$glslc" --target-env=vulkan1.3 -O -DSOA_W=1 -DFIXED_T=$2 -DFIXED_SBB=$3 -o "$out/gemm_f_a8s_${1}_soa.spv" gemm_f_a8s.comp
    fi
    "$glslc" --target-env=vulkan1.3 -O -DSOA_W=1 -DXM_TILE=8 -DFIXED_T=$2 -DFIXED_SBB=$3 -o "$out/gemm_f_a8s8_${1}_soa.spv" gemm_f_a8s.comp
    if [ "$1" = "mxfp4" ]; then
        "$glslc" --target-env=vulkan1.3 -O -DSOA_W=1 -DB_ROW=1 -DXM_TILE=16 -DFIXED_T=$2 -DFIXED_SBB=$3 -o "$out/gemm_f_a8s16_${1}_soa.spv" gemm_f_a8s.comp
    else
        "$glslc" --target-env=vulkan1.3 -O -DSOA_W=1 -DXM_TILE=16 -DFIXED_T=$2 -DFIXED_SBB=$3 -o "$out/gemm_f_a8s16_${1}_soa.spv" gemm_f_a8s.comp
    fi
done
# Multi-row zero-barrier uvec4 SoA GEMVs for small-batch verify (pp 2..16) and DFlash2 drafting.
for m in 2 4; do
    "$glslc" --target-env=vulkan1.3 -O -DFAST_T=14 -DFAST_WG=128 -DLPR=8 -DMAX_M=$m -o "$out/gemvn_q6k_m${m}_soa.spv" gemvn_f_soa.comp
    "$glslc" --target-env=vulkan1.3 -O -DFAST_T=8 -DFAST_WG=128 -DLPR=8 -DMAX_M=$m -o "$out/gemvn_q8_m${m}_soa.spv" gemvn_f_soa.comp
done
"$glslc" --target-env=vulkan1.3 -O -DFAST_T=14 -DFAST_WG=128 -DLPR=8 -o "$out/gemvn_q6k_pair_m2_soa.spv" gemvn_pair_m2.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_T=14 -DFAST_WG=128 -DLPR=4 -DUSE_SX=1 -o "$out/gemvn_q6k_pair_m2_l4_sx.spv" gemvn_pair_m2.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_T=14 -DFAST_WG=128 -DLPR=8 -DMAX_M=2 -DACT_LIM=1 -o "$out/gemvn_q6k_m2_lim_soa.spv" gemvn_f_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_T=8 -DFAST_WG=128 -DLPR=8 -DMAX_M=2 -DACT_LIM=1 -o "$out/gemvn_q8_m2_lim_soa.spv" gemvn_f_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_T=8 -DFAST_WG=128 -DLPR=8 -DMAX_M=2 -DADD_EPILOGUE=1 -o "$out/gemvn_q8_m2_add_soa.spv" gemvn_f_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_T=8 -DFAST_WG=256 -DLPR=16 -o "$out/gemvn_q8_pair_m2_soa.spv" gemvn_pair_m2.comp
"$glslc" --target-env=vulkan1.3 -O -o "$out/nemo_moe_lat_fused_m1.spv" nemo_moe_lat_fused_m1.comp
for m in 4 8; do
    "$glslc" --target-env=vulkan1.3 -O -DFAST_T=0 -DFAST_WG=128 -DLPR=8 -DMAX_M=$m -o "$out/gemvn_f32_m${m}.spv" gemvn_f_soa.comp
    "$glslc" --target-env=vulkan1.3 -O -DFAST_T=30 -DFAST_WG=128 -DLPR=8 -DMAX_M=$m -o "$out/gemvn_bf16_m${m}.spv" gemvn_f_soa.comp
    "$glslc" --target-env=vulkan1.3 -O -DFAST_WG=128 -DLPR=4 -DMAX_M=$m -o "$out/gemvn_q5k_m${m}.spv" gemvn_f_q5k_u4.comp
done
# Few-row Q8_0 m4 GEMVs: the default LPR=8 puts only rows*8 threads on the GPU, so a 768x3072 latent projection
# runs 48 WGs at 69 GB/s and a 256-row attn_k/v 16 WGs at 25 GB/s. LPR=32 (4 rows per workgroup) and LPR=16 with
# a 256-thread workgroup fill the waves for rows <= 768 and rows <= 2048.
"$glslc" --target-env=vulkan1.3 -O -DFAST_T=8 -DFAST_WG=128 -DLPR=32 -DMAX_M=2 -o "$out/gemvn_q8_l32_m2_soa.spv" gemvn_f_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_T=8 -DFAST_WG=128 -DLPR=32 -DMAX_M=4 -o "$out/gemvn_q8_l32_m4_soa.spv" gemvn_f_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_T=8 -DFAST_WG=256 -DLPR=16 -DMAX_M=4 -o "$out/gemvn_q8_l16_m4_soa.spv" gemvn_f_soa.comp
# Few-row F32/BF16 m4 GEMVs (routers, ssm_alpha/beta): one workgroup per row or two needs more lanes per
# row than the default LPR=8, which leaves a 512x3072 router at 32 WGs / 152 GB/s and a 24x3072 gate at 2 WGs.
"$glslc" --target-env=vulkan1.3 -O -DFAST_T=0 -DFAST_WG=128 -DLPR=16 -DMAX_M=4 -o "$out/gemvn_f32_l16_m4.spv" gemvn_f_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_T=0 -DFAST_WG=128 -DLPR=16 -DMAX_M=2 -o "$out/gemvn_f32_l16_m2.spv" gemvn_f_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_T=30 -DFAST_WG=128 -DLPR=32 -DMAX_M=4 -o "$out/gemvn_bf16_l32_m4.spv" gemvn_f_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_T=30 -DFAST_WG=128 -DLPR=32 -DMAX_M=2 -o "$out/gemvn_bf16_l32_m2.spv" gemvn_f_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_T=14 -DFAST_WG=256 -DLPR=8 -DMAX_M=2 -o "$out/gemvn_q6k_m2_w256_soa.spv" gemvn_f_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_T=14 -DFAST_WG=256 -DLPR=8 -DMAX_M=2 -DACT_LIM=1 -o "$out/gemvn_q6k_m2_lim_w256_soa.spv" gemvn_f_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=128 -DMAX_M=2 -o "$out/gemvn_bf16_pair_m2.spv" gemvn_bf16_pair.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=128 -DMAX_M=4 -o "$out/gemvn_bf16_pair_m4.spv" gemvn_bf16_pair.comp
# F16-activation multi-row GEMVs (1.5-2.1x faster on Q5_K/Q6_K/Q8_0 small-batch verify and DFlash2 drafting).
"$glslc" --target-env=vulkan1.3 -O -DF16_X=1 -DFAST_T=14 -DFAST_WG=128 -DLPR=8 -DMAX_M=4 -o "$out/gemvn_q6k_f16_m4_soa.spv" gemvn_f_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DF16_X=1 -DFAST_T=14 -DFAST_WG=128 -DLPR=8 -DMAX_M=2 -o "$out/gemvn_q6k_f16_m2_soa.spv" gemvn_f_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DF16_X=1 -DFAST_T=4 -DFAST_WG=128 -DLPR=8 -DMAX_M=2 -o "$out/gemvn_q4_f16_m2_soa.spv" gemvn_f_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=256 -DLPR=8 -DUSE_SX=1 -o "$out/gemvn_q4_f16_m2_l8_sx.spv" gemvn_q4_f16_m2_sx.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=256 -DLPR=8 -DUSE_SX=0 -o "$out/gemvn_q4_f16_m2_l8_ns.spv" gemvn_q4_f16_m2_sx.comp
"$glslc" --target-env=vulkan1.3 -O -DF16_X=1 -DFAST_T=5 -DFAST_WG=128 -DLPR=8 -DMAX_M=2 -o "$out/gemvn_q5_0_f16_m2_soa.spv" gemvn_f_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DF16_X=1 -DFAST_T=8 -DFAST_WG=128 -DLPR=8 -DMAX_M=2 -o "$out/gemvn_q8_f16_m2_soa.spv" gemvn_f_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DF16_X=1 -DFAST_WG=64 -DLPR=4 -DMAX_M=2 -o "$out/gemvn_q5k_f16_m2.spv" gemvn_f_q5k_u4.comp
"$glslc" --target-env=vulkan1.3 -O -o "$out/q5k_head_rows.spv" q5k_head_rows.comp
"$glslc" --target-env=vulkan1.3 -O -DF16_X=1 -DFAST_WG=64 -DLPR=4 -DMAX_M=4 -o "$out/gemvn_q5k_f16_m4.spv" gemvn_f_q5k_u4.comp
"$glslc" --target-env=vulkan1.3 -O -DF16_X=1 -DARGMAX=1 -DFAST_WG=64 -DLPR=4 -DMAX_M=4 -o "$out/gemvn_q5k_f16_m4_argmax.spv" gemvn_f_q5k_u4.comp
"$glslc" --target-env=vulkan1.3 -O -DARGMAX=1 -o "$out/gemvn_q5k_f16_sx_argmax.spv" gemvn_q5k_f16_sx.comp
# MAX_M=3 specialize the 3-row verify path (draft width 2 + anchor) without computing an unused 4th row.
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=256 -DLPR=2 -DMAX_M=3 -o "$out/gemvn_q5k_f16_sx_m3.spv" gemvn_q5k_f16_sx.comp
"$glslc" --target-env=vulkan1.3 -O -DARGMAX=1 -DFAST_WG=256 -DLPR=2 -DMAX_M=3 -o "$out/gemvn_q5k_f16_sx_argmax_m3.spv" gemvn_q5k_f16_sx.comp
# MAX_M=4 shared-x magic-bias FP16 kernels (32 KB smem devices such as Apple Silicon / Aurora).
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=256 -DLPR=2 -DMAX_M=4 -o "$out/gemvn_q5k_f16_sx_m4.spv" gemvn_q5k_f16_sx.comp
"$glslc" --target-env=vulkan1.3 -O -DARGMAX=1 -DFAST_WG=256 -DLPR=2 -DMAX_M=4 -o "$out/gemvn_q5k_f16_sx_argmax_m4.spv" gemvn_q5k_f16_sx.comp
"$glslc" --target-env=vulkan1.3 -O -DUSE_SX=1 -DUSE_SBP=0 -DFAST_WG=256 -DLPR=4 -DMAX_M=4 -o "$out/gemvn_q6k_f16_m4_l4_sx.spv" gemvn_q6k_f16_m2_sx.comp
"$glslc" --target-env=vulkan1.3 -O -DUSE_SX=1 -DUSE_SBP=0 -DFAST_WG=256 -DLPR=8 -DMAX_M=4 -o "$out/gemvn_q6k_f16_m4_l8_sx.spv" gemvn_q6k_f16_m2_sx.comp
"$glslc" --target-env=vulkan1.3 -O -DUSE_SX=1 -DUSE_SBP=0 -DFAST_WG=256 -DLPR=16 -DMAX_M=4 -o "$out/gemvn_q6k_f16_m4_l16_sx.spv" gemvn_q6k_f16_m2_sx.comp
"$glslc" --target-env=vulkan1.3 -O -DF16_KV=1 -o "$out/dflash_qknorm_rope_f16kv.spv" dflash_qknorm_rope.comp
"$glslc" --target-env=vulkan1.3 -O -DF16_KV=1 -o "$out/dflash_attn_sv_f16kv.spv" dflash_attn_sv.comp
# NemoChonk GDN scan with per-token state snapshots for speculative verify rollback.
"$glslc" --target-env=vulkan1.3 -O -DSNAP_STATE=1 -o "$out/nemo_gdp_scan_snap.spv" nemo_gdp_scan.comp
"$glslc" --target-env=vulkan1.3 -O -DVERIFY2=1 -DSNAP_STATE=1 -o "$out/nemo_gdp_verify2.spv" nemo_gdp_scan.comp
"$glslc" --target-env=vulkan1.3 -O -o "$out/nemo_gdp_scan_fused.spv" nemo_gdp_scan_fused.comp
# Cooperative-matrix Chunkwise WY GatedDeltaNet (C=8, M=24, 1.8-2.1x faster for nt >= 32).
"$glslc" --target-env=vulkan1.3 -O -o "$out/nemo_gdn_wy_prep.spv" nemo_gdn_wy_prep.comp
"$glslc" --target-env=vulkan1.3 -O -o "$out/nemo_gdn_wy_scan.spv" nemo_gdn_wy_scan.comp
"$glslc" --target-env=vulkan1.3 -O -o "$out/nemo_minp_max.spv" nemo_minp_max.comp
"$glslc" --target-env=vulkan1.3 -O -DFINAL=1 -o "$out/nemo_minp_max_final.spv" nemo_minp_max.comp
"$glslc" --target-env=vulkan1.3 -O -DROWCUT=1 -o "$out/nemo_minp_filter_ptr.spv" nemo_minp_filter.comp
# DFlash2 & verify2 high-throughput kernels (magic-bias FP16 Q6_K/Q5_K M2, split-key vec4 attn, MXFP4 u2 f16 dot).
"$glslc" --target-env=vulkan1.3 -O -DUSE_SX=1 -DUSE_SBP=0 -DFAST_WG=256 -DLPR=4  -DMAX_M=2 -o "$out/gemvn_q6k_f16_m2_l4_sx.spv" gemvn_q6k_f16_m2_sx.comp
"$glslc" --target-env=vulkan1.3 -O -DUSE_SX=1 -DUSE_SBP=0 -DFAST_WG=256 -DLPR=8  -DMAX_M=2 -o "$out/gemvn_q6k_f16_m2_l8_sx.spv" gemvn_q6k_f16_m2_sx.comp
"$glslc" --target-env=vulkan1.3 -O -DUSE_SX=1 -DUSE_SBP=0 -DFAST_WG=256 -DLPR=16 -DMAX_M=2 -o "$out/gemvn_q6k_f16_m2_l16_sx.spv" gemvn_q6k_f16_m2_sx.comp
"$glslc" --target-env=vulkan1.3 -O -DUSE_SX=0 -DUSE_SBP=1 -DFAST_WG=256 -DLPR=8  -DMAX_M=2 -o "$out/gemvn_q6k_f16_m2_ns.spv" gemvn_q6k_f16_m2_sx.comp
"$glslc" --target-env=vulkan1.3 -O -DUSE_SX=1 -DUSE_SBP=0 -DFAST_WG=256 -DLPR=4 -DMAX_M=3 -o "$out/gemvn_q6k_f16_m3_l4_sx.spv" gemvn_q6k_f16_m2_sx.comp
"$glslc" --target-env=vulkan1.3 -O -DUSE_SX=1 -DUSE_SBP=0 -DFAST_WG=256 -DLPR=8 -DMAX_M=3 -o "$out/gemvn_q6k_f16_m3_l8_sx.spv" gemvn_q6k_f16_m2_sx.comp
"$glslc" --target-env=vulkan1.3 -O -DUSE_SX=1 -DUSE_SBP=0 -DFAST_WG=256 -DLPR=16 -DMAX_M=3 -o "$out/gemvn_q6k_f16_m3_l16_sx.spv" gemvn_q6k_f16_m2_sx.comp
"$glslc" --target-env=vulkan1.3 -O -DUSE_SX=0 -DUSE_SBP=1 -DFAST_WG=256 -DLPR=8 -DMAX_M=3 -o "$out/gemvn_q6k_f16_m3_ns.spv" gemvn_q6k_f16_m2_sx.comp
"$glslc" --target-env=vulkan1.3 -O -DF16_X=1 -DFAST_T=14 -DFAST_WG=128 -DLPR=8 -DMAX_M=3 -o "$out/gemvn_q6k_f16_m3_soa.spv" gemvn_f_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DF16_X=1 -DFAST_T=5 -DFAST_WG=128 -DLPR=8 -DMAX_M=3 -o "$out/gemvn_q5_0_f16_m3_soa.spv" gemvn_f_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=256 -DLPR=16 -DMAX_M=3 -o "$out/gemvn_q8_m3_sx.spv" gemvn_q8_m2_sx.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=128 -DLPR=32 -DMAX_M=3 -o "$out/gemvn_q8_m3_sx_l32.spv" gemvn_q8_m2_sx.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_T=14 -DFAST_WG=128 -DLPR=8 -DMAX_M=3 -DACT_LIM=1 -o "$out/gemvn_q6k_m3_lim_soa.spv" gemvn_f_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_T=8 -DFAST_WG=128 -DLPR=8 -DMAX_M=3 -DACT_LIM=1 -o "$out/gemvn_q8_m3_lim_soa.spv" gemvn_f_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_T=8 -DFAST_WG=128 -DLPR=8 -DMAX_M=3 -DADD_EPILOGUE=1 -o "$out/gemvn_q8_m3_add_soa.spv" gemvn_f_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_T=0 -DFAST_WG=128 -DLPR=16 -DMAX_M=3 -o "$out/gemvn_f32_l16_m3.spv" gemvn_f_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_T=0 -DFAST_WG=128 -DLPR=8 -DMAX_M=3 -o "$out/gemvn_f32_m3.spv" gemvn_f_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_T=30 -DFAST_WG=128 -DLPR=32 -DMAX_M=3 -o "$out/gemvn_bf16_l32_m3.spv" gemvn_f_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_T=30 -DFAST_WG=128 -DLPR=8 -DMAX_M=3 -o "$out/gemvn_bf16_m3.spv" gemvn_f_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_T=14 -DFAST_WG=128 -DLPR=8 -DMAX_M=4 -DACT_LIM=1 -o "$out/gemvn_q6k_m4_lim_soa.spv" gemvn_f_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_T=8 -DFAST_WG=128 -DLPR=8 -DMAX_M=4 -DACT_LIM=1 -o "$out/gemvn_q8_m4_lim_soa.spv" gemvn_f_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_T=8 -DFAST_WG=128 -DLPR=8 -DMAX_M=4 -DADD_EPILOGUE=1 -o "$out/gemvn_q8_m4_add_soa.spv" gemvn_f_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=256 -DLPR=4 -DMAX_M=2 -o "$out/gemvn_q6k_m2_l4_sx.spv" gemvn_q6k_m2_sx.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=256 -DLPR=8 -DMAX_M=2 -o "$out/gemvn_q6k_m2_l8_sx.spv" gemvn_q6k_m2_sx.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=256 -DLPR=4 -DMAX_M=2 -DACT_LIM=1 -o "$out/gemvn_q6k_m2_lim_l4_sx.spv" gemvn_q6k_m2_sx.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=256 -DLPR=8 -DMAX_M=2 -DACT_LIM=1 -o "$out/gemvn_q6k_m2_lim_l8_sx.spv" gemvn_q6k_m2_sx.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=256 -DLPR=8 -DMAX_M=2 -DTILE_NB=12 -o "$out/gemvn_q6k_m2_t12_l8_sx.spv" gemvn_q6k_m2_sx.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=256 -DLPR=8 -DMAX_M=2 -DTILE_NB=16 -o "$out/gemvn_q6k_m2_t16_l8_sx.spv" gemvn_q6k_m2_sx.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=256 -DLPR=8 -DMAX_M=2 -DLOW_REG=1 -DS_V4_DEF=1024u -o "$out/gemvn_q6k_m2_dn_l8_sx.spv" gemvn_q6k_m2_sx.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=256 -DLPR=8 -DS_V4=1024 -o "$out/gemv_f_q6k_m0_dn_soa.spv" gemv_f_q6k_m0_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=256 -DLPR=8 -DS_V4=1024 -DTILE_NB=16 -o "$out/gemv_f_q6k_m0_t16_soa.spv" gemv_f_q6k_m0_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=256 -DLPR=16 -DMAX_M=2 -DACT_LIM=1 -o "$out/gemvn_q8_m2_lim_l16_sx.spv" gemvn_q8_m2_sx.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=256 -DLPR=4 -DMAX_M=2 -DS_COLS_V4=1024 -o "$out/moe_gemv_u2_mxfp4_dn_h_soa.spv" moe_gemv_u2_mxfp4_h_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=256 -DLPR=4 -DMAX_M=1 -DS_COLS_V4=192  -DUSE_SX=1 -o "$out/moe_gemv_sched_mxfp4_h_m1.spv"    moe_gemv_sched_mxfp4_h.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=256 -DLPR=4 -DMAX_M=2 -DS_COLS_V4=192  -DUSE_SX=1 -o "$out/moe_gemv_sched_mxfp4_h_m2.spv"    moe_gemv_sched_mxfp4_h.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=256 -DLPR=4 -DMAX_M=4 -DS_COLS_V4=192  -DUSE_SX=1 -o "$out/moe_gemv_sched_mxfp4_h_m4.spv"    moe_gemv_sched_mxfp4_h.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=128 -DLPR=4 -DMAX_M=1 -DS_COLS_V4=1024 -DUSE_SX=1 -o "$out/moe_gemv_sched_mxfp4_dn_h_m1.spv" moe_gemv_sched_mxfp4_h.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=256 -DLPR=8 -DMAX_M=2 -DS_COLS_V4=1024 -DUSE_SX=1 -o "$out/moe_gemv_sched_mxfp4_dn_h_m2.spv" moe_gemv_sched_mxfp4_h.comp
"$glslc" --target-env=vulkan1.3 -O -DFAST_WG=128 -DLPR=8 -DMAX_M=4 -DS_COLS_V4=1024 -DUSE_SX=0 -o "$out/moe_gemv_sched_mxfp4_dn_h_m4.spv" moe_gemv_sched_mxfp4_h.comp
# Lossless 2-bit E8M0 delta-packed MXFP4 SoA variants for NemoChonk ffn_up_exps (nb=24, saves 32 MiB/layer = 896 MiB).
"$glslc" --target-env=vulkan1.3 -O -DMXFP4_E2=1 -DFAST_WG=256 -DLPR=4 -DPAIR10=1 -DS_COLS_V4=192 -o "$out/nemo_pair128_e2.spv" moe_gemv_f_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DMXFP4_E2=1 -DFAST_T=39 -DFAST_WG=64 -DLPR=8 -o "$out/moe_gemv_f_mxfp4_soa_e2.spv" moe_gemv_f_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DMXFP4_E2=1 -DFAST_WG=128 -DLPR=4 -DS_COLS_V4=192 -o "$out/moe_gemv_f_mxfp4_h_soa_e2.spv" moe_gemv_f_mxfp4_h_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DMXFP4_E2=1 -DFAST_WG=256 -DLPR=4 -DMAX_M=1 -o "$out/moe_gemv_u1_mxfp4_soa_e2.spv" moe_gemv_um_mxfp4_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DMXFP4_E2=1 -DFAST_WG=128 -DLPR=4 -DMAX_M=2 -o "$out/moe_gemv_u2_mxfp4_soa_e2.spv" moe_gemv_um_mxfp4_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DMXFP4_E2=1 -DFAST_WG=128 -DLPR=4 -DMAX_M=2 -DS_COLS_V4=192 -o "$out/moe_gemv_u2_mxfp4_h_soa_e2.spv" moe_gemv_u2_mxfp4_h_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DMXFP4_E2=1 -DFAST_WG=64 -DLPR=4 -DMAX_M=4 -o "$out/moe_gemv_u4_mxfp4_soa_e2.spv" moe_gemv_um_mxfp4_soa.comp
for m in 1 2 4; do
    "$glslc" --target-env=vulkan1.3 -O -DMXFP4_E2=1 -DFAST_T=39 -DFAST_WG=64 -DLPR=4 -DMAX_M=$m -o "$out/moe_gemv_sched_mxfp4_m${m}_e2.spv" moe_gemv_sched.comp
    "$glslc" --target-env=vulkan1.3 -O -DMXFP4_E2=1 -DFAST_WG=256 -DLPR=4 -DMAX_M=$m -DS_COLS_V4=192 -DUSE_SX=1 -o "$out/moe_gemv_sched_mxfp4_h_m${m}_e2.spv" moe_gemv_sched_mxfp4_h.comp
done
"$glslc" --target-env=vulkan1.3 -O -DMXFP4_E2=1 -DSOA_W=1 -DB_ROW=1 -DF16ACC=1 -DFIXED_T=39 -DFIXED_SBB=136 -o "$out/gemm_f_a8_mxfp4_soa_e2.spv" gemm_f_a8.comp
"$glslc" --target-env=vulkan1.3 -O -DMXFP4_E2=1 -DSOA_W=1 -DB_ROW=1 -DFIXED_T=39 -DFIXED_SBB=136 -o "$out/gemm_f_a8s_mxfp4_soa_e2.spv" gemm_f_a8s.comp
"$glslc" --target-env=vulkan1.3 -O -DMXFP4_E2=1 -DSOA_W=1 -DXM_TILE=8 -DFIXED_T=39 -DFIXED_SBB=136 -o "$out/gemm_f_a8s8_mxfp4_soa_e2.spv" gemm_f_a8s.comp
"$glslc" --target-env=vulkan1.3 -O -DMXFP4_E2=1 -DSOA_W=1 -DB_ROW=1 -DXM_TILE=16 -DFIXED_T=39 -DFIXED_SBB=136 -o "$out/gemm_f_a8s16_mxfp4_soa_e2.spv" gemm_f_a8s.comp
"$glslc" --target-env=vulkan1.3 -O -o "$out/repack_soa_mxfp4_e2.spv" repack_soa_mxfp4_e2.comp
"$glslc" --target-env=vulkan1.3 -O -o "$out/mxfp4_e2_pack.spv" mxfp4_e2_pack.comp
# Lossless 3-bit E8M0 delta-packed MXFP4 SoA variants for NemoChonk ffn_down_exps (nb=128, saves 28.5 MiB/layer = 427.5 MiB / 15 layers).
"$glslc" --target-env=vulkan1.3 -O -o "$out/repack_soa_mxfp4_e3_dn.spv" repack_soa_mxfp4_e3_dn.comp
"$glslc" --target-env=vulkan1.3 -O -DMXFP4_E3_DN=1 -DFAST_WG=256 -DLPR=4 -DPAIR10=1 -DS_COLS_V4=1024 -o "$out/nemo_pair256_e3.spv" moe_gemv_f_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DMXFP4_E3_DN=1 -DFAST_T=39 -DFAST_WG=256 -DLPR=8 -o "$out/moe_gemv_f_mxfp4_dn_soa_e3.spv" moe_gemv_f_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DMXFP4_E3_DN=1 -DFAST_WG=256 -DLPR=8 -DS_COLS_V4=1024 -o "$out/moe_gemv_f_mxfp4_dn_h_soa_e3.spv" moe_gemv_f_mxfp4_h_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DMXFP4_E3_DN=1 -DFAST_WG=256 -DLPR=4 -DMAX_M=1 -o "$out/moe_gemv_u1_mxfp4_dn_soa_e3.spv" moe_gemv_um_mxfp4_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DMXFP4_E3_DN=1 -DFAST_WG=256 -DLPR=4 -DMAX_M=2 -o "$out/moe_gemv_u2_mxfp4_dn_soa_e3.spv" moe_gemv_um_mxfp4_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DMXFP4_E3_DN=1 -DFAST_WG=256 -DLPR=4 -DMAX_M=2 -DS_COLS_V4=1024 -o "$out/moe_gemv_u2_mxfp4_dn_h_soa_e3.spv" moe_gemv_u2_mxfp4_h_soa.comp
"$glslc" --target-env=vulkan1.3 -O -DMXFP4_E3_DN=1 -DSOA_W=1 -DFAST_WG=64 -DFAST_ROWS=4 -DMAX_M=4 -o "$out/moe_gemv_u4_mxfp4_dn_soa_e3.spv" moe_gemv_tiles_mxfp4.comp
"$glslc" --target-env=vulkan1.3 -O -DMXFP4_E3_DN=1 -DFAST_T=39 -DFAST_WG=256 -DLPR=8 -DMAX_M=1 -o "$out/moe_gemv_sched_mxfp4_dn_m1_e3.spv" moe_gemv_sched.comp
"$glslc" --target-env=vulkan1.3 -O -DMXFP4_E3_DN=1 -DFAST_T=39 -DFAST_WG=128 -DLPR=8 -DMAX_M=2 -o "$out/moe_gemv_sched_mxfp4_dn_m2_e3.spv" moe_gemv_sched.comp
"$glslc" --target-env=vulkan1.3 -O -DMXFP4_E3_DN=1 -DFAST_T=39 -DFAST_WG=128 -DLPR=8 -DMAX_M=4 -o "$out/moe_gemv_sched_mxfp4_dn_m4_e3.spv" moe_gemv_sched.comp
"$glslc" --target-env=vulkan1.3 -O -DMXFP4_E3_DN=1 -DFAST_WG=128 -DLPR=4 -DMAX_M=1 -DS_COLS_V4=1024 -DUSE_SX=1 -o "$out/moe_gemv_sched_mxfp4_dn_h_m1_e3.spv" moe_gemv_sched_mxfp4_h.comp
"$glslc" --target-env=vulkan1.3 -O -DMXFP4_E3_DN=1 -DFAST_WG=256 -DLPR=8 -DMAX_M=2 -DS_COLS_V4=1024 -DUSE_SX=1 -o "$out/moe_gemv_sched_mxfp4_dn_h_m2_e3.spv" moe_gemv_sched_mxfp4_h.comp
"$glslc" --target-env=vulkan1.3 -O -DMXFP4_E3_DN=1 -DFAST_WG=128 -DLPR=8 -DMAX_M=4 -DS_COLS_V4=1024 -DUSE_SX=0 -o "$out/moe_gemv_sched_mxfp4_dn_h_m4_e3.spv" moe_gemv_sched_mxfp4_h.comp
"$glslc" --target-env=vulkan1.3 -O -DMXFP4_E3_DN=1 -DSOA_W=1 -DB_ROW=1 -DF16ACC=1 -DFIXED_T=39 -DFIXED_SBB=136 -o "$out/gemm_f_a8_mxfp4_soa_e3.spv" gemm_f_a8.comp
"$glslc" --target-env=vulkan1.3 -O -DMXFP4_E3_DN=1 -DSOA_W=1 -DB_ROW=1 -DFIXED_T=39 -DFIXED_SBB=136 -o "$out/gemm_f_a8s_mxfp4_soa_e3.spv" gemm_f_a8s.comp
"$glslc" --target-env=vulkan1.3 -O -DMXFP4_E3_DN=1 -DSOA_W=1 -DXM_TILE=8 -DFIXED_T=39 -DFIXED_SBB=136 -o "$out/gemm_f_a8s8_mxfp4_soa_e3.spv" gemm_f_a8s.comp
"$glslc" --target-env=vulkan1.3 -O -DMXFP4_E3_DN=1 -DSOA_W=1 -DB_ROW=1 -DXM_TILE=16 -DFIXED_T=39 -DFIXED_SBB=136 -o "$out/gemm_f_a8s16_mxfp4_soa_e3.spv" gemm_f_a8s.comp
"$glslc" --target-env=vulkan1.3 -O -o "$out/nemo_index_sample_f16.spv" nemo_index_sample_f16.comp
"$glslc" --target-env=vulkan1.3 -O -o "$out/nemo_index_filter_f16.spv" nemo_index_filter_f16.comp
"$glslc" --target-env=vulkan1.3 -O -o "$out/nemo_index_select_cand.spv" nemo_index_select_cand.comp
