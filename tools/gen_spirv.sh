#!/bin/sh
# Compile every Vulkan kernel (src/vulkan/shaders/*.comp) to SPIR-V. Usage: tools/gen_spirv.sh [absolute out dir]
# (default src/vulkan/spv, which is committed; tests/backend.rs checks that it is up to date).
# Set GLSLC to override the compiler binary (verified with Vulkan SDK 1.4.370.0 / Shaderc v2026.5-rc1, SPIRV-Tools v2026.5).
set -e
glslc=${GLSLC:-glslc}
cd "$(dirname "$0")/../src/vulkan/shaders"
out=${1:-../spv}
mkdir -p "$out"
for f in *.comp; do "$glslc" --target-env=vulkan1.3 -O -o "$out/${f%.comp}.spv" "$f"; done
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
# Narrow expert cooperative GEMM (XM_TILE=32) and its 8-position variant (XM_TILE=8), f32 accumulators.
for spec in "mxfp4 39 136" "iq3s 21 110" "iq3xxs 18 98" "q6k 14 210" "q8 8 272"; do
    set -- $spec
    "$glslc" --target-env=vulkan1.3 -O -DFIXED_T=$2 -DFIXED_SBB=$3 -o "$out/gemm_f_a8s_$1.spv" gemm_f_a8s.comp
    "$glslc" --target-env=vulkan1.3 -O -DXM_TILE=8 -DFIXED_T=$2 -DFIXED_SBB=$3 -o "$out/gemm_f_a8s8_$1.spv" gemm_f_a8s.comp
done
"$glslc" --target-env=vulkan1.3 -O -DXM_TILE=8 -o "$out/gemm_f_a8s8.spv" gemm_f_a8s.comp
# Small per-invocation tiles (gemm_f_mm and its 32-position pp<=32 variant).
for spec in "mxfp4 39 136" "iq3s 21 110" "iq3xxs 18 98" "q6k 14 210" "q8 8 272" "q5k 13 176" "q4k 12 144" "f32 0 1024"; do
    set -- $spec
    "$glslc" --target-env=vulkan1.3 -O -DFIXED_T=$2 -DFIXED_SBB=$3 -o "$out/gemm_f_mm_$1.spv" gemm_f_mm.comp
done
for spec in "q6k 14 210" "q8 8 272"; do
    set -- $spec
    "$glslc" --target-env=vulkan1.3 -O -DFIXED_T=$2 -DFIXED_SBB=$3 -o "$out/gemm_f_mm32_$1.spv" gemm_f_mm32.comp
done
