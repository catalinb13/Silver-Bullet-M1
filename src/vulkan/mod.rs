//! Vulkan backend on a dynamically loaded libvulkan (`ash`). Every buffer has its own allocation and a device
//! address, so `Buf` addresses are real pointers that kernels take as push constants. Ops are recorded into an open
//! command buffer, which a host copy or `sync` submits and waits for. Outside batches every dispatch ends with a
//! compute barrier, every transfer ends with a full compute+transfer barrier, and transfers open with a full barrier
//! so a copy or fill cannot read or overwrite memory a prior dispatch touched. `STRATA_VK_FORCE_SYNC` (validation
//! only) flushes after every dispatch and transfer, bypassing batches, graphs and beside/copy overlap.

use crate::backend::{BATCHED, ATT_SPLITS, ATT_SPLITS_1, Backend, Buf, GpuTensor, HostSignal, MXFP4_E2_W, SignalWaiter, SAME_X, SOA_W, TILES1, TILES2, TILES4, TILES8, TILES16, TILES32, TILES64};
use crate::quant::GgmlType;
use anyhow::{Context, anyhow, ensure};
use ash::vk;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, MutexGuard};

pub mod preflight;
pub mod spv_smem;

/// Host-visible buffer that host copies go through, in chunks of this size.
const STAGING: usize = 64 << 20;
/// Staged copies are submitted once this many bytes are queued: a submit per expert matrix costs more than the copy.
const SUBMIT_BYTES: usize = 4 << 20;

/// SPIR-V of every kernel, from `tools/gen_spirv.sh`.
const SPV: &[(&str, &[u8])] = &[
    ("add", include_bytes!("spv/add.spv")),
    ("argmax_rows", include_bytes!("spv/argmax_rows.spv")),
    ("attn_decode", include_bytes!("spv/attn_decode.spv")),
    ("attn_decode_llama", include_bytes!("spv/attn_decode_llama.spv")),
    ("attn_merge", include_bytes!("spv/attn_merge.spv")),
    ("attn_prefill_64", include_bytes!("spv/attn_prefill_64.spv")),
    ("attn_prefill_dp", include_bytes!("spv/attn_prefill_dp.spv")),
    ("attn_prefill_llama", include_bytes!("spv/attn_prefill_llama.spv")),
    ("attn_prefill_tile", include_bytes!("spv/attn_prefill_tile.spv")),
    ("attn_prefill_128", include_bytes!("spv/attn_prefill_128.spv")),
    ("attn_prefill_256", include_bytes!("spv/attn_prefill_256.spv")),
    ("attn_prefill_gather", include_bytes!("spv/attn_prefill_gather.spv")),
    ("conv_silu", include_bytes!("spv/conv_silu.spv")),
    ("conv_seq", include_bytes!("spv/conv_seq.spv")),
    ("conv_state", include_bytes!("spv/conv_state.spv")),
    #[cfg(feature = "cvec")]
    ("cvec_apply", include_bytes!("spv/cvec_apply.spv")),
    ("deltanet", include_bytes!("spv/deltanet.spv")),
    ("dequant", include_bytes!("spv/dequant.spv")),
    ("dflash2_conv", include_bytes!("spv/dflash2_conv.spv")),
    ("dflash2_conv_add", include_bytes!("spv/dflash2_conv_add.spv")),
    ("dflash_qknorm_rope", include_bytes!("spv/dflash_qknorm_rope.spv")),
    ("dflash_qknorm_rope_f16kv", include_bytes!("spv/dflash_qknorm_rope_f16kv.spv")),
    ("dflash_attn", include_bytes!("spv/dflash_attn.spv")),
    ("dflash_fp8_qdq", include_bytes!("spv/dflash_fp8_qdq.spv")),
    ("rms_norm_f16", include_bytes!("spv/rms_norm_f16.spv")),
    ("dflash2_conv_f16", include_bytes!("spv/dflash2_conv_f16.spv")),
    ("dflash_attn_f16", include_bytes!("spv/dflash_attn_f16.spv")),
    ("swiglu_f16", include_bytes!("spv/swiglu_f16.spv")),
    ("dflash_fp8_qdq_f16", include_bytes!("spv/dflash_fp8_qdq_f16.spv")),
    ("gemm_f", include_bytes!("spv/gemm_f.spv")),
    ("gemm_f_a8", include_bytes!("spv/gemm_f_a8.spv")),
    ("gemm_f_dp", include_bytes!("spv/gemm_f_dp.spv")),
    ("gemm_fs", include_bytes!("spv/gemm_fs.spv")),
    ("gemmi", include_bytes!("spv/gemmi.spv")),
    ("gemmi_16", include_bytes!("spv/gemmi_16.spv")),
    ("gemmi_dp", include_bytes!("spv/gemmi_dp.spv")),
    ("gemmi_mm", include_bytes!("spv/gemmi_mm.spv")),
    ("gemm_f_mm", include_bytes!("spv/gemm_f_mm.spv")),
    ("gemm_f_mm32", include_bytes!("spv/gemm_f_mm32.spv")),
    ("gemm_f_a8_q6k", include_bytes!("spv/gemm_f_a8_q6k.spv")),
    ("gemm_f_a8_q8", include_bytes!("spv/gemm_f_a8_q8.spv")),
    ("gemm_f_a8_q5k", include_bytes!("spv/gemm_f_a8_q5k.spv")),
    ("gemm_f_a8_q4k", include_bytes!("spv/gemm_f_a8_q4k.spv")),
    ("gemm_f_a8_f32", include_bytes!("spv/gemm_f_a8_f32.spv")),
    ("gemm_f_a8s", include_bytes!("spv/gemm_f_a8s.spv")),
    ("gemm_f_a8s_mxfp4", include_bytes!("spv/gemm_f_a8s_mxfp4.spv")),
    ("gemm_f_a8s_iq3s", include_bytes!("spv/gemm_f_a8s_iq3s.spv")),
    ("gemm_f_a8s_iq3xxs", include_bytes!("spv/gemm_f_a8s_iq3xxs.spv")),
    ("gemm_f_a8s_q6k", include_bytes!("spv/gemm_f_a8s_q6k.spv")),
    ("gemm_f_a8s_q8", include_bytes!("spv/gemm_f_a8s_q8.spv")),
    ("gemm_f_a8s8", include_bytes!("spv/gemm_f_a8s8.spv")),
    ("gemm_f_a8s8_mxfp4", include_bytes!("spv/gemm_f_a8s8_mxfp4.spv")),
    ("gemm_f_a8s8_iq3s", include_bytes!("spv/gemm_f_a8s8_iq3s.spv")),
    ("gemm_f_a8s8_iq3xxs", include_bytes!("spv/gemm_f_a8s8_iq3xxs.spv")),
    ("gemm_f_a8s8_q6k", include_bytes!("spv/gemm_f_a8s8_q6k.spv")),
    ("gemm_f_a8s8_q8", include_bytes!("spv/gemm_f_a8s8_q8.spv")),
    ("gemm_f_a8s16", include_bytes!("spv/gemm_f_a8s16.spv")),
    ("gemm_f_a8s16_mxfp4", include_bytes!("spv/gemm_f_a8s16_mxfp4.spv")),
    ("gemm_f_a8s16_iq3s", include_bytes!("spv/gemm_f_a8s16_iq3s.spv")),
    ("gemm_f_a8s16_iq3xxs", include_bytes!("spv/gemm_f_a8s16_iq3xxs.spv")),
    ("gemm_f_a8s16_q6k", include_bytes!("spv/gemm_f_a8s16_q6k.spv")),
    ("gemm_f_a8s16_q8", include_bytes!("spv/gemm_f_a8s16_q8.spv")),
    ("gemv_f_q6k", include_bytes!("spv/gemv_f_q6k.spv")),
    ("gemv_f_q5k", include_bytes!("spv/gemv_f_q5k.spv")),
    ("gemv_f_q8", include_bytes!("spv/gemv_f_q8.spv")),
    ("gemv_f_bf16", include_bytes!("spv/gemv_f_bf16.spv")),
    ("gemv_f_f32", include_bytes!("spv/gemv_f_f32.spv")),
    ("gemm_f_a8_bf16", include_bytes!("spv/gemm_f_a8_bf16.spv")),
    ("gemm_f_a8_mxfp4", include_bytes!("spv/gemm_f_a8_mxfp4.spv")),
    ("gemm_f_a8_iq3s", include_bytes!("spv/gemm_f_a8_iq3s.spv")),
    ("gemm_f_a8_iq3xxs", include_bytes!("spv/gemm_f_a8_iq3xxs.spv")),
    ("gemm_f_a8_bn64_q6k", include_bytes!("spv/gemm_f_a8_bn64_q6k.spv")),
    ("gemm_f_a8_bn64_q8", include_bytes!("spv/gemm_f_a8_bn64_q8.spv")),
    ("gemm_f_a8_bn64_f32", include_bytes!("spv/gemm_f_a8_bn64_f32.spv")),
    ("gemm_f_a8_xm128_q6k", include_bytes!("spv/gemm_f_a8_xm128_q6k.spv")),
    ("gemm_f_a8_xm128_q8", include_bytes!("spv/gemm_f_a8_xm128_q8.spv")),
    ("gemm_f_a8_xm128_q6k_f16x", include_bytes!("spv/gemm_f_a8_xm128_q6k_f16x.spv")),
    ("gemm_f_a8_xm128_q8_f16x", include_bytes!("spv/gemm_f_a8_xm128_q8_f16x.spv")),
    ("gemm_f_a8s8_f32", include_bytes!("spv/gemm_f_a8s8_f32.spv")),
    ("gemm_f_tiny_bf16", include_bytes!("spv/gemm_f_tiny_bf16.spv")),
    ("moe_gemv_f_mxfp4", include_bytes!("spv/moe_gemv_f_mxfp4.spv")),
    ("moe_gemv_f_mxfp4_dn", include_bytes!("spv/moe_gemv_f_mxfp4_dn.spv")),
    ("moe_gemv_u1_mxfp4", include_bytes!("spv/moe_gemv_u1_mxfp4.spv")),
    ("moe_gemv_u1_mxfp4_dn", include_bytes!("spv/moe_gemv_u1_mxfp4_dn.spv")),
    ("moe_gemv_u2_mxfp4", include_bytes!("spv/moe_gemv_u2_mxfp4.spv")),
    ("gemv_f_q8_big", include_bytes!("spv/gemv_f_q8_big.spv")),
    ("moe_gemv_f_iq3s", include_bytes!("spv/moe_gemv_f_iq3s.spv")),
    ("moe_gemv_f_iq3xxs", include_bytes!("spv/moe_gemv_f_iq3xxs.spv")),
    ("moe_gemm_u1_iq3s", include_bytes!("spv/moe_gemm_u1_iq3s.spv")),
    ("moe_gemm_u1_iq3xxs", include_bytes!("spv/moe_gemm_u1_iq3xxs.spv")),
    ("moe_gemm_u2_iq3s", include_bytes!("spv/moe_gemm_u2_iq3s.spv")),
    ("moe_gemm_u2_iq3xxs", include_bytes!("spv/moe_gemm_u2_iq3xxs.spv")),
    ("moe_gemm_u4_iq3s", include_bytes!("spv/moe_gemm_u4_iq3s.spv")),
    ("moe_gemm_u4_iq3xxs", include_bytes!("spv/moe_gemm_u4_iq3xxs.spv")),
    ("repack_soa", include_bytes!("spv/repack_soa.spv")),
    ("gemv_f_q6k_soa", include_bytes!("spv/gemv_f_q6k_soa.spv")),
    ("gemv_f_q6k_m0_soa", include_bytes!("spv/gemv_f_q6k_m0_soa.spv")),
    ("gemv_f_q6k_m0_dn_soa", include_bytes!("spv/gemv_f_q6k_m0_dn_soa.spv")),
    ("gemv_f_q6k_m0_t16_soa", include_bytes!("spv/gemv_f_q6k_m0_t16_soa.spv")),
    ("gemv_f_q6k_dn_soa", include_bytes!("spv/gemv_f_q6k_dn_soa.spv")),
    ("gemv_f_q8_soa", include_bytes!("spv/gemv_f_q8_soa.spv")),
    ("gemv_f_q8_sm_soa", include_bytes!("spv/gemv_f_q8_sm_soa.spv")),
    ("gemv_f_q8_xs_soa", include_bytes!("spv/gemv_f_q8_xs_soa.spv")),
    ("moe_gemv_f_mxfp4_soa", include_bytes!("spv/moe_gemv_f_mxfp4_soa.spv")),
    ("moe_gemv_f_mxfp4_dn_soa", include_bytes!("spv/moe_gemv_f_mxfp4_dn_soa.spv")),
    ("moe_gemv_f_mxfp4_h_soa", include_bytes!("spv/moe_gemv_f_mxfp4_h_soa.spv")),
    ("moe_gemv_f_mxfp4_dn_h_soa", include_bytes!("spv/moe_gemv_f_mxfp4_dn_h_soa.spv")),
    ("moe_gemv_f_iq3s_soa", include_bytes!("spv/moe_gemv_f_iq3s_soa.spv")),
    ("moe_gemv_f_iq3s_h_soa", include_bytes!("spv/moe_gemv_f_iq3s_h_soa.spv")),
    ("moe_gemv_f_iq3s_dn_h_soa", include_bytes!("spv/moe_gemv_f_iq3s_dn_h_soa.spv")),
    ("moe_gemv_f_iq3xxs_soa", include_bytes!("spv/moe_gemv_f_iq3xxs_soa.spv")),
    ("moe_gemv_f_iq3xxs_h_soa", include_bytes!("spv/moe_gemv_f_iq3xxs_h_soa.spv")),
    ("moe_gemv_f_iq3xxs_dn_h_soa", include_bytes!("spv/moe_gemv_f_iq3xxs_dn_h_soa.spv")),
    ("moe_gemv_u1_iq3s_h_soa", include_bytes!("spv/moe_gemv_u1_iq3s_h_soa.spv")),
    ("moe_gemv_u2_iq3s_h_soa", include_bytes!("spv/moe_gemv_u2_iq3s_h_soa.spv")),
    ("moe_gemv_u4_iq3s_h_soa", include_bytes!("spv/moe_gemv_u4_iq3s_h_soa.spv")),
    ("moe_gemv_u1_iq3xxs_h_soa", include_bytes!("spv/moe_gemv_u1_iq3xxs_h_soa.spv")),
    ("moe_gemv_u2_iq3xxs_h_soa", include_bytes!("spv/moe_gemv_u2_iq3xxs_h_soa.spv")),
    ("moe_gemv_u4_iq3xxs_h_soa", include_bytes!("spv/moe_gemv_u4_iq3xxs_h_soa.spv")),
    ("moe_gemv_sched", include_bytes!("spv/moe_gemv_sched.spv")),
    ("moe_gemv_sched_iq3s_m2", include_bytes!("spv/moe_gemv_sched_iq3s_m2.spv")),
    ("moe_gemv_sched_iq3s_m4", include_bytes!("spv/moe_gemv_sched_iq3s_m4.spv")),
    ("moe_gemv_sched_iq3s_aos_m1", include_bytes!("spv/moe_gemv_sched_iq3s_aos_m1.spv")),
    ("moe_gemv_sched_iq3s_aos_m2", include_bytes!("spv/moe_gemv_sched_iq3s_aos_m2.spv")),
    ("moe_gemv_sched_iq3s_aos_m4", include_bytes!("spv/moe_gemv_sched_iq3s_aos_m4.spv")),
    ("moe_gemv_sched_iq3xxs_m1", include_bytes!("spv/moe_gemv_sched_iq3xxs_m1.spv")),
    ("moe_gemv_sched_iq3xxs_m2", include_bytes!("spv/moe_gemv_sched_iq3xxs_m2.spv")),
    ("moe_gemv_sched_iq3xxs_m4", include_bytes!("spv/moe_gemv_sched_iq3xxs_m4.spv")),
    ("moe_gemv_sched_iq3xxs_aos_m1", include_bytes!("spv/moe_gemv_sched_iq3xxs_aos_m1.spv")),
    ("moe_gemv_sched_iq3xxs_aos_m2", include_bytes!("spv/moe_gemv_sched_iq3xxs_aos_m2.spv")),
    ("moe_gemv_sched_iq3xxs_aos_m4", include_bytes!("spv/moe_gemv_sched_iq3xxs_aos_m4.spv")),
    ("moe_gemv_sched_mxfp4_m1", include_bytes!("spv/moe_gemv_sched_mxfp4_m1.spv")),
    ("moe_gemv_sched_mxfp4_m2", include_bytes!("spv/moe_gemv_sched_mxfp4_m2.spv")),
    ("moe_gemv_sched_mxfp4_m4", include_bytes!("spv/moe_gemv_sched_mxfp4_m4.spv")),
    ("moe_gemv_sched_mxfp4_dn_m1", include_bytes!("spv/moe_gemv_sched_mxfp4_dn_m1.spv")),
    ("moe_gemv_sched_mxfp4_dn_m2", include_bytes!("spv/moe_gemv_sched_mxfp4_dn_m2.spv")),
    ("moe_gemv_sched_mxfp4_dn_m4", include_bytes!("spv/moe_gemv_sched_mxfp4_dn_m4.spv")),
    ("moe_gemv_sched_mxfp4_h_m1", include_bytes!("spv/moe_gemv_sched_mxfp4_h_m1.spv")),
    ("moe_gemv_sched_mxfp4_h_m2", include_bytes!("spv/moe_gemv_sched_mxfp4_h_m2.spv")),
    ("moe_gemv_sched_mxfp4_h_m4", include_bytes!("spv/moe_gemv_sched_mxfp4_h_m4.spv")),
    ("moe_gemv_sched_mxfp4_dn_h_m1", include_bytes!("spv/moe_gemv_sched_mxfp4_dn_h_m1.spv")),
    ("moe_gemv_sched_mxfp4_dn_h_m2", include_bytes!("spv/moe_gemv_sched_mxfp4_dn_h_m2.spv")),
    ("moe_gemv_sched_mxfp4_dn_h_m4", include_bytes!("spv/moe_gemv_sched_mxfp4_dn_h_m4.spv")),
    ("moe_gemv_u1_mxfp4_soa", include_bytes!("spv/moe_gemv_u1_mxfp4_soa.spv")),
    ("moe_gemv_u2_mxfp4_soa", include_bytes!("spv/moe_gemv_u2_mxfp4_soa.spv")),
    ("moe_gemv_u2_mxfp4_h_soa", include_bytes!("spv/moe_gemv_u2_mxfp4_h_soa.spv")),
    ("moe_gemv_u2_mxfp4_dn_soa", include_bytes!("spv/moe_gemv_u2_mxfp4_dn_soa.spv")),
    ("moe_gemv_u2_mxfp4_dn_h_soa", include_bytes!("spv/moe_gemv_u2_mxfp4_dn_h_soa.spv")),
    ("moe_gemv_u4_mxfp4_soa", include_bytes!("spv/moe_gemv_u4_mxfp4_soa.spv")),
    ("moe_gemv_u4_mxfp4_dn_soa", include_bytes!("spv/moe_gemv_u4_mxfp4_dn_soa.spv")),
    ("gemv_f_q5k_u4", include_bytes!("spv/gemv_f_q5k_u4.spv")),
    ("gemv_f_q5k_sx", include_bytes!("spv/gemv_f_q5k_sx.spv")),
    ("gemvn_q6k_m2_soa", include_bytes!("spv/gemvn_q6k_m2_soa.spv")),
    ("gemvn_q6k_m4_soa", include_bytes!("spv/gemvn_q6k_m4_soa.spv")),
    ("gemvn_q8_m2_soa", include_bytes!("spv/gemvn_q8_m2_soa.spv")),
    ("gemvn_q8_m4_soa", include_bytes!("spv/gemvn_q8_m4_soa.spv")),
    ("gemvn_q8_l16_m4_soa", include_bytes!("spv/gemvn_q8_l16_m4_soa.spv")),
    ("gemvn_q8_l32_m2_soa", include_bytes!("spv/gemvn_q8_l32_m2_soa.spv")),
    ("gemvn_q8_l32_m4_soa", include_bytes!("spv/gemvn_q8_l32_m4_soa.spv")),
    ("gemvn_f32_m4", include_bytes!("spv/gemvn_f32_m4.spv")),
    ("gemvn_f32_m8", include_bytes!("spv/gemvn_f32_m8.spv")),
    ("gemvn_f32_l16_m4", include_bytes!("spv/gemvn_f32_l16_m4.spv")),
    ("gemvn_f32_l16_m2", include_bytes!("spv/gemvn_f32_l16_m2.spv")),
    ("gemvn_bf16_l32_m4", include_bytes!("spv/gemvn_bf16_l32_m4.spv")),
    ("gemvn_bf16_l32_m2", include_bytes!("spv/gemvn_bf16_l32_m2.spv")),
    ("gemvn_q6k_m2_w256_soa", include_bytes!("spv/gemvn_q6k_m2_w256_soa.spv")),
    ("gemvn_q6k_m2_lim_w256_soa", include_bytes!("spv/gemvn_q6k_m2_lim_w256_soa.spv")),
    ("gemvn_q6k_m2_l4_sx", include_bytes!("spv/gemvn_q6k_m2_l4_sx.spv")),
    ("gemvn_q6k_m2_l8_sx", include_bytes!("spv/gemvn_q6k_m2_l8_sx.spv")),
    ("gemvn_q6k_m2_lim_l4_sx", include_bytes!("spv/gemvn_q6k_m2_lim_l4_sx.spv")),
    ("gemvn_q6k_m2_lim_l8_sx", include_bytes!("spv/gemvn_q6k_m2_lim_l8_sx.spv")),
    ("gemvn_q6k_m2_t12_l8_sx", include_bytes!("spv/gemvn_q6k_m2_t12_l8_sx.spv")),
    ("gemvn_q6k_m2_t16_l8_sx", include_bytes!("spv/gemvn_q6k_m2_t16_l8_sx.spv")),
    ("gemvn_q6k_m2_dn_l8_sx", include_bytes!("spv/gemvn_q6k_m2_dn_l8_sx.spv")),
    ("gemvn_q8_m2_sx", include_bytes!("spv/gemvn_q8_m2_sx.spv")),
    ("gemvn_q8_m2_lim_l16_sx", include_bytes!("spv/gemvn_q8_m2_lim_l16_sx.spv")),
    ("gemvn_bf16_pair_m2", include_bytes!("spv/gemvn_bf16_pair_m2.spv")),
    ("gemvn_bf16_pair_m4", include_bytes!("spv/gemvn_bf16_pair_m4.spv")),
    ("gemvn_bf16_m4", include_bytes!("spv/gemvn_bf16_m4.spv")),
    ("gemvn_bf16_m8", include_bytes!("spv/gemvn_bf16_m8.spv")),
    ("gemvn_bf16_l32_m4", include_bytes!("spv/gemvn_bf16_l32_m4.spv")),
    ("gemvn_bf16_pair", include_bytes!("spv/gemvn_bf16_pair.spv")),
    ("gemvn_q6k_m2_lim_soa", include_bytes!("spv/gemvn_q6k_m2_lim_soa.spv")),
    ("gemvn_q8_m2_lim_soa", include_bytes!("spv/gemvn_q8_m2_lim_soa.spv")),
    ("gemvn_q8_m2_add_soa", include_bytes!("spv/gemvn_q8_m2_add_soa.spv")),
    ("gemvn_q6k_pair_m2_soa", include_bytes!("spv/gemvn_q6k_pair_m2_soa.spv")),
    ("gemvn_q6k_pair_m2_l4_sx", include_bytes!("spv/gemvn_q6k_pair_m2_l4_sx.spv")),
    ("gemvn_q8_pair_m2_soa", include_bytes!("spv/gemvn_q8_pair_m2_soa.spv")),
    ("gemvn_q5k_m4", include_bytes!("spv/gemvn_q5k_m4.spv")),
    ("gemvn_q5k_m8", include_bytes!("spv/gemvn_q5k_m8.spv")),
("f32_to_f16", include_bytes!("spv/f32_to_f16.spv")),
    ("gemvn_q6k_f16_m4_soa", include_bytes!("spv/gemvn_q6k_f16_m4_soa.spv")),
    ("gemvn_q6k_f16_m2_soa", include_bytes!("spv/gemvn_q6k_f16_m2_soa.spv")),
    ("gemvn_q6k_f16_m2_l4_sx", include_bytes!("spv/gemvn_q6k_f16_m2_l4_sx.spv")),
    ("gemvn_q6k_f16_m2_l8_sx", include_bytes!("spv/gemvn_q6k_f16_m2_l8_sx.spv")),
    ("gemvn_q6k_f16_m2_l16_sx", include_bytes!("spv/gemvn_q6k_f16_m2_l16_sx.spv")),
    ("gemvn_q6k_f16_m2_ns", include_bytes!("spv/gemvn_q6k_f16_m2_ns.spv")),
    ("gemvn_q5k_f16_sx", include_bytes!("spv/gemvn_q5k_f16_sx.spv")),
    ("gemvn_q4_f16_m2_soa", include_bytes!("spv/gemvn_q4_f16_m2_soa.spv")),
    ("gemvn_q4_f16_m2_l8_sx", include_bytes!("spv/gemvn_q4_f16_m2_l8_sx.spv")),
    ("gemvn_q4_f16_m2_l8_ns", include_bytes!("spv/gemvn_q4_f16_m2_l8_ns.spv")),
    ("gemvn_q5_0_f16_m2_soa", include_bytes!("spv/gemvn_q5_0_f16_m2_soa.spv")),
    ("gemvn_q8_f16_m2_soa", include_bytes!("spv/gemvn_q8_f16_m2_soa.spv")),
    ("gemvn_q5k_f16_m2", include_bytes!("spv/gemvn_q5k_f16_m2.spv")),
    ("q5k_head_rows", include_bytes!("spv/q5k_head_rows.spv")),
    ("q5k_gather_copy", include_bytes!("spv/q5k_gather_copy.spv")),
("gemvn_q5k_f16_m4", include_bytes!("spv/gemvn_q5k_f16_m4.spv")),
("gemvn_q5k_f16_m4_argmax", include_bytes!("spv/gemvn_q5k_f16_m4_argmax.spv")),
("gemvn_q5k_f16_sx_argmax", include_bytes!("spv/gemvn_q5k_f16_sx_argmax.spv")),
("gemvn_q5k_f16_sx_m3", include_bytes!("spv/gemvn_q5k_f16_sx_m3.spv")),
("gemvn_q5k_f16_sx_argmax_m3", include_bytes!("spv/gemvn_q5k_f16_sx_argmax_m3.spv")),
("gemvn_q5k_f16_sx_m4", include_bytes!("spv/gemvn_q5k_f16_sx_m4.spv")),
("gemvn_q5k_f16_sx_argmax_m4", include_bytes!("spv/gemvn_q5k_f16_sx_argmax_m4.spv")),
("gemvn_q6k_f16_m4_l4_sx", include_bytes!("spv/gemvn_q6k_f16_m4_l4_sx.spv")),
("gemvn_q6k_f16_m4_l8_sx", include_bytes!("spv/gemvn_q6k_f16_m4_l8_sx.spv")),
("gemvn_q6k_f16_m4_l16_sx", include_bytes!("spv/gemvn_q6k_f16_m4_l16_sx.spv")),
("gemvn_q6k_f16_m3_l4_sx", include_bytes!("spv/gemvn_q6k_f16_m3_l4_sx.spv")),
("gemvn_q6k_f16_m3_l8_sx", include_bytes!("spv/gemvn_q6k_f16_m3_l8_sx.spv")),
("gemvn_q6k_f16_m3_l16_sx", include_bytes!("spv/gemvn_q6k_f16_m3_l16_sx.spv")),
("gemvn_q6k_f16_m3_ns", include_bytes!("spv/gemvn_q6k_f16_m3_ns.spv")),
("gemvn_q6k_f16_m3_soa", include_bytes!("spv/gemvn_q6k_f16_m3_soa.spv")),
("gemvn_q5_0_f16_m3_soa", include_bytes!("spv/gemvn_q5_0_f16_m3_soa.spv")),
("gemvn_q8_m3_sx", include_bytes!("spv/gemvn_q8_m3_sx.spv")),
("gemvn_q8_m3_sx_l32", include_bytes!("spv/gemvn_q8_m3_sx_l32.spv")),
("gemvn_q6k_m3_lim_soa", include_bytes!("spv/gemvn_q6k_m3_lim_soa.spv")),
("gemvn_q8_m3_lim_soa", include_bytes!("spv/gemvn_q8_m3_lim_soa.spv")),
("gemvn_q8_m3_add_soa", include_bytes!("spv/gemvn_q8_m3_add_soa.spv")),
("gemvn_f32_l16_m3", include_bytes!("spv/gemvn_f32_l16_m3.spv")),
("gemvn_f32_m3", include_bytes!("spv/gemvn_f32_m3.spv")),
("gemvn_bf16_l32_m3", include_bytes!("spv/gemvn_bf16_l32_m3.spv")),
("gemvn_bf16_m3", include_bytes!("spv/gemvn_bf16_m3.spv")),
("gemvn_q6k_m4_lim_soa", include_bytes!("spv/gemvn_q6k_m4_lim_soa.spv")),
("gemvn_q8_m4_lim_soa", include_bytes!("spv/gemvn_q8_m4_lim_soa.spv")),
("gemvn_q8_m4_add_soa", include_bytes!("spv/gemvn_q8_m4_add_soa.spv")),
("argmax_tiles", include_bytes!("spv/argmax_tiles.spv")),
    ("nemo_wr", include_bytes!("spv/nemo_wr.spv")),
    ("moe_gemm_u4_iq3s_soa", include_bytes!("spv/moe_gemm_u4_iq3s_soa.spv")),
    ("moe_gemm_u4_iq3xxs_soa", include_bytes!("spv/moe_gemm_u4_iq3xxs_soa.spv")),
    ("gemm_f_a8_q6k_soa", include_bytes!("spv/gemm_f_a8_q6k_soa.spv")),
    ("gemm_f_a8_q8_soa", include_bytes!("spv/gemm_f_a8_q8_soa.spv")),
    ("gemm_f_a8_mxfp4_soa", include_bytes!("spv/gemm_f_a8_mxfp4_soa.spv")),
    ("gemm_f_a8_iq3s_soa", include_bytes!("spv/gemm_f_a8_iq3s_soa.spv")),
    ("gemm_f_a8_iq3xxs_soa", include_bytes!("spv/gemm_f_a8_iq3xxs_soa.spv")),
    ("gemm_f_a8_bn64_q6k_soa", include_bytes!("spv/gemm_f_a8_bn64_q6k_soa.spv")),
    ("gemm_f_a8_bn64_q8_soa", include_bytes!("spv/gemm_f_a8_bn64_q8_soa.spv")),
    ("gemm_f_a8_xm128_q6k_soa", include_bytes!("spv/gemm_f_a8_xm128_q6k_soa.spv")),
    ("gemm_f_a8_xm128_q8_soa", include_bytes!("spv/gemm_f_a8_xm128_q8_soa.spv")),
    ("gemm_f_a8_xm128_q6k_soa_f16x", include_bytes!("spv/gemm_f_a8_xm128_q6k_soa_f16x.spv")),
    ("gemm_f_a8_xm128_q8_soa_f16x", include_bytes!("spv/gemm_f_a8_xm128_q8_soa_f16x.spv")),
    ("gemm_f_a8s_mxfp4_soa", include_bytes!("spv/gemm_f_a8s_mxfp4_soa.spv")),
    ("gemm_f_a8s_iq3s_soa", include_bytes!("spv/gemm_f_a8s_iq3s_soa.spv")),
    ("gemm_f_a8s_iq3xxs_soa", include_bytes!("spv/gemm_f_a8s_iq3xxs_soa.spv")),
    ("gemm_f_a8s_q8_soa", include_bytes!("spv/gemm_f_a8s_q8_soa.spv")),
    ("gemm_f_a8s8_mxfp4_soa", include_bytes!("spv/gemm_f_a8s8_mxfp4_soa.spv")),
    ("gemm_f_a8s8_iq3s_soa", include_bytes!("spv/gemm_f_a8s8_iq3s_soa.spv")),
    ("gemm_f_a8s8_iq3xxs_soa", include_bytes!("spv/gemm_f_a8s8_iq3xxs_soa.spv")),
    ("gemm_f_a8s8_q8_soa", include_bytes!("spv/gemm_f_a8s8_q8_soa.spv")),
    ("gemm_f_a8s16_mxfp4_soa", include_bytes!("spv/gemm_f_a8s16_mxfp4_soa.spv")),
    ("gemm_f_a8s16_iq3s_soa", include_bytes!("spv/gemm_f_a8s16_iq3s_soa.spv")),
    ("gemm_f_a8s16_iq3xxs_soa", include_bytes!("spv/gemm_f_a8s16_iq3xxs_soa.spv")),
    ("gemm_f_a8s16_q8_soa", include_bytes!("spv/gemm_f_a8s16_q8_soa.spv")),
    ("gemm_f_mm_q6k", include_bytes!("spv/gemm_f_mm_q6k.spv")),
    ("gemm_f_mm_q8", include_bytes!("spv/gemm_f_mm_q8.spv")),
    ("gemm_f_mm_q5k", include_bytes!("spv/gemm_f_mm_q5k.spv")),
    ("gemm_f_mm_q4k", include_bytes!("spv/gemm_f_mm_q4k.spv")),
    ("gemm_f_mm_f32", include_bytes!("spv/gemm_f_mm_f32.spv")),
    ("gemm_f_mm_mxfp4", include_bytes!("spv/gemm_f_mm_mxfp4.spv")),
    ("gemm_f_mm_iq3s", include_bytes!("spv/gemm_f_mm_iq3s.spv")),
    ("gemm_f_mm_iq3xxs", include_bytes!("spv/gemm_f_mm_iq3xxs.spv")),
    ("gemm_f_mm32_q6k", include_bytes!("spv/gemm_f_mm32_q6k.spv")),
    ("gemm_f_mm32_q8", include_bytes!("spv/gemm_f_mm32_q8.spv")),
    ("gemmi_s", include_bytes!("spv/gemmi_s.spv")),
    ("gemm_red", include_bytes!("spv/gemm_red.spv")),
    ("gemmi_s_16", include_bytes!("spv/gemmi_s_16.spv")),
    ("gemmi_s2", include_bytes!("spv/gemmi_s2.spv")),
    ("gemmi_s2_16", include_bytes!("spv/gemmi_s2_16.spv")),
    ("gemv_f", include_bytes!("spv/gemv_f.spv")),
    ("gemv_q", include_bytes!("spv/gemv_q.spv")),
    ("hadamard", include_bytes!("spv/hadamard.spv")),
    ("hc_mix", include_bytes!("spv/hc_mix.spv")),
    ("hc_silu", include_bytes!("spv/hc_silu.spv")),
    ("hc_write", include_bytes!("spv/hc_write.spv")),
    ("ink_attn", include_bytes!("spv/ink_attn.spv")),
    ("ink_attn_merge", include_bytes!("spv/ink_attn_merge.spv")),
    ("ink_attn_prefill", include_bytes!("spv/ink_attn_prefill.spv")),
    ("attn_sel", include_bytes!("spv/attn_sel.spv")),
    ("vit_attn", include_bytes!("spv/vit_attn.spv")),
    ("vit_attn_cm", include_bytes!("spv/vit_attn_cm.spv")),
    ("vit_norm", include_bytes!("spv/vit_norm.spv")),
    ("vit_bias", include_bytes!("spv/vit_bias.spv")),
    ("vit_rope", include_bytes!("spv/vit_rope.spv")),
    ("ink_clip", include_bytes!("spv/ink_clip.spv")),
    ("ink_conv", include_bytes!("spv/ink_conv.spv")),
    ("ink_conv_batch", include_bytes!("spv/ink_conv_batch.spv")),
    ("ink_ctrl_gate", include_bytes!("spv/ink_ctrl_gate.spv")),
    ("ink_ctrl_out", include_bytes!("spv/ink_ctrl_out.spv")),
    ("ink_ffn_sum", include_bytes!("spv/ink_ffn_sum.spv")),
    ("ink_mix", include_bytes!("spv/ink_mix.spv")),
    ("ink_route", include_bytes!("spv/ink_route.spv")),
    ("kv_store", include_bytes!("spv/kv_store.spv")),
    ("l2_norm", include_bytes!("spv/l2_norm.spv")),
    ("moe_combine", include_bytes!("spv/moe_combine.spv")),
    ("moe_down_combine", include_bytes!("spv/moe_down_combine.spv")),
    ("moe_combine_seq", include_bytes!("spv/moe_combine_seq.spv")),
    ("moe_gemv_f", include_bytes!("spv/moe_gemv_f.spv")),
    ("moe_gemv_q", include_bytes!("spv/moe_gemv_q.spv")),
    ("moe_route", include_bytes!("spv/moe_route.spv")),
    ("norm_gate", include_bytes!("spv/norm_gate.spv")),
    ("ple_conv", include_bytes!("spv/ple_conv.spv")),
    ("ple_gate", include_bytes!("spv/ple_gate.spv")),
    ("quant_q8", include_bytes!("spv/quant_q8.spv")),
    ("quant_xq", include_bytes!("spv/quant_xq.spv")),
    ("qsa_pool", include_bytes!("spv/qsa_pool.spv")),
    ("qsa_score", include_bytes!("spv/qsa_score.spv")),
    ("qsa_select", include_bytes!("spv/qsa_select.spv")),
    ("rms_norm", include_bytes!("spv/rms_norm.spv")),
    ("rope_neox", include_bytes!("spv/rope_neox.spv")),
    ("router_topk", include_bytes!("spv/router_topk.spv")),
    ("ssm_gates", include_bytes!("spv/ssm_gates.spv")),
    ("situ", include_bytes!("spv/situ.spv")),
    ("situ_q", include_bytes!("spv/situ_q.spv")),
    ("softcap", include_bytes!("spv/softcap.spv")),
    ("swiglu", include_bytes!("spv/swiglu.spv")),
    ("hy4_attn", include_bytes!("spv/hy4_attn.spv")),
    ("swiglu_clamp", include_bytes!("spv/swiglu_clamp.spv")),
    ("relu_sqr", include_bytes!("spv/relu_sqr.spv")),
    ("nemo_gdp", include_bytes!("spv/nemo_gdp.spv")),
    ("nemo_gdp_conv", include_bytes!("spv/nemo_gdp_conv.spv")),
    ("nemo_conv_verify4", include_bytes!("spv/nemo_conv_verify4.spv")),
    ("nemo_conv_chunk", include_bytes!("spv/nemo_conv_chunk.spv")),
    ("nemo_conv_chunk_w4", include_bytes!("spv/nemo_conv_chunk_w4.spv")),
    ("nemo_conv_chunk_state", include_bytes!("spv/nemo_conv_chunk_state.spv")),
    ("nemo_conv_chunk_state_m2", include_bytes!("spv/nemo_conv_chunk_state_m2.spv")),
    ("nemo_gdp_scan", include_bytes!("spv/nemo_gdp_scan.spv")),
    ("nemo_gdp_scan_snap", include_bytes!("spv/nemo_gdp_scan_snap.spv")),
    ("nemo_gdp_verify2", include_bytes!("spv/nemo_gdp_verify2.spv")),

    ("nemo_gdp_scan_fused", include_bytes!("spv/nemo_gdp_scan_fused.spv")),
    ("nemo_gdn_wy_prep", include_bytes!("spv/nemo_gdn_wy_prep.spv")),
    ("nemo_gdn_wy_scan", include_bytes!("spv/nemo_gdn_wy_scan.spv")),

    ("nemo_gdp_norm", include_bytes!("spv/nemo_gdp_norm.spv")),
    ("nemo_read", include_bytes!("spv/nemo_read.spv")),
     ("nemo_read_pair", include_bytes!("spv/nemo_read_pair.spv")),
     ("nemo_read_batch", include_bytes!("spv/nemo_read_batch.spv")),
     ("nemo_write_read", include_bytes!("spv/nemo_write_read.spv")),
     ("nemo_write_read_pair", include_bytes!("spv/nemo_write_read_pair.spv")),
     ("nemo_write_read_pair_v4", include_bytes!("spv/nemo_write_read_pair_v4.spv")),
     ("nemo_read_raw", include_bytes!("spv/nemo_read_raw.spv")),
    ("nemo_moe_combine_norm", include_bytes!("spv/nemo_moe_combine_norm.spv")),
    ("nemo_moe_lat_fused", include_bytes!("spv/nemo_moe_lat_fused.spv")),
    ("nemo_moe_lat_fused_m1", include_bytes!("spv/nemo_moe_lat_fused_m1.spv")),
    ("nemo_write", include_bytes!("spv/nemo_write.spv")),
    ("nemo_write_batch", include_bytes!("spv/nemo_write_batch.spv")),
    ("nemo_route", include_bytes!("spv/nemo_route.spv")),
    ("nemo_route_w128", include_bytes!("spv/nemo_route_w128.spv")),
    ("nemo_route_rank", include_bytes!("spv/nemo_route_rank.spv")),
    ("nemo_moe_sched", include_bytes!("spv/nemo_moe_sched.spv")),
    ("nemo_sched_cmds", include_bytes!("spv/nemo_sched_cmds.spv")),
    ("nemo_pair128", include_bytes!("spv/nemo_pair128.spv")),
    ("nemo_pair256", include_bytes!("spv/nemo_pair256.spv")),
    ("nemo_index_norm", include_bytes!("spv/nemo_index_norm.spv")),
    ("nemo_kv", include_bytes!("spv/nemo_kv.spv")),
    ("nemo_kv_f16", include_bytes!("spv/nemo_kv_f16.spv")),
    ("nemo_attn", include_bytes!("spv/nemo_attn.spv")),
    ("nemo_attn_sv1024", include_bytes!("spv/nemo_attn_sv1024.spv")),
    ("nemo_attn_f16", include_bytes!("spv/nemo_attn_f16.spv")),
    ("nemo_attn_chunk_f16", include_bytes!("spv/nemo_attn_chunk_f16.spv")),
    ("nemo_scores_tile_f16", include_bytes!("spv/nemo_scores_tile_f16.spv")),
    ("nemo_scores_tile_q24_f16", include_bytes!("spv/nemo_scores_tile_q24_f16.spv")),
    ("nemo_scores_f16", include_bytes!("spv/nemo_scores_f16.spv")),
    ("nemo_scores_tile", include_bytes!("spv/nemo_scores_tile.spv")),
    ("nemo_scores_tile_q24", include_bytes!("spv/nemo_scores_tile_q24.spv")),
    ("nemo_scores", include_bytes!("spv/nemo_scores.spv")),
    ("nemo_select_bound", include_bytes!("spv/nemo_select_bound.spv")),
    ("nemo_scores_cm_f16", include_bytes!("spv/nemo_scores_cm_f16.spv")),
    ("nemo_select_wide", include_bytes!("spv/nemo_select_wide.spv")),
    ("nemo_select", include_bytes!("spv/nemo_select.spv")),
    ("nemo_attend", include_bytes!("spv/nemo_attend.spv")),
    ("nemo_attend_f16", include_bytes!("spv/nemo_attend_f16.spv")),
    ("nemo_attend_fast", include_bytes!("spv/nemo_attend_fast.spv")),
    ("nemo_attend_fast_f16", include_bytes!("spv/nemo_attend_fast_f16.spv")),
    ("nemo_attend2", include_bytes!("spv/nemo_attend2.spv")),
    ("nemo_attend2_f16", include_bytes!("spv/nemo_attend2_f16.spv")),
    ("nemo_attend_split_f16", include_bytes!("spv/nemo_attend_split_f16.spv")),
    ("nemo_attend_combine", include_bytes!("spv/nemo_attend_combine.spv")),
    ("nemo_attn_rows", include_bytes!("spv/nemo_attn_rows.spv")),
    ("dflash_attn_rows", include_bytes!("spv/dflash_attn_rows.spv")),
    ("dflash_attn_sv", include_bytes!("spv/dflash_attn_sv.spv")),
    ("dflash_attn_sv_f16kv", include_bytes!("spv/dflash_attn_sv_f16kv.spv")),
    ("nemo_attn_chunk", include_bytes!("spv/nemo_attn_chunk.spv")),
    ("nemo_attn_chunk_cm", include_bytes!("spv/nemo_attn_chunk_cm.spv")),
    // quant_xq under another name, so that it gets no barrier inside a batch: its output is read after the batch.
    ("swiglu_q", include_bytes!("spv/quant_xq.spv")),
    ("topk_rows", include_bytes!("spv/topk_rows.spv")),
    ("nemo_minp_filter", include_bytes!("spv/nemo_minp_filter.spv")),
    ("nemo_minp_pack", include_bytes!("spv/nemo_minp_pack.spv")),
    ("nemo_minp_max", include_bytes!("spv/nemo_minp_max.spv")),
    ("nemo_minp_max_final", include_bytes!("spv/nemo_minp_max_final.spv")),
    ("nemo_minp_filter_ptr", include_bytes!("spv/nemo_minp_filter_ptr.spv")),
    ("nemo_head_screen_build", include_bytes!("spv/nemo_head_screen_build.spv")),
    ("nemo_head_screen_prep", include_bytes!("spv/nemo_head_screen_prep.spv")),
    ("nemo_head_screen_s1", include_bytes!("spv/nemo_head_screen_s1.spv")),
    ("nemo_head_screen_peak", include_bytes!("spv/nemo_head_screen_peak.spv")),
    ("nemo_head_screen_refine", include_bytes!("spv/nemo_head_screen_refine.spv")),
    ("mxfp4_e2_pack", include_bytes!("spv/mxfp4_e2_pack.spv")),
    ("repack_soa_mxfp4_e2", include_bytes!("spv/repack_soa_mxfp4_e2.spv")),
    ("nemo_pair128_e2", include_bytes!("spv/nemo_pair128_e2.spv")),
    ("moe_gemv_f_mxfp4_soa_e2", include_bytes!("spv/moe_gemv_f_mxfp4_soa_e2.spv")),
    ("moe_gemv_f_mxfp4_h_soa_e2", include_bytes!("spv/moe_gemv_f_mxfp4_h_soa_e2.spv")),
    ("moe_gemv_u1_mxfp4_soa_e2", include_bytes!("spv/moe_gemv_u1_mxfp4_soa_e2.spv")),
    ("moe_gemv_u2_mxfp4_soa_e2", include_bytes!("spv/moe_gemv_u2_mxfp4_soa_e2.spv")),
    ("moe_gemv_u2_mxfp4_h_soa_e2", include_bytes!("spv/moe_gemv_u2_mxfp4_h_soa_e2.spv")),
    ("moe_gemv_u4_mxfp4_soa_e2", include_bytes!("spv/moe_gemv_u4_mxfp4_soa_e2.spv")),
    ("moe_gemv_sched_mxfp4_m1_e2", include_bytes!("spv/moe_gemv_sched_mxfp4_m1_e2.spv")),
    ("moe_gemv_sched_mxfp4_m2_e2", include_bytes!("spv/moe_gemv_sched_mxfp4_m2_e2.spv")),
    ("moe_gemv_sched_mxfp4_m4_e2", include_bytes!("spv/moe_gemv_sched_mxfp4_m4_e2.spv")),
    ("moe_gemv_sched_mxfp4_h_m1_e2", include_bytes!("spv/moe_gemv_sched_mxfp4_h_m1_e2.spv")),
    ("moe_gemv_sched_mxfp4_h_m2_e2", include_bytes!("spv/moe_gemv_sched_mxfp4_h_m2_e2.spv")),
    ("moe_gemv_sched_mxfp4_h_m4_e2", include_bytes!("spv/moe_gemv_sched_mxfp4_h_m4_e2.spv")),
    ("gemm_f_a8_mxfp4_soa_e2", include_bytes!("spv/gemm_f_a8_mxfp4_soa_e2.spv")),
    ("gemm_f_a8s_mxfp4_soa_e2", include_bytes!("spv/gemm_f_a8s_mxfp4_soa_e2.spv")),
    ("gemm_f_a8s8_mxfp4_soa_e2", include_bytes!("spv/gemm_f_a8s8_mxfp4_soa_e2.spv")),
    ("gemm_f_a8s16_mxfp4_soa_e2", include_bytes!("spv/gemm_f_a8s16_mxfp4_soa_e2.spv")),
    ("repack_soa_mxfp4_e3_dn", include_bytes!("spv/repack_soa_mxfp4_e3_dn.spv")),
    ("nemo_pair256_e3", include_bytes!("spv/nemo_pair256_e3.spv")),
    ("moe_gemv_f_mxfp4_dn_soa_e3", include_bytes!("spv/moe_gemv_f_mxfp4_dn_soa_e3.spv")),
    ("moe_gemv_f_mxfp4_dn_h_soa_e3", include_bytes!("spv/moe_gemv_f_mxfp4_dn_h_soa_e3.spv")),
    ("moe_gemv_u1_mxfp4_dn_soa_e3", include_bytes!("spv/moe_gemv_u1_mxfp4_dn_soa_e3.spv")),
    ("moe_gemv_u2_mxfp4_dn_soa_e3", include_bytes!("spv/moe_gemv_u2_mxfp4_dn_soa_e3.spv")),
    ("moe_gemv_u2_mxfp4_dn_h_soa_e3", include_bytes!("spv/moe_gemv_u2_mxfp4_dn_h_soa_e3.spv")),
    ("moe_gemv_u4_mxfp4_dn_soa_e3", include_bytes!("spv/moe_gemv_u4_mxfp4_dn_soa_e3.spv")),
    ("moe_gemv_sched_mxfp4_dn_m1_e3", include_bytes!("spv/moe_gemv_sched_mxfp4_dn_m1_e3.spv")),
    ("moe_gemv_sched_mxfp4_dn_m2_e3", include_bytes!("spv/moe_gemv_sched_mxfp4_dn_m2_e3.spv")),
    ("moe_gemv_sched_mxfp4_dn_m4_e3", include_bytes!("spv/moe_gemv_sched_mxfp4_dn_m4_e3.spv")),
    ("moe_gemv_sched_mxfp4_dn_h_m1_e3", include_bytes!("spv/moe_gemv_sched_mxfp4_dn_h_m1_e3.spv")),
    ("moe_gemv_sched_mxfp4_dn_h_m2_e3", include_bytes!("spv/moe_gemv_sched_mxfp4_dn_h_m2_e3.spv")),
    ("moe_gemv_sched_mxfp4_dn_h_m4_e3", include_bytes!("spv/moe_gemv_sched_mxfp4_dn_h_m4_e3.spv")),
    ("gemm_f_a8_mxfp4_soa_e3", include_bytes!("spv/gemm_f_a8_mxfp4_soa_e3.spv")),
    ("gemm_f_a8s_mxfp4_soa_e3", include_bytes!("spv/gemm_f_a8s_mxfp4_soa_e3.spv")),
    ("gemm_f_a8s8_mxfp4_soa_e3", include_bytes!("spv/gemm_f_a8s8_mxfp4_soa_e3.spv")),
    ("gemm_f_a8s16_mxfp4_soa_e3", include_bytes!("spv/gemm_f_a8s16_mxfp4_soa_e3.spv")),
    ("nemo_index_sample_f16", include_bytes!("spv/nemo_index_sample_f16.spv")),
    ("nemo_index_filter_f16", include_bytes!("spv/nemo_index_filter_f16.spv")),
    ("nemo_index_select_cand", include_bytes!("spv/nemo_index_select_cand.spv")),
];

/// The kernels that use `double` (RoPE angles, quantizer reciprocals), built again with `-DNO_FP64` by `tools/gen_spirv.sh`:
/// float-float arithmetic and `fdiv`, no Float64 capability. A device without shaderFloat64 (Intel Arc) runs these.
const SPV_NOFP64: &[(&str, &[u8])] = &[
    ("attn_merge", include_bytes!("spv/attn_merge_nofp64.spv")),
    ("ink_clip", include_bytes!("spv/ink_clip_nofp64.spv")),
    ("kv_store", include_bytes!("spv/kv_store_nofp64.spv")),
    ("norm_gate", include_bytes!("spv/norm_gate_nofp64.spv")),
    ("qsa_pool", include_bytes!("spv/qsa_pool_nofp64.spv")),
    ("quant_q8", include_bytes!("spv/quant_q8_nofp64.spv")),
    ("quant_xq", include_bytes!("spv/quant_xq_nofp64.spv")),
    ("rms_norm", include_bytes!("spv/rms_norm_nofp64.spv")),
    ("rope_neox", include_bytes!("spv/rope_neox_nofp64.spv")),
    ("situ_q", include_bytes!("spv/situ_q_nofp64.spv")),
    ("swiglu_q", include_bytes!("spv/quant_xq_nofp64.spv")),
    ("vit_rope", include_bytes!("spv/vit_rope_nofp64.spv")),
];

/// The device, a scratch buffer of XQ bytes for x quantized by `quant_xq` when an op does that itself, the IQ lookup
/// tables (`iq_tables`), the growable q8 rows for `gemmi` prefill, a fixed q8 buffer for `<= TMAX` graphed forwards,
/// split-K and f16 scratch, and an optional dedicated cached top-k output for CPU reads.
pub struct Vk(Arc<Inner>, Buf, Buf, Mutex<(Buf, Option<[u64; 4]>)>, Mutex<(Buf, Option<[u64; 4]>)>, std::sync::OnceLock<Buf>, std::sync::OnceLock<Buf>,
    std::sync::OnceLock<Option<Buf>>);

/// Split-K scratch of a batched GEMM: ks * nd * rows floats, ks chosen so ks * workgroups <= SPLIT_WG (so it fits:
/// rows <= 64 g0 and nd <= 64 g1). 224, 448 and 896 measured alike at 16 rows; 448 was best at 64.
const SPLIT_WG: usize = 448;
const SPLIT_SCR: usize = SPLIT_WG * 64 * 64 * 4;

/// The IQ lookup tables in one buffer, and the `tables.glsl` that names each at its offset from the buffer's address
/// (spec constants 3 and 4). As GLSL const arrays the tables went to per-thread local memory on NVIDIA, which made
/// IQ2_XS expert GEMVs about 200 times slower than on CUDA.
pub fn iq_tables() -> (Vec<u8>, String) {
    use crate::quant::tables::*;
    let (mut b, mut g) = (Vec::new(), String::from("\
// Generated by vulkan::iq_tables via tests/backend.rs glsl_tables_are_fresh (STRATA_WRITE_TABLES=1).
layout(constant_id = 3) const uint TAB_LO = 0;
layout(constant_id = 4) const uint TAB_HI = 0;
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer Tab64 { uint64_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Tab32 { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer TabI { int v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer TabF { float v[]; };
#define TAB (uint64_t(TAB_LO) | uint64_t(TAB_HI) << 32)
"));
    g += "layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer FV4 { vec4 v[]; };\n";
    macro_rules! add {
        ($name:expr, $ty:expr, $v:expr) => {{
            g += &format!("#define {} {}(TAB + {}ul).v\n", $name, $ty, b.len());
            b.extend($v);
        }};
    }
    let le64 = |v: &[u64]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let le32 = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let grid_f = |v: &[u32]| -> Vec<u8> {
        let mut o = Vec::with_capacity(v.len() * 16);
        for &x in v {
            for j in 0..4 { o.extend_from_slice(&(((x >> (8 * j)) & 0xff) as f32).to_le_bytes()); }
        }
        o
    };
    add!("iq2xs_grid", "Tab64", le64(&IQ2XS_GRID));
    add!("iq2xxs_grid", "Tab64", le64(&IQ2XXS_GRID));
    add!("iq2s_grid", "Tab64", le64(&IQ2S_GRID));
    add!("iq1s_grid", "Tab64", le64(&IQ1S_GRID));
    add!("iq3xxs_grid", "Tab32", le32(&IQ3XXS_GRID));
    add!("iq3s_grid", "Tab32", le32(&IQ3S_GRID));
    add!("ksigns_iq2xs", "Tab32", le32(&KSIGNS_IQ2XS.map(u32::from)));
    add!("kvalues_iq4nl", "TabI", KVALUES_IQ4NL.iter().flat_map(|&x| i32::from(x).to_le_bytes()).collect::<Vec<u8>>());
    add!("tq_lut", "TabF", crate::quant::TQ_LUT.iter().flatten().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
    while b.len() % 16 != 0 { b.push(0); }
    add!("iq3xxs_grid_f", "FV4", grid_f(&IQ3XXS_GRID));
    while b.len() % 16 != 0 { b.push(0); }
    add!("iq3s_grid_f", "FV4", grid_f(&IQ3S_GRID));
    (b, g)
}

/// Snapshot of `/sys/class/drm/card0/device/gpu_memory` exposed by `drm_aurora`.
/// On Apple Silicon unified memory, `private_held` (regular Vulkan `DEVICE`/`HOST` buffers) and
/// `user_unreclaimable` (`VK_EXT_external_memory_host` imports) are capped *independently* at
/// `held_limit` and `client_unreclaimable_limit` (31.32 GiB each on 64 GiB M1 Max), while their
/// sum shares `client_limit` (60.19 GiB with `high_memory=1`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AuroraGpuMem {
    pub limit: u64,
    pub client_limit: u64,
    pub held_limit: u64,
    pub unreclaimable_limit: u64,
    pub client_unreclaimable_limit: u64,
    pub user_committed: u64,
    pub user_unreclaimable: u64,
    pub private_held: u64,
}

impl AuroraGpuMem {
    pub fn commit_free(&self) -> u64 {
        let global = self.limit.saturating_sub(self.user_committed);
        if self.client_limit == 0 { global } else { self.client_limit.saturating_sub(self.user_committed).min(global) }
    }
    pub fn held_free(&self) -> u64 {
        if self.held_limit == 0 { self.commit_free() }
        else { self.held_limit.saturating_sub(self.private_held).min(self.commit_free()) }
    }
    pub fn unreclaimable_free(&self) -> u64 {
        let global = if self.unreclaimable_limit == 0 { u64::MAX }
            else { self.unreclaimable_limit.saturating_sub(self.user_unreclaimable) };
        let client = if self.client_unreclaimable_limit == 0 { u64::MAX }
            else { self.client_unreclaimable_limit.saturating_sub(self.user_unreclaimable) };
        global.min(client).min(self.commit_free())
    }
}

pub fn parse_aurora_gpu_memory(text: &str) -> Option<AuroraGpuMem> {
    let mut m = AuroraGpuMem::default();
    let mut seen = 0u32;
    for line in text.lines() {
        let mut it = line.split_whitespace();
        let (Some(k), Some(v)) = (it.next(), it.next()) else { continue };
        let Ok(n) = v.parse::<u64>() else { continue };
        match k {
            "limit" => { m.limit = n; seen += 1; }
            "client_limit" => { m.client_limit = n; seen += 1; }
            "held_limit" => { m.held_limit = n; seen += 1; }
            "unreclaimable_limit" => { m.unreclaimable_limit = n; seen += 1; }
            "client_unreclaimable_limit" => { m.client_unreclaimable_limit = n; seen += 1; }
            "user_committed" => { m.user_committed = n; seen += 1; }
            "user_unreclaimable" => { m.user_unreclaimable = n; seen += 1; }
            "private_held" => { m.private_held = n; seen += 1; }
            _ => {}
        }
    }
    (seen >= 4 && m.limit > 0).then_some(m)
}

pub fn aurora_gpu_memory() -> Option<AuroraGpuMem> {
    let text = std::fs::read_to_string("/sys/class/drm/card0/device/gpu_memory").ok()?;
    parse_aurora_gpu_memory(&text)
}

// Vulkan-Headers 1.3.281 in ash 0.38 predates VK_EXT_zero_initialize_device_memory.
// Replace this local ABI definition with ash's binding when upgrading.
#[repr(C)]
struct ZeroInitFeatures {
    s_type: vk::StructureType,
    p_next: *mut std::ffi::c_void,
    enabled: vk::Bool32,
}
// SAFETY: VkPhysicalDeviceZeroInitializeDeviceMemoryFeaturesEXT extends
// VkPhysicalDeviceFeatures2 for both feature queries and device creation.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for ZeroInitFeatures {}
const ZERO_ALLOC: vk::MemoryAllocateFlags = vk::MemoryAllocateFlags::from_raw(0x8);

/// Memory types to allocate from, in order of preference (`Inner::buffer`). Flags: 1 device-local, 2 host-visible,
/// 4 host-coherent, 8 host-cached.
const DEVICE: &[vk::MemoryPropertyFlags] = &[vk::MemoryPropertyFlags::from_raw(1)];
/// Host memory: cached if possible, as CUDA's pinned memory (host reads of uncached memory are slow).
const HOST: &[vk::MemoryPropertyFlags] = &[vk::MemoryPropertyFlags::from_raw(0xe), vk::MemoryPropertyFlags::from_raw(6)];
/// Device memory the host maps through the PCIe BAR, for the CPU expert mailbox. A kernel polling host memory for the
/// worker's answer can keep reading a stale copy (in L2 on NVIDIA) for hundreds of milliseconds, even with an acquire
/// load; device memory written through the BAR is seen at once. Host reads of it are uncached and slow.
const BAR: &[vk::MemoryPropertyFlags] = &[vk::MemoryPropertyFlags::from_raw(7), vk::MemoryPropertyFlags::from_raw(0xe),
    vk::MemoryPropertyFlags::from_raw(6)];
/// `BAR` with VK_AMD_device_coherent_memory: AMD's GPU caches device memory without seeing host writes through the
/// BAR (and holds its own writes from the host), so the mailbox is memory the GPU does not cache (flags 0x40, 0x80).
const BAR_AMD: &[vk::MemoryPropertyFlags] = &[vk::MemoryPropertyFlags::from_raw(0xc7), vk::MemoryPropertyFlags::from_raw(0xc6),
    vk::MemoryPropertyFlags::from_raw(7), vk::MemoryPropertyFlags::from_raw(0xe), vk::MemoryPropertyFlags::from_raw(6)];

// Allocation and initial fill must cover the same last word, even for a one-byte buffer.
fn buffer_size(bytes: usize) -> u64 { bytes.max(1).next_multiple_of(4) as u64 }

/// Zero `size` bytes (a multiple of 4) of `buf` from `off`, one vkCmdFillBuffer per GiB. The expert arena of
/// --chunk dynamic is one buffer above maxBufferSize, and its prefill slab passes 4 GiB (16384 tokens of Qwen4-35B-A3B:
/// 4240 MB). On RADV (Mesa 26.3.2) one fill of more than 4 GiB left the bytes past 4 GiB as they were: old expert
/// data, which the combine added into the zero-expected `mo` rows (NaN logits).
fn fill_zero(dev: &ash::Device, cb: vk::CommandBuffer, buf: vk::Buffer, off: u64, size: u64) {
    const PIECE: u64 = 1 << 30;
    let mut at = 0;
    while at < size {
        let n = PIECE.min(size - at);
        unsafe { dev.cmd_fill_buffer(cb, buf, off + at, n, 0) };
        at += n;
    }
}

/// A tuning flag the user can force: `NAME=1` / `NAME=0` overrides the value picked from the device, unset keeps it.
fn tune_flag(name: &str, auto: bool) -> bool {
    match std::env::var(name).ok().as_deref() { Some("0") => false, Some(_) => true, None => auto }
}

/// How long a waiting submit polls its fence before it sleeps in the driver.
const SPIN: std::time::Duration = std::time::Duration::from_micros(300);
/// How long the host waits for a submission before it tells MoE combines still waiting for the CPU worker to give up
/// (err[2], see `Inner::submit`).
const GIVE_UP: std::time::Duration = std::time::Duration::from_secs(1);

/// Bytes of the quantized-x scratch buffer.
    /// Scratch for x quantized by clashes and MoE GEMV: 32 MiB covers 512 token slots of a 768-wide latent.
    const XQ: usize = 32 << 20;

struct HostMap { base: usize, end: usize, addr: u64, buf: vk::Buffer, mem: vk::DeviceMemory }

struct Inner {
    timeline: Arc<()>,
    _entry: ash::Entry,
    instance: ash::Instance,
    pd: vk::PhysicalDevice,
    dev: ash::Device,
    queue: vk::Queue,
    /// A transfer-only queue (copy engines) for the copies inside `beside`. Disabled by default on Apple iGPUs
    /// (where `VK_SHARING_MODE_CONCURRENT` is slower; set `STRATA_VK_TQ=1` to opt in) or when `STRATA_VK_NO_TQ` is set.
    tq: Option<vk::Queue>,
    qfs: [u32; 2],
    /// Timeline semaphores signalled by each compute submit (`State::cval`) and transfer submit (`State::tval`).
    csem: vk::Semaphore,
    tsem: vk::Semaphore,
    mem: vk::PhysicalDeviceMemoryProperties,
    budget: bool,
    /// Resolve the amdgpu card once, then read its counters on each memory query.
    drm: Option<std::path::PathBuf>,
    /// Device-local bytes freed in the last second: RADV's budget counts them as used until the kernel releases them
    /// (up to half a second later, measured on gfx1201), so `mem_info` adds them back, as the HIP backend does.
    freed: crate::hip::RecentFrees,
    /// `--vram-margin` in bytes (`Backend::set_vram_margin`): device-local VRAM `alloc` keeps free. 0: no floor.
    margin: std::sync::atomic::AtomicUsize,
    /// Integrated GPU (APU sharing unified system LPDDR memory between device and host heaps).
    igpu: bool,
    zero_alloc: bool,
    direct_readback: bool,
    single_top1: bool,
    keep_tables: bool,
    /// The device runs fixed 64-lane subgroups, split into logical 32-lane warps.
    wave64: bool,
    /// Whether compute pipelines may request an explicit subgroup size.
    request_sg: bool,
    /// Use double-precision quantizer reciprocals (`RCP_D`, spec constant 13) on AMD devices even in wave32.
    rcp_d: bool,
    /// deltanet: 4-float chunks of a state row per lane (4; 2 on Intel: fewer registers per lane).
    delta_nc: u32,
    /// gemm_raw runs `gemmi_mm` / `gemm_f_mm` (small per-invocation tile, any subgroup size) instead of gemmi_dp / gemm_f_dp; STRATA_VK_MM overrides.
    mm: bool,
    nemo_rows: bool,
    /// The device accepts the 512-thread optimized sparse attention workgroups (M1 Max+).
    nemo_wg512: bool,
    /// Shared memory required by the baseline sparse/dense attention and selection kernels.
    nemo_attn_smem: u32,
    /// Shared memory required by the optimized one-head and two-head sparse attention kernels.
    nemo_attn_fast_smem: u32,
    nemo_attend2_smem: u32,
    nemo_attend_split_smem: u32,
    nemo_score_tile: bool,
    nemo_wide: bool,
    nemo_bound: bool,
    nemo_index_cm: bool,
    nemo_verify2: bool,
    check_nemo_rows: bool,
    /// Subgroup size of gemmi_mm / gemm_f_mm (they use no subgroup operation).
    mm_sg: u32,
    /// deltanet subgroup size (32, or 16 on Intel; the kernel needs dk / (4 NC) lanes at most).
    delta_sg: u32,
    /// AMD RDNA3 / RDNA3.5 (gfx11xx) or iGPU whose small L2 cache hurts from next-layer MoE prefetch.
    gfx11: bool,
    /// gemv_q: a matrix with fewer rows than this many workgroups (rows / 8) splits each row over several subgroups
    /// (0 = never, except on Intel: 128).
    gemv_wgs: u32,
    /// The device has (and the kernels use) shaderFloat64; without it the `SPV_NOFP64` variants run.
    fp64: bool,
    /// Decode attention never switches to its long-context kernel (attn_decode_gqa): the AMD proprietary driver gives
    /// NaN from it on Vega. AMD devices off RADV, unless STRATA_ATT_GQA_MIN is set.
    gqa1: bool,
    /// VK_KHR_cooperative_matrix with the 16 x 16 x 16 f16 / f32 shape is enabled (`gemm_f`, `attn_prefill`).
    coop: bool,
    /// VK_KHR_cooperative_matrix with the 8 x 8 x 8 f16 / f32 shape only (Apple AGX2; `gemm_f_a8`).
    coop8: bool,
    /// Without cooperative matrices: run the tiled `attn_prefill_tile` (one KV-head tile shared by 32 query/head tasks)
    /// when the device allows it. STRATA_VK_DP_OLD=1 keeps the older per-query `attn_prefill_dp`.
    dp_tile: bool,
    /// Int8 cooperative matrix K-dimension (`32` for NVIDIA `16x16x32`, `16` for AMD RDNA3/3.5 `16x16x16`, `0` = off).
    coop_i8: u32,
    /// Without int8 cooperative matrices, GEMMs of quantized weights run as gemmi_dp (int8 dot products), else as
    /// gemm_f_dp (`gemm_raw`): false without hardware int8 dot products, except on RADV.
    dp4: bool,
    /// VK_AMD_device_coherent_memory is enabled (the mailbox uses `BAR_AMD`).
    amd_coherent: bool,
    /// An AMD GPU without it: the CPU expert mailbox cannot work (the GPU caches it), so a timeout names the fix.
    amd_plain: bool,
    /// VK_EXT_conditional_rendering, unless STRATA_VK_NO_COND or its self-test failed: a MoE combine whose wait for
    /// the CPU worker gave up skips the rest of the submission (`skip_rest`), and the host finishes the forward.
    cr: Option<ash::ext::conditional_rendering::Device>,
    /// Specialization constant 0 of kernels that quantize x: llama.cpp q8_K numerics (`--llama-numerics`).
    llama: u32,
    /// Specialization constants 15 and 16 of every kernel: independent K and V cache modes
    /// (0 = f16, 1 = q8, 2 = q4, 3 = q2, 4 = turbo4, 5 = turbo3, 6 = turbo2).
    kv_k_mode: u32,
    kv_v_mode: u32,
    /// `maxComputeSharedMemorySize` of the device (or STRATA_VK_SMEM_LIMIT, a test hook): no pipeline may need more
    /// `Workgroup` bytes than this (`Vk::pipeline`), or the driver accepts it and faults at dispatch (Xid 13 on Volta).
    smem_limit: u32,
    /// Nanoseconds per GPU timestamp tick (`VkPhysicalDeviceLimits::timestampPeriod`).
    ts_period: f32,
    /// STRATA_VK_STATS: print the driver's statistics (registers, ...) of each pipeline as it is created.
    stats: bool,
    no_robust: bool,
    apple: bool,
    /// The one pipeline layout: a 128-byte push constant range (the Vulkan minimum), no descriptor sets.
    layout: vk::PipelineLayout,
    /// VK_EXT_external_memory_host on an integrated GPU: host pages imported into the device address space.
    ext_host: bool,
    host_align: usize,
    host_maps: Mutex<Vec<HostMap>>,
    st: Mutex<State>,
}

struct State {
    /// Command buffers for ops outside graphs, recycled after each wait.
    pool: vk::CommandPool,
    spare: Vec<vk::CommandBuffer>,
    /// Submitted since the last wait.
    used: Vec<vk::CommandBuffer>,
    /// Closed command buffers and graph replays queued in execution order for the next `submit`.
    queued: Vec<vk::CommandBuffer>,
    /// The open command buffer.
    cur: Option<vk::CommandBuffer>,
    /// The command buffer with conditional rendering on (`cond_on`), ended before the buffer is.
    cond: Option<vk::CommandBuffer>,
    /// Conditional rendering failed the self-test in `Vk::new`: not used.
    no_cond: bool,
    /// Set by `skip_rest` when a non-fast-path MoE combine (`mb != 0`) uses conditional rendering.
    need_cond: bool,
    /// A MoE combine gave up waiting for the CPU worker since the last `stalled` (see `Backend::stalled`).
    stalled: bool,
    /// Work was submitted since the last wait.
    busy: bool,
    /// Graph command buffers, kept for the backend's life.
    gpool: vk::CommandPool,
    graphs: HashMap<u64, vk::CommandBuffer>,
    /// The graph being recorded; ops go there instead of `cur`.
    rec: Option<vk::CommandBuffer>,
    /// Inside `batch`: dispatches get no barrier after them, except quant_xq and f32_to_f16, which are read by the
    /// GEMV after them and are therefore bracketed by barriers; callers use `order_dispatch` between other dependent
    /// dispatches. quant_xq output has one scratch buffer, so at most one GEMV in a batch may quantize its own input.
    batch: bool,
    /// Last activation packed into the single f16 GEMVN scratch in this batch.
    /// Batch inputs are immutable until the closing barrier.
    packed_x: Option<(u64, usize, usize, usize)>,
    /// True when a transfer op ran since the last full barrier (otherwise compute-only barriers suffice). Cleared at
    /// the closing full barrier of a batch.
    dirty_xfer: bool,
    /// `STRATA_VK_FORCE_SYNC`: validation-only mode that waits after every dispatch and transfer. Batches, graphs
    /// and beside/copy-beside overlapped queues are bypassed rather than flushed mid-recording.
    force_sync: bool,
    /// Inside `beside` (with a transfer queue): staged copies go to `tcur` on the transfer queue, after the compute
    /// submit `bwait` (the work before `beside`).
    beside: bool,
    tpool: vk::CommandPool,
    tcur: Option<vk::CommandBuffer>,
    tspare: Vec<vk::CommandBuffer>,
    tused: Vec<vk::CommandBuffer>,
    /// Bytes copied in `tcur`, from `staging` at `tstart` on.
    tbytes: usize,
    tstart: usize,
    /// Submitted transfer command buffers that may still read `staging`: (start, end, `tsem` value when done). The
    /// copies inside `beside` use `staging` as a ring, waiting only for these; `cstaged`: a compute-queue copy reads
    /// it too (until the next wait).
    tring: std::collections::VecDeque<(usize, usize, u64)>,
    cstaged: bool,
    /// Last values signalled on `csem` and `tsem`; `bwait` as above; the next compute submit waits for `tsem` to
    /// reach `twait` (0: no wait).
    cval: u64,
    tval: u64,
    bwait: u64,
    twait: u64,
    /// `tval` after the last `beside`: the compute submit after the next `beside` waits for it.
    tlag: u64,
    /// `tval` after the last `copy_beside` / `copy_independent`: `copy_join` folds it into `twait`.
    cwait: u64,
    pipes: HashMap<(&'static str, Vec<u32>), vk::Pipeline>,
    fence: vk::Fence,
    staging: (vk::Buffer, vk::DeviceMemory),
    /// Mapped `staging` (a pointer kept as an integer so the state is `Send`).
    map: usize,
    /// Bytes of `staging` that queued host-to-device copies still read; freed by the next wait.
    staged: usize,
    /// `open_cb` calls; `copied` holds its value after the last staged copy and the staged bytes in `cur` not yet
    /// submitted, so `htod` knows when `cur` holds nothing but its own copies.
    ops: usize,
    copied: (usize, usize),
    /// Live buffers by start address: (buffer, bytes).
    bufs: BTreeMap<u64, (vk::Buffer, usize)>,
    // Only dedicated cached readback allocations. Keyed by base device address.
    readbacks: BTreeMap<u64, usize>,
    /// Host-mapped words: the error that `moe_combine` sets when it gives up waiting for the CPU worker, then the
    /// polls the combines spent waiting since the last wait here (see mb_wait.glsl). Buffer, memory, host pointer,
    /// device address.
    err: (vk::Buffer, vk::DeviceMemory, usize, u64),
    /// STRATA_VK_PROF: timestamps before and after each dispatch outside graphs (its own time, without the copies and
    /// waits before it), names in order, and per-name totals (ns, calls)
    /// printed on drop.
    stage_prof: bool,
    prof: Option<(vk::QueryPool, Vec<String>, HashMap<String, (u64, usize)>)>,
    /// The prefill position last read from a `step` buffer, and that buffer's address. A host copy into the buffer
    /// clears it, so a chunk reads it once, not once per layer.
    step_pos: Option<(u64, usize)>,
    nemo_split: Option<(vk::Buffer, vk::DeviceMemory, u64, usize)>,
    nemo_idx_filter: Option<Buf>,
}

/// Owner of one `Buf`: the buffer and its memory, freed on drop.
struct Mem { vk: Arc<Inner>, buf: vk::Buffer, mem: vk::DeviceMemory, addr: u64, device_bytes: usize, mapped: bool }

impl Drop for Mem {
    fn drop(&mut self) {
        let mut st = self.vk.st();
        let _ = self.vk.flush(&mut st); // queued work may still use the buffer
        st.bufs.remove(&self.addr);
        st.readbacks.remove(&self.addr);
        if self.mapped { unsafe { self.vk.dev.unmap_memory(self.mem) }; }
        unsafe { self.vk.dev.destroy_buffer(self.buf, None); self.vk.dev.free_memory(self.mem, None) }
        self.vk.freed.note(self.device_bytes);
    }
}

impl Drop for Inner {
    fn drop(&mut self) {
        let st = self.st.get_mut().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, tot)) = &st.prof {
            let scale = self.ts_period as f64;
            let mut v: Vec<_> = tot.iter().collect(); v.sort_by_key(|x| std::cmp::Reverse(x.1.0));
            let all: f64 = v.iter().filter(|(k, _)| k.as_str() != "_barrier_gap").map(|x| x.1.0 as f64 * scale).sum();
            if st.stage_prof {
                let rounds = tot.get("head").map_or(0, |v| v.1);
                if rounds > 0 {
                    eprintln!("verify stages: {rounds} head passes, {:.3} ms/pass between GPU markers", all / 1e6 / rounds as f64);
                    for (n, (ticks, c)) in v {
                        let ns = *ticks as f64 * scale;
                        eprintln!("stage {n:20} {:7.3} ms/pass {:5.1}% {c:7} calls", ns / 1e6 / rounds as f64, ns * 100.0 / all.max(1.0));
                    }
                }
            } else {
                eprintln!("vulkan prof (timestampPeriod = {:.2} ns, active kernel sum = {:.2} ms):", self.ts_period, all / 1e6);
                for (n, (ticks, c)) in v {
                    let ns = *ticks as f64 * scale;
                    eprintln!("prof {n:24} {:9.2} ms {:5.1}% {c:7} calls {:8.2} us", ns / 1e6, ns * 100.0 / all.max(1.0), ns / 1e3 / (*c).max(1) as f64);
                }
            }
        }
        unsafe {
            let _ = self.dev.device_wait_idle();
            for m in self.host_maps.lock().unwrap_or_else(|e| e.into_inner()).drain(..) {
                self.dev.destroy_buffer(m.buf, None);
                self.dev.free_memory(m.mem, None);
            }
            self.dev.destroy_buffer(st.staging.0, None);
            self.dev.free_memory(st.staging.1, None);
            self.dev.destroy_buffer(st.err.0, None);
            self.dev.free_memory(st.err.1, None);
            if let Some((sb, sm, ..)) = st.nemo_split.take() {
                self.dev.destroy_buffer(sb, None);
                self.dev.free_memory(sm, None);
            }
            if let Some((qp, ..)) = &st.prof { self.dev.destroy_query_pool(*qp, None) }
            self.dev.destroy_fence(st.fence, None);
            self.dev.destroy_command_pool(st.pool, None);
            self.dev.destroy_command_pool(st.gpool, None);
            self.dev.destroy_command_pool(st.tpool, None);
            self.dev.destroy_semaphore(self.csem, None);
            self.dev.destroy_semaphore(self.tsem, None);
            for &p in st.pipes.values() { self.dev.destroy_pipeline(p, None) }
            self.dev.destroy_pipeline_layout(self.layout, None);
            self.dev.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

// NVK can guarantee 32 lanes without allowing an explicit compute subgroup size.
fn supported_subgroup(min: u32, max: u32, default: u32, request: bool) -> bool {
    (request && (min..=max).contains(&32))
        || (min == max && min == default && matches!(default, 32 | 64))
}

/// Why `pd` cannot run the kernels, if it cannot.
fn unusable(instance: &ash::Instance, pd: vk::PhysicalDevice) -> Option<String> {
    let mut sg = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    let mut p11 = vk::PhysicalDeviceVulkan11Properties::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sg).push_next(&mut p11);
    unsafe { instance.get_physical_device_properties2(pd, &mut p2) };
    let p = p2.properties;
    if p.device_type == vk::PhysicalDeviceType::CPU { return Some("a CPU device".into()); }
    if p.api_version < vk::API_VERSION_1_3 { return Some("Vulkan 1.3 is needed".into()); }
    if !supported_subgroup(sg.min_subgroup_size, sg.max_subgroup_size, p11.subgroup_size,
        sg.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE)) {
        return Some(format!("subgroup size 32 or fixed size 64 is needed (it has {}-{})", sg.min_subgroup_size, sg.max_subgroup_size));
    }
    let ops = vk::SubgroupFeatureFlags::ARITHMETIC | vk::SubgroupFeatureFlags::SHUFFLE;
    if !p11.subgroup_supported_operations.contains(ops) || !p11.subgroup_supported_stages.contains(vk::ShaderStageFlags::COMPUTE) {
        return Some("subgroup arithmetic and shuffle in compute shaders are needed".into());
    }
    let (mut f11, mut f12, mut f13) = Default::default();
    let mut f = features(&mut f11, &mut f12, &mut f13);
    unsafe { instance.get_physical_device_features2(pd, &mut f) };
    let (int16, int64) = (f.features.shader_int16, f.features.shader_int64);
    let missing: Vec<_> = [
        ("shaderInt16", int16), ("shaderInt64", int64), ("storageBuffer16BitAccess", f11.storage_buffer16_bit_access),
        ("bufferDeviceAddress", f12.buffer_device_address), ("storageBuffer8BitAccess", f12.storage_buffer8_bit_access),
        ("shaderInt8", f12.shader_int8), ("shaderFloat16", f12.shader_float16), ("vulkanMemoryModel", f12.vulkan_memory_model),
        ("vulkanMemoryModelDeviceScope", f12.vulkan_memory_model_device_scope),
        ("subgroupSizeControl", f13.subgroup_size_control), ("computeFullSubgroups", f13.compute_full_subgroups),
        ("shaderIntegerDotProduct", f13.shader_integer_dot_product),
    ].into_iter().filter(|f| f.1 == vk::FALSE).map(|f| f.0).collect();
    (!missing.is_empty()).then(|| format!("missing {}", missing.join(", ")))
}

/// Feature chain for querying (all false) or enabling (filled by the caller).
fn features<'a>(f11: &'a mut vk::PhysicalDeviceVulkan11Features<'static>, f12: &'a mut vk::PhysicalDeviceVulkan12Features<'static>,
                f13: &'a mut vk::PhysicalDeviceVulkan13Features<'static>) -> vk::PhysicalDeviceFeatures2<'a> {
    vk::PhysicalDeviceFeatures2::default().push_next(f11).push_next(f12).push_next(f13)
}

/// The first queue family with compute that has graphics too (`gfx`) or has none, else the first with compute.
fn compute_family(q: &[vk::QueueFamilyProperties], gfx: bool) -> Option<usize> {
    let has = |q: &vk::QueueFamilyProperties, f| q.queue_flags.contains(f);
    q.iter().position(|q| has(q, vk::QueueFlags::COMPUTE) && has(q, vk::QueueFlags::GRAPHICS) == gfx)
        .or_else(|| q.iter().position(|q| has(q, vk::QueueFlags::COMPUTE)))
}

impl Vk {
    /// The usable GPU with index `device` (`backend::device_order`). Fails with "Vulkan init" (and the reasons) when there is none.
    pub fn new(device: usize) -> anyhow::Result<Vk> {
        let (kv_k_mode, kv_v_mode) = (crate::cuda::kv_k_mode(), crate::cuda::kv_v_mode());
        // ponytail: Vulkan turbo gave wrong text on Qwen3-4B (RTX 3060) and its hd 128 prefill needs 64000 B of shared
        // memory; refused until fixed, `STRATA_VK_TURBO=1` opens it for tests.
        let ready = |m: u32| m < 4 || m == 7;  // f16, q8, q4, q2 and q5
        ensure!((ready(kv_k_mode) && ready(kv_v_mode)) || std::env::var_os("STRATA_VK_TURBO").is_some(),
            "--kv turbo* is not ready on Vulkan yet; use the CUDA backend or --kv q8/q4/q5");
        ensure!(!(crate::cuda::kv_mode() > 0 && crate::cuda::llama_numerics()), "--llama-numerics requires --kv f16 for both keys and values");
        // RADV hides VK_AMD_device_coherent_memory on RDNA4 (RX 9000) unless this driconf option is set, and without
        // it the GPU caches the CPU expert mailbox: MoE combines miss the worker's answer and wait until they give up.
        // Mesa reads the option from the environment when the device is created; other drivers ignore it.
        if std::env::var_os("radv_device_coherent_memory").is_none() { unsafe { std::env::set_var("radv_device_coherent_memory", "true") } }
        let entry = unsafe { ash::Entry::load() }.context("Vulkan init")?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let instance = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None) }
            .context("Vulkan init")?;
        let mut usable = vec![];
        let mut why = vec![];
        for pd in unsafe { instance.enumerate_physical_devices() }.unwrap_or_default() {
            let p = unsafe { instance.get_physical_device_properties(pd) };
            let name = p.device_name_as_c_str().map_or("?".into(), |s| s.to_string_lossy().into_owned());
            match unusable(&instance, pd) { None => usable.push((pd, name, p.device_type)), Some(w) => why.push(format!("{name}: {w}")) }
        }
        // Discrete GPUs first (stable), so device 0 is the dedicated card, not an integrated GPU that comes first in the driver's list.
        usable.sort_by_key(|u| match u.2 { vk::PhysicalDeviceType::DISCRETE_GPU => 0, vk::PhysicalDeviceType::INTEGRATED_GPU => 1, _ => 2 });
        let usable: Vec<_> = usable.into_iter().map(|u| (u.0, u.1)).collect();
        // `device` counts as CUDA does where CUDA knows the cards, so that an index is the same card on both backends:
        // CUDA puts the fastest card first and Vulkan does not, so device 1 of a run that fell back from CUDA to
        // Vulkan for that device only was the card device 0 already ran on.
        let ids: Vec<_> = usable.iter().map(|u| {
            let mut id = vk::PhysicalDeviceIDProperties::default();
            unsafe { instance.get_physical_device_properties2(u.0, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut id)) };
            id.device_uuid
        }).collect();
        let pick = crate::backend::device_order(&crate::cuda::device_uuids(), &ids).get(device).copied().flatten();
        let Some((pd, name)) = pick.map(|i| usable[i].clone()) else {
            unsafe { instance.destroy_instance(None) };
            return Err(anyhow!("no usable Vulkan device {device} ({} usable; {})", usable.len(), why.join("; "))).context("Vulkan init");
        };
        crate::say!("vulkan device {device}: {name}");
        // ponytail: the instance leaks if device setup below fails; it is a one-time startup error.
        let mut subgroups = vk::PhysicalDeviceSubgroupProperties::default();
        let mut sg = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let mut drv = vk::PhysicalDeviceDriverProperties::default();
        unsafe { instance.get_physical_device_properties2(pd, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut sg).push_next(&mut drv).push_next(&mut subgroups)) };
        let request_sg = sg.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE);
        let wave64 = sg.min_subgroup_size == 64;
        // A compute-only family (AMD's async compute rings) first: the graphics ring is the desktop's, and a long
        // prefill dispatch there holds the compositor's frames back. STRATA_VK_GFX_QUEUE=1 takes the graphics one, as
        // before. NVIDIA's driver always gets that one: on its compute-only family (550.163.01, GTX 1660 SUPER)
        // vkCmdBeginConditionalRenderingEXT crashes in a command buffer that used conditional rendering before it was
        // reset, and `submit` reuses them all that way.
        let qfp = unsafe { instance.get_physical_device_queue_family_properties(pd) };
        let gfx = drv.driver_id == vk::DriverId::NVIDIA_PROPRIETARY || std::env::var_os("STRATA_VK_GFX_QUEUE").is_some();
        let qf = compute_family(&qfp, gfx).context("no compute queue")? as u32;
        crate::detail!("vulkan: queue family {qf} ({:?})", qfp[qf as usize].queue_flags);
        let dexts = unsafe { instance.enumerate_device_extension_properties(pd) }?;
        let has = |n: &std::ffi::CStr| dexts.iter().any(|e| e.extension_name_as_c_str() == Ok(n));
        let ext_host = has(ash::ext::external_memory_host::NAME) && std::env::var_os("STRATA_VK_NO_HOST_IMPORT").is_none();
        let budget = has(ash::ext::memory_budget::NAME);
        let mut exts = if budget { vec![ash::ext::memory_budget::NAME.as_ptr()] } else { vec![] };
        if ext_host { exts.push(ash::ext::external_memory_host::NAME.as_ptr()); }
        // 16 x 16 x 16 f16 products summed in f32 and 16 x 16 x 32 int8 ones summed in int32, per subgroup: the
        // mma.sync shapes of the CUDA kernels.
        // AMD RDNA has the f16 shape but int8 only as 16 x 16 x 16, so its gemmi runs without them.
        let cm = ash::khr::cooperative_matrix::Instance::new(&entry, &instance);
        let props = if has(ash::khr::cooperative_matrix::NAME) { unsafe { cm.get_physical_device_cooperative_matrix_properties(pd) }
            .unwrap_or_default() } else { vec![] };
        let shape = |n, k, ab, cr| props.iter().any(|c| (c.m_size, c.n_size, c.k_size) == (n, n, k) && c.scope == vk::ScopeKHR::SUBGROUP
            && c.a_type == ab && c.b_type == ab && c.c_type == cr && c.result_type == cr);
        let coop = !wave64 && shape(16, 16, vk::ComponentTypeKHR::FLOAT16, vk::ComponentTypeKHR::FLOAT32)
            && std::env::var_os("STRATA_VK_NO_COOP").is_none();  // STRATA_VK_NO_COOP: run the kernels for devices without them
        // Opt-in: the staged 8x8 cooperative path measured slower than gemm_f_mm on M1 (17.1 vs 20.5 tok/s
        // prefill at pp32), so it stays testable with STRATA_VK_COOP_A8=1 but off by default.
        let coop8 = !coop && !wave64 && shape(8, 8, vk::ComponentTypeKHR::FLOAT16, vk::ComponentTypeKHR::FLOAT32)
            && std::env::var_os("STRATA_VK_COOP_A8").is_some();
        let coop_i8 = if !coop || std::env::var_os("STRATA_VK_NO_COOP_I8").is_some() { 0 }
            else if shape(16, 32, vk::ComponentTypeKHR::SINT8, vk::ComponentTypeKHR::SINT32) { 32 }
            else if shape(16, 16, vk::ComponentTypeKHR::SINT8, vk::ComponentTypeKHR::SINT32) { 16 }
            else { 0 };
        // Without int8 cooperative matrices the int8 GEMM (gemmi_dp) sums with dotPacked4x8EXT. A device without a
        // 4 x int8 dot instruction (Vega 10 / gfx900: it came with gfx906) has the driver emulate it. The AMD
        // proprietary driver does that so slowly that its float GEMM is 11x faster there (issue #133: prefill 30 vs
        // 340 tok/s on a Vega 56), so gemm_raw takes gemm_f_dp, as llama.cpp does. RADV keeps gemmi_dp there, as before
        // 1.4.2: since gemm_f_dp became the default, a Vega 64 hangs in long agentic runs (issue #148). STRATA_VK_DP4=0
        // or 1 overrides the choice.
        let mut idp = vk::PhysicalDeviceShaderIntegerDotProductProperties::default();
        unsafe { instance.get_physical_device_properties2(pd, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut idp)) };
        let dp4 = match std::env::var("STRATA_VK_DP4").ok().as_deref() {
            Some("0") => false,
            Some(_) => true,
            None => idp.integer_dot_product4x8_bit_packed_signed_accelerated != 0 || drv.driver_id == vk::DriverId::MESA_RADV,
        };
        // The tiled fallback needs a 1024-thread workgroup and 32 KB of shared memory (see attn_prefill_tile.comp).
        let dev_props = unsafe { instance.get_physical_device_properties(pd) };
        let limits = dev_props.limits;
        let igpu = dev_props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU;
        let apple = dev_props.vendor_id == 0x106b;
        let direct_readback = apple && igpu && tune_flag("STRATA_VK_DIRECT_READBACK", true);
        let single_top1 = direct_readback && tune_flag("STRATA_VK_SINGLE_TOP1", true);
        // Borealis treats exactly 1.0 as a keep-longer hint. Limit the experiment
        // to the small, repeatedly read quantization tables.
        let mut priority = vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default();
        if apple && igpu && tune_flag("STRATA_VK_KEEP_TABLES", false) && has(ash::ext::memory_priority::NAME) {
            unsafe { instance.get_physical_device_features2(pd, &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut priority)) };
        }
        let keep_tables = priority.memory_priority == vk::TRUE;
        if keep_tables { exts.push(ash::ext::memory_priority::NAME.as_ptr()); }
        let mut zero = ZeroInitFeatures {
            s_type: vk::StructureType::from_raw(1_000_620_000),
            p_next: std::ptr::null_mut(),
            enabled: vk::FALSE,
        };
        let zero_ext = c"VK_EXT_zero_initialize_device_memory";
        if apple && igpu && tune_flag("STRATA_VK_ZERO_ALLOC", true) && has(zero_ext) {
            unsafe { instance.get_physical_device_features2(pd, &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut zero)) };
        }
        let zero_alloc = zero.enabled == vk::TRUE;
        if zero_alloc { exts.push(zero_ext.as_ptr()); }
        if apple { crate::detail!("vulkan: direct readback {direct_readback}, single top-1 {single_top1}, zeroed allocations {zero_alloc}, prioritize IQ tables {keep_tables}"); }
        let host_align = if ext_host {
            let mut hp = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
            unsafe { instance.get_physical_device_properties2(pd, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut hp)) };
            (hp.min_imported_host_pointer_alignment as usize).max(4096)
        } else { 0 };
        crate::detail!("vulkan: VK_EXT_external_memory_host={} minImportedHostPointerAlignment={}", ext_host, host_align);
        // shaderFloat64: the kernels that use double have FP64-free variants (`SPV_NOFP64`), taken when the device has none
        // (Intel Arc) or with STRATA_VK_NO_FP64 set, to try them on a device that does.
        let fp64 = std::env::var_os("STRATA_VK_NO_FP64").is_none() && {
            let mut f = vk::PhysicalDeviceFeatures2::default();
            unsafe { instance.get_physical_device_features2(pd, &mut f) };
            f.features.shader_float64 == vk::TRUE
        };
        let name_up = name.to_ascii_uppercase();
        let gfx11 = dev_props.vendor_id == 0x1002 && (igpu || (coop && coop_i8 != 32)
            || ["GFX11", "STRIX", "PHOENIX", "KRACKAN", "NAVI3", "RADEON 8", "RADEON 7", "RX 7"]
                .iter().any(|k| name_up.contains(k)));
        let dp_tile = !coop && limits.max_compute_work_group_invocations >= 1024 && limits.max_compute_shared_memory_size >= 32 << 10
            && std::env::var_os("STRATA_VK_DP_OLD").is_none();
        if coop || coop8 { exts.push(ash::khr::cooperative_matrix::NAME.as_ptr()) }
        let mut fdc = vk::PhysicalDeviceCoherentMemoryFeaturesAMD::default();
        let amd_coherent = has(ash::amd::device_coherent_memory::NAME) && {
            unsafe { instance.get_physical_device_features2(pd, &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut fdc)) };
            fdc.device_coherent_memory == vk::TRUE
        };
        if amd_coherent { exts.push(ash::amd::device_coherent_memory::NAME.as_ptr()) }
        let amd_plain = !amd_coherent && unsafe { instance.get_physical_device_properties(pd) }.vendor_id == 0x1002;
        if amd_plain { crate::say!("warning: this AMD GPU has no VK_AMD_device_coherent_memory; experts on the CPU will make decode slow (the GPU \
            does not see the CPU worker's answers in time)"); }
        let mut fcr = vk::PhysicalDeviceConditionalRenderingFeaturesEXT::default();
        let cond = has(ash::ext::conditional_rendering::NAME) && std::env::var_os("STRATA_VK_NO_COND").is_none() && {
            unsafe { instance.get_physical_device_features2(pd, &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut fcr)) };
            fcr.conditional_rendering == vk::TRUE
        };
        if cond { exts.push(ash::ext::conditional_rendering::NAME.as_ptr()) }
        let mut fcr = vk::PhysicalDeviceConditionalRenderingFeaturesEXT::default().conditional_rendering(true);
        let mut frob = vk::PhysicalDevicePipelineRobustnessFeaturesEXT::default();
        let no_robust = name.contains("Apple") && has(ash::ext::pipeline_robustness::NAME) && std::env::var_os("STRATA_VK_ROBUST").is_none() && {
            unsafe { instance.get_physical_device_features2(pd, &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut frob)) };
            frob.pipeline_robustness == vk::TRUE
        };
        if no_robust { exts.push(ash::ext::pipeline_robustness::NAME.as_ptr()) }
        let mut frob = vk::PhysicalDevicePipelineRobustnessFeaturesEXT::default().pipeline_robustness(true);
        let stats = std::env::var_os("STRATA_VK_STATS").is_some() && has(ash::khr::pipeline_executable_properties::NAME);
        if stats { exts.push(ash::khr::pipeline_executable_properties::NAME.as_ptr()) }
        let mut fstats = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default().pipeline_executable_info(true);
        let mut fcoop = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true);
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true)
            .storage_buffer8_bit_access(true).timeline_semaphore(true).shader_int8(true).shader_float16(true).vulkan_memory_model(true).vulkan_memory_model_device_scope(true);
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default().subgroup_size_control(true).compute_full_subgroups(true)
            .shader_integer_dot_product(true);
        let mut f = features(&mut f11, &mut f12, &mut f13);
        f.features.shader_int16 = vk::TRUE;
        f.features.shader_int64 = vk::TRUE;
        f.features.shader_float64 = if fp64 { vk::TRUE } else { vk::FALSE };
        if keep_tables { f = f.push_next(&mut priority) }
        if zero_alloc { f = f.push_next(&mut zero) }
        if coop || coop8 { f = f.push_next(&mut fcoop) }
        if stats { f = f.push_next(&mut fstats) }
        if amd_coherent { f = f.push_next(&mut fdc) }
        if cond { f = f.push_next(&mut fcr) }
        if no_robust { f = f.push_next(&mut frob) }
        let prio = [1.0];
        // On Apple Borealis AGX (UMA), creating a separate transfer queue forces every buffer into
        // VK_SHARING_MODE_CONCURRENT, which measured 18.1% slower for copies (271.3 vs 331.2 GB/s)
        // and ~3-4% slower end-to-end on NemoChonk Q3 (40.27-40.87 vs 39.23-39.53 tok/s).
        // Default to EXCLUSIVE buffers on Apple iGPU; set STRATA_VK_TQ=1 to opt back into TQ.
        let use_tq = std::env::var_os("STRATA_VK_NO_TQ").is_none()
            && !(apple && igpu && std::env::var("STRATA_VK_TQ").as_deref() != Ok("1"));
        let tf = unsafe { instance.get_physical_device_queue_family_properties(pd) }.iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::TRANSFER) && !q.queue_flags.intersects(vk::QueueFlags::COMPUTE | vk::QueueFlags::GRAPHICS))
            .filter(|_| use_tq).map(|i| i as u32);
        // STRATA_VK_PRIORITY=low|medium|high: the compute queue's global priority, so a desktop on the same GPU stays
        // smooth (low). Without the driver extension it is ignored with a warning.
        let gp = std::env::var("STRATA_VK_PRIORITY").ok().and_then(|v| match v.as_str() {
            "low" => Some(vk::QueueGlobalPriorityKHR::LOW),
            "medium" => Some(vk::QueueGlobalPriorityKHR::MEDIUM),
            "high" => Some(vk::QueueGlobalPriorityKHR::HIGH),
            _ => { crate::say!("warning: STRATA_VK_PRIORITY={v} is not low, medium or high; ignored"); None }
        });
        let gp_ext = [ash::khr::global_priority::NAME, ash::ext::global_priority::NAME].into_iter().find(|n| has(n));
        if gp.is_some() && gp_ext.is_none() { crate::say!("warning: this driver has no queue priorities; STRATA_VK_PRIORITY ignored"); }
        let gp = gp.filter(|_| gp_ext.is_some());
        let mut gpi = vk::DeviceQueueGlobalPriorityCreateInfoKHR::default().global_priority(gp.unwrap_or(vk::QueueGlobalPriorityKHR::MEDIUM));
        let mut qi: Vec<_> = [qf].into_iter().chain(tf).map(|f| vk::DeviceQueueCreateInfo::default().queue_family_index(f).queue_priorities(&prio)).collect();
        let base_exts = exts.len();
        if let (Some(_), Some(n)) = (gp, gp_ext) { qi[0] = qi[0].push_next(&mut gpi); exts.push(n.as_ptr()); }
        let mut dev = unsafe { instance.create_device(pd, &vk::DeviceCreateInfo::default().queue_create_infos(&qi)
            .enabled_extension_names(&exts).push_next(&mut f), None) };
        if gp.is_some() && dev.is_err() {
            // High priority may need privileges (VK_ERROR_NOT_PERMITTED): the default queue then.
            crate::say!("warning: the driver refused STRATA_VK_PRIORITY ({:?}); default priority", dev.as_ref().err().unwrap());
            qi[0] = vk::DeviceQueueCreateInfo::default().queue_family_index(qf).queue_priorities(&prio);
            exts.truncate(base_exts);
            dev = unsafe { instance.create_device(pd, &vk::DeviceCreateInfo::default().queue_create_infos(&qi)
                .enabled_extension_names(&exts).push_next(&mut f), None) };
        }
        let dev = dev.with_context(|| format!("create device {name}"))?;
        let queue = unsafe { dev.get_device_queue(qf, 0) };
        let tq = tf.map(|f| unsafe { dev.get_device_queue(f, 0) });
        let tpool = unsafe { dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(tf.unwrap_or(qf)), None) }?;
        let mut sti = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let csem = unsafe { dev.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut sti), None) }?;
        let tsem = unsafe { dev.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut sti), None) }?;
        let mem = unsafe { instance.get_physical_device_memory_properties(pd) };
        // Workgroup shared memory of a pipeline may not exceed this. Volta has 48 KB: gemmi_dp's KS = 16
        // specialization needs exactly 49152 (the 49168-byte request of the pre-fix gemmi_dp crossed it and lost the
        // device with Xid 13). STRATA_VK_SMEM_LIMIT pretends the device reports another value, so a test can exercise
        // the refusal without a doctored shader.
        let mut smem_limit = unsafe { instance.get_physical_device_properties(pd) }.limits.max_compute_shared_memory_size;
        // The AMD proprietary driver on Windows reports 32768 on RDNA3/4 cards (cooperative matrices) and on GCN (Vega,
        // issue #133), which really have 64 KB (issue #20; vulkaninfo agrees with the driver, Linux RADV reports 65536).
        // No kernel needs more than 49152.
        let mut drv = vk::PhysicalDeviceDriverProperties::default();
        unsafe { instance.get_physical_device_properties2(pd, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut drv)) };
        if drv.driver_id == vk::DriverId::AMD_PROPRIETARY && smem_limit == 32768 { smem_limit = 49152; }
        if let Ok(v) = std::env::var("STRATA_VK_SMEM_LIMIT") { smem_limit = v.parse().context("STRATA_VK_SMEM_LIMIT")?; }
        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(qf);
        let pool = unsafe { dev.create_command_pool(&pool_info, None) }?;
        let gpool = unsafe { dev.create_command_pool(&pool_info, None) }?;
        let fence = unsafe { dev.create_fence(&vk::FenceCreateInfo::default(), None) }?;
        let pc = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(128)];
        let layout = unsafe { dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pc), None) }?;
        let st = State { pool, spare: vec![], used: vec![], queued: vec![], cur: None, cond: None, no_cond: false, need_cond: false, stalled: false, busy: false, gpool, graphs: HashMap::new(), rec: None, batch: false, packed_x: None, dirty_xfer: true, force_sync: std::env::var_os("STRATA_VK_FORCE_SYNC").is_some(), beside: false, tpool, tcur: None,
            tspare: vec![], tused: vec![], tbytes: 0, tstart: 0, tring: Default::default(), cstaged: false, cval: 0, tval: 0, bwait: 0, twait: 0, tlag: 0, cwait: 0,
            pipes: HashMap::new(), fence, staging: Default::default(), map: 0, staged: 0, ops: 0, copied: (0, 0), bufs: BTreeMap::new(), readbacks: BTreeMap::new(), err: Default::default(),
            stage_prof: crate::backend::profile_stages(),
            prof: if std::env::var_os("STRATA_VK_PROF").is_some() { Some((unsafe { dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(65536), None) }?, vec![], HashMap::new())) } else { None }, step_pos: None, nemo_split: None, nemo_idx_filter: None };
        let cr = cond.then(|| ash::ext::conditional_rendering::Device::new(&instance, &dev));
        let ts_period = limits.timestamp_period;
        let rcp_d = dev_props.vendor_id == 0x1002;
        let intel = dev_props.vendor_id == 0x8086;
        let gemv_wgs = if intel { 128 } else { 0 };
        // On Apple/Borealis without the 16x16x16 path the small per-invocation tile (gemm_f_mm / gemmi_mm) is
        // faster than the subgroup fallback: measured 20 -> 27 tok/s prefill on NemoChonk Q3, M1 Max.
        let mm = tune_flag("STRATA_VK_MM", intel || dev_props.vendor_id == 0x106b)
            && limits.max_compute_work_group_invocations >= 512;
        let has_sg = |n: u32| (sg.min_subgroup_size..=sg.max_subgroup_size).contains(&n);
        let mm_sg = if intel && sg.min_subgroup_size <= 8 { 8 } else { 32 };  // Intel: the smallest size, as llama.cpp
        let delta_sg = if intel && has_sg(16) { 16 } else { 32 };  // Intel Xe spills at SIMD32 (as llama.cpp's gated delta net scan notes)
        let delta_nc = if intel { 2 } else { 4 };  // Intel: 128 GRF per lane at SIMD32
        let gqa1 = rcp_d && drv.driver_id != vk::DriverId::MESA_RADV && std::env::var_os("STRATA_ATT_GQA_MIN").is_none();
        let drm = if cfg!(target_os = "linux") && dev_props.vendor_id == 0x1002 && dev_props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU {
            drm_device(dev_props.vendor_id, dev_props.device_id, std::path::Path::new("/sys/class/drm"))
        } else { None };
        let nemo_wg512 = limits.max_compute_work_group_invocations >= 512 && limits.max_compute_work_group_size[0] >= 512;
        let nemo_smem = |names: &[&str]| names.iter().map(|k| spv_smem::shared_bytes(k, &[], 0).unwrap_or(u32::MAX)).max().unwrap_or(u32::MAX);
        // The baseline sparse/dense attention kernels, the selector and the sparse-only fallbacks
        // used by `nemo_attn_chunk_dev` gate the device attention path (`nemo_sparse_ok`).
        let nemo_attn_smem = nemo_smem(&["nemo_attn", "nemo_attn_f16", "nemo_attn_rows", "nemo_attend",
            "nemo_attend_f16", "nemo_attn_chunk", "nemo_attn_chunk_f16", "nemo_select"]);
        let nemo_attn_fast_smem = nemo_smem(&["nemo_attend_fast", "nemo_attend_fast_f16"]);
        let nemo_attend2_smem = nemo_smem(&["nemo_attend2", "nemo_attend2_f16"]);
        let nemo_attend_split_smem = nemo_smem(&["nemo_attend_split_f16", "nemo_attend_combine"]);
        // `nemo_select_wide` has its own `nemo_wide` gate below (1024-thread workgroups, subgroup 32).
        let nemo_select_wide_smem = nemo_smem(&["nemo_select_wide"]);
        let nemo_rows = tune_flag("STRATA_VK_NEMO_ROWS", dev_props.vendor_id == 0x106b);
        let check_nemo_rows = std::env::var("STRATA_VK_NEMO_ROWS").as_deref() == Ok("check");
        let nemo_wide = tune_flag("STRATA_VK_NEMO_WIDE", dev_props.vendor_id == 0x106b)
            && !wave64 && limits.max_compute_work_group_invocations >= 1024
            && limits.max_compute_work_group_size[0] >= 1024 && smem_limit >= nemo_select_wide_smem;
        let nemo_score_tile = tune_flag("STRATA_VK_NEMO_SCORE_TILE", dev_props.vendor_id == 0x106b);
        let nemo_bound = apple && nemo_wide && smem_limit >= nemo_smem(&["nemo_select_bound"])
            && subgroups.supported_operations.contains(vk::SubgroupFeatureFlags::BALLOT);
        let nemo_verify2 = apple && std::env::var("STRATA_VK_NEMO_VERIFY2").as_deref() != Ok("0");
        let nemo_index_cm = apple && coop8 && nemo_wg512 && smem_limit >= nemo_smem(&["nemo_scores_cm_f16"])
            && std::env::var("STRATA_VK_NEMO_INDEX_CM").as_deref() == Ok("1");
        let inner = Inner { single_top1, keep_tables, zero_alloc, direct_readback, nemo_score_tile, nemo_wide, nemo_bound, nemo_index_cm, nemo_verify2, nemo_rows, nemo_wg512, nemo_attn_smem, nemo_attn_fast_smem, nemo_attend2_smem, nemo_attend_split_smem, check_nemo_rows, timeline: Arc::new(()), _entry: entry, instance, pd, dev, queue, tq, qfs: [qf, tf.unwrap_or(qf)], csem, tsem, mem, budget, drm, freed: Default::default(), margin: Default::default(), igpu, gfx11, wave64, request_sg, rcp_d, delta_nc, mm, mm_sg, delta_sg, gemv_wgs, fp64, gqa1, coop, coop8, dp_tile, coop_i8, dp4, amd_coherent, amd_plain, cr, llama: crate::cuda::llama_numerics() as u32, kv_k_mode, kv_v_mode, smem_limit, ts_period, stats, no_robust, apple, layout, ext_host, host_align, host_maps: Mutex::new(Vec::new()), st: Mutex::new(st) };
        let (sb, sm, _) = inner.buffer(STAGING, HOST, false)?;
        let staging = (sb, sm);
        let map = unsafe { inner.dev.map_memory(staging.1, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) };
        let mut st = inner.st();
        st.staging = staging;
        st.map = map? as usize;
        // In mailbox memory: the GPU must see the host's give-up word (err[2]) at once, as it sees the worker's answers.
        let (b, m, _) = inner.buffer(12, if inner.amd_coherent { BAR_AMD } else { BAR }, false)?;
        let p = unsafe { inner.dev.map_memory(m, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }?;
        unsafe { (p as *mut [u32; 3]).write_volatile([0, 0, 0]) };
        st.err = (b, m, p as usize, unsafe { inner.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(b)) });
        drop(st);
        let mut v = Vk(
            Arc::new(inner),
            Buf::new(0, 0, ()),
            Buf::new(0, 0, ()),
            Mutex::new((Buf::new(0, 0, ()), None)),
            Mutex::new((Buf::new(0, 0, ()), None)),
            Default::default(),
            Default::default(),
            Default::default(),
        );
        v.1 = v.buf(XQ, DEVICE)?.0;
        v.4.lock().unwrap().0 = v.alloc(1 << 20)?;
        // Shared, immutable zero expert IDs for dense views of repacked experts.
        let mut t = iq_tables().0;
        t.resize(t.len().next_multiple_of(16) + 4 * crate::cpu_worker::TMAX, 0);
        v.2 = v.buf_with_priority(t.len(), DEVICE, v.0.keep_tables)?.0;
        v.htod(&t, &v.2, 0)?;
        if v.0.cr.is_some() && !v.cond_test()? {
            v.0.st().no_cond = true;
            crate::say!("note: Vulkan conditional rendering failed its self-test; a CPU expert worker that is slow on \
                a layer will be an error");
        }
        // One line with what the device has, so a pasted bug report shows it.
        let mut drv = vk::PhysicalDeviceDriverProperties::default();
        unsafe { v.0.instance.get_physical_device_properties2(v.0.pd, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut drv)) };
        let s = |c: &[std::ffi::c_char]| unsafe { std::ffi::CStr::from_ptr(c.as_ptr()) }.to_string_lossy().into_owned();
        let yn = |b: bool| if b { "yes" } else { "no" };
        let amd = if v.0.amd_plain || v.0.amd_coherent { format!(", device-coherent memory {}", yn(v.0.amd_coherent)) } else { String::new() };
        let f16_s = if v.0.coop { "yes (16x16x16)" } else if v.0.coop8 { "yes (8x8x8)" } else { "no" };
        let i8_s = match v.0.coop_i8 { 32 => "yes (16x16x32)", 16 => "yes (16x16x16)", _ => "no" };
        let igpu_s = if v.0.igpu { ", iGPU unified" } else { "" };
        crate::detail!("vulkan: {name} ({} {}){amd}{igpu_s}, cooperative matrix f16 {f16_s} int8 {i8_s}, int8 dot product {}, conditional rendering {}, maxComputeSharedMemorySize {}",
            s(&drv.driver_name), s(&drv.driver_info), yn(v.0.dp4), yn(v.0.cr.is_some() && !v.0.st().no_cond), v.0.smem_limit);
        if !v.0.coop { crate::detail!("vulkan: prefill attention: {} (no 16x16x16 path)", if v.0.dp_tile { "tiled" } else { "per-query" }); }
        Ok(v)
    }

    /// Whether conditional rendering skips dispatches after a nonzero error word and runs them after a zero one.
    fn cond_test(&self) -> anyhow::Result<bool> {
        let (mk, p) = self.buf(16, HOST)?;
        let p = p.cast::<f32>();
        unsafe { p.write_volatile(1.0) };
        let (one, err) = (mk.addr(), self.0.st().err.3);
        self.add(err, one, 1)?;  // err = bits of 1.0, nonzero
        self.0.skip_rest(&mut self.0.st())?;
        self.add(one + 4, one, 1)?;
        self.sync()?;
        let stalled = self.stalled();
        let skipped = unsafe { p.add(1).read_volatile() } == 0.0 && stalled;
        self.0.skip_rest(&mut self.0.st())?;
        self.add(one + 8, one, 1)?;
        self.sync()?;
        Ok(skipped && unsafe { p.add(2).read_volatile() } == 1.0 && !self.stalled())
    }
}

// Adapted from Andrey Svininykh's #472 (6354065e).
// Only submitted signals are safe to wait on during recovery.
fn submit_signal(value: &mut u64, submit: impl FnOnce(u64) -> Result<(), vk::Result>) -> Result<(), vk::Result> {
    let next = value.checked_add(1).ok_or(vk::Result::ERROR_TOO_MANY_OBJECTS)?;
    submit(next)?;
    *value = next;
    Ok(())
}

#[test]
fn failed_submit_preserves_last_waitable_signal() {
    let mut value = 7;
    let result = submit_signal(&mut value, |signal| {
        assert_eq!(signal, 8);
        Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
    });
    assert!(result.is_err());
    assert_eq!(value, 7);
    submit_signal(&mut value, |signal| { assert_eq!(signal, 8); Ok(()) }).unwrap();
    assert_eq!(value, 8);
}

fn check_readback(graph: bool, batch: bool, beside: bool, pending: bool) -> anyhow::Result<()> {
    ensure!(!graph && !batch && !beside, "host readback inside a graph, batch or beside operation");
    ensure!(pending, "host readback requires pending compute work");
    Ok(())
}

/// Enable file-backed host imports on Apple Linux via Mesa's per-option override.
/// Embedders can set hk_host_memory_read_only=true in the launching environment.
/// Respect explicit driver configuration and the original opt-out. No temporary
/// drirc files, process exit handlers or environment changes during Vulkan init.
///
/// # Safety
/// Call only at single-threaded process startup, before other threads or libraries
/// can access the environment.
pub unsafe fn configure_apple_host_imports_at_startup() {
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    if std::env::var_os("hk_host_memory_read_only").is_none()
        && std::env::var_os("DRIRC_CONFIGDIR").is_none()
        && std::env::var("STRATA_NEMO_RO_DRIRC").as_deref() != Ok("0")
        && std::fs::read("/proc/device-tree/compatible").is_ok_and(|v| v.starts_with(b"apple,"))
    {
        // SAFETY: required by the caller contract above.
        unsafe { std::env::set_var("hk_host_memory_read_only", "true"); }
    }
}

impl Inner {
    fn st(&self) -> MutexGuard<'_, State> { self.st.lock().unwrap_or_else(|e| e.into_inner()) }

    /// Import host pages into the device address space (`VK_EXT_external_memory_host`) and return the device address
    /// of `data`'s first byte. None when the extension is off or `data` partly overlaps an existing import.
    /// `read_only` creates the external buffer without write-capable usage bits (`TRANSFER_DST`,
    /// conditional rendering) so drivers that distinguish read-only imports (Mesa `hk_host_memory_read_only`)
    /// can keep the pages file-backed clean instead of copy-on-write.
    fn heap_stats(&self) -> (u64, u64, u64) {
        let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut p = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut b);
        unsafe { self.instance.get_physical_device_memory_properties2(self.pd, &mut p) };
        (p.memory_properties.memory_heaps[0].size, b.heap_budget[0], b.heap_usage[0])
    }

    fn host_import(&self, data: &[u8], read_only: bool) -> anyhow::Result<Option<u64>> {
        if !self.ext_host || data.is_empty() { return Ok(None); }
        let (a, e) = (data.as_ptr() as usize, data.as_ptr() as usize + data.len());
        {
            let maps = self.host_maps.lock().unwrap_or_else(|x| x.into_inner());
            for m in maps.iter() {
                if m.base <= a && e <= m.end { return Ok(Some(m.addr + (a - m.base) as u64)); }
                if a < m.end && m.base < e { return Ok(None); } // a partial overlap: the caller should merge ranges first
            }
        }
        let align = self.host_align.max(1);
        let base = a & !(align - 1);
        let end = (e + align - 1) & !(align - 1);
        let size = end - base;
        let ext = ash::ext::external_memory_host::Device::new(&self.instance, &self.dev);
        let mut hp = vk::MemoryHostPointerPropertiesEXT::default();
        let r = unsafe {
            (ext.fp().get_memory_host_pointer_properties_ext)(
                ext.device(), vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
                base as *const std::ffi::c_void, &mut hp)
        };
        if r != vk::Result::SUCCESS || hp.memory_type_bits == 0 {
            crate::say!("vulkan: host import of {} MiB failed: memory host pointer properties {:?}, memoryTypeBits {:#x}", size >> 20, r, hp.memory_type_bits);
            return Ok(None);
        }
        let mut usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        if !read_only {
            usage |= vk::BufferUsageFlags::TRANSFER_DST
                | if self.cr.is_some() { vk::BufferUsageFlags::CONDITIONAL_RENDERING_EXT } else { vk::BufferUsageFlags::empty() };
        }
        let mut ext_buf = vk::ExternalMemoryBufferCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
        let mut bi = vk::BufferCreateInfo::default().size(size as u64).usage(usage).push_next(&mut ext_buf);
        if self.tq.is_some() { bi = bi.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&self.qfs); }
        let buf = unsafe { self.dev.create_buffer(&bi, None) }?;
        let req = unsafe { self.dev.get_buffer_memory_requirements(buf) };
        let mut chosen = Vec::new();
        for i in 0..self.mem.memory_type_count {
            if (req.memory_type_bits & hp.memory_type_bits & (1 << i)) == 0 { continue; }
            let prefer = self.mem.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);
            chosen.push((if prefer { 0 } else { 1 }, i));
        }
        chosen.sort();
        if chosen.is_empty() {
            unsafe { self.dev.destroy_buffer(buf, None) };
            crate::say!("vulkan: host import of {} MiB failed: no memory type (buffer bits {:#x}, host bits {:#x})", size >> 20, req.memory_type_bits, hp.memory_type_bits);
            return Ok(None);
        }
        let mut last = None;
        let mut mem_ok = None;
        let mut idx_ok = 0;
        for &(_, idx) in &chosen {
            // The imported buffer is read through buffer references, so the allocation must carry
            // DEVICE_ADDRESS. Never retry without it: a zero/undefined device address is unsafe.
            let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mut imp = vk::ImportMemoryHostPointerInfoEXT::default()
                .handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT)
                .host_pointer(base as *mut std::ffi::c_void);
            let mut ai = vk::MemoryAllocateInfo::default().allocation_size(size as u64).memory_type_index(idx);
            ai = ai.push_next(&mut imp);
            ai = ai.push_next(&mut flags);
            match unsafe { self.dev.allocate_memory(&ai, None) } {
                Ok(m) => { mem_ok = Some(m); idx_ok = idx; break; }
                Err(e) => last = Some(e),
            }
        }
        let Some(mem) = mem_ok else {
            unsafe { self.dev.destroy_buffer(buf, None) };
            let (hs, hb, hu) = self.heap_stats();
            crate::say!("vulkan: host import of {} MiB failed: allocate_memory {:?} (base {:#x}, align {}, size {}, req {}; heap size {} MiB budget {} MiB usage {} MiB)",
                size >> 20, last.unwrap_or(vk::Result::ERROR_OUT_OF_HOST_MEMORY), base, align, size, req.size, hs >> 20, hb >> 20, hu >> 20);
            return Ok(None);
        };
        let _idx = idx_ok;
        if let Err(err) = unsafe { self.dev.bind_buffer_memory(buf, mem, 0) } {
            unsafe { self.dev.destroy_buffer(buf, None); self.dev.free_memory(mem, None) };
            return Err(err.into());
        }
        let addr = unsafe { self.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) };
        if addr == 0 {
            unsafe { self.dev.destroy_buffer(buf, None); self.dev.free_memory(mem, None) };
            crate::say!("vulkan: host import of {} MiB failed: zero device address", size >> 20);
            return Ok(None);
        }
        self.host_maps.lock().unwrap_or_else(|x| x.into_inner()).push(HostMap { base, end, addr, buf, mem });
        crate::detail!("vulkan: imported {} MiB of host memory (device address {:#x})", size >> 20, addr);
        Ok(Some(addr + (a - base) as u64))
    }

    /// A buffer usable by kernels (device address) and copies, of at least `bytes`, in the first memory of `wants`
    /// (`DEVICE`, `HOST` or `BAR`) there is. Returns `(buffer, memory, memory_type_index)`.
    fn buffer(&self, bytes: usize, wants: &[vk::MemoryPropertyFlags], keep: bool) -> anyhow::Result<(vk::Buffer, vk::DeviceMemory, u32)> {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
            | vk::BufferUsageFlags::INDIRECT_BUFFER
            | if self.cr.is_some() { vk::BufferUsageFlags::CONDITIONAL_RENDERING_EXT } else { vk::BufferUsageFlags::empty() };
        let size = buffer_size(bytes);
        let mut bi = vk::BufferCreateInfo::default().size(size).usage(usage);
        if self.tq.is_some() { bi = bi.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&self.qfs); }
        let buf = unsafe { self.dev.create_buffer(&bi, None) }?;
        let req = unsafe { self.dev.get_buffer_memory_requirements(buf) };
        // Memory the GPU does not cache (AMD flags 0xc0) only when asked for: it would be slow for anything else.
        let ok = |f: vk::MemoryPropertyFlags, want| mem_type_ok(f, want, self.igpu);
        // On an iGPU, device-local and GTT heaps live in the same LPDDR: fall back to HOST if DEVICE heap is full.
        let candidates: Vec<vk::MemoryPropertyFlags> = if wants == DEVICE && self.igpu {
            wants.iter().chain(HOST.iter()).copied().collect()
        } else {
            wants.to_vec()
        };
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        // Borealis sets AGX_BO_ZERO_ON_REUSE for both fresh and cached BOs across all memory types
        // when VK_MEMORY_ALLOCATE_ZERO_INITIALIZE_BIT_EXT is passed, avoiding CPU memset/SLC churn.
        let zero_eligible = self.zero_alloc && (wants == DEVICE || wants == HOST || wants == &HOST[..1]);
        if zero_eligible { flags.flags |= ZERO_ALLOC; }
        // On UMA several preference masks can select the same failed type.
        let mut remaining = req.memory_type_bits;
        let mut last_err = anyhow::anyhow!("no matching memory type for {bytes} bytes");
        let mut mem_ok = None;
        'outer: for (cand_idx, &want) in candidates.iter().enumerate() {
            for i in 0..self.mem.memory_type_count {
                if remaining & (1 << i) != 0 && ok(self.mem.memory_types[i as usize].property_flags, want) {
                    remaining &= !(1 << i);
                    let mut priority = vk::MemoryPriorityAllocateInfoEXT::default().priority(1.0);
                    let mut info = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(i).push_next(&mut flags);
                    if keep { info = info.push_next(&mut priority); }
                    match unsafe { self.dev.allocate_memory(&info, None) } {
                        Ok(m) => {
                            if cand_idx > 0 {
                                crate::detail!("vulkan: {} bytes fell back to memory type {i} (flags {:?}, cand {cand_idx})",
                                    bytes, self.mem.memory_types[i as usize].property_flags);
                            }
                            mem_ok = Some((m, i));
                            break 'outer;
                        }
                        Err(e) => {
                            crate::detail!("vulkan: allocate {} bytes on type {i} failed: {e:?}", bytes);
                            last_err = anyhow::Error::from(e).context(format!("allocate {bytes} bytes"));
                        }
                    }
                }
            }
        }
        let (mem, mem_type) = match mem_ok {
            Some(m) => m,
            None => { unsafe { self.dev.destroy_buffer(buf, None) }; return Err(last_err); }
        };
        if let Err(e) = unsafe { self.dev.bind_buffer_memory(buf, mem, 0) } {
            unsafe { self.dev.destroy_buffer(buf, None); self.dev.free_memory(mem, None); }
            return Err(e.into());
        }
        Ok((buf, mem, mem_type))
    }

    /// Where ops record: the graph being recorded, else the open command buffer.
    fn cb(&self, st: &mut State) -> anyhow::Result<vk::CommandBuffer> {
        match st.rec { Some(c) => Ok(c), None => self.open_cb(st) }
    }

    /// The open command buffer, begun if needed.
    fn open_cb(&self, st: &mut State) -> anyhow::Result<vk::CommandBuffer> {
        st.ops += 1;
        if let Some(c) = st.cur { return Ok(c); }
        let c = match st.spare.pop() { Some(c) => c, None => unsafe { self.dev.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default().command_pool(st.pool).command_buffer_count(1)) }?[0] };
        unsafe { self.dev.begin_command_buffer(c, &vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)) }?;
        st.cur = Some(c);
        if st.need_cond { self.cond_on(st, c); }
        Ok(c)
    }

    /// Orders everything recorded so far before what follows (`HOST`: also before host reads).
    fn barrier(&self, cb: vk::CommandBuffer, host: bool) {
        let all = vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
        let (dst, dst_access) = if host { (vk::PipelineStageFlags::HOST, vk::AccessFlags::HOST_READ) } else {
            (all, vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE)
        };
        let m = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(dst_access);
        unsafe { self.dev.cmd_pipeline_barrier(cb, all, dst, vk::DependencyFlags::empty(), &[m], &[], &[]) }
    }

    /// Order the scheduler's writes before both compute shader reads and indirect dispatch command reads.
    fn barrier_compute_and_indirect(&self, cb: vk::CommandBuffer) {
        let m = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::INDIRECT_COMMAND_READ);
        unsafe {
            self.dev.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::DRAW_INDIRECT,
                vk::DependencyFlags::empty(),
                &[m],
                &[],
                &[],
            )
        }
    }

    /// Order the scheduler's command-buffer write before the indirect dispatch that reads it.
    fn barrier_indirect(&self, cb: vk::CommandBuffer) {
        let m = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::INDIRECT_COMMAND_READ);
        unsafe {
            self.dev.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::DRAW_INDIRECT,
                vk::DependencyFlags::empty(),
                &[m],
                &[],
                &[],
            )
        }
    }

    /// Compute-to-compute barrier only (no transfer stage stall). Safe when no transfer op ran since the last full barrier.
    fn barrier_compute(&self, cb: vk::CommandBuffer) {
        let m = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
        unsafe {
            self.dev.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[m],
                &[],
                &[],
            )
        }
    }

    /// After a MoE combine that may give up waiting for the CPU worker: the dispatches `cb` records next run only
    /// while the error word is 0, so nothing after a combine that gave up runs until the host has seen it (no-op
    /// without conditional rendering). Every compute command buffer starts this way too, for the submissions after.
    fn skip_rest(&self, st: &mut State) -> anyhow::Result<()> {
        st.need_cond = true;
        let cb = self.cb(st)?;
        self.end_cond(st, cb);
        self.cond_on(st, cb);
        Ok(())
    }

    fn cond_on(&self, st: &mut State, cb: vk::CommandBuffer) {
        let Some(cr) = self.cr.as_ref().filter(|_| !st.no_cond) else { return };
        let m = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::CONDITIONAL_RENDERING_READ_EXT);
        unsafe {
            self.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::CONDITIONAL_RENDERING_EXT,
                vk::DependencyFlags::empty(), &[m], &[], &[]);
            (cr.fp().cmd_begin_conditional_rendering_ext)(cb, &vk::ConditionalRenderingBeginInfoEXT::default().buffer(st.err.0)
                .flags(vk::ConditionalRenderingFlagsEXT::INVERTED));
        }
        st.cond = Some(cb);
    }

    /// End conditional rendering in `cb` if it is on there (before ending `cb`).
    fn end_cond(&self, st: &mut State, cb: vk::CommandBuffer) {
        if st.cond == Some(cb) {
            unsafe { (self.cr.as_ref().unwrap().fp().cmd_end_conditional_rendering_ext)(cb) };
            st.cond = None;
        }
    }

    /// Close `st.cur` if open and append it (plus `graph` if given) to `st.queued` in order.
    fn enqueue_cb(&self, st: &mut State, graph: Option<vk::CommandBuffer>) -> anyhow::Result<()> {
        if let Some(c) = st.cur.take() {
            st.copied.1 = 0;
            self.end_cond(st, c);
            unsafe { self.dev.end_command_buffer(c) }?;
            st.used.push(c);
            st.queued.push(c);
        }
        st.queued.extend(graph);
        Ok(())
    }

    /// Wait on the compute timeline semaphore without locking `State` (Vulkan `vkWaitSemaphores` is thread-safe).
    fn wait_signal(&self, signal: HostSignal) -> anyhow::Result<()> {
        ensure!(Arc::ptr_eq(&signal.timeline, &self.timeline), "host signal belongs to another timeline");
        let val = signal.value();
        unsafe {
            self.dev.wait_semaphores(
                &vk::SemaphoreWaitInfo::default().semaphores(&[self.csem]).values(&[val]),
                u64::MAX,
            )?;
        }
        Ok(())
    }

    /// Submit the open command buffer, then `graph`; with `wait`, wait for all submitted work.
    fn submit(&self, st: &mut State, graph: Option<vk::CommandBuffer>, wait: bool) -> anyhow::Result<()> {
        self.enqueue_cb(st, graph)?;
        let cbs = std::mem::take(&mut st.queued);
        if cbs.is_empty() && !(wait && st.busy) { return Ok(()); }
        let fence = if wait { st.fence } else { vk::Fence::null() };
        submit_signal(&mut st.cval, |signal| {
            let (wv, sv, ws, ss, wst) = ([st.twait], [signal], [self.tsem], [self.csem], [vk::PipelineStageFlags::ALL_COMMANDS]);
            let n = (st.twait > 0) as usize;
            let mut tl = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wv[..n]).signal_semaphore_values(&sv);
            let si = vk::SubmitInfo::default().command_buffers(&cbs).wait_semaphores(&ws[..n]).wait_dst_stage_mask(&wst[..n])
                .signal_semaphores(&ss).push_next(&mut tl);
            unsafe { self.dev.queue_submit(self.queue, &[si], fence) }
        })?;
        st.twait = 0;
        st.busy = true;
        if wait {
            // A fence also covers every earlier submission on the queue; the transfer queue's copies are waited too.
            // A MoE combine waiting for the CPU worker gives up after SPINS polls, but a poll can be slow enough (RADV)
            // for that to outlast the driver's job timeout (amdgpu: 10 s, then the device is lost). So after GIVE_UP
            // the host raises err[2] and a waiting combine gives up within 256 polls. Without conditional rendering
            // giving up is an error, so only near the timeout.
            let e = st.err.2 as *mut u32;
            let give_up = if self.cr.is_some() && !st.no_cond { GIVE_UP } else { 8 * GIVE_UP };
            let t0 = std::time::Instant::now();
            // A short round trip (a matvec of one token) ends before a sleeping thread would wake: poll first.
            while t0.elapsed() < SPIN && !unsafe { self.dev.get_fence_status(st.fence) }? { std::hint::spin_loop(); }
            loop {
                match unsafe { self.dev.wait_for_fences(&[st.fence], true, 20_000_000) } {
                    Err(vk::Result::TIMEOUT) => if t0.elapsed() >= give_up && !e.is_null() { unsafe { e.add(2).write_volatile(1) } },
                    r => break r?,
                }
            }
            if !e.is_null() { unsafe { e.add(2).write_volatile(0) } }
            unsafe {
                self.dev.reset_fences(&[st.fence])?;
                self.dev.reset_command_pool(st.pool, vk::CommandPoolResetFlags::empty())?;
                if st.tval > 0 {
                    self.dev.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&[self.tsem]).values(&[st.tval]), u64::MAX)?;
                    self.dev.reset_command_pool(st.tpool, vk::CommandPoolResetFlags::empty())?;
                    let t = std::mem::take(&mut st.tused);
                    st.tspare.extend(t);
                }
                st.tring.clear();
                st.cstaged = false;
                st.cwait = 0;
            }
            if let Some((qp, names, tot)) = &mut st.prof { if !names.is_empty() {
                let mut t = vec![0u64; if st.stage_prof { names.len() } else { 2 * names.len() }];
                unsafe { self.dev.get_query_pool_results(*qp, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) }?;
                for (i, n) in names.drain(..).enumerate() {
                    if st.stage_prof {
                        // Never bridge a sync or the gap between verify rounds.
                        if i > 0 && !n.is_empty() {
                            let e = tot.entry(n).or_default();
                            e.0 += t[i].saturating_sub(t[i - 1]);
                            e.1 += 1;
                        }
                        continue;
                    }
                    let e = tot.entry(n).or_default();
                    e.0 += t[2 * i + 1].saturating_sub(t[2 * i]);
                    e.1 += 1;
                    if i > 0 && t[2 * i] >= t[2 * i - 1] {
                        let g = tot.entry("_barrier_gap".to_string()).or_default();
                        g.0 += t[2 * i] - t[2 * i - 1];
                        g.1 += 1;
                    }
                }
            } }
            let used = std::mem::take(&mut st.used);
            st.spare.extend(used);
            st.busy = false;
            st.need_cond = false;
            st.staged = 0;
            if !e.is_null() { unsafe { e.add(1).write_volatile(0) }; }
            if !e.is_null() && unsafe { e.read_volatile() } != 0 {
                unsafe { e.write_volatile(0) };
                if self.cr.is_some() && !st.no_cond { st.stalled = true; return Ok(()); }
                anyhow::ensure!(!self.amd_plain, "moe_combine: the CPU expert worker did not answer in time. This AMD GPU \
                    has no VK_AMD_device_coherent_memory, which the CPU expert path needs; RADV hides it on RDNA4 \
                    (RX 9000) unless you set radv_device_coherent_memory=true in the environment");
                // Without conditional rendering the rest of the submission would run on a half-done layer.
                anyhow::bail!("moe_combine: the CPU expert worker did not answer in time, and without Vulkan conditional \
                    rendering the forward cannot resume");
            }
        }
        Ok(())
    }

    /// Submit and wait for everything queued.
    fn flush(&self, st: &mut State) -> anyhow::Result<()> {
        ensure!(st.rec.is_none(), "a host copy or sync while recording a graph");
        self.tsubmit(st)?;
        self.submit(st, None, true)
    }

    /// Submit the open transfer command buffer, after compute submit `bwait`.
    fn tsubmit(&self, st: &mut State) -> anyhow::Result<()> {
        let (Some(c), Some(q)) = (st.tcur.take(), self.tq) else { return Ok(()) };
        unsafe { self.dev.end_command_buffer(c) }?;
        st.tused.push(c);
        let (a, b) = (st.tstart, st.staged);
        st.tbytes = 0;
        submit_signal(&mut st.tval, |signal| {
            let (wv, sv, ws, ss, wst) = ([st.bwait], [signal], [self.csem], [self.tsem], [vk::PipelineStageFlags::TRANSFER]);
            let nw = (st.bwait > 0) as usize;
            let mut tl = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wv[..nw]).signal_semaphore_values(&sv);
            let cs = [c];
            let si = vk::SubmitInfo::default().command_buffers(&cs).wait_semaphores(&ws[..nw]).wait_dst_stage_mask(&wst[..nw])
                .signal_semaphores(&ss).push_next(&mut tl);
            unsafe { self.dev.queue_submit(q, &[si], vk::Fence::null()) }
        })?;
        st.tring.push_back((a, b, st.tval));
        st.busy = true;
        Ok(())
    }

    /// Wait for the transfer submits that read `staging` bytes `at .. at + n`.
    fn ring_wait(&self, st: &mut State, at: usize, n: usize) -> anyhow::Result<()> {
        if let Some(v) = st.tring.iter().filter(|r| r.0 < at + n && at < r.1).map(|r| r.2).max() {
            unsafe { self.dev.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&[self.tsem]).values(&[v]), u64::MAX) }?;
            st.tring.retain(|r| r.2 > v);
        }
        Ok(())
    }

    /// The open transfer command buffer, begun if needed.
    fn topen(&self, st: &mut State) -> anyhow::Result<vk::CommandBuffer> {
        if let Some(c) = st.tcur { return Ok(c); }
        st.tstart = st.staged;
        let c = match st.tspare.pop() { Some(c) => c, None => unsafe { self.dev.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default().command_pool(st.tpool).command_buffer_count(1)) }?[0] };
        unsafe { self.dev.begin_command_buffer(c, &vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)) }?;
        st.tcur = Some(c);
        Ok(c)
    }

    /// The pipeline of kernel `name` with specialization constants `spec` (ids 0, 1, ...), created on first use.
    fn pipeline(&self, st: &mut State, name: &'static str, spec: &[u32]) -> anyhow::Result<vk::Pipeline> {
        if let Some(&p) = st.pipes.get(&(name, spec.to_vec())) { return Ok(p); }
        let code: &[u8] = (if self.fp64 { None } else { SPV_NOFP64.iter().find(|s| s.0 == name) })
            .or_else(|| SPV.iter().find(|s| s.0 == name)).with_context(|| format!("no Vulkan kernel {name}"))?.1;
        // One choke point for Workgroup shared memory: the driver creates such a pipeline and faults at dispatch.
        spv_smem::check_shared_memory(name, spec, self.kv_k_mode, self.kv_v_mode, self.smem_limit)?;
        let words = ash::util::read_spv(&mut std::io::Cursor::new(code))?;
        let m = unsafe { self.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) }?;
        let n = spec.len() as u32;
        let entries: Vec<_> = (0..n).map(|i| vk::SpecializationMapEntry::default().constant_id(i).offset(4 * i).size(4))
            .chain([vk::SpecializationMapEntry::default().constant_id(15).offset(4 * n).size(4),
                    vk::SpecializationMapEntry::default().constant_id(16).offset(4 * n + 4).size(4),
                    vk::SpecializationMapEntry::default().constant_id(14).offset(4 * n + 8).size(4),
                    vk::SpecializationMapEntry::default().constant_id(13).offset(4 * n + 12).size(4)]).collect();
        let data: Vec<u8> = spec.iter().chain([&self.kv_k_mode, &self.kv_v_mode, &(self.wave64 as u32), &(self.rcp_d as u32)]).flat_map(|v| v.to_le_bytes()).collect();
        let si = vk::SpecializationInfo::default().map_entries(&entries).data(&data);
        let sgs = if name == "deltanet" && spec.len() > 3 { spec[3] } else if name == "gemmi_mm" || name == "gemm_f_mm" { self.mm_sg } else { 32 };
        let mut sub = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(sgs);
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main").specialization_info(&si);
        let stage = if self.wave64 { stage } else {
            let stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
            if self.request_sg { stage.push_next(&mut sub) } else { stage }
        };
        let mut rob = vk::PipelineRobustnessCreateInfoEXT::default()
            .storage_buffers(vk::PipelineRobustnessBufferBehaviorEXT::DISABLED)
            .uniform_buffers(vk::PipelineRobustnessBufferBehaviorEXT::DISABLED)
            .images(vk::PipelineRobustnessImageBehaviorEXT::DISABLED);
        let ci = vk::ComputePipelineCreateInfo::default().stage(stage).layout(self.layout)
            .flags(if self.stats { vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR } else { vk::PipelineCreateFlags::empty() });
        let is_matmul = name.starts_with("gemm_") || name.starts_with("gemv_") || name.starts_with("moe_gemv_") || name.starts_with("moe_gemm_");
        let ci = if self.no_robust && is_matmul { ci.push_next(&mut rob) } else { ci };
        let r = unsafe { self.dev.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None) };
        unsafe { self.dev.destroy_shader_module(m, None) };
        let p = r.map_err(|e| e.1).with_context(|| format!("create pipeline {name}"))?[0];
        if self.stats {
            let pe = ash::khr::pipeline_executable_properties::Device::new(&self.instance, &self.dev);
            let s = unsafe { pe.get_pipeline_executable_statistics(&vk::PipelineExecutableInfoKHR::default().pipeline(p)) }?;
            let v = s.iter().map(|s| format!("{} {}", s.name_as_c_str().map_or("?".into(), |n| n.to_string_lossy()), unsafe {
                match s.format { vk::PipelineExecutableStatisticFormatKHR::INT64 => s.value.i64.to_string(),
                    vk::PipelineExecutableStatisticFormatKHR::FLOAT64 => s.value.f64.to_string(), _ => s.value.u64.to_string() } }));
            eprintln!("vk stats {name} {spec:?}: {}", v.collect::<Vec<_>>().join(", "));
        }
        st.pipes.insert((name, spec.to_vec()), p);
        Ok(p)
    }
}

impl Vk {
    /// `step[0]` on the host, cached until a host copy writes that step buffer. Prefill reads it once per chunk to
    /// choose how much attention work one submit may hold.
    fn step_pos(&self, step: u64) -> anyhow::Result<usize> {
        let st = self.0.st();
        if let Some((a, p)) = st.step_pos { if a == step { return Ok(p); } }
        drop(st);
        let mut b = [0u8; 4];
        self.dtoh(&Buf::new(step, 4, ()), 0, &mut b)?;
        let p = i32::from_le_bytes(b).max(0) as usize;
        self.0.st().step_pos = Some((step, p));
        Ok(p)
    }
}

/// A push constant argument: pointers are u64, the rest 32-bit, each at its natural alignment (std430).
trait Arg { fn put(&self, v: &mut Vec<u8>); }
impl Arg for u64 { fn put(&self, v: &mut Vec<u8>) { v.resize(v.len().next_multiple_of(8), 0); v.extend(self.to_le_bytes()) } }
impl Arg for f64 { fn put(&self, v: &mut Vec<u8>) { v.resize(v.len().next_multiple_of(8), 0); v.extend(self.to_le_bytes()) } }
/// The RoPE frequency step `ts`: the f64 the kernels read as `double ts`, or, for the FP64-free variants (`vec2 ts`, same 8
/// bytes and alignment), that value as a float-float pair (hi, lo).
struct Ts(f64, bool);
impl Arg for Ts {
    fn put(&self, v: &mut Vec<u8>) {
        if self.1 { return self.0.put(v) }
        let (hi, lo) = (self.0 as f32, (self.0 - self.0 as f32 as f64) as f32);
        v.resize(v.len().next_multiple_of(8), 0);
        v.extend(hi.to_le_bytes());
        v.extend(lo.to_le_bytes());
    }
}
impl Arg for u32 { fn put(&self, v: &mut Vec<u8>) { v.extend(self.to_le_bytes()) } }
impl Arg for i32 { fn put(&self, v: &mut Vec<u8>) { v.extend(self.to_le_bytes()) } }
impl Arg for f32 { fn put(&self, v: &mut Vec<u8>) { v.extend(self.to_le_bytes()) } }

impl Vk {
    /// As the CUDA one: both kernels run, the step decides which one works, then attn_merge combines the splits (and
    /// writes out quantized into xq when not null).
    fn attn(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize, scale: f32, gq_min: i32, nt: usize, xq: u64, sel: u64, sst: usize, sink: u64, win: usize, kvt: u64, splits: usize) -> anyhow::Result<()> {
        ensure!([64, 128, 256, 512].contains(&hd), "attention head_dim {hd} unsupported (64, 128, 256 or 512)");
        let (per, pz) = ((hd / 32) as u32, (nh * splits * (hd + 2)) as u32);  // splits: of attn_decode_gqa
        if self.0.llama != 0 {  // one head per workgroup, merged as the attn_decode splits (empty ones weigh 0)
            self.run("attn_decode_llama", &[0, hd as u32], [nh * nt, ATT_SPLITS_1, 1], &[&q, &kc, &vc, &part, &step, &sel, &(sst as u32), &(nh as u32), &(nkv as u32), &scale, &pz, &(nt as u32), &(win as i32)])?;
            return self.run("attn_merge", &[], [nh, 1, nt], &[&part, &qg, &out, &step, &(hd as u32), &(ATT_SPLITS as u32), &(ATT_SPLITS_1 as u32), &i32::MAX, &0u64, &sink]);
        }
        // gqa1: the one-head-per-block kernel at every position, the one tested clean on that driver.
        let gq_min = if self.0.gqa1 { i32::MAX } else { gq_min };
        let g = [8, 4, 2, 1].into_iter().find(|&g| (nh / nkv) % g == 0 && g * hd <= 2048).unwrap();
        let args: [&dyn Arg; 15] = [&q, &kc, &vc, &part, &step, &sel, &(sst as u32), &(nh as u32), &(nkv as u32), &scale, &gq_min, &pz, &(nt as u32), &(win as i32), &kvt];
        // gq_min i32::MAX or 0 fixes the regime, so the dispatch that would exit at once is skipped.
        let wide = (nt >= 2) as u32;
        if gq_min != 0 { self.run("attn_decode", &[0, per, 1, 0, wide], [nh * nt, ATT_SPLITS_1, 1], &args)?; }
        if gq_min != i32::MAX { self.run("attn_decode", &[0, per, g as u32, 1, wide], [nh / g * nt, splits, 1], &args)?; }
        self.run("attn_merge", &[], [nh, 1, nt], &[&part, &qg, &out, &step, &(hd as u32), &(splits as u32), &(ATT_SPLITS_1 as u32), &gq_min, &xq, &sink])
    }
    /// rms_norm with rope and (kc, or kvt with v) the K/V store; see rms_norm.comp.
    fn rope_rows(&self, x: u64, x_stride: usize, w: u64, out: u64, n: usize, rows: usize, eps: f32, per: usize, n_rot: usize, step: u64, base: f32, v: u64, kc: u64, vc: u64, kvt: u64) -> anyhow::Result<()> {
        if kc != 0 || (kvt != 0 && v != 0) {
            let turbo = crate::cuda::kv_turbo(self.0.kv_k_mode) || crate::cuda::kv_turbo(self.0.kv_v_mode);
            ensure!(!turbo || n % 128 == 0, "turbo KV cache: head_dim {n} is not a multiple of 128");
        }
        let ts = (base as f64).powf(-2.0 / n_rot as f64);
        let has_kv = kc != 0 || (kvt != 0 && v != 0);
        self.run("rms_norm", &[self.0.llama, 0, 1, has_kv as u32], [rows, 1, 1], &[&x, &w, &out, &0u64, &(x_stride as u32), &(n as u32), &(n as u32), &eps, &step, &Ts(ts, self.0.fp64), &(per as u32), &(n_rot as u32), &0u64, &v, &kc, &vc, &kvt])
    }
    /// Optional synchronous comparison on the same live KV, before the next projection.
    fn check_attention(&self, label: &str, o: u64, o16: u64, n: usize,
                       reference: impl FnOnce() -> anyhow::Result<()>, rows: impl FnOnce() -> anyhow::Result<()>) -> anyhow::Result<()> {
        let read = || -> anyhow::Result<Vec<u8>> {
            let mut v = vec![0; n * if o16 == 0 { 4 } else { 6 }];
            self.dtoh(&Buf::new(o, 4 * n, ()), 0, &mut v[..4 * n])?;
            if o16 != 0 { self.dtoh(&Buf::new(o16, 2 * n, ()), 0, &mut v[4 * n..])?; }
            Ok(v)
        };
        reference()?;
        let expected = read()?;
        rows()?;
        let got = read()?;
        let errors = expected.iter().zip(&got).filter(|(a,b)| a != b).count();
        assert_eq!(errors, 0, "{label} attention differs in {errors} bytes");
        Ok(())
    }

    /// Record kernel `name` over `groups` workgroups with push constants `args`.
    fn run(&self, name: &'static str, spec: &[u32], groups: [usize; 3], args: &[&dyn Arg]) -> anyhow::Result<()> {
        let mut pc = Vec::with_capacity(128);
        for a in args { a.put(&mut pc) }
        assert!(pc.len() <= 128, "{name}: {} bytes of push constants", pc.len());
        let mut st = self.0.st();
        let p = self.0.pipeline(&mut st, name, spec)?;
        let cb = self.0.cb(&mut st)?;
        let d = &self.0.dev;
        unsafe {
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p);
            d.cmd_push_constants(cb, self.0.layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
            // quant_xq and f32_to_f16 read a prior dispatch's output and feed the dispatch after them: bracket them
            // with a barrier on both sides even inside a batch. Other dependent pairs use order_dispatch.
            if st.batch && (name == "quant_xq" || name == "f32_to_f16") {
                if st.dirty_xfer { self.0.barrier(cb, false); st.dirty_xfer = false; } else { self.0.barrier_compute(cb); }
            }
            if !st.stage_prof && st.rec.is_none() { if let Some((qp, names, _)) = &mut st.prof { if names.len() < 32767 {
                if names.is_empty() { d.cmd_reset_query_pool(cb, *qp, 0, 65536); }
                d.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, *qp, 2 * names.len() as u32); } } }
            d.cmd_dispatch(cb, groups[0] as u32, groups[1] as u32, groups[2] as u32);
        }
        if !st.batch || name == "quant_xq" || name == "f32_to_f16" {
            if st.dirty_xfer { self.0.barrier(cb, false); st.dirty_xfer = false; } else { self.0.barrier_compute(cb); }
        }
        if !st.stage_prof && st.rec.is_none() { if let Some((qp, names, _)) = &mut st.prof { if names.len() < 32767 {
            let label = match (name, spec.get(1).copied()) {
                ("gemv_q", Some(11)) => "gemv_q:Q3_K",
                ("gemv_q", Some(13)) => "gemv_q:Q5_K",
                ("gemv_q", Some(14)) => "gemv_q:Q6_K",
                ("gemv_q", Some(8)) => "gemv_q:Q8_0",
                ("gemv_q", Some(18)) => "gemv_q:IQ3_XXS",
                ("moe_gemv_q", Some(18)) => "moe_gemv_q:IQ3_XXS",
                ("moe_gemv_q", Some(11)) => "moe_gemv_q:Q3_K",
                ("moe_down_combine", Some(18)) => "moe_down_combine:IQ3_XXS",
                ("moe_down_combine", Some(11)) => "moe_down_combine:Q3_K",
                _ => name,
            };
            // STRATA_VK_PROF: the matrix shape (rows x cols, read back from the push constants) tells slow shapes apart.
            let rd = |o: usize| u32::from_le_bytes(pc[o..o + 4].try_into().unwrap());
            let label: String = match name {
                "gemv_q" => {
                    let ty = spec.get(1).and_then(|&i| GgmlType::from_u32(i).ok()).map_or(String::new(), |t| format!(":{}", t.name()));
                    format!("gemv_q{ty} {}x{}", rd(52), rd(60))
                }
                "gemv_f" => format!("{label} {}x{}", rd(36), rd(32)),
                _ => label.to_string(),
            };
            // The dispatch size (workgroups of 256 invocations at most) shows how much of the GPU a call can fill.
            let label = format!("{label} g{}", groups[0] * groups[1] * groups[2]);
            unsafe { d.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, *qp, 2 * names.len() as u32 + 1) }; names.push(label); } } }
        if st.force_sync { self.0.flush(&mut st)?; }
        Ok(())
    }

    /// As `run`, with the workgroup counts read from the indirect command at `cmd`.
    fn run_indirect(&self, name: &'static str, spec: &[u32], cmd: u64, args: &[&dyn Arg]) -> anyhow::Result<()> {
        let mut pc = Vec::with_capacity(128);
        for a in args { a.put(&mut pc) }
        assert!(pc.len() <= 128, "{name}: {} bytes of push constants", pc.len());
        let mut st = self.0.st();
        let p = self.0.pipeline(&mut st, name, spec)?;
        let cb = self.0.cb(&mut st)?;
        let (buf, off) = st.find(cmd, std::mem::size_of::<vk::DispatchIndirectCommand>())?;
        let d = &self.0.dev;
        unsafe {
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p);
            d.cmd_push_constants(cb, self.0.layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
            if !st.stage_prof && st.rec.is_none() { if let Some((qp, names, _)) = &mut st.prof { if names.len() < 32767 {
                if names.is_empty() { d.cmd_reset_query_pool(cb, *qp, 0, 65536); }
                d.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, *qp, 2 * names.len() as u32); } } }
            d.cmd_dispatch_indirect(cb, buf, off);
        }
        if !st.batch {
            if st.dirty_xfer { self.0.barrier(cb, false); st.dirty_xfer = false; } else { self.0.barrier_compute(cb); }
        }
        if !st.stage_prof && st.rec.is_none() { if let Some((qp, names, _)) = &mut st.prof { if names.len() < 32767 {
            let label = format!("{name} indirect");
            unsafe { d.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, *qp, 2 * names.len() as u32 + 1) }; names.push(label); } } }
        if st.force_sync { self.0.flush(&mut st)?; }
        Ok(())
    }

    /// A zeroed buffer of `bytes` in memory `wants`; unless `DEVICE`, mapped, with its host pointer.
    fn buf(&self, bytes: usize, wants: &[vk::MemoryPropertyFlags]) -> anyhow::Result<(Buf, *mut u8)> {
        self.buf_with_priority(bytes, wants, false)
    }

    fn buf_with_priority(&self, bytes: usize, wants: &[vk::MemoryPropertyFlags], keep: bool) -> anyhow::Result<(Buf, *mut u8)> {
        Ok(self.buf_typed(bytes, wants, keep).map(|(b, p, _)| (b, p))?)
    }

    fn buf_typed(&self, bytes: usize, wants: &[vk::MemoryPropertyFlags], keep: bool) -> anyhow::Result<(Buf, *mut u8, u32)> {
        let (buf, mem, mem_type) = self.0.buffer(bytes, wants, keep)?;
        let host = wants != DEVICE;
        let zero_done = self.0.zero_alloc && (wants == DEVICE || wants == HOST || wants == &HOST[..1]);
        let addr = unsafe { self.0.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) };
        let mut owner = Mem { vk: self.0.clone(), buf, mem, addr, mapped: false, device_bytes: if host { 0 } else { bytes } };
        let mut st = self.0.st();
        st.bufs.insert(addr, (buf, bytes));
        let mut ptr = std::ptr::null_mut();
        if host {
            ptr = unsafe { self.0.dev.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }?.cast::<u8>();
            owner.mapped = true;
            if !zero_done {
                unsafe { ptr.write_bytes(0, bytes) };
            }
        } else if !zero_done {
            // Outside any graph being recorded: zeroing is done once, now.
            let cb = self.0.open_cb(&mut st)?;
            fill_zero(&self.0.dev, cb, buf, 0, buffer_size(bytes));
            self.0.barrier(cb, false);
            if st.force_sync { self.0.flush(&mut st)?; }
        }
        drop(st);
        Ok((Buf::new(addr, bytes, owner), ptr, mem_type))
    }
}

impl State {
    /// The buffer holding `bytes` from device address `addr`, and the offset of `addr` in it.
    fn find(&self, addr: u64, bytes: usize) -> anyhow::Result<(vk::Buffer, u64)> {
        let (&a, &(b, len)) = self.bufs.range(..=addr).next_back().with_context(|| format!("{addr:#x} is not a device buffer"))?;
        ensure!(addr - a + bytes as u64 <= len as u64, "{bytes} bytes at {addr:#x} pass the end of its buffer");
        Ok((b, addr - a))
    }
}

/// An op the Vulkan backend does not have yet.

impl Vk {
    /// Specialization constants of the weight kernels (deq.glsl): llama numerics, the ggml type id, the bytes per
    /// 256-element super-block and the IQ tables' address (low, high).
    /// Subgroups per row for a gemv_q of `rows` x `cols`: the smallest of 1, 2, 4, 8 that gives `gemv_wgs` workgroups, while
    /// each subgroup still has at least two super-blocks (256 columns) to do.
    fn gemv_split(&self, rows: usize, cols: usize) -> u32 {
        let wgs = self.0.gemv_wgs as usize;
        let mut s = 1usize;
        while wgs > 0 && s < 8 && rows.div_ceil(8 / s) < wgs && cols / 256 >= 4 * s { s *= 2 }
        s as u32
    }
    /// deltanet: (chunks per lane, subgroup size, rows per 1/8 workgroup) for head dims dk/dv. A lane holds 4 NC floats of a state
    /// row, so a row takes L = dk / (4 NC) lanes; the subgroup must hold at least one row (else back to 32 lanes).
    /// Specialization of `deltanet`: nothing for the defaults (NC 4, SGS 32), so those pipelines keep the keys `preflight` warms.
    fn delta_spec(&self, snap_stride: usize, nc: u32, sgs: u32, strided: bool) -> Vec<u32> {
        if (nc, sgs) != (4, 32) { vec![0, snap_stride.max(1) as u32, nc, sgs] }
        else if strided && snap_stride > 1 { vec![0, snap_stride as u32] } else { vec![] }
    }
    fn delta_cfg(&self, dk: usize, dv: usize) -> anyhow::Result<(u32, u32, usize)> {
        let nc = self.0.delta_nc;
        let l = dk / (4 * nc as usize).max(1);
        ensure!(matches!(dk, 32 | 64 | 128 | 256) && l >= 2 && l <= 32, "deltanet: head dims {dk}/{dv} unsupported");
        let sgs = if (self.0.delta_sg as usize) < l { 32 } else { self.0.delta_sg };
        let rows = 32 * 128 * nc as usize / 32 / dk.max(1);  // = 32 / L: rows per 32 lanes, what the grid divides by
        ensure!(dv % (sgs as usize / l) == 0 && dv % rows == 0, "deltanet: head dims {dk}/{dv} unsupported");
        Ok((nc, sgs, rows))
    }
    fn wspec(&self, ty: GgmlType) -> [u32; 5] {
        let id = (0..256).find(|&i| GgmlType::from_u32(i).is_ok_and(|t| t == ty)).unwrap();
        let t = self.2.addr();
        [self.0.llama, id, (ty.block_bytes() * 256 / ty.block_elems()) as u32, t as u32, (t >> 32) as u32]
    }
}

impl Vk {
    fn q8_mutex(&self, n_x: usize, cols: usize) -> &Mutex<(Buf, Option<[u64; 4]>)> {
        let need = n_x * (cols + cols / 8 + cols / 4);
        if n_x <= crate::cpu_worker::TMAX && need <= (1 << 20) { &self.4 } else { &self.3 }
    }

    /// Quantize `x` for the int8 GEMM, unless the cache already holds the same rows; `None` when `ty` or `cols`
    /// selects the f16 path. Shared by `gemm_raw` and `prequant_gemm_x`.
    fn nemo_select_f16_filtered(&self, q: u64, w: u64, k: u64, ids: u64, nt: usize, nk: usize, cap: usize, scale: f32) -> anyhow::Result<bool> {
        let meta_bytes = (nt * 3 * 4).next_multiple_of(16);
        let cand_bytes = (nt * cap * 4).next_multiple_of(16);
        let need = meta_bytes + 2 * cand_bytes;
        let buf = {
            let need_alloc = self.0.st().nemo_idx_filter.as_ref().is_none_or(|b| b.len() < need);
            if need_alloc {
                let nb = self.alloc(need)?;
                let old = self.0.st().nemo_idx_filter.replace(nb.clone());
                drop(old);
                nb
            } else {
                self.0.st().nemo_idx_filter.as_ref().unwrap().clone()
            }
        };
        let addr = buf.addr();
        let thresh_a = addr;
        let counts_a = addr + (nt * 4) as u64;
        let overflow_a = addr + (nt * 8) as u64;
        let keys_a = addr + meta_bytes as u64;
        let cids_a = keys_a + cand_bytes as u64;
        self.memset(&Buf::new(addr, meta_bytes, buf.clone()))?;
        self.run("nemo_index_sample_f16", &[], [nt, 1, 1], &[&q, &w, &k, &thresh_a, &(nt as u32), &(nk as u32), &scale])?;
        self.run("nemo_index_filter_f16", &[], [nk.div_ceil(256), nt, 1],
            &[&q, &w, &k, &thresh_a, &keys_a, &cids_a, &counts_a, &overflow_a, &(nt as u32), &(nk as u32), &(cap as u32), &scale])?;
        let mut ov = vec![0u32; nt];
        let ov_bytes = unsafe { std::slice::from_raw_parts_mut(ov.as_mut_ptr().cast::<u8>(), nt * 4) };
        self.dtoh(&buf, nt * 8, ov_bytes)?;
        if ov.iter().any(|&x| x != 0) {
            return Ok(false);
        }
        self.run("nemo_index_select_cand", &[], [nt, 1, 1], &[&keys_a, &cids_a, &counts_a, &overflow_a, &ids, &(cap as u32)])?;
        Ok(true)
    }

    fn q8_x(&self, q8: &mut (Buf, Option<[u64; 4]>), ty: GgmlType, cols: usize, n_x: usize, x: u64, x_stride: usize) -> anyhow::Result<Option<u64>> {
        if !crate::cuda::Gpu::mmq(ty) || !cols.is_multiple_of(128) { return Ok(None); }
        let key = Some([x, x_stride as u64, n_x as u64, cols as u64]);
        if q8.1 == key { return Ok(Some(q8.0.addr())); }
        let need = n_x * (cols + cols / 8 + cols / 4);
        if q8.0.len() < need { q8.0 = self.alloc(need)?; }  // dropping the old buffer waits for work that uses it
        let xq = q8.0.addr();
        self.run("quant_q8", &[self.0.llama], [n_x, 1, 1], &[&x, &xq, &(x_stride as u32), &(cols as u32)])?;
        q8.1 = key;
        Ok(Some(xq))
    }

        // `gemm` over a tile list, or (tiles = 0) the dense matrix `wd` over positions 0 .. nd; as `gemm_raw` in
    /// src/cuda/mod.rs, with the same choice of f16 or int8 products (`Gpu::mmq`).
    fn gemm_raw(&self, ty: GgmlType, rows: usize, cols: usize, tiles: u64, n_tiles: usize, wd: u64, nd: usize, x: u64, x_stride: usize, n_x: usize, xrow: u64, y: u64, y_stride: usize, act: i32, w_scale: f32) -> anyhow::Result<()> {
        let raw_act = act;
        let soa = raw_act & SOA_W != 0;
        let e2 = soa && (raw_act & MXFP4_E2_W != 0) && ty == GgmlType::MXFP4 && cols == crate::nemochonk::mxfp4_e2::NEMO_UP_COLS;
        let e3 = soa && (raw_act & MXFP4_E2_W != 0) && ty == GgmlType::MXFP4 && cols == crate::nemochonk::mxfp4_e2::NEMO_DN_COLS;
        // Partial super-blocks (Q2_0's 640 columns, BF16's 320) are fine: K steps are 64 deep.
        ensure!(cols % 64 == 0, "{} matrix with {cols} columns: GEMM needs a multiple of 64", ty.name());
        if n_tiles == 0 { return Ok(()); }
        let small_bm = if raw_act & TILES1 != 0 { Some(1) } else if raw_act & TILES2 != 0 { Some(2) } else if raw_act & TILES4 != 0 { Some(4) } else if raw_act & TILES8 != 0 { Some(8) } else if raw_act & TILES16 != 0 { Some(16) } else if raw_act & TILES32 != 0 { Some(32) } else if raw_act & TILES64 != 0 { Some(64) } else { None };
        let nk = (if self.0.coop8 && matches!(small_bm, Some(1 | 2 | 4 | 8 | 16 | 32)) && tiles != 0 { cols / 32 } else { cols / 64 }) as u32;
        let (spec, grid) = (self.wspec(ty), [rows.div_ceil(64), n_tiles, 1]);
        let (same, batched, act) = (act & SAME_X != 0, act & BATCHED != 0, act & 3);
        let mut q8 = self.q8_mutex(n_x, cols).lock().unwrap();
        let key = Some([x, x_stride as u64, n_x as u64, cols as u64]);  // as on CUDA
        let reuse = same && q8.1 == key;
        // A gemm inside a batch cannot quantize x (the quantize and the gemm would not be ordered): when the cached
        // q8 rows are not x's (or, without SAME_X, may not be), use the f16 kernel (as on CUDA).
        let int8 = crate::cuda::Gpu::mmq(ty) && cols.is_multiple_of(128);
        let f = !int8 || (!reuse && self.0.st().batch) || (self.0.coop_i8 == 0 && !self.0.dp4);
        // Dense GEMM at pp <= 32 runs the 32-position tile (no 128-row X tile waste) on the small-tile path.
        let small = f && !self.0.coop && !self.0.coop8 && self.0.mm && tiles == 0 && nd <= 32;
        // Apple 8x8 cooperative matrix GEMM: dense 128x64, or tile lists with an explicit small position tile.
        let a8 = f && self.0.coop8 && (tiles == 0 || small_bm.is_some());
        // A dense GEMM of few workgroups runs as gemm_fs/gemmi_s (cooperative matrices only), 32 positions a
        // workgroup (as on CUDA).
        let sm = tiles == 0 && grid[0] * grid[1] < 112 && if f { self.0.coop } else { self.0.coop_i8 != 0 };
        let grid = if a8 { [rows.div_ceil(128), if tiles != 0 { n_tiles } else { nd.div_ceil(64) }, 1] }
            else if small { [grid[0], nd.div_ceil(32), 1] }
            else if sm { [grid[0], nd.div_ceil(32), 1] } else { grid };
        let tail = [&(rows as u32) as &dyn Arg, &nk, &act, &w_scale];
        // gemmi loads q8 rows 16 bytes at a time: their stride (cols * 11 / 8) is aligned only for cols % 128 == 0.
        if f {
            if !same { q8.1 = None; }
            let args: [&dyn Arg; 12] = [&tiles, &wd, &x, &xrow, &y, &(nd as u32), &(x_stride as u32), &(y_stride as u32), tail[0], tail[1], tail[2], tail[3]];
            let soa_ok = soa && cols.is_multiple_of(256) && matches!(ty, GgmlType::Q6K | GgmlType::Q8_0 | GgmlType::MXFP4 | GgmlType::IQ3S | GgmlType::IQ3XXS);
            if self.0.coop8 && tiles != 0 && ty == GgmlType::MXFP4 && (x & 15) == 0 && (x_stride & 3) == 0 && cols.is_multiple_of(256) {
                match small_bm {
                    Some(1) => {
                        let (kname, rpw) = match (soa_ok, cols >= 2048) {
                            (true, true) => (if e3 { "moe_gemv_u1_mxfp4_dn_soa_e3" } else { "moe_gemv_u1_mxfp4_soa" }, 64),
                            (true, false) => (e2_name("moe_gemv_u1_mxfp4_soa", e2), 64),
                            (false, true) => ("moe_gemv_u1_mxfp4_dn", 4),
                            (false, false) => ("moe_gemv_u1_mxfp4", 4),
                        };
                        return self.run(kname, &[], [rows.div_ceil(rpw), n_tiles, 1], &args);
                    }
                    Some(2) => {
                        let use_mx_h = std::env::var_os("STRATA_VK_NO_MX_H").is_none();
                        let (kname, rpw) = match (soa_ok, cols >= 2048) {
                            (true, true) if use_mx_h && cols <= 4096 => (e3_dn_name("moe_gemv_u2_mxfp4_dn_h_soa", e3), 64),
                            (true, true) => (e3_dn_name("moe_gemv_u2_mxfp4_dn_soa", e3), 64),
                            (true, false) if use_mx_h && cols <= 768 => (e2_name("moe_gemv_u2_mxfp4_h_soa", e2), 32),
                            (true, false) => (e2_name("moe_gemv_u2_mxfp4_soa", e2), 32),
                            (false, _) => ("moe_gemv_u2_mxfp4", 4),
                        };
                        return self.run(kname, &[], [rows.div_ceil(rpw), n_tiles, 1], &args);
                    }
                    _ => {}
                }
            }
            if self.0.coop8 && tiles != 0 && matches!(ty, GgmlType::IQ3S | GgmlType::IQ3XXS) && (x & 15) == 0 && (x_stride & 3) == 0 && cols.is_multiple_of(256) {
                let use_iq3_h = soa_ok && cols <= 4096 && std::env::var_os("STRATA_VK_NO_IQ3_H").is_none();
                // The u4 kernels run one warp over 4 rows (FAST_ROWS=4), the u1/u2 kernels two warps over 2.
                let (kname, rpw) = match (small_bm, ty, soa_ok, use_iq3_h) {
                    (Some(1), GgmlType::IQ3S, true, true) => ("moe_gemv_u1_iq3s_h_soa", 64),
                    (Some(1), GgmlType::IQ3XXS, true, true) => ("moe_gemv_u1_iq3xxs_h_soa", 64),
                    (Some(2), GgmlType::IQ3S, true, true) => ("moe_gemv_u2_iq3s_h_soa", 64),
                    (Some(2), GgmlType::IQ3XXS, true, true) => ("moe_gemv_u2_iq3xxs_h_soa", 64),
                    (Some(4), GgmlType::IQ3S, true, true) => ("moe_gemv_u4_iq3s_h_soa", 64),
                    (Some(4), GgmlType::IQ3XXS, true, true) => ("moe_gemv_u4_iq3xxs_h_soa", 64),
                    (Some(1), GgmlType::IQ3S, false, _) => ("moe_gemm_u1_iq3s", 2),
                    (Some(1), GgmlType::IQ3XXS, false, _) => ("moe_gemm_u1_iq3xxs", 2),
                    (Some(2), GgmlType::IQ3S, false, _) => ("moe_gemm_u2_iq3s", 2),
                    (Some(2), GgmlType::IQ3XXS, false, _) => ("moe_gemm_u2_iq3xxs", 2),
                    (Some(4), GgmlType::IQ3S, false, _) => ("moe_gemm_u4_iq3s", 4),
                    (Some(4), GgmlType::IQ3XXS, false, _) => ("moe_gemm_u4_iq3xxs", 4),
                    (Some(1) | Some(2) | Some(4), GgmlType::IQ3S, true, false) => ("moe_gemm_u4_iq3s_soa", 2),
                    (Some(1) | Some(2) | Some(4), GgmlType::IQ3XXS, true, false) => ("moe_gemm_u4_iq3xxs_soa", 2),
                    _ => ("", 2),
                };
                if !kname.is_empty() {
                    return self.run(kname, &spec, [rows.div_ceil(rpw), n_tiles, 1], &args);
                }
            }
            if self.0.coop8 && tiles != 0 && small_bm == Some(4) && (x & 15) == 0 && (x_stride & 3) == 0 && cols.is_multiple_of(256) {
                if soa_ok && ty == GgmlType::MXFP4 {
                    let (kname, rpw) = if cols >= 2048 { (e3_dn_name("moe_gemv_u4_mxfp4_dn_soa", e3), 4) } else { (e2_name("moe_gemv_u4_mxfp4_soa", e2), 16) };
                    return self.run(kname, &[], [rows.div_ceil(rpw), n_tiles, 1], &args);
                }
            }
            if a8 && tiles == 0 && xrow == 0 && act == 0 && !self.0.wave64 && nd <= 16
                && self.try_fast_gemvn(ty, wd, soa_ok, rows, cols, w_scale, x, x_stride, y, y_stride, nd, false)?
            {
                return Ok(());
            }
            if self.0.coop8 && tiles == 0 && xrow == 0 && (x & 15) == 0 && (wd & 15) == 0 && (x_stride & 3) == 0
                && ty == GgmlType::BF16 && rows <= 128 && nd <= 512
            {
                return self.run("gemm_f_tiny_bf16", &[], [rows.div_ceil(4), nd.div_ceil(8), 1], &args);
            }
            if a8 && tiles == 0 && xrow == 0 && !self.0.wave64 && (x & 15) == 0 && (x_stride & 3) == 0 {
                let g128 = rows.div_ceil(128) * nd.div_ceil(64);
                // Tiny-row pp128 launches (g<=8) fill all 32 cores with XM=8 (24-29% faster on idx_q/k and gate_inp).
                if cols % 32 == 0 && g128 <= 8 && nd <= 128 && matches!(ty, GgmlType::Q8_0 | GgmlType::F32) {
                    let kname = if ty == GgmlType::Q8_0 { if soa_ok { "gemm_f_a8s8_q8_soa" } else { "gemm_f_a8s8_q8" } } else { "gemm_f_a8s8_f32" };
                    let a8_args: [&dyn Arg; 12] = [&tiles, &wd, &x, &xrow, &y, &(nd as u32), &(x_stride as u32), &(y_stride as u32), tail[0], &((cols / 32) as u32), tail[2], tail[3]];
                    return self.run(kname, &spec, [rows.div_ceil(128), nd.div_ceil(8), 1], &a8_args);
                }
                // XM=128, BN=64 dense coopmat halves Q6_K/Q8_0 dequant ALU per FLOP (+6-11.5% on pp512 and large pp128).
                // Pre-converting X once to tightly packed f16 removes per-tile clamp+h2 ALU from the K loop.
                let use_f16x = nd * cols * 2 <= F16_SCRATCH && cols.is_multiple_of(64)
                    && std::env::var_os("STRATA_VK_NO_F16X_XM128").is_none();
                let xm128_k = match (ty, use_f16x) {
                    (GgmlType::Q6K, true) if cols.is_multiple_of(256) && nd >= 128 && g128 >= 64 && g128 != 72 => if soa_ok { "gemm_f_a8_xm128_q6k_soa_f16x" } else { "gemm_f_a8_xm128_q6k_f16x" },
                    (GgmlType::Q8_0, true) if nd >= 256 && cols >= 1536 && g128 >= 64 => if soa_ok { "gemm_f_a8_xm128_q8_soa_f16x" } else { "gemm_f_a8_xm128_q8_f16x" },
                    (GgmlType::Q6K, false) if cols.is_multiple_of(256) && nd >= 128 && g128 >= 64 && g128 != 72 => if soa_ok { "gemm_f_a8_xm128_q6k_soa" } else { "gemm_f_a8_xm128_q6k" },
                    (GgmlType::Q8_0, false) if nd >= 256 && cols >= 1536 && g128 >= 64 => if soa_ok { "gemm_f_a8_xm128_q8_soa" } else { "gemm_f_a8_xm128_q8" },
                    _ => "",
                };
                if !xm128_k.is_empty() {
                    if use_f16x {
                        let x16 = self.x16_scratch();
                        let key = (x, cols, x_stride, nd);
                        if self.0.st().packed_x != Some(key) {
                            self.run("f32_to_f16", &[], [(cols / 2).div_ceil(256), nd, 1],
                                     &[&x, &x16, &(cols as u32), &(x_stride as u32), &(nd as u32), &(nd as u32)])?;
                            let mut st = self.0.st();
                            if st.batch { st.packed_x = Some(key); }
                        }
                        let f16_args: [&dyn Arg; 12] = [&tiles, &wd, &x16, &xrow, &y, &(nd as u32), &(cols as u32), &(y_stride as u32), tail[0], tail[1], tail[2], tail[3]];
                        return self.run(xm128_k, &spec, [rows.div_ceil(64), nd.div_ceil(128), 1], &f16_args);
                    }
                    return self.run(xm128_k, &spec, [rows.div_ceil(64), nd.div_ceil(128), 1], &args);
                }
                // 1.5-wave (g48), 2.25-wave (Q6_K g72), and underfilled (g<32) launches double row tiles via BN=64.
                let bn64_k = match ty {
                    GgmlType::Q6K if cols.is_multiple_of(256) && (g128 < 32 || (g128 > 32 && g128 <= 48) || g128 == 72) => if soa_ok { "gemm_f_a8_bn64_q6k_soa" } else { "gemm_f_a8_bn64_q6k" },
                    GgmlType::Q8_0 if g128 < 32 || (g128 > 32 && g128 <= 48) => if soa_ok { "gemm_f_a8_bn64_q8_soa" } else { "gemm_f_a8_bn64_q8" },
                    GgmlType::F32 if g128 <= 48 && (wd & 15) == 0 => "gemm_f_a8_bn64_f32",
                    _ => "",
                };
                if !bn64_k.is_empty() {
                    return self.run(bn64_k, &spec, [rows.div_ceil(64), nd.div_ceil(64), 1], &args);
                }
            }
            let kernel = if self.0.coop {
                if sm { "gemm_fs" } else { "gemm_f" }
            } else if a8 && tiles != 0 {
                match small_bm { Some(1) | Some(2) | Some(4) | Some(8) => "gemm_f_a8s8", Some(16) => "gemm_f_a8s16", Some(64) => "gemm_f_a8", _ => "gemm_f_a8s" }
            } else if a8 {
                "gemm_f_a8"
            } else if small {
                "gemm_f_mm32"
            } else if self.0.mm {
                "gemm_f_mm"
            } else {
                "gemm_f_dp"
            };
            let fixed = fixed_gemm_kernel(kernel, ty);
            let fixed = if fixed == "gemm_f_a8_bf16" && (tiles != 0 || (wd & 15) != 0) { "" }
                else if matches!(fixed, "gemm_f_a8_q6k" | "gemm_f_a8_mxfp4" | "gemm_f_a8_iq3s" | "gemm_f_a8_iq3xxs" | "gemm_f_a8s_iq3s" | "gemm_f_a8s_iq3xxs" | "gemm_f_a8s8_iq3s" | "gemm_f_a8s8_iq3xxs" | "gemm_f_a8s16_iq3s" | "gemm_f_a8s16_iq3xxs") && !cols.is_multiple_of(256) { "" }
                else { fixed };
            let fixed = if soa_ok { e3_dn_name(e2_name(fixed_gemm_soa_kernel(fixed), e2), e3) } else { fixed };
            self.run(if fixed.is_empty() { kernel } else { fixed }, &spec, grid, &args)?;
            // Tile lists: gemm_f skips the tiles of at most 32 positions, which gemm_fs takes (as gemms_* on CUDA).
            if self.0.coop && tiles != 0 { self.run("gemm_fs", &spec, grid, &args)?; }
            return Ok(());
        }
        // Only SAME_X promises that x still holds what was quantized (as on CUDA).
        if !same { q8.1 = None; }
        let xq = self.q8_x(&mut q8, ty, cols, n_x, x, x_stride)?.expect("int8 GEMM without a quantized x");
        // A step of a batch of requests (at most 64 rows of x): gemmi_s, K split over ks workgroups so that the few
        // weight-row tiles fill the device, each slice into the scratch, then gemm_red sums them (as gemmd on CUDA).
        if batched && tiles == 0 && xrow == 0 && nd <= 64 && self.0.coop_i8 != 0 && !self.0.st().batch {
            // More than 32 positions: gemmi_s2, one tile of 64, so each weight is decoded once.
            let s2 = nd > 32;
            let g = [rows.div_ceil(64), nd.div_ceil(if s2 { 64 } else { 32 }), 1];
            let ks = (SPLIT_WG / (g[0] * g[1])).clamp(1, 8).min(nk as usize / 4).max(1);
            let (sk, scr) = if ks > 1 { (ks, self.5.get_or_init(|| self.alloc(SPLIT_SCR).expect("split-K scratch")).addr()) } else { (1, y) };
            let (ys, a) = if ks > 1 { (rows, 0) } else { (y_stride, act) };
            let args: [&dyn Arg; 11] = [&tiles, &wd, &xq, &xrow, &scr, &(nd as u32), &(ys as u32), tail[0], tail[1], &a, tail[3]];
            self.run(match (s2, self.0.coop_i8 == 32) { (false, true) => "gemmi_s", (false, false) => "gemmi_s_16", (true, true) => "gemmi_s2", (true, false) => "gemmi_s2_16" }, &spec, [g[0], g[1], sk], &args)?;
            if ks > 1 {
                self.run("gemm_red", &[], [(rows * nd).div_ceil(256), 1, 1],
                    &[&scr, &y, &(rows as u32), &(nd as u32), &(y_stride as u32), &(ks as u32), &act])?;
            }
            return Ok(());
        }
        let args: [&dyn Arg; 11] = [&tiles, &wd, &xq, &xrow, &y, &(nd as u32), &(y_stride as u32), tail[0], tail[1], tail[2], tail[3]];
        let (gk, gks) = match self.0.coop_i8 { 32 => ("gemmi", "gemmi_s"), 16 => ("gemmi_16", "gemmi_s_16"), _ => ("gemmi_dp", "gemmi_dp") };
        let kernel = if self.0.coop_i8 == 0 { if self.0.mm { "gemmi_mm" } else { "gemmi_dp" } } else if sm { gks } else { gk };
        if kernel == "gemmi_dp" {
            // Opt-in single-buffered gemmi_dp (STRATA_VK_GEMMI_SINGLE=1): default stays double-buffered on every device.
            static SINGLE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
            let single = *SINGLE.get_or_init(|| (std::env::var("STRATA_VK_GEMMI_SINGLE").as_deref() == Ok("1")) as u32);
            let spec6 = [spec[0], spec[1], spec[2], spec[3], spec[4], single];
            self.run("gemmi_dp", &spec6, grid, &args)?;
        } else {
            self.run(kernel, &spec, grid, &args)?;
        }
        if self.0.coop_i8 != 0 && tiles != 0 { self.run(gks, &spec, grid, &args)?; }
        Ok(())
    }
}

/// Compile-time-fixed dequant variant of a Vulkan GEMM kernel for the matrix's quant type, or "" when none exists.
/// The generic kernels branch on specialization constants T/SBB and carry every quant type's decode code (~180 KB
/// SPIR-V); the fixed variants are ~25 KB and let the driver drop all other branches.
fn fixed_gemm_kernel(base: &str, ty: GgmlType) -> &'static str {
    use GgmlType::*;
    match (base, ty) {
        ("gemm_f_a8", Q6K) => "gemm_f_a8_q6k", ("gemm_f_a8", Q8_0) => "gemm_f_a8_q8",
        ("gemm_f_a8", Q5K) => "gemm_f_a8_q5k", ("gemm_f_a8", Q4K) => "gemm_f_a8_q4k", ("gemm_f_a8", F32) => "gemm_f_a8_f32",
        ("gemm_f_a8", BF16) => "gemm_f_a8_bf16", ("gemm_f_a8", MXFP4) => "gemm_f_a8_mxfp4",
        ("gemm_f_a8", IQ3S) => "gemm_f_a8_iq3s", ("gemm_f_a8", IQ3XXS) => "gemm_f_a8_iq3xxs",
        ("gemm_f_a8s", MXFP4) => "gemm_f_a8s_mxfp4", ("gemm_f_a8s", IQ3S) => "gemm_f_a8s_iq3s",
        ("gemm_f_a8s", Q6K) => "gemm_f_a8s_q6k", ("gemm_f_a8s", Q8_0) => "gemm_f_a8s_q8",
        ("gemm_f_a8s", IQ3XXS) => "gemm_f_a8s_iq3xxs",
        ("gemm_f_a8s8", MXFP4) => "gemm_f_a8s8_mxfp4", ("gemm_f_a8s8", IQ3S) => "gemm_f_a8s8_iq3s",
        ("gemm_f_a8s8", IQ3XXS) => "gemm_f_a8s8_iq3xxs",
        ("gemm_f_a8s8", Q6K) => "gemm_f_a8s8_q6k", ("gemm_f_a8s8", Q8_0) => "gemm_f_a8s8_q8",
        ("gemm_f_a8s16", MXFP4) => "gemm_f_a8s16_mxfp4", ("gemm_f_a8s16", IQ3S) => "gemm_f_a8s16_iq3s",
        ("gemm_f_a8s16", IQ3XXS) => "gemm_f_a8s16_iq3xxs",
        ("gemm_f_a8s16", Q6K) => "gemm_f_a8s16_q6k", ("gemm_f_a8s16", Q8_0) => "gemm_f_a8s16_q8",
        ("gemm_f_mm", Q6K) => "gemm_f_mm_q6k", ("gemm_f_mm", Q8_0) => "gemm_f_mm_q8",
        ("gemm_f_mm", Q5K) => "gemm_f_mm_q5k", ("gemm_f_mm", Q4K) => "gemm_f_mm_q4k", ("gemm_f_mm", F32) => "gemm_f_mm_f32",
        ("gemm_f_mm", MXFP4) => "gemm_f_mm_mxfp4", ("gemm_f_mm", IQ3S) => "gemm_f_mm_iq3s", ("gemm_f_mm", IQ3XXS) => "gemm_f_mm_iq3xxs",
        ("gemm_f_mm32", Q6K) => "gemm_f_mm32_q6k", ("gemm_f_mm32", Q8_0) => "gemm_f_mm32_q8",
        _ => "",
    }
}

fn e2_name(name: &'static str, e2: bool) -> &'static str {
    if !e2 { return name; }
    match name {
        "moe_gemv_f_mxfp4_soa" => "moe_gemv_f_mxfp4_soa_e2",
        "moe_gemv_f_mxfp4_h_soa" => "moe_gemv_f_mxfp4_h_soa_e2",
        "moe_gemv_u1_mxfp4_soa" => "moe_gemv_u1_mxfp4_soa_e2",
        "moe_gemv_u2_mxfp4_soa" => "moe_gemv_u2_mxfp4_soa_e2",
        "moe_gemv_u2_mxfp4_h_soa" => "moe_gemv_u2_mxfp4_h_soa_e2",
        "moe_gemv_u4_mxfp4_soa" => "moe_gemv_u4_mxfp4_soa_e2",
        "moe_gemv_sched_mxfp4_m1" => "moe_gemv_sched_mxfp4_m1_e2",
        "moe_gemv_sched_mxfp4_m2" => "moe_gemv_sched_mxfp4_m2_e2",
        "moe_gemv_sched_mxfp4_m4" => "moe_gemv_sched_mxfp4_m4_e2",
        "moe_gemv_sched_mxfp4_h_m1" => "moe_gemv_sched_mxfp4_h_m1_e2",
        "moe_gemv_sched_mxfp4_h_m2" => "moe_gemv_sched_mxfp4_h_m2_e2",
        "moe_gemv_sched_mxfp4_h_m4" => "moe_gemv_sched_mxfp4_h_m4_e2",
        "gemm_f_a8_mxfp4_soa" => "gemm_f_a8_mxfp4_soa_e2",
        "gemm_f_a8s_mxfp4_soa" => "gemm_f_a8s_mxfp4_soa_e2",
        "gemm_f_a8s8_mxfp4_soa" => "gemm_f_a8s8_mxfp4_soa_e2",
        "gemm_f_a8s16_mxfp4_soa" => "gemm_f_a8s16_mxfp4_soa_e2",
        "nemo_pair128" => "nemo_pair128_e2",
        _ => name,
    }
}

fn e3_dn_name(name: &'static str, e3: bool) -> &'static str {
    if !e3 { return name; }
    match name {
        "moe_gemv_f_mxfp4_dn_soa" => "moe_gemv_f_mxfp4_dn_soa_e3",
        "moe_gemv_f_mxfp4_dn_h_soa" => "moe_gemv_f_mxfp4_dn_h_soa_e3",
        "moe_gemv_u1_mxfp4_dn_soa" => "moe_gemv_u1_mxfp4_dn_soa_e3",
        "moe_gemv_u2_mxfp4_dn_soa" => "moe_gemv_u2_mxfp4_dn_soa_e3",
        "moe_gemv_u2_mxfp4_dn_h_soa" => "moe_gemv_u2_mxfp4_dn_h_soa_e3",
        "moe_gemv_u4_mxfp4_dn_soa" => "moe_gemv_u4_mxfp4_dn_soa_e3",
        "moe_gemv_sched_mxfp4_dn_m1" => "moe_gemv_sched_mxfp4_dn_m1_e3",
        "moe_gemv_sched_mxfp4_dn_m2" => "moe_gemv_sched_mxfp4_dn_m2_e3",
        "moe_gemv_sched_mxfp4_dn_m4" => "moe_gemv_sched_mxfp4_dn_m4_e3",
        "moe_gemv_sched_mxfp4_dn_h_m1" => "moe_gemv_sched_mxfp4_dn_h_m1_e3",
        "moe_gemv_sched_mxfp4_dn_h_m2" => "moe_gemv_sched_mxfp4_dn_h_m2_e3",
        "moe_gemv_sched_mxfp4_dn_h_m4" => "moe_gemv_sched_mxfp4_dn_h_m4_e3",
        "gemm_f_a8_mxfp4_soa" => "gemm_f_a8_mxfp4_soa_e3",
        "gemm_f_a8s_mxfp4_soa" => "gemm_f_a8s_mxfp4_soa_e3",
        "gemm_f_a8s8_mxfp4_soa" => "gemm_f_a8s8_mxfp4_soa_e3",
        "gemm_f_a8s16_mxfp4_soa" => "gemm_f_a8s16_mxfp4_soa_e3",
        "nemo_pair256" => "nemo_pair256_e3",
        _ => name,
    }
}

#[inline]
fn is_mxfp4_e2(ty: GgmlType, rows: usize, cols: usize, stride: usize) -> bool {
    ty == GgmlType::MXFP4 && crate::nemochonk::mxfp4_e2::is_e2_layout(cols, rows, stride)
}

#[inline]
fn is_mxfp4_e3_dn(ty: GgmlType, rows: usize, cols: usize, stride: usize) -> bool {
    ty == GgmlType::MXFP4 && crate::nemochonk::mxfp4_e2::is_e3_dn_layout(cols, rows, stride)
}

fn fixed_gemm_soa_kernel(name: &'static str) -> &'static str {
    match name {
        "gemm_f_a8_q6k" => "gemm_f_a8_q6k_soa",
        "gemm_f_a8_q8" => "gemm_f_a8_q8_soa",
        "gemm_f_a8_mxfp4" => "gemm_f_a8_mxfp4_soa",
        "gemm_f_a8_iq3s" => "gemm_f_a8_iq3s_soa",
        "gemm_f_a8_iq3xxs" => "gemm_f_a8_iq3xxs_soa",
        "gemm_f_a8s_mxfp4" => "gemm_f_a8s_mxfp4_soa",
        "gemm_f_a8s_iq3s" => "gemm_f_a8s_iq3s_soa",
        "gemm_f_a8s_iq3xxs" => "gemm_f_a8s_iq3xxs_soa",
        "gemm_f_a8s_q8" => "gemm_f_a8s_q8_soa",
        "gemm_f_a8s8_mxfp4" => "gemm_f_a8s8_mxfp4_soa",
        "gemm_f_a8s8_iq3s" => "gemm_f_a8s8_iq3s_soa",
        "gemm_f_a8s8_iq3xxs" => "gemm_f_a8s8_iq3xxs_soa",
        "gemm_f_a8s8_q8" => "gemm_f_a8s8_q8_soa",
        "gemm_f_a8s16_mxfp4" => "gemm_f_a8s16_mxfp4_soa",
        "gemm_f_a8s16_iq3s" => "gemm_f_a8s16_iq3s_soa",
        "gemm_f_a8s16_iq3xxs" => "gemm_f_a8s16_iq3xxs_soa",
        "gemm_f_a8s16_q8" => "gemm_f_a8s16_q8_soa",
        _ => name,
    }
}

fn fast_gemv_soa_kernel(ty: GgmlType, rows: usize, cols: usize) -> Option<(&'static str, usize)> {
    use GgmlType::*;
    let q6_m0 = std::env::var_os("STRATA_VK_NO_Q6K_M0").is_none();
    match ty {
        Q6K if cols <= 3072 && cols.is_multiple_of(256) && rows >= 2048 && q6_m0 => Some(("gemv_f_q6k_m0_soa", 32)),
        Q6K if cols <= 4096 && cols.is_multiple_of(256) && rows >= 2048 && q6_m0 => Some(("gemv_f_q6k_m0_dn_soa", 32)),
        Q6K if cols > 4096 && cols.is_multiple_of(256) && rows >= 2048 && q6_m0 => Some(("gemv_f_q6k_m0_t16_soa", 32)),
        Q6K if rows <= 4096 && cols <= 3072 => Some(("gemv_f_q6k_dn_soa", 64)),
        Q6K => Some(("gemv_f_q6k_soa", 32)),
        Q8_0 if rows >= 3072 && cols >= 1536 => Some(("gemv_f_q8_soa", 32)),
        Q8_0 if rows <= 512 && cols >= 1536 => Some(("gemv_f_q8_xs_soa", 4)),
        Q8_0 => Some(("gemv_f_q8_sm_soa", 8)),
        _ => None,
    }
}

const F16_SCRATCH: usize = 16 << 20;

impl Vk {
    fn x16_scratch(&self) -> u64 {
        self.6.get_or_init(|| self.alloc(F16_SCRATCH).expect("f16 scratch")).addr()
    }

    /// Multi-row zero-barrier `uvec4` SoA / AoS GEMV for small batches (`nt = 2..=16`).
    /// Reads each weight block ONCE from DRAM per chunk of up to 8 rows (`MAX_M=2, 4, 8`).
    #[allow(clippy::too_many_arguments)]
    fn try_fast_gemvn(&self, ty: GgmlType, w_ptr: u64, soa: bool, rows: usize, cols: usize, scale: f32,
                      x: u64, x_stride: usize, y: u64, y_stride: usize, nt: usize, approx_q8: bool) -> anyhow::Result<bool> {
        use GgmlType::*;
        if nt == 0 || nt > 16 || (nt == 1 && !matches!(ty, Q4_0 | Q5_0))
            || !(self.fast_float_gemv(ty) || ((ty == Q4_0 || ty == Q5_0) && approx_q8))
            || std::env::var_os("STRATA_VK_NOFAST_GEMVN").is_some() {
            return Ok(false);
        }
        let xs = if x_stride == 0 { cols } else { x_stride };
        let ys = if y_stride == 0 { rows } else { y_stride };
        if (x & 15) != 0 || (xs & 3) != 0 || (w_ptr & 15) != 0 {
            return Ok(false);
        }
        let ok_ty = match ty {
            Q6K | Q8_0 => soa && cols.is_multiple_of(256),
            Q5K => cols.is_multiple_of(256),
            Q4_0 | Q5_0 => approx_q8 && cols.is_multiple_of(32),
            F32 => cols.is_multiple_of(4),
            BF16 => cols.is_multiple_of(8),
            _ => false,
        };
        if !ok_ty { return Ok(false); }
        // Keep Q8_0 on exact f32 activations: f16x dot(f16vec4,f16vec4) overflows on |x| > 128 (e.g. post-SwiGLU)
        // and Q8_0 m4_soa is within ~2% of f16x anyway; Q6_K (codes -32..31) and Q5_K (scaled) gain 1.7-2.1x safely.
        let use_f16 = matches!(ty, Q4_0 | Q5_0)
            || ((matches!(ty, Q6K | Q5K)
                || (ty == Q8_0 && ((approx_q8 && std::env::var_os("STRATA_VK_NO_Q8_F16_APPROX").is_none())
                    || std::env::var_os("STRATA_VK_F16_Q8_EXACT").is_some())))
                && std::env::var_os("STRATA_VK_NOF16_GEMVN").is_none());
        if use_f16 {
            let max_chunk = if matches!(ty, Q8_0 | Q4_0 | Q5_0) { 2 } else { 4 };
            let x16 = self.x16_scratch();
            if nt.next_multiple_of(4) * cols * 2 <= (1 << 20) {
                let mut off = 0usize;
                while off < nt {
                    let rem = nt - off;
                    let cnt = rem.min(max_chunk);
                    if ty == Q6K && cnt <= 2 && !approx_q8 && std::env::var_os("STRATA_VK_Q6_F16_ONLY").is_none() {
                        let xa = x + (4 * off * xs) as u64;
                        let ya = y + (4 * off * ys) as u64;
                        let (kname, rpw) = q6k_m2_kernel(rows, cols, (xa & 15) == 0 && (xs & 3) == 0);
                        self.run(kname, &[], [rows.div_ceil(rpw), 1, 1],
                                 &[&w_ptr, &xa, &ya, &(rows as u32), &(cols as u32), &(xs as u32), &(ys as u32), &(cnt as u32), &scale])?;
                        off += cnt;
                        continue;
                    }
                    let pad_nt = if matches!(ty, Q8_0 | Q4_0 | Q5_0) { 2 } else { 4 };
                    let xa = x + (4 * off * xs) as u64;
                    let ya = y + (4 * off * ys) as u64;
                    // Projections in a batch can share the input, even with
                    // different weights and output strides. A new pack still
                    // barriers both sides of the scratch write.
                    let key = (xa, cols, xs, cnt);
                    if self.0.st().packed_x != Some(key) {
                        self.run("f32_to_f16", &[], [(cols / 2).div_ceil(256), pad_nt, 1],
                                 &[&xa, &x16, &(cols as u32), &(xs as u32), &(cnt as u32), &(pad_nt as u32)])?;
                        let mut st = self.0.st();
                        if st.batch { st.packed_x = Some(key); }
                    }
                    let (kname, rpw) = match ty {
                        Q6K if cnt <= 2 => q6k_f16_m2_kernel(rows, cols),
                        Q6K if cnt == 3 => q6k_f16_m3_kernel(rows, cols),
                        Q6K => q6k_f16_m4_kernel(rows, cols, self.0.smem_limit),
                        Q8_0 => ("gemvn_q8_f16_m2_soa", 16),
                        Q4_0 => q4_f16_m2_kernel(cols, self.0.wave64),
                        Q5_0 => ("gemvn_q5_0_f16_m2_soa", 16),
                        Q5K if cnt <= 2 && cols <= 3072 && (cols & 255) == 0 && std::env::var_os("STRATA_VK_NO_Q5K_M2_SX").is_none() => ("gemvn_q5k_f16_sx", 128),
                        Q5K if cnt <= 2 => ("gemvn_q5k_f16_m2", 16),
                        Q5K if cnt == 3 && cols <= 3072 && std::env::var_os("STRATA_VK_NO_Q5K_SX_M3").is_none()
                            => ("gemvn_q5k_f16_sx_m3", 128),
                        Q5K if cnt == 4 && cols <= 3072 && (cols & 255) == 0 && self.0.smem_limit >= 28672 && std::env::var_os("STRATA_VK_NO_Q5K_SX_M4").is_none()
                            => ("gemvn_q5k_f16_sx_m4", 128),
                        Q5K => ("gemvn_q5k_f16_m4", 16),
                        _ => return Ok(false),
                    };
                    self.run(kname, &[], [rows.div_ceil(rpw), 1, 1],
                             &[&w_ptr, &x16, &ya, &(rows as u32), &(cols as u32), &(cols as u32), &(ys as u32), &(cnt as u32), &scale])?;
                    off += cnt;
                }
                return Ok(true);
            }
        }
        let mut off = 0usize;
        let max_chunk = if matches!(ty, Q6K | Q8_0) { 4 } else { 8 };
        while off < nt {
            let cnt = (nt - off).min(max_chunk);
            let (kname, rpw) = match (ty, cnt) {
                (Q6K, 1..=2) => q6k_m2_kernel(rows, cols, (x + (4 * off * xs) as u64) & 15 == 0 && (xs & 3) == 0),
                (Q6K, _) => ("gemvn_q6k_m4_soa", 16),
                // One subgroup per row fills the GPU on NemoChonk's small K/V and latent-down
                // projections. Keep the 8-lane reduction for larger grids and other widths.
                (Q8_0, 2) if cols == 3072 && rows <= 768 && std::env::var_os("STRATA_VK_Q8_NARROW").is_none()
                    => ("gemvn_q8_l32_m2_soa", 4),
                (Q8_0, 1..=2) if cols <= 3072 && rows >= 3584 && (cols & 255) == 0 && ((x + (4 * off * xs) as u64) & 15) == 0 && (xs & 3) == 0
                    && std::env::var_os("STRATA_VK_NO_Q8_M2_SX").is_none()
                    => ("gemvn_q8_m2_sx", 16),
                (Q8_0, 1..=2) => ("gemvn_q8_m2_soa", 16),
                // Optimized magic-bias FP16 Q8_0 M=3 kernel handles 3 verify rows without a 4th padded row.
                (Q8_0, 3) if cols <= 3072 && std::env::var_os("STRATA_VK_NO_Q8_M3_SX").is_none() => {
                    if rows <= 768 { ("gemvn_q8_m3_sx_l32", 4) } else { ("gemvn_q8_m3_sx", 16) }
                }
                // Few-row Q8_0 matrices (attn_k/v 256 rows, ffn_latent_down 768, attn_gate 1536) leave the
                // LPR=8 kernel with too few threads: 4 lanes per 32-element block, 32 of them per row, fills it.
                (Q8_0, _) if rows <= 768 => ("gemvn_q8_l32_m4_soa", 4),
                (Q8_0, _) if rows <= 2048 => ("gemvn_q8_l16_m4_soa", 16),
                (Q8_0, _) => ("gemvn_q8_m4_soa", 16),
                (Q5K, 1..=4) => ("gemvn_q5k_m4", 32),
                (Q5K, _) => ("gemvn_q5k_m8", 32),
                // Few-row matrices (routers, ssm_alpha/beta) need more lanes per row than LPR=8
                // gives, or the grid is only a couple of workgroups: 2 WGs for a 24x3072 BF16 gate.
                (F32, 1..=2) if rows <= 2048 => ("gemvn_f32_l16_m2", 8),
                (F32, 3) if rows <= 2048 => ("gemvn_f32_l16_m3", 8),
                (F32, 3) => ("gemvn_f32_m3", 16),
                (F32, 1..=4) if rows <= 2048 => ("gemvn_f32_l16_m4", 8),
                (F32, 1..=4) => ("gemvn_f32_m4", 16),
                (F32, _) => ("gemvn_f32_m8", 16),
                (BF16, 1..=2) if rows <= 256 => ("gemvn_bf16_l32_m2", 4),
                (BF16, 3) if rows <= 256 => ("gemvn_bf16_l32_m3", 4),
                (BF16, 3) => ("gemvn_bf16_m3", 16),
                (BF16, 1..=4) if rows <= 256 => ("gemvn_bf16_l32_m4", 4),
                (BF16, 1..=4) => ("gemvn_bf16_m4", 16),
                (BF16, _) => ("gemvn_bf16_m8", 16),
                _ => return Ok(false),
            };
            let xa = x + (4 * off * xs) as u64;
            let ya = y + (4 * off * ys) as u64;
            self.run(kname, &[], [rows.div_ceil(rpw), 1, 1],
                     &[&w_ptr, &xa, &ya, &(rows as u32), &(cols as u32), &(xs as u32), &(ys as u32), &(cnt as u32), &scale])?;
            off += cnt;
        }
        Ok(true)
    }
}

fn q6k_m2_kernel(rows: usize, cols: usize, aligned: bool) -> (&'static str, usize) {
    if aligned && cols.is_multiple_of(256) && std::env::var_os("STRATA_VK_NO_Q6K_M2_SX").is_none() {
        if cols <= 3072 {
            // Shape-tuned on Apple M1 Max: l4 wins at 12288/6144/4096 rows; l8 wins at 9216/4608/3072/2048/1536.
            if rows >= 10240 || (5120..=8192).contains(&rows) || (3584..=4096).contains(&rows) {
                return ("gemvn_q6k_m2_l4_sx", 64);
            }
            return ("gemvn_q6k_m2_l8_sx", 32);
        }
        if cols <= 4096 {
            if std::env::var_os("STRATA_VK_NO_Q6K_DN_SX").is_none() {
                return ("gemvn_q6k_m2_dn_l8_sx", 32);
            }
            return ("gemvn_q6k_m2_t16_l8_sx", 32);
        }
        if cols <= 6144 {
            return ("gemvn_q6k_m2_t12_l8_sx", 32);
        }
        return ("gemvn_q6k_m2_t16_l8_sx", 32);
    }
    if rows <= 4096 { ("gemvn_q6k_m2_w256_soa", 32) } else { ("gemvn_q6k_m2_soa", 16) }
}

fn q4_f16_m2_kernel(cols: usize, wave64: bool) -> (&'static str, usize) {
    if wave64 || std::env::var_os("STRATA_VK_NO_Q4_SX").is_some() || !cols.is_multiple_of(32) {
        ("gemvn_q4_f16_m2_soa", 16)
    } else if cols <= 3072 {
        ("gemvn_q4_f16_m2_l8_sx", 32)
    } else {
        ("gemvn_q4_f16_m2_l8_ns", 32)
    }
}

fn q6k_f16_m2_kernel(rows: usize, cols: usize) -> (&'static str, usize) {
    if std::env::var_os("STRATA_VK_NO_Q6K_M2_SX").is_some() || !cols.is_multiple_of(256) {
        ("gemvn_q6k_f16_m2_soa", 16)
    } else if cols <= 3072 && rows >= 8192 {
        ("gemvn_q6k_f16_m2_l4_sx", 64)
    } else if cols <= 3072 && rows >= 2048 {
        ("gemvn_q6k_f16_m2_l8_sx", 32)
    } else if cols <= 3072 {
        ("gemvn_q6k_f16_m2_l16_sx", 16)
    } else {
        ("gemvn_q6k_f16_m2_ns", 32)
    }
}

fn q6k_f16_m3_kernel(rows: usize, cols: usize) -> (&'static str, usize) {
    if std::env::var_os("STRATA_VK_NO_Q6K_M3_SX").is_some() || !cols.is_multiple_of(256) {
        ("gemvn_q6k_f16_m3_soa", 16)
    } else if cols <= 3072 && rows >= 8192 {
        ("gemvn_q6k_f16_m3_l4_sx", 64)
    } else if cols <= 3072 && rows >= 2048 {
        ("gemvn_q6k_f16_m3_l8_sx", 32)
    } else if cols <= 3072 {
        ("gemvn_q6k_f16_m3_l16_sx", 16)
    } else {
        ("gemvn_q6k_f16_m3_ns", 32)
    }
}

fn q6k_f16_m4_kernel(rows: usize, cols: usize, smem_limit: u32) -> (&'static str, usize) {
    if std::env::var_os("STRATA_VK_NO_Q6K_M4_SX").is_some() || !cols.is_multiple_of(256) {
        ("gemvn_q6k_f16_m4_soa", 16)
    } else if cols <= 3072 && smem_limit >= 24576 {
        if rows >= 8192 {
            ("gemvn_q6k_f16_m4_l4_sx", 64)
        } else if rows >= 2048 {
            ("gemvn_q6k_f16_m4_l8_sx", 32)
        } else {
            ("gemvn_q6k_f16_m4_l16_sx", 16)
        }
    } else {
        ("gemvn_q6k_f16_m4_soa", 16)
    }
}

fn fast_moe_gemv_soa_kernel(ty: GgmlType, cols: usize) -> Option<(&'static str, usize)> {
    use GgmlType::*;
    let no_iq3_h = std::env::var_os("STRATA_VK_NO_IQ3_H").is_some();
    match ty {
        MXFP4 if (2048..=4096).contains(&cols) && std::env::var_os("STRATA_VK_NO_MX_H").is_none() => Some(("moe_gemv_f_mxfp4_dn_h_soa", 32)),
        MXFP4 if cols <= 768 && std::env::var_os("STRATA_VK_NO_MX_H").is_none() => Some(("moe_gemv_f_mxfp4_h_soa", 32)),
        MXFP4 if cols >= 2048 => Some(("moe_gemv_f_mxfp4_dn_soa", 32)),
        MXFP4 => Some(("moe_gemv_f_mxfp4_soa", 8)),
        IQ3S if cols <= 768 && !no_iq3_h => Some(("moe_gemv_f_iq3s_h_soa", 128)),
        IQ3S if (2048..=4096).contains(&cols) && !no_iq3_h => Some(("moe_gemv_f_iq3s_dn_h_soa", 64)),
        IQ3S => Some(("moe_gemv_f_iq3s_soa", 4)),
        IQ3XXS if cols <= 768 && !no_iq3_h => Some(("moe_gemv_f_iq3xxs_h_soa", 128)),
        IQ3XXS if (2048..=4096).contains(&cols) && !no_iq3_h => Some(("moe_gemv_f_iq3xxs_dn_h_soa", 64)),
        IQ3XXS => Some(("moe_gemv_f_iq3xxs_soa", 4)),
        _ => None,
    }
}

/// Scheduled multi-use verify GEMV variant and rows per workgroup for `bucket` (1-, 2- or 3/4-use list).
fn fast_sched_moe_kernel(ty: GgmlType, bucket: usize, cols: usize, soa: bool) -> Option<(&'static str, usize)> {
    use GgmlType::*;
    let m = match bucket { 0 => 1, 1 => 2, 2 => 4, _ => return None };
    match ty {
        MXFP4 if !soa => None,
        MXFP4 if (2048..=4096).contains(&cols) && std::env::var_os("STRATA_VK_NO_MX_H").is_none() => Some(match m {
            1 => ("moe_gemv_sched_mxfp4_dn_h_m1", 32),
            2 => ("moe_gemv_sched_mxfp4_dn_h_m2", 32),
            _ => ("moe_gemv_sched_mxfp4_dn_h_m4", 16),
        }),
        MXFP4 if cols <= 768 && std::env::var_os("STRATA_VK_NO_MX_H").is_none() => Some(match m {
            1 => ("moe_gemv_sched_mxfp4_h_m1", 64),
            2 => ("moe_gemv_sched_mxfp4_h_m2", 64),
            _ => ("moe_gemv_sched_mxfp4_h_m4", 64),
        }),
        MXFP4 if cols >= 2048 => Some(match m {
            1 => ("moe_gemv_sched_mxfp4_dn_m1", 32),
            2 => ("moe_gemv_sched_mxfp4_dn_m2", 16),
            _ => ("moe_gemv_sched_mxfp4_dn_m4", 16),
        }),
        MXFP4 => Some(match m {
            1 => ("moe_gemv_sched_mxfp4_m1", 16),
            2 => ("moe_gemv_sched_mxfp4_m2", 16),
            _ => ("moe_gemv_sched_mxfp4_m4", 16),
        }),
        IQ3S if soa => Some(match m {
            1 => ("moe_gemv_sched", 2),
            2 => ("moe_gemv_sched_iq3s_m2", 2),
            _ => ("moe_gemv_sched_iq3s_m4", 2),
        }),
        IQ3S => Some(match m {
            1 => ("moe_gemv_sched_iq3s_aos_m1", 2),
            2 => ("moe_gemv_sched_iq3s_aos_m2", 2),
            _ => ("moe_gemv_sched_iq3s_aos_m4", 2),
        }),
        IQ3XXS if soa => Some(match m {
            1 => ("moe_gemv_sched_iq3xxs_m1", 4),
            2 => ("moe_gemv_sched_iq3xxs_m2", 4),
            _ => ("moe_gemv_sched_iq3xxs_m4", 4),
        }),
        IQ3XXS => Some(match m {
            1 => ("moe_gemv_sched_iq3xxs_aos_m1", 2),
            2 => ("moe_gemv_sched_iq3xxs_aos_m2", 2),
            _ => ("moe_gemv_sched_iq3xxs_aos_m4", 2),
        }),
        _ => None,
    }
}

fn fast_gemv_aligned(ty: GgmlType, ptr: u64) -> bool {
    use GgmlType::*;
    match ty {
        F32 => (ptr & 15) == 0,
        BF16 => (ptr & 7) == 0,
        Q5K => (ptr & 3) == 0,
        Q6K | Q8_0 => (ptr & 1) == 0,
        _ => false,
    }
}

fn fast_moe_gemv_aligned(ty: GgmlType, ptr: u64, stride: usize) -> bool {
    use GgmlType::*;
    match ty {
        // With cols % 256 == 0, nb * 17 is a multiple of 8; 4-byte alignment guarantees sh == 0 on the last 4 bytes.
        MXFP4 => (ptr & 3) == 0 && (stride & 3) == 0,
        IQ3S | IQ3XXS => (ptr & 1) == 0 && (stride & 1) == 0,
        _ => false,
    }
}

fn fast_gemv_kernel(ty: GgmlType) -> Option<(&'static str, usize)> {
    use GgmlType::*;
    match ty {
        Q6K => Some(("gemv_f_q6k", 4)), Q5K => Some(("gemv_f_q5k", 4)), Q8_0 => Some(("gemv_f_q8", 2)),
        BF16 => Some(("gemv_f_bf16", 1)), F32 => Some(("gemv_f_f32", 1)),
        _ => None,
    }
}

fn fast_gemv_kernel_shape(ty: GgmlType, rows: usize, cols: usize, ptr: u64) -> Option<(&'static str, usize)> {
    if ty == GgmlType::Q5K && (ptr & 15) == 0 {
        if cols == 3072 && rows >= 4096 && std::env::var_os("STRATA_VK_NO_Q5K_SX").is_none() {
            return Some(("gemv_f_q5k_sx", 128));
        }
        return Some(("gemv_f_q5k_u4", 32));
    }
    if ty == GgmlType::Q8_0 && rows >= 3072 && cols >= 3072 { return Some(("gemv_f_q8_big", 4)); }
    fast_gemv_kernel(ty)
}

fn fast_moe_gemv_kernel(ty: GgmlType, cols: usize) -> Option<(&'static str, usize)> {
    use GgmlType::*;
    match ty {
        MXFP4 if cols > 768 => Some(("moe_gemv_f_mxfp4_dn", 4)),
        MXFP4 => Some(("moe_gemv_f_mxfp4", 64)),
        IQ3S => Some(("moe_gemv_f_iq3s", 4)),
        IQ3XXS => Some(("moe_gemv_f_iq3xxs", 4)),
        _ => None,
    }
}

/// Vulkan's QSA gather threshold: `STRATA_VK_QSA_GATHER=N` must be set to a positive position (opt-in; unset, zero
/// or an invalid value keeps the tile sweep), and the K/V cache must be one the gather reads.
fn vk_qsa_gather_min(value: Option<&str>, has: bool) -> Option<usize> {
    has.then(|| value.and_then(|v| v.trim().parse::<usize>().ok()).filter(|&n| n > 0)).flatten()
}

/// Specialization of the router top-k kernels (R, the elements per lane of 32 lanes, 16 by default, topk.glsl): 8 up to 256 experts.
fn topk_spec(n: usize) -> &'static [u32] { if n <= 256 { &[0, 8] } else { &[] } }

/// GEMV column count: a multiple of 32 and of the type's block (a partial last super-block is read by the lanes
/// inside it). llama numerics take one x scale per 256 values, so they need whole super-blocks.
fn gemv_cols(llama: u32, ty: GgmlType, cols: usize) -> anyhow::Result<u32> {
    let b = if llama != 0 { 256 } else { ty.block_elems().max(32) };
    ensure!(cols % b == 0, "{} tensor with {cols} columns: GEMV needs a multiple of {b}", ty.name());
    Ok(cols as u32)
}

/// A card can have several DRM entries pointing to one PCI directory.
/// Fall back to the Vulkan budget when multiple cards have the same IDs.
fn drm_device(vendor: u32, device: u32, root: &std::path::Path) -> Option<std::path::PathBuf> {
    let hex = |p: std::path::PathBuf| std::fs::read_to_string(p).ok().and_then(|s| u32::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok());
    let mut found = None;
    let mut seen: Vec<std::path::PathBuf> = Vec::new();
    for e in std::fs::read_dir(root).ok()?.flatten() {
        let dev = e.path().join("device");
        if hex(dev.join("vendor")) != Some(vendor) || hex(dev.join("device")) != Some(device) { continue }
        let pci = std::fs::canonicalize(&dev).ok()?;
        if seen.contains(&pci) { continue }
        seen.push(pci.clone());
        if drm_free(&pci).is_none() { continue }
        if found.is_some() { return None }
        found = Some(pci);
    }
    found
}

fn drm_free(dev: &std::path::Path) -> Option<usize> {
    let dec = |p: std::path::PathBuf| std::fs::read_to_string(p).ok().and_then(|s| s.trim().parse::<usize>().ok());
    let total = dec(dev.join("mem_info_vram_total"))?;
    Some(total.saturating_sub(dec(dev.join("mem_info_vram_used"))?))
}

#[allow(unused_variables)]
impl Backend for Vk {
    fn name(&self) -> &'static str { "vulkan" }
    // The int8 GEMM runs only with int8 cooperative matrices or dot products (`gemm_raw`); tests pick the reference by it.
    fn mmq(&self, ty: GgmlType) -> bool { (self.0.coop_i8 != 0 || self.0.dp4) && crate::cuda::Gpu::mmq(ty) }
    fn device(&self) -> String {
        let p = unsafe { self.0.instance.get_physical_device_properties(self.0.pd) };
        p.device_name_as_c_str().map_or(String::new(), |s| s.to_string_lossy().into_owned())
    }
    fn share(&self) -> anyhow::Result<Box<dyn Backend>> {
        let v = Vk(
            self.0.clone(),
            self.1.clone(),
            self.2.clone(),
            Mutex::new((Buf::new(0, 0, ()), None)),
            Mutex::new((Buf::new(0, 0, ()), None)),
            Default::default(),
            Default::default(),
            Default::default(),
        );
        v.4.lock().unwrap().0 = v.alloc(1 << 20)?;
        Ok(Box::new(v))
    }

    /// Refuses, past the `--vram-margin` floor, before the driver would hand out the VRAM the desktop needs, as the HIP
    /// backend does. `mem_info` counts what other processes hold when the driver has `VK_EXT_memory_budget`. Not on an
    /// iGPU, whose device-local allocations fall back to host memory, and not under 1 MiB (short-lived scratch).
    fn alloc(&self, bytes: usize) -> anyhow::Result<Buf> {
        let margin = self.0.margin.load(std::sync::atomic::Ordering::Relaxed);
        if margin > 0 && bytes >= 1 << 20 && !self.0.igpu {
            let (free, _) = self.mem_info()?;
            crate::backend::check_margin(bytes, free, margin)?;
        }
        Ok(self.buf(bytes, DEVICE)?.0)
    }

    fn set_vram_margin(&self, bytes: usize) { self.0.margin.store(bytes, std::sync::atomic::Ordering::Relaxed) }

    /// `STRATA_KV_HOST` on Vulkan: the K/V cache in host-visible memory (GTT on a discrete AMD card), which the
    /// GPU kernels read over PCIe, so the VRAM it would take is free for experts. There is no CPU decode attention
    /// here (`attn_host` keeps the default): decode runs the usual GPU kernels on the host-backed buffers, which
    /// costs PCIe reads per attended row — little for sparse-attention layers, the whole cache for dense ones.
    /// Unlike `alloc` this takes no margin check: host memory is not VRAM.
    fn alloc_host(&self, bytes: usize) -> anyhow::Result<Buf> {
        let (buf, ptr, mt) = self.buf_typed(bytes, HOST, false)?;
        let flags = self.0.mem.memory_types[mt as usize].property_flags;
        // Register coherent cached host allocations for direct UMA dtoh/htod without staging bounce.
        // Never register uncached coherent types (0.231 GB/s CPU read cliff on M1 Max).
        if self.0.direct_readback && !ptr.is_null()
            && flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_CACHED)
        {
            self.0.st().readbacks.insert(buf.addr(), ptr as usize);
        }
        Ok(buf)
    }
    fn alloc_readback(&self, bytes: usize) -> Option<Buf> {
        if !self.0.direct_readback || bytes == 0 { return None; }
        // Never fall back to uncached coherent memory for CPU reads.
        let (buf, ptr) = self.buf(bytes, &HOST[..1]).ok()?;
        self.0.st().readbacks.insert(buf.addr(), ptr as usize);
        Some(buf)
    }

    fn alloc_mapped(&self, bytes: usize) -> Option<(Buf, *mut u8)> {
        if !self.0.igpu { return None; }
        self.buf(bytes, HOST).ok()
    }

    /// On an integrated GPU (`VK_EXT_external_memory_host`), import the mapped model pages so kernels read them in
    /// place: no copy into device memory and no second resident copy. A discrete GPU returns false (host reads over
    /// PCIe belong to the staging path). `STRATA_VK_MAP_HOST=1` forces it for tests.
    fn pin_host(&self, data: &[u8]) -> anyhow::Result<bool> {
        if !self.0.igpu && std::env::var_os("STRATA_VK_MAP_HOST").is_none() { return Ok(false); }
        Ok(self.0.host_import(data, false)?.is_some())
    }
    fn pin_host_ro(&self, data: &[u8]) -> anyhow::Result<bool> {
        if !self.0.igpu && std::env::var_os("STRATA_VK_MAP_HOST").is_none() { return Ok(false); }
        Ok(self.0.host_import(data, true)?.is_some())
    }
    fn pin_host_rw(&self, data: &[u8]) -> anyhow::Result<bool> { self.pin_host(data) }
    fn host_import_align(&self) -> usize { if self.0.ext_host { self.0.host_align } else { 0 } }
    fn unified_memory(&self) -> bool { self.0.igpu }
    fn unpin_host(&self, data: &[u8]) {
        let (a, e) = (data.as_ptr() as usize, data.as_ptr() as usize + data.len());
        let mut maps = self.0.host_maps.lock().unwrap_or_else(|x| x.into_inner());
        let mut i = 0;
        while i < maps.len() {
            if maps[i].base <= a && e <= maps[i].end {
                let m = maps.remove(i);
                let _ = self.sync();
                unsafe { self.0.dev.destroy_buffer(m.buf, None); self.0.dev.free_memory(m.mem, None); }
            } else { i += 1; }
        }
    }
    fn host_is_pinned(&self, data: &[u8]) -> bool { self.host_ptr(data).is_some() }
    fn host_ptr(&self, data: &[u8]) -> Option<u64> {
        if data.is_empty() { return None; }
        let (a, e) = (data.as_ptr() as usize, data.as_ptr() as usize + data.len());
        let maps = self.0.host_maps.lock().ok()?;
        maps.iter().find(|m| m.base <= a && e <= m.end).map(|m| m.addr + (a - m.base) as u64)
    }

    fn htod(&self, src: &[u8], dst: &Buf, off: usize) -> anyhow::Result<()> {
        ensure!(off + src.len() <= dst.len(), "htod: {} bytes at {off} into {}", src.len(), dst.len());
        let mut st = self.0.st();
        if st.step_pos.is_some_and(|(a, _)| dst.addr() + off as u64 == a) { st.step_pos = None; }
        // A small copy goes inline into the open command buffer, with no staging round trip and no wait: the next
        // submit (a graph replay or a flush) carries it.
        if !src.is_empty() && src.len() <= 65536 && src.len() % 4 == 0 && st.rec.is_none() && !st.beside {
            let (b, o) = st.find(dst.addr() + off as u64, src.len())?;
            if o % 4 == 0 {
                let cb = self.0.open_cb(&mut st)?;
                self.0.barrier(cb, false);
                unsafe { self.0.dev.cmd_update_buffer(cb, b, o, src) };
                self.0.barrier(cb, false);
                if st.force_sync { self.0.flush(&mut st)?; }
                return Ok(());
            }
        }
        // Larger copies fill `staging` front to back and wait only when it is full, so a run of uploads (experts
        // streamed in prefill) overlaps each copy on the GPU with the host filling the next.
        ensure!(st.rec.is_none(), "a host copy while recording a graph");
        if !src.is_empty() && !st.beside && !st.readbacks.is_empty() {
            let addr = dst.addr() + off as u64;
            let (_, offset) = st.find(addr, src.len())?;
            if let Some(&base) = st.readbacks.get(&(addr - offset)) {
                // Direct UMA write into coherent cached memory: flush any queued GPU work first so it
                // cannot race the CPU memcpy, avoiding the 64 MiB staging ring and extra SLC eviction.
                self.0.flush(&mut st)?;
                unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), (base as *mut u8).add(offset as usize), src.len()) };
                return Ok(());
            }
        }
        if st.beside {
            for (i, c) in src.chunks(STAGING).enumerate() {
                if st.staged + c.len() > STAGING {
                    // Wrap to the start of the ring, past the copies of the open command buffer.
                    if st.cstaged { self.0.flush(&mut st)?; } else { self.0.tsubmit(&mut st)?; st.staged = 0; }
                }
                let at = st.staged;
                self.0.ring_wait(&mut st, at, c.len())?;
                let (b, o) = st.find(dst.addr() + (off + i * STAGING) as u64, c.len())?;
                unsafe { std::ptr::copy_nonoverlapping(c.as_ptr(), (st.map + at) as *mut u8, c.len()) };
                let cb = self.0.topen(&mut st)?;
                let r = vk::BufferCopy::default().src_offset(at as u64).dst_offset(o).size(c.len() as u64);
                unsafe { self.0.dev.cmd_copy_buffer(cb, st.staging.0, b, &[r]) };
                st.staged = (at + c.len()).next_multiple_of(256);
                st.tbytes += c.len();
                if st.tbytes >= SUBMIT_BYTES { self.0.tsubmit(&mut st)?; }
            }
            return Ok(());
        }
        for (i, c) in src.chunks(STAGING).enumerate() {
            if st.staged + c.len() > STAGING { self.0.flush(&mut st)?; }
            // Submit the work recorded so far first, so the GPU runs it while the host fills staging.
            if st.cur.is_some() && st.ops != st.copied.0 { self.0.submit(&mut st, None, false)?; }
            let (b, o) = st.find(dst.addr() + (off + i * STAGING) as u64, c.len())?;
            let at = st.staged;
            self.0.ring_wait(&mut st, at, c.len())?;
            unsafe { std::ptr::copy_nonoverlapping(c.as_ptr(), (st.map + at) as *mut u8, c.len()) };
            let cb = self.0.open_cb(&mut st)?;
            // Order prior compute accesses of `b` before this host-to-device write.
            self.0.barrier(cb, false);
            let r = vk::BufferCopy::default().src_offset(at as u64).dst_offset(o).size(c.len() as u64);
            unsafe { self.0.dev.cmd_copy_buffer(cb, st.staging.0, b, &[r]) };
            // Inside `batch` the copy may overlap the dispatches after it; the batch ends with a barrier.
            if !st.batch { self.0.barrier(cb, false); st.dirty_xfer = false; } else { st.dirty_xfer = true; }
            if st.force_sync {
                self.0.flush(&mut st)?;
            } else {
                st.staged = (at + c.len()).next_multiple_of(256);
                st.cstaged = true;
                st.copied = (st.ops, st.copied.1 + c.len());
                if st.copied.1 >= SUBMIT_BYTES { self.0.submit(&mut st, None, false)?; }
            }
        }
        Ok(())
    }

    fn dtoh(&self, src: &Buf, off: usize, dst: &mut [u8]) -> anyhow::Result<()> {
        ensure!(off + dst.len() <= src.len(), "dtoh: {} bytes at {off} from {}", dst.len(), src.len());
        let mut st = self.0.st();
        if !dst.is_empty() && !st.readbacks.is_empty() {
            let addr = src.addr() + off as u64;
            let (_, offset) = st.find(addr, dst.len())?;
            if let Some(&base) = st.readbacks.get(&(addr - offset)) {
                ensure!(st.rec.is_none(), "a host copy while recording a graph");
                let cb = self.0.open_cb(&mut st)?;
                self.0.barrier(cb, true);
                self.0.flush(&mut st)?;
                // SAFETY: find checked the allocation bounds, the state lock prevents
                // unmapping and new submissions, and flush waited for both queues.
                // This dedicated mapping is never given out through alloc_mapped.
                unsafe { std::ptr::copy_nonoverlapping((base as *const u8).add(offset as usize), dst.as_mut_ptr(), dst.len()) };
                return Ok(());
            }
        }
        for (i, c) in dst.chunks_mut(STAGING).enumerate() {
            let (b, o) = st.find(src.addr() + (off + i * STAGING) as u64, c.len())?;
            self.0.ring_wait(&mut st, 0, c.len())?;  // transfer-queue copies may still read staging
            let cb = self.0.cb(&mut st)?;
            let r = vk::BufferCopy::default().src_offset(o).size(c.len() as u64);
            // Order prior compute/transfer writes of `b` before the copy that reads it, then expose the
            // copy's write to the host read below. Without the first barrier a copy racing the last
            // compute dispatch can read the buffer before it is written.
            self.0.barrier(cb, false);
            unsafe { self.0.dev.cmd_copy_buffer(cb, b, st.staging.0, &[r]) };
            self.0.barrier(cb, true);
            self.0.flush(&mut st)?;
            unsafe { std::ptr::copy_nonoverlapping(st.map as *const u8, c.as_mut_ptr(), c.len()) };
        }
        Ok(())
    }

    fn dtod(&self, src: &Buf, src_off: usize, dst: &Buf, dst_off: usize, bytes: usize) -> anyhow::Result<()> {
        ensure!(src_off + bytes <= src.len() && dst_off + bytes <= dst.len(), "dtod: {bytes} bytes out of range");
        if bytes == 0 { return Ok(()); }
        let mut st = self.0.st();
        let (s, so) = st.find(src.addr() + src_off as u64, bytes)?;
        let (d, d_o) = st.find(dst.addr() + dst_off as u64, bytes)?;
        let cb = self.0.cb(&mut st)?;
        // Order prior compute accesses before the copy reads `src` and writes `dst`.
        self.0.barrier(cb, false);
        unsafe { self.0.dev.cmd_copy_buffer(cb, s, d, &[vk::BufferCopy::default().src_offset(so).dst_offset(d_o).size(bytes as u64)]) };
        if !st.batch { self.0.barrier(cb, false); st.dirty_xfer = false; } else { st.dirty_xfer = true; }
        if st.force_sync { self.0.flush(&mut st)?; }
        Ok(())
    }

    fn memset(&self, dst: &Buf) -> anyhow::Result<()> {
        // Only `dst`'s own bytes: it may be a slice of a larger buffer (the prefill slab at the top of the expert
        // arena under --chunk dynamic), and filling the whole buffer wiped the resident experts.
        let len = dst.len();
        if len == 0 { return Ok(()); }
        let tail = len % 4;
        {
            let mut st = self.0.st();
            let (b, o) = st.find(dst.addr(), len)?;
            ensure!(o % 4 == 0, "memset: offset {o} is not 4-byte aligned");
            if len >= 4 {
                let cb = self.0.cb(&mut st)?;
                // Order prior compute accesses before the transfer fill overwrites `dst`.
                self.0.barrier(cb, false);
                fill_zero(&self.0.dev, cb, b, o, (len - tail) as u64);
                self.0.barrier(cb, false);
                if st.force_sync { self.0.flush(&mut st)?; }
            }
        }
        if tail > 0 { self.htod(&[0u8; 3][..tail], dst, len - tail)?; }
        Ok(())
    }

    /// Free from the kernel's counters when a discrete card matches one in sysfs (`drm_free`), else from
    /// `VK_EXT_memory_budget` when the driver has it, else the heap size less this backend's buffers.
    /// On an iGPU (e.g. AMD Radeon 890M), `Inner::buffer` falls back from the small BIOS DEVICE_LOCAL carveout to the
    /// unified HOST (GTT) heap, so sum all unique DEVICE+HOST heaps and cap `free` by available host RAM to avoid OOM.
    fn mem_info(&self) -> anyhow::Result<(usize, usize)> {
        let m = &self.0.mem;
        let heaps = if self.0.igpu {
            igpu_heaps(m)
        } else {
            device_local_heaps(m)
        };
        anyhow::ensure!(!heaps.is_empty(), "no device-local heap");
        let total: usize = heaps.iter().map(|&h| m.memory_heaps[h].size as usize).fold(0usize, usize::saturating_add);
        let add_freed = if crate::backend::margin_floor() { self.0.freed.sum_at(std::time::Instant::now()) } else { 0 };
        // The iGPU's sysfs figure is the BIOS carve-out, not its free space (that is GTT), so it keeps the budget path.
        let free = if !self.0.budget {
            total.saturating_sub(self.0.st().bufs.values().map(|b| b.1).sum())
        } else if let Some(f) = self.0.drm.as_deref().and_then(drm_free) {
            f.saturating_add(add_freed)
        } else {
            let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
            let mut p = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut b);
            unsafe { self.0.instance.get_physical_device_memory_properties2(self.0.pd, &mut p) };
            let _ = p;
            heaps.iter().map(|&h| b.heap_budget[h].saturating_sub(b.heap_usage[h]) as usize).fold(0usize, usize::saturating_add)
                .saturating_add(add_freed)
        };
        let free = if self.0.igpu {
            let capped = crate::memory::available_ram().map_or(free, |avail| free.min(avail as usize));
            capped.min(total)
        } else {
            free.min(total)
        };
        Ok((free, total))
    }

    fn profile_mark(&self, label: &'static str) -> anyhow::Result<()> {
        let mut st = self.0.st();
        if !st.stage_prof || st.rec.is_some() { return Ok(()); }
        let cb = self.0.cb(&mut st)?;
        if let Some((pool, names, _)) = &mut st.prof {
            ensure!(names.len() < 65536, "too many stage timestamps before sync");
            unsafe {
                if names.is_empty() { self.0.dev.cmd_reset_query_pool(cb, *pool, 0, 65536); }
                self.0.dev.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, *pool, names.len() as u32);
            }
            names.push(label.to_owned());
        }
        Ok(())
    }
    fn sync(&self) -> anyhow::Result<()> { self.0.flush(&mut self.0.st()) }

    fn batch_overlaps(&self) -> bool { true }

    /// Queue the ops of `f` without barriers between dispatches, then close with a full compute+transfer barrier so
    /// later ops see all their results. Transfers still carry their own ordering barriers inside the batch.
    /// `STRATA_VK_FORCE_SYNC` runs `f` without a batch so every op waits on its own.
    fn batch(&self, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
        if { let st = self.0.st(); st.force_sync } { return f(); }
        self.0.st().batch = true;
        let r = f();
        let mut st = self.0.st();
        st.batch = false;
        st.packed_x = None;
        let cb = self.0.cb(&mut st)?;
        self.0.barrier(cb, false);
        st.dirty_xfer = false; // the closing full barrier orders transfers too
        r
    }
    /// Order the dispatches queued so far in a batch before those after it. Outside a batch consecutive ops are
    /// already ordered, so this is a no-op there.
    fn order_dispatch(&self) -> anyhow::Result<()> {
        let mut st = self.0.st();
        if !st.batch { return Ok(()); }
        st.packed_x = None;
        let cb = self.0.cb(&mut st)?;
        if st.dirty_xfer { self.0.barrier(cb, false); st.dirty_xfer = false; } else { self.0.barrier_compute(cb); }
        Ok(())
    }
    fn beside_overlaps(&self) -> bool { self.0.tq.is_some() }
    fn stalled(&self) -> bool { std::mem::take(&mut self.0.st().stalled) }
    /// With a transfer queue: the work so far is submitted, the copies of `f` go to the transfer queue after it, and
    /// `f`'s dispatches are submitted without waiting for them; the compute submit after the next `beside` waits for them.
    fn beside_active(&self) -> bool { self.0.tq.is_some() && self.0.st().beside }

    fn beside(&self, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
        if self.0.tq.is_none() { return f(); }
        if { let st = self.0.st(); st.force_sync } { return f(); }
        let prev = {
            let mut st = self.0.st();
            ensure!(st.rec.is_none() && !st.batch, "beside inside a graph or batch");
            self.0.submit(&mut st, None, false)?;
            st.bwait = st.cval;
            std::mem::replace(&mut st.beside, true)
        };
        struct Off<'a>(&'a Inner, bool);
        impl Drop for Off<'_> {
            fn drop(&mut self) { self.0.st().beside = self.1; }
        }
        let r = {
            let _off = Off(&self.0, prev);
            f()
        };
        let mut st = self.0.st();
        self.0.tsubmit(&mut st)?;
        self.0.submit(&mut st, None, false)?;
        let tv = st.tval;
        st.twait = st.twait.max(std::mem::replace(&mut st.tlag, tv));
        r
    }
    fn kick(&self) -> anyhow::Result<()> {
        let mut st = self.0.st();
        if st.rec.is_some() || st.batch || st.beside { return Ok(()); }
        self.0.submit(&mut st, None, false)
    }
    fn kick_signal(&self) -> anyhow::Result<Option<HostSignal>> {
        let mut st = self.0.st();
        check_readback(st.rec.is_some(), st.batch, st.beside, st.cur.is_some() || !st.queued.is_empty())?;
        // Include queued command buffers too. All HOST, BAR and BAR_AMD choices require
        // HOST_COHERENT, so the host needs no mapped-range invalidation after the wait.
        let cb = self.0.open_cb(&mut st)?;
        self.0.barrier(cb, true);
        self.0.submit(&mut st, None, false)?;
        let value = std::num::NonZeroU64::new(st.cval).ok_or_else(|| anyhow::anyhow!("missing compute signal"))?;
        Ok(Some(HostSignal { timeline: self.0.timeline.clone(), value }))
    }
    fn signal_waiter(&self) -> Option<SignalWaiter> {
        let inner = Arc::clone(&self.0);
        Some(Arc::new(move |signal| inner.wait_signal(signal)))
    }
    fn beside_join(&self) -> anyhow::Result<()> {
        if self.0.tq.is_none() { return Ok(()); }
        let mut st = self.0.st();
        st.twait = st.twait.max(st.tval);
        st.tlag = 0;
        Ok(())
    }
    fn copy_beside_overlaps(&self) -> bool { self.0.tq.is_some() && std::env::var_os("STRATA_VK_NO_COPY_BESIDE").is_none() }
    fn copy_beside(&self, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
        if !self.copy_beside_overlaps() { return f(); }
        if { let st = self.0.st(); st.force_sync } { return f(); }
        let (prev, prev_tval) = {
            let mut st = self.0.st();
            ensure!(st.rec.is_none() && !st.batch, "copy_beside inside a graph or batch");
            self.0.submit(&mut st, None, false)?;
            st.bwait = st.cval;
            (std::mem::replace(&mut st.beside, true), st.tval)
        };
        struct Off<'a>(&'a Inner, bool);
        impl Drop for Off<'_> {
            fn drop(&mut self) { self.0.st().beside = self.1; }
        }
        let r = {
            let _off = Off(&self.0, prev);
            f()
        };
        let mut st = self.0.st();
        self.0.tsubmit(&mut st)?;
        if st.tval > prev_tval {
            st.cwait = st.cwait.max(st.tval);
        }
        r
    }
    fn copy_independent(&self, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
        if !self.copy_beside_overlaps() { return f(); }
        if { let st = self.0.st(); st.force_sync } { return f(); }
        let (prev, prev_tval) = {
            let mut st = self.0.st();
            ensure!(st.rec.is_none() && !st.batch, "copy_independent inside a graph or batch");
            st.bwait = 0;
            (std::mem::replace(&mut st.beside, true), st.tval)
        };
        struct Off<'a>(&'a Inner, bool);
        impl Drop for Off<'_> {
            fn drop(&mut self) { self.0.st().beside = self.1; }
        }
        let r = {
            let _off = Off(&self.0, prev);
            f()
        };
        let mut st = self.0.st();
        self.0.tsubmit(&mut st)?;
        if st.tval > prev_tval {
            st.cwait = st.cwait.max(st.tval);
        }
        r
    }
    fn copy_join(&self) -> anyhow::Result<()> {
        if !self.copy_beside_overlaps() { return Ok(()); }
        let mut st = self.0.st();
        if st.cwait > 0 {
            st.twait = st.twait.max(st.cwait);
            st.cwait = 0;
        }
        Ok(())
    }
    fn graph(&self, key: u64, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
        let mut st = self.0.st();
        if let Some(&g) = st.graphs.get(&key) { return self.0.enqueue_cb(&mut st, Some(g)); }
        if st.force_sync || std::env::var_os("STRATA_NO_GRAPH").is_some() { drop(st); return f(); }
        let c = unsafe { self.0.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(st.gpool)
            .command_buffer_count(1)) }?[0];
        unsafe { self.0.dev.begin_command_buffer(c, &vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE)) }?;
        st.rec = Some(c);
        if st.need_cond { self.0.cond_on(&mut st, c); }
        drop(st);
        let r = f();
        let mut st = self.0.st();
        st.rec = None;
        self.0.end_cond(&mut st, c);
        unsafe { self.0.dev.end_command_buffer(c) }?;
        if let Err(e) = r { unsafe { self.0.dev.free_command_buffers(st.gpool, &[c]) }; return Err(e); }
        st.graphs.insert(key, c);
        self.0.enqueue_cb(&mut st, Some(c))
    }
    fn prefer_no_graph(&self) -> bool { self.0.apple }
    fn graph_drop(&self, key: u64) -> anyhow::Result<()> {
        let mut st = self.0.st();
        let Some(c) = st.graphs.remove(&key) else { return Ok(()) };
        // The buffer may still be queued or running.
        self.0.flush(&mut st)?;
        unsafe { self.0.dev.free_command_buffers(st.gpool, &[c]) };
        Ok(())
    }
    fn graph_clear(&self) -> anyhow::Result<()> {
        let mut st = self.0.st();
        if st.graphs.is_empty() { return Ok(()) }
        self.0.flush(&mut st)?;
        let cs: Vec<_> = st.graphs.drain().map(|(_, c)| c).collect();
        unsafe { self.0.dev.free_command_buffers(st.gpool, &cs) };
        Ok(())
    }

    fn moe_mailbox_optional(&self) -> bool { true }
    fn moe_explicit_handoff(&self) -> bool { self.0.igpu && !self.0.amd_coherent }
    fn verify_rows(&self) -> usize { crate::cpu_worker::TMAX }

    /// Device memory mapped through the BAR (`BAR`, or `BAR_AMD`).
    fn host_mailbox(&self, words: usize) -> anyhow::Result<(Buf, *mut u32)> {
        let (b, p) = self.buf(4 * words.max(1), if self.0.amd_coherent { BAR_AMD } else { BAR })?;
        Ok((b, p.cast()))
    }
    fn preflight(&self, types: &[GgmlType], verbose: bool) -> anyhow::Result<()> { Vk::preflight(self, types, verbose) }
    fn kv_words(&self, n: usize, hd: usize) -> usize {
        crate::cuda::kv_mode_words(self.0.kv_k_mode, n, hd)
    }
    fn kv_words_v(&self, n: usize, hd: usize) -> usize {
        crate::cuda::kv_mode_words(self.0.kv_v_mode, n, hd)
    }

    fn gemm(&self, ty: GgmlType, rows: usize, cols: usize, tiles: u64, n_tiles: usize, x: u64, x_stride: usize, n_x: usize, xrow: u64, y: u64, y_stride: usize, act: i32) -> anyhow::Result<()> {
        self.gemm_raw(ty, rows, cols, tiles, n_tiles, 0, 0, x, x_stride, n_x, xrow, y, y_stride, act, 1.0f32)
    }
    fn small_tile_bm(&self, nt: usize) -> Option<usize> { self.0.coop8.then(|| if nt <= 160 { 8 } else { 32 }) }
    fn gemm_dense(&self, w: &GpuTensor, n: usize, x: u64, x_stride: usize, y: u64, y_stride: usize, act: i32) -> anyhow::Result<()> {
        // Small F32 projections can stay in full precision without tiling the inputs as F16.
        let small_f32 = w.ty == GgmlType::F32 && act & !SAME_X == 0
            && w.cols.is_multiple_of(64) && w.cols <= 256 && w.rows <= 256;
        if small_f32 || (w.soa && w.ty == GgmlType::MXFP4 && act == 0) {
            let x_stride = if x_stride == 0 { w.cols } else { x_stride };
            let y_stride = if y_stride == 0 { w.rows } else { y_stride };
            for i in (0..n).step_by(crate::cpu_worker::TMAX) {
                self.gemvn(w, x + (4 * i * x_stride) as u64, x_stride,
                    y + (4 * i * y_stride) as u64, y_stride, (n - i).min(crate::cpu_worker::TMAX))?;
            }
            return Ok(());
        }
        let act = if w.soa { act | SOA_W } else { act };
        self.gemm_raw(w.ty, w.rows, w.cols, 0, n.div_ceil(128), w.ptr, n, x, x_stride, n, 0, y, y_stride, act, w.scale)
    }
    fn int8_gemm(&self, ty: GgmlType) -> bool { Vk::mmq(self, ty) }

    fn prequant_gemm_x(&self, w: &GpuTensor, n: usize, x: u64, x_stride: usize) -> anyhow::Result<()> {
        let mut q8 = self.q8_mutex(n, w.cols).lock().unwrap();
        self.q8_x(&mut q8, w.ty, w.cols, n, x, x_stride)?;
        Ok(())
    }
    fn gemv(&self, w: &GpuTensor, x: u64, y: u64) -> anyhow::Result<()> { self.gemvq(w, x, 0, 0, y, 0, 1) }
    fn quantize_xq(&self, x: u64, x_stride: usize, n: usize, nt: usize, out: u64) -> anyhow::Result<()> { self.quant_xq(x, x_stride, n, nt, out) }
    fn xq_buf(&self) -> Option<u64> { Some(self.1.addr()) }
    fn gemv_xq(&self, w: &GpuTensor, x: u64, xq: u64, y: u64) -> anyhow::Result<()> { self.gemvq(w, x, 0, xq, y, 0, 1) }
    fn gemvn(&self, w: &GpuTensor, x: u64, x_stride: usize, y: u64, y_stride: usize, nt: usize) -> anyhow::Result<()> {
        self.gemvq(w, x, x_stride, 0, y, y_stride, nt)
    }
    fn gemv_q5k_rows(&self, w: &GpuTensor, ids: u64, out_rows: usize, x: u64, y: u64, scale: f32) -> anyhow::Result<bool> {
        if w.ty != GgmlType::Q5K || w.soa || w.cols == 0 || !w.cols.is_multiple_of(256)
            || out_rows == 0 || (w.ptr & 15) != 0 || (x & 15) != 0 || (ids & 3) != 0 || (y & 3) != 0 {
            return Ok(false);
        }
        self.run("q5k_head_rows", &[], [out_rows.div_ceil(32), 1, 1],
            &[&w.ptr, &x, &y, &ids, &(w.cols as u32), &(out_rows as u32), &scale])?;
        Ok(true)
    }
    fn q5k_gather_copy(&self, src: u64, dst: u64, ids: u64, n_rows: usize, row_bytes: usize, dst_row0: usize) -> anyhow::Result<bool> {
        if row_bytes == 0 || row_bytes % 16 != 0 || n_rows == 0 || (src & 15) != 0 || (dst & 15) != 0 || (ids & 3) != 0 {
            return Ok(false);
        }
        self.run("q5k_gather_copy", &[], [n_rows, 1, 1], &[&src, &dst, &ids, &(row_bytes as u32), &(dst_row0 as u32)])?;
        Ok(true)
    }
    fn gemvn_f16x(&self, w: &GpuTensor, x16: u64, y: u64, ys: usize, nt: usize) -> anyhow::Result<bool> {
        if nt == 0 || nt > 4 || (!w.soa && !matches!(w.ty, GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::Q5K))
            || !matches!(w.ty, GgmlType::Q6K | GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::Q5K)
            || (matches!(w.ty, GgmlType::Q6K | GgmlType::Q8_0 | GgmlType::Q5K) && !w.cols.is_multiple_of(256))
            || (matches!(w.ty, GgmlType::Q4_0 | GgmlType::Q5_0) && (nt > 2 || !w.cols.is_multiple_of(32)))
            || (x16 & 7) != 0 || (y & 3) != 0 || (w.ptr & 15) != 0 || w.scale != 1.0 {
            return Ok(false);
        }
        let (kname, rpw) = match (w.ty, nt) {
            (GgmlType::Q6K, 1..=2) => q6k_f16_m2_kernel(w.rows, w.cols),
            (GgmlType::Q6K, 3) => q6k_f16_m3_kernel(w.rows, w.cols),
            (GgmlType::Q6K, _) => q6k_f16_m4_kernel(w.rows, w.cols, self.0.smem_limit),
            (GgmlType::Q8_0, 1..=2) => ("gemvn_q8_f16_m2_soa", 16),
            (GgmlType::Q4_0, 1..=2) => q4_f16_m2_kernel(w.cols, self.0.wave64),
            (GgmlType::Q5_0, 1..=2) => ("gemvn_q5_0_f16_m2_soa", 16),
            (GgmlType::Q5K, 1..=2) if w.cols <= 3072 && std::env::var_os("STRATA_VK_NO_Q5K_M2_SX").is_none() => ("gemvn_q5k_f16_sx", 128),
            (GgmlType::Q5K, 1..=2) => ("gemvn_q5k_f16_m2", 16),
            (GgmlType::Q5K, 3) if w.cols <= 3072 && std::env::var_os("STRATA_VK_NO_Q5K_SX_M3").is_none() => ("gemvn_q5k_f16_sx_m3", 128),
            (GgmlType::Q5K, 4) if w.cols <= 3072 && self.0.smem_limit >= 28672 && std::env::var_os("STRATA_VK_NO_Q5K_SX_M4").is_none() => ("gemvn_q5k_f16_sx_m4", 128),
            (GgmlType::Q5K, _) => ("gemvn_q5k_f16_m4", 16),
            _ => return Ok(false),
        };
        self.run(kname, &[], [w.rows.div_ceil(rpw), 1, 1],
            &[&w.ptr, &x16, &y, &(w.rows as u32), &(w.cols as u32), &(w.cols as u32), &(ys as u32), &(nt as u32), &w.scale])?;
        Ok(true)
    }
    fn gemvn_relu_sqr(&self, w: &GpuTensor, x: u64, xs: usize, y: u64, ys: usize, nt: usize, lim: f32) -> anyhow::Result<bool> {
        if std::env::var_os("STRATA_VK_NO_RELU_FUSE").is_some() { return Ok(false); }
        if !(2..=4).contains(&nt) || !w.soa || !matches!(w.ty, GgmlType::Q6K | GgmlType::Q8_0) || !w.cols.is_multiple_of(256)
            || (x & 15) != 0 || (xs & 3) != 0 || (w.ptr & 15) != 0 || (y & 3) != 0 || w.scale != 1.0 {
            return Ok(false);
        }
        let (kname, rpw) = if nt > 2 {
            match w.ty {
                GgmlType::Q6K if nt == 3 => ("gemvn_q6k_m3_lim_soa", 16),
                GgmlType::Q6K => ("gemvn_q6k_m4_lim_soa", 16),
                _ if nt == 3 => ("gemvn_q8_m3_lim_soa", 16),
                _ => ("gemvn_q8_m4_lim_soa", 16),
            }
        } else {
            match w.ty {
            GgmlType::Q6K if w.cols <= 3072 && std::env::var_os("STRATA_VK_NO_Q6K_M2_SX").is_none() => {
                if w.rows >= 10240 || (5120..=8192).contains(&w.rows) || (3584..=4096).contains(&w.rows) {
                    ("gemvn_q6k_m2_lim_l4_sx", 64)
                } else {
                    ("gemvn_q6k_m2_lim_l8_sx", 32)
                }
            }
            GgmlType::Q6K if w.rows <= 4096 => ("gemvn_q6k_m2_lim_w256_soa", 32),
            GgmlType::Q6K => ("gemvn_q6k_m2_lim_soa", 16),
            GgmlType::Q8_0 if w.cols <= 3072 && w.rows >= 3584 && std::env::var_os("STRATA_VK_NO_Q6K_M2_SX").is_none() => {
                ("gemvn_q8_m2_lim_l16_sx", 16)
            }
            _ => ("gemvn_q8_m2_lim_soa", 16),
            }
        };
        self.run(kname, &[], [w.rows.div_ceil(rpw), 1, 1],
            &[&w.ptr, &x, &y, &(w.rows as u32), &(w.cols as u32), &(xs as u32), &(ys as u32), &(nt as u32), &w.scale, &lim])?;
        Ok(true)
    }
    fn gemvn_add(&self, w: &GpuTensor, x: u64, xs: usize, y: u64, ys: usize, add: u64, nt: usize) -> anyhow::Result<bool> {
        if std::env::var_os("STRATA_VK_NO_ADD_FUSE").is_some() { return Ok(false); }
        if !(2..=4).contains(&nt) || w.ty != GgmlType::Q8_0 || !w.soa || !w.cols.is_multiple_of(256)
            || (x & 15) != 0 || (xs & 3) != 0 || (w.ptr & 15) != 0 || (y & 3) != 0 || (add & 3) != 0 || w.scale != 1.0 {
            return Ok(false);
        }
        let kname = if nt == 3 { "gemvn_q8_m3_add_soa" } else if nt == 4 { "gemvn_q8_m4_add_soa" } else { "gemvn_q8_m2_add_soa" };
        self.run(kname, &[], [w.rows.div_ceil(16), 1, 1],
            &[&w.ptr, &x, &y, &(w.rows as u32), &(w.cols as u32), &(xs as u32), &(ys as u32), &(nt as u32), &w.scale, &add])?;
        Ok(true)
    }
    fn gemvn_pair(&self, wa: &GpuTensor, wb: &GpuTensor, x: u64, xs: usize, ya: u64, yb: u64,
                  ysa: usize, ysb: usize, nt: usize) -> anyhow::Result<bool> {
        if nt == 0 || nt > 2 || wa.ty != wb.ty || !matches!(wa.ty, GgmlType::Q6K | GgmlType::Q8_0)
            || !wa.soa || !wb.soa || wa.cols == 0 || wa.cols != wb.cols || !wa.cols.is_multiple_of(256)
            || (xs & 3) != 0 || (x & 15) != 0 || (wa.ptr & 15) != 0 || (wb.ptr & 15) != 0
            || (ya & 3) != 0 || (yb & 3) != 0 || wa.scale != wb.scale || wa.rows + wb.rows == 0 {
            return Ok(false);
        }
        let (kname, rpw) = if wa.ty == GgmlType::Q6K {
            if wa.cols <= 3072 && !self.0.wave64 && std::env::var_os("STRATA_VK_NO_Q6K_PAIR_SX").is_none() {
                ("gemvn_q6k_pair_m2_l4_sx", 32)
            } else {
                ("gemvn_q6k_pair_m2_soa", 16)
            }
        } else {
            ("gemvn_q8_pair_m2_soa", 16)
        };
        self.run(kname, &[], [(wa.rows + wb.rows).div_ceil(rpw), 1, 1],
            &[&x, &wa.ptr, &wb.ptr, &ya, &yb, &(wa.rows as u32), &(wb.rows as u32), &(wa.cols as u32), &(xs as u32),
              &(ysa as u32), &(ysb as u32), &(nt as u32), &wa.scale])?;
        Ok(true)
    }
    fn gemvn_bf16_pair(&self, wa: &GpuTensor, wb: &GpuTensor, x: u64, xs: usize, ya: u64, yb: u64,
                       ysa: usize, ysb: usize, nt: usize) -> anyhow::Result<bool> {
        if nt == 0 || nt > 4 || wa.ty != GgmlType::BF16 || wb.ty != GgmlType::BF16
            || wa.cols == 0 || wa.cols != wb.cols || (wa.cols & 7) != 0 || (xs & 3) != 0
            || (x & 15) != 0 || (wa.ptr & 15) != 0 || (wb.ptr & 15) != 0
            || (ya & 3) != 0 || (yb & 3) != 0 || wa.scale != wb.scale || wa.rows + wb.rows == 0 {
            return Ok(false);
        }
        let kname = if nt <= 2 { "gemvn_bf16_pair_m2" } else { "gemvn_bf16_pair_m4" };
        self.run(kname, &[], [(wa.rows + wb.rows).div_ceil(4), 1, 1],
            &[&x, &wa.ptr, &wb.ptr, &ya, &yb, &(wa.rows as u32), &(wb.rows as u32), &(wa.cols as u32), &(xs as u32),
              &(ysa as u32), &(ysb as u32), &(nt as u32), &wa.scale])?;
        Ok(true)
    }
    fn gemvn_approx(&self, w: &GpuTensor, x: u64, x_stride: usize, y: u64, y_stride: usize, nt: usize) -> anyhow::Result<()> {
        if (nt >= 2 || (nt == 1 && matches!(w.ty, GgmlType::Q4_0 | GgmlType::Q5_0)))
            && self.try_fast_gemvn(w.ty, w.ptr, w.soa, w.rows, w.cols, w.scale, x, x_stride, y, y_stride, nt, true)? {
            return Ok(());
        }
        self.gemvn(w, x, x_stride, y, y_stride, nt)
    }
    fn gemvn_argmax_supported(&self, w: &GpuTensor, nt: usize) -> bool {
        ((3..=4).contains(&nt) || (nt == 2 && w.cols <= 3072 && std::env::var_os("STRATA_VK_NO_Q5K_M2_SX").is_none()))
            && w.ty == GgmlType::Q5K && !w.soa && w.rows > 0 && w.cols.is_multiple_of(256)
            && (w.ptr & 15) == 0 && self.fast_float_gemv(w.ty)
            && std::env::var_os("STRATA_VK_NO_HEAD_ARGMAX").is_none()
    }
    fn nemo_head_screen_build(&self, w: &GpuTensor) -> Option<crate::backend::NemoHeadScreen> {
        if std::env::var("STRATA_VK_NEMO_HEAD_SCREEN").as_deref() != Ok("1") { return None; }
        if w.ty != GgmlType::Q5K || w.soa || w.cols != 3072 || w.rows == 0 || (w.ptr & 15) != 0 { return None; }
        let rows = w.rows;
        let cols = w.cols;
        let nblocks = rows.div_ceil(256);
        let prefix = self.alloc(rows * 64 * 4).ok()?;
        let rest = self.alloc(rows * 128 * 4).ok()?;
        let prefix_scales = self.alloc(rows * 4).ok()?;
        let scales = self.alloc(rows * 2 * 4).ok()?;
        let peaks = self.alloc(6 * 4).ok()?;
        let scratch = self.alloc((4 * 512 + 32) * 4).ok()?;
        let bounds = self.alloc(4 * rows * 4).ok()?;
        let best = self.alloc(4 * nblocks * 2 * 4).ok()?;
        self.memset(&peaks).ok()?;
        self.run("nemo_head_screen_build", &[], [rows, 1, 1],
            &[&w.ptr, &prefix.addr(), &rest.addr(), &prefix_scales.addr(), &scales.addr(), &peaks.addr(), &(rows as u32), &(cols as u32)]).ok()?;
        let pk: Vec<u32> = (self as &dyn Backend).get(&peaks, 0, 6).ok()?;
        let slack = [f32::from_bits(pk[0]), f32::from_bits(pk[1]), f32::from_bits(pk[2]), f32::from_bits(pk[3]), f32::from_bits(pk[4]), f32::from_bits(pk[5])];
        if !slack.iter().all(|v| v.is_finite()) { return None; }
        crate::detail!("nemochonk: built RaBitQ 2-bit screened Q5_K head ({rows}x{cols}, {} MiB)",
            (rows * (64 + 128 + 3) * 4 + 4 * rows * 4) >> 20);
        Some(crate::backend::NemoHeadScreen { prefix, rest, prefix_scales, scales, scratch, bounds, best, slack, rows, cols })
    }
    fn nemo_head_screen_argmax(&self, hs: &crate::backend::NemoHeadScreen, w: &GpuTensor, x: u64, tile_pairs: u64, out: u64, nt: usize) -> anyhow::Result<bool> {
        if !(1..=4).contains(&nt) || w.ty != GgmlType::Q5K || w.soa || w.rows != hs.rows || w.cols != hs.cols { return Ok(false); }
        let nblocks = hs.rows.div_ceil(256);
        let shards = nblocks.div_ceil(4);
        self.run("nemo_head_screen_prep", &[], [nt, 1, 1],
            &[&x, &hs.scratch.addr(), &(hs.cols as u32), &(nt as u32), &hs.slack[0], &hs.slack[1], &hs.slack[2], &hs.slack[3], &hs.slack[4], &hs.slack[5]])?;
        self.run("nemo_head_screen_s1", &[], [nblocks, 1, 1],
            &[&hs.prefix.addr(), &hs.prefix_scales.addr(), &hs.scratch.addr(), &hs.bounds.addr(), &hs.best.addr(), &(hs.rows as u32), &(nt as u32), &(nblocks as u32)])?;
        self.run("nemo_head_screen_peak", &[], [shards.div_ceil(8), nt, 1],
            &[&w.ptr, &x, &hs.best.addr(), &hs.scratch.addr(), &(hs.rows as u32), &(hs.cols as u32), &(nblocks as u32)])?;
        self.run("nemo_head_screen_refine", &[], [nblocks, nt, 1],
            &[&w.ptr, &x, &hs.prefix.addr(), &hs.rest.addr(), &hs.prefix_scales.addr(), &hs.scales.addr(), &hs.bounds.addr(), &hs.scratch.addr(), &tile_pairs, &(hs.rows as u32), &(hs.cols as u32), &(nblocks as u32)])?;
        self.run("argmax_tiles", &[], [nt, 1, 1],
            &[&tile_pairs, &out, &(nblocks as u32), &(hs.rows as u32)])?;
        Ok(true)
    }
    fn gemvn_argmax(&self, w: &GpuTensor, x: u64, x_stride: usize, tile_pairs: u64, out: u64, nt: usize) -> anyhow::Result<bool> {
        if !self.gemvn_argmax_supported(w, nt) || x_stride != w.cols || (x & 15) != 0 { return Ok(false); }
        let pad_nt = if nt == 2 { 2 } else { 4 };
        if pad_nt * w.cols * 2 > (1 << 20) { return Ok(false); }
        let x16 = self.x16_scratch();
        self.run("f32_to_f16", &[], [(w.cols / 2).div_ceil(256), pad_nt, 1],
                 &[&x, &x16, &(w.cols as u32), &(x_stride as u32), &(nt as u32), &(pad_nt as u32)])?;
        let (kname, rpw) = if nt == 2 { ("gemvn_q5k_f16_sx_argmax", 128) }
            else if nt == 3 && w.cols <= 3072 && std::env::var_os("STRATA_VK_NO_Q5K_SX_M3").is_none() { ("gemvn_q5k_f16_sx_argmax_m3", 128) }
            else if nt == 4 && w.cols <= 3072 && self.0.smem_limit >= 28672 && std::env::var_os("STRATA_VK_NO_Q5K_SX_M4").is_none() { ("gemvn_q5k_f16_sx_argmax_m4", 128) }
            else { ("gemvn_q5k_f16_m4_argmax", 16) };
        let tiles = w.rows.div_ceil(rpw);
        self.run(kname, &[], [tiles, 1, 1],
                 &[&w.ptr, &x16, &tile_pairs, &(w.rows as u32), &(w.cols as u32), &(w.cols as u32), &(w.rows as u32), &(nt as u32), &w.scale, &tile_pairs])?;
        self.run("argmax_tiles", &[], [nt, 1, 1],
                 &[&tile_pairs, &out, &(tiles as u32), &(w.rows as u32)])?;
        Ok(true)
    }
    fn gemvq(&self, w: &GpuTensor, x: u64, x_stride: usize, xq: u64, y: u64, y_stride: usize, nt: usize) -> anyhow::Result<()> {
        ensure!((1..=crate::cpu_worker::TMAX).contains(&nt), "gemvn: {nt} inputs (1 to {})", crate::cpu_worker::TMAX);
        // With one row the output stride is never applied (`t` is always 0), and some callers
        // (e.g. GDN's interleaved q/k/v projection) pass a token stride larger than the matrix
        // rows. Normalize it so the nt=1 SoA fast kernels remain eligible; the generic gemv_q
        // fallback does not understand SoA weights.
        let y_stride = if nt == 1 { w.rows } else { y_stride };
        // A sliced expert already points at the selected matrix. Ordinary
        // MXFP4 GEMV reads AoS, so select expert zero in the routed SoA kernel.
        if w.soa && w.ty == GgmlType::MXFP4 {
            ensure!(w.scale == 1.0 && (x_stride == 0 || x_stride == w.cols)
                && (y_stride == 0 || y_stride == w.rows), "unsupported MXFP4 SoA strides or scale");
            let ids = self.2.addr() + (self.2.len() - 4 * crate::cpu_worker::TMAX) as u64;
            return self.moe_gemv_unique_soa(w.ty, w.rows, w.cols, w.ptr, 0, ids, nt,
                x, w.cols, 1, y, None, 0, true);
        }
        let (nc, spec) = (gemv_cols(self.0.llama, w.ty, w.cols)?, [&self.wspec(w.ty)[..], &[nt as u32]].concat());
        if w.ty.float_x() {
            if nt == 1 && (y_stride == 0 || y_stride == w.rows) && (x & 15) == 0 && fast_gemv_aligned(w.ty, w.ptr) && w.cols % 128 == 0 && self.fast_float_gemv(w.ty) {
                if let Some((kname, rpw)) = fast_gemv_kernel(w.ty) {
                    return self.run(kname, &[], [w.rows.div_ceil(rpw), 1, 1], &[&w.ptr, &x, &y, &(w.rows as u32), &(w.cols as u32), &w.scale, &0.0f32]);
                }
            }
            if nt >= 2 && self.try_fast_gemvn(w.ty, w.ptr, w.soa, w.rows, w.cols, w.scale, x, x_stride, y, y_stride, nt, false)? {
                return Ok(());
            }
            // Rows per workgroup as CUDA gemv_cfg: 8 for tall matrices, else 1 (hc_attn_up 10240 x 320).
            let wpb = if w.rows >= 4096 { 8 } else { 1 };
            let spec = [&spec[..], &[32 * wpb as u32]].concat();
            return self.run("gemv_f", &spec, [w.rows.div_ceil(wpb), 1, 1], &[&w.ptr, &x, &y, &(x_stride as u32), &(y_stride as u32), &nc, &(w.rows as u32), &w.scale]);
        }
        if nt == 1 && (y_stride == 0 || y_stride == w.rows) && (x & 15) == 0 && fast_gemv_aligned(w.ty, w.ptr) && w.cols % 256 == 0 && self.fast_float_gemv(w.ty) {
            if w.soa && (w.ptr & 15) == 0 && let Some((kname, rpw)) = fast_gemv_soa_kernel(w.ty, w.rows, w.cols) {
                return self.run(kname, &[], [w.rows.div_ceil(rpw), 1, 1], &[&w.ptr, &x, &y, &(w.rows as u32), &nc, &w.scale, &0.0f32]);
            }
            if let Some((kname, rpw)) = fast_gemv_kernel_shape(w.ty, w.rows, w.cols, w.ptr) {
                return self.run(kname, &[], [w.rows.div_ceil(rpw), 1, 1], &[&w.ptr, &x, &y, &(w.rows as u32), &nc, &w.scale, &0.0f32]);
            }
        }
        if nt >= 2 && self.try_fast_gemvn(w.ty, w.ptr, w.soa, w.rows, w.cols, w.scale, x, x_stride, y, y_stride, nt, false)? {
            return Ok(());
        }
        let xq = if xq != 0 { xq } else {
            ensure!(nt * w.cols * 9 / 8 <= XQ, "gemv: {nt} x {} inputs do not fit the quantized-x buffer", w.cols);
            self.quant_xq(x, x_stride, w.cols, nt, self.1.addr())?;
            self.1.addr()
        };
        let split = self.gemv_split(w.rows, w.cols);
        let spec = if split > 1 { [&spec[..], &[split]].concat() } else { spec };
        self.run("gemv_q", &spec, [w.rows.div_ceil(8 / split as usize), 1, 1], &[&w.ptr, &xq, &y, &0u64, &0u64, &0u64, &(y_stride as u32), &(w.rows as u32), &0u32, &nc, &w.scale, &1.0f32])
    }
    fn gemvq2(&self, a: &GpuTensor, b: &GpuTensor, x: u64, x_stride: usize, xq: u64, ya: u64, yb: u64, nt: usize) -> anyhow::Result<()> {
        if a.ty != b.ty || a.cols != b.cols || a.ty.float_x() {
            self.gemvq(a, x, x_stride, xq, ya, a.rows, nt)?;
            return self.gemvq(b, x, x_stride, xq, yb, b.rows, nt);
        }
        ensure!((1..=crate::cpu_worker::TMAX).contains(&nt), "gemvq2: {nt} inputs (1 to {})", crate::cpu_worker::TMAX);
        let (nc, spec) = (gemv_cols(self.0.llama, a.ty, a.cols)?, [&self.wspec(a.ty)[..], &[nt as u32]].concat());
        let xq = if xq != 0 { xq } else {
            ensure!(nt * a.cols * 9 / 8 <= XQ, "gemvq2: {nt} x {} inputs do not fit the quantized-x buffer", a.cols);
            self.quant_xq(x, x_stride, a.cols, nt, self.1.addr())?;
            self.1.addr()
        };
        let split = self.gemv_split(a.rows + b.rows, a.cols);
        let spec = if split > 1 { [&spec[..], &[split]].concat() } else { spec };
        self.run("gemv_q", &spec, [(a.rows + b.rows).div_ceil(8 / split as usize), 1, 1],
            &[&a.ptr, &xq, &ya, &b.ptr, &yb, &0u64, &(a.rows as u32), &(a.rows as u32), &(b.rows as u32), &nc, &a.scale, &b.scale])
    }
    fn supports_gemv_rows(&self) -> bool { true }
    fn gemv_rows(&self, w: &GpuTensor, x: u64, ids: u64, n_rows: usize, y: u64) -> anyhow::Result<()> {
        self.gemv_rows_n(w, x, w.cols, 0, ids, n_rows, y, 1)
    }
    fn gemv_rows_n(&self, w: &GpuTensor, x: u64, x_stride: usize, xq: u64, ids: u64, n_rows: usize, y: u64, nt: usize) -> anyhow::Result<()> {
        ensure!(!w.ty.float_x(), "gemv_rows: float weights unsupported");
        ensure!((1..=crate::cpu_worker::TMAX).contains(&nt), "gemv_rows_n: {nt} inputs (1 to {})", crate::cpu_worker::TMAX);
        let (nc, spec) = (gemv_cols(self.0.llama, w.ty, w.cols)?, [&self.wspec(w.ty)[..], &[nt as u32]].concat());
        let xq = if xq != 0 { xq } else {
            ensure!(nt * w.cols * 9 / 8 <= XQ, "gemv_rows: {nt} x {} do not fit quantized-x buffer", w.cols);
            self.quant_xq(x, x_stride, w.cols, nt, self.1.addr())?;
            self.1.addr()
        };
        self.run("gemv_q", &spec, [n_rows.div_ceil(8), 1, 1], &[&w.ptr, &xq, &y, &0u64, &0u64, &ids, &(n_rows as u32), &(n_rows as u32), &0u32, &nc, &w.scale, &1.0f32])
    }
    fn nemo_sparse_ok(&self) -> bool { self.0.nemo_wg512 && self.0.smem_limit >= self.0.nemo_attn_smem }
    fn fast_float_gemv(&self, ty: GgmlType) -> bool {
        use GgmlType::*;
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let off = *OFF.get_or_init(|| std::env::var_os("STRATA_VK_NOFAST_GEMV").is_some());
        self.0.coop8 && !self.0.wave64 && !off && matches!(ty, Q6K | Q5K | Q8_0 | BF16 | F32 | MXFP4 | IQ3S | IQ3XXS)
    }
    fn moe_gemv(&self, ty: GgmlType, rows: usize, cols: usize, w: u64, stride: usize, ids: u64, k: usize, x: u64, x_stride: usize, xg: usize, y: u64, pair: Option<(i64, i64)>, xq: u64) -> anyhow::Result<()> {
        self.moe_gemv_nm(ty, rows, cols, w, stride, ids, k, x, x_stride, xg, y, pair, xq, k / xg.max(1))
    }
    fn gemv_relu(&self, w: &GpuTensor, x: u64, y: u64, lim: f32) -> anyhow::Result<()> {
        let cols_ok = if w.ty.float_x() { w.cols % 128 == 0 } else { w.cols % 256 == 0 };
        if (x & 15) == 0 && fast_gemv_aligned(w.ty, w.ptr) && cols_ok && self.fast_float_gemv(w.ty) {
            if w.soa && !w.ty.float_x() && (w.ptr & 15) == 0 && let Some((kname, rpw)) = fast_gemv_soa_kernel(w.ty, w.rows, w.cols) {
                let nc = gemv_cols(self.0.llama, w.ty, w.cols)?;
                return self.run(kname, &[], [w.rows.div_ceil(rpw), 1, 1], &[&w.ptr, &x, &y, &(w.rows as u32), &nc, &w.scale, &lim]);
            }
            if let Some((kname, rpw)) = fast_gemv_kernel_shape(w.ty, w.rows, w.cols, w.ptr) {
                let nc = gemv_cols(self.0.llama, w.ty, w.cols)?;
                return self.run(kname, &[], [w.rows.div_ceil(rpw), 1, 1], &[&w.ptr, &x, &y, &(w.rows as u32), &nc, &w.scale, &lim]);
            }
        }
        self.gemv(w, x, y)?;
        if lim > 0.0 { self.order_dispatch()?; self.relu_sqr(y, w.rows, lim)?; }
        Ok(())
    }
    fn moe_gemv_unique(&self, ty: GgmlType, rows: usize, cols: usize, w: u64, stride: usize, ids: u64, k: usize, x: u64, x_stride: usize, xg: usize, y: u64, pair: Option<(i64, i64)>, xq: u64) -> anyhow::Result<()> {
        self.moe_gemv_unique_soa(ty, rows, cols, w, stride, ids, k, x, x_stride, xg, y, pair, xq, false)
    }
    fn moe_gemv_unique_soa(&self, ty: GgmlType, rows: usize, cols: usize, w: u64, stride: usize, ids: u64, k: usize, x: u64, x_stride: usize, xg: usize, y: u64, pair: Option<(i64, i64)>, xq: u64, soa: bool) -> anyhow::Result<()> {
        if pair.is_none() && x_stride == cols && cols % 256 == 0 && (x & 15) == 0 && fast_moe_gemv_aligned(ty, w, stride) && xg > 0 && k % xg == 0 && self.fast_float_gemv(ty) {
            if soa && (w & 15) == 0 && (stride & 15) == 0 && let Some((kname, rpw)) = fast_moe_gemv_soa_kernel(ty, cols) {
                let kname = e3_dn_name(e2_name(kname, is_mxfp4_e2(ty, rows, cols, stride)), is_mxfp4_e3_dn(ty, rows, cols, stride));
                let ws = self.wspec(ty);
                return self.run(kname, &ws, [rows.div_ceil(rpw), k, 1],
                    &[&w, &ids, &x, &y, &(stride as u64), &(rows as u32), &(cols as u32), &(xg as u32), &0.0f32]);
            }
            if let Some((kname, rpw)) = fast_moe_gemv_kernel(ty, cols) {
                let ws = self.wspec(ty);
                return self.run(kname, &ws, [rows.div_ceil(rpw), k, 1],
                    &[&w, &ids, &x, &y, &(stride as u64), &(rows as u32), &(cols as u32), &(xg as u32), &0.0f32]);
            }
        }
        ensure!(!soa, "moe_gemv_unique_soa: unsupported SoA fallback for {ty:?} rows={rows} cols={cols}");
        self.moe_gemv_nm(ty, rows, cols, w, stride, ids, k, x, x_stride, xg, y, pair, xq, 1)
    }
    fn moe_gemv_unique_relu(&self, ty: GgmlType, rows: usize, cols: usize, w: u64, stride: usize, ids: u64, k: usize, x: u64, x_stride: usize, xg: usize, y: u64, lim: f32) -> anyhow::Result<()> {
        self.moe_gemv_unique_relu_soa(ty, rows, cols, w, stride, ids, k, x, x_stride, xg, y, lim, false)
    }
    fn nemo_sched_build(&self, ids: u64, desc: u64, np: usize, k: usize, ne: usize) -> anyhow::Result<()> {
        ensure!(ne > 0 && ne <= 512 && np > 0 && k > 0 && np % k == 0 && np / k <= 4,
            "nemo_moe_sched: ne={ne} np={np} k={k}");
        self.run("nemo_moe_sched", &[], [1, 1, 1],
            &[&ids, &desc, &(np as u32), &(k as u32), &(ne as u32),
              &0u32, &0u32, &0u32, &0u32, &0u32, &0u32])
    }
    fn nemo_sched_gemv(&self, ty: GgmlType, rows: usize, cols: usize, w: u64, stride: usize, desc: u64, np: usize,
                       x: u64, x_stride: usize, xg: usize, y: u64, lim: f32, soa: bool) -> anyhow::Result<()> {
        use GgmlType::*;
        ensure!(matches!(ty, MXFP4 | IQ3S | IQ3XXS), "nemo_sched_gemv: unsupported type {ty:?}");
        ensure!(rows > 0 && np > 0 && xg > 0 && cols % 256 == 0 && x_stride == cols && (x & 15) == 0
            && fast_moe_gemv_aligned(ty, w, stride) && self.fast_float_gemv(ty)
            && (!soa || ((w & 15) == 0 && (stride & 15) == 0)),
            "nemo_sched_gemv: shape/alignment rows={rows} cols={cols} soa={soa} x={x:#x} w={w:#x} stride={stride}");
        let e2 = soa && is_mxfp4_e2(ty, rows, cols, stride);
        let e3 = soa && is_mxfp4_e3_dn(ty, rows, cols, stride);
        let ks = [0usize, 1, 2].map(|b| fast_sched_moe_kernel(ty, b, cols, soa).map(|(n, r)| (e3_dn_name(e2_name(n, e2), e3), r)));
        ensure!(ks.iter().all(|k| k.is_some()), "nemo_sched_gemv: no kernel for {ty:?} cols={cols}");
        let caps = [np, np / 2, np / 3];
        let bases = [0usize, caps[0], caps[0] + caps[1]];
        let xs: [u32; 3] = [0usize, 1, 2].map(|b| rows.div_ceil(ks[b].unwrap().1) as u32);
        {
            let mut pc = Vec::with_capacity(20);
            for a in [&desc as &dyn Arg, &xs[0], &xs[1], &xs[2]] { a.put(&mut pc); }
            let mut st = self.0.st();
            let p = self.0.pipeline(&mut st, "nemo_sched_cmds", &[])?;
            let cb = self.0.cb(&mut st)?;
            unsafe {
                self.0.dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p);
                self.0.dev.cmd_push_constants(cb, self.0.layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
                self.0.dev.cmd_dispatch(cb, 1, 1, 1);
            }
            if st.dirty_xfer {
                self.0.barrier(cb, false);
                st.dirty_xfer = false;
                self.0.barrier_indirect(cb);
            } else {
                self.0.barrier_compute_and_indirect(cb);
            }
            if st.force_sync { self.0.flush(&mut st)?; }
        }
        let ws = self.wspec(ty);
        for b in 0..3 {
            let (kname, _) = ks[b].unwrap();
            let cmd = desc + 4 * (4 + 3 * b) as u64;
            self.run_indirect(kname, &ws, cmd,
                &[&w, &(stride as u64), &desc, &x, &y, &(rows as u32), &(cols as u32), &(xg as u32),
                  &(b as u32), &(bases[b] as u32), &lim])?;
        }
        Ok(())
    }
    fn nemo_sched_experts(&self, up_ty: GgmlType, up_rows: usize, up_cols: usize, up_w: u64, up_stride: usize, up_soa: bool,
                          dn_ty: GgmlType, dn_rows: usize, dn_cols: usize, dn_w: u64, dn_stride: usize, dn_soa: bool,
                          ids: u64, desc: u64, np: usize, k: usize, ne: usize,
                          latent: u64, act: u64, proj: u64, lim: f32) -> anyhow::Result<()> {
        use GgmlType::*;
        ensure!(ne > 0 && ne <= 512 && np > 0 && k > 0 && np % k == 0 && np / k <= 4,
            "nemo_moe_sched: ne={ne} np={np} k={k}");
        ensure!((latent & 15) == 0 && (act & 15) == 0, "nemo_sched_experts: activation alignment latent={latent:#x} act={act:#x}");
        let side = |ty: GgmlType, rows: usize, cols: usize, w: u64, stride: usize, soa: bool|
            -> anyhow::Result<([(&'static str, usize); 3], [u32; 3])> {
            ensure!(matches!(ty, MXFP4 | IQ3S | IQ3XXS), "nemo_sched_gemv: unsupported type {ty:?}");
            ensure!(rows > 0 && cols % 256 == 0 && fast_moe_gemv_aligned(ty, w, stride) && self.fast_float_gemv(ty)
                && (!soa || ((w & 15) == 0 && (stride & 15) == 0)),
                "nemo_sched_gemv: shape/alignment rows={rows} cols={cols} soa={soa} w={w:#x} stride={stride}");
            let e2 = soa && is_mxfp4_e2(ty, rows, cols, stride);
            let e3 = soa && is_mxfp4_e3_dn(ty, rows, cols, stride);
            let mut ks = [("", 0usize); 3];
            let mut xs = [0u32; 3];
            for b in 0..3 {
                let (name, rpw) = fast_sched_moe_kernel(ty, b, cols, soa)
                    .with_context(|| format!("nemo_sched_gemv: no kernel for {ty:?} cols={cols} soa={soa}"))?;
                ks[b] = (e3_dn_name(e2_name(name, e2), e3), rpw);
                xs[b] = rows.div_ceil(rpw) as u32;
            }
            Ok((ks, xs))
        };
        let (ku, xu) = side(up_ty, up_rows, up_cols, up_w, up_stride, up_soa)?;
        let (kd, xd) = side(dn_ty, dn_rows, dn_cols, dn_w, dn_stride, dn_soa)?;
        {
            // Dispatch nemo_moe_sched with a single combined COMPUTE -> COMPUTE|DRAW_INDIRECT barrier
            // instead of barrier_compute (from self.run) followed by a separate barrier_indirect.
            let mut pc = Vec::with_capacity(44);
            for a in [&ids as &dyn Arg, &desc, &(np as u32), &(k as u32), &(ne as u32),
                      &xu[0], &xu[1], &xu[2], &xd[0], &xd[1], &xd[2]] { a.put(&mut pc); }
            let mut st = self.0.st();
            let p = self.0.pipeline(&mut st, "nemo_moe_sched", &[])?;
            let cb = self.0.cb(&mut st)?;
            unsafe {
                self.0.dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p);
                self.0.dev.cmd_push_constants(cb, self.0.layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
                self.0.dev.cmd_dispatch(cb, 1, 1, 1);
            }
            if st.dirty_xfer {
                self.0.barrier(cb, false);
                st.dirty_xfer = false;
                self.0.barrier_indirect(cb);
            } else {
                self.0.barrier_compute_and_indirect(cb);
            }
            if st.force_sync { self.0.flush(&mut st)?; }
        }
        let n_buckets = if np / k <= 2 { 2 } else { 3 };
        let caps = [np, np / 2, np / 3];
        let bases = [0usize, caps[0], caps[0] + caps[1]];
        let ws_u = self.wspec(up_ty);
        self.batch(&mut || {
            for b in 0..n_buckets {
                let cmd = desc + 4 * (4 + 3 * b) as u64;
                self.run_indirect(ku[b].0, &ws_u, cmd,
                    &[&up_w, &(up_stride as u64), &desc, &latent, &act, &(up_rows as u32), &(up_cols as u32),
                      &(k as u32), &(b as u32), &(bases[b] as u32), &lim])?;
            }
            Ok(())
        })?;
        let ws_d = self.wspec(dn_ty);
        self.batch(&mut || {
            for b in 0..n_buckets {
                let cmd = desc + 4 * (13 + 3 * b) as u64;
                self.run_indirect(kd[b].0, &ws_d, cmd,
                    &[&dn_w, &(dn_stride as u64), &desc, &act, &proj, &(dn_rows as u32), &(dn_cols as u32),
                      &1u32, &(b as u32), &(bases[b] as u32), &0.0f32])?;
            }
            Ok(())
        })?;
        Ok(())
    }
    fn moe_gemv_unique_relu_soa(&self, ty: GgmlType, rows: usize, cols: usize, w: u64, stride: usize, ids: u64, k: usize, x: u64, x_stride: usize, xg: usize, y: u64, lim: f32, soa: bool) -> anyhow::Result<()> {
        if x_stride == cols && cols % 256 == 0 && (x & 15) == 0 && fast_moe_gemv_aligned(ty, w, stride) && xg > 0 && k % xg == 0 && self.fast_float_gemv(ty) {
            if soa && (w & 15) == 0 && (stride & 15) == 0 && let Some((kname, rpw)) = fast_moe_gemv_soa_kernel(ty, cols) {
                let kname = e3_dn_name(e2_name(kname, is_mxfp4_e2(ty, rows, cols, stride)), is_mxfp4_e3_dn(ty, rows, cols, stride));
                let ws = self.wspec(ty);
                return self.run(kname, &ws, [rows.div_ceil(rpw), k, 1],
                    &[&w, &ids, &x, &y, &(stride as u64), &(rows as u32), &(cols as u32), &(xg as u32), &lim]);
            }
            if let Some((kname, rpw)) = fast_moe_gemv_kernel(ty, cols) {
                let ws = self.wspec(ty);
                return self.run(kname, &ws, [rows.div_ceil(rpw), k, 1],
                    &[&w, &ids, &x, &y, &(stride as u64), &(rows as u32), &(cols as u32), &(xg as u32), &lim]);
            }
        }
        self.moe_gemv_unique_soa(ty, rows, cols, w, stride, ids, k, x, x_stride, xg, y, None, 0, soa)?;
        if lim > 0.0 { self.order_dispatch()?; self.relu_sqr(y, k * rows, lim)?; }
        Ok(())
    }
    fn supports_soa(&self) -> bool {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let off = *OFF.get_or_init(|| std::env::var_os("STRATA_VK_NOSOA").is_some() || std::env::var_os("STRATA_VK_NOFAST_GEMV").is_some() || std::env::var_os("STRATA_VK_NOFAST_GEMVN").is_some());
        self.0.coop8 && !self.0.wave64 && !off
    }
    fn supports_mxfp4_e2(&self) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| std::env::var("STRATA_VK_MXFP4_E2").as_deref() != Ok("0"));
        on && self.supports_soa()
    }
    fn repack_soa_mxfp4_e2(&self, rows: usize, n_mats: usize, src_stride: usize, dst_stride: usize, src: u64, dst: u64) -> anyhow::Result<bool> {
        ensure!(rows > 0 && n_mats > 0, "repack_soa_mxfp4_e2: empty input");
        ensure!(src_stride == rows * crate::nemochonk::mxfp4_e2::NEMO_UP_NB * 17, "repack_soa_mxfp4_e2: bad src_stride {src_stride}");
        ensure!(dst_stride == crate::nemochonk::mxfp4_e2::e2_stride(rows), "repack_soa_mxfp4_e2: bad dst_stride {dst_stride}");
        ensure!((dst & 15) == 0 && (dst_stride & 15) == 0, "repack_soa_mxfp4_e2: dst and stride must be 16-byte aligned");
        let flag = self.alloc(4)?;
        self.memset(&flag)?;
        self.run("repack_soa_mxfp4_e2", &[], [rows.div_ceil(256), n_mats, 1],
            &[&src, &dst, &(src_stride as u64), &(dst_stride as u64), &flag.addr(), &(rows as u32), &(n_mats as u32)])?;
        let f: Vec<u32> = (self as &dyn Backend).get(&flag, 0, 1)?;
        Ok(f[0] == 0)
    }
    fn repack_soa_mxfp4_e3_dn(&self, rows: usize, n_mats: usize, src_stride: usize, dst_stride: usize, src: u64, dst: u64) -> anyhow::Result<bool> {
        ensure!(rows > 0 && n_mats > 0, "repack_soa_mxfp4_e3_dn: empty input");
        ensure!(src_stride == rows * crate::nemochonk::mxfp4_e2::NEMO_DN_NB * 17, "repack_soa_mxfp4_e3_dn: bad src_stride {src_stride}");
        ensure!(dst_stride == crate::nemochonk::mxfp4_e2::e3_dn_stride(rows), "repack_soa_mxfp4_e3_dn: bad dst_stride {dst_stride}");
        ensure!((dst & 15) == 0 && (dst_stride & 15) == 0, "repack_soa_mxfp4_e3_dn: dst and stride must be 16-byte aligned");
        let flag = self.alloc(4)?;
        self.memset(&flag)?;
        self.run("repack_soa_mxfp4_e3_dn", &[], [rows.div_ceil(256), n_mats, 1],
            &[&src, &dst, &(src_stride as u64), &(dst_stride as u64), &flag.addr(), &(rows as u32), &(n_mats as u32)])?;
        let f: Vec<u32> = (self as &dyn Backend).get(&flag, 0, 1)?;
        Ok(f[0] == 0)
    }
    fn repack_soa(&self, ty: GgmlType, rows: usize, cols: usize, n_mats: usize, stride: usize, src: u64, dst: u64) -> anyhow::Result<()> {
        use GgmlType::*;
        ensure!(matches!(ty, Q6K | Q8_0 | MXFP4 | IQ3S | IQ3XXS), "repack_soa: unsupported type {ty:?}");
        ensure!(cols.is_multiple_of(256), "repack_soa: cols {cols} must be a multiple of 256");
        ensure!((dst & 15) == 0 && (stride & 15) == 0, "repack_soa: dst and stride must be 16-byte aligned");
        let nb = cols / ty.block_elems();
        let n_blocks = rows * nb;
        ensure!(n_blocks * ty.block_bytes() == stride, "repack_soa: stride mismatch");
        self.run("repack_soa", &self.wspec(ty), [n_blocks.div_ceil(256), n_mats, 1],
            &[&src, &dst, &(stride as u64), &(n_blocks as u32), &(n_mats as u32)])
    }
    fn nemo_moe_combine_norm_batch(&self, down: u64, wts: u64, rnorm: u64, y: u64, nl: usize, k: usize, eps: f32, nt: usize) -> anyhow::Result<()> {
        anyhow::ensure!(nl <= 1024, "nemo_moe_combine_norm: nl {nl} > 1024");
        self.run("nemo_moe_combine_norm", &[0, (nt > 1) as u32], [nt, 1, 1], &[&down, &wts, &rnorm, &y, &(nl as u32), &(k as u32), &eps])
    }
    fn dequant(&self, w: &GpuTensor, rows: usize, out: u64) -> anyhow::Result<()> {
        self.run("dequant", &self.wspec(w.ty), [rows, 1, 1], &[&w.ptr, &out, &gemv_cols(0, w.ty, w.cols)?, &w.scale])
    }
    fn quant_xq(&self, x: u64, x_stride: usize, n: usize, nt: usize, out: u64) -> anyhow::Result<()> {
        self.run("quant_xq", &[self.0.llama], [n.div_ceil(256), nt, 1], &[&x, &out, &0u64, &(x_stride as u32), &(n as u32)])
    }
    // The SwiGLU computed while quantizing x for the GEMV: one dispatch fewer (on CUDA a separate quantization lost).
    fn swiglu_q(&self, g: u64, u: u64, n: usize, rows: usize, xq: u64) -> anyhow::Result<u64> {
        self.run("swiglu_q", &[self.0.llama], [n.div_ceil(256), rows, 1], &[&g, &xq, &u, &(n as u32), &(n as u32)])?;
        Ok(xq)
    }
    fn rms_norm(&self, x: u64, x_stride: usize, w: u64, out: u64, out_stride: usize, n: usize, rows: usize, eps: f32) -> anyhow::Result<()> {
        self.rms_norm_q(x, x_stride, w, out, out_stride, n, rows, eps, 0, 0)
    }
    fn rms_norm_q(&self, x: u64, x_stride: usize, w: u64, out: u64, out_stride: usize, n: usize, rows: usize, eps: f32, xq: u64, res: u64) -> anyhow::Result<()> {
        self.run("rms_norm", &[self.0.llama, (res != 0) as u32, 0, 0], [rows, 1, 1], &[&x, &w, &out, &xq, &(x_stride as u32), &(out_stride as u32), &(n as u32), &eps, &0u64, &0f64, &0u32, &0u32, &res, &0u64, &0u64, &0u64, &0u64])
    }
    fn rms_norm_f16(&self, x: u64, x_stride: usize, w: u64, out: u64, out_stride: usize, out16: u64,
                    n: usize, rows: usize, eps: f32) -> anyhow::Result<bool> {
        if out_stride != n || (out16 & 1) != 0 { return Ok(false); }
        self.run("rms_norm_f16", &[self.0.llama, 0, 0, 0], [rows, 1, 1],
            &[&x, &w, &out, &0u64, &(x_stride as u32), &(out_stride as u32), &(n as u32), &eps, &0u64, &0f64, &0u32, &0u32, &0u64, &0u64, &0u64, &0u64, &0u64, &out16])?;
        Ok(true)
    }
    fn rms_norm_rope(&self, x: u64, x_stride: usize, w: u64, out: u64, n: usize, rows: usize, eps: f32, per: usize, n_rot: usize, step: u64, base: f32) -> anyhow::Result<()> {
        self.rms_norm_rope_kv(x, x_stride, w, out, n, rows, eps, per, n_rot, step, base, 0, 0, 0)
    }
    fn rms_norm_rope_kv(&self, x: u64, x_stride: usize, w: u64, out: u64, n: usize, rows: usize, eps: f32, per: usize, n_rot: usize, step: u64, base: f32, v: u64, kc: u64, vc: u64) -> anyhow::Result<()> {
        self.rope_rows(x, x_stride, w, out, n, rows, eps, per, n_rot, step, base, v, kc, vc, 0)
    }
    fn kv_rows(&self) -> bool { self.0.llama == 0 }  // attn_decode_llama has no kvt
    fn rms_norm_rope_qk_rows(&self, q: u64, q_stride: usize, qw: u64, qo: u64, nh: usize, k: u64, kw: u64, ko: u64, nkv: usize, hd: usize, eps: f32, n_rot: usize,
                             step: u64, base: f32, v: u64, kvt: u64, nt: usize) -> anyhow::Result<()> {
        self.rope_rows(q, q_stride, qw, qo, hd, nt * nh, eps, nh, n_rot, step, base, 0, 0, 0, kvt)?;
        self.rope_rows(k, hd, kw, ko, hd, nt * nkv, eps, nkv, n_rot, step, base, v, 0, 0, kvt)
    }
    fn attn_rows(&self, q: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize, scale: f32, nt: usize, sink: u64, win: usize, kvt: u64, splits: usize) -> anyhow::Result<()> {
        self.attn(q, 0, 0, qg, out, part, step, nh, nkv, hd, scale, 0, nt, 0, 0, 0, sink, win, kvt, splits)
    }
    fn argmax_rows(&self, x: u64, n: usize, rows: usize, out: u64) -> anyhow::Result<()> {
        // One workgroup per row reads 1 MB (a 248320-token vocabulary) in ~25 us; 64 per row share it. The partials go
        // to the quantized-x scratch buffer, which no op reads before writing it.
        ensure!(rows * 64 * 8 <= XQ, "argmax_rows: {rows} rows");
        let part = self.1.addr();
        self.run("argmax_rows", &[0, 0], [64, rows, 1], &[&x, &part, &out, &(n as u32)])?;
        self.run("argmax_rows", &[0, 1], [rows, 1, 1], &[&x, &part, &out, &(n as u32)])
    }
    fn nemo_minp_auto(&self, x: u64, n: usize, rows: usize, min_p: f32, cap: usize) -> anyhow::Result<Option<Vec<Vec<(u32, f32)>>>> {
        if rows == 0 || rows > 16 || cap == 0 || cap > 256 || n == 0 || (x & 3) != 0
            || !(min_p > 0.0 && min_p <= 1.0) {
            return Ok(None);
        }
        let out = self.1.addr();
        let part_bytes = rows * 32 * 4;
        let cutoff_off = part_bytes;
        let count_off = cutoff_off + rows * 4;
        let ids_off = (count_off + rows * 4 + 15) & !15;
        let ids_bytes = rows * cap * 4;
        let vals_off = ids_off + ids_bytes;
        let total = vals_off + ids_bytes;
        if total > XQ { return Ok(None); }
        let part = out;
        let cutoff = out + cutoff_off as u64;
        let count = out + count_off as u64;
        let ids = out + ids_off as u64;
        let vals = out + vals_off as u64;
        let add = min_p.ln();
        self.run("nemo_minp_max", &[], [32, rows, 1], &[&x, &part, &(n as u32), &(rows as u32)])?;
        self.run("nemo_minp_max_final", &[], [rows, 1, 1], &[&part, &cutoff, &count, &(rows as u32), &add])?;
        self.run("nemo_minp_filter_ptr", &[], [32, rows, 1],
            &[&x, &ids, &vals, &count, &cutoff, &(n as u32), &(cap as u32)])?;
        let mut raw = vec![0u8; total];
        self.dtoh(&self.1, 0, &mut raw)?;
        let mut result = Vec::with_capacity(rows);
        for r in 0..rows {
            let c = u32::from_le_bytes(raw[count_off + 4 * r..count_off + 4 * r + 4].try_into().unwrap()) as usize;
            if c == 0 || c > cap { return Ok(None); }
            let mut row = Vec::with_capacity(c);
            for i in 0..c {
                let oid = ids_off + (r * cap + i) * 4;
                let ov = vals_off + (r * cap + i) * 4;
                let id = u32::from_le_bytes(raw[oid..oid + 4].try_into().unwrap());
                let v = f32::from_le_bytes(raw[ov..ov + 4].try_into().unwrap());
                if id as usize >= n || !v.is_finite() { return Ok(None); }
                row.push((id, v));
            }
            result.push(row);
        }
        Ok(Some(result))
    }
    fn nemo_minp_filter(&self, x: u64, n: usize, rows: usize, cutoffs: &[f32], cap: usize) -> anyhow::Result<Option<Vec<Vec<(u32, f32)>>>> {
        if rows == 0 || rows > 16 || cap == 0 || cap > 256 || n == 0 || cutoffs.len() != rows || (x & 3) != 0 {
            return Ok(None);
        }
        // Lock-free per-block bucket compaction (ascending token order, zero global atomics).
        if std::env::var("STRATA_VK_OLD_MINP").as_deref() != Ok("1") {
            let nb = n.div_ceil(256);
            let bcap = 4usize;
            let row_words = nb * (1 + 2 * bcap);
            let cut_bytes = ((rows * 4) + 15) & !15;
            let out_bytes = rows * row_words * 4;
            if cut_bytes + out_bytes <= XQ {
                let cut_buf = self.1.addr();
                let out_buf = cut_buf + cut_bytes as u64;
                (self as &dyn Backend).put(cutoffs, &self.1, 0)?;
                self.run("nemo_minp_pack", &[], [nb, rows, 1],
                    &[&x, &cut_buf, &out_buf, &(n as u32), &(nb as u32), &(bcap as u32)])?;
                let mut raw = vec![0u8; out_bytes];
                self.dtoh(&self.1, cut_bytes, &mut raw)?;
                let mut result = Vec::with_capacity(rows);
                let mut ok = true;
                for r in 0..rows {
                    let rb = r * row_words * 4;
                    let idx0 = rb + nb * 4;
                    let val0 = idx0 + nb * bcap * 4;
                    let mut row = Vec::new();
                    for blk in 0..nb {
                        let c = u32::from_le_bytes(raw[rb + 4 * blk..rb + 4 * blk + 4].try_into().unwrap()) as usize;
                        if c > bcap { ok = false; break; }
                        for i in 0..c {
                            let off = (blk * bcap + i) * 4;
                            let id = u32::from_le_bytes(raw[idx0 + off..idx0 + off + 4].try_into().unwrap());
                            let v = f32::from_le_bytes(raw[val0 + off..val0 + off + 4].try_into().unwrap());
                            if id as usize >= n || !v.is_finite() { ok = false; break; }
                            row.push((id, v));
                        }
                        if !ok || row.len() > cap { ok = false; break; }
                    }
                    if !ok || row.is_empty() { ok = false; break; }
                    result.push(row);
                }
                if ok { return Ok(Some(result)); }
            }
        }
        let out = self.1.addr();
        let entries = 64usize;
        let stride = cap * 8;
        if entries + rows * stride > XQ { return Ok(None); }
        self.memset(&Buf::new(out, 4 * rows, self.1.clone()))?;
        for (r, &cutoff) in cutoffs.iter().enumerate() {
            let cnt = out + 4 * r as u64;
            let ids = out + (entries + r * stride) as u64;
            let vals = ids + 4 * cap as u64;
            let xr = x + 4 * n as u64 * r as u64;
            self.run("nemo_minp_filter", &[], [32, 1, 1],
                &[&xr, &ids, &vals, &cnt, &(n as u32), &(cap as u32), &cutoff])?;
        }
        let mut raw = vec![0u8; entries + rows * stride];
        self.dtoh(&self.1, 0, &mut raw)?;
        let mut result = Vec::with_capacity(rows);
        for r in 0..rows {
            let c = u32::from_le_bytes(raw[4 * r..4 * r + 4].try_into().unwrap()) as usize;
            if c == 0 || c > cap { return Ok(None); }
            let base = entries + r * stride;
            let ids = &raw[base..base + 4 * cap];
            let vals = &raw[base + 4 * cap..base + 8 * cap];
            let mut row = Vec::with_capacity(c);
            for i in 0..c {
                let id = u32::from_le_bytes(ids[4 * i..4 * i + 4].try_into().unwrap());
                let v = f32::from_le_bytes(vals[4 * i..4 * i + 4].try_into().unwrap());
                if id as usize >= n || !v.is_finite() { return Ok(None); }
                row.push((id, v));
            }
            result.push(row);
        }
        Ok(Some(result))
    }

    fn topk_rows(&self, x: u64, n: usize, rows: usize, k: usize) -> anyhow::Result<Option<Vec<(u32, f32)>>> {
        const PARTS: usize = 32;
        const MAX_K: usize = 32;
        const MAX_ROWS: usize = 32;
        const PART_OFF: usize = 65536;
        if k == 0 || k > n || k > MAX_K || rows == 0 || rows > MAX_ROWS || n == 0 || n > i32::MAX as usize {
            return Ok(None);
        }
        let n_out = rows * k;
        if n_out * 8 > PART_OFF || PART_OFF + rows * PARTS * k * 8 > XQ {
            return Ok(None);
        }
        // Keep multi-candidate partial lists private and map only the compact output.
        let cached = self.7.get_or_init(|| self.alloc_readback(MAX_ROWS * MAX_K * 8)).as_ref();
        let result = cached.unwrap_or(&self.1);
        let out = result.addr();
        let part = self.1.addr() + PART_OFF as u64;
        if k == 1 && self.0.single_top1 && cached.is_some() {
            self.run("topk_rows", &[0, 0, 1], [PARTS, rows, 1], &[&x, &part, &out, &(n as u32), &1u32])?;
            let mut pairs = [[0i32; 2]; MAX_ROWS * PARTS];
            let dst = unsafe { std::slice::from_raw_parts_mut(pairs.as_mut_ptr().cast::<u8>(), rows * PARTS * 8) };
            self.dtoh(result, 0, dst)?;
            let mut winners = Vec::with_capacity(rows);
            for row in pairs[..rows * PARTS].chunks_exact(PARTS) {
                let (mut index, mut value) = (n as u32, f32::NEG_INFINITY);
                for &[bits, id] in row {
                    let v = f32::from_bits(bits as u32);
                    let id = id as u32;
                    if id < n as u32 && (v > value || (v == value && id < index)) {
                        (index, value) = (id, v);
                    }
                }
                if !value.is_finite() { return Ok(None); }
                winners.push((index, value));
            }
            return Ok(Some(winners));
        }
        self.run("topk_rows", &[0, 0], [PARTS, rows, 1], &[&x, &part, &out, &(n as u32), &(k as u32)])?;
        self.run("topk_rows", &[0, 1], [rows, 1, 1], &[&x, &part, &out, &(n as u32), &(k as u32)])?;
        let mut raw = [[0i32; 2]; MAX_ROWS * MAX_K];
        let dst = unsafe { std::slice::from_raw_parts_mut(raw.as_mut_ptr().cast::<u8>(), n_out * 8) };
        self.dtoh(result, 0, dst)?;
        let mut res = Vec::with_capacity(n_out);
        for &[vb, idx] in &raw[..n_out] {
            if idx < 0 || (idx as usize) >= n {
                return Ok(None);
            }
            let v = f32::from_bits(vb as u32);
            if !v.is_finite() {
                return Ok(None);
            }
            res.push((idx as u32, v));
        }
        Ok(Some(res))
    }
    fn l2_norm(&self, x: u64, n: usize, per: usize, stride: usize, rows: usize, eps: f32) -> anyhow::Result<()> {
        self.run("l2_norm", &[], [rows, 1, 1], &[&x, &(n as u32), &(per as u32), &(stride as u32), &eps])
    }
    fn rope_pairs(&self, x: u64, stride: usize, heads: usize, per: usize, n_rot: usize, step: u64, base: f32, lo: usize, hi: usize) -> anyhow::Result<()> {
        let ts = (base as f64).powf(-2.0 / n_rot as f64);
        self.run("rope_neox", &[], [heads / per, 1, 1], &[&x, &step, &Ts(ts, self.0.fp64), &(stride as u32), &(per as u32), &(n_rot as u32), &(lo as u32), &(hi as u32), &0u32, &0u32, &0u32, &0u32, &0u32])
    }
    fn rope_interleaved(&self, x: u64, stride: usize, heads: usize, per: usize, n_rot: usize, pos: u64, base: f32, sections: [usize; 4], inc: [bool; 4]) -> anyhow::Result<()> {
        let [t, y, z, _] = sections.map(|n| n as u32);
        let period = sections.iter().sum::<usize>() as u32;
        let mask = inc.iter().enumerate().fold(0u32, |m, (i, &v)| m | ((v as u32) << i));
        let ts = (base as f64).powf(-2.0 / n_rot as f64);
        self.run("rope_neox", &[], [heads / per, 1, 1], &[&x, &pos, &Ts(ts, self.0.fp64), &(stride as u32), &(per as u32), &(n_rot as u32), &0u32, &((n_rot / 2) as u32), &t, &y, &z, &period, &mask])
    }
    fn add(&self, x: u64, y: u64, n: usize) -> anyhow::Result<()> { self.run("add", &[], [n.div_ceil(256), 1, 1], &[&x, &y, &(n as u32)]) }
    fn swiglu(&self, g: u64, u: u64, n: usize) -> anyhow::Result<()> { self.run("swiglu", &[], [n.div_ceil(256), 1, 1], &[&g, &u, &(n as u32)]) }
    fn nemo_moe_lat_fused(&self, w: &GpuTensor, down: u64, wts: u64, rnorm: u64, shared: u64, out: u64,
                          ys: usize, nl: usize, k: usize, eps: f32) -> anyhow::Result<bool> {
        if w.ty != GgmlType::Q8_0 || !w.soa || w.scale != 1.0 || nl != 768 || w.cols != nl
            || w.rows == 0 || !w.cols.is_multiple_of(32) || (w.ptr & 15) != 0 || (out & 3) != 0
            || (shared & 3) != 0 || (down & 15) != 0 || (wts & 3) != 0 || (rnorm & 15) != 0 || ys < w.rows {
            return Ok(false);
        }
        self.run("nemo_moe_lat_fused", &[], [w.rows.div_ceil(32), 1, 1],
            &[&down, &wts, &rnorm, &shared, &out, &w.ptr, &(w.rows as u32), &(w.cols as u32),
              &(ys as u32), &(nl as u32), &(k as u32), &2u32, &eps])?;
        Ok(true)
    }
    fn nemo_moe_lat_fused_m1(&self, w: &GpuTensor, down: u64, wts: u64, rnorm: u64, shared: u64, out: u64,
                             ys: usize, nl: usize, k: usize, eps: f32) -> anyhow::Result<bool> {
        if w.ty != GgmlType::Q8_0 || !w.soa || w.scale != 1.0 || nl != 768 || w.cols != nl
            || w.rows == 0 || !w.cols.is_multiple_of(32) || (w.ptr & 15) != 0 || (out & 3) != 0
            || (shared & 3) != 0 || (down & 15) != 0 || (wts & 3) != 0 || (rnorm & 15) != 0 || ys < w.rows {
            return Ok(false);
        }
        self.run("nemo_moe_lat_fused_m1", &[], [w.rows.div_ceil(32), 1, 1],
            &[&down, &wts, &rnorm, &shared, &out, &w.ptr, &(w.rows as u32), &(w.cols as u32),
              &(ys as u32), &(nl as u32), &(k as u32), &1u32, &eps])?;
        Ok(true)
    }
    fn swiglu_f16(&self, g: u64, u: u64, out16: u64, n: usize) -> anyhow::Result<bool> {
        self.run("swiglu_f16", &[], [n.div_ceil(256), 1, 1], &[&g, &u, &(n as u32), &out16])?;
        Ok(true)
    }
    fn relu_sqr(&self, x: u64, n: usize, lim: f32) -> anyhow::Result<()> { self.run("relu_sqr", &[], [n.div_ceil(256), 1, 1], &[&x, &(n as u32), &lim]) }
    fn nemo_read(&self, x: u64, w: u64, norm: u64, o: u64, n: usize, eps: f32) -> anyhow::Result<()> {
        self.run("nemo_read", &[], [1, 1, 1], &[&x, &w, &norm, &o, &(n as u32), &eps])
    }
    fn nemo_read_batch(&self, x: u64, w: u64, norm: u64, o: u64, n: usize, eps: f32, nt: usize) -> anyhow::Result<()> {
        self.run("nemo_read_batch", &[], [1, nt, 1], &[&x, &w, &norm, &o, &(n as u32), &eps])
    }
    fn nemo_read_pair(&self, x: u64, reads: [[u64; 3]; 2], n: usize, eps: f32, nt: usize) -> anyhow::Result<()> {
        let [[w, norm, o], [rw, rn, ro]] = reads;
        self.run("nemo_read_pair", &[], [2, nt, 1], &[&x, &(n as u32), &eps, &w, &norm, &o, &rw, &rn, &ro])
    }
    fn nemo_read_raw(&self, x: u64, w: u64, o: u64, n: usize, nt: usize) -> anyhow::Result<()> {
        self.run("nemo_read_raw", &[], [1, nt, 1], &[&x, &w, &o, &(n as u32)])
    }
    fn nemo_write(&self, x: u64, mix: u64, wr: u64, u: u64, n: usize) -> anyhow::Result<()> {
        self.run("nemo_write", &[], [n.div_ceil(256), 1, 1], &[&x, &mix, &wr, &u, &0u64, &(n as u32)])
    }
    fn nemo_wr(&self, x: u64, mix: u64, wr: u64, u: u64, u2: u64, rc: u64, nc: u64, oc: u64, rr: u64, nr: u64, or: u64, n: usize, eps: f32) -> anyhow::Result<()> {
        if n <= 3072 && n.is_multiple_of(4) && (x & 15) == 0 && (u & 15) == 0 && (u2 & 15) == 0 && (nc & 15) == 0 && (nr & 15) == 0 && (oc & 15) == 0 && (or & 15) == 0 {
            return self.run("nemo_wr", &[], [1, 1, 1], &[&x, &mix, &wr, &u, &u2, &rc, &nc, &oc, &rr, &nr, &or, &(n as u32), &eps]);
        }
        if u != 0 {
            if u2 != 0 { self.nemo_write_add(x, mix, wr, u, u2, n)?; }
            else { self.nemo_write(x, mix, wr, u, n)?; }
        }
        self.nemo_read(x, rc, nc, oc, n, eps)?;
        if or != 0 { self.nemo_read(x, rr, nr, or, n, eps)?; }
        Ok(())
    }
    fn nemo_write_add(&self, x: u64, mix: u64, wr: u64, u: u64, u2: u64, n: usize) -> anyhow::Result<()> {
        self.run("nemo_write", &[], [n.div_ceil(256), 1, 1], &[&x, &mix, &wr, &u, &u2, &(n as u32)])
    }
    fn nemo_write_batch(&self, x: u64, mix: u64, wr: u64, u: u64, n: usize, nt: usize) -> anyhow::Result<()> {
        self.run("nemo_write_batch", &[], [n.div_ceil(256), nt, 1], &[&x, &mix, &wr, &u, &(n as u32)])
    }
    fn nemo_write_read(&self, x: u64, mix: u64, wr: u64, u: u64, w: u64, norm: u64, o: u64, n: usize, eps: f32, nt: usize) -> anyhow::Result<()> {
        if n <= 4096 {
            return self.run("nemo_write_read", &[], [1, nt, 1], &[&x, &mix, &wr, &u, &w, &norm, &o, &(n as u32), &eps]);
        }
        self.nemo_write_batch(x, mix, wr, u, n, nt)?;
        self.nemo_read_batch(x, w, norm, o, n, eps, nt)
    }
    fn nemo_write_read_pair(&self, x: u64, mix: u64, wr: u64, u: u64, reads: [[u64; 3]; 2], n: usize, eps: f32, nt: usize) -> anyhow::Result<()> {
        if n <= 4096 {
            let v4_ok = !self.0.wave64 && n.is_multiple_of(4)
                && ((x | u | reads[0][1] | reads[0][2] | reads[1][1] | reads[1][2]) & 15) == 0
                && std::env::var_os("STRATA_VK_NO_WR_V4").is_none();
            let sh = if v4_ok { "nemo_write_read_pair_v4" } else { "nemo_write_read_pair" };
            return self.run(sh, &[], [1, nt, 1],
                &[&x, &mix, &wr, &u, &reads[0][0], &reads[0][1], &reads[0][2], &reads[1][0], &reads[1][1], &reads[1][2], &(n as u32), &eps]);
        }
        self.nemo_write_batch(x, mix, wr, u, n, nt)?;
        self.nemo_read_pair(x, reads, n, eps, nt)
    }
    fn nemo_kv(&self, k: u64, v: u64, ik: u64, nw: u64, nb: u64, kc: u64, vc: u64, ic: u64, pos: usize, hd: usize, id: usize, eps: f32) -> anyhow::Result<()> {
        anyhow::ensure!(id <= 256, "nemo_kv: indexer width {id} is over 256");
        self.run("nemo_kv", &[], [1, 1, 1], &[&k, &v, &ik, &nw, &nb, &kc, &vc, &ic, &(pos as u32), &(hd as u32), &(id as u32), &eps])
    }
    fn nemo_kv_batch(&self, k: u64, v: u64, ik: u64, nw: u64, nb: u64, kc: u64, vc: u64, ic: u64, pos: usize, nt: usize, hd: usize, id: usize, eps: f32) -> anyhow::Result<()> {
        anyhow::ensure!(id <= 256, "nemo_kv_batch: indexer width {id} is over 256");
        if nt == 0 { return Ok(()); }
        self.run("nemo_kv", &[], [nt, 1, 1], &[&k, &v, &ik, &nw, &nb, &kc, &vc, &ic, &(pos as u32), &(hd as u32), &(id as u32), &eps])
    }
    fn nemo_attn(&self, q: u64, kc: u64, vc: u64, o: u64, n: usize, hd: usize, nh: usize, scale: f32) -> anyhow::Result<()> {
        anyhow::ensure!(n <= 2048 && hd <= 256, "nemo_attn: {n} keys of {hd} are over the kernel's limits");
        if self.0.coop8 && !self.0.wave64 && hd == 256 && ((q | kc | vc | o) & 15) == 0
            && self.0.smem_limit >= 12800 && std::env::var_os("STRATA_VK_NO_ATTN_SV").is_none()
        {
            return self.run("nemo_attn_sv1024", &[], [nh, 1, 1], &[&q, &kc, &vc, &o, &(n as u32), &(hd as u32), &scale]);
        }
        self.run("nemo_attn", &[], [nh, 1, 1], &[&q, &kc, &vc, &o, &(n as u32), &(hd as u32), &scale])
    }
    fn nemo_pair10(&self, rows: usize, cols: usize, w: u64, stride: usize, ids: u64,
                   x: u64, xg: usize, y: u64, lim: f32) -> anyhow::Result<bool> {
        let (name, rpw) = match (rows, cols, xg) {
            (4096, 768, 10) => (e2_name("nemo_pair128", is_mxfp4_e2(GgmlType::MXFP4, rows, cols, stride)), 64),
            (768, 4096, 1) => (e3_dn_name("nemo_pair256", is_mxfp4_e3_dn(GgmlType::MXFP4, rows, cols, stride)), 64),
            _ => return Ok(false),
        };
        if (w | x | stride as u64) & 15 != 0 { return Ok(false); }
        self.run(name, &self.wspec(GgmlType::MXFP4), [rows / rpw, 20, 1],
            &[&w, &ids, &x, &y, &(stride as u64), &(rows as u32), &(cols as u32), &(xg as u32), &lim])?;
        Ok(true)
    }
    fn nemo_index_norm(&self, x: u64, w: u64, b: u64, y: u64, n: usize, nt: usize, eps: f32) -> anyhow::Result<()> {
        self.run("nemo_index_norm", &[], [nt, 1, 1], &[&x, &w, &b, &y, &(n as u32), &eps])
    }
    fn nemo_select(&self, q: u64, w: u64, k: u64, scratch: u64, ids: u64, nt: usize, nk: usize, scale: f32) -> anyhow::Result<()> {
        anyhow::ensure!(self.nemo_sparse_ok(), "vulkan: Nemo sparse attention needs 512-thread workgroups and {} bytes shared memory (device shared limit {})", self.0.nemo_attn_smem, self.0.smem_limit);
        let qtiles = std::env::var("STRATA_VK_NEMO_SCORE_TILE_Q").as_deref() != Ok("0");
        let (shader, grid) = if self.0.nemo_score_tile && (q | k) & 15 == 0 {
            if qtiles { ("nemo_scores_tile_q24", [nk.div_ceil(32), nt.div_ceil(24), 1]) }
            else { ("nemo_scores_tile", [nk.div_ceil(32), nt.div_ceil(4), 1]) }
        } else {
            ("nemo_scores", [nk.div_ceil(8), nt, 1])
        };
        self.run(shader, &[], grid, &[&q, &w, &k, &scratch, &(nt as u32), &(nk as u32), &scale])?;
        let select = if self.0.nemo_wide { "nemo_select_wide" } else { "nemo_select" };
        self.run(select, &[], [nt, 1, 1], &[&scratch, &ids, &(nt as u32), &(nk as u32)])
    }

    fn nemo_attend(&self, q: u64, k: u64, v: u64, ids: u64, out: u64, p0: usize, nt: usize, nh: usize, scale: f32) -> anyhow::Result<()> {
        anyhow::ensure!(self.nemo_sparse_ok(), "vulkan: Nemo sparse attention needs 512-thread workgroups and {} bytes shared memory (device shared limit {})", self.0.nemo_attn_smem, self.0.smem_limit);
        // `STRATA_VK_NEMO_ATTEND_OPT=0` restores the original one-head kernel for controls.
        if std::env::var("STRATA_VK_NEMO_ATTEND_OPT").as_deref() == Ok("0") {
            return self.run("nemo_attend", &[], [nh, nt, 1], &[&q, &k, &v, &ids, &out, &(p0 as u32), &(nh as u32), &scale]);
        }
        // The optimized kernels need 512-thread workgroups and their shared memory; unsupported devices keep the original kernel.
        if !self.0.nemo_wg512 || self.0.smem_limit < self.0.nemo_attn_fast_smem {
            return self.run("nemo_attend", &[], [nh, nt, 1], &[&q, &k, &v, &ids, &out, &(p0 as u32), &(nh as u32), &scale]);
        }
        // Two heads per workgroup share selected IDs and K/V reads (24.5 KiB shared).
        // At small batches one head per workgroup keeps more blocks active across the cores.
        if nh % 2 == 0 && nt >= 7 && self.0.smem_limit >= self.0.nemo_attend2_smem {
            return self.run("nemo_attend2", &[], [nh / 2, nt, 1], &[&q, &k, &v, &ids, &out, &(p0 as u32), &(nh as u32), &scale]);
        }
        self.run("nemo_attend_fast", &[], [nh, nt, 1], &[&q, &k, &v, &ids, &out, &(p0 as u32), &(nh as u32), &scale])
    }
    fn nemo_f16_kv(&self) -> bool { true }
    fn nemo_kv_f16(&self, k: u64, v: u64, ik: u64, nw: u64, nb: u64, kc: u64, vc: u64, ic: u64, pos: usize, hd: usize, id: usize, eps: f32) -> anyhow::Result<()> {
        anyhow::ensure!(id <= 256, "nemo_kv_f16: indexer width {id} is over 256");
        self.run("nemo_kv_f16", &[], [1, 1, 1], &[&k, &v, &ik, &nw, &nb, &kc, &vc, &ic, &(pos as u32), &(hd as u32), &(id as u32), &eps])
    }
    fn nemo_kv_batch_f16(&self, k: u64, v: u64, ik: u64, nw: u64, nb: u64, kc: u64, vc: u64, ic: u64, pos: usize, nt: usize, hd: usize, id: usize, eps: f32) -> anyhow::Result<()> {
        anyhow::ensure!(id <= 256, "nemo_kv_batch_f16: indexer width {id} is over 256");
        if nt == 0 { return Ok(()); }
        self.run("nemo_kv_f16", &[], [nt, 1, 1], &[&k, &v, &ik, &nw, &nb, &kc, &vc, &ic, &(pos as u32), &(hd as u32), &(id as u32), &eps])
    }
    fn nemo_index_query_rows(&self) -> usize {
        if self.0.nemo_index_cm { 16 } else { 1 }
    }
    fn nemo_select_f16(&self, q: u64, w: u64, k: u64, scratch: u64, ids: u64, nt: usize, nk: usize, scale: f32) -> anyhow::Result<()> {
        anyhow::ensure!(self.nemo_sparse_ok(), "vulkan: Nemo sparse attention needs 512-thread workgroups and {} bytes shared memory (device shared limit {})", self.0.nemo_attn_smem, self.0.smem_limit);
        // Opt-in exact sampled-threshold filtered Lightning Indexer (STRATA_VK_NEMO_INDEX_FILTER=1).
        // Zero approximation: pigeonhole lower bound guarantees all true top-2048 keys survive;
        // falls back to dense scores + nemo_select_wide on any row overflow.
        let use_filter = std::env::var("STRATA_VK_NEMO_INDEX_FILTER").as_deref() == Ok("1");
        if use_filter && nk >= 49_152 && nt > 0 && nt <= 8 && self.nemo_select_f16_filtered(q, w, k, ids, nt, nk, 16_384, scale)? {
            return Ok(());
        }
        let qtiles = std::env::var("STRATA_VK_NEMO_SCORE_TILE_Q").as_deref() != Ok("0");
        let (shader, grid) = if self.0.nemo_index_cm && nt >= 16 && (q | k) & 15 == 0 {
            // Half-rounded queries can change rankings near the cutoff.
            ("nemo_scores_cm_f16", [nk.div_ceil(64), nt.div_ceil(16), 1])
        } else if self.0.nemo_score_tile && (q | k) & 15 == 0 {
            if qtiles { ("nemo_scores_tile_q24_f16", [nk.div_ceil(32), nt.div_ceil(24), 1]) }
            else { ("nemo_scores_tile_f16", [nk.div_ceil(32), nt.div_ceil(4), 1]) }
        } else {
            ("nemo_scores_f16", [nk.div_ceil(8), nt, 1])
        };
        self.run(shader, &[], grid, &[&q, &w, &k, &scratch, &(nt as u32), &(nk as u32), &scale])?;
        let bound = self.0.nemo_bound && nk >= 65536
            && match std::env::var("STRATA_VK_NEMO_BOUND").as_deref() {
                Ok("0") => false,
                Ok("1") => true,
                _ => nt <= 8,
            };
        let select = if bound { "nemo_select_bound" } else if self.0.nemo_wide { "nemo_select_wide" } else { "nemo_select" };
        self.run(select, &[], [nt, 1, 1], &[&scratch, &ids, &(nt as u32), &(nk as u32)])
    }
    fn nemo_attend_f16(&self, q: u64, k: u64, v: u64, ids: u64, out: u64, p0: usize, nt: usize, nh: usize, scale: f32) -> anyhow::Result<()> {
        anyhow::ensure!(self.nemo_sparse_ok(), "vulkan: Nemo sparse attention needs 512-thread workgroups and {} bytes shared memory (device shared limit {})", self.0.nemo_attn_smem, self.0.smem_limit);
        if std::env::var("STRATA_VK_NEMO_ATTEND_OPT").as_deref() == Ok("0") {
            return self.run("nemo_attend_f16", &[], [nh, nt, 1], &[&q, &k, &v, &ids, &out, &(p0 as u32), &(nh as u32), &scale]);
        }
        // Split-KV GQA-16 shared-KV path: measured 1.46x faster at nt=1 on M1 Max (458 -> 314 us)
        // by filling all 32 GPU cores while reading each K/V row once across all 16 query heads.
        // At nt>=2, nemo_attend_fast_f16 already saturates the cores and stays faster.
        let use_split = std::env::var("STRATA_VK_NEMO_ATTEND_SPLIT").as_deref() != Ok("0");
        if use_split && nh == 16 && nt == 1 && p0 >= 64 && self.0.smem_limit >= self.0.nemo_attend_split_smem {
            let splits = 32usize;
            let need = nt * splits * nh * 260 * 4;
            let part_addr = {
                let mut st = self.0.st();
                if st.nemo_split.is_none_or(|(_, _, _, sz)| sz < need) {
                    let alloc_sz = need.max(16 * splits * nh * 260 * 4);
                    let (buf, mem, _) = self.0.buffer(alloc_sz, DEVICE, false)?;
                    let addr = unsafe { self.0.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) };
                    if let Some((ob, om, ..)) = st.nemo_split.replace((buf, mem, addr, alloc_sz)) {
                        let _ = self.0.flush(&mut st);
                        unsafe { self.0.dev.destroy_buffer(ob, None); self.0.dev.free_memory(om, None); }
                    }
                    addr
                } else {
                    st.nemo_split.unwrap().2
                }
            };
            self.run("nemo_attend_split_f16", &[], [splits, nt, 1], &[&q, &k, &v, &ids, &part_addr, &(p0 as u32), &(nh as u32), &(splits as u32), &scale])?;
            return self.run("nemo_attend_combine", &[], [nh, nt, 1], &[&part_addr, &out, &(nh as u32), &(splits as u32)]);
        }
        if !self.0.nemo_wg512 || self.0.smem_limit < self.0.nemo_attn_fast_smem {
            return self.run("nemo_attend_f16", &[], [nh, nt, 1], &[&q, &k, &v, &ids, &out, &(p0 as u32), &(nh as u32), &scale]);
        }
        if nh % 2 == 0 && nt >= 7 && self.0.smem_limit >= self.0.nemo_attend2_smem {
            return self.run("nemo_attend2_f16", &[], [nh / 2, nt, 1], &[&q, &k, &v, &ids, &out, &(p0 as u32), &(nh as u32), &scale]);
        }
        self.run("nemo_attend_fast_f16", &[], [nh, nt, 1], &[&q, &k, &v, &ids, &out, &(p0 as u32), &(nh as u32), &scale])
    }
    fn nemo_attn_f16(&self, q: u64, kc: u64, vc: u64, o: u64, n: usize, hd: usize, nh: usize, scale: f32) -> anyhow::Result<()> {
        anyhow::ensure!(n <= 2048 && hd <= 256, "nemo_attn_f16: {n} keys of {hd} are over the kernel's limits");
        self.run("nemo_attn_f16", &[], [nh, 1, 1], &[&q, &kc, &vc, &o, &(n as u32), &(hd as u32), &scale])
    }
    fn nemo_attn_chunk_f16(&self, q: u64, kc: u64, vc: u64, o: u64, p0: usize, nt: usize, nh: usize, hd: usize, scale: f32) -> anyhow::Result<()> {
        anyhow::ensure!(self.nemo_sparse_ok(), "vulkan: Nemo attention needs 512-thread workgroups and {} bytes shared memory (device shared limit {})", self.0.nemo_attn_smem, self.0.smem_limit);
        anyhow::ensure!(p0 + nt <= 2048 && hd <= 256, "nemo_attn_chunk_f16: {} keys of {hd} are over the kernel's limits", p0 + nt);
        let gx = if nh == 16 && hd == 256 && ((q | kc | vc | o) & 15) == 0 { 1 } else { nh };
        self.run("nemo_attn_chunk_f16", &[], [gx, nt, 1], &[&q, &kc, &vc, &o, &(p0 as u32), &(nh as u32), &(hd as u32), &scale])
    }

    fn nemo_attn_chunk(&self, q: u64, kc: u64, vc: u64, o: u64, p0: usize, nt: usize, nh: usize, hd: usize, scale: f32) -> anyhow::Result<()> {
        anyhow::ensure!(self.nemo_sparse_ok(), "vulkan: Nemo attention needs 512-thread workgroups and {} bytes shared memory (device shared limit {})", self.0.nemo_attn_smem, self.0.smem_limit);
        anyhow::ensure!(p0 + nt <= 2048 && hd <= 256, "nemo_attn_chunk: {} keys of {hd} are over the kernel's limits", p0 + nt);
        let gx = if nh == 16 && hd == 256 && ((q | kc | vc | o) & 15) == 0 { 1 } else { nh };
        // The prefill tile shares K/V across heads, but leaves only two groups
        // for block-2 verification. Both cache producers already round to f16.
        let rows = self.0.nemo_rows && gx == 1 && nh == 16 && hd == 256 && nt <= 4 && p0 >= 32;
        let dispatch = |kernel, gx| self.run(kernel, &[], [gx, nt, 1],
            &[&q, &kc, &vc, &o, &(p0 as u32), &(nh as u32), &(hd as u32), &scale]);
        if !rows {
            if self.0.coop8 && gx == 1 && nh == 16 && hd == 256 && nt >= 16 && nt.is_multiple_of(2)
                && self.0.smem_limit >= 30000 && std::env::var_os("STRATA_VK_NO_ATTN_CM").is_none()
            {
                return self.run("nemo_attn_chunk_cm", &[], [1, nt / 2, 1],
                    &[&q, &kc, &vc, &o, &(p0 as u32), &(nh as u32), &(hd as u32), &scale]);
            }
            return dispatch("nemo_attn_chunk", gx);
        }
        if self.0.check_nemo_rows {
            return self.check_attention("target", o, 0, nh * nt * hd,
                || dispatch("nemo_attn_chunk", gx), || dispatch("nemo_attn_rows", nh));
        }
        dispatch("nemo_attn_rows", nh)
    }
    fn nemo_gdp(&self, mixed: u64, al: u64, be: u64, gt: u64, dtb: u64, a: u64, norm: u64, s: u64, o: u64,
                h: usize, dk: usize, dv: usize, r: usize, scale: f32, eps: f32, dmin: Option<f32>) -> anyhow::Result<()> {
        anyhow::ensure!(dk <= 128 && dv <= 64 && r <= 3, "nemo_gdp: shape {dk} x {dv} x {r} is over the kernel's limits");
        self.run("nemo_gdp", &[], [h, 1, 1], &[&mixed, &al, &be, &gt, &dtb, &a, &norm, &s, &o,
                 &(h as u32), &(dk as u32), &(dv as u32), &(r as u32), &scale, &eps, &dmin.unwrap_or(0.0), &(dmin.is_some() as u32)])
    }
    fn nemo_gdp_conv(&self, qkv: u64, conv: u64, conv_w: u64, al: u64, be: u64, gt: u64, dtb: u64, a: u64, norm: u64, s: u64, o: u64,
                     h: usize, dk: usize, dv: usize, r: usize, ch: usize, scale: f32, eps: f32, dmin: Option<f32>) -> anyhow::Result<()> {
        anyhow::ensure!(dk == 128 && r == 3 && dv <= 64 && (s & 15) == 0 && ch == h * (dk + r * (dk + dv)),
            "nemo_gdp_conv: unsupported shape dk={dk} dv={dv} r={r} ch={ch}");
        self.run("nemo_gdp_conv", &[], [h, 1, 1], &[&qkv, &conv, &conv_w, &al, &be, &gt, &dtb, &a, &norm, &s, &o,
                 &(h as u32), &(dk as u32), &(dv as u32), &(r as u32), &(ch as u32), &scale, &eps, &dmin.unwrap_or(0.0), &(dmin.is_some() as u32)])
    }
    fn nemo_conv_chunk(&self, qkv: u64, st: u64, w: u64, y: u64, ch: usize, nt: usize, nn: usize) -> anyhow::Result<()> {
        if ch.is_multiple_of(128) && nt >= 16 && ((qkv | st | w | y) & 15) == 0
            && std::env::var_os("STRATA_VK_NO_CONV_W4").is_none()
        {
            return self.run("nemo_conv_chunk_w4", &[], [ch.div_ceil(256), nt.div_ceil(16), 1],
                &[&qkv, &st, &w, &y, &(ch as u32), &(nt as u32), &(nn as u32), &0u32]);
        }
        self.run("nemo_conv_chunk", &[], [ch.div_ceil(128), nt, 1], &[&qkv, &st, &w, &y, &(ch as u32), &(nt as u32), &(nn as u32), &0u32])
    }
    fn nemo_conv_verify4(&self, buffers: [u64; 6], ch: usize, nn: usize) -> anyhow::Result<bool> {
        let [qkv, st, w, y, prev, snap] = buffers;
        self.run("nemo_conv_verify4", &[], [ch.div_ceil(128), 1, 1],
            &[&qkv, &st, &w, &y, &prev, &snap, &(ch as u32), &(nn as u32)])?;
        Ok(true)
    }
    fn nemo_conv_state(&self, qkv: u64, st: u64, ch: usize, nt: usize) -> anyhow::Result<()> {
        self.run("nemo_conv_chunk", &[], [ch.div_ceil(128), 1, 1], &[&qkv, &st, &0u64, &0u64, &(ch as u32), &(nt as u32), &0u32, &1u32])
    }
    fn nemo_conv_chunk_state(&self, qkv: u64, st: u64, w: u64, y: u64, ch: usize, nt: usize, nn: usize,
                             prev_state: u64, snap_qkv: u64) -> anyhow::Result<bool> {
        if ch == 0 || nt == 0 || (qkv & 3) != 0 || (st & 3) != 0 || (w & 3) != 0 || (y & 3) != 0
            || (prev_state != 0 && (prev_state & 3) != 0) || (snap_qkv != 0 && (snap_qkv & 3) != 0) {
            return Ok(false);
        }
        let sh = if nt == 2 && !self.0.wave64 && ch.is_multiple_of(128)
            && ((qkv | st | w | y | prev_state | snap_qkv) & 15) == 0
            && std::env::var_os("STRATA_VK_NO_CONV_M2").is_none()
        {
            "nemo_conv_chunk_state_m2"
        } else {
            "nemo_conv_chunk_state"
        };
        self.run(sh, &[], [ch.div_ceil(128), 1, 1],
            &[&qkv, &st, &w, &y, &prev_state, &snap_qkv, &(ch as u32), &(nt as u32), &(nn as u32)])?;
        Ok(true)
    }
    fn nemo_gdp_scan(&self, mixed: u64, al: u64, be: u64, gt: u64, dtb: u64, a: u64, norm: u64, s: u64, o: u64,
                     h: usize, dk: usize, dv: usize, r: usize, nt: usize, ch: usize, scale: f32, eps: f32, dmin: Option<f32>) -> anyhow::Result<()> {
        anyhow::ensure!(dk == 128 && dv <= 64 && dv % 4 == 0 && r == 3, "nemo_gdp_scan: shape {dk} x {dv} x {r} is not the kernel's (128 x 4k x 3)");
        let use_wy = self.0.coop8 && dv == 64 && nt >= 32 && h > 0
            && std::env::var_os("STRATA_VK_NO_GDN_WY").is_none();
        if use_wy {
            // C=8, M=24 coopMatMulAdd Chunkwise WY (1.8-2.1x faster for nt>=32). Process in super-chunks of <=256 tokens
            // so all f16 intermediates (13.0 MiB at h=24, nt=256) reuse the existing 16 MiB f16 scratch inside the 48 MiB SLC.
            const C: usize = 8;
            const M: usize = 24;
            let align256 = |n: usize| n.next_multiple_of(256);
            let b_tw = h * M * 128 * 2;
            let b_tu = h * M * dv * 2;
            let b_kg = h * M * 128 * 2;
            let b_qg = h * C * 128 * 2;
            let b_tq = h * C * M * 2;
            let b_ge = h * 4;
            let per_chunk = align256(b_tw) + align256(b_tu) + align256(b_kg) + align256(b_qg) + align256(b_tq) + align256(b_ge);
            if per_chunk <= F16_SCRATCH {
                let max_nc = (F16_SCRATCH / per_chunk).min(256 / C).max(1);
                let base = self.x16_scratch();
                self.0.st().packed_x = None;
                let dm = dmin.unwrap_or(0.0);
                let hm = dmin.is_some() as u32;
                let mut t0 = 0usize;
                while t0 < nt {
                    let cn = (nt - t0).min(max_nc * C);
                    let nc = cn.div_ceil(C);
                    let tw = base;
                    let tu = tw + align256(nc * b_tw) as u64;
                    let kg = tu + align256(nc * b_tu) as u64;
                    let qg = kg + align256(nc * b_kg) as u64;
                    let tq = qg + align256(nc * b_qg) as u64;
                    let ge = tq + align256(nc * b_tq) as u64;
                    let mt = mixed + (t0 * ch * 4) as u64;
                    let at = al + (t0 * h * 4) as u64;
                    let bt = be + (t0 * r * h * 4) as u64;
                    let gtt = gt + (t0 * h * dv * 4) as u64;
                    let ot = o + (t0 * h * dv * 4) as u64;
                    self.run("nemo_gdn_wy_prep", &[], [h, nc, 1],
                             &[&mt, &at, &bt, &dtb, &a, &tw, &tu, &kg, &qg, &tq, &ge,
                               &(h as u32), &(dv as u32), &(cn as u32), &(ch as u32), &dm, &hm, &(nc as u32)])?;
                    self.order_dispatch()?;
                    self.run("nemo_gdn_wy_scan", &[], [h, dv / 16, 1],
                             &[&gtt, &s, &ot, &tw, &tu, &kg, &qg, &tq, &ge,
                               &(h as u32), &(dv as u32), &(cn as u32), &(nc as u32), &scale])?;
                    self.order_dispatch()?;
                    t0 += cn;
                }
                return self.run("nemo_gdp_norm", &[], [h, nt, 1], &[&o, &norm, &(h as u32), &(dv as u32), &eps]);
            }
        }
        self.run("nemo_gdp_scan", &[], [h, dv.div_ceil(16), 1], &[&mixed, &al, &be, &gt, &dtb, &a, &s, &o,
                 &(h as u32), &(dv as u32), &(nt as u32), &(ch as u32), &scale, &dmin.unwrap_or(0.0), &(dmin.is_some() as u32)])?;
        self.run("nemo_gdp_norm", &[], [h, nt, 1], &[&o, &norm, &(h as u32), &(dv as u32), &eps])
    }
    fn nemo_gdp_scan_snap(&self, mixed: u64, al: u64, be: u64, gt: u64, dtb: u64, a: u64, norm: u64, s: u64, o: u64, snap_st: u64,
                          h: usize, dk: usize, dv: usize, r: usize, nt: usize, ch: usize, scale: f32, eps: f32, dmin: Option<f32>) -> anyhow::Result<()> {
        anyhow::ensure!(dk == 128 && dv <= 64 && dv % 4 == 0 && r == 3, "nemo_gdp_scan_snap: shape {dk} x {dv} x {r} is not the kernel's (128 x 4k x 3)");
        let kernel = if nt == 2 && self.0.nemo_verify2 {
            "nemo_gdp_verify2"
        } else { "nemo_gdp_scan_snap" };
        self.run(kernel, &[], [h, dv.div_ceil(16), 1], &[&mixed, &al, &be, &gt, &dtb, &a, &s, &o, &snap_st,
                 &(h as u32), &(dv as u32), &(nt as u32), &(ch as u32), &scale, &dmin.unwrap_or(0.0), &(dmin.is_some() as u32)])?;
        self.run("nemo_gdp_norm", &[], [h, nt, 1], &[&o, &norm, &(h as u32), &(dv as u32), &eps])
    }


    fn nemo_gdp_conv_scan_norm(&self, qkv: u64, conv_state: u64, conv_w: u64, norm_w: u64,
                               al: u64, be: u64, gt: u64, dtb: u64, a: u64, state: u64, o: u64,
                               prev_conv: u64, snap_qkv: u64, snap_st: u64,
                               h: usize, dk: usize, dv: usize, r: usize, nt: usize, ch: usize,
                               scale: f32, eps: f32, dmin: Option<f32>) -> anyhow::Result<bool> {
        if dk != 128 || dv != 64 || r != 3 || nt == 0 || nt > 4 || ch != h * (dk + r * (dk + dv)) {
            return Ok(false);
        }
        let dm = dmin.unwrap_or(0.0);
        let hm = dmin.is_some() as u32;
        self.run("nemo_gdp_scan_fused", &[], [h, 1, 1],
            &[&qkv, &conv_state, &conv_w, &norm_w, &al, &dtb, &a, &state, &o,
              &prev_conv, &snap_qkv, &snap_st,
              &(ch as u32), &(h as u32), &(dv as u32), &(nt as u32), &scale, &eps, &dm, &hm])?;
        Ok(true)
    }
    fn hy4_attn(&self, qn: u64, q: u64, kv: u64, sink: u64, idx: u64, out: u64, nh: usize, nt: usize) -> anyhow::Result<()> {
        self.run("hy4_attn", &[], [nh, nt, 1], &[&qn, &q, &kv, &sink, &idx, &out])
    }
    fn swiglu_clamp(&self, g: u64, u: u64, n: usize, lim: f32) -> anyhow::Result<()> {
        // Hy4.1 selects 16 experts per token. A 1024-token chunk exceeds
        // Vulkan's guaranteed 65535 workgroups in X.
        const STEP: usize = 65535 * 256;
        for i in (0..n).step_by(STEP) {
            let count = STEP.min(n - i);
            let off = (4 * i) as u64;
            self.run("swiglu_clamp", &[], [count.div_ceil(256), 1, 1], &[&(g + off), &(u + off), &(count as u32), &lim])?;
        }
        Ok(())
    }
    fn situ(&self, y: u64, n: usize, rows: usize, scale: u64, beta: f32, lb: f32) -> anyhow::Result<()> {
        self.run("situ", &[], [(n * rows).div_ceil(256), 1, 1], &[&y, &scale, &(n as u32), &(rows as u32), &beta, &lb])
    }
    fn situ_q(&self, y: u64, n: usize, rows: usize, s: u64, beta: f32, lb: f32, xq: u64) -> anyhow::Result<()> {
        ensure!(n % 32 == 0, "situ_q: n ({n}) must be a multiple of 32");
        self.run("situ_q", &[self.0.llama], [n.div_ceil(256), rows, 1], &[&y, &xq, &s, &(n as u32), &beta, &lb])
    }
    fn softcap(&self, x: u64, n: usize, cap: f32) -> anyhow::Result<()> {
        self.run("softcap", &[], [n.div_ceil(256), 1, 1], &[&x, &(n as u32), &cap])
    }
    fn ink_mix_n(&self, blocks: u64, nb: usize, cur: u64, q: u64, nq: usize, out: u64, n: usize, nt: usize) -> anyhow::Result<()> {
        self.run("ink_mix", &[], [nq, nt, 1], &[&blocks, &cur, &q, &out, &(nb as u32), &(n as u32), &(nt as u32)])
    }
    fn ink_ctrl_n(&self, down: u64, gain: u64, forget: u64, cur: u64, nins: usize, msg: u64, gate: u64, out: u64, n: usize, rank: usize, count: usize, nt: usize) -> anyhow::Result<()> {
        self.run("ink_ctrl_gate", &[], [rank, count, nt], &[&down, &cur, &msg, &gate, &(nins as u32), &(n as u32), &(rank as u32), &(nt as u32)])?;
        self.run("ink_ctrl_out", &[], [n.div_ceil(256), count, nt], &[&gain, &forget, &gate, &cur, &msg, &out, &(nins as u32), &(n as u32), &(rank as u32), &(nt as u32)])
    }
    fn ink_conv(&self, cur: u64, w: u64, taps: u64, hist: u64, out: u64, n: usize, n_conv: usize, per: usize) -> anyhow::Result<()> {
        self.run("ink_conv", &[], [n.div_ceil(256), 1, 1], &[&cur, &w, &taps, &hist, &out, &(n as u32), &(n_conv as u32), &(per as u32)])
    }
    fn ink_conv_batch(&self, cur: u64, w: u64, taps: u64, hist: u64, out: u64, n: usize, n_conv: usize, per: usize, nt: usize) -> anyhow::Result<()> {
        ensure!(cur != out, "ink_conv_batch: out must not alias cur");
        ensure!(n_conv <= 8, "ink_conv_batch: n_conv={n_conv} > 8");
        self.run("ink_conv_batch", &[], [n.div_ceil(256), nt, 1], &[&cur, &w, &taps, &hist, &out, &(n as u32), &(n_conv as u32), &(per as u32), &(nt as u32), &0u32])?;
        self.run("ink_conv_batch", &[], [n.div_ceil(256), 1, 1], &[&cur, &w, &taps, &hist, &out, &(n as u32), &(n_conv as u32), &(per as u32), &(nt as u32), &1u32])
    }
    fn ink_clip_n(
        &self, x: u64, scale: u64, w: usize, rows: usize, nt: usize,
        thr: f32, eps: f32, mul: f32,
        dst: u64, dst_at0: usize, dst_ring: usize,
        pos0: usize, log_alpha: f32, log_floor: f32,
    ) -> anyhow::Result<()> {
        ensure!(w <= 128, "ink_clip_n: w={w} > 128");
        let quant = |m: u32| m > 0;
        ensure!(!(quant(self.0.kv_k_mode) || quant(self.0.kv_v_mode)) || dst == 0 || w % 32 == 0, "ink_clip_n: quantized KV requires w % 32 == 0 (got {w})");
        let ring = if dst != 0 { dst_ring.max(1) } else { 1 };
        let fl = if log_alpha == 0.0 && log_floor == 0.0 { 1.0 } else { log_floor };
        self.run("ink_clip", &[], [rows, nt, 1], &[
            &x, &scale, &dst, &0u64, &(w as u32), &thr, &eps, &mul,
            &(dst_at0 as u32), &(ring as u32), &(pos0 as u32), &log_alpha, &fl, &0u32,
        ])
    }
    fn ink_clip_pos(
        &self, x: u64, scale: u64, w: usize, rows: usize, nt: usize,
        thr: f32, eps: f32, mul: f32,
        dst: u64, dst_ring: usize,
        pos_ptr: u64, log_alpha: f32, log_floor: f32,
    ) -> anyhow::Result<()> {
        ensure!(w <= 128, "ink_clip_pos: w={w} > 128");
        ensure!(!(self.0.kv_k_mode > 0 || self.0.kv_v_mode > 0) || dst == 0 || w % 32 == 0, "ink_clip_pos: quantized KV requires w % 32 == 0 (got {w})");
        let ring = if dst != 0 { dst_ring.max(1) } else { 1 };
        let fl = if log_alpha == 0.0 && log_floor == 0.0 { 1.0 } else { log_floor };
        self.run("ink_clip", &[], [rows, nt, 1], &[
            &x, &scale, &dst, &pos_ptr, &(w as u32), &thr, &eps, &mul,
            &0u32, &(ring as u32), &0u32, &log_alpha, &fl, &0u32,
        ])
    }
    fn ink_clip_n_v(
        &self, x: u64, scale: u64, w: usize, rows: usize, nt: usize,
        thr: f32, eps: f32, mul: f32,
        dst: u64, dst_at0: usize, dst_ring: usize,
        pos0: usize, log_alpha: f32, log_floor: f32,
    ) -> anyhow::Result<()> {
        ensure!(w <= 128, "ink_clip_n: w={w} > 128");
        let quant = self.0.kv_k_mode > 0 || self.0.kv_v_mode > 0;
        ensure!(!quant || dst == 0 || w % 32 == 0, "ink_clip_n: quantized KV requires w % 32 == 0 (got {w})");
        let ring = if dst != 0 { dst_ring.max(1) } else { 1 };
        let fl = if log_alpha == 0.0 && log_floor == 0.0 { 1.0 } else { log_floor };
        self.run("ink_clip", &[], [rows, nt, 1], &[
            &x, &scale, &dst, &0u64, &(w as u32), &thr, &eps, &mul,
            &(dst_at0 as u32), &(ring as u32), &(pos0 as u32), &log_alpha, &fl, &1u32,
        ])
    }
    fn ink_clip_pos_v(
        &self, x: u64, scale: u64, w: usize, rows: usize, nt: usize,
        thr: f32, eps: f32, mul: f32,
        dst: u64, dst_ring: usize,
        pos_ptr: u64, log_alpha: f32, log_floor: f32,
    ) -> anyhow::Result<()> {
        ensure!(w <= 128, "ink_clip_pos: w={w} > 128");
        let quant = self.0.kv_k_mode > 0 || self.0.kv_v_mode > 0;
        ensure!(!quant || dst == 0 || w % 32 == 0, "ink_clip_pos: quantized KV requires w % 32 == 0 (got {w})");
        let ring = if dst != 0 { dst_ring.max(1) } else { 1 };
        let fl = if log_alpha == 0.0 && log_floor == 0.0 { 1.0 } else { log_floor };
        self.run("ink_clip", &[], [rows, nt, 1], &[
            &x, &scale, &dst, &pos_ptr, &(w as u32), &thr, &eps, &mul,
            &0u32, &(ring as u32), &0u32, &log_alpha, &fl, &1u32,
        ])
    }
    fn ink_attn(&self, q: u64, r: u64, sink: u64, gate: u64, k: u64, v: u64, bias: u64, sc: u64, out: u64, rows: usize, at: usize, nh: usize, nkv: usize, hd: usize, nr: usize, ext: usize) -> anyhow::Result<()> {
        let chunks = rows.div_ceil(64);
        self.run("ink_attn", &[], [nh, chunks, 1], &[&q, &r, &sink, &k, &v, &bias, &sc, &0u64, &(rows as u32), &(at as u32), &1u32, &(nh as u32), &(nkv as u32), &(hd as u32), &(nr as u32), &(ext as u32)])?;
        self.run("ink_attn_merge", &[], [nh, 1, 1], &[&sc, &gate, &out, &(chunks as u32), &(hd as u32)])
    }
    fn ink_attn_pos(&self, q: u64, r: u64, sink: u64, gate: u64, k: u64, v: u64, bias: u64, sc: u64, out: u64, max_rows: usize, ring: usize, pos_ptr: u64, nh: usize, nkv: usize, hd: usize, nr: usize, ext: usize) -> anyhow::Result<()> {
        let chunks = max_rows.div_ceil(64);
        self.run("ink_attn", &[], [nh, chunks, 1], &[&q, &r, &sink, &k, &v, &bias, &sc, &pos_ptr, &0u32, &0u32, &(ring.max(1) as u32), &(nh as u32), &(nkv as u32), &(hd as u32), &(nr as u32), &(ext as u32)])?;
        self.run("ink_attn_merge", &[], [nh, 1, 1], &[&sc, &gate, &out, &(chunks as u32), &(hd as u32)])
    }
    fn ink_attn_prefill(
        &self, q: u64, r: u64, sink: u64, gate: u64, kc: u64, vc: u64, kc_new: u64, vc_new: u64, bias: u64, out: u64,
        pos: usize, nt: usize, nh: usize, nkv: usize, hd: usize, nr: usize, ext: usize, ring: usize, win: usize,
    ) -> anyhow::Result<()> {
        ensure!(hd > 0 && hd <= 128 && hd % 32 == 0, "ink_attn_prefill: unsupported hd={hd}");
        // A full layer (no kc_new) costs nt * (pos + nt) query-key pairs and grows past amdgpu's job timeout at a deep
        // context (#338). Cut it into query slices, each its own submit, the way attn_prefill_m does; every query is
        // independent, so the output is the same. kc_new reads rows relative to pos, so SWA chunks stay whole (their
        // window bounds them anyway). STRATA_VK_ATTN_BUDGET overrides the pairs per slice, 0 turns slicing off.
        let budget = std::env::var("STRATA_VK_ATTN_BUDGET").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1 << 25);
        let per_slice = if budget == 0 || kc_new != 0 { nt } else { (budget / pos.saturating_add(nt).max(1)).max(1).min(nt) };
        let sliced = per_slice < nt;
        for t0 in (0..nt.max(1)).step_by(per_slice.max(1)) {
            let n = per_slice.min(nt - t0);
            let f = |base: u64, w: usize| base + (4 * t0 * w) as u64;
            self.run("ink_attn_prefill", &[0, (hd / 32) as u32], [n.div_ceil(4), nh, 1], &[
                &f(q, nh * hd), &f(r, nh * nr), &f(sink, nh), &f(gate, nh * hd), &kc, &vc, &kc_new, &vc_new, &bias, &f(out, nh * hd),
                &((pos + t0) as u32), &(n as u32), &(nh as u32), &(nkv as u32), &(nr as u32), &(ext as u32), &(ring.max(1) as u32), &(win as u32),
            ])?;
            if sliced {
                let mut st = self.0.st();
                self.0.submit(&mut st, None, false)?;
            }
        }
        Ok(())
    }
    fn attn_sel(&self, q: u64, kc: u64, vc: u64, idx: u64, cnt: u64, out: u64, nt: usize, nh: usize, nkv: usize, hd: usize, ns: usize, scale: f32) -> anyhow::Result<()> {
        let per = nh / nkv.max(1);
        ensure!(hd % 32 == 0 && hd <= 256 && nkv > 0 && nh % nkv == 0 && (1..=8).contains(&per), "attn_sel: unsupported shape nh={nh} nkv={nkv} hd={hd}");
        self.run("attn_sel", &[0, hd as u32, per as u32, (32 * per) as u32], [nt, nkv, 1], &[&q, &kc, &vc, &idx, &cnt, &out, &(nh as u32), &(nkv as u32), &(ns as u32), &scale])
    }
    fn vit_norm(&self, x: u64, out: u64, w: u64, b: u64, rows: usize, n: usize, eps: f32) -> anyhow::Result<()> {
        self.run("vit_norm", &[], [rows, 1, 1], &[&x, &out, &w, &b, &(n as u32), &eps])
    }
    fn vit_bias(&self, y: u64, stride: usize, bias: u64, rows: usize, cols: usize, act: i32) -> anyhow::Result<()> {
        self.run("vit_bias", &[], [cols.div_ceil(256), rows, 1], &[&y, &bias, &(stride as u32), &(cols as u32), &act])
    }
    fn vit_rope(&self, x: u64, n: usize, nh: usize, hd: usize, m: usize, mx: usize, base: f32) -> anyhow::Result<()> {
        let ts = base.powf(-2.0 / (hd / 2) as f32);
        self.run("vit_rope", &[], [n, 1, 1], &[&x, &(nh as u32), &(hd as u32), &(m as u32), &(mx as u32), &ts])
    }
    fn vit_attn(&self, q: u64, k: u64, v: u64, out: u64, n: usize, nh: usize, hd: usize, scale: f32) -> anyhow::Result<()> {
        ensure!(hd > 0 && hd <= 128, "vit_attn: head dim {hd} not supported");
        // Cooperative matrices: the head padded to 80 (STRATA_VIT_SCALAR=1 keeps the scalar kernel).
        if self.0.coop && hd <= 80 && hd % 8 == 0 && std::env::var_os("STRATA_VIT_SCALAR").is_none() {
            return self.run("vit_attn_cm", &[], [n.div_ceil(64), nh, 1], &[&q, &k, &v, &out, &(n as u32), &(nh as u32), &(hd as u32), &scale]);
        }
        self.run("vit_attn", &[0, hd as u32], [n.div_ceil(32), nh, 1], &[&q, &k, &v, &out, &(n as u32), &(nh as u32), &scale])
    }
    fn ink_ffn_sum_n(&self, acc: u64, d: u64, wts: u64, ne: usize, n: usize, nt: usize, cpu: u64) -> anyhow::Result<()> {
        self.run("ink_ffn_sum", &[], [n.div_ceil(256), nt, 1], &[&acc, &d, &wts, &cpu, &(ne as u32), &(n as u32)])
    }
    fn ink_route(&self, logits: u64, bias: u64, ids: u64, wts: u64, gu_sc: u64, dn_sc: u64, gsc_out: u64, n_expert: usize, k: usize, exp_scale: f32, rows: usize) -> anyhow::Result<()> {
        ensure!(n_expert <= 512 && k <= 32, "ink_route: n_expert={n_expert} k={k}");
        self.run("ink_route", &[], [rows, 1, 1], &[&logits, &bias, &ids, &wts, &gu_sc, &dn_sc, &gsc_out, &(n_expert as u32), &(k as u32), &exp_scale])
    }
    fn hadamard(&self, x: u64, u: u64, s: u64, perm: u64, out: u64, n: usize, block: usize, rows: usize) -> anyhow::Result<()> {
        // A block is one workgroup of at most 128 invocations (what every Vulkan device takes) and 16 KB of shared floats.
        ensure!((2..=4096).contains(&block), "prism.hadamard.block_size {block}: 2 to 4096 on Vulkan");
        self.run("hadamard", &[self.0.llama, block as u32, block.min(128) as u32], [n / block, rows, 1], &[&x, &u, &s, &perm, &out, &(n as u32), &(1.0 / (block as f32).sqrt())])
    }
    fn ssm_gates(&self, beta: u64, g: u64, dt_bias: u64, a: u64, n: usize, nv: usize) -> anyhow::Result<()> {
        self.run("ssm_gates", &[], [n.div_ceil(256), 1, 1], &[&beta, &g, &dt_bias, &a, &(n as u32), &(nv as u32)])
    }
    fn conv_silu(&self, qkv: u64, state: u64, w: u64, y: u64, ch: usize, kw: usize, nn: usize, eps: f32) -> anyhow::Result<()> {
        self.run("conv_silu", &[], [ch.div_ceil(128), 1, 1], &[&qkv, &state, &w, &y, &(ch as u32), &(kw as u32), &(nn as u32), &eps, &0u64])
    }
    fn conv_silu_rows(&self, qkv: u64, tab: u64, states: &[u64], w: u64, y: u64, ch: usize, kw: usize, eps: f32) -> anyhow::Result<()> {
        self.run("conv_silu", &[], [ch.div_ceil(128), states.len(), 1], &[&qkv, &0u64, &w, &y, &(ch as u32), &(kw as u32), &0u32, &eps, &tab])
    }
    fn deltanet_rows(&self, y: u64, tab: u64, states: &[u64], beta: u64, g: u64, o: u64, nk: usize, nv: usize, interleave: bool, dk: usize, dv: usize, scale: f32, ych: usize) -> anyhow::Result<()> {
        let (nc, sgs, rows) = self.delta_cfg(dk, dv)?;
        self.run("deltanet", &self.delta_spec(1, nc, sgs, false), [nv, dv.div_ceil(8 * rows), states.len()], &[&y, &0u64, &beta, &g, &o, &0u64, &0u64, &0u64, &tab, &(nk as u32), &(nv as u32),
            &(interleave as u32), &(dk as u32), &(dv as u32), &scale, &1u32, &(ych as u32), &0u32])
    }
    fn deltanet(&self, y: u64, s: u64, beta: u64, g: u64, dt_bias: u64, a: u64, o: u64, nk: usize, nv: usize, interleave: bool, dk: usize, dv: usize, scale: f32, t: usize, ych: usize, snap: u64, nsnap: usize) -> anyhow::Result<()> {
        self.deltanet_strided(y, s, beta, g, dt_bias, a, o, nk, nv, interleave, dk, dv, scale, t, ych, snap, nsnap, 1)
    }
    fn delta_snap_stride(&self) -> usize { crate::gpu_model::SNAP_STRIDE }
    fn deltanet_strided(&self, y: u64, s: u64, beta: u64, g: u64, dt_bias: u64, a: u64, o: u64, nk: usize, nv: usize, interleave: bool, dk: usize, dv: usize, scale: f32, t: usize, ych: usize, snap: u64, nsnap: usize, snap_stride: usize) -> anyhow::Result<()> {
        let (nc, sgs, rows) = self.delta_cfg(dk, dv)?;  // rows: state rows per workgroup / 8, as before
        let spec = self.delta_spec(snap_stride, nc, sgs, true);
        self.run("deltanet", &spec, [nv, dv.div_ceil(8 * rows), 1], &[&y, &s, &beta, &g, &o, &snap, &dt_bias, &a, &0u64, &(nk as u32), &(nv as u32),
            &(interleave as u32), &(dk as u32), &(dv as u32), &scale, &(t as u32), &(ych as u32), &(nsnap as u32)])
    }
    fn conv_seq(&self, qkv: u64, state: u64, w: u64, y: u64, ch: usize, kw: usize, t: usize, snap: u64, nsnap: usize) -> anyhow::Result<()> {
        self.run("conv_seq", &[], [(t * ch).div_ceil(256), 1, 1], &[&qkv, &state, &w, &y, &(ch as u32), &(kw as u32), &(t as u32)])?;
        self.run("conv_state", &[], [ch.div_ceil(256), 1, 1], &[&qkv, &state, &snap, &(ch as u32), &(kw as u32), &(t as u32), &(nsnap as u32)])
    }
    fn dflash2_conv_add(&self, x: u64, dyn_w: u64, base: u64, res: u64, out: u64, h: usize, gs: usize, k: usize, t: usize) -> anyhow::Result<()> {
        self.run("dflash2_conv_add", &[], [h.div_ceil(256), t, 1],
            &[&x, &dyn_w, &base, &res, &out, &(h as u32), &(gs as u32), &(k as u32), &(t as u32)])
    }
    fn dflash2_conv(&self, x: u64, dyn_w: u64, base: u64, out: u64, h: usize, gs: usize, k: usize, t: usize, part: usize) -> anyhow::Result<()> {
        self.run("dflash2_conv", &[], [h.div_ceil(256), t, 1], &[&x, &dyn_w, &base, &out, &(h as u32), &(gs as u32), &(k as u32), &(t as u32), &(part as u32)])
    }
    fn dflash2_conv_f16(&self, x: u64, dyn_w: u64, base: u64, out: u64, out16: u64, h: usize, gs: usize, k: usize, t: usize, part: usize) -> anyhow::Result<bool> {
        self.run("dflash2_conv_f16", &[], [h.div_ceil(256), t, 1], &[&x, &dyn_w, &base, &out, &(h as u32), &(gs as u32), &(k as u32), &(t as u32), &(part as u32), &out16])?;
        Ok(true)
    }
    fn dflash_fp8_qdq(&self, x: u64, o: u64, rows: usize, cols: usize) -> anyhow::Result<()> {
        self.run("dflash_fp8_qdq", &[], [rows, 1, 1], &[&x, &o, &(rows as u32), &(cols as u32)])
    }
    fn dflash_fp8_qdq_f16(&self, x: u64, o: u64, o16: u64, rows: usize, cols: usize) -> anyhow::Result<bool> {
        self.run("dflash_fp8_qdq_f16", &[], [rows, 1, 1], &[&x, &o, &(rows as u32), &(cols as u32), &o16])?;
        Ok(true)
    }
    fn dflash_qknorm_rope(&self, q: u64, k: u64, v: u64, qn: u64, kn: u64, kc: u64, vc: u64,
                          nh: usize, nkv: usize, hd: usize, pos0: usize, b_len: usize, do_rope: bool, eps: f32, theta: f32, ring: usize) -> anyhow::Result<()> {
        let gx = if q != 0 { nh + nkv } else { nkv };
        self.run("dflash_qknorm_rope", &[], [gx, b_len, 1], &[&q, &k, &v, &qn, &kn, &kc, &vc,
                 &(nh as u32), &(nkv as u32), &(hd as u32), &(pos0 as u32), &(do_rope as u32), &eps, &theta, &(ring as u32)])
    }
    fn dflash_qknorm_rope_ex(&self, q: u64, k: u64, v: u64, qn: u64, kn: u64, kc: u64, vc: u64,
                             nh: usize, nkv: usize, hd: usize, pos0: usize, b_len: usize, do_rope: bool,
                             eps: f32, theta: f32, ring: usize, f16_kv: bool) -> anyhow::Result<bool> {
        let gx = if q != 0 { nh + nkv } else { nkv };
        let kname = if f16_kv { "dflash_qknorm_rope_f16kv" } else { "dflash_qknorm_rope" };
        self.run(kname, &[], [gx, b_len, 1], &[&q, &k, &v, &qn, &kn, &kc, &vc,
                 &(nh as u32), &(nkv as u32), &(hd as u32), &(pos0 as u32), &(do_rope as u32), &eps, &theta, &(ring as u32)])?;
        Ok(true)
    }
    fn dflash_attn_sv_ex(&self, q: u64, kc: u64, vc: u64, o: u64, o16: u64, nh: usize, nkv: usize, hd: usize,
                         start: usize, b_len: usize, win: usize, swa: bool, scale: f32,
                         f16_kv: bool, causal: bool) -> anyhow::Result<bool> {
        if hd != 128 || (q & 15) != 0 || (kc & 15) != 0 || (vc & 15) != 0 || (o & 15) != 0 || (o16 & 3) != 0
            || std::env::var_os("STRATA_VK_NO_DFLASH_ATTN_SV").is_some()
        {
            return Ok(false);
        }
        let kname = if f16_kv { "dflash_attn_sv_f16kv" } else { "dflash_attn_sv" };
        self.run(kname, &[], [nh, b_len, 1], &[&q, &kc, &vc, &o,
                 &(nh as u32), &(nkv as u32), &(hd as u32), &(start as u32), &(b_len as u32), &(win as u32), &(swa as u32 | ((causal as u32) << 1)), &scale, &o16])?;
        Ok(true)
    }
    fn dflash_attn(&self, q: u64, kc: u64, vc: u64, o: u64, nh: usize, nkv: usize, hd: usize,
                   start: usize, b_len: usize, win: usize, swa: bool, scale: f32) -> anyhow::Result<()> {
        self.run("dflash_attn", &[], [nh, b_len, 1], &[&q, &kc, &vc, &o,
                 &(nh as u32), &(nkv as u32), &(hd as u32), &(start as u32), &(b_len as u32), &(win as u32), &(swa as u32), &scale])
    }
    fn dflash_attn_f16(&self, q: u64, kc: u64, vc: u64, o: u64, o16: u64, nh: usize, nkv: usize, hd: usize,
                       start: usize, b_len: usize, win: usize, swa: bool, scale: f32) -> anyhow::Result<bool> {
        let sv = hd == 128 && (q & 15) == 0 && (kc & 15) == 0 && (vc & 15) == 0 && (o & 15) == 0 && (o16 & 3) == 0
            && std::env::var_os("STRATA_VK_NO_DFLASH_ATTN_SV").is_none();
        let rows = self.0.nemo_rows && hd == 128 && b_len <= 4 && start >= 32;
        let fast = if sv { "dflash_attn_sv" } else if rows { "dflash_attn_rows" } else { "dflash_attn_f16" };
        let dispatch = |kernel| self.run(kernel, &[], [nh, b_len, 1], &[&q, &kc, &vc, &o,
                 &(nh as u32), &(nkv as u32), &(hd as u32), &(start as u32), &(b_len as u32), &(win as u32), &(swa as u32), &scale, &o16]);
        if (sv || rows) && self.0.check_nemo_rows {
            self.check_attention("draft", o, o16, nh * b_len * hd,
                || dispatch("dflash_attn_f16"), || dispatch(fast))?;
        } else {
            dispatch(fast)?;
        }
        Ok(true)
    }
    fn attn_prefill_m(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, step: u64, t: usize, nh: usize, nkv: usize, hd: usize, scale: f32, qm: u64, mw: usize, sink: u64, win: usize) -> anyhow::Result<()> {
        let name = match hd { 64 => "attn_prefill_64", 128 => "attn_prefill_128", 256 => "attn_prefill_256",
            _ => anyhow::bail!("attention prefill: head_dim {hd} unsupported (64, 128 or 256)") };
        if t == 0 { return Ok(()); }
        // A chunk's prefill attention is t * (pos + t) query-key pairs, which can grow past amdgpu's 10 s job timeout
        // at a long context. Cut it into query slices, each its own submit, so no one job runs that long. The budget
        // is query-key pairs per slice; STRATA_VK_ATTN_BUDGET overrides it (0 turns slicing off). 2^30 does not split
        // the reported chunk 4096 at position 131072, so the default is 2^28: about 0.45 s on the 3060, and about
        // 3.5 s at the 8x slower AMD pace the report implies. That is the cooperative-matrix kernel. Without
        // cooperative matrices (tiled, dp, llama numerics) a pair costs about 8x more: measured 13 ns on the 3060
        // (attn_prefill_tile, Flash-Next, q8 KV), so 2^28 did not split chunk 4096 below position 61440 while one
        // job there already ran 2.5 s on the 3060 and past 10 s on RDNA2 (#42). Their default is 2^25, 0.44 s on
        // the 3060.
        // ponytail: fixed budgets from one card; time the first slice and adapt if a slower device still resets.
        let pos = self.step_pos(step)?;
        let default = if self.0.coop && self.0.llama == 0 { 1 << 28 } else { 1 << 25 };
        let budget = std::env::var("STRATA_VK_ATTN_BUDGET").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(default);
        let per_slice = if budget == 0 { t } else { (budget / pos.saturating_add(t).max(1)).max(1).min(t) };
        let sliced = per_slice < t;
        let coop_fits = self.0.coop
            && spv_smem::shared_bytes_split(name, &[], self.0.kv_k_mode, self.0.kv_v_mode)? <= self.0.smem_limit;
        let run = |q_off: usize, n: usize| -> anyhow::Result<()> {
            let q = q + (4 * nh * hd) as u64 * q_off as u64;
            let out = out + (4 * nh * hd) as u64 * q_off as u64;
            let qg = if qg != 0 { qg + (4 * nh * 2 * hd) as u64 * q_off as u64 } else { 0 };
            if self.0.llama != 0 {
                return self.run("attn_prefill_llama", &[0, hd as u32], [n, nh, 1], &[&q, &kc, &vc, &qg, &out, &step, &(n as u32), &(nh as u32), &(nkv as u32), &scale, &qm, &(mw as u32), &(q_off as u32), &sink, &(win as i32)]);
            }
            if !coop_fits {
                if self.0.dp_tile {
                    // One workgroup: 32 (query, head) tasks of one KV head, sharing a 32 KB K/V tile. hper query heads
                    // per KV head, bq queries each; h groups when there are more than 32 heads per KV head.
                    let g = nh / nkv;
                    let hper = g.min(32);
                    let bq = 32 / hper;
                    let hgroups = g.div_ceil(hper);
                    return self.run("attn_prefill_tile", &[0, hd as u32], [n.div_ceil(bq), nkv * hgroups, 1],
                        &[&q, &kc, &vc, &qg, &out, &step, &(n as u32), &(nh as u32), &(nkv as u32), &scale, &qm, &(mw as u32),
                          &(bq as u32), &(hper as u32), &(hgroups as u32), &(q_off as u32), &sink, &(win as i32)]);
                }
                return self.run("attn_prefill_dp", &[0, (hd / 32) as u32], [n.div_ceil(4), nh, 1], &[&q, &kc, &vc, &qg, &out, &step, &(n as u32), &(nh as u32), &(nkv as u32), &scale, &qm, &(mw as u32), &(q_off as u32), &sink, &(win as i32)]);
            }
            self.run(name, &[], [n.div_ceil(64), nh, 1], &[&q, &kc, &vc, &qg, &out, &step, &(n as u32), &(nh as u32), &(nkv as u32), &scale, &qm, &(mw as u32), &(q_off as u32), &sink, &(win as i32)])
        };
        for q_off in (0..t).step_by(per_slice) {
            run(q_off, per_slice.min(t - q_off))?;
            if sliced {
                let mut st = self.0.st();
                self.0.submit(&mut st, None, false)?;
            }
        }
        Ok(())
    }
    /// attn_prefill_gather.comp: one workgroup per (token, KV head), flat in depth (about idx_top_k cells a token),
    /// so a chunk is one dispatch; the sweep's query slicing against amdgpu's job timeout is not needed.
    fn attn_prefill_gather(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, step: u64, t: usize, nh: usize, nkv: usize,
                           hd: usize, scale: f32, sel: u64, sst: usize) -> anyhow::Result<()> {
        ensure!(crate::cuda::attn_prefill_gather_reads_kv(self.0.kv_k_mode, self.0.kv_v_mode), "attn_prefill_gather: a turbo K/V cache needs the rotated Q");
        ensure!(crate::cuda::attn_prefill_gather_fits(nh, nkv, hd),
                "attn_prefill_gather: head_dim {hd} with {nh} heads on {nkv} KV heads unsupported (256, group 1/2/4/8/12/16)");
        if t == 0 { return Ok(()); }
        self.run("attn_prefill_gather", &[0, (nh / nkv) as u32], [t, nkv, 1],
                 &[&q, &kc, &vc, &qg, &out, &step, &sel, &(sst as u32), &(nh as u32), &(nkv as u32), &scale])
    }
    /// Not on a turbo K/V cache: the gather does not rotate Q (`attn_prefill_gather_reads_kv`).
    fn has_qsa_gather(&self) -> bool { crate::cuda::attn_prefill_gather_reads_kv(self.0.kv_k_mode, self.0.kv_v_mode) }
    /// Vulkan's QSA gather is opt-in: `STRATA_VK_QSA_GATHER=N` with N > 0 is the prompt-position threshold; unset or
    /// `0` keeps the tile sweep.
    fn qsa_gather_min(&self, _idx_top_k: usize) -> Option<usize> {
        let value = std::env::var("STRATA_VK_QSA_GATHER").ok();
        vk_qsa_gather_min(value.as_deref(), self.has_qsa_gather())
    }
    fn moe_combine_seq(&self, x: u64, ye: u64, wts: u64, inv: u64, k: usize, sh: u64, sg: u64, n: usize, t: usize) -> anyhow::Result<()> {
        self.run("moe_combine_seq", &[], [(t * n).div_ceil(256), 1, 1], &[&x, &ye, &wts, &inv, &sh, &sg, &(k as u32), &(n as u32), &(t as u32)])
    }
    fn norm_gate(&self, o: u64, w: u64, z: u64, n: usize, heads: usize, eps: f32) -> anyhow::Result<()> {
        self.run("norm_gate", &[], [heads, 1, 1], &[&o, &w, &z, &(n as u32), &eps, &0u64, &0u32])
    }
    fn norm_gate_q(&self, o: u64, w: u64, z: u64, n: usize, heads: usize, eps: f32, xq: u64) -> anyhow::Result<u64> {
        // llama numerics take one scale per 256 values, more than a head.
        if self.0.llama != 0 || n % 32 != 0 { self.norm_gate(o, w, z, n, heads, eps)?; return Ok(0); }
        self.run("norm_gate", &[], [heads, 1, 1], &[&o, &w, &z, &(n as u32), &eps, &xq, &0u32])?;
        Ok(xq)
    }
    fn norm_gate_sig(&self, o: u64, w: u64, z: u64, n: usize, heads: usize, eps: f32, xq: u64) -> anyhow::Result<u64> {
        let xq = if self.0.llama != 0 || n % 32 != 0 { 0 } else { xq };
        self.run("norm_gate", &[], [heads, 1, 1], &[&o, &w, &z, &(n as u32), &eps, &xq, &1u32])?;
        Ok(xq)
    }
    fn hc_silu(&self, x: u64, sc: f32, n: usize) -> anyhow::Result<()> { self.run("hc_silu", &[], [n.div_ceil(256), 1, 1], &[&x, &sc, &(n as u32)]) }
    fn hc_mix(&self, xn: u64, g: u64, out: u64, n: usize, hc: usize, nt: usize) -> anyhow::Result<()> {
        self.run("hc_mix", &[], [n.div_ceil(256), nt, 1], &[&xn, &g, &out, &(n as u32), &(hc as u32)])
    }
    fn hc_write(&self, r: u64, out: u64, inj: u64, n: usize, hc: usize, nt: usize, clear: bool) -> anyhow::Result<()> {
        self.run("hc_write", &[], [n.div_ceil(256), nt, 1], &[&r, &out, &inj, &(n as u32), &(hc as u32), &(clear as u32)])
    }
    #[cfg(feature = "cvec")]
    fn cvec_apply(&self, r: u64, dir: u64, s: u64, on: u64, mode: i32, layer: i32, n: usize, hc: usize, nt: usize, on_stride: i32) -> anyhow::Result<()> {
        self.run("cvec_apply", &[], [hc, nt, 1], &[&r, &dir, &s, &on, &(mode as u32), &(layer as u32), &(n as u32), &(hc as u32), &(on_stride as u32)])
    }
    fn ple_gate(&self, key: u64, query: u64, value: u64, gated: u64, n: usize, hc: usize, nt: usize) -> anyhow::Result<()> {
        self.run("ple_gate", &[], [hc, nt, 1], &[&key, &query, &value, &gated, &(n as u32)])
    }
    fn ple_conv(&self, r: u64, gated: u64, norm: u64, kw: u64, ring: u64, step: u64, d: usize, nt: usize) -> anyhow::Result<()> {
        self.run("ple_conv", &[], [d.div_ceil(256), 1, 1], &[&r, &gated, &norm, &kw, &ring, &step, &(d as u32), &(nt as u32)])
    }
    fn kv_store(&self, k: u64, v: u64, kc: u64, vc: u64, n: usize, t: usize, step: u64, hd: usize) -> anyhow::Result<()> {
        // q8/q4: each subgroup quantizes one 32-value block of one row.
        ensure!((self.0.kv_k_mode == 0 && self.0.kv_v_mode == 0) || (hd % 32 == 0 && n % hd == 0), "quantized KV cache: head_dim {hd} is not a multiple of 32");
        let turbo = crate::cuda::kv_turbo(self.0.kv_k_mode) || crate::cuda::kv_turbo(self.0.kv_v_mode);
        ensure!(!turbo || hd % 128 == 0, "turbo KV cache: head_dim {hd} is not a multiple of 128");
        self.run("kv_store", &[], [(n * t).div_ceil(256), 1, 1], &[&k, &v, &kc, &vc, &step, &(n as u32), &((n * t) as u32), &(hd as u32)])
    }
    fn attn_decode_gq(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize, scale: f32, gq_min: i32, nt: usize, sink: u64, win: usize) -> anyhow::Result<()> {
        self.attn(q, kc, vc, qg, out, part, step, nh, nkv, hd, scale, gq_min, nt, 0, 0, 0, sink, win, 0, ATT_SPLITS)
    }
    fn attn_decode_q(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize, scale: f32, gq_min: i32, nt: usize, xq: u64, sel: u64, sst: usize, sink: u64, win: usize) -> anyhow::Result<u64> {
        let xq = if self.0.llama != 0 { 0 } else { xq };
        self.attn(q, kc, vc, qg, out, part, step, nh, nkv, hd, scale, gq_min, nt, xq, sel, sst, sink, win, 0, ATT_SPLITS)?;
        Ok(xq)
    }
    fn qsa_pool(&self, ik: u64, ring: u64, pool: u64, w: u64, step: u64, t: usize, n_rot: usize, base: f32, eps: f32, off: usize) -> anyhow::Result<()> {
        ensure!(off == 0, "vulkan: QSA under a sliding K/V window is not implemented");
        let ts = (base as f64).powf(-2.0 / n_rot as f64);
        self.run("qsa_pool", &[], [t / 4 + 1, 1, 1], &[&ik, &ring, &pool, &w, &step, &Ts(ts, self.0.fp64), &(t as u32), &(n_rot as u32), &eps])
    }
    fn qsa_select(&self, q: u64, pool: u64, score: u64, sel: u64, mask: u64, step: u64, r0: usize, rows: usize, nbs: usize, top: usize, sst: usize, mw: usize, _win: usize, _par: bool) -> anyhow::Result<()> {
        // `_win` (a sliding K/V window) is always 0 here: a QSA model on Vulkan opens none (`kv_reserve`).
        self.run("qsa_score", &[], [64, rows.div_ceil(8), 1], &[&q, &pool, &score, &step, &(r0 as i32), &(rows as u32), &(nbs as u32), &(top as u32)])?;
        self.run("qsa_select", &[], [rows, 1, 1], &[&score, &sel, &mask, &step, &(r0 as i32), &(nbs as u32), &(top as u32), &(sst as u32), &(mw as u32)])
    }
    fn router_topk(&self, p: u64, n: usize, k: usize, extra_scale: f32, ids: u64, wts: u64, t: usize, sigmoid: bool) -> anyhow::Result<()> {
        ensure!(n <= 512 && k <= 32, "router_topk: {n} experts, top {k}");
        self.run("router_topk", topk_spec(n), [t, 1, 1], &[&p, &ids, &wts, &(n as u32), &(k as u32), &extra_scale, &(sigmoid as u32)])
    }
    fn nemo_route(&self, p: u64, bias: u64, ids: u64, wts: u64, inv: u64, n: usize, k: usize, norm: bool, scale: f32, t: usize) -> anyhow::Result<()> {
        ensure!(n <= 512 && k <= 32, "nemo_route: {n} experts, top {k}");
        if n <= 512 && k <= 32 && t <= 64 && std::env::var("STRATA_VK_NEMO_ROUTE_RANK").as_deref() == Ok("1") && std::env::var_os("STRATA_NEMO_OLD_ROUTE").is_none() {
            return self.run("nemo_route_rank", &[], [t, 1, 1], &[&p, &bias, &ids, &wts, &inv, &(n as u32), &(k as u32), &(norm as u32), &scale]);
        }
        if n <= 512 && k <= 32 && std::env::var_os("STRATA_NEMO_OLD_ROUTE").is_none() {
            return self.run("nemo_route_w128", &[], [t, 1, 1], &[&p, &bias, &ids, &wts, &inv, &(n as u32), &(k as u32), &(norm as u32), &scale]);
        }
        self.run("nemo_route", topk_spec(n), [t, 1, 1], &[&p, &bias, &ids, &wts, &inv, &(n as u32), &(k as u32), &(norm as u32), &scale])
    }
    fn moe_route(&self, p: u64, n: usize, k: usize, extra_scale: f32, table: u64, ids: u64, wts: u64, slots: u64, wh: u64, h: u64, mb: u64, nh: usize, h_off: usize, step: u64, t: usize, pid: u64, sigmoid: bool, hid: u64, hmin: i32) -> anyhow::Result<()> {
        let _ = (hid, hmin);
        debug_assert_eq!(pid, 0, "the Vulkan backend has no next-layer prefetch");
        ensure!(n <= 512 && k <= 32, "moe_route: {n} experts, top {k}");
        self.run("moe_route", topk_spec(n), [1, 1, 1], &[&p, &table, &ids, &wts, &slots, &wh, &h, &mb, &step, &(n as u32), &(k as u32), &extra_scale, &(nh as u32), &(h_off as u32), &(t as u32), &(sigmoid as u32)])
    }
    fn moe_prefetch_supported(&self) -> bool { !self.0.gfx11 && !self.0.igpu }
    fn moe_combine(&self, x: u64, ye: u64, w: u64, k: usize, sh: u64, sg: u64, mb: u64, y_off: usize, step: u64, slots: u64, n: usize, t: usize) -> anyhow::Result<()> {
        let err = self.0.st().err.3;
        self.run("moe_combine", &[], [n.div_ceil(256), t, 1], &[&x, &ye, &w, &sh, &sg, &mb, &step, &slots, &err, &(k as u32), &(y_off as u32), &(n as u32)])?;
        if mb != 0 { self.0.skip_rest(&mut self.0.st())?; }
        Ok(())
    }
    fn moe_down_combine(&self, ty: GgmlType, rows: usize, cols: usize, w: u64, stride: usize, slots: u64, k: usize, h: u64, ye: u64, xq: u64,
                        x: u64, wh: u64, sh: u64, sg: u64, mb: u64, y_off: usize, step: u64, t: usize) -> anyhow::Result<()> {
        if t > 1 || xq == 0 || cols % 256 != 0 || k > 32 {  // t > 1 deduplicates shared experts across tokens in moe_gemv
            self.moe_gemv_nm(ty, rows, cols, w, stride, slots, t * k, h, cols, 1, ye, None, xq, t)?;
            return self.moe_combine(x, ye, wh, k, sh, sg, mb, y_off, step, slots, rows, t);
        }
        // Rows per workgroup as moe_gemv's rows per subgroup: each subgroup takes a slot.
        let (rpw, err) = ((2048 / cols).clamp(1, 8), self.0.st().err.3);
        self.run("moe_down_combine", &self.wspec(ty), [rows.div_ceil(rpw), t, 1], &[&w, &slots, &xq, &(stride as u64), &x, &wh, &sh, &sg, &mb, &step,
            &err, &(rows as u32), &((cols / 256) as u32), &((t * k) as u32), &(k as u32), &(y_off as u32), &(rpw as u32)])?;
        if mb != 0 { self.0.skip_rest(&mut self.0.st())?; }
        Ok(())
    }
}

impl Vk {
    fn moe_gemv_nm(&self, ty: GgmlType, rows: usize, cols: usize, w: u64, stride: usize, ids: u64, k: usize, x: u64, x_stride: usize, xg: usize, y: u64, pair: Option<(i64, i64)>, xq: u64, max_dup: usize) -> anyhow::Result<()> {
        ensure!(xg > 0 && k % xg == 0, "moe_gemv: {k} slots in groups of {xg}");
        let (nc, ws, ntok) = (gemv_cols(self.0.llama, ty, cols)?, self.wspec(ty), k / xg);
        let (w2, y2) = pair.unwrap_or((0, 0));
        // Apple/Borealis lowers packed int8 dot through integer ALU; dequant-to-f32 GEMV can be a faster route.
        // Opt-in until measured on x86/AMD too.
        if ty.float_x() || std::env::var_os("STRATA_VK_GEMV_F").is_some() {
            let z = if pair.is_some() { 2 } else { 1 };
            return self.run("moe_gemv_f", &ws, [rows, k, z], &[&w, &ids, &x, &y, &(stride as u64), &(w2 as u64), &(y2 as u64),
                &(x_stride as u32), &(rows as u32), &nc, &(xg as u32)]);
        }
        let xq = if xq != 0 { xq } else {
            ensure!(ntok * cols * 9 / 8 <= XQ, "moe_gemv: {ntok} x {cols} inputs do not fit the quantized-x buffer");
            self.quant_xq(x, x_stride, cols, ntok, self.1.addr())?;
            self.1.addr()
        };
        let max_nm = match max_dup.min(17) {
            0 | 1 => 1u32,
            2..=4 => 4,
            5..=8 => 8,
            _ => 17,
        };
        let spec = [&ws[..], &[max_nm]].concat();
        let rpw = if max_nm > 1 { 1 } else { (4096 / cols).max(1) };
        let z = if pair.is_some() { 2 } else { 1 };
        self.run("moe_gemv_q", &spec, [rows.div_ceil(8 * rpw), k, z], &[&w, &ids, &xq, &y, &(stride as u64), &(w2 as u64), &(y2 as u64),
            &(rows as u32), &nc, &(xg as u32), &(ntok as u32), &(rpw as u32)])
    }
}

/// Does memory type `f` serve an allocation wanted for `want`? Memory the GPU does not cache (AMD flags 0xc0) only
/// when asked for: it would be slow for anything else. On a discrete GPU a DEVICE_LOCAL type serves no HOST
/// allocation — it would pin VRAM — but on UMA iGPUs (`igpu`) residency means nothing: the Intel Arc 140T exposes
/// three types, every one carrying DEVICE_LOCAL and two host-visible, with no plain host-visible type at all.
fn mem_type_ok(f: vk::MemoryPropertyFlags, want: vk::MemoryPropertyFlags, igpu: bool) -> bool {
    f.contains(want) && (f & vk::MemoryPropertyFlags::from_raw(0xc0) & !want).is_empty()
        && (igpu || !f.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL) || want.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL))
}

/// Unique Vulkan heap indices usable by `DEVICE` or `HOST` allocations on an integrated GPU (excluding AMD uncached
/// flags 0xc0). Matches `Inner::buffer`'s fallback from `DEVICE` to `HOST` on APUs with a small BIOS VRAM carveout.
fn igpu_heaps(m: &vk::PhysicalDeviceMemoryProperties) -> Vec<usize> {
    let ok = |f: vk::MemoryPropertyFlags, want| f.contains(want) && (f & vk::MemoryPropertyFlags::from_raw(0xc0) & !want).is_empty();
    let mut heaps = Vec::new();
    for i in 0..m.memory_type_count as usize {
        let mt = m.memory_types[i];
        let h = mt.heap_index as usize;
        if h < m.memory_heap_count as usize
            && DEVICE.iter().chain(HOST.iter()).any(|&w| ok(mt.property_flags, w))
            && !heaps.contains(&h)
        {
            heaps.push(h);
        }
    }
    heaps
}

/// The device-local heaps of a discrete GPU. RADV splits VRAM around a resizable BAR smaller than the card (an MI50
/// with an 8 GiB BAR: 24 + 8 GiB), so every heap counts. The first always does; a later one only above 256 MiB: that
/// is the legacy BAR window, which NVIDIA reports beside a first heap already holding all of VRAM (where a split
/// driver has it, leaving it out undercounts by at most 256 MiB).
fn device_local_heaps(m: &vk::PhysicalDeviceMemoryProperties) -> Vec<usize> {
    let mut v: Vec<usize> = Vec::new();
    for h in 0..m.memory_heap_count as usize {
        let mh = m.memory_heaps[h];
        if mh.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) && (v.is_empty() || mh.size > 256 << 20) { v.push(h); }
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Vulkan's QSA gather is opt-in: unset, zero and invalid values keep the tile sweep, a positive threshold turns
    /// it on, and an unsupported K/V layout keeps it off.
    #[test]
    fn vk_qsa_gather_requires_a_positive_explicit_threshold() {
        assert_eq!(super::vk_qsa_gather_min(None, true), None);
        assert_eq!(super::vk_qsa_gather_min(Some("0"), true), None);
        assert_eq!(super::vk_qsa_gather_min(Some("no"), true), None);
        assert_eq!(super::vk_qsa_gather_min(Some(" 8192 "), true), Some(8192));
        assert_eq!(super::vk_qsa_gather_min(Some("8192"), false), None);
    }

    /// The asked kind of queue family wins wherever the driver lists it; without one, any family with compute does.
    #[test]
    fn compute_family_takes_the_asked_kind() {
        use vk::QueueFlags as F;
        let pick = |flags: &[F], gfx| super::compute_family(&flags.iter()
            .map(|&f| vk::QueueFamilyProperties { queue_flags: f, ..Default::default() }).collect::<Vec<_>>(), gfx);
        let (both, compute, copy) = (F::GRAPHICS | F::COMPUTE, F::COMPUTE, F::TRANSFER);
        assert_eq!((pick(&[both, copy, compute], true), pick(&[both, copy, compute], false)), (Some(0), Some(2)));
        assert_eq!((pick(&[compute, both], true), pick(&[compute, both], false)), (Some(1), Some(0)));
        assert_eq!((pick(&[copy, compute], true), pick(&[copy, both], false)), (Some(1), Some(1)));
        assert_eq!(pick(&[copy], true), None);
    }

    /// `attn_prefill_gather` on the device against an fp32 CPU reference built from the same cache words (as the HIP
    /// test `attn_prefill_gather_matches`): f16, q8, q4 and q2 K/V rows (`ldkv`/`ldkv4`: the block's f16 scale, the
    /// product rounded once to f16), fp32 dots over ascending dims and cells, softmax, gate. Runs once per K/V layout
    /// in a child process (the layout is fixed when the device opens): f16, q8, q4, q2 and mixed q4/q2. Cell lists
    /// with gaps, dense rows (count -1), a later chunk (steps 40, 3000) and the query groups 1, 2, 8 (Qwen4), 12 and
    /// 16 (three and two score scatters a chunk).
    #[test]
    fn attn_prefill_gather_matches() {
        if std::env::var_os("VK_GATHER_KV").is_none() {
            if Vk::new(0).is_err() { eprintln!("skipping: no Vulkan device"); return }
            for (k, v) in [("f16", "f16"), ("q8", "q8"), ("q4", "q4"), ("q2", "q2"), ("q4", "q2")] {
                let out = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "vulkan::tests::attn_prefill_gather_matches", "--nocapture", "--test-threads=1"])
                    .env("VK_GATHER_KV", format!("{k}-{v}")).env("STRATA_KV_K", k).env("STRATA_KV_V", v)
                    .env_remove("STRATA_KV").env_remove("STRATA_KV_Q8").env_remove("STRATA_QSA_GATHER")
                    .output().unwrap();
                let err = String::from_utf8_lossy(&out.stderr);
                eprintln!("--- {k}/{v} ---\n{err}");
                assert!(out.status.success() && err.contains("gather vs the fp32 reference"), "gather with {k}/{v} K/V failed");
            }
            return;
        }
        let Ok(vk) = Vk::new(0) else { eprintln!("skipping: no Vulkan device"); return };
        let (km, vm) = (vk.0.kv_k_mode, vk.0.kv_v_mode);
        assert!(km <= 3 && vm <= 3, "the gather test needs f16/q8/q4/q2 K/V, got {km}/{vm}");
        for (nh, nkv, step0, gated) in [(24, 2, 0, false), (16, 16, 0, false), (16, 2, 40, true), (8, 4, 40, true), (32, 2, 40, true), (16, 2, 3000, true)] {
            gather_case(&vk, km, vm, nh, nkv, step0, gated);
        }
    }

    fn put_byte(buf: &mut [u16], at: usize, v: u8) {
        let sh = (at & 1) * 8;
        buf[at / 2] = (buf[at / 2] & !(0xff << sh)) | ((v as u16) << sh);
    }

    fn get_byte(buf: &[u16], at: usize) -> u8 { ((buf[at / 2] >> ((at & 1) * 8)) & 0xff) as u8 }

    /// Dequantized cache value `off` of row `row` at head width `hd` in K/V mode `m` (0 f16, 1 q8, 2 q4, 3 q2), as
    /// `ldkv`/`ldkv4` in common.glsl.
    fn kv_val(buf: &[u16], row: usize, hd: usize, off: usize, m: u32) -> f32 {
        let rw = crate::cuda::kv_mode_words(m, hd, hd);
        let rb = row * rw * 2;
        let h16 = |i: usize| half::f16::from_bits(buf[i]).to_f32();
        match m {
            0 => h16(row * rw + off),
            1 => {
                let sc = h16(row * rw + hd / 2 + off / 32);
                let qv = get_byte(buf, rb + off) as i8 as f32;
                half::f16::from_f32(qv * sc).to_f32()
            }
            2 => {
                let b = get_byte(buf, rb + off / 2);
                let q = (if off & 1 == 0 { b & 15 } else { b >> 4 }) as i32 - 8;
                let d = h16(row * rw + hd / 4 + off / 32);
                half::f16::from_f32(q as f32 * d).to_f32()
            }
            3 => {
                let b = get_byte(buf, rb + off / 4);
                let q = (b >> (2 * (off & 3))) & 3;
                let d = h16(row * rw + hd / 8 + off / 32);
                let mn = h16(row * rw + hd / 8 + hd / 32 + off / 32);
                half::f16::from_f32((q as f32).mul_add(d, mn)).to_f32()
            }
            _ => unreachable!(),
        }
    }

    fn fill_cache(dst: &mut [u16], rows: usize, hd: usize, m: u32, rnd: &mut impl FnMut() -> f32) {
        let rw = crate::cuda::kv_mode_words(m, hd, hd);
        let h16 = |f: f32| half::f16::from_f32(f).to_bits();
        for r in 0..rows {
            let rb = r * rw * 2;
            match m {
                0 => for d in 0..hd { dst[r * rw + d] = h16(rnd() * 0.1); },
                1 => for b in 0..hd / 32 {
                    dst[r * rw + hd / 2 + b] = h16((rnd().abs() + 0.05) * 0.01);
                    for d in 0..32 { put_byte(dst, rb + 32 * b + d, (rnd() * 25.0) as i8 as u8); }
                },
                2 => {
                    for b in 0..hd / 32 { dst[r * rw + hd / 4 + b] = h16((rnd().abs() + 0.05) * 0.02); }
                    for j in 0..hd / 2 { put_byte(dst, rb + j, ((rnd() + 0.5) * 255.0) as u8); }
                }
                3 => {
                    for b in 0..hd / 32 {
                        dst[r * rw + hd / 8 + b] = h16((rnd().abs() + 0.05) * 0.05);
                        dst[r * rw + hd / 8 + hd / 32 + b] = h16(rnd() * 0.05);
                    }
                    for j in 0..hd / 4 { put_byte(dst, rb + j, ((rnd() + 0.5) * 255.0) as u8); }
                }
                _ => unreachable!(),
            }
        }
    }

    fn gather_case(g: &dyn Backend, km: u32, vm: u32, nh: usize, nkv: usize, step0: usize, gated: bool) {
        let (hd, t) = (256usize, 64usize);
        let scale = 1.0 / (hd as f32).sqrt();
        let mut st = 7u32 + (nh * 131 + step0) as u32;
        let mut rnd = || { st = st.wrapping_mul(1664525).wrapping_add(1013904223); (st >> 9) as f32 / 8388608.0 - 0.5 };
        let q: Vec<f32> = (0..t * nh * hd).map(|_| rnd()).collect();
        let qg: Vec<f32> = if gated { (0..t * nh * 2 * hd).map(|_| 4.0 * rnd()).collect() } else { vec![] };
        let rows = (step0 + t) * nkv;
        let mut kc = vec![0u16; rows * crate::cuda::kv_mode_words(km, hd, hd)];
        let mut vc = vec![0u16; rows * crate::cuda::kv_mode_words(vm, hd, hd)];
        fill_cache(&mut kc, rows, hd, km, &mut rnd);
        fill_cache(&mut vc, rows, hd, vm, &mut rnd);
        // Whole 4-cell blocks, ascending, up to sst's 2052 cells; every 16th row dense (qsa_select's count -1).
        let sst = 1 + 2052 + 4;
        let mut sel = vec![0i32; t * sst];
        for r in 0..t {
            let p = (step0 + r) as i32;
            if r % 16 == 15 { sel[r * sst] = -1; continue; }
            let cells: Vec<i32> = (0..=p / 4).filter(|&b| b == 0 || b % 5 != 0)
                .flat_map(|b| [4 * b, 4 * b + 1, 4 * b + 2, 4 * b + 3]).filter(|&c| c <= p).take(2052).collect();
            sel[r * sst] = cells.len() as i32;
            sel[r * sst + 1..r * sst + 1 + cells.len()].copy_from_slice(&cells);
        }
        let mut cpu = vec![0f32; q.len()];
        for r in 0..t {
            let dense = sel[r * sst] < 0;
            let n = if dense { step0 + r + 1 } else { sel[r * sst] as usize };
            let own: Vec<i32> = (0..=(step0 + r) as i32).collect();
            let cells: &[i32] = if dense { &own } else { &sel[r * sst + 1..r * sst + 1 + n] };
            for h in 0..nh {
                let kh = h / (nh / nkv);
                let qrow = &q[r * nh * hd + h * hd..r * nh * hd + (h + 1) * hd];
                let sc: Vec<f32> = cells.iter().map(|&c| (0..hd).map(|d| qrow[d] * kv_val(&kc, c as usize * nkv + kh, hd, d, km)).sum::<f32>() * scale).collect();
                let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = sc.iter().map(|&s| (s - mx).exp()).collect();
                let den: f32 = e.iter().sum();
                for d in 0..hd {
                    let a: f32 = cells.iter().enumerate().map(|(j, &c)| e[j] * kv_val(&vc, c as usize * nkv + kh, hd, d, vm)).sum();
                    let gate = if gated { 1.0 / (1.0 + (-qg[r * nh * 2 * hd + h * 2 * hd + hd + d]).exp()) } else { 1.0 };
                    cpu[r * nh * hd + h * hd + d] = a / den * gate;
                }
            }
        }
        let (gq, gk, gv) = (g.alloc(4 * q.len()).unwrap(), g.alloc(2 * kc.len()).unwrap(), g.alloc(2 * vc.len()).unwrap());
        let (go, gsel, gs) = (g.alloc(4 * q.len()).unwrap(), g.alloc(4 * sel.len()).unwrap(), g.alloc(4).unwrap());
        let gg = g.alloc(4 * qg.len().max(1)).unwrap();
        g.put(&q, &gq, 0).unwrap();
        g.put(&kc, &gk, 0).unwrap();
        g.put(&vc, &gv, 0).unwrap();
        g.put(&sel, &gsel, 0).unwrap();
        g.put(&[step0 as i32], &gs, 0).unwrap();
        if gated { g.put(&qg, &gg, 0).unwrap(); }
        let qga = if gated { gg.addr() } else { 0 };
        g.attn_prefill_gather(gq.addr(), gk.addr(), gv.addr(), qga, go.addr(), gs.addr(), t, nh, nkv, hd, scale, gsel.addr(), sst).unwrap();
        g.sync().unwrap();
        let gather: Vec<f32> = g.get(&go, 0, q.len()).unwrap();
        let wg = gather.iter().zip(&cpu).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        let mag = cpu.iter().map(|v| v.abs()).fold(0f32, f32::max);
        eprintln!("G {} step {step0} gate {gated} K/V {km}/{vm}: gather vs the fp32 reference: max |diff| {wg:e} (max |out| {mag:e})", nh / nkv);
        assert!(mag > 1e-3 && wg < 1e-4, "G {} step {step0} gate {gated} K/V {km}/{vm}: gather vs the fp32 reference: max |diff| = {wg}", nh / nkv);
    }

    /// `attn_prefill_gather` against the masked tile sweep (`attn_prefill_m`) on the same Q/K/V and the same selected
    /// cells, compared on the attention output itself (before the output projection and the following layers). One
    /// block selection per row feeds both the sweep's block mask and the gather's cell list, with selected 4-cell
    /// blocks on both sides of a 32-key tile boundary (blocks 7 and 8 around key 32) and of a 128-key mask word
    /// boundary (blocks 31 and 32 around key 128); 128 queries starting at 96 cross the 64-query tile boundary.
    /// Gather reduces in fp32 while the sweep rounds q and the softmax weights to f16, so the two agree only to that
    /// rounding.
    #[test]
    fn attn_prefill_gather_matches_sweep_across_tile_boundary() {
        let Ok(vk) = Vk::new(0) else { eprintln!("skipping: no Vulkan device"); return };
        let g: &dyn Backend = &vk;
        let (km, vm) = (vk.0.kv_k_mode, vk.0.kv_v_mode);
        assert!(km <= 3 && vm <= 3, "the gather test needs f16/q8/q4/q2 K/V, got {km}/{vm}");
        let (hd, nh, nkv, step0, t) = (256usize, 24usize, 2usize, 96usize, 128usize);
        let scale = 1.0 / (hd as f32).sqrt();
        let mut st = 0x5eedu32;
        let mut rnd = || { st = st.wrapping_mul(1664525).wrapping_add(1013904223); (st >> 9) as f32 / 8388608.0 - 0.5 };
        let q: Vec<f32> = (0..t * nh * hd).map(|_| 4.0 * rnd()).collect();
        let qg: Vec<f32> = (0..t * nh * 2 * hd).map(|_| 4.0 * rnd()).collect();
        let rows = (step0 + t) * nkv;
        let mut kc = vec![0u16; rows * crate::cuda::kv_mode_words(km, hd, hd)];
        let mut vc = vec![0u16; rows * crate::cuda::kv_mode_words(vm, hd, hd)];
        fill_cache(&mut kc, rows, hd, km, &mut rnd);
        fill_cache(&mut vc, rows, hd, vm, &mut rnd);
        let (sst, mw) = (1 + 2052 + 4, (step0 + t).div_ceil(128) + 1);
        let mrows = t.next_multiple_of(64);
        let mut sel = vec![0i32; t * sst];
        let mut mask = vec![0u32; mrows * mw];
        let (mut cross32, mut cross128) = (0usize, 0usize);
        for r in 0..t {
            let p = step0 + r;
            let blocks: Vec<usize> = (0..=p / 4)
                .filter(|&b| 4 * b + 3 <= p && (b == 0 || b % 3 == 0 || matches!(b, 7 | 8 | 15 | 16 | 31 | 32))).collect();
            if blocks.iter().any(|&b| 4 * b + 3 < 32) && blocks.iter().any(|&b| 4 * b >= 32) { cross32 += 1; }
            if blocks.iter().any(|&b| 4 * b + 3 < 128) && blocks.iter().any(|&b| 4 * b >= 128) { cross128 += 1; }
            let cells: Vec<i32> = blocks.iter().flat_map(|&b| [4 * b as i32, 4 * b as i32 + 1, 4 * b as i32 + 2, 4 * b as i32 + 3]).collect();
            assert!(!cells.is_empty() && cells.len() < sst);
            sel[r * sst] = cells.len() as i32;
            sel[r * sst + 1..r * sst + 1 + cells.len()].copy_from_slice(&cells);
            for &b in &blocks { mask[r * mw + (b >> 5)] |= 1u32 << (b & 31); }
        }
        assert!(cross32 > 0 && cross128 > 0, "no row selects cells on both sides of the 32-key and 128-key boundaries");
        let (gq, gk, gv, gg) = (g.alloc(4 * q.len()).unwrap(), g.alloc(2 * kc.len()).unwrap(), g.alloc(2 * vc.len()).unwrap(), g.alloc(4 * qg.len()).unwrap());
        let (gm, gsel, gs) = (g.alloc(4 * mask.len()).unwrap(), g.alloc(4 * sel.len()).unwrap(), g.alloc(4).unwrap());
        let (gom, gog) = (g.alloc(4 * q.len()).unwrap(), g.alloc(4 * q.len()).unwrap());
        g.put(&q, &gq, 0).unwrap();
        g.put(&kc, &gk, 0).unwrap();
        g.put(&vc, &gv, 0).unwrap();
        g.put(&qg, &gg, 0).unwrap();
        g.put(&mask, &gm, 0).unwrap();
        g.put(&sel, &gsel, 0).unwrap();
        g.put(&[step0 as i32], &gs, 0).unwrap();
        g.attn_prefill_m(gq.addr(), gk.addr(), gv.addr(), gg.addr(), gom.addr(), gs.addr(), t, nh, nkv, hd, scale, gm.addr(), mw, 0, 0).unwrap();
        g.sync().unwrap();
        let sweep: Vec<f32> = g.get(&gom, 0, q.len()).unwrap();
        g.attn_prefill_gather(gq.addr(), gk.addr(), gv.addr(), gg.addr(), gog.addr(), gs.addr(), t, nh, nkv, hd, scale, gsel.addr(), sst).unwrap();
        g.sync().unwrap();
        let gather: Vec<f32> = g.get(&gog, 0, q.len()).unwrap();
        assert!(sweep.iter().all(|v| v.is_finite()), "sweep output contains non-finite values");
        assert!(gather.iter().all(|v| v.is_finite()), "gather output contains non-finite values");
        let diff = gather.iter().zip(&sweep).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let mag = gather.iter().map(|v| v.abs()).fold(0f32, f32::max);
        eprintln!("gather vs sweep across the 32/128-key and 64-query tile boundaries: max |diff| {diff:e} (max |out| {mag:e})");
        assert!(mag > 1e-3, "attention output is too small to compare: max |out| {mag:e}");
        assert!(diff <= 5e-3 * mag.max(1e-3), "gather vs sweep across tile boundaries: max |diff| {diff:e} of max |out| {mag:e}");
    }

    #[test]
    fn fixed_subgroup_without_size_requests() {
        assert!(supported_subgroup(32, 32, 32, false));
        assert!(supported_subgroup(64, 64, 64, false));
        assert!(!supported_subgroup(32, 32, 64, false));
        assert!(!supported_subgroup(16, 16, 16, false));
        assert!(!supported_subgroup(16, 64, 32, false));
        assert!(supported_subgroup(16, 64, 16, true));
    }

    #[test]
    fn buffer_size_covers_partial_words() {
        for n in 0..=4 { assert_eq!(buffer_size(n), 4); }
        for n in 5..=8 { assert_eq!(buffer_size(n), 8); }
        assert_eq!(buffer_size((1usize << 32) + 1), (1u64 << 32) + 4);
    }

    #[test]
    fn igpu_heaps_combines_vram_and_gtt_without_duplicates_or_uncached() {
        let mut m = vk::PhysicalDeviceMemoryProperties::default();
        m.memory_heap_count = 3;
        m.memory_heaps[0] = vk::MemoryHeap { size: 512 << 20, flags: vk::MemoryHeapFlags::DEVICE_LOCAL };
        m.memory_heaps[1] = vk::MemoryHeap { size: 16 << 30, flags: vk::MemoryHeapFlags::empty() };
        m.memory_heaps[2] = vk::MemoryHeap { size: 256 << 20, flags: vk::MemoryHeapFlags::empty() };
        m.memory_type_count = 5;
        // Heap 0: DEVICE_LOCAL (512 MB BIOS carveout on Radeon 890M)
        m.memory_types[0] = vk::MemoryType { property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL, heap_index: 0 };
        // Heap 0 duplicate: DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT
        m.memory_types[1] = vk::MemoryType {
            property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            heap_index: 0,
        };
        // Heap 1: GTT HOST_VISIBLE | HOST_COHERENT | HOST_CACHED (16 GB unified LPDDR)
        m.memory_types[2] = vk::MemoryType {
            property_flags: vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_CACHED,
            heap_index: 1,
        };
        // Heap 2: AMD device-coherent / uncached only (flags 0xc0) — must be excluded
        m.memory_types[3] = vk::MemoryType {
            property_flags: vk::MemoryPropertyFlags::from_raw(0xc6),
            heap_index: 2,
        };
        // Heap 1 duplicate: HOST_VISIBLE | HOST_COHERENT
        m.memory_types[4] = vk::MemoryType {
            property_flags: vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            heap_index: 1,
        };
        assert_eq!(igpu_heaps(&m), vec![0, 1]);
    }

    #[test]
    fn drm_free_reads_the_matching_cards_sysfs_counters() {
        let root = std::env::temp_dir().join(format!("strata-drm-free-{}", std::process::id()));
        // A card with other IDs next to a matching one.
        for (card, vendor, device) in [("card0", "0x8086", "0x4680"), ("card2", "0x1002", "0x66a0")] {
            let dev = root.join(card).join("device");
            std::fs::create_dir_all(&dev).unwrap();
            std::fs::write(dev.join("vendor"), format!("{vendor}\n")).unwrap();
            std::fs::write(dev.join("device"), format!("{device}\n")).unwrap();
        }
        let matched = root.join("card2").join("device");
        std::fs::write(matched.join("mem_info_vram_total"), "34342961152\n").unwrap();
        std::fs::write(matched.join("mem_info_vram_used"), "26446422016\n").unwrap();
        // The render node of the same card: its device/ is a symlink to the same PCI directory.
        #[cfg(unix)]
        {
            let rn = root.join("renderD129").join("device");
            std::fs::create_dir_all(rn.parent().unwrap()).unwrap();
            std::os::unix::fs::symlink(matched, rn).unwrap();
        }
        // The same IDs on a card with no counters: found first or not, it must not spoil the match.
        let bare = root.join("card3").join("device");
        std::fs::create_dir_all(&bare).unwrap();
        std::fs::write(bare.join("vendor"), "0x1002\n").unwrap();
        std::fs::write(bare.join("device"), "0x66a0\n").unwrap();
        let dev = drm_device(0x1002, 0x66a0, &root).unwrap();
        assert_eq!(drm_free(&dev), Some(34342961152 - 26446422016));
        std::fs::write(dev.join("mem_info_vram_used"), "34342961150").unwrap();
        assert_eq!(drm_free(&dev), Some(2));
        assert_eq!(drm_device(0x1002, 0x4680, &root), None, "no card carries both IDs");
        assert_eq!(drm_device(0x9999, 0x66a0, &root), None, "no such card");
        // A second card with the same IDs and counters: nothing says which one the device is — no guess.
        let twin = root.join("card4").join("device");
        std::fs::create_dir_all(&twin).unwrap();
        std::fs::write(twin.join("vendor"), "0x1002\n").unwrap();
        std::fs::write(twin.join("device"), "0x66a0\n").unwrap();
        std::fs::write(twin.join("mem_info_vram_total"), "34342961152\n").unwrap();
        std::fs::write(twin.join("mem_info_vram_used"), "10000000000\n").unwrap();
        assert_eq!(drm_device(0x1002, 0x66a0, &root), None, "two identical cards: ambiguous");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mem_type_ok_serves_host_allocations_from_device_local_types_on_an_intel_uma_igpu() {
        // Intel Arc 140T (vulkaninfo): one DEVICE_LOCAL heap, three types, every one DEVICE_LOCAL,
        // two host-visible, no plain host-visible type. A HOST want must not come back empty-handed.
        let device_local = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        let coherent = device_local | vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let cached = coherent | vk::MemoryPropertyFlags::HOST_CACHED;
        assert!(!mem_type_ok(device_local, HOST[0], true)); // not host-visible: unusable for HOST anywhere
        assert!(!mem_type_ok(coherent, HOST[0], true)); // missing HOST_CACHED
        assert!(mem_type_ok(cached, HOST[0], true));
        assert!(mem_type_ok(coherent, HOST[1], true));
        assert!(mem_type_ok(device_local, DEVICE[0], true));
        // On a discrete GPU the old rule stands: DEVICE_LOCAL types serve no HOST allocation.
        assert!(!mem_type_ok(cached, HOST[0], false));
        assert!(mem_type_ok(
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_CACHED,
            HOST[0],
            false
        ));
    }

    #[test]
    fn device_local_heaps_sums_all_heaps_when_vram_is_split_around_the_bar_aperture() {
        let mut m = vk::PhysicalDeviceMemoryProperties::default();
        m.memory_heap_count = 3;
        // Heap 0: main device-local VRAM
        m.memory_heaps[0] = vk::MemoryHeap { size: 24 << 30, flags: vk::MemoryHeapFlags::DEVICE_LOCAL };
        // Heap 1: host/GTT heap
        m.memory_heaps[1] = vk::MemoryHeap { size: 4 << 30, flags: vk::MemoryHeapFlags::empty() };
        // Heap 2: second device-local heap — the BAR-visible window
        // (resizable BAR smaller than total VRAM splits VRAM around the aperture)
        m.memory_heaps[2] = vk::MemoryHeap { size: 8 << 30, flags: vk::MemoryHeapFlags::DEVICE_LOCAL };
        assert_eq!(device_local_heaps(&m), vec![0, 2]);
    }

    #[test]
    fn device_local_heaps_single_heap_card_unchanged() {
        let mut m = vk::PhysicalDeviceMemoryProperties::default();
        m.memory_heap_count = 2;
        m.memory_heaps[0] = vk::MemoryHeap { size: 24 << 30, flags: vk::MemoryHeapFlags::DEVICE_LOCAL };
        m.memory_heaps[1] = vk::MemoryHeap { size: 4 << 30, flags: vk::MemoryHeapFlags::empty() };
        assert_eq!(device_local_heaps(&m), vec![0]);
    }

    #[test]
    fn device_local_heaps_skips_the_small_bar_window() {
        // NVIDIA without resizable BAR: all of VRAM in heap 0, and a 246 MiB DEVICE_LOCAL window into it in heap 2.
        let mut m = vk::PhysicalDeviceMemoryProperties::default();
        m.memory_heap_count = 3;
        m.memory_heaps[0] = vk::MemoryHeap { size: 12 << 30, flags: vk::MemoryHeapFlags::DEVICE_LOCAL };
        m.memory_heaps[1] = vk::MemoryHeap { size: 16 << 30, flags: vk::MemoryHeapFlags::empty() };
        m.memory_heaps[2] = vk::MemoryHeap { size: 246 << 20, flags: vk::MemoryHeapFlags::DEVICE_LOCAL };
        assert_eq!(device_local_heaps(&m), vec![0]);
    }

    #[test]
    fn topk_rows_shared_memory_fits_16kb() {
        for final_pass in [0u32, 1] {
            let smem = spv_smem::shared_bytes("topk_rows", &[0, final_pass], 0).unwrap();
            assert!(smem <= 16384, "topk_rows pass {final_pass} needs {smem} bytes of shared memory");
        }
    }

    #[test]
    fn vulkan_q4_dflash_soa_matches_cpu() {
        let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
        let (rows, cols, nt) = (32usize, 256usize, 2usize);
        let nb = cols / 32;
        let n = rows * nb;
        let mut raw = vec![0u8; n * 18];
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        for i in 0..n {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            let d = half::f16::from_f32(((s & 0xff) as f32 - 128.0) / 64.0);
            raw[i * 16..i * 16 + 16].copy_from_slice(&(s as u128).to_le_bytes()[..16]);
            raw[n * 16 + i * 2..n * 16 + i * 2 + 2].copy_from_slice(&d.to_le_bytes());
        }
        let x: Vec<f32> = (0..nt * cols).map(|i| ((i % 23) as f32 - 11.0) * 0.03125).collect();
        let x16: Vec<u8> = x.iter().flat_map(|&v| half::f16::from_f32(v).to_le_bytes()).collect();
        let wb = vk.alloc(raw.len()).unwrap();
        vk.htod(&raw, &wb, 0).unwrap();
        let xb = vk.alloc(x16.len()).unwrap();
        vk.htod(&x16, &xb, 0).unwrap();
        let yb = vk.alloc(nt * rows * 4).unwrap();
        let (wp, xp, yp) = (wb.addr(), xb.addr(), yb.addr());
        vk.run("gemvn_q4_f16_m2_soa", &[], [rows / 16, 1, 1],
            &[&wp, &xp, &yp, &(rows as u32), &(cols as u32), &(cols as u32), &(rows as u32), &(nt as u32), &1.0f32]).unwrap();
        let mut out = vec![0f32; nt * rows];
        let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), nt * rows * 4) };
        vk.dtoh(&yb, 0, bytes).unwrap();
        for m in 0..nt {
            for row in 0..rows {
                let mut want = 0f32;
                for b in 0..nb {
                    let i = row * nb + b;
                    let d = half::f16::from_le_bytes([raw[n * 16 + i * 2], raw[n * 16 + i * 2 + 1]]).to_f32();
                    for j in 0..32 {
                        let back = raw[i * 16 + (j & 15)];
                        let q = if j < 16 { back & 15 } else { back >> 4 };
                        want += ((q as i32 - 8) as f32 * d) * x[m * cols + b * 32 + j];
                    }
                }
                let got = out[m * rows + row];
                assert!((got - want).abs() <= 0.05 * want.abs().max(1.0), "row {row} m {m}: got {got}, want {want}");
            }
        }
    }

    #[test]
    fn vulkan_gemvn_nt1_accepts_larger_token_stride_with_soa_weights() {
        // GDN's interleaved q/k/v projection passes a token stride (the full qkv width) that is
        // larger than each matrix's rows. For nt=1 the stride is never applied; it must still
        // select the SoA fast kernel instead of gemv_q, which cannot read SoA weights.
        let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
        if !vk.fast_float_gemv(GgmlType::Q8_0) || std::env::var_os("STRATA_VK_COOP_A8").is_none() {
            eprintln!("SKIP: needs the SoA fast GEMV path (STRATA_VK_COOP_A8=1, as in run-nemochonk-q3.sh)");
            return;
        }
        let (rows, cols) = (16usize, 256usize);
        let nb = cols / GgmlType::Q8_0.block_elems();
        let mut raw = vec![0u8; rows * nb * 34];
        for blk in 0..rows * nb {
            raw[blk * 34..blk * 34 + 2].copy_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
            raw[blk * 34 + 2..blk * 34 + 34].fill(1);
        }
        let src = vk.alloc(raw.len()).unwrap();
        vk.htod(&raw, &src, 0).unwrap();
        let dst = vk.alloc(raw.len()).unwrap();
        vk.repack_soa(GgmlType::Q8_0, rows, cols, 1, raw.len(), src.addr(), dst.addr()).unwrap();
        vk.sync().unwrap();
        let w = GpuTensor::new(GgmlType::Q8_0, rows, cols, dst).with_soa(true);
        let xb = vk.alloc(4 * cols).unwrap();
        let xv = vec![1.0f32; cols];
        let xbytes = unsafe { std::slice::from_raw_parts(xv.as_ptr().cast::<u8>(), xv.len() * 4) };
        vk.htod(xbytes, &xb, 0).unwrap();
        vk.sync().unwrap();
        let stride = rows * 3;
        let yb = vk.alloc(4 * stride).unwrap();
        let b = &vk as &dyn Backend;
        let yb2 = vk.alloc(4 * rows).unwrap();
        b.gemv(&w, xb.addr(), yb2.addr()).unwrap();
        let want = b.get::<f32>(&yb2, 0, rows).unwrap();
        assert!(want.iter().all(|v| v.is_finite()), "reference gemv produced non-finite values: {want:?}");
        b.gemvn(&w, xb.addr(), cols, yb.addr(), stride, 1).unwrap();
        let got = b.get::<f32>(&yb, 0, rows).unwrap();
        for (row, (&v, &w)) in got.iter().zip(&want).enumerate() {
            assert!(v.is_finite() && (v - w).abs() <= 1e-4 * w.abs().max(1.0),
                "row {row}: gemvn {v}, direct gemv {w}");
        }
    }

    #[test]
    fn vulkan_topk_rows_matches_cpu() {
        let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
        let n = 248_320usize;
        let rows = 4usize;
        let k = 32usize;
        let mut data = vec![0f32; rows * n];
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        for v in &mut data {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            *v = ((s >> 40) as f32 / (1u64 << 24) as f32) * 20.0 - 10.0;
        }
        // Row 1: deliberate ties
        data[n + 500] = 15.0; data[n + 100] = 15.0; data[n + 90000] = 15.0;
        // Row 2: adversarial — 14 top entries all mapped to thread 0 in workgroup 0 (i = 256 * 32 * m)
        for m in 0..14 { data[2 * n + m * 256 * 32] = 50.0 - m as f32 * 0.25; }
        let buf = vk.alloc(rows * n * 4).unwrap();
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), data.len() * 4) };
        vk.htod(bytes, &buf, 0).unwrap();
        let got = vk.topk_rows(buf.addr(), n, rows, k).unwrap().expect("Some topk");
        let mut times = Vec::new();
        for i in 0..25 {
            let start = std::time::Instant::now();
            let single = vk.topk_rows(buf.addr(), n, rows, 1).unwrap().unwrap();
            if i >= 4 { times.push(start.elapsed()); }
            for r in 0..rows { assert_eq!(single[r], got[r * k]); }
        }
        times.sort();
        eprintln!("single dispatch enabled {}, top-1 median {:?}", vk.0.single_top1, times[10]);
        assert_eq!(got.len(), rows * k);
        for r in 0..rows {
            let row = &data[r * n..(r + 1) * n];
            let mut idx: Vec<(u32, f32)> = row.iter().enumerate().map(|(i, &v)| (i as u32, v)).collect();
            idx.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            let expect = &idx[..k];
            let actual = &got[r * k..(r + 1) * k];
            assert_eq!(actual, expect, "row {r} mismatch");
        }
        // Short rows leave many empty partitions. Ignore NaNs, prefer the
        // earlier signed zero on ties and fall back if no finite winner exists.
        let b = &vk as &dyn Backend;
        b.put(&[f32::NAN, -0.0, 0.0, -1.0], &buf, 0).unwrap();
        let winner = vk.topk_rows(buf.addr(), 4, 1, 1).unwrap().unwrap();
        assert_eq!(winner[0].0, 1);
        assert_eq!(winner[0].1.to_bits(), (-0.0f32).to_bits());
        assert!(vk.topk_rows(buf.addr(), 1, 1, 1).unwrap().is_none());
    }
}

#[test]
fn host_readback_requires_pending_work_outside_recording() {
    assert!(check_readback(false, false, false, true).is_ok());
    assert!(check_readback(false, false, false, false).is_err());
    assert!(check_readback(true, false, false, true).is_err());
    assert!(check_readback(false, true, false, true).is_err());
    assert!(check_readback(false, false, true, true).is_err());
}

/// Hold the second submission behind the unused transfer timeline. Even if the
/// waiter regresses to waiting for all work, release the gate before asserting.
#[test]
#[ignore = "requires Vulkan hardware"]
fn host_readback_waits_only_for_the_requested_submission() -> anyhow::Result<()> {
    let gpu = Vk::new(0)?;
    gpu.sync()?;
    assert!(gpu.kick_signal().is_err());
    gpu.batch(&mut || { assert!(gpu.kick_signal().is_err()); Ok(()) })?;
    gpu.graph(42, &mut || { assert!(gpu.kick_signal().is_err()); Ok(()) })?;
    if gpu.beside_overlaps() {
        gpu.beside(&mut || { assert!(gpu.kick_signal().is_err()); Ok(()) })?;
    }
    if gpu.copy_beside_overlaps() {
        gpu.copy_beside(&mut || { assert!(gpu.kick_signal().is_err()); Ok(()) })?;
        gpu.copy_independent(&mut || { assert!(gpu.kick_signal().is_err()); Ok(()) })?;
        gpu.copy_join()?;
    }
    let (a, pa) = gpu.host_mailbox(64)?;
    let (b, pb) = gpu.host_mailbox(64)?;
    let ones = (&gpu as &dyn Backend).zeros::<f32>(64)?;
    (&gpu as &dyn Backend).put(&[1.0f32; 64], &ones, 0)?;
    gpu.add(a.addr(), ones.addr(), 64)?;
    let first = gpu.kick_signal()?.unwrap();
    let wait = gpu.signal_waiter().unwrap();
    let foreign = HostSignal { timeline: Arc::new(()), value: first.value };
    assert!(wait(foreign).is_err());
    gpu.add(b.addr(), ones.addr(), 64)?;
    let gate = gpu.0.st().tval + 1;
    gpu.0.st().twait = gate;
    let second = gpu.kick_signal()?.unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let value = first.value();
    let worker = wait.clone();
    std::thread::spawn(move || { let _ = tx.send(worker(first)); });
    let result = rx.recv_timeout(std::time::Duration::from_secs(5));
    unsafe {
        gpu.0.dev.signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(gpu.0.tsem).value(gate))?;
    }
    result??;
    assert!(second.value() > value && value > 0);
    for i in 0..64 { assert_eq!(unsafe { pa.cast::<f32>().add(i).read_volatile() }, 1.0); }
    drop(gpu);
    wait(second)?;
    for i in 0..64 { assert_eq!(unsafe { pb.cast::<f32>().add(i).read_volatile() }, 1.0); }
    Ok(())
}

#[test]
fn vulkan_copy_beside_and_independent_round_trip() {
    let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    let overlaps = vk.copy_beside_overlaps();
    eprintln!("vulkan_copy_beside_and_independent_round_trip: copy_beside_overlaps={overlaps} tq={}", vk.0.tq.is_some());
    let to_bytes = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
    let read_f32 = |vk: &Vk, b: &Buf, n: usize| -> Vec<f32> {
        let mut out = vec![0f32; n];
        let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), n * 4) };
        vk.dtoh(b, 0, dst).unwrap();
        out
    };
    // Small (<= 64 KB, would otherwise inline via cmd_update_buffer) and large (> 64 KB, staged).
    let n_small = 1024usize;
    let n_large = 32768usize;
    let small_src: Vec<f32> = (0..n_small).map(|i| (i as f32) * 0.25 + 1.0).collect();
    let large_src: Vec<f32> = (0..n_large).map(|i| ((i % 97) as f32) * 0.5 - 10.0).collect();
    let ones_s = vec![2.0f32; n_small];
    let ones_l = vec![3.0f32; n_large];
    let dst_s = vk.alloc(n_small * 4).unwrap();
    let dst_l = vk.alloc(n_large * 4).unwrap();
    let acc_s = vk.alloc(n_small * 4).unwrap();
    let acc_l = vk.alloc(n_large * 4).unwrap();
    vk.htod(to_bytes(&ones_s), &acc_s, 0).unwrap();
    vk.htod(to_bytes(&ones_l), &acc_l, 0).unwrap();
    // 1. copy_beside orders after prior compute and routes both small (<= 64 KB) and large copies to the transfer queue.
    let t0 = vk.0.st().tval;
    vk.add(acc_s.addr(), acc_s.addr(), n_small).unwrap();
    vk.copy_beside(&mut || vk.htod(to_bytes(&small_src), &dst_s, 0)).unwrap();
    let (t1, cw1) = { let st = vk.0.st(); (st.tval, st.cwait) };
    vk.copy_beside(&mut || vk.htod(to_bytes(&large_src), &dst_l, 0)).unwrap();
    let (t2, cw2) = { let st = vk.0.st(); (st.tval, st.cwait) };
    vk.copy_join().unwrap();
    let tw1 = vk.0.st().twait;
    if overlaps {
        assert!(t1 > t0 && cw1 == t1, "small copy_beside did not submit to transfer queue: t0={t0} t1={t1} cw1={cw1}");
        assert!(t2 > t1 && cw2 == t2 && tw1 >= t2, "large copy_beside/copy_join did not arm twait: t1={t1} t2={t2} cw2={cw2} tw1={tw1}");
    }
    vk.add(acc_s.addr(), dst_s.addr(), n_small).unwrap();
    vk.add(acc_l.addr(), dst_l.addr(), n_large).unwrap();
    let got_s = read_f32(&vk, &acc_s, n_small);
    let got_l = read_f32(&vk, &acc_l, n_large);
    for i in 0..n_small { assert_eq!(got_s[i], 4.0 + small_src[i], "copy_beside small[{i}]"); }
    for i in 0..n_large { assert_eq!(got_l[i], 3.0 + large_src[i], "copy_beside large[{i}]"); }

    // 2. copy_independent overlaps independent transfers with queued compute and preserves twait across copy_join.
    let small2: Vec<f32> = (0..n_small).map(|i| (i as f32) * 0.125 - 5.0).collect();
    let large2: Vec<f32> = (0..n_large).map(|i| ((i % 53) as f32) * 0.25 + 7.0).collect();
    let t3 = vk.0.st().tval;
    vk.add(acc_s.addr(), acc_s.addr(), n_small).unwrap();
    vk.copy_independent(&mut || {
        vk.htod(to_bytes(&small2), &dst_s, 0)?;
        vk.htod(to_bytes(&large2), &dst_l, 0)
    }).unwrap();
    let (t4, cw4) = { let st = vk.0.st(); (st.tval, st.cwait) };
    vk.copy_join().unwrap();
    let tw2 = vk.0.st().twait;
    if overlaps {
        assert!(t4 > t3 && cw4 == t4 && tw2 >= t4, "copy_independent/copy_join did not arm twait: t3={t3} t4={t4} cw4={cw4} tw2={tw2}");
    }
    eprintln!("vulkan_copy_beside_and_independent_round_trip: tval={t0}->{t1}->{t2}->{t4} twait=({tw1},{tw2})");
    vk.add(acc_s.addr(), dst_s.addr(), n_small).unwrap();
    vk.add(acc_l.addr(), dst_l.addr(), n_large).unwrap();
    let got_s2 = read_f32(&vk, &acc_s, n_small);
    let got_l2 = read_f32(&vk, &acc_l, n_large);
    for i in 0..n_small { assert_eq!(got_s2[i], 2.0 * (4.0 + small_src[i]) + small2[i], "copy_independent small[{i}]"); }
    for i in 0..n_large { assert_eq!(got_l2[i], (3.0 + large_src[i]) + large2[i], "copy_independent large[{i}]"); }
}

#[test]
fn aurora_gpu_memory_dual_ledger_parsing() {
    let sample = "\
limit 65157448704
client_limit 64631985408
held_limit 33629650944
unreclaimable_limit 45063732264
client_unreclaimable_limit 33629650944
user_committed 20000000000
user_unreclaimable 12000000000
private_held 8000000000
";
    let m = parse_aurora_gpu_memory(sample).unwrap();
    assert_eq!(m.commit_free(), 64631985408 - 20000000000);
    assert_eq!(m.held_free(), 33629650944 - 8000000000);
    assert_eq!(m.unreclaimable_free(), 33629650944 - 12000000000);
    assert!(parse_aurora_gpu_memory("unrelated 1\n").is_none());
}

#[test]
fn uma_zero_after_dirty_reuse() {
    let Ok(gpu) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    eprintln!("zero allocation feature: {}", gpu.0.zero_alloc);
    let b = &gpu as &dyn Backend;
    for n in [1024, 262144] {
        let dirty = vec![0xdead_beefu32; n];
        for _ in 0..4 {
            let buf = b.alloc(n * 4).unwrap();
            assert!(b.get::<u32>(&buf, 0, n).unwrap().iter().all(|&x| x == 0));
            b.put(&dirty, &buf, 0).unwrap();
            assert_eq!(b.get::<u32>(&buf, 0, n).unwrap(), dirty);
            // Also verify HOST_CACHED ZERO_ALLOC reuse and direct UMA htod/dtoh round-trip.
            let hbuf = b.alloc_host(n * 4).unwrap();
            assert!(b.get::<u32>(&hbuf, 0, n).unwrap().iter().all(|&x| x == 0));
            b.put(&dirty, &hbuf, 0).unwrap();
            assert_eq!(b.get::<u32>(&hbuf, 0, n).unwrap(), dirty);
        }
    }
}

#[test]
fn uma_readback_compute_and_views() {
    let Ok(gpu) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    if !gpu.0.direct_readback { eprintln!("SKIP: direct readback disabled"); return; }
    let b = &gpu as &dyn Backend;
    let n = 131072;
    let y = b.alloc(n * 4).unwrap();
    b.put(&vec![1.0f32; n], &y, 0).unwrap();
    // Alternate paths to reduce clock/temperature bias. Timings are diagnostic only.
    let x = b.alloc_readback(n * 4).unwrap();
    let staged = b.alloc(n * 4).unwrap();
    let mut times = [Vec::new(), Vec::new()];
    for i in 1..=40 {
        for j in [i % 2, 1 - i % 2] {
            let buf = [&staged, &x][j];
            let t = std::time::Instant::now();
            b.add(buf.addr(), y.addr(), n).unwrap();
            let got = b.get::<f32>(buf, 0, n).unwrap();
            if i > 5 { times[j].push(t.elapsed()); }
            assert!(got.iter().all(|&v| v == i as f32));
        }
    }
    for (name, mut samples) in ["staged", "direct"].into_iter().zip(times) {
        samples.sort();
        eprintln!("{name} add + read 512 KiB median {:?}", samples[samples.len()/2]);
    }
    let view = Buf::new(x.addr() + 16, 32, x);
    b.put(&[123.0f32], &view, 2).unwrap();
    assert_eq!(b.get::<f32>(&view, 1, 3).unwrap(), [40.0, 123.0, 40.0]);
    drop(view);
    assert!(gpu.0.st().readbacks.is_empty());
}

#[test]
fn dtoh_orders_after_compute_write() {
    let Ok(gpu) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    let b = &gpu as &dyn Backend;
    let n = 4096usize;
    let x = b.zeros::<f32>(n).unwrap();
    let y = b.alloc(4 * n).unwrap();
    b.put(&vec![1.0f32; n], &y, 0).unwrap();
    b.sync().unwrap();
    for i in 1..=32u32 {
        b.add(x.addr(), y.addr(), n).unwrap();
        let got = b.get::<f32>(&x, 0, n).unwrap();
        assert!(got.iter().all(|&v| v == i as f32), "immediate dtoh missed compute write at iteration {i}");
    }
}

#[test]
fn dtod_orders_after_compute_write() {
    let Ok(gpu) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    let b = &gpu as &dyn Backend;
    let n = 4096usize;
    let x = b.zeros::<f32>(n).unwrap();
    let y = b.alloc(4 * n).unwrap();
    let z = b.zeros::<f32>(n).unwrap();
    b.put(&vec![1.0f32; n], &y, 0).unwrap();
    b.sync().unwrap();
    for i in 1..=32u32 {
        b.add(x.addr(), y.addr(), n).unwrap();
        b.dtod(&x, 0, &z, 0, 4 * n).unwrap();
        let got = b.get::<f32>(&z, 0, n).unwrap();
        assert!(got.iter().all(|&v| v == i as f32), "immediate dtod missed compute write at iteration {i}: first {}", got[0]);
    }
}

#[test]
fn htod_large_orders_after_compute_write() {
    let Ok(gpu) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    let b = &gpu as &dyn Backend;
    let n = 81920usize;
    let x = b.zeros::<f32>(n).unwrap();
    let y = b.alloc(4 * n).unwrap();
    b.put(&vec![1.0f32; n], &y, 0).unwrap();
    b.sync().unwrap();
    for i in 1..=16u32 {
        b.add(x.addr(), y.addr(), n).unwrap();
        let src = vec![100.0f32 + i as f32; n];
        b.put(&src, &x, 0).unwrap();
        let got = b.get::<f32>(&x, 0, n).unwrap();
        assert!(got.iter().all(|&v| v == 100.0 + i as f32), "large htod missed overwrite at iteration {i}: first {}", got[0]);
    }
}

#[test]
fn memset_orders_after_compute_write() {
    let Ok(gpu) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    let b = &gpu as &dyn Backend;
    let n = 81920usize;
    let x = b.zeros::<f32>(n).unwrap();
    let y = b.alloc(4 * n).unwrap();
    b.put(&vec![1.0f32; n], &y, 0).unwrap();
    b.sync().unwrap();
    for i in 1..=16u32 {
        b.add(x.addr(), y.addr(), n).unwrap();
        let buf = Buf::new(x.addr(), 4 * n, ());
        b.memset(&buf).unwrap();
        let got = b.get::<f32>(&x, 0, n).unwrap();
        assert!(got.iter().all(|&v| v == 0.0), "memset missed overwrite at iteration {i}: first {}", got[0]);
    }
}

/// Dependent compute dispatches inside one batch must be separated by `order_dispatch`; without it
/// they may overlap on a driver that does not serialize a batch. A repeated in-place `x += 1` chain is
/// deterministic and equals the round count only when every increment observes the previous one.
#[test]
fn batch_order_dispatch_orders_dependent_compute() {
    let Ok(gpu) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    let b = &gpu as &dyn Backend;
    let n = 1 << 20;
    let rounds = 8u32;
    let x = b.zeros::<f32>(n).unwrap();
    let y = b.alloc(4 * n).unwrap();
    b.put(&vec![1.0f32; n], &y, 0).unwrap();
    b.sync().unwrap();
    b.batch(&mut || {
        for r in 1..=rounds {
            b.add(x.addr(), y.addr(), n)?;
            if r < rounds { b.order_dispatch()?; }
        }
        Ok(())
    }).unwrap();
    let got = b.get::<f32>(&x, 0, n).unwrap();
    if let Some((idx, v)) = got.iter().enumerate().find(|(_, v)| **v != rounds as f32) {
        let bad = got.iter().filter(|&&v| v != rounds as f32).count();
        panic!(
            "in-batch dependent adds: {bad} of {n} values differ from {rounds}; first bad index {idx} value {v} (missing order_dispatch or barrier)"
        );
    }
}

/// The sparse attention path (`nemo_kv_batch_f16` -> `nemo_select_f16` -> `nemo_attend_f16`): each
/// iteration perturbs the projector inputs, KV suffix, queries and index queries, interleaves compute
/// writes with `dtod`/`memset`/large `htod` transfers (exercising the transfer pre-barriers), and
/// compares the unsynchronized asynchronous result against a separately fully-synced reference on fresh
/// buffers. Covers the small verify batch (`nt=2`, `nemo_attend_fast_f16`) and a full prefill chunk
/// (`nt=512`, `nemo_attend2_f16` when supported, else its fallback). Skips without Vulkan.
#[test]
fn nemo_sparse_attention_dispatch_is_deterministic() {
    let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    let b = &vk as &dyn Backend;
    if !b.nemo_sparse_ok() || !b.nemo_f16_kv() { eprintln!("SKIP: sparse attention needs 512-thread groups and f16 KV"); return; }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 32) as u32
        }
        fn signed(&mut self) -> f32 {
            (self.next() as f32 / u32::MAX as f32 - 0.5) * 0.5
        }
        fn positive(&mut self) -> f32 {
            0.5 + self.next() as f32 / u32::MAX as f32
        }
        fn signed_biased(&mut self) -> f32 {
            (self.next() as f32 / u32::MAX as f32 - 0.5) * 0.8
        }
    }

    fn run_case(b: &dyn Backend, nt: usize, p0: usize, iters: usize, seed: u64) {
        let (nh, hd, id, ih) = (16usize, 256usize, 128usize, 4usize);
        let rows = p0 + nt;
        let q_len = nt * nh * hd;
        let qidx_len = nt * ih * id;
        let kin_len = nt * hd;
        let vin_len = nt * hd;
        let ikin_len = nt * id;
        let w_len = nt * ih;
        let probe_len = 1024usize;
        let qbytes = 4 * q_len;
        // Small nt=2 inputs would take the inline host-copy path. Pad them past 64 KiB so each upload
        // exercises the staged large-htod path while the kernels read only the valid prefix.
        let pad_bytes = |bytes: usize| bytes.max(128 * 1024);
        let qidx_bytes = pad_bytes(4 * qidx_len);
        let kin_bytes = pad_bytes(4 * kin_len);
        let vin_bytes = pad_bytes(4 * vin_len);
        let ikin_bytes = pad_bytes(4 * ikin_len);
        let qidx_pad = qidx_bytes / 4;
        let kin_pad = kin_bytes / 4;
        let vin_pad = vin_bytes / 4;
        let ikin_pad = ikin_bytes / 4;

        let mut rng = Rng(seed);
        let cache_bits = |n: usize, rng: &mut Rng| -> Vec<u16> {
            (0..n).map(|_| half::f16::from_f32(rng.signed()).to_bits()).collect()
        };
        let kc_init = cache_bits(rows * hd, &mut rng);
        let vc_init = cache_bits(rows * hd, &mut rng);
        let ic_init = cache_bits(rows * id, &mut rng);
        let nwv: Vec<f32> = (0..id).map(|i| 1.0 + 0.01 * i as f32).collect();
        let nbv: Vec<f32> = (0..id).map(|i| -0.005 * i as f32).collect();

        // Asynchronous-path buffers, persistent across iterations so a stale read sees the prior iteration.
        let a_kc = b.alloc(2 * rows * hd).unwrap();
        let a_vc = b.alloc(2 * rows * hd).unwrap();
        let a_ic = b.alloc(2 * rows * id).unwrap();
        let a_q = b.zeros::<f32>(q_len).unwrap();
        let a_q_copy = b.zeros::<f32>(q_len).unwrap();
        let a_q_delta = b.alloc(4 * q_len).unwrap();
        let a_qidx = b.zeros::<u8>(qidx_bytes).unwrap();
        let a_qidx_delta = b.alloc(4 * qidx_len).unwrap();
        let a_w = b.alloc(4 * w_len).unwrap();
        let a_kin = b.zeros::<u8>(kin_bytes).unwrap();
        let a_kin_delta = b.alloc(4 * kin_len).unwrap();
        let a_vin = b.zeros::<u8>(vin_bytes).unwrap();
        let a_ikin = b.zeros::<u8>(ikin_bytes).unwrap();
        let a_nw = b.alloc(4 * id).unwrap();
        let a_nb = b.alloc(4 * id).unwrap();
        let a_out = b.zeros::<f32>(q_len).unwrap();
        let a_scores = b.alloc(4 * nt * rows).unwrap();
        let a_ids = b.zeros::<u32>(nt * 2048).unwrap();
        let a_probe = b.zeros::<f32>(probe_len).unwrap();
        let a_ones = b.alloc(4 * q_len.max(probe_len)).unwrap();
        b.put(&vec![1.0f32; q_len.max(probe_len)], &a_ones, 0).unwrap();

        // Separate fully-synced reference buffers (fresh each iteration via put + sync).
        let r_kc = b.alloc(2 * rows * hd).unwrap();
        let r_vc = b.alloc(2 * rows * hd).unwrap();
        let r_ic = b.alloc(2 * rows * id).unwrap();
        let r_q = b.alloc(4 * q_len).unwrap();
        let r_qidx = b.alloc(qidx_bytes).unwrap();
        let r_w = b.alloc(4 * w_len).unwrap();
        let r_kin = b.alloc(kin_bytes).unwrap();
        let r_vin = b.alloc(vin_bytes).unwrap();
        let r_ikin = b.alloc(ikin_bytes).unwrap();
        let r_nw = b.alloc(4 * id).unwrap();
        let r_nb = b.alloc(4 * id).unwrap();
        let r_out = b.zeros::<f32>(q_len).unwrap();
        let r_scores = b.alloc(4 * nt * rows).unwrap();
        let r_ids = b.zeros::<u32>(nt * 2048).unwrap();

        b.put(&kc_init, &a_kc, 0).unwrap();
        b.put(&vc_init, &a_vc, 0).unwrap();
        b.put(&ic_init, &a_ic, 0).unwrap();
        b.put(&kc_init, &r_kc, 0).unwrap();
        b.put(&vc_init, &r_vc, 0).unwrap();
        b.put(&ic_init, &r_ic, 0).unwrap();
        b.put(&nwv, &a_nw, 0).unwrap();
        b.put(&nbv, &a_nb, 0).unwrap();
        b.put(&nwv, &r_nw, 0).unwrap();
        b.put(&nbv, &r_nb, 0).unwrap();
        let kin_delta: Vec<f32> = (0..kin_len).map(|_| rng.signed()).collect();
        let qidx_delta: Vec<f32> = (0..qidx_len).map(|_| rng.signed()).collect();
        b.put(&kin_delta, &a_kin_delta, 0).unwrap();
        b.put(&qidx_delta, &a_qidx_delta, 0).unwrap();
        b.sync().unwrap();

        let select_scale = 1.0 / 512f32.sqrt();
        let attend_scale = 1.0 / 16.0;
        let eps = 1e-5f32;
        let a_out_buf = Buf::new(a_out.addr(), 4 * q_len, ());
        let a_probe_buf = Buf::new(a_probe.addr(), 4 * probe_len, ());

        let mut q_expected = vec![0.0f32; q_len];
        let mut prev_ref_ids: Option<Vec<u32>> = None;
        let mut prev_ref_out: Option<Vec<u32>> = None;
        for it in 0..iters {
            // Perturb every input: new query delta, index queries, weights and KV suffix rows.
            let q_delta: Vec<f32> = (0..q_len).map(|_| rng.signed()).collect();
            for (q, &d) in q_expected.iter_mut().zip(&q_delta) { *q += d; }
            let mut qidx_host: Vec<f32> = (0..qidx_pad).map(|_| rng.signed()).collect();
            for v in &mut qidx_host[..qidx_len] { *v = rng.signed_biased(); } // fresh values, still finite
            let mut kin_host: Vec<f32> = (0..kin_pad).map(|_| rng.signed()).collect();
            for v in &mut kin_host[..kin_len] { *v = rng.signed_biased(); }
            let mut vin_host: Vec<f32> = (0..vin_pad).map(|_| rng.signed()).collect();
            for v in &mut vin_host[..vin_len] { *v = rng.signed_biased(); }
            let mut ikin_host: Vec<f32> = (0..ikin_pad).map(|_| rng.signed()).collect();
            for v in &mut ikin_host[..ikin_len] { *v = rng.signed_biased(); }
            let w_host: Vec<f32> = (0..w_len).map(|_| rng.positive()).collect();

            // Fully-synced reference on fresh uploads.
            b.put(&q_expected, &r_q, 0).unwrap();
            b.put(&qidx_host, &r_qidx, 0).unwrap();
            b.put(&w_host, &r_w, 0).unwrap();
            b.put(&kin_host, &r_kin, 0).unwrap();
            b.put(&vin_host, &r_vin, 0).unwrap();
            b.put(&ikin_host, &r_ikin, 0).unwrap();
            b.sync().unwrap();
            b.nemo_kv_batch_f16(r_kin.addr(), r_vin.addr(), r_ikin.addr(), r_nw.addr(), r_nb.addr(),
                r_kc.addr(), r_vc.addr(), r_ic.addr(), p0, nt, hd, id, eps).unwrap();
            b.sync().unwrap();
            b.nemo_select_f16(r_qidx.addr(), r_w.addr(), r_ic.addr(), r_scores.addr(), r_ids.addr(),
                nt, p0 + nt, select_scale).unwrap();
            b.sync().unwrap();
            b.nemo_attend_f16(r_q.addr(), r_kc.addr(), r_vc.addr(), r_ids.addr(), r_out.addr(),
                p0, nt, nh, attend_scale).unwrap();
            b.sync().unwrap();
            let ref_ids: Vec<u32> = b.get::<u32>(&r_ids, 0, nt * 2048).unwrap();
            let ref_out: Vec<u32> = b.get::<f32>(&r_out, 0, q_len).unwrap().into_iter().map(f32::to_bits).collect();
            assert!(ref_out.iter().all(|&v| f32::from_bits(v).is_finite()), "nt {nt} it {it}: nonfinite reference output");
            for t in 0..nt {
                let n = p0 + t + 1;
                let expect = n.min(2048);
                let row = &ref_ids[t * 2048..(t + 1) * 2048];
                assert!(
                    row[..expect].windows(2).all(|w| w[0] < w[1]) && row[expect - 1] < n as u32,
                    "nt {nt} it {it}: reference ids row {t} not {expect} strictly ascending positions below {n}"
                );
            }
            if let (Some(pi), Some(po)) = (&prev_ref_ids, &prev_ref_out) {
                assert_ne!(&ref_ids, pi, "nt {nt} it {it}: perturbed inputs left selected ids unchanged");
                assert_ne!(&ref_out, po, "nt {nt} it {it}: perturbed inputs left attention output unchanged");
            }
            prev_ref_ids = Some(ref_ids.clone());
            prev_ref_out = Some(ref_out.clone());

            // Asynchronous chain: no sync between compute and transfers. Each transfer overwrites or
            // copies memory a preceding dispatch wrote, and the attention path reads the transferred data.
            b.put(&q_delta, &a_q_delta, 0).unwrap();
            b.add(a_q.addr(), a_q_delta.addr(), q_len).unwrap();
            b.dtod(&a_q, 0, &a_q_copy, 0, qbytes).unwrap();
            b.add(a_qidx.addr(), a_qidx_delta.addr(), qidx_len).unwrap();
            b.put(&qidx_host, &a_qidx, 0).unwrap();
            b.add(a_kin.addr(), a_kin_delta.addr(), kin_len).unwrap();
            b.put(&kin_host, &a_kin, 0).unwrap();
            b.put(&vin_host, &a_vin, 0).unwrap();
            b.put(&ikin_host, &a_ikin, 0).unwrap();
            b.put(&w_host, &a_w, 0).unwrap();
            b.nemo_kv_batch_f16(a_kin.addr(), a_vin.addr(), a_ikin.addr(), a_nw.addr(), a_nb.addr(),
                a_kc.addr(), a_vc.addr(), a_ic.addr(), p0, nt, hd, id, eps).unwrap();
            b.add(a_out.addr(), a_ones.addr(), q_len).unwrap();
            b.memset(&a_out_buf).unwrap();
            b.nemo_select_f16(a_qidx.addr(), a_w.addr(), a_ic.addr(), a_scores.addr(), a_ids.addr(),
                nt, p0 + nt, select_scale).unwrap();
            b.nemo_attend_f16(a_q_copy.addr(), a_kc.addr(), a_vc.addr(), a_ids.addr(), a_out.addr(),
                p0, nt, nh, attend_scale).unwrap();
            b.add(a_probe.addr(), a_ones.addr(), probe_len).unwrap();
            b.memset(&a_probe_buf).unwrap();

            let got_ids: Vec<u32> = b.get::<u32>(&a_ids, 0, nt * 2048).unwrap();
            let got_out: Vec<u32> = b.get::<f32>(&a_out, 0, q_len).unwrap().into_iter().map(f32::to_bits).collect();
            let probe: Vec<f32> = b.get::<f32>(&a_probe, 0, probe_len).unwrap();
            assert!(probe.iter().all(|&v| v == 0.0), "nt {nt} it {it}: memset did not end after its preceding compute write: first {}", probe[0]);
            assert_eq!(got_ids, ref_ids, "nt {nt} it {it}: async selected ids differ from fully-synced reference");
            assert_eq!(got_out, ref_out, "nt {nt} it {it}: async attention output differs from fully-synced reference");
        }
    }

    run_case(b, 2, 3072, 8, 0x9e37_79b9_7f4a_7c15);
    run_case(b, 512, 2560, 4, 0x243f_6a88_85a3_08d3);
}

#[test]
fn nemo_route_rank_matches_w128() {
    let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    let b = &vk as &dyn Backend;
    let (n, k, t) = (512usize, 10usize, 4usize);
    let mut probs = vec![0.0f32; t * n];
    let mut bias = vec![0.0f32; n];
    for i in 0..n {
        bias[i] = ((i as f32 * 0.173).sin()) * 0.05;
    }
    for tok in 0..t {
        for i in 0..n {
            // Include deliberate exact ties and negative/positive logits.
            probs[tok * n + i] = if i % 64 == 5 || i % 64 == 19 { 0.5 } else { (((tok * 997 + i * 31) as f32) * 0.071).cos() * 3.0 };
        }
    }
    let p_buf = b.alloc(probs.len() * 4).unwrap();
    let bias_buf = b.alloc(bias.len() * 4).unwrap();
    let ids_a = b.alloc(t * k * 4).unwrap();
    let wts_a = b.alloc(t * k * 4).unwrap();
    let inv_a = b.alloc(t * k * 4).unwrap();
    let ids_b = b.alloc(t * k * 4).unwrap();
    let wts_b = b.alloc(t * k * 4).unwrap();
    let inv_b = b.alloc(t * k * 4).unwrap();
    b.put(&probs, &p_buf, 0).unwrap();
    b.put(&bias, &bias_buf, 0).unwrap();
    let scale = 2.5f32;
    let norm = 1u32;
    vk.run("nemo_route_w128", &[], [t, 1, 1], &[&p_buf.addr(), &bias_buf.addr(), &ids_a.addr(), &wts_a.addr(), &inv_a.addr(), &(n as u32), &(k as u32), &norm, &scale]).unwrap();
    vk.run("nemo_route_rank", &[], [t, 1, 1], &[&p_buf.addr(), &bias_buf.addr(), &ids_b.addr(), &wts_b.addr(), &inv_b.addr(), &(n as u32), &(k as u32), &norm, &scale]).unwrap();
    let ia: Vec<i32> = b.get(&ids_a, 0, t * k).unwrap();
    let ib: Vec<i32> = b.get(&ids_b, 0, t * k).unwrap();
    let wa: Vec<f32> = b.get(&wts_a, 0, t * k).unwrap();
    let wb: Vec<f32> = b.get(&wts_b, 0, t * k).unwrap();
    let va: Vec<i32> = b.get(&inv_a, 0, t * k).unwrap();
    let vb: Vec<i32> = b.get(&inv_b, 0, t * k).unwrap();
    assert_eq!(ia, ib, "route ids mismatch");
    assert_eq!(va, vb, "route inv mismatch");
    for (i, (a, c)) in wa.iter().zip(wb.iter()).enumerate() {
        assert_eq!(a.to_bits(), c.to_bits(), "route weight mismatch at {i}: {a} vs {c}");
    }
}

#[test]
fn nemo_attend_split_f16_matches_fast() {
    let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    let b = &vk as &dyn Backend;
    if !b.nemo_sparse_ok() || !b.nemo_f16_kv() { eprintln!("SKIP: sparse f16 unavailable"); return; }
    let (nh, hd) = (16usize, 256usize);
    for (nt, p0) in [(1usize, 2048usize), (4usize, 3000usize), (2usize, 500usize)] {
        let rows = p0 + nt;
        let mut s = 0x1234_5678_9abc_def0u64 ^ ((nt as u64) << 16) ^ (p0 as u64);
        let mut rnd = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.5
        };
        let q: Vec<f32> = (0..nt * nh * hd).map(|_| rnd()).collect();
        let kc: Vec<u16> = (0..rows * hd).map(|_| half::f16::from_f32(rnd()).to_bits()).collect();
        let vc: Vec<u16> = (0..rows * hd).map(|_| half::f16::from_f32(rnd()).to_bits()).collect();
        let mut ids = vec![0u32; nt * 2048];
        for t in 0..nt {
            let n = (p0 + t + 1).min(2048);
            for j in 0..n { ids[t * 2048 + j] = ((j * 7 + t * 3) % (p0 + t + 1)) as u32; }
        }
        let qb = b.alloc(q.len() * 4).unwrap();
        let kb = b.alloc(kc.len() * 2).unwrap();
        let vb = b.alloc(vc.len() * 2).unwrap();
        let ib = b.alloc(ids.len() * 4).unwrap();
        let o_ref = b.alloc(q.len() * 4).unwrap();
        let o_got = b.alloc(q.len() * 4).unwrap();
        b.put(&q, &qb, 0).unwrap();
        b.put(&kc, &kb, 0).unwrap();
        b.put(&vc, &vb, 0).unwrap();
        b.put(&ids, &ib, 0).unwrap();
        let scale = 1.0 / (hd as f32).sqrt();
        vk.run("nemo_attend_fast_f16", &[], [nh, nt, 1], &[&qb.addr(), &kb.addr(), &vb.addr(), &ib.addr(), &o_ref.addr(), &(p0 as u32), &(nh as u32), &scale]).unwrap();
        b.nemo_attend_f16(qb.addr(), kb.addr(), vb.addr(), ib.addr(), o_got.addr(), p0, nt, nh, scale).unwrap();
        let r: Vec<f32> = b.get(&o_ref, 0, q.len()).unwrap();
        let g: Vec<f32> = b.get(&o_got, 0, q.len()).unwrap();
        let max_diff = r.iter().zip(g.iter()).map(|(a, c)| (a - c).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "nt={nt} p0={p0}: max_diff={max_diff}");
    }
}

#[test]
fn nemo_head_screen_q5k_matches_exact() {
    let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    let b = &vk as &dyn Backend;
    let (rows, cols, nt) = (2048usize, 3072usize, 4usize);
    let nb = cols / 256;
    let row_bytes = nb * 176;
    let mut s = 0x5eed_cafe_babe_1234u64;
    let mut next_u32 = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 32) as u32
    };
    let mut raw = vec![0u8; rows * row_bytes];
    for r in 0..rows {
        for blk in 0..nb {
            let off = r * row_bytes + blk * 176;
            let d = half::f16::from_f32(0.005 + (next_u32() as f32 / u32::MAX as f32) * 0.015).to_bits();
            let dmin = half::f16::from_f32(0.002 + (next_u32() as f32 / u32::MAX as f32) * 0.008).to_bits();
            raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
            raw[off + 2..off + 4].copy_from_slice(&dmin.to_le_bytes());
            for j in 4..176 { raw[off + j] = (next_u32() & 0xFF) as u8; }
        }
    }
    let x: Vec<f32> = (0..nt * cols).map(|_| (next_u32() as f32 / u32::MAX as f32 - 0.5) * 2.0).collect();

    // CPU exact Q5_K reference argmax.
    let mut cpu_best = Vec::with_capacity(nt);
    for t in 0..nt {
        let xt = &x[t * cols..(t + 1) * cols];
        let mut bv = f32::NEG_INFINITY;
        let mut bi = 0usize;
        let mut row_f = vec![0f32; cols];
        for r in 0..rows {
            crate::quant::dequant_row(GgmlType::Q5K, &raw[r * row_bytes..(r + 1) * row_bytes], &mut row_f);
            let dot: f32 = row_f.iter().zip(xt).map(|(a, c)| a * c).sum();
            if dot > bv { bv = dot; bi = r; }
        }
        cpu_best.push((bi, bv));
    }

    let wb = b.alloc(raw.len()).unwrap();
    let xb = b.alloc(x.len() * 4).unwrap();
    let prefix = b.alloc(rows * 64 * 4).unwrap();
    let rest = b.alloc(rows * 128 * 4).unwrap();
    let pscales = b.alloc(rows * 4).unwrap();
    let scales = b.alloc(rows * 2 * 4).unwrap();
    let peaks = b.alloc(6 * 4).unwrap();
    let scratch = b.alloc((4 * 512 + 32) * 4).unwrap();
    let bounds = b.alloc(nt * rows * 4).unwrap();
    let nblocks = rows.div_ceil(256);
    let best = b.alloc(nt * nblocks * 2 * 4).unwrap();
    let tile_pairs = b.alloc(nt * nblocks * 2 * 4).unwrap();
    let out_pairs = b.alloc(nt * 2 * 4).unwrap();

    b.put(&raw, &wb, 0).unwrap();
    b.put(&x, &xb, 0).unwrap();
    b.memset(&peaks).unwrap();
    vk.run("nemo_head_screen_build", &[], [rows, 1, 1],
        &[&wb.addr(), &prefix.addr(), &rest.addr(), &pscales.addr(), &scales.addr(), &peaks.addr(), &(rows as u32), &(cols as u32)]).unwrap();
    let pk: Vec<u32> = b.get(&peaks, 0, 6).unwrap();
    let slack: Vec<f32> = pk.into_iter().map(f32::from_bits).collect();
    assert!(slack.iter().all(|v| v.is_finite()), "invalid screen slack: {slack:?}");

    vk.run("nemo_head_screen_prep", &[], [nt, 1, 1],
        &[&xb.addr(), &scratch.addr(), &(cols as u32), &(nt as u32), &slack[0], &slack[1], &slack[2], &slack[3], &slack[4], &slack[5]]).unwrap();
    vk.run("nemo_head_screen_s1", &[], [nblocks, 1, 1],
        &[&prefix.addr(), &pscales.addr(), &scratch.addr(), &bounds.addr(), &best.addr(), &(rows as u32), &(nt as u32), &(nblocks as u32)]).unwrap();
    let shards = nblocks.div_ceil(4);
    vk.run("nemo_head_screen_peak", &[], [shards.div_ceil(8), nt, 1],
        &[&wb.addr(), &xb.addr(), &best.addr(), &scratch.addr(), &(rows as u32), &(cols as u32), &(nblocks as u32)]).unwrap();
    vk.run("nemo_head_screen_refine", &[], [nblocks, nt, 1],
        &[&wb.addr(), &xb.addr(), &prefix.addr(), &rest.addr(), &pscales.addr(), &scales.addr(), &bounds.addr(), &scratch.addr(), &tile_pairs.addr(), &(rows as u32), &(cols as u32), &(nblocks as u32)]).unwrap();
    vk.run("argmax_tiles", &[], [nt, 1, 1],
        &[&tile_pairs.addr(), &out_pairs.addr(), &(nblocks as u32), &(rows as u32)]).unwrap();

    let got: Vec<i32> = b.get(&out_pairs, 0, nt * 2).unwrap();
    for t in 0..nt {
        let gv = f32::from_bits(got[2 * t] as u32);
        let gi = got[2 * t + 1] as usize;
        let (ci, cv) = cpu_best[t];
        assert_eq!(gi, ci, "token {t}: screen argmax {gi} ({gv}) != cpu {ci} ({cv})");
        assert!((gv - cv).abs() < 1e-3, "token {t}: logit diff {} ({gv} vs {cv})", (gv - cv).abs());
    }
}

#[test]
#[ignore]
fn bench_phase1_phase2_kernels() {
    let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    let b = &vk as &dyn Backend;
    if !b.nemo_sparse_ok() || !b.nemo_f16_kv() { return; }
    let (nh, hd, p0) = (16usize, 256usize, 4096usize);
    let rows = p0 + 4;
    let q = b.alloc(4 * nh * hd * 4).unwrap();
    let kc = b.alloc(rows * hd * 2).unwrap();
    let vc = b.alloc(rows * hd * 2).unwrap();
    let ids = b.alloc(4 * 2048 * 4).unwrap();
    let out = b.alloc(4 * nh * hd * 4).unwrap();
    let id_vec: Vec<u32> = (0..4 * 2048).map(|i| ((i * 13) % p0) as u32).collect();
    b.put(&id_vec, &ids, 0).unwrap();
    let scale = 1.0 / (hd as f32).sqrt();
    let part = b.alloc(4 * 32 * nh * 260 * 4).unwrap();

    for nt in [1usize, 2, 4] {
        // Warmup
        vk.run("nemo_attend_fast_f16", &[], [nh, nt, 1], &[&q.addr(), &kc.addr(), &vc.addr(), &ids.addr(), &out.addr(), &(p0 as u32), &(nh as u32), &scale]).unwrap();
        b.sync().unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..50 {
            vk.run("nemo_attend_fast_f16", &[], [nh, nt, 1], &[&q.addr(), &kc.addr(), &vc.addr(), &ids.addr(), &out.addr(), &(p0 as u32), &(nh as u32), &scale]).unwrap();
        }
        b.sync().unwrap();
        let fast_us = t0.elapsed().as_secs_f64() * 1e6 / 50.0;

        vk.run("nemo_attend_split_f16", &[], [32, nt, 1], &[&q.addr(), &kc.addr(), &vc.addr(), &ids.addr(), &part.addr(), &(p0 as u32), &(nh as u32), &32u32, &scale]).unwrap();
        vk.run("nemo_attend_combine", &[], [nh, nt, 1], &[&part.addr(), &out.addr(), &(nh as u32), &32u32]).unwrap();
        b.sync().unwrap();
        let t1 = std::time::Instant::now();
        for _ in 0..50 {
            vk.run("nemo_attend_split_f16", &[], [32, nt, 1], &[&q.addr(), &kc.addr(), &vc.addr(), &ids.addr(), &part.addr(), &(p0 as u32), &(nh as u32), &32u32, &scale]).unwrap();
            vk.run("nemo_attend_combine", &[], [nh, nt, 1], &[&part.addr(), &out.addr(), &(nh as u32), &32u32]).unwrap();
        }
        b.sync().unwrap();
        let split_us = t1.elapsed().as_secs_f64() * 1e6 / 50.0;
        eprintln!("attn nt={nt}: fast={fast_us:.1}us split={split_us:.1}us ({:.2}x)", fast_us / split_us);
    }

    // Router benchmark
    let (n, k) = (512usize, 10usize);
    let pb = b.alloc(4 * n * 4).unwrap();
    let bb = b.alloc(n * 4).unwrap();
    let ri = b.alloc(4 * k * 4).unwrap();
    let rw = b.alloc(4 * k * 4).unwrap();
    let rv = b.alloc(4 * k * 4).unwrap();
    for t in [1usize, 4] {
        vk.run("nemo_route_w128", &[], [t, 1, 1], &[&pb.addr(), &bb.addr(), &ri.addr(), &rw.addr(), &rv.addr(), &(n as u32), &(k as u32), &1u32, &2.5f32]).unwrap();
        b.sync().unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..200 {
            vk.run("nemo_route_w128", &[], [t, 1, 1], &[&pb.addr(), &bb.addr(), &ri.addr(), &rw.addr(), &rv.addr(), &(n as u32), &(k as u32), &1u32, &2.5f32]).unwrap();
        }
        b.sync().unwrap();
        let old_us = t0.elapsed().as_secs_f64() * 1e6 / 200.0;

        vk.run("nemo_route_rank", &[], [t, 1, 1], &[&pb.addr(), &bb.addr(), &ri.addr(), &rw.addr(), &rv.addr(), &(n as u32), &(k as u32), &1u32, &2.5f32]).unwrap();
        b.sync().unwrap();
        let t1 = std::time::Instant::now();
        for _ in 0..200 {
            vk.run("nemo_route_rank", &[], [t, 1, 1], &[&pb.addr(), &bb.addr(), &ri.addr(), &rw.addr(), &rv.addr(), &(n as u32), &(k as u32), &1u32, &2.5f32]).unwrap();
        }
        b.sync().unwrap();
        let new_us = t1.elapsed().as_secs_f64() * 1e6 / 200.0;
        eprintln!("route t={t}: w128={old_us:.1}us rank={new_us:.1}us ({:.2}x)", old_us / new_us);
    }
}

#[test]
fn nemo_minp_pack_matches_cpu_and_detects_overflow() {
    let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    let b = &vk as &dyn Backend;
    let (n, rows, cap) = (1024usize, 2usize, 32usize);
    let mut x = vec![-10.0f32; rows * n];
    // Row 0: sparse exact survivors across multiple 256-blocks in ascending order.
    let picks0 = [(5usize, 1.5f32), (257, 0.2), (511, 2.0), (900, 0.5)];
    for &(i, v) in &picks0 { x[i] = v; }
    // Row 1: 6 survivors inside a single 256-block (> bcap=4 -> must fall back cleanly to Ok(None) or atomic path).
    for i in 10..16 { x[n + i] = 1.0 + i as f32 * 0.1; }
    // Case 1: no overflow -> lock-free pack preserves exact ascending order across blocks.
    let xb0 = b.alloc(n * 4).unwrap();
    b.put(&x[..n], &xb0, 0).unwrap();
    let got0 = b.nemo_minp_filter(xb0.addr(), n, 1, &[0.0], cap).unwrap().unwrap();
    assert_eq!(got0[0], picks0.iter().map(|&(i, v)| (i as u32, v)).collect::<Vec<_>>());
    // Case 2: row 1 overflows bcap=4 -> seamless fallback still returns all exact survivors.
    let xb = b.alloc(x.len() * 4).unwrap();
    b.put(&x, &xb, 0).unwrap();
    let got = b.nemo_minp_filter(xb.addr(), n, rows, &[0.0, 0.0], cap).unwrap().unwrap();
    assert_eq!(got.len(), 2);
    let mut r0 = got[0].clone();
    r0.sort_by_key(|&(id, _)| id);
    assert_eq!(r0, picks0.iter().map(|&(i, v)| (i as u32, v)).collect::<Vec<_>>());
    assert_eq!(got[1].len(), 6);
}

#[test]
fn mxfp4_e2_pack_gpu_round_trip() {
    let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    let b = &vk as &dyn Backend;
    let (rows, nex) = (4usize, 2usize);
    let mut e_in = vec![0u8; nex * rows * 24];
    for ex in 0..nex {
        for r in 0..rows {
            let base = 110u8 + (ex * 5 + r * 2) as u8;
            for i in 0..24 {
                e_in[(ex * rows + r) * 24 + i] = base + (i % 4) as u8;
            }
        }
    }
    let eb = b.alloc(e_in.len()).unwrap();
    let e2b = b.alloc(nex * rows * 8).unwrap();
    let flag = b.alloc(4).unwrap();
    b.put(&e_in, &eb, 0).unwrap();
    b.memset(&flag).unwrap();
    vk.run("mxfp4_e2_pack", &[], [rows.div_ceil(256), nex, 1], &[&eb.addr(), &e2b.addr(), &flag.addr(), &(rows as u32)]).unwrap();
    let f: Vec<u32> = b.get(&flag, 0, 1).unwrap();
    assert_eq!(f[0], 0);
    let words: Vec<u32> = b.get(&e2b, 0, nex * rows * 2).unwrap();
    for ex in 0..nex {
        for r in 0..rows {
            let idx = ex * rows + r;
            let got = crate::nemochonk::mxfp4_e2::unpack_row_24([words[idx * 2], words[idx * 2 + 1]]);
            assert_eq!(&got[..], &e_in[idx * 24..(idx + 1) * 24]);
        }
    }
    // Inject one outlier (span = 4) and confirm fail_flag trips.
    e_in[13] = e_in[12].saturating_add(4);
    b.put(&e_in, &eb, 0).unwrap();
    b.memset(&flag).unwrap();
    vk.run("mxfp4_e2_pack", &[], [rows.div_ceil(256), nex, 1], &[&eb.addr(), &e2b.addr(), &flag.addr(), &(rows as u32)]).unwrap();
    let f2: Vec<u32> = b.get(&flag, 0, 1).unwrap();
    assert_eq!(f2[0], 1);
}

#[test]
fn nemo_index_filter_f16_matches_exact() {
    let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    if !vk.nemo_sparse_ok() { eprintln!("SKIP: sparse attn unsupported"); return; }
    let b = &vk as &dyn Backend;
    let (nt, nk, d, h) = (1usize, 4096usize, 128usize, 4usize);
    let mut state = 0xfeed_face_cafe_beefu64;
    let mut next_f = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    };
    let q: Vec<f32> = (0..nt * h * d).map(|_| next_f() * 0.2).collect();
    let w: Vec<f32> = (0..nt * h).map(|_| next_f().abs() + 0.1).collect();
    let k_u16: Vec<u16> = (0..nk * d).map(|j| {
        let row = j / d;
        // Make recent 1920 + sink 128 rows distinctly higher magnitude so survivors stay tiny.
        let amp = if row < 128 || row >= nk - 1920 { 1.0 } else { 0.05 };
        half::f16::from_f32(next_f() * amp).to_bits()
    }).collect();
    let qb = b.alloc(q.len() * 4).unwrap();
    let wb = b.alloc(w.len() * 4).unwrap();
    let kb = b.alloc(k_u16.len() * 2).unwrap();
    let sc = b.alloc(nt * nk * 4).unwrap();
    let ids_ref = b.alloc(nt * 2048 * 4).unwrap();
    let ids_flt = b.alloc(nt * 2048 * 4).unwrap();
    b.put(&q, &qb, 0).unwrap();
    b.put(&w, &wb, 0).unwrap();
    b.put(&k_u16, &kb, 0).unwrap();
    let scale = 1.0f32 / (d as f32).sqrt();
    // Exact reference via nemo_scores_f16 + nemo_select_wide.
    vk.run("nemo_scores_f16", &[], [nk.div_ceil(8), nt, 1], &[&qb.addr(), &wb.addr(), &kb.addr(), &sc.addr(), &(nt as u32), &(nk as u32), &scale]).unwrap();
    vk.run("nemo_select_wide", &[], [nt, 1, 1], &[&sc.addr(), &ids_ref.addr(), &(nt as u32), &(nk as u32)]).unwrap();
    // Filtered path with generous cap (must succeed and match exact top-2048 set).
    let ok = vk.nemo_select_f16_filtered(qb.addr(), wb.addr(), kb.addr(), ids_flt.addr(), nt, nk, 4096, scale).unwrap();
    assert!(ok, "filtered path should not overflow with cap=4096");
    let mut r: Vec<u32> = b.get(&ids_ref, 0, 2048).unwrap();
    let mut f: Vec<u32> = b.get(&ids_flt, 0, 2048).unwrap();
    r.sort_unstable();
    f.sort_unstable();
    assert_eq!(r, f, "filtered top-2048 IDs must match exact dense selection");
    // Tiny cap must trip overflow cleanly and return Ok(false) for host fallback.
    let ov = vk.nemo_select_f16_filtered(qb.addr(), wb.addr(), kb.addr(), ids_flt.addr(), nt, nk, 64, scale).unwrap();
    assert!(!ov, "tiny cap=64 must signal overflow");
}

#[test]
#[ignore = "GPU microbenchmark: run with --ignored --nocapture"]
fn bench_nemo_index_filter_f16_long_ctx() {
    let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    if !vk.nemo_sparse_ok() { eprintln!("SKIP: sparse attn unsupported"); return; }
    let b = &vk as &dyn Backend;
    let (nt, d, h) = (1usize, 128usize, 4usize);
    let scale = 1.0f32 / (d as f32).sqrt();
    let mut state = 0x1234_9876_55aa_00ffu64;
    let mut next_f = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    };
    let q: Vec<f32> = (0..nt * h * d).map(|_| next_f() * 0.2).collect();
    let w: Vec<f32> = (0..nt * h).map(|_| next_f().abs() + 0.1).collect();
    let qb = b.alloc(q.len() * 4).unwrap();
    let wb = b.alloc(w.len() * 4).unwrap();
    b.put(&q, &qb, 0).unwrap();
    b.put(&w, &wb, 0).unwrap();
    let ids = b.alloc(nt * 2048 * 4).unwrap();
    let iters = 20usize;
    for nk in [65_536usize, 131_072, 180_000] {
        let k_u16: Vec<u16> = (0..nk * d).map(|j| {
            let row = j / d;
            // Realistic sparsity: recent/sink keys score slightly above distant background.
            let amp = if row < 128 || row >= nk - 1920 { 1.0 } else { 0.1 };
            half::f16::from_f32(next_f() * amp).to_bits()
        }).collect();
        let kb = b.alloc(k_u16.len() * 2).unwrap();
        let sc = b.alloc(nt * nk * 4).unwrap();
        b.put(&k_u16, &kb, 0).unwrap();
        // Warmup dense & filtered.
        vk.run("nemo_scores_tile_q24_f16", &[], [nk.div_ceil(32), nt.div_ceil(24), 1], &[&qb.addr(), &wb.addr(), &kb.addr(), &sc.addr(), &(nt as u32), &(nk as u32), &scale]).unwrap();
        vk.run("nemo_select_wide", &[], [nt, 1, 1], &[&sc.addr(), &ids.addr(), &(nt as u32), &(nk as u32)]).unwrap();
        let _ = vk.nemo_select_f16_filtered(qb.addr(), wb.addr(), kb.addr(), ids.addr(), nt, nk, 16_384, scale).unwrap();
        b.sync().unwrap();

        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            vk.run("nemo_scores_tile_q24_f16", &[], [nk.div_ceil(32), nt.div_ceil(24), 1], &[&qb.addr(), &wb.addr(), &kb.addr(), &sc.addr(), &(nt as u32), &(nk as u32), &scale]).unwrap();
            vk.run("nemo_select_wide", &[], [nt, 1, 1], &[&sc.addr(), &ids.addr(), &(nt as u32), &(nk as u32)]).unwrap();
        }
        b.sync().unwrap();
        let dense_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t1 = std::time::Instant::now();
        let mut ok_all = true;
        for _ in 0..iters {
            ok_all &= vk.nemo_select_f16_filtered(qb.addr(), wb.addr(), kb.addr(), ids.addr(), nt, nk, 16_384, scale).unwrap();
        }
        b.sync().unwrap();
        let flt_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
        eprintln!("INDEX_BENCH nk={nk:6}: dense={dense_us:7.1}us filtered={flt_us:7.1}us speedup={:.2}x (ok={ok_all})", dense_us / flt_us);
    }
}

#[test]
fn mxfp4_e2_kernels_match_unpacked_soa() {
    let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    if !vk.supports_mxfp4_e2() { eprintln!("SKIP: mxfp4_e2 disabled/unsupported"); return; }
    let b = &vk as &dyn Backend;
    let (rows, cols, n_mats) = (256usize, 768usize, 4usize);
    let nb = cols / 32;
    let src_stride = rows * nb * 17;
    let dst_stride = crate::nemochonk::mxfp4_e2::e2_stride(rows);
    let mut raw = vec![0u8; n_mats * src_stride];
    let mut state = 0x1234_5678_9abc_def0u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 32) as u32
    };
    for m in 0..n_mats {
        for r in 0..rows {
            let base_e = 115u8 + ((m * 3 + r) % 10) as u8;
            for blk in 0..nb {
                let off = m * src_stride + (r * nb + blk) * 17;
                raw[off] = base_e + (next() & 3) as u8;
                for j in 0..16 {
                    raw[off + 1 + j] = (next() & 0xff) as u8;
                }
            }
        }
    }
    let src = b.alloc(raw.len()).unwrap();
    let soa_buf = b.alloc(raw.len()).unwrap();
    let e2_buf = b.alloc(n_mats * dst_stride).unwrap();
    b.put(&raw, &src, 0).unwrap();
    b.repack_soa(GgmlType::MXFP4, rows, cols, n_mats, src_stride, src.addr(), soa_buf.addr()).unwrap();
    assert!(b.repack_soa_mxfp4_e2(rows, n_mats, src_stride, dst_stride, src.addr(), e2_buf.addr()).unwrap());

    // Verify outlier detection rejects span > 3.
    let mut bad = raw.clone();
    bad[0] = bad[17].saturating_add(4);
    b.put(&bad, &src, 0).unwrap();
    assert!(!b.repack_soa_mxfp4_e2(rows, n_mats, src_stride, dst_stride, src.addr(), e2_buf.addr()).unwrap());
    // Re-pack valid data.
    b.put(&raw, &src, 0).unwrap();
    assert!(b.repack_soa_mxfp4_e2(rows, n_mats, src_stride, dst_stride, src.addr(), e2_buf.addr()).unwrap());

    // Input activations for 4 tokens.
    let nt = 4usize;
    let x_host: Vec<f32> = (0..nt * cols).map(|i| ((i as f32 * 0.037).sin()) * 0.5).collect();
    let xb = b.alloc(x_host.len() * 4).unwrap();
    b.put(&x_host, &xb, 0).unwrap();

    // 1. moe_gemv_unique_relu_soa (moe_gemv_f_mxfp4_h_soa vs _e2)
    let ids_host = [0i32, 1, 2, 3];
    let idsb = b.alloc(ids_host.len() * 4).unwrap();
    b.put(&ids_host, &idsb, 0).unwrap();
    let y_ref = b.alloc(4 * rows * 4).unwrap();
    let y_e2 = b.alloc(4 * rows * 4).unwrap();
    b.moe_gemv_unique_relu_soa(GgmlType::MXFP4, rows, cols, soa_buf.addr(), src_stride, idsb.addr(), 4, xb.addr(), cols, 1, y_ref.addr(), 0.0, true).unwrap();
    b.moe_gemv_unique_relu_soa(GgmlType::MXFP4, rows, cols, e2_buf.addr(), dst_stride, idsb.addr(), 4, xb.addr(), cols, 1, y_e2.addr(), 0.0, true).unwrap();
    let vr: Vec<f32> = b.get(&y_ref, 0, 4 * rows).unwrap();
    let ve: Vec<f32> = b.get(&y_e2, 0, 4 * rows).unwrap();
    assert_eq!(vr.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), ve.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "moe_gemv_unique_relu_soa mismatch");

    // 2. gemm tile lists (TILES1, TILES2, TILES4, TILES8, TILES16)
    let xrow_host = [0i32, 1, 2, 3];
    let xrowb = b.alloc(xrow_host.len() * 4).unwrap();
    b.put(&xrow_host, &xrowb, 0).unwrap();
    let tb_ref = b.alloc(16).unwrap();
    let tb_e2 = b.alloc(16).unwrap();
    for (flag, cnt) in [(TILES1, 1u64), (TILES2, 2), (TILES4, 4), (TILES8, 4), (TILES16, 4)] {
        let t_ref = [soa_buf.addr() + src_stride as u64, cnt << 32];
        let t_e2 = [e2_buf.addr() + dst_stride as u64, cnt << 32];
        b.put(&t_ref, &tb_ref, 0).unwrap();
        b.put(&t_e2, &tb_e2, 0).unwrap();
        let out_ref = b.alloc(cnt as usize * rows * 4).unwrap();
        let out_e2 = b.alloc(cnt as usize * rows * 4).unwrap();
        b.gemm(GgmlType::MXFP4, rows, cols, tb_ref.addr(), 1, xb.addr(), cols, nt, xrowb.addr(), out_ref.addr(), rows, flag | SOA_W).unwrap();
        b.gemm(GgmlType::MXFP4, rows, cols, tb_e2.addr(), 1, xb.addr(), cols, nt, xrowb.addr(), out_e2.addr(), rows, flag | SOA_W | MXFP4_E2_W).unwrap();
        let gr: Vec<f32> = b.get(&out_ref, 0, cnt as usize * rows).unwrap();
        let ge: Vec<f32> = b.get(&out_e2, 0, cnt as usize * rows).unwrap();
        assert_eq!(gr.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), ge.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "gemm flag {flag:#x} mismatch");
    }

    // 3. nemo_sched_gemv (buckets 0, 1, 2: m=1, m=2, m=4)
    let sched_ids = [0i32, 1, 2, 0, 2, 3, 2, 1];
    let sib = b.alloc(sched_ids.len() * 4).unwrap();
    b.put(&sched_ids, &sib, 0).unwrap();
    let desc = b.alloc(4 * 256).unwrap();
    b.nemo_sched_build(sib.addr(), desc.addr(), 8, 2, n_mats).unwrap();
    let sy_ref = b.alloc(8 * rows * 4).unwrap();
    let sy_e2 = b.alloc(8 * rows * 4).unwrap();
    b.nemo_sched_gemv(GgmlType::MXFP4, rows, cols, soa_buf.addr(), src_stride, desc.addr(), 8, xb.addr(), cols, 2, sy_ref.addr(), 0.0, true).unwrap();
    b.nemo_sched_gemv(GgmlType::MXFP4, rows, cols, e2_buf.addr(), dst_stride, desc.addr(), 8, xb.addr(), cols, 2, sy_e2.addr(), 0.0, true).unwrap();
    let sr: Vec<f32> = b.get(&sy_ref, 0, 8 * rows).unwrap();
    let se: Vec<f32> = b.get(&sy_e2, 0, 8 * rows).unwrap();
    assert_eq!(sr.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), se.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "nemo_sched_gemv mismatch");

    // 4. Test EXACT model shape (rows=4096, cols=768, n_mats=2) including nemo_pair128_e2,
    //    gemm_f_a8s (XM=32), gemm_f_a8 (XM=64), and e=0/240 boundary exponents!
    let (r4, c4, nm4) = (4096usize, 768usize, 2usize);
    let ss4 = r4 * nb * 17;
    let ds4 = crate::nemochonk::mxfp4_e2::e2_stride(r4);
    let mut raw4 = vec![0u8; nm4 * ss4];
    for m in 0..nm4 {
        for r in 0..r4 {
            let base_e = match r {
                0 => 0u8,
                1 => 237u8,
                _ => 110u8 + ((m * 7 + r) % 20) as u8,
            };
            for blk in 0..nb {
                let off = m * ss4 + (r * nb + blk) * 17;
                raw4[off] = base_e + (next() & 3) as u8;
                for j in 0..16 { raw4[off + 1 + j] = (next() & 0xff) as u8; }
            }
        }
    }
    let s4 = b.alloc(raw4.len()).unwrap();
    let soa4 = b.alloc(raw4.len()).unwrap();
    let e2_4 = b.alloc(nm4 * ds4).unwrap();
    b.put(&raw4, &s4, 0).unwrap();
    b.repack_soa(GgmlType::MXFP4, r4, c4, nm4, ss4, s4.addr(), soa4.addr()).unwrap();
    assert!(b.repack_soa_mxfp4_e2(r4, nm4, ss4, ds4, s4.addr(), e2_4.addr()).unwrap());

    // 4a. Verify e2_4 bytes EXACTLY match CPU unpack -> SoA!
    let soa4_host: Vec<u8> = b.get(&soa4, 0, raw4.len()).unwrap();
    let e2_4_host: Vec<u8> = b.get(&e2_4, 0, nm4 * ds4).unwrap();
    for m in 0..nm4 {
        let qlen = r4 * nb * 16;
        assert_eq!(&soa4_host[m * ss4..m * ss4 + qlen], &e2_4_host[m * ds4..m * ds4 + qlen], "q bytes mismatch mat {m}");
        for r in 0..r4 {
            let e_off = m * ds4 + qlen + r * 8;
            let w0 = u32::from_le_bytes(e2_4_host[e_off..e_off + 4].try_into().unwrap());
            let w1 = u32::from_le_bytes(e2_4_host[e_off + 4..e_off + 8].try_into().unwrap());
            let got = crate::nemochonk::mxfp4_e2::unpack_row_24([w0, w1]);
            let ref_off = m * ss4 + qlen + r * nb;
            assert_eq!(&got[..], &soa4_host[ref_off..ref_off + nb], "exp mismatch mat {m} row {r}");
        }
    }

    // 4b. nemo_pair128 vs nemo_pair128_e2 (20 slots, xg=10, shared experts across tokens)
    let p_ids: [i32; 20] = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0];
    let pidsb = b.alloc(20 * 4).unwrap();
    b.put(&p_ids, &pidsb, 0).unwrap();
    let py_ref = b.alloc(20 * r4 * 4).unwrap();
    let py_e2 = b.alloc(20 * r4 * 4).unwrap();
    assert!(b.nemo_pair10(r4, c4, soa4.addr(), ss4, pidsb.addr(), xb.addr(), 10, py_ref.addr(), 0.0).unwrap());
    assert!(b.nemo_pair10(r4, c4, e2_4.addr(), ds4, pidsb.addr(), xb.addr(), 10, py_e2.addr(), 0.0).unwrap());
    let pr: Vec<f32> = b.get(&py_ref, 0, 20 * r4).unwrap();
    let pe: Vec<f32> = b.get(&py_e2, 0, 20 * r4).unwrap();
    assert_eq!(pr.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), pe.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "nemo_pair128 mismatch");

    // 4c. Direct kernel checks: moe_gemv_f_mxfp4_soa_e2, moe_gemv_u2_mxfp4_soa_e2, gemm_f_a8s (XM=32), gemm_f_a8 (XM=64)
    let x64: Vec<f32> = (0..64 * c4).map(|i| ((i as f32 * 0.019).cos()) * 0.25).collect();
    let x64b = b.alloc(x64.len() * 4).unwrap();
    b.put(&x64, &x64b, 0).unwrap();
    let xr64: Vec<i32> = (0..64).collect();
    let xr64b = b.alloc(xr64.len() * 4).unwrap();
    b.put(&xr64, &xr64b, 0).unwrap();
    for (flag, cnt) in [(TILES32, 32u64), (TILES64, 64u64)] {
        let t_ref = [soa4.addr() + ss4 as u64, cnt << 32];
        let t_e2 = [e2_4.addr() + ds4 as u64, cnt << 32];
        b.put(&t_ref, &tb_ref, 0).unwrap();
        b.put(&t_e2, &tb_e2, 0).unwrap();
        let o_ref = b.alloc(cnt as usize * r4 * 4).unwrap();
        let o_e2 = b.alloc(cnt as usize * r4 * 4).unwrap();
        b.gemm(GgmlType::MXFP4, r4, c4, tb_ref.addr(), 1, x64b.addr(), c4, 64, xr64b.addr(), o_ref.addr(), r4, flag | SOA_W).unwrap();
        b.gemm(GgmlType::MXFP4, r4, c4, tb_e2.addr(), 1, x64b.addr(), c4, 64, xr64b.addr(), o_e2.addr(), r4, flag | SOA_W | MXFP4_E2_W).unwrap();
        let gr: Vec<f32> = b.get(&o_ref, 0, cnt as usize * r4).unwrap();
        let ge: Vec<f32> = b.get(&o_e2, 0, cnt as usize * r4).unwrap();
        assert_eq!(gr.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), ge.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "gemm4096 flag {flag:#x} mismatch");
    }
}

#[test]
#[ignore = "requires a live Apple Vulkan GPU with MXFP4 E3 down_exps support"]
fn mxfp4_e3_dn_kernels_match_unpacked_soa() {
    let vk = match Vk::new(0) { Ok(v) => v, Err(e) => { eprintln!("SKIP: {e}"); return; } };
    if !vk.supports_mxfp4_e2() { eprintln!("SKIP: mxfp4_e2 disabled/unsupported"); return; }
    let b: &dyn Backend = &vk;
    let (rows, cols, n_mats) = (768usize, 4096usize, 2usize);
    let nb = cols / 32;
    let src_stride = rows * nb * 17;
    let dst_stride = crate::nemochonk::mxfp4_e2::e3_dn_stride(rows);
    let mut seed = 0x51e3_9a7b_1234_5678u64;
    let mut next = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); seed >> 33 };
    let mut raw = vec![0u8; n_mats * src_stride];
    for m in 0..n_mats {
        for r in 0..rows {
            let base_e = match r {
                0 => 0u8,
                1 => 233u8,
                _ => 112u8 + ((m * 11 + r) % 16) as u8,
            };
            for blk in 0..nb {
                let off = m * src_stride + (r * nb + blk) * 17;
                raw[off] = base_e + (next() & 7) as u8;
                for j in 0..16 { raw[off + 1 + j] = (next() & 0xff) as u8; }
            }
        }
    }
    let src = b.alloc(raw.len()).unwrap();
    let soa = b.alloc(raw.len()).unwrap();
    let e3 = b.alloc(n_mats * dst_stride).unwrap();
    b.put(&raw, &src, 0).unwrap();
    b.repack_soa(GgmlType::MXFP4, rows, cols, n_mats, src_stride, src.addr(), soa.addr()).unwrap();
    assert!(b.repack_soa_mxfp4_e3_dn(rows, n_mats, src_stride, dst_stride, src.addr(), e3.addr()).unwrap());

    // Outlier (span = 8) must fail cleanly.
    let mut bad = raw[..src_stride].to_vec();
    bad[0] = 100; bad[17] = 108;
    let bad_src = b.alloc(bad.len()).unwrap();
    let bad_dst = b.alloc(dst_stride).unwrap();
    b.put(&bad, &bad_src, 0).unwrap();
    assert!(!b.repack_soa_mxfp4_e3_dn(rows, 1, src_stride, dst_stride, bad_src.addr(), bad_dst.addr()).unwrap());

    // CPU byte-exact round-trip check on every row & block.
    let soa_host: Vec<u8> = b.get(&soa, 0, raw.len()).unwrap();
    let e3_host: Vec<u8> = b.get(&e3, 0, n_mats * dst_stride).unwrap();
    let qlen = rows * nb * 16;
    for m in 0..n_mats {
        assert_eq!(&soa_host[m * src_stride..m * src_stride + qlen], &e3_host[m * dst_stride..m * dst_stride + qlen]);
        for r in 0..rows {
            let off = m * dst_stride + qlen + r * 52;
            let mut pk = [0u32; 13];
            for (i, slot) in pk.iter_mut().enumerate() {
                *slot = u32::from_le_bytes(e3_host[off + i * 4..off + i * 4 + 4].try_into().unwrap());
            }
            let got = crate::nemochonk::mxfp4_e2::unpack_row_128_e3(pk);
            let ref_off = m * src_stride + qlen + r * nb;
            assert_eq!(&got[..], &soa_host[ref_off..ref_off + nb], "exp mismatch mat {m} row {r}");
        }
    }

    // Bit-exact GPU kernel checks across decode, pair10, scheduled verify, and prefill GEMMs.
    let x: Vec<f32> = (0..64 * cols).map(|i| ((i as f32 * 0.013).sin()) * 0.2).collect();
    let xb = b.alloc(x.len() * 4).unwrap();
    b.put(&x, &xb, 0).unwrap();
    let ids = b.alloc(20 * 4).unwrap();
    let ids_v: [i32; 20] = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0];
    b.put(&ids_v, &ids, 0).unwrap();

    // moe_gemv_unique_soa (dn_h_soa)
    let yr = b.alloc(4 * rows * 4).unwrap();
    let ye = b.alloc(4 * rows * 4).unwrap();
    b.moe_gemv_unique_soa(GgmlType::MXFP4, rows, cols, soa.addr(), src_stride, ids.addr(), 4, xb.addr(), cols, 1, yr.addr(), None, 0, true).unwrap();
    b.moe_gemv_unique_soa(GgmlType::MXFP4, rows, cols, e3.addr(), dst_stride, ids.addr(), 4, xb.addr(), cols, 1, ye.addr(), None, 0, true).unwrap();
    let gr: Vec<f32> = b.get(&yr, 0, 4 * rows).unwrap();
    let ge: Vec<f32> = b.get(&ye, 0, 4 * rows).unwrap();
    assert_eq!(gr.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), ge.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "moe_gemv_unique_soa e3 mismatch");

    // nemo_pair256
    let pr_b = b.alloc(20 * rows * 4).unwrap();
    let pe_b = b.alloc(20 * rows * 4).unwrap();
    assert!(b.nemo_pair10(rows, cols, soa.addr(), src_stride, ids.addr(), xb.addr(), 1, pr_b.addr(), 0.0).unwrap());
    assert!(b.nemo_pair10(rows, cols, e3.addr(), dst_stride, ids.addr(), xb.addr(), 1, pe_b.addr(), 0.0).unwrap());
    let pr: Vec<f32> = b.get(&pr_b, 0, 20 * rows).unwrap();
    let pe: Vec<f32> = b.get(&pe_b, 0, 20 * rows).unwrap();
    assert_eq!(pr.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), pe.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "nemo_pair256 e3 mismatch");

    // nemo_sched_gemv
    let desc = b.alloc(4 * (24 + 8 * 16)).unwrap();
    b.nemo_sched_build(ids.addr(), desc.addr(), 8, 2, n_mats).unwrap();
    let sr_b = b.alloc(8 * rows * 4).unwrap();
    let se_b = b.alloc(8 * rows * 4).unwrap();
    b.nemo_sched_gemv(GgmlType::MXFP4, rows, cols, soa.addr(), src_stride, desc.addr(), 8, xb.addr(), cols, 1, sr_b.addr(), 0.0, true).unwrap();
    b.nemo_sched_gemv(GgmlType::MXFP4, rows, cols, e3.addr(), dst_stride, desc.addr(), 8, xb.addr(), cols, 1, se_b.addr(), 0.0, true).unwrap();
    let sr: Vec<f32> = b.get(&sr_b, 0, 8 * rows).unwrap();
    let se: Vec<f32> = b.get(&se_b, 0, 8 * rows).unwrap();
    assert_eq!(sr.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), se.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "nemo_sched_gemv e3 mismatch");

    // gemm tile buckets: u=1, u=2, u=4, u=8, u=16, u=32, u=64
    let xr: Vec<i32> = (0..64).collect();
    let xrb = b.alloc(64 * 4).unwrap();
    b.put(&xr, &xrb, 0).unwrap();
    let tb_r = b.alloc(16).unwrap();
    let tb_e = b.alloc(16).unwrap();
    for (flag, cnt) in [(TILES1, 1u64), (TILES2, 2), (TILES4, 4), (TILES8, 8), (TILES16, 16), (TILES32, 32), (TILES64, 64)] {
        b.put(&[soa.addr() + src_stride as u64, cnt << 32], &tb_r, 0).unwrap();
        b.put(&[e3.addr() + dst_stride as u64, cnt << 32], &tb_e, 0).unwrap();
        let o_r = b.alloc(cnt as usize * rows * 4).unwrap();
        let o_e = b.alloc(cnt as usize * rows * 4).unwrap();
        b.gemm(GgmlType::MXFP4, rows, cols, tb_r.addr(), 1, xb.addr(), cols, 64, xrb.addr(), o_r.addr(), rows, flag | SOA_W).unwrap();
        b.gemm(GgmlType::MXFP4, rows, cols, tb_e.addr(), 1, xb.addr(), cols, 64, xrb.addr(), o_e.addr(), rows, flag | SOA_W | MXFP4_E2_W).unwrap();
        let gr: Vec<f32> = b.get(&o_r, 0, cnt as usize * rows).unwrap();
        let ge: Vec<f32> = b.get(&o_e, 0, cnt as usize * rows).unwrap();
        assert_eq!(gr.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), ge.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "gemm dn flag {flag:#x} e3 mismatch");
    }
}

#[test]
#[ignore = "requires a live Apple Vulkan GPU"]
fn aos_iq3_h_kernels_match_soa_within_f16_tolerance() {
    let vk = match Vk::new(0) { Ok(v) => v, Err(e) => { eprintln!("SKIP: {e}"); return; } };
    let b: &dyn Backend = &vk;
    let (rows, cols, k) = (768usize, 4096usize, 4usize);
    let mut seed = 0x9123_4567_89ab_cdefu64;
    let mut next = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); seed >> 33 };
    let x: Vec<f32> = (0..k * cols).map(|i| ((i as f32 * 0.017).sin()) * 0.1).collect();
    let xb = b.alloc(x.len() * 4).unwrap();
    b.put(&x, &xb, 0).unwrap();
    let ids = b.alloc(k * 4).unwrap();
    b.put(&[0i32, 0, 0, 0], &ids, 0).unwrap();
    for ty in [GgmlType::IQ3S, GgmlType::IQ3XXS] {
        let nb = cols / 256;
        let bb = ty.block_bytes();
        let stride = rows * nb * bb;
        let mut raw = vec![0u8; stride];
        for r in 0..rows {
            for blk in 0..nb {
                let off = (r * nb + blk) * bb;
                // Realistic small f16 scale (0x2400 ~ 0.015625)
                raw[off] = 0x00; raw[off + 1] = 0x24;
                for j in 2..bb { raw[off + j] = (next() & 0xff) as u8; }
            }
        }
        let aos = b.alloc(stride).unwrap();
        let soa = b.alloc(stride).unwrap();
        b.put(&raw, &aos, 0).unwrap();
        b.repack_soa(ty, rows, cols, 1, stride, aos.addr(), soa.addr()).unwrap();
        let ya = b.alloc(k * rows * 4).unwrap();
        let ys = b.alloc(k * rows * 4).unwrap();
        b.moe_gemv_unique_soa(ty, rows, cols, aos.addr(), stride, ids.addr(), k, xb.addr(), cols, 1, ya.addr(), None, 0, false).unwrap();
        b.moe_gemv_unique_soa(ty, rows, cols, soa.addr(), stride, ids.addr(), k, xb.addr(), cols, 1, ys.addr(), None, 0, true).unwrap();
        let a: Vec<f32> = b.get(&ya, 0, k * rows).unwrap();
        let s: Vec<f32> = b.get(&ys, 0, k * rows).unwrap();
        let mut num = 0f64;
        let mut den = 0f64;
        for (av, sv) in a.iter().zip(&s) {
            let d = (*av - *sv) as f64;
            num += d * d;
            den += (*sv as f64) * (*sv as f64);
        }
        let rel = (num / den.max(1e-12)).sqrt();
        assert!(rel < 1e-3, "{ty:?} aos_h rel_l2={rel}");
    }
}

#[test]
#[ignore = "requires a live Apple Vulkan GPU"]
fn m4_sx_kernels_match_baseline_and_bench() {
    let vk = match Vk::new(0) { Ok(v) => v, Err(e) => { eprintln!("SKIP: {e}"); return; } };
    let b: &dyn Backend = &vk;
    let rel_l2 = |a: &[f32], s: &[f32]| -> f64 {
        let (mut num, mut den) = (0f64, 0f64);
        for (&av, &sv) in a.iter().zip(s) {
            let d = (av - sv) as f64;
            num += d * d;
            den += (sv as f64) * (sv as f64);
        }
        (num / den.max(1e-12)).sqrt()
    };
    let bench = |f: &dyn Fn()| -> f64 {
        f(); vk.sync().unwrap();
        let t0 = std::time::Instant::now();
        let reps = 60;
        for _ in 0..reps { f(); }
        vk.sync().unwrap();
        t0.elapsed().as_secs_f64() * 1e6 / reps as f64
    };
    let mut seed = 0x1357_9bdf_2468_ace0u64;
    let mut next = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); seed >> 33 };
    let nt = 4usize;

    // 1. Q5_K lm_head-like (16384x3072) + argmax
    {
        let (rows, cols) = (16384usize, 3072usize);
        let nb = cols / 256;
        let stride = rows * nb * 176;
        let mut raw = vec![0u8; stride];
        for blk in 0..rows * nb {
            let off = blk * 176;
            raw[off] = 0x00; raw[off + 1] = 0x24; raw[off + 2] = 0x00; raw[off + 3] = 0x20;
            for j in 4..176 { raw[off + j] = (next() & 0xff) as u8; }
        }
        let wb = b.alloc(stride).unwrap();
        b.put(&raw, &wb, 0).unwrap();
        let x: Vec<f32> = (0..nt * cols).map(|i| ((i as f32 * 0.013).sin()) * 0.25).collect();
        let xb = b.alloc(x.len() * 4).unwrap();
        b.put(&x, &xb, 0).unwrap();
        let x16 = b.alloc(nt * cols * 2).unwrap();
        vk.run("f32_to_f16", &[], [(cols / 2).div_ceil(256), nt, 1], &[&xb.addr(), &x16.addr(), &(cols as u32), &(cols as u32), &(nt as u32), &(nt as u32)]).unwrap();
        let y0 = b.alloc(nt * rows * 4).unwrap();
        let y1 = b.alloc(nt * rows * 4).unwrap();
        let t_old = bench(&|| { vk.run("gemvn_q5k_f16_m4", &[], [rows.div_ceil(16), 1, 1], &[&wb.addr(), &x16.addr(), &y0.addr(), &(rows as u32), &(cols as u32), &(cols as u32), &(rows as u32), &(nt as u32), &1.0f32]).unwrap(); });
        let t_new = bench(&|| { vk.run("gemvn_q5k_f16_sx_m4", &[], [rows.div_ceil(128), 1, 1], &[&wb.addr(), &x16.addr(), &y1.addr(), &(rows as u32), &(cols as u32), &(cols as u32), &(rows as u32), &(nt as u32), &1.0f32]).unwrap(); });
        let a: Vec<f32> = b.get(&y0, 0, nt * rows).unwrap();
        let c: Vec<f32> = b.get(&y1, 0, nt * rows).unwrap();
        let r = rel_l2(&a, &c);
        eprintln!("Q5K m4 16384x3072: old={t_old:.1}us new={t_new:.1}us ({:.2}x) rel_l2={r:.2e}", t_old / t_new);
        assert!(r < 1e-3, "Q5K m4_sx rel_l2={r}");
        // Argmax parity check
        let tp0 = b.alloc(nt * rows.div_ceil(16) * 8).unwrap();
        let tp1 = b.alloc(nt * rows.div_ceil(128) * 8).unwrap();
        let o0 = b.alloc(nt * 8).unwrap();
        let o1 = b.alloc(nt * 8).unwrap();
        vk.run("gemvn_q5k_f16_m4_argmax", &[], [rows.div_ceil(16), 1, 1], &[&wb.addr(), &x16.addr(), &tp0.addr(), &(rows as u32), &(cols as u32), &(cols as u32), &(rows as u32), &(nt as u32), &1.0f32, &tp0.addr()]).unwrap();
        vk.run("argmax_tiles", &[], [nt, 1, 1], &[&tp0.addr(), &o0.addr(), &(rows.div_ceil(16) as u32), &(rows as u32)]).unwrap();
        vk.run("gemvn_q5k_f16_sx_argmax_m4", &[], [rows.div_ceil(128), 1, 1], &[&wb.addr(), &x16.addr(), &tp1.addr(), &(rows as u32), &(cols as u32), &(cols as u32), &(rows as u32), &(nt as u32), &1.0f32, &tp1.addr()]).unwrap();
        vk.run("argmax_tiles", &[], [nt, 1, 1], &[&tp1.addr(), &o1.addr(), &(rows.div_ceil(128) as u32), &(rows as u32)]).unwrap();
        let a0 = b.get::<i32>(&o0, 0, nt * 2).unwrap();
        let a1 = b.get::<i32>(&o1, 0, nt * 2).unwrap();
        for r in 0..nt {
            assert_eq!(a0[2 * r + 1], a1[2 * r + 1], "Q5K argmax m4 idx mismatch at row {r}");
        }
    }

    // 2. Q6_K m4 (l4_sx 12288x3072, l8_sx 4096x3072, l16_sx 1024x3072)
    for (rows, cols, kname, rpw) in [
        (12288usize, 3072usize, "gemvn_q6k_f16_m4_l4_sx", 64usize),
        (4096, 3072, "gemvn_q6k_f16_m4_l8_sx", 32),
        (1024, 3072, "gemvn_q6k_f16_m4_l16_sx", 16),
    ] {
        let nb = cols / 256;
        let stride = rows * nb * 210;
        let mut raw = vec![0u8; stride];
        for blk in 0..rows * nb {
            let off = blk * 210;
            raw[off + 208] = 0x00; raw[off + 209] = 0x24;
            for j in 0..208 { raw[off + j] = (next() & 0xff) as u8; }
        }
        let aos = b.alloc(stride).unwrap();
        let soa = b.alloc(stride).unwrap();
        b.put(&raw, &aos, 0).unwrap();
        b.repack_soa(GgmlType::Q6K, rows, cols, 1, stride, aos.addr(), soa.addr()).unwrap();
        let x: Vec<f32> = (0..nt * cols).map(|i| ((i as f32 * 0.011).sin()) * 0.25).collect();
        let xb = b.alloc(x.len() * 4).unwrap();
        b.put(&x, &xb, 0).unwrap();
        let x16 = b.alloc(nt * cols * 2).unwrap();
        vk.run("f32_to_f16", &[], [(cols / 2).div_ceil(256), nt, 1], &[&xb.addr(), &x16.addr(), &(cols as u32), &(cols as u32), &(nt as u32), &(nt as u32)]).unwrap();
        let y0 = b.alloc(nt * rows * 4).unwrap();
        let y1 = b.alloc(nt * rows * 4).unwrap();
        let t_old = bench(&|| { vk.run("gemvn_q6k_f16_m4_soa", &[], [rows.div_ceil(16), 1, 1], &[&soa.addr(), &x16.addr(), &y0.addr(), &(rows as u32), &(cols as u32), &(cols as u32), &(rows as u32), &(nt as u32), &1.0f32]).unwrap(); });
        let t_new = bench(&|| { vk.run(kname, &[], [rows.div_ceil(rpw), 1, 1], &[&soa.addr(), &x16.addr(), &y1.addr(), &(rows as u32), &(cols as u32), &(cols as u32), &(rows as u32), &(nt as u32), &1.0f32]).unwrap(); });
        let a: Vec<f32> = b.get(&y0, 0, nt * rows).unwrap();
        let c: Vec<f32> = b.get(&y1, 0, nt * rows).unwrap();
        let r = rel_l2(&a, &c);
        eprintln!("Q6K m4 {rows}x{cols} ({kname}): old={t_old:.1}us new={t_new:.1}us ({:.2}x) rel_l2={r:.2e}", t_old / t_new);
        assert!(r < 1e-3, "{kname} rel_l2={r}");
    }
}
