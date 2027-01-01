//! GPU-accelerated DFlash2 parallel block-diffusion drafter for NemoChonk (`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`).
//! Runs directly on NemoChonk's Vulkan device, reusing target `tok_embd` and `out_w` (`output.weight`) with zero duplication.
//! Supports `no_rope_layers`, per-layer sliding-window bidirectional attention, `GroupedDynamicCausalConv`, and `CandidateSelector`.
use crate::backend::{Buf, GpuTensor};
use crate::deepseek::mat::{Mat, dev::{self, Dev}};
use crate::gguf::Gguf;
use crate::ops::Sampler;
use crate::quant::GgmlType;
use anyhow::{Context, Result, ensure};
use half::f16;
use rayon::prelude::*;

struct DfConv<'a> {
    base: Buf,    // [2, K, H] f32 on device
    proj: Mat<'a>,
}

struct DfLayer<'a> {
    attn_norm: Buf,
    ffn_norm: Buf,
    q_norm: Buf,
    k_norm: Buf,
    wq: Mat<'a>,
    wk: Mat<'a>,
    wv: Mat<'a>,
    wo: Mat<'a>,
    gate: Mat<'a>,
    up: Mat<'a>,
    down: Mat<'a>,
    attn_conv: Option<DfConv<'a>>,
    mlp_conv: Option<DfConv<'a>>,
    swa: bool,
    no_rope: bool,
    kc: Buf, // [2 * ring, n_head_kv, head_dim] f32
    vc: Buf, // [2 * ring, n_head_kv, head_dim] f32
}

struct DfSelector<'a> {
    hidden_proj: Mat<'a>, // [rank, n_embd] on GPU
    /// Codebook and successor tables, dequantized rows the host picks candidates from. Held in memory, not borrowed
    /// from the mmap'd file: a GGUF larger than RAM on a compressed filesystem makes an uncached row cost ms.
    pred_data: Vec<u8>,
    pred_ty: GgmlType,
    succ_data: Vec<u8>,
    succ_ty: GgmlType,
    rank: usize,
    top_k: usize,
}

/// Snapshot of DFlash2's logical ring position and active mirrored KV rows.
#[derive(Clone)]
pub struct DFlashSnap {
    pub pos: usize,
    used: usize,
    f16_kv: bool,
    layers: Vec<(Vec<u8>, Vec<u8>)>,
}

impl DFlashSnap {
    pub fn byte_len(&self) -> usize {
        self.layers.iter().map(|(k, v)| k.len() + v.len()).sum()
    }
    pub fn write_to(&self, w: &mut impl std::io::Write) -> std::io::Result<()> {
        w.write_all(&(self.pos as u64).to_le_bytes())?;
        w.write_all(&(self.used as u64).to_le_bytes())?;
        w.write_all(&[u8::from(self.f16_kv)])?;
        w.write_all(&(self.layers.len() as u32).to_le_bytes())?;
        for (k, v) in &self.layers {
            w.write_all(&(k.len() as u64).to_le_bytes())?;
            w.write_all(&(v.len() as u64).to_le_bytes())?;
            w.write_all(k)?;
            w.write_all(v)?;
        }
        Ok(())
    }
    pub fn read_from(r: &mut impl std::io::Read) -> std::io::Result<Self> {
        let mut b1 = [0u8; 1];
        let mut b4 = [0u8; 4];
        let mut b8 = [0u8; 8];
        r.read_exact(&mut b8)?;
        let pos = u64::from_le_bytes(b8) as usize;
        r.read_exact(&mut b8)?;
        let used = u64::from_le_bytes(b8) as usize;
        r.read_exact(&mut b1)?;
        let f16_kv = match b1[0] {
            0 => false,
            1 => true,
            _ => return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid df f16 tag")),
        };
        r.read_exact(&mut b4)?;
        let n = u32::from_le_bytes(b4) as usize;
        if n > 64 { return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "df layer count too large")); }
        let mut layers = Vec::with_capacity(n);
        let mut total = 0usize;
        for _ in 0..n {
            r.read_exact(&mut b8)?;
            let kl = u64::from_le_bytes(b8) as usize;
            r.read_exact(&mut b8)?;
            let vl = u64::from_le_bytes(b8) as usize;
            total = total.saturating_add(kl).saturating_add(vl);
            if total > 512usize << 20 {
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "df snap too large"));
            }
            let mut k = vec![0u8; kl];
            let mut v = vec![0u8; vl];
            r.read_exact(&mut k)?;
            r.read_exact(&mut v)?;
            layers.push((k, v));
        }
        Ok(Self { pos, used, f16_kv, layers })
    }
    #[cfg(test)]
    pub(crate) fn fake_for_test(pos: usize, payload: u8) -> Self {
        Self { pos, used: pos.min(8), f16_kv: true, layers: vec![(vec![payload; 16], vec![payload ^ 0xFF; 16])] }
    }
}

/// Per-slot proposal diagnostics captured by the last `draft_block` call when tracing is enabled.
#[derive(Clone, Default)]
pub struct DraftSlot {
    /// Candidate token ids, selector-adjusted scores, and raw head scores for this block position.
    pub cands: Vec<(u32, f32, f32)>,
    /// Token actually proposed at this position.
    pub chosen: u32,
}

pub struct NemoDFlash<'a> {
    pub block_size: usize,
    pub mask_token_id: u32,
    mask_proxy: Option<Vec<f32>>,
    pub target_layers: Vec<usize>,
    pub kv_cap: usize, // logical context limit
    ring: usize, // mirrored physical cache, including space for uncommitted proposals
    /// Number of recent target tokens the draft attention may see (window, not full context).
    history: usize,
    pub pos: usize,
    n_embd: usize,
    n_ff: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    eps: f32,
    rope_theta: f32,
    conv_k: usize,
    conv_gs: usize,
    swa_window: usize,
    fc: Mat<'a>,
    fc_q4: Option<GpuTensor>,
    hidden_norm: Buf,
    out_norm: Buf,
    layers: Vec<DfLayer<'a>>,
    selector: Option<DfSelector<'a>>,
    // Scratch buffers on device (sized for max_b = block_size, commit_max = 512).
    x: Buf,
    h: Buf,
    h2: Buf,
    q: Buf,
    k: Buf,
    v: Buf,
    att: Buf,
    tmp: Buf,
    ge: Buf,
    ue: Buf,
    conv_dyn: Buf,
    th: Buf,
    logits: Buf,
    h_proj: Buf,
    h_proj_host: Option<usize>,
    tq: Buf,
    /// Dual f16 activation copies consumed directly by the draft's f16 GEMV inputs.
    f16a: Buf,
    f16b: Buf,
    /// Gather-row device ids and host shortlist for the sampled draft head.
    head_ids: Buf,
    head_short: Vec<u32>,
    /// Contiguous cached rows of the target head for the dynamic shortlist.
    head_cache: Option<Buf>,
    head_cached: Vec<u32>,
    max_commit: usize,
    no_selector: bool,
    qdq: bool,
    causal: bool,
    vocab_limit: usize,
    f16_kv: bool,
    x_scratch: Vec<f32>,
    mask_scratch: Vec<f32>,
    sel_pred_scratch: Vec<f32>,
    sel_succ_scratch: Vec<f32>,
    sel_q_scratch: Vec<f32>,
    sel_scores_scratch: Vec<f32>,
    /// Candidate diagnostics for the last draft (empty unless tracing/scoring/control is enabled).
    pub last_slots: Vec<DraftSlot>,
    /// Learned candidate scorer (`STRATA_DFLASH_SCORER=<json>`), greedy re-ranking only.
    scorer: Option<super::controller::DfScorer>,
}

fn vec_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let m = Mat::load_host(g, name)?;
    let mut v = vec![0f32; m.rows * m.cols];
    for r in 0..m.rows {
        m.row_into(r, &mut v[r * m.cols..(r + 1) * m.cols]);
    }
    Ok(v)
}

fn load_dev<'a>(g: &'a Gguf, d: &mut Dev, name: &str) -> Result<Mat<'a>> {
    let mut m = Mat::load_host(g, name)?;
    m.gpu = d.upload(m.data, m.ty, m.rows, m.cols, m.scale);
    ensure!(m.gpu.is_some(), "dflash: failed to upload {name} ({} {}x{}) to GPU", m.ty.name(), m.rows, m.cols);
    Ok(m)
}

/// Draft-layer matrices may be repacked to Q4_0 SoA when `STRATA_DFLASH_Q4` is set. The target verifier and
/// rejection sampler keep the decoded distribution exact; only the proposal weights are approximated.
fn load_dev_draft_q4<'a>(g: &'a Gguf, d: &mut Dev, name: &str) -> Result<Mat<'a>> {
    let mut m = Mat::load_host(g, name)?;
    if m.ty == GgmlType::Q8_0 && m.cols % 32 == 0 {
        if std::env::var_os("STRATA_DFLASH_Q4").is_some() {
            let q4 = q8_to_q4_0_soa(m.data);
            m.gpu = d.upload_heap(m.data, &q4, GgmlType::Q4_0, m.rows, m.cols, m.scale);
            m.ty = GgmlType::Q4_0;
            ensure!(m.gpu.is_some(), "dflash: failed to upload Q4_0 {name} ({}x{}) to GPU", m.rows, m.cols);
            return Ok(m);
        }
        if std::env::var_os("STRATA_DFLASH_Q5").is_some() {
            let q5 = q8_to_q5_0_soa(m.data);
            m.gpu = d.upload_heap(m.data, &q5, GgmlType::Q5_0, m.rows, m.cols, m.scale);
            m.ty = GgmlType::Q5_0;
            ensure!(m.gpu.is_some(), "dflash: failed to upload Q5_0 {name} ({}x{}) to GPU", m.rows, m.cols);
            return Ok(m);
        }
        if std::env::var_os("STRATA_DFLASH_Q6").is_some() && m.cols % 256 == 0 && d.parts[0].be.supports_soa() {
            let q6 = q8_to_q6k(m.data);
            if !q6.is_empty() {
                m.gpu = d.upload_heap(m.data, &q6, GgmlType::Q6K, m.rows, m.cols, m.scale);
                m.ty = GgmlType::Q6K;
                ensure!(m.gpu.is_some(), "dflash: failed to upload Q6_K {name} ({}x{}) to GPU", m.rows, m.cols);
                return Ok(m);
            }
        }
    }
    load_dev(g, d, name)
}

/// Requantize Q8_0 rows to standard Q6_K AoS blocks (later repacked to SoA by the upload path).
fn q8_to_q6k(src: &[u8]) -> Vec<u8> {
    if src.len() % (34 * 8) != 0 { return Vec::new(); }
    let nb = src.len() / (34 * 8);
    let mut out = vec![0u8; nb * 210];
    out.par_chunks_exact_mut(210).enumerate().for_each(|(bi, dst)| {
        let mut vals = [0f32; 256];
        for j in 0..8 {
            let s = &src[(bi * 8 + j) * 34..(bi * 8 + j + 1) * 34];
            let d8 = f16::from_le_bytes([s[0], s[1]]).to_f32();
            for k in 0..32 { vals[j * 32 + k] = s[2 + k] as i8 as f32 * d8; }
        }
        let mut scales = [0f32; 16];
        for ib in 0..16 {
            let mut amax = 0f32;
            for j in 0..16 { amax = amax.max(vals[ib * 16 + j].abs()); }
            scales[ib] = amax / 31.0;
        }
        let max_scale = scales.iter().copied().fold(0f32, f32::max);
        if max_scale == 0.0 { return; }
        let d16 = f16::from_f32(max_scale / 127.0);
        let d = d16.to_f32();
        let mut sc = [0i8; 16];
        for ib in 0..16 { sc[ib] = (scales[ib] / d).round().clamp(0.0, 127.0) as i8; }
        let mut q = [0u8; 256];
        for ib in 0..16 {
            let denom = d * sc[ib] as f32;
            for k in 0..16 {
                let v = if denom != 0.0 { (vals[ib * 16 + k] / denom).round().clamp(-32.0, 31.0) as i32 } else { 0 };
                q[ib * 16 + k] = (v + 32) as u8;
            }
        }
        let (ql, qh) = dst.split_at_mut(128);
        for section in 0..2 {
            let (base, qlo, qho) = (section * 128, section * 64, section * 32);
            for l in 0..32 {
                let (q1, q2, q3, q4) = (q[base + l], q[base + l + 32], q[base + l + 64], q[base + l + 96]);
                ql[qlo + l] = (q1 & 15) | ((q3 & 15) << 4);
                ql[qlo + l + 32] = (q2 & 15) | ((q4 & 15) << 4);
                qh[qho + l] = ((q1 >> 4) & 3) | (((q2 >> 4) & 3) << 2) | (((q3 >> 4) & 3) << 4) | (((q4 >> 4) & 3) << 6);
            }
        }
        for ib in 0..16 { dst[192 + ib] = sc[ib] as u8; }
        dst[208..210].copy_from_slice(&d16.to_le_bytes());
    });
    out
}

/// Repack Q8_0 draft weights to the Q5_0 SoA layout read by `gemvn_q5_0_f16_m2_soa`:
/// `[low nibbles: N*16][high bits: N*4][f16 scales: N*2]`.
fn q8_to_q5_0_soa(src: &[u8]) -> Vec<u8> {
    if src.len() % 34 != 0 { return Vec::new(); }
    let nb = src.len() / 34;
    let mut qs = vec![0u8; nb * 16];
    let mut qh = vec![0u8; nb * 4];
    let mut ds = vec![0u8; nb * 2];
    qs.par_chunks_exact_mut(16).zip(qh.par_chunks_exact_mut(4)).zip(ds.par_chunks_exact_mut(2))
        .enumerate().for_each(|(bi, ((qdst, hdst), ddst))| {
        let s = &src[bi * 34..(bi + 1) * 34];
        let d8 = f16::from_le_bytes([s[0], s[1]]).to_f32();
        let mut vals = [0f32; 32];
        let mut amax = 0f32;
        let mut max_v = 0f32;
        for j in 0..32 {
            let v = s[2 + j] as i8 as f32 * d8;
            vals[j] = v;
            let av = v.abs();
            if av > amax { amax = av; max_v = v; }
        }
        let d = max_v / -16.0;
        let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
        ddst.copy_from_slice(&f16::from_f32(d).to_le_bytes());
        let mut q = [0u32; 32];
        for j in 0..32 { q[j] = ((vals[j] * inv).round() as i32 + 16).clamp(0, 31) as u32; }
        for j in 0..16 { qdst[j] = (q[j] & 15) as u8 | (((q[j + 16] & 15) as u8) << 4); }
        let mut bits = 0u32;
        for j in 0..32 { bits |= ((q[j] >> 4) & 1) << j; }
        hdst.copy_from_slice(&bits.to_le_bytes());
    });
    let mut out = Vec::with_capacity(nb * 22);
    out.extend_from_slice(&qs);
    out.extend_from_slice(&qh);
    out.extend_from_slice(&ds);
    out
}

/// Repack Q8_0 draft weights to the Q4_0 SoA layout read by `gemvn_q4_f16_m2_soa`: packed nibbles for all
/// blocks, then all f16 scales. Signed max-value orientation matches `gguf.rs`'s Q4_0 quantizer.
fn q8_to_q4_0_soa(src: &[u8]) -> Vec<u8> {
    if src.len() % 34 != 0 { return Vec::new(); }
    let nb = src.len() / 34;
    let mut qs = vec![0u8; nb * 16];
    let mut ds = vec![0u8; nb * 2];
    qs.par_chunks_exact_mut(16).zip(ds.par_chunks_exact_mut(2)).enumerate().for_each(|(bi, (qdst, ddst))| {
        let s = &src[bi * 34..(bi + 1) * 34];
        let d8 = f16::from_le_bytes([s[0], s[1]]).to_f32();
        let mut vals = [0f32; 32];
        let mut amax = 0f32;
        let mut max_v = 0f32;
        for j in 0..32 {
            let v = s[2 + j] as i8 as f32 * d8;
            vals[j] = v;
            let av = v.abs();
            if av > amax { amax = av; max_v = v; }
        }
        let d = max_v / -8.0;
        let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
        ddst.copy_from_slice(&f16::from_f32(d).to_le_bytes());
        for j in 0..16 {
            let q0 = ((vals[j] * inv).round() as i32 + 8).clamp(0, 15) as u8;
            let q1 = ((vals[j + 16] * inv).round() as i32 + 8).clamp(0, 15) as u8;
            qdst[j] = q0 | (q1 << 4);
        }
    });
    let mut out = Vec::with_capacity(nb * 18);
    out.extend_from_slice(&qs);
    out.extend_from_slice(&ds);
    out
}

fn up_f32(d: &Dev, v: &[f32], name: &str) -> Result<Buf> {
    d.small_f32(v).with_context(|| format!("dflash: failed to upload f32 vector {name}"))
}

// A tiny reserved-token embedding can underflow every fp16 Q6_K scale.
// The signed zero still encodes the orientation of each block. Recover an
// approximate direction with unit block magnitudes and normalize globally.
fn mask_direction(row: &[u8], cols: usize) -> Option<Vec<f32>> {
    if cols == 0 || cols % 256 != 0 || row.len() != cols / 256 * 210 { return None; }
    let mut raw = row.to_vec();
    for block in raw.chunks_exact_mut(210) {
        if block[208] != 0 || block[209] & 127 != 0 { return None; }
        block[209] |= 0x3c; // fp16 +0/-0 -> +1/-1
    }
    let mut v = vec![0f32; cols];
    crate::quant::dequant_row(GgmlType::Q6K, &raw, &mut v);
    let rms = (v.iter().map(|x| x*x).sum::<f32>() / cols as f32).sqrt();
    if rms == 0.0 { return None; }
    for x in &mut v { *x /= rms; }
    Some(v)
}

#[test]
fn signed_zero_mask_direction() {
    let mut row = vec![0u8; 420];
    for block in row.chunks_exact_mut(210) { block[192..208].fill(1); }
    row[419] = 128;
    let v = mask_direction(&row, 512).unwrap();
    assert!(v[..256].iter().all(|&x| x == -1.0));
    assert!(v[256..].iter().all(|&x| x == 1.0));
    row[208] = 1;
    assert!(mask_direction(&row, 512).is_none());
    assert!(mask_direction(&[0; 210], 256).is_none());
}

/// Mixer inputs are the normalized readouts produced at the end of the
/// preceding GGUF block. Count FFNs separately in the training layout.
fn readout_blocks(ids: &[usize], has_ffn: impl Iterator<Item = bool>) -> Result<Vec<usize>> {
    let mut end = 0;
    let boundaries: Vec<_> = has_ffn.map(|ffn| { end += 1 + usize::from(ffn); end }).collect();
    ids.iter().map(|id| boundaries.binary_search(id)
        .map_err(|_| anyhow::anyhow!("unsupported intra-block draft readout {id}"))).collect()
}

#[test]
fn tlwu_readouts() {
    let layout = || (0..40).map(|i| !matches!(i, 2 | 6 | 11 | 16 | 21 | 26 | 31 | 35));
    assert_eq!(readout_blocks(&[5, 21, 39, 57, 72], layout()).unwrap(), [2, 11, 21, 31, 39]);
    assert!(readout_blocks(&[1], layout()).is_err());
}

impl<'a> NemoDFlash<'a> {
    pub fn load(g: &'a Gguf, target: &super::NemoConfig, kv_cap: usize) -> Result<Self> {
        let (target_n_embd, target_n_vocab) = (target.n_embd, target.n_vocab);
        let u = |k: &str, def: usize| g.get(k).ok().and_then(|v| v.as_u64()).map_or(def, |v| v as usize);
        let f = |k: &str, def: f32| g.get(k).ok().and_then(|v| v.as_f32()).unwrap_or(def);

        let n_layer = u("dflash.block_count", 5);
        let n_embd = u("dflash.embedding_length", target_n_embd);
        let n_ff = u("dflash.feed_forward_length", 12288);
        let n_head = u("dflash.attention.head_count", 24);
        let n_head_kv = u("dflash.attention.head_count_kv", 8);
        let head_dim = u("dflash.attention.key_length", 128);
        let eps = f("dflash.attention.layer_norm_rms_epsilon", 1e-6);
        let rope_theta = f("dflash.rope.freq_base", 10_000.0);
        let block_size = u("dflash.block_size", 16).clamp(2, 16);
        let mask_token_id = u("dflash.mask_token_id", 999) as u32;
        let conv_k = u("dflash.conv_kernel_size", 0);
        let conv_gs = u("dflash.conv_group_size", 16);
        let swa_window = u("dflash.attention.sliding_window", 4096);
        let selector_rank = u("dflash.selector_rank", 0);
        let selector_top_k = u("dflash.selector_top_k", 32);

        ensure!(n_embd == target_n_embd, "dflash embedding_length {n_embd} != target {target_n_embd}");
        let causal = u("dflash.causal_readout", 0) == 1;
        ensure!(n_head_kv > 0 && n_head % n_head_kv == 0 && (n_head * head_dim == n_embd
            || (causal && (n_head, n_head_kv, head_dim, n_embd) == (16, 2, 128, 3072))), "bad dflash attention shape");

        let target_layers: Vec<usize> = g.get("dflash.target_layers")
            .context("dflash: missing dflash.target_layers")?
            .as_arr()
            .context("dflash.target_layers is not an array")?
            .iter()
            .map(|v| v.as_u64().context("bad target layer id").map(|x| x as usize))
            .collect::<Result<_>>()?;

        let target_layers = if causal {
            readout_blocks(&target_layers, target.n_ff.iter().zip(&target.n_ff_exp).map(|(&a, &b)| a > 0 || b > 0))?
        } else { target_layers };
        ensure!(target_layers.iter().all(|&l| l < target.n_layer), "invalid draft taps");

        let swa_pat: Vec<bool> = g.get("dflash.attention.sliding_window_pattern").ok()
            .and_then(|v| v.as_arr())
            .map(|arr| arr.iter().map(|v| v.as_u64().unwrap_or(0) != 0).collect())
            .unwrap_or_else(|| vec![false; n_layer]);
        let no_rope_pat: Vec<bool> = g.get("dflash.attention.no_rope_pattern").ok()
            .and_then(|v| v.as_arr())
            .map(|arr| arr.iter().map(|v| v.as_u64().unwrap_or(0) != 0).collect())
            .unwrap_or_else(|| vec![false; n_layer]);

        let dev_arc = dev::get().context("dflash: GPU device is not initialized (required for NemoChonk DFlash2)")?;
        let mut d = dev_arc.lock().unwrap();
        let fc = load_dev(g, &mut d, "dflash.fc.weight")?;
        ensure!(fc.rows == n_embd && fc.cols == target_layers.len() * n_embd,
            "dflash fc shape {}x{} != {}x{}", fc.rows, fc.cols, n_embd, target_layers.len() * n_embd);
        let fc_q4 = if std::env::var_os("STRATA_DFLASH_Q4").is_some()
            && std::env::var_os("STRATA_DFLASH_NO_FC_Q4").is_none()
            && fc.ty == GgmlType::Q8_0 && fc.cols % 32 == 0
        {
            let q4 = q8_to_q4_0_soa(fc.data);
            let buf = d.parts[0].be.alloc(q4.len())?;
            d.parts[0].be.put(&q4, &buf, 0)?;
            Some(GpuTensor::new(GgmlType::Q4_0, fc.rows, fc.cols, buf).with_scale(fc.scale))
        } else { None };
        let hidden_norm = up_f32(&d, &vec_f32(g, "dflash.hidden_norm.weight")?, "hidden_norm")?;
        let out_norm = up_f32(&d, &vec_f32(g, "dflash.norm.weight")?, "norm")?;

        let kv_dim = n_head_kv * head_dim;
        let max_commit = 512usize;
        // The draft's sliding-window layers were trained with `swa_window` (4096) keys, and
        // its full-attention layer can use the same recent window. Default to the trained SWA
        // window instead of the target's 2048-key indexer dense threshold; older builds capped
        // the draft at 2048 keys, starving attention at long context and depressing acceptance.
        let default_history = super::dev::CTX.max(swa_window);
        let history = std::env::var("STRATA_DFLASH_HISTORY").ok()
            .and_then(|v| v.parse::<usize>().ok()).unwrap_or(default_history)
            .clamp(1, kv_cap.max(1));
        let history = if causal {
            ensure!(swa_window > 0 && swa_pat.len() == n_layer && swa_pat.iter().all(|&x| x),
                "causal readout requires sliding attention throughout");
            history.min(swa_window)
        } else { history };
        let ring = history + block_size;
        let f16_kv = head_dim == 128 && std::env::var_os("STRATA_DFLASH_NO_F16_KV").is_none()
            && std::env::var_os("STRATA_VK_NO_DFLASH_ATTN_SV").is_none();
        ensure!(!causal || (f16_kv && d.parts[0].be.name() == "vulkan"),
            "causal DFlash readouts require Vulkan split attention and f16 KV");
        let kv_elem = if f16_kv { 2 } else { 4 };
        let mut layers = Vec::with_capacity(n_layer);
        for il in 0..n_layer {
            let attn_norm = up_f32(&d, &vec_f32(g, &format!("dflash.blk.{il}.attn_norm.weight"))?, "attn_norm")?;
            let ffn_norm = up_f32(&d, &vec_f32(g, &format!("dflash.blk.{il}.ffn_norm.weight"))?, "ffn_norm")?;
            let q_norm = up_f32(&d, &vec_f32(g, &format!("dflash.blk.{il}.attn_q_norm.weight"))?, "q_norm")?;
            let k_norm = up_f32(&d, &vec_f32(g, &format!("dflash.blk.{il}.attn_k_norm.weight"))?, "k_norm")?;
            let wq = load_dev_draft_q4(g, &mut d, &format!("dflash.blk.{il}.attn_q.weight"))?;
            let wk = load_dev_draft_q4(g, &mut d, &format!("dflash.blk.{il}.attn_k.weight"))?;
            let wv = load_dev_draft_q4(g, &mut d, &format!("dflash.blk.{il}.attn_v.weight"))?;
            let wo = load_dev_draft_q4(g, &mut d, &format!("dflash.blk.{il}.attn_output.weight"))?;
            ensure!((wq.rows, wq.cols, wo.rows, wo.cols) == (n_head * head_dim, n_embd, n_embd, n_head * head_dim)
                && [wk, wv].iter().all(|w| (w.rows, w.cols) == (kv_dim, n_embd)), "bad draft projection shape at {il}");
            let gate = load_dev_draft_q4(g, &mut d, &format!("dflash.blk.{il}.ffn_gate.weight"))?;
            let up = load_dev_draft_q4(g, &mut d, &format!("dflash.blk.{il}.ffn_up.weight"))?;
            let down = load_dev_draft_q4(g, &mut d, &format!("dflash.blk.{il}.ffn_down.weight"))?;
            let (attn_conv, mlp_conv) = if conv_k > 0 {
                let ab = up_f32(&d, &vec_f32(g, &format!("dflash.blk.{il}.attn_conv_base.weight"))?, "attn_conv_base")?;
                let ap = load_dev_draft_q4(g, &mut d, &format!("dflash.blk.{il}.attn_conv_proj.weight"))?;
                let mb = up_f32(&d, &vec_f32(g, &format!("dflash.blk.{il}.mlp_conv_base.weight"))?, "mlp_conv_base")?;
                let mp = load_dev_draft_q4(g, &mut d, &format!("dflash.blk.{il}.mlp_conv_proj.weight"))?;
                (Some(DfConv { base: ab, proj: ap }), Some(DfConv { base: mb, proj: mp }))
            } else {
                (None, None)
            };
            let b = &*d.parts[0].be;
            let kc = b.alloc(kv_elem * 2 * ring * kv_dim)?;
            let vc = b.alloc(kv_elem * 2 * ring * kv_dim)?;
            layers.push(DfLayer {
                attn_norm, ffn_norm, q_norm, k_norm, wq, wk, wv, wo, gate, up, down,
                attn_conv, mlp_conv,
                swa: swa_pat.get(il).copied().unwrap_or(false),
                no_rope: no_rope_pat.get(il).copied().unwrap_or(false),
                kc, vc,
            });
        }

        let selector = if selector_rank > 0 {
            let hidden_proj = load_dev(g, &mut d, "dflash.selector.hidden_proj.weight")?;
            let pred_m = Mat::load_host(g, "dflash.selector.pred_codebook.weight")?;
            let succ_m = Mat::load_host(g, "dflash.selector.succ_codebook.weight")?;
            Some(DfSelector {
                hidden_proj,
                pred_data: pred_m.data.to_vec(),
                pred_ty: pred_m.ty,
                succ_data: succ_m.data.to_vec(),
                succ_ty: succ_m.ty,
                rank: selector_rank,
                top_k: selector_top_k.clamp(1, 32),
            })
        } else {
            None
        };

        let b = &*d.parts[0].be;
        let max_b = block_size;
        let conv_dyn_n = if conv_k > 0 { max_b * 2 * conv_k * (n_embd / conv_gs.max(1)) } else { 1 };
        let sel_r = selector_rank.max(1);
        let x = b.alloc(4 * max_b * n_embd)?;
        let h = b.alloc(4 * max_b * n_embd)?;
        let h2 = b.alloc(4 * max_b * n_embd)?;
        let q = b.alloc(4 * max_b * n_head * head_dim)?;
        let k = b.alloc(4 * max_commit * kv_dim)?;
        let v = b.alloc(4 * max_commit * kv_dim)?;
        let att = b.alloc(4 * max_b * n_head * head_dim)?;
        let tmp = b.alloc(4 * max_b * n_embd)?;
        let ge = b.alloc(4 * max_b * n_ff)?;
        let ue = b.alloc(4 * max_b * n_ff)?;
        let conv_dyn = b.alloc(4 * conv_dyn_n)?;
        let th = b.alloc(4 * max_commit * n_embd)?;
        let logits = b.alloc(4 * (max_b - 1) * target_n_vocab)?;
        let (h_proj, h_proj_host) = if std::env::var_os("STRATA_DFLASH_NO_HPROJ_MAILBOX").is_none() {
            match b.host_mailbox((max_b - 1) * sel_r) {
                Ok((buf, ptr)) => (buf, Some(ptr as usize)),
                Err(_) => (b.alloc(4 * (max_b - 1) * sel_r)?, None),
            }
        } else {
            (b.alloc(4 * (max_b - 1) * sel_r)?, None)
        };
        let head_ids = b.alloc(4 * 16384)?;
        // fp8-E4M3 QDQ copy of the concatenated tap rows that `fc` projects.
        let tq = b.alloc(4 * max_commit * fc.cols)?;
        let f16_row_stride = fc.cols.max(n_ff);
        let f16a = b.alloc(2 * max_b * f16_row_stride)?;
        let f16b = b.alloc(2 * max_b * f16_row_stride)?;
        d.drop_repack_tmp();

        crate::say!(
            "nemochonk dflash2: loaded {} layers, block={block_size}, mask={mask_token_id}, taps={target_layers:?}, no_rope={no_rope_pat:?}, swa={swa_pat:?}, conv_k={conv_k}, sel_rank={selector_rank}/top{selector_top_k}, kv_cap={kv_cap}, history={history}, ring={ring}, f16_kv={}",
            n_layer, u8::from(f16_kv)
        );
        Ok(Self {
            block_size, mask_token_id, mask_proxy: None, target_layers, kv_cap, ring, history, pos: 0,
            n_embd, n_ff, n_head, n_head_kv, head_dim, eps, rope_theta,
            conv_k, conv_gs, swa_window, fc, fc_q4, hidden_norm, out_norm, layers, selector,
            x, h, h2, q, k, v, att, tmp, ge, ue, conv_dyn, th, logits, h_proj, h_proj_host, tq, f16a, f16b, head_ids, head_short: Vec::new(),
            head_cache: None, head_cached: Vec::new(), max_commit,
            no_selector: std::env::var_os("STRATA_DFLASH_NO_SELECTOR").is_some(),
            causal, vocab_limit: usize::MAX,
            qdq: !causal && std::env::var_os("STRATA_DFLASH_NO_FP8_QDQ").is_none(),
            f16_kv,
            x_scratch: vec![0f32; max_b * n_embd],
            mask_scratch: vec![0f32; n_embd],
            sel_pred_scratch: vec![0f32; sel_r],
            sel_succ_scratch: vec![0f32; sel_r],
            sel_q_scratch: vec![0f32; sel_r],
            sel_scores_scratch: vec![0f32; selector_top_k.clamp(1, 32)],
            last_slots: Vec::new(),
            scorer: match std::env::var("STRATA_DFLASH_SCORER") {
                Ok(p) if !p.is_empty() => Some(super::controller::DfScorer::load(&p)?),
                _ => None,
            },
        })
    }

    /// Size the draft vocabulary from recent IDs, subject to the configured head limit.
    pub fn plan_vocab(&mut self, tokens: &[u32], anchor: u32) {
        self.vocab_limit = if std::env::var("STRATA_DFLASH_AUTO_VOCAB").as_deref() == Ok("1") {
            let max_id = tokens.iter().rev().take(63).copied().fold(anchor, u32::max);
            (max_id as usize + 1).max(32768).next_power_of_two()
        } else { usize::MAX };
    }

    pub fn set_head_shortlist(&mut self, ids: &[u32]) {
        self.head_short.clear();
        self.head_short.extend(ids.iter().copied().take(16384));
    }

    pub fn configure_mask(&mut self, target: &Gguf, rms: f32) -> Result<()> {
        self.mask_proxy = None;
        if rms == 0.0 { return Ok(()); }
        ensure!(rms.is_finite() && rms > 0.0 && rms <= 0.001, "invalid draft mask RMS");
        let mat = Mat::load_host(target, "token_embd.weight")?;
        ensure!(mat.cols == self.n_embd && (self.mask_token_id as usize) < mat.rows,
            "incompatible target embedding shape");
        if mat.ty == GgmlType::Q6K {
            let rb = mat.ty.row_bytes(mat.cols as u64);
            let off = self.mask_token_id as usize * rb;
            if let Some(mut v) = mask_direction(&mat.data[off..off+rb], mat.cols) {
                for x in &mut v { *x *= rms; }
                self.mask_proxy = Some(v);
            }
        }
        Ok(())
    }

    pub fn configure_mask_env(&mut self, target: &Gguf) -> Result<()> {
        if let Ok(value) = std::env::var("STRATA_DFLASH_MASK_RMS") {
            self.configure_mask(target, value.parse()?)?;
        }
        Ok(())
    }

    pub fn reset(&mut self) { self.pos = 0; }

    /// Metadata signature tying persisted snapshots to this exact drafter geometry.
    pub fn compat_tag(&self) -> (usize, usize, usize, bool) {
        (self.layers.len(), self.ring, self.n_head_kv * self.head_dim, self.f16_kv)
    }

    /// One-copy snapshot size at the current logical position (`save_snap` stores the active
    /// ring rows once and restores both mirror halves). Used for park RAM admission accounting.
    pub fn snap_bytes(&self) -> usize {
        let used = self.pos.min(self.ring);
        let row_bytes = (if self.f16_kv { 2 } else { 4 }) * self.n_head_kv * self.head_dim;
        used.saturating_mul(row_bytes).saturating_mul(self.layers.len()).saturating_mul(2)
    }

    /// Save the active logical rows of DFlash2's mirrored KV ring (`0..pos.min(ring)`) so a prefix cache hit or
    /// side-request backup can restore exact drafter state without re-committing target taps.
    pub fn save_snap(&self, d: &Dev) -> Result<DFlashSnap> {
        let used = self.pos.min(self.ring);
        let row_bytes = (if self.f16_kv { 2 } else { 4 }) * self.n_head_kv * self.head_dim;
        let bytes = used * row_bytes;
        let b = &*d.parts[0].be;
        let mut layers = Vec::with_capacity(self.layers.len());
        if bytes > 0 {
            for dl in &self.layers {
                let k = b.get::<u8>(&dl.kc, 0, bytes)?;
                let v = b.get::<u8>(&dl.vc, 0, bytes)?;
                layers.push((k, v));
            }
        }
        Ok(DFlashSnap { pos: self.pos, used, f16_kv: self.f16_kv, layers })
    }

    /// Restore a snapshot saved by `save_snap` into both halves of the mirrored KV ring.
    pub fn restore_snap(&mut self, d: &Dev, snap: &DFlashSnap) -> Result<()> {
        ensure!(snap.f16_kv == self.f16_kv && snap.used == snap.pos.min(self.ring), "dflash snap incompatible with ring");
        let row_bytes = (if self.f16_kv { 2 } else { 4 }) * self.n_head_kv * self.head_dim;
        let mirror = self.ring * row_bytes;
        let b = &*d.parts[0].be;
        if snap.used > 0 {
            ensure!(snap.layers.len() == self.layers.len(), "dflash snap layer count mismatch");
            let bytes = snap.used * row_bytes;
            ensure!(snap.layers.iter().all(|(k, v)| k.len() == bytes && v.len() == bytes), "dflash snap row size mismatch");
            for (dl, (k, v)) in self.layers.iter().zip(&snap.layers) {
                b.put(k, &dl.kc, 0)?;
                b.put(k, &dl.kc, mirror)?;
                b.put(v, &dl.vc, 0)?;
                b.put(v, &dl.vc, mirror)?;
            }
        }
        self.pos = snap.pos;
        Ok(())
    }

    fn proj(d: &Dev, m: &Mat, x: u64, y: u64, nt: usize) -> Result<()> {
        let p = &d.parts[0];
        let (owned, ts) = d.tensors(p, &[&[*m][..]]).context("dflash: tensor lookup failed")?;
        if matches!(m.ty, GgmlType::Q4_0 | GgmlType::Q5_0) {
            let mut off = 0usize;
            while off < nt {
                let cnt = (nt - off).min(16);
                p.be.gemvn_approx(&ts[0], x + (4 * off * m.cols) as u64, m.cols,
                    y + (4 * off * m.rows) as u64, m.rows, cnt)?;
                off += cnt;
            }
        } else if nt == 1 {
            p.be.gemv(&ts[0], x, y)?;
        } else if nt <= 16 {
            p.be.gemvn_approx(&ts[0], x, m.cols, y, m.rows, nt)?;
        } else {
            p.be.gemm_dense(&ts[0], nt, x, m.cols, y, m.rows, 0)?;
        }
        drop(owned);
        Ok(())
    }

    /// Draft projection using a producer-written packed f16 activation when supported; falls back to packing x.
    fn proj_use(d: &Dev, m: &Mat, x: u64, x16: u64, y: u64, nt: usize) -> Result<()> {
        if x16 != 0 && (1..=16).contains(&nt) {
            let p = &d.parts[0];
            let (owned, ts) = d.tensors(p, &[&[*m][..]]).context("dflash: tensor lookup failed")?;
            let ok = p.be.gemvn_f16x(&ts[0], x16, y, m.rows, nt).unwrap_or(false);
            drop(owned);
            if ok { return Ok(()); }
        }
        Self::proj(d, m, x, y, nt)
    }

    // Draft context projections are row-local. Skip prompt rows that would
    // have been evicted before the first proposal, retaining absolute RoPE.
    pub fn commit_prompt(&mut self, d: &Dev, addr: u64, nt: usize, end: usize) -> Result<()> {
        let skip = end.saturating_sub(self.history + self.pos).min(nt);
        self.pos += skip;
        self.commit_ctx_dev(d, addr + (4 * skip * self.fc.cols) as u64, nt - skip)
    }

    /// Commit `nt` rows of concatenated target taps (`taps_addr`, shape `[nt, n_taps * n_embd]`) into DFlash2's KV cache.
    pub fn commit_ctx_dev(&mut self, d: &Dev, taps_addr: u64, nt: usize) -> Result<()> {
        if nt == 0 { return Ok(()); }
        ensure!(self.pos + nt <= self.kv_cap, "dflash KV full ({} + {nt} > {})", self.pos, self.kv_cap);
        let b = &*d.parts[0].be;
        let mut off = 0usize;
        while off < nt {
            let cnt = (nt - off).min(self.max_commit);
            let src = taps_addr + (4 * off * self.fc.cols) as u64;
            let use16 = cnt <= self.block_size;
            // The drafter's `fc` was trained on per-token fp8-E4M3 QDQ'd tap rows (tessera dflash2_fuse).
            let (src, src16) = if self.qdq {
                let ok = if use16 {
                    b.dflash_fp8_qdq_f16(src, self.tq.addr(), self.f16a.addr(), cnt, self.fc.cols)?
                } else {
                    b.dflash_fp8_qdq(src, self.tq.addr(), cnt, self.fc.cols)?;
                    false
                };
                (self.tq.addr(), if ok { self.f16a.addr() } else { 0 })
            } else { (src, 0) };
            if cnt <= 2 && let Some(fc_q4) = self.fc_q4.as_ref() {
                let ok = src16 != 0 && b.gemvn_f16x(fc_q4, src16, self.th.addr(), fc_q4.rows, cnt).unwrap_or(false);
                if !ok {
                    b.gemvn_approx(fc_q4, src, fc_q4.cols, self.th.addr(), fc_q4.rows, cnt)?;
                }
            } else {
                Self::proj_use(d, &self.fc, src, src16, self.th.addr(), cnt)?;
            }
            let h16 = if use16 {
                b.rms_norm_f16(self.th.addr(), self.n_embd, self.hidden_norm.addr(), self.th.addr(), self.n_embd,
                    self.f16a.addr(), self.n_embd, cnt, self.eps)?
            } else {
                b.rms_norm(self.th.addr(), self.n_embd, self.hidden_norm.addr(), self.th.addr(), self.n_embd, self.n_embd, cnt, self.eps)?;
                false
            };
            let pos0 = self.pos + off;
            for dl in &self.layers {
                let x16 = if h16 { self.f16a.addr() } else { 0 };
                b.batch(&mut || {
                    Self::proj_use(d, &dl.wk, self.th.addr(), x16, self.k.addr(), cnt)?;
                    Self::proj_use(d, &dl.wv, self.th.addr(), x16, self.v.addr(), cnt)?;
                    Ok(())
                })?;
                if !b.dflash_qknorm_rope_ex(
                    0, self.k.addr(), self.v.addr(), 0, dl.k_norm.addr(), dl.kc.addr(), dl.vc.addr(),
                    self.n_head, self.n_head_kv, self.head_dim, pos0, cnt, !dl.no_rope, self.eps, self.rope_theta, self.ring, self.f16_kv,
                )? {
                    b.dflash_qknorm_rope(
                        0, self.k.addr(), self.v.addr(), 0, dl.k_norm.addr(), dl.kc.addr(), dl.vc.addr(),
                        self.n_head, self.n_head_kv, self.head_dim, pos0, cnt, !dl.no_rope, self.eps, self.rope_theta, self.ring,
                    )?;
                }
            }
            off += cnt;
        }
        self.pos += nt;
        Ok(())
    }

    /// Draft `k_eff` (`1..=block_size-1`) tokens following `anchor` at `self.pos`.
    /// Returns `(draft_toks, optional_q_dists)` where `q_dists` is populated when `temp > 0` and selector is active.
    pub fn draft_block(
        &mut self,
        d: &Dev,
        anchor: u32,
        k_eff: usize,
        embed_fn: impl Fn(u32, &mut [f32]),
        out_w: &Mat,
        smp: &mut Sampler,
    ) -> Result<(Vec<u32>, Option<Vec<Vec<(usize, f32)>>>)> {
        self.draft_block_coupled(d, anchor, k_eff, embed_fn, out_w, smp, None)
    }

    /// Like `draft_block`, optionally sharing the target's coupled Gumbel-max key at `target_pos`
    /// with Splash's `kDraftNoise = 0.5` damping factor so sampled proposals align with target draws.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_block_coupled(
        &mut self,
        d: &Dev,
        anchor: u32,
        k_eff: usize,
        embed_fn: impl Fn(u32, &mut [f32]),
        out_w: &Mat,
        smp: &mut Sampler,
        coupled: Option<(super::coupled::CoupledKey, u32)>,
    ) -> Result<(Vec<u32>, Option<Vec<Vec<(usize, f32)>>>)> {
        let k_eff = k_eff.min(self.block_size - 1);
        ensure!(k_eff > 0 && self.pos + k_eff + 1 <= self.kv_cap, "dflash draft out of range");
        let trace = std::env::var_os("STRATA_DFLASH_TRACE_JSONL").is_some()
            || self.scorer.is_some()
            || std::env::var_os("STRATA_DFLASH_CONTROLLER").is_some()
            || std::env::var_os("STRATA_DFLASH_TREE").is_some()
            || std::env::var_os("STRATA_DFLASH_SUFFIX_PROBE").is_some()
            || std::env::var("STRATA_DFLASH_LOOKUP").as_deref() == Ok("1");
        self.last_slots.clear();
        let draft_prof = std::env::var_os("STRATA_DFLASH_DRAFT_PROF").is_some();
        let t_draft0 = std::time::Instant::now();
        let b_len = k_eff + 1;
        // The checkpoint was trained with its 16-slot block. A shorter verify width can still run the full
        // block through the draft layers (the full-attention layer sees the future mask slots) and read only
        // the first `k_eff` proposals. Opt-in while measuring whether the extra draft work pays for itself.
        let pad_b = std::env::var("STRATA_DFLASH_PAD_B").ok().and_then(|v| v.parse::<usize>().ok())
            .map_or(b_len, |v| v.clamp(b_len, self.block_size))
            .min(self.kv_cap.saturating_sub(self.pos));
        let (ne, nh, nkv, hd, eps) = (self.n_embd, self.n_head, self.n_head_kv, self.head_dim, self.eps);
        let scale = 1.0 / (hd as f32).sqrt();
        let start = self.pos;
        let history = start.min(self.history);
        let kv_elem = if self.f16_kv { 2 } else { 4 };
        let offset = (kv_elem * ((start - history) % self.ring) * nkv * hd) as u64;

        let x_len = pad_b * ne;
        self.x_scratch.resize(x_len, 0.0);
        embed_fn(anchor, &mut self.x_scratch[..ne]);
        // The Q3_K_XL mask 999 row underflows to zero. The draft-only direction estimate is used for every sampler;
        // the target verifies every proposal, so it cannot change the output distribution.
        if let Some(proxy) = self.mask_proxy.as_ref() {
            self.mask_scratch.copy_from_slice(proxy);
        } else {
            embed_fn(self.mask_token_id, &mut self.mask_scratch);
        }
        for t in 1..pad_b {
            self.x_scratch[t * ne..(t + 1) * ne].copy_from_slice(&self.mask_scratch);
        }

        let b = &*d.parts[0].be;
        b.put(&self.x_scratch[..x_len], &self.x, 0)?;

        let head_rows = std::env::var("STRATA_DFLASH_HEAD_ROWS").ok()
            .and_then(|v| v.parse::<usize>().ok()).filter(|n| (1..=out_w.rows).contains(n)).unwrap_or(out_w.rows.min(131072)).min(self.vocab_limit);
        let use_sel = self.selector.as_ref().filter(|_| !self.no_selector);
        let greedy_short = smp.temp <= 0.0
            && std::env::var("STRATA_DFLASH_GREEDY_SHORT").as_deref() == Ok("1");
        let short_ok = use_sel.is_some() && k_eff == 1 && (smp.temp > 0.0 || greedy_short)
            && !self.head_short.is_empty()
            && std::env::var_os("STRATA_DFLASH_NO_SHORTLIST").is_none();

        let run_backbone = || -> Result<bool> {
            for dl in &self.layers {
                let nh16 = b.rms_norm_f16(self.x.addr(), ne, dl.attn_norm.addr(), self.h.addr(), ne,
                    self.f16a.addr(), ne, pad_b, eps)?;
                let (q_in, q_in16) = if let Some(cv) = &dl.attn_conv {
                    let xh = if nh16 { self.f16a.addr() } else { 0 };
                    Self::proj_use(d, &cv.proj, self.h.addr(), xh, self.conv_dyn.addr(), pad_b)?;
                    let c16 = b.dflash2_conv_f16(self.h.addr(), self.conv_dyn.addr(), cv.base.addr(), self.h2.addr(),
                        self.f16b.addr(), ne, self.conv_gs, self.conv_k, pad_b, 0)?;
                    (self.h2.addr(), if c16 { self.f16b.addr() } else { 0 })
                } else {
                    (self.h.addr(), if nh16 { self.f16a.addr() } else { 0 })
                };
                b.batch(&mut || {
                    Self::proj_use(d, &dl.wq, q_in, q_in16, self.q.addr(), pad_b)?;
                    Self::proj_use(d, &dl.wk, q_in, q_in16, self.k.addr(), pad_b)?;
                    Self::proj_use(d, &dl.wv, q_in, q_in16, self.v.addr(), pad_b)?;
                    Ok(())
                })?;
                if !b.dflash_qknorm_rope_ex(
                    self.q.addr(), self.k.addr(), self.v.addr(),
                    dl.q_norm.addr(), dl.k_norm.addr(), dl.kc.addr(), dl.vc.addr(),
                    nh, nkv, hd, start, pad_b, !dl.no_rope, eps, self.rope_theta, self.ring, self.f16_kv,
                )? {
                    b.dflash_qknorm_rope(
                        self.q.addr(), self.k.addr(), self.v.addr(),
                        dl.q_norm.addr(), dl.k_norm.addr(), dl.kc.addr(), dl.vc.addr(),
                        nh, nkv, hd, start, pad_b, !dl.no_rope, eps, self.rope_theta, self.ring,
                    )?;
                }
                let att16 = if self.f16_kv {
                    b.dflash_attn_sv_ex(
                        self.q.addr(), dl.kc.addr() + offset, dl.vc.addr() + offset, self.att.addr(), self.f16a.addr(),
                        nh, nkv, hd, history, pad_b, self.swa_window, dl.swa, scale, true, self.causal,
                    )?
                } else {
                    b.dflash_attn_f16(
                        self.q.addr(), dl.kc.addr() + offset, dl.vc.addr() + offset, self.att.addr(), self.f16a.addr(),
                        nh, nkv, hd, history, pad_b, self.swa_window, dl.swa, scale,
                    )?
                };
                ensure!(!self.causal || att16, "causal draft attention unavailable");
                Self::proj_use(d, &dl.wo, self.att.addr(), if att16 { self.f16a.addr() } else { 0 }, self.tmp.addr(), pad_b)?;
                if let Some(cv) = &dl.attn_conv {
                    b.dflash2_conv_add(self.tmp.addr(), self.conv_dyn.addr(), cv.base.addr(), self.x.addr(), self.x.addr(), ne, self.conv_gs, self.conv_k, pad_b)?;
                } else {
                    b.add(self.x.addr(), self.tmp.addr(), pad_b * ne)?;
                }

                let nh16 = b.rms_norm_f16(self.x.addr(), ne, dl.ffn_norm.addr(), self.h.addr(), ne,
                    self.f16a.addr(), ne, pad_b, eps)?;
                let (m_in, m_in16) = if let Some(cv) = &dl.mlp_conv {
                    let xh = if nh16 { self.f16a.addr() } else { 0 };
                    Self::proj_use(d, &cv.proj, self.h.addr(), xh, self.conv_dyn.addr(), pad_b)?;
                    let c16 = b.dflash2_conv_f16(self.h.addr(), self.conv_dyn.addr(), cv.base.addr(), self.h2.addr(),
                        self.f16b.addr(), ne, self.conv_gs, self.conv_k, pad_b, 0)?;
                    (self.h2.addr(), if c16 { self.f16b.addr() } else { 0 })
                } else {
                    (self.h.addr(), if nh16 { self.f16a.addr() } else { 0 })
                };
                b.batch(&mut || {
                    Self::proj_use(d, &dl.gate, m_in, m_in16, self.ge.addr(), pad_b)?;
                    Self::proj_use(d, &dl.up, m_in, m_in16, self.ue.addr(), pad_b)?;
                    Ok(())
                })?;
                let ge16 = b.swiglu_f16(self.ge.addr(), self.ue.addr(), self.f16a.addr(), pad_b * self.n_ff)?;
                Self::proj_use(d, &dl.down, self.ge.addr(), if ge16 { self.f16a.addr() } else { 0 }, self.tmp.addr(), pad_b)?;
                if let Some(cv) = &dl.mlp_conv {
                    b.dflash2_conv_add(self.tmp.addr(), self.conv_dyn.addr(), cv.base.addr(), self.x.addr(), self.x.addr(), ne, self.conv_gs, self.conv_k, pad_b)?;
                } else {
                    b.add(self.x.addr(), self.tmp.addr(), pad_b * ne)?;
                }
            }
            let x_draft = self.x.addr() + (4 * ne) as u64;
            b.rms_norm_f16(x_draft, ne, self.out_norm.addr(), self.h.addr(), ne,
                self.f16a.addr(), ne, k_eff, eps)
        };

        let mut short_n: Option<usize> = None;
        let mut hproj_enqueued = false;
        let out16 = run_backbone()?;
        if draft_prof { let _ = b.sync(); }
        let t_backbone = std::time::Instant::now();
        if short_ok {
            let p = &d.parts[0];
            let (owned, ts) = d.tensors(p, &[&[*out_w][..]]).context("dflash: tensor lookup failed")?;
            let w = &ts[0];
            let row_bytes = out_w.ty.row_bytes(out_w.cols as u64) as usize;
            let cache_try = w.ty == GgmlType::Q5K && !w.soa && out_w.cols.is_multiple_of(256) && out_w.scale == 1.0
                && std::env::var_os("STRATA_DFLASH_NO_HEADCACHE").is_none();
            let mut ok = false;
            if cache_try {
                let need = 16384usize.saturating_mul(row_bytes);
                if self.head_cache.as_ref().is_none_or(|c| c.len() < need) {
                    if let Ok(c) = p.be.alloc(need) { self.head_cache = Some(c); self.head_cached.clear(); }
                }
                if let Some(cache_ref) = self.head_cache.clone() {
                    let cached_n = self.head_cached.len();
                    let append = cached_n > 0 && self.head_short.len() > cached_n
                        && self.head_short[..cached_n] == self.head_cached[..];
                    let start = if append { cached_n } else { 0 };
                    let new_ids = &self.head_short[start..];
                    if !new_ids.is_empty() {
                        let mut raw = Vec::with_capacity(4 * new_ids.len());
                        for id in new_ids { raw.extend_from_slice(&id.to_le_bytes()); }
                        b.put(&raw, &self.head_ids, 0)?;
                    }
                    let copied = new_ids.is_empty() || p.be.q5k_gather_copy(w.ptr, cache_ref.addr(), self.head_ids.addr(),
                        new_ids.len(), row_bytes, start).unwrap_or(false);
                    if copied {
                        if start == 0 { self.head_cached.clear(); }
                        self.head_cached.extend_from_slice(new_ids);
                        let n = self.head_short.len();
                        let view = GpuTensor::new(out_w.ty, n, out_w.cols,
                            Buf::new(cache_ref.addr(), n * row_bytes, cache_ref)).with_scale(out_w.scale);
                        ok = p.be.gemv(&view, self.h.addr(), self.logits.addr()).is_ok();
                    }
                }
            }
            if !ok {
                let mut raw = Vec::with_capacity(4 * self.head_short.len());
                for id in &self.head_short { raw.extend_from_slice(&id.to_le_bytes()); }
                b.put(&raw, &self.head_ids, 0)?;
                ok = p.be.gemv_q5k_rows(w, self.head_ids.addr(), self.head_short.len(), self.h.addr(), self.logits.addr(), out_w.scale)?;
            }
            drop(owned);
            if ok {
                if let Some(sel) = use_sel {
                    Self::proj_use(d, &sel.hidden_proj, self.h.addr(), if out16 { self.f16a.addr() } else { 0 }, self.h_proj.addr(), k_eff)?;
                    hproj_enqueued = true;
                }
                short_n = Some(self.head_short.len());
            }
        }
        if short_n.is_none() {
            let head = Mat {
                rows: head_rows,
                data: &out_w.data[..head_rows * out_w.ty.row_bytes(out_w.cols as u64)],
                ..*out_w
            };
            let h16 = if out16 { self.f16a.addr() } else { 0 };
            if let Some(sel) = use_sel {
                b.batch(&mut || {
                    Self::proj_use(d, &head, self.h.addr(), h16, self.logits.addr(), k_eff)?;
                    Self::proj_use(d, &sel.hidden_proj, self.h.addr(), h16, self.h_proj.addr(), k_eff)?;
                    Ok(())
                })?;
                hproj_enqueued = true;
            } else {
                Self::proj_use(d, &head, self.h.addr(), h16, self.logits.addr(), k_eff)?;
            }
        }
        if draft_prof { let _ = b.sync(); }
        let t_head = std::time::Instant::now();

        if let Some(sel) = use_sel {
            if !hproj_enqueued {
                Self::proj_use(d, &sel.hidden_proj, self.h.addr(), if out16 { self.f16a.addr() } else { 0 }, self.h_proj.addr(), k_eff)?;
                if draft_prof { let _ = b.sync(); }
            }
            let t_hproj = std::time::Instant::now();
            let host_k = std::env::var("STRATA_DFLASH_HOST_TOPK").ok().and_then(|v| v.parse::<usize>().ok());
            let (topk, k_top) = if let Some(n) = short_n {
                let k_top = sel.top_k.min(n);
                let raw = b.topk_rows(self.logits.addr(), n, 1, k_top)?
                    .context("dflash: GPU shortlist topk_rows returned None")?;
                let out = raw.into_iter().map(|(i, v)| (self.head_short[i as usize], v)).collect();
                (out, k_top)
            } else if let Some(k) = host_k {
                let k_top = k.clamp(1, head_rows);
                let logits = b.get::<f32>(&self.logits, 0, k_eff * head_rows)?;
                let mut out = Vec::with_capacity(k_eff * k_top);
                for row_i in 0..k_eff {
                    let row = &logits[row_i * head_rows..(row_i + 1) * head_rows];
                    let mut ids: Vec<u32> = (0..head_rows as u32).collect();
                    let cmp = |&a: &u32, &b: &u32| row[b as usize].total_cmp(&row[a as usize]).then(a.cmp(&b));
                    if k_top < head_rows {
                        ids.select_nth_unstable_by(k_top - 1, cmp);
                        ids.truncate(k_top);
                    }
                    ids.sort_unstable_by(cmp);
                    out.extend(ids.into_iter().map(|id| (id, row[id as usize])));
                }
                (out, k_top)
            } else {
                let k_top = sel.top_k.min(head_rows);
                let topk = b.topk_rows(self.logits.addr(), head_rows, k_eff, k_top)?
                    .context("dflash: GPU topk_rows returned None")?;
                (topk, k_top)
            };
            let h_proj_vec;
            let h_proj: &[f32] = if host_k.is_none() {
                if let Some(ptr) = self.h_proj_host {
                    unsafe { std::slice::from_raw_parts(ptr as *const f32, k_eff * sel.rank) }
                } else {
                    h_proj_vec = b.get::<f32>(&self.h_proj, 0, k_eff * sel.rank)?;
                    &h_proj_vec
                }
            } else {
                h_proj_vec = b.get::<f32>(&self.h_proj, 0, k_eff * sel.rank)?;
                &h_proj_vec
            };
            let t_topk_get = std::time::Instant::now();
            let mut trace_slots = Vec::new();
            let (toks, qdists) = Self::select_path_topk(
                sel, anchor, k_eff, &topk, k_top, h_proj, smp, coupled,
                &mut self.sel_pred_scratch, &mut self.sel_succ_scratch,
                &mut self.sel_q_scratch, &mut self.sel_scores_scratch,
                &mut trace_slots, trace, self.scorer.as_ref(),
            )?;
            if trace { self.last_slots = trace_slots; }
            if draft_prof {
                let t_sel = std::time::Instant::now();
                eprintln!(
                    "draft_prof backbone={:.2}ms head={:.2}ms hproj={:.2}ms topk_get={:.2}ms selector={:.2}ms total={:.2}ms",
                    (t_backbone - t_draft0).as_secs_f64() * 1e3,
                    (t_head - t_backbone).as_secs_f64() * 1e3,
                    (t_hproj - t_head).as_secs_f64() * 1e3,
                    (t_topk_get - t_hproj).as_secs_f64() * 1e3,
                    (t_sel - t_topk_get).as_secs_f64() * 1e3,
                    (t_sel - t_draft0).as_secs_f64() * 1e3,
                );
            }
            let deterministic = std::env::var("STRATA_DFLASH_Q_MODE").is_ok_and(|m| m == "argmax");
            Ok((toks, if smp.temp > 0.0 && !deterministic { Some(qdists) } else { None }))
        } else {
            let topk = b.topk_rows(self.logits.addr(), head_rows, k_eff, 1)?
                .context("dflash: GPU topk_rows returned None")?;
            if trace {
                self.last_slots = topk.iter().map(|&(id, score)| DraftSlot {
                    cands: vec![(id, score, score)], chosen: id,
                }).collect();
            }
            let toks = topk.iter().map(|&(id, _)| id).collect();
            Ok((toks, None))
        }
    }

    fn select_path_topk(
        sel: &DfSelector<'_>,
        anchor: u32,
        k_eff: usize,
        topk: &[(u32, f32)],
        k_top: usize,
        h_proj: &[f32],
        smp: &mut Sampler,
        coupled: Option<(super::coupled::CoupledKey, u32)>,
        pred_vec: &mut Vec<f32>,
        succ_vec: &mut Vec<f32>,
        q_vec: &mut Vec<f32>,
        scores: &mut Vec<f32>,
        slots: &mut Vec<DraftSlot>,
        trace: bool,
        scorer: Option<&super::controller::DfScorer>,
    ) -> Result<(Vec<u32>, Vec<Vec<(usize, f32)>>)> {
        let rank = sel.rank;
        let rb = sel.pred_ty.row_bytes(rank as u64);
        let sb = sel.succ_ty.row_bytes(rank as u64);
        // The selector adjusts proposal logits only; the target still verifies every selected token.
        let gain = std::env::var("STRATA_DFLASH_SELECTOR_GAIN").ok()
            .and_then(|v| v.parse::<f32>().ok()).filter(|v| (0.0..=4.0).contains(v)).unwrap_or(1.0);
        // Proposal distribution q for sampled requests. Defaults to the sampler's min-p-filtered draft
        // distribution (`minp`, scale 1); `softmax` with a scale is an opt-in calibration (neutral across
        // three prompts x three seeds: 49.5% vs 50.1% accepted), and the target rejection sampler keeps
        // the output distribution exact for any q.
        let q_scale = std::env::var("STRATA_DFLASH_Q_SCALE").ok()
            .and_then(|v| v.parse::<f32>().ok()).filter(|v| v.is_finite() && (0.05..=20.0).contains(v)).unwrap_or(1.0);
        let q_mode = std::env::var("STRATA_DFLASH_Q_MODE").unwrap_or_else(|_| "minp".to_owned());
        let mut pred = anchor;
        pred_vec.resize(rank, 0.0);
        succ_vec.resize(rank, 0.0);
        q_vec.resize(rank, 0.0);
        scores.resize(k_top, 0.0);
        let mut toks = Vec::with_capacity(k_eff);
        let mut qdists = Vec::new();
        let mut cum_top = 1.0f32;
        for pos in 0..k_eff {
            let cands = &topk[pos * k_top..(pos + 1) * k_top];
            let poff = pred as usize * rb;
            if poff + rb <= sel.pred_data.len() {
                crate::quant::dequant_row(sel.pred_ty, &sel.pred_data[poff..poff + rb], pred_vec);
            } else {
                pred_vec.fill(0.0);
            }
            let hp = &h_proj[pos * rank..(pos + 1) * rank];
            for r in 0..rank { q_vec[r] = pred_vec[r] * hp[r]; }
            let mut best_i = 0usize;
            let mut best_s = f32::NEG_INFINITY;
            for (j, &(idx, u)) in cands.iter().enumerate() {
                let soff = idx as usize * sb;
                if soff + sb <= sel.succ_data.len() {
                    crate::quant::dequant_row(sel.succ_ty, &sel.succ_data[soff..soff + sb], succ_vec);
                } else {
                    succ_vec.fill(0.0);
                }
                let mut dot = 0.0f32;
                for r in 0..rank { dot += q_vec[r] * succ_vec[r]; }
                let s = u + gain * dot;
                scores[j] = s;
                if s > best_s { best_s = s; best_i = j; }
            }
            if std::env::var_os("STRATA_DFLASH_RANKS").is_some() && smp.temp <= 0.0 {
                let mut order: Vec<_> = (0..k_top).collect();
                order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
                let ids: Vec<_> = order.iter().map(|&i| cands[i].0).collect();
                eprintln!("df_rank pos={pos} raw={} ids={ids:?}", cands[0].0);
            }
            // Optional learned candidate scorer: re-rank greedy proposals using the 16-feature
            // MLP trained on recorded trace rounds. The target still verifies every token.
            let choose_i = if let (Some(sc), true) = (scorer, smp.temp <= 0.0) {
                let n = cands.len();
                let adj_max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let raw_max = cands.iter().map(|&(_, u)| u).fold(f32::NEG_INFINITY, f32::max);
                let mut exp_adj: Vec<f32> = scores.iter().map(|&s| (s - adj_max).exp()).collect();
                let sum_adj: f32 = exp_adj.iter().sum();
                let inv_adj = if sum_adj > 1e-20 { 1.0 / sum_adj } else { 0.0 };
                for p in &mut exp_adj { *p *= inv_adj; }
                let mut exp_raw: Vec<f32> = cands.iter().map(|&(_, u)| (u - raw_max).exp()).collect();
                let sum_raw: f32 = exp_raw.iter().sum();
                let inv_raw = if sum_raw > 1e-20 { 1.0 / sum_raw } else { 0.0 };
                for p in &mut exp_raw { *p *= inv_raw; }
                let top_adj = exp_adj[best_i].max(1e-9);
                let denom_rank = (n.saturating_sub(1)).max(1) as f32;
                let mut pick = best_i;
                let mut best_p = f32::NEG_INFINITY;
                for (j, &(idx, raw)) in cands.iter().enumerate() {
                    let rank_adj = scores.iter().enumerate().filter(|&(k, &s)| s > scores[j] || (s == scores[j] && k < j)).count();
                    let rank_raw = cands.iter().enumerate().filter(|&(k, &(_, u))| u > raw || (u == raw && k < j)).count();
                    let x = [
                        exp_adj[j],
                        exp_raw[j],
                        exp_adj[j].max(1e-9).ln(),
                        (scores[j] - adj_max).clamp(-60.0, 0.0),
                        (raw - raw_max).clamp(-60.0, 0.0),
                        rank_adj as f32 / denom_rank,
                        rank_raw as f32 / denom_rank,
                        f32::from(j == best_i),
                        pos as f32 / 15.0,
                        cum_top,
                        top_adj,
                        (scores[j] - raw).clamp(-60.0, 60.0),
                        f32::from(idx == anchor),
                        f32::from(idx == pred),
                        n as f32 / 32.0,
                        (exp_adj[j] / top_adj).min(1e6),
                    ];
                    let p = sc.prob(&x);
                    if p > best_p || (p == best_p && j == best_i) { best_p = p; pick = j; }
                }
                cum_top *= exp_adj[best_i].max(1e-9);
                pick
            } else { best_i };
            if trace {
                let mut cands_v = Vec::with_capacity(cands.len());
                for (j, &(idx, raw)) in cands.iter().enumerate() {
                    cands_v.push((idx, scores[j], raw));
                }
                slots.push(DraftSlot { cands: cands_v, chosen: 0 });
            }
            if let Some((ck, target_pos)) = coupled.filter(|_| smp.temp > 0.0) {
                // Splash's `sampling.metal` (`kDraftNoise = 0.5`): share the target's exact Gumbel key
                // with 0.5 damping on draft logits because draft scores deviate from the target's.
                // Exactness is preserved by target-side coupled Gumbel-max verification.
                let draft_noise = std::env::var("STRATA_DFLASH_COUPLED_NOISE").ok()
                    .and_then(|v| v.parse::<f32>().ok())
                    .filter(|v| v.is_finite() && (0.0..=2.0).contains(v))
                    .unwrap_or(0.5);
                let inv_t = 1.0 / smp.temp;
                let gpos = target_pos.wrapping_add(pos as u32);
                let mut best_c = 0usize;
                let mut best_g = f32::NEG_INFINITY;
                for (j, &(idx, _)) in cands.iter().enumerate() {
                    let gs = scores[j] * inv_t + draft_noise * ck.gumbel(gpos, idx);
                    if gs > best_g || (gs == best_g && idx < cands[best_c].0) {
                        best_g = gs;
                        best_c = j;
                    }
                }
                pred = cands[best_c].0;
                toks.push(pred);
            } else if smp.temp <= 0.0 || q_mode == "argmax" {
                pred = cands[choose_i].0;
                toks.push(pred);
            } else {
                let (loc_i, q_local) = if q_mode == "softmax" {
                    smp.draft_dist_softmax(&scores, q_scale)?
                } else {
                    smp.draft_dist_scaled(&scores, q_scale)?
                };
                pred = cands[loc_i as usize].0;
                toks.push(pred);
                let q_mapped = q_local.into_iter().map(|(j, p)| (cands[j].0 as usize, p)).collect();
                qdists.push(q_mapped);
            }
            if trace {
                slots.last_mut().unwrap().chosen = pred;
            }
        }
        Ok((toks, qdists))
    }
}
