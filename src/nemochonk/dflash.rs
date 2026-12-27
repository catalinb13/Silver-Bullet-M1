//! GPU-accelerated DFlash2 parallel block-diffusion drafter for NemoChonk (`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`).
//! Runs directly on NemoChonk's Vulkan device, reusing target `tok_embd` and `out_w` (`output.weight`) with zero duplication.
//! Supports `no_rope_layers`, per-layer sliding-window bidirectional attention, `GroupedDynamicCausalConv`, and `CandidateSelector`.
use crate::backend::Buf;
use crate::deepseek::mat::{Mat, dev::{self, Dev}};
use crate::gguf::Gguf;
use crate::ops::Sampler;
use crate::quant::GgmlType;
use anyhow::{Context, Result, ensure};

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
    kc: Buf, // [kv_cap, n_head_kv, head_dim] f32
    vc: Buf, // [kv_cap, n_head_kv, head_dim] f32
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

pub struct NemoDFlash<'a> {
    pub block_size: usize,
    pub mask_token_id: u32,
    mask_proxy: Option<Vec<f32>>,
    pub target_layers: Vec<usize>,
    pub kv_cap: usize,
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
    tq: Buf,
    max_commit: usize,
    no_selector: bool,
    qdq: bool,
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

impl<'a> NemoDFlash<'a> {
    pub fn load(g: &'a Gguf, target_n_embd: usize, target_n_vocab: usize, kv_cap: usize) -> Result<Self> {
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
        ensure!(n_head % n_head_kv == 0 && n_head * head_dim == n_embd, "bad dflash attention shape");

        let target_layers: Vec<usize> = g.get("dflash.target_layers")
            .context("dflash: missing dflash.target_layers")?
            .as_arr()
            .context("dflash.target_layers is not an array")?
            .iter()
            .map(|v| v.as_u64().context("bad target layer id").map(|x| x as usize))
            .collect::<Result<_>>()?;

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
        let hidden_norm = up_f32(&d, &vec_f32(g, "dflash.hidden_norm.weight")?, "hidden_norm")?;
        let out_norm = up_f32(&d, &vec_f32(g, "dflash.norm.weight")?, "norm")?;

        let kv_dim = n_head_kv * head_dim;
        let max_commit = 512usize;
        let mut layers = Vec::with_capacity(n_layer);
        for il in 0..n_layer {
            let attn_norm = up_f32(&d, &vec_f32(g, &format!("dflash.blk.{il}.attn_norm.weight"))?, "attn_norm")?;
            let ffn_norm = up_f32(&d, &vec_f32(g, &format!("dflash.blk.{il}.ffn_norm.weight"))?, "ffn_norm")?;
            let q_norm = up_f32(&d, &vec_f32(g, &format!("dflash.blk.{il}.attn_q_norm.weight"))?, "q_norm")?;
            let k_norm = up_f32(&d, &vec_f32(g, &format!("dflash.blk.{il}.attn_k_norm.weight"))?, "k_norm")?;
            let wq = load_dev(g, &mut d, &format!("dflash.blk.{il}.attn_q.weight"))?;
            let wk = load_dev(g, &mut d, &format!("dflash.blk.{il}.attn_k.weight"))?;
            let wv = load_dev(g, &mut d, &format!("dflash.blk.{il}.attn_v.weight"))?;
            let wo = load_dev(g, &mut d, &format!("dflash.blk.{il}.attn_output.weight"))?;
            let gate = load_dev(g, &mut d, &format!("dflash.blk.{il}.ffn_gate.weight"))?;
            let up = load_dev(g, &mut d, &format!("dflash.blk.{il}.ffn_up.weight"))?;
            let down = load_dev(g, &mut d, &format!("dflash.blk.{il}.ffn_down.weight"))?;
            let (attn_conv, mlp_conv) = if conv_k > 0 {
                let ab = up_f32(&d, &vec_f32(g, &format!("dflash.blk.{il}.attn_conv_base.weight"))?, "attn_conv_base")?;
                let ap = load_dev(g, &mut d, &format!("dflash.blk.{il}.attn_conv_proj.weight"))?;
                let mb = up_f32(&d, &vec_f32(g, &format!("dflash.blk.{il}.mlp_conv_base.weight"))?, "mlp_conv_base")?;
                let mp = load_dev(g, &mut d, &format!("dflash.blk.{il}.mlp_conv_proj.weight"))?;
                (Some(DfConv { base: ab, proj: ap }), Some(DfConv { base: mb, proj: mp }))
            } else {
                (None, None)
            };
            let b = &*d.parts[0].be;
            let kc = b.alloc(4 * kv_cap * kv_dim)?;
            let vc = b.alloc(4 * kv_cap * kv_dim)?;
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
        let h_proj = b.alloc(4 * (max_b - 1) * sel_r)?;
        // fp8-E4M3 QDQ copy of the concatenated tap rows that `fc` projects.
        let tq = b.alloc(4 * max_commit * fc.cols)?;
        d.drop_repack_tmp();

        crate::say!(
            "nemochonk dflash2: loaded {} layers, block={block_size}, mask={mask_token_id}, taps={target_layers:?}, no_rope={no_rope_pat:?}, swa={swa_pat:?}, conv_k={conv_k}, sel_rank={selector_rank}/top{selector_top_k}, kv_cap={kv_cap}",
            n_layer
        );
        Ok(Self {
            block_size, mask_token_id, mask_proxy: None, target_layers, kv_cap, pos: 0,
            n_embd, n_ff, n_head, n_head_kv, head_dim, eps, rope_theta,
            conv_k, conv_gs, swa_window, fc, hidden_norm, out_norm, layers, selector,
            x, h, h2, q, k, v, att, tmp, ge, ue, conv_dyn, th, logits, h_proj, tq, max_commit,
            no_selector: std::env::var_os("STRATA_DFLASH_NO_SELECTOR").is_some(),
            qdq: std::env::var_os("STRATA_DFLASH_NO_FP8_QDQ").is_none(),
        })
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

    fn proj(d: &Dev, m: &Mat, x: u64, y: u64, nt: usize) -> Result<()> {
        let p = &d.parts[0];
        let (owned, ts) = d.tensors(p, &[&[*m][..]]).context("dflash: tensor lookup failed")?;
        if nt == 1 {
            p.be.gemv(&ts[0], x, y)?;
        } else if nt <= 16 {
            p.be.gemvn(&ts[0], x, m.cols, y, m.rows, nt)?;
        } else {
            p.be.gemm_dense(&ts[0], nt, x, m.cols, y, m.rows, 0)?;
        }
        drop(owned);
        Ok(())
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
            // The drafter's `fc` was trained on per-token fp8-E4M3 QDQ'd tap rows (tessera dflash2_fuse).
            let src = if self.qdq {
                b.dflash_fp8_qdq(src, self.tq.addr(), cnt, self.fc.cols)?;
                self.tq.addr()
            } else { src };
            Self::proj(d, &self.fc, src, self.th.addr(), cnt)?;
            b.rms_norm(self.th.addr(), self.n_embd, self.hidden_norm.addr(), self.th.addr(), self.n_embd, self.n_embd, cnt, self.eps)?;
            let pos0 = self.pos + off;
            for dl in &self.layers {
                Self::proj(d, &dl.wk, self.th.addr(), self.k.addr(), cnt)?;
                Self::proj(d, &dl.wv, self.th.addr(), self.v.addr(), cnt)?;
                b.dflash_qknorm_rope(
                    0, self.k.addr(), self.v.addr(), 0, dl.k_norm.addr(), dl.kc.addr(), dl.vc.addr(),
                    self.n_head, self.n_head_kv, self.head_dim, pos0, cnt, !dl.no_rope, self.eps, self.rope_theta,
                )?;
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
        let k_eff = k_eff.min(self.block_size - 1);
        ensure!(k_eff > 0 && self.pos + k_eff + 1 <= self.kv_cap, "dflash draft out of range");
        let b_len = k_eff + 1;
        let (ne, nh, nkv, hd, eps) = (self.n_embd, self.n_head, self.n_head_kv, self.head_dim, self.eps);
        let scale = 1.0 / (hd as f32).sqrt();
        let start = self.pos;

        let mut x_host = vec![0f32; b_len * ne];
        embed_fn(anchor, &mut x_host[..ne]);
        let mut mask_emb = vec![0f32; ne];
        if let Some(proxy) = self.mask_proxy.as_ref().filter(|_| smp.temp <= 0.0) {
            mask_emb.copy_from_slice(proxy);
        } else {
            embed_fn(self.mask_token_id, &mut mask_emb);
        }
        for t in 1..b_len {
            x_host[t * ne..(t + 1) * ne].copy_from_slice(&mask_emb);
        }

        let b = &*d.parts[0].be;
        b.put(&x_host, &self.x, 0)?;

        for dl in &self.layers {
            // 1. Attention norm + optional conv prepare
            b.rms_norm(self.x.addr(), ne, dl.attn_norm.addr(), self.h.addr(), ne, ne, b_len, eps)?;
            let q_in = if let Some(cv) = &dl.attn_conv {
                Self::proj(d, &cv.proj, self.h.addr(), self.conv_dyn.addr(), b_len)?;
                b.dflash2_conv(self.h.addr(), self.conv_dyn.addr(), cv.base.addr(), self.h2.addr(), ne, self.conv_gs, self.conv_k, b_len, 0)?;
                self.h2.addr()
            } else {
                self.h.addr()
            };
            Self::proj(d, &dl.wq, q_in, self.q.addr(), b_len)?;
            Self::proj(d, &dl.wk, q_in, self.k.addr(), b_len)?;
            Self::proj(d, &dl.wv, q_in, self.v.addr(), b_len)?;
            b.dflash_qknorm_rope(
                self.q.addr(), self.k.addr(), self.v.addr(),
                dl.q_norm.addr(), dl.k_norm.addr(), dl.kc.addr(), dl.vc.addr(),
                nh, nkv, hd, start, b_len, !dl.no_rope, eps, self.rope_theta,
            )?;
            b.dflash_attn(
                self.q.addr(), dl.kc.addr(), dl.vc.addr(), self.att.addr(),
                nh, nkv, hd, start, b_len, self.swa_window, dl.swa, scale,
            )?;
            Self::proj(d, &dl.wo, self.att.addr(), self.tmp.addr(), b_len)?;
            let attn_out = if let Some(cv) = &dl.attn_conv {
                b.dflash2_conv(self.tmp.addr(), self.conv_dyn.addr(), cv.base.addr(), self.h2.addr(), ne, self.conv_gs, self.conv_k, b_len, 1)?;
                self.h2.addr()
            } else {
                self.tmp.addr()
            };
            b.add(self.x.addr(), attn_out, b_len * ne)?;

            // 2. FFN norm + optional conv prepare + SwiGLU + conv finish
            b.rms_norm(self.x.addr(), ne, dl.ffn_norm.addr(), self.h.addr(), ne, ne, b_len, eps)?;
            let m_in = if let Some(cv) = &dl.mlp_conv {
                Self::proj(d, &cv.proj, self.h.addr(), self.conv_dyn.addr(), b_len)?;
                b.dflash2_conv(self.h.addr(), self.conv_dyn.addr(), cv.base.addr(), self.h2.addr(), ne, self.conv_gs, self.conv_k, b_len, 0)?;
                self.h2.addr()
            } else {
                self.h.addr()
            };
            Self::proj(d, &dl.gate, m_in, self.ge.addr(), b_len)?;
            Self::proj(d, &dl.up, m_in, self.ue.addr(), b_len)?;
            b.swiglu(self.ge.addr(), self.ue.addr(), b_len * self.n_ff)?;
            Self::proj(d, &dl.down, self.ge.addr(), self.tmp.addr(), b_len)?;
            let ffn_out = if let Some(cv) = &dl.mlp_conv {
                b.dflash2_conv(self.tmp.addr(), self.conv_dyn.addr(), cv.base.addr(), self.h2.addr(), ne, self.conv_gs, self.conv_k, b_len, 1)?;
                self.h2.addr()
            } else {
                self.tmp.addr()
            };
            b.add(self.x.addr(), ffn_out, b_len * ne)?;
        }

        // 3. Final norm + shared target lm_head on slots [1..b_len]
        let x_draft = self.x.addr() + (4 * ne) as u64;
        b.rms_norm(x_draft, ne, self.out_norm.addr(), self.h.addr(), ne, ne, k_eff, eps)?;
        Self::proj(d, out_w, self.h.addr(), self.logits.addr(), k_eff)?;

        let use_sel = self.selector.as_ref().filter(|_| !self.no_selector);
        if let Some(sel) = use_sel {
            Self::proj(d, &sel.hidden_proj, self.h.addr(), self.h_proj.addr(), k_eff)?;
            let k_top = sel.top_k.min(out_w.rows);
            let topk = b.topk_rows(self.logits.addr(), out_w.rows, k_eff, k_top)?
                .context("dflash: GPU topk_rows returned None")?;
            let h_proj = b.get::<f32>(&self.h_proj, 0, k_eff * sel.rank)?;
            let (toks, qdists) = Self::select_path_topk(sel, anchor, k_eff, &topk, k_top, &h_proj, smp)?;
            Ok((toks, if smp.temp > 0.0 { Some(qdists) } else { None }))
        } else {
            let topk = b.topk_rows(self.logits.addr(), out_w.rows, k_eff, 1)?
                .context("dflash: GPU topk_rows returned None")?;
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
    ) -> Result<(Vec<u32>, Vec<Vec<(usize, f32)>>)> {
        let rank = sel.rank;
        let rb = sel.pred_ty.row_bytes(rank as u64);
        let sb = sel.succ_ty.row_bytes(rank as u64);
        // Greedy proposals only. The target still verifies each selected token.
        let gain = if smp.temp <= 0.0 {
            std::env::var("STRATA_DFLASH_SELECTOR_GAIN").ok()
                .and_then(|v| v.parse::<f32>().ok()).filter(|v| (0.0..=4.0).contains(v)).unwrap_or(1.0)
        } else { 1.0 };
        let mut pred = anchor;
        let mut pred_vec = vec![0f32; rank];
        let mut succ_vec = vec![0f32; rank];
        let mut q_vec = vec![0f32; rank];
        let mut scores = vec![0f32; k_top];
        let mut toks = Vec::with_capacity(k_eff);
        let mut qdists = Vec::new();
        for pos in 0..k_eff {
            let cands = &topk[pos * k_top..(pos + 1) * k_top];
            let poff = pred as usize * rb;
            if poff + rb <= sel.pred_data.len() {
                crate::quant::dequant_row(sel.pred_ty, &sel.pred_data[poff..poff + rb], &mut pred_vec);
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
                    crate::quant::dequant_row(sel.succ_ty, &sel.succ_data[soff..soff + sb], &mut succ_vec);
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
            if smp.temp <= 0.0 {
                pred = cands[best_i].0;
                toks.push(pred);
            } else {
                let (loc_i, q_local) = smp.draft_dist(&scores)?;
                pred = cands[loc_i as usize].0;
                toks.push(pred);
                let q_mapped = q_local.into_iter().map(|(j, p)| (cands[j].0 as usize, p)).collect();
                qdists.push(q_mapped);
            }
        }
        Ok((toks, qdists))
    }
}
