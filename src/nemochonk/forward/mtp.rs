//! The NemoChonk MTP head (llama.cpp `graph::build_mtp`): one attention layer and MoE FFN per draft.
//! A trunk row joins the embedding of the next token through `eh_proj`, runs the head with its own
//! K/V/indexer cache and guesses the token after the next one. The pair is checked by feeding the
//! trunk both tokens together; a rejected draft rolls back to the state after the first token.
use super::*;

/// Weights and cache of the head, a layer index after the trunk's last.
pub(super) struct Head<'a> {
    /// Attention and MoE FFN of the head, with no stream weights (`Hc` empty).
    pub(super) layer: Layer<'a>,
    eh_proj: Mat<'a>,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    shared_norm: Vec<f32>,
    kv: Kv,
    /// Rows in `kv`: the head has run positions `0..done`.
    done: usize,
    /// Trunk rows of positions `done..` (the last fed token's is the last).
    hs: Vec<Vec<f32>>,
    snap: Option<Snap>,
    /// The head before the last `draft`, until the trunk is fed (`head_undo`).
    undo: Option<HeadAt>,
    /// Whether the head state matches the trunk (false after a cache restore).
    pub(super) active: bool,
    /// Drafts checked and accepted.
    pub drafts: (usize, usize),
    /// Trunk tokens seen before drafting starts (`STRATA_NEMO_MTP_MIN_CTX`, default 0).
    min_ctx: usize,
    /// The least probability of a draft worth checking (`STRATA_NEMO_MTP_MIN_P`).
    min_p: Option<f32>,
    /// Heap bytes of MXFP8 repacks the head's `Mat`s point into.
    _repacked: Vec<Box<[u8]>>,
}

/// The trunk after the first token of a `verify`: its position and, on the host path, the state to restore.
struct Snap {
    p: usize,
    dev: bool,
    rec: Option<Vec<Rec>>,
    kv: Option<Vec<Kv>>,
}

/// Where the head stands: the rows it has run and its pending trunk rows (`Head::done`, `Head::hs`).
#[derive(Clone)]
struct HeadAt { done: usize, hs: Vec<Vec<f32>> }

impl Head<'_> {
    pub(super) fn reset(&mut self) {
        self.kv = Kv::default();
        (self.done, self.snap, self.undo) = (0, None, None);
        self.hs.clear();
    }

    pub(super) fn deactivate(&mut self) {
        self.active = false;
        self.snap = None;
        self.undo = None;
        self.hs.clear();
    }
}

/// Dense head weight: load from the file and upload to the card, without the trunk's mandatory load-time gate
/// (its wait can stall for many seconds while the trunk already filled RAM; a refused upload stays on the host).
fn load_head<'a>(g: &'a Gguf, name: &str, packs: &std::cell::RefCell<Packs>) -> Result<Mat<'a>> {
    let mut m = Mat::load_host(g, name)?;
    let src = m.data;
    let device_backend = crate::deepseek::mat::dev_info().map(|(backend, ..)| backend);
    let repack_eligible = fp8_repack_eligible(name, &m);
    let heap = if repack_eligible && let Some(b) = repack_fp8(name, &m) {
        let mut p = packs.borrow_mut();
        (p.bf16, p.fp8) = (p.bf16 + m.data.len(), p.fp8 + b.len());
        (m.data, m.ty) = (unsafe { std::slice::from_raw_parts(b.as_ptr(), b.len()) }, crate::quant::GgmlType::MXFP8);
        p.boxes.push(b);
        true
    } else { false };
    if let Some(backend) = device_backend {
        anyhow::ensure!(gpu_ok(m.ty, backend, false),
            "{name} is {}, which has no {backend} kernels (STRATA_DS_GPU=0 runs the model on the CPU)", m.ty.name());
    }
    m.gpu = if let Some(d) = crate::deepseek::mat::dev::get() {
        let mut d = d.lock().unwrap();
        if heap { d.upload_heap(src, m.data, m.ty, m.rows, m.cols, m.scale) } else { d.upload(m.data, m.ty, m.rows, m.cols, m.scale) }
    } else { None };
    Ok(m)
}

fn empty_hc() -> Hc { Hc { read: vec![], write: vec![], mix: vec![] } }

fn norm_rows(v: &[f32], w: &[f32], eps: f32, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; v.len()];
    out.par_chunks_mut(n).zip(v.par_chunks(n)).for_each(|(o, x)| rms_norm_w(x, w, eps, o));
    out
}

impl<'a> NemoModel<'a> {
    /// Load the MTP head from `g`, the file of `--mtp-model` (or a main file that holds it): its block is `blk.{n_layer}`.
    pub fn attach_mtp(&mut self, g: &'a Gguf) -> Result<()> {
        let t_attach = std::time::Instant::now();
        let il = self.cfg.n_layer;
        anyhow::ensure!(self.toks.is_empty() && self.dev_rows == 0, "attach_mtp: the model has run already");
        anyhow::ensure!(g.tensors.contains_key(&format!("blk.{il}.nextn.eh_proj.weight")), "no MTP head (blk.{il}.nextn.eh_proj) in the file");
        let packs = std::cell::RefCell::new(Packs::default());
        let gate = std::cell::RefCell::new(memory::PreloadGate::from_env(self.reserved_left, self.pin_charge()));
        let m = |n: &str| load_head(g, &format!("blk.{il}.{n}.weight"), &packs);
        let v = |n: &str| vec_f32(g, &format!("blk.{il}.{n}"));
        let layer = Layer {
            attn_norm: v("attn_norm.weight")?,
            hc_attn: empty_hc(),
            mixer: Mixer::Attn {
                q: m("attn_q")?, k: m("attn_k")?, v: m("attn_v")?, o: m("attn_output")?,
                idx_k: m("indexer.attn_k")?, idx_q: m("indexer.attn_q_b")?, idx_w: m("indexer.proj")?,
                q_norm: (v("indexer.q_norm.weight")?, v("indexer.q_norm.bias")?),
                k_norm: (v("indexer.k_norm.weight")?, v("indexer.k_norm.bias")?),
            },
            ffn: Some((v("ffn_norm.weight")?, empty_hc(), Ffn::Moe {
                read_route: vec![], pre_norm: v("ffn_pre_exp_norm.weight")?,
                gate_inp: m("ffn_gate_inp")?, bias: v("exp_probs_b.bias")?,
                lat_down: m("ffn_latent_down")?, lat_up: m("ffn_latent_up")?, routed_norm: v("ffn_routed_norm.weight")?,
                up_exps: m("ffn_up_exps")?, down_exps: m("ffn_down_exps")?,
                up_sh: m("ffn_up_shexp")?, down_sh: m("ffn_down_shexp")?,
            })),
        };
        let eh_proj = m("nextn.eh_proj")?;
        let enorm = v("nextn.enorm.weight")?;
        let hnorm = v("nextn.hnorm.weight")?;
        let shared_norm = v("nextn.shared_head_norm.weight")?;
        let packs = packs.into_inner();
        if !packs.boxes.is_empty() {
            crate::detail!("nemochonk MTP head: {} BF16 matrices on the FP8 grid repacked as MXFP8: {:.2} GB -> {:.2} GB",
                packs.boxes.len(), packs.bf16 as f64 / 1e9, packs.fp8 as f64 / 1e9);
        }
        let min_ctx = std::env::var("STRATA_NEMO_MTP_MIN_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let min_p = std::env::var("STRATA_NEMO_MTP_MIN_P").ok().and_then(|v| v.parse().ok());
        let head = Head {
            layer, eh_proj, enorm, hnorm, shared_norm,
            kv: Kv::default(), done: 0, hs: vec![], snap: None, undo: None, active: true,
            drafts: (0, 0), min_ctx, min_p,
            _repacked: packs.boxes,
        };
        anyhow::ensure!(head.eh_proj.cols == 2 * self.cfg.n_embd && head.eh_proj.rows == self.cfg.n_embd,
            "MTP eh_proj is {}x{}", head.eh_proj.rows, head.eh_proj.cols);
        // Put the head's routed experts (MXFP4 and the like) in VRAM as one bulk pair, repacked to the layout the
        // device kernels read; otherwise every draft runs them from the mapped file on the CPU.
        if std::env::var("STRATA_NEMO_PRELOAD_EXPERTS").as_deref() != Ok("0")
            && let Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) = &head.layer.ffn
            && let Some(d) = crate::deepseek::mat::dev::get()
        {
            let ne = self.cfg.n_expert;
            let mut dev = d.lock().unwrap();
            if !dev.nemo_bulk_has(up_exps.data.as_ptr() as usize) && !dev.nemo_bulk_has(down_exps.data.as_ptr() as usize) {
                let t = std::time::Instant::now();
                let mut g = gate.into_inner();
                g.set_pinned(self.pin_charge());
                g.set_retry_wait(memory::PreloadGate::env_retry_wait());
                let floor = std::env::var("STRATA_NEMO_PRELOAD_FLOOR_MB").ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .map_or(memory::OPTIONAL_PRELOAD_FLOOR, |mb| mb.saturating_mul(memory::MIB));
                g.set_optional_headroom(floor, f32::INFINITY);
                let outcome = dev.preload_experts_guarded(up_exps, down_exps, ne, |req| {
                    g.check(req.need_bytes, req.transient_bytes).map_err(|e| e.to_string())?;
                    Ok(g.adaptive_chunk_bytes(req.max_chunk_bytes, 1))
                });
                dev.drop_repack_tmp();
                if outcome.stopped.is_some() || outcome.experts == 0 {
                    crate::say!("nemochonk MTP head: experts stay on host ({})", outcome.stopped.as_deref().unwrap_or("no room"));
                } else {
                    crate::detail!("nemochonk MTP head: {} of {} expert pairs resident on GPU ({} MiB) in {:.1} s",
                        outcome.experts, ne, outcome.uploaded_bytes >> 20, t.elapsed().as_secs_f64());
                }
                if std::env::var_os("STRATA_NEMO_MTP_TRACE").is_some() {
                    eprintln!("mtp preload: {:.1} ms ({} experts, {} MiB, stopped={:?})", t.elapsed().as_secs_f64() * 1e3, outcome.experts, outcome.uploaded_bytes >> 20, outcome.stopped);
                }
            }
        }
        self.mtp = Some(head);
        if std::env::var_os("STRATA_NEMO_MTP_TRACE").is_some() {
            eprintln!("mtp attach: {:.1} ms", t_attach.elapsed().as_secs_f64() * 1e3);
        }
        Ok(())
    }

    pub fn has_mtp(&self) -> bool { self.mtp.as_ref().is_some_and(|h| h.active) }

    /// Whether the trunk has seen enough tokens for the head to draft.
    pub fn mtp_ready(&self) -> bool {
        self.mtp.as_ref().is_some_and(|h| h.active && self.toks.len() >= h.min_ctx)
    }

    /// Drafts checked and accepted so far.
    pub fn drafts(&self) -> (usize, usize) { self.mtp.as_ref().map_or((0, 0), |h| h.drafts) }

    /// Run the head over its pending rows with the tokens that follow them (`next` after the last).
    /// Logits of the last row are returned when `want`; with `want == false` only its K/V/indexer
    /// keys are appended, since later rows read nothing else of them.
    fn head_run(&mut self, next: u32, want: bool) -> Vec<f32> {
        let il = self.cfg.n_layer;
        let (rows, done) = { let mt = self.mtp.as_ref().unwrap(); (mt.hs.len(), mt.done) };
        if rows == 0 { return vec![]; }
        let t_head = std::time::Instant::now();
        let t_prep = std::time::Instant::now();
        let (n, eps) = (self.cfg.n_embd, self.cfg.eps);
        let joined = {
            let mt = self.mtp.as_ref().unwrap();
            let mut joined = vec![0f32; rows * 2 * n];
            for (i, h) in mt.hs.iter().enumerate() {
                let t = self.toks.get(done + i + 1).copied().unwrap_or(next);
                let mut e = vec![0f32; n];
                self.tok_embd.row_into(t as usize, &mut e);
                rms_norm_w(&e, &mt.enorm, eps, &mut joined[i * 2 * n..i * 2 * n + n]);
                rms_norm_w(h, &mt.hnorm, eps, &mut joined[i * 2 * n + n..(i + 1) * 2 * n]);
            }
            joined
        };
        let jrows: Vec<&[f32]> = joined.chunks_exact(2 * n).collect();
        let xs = matvec_rows(&self.mtp.as_ref().unwrap().eh_proj, &jrows);
        let attn_norm = self.mtp.as_ref().unwrap().layer.attn_norm.clone();
        let curs = norm_rows(&xs, &attn_norm, eps, n);
        let mut kv = std::mem::take(&mut self.mtp.as_mut().unwrap().kv);
        if !want {
            let p = {
                let mt = self.mtp.as_ref().unwrap();
                let Mixer::Attn { k, v, idx_k, .. } = &mt.layer.mixer else { unreachable!() };
                let crows: Vec<&[f32]> = curs.chunks_exact(n).collect();
                proj(&[k, v, idx_k], &crows)
            };
            self.kv_extend(il, &mut kv, &p[0], &p[1], &p[2], rows);
            let mt = self.mtp.as_mut().unwrap();
            (mt.kv, mt.done) = (kv, done + rows);
            mt.hs.clear();
            if std::env::var_os("STRATA_NEMO_MTP_TRACE").is_some() {
                eprintln!("mtp head_run rows={rows} want=false {:.1} ms", t_head.elapsed().as_secs_f64() * 1e3);
            }
            return vec![];
        }
        let t_att = std::time::Instant::now();
        let upd = self.attention(il, &curs, done, &mut kv);
        self.mtp.as_mut().unwrap().kv = kv;
        let res: Vec<f32> = xs.iter().zip(&upd).map(|(a, b)| a + b).collect();
        let att_ms = t_att.elapsed().as_secs_f64() * 1e3;
        let prep_ms = t_prep.elapsed().as_secs_f64() * 1e3 - att_ms;
        let (ffn_norm, pre_norm) = {
            let mt = self.mtp.as_ref().unwrap();
            let Some((ffn_norm, _, Ffn::Moe { pre_norm, .. })) = &mt.layer.ffn else { unreachable!() };
            (ffn_norm.clone(), pre_norm.clone())
        };
        let t_moe = std::time::Instant::now();
        let f = self.moe(il, &norm_rows(&res, &ffn_norm, eps, n), &norm_rows(&xs, &pre_norm, eps, n), rows);
        let moe_ms = t_moe.elapsed().as_secs_f64() * 1e3;
        let mt = self.mtp.as_mut().unwrap();
        mt.done += rows;
        mt.hs.clear();
        let (last_at, last) = ((rows - 1) * n, (rows - 1) * n);
        let mut tail = res[last_at..last_at + n].to_vec();
        for (a, b) in tail.iter_mut().zip(&f[last..last + n]) { *a += b; }
        let shared_norm = self.mtp.as_ref().unwrap().shared_norm.clone();
        let mut cur = vec![0f32; n];
        rms_norm_w(&tail, &shared_norm, eps, &mut cur);
        let t_logit = std::time::Instant::now();
        // Drafts only propose tokens the target verifies, so the draft head may read a leading slice of the
        // vocabulary rows: 65536 rows costs a quarter of the full 262144-wide head GEMV; 0 restores the full row.
        let head_rows = match std::env::var("STRATA_NEMO_MTP_HEAD_ROWS").ok().and_then(|v| v.parse::<usize>().ok()) {
            Some(0) => self.out_w.rows,
            Some(n) => n.min(self.out_w.rows),
            None => 65536.min(self.out_w.rows),
        };
        let mut logits = vec![0f32; head_rows];
        let limited = head_rows < self.out_w.rows && crate::deepseek::mat::dev::get().is_some_and(|d| {
            d.lock().unwrap().gemv_rows_limited(&self.out_w, head_rows, &cur, &mut logits)
        });
        if !limited {
            if head_rows < self.out_w.rows { logits.resize(self.out_w.rows, 0.0); }
            self.out_w.matvec(&cur, &mut logits);
        }
        let logit_ms = t_logit.elapsed().as_secs_f64() * 1e3;
        // The head shares the card's scratch and cache with the trunk; finish its queued work before the next trunk pair.
        if let Some(d) = crate::deepseek::mat::dev::get() { let _ = d.lock().unwrap().parts[0].be.sync(); }
        if std::env::var_os("STRATA_NEMO_MTP_TRACE").is_some() {
            eprintln!("mtp head_run rows={rows} want=true {:.1} ms (prep {:.1} attn {:.1} moe {:.1} logit {:.1} head_rows {head_rows} limited {limited})",
                t_head.elapsed().as_secs_f64() * 1e3, prep_ms, att_ms, moe_ms, logit_ms);
        }
        logits
    }

    /// Hand the head the trunk rows of the last forward.
    fn head_take_rows(&mut self) {
        if let Some(mt) = &mut self.mtp {
            if !mt.active { self.rows.clear(); return; }
            mt.hs.append(&mut self.rows);
            mt.undo = None;
        } else {
            self.rows.clear();
        }
    }

    fn head_state(&self) -> Option<HeadAt> {
        let h = self.mtp.as_ref()?;
        h.active.then(|| HeadAt { done: h.done, hs: h.hs.clone() })
    }

    /// The head goes back to `at`, a state it had since the last `reset`: its cache rows before that are as they were.
    fn head_back(&mut self, at: &HeadAt) {
        let (hd, id) = (self.cfg.head_dim, self.cfg.idx_dim);
        let Some(mt) = &mut self.mtp else { return };
        (mt.done, mt.hs, mt.snap, mt.undo) = (at.done, at.hs.clone(), None, None);
        mt.kv.k.truncate(at.done * hd);
        mt.kv.v.truncate(at.done * hd);
        mt.kv.idx.truncate(at.done * id);
        mt.kv.sparse = None;
        self.rows.clear();
    }

    /// The token a `draft` was asked for could not be fed: the head goes back to before the draft.
    pub(super) fn head_undo(&mut self) {
        if let Some(at) = self.mtp.as_mut().and_then(|h| h.undo.take()) { self.head_back(&at); }
    }

    /// Take the trunk rows of the last forward and run the head over every pending row but the last,
    /// whose next token is not known yet.
    pub(super) fn head_catch_up(&mut self) {
        if !self.mtp.as_ref().is_some_and(|h| h.active) { self.rows.clear(); return; }
        self.head_take_rows();
        let Some(mt) = &mut self.mtp else { return };
        let Some(last) = mt.hs.pop() else { return };
        let mut hs = std::mem::take(&mut mt.hs);
        const MTP_CHUNK: usize = 512;
        while !hs.is_empty() {
            let cut = hs.len().min(MTP_CHUNK);
            let rest = hs.split_off(cut);
            self.mtp.as_mut().unwrap().hs = hs;
            self.head_run(0, false);
            hs = rest;
        }
        self.mtp.as_mut().unwrap().hs.push(last);
    }

    /// The least probability a guess needs to be checked.
    fn min_p(&self) -> f32 {
        self.mtp.as_ref().and_then(|h| h.min_p).unwrap_or(if self.ndev.is_some() && !self.gdev.is_empty() { 0.3 } else { 0.7 })
    }

    /// The head's greedy guess at the token after `next`, which the trunk has not been fed. None without
    /// a head, if drafting is not ready, or when the head gives its guess less than `min_p`.
    pub fn draft(&mut self, next: u32) -> Option<u32> {
        if !self.mtp_ready() { return None; }
        let at = self.head_state()?;
        if let Some(mt) = &mut self.mtp { mt.undo = Some(at); }
        let logits = self.head_run(next, true);
        let t_prob = std::time::Instant::now();
        let best = crate::ops::argmax(&logits);
        let mx = logits[best];
        let p = if self.min_p() > 0.0 {
            // Deterministic chunked reduction: parallel exp, summed in fixed chunk order, so the
            // min-p admission decision (and with it the greedy token stream) is reproducible.
            const CHUNK: usize = 4096;
            let parts: Vec<f32> = logits.par_chunks(CHUNK)
                .map(|c| c.iter().filter(|&&x| x > mx - 30.0).map(|&x| (x - mx).exp()).sum::<f32>())
                .collect();
            1.0 / parts.into_iter().sum::<f32>()
        } else { 1.0 };
        if std::env::var_os("STRATA_NEMO_MTP_TRACE").is_some() {
            eprintln!("mtp draft prob p={p:.3} min_p={:.3} argmax+prob {:.1} ms", self.min_p(), t_prob.elapsed().as_secs_f64() * 1e3);
        }
        (p >= self.min_p()).then_some(best as u32)
    }

    /// Feed the trunk `first` and the draft `d` together, remembering the state after `first`.
    /// Returns the logits after `first` and after `d`. `accept` or `rollback` must follow.
    pub fn verify(&mut self, first: u32, d: u32) -> Result<(Vec<f32>, Vec<f32>)> {
        let r = self.verify_pair(first, d);
        if r.is_err() { self.head_undo(); }
        r
    }

    fn verify_pair(&mut self, first: u32, d: u32) -> Result<(Vec<f32>, Vec<f32>)> {
        let p0 = self.toks.len();
        self.open_gdev();
        let device = !self.gdev.is_empty() && self.ndev.is_some() && !self.force_host && !self.dumping();
        let want = if std::env::var_os("STRATA_NEMO_CHECK_MTP").is_some()
            && self.mtp.as_ref().is_some_and(|h| h.drafts.0 < std::env::var("STRATA_NEMO_CHECK_MTP").ok().and_then(|v| v.parse().ok()).unwrap_or(4))
        {
            self.rec_to_host();
            self.kv_to_host();
            let pre_rec = self.rec.clone();
            let pre_kv = self.kv.clone();
            self.chk.clear();
            self.chk_mid.clear();
            let old_force = self.force_host;
            self.force_host = true;
            let a = self.forward_inner(&[first], true);
            let b = self.forward_inner(&[d], true);
            self.force_host = old_force;
            self.chk.clear();
            self.chk_mid.clear();
            self.rec = pre_rec;
            self.kv = pre_kv;
            self.toks.truncate(p0);
            self.on_device = false;
            self.kv_dev = false;
            self.dev_rows = 0;
            self.rows.clear();
            Some((a, b))
        } else { None };
        if device {
            if self.mtp_vsnap.is_none() { self.mtp_vsnap = Some(self.init_verify_snap_relaxed(2, 1)?); }
            let snap = self.mtp_vsnap.take().unwrap();
            let r = self.verify_block(&[first, d], &snap, &[]);
            self.mtp_vsnap = Some(snap);
            let _ = r?;
            let logits = self.read_verify_logits(self.mtp_vsnap.as_ref().unwrap(), 2)?;
            let nv = self.cfg.n_vocab;
            let l2 = logits[nv..2 * nv].to_vec();
            let l1 = logits[..nv].to_vec();
            let n = self.cfg.n_embd;
            let cur = {
                let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
                d.parts[0].be.get::<f32>(&self.mtp_vsnap.as_ref().unwrap().cur_buf, 0, 2 * n)?
            };
            self.rows = cur.chunks_exact(n).map(|c| c.to_vec()).collect();
            self.head_take_rows();
            let mt = self.mtp.as_mut().unwrap();
            mt.snap = Some(Snap { p: p0 + 1, dev: true, rec: None, kv: None });
            mt.drafts.0 += 1;
            if let Some((a, b)) = want {
                let rel = |x: &[f32], y: &[f32]| {
                    let (n, d) = x.iter().zip(y).fold((0f64, 0f64), |(n, d), (p, q)| (n + ((p - q) as f64).powi(2), d + (*q as f64).powi(2)));
                    (n / d.max(1e-30)).sqrt()
                };
                let am = crate::ops::argmax;
                eprintln!("CHECK verify at {p0}: rel {:.2e} (argmax {} vs {}), {:.2e} (argmax {} vs {})",
                    rel(&l1, &a), am(&l1), am(&a), rel(&l2, &b), am(&l2), am(&b));
            }
            Ok((l1, l2))
        } else {
            self.rec_to_host();
            self.kv_to_host();
            let l1 = self.forward_inner(&[first], true);
            let row1 = std::mem::take(&mut self.rows);
            let rec = self.rec.clone();
            let kv = self.kv.clone();
            let l2 = self.forward_inner(&[d], true);
            let mut rows = row1;
            rows.append(&mut self.rows);
            self.rows = rows;
            self.head_take_rows();
            let mt = self.mtp.as_mut().unwrap();
            mt.snap = Some(Snap { p: p0 + 1, dev: false, rec: Some(rec), kv: Some(kv) });
            mt.drafts.0 += 1;
            if let Some((a, b)) = want {
                let rel = |x: &[f32], y: &[f32]| {
                    let (n, d) = x.iter().zip(y).fold((0f64, 0f64), |(n, d), (p, q)| (n + ((p - q) as f64).powi(2), d + (*q as f64).powi(2)));
                    (n / d.max(1e-30)).sqrt()
                };
                let am = crate::ops::argmax;
                eprintln!("CHECK verify at {p0}: rel {:.2e} (argmax {} vs {}), {:.2e} (argmax {} vs {})",
                    rel(&l1, &a), am(&l1), am(&a), rel(&l2, &b), am(&l2), am(&b));
            }
            Ok((l1, l2))
        }
    }

    /// The trunk goes back to its token count `snap.p`: the token list, the attention caches where they are,
    /// and the recurrent state to the device's restore snapshot or the host copy.
    fn mtp_cut_back(&mut self, snap: Snap) {
        if snap.dev {
            let vs = self.mtp_vsnap.take().expect("nemochonk: MTP verify snapshot");
            self.rollback_verify(&vs, snap.p - 1, 1);
            // The restore is a batched dispatch: finish it before the replacement token's forward reuses the state.
            if let Some(d) = crate::deepseek::mat::dev::get() { let _ = d.lock().unwrap().parts[0].be.sync(); }
            self.mtp_vsnap = Some(vs);
        } else {
            self.rec = snap.rec.expect("nemochonk: MTP host rec snapshot");
            self.kv = snap.kv.expect("nemochonk: MTP host kv snapshot");
            self.toks.truncate(snap.p);
            self.on_device = false;
            self.kv_dev = false;
            self.dev_rows = snap.p;
        }
        self.rows.clear();
    }

    /// The draft was the token taken.
    pub fn accept(&mut self) {
        if let Some(mt) = &mut self.mtp { mt.snap = None; mt.drafts.1 += 1; }
    }

    /// The draft was wrong: restore the trunk to the state after `verify`'s first token and drop the draft's
    /// pending head row, without feeding a replacement yet. The caller can draft for the replacement token from
    /// the retained hidden row of the previous token and verify the pair immediately.
    pub fn reject_draft(&mut self) {
        let snap = {
            let mt = self.mtp.as_mut().unwrap();
            let snap = mt.snap.take().expect("nemochonk: reject_draft without verify");
            mt.hs.pop();
            snap
        };
        self.mtp_cut_back(snap);
    }

    /// The draft was wrong, or the reply ends: the trunk goes back to after `verify`'s first token and is fed
    /// `then` instead of the draft. Returns the logits after `then` (empty without it).
    pub fn rollback(&mut self, then: Option<u32>) -> Result<Vec<f32>> {
        let snap = {
            let mt = self.mtp.as_mut().unwrap();
            let snap = mt.snap.take().expect("nemochonk: rollback without verify");
            mt.hs.pop();
            snap
        };
        self.mtp_cut_back(snap);
        let Some(t) = then else { return Ok(vec![]) };
        let logits = self.forward_inner(&[t], true);
        self.head_take_rows();
        Ok(logits)
    }
}
