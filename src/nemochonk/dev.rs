//! NemoChonk decode with the residual streams on the GPU: one token at a time, the layers' mixers (recurrent and
//! attention) chained on the device without a readback. The host steps in once a layer, for the FFN: the block input and
//! the router input come back in one readback, the host runs the FFN (`moe` or `dense`), and its output goes back up
//! with the stream write queued behind it.
//! Valid for a context of at most `CTX` keys, the model's indexer `top_k`: until then the indexer keeps every key, so
//! the attention needs no selection.
use crate::backend::Buf;
use crate::deepseek::mat::{Mat, dev::{Dev, NemoGdp, STAGED}};
use std::sync::atomic::Ordering::Relaxed;

/// Dense causal limit. Longer sequences require sparse index selection.
pub(super) const CTX: usize = 2048;

/// A stream block's weights: read (3), write (3), mix (3 x 3, row-major), as one buffer.
pub(super) struct DevHc(pub(super) Buf);

pub(super) struct DevKv { pub kc: Buf, pub vc: Buf, pub ic: Buf, pub nw: Buf, pub nb: Buf, pub qw: Buf, pub qb: Buf }

pub(super) struct DevFfn { pub norm: Buf, pub hc: DevHc, pub route: Option<(Buf, Buf)>, pub rnorm: Option<Buf>, pub bias: Option<Buf> }

pub(super) struct DevLayer { pub attn_norm: Buf, pub attn_hc: DevHc, pub ffn: Option<DevFfn>, pub kv: Option<DevKv> }

pub(super) struct NemoDev {
    pub sparse_work: Option<Buf>,
    pub head_screen: Option<crate::backend::NemoHeadScreen>,
    /// Target K/V/index caches are stored as f16 values (long contexts).
    pub f16_kv: bool,
    pub n: usize,
    pub xs: Buf,
    pub cur: Buf,
    /// Block input of the FFN (floats 0..n) and router input (n..2n), read back together.
    pub fin: Buf,
    pub upd: Buf,
    pub q: Buf,
    pub k: Buf,
    pub v: Buf,
    pub ik: Buf,
    pub att: Buf,
    pub logits: Buf,
    pub head_read: Buf,
    pub out_norm: Buf,
    pub layers: Vec<DevLayer>,
}

/// Dimensions the attention ops need.
#[derive(Clone, Copy)]
pub(super) struct AttnDims { pub nh: usize, pub hd: usize, pub id: usize }

fn be(d: &Dev) -> &dyn crate::backend::Backend { &*d.parts[0].be }

pub(super) fn upload(d: &Dev, v: &[f32]) -> Option<Buf> {
    d.small_f32(v)
}

pub(super) fn zeros(d: &Dev, n: usize) -> Option<Buf> {
    if 4 * n > 1 << 20 { be(d).zeros::<f32>(n).ok() } else { d.small_f32(&vec![0f32; n]) }
}

pub(super) fn hc_buf(d: &Dev, read: &[f32], write: &[f32], mix: &[f32]) -> Option<DevHc> {
    let all: Vec<f32> = read.iter().chain(write).chain(mix).copied().collect();
    upload(d, &all).map(DevHc)
}

impl DevHc {
    pub(super) fn read(&self) -> u64 { self.0.addr() }
    pub(super) fn write(&self) -> u64 { self.0.addr() + 12 }
    pub(super) fn mix(&self) -> u64 { self.0.addr() + 24 }
}

/// Matrices of one op, all in VRAM on the first GPU.
fn resident(d: &Dev, ms: &[&Mat]) -> bool { ms.iter().all(|m| d.part_of(m) == Some(0) && m.gpu != Some(STAGED)) }

impl NemoDev {
    fn a(b: &Buf) -> u64 { b.addr() }

    /// The embedding into all three streams.
    pub fn embed(&self, d: &Dev, emb: &[f32]) -> Option<()> {
        for s in 0..3 { be(d).put(emb, &self.xs, s * self.n).ok()?; }
        Some(())
    }

    /// The router input of layer `il` (the streams before its mixer) into `fin[n..]`.
    #[allow(dead_code)]
    pub fn route_read(&self, d: &Dev, il: usize, eps: f32) -> Option<()> {
        let Some(DevFfn { route: Some((w, norm)), .. }) = &self.layers[il].ffn else { return Some(()) };
        be(d).nemo_read(Self::a(&self.xs), Self::a(w), Self::a(norm), Self::a(&self.fin) + 4 * self.n as u64, self.n, eps).ok()
    }

    /// Read the mixer block input (and optionally router input) from `xs` in one fused dispatch.
    pub fn read_mixer_and_route(&self, d: &Dev, il: usize, want_route: bool, eps: f32) -> Option<()> {
        self.write_and_read_mixer(d, il, 0, 0, false, il, want_route, eps)
    }

    /// Fused stream write of layer `prev_il`'s FFN or mixer output (`u + u2`, skipped when `u == 0`) followed by reading
    /// layer `il`'s mixer block input and optional router input in one dispatch (eliminates reload of `xs`).
    #[allow(clippy::too_many_arguments)]
    pub fn write_and_read_mixer(&self, d: &Dev, prev_il: usize, u: u64, u2: u64, prev_is_ffn: bool, il: usize, want_route: bool, eps: f32) -> Option<()> {
        let l = &self.layers[il];
        let b = be(d);
        let (mix, wr) = if u != 0 {
            if prev_is_ffn {
                let f = self.layers[prev_il].ffn.as_ref()?;
                (f.hc.mix(), f.hc.write())
            } else {
                let pl = &self.layers[prev_il];
                (pl.attn_hc.mix(), pl.attn_hc.write())
            }
        } else { (0, 0) };
        let (rr, nr, or) = if want_route && let Some(DevFfn { route: Some((w, norm)), .. }) = &l.ffn {
            (Self::a(w), Self::a(norm), Self::a(&self.fin) + 4 * self.n as u64)
        } else { (0, 0, 0) };
        b.nemo_wr(Self::a(&self.xs), mix, wr, u, u2, l.attn_hc.read(), Self::a(&l.attn_norm), Self::a(&self.cur), rr, nr, or, self.n, eps).ok()
    }

    /// Fused write of layer `il`'s mixer output (`self.upd`) into `xs` and read of layer `il`'s FFN input (`self.fin[0..n]`).
    pub fn write_mixer_and_read_ffn(&self, d: &Dev, il: usize, eps: f32) -> Option<()> {
        let l = &self.layers[il];
        let f = l.ffn.as_ref()?;
        be(d).nemo_wr(Self::a(&self.xs), l.attn_hc.mix(), l.attn_hc.write(), Self::a(&self.upd), 0,
                      f.hc.read(), Self::a(&f.norm), Self::a(&self.fin), 0, 0, 0, self.n, eps).ok()
    }

    /// The mixer's block input, then the mixer into `upd`, then the stream write (unless `defer_write`).
    fn mixer_io(&self, d: &Dev, il: usize, eps: f32, pre_read: bool, defer_write: bool, run: &dyn Fn() -> Option<()>) -> Option<()> {
        let l = &self.layers[il];
        if !pre_read {
            be(d).nemo_read(Self::a(&self.xs), l.attn_hc.read(), Self::a(&l.attn_norm), Self::a(&self.cur), self.n, eps).ok()?;
        }
        run()?;
        if defer_write { return Some(()); }
        be(d).nemo_write(Self::a(&self.xs), l.attn_hc.mix(), l.attn_hc.write(), Self::a(&self.upd), self.n).ok()
    }

    /// Recurrent layer `il`, queued.
    #[allow(clippy::too_many_arguments)]
    pub fn mix_gdp(&self, d: &Dev, il: usize, g: &NemoGdp, ms: [&Mat; 6], o: &Mat, dims: (usize, usize, usize, usize), eps: f32, dmin: Option<f32>, pre_read: bool, defer_write: bool) -> Option<()> {
        let (h, dk, dv, r) = dims;
        self.mixer_io(d, il, eps, pre_read, defer_write, &|| d.nemo_gdp_dev(g, ms, o, Self::a(&self.cur), Self::a(&self.upd), self.n, h, dk, dv, r, eps, 1e-6, dmin))
    }

    /// Attention layer `il` at position `pos`, queued: q, k, v and the indexer key from the block input, the cache row, the
    /// attention over the `pos + 1` keys, the output projection.
    #[allow(clippy::too_many_arguments)]
    pub fn mix_attn(&self, d: &Dev, il: usize, ms: [&Mat; 5], norm_eps: f32, dims: AttnDims, pos: usize, eps: f32, pre_read: bool, defer_write: bool) -> Option<()> {
        let [q, k, v, o, idx_k] = ms;
        if !resident(d, &ms) || pos >= CTX { return None; }
        let p = &d.parts[0];
        let all = [*q, *k, *v, *idx_k, *o];
        let (owned, ts) = d.tensors(p, &[&all[..]])?;
        let kv = self.layers[il].kv.as_ref()?;
        let AttnDims { nh, hd, id, .. } = dims;
        self.mixer_io(d, il, eps, pre_read, defer_write, &|| {
            let (cur, b) = (Self::a(&self.cur), &*p.be);
            if [*q, *k, *v, *idx_k].iter().all(|m| m.cols == self.n) {
                let qk_need_q = [*q, *k, *v, *idx_k].iter().any(|m| !m.ty.float_x() && !b.fast_float_gemv(m.ty));
                if qk_need_q && let Some(xq) = b.xq_buf() {
                    b.quantize_xq(cur, 0, self.n, 1, xq).ok()?;
                    b.batch(&mut || {
                        b.gemv_xq(&ts[0], cur, xq, Self::a(&self.q))?;
                        b.gemv_xq(&ts[1], cur, xq, Self::a(&self.k))?;
                        b.gemv_xq(&ts[2], cur, xq, Self::a(&self.v))?;
                        b.gemv_xq(&ts[3], cur, xq, Self::a(&self.ik))?;
                        Ok(())
                    }).ok()?;
                } else {
                    b.batch(&mut || {
                        b.gemv(&ts[0], cur, Self::a(&self.q))?;
                        b.gemv(&ts[1], cur, Self::a(&self.k))?;
                        b.gemv(&ts[2], cur, Self::a(&self.v))?;
                        b.gemv(&ts[3], cur, Self::a(&self.ik))?;
                        Ok(())
                    }).ok()?;
                }
            } else {
                b.gemv(&ts[0], cur, Self::a(&self.q)).ok()?;
                b.gemv(&ts[1], cur, Self::a(&self.k)).ok()?;
                b.gemv(&ts[2], cur, Self::a(&self.v)).ok()?;
                b.gemv(&ts[3], cur, Self::a(&self.ik)).ok()?;
            }
            if self.f16_kv {
                b.nemo_kv_f16(Self::a(&self.k), Self::a(&self.v), Self::a(&self.ik), Self::a(&kv.nw), Self::a(&kv.nb), Self::a(&kv.kc), Self::a(&kv.vc), Self::a(&kv.ic), pos, hd, id, norm_eps).ok()?;
                b.nemo_attn_f16(Self::a(&self.q), Self::a(&kv.kc), Self::a(&kv.vc), Self::a(&self.att), pos + 1, hd, nh, 1.0 / (hd as f32).sqrt()).ok()?;
            } else {
                b.nemo_kv(Self::a(&self.k), Self::a(&self.v), Self::a(&self.ik), Self::a(&kv.nw), Self::a(&kv.nb), Self::a(&kv.kc), Self::a(&kv.vc), Self::a(&kv.ic), pos, hd, id, norm_eps).ok()?;
                b.nemo_attn(Self::a(&self.q), Self::a(&kv.kc), Self::a(&kv.vc), Self::a(&self.att), pos + 1, hd, nh, 1.0 / (hd as f32).sqrt()).ok()?;
            }
            b.gemv(&ts[4], Self::a(&self.att), Self::a(&self.upd)).ok()
        })?;
        drop(owned);
        Some(())
    }

    /// Sparse attention layer `il` at position `pos` (past the dense window), queued with the
    /// same stream-read/write fusion as `mix_attn`. Uses the device sparse indexer caches.
    #[allow(clippy::too_many_arguments)]
    pub fn mix_attn_sparse(&self, d: &Dev, il: usize, ms: [&Mat; 5], index: (&Mat, &Mat), norm_eps: f32,
                           dims: AttnDims, pos: usize, eps: f32, f16_kv: bool, pre_read: bool, defer_write: bool) -> Option<()> {
        let [q, k, v, o, idx_k] = ms;
        let (idx_q, idx_w) = index;
        let kv = self.layers[il].kv.as_ref()?;
        let sparse_work = self.sparse_work.as_ref()?;
        let AttnDims { nh, hd, id, .. } = dims;
        self.mixer_io(d, il, eps, pre_read, defer_write, &|| {
            d.nemo_attn_chunk_dev([q, k, v, o, idx_k],
                Some((idx_q, idx_w, Self::a(&kv.qw), Self::a(&kv.qb), Self::a(sparse_work))),
                Self::a(&kv.nw), Self::a(&kv.nb), Self::a(&kv.kc), Self::a(&kv.vc), Self::a(&kv.ic),
                Self::a(&self.cur), Self::a(&self.upd), pos, 1, nh, hd, id, norm_eps, f16_kv)
        })
    }

    /// Queue the post-mixer block input read for layer `il` and return the device addresses of the router input
    /// (`fin[n..2n]`, queued by `route_read` before the mixer) and the block input (`fin[0..n]`), plus the routed
    /// norm weights. Used by the fused device FFN path: no host readback here.
    pub fn ffn_moe_inputs(&self, d: &Dev, il: usize, eps: f32) -> Option<(u64, u64, u64)> {
        let f = self.layers[il].ffn.as_ref()?;
        be(d).nemo_read(Self::a(&self.xs), f.hc.read(), Self::a(&f.norm), Self::a(&self.fin), self.n, eps).ok()?;
        let xc = Self::a(&self.fin);
        let xr = xc + 4 * self.n as u64;
        let rnorm = Self::a(f.rnorm.as_ref()?);
        Some((xr, xc, rnorm))
    }
    /// Read both FFN inputs back (fallback for the non-fused FFN path when the fused path declines).
    pub fn fin_read(&self, d: &Dev) -> Option<(Vec<f32>, Vec<f32>)> {
        let n = self.n;
        let mut v = be(d).get::<f32>(&self.fin, 0, 2 * n).ok()?;
        let routed = v.split_off(n);
        Some((v, routed))
    }
    /// Queue the stream write of layer `il`'s FFN output already on the device at `upd`.
    pub fn ffn_out_addr(&self, d: &Dev, il: usize, upd: u64) -> Option<()> {
        let f = self.layers[il].ffn.as_ref()?;
        be(d).nemo_write(Self::a(&self.xs), f.hc.mix(), f.hc.write(), upd, self.n).ok()
    }
    /// Queue the stream write adding two device vectors `u + u2` directly into the three streams.
    pub fn ffn_out_addr2(&self, d: &Dev, il: usize, u: u64, u2: u64) -> Option<()> {
        let f = self.layers[il].ffn.as_ref()?;
        be(d).nemo_write_add(Self::a(&self.xs), f.hc.mix(), f.hc.write(), u, u2, self.n).ok()
    }
    /// Queue the post-mixer dense FFN block input read and return its device address.
    pub fn ffn_dense_input(&self, d: &Dev, il: usize, eps: f32) -> Option<u64> {
        let f = self.layers[il].ffn.as_ref()?;
        be(d).nemo_read(Self::a(&self.xs), f.hc.read(), Self::a(&f.norm), Self::a(&self.fin), self.n, eps).ok()?;
        Some(Self::a(&self.fin))
    }
    /// The FFN's block input and router input of layer `il`, read back in one trip.
    pub fn ffn_in(&self, d: &Dev, il: usize, eps: f32) -> Option<(Vec<f32>, Option<Vec<f32>>)> {
        let f = self.layers[il].ffn.as_ref()?;
        be(d).nemo_read(Self::a(&self.xs), f.hc.read(), Self::a(&f.norm), Self::a(&self.fin), self.n, eps).ok()?;
        crate::deepseek::mat::TRIPS.fetch_add(1, Relaxed);
        let n = self.n;
        let mut v = be(d).get::<f32>(&self.fin, 0, if f.route.is_some() { 2 * n } else { n }).ok()?;
        let routed = f.route.is_some().then(|| v.split_off(n));
        Some((v, routed))
    }

    /// The FFN's output of layer `il` goes up and into the streams (queued).
    pub fn ffn_out(&self, d: &Dev, il: usize, upd: &[f32]) -> Option<()> {
        let f = self.layers[il].ffn.as_ref()?;
        be(d).put(upd, &self.upd, 0).ok()?;
        be(d).nemo_write(Self::a(&self.xs), f.hc.mix(), f.hc.write(), Self::a(&self.upd), self.n).ok()
    }

    /// The three streams (check runs).
    pub fn streams(&self, d: &Dev) -> Option<Vec<f32>> { be(d).get::<f32>(&self.xs, 0, 3 * self.n).ok() }

    /// The head from a device stream slice at `xs_addr`: streams weighted and normed, then the output projection; logits come back.
    pub fn head_from(&self, d: &Dev, xs_addr: u64, out_w: &Mat, eps: f32) -> Option<Vec<f32>> {
        if !resident(d, &[out_w]) { return None; }
        let p = &d.parts[0];
        let (owned, ts) = d.tensors(p, &[&[*out_w][..]])?;
        p.be.nemo_read(xs_addr, Self::a(&self.head_read), Self::a(&self.out_norm), Self::a(&self.cur), self.n, eps).ok()?;
        p.be.gemv(&ts[0], Self::a(&self.cur), Self::a(&self.logits)).ok()?;
        crate::deepseek::mat::TRIPS.fetch_add(1, Relaxed);
        let y = p.be.get::<f32>(&self.logits, 0, out_w.rows).ok()?;
        drop(owned);
        Some(y)
    }

    /// The normed head input row of one token, without the output projection.
    pub fn head_row(&self, d: &Dev, xs_addr: u64, eps: f32) -> Option<Vec<f32>> {
        let p = &d.parts[0];
        p.be.nemo_read(xs_addr, Self::a(&self.head_read), Self::a(&self.out_norm), Self::a(&self.cur), self.n, eps).ok()?;
        p.be.get::<f32>(&self.cur, 0, self.n).ok()
    }

    /// The head: the streams weighted and normed, then the output projection; the logits come back.
    pub fn head(&self, d: &Dev, out_w: &Mat, eps: f32) -> Option<Vec<f32>> {
        self.head_from(d, Self::a(&self.xs), out_w, eps)
    }

    /// Batched head for verify: runs `nemo_read_batch` on `xs_addr` (`nt` tokens) into `cur_buf` and `gemvn`/`gemm_dense`
    /// on `out_w` into `logits_buf` (`[nt, out_w.rows]`), zero host copies.
    pub fn head_batch_dev(&self, d: &Dev, xs_addr: u64, cur_buf: &Buf, logits_buf: &Buf, out_w: &Mat, nt: usize, eps: f32) -> Option<()> {
        if !resident(d, &[out_w]) || nt == 0 { return None; }
        let p = &d.parts[0];
        let (owned, ts) = d.tensors(p, &[&[*out_w][..]])?;
        p.be.nemo_read_batch(xs_addr, Self::a(&self.head_read), Self::a(&self.out_norm), cur_buf.addr(), self.n, eps, nt).ok()?;
        let r = if nt <= 16 {
            p.be.gemvn(&ts[0], cur_buf.addr(), out_w.cols, logits_buf.addr(), out_w.rows, nt)
        } else {
            p.be.gemm_dense(&ts[0], nt, cur_buf.addr(), out_w.cols, logits_buf.addr(), out_w.rows, 0)
        };
        r.ok()?;
        drop(owned);
        Some(())
    }

    /// Batched head with a fused exact argmax for four rows. Returns `Some(true)` when the fused
    /// path ran, `Some(false)` when unsupported (caller falls back to `head_batch_dev`).
    pub fn head_batch_argmax_dev(&self, d: &Dev, xs_addr: u64, cur_buf: &Buf, out_w: &Mat, nt: usize, eps: f32,
                                 tile_pairs: &Buf, out_pairs: &Buf) -> Option<bool> {
        if !resident(d, &[out_w]) || !(1..=4).contains(&nt) { return Some(false); }
        let p = &d.parts[0];
        let (owned, ts) = d.tensors(p, &[&[*out_w][..]])?;
        if let Some(hs) = self.head_screen.as_ref() {
            p.be.nemo_read_batch(xs_addr, Self::a(&self.head_read), Self::a(&self.out_norm), cur_buf.addr(), self.n, eps, nt).ok()?;
            let ok = p.be.nemo_head_screen_argmax(hs, &ts[0], cur_buf.addr(), tile_pairs.addr(), out_pairs.addr(), nt).ok()?;
            if ok {
                drop(owned);
                return Some(true);
            }
        }
        if !(2..=4).contains(&nt) || !p.be.gemvn_argmax_supported(&ts[0], nt) { return Some(false); }
        p.be.nemo_read_batch(xs_addr, Self::a(&self.head_read), Self::a(&self.out_norm), cur_buf.addr(), self.n, eps, nt).ok()?;
        let ok = p.be.gemvn_argmax(&ts[0], cur_buf.addr(), out_w.cols, tile_pairs.addr(), out_pairs.addr(), nt).ok()?;
        drop(owned);
        Some(ok)
    }

    /// Rows `0..rows` of layer `il`'s caches: K, V, indexer keys.
    pub fn kv_down(&self, d: &Dev, il: usize, rows: usize, dims: AttnDims) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        use half::f16;
        let kv = self.layers[il].kv.as_ref()?;
        crate::deepseek::mat::TRIPS.fetch_add(1, Relaxed);
        let b = be(d);
        if self.f16_kv {
            let f = |v: Vec<u16>| v.into_iter().map(|u| f16::from_bits(u).to_f32()).collect::<Vec<f32>>();
            Some((f(b.get::<u16>(&kv.kc, 0, rows * dims.hd).ok()?), f(b.get::<u16>(&kv.vc, 0, rows * dims.hd).ok()?),
                  f(b.get::<u16>(&kv.ic, 0, rows * dims.id).ok()?)))
        } else {
            Some((b.get(&kv.kc, 0, rows * dims.hd).ok()?, b.get(&kv.vc, 0, rows * dims.hd).ok()?, b.get(&kv.ic, 0, rows * dims.id).ok()?))
        }
    }

    /// Replace layer `il`'s caches with the host's rows.
    pub fn kv_up(&self, d: &Dev, il: usize, k: &[f32], v: &[f32], idx: &[f32]) -> Option<()> {
        use half::f16;
        let kv = self.layers[il].kv.as_ref()?;
        let b = be(d);
        if !k.is_empty() {
            if self.f16_kv {
                let p = |xs: &[f32]| xs.iter().map(|&x| f16::from_f32(x).to_bits()).collect::<Vec<u16>>();
                b.put(&p(k), &kv.kc, 0).ok()?;
                b.put(&p(v), &kv.vc, 0).ok()?;
                b.put(&p(idx), &kv.ic, 0).ok()?;
            } else {
                b.put(k, &kv.kc, 0).ok()?; b.put(v, &kv.vc, 0).ok()?; b.put(idx, &kv.ic, 0).ok()?;
            }
        }
        Some(())
    }
}
