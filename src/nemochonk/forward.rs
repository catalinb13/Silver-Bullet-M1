//! NemoChonk forward, mirroring llama.cpp PR #35028 `src/models/nemochonk.cpp`. Trace names are its callback names
//! (`STRATA_DS_DUMP=dir` writes `l_out-N.f32` and friends in llama.cpp's layout, so they diff against
//! `llama-eval-callback` dumps). The pass is layer-major over a chunk of tokens: a weight row is read once for all of
//! them, and a routed expert once for every token that picked it.
//! Prompt chunks can offload projections, experts, recurrent state and sparse attention.
//! `forward_dev` runs one decode token with the streams on the GPU. The K/V and indexer caches
//! are f32 values rounded to f16, like llama.cpp's f16 cache.
use super::{HOUSEHOLDER, NemoConfig, RELU_CLAMP};
use super::memory;
use super::stream;
use crate::deepseek::mat::{Mat, matvec_rows, matvec_rows_many};
use crate::deepseek::ops::rms_norm_w;
use crate::gguf::Gguf;
use crate::hy4::forward::{sigmoid, silu};
use crate::ops::{grouped_attention, pack_heads, packed_dots};
use anyhow::Result;
use half::f16;
use rayon::prelude::*;

mod mtp;

/// Write the FFN hyper-connection output and, when another layer follows, immediately read the next layer's
/// attention/router inputs from the new streams in the same dispatch. Returns true when the next layer is prefetched.
#[allow(clippy::too_many_arguments)]
fn write_hc_tail(
    b: &dyn crate::backend::Backend,
    nd: &super::dev::NemoDev,
    il: usize,
    mix: u64,
    wr: u64,
    xs: u64,
    upd: u64,
    curs: u64,
    routed: u64,
    n: usize,
    eps: f32,
    nt: usize,
) -> Result<bool> {
    if il + 1 < nd.layers.len() {
        let nn = &nd.layers[il + 1];
        if let Some((rw, rn)) = nn.ffn.as_ref().and_then(|f| f.route.as_ref()) {
            b.nemo_write_read_pair(
                xs, mix, wr, upd,
                [[nn.attn_hc.read(), nn.attn_norm.addr(), curs], [rw.addr(), rn.addr(), routed]],
                n, eps, nt,
            )?;
        } else {
            b.nemo_write_read(xs, mix, wr, upd,
                nn.attn_hc.read(), nn.attn_norm.addr(), curs, n, eps, nt)?;
        }
        Ok(true)
    } else {
        b.nemo_write_batch(xs, mix, wr, upd, n, nt)?;
        Ok(false)
    }
}

#[allow(clippy::too_many_arguments)]
fn write_ffn_tail(
    b: &dyn crate::backend::Backend,
    nd: &super::dev::NemoDev,
    il: usize,
    xs: u64,
    upd: u64,
    curs: u64,
    routed: u64,
    n: usize,
    eps: f32,
    nt: usize,
) -> Result<bool> {
    let fdev = nd.layers[il].ffn.as_ref().ok_or_else(|| anyhow::anyhow!("nemochonk: layer {il} has no device FFN"))?;
    write_hc_tail(b, nd, il, fdev.hc.mix(), fdev.hc.write(), xs, upd, curs, routed, n, eps, nt)
}

/// Weights of one residual-stream read and write.
struct Hc {
    read: Vec<f32>,
    write: Vec<f32>,
    /// `mix[out * 3 + in]`.
    mix: Vec<f32>,
}

enum Mixer<'a> {
    Gdp { q: Mat<'a>, k: Mat<'a>, v: Mat<'a>, o: Mat<'a>, gate: Mat<'a>, alpha: Mat<'a>, beta: Mat<'a>,
          /// `conv[channel * 4 + tap]`.
          conv: Vec<f32>, a: Vec<f32>, dt_b: Vec<f32>, norm: Vec<f32> },
    Attn { q: Mat<'a>, k: Mat<'a>, v: Mat<'a>, o: Mat<'a>,
           idx_k: Mat<'a>, idx_q: Mat<'a>, idx_w: Mat<'a>,
           q_norm: (Vec<f32>, Vec<f32>), k_norm: (Vec<f32>, Vec<f32>) },
}

enum Ffn<'a> {
    Dense { up: Mat<'a>, down: Mat<'a> },
    Moe { read_route: Vec<f32>, pre_norm: Vec<f32>, gate_inp: Mat<'a>, bias: Vec<f32>, lat_down: Mat<'a>, lat_up: Mat<'a>,
          routed_norm: Vec<f32>, up_exps: Mat<'a>, down_exps: Mat<'a>, up_sh: Mat<'a>, down_sh: Mat<'a> },
}

struct Layer<'a> {
    attn_norm: Vec<f32>,
    hc_attn: Hc,
    mixer: Mixer<'a>,
    /// FFN norm and stream weights; None on a layer without an FFN.
    ffn: Option<(Vec<f32>, Hc, Ffn<'a>)>,
}

/// Recurrent state of one layer: the last three inputs of the conv, and the delta-net state per head.
#[derive(Default, Clone)]
struct Rec {
    conv: Vec<f32>,
    state: Vec<f32>,
}

/// K, V and indexer keys of an attention layer, one row per position.
#[derive(Default, Clone)]
struct Kv {
    k: Vec<f32>,
    v: Vec<f32>,
    idx: Vec<f32>,
    // Device mirror for sparse attention. Reset and device-to-host transitions
    // replace the whole Kv, so a new sequence cannot reuse stale rows.
    sparse: Option<crate::deepseek::mat::dev::NemoSparse>,
}

pub struct VerifySnap {
    graph_tag: u64,
    pub(crate) cap: usize,
    ch: usize,
    state_len: usize,
    prev_conv: Vec<Option<crate::backend::Buf>>,
    snap_qkv: Vec<Option<crate::backend::Buf>>,
    snap_st: Vec<Option<crate::backend::Buf>>,
    cur_buf: crate::backend::Buf,
    logits_buf: crate::backend::Buf,
    taps_dev: crate::backend::Buf,
    tap_tmp: crate::backend::Buf,
    ones: crate::backend::Buf,
    /// Reusable chunk scratch for verify rounds (buffers are cloned locally by `forward_prefill_dev_ex`).
    xs_dev: crate::backend::Buf,
    curs_dev: crate::backend::Buf,
    routed_dev: crate::backend::Buf,
    upd_dev: crate::backend::Buf,
    /// Fused head argmax tile pairs `[4, ceil(n_vocab/16), 2]` and final `[4, 2]` pairs.
    tile_pairs: crate::backend::Buf,
    argmax_pairs: crate::backend::Buf,
    argmax_used: std::sync::atomic::AtomicBool,
}

/// Snapshot of all 32 recurrent (GDN) layers' conv + state buffers (~30.2 MiB for NemoChonk Nano).
#[derive(Clone)]
pub struct GdnSnap {
    layers: Vec<Option<(Vec<f32>, Vec<f32>)>>,
}

impl GdnSnap {
    pub fn byte_len(&self) -> usize {
        self.layers.iter().flatten().map(|(c, s)| (c.len() + s.len()) * 4).sum()
    }
    pub fn write_to(&self, w: &mut impl std::io::Write) -> std::io::Result<()> {
        w.write_all(&(self.layers.len() as u32).to_le_bytes())?;
        for l in &self.layers {
            match l {
                Some((c, s)) => {
                    w.write_all(&[1])?;
                    w.write_all(&(c.len() as u64).to_le_bytes())?;
                    w.write_all(&(s.len() as u64).to_le_bytes())?;
                    let c_bytes = unsafe { std::slice::from_raw_parts(c.as_ptr() as *const u8, c.len() * 4) };
                    let s_bytes = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) };
                    w.write_all(c_bytes)?;
                    w.write_all(s_bytes)?;
                }
                None => w.write_all(&[0])?,
            }
        }
        Ok(())
    }
    pub fn read_from(r: &mut impl std::io::Read) -> std::io::Result<Self> {
        let mut b4 = [0u8; 4];
        let mut b8 = [0u8; 8];
        let mut b1 = [0u8; 1];
        r.read_exact(&mut b4)?;
        let n = u32::from_le_bytes(b4) as usize;
        if n > 256 { return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "gdn layer count too large")); }
        let mut layers = Vec::with_capacity(n);
        // Bound aggregate allocation before the snapshot checksum has been verified.
        let mut remaining_floats = 64 << 20;
        for _ in 0..n {
            r.read_exact(&mut b1)?;
            if b1[0] == 0 {
                layers.push(None);
            } else if b1[0] == 1 {
                r.read_exact(&mut b8)?;
                let cl = u64::from_le_bytes(b8) as usize;
                r.read_exact(&mut b8)?;
                let sl = u64::from_le_bytes(b8) as usize;
                if cl > remaining_floats || sl > remaining_floats - cl {
                    return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "gdn blob too large"));
                }
                remaining_floats -= cl + sl;
                let mut c = vec![0f32; cl];
                let mut s = vec![0f32; sl];
                let cb = unsafe { std::slice::from_raw_parts_mut(c.as_mut_ptr() as *mut u8, cl * 4) };
                let sb = unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, sl * 4) };
                r.read_exact(cb)?;
                r.read_exact(sb)?;
                layers.push(Some((c, s)));
            } else {
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid gdn present tag"));
            }
        }
        Ok(Self { layers })
    }
    #[cfg(test)]
    pub(crate) fn empty_for_test() -> Self { Self { layers: Vec::new() } }
    #[cfg(test)]
    pub(crate) fn fake_for_test(val: f32) -> Self { Self { layers: vec![Some((vec![val; 4], vec![val * 2.0; 8])), None] } }
}

/// Backup of the first `rows` of every attention layer's device K/V/index cache, used to protect a long
/// conversation from a short side request (title generation, smart approve, prompt suggestion) without
/// copying the entire 180k cache.
pub struct KvBackup {
    pub rows: usize,
    f16_kv: bool,
    layers: Vec<Option<(Vec<u8>, Vec<u8>, Vec<u8>)>>,
}

impl KvBackup {
    pub fn byte_len(&self) -> usize {
        self.layers.iter().flatten().map(|(k, v, i)| k.len() + v.len() + i.len()).sum()
    }
    pub fn is_f16(&self) -> bool { self.f16_kv }
    pub fn write_to(&self, w: &mut impl std::io::Write) -> std::io::Result<()> {
        w.write_all(&(self.rows as u64).to_le_bytes())?;
        w.write_all(&[u8::from(self.f16_kv)])?;
        w.write_all(&(self.layers.len() as u32).to_le_bytes())?;
        for l in &self.layers {
            match l {
                Some((k, v, i)) => {
                    w.write_all(&[1])?;
                    w.write_all(&(k.len() as u64).to_le_bytes())?;
                    w.write_all(&(v.len() as u64).to_le_bytes())?;
                    w.write_all(&(i.len() as u64).to_le_bytes())?;
                    w.write_all(k)?;
                    w.write_all(v)?;
                    w.write_all(i)?;
                }
                None => w.write_all(&[0])?,
            }
        }
        Ok(())
    }
    pub fn read_from(r: &mut impl std::io::Read) -> std::io::Result<Self> {
        Self::read_staged(r, None)
    }

    /// When a target is supplied, stage KV into device buffers in bounded chunks.
    /// The caller must reset on any error and only publish after checksum validation.
    pub(super) fn read_staged(r: &mut impl std::io::Read, target: Option<&NemoModel>) -> std::io::Result<Self> {
        use std::io::Error;
        let invalid = || Error::new(std::io::ErrorKind::InvalidData, "incompatible KV geometry");
        let mut b1 = [0u8; 1];
        let mut b4 = [0u8; 4];
        let mut b8 = [0u8; 8];
        r.read_exact(&mut b8)?;
        let rows = u64::from_le_bytes(b8) as usize;
        r.read_exact(&mut b1)?;
        let f16_kv = match b1[0] {
            0 => false,
            1 => true,
            _ => return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid kv f16 tag")),
        };
        r.read_exact(&mut b4)?;
        let n = u32::from_le_bytes(b4) as usize;
        if n > 256 { return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "kv layer count too large")); }
        let mut layers = Vec::with_capacity(n);
        let mut total = 0usize;
        let mut scratch = Vec::new();
        if let Some(m) = target {
            let nd = m.ndev.as_ref().ok_or_else(invalid)?;
            if rows > m.ctx_limit() || nd.f16_kv != f16_kv || n != nd.layers.len() { return Err(invalid()); }
            scratch.resize(4 << 20, 0u8);
        }
        for layer in 0..n {
            r.read_exact(&mut b1)?;
            let dst = target.and_then(|m| m.ndev.as_ref()?.layers[layer].kv.as_ref());
            if target.is_some() && dst.is_some() != (b1[0] == 1) { return Err(invalid()); }
            if b1[0] == 0 {
                layers.push(None);
            } else if b1[0] == 1 {
                r.read_exact(&mut b8)?;
                let kl = u64::from_le_bytes(b8) as usize;
                r.read_exact(&mut b8)?;
                let vl = u64::from_le_bytes(b8) as usize;
                r.read_exact(&mut b8)?;
                let il = u64::from_le_bytes(b8) as usize;
                total = total.saturating_add(kl).saturating_add(vl).saturating_add(il);
                if let (Some(m), Some(kv)) = (target, dst) {
                    let bytes = rows * if f16_kv { 2 } else { 4 };
                    if kl != bytes * m.cfg.head_dim || vl != kl || il != bytes * m.cfg.idx_dim { return Err(invalid()); }
                    let dev = crate::deepseek::mat::dev::get().ok_or_else(invalid)?;
                    for (len, buf) in [(kl, &kv.kc), (vl, &kv.vc), (il, &kv.ic)] {
                        if len > buf.len() { return Err(invalid()); }
                        for at in (0..len).step_by(scratch.len()) {
                            let size = (len - at).min(scratch.len());
                            r.read_exact(&mut scratch[..size])?;
                            dev.lock().unwrap().parts[0].be.put(&scratch[..size], buf, at)
                                .map_err(|e| Error::other(e.to_string()))?;
                        }
                    }
                    continue;
                }
                if total > 4usize << 30 {
                    return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "kv backup too large"));
                }
                let mut k = vec![0u8; kl];
                let mut v = vec![0u8; vl];
                let mut i = vec![0u8; il];
                r.read_exact(&mut k)?;
                r.read_exact(&mut v)?;
                r.read_exact(&mut i)?;
                layers.push(Some((k, v, i)));
            } else {
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid kv present tag"));
            }
        }
        Ok(Self { rows, f16_kv, layers })
    }
    #[cfg(test)]
    pub(crate) fn fake_for_test(rows: usize, payload_bytes: usize) -> Self {
        Self { rows, f16_kv: true, layers: vec![Some((vec![0x5Au8; payload_bytes], Vec::new(), Vec::new()))] }
    }
}

impl VerifySnap {
    pub fn taps_addr(&self) -> u64 { self.taps_dev.addr() }
}

/// Rows of `token_embd` kept dequantized in `NemoModel::emb_cache`.
const EMB_CACHE: usize = 256;

pub struct NemoModel<'a> {
    pub cfg: NemoConfig,
    tok_embd: Mat<'a>,
    /// Dequantized rows of `tok_embd` by token id, at most `EMB_CACHE` of them: its host copy lies in the mmap'd
    /// GGUF, and a row whose page is not cached (a file larger than RAM on a compressed filesystem) costs ms.
    emb_cache: std::cell::RefCell<std::collections::HashMap<u32, Vec<f32>>>,
    out_norm: Vec<f32>,
    out_w: Mat<'a>,
    head_read: Vec<f32>,
    layers: Vec<Layer<'a>>,
    rec: Vec<Rec>,
    kv: Vec<Kv>,
    pub toks: Vec<u32>,
    pub trace: bool,
    /// CUDA can keep the squared activation between GEMMs on device, with different
    /// rounding from the old host path. Choose once when loading the model.
    device_moe: bool,
    /// `--fixed-experts` (`STRATA_FIXED_EXPERTS`): no expert changes place once `held`, so a repeated prompt gives the same bits.
    fixed: bool,
    /// The experts in VRAM are final (`hold_experts`): lookups neither fill nor swap slots.
    held: bool,
    /// Device copies of the recurrent layers (`Dev::nemo_gdp_new`), None for an attention layer; empty when a decode
    /// token cannot run them on the GPU (no GPU, or a matrix is not in VRAM).
    gdev: Vec<Option<crate::deepseek::mat::dev::NemoGdp>>,
    /// Where the recurrent state is current: the host `rec` (after a CPU forward) or the device copies (after GPU tokens).
    on_device: bool,
    /// The streams, norms and caches of the all-device decode (`dev.rs`); None when an attention layer or the head is not in VRAM.
    ndev: Option<super::dev::NemoDev>,
    /// Off-budget reserve remaining after the device K/V path allocated by `build_ndev`, used by
    /// later device-buffer admissions (verify snapshots). Initialized to the full model reserve.
    reserved_left: usize,
    /// Reserve options this model was sized with (draft/verify width and device K/V format must
    /// stay consistent between open, path planning, preload and imports).
    reserve_opts: memory::ReserveOptions,
    /// Whether the host-fallback K/V reserve is still charged. When the device path is admitted
    /// and runtime guards prohibit a host fallback, the reserve (and budget) is released; host
    /// `attention()` allocation is then a hard invariant violation rather than an unaccounted OOM.
    host_kv_reserved: bool,
    sparse_decode_calls: usize,
    /// Live admission tracker shared across device-path allocations (`build_ndev` K/V/sparse and
    /// `init_verify_snap`) so swap churn is measured between consecutive checks, not from a fresh
    /// baseline each time.
    admission: std::cell::RefCell<memory::AdmissionTracker>,
    /// Bytes pinned/imported into the device address space by `STRATA_MAP_EXPERTS=1` at load.
    pinned_host_bytes: usize,
    pin_accounting: memory::PinAccounting,
    /// Backend for which the reserve charged the host GPU sparse (`nemo_sparse`) allowance
    /// (`HostSparseBackend::None` when unreachable/unreserved). The host attention GPU sparse
    /// branch requires the matching runtime backend and admitted device path so an uncharged
    /// allowance can never be allocated unaccounted.
    host_sparse_backend: memory::HostSparseBackend,
    /// Page ranges imported by `STRATA_MAP_EXPERTS=1`: (start, len), unpinned/unregistered on drop.
    imported_host_ranges: Vec<(usize, usize)>,
    /// The K/V and indexer caches are current on the device (rows `0..dev_rows`) instead of in `kv`.
    kv_dev: bool,
    dev_rows: usize,
    /// `STRATA_NEMO_CHECK_DEV`: the token that is running is the host-path reference run.
    force_host: bool,
    /// Streams after each layer of the host reference token (`STRATA_NEMO_CHECK_DEV`).
    chk: Vec<Vec<f32>>,
    /// The same, right after each layer's mixer.
    chk_mid: Vec<Vec<f32>>,
    /// The MTP head and its state (`mtp.rs`), once `attach_mtp` has loaded it.
    mtp: Option<mtp::Head<'a>>,
    /// The head's input row of every token of the last forward, while a head is attached.
    rows: Vec<Vec<f32>>,
    /// Verify buffers for the MTP pair (`mtp.rs`), allocated on first use.
    mtp_vsnap: Option<VerifySnap>,
    /// How often the prompt's chunks used each expert (`[layer][expert]`), in tokens, and the tokens counted; older
    /// chunks count half (`reseed_experts`).
    uses: std::sync::Mutex<(Vec<f32>, f32)>,
    /// Optional direct-read slab stream for staged routed experts (`STRATA_NEMO_STREAM=1` enables it; opt-in until it
    /// beats the mapped-file path on cold storage).
    stream: Option<stream::NemoStream>,
    /// Per-expert decode use counts for adapting the bounded hot-expert cache (`STRATA_NEMO_HOT_MB`).
    hot_uses: std::sync::Mutex<(Vec<f32>, f32)>,
    /// Previous decode token's routed expert ids per layer, used to prefetch staged experts asynchronously.
    last_routes: std::sync::Mutex<Vec<Vec<usize>>>,
    /// Background page-cache prefetch thread for predicted staged experts.
    prefetch: Option<crate::weights::Prefetch>,
    /// The hot-expert cache was seeded from the first prompt; later prompts only refresh its use counts.
    hot_seeded: std::sync::atomic::AtomicBool,
    hot_enabled: bool,
    hot_mb: usize,
    hot_every: u64,
    hot_swaps: usize,
    hot_gain: f32,
    /// Heap bytes of the MXFP8 matrices (`repack_fp8`) the `Mat`s point into: read through those `Mat`s only, never
    /// through this field. Declared last, so it drops after them; a `Mat` copied out of the model must not outlive it.
    _repacked: Vec<Box<[u8]>>,
    /// Tensor slices imported for zero-copy spilled experts: (address, length), unregistered on drop.
    _host_imports: Vec<(usize, usize)>,
    /// File mappings backing imported expert tensor slices: read-only `MAP_SHARED` (clean
    /// file-backed pages, one physical copy) or private writable copy-on-write fallback.
    /// Must outlive every `Mat` slice.
    _host_maps: Vec<ModelHostMap>,
}

/// One backing mapping for an imported expert tensor slice.
enum ModelHostMap {
    ReadOnly(memmap2::Mmap),
    Private(memmap2::MmapMut),
}

impl ModelHostMap {
    fn len(&self) -> usize {
        match self { Self::ReadOnly(m) => m.len(), Self::Private(m) => m.len() }
    }
    fn ptr(&self) -> *const u8 {
        match self { Self::ReadOnly(m) => m.as_ptr(), Self::Private(m) => m.as_ptr() }
    }
    fn is_read_only(&self) -> bool { matches!(self, Self::ReadOnly(_)) }
}

/// A small tensor as f32 values, read from the host map (a GPU copy of it would never be used).
fn vec_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let m = Mat::load_host(g, name)?;
    let mut v = vec![0f32; m.rows * m.cols];
    for r in 0..m.rows { m.row_into(r, &mut v[r * m.cols..(r + 1) * m.cols]); }
    Ok(v)
}

/// Whether weights of type `ty` can run on `backend`. A plain matrix of F16 is converted to F32 on upload; routed
/// experts (`expert`) are handed to the GPU in their own type (resident or staged), so F16 has no kernels there.
fn gpu_ok(ty: crate::quant::GgmlType, backend: &str, expert: bool) -> bool {
    ty.gpu(backend) || ty == crate::quant::GgmlType::F16 && !expert
}

/// Whether a BF16 matrix may be repacked to MXFP8 on the current device path (`repack_fp8`).
fn fp8_repack_eligible(name: &str, m: &Mat) -> bool {
    use crate::quant::GgmlType;
    m.ty == GgmlType::BF16 && m.cols % 32 == 0 && !name.contains("_exps")
        && std::env::var_os("STRATA_NEMO_NOFP8").is_none()
        && crate::deepseek::mat::dev_info().is_none_or(|(be, ..)| GgmlType::MXFP8.gpu(be))
}

/// Worst-case new bytes for one dense/plain upload: an F16 matrix is converted to F32 on upload
/// (`Backend::upload` builds a host `Vec<f32>` of `2x` its mapped bytes and then allocates a
/// device copy of another `2x` while the temp Vec is live, so the peak is `4x` source bytes).
/// An eligible BF16 matrix retains its MXFP8 repack heap (`33/64` of the source bytes) plus the
/// matching device copy. The larger of the two paths is returned so admission happens before
/// `Backend::upload`/`repack_fp8` allocate.
fn dense_upload_need(ty: crate::quant::GgmlType, data_len: usize, repack_eligible: bool) -> usize {
    use crate::quant::GgmlType;
    let original = if ty == GgmlType::F16 && crate::backend::upload_type(ty) == GgmlType::F32 {
        data_len.saturating_mul(4)
    } else {
        data_len
    };
    if repack_eligible {
        let repack = data_len / 64 * 33;
        original.max(repack.saturating_mul(2))
    } else {
        original
    }
}

/// `Mat::load`, but a weight whose GGUF shape has trailing 1-dims (`[3072, 24, 1, 1]`) goes to VRAM too.
/// A weight type without kernels on the open backend (for example, F16 experts) is an error: the expert paths
/// would hand it to the GPU anyway. A BF16 matrix on the FP8 grid (`repack_fp8`) is loaded as its MXFP8 repack, whose
/// bytes go to `packs`.
fn load<'a>(g: &'a Gguf, name: &str, packs: &std::cell::RefCell<Packs>, gate: &std::cell::RefCell<memory::PreloadGate>) -> Result<Mat<'a>> {
    let mut m = Mat::load_host(g, name)?;
    let src = m.data;
    let device_backend = crate::deepseek::mat::dev_info().map(|(backend, ..)| backend);
    let repack_eligible = fp8_repack_eligible(name, &m);
    if !name.contains("_exps") && device_backend.is_some() {
        // Live pressure/headroom admission before the retained repack heap and before every
        // plain/dense upload; `PreloadGate` keeps the swap baseline and retries a transient
        // refusal for a bounded interval only. The worst-case need includes the F16->F32 upload
        // conversion and the retained MXFP8 repack heap + copy, and the check runs before
        // `repack_fp8` allocates. Staging is allocated at backend open (already in MemAvailable).
        let need = dense_upload_need(m.ty, m.data.len(), repack_eligible);
        if let Err(e) = gate.borrow_mut().check_mandatory(need, 0) {
            anyhow::bail!("nemochonk: dense weight {name} upload refused by memory admission: {e}");
        }
    }
    let heap = if repack_eligible && let Some(b) = repack_fp8(name, &m) {
        let mut p = packs.borrow_mut();
        (p.bf16, p.fp8) = (p.bf16 + m.data.len(), p.fp8 + b.len());
        // SAFETY: the box's heap bytes stay put when it moves into `NemoModel::_repacked`, which drops after every Mat
        // of the model and is never written. Their pages are never dropped either (`Dev::upload_heap` below): the CPU
        // paths read `m.data` (a matvec without a VRAM copy, `STRATA_NEMO_CHECK`).
        (m.data, m.ty) = (unsafe { std::slice::from_raw_parts(b.as_ptr(), b.len()) }, crate::quant::GgmlType::MXFP8);
        p.boxes.push(b);
        true
    } else { false };
    if let Some(backend) = device_backend {
        anyhow::ensure!(gpu_ok(m.ty, backend, name.contains("_exps")),
            "{name} is {}, which has no {backend} kernels (STRATA_DS_GPU=0 runs the model on the CPU)", m.ty.name());
    }
    if !name.contains("_exps") {
        use crate::deepseek::mat::dev;
        m.gpu = if let Some(d) = dev::get() {
            let mut d = d.lock().unwrap();
            let gpu = if heap { d.upload_heap(src, m.data, m.ty, m.rows, m.cols, m.scale) } else { d.upload(m.data, m.ty, m.rows, m.cols, m.scale) };
            // Commit the transfer on the part that received it before the next admission check
            // so live MemAvailable reflects it; propagate sync failures instead of ignoring them.
            if let Some(id) = gpu {
                let part = dev::gpu_of(id);
                if let Some(p) = d.parts.get(part) {
                    p.be.sync().map_err(|e| anyhow::anyhow!("nemochonk: sync after uploading dense weight {name}: {e}"))?;
                }
            }
            gpu
        } else { None };
    }
    Ok(m)
}

/// The MXFP8 repacks of a model's load and their sizes (`load`).
#[derive(Default)]
struct Packs { boxes: Vec<Box<[u8]>>, bf16: usize, fp8: usize }

/// A BF16 matrix outside the routed experts whose values all lie on an FP8 grid (each block of 32 along a row an E4M3
/// value times one power of two, as weights dequantised from block-scaled FP8 are) comes back as MXFP8: the same values
/// in 33 bytes a block instead of 64 (`quant::bf16_blocks_to_mxfp8`, exact to the bit or nothing: a matrix with a block off
/// the grid stays BF16, the check stopping at that block). Which of a file's matrices qualify is decided per matrix at load;
/// the `detail` line says how many. Only on the CPU and on Vulkan: CUDA and HIP have no MXFP8 kernels, so there the
/// matrices stay BF16. `STRATA_NEMO_NOFP8=1` turns it off.
fn repack_fp8(name: &str, m: &Mat) -> Option<Box<[u8]>> {
    if !fp8_repack_eligible(name, m) { return None; }
    const CHUNK: usize = 1 << 16;  // values a task: 128 KiB of BF16
    let mut out = vec![0u8; m.data.len() / 64 * 33].into_boxed_slice();
    m.data.par_chunks(2 * CHUNK).zip(out.par_chunks_mut(CHUNK / 32 * 33)).all(|(s, d)| crate::quant::bf16_blocks_to_mxfp8(s, d)).then_some(out)
}

static HITS: [std::sync::atomic::AtomicU64; 2] = [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];
static PROJ_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TAIL_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WO_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static R2_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static M_PROJ_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static M_UP_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static CPU_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static GPUS_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static JOIN_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ROUTE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static READ_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WRITE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ADMITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static CORE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ATT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    static TEST_FAST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}
/// Prompt chunks of at least this many tokens run their routed experts through `relu2_chunk`.
pub(crate) fn fast() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_FAST.with(|c| c.get()) { return v; }
    std::env::var("STRATA_NEMO_FAST").as_deref() == Ok("1")
}
/// Run `f` with `fast()` returning `on` on this thread only (unit tests of the device paths without the env race).
#[cfg(test)]
pub(crate) fn with_test_fast<T>(on: bool, f: impl FnOnce() -> T) -> T {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) { TEST_FAST.with(|c| c.set(None)); }
    }
    TEST_FAST.with(|c| c.set(Some(on)));
    let _reset = Reset;
    f()
}

/// Drops `Dev::repack_tmp` if model construction returns an error, so a failed dense load does
/// not leave load-only GPU scratch behind for the next model. Successful construction sets
/// `keep` and drops the scratch explicitly after expert preload.
struct RepackTmpGuard { keep: bool }
impl Drop for RepackTmpGuard {
    fn drop(&mut self) {
        if !self.keep
            && crate::deepseek::mat::dev::is_open()
            && let Some(d) = crate::deepseek::mat::dev::get()
        {
            d.lock().unwrap_or_else(|e| e.into_inner()).drop_repack_tmp();
        }
    }
}

fn gpu_moe_min() -> usize { std::env::var("STRATA_NEMO_GPU_MOE_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(48) }
static HOT_HIT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static HOT_MISS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn hc(g: &Gguf, il: usize, what: &str) -> Result<Hc> {
    let v = |n: &str| vec_f32(g, &format!("blk.{il}.hc_{what}_{n}.weight"));
    Ok(Hc { read: v("read")?, write: v("write")?, mix: v("mix")? })
}

fn layer_norm(x: &[f32], w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + eps).sqrt();
    for (((o, x), w), b) in out.iter_mut().zip(x).zip(w).zip(b) { *o = (x - mean) * inv * w + b; }
}

/// `x / sqrt(sum x^2 + eps)`, as llama.cpp's `build_gdn_l2_norm`.
fn l2_norm(x: &mut [f32], eps: f32) {
    let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
    for v in x { *v *= inv; }
}

// Keep the exact routing order (including ties) without sorting unused experts.
fn top_experts(probs: &[f32], bias: &[f32], used: usize) -> Vec<usize> {
    let mut ids: Vec<_> = (0..probs.len()).collect();
    let rank = |&a: &usize, &b: &usize| (probs[b] + bias[b]).total_cmp(&(probs[a] + bias[a])).then(a.cmp(&b));
    if used < ids.len() {
        ids.select_nth_unstable_by(used, rank);
        ids.truncate(used);
    }
    ids.sort_unstable_by(rank);
    ids
}

fn softplus(x: f32) -> f32 { if x > 20.0 { x } else { x.exp().ln_1p() } }

fn relu_sqr(x: f32) -> f32 {
    let y = (RELU_CLAMP * (x / RELU_CLAMP).tanh()).max(0.0);
    y * y
}

fn dot(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b).map(|(a, b)| a * b).sum() }

// Keep independent recurrent rows side by side. Each lane still visits the
// state dimension in order, and the next token sees all three updates.
fn scan_rows<const W: usize>(
    state: &mut [f32], mixed: &[f32], q: &[f32], k: &[f32], decay: &[f32], beta: &[f32],
    h: usize, d: usize, dv: usize, scale: f32,
) -> Vec<Vec<f32>> {
    debug_assert_eq!(dv % W, 0);
    let nt = decay.len() / h;
    let r = HOUSEHOLDER;
    let channels = h * (d + r * (d + dv));
    let blocks: Vec<_> = state.par_chunks_mut(W * d).enumerate().map(|(index, block)| {
        let hd = index * W / dv;
        let j = index * W % dv;
        let mut packed = pack_heads::<W>(block, d);
        let mut result = vec![[0.0; W]; nt];
        for t in 0..nt {
            let e = decay[t * h + hd];
            for row in &mut packed { for x in row { *x *= e; } }
            for step in 0..r {
                let i = (t * r + step) * h + hd;
                let kh = &k[i * d..(i + 1) * d];
                let start = t * channels + h * d * (1 + r) + (step * h + hd) * dv + j;
                let mut delta = crate::ops::head_dots(&packed, kh);
                for lane in 0..W { delta[lane] = (mixed[start + lane] - delta[lane]) * beta[i]; }
                for (row, &v) in packed.iter_mut().zip(kh) {
                    for lane in 0..W { row[lane] += delta[lane] * v; }
                }
            }
            let i = (t * h + hd) * d;
            result[t] = crate::ops::head_dots(&packed, &q[i..i + d]).map(|v| v * scale);
        }
        for (i, row) in packed.iter().enumerate() {
            for lane in 0..W { block[lane * d + i] = row[lane]; }
        }
        result
    }).collect();
    (0..nt).map(|t| blocks.iter().flat_map(|b| b[t]).collect()).collect()
}

fn rows_of(v: &[Vec<f32>]) -> Vec<&[f32]> { v.iter().map(|x| x.as_slice()).collect() }

/// Several matrices, each on its own activations: one GPU round trip when they are all in VRAM. One flat,
/// token-major vector per matrix.
fn proj_x(jobs: &[(&Mat, &[&[f32]])]) -> Vec<Vec<f32>> {
    let mut x = Vec::new();
    for (_, xs) in jobs { for r in *xs { x.extend_from_slice(r); } }
    let y = matvec_rows_many(&jobs.iter().map(|(m, xs)| (**m, xs.len())).collect::<Vec<_>>(), &x);
    let mut at = 0;
    jobs.iter().map(|(m, xs)| { at += xs.len() * m.rows; y[at - xs.len() * m.rows..at].to_vec() }).collect()
}

/// Several matrices applied to the same activations.
fn proj(ms: &[&Mat], xs: &[&[f32]]) -> Vec<Vec<f32>> {
    if xs.len() >= 16 && let Some(dev) = crate::deepseek::mat::dev::get()
        && let Some(y) = dev.lock().unwrap().nemo_projections(ms, xs) { return y; }
    proj_x(&ms.iter().map(|m| (*m, xs)).collect::<Vec<_>>())
}

fn round_f16(x: &[f32]) -> impl Iterator<Item = f32> + '_ { x.iter().map(|&v| f16::from_f32(v).to_f32()) }

/// Length of the private mapping `private_tensor_map` creates for a tensor span. Kept separate so
/// the importer can account actual aligned/padded mapped bytes before making the mapping.
fn mapped_span_len(file_len: u64, file_off: u64, len: usize, align: usize) -> Option<usize> {
    let align = align.max(4096) as u64;
    let aligned_off = file_off & !(align - 1);
    let map_off = aligned_off.saturating_sub(align);
    let in_map = (file_off - map_off) as usize;
    let want = in_map.checked_add(len)?.checked_add(2 * align as usize)?;
    let avail = usize::try_from(file_len.saturating_sub(map_off)).ok()?;
    let map_len = want.min(avail);
    (in_map.checked_add(len)? <= map_len).then_some(map_len)
}

/// Shared layout validation for a padded tensor mapping: checks that the absolute range rounded
/// outward to `align` stays inside the mapping and returns (map_off, map_len, in_map).
fn tensor_map_layout(file: &std::fs::File, file_off: u64, len: usize, align: usize) -> Option<(u64, usize, usize)> {
    let align = align.max(4096) as u64;
    let file_len = file.metadata().ok()?.len();
    let map_len = mapped_span_len(file_len, file_off, len, align as usize)?;
    let aligned_off = file_off & !(align - 1);
    let map_off = aligned_off.saturating_sub(align);
    let in_map = (file_off - map_off) as usize;
    let start_off = in_map;
    // The mapped range starts at `map_off`, which is `align`-below a page boundary relative to
    // file offset 0; only the in-map bounds can be checked before mapping, so re-check after.
    Some((map_off, map_len, start_off))
}

/// A private writable (copy-on-write) mapping of a model tensor, with enough padding that the
/// absolute range rounded outward to `align` stays inside the mapping. Returns the mapping and
/// the byte offset of the tensor data inside it.
fn private_tensor_map(file: &std::fs::File, file_off: u64, len: usize, align: usize) -> Option<(memmap2::MmapMut, usize)> {
    let align = align.max(4096) as usize;
    let (map_off, map_len, in_map) = tensor_map_layout(file, file_off, len, align)?;
    let map = unsafe { memmap2::MmapOptions::new().offset(map_off).len(map_len).map_copy(&*file).ok()? };
    let start = map.as_ptr() as usize + in_map;
    let aligned_base = start & !(align - 1);
    let aligned_end = (start + len + align - 1) & !(align - 1);
    if aligned_base < map.as_ptr() as usize || aligned_end > map.as_ptr() as usize + map.len() { return None; }
    Some((map, in_map))
}

/// Read-only (`MAP_SHARED PROT_READ`) mapping of a model tensor with the same padding/bounds
/// contract as `private_tensor_map`. Imported through `VK_EXT_external_memory_host` on a driver
/// accepting read-only host mappings, its pages stay clean/file-backed with no private COW copy.
fn readonly_tensor_map(file: &std::fs::File, file_off: u64, len: usize, align: usize) -> Option<(memmap2::Mmap, usize)> {
    let align = align.max(4096) as usize;
    let (map_off, map_len, in_map) = tensor_map_layout(file, file_off, len, align)?;
    let map = unsafe { memmap2::MmapOptions::new().offset(map_off).len(map_len).map(&*file).ok()? };
    let start = map.as_ptr() as usize + in_map;
    let aligned_base = start & !(align - 1);
    let aligned_end = (start + len + align - 1) & !(align - 1);
    if aligned_base < map.as_ptr() as usize || aligned_end > map.as_ptr() as usize + map.len() { return None; }
    Some((map, in_map))
}

/// Owns whole-file `STRATA_MAP_EXPERTS` host imports while `NemoModel::new` builds the model.
/// Any early `?` before the model exists unpins/unregisters every imported range through Drop;
/// `disarm` transfers ownership to the constructed `NemoModel`, whose `Drop` cleans them.
struct ImportedHostGuard {
    ranges: Vec<(usize, usize)>,
    armed: bool,
}

impl ImportedHostGuard {
    fn new() -> Self { Self { ranges: Vec::new(), armed: true } }
    fn push(&mut self, range: (usize, usize)) { self.ranges.push(range); }
    fn disarm(&mut self) -> Vec<(usize, usize)> {
        self.armed = false;
        std::mem::take(&mut self.ranges)
    }
}

impl Drop for ImportedHostGuard {
    fn drop(&mut self) {
        if !self.armed || self.ranges.is_empty() { return; }
        if let Some(d) = crate::deepseek::mat::dev::get() {
            let mut d = d.lock().unwrap_or_else(|e| e.into_inner());
            cleanup_imported_host_ranges_with(
                &mut *d,
                &self.ranges,
                |d, all| d.nemo_unregister_mapped(all),
                |d, data| d.nemo_unpin_host(data),
            );
        }
    }
}

/// Unregister mapped references first (so no stale device address resolves), then unpin each
/// host range. Extracted so the cleanup order is unit-testable with stub ranges.
fn cleanup_imported_host_ranges_with<C>(
    ctx: &mut C,
    ranges: &[(usize, usize)],
    unregister: impl FnOnce(&mut C, &[(usize, usize)]),
    mut unpin: impl FnMut(&mut C, &[u8]),
) {
    if ranges.is_empty() { return; }
    unregister(ctx, ranges);
    for &(start, len) in ranges {
        let data = unsafe { std::slice::from_raw_parts(start as *const u8, len) };
        unpin(ctx, data);
    }
}

/// Zero-copy mapping budget after subtracting model-owned pinned/imported bytes from live
/// `MemAvailable` (pinned file pages may still be reported reclaimable). Extracted for tests.
fn spilled_import_budget(available: usize, pinned: usize, reserve: usize, cap_mb: Option<usize>) -> usize {
    memory::zero_copy_budget(available.saturating_sub(pinned), reserve, cap_mb)
}

/// Shape/type invariants for a spilled expert pair that `import_spilled_experts` may map from the
/// file. Mirrors `preload_experts` and requires `data.len()` to equal the file tensor span and
/// `stride * n_expert`, so malformed or repacked tensors fall back to staging instead of mapping.
fn importable_expert_pair(up: &Mat, down: &Mat, n_expert: usize,
    up_file: (crate::quant::GgmlType, usize), down_file: (crate::quant::GgmlType, usize)) -> Option<(usize, usize)> {
    let (us, ds) = crate::deepseek::mat::dev::Dev::expert_pair_strides(up, down, n_expert)?;
    (up.ty == up_file.0 && down.ty == down_file.0
        && up.data.len() == up_file.1 && down.data.len() == down_file.1
        && us.checked_mul(n_expert)? == up_file.1
        && ds.checked_mul(n_expert)? == down_file.1).then_some((us, ds))
}

fn adaptive_imports() -> bool {
    std::env::var("STRATA_NEMO_ADAPTIVE_MAP").as_deref() == Ok("1")
}

/// Extra reserve margin (above the full model reserve, which already includes 3 GiB desktop
/// `SAFETY_HEADROOM`) kept free during post-preload adaptive read-only growth. Configurable via
/// `STRATA_NEMO_ADAPTIVE_MARGIN_MB` (default 256 MiB, clamped to 0..=4096).
fn adaptive_margin_bytes() -> usize {
    std::env::var("STRATA_NEMO_ADAPTIVE_MARGIN_MB").ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(256).min(4096).saturating_mul(memory::MIB)
}

/// Sort key for read-only expert imports: non-MXFP4 layers first (smallest-first so a fixed
/// RAM/pin budget covers more layers with lower `user_unreclaimable` footprint), then MXFP4.
fn ro_import_sort_key(down_ty: crate::quant::GgmlType, layer_bytes: usize, il: usize) -> (usize, usize, usize) {
    (usize::from(down_ty == crate::quant::GgmlType::MXFP4), layer_bytes, il)
}

/// Sort key for adaptive GPU expert preload: MXFP4 layers first (largest-first so every full
/// MXFP4 pair gets GPU-resident SoA-repacked), leaving smaller IQ3_S/IQ3_XXS pairs for clean
/// read-only file-backed imports.
fn preload_sort_key(down_ty: crate::quant::GgmlType, layer_bytes: usize, il: usize) -> (usize, std::cmp::Reverse<usize>, usize) {
    (usize::from(down_ty != crate::quant::GgmlType::MXFP4), std::cmp::Reverse(layer_bytes), il)
}

fn import_total_budget(existing: usize, incremental: usize, cap: Option<usize>) -> usize {
    existing.saturating_add(incremental).min(cap.unwrap_or(usize::MAX))
}

/// Which zero-copy layer imports an `import_spilled_experts` pass may perform.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ImportMode {
    /// Read-only `MAP_SHARED` file-backed imports only; stop on the first unavailable layer so
    /// the caller can preload remaining layers into resident device memory (RO-first hybrid).
    ReadOnlyOnly,
    /// Optional post-preload growth. Never substitute private COW pages.
    Adaptive,
    /// Read-only first, then private writable copy-on-write fallback for any remaining layer.
    Any,
}

/// Import routed-expert tensors zero-copy on a unified-memory backend when there is enough
/// headroom, replacing repeated staging copies and enabling the direct GPU verify path for them.
/// Read-only `MAP_SHARED PROT_READ` mappings (driver `hk_host_memory_read_only`) are preferred:
/// they stay clean file-backed pages (one physical copy, no private COW). Private writable
/// mappings are the fallback in `ImportMode::Any`. Admission is adaptive: every layer re-reads
/// `MemAvailable`, `/proc/pressure/memory` and swap state, preserves `reserve`, and rolls a
/// layer back to staging when the check or pin would cross a pressure/headroom limit. Pin accounting travels
/// with the model through both import passes, preload, KV and verify admission.
fn import_spilled_experts(
    g: &Gguf,
    model: &mut NemoModel,
    dev: &mut crate::deepseek::mat::dev::Dev,
    preload_swap_baseline: Option<(u64, u64)>,
    mode: ImportMode,
    reserve: usize,
    breakdown: &super::memory::ReserveBreakdown,
) {
    if std::env::var("STRATA_NEMO_ZERO_COPY").as_deref() == Ok("0") { return; }
    if !dev.nemo_unified() { return; }
    let align = dev.nemo_host_import_align();
    if align == 0 { return; }
    let ro_enabled = std::env::var("STRATA_NEMO_RO_ZERO_COPY").as_deref() != Ok("0");
    if mode != ImportMode::Any && !ro_enabled { return; }
    let grow = mode == ImportMode::Adaptive;
    let grow_margin = if grow { adaptive_margin_bytes() } else { 0 };
    let reserve = reserve.saturating_add(grow_margin);
    let cfg = &model.cfg;
    let mut shown = *breakdown;
    let consumed = shown.total.saturating_sub(reserve);
    let from_kv = consumed.min(shown.device_kv);
    shown.device_kv -= from_kv;
    let from_sparse = consumed.saturating_sub(from_kv).min(shown.sparse_work);
    shown.sparse_work -= from_sparse;
    shown.total = reserve;
    let model_pinned = model.pinned_mapped_bytes();
    // Mapped bytes/layers already imported by an earlier pass (RO-first pre-pass) count toward
    // the total `STRATA_NEMO_ZERO_COPY_MB` cap and logs so repeated passes cannot exceed it.
    let existing_mapped: usize = model._host_maps.iter().map(|m| m.len()).sum();
    let existing_raw: usize = model._host_imports.iter().map(|&(_, l)| l).sum();
    let existing_layers = model._host_imports.len() / 2;
    let existing_ro = model._host_maps.iter().filter(|m| m.is_read_only()).count() / 2;
    let mut policy = memory::PressurePolicy::from_env();
    if grow {
        // Limit preload relaxation to the normal read-only mapping ceiling.
        // Respect stricter explicit thresholds and require quiet swap counters.
        let strict = memory::PressurePolicy::default();
        policy.some_avg10_max = policy.some_avg10_max.min(10.0);
        policy.full_avg10_max = policy.full_avg10_max.min(10.0);
        policy.swap_delta_max = policy.swap_delta_max.min(strict.swap_delta_max);
        policy.explicit_some = true;
        policy.explicit_full = true;
        policy.require_psi = true;
        policy.require_swap_io = true;
    }
    let mut tracker = memory::AdmissionTracker::new(policy);
    tracker.seed_swap_baseline(preload_swap_baseline);
    // Optional bounded pressure-aware pacing between mapped layers (`STRATA_NEMO_PACE_MS`,
    // default 0/off: a 500 ms experiment on the full model did not lower peak PSI because avg10
    // decays slowly; kept as an explicit control for future pacing studies).
    let pace_max = std::time::Duration::from_millis(
        std::env::var("STRATA_NEMO_PACE_MS").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0).min(5_000));
    let Some(start_snap) = crate::memory::linux_memory_pressure() else {
        crate::detail!("nemochonk: zero-copy mapping skipped: Linux memory telemetry unavailable (fail closed; reserve {} MiB)", reserve >> 20);
        return;
    };
    let cap_mb = std::env::var("STRATA_NEMO_ZERO_COPY_MB").ok().and_then(|v| v.parse::<usize>().ok());
    let cap_bytes = cap_mb.map(|mb| mb.saturating_mul(memory::MIB));
    let cap_bytes = if mode == ImportMode::ReadOnlyOnly && adaptive_imports() {
        Some(cap_bytes.unwrap_or(usize::MAX).min(3072 * memory::MIB))
    } else { cap_bytes };
    let head_budget = spilled_import_budget(start_snap.available, model.pin_accounting.charge(model_pinned), reserve, None);
    if head_budget < 1 << 20 { return; }
    // Existing mappings are already charged in head_budget. Only the explicit
    // cap is cumulative across passes.
    let budget = import_total_budget(existing_mapped, head_budget, cap_bytes);
    if grow {
        crate::say!("nemochonk: adaptive mapping after preload: {} MiB mapped, up to {} MiB more, {} MiB reserved",
            existing_mapped >> 20, budget.saturating_sub(existing_mapped) >> 20, reserve >> 20);
    }
    let mut last_available = start_snap.available;
    let mut stopped: Option<String> = None;
    // Clean read-only mappings use relaxed PSI admission (headroom, swap-churn and telemetry
    // checks unchanged), and preserve swap-churn refusal state for quiet recovery.
    // Adaptive growth uses the retryable per-layer check below so a transient
    // preload swap burst gets a chance to settle without resetting the baseline.
    if !grow && let Err(e) = tracker.observe_ro_mapping(Some(&start_snap), model.pin_accounting.charge(model_pinned), 0, reserve, 0) {
        crate::detail!("nemochonk: zero-copy mapping skipped at admission: {e} (reserve {} MiB, pinned {} MiB, MemAvailable {} MiB)", reserve >> 20, model_pinned >> 20, start_snap.available >> 20);
        return;
    }
    crate::detail!("nemochonk: zero-copy admission reserve {} MiB (remaining kv {}+{}+{} growth, gdn {}, verify {}, sparse {}, prefill {}, device {}, logits {}, staging {}, draft {}, padding {}, cow {}, safety {}), budget {} MiB, MemAvailable {} MiB",
        reserve >> 20, shown.device_kv >> 20, shown.host_kv >> 20, shown.host_kv_growth >> 20, shown.gdn_state >> 20, shown.verify_snap >> 20,
        (shown.sparse_work + shown.host_sparse) >> 20, (shown.prefill_scratch + shown.prefill_buffers) >> 20,
        shown.device_scratch >> 20, shown.logits_head >> 20, shown.staging >> 20, shown.draft >> 20,
        shown.mapping_padding >> 20, shown.cow_pages >> 20, shown.safety_headroom >> 20,
        budget >> 20, start_snap.available >> 20);
    let t0 = std::time::Instant::now();
    let mut ro_dead = !ro_enabled;
    let (mut used, mut raw_used, mut imported, mut skipped) = (existing_mapped, existing_raw, existing_layers * 2, 0usize);
    let mut layers = existing_layers;
    let mut new_layers = 0usize;
    let mut ro_layers = existing_ro;
    // In RO-first/adaptive modes, map non-MXFP4 down layers (IQ3_XXS before IQ3_S) smallest-first
    // so a fixed RAM/pin budget covers the most layers with the lowest `user_unreclaimable`
    // footprint and leaves GPU preload capacity for larger MXFP4 layers.
    let mut layer_order: Vec<usize> = (0..model.layers.len()).collect();
    if mode != ImportMode::Any {
        layer_order.sort_by_key(|&il| match &model.layers[il].ffn {
            Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) =>
                ro_import_sort_key(down_exps.ty, up_exps.data.len().saturating_add(down_exps.data.len()), il),
            _ => (2usize, usize::MAX, il),
        });
    }
    for il in layer_order {
        let Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) = &model.layers[il].ffn else { continue };
        let (up_ty, down_ty) = (up_exps.ty, down_exps.ty);
        let (up_ptr, down_ptr) = (up_exps.data.as_ptr() as usize, down_exps.data.as_ptr() as usize);
        if dev.nemo_bulk_has(up_ptr) || dev.nemo_bulk_has(down_ptr) { continue; }
        // Whole-file `STRATA_MAP_EXPERTS` pins these tensors already; importing them again would
        // register overlapping pages and count their budget twice.
        if dev.nemo_host_is_pinned(up_exps.data) || dev.nemo_host_is_pinned(down_exps.data) { continue; }
        let (up_name, down_name) = (format!("blk.{il}.ffn_up_exps.weight"), format!("blk.{il}.ffn_down_exps.weight"));
        let (up_span, down_span) = match (g.tensor_file_span(&up_name), g.tensor_file_span(&down_name)) {
            (Ok(a), Ok(b)) => (a, b),
            _ => { skipped += 1; continue; }
        };
        let file_ty = |name: &str| g.tensors.get(name).and_then(|t| crate::quant::GgmlType::from_u32(t.ty).ok());
        let (Some(up_ft), Some(down_ft)) = (file_ty(&up_name), file_ty(&down_name)) else { skipped += 1; continue; };
        let Some((up_stride, down_stride)) = importable_expert_pair(up_exps, down_exps, cfg.n_expert,
            (up_ft, up_span.2), (down_ft, down_span.2)) else { skipped += 1; continue; };
        let (up_len, down_len) = (up_span.2, down_span.2);
        let (up_file_len, down_file_len) = match (up_span.0.metadata().ok().map(|m| m.len()), down_span.0.metadata().ok().map(|m| m.len())) {
            (Some(a), Some(b)) => (a, b),
            _ => { skipped += 1; continue; }
        };
        // Account actual aligned/padded mapping lengths, not only the raw tensor spans.
        let (Some(up_map_len), Some(down_map_len)) = (
            mapped_span_len(up_file_len, up_span.1, up_len, align),
            mapped_span_len(down_file_len, down_span.1, down_len, align)) else { skipped += 1; continue; };
        let layer_mapped = up_map_len.saturating_add(down_map_len);
        // Enforce the total mapped cap across passes; when no cap is set, live MemAvailable
        // admission below bounds headroom and the driver caps userptr pins.
        if let Some(cap) = cap_bytes {
            if !super::memory::mapped_layer_fits(used, layer_mapped, cap.min(budget)) { skipped += 1; continue; }
        }
        // Re-read live memory/pressure/swap state before each layer. `used` is counted as pinned
        // because pinned page-cache pages may still be reported reclaimable in MemAvailable.
        // Read-only mapping is much cheaper than resident shmem BOs (one clean file-backed copy,
        // no BO upload/swap), so wait out a transient PSI spike before giving up on a layer.
        let new_used_before = used.saturating_sub(existing_mapped);
        let ro_retry_ms = std::env::var("STRATA_NEMO_RO_RETRY_MS").ok()
            .and_then(|v| v.parse::<u64>().ok()).unwrap_or(5_000).min(20_000);
        let charge = model.pin_accounting.charge(model_pinned.saturating_add(new_used_before));
        let ro_retry_ms = if grow { ro_retry_ms.min(1000) } else { ro_retry_ms };
        let try_ro_first = mode != ImportMode::Any || !ro_dead;
        let mut admitted = None;
        let mut last_err = None;
        let mut last_headroom = false;
        let mut pre = None;
        for attempt in 0..=(ro_retry_ms / 100) as u32 {
            let snap = crate::memory::linux_memory_pressure();
            // Read-only mapping admission uses relaxed PSI while preserving swap-churn refusal
            // state and quiet recovery; real churn still keeps this refused.
            let r = if try_ro_first {
                tracker.observe_ro_mapping(snap.as_ref(), charge, 0, reserve, layer_mapped)
            } else {
                tracker.observe_sample(snap.as_ref(), charge, 0, reserve, layer_mapped)
            };
            match r {
                Ok(s) => { admitted = Some(s); pre = snap; break; }
                Err(e) => {
                    last_headroom = matches!(e, memory::AdmissionFailure::Headroom { .. });
                    last_err = Some(e.to_string());
                    if attempt as u64 * 100 >= ro_retry_ms { pre = snap; break; }
                    std::thread::sleep(std::time::Duration::from_millis(100));
                }
            }
        }
        match admitted {
            Some(s) => last_available = s.available,
            None => {
                stopped = Some(format!("before layer {il}: {}", last_err.unwrap_or_default()));
                if grow && last_headroom {
                    skipped += 1;
                    continue;
                }
                break;
            }
        }
        // Host telemetry alone cannot see a smaller Vulkan budget. Check the
        // incremental pair against current headroom, which already excludes
        // previously imported layers. Keep the existing host reserve checks above.
        if let Some(be) = dev.parts.first().map(|p| &p.be)
            && be.name() == "vulkan"
        {
            let mut free = match be.mem_info() {
                Ok((free, _)) => free,
                Err(_) if grow => { stopped = Some("Vulkan budget unavailable".into()); break; }
                Err(_) => usize::MAX,
            };
            // On Aurora drm_aurora, EXT_external_memory_host imports are capped independently by
            // `client_unreclaimable_limit` / `unreclaimable_limit` (31.32 GiB on 64 GiB M1 Max),
            // which Vulkan's unified heap budget alone does not reveal.
            if let Some(gm) = crate::vulkan::aurora_gpu_memory() {
                free = free.min(gm.unreclaimable_free() as usize);
            }
            // Do not double-tax `grow_margin` here: host `reserve` already includes it above, and
            // `unreclaimable_free()` is an independent kernel pin cap.
            let needed = layer_mapped;
            if needed > free {
                crate::detail!("nemochonk: skipping zero-copy layer {il}, needs {} MiB, Vulkan has {} MiB free", needed >> 20, free >> 20);
                skipped += 1;
                continue;
            }
        }
        // Map and pin one expert pair (read-only `MAP_SHARED` first when enabled, then private
        // writable fallback). The returned maps own the backing memory until moved into the model.
        let mut try_pair = |ro: bool| -> Option<(ModelHostMap, usize, ModelHostMap, usize, usize)> {
            let (up_map, up_at, down_map, down_at) = if ro {
                let (u, ua) = readonly_tensor_map(&up_span.0, up_span.1, up_len, align)?;
                let (d, da) = readonly_tensor_map(&down_span.0, down_span.1, down_len, align)?;
                (ModelHostMap::ReadOnly(u), ua, ModelHostMap::ReadOnly(d), da)
            } else {
                let (u, ua) = private_tensor_map(&up_span.0, up_span.1, up_len, align)?;
                let (d, da) = private_tensor_map(&down_span.0, down_span.1, down_len, align)?;
                (ModelHostMap::Private(u), ua, ModelHostMap::Private(d), da)
            };
            let up_slice = unsafe { std::slice::from_raw_parts(up_map.ptr().add(up_at), up_len) };
            let down_slice = unsafe { std::slice::from_raw_parts(down_map.ptr().add(down_at), down_len) };
            let actual_layer = up_map.len().saturating_add(down_map.len());
            if let Some(cap) = cap_bytes {
                if !super::memory::mapped_layer_fits(used, actual_layer, cap.min(budget)) { return None; }
            }
            let up_ok = if ro { dev.nemo_pin_host_ro(up_slice) } else { dev.nemo_pin_host(up_slice) }.unwrap_or(false);
            let down_ok = up_ok && if ro { dev.nemo_pin_host_ro(down_slice) } else { dev.nemo_pin_host(down_slice) }.unwrap_or(false);
            if down_ok {
                Some((up_map, up_at, down_map, down_at, actual_layer))
            } else {
                if up_ok { dev.nemo_unpin_host(up_slice); }
                None
            }
        };
        let mut pinned_pair = if !ro_dead {
            match try_pair(true) {
                Some(pair) => Some(pair),
                None => { ro_dead = true; None }
            }
        } else { None };
        if pinned_pair.is_none() {
            if mode != ImportMode::Any {
                stopped = Some(format!("read-only host import unavailable at layer {il}"));
                break;
            }
            pinned_pair = try_pair(false);
        }
        let Some((up_map, up_at, down_map, down_at, actual_layer)) = pinned_pair else { skipped += 1; continue; };
        let up_slice = unsafe { std::slice::from_raw_parts(up_map.ptr().add(up_at), up_len) };
        let down_slice = unsafe { std::slice::from_raw_parts(down_map.ptr().add(down_at), down_len) };
        {
            let (Some(up_addr), Some(down_addr)) = (dev.nemo_host_ptr(up_slice), dev.nemo_host_ptr(down_slice)) else {
                dev.nemo_unpin_host(up_slice); dev.nemo_unpin_host(down_slice); skipped += 1; continue;
            };
            let aligned = |ty: crate::quant::GgmlType, addr: u64, stride: usize| match ty {
                crate::quant::GgmlType::MXFP4 => (addr & 3) == 0 && (stride & 3) == 0,
                crate::quant::GgmlType::IQ3S | crate::quant::GgmlType::IQ3XXS => (addr & 1) == 0 && (stride & 1) == 0,
                _ => false,
            };
            if !aligned(up_ty, up_addr, up_stride) || !aligned(down_ty, down_addr, down_stride) {
                dev.nemo_unpin_host(up_slice); dev.nemo_unpin_host(down_slice); skipped += 1; continue;
            }
            // Post-pin recheck: pinning can fault pages and raise pressure. Wait out a
            // transient PSI spike while holding the already-faulted mapping; on persistent
            // refusal roll the layer back to staging instead of keeping an over-budget mapping.
            let mapped_after = used.saturating_add(actual_layer);
            let new_used = mapped_after.saturating_sub(existing_mapped);
            let mut post_admitted = None;
            let mut post_err = None;
            let mut accepted_trial = None;
            for attempt in 0..=(ro_retry_ms / 100) as u32 {
                let post = crate::memory::linux_memory_pressure();
                let mut trial = model.pin_accounting;
                if let (Some(pre_s), Some(post_s)) = (pre.as_ref(), post.as_ref()) {
                    trial.observe(up_map.is_read_only(), pre_s.available, post_s.available, actual_layer);
                }
                let charge = trial.charge(model_pinned.saturating_add(new_used));
                let r = if up_map.is_read_only() {
                    tracker.observe_ro_mapping(post.as_ref(), charge, 0, reserve, 0)
                } else {
                    tracker.observe_sample(post.as_ref(), charge, 0, reserve, 0)
                };
                match r {
                    Ok(s) => { post_admitted = Some(s); accepted_trial = Some(trial); break; }
                    Err(e) => {
                        post_err = Some(e.to_string());
                        if attempt as u64 * 100 >= ro_retry_ms { break; }
                        std::thread::sleep(std::time::Duration::from_millis(100));
                    }
                }
            }
            match post_admitted {
                Some(s) => { last_available = s.available; model.pin_accounting = accepted_trial.unwrap(); }
                None => {
                    dev.nemo_unpin_host(up_slice); dev.nemo_unpin_host(down_slice);
                    stopped = Some(format!("after pinning layer {il}: {}", post_err.unwrap_or_default()));
                    break;
                }
            }
            let (up_key, down_key) = (up_slice.as_ptr() as usize, down_slice.as_ptr() as usize);
            let (up_data, down_data) = (up_slice.as_ptr(), down_slice.as_ptr());
            let (up_len_used, down_len_used) = (up_slice.len(), down_slice.len());
            if up_map.is_read_only() { ro_layers += 1; }
            if let Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) = &mut model.layers[il].ffn {
                up_exps.data = unsafe { std::slice::from_raw_parts(up_data, up_len_used) };
                down_exps.data = unsafe { std::slice::from_raw_parts(down_data, down_len_used) };
            }
            model._host_imports.push((up_key, up_len));
            model._host_imports.push((down_key, down_len));
            model._host_maps.push(up_map);
            model._host_maps.push(down_map);
            dev.nemo_register_mapped(up_key, up_addr, up_len, up_stride, false);
            dev.nemo_register_mapped(down_key, down_addr, down_len, down_stride, false);
            used = mapped_after;
            raw_used = raw_used.saturating_add(up_len.saturating_add(down_len));
            layers += 1; new_layers += 1; imported += 2;
            if !pace_max.is_zero() {
                let _ = super::memory::pace_if_pressured(&policy, pace_max, std::time::Duration::from_millis(25));
            }
            continue;
        }
    }
    let stop_note = stopped.as_ref().map_or(String::new(), |s| format!("; stopped: {s}"));
    if new_layers > 0 {
        crate::say!("nemochonk: zero-copy mapped {} spilled expert tensors ({} layers, {} MiB mapped, {} MiB raw, {} read-only file-backed) in {:.1} s; {} MiB budget, reserve {} MiB, MemAvailable {} MiB{}",
            imported, layers, used >> 20, raw_used >> 20, ro_layers, t0.elapsed().as_secs_f64(), budget >> 20, reserve >> 20, last_available >> 20, stop_note);
    } else if mode != ImportMode::ReadOnlyOnly && (skipped > 0 || stopped.is_some()) {
        crate::say!("nemochonk: zero-copy expert mapping skipped ({} MiB budget, {} layers){}",
            budget >> 20, skipped, stop_note);
    }
}

impl Drop for NemoModel<'_> {
    fn drop(&mut self) {
        if std::env::var_os("STRATA_NEMO_HOT_TRACE").is_some() {
            eprintln!("HOT_ROUTES hits={} misses={}", HOT_HIT.load(std::sync::atomic::Ordering::Relaxed), HOT_MISS.load(std::sync::atomic::Ordering::Relaxed));
        }
        if std::env::var_os("STRATA_NEMO_STREAM_TRACE").is_some()
            && let Some(s) = &self.stream {
            let st = s.stats();
            eprintln!("NEMO_STREAM sources={} entries={} hits={} requests={} bytes_read={} evictions={} refused={} errors={} wait_ns={} resident={} inflight={}",
                s.source_count(), st.entries, st.ready_hits, st.requests, st.bytes_read, st.evictions, st.refused, st.read_errors, st.wait_ns, st.resident_bytes, st.inflight_bytes);
        }
        if let Some(d) = crate::deepseek::mat::dev::get() {
            let mut d = d.lock().unwrap_or_else(|e| e.into_inner());
            // 1. Host-pointer-keyed staging cells must not survive into a later model that may
            // reuse the same mmap virtual addresses; clear them first (syncs if busy).
            d.nemo_clear_staging_cache();
            // 2. Make sure the GPU is idle before its registered addresses disappear.
            if let Some(p) = d.parts.first() { let _ = p.be.sync(); }
            // 3. Unregister bulk/mapped references while host pages and private maps are still
            // alive, so no stale device address can be resolved during or after the free.
            let mut all_ranges = self._host_imports.clone();
            all_ranges.extend_from_slice(&self.imported_host_ranges);
            if !all_ranges.is_empty() { d.nemo_unregister_mapped(&all_ranges); }
            // 4. Unpin/free the host pages only after device references are gone.
            for &(ptr, len) in &self._host_imports {
                let data = unsafe { std::slice::from_raw_parts(ptr as *const u8, len) };
                d.nemo_unpin_host(data);
            }
            for &(start, len) in &self.imported_host_ranges {
                let data = unsafe { std::slice::from_raw_parts(start as *const u8, len) };
                d.nemo_unpin_host(data);
            }
        }
        // `_host_maps` drop after this body, after unregistering and unpinning.
    }
}

/// Decision gate for the host `attention()` GPU sparse branch: it may allocate a device
/// `NemoSparse` cache per layer, so it is allowed only when:
/// - the reserve charged the matching host sparse allowance (`host_sparse_allowance`: Vulkan
///   formula with an `ndev`, or CUDA formula without `ndev`), and
/// - either `build_ndev` admitted the long sparse device path (`ndev_present` and
///   `device_sparse_admitted`, i.e. `ndev.sparse_work` exists) or there is no `ndev` and the
///   runtime backend is CUDA (`cuda_backend`; CUDA never builds `ndev` and preserves its host
///   `nemo_sparse` path up to 32,768 keys).
/// Dense-fallback, HIP/unknown and unreserved `None` Vulkan/HIP plans run attention on the CPU
/// with no unaccounted GPU allocations. `sel_on`, `fast`, `!force_host` (reference host
/// comparison), `!dumping`, exact shape and `STRATA_NEMO_NOGPUATT` remain required.
fn host_attention_gpu_sparse_ready(
    host_sparse_allowance: bool,
    ndev_present: bool,
    device_sparse_admitted: bool,
    cuda_backend: bool,
    sel_on: bool,
    fast: bool,
    force_host: bool,
    dumping: bool,
    shape_ok: bool,
    disabled: bool,
) -> bool {
    let allowance = host_sparse_allowance && if ndev_present { device_sparse_admitted } else { cuda_backend };
    allowance && sel_on && fast && !force_host && !dumping && shape_ok && !disabled
}

/// Whether the already-open device path is CUDA. Avoids opening a device on CPU-only runs.
fn open_cuda_backend() -> bool {
    if !crate::deepseek::mat::dev::is_open() { return false; }
    crate::deepseek::mat::dev::get().is_some_and(|d| {
        d.lock().unwrap_or_else(|e| e.into_inner()).info().0 == "cuda"
    })
}

impl<'a> NemoModel<'a> {
    /// Load without reserving DFlash/verify buffers; callers that will attach a draft must use
    /// `new_with_draft(g, true)` before opening the model (the CLI generate/serve paths do).
    pub fn new(g: &'a Gguf) -> Result<Self> { Self::new_with_runtime(g, false, false, 0) }

    /// Load a target model sized for a DFlash draft (draft + verify snapshot reserves included).
    pub fn new_with_draft(g: &'a Gguf, draft: bool) -> Result<Self> { Self::new_with_runtime(g, draft, false, 0) }

    /// Target model sized for a DFlash draft and/or an MTP head pair snapshot.
    pub fn new_with_draft_mtp(g: &'a Gguf, draft: bool, mtp: bool) -> Result<Self> { Self::new_with_draft_mtp_spec(g, draft, mtp, 0) }

    /// Like `new_with_draft_mtp`, also reserving a verify snapshot of `ngram_nt` rows for context suffix/ngram drafts.
    pub fn new_with_draft_mtp_spec(g: &'a Gguf, draft: bool, mtp: bool, ngram_nt: usize) -> Result<Self> {
        Self::new_with_runtime(g, draft, mtp, ngram_nt)
    }

    fn new_with_runtime(g: &'a Gguf, draft: bool, mtp: bool, ngram_nt: usize) -> Result<Self> {
        let cfg = NemoConfig::from_gguf(g)?;
        // Size the off-budget reserve from this model's config before the first `dev::get()` opens
        // the weight budget. Production CLI paths call `own_reserve` with the same runtime options;
        // direct callers get unused draft/verify terms excluded unless they pass `draft = true`.
        let chunk = std::env::var("STRATA_NEMO_CHUNK").ok().and_then(|v| v.parse::<usize>().ok())
            .filter(|n| (1..=(1 << 20)).contains(n)).unwrap_or(memory::DEFAULT_CHUNK);
        let reserve_opts = memory::ReserveOptions::from_env_runtime_mtp_spec(chunk, draft, mtp, ngram_nt);
        let breakdown = memory::reserve_breakdown(&cfg, &reserve_opts);
        let reserve = breakdown.total;
        // Non-unified (discrete) budgets leave only the device-side reserve free; unified budgets
        // still deduct the full host+device reserve.
        crate::deepseek::mat::dev_set_reserve_split(reserve, breakdown.device_only);
        let mut pinned_host_bytes = 0usize;
        let mut import_guard = ImportedHostGuard::new();
        // Unified memory (Vulkan iGPU, VK_EXT_external_memory_host): import the expert page ranges once and let every
        // expert read in place. No copy into device memory, no second resident copy, and no CPU expert fallback.
        if std::env::var("STRATA_MAP_EXPERTS").ok().as_deref() == Some("1")
            && let Some(d) = crate::deepseek::mat::dev::get()
        {
            let mut d = d.lock().unwrap();
            let t0 = std::time::Instant::now();
            // `expert_ranges` rounds to 4 KiB pages; the driver's host-import alignment (16 KiB on Borealis) can make
            // two adjacent ranges overlap, so round to it and merge before importing.
            let align = d.host_import_align().max(4096);
            let mut ranges: Vec<(usize, usize, usize)> = g.expert_ranges().into_iter().map(|(f, s, l)| {
                let base = s & !(align - 1);
                let end = (s + l + align - 1) & !(align - 1);
                (f, base, end - base)
            }).collect();
            ranges.sort_unstable();
            let mut merged: Vec<(usize, usize, usize)> = Vec::new();
            for (f, s, l) in ranges {
                match merged.last_mut() {
                    Some((pf, ps, pl)) if *pf == f && s <= *ps + *pl => *pl = (*ps + *pl).max(s + l) - *ps,
                    _ => merged.push((f, s, l)),
                }
            }
            let total: usize = merged.iter().map(|x| x.2).sum();
            let (mut bytes, mut n) = (0usize, 0usize);
            for &(_, start, len) in &merged {
                let slice = unsafe { std::slice::from_raw_parts(start as *const u8, len) };
                if d.map_host_range(slice) {
                    bytes += len;
                    n += 1;
                    import_guard.push((start, len));
                }
            }
            pinned_host_bytes = bytes;
            if bytes > 0 {
                crate::say!("nemochonk: imported {} MiB in {} expert page ranges for zero-copy GPU access ({:.1} s; total {} MiB)",
                    bytes >> 20, n, t0.elapsed().as_secs_f64(), total >> 20);
            } else {
                crate::say!("nemochonk: no expert pages imported ({} page ranges; backend refused host import)", merged.len());
            }
        }
        // `Mat::load` puts a matrix in VRAM when the GPU path is open (STRATA_DS_GPU=1); the routed experts stay mapped.
        let mut repack_guard = RepackTmpGuard { keep: false };
        let packs = std::cell::RefCell::new(Packs::default());
        let mut load_gate = memory::PreloadGate::from_env(reserve, pinned_host_bytes);
        load_gate.set_retry_wait(memory::PreloadGate::dense_retry_wait());
        let preload_gate = std::cell::RefCell::new(load_gate);
        let t0 = std::time::Instant::now();
        let m = |il: usize, n: &str| load(g, &format!("blk.{il}.{n}.weight"), &packs, &preload_gate);
        let v = |il: usize, n: &str| vec_f32(g, &format!("blk.{il}.{n}"));
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let mixer = if cfg.recurrent(il) {
                Mixer::Gdp {
                    q: m(il, "attn_q")?, k: m(il, "attn_k")?, v: m(il, "attn_v")?, o: m(il, "attn_output")?, gate: m(il, "attn_gate")?,
                    alpha: m(il, "ssm_alpha")?, beta: m(il, "ssm_beta")?,
                    conv: v(il, "ssm_conv1d.weight")?, a: v(il, "ssm_a.weight")?, dt_b: v(il, "ssm_dt.bias")?, norm: v(il, "ssm_norm.weight")?,
                }
            } else {
                Mixer::Attn {
                    q: m(il, "attn_q")?, k: m(il, "attn_k")?, v: m(il, "attn_v")?, o: m(il, "attn_output")?,
                    idx_k: m(il, "indexer.attn_k")?, idx_q: m(il, "indexer.attn_q_b")?, idx_w: m(il, "indexer.proj")?,
                    q_norm: (v(il, "indexer.q_norm.weight")?, v(il, "indexer.q_norm.bias")?),
                    k_norm: (v(il, "indexer.k_norm.weight")?, v(il, "indexer.k_norm.bias")?),
                }
            };
            let ffn = if cfg.n_ff_exp[il] > 0 {
                Some((v(il, "ffn_norm.weight")?, hc(g, il, "ffn")?, Ffn::Moe {
                    read_route: v(il, "hc_moe_read.weight")?, pre_norm: v(il, "ffn_pre_exp_norm.weight")?,
                    gate_inp: m(il, "ffn_gate_inp")?, bias: v(il, "exp_probs_b.bias")?,
                    lat_down: m(il, "ffn_latent_down")?, lat_up: m(il, "ffn_latent_up")?, routed_norm: v(il, "ffn_routed_norm.weight")?,
                    up_exps: m(il, "ffn_up_exps")?, down_exps: m(il, "ffn_down_exps")?,
                    up_sh: m(il, "ffn_up_shexp")?, down_sh: m(il, "ffn_down_shexp")?,
                }))
            } else if cfg.n_ff[il] > 0 {
                Some((v(il, "ffn_norm.weight")?, hc(g, il, "ffn")?, Ffn::Dense { up: m(il, "ffn_up")?, down: m(il, "ffn_down")? }))
            } else {
                None
            };
            layers.push(Layer { attn_norm: v(il, "attn_norm.weight")?, hc_attn: hc(g, il, "attn")?, mixer, ffn });
        }
        let channels = cfg.n_group * (cfg.d_state + HOUSEHOLDER * (cfg.d_state + cfg.d_value));
        let rec = (0..cfg.n_layer).map(|il| if cfg.recurrent(il) {
            Rec { conv: vec![0.0; (cfg.d_conv - 1) * channels], state: vec![0.0; cfg.n_group * cfg.d_value * cfg.d_state] }
        } else { Rec::default() }).collect();
        let out_w = load(g, "output.weight", &packs, &preload_gate)?;
        // Dense load is complete; optional expert preload uses the short bounded retry so a
        // pressure refusal transitions promptly to staging/RO mapping instead of waiting out avg10.
        // Resident expert preloads may tolerate self-induced upload/read PSI while preserving a
        // small floor above the active reserve (the reserve already includes desktop safety
        // headroom); telemetry and swap-churn guards stay enforced. A large extra floor stranded
        // one to three MoE layers on staging whenever desktop RAM use was a few GiB higher.
        let preload_floor = std::env::var("STRATA_NEMO_PRELOAD_FLOOR_MB").ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map_or(memory::OPTIONAL_PRELOAD_FLOOR, |mb| mb.saturating_mul(memory::MIB));
        preload_gate.borrow_mut().set_retry_wait(memory::PreloadGate::env_retry_wait());
        preload_gate.borrow_mut().set_optional_headroom(preload_floor, f32::INFINITY);
        let packs = packs.into_inner();
        // All routed experts as ordinary device allocations: on UMA this is llama.cpp's path (one copy, no CPU
        // experts). Host-importing the file pages is capped by the kernel at half of RAM per client (userptr pins),
        // so a model this size cannot use it; `STRATA_MAP_EXPERTS=1` keeps that path for models under the cap.
        let n_expert_pre = cfg.n_expert;
        if !packs.boxes.is_empty() {
            crate::detail!("nemochonk: {} BF16 matrices on the FP8 grid repacked as MXFP8: {:.2} GB -> {:.2} GB, load {:.1} s",
                packs.boxes.len(), packs.bf16 as f64 / 1e9, packs.fp8 as f64 / 1e9, t0.elapsed().as_secs_f64());
        }
        let mut model = NemoModel {
            tok_embd: Mat::load_host(g, "token_embd.weight")?,
            emb_cache: Default::default(),
            out_norm: vec_f32(g, "output_norm.weight")?,
            out_w,
            head_read: vec_f32(g, "hc_head_read.weight")?,
            kv: vec![Kv::default(); cfg.n_layer],
            rec,
            layers,
            cfg,
            toks: vec![],
            trace: std::env::var("STRATA_DS_TRACE").is_ok(),
            device_moe: crate::deepseek::mat::dev_info().is_some_and(|(backend, ..)| {
                backend != "cuda" || fast() || std::env::var("STRATA_NEMO_CUDA_MOE").as_deref() == Ok("1")
            }),
            fixed: std::env::var_os("STRATA_FIXED_EXPERTS").is_some(),
            held: false,
            gdev: vec![],
            on_device: false,
            ndev: None,
            reserved_left: reserve,
            reserve_opts: reserve_opts.clone(),
            host_kv_reserved: true,
            sparse_decode_calls: 0,
            admission: std::cell::RefCell::new(memory::AdmissionTracker::from_env()),
            pinned_host_bytes,
            pin_accounting: memory::PinAccounting::default(),
            host_sparse_backend: reserve_opts.host_sparse_backend,
            imported_host_ranges: import_guard.disarm(),
            kv_dev: false,
            dev_rows: 0,
            force_host: false,
            chk: vec![],
            chk_mid: vec![],
            mtp: None,
            rows: vec![],
            mtp_vsnap: None,
            uses: Default::default(),
            stream: None,
            hot_uses: Default::default(),
            last_routes: Default::default(),
            prefetch: None,
            hot_seeded: Default::default(),
            hot_enabled: std::env::var("STRATA_NEMO_HOT_MB").ok().and_then(|v| v.parse::<usize>().ok()).is_some_and(|v| v > 0),
            hot_mb: std::env::var("STRATA_NEMO_HOT_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0),
            hot_every: std::env::var("STRATA_NEMO_HOT_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(16),
            hot_swaps: std::env::var("STRATA_NEMO_HOT_SWAPS").ok().and_then(|v| v.parse().ok()).unwrap_or(8),
            hot_gain: std::env::var("STRATA_NEMO_HOT_GAIN").ok().and_then(|v| v.parse().ok()).unwrap_or(0.02),
            _repacked: packs.boxes,
            _host_imports: Vec::new(),
            _host_maps: Vec::new(),
        };
        // Admit the device K/V/sparse path before any expert preload or zero-copy pin burst:
        // the admission sample for the long device cache must reflect the quiet load-time
        // headroom, not a pin/preload pressure spike.
        model.open_gdev();
        if let Some(d) = crate::deepseek::mat::dev::get() {
            let t0 = std::time::Instant::now();
            {
                let mut gate = preload_gate.borrow_mut();
                gate.set_reserve(model.reserved_left);
                gate.seed_swap_baseline(model.admission.borrow().last_swap_baseline());
            }
            let mut dev = d.lock().unwrap();
            let total = model.layers.iter().filter(|l| matches!(l.ffn, Some((_, _, Ffn::Moe { .. })))).count() * n_expert_pre;
            // RO-first hybrid: when routed experts do not fit the resident weight budget, map as
            // many layers as driver/admission headroom allows read-only first (fast on cached file
            // pages, one physical copy), then preload the remainder. The device K/V admission ran
            // before this pass so later decisions do not inherit the pin burst. `STRATA_NEMO_RO_FIRST`
            // forces or disables the pre-pass. Adaptive mode normally preloads
            // first so it can spend the remaining headroom on read-only maps.
            let total_expert_bytes: usize = model.layers.iter().filter_map(|l| match &l.ffn {
                Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) =>
                    Some(up_exps.data.len().saturating_add(down_exps.data.len())),
                _ => None,
            }).sum();
            let ro_enabled = std::env::var("STRATA_NEMO_RO_ZERO_COPY").as_deref() != Ok("0");
            let ro_first = dev.nemo_unified() && ro_enabled && match std::env::var("STRATA_NEMO_RO_FIRST").as_deref() {
                Ok("0") => false,
                Ok("1") => true,
                _ => !adaptive_imports() && total_expert_bytes > dev.budget_left(),
            };
            if ro_first {
                let baseline = preload_gate.borrow().tracker().last_swap_baseline();
                let active_reserve = model.reserved_left;
                let mut active_breakdown = memory::reserve_breakdown(&model.cfg, &model.reserve_opts);
                if !model.host_kv_reserved { active_breakdown.release_host_kv(); }
                import_spilled_experts(g, &mut model, &mut dev, baseline, ImportMode::ReadOnlyOnly,
                    active_reserve, &active_breakdown);
                preload_gate.borrow_mut().set_pinned(model.pin_charge());
            }
            let (mut ok, mut bytes, mut preload_stop) = (0usize, 0usize, None);
            let preload_experts_on = std::env::var("STRATA_NEMO_PRELOAD_EXPERTS").as_deref() != Ok("0");
            let preload_layer_cap = std::env::var("STRATA_NEMO_PRELOAD_LAYERS").ok()
                .and_then(|v| v.parse::<usize>().ok()).unwrap_or(usize::MAX);
            if !preload_experts_on { preload_stop = Some("disabled by STRATA_NEMO_PRELOAD_EXPERTS=0".into()); }
            let mut preloaded_layers = 0usize;
            // In adaptive mode, preload MXFP4 (largest) layers first so every full MXFP4 pair gets
            // GPU-resident SoA-repacked, leaving smaller IQ3_S/IQ3_XXS pairs for read-only maps.
            let mut preload_order: Vec<usize> = (0..model.layers.len()).collect();
            if adaptive_imports() {
                preload_order.sort_by_key(|&il| match &model.layers[il].ffn {
                    Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) =>
                        preload_sort_key(down_exps.ty, up_exps.data.len().saturating_add(down_exps.data.len()), il),
                    _ => (2usize, std::cmp::Reverse(0usize), il),
                });
            }
            for il in preload_order {
                if !preload_experts_on || preloaded_layers >= preload_layer_cap { break; }
                let Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) = &model.layers[il].ffn else { continue };
                // Layers already imported read-only are registered in `nemo_bulk`; skip upload.
                if dev.nemo_bulk_has(up_exps.data.as_ptr() as usize) || dev.nemo_bulk_has(down_exps.data.as_ptr() as usize) { continue; }
                let mut gate = preload_gate.borrow_mut();
                let outcome = dev.preload_experts_guarded(up_exps, down_exps, n_expert_pre, |req| {
                    gate.check(req.need_bytes, req.transient_bytes).map_err(|e| e.to_string())?;
                    // Shrink the next transfer when free headroom above reserve/pinned is tight.
                    Ok(gate.adaptive_chunk_bytes(req.max_chunk_bytes, 1))
                });
                drop(gate);
                ok += outcome.experts;
                bytes = bytes.saturating_add(outcome.uploaded_bytes);
                preloaded_layers += 1;
                if let Some(reason) = outcome.stopped {
                    preload_stop = Some(format!("layer {il}: {reason}"));
                    break;
                }
            }
            dev.drop_repack_tmp();
            drop(dev);
            let stop_note = preload_stop.map_or(String::new(), |s| format!("; stopped preloading: {s} (remaining layers spill/stage)"));
            crate::say!("nemochonk: {} of {} expert pairs resident on GPU ({} MiB) in {:.1} s{}", ok, total, bytes >> 20, t0.elapsed().as_secs_f64(), stop_note);
            // Carry the preload tracker's last accepted swap baseline into zero-copy admission so
            // churn between expert preload and spilled-expert import is not invisible.
            let preload_swap_baseline = preload_gate.borrow().tracker().last_swap_baseline();
            let active_reserve = model.reserved_left;
            let mut active_breakdown = memory::reserve_breakdown(&model.cfg, &model.reserve_opts);
            if !model.host_kv_reserved { active_breakdown.release_host_kv(); }
            let mut dev = d.lock().unwrap();
            let mode = if adaptive_imports() { ImportMode::Adaptive } else { ImportMode::Any };
            import_spilled_experts(g, &mut model, &mut dev, preload_swap_baseline, mode,
                active_reserve, &active_breakdown);
            // If some MoE layers are neither read-only mapped nor bulk-preloaded, do not let
            // individual expert lookups fill an unbudgeted per-expert cache during inference:
            // those uploads bypass admission, consume full-layer memory, and still take the slow
            // non-bulk fallback. Let missing experts use bounded host/device staging or CPU.
            let missing_bulk = model.layers.iter().filter_map(|l| match &l.ffn {
                Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) => {
                    (!dev.nemo_bulk_has(up_exps.data.as_ptr() as usize)
                        || !dev.nemo_bulk_has(down_exps.data.as_ptr() as usize)).then_some(1usize)
                }
                _ => None,
            }).count();
            let moe_layers = total / n_expert_pre.max(1);
            crate::say!("nemochonk: expert coverage {}/{} layers ({} staged)",
                moe_layers.saturating_sub(missing_bulk), moe_layers, missing_bulk);
            let runtime_cache = std::env::var("STRATA_NEMO_RUNTIME_CACHE").as_deref() != Ok("0")
                && (missing_bulk == 0 || std::env::var("STRATA_NEMO_RUNTIME_CACHE").as_deref() == Ok("1"));
            dev.set_deny_expert_fill(missing_bulk > 0 && !runtime_cache);
            let hot_mb = std::env::var("STRATA_NEMO_HOT_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
            dev.set_fill_cap(if missing_bulk > 0 { hot_mb.saturating_mul(1 << 20) } else { 0 });
            if missing_bulk > 0 && !runtime_cache && hot_mb == 0 {
                crate::say!("nemochonk: {} MoE layers lack mapped/bulk coverage; runtime per-expert cache fill disabled (bounded staging/CPU for missing layers)", missing_bulk);
            }
            drop(dev);
            if missing_bulk > 0 {
                model.warm_staged_pages();
                if std::env::var("STRATA_NEMO_PREFETCH").as_deref() != Ok("0") {
                    model.prefetch = Some(crate::weights::Prefetch::start());
                }
            }
        }
        model.init_stream(g);
        repack_guard.keep = true;
        Ok(model)
    }

    /// Force the expert tensors of staged layers into the OS page cache before decode. The pages stay reclaimable
    /// (this is not pinned device/host memory); it only removes first-use random page faults during decode.
    /// `STRATA_NEMO_WARM=0` disables it; `STRATA_NEMO_WARM_THREADS` sets the parallel touch width.
    fn warm_staged_pages(&self) {
        if std::env::var("STRATA_NEMO_WARM").as_deref() == Ok("0") { return; }
        let Some(d) = crate::deepseek::mat::dev::get() else { return };
        let ranges: Vec<(usize, usize)> = {
            let dev = d.lock().unwrap();
            let mut ranges = Vec::new();
            for l in &self.layers {
                let Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) = &l.ffn else { continue };
                let up_ptr = up_exps.data.as_ptr() as usize;
                let down_ptr = down_exps.data.as_ptr() as usize;
                if dev.nemo_bulk_has(up_ptr) && dev.nemo_bulk_has(down_ptr) { continue; }
                if !dev.nemo_bulk_has(up_ptr) { ranges.push((up_ptr, up_exps.data.len())); }
                if !dev.nemo_bulk_has(down_ptr) { ranges.push((down_ptr, down_exps.data.len())); }
            }
            ranges
        };
        if ranges.is_empty() { return; }
        let t0 = std::time::Instant::now();
        let bytes: usize = ranges.iter().map(|&(_, n)| n).sum();
        let threads = std::env::var("STRATA_NEMO_WARM_THREADS").ok().and_then(|v| v.parse::<usize>().ok())
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()).min(8)).clamp(1, 16);
        // Queue kernel readahead first, then touch every page in parallel so all bytes are resident before decode.
        for &(p, n) in &ranges { crate::weights::will_need(p, n); }
        let seg = 2usize << 20;
        let segs: Vec<(usize, usize)> = ranges.iter().flat_map(|&(p, n)| {
            let mut out = Vec::new();
            let mut off = 0usize;
            while off < n {
                let l = (n - off).min(seg);
                out.push((p + off, l));
                off += l;
            }
            out
        }).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|s| for _ in 0..threads {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= segs.len() { break; }
                let (p, n) = segs[i];
                let base = p as *const u8;
                let mut off = 0usize;
                let mut acc = 0u64;
                while off < n {
                    // The mapping stays alive for the whole call; volatile read faults the page in.
                    acc = acc.wrapping_add(unsafe { std::ptr::read_volatile(base.add(off)) } as u64);
                    off += 4096;
                }
                std::hint::black_box(acc);
            });
        });
        crate::say!("nemochonk: warmed {} MiB staged expert pages into page cache in {:.1} s",
            bytes >> 20, t0.elapsed().as_secs_f64());
    }

    /// Asynchronously prefetch the previous token's routed experts for staged layers that are not VRAM-resident.
    fn prefetch_predicted(&self) {
        let Some(pf) = &self.prefetch else { return };
        let routes = self.last_routes.lock().unwrap();
        let Some(dev) = crate::deepseek::mat::dev::get() else { return };
        let ne = self.cfg.n_expert;
        let ranges: Vec<(usize, usize)> = {
            let d = dev.lock().unwrap();
            let mut ranges = Vec::new();
            for (il, ids) in routes.iter().enumerate() {
                if ids.is_empty() { continue; }
                let Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) = self.layers.get(il).and_then(|l| l.ffn.as_ref()) else { continue };
                for &e in ids {
                    let u = up_exps.expert_host(e, ne);
                    if !d.resident(u.data) { ranges.push((u.data.as_ptr() as usize, u.data.len())); }
                    let m = down_exps.expert_host(e, ne);
                    if !d.resident(m.data) { ranges.push((m.data.as_ptr() as usize, m.data.len())); }
                }
            }
            ranges
        };
        if !ranges.is_empty() { pf.send(ranges); }
    }

    fn record_route(&self, il: usize, sel: &[(usize, f32)]) {
        if self.prefetch.is_none() { return; }
        let len = self.layers.len() + self.mtp.is_some() as usize;
        let mut routes = self.last_routes.lock().unwrap();
        if routes.len() != len { routes.resize_with(len, Vec::new); }
        routes[il].clear();
        routes[il].extend(sel.iter().map(|&(e, _)| e));
    }

    /// Register routed-expert tensor file spans for the direct-read stream pool. Only tensors whose mapped bytes
    /// still match the GGUF tensor type/length are registered; repacked or truncated matrices keep the mmap fallback.
    fn init_stream(&mut self, g: &Gguf) {
        if std::env::var("STRATA_NEMO_STREAM").as_deref() != Ok("1") { return; }
        let mb = std::env::var("STRATA_NEMO_STREAM_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(512);
        if mb == 0 { return; }
        let mut s = stream::NemoStream::new(mb.saturating_mul(1 << 20));
        for il in 0..self.layers.len() {
            let Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) = &self.layers[il].ffn else { continue };
            for (name, m) in [
                (format!("blk.{il}.ffn_up_exps.weight"), up_exps),
                (format!("blk.{il}.ffn_down_exps.weight"), down_exps),
            ] {
                let Ok((file, off, len)) = g.tensor_file_span(&name) else { continue };
                let file_ty = g.tensors.get(&name).and_then(|t| crate::quant::GgmlType::from_u32(t.ty).ok());
                if file_ty != Some(m.ty) || len != m.data.len() { continue; }
                if let Err(e) = s.register(m.data, file, off) {
                    crate::detail!("nemochonk: expert stream register {name} skipped: {e}");
                }
            }
        }
        if s.source_count() > 0 {
            crate::say!("nemochonk: expert stream pool {} MiB, {} tensors registered", mb, s.source_count());
            self.stream = Some(s);
        }
    }

    pub fn reset(&mut self) {
        for r in &mut self.rec { r.conv.fill(0.0); r.state.fill(0.0); }
        self.on_device = false;
        self.kv_dev = false;
        self.dev_rows = 0;
        for k in &mut self.kv { *k = Kv::default(); }
        self.toks.clear();
        if let Some(h) = &mut self.mtp { h.reset(); h.active = true; }
        self.rows.clear();
        *self.uses.lock().unwrap() = Default::default();
        *self.hot_uses.lock().unwrap() = Default::default();
        self.last_routes.lock().unwrap().iter_mut().for_each(|r| r.clear());
    }

    /// True when the attention K/V/index caches live on the device and support zero-copy prefix rollback.
    pub fn can_prefix_cache(&self) -> bool { self.kv_dev && self.ndev.is_some() }

    /// Valid device KV prefix row count (0 when K/V lives on the host).
    pub fn kv_prefix_len(&self) -> usize { if self.kv_dev { self.dev_rows } else { 0 } }

    /// Whether the active device KV cache uses f16 (`Some(true)`), f32 (`Some(false)`), or is absent (`None`).
    pub fn kv_f16(&self) -> Option<bool> { self.ndev.as_ref().map(|nd| nd.f16_kv) }

    /// Snapshot all recurrent (GDN) layers' conv and state buffers.
    pub fn save_gdn_snap(&self) -> Option<GdnSnap> {
        if self.on_device && !self.gdev.is_empty() {
            let d = crate::deepseek::mat::dev::get()?.lock().unwrap();
            let mut layers = Vec::with_capacity(self.gdev.len());
            for (il, g) in self.gdev.iter().enumerate() {
                match g {
                    Some(g) => {
                        let (c, s) = d.nemo_gdp_get(g, self.rec[il].conv.len(), self.rec[il].state.len())?;
                        layers.push(Some((c, s)));
                    }
                    None => layers.push(None),
                }
            }
            Some(GdnSnap { layers })
        } else {
            let layers = self.rec.iter().enumerate().map(|(il, r)| {
                self.cfg.recurrent(il).then(|| (r.conv.clone(), r.state.clone()))
            }).collect();
            Some(GdnSnap { layers })
        }
    }

    /// Restore a recurrent snapshot created by `save_gdn_snap`.
    pub fn restore_gdn_snap(&mut self, snap: &GdnSnap) -> bool {
        if !self.gdev.is_empty() {
            let Some(dev_arc) = crate::deepseek::mat::dev::get() else { return false };
            let d = dev_arc.lock().unwrap();
            for (il, (g, s)) in self.gdev.iter().zip(&snap.layers).enumerate() {
                if let (Some(g), Some((c, st))) = (g, s) {
                    if d.nemo_gdp_set(g, c, st).is_none() { return false; }
                    let _ = il;
                }
            }
            self.on_device = true;
            true
        } else {
            for (r, s) in self.rec.iter_mut().zip(&snap.layers) {
                if let Some((c, st)) = s {
                    r.conv.copy_from_slice(c);
                    r.state.copy_from_slice(st);
                }
            }
            self.on_device = false;
            true
        }
    }

    /// Save the raw bytes of rows `0..rows` of every attention layer's device K/V/index cache.
    pub fn save_kv_prefix(&self, rows: usize) -> Option<KvBackup> {
        if !self.kv_dev || rows == 0 { return None; }
        let rows = rows.min(self.dev_rows);
        if rows == 0 { return None; }
        let nd = self.ndev.as_ref()?;
        let elem = if nd.f16_kv { 2 } else { 4 };
        let k_bytes = rows * self.cfg.head_dim * elem;
        let i_bytes = rows * self.cfg.idx_dim * elem;
        let d = crate::deepseek::mat::dev::get()?.lock().unwrap();
        let b = &*d.parts[0].be;
        let mut layers = Vec::with_capacity(nd.layers.len());
        for l in &nd.layers {
            match &l.kv {
                Some(kv) => {
                    let k = b.get::<u8>(&kv.kc, 0, k_bytes).ok()?;
                    let v = b.get::<u8>(&kv.vc, 0, k_bytes).ok()?;
                    let i = b.get::<u8>(&kv.ic, 0, i_bytes).ok()?;
                    layers.push(Some((k, v, i)));
                }
                None => layers.push(None),
            }
        }
        Some(KvBackup { rows, f16_kv: nd.f16_kv, layers })
    }

    /// Restore rows `0..bk.rows` saved by `save_kv_prefix`, leaving later rows untouched.
    pub fn restore_kv_prefix(&mut self, bk: &KvBackup) -> bool {
        let Some(nd) = self.ndev.as_ref() else { return false };
        if nd.f16_kv != bk.f16_kv || bk.layers.len() != nd.layers.len() { return false; }
        let Some(dev_arc) = crate::deepseek::mat::dev::get() else { return false };
        let d = dev_arc.lock().unwrap();
        let b = &*d.parts[0].be;
        for (l, saved) in nd.layers.iter().zip(&bk.layers) {
            if let (Some(kv), Some((k, v, i))) = (&l.kv, saved) {
                if b.put(k, &kv.kc, 0).is_err() || b.put(v, &kv.vc, 0).is_err() || b.put(i, &kv.ic, 0).is_err() {
                    return false;
                }
            }
        }
        self.kv_dev = true;
        true
    }

    /// Roll back live device state to a prefix checkpoint whose KV rows `0..toks.len()` are still intact in VRAM.
    pub fn rollback_to_prefix(&mut self, gdn: &GdnSnap, toks: &[u32]) -> bool {
        if !self.kv_dev || toks.len() > self.dev_rows { return false; }
        if !self.restore_gdn_snap(gdn) { return false; }
        self.mtp_deactivate();
        self.toks.clear();
        self.toks.extend_from_slice(toks);
        self.dev_rows = toks.len();
        true
    }

    /// Restore `self.dev_rows` and `self.toks` after `restore_kv_prefix` and `restore_gdn_snap`.
    pub fn finish_restore(&mut self, gdn: &GdnSnap, kv_bk: &KvBackup, toks: &[u32], dev_rows: usize) -> bool {
        if !self.restore_kv_prefix(kv_bk) { return false; }
        self.finish_staged(gdn, toks, dev_rows)
    }

    pub(super) fn finish_staged(&mut self, gdn: &GdnSnap, toks: &[u32], dev_rows: usize) -> bool {
        if !self.restore_gdn_snap(gdn) { return false; }
        self.toks.clear();
        self.toks.extend_from_slice(toks);
        self.dev_rows = dev_rows;
        self.kv_dev = true;
        self.mtp_deactivate();
        true
    }

    /// Dump or print `v`, token-major (`llama.cpp` layout), when tracing is on.
    fn tr(&self, name: &str, il: i32, v: &[f32]) {
        if let Ok(dir) = std::env::var("STRATA_DS_DUMP") {
            use std::io::Write;
            let fname = if il < 0 { format!("{dir}/{name}.f32") } else { format!("{dir}/{name}-{il}.f32") };
            let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::OpenOptions::new().create(true).append(true).open(fname).unwrap().write_all(&bytes).unwrap();
        }
        if self.trace {
            let n = v.len();
            let f = |i: usize| format!("{:12.4}", v[i]);
            eprintln!("TRACE {name}-{il} [{} {} {} ... {} {} {}] sum={:.6}", f(0), f(1), f(2), f(n - 3), f(n - 2), f(n - 1), v.iter().sum::<f32>());
        }
    }

    fn dumping(&self) -> bool { self.trace || std::env::var_os("STRATA_DS_DUMP").is_some() }

    /// A block's input: the streams weighted by `w`, then RMS-normed with `norm`.
    fn read(&self, xs: &[f32], w: &[f32], norm: &[f32]) -> Vec<f32> {
        let t0 = std::time::Instant::now();
        let n = self.cfg.n_embd;
        let (w0, w1, w2, eps) = (w[0], w[1], w[2], self.cfg.eps);
        let nt = xs.len() / (3 * n);
        let mut result = vec![0f32; nt * n];
        result.par_chunks_mut(n).zip(xs.par_chunks(3 * n)).for_each(|(o, x)| {
            let (x0, x1, x2) = (&x[..n], &x[n..2 * n], &x[2 * n..3 * n]);
            let mut ss = 0f32;
            for e in 0..n { let v = w0 * x0[e] + w1 * x1[e] + w2 * x2[e]; o[e] = v; ss += v * v; }
            let inv = 1.0 / (ss / n as f32 + eps).sqrt();
            for e in 0..n { o[e] = (o[e] * inv) * norm[e]; }
        });
        READ_NS.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        result
    }

    /// A block's output goes back: the streams are mixed, and each gets `write[s]` times the update.
    fn write(&self, xs: &mut [f32], h: &Hc, upd: &[f32]) {
        let t0 = std::time::Instant::now();
        let n = self.cfg.n_embd;
        let m = &h.mix;
        let (w0, w1, w2) = (h.write[0], h.write[1], h.write[2]);
        xs.par_chunks_mut(3 * n).zip(upd.par_chunks(n)).for_each(|(x, u)| {
            for e in 0..n {
                let (o0, o1, o2, ue) = (x[e], x[n + e], x[2 * n + e], u[e]);
                x[e] = m[0] * o0 + m[1] * o1 + m[2] * o2 + w0 * ue;
                x[n + e] = m[3] * o0 + m[4] * o1 + m[5] * o2 + w1 * ue;
                x[2 * n + e] = m[6] * o0 + m[7] * o1 + m[8] * o2 + w2 * ue;
            }
        });
        WRITE_NS.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    }

    /// The streams of every token in llama.cpp's layout: token, embedding, stream.
    fn streams_ref_layout(&self, xs: &[f32]) -> Vec<f32> {
        let n = self.cfg.n_embd;
        xs.chunks_exact(3 * n).flat_map(|x| (0..n).flat_map(move |e| (0..3).map(move |s| x[s * n + e]))).collect()
    }

    /// Whether the host-fallback K/V reserve can be released after the device path is admitted.
    /// This requires that no runtime path can fall back to host attention: the long sparse
    /// device cache covers the configured context (or a short configured context fits the dense
    /// device cache), and diagnostic/override switches that force the CPU or host-attention path
    /// are absent. `STRATA_NEMO_HOST_KV_RESERVE=1` opts out for callers that want the old
    /// conservative reserve.
    fn host_kv_release_allowed(&self, nd: &super::dev::NemoDev) -> bool {
        if std::env::var("STRATA_NEMO_HOST_KV_RESERVE").as_deref() == Ok("1") { return false; }
        let long_dev = nd.sparse_work.is_some();
        let dense_covers = self.cfg.n_ctx <= memory::DENSE_KV_ROWS;
        if !(long_dev || dense_covers) { return false; }
        if self.dumping() || std::env::var_os("STRATA_NEMO_CHECK_DEV").is_some() { return false; }
        for flag in ["STRATA_NEMO_NO_DEV_ATTN", "STRATA_NEMO_NOGDPCHUNK", "STRATA_NEMO_NODEV_PREFILL"] {
            if std::env::var_os(flag).is_some() { return false; }
        }
        if !long_dev && std::env::var_os("STRATA_NEMO_FORCE_SPARSE").is_some() { return false; }
        if long_dev {
            let chunk = std::env::var("STRATA_NEMO_CHUNK").ok().and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(memory::DEFAULT_CHUNK).max(1);
            if chunk > 4096 { return false; }
        }
        true
    }

    /// Open the device copies of the recurrent layers on the first call. Empty (and the CPU path for good) without a
    /// GPU, with `STRATA_NEMO_NOGDP` set, or when a recurrent layer's matrices are not all in VRAM.
    fn open_gdev(&mut self) {
        if !self.gdev.is_empty() || std::env::var_os("STRATA_NEMO_NOGDP").is_some() { return; }
        let Some(d) = crate::deepseek::mat::dev::get() else { return };
        let mut d = d.lock().unwrap();
        let cuda = d.info().0 == "cuda";
        if cuda {
            if !fast()
                || self.cfg.d_state != 128 || self.cfg.d_value != 64 || HOUSEHOLDER != 3 { return; }
        } else if !matches!(d.info().0, "vulkan" | "hip") { return; }  // the other backends keep the recurrent state on the host
        let cfg = &self.cfg;
        let (h, dv, r) = (cfg.n_group, cfg.d_value, HOUSEHOLDER);
        let ch = h * (cfg.d_state + r * (cfg.d_state + dv));
        let work = cfg.n_embd + 2 * ch + h + r * h + 2 * h * dv + cfg.n_embd;
        let mut out = vec![];
        for (il, l) in self.layers.iter().enumerate() {
            let Mixer::Gdp { q, k, v, o, gate, alpha, beta, conv, a, dt_b, norm } = &l.mixer else { out.push(None); continue };
            if [q, k, v, o, gate, alpha, beta].iter().any(|m| d.part_of(m) != Some(0) || m.gpu == Some(crate::deepseek::mat::dev::STAGED)) { return; }
            match d.nemo_gdp_new(conv, a, dt_b, norm, self.rec[il].conv.len(), self.rec[il].state.len(), work) {
                Some(g) => out.push(Some(g)),
                None => return,
            }
        }
        self.gdev = out;
        // The attention and residual stream kernels are still Vulkan-only.
        if !cuda && let Some((nd, mut reserve_left)) = self.build_ndev(&d) {
            let mut breakdown = memory::reserve_breakdown(&self.cfg, &self.reserve_opts);
            if self.host_kv_release_allowed(&nd) {
                let released = breakdown.host_kv.saturating_add(breakdown.host_kv_growth);
                breakdown.release_host_kv();
                reserve_left = reserve_left.saturating_sub(released);
                self.host_kv_reserved = false;
                // The weight budget was capped by the full reserve before this path was known;
                // release the unreachable host K/V headroom so resident preload can use it while
                // live admission continues to enforce `reserve_left`.
                d.add_budget(released);
            }
            self.ndev = Some(nd);
            self.reserved_left = reserve_left;
        }
    }

    /// The device streams, norms and caches of the all-device decode; None unless every attention layer's matrices and the
    /// output head are in VRAM and the planned device K/V path is safely admitted (else host fallback).
    /// Pinned bytes still chargeable against live MemAvailable.
    fn pin_charge(&self) -> usize {
        self.pin_accounting.charge(self.pinned_mapped_bytes())
    }

    /// Total mapped bytes before any kernel accounting credit.
    fn pinned_mapped_bytes(&self) -> usize {
        self.pinned_host_bytes.saturating_add(self._host_maps.iter().map(|m| m.len()).sum::<usize>())
    }

    fn build_ndev(&self, d: &crate::deepseek::mat::dev::Dev) -> Option<(super::dev::NemoDev, usize)> {
        use super::dev::{self as nd, DevFfn, DevKv, DevLayer};
        if std::env::var_os("STRATA_NEMO_NODEV").is_some() { return None; }
        let cfg = &self.cfg;
        let n = cfg.n_embd;
        let ok = |m: &Mat| m.gpu.is_some() && m.gpu != Some(crate::deepseek::mat::dev::STAGED);
        if !ok(&self.out_w) { return None; }
        // Decide and admit the device K/V path from live memory/pressure/swap telemetry. If the
        // long sparse cache is refused, try the supported dense 2048-row fallback; if even that
        // is refused, return None so the caller uses the host path instead of overcommitting.
        let breakdown = memory::reserve_breakdown(cfg, &self.reserve_opts);
        let pinned = self.pin_charge();
        // Allocate only one copy of the long cache. No zero fill is needed:
        // every causal row is written before it can be selected.
        let long_requested = fast() && cfg.n_ctx > nd::CTX && cfg.n_ctx <= memory::DEVICE_SPARSE_MAX_CTX
            && (cfg.idx_heads, cfg.idx_dim, cfg.idx_top_k, cfg.n_head, cfg.head_dim) == (4,128,2048,16,256)
            && std::env::var("STRATA_NEMO_DEVICE_SPARSE").as_deref() != Ok("0")
            && std::env::var_os("STRATA_NEMO_NOGPUATT").is_none()
            && std::env::var_os("STRATA_NEMO_NO_DEV_ATTN").is_none()
            && self.layers.iter().all(|l| match &l.mixer {
                Mixer::Attn { idx_q, idx_w, .. } => [idx_q, idx_w].iter().all(|m| ok(m) && d.part_of(m) == Some(0)),
                _ => true,
            })
            && d.parts.first().is_some_and(|p| p.be.nemo_sparse_ok());
        let low_precision_kv = long_requested
            && std::env::var("STRATA_NEMO_F16_KV").as_deref() != Ok("0")
            && d.parts[0].be.nemo_f16_kv();
        let mut path_checks = 0usize;
        let plan = match memory::plan_device_path(cfg, &breakdown, long_requested, low_precision_kv, |reserve| {
            path_checks += 1;
            let mut tracker = self.admission.borrow_mut();
            // Device K/V admission is mandatory for the device path. Dense loading can leave a
            // self-induced PSI burst (avg10 3-6) with tens of GiB available; check against the
            // planned reserve with the normal policy and relaxed PSI ceiling while preserving
            // Linux telemetry and swap-churn fail-closed checks and quiet recovery.
            let _ = path_checks;
            tracker.check_optional_headroom(pinned, 0, reserve, 0, 0, 10.0).map(|_| ())
        }) {
            Ok(plan) => plan,
            Err(e) => {
                crate::detail!("nemochonk: device K/V/sparse allocation refused: {e} (reserve {} MiB, pin charge {} MiB); using host path instead", breakdown.total >> 20, pinned >> 20);
                return None;
            }
        };
        if plan.dense_fallback {
            crate::detail!("nemochonk: dense device K/V fallback after long sparse admission refusal ({} rows, reserve {} MiB)", plan.rows, plan.reserve >> 20);
        }
        let long = plan.device_sparse;
        let rows = plan.rows;
        let reserve_left = plan.reserve.saturating_sub(plan.consumed);
        let f16_kv = long && low_precision_kv;
        if f16_kv {
            let attn = self.layers.iter().filter(|l| matches!(l.mixer, Mixer::Attn { .. })).count();
            crate::detail!("nemochonk: f16 target K/V/index caches: {} layers x {} positions, {} MiB instead of {} MiB",
                attn, rows, (attn * rows * (2*cfg.head_dim + cfg.idx_dim) * 2) >> 20, (attn * rows * (2*cfg.head_dim + cfg.idx_dim) * 4) >> 20);
        }
        let elem = if f16_kv { 2 } else { 4 };
        let alloc = |width| d.parts[0].be.alloc(elem * rows * width).ok();
        // One reusable 64 MiB score tile plus selected indices for 1024 rows.
        let sparse_work = if long { Some(d.parts[0].be.alloc(72 << 20).ok()?) } else { None };
        let mut layers = vec![];
        for l in &self.layers {
            let kv = match &l.mixer {
                Mixer::Attn { q, k, v, o, idx_k, k_norm, q_norm, .. } => {
                    if ![q, k, v, o, idx_k].iter().all(|m| ok(m)) { return None; }
                    Some(DevKv { kc: alloc(cfg.head_dim)?, vc: alloc(cfg.head_dim)?, ic: alloc(cfg.idx_dim)?,
                                 qw: nd::upload(d, &q_norm.0)?, qb: nd::upload(d, &q_norm.1)?,
                                 nw: nd::upload(d, &k_norm.0)?, nb: nd::upload(d, &k_norm.1)? })
                }
                Mixer::Gdp { .. } => None,
            };
            let ffn = match &l.ffn {
                Some((norm, h, f)) => {
                    let route = match f { Ffn::Moe { read_route, pre_norm, .. } => Some((nd::upload(d, read_route)?, nd::upload(d, pre_norm)?)), _ => None };
                    let rnorm = match f { Ffn::Moe { routed_norm, .. } => Some(nd::upload(d, routed_norm)?), _ => None };
                    let bias = match f { Ffn::Moe { bias, .. } => Some(nd::upload(d, bias)?), _ => None };
                    Some(DevFfn { norm: nd::upload(d, norm)?, hc: nd::hc_buf(d, &h.read, &h.write, &h.mix)?, route, rnorm, bias })
                }
                None => None,
            };
            layers.push(DevLayer { attn_norm: nd::upload(d, &l.attn_norm)?, attn_hc: nd::hc_buf(d, &l.hc_attn.read, &l.hc_attn.write, &l.hc_attn.mix)?, ffn, kv });
        }
        let head_screen = {
            let p = &d.parts[0];
            d.tensors(p, &[&[self.out_w][..]]).and_then(|(owned, ts)| {
                let hs = p.be.nemo_head_screen_build(&ts[0]);
                drop(owned);
                hs
            })
        };
        Some((nd::NemoDev { sparse_work, head_screen, f16_kv,
            n, xs: nd::zeros(d, 3 * n)?, cur: nd::zeros(d, n)?, fin: nd::zeros(d, 2 * n)?, upd: nd::zeros(d, n)?,
            q: nd::zeros(d, cfg.n_head * cfg.head_dim)?, k: nd::zeros(d, cfg.head_dim)?, v: nd::zeros(d, cfg.head_dim)?, ik: nd::zeros(d, cfg.idx_dim)?,
            att: nd::zeros(d, cfg.n_head * cfg.head_dim)?, logits: d.parts[0].be.alloc_readback(4 * cfg.n_vocab).or_else(|| nd::zeros(d, cfg.n_vocab))?,
            head_read: nd::upload(d, &self.head_read)?, out_norm: nd::upload(d, &self.out_norm)?, layers,
        }, reserve_left))
    }

    fn attn_dims(&self) -> super::dev::AttnDims {
        super::dev::AttnDims { nh: self.cfg.n_head, hd: self.cfg.head_dim, id: self.cfg.idx_dim }
    }

    /// The host `kv` is current (rows `0..dev_rows` come back from the device).
    fn kv_to_host(&mut self) {
        if !self.kv_dev { return; }
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        let nd = self.ndev.as_ref().unwrap();
        for il in 0..self.layers.len() {
            if nd.layers[il].kv.is_none() { continue; }
            // Drop the old host layer before downloading its replacement: keeping both whole-layer
            // vectors alive during `kv_down` would exceed the single-vector growth transient that
            // `host_kv_growth` reserves.
            self.kv[il] = Kv::default();
            let (k, v, idx) = nd.kv_down(&d, il, self.dev_rows, self.attn_dims()).expect("nemochonk: read back a K/V cache");
            self.kv[il] = Kv { k, v, idx, sparse: None };
        }
        self.kv_dev = false;
    }

    /// The device caches are current: `rows` rows of the host `kv` go up.
    fn kv_to_device(&mut self, rows: usize) {
        if self.kv_dev { return; }
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        let nd = self.ndev.as_ref().unwrap();
        for il in 0..self.layers.len() {
            if nd.layers[il].kv.is_none() { continue; }
            let kv = &self.kv[il];
            assert_eq!(kv.k.len(), rows * self.cfg.head_dim, "nemochonk: host K cache rows");
            nd.kv_up(&d, il, &kv.k, &kv.v, &kv.idx).expect("nemochonk: upload a K/V cache");
        }
        self.kv_dev = true;
        self.dev_rows = rows;
    }

    /// Make the host `rec` current (a CPU forward follows a run of GPU tokens).
    fn rec_to_host(&mut self) {
        if !self.on_device { return; }
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        for (il, g) in self.gdev.iter().enumerate() {
            let Some(g) = g else { continue };
            let (c, s) = d.nemo_gdp_get(g, self.rec[il].conv.len(), self.rec[il].state.len()).expect("nemochonk: read back a recurrent state");
            self.rec[il].conv = c;
            self.rec[il].state = s;
        }
        self.on_device = false;
    }

    /// Make the device copies current (GPU tokens follow a CPU forward).
    fn rec_to_device(&mut self) {
        if self.on_device { return; }
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        for (il, g) in self.gdev.iter().enumerate() {
            let Some(g) = g else { continue };
            d.nemo_gdp_set(g, &self.rec[il].conv, &self.rec[il].state).expect("nemochonk: upload a recurrent state");
        }
        self.on_device = true;
    }

    /// `gdp_gpu` next to the CPU `gdp` on a copy of the same state: prints the relative error of the layer's output and of
    /// the state it leaves. Returns the GPU's output.
    fn gdp_checked(&self, il: usize, curs: &[f32]) -> Vec<f32> {
        let (cl, sl) = (self.rec[il].conv.len(), self.rec[il].state.len());
        let g = self.gdev[il].as_ref().unwrap();
        let (c0, s0) = crate::deepseek::mat::dev::get().unwrap().lock().unwrap().nemo_gdp_get(g, cl, sl).unwrap();
        let mut rec = Rec { conv: c0, state: s0 };
        let rows: Vec<Vec<f32>> = curs.chunks_exact(self.cfg.n_embd).map(|c| c.to_vec()).collect();
        let want = self.gdp(il, &rows, &mut rec).pop().unwrap();
        let got = self.gdp_gpu(il, curs);
        let (c1, s1) = crate::deepseek::mat::dev::get().unwrap().lock().unwrap().nemo_gdp_get(g, cl, sl).unwrap();
        let rel = |a: &[f32], b: &[f32]| { let (n, d) = a.iter().zip(b).fold((0f64, 0f64), |(n, d), (x, y)| (n + ((x - y) as f64).powi(2), d + (*y as f64).powi(2))); (n / d.max(1e-30)).sqrt() };
        eprintln!("CHECK gdp layer {il}: out {:.2e} state {:.2e} conv {:.2e}", rel(&got, &want), rel(&s1, &rec.state), rel(&c1, &rec.conv));
        got
    }

    /// One token through recurrent layer `il` on the GPU, one round trip.
    fn gdp_gpu(&self, il: usize, cur: &[f32]) -> Vec<f32> {
        let Mixer::Gdp { q, k, v, o, gate, alpha, beta, .. } = &self.layers[il].mixer else { unreachable!() };
        let cfg = &self.cfg;
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        d.nemo_gdp_step(self.gdev[il].as_ref().unwrap(), [q, k, v, alpha, beta, gate], o, cur, cfg.n_group, cfg.d_state, cfg.d_value, HOUSEHOLDER, cfg.eps, 1e-6, cfg.decay_min)
            .expect("nemochonk: recurrent layer on the GPU")
    }

    /// A chunk of tokens through recurrent layer `il` on the GPU, one round trip (state and conv state stay on the device).
    fn gdp_chunk_gpu(&self, il: usize, curs: &[f32], nt: usize) -> Vec<f32> {
        let Mixer::Gdp { q, k, v, o, gate, alpha, beta, .. } = &self.layers[il].mixer else { unreachable!() };
        let cfg = &self.cfg;
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        let t0 = std::time::Instant::now();
        let y = d.nemo_gdp_chunk(self.gdev[il].as_ref().unwrap(), [q, k, v, alpha, beta, gate], o, curs, nt, cfg.n_group, cfg.d_state, cfg.d_value, HOUSEHOLDER, cfg.eps, cfg.decay_min)
            .expect("nemochonk: recurrent layer chunk on the GPU");
        CORE_NS.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        y
    }

    /// `gdp_chunk_gpu` next to the CPU `gdp` on a copy of the same state (`STRATA_NEMO_CHECK_GDP`): prints the relative errors.
    fn gdp_chunk_checked(&self, il: usize, curs: &[f32]) -> Vec<f32> {
        let (cl, sl) = (self.rec[il].conv.len(), self.rec[il].state.len());
        let g = self.gdev[il].as_ref().unwrap();
        let (c0, s0) = crate::deepseek::mat::dev::get().unwrap().lock().unwrap().nemo_gdp_get(g, cl, sl).unwrap();
        let mut rec = Rec { conv: c0, state: s0 };
        let nt = curs.len() / self.cfg.n_embd;
        let rows: Vec<Vec<f32>> = curs.chunks_exact(self.cfg.n_embd).map(|c| c.to_vec()).collect();
        let want: Vec<f32> = self.gdp(il, &rows, &mut rec).concat();
        let got = self.gdp_chunk_gpu(il, curs, nt);
        let (c1, s1) = crate::deepseek::mat::dev::get().unwrap().lock().unwrap().nemo_gdp_get(g, cl, sl).unwrap();
        let rel = |a: &[f32], b: &[f32]| { let (n, d) = a.iter().zip(b).fold((0f64, 0f64), |(n, d), (x, y)| (n + ((x - y) as f64).powi(2), d + (*y as f64).powi(2))); (n / d.max(1e-30)).sqrt() };
        eprintln!("CHECK gdp chunk of {nt} layer {il}: out {:.2e} state {:.2e} conv {:.2e}", rel(&got, &want), rel(&s1, &rec.state), rel(&c1, &rec.conv));
        got
    }

    pub fn step(&mut self, tok: u32) -> Vec<f32> {
        let logits = self.forward(&[tok], true);
        self.head_catch_up();
        logits
    }

    /// Dequantized row `tok` of `tok_embd`, kept in `emb_cache`.
    pub fn embed_tok(&self, tok: u32, dst: &mut [f32]) {
        let mut c = self.emb_cache.borrow_mut();
        if let Some(v) = c.get(&tok) { dst.copy_from_slice(v); return; }
        if c.len() >= EMB_CACHE { c.clear(); }
        let mut v = vec![0f32; self.tok_embd.cols];
        self.tok_embd.row_into(tok as usize, &mut v);
        dst.copy_from_slice(&v);
        c.insert(tok, v);
    }

    pub fn out_w(&self) -> &Mat<'a> { &self.out_w }

    pub fn has_dev_spec(&mut self) -> bool {
        self.open_gdev();
        !self.gdev.is_empty() && self.ndev.is_some()
    }

    /// Fused sparse attention dispatch count for differential testing.
    pub fn sparse_decode_calls(&self) -> usize { self.sparse_decode_calls }

    pub fn init_verify_snap(&mut self, max_nt: usize, n_taps: usize) -> anyhow::Result<VerifySnap> {
        self.init_verify_snap_ex(max_nt, n_taps, false)
    }

    /// Like `init_verify_snap`, but ignores a transient PSI spike from the model load/preload burst
    /// (still enforcing memory headroom and swap churn). Used by the MTP pair, whose snapshot is small
    /// and first made right after attach; a plain decode falls back where this refuses.
    pub fn init_verify_snap_relaxed(&mut self, max_nt: usize, n_taps: usize) -> anyhow::Result<VerifySnap> {
        self.init_verify_snap_ex(max_nt, n_taps, true)
    }

    fn init_verify_snap_ex(&mut self, max_nt: usize, n_taps: usize, relaxed: bool) -> anyhow::Result<VerifySnap> {
        use crate::deepseek::mat::dev;
        self.open_gdev();
        anyhow::ensure!(!self.gdev.is_empty() && self.ndev.is_some(), "nemochonk: GPU device path required for speculative verify");
        let cfg = &self.cfg;
        let (h, dk, dv, r) = (cfg.n_group, cfg.d_state, cfg.d_value, HOUSEHOLDER);
        let ch = h * (dk + r * (dk + dv));
        let state_len = h * dv * dk;
        // The device K/V path already consumed its share of the reserve; require the remainder
        // to stay available and fail explicitly rather than allocating verify buffers under pressure.
        let reserve = self.reserved_left;
        let pinned = self.pin_charge();
        // Direct callers may request a wider snapshot or more taps than planned.
        let rec = (0..cfg.n_layer).filter(|&il| cfg.recurrent(il)).count();
        let actual = memory::reserve_verify_snap(cfg, max_nt, n_taps, ch, state_len, rec);
        let planned = memory::reserve_breakdown(cfg, &self.reserve_opts).verify_snap;
        let need = actual.saturating_sub(planned);
        // Verify buffers are small and mandatory for speculative decode, and a preload burst
        // can leave avg10 PSI above the normal threshold while headroom is still large. Retry
        // for a bounded interval (normal policy, preserving the swap baseline), then fail closed.
        let verify_retry_ms = std::env::var("STRATA_NEMO_VERIFY_RETRY_MS").ok()
            .and_then(|v| v.parse::<u64>().ok()).unwrap_or(20_000).min(60_000);
        let mut verify_err = None;
        let mut admitted = false;
        if relaxed {
            let mut tr = self.admission.borrow_mut();
            match tr.check_optional_headroom_relaxed(pinned, need, reserve, 0, 0).map(|_| ()) {
                Ok(()) => admitted = true,
                Err(e) => verify_err = Some(e.to_string()),
            }
        } else {
            for attempt in 0..=(verify_retry_ms / 100) as u32 {
                let mut tr = self.admission.borrow_mut();
                match tr.check_normal(pinned, need, reserve, 0).map(|_| ()) {
                    Ok(()) => { admitted = true; break; }
                    Err(e) => {
                        verify_err = Some(e.to_string());
                        drop(tr);
                        if attempt as u64 * 100 >= verify_retry_ms { break; }
                        std::thread::sleep(std::time::Duration::from_millis(100));
                    }
                }
            }
        }
        if !admitted {
            anyhow::bail!("nemochonk: verify snapshot allocation refused by memory admission: {} (remaining reserve {} MiB, pin charge {} MiB)", verify_err.unwrap_or_default(), reserve >> 20, pinned >> 20);
        }
        let d_arc = dev::get().unwrap();
        let d = d_arc.lock().unwrap();
        let b = &*d.parts[0].be;
        b.graph_clear()?;
        static NEXT_GRAPH_TAG: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let graph_tag = NEXT_GRAPH_TAG.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut prev_conv = Vec::with_capacity(cfg.n_layer);
        let mut snap_qkv = Vec::with_capacity(cfg.n_layer);
        let mut snap_st = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            if cfg.recurrent(il) {
                prev_conv.push(Some(b.alloc(4 * 3 * ch)?));
                snap_qkv.push(Some(b.alloc(4 * max_nt * ch)?));
                // The anchor stays committed and the final state is already live.
                snap_st.push(Some(b.alloc(4 * max_nt.saturating_sub(1).max(1) * state_len)?));
            } else {
                prev_conv.push(None);
                snap_qkv.push(None);
                snap_st.push(None);
            }
        }
        let cur_buf = b.alloc(4 * max_nt * cfg.n_embd)?;
        let logits_bytes = 4 * max_nt * cfg.n_vocab;
        let logits_buf = match b.alloc_readback(logits_bytes) {
            Some(buf) => buf,
            None => b.alloc(logits_bytes)?,
        };
        let taps_dev = b.alloc(4 * max_nt * n_taps * cfg.n_embd)?;
        let tap_tmp = b.alloc(4 * max_nt * cfg.n_embd)?;
        let ones = b.alloc(4 * cfg.n_embd)?;
        b.put(&vec![1.0f32; cfg.n_embd], &ones, 0)?;
        let xs_dev = b.alloc(4 * max_nt * 3 * cfg.n_embd)?;
        let curs_dev = b.alloc(4 * max_nt * cfg.n_embd)?;
        let routed_dev = b.alloc(4 * max_nt * cfg.n_embd)?;
        let upd_dev = b.alloc(4 * max_nt * cfg.n_embd)?;
        let tiles = cfg.n_vocab.div_ceil(16);
        let tile_pairs = b.alloc(4 * 2 * max_nt * tiles)?;
        let argmax_pairs = b.alloc(4 * 2 * max_nt)?;
        Ok(VerifySnap {
            graph_tag, cap: max_nt, ch, state_len, prev_conv, snap_qkv, snap_st, cur_buf, logits_buf,
            taps_dev, tap_tmp, ones, xs_dev, curs_dev, routed_dev, upd_dev, tile_pairs, argmax_pairs,
            argmax_used: std::sync::atomic::AtomicBool::new(false),
        })
    }

    /// Supported prompt context bound for this model: the configured context capped at the
    /// accounted host K/V row limit (`memory::host_kv_rows`). Callers validating prompt or
    /// conversation length must use this instead of `cfg.n_ctx`, which may report the trained
    /// 1,048,576 context when `--ctx` is omitted while the host cache is capped at 262,144 rows.
    pub fn ctx_limit(&self) -> usize { memory::host_kv_rows(&self.cfg) }

    pub fn prefill_with_taps(
        &mut self,
        toks: &[u32],
        tap_layers: &[usize],
        on_taps: impl FnMut(&crate::deepseek::mat::dev::Dev, u64, usize) -> anyhow::Result<()>,
    ) -> anyhow::Result<Vec<f32>> {
        Ok(self.prefill_with_taps_cancelable(toks, tap_layers, on_taps, || false)?.unwrap_or_default())
    }

    /// Like `prefill_with_taps`, checking `cancelled()` before each chunk. When cancelled, stops cleanly
    /// at the chunk boundary leaving `self.toks`, `self.dev_rows` and already-committed taps consistent so
    /// the completed prefix remains cached for the next turn. Returns `Ok(None)` when cancelled.
    pub fn prefill_with_taps_cancelable(
        &mut self,
        toks: &[u32],
        tap_layers: &[usize],
        mut on_taps: impl FnMut(&crate::deepseek::mat::dev::Dev, u64, usize) -> anyhow::Result<()>,
        mut cancelled: impl FnMut() -> bool,
    ) -> anyhow::Result<Option<Vec<f32>>> {
        use crate::deepseek::mat::dev;
        // Reject an over-context prompt before opening the device path: `open_gdev` allocates
        // recurrent, K/V and sparse device buffers that are unnecessary for an invalid request.
        anyhow::ensure!(self.toks.len().saturating_add(toks.len()) <= memory::host_kv_rows(&self.cfg)
            && self.toks.len().saturating_add(toks.len()) <= self.cfg.n_ctx,
            "nemochonk: prefill_with_taps exceeds supported context ({} + {} tokens; host K/V limit {}, configured n_ctx {})",
            self.toks.len(), toks.len(), memory::host_kv_rows(&self.cfg), self.cfg.n_ctx);
        self.open_gdev();
        anyhow::ensure!(!self.gdev.is_empty() && self.ndev.is_some(),
            "nemochonk: GPU device path required for prefill_with_taps (recurrent device state or all-device attention path unavailable)");
        let chunk: usize = std::env::var("STRATA_NEMO_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(1024).min(4096).max(1);
        let n = self.cfg.n_embd;
        let chunk = chunk.min(toks.len().max(1));
        let n_taps = tap_layers.len();
        let (taps_dev, tap_tmp, ones) = {
            let d = dev::get().unwrap().lock().unwrap();
            let b = &*d.parts[0].be;
            let ones = b.alloc(4 * n)?;
            b.put(&vec![1.0f32; n], &ones, 0)?;
            (b.alloc(4 * chunk * n_taps * n)?, b.alloc(4 * chunk * n)?, ones)
        };
        let mut pace = PrefillPace::enabled();
        let mut done = 0usize;
        let mut out = vec![];
        while done < toks.len() {
            if cancelled() {
                self.hold_experts();
                return Ok(None);
            }
            let width = pace.as_mut().map_or(chunk, |p| p.next(self.toks.len(), chunk));
            let started = pace.as_ref().map(|_| std::time::Instant::now());
            let nt = (toks.len() - done).min(width.max(1));
            let last = done + nt == toks.len();
            let p0 = self.toks.len();
            self.toks.extend_from_slice(&toks[done..done + nt]);
            self.rec_to_device();
            let mut xs = Vec::with_capacity(nt * 3 * n);
            for &t in &toks[done..done + nt] {
                let mut emb = vec![0f32; n];
                self.embed_tok(t, &mut emb);
                for _ in 0..3 { xs.extend_from_slice(&emb); }
            }
            let t0 = std::time::Instant::now();
            out = self.forward_prefill_dev_ex(&xs, nt, p0, last, t0, None, Some((tap_layers, &taps_dev, &tap_tmp, &ones)), None, false);
            self.head_catch_up();
            {
                let d = dev::get().unwrap().lock().unwrap();
                on_taps(&d, taps_dev.addr(), nt)?;
            }
            if let (Some(p), Some(t)) = (&mut pace, started) {
                p.record(nt, chunk, t.elapsed().as_secs_f64());
            }
            done += nt;
            if !last { crate::term::prefilled(nt); }
        }
        self.reseed_experts();
        self.hold_experts();
        Ok(Some(out))
    }

    /// Prefill `toks` with target taps and return `(last_token_logits, all_taps)` where `all_taps` has
    /// `[token, tap, channel]` rows for every token in `toks`.
    pub fn prefill_with_taps_all(
        &mut self,
        toks: &[u32],
        tap_layers: &[usize],
    ) -> anyhow::Result<(Vec<f32>, Vec<f32>)> {
        let n = self.cfg.n_embd;
        let n_taps = tap_layers.len();
        let mut all = Vec::new();
        let out = self.prefill_with_taps(toks, tap_layers, |d, addr, nt| {
            let total = nt * n_taps * n;
            let buf = crate::backend::Buf::new(addr, 4 * total, ());
            all.extend_from_slice(&d.parts[0].be.get::<f32>(&buf, 0, total)?);
            Ok(())
        })?;
        Ok((out, all))
    }

    pub fn verify_block(&mut self, toks: &[u32], snap: &VerifySnap, tap_layers: &[usize]) -> anyhow::Result<usize> {
        self.verify_block_ex(toks, snap, tap_layers, false).map(|(p0, _)| p0)
    }

    /// Like `verify_block`, but for four rows requests the fused head+argmax path and returns
    /// `(p0, used_fused_argmax)`. The caller reads `read_verify_argmax` only when the flag is true,
    /// otherwise it falls back to the normal logits buffer and `read_verify_logits_topk`.
    pub fn verify_block_argmax(&mut self, toks: &[u32], snap: &VerifySnap, tap_layers: &[usize]) -> anyhow::Result<(usize, bool)> {
        self.verify_block_ex(toks, snap, tap_layers, true)
    }

    fn verify_block_ex(&mut self, toks: &[u32], snap: &VerifySnap, tap_layers: &[usize], head_argmax: bool) -> anyhow::Result<(usize, bool)> {
        let nt = toks.len();
        anyhow::ensure!(nt >= 1 && nt <= snap.cap, "verify_block: nt {nt} out of range 1..={}", snap.cap);
        let p0 = self.toks.len();
        anyhow::ensure!(p0 + nt <= self.cfg.n_ctx, "verify_block: ctx overflow ({p0} + {nt} > {})", self.cfg.n_ctx);
        anyhow::ensure!(p0 + nt <= memory::host_kv_rows(&self.cfg),
            "verify_block: host K/V row limit {} exceeded ({p0} + {nt}); host K/V above {} rows is unsupported",
            memory::host_kv_rows(&self.cfg), memory::DEVICE_SPARSE_MAX_CTX);
        self.open_gdev();
        anyhow::ensure!(!self.gdev.is_empty() && self.ndev.is_some(),
            "nemochonk: GPU device path required for speculative verify");
        self.rec_to_device();
        self.toks.extend_from_slice(toks);
        let n = self.cfg.n_embd;
        let mut xs = Vec::with_capacity(nt * 3 * n);
        for &t in toks {
            let mut emb = vec![0f32; n];
            self.embed_tok(t, &mut emb);
            for _ in 0..3 { xs.extend_from_slice(&emb); }
        }
        snap.argmax_used.store(false, std::sync::atomic::Ordering::Relaxed);
        let t0 = std::time::Instant::now();
        let _ = self.forward_prefill_dev_ex(
            &xs, nt, p0, false, t0, Some(snap),
            Some((tap_layers, &snap.taps_dev, &snap.tap_tmp, &snap.ones)),
            Some((&snap.cur_buf, &snap.logits_buf)),
            head_argmax,
        );
        Ok((p0, snap.argmax_used.load(std::sync::atomic::Ordering::Relaxed)))
    }

    /// Keep a nonempty prefix of the last verified block. The first token
    /// is already target-confirmed, including after switching tree branches.
    pub fn rollback_verify(&mut self, snap: &VerifySnap, p0: usize, accepted: usize) {
        use crate::deepseek::mat::dev;
        assert!(accepted > 0 && p0 + accepted <= self.toks.len(), "verification must retain the anchor");
        // Both recurrent kernels leave their live buffers at the end of the
        // verified block. Only a rejected suffix requires restoring snapshots.
        if p0 + accepted < self.toks.len() {
            let d_arc = dev::get().expect("verify device");
            let d = d_arc.lock().unwrap();
            let b = &*d.parts[0].be;
            b.batch(&mut || {
                for il in 0..self.cfg.n_layer {
                    if let (Some(g), Some(pc), Some(sq), Some(ss)) = (
                        self.gdev.get(il).and_then(|x| x.as_ref()),
                        snap.prev_conv[il].as_ref(), snap.snap_qkv[il].as_ref(), snap.snap_st[il].as_ref(),
                    ) {
                        b.nemo_restore_prefix([pc, sq, ss], [g.conv_buf(), g.state_buf()],
                            snap.ch, snap.state_len, accepted)?;
                    }
                }
                Ok(())
            }).expect("nemochonk: GDN rollback failed");
        }
        // Sparse verification appends every candidate to the host cache and GPU
        // mirror. Retain the accepted prefix in both, even across the dense boundary.
        if !self.kv_dev && p0 + accepted < self.toks.len() {
            let rows = p0 + accepted;
            for kv in &mut self.kv {
                kv.k.truncate(rows * self.cfg.head_dim);
                kv.v.truncate(rows * self.cfg.head_dim);
                kv.idx.truncate(rows * self.cfg.idx_dim);
                if let Some(c) = &mut kv.sparse { c.rows = c.rows.min(rows); }
            }
        }
        self.dev_rows = p0 + accepted;
        self.toks.truncate(p0 + accepted);
    }

    pub fn read_verify_logits_topk(&self, snap: &VerifySnap, nt: usize, k: usize) -> anyhow::Result<Option<Vec<(u32, f32)>>> {
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        d.parts[0].be.topk_rows(snap.logits_buf.addr(), self.cfg.n_vocab, nt, k)
    }

    /// All tokens at or above each row's min_p cutoff (precomputed from that row's max logit).
    pub fn read_verify_minp(&self, snap: &VerifySnap, nt: usize, cutoffs: &[f32], cap: usize) -> anyhow::Result<Option<Vec<Vec<(u32, f32)>>>> {
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        d.parts[0].be.nemo_minp_filter(snap.logits_buf.addr(), self.cfg.n_vocab, nt, cutoffs, cap)
    }

    /// Exact min_p candidates for all rows with device-side max/cutoff and one host readback.
    pub fn read_verify_minp_auto(&self, snap: &VerifySnap, nt: usize, min_p: f32, cap: usize) -> anyhow::Result<Option<Vec<Vec<(u32, f32)>>>> {
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        d.parts[0].be.nemo_minp_auto(snap.logits_buf.addr(), self.cfg.n_vocab, nt, min_p, cap)
    }

    pub fn read_verify_logits(&self, snap: &VerifySnap, nt: usize) -> anyhow::Result<Vec<f32>> {
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        d.parts[0].be.get::<f32>(&snap.logits_buf, 0, nt * self.cfg.n_vocab)
    }

    /// Reuse the normalized rows when the fused winner is the banned
    /// tool-call token. Only the output projection needs a second pass.
    pub fn read_verify_greedy(&self, snap: &VerifySnap, nt: usize, fused: bool, ban: Option<u32>) -> anyhow::Result<Vec<(u32, f32)>> {
        if fused {
            let winners = self.read_verify_argmax(snap, nt)?
                .ok_or_else(|| anyhow::anyhow!("invalid fused verification result"))?;
            if !winners.iter().any(|w| Some(w.0) == ban) { return Ok(winners); }
            let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
            let part = &d.parts[0];
            let (_owned, weights) = d.tensors(part, &[&[self.out_w][..]])
                .ok_or_else(|| anyhow::anyhow!("missing verification head"))?;
            part.be.gemvn(&weights[0], snap.cur_buf.addr(), self.out_w.cols, snap.logits_buf.addr(), self.out_w.rows, nt)?;
        }
        let stride = if ban.is_some() { 2 } else { 1 };
        let mut top = self.read_verify_logits_topk(snap, nt, stride)?
            .ok_or_else(|| anyhow::anyhow!("missing verification logits"))?;
        if let Some(banned) = ban {
            top = top.chunks_exact(2).map(|pair| if pair[0].0 == banned { pair[1] } else { pair[0] }).collect();
        }
        Ok(top)
    }

    /// Read the fused four-row head argmax pairs as `(token, logit)` top-1 rows.
    pub fn read_verify_argmax(&self, snap: &VerifySnap, nt: usize) -> anyhow::Result<Option<Vec<(u32, f32)>>> {
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        let raw = d.parts[0].be.get::<i32>(&snap.argmax_pairs, 0, 2 * nt)?;
        let mut out = Vec::with_capacity(nt);
        for t in 0..nt {
            let v = f32::from_bits(raw[2 * t] as u32);
            let idx = raw[2 * t + 1];
            if idx < 0 || idx as usize >= self.cfg.n_vocab || !v.is_finite() { return Ok(None); }
            out.push((idx as u32, v));
        }
        Ok(Some(out))
    }

    /// Run `toks` through the model; logits only for the last one. All but the last go in chunks of
    /// `STRATA_NEMO_CHUNK` tokens (default 1024; a tensor dump takes the prompt whole).
    ///
    /// Infallible-API contract: host K/V append panics with a clear limit message if the total
    /// context exceeds `min(n_ctx, 262144)` (the supported host K/V row limit). Callers with
    /// untrusted lengths should use `prefill_with_taps`/`verify_block`, which return an error
    /// before allocating, or pre-check `host_kv_rows`.
    pub fn prefill(&mut self, toks: &[u32]) -> Vec<f32> {
        self.prefill_cancelable(toks, || false).unwrap_or_default()
    }

    /// Like `prefill`, checking `cancelled()` before each chunk and preserving the completed prefix on cancel.
    pub fn prefill_cancelable(&mut self, toks: &[u32], mut cancelled: impl FnMut() -> bool) -> Option<Vec<f32>> {
        let mut chunk: usize = std::env::var("STRATA_NEMO_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(if self.dumping() { usize::MAX } else { 1024 });
        if !self.host_kv_reserved && self.ndev.as_ref().is_some_and(|nd| nd.sparse_work.is_some()) {
            // The long sparse device attention path tiles `scores`/`ids` in slices of at most 1024 rows,
            // supporting chunks up to 4096 tokens without overflowing the 72 MiB `sparse_work` buffer.
            chunk = chunk.min(4096);
        }
        let mut pace = PrefillPace::enabled().filter(|_| !self.dumping());
        let mut done = 0;
        while done < toks.len() {
            if cancelled() {
                self.hold_experts();
                return None;
            }
            let width = pace.as_mut().map_or(chunk, |p| p.next(self.toks.len(), chunk));
            let started = pace.as_ref().map(|_| std::time::Instant::now());
            let n = (toks.len() - done).min(width.max(1));
            let last = done + n == toks.len();
            let out = self.forward(&toks[done..done + n], last);
            self.head_catch_up();
            if let (Some(p), Some(t)) = (&mut pace, started) {
                p.record(n, chunk, t.elapsed().as_secs_f64());
            }
            done += n;
            if last {
                self.reseed_experts();
                self.hold_experts();
                return Some(out);
            }
            crate::term::prefilled(n);
        }
        Some(vec![])
    }

    /// With `--fixed-experts`, settles which experts are in VRAM: fills the room the first prompt left, then keeps the
    /// placement for the life of the model. Runs after the first `prefill`; `serve` also calls it before its first
    /// request, for `STRATA_WARMUP=0`. Does nothing without the flag.
    pub fn hold_experts(&mut self) {
        if !self.fixed || self.held { return; }
        // The device copies of the recurrent layers come first, as in a prompt: the experts get what is left.
        self.open_gdev();
        let ne = self.cfg.n_expert;
        // Expert by expert across the layers, so that no layer is left without.
        'fill: for e in 0..ne {
            for l in &self.layers {
                let Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) = &l.ffn else { continue };
                if crate::deepseek::mat::budget_left() < (up_exps.data.len() + down_exps.data.len()) / ne { break 'fill; }
                up_exps.expert_opt(e, ne, false);
                down_exps.expert_opt(e, ne, false);
            }
        }
        self.held = true;
    }

    /// A trunk layer, or the MTP head's layer at index `cfg.n_layer`.
    fn layer_at(&self, il: usize) -> &Layer<'a> {
        if il < self.layers.len() { &self.layers[il] } else { &self.mtp.as_ref().expect("nemochonk: MTP head").layer }
    }

    /// Append K, V and indexer keys of `nt` rows to a head/attention cache without running attention.
    fn kv_extend(&self, il: usize, kv: &mut Kv, kp: &[f32], vp: &[f32], ik: &[f32], nt: usize) {
        let Mixer::Attn { k_norm, .. } = &self.layer_at(il).mixer else { unreachable!() };
        let cfg = &self.cfg;
        let (hd, id) = (cfg.head_dim, cfg.idx_dim);
        let max_rows = memory::host_kv_rows(cfg);
        let host_rows = kv.k.len() / hd + nt;
        memory::reserve_host_kv_rows(&mut kv.idx, host_rows, id, max_rows).expect("nemochonk: host K/V cache allocation");
        memory::reserve_host_kv_rows(&mut kv.k, host_rows, hd, max_rows).expect("nemochonk: host K/V cache allocation");
        memory::reserve_host_kv_rows(&mut kv.v, host_rows, hd, max_rows).expect("nemochonk: host K/V cache allocation");
        let mut nk = vec![0f32; id];
        for t in 0..nt {
            layer_norm(&ik[t * id..(t + 1) * id], &k_norm.0, &k_norm.1, cfg.norm_eps, &mut nk);
            kv.idx.extend(round_f16(&nk));
            kv.k.extend(round_f16(&kp[t * hd..(t + 1) * hd]));
            kv.v.extend(round_f16(&vp[t * hd..(t + 1) * hd]));
        }
    }

    /// Stop drafting with the MTP head after a state restore that did not preserve its cache.
    pub fn mtp_deactivate(&mut self) {
        if let Some(h) = &mut self.mtp { h.deactivate(); }
        self.rows.clear();
    }
    /// After a prompt: the expert cache takes the experts the prompt used most (`Dev::reseed`), so decode starts with
    /// them instead of whatever the first chunk touched first. `STRATA_NEMO_RESEED` caps the experts copied (0: off);
    /// `STRATA_NEMO_NOADMIT` and `--fixed-experts` keep the cache as it is.
    fn reseed_experts(&self) {
        let max: usize = std::env::var("STRATA_NEMO_RESEED").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
        let (uses, nt) = std::mem::take(&mut *self.uses.lock().unwrap());
        let hot_mb = self.hot_mb;
        if hot_mb > 0 {
            if !self.hot_seeded.swap(true, std::sync::atomic::Ordering::Relaxed) {
                *self.hot_uses.lock().unwrap() = Default::default();
                self.seed_hot_experts(&uses, hot_mb);
            } else {
                let mut hu = self.hot_uses.lock().unwrap();
                hu.0 = uses;
                hu.1 = nt.max(1.0);
            }
            return;
        }
        if self.fixed || max == 0 || nt < 64.0 || std::env::var_os("STRATA_NEMO_NOADMIT").is_some() { return; }
        let Some(d) = crate::deepseek::mat::dev::get() else { return };
        let (t0, ne) = (std::time::Instant::now(), self.cfg.n_expert);
        let mut all = vec![];
        for il in 0..uses.len() / ne {
            let Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) = &self.layer_at(il).ffn else { continue };
            let mat = |m: Mat<'a>| (m.data, m.ty, m.rows, m.cols, m.scale);
            for e in 0..ne { all.push(([mat(up_exps.expert_host(e, ne)), mat(down_exps.expert_host(e, ne))], uses[il * ne + e] / nt)); }
        }
        // A swap costs about one CPU expert run a few times over: it must save a use in some 50 tokens.
        let n = {
            let mut d = d.lock().unwrap();
            let _ = d.parts[0].be.sync();
            d.reseed(&all, 0.02, max)
        };
        if std::env::var_os("STRATA_DS_PROF").is_some() { eprintln!("PROF reseed: {n} experts in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3); }
    }

    /// Seed a bounded VRAM hot-expert cache for layers that have no bulk/zero-copy coverage, using the prompt's
    /// expert-use counts. Selected experts stay resident for decode; the remaining capacity fills missed routed
    /// experts on first use, and later decode hotness swaps slots via `Dev::reseed`.
    fn seed_hot_experts(&self, uses: &[f32], hot_mb: usize) {
        let Some(d) = crate::deepseek::mat::dev::get() else { return };
        let ne = self.cfg.n_expert;
        let t0 = std::time::Instant::now();
        let mut staged = vec![false; self.layers.len()];
        {
            let mut dev = d.lock().unwrap();
            for (il, l) in self.layers.iter().enumerate() {
                if let Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) = &l.ffn {
                    staged[il] = !dev.nemo_bulk_has(up_exps.data.as_ptr() as usize)
                        && !dev.nemo_bulk_has(down_exps.data.as_ptr() as usize);
                }
            }
            if !staged.iter().any(|&x| x) { return; }
            dev.set_fill_cap(hot_mb.saturating_mul(1 << 20));
            dev.set_deny_expert_fill(false);
        }
        // Rank experts within each staged layer, then merge by count so equal-count experts spread across layers.
        let mut cands: Vec<(f32, usize, usize, usize, usize)> = Vec::new();
        for il in 0..self.layers.len() {
            if !staged[il] { continue; }
            let Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) = &self.layers[il].ffn else { continue };
            let pair = up_exps.rows / ne * up_exps.ty.row_bytes(up_exps.cols as u64)
                + down_exps.rows / ne * down_exps.ty.row_bytes(down_exps.cols as u64);
            let mut ids: Vec<(f32, usize)> = (0..ne).map(|e| (uses.get(il * ne + e).copied().unwrap_or(0.0), e)).collect();
            ids.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            for (rank, (count, e)) in ids.into_iter().enumerate() {
                if count <= 0.0 { break; }
                cands.push((count, rank, il, e, pair));
            }
        }
        cands.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        let budget = hot_mb.saturating_mul(1 << 20);
        let (mut used, mut seeded, mut uploaded) = (0usize, 0usize, 0usize);
        for &(_count, _rank, il, e, pair) in &cands {
            if used.saturating_add(pair) > budget { continue; }
            let Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) = &self.layers[il].ffn else { continue };
            let up = up_exps.expert_opt(e, ne, false);
            let down = down_exps.expert_opt(e, ne, false);
            used += pair;
            if up.gpu.is_some_and(|g| g != crate::deepseek::mat::dev::STAGED)
                && down.gpu.is_some_and(|g| g != crate::deepseek::mat::dev::STAGED)
            {
                seeded += 1;
                uploaded += pair;
            }
        }
        if std::env::var_os("STRATA_NEMO_HOT_TRACE").is_some() {
            eprintln!("HOT_SEED budget={hot_mb}MiB seeded={seeded} uploaded={:.1}MiB candidates={} in {:.0} ms",
                uploaded as f64 / 1048576.0, cands.len(), t0.elapsed().as_secs_f64() * 1e3);
        }
    }

    /// Periodically swap the staged-layer hot-expert slots using actual decode use counts (`STRATA_NEMO_HOT_MB`
    /// enables the cache; `STRATA_NEMO_HOT_EVERY` steps per adaptation, `STRATA_NEMO_HOT_SWAPS` max swaps per step).
    fn maybe_adapt_hot(&mut self) {
        if !self.hot_enabled { return; }
        let every = self.hot_every;
        if every == 0 { return; }
        let (freq, step) = {
            let mut hu = self.hot_uses.lock().unwrap();
            hu.1 += 1.0;
            let step = hu.1 as u64;
            if step % every != 0 { return; }
            let total = hu.1.max(1.0);
            let freq: Vec<f32> = hu.0.iter().map(|&c| c / total).collect();
            (freq, step)
        };
        let Some(dev) = crate::deepseek::mat::dev::get() else { return };
        let ne = self.cfg.n_expert;
        let staged: Vec<usize> = {
            let d = dev.lock().unwrap();
            self.layers.iter().enumerate().filter_map(|(il, l)| match &l.ffn {
                Some((_, _, Ffn::Moe { up_exps, down_exps, .. }))
                    if !d.nemo_bulk_has(up_exps.data.as_ptr() as usize)
                        && !d.nemo_bulk_has(down_exps.data.as_ptr() as usize) => Some(il),
                _ => None,
            }).collect()
        };
        if staged.is_empty() { return; }
        let mut all: Vec<([(&[u8], crate::quant::GgmlType, usize, usize, f32); 2], f32)> = Vec::with_capacity(staged.len() * ne);
        for &il in &staged {
            let Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) = &self.layers[il].ffn else { continue };
            let mat = |m: Mat<'a>| (m.data, m.ty, m.rows, m.cols, m.scale);
            for e in 0..ne {
                let n = freq.get(il * ne + e).copied().unwrap_or(0.0);
                all.push(([mat(up_exps.expert_host(e, ne)), mat(down_exps.expert_host(e, ne))], n));
            }
        }
        let gain = self.hot_gain;
        let swaps = self.hot_swaps;
        let t0 = std::time::Instant::now();
        let n = {
            let mut d = dev.lock().unwrap();
            let _ = d.parts[0].be.sync();
            d.reseed(&all, gain, swaps)
        };
        if n > 0 && std::env::var_os("STRATA_NEMO_HOT_TRACE").is_some() {
            eprintln!("HOT_ADAPT step={step} swapped={n} in {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
        }
    }

    /// Adds a prompt chunk's uses of layer `il`'s experts to `uses`.
    fn count_uses(&self, il: usize, nt: usize, by_e: &std::collections::BTreeMap<usize, Vec<(usize, usize)>>) {
        let ne = self.cfg.n_expert;
        let mut u = self.uses.lock().unwrap();
        let (uses, total) = &mut *u;
        uses.resize((self.layers.len() + self.mtp.is_some() as usize) * ne, 0.0);
        // The first layer with experts starts a chunk.
        if (0..il).all(|l| !matches!(self.layers[l].ffn, Some((_, _, Ffn::Moe { .. })))) {
            uses.iter_mut().for_each(|x| *x *= 0.5);
            *total = 0.5 * *total + nt as f32;
        }
        for (&e, t) in by_e { uses[il * ne + e] += t.len() as f32; }
    }


    /// Expert `e`'s two matrices with their VRAM slots. A miss takes free room, and has no slot when there is none.
    /// Once `held`, a miss takes nothing, and an expert with one matrix in VRAM counts as a miss.
    fn cached_expert<'m>(&self, up_exps: &Mat<'m>, down_exps: &Mat<'m>, e: usize) -> (Mat<'m>, Mat<'m>) {
        let ne = self.cfg.n_expert;
        if self.held {
            let (up, down) = (up_exps.expert_host(e, ne), down_exps.expert_host(e, ne));
            let resident = crate::deepseek::mat::dev::get().is_some_and(|d| {
                let d = d.lock().unwrap();
                d.resident(up.data) && d.resident(down.data)
            });
            if !resident { return (up, down); }
        }
        (up_exps.expert_opt(e, ne, false), down_exps.expert_opt(e, ne, false))
    }

    /// `STRATA_NEMO_CHECK_DEV=1`: each all-device decode token is also run on the host path from the same state, and
    /// the logits are compared.
    fn forward(&mut self, toks: &[u32], want: bool) -> Vec<f32> {
        let p0 = self.toks.len();
        if std::env::var_os("STRATA_NEMO_CHECK_DEV").is_some() && toks.len() == 1 && want && !self.dumping() && !self.force_host {
            self.open_gdev();
            if self.ndev.is_some() && p0 < self.cfg.n_ctx {
                self.rec_to_host();
                self.kv_to_host();
                let (rec, kv) = (self.rec.clone(), self.kv.clone());
                self.force_host = true;
                self.chk.clear();
                self.chk_mid.clear();
                let want_l = self.forward_inner(toks, want);
                self.force_host = false;
                self.rec = rec;
                self.kv = kv;
                self.toks.truncate(p0);
                self.on_device = false;
                self.kv_dev = false;
                let got = self.forward_inner(toks, want);
                let (num, den) = got.iter().zip(&want_l).fold((0f64, 0f64), |(n, d), (a, b)| (n + ((a - b) as f64).powi(2), d + (*b as f64).powi(2)));
                let top = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|x| x.0).unwrap();
                eprintln!("CHECK dev token {p0}: logits rel err {:.2e}, argmax {} vs {}", (num / den.max(1e-30)).sqrt(), top(&got), top(&want_l));
                return got;
            }
        }
        self.forward_inner(toks, want)
    }

    /// Device MoE stage 2 consumes GPU slots directly or groups host routes by expert, then writes the
    /// finish into `upd_dev`. False when an expert is not resident or the device objects are incomplete (caller falls back).
    fn dev_moe_stage2(&self, il: usize, nt: usize, job: crate::deepseek::mat::dev::NemoJob, upd_dev: u64, count_uses: bool) -> bool {
        let cfg = &self.cfg;
        let k = cfg.n_used;
        use crate::deepseek::mat::dev::NemoRoutes;
        let (routes, latent, shared, bufs) = job;
        let (ids, wts) = match routes {
            NemoRoutes::Host(ids, wts) => (ids, wts),
            NemoRoutes::Device { ids, wts, inv, sched, sh_down, sh_up } => {
                let Some((_, _, Ffn::Moe { up_exps, down_exps, lat_up, up_sh, down_sh, .. })) = &self.layers[il].ffn else { return false };
                let Some(rnorm) = self.ndev.as_ref().unwrap().layers[il].ffn.as_ref().and_then(|f| f.rnorm.as_ref()) else { return false };
                let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
                return d.nemo_direct_experts(up_exps, down_exps, lat_up, (Some(up_sh), Some(down_sh)), (sh_down, sh_up),
                    nt, k, ids, wts, inv, sched, latent,
                    shared, bufs, rnorm.addr(), upd_dev, RELU_CLAMP, cfg.eps).is_some();
            }
        };
        // Teacher-forced route trace. Use grouped prefill so this adds no device readbacks.
        if std::env::var_os("STRATA_NEMO_ROUTE_TRACE").is_some()
            && let Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) = &self.layers[il].ffn {
            let pair_bytes = (up_exps.data.len() + down_exps.data.len()) / cfg.n_expert;
            eprintln!("nemo_routes layer={il} nt={nt} k={k} bytes={pair_bytes} ids={ids:?}");
        }
        let mut by_e: std::collections::BTreeMap<usize, Vec<(usize, usize, f32)>> = Default::default();
        for t in 0..nt {
            let base = t * k;
            for j in 0..k {
                let e = ids[base + j] as usize;
                let w = wts[base + j];
                by_e.entry(e).or_default().push((t, j, w));
            }
        }
        if count_uses {
            let counts: std::collections::BTreeMap<usize, Vec<(usize, usize)>> = by_e.iter()
                .map(|(&e, uses)| (e, uses.iter().map(|&(t, j, _)| (t, j)).collect())).collect();
            self.count_uses(il, nt, &counts);
        }
        if std::env::var_os("STRATA_NEMO_USES").is_some() {
            static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !ONCE.swap(true, std::sync::atomic::Ordering::Relaxed) {
                let (mut hist, mut t32, mut tadapt) = ([0usize; 4], 0usize, 0usize);
                for uses in by_e.values() {
                    let u = uses.len();
                    hist[if u <= 8 { 0 } else if u <= 16 { 1 } else if u <= 32 { 2 } else { 3 }] += 1;
                    t32 += u.div_ceil(32);
                    tadapt += if u <= 8 { u.div_ceil(8) } else if u <= 16 { u.div_ceil(16) } else { u.div_ceil(32) };
                }
                eprintln!("USES il {il}: experts {} uses {} hist [<=8,<=16,<=32,>32] {:?} tiles32 {} tiles_adapt {}", by_e.len(), nt * k, hist, t32, tadapt);
            }
        }
        let mut d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        let (ups, downs, pairs, lat_up_m) = {
            let l = &self.layers[il];
            let Some((_, _, Ffn::Moe { up_exps, down_exps, lat_up, .. })) = &l.ffn else { return false; };
            let (mut ups, mut downs, mut pairs) = (Vec::with_capacity(by_e.len()), Vec::with_capacity(by_e.len()), Vec::with_capacity(by_e.len()));
            let resident = |m: &Mat| m.gpu.is_some_and(|g| g != crate::deepseek::mat::dev::STAGED);
            let stage_dev = std::env::var_os("STRATA_NEMO_NO_DEV_STAGE").is_none();
            let (up_bulk, dn_bulk) = (d.nemo_bulk_has(up_exps.data.as_ptr() as usize), d.nemo_bulk_has(down_exps.data.as_ptr() as usize));
            let up_group = (up_exps.data.as_ptr() as usize, up_exps.data.len());
            let dn_group = (down_exps.data.as_ptr() as usize, down_exps.data.len());
            for (&e, uses) in by_e.iter_mut() {
                let mut up = up_exps.expert_host(e, cfg.n_expert);
                let mut dn = down_exps.expert_host(e, cfg.n_expert);
                up.gpu = d.expert_grouped(up_group, up.data, up.ty, up.rows, up.cols, up.scale, false);
                dn.gpu = d.expert_grouped(dn_group, dn.data, dn.ty, dn.rows, dn.cols, dn.scale, false);
                let (up_res, dn_res) = (resident(&up), resident(&dn));
                if !up_res || !dn_res {
                    if !stage_dev { return false; }
                    if !up_res { if !up_bulk { /* stream/madvise below */ } up = up.staged(); }
                    if !dn_res { if !dn_bulk { /* stream/madvise below */ } dn = dn.staged(); }
                }
                ups.push(up);
                downs.push(dn);
                pairs.push(std::mem::take(uses));
            }
            (ups, downs, pairs, *lat_up)
        };
        if ups.is_empty() { return false; }
        let nd = self.ndev.as_ref().unwrap();
        let Some(rnorm) = nd.layers[il].ffn.as_ref().and_then(|f| f.rnorm.as_ref()).map(|b| b.addr()) else { return false };
        let n = ups.len();
        let staged = |m: &Mat| m.gpu == Some(crate::deepseek::mat::dev::STAGED);
        if let Some(s) = self.stream.as_ref() {
            s.pin_layer(il);
            // Queue all staged reads first so the reader pool overlaps them, then wait/fetch ready slabs.
            for m in ups.iter().chain(downs.iter()) {
                if !staged(m) { continue; }
                match s.prefetch_mat(m, il) {
                    Some(crate::expert_stream::Request::Queued | crate::expert_stream::Request::AlreadyQueued | crate::expert_stream::Request::Ready) => {}
                    _ => crate::weights::will_need(m.data.as_ptr() as usize, m.data.len()),
                }
            }
            let mut slabs: Vec<Option<std::sync::Arc<crate::expert_stream::Slab>>> = vec![None; 2 * n];
            for (idx, m) in ups.iter().chain(downs.iter()).enumerate() {
                if staged(m) { slabs[idx] = s.slab_for_mat(m); }
            }
            let overrides: Vec<Option<&[u8]>> = (0..2 * n).map(|idx| {
                let m = if idx < n { &ups[idx] } else { &downs[idx - n] };
                slabs[idx].as_ref().filter(|s| s.bytes().len() >= m.data.len()).map(|s| &s.bytes()[..m.data.len()])
            }).collect();
            let res = d.nemo_moe_chunk_experts_dev(&ups, &downs, &pairs, il, latent, nt, k, RELU_CLAMP, bufs[0], bufs[1], bufs[2],
                &lat_up_m, rnorm, shared, upd_dev, cfg.eps, &overrides).is_some();
            s.unpin_layer(il);
            res
        } else {
            for m in ups.iter().chain(downs.iter()) {
                if staged(m) { crate::weights::will_need(m.data.as_ptr() as usize, m.data.len()); }
            }
            d.nemo_moe_chunk_experts_dev(&ups, &downs, &pairs, il, latent, nt, k, RELU_CLAMP, bufs[0], bufs[1], bufs[2],
                &lat_up_m, rnorm, shared, upd_dev, cfg.eps, &[]).is_some()
        }
    }

    /// Prompt chunk with the hyper-connection streams resident on the device. Recurrent layers run fully on the device
    /// (batched stream read/write, GDN chunk and dense FFN; MoE FFN uses the shared GPU writer); attention layers run on
    /// the host from one download/upload of the streams so their host K/V cache stays authoritative.
    fn forward_prefill_dev(&mut self, xs0: &[f32], nt: usize, p0: usize, want: bool, t0: std::time::Instant) -> Vec<f32> {
        self.forward_prefill_dev_ex(xs0, nt, p0, want, t0, None, None, None, false)
    }
    #[allow(clippy::too_many_arguments)]
    fn forward_prefill_dev_ex(
        &mut self,
        xs0: &[f32],
        nt: usize,
        p0: usize,
        want: bool,
        t0: std::time::Instant,
        snap: Option<&VerifySnap>,
        tap_cfg: Option<(&[usize], &crate::backend::Buf, &crate::backend::Buf, &crate::backend::Buf)>,
        batch_head: Option<(&crate::backend::Buf, &crate::backend::Buf)>,
        head_argmax: bool,
    ) -> Vec<f32> {
        use crate::deepseek::mat::dev;
        let lock = || dev::get().unwrap().lock().unwrap();
        let f16_kv = self.ndev.as_ref().is_some_and(|nd| nd.f16_kv);
        let sparse = p0 + nt > super::dev::CTX || std::env::var_os("STRATA_NEMO_FORCE_SPARSE").is_some();
        let dev_attn = (!sparse || (nt <= 4096 && p0 + nt <= self.cfg.n_ctx
            && self.ndev.as_ref().is_some_and(|nd| nd.sparse_work.is_some()))) && std::env::var_os("STRATA_NEMO_NO_DEV_ATTN").is_none()
            && self.cfg.head_dim <= 256 && self.cfg.idx_dim <= 256
            && self.ndev.as_ref().is_some_and(|nd| {
                let d = lock();
                d.parts.first().is_some_and(|p| p.be.nemo_sparse_ok())
                    && self.layers.iter().enumerate().all(|(il, l)| match &l.mixer {
                    Mixer::Attn { q, k, v, o, idx_k, .. } => {
                        nd.layers[il].kv.is_some()
                            && [q, k, v, o, idx_k].iter().all(|m| d.part_of(m) == Some(0) && m.gpu != Some(dev::STAGED))
                    }
                    _ => true,
                })
            });
        if dev_attn {
            self.kv_to_device(p0);
        } else {
            self.kv_to_host();
        }
        let cfg = &self.cfg;
        let (n, eps, h, dk, dv, r) = (cfg.n_embd, cfg.eps, cfg.n_group, cfg.d_state, cfg.d_value, HOUSEHOLDER);
        let dev_moe = std::env::var_os("STRATA_NEMO_NODEV_MOE").is_none();
        // Direct expert GEMVs need no host route readback. Verification uses them for narrow widths;
        // single-token decode (including the device-sparse path past the dense window) uses the same
        // fused route when every selected expert is bulk-resident/mapped.
        let direct_moe = (snap.is_some()
            && std::env::var_os("STRATA_NEMO_GROUP_VERIFY").is_none()
            && (nt <= 4 || (nt <= 16 && std::env::var_os("STRATA_NEMO_DIRECT_WIDE").is_some())))
            || (snap.is_none() && nt == 1 && std::env::var_os("STRATA_NEMO_NO_DIRECT_DECODE").is_none());
        let reuse_scratch = snap.filter(|_| std::env::var_os("STRATA_NEMO_NO_VERIFY_SCRATCH").is_none());
        let (xs_dev, curs_dev, routed_dev, upd_dev) = if let Some(s) = reuse_scratch {
            let bufs = (s.xs_dev.clone(), s.curs_dev.clone(), s.routed_dev.clone(), s.upd_dev.clone());
            let d = lock();
            d.parts[0].be.put(xs0, &bufs.0, 0).expect("nemochonk: prefill stream upload");
            bufs
        } else {
            let d = lock();
            let b = &*d.parts[0].be;
            let (xs_dev, curs_dev, routed_dev, upd_dev) = (
                b.alloc(4 * nt * 3 * n).expect("nemochonk: prefill streams buffer"),
                b.alloc(4 * nt * n).expect("nemochonk: prefill block buffer"),
                b.alloc(4 * nt * n).expect("nemochonk: prefill route buffer"),
                b.alloc(4 * nt * n).expect("nemochonk: prefill output buffer"));
            b.put(xs0, &xs_dev, 0).expect("nemochonk: prefill stream upload");
            (xs_dev, curs_dev, routed_dev, upd_dev)
        };
        let stages = snap.is_some() && crate::backend::profile_stages();
        let mark = |label| {
            if stages { lock().parts[0].be.profile_mark(label).expect("verify timestamp"); }
        };
        mark("");
        let prefer_no_graph = lock().parts[0].be.prefer_no_graph()
            && std::env::var_os("STRATA_NEMO_VERIFY_GRAPH").is_none();
        let graph_env_ok = !stages && snap.is_some() && dev_moe && direct_moe && reuse_scratch.is_some()
            && !self.dumping()
            && !prefer_no_graph
            && std::env::var_os("STRATA_NEMO_NO_VERIFY_GRAPH").is_none()
            && std::env::var_os("STRATA_NEMO_VERIFY_REPLAY").is_none()
            && !dev::route_diag_enabled();
        let graph_ready = graph_env_ok && lock().reserve_nemo_scratch(1 << 20).is_some();
        if snap.is_some() {
            crate::detail!("nemochonk verify: nt={nt} direct_moe={} group_verify={} graph_env_ok={} graph_ready={} f16_kv={}",
                u8::from(direct_moe), u8::from(std::env::var_os("STRATA_NEMO_GROUP_VERIFY").is_some()),
                u8::from(graph_env_ok), u8::from(graph_ready), u8::from(f16_kv));
        }
        let mut prefetched = false;
        for il in 0..cfg.n_layer {
            // Host expert fallback reads activations. Such a layer cannot be
            // captured in a replayable GPU command buffer.
            let graph_ready = graph_ready && match &self.layers[il].ffn {
                Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) => lock().nemo_resident_pair(up_exps, down_exps),
                _ => true,
            };
            let have_prefetch = prefetched;
            let is_gdp = matches!(self.layers[il].mixer, Mixer::Gdp { .. });
            if is_gdp {
                let graph_key = snap.map(|s| {
                    0x4E43_0000_0000_0000u64
                        ^ s.graph_tag.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(27)
                        ^ ((il as u64) << 40) ^ ((nt as u64) << 32)
                }).unwrap_or(0);
                let run_gdp = || -> anyhow::Result<bool> {
                    let mut moe_host: Option<(Vec<f32>, Vec<f32>)> = None;
                    let mut moe_job: Option<crate::deepseek::mat::dev::NemoJob> = None;
                    let mut next_prefetched = false;
                    {
                        let d = lock();
                        let b = &*d.parts[0].be;
                        let nd = self.ndev.as_ref().unwrap();
                        let nl = &nd.layers[il];
                        if !have_prefetch {
                            let read = [nl.attn_hc.read(), nl.attn_norm.addr(), curs_dev.addr()];
                            let r = if let Some((rw, rn)) = nl.ffn.as_ref().and_then(|f| f.route.as_ref()) {
                                b.nemo_read_pair(xs_dev.addr(), [read, [rw.addr(), rn.addr(), routed_dev.addr()]], n, eps, nt)
                            } else {
                                b.nemo_read_batch(xs_dev.addr(), read[0], read[1], read[2], n, eps, nt)
                            };
                            r.expect("nemochonk: prefill mixer input");
                        }
                        let Mixer::Gdp { q, k, v, o, gate, alpha, beta, .. } = &self.layers[il].mixer else { unreachable!() };
                        if let Some(vs) = snap {
                            d.nemo_gdp_chunk_snap_dev(self.gdev[il].as_ref().unwrap(), [q, k, v, alpha, beta, gate], o, curs_dev.addr(), upd_dev.addr(), nt, h, dk, dv, r, eps, cfg.decay_min,
                                vs.prev_conv[il].as_ref().unwrap(), vs.snap_qkv[il].as_ref().unwrap(), vs.snap_st[il].as_ref().unwrap())
                                .expect("nemochonk: verify recurrent chunk");
                        } else {
                            d.nemo_gdp_chunk_dev(self.gdev[il].as_ref().unwrap(), [q, k, v, alpha, beta, gate], o, curs_dev.addr(), upd_dev.addr(), nt, h, dk, dv, r, eps, cfg.decay_min)
                                .expect("nemochonk: prefill recurrent chunk");
                        }
                        if stages { b.profile_mark("gdn_output")?; }
                        if let Some((_, _, ffn)) = &self.layers[il].ffn {
                            let fdev = nl.ffn.as_ref().expect("nemochonk: device FFN weights");
                            b.nemo_write_read(xs_dev.addr(), nl.attn_hc.mix(), nl.attn_hc.write(), upd_dev.addr(),
                                fdev.hc.read(), fdev.norm.addr(), curs_dev.addr(), n, eps, nt)?;
                            match ffn {
                                Ffn::Dense { up, down } => {
                                    d.nemo_dense_chunk_dev(up, down, curs_dev.addr(), upd_dev.addr(), nt, RELU_CLAMP).expect("nemochonk: prefill dense FFN");
                                    next_prefetched = write_hc_tail(b, nd, il, self.ndev.as_ref().unwrap().layers[il].ffn.as_ref().unwrap().hc.mix(), self.ndev.as_ref().unwrap().layers[il].ffn.as_ref().unwrap().hc.write(), xs_dev.addr(), upd_dev.addr(), curs_dev.addr(), routed_dev.addr(), n, eps, nt)?;
                                }
                                Ffn::Moe { gate_inp, lat_down, up_sh, down_sh, up_exps, down_exps, .. } => {
                                    let bias = nl.ffn.as_ref().and_then(|f| f.bias.as_ref()).map(|b| b.addr());
                                    let job = if dev_moe { bias.and_then(|bias| d.nemo_moe_chunk_proj_route_dev(gate_inp, lat_down, up_sh, down_sh,
                                        routed_dev.addr(), curs_dev.addr(), nt, RELU_CLAMP, bias, cfg.n_used, cfg.weights_norm, cfg.weights_scale,
                                        up_exps.rows / cfg.n_expert, direct_moe.then_some((up_exps, down_exps)), il, p0)) } else { None };
                                    if let Some(j) = job { moe_job = Some(j); } else {
                                        let ch = b.get::<f32>(&curs_dev, 0, nt * n)?;
                                        let rh = b.get::<f32>(&routed_dev, 0, nt * n)?;
                                        moe_host = Some((ch, rh));
                                    }
                                }
                            }
                        } else {
                            next_prefetched = write_hc_tail(b, nd, il, nl.attn_hc.mix(), nl.attn_hc.write(), xs_dev.addr(), upd_dev.addr(), curs_dev.addr(), routed_dev.addr(), n, eps, nt)?;
                        }
                    }
                    let mut done = !matches!(&self.layers[il].ffn, Some((_, _, Ffn::Moe { .. })));
                    if let Some(job) = moe_job {
                        if self.dev_moe_stage2(il, nt, job, upd_dev.addr(), snap.is_none() && nt > 1) {
                            let d = lock();
                            let b = &*d.parts[0].be;
                            let nd = self.ndev.as_ref().unwrap();
                            next_prefetched = write_hc_tail(b, nd, il, self.ndev.as_ref().unwrap().layers[il].ffn.as_ref().unwrap().hc.mix(), self.ndev.as_ref().unwrap().layers[il].ffn.as_ref().unwrap().hc.write(), xs_dev.addr(), upd_dev.addr(), curs_dev.addr(), routed_dev.addr(), n, eps, nt)?;
                            done = true;
                        }
                    }
                    if !done && moe_host.is_none() {
                        let (ch, rh) = {
                            let d = lock();
                            let b = &*d.parts[0].be;
                            (b.get::<f32>(&curs_dev, 0, nt * n)?, b.get::<f32>(&routed_dev, 0, nt * n)?)
                        };
                        moe_host = Some((ch, rh));
                    }
                    if !done && let Some((ch, rh)) = moe_host {
                        let upd_h = self.moe(il, &ch, &rh, nt);
                        let d = lock();
                        let b = &*d.parts[0].be;
                        let nd = self.ndev.as_ref().unwrap();
                        b.put(&upd_h, &upd_dev, 0)?;
                        next_prefetched = write_ffn_tail(b, nd, il, xs_dev.addr(), upd_dev.addr(), curs_dev.addr(), routed_dev.addr(), n, eps, nt)?;
                    }
                    Ok(next_prefetched)
                };
                let next_prefetched = if graph_ready {
                    let be_ptr = { let d = lock(); &*d.parts[0].be as *const dyn crate::backend::Backend };
                    let graph_res = {
                        let mut call = || -> anyhow::Result<()> { let _ = run_gdp()?; Ok(()) };
                        // The backend lives in the process-wide `DEV` for its lifetime and the verify pass never
                        // replaces it, so the pointer stays valid while the closure re-locks `DEV` for each op.
                        unsafe { (&*be_ptr).graph(graph_key, &mut call) }
                    };
                    if graph_res.is_ok() { il + 1 < cfg.n_layer } else { run_gdp().expect("nemochonk: prefill recurrent layer") }
                } else {
                    run_gdp().expect("nemochonk: prefill recurrent layer")
                };
                prefetched = next_prefetched;
            } else {
                let mut attn_on_dev = false;
                if dev_attn {
                    let d = lock();
                    let b = &*d.parts[0].be;
                    let nd = self.ndev.as_ref().unwrap();
                    let nl = &nd.layers[il];
                    if !have_prefetch {
                        let read = [nl.attn_hc.read(), nl.attn_norm.addr(), curs_dev.addr()];
                        let r = if let Some((rw, rn)) = nl.ffn.as_ref().and_then(|f| f.route.as_ref()) {
                            b.nemo_read_pair(xs_dev.addr(), [read, [rw.addr(), rn.addr(), routed_dev.addr()]], n, eps, nt)
                        } else {
                            b.nemo_read_batch(xs_dev.addr(), read[0], read[1], read[2], n, eps, nt)
                        };
                        r.expect("nemochonk: prefill attention input");
                    }
                    let Mixer::Attn { q, k, v, o, idx_k, idx_q, idx_w, .. } = &self.layers[il].mixer else { unreachable!() };
                    let kv = nl.kv.as_ref().unwrap();
                    let dims = self.attn_dims();
                    let index = if sparse {
                        Some((idx_q, idx_w, kv.qw.addr(), kv.qb.addr(), nd.sparse_work.as_ref().unwrap().addr()))
                    } else { None };
                    if d.nemo_attn_chunk_dev([q, k, v, o, idx_k], index, kv.nw.addr(), kv.nb.addr(), kv.kc.addr(), kv.vc.addr(), kv.ic.addr(),
                        curs_dev.addr(), upd_dev.addr(), p0, nt, dims.nh, dims.hd, dims.id, cfg.norm_eps, f16_kv).is_some()
                    {
                        attn_on_dev = true;
                    }
                }
                let l = &self.layers[il];
                if !attn_on_dev {
                    let curs_host = {
                        let d = lock();
                        let b = &*d.parts[0].be;
                        if !dev_attn && !have_prefetch {
                            let nd = self.ndev.as_ref().unwrap();
                            let nl = &nd.layers[il];
                            b.nemo_read_batch(xs_dev.addr(), nl.attn_hc.read(), nl.attn_norm.addr(), curs_dev.addr(), n, eps, nt).expect("nemochonk: prefill attention input");
                            if let Some(Some((rw, rn))) = nl.ffn.as_ref().map(|f| f.route.as_ref()) {
                                b.nemo_read_batch(xs_dev.addr(), rw.addr(), rn.addr(), routed_dev.addr(), n, eps, nt).expect("nemochonk: prefill attention route input");
                            }
                        }
                        b.get::<f32>(&curs_dev, 0, nt * n).expect("nemochonk: prefill attention readback")
                    };
                    if dev_attn { panic!("nemochonk: device attention fallback unexpected after dev_attn=true"); }
                    let upd = {
                        let mut kv = std::mem::take(&mut self.kv[il]);
                        let u = self.attention(il, &curs_host, p0, &mut kv);
                        self.kv[il] = kv;
                        u
                    };
                    let d = lock();
                    let b = &*d.parts[0].be;
                    b.put(&upd, &upd_dev, 0).expect("nemochonk: prefill attention output upload");
                }
                let graph_key = snap.map(|s| {
                    0x4E43_0000_0000_0000u64
                        ^ s.graph_tag.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(27)
                        ^ ((il as u64) << 40) ^ ((nt as u64) << 32)
                }).unwrap_or(0);
                mark("attention");
                let run_ffn = || -> anyhow::Result<bool> {
                    let mut moe_job: Option<crate::deepseek::mat::dev::NemoJob> = None;
                    let mut moe_host: Option<(Vec<f32>, Vec<f32>)> = None;
                    let mut next_prefetched = false;
                    {
                        let d = lock();
                        let b = &*d.parts[0].be;
                        let nd = self.ndev.as_ref().unwrap();
                        let nl = &nd.layers[il];
                        if let Some((_, _, ffn)) = &l.ffn {
                            let fdev = nl.ffn.as_ref().expect("nemochonk: device FFN weights");
                            b.nemo_write_read(xs_dev.addr(), nl.attn_hc.mix(), nl.attn_hc.write(), upd_dev.addr(),
                                fdev.hc.read(), fdev.norm.addr(), curs_dev.addr(), n, eps, nt)?;
                            match ffn {
                                Ffn::Dense { up, down } => {
                                    d.nemo_dense_chunk_dev(up, down, curs_dev.addr(), upd_dev.addr(), nt, RELU_CLAMP).expect("nemochonk: prefill dense FFN");
                                    next_prefetched = write_hc_tail(b, nd, il, self.ndev.as_ref().unwrap().layers[il].ffn.as_ref().unwrap().hc.mix(), self.ndev.as_ref().unwrap().layers[il].ffn.as_ref().unwrap().hc.write(), xs_dev.addr(), upd_dev.addr(), curs_dev.addr(), routed_dev.addr(), n, eps, nt)?;
                                }
                                Ffn::Moe { gate_inp, lat_down, up_sh, down_sh, up_exps, down_exps, .. } => {
                                    let bias = nl.ffn.as_ref().and_then(|f| f.bias.as_ref()).map(|b| b.addr());
                                    let job = if dev_moe { bias.and_then(|bias| d.nemo_moe_chunk_proj_route_dev(gate_inp, lat_down, up_sh, down_sh,
                                        routed_dev.addr(), curs_dev.addr(), nt, RELU_CLAMP, bias, cfg.n_used, cfg.weights_norm, cfg.weights_scale,
                                        up_exps.rows / cfg.n_expert, direct_moe.then_some((up_exps, down_exps)), il, p0)) } else { None };
                                    if let Some(j) = job { moe_job = Some(j); } else {
                                        let ch = b.get::<f32>(&curs_dev, 0, nt * n)?;
                                        let rh = b.get::<f32>(&routed_dev, 0, nt * n)?;
                                        moe_host = Some((ch, rh));
                                    }
                                }
                            }
                        } else {
                            next_prefetched = write_hc_tail(b, nd, il, nl.attn_hc.mix(), nl.attn_hc.write(), xs_dev.addr(), upd_dev.addr(), curs_dev.addr(), routed_dev.addr(), n, eps, nt)?;
                        }
                    }
                    let mut done = !matches!(&l.ffn, Some((_, _, Ffn::Moe { .. })));
                    if let Some(job) = moe_job {
                        if self.dev_moe_stage2(il, nt, job, upd_dev.addr(), snap.is_none() && nt > 1) {
                            let d = lock();
                            let b = &*d.parts[0].be;
                            let nd = self.ndev.as_ref().unwrap();
                            next_prefetched = write_hc_tail(b, nd, il, self.ndev.as_ref().unwrap().layers[il].ffn.as_ref().unwrap().hc.mix(), self.ndev.as_ref().unwrap().layers[il].ffn.as_ref().unwrap().hc.write(), xs_dev.addr(), upd_dev.addr(), curs_dev.addr(), routed_dev.addr(), n, eps, nt)?;
                            done = true;
                        }
                    }
                    if !done && moe_host.is_none() {
                        let (ch, rh) = {
                            let d = lock();
                            let b = &*d.parts[0].be;
                            (b.get::<f32>(&curs_dev, 0, nt * n)?, b.get::<f32>(&routed_dev, 0, nt * n)?)
                        };
                        moe_host = Some((ch, rh));
                    }
                    if !done && let Some((ch, rh)) = moe_host {
                        let upd_h = self.moe(il, &ch, &rh, nt);
                        let d = lock();
                        let b = &*d.parts[0].be;
                        let nd = self.ndev.as_ref().unwrap();
                        b.put(&upd_h, &upd_dev, 0)?;
                        next_prefetched = write_ffn_tail(b, nd, il, xs_dev.addr(), upd_dev.addr(), curs_dev.addr(), routed_dev.addr(), n, eps, nt)?;
                    }
                    Ok(next_prefetched)
                };
                let next_prefetched = if graph_ready {
                    let be_ptr = { let d = lock(); &*d.parts[0].be as *const dyn crate::backend::Backend };
                    let graph_res = {
                        let mut call = || -> anyhow::Result<()> { let _ = run_ffn()?; Ok(()) };
                        unsafe { (&*be_ptr).graph(graph_key, &mut call) }
                    };
                    if graph_res.is_ok() { il + 1 < cfg.n_layer } else { run_ffn().expect("nemochonk: prefill attention FFN") }
                } else {
                    run_ffn().expect("nemochonk: prefill attention FFN")
                };
                prefetched = next_prefetched;
            }
            if stages {
                mark(match self.layers[il].ffn {
                    Some((_, _, Ffn::Dense { .. })) => "dense_ffn",
                    Some((_, _, Ffn::Moe { .. })) => "moe_finish",
                    None => "no_ffn",
                });
            }
            if let Some((tap_layers, taps_dev, tap_tmp, ones_buf)) = tap_cfg {
                if let Some(ti) = tap_layers.iter().position(|&l| l == il) {
                    let tap_mode: usize = std::env::var("STRATA_NEMO_TAP_MODE").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
                    let d = lock();
                    let b = &*d.parts[0].be;
                    let nd = self.ndev.as_ref().unwrap();
                    let n_taps = tap_layers.len();
                    if tap_mode == 17 {
                        // DFlash2 `block_readout` contract: raw weighted sum of the post-FFN streams, no norm.
                        let rw = if il + 1 < cfg.n_layer { nd.layers[il + 1].attn_hc.read() } else { nd.head_read.addr() };
                        b.nemo_read_raw(xs_dev.addr(), rw, tap_tmp.addr(), n, nt).expect("tap read raw");
                    } else if matches!(tap_mode, 2 | 5 | 6 | 7 | 9 | 10 | 11 | 12 | 13 | 15 | 16) {
                        // Unnormed weighted sum / mean / single-stream (bring-up diagnostic only).
                        if tap_mode == 13 && il == cfg.n_layer - 1 {
                            b.nemo_read_batch(xs_dev.addr(), nd.head_read.addr(), nd.out_norm.addr(), tap_tmp.addr(), n, eps, nt).expect("tap read");
                        } else {
                            let xsh = b.get::<f32>(&xs_dev, 0, nt * 3 * n).expect("tap readback");
                            let rw: [f32; 3] = match tap_mode {
                                5 => [1.0 / 3.0; 3],
                                9 => [1.0; 3],
                                10 => [1.0, 0.0, 0.0],
                                11 => [0.0, 1.0, 0.0],
                                12 => [0.0, 0.0, 1.0],
                                6 => { let v = b.get::<f32>(&nd.layers[il].attn_hc.0, 0, 3).expect("rw"); [v[0], v[1], v[2]] }
                                7 => { let v = b.get::<f32>(&nd.head_read, 0, 3).expect("hr"); [v[0], v[1], v[2]] }
                                15 => {
                                    let v = if il + 1 < cfg.n_layer { b.get::<f32>(&nd.layers[il + 1].attn_hc.0, 3, 3).expect("ww") } else { b.get::<f32>(&nd.head_read, 0, 3).expect("hr") };
                                    [v[0], v[1], v[2]]
                                }
                                16 => {
                                    let v = if let Some(f) = &nd.layers[il].ffn { b.get::<f32>(&f.hc.0, 0, 3).expect("fr") } else { b.get::<f32>(&nd.head_read, 0, 3).expect("hr") };
                                    [v[0], v[1], v[2]]
                                }
                                _ if il + 1 < cfg.n_layer => { let v = b.get::<f32>(&nd.layers[il + 1].attn_hc.0, 0, 3).expect("rw"); [v[0], v[1], v[2]] }
                                _ => { let v = b.get::<f32>(&nd.head_read, 0, 3).expect("hr"); [v[0], v[1], v[2]] }
                            };
                            let mut out_t = vec![0f32; nt * n];
                            for t in 0..nt {
                                for c in 0..n {
                                    out_t[t * n + c] = rw[0] * xsh[(t * 3) * n + c] + rw[1] * xsh[(t * 3 + 1) * n + c] + rw[2] * xsh[(t * 3 + 2) * n + c];
                                }
                            }
                            b.put(&out_t, tap_tmp, 0).expect("tap upload");
                        }
                    } else if tap_mode == 4 {
                        let xsh = b.get::<f32>(&xs_dev, 0, nt * 3 * n).expect("tap readback");
                        let mut out_t = vec![0f32; nt * n];
                        for t in 0..nt {
                            let mut s2 = 0.0f32;
                            for c in 0..n {
                                let v = (xsh[(t * 3) * n + c] + xsh[(t * 3 + 1) * n + c] + xsh[(t * 3 + 2) * n + c]) * (1.0 / 3.0);
                                out_t[t * n + c] = v;
                                s2 += v * v;
                            }
                            let inv = 1.0 / (s2 / n as f32 + eps).sqrt();
                            for c in 0..n { out_t[t * n + c] *= inv; }
                        }
                        b.put(&out_t, tap_tmp, 0).expect("tap upload");
                    } else {
                        let reuse_cur = tap_mode == 0 && il + 1 < cfg.n_layer;
                        if !reuse_cur {
                            let (ra, na) = match tap_mode {
                                1 if il + 1 < cfg.n_layer => (nd.layers[il + 1].attn_hc.read(), ones_buf.addr()),
                                1 => (nd.head_read.addr(), ones_buf.addr()),
                                3 => (nd.layers[il].attn_hc.read(), nd.layers[il].attn_norm.addr()),
                                8 => (nd.head_read.addr(), nd.out_norm.addr()),
                                14 => (nd.head_read.addr(), ones_buf.addr()),
                                _ if il + 1 < cfg.n_layer => (nd.layers[il + 1].attn_hc.read(), nd.layers[il + 1].attn_norm.addr()),
                                _ => (nd.head_read.addr(), nd.out_norm.addr()),
                            };
                            b.nemo_read_batch(xs_dev.addr(), ra, na, tap_tmp.addr(), n, eps, nt).expect("nemochonk: dflash tap read");
                        }
                    }
                    let tap_src = if tap_mode == 0 && il + 1 < cfg.n_layer { &curs_dev } else { &tap_tmp };
                    b.dflash_capture(tap_src, taps_dev, tap_tmp, tap_tmp, n, 0, nt, ti, n_taps).expect("nemochonk: dflash tap scatter");
                    if stages { b.profile_mark("capture").expect("tap timestamp"); }
                }
            }
        }
        if dev_attn {
            self.dev_rows = p0 + nt;
        }
        if let Some((cur_buf, logits_buf)) = batch_head {
            let d = lock();
            let nd = self.ndev.as_ref().unwrap();
            let used = if head_argmax {
                snap.is_some_and(|s| nd.head_batch_argmax_dev(&d, xs_dev.addr(), cur_buf, &self.out_w, nt, eps,
                    &s.tile_pairs, &s.argmax_pairs).unwrap_or(false))
            } else { false };
            if head_argmax {
                if let Some(s) = snap { s.argmax_used.store(used, std::sync::atomic::Ordering::Relaxed); }
            }
            if !used {
                nd.head_batch_dev(&d, xs_dev.addr(), cur_buf, logits_buf, &self.out_w, nt, eps)
                    .expect("nemochonk: verify batch head");
            }
        }
        let mut mtp_rows_cap: Option<Vec<Vec<f32>>> = None;
        if snap.is_none() && self.mtp.as_ref().is_some_and(|h| h.active) {
            let d = lock();
            let b = &*d.parts[0].be;
            let flat = if let Some((cur_buf, _)) = batch_head {
                b.get::<f32>(cur_buf, 0, nt * n).expect("nemochonk: MTP rows readback")
            } else {
                let tmp = b.alloc(4 * nt * n).expect("nemochonk: MTP rows buffer");
                let nd = self.ndev.as_ref().unwrap();
                b.nemo_read_batch(xs_dev.addr(), nd.head_read.addr(), nd.out_norm.addr(), tmp.addr(), n, eps, nt).expect("nemochonk: MTP rows read");
                b.get::<f32>(&tmp, 0, nt * n).expect("nemochonk: MTP rows readback")
            };
            mtp_rows_cap = Some(flat.chunks_exact(n).map(|c| c.to_vec()).collect());
        }
        if let Some(r) = mtp_rows_cap { self.rows = r; }
        mark("head");
        let logits = if want {
            let dev_logits = if !self.dumping() {
                let d = lock();
                self.ndev.as_ref().unwrap().head_from(&d, xs_dev.addr() + 4 * ((nt - 1) * 3 * n) as u64, &self.out_w, eps)
            } else { None };
            if let Some(l) = dev_logits { l } else {
                let last = { let d = lock(); d.parts[0].be.get::<f32>(&xs_dev, (nt - 1) * 3 * n, 3 * n).expect("nemochonk: prefill last token readback") };
                let cur = self.read(&last, &self.head_read, &self.out_norm);
                self.tr("result_norm", -1, &cur);
                let mut logits = vec![0f32; self.out_w.rows];
                self.out_w.matvec(&cur, &mut logits);
                logits
            }
        } else { vec![] };
        if std::env::var_os("STRATA_DS_PROF").is_some() {
            eprintln!("PROF {nt} at {p0}: {:.0} ms [device prefill]", t0.elapsed().as_secs_f64() * 1e3);
        }
        logits
    }

    fn forward_inner(&mut self, toks: &[u32], want: bool) -> Vec<f32> {
        let t0 = std::time::Instant::now();
        let (n, nt) = (self.cfg.n_embd, toks.len());
        let p0 = self.toks.len();
        self.toks.extend_from_slice(toks);
        let dump = self.dumping();
        // One token with no dump: the recurrent layers run on the GPU. Anything else reads the host state.
        if nt == 1 && !dump && !self.force_host { self.open_gdev(); }
        let gpu_gdp = nt == 1 && !dump && !self.force_host && !self.gdev.is_empty();
        // A prompt chunk: the recurrent layers run on the GPU too, their state staying there.
        if nt > 1 && !dump && !self.force_host && std::env::var_os("STRATA_NEMO_NOGDPCHUNK").is_none() { self.open_gdev(); }
        let gpu_chunk = nt > 1 && !dump && !self.force_host && !self.gdev.is_empty() && std::env::var_os("STRATA_NEMO_NOGDPCHUNK").is_none();
        // Past the dense KV window only attention needs the sparse indexer.
        // Keep the recurrent layers, experts and residual streams on device.
        // Only the sparse window (or an explicit sparse-forcing diagnostic) needs the chunk
        // pipeline. Below the dense window the fused single-token path handles f16 caches too
        // (`mix_attn` has f16 KV/index kernels), avoiding an unnecessary full chunk-style pass.
        let sparse_decode = p0 >= super::dev::CTX && p0 < self.cfg.n_ctx
            && self.ndev.as_ref().is_some_and(|nd| nd.sparse_work.is_some());
        if gpu_gdp && (p0 >= super::dev::CTX
            || std::env::var_os("STRATA_NEMO_FORCE_SPARSE").is_some())
            && p0 < self.cfg.n_ctx && self.ndev.as_ref().is_some_and(|nd| nd.sparse_work.is_some()) && !sparse_decode {
            self.rec_to_device();
            let mut emb = vec![0f32; n];
            self.embed_tok(toks[0], &mut emb);
            return self.forward_prefill_dev(&emb.repeat(3), 1, p0, want, t0);
        }
        if gpu_gdp && self.ndev.is_some() && (p0 < super::dev::CTX || sparse_decode
            || (fast() && std::env::var("STRATA_NEMO_SPARSE_STREAMS").as_deref() == Ok("1"))) {
            self.rec_to_device();
            if p0 < super::dev::CTX || sparse_decode { self.kv_to_device(p0); } else { self.kv_to_host(); }
            return self.forward_dev(toks[0], want, p0, t0, None);
        }
        if gpu_chunk && self.ndev.is_some() && std::env::var_os("STRATA_NEMO_NODEV_PREFILL").is_none() {
            self.rec_to_device();
            let mut xs: Vec<f32> = Vec::with_capacity(nt * 3 * n);
            for &t in toks {
                let mut emb = vec![0f32; n];
                self.embed_tok(t, &mut emb);
                for _ in 0..3 { xs.extend_from_slice(&emb); }
            }
            return self.forward_prefill_dev(&xs, nt, p0, want, t0);
        }
        self.kv_to_host();
        if gpu_gdp || gpu_chunk { self.rec_to_device(); } else { self.rec_to_host(); }
        // The embedding goes into all three streams (flat, token-major: [t][stream][n]).
        let mut xs: Vec<f32> = Vec::with_capacity(nt * 3 * n);
        for &t in toks {
            let mut emb = vec![0f32; n];
            self.embed_tok(t, &mut emb);
            for _ in 0..3 { xs.extend_from_slice(&emb); }
        }
        let (mut t_mix, mut t_ffn) = (0f64, 0f64);
        for il in 0..self.cfg.n_layer {
            let t1 = std::time::Instant::now();
            let l = &self.layers[il];
            let curs = self.read(&xs, &l.hc_attn.read, &l.attn_norm);
            // The router reads the streams as they are before the mixer, with its own weights.
            let routed = match &l.ffn { Some((_, _, Ffn::Moe { read_route, pre_norm, .. })) => Some(self.read(&xs, read_route, pre_norm)), _ => None };
            if dump { self.tr("attn_norm", il as i32, &curs); }
            let upd = match &l.mixer {
                Mixer::Gdp { .. } if gpu_gdp && std::env::var_os("STRATA_NEMO_CHECK_GDP").is_some() => self.gdp_checked(il, &curs),
                Mixer::Gdp { .. } if gpu_gdp => self.gdp_gpu(il, &curs),
                Mixer::Gdp { .. } if gpu_chunk && std::env::var_os("STRATA_NEMO_CHECK_GDP").is_some() => self.gdp_chunk_checked(il, &curs),
                Mixer::Gdp { .. } if gpu_chunk => self.gdp_chunk_gpu(il, &curs, nt),
                Mixer::Gdp { .. } => {
                    let mut rec = std::mem::take(&mut self.rec[il]);
                    let rows: Vec<Vec<f32>> = curs.chunks_exact(n).map(|c| c.to_vec()).collect();
                    let upd = self.gdp(il, &rows, &mut rec).concat();
                    self.rec[il] = rec;
                    upd
                }
                Mixer::Attn { .. } => {
                    let mut kv = std::mem::take(&mut self.kv[il]);
                    let upd = self.attention(il, &curs, p0, &mut kv);
                    self.kv[il] = kv;
                    upd
                }
            };
            if dump { self.tr("dbg_mixer_out", il as i32, &upd); }
            self.write(&mut xs, &l.hc_attn, &upd);
            if dump { self.tr("dbg_streams_mid", il as i32, &self.streams_ref_layout(&xs)); }
            if self.force_host { self.chk_mid.push(xs[..3 * n].to_vec()); }
            t_mix += t1.elapsed().as_secs_f64();
            let t1 = std::time::Instant::now();
            if let Some((norm, h, ffn)) = &l.ffn {
                let curs = self.read(&xs, &h.read, norm);
                let upd = match ffn {
                    Ffn::Dense { up, down } => self.dense(up, down, &curs, nt),
                    Ffn::Moe { .. } => self.moe(il, &curs, routed.as_ref().unwrap(), nt),
                };
                if dump { self.tr("dbg_ffn_out", il as i32, &upd); }
                self.write(&mut xs, h, &upd);
            }
            t_ffn += t1.elapsed().as_secs_f64();
            if dump { self.tr("l_out", il as i32, &self.streams_ref_layout(&xs)); }
            if self.force_host { self.chk.push(xs[..3 * n].to_vec()); }
        }
        let mut logits = vec![];
        let mtp_rows = self.mtp.as_ref().is_some_and(|h| h.active);
        if mtp_rows {
            let cur_all = self.read(&xs, &self.head_read, &self.out_norm);
            self.rows = cur_all.chunks_exact(n).map(|c| c.to_vec()).collect();
            if want {
                let cur = &cur_all[(nt - 1) * n..];
                self.tr("result_norm", -1, cur);
                logits = vec![0f32; self.out_w.rows];
                self.out_w.matvec(cur, &mut logits);
            }
        } else if want {
            let last = &xs[(nt - 1) * 3 * n..];
            let cur = self.read(last, &self.head_read, &self.out_norm);
            self.tr("result_norm", -1, &cur);
            logits = vec![0f32; self.out_w.rows];
            self.out_w.matvec(&cur, &mut logits);
        }
        if std::env::var_os("STRATA_DS_PROF").is_some() {
            use std::sync::atomic::Ordering::Relaxed;
            eprintln!("PROF {nt} at {p0}: {:.0} ms (mixers {:.0}, ffn {:.0}), {} GPU round trips", t0.elapsed().as_secs_f64() * 1e3, t_mix * 1e3, t_ffn * 1e3,
                crate::deepseek::mat::TRIPS.swap(0, Relaxed));
            eprintln!("  gdp proj {:.0} tail {:.0} wo {:.0} ms", PROJ_NS.swap(0, Relaxed) as f64 / 1e6, TAIL_NS.swap(0, Relaxed) as f64 / 1e6, WO_NS.swap(0, Relaxed) as f64 / 1e6);
            eprintln!("  relu2_chunk {:.0} ms, moe proj {:.0} ms, lat_up {:.0} ms, cpu experts {:.0} ms, join {:.0} ms", R2_NS.swap(0, Relaxed) as f64 / 1e6, M_PROJ_NS.swap(0, Relaxed) as f64 / 1e6, M_UP_NS.swap(0, Relaxed) as f64 / 1e6, CPU_NS.swap(0, Relaxed) as f64 / 1e6, JOIN_NS.swap(0, Relaxed) as f64 / 1e6);
            { let t = &crate::deepseek::mat::RELU2_T; eprintln!("  relu2 call: host setup {:.1} ms, queue {:.1} ms, wait+readback {:.1} ms", t[0].swap(0, Relaxed) as f64 / 1e6, t[1].swap(0, Relaxed) as f64 / 1e6, t[2].swap(0, Relaxed) as f64 / 1e6); }
            eprintln!("  recurrent cores {:.1} ms, attention {:.1} ms, experts in VRAM {} of {}, admitted {}", CORE_NS.swap(0, Relaxed) as f64 / 1e6, ATT_NS.swap(0, Relaxed) as f64 / 1e6, HITS[0].swap(0, Relaxed), HITS[1].swap(0, Relaxed), ADMITS.swap(0, Relaxed));
            eprintln!("  host stream read {:.1} ms, write {:.1} ms", READ_NS.swap(0, Relaxed) as f64 / 1e6, WRITE_NS.swap(0, Relaxed) as f64 / 1e6);
        }
        logits
    }

    /// One token with GPU streams. Sparse attention reads its mixer input back
    /// while the recurrent layers and resident experts stay on device.
    /// Keep the draft synchronized during single-token decoding. Reuse the
    /// normalized mixer inputs and final head input already computed by the GPU.
    pub fn step_with_taps(&mut self, tok: u32, snap: &VerifySnap, layers: &[usize]) -> anyhow::Result<Vec<f32>> {
        let p0 = self.toks.len();
        if self.ndev.is_none() || self.gdev.is_empty() || self.force_host || self.dumping()
            || std::env::var("STRATA_NEMO_TAP_MODE").is_ok_and(|v| v != "0")
            || (p0 >= super::dev::CTX && self.ndev.as_ref().unwrap().sparse_work.is_none())
        {
            let mut emb = vec![0f32; self.cfg.n_embd];
            self.embed_tok(tok, &mut emb);
            self.rec_to_device();
            self.toks.push(tok);
            return Ok(self.forward_prefill_dev_ex(&emb.repeat(3), 1, p0, true, std::time::Instant::now(),
                None, Some((layers, &snap.taps_dev, &snap.tap_tmp, &snap.ones)), None, false));
        }
        self.rec_to_device();
        self.kv_to_device(p0);
        self.toks.push(tok);
        Ok(self.forward_dev(tok, true, p0, std::time::Instant::now(), Some((snap, layers))))
    }

    fn forward_dev(&mut self, tok: u32, want: bool, p0: usize, t0: std::time::Instant,
                   taps: Option<(&VerifySnap, &[usize])>) -> Vec<f32> {
        use crate::deepseek::mat::dev;
        enum Fin { Host(Vec<f32>, Option<Vec<f32>>), Dev(u64, u64, u64), DenseDev(u64) }
        let cfg = &self.cfg;
        let (h, dk, dv, r) = (cfg.n_group, cfg.d_state, cfg.d_value, HOUSEHOLDER);
        self.prefetch_predicted();
        let mut emb = vec![0f32; cfg.n_embd];
        self.embed_tok(tok, &mut emb);
        let nd = self.ndev.as_ref().unwrap();
        let lock = || dev::get().unwrap().lock().unwrap();
        nd.embed(&lock(), &emb).expect("nemochonk: embed");
        let (mut t_mix, mut t_ffn) = (0f64, 0f64);
        let fuse_wr = fast() && self.chk.is_empty() && self.chk_mid.is_empty();
        let capture = |d: &dev::Dev, layer: usize| {
            if let Some((snap, layers)) = taps && let Some(i) = layers.iter().position(|&l| l == layer) {
                d.parts[0].be.dflash_capture(&nd.cur, &snap.taps_dev, &snap.tap_tmp, &snap.tap_tmp,
                    nd.n, 0, 1, i, layers.len()).expect("nemochonk: decode tap");
            }
        };
        let mut pending_ffn: Option<(usize, u64, u64, bool)> = None;
        for il in 0..cfg.n_layer {
            let t1 = std::time::Instant::now();
            let l = &self.layers[il];
            // The device lock is held for the queued ops and the readback only: the host FFN takes it for its own GPU work.
            let fin = {
                let mut d = lock();
                let want_route = matches!(&l.ffn, Some((_, _, Ffn::Moe { .. })));
                if let Some((prev_il, u, u2, is_ffn)) = pending_ffn.take() {
                    nd.write_and_read_mixer(&d, prev_il, u, u2, is_ffn, il, want_route, cfg.eps).expect("nemochonk: fused write + mixer read");
                } else {
                    nd.read_mixer_and_route(&d, il, want_route, cfg.eps).expect("nemochonk: mixer+router input");
                }
                if il > 0 && taps.is_some() { capture(&d, il - 1); }
                // RouteEarly: for staged (non-bulk) MoE layers, run the router GEMV on the already-computed
                // pre-mixer `nd.fin[n..2n]` and read back the 10 expert IDs (80 B) BEFORE queueing the mixer,
                // so the CPU can `madvise(WILLNEED)` those experts while the GPU executes the mixer.
                // RouteEarly (opt-in STRATA_NEMO_ROUTE_EARLY=1): off by default because synchronous
                // mid-layer readback stalled `prose` on M1 Max (and ROUTE_EARLY=0 measured 39.32 tok/s).
                let route_early = std::env::var("STRATA_NEMO_ROUTE_EARLY").as_deref() == Ok("1");
                let early_sel: Option<Vec<(usize, f32)>> = if route_early && fast()
                    && let Some((_, _, Ffn::Moe { gate_inp, up_exps, .. })) = &l.ffn
                    && !d.nemo_bulk_has(up_exps.data.as_ptr() as usize)
                    && let Some(bb) = nd.layers[il].ffn.as_ref().and_then(|f| f.bias.as_ref()).map(|b| b.addr())
                {
                    let xr_pre = nd.fin.addr() + 4 * nd.n as u64;
                    d.nemo_route_early(gate_inp, xr_pre, bb, cfg.n_expert, cfg.n_used, cfg.weights_norm, cfg.weights_scale)
                } else {
                    None
                };
                let defer_write = fuse_wr && (l.ffn.is_some() || il + 1 < cfg.n_layer);
                match &l.mixer {
                    Mixer::Gdp { q, k, v, o, gate, alpha, beta, .. } =>
                        nd.mix_gdp(&d, il, self.gdev[il].as_ref().unwrap(), [q, k, v, alpha, beta, gate], o, (h, dk, dv, r), cfg.eps, cfg.decay_min, true, defer_write),
                    Mixer::Attn { .. } if p0 >= super::dev::CTX && self.kv_dev && nd.sparse_work.is_some() => {
                        let Mixer::Attn { q, k, v, o, idx_k, idx_q, idx_w, .. } = &l.mixer else { unreachable!() };
                        self.sparse_decode_calls += 1;
                        nd.mix_attn_sparse(&d, il, [q, k, v, o, idx_k], (idx_q, idx_w), cfg.norm_eps,
                            self.attn_dims(), p0, cfg.eps, nd.f16_kv, true, defer_write)
                    }
                    Mixer::Attn { .. } if p0 >= super::dev::CTX => {
                        // attention() takes the device lock for projections and sparse
                        // selection. Only transfer this mixer's input and update.
                        let cur = d.parts[0].be.get::<f32>(&nd.cur, 0, nd.n).expect("sparse mixer input");
                        drop(d);
                        let mut kv = std::mem::take(&mut self.kv[il]);
                        let upd = self.attention(il, &cur, p0, &mut kv);
                        self.kv[il] = kv;
                        d = lock();
                        let b = &*d.parts[0].be;
                        b.put(&upd, &nd.upd, 0).expect("sparse mixer output");
                        if !defer_write {
                            let hc = &nd.layers[il].attn_hc;
                            b.nemo_write(nd.xs.addr(), hc.mix(), hc.write(), nd.upd.addr(), nd.n).expect("sparse mixer write");
                        }
                        Some(())
                    }
                    Mixer::Attn { q, k, v, o, idx_k, .. } =>
                        nd.mix_attn(&d, il, [q, k, v, o, idx_k], cfg.norm_eps, self.attn_dims(), p0, cfg.eps, true, defer_write),
                }.expect("nemochonk: mixer on the GPU");
                if let (Some(sel), Some((_, _, Ffn::Moe { up_exps, down_exps, .. }))) = (&early_sel, &l.ffn) {
                    // Trigger page-cache prefetch on CPU while GPU work from the mixer runs.
                    for &(e, _) in sel {
                        up_exps.prefetch_expert_whole(e, cfg.n_expert);
                        down_exps.prefetch_expert_whole(e, cfg.n_expert);
                    }
                }
                let _ = early_sel;
                t_mix += t1.elapsed().as_secs_f64();
                if l.ffn.is_none() && defer_write {
                    pending_ffn = Some((il, nd.upd.addr(), 0, false));
                }
                l.ffn.as_ref().map(|(_, _, f)| match f {
                    Ffn::Moe { .. } if fast() => {
                        if defer_write {
                            nd.write_mixer_and_read_ffn(&d, il, cfg.eps).expect("nemochonk: fused mixer write + FFN read");
                            let xc = nd.fin.addr();
                            let xr = xc + 4 * nd.n as u64;
                            let rnorm = nd.layers[il].ffn.as_ref().unwrap().rnorm.as_ref().unwrap().addr();
                            Fin::Dev(xr, xc, rnorm)
                        } else {
                            let (xr, xc, rnorm) = nd.ffn_moe_inputs(&d, il, cfg.eps).expect("nemochonk: FFN input");
                            Fin::Dev(xr, xc, rnorm)
                        }
                    }
                    Ffn::Dense { .. } if fast() => {
                        if defer_write {
                            nd.write_mixer_and_read_ffn(&d, il, cfg.eps).expect("nemochonk: fused mixer write + FFN read");
                            Fin::DenseDev(nd.fin.addr())
                        } else {
                            let xc = nd.ffn_dense_input(&d, il, cfg.eps).expect("nemochonk: dense FFN input");
                            Fin::DenseDev(xc)
                        }
                    }
                    _ => {
                        if defer_write {
                            nd.write_mixer_and_read_ffn(&d, il, cfg.eps).expect("nemochonk: fused mixer write + FFN read");
                            let (curs, routed) = nd.fin_read(&d).expect("nemochonk: FFN input");
                            Fin::Host(curs, if want_route { Some(routed) } else { None })
                        } else {
                            let (curs, routed) = nd.ffn_in(&d, il, cfg.eps).expect("nemochonk: FFN input");
                            Fin::Host(curs, routed)
                        }
                    }
                })
            };
            if let Some(want) = self.chk_mid.get(il) {
                let got = nd.streams(&lock()).unwrap();
                let (num, den) = got.iter().zip(want).fold((0f64, 0f64), |(n, d), (a, b)| (n + ((a - b) as f64).powi(2), d + (*b as f64).powi(2)));
                eprintln!("CHECK dev layer {il} mixer: streams rel err {:.2e}", (num / den.max(1e-30)).sqrt());
            }
            let t1 = std::time::Instant::now();
            if let (Some((_, _, ffn)), Some(fin)) = (&l.ffn, fin) {
                match (ffn, fin) {
                    (Ffn::Moe { gate_inp, bias, lat_down, lat_up, up_exps, down_exps, up_sh, down_sh, .. }, Fin::Dev(xr, xc, rnorm)) => {
                        // Fully on device when every expert is in the preload bulk buffers: routing, expert GEMVs,
                        // latent norm, lat_up and shared add, with no readback at all.
                        let bias_addr = nd.layers[il].ffn.as_ref().and_then(|f| f.bias.as_ref()).map(|b| b.addr());
                        let fired = bias_addr.is_some_and(|bb| {
                            let d = lock();
                            match d.nemo_moe_dev(up_exps, down_exps, gate_inp, lat_down, up_sh, down_sh, lat_up, xr, xc, rnorm, bb,
                                                 cfg.n_expert, cfg.n_used, cfg.weights_norm, cfg.weights_scale, RELU_CLAMP, cfg.eps) {
                                Some((upd, shd)) => {
                                    if fuse_wr && il + 1 < cfg.n_layer { pending_ffn = Some((il, upd, shd, true)); }
                                    else { nd.ffn_out_addr2(&d, il, upd, shd).expect("nemochonk: FFN output"); }
                                    true
                                }
                                None => false,
                            }
                        });
                        if fired { }
                        else {
                        let d = lock();
                        let (logits, latent, shared) = d.nemo_moe_in_dev(gate_inp, lat_down, up_sh, down_sh, xr, xc, RELU_CLAMP).expect("nemochonk: MoE input");
                        drop(d);
                        let probs: Vec<f32> = logits.iter().map(|&x| sigmoid(x)).collect();
                        let idx = top_experts(&probs, bias, cfg.n_used);
                        let mut w: Vec<f32> = idx.iter().map(|&e| probs[e]).collect();
                        if cfg.weights_norm {
                            let sum = w.iter().sum::<f32>().max(6.103515625e-5);
                            for x in &mut w { *x /= sum; }
                        }
                        for x in &mut w { *x *= cfg.weights_scale; }
                        let sel: Vec<(usize, f32)> = idx.into_iter().zip(w).collect();
                        self.record_route(il, &sel);
                        for &(e, _) in &sel {
                            up_exps.prefetch_expert_whole(e, cfg.n_expert);
                            down_exps.prefetch_expert_whole(e, cfg.n_expert);
                        }
                        let mut ups = Vec::with_capacity(sel.len());
                        let mut downs = Vec::with_capacity(sel.len());
                        let mut pairs = Vec::with_capacity(sel.len());
                        let stage_dev = std::env::var_os("STRATA_NEMO_NO_DEV_STAGE").is_none();
                        let mut all_resident = true;
                        let mut staged_any = false;
                        for (j, &(e, wt)) in sel.iter().enumerate() {
                            let mut up = up_exps.expert_opt(e, cfg.n_expert, false);
                            let mut down = down_exps.expert_opt(e, cfg.n_expert, false);
                            if self.hot_enabled {
                                let cached = up.gpu.is_some_and(|g| g != crate::deepseek::mat::dev::STAGED)
                                    && down.gpu.is_some_and(|g| g != crate::deepseek::mat::dev::STAGED);
                                if cached {
                                    HOT_HIT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                } else {
                                    HOT_MISS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                }
                            }
                            if up.gpu.is_none() || down.gpu.is_none() {
                                if !stage_dev { all_resident = false; break; }
                                staged_any = true;
                                if up.gpu.is_none() { up = up.staged(); }
                                if down.gpu.is_none() { down = down.staged(); }
                            }
                            ups.push(up);
                            downs.push(down);
                            pairs.push(vec![(0usize, j, wt)]);
                        }
                        if staged_any && self.hot_enabled {
                            let ne = cfg.n_expert;
                            let mut hu = self.hot_uses.lock().unwrap();
                            hu.0.resize((self.layers.len() + self.mtp.is_some() as usize) * ne, 0.0);
                            for &(e, _) in &sel { hu.0[il * ne + e] += 1.0; }
                        }
                        let fired = all_resident && {
                            let d = lock();
                            let done = d.nemo_moe_finish_dev(&ups, &downs, &pairs, &latent, sel.len(), RELU_CLAMP, lat_up, rnorm, shared, cfg.eps);
                            match done {
                                Some(upd) => { nd.ffn_out_addr(&d, il, upd).expect("nemochonk: FFN output"); true }
                                None => false,
                            }
                        };
                        if !fired {
                            // Budget smaller than the model: fall back to the host FFN from the device inputs.
                            let (curs, routed) = nd.fin_read(&lock()).expect("nemochonk: FFN input readback");
                            let upd = self.moe(il, &curs, &routed, 1);
                            nd.ffn_out(&lock(), il, &upd).expect("nemochonk: FFN output");
                        }
                        }
                    }
                    (Ffn::Dense { up, down }, Fin::DenseDev(xc)) => {
                        let d = lock();
                        if let Some(upd) = d.nemo_dense_dev(up, down, xc, RELU_CLAMP) {
                            if fuse_wr && il + 1 < cfg.n_layer { pending_ffn = Some((il, upd, 0, true)); }
                            else { nd.ffn_out_addr(&d, il, upd).expect("nemochonk: dense FFN output"); }
                        } else {
                            let curs = d.parts[0].be.get::<f32>(&nd.fin, 0, cfg.n_embd).expect("nemochonk: dense FFN readback");
                            drop(d);
                            let upd = self.dense(up, down, &curs, 1);
                            nd.ffn_out(&lock(), il, &upd).expect("nemochonk: dense FFN output");
                        }
                    }
                    (ffn, Fin::Host(curs, routed)) => {
                        let upd = match ffn {
                            Ffn::Dense { up, down } => self.dense(up, down, &curs, 1),
                            Ffn::Moe { .. } => self.moe(il, &curs, &routed.unwrap(), 1),
                        };
                        nd.ffn_out(&lock(), il, &upd).expect("nemochonk: FFN output");
                    }
                    _ => {}
                }
            }
            t_ffn += t1.elapsed().as_secs_f64();
            if let Some(want) = self.chk.get(il) {
                let got = nd.streams(&lock()).unwrap();
                let (num, den) = got.iter().zip(want).fold((0f64, 0f64), |(n, d), (a, b)| (n + ((a - b) as f64).powi(2), d + (*b as f64).powi(2)));
                eprintln!("CHECK dev layer {il} ({}): streams rel err {:.2e}", if matches!(l.mixer, Mixer::Gdp { .. }) { "gdp" } else { "attn" }, (num / den.max(1e-30)).sqrt());
            }
        }
        if let Some((prev_il, u, u2, is_ffn)) = pending_ffn.take() {
            let d = lock();
            if is_ffn {
                if u2 != 0 { nd.ffn_out_addr2(&d, prev_il, u, u2).expect("nemochonk: final FFN output"); }
                else { nd.ffn_out_addr(&d, prev_il, u).expect("nemochonk: final FFN output"); }
            } else {
                let pl = &nd.layers[prev_il];
                d.parts[0].be.nemo_write(nd.xs.addr(), pl.attn_hc.mix(), pl.attn_hc.write(), u, nd.n).expect("nemochonk: final mixer output");
            }
        }
        if self.kv_dev { self.dev_rows = p0 + 1; }
        let mut mtp_row: Option<Vec<f32>> = None;
        let logits = if want {
            let d = lock();
            let logits = nd.head(&d, &self.out_w, cfg.eps).expect("nemochonk: head");
            if self.mtp.as_ref().is_some_and(|h| h.active) {
                mtp_row = Some(d.parts[0].be.get::<f32>(&nd.cur, 0, cfg.n_embd).expect("nemochonk: MTP head row readback"));
            }
            if taps.is_some() { capture(&d, cfg.n_layer - 1); }
            logits
        } else {
            if self.mtp.as_ref().is_some_and(|h| h.active) {
                let d = lock();
                mtp_row = nd.head_row(&d, nd.xs.addr(), cfg.eps);
            }
            vec![]
        };
        if let Some(row) = mtp_row { self.rows = vec![row]; }
        if self.hot_enabled && !self.dumping() { self.maybe_adapt_hot(); }
        if std::env::var_os("STRATA_DS_PROF").is_some() {
            use std::sync::atomic::Ordering::Relaxed;
            eprintln!("PROF 1 at {p0}: {:.0} ms (mixers {:.0}, ffn {:.0}), {} GPU round trips [device streams]", t0.elapsed().as_secs_f64() * 1e3, t_mix * 1e3, t_ffn * 1e3,
                crate::deepseek::mat::TRIPS.swap(0, Relaxed));
            { let t = &crate::deepseek::mat::RELU2_T; eprintln!("  relu2 call: host setup {:.1} ms, queue {:.1} ms, wait+readback {:.1} ms", t[0].swap(0, Relaxed) as f64 / 1e6, t[1].swap(0, Relaxed) as f64 / 1e6, t[2].swap(0, Relaxed) as f64 / 1e6); }
            eprintln!("  moe: join {:.1} ms (cpu experts {:.1}, gpu side {:.1}), host routing {:.1} ms", JOIN_NS.swap(0, Relaxed) as f64 / 1e6, CPU_NS.swap(0, Relaxed) as f64 / 1e6, GPUS_NS.swap(0, Relaxed) as f64 / 1e6, ROUTE_NS.swap(0, Relaxed) as f64 / 1e6);
            eprintln!("  relu2_chunk {:.0} ms, moe proj {:.0} ms, lat_up {:.0} ms, experts in VRAM {} of {}, admitted {}", R2_NS.swap(0, Relaxed) as f64 / 1e6,
                M_PROJ_NS.swap(0, Relaxed) as f64 / 1e6, M_UP_NS.swap(0, Relaxed) as f64 / 1e6, HITS[0].swap(0, Relaxed), HITS[1].swap(0, Relaxed), ADMITS.swap(0, Relaxed));
        }
        logits
    }

    fn dense(&self, up: &Mat, down: &Mat, curs: &[f32], _nt: usize) -> Vec<f32> {
        let xs: Vec<&[f32]> = curs.chunks_exact(up.cols).collect();
        let mut y = matvec_rows(up, &xs);
        y.par_iter_mut().for_each(|v| *v = relu_sqr(*v));
        let ys: Vec<&[f32]> = y.chunks_exact(up.rows).collect();
        matvec_rows(down, &ys)
    }

    /// Recurrent layer: conv over time, three Householder updates of a delta-net state per token, gated output.
    fn gdp(&self, il: usize, curs: &[Vec<f32>], rec: &mut Rec) -> Vec<Vec<f32>> {
        let Mixer::Gdp { q, k, v, o, gate, alpha, beta, conv, a, dt_b, norm } = &self.layers[il].mixer else { unreachable!() };
        let cfg = &self.cfg;
        let (h, d, dv, r) = (cfg.n_group, cfg.d_state, cfg.d_value, HOUSEHOLDER);
        let channels = h * (d + r * (d + dv));
        let xs = rows_of(curs);
        let nt = curs.len();
        let t_proj = std::time::Instant::now();
        let mut p = proj(&[q, k, v, alpha, beta, gate], &xs).into_iter();
        let (qp, kp, vp, al, be, gt) = (p.next().unwrap(), p.next().unwrap(), p.next().unwrap(), p.next().unwrap(), p.next().unwrap(), p.next().unwrap());
        PROJ_NS.fetch_add(t_proj.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let scale = 1.0 / (d as f32).sqrt();
        let t_core = std::time::Instant::now();
        // Conv input: the three rows before this chunk, then the chunk's q, k and v.
        let mut inp = std::mem::take(&mut rec.conv);
        inp.reserve(nt * channels);
        for t in 0..nt {
            inp.extend_from_slice(&qp[t * h * d..(t + 1) * h * d]);
            inp.extend_from_slice(&kp[t * h * d * r..(t + 1) * h * d * r]);
            inp.extend_from_slice(&vp[t * h * dv * r..(t + 1) * h * dv * r]);
        }
        // out[c] = sum_j w[c][j] * input[t - 3 + j], then silu.
        let mut mixed = vec![0f32; nt * channels];
        mixed.par_chunks_mut(channels).enumerate().for_each(|(t, m)| {
            for (c, m) in m.iter_mut().enumerate() {
                let w = &conv[c * 4..c * 4 + 4];
                *m = silu(w[0] * inp[t * channels + c] + w[1] * inp[(t + 1) * channels + c] + w[2] * inp[(t + 2) * channels + c] + w[3] * inp[(t + 3) * channels + c]);
            }
        });
        rec.conv = inp[nt * channels..].to_vec();
        // Per token and head: the normalized q and k of each update, the decay and the update strengths.
        let mut qn = vec![0f32; nt * h * d];
        qn.par_chunks_mut(d).enumerate().for_each(|(i, x)| {
            let (t, hd) = (i / h, i % h);
            x.copy_from_slice(&mixed[t * channels + hd * d..][..d]);
            l2_norm(x, 1e-6);
        });
        let mut kn = vec![0f32; nt * r * h * d];
        kn.par_chunks_mut(d).enumerate().for_each(|(i, x)| {
            let (t, step, hd) = (i / (r * h), i / h % r, i % h);
            x.copy_from_slice(&mixed[t * channels + h * d + step * h * d + hd * d..][..d]);
            l2_norm(x, 1e-6);
        });
        let gs: Vec<f32> = (0..nt * h).map(|i| {
            let g = softplus(al[i] + dt_b[i % h]) * a[i % h];
            cfg.decay_min.map_or(g, |m| g.clamp(m, 0.0)).exp()
        }).collect();
        let bs: Vec<f32> = be.iter().map(|&x| sigmoid(x)).collect();
        let outs = if nt >= 16 && dv % 32 == 0 {
            scan_rows::<32>(&mut rec.state, &mixed, &qn, &kn, &gs, &bs, h, d, dv, scale)
        } else {
            // Every row of a head's state evolves on its own, so a task takes one row through all the tokens: the row stays
            // in cache, and a head's 64 rows run on different threads.
            let rows: Vec<Vec<f32>> = rec.state.par_chunks_mut(d).enumerate().map(|(idx, row)| {
                let (hd, j) = (idx / dv, idx % dv);
                let mut res = vec![0f32; nt];
                for t in 0..nt {
                    // The decay is applied on the first update only.
                    let e = gs[t * h + hd];
                    for x in row.iter_mut() { *x *= e; }
                    for step in 0..r {
                        let kh = &kn[((t * r + step) * h + hd) * d..][..d];
                        let vv = mixed[t * channels + h * d * (1 + r) + step * h * dv + hd * dv + j];
                        let delta = (vv - dot(row, kh)) * bs[(t * r + step) * h + hd];
                        for (x, kk) in row.iter_mut().zip(kh) { *x += delta * kk; }
                    }
                    // The state is read after the last update.
                    res[t] = dot(row, &qn[(t * h + hd) * d..][..d]) * scale;
                }
                res
            }).collect();
            (0..nt).map(|t| rows.iter().map(|r| r[t]).collect()).collect()
        };
        CORE_NS.fetch_add(t_core.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        if self.dumping() {
            // llama.cpp's `attn_output` holds the read of every update ([128, heads, 3 * tokens]); only the last update of
            // a token carries the output, and `new_state` pads the value width to 128.
            let mut o3 = vec![0f32; nt * r * h * d];
            for (t, out) in outs.iter().enumerate() {
                for hd in 0..h { o3[(((t * r + r - 1) * h) + hd) * d..][..dv].copy_from_slice(&out[hd * dv..(hd + 1) * dv]); }
            }
            self.tr("attn_output", il as i32, &o3);
            let mut st = vec![0f32; h * d * d];
            for hd in 0..h { st[hd * d * d..][..dv * d].copy_from_slice(&rec.state[hd * dv * d..(hd + 1) * dv * d]); }
            self.tr("new_state", il as i32, &st);
        }
        let t_tail = std::time::Instant::now();
        // Gate, per-head RMS norm over the value width, then the output projection.
        let mut act: Vec<Vec<f32>> = outs;
        for (t, out) in act.iter_mut().enumerate() {
            for (j, x) in out.iter_mut().enumerate() { *x *= silu(gt[t * h * dv + j]); }
            if self.dumping() { self.tr("dbg_gated", il as i32, out); }
            let mut tmp = vec![0f32; dv];
            for (c, ch) in out.chunks_exact_mut(dv).enumerate() {
                let ones = vec![1f32; dv];
                rms_norm_w(ch, &ones, cfg.eps, &mut tmp);
                for (j, x) in ch.iter_mut().enumerate() { *x = tmp[j] * norm[c * dv + j]; }
            }
            if self.dumping() { self.tr("dbg_normed", il as i32, out); }
        }
        TAIL_NS.fetch_add(t_tail.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let t_wo = std::time::Instant::now();
        let y = matvec_rows(o, &rows_of(&act));
        WO_NS.fetch_add(t_wo.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        y.chunks_exact(o.rows).map(|c| c.to_vec()).collect()
    }

    /// Attention layer: one K/V head, no positions, over the keys the indexer picks (all of them while the context is
    /// no longer than `top_k`).
    fn attention(&self, il: usize, curs: &[f32], p0: usize, kv: &mut Kv) -> Vec<f32> {
        let Mixer::Attn { q, k, v, o, idx_k, idx_q, idx_w, q_norm, k_norm } = &self.layer_at(il).mixer else { unreachable!() };
        let cfg = &self.cfg;
        let (nh, hd, n) = (cfg.n_head, cfg.head_dim, cfg.n_embd);
        let nt = curs.len() / n;
        let (ih, id) = (cfg.idx_heads, cfg.idx_dim);
        let xs: Vec<&[f32]> = curs.chunks_exact(n).collect();
        let mut p = proj(&[q, k, v, idx_k], &xs).into_iter();
        let (qp, kp, vp, ik) = (p.next().unwrap(), p.next().unwrap(), p.next().unwrap(), p.next().unwrap());
        // Enforce the accounted host K/V row limit at the append boundary. The limit is
        // `min(n_ctx, DEVICE_SPARSE_MAX_CTX)` charged by `memory::host_kv_rows`; capacity is
        // reserved in bounded row steps so Vec growth cannot double past the accounted cache.
        let host_rows = p0.saturating_add(nt);
        assert!(memory::host_kv_append_fits(cfg, p0, nt),
            "nemochonk: host K/V cache row limit {} exceeded ({} + {}); host K/V above {} rows is unsupported (configure --ctx <= {})",
            memory::host_kv_rows(cfg), p0, nt, memory::DEVICE_SPARSE_MAX_CTX, memory::DEVICE_SPARSE_MAX_CTX);
        let max_rows = memory::host_kv_rows(cfg);
        memory::reserve_host_kv_rows(&mut kv.idx, host_rows, id, max_rows).expect("nemochonk: host K/V cache allocation");
        memory::reserve_host_kv_rows(&mut kv.k, host_rows, hd, max_rows).expect("nemochonk: host K/V cache allocation");
        memory::reserve_host_kv_rows(&mut kv.v, host_rows, hd, max_rows).expect("nemochonk: host K/V cache allocation");
        let mut nk = vec![0f32; id];
        for t in 0..nt {
            layer_norm(&ik[t * id..(t + 1) * id], &k_norm.0, &k_norm.1, cfg.norm_eps, &mut nk);
            kv.idx.extend(round_f16(&nk));
            kv.k.extend(round_f16(&kp[t * hd..(t + 1) * hd]));
            kv.v.extend(round_f16(&vp[t * hd..(t + 1) * hd]));
        }
        // The indexer is skipped while no query can see more than `top_k` keys.
        let n_kv = p0 + nt;
        let sel_on = n_kv > cfg.idx_top_k;
        let (iq, iw) = if sel_on {
            let mut normed = vec![0f32; nt * n];
            normed.par_chunks_mut(n).zip(curs.par_chunks(n)).for_each(|(y, c)| layer_norm(c, &q_norm.0, &q_norm.1, cfg.norm_eps, y));
            let ns: Vec<&[f32]> = normed.chunks_exact(n).collect();
            (matvec_rows(idx_q, &ns), matvec_rows(idx_w, &xs))
        } else { (vec![], vec![]) };
        let wscale = 1.0 / ((id * ih) as f32).sqrt();
        let scale = 1.0 / (hd as f32).sqrt();
        let (kc, vc, ic) = (&kv.k, &kv.v, &kv.idx);
        let t_core = std::time::Instant::now();
        let ndev_present = self.ndev.is_some();
        let device_sparse_admitted = self.ndev.as_ref().is_some_and(|nd| nd.sparse_work.is_some());
        let device_kv_admitted = self.ndev.as_ref().is_some_and(|nd| nd.layers.get(il).is_some_and(|l| l.kv.is_some()));
        let gpu_attn_disabled = std::env::var_os("STRATA_NEMO_NOGPUATT").is_some();
        let shape_ok = (ih, id, cfg.idx_top_k, nh, hd) == (4, 128, 2048, 16, 256);
        let cuda_backend = !ndev_present && open_cuda_backend();
        // The reserve must match the runtime backend and path: Vulkan's defensive allowance
        // (262,144-row cap) needs an `ndev` whose admitted `sparse_work` the gate checks below;
        // CUDA's 32,768-row allowance is used without `ndev` (CUDA never builds one).
        let host_sparse_allowance = match self.host_sparse_backend {
            memory::HostSparseBackend::Vulkan => ndev_present,
            memory::HostSparseBackend::Cuda => !ndev_present,
            memory::HostSparseBackend::None => false,
        };
        if host_attention_gpu_sparse_ready(host_sparse_allowance, ndev_present, device_sparse_admitted, cuda_backend,
                sel_on, fast(), self.force_host, self.dumping(), shape_ok, gpu_attn_disabled) && il < self.layers.len()
            && let Some(d) = crate::deepseek::mat::dev::get()
        {
            // Release the device lock before projecting the attention output.
            let got = d.lock().unwrap().nemo_sparse(&mut kv.sparse, kc, vc, ic, &qp, &iq, &iw, nt, n_kv);
            if let Some(a) = got {
                ATT_NS.fetch_add(t_core.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                return matvec_rows(o, &a.chunks_exact(nh * hd).collect::<Vec<_>>());
            }
            kv.sparse = None;
        }
        // The keys each query attends, ascending (None: all that precede it).
        let picks: Vec<Option<Vec<u32>>> = (0..nt).into_par_iter().map(|t| {
            let valid = p0 + t + 1;
            (sel_on && valid > cfg.idx_top_k).then(|| {
                let qs = &iq[t * ih * id..(t + 1) * ih * id];
                let ws = &iw[t * ih..(t + 1) * ih];
                let packed = (ih == 4).then(|| pack_heads::<4>(qs, id));
                let key = |p: usize| &ic[p * id..(p + 1) * id];
                let weight = |dots: [f32; 4]| -> f32 {
                    dots.into_iter().zip(ws).map(|(v, &w)| v.max(0.0) * w * wscale).sum()
                };
                let fill = |base: usize, out: &mut [(f32, u32)]| {
                    if let Some(q) = &packed {
                        packed_dots(q, out.len(), |i| key(base + i), |i, row| {
                            out[i] = (weight(row), (base + i) as u32);
                        });
                    } else {
                        for (i, dst) in out.iter_mut().enumerate() {
                            let p = base + i;
                            let s = (0..ih).map(|h| dot(&qs[h * id..(h + 1) * id], key(p)).max(0.0) * ws[h] * wscale).sum();
                            *dst = (s, p as u32);
                        }
                    }
                };
                let mut scored = vec![(0.0, 0); valid];
                if nt >= 4 {
                    fill(0, &mut scored);
                } else {
                    scored.par_chunks_mut(64).enumerate().for_each(|(i, out)| fill(i * 64, out));
                }
                scored.select_nth_unstable_by(cfg.idx_top_k - 1, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                scored.truncate(cfg.idx_top_k);
                let mut p: Vec<u32> = scored.into_iter().map(|s| s.1).collect();
                p.sort_unstable();
                p
            })
        }).collect();
        if self.dumping() && sel_on {
            // llama.cpp's `indexer_top_k` layout: a row of `top_k` ids a token; -1 where a token has fewer keys.
            let mut rows = vec![-1i32; nt * cfg.idx_top_k];
            for (t, p) in picks.iter().enumerate() {
                let all: Vec<u32>;
                let p = match p { Some(p) => p, None => { all = (0..(p0 + t + 1) as u32).collect(); &all } };
                for (d, &k) in rows[t * cfg.idx_top_k..].iter_mut().zip(p) { *d = k as i32; }
            }
            self.tr("indexer_top_k", il as i32, &rows.iter().map(|&x| f32::from_bits(x as u32)).collect::<Vec<_>>());
        }
        let mut att = vec![0f32; nt * nh * hd];
        if !sel_on && !self.dumping() && !self.force_host && !gpu_attn_disabled && device_kv_admitted
            && let Some(d) = crate::deepseek::mat::dev::get()
        {
            let got = { let d = d.lock().unwrap(); d.nemo_attn_chunk(&qp, &kv.k, &kv.v, p0, nt, nh, hd, scale) };
            if let Some(a) = got {
                ATT_NS.fetch_add(t_core.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                return matvec_rows(o, &a.chunks_exact(nh * hd).collect::<Vec<_>>());
            }
        }
        att.par_chunks_mut(nh * hd).zip(picks.into_par_iter()).enumerate().for_each(|(t, (out, picked))| {
            let keys = picked.unwrap_or_else(|| (0..(p0 + t + 1) as u32).collect());
            let n = keys.len();
            let query = &qp[t * nh * hd..(t + 1) * nh * hd];
            let normalize = |p: &mut [f32]| {
                let mx = p.iter().cloned().fold(f32::MIN, f32::max);
                let mut z = 0f32;
                for s in p.iter_mut() { *s = (*s - mx).exp(); z += *s; }
                for s in p.iter_mut() { *s /= z; }
            };
            if nh == 16 && n > 0 {
                let offset = |i: usize| keys[i] as usize * hd;
                if nt >= 4 {
                    grouped_attention::<16>(query, out, kc, vc, n, scale, offset, normalize);
                } else {
                    // For short chunks, parallelize across groups of heads sharing the same KV rows.
                    out.par_chunks_mut(4 * hd).zip(query.par_chunks(4 * hd)).for_each(|(rows, q)| {
                        grouped_attention::<4>(q, rows, kc, vc, n, scale, offset, normalize);
                    });
                }
                return;
            }
            if nt >= 4 {
                let mut sc = vec![0f32; nh * n];
                for (i, &k) in keys.iter().enumerate() {
                    let key = &kc[k as usize * hd..(k as usize + 1) * hd];
                    for h in 0..nh { sc[h * n + i] = dot(&query[h * hd..(h + 1) * hd], key) * scale; }
                }
                for p in sc.chunks_exact_mut(n) { normalize(p); }
                for (i, &k) in keys.iter().enumerate() {
                    let vr = &vc[k as usize * hd..(k as usize + 1) * hd];
                    for h in 0..nh {
                        let w = sc[h * n + i];
                        for (x, vv) in out[h * hd..(h + 1) * hd].iter_mut().zip(vr) { *x += w * vv; }
                    }
                }
                return;
            }
            out.par_chunks_mut(hd).enumerate().for_each(|(h, o)| {
                let qh = &qp[(t * nh + h) * hd..(t * nh + h + 1) * hd];
                let mut p: Vec<f32> = keys.iter().map(|&k| dot(qh, &kc[k as usize * hd..(k as usize + 1) * hd]) * scale).collect();
                let mx = p.iter().cloned().fold(f32::MIN, f32::max);
                let mut z = 0f32;
                for s in p.iter_mut() { *s = (*s - mx).exp(); z += *s; }
                for (s, &k) in p.iter().zip(&keys) {
                    let w = s / z;
                    for (x, vv) in o.iter_mut().zip(&vc[k as usize * hd..(k as usize + 1) * hd]) { *x += w * vv; }
                }
            });
        });
        ATT_NS.fetch_add(t_core.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        matvec_rows(o, &att.chunks_exact(nh * hd).collect::<Vec<_>>())
    }

    /// The routed experts of a prompt chunk on the GPU: every expert in VRAM or streamed up (`staged`), in groups that
    /// bound the temporary VRAM, each group one `relu2_chunk` call; a group the GPU cannot take runs on the CPU.
    /// Returns the weighted sums of the experts' down rows per token, and the shared expert's down rows (`shared`
    /// when the device path already produced them, else computed from `sh_act`).
    #[allow(clippy::too_many_arguments)]
    fn moe_experts_chunk(&self, by_e: &std::collections::BTreeMap<usize, Vec<(usize, usize)>>, sels: &[Vec<(usize, f32)>], lat: &[f32],
                         sh_act: &[f32], up_exps: &Mat, down_exps: &Mat, down_sh: &Mat, shared: Option<Vec<f32>>) -> (Vec<Vec<f32>>, Vec<f32>) {
        let cfg = &self.cfg;
        let (ne, nl, nt, k) = (cfg.n_expert, cfg.latent, sels.len(), cfg.n_used);
        let speed = fast() && self.device_moe;
        let cpumin: usize = std::env::var("STRATA_NEMO_CPUMIN").ok().and_then(|v| v.parse().ok()).unwrap_or(if speed { 4 } else { 24 });
        let exs: Vec<(usize, &Vec<(usize, usize)>, Mat, Mat)> = by_e.iter().map(|(&e, uses)| {
            // Reserve cache space for hot experts across the model. Otherwise the
            // first few layers can fill it with experts used only once in the prompt.
            if speed && uses.len() <= cpumin {
                let up = up_exps.expert_host(e, ne);
                let down = down_exps.expert_host(e, ne);
                let cached = crate::deepseek::mat::dev::get().is_some_and(|d| {
                    let d = d.lock().unwrap();
                    d.resident(up.data) && d.resident(down.data)
                });
                if !cached { return (e, uses, up.staged(), down.staged()); }
            }
            let (up, down) = self.cached_expert(up_exps, down_exps, e);
            // An expert with only one matrix in VRAM streams both: the call needs them on one device.
            let both = up.gpu.is_some_and(|g| g != crate::deepseek::mat::dev::STAGED) && down.gpu.is_some_and(|g| g != crate::deepseek::mat::dev::STAGED);
            if both { (e, uses, up, down) } else { (e, uses, up_exps.expert_host(e, ne).staged(), down_exps.expert_host(e, ne).staged()) }
        }).collect();
        let resident = exs.iter().filter(|x| x.2.gpu != Some(crate::deepseek::mat::dev::STAGED)).count();
        HITS[0].fetch_add(resident as u64, std::sync::atomic::Ordering::Relaxed);
        HITS[1].fetch_add(exs.len() as u64, std::sync::atomic::Ordering::Relaxed);
        if std::env::var_os("STRATA_DS_PROF").is_some() {
            const NB: usize = 6;
            let edges = [1usize, 5, 9, 17, 33, usize::MAX];
            let mut cnt = [0usize; NB];
            let mut bts = [0usize; NB];
            let mut tot = 0usize;
            for x in &exs {
                if x.2.gpu != Some(crate::deepseek::mat::dev::STAGED) { continue; }
                let n = x.1.len();
                let b = edges.iter().position(|&e| n < e).unwrap_or(NB - 1);
                cnt[b] += 1;
                bts[b] += x.2.data.len() + x.3.data.len();
                tot += x.2.data.len() + x.3.data.len();
            }
            let names = ["1", "2..4", "5..8", "9..16", "17..32", "33+"];
            let line: Vec<String> = (0..NB).map(|i| format!("{}: {} ({:.1}%)", names[i], cnt[i], if tot > 0 { 100.0 * bts[i] as f64 / tot as f64 } else { 0.0 })).collect();
            eprintln!("CHUNK HIST staged experts {} ({} MiB): {}", cnt.iter().sum::<usize>(), tot >> 20, line.join("  "));
        }
        // Staged experts with at most `STRATA_NEMO_CPUMIN` token uses run on the CPU concurrently with the GPU groups.
        let staged = |x: &(usize, &Vec<(usize, usize)>, Mat, Mat)| x.2.gpu == Some(crate::deepseek::mat::dev::STAGED);
        let (cpu_exs, gpu_exs): (Vec<&(usize, &Vec<(usize, usize)>, Mat, Mat)>, Vec<&(usize, &Vec<(usize, usize)>, Mat, Mat)>) =
            exs.iter().partition(|x| cpumin > 0 && staged(x) && x.1.len() <= cpumin);
        let budget = 192usize << 20;
        // Match the AVX2 Q8_K dots. Keep the CPU activation and combine, including
        // the original order of small staged experts at the end of the sum.
        use crate::quant::GgmlType::{IQ1S, IQ2S, IQ2XS, IQ2XXS};
        let supported = |m: &Mat| matches!(m.ty, IQ1S | IQ2S | IQ2XS | IQ2XXS);
        let exact_iq = !self.device_moe && supported(up_exps) && supported(down_exps)
            && cfg!(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))
            && ["STRATA_SCALAR", "STRATA_AVX512", "STRATA_CPU_REF", "STRATA_NEMO_CUDA_MOE"]
                .iter().all(|name| std::env::var_os(name).is_none());
        let sums_gpu = || {
            let mut sums = vec![vec![0f32; nl]; nt];
            let exs = &gpu_exs;
            let mut i = 0;
            while i < exs.len() {
                let (mut j, mut bytes) = (i, 0usize);
                while j < exs.len() && (j == i || bytes + exs[j].2.data.len() + exs[j].3.data.len() <= budget) {
                    if exs[j].2.gpu == Some(crate::deepseek::mat::dev::STAGED) { bytes += exs[j].2.data.len() + exs[j].3.data.len(); }
                    j += 1;
                }
                let g = &exs[i..j];
                let ups: Vec<Mat> = g.iter().map(|x| x.2).collect();
                let downs: Vec<Mat> = g.iter().map(|x| x.3).collect();
                let t_r2 = std::time::Instant::now();
                let got = if self.device_moe {
                    let pairs: Vec<Vec<_>> = g.iter().map(|x| x.1.iter().map(|&(t, kk)| (t, kk, sels[t][kk].1)).collect()).collect();
                    crate::deepseek::mat::relu2_chunk(&ups, &downs, &pairs, lat, k, RELU_CLAMP)
                } else { None };
                let iq_rows = || {
                    let dev = crate::deepseek::mat::dev::get()?;
                    let counts: Vec<_> = g.iter().map(|x| x.1.len()).collect();
                    let ids: Vec<_> = g.iter().flat_map(|x| x.1.iter().map(|&(t, _)| t as i32)).collect();
                    let mut h = dev.lock().unwrap().nemo_iq_rows(&ups, &counts, Some(&ids), lat)?;
                    h.par_iter_mut().for_each(|v| *v = relu_sqr(*v));
                    dev.lock().unwrap().nemo_iq_rows(&downs, &counts, None, &h)
                };
                let rows = exact_iq.then(iq_rows).flatten();
                R2_NS.fetch_add(t_r2.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                if let Some(y) = rows {
                    let uses = g.iter().flat_map(|x| x.1.iter());
                    for (&(t, kk), row) in uses.zip(y.chunks_exact(nl)) {
                        let w = sels[t][kk].1;
                        for (a, b) in sums[t].iter_mut().zip(row) { *a += w * b; }
                    }
                    i = j;
                    continue;
                }
                match got {
                    Some(y) => {
                        if std::env::var_os("STRATA_NEMO_CHECK").is_some() {
                            // The same group on the CPU, to compare the GPU kernel with.
                            let mut want = vec![0f32; nt * nl];
                            for x in g {
                                let xs: Vec<&[f32]> = x.1.iter().map(|&(t, _)| &lat[t * nl..(t + 1) * nl]).collect();
                                let (up, down) = (up_exps.expert_host(x.0, ne), down_exps.expert_host(x.0, ne));
                                let mut h = matvec_rows(&up, &xs);
                                h.iter_mut().for_each(|v| *v = relu_sqr(*v));
                                let o = matvec_rows(&down, &h.chunks_exact(up.rows).collect::<Vec<_>>());
                                for (&(t, kk), d) in x.1.iter().zip(o.chunks_exact(nl)) { for (a, b) in want[t * nl..(t + 1) * nl].iter_mut().zip(d) { *a += sels[t][kk].1 * b; } }
                            }
                            let num: f32 = want.iter().zip(&y).map(|(a, b)| (a - b) * (a - b)).sum();
                            let den: f32 = want.iter().map(|a| a * a).sum();
                            eprintln!("CHECK group of {} experts: relu2_chunk vs CPU rel err {:.3e}", g.len(), (num / den).sqrt());
                        }
                        for (s, y) in sums.iter_mut().zip(y.chunks_exact(nl)) { for (a, b) in s.iter_mut().zip(y) { *a += b; } }
                    }
                    None => {
                        let outs: Vec<Vec<f32>> = g.par_iter().map(|x| {
                            let xs: Vec<&[f32]> = x.1.iter().map(|&(t, _)| &lat[t * nl..(t + 1) * nl]).collect();
                            let (up, down) = (up_exps.expert_host(x.0, ne), down_exps.expert_host(x.0, ne));
                            let mut y = matvec_rows(&up, &xs);
                            y.iter_mut().for_each(|v| *v = relu_sqr(*v));
                            matvec_rows(&down, &y.chunks_exact(up.rows).collect::<Vec<_>>())
                        }).collect();
                        for (x, dy) in g.iter().zip(&outs) {
                            for (&(t, kk), d) in x.1.iter().zip(dy.chunks_exact(nl)) { for (a, b) in sums[t].iter_mut().zip(d) { *a += sels[t][kk].1 * b; } }
                        }
                    }
                }
                i = j;
            }
            sums
        };
        let cpu_outs = || -> Vec<Vec<f32>> {
            let t = std::time::Instant::now();
            let r: Vec<Vec<f32>> = cpu_exs.par_iter().map(|x| {
                let xs: Vec<&[f32]> = x.1.iter().map(|&(t, _)| &lat[t * nl..(t + 1) * nl]).collect();
                let (up, down) = (up_exps.expert_host(x.0, ne), down_exps.expert_host(x.0, ne));
                let mut y = matvec_rows(&up, &xs);
                y.iter_mut().for_each(|v| *v = relu_sqr(*v));
                matvec_rows(&down, &y.chunks_exact(up.rows).collect::<Vec<_>>())
            }).collect();
            CPU_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            r
        };
        let t_join = std::time::Instant::now();
        // The GPU loop stays on this thread (its staging memcpy is the bottleneck and ran 10% slower on a pool worker);
        // the CPU experts run on the pool from a helper thread.
        let (mut sums, cpu_outs) = std::thread::scope(|sc| {
            let h = sc.spawn(cpu_outs);
            let sums = sums_gpu();
            (sums, h.join().expect("nemochonk: CPU experts"))
        });
        JOIN_NS.fetch_add(t_join.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        // The CPU experts' contributions are added after the GPU groups.
        for (x, dy) in cpu_exs.iter().zip(&cpu_outs) {
            for (&(t, kk), d) in x.1.iter().zip(dy.chunks_exact(nl)) {
                let w = sels[t][kk].1;
                for (a, b) in sums[t].iter_mut().zip(d) { *a += w * b; }
            }
        }
        let shared = shared.unwrap_or_else(|| matvec_rows(down_sh, &sh_act.chunks_exact(down_sh.cols).collect::<Vec<_>>()));
        (sums, shared)
    }

    /// Latent MoE: routing on `routed`, experts on its 768-wide projection, the shared expert on `curs`.
    fn moe(&self, il: usize, curs: &[f32], routed: &[f32], nt: usize) -> Vec<f32> {
        let Some((_, _, Ffn::Moe { gate_inp, bias, lat_down, up_exps, down_exps, up_sh, down_sh, .. })) = &self.layer_at(il).ffn else { unreachable!() };
        let cfg = &self.cfg;
        let (ne, nl) = (cfg.n_expert, cfg.latent);
        let n = cfg.n_embd;
        let rs: Vec<&[f32]> = routed.chunks_exact(n).collect();
        // The router, the latent projection and the shared expert's up read inputs that are all ready: one round trip.
        let t_m = std::time::Instant::now();
        let cs: Vec<&[f32]> = curs.chunks_exact(n).collect();
        // One token (decode, no dump): the shared expert's down joins the same round trip, so the grouped expert call below
        // is the only other one. A prompt chunk (no dump) does the same for the whole chunk (`nemo_moe_chunk_in`).
        // `STRATA_NEMO_NOFUSE=1` keeps the separate trips.
        let bias_dev = self.ndev.as_ref().and_then(|nd| nd.layers.get(il)).and_then(|l| l.ffn.as_ref())
            .and_then(|f| f.bias.as_ref()).map(|b| b.addr());
        let routed_dev = if nt > 1 && !self.dumping() && self.device_moe && (bias_dev.is_some() || il >= self.layers.len())
            && std::env::var_os("STRATA_NEMO_NOGPUROUTE").is_none() {
            let dev = || crate::deepseek::mat::dev::get().map(|d| d.lock().unwrap());
            dev().and_then(|d| d.nemo_moe_chunk_route(gate_inp, lat_down, up_sh, down_sh, routed, curs, nt, RELU_CLAMP,
                bias_dev.unwrap_or(0), if bias_dev.is_some() { None } else { Some(bias) }, cfg.n_used, cfg.weights_norm, cfg.weights_scale))
        } else { None };
        let fused: Option<(Vec<f32>, Vec<f32>, Vec<f32>)> = if self.device_moe && !self.dumping() && std::env::var_os("STRATA_NEMO_NOFUSE").is_none()
            && routed_dev.is_none() {
            let dev = || crate::deepseek::mat::dev::get().map(|d| d.lock().unwrap());
            if nt == 1 && nt < gpu_moe_min() {
                dev().and_then(|d| d.nemo_moe_in(gate_inp, lat_down, up_sh, down_sh, &routed[..gate_inp.cols], curs, RELU_CLAMP))
            } else if nt > 1 {
                dev().and_then(|d| d.nemo_moe_chunk_in(gate_inp, lat_down, up_sh, down_sh, routed, curs, nt, RELU_CLAMP))
            } else { None }
        } else { None };
        let mut pre_sels: Option<Vec<Vec<(usize, f32)>>> = None;
        let (logits, lat, sh_act, pre_shared) = if let Some((ids, wts, lat, sh)) = routed_dev {
            let mut sels = Vec::with_capacity(nt);
            for t in 0..nt {
                sels.push((0..cfg.n_used).map(|j| (ids[t * cfg.n_used + j] as usize, wts[t * cfg.n_used + j])).collect());
            }
            pre_sels = Some(sels);
            (Vec::new(), lat, Vec::new(), Some(sh))
        } else {
            match fused {
            Some((lg, la, sh)) => {
                if nt > 1 && std::env::var_os("STRATA_NEMO_CHECK").is_some() {
                    // The same inputs through the host path, to compare the device chunk with.
                    let mut p = proj_x(&[(gate_inp, &rs), (lat_down, &rs), (up_sh, &cs)]).into_iter();
                    let (wl, wla, want_sh) = (p.next().unwrap(), p.next().unwrap(), p.nth(0).unwrap());
                    let mut ha = want_sh;
                    ha.par_iter_mut().for_each(|v| *v = relu_sqr(*v));
                    let wsh = matvec_rows(down_sh, &ha.chunks_exact(down_sh.cols).collect::<Vec<_>>());
                    let rel = |a: &[f32], b: &[f32]| {
                        let (n, d) = a.iter().zip(b).fold((0f64, 0f64), |(n, d), (x, y)| (n + ((x - y) as f64).powi(2), d + (*y as f64).powi(2)));
                        (n / d.max(1e-30)).sqrt()
                    };
                    eprintln!("CHECK shared expert layer {il}: rel err {:.3e}", rel(&sh, &wsh));
                    eprintln!("CHECK moe proj layer {il}: logits {:.3e} latent {:.3e}", rel(&lg, &wl), rel(&la, &wla));
                }
                (lg, la, Vec::new(), Some(sh))
            }
            None => {
                let mut p = proj_x(&[(gate_inp, &rs), (lat_down, &rs), (up_sh, &cs)]).into_iter();
                let (logits, lat, mut sh_act) = (p.next().unwrap(), p.next().unwrap(), p.nth(0).unwrap());
                sh_act.par_iter_mut().for_each(|v| *v = relu_sqr(*v));
                (logits, lat, sh_act, None)
            }
            }
        };
        M_PROJ_NS.fetch_add(t_m.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        if self.dumping() && nt == 1 { self.tr("ffn_moe_logits", il as i32, &logits); }
        // Per token: the experts with the best sigmoid score plus bias, weighted by the plain score.
        let t_route = std::time::Instant::now();
        let sels: Vec<Vec<(usize, f32)>> = if let Some(s) = pre_sels { s } else { logits.par_chunks_exact(ne).map(|lg| {
            let probs: Vec<f32> = lg.iter().map(|&x| sigmoid(x)).collect();
            let idx = top_experts(&probs, bias, cfg.n_used);
            let mut w: Vec<f32> = idx.iter().map(|&e| probs[e]).collect();
            if cfg.weights_norm {
                let sum = w.iter().sum::<f32>().max(6.103515625e-5);
                for x in &mut w { *x /= sum; }
            }
            for x in &mut w { *x *= cfg.weights_scale; }
            idx.into_iter().zip(w).collect()
        }).collect() };
        if self.dumping() {
            // Expert ids as i32, like llama.cpp's `ffn_moe_topk`.
            let ids: Vec<f32> = sels.iter().flat_map(|s| s.iter().map(|x| f32::from_bits(x.0 as u32))).collect();
            self.tr("ffn_moe_topk", il as i32, &ids);
        }
        let mut by_e: std::collections::BTreeMap<usize, Vec<(usize, usize)>> = Default::default();
        for (t, sel) in sels.iter().enumerate() {
            for (k, &(e, _)) in sel.iter().enumerate() { by_e.entry(e).or_default().push((t, k)); }
        }
        ROUTE_NS.fetch_add(t_route.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let big = nt >= gpu_moe_min() && crate::deepseek::mat::dev_info().is_some();
        if big { self.count_uses(il, nt, &by_e); }
        let (sums, shared): (Vec<Vec<f32>>, Vec<f32>) = if big {
            self.moe_experts_chunk(&by_e, &sels, &lat, &sh_act, up_exps, down_exps, down_sh, pre_shared)
        } else {
            // Where each expert runs: the ones in VRAM on the GPU (one round trip for the ups, one for the downs), the
            // others on the CPU from the mapped file, both at once. `cached_expert` fills free expert-cache room
            // and never evicts.
            let mut exs: Vec<(usize, &Vec<(usize, usize)>, Mat, Mat)> = by_e.iter()
                .map(|(&e, uses)| { let (up, down) = self.cached_expert(up_exps, down_exps, e); (e, uses, up, down) }).collect();
            let resident = |x: &(usize, &Vec<(usize, usize)>, Mat, Mat)| x.2.gpu.is_some() && x.3.gpu.is_some();
            if il >= self.layers.len() && std::env::var_os("STRATA_NEMO_MTP_TRACE").is_some() {
                let r = exs.iter().filter(|x| resident(x)).count();
                let g = exs.iter().filter(|x| x.2.gpu.is_some() || x.3.gpu.is_some()).count();
                eprintln!("mtp head moe: {} experts, resident {r}, any_gpu {g}", exs.len());
            }
            HITS[0].fetch_add(exs.iter().filter(|x| resident(x)).count() as u64, std::sync::atomic::Ordering::Relaxed);
            HITS[1].fetch_add(exs.len() as u64, std::sync::atomic::Ordering::Relaxed);
            // The cache follows what the text routes to: the most used of the experts that missed may take the slots of
            // a less used resident one (`Dev::admit`, one expert a layer at most). `STRATA_NEMO_NOADMIT=1` and
            // `--fixed-experts` turn it off.
            if !self.fixed && std::env::var_os("STRATA_NEMO_NOADMIT").is_none() && let Some(d) = crate::deepseek::mat::dev::get() {
                let mut d = d.lock().unwrap();
                let mat = |m: Mat<'a>| (m.data, m.ty, m.rows, m.cols, m.scale);
                let miss: Vec<usize> = (0..exs.len()).filter(|&i| !resident(&exs[i])).collect();
                let cands: Vec<_> = miss.iter().map(|&i| [mat(exs[i].2), mat(exs[i].3)]).collect();
                if let Some(c) = d.admit(&cands) {
                    let x = &mut exs[miss[c]];
                    for m in [&mut x.2, &mut x.3] { m.gpu = d.ex.get(&(m.data.as_ptr() as usize)).map(|&p| d.exs[p].0); }
                    ADMITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
            let gather = |uses: &Vec<(usize, usize)>| -> Vec<f32> { uses.iter().flat_map(|&(t, _)| lat[t * nl..(t + 1) * nl].iter().copied()).collect() };
            if let Some(shared) = pre_shared {
                // The experts in VRAM run as one grouped pair of GEMMs, the others on the CPU at the same time.
                let g: Vec<&(usize, &Vec<(usize, usize)>, Mat, Mat)> = exs.iter().filter(|x| resident(x)).collect();
                let c: Vec<&(usize, &Vec<(usize, usize)>, Mat, Mat)> = exs.iter().filter(|x| !resident(x)).collect();
                let cpu_run = |list: &[&(usize, &Vec<(usize, usize)>, Mat, Mat)]| -> Vec<Vec<f32>> {
                    list.par_iter().map(|x| {
                        let xs: Vec<&[f32]> = x.1.iter().map(|&(t, _)| &lat[t * nl..(t + 1) * nl]).collect();
                        let (up, down) = (Mat { gpu: None, ..x.2 }, Mat { gpu: None, ..x.3 });
                        let mut y = matvec_rows(&up, &xs);
                        y.iter_mut().for_each(|v| *v = relu_sqr(*v));
                        matvec_rows(&down, &y.chunks_exact(up.rows).collect::<Vec<_>>())
                    }).collect()
                };
                let (ups, downs): (Vec<Mat>, Vec<Mat>) = g.iter().map(|x| (x.2, x.3)).unzip();
                let pairs: Vec<Vec<(usize, usize, f32)>> = g.iter().map(|x| x.1.iter().map(|&(t, k)| (t, k, sels[t][k].1)).collect()).collect();
                let t_join = std::time::Instant::now();
                let (gsum, cpu_out) = rayon::join(|| {
                    let t = std::time::Instant::now();
                    let r = if g.is_empty() { Some(vec![0f32; nt * nl]) } else { crate::deepseek::mat::relu2_chunk(&ups, &downs, &pairs, &lat, cfg.n_used, RELU_CLAMP) };
                    GPUS_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                    r
                }, || { let t = std::time::Instant::now(); let r = cpu_run(&c); CPU_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed); r });
                JOIN_NS.fetch_add(t_join.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                // A grouped call the GPU refused (a scaled matrix, no room): those experts run on the CPU after all.
                let (mut sums, extra): (Vec<Vec<f32>>, Vec<Vec<f32>>) = match gsum {
                    Some(v) => (v.chunks_exact(nl).map(|c| c.to_vec()).collect(), vec![]),
                    None => (vec![vec![0f32; nl]; nt], cpu_run(&g)),
                };
                // The CPU experts of a token are added in its selection order.
                let mut add: Vec<Vec<(usize, &[f32])>> = vec![vec![]; nt];
                let cpu_list: Vec<&&(usize, &Vec<(usize, usize)>, Mat, Mat)> = if extra.is_empty() { c.iter().collect() } else { c.iter().chain(g.iter()).collect() };
                let outs = cpu_out.iter().chain(extra.iter());
                for (x, dy) in cpu_list.iter().zip(outs) {
                    for (&(t, k), d) in x.1.iter().zip(dy.chunks_exact(nl)) { add[t].push((k, d)); }
                }
                for (t, a) in add.iter_mut().enumerate() {
                    a.sort_by_key(|x| x.0);
                    for &(k, d) in a.iter() { let w = sels[t][k].1; for j in 0..nl { sums[t][j] += w * d[j]; } }
                }
                return self.moe_finish(il, sums, shared, nt);
            }
            // The shared expert's down rides in the round trip of the routed downs.
            let gpu_side = || -> (Vec<Vec<f32>>, Vec<f32>) {
                let t = std::time::Instant::now();
                let r = (|| {
                let g: Vec<_> = exs.iter().filter(|x| resident(x)).collect();
                let x: Vec<f32> = g.iter().flat_map(|x| gather(x.1)).collect();
                let mut y = if g.is_empty() { vec![] } else { matvec_rows_many(&g.iter().map(|x| (x.2, x.1.len())).collect::<Vec<_>>(), &x) };
                y.iter_mut().for_each(|v| *v = relu_sqr(*v));
                y.extend_from_slice(&sh_act);
                let mut jobs: Vec<(Mat, usize)> = g.iter().map(|x| (x.3, x.1.len())).collect();
                jobs.push((*down_sh, nt));
                let d = matvec_rows_many(&jobs, &y);
                let mut at = 0;
                let outs = g.iter().map(|x| { at += x.1.len() * nl; d[at - x.1.len() * nl..at].to_vec() }).collect();
                (outs, d[at..].to_vec())
                })();
                GPUS_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                r
            };
            let cpu_side = || -> Vec<Vec<f32>> {
                let t = std::time::Instant::now();
                let c: Vec<_> = exs.iter().filter(|x| !resident(x)).collect();
                let r = c.par_iter().map(|x| {
                    let xs: Vec<&[f32]> = x.1.iter().map(|&(t, _)| &lat[t * nl..(t + 1) * nl]).collect();
                    // An expert with only one matrix in VRAM runs wholly on the CPU: its GPU half would cost a round trip.
                    let (up, down) = (Mat { gpu: None, ..x.2 }, Mat { gpu: None, ..x.3 });
                    let mut y = matvec_rows(&up, &xs);
                    y.iter_mut().for_each(|v| *v = relu_sqr(*v));
                    matvec_rows(&down, &y.chunks_exact(up.rows).collect::<Vec<_>>())
                }).collect();
                CPU_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                r
            };
            let t_join = std::time::Instant::now();
            let ((mut a, shared), mut b) = rayon::join(gpu_side, cpu_side);
            JOIN_NS.fetch_add(t_join.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            let (mut a, mut b) = (a.drain(..), b.drain(..));
            let res: Vec<Vec<f32>> = exs.iter().map(|x| if resident(x) { a.next().unwrap() } else { b.next().unwrap() }).collect();
            let mut ds: Vec<Vec<&[f32]>> = sels.iter().map(|s| vec![&[][..]; s.len()]).collect();
            for (x, dy) in exs.iter().zip(&res) {
                for (&(t, k), d) in x.1.iter().zip(dy.chunks_exact(nl)) { ds[t][k] = d; }
            }
        // The experts of a token are summed in its selection order.
        let sums: Vec<Vec<f32>> = (0..nt).map(|t| {
            let mut sum = vec![0f32; nl];
            for (d, &(_, w)) in ds[t].iter().zip(&sels[t]) { for j in 0..nl { sum[j] += w * d[j]; } }
            sum
        }).collect();
        (sums, shared)
        };
        self.moe_finish(il, sums, shared, nt)
    }

    /// The latent sums of a MoE layer: normed, projected back up, and the shared expert's rows added.
    fn moe_finish(&self, il: usize, sums: Vec<Vec<f32>>, shared: Vec<f32>, nt: usize) -> Vec<f32> {
        let Some((_, _, Ffn::Moe { lat_up, routed_norm, down_sh, .. })) = &self.layer_at(il).ffn else { unreachable!() };
        let (cfg, nl) = (&self.cfg, self.cfg.latent);
        debug_assert_eq!(sums.len(), nt);
        let mut latent = vec![0f32; nt * nl];
        latent.par_chunks_mut(nl).zip(sums.par_iter()).for_each(|(out, sum)| rms_norm_w(sum, routed_norm, cfg.eps, out));
        let t_m = std::time::Instant::now();
        let slices: Vec<&[f32]> = latent.chunks_exact(nl).collect();
        let up = matvec_rows(lat_up, &slices);
        M_UP_NS.fetch_add(t_m.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let mut out = vec![0f32; up.len()];
        out.par_chunks_mut(lat_up.rows).zip(up.par_chunks(lat_up.rows)).zip(shared.par_chunks(down_sh.rows))
            .for_each(|((o, u), s)| for ((a, b), c) in o.iter_mut().zip(u).zip(s) { *a = b + c; });
        out
    }
}

/// Compare full and half chunks within each sparse context band. The configured
/// maximum still determines workspace admission. Never time a partial tail.
#[derive(Default)]
struct PrefillPace {
    band: Option<usize>,
    samples: usize,
    full: f64,
    half: f64,
}

impl PrefillPace {
    fn enabled() -> Option<Self> {
        (std::env::var("STRATA_NEMO_AUTO_CHUNK").as_deref() == Ok("1")).then(Self::default)
    }

    fn next(&mut self, pos: usize, cap: usize) -> usize {
        if pos < super::dev::CTX || !matches!(cap, 2048 | 4096) { return cap; }
        let band = pos / 32768;
        if self.band != Some(band) {
            *self = Self { band: Some(band), ..Self::default() };
        }
        // Full, half, half, full brackets the smaller probes to limit drift.
        match self.samples {
            1 | 2 => cap / 2,
            4 if self.half < self.full * 0.95 => cap / 2,
            _ => cap,
        }
    }

    fn record(&mut self, rows: usize, cap: usize, seconds: f64) {
        if self.band.is_none() || self.samples >= 4 { return; }
        let expected = if matches!(self.samples, 1 | 2) { cap / 2 } else { cap };
        if rows != expected { return; }
        if rows == cap { self.full += seconds / rows as f64; }
        else { self.half += seconds / rows as f64; }
        self.samples += 1;
        if self.samples == 4 {
            crate::detail!("nemochonk prefill band {}: {} rows {:.1} tok/s, {} rows {:.1} tok/s",
                self.band.unwrap(), cap, 2.0 / self.full, cap / 2, 2.0 / self.half);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefill_pace_reprobes_and_respects_cap() {
        let mut p = PrefillPace::default();
        for (rows, seconds) in [(2048, 2.0), (1024, 0.8), (1024, 0.8), (2048, 2.0)] {
            assert_eq!(p.next(150_000, 2048), rows);
            p.record(rows, 2048, seconds);
        }
        assert_eq!(p.next(156_144, 2048), 1024);
        assert_eq!(p.next(164_000, 2048), 2048);
        assert_eq!(p.next(164_000, 512), 512);
    }

    #[test]
    fn recurrent_prompt_groups_match_single_rows() {
        let (h, d, dv, nt) = (2, 128, 64, 37);
        let make = |n, f: f32| (0..n).map(|i| (i as f32 * f).sin() * 0.05).collect::<Vec<_>>();
        let mut a = make(h * d * dv, 0.012);
        let mut b = a.clone();
        let mixed = make(nt * h * (d + HOUSEHOLDER * (d + dv)), 0.01);
        let q = make(nt * h * d, 0.029);
        let k = make(nt * HOUSEHOLDER * h * d, 0.047);
        let decay = vec![0.95; nt * h];
        let beta = make(nt * HOUSEHOLDER * h, 0.031);
        let scale = 1.0 / (d as f32).sqrt();
        let want = scan_rows::<1>(&mut a, &mixed, &q, &k, &decay, &beta, h, d, dv, scale);
        let got = scan_rows::<32>(&mut b, &mixed, &q, &k, &decay, &beta, h, d, dv, scale);
        assert_eq!(got, want);
        assert_eq!(a, b);
    }

    #[test]
    fn router_matches_full_sort_at_ties() {
        let p: Vec<_> = (0..256).map(|i| (i * 13 % 16) as f32 / 16.0).collect();
        let b: Vec<_> = (0..256).map(|i| (i % 3) as f32 / 8.0).collect();
        let mut ids: Vec<usize> = (0..256).collect();
        ids.sort_by(|&i, &j| (p[j] + b[j]).total_cmp(&(p[i] + b[i])));
        for n in [0, 1, 8, 24, 255, 256] {
            assert_eq!(top_experts(&p, &b, n), ids[..n]);
        }
    }

    #[test]
    fn f16_runs_as_a_plain_matrix_only() {
        use crate::quant::GgmlType::*;
        assert!(gpu_ok(F16, "vulkan", false) && gpu_ok(F16, "cuda", false));
        assert!(!gpu_ok(F16, "vulkan", true) && !gpu_ok(F16, "cuda", true), "F16 experts have no kernels");
        assert!(gpu_ok(MXFP4, "vulkan", true) && gpu_ok(MXFP4, "hip", true) && gpu_ok(MXFP4, "cuda", true));
        assert!(gpu_ok(BF16, "vulkan", true) && gpu_ok(Q4K, "cuda", true));
    }

    #[test]
    fn relu_clamp_squares_the_clamped_value() {
        assert_eq!(relu_sqr(-3.0), 0.0);
        assert!((relu_sqr(2.0) - (16.0f32 * (2.0f32 / 16.0).tanh()).powi(2)).abs() < 1e-6);
        assert!(relu_sqr(1000.0) < 256.0 + 1e-3);
    }

    #[test]
    fn l2_norm_matches_llama_cpp() {
        let mut x = [3.0, 4.0];
        l2_norm(&mut x, 0.0);
        assert!((x[0] - 0.6).abs() < 1e-6 && (x[1] - 0.8).abs() < 1e-6);
    }

    #[test]
    fn softplus_is_stable() {
        assert!((softplus(0.0) - std::f32::consts::LN_2).abs() < 1e-6);
        assert_eq!(softplus(50.0), 50.0);
        assert!(softplus(-50.0) > 0.0);
    }

    #[test]
    fn dense_upload_need_accounts_for_f16_and_retained_fp8_repack() {
        use crate::quant::GgmlType::{BF16, F16, MXFP4};
        assert_eq!(dense_upload_need(F16, 1000, false), 4000,
            "F16 conversion peaks at 2x host temp Vec plus 2x device copy = 4x source bytes");
        assert_eq!(dense_upload_need(BF16, 10_000, false), 10_000, "BF16 without repack uploads as-is");
        assert_eq!(dense_upload_need(MXFP4, 10_000, false), 10_000);
        // Eligible BF16: retained repack heap (33/64 of source) plus the same bytes on device.
        let repack = 64_000usize / 64 * 33;
        assert_eq!(dense_upload_need(BF16, 64_000, true), (repack * 2).max(64_000));
        assert_eq!(dense_upload_need(BF16, 1_000_000, true), (1_000_000usize / 64 * 33) * 2);
    }

    #[test]
    fn host_attention_gpu_sparse_requires_admitted_device_sparse_path() {
        let ready = host_attention_gpu_sparse_ready;
        // Signature: (reserved, ndev_present, device_sparse, cuda, sel_on, fast, force_host, dumping, shape_ok, disabled)
        // Vulkan long sparse device path admitted with a matching host-sparse allowance.
        assert!(ready(true, true, true, false, true, true, false, false, true, false));
        // Vulkan dense fallback (no sparse_work) or build_ndev returning None: must use CPU.
        assert!(!ready(true, true, false, false, true, true, false, false, true, false));
        assert!(!ready(true, false, false, false, true, true, false, false, true, false));
        // CUDA has no ndev and keeps its host nemo_sparse path when the CUDA allowance was reserved.
        assert!(ready(true, false, false, true, true, true, false, false, true, false));
        assert!(!ready(false, true, true, true, true, true, false, false, true, false),
            "CUDA host sparse requires the reserved allowance");
        assert!(!ready(false, false, false, true, true, true, false, false, true, false));
        // force_host disables both reference-host and Vulkan device-sparse cases.
        assert!(!ready(true, true, true, false, true, true, true, false, true, false), "reference host run");
        assert!(!ready(true, false, false, true, true, true, true, false, true, false), "reference host run on CUDA");
        // Every other gate still disables the GPU sparse branch.
        assert!(!ready(true, true, true, false, false, true, false, false, true, false), "indexer off");
        assert!(!ready(true, true, true, false, true, false, false, false, true, false), "fast off");
        assert!(!ready(true, true, true, false, true, true, false, true, true, false), "dumping");
        assert!(!ready(true, true, true, false, true, true, false, false, false, false), "shape mismatch");
        assert!(!ready(true, true, true, false, true, true, false, false, true, true), "NOGPUATT");
    }

    #[test]
    fn mapped_span_len_accounts_alignment_and_file_padding() {
        let align = 16 * 1024;
        let raw = 1_000_000usize;
        let file_len = 64 * 1024 * 1024u64;
        // A span at a 16 KiB aligned offset still gets one guard region before and after.
        let n = mapped_span_len(file_len, 16 * 1024, raw, align).unwrap();
        assert!(n > raw, "mapping includes 2*align padding");
        assert_eq!(n, raw + 3 * align, "in_map=align plus two align guards");
        // File end truncates the tail guard but the tensor range must still fit.
        assert_eq!(mapped_span_len(1_900_000, 1024 * 1024, raw, align), None);
        // Small unaligned span near the start.
        let small = mapped_span_len(1 << 20, 4096, 4096, 4096).unwrap();
        assert!(small >= 8192 && mapped_span_len(1 << 20, 4096, 2 << 20, 4096).is_none());
        // Raw layer bytes understate accounted mapped bytes.
        let mapped_pair = mapped_span_len(file_len, 16 * 1024, raw, align).unwrap()
            + mapped_span_len(file_len, 2 * 1024 * 1024 + 123, raw, align).unwrap();
        assert!(mapped_pair > 2 * raw);
    }

    #[test]
    fn readonly_tensor_map_maps_file_backed_bytes_with_the_same_bounds() {
        use std::io::{Read, Seek, SeekFrom, Write};
        let path = std::env::temp_dir().join(format!("strata-readonly-map-test-{}.bin", std::process::id()));
        let mut f = std::fs::OpenOptions::new().create(true).read(true).write(true).truncate(true).open(&path).unwrap();
        let len = 2 * 1024 * 1024usize;
        let mut data = vec![0u8; len];
        for (i, b) in data.iter_mut().enumerate() { *b = (i % 251) as u8; }
        f.write_all(&data).unwrap();
        f.sync_all().unwrap();
        let mut rf = std::fs::File::open(&path).unwrap();
        let off = 16 * 1024u64;
        let n = 512 * 1024usize;
        let (map, at) = readonly_tensor_map(&rf, off, n, 16 * 1024).expect("read-only mapping");
        assert!(map.len() > n, "mapping includes alignment padding");
        let slice = &map[at..at + n];
        assert_eq!(slice, &data[off as usize..off as usize + n]);
        // Read-only map cannot be mutated through the Rust API (Mmap derefs to &[u8]); bounds
        // failures (span past EOF) return None rather than a truncated mapping.
        assert!(readonly_tensor_map(&rf, (len - n) as u64, n, 16 * 1024).is_some(), "span ending at EOF fits");
        assert!(readonly_tensor_map(&rf, (len - n + 4096) as u64, n, 16 * 1024).is_none(), "span past EOF is rejected");
        rf.seek(SeekFrom::Start(0)).unwrap();
        let mut check = [0u8; 4];
        rf.read_exact(&mut check).unwrap();
        assert_eq!(check, data[..4]);
        drop(map);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn imported_host_cleanup_unregisters_before_unpinning_and_guard_disarms() {
        let a = vec![0u8; 64];
        let b = vec![0u8; 32];
        let ranges = [(a.as_ptr() as usize, a.len()), (b.as_ptr() as usize, b.len())];
        let mut order = Vec::<String>::new();
        cleanup_imported_host_ranges_with(
            &mut order,
            &ranges,
            |order, all| order.push(format!("unregister {}", all.len())),
            |order, data| order.push(format!("unpin {}", data.len())),
        );
        assert_eq!(order.as_slice(), &["unregister 2".to_string(), "unpin 64".to_string(), "unpin 32".to_string()]);
        // Empty ranges do nothing (and are safe without a device).
        let mut untouched = 0usize;
        cleanup_imported_host_ranges_with(&mut untouched, &[],
            |_: &mut usize, _| panic!("must not unregister empty"),
            |_: &mut usize, _| panic!("must not unpin empty"));
        assert_eq!(untouched, 0);
        // Disarming the RAII guard transfers ownership and suppresses Drop cleanup.
        let mut guard = ImportedHostGuard::new();
        guard.push(ranges[0]);
        let moved = guard.disarm();
        assert_eq!(moved, vec![ranges[0]]);
        drop(guard);
    }

    #[test]
    fn import_cap_counts_existing_only_once() {
        assert_eq!(import_total_budget(3000, 1800, Some(7680)), 4800);
        assert_eq!(import_total_budget(3000, 6000, Some(7680)), 7680);
        assert_eq!(import_total_budget(3000, 6000, Some(0)), 0);
        assert_eq!(import_total_budget(3000, 0, None), 3000);
        assert_eq!(import_total_budget(3000, usize::MAX, Some(7680)), 7680);
    }

    #[test]
    fn adaptive_layer_order_prefers_mxfp4_preload_and_smallest_ro_import() {
        use crate::quant::GgmlType::{IQ3S, IQ3XXS, MXFP4};
        let mib = 1usize << 20;
        let sample = [
            (3usize, IQ3S, 1476 * mib),
            (9, MXFP4, 1632 * mib),
            (32, IQ3XXS, 1404 * mib),
            (36, MXFP4, 1632 * mib),
            (37, IQ3XXS, 1404 * mib),
        ];
        let mut ro = sample;
        ro.sort_by_key(|&(il, ty, sz)| ro_import_sort_key(ty, sz, il));
        assert_eq!(ro.iter().map(|x| x.0).collect::<Vec<_>>(), vec![32, 37, 3, 9, 36]);
        let mut pre = sample;
        pre.sort_by_key(|&(il, ty, sz)| preload_sort_key(ty, sz, il));
        assert_eq!(pre.iter().map(|x| x.0).collect::<Vec<_>>(), vec![9, 36, 3, 32, 37]);
    }

    #[test]
    fn spilled_import_budget_subtracts_model_pinned_bytes() {
        let gib = 1usize << 30;
        let mib = 1usize << 20;
        assert_eq!(spilled_import_budget(47 * gib, 0, 10 * gib, None), 37 * gib);
        assert_eq!(spilled_import_budget(47 * gib, 2 * gib, 10 * gib, None), 35 * gib,
            "model-owned pinned/imported bytes reduce the zero-copy budget");
        assert_eq!(spilled_import_budget(47 * gib, 2 * gib, 10 * gib, Some(2000)), 2000 * mib);
        assert_eq!(spilled_import_budget(9 * gib, 2 * gib, 10 * gib, None), 0, "pinned subtraction can exhaust headroom");
    }

    #[test]
    fn importable_expert_pair_checks_file_span_and_shape() {
        use crate::quant::GgmlType::{F32, MXFP4};
        let (us, ds) = (4 * 12, 3 * 16);
        let up_data: Vec<u8> = vec![0; us * 2];
        let down_data: Vec<u8> = vec![0; ds * 2];
        let up = Mat { data: &up_data, ty: F32, rows: 8, cols: 3, cpu: true, gpu: None, scale: 1.0 };
        let down = Mat { data: &down_data, ty: F32, rows: 6, cols: 4, cpu: true, gpu: None, scale: 1.0 };
        assert_eq!(importable_expert_pair(&up, &down, 2, (F32, up_data.len()), (F32, down_data.len())), Some((us, ds)));
        assert_eq!(importable_expert_pair(&up, &down, 2, (F32, up_data.len() + 4), (F32, down_data.len())), None, "file span mismatch");
        assert_eq!(importable_expert_pair(&up, &down, 2, (F32, up_data.len()), (F32, down_data.len() - 4)), None, "file span mismatch");
        assert_eq!(importable_expert_pair(&up, &down, 0, (F32, 0), (F32, 0)), None, "zero experts must not divide");
        assert_eq!(importable_expert_pair(&up, &down, 2, (MXFP4, up_data.len()), (F32, down_data.len())), None, "file type mismatch");
        let scaled = Mat { scale: 2.0, ..up };
        assert_eq!(importable_expert_pair(&scaled, &down, 2, (F32, up_data.len()), (F32, down_data.len())), None, "non-unit scale");
    }
}
