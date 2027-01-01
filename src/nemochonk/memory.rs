//! NemoChonk memory admission: reserve terms, Linux pressure/swap checks and zero-copy caps.
//!
//! The weight budget covers plain and resident expert weights only. Everything allocated outside
//! that budget (target K/V caches, recurrent state and verify snapshots, prefill/attention scratch,
//! draft weights, untouched staging slots and the desktop/OS headroom) is reserved here and checked
//! against live `MemAvailable` plus `/proc/pressure/memory` and swap I/O before zero-copy imports
//! and before large device-path allocations.
use super::{NemoConfig, HOUSEHOLDER};
use crate::memory::MemoryPressure;
use std::fmt;
use std::time::{Duration, Instant};

pub const MIB: usize = 1 << 20;
pub const GIB: usize = 1 << 30;

/// Worst-case verify snapshot width (DFlash block_size is clamped to 2..=16).
pub const MAX_VERIFY_NT: usize = 16;
/// DFlash target tap layers in the reference draft (0,10,19,29,39); reserve a little more.
const TARGET_TAP_LAYERS: usize = 8;
/// DFlash draft model allowance: measured persistent footprint for the Nano draft is ~848 MiB
/// (Q6-repacked GPU weights ~516 MB, 5-layer f16 KV ring ~169 MB, scratch ~62 MB, host selector
/// codebooks ~143 MB) plus a small headroom over the transient Q6 repack buffer.
pub const DRAFT_ALLOWANCE: usize = 1024 * MIB;
/// Right-sized draft allowance when DFlash2 weights are repacked in-memory to Q4_0 SoA
/// (~280 MiB weights + ~180 MiB KV/scratch/head_cache = ~460 MiB actual, leaving >115 MiB slack).
pub const DRAFT_Q4_ALLOWANCE: usize = 576 * MIB;
/// Desktop/OS/allocator/transient headroom kept free beyond reserved model-owned buffers.
pub const SAFETY_HEADROOM: usize = 3 * GIB;
/// Anonymous copy-on-write/page-table headroom and pinned-page-cache reclaim error allowance.
pub const COW_PAGE_HEADROOM: usize = 256 * MIB;
/// Extra headroom floor above the active reserve while preloading optional resident experts.
/// The reserve already carries the desktop/OS safety headroom, so a small floor only absorbs
/// per-layer allocator noise without stranding whole MoE layers on CPU staging.
pub const OPTIONAL_PRELOAD_FLOOR: usize = 256 * MIB;
/// Per-import mapping alignment/padding allowance for all routed expert tensors (16 KiB alignment).
pub const MAPPING_PADDING: usize = 16 * MIB;
/// Shared 64 MiB score tile plus index selection workspace in `build_ndev`.
pub const SPARSE_WORK: usize = 72 * MIB;
/// Host sparse cache floats per key (`2*head_dim + idx_dim` for the target attention shape).
const HOST_SPARSE_FLOATS_PER_ROW: usize = 640;
/// The sparse indexer/key limit in the device path (`build_ndev`).
pub const DEVICE_SPARSE_MAX_CTX: usize = 262_144;
/// CUDA host `nemo_sparse` key limit (`Dev::nemo_sparse` caps CUDA at 32,768 rows; Vulkan 262,144).
pub const CUDA_HOST_SPARSE_MAX_CTX: usize = 32_768;
/// Dense device K/V row count when `build_ndev` does not take the long-context sparse path.
pub const DENSE_KV_ROWS: usize = 2048;
/// Default `STRATA_NEMO_STAGE_MB` host staging slot size (two slots are reserved).
pub const DEFAULT_STAGE_MB: usize = 192;
/// Default prefill chunk when `STRATA_NEMO_CHUNK` is unset (matches the forward default).
pub const DEFAULT_CHUNK: usize = 1024;
/// Extra headroom required while recovering from a refused admission (hysteresis).
pub const RECOVERY_HEADROOM: usize = 256 * MIB;
/// Default bounded wait for preload admission to recover from a transient pressure sample.
pub const PRELOAD_RETRY_MS: u64 = 100;
/// Dense/plain weight upload is required to open the model (there is no staging fallback), and
/// unified GPU BO allocation can transiently raise PSI above the optional-preload threshold while
/// MemAvailable is still plentiful. Wait for the PSI average to decay before failing the load.
pub const DENSE_RETRY_MS: u64 = 20_000;
/// Poll interval used by bounded admission recovery waits.
pub const RECOVERY_POLL_MS: u64 = 25;
/// Per-transfer staging allowance for a device upload (Vulkan staging ring is 64 MiB).
pub const UPLOAD_STAGING: usize = 64 * MIB;
/// Minimum host K/V capacity rows and geometric growth floor (growth doubles from here, capped
/// at the configured row limit so capacity never exceeds the accounted cache).
pub const HOST_KV_GROW_ROWS: usize = 4096;

/// One measured or computed reserve term in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReserveBreakdown {
    pub device_kv: usize,
    pub host_kv: usize,
    /// Peak transient copy while one host K/V vector reallocates at full context.
    pub host_kv_growth: usize,
    pub gdn_state: usize,
    pub verify_snap: usize,
    pub sparse_work: usize,
    /// Worst-case `NemoSparse` host caches across attention layers in the long sparse window.
    pub host_sparse: usize,
    pub prefill_scratch: usize,
    pub prefill_buffers: usize,
    pub device_scratch: usize,
    pub logits_head: usize,
    pub staging: usize,
    pub draft: usize,
    pub mapping_padding: usize,
    pub cow_pages: usize,
    pub safety_headroom: usize,
    pub total: usize,
    /// Device (VRAM) portion of `total`: the terms that end up allocated on the GPU and must be
    /// left free in a non-unified discrete budget. `host_sparse` is a device allocation (the
    /// per-layer `NemoSparse` caches use `be.alloc(4*capacity*640)`) used by host-attention
    /// orchestration rather than host RAM, so it is included here. Host-only terms (`host_kv`,
    /// `host_kv_growth`, host GDN state, copy-on-write/page-table headroom, mapping padding and
    /// the desktop safety headroom) are excluded; `draft`, `staging` and `prefill_buffers` are
    /// kept conservatively because their device-side allocations are also sized from those terms.
    pub device_only: usize,
}

impl ReserveBreakdown {
    pub fn total(&self) -> usize { self.total }
    pub fn device_total(&self) -> usize { self.device_only }
    /// Drop the host-fallback K/V reserve (and its reallocation transient) once the device path
    /// is admitted and runtime guards prohibit a host fallback. Host K/V is excluded from
    /// `device_only`, so only `host_kv`, `host_kv_growth` and `total` change.
    pub fn release_host_kv(&mut self) {
        let released = self.host_kv.saturating_add(self.host_kv_growth);
        self.host_kv = 0;
        self.host_kv_growth = 0;
        self.total = self.total.saturating_sub(released);
    }
}

/// Backend whose host-attention GPU sparse (`nemo_sparse`) branch can actually allocate: only
/// Vulkan and CUDA implement it (HIP/unknown backends return `None` from `Dev::nemo_sparse`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HostSparseBackend {
    #[default]
    None,
    Vulkan,
    Cuda,
}

/// Tunables that are explicit checks rather than model shape.
#[derive(Clone, Debug)]
pub struct ReserveOptions {
    pub chunk: usize,
    pub stage_mb: usize,
    pub max_verify_nt: usize,
    pub draft_bytes: usize,
    pub safety_headroom: usize,
    pub cow_page_headroom: usize,
    pub mapping_padding: usize,
    /// Backend whose host GPU sparse branch is reachable under the current environment. Only
    /// Vulkan and CUDA can allocate (`nemo_sparse` returns `None` for HIP/unknown backends), the
    /// GPU path must be enabled (`STRATA_DS_GPU != "0"`), and the host sparse gate requires
    /// `STRATA_NEMO_FAST=1` (`fast()`). Vulkan's long-device-path allocation is defensively
    /// charged for every chunk in the long sparse window because device attention can be
    /// disabled or bypassed; CUDA charges its 32,768-row cap (`CUDA_HOST_SPARSE_MAX_CTX`).
    pub host_sparse_backend: HostSparseBackend,
    /// Vulkan uses the f16 target K/V/index cache layout on the long sparse device path
    /// (`nemo_f16_kv` is true and `STRATA_NEMO_F16_KV != "0"`), halving `device_kv` from the
    /// f32 worst case. Dense-fallback/no-long plans remain f32 and `planned_device_path`
    /// recomputes the exact path allocation.
    pub f16_device_kv: bool,
}

impl Default for ReserveOptions {
    fn default() -> Self {
        Self {
            chunk: DEFAULT_CHUNK,
            stage_mb: DEFAULT_STAGE_MB,
            max_verify_nt: MAX_VERIFY_NT,
            draft_bytes: DRAFT_ALLOWANCE,
            safety_headroom: SAFETY_HEADROOM,
            cow_page_headroom: COW_PAGE_HEADROOM,
            mapping_padding: MAPPING_PADDING,
            host_sparse_backend: HostSparseBackend::None,
            f16_device_kv: false,
        }
    }
}

impl ReserveOptions {
    pub fn from_env(chunk: usize) -> Self {
        let cuda_present = !crate::cuda::device_uuids().is_empty();
        Self::from_env_with(chunk, |k| std::env::var(k).ok(), cuda_present)
    }

    /// Environment-driven options with an injectable variable source and CUDA-availability probe,
    /// so reachability cases (`STRATA_DS_BACKEND`, `STRATA_DS_GPU`, `STRATA_NEMO_FAST`) are unit
    /// testable without mutating process-global environment state.
    pub fn from_env_with(chunk: usize, var: impl Fn(&str) -> Option<String>, cuda_present: bool) -> Self {
        let stage_mb = var("STRATA_NEMO_STAGE_MB").and_then(|v| v.parse().ok()).unwrap_or(DEFAULT_STAGE_MB);
        let safety_headroom = var("STRATA_NEMO_SAFETY_HEADROOM_MB")
            .and_then(|v| v.parse::<usize>().ok())
            .map_or(SAFETY_HEADROOM, |mb| mb.clamp(512, 16_384).saturating_mul(MIB));
        let host_sparse_backend = host_sparse_backend_with(&var, cuda_present);
        let f16_device_kv = host_sparse_backend == HostSparseBackend::Vulkan
            && var("STRATA_NEMO_F16_KV").as_deref() != Some("0");
        Self { chunk: chunk.max(1), stage_mb, safety_headroom, host_sparse_backend, f16_device_kv, ..Self::default() }
    }

    /// Runtime options for a real NemoChonk run. Unused allocations are not charged:
    /// - without a DFlash draft (`draft == false`), neither the draft allowance nor the verify
    ///   snapshot buffers (only created by `init_verify_snap` for speculative verification) are
    ///   reserved;
    /// - with a draft, verify snapshots are sized for the actual configured block width
    ///   (`STRATA_DFLASH_BLOCK`, default 4; `STRATA_DFLASH_COPY_MIN` forces at least 4) instead of
    ///   the worst-case 16-row allocation;
    /// - Vulkan's defensive host-sparse cache is charged only when that diagnostic host path is
    ///   explicitly reserved (`STRATA_NEMO_HOST_SPARSE=1`); normal long-context attention stays
    ///   on the admitted device sparse path and host attention falls back to CPU without
    ///   allocating unaccounted `NemoSparse` caches (the runtime gate uses the same option).
    pub fn from_env_runtime(chunk: usize, draft: bool) -> Self {
        let cuda_present = !crate::cuda::device_uuids().is_empty();
        Self::from_env_runtime_with(chunk, draft, |k| std::env::var(k).ok(), cuda_present)
    }

    /// `from_env_runtime` for an MTP head run: the pair snapshot needs two verify rows reserved, but the
    /// separate DFlash draft-model allowance does not apply.
    pub fn from_env_runtime_mtp(chunk: usize, draft: bool, mtp: bool) -> Self {
        let mut opts = Self::from_env_runtime(chunk, draft);
        if mtp && !draft {
            opts.max_verify_nt = 2;
            opts.draft_bytes = 0;
        }
        opts
    }

    /// `from_env_runtime_mtp` plus an optional context suffix/ngram verify width (`ngram_nt` includes the anchor
    /// row, so a 15-token suffix draft reserves 16 rows). The widest requested verifier wins.
    pub fn from_env_runtime_mtp_spec(chunk: usize, draft: bool, mtp: bool, ngram_nt: usize) -> Self {
        let mut opts = Self::from_env_runtime_mtp(chunk, draft, mtp);
        let want = ngram_nt.min(MAX_VERIFY_NT);
        if want > opts.max_verify_nt {
            opts.max_verify_nt = want;
        }
        opts
    }

    pub fn from_env_runtime_with(
        chunk: usize,
        draft: bool,
        var: impl Fn(&str) -> Option<String>,
        cuda_present: bool,
    ) -> Self {
        let mut opts = Self::from_env_with(chunk, &var, cuda_present);
        if opts.host_sparse_backend == HostSparseBackend::Vulkan
            && var("STRATA_NEMO_HOST_SPARSE").as_deref() != Some("1")
        {
            opts.host_sparse_backend = HostSparseBackend::None;
        }
        if draft {
            let q4 = var("STRATA_DFLASH_Q4").as_deref() == Some("1")
                && var("STRATA_DFLASH_Q5").is_none()
                && var("STRATA_DFLASH_Q6").is_none();
            opts.draft_bytes = if q4 { DRAFT_Q4_ALLOWANCE } else { DRAFT_ALLOWANCE };
            let blk = var("STRATA_DFLASH_BLOCK")
                .and_then(|v| v.parse::<usize>().ok()).unwrap_or(4).clamp(2, 16);
            let copy_min = var("STRATA_DFLASH_COPY_MIN").and_then(|v| v.parse::<usize>().ok());
            let lookup_nt = if var("STRATA_DFLASH_LOOKUP").as_deref() == Some("1") {
                var("STRATA_DFLASH_LOOKUP_MAX")
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(15)
                    .clamp(1, MAX_VERIFY_NT.saturating_sub(1))
                    .saturating_add(1)
            } else {
                0
            };
            opts.max_verify_nt = if var("STRATA_NEMO_VERIFY_REPLAY").is_some() { 16 }
                else { blk.max(if copy_min.is_some() { 4 } else { 0 }).max(lookup_nt) };
        } else {
            opts.draft_bytes = 0;
            opts.max_verify_nt = 0;
        }
        opts
    }
}

/// Reachability preconditions matching `Dev::nemo_sparse` and the host-attention GPU sparse gate:
/// GPU path enabled (`STRATA_DS_GPU != "0"`), fast host sparse gate (`STRATA_NEMO_FAST=1`), and a
/// Vulkan/CUDA backend (explicit `STRATA_DS_BACKEND`, or CUDA probe when unset as
/// `backend::open(None)` tries CUDA first). HIP/unknown explicit backends return `None` because
/// `nemo_sparse` has no HIP path.
fn host_sparse_backend_with(var: &impl Fn(&str) -> Option<String>, cuda_present: bool) -> HostSparseBackend {
    if var("STRATA_DS_GPU").as_deref() == Some("0") { return HostSparseBackend::None; }
    if var("STRATA_NEMO_FAST").as_deref() != Some("1") { return HostSparseBackend::None; }
    match var("STRATA_DS_BACKEND").as_deref() {
        Some("cuda") => HostSparseBackend::Cuda,
        Some("vulkan") => HostSparseBackend::Vulkan,
        Some(_) => HostSparseBackend::None,
        None => if cuda_present { HostSparseBackend::Cuda } else { HostSparseBackend::Vulkan },
    }
}

/// Number of K/V/index cache rows `build_ndev` allocates for a configured context. Long contexts
/// in the sparse device window (`2048 < n_ctx <= 262144`) allocate `n_ctx` rows; everything else
/// (including the trained 1M context when `--ctx` is omitted) takes the dense 2048-row path.
pub fn device_kv_rows(cfg: &NemoConfig) -> usize {
    if cfg.n_ctx > DENSE_KV_ROWS && cfg.n_ctx <= DEVICE_SPARSE_MAX_CTX { cfg.n_ctx } else { DENSE_KV_ROWS }
}

/// Row limit for the host K/V/index cache: the configured context capped at the supported
/// sparse/indexer limit (`DEVICE_SPARSE_MAX_CTX`, 262,144 rows). Host cache capacity above that
/// is unsupported and rejected at the append/allocation boundary rather than silently growing
/// past the accounted `host_kv` reserve. The trained 1,048,576 context reported when `--ctx` is
/// omitted therefore keeps the bounded 262,144-row host cache and its 5 GiB reserve instead of
/// charging unused 1M capacity.
pub fn host_kv_rows(cfg: &NemoConfig) -> usize {
    cfg.n_ctx.min(DEVICE_SPARSE_MAX_CTX)
}

/// Whether appending `nt` rows at position `p0` stays within the accounted host K/V cache.
pub fn host_kv_append_fits(cfg: &NemoConfig, p0: usize, nt: usize) -> bool {
    p0.checked_add(nt).is_some_and(|rows| rows <= host_kv_rows(cfg))
}

/// Capacity in rows for a host K/V vector that must hold `rows`: geometric growth starting at
/// `HOST_KV_GROW_ROWS`, capped at `max_rows` so capacity never exceeds the accounted cache and
/// long contexts avoid O(n^2) copying from tiny growth increments. The old-capacity copy during
/// reallocation is covered by `host_kv_growth_bytes` in the reserve.
pub fn host_kv_capacity_rows(rows: usize, max_rows: usize) -> usize {
    if rows >= max_rows { return max_rows; }
    rows.saturating_mul(2).max(HOST_KV_GROW_ROWS).min(max_rows).max(rows)
}

/// Reserve capacity for `rows * width` f32 values in `v`, bounded by `max_rows * width`, using
/// `try_reserve_exact` to the geometric target capped at the limit. Returns without reallocating
/// while existing capacity covers the request. Fails when `rows > max_rows` or allocation fails.
pub fn reserve_host_kv_rows(v: &mut Vec<f32>, rows: usize, width: usize, max_rows: usize) -> Result<(), String> {
    if rows > max_rows { return Err(format!("host K/V rows {rows} exceed limit {max_rows}")); }
    let needed = rows.checked_mul(width).ok_or_else(|| "host K/V size overflow".to_string())?;
    if v.capacity() >= needed { return Ok(()); }
    let target_rows = host_kv_capacity_rows(rows, max_rows);
    let target = target_rows.checked_mul(width).ok_or_else(|| "host K/V capacity overflow".to_string())?;
    let extra = target.saturating_sub(v.len());
    v.try_reserve_exact(extra).map_err(|e| format!("host K/V reserve failed: {e}"))
}

fn attn_layers(cfg: &NemoConfig) -> usize { cfg.n_head_kv.iter().filter(|&&h| h > 0).count() }
fn rec_layers(cfg: &NemoConfig) -> usize { cfg.n_head_kv.iter().filter(|&&h| h == 0).count() }

/// Bytes of the target K/V/index cache for `rows` at `elem` bytes per component (4 = f32,
/// 2 = f16). F16 applies only to the long device sparse cache (`build_ndev`); dense fallback and
/// the host fallback cache are always f32.
fn kv_cache_bytes_elem(cfg: &NemoConfig, rows: usize, elem: usize) -> usize {
    let width = 2usize.saturating_mul(cfg.head_dim).saturating_add(cfg.idx_dim);
    attn_layers(cfg).saturating_mul(rows).saturating_mul(width).saturating_mul(elem)
}

/// Bytes of the target K/V/index device cache for `rows` in the worst-case f32 format.
fn kv_cache_bytes(cfg: &NemoConfig, rows: usize) -> usize { kv_cache_bytes_elem(cfg, rows, 4) }

/// Peak transient old-copy bytes during one host K/V vector reallocation at full context. Only
/// one layer's vector reallocates at a time, and K/V rows are `head_dim` wide (`idx_dim` <= it
/// for the target shape).
fn host_kv_growth_bytes(cfg: &NemoConfig, host_rows: usize) -> usize {
    host_rows.saturating_mul(cfg.head_dim.max(cfg.idx_dim)).saturating_mul(4)
}

/// Worst-case host sparse (`Dev::nemo_sparse`) caches across every attention layer for a
/// long-context configuration inside the supported sparse window. Each cache is allocated on
/// the device at `4*capacity*640` bytes (per attention layer) at `(n + 128)` rounded up to a
/// 2048/16384-row capacity and capped at the backend limit (`DEVICE_SPARSE_MAX_CTX` 262,144 for
/// Vulkan, `CUDA_HOST_SPARSE_MAX_CTX` 32,768 for CUDA).
///
/// Reachability conditions (aligned with `Dev::nemo_sparse` and `host_attention_gpu_sparse_ready`):
/// - short contexts (`n_ctx <= DENSE_KV_ROWS=2048` or `host_kv_rows <= idx_top_k`) never charge
///   host sparse (the indexer never selects keys);
/// - only backends for which `opts.host_sparse_backend` says the branch is reachable charge it:
///   `nemo_sparse` returns `None` for HIP/unknown backends, and the gate requires GPU path
///   enabled (`STRATA_DS_GPU != "0"`) and `STRATA_NEMO_FAST=1` (see `ReserveOptions`);
/// - CUDA (`HostSparseBackend::Cuda`) charges its capped 32,768-row allowance for any context
///   above `idx_top_k` (no `ndev` is built, so host attention can run CUDA `nemo_sparse` up to
///   32,768 keys, and the CUDA branch has no configured-`n_ctx` upper gate — including the
///   trained 1M omitted-`--ctx` case);
/// - Vulkan (`HostSparseBackend::Vulkan`) charges the worst-case 262,144-row allowance for every
///   chunk in the long window (`2048 < n_ctx <= 262,144`) as a defensive reserve. `nemo_sparse`
///   rejects `nt > 1024` before allocating, so full prompt chunks > 1024 do not allocate; tail
///   chunks <= 1024 normally run device attention, but host `attention()` can still reach its
///   GPU sparse branch when device attention is bypassed (for example a host prefill path after
///   `build_ndev` admitted the long path), and requiring an admitted `ndev.sparse_work` at
///   runtime does not allow shrinking the pre-allocation reserve by chunk. Past the Vulkan
///   sparse window (`n_ctx > 262,144`) Vulkan charges 0 (dense device attention or CPU fallback).
fn host_sparse_bytes(cfg: &NemoConfig, opts: &ReserveOptions) -> usize {
    let rows = host_kv_rows(cfg);
    if cfg.n_ctx <= DENSE_KV_ROWS || rows <= cfg.idx_top_k {
        return 0;
    }
    let limit = match opts.host_sparse_backend {
        HostSparseBackend::None => return 0,
        HostSparseBackend::Vulkan => {
            if cfg.n_ctx > DEVICE_SPARSE_MAX_CTX { return 0; }
            DEVICE_SPARSE_MAX_CTX
        }
        HostSparseBackend::Cuda => CUDA_HOST_SPARSE_MAX_CTX,
    };
    let n = rows.saturating_add(128);
    let cap = if n > 32_768 { n.next_multiple_of(16_384) } else { n.next_multiple_of(2_048) }.min(limit);
    attn_layers(cfg).saturating_mul(cap).saturating_mul(HOST_SPARSE_FLOATS_PER_ROW).saturating_mul(4)
}

/// Reserve breakdown for a NemoChonk model. `total` is the headroom that must remain available
/// beyond the weight budget and pinned host mappings before admission.
pub fn reserve_breakdown(cfg: &NemoConfig, opts: &ReserveOptions) -> ReserveBreakdown {
    let device_rows = device_kv_rows(cfg);
    let host_rows = host_kv_rows(cfg);
    let long_window = cfg.n_ctx > DENSE_KV_ROWS && cfg.n_ctx <= DEVICE_SPARSE_MAX_CTX;
    let device_kv = if long_window && opts.f16_device_kv {
        kv_cache_bytes_elem(cfg, device_rows, 2)
    } else {
        kv_cache_bytes(cfg, device_rows)
    };
    let host_kv = kv_cache_bytes(cfg, host_rows);
    let host_kv_growth = host_kv_growth_bytes(cfg, host_rows);

    let h = cfg.n_group;
    let dk = cfg.d_state;
    let dv = cfg.d_value;
    let r = HOUSEHOLDER;
    let ch = h.saturating_mul(dk.saturating_add(r.saturating_mul(dk.saturating_add(dv))));
    let state_len = h.saturating_mul(dv).saturating_mul(dk);
    let rec = rec_layers(cfg);
    let conv_w = cfg.d_conv.saturating_mul(ch);
    let work_len = cfg.n_embd.saturating_add(2usize.saturating_mul(ch)).saturating_add(h).saturating_add(r.saturating_mul(h))
        .saturating_add(2usize.saturating_mul(h).saturating_mul(dv)).saturating_add(cfg.n_embd);
    // Host `rec` plus device `NemoGdp` buffers for every recurrent layer.
    let per_rec_host = (cfg.d_conv.saturating_sub(1).saturating_mul(ch).saturating_add(state_len)).saturating_mul(4);
    let per_rec_dev = conv_w.saturating_add(h.saturating_mul(dk)).saturating_add(h).saturating_add(h.saturating_mul(dv))
        .saturating_add(cfg.d_conv.saturating_sub(1).saturating_mul(ch)).saturating_add(state_len).saturating_add(work_len)
        .saturating_mul(4);
    let gdn_host = rec.saturating_mul(per_rec_host);
    let gdn_device = rec.saturating_mul(per_rec_dev);
    let gdn_state = gdn_host.saturating_add(gdn_device);

    let verify_snap = if opts.max_verify_nt == 0 { 0 }
        else { reserve_verify_snap(cfg, opts.max_verify_nt, TARGET_TAP_LAYERS, ch, state_len, rec) };

    // The device sparse workspace (~72 MiB) is allocated only by `build_ndev`'s long sparse
    // path (`2048 < n_ctx <= 262,144`); past the sparse window the device path is dense and no
    // device sparse workspace is admitted, so the term is zero.
    let sparse_work = if cfg.n_ctx > DENSE_KV_ROWS && cfg.n_ctx <= DEVICE_SPARSE_MAX_CTX { SPARSE_WORK } else { 0 };
    let host_sparse = host_sparse_bytes(cfg, opts);

    let chunk = opts.chunk.max(1);
    let gdn_words = 2usize.saturating_mul(ch).saturating_add(h).saturating_add(r.saturating_mul(h))
        .saturating_add(2usize.saturating_mul(h).saturating_mul(dv));
    let attn_words = 2usize.saturating_mul(cfg.n_head).saturating_mul(cfg.head_dim)
        .saturating_add(2usize.saturating_mul(cfg.head_dim)).saturating_add(cfg.idx_dim).saturating_add(cfg.n_embd)
        .saturating_add(512).saturating_add(4);
    // Shared-expert/routed width (`n_ff_exp`) is multiplied by `n_used` in MoE stage-1 scratch;
    // dense FFN width (`n_ff`) only contributes its own single activation block. Do not use one
    // max width for both: the target dense layers are 12288 wide while routed experts are 4096.
    let routed_ff = cfg.n_ff_exp.iter().copied().max().unwrap_or(0);
    let dense_ff = cfg.n_ff.iter().copied().max().unwrap_or(0);
    let k = cfg.n_used;
    // The scheduler allocates `24 + (np + np/2 + np/3) * 8` words with `np = nt * k`; per token
    // that is at most `8 * (k + k/2 + k/3) < 16 * k`, and `24` is charged per token so the total
    // remains an upper bound for every `nt >= 1`. `inv_words` is `np` normally and at most `np + 3`
    // with the optional expert alignment padding, covered by the extra 3 beyond the three `np` slots.
    let sched_words_per_tok = k.saturating_mul(16).saturating_add(24);
    let moe_words = cfg.n_expert.saturating_add(cfg.latent).saturating_add(routed_ff).saturating_add(cfg.n_embd)
        .saturating_add(k.saturating_mul(3).saturating_add(3)).saturating_add(cfg.latent).saturating_add(k.saturating_mul(routed_ff))
        .saturating_add(k.saturating_mul(cfg.latent)).saturating_add(sched_words_per_tok);
    let scratch_words = gdn_words.max(attn_words).max(moe_words).max(dense_ff);
    let prefill_scratch = 4usize.saturating_mul(chunk).saturating_mul(scratch_words);
    // Per-chunk device streams (`xs`, `curs`, `routed`, `upd`) and conservative host staging vectors.
    let prefill_buffers = 24usize.saturating_mul(chunk).saturating_mul(cfg.n_embd)
        .saturating_add(16usize.saturating_mul(chunk).saturating_mul(cfg.n_embd));
    // `open` allocates x, y (4 * SCRATCH floats each), the 16 MiB staging scratch and the
    // backend transfer staging ring (64 MiB Vulkan) before the budget.
    let device_scratch = 2usize.saturating_mul(4 * crate::deepseek::mat::dev::SCRATCH)
        .saturating_add(crate::deepseek::mat::dev::STAGE)
        .saturating_add(UPLOAD_STAGING);
    let logits_head = 4usize.saturating_mul(cfg.n_vocab).saturating_add(4usize.saturating_mul(cfg.n_embd));
    let staging = 2usize.saturating_mul(opts.stage_mb).saturating_mul(MIB);

    let terms = [
        device_kv, host_kv, host_kv_growth, gdn_state, verify_snap, sparse_work, host_sparse, prefill_scratch, prefill_buffers,
        device_scratch, logits_head, staging, opts.draft_bytes, opts.mapping_padding,
        opts.cow_page_headroom, opts.safety_headroom,
    ];
    let total = terms.into_iter().fold(0usize, usize::saturating_add);
    // Discrete VRAM budget split: only terms allocated on the GPU count against free VRAM.
    // `prefill_buffers` and `staging` are included conservatively (they mix device and host
    // staging); `host_sparse` is a device allocation (`NemoSparse` caches are `be.alloc`ed)
    // used by host-attention orchestration, not host RAM, so it is included too. Host K/V/growth,
    // host GDN state, page-table/copy-on-write and desktop safety headroom are host RAM only,
    // and `mapping_padding` describes host page mappings rather than a VRAM allocation.
    let device_terms = [
        device_kv, gdn_device, verify_snap, sparse_work, host_sparse, prefill_scratch, prefill_buffers,
        device_scratch, logits_head, staging, opts.draft_bytes,
    ];
    let device_only = device_terms.into_iter().fold(0usize, usize::saturating_add);
    ReserveBreakdown {
        device_kv, host_kv, host_kv_growth, gdn_state, verify_snap, sparse_work, host_sparse, prefill_scratch, prefill_buffers,
        device_scratch, logits_head, staging, draft: opts.draft_bytes, mapping_padding: opts.mapping_padding,
        cow_pages: opts.cow_page_headroom, safety_headroom: opts.safety_headroom, total, device_only,
    }
}

pub(super) fn reserve_verify_snap(cfg: &NemoConfig, max_nt: usize, n_taps: usize, ch: usize, state_len: usize, rec: usize) -> usize {
    let max_nt = max_nt.max(1);
    let prev_conv = rec.saturating_mul(4 * 3).saturating_mul(ch);
    let snap_qkv = rec.saturating_mul(4usize.saturating_mul(max_nt)).saturating_mul(ch);
    let snap_st = rec.saturating_mul(4usize.saturating_mul(max_nt.saturating_sub(1).max(1))).saturating_mul(state_len);
    let cur = 4usize.saturating_mul(max_nt).saturating_mul(cfg.n_embd);
    let logits = 4usize.saturating_mul(max_nt).saturating_mul(cfg.n_vocab);
    let taps = 4usize.saturating_mul(max_nt).saturating_mul(n_taps).saturating_mul(cfg.n_embd);
    let tap_tmp = 4usize.saturating_mul(max_nt).saturating_mul(cfg.n_embd);
    let ones = 4usize.saturating_mul(cfg.n_embd);
    let xs = 12usize.saturating_mul(max_nt).saturating_mul(cfg.n_embd);
    let small = 3usize.saturating_mul(4usize.saturating_mul(max_nt).saturating_mul(cfg.n_embd));
    let tiles = cfg.n_vocab.div_ceil(16);
    let tile_pairs = 8usize.saturating_mul(max_nt).saturating_mul(tiles);
    let argmax = 8usize.saturating_mul(max_nt);
    [prev_conv, snap_qkv, snap_st, cur, logits, taps, tap_tmp, ones, xs, small, tile_pairs, argmax]
        .into_iter().fold(0usize, usize::saturating_add)
}

/// Device path selected for `build_ndev`: either the configured long sparse cache or a dense
/// fallback. `reserve` is the path-adjusted reserve and `consumed` the reserve terms the
/// allocations for this path cover, so later (verify snapshot) checks start from `reserve - consumed`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DevicePathPlan {
    pub rows: usize,
    pub device_sparse: bool,
    pub reserve: usize,
    pub consumed: usize,
    pub dense_fallback: bool,
}

/// Path-adjusted reserve and consumed terms for a device K/V allocation (`rows`, device sparse
/// workspace). Starts from the configured reserve, replacing its worst-case device K/V term with
/// this path's rows. The long sparse path keeps its reachable sparse allowances (device
/// `sparse_work` plus the chunk/backend-aligned `host_sparse`); a dense-fallback or non-long path
/// drops both `sparse_work` and `host_sparse` because the host GPU sparse gate requires the
/// admitted device sparse workspace and dense/None plans run attention on the CPU. Only the bytes
/// a device path actually allocates are reported as `consumed`: the K/V caches, plus the device
/// sparse workspace for the long sparse path.
fn planned_device_path(cfg: &NemoConfig, breakdown: &ReserveBreakdown, rows: usize, device_sparse: bool, f16_device_kv: bool) -> (usize, usize) {
    let kv = if device_sparse && f16_device_kv { kv_cache_bytes_elem(cfg, rows, 2) } else { kv_cache_bytes(cfg, rows) };
    let mut reserve = breakdown.total.saturating_sub(breakdown.device_kv).saturating_add(kv);
    let consumed = kv.saturating_add(if device_sparse { breakdown.sparse_work } else { 0 });
    if !device_sparse {
        // Dense fallback (and no-long-path plans) cannot reach the host GPU sparse branch on
        // Vulkan/HIP because it requires the admitted device sparse workspace; drop both
        // sparse allowances from the path reserve instead of keeping dead headroom.
        reserve = reserve.saturating_sub(breakdown.sparse_work).saturating_sub(breakdown.host_sparse);
    }
    (reserve, consumed)
}

/// Choose the long sparse device K/V path when admitted, else try the supported dense 2048-row
/// fallback; `None`/Err when even that cannot be safely admitted. Pure decision so the fallback
/// transition is unit-testable without live telemetry.
pub fn plan_device_path(
    cfg: &NemoConfig,
    breakdown: &ReserveBreakdown,
    long_requested: bool,
    f16_device_kv: bool,
    mut admit: impl FnMut(usize) -> Result<(), AdmissionFailure>,
) -> Result<DevicePathPlan, AdmissionFailure> {
    let plan = |rows: usize, sparse: bool, dense_fallback: bool| {
        let (reserve, consumed) = planned_device_path(cfg, breakdown, rows, sparse, f16_device_kv);
        (DevicePathPlan { rows, device_sparse: sparse, reserve, consumed, dense_fallback }, reserve)
    };
    if long_requested {
        let (p, reserve) = plan(cfg.n_ctx, true, false);
        match admit(reserve) {
            Ok(()) => return Ok(p),
            Err(first) => {
                let (fallback, reserve) = plan(DENSE_KV_ROWS, false, true);
                return match admit(reserve) {
                    Ok(()) => Ok(fallback),
                    Err(_) => Err(first),
                };
            }
        }
    }
    let (p, reserve) = plan(DENSE_KV_ROWS, false, false);
    admit(reserve)?;
    Ok(p)
}

/// Default reserve in bytes for the configured model and chunk.
pub fn reserve_bytes(cfg: &NemoConfig, chunk: usize) -> usize {
    reserve_breakdown(cfg, &ReserveOptions::from_env(chunk)).total
}

/// Device-only (VRAM) portion of the reserve for the configured model and chunk, used as the
/// non-unified `capped_budget` reserve so host-only K/V, host GDN state and desktop headroom do
/// not zero or shrink a discrete card's weight budget. Unified budgets still deduct the full
/// reserve (`reserve_bytes`). `host_sparse` is included because the per-layer `NemoSparse` caches
/// are device allocations. Approximations: `prefill_buffers`, `staging` and the 2 GiB draft
/// allowance are counted on the device side; host GDN state, mapping padding, copy-on-write and
/// safety headroom are excluded.
pub fn device_reserve_bytes(cfg: &NemoConfig, chunk: usize) -> usize {
    reserve_breakdown(cfg, &ReserveOptions::from_env(chunk)).device_only
}

/// The target model's metadata shape, used by `deepseek::mat::reserve_for("nemochonk", ...)` when
/// only `--ctx` and the chunk are available before a GGUF is parsed.
pub fn target_config(n_ctx: usize) -> NemoConfig {
    const ATTN: [usize; 8] = [3, 7, 12, 17, 22, 27, 32, 36];
    const MOE: [usize; 28] = [3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37];
    let n_layer = 40;
    let n_head_kv = (0..n_layer).map(|i| usize::from(ATTN.contains(&i))).collect();
    let n_ff_exp = (0..n_layer).map(|i| if MOE.contains(&i) { 4096 } else { 0 }).collect();
    let n_ff = (0..n_layer).map(|i| if i == 0 || i == 1 || i == 38 || i == 39 { 12288 } else { 0 }).collect();
    NemoConfig {
        n_layer, n_ctx, n_embd: 3072, n_vocab: 262_144, n_head: 16, head_dim: 256, n_head_kv, n_ff, n_ff_exp,
        eps: 1e-6, norm_eps: 1e-6, n_expert: 512, n_used: 10, latent: 768, weights_scale: 3.16, weights_norm: true,
        idx_heads: 4, idx_dim: 128, idx_top_k: 2048, n_group: 24, d_state: 128, d_value: 64, d_conv: 4,
        n_stream: 3, decay_min: None,
    }
}

/// Target-shape reserve for callers that only have `--ctx` and the prefill chunk (the
/// `deepseek::mat::reserve_for` string API before the GGUF is parsed).
pub fn reserve_for_ctx(ctx: usize, chunk: usize) -> usize {
    reserve_breakdown(&target_config(ctx), &ReserveOptions::from_env(chunk)).total
}

/// Target-shape device-only reserve, matching `reserve_for_ctx` when only `--ctx` and the chunk
/// are available before GGUF parsing.
pub fn device_reserve_for_ctx(ctx: usize, chunk: usize) -> usize {
    reserve_breakdown(&target_config(ctx), &ReserveOptions::from_env(chunk)).device_only
}

/// Byte budget for zero-copy imports: live available minus the reserve, capped by an explicit MiB
/// control (`STRATA_NEMO_ZERO_COPY_MB`). Returns 0 when there is no room.
pub fn zero_copy_budget(available: usize, reserve: usize, cap_mb: Option<usize>) -> usize {
    let head = available.saturating_sub(reserve);
    match cap_mb {
        Some(mb) => head.min(mb.saturating_mul(MIB)),
        None => head,
    }
}

/// Whether one more imported layer (using its actual aligned/padded mapping length) fits both the
/// running budget and the stated cap.
pub fn mapped_layer_fits(used_mapped: usize, layer_mapped: usize, budget: usize) -> bool {
    used_mapped.checked_add(layer_mapped).is_some_and(|n| n <= budget)
}

/// Conservative admission thresholds. Defaults refuse mapping when Linux reports sustained
/// memory stalls (`some` avg10 > 5.0 or `full` avg10 > 2.0 — ambient desktop activity can leave
/// sub-2 averages, while the true stall/swap path in the supervised full-model attempt reached
/// 5.38), swap churn over 32 MiB per check, or less than 256 MiB of free swap when configured.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PressurePolicy {
    pub explicit_some: bool,
    pub explicit_full: bool,
    pub some_avg10_max: f32,
    pub full_avg10_max: f32,
    pub swap_delta_max: usize,
    pub min_swap_free: usize,
    pub require_psi: bool,
    pub require_swap_io: bool,
}

impl Default for PressurePolicy {
    fn default() -> Self {
        Self { explicit_some: false, explicit_full: false, some_avg10_max: 5.0, full_avg10_max: 2.0, swap_delta_max: 32 * MIB, min_swap_free: 256 * MIB, require_psi: true, require_swap_io: true }
    }
}

impl PressurePolicy {
    fn relax_defaults(&mut self, max: f32) {
        if !self.explicit_some { self.some_avg10_max = self.some_avg10_max.max(max); }
        if !self.explicit_full { self.full_avg10_max = self.full_avg10_max.max(max); }
    }

    /// Stricter thresholds applied for the first clean sample after a refusal, so admission does
    /// not oscillate around a threshold. Normal thresholds return once the sample is admitted.
    pub fn hysteresis(&self) -> Self {
        Self {
            some_avg10_max: self.some_avg10_max * 0.8,
            full_avg10_max: self.full_avg10_max * 0.8,
            swap_delta_max: self.swap_delta_max / 2,
            ..*self
        }
    }

    pub fn from_env() -> Self { Self::from_env_with(|k| std::env::var(k).ok()) }

    pub fn from_env_with(var: impl Fn(&str) -> Option<String>) -> Self {
        let d = Self::default();
        let f = |key: &str, default: f32| var(key).and_then(|v| v.parse::<f32>().ok()).filter(|v| v.is_finite() && *v >= 0.0).unwrap_or(default);
        let mib = |key: &str, default: usize| var(key).and_then(|v| v.parse::<usize>().ok()).map(|v| v.saturating_mul(MIB)).unwrap_or(default);
        let flag = |key: &str, default: bool| match var(key).as_deref() { Some("0") => false, Some(_) => true, None => default };
        Self {
            explicit_some: var("STRATA_NEMO_PRESSURE_SOME_MAX").is_some(),
            explicit_full: var("STRATA_NEMO_PRESSURE_FULL_MAX").is_some(),
            some_avg10_max: f("STRATA_NEMO_PRESSURE_SOME_MAX", d.some_avg10_max),
            full_avg10_max: f("STRATA_NEMO_PRESSURE_FULL_MAX", d.full_avg10_max),
            swap_delta_max: mib("STRATA_NEMO_SWAP_DELTA_MAX_MB", d.swap_delta_max),
            min_swap_free: mib("STRATA_NEMO_MIN_SWAP_FREE_MB", d.min_swap_free),
            require_psi: flag("STRATA_NEMO_REQUIRE_PSI", d.require_psi),
            require_swap_io: flag("STRATA_NEMO_REQUIRE_SWAP_IO", d.require_swap_io),
        }
    }
}

/// Reason an admission check refused to proceed. All variants fail closed.
#[derive(Clone, Debug, PartialEq)]
pub enum AdmissionFailure {
    NoTelemetry,
    NoPressureTelemetry,
    NoSwapTelemetry,
    PressureSome(f32),
    PressureFull(f32),
    SwapChurn(usize),
    SwapFreeLow(usize),
    Headroom { available: usize, pinned: usize, reserve: usize, need: usize },
}

impl fmt::Display for AdmissionFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::NoTelemetry => write!(f, "memory telemetry unavailable"),
            Self::NoPressureTelemetry => write!(f, "memory pressure telemetry unavailable"),
            Self::NoSwapTelemetry => write!(f, "swap activity telemetry unavailable"),
            Self::PressureSome(v) => write!(f, "memory pressure some avg10 {v:.2} above threshold"),
            Self::PressureFull(v) => write!(f, "memory pressure full avg10 {v:.2} above threshold"),
            Self::SwapChurn(v) => write!(f, "swap I/O {:.1} MiB above per-check threshold", v as f64 / MIB as f64),
            Self::SwapFreeLow(v) => write!(f, "swap free {:.1} MiB below floor", v as f64 / MIB as f64),
            Self::Headroom { available, pinned, reserve, need } => write!(
                f, "headroom insufficient: available {} MiB - pinned {} MiB < reserve {} MiB + need {} MiB",
                available / MIB, pinned / MIB, reserve / MIB, need / MIB,
            ),
        }
    }
}

impl std::error::Error for AdmissionFailure {}

/// Linux vmstat reports swap traffic in native base pages (16 KiB on Apple Silicon).
fn swap_page_bytes() -> usize {
    #[cfg(target_os = "linux")]
    {
        static SIZE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *SIZE.get_or_init(|| {
            unsafe extern "C" { fn getpagesize() -> std::ffi::c_int; }
            // SAFETY: getpagesize takes no arguments and returns a positive constant.
            unsafe { getpagesize() as usize }
        })
    }
    #[cfg(not(target_os = "linux"))]
    { 4096 } // No Linux vmstat samples on these hosts.
}

fn swap_bytes((pin, pout): (u64, u64), (prev_in, prev_out): (u64, u64), page_bytes: usize) -> usize {
    let pages = pin.saturating_sub(prev_in).saturating_add(pout.saturating_sub(prev_out));
    usize::try_from(pages).unwrap_or(usize::MAX).saturating_mul(page_bytes)
}

/// Fail-closed admission decision from one telemetry snapshot and the previous swap counters.
/// `pinned_mapped` is subtracted from `MemAvailable` because pinned file pages can still be
/// counted as reclaimable page cache by the kernel.
pub fn admit(
    sample: Option<&MemoryPressure>,
    prev_swap: Option<(u64, u64)>,
    policy: &PressurePolicy,
    pinned_mapped: usize,
    reserve: usize,
    need: usize,
) -> Result<(), AdmissionFailure> {
    let s = sample.ok_or(AdmissionFailure::NoTelemetry)?;
    if policy.require_psi {
        let some = s.psi_some_avg10.ok_or(AdmissionFailure::NoPressureTelemetry)?;
        let full = s.psi_full_avg10.ok_or(AdmissionFailure::NoPressureTelemetry)?;
        if some > policy.some_avg10_max { return Err(AdmissionFailure::PressureSome(some)); }
        if full > policy.full_avg10_max { return Err(AdmissionFailure::PressureFull(full)); }
    } else if let (Some(some), Some(full)) = (s.psi_some_avg10, s.psi_full_avg10) {
        if some > policy.some_avg10_max { return Err(AdmissionFailure::PressureSome(some)); }
        if full > policy.full_avg10_max { return Err(AdmissionFailure::PressureFull(full)); }
    }
    let current = s.swap_in_pages.zip(s.swap_out_pages);
    if policy.require_swap_io && current.is_none() { return Err(AdmissionFailure::NoSwapTelemetry); }
    if let Some((now, prev)) = current.zip(prev_swap) {
        let bytes = swap_bytes(now, prev, swap_page_bytes());
        if bytes > policy.swap_delta_max { return Err(AdmissionFailure::SwapChurn(bytes)); }
    }
    if s.swap_total > 0 && s.swap_free < policy.min_swap_free {
        return Err(AdmissionFailure::SwapFreeLow(s.swap_free));
    }
    let effective = s.available.saturating_sub(pinned_mapped);
    if effective < reserve.saturating_add(need) {
        return Err(AdmissionFailure::Headroom { available: s.available, pinned: pinned_mapped, reserve, need });
    }
    Ok(())
}

/// Stateful live admission gate shared by weight preload, hosted uploads, device K/V/verify
/// allocations and zero-copy imports. It re-reads live telemetry on every check, retains the
/// last accepted swap baseline so churn is measured per check rather than from load start,
/// subtracts bytes already committed or in flight (`pending`) from headroom, and applies mild
/// hysteresis while recovering from a refusal so one transient bad sample does not oscillate
/// admission. The swap baseline is only advanced on an accepted sample or after a genuinely
/// quiet interval (unchanged swap counters for at least `RECOVERY_POLL_MS` after a churn
/// refusal), so sustained churn keeps failing instead of being absorbed by advancing the
/// baseline. Quiet recovery is only allowed when the refusal episode included a SwapChurn
/// refusal: a non-churn refusal (pressure/headroom) followed by quiet counters is still
/// compared against the accepted `last_swap` baseline so it cannot forgive earlier churn.
/// `refused_at`/`refused_swap` are recorded only on the first refusal of an episode or when the
/// refused swap counters change, so frequent sub-window polling with unchanged counters still
/// reaches the quiet window instead of resetting the clock on every refusal. When an episode
/// starts with a non-churn refusal (pressure/headroom) and later refuses the same counters for
/// `SwapChurn`, `refused_at` is refreshed to the first churn refusal so the quiet window starts
/// there instead of allowing recovery just after the earlier non-churn refusal.
pub struct AdmissionTracker {
    policy: PressurePolicy,
    /// Last accepted swap counter baseline used to measure new churn.
    last_swap: Option<(u64, u64)>,
    /// Swap counters of the most recent refused sample, and when that refusal happened
    /// (first refusal of the episode or last counter change).
    refused_swap: Option<(u64, u64)>,
    refused_at: Option<Instant>,
    /// Whether any refusal in the current episode was a SwapChurn refusal; quiet recovery is
    /// only allowed for churn episodes.
    refused_churn: bool,
    last_sample: Option<MemoryPressure>,
    refusals: u32,
    recoveries: u32,
}

impl AdmissionTracker {
    pub fn new(policy: PressurePolicy) -> Self {
        Self { policy, last_swap: None, refused_swap: None, refused_at: None, refused_churn: false, last_sample: None, refusals: 0, recoveries: 0 }
    }

    pub fn from_env() -> Self { Self::new(PressurePolicy::from_env()) }

    pub fn policy(&self) -> PressurePolicy { self.policy }
    pub fn refusals(&self) -> u32 { self.refusals }
    pub fn recoveries(&self) -> u32 { self.recoveries }
    pub fn recovering(&self) -> bool { self.refusals > 0 }
    pub fn last_sample(&self) -> Option<MemoryPressure> { self.last_sample }
    /// Last accepted swap baseline, for seeding a later admission stage (for example spilled
    /// zero-copy import after expert preload) so churn between stages is observed.
    pub fn last_swap_baseline(&self) -> Option<(u64, u64)> { self.last_swap }
    /// Seed an accepted swap baseline if this tracker has none yet (never overwrites a baseline
    /// this tracker already accepted).
    pub fn seed_swap_baseline(&mut self, baseline: Option<(u64, u64)>) {
        if self.last_swap.is_none() { self.last_swap = baseline; }
    }

    /// Clear refusal/hysteresis recovery state (`refusals`, `refused_*`) while retaining the
    /// accepted `last_swap` baseline. Used when an independent alternative decision (dense
    /// fallback after a long sparse-path refusal) starts fresh with normal thresholds/headroom
    /// but must still observe swap churn since the last accepted sample.
    pub fn clear_recovery(&mut self) {
        self.refusals = 0;
        self.refused_swap = None;
        self.refused_at = None;
        self.refused_churn = false;
    }

    /// Evaluate one telemetry snapshot against the retained swap baseline at the current time.
    pub fn observe_sample(
        &mut self,
        sample: Option<&MemoryPressure>,
        pinned: usize,
        pending: usize,
        reserve: usize,
        need: usize,
    ) -> Result<MemoryPressure, AdmissionFailure> {
        self.observe_sample_at(sample, pinned, pending, reserve, need, Instant::now())
    }

    /// Read-only file-backed mapping admission: identical headroom, swap-churn and telemetry
    /// checks, but PSI stall thresholds are relaxed up to `max_psi` (default ceiling 10). Faulting
    /// a clean compressed-file mapping can stall briefly on decompression/reclaim even with tens
    /// of GiB available; clean mappings add no anonymous dirty memory and are one physical copy.
    pub fn observe_ro_mapping(
        &mut self,
        sample: Option<&MemoryPressure>,
        pinned: usize,
        pending: usize,
        reserve: usize,
        need: usize,
    ) -> Result<MemoryPressure, AdmissionFailure> {
        let saved = self.policy;
        self.policy.relax_defaults(10.0);
        let r = self.observe_normal_policy(sample, pinned, pending, reserve, need);
        self.policy = saved;
        r
    }

    /// `observe_sample` with an explicit timestamp (tests / callers that measure elapsed quiet
    /// time themselves). On refusal the accepted baseline is not advanced; a later sample with
    /// the same swap counters after `RECOVERY_POLL_MS` is treated as quiet and may recover under
    /// the hysteresis policy only when the refusal episode included SwapChurn. A sample whose
    /// counters advanced since the refusal keeps failing, and the refusal clock is not reset by
    /// repeated refusals with unchanged counters.
    pub fn observe_sample_at(
        &mut self,
        sample: Option<&MemoryPressure>,
        pinned: usize,
        pending: usize,
        reserve: usize,
        need: usize,
        now: Instant,
    ) -> Result<MemoryPressure, AdmissionFailure> {
        self.observe_sample_inner(sample, pinned, pending, reserve, need, now, false)
    }

    /// Like `observe_sample` but uses the normal pressure policy even during a refusal episode.
    /// Swap-churn refusal state and quiet recovery are preserved, so a one-off swap burst can
    /// clear after the quiet window while sustained churn keeps failing closed.
    pub fn observe_normal_policy(
        &mut self,
        sample: Option<&MemoryPressure>,
        pinned: usize,
        pending: usize,
        reserve: usize,
        need: usize,
    ) -> Result<MemoryPressure, AdmissionFailure> {
        self.observe_sample_inner(sample, pinned, pending, reserve, need, Instant::now(), true)
    }

    fn observe_sample_inner(
        &mut self,
        sample: Option<&MemoryPressure>,
        pinned: usize,
        pending: usize,
        reserve: usize,
        need: usize,
        now: Instant,
        normal_policy: bool,
    ) -> Result<MemoryPressure, AdmissionFailure> {
        let policy = if self.refusals == 0 || normal_policy { self.policy } else { self.policy.hysteresis() };
        let extra = if self.refusals == 0 || normal_policy { 0 } else { RECOVERY_HEADROOM };
        let effective_pinned = pinned.saturating_add(pending);
        let current_swap = sample.and_then(|s| s.swap_in_pages.zip(s.swap_out_pages));
        let quiet_window = Duration::from_millis(RECOVERY_POLL_MS);
        let quiet_recovery = self.refusals > 0 && self.refused_churn
            && matches!((current_swap, self.refused_swap, self.refused_at),
                (Some(cur), Some(refused), Some(at)) if cur == refused && now.saturating_duration_since(at) >= quiet_window);
        let prev_swap = if quiet_recovery { self.refused_swap } else { self.last_swap };
        let result = match sample {
            Some(s) => admit(Some(s), prev_swap, &policy, effective_pinned, reserve.saturating_add(extra), need),
            None => admit(None, prev_swap, &policy, effective_pinned, reserve, need),
        };
        if let Some(s) = sample { self.last_sample = Some(*s); }
        match result {
            Ok(()) => {
                if let Some(swap) = current_swap { self.last_swap = Some(swap); }
                if self.refusals > 0 { self.recoveries = self.recoveries.saturating_add(1); }
                self.refusals = 0;
                self.refused_swap = None;
                self.refused_at = None;
                self.refused_churn = false;
                sample.copied().ok_or(AdmissionFailure::NoTelemetry)
            }
            Err(e) => {
                let churn = matches!(e, AdmissionFailure::SwapChurn(_));
                let first = self.refusals == 0;
                self.refusals = self.refusals.saturating_add(1);
                // Record the refused baseline/time on the first refusal of the episode, when the
                // refused counters change, or when a non-churn episode first becomes a churn
                // refusal (even with unchanged counters, the quiet window must start at the first
                // churn refusal). Repeated sub-window polls with unchanged counters must not keep
                // resetting the clock.
                if first || current_swap != self.refused_swap || (!self.refused_churn && churn) {
                    self.refused_swap = current_swap;
                    self.refused_at = Some(now);
                }
                self.refused_churn = if first { churn } else { self.refused_churn || churn };
                Err(e)
            }
        }
    }

    /// Snapshot live telemetry and evaluate it. On Linux missing telemetry fails closed; other
    /// platforms keep the previous behavior (no Linux pressure/swap telemetry, so proceed) and
    /// return `Ok(None)`.
    pub fn check(&mut self, pinned: usize, pending: usize, reserve: usize, need: usize) -> Result<Option<MemoryPressure>, AdmissionFailure> {
        #[cfg(target_os = "linux")]
        {
            let sample = crate::memory::linux_memory_pressure();
            self.observe_sample(sample.as_ref(), pinned, pending, reserve, need).map(Some)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (pinned, pending, reserve, need);
            Ok(None)
        }
    }

    /// Optional preload admission: same telemetry, swap-churn and headroom checks with a
    /// caller-supplied additional headroom floor; PSI thresholds may be raised up to `max_psi`
    /// because self-induced upload/read bursts can stall avg10 while memory stays comfortably
    /// above the reserve. `max_psi = INFINITY` keeps the hard telemetry and swap-churn guards
    /// but ignores PSI stalls entirely (still requiring PSI telemetry to be readable), which is
    /// used for optional resident-expert preload: a self-induced reclaim stall during a large
    /// upload must not permanently strand MoE layers on CPU staging. Sustained swap churn still
    /// refuses.
    pub fn check_optional_headroom(
        &mut self, pinned: usize, pending: usize, reserve: usize, need: usize, floor: usize, max_psi: f32,
    ) -> Result<Option<MemoryPressure>, AdmissionFailure> {
        #[cfg(target_os = "linux")]
        {
            let sample = crate::memory::linux_memory_pressure();
            let saved = self.policy;
            if max_psi.is_finite() {
                self.policy.relax_defaults(max_psi);
            } else {
                self.policy.some_avg10_max = f32::INFINITY;
                self.policy.full_avg10_max = f32::INFINITY;
            }
            let r = self.observe_sample_inner(sample.as_ref(), pinned, pending, reserve.saturating_add(floor), need, Instant::now(), true);
            self.policy = saved;
            r.map(Some)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (pinned, pending, reserve, need, floor, max_psi);
            Ok(None)
        }
    }

    /// Relaxed optional admission for the small MTP pair snapshot: enforces live headroom (and telemetry) but
    /// ignores PSI and unrelated swap-counter churn that can persist for seconds during/after model load.
    pub fn check_optional_headroom_relaxed(&mut self, pinned: usize, pending: usize, reserve: usize, need: usize, floor: usize) -> Result<Option<MemoryPressure>, AdmissionFailure> {
        #[cfg(target_os = "linux")]
        {
            let sample = crate::memory::linux_memory_pressure();
            let saved = self.policy;
            self.policy.some_avg10_max = f32::INFINITY;
            self.policy.full_avg10_max = f32::INFINITY;
            self.policy.require_swap_io = false;
            self.policy.swap_delta_max = usize::MAX;
            self.policy.min_swap_free = 0;
            let r = self.observe_sample_inner(sample.as_ref(), pinned, pending, reserve.saturating_add(floor), need, Instant::now(), true);
            self.policy = saved;
            r.map(Some)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (pinned, pending, reserve, need, floor);
            Ok(None)
        }
    }

    pub fn check_normal(&mut self, pinned: usize, pending: usize, reserve: usize, need: usize) -> Result<Option<MemoryPressure>, AdmissionFailure> {
        #[cfg(target_os = "linux")]
        {
            let sample = crate::memory::linux_memory_pressure();
            self.observe_normal_policy(sample.as_ref(), pinned, pending, reserve, need).map(Some)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (pinned, pending, reserve, need);
            Ok(None)
        }
    }
}

/// Bounded retry for a transient admission refusal: at most `max_wait / interval` attempts (and
/// no more than 4096), sleeping `interval` only between attempts. Never sleeps after the last
/// attempt, so a persistent refusal reaches the caller's staging/fallback path promptly.
pub fn retry_bounded<T>(
    mut attempt: impl FnMut() -> Result<T, AdmissionFailure>,
    max_wait: Duration,
    interval: Duration,
    mut sleep: impl FnMut(Duration),
) -> Result<T, AdmissionFailure> {
    let interval_ms = interval.as_millis().max(1);
    // Honor the caller's max_wait at the requested polling interval (bounded by 4096 polls so
    // even a 25 ms interval over a long dense-weight wait stays finite).
    let max_attempts = if max_wait.is_zero() { 1 } else { ((max_wait.as_millis() / interval_ms).max(1)).min(4096) as u32 };
    let deadline = Instant::now() + max_wait;
    let mut last = None;
    for i in 0..max_attempts {
        match attempt() {
            Ok(v) => return Ok(v),
            Err(e) => last = Some(e),
        }
        if i + 1 == max_attempts || Instant::now() >= deadline { break; }
        sleep(interval);
    }
    Err(last.unwrap_or(AdmissionFailure::NoTelemetry))
}

/// Per-model evidence for pins already reflected in MemAvailable. File-backed and
/// private pins never vouch for each other. Whole-file imports remain fully charged.
/// Only credit bytes actually observed leaving available, bounded by the pin size.
/// Two consecutive matching layers are required. A contradictory observation
/// revokes that class's credit. No observation grants credit for future pins.
#[derive(Clone, Copy, Default)]
pub(super) struct PinAccounting {
    classes: [PinEvidence; 2],
}

#[derive(Clone, Copy, Default)]
struct PinEvidence {
    consecutive: usize,
    observed: usize,
}

impl PinAccounting {
    pub(super) fn observe(&mut self, ro: bool, pre: usize, post: usize, bytes: usize) {
        let evidence = &mut self.classes[usize::from(ro)];
        let drop = pre.saturating_sub(post);
        // Ignore tiny samples, unrelated increases, and drops far below the pin size (cold
        // compressed-file faults can under-report slightly; only observed drop is credited, so
        // a smaller credit stays conservative). Allow up to 50% overshoot for kernel/UAT/btrfs
        // overhead and ambient desktop churn during a large MAP_POPULATE pin (observed 1.32x on
        // Aurora M1 Max) without wiping prior proven credit; larger drops still revoke credit.
        if bytes < 64 * MIB || drop < bytes / 2 || drop > bytes + bytes / 2 {
            *evidence = PinEvidence::default();
            return;
        }
        evidence.consecutive += 1;
        evidence.observed = evidence.observed.saturating_add(drop.min(bytes));
    }

    pub(super) fn charge(&self, raw: usize) -> usize {
        self.classes.iter().filter(|e| e.consecutive >= 2)
            .fold(raw, |remaining, e| remaining.saturating_sub(e.observed))
    }
}

/// Pick an upload chunk size for live headroom: at most `max_bytes`, at least `min_bytes`, and
/// capped at 1/16 of free headroom above reserve/pinned so one transfer cannot consume reserve.
/// Without telemetry the previous static maximum stands (non-Linux behavior).
pub fn adaptive_upload_chunk(available: Option<usize>, pinned: usize, reserve: usize, max_bytes: usize, min_bytes: usize) -> usize {
    let max_bytes = max_bytes.max(1);
    let min_bytes = min_bytes.clamp(1, max_bytes);
    let Some(available) = available else { return max_bytes; };
    let headroom = available.saturating_sub(pinned).saturating_sub(reserve);
    (headroom / 16).max(min_bytes).min(max_bytes).max(min_bytes)
}

/// Soft pressure threshold (25% of the hard admission limit): above this the importer paces
/// between expensive layer pins/uploads instead of letting a compressed-file fault burst push
/// PSI past the refusal limit and latch preload into staging. Pure so it is unit-testable.
pub fn psi_above_soft(sample: &MemoryPressure, policy: &PressurePolicy) -> bool {
    let above = |v: Option<f32>, max: f32| v.is_some_and(|v| max > 0.0 && v >= max * 0.25);
    above(sample.psi_some_avg10, policy.some_avg10_max) || above(sample.psi_full_avg10, policy.full_avg10_max)
}

/// Bounded pressure-aware pacing between pin/upload steps: polls live telemetry and sleeps in
/// small steps only while PSI is above the soft threshold, up to `max_wait`. Returns immediately
/// when quiet or when telemetry is unavailable; never an unconditional sleep, and the bound keeps
/// progress guaranteed so the admission gate still makes the final refusal decision.
pub fn pace_if_pressured(policy: &PressurePolicy, max_wait: Duration, step: Duration) -> Duration {
    if max_wait.is_zero() || step.is_zero() { return Duration::ZERO; }
    let t0 = Instant::now();
    loop {
        let Some(sample) = crate::memory::linux_memory_pressure() else { break; };
        if !psi_above_soft(&sample, policy) { break; }
        let elapsed = t0.elapsed();
        if elapsed >= max_wait { break; }
        std::thread::sleep(step.min(max_wait - elapsed));
    }
    t0.elapsed()
}

/// Shrink an upload chunk when the latest pressure sample is near the refusal threshold:
/// `psi_some` or `psi_full` at or above 75% of its policy maximum reduces the chunk to one
/// quarter, never below `min_bytes`. No sleeps are introduced; bounded retries stay in the
/// admission gate.
pub fn psi_paced_chunk(chunk: usize, min_bytes: usize, sample: Option<&MemoryPressure>, policy: &PressurePolicy) -> usize {
    let chunk = chunk.max(1);
    let min_bytes = min_bytes.min(chunk).max(1);
    let Some(s) = sample else { return chunk };
    let near = |v: Option<f32>, max: f32| v.is_some_and(|v| max > 0.0 && v >= max * 0.75);
    if near(s.psi_some_avg10, policy.some_avg10_max) || near(s.psi_full_avg10, policy.full_avg10_max) {
        (chunk / 4).max(min_bytes)
    } else if psi_above_soft(s, policy) {
        (chunk / 2).max(min_bytes)
    } else {
        chunk
    }
}

/// Live admission gate for dense and expert weight preload. Holds the model reserve, pinned
/// mapped bytes and an `AdmissionTracker`. A refused check is retried for a bounded interval
/// (default 100 ms) and then latches `stopped` so the caller transitions cleanly to host/staging
/// instead of repeatedly allocating under pressure. `adaptive_chunk_bytes` shrinks upload
/// chunks as free headroom decreases.
pub struct PreloadGate {
    tracker: AdmissionTracker,
    reserve: usize,
    pinned: usize,
    retry_wait: Duration,
    stopped: Option<AdmissionFailure>,
    /// Maximum pressure-aware pacing wait after an admitted chunk (zero disables; tests keep
    /// zero so they never depend on host PSI).
    pace_max: Duration,
    /// Optional-preload headroom floor and relaxed PSI ceiling (zero = strict policy).
    optional_headroom_floor: usize,
    optional_psi_max: f32,
}

impl PreloadGate {
    pub fn new(policy: PressurePolicy, reserve: usize, pinned: usize, retry_wait: Duration) -> Self {
        Self { tracker: AdmissionTracker::new(policy), reserve, pinned, retry_wait, stopped: None, pace_max: Duration::ZERO, optional_headroom_floor: 0, optional_psi_max: 0.0 }
    }

    /// Optional-preload retry wait (bounded) from the environment.
    pub fn env_retry_wait() -> Duration {
        Duration::from_millis(std::env::var("STRATA_NEMO_PRELOAD_RETRY_MS").ok()
            .and_then(|v| v.parse::<u64>().ok()).unwrap_or(PRELOAD_RETRY_MS).min(2_000))
    }
    /// Dense/plain model-load retry wait from the environment.
    pub fn dense_retry_wait() -> Duration {
        Duration::from_millis(std::env::var("STRATA_NEMO_DENSE_RETRY_MS").ok()
            .and_then(|v| v.parse::<u64>().ok()).unwrap_or(DENSE_RETRY_MS).min(60_000))
    }
    pub fn from_env(reserve: usize, pinned: usize) -> Self {
        let retry_ms = Self::env_retry_wait().as_millis() as u64;
        // Opt-in only: a 500 ms default measured worse on the full model (slow PSI-average decay
        // caused long waits without lowering peak PSI); keep pacing disabled unless requested.
        let pace_ms = std::env::var("STRATA_NEMO_PACE_MS").ok()
            .and_then(|v| v.parse::<u64>().ok()).unwrap_or(0).min(5_000);
        let mut g = Self::new(PressurePolicy::from_env(), reserve, pinned, Duration::from_millis(retry_ms));
        g.pace_max = Duration::from_millis(pace_ms);
        g
    }

    pub fn set_pace_max(&mut self, pace_max: Duration) { self.pace_max = pace_max; }
    /// Allow optional expert preload to tolerate self-induced PSI bursts when available memory
    /// still exceeds pinned+reserve+need+`floor`, under the normal telemetry/swap guards.
    pub fn set_optional_headroom(&mut self, floor: usize, psi_max: f32) {
        self.optional_headroom_floor = floor;
        self.optional_psi_max = psi_max;
    }
    pub fn set_retry_wait(&mut self, retry_wait: Duration) { self.retry_wait = retry_wait; }

    pub fn reserve(&self) -> usize { self.reserve }
    pub fn pinned(&self) -> usize { self.pinned }
    pub fn set_reserve(&mut self, reserve: usize) { self.reserve = reserve; }
    pub fn set_pinned(&mut self, pinned: usize) { self.pinned = pinned; }
    pub fn seed_swap_baseline(&mut self, baseline: Option<(u64, u64)>) { self.tracker.seed_swap_baseline(baseline); }
    pub fn tracker(&self) -> &AdmissionTracker { &self.tracker }
    pub fn stopped(&self) -> Option<&AdmissionFailure> { self.stopped.as_ref() }

    /// Admit mandatory (dense/plain) weights: same live pressure/headroom/swap checks, but a
    /// transient refusal is re-evaluated under the normal policy rather than the stricter
    /// post-refusal hysteresis, because ambient desktop PSI can sit between the hysteresis and
    /// normal thresholds for a long time. Swap churn still compares against the last accepted
    /// baseline, so a truly busy swap device keeps failing closed.
    pub fn check_mandatory(&mut self, need: usize, pending: usize) -> Result<(), AdmissionFailure> {
        if let Some(e) = &self.stopped { return Err(e.clone()); }
        let tracker = &mut self.tracker;
        let (pinned, reserve, retry_wait) = (self.pinned, self.reserve, self.retry_wait);
        let result = retry_bounded(
            || tracker.check_normal(pinned, pending, reserve, need).map(|_| ()),
            retry_wait,
            Duration::from_millis(RECOVERY_POLL_MS),
            std::thread::sleep,
        );
        if let Err(e) = &result { self.stopped = Some(e.clone()); }
        result
    }

    /// Admit `need` new bytes with `pending` already allocated/in flight. `Ok(())` on
    /// admission; an exhausted refusal latches `stopped` and returns `Err`.
    pub fn check(&mut self, need: usize, pending: usize) -> Result<(), AdmissionFailure> {
        if let Some(e) = &self.stopped { return Err(e.clone()); }
        let tracker = &mut self.tracker;
        let (pinned, reserve, retry_wait) = (self.pinned, self.reserve, self.retry_wait);
        let (floor, psi_max) = (self.optional_headroom_floor, self.optional_psi_max);
        let result = retry_bounded(
            || if floor > 0 {
                tracker.check_optional_headroom(pinned, pending, reserve, need, floor, psi_max).map(|_| ())
            } else {
                tracker.check(pinned, pending, reserve, need).map(|_| ())
            },
            retry_wait,
            Duration::from_millis(RECOVERY_POLL_MS),
            std::thread::sleep,
        );
        if let Err(e) = &result {
            self.stopped = Some(e.clone());
        } else if !self.pace_max.is_zero() {
            // Pressure-aware pacing after an admitted chunk: wait only while PSI is above the
            // soft threshold, bounded by `pace_max`, so a burst of source reads/transfers does
            // not push the next chunk over the hard admission limit and latch the gate.
            let _ = pace_if_pressured(&self.tracker.policy(), self.pace_max, Duration::from_millis(25));
        }
        result
    }

    /// Choose an adaptive transfer chunk from the latest live snapshot, shrinking it further
    /// when PSI is near the refusal threshold (no sleeps; bounded retries stay in `check`).
    /// When the optional-headroom override is active, admission already ignores self-induced
    /// PSI stalls, so only actual headroom shrinks the transfer (otherwise a reclaim spike can
    /// collapse chunks to the 1-byte minimum and multiply startup time).
    pub fn adaptive_chunk_bytes(&self, max_bytes: usize, min_bytes: usize) -> usize {
        let sample = self.tracker.last_sample();
        let base = adaptive_upload_chunk(sample.map(|s| s.available), self.pinned, self.reserve, max_bytes, min_bytes);
        if self.optional_headroom_floor > 0 { return base; }
        let min = min_bytes.clamp(1, max_bytes.max(1));
        psi_paced_chunk(base, min, sample.as_ref(), &self.tracker.policy())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::MemoryPressure;

    fn sample(available_mib: usize) -> MemoryPressure {
        MemoryPressure {
            available: available_mib * MIB, swap_total: 8 * GIB, swap_free: 6 * GIB,
            psi_some_avg10: Some(0.0), psi_full_avg10: Some(0.0), swap_in_pages: Some(100), swap_out_pages: Some(100),
        }
    }

    fn slices(chunk: usize) -> ReserveBreakdown {
        reserve_breakdown(&target_config(4096), &ReserveOptions { chunk, ..ReserveOptions::default() })
    }

    #[test]
    fn psi_soft_threshold_triggers_only_above_quarter_of_policy_max() {
        let policy = PressurePolicy::default();
        let mut s = sample(64 * 1024);
        assert!(!psi_above_soft(&s, &policy), "zero PSI is quiet");
        s.psi_some_avg10 = Some(1.24);
        s.psi_full_avg10 = Some(0.49);
        assert!(!psi_above_soft(&s, &policy));
        s.psi_some_avg10 = Some(1.25);
        assert!(psi_above_soft(&s, &policy), "25% of some max = 1.25");
        s.psi_some_avg10 = Some(0.0);
        s.psi_full_avg10 = Some(0.5);
        assert!(psi_above_soft(&s, &policy), "25% of full max = 0.5");
        s.psi_some_avg10 = None;
        s.psi_full_avg10 = None;
        assert!(!psi_above_soft(&s, &policy), "missing PSI telemetry does not pace");
        // Zero policy max disables the soft trigger.
        let off = PressurePolicy { some_avg10_max: 0.0, full_avg10_max: 0.0, ..policy };
        s.psi_some_avg10 = Some(9.0);
        assert!(!psi_above_soft(&s, &off));
    }

    #[test]
    fn pin_accounting_is_local_bounded_and_revocable() {
        let mut pins = PinAccounting::default();
        pins.observe(true, 8 * GIB, 7 * GIB, GIB);
        assert_eq!(pins.charge(GIB), GIB);
        pins.observe(false, 7 * GIB, 6 * GIB, GIB);
        assert_eq!(pins.charge(2 * GIB), 2 * GIB);
        let mut trial = pins;
        trial.observe(true, 6 * GIB, 5 * GIB + MIB, GIB);
        assert_eq!(pins.charge(2 * GIB), 2 * GIB, "rejected trial must not leak");
        assert_eq!(trial.charge(3 * GIB), GIB + MIB);
        assert_eq!(trial.charge(4 * GIB), 2 * GIB + MIB, "no credit for unrelated imports");
        assert_eq!(PinAccounting::default().charge(3 * GIB), 3 * GIB);
        trial.observe(true, 5 * GIB, 5 * GIB, GIB);
        assert_eq!(trial.charge(4 * GIB), 4 * GIB);
        trial.observe(true, 5 * GIB, 3 * GIB, GIB);
        trial.observe(true, 3 * GIB, 2 * GIB, GIB);
        assert_eq!(trial.charge(6 * GIB), 6 * GIB);
        // Moderate overshoot (e.g. 1610-1856 MiB drop on a 1404 MiB MAP_POPULATE pin from UAT/btrfs
        // overhead and desktop churn) keeps credit bounded to `bytes` instead of wiping prior proven observations.
        let mut overshoot = PinAccounting::default();
        overshoot.observe(true, 20 * GIB, 20 * GIB - 1404 * MIB, 1404 * MIB);
        overshoot.observe(true, 18 * GIB, 18 * GIB - 1856 * MIB, 1404 * MIB);
        assert_eq!(overshoot.charge(2808 * MIB), 0);
        // Drops above 1.5x still revoke credit.
        overshoot.observe(true, 16 * GIB, 16 * GIB - 2200 * MIB, 1404 * MIB);
        assert_eq!(overshoot.charge(4212 * MIB), 4212 * MIB);
    }

    #[test]
    fn swap_bytes_use_native_pages_and_saturate() {
        for size in [4096, 16384] {
            assert_eq!(swap_bytes((13, 29), (10, 25), size), 7 * size);
            assert_eq!(swap_bytes((0, 0), (1, 1), size), 0);
            assert_eq!(swap_bytes((u64::MAX, 1), (0, 0), size), usize::MAX);
        }
        assert_eq!(swap_bytes((39251, 0), (0, 0), 16384), 643088384);
        let mut s = sample(4096);
        for required in [true, false] {
            let policy = PressurePolicy { require_swap_io: required, ..PressurePolicy::default() };
            let pages = policy.swap_delta_max / swap_page_bytes();
            s.swap_out_pages = Some(100 + pages as u64);
            assert_eq!(admit(Some(&s), Some((100, 100)), &policy, 0, 0, 0), Ok(()));
            s.swap_out_pages = Some(101 + pages as u64);
            assert_eq!(admit(Some(&s), Some((100, 100)), &policy, 0, 0, 0),
                Err(AdmissionFailure::SwapChurn((pages + 1) * swap_page_bytes())));
        }
    }

    #[test]
    fn reserve_terms_cover_model_shape_and_are_monotonic_in_context_and_chunk() {
        let a = slices(512);
        let b = slices(1024);
        assert!(b.prefill_scratch > a.prefill_scratch && b.prefill_buffers > a.prefill_buffers, "chunk terms must grow");
        for (name, term) in [
            ("device_kv", a.device_kv), ("host_kv", a.host_kv), ("host_kv_growth", a.host_kv_growth), ("gdn_state", a.gdn_state), ("verify_snap", a.verify_snap),
            ("sparse_work", a.sparse_work), ("prefill_scratch", a.prefill_scratch), ("prefill_buffers", a.prefill_buffers),
            ("device_scratch", a.device_scratch), ("logits_head", a.logits_head), ("staging", a.staging), ("draft", a.draft),
            ("mapping_padding", a.mapping_padding), ("cow_pages", a.cow_pages), ("safety_headroom", a.safety_headroom),
        ] {
            assert!(term > 0, "{name} must be a positive reserve term");
        }
        assert_eq!(a.host_sparse, 0, "default options have no reachable host-sparse backend");
        assert_eq!(a.total, a.device_kv + a.host_kv + a.host_kv_growth + a.gdn_state + a.verify_snap + a.sparse_work + a.host_sparse + a.prefill_scratch
            + a.prefill_buffers + a.device_scratch + a.logits_head + a.staging + a.draft + a.mapping_padding + a.cow_pages + a.safety_headroom);
        assert!(a.device_only > 0 && a.device_only < a.total, "device split excludes host-only terms");
        // Host-only terms are excluded from the device split: host K/V + growth + mapping padding
        // + copy-on-write + safety headroom + the host GDN state portion. `host_sparse` is a
        // device allocation and is included in `device_only` when charged (see the reachability
        // and split tests below).
        let host_terms_at_least = a.host_kv + a.host_kv_growth + a.mapping_padding + a.cow_pages + a.safety_headroom;
        assert!(a.total - a.device_only >= host_terms_at_least, "device split must exclude all host-only terms");
        assert!(a.total - a.device_only > host_terms_at_least, "gdn host portion is also excluded from device_only");

        // 180k configured context: f32 device and host caches are both reserved, with GDN/verify/prefill/draft terms on top.
        let half = reserve_breakdown(&target_config(90_000), &ReserveOptions::default());
        let full = reserve_breakdown(&target_config(180_000), &ReserveOptions::default());
        assert!(full.total > half.total && half.total > a.total);
        let width = (2 * 256 + 128) * 4 * 8; // one f32 copy across eight attention layers
        assert_eq!(full.device_kv, 180_000 * width);
        assert_eq!(full.host_kv, 180_000 * width);
        // Host sparse caches are charged only when host GPU sparse can run: default options have
        // no reachable host-sparse backend; n_ctx 1M is outside the window.
        assert_eq!(full.host_sparse, 0);
        assert_eq!(half.host_sparse, 0);
        assert_eq!(reserve_breakdown(&target_config(2048), &ReserveOptions::default()).host_sparse, 0);
        assert_eq!(reserve_breakdown(&target_config(1_048_576), &ReserveOptions::default()).host_sparse, 0);
        assert!(full.total > full.device_kv + full.host_kv + 5 * GIB, "new terms sit on top of the old KV + 5 GiB + staging reserve");
        let old = full.device_kv + 5 * GIB + 2 * DEFAULT_STAGE_MB * MIB;
        assert!(full.total > old);
        // The MoE scratch term uses the 4096 routed width, not the 12288 dense width (which would
        // multiply by n_used and over-reserve prefill by ~2.4x).
        assert!(full.prefill_scratch < 300 * MIB, "target prefill scratch should be ~200-250 MiB at chunk 1024, not GB-scale");
        let mut wider = target_config(180_000);
        wider.n_ff[0] = 12_288;
        let changed = reserve_breakdown(&wider, &ReserveOptions::default());
        assert_eq!(changed.prefill_scratch, full.prefill_scratch, "dense FF width must not be multiplied by n_used");
    }

    #[test]
    fn dense_row_formula_matches_build_ndev_paths() {
        assert_eq!(device_kv_rows(&target_config(1024)), DENSE_KV_ROWS);
        assert_eq!(device_kv_rows(&target_config(2048)), DENSE_KV_ROWS);
        assert_eq!(device_kv_rows(&target_config(4096)), 4096);
        assert_eq!(device_kv_rows(&target_config(180_000)), 180_000);
        // Omitted --ctx reports the trained 1,048,576 context; build_ndev takes the 2048-row dense path.
        assert_eq!(device_kv_rows(&target_config(1_048_576)), DENSE_KV_ROWS);
        assert_eq!(host_kv_rows(&target_config(180_000)), 180_000);
        // Omitted --ctx reports 1,048,576, but the host cache is bounded at the supported 262,144 rows.
        assert_eq!(host_kv_rows(&target_config(1_048_576)), DEVICE_SPARSE_MAX_CTX);
        // The configured context (capped at the sparse/indexer limit) bounds every host append.
        assert!(host_kv_append_fits(&target_config(1_048_576), DEVICE_SPARSE_MAX_CTX - 1, 1));
        assert!(!host_kv_append_fits(&target_config(1_048_576), DEVICE_SPARSE_MAX_CTX, 1));
        assert!(!host_kv_append_fits(&target_config(1_048_576), 1_048_575, 2), "cap applies even to trained context");
        assert!(!host_kv_append_fits(&target_config(180_000), 180_000, 1));
        assert!(host_kv_append_fits(&target_config(180_000), 179_999, 1));
        assert!(!host_kv_append_fits(&target_config(180_000), usize::MAX, 1), "overflow fails closed");
    }

    #[test]
    fn host_kv_accounting_is_capped_at_the_enforced_limit_and_covers_growth() {
        let width = (2 * 256 + 128) * 4 * 8; // one f32 row across all eight attention layers
        let cfg = target_config(1_048_576);
        let full = reserve_breakdown(&cfg, &ReserveOptions::default());
        assert_eq!(full.host_kv, DEVICE_SPARSE_MAX_CTX * width, "host K/V reserve is capped at 262,144 rows");
        assert_eq!(full.host_kv_growth, DEVICE_SPARSE_MAX_CTX * 256 * 4);
        // The cap is enforced: appending past it is rejected and reserve allocation refuses it.
        assert!(!host_kv_append_fits(&cfg, DEVICE_SPARSE_MAX_CTX, 1));
        let mut v: Vec<f32> = Vec::new();
        assert!(reserve_host_kv_rows(&mut v, DEVICE_SPARSE_MAX_CTX + 1, 256, host_kv_rows(&cfg)).is_err());
        // Omitted --ctx must not charge the trained 1M capacity: total stays near the bounded
        // ~11 GiB working reserve instead of ~29.5 GiB (which hard-failed dense load / zeroed GPU
        // budgets).
        assert!(full.total >= 10 * GIB && full.total <= 12 * GIB, "reserve {} MiB", full.total >> 20);
        assert!(full.total > full.device_kv + full.host_kv + full.host_kv_growth + 5 * GIB);
        // The old under-reserved 1M accounting would have been 20 GiB host K/V + 1 GiB growth; with
        // the cap those terms are 5 GiB + 256 MiB, so the 1M and 262,144 reserves differ only by growth.
        let capped = reserve_breakdown(&target_config(DEVICE_SPARSE_MAX_CTX), &ReserveOptions::default());
        assert_eq!(full.host_kv, capped.host_kv);
        assert_eq!(full.host_kv_growth, capped.host_kv_growth);
        // With default options (host-sparse backend None), host sparse is not charged; beyond
        // the Vulkan sparse window the device cache is dense and sparse workspace is gated off,
        // while at the 262,144 boundary the long window still charges the device sparse workspace.
        assert_eq!(capped.host_sparse, 0);
        assert_eq!(full.host_sparse, 0);
        assert_eq!(capped.sparse_work, SPARSE_WORK);
        assert_eq!(full.sparse_work, 0);
        assert_eq!(full.total,
            capped.total - capped.device_kv - capped.sparse_work + full.device_kv);
        // Host K/V reserve is monotonic in context up to the cap and follows the enforced row limit.
        let a = reserve_breakdown(&target_config(2048), &ReserveOptions::default());
        let b = reserve_breakdown(&target_config(180_000), &ReserveOptions::default());
        assert!(a.host_kv < b.host_kv && b.host_kv <= full.host_kv);
        assert_eq!(b.host_kv, 180_000 * width);
        assert_eq!(b.host_kv_growth, 180_000 * 256 * 4);
        // Target configured 180k: the device cache stays long, host cache matches the same rows.
        assert_eq!(b.device_kv, b.host_kv);

        // Capacity growth is geometric from a 4096-row floor and capped at the enforced limit.
        let max = host_kv_rows(&target_config(180_000));
        assert_eq!(host_kv_capacity_rows(1, max), HOST_KV_GROW_ROWS);
        assert_eq!(host_kv_capacity_rows(2_048, max), HOST_KV_GROW_ROWS);
        assert_eq!(host_kv_capacity_rows(HOST_KV_GROW_ROWS, max), 2 * HOST_KV_GROW_ROWS);
        assert_eq!(host_kv_capacity_rows(HOST_KV_GROW_ROWS + 1, max), 2 * (HOST_KV_GROW_ROWS + 1));
        assert_eq!(host_kv_capacity_rows(170_000, max), 180_000);
        assert_eq!(host_kv_capacity_rows(179_000, max), 180_000);
        assert_eq!(host_kv_capacity_rows(180_000, max), 180_000);
        assert_eq!(host_kv_capacity_rows(1, DENSE_KV_ROWS), DENSE_KV_ROWS);
        // Logarithmic growth count: 180k needs far fewer than n/step reallocations.
        let mut rows = 1usize;
        let mut steps = 0;
        while rows < 180_000 { rows = host_kv_capacity_rows(rows, max); steps += 1; }
        assert!(steps <= 8, "geometric growth should take <=8 steps, took {steps}");

        // `reserve_host_kv_rows` uses bounded exact reservation and rejects rows past the limit.
        let mut v: Vec<f32> = Vec::new();
        reserve_host_kv_rows(&mut v, HOST_KV_GROW_ROWS + 1, 256, 180_000).unwrap();
        let cap1 = v.capacity();
        assert!(cap1 >= 2 * (HOST_KV_GROW_ROWS + 1) * 256);
        assert!(cap1 < 180_000 * 256);
        v.resize((HOST_KV_GROW_ROWS + 1) * 256, 0.0);
        reserve_host_kv_rows(&mut v, HOST_KV_GROW_ROWS + 2, 256, 180_000).unwrap();
        assert_eq!(v.capacity(), cap1, "rows within the reserved capacity do not reallocate");
        assert!(reserve_host_kv_rows(&mut v, 180_001, 256, 180_000).is_err());
    }

    #[test]
    fn zero_copy_budget_respects_available_reserve_and_explicit_cap() {
        let reserve = 10 * GIB;
        assert_eq!(zero_copy_budget(47 * GIB, reserve, None), 37 * GIB);
        assert_eq!(zero_copy_budget(47 * GIB, reserve, Some(4500)), 4500 * MIB, "explicit MiB cap binds");
        assert_eq!(zero_copy_budget(12 * GIB, reserve, Some(4500)), 2 * GIB, "headroom binds before the cap");
        assert_eq!(zero_copy_budget(8 * GIB, reserve, Some(4500)), 0, "no room below reserve");
        assert!(mapped_layer_fits(0, 1480 * MIB, 3000 * MIB));
        assert!(!mapped_layer_fits(2000 * MIB, 1480 * MIB, 3000 * MIB));
        assert!(!mapped_layer_fits(usize::MAX, 1, 3000 * MIB), "overflow fails closed");
    }

    #[test]
    fn admission_requires_headroom_after_pinned_pages_and_low_pressure() {
        let policy = PressurePolicy::default();
        let reserve = 8 * GIB;
        // 47 GiB available, 2 GiB pinned counted reclaimable, 1 GiB needed: 44 GiB effective >= 9 GiB.
        assert_eq!(admit(Some(&sample(47 * 1024)), Some((100, 100)), &policy, 2 * GIB, reserve, 1 * GIB), Ok(()));
        // Pinned pages are subtracted from MemAvailable: 10 GiB available minus 3 GiB pinned leaves 7 < 8 GiB reserve.
        assert!(matches!(admit(Some(&sample(10 * 1024)), None, &policy, 3 * GIB, reserve, 0), Err(AdmissionFailure::Headroom { .. })));
        // Missing or malformed telemetry fails closed.
        assert_eq!(admit(None, None, &policy, 0, reserve, 0), Err(AdmissionFailure::NoTelemetry));
        let mut no_psi = sample(64 * 1024);
        no_psi.psi_some_avg10 = None;
        assert_eq!(admit(Some(&no_psi), None, &policy, 0, reserve, 0), Err(AdmissionFailure::NoPressureTelemetry));
        let mut no_swap = sample(64 * 1024);
        no_swap.swap_out_pages = None;
        assert_eq!(admit(Some(&no_swap), None, &policy, 0, reserve, 0), Err(AdmissionFailure::NoSwapTelemetry));
    }

    #[test]
    fn admission_rejects_pressure_swap_churn_and_low_swap_free() {
        let policy = PressurePolicy::default();
        let mut s = sample(64 * 1024);
        s.psi_some_avg10 = Some(5.01);
        assert_eq!(admit(Some(&s), None, &policy, 0, GIB, 0), Err(AdmissionFailure::PressureSome(5.01)));
        s.psi_some_avg10 = Some(5.0);
        s.psi_full_avg10 = Some(2.01);
        assert_eq!(admit(Some(&s), None, &policy, 0, GIB, 0), Err(AdmissionFailure::PressureFull(2.01)));
        // Thresholds are inclusive at the boundary; ambient sub-2 full PSI is tolerated.
        s.psi_full_avg10 = Some(2.0);
        assert_eq!(admit(Some(&s), Some((100, 100)), &policy, 0, GIB, 0), Ok(()));

        let mut s = sample(64 * 1024);
        s.swap_in_pages = Some(100 + (32 * MIB / swap_page_bytes()) as u64 + 1);
        assert!(matches!(admit(Some(&s), Some((100, 100)), &policy, 0, GIB, 0), Err(AdmissionFailure::SwapChurn(_))));
        // Without a previous sample the first check does not invent churn.
        assert_eq!(admit(Some(&s), None, &policy, 0, GIB, 0), Ok(()));

        let mut s = sample(64 * 1024);
        s.swap_free = 255 * MIB;
        assert_eq!(admit(Some(&s), None, &policy, 0, GIB, 0), Err(AdmissionFailure::SwapFreeLow(255 * MIB)));
        // A host with no swap configured has swap_total == 0 and does not hit the swap-free floor.
        s.swap_total = 0;
        s.swap_free = 0;
        assert_eq!(admit(Some(&s), None, &policy, 0, GIB, 0), Ok(()));
    }

    #[test]
    fn swap_churn_is_checked_between_older_and_current_snapshots() {
        let policy = PressurePolicy::default();
        let reserve = GIB;
        let first = sample(64 * 1024);
        let baseline = first.swap_in_pages.zip(first.swap_out_pages);
        assert_eq!(admit(Some(&first), None, &policy, 0, reserve, 0), Ok(()));

        // A later snapshot churned by more than the threshold: comparing against the older
        // baseline fails, while comparing the snapshot against itself (the old no-op) would pass.
        let bump = (32 * MIB / swap_page_bytes()) as u64 + 1;
        let mut swapped_in = sample(64 * 1024);
        swapped_in.swap_in_pages = Some(100 + bump);
        assert!(matches!(admit(Some(&swapped_in), baseline, &policy, 0, reserve, 0), Err(AdmissionFailure::SwapChurn(_))));
        let self_baseline = swapped_in.swap_in_pages.zip(swapped_in.swap_out_pages);
        assert_eq!(admit(Some(&swapped_in), self_baseline, &policy, 0, reserve, 0), Ok(()));

        let mut swapped_out = sample(64 * 1024);
        swapped_out.swap_out_pages = Some(100 + bump);
        assert!(matches!(admit(Some(&swapped_out), baseline, &policy, 0, reserve, 0), Err(AdmissionFailure::SwapChurn(_))));
    }

    #[test]
    fn pressure_policy_env_overrides_and_invalid_values_keep_defaults() {
        let vars = |k: &str| match k {
            "STRATA_NEMO_PRESSURE_SOME_MAX" => Some("2.5".into()),
            "STRATA_NEMO_PRESSURE_FULL_MAX" => Some("0.25".into()),
            "STRATA_NEMO_SWAP_DELTA_MAX_MB" => Some("64".into()),
            "STRATA_NEMO_MIN_SWAP_FREE_MB" => Some("512".into()),
            "STRATA_NEMO_REQUIRE_PSI" => Some("0".into()),
            "STRATA_NEMO_REQUIRE_SWAP_IO" => Some("0".into()),
            _ => None,
        };
        let p = PressurePolicy::from_env_with(vars);
        assert_eq!((p.some_avg10_max, p.full_avg10_max), (2.5, 0.25));
        assert_eq!((p.swap_delta_max, p.min_swap_free), (64 * MIB, 512 * MIB));
        assert!(!p.require_psi && !p.require_swap_io);
        let bad = PressurePolicy::from_env_with(|k| match k {
            "STRATA_NEMO_PRESSURE_SOME_MAX" => Some("-1".into()),
            "STRATA_NEMO_PRESSURE_FULL_MAX" => Some("NaN".into()),
            "STRATA_NEMO_SWAP_DELTA_MAX_MB" => Some("oops".into()),
            _ => None,
        });
        assert_eq!((bad.some_avg10_max, bad.full_avg10_max), (5.0, 2.0));
        assert_eq!(bad.swap_delta_max, 32 * MIB);
    }

    #[test]
    fn host_sparse_and_sparse_work_reserves_match_reachability() {
        let cfg = target_config(180_000);
        let cap = (180_000 + 128usize).next_multiple_of(16_384);
        let vulkan_allowance = 8 * cap * 640 * 4;
        assert!(vulkan_allowance > 3 * GIB && vulkan_allowance < 4 * GIB);
        // Vulkan charges a defensive worst-case host sparse allowance for every chunk in the long
        // sparse window: full chunks > 1024 exceed nemo_sparse's nt limit and do not allocate, but
        // <= 1024 tail/decode chunks can reach host attention when device attention is disabled or
        // bypassed, and the reserve is decided before that runtime path exists.
        for chunk in [512, 1024, 2048] {
            let b = breakdown_backend(&cfg, chunk, HostSparseBackend::Vulkan);
            assert_eq!(b.host_sparse, vulkan_allowance, "chunk {chunk} Vulkan defensive host sparse allowance");
            assert_eq!(b.sparse_work, SPARSE_WORK, "chunk {chunk} reserves the device sparse workspace");
            // The host sparse cache is a device allocation and is included in device_only.
            let no_sparse = breakdown_backend(&cfg, chunk, HostSparseBackend::None);
            assert_eq!(b.device_only, no_sparse.device_only + b.host_sparse,
                "device_only must include host_sparse at chunk {chunk}");
            assert_eq!(b.total, no_sparse.total + b.host_sparse);
        }
        // CUDA never builds ndev and keeps its host nemo_sparse path (32,768-key cap) at any chunk.
        let cuda_sparse = 8 * CUDA_HOST_SPARSE_MAX_CTX * 640 * 4;
        assert_eq!(cuda_sparse, 640 * MIB);
        for chunk in [512, 1024, 2048] {
            let cuda = breakdown_backend(&cfg, chunk, HostSparseBackend::Cuda);
            assert_eq!(cuda.host_sparse, cuda_sparse, "CUDA allowance is capped at 32,768 rows");
            let no_sparse = breakdown_backend(&cfg, chunk, HostSparseBackend::None);
            assert_eq!(cuda.device_only, no_sparse.device_only + cuda.host_sparse, "device_only includes CUDA host_sparse");
        }
        assert!(breakdown_backend(&cfg, 2048, HostSparseBackend::Cuda).host_sparse < vulkan_allowance);
        // HIP/unknown/unreachable backends charge 0 (nemo_sparse returns None on HIP and the gate
        // requires GPU+fast).
        assert_eq!(breakdown_backend(&cfg, 2048, HostSparseBackend::None).host_sparse, 0);
        // n_ctx past the Vulkan sparse window: no device sparse workspace for any backend, no
        // Vulkan/None host sparse. CUDA's host `nemo_sparse` branch has no configured-n_ctx upper
        // gate (capped at 32,768 keys), so CUDA still reserves its 640 MiB allowance at 1M.
        for chunk in [512, 1024, 2048] {
            for backend in [HostSparseBackend::None, HostSparseBackend::Vulkan, HostSparseBackend::Cuda] {
                let b = breakdown_backend(&target_config(1_048_576), chunk, backend);
                assert_eq!(b.sparse_work, 0, "n_ctx 1M/chunk {chunk}/backend {backend:?} sparse_work must be 0");
                let expected = if backend == HostSparseBackend::Cuda { cuda_sparse } else { 0 };
                assert_eq!(b.host_sparse, expected, "n_ctx 1M/chunk {chunk}/backend {backend:?} host_sparse");
                if backend == HostSparseBackend::Cuda {
                    let base = breakdown_backend(&target_config(1_048_576), chunk, HostSparseBackend::None);
                    assert_eq!(b.device_only, base.device_only + cuda_sparse, "CUDA 1M device_only includes host_sparse");
                }
            }
        }
    }

    #[test]
    fn relaxed_admission_preserves_each_explicit_limit() {
        for (key, expected) in [("STRATA_NEMO_PRESSURE_SOME_MAX", (5., 10.)),
                                ("STRATA_NEMO_PRESSURE_FULL_MAX", (10., 5.))] {
            let mut p = PressurePolicy::from_env_with(|k| (k == key).then(|| "5".into()));
            p.relax_defaults(10.);
            assert_eq!((p.some_avg10_max, p.full_avg10_max), expected);
        }
    }

    #[test]
    fn runtime_reserve_excludes_unused_allocations_and_sizes_verify_for_block_width() {
        let env = |pairs: &'static [(&'static str, &'static str)]| move |k: &str| {
            pairs.iter().find(|(key, _)| *key == k).map(|(_, v)| (*v).to_string())
        };
        let base = &[("STRATA_NEMO_FAST", "1"), ("STRATA_DS_GPU", "1"), ("STRATA_DS_BACKEND", "vulkan")][..];
        let no_draft = ReserveOptions::from_env_runtime_with(512, false, env(base), false);
        assert_eq!(no_draft.draft_bytes, 0);
        assert_eq!(no_draft.max_verify_nt, 0);
        assert_eq!(no_draft.host_sparse_backend, HostSparseBackend::None,
            "Vulkan host sparse is only reserved when explicitly requested");
        let cfg = target_config(180_000);
        let b = reserve_breakdown(&cfg, &no_draft);
        assert_eq!(b.draft, 0);
        assert_eq!(b.verify_snap, 0);
        assert_eq!(b.host_sparse, 0);
        assert!(b.total > b.device_kv + b.host_kv, "other runtime terms remain reserved");
        // Device K/V is f16 on the long Vulkan path and half the f32 host cache reserve.
        assert_eq!(b.device_kv * 2, b.host_kv);
        let block2 = &[("STRATA_NEMO_FAST", "1"), ("STRATA_DS_GPU", "1"), ("STRATA_DS_BACKEND", "vulkan"),
            ("STRATA_DFLASH_BLOCK", "2")][..];
        let d2 = ReserveOptions::from_env_runtime_with(512, true, env(block2), false);
        assert_eq!(d2.max_verify_nt, 2);
        assert_eq!(d2.draft_bytes, DRAFT_ALLOWANCE);
        let cfg_short = target_config(4096);
        let v2 = reserve_breakdown(&cfg_short, &d2).verify_snap;
        let d16 = ReserveOptions::from_env_runtime_with(512, true, env(base), false);
        assert_eq!(d16.max_verify_nt, 4);
        let replay = ReserveOptions::from_env_runtime_with(512, true,
            |k| (k == "STRATA_NEMO_VERIFY_REPLAY").then(|| "1".into()), false);
        assert_eq!(replay.max_verify_nt, 16);
        assert!(reserve_breakdown(&cfg_short, &replay).verify_snap > reserve_breakdown(&cfg_short, &d16).verify_snap);
        let v4 = reserve_breakdown(&cfg_short, &d16).verify_snap;
        assert!(v2 > 0 && v4 > v2 && v4 < 4 * v2, "verify reserve grows with actual width");
        let dcopy = ReserveOptions::from_env_runtime_with(512, true, env(&[
            ("STRATA_NEMO_FAST", "1"), ("STRATA_DS_GPU", "1"), ("STRATA_DS_BACKEND", "vulkan"),
            ("STRATA_DFLASH_BLOCK", "2"), ("STRATA_DFLASH_COPY_MIN", "1")][..]), false);
        assert_eq!(dcopy.max_verify_nt, 4, "copy_min forces at least four rows");
        let spec = ReserveOptions::from_env_runtime_mtp_spec(512, false, false, 8);
        assert_eq!(spec.max_verify_nt, 8);
        assert_eq!(spec.draft_bytes, 0);
        assert!(reserve_breakdown(&cfg_short, &spec).verify_snap > reserve_breakdown(&cfg_short, &d2).verify_snap);
        let spec_draft = ReserveOptions::from_env_runtime_mtp_spec(512, true, false, 8);
        assert_eq!(spec_draft.max_verify_nt, 8);
        assert_eq!(spec_draft.draft_bytes, DRAFT_ALLOWANCE);
        let q4_draft = ReserveOptions::from_env_runtime_with(1024, true, |k| match k {
            "STRATA_DFLASH_Q4" => Some("1".into()),
            "STRATA_DFLASH_BLOCK" => Some("2".into()),
            "STRATA_DFLASH_LOOKUP" => Some("1".into()),
            _ => None,
        }, false);
        assert_eq!(q4_draft.draft_bytes, DRAFT_Q4_ALLOWANCE);
        assert_eq!(q4_draft.max_verify_nt, MAX_VERIFY_NT);
        let spec_cap = ReserveOptions::from_env_runtime_mtp_spec(512, false, false, 99);
        assert_eq!(spec_cap.max_verify_nt, MAX_VERIFY_NT);
        // Explicit host-sparse reservation restores the defensive Vulkan allowance.
        let hs = ReserveOptions::from_env_runtime_with(512, false, env(&[
            ("STRATA_NEMO_FAST", "1"), ("STRATA_DS_GPU", "1"), ("STRATA_DS_BACKEND", "vulkan"),
            ("STRATA_NEMO_HOST_SPARSE", "1")][..]), false);
        assert_eq!(hs.host_sparse_backend, HostSparseBackend::Vulkan);
        assert!(reserve_breakdown(&cfg, &hs).host_sparse > 0);
        // Disabling f16 keeps the conservative f32 device K/V reserve.
        let f32kv = ReserveOptions::from_env_runtime_with(512, false, env(&[
            ("STRATA_NEMO_FAST", "1"), ("STRATA_DS_GPU", "1"), ("STRATA_DS_BACKEND", "vulkan"),
            ("STRATA_NEMO_F16_KV", "0")][..]), false);
        assert!(!f32kv.f16_device_kv);
        assert_eq!(reserve_breakdown(&cfg, &f32kv).device_kv, reserve_breakdown(&cfg, &no_draft).host_kv);
    }

    #[test]
    fn releasing_host_kv_removes_host_terms_from_total_and_planned_path() {
        let cfg = target_config(180_000);
        let mut b = reserve_breakdown(&cfg, &ReserveOptions { f16_device_kv: true, ..ReserveOptions::default() });
        let device_only = b.device_only;
        let released = b.host_kv + b.host_kv_growth;
        let total = b.total;
        b.release_host_kv();
        assert_eq!(b.host_kv, 0);
        assert_eq!(b.host_kv_growth, 0);
        assert_eq!(b.total, total - released);
        assert_eq!(b.device_only, device_only, "host-only terms were already excluded from device_only");
        // Planned long path consumes f16 device K/V and sparse work; dense fallback restores f32.
        let width = (2 * 256 + 128) * 8; // eight attention layers, one component
        let long = plan_device_path(&cfg, &b, true, true, |_| Ok(())).unwrap();
        assert!(long.device_sparse && !long.dense_fallback);
        assert_eq!(long.consumed, cfg.n_ctx * width * 2 + b.sparse_work);
        assert_eq!(long.reserve, b.total);
        let dense = plan_device_path(&cfg, &b, true, true, |_| Ok(())).unwrap();
        assert!(dense.device_sparse);
        let dense_fallback = plan_device_path(&cfg, &b, false, true, |_| Ok(())).unwrap();
        assert!(!dense_fallback.device_sparse);
        let dense_kv = DENSE_KV_ROWS * width * 4;
        assert_eq!(dense_fallback.consumed, dense_kv, "dense path stays f32 even when f16 is enabled");
        assert_eq!(dense_fallback.reserve, b.total - cfg.n_ctx * width * 2 + dense_kv - b.sparse_work);
    }

    #[test]
    fn host_sparse_backend_gates_env_preconditions_and_hip() {
        let env = |pairs: &'static [(&'static str, &'static str)]| move |k: &str| {
            pairs.iter().find(|(key, _)| *key == k).map(|(_, v)| (*v).to_string())
        };
        let backend = |pairs: &'static [(&'static str, &'static str)], cuda: bool| {
            ReserveOptions::from_env_with(1024, env(pairs), cuda).host_sparse_backend
        };
        let fast_gpu = &[("STRATA_NEMO_FAST", "1"), ("STRATA_DS_GPU", "1")][..];
        // Explicit backend cases.
        assert_eq!(backend(&[("STRATA_NEMO_FAST", "1"), ("STRATA_DS_GPU", "1"), ("STRATA_DS_BACKEND", "vulkan")], false), HostSparseBackend::Vulkan);
        assert_eq!(backend(&[("STRATA_NEMO_FAST", "1"), ("STRATA_DS_GPU", "1"), ("STRATA_DS_BACKEND", "cuda")], false), HostSparseBackend::Cuda);
        assert_eq!(backend(&[("STRATA_NEMO_FAST", "1"), ("STRATA_DS_GPU", "1"), ("STRATA_DS_BACKEND", "hip")], false), HostSparseBackend::None);
        assert_eq!(backend(&[("STRATA_NEMO_FAST", "1"), ("STRATA_DS_GPU", "1"), ("STRATA_DS_BACKEND", "unknown")], false), HostSparseBackend::None);
        // Unset backend matches backend::open(None): CUDA if the probe finds devices, else Vulkan.
        assert_eq!(backend(&[("STRATA_NEMO_FAST", "1"), ("STRATA_DS_GPU", "1")], true), HostSparseBackend::Cuda);
        assert_eq!(backend(&[("STRATA_NEMO_FAST", "1"), ("STRATA_DS_GPU", "1")], false), HostSparseBackend::Vulkan);
        // Reachability preconditions: GPU disabled or fast host sparse gate unset charge 0.
        assert_eq!(backend(&[("STRATA_NEMO_FAST", "1"), ("STRATA_DS_GPU", "0")], true), HostSparseBackend::None);
        assert_eq!(backend(&[("STRATA_DS_GPU", "1"), ("STRATA_DS_BACKEND", "cuda")], true), HostSparseBackend::None);
        assert_eq!(backend(&[("STRATA_NEMO_FAST", "0"), ("STRATA_DS_GPU", "1"), ("STRATA_DS_BACKEND", "vulkan")], false), HostSparseBackend::None);
        // GPU unset is treated as not explicitly disabled (gpu_defaults may set it before opening).
        assert_eq!(backend(&[("STRATA_NEMO_FAST", "1"), ("STRATA_DS_BACKEND", "vulkan")], false), HostSparseBackend::Vulkan);
        assert_eq!(backend(fast_gpu, false), HostSparseBackend::Vulkan);
    }

    fn breakdown_backend(cfg: &NemoConfig, chunk: usize, host_sparse_backend: HostSparseBackend) -> ReserveBreakdown {
        reserve_breakdown(cfg, &ReserveOptions { chunk, host_sparse_backend, ..ReserveOptions::default() })
    }

    #[test]
    fn device_path_falls_back_to_dense_when_long_sparse_is_refused() {
        let cfg = target_config(180_000);
        // chunk 2048 keeps both the device sparse workspace and the Vulkan host sparse allowance
        // in the breakdown, so the dense-fallback path reserve can be checked for both removals.
        let breakdown = breakdown_backend(&cfg, 2048, HostSparseBackend::Vulkan);
        assert!(breakdown.sparse_work > 0 && breakdown.host_sparse > 0);
        let width_bytes = (2 * 256 + 128) * 4 * 8; // f32 rows across attention layers
        let long_kv = 180_000 * width_bytes;
        let dense_kv = DENSE_KV_ROWS * width_bytes;

        // Long path admitted: keeps the configured long K/V and sparse workspace reserve.
        let long = plan_device_path(&cfg, &breakdown, true, false, |_| Ok(())).unwrap();
        assert!(!long.dense_fallback && long.device_sparse && long.rows == 180_000);
        assert_eq!(long.reserve, breakdown.total);
        assert_eq!(long.consumed, long_kv + breakdown.sparse_work);
        assert_eq!(long.reserve - long.consumed, breakdown.total - long_kv - breakdown.sparse_work);
        assert!(breakdown.host_sparse > 0, "long path keeps the reachable host sparse allowance");

        // Long path refused, dense fallback admitted: shrinks K/V and drops the unreachable
        // sparse/host-sparse allowances from the path reserve (the dense fallback has no
        // device sparse workspace, so the host GPU sparse gate cannot run).
        let dense_reserve = breakdown.total - long_kv + dense_kv - breakdown.sparse_work - breakdown.host_sparse;
        let mut calls = 0;
        let dense = plan_device_path(&cfg, &breakdown, true, false, |reserve| {
            calls += 1;
            if calls == 1 {
                assert_eq!(reserve, breakdown.total);
                Err(AdmissionFailure::PressureSome(6.0))
            } else {
                assert_eq!(reserve, dense_reserve);
                Ok(())
            }
        }).unwrap();
        assert!(dense.dense_fallback && !dense.device_sparse && dense.rows == DENSE_KV_ROWS);
        assert_eq!(dense.consumed, dense_kv);
        assert_eq!(dense.reserve, dense_reserve);
        assert_eq!(dense.reserve - dense.consumed, breakdown.total - long_kv - breakdown.sparse_work - breakdown.host_sparse,
            "unused sparse_work and host_sparse are excluded from the dense-fallback reserved_left");
        assert!(dense.reserve - dense.consumed < breakdown.total - long_kv);
        assert!(dense.reserve < long.reserve);

        // Both paths refused: caller must fall back to the host path rather than allocate.
        let both = plan_device_path(&cfg, &breakdown, true, false, |_| Err(AdmissionFailure::Headroom {
            available: 0, pinned: 0, reserve: 1, need: 0,
        }));
        assert!(both.is_err());

        // No long path requested: only one dense admission check, never a "fallback" transition.
        let mut dense_calls = 0;
        let mut seen = 0usize;
        let dense_only = plan_device_path(&cfg, &breakdown, false, false, |reserve| {
            dense_calls += 1;
            seen = reserve;
            Ok(())
        }).unwrap();
        assert_eq!(dense_calls, 1);
        assert_eq!(seen, dense_reserve);
        assert_eq!(dense_only.rows, DENSE_KV_ROWS);
        assert!(!dense_only.dense_fallback && !dense_only.device_sparse);
        assert_eq!(dense_only.consumed, dense_kv);

        // Trained context beyond the sparse window already plans the dense device path with no
        // sparse allowances charged or consumed.
        let trained = target_config(1_048_576);
        let trained_breakdown = reserve_breakdown(&trained, &ReserveOptions::default());
        assert_eq!(trained_breakdown.sparse_work, 0);
        assert_eq!(trained_breakdown.host_sparse, 0);
        let dense_trained = plan_device_path(&trained, &trained_breakdown, false, false, |_| Ok(())).unwrap();
        assert_eq!(dense_trained.rows, DENSE_KV_ROWS);
        assert_eq!(dense_trained.reserve, trained_breakdown.total);
        assert_eq!(dense_trained.consumed, trained_breakdown.device_kv);
        assert_eq!(dense_trained.reserve - dense_trained.consumed,
            trained_breakdown.total - dense_kv);

        // n_ctx > DEVICE_SPARSE_MAX_CTX with the long path requested (callers guard this) still
        // only consumes the dense K/V; no sparse allowance is charged for it.
        let over = target_config(300_000);
        let over_breakdown = reserve_breakdown(&over, &ReserveOptions::default());
        assert_eq!(over_breakdown.sparse_work, 0);
        assert_eq!(over_breakdown.host_sparse, 0);
        let dense_over = plan_device_path(&over, &over_breakdown, false, false, |_| Ok(())).unwrap();
        assert_eq!(dense_over.rows, DENSE_KV_ROWS);
        assert_eq!(dense_over.consumed, over_breakdown.device_kv);
        assert_eq!(dense_over.reserve - dense_over.consumed, over_breakdown.total - dense_kv);

        // Non-sparse contexts pay neither sparse allowance.
        let short = target_config(1024);
        let short_breakdown = reserve_breakdown(&short, &ReserveOptions::default());
        assert_eq!(short_breakdown.sparse_work, 0);
        assert_eq!(short_breakdown.host_sparse, 0);
        let short_plan = plan_device_path(&short, &short_breakdown, false, false, |_| Ok(())).unwrap();
        assert_eq!(short_plan.consumed, short_breakdown.device_kv);
        assert_eq!(short_plan.reserve, short_breakdown.total);
    }

    #[test]
    fn reserve_for_string_api_covers_target_shape() {
        let r = reserve_for_ctx(180_000, 512);
        let exact = reserve_breakdown(&target_config(180_000), &ReserveOptions { chunk: 512, ..ReserveOptions::from_env(512) }).total;
        assert_eq!(r, exact);
        // The fallback covers the old KV + 5 GiB + staging formula plus the new state/scratch/draft/pressure terms.
        assert!(r > 180_000 * (2 * 256 + 128) * 4 * 8 + 5 * GIB);
        let d = device_reserve_for_ctx(180_000, 512);
        assert!(d > 0 && d < r, "device-only target reserve is a host-excluded subset of the full reserve");
    }

    #[test]
    fn admission_tracker_applies_hysteresis_and_recovers_after_refusal() {
        let policy = PressurePolicy::default();
        let reserve = 8 * GIB;
        let need = GIB;
        let mut tracker = AdmissionTracker::new(policy);
        // A clean sample is admitted with normal thresholds.
        let clean = sample(64 * 1024);
        assert!(tracker.observe_sample(Some(&clean), 0, 0, reserve, need).is_ok());
        assert_eq!((tracker.refusals(), tracker.recoveries()), (0, 0));
        // Pressure above the normal threshold refuses, entering recovery mode.
        let mut spike = sample(64 * 1024);
        spike.psi_some_avg10 = Some(5.5);
        assert!(matches!(tracker.observe_sample(Some(&spike), 0, 0, reserve, need), Err(AdmissionFailure::PressureSome(_))));
        assert!(tracker.recovering() && tracker.refusals() == 1);
        // A borderline sample below the normal threshold still fails the stricter recovery threshold.
        let mut borderline = sample(64 * 1024);
        borderline.psi_some_avg10 = Some(5.0);
        assert!(matches!(tracker.observe_sample(Some(&borderline), 0, 0, reserve, need), Err(AdmissionFailure::PressureSome(_))));
        // Recovery also requires the extra recovery headroom.
        let mut tight = sample(64 * 1024);
        let available = reserve + need + RECOVERY_HEADROOM - MIB;
        tight.available = available;
        assert!(matches!(tracker.observe_sample(Some(&tight), 0, 0, reserve, need), Err(AdmissionFailure::Headroom { .. })));
        let mut recovered = sample(64 * 1024);
        recovered.available = reserve + need + RECOVERY_HEADROOM;
        assert!(tracker.observe_sample(Some(&recovered), 0, 0, reserve, need).is_ok());
        assert_eq!((tracker.refusals(), tracker.recoveries()), (0, 1));
        // Once recovered, normal thresholds apply again.
        let mut normal_edge = sample(64 * 1024);
        normal_edge.psi_some_avg10 = Some(5.0);
        assert!(tracker.observe_sample(Some(&normal_edge), 0, 0, reserve, need).is_ok());
    }

    #[test]
    fn admission_tracker_rejects_sustained_churn_and_recovers_after_quiet_interval() {
        let policy = PressurePolicy::default();
        let reserve = GIB;
        let mut tracker = AdmissionTracker::new(policy);
        let t0 = Instant::now();
        let first = sample(64 * 1024);
        assert!(tracker.observe_sample_at(Some(&first), 0, 0, reserve, 0, t0).is_ok());
        let bump = (32 * MIB / swap_page_bytes()) as u64 + 1;
        let mut churn = sample(64 * 1024);
        churn.swap_in_pages = Some(100 + bump);
        // First churn refusal: the accepted baseline (100) is not advanced.
        assert!(matches!(tracker.observe_sample_at(Some(&churn), 0, 0, reserve, 0, t0 + Duration::from_millis(1)), Err(AdmissionFailure::SwapChurn(_))));
        assert_eq!(tracker.last_swap, Some((100, 100)));
        // Repeating the refused counters inside the quiet window still fails against the baseline.
        assert!(matches!(tracker.observe_sample_at(Some(&churn), 0, 0, reserve, 0, t0 + Duration::from_millis(5)), Err(AdmissionFailure::SwapChurn(_))));
        // Sustained churn (counters keep advancing) keeps failing even after the quiet window.
        let mut more = churn;
        more.swap_in_pages = Some(100 + 2 * bump);
        let after = t0 + Duration::from_millis(RECOVERY_POLL_MS + 10);
        assert!(matches!(tracker.observe_sample_at(Some(&more), 0, 0, reserve, 0, after), Err(AdmissionFailure::SwapChurn(_))));
        assert_eq!(tracker.last_swap, Some((100, 100)), "baseline must not advance on refusal");
        // A genuinely quiet interval (same counters for >= RECOVERY_POLL_MS) recovers and commits the baseline.
        let quiet = more;
        let quiet_at = after + Duration::from_millis(RECOVERY_POLL_MS);
        assert!(tracker.observe_sample_at(Some(&quiet), 0, 0, reserve, 0, quiet_at).is_ok());
        assert_eq!(tracker.recoveries(), 1);
        assert_eq!(tracker.last_swap, quiet.swap_in_pages.zip(quiet.swap_out_pages));
        // Subsequent churn is measured from the new baseline, not from load start: a half-bump
        // delta passes against the committed baseline (it would fail against the old one).
        let mut later = quiet;
        later.swap_out_pages = Some(100 + bump / 2);
        assert!(tracker.observe_sample_at(Some(&later), 0, 0, reserve, 0, quiet_at + Duration::from_millis(1)).is_ok());
        let mut again = later;
        again.swap_out_pages = Some(100 + bump / 2 + bump);
        assert!(matches!(tracker.observe_sample_at(Some(&again), 0, 0, reserve, 0, quiet_at + Duration::from_millis(2)), Err(AdmissionFailure::SwapChurn(_))));
    }

    #[test]
    fn admission_tracker_high_frequency_unchanged_counters_recover_after_quiet_window() {
        let policy = PressurePolicy::default();
        let reserve = GIB;
        let mut tracker = AdmissionTracker::new(policy);
        let t0 = Instant::now();
        let first = sample(64 * 1024);
        assert!(tracker.observe_sample_at(Some(&first), 0, 0, reserve, 0, t0).is_ok());
        let bump = (32 * MIB / swap_page_bytes()) as u64 + 1;
        let mut churn = sample(64 * 1024);
        churn.swap_in_pages = Some(100 + bump);
        let refused_at = t0 + Duration::from_millis(1);
        assert!(matches!(tracker.observe_sample_at(Some(&churn), 0, 0, reserve, 0, refused_at), Err(AdmissionFailure::SwapChurn(_))));
        // Poll far faster than the 25 ms quiet window with unchanged counters: each refusal must
        // keep the original refused_at, so the quiet window still elapses.
        for ms in [2u64, 4, 8, 12, 16, 20, 25] {
            let at = t0 + Duration::from_millis(ms);
            assert!(matches!(tracker.observe_sample_at(Some(&churn), 0, 0, reserve, 0, at), Err(AdmissionFailure::SwapChurn(_))),
                "still inside quiet window at +{ms}ms");
        }
        let recover_at = refused_at + Duration::from_millis(RECOVERY_POLL_MS);
        assert!(tracker.observe_sample_at(Some(&churn), 0, 0, reserve, 0, recover_at).is_ok(),
            "unchanged counters for RECOVERY_POLL_MS from the first refusal must recover despite frequent polling");
        assert_eq!(tracker.recoveries(), 1);
        assert_eq!(tracker.last_swap, churn.swap_in_pages.zip(churn.swap_out_pages));
    }

    #[test]
    fn admission_tracker_sustained_changed_churn_keeps_failing_after_quiet_window() {
        let policy = PressurePolicy::default();
        let reserve = GIB;
        let mut tracker = AdmissionTracker::new(policy);
        let t0 = Instant::now();
        let first = sample(64 * 1024);
        assert!(tracker.observe_sample_at(Some(&first), 0, 0, reserve, 0, t0).is_ok());
        let bump = (32 * MIB / swap_page_bytes()) as u64 + 1;
        for step in 1..=4u64 {
            let mut s = sample(64 * 1024);
            s.swap_in_pages = Some(100 + step * bump);
            let at = t0 + Duration::from_millis(step * (RECOVERY_POLL_MS + 10));
            assert!(matches!(tracker.observe_sample_at(Some(&s), 0, 0, reserve, 0, at), Err(AdmissionFailure::SwapChurn(_))),
                "changing churn counters at step {step} must keep failing even past the window");
            assert_eq!(tracker.last_swap, Some((100, 100)), "accepted baseline must not advance on churn refusals");
        }
        assert_eq!(tracker.recoveries(), 0);
    }

    #[test]
    fn admission_tracker_non_churn_refusal_does_not_forgive_swap_churn() {
        let policy = PressurePolicy::default();
        let reserve = GIB;
        let mut tracker = AdmissionTracker::new(policy);
        let t0 = Instant::now();
        let first = sample(64 * 1024);
        assert!(tracker.observe_sample_at(Some(&first), 0, 0, reserve, 0, t0).is_ok());
        let bump = (32 * MIB / swap_page_bytes()) as u64 + 1;
        // A pressure refusal arrives first while swap counters also advanced past the threshold
        // (admission checks pressure before churn, so the refusal reason is PressureSome).
        let mut pressure = sample(64 * 1024);
        pressure.psi_some_avg10 = Some(5.5);
        pressure.swap_in_pages = Some(100 + bump);
        let t1 = t0 + Duration::from_millis(1);
        assert!(matches!(tracker.observe_sample_at(Some(&pressure), 0, 0, reserve, 0, t1), Err(AdmissionFailure::PressureSome(_))));
        // Once pressure clears, the same swap counters held for longer than the quiet window
        // must still be measured against the accepted baseline, not forgiven by quiet_recovery.
        let mut quiet = sample(64 * 1024);
        quiet.swap_in_pages = Some(100 + bump);
        let after = t1 + Duration::from_millis(RECOVERY_POLL_MS + 10);
        assert!(matches!(tracker.observe_sample_at(Some(&quiet), 0, 0, reserve, 0, after), Err(AdmissionFailure::SwapChurn(_))),
            "non-churn refusal followed by quiet counters must still compare against last_swap");
        assert_eq!(tracker.last_swap, Some((100, 100)));
        assert_eq!(tracker.recoveries(), 0);
    }

    #[test]
    fn admission_tracker_non_churn_to_churn_transition_restarts_quiet_window() {
        let policy = PressurePolicy::default();
        let reserve = GIB;
        let mut tracker = AdmissionTracker::new(policy);
        let t0 = Instant::now();
        let first = sample(64 * 1024);
        assert!(tracker.observe_sample_at(Some(&first), 0, 0, reserve, 0, t0).is_ok());
        let bump = (32 * MIB / swap_page_bytes()) as u64 + 1;
        // t1: pressure refusal (non-churn) while swap counters already advanced.
        let mut pressure = sample(64 * 1024);
        pressure.psi_some_avg10 = Some(5.5);
        pressure.swap_in_pages = Some(100 + bump);
        let t1 = t0 + Duration::from_millis(1);
        assert!(matches!(tracker.observe_sample_at(Some(&pressure), 0, 0, reserve, 0, t1), Err(AdmissionFailure::PressureSome(_))));
        assert!(!tracker.refused_churn);
        // t2: pressure clears; the same swap counters are refused for SwapChurn. The quiet
        // window must start at this first churn refusal, not at t1.
        let mut quiet_counters = sample(64 * 1024);
        quiet_counters.swap_in_pages = Some(100 + bump);
        let t2 = t1 + Duration::from_millis(5);
        assert!(matches!(tracker.observe_sample_at(Some(&quiet_counters), 0, 0, reserve, 0, t2), Err(AdmissionFailure::SwapChurn(_))));
        assert!(tracker.refused_churn);
        assert_eq!(tracker.refused_at, Some(t2), "quiet clock must restart at first churn refusal");
        assert_eq!(tracker.refused_swap, Some((100 + bump, 100)));
        // t3: more than RECOVERY_POLL_MS after t1, but less than that after t2, must still fail.
        let t3 = t1 + Duration::from_millis(RECOVERY_POLL_MS + 2);
        assert!(t3.saturating_duration_since(t2) < Duration::from_millis(RECOVERY_POLL_MS));
        assert!(matches!(tracker.observe_sample_at(Some(&quiet_counters), 0, 0, reserve, 0, t3), Err(AdmissionFailure::SwapChurn(_))));
        // t4: RECOVERY_POLL_MS after t2 recovers and commits the baseline.
        let t4 = t2 + Duration::from_millis(RECOVERY_POLL_MS);
        assert!(tracker.observe_sample_at(Some(&quiet_counters), 0, 0, reserve, 0, t4).is_ok());
        assert_eq!(tracker.recoveries(), 1);
        assert_eq!(tracker.last_swap, Some((100 + bump, 100)));
    }

    #[test]
    fn admission_tracker_clear_recovery_resets_hysteresis_and_keeps_swap_baseline() {
        let policy = PressurePolicy::default();
        let reserve = 8 * GIB;
        let need = GIB;
        let mut tracker = AdmissionTracker::new(policy);
        let t0 = Instant::now();
        let clean = sample(64 * 1024);
        assert!(tracker.observe_sample_at(Some(&clean), 0, 0, reserve, need, t0).is_ok());
        assert_eq!(tracker.last_swap, Some((100, 100)));
        // Long-path refusal enters recovery with stricter thresholds.
        let mut spike = sample(64 * 1024);
        spike.psi_some_avg10 = Some(5.5);
        let t1 = t0 + Duration::from_millis(1);
        assert!(matches!(tracker.observe_sample_at(Some(&spike), 0, 0, reserve, need, t1), Err(AdmissionFailure::PressureSome(_))));
        assert!(tracker.refusals() == 1);
        // A dense sample accepted only at normal thresholds/headroom still fails before clearing
        // recovery state: pressure 5.0 fails the 0.8x hysteresis, and available reserve+need+1MiB
        // fails the +256 MiB recovery headroom.
        let mut dense = sample(64 * 1024);
        dense.psi_some_avg10 = Some(5.0);
        dense.available = reserve + need + MIB;
        let t2 = t1 + Duration::from_millis(1);
        assert!(matches!(tracker.observe_sample_at(Some(&dense), 0, 0, reserve, need, t2), Err(AdmissionFailure::PressureSome(_))));
        tracker.clear_recovery();
        assert_eq!((tracker.refusals(), tracker.refused_churn), (0, false));
        assert_eq!(tracker.refused_at, None);
        assert_eq!(tracker.last_swap, Some((100, 100)), "clear_recovery keeps the accepted swap baseline");
        // The retained baseline still detects churn in the alternative dense decision.
        let bump = (32 * MIB / swap_page_bytes()) as u64 + 1;
        let mut churned = dense;
        churned.swap_in_pages = Some(100 + bump);
        let t3 = t2 + Duration::from_millis(1);
        assert!(matches!(tracker.observe_sample_at(Some(&churned), 0, 0, reserve, need, t3), Err(AdmissionFailure::SwapChurn(_))));
        tracker.clear_recovery();
        // With fresh recovery state the dense sample passes at normal thresholds and without the
        // +256 MiB recovery headroom, and the accepted swap baseline advances on success.
        assert!(tracker.observe_sample_at(Some(&dense), 0, 0, reserve, need, t3).is_ok());
        assert_eq!(tracker.recoveries(), 0, "cleared recovery does not count as a recovery");
    }

    #[test]
    fn dense_fallback_after_long_refusal_gets_independent_recovery_state_sharing_baseline() {
        let cfg = target_config(180_000);
        let breakdown = breakdown_backend(&cfg, 2048, HostSparseBackend::Vulkan);
        let policy = PressurePolicy::default();
        let mut tracker = AdmissionTracker::new(policy);
        let t0 = Instant::now();
        let first = sample(64 * 1024);
        assert!(tracker.observe_sample_at(Some(&first), 0, 0, breakdown.total, 0, t0).is_ok());
        assert_eq!(tracker.last_swap, Some((100, 100)));
        let mut calls = 0usize;
        let plan = plan_device_path(&cfg, &breakdown, true, false, |reserve| {
            calls += 1;
            if calls == 2 { tracker.clear_recovery(); }
            // Long path sees pressure 5.5 (refused). Dense fallback sees pressure 5.0 and only
            // 1 MiB headroom past its reserve: both would fail inherited hysteresis/+256 MiB,
            // but pass after clear_recovery with normal thresholds and no extra recovery headroom.
            let mut s = sample(64 * 1024);
            s.psi_some_avg10 = Some(if calls == 1 { 5.5 } else { 5.0 });
            if calls == 2 { s.available = reserve + MIB; }
            let now = t0 + Duration::from_millis(calls as u64);
            tracker.observe_sample_at(Some(&s), 0, 0, reserve, 0, now).map(|_| ())
        }).unwrap();
        assert_eq!(calls, 2, "long path then dense fallback");
        assert!(plan.dense_fallback && !plan.device_sparse && plan.rows == DENSE_KV_ROWS);
        assert_eq!(tracker.last_swap, Some((100, 100)), "dense decision shares the accepted swap baseline");
        assert_eq!(tracker.refusals(), 0);
    }

    #[test]
    fn shared_tracker_detects_churn_between_device_path_and_verify_checks() {
        // A fresh tracker per device check never sees churn; sharing one tracker across the
        // build_ndev K/V admission and the verify snapshot admission does.
        let policy = PressurePolicy::default();
        let reserve = 12 * GIB;
        let mut shared = AdmissionTracker::new(policy);
        let t0 = Instant::now();
        let first = sample(64 * 1024);
        assert!(shared.observe_sample_at(Some(&first), 0, 0, reserve, 0, t0).is_ok());
        let bump = (32 * MIB / swap_page_bytes()) as u64 + 1;
        let mut churned = sample(64 * 1024);
        churned.swap_out_pages = Some(100 + bump);
        let t1 = t0 + Duration::from_millis(1);
        assert!(matches!(shared.observe_sample_at(Some(&churned), 0, 0, reserve, 0, t1), Err(AdmissionFailure::SwapChurn(_))));
        // The old `runtime_admission_ok` behaviour: a brand-new tracker has no baseline and accepts.
        let mut fresh = AdmissionTracker::new(policy);
        assert!(fresh.observe_sample_at(Some(&churned), 0, 0, reserve, 0, t1).is_ok());
    }

    #[test]
    fn adaptive_chunk_shrinks_near_psi_threshold_without_sleeping() {
        let policy = PressurePolicy::default();
        let mut gate = PreloadGate::new(policy, 8 * GIB, 0, Duration::ZERO);
        let mut s = sample(64 * 1024);
        gate.tracker.observe_sample(Some(&s), 0, 0, 8 * GIB, 0).unwrap();
        assert_eq!(gate.adaptive_chunk_bytes(64 * MIB, 4 * MIB), 64 * MIB, "clean PSI keeps max");
        // psi_some 4.0 is 80% of the 5.0 refusal threshold: shrink to one quarter.
        s.psi_some_avg10 = Some(4.0);
        gate.tracker.observe_sample(Some(&s), 0, 0, 8 * GIB, 0).unwrap();
        assert_eq!(gate.adaptive_chunk_bytes(64 * MIB, 4 * MIB), 16 * MIB);
        assert_eq!(gate.adaptive_chunk_bytes(8 * MIB, 4 * MIB), 4 * MIB, "minimum respected");
        // psi_full near its 2.0 threshold also shrinks.
        s.psi_some_avg10 = Some(0.0);
        s.psi_full_avg10 = Some(1.6);
        gate.tracker.observe_sample(Some(&s), 0, 0, 8 * GIB, 0).unwrap();
        assert_eq!(gate.adaptive_chunk_bytes(64 * MIB, 4 * MIB), 16 * MIB);
        // Pure helper: below 75% keeps the chunk, min cannot exceed chunk.
        assert_eq!(psi_paced_chunk(64, 4, Some(&sample(64 * 1024)), &policy), 64);
        assert_eq!(psi_paced_chunk(3, 4, Some(&s), &policy), 3);
    }

    #[test]
    fn missing_psi_and_swap_telemetry_relax_via_env_flags() {
        let strict = PressurePolicy::default();
        let mut s = sample(64 * 1024);
        s.psi_some_avg10 = None;
        s.psi_full_avg10 = None;
        s.swap_in_pages = None;
        s.swap_out_pages = None;
        assert_eq!(admit(Some(&s), None, &strict, 0, GIB, 0), Err(AdmissionFailure::NoPressureTelemetry));
        let relaxed = PressurePolicy::from_env_with(|k| match k {
            "STRATA_NEMO_REQUIRE_PSI" => Some("0".into()),
            "STRATA_NEMO_REQUIRE_SWAP_IO" => Some("0".into()),
            _ => None,
        });
        assert_eq!(admit(Some(&s), None, &relaxed, 0, GIB, 0), Ok(()));
        // Only swap telemetry missing: strict PSI passes, then missing swap counters fail closed.
        s.psi_some_avg10 = Some(0.0);
        s.psi_full_avg10 = Some(0.0);
        assert_eq!(admit(Some(&s), None, &strict, 0, GIB, 0), Err(AdmissionFailure::NoSwapTelemetry));
    }

    #[test]
    fn bounded_retry_recovers_and_never_sleeps_after_last_attempt() {
        let mut calls = 0;
        let mut sleeps = vec![];
        let ok = retry_bounded(
            || { calls += 1; if calls < 3 { Err(AdmissionFailure::NoTelemetry) } else { Ok(7) } },
            Duration::from_millis(100), Duration::from_millis(25), |d| sleeps.push(d),
        );
        assert_eq!(ok, Ok(7));
        assert_eq!(calls, 3);
        assert_eq!(sleeps, vec![Duration::from_millis(25), Duration::from_millis(25)]);

        let mut persistent_calls = 0;
        let mut persistent_sleeps = vec![];
        let refused = retry_bounded::<()>(
            || { persistent_calls += 1; Err(AdmissionFailure::NoTelemetry) },
            Duration::from_millis(50), Duration::from_millis(25), |d| persistent_sleeps.push(d),
        );
        assert_eq!(refused, Err(AdmissionFailure::NoTelemetry));
        assert!(persistent_calls >= 1 && persistent_calls <= 3);
        assert_eq!(persistent_sleeps.len(), persistent_calls - 1, "no sleep after the final attempt");

        let mut zero_calls = 0;
        let mut zero_sleeps = vec![];
        let _ = retry_bounded::<()>(
            || { zero_calls += 1; Err(AdmissionFailure::NoTelemetry) },
            Duration::ZERO, Duration::from_millis(25), |d| zero_sleeps.push(d),
        );
        assert_eq!((zero_calls, zero_sleeps.len()), (1, 0));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn preload_gate_latches_after_exhausting_its_bounded_retry() {
        // A reserve larger than any live MemAvailable forces a deterministic refusal on Linux.
        let mut gate = PreloadGate::new(PressurePolicy::default(), usize::MAX / 2, 0, Duration::ZERO);
        assert!(gate.check(0, 0).is_err());
        assert!(gate.stopped().is_some(), "exhausted gate must latch so callers stop preloading");
        assert!(gate.check(0, 0).is_err(), "latched gate refuses further preloads immediately");
        assert!(gate.tracker().refusals() >= 1);
    }

    #[test]
    fn adaptive_upload_chunk_shrinks_with_headroom_and_respects_bounds() {
        let gb = GIB;
        let max = 64 * MIB;
        let min = 4 * MIB;
        assert_eq!(adaptive_upload_chunk(None, 0, 8 * gb, max, min), max, "no telemetry keeps static max");
        assert_eq!(adaptive_upload_chunk(Some(48 * gb), 0, 8 * gb, max, min), max, "ample headroom uses max");
        // 8 GiB reserve + 0.5 GiB headroom: one sixteenth is 32 MiB, below the 64 MiB cap.
        assert_eq!(adaptive_upload_chunk(Some(8 * gb + 512 * MIB), 0, 8 * gb, max, min), 32 * MIB);
        // Very tight headroom never drops below the requested minimum.
        assert_eq!(adaptive_upload_chunk(Some(8 * gb + MIB), 0, 8 * gb, max, min), min);
        // Pinned bytes reduce headroom like reserve does.
        assert_eq!(adaptive_upload_chunk(Some(8 * gb + 512 * MIB), 256 * MIB, 8 * gb, max, min), 16 * MIB);
        // Degenerate bounds stay coherent.
        assert_eq!(adaptive_upload_chunk(Some(0), 0, 0, 128, 512), 128);
        // PSI pacing shrinks chunks in two steps: half above the soft threshold, quarter near the hard limit.
        let policy = PressurePolicy::default();
        let mut s = sample(64 * 1024);
        assert_eq!(psi_paced_chunk(64 * MIB, 4 * MIB, Some(&s), &policy), 64 * MIB);
        s.psi_some_avg10 = Some(1.5);
        assert_eq!(psi_paced_chunk(64 * MIB, 4 * MIB, Some(&s), &policy), 32 * MIB);
        s.psi_some_avg10 = Some(4.0);
        assert_eq!(psi_paced_chunk(64 * MIB, 4 * MIB, Some(&s), &policy), 16 * MIB);
        s.psi_some_avg10 = Some(4.0);
        assert_eq!(psi_paced_chunk(8 * MIB, 4 * MIB, Some(&s), &policy), 4 * MIB, "never below min");
    }
}
