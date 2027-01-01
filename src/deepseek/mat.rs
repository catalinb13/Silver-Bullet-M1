//! Quantised matrix view over the GGUF mmap with an f32 matvec (slow reference path).
use crate::gguf::{Gguf, TensorInfo};
use crate::quant::{GgmlType, dequant_row};
use rayon::prelude::*;
use std::sync::{LazyLock, Mutex};

/// Optional GPU offload of the non-expert matvecs (STRATA_DS_GPU=1). Weights stay resident in VRAM; the activation is
/// copied up and the result down per call, so everything else in the forward stays the CPU reference code.
/// STRATA_DS_BACKEND (cuda or vulkan; unset: CUDA if it loads, else Vulkan) and STRATA_DS_DEVICES (such as 0,1) pick the GPUs; with several,
/// the weights fill them in order and the expert budget is divided in proportion to free VRAM.
pub(crate) mod dev {
    thread_local! {
        pub(crate) static REPLAY_FUSE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
        pub(crate) static REPLAY_CONV: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    }
    mod prefill_chain { include!("prefill_chain.rs"); }
    use super::*;
    use crate::backend::{Backend, Buf, GpuTensor};
    use crate::weights::Tensor;
    /// Scratch slot for experts that missed the VRAM cache: copied up per use, so the CPU never dequantises them.
    pub const STAGE: usize = 16 << 20;
    pub const STAGED: u32 = u32::MAX;
    /// A slot of `swiglu_chunk`'s streamed experts: three of them, so one uploads while one computes.
    const SLOT: usize = 64 << 20;
    /// Floats in each of the two activation scratch buffers of a GPU.
    pub const SCRATCH: usize = 5_000_000;
    /// Words at the end of each part's `y` scratch that `gemv_many` keeps for its ids.
    const IDS: usize = 1024;
    /// A tensor id holds its GPU in the top 8 bits (so STAGED, GPU 255, is never a real id) and its index there below.
    const SHIFT: u32 = 24;
    /// Holes in a `Part`'s `ts`. A `BTreeSet` so the lowest hole and the tail run are both cheap.
    type FreeTs = std::collections::BTreeSet<usize>;
    pub fn gpu_of(id: u32) -> usize { (id >> SHIFT) as usize }
    pub(crate) struct HostSlot {
        buf: Buf,
        ptr: usize,
        cap: usize,
        signal: Option<crate::backend::HostSignal>,
    }
    /// Upper bound for a cached matrix. Keep offsets aligned like the streaming path.
    fn host_stride(previous: usize, largest: usize) -> usize {
        previous.max(largest.min(HOST_CELL).next_multiple_of(256)).max(256 << 10)
    }
    const HOST_CELL: usize = 2 << 20;
    #[derive(Clone, Copy, Default)]
    struct HostCell { key: usize, len: usize, stamp: u64, layer: usize }
    struct HostCache {
        stride: usize,
        cells: [Vec<HostCell>; 2],
        map: std::collections::HashMap<usize, (usize, usize)>,
        stamp: u64,
    }
    impl HostCache {
        /// Pick an untouched cell for a miss in `layer`, respecting the per-layer fair share:
        /// the current layer's oldest cell first, then the oldest cell of a layer holding more
        /// than `total_cells / active_layers` cells, then the oldest cell anywhere (a working
        /// set may borrow above its share). Free cells (`key == 0`) and cells touched in the
        /// current call (`stamp >= cur`) are never returned.
        fn victim(&self, cur: u64, layer: usize) -> Option<(usize, usize)> {
            let oldest = |pred: &dyn Fn(usize) -> bool| -> Option<(usize, usize)> {
                let mut best: Option<(usize, usize, u64)> = None;
                for si in 0..2 {
                    for (ci, c) in self.cells[si].iter().enumerate() {
                        if c.key == 0 || c.stamp >= cur || !pred(c.layer) { continue; }
                        if best.is_none_or(|(_, _, s)| c.stamp < s) { best = Some((si, ci, c.stamp)); }
                    }
                }
                best.map(|(si, ci, _)| (si, ci))
            };
            if let Some(v) = oldest(&|l| l == layer) { return Some(v); }
            // In steady state almost every miss evicts from its own layer. Only
            // build the donation histogram when that layer has no eligible cell.
            let mut counts: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
            let total_cells: usize = self.cells.iter().map(Vec::len).sum();
            for si in 0..2 {
                for c in &self.cells[si] {
                    if c.key != 0 { *counts.entry(c.layer).or_insert(0) += 1; }
                }
            }
            let active_layers = counts.len() + usize::from(!counts.contains_key(&layer));
            let fair = (total_cells / active_layers.max(1)).max(1);
            if let Some(v) = oldest(&|l| l != layer && counts.get(&l).copied().unwrap_or(0) > fair) { return Some(v); }
            oldest(&|_| true)
        }
    }
    pub(crate) struct HostStage {
        slots: [HostSlot; 2],
        waiter: crate::backend::SignalWaiter,
        next: usize,
        cache: Option<HostCache>,
        pending: Option<crate::backend::HostSignal>,
    }
    impl HostStage {
        // Drain before changing the layout or releasing buffers still referenced by GPU work.
        fn drain_reads(&mut self) -> Option<()> {
            for signal in self.slots.iter_mut().map(|s| &mut s.signal).chain(std::iter::once(&mut self.pending)) {
                if let Some(sig) = signal.as_ref() {
                    (self.waiter)(sig.clone()).ok()?;
                    *signal = None;
                }
            }
            Some(())
        }
    }
    pub(crate) struct Part {
        // Logical slot in Dev::parts. May differ from the physical --device index.
        index: usize,
        pub(crate) be: Box<dyn Backend>, ts: Vec<GpuTensor>, x: Buf, y: Buf, stage: Buf, bytes: usize,
        pub(crate) budget: usize, room: usize, device: usize, hits: u64, fills: u64,
        /// `sections`' scratch: grow-only, reused by every call (an allocation, memset and free a call cost ~0.3 ms
        /// a decode token).
        scr: Mutex<Buf>,
        /// `swiglu_chunk`'s staging slots for streamed experts (3 x `SLOT`), allocated on first use.
        slots: Mutex<Buf>,
        /// Two host-mapped staging slots for direct unified-memory expert fills, plus each slot's last GPU signal.
        host_stage: Mutex<Option<HostStage>>,
        /// Positions in `ts` whose `pin` was dropped: the pool re-pins the same expert over a long run, and without
        /// reuse its `ts` grows by a few entries a token. Sorted so the lowest hole and the tail run are both cheap.
        free_ts: std::collections::BTreeSet<usize>,
        /// Chunks the cached experts are carved from (`upload_expert`), with the bytes used of each; the last one
        /// takes the next expert. Counted whole in `bytes`.
        arena: Vec<(Buf, usize)>,
        /// The chunk dense matrices (`upload_dense`) are carved from. Kept apart from `arena`: `release` frees whole
        /// `arena` chunks, and a dense matrix is never evicted.
        dense: Option<(Buf, usize)>,
    }
    impl Part {
        fn resident_ptr(&self, id: u32) -> Option<u64> {
            if gpu_of(id) != self.index { return None; }
            Some(self.ts.get((id & (1 << SHIFT) - 1) as usize)?.ptr)
        }
    }
    /// Bytes of one `arena` chunk. A HIP allocation rounds up to 2 MiB, so a 1.7 MiB expert matrix allocated on its
    /// own took 2 MiB (a 2.46 MiB one 4 MiB) of VRAM; carved from 64 MiB chunks it takes its size.
    const CHUNK: usize = 64 << 20;
    /// Offset alignment of an expert in its chunk.
    const CHUNK_ALIGN: usize = 256;
    /// Default maximum bytes per preload host-to-device transfer chunk.
    pub const PRELOAD_CHUNK_MAX: usize = 64 << 20;
    /// Maximum bytes queued before a preload sync keeps in-flight transfers bounded.
    pub const PRELOAD_INFLIGHT_MAX: usize = 128 << 20;

    /// Admission request passed to a guarded expert preload before each layer allocation and
    /// each capped upload chunk. Returning `Err` stops before that transfer and leaves the
    /// layer unregistered so it can spill/stage.
    ///
    /// Accounting rule: the layer check requests `need_bytes = layer_bytes` (plus newly allocated
    /// scratch in `transient_bytes`) before allocating the layer device buffers. After those
    /// buffers are allocated the backend is synced so they are reflected in live `MemAvailable`;
    /// each per-chunk check then requests `need_bytes = 0` (preserve the reserve only) and puts
    /// the in-flight asynchronous htod bytes queued since the last sync in `transient_bytes` as a
    /// conservative in-flight guard. Those copied bytes destination-wise overlap the already
    /// admitted/reflected layer buffers, so this can refuse near an exact reserve (for example
    /// when available sits just above reserve + pending); it is kept deliberately because a
    /// lazy-commit backend may not reflect the destination commit until the transfer/sync lands,
    /// and refusing conservatively is safer than risking backend overcommit. An external drop
    /// that takes available below reserve (+ pending) still stops and rolls back the layer, while
    /// a drop merely reflecting the already-admitted layer allocation does not re-charge the full
    /// layer bytes. `max_chunk_bytes` is the effective limit and is at least one expert stride
    /// (one expert is the atomic minimum transfer).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct PreloadRequest {
        pub layer_bytes: usize,
        pub need_bytes: usize,
        pub transient_bytes: usize,
        pub max_chunk_bytes: usize,
    }

    /// Outcome of `Dev::preload_experts_guarded`.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct PreloadOutcome {
        pub experts: usize,
        /// Bytes of expert slices actually registered as resident (`0` on rollback).
        pub uploaded_bytes: usize,
        /// Set when admission or an upload failure stopped preloading before this layer.
        pub stopped: Option<String>,
    }

    /// Stream one stacked expert tensor in bounded, admission-checked chunks. Returns whether the
    /// SoA repack path was used. `chunk_limit` and `inflight` are carried across up/down tensors.
    ///
    /// Coherent accounting rule across backends: the caller allocated the layer device buffers
    /// and synced them (committed) before entering this loop, so per-chunk admission uses
    /// `need_bytes = 0` and only preserves the reserve overhead; bytes from asynchronous htod
    /// chunks queued since the last sync are passed as a conservative in-flight guard
    /// (`transient_bytes`) until a sync (every `inflight_max` bytes, and at layer end) clears it.
    /// This intentionally double-charges the destination buffers already admitted/reflected when
    /// headroom is near the exact reserve, avoiding lazy-commit backend overcommit. Because one expert
    /// is the atomic minimum transfer, the effective chunk limit is `max(chunk_limit, stride)`:
    /// `max_chunk_bytes` advertises that effective limit to admission/PSI and the stored
    /// `chunk_limit` never drops below `stride`, so a stride above a caller-returned adaptive
    /// limit is accounted rather than silently exceeded. Every copied source chunk is `cold`ed
    /// immediately, so an error/rollback leaves no touched page-cache pages warm.
    enum UploadErr { Fail(String), E2Fallback }
    #[allow(clippy::too_many_arguments)]
    fn preload_upload_tensor<F>(
        be: &dyn Backend,
        m: &Mat,
        rows: usize,
        src_stride: usize,
        dst_stride: usize,
        dst: &Buf,
        want: bool,
        want_e2: bool,
        scratch: Option<&Buf>,
        n_expert: usize,
        layer_bytes: usize,
        admit: &mut F,
        chunk_limit: &mut usize,
        inflight: &mut usize,
        inflight_max: usize,
    ) -> Result<bool, UploadErr>
    where F: FnMut(PreloadRequest) -> Result<usize, String> {
        let scratch_len = scratch.filter(|s| s.len() >= src_stride).map_or(0, |s| s.len());
        let soa = want && scratch_len > 0;
        let use_e2 = soa && want_e2;
        let mut e0 = 0usize;
        while e0 < n_expert {
            let left = n_expert - e0;
            // One expert per chunk minimum, even when `src_stride` exceeds the current limit. Treat
            // the atomic expert bytes as the effective limit so admission/PSI sees the real size.
            let effective_limit = (*chunk_limit).max(src_stride);
            let by_limit = (effective_limit / src_stride).max(1);
            let by_scratch = if soa { (scratch_len / src_stride).max(1) } else { n_expert };
            let cnt = left.min(by_limit).min(by_scratch);
            let bytes = cnt.saturating_mul(src_stride);
            // Per-chunk check: reserve preservation only (`need_bytes = 0`; layer buffers were
            // reflected by the pre-chunk sync) plus a conservative in-flight guard for queued
            // async htod bytes (may refuse near an exact reserve rather than risk overcommit).
            let req = PreloadRequest {
                layer_bytes, need_bytes: 0, transient_bytes: *inflight, max_chunk_bytes: effective_limit,
            };
            let next_limit = admit(req).map_err(UploadErr::Fail)?;
            let returned = next_limit.clamp(1, PRELOAD_CHUNK_MAX);
            *chunk_limit = returned.max(src_stride);
            let slice = &m.data[e0 * src_stride..e0 * src_stride + bytes];
            if soa {
                let scratch = scratch.unwrap();
                be.htod(slice, scratch, 0).map_err(|e| { crate::weights::cold(slice); UploadErr::Fail(format!("htod chunk at expert {e0}: {e}")) })?;
                if use_e2 {
                    let ok = if m.cols == crate::nemochonk::mxfp4_e2::NEMO_DN_COLS {
                        be.repack_soa_mxfp4_e3_dn(rows, cnt, src_stride, dst_stride, scratch.addr(), dst.addr() + (e0 * dst_stride) as u64)
                    } else {
                        be.repack_soa_mxfp4_e2(rows, cnt, src_stride, dst_stride, scratch.addr(), dst.addr() + (e0 * dst_stride) as u64)
                    }.map_err(|e| { crate::weights::cold(slice); UploadErr::Fail(format!("repack_soa_mxfp4_e2 chunk at expert {e0}: {e}")) })?;
                    if !ok {
                        crate::weights::cold(slice);
                        return Err(UploadErr::E2Fallback);
                    }
                } else {
                    be.repack_soa(m.ty, rows, m.cols, cnt, src_stride, scratch.addr(), dst.addr() + (e0 * dst_stride) as u64)
                        .map_err(|e| { crate::weights::cold(slice); UploadErr::Fail(format!("repack_soa chunk at expert {e0}: {e}")) })?;
                }
            } else {
                be.htod(slice, dst, e0 * dst_stride).map_err(|e| { crate::weights::cold(slice); UploadErr::Fail(format!("htod chunk at expert {e0}: {e}")) })?;
            }
            crate::weights::cold(slice);
            *inflight = inflight.saturating_add(bytes);
            e0 += cnt;
            if *inflight >= inflight_max.max(1) {
                be.sync().map_err(|e| { crate::weights::cold(&m.data[..e0 * src_stride]); UploadErr::Fail(format!("preload sync: {e}")) })?;
                *inflight = 0;
            }
        }
        Ok(soa)
    }
    /// Largest vector `Dev::small_f32` carves from a shared chunk, and the size of that chunk.
    const SMALL_MAX: usize = 1 << 20;
    const SMALL_CHUNK: usize = 4 << 20;
    /// The size of a new chunk for an expert of `len` bytes when `left` bytes of budget remain: `CHUNK`, or the 2 MiB
    /// multiples left below it; an expert over `CHUNK` gets a chunk of its own, its size rounded up to 2 MiB. None
    /// when the expert does not fit.
    fn chunk_size(left: usize, len: usize) -> Option<usize> {
        let n = CHUNK.max(len.next_multiple_of(2 << 20)).min(left / (2 << 20) * (2 << 20));
        (n >= len).then_some(n)
    }
    /// Whether `be` takes its buffers from shared chunks. Only HIP: it rounds every allocation up to 2 MiB, while
    /// Vulkan does not, and there the whole chunks the budget counts only cost slots (4550 against 4970 on NemoChonk
    /// Q4_K_M). `STRATA_DS_ARENA=0` gives each buffer its own allocation on HIP too.
    fn arena_on(be: &dyn Backend) -> bool { be.name() == "hip" && std::env::var("STRATA_DS_ARENA").map_or(true, |v| v != "0") }
    #[test]
    fn chunks_shrink_to_the_budget_left() {
        let mib = 1 << 20;
        assert_eq!(chunk_size(1 << 30, mib), Some(CHUNK));
        assert_eq!(chunk_size(9 * mib, mib), Some(8 * mib));
        assert_eq!(chunk_size(3 * mib, 2 * mib + 1), None);
        assert_eq!(chunk_size(mib, 1000), None);
        // An expert over a chunk takes a chunk of its own, as the plain path would allocate it.
        assert_eq!(chunk_size(1 << 30, 70 * mib), Some(70 * mib));
        assert_eq!(chunk_size(1 << 30, 70 * mib + 1), Some(72 * mib));
        assert_eq!(chunk_size(71 * mib, 70 * mib), Some(70 * mib));
        assert_eq!(chunk_size(69 * mib, 70 * mib), None);
    }
    /// The position a `pin` takes: the lowest hole a previous `unpin` gave back, else the end of `ts`.
    ///
    /// Lowest, not highest: a high hole sits next to the tail, and refilling it keeps the tail occupied, so `give_ts`
    /// could never reclaim it and `ts` would stay at its high-water mark under churn.
    fn take_ts(ts: &mut Vec<GpuTensor>, free: &mut FreeTs, t: GpuTensor) -> usize {
        match free.pop_first() {
            Some(i) => { ts[i] = t; i }
            None => { ts.push(t); ts.len() - 1 }
        }
    }
    /// Give a position back. The tail run is reclaimed from the back, one entry per pop.
    fn give_ts(ts: &mut Vec<GpuTensor>, free: &mut FreeTs, i: usize) {
        ts[i] = GpuTensor::new(ts[i].ty, 0, 0, Buf::new(0, 0, ()));
        // A duplicate would hand the same position out twice, and two pins would then write two experts into it.
        // Not a panic: `unpin_all` runs from `Drop`, and a panic on an unwind path aborts.
        if !free.insert(i) {
            debug_assert!(false, "give_ts: position {i} was already a hole");
            return;
        }
        while free.last().is_some_and(|&s| s + 1 == ts.len()) {
            ts.pop();
            free.pop_last();
        }
    }
    pub struct SlabBuf { buf: Buf, bytes: usize, acct: usize, freed: std::sync::Arc<std::sync::atomic::AtomicUsize> }
    impl SlabBuf {
        pub fn addr(&self) -> u64 { self.buf.addr() }
        pub fn len(&self) -> usize { self.bytes }
    }
    impl Drop for SlabBuf {
        fn drop(&mut self) {
            self.freed.fetch_add(self.acct, std::sync::atomic::Ordering::Relaxed);
        }
    }
    #[derive(Clone)]
    pub(crate) struct NemoSparse {
        buf: Buf,
        capacity: usize,
        pub(crate) rows: usize,
    }

    /// Buffers of one NemoChonk recurrent layer on the first GPU (see `Dev::nemo_gdp_new`).
    pub struct NemoGdp { conv_w: Buf, a: Buf, dtb: Buf, norm: Buf, conv: Buf, state: Buf, work: Buf }
    impl NemoGdp {
        pub fn conv_buf(&self) -> &Buf { &self.conv }
        pub fn state_buf(&self) -> &Buf { &self.state }
    }
    pub enum NemoRoutes {
        Host(Vec<i32>, Vec<f32>),
        Device { ids: u64, wts: u64, inv: u64, sched: u64, sh_down: Option<(u64, usize, usize)>, sh_up: Option<(u64, usize, usize)> },
    }
    pub type NemoJob = (NemoRoutes, u64, u64, [u64; 3]);

    /// Parse `MemAvailable` from `/proc/meminfo` text. Missing, malformed or non-positive telemetry fails closed.
    fn parse_mem_available(text: &str) -> Option<usize> {
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                let kb: usize = rest.split_whitespace().next().and_then(|v| v.parse().ok())?;
                return (kb > 0).then_some(kb).and_then(|kb| kb.checked_mul(1024));
            }
        }
        None
    }

    /// Reclaimable bytes reported by a cgroup v2 `memory.stat`: inactive file-backed
    /// page cache plus reclaimable slab (kernel objects such as dentries/inodes).
    fn parse_cgroup_reclaimable(text: &str) -> usize {
        let mut sum = 0usize;
        for line in text.lines() {
            let mut it = line.split_whitespace();
            let Some(key) = it.next() else { continue };
            let Some(val) = it.next().and_then(|v| v.parse::<usize>().ok()) else { continue };
            if matches!(key, "inactive_file" | "slab_reclaimable") {
                sum = sum.saturating_add(val);
            }
        }
        sum
    }

    /// Available RAM when Linux telemetry is readable; `None` fails closed for admission decisions.
    pub(crate) fn mem_available_opt() -> Option<usize> {
        #[cfg(target_os = "linux")]
        {
            let s = std::fs::read_to_string("/proc/meminfo").ok()?;
            let mut available = parse_mem_available(&s)?;
            // Respect nested cgroup v2 limits, including systemd slices. Host
            // MemAvailable already accounts for resident and pinned allocations.
            if let Ok(groups) = std::fs::read_to_string("/proc/self/cgroup")
                && let Some(path) = groups.lines().find_map(|s| s.strip_prefix("0::/"))
            {
                let root = std::path::Path::new("/sys/fs/cgroup");
                let path = root.join(path);
                for dir in path.ancestors().take_while(|d| d.starts_with(root)) {
                    let bytes = |name| std::fs::read_to_string(dir.join(name)).ok()?.trim().parse::<usize>().ok();
                    if let Some(limit) = bytes("memory.max") && let Some(used) = bytes("memory.current") {
                        let reclaimable = std::fs::read_to_string(dir.join("memory.stat"))
                            .map(|s| parse_cgroup_reclaimable(&s)).unwrap_or(0);
                        available = available.min(limit.saturating_sub(used).saturating_add(reclaimable));
                    }
                }
            }
            Some(available)
        }
        #[cfg(not(target_os = "linux"))]
        { None }
    }
    pub(crate) fn mem_available() -> usize {
        #[cfg(target_os = "linux")]
        { return mem_available_opt().unwrap_or(usize::MAX); }
        #[cfg(not(target_os = "linux"))]
        { usize::MAX }
    }
    /// Env-gated harness diagnostic: host-read router gate scores and selected IDs for one
    /// MoE layer. Cached so the default path pays one relaxed load; the caller also disables
    /// verify graph capture while it is active because the readback synchronizes the queue.
    pub(crate) fn route_diag_enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("STRATA_NEMO_ROUTE_DIAG").is_some())
    }

    #[derive(Default)]
    pub struct Dev {
        // Original unified weight request and available room before the runtime reserve.
        unified_budget: Option<(usize, usize, usize)>,
        pub(crate) parts: Vec<Part>,
        pub ex: std::collections::HashMap<usize, usize>,
        pub exs: Vec<(u32, usize, u64, f32)>,
        uploaded: std::collections::HashMap<(usize, usize), u32>,
        /// Expert tensors read in place from imported host pages (VK_EXT_external_memory_host on UMA): host pointer
        /// and length -> GpuTensor id. They take no budget and are never evicted or copied.
        mapped_ids: std::collections::HashMap<(usize, usize), u32>,
        slabs: std::collections::HashMap<(usize, usize), std::sync::Weak<SlabBuf>>,
        freed: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        /// The chunk `small_f32` carves its buffers from and the bytes used of it.
        small: Mutex<Option<(Buf, usize)>>,
        now: u64,
        cur: usize,
        lookups: u64,
        /// Local patch (multi-GPU): the stacked expert tensor (base address, bytes) of the expert being looked up.
        group: Option<(usize, usize)>,
        /// Scratch of `nemo_gdp_chunk`, `nemo_moe_chunk_in` and `nemo_attn_chunk` (grows to the largest chunk).
        nemo_scratch: std::sync::Mutex<Option<Buf>>,
        /// Local patch: stacked expert tensor base address -> GPU that holds all of its experts; bytes promised per GPU.
        aff: std::collections::HashMap<usize, usize>,
        aff_bytes: Vec<usize>,
        deepseek: bool,
        // Slots reserved by chunk-order replay. Their old bytes must not be
        // used until the requested matrix has actually been uploaded.
        pending: std::collections::HashSet<u32>,
        /// Shared-expert down rows of the current MoE layer (device-resident fused FFN path).
        nemo_shared: Mutex<Option<Buf>>,
        /// Bulk expert tensors uploaded by `preload_experts`: data pointer -> (owner, base device address, stride, soa, e2).
        nemo_bulk: std::collections::HashMap<usize, (Buf, u64, usize, bool, bool)>,
        /// When bulk/mapped coverage is incomplete, refuse individual on-demand expert uploads:
        /// they bypass admission, grow the same memory as a full layer, and still take the slow
        /// per-expert fallback. Missing experts use bounded staging/CPU paths instead.
        deny_expert_fill: bool,
        /// Optional cap on bytes of dynamically filled per-expert cache slots (0 = no cap).
        fill_cap: usize,
        /// Merged host pointer ranges registered through `pin_host` for zero-copy access
        /// (whole-file `STRATA_MAP_EXPERTS` and private spilled-expert mappings). Kept sorted so
        /// `resident` recognizes imported host data before a `mapped_tensor` id exists in O(log n).
        nemo_host_ranges: Vec<(usize, usize)>,
        /// Reusable GPU scratch buffer for AoS->SoA repacking during model load (dropped/reused across tensors).
        repack_tmp: Option<Buf>,
        /// `mla_attn` key caches on the first GPU: caller key -> (buffer, rows uploaded).
        kv: std::collections::HashMap<usize, (Buf, usize)>,
        /// `gdn_prompt` states on the first GPU: caller key -> [s | conv] (f32).
        gdn: std::collections::HashMap<usize, Buf>,
        /// Use counts of expert matrices that missed, keyed like `ex` and halved with the slots' counts (see `admit`).
        seen: std::collections::HashMap<usize, f32>,
        /// Views owned by external slots or a bulk expert tensor. Never evict or refill them.
        pinned: std::collections::HashSet<usize>,
    }
    static DEV: LazyLock<Mutex<Dev>> = LazyLock::new(Default::default);
    /// VRAM each device keeps free beyond the weight budget (`--vram-margin`, in bytes, in `--device` order): empty
    /// when no caller gave one.
    static MARGIN: LazyLock<Mutex<Vec<usize>>> = LazyLock::new(|| Mutex::new(vec![]));
    /// VRAM each device keeps free beyond the weight budget and the margin for the buffers the budget does not cover
    /// (K/V, state, prompt scratch; in bytes). One value for every device; 0 until the architecture's entry sets one.
    static RESERVE: LazyLock<Mutex<usize>> = LazyLock::new(|| Mutex::new(0));
    /// Optional device-only split for `RESERVE`: used for non-unified (discrete) budgets so host-only reserve terms
    /// (host K/V/growth, host GDN state, page-table safety headroom) do not shrink VRAM. `host_sparse` is a device
    /// allocation (per-layer `NemoSparse` caches) and is included in the device-only part. `None` keeps the legacy
    /// single-reserve behavior of other architectures; unified budgets always use the full `RESERVE`.
    static RESERVE_DEVICE: LazyLock<Mutex<Option<usize>>> = LazyLock::new(|| Mutex::new(None));
    /// Whether `DEV` is open: None before the first `get` and after `free`.
    static OPEN: Mutex<Option<bool>> = Mutex::new(None);
    pub fn get() -> Option<&'static Mutex<Dev>> {
        init(None)
    }
    /// Whether the device path was already opened (does not trigger `open`).
    pub(crate) fn is_open() -> bool {
        *OPEN.lock().unwrap_or_else(|e| e.into_inner()) == Some(true)
    }

    /// DeepSeek knows the size of its layer matrices before the first upload.
    pub(in crate::deepseek) fn init(layer_bytes: Option<&[usize]>) -> Option<&'static Mutex<Dev>> {
        let mut on = OPEN.lock().unwrap();
        if on.is_none() {
            let d = open(layer_bytes);
            *on = Some(d.is_some());
            *DEV.lock().unwrap() = d.unwrap_or_default();
        }
        on.unwrap().then(|| &*DEV)
    }
    /// Keep `margins[i]` bytes of the i-th device free beyond the weight budget (`--vram-margin`, set by
    /// `Engine::own_margin` for every model on this path). Set before the GPUs open: `open` caps the budget with it and
    /// hands it to the backend (`Backend::set_vram_margin`), which keeps it free for every later allocation. Empty or a
    /// zero entry: no cap.
    pub fn set_margin(margins: &[usize]) {
        *MARGIN.lock().unwrap() = margins.to_vec();
    }
    /// The i-th device's margin, 0 when none was given.
    fn margin_of(i: usize) -> usize { MARGIN.lock().unwrap().get(i).copied().unwrap_or(0) }
    /// The reserve every device leaves free beyond the margin, 0 when none was set.
    fn reserve() -> usize { *RESERVE.lock().unwrap() }
    /// Device-only reserve split, None when no architecture set one (legacy full-reserve behavior).
    fn reserve_device_split() -> Option<usize> { *RESERVE_DEVICE.lock().unwrap() }
    /// The largest of the margins: what a buffer allocated after the weights (the expert pool) leaves free on GPU 0.
    pub fn max_margin() -> usize { MARGIN.lock().unwrap().iter().copied().max().unwrap_or(0) }
    /// Keep `bytes` free on every device beyond the weight budget and the margin, for the buffers allocated after the
    /// budget fills (K/V, state, prompt scratch). Set before the GPUs open, by the architecture's entry; 0 (the
    /// default) leaves the budget as the fraction alone sizes it. Clears any device-only split (legacy behavior).
    pub fn set_reserve(bytes: usize) {
        *RESERVE.lock().unwrap() = bytes;
        *RESERVE_DEVICE.lock().unwrap() = None;
    }
    /// Like `set_reserve`, with a separate device-only reserve for non-unified (discrete) budgets. Unified budgets
    /// still deduct the full `bytes`; discrete budgets deduct `device_only` (host K/V, host GDN state and host
    /// safety headroom are not VRAM allocations; device allocations including `host_sparse` are kept).
    pub fn set_reserve_split(bytes: usize, device_only: usize) {
        *RESERVE.lock().unwrap() = bytes;
        *RESERVE_DEVICE.lock().unwrap() = Some(device_only);
    }
    /// The weight budget a part gets: the fraction's (or the GB setting's) share, capped so that `margin + reserve`
    /// bytes stay free for everything allocated after the weights.
    fn capped_budget(budget: usize, free: usize, margin: usize, reserve: usize) -> usize {
        budget.min(free.saturating_sub(margin).saturating_sub(reserve))
    }
    /// Reserve deducted from a part's budget: unified memory uses the full reserve (the shared heap is bounded by
    /// full host+device terms), non-unified VRAM uses the device-only split when the architecture set one, and
    /// otherwise falls back to the legacy full reserve.
    fn budget_reserve(unified: bool, full_reserve: usize, device_only: Option<usize>) -> usize {
        if unified { full_reserve } else { device_only.unwrap_or(full_reserve) }
    }
    /// Unified-memory cap for `capped_budget`: the shared heap is still bounded by the driver's free
    /// figure and the live Linux `MemAvailable` snapshot. Without telemetry the driver figure stands
    /// (rather than the whole heap, which previously let an explicit 54 GB budget bypass RAM).
    fn unified_budget_cap(heap_total: usize, driver_free: usize, live_available: Option<usize>) -> usize {
        heap_total.min(driver_free).min(live_available.unwrap_or(driver_free))
    }
    /// Frees the GPUs and everything uploaded to them; the next `get` opens them again from the environment. For a
    /// server that changes models: call it once the model that used them is dropped.
    pub fn free() {
        // Runs from `Drop` too: after a worker panicked (a lost device) the locks are poisoned, and a second panic
        // here would abort the process instead of letting the first error end it.
        let mut on = OPEN.lock().unwrap_or_else(|e| e.into_inner());
        *DEV.lock().unwrap_or_else(|e| e.into_inner()) = Dev::default();
        *on = None;
        // A load that never sets one (before the architecture is known) keeps the other families' old budget.
        MARGIN.lock().unwrap_or_else(|e| e.into_inner()).clear();
        *RESERVE.lock().unwrap_or_else(|e| e.into_inner()) = 0;
        *RESERVE_DEVICE.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
    /// The share of `free` bytes of VRAM that `STRATA_DS_GPU_FRACTION` gives to the weights: one value, or
    /// `small,large` with `small` for a card that has less than 8 GB free.
    fn gpu_fraction(v: &str, free: usize) -> f64 {
        let f: Vec<f64> = v.split(',').filter_map(|p| p.trim().parse().ok()).collect();
        match f[..] { [small, large] => if free < 8 << 30 { small } else { large }, [v] => v, _ => 0.8 }
    }
    /// Free VRAM GPU 0 keeps after the plain weights for the decode state, the KV growth and the prefill scratch.
    /// Those buffers are allocated outside the weight budget, so the reserve is checked against live free VRAM.
    const STATE_RESERVE: usize = 768 << 20;
    /// Whether `len` more plain-weight bytes fit GPU 0's budget and still leave `STATE_RESERVE` free there.
    fn plain_first_fits(bytes: usize, len: usize, budget: usize, free: usize) -> bool {
        bytes.saturating_add(len) <= budget && free >= len.saturating_add(STATE_RESERVE)
    }
    /// The GPU a new stacked expert tensor goes to: the one with the smallest share of its budget already promised.
    fn least_promised(promised: &[usize], budgets: &[usize]) -> Option<usize> {
        let frac = |d: usize| promised[d] as f64 / budgets[d].max(1) as f64;
        (0..promised.len()).min_by(|&a, &b| frac(a).total_cmp(&frac(b)))
    }
    // Give each card its share of the routed layers using the space left after the dense
    // weights. Match local shared experts first, then assign only the overflow elsewhere.
    fn expert_cards(local: &[Option<usize>], free: &[usize]) -> Vec<usize> {
        let total: u128 = free.iter().map(|&b| b as u128).sum();
        if total == 0 { return vec![]; }
        let mut used = vec![0; free.len()];
        let mut quota = vec![0; free.len()];
        let (mut sum, mut assigned) = (0u128, 0);
        for (i, &bytes) in free.iter().enumerate() {
            sum += bytes as u128 * local.len() as u128;
            let end = ((sum + total / 2) / total) as usize;
            quota[i] = end - assigned;
            assigned = end;
        }
        let mut cards = local.to_vec();
        for card in &mut cards {
            if let Some(d) = *card {
                if used[d] < quota[d] { used[d] += 1; } else { *card = None; }
            }
        }
        let mut spare = quota.iter().zip(used).enumerate()
            .flat_map(|(d, (q, u))| std::iter::repeat_n(d, q - u));
        cards.into_iter().map(|d| d.unwrap_or_else(|| spare.next().unwrap())).collect()
    }

    #[test]
    fn deepseek_experts_follow_shared_weights_within_cache_shares() {
        let local = [Some(0), Some(0), Some(1), Some(1)];
        assert_eq!(expert_cards(&local, &[8, 8]), [0, 0, 1, 1]);
        assert_eq!(expert_cards(&local, &[4, 12]), [0, 1, 1, 1]);
        assert_eq!(expert_cards(&local, &[0, 8]), [1; 4]);
        assert_eq!(expert_cards(&[None, Some(1), Some(0)], &[4, 4, 4]), [2, 1, 0]);
        assert!(expert_cards(&local, &[0, 0]).is_empty());
    }

    // Staged weights have no device until the copy. Upload them beside the resident
    // matrices so one staged expert does not break the fused batch on secondary GPUs.
    fn batch_card(flexible: bool, ids: impl Iterator<Item = Option<u32>>) -> Option<usize> {
        let mut card = None;
        for id in ids {
            let id = id?;
            if flexible && id == STAGED { continue; }
            let d = if id == STAGED { 0 } else { gpu_of(id) };
            if card.is_some_and(|c| c != d) { return None; }
            card = Some(d);
        }
        Some(card.unwrap_or(0))
    }

    #[test]
    fn deepseek_staging_follows_the_resident_gpu() {
        let secondary = Some(1 << SHIFT);
        let stage = Some(STAGED);
        assert_eq!(batch_card(false, [stage, secondary].into_iter()), None);
        assert_eq!(batch_card(true, [stage, secondary, stage].into_iter()), Some(1));
        assert_eq!(batch_card(true, [stage, stage].into_iter()), Some(0));
        assert_eq!(batch_card(true, [secondary, Some(0)].into_iter()), None);
        assert_eq!(batch_card(true, [secondary, None].into_iter()), None);
    }

    // Build an LRU heap only on the first eviction of a shape in a large batch.
    // The device lock keeps slot indices stable. Hits and replacements change the
    // timestamp, so a stale entry cannot evict a matrix this batch will read.
    #[derive(Default)]
    struct Victims {
        heaps: std::collections::HashMap<(u32, usize, usize), std::collections::BinaryHeap<std::cmp::Reverse<(u64, usize)>>>,
    }
    impl Victims {
        fn oldest(&mut self, shape: (u32, usize, usize), slots: &[(u32, usize, u64, f32)],
                  cutoff: u64, matches: impl Fn(u32, usize) -> bool) -> Option<usize> {
            use std::cmp::Reverse;
            let heap = self.heaps.entry(shape).or_insert_with(|| {
                let entries: Vec<_> = slots.iter().enumerate().filter_map(|(i, &(id, key, age, _))| {
                    matches(id, key).then_some(Reverse((age, i)))
                }).collect();
                entries.into()
            });
            while let Some(&Reverse((age, i))) = heap.peek() {
                if age > cutoff { break; }
                if slots[i].2 == age { return Some(i); }
                heap.pop();
            }
            None
        }
    }

    #[test]
    fn deepseek_large_prefill_preserves_live_slots_and_lru_order() {
        let mut slots: Vec<_> = (0..512).map(|i| (i, i as usize, (i * 13 % 512) as u64, 1.0)).collect();
        let mut index = Victims::default();
        for now in 513u64..1100 {
            let cutoff = (now - 96).min(512);
            let shape = (now % 2) as u32;
            let matches = |id: u32, key: usize| id % 2 == shape && key % 7 != 0;
            let expected = slots.iter().enumerate().filter(|(_, s)| s.2 <= cutoff && matches(s.0, s.1))
                .min_by_key(|(_, s)| s.2).map(|(i, _)| i);
            let got = index.oldest((shape, 64, 128), &slots, cutoff, matches);
            assert_eq!(got, expected);
            if let Some(i) = got { slots[i].2 = now; }
            slots[now as usize % 512].2 = now;
        }
    }

    pub(in crate::deepseek) struct Snapshot {
        slots: Vec<(u32, usize, u64, f32)>,
        now: u64,
        lookups: u64,
    }

    // A split can change the fused vs per-matrix decode path when an expert
    // moves to another card. Replay only a stable, fully allocated LRU pool.
    pub(in crate::deepseek) fn snapshot(min_bytes: usize) -> Result<Option<Snapshot>, ()> {
        let d = get().ok_or(())?.lock().unwrap();
        if d.parts.len() < 2 { return Ok(None); }
        if d.parts.iter().any(|p| p.budget.saturating_sub(p.bytes) >= min_bytes)
            || !d.pinned.is_empty() || std::env::var_os("STRATA_DS_LFU").is_some()
            || std::env::var_os("STRATA_DS_NOEVICT").is_some() { return Err(()); }
        Ok(Some(Snapshot { slots: d.exs.clone(), now: d.now, lookups: d.lookups }))
    }

    // Route the same IDs in the order of ungrouped prefill, using the real
    // eviction policy. Finish physical restoration before the first decode kernel.
    pub(in crate::deepseek) fn restore_order(saved: Snapshot, layers: &[[Mat; 3]], ne: usize, order: &[Vec<usize>]) {
        let start = std::time::Instant::now();
        let mut d = get().unwrap().lock().unwrap();
        if !replay_order(&mut d, saved, layers, ne, order) { return; }
        let changed = d.pending.len();
        let bytes = materialize(&mut d, layers, ne);
        if std::env::var_os("STRATA_DS_PROF").is_some() {
            eprintln!("DS_LRU replayed {} batches pending {} restored {} bytes {} ms {:.1}",
                order.len(), d.pending.len(), changed - d.pending.len(), bytes, start.elapsed().as_secs_f64() * 1e3);
        }
    }

    fn replay_order(d: &mut Dev, saved: Snapshot, layers: &[[Mat; 3]], ne: usize, order: &[Vec<usize>]) -> bool {
        // A KV allocation may have released slots. Never reinstate a freed buffer.
        if !d.exs.iter().map(|s| s.0).eq(saved.slots.iter().map(|s| s.0)) {
            eprintln!("DS_LRU pool changed");
            return false;
        }
        let physical = std::mem::replace(&mut d.exs, saved.slots);
        d.ex = d.exs.iter().enumerate().map(|(i, s)| (s.1, i)).collect();
        d.now = saved.now;
        d.lookups = saved.lookups;
        for (tensors, ids) in layers.iter().cycle().zip(order) {
            let before = d.now;
            let mut victims = Victims::default();
            for &e in ids {
                for stack in tensors {
                    let m = stack.expert_host(e, ne);
                    d.expert_before(m.data, m.ty, m.rows, m.cols, m.scale, true, before, Some(&mut victims), true);
                }
            }
        }
        let Dev { exs, pending, .. } = &mut *d;
        for (actual, logical) in physical.iter().zip(exs.iter()) {
            if actual.1 != logical.1 { pending.insert(logical.0); }
        }
        true
    }

    // Only the final occupants need copies. Walk mapped stacks in storage order,
    // without dereferencing raw cache keys or touching the replayed LRU clocks.
    // The normal prefetch helper would re-enter the device lock here.
    fn materialize(d: &mut Dev, layers: &[[Mat; 3]], ne: usize) -> usize {
        if d.pending.is_empty() { return 0; }
        let mut jobs = Vec::with_capacity(d.pending.len());
        for stack in layers.iter().flatten() {
            for e in 0..ne {
                let m = stack.expert_host(e, ne);
                if let Some(&slot) = d.ex.get(&(m.data.as_ptr() as usize)) {
                    let id = d.exs[slot].0;
                    if d.pending.contains(&id) { jobs.push((id, m)); }
                }
            }
        }
        jobs.sort_unstable_by_key(|(_, m)| m.data.as_ptr() as usize);
        let prefetch = !crate::weights::preloaded() && std::env::var_os("STRATA_DS_NOPREFETCH").is_none();
        let mut bytes = 0;
        let mut rest = jobs.as_slice();
        while !rest.is_empty() {
            let mut size = 0;
            let mut count = 0;
            for (_, m) in rest {
                if count > 0 && size + m.data.len() > SLOT { break; }
                if prefetch { crate::weights::will_need(m.data.as_ptr() as usize, m.data.len()); }
                count += 1;
                size += m.data.len();
            }
            for &(id, m) in &rest[..count] {
                // A failed copy stays pending, never a hit on stale bytes.
                if d.refill(id, m.data, m.scale) { bytes += m.data.len(); }
            }
            rest = &rest[count..];
        }
        bytes
    }

    /// One lock for the whole layer. The indices are consumed after all lookups finish,
    /// so the usual 96-lookup eviction delay alone cannot protect a large prefill batch.
    pub(in crate::deepseek) fn routed<'a>(tensors: [Mat<'a>; 3], ne: usize, ids: impl Iterator<Item = usize>, share: f32)
        -> (Vec<(usize, [Mat<'a>; 3], bool)>, usize)
    {
        let mut dev = get().map(|d| d.lock().unwrap());
        let mut victims = (ids.size_hint().0 >= 8).then(Victims::default);
        let before = dev.as_ref().map_or(0, |d| d.now);
        let group = (tensors[0].data.as_ptr() as usize, tensors.iter().map(|m| m.data.len()).sum());
        let mut lookup = |m: &mut Mat, evict| {
            if let Some(d) = dev.as_mut() {
                d.group = Some(group);
                m.gpu = d.expert_before(m.data, m.ty, m.rows, m.cols, m.scale, evict, before, victims.as_mut(), false);
            }
        };
        let mut misses = 0;
        let mut batch: Vec<_> = ids.map(|e| {
            let mut mats = tensors.map(|t| t.expert_host(e, ne));
            for m in &mut mats { lookup(m, share == 0.0); }
            let miss = mats.iter().any(|m| m.gpu.is_none());
            misses += usize::from(miss);
            (e, mats, miss)
        }).collect();
        let mut left = (share * misses as f32).round() as usize;
        for (_, mats, cpu) in &mut batch {
            if !*cpu { continue; }
            if left > 0 {
                left -= 1;
                for m in mats { m.gpu = None; }
            } else {
                *cpu = false;
                for m in mats {
                    if m.gpu.is_none() {
                        lookup(m, true);
                        m.gpu.get_or_insert(STAGED);
                    }
                }
            }
        }
        (batch, misses)
    }

    // Both backends address a matrix as base + uint64(id) * stride. The common
    // divisor lets separately allocated matrices share one launch even across 4 GiB.
    fn expert_offsets(ptrs: &[u64]) -> Option<(u64, usize, Vec<i32>)> {
        let base = *ptrs.iter().min()?;
        let gcd = |mut a: u64, mut b: u64| { while b != 0 { (a, b) = (b, a % b); } a };
        let stride = ptrs.iter().fold(0, |g, &p| gcd(g, p - base)).max(1);
        let ids = ptrs.iter().map(|&p| i32::try_from((p - base) / stride).ok()).collect::<Option<_>>()?;
        Some((base, stride.try_into().ok()?, ids))
    }

    #[test]
    fn scattered_expert_addresses() {
        let ptrs = [0x2_0000_0100, 0x100, 0x200];
        let (base, stride, ids) = expert_offsets(&ptrs).unwrap();
        for (ptr, id) in ptrs.into_iter().zip(ids) { assert_eq!(ptr, base + id as u64 * stride as u64); }
        assert_eq!(expert_offsets(&[42]), Some((42, 1, vec![0])));
        assert!(expert_offsets(&[0, 1, 1 << 32]).is_none());
    }

    /// The coldest slot `(position, gpu, uses)` on `gpu` (any GPU when None): the victim `Dev::admit` overwrites.
    fn coldest(slots: impl Iterator<Item = (usize, usize, f32)>, gpu: Option<usize>, count: f32,
               eligible: impl Fn(usize) -> bool) -> Option<(usize, usize, f32)> {
        let mut best = None;
        for (p, device, freq) in slots {
            // Skip tensor lookups for slots that cannot win. Keep the first slot on ties.
            if count <= freq + 1.0 || best.is_some_and(|(_, _, f)| freq >= f)
                || gpu.is_some_and(|g| device != g) || !eligible(p) { continue; }
            best = Some((p, device, freq));
            if freq == 0.0 { break; }
        }
        best
    }
    #[test]
    fn layers_spread_over_the_gpus_by_promised_share() {
        let gb = 1usize << 30;
        assert_eq!(least_promised(&[0, 0], &[40 * gb, 40 * gb]), Some(0));
        assert_eq!(least_promised(&[gb, 0], &[40 * gb, 40 * gb]), Some(1));
        // The bigger budget takes the next layer at the same bytes promised.
        assert_eq!(least_promised(&[gb, gb], &[10 * gb, 40 * gb]), Some(1));
        assert_eq!(least_promised(&[], &[]), None);
        // Placing 8 equal layers on two equal budgets alternates, 4 each.
        let mut p = [0usize; 2];
        for _ in 0..8 { let d = least_promised(&p, &[40 * gb, 40 * gb]).unwrap(); p[d] += gb; }
        assert_eq!(p, [4 * gb, 4 * gb]);
    }
    #[test]
    fn admit_victims_stay_on_one_gpu() {
        let slots = [(0, 0, 5.0), (1, 1, 1.0), (2, 0, 2.0)];
        assert_eq!(coldest(slots.into_iter(), None, 2.0, |_| true), None);
        assert_eq!(coldest(slots.into_iter(), None, 4.0, |p| p != 1), Some((2, 0, 2.0)));
        assert_eq!(coldest(slots.into_iter(), None, 10.0, |_| true), Some((1, 1, 1.0)));
        assert_eq!(coldest(slots.into_iter(), Some(0), 10.0, |_| true), Some((2, 0, 2.0)));
        assert_eq!(coldest(slots.into_iter(), Some(3), 10.0, |_| true), None);
    }
    fn plain_first_enabled_from(v: Option<&str>) -> bool { v.is_some_and(|v| v != "0") }
    fn plain_first_enabled() -> bool { plain_first_enabled_from(std::env::var("STRATA_DS_PLAIN_FIRST").ok().as_deref()) }
    #[test]
    fn mem_available_opt_reads_linux_telemetry() {
        #[cfg(target_os = "linux")]
        assert!(mem_available_opt().is_some_and(|v| v > 0), "Linux MemAvailable must be readable and positive");
        #[cfg(not(target_os = "linux"))]
        assert!(mem_available_opt().is_none());
    }

    #[test]
    fn mem_available_parse_fails_closed() {
        assert_eq!(parse_mem_available("MemTotal: 100 kB\nMemAvailable: 2048 kB\n"), Some(2048 * 1024));
        assert_eq!(parse_mem_available("MemAvailable:\t 0 kB\n"), None, "zero is not usable telemetry");
        assert_eq!(parse_mem_available("MemAvailable: oops kB\n"), None, "malformed value fails closed");
        assert_eq!(parse_mem_available("MemAvailable:\n"), None, "missing value fails closed");
        assert_eq!(parse_mem_available("MemTotal: 4096 kB\n"), None, "missing field fails closed");
    }

    #[test]
    fn cgroup_reclaimable_sums_only_reclaimable_entries() {
        let stat = "anon 1048576\nfile 8388608\nactive_file 6291456\ninactive_file 2097152\nslab_reclaimable 4096\nslab_unreclaimable 999999\noops\n";
        assert_eq!(parse_cgroup_reclaimable(stat), 2097152 + 4096);
        assert_eq!(parse_cgroup_reclaimable(""), 0);
    }

    #[test]
    fn nemo_unregister_mapped_clears_only_imported_ranges() {
        let mut d = Dev::default();
        let empty = || Buf::new(0, 0, ());
        d.parts.push(Part { index: 0, be: crate::expert_cache::tests::copy_stub(|_, _| Ok(())), ts: vec![], x: empty(), y: empty(),
            stage: empty(), bytes: 0, budget: 0, room: 0, device: 0, hits: 0, fills: 0, scr: Mutex::new(empty()),
            slots: Mutex::new(empty()), host_stage: Mutex::new(None), free_ts: Default::default(), arena: vec![], dense: None });
        let (a, outside) = (0x1000usize, 0x8000usize);
        let len = 0x100usize;
        d.nemo_register_mapped(a, 0x100, 0x100, 16, false);
        d.nemo_register_mapped(outside, 0x200, 0x100, 16, false);
        // Slots: 0 is an imported interior slot, 1 is unrelated, 2 is an imported tail slot.
        d.parts[0].ts.push(GpuTensor::new(GgmlType::F32, 4, 4, Buf::new(a as u64, 64, ())));
        d.parts[0].ts.push(GpuTensor::new(GgmlType::F32, 4, 4, Buf::new(outside as u64, 64, ())));
        d.parts[0].ts.push(GpuTensor::new(GgmlType::F32, 4, 4, Buf::new((a + 0x80) as u64, 64, ())));
        d.mapped_ids.insert((a + 0x40, 0x20), 0u32);
        d.mapped_ids.insert((outside, 0x20), 1u32);
        d.mapped_ids.insert((a + 0x80, 0x20), 2u32);
        // Boundary and overlap edges: [a, a+len) is half-open.
        d.mapped_ids.insert((a + len, 0x20), 3u32);
        d.mapped_ids.insert((a + len - 8, 8), 4u32);
        d.mapped_ids.insert((a - 0x10, 0x20), 5u32);
        d.mapped_ids.insert((a - 0x20, 0x20), 6u32);
        assert!(d.host_range_contains(a, a + len) && d.host_range_contains(a + 0x40, a + 0x80));
        assert!(!d.host_range_contains(a - 1, a + 10), "range must cover the whole query");
        d.nemo_unregister_mapped(&[(a, len)]);
        assert!(!d.nemo_bulk_has(a), "imported bulk entry must be removed");
        assert!(d.nemo_bulk_has(outside), "unrelated bulk entry must stay");
        assert!(!d.mapped_ids.contains_key(&(a + 0x40, 0x20)), "imported mapped id must be removed");
        assert!(d.mapped_ids.contains_key(&(outside, 0x20)), "unrelated mapped id must stay");
        assert!(d.mapped_ids.contains_key(&(a + len, 0x20)), "entry starting at the end boundary must stay");
        assert!(d.mapped_ids.contains_key(&(a - 0x20, 0x20)), "entry ending at the start boundary must stay");
        assert!(!d.mapped_ids.contains_key(&(a + len - 8, 8)), "overlapping tail entry must be removed");
        assert!(!d.mapped_ids.contains_key(&(a - 0x10, 0x20)), "overlapping head entry must be removed");
        assert!(!d.host_range_contains(a, a + len), "unregistered import range must be removed");
        assert!(d.host_range_contains(outside, outside + 0x100), "unrelated host range must stay");
        assert_eq!(d.parts[0].ts.len(), 2, "the imported tail slot must be reclaimed");
        assert_eq!(d.parts[0].free_ts.iter().copied().collect::<Vec<_>>(), vec![0], "the interior slot becomes a free hole");
        assert_eq!(d.parts[0].ts[0].ptr, 0, "imported tensor id must be zeroed");
        assert_eq!(d.parts[0].ts[0].rows, 0);
        assert_eq!(d.parts[0].ts[1].ptr, outside as u64, "unrelated tensor id must stay");
        // A range starting at the end of the imported span does not match it (half-open).
        d.nemo_register_mapped(outside + 0x100, 0x300, 0x100, 16, false);
        d.nemo_unregister_mapped(&[(a, len)]);
        assert!(d.nemo_bulk_has(outside + 0x100), "boundary-adjacent entry must stay");
    }

    #[test]
    fn resident_recognizes_imported_host_data_before_a_mapped_tensor_exists() {
        let data = vec![0u8; 256];
        let mut d = Dev::default();
        d.nemo_register_mapped(data.as_ptr() as usize, 0x1000, data.len(), 16, false);
        assert!(d.resident(&data), "registered bulk range is resident without mapped_ids/ex entries");
        assert!(d.resident(&data[32..96]), "sub-slices within a registered tensor range are resident");
        let other = vec![0u8; 64];
        assert!(!d.resident(&other));
        assert!(!d.resident(&[]));
        d.nemo_unregister_mapped(&[(data.as_ptr() as usize, data.len())]);
        assert!(!d.resident(&data), "removed imports must not report resident");
    }

    #[test]
    fn mapped_tensor_reuses_freed_slots_and_caches_before_scanning() {
        let data = vec![0u8; 256];
        let base = data.as_ptr() as usize;
        let empty = || Buf::new(0, 0, ());
        let mut d = Dev::default();
        d.parts.push(Part {
            index: 0, be: crate::expert_cache::tests::pin_stub(vec![(base, base + data.len(), 0x9000)]),
            ts: vec![], x: empty(), y: empty(), stage: empty(), bytes: 0, budget: 0, room: 0, device: 0, hits: 0, fills: 0,
            scr: Mutex::new(empty()), slots: Mutex::new(empty()), host_stage: Mutex::new(None), free_ts: Default::default(), arena: vec![], dense: None,
        });
        let s0 = &data[0..64];
        let s1 = &data[64..128];
        let s2 = &data[128..192];
        let s3 = &data[192..256];
        let id0 = d.mapped_tensor(s0, GgmlType::F32, 4, 16, 1.0).unwrap();
        let id1 = d.mapped_tensor(s1, GgmlType::F32, 4, 16, 1.0).unwrap();
        let id2 = d.mapped_tensor(s2, GgmlType::F32, 4, 16, 1.0).unwrap();
        assert_eq!((id0, id1, id2), (0, 1, 2));
        assert_eq!(d.mapped_tensor(s1, GgmlType::F32, 4, 16, 1.0), Some(id1), "cache lookup returns the existing id");
        // Free the middle slot via the same unregister path model drop uses; the next import reuses it.
        d.nemo_unregister_mapped(&[(s1.as_ptr() as usize, s1.len())]);
        assert_eq!(d.parts[0].free_ts.iter().copied().collect::<Vec<_>>(), vec![1]);
        assert_eq!(d.parts[0].ts.len(), 3);
        let id3 = d.mapped_tensor(s3, GgmlType::F32, 4, 16, 1.0).unwrap();
        assert_eq!(id3, 1, "freed slot must be reused");
        assert_eq!(d.parts[0].ts.len(), 3, "creating an id must not grow ts when a hole exists");
        assert!(d.resident(s3));
        assert!(!d.resident(s1), "unregistered import must not report resident");
    }

    #[test]
    fn expert_pair_strides_rejects_malformed_shapes() {
        let (us, ds) = (4 * 12, 3 * 16); // 4 rows x 3 cols and 3 rows x 4 cols of f32 per expert
        let up_data = vec![0u8; us * 2];
        let dn_data = vec![0u8; ds * 2];
        let up = Mat { data: &up_data, ty: GgmlType::F32, rows: 8, cols: 3, cpu: true, gpu: None, scale: 1.0 };
        let down = Mat { data: &dn_data, ty: GgmlType::F32, rows: 6, cols: 4, cpu: true, gpu: None, scale: 1.0 };
        assert_eq!(Dev::expert_pair_strides(&up, &down, 2), Some((us, ds)));
        assert_eq!(Dev::expert_pair_strides(&up, &down, 0), None, "zero experts must not divide");
        assert_eq!(Dev::expert_pair_strides(&up, &down, 3), None, "rows not divisible by n_expert");
        let scaled = Mat { scale: 2.0, ..up };
        assert_eq!(Dev::expert_pair_strides(&scaled, &down, 2), None, "non-unit scale");
        let short = Mat { data: &up_data[..up_data.len() - 4], ..up };
        assert_eq!(Dev::expert_pair_strides(&short, &down, 2), None, "stride * n_expert mismatch");
        let bad_data = vec![0u8; 64 * 2]; // 4 rows x 4 cols of f32 per expert
        let mismatched = Mat { data: &bad_data, cols: 4, ..up };
        assert_eq!(Dev::expert_pair_strides(&mismatched, &down, 2), None, "up/down dimensions must match");
    }

    #[test]
    fn guarded_preload_chunks_tracks_transients_and_rolls_back_on_stop() {
        let up_data = vec![0u8; 96];
        let dn_data = vec![0u8; 96];
        let up = Mat { data: &up_data, ty: GgmlType::F32, rows: 8, cols: 3, cpu: true, gpu: None, scale: 1.0 };
        let down = Mat { data: &dn_data, ty: GgmlType::F32, rows: 6, cols: 4, cpu: true, gpu: None, scale: 1.0 };
        let empty = || Buf::new(0, 0, ());
        let make_dev = |events: std::sync::Arc<Mutex<Vec<(usize, usize)>>>| {
            let mut d = Dev::default();
            d.parts.push(Part {
                index: 0, be: crate::expert_cache::tests::copy_stub(move |src, dst| { events.lock().unwrap().push((src.len(), dst as usize)); Ok(()) }),
                ts: vec![], x: empty(), y: empty(), stage: empty(), bytes: 0, budget: 1 << 20, room: 0, device: 0, hits: 0, fills: 0,
                scr: Mutex::new(empty()), slots: Mutex::new(empty()), host_stage: Mutex::new(None), free_ts: Default::default(), arena: vec![], dense: None,
            });
            d
        };

        // Success with a 48-byte chunk limit: one layer check plus two chunks per tensor.
        let events = std::sync::Arc::new(Mutex::new(Vec::new()));
        let mut d = make_dev(events.clone());
        let mut requests = Vec::new();
        let outcome = d.preload_experts_guarded(&up, &down, 2, |req| { requests.push(req); Ok(48) });
        assert_eq!(outcome, PreloadOutcome { experts: 2, uploaded_bytes: 192, stopped: None });
        assert_eq!(requests.len(), 5, "layer admission + 4 chunks");
        assert_eq!((requests[0].layer_bytes, requests[0].need_bytes, requests[0].max_chunk_bytes), (192, 192, PRELOAD_CHUNK_MAX));
        // No new scratch allocation for F32: transient accounting is zero (allocated scratch and
        // the staging ring are already reflected in MemAvailable, not double-counted).
        assert_eq!(requests[0].transient_bytes, 0);
        // Layer buffers were allocated and synced before the chunks: chunk checks only preserve
        // the reserve (`need_bytes = 0`) and pass queued async htod bytes as a conservative
        // in-flight guard until sync.
        let needs: Vec<_> = requests[1..].iter().map(|r| r.need_bytes).collect();
        assert_eq!(needs, vec![0, 0, 0, 0], "already-reflected layer bytes are not re-charged");
        let pending: Vec<_> = requests[1..].iter().map(|r| r.transient_bytes).collect();
        assert_eq!(pending, vec![0, 48, 96, 144], "conservative in-flight guard until sync");
        for r in &requests[1..] {
            assert_eq!((r.layer_bytes, r.max_chunk_bytes), (192, 48));
        }
        let htod = events.lock().unwrap().clone();
        assert_eq!(htod.iter().map(|x| x.0).collect::<Vec<_>>(), vec![48, 48, 48, 48]);
        let mut dsts: Vec<usize> = htod.iter().map(|x| x.1).collect();
        dsts.sort_unstable();
        assert_eq!(dsts, vec![0x1000, 0x1000, 0x1000 + 48, 0x1000 + 48], "plain chunks land at increasing destination offsets");
        assert_eq!(d.parts[0].bytes, 192);
        assert!(d.nemo_bulk_has(up_data.as_ptr() as usize) && d.nemo_bulk_has(dn_data.as_ptr() as usize));
        assert_eq!((d.exs.len(), d.ex.len(), d.parts[0].ts.len()), (4, 4, 4));

        // Refusal mid-layer (after the up tensor was uploaded) rolls the whole layer back.
        let events = std::sync::Arc::new(Mutex::new(Vec::new()));
        let mut d = make_dev(events.clone());
        let mut calls = 0u32;
        let outcome = d.preload_experts_guarded(&up, &down, 2, |_| {
            calls += 1;
            if calls == 4 { Err("memory pressure".into()) } else { Ok(48) }
        });
        assert_eq!(outcome.experts, 0);
        assert_eq!(outcome.uploaded_bytes, 0);
        assert_eq!(outcome.stopped.as_deref(), Some("memory pressure"));
        assert_eq!(events.lock().unwrap().len(), 2, "only the up tensor chunks were queued before refusal");
        assert_eq!(d.parts[0].bytes, 0, "failed layer must not consume budget");
        assert!(d.nemo_bulk.is_empty(), "failed layer must not register bulk residency");
        assert!(d.ex.is_empty() && d.exs.is_empty() && d.parts[0].ts.is_empty(), "no expert entries for a failed layer");

        // Refusal at the layer check transfers nothing.
        let events = std::sync::Arc::new(Mutex::new(Vec::new()));
        let mut d = make_dev(events.clone());
        let outcome = d.preload_experts_guarded(&up, &down, 2, |_| Err("layer refused".into()));
        assert_eq!(outcome.stopped.as_deref(), Some("layer refused"));
        assert!(events.lock().unwrap().is_empty());
        assert_eq!((d.parts[0].bytes, d.exs.len(), d.nemo_bulk.len()), (0, 0, 0));
    }

    #[test]
    fn guarded_preload_stops_when_availability_drops_between_chunks_and_colds_touched_bytes() {
        let up_data = vec![0u8; 96];
        let dn_data = vec![0u8; 96];
        let up = Mat { data: &up_data, ty: GgmlType::F32, rows: 8, cols: 3, cpu: true, gpu: None, scale: 1.0 };
        let down = Mat { data: &dn_data, ty: GgmlType::F32, rows: 6, cols: 4, cpu: true, gpu: None, scale: 1.0 };
        let empty = || Buf::new(0, 0, ());
        let events = std::sync::Arc::new(Mutex::new(Vec::<(usize, usize)>::new()));
        let e = events.clone();
        let mut d = Dev::default();
        d.parts.push(Part {
            index: 0, be: crate::expert_cache::tests::copy_stub(move |src, dst| { e.lock().unwrap().push((src.len(), dst as usize)); Ok(()) }),
            ts: vec![], x: empty(), y: empty(), stage: empty(), bytes: 0, budget: 1 << 20, room: 0, device: 0, hits: 0, fills: 0,
            scr: Mutex::new(empty()), slots: Mutex::new(empty()), host_stage: Mutex::new(None), free_ts: Default::default(), arena: vec![], dense: None,
        });
        crate::weights::NO_FIT.set(true);
        crate::weights::COLD_SKIP.set(true);
        crate::weights::COLD_BYTES.set(0);
        let mut calls = 0usize;
        let mut requests = Vec::new();
        // 1000 MiB-equivalent headroom at the layer check; after the first chunk the simulated
        // external drop leaves 90, below the reserve threshold (100) even with need = 0.
        let outcome = d.preload_experts_guarded(&up, &down, 2, |req| {
            calls += 1;
            requests.push(req);
            let available = if calls >= 3 { 90 } else { 1000 };
            if available < 100 + req.need_bytes + req.transient_bytes { return Err("availability dropped between chunks".into()); }
            Ok(48)
        });
        assert_eq!(calls, 3, "layer check, first chunk, then refusal on the second chunk");
        assert_eq!((requests[2].need_bytes, requests[2].transient_bytes), (0, 48), "reserve check with conservative in-flight guard");
        assert_eq!(outcome, PreloadOutcome { experts: 0, uploaded_bytes: 0, stopped: Some("availability dropped between chunks".into()) });
        assert_eq!(events.lock().unwrap().len(), 1, "only the first chunk was uploaded before the drop");
        assert_eq!(d.parts[0].bytes, 0, "failed layer must not consume budget");
        assert!(d.nemo_bulk.is_empty() && d.ex.is_empty() && d.exs.is_empty() && d.parts[0].ts.is_empty());
        let touched: usize = events.lock().unwrap().iter().map(|x| x.0).sum();
        assert_eq!(crate::weights::COLD_BYTES.get(), touched, "touched source chunk pages must be colded before rollback");
        crate::weights::NO_FIT.set(false);
        crate::weights::COLD_SKIP.set(false);
        crate::weights::COLD_BYTES.set(0);
    }

    #[test]
    fn nemo_bulk_preload_cannot_be_replaced_by_hot_misses() {
        let up_data = vec![0u8; 96];
        let dn_data = vec![0u8; 96];
        let up = Mat { data: &up_data, ty: GgmlType::F32, rows: 8, cols: 3, cpu: true, gpu: None, scale: 1.0 };
        let down = Mat { data: &dn_data, ty: GgmlType::F32, rows: 6, cols: 4, cpu: true, gpu: None, scale: 1.0 };
        let empty = || Buf::new(0, 0, ());
        let events = std::sync::Arc::new(Mutex::new(Vec::<(usize, usize)>::new()));
        let e = events.clone();
        let mut d = Dev::default();
        d.parts.push(Part {
            index: 0, be: crate::expert_cache::tests::copy_stub(move |src, dst| { e.lock().unwrap().push((src.len(), dst as usize)); Ok(()) }),
            ts: vec![], x: empty(), y: empty(), stage: empty(), bytes: 0, budget: 1 << 20, room: 0, device: 0, hits: 0, fills: 0,
            scr: Mutex::new(empty()), slots: Mutex::new(empty()), host_stage: Mutex::new(None), free_ts: Default::default(), arena: vec![], dense: None,
        });
        assert_eq!(d.preload_experts(&up, &down, 2), 2);
        let writes = events.lock().unwrap().len();
        // Simulate frequent misses after the preload entries have aged past
        // the 96-lookup victim exclusion window.
        d.now += 128;
        let new_up = [1u8; 48];
        let new_down = [2u8; 48];
        let candidates = [[(&new_up[..], up.ty, 4, 3, 1.), (&new_down[..], down.ty, 3, 4, 1.)]];
        for _ in 0..5 {
            assert_eq!(d.admit(&candidates), None);
        }
        assert_eq!(events.lock().unwrap().len(), writes);
        assert!(d.ex.contains_key(&(up.data.as_ptr() as usize)));
        assert!(d.ex.contains_key(&(down.data.as_ptr() as usize)));
    }

    #[test]
    fn guarded_preload_does_not_recharge_layer_bytes_already_reflected_in_available() {
        let up_data = vec![0u8; 96];
        let dn_data = vec![0u8; 96];
        let up = Mat { data: &up_data, ty: GgmlType::F32, rows: 8, cols: 3, cpu: true, gpu: None, scale: 1.0 };
        let down = Mat { data: &dn_data, ty: GgmlType::F32, rows: 6, cols: 4, cpu: true, gpu: None, scale: 1.0 };
        let empty = || Buf::new(0, 0, ());
        let events = std::sync::Arc::new(Mutex::new(Vec::<(usize, usize)>::new()));
        let e = events.clone();
        let mut d = Dev::default();
        d.parts.push(Part {
            index: 0, be: crate::expert_cache::tests::copy_stub(move |src, dst| { e.lock().unwrap().push((src.len(), dst as usize)); Ok(()) }),
            ts: vec![], x: empty(), y: empty(), stage: empty(), bytes: 0, budget: 1 << 20, room: 0, device: 0, hits: 0, fills: 0,
            scr: Mutex::new(empty()), slots: Mutex::new(empty()), host_stage: Mutex::new(None), free_ts: Default::default(), arena: vec![], dense: None,
        });
        // Layer check sees 1000 available and admits the 192-byte layer against reserve 100.
        // The layer buffer allocation then reflects in MemAvailable: 250 remains, below
        // reserve + full layer (292) but above reserve + in-flight pending at every chunk
        // (100 + 144 = 244), so the admitted layer must not spuriously roll back.
        let mut calls = 0usize;
        let mut requests = Vec::new();
        let outcome = d.preload_experts_guarded(&up, &down, 2, |req| {
            calls += 1;
            requests.push(req);
            let available = if calls == 1 { 1000 } else { 250 };
            if available < 100 + req.need_bytes + req.transient_bytes {
                return Err("spurious refusal from reflected allocation".into());
            }
            Ok(48)
        });
        assert_eq!(outcome, PreloadOutcome { experts: 2, uploaded_bytes: 192, stopped: None });
        assert_eq!(calls, 5, "layer check + 4 chunks");
        assert!(requests[1..].iter().all(|r| r.need_bytes == 0), "already-reflected layer bytes are not re-charged");
        assert_eq!(requests[1..].iter().map(|r| r.transient_bytes).collect::<Vec<_>>(), vec![0, 48, 96, 144]);
        assert_eq!(d.parts[0].bytes, 192);
        assert_eq!(events.lock().unwrap().len(), 4);
    }

    #[test]
    fn guarded_preload_pending_inflight_bytes_stop_layer_when_headroom_shrinks() {
        let up_data = vec![0u8; 96];
        let dn_data = vec![0u8; 96];
        let up = Mat { data: &up_data, ty: GgmlType::F32, rows: 8, cols: 3, cpu: true, gpu: None, scale: 1.0 };
        let down = Mat { data: &dn_data, ty: GgmlType::F32, rows: 6, cols: 4, cpu: true, gpu: None, scale: 1.0 };
        let empty = || Buf::new(0, 0, ());
        let events = std::sync::Arc::new(Mutex::new(Vec::<(usize, usize)>::new()));
        let e = events.clone();
        let mut d = Dev::default();
        d.parts.push(Part {
            index: 0, be: crate::expert_cache::tests::copy_stub(move |src, dst| { e.lock().unwrap().push((src.len(), dst as usize)); Ok(()) }),
            ts: vec![], x: empty(), y: empty(), stage: empty(), bytes: 0, budget: 1 << 20, room: 0, device: 0, hits: 0, fills: 0,
            scr: Mutex::new(empty()), slots: Mutex::new(empty()), host_stage: Mutex::new(None), free_ts: Default::default(), arena: vec![], dense: None,
        });
        // After the first chunk, available is 130: enough for reserve alone (100), but the 48-byte
        // in-flight guard is charged until sync, leaving 82 < 100, so the second chunk is refused
        // and the layer rolls back. The guard is intentionally conservative (may refuse near an
        // exact reserve rather than risk lazy-commit backend overcommit).
        let mut calls = 0usize;
        let mut requests = Vec::new();
        let outcome = d.preload_experts_guarded(&up, &down, 2, |req| {
            calls += 1;
            requests.push(req);
            let available = if calls == 1 { 1000 } else { 130 };
            if available < 100 + req.need_bytes + req.transient_bytes { return Err("pending inflight headroom".into()); }
            Ok(48)
        });
        assert_eq!(calls, 3, "layer check, first chunk, refused second chunk");
        assert_eq!((requests[2].need_bytes, requests[2].transient_bytes), (0, 48));
        assert_eq!(outcome, PreloadOutcome { experts: 0, uploaded_bytes: 0, stopped: Some("pending inflight headroom".into()) });
        assert_eq!(events.lock().unwrap().len(), 1, "only the first chunk was queued before refusal");
        assert_eq!(d.parts[0].bytes, 0);
        assert!(d.nemo_bulk.is_empty() && d.ex.is_empty() && d.exs.is_empty() && d.parts[0].ts.is_empty());
    }

    #[test]
    fn preload_inflight_pending_resets_after_bounded_sync() {
        let up_data = vec![0u8; 192];
        let up = Mat { data: &up_data, ty: GgmlType::F32, rows: 4, cols: 12, cpu: true, gpu: None, scale: 1.0 };
        let events = std::sync::Arc::new(Mutex::new(Vec::<(usize, usize)>::new()));
        let e = events.clone();
        let be = crate::expert_cache::tests::copy_stub(move |src, dst| { e.lock().unwrap().push((src.len(), dst as usize)); Ok(()) });
        let dst = Buf::new(0x2000, 192, ());
        let mut requests = Vec::new();
        let mut chunk_limit = 48usize;
        let mut inflight = 0usize;
        let mut admit = |req: PreloadRequest| { requests.push(req); Ok(48) };
        // A 100-byte sync window: the third 48-byte chunk crosses it, syncs, and clears pending.
        let soa = preload_upload_tensor(&*be, &up, 4, 48, 48, &dst, false, false, None, 4, 192, &mut admit, &mut chunk_limit, &mut inflight, 100).ok().unwrap();
        assert!(!soa);
        assert_eq!(requests.len(), 4);
        assert!(requests.iter().all(|r| r.need_bytes == 0));
        let pending: Vec<_> = requests.iter().map(|r| r.transient_bytes).collect();
        assert_eq!(pending, vec![0, 48, 96, 0], "conservative in-flight guard resets only when the bounded sync runs");
        assert_eq!(inflight, 48, "the final chunk stays pending until layer-end sync");
        assert_eq!(events.lock().unwrap().len(), 4);
    }

    #[test]
    fn preload_stride_above_chunk_limit_uploads_one_expert_per_chunk() {
        let up_data = vec![0u8; 96];
        let dn_data = vec![0u8; 96];
        let up = Mat { data: &up_data, ty: GgmlType::F32, rows: 8, cols: 3, cpu: true, gpu: None, scale: 1.0 };
        let down = Mat { data: &dn_data, ty: GgmlType::F32, rows: 6, cols: 4, cpu: true, gpu: None, scale: 1.0 };
        let empty = || Buf::new(0, 0, ());
        let events = std::sync::Arc::new(Mutex::new(Vec::<(usize, usize)>::new()));
        let e = events.clone();
        let mut d = Dev::default();
        d.parts.push(Part {
            index: 0, be: crate::expert_cache::tests::copy_stub(move |src, dst| { e.lock().unwrap().push((src.len(), dst as usize)); Ok(()) }),
            ts: vec![], x: empty(), y: empty(), stage: empty(), bytes: 0, budget: 1 << 20, room: 0, device: 0, hits: 0, fills: 0,
            scr: Mutex::new(empty()), slots: Mutex::new(empty()), host_stage: Mutex::new(None), free_ts: Default::default(), arena: vec![], dense: None,
        });
        // Caller/PSI returns 16, below the 48-byte per-expert stride: one expert stays the atomic
        // minimum and the effective limit/request advertises 48 bytes (accounted, not silently
        // exceeded).
        let mut requests = Vec::new();
        let outcome = d.preload_experts_guarded(&up, &down, 2, |req| { requests.push(req); Ok(16) });
        assert_eq!(outcome, PreloadOutcome { experts: 2, uploaded_bytes: 192, stopped: None });
        assert_eq!(events.lock().unwrap().iter().map(|x| x.0).collect::<Vec<_>>(), vec![48, 48, 48, 48]);
        assert_eq!(requests[1..].iter().map(|r| r.need_bytes).collect::<Vec<_>>(), vec![0, 0, 0, 0]);
        assert_eq!(requests[1..].iter().map(|r| r.max_chunk_bytes).collect::<Vec<_>>(), vec![48, 48, 48, 48],
            "effective chunk limit is at least one atomic expert even when the caller returns 16");
        assert_eq!(requests[1..].iter().map(|r| r.transient_bytes).collect::<Vec<_>>(), vec![0, 48, 96, 144]);
        assert_eq!(d.parts[0].bytes, 192);
    }

    #[test]
    fn guarded_preload_reports_budget_exhaustion_as_a_stop() {
        let up_data = vec![0u8; 96];
        let dn_data = vec![0u8; 96];
        let up = Mat { data: &up_data, ty: GgmlType::F32, rows: 8, cols: 3, cpu: true, gpu: None, scale: 1.0 };
        let down = Mat { data: &dn_data, ty: GgmlType::F32, rows: 6, cols: 4, cpu: true, gpu: None, scale: 1.0 };
        let empty = || Buf::new(0, 0, ());
        let mut d = Dev::default();
        d.parts.push(Part {
            index: 0, be: crate::expert_cache::tests::copy_stub(|_, _| Ok(())),
            ts: vec![], x: empty(), y: empty(), stage: empty(), bytes: 0, budget: 100, room: 0, device: 0, hits: 0, fills: 0,
            scr: Mutex::new(empty()), slots: Mutex::new(empty()), host_stage: Mutex::new(None), free_ts: Default::default(), arena: vec![], dense: None,
        });
        let outcome = d.preload_experts_guarded(&up, &down, 2, |_| Ok(48));
        assert_eq!(outcome.experts, 0);
        assert!(outcome.stopped.is_some(), "budget exhaustion must stop preloading instead of silently retrying every layer");
        assert_eq!(d.parts[0].bytes, 0);
    }

    #[test]
    fn host_stride_packs_aligned_cells_without_shrinking_live_entries() {
        let stride = host_stride(0, 1_600_001);
        assert!(stride >= 1_600_001 && stride < HOST_CELL);
        assert_eq!(stride % 256, 0);
        assert_eq!(host_stride(stride, 1_200_000), stride);
        assert_eq!(host_stride(stride, HOST_CELL), HOST_CELL);
    }
    #[test]
    fn host_cache_victim_respects_layer_fair_share() {
        let cell = |key, stamp, layer| HostCell { key, len: 64, stamp, layer };
        let cache = |cells: [Vec<HostCell>; 2]| HostCache { stride: HOST_CELL, cells, map: Default::default(), stamp: 0 };
        // Own layer's oldest untouched cell wins over another layer's older cell.
        let c = cache([vec![cell(1, 1, 1), cell(2, 10, 2)], vec![cell(3, 0, 2), cell(4, 5, 1)]]);
        assert_eq!(c.victim(20, 1), Some((0, 0)));
        // No own cells: donate only from a layer above total_cells / active_layers (4 / 3 = 1).
        let c = cache([vec![cell(1, 1, 2), cell(2, 2, 2)], vec![cell(3, 3, 2), cell(4, 0, 3)]]);
        assert_eq!(c.victim(20, 1), Some((0, 0)), "layer 2 has 3 cells, layer 3 only 1");
        // No layer above its fair share: borrow the oldest untouched cell, never a free one.
        let c = cache([vec![cell(1, 1, 2), cell(0, 0, 0)], vec![cell(2, 2, 3), cell(0, 0, 0), cell(0, 0, 0)]]);
        assert_eq!(c.victim(20, 1), Some((0, 0)), "fallback ignores free cells");
        // Cells touched in the current call are protected; all-protected returns None.
        let c = cache([vec![cell(1, 20, 1), cell(2, 20, 2)], vec![cell(3, 20, 2), cell(4, 10, 3)]]);
        assert_eq!(c.victim(20, 1), Some((1, 1)), "only the untouched layer-3 cell is evictable");
        let c = cache([vec![cell(1, 20, 1), cell(2, 21, 2)], vec![cell(3, 22, 2), cell(4, 23, 3)]]);
        assert_eq!(c.victim(20, 1), None, "all cells are protected hits");
    }

    #[test]
    fn gpu_fraction_takes_one_value_or_a_pair() {
        let gb = |n: usize| n << 30;
        assert_eq!([gpu_fraction("", gb(4)), gpu_fraction("0.9", gb(4)), gpu_fraction("x", gb(4))], [0.8, 0.9, 0.8]);
        assert_eq!([gpu_fraction("0.6,0.9", gb(4)), gpu_fraction("0.6, 0.9", gb(11))], [0.6, 0.9]);
    }
    #[test]
    fn plain_first_reserves_the_state() {
        let budget = 1 << 30;
        assert!(plain_first_fits(0, 100, budget, 100 + STATE_RESERVE));
        assert!(!plain_first_fits(0, 100, budget, 100 + STATE_RESERVE - 1)); // free VRAM too low
        assert!(!plain_first_fits(budget, 100, budget, 1 << 40));            // budget full
    }
    #[test]
    fn plain_first_env_zero_is_off() {
        assert!(!plain_first_enabled_from(None));
        assert!(!plain_first_enabled_from(Some("0")));
        assert!(plain_first_enabled_from(Some("1")));
    }
    /// `--vram-margin` caps each part's weight budget at `free - margin`; without one the fraction's budget stands
    /// (the other model families keep theirs). An architecture's reserve comes off first, so the buffers allocated
    /// after the budget keep their room too.
    #[test]
    fn budget_leaves_the_vram_margin_free() {
        let mib = 1 << 20;
        // The fraction's budget when it already leaves the margin free.
        assert_eq!(capped_budget(6 << 30, 8 << 30, 512 * mib, 0), 6 << 30);
        // Capped by the margin: free less 512 MB, as `--vram-margin 512` should.
        assert_eq!(capped_budget(8 << 30, 8 << 30, 512 * mib, 0), (8 << 30) - 512 * mib);
        // No margin given: the budget stands.
        assert_eq!(capped_budget(8 << 30, 8 << 30, 0, 0), 8 << 30);
        // A card with less free VRAM than the margin: no weight budget rather than a negative one.
        assert_eq!(capped_budget(1 << 30, 256 * mib, 512 * mib, 0), 0);
        // The reserve comes off on top of the margin, whether the fraction's budget or the cap binds.
        assert_eq!(capped_budget(5 << 30, 8 << 30, 512 * mib, 1 << 30), 5 << 30);
        assert_eq!(capped_budget(8 << 30, 8 << 30, 512 * mib, 1 << 30), (8 << 30) - 512 * mib - (1 << 30));
        assert_eq!(capped_budget(8 << 30, 8 << 30, 0, 1 << 30), 7 << 30);
        // A reserve and margin larger than free VRAM: no weight budget, not a wrapped one.
        assert_eq!(capped_budget(8 << 30, 1 << 30, 512 * mib, 1 << 30), 0);
        // Unified explicit budgets are capped by live MemAvailable and the reserve, not by the heap size.
        let cap = unified_budget_cap(60 << 30, 48 << 30, Some(44 << 30));
        assert_eq!(cap, 44 << 30);
        assert_eq!(capped_budget((54.0e9) as usize, cap, 0, 12 << 30), (32 << 30));
        // Bounded 1.5 / 4.5 / 8 GB slice budgets are untouched when headroom is ample.
        for gb in [1.5f64, 4.5, 8.0] {
            let want = (gb * 1e9) as usize;
            assert_eq!(capped_budget(want, unified_budget_cap(60 << 30, 48 << 30, Some(44 << 30)), 0, 8 << 30), want);
        }
        // Without telemetry the driver's free figure still caps an explicit budget below the heap.
        assert_eq!(unified_budget_cap(60 << 30, 48 << 30, None), 48 << 30);
        assert_eq!(capped_budget((54.0e9) as usize, unified_budget_cap(60 << 30, 48 << 30, None), 0, 0), 48 << 30);
        // Degenerate memory queries (driver returned (1,1)) fail closed to ~0 rather than the heap.
        assert_eq!(unified_budget_cap(60 << 30, 1, None), 1);
    }
    /// A non-unified (discrete) part uses the same `capped_budget`; restoring the host K/V cap at
    /// 262,144 rows keeps the omitted-`--ctx` reserve small enough that a 6 GiB budget on a
    /// 20 GiB-free card is preserved, instead of being zeroed by 16 GiB of unused trained-context KV.
    #[test]
    fn non_unified_budget_is_not_zeroed_by_unused_trained_context_host_kv() {
        let cfg = crate::nemochonk::memory::target_config(1_048_576);
        let b = crate::nemochonk::memory::reserve_breakdown(&cfg, &crate::nemochonk::memory::ReserveOptions::default());
        // Check the capped terms directly, independently of draft and scratch allowances.
        assert_eq!(b.host_kv, 5 << 30);
        assert_eq!(b.host_kv_growth, 256 << 20);
        assert_eq!(capped_budget(6 << 30, 20 << 30, 0, b.total), 6 << 30);
        let old_reserve = b.total - b.host_kv - b.host_kv_growth + (20 << 30) + (1 << 30);
        assert_eq!(capped_budget(6 << 30, 20 << 30, 0, old_reserve), 0, "old accounting zeroed the discrete budget");
    }
    /// Gemma 4, Kolibri and Raon have a measured reserve that grows with `--ctx` and the chunk; the architectures
    /// without one keep the budget `free - margin`, which no `--ctx` or chunk changes.
    #[test]
    fn measured_reserves_cover_the_measured_points() {
        let mib = 1usize << 20;
        // (arch, ctx, chunk, MiB measured outside the budget): each estimate must cover its measurement.
        for (arch, ctx, chunk, got) in [("gemma4", 8192, 256, 83), ("gemma4", 16384, 1024, 134), ("gemma4", 32768, 256, 83),
            (crate::kolibri::ARCH, 8192, 1024, 332), (crate::kolibri::ARCH, 16384, 1024, 370),
            (crate::raon::ARCH, 8192, 256, 104), (crate::raon::ARCH, 16384, 1024, 174)] {
            let est = super::reserve_for(arch, ctx, chunk);
            assert!(est >= got * mib && est <= 2 * got * mib, "{arch} ctx {ctx} chunk {chunk}: {} MiB for {got}", est / mib);
        }
        // Not measured yet: 0, the fraction's room alone.
        for arch in ["glm5-next", "deepseek41", crate::hy4::ARCH, crate::gigachat4::ARCH, crate::inkling2::ARCH] {
            assert_eq!(super::reserve_for(arch, 65536, 4096), 0, "{arch}");
        }
        // The formula's shape: fixed + per_chunk_token * chunk + per_ctx_token * ctx.
        assert_eq!(super::reserve_for("", 0, 0), 0);
    }
    /// Serializes tests that mutate the process-global reserve/reserve-split statics so parallel
    /// test threads cannot interleave; poison-safe and resets the globals before returning.
    #[cfg(test)]
    static RESERVE_TEST_LOCK: Mutex<()> = Mutex::new(());
    #[cfg(test)]
    fn reserve_test_guard() -> std::sync::MutexGuard<'static, ()> {
        let guard = RESERVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        super::dev_set_reserve(0);
        guard
    }
    #[test]
    fn released_budget_respects_request_and_unified_cap() {
        let empty = || Buf::new(0, 0, ());
        let mut d = Dev::default();
        d.parts.push(Part {
            index: 0, be: crate::expert_cache::tests::copy_stub(|_, _| Ok(())), ts: vec![], x: empty(), y: empty(),
            stage: empty(), bytes: 0, budget: 4, room: 0, device: 0, hits: 0, fills: 0,
            scr: Mutex::new(empty()), slots: Mutex::new(empty()), host_stage: Mutex::new(None), free_ts: Default::default(), arena: vec![], dense: None,
        });
        d.add_budget(3);
        assert_eq!(d.parts[0].budget, 4); // discrete
        d.unified_budget = Some((6, 10, 6));
        d.add_budget(1);
        assert_eq!(d.parts[0].budget, 5);
        d.add_budget(4);
        assert_eq!(d.parts[0].budget, 6);
        d.add_budget(1);
        assert_eq!(d.parts[0].budget, 6);
    }
    #[test]
    fn upload_to_charges_actual_device_bytes_for_f16_conversion() {
        let empty = || Buf::new(0, 0, ());
        let mut d = Dev::default();
        d.parts.push(Part {
            index: 0, be: crate::expert_cache::tests::copy_stub(|_, _| Ok(())), ts: vec![], x: empty(), y: empty(),
            stage: empty(), bytes: 0, budget: 1 << 20, room: 0, device: 0, hits: 0, fills: 0,
            scr: Mutex::new(empty()), slots: Mutex::new(empty()), host_stage: Mutex::new(None), free_ts: Default::default(), arena: vec![], dense: None,
        });
        // 4 x 8 F16 = 32 values = 64 source bytes; Backend::upload stores them as F32 = 128 device bytes.
        let f16 = vec![0u8; 64];
        let id = d.upload_to(0, &f16, GgmlType::F16, 4, 8, 1.0, false).unwrap();
        assert_eq!(d.tensor(id).ty, GgmlType::F32, "F16 is converted to F32 by upload");
        assert_eq!(d.parts[0].bytes, 128, "device budget must charge the 2x F32 allocation, not source bytes");
        // Plain F32 allocation is unchanged: source bytes = device bytes.
        let f32 = vec![0u8; 128];
        d.upload_to(0, &f32, GgmlType::F32, 4, 8, 1.0, false).unwrap();
        assert_eq!(d.parts[0].bytes, 128 + 128);
    }
    /// The public setter `Engine::own_reserve` calls reaches the same value `open` reads into `capped_budget`, and
    /// a run that never sets one keeps 0.
    #[test]
    fn dev_set_reserve_reaches_the_budget() {
        let _g = reserve_test_guard();
        let mib = 1 << 20;
        assert_eq!(reserve(), 0);
        super::dev_set_reserve(768 * mib);
        assert_eq!(reserve(), 768 * mib);
        assert_eq!(capped_budget(8 << 30, 8 << 30, 512 * mib, reserve()), (8 << 30) - 512 * mib - 768 * mib);
        super::dev_set_reserve(0);
        assert_eq!(reserve(), 0);
    }
    #[test]
    fn reserve_split_uses_device_only_for_discrete_and_full_for_unified_and_legacy() {
        let _g = reserve_test_guard();
        let mib = 1usize << 20;
        let gib = 1usize << 30;
        let cfg = crate::nemochonk::memory::target_config(180_000);
        let opts = |chunk, backend| crate::nemochonk::memory::ReserveOptions {
            chunk, host_sparse_backend: backend, ..crate::nemochonk::memory::ReserveOptions::default()
        };
        use crate::nemochonk::memory::HostSparseBackend::{Cuda, None as NoSparse, Vulkan};
        let base = crate::nemochonk::memory::reserve_breakdown(&cfg, &opts(2048, NoSparse));
        let cap = (180_000 + 128usize).next_multiple_of(16_384);
        let expected_vulkan_sparse = 8 * cap * 640 * 4;
        assert!(expected_vulkan_sparse > 3 * gib && expected_vulkan_sparse < 4 * gib);
        let expected_cuda_sparse = 8 * 32_768 * 640 * 4;
        assert_eq!(expected_cuda_sparse, 640 * mib);
        // Discrete Vulkan at chunk 2048 (and chunk 1024): host_sparse is a device allocation
        // (NemoSparse be.alloc) and is included in device_only; host K/V etc. stay excluded.
        for chunk in [1024usize, 2048] {
            let chunk_base = crate::nemochonk::memory::reserve_breakdown(&cfg, &opts(chunk, NoSparse));
            let breakdown = crate::nemochonk::memory::reserve_breakdown(&cfg, &opts(chunk, Vulkan));
            assert_eq!(breakdown.host_sparse, expected_vulkan_sparse, "chunk {chunk} Vulkan host_sparse");
            assert_eq!(breakdown.device_only, chunk_base.device_only + expected_vulkan_sparse,
                "device_only must include the ~3.44 GiB host_sparse at chunk {chunk}");
            assert_eq!(breakdown.total, chunk_base.total + expected_vulkan_sparse);
            let (full, device) = (breakdown.total, breakdown.device_only);
            assert!(device > 0 && device < full, "device-only reserve is a strict subset: {device} vs {full}");
            // 16 GiB-free discrete card at ctx=180k: host-only K/V is excluded, but the device
            // reserve (now including host_sparse) still leaves a positive explicit budget.
            let capped = capped_budget(6 * gib, 16 * gib, 0, device);
            assert_eq!(capped, (6 * gib).min((16 * gib).saturating_sub(device)));
            assert!(capped > 0, "device-only reserve {} MiB must leave room on a 16 GiB-free card", device / mib);
            assert!(capped_budget(6 * gib, 16 * gib, 0, full) < capped,
                "full reserve includes host RAM terms and caps the VRAM budget more tightly");
            // Unified budgets keep deducting the full reserve from the heap/driver/live cap.
            assert_eq!(budget_reserve(true, full, Some(device)), full);
            assert_eq!(budget_reserve(false, full, Some(device)), device);
        }
        // CUDA: capped 32,768-row cache (~640 MiB) is also included in device_only.
        let cuda = crate::nemochonk::memory::reserve_breakdown(&cfg, &opts(2048, Cuda));
        assert_eq!(cuda.host_sparse, expected_cuda_sparse);
        assert_eq!(cuda.device_only, base.device_only + expected_cuda_sparse);
        assert!(cuda.device_only > base.device_only && cuda.device_only < cuda.total);
        // Other architectures (no split set) keep the legacy single-reserve behavior.
        let (full, device) = (base.total, base.device_only);
        assert_eq!(budget_reserve(false, full, None), full);
        assert_eq!(budget_reserve(true, full, None), full);
        // The global setter reaches the split, and `dev_set_reserve` clears it back to legacy.
        set_reserve_split(full, device);
        assert_eq!(reserve(), full);
        assert_eq!(budget_reserve(false, reserve(), reserve_device_split()), device);
        set_reserve(8 * gib);
        assert_eq!(reserve(), 8 * gib);
        assert_eq!(budget_reserve(false, reserve(), reserve_device_split()), 8 * gib, "legacy split unset falls back to full reserve");
        set_reserve(0);
        assert_eq!(reserve(), 0);
        assert_eq!(budget_reserve(false, reserve(), reserve_device_split()), 0);
    }

    #[test]
    fn heap_upload_keeps_host_bytes_when_the_model_exceeds_ram() {
        // A load-time repack lives on the heap; the CPU paths read it after the upload. With `fits_ram` false, `cold`
        // (MADV_DONTNEED) would zero-fill its pages.
        let empty = || Buf::new(0, 0, ());
        let mut d = Dev::default();
        d.parts.push(Part { index: 0, be: crate::expert_cache::tests::copy_stub(|_, _| Ok(())), ts: vec![], x: empty(), y: empty(),
            stage: empty(), bytes: 0, budget: 1 << 30, room: 1 << 30, device: 0, hits: 0, fills: 0,
            scr: Mutex::new(empty()), slots: Mutex::new(empty()), host_stage: Mutex::new(None), free_ts: Default::default(), arena: vec![], dense: None });
        let heap: Vec<u8> = (0..4usize << 20).map(|i| (i % 251) as u8 + 1).collect();
        crate::weights::NO_FIT.set(true);
        let src = [0u8; 64];
        let id = d.upload_heap(&src, &heap, GgmlType::F32, 1024, 1024, 1.0);
        crate::weights::NO_FIT.set(false);
        assert!(id.is_some());
        assert!(heap.iter().enumerate().all(|(i, &b)| b == (i % 251) as u8 + 1), "heap bytes dropped after the upload");
    }
    #[test]
    fn a_second_model_of_the_file_shares_the_copy_of_a_repacked_matrix() {
        // Each model repacks a tensor onto a heap of its own; the copy in VRAM is found under the tensor in the file.
        let empty = || Buf::new(0, 0, ());
        let mut d = Dev::default();
        d.parts.push(Part { index: 0, be: crate::expert_cache::tests::copy_stub(|_, _| Ok(())), ts: vec![], x: empty(), y: empty(),
            stage: empty(), bytes: 0, budget: 1 << 30, room: 1 << 30, device: 0, hits: 0, fills: 0,
            scr: Mutex::new(empty()), slots: Mutex::new(empty()), host_stage: Mutex::new(None), free_ts: Default::default(), arena: vec![], dense: None });
        let (tensor, other) = ([0u8; 64], [0u8; 64]);
        let first: Vec<u8> = (0..4usize << 20).map(|i| (i % 251) as u8 + 1).collect();
        let id = d.upload_heap(&tensor, &first, GgmlType::F32, 1024, 1024, 1.0);
        assert!(id.is_some());
        let bytes = d.bytes();
        let second = first.clone();
        assert_eq!(d.upload_heap(&tensor, &second, GgmlType::F32, 1024, 1024, 1.0), id, "a second upload of one tensor");
        assert_eq!(d.bytes(), bytes, "VRAM grew for a tensor that is already there");
        // Another tensor gets a copy of its own, also when its repack lands on the first one's heap bytes.
        assert_ne!(d.upload_heap(&other, &first, GgmlType::F32, 1024, 1024, 1.0), id);
        assert!(d.bytes() > bytes);
    }
    #[test]
    fn expert_group_is_consumed_on_a_cache_hit() {
        let mut d = Dev::default();
        let data = vec![0u8; 8];
        let k = data.as_ptr() as usize;
        d.ex.insert(k, 0);
        d.exs.push((0, k, 1, 1.0));
        assert_eq!(d.expert_grouped((0x1000, 64), &data, GgmlType::F32, 0, 0, 1.0, false), Some(0));
        assert!(d.group.is_none());
    }
    #[test]
    fn split_replay_restores_payloads_and_decode_uploads() {
        use std::sync::{Arc, atomic::{AtomicBool, Ordering}};
        const NE: usize = 64;
        let data: Vec<_> = (0u32..(6 * NE) as u32).flat_map(u32::to_le_bytes).collect();
        let stack = |i: usize| Mat { data: &data[i*NE*4..(i+1)*NE*4], ty: GgmlType::F32, rows: NE,
            cols: 1, cpu: false, gpu: None, scale: (i + 1) as f32 };
        let layers = [[stack(0), stack(1), stack(2)], [stack(3), stack(4), stack(5)]];
        let order: Vec<Vec<usize>> = [0, 0, 17, 13, 29, 28, 6, 21].map(|start| (start..start+32).collect()).into();
        let grouped = [0, 2, 4, 6, 1, 3, 5, 7];
        // A full two-card pool. Each copy records the source bytes at the
        // destination address, independently of the cache's lookup table.
        let make = || {
            let mut d = Dev { now: 512, lookups: 512, ..Dev::default() };
            let mem = Arc::new(Mutex::new(vec![vec![]; 192]));
            let fail = Arc::new(AtomicBool::new(false));
            for device in 0..2 {
                let bytes = mem.clone();
                let reject = fail.clone();
                let be = crate::expert_cache::tests::copy_stub(move |src, addr| {
                    anyhow::ensure!(!reject.load(Ordering::Relaxed), "injected failure");
                    bytes.lock().unwrap()[addr as usize] = src.to_vec();
                    Ok(())
                });
                let mut ts = vec![];
                for i in 0..96 {
                    let pos = d.exs.len();
                    let id = (device as u32) << SHIFT | i;
                    ts.push(GpuTensor::new(GgmlType::F32, 1, 1, Buf::new(pos as u64, 4, ())));
                    d.ex.insert(pos, pos);
                    d.exs.push((id, pos, pos as u64, 1.0));
                }
                let empty = || Buf::new(0, 0, ());
                d.parts.push(Part { index: device, be, ts, x: empty(), y: empty(), stage: empty(), bytes: 384, budget: 384, room: 0,
                    device, hits: 0, fills: 0, scr: Mutex::new(empty()), slots: Mutex::new(empty()), host_stage: Mutex::new(None), free_ts: Default::default(), arena: vec![], dense: None });
            }
            (d, mem, fail)
        };
        let prefill = |d: &mut Dev, schedule: &[usize]| {
            let saved = Snapshot { slots: d.exs.clone(), now: d.now, lookups: d.lookups };
            for &step in schedule {
                let mut victims = Victims::default();
                let before = d.now;
                for &e in &order[step] {
                    for stack in layers[step % 2] {
                        let m = stack.expert_host(e, NE);
                        d.expert_before(m.data, m.ty, 1, 1, m.scale, true, before, Some(&mut victims), false).unwrap();
                    }
                }
            }
            saved
        };
        let (mut main, expected, _) = make();
        prefill(&mut main, &[0, 1, 2, 3, 4, 5, 6, 7]);
        let (mut fixed, actual, fail) = make();
        let saved = prefill(&mut fixed, &grouped);
        let card = |d: &Dev, k: usize| d.ex.get(&k).map(|&p| gpu_of(d.exs[p].0));
        let moved = main.ex.keys().filter(|&&k| fixed.ex.contains_key(&k) && card(&main, k) != card(&fixed, k)).count();
        assert!(moved > 0, "grouped order must change placement");
        // The arithmetic path depends on whether six experts can run on
        // one card. Compare identical requests resident in both schedules.
        let dispatch = |d: &Dev| {
            let mut paths = Vec::new();
            for stacks in layers {
                for start in 0..=NE-6 {
                    let ids: Option<Vec<_>> = (start..start+6).flat_map(|e| stacks.map(|m| m.expert_host(e, NE)))
                        .map(|m| d.ex.get(&(m.data.as_ptr() as usize)).map(|&p| d.exs[p].0)).collect();
                    paths.push(ids.map(|ids| batch_card(true, ids.into_iter().map(Some)).is_some()));
                }
            }
            paths
        };
        let baseline = dispatch(&main);
        let changed = baseline.iter().zip(dispatch(&fixed))
            .filter(|(a, b)| a.is_some() && b.is_some() && **a != *b).count();
        assert!(changed > 0, "grouping alone must change fusion eligibility in this fixture");
        assert!(replay_order(&mut fixed, saved, &layers, NE, &order));
        assert_eq!(dispatch(&fixed), baseline);
        assert_eq!(main.exs, fixed.exs);
        assert_eq!(main.ex, fixed.ex);
        let pending = fixed.pending.len();
        assert!(pending > 0);
        fail.store(true, Ordering::Relaxed);
        assert_eq!(materialize(&mut fixed, &layers, NE), 0);
        assert_eq!(fixed.pending.len(), pending);
        fail.store(false, Ordering::Relaxed);
        assert_eq!(materialize(&mut fixed, &layers, NE), pending * 4);
        assert!(fixed.pending.is_empty());
        assert_eq!(materialize(&mut fixed, &layers, NE), 0);
        assert_eq!(*actual.lock().unwrap(), *expected.lock().unwrap());
        for &(id, ..) in &main.exs { assert_eq!(fixed.tensor(id).scale, main.tensor(id).scale); }

        let (mut lazy, _, _) = make();
        let saved = prefill(&mut lazy, &grouped);
        assert!(replay_order(&mut lazy, saved, &layers, NE, &order));
        let decode = |d: &mut Dev| {
            for p in &mut d.parts { p.fills = 0; p.hits = 0; }
            let mut steps = vec![];
            for t in 0..128 {
                let mut ids = vec![];
                for (il, stacks) in layers.iter().enumerate() {
                    for e in [6 + (t % 24) + il * 15, (17 * t + il) % NE] {
                        for stack in stacks {
                            let m = stack.expert_host(e, NE);
                            ids.push(d.expert(m.data, m.ty, 1, 1, m.scale, true).unwrap());
                        }
                    }
                }
                steps.push((ids, d.parts.iter().map(|p| (p.hits, p.fills)).collect::<Vec<_>>()));
            }
            steps
        };
        let reference = decode(&mut main);
        assert_eq!(decode(&mut fixed), reference);
        assert_eq!(main.exs, fixed.exs);
        assert_eq!(*actual.lock().unwrap(), *expected.lock().unwrap());
        let old = decode(&mut lazy);
        let uploads = |d: &Dev| d.parts.iter().map(|p| p.fills).sum::<u64>();
        assert_eq!(old.iter().map(|s| &s.0).collect::<Vec<_>>(), reference.iter().map(|s| &s.0).collect::<Vec<_>>());
        assert!(uploads(&lazy) > uploads(&main));
        eprintln!("split stub moved {moved} changed_dispatch {changed} pending {pending} decode uploads main {} lazy {} fixed {}", uploads(&main), uploads(&lazy), uploads(&fixed));
    }

    #[test]
    fn replay_hit_ages_the_slot_without_exposing_pending_bytes() {
        let mut d = Dev::default();
        let data = [0u8; 8];
        let k = data.as_ptr() as usize;
        d.ex.insert(k, 0);
        d.exs.push((0, k, 1, 1.0));
        d.now = 8;
        d.pending.insert(0);
        assert!(!d.resident(&data));
        assert_eq!(d.expert_before(&data, GgmlType::F32, 1, 2, 1.0, true, 8, None, true), Some(0));
        assert_eq!(d.exs[0], (0, k, 9, 2.0));
        assert!(!d.resident(&data));
        d.pending.remove(&0);
        assert!(d.resident(&data));
    }

    /// The pool pins and unpins its slots for as long as it runs: `ts` must not grow with the swaps, and every hole
    /// at the end is reclaimed. Drives the helpers `Dev::pin`/`unpin` use, on the vectors alone (no device).
    #[test]
    fn a_pool_swap_reuses_its_ts_position_and_reclaims_the_tail() {
        let (mut ts, mut free) = (vec![], FreeTs::new());
        let t = |i: u64| GpuTensor::new(GgmlType::F32, 1, 1, Buf::new(0x1000 + 8 * i, 8, ()));
        for i in 0..5 { take_ts(&mut ts, &mut free, t(i)); }
        assert_eq!(ts.len(), 5);
        // The order a top-only shrink gets wrong: 3 and 1 free while 4 is still live.
        give_ts(&mut ts, &mut free, 3);
        give_ts(&mut ts, &mut free, 1);
        assert_eq!((ts.len(), free.iter().copied().collect::<Vec<_>>()), (5, vec![1, 3]), "holes under a live tail stay");
        give_ts(&mut ts, &mut free, 4);
        assert_eq!((ts.len(), free.iter().copied().collect::<Vec<_>>()), (3, vec![1]), "the tail run 4, 3 is reclaimed");
        // The lowest hole is reused, so the high ones stay free for the next tail reclaim.
        assert_eq!(take_ts(&mut ts, &mut free, t(9)), 1);
        assert_eq!((ts.len(), ts[1].ptr, free.len()), (3, 0x1000 + 72, 0));
        // The tail goes as soon as its slot is freed, with no holes left behind.
        give_ts(&mut ts, &mut free, 2);
        assert_eq!((ts.len(), free.len()), (2, 0), "the tail shrinks");
        // A pool that drains ends at its starting size.
        give_ts(&mut ts, &mut free, 0);
        give_ts(&mut ts, &mut free, 1);
        assert!(ts.is_empty() && free.is_empty(), "the pool ends at its starting size");
    }

    /// A second `give_ts` of one position is a caller bug that would hand it out twice. It is ignored rather than
    /// raised: `unpin_all` runs from `Drop`, where a panic aborts. Debug builds flag it.
    #[test]
    fn a_duplicate_give_ts_does_not_hand_the_position_out_twice() {
        let (mut ts, mut free) = (vec![], FreeTs::new());
        let t = |i: u64| GpuTensor::new(GgmlType::F32, 1, 1, Buf::new(0x1000 + 8 * i, 8, ()));
        take_ts(&mut ts, &mut free, t(0));
        give_ts(&mut ts, &mut free, 0);
        // The second give is ignored: run it on a fresh set so a debug_assert here does not abort the test process.
        let mut ignored = FreeTs::new();
        ignored.insert(0);
        assert!(!ignored.insert(0), "a duplicate insert reports itself");
        assert_eq!(ignored.len(), 1);
    }

    /// Take the whole layers closest to this card's share of the remaining plain weights.
    fn layer_room(layers: &mut &[usize], budget: usize, total: usize) -> usize {
        let bytes: usize = layers.iter().sum();
        let target = (bytes as u128 * budget as u128 / total.max(1) as u128) as usize;
        let mut room = 0;
        while let Some((&size, rest)) = layers.split_first() {
            let next = room + size;
            if next > budget || next.abs_diff(target) > target.abs_diff(room) { break; }
            room = next;
            *layers = rest;
        }
        room
    }

    #[test]
    fn deepseek_splits_plain_weights_inside_the_budget() {
        let mut layers = &[6, 4][..];
        assert_eq!(layer_room(&mut layers, 16, 36), 6);
        assert_eq!(layer_room(&mut layers, 20, 20), 4);
        assert!(layers.is_empty());
        let mut layers = &[10, 10, 10][..];
        assert_eq!(layer_room(&mut layers, 0, 0), 0);
        assert_eq!(layer_room(&mut layers, 16, 20), 10);
    }

    #[test]
    fn soa_relu2_chunk_and_nemo_moe_finish_dev_match_host() {
        let Ok(be) = crate::backend::open(Some("vulkan"), 0) else {
            return eprintln!("SKIP: no vulkan backend");
        };
        if !be.supports_soa() {
            return eprintln!("SKIP: supports_soa() is false (set STRATA_VK_COOP_A8=1)");
        }
        let (x, y, stage) = (be.alloc(4 * SCRATCH).unwrap(), be.alloc(4 * SCRATCH).unwrap(), be.alloc(STAGE).unwrap());
        let scr = Mutex::new(be.alloc(1 << 20).unwrap());
        let slots = Mutex::new(Buf::new(0, 0, ()));
        let part = Part {
            index: 0, be, ts: vec![], x, y, stage, bytes: 0, budget: 256 << 20, room: 0, device: 0, hits: 0, fills: 0,
            scr, slots, host_stage: Mutex::new(None), free_ts: Default::default(), arena: vec![], dense: None,
        };
        let mut d = Dev { parts: vec![part], ..Default::default() };
        let (n_exp, nl, nf, k, lim, eps) = (4usize, 256usize, 256usize, 2usize, 16.0f32, 1e-5f32);
        let mut seed = 0xCAFE_BABE_1234_5678u64;
        fn make_mxfp4(seed: &mut u64, rows: usize, cols: usize) -> Vec<u8> {
            let mut b: Vec<u8> = (0..rows * GgmlType::MXFP4.row_bytes(cols as u64)).map(|_| {
                *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (*seed >> 33) as u8
            }).collect();
            for blk in b.chunks_exact_mut(17) { blk[0] = 123; }
            b
        }
        let up_data = make_mxfp4(&mut seed, n_exp * nf, nl);
        let dn_data = make_mxfp4(&mut seed, n_exp * nl, nf);
        let up_m = Mat { data: &up_data, ty: GgmlType::MXFP4, rows: n_exp * nf, cols: nl, cpu: true, gpu: None, scale: 1.0 };
        let dn_m = Mat { data: &dn_data, ty: GgmlType::MXFP4, rows: n_exp * nl, cols: nf, cpu: true, gpu: None, scale: 1.0 };
        assert_eq!(d.preload_experts(&up_m, &dn_m, n_exp), n_exp);
        let (_, _, _, up_soa, _) = *d.nemo_bulk.get(&(up_data.as_ptr() as usize)).unwrap();
        let (_, _, _, dn_soa, _) = *d.nemo_bulk.get(&(dn_data.as_ptr() as usize)).unwrap();
        assert!(up_soa && dn_soa, "expected MXFP4 experts to be repacked to SoA");
        // Verify Mat slice handles match registered expert ids
        let us = nf * GgmlType::MXFP4.row_bytes(nl as u64);
        let ds = nl * GgmlType::MXFP4.row_bytes(nf as u64);
        let up_e: Vec<Mat> = (0..n_exp).map(|e| {
            let s = &up_data[e * us..(e + 1) * us];
            let id = d.exs[d.ex[&(s.as_ptr() as usize)]].0;
            Mat { data: s, ty: GgmlType::MXFP4, rows: nf, cols: nl, cpu: true, gpu: Some(id), scale: 1.0 }
        }).collect();
        let dn_e: Vec<Mat> = (0..n_exp).map(|e| {
            let s = &dn_data[e * ds..(e + 1) * ds];
            let id = d.exs[d.ex[&(s.as_ptr() as usize)]].0;
            Mat { data: s, ty: GgmlType::MXFP4, rows: nl, cols: nf, cpu: true, gpu: Some(id), scale: 1.0 }
        }).collect();
        fn rf(seed: &mut u64, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| {
                *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (((*seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5) * 2.0 * scale
            }).collect()
        }
        let relu2 = |v: f32| { let c = lim * (v / lim).tanh(); if c > 0.0 { c * c } else { 0.0 } };
        let host_moe = |x: &[f32], nt: usize, sel: &[usize], pairs: &[Vec<(usize, usize, f32)>]| -> Vec<f32> {
            let mut out = vec![0f32; nt * nl];
            let mut h = vec![0f32; nf];
            let mut drow = vec![0f32; nl];
            for (i, ps) in pairs.iter().enumerate() {
                let e = sel[i];
                for &(t, _j, w) in ps {
                    let mut tmp = vec![0f32; nl];
                    let mut htmp = vec![0f32; nf];
                    for r in 0..nf {
                        dequant_row(GgmlType::MXFP4, &up_data[(e * nf + r) * GgmlType::MXFP4.row_bytes(nl as u64)..][..GgmlType::MXFP4.row_bytes(nl as u64)], &mut tmp);
                        h[r] = relu2(tmp.iter().zip(&x[t * nl..(t + 1) * nl]).map(|(a, b)| a * b).sum());
                    }
                    for r in 0..nl {
                        dequant_row(GgmlType::MXFP4, &dn_data[(e * nl + r) * GgmlType::MXFP4.row_bytes(nf as u64)..][..GgmlType::MXFP4.row_bytes(nf as u64)], &mut htmp);
                        drow[r] = htmp.iter().zip(&h).map(|(a, b)| a * b).sum();
                    }
                    for r in 0..nl { out[t * nl + r] += w * drow[r]; }
                }
            }
            out
        };
        let rel = |a: &[f32], b: &[f32]| -> f64 {
            let (n, den) = a.iter().zip(b).fold((0f64, 0f64), |(n, den), (x, y)| (n + ((*x - *y) as f64).powi(2), den + (*y as f64).powi(2)));
            (n / den.max(1e-30)).sqrt()
        };
        // 1. relu2_chunk nt=1 (moe_gemv_unique_soa with SOA_W=1)
        let x1 = rf(&mut seed, nl, 0.5);
        // The trace path uses generic rows_many rather than the routed kernel.
        // Confirm that both single and multiple rows respect the repacked layout.
        for n in [1, 3, 5] {
            let input = x1.repeat(n);
            let got = d.rows_many(&[(up_e[2], n)], &input).unwrap();
            let mut row = vec![0f32; nl];
            let mut want = Vec::new();
            for block in up_e[2].data.chunks_exact(us / nf) {
                dequant_row(GgmlType::MXFP4, block, &mut row);
                want.push(row.iter().zip(&x1).map(|(a, b)| a * b).sum::<f32>());
            }
            assert_eq!(got.len(), n * nf);
            assert!(rel(&got, &want.repeat(n)) < 2e-3, "MXFP4 SoA generic rows n={n} rel={}", rel(&got, &want.repeat(n)));
        }
        let sel1 = [2usize, 0];
        let pairs1 = vec![vec![(0usize, 0usize, 0.6f32)], vec![(0, 1, 0.4)]];
        let got1 = d.relu2_chunk(&[up_e[2], up_e[0]], &[dn_e[2], dn_e[0]], &pairs1, &x1, k, lim).expect("relu2_chunk nt=1 SoA");
        let want1 = host_moe(&x1, 1, &sel1, &pairs1);
        assert!(rel(&got1, &want1) < 1e-4, "relu2_chunk nt=1 SoA rel err {:e}", rel(&got1, &want1));
        // 2. relu2_chunk nt=2 (gemm TILES8 | SOA_W; tests multi=false guard for SoA)
        let x2 = rf(&mut seed, 2 * nl, 0.5);
        let sel2 = [1usize, 3, 0];
        let pairs2 = vec![vec![(0usize, 0usize, 0.7f32), (1, 0, 0.3)], vec![(0, 1, 0.5)], vec![(1, 1, 0.5)]];
        let got2 = d.relu2_chunk(&[up_e[1], up_e[3], up_e[0]], &[dn_e[1], dn_e[3], dn_e[0]], &pairs2, &x2, k, lim).expect("relu2_chunk nt=2 SoA");
        let want2 = host_moe(&x2, 2, &sel2, &pairs2);
        assert!(rel(&got2, &want2) < 2e-2, "relu2_chunk nt=2 SoA rel err {:e}", rel(&got2, &want2));
        // 3. nemo_moe_finish_dev with SOA_W=1 (when STRATA_NEMO_FAST=1)
        if crate::nemochonk::forward::fast() {
            let rnorm = rf(&mut seed, nl, 1.0);
            let shared = rf(&mut seed, nl, 0.5);
            let lat_up_w = rf(&mut seed, nl * nl, 0.5);
            let lat_up_data: Vec<u8> = lat_up_w.iter().flat_map(|x| x.to_le_bytes()).collect();
            let lat_up_id = d.upload_to(0, &lat_up_data, GgmlType::F32, nl, nl, 1.0, false).unwrap();
            let lat_up = Mat { data: &lat_up_data, ty: GgmlType::F32, rows: nl, cols: nl, cpu: true, gpu: Some(lat_up_id), scale: 1.0 };
            let rnorm_b = d.small_f32(&rnorm).unwrap();
            let shared_b = d.small_f32(&shared).unwrap();
            let out_addr = d.nemo_moe_finish_dev(&[up_e[2], up_e[0]], &[dn_e[2], dn_e[0]], &pairs1, &x1, k, lim, &lat_up, rnorm_b.addr(), shared_b.addr(), eps)
                .expect("nemo_moe_finish_dev SoA");
            let p = &d.parts[0];
            let got3: Vec<f32> = p.be.get(&p.x, (out_addr - p.x.addr()) as usize / 4, nl).unwrap();
            let ms = want1.iter().map(|v| v * v).sum::<f32>() / nl as f32;
            let inv = 1.0 / (ms + eps).sqrt();
            let normed: Vec<f32> = want1.iter().zip(&rnorm).map(|(v, r)| v * inv * r).collect();
            let mut want3 = vec![0f32; nl];
            for r in 0..nl {
                want3[r] = lat_up_w[r * nl..(r + 1) * nl].iter().zip(&normed).map(|(a, b)| a * b).sum::<f32>() + shared[r];
            }
            assert!(rel(&got3, &want3) < 1e-4, "nemo_moe_finish_dev SoA rel err {:e}", rel(&got3, &want3));
        } else {
            eprintln!("NOTE: skipping nemo_moe_finish_dev branch (set STRATA_NEMO_FAST=1)");
        }
    }

    fn open(layer_bytes: Option<&[usize]>) -> Option<Dev> {
        // Unset or 0: every matvec runs on the CPU.
        if std::env::var("STRATA_DS_GPU").map_or(true, |v| v == "0") { return None; }
        let kind = std::env::var("STRATA_DS_BACKEND").ok();
        let ids: Vec<usize> = std::env::var("STRATA_DS_DEVICES").ok()
            .map(|v| v.split(',').filter_map(|d| d.trim().parse().ok()).collect()).filter(|v: &Vec<usize>| !v.is_empty()).unwrap_or(vec![0]);
        // `STRATA_DS_GPU_EXPERTS` is the absolute weight budget in GB (plain weights and expert cache). Unset:
        // `STRATA_DS_GPU_FRACTION` of free VRAM (80% by default, 90% for GLM), which keeps the old defaults on a
        // 12 GB card and uses most of an 80 GB one. A pair `small,large` gives a card with less than 8 GB free its
        // own share: Inkling 2 sets 0.6,0.9, because at 0.9 such a card has no room left to stage a routed expert.
        let gb: Option<f64> = std::env::var("STRATA_DS_GPU_EXPERTS").ok().and_then(|v| v.parse().ok());
        let fracs = std::env::var("STRATA_DS_GPU_FRACTION").unwrap_or_else(|_| if layer_bytes.is_some() { "0.8,0.95".into() } else { String::new() });
        let frac = |free: usize| gpu_fraction(&fracs, free);
        let mut bes = vec![];
        for &d in &ids {
            match crate::backend::open(kind.as_deref(), d) {
                Ok(be) => bes.push(be),
                Err(e) => { crate::say!("GPU {d}: {e:#}; running without it"); return None; }
            }
        }
        let info: Vec<(usize, usize)> = bes.iter().map(|b| b.mem_info().map_or((1, 1), |m| (m.0.max(1), m.1.max(1)))).collect();
        let free: Vec<usize> = info.iter().map(|x| x.0).collect();
        let total: usize = free.iter().sum();
        let unified = bes.len() == 1 && bes[0].unified_memory();
        let heap_total = info.first().map_or(0, |x| x.1);
        // Re-read live Linux MemAvailable rather than relying only on the one-time `mem_info` snapshot:
        // a desktop/other process can consume memory between backend open and the budget decision.
        let live_available = mem_available_opt();
        let mut unified_budget = None;
        let mut parts = bes.into_iter().zip(&free).enumerate().map(|(i, (be, &f))| {
            // `--vram-margin` of the caller: every allocation on the device from here on, these buffers included, keeps
            // that much free. State, K/V and prompt scratch come later and live outside the budget.
            if crate::backend::margin_floor() { be.set_vram_margin(margin_of(i)); }
            // Room for a prefill chunk of activations and outputs, so row batches reuse them instead of allocating per expert.
            let (x, y, stage) = (be.alloc(4 * SCRATCH).ok()?, be.alloc(4 * SCRATCH).ok()?, be.alloc(STAGE).ok()?);
            let budget = match gb {
                // A unified device gets the full request before the live driver and host caps below.
                Some(g) if unified => (g * 1e9) as usize,
                Some(g) => (g * 1e9 * f as f64 / total as f64) as usize,
                None => (f.saturating_sub(56 << 20) as f64 * frac(f)) as usize,
            };
            // `--vram-margin` of the caller, when it gave one: that much of this device stays free beyond the weights.
            // The architecture's reserve (K/V, state, prompt scratch) stays free on top of it.
            // A unified heap is shared with the desktop: an explicit `STRATA_DS_GPU_EXPERTS` budget
            // must not bypass available RAM. Cap by the live MemAvailable snapshot (or the driver's
            // free figure when telemetry is unavailable / outside Linux), then deduct margin+reserve.
            let cap = if unified { unified_budget_cap(heap_total, f, live_available) } else { f };
            let resv = budget_reserve(unified, reserve(), reserve_device_split());
            if unified { unified_budget = Some((budget, cap.saturating_sub(margin_of(i)), resv)); }
            let budget = capped_budget(budget, cap, margin_of(i), resv);
            let explicit_requested = gb.map_or(0usize, |g| (g * 1e9) as usize);
            let clamped_explicit = gb.is_some() && unified && explicit_requested > budget;
            let device = ids[i];
            crate::say!("GPU {device}: {:.0} MiB free, weight budget {:.0} MiB (margin {:.0}, reserve {:.0})",
                f as f64 / 1048576.0, budget as f64 / 1048576.0, margin_of(i) as f64 / 1048576.0, resv as f64 / 1048576.0);
            if clamped_explicit {
                crate::say!("GPU {device}: explicit weight budget clamped to {:.0} MiB by available memory and reserve", budget as f64 / 1048576.0);
            }
            // Room for the plain weights before moving on to the next GPU: what is free, less the expert cache and a margin.
            // `STRATA_DS_ROOM_GB` sets that room by hand (DeepSeek keeps a layer's plain weights on one GPU, so this
            // splits the layers between the cards).
            let room = std::env::var("STRATA_DS_ROOM_GB").ok().and_then(|v| v.parse::<f64>().ok())
                .map_or(f.saturating_sub(budget + (768 << 20)), |g| (g * 1e9) as usize);
            Some(Part { index: i, device, hits: 0, fills: 0, be, ts: vec![], x, y, stage, bytes: 0, budget, room, scr: Mutex::new(Buf::new(0, 0, ())), slots: Mutex::new(Buf::new(0, 0, ())), host_stage: Mutex::new(None), free_ts: FreeTs::new(), arena: vec![], dense: None })
        }).collect::<Option<Vec<_>>>()?;
        // The budget includes both plain weights and experts. At 95% the space outside it can be
        // smaller than a single layer, which would otherwise send every layer to the last GPU.
        if let Some(mut layers) = layer_bytes.filter(|_| std::env::var_os("STRATA_DS_ROOM_GB").is_none()) {
            let mut total = parts.iter().map(|p| p.budget).sum();
            for p in &mut parts {
                p.room = layer_room(&mut layers, p.budget, total);
                total -= p.budget;
            }
        }
        Some(Dev { parts, unified_budget, deepseek: layer_bytes.is_some(), ..Default::default() })
    }
    /// One buffer for sections of these byte sizes, and the offset of each (a multiple of 16): the part's scratch,
    /// grown when short. Not zeroed: every caller uploads a section or has a kernel write all of it before reading.
    /// The calls run one at a time under the `Dev` lock, and each reads its results back before returning.
    fn bytes_of<T: Copy>(v: &[T]) -> &[u8] { unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), size_of_val(v)) } }
    pub(crate) fn sections(p: &Part, sizes: &[usize]) -> Option<(Buf, Vec<usize>)> {
        let mut n = 0;
        // 16-byte sections: float4 loads (deltanet_seq)
        let offs = sizes.iter().map(|s| { n += s.next_multiple_of(16); n - s.next_multiple_of(16) }).collect();
        let mut scr = p.scr.lock().unwrap();
        if scr.len() < n { *scr = p.be.alloc(n).ok()?; }
        Some((scr.clone(), offs))
    }
    impl Dev {
        fn reclaim(&mut self) {
            let n = self.freed.swap(0, std::sync::atomic::Ordering::Relaxed);
            if n > 0 && let Some(p) = self.parts.first_mut() {
                p.bytes = p.bytes.saturating_sub(n);
            }
        }
        /// Spread complete Hy4 layers across the selected cards before uploading any matrices.
        pub(crate) fn split_layers(&mut self, mut layers: &[usize]) {
            if self.parts.len() < 2 || std::env::var_os("STRATA_DS_ROOM_GB").is_some() { return; }
            let mut total = self.parts.iter().map(|p| p.budget).sum();
            for p in &mut self.parts {
                p.room = layer_room(&mut layers, p.budget, total);
                total -= p.budget;
            }
        }
        pub(crate) fn expert_capacity(&self) -> Vec<usize> {
            self.parts.iter().map(|p| p.budget.saturating_sub(p.bytes)).collect()
        }
        pub fn bytes(&self) -> usize {
            self.parts.iter().map(|p| p.bytes).sum::<usize>().saturating_sub(self.freed.load(std::sync::atomic::Ordering::Relaxed))
        }
        pub(in crate::deepseek) fn profile_parts(&mut self, cards: &[usize]) {
            for (i, p) in self.parts.iter_mut().enumerate() {
                eprintln!("{} device {}: weights {} MiB, attention layers {}, expert matrix hits {} uploads {}",
                    p.be.name(), p.device, p.bytes >> 20, cards.iter().filter(|&&c| c == i).count(),
                    std::mem::take(&mut p.hits), std::mem::take(&mut p.fills));
            }
        }
        pub fn info(&self) -> (&'static str, usize, usize) { (self.parts[0].be.name(), self.ex.len(), self.bytes()) }
        /// Add weight budget released from a reserve term that can no longer be reached at runtime
        /// (for example the host-fallback K/V reserve after the device path is admitted and guarded).
        /// Live admission still limits every upload/mapping against current `MemAvailable`.
        pub fn add_budget(&mut self, bytes: usize) {
            let Some((request, room, reserve)) = &mut self.unified_budget else { return };
            let old = capped_budget(*request, *room, 0, *reserve);
            *reserve = reserve.saturating_sub(bytes);
            let gain = capped_budget(*request, *room, 0, *reserve) - old;
            let p = &mut self.parts[0];
            p.budget = p.budget.saturating_add(gain).min(*request);
        }
        /// Bytes still available under the expert budget (plain weights already subtracted).
        pub fn budget_left(&self) -> usize {
            let f = self.freed.load(std::sync::atomic::Ordering::Relaxed);
            self.parts.iter().enumerate().map(|(i, p)| {
                let b = if i == 0 { p.bytes.saturating_sub(f) } else { p.bytes };
                p.budget.saturating_sub(b)
            }).sum()
        }
        /// Allocates and uploads a contiguous buffer on GPU `d` when both `p.budget` and live `mem_info()` keep the given byte
        /// reserves free; static mmap slices with `cache_key` deduplicate across model instances. A slab on a GPU other than 0 is checked against
        /// the live free VRAM only, and stays out of the expert budget bookkeeping (which `freed` tracks for GPU 0).
        pub fn alloc_slab_on(&mut self, d: usize, data: &[u8], cache_key: Option<(usize, usize)>, budget_reserve: usize, free_reserve: usize) -> Option<std::sync::Arc<SlabBuf>> {
            self.reclaim();
            let cache_key = cache_key.map(|k| (k.0, k.1 | d << 60));
            if let Some(k) = cache_key && let Some(hit) = self.slabs.get(&k).and_then(std::sync::Weak::upgrade) {
                return Some(hit);
            }
            let p = self.parts.get_mut(d)?;
            if d == 0 && p.bytes + data.len() + budget_reserve > p.budget { return None; }
            if let Ok((free, _)) = p.be.mem_info() && free < data.len() + free_reserve { return None; }
            let b = p.be.alloc(data.len()).ok()?;
            if p.be.htod(data, &b, 0).is_err() { return None; }
            if d == 0 { p.bytes += data.len(); }
            let arc = std::sync::Arc::new(SlabBuf { buf: b, bytes: data.len(), acct: if d == 0 { data.len() } else { 0 }, freed: self.freed.clone() });
            if let Some(k) = cache_key {
                self.slabs.retain(|_, v| v.strong_count() > 0);
                self.slabs.insert(k, std::sync::Arc::downgrade(&arc));
            }
            Some(arc)
        }
        /// `alloc_slab_on` GPU 0 without contents: room for slots the caller fills.
        pub fn alloc_room(&mut self, bytes: usize, budget_reserve: usize, free_reserve: usize) -> Option<std::sync::Arc<SlabBuf>> {
            self.reclaim();
            let p = self.parts.first_mut()?;
            if bytes == 0 || p.bytes + bytes + budget_reserve > p.budget { return None; }
            if let Ok((free, _)) = p.be.mem_info() && free < bytes + free_reserve { return None; }
            let b = p.be.alloc(bytes).ok()?;
            p.bytes += bytes;
            Some(std::sync::Arc::new(SlabBuf { buf: b, bytes, acct: bytes, freed: self.freed.clone() }))
        }
        /// The GPU that takes `len` more bytes of plain weights: the current one while they fit, then the next; the last takes all.
        pub fn pick(&mut self, len: usize) -> usize {
            self.reclaim();
            // Local patch (Inkling 2 on several GPUs): the decode state lives on GPU 0 and reads the plain weights
            // there, so they stay on GPU 0 while the budget has room and the live free VRAM keeps the state reserve.
            // The state, KV and prefill scratch are allocated outside the budget; `room` alone would move the plain
            // weights to GPU 1 (it is ~0.4 GB at 0.9), which is what this branch avoids.
            if self.parts.len() > 1 && self.cur == 0 && plain_first_enabled() {
                let free = self.parts[0].be.mem_info().map_or(usize::MAX, |m| m.0);
                if plain_first_fits(self.parts[0].bytes, len, self.parts[0].budget, free) { return 0; }
            }
            while self.cur + 1 < self.parts.len() && self.parts[self.cur].bytes + len > self.parts[self.cur].room { self.cur += 1; }
            self.cur
        }
        /// Actual device allocation bytes for an upload of `data_len` mapped bytes: `Backend::upload`
        /// converts F16 to F32, which stores `2x` the source bytes (the plain path for other types
        /// allocates the source bytes as-is).
        fn upload_device_bytes(ty: GgmlType, data_len: usize) -> usize {
            if ty == GgmlType::F16 && crate::backend::upload_type(ty) == GgmlType::F32 {
                data_len.saturating_mul(2)
            } else {
                data_len
            }
        }
        /// Uploads mapped file bytes to GPU `d`, then drops their host pages (`weights::cold`): a later read faults
        /// them back in from the file.
        pub fn upload_on(&mut self, d: usize, data: &[u8], ty: GgmlType, rows: usize, cols: usize, scale: f32) -> Option<u32> {
            self.upload_to(d, data, ty, rows, cols, scale, false)
        }
        /// `upload_on`; `heap` bytes have no file behind them, so their pages are only marked cold (`weights::cold_heap`).
        #[allow(clippy::too_many_arguments)]
        fn upload_to(&mut self, d: usize, data: &[u8], ty: GgmlType, rows: usize, cols: usize, scale: f32, heap: bool) -> Option<u32> {
            self.reclaim();
            let want_soa = self.parts[d].be.supports_soa()
                && matches!(ty, GgmlType::Q6K | GgmlType::Q8_0)
                && cols.is_multiple_of(256)
                && scale == 1.0
                && (data.len() & 15) == 0;
            let t = if want_soa {
                let dst = self.parts[d].be.alloc(data.len()).ok()?;
                let need = data.len().max(64 << 20);
                if self.repack_tmp.as_ref().is_none_or(|b| b.len() < data.len()) {
                    self.repack_tmp = self.parts[d].be.alloc(need).ok();
                }
                let p = &self.parts[d];
                let ok = (dst.addr() & 15) == 0
                    && self.repack_tmp.as_ref().is_some_and(|tmp| {
                        p.be.htod(data, tmp, 0).is_ok()
                            && p.be.repack_soa(ty, rows, cols, 1, data.len(), tmp.addr(), dst.addr()).is_ok()
                    });
                if ok {
                    GpuTensor::new(ty, rows, cols, dst).with_scale(scale).with_soa(true)
                } else {
                    p.be.htod(data, &dst, 0).ok()?;
                    GpuTensor::new(ty, rows, cols, dst).with_scale(scale)
                }
            } else {
                self.parts[d].be.upload(&Tensor { ty, cols, rows, data, scale }).ok()?
            };
            let p = &mut self.parts[d];
            p.bytes += Self::upload_device_bytes(ty, data.len());
            p.ts.push(t);
            if heap { crate::weights::cold_heap(data) } else { crate::weights::cold(data) }
            Some((d as u32) << SHIFT | (p.ts.len() as u32 - 1))
        }
        /// Whether GPU `d` takes a cached expert of `len` bytes: in its current chunk, or in a new one the budget has
        /// room for.
        fn expert_fits(&self, d: usize, len: usize) -> bool {
            let p = &self.parts[d];
            if !arena_on(&*p.be) { return p.bytes + len <= p.budget; }
            p.arena.last().is_some_and(|(b, used)| used + len.next_multiple_of(CHUNK_ALIGN) <= b.len())
                || chunk_size(p.budget.saturating_sub(p.bytes), len.next_multiple_of(CHUNK_ALIGN)).is_some()
        }
        /// `upload_on` for a cached expert: a slice of GPU `d`'s current arena chunk, after a new chunk when it is full.
        /// A type `Backend::upload` converts (F16) still gets its own allocation.
        fn upload_expert(&mut self, d: usize, data: &[u8], ty: GgmlType, rows: usize, cols: usize, scale: f32) -> Option<u32> {
            if !arena_on(&*self.parts[d].be) || crate::backend::upload_type(ty) != ty { return self.upload_on(d, data, ty, rows, cols, scale); }
            self.reclaim();
            let p = &mut self.parts[d];
            let len = data.len().next_multiple_of(CHUNK_ALIGN);
            if !p.arena.last().is_some_and(|(b, used)| used + len <= b.len()) {
                let n = chunk_size(p.budget.saturating_sub(p.bytes), len)?;
                let b = p.be.alloc(n).ok()?;
                p.bytes += n;
                p.arena.push((b, 0));
            }
            let (chunk, used) = p.arena.last_mut().unwrap();
            // The slice keeps the chunk alive: it is freed once `release` dropped the chunk and every slice of it.
            let view = Buf::new(chunk.addr() + *used as u64, data.len(), chunk.clone());
            *used += len;
            p.be.htod(data, &view, 0).ok()?;
            p.ts.push(GpuTensor::new(ty, rows, cols, view).with_scale(scale));
            crate::weights::cold(data);
            Some((d as u32) << SHIFT | (p.ts.len() as u32 - 1))
        }
        /// `upload_to` for a dense matrix, as a slice of GPU `d`'s dense chunk (a new one when it is full). None when
        /// the matrix takes the plain path: arenas off, a type `Backend::upload` converts (F16), a matrix larger than a
        /// chunk, or no budget left for a chunk. A failed copy is also None, and the caller then retries on its own.
        #[allow(clippy::too_many_arguments)]
        fn upload_dense(&mut self, d: usize, data: &[u8], ty: GgmlType, rows: usize, cols: usize, scale: f32, heap: bool) -> Option<u32> {
            if !arena_on(&*self.parts[d].be) || crate::backend::upload_type(ty) != ty || data.len() > CHUNK { return None; }
            self.reclaim();
            let len = data.len().next_multiple_of(CHUNK_ALIGN);
            let (view, want_soa) = {
                let p = &mut self.parts[d];
                if !p.dense.as_ref().is_some_and(|(b, used)| used + len <= b.len()) {
                    let n = chunk_size(p.budget.saturating_sub(p.bytes), len)?;
                    let b = p.be.alloc(n).ok()?;
                    p.bytes += n;
                    p.dense = Some((b, 0));
                }
                let (chunk, used) = p.dense.as_ref().unwrap();
                let view = Buf::new(chunk.addr() + *used as u64, data.len(), chunk.clone());
                let want_soa = p.be.supports_soa()
                    && matches!(ty, GgmlType::Q6K | GgmlType::Q8_0)
                    && cols.is_multiple_of(256)
                    && scale == 1.0
                    && (view.addr() & 15) == 0
                    && (data.len() & 15) == 0;
                (view, want_soa)
            };
            let soa = if want_soa {
                let need = data.len().max(64 << 20);
                if self.repack_tmp.as_ref().is_none_or(|b| b.len() < data.len()) {
                    self.repack_tmp = self.parts[d].be.alloc(need).ok();
                }
                let p = &mut self.parts[d];
                if let Some(tmp) = self.repack_tmp.as_ref() {
                    let ok = p.be.htod(data, tmp, 0).is_ok()
                        && p.be.repack_soa(ty, rows, cols, 1, data.len(), tmp.addr(), view.addr()).is_ok();
                    if ok {
                        true
                    } else {
                        p.be.htod(data, &view, 0).ok()?;
                        false
                    }
                } else {
                    p.be.htod(data, &view, 0).ok()?;
                    false
                }
            } else {
                self.parts[d].be.htod(data, &view, 0).ok()?;
                false
            };
            let p = &mut self.parts[d];
            if let Some((_, used)) = p.dense.as_mut() { *used += len; }
            p.ts.push(GpuTensor::new(ty, rows, cols, view).with_scale(scale).with_soa(soa));
            if heap { crate::weights::cold_heap(data) } else { crate::weights::cold(data) }
            Some((d as u32) << SHIFT | (p.ts.len() as u32 - 1))
        }
        pub fn upload(&mut self, data: &[u8], ty: GgmlType, rows: usize, cols: usize, scale: f32) -> Option<u32> {
            self.upload_any(data, data, ty, rows, cols, scale, false)
        }
        /// `upload` of bytes on the heap (a load-time repack): the CPU paths read them after the upload, so they are
        /// never dropped like the pages of a mapped file. `src` is the mapped tensor they were made from: the copy is
        /// found again under it, so a second model of the same file shares it instead of uploading its own repack, and
        /// a heap address used again after a model is gone never finds that model's copy.
        pub fn upload_heap(&mut self, src: &[u8], data: &[u8], ty: GgmlType, rows: usize, cols: usize, scale: f32) -> Option<u32> {
            self.upload_any(src, data, ty, rows, cols, scale, true)
        }
        fn upload_any(&mut self, src: &[u8], data: &[u8], ty: GgmlType, rows: usize, cols: usize, scale: f32, heap: bool) -> Option<u32> {
            let key = (src.as_ptr() as usize, src.len());
            if let Some(&id) = self.uploaded.get(&key) {
                return Some(id);
            }
            let d = self.pick(Self::upload_device_bytes(ty, data.len()));
            let id = match self.upload_dense(d, data, ty, rows, cols, scale, heap) {
                Some(id) => id,
                None => self.upload_to(d, data, ty, rows, cols, scale, heap)?,
            };
            self.uploaded.insert(key, id);
            Some(id)
        }
        pub(crate) fn tensor(&self, i: u32) -> &GpuTensor { &self.parts[gpu_of(i)].ts[(i & (1 << SHIFT) - 1) as usize] }
        /// Free the least recently used expert slots of GPU `d` until `bytes` are freed or none is left, for state
        /// that is allocated after the cache filled. The budget falls by the same amount, so the cache does not take
        /// the room back. Returns the bytes freed.
        pub fn release(&mut self, d: usize, bytes: usize) -> usize {
            if self.parts[d].be.sync().is_err() { return 0; }
            // What frees VRAM is a whole arena chunk, or a slot allocated on its own: blocks (address, bytes) with
            // their slots, the block whose newest use is oldest first (an empty chunk before any). A chunk with a
            // pinned slot stays: that slot keeps it alive, so dropping it would free nothing.
            let chunks: Vec<(u64, usize)> = self.parts[d].arena.iter().map(|(b, _)| (b.addr(), b.len())).collect();
            let in_chunk = |ptr: u64| chunks.iter().copied().find(|&(a, n)| a <= ptr && ptr < a + n as u64);
            let mut blocks: std::collections::HashMap<(u64, usize), (u64, Vec<usize>)> = chunks.iter().map(|&c| (c, (0, vec![]))).collect();
            let mut held = std::collections::HashSet::new();
            for e in self.exs.iter().filter(|e| gpu_of(e.0) == d) {
                let t = self.tensor(e.0);
                let block = in_chunk(t.ptr).unwrap_or((t.ptr, t.bytes()));
                if self.pinned.contains(&e.1) { held.insert(block); continue; }
                let b = blocks.entry(block).or_default();
                b.0 = b.0.max(e.2);
                b.1.push(e.1);
            }
            blocks.retain(|k, _| !held.contains(k));
            let mut order: Vec<_> = blocks.into_iter().collect();
            order.sort_unstable_by_key(|&((a, _), (t, _))| (t, a));
            let mut freed = 0;
            for ((addr, len), (_, keys)) in order {
                if freed >= bytes { break; }
                for k in keys {
                    let p = self.ex.remove(&k).unwrap();
                    let (i, ..) = self.exs.swap_remove(p);
                    if p < self.exs.len() { self.ex.insert(self.exs[p].1, p); }
                    self.pending.remove(&i);
                    // The slot index stays taken: tensor ids are positions in `ts`.
                    let t = &mut self.parts[d].ts[(i & (1 << SHIFT) - 1) as usize];
                    *t = GpuTensor::new(t.ty, 0, 0, Buf::new(0, 0, ()));
                }
                self.parts[d].arena.retain(|(b, _)| b.addr() != addr);
                freed += len;
            }
            let p = &mut self.parts[d];
            p.bytes -= freed;
            p.budget = p.budget.saturating_sub(freed);
            freed
        }
        /// VRAM copy of one routed expert: uploaded on first use while under a GPU's STRATA_DS_GPU_EXPERTS share (GB), then the
        /// least recently used slot of the same shape is overwritten. Slots touched in the last 96 lookups are kept (the
        /// matrices of one layer's experts are in flight together). No slot to take: STAGED (copied up per use).
        /// `evict` false: a miss with no free room returns None, so the caller can run that expert on the CPU.
        /// Whether the expert that starts at `data` has a VRAM slot (no lookup is counted).
        pub fn resident(&self, data: &[u8]) -> bool {
            if data.is_empty() { return false; }
            let ptr = data.as_ptr() as usize;
            if self.mapped_ids.contains_key(&(ptr, data.len())) { return true; }
            if self.ex.get(&ptr).is_some_and(|&p| !self.pending.contains(&self.exs[p].0)) { return true; }
            // Imported host data (whole-file STRATA_MAP_EXPERTS or registered private zero-copy
            // mappings) is resident before a `mapped_tensor` id is created; the merged range list
            // is binary-searched so per-expert lookups stay O(log n).
            self.host_range_contains(ptr, ptr.saturating_add(data.len()))
        }
        /// Pin a page-aligned model-file range into the device address space (unified memory, Vulkan). False when
        /// the backend cannot import host pages.
        pub fn map_host_range(&mut self, data: &[u8]) -> bool {
            let ok = self.parts.first().is_some_and(|p| p.be.pin_host_ro(data).unwrap_or(false));
            if ok { self.add_host_range(data.as_ptr() as usize, data.len()); }
            ok
        }
        pub fn host_import_align(&self) -> usize {
            self.parts.first().map_or(0, |p| p.be.host_import_align())
        }
        pub fn nemo_resident_pair(&self, up: &Mat, down: &Mat) -> bool {
            [up, down].iter().all(|m| self.nemo_bulk.contains_key(&(m.data.as_ptr() as usize)))
        }
        /// Whether a stacked tensor's host pointer is registered as a bulk resident/mapped pair.
        pub(crate) fn nemo_bulk_has(&self, ptr: usize) -> bool { self.nemo_bulk.contains_key(&ptr) }
        /// Host import alignment of the first backend (0 when unsupported).
        pub(crate) fn nemo_host_import_align(&self) -> usize {
            self.parts.first().map_or(0, |p| p.be.host_import_align())
        }
        pub(crate) fn nemo_unified(&self) -> bool {
            self.parts.first().is_some_and(|p| p.be.unified_memory() && !p.be.pin_cold_only())
        }
        pub(crate) fn nemo_pin_host(&mut self, data: &[u8]) -> anyhow::Result<bool> {
            match self.parts.first() { Some(p) => p.be.pin_host(data), None => Ok(false) }
        }
        /// Read-only host import for mapped model tensors the GPU only reads (file-backed clean
        /// pages, no copy-on-write when the driver supports read-only host imports).
        pub(crate) fn nemo_pin_host_ro(&mut self, data: &[u8]) -> anyhow::Result<bool> {
            match self.parts.first() { Some(p) => p.be.pin_host_ro(data), None => Ok(false) }
        }
        pub(crate) fn nemo_unpin_host(&mut self, data: &[u8]) {
            if let Some(p) = self.parts.first() { p.be.unpin_host(data); }
        }
        pub(crate) fn nemo_host_ptr(&self, data: &[u8]) -> Option<u64> {
            self.parts.first()?.be.host_ptr(data)
        }
        pub(crate) fn nemo_host_is_pinned(&self, data: &[u8]) -> bool {
            self.parts.first().is_some_and(|p| p.be.host_is_pinned(data))
        }
        fn add_host_range(&mut self, start: usize, len: usize) {
            let end = start.saturating_add(len);
            if len == 0 || end <= start { return; }
            self.nemo_host_ranges.push((start, end));
            self.nemo_host_ranges.sort_unstable();
            let mut merged: Vec<(usize, usize)> = Vec::with_capacity(self.nemo_host_ranges.len());
            for (s, e) in self.nemo_host_ranges.drain(..) {
                match merged.last_mut() {
                    Some(last) if s <= last.1 => last.1 = last.1.max(e),
                    _ => merged.push((s, e)),
                }
            }
            self.nemo_host_ranges = merged;
        }
        fn remove_host_ranges(&mut self, ranges: &[(usize, usize)]) {
            if ranges.is_empty() || self.nemo_host_ranges.is_empty() { return; }
            let mut spans = std::mem::take(&mut self.nemo_host_ranges);
            for &(a, l) in ranges {
                let b = a.saturating_add(l);
                if b <= a { continue; }
                let mut next = Vec::with_capacity(spans.len() + 1);
                for (s, e) in spans {
                    if b <= s || e <= a { next.push((s, e)); continue; }
                    if s < a { next.push((s, a)); }
                    if e > b { next.push((b, e)); }
                }
                spans = next;
            }
            spans.sort_unstable();
            let mut merged: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
            for (s, e) in spans {
                match merged.last_mut() {
                    Some(last) if s <= last.1 => last.1 = last.1.max(e),
                    _ => merged.push((s, e)),
                }
            }
            self.nemo_host_ranges = merged;
        }
        fn host_range_contains(&self, ptr: usize, end: usize) -> bool {
            let idx = self.nemo_host_ranges.partition_point(|&(_, e)| e <= ptr);
            self.nemo_host_ranges.get(idx).is_some_and(|&(s, e)| s <= ptr && end <= e)
        }
        /// Register an imported host tensor as a normal bulk-resident pair (no allocation, no eviction).
        pub(crate) fn set_deny_expert_fill(&mut self, deny: bool) { self.deny_expert_fill = deny; }
        pub(crate) fn set_fill_cap(&mut self, cap: usize) { self.fill_cap = cap; }
        pub(crate) fn expert_cache_bytes(&self) -> usize {
            self.ex.values().filter(|&&p| !self.pinned.contains(&self.exs[p].1))
                .map(|&p| self.tensor(self.exs[p].0).bytes()).sum()
        }
        pub(crate) fn nemo_register_mapped(&mut self, data_ptr: usize, base: u64, len: usize, stride: usize, soa: bool) {
            self.add_host_range(data_ptr, len);
            self.nemo_bulk.insert(data_ptr, (Buf::new(base, len, ()), base, stride, soa, false));
        }
        /// Remove bulk registrations and cached mapped tensor ids whose host pointers fall inside
        /// imported tensor ranges, before the mappings are unpinned/dropped. A later model must not
        /// resolve stale registrations to freed device addresses. Dead `ts` slots go back to their
        /// part's free list so repeated model loads do not grow the tensor table.
        /// Drop the persistent host-cell cache and pending slot signals (sync first) so a later
        /// model cannot alias stale host-pointer-keyed cells after mmap address reuse.
        pub(crate) fn nemo_clear_staging_cache(&mut self) {
            if let Some(p) = self.parts.first() {
                let busy = p.host_stage.lock().unwrap_or_else(|e| e.into_inner()).as_ref()
                    .is_some_and(|h| h.cache.is_some() || h.pending.is_some() || h.slots.iter().any(|s| s.signal.is_some()));
                if busy { let _ = p.be.sync(); }
            }
            if let Some(p) = self.parts.first_mut() {
                if let Some(h) = p.host_stage.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                    h.cache = None;
                    h.pending = None;
                    for s in h.slots.iter_mut() { s.signal = None; }
                }
            }
        }
        pub(crate) fn nemo_unregister_mapped(&mut self, ranges: &[(usize, usize)]) {
            if ranges.is_empty() { return; }
            self.remove_host_ranges(ranges);
            let inside = |p: usize| ranges.iter().any(|&(a, l)| p >= a && p < a.saturating_add(l));
            let overlaps = |p: usize, n: usize| ranges.iter().any(|&(a, l)| p < a.saturating_add(l) && p.saturating_add(n) > a);
            self.nemo_bulk.retain(|&k, _| !inside(k));
            let mut dead = Vec::new();
            self.mapped_ids.retain(|&(p, n), &mut id| {
                if overlaps(p, n) { dead.push(id); false } else { true }
            });
            dead.sort_unstable();
            dead.dedup();
            for id in dead {
                let gpu = gpu_of(id);
                let slot = (id & ((1 << SHIFT) - 1)) as usize;
                if let Some(p) = self.parts.get_mut(gpu) {
                    if slot < p.ts.len() {
                        give_ts(&mut p.ts, &mut p.free_ts, slot);
                    }
                }
            }
        }

        /// Per-expert byte strides of a stacked expert pair when it has the layout `preload_experts`
        /// and zero-copy import accept: unit scale, whole rows per expert and matching up/down
        /// dimensions, with stacked byte lengths exactly `stride * n_expert`.
        pub(crate) fn expert_pair_strides(up: &Mat, down: &Mat, n_expert: usize) -> Option<(usize, usize)> {
            if n_expert == 0 || up.scale != 1.0 || down.scale != 1.0 { return None; }
            let upr = up.rows.checked_div(n_expert)?;
            let dnr = down.rows.checked_div(n_expert)?;
            if up.rows % n_expert != 0 || down.rows % n_expert != 0
                || upr == 0 || dnr == 0 || up.cols == 0 || down.cols == 0
                || up.cols != dnr || upr != down.cols { return None; }
            let row_bytes = |m: &Mat| m.cols.checked_div(m.ty.block_elems())?.checked_mul(m.ty.block_bytes());
            let us = upr.checked_mul(row_bytes(up)?)?;
            let ds = dnr.checked_mul(row_bytes(down)?)?;
            if us == 0 || ds == 0
                || us.checked_mul(n_expert)? != up.data.len()
                || ds.checked_mul(n_expert)? != down.data.len() { return None; }
            Some((us, ds))
        }

        /// Upload two whole stacked expert tensors into device memory and register every expert slice as resident.
        /// Returns the number of experts registered (0 when the budget has no room or the shape is inconsistent).
        pub fn preload_experts(&mut self, up: &Mat, down: &Mat, n_expert: usize) -> usize {
            self.preload_experts_guarded(up, down, n_expert, |req| Ok(req.max_chunk_bytes)).experts
        }

        /// Adaptive version of `preload_experts`: `admit` is called with live telemetry before the
        /// layer allocation and before every bounded upload chunk. Returning `Err` stops the
        /// preload before that transfer, rolls back any partial buffers and leaves the layer
        /// unregistered (no budget, `nemo_bulk` or expert entries), so the caller can transition
        /// the remaining layers to staging or zero-copy. The layer check requires the full layer
        /// bytes; after allocating and syncing the layer buffers (so they are reflected in
        /// `MemAvailable`), chunk checks use `need_bytes = 0` and pass in-flight async htod bytes
        /// as a conservative in-flight guard (`transient_bytes`) until each sync (conservative
        /// refusal near an exact reserve is preferred to lazy-commit backend overcommit).
        /// Returns the experts registered by this
        /// call and bytes uploaded; `stopped` reports why preloading stopped, if it did.
        pub fn preload_experts_guarded<F>(&mut self, up: &Mat, down: &Mat, n_expert: usize, mut admit: F) -> PreloadOutcome
        where F: FnMut(PreloadRequest) -> Result<usize, String> {
            let zero = |stopped: Option<String>| PreloadOutcome { experts: 0, uploaded_bytes: 0, stopped };
            if self.parts.is_empty() { return zero(None); }
            let Some((us, ds)) = Self::expert_pair_strides(up, down, n_expert) else { return zero(None); };
            let (upr, dnr) = (up.rows / n_expert, down.rows / n_expert);
            let d = 0usize;
            let e2_shape = up.ty == GgmlType::MXFP4
                && up.cols == crate::nemochonk::mxfp4_e2::NEMO_UP_COLS
                && upr == 4096;
            let e3_dn_shape = down.ty == GgmlType::MXFP4
                && down.cols == crate::nemochonk::mxfp4_e2::NEMO_DN_COLS
                && dnr == 768;
            let up_e2_want = e2_shape
                && self.parts[d].be.supports_mxfp4_e2()
                && (us & 15) == 0;
            let dn_e3_want = e3_dn_shape
                && self.parts[d].be.supports_mxfp4_e2()
                && (ds & 15) == 0;
            let up_dst_stride = if up_e2_want { crate::nemochonk::mxfp4_e2::e2_stride(upr) } else { us };
            let dn_dst_stride = if dn_e3_want { crate::nemochonk::mxfp4_e2::e3_dn_stride(dnr) } else { ds };
            let up_alloc_bytes = if up_e2_want { n_expert.saturating_mul(up_dst_stride) } else { up.data.len() };
            let dn_alloc_bytes = if dn_e3_want { n_expert.saturating_mul(dn_dst_stride) } else { down.data.len() };
            let total = up_alloc_bytes.saturating_add(dn_alloc_bytes);
            if self.parts[d].bytes.saturating_add(total) > self.parts[d].budget {
                return zero(Some("layer bytes exceed device weight budget".into()));
            }
            // Estimate transient scratch before allocating so the layer check accounts it.
            // Only bytes not yet reflected in `MemAvailable` are counted: the staging ring is
            // allocated at backend open and existing `repack_tmp` is already resident.
            let can_soa_est = |m: &Mat, stride: usize| {
                self.parts[d].be.supports_soa()
                    && matches!(m.ty, GgmlType::MXFP4 | GgmlType::IQ3S | GgmlType::IQ3XXS)
                    && m.cols.is_multiple_of(256)
                    && (stride & 15) == 0
            };
            let want_any = can_soa_est(up, us) || can_soa_est(down, ds);
            let repack_need = if want_any { (64usize << 20).max(us.max(ds)) } else { 0 };
            let have_tmp = self.repack_tmp.as_ref().map_or(0, |b| b.len());
            let repack_alloc = repack_need.saturating_sub(have_tmp);
            let mut chunk_limit = match admit(PreloadRequest {
                layer_bytes: total, need_bytes: total, transient_bytes: repack_alloc, max_chunk_bytes: PRELOAD_CHUNK_MAX,
            }) {
                Ok(limit) => limit.clamp(1, PRELOAD_CHUNK_MAX),
                Err(e) => return zero(Some(e)),
            };
            let p = &mut self.parts[d];
            let mut upbuf = match p.be.alloc(up_alloc_bytes) {
                Ok(b) => b,
                Err(e) => return zero(Some(format!("up expert buffer allocation failed: {e}"))),
            };
            let mut downbuf = match p.be.alloc(dn_alloc_bytes) {
                Ok(b) => b,
                Err(e) => {
                    let _ = p.be.sync();
                    drop(upbuf);
                    return zero(Some(format!("down expert buffer allocation failed: {e}")));
                }
            };
            let can_soa = |m: &Mat, addr: u64, stride: usize| {
                p.be.supports_soa()
                    && matches!(m.ty, GgmlType::MXFP4 | GgmlType::IQ3S | GgmlType::IQ3XXS)
                    && m.cols.is_multiple_of(256)
                    && (stride & 15) == 0
                    && (addr & 15) == 0
            };
            let up_want = can_soa(up, upbuf.addr(), us);
            let mut up_e2 = up_e2_want && up_want && (up_dst_stride & 15) == 0;
            let mut up_stride_used = if up_e2 { up_dst_stride } else { us };
            let dn_want = can_soa(down, downbuf.addr(), ds);
            let mut dn_e3 = dn_e3_want && dn_want && (dn_dst_stride & 15) == 0;
            let mut dn_stride_used = if dn_e3 { dn_dst_stride } else { ds };
            let mut total_used = (if up_e2 { up_alloc_bytes } else { up.data.len() })
                .saturating_add(if dn_e3 { dn_alloc_bytes } else { down.data.len() });
            if (up_want || dn_want) && self.repack_tmp.as_ref().is_none_or(|b| b.len() < us.max(ds)) {
                let need = (64 << 20).max(us.max(ds));
                self.repack_tmp = self.parts[d].be.alloc(need).ok();
            }
            // Commit/sync the layer buffers (up/down and any new repack scratch) before
            // per-chunk admission so their allocation is reflected in live MemAvailable and is
            // not re-charged as `need_bytes` on every chunk. The sync is bounded by the backend
            // allocation, not a transfer; per-chunk admission then only preserves the reserve
            // and accounts in-flight async htod bytes as pending until the next sync.
            if let Err(e) = self.parts[d].be.sync() {
                return zero(Some(format!("preload buffer sync: {e}")));
            }
            let p = &mut self.parts[d];
            let tmp = self.repack_tmp.as_ref();
            let mut inflight = 0usize;
            let up_soa = match preload_upload_tensor(&*p.be, up, upr, us, up_stride_used, &upbuf, up_want, up_e2, tmp, n_expert, total_used, &mut admit, &mut chunk_limit, &mut inflight, PRELOAD_INFLIGHT_MAX) {
                Ok(v) => v,
                Err(UploadErr::E2Fallback) => {
                    let _ = p.be.sync();
                    up_e2 = false;
                    up_stride_used = us;
                    total_used = up.data.len().saturating_add(if dn_e3 { dn_alloc_bytes } else { down.data.len() });
                    if p.bytes.saturating_add(total_used) > p.budget {
                        return zero(Some("layer bytes exceed device weight budget after E2 fallback".into()));
                    }
                    upbuf = match p.be.alloc(up.data.len()) {
                        Ok(b) => b,
                        Err(e) => return zero(Some(format!("up expert buffer fallback allocation failed: {e}"))),
                    };
                    inflight = 0;
                    match preload_upload_tensor(&*p.be, up, upr, us, us, &upbuf, up_want, false, tmp, n_expert, total_used, &mut admit, &mut chunk_limit, &mut inflight, PRELOAD_INFLIGHT_MAX) {
                        Ok(v) => v,
                        Err(UploadErr::Fail(e)) => { let _ = p.be.sync(); return zero(Some(e)); }
                        Err(UploadErr::E2Fallback) => unreachable!(),
                    }
                }
                Err(UploadErr::Fail(e)) => { let _ = p.be.sync(); return zero(Some(e)); }
            };
            let dn_soa = match preload_upload_tensor(&*p.be, down, dnr, ds, dn_stride_used, &downbuf, dn_want, dn_e3, tmp, n_expert, total_used, &mut admit, &mut chunk_limit, &mut inflight, PRELOAD_INFLIGHT_MAX) {
                Ok(v) => v,
                Err(UploadErr::E2Fallback) => {
                    let _ = p.be.sync();
                    dn_e3 = false;
                    dn_stride_used = ds;
                    total_used = (if up_e2 { up_alloc_bytes } else { up.data.len() }).saturating_add(down.data.len());
                    if p.bytes.saturating_add(total_used) > p.budget {
                        return zero(Some("layer bytes exceed device weight budget after E3 fallback".into()));
                    }
                    downbuf = match p.be.alloc(down.data.len()) {
                        Ok(b) => b,
                        Err(e) => return zero(Some(format!("down expert buffer fallback allocation failed: {e}"))),
                    };
                    inflight = 0;
                    match preload_upload_tensor(&*p.be, down, dnr, ds, ds, &downbuf, dn_want, false, tmp, n_expert, total_used, &mut admit, &mut chunk_limit, &mut inflight, PRELOAD_INFLIGHT_MAX) {
                        Ok(v) => v,
                        Err(UploadErr::Fail(e)) => { let _ = p.be.sync(); return zero(Some(e)); }
                        Err(UploadErr::E2Fallback) => unreachable!(),
                    }
                }
                Err(UploadErr::Fail(e)) => { let _ = p.be.sync(); return zero(Some(e)); }
            };
            if let Err(e) = p.be.sync() {
                return zero(Some(format!("preload layer sync: {e}")));
            }
            // Every copied chunk is `cold`ed as it is uploaded (both SoA and plain paths), so
            // touched source pages are not left warm after a successful layer or a rollback.
            p.bytes += total_used;
            self.nemo_bulk.insert(up.data.as_ptr() as usize, (upbuf.clone(), upbuf.addr(), up_stride_used, up_soa, up_e2));
            self.nemo_bulk.insert(down.data.as_ptr() as usize, (downbuf.clone(), downbuf.addr(), dn_stride_used, dn_soa, dn_e3));
            let mut ids = Vec::with_capacity(2 * n_expert);
            for e in 0..n_expert {
                let up_id = p.ts.len() as u32;
                if up_id >= (1 << SHIFT) { break; }
                p.ts.push(GpuTensor::new(up.ty, upr, up.cols, Buf::new(upbuf.addr() + (e * up_stride_used) as u64, up_stride_used, upbuf.clone())).with_soa(up_soa).with_e2(up_e2));
                let down_id = p.ts.len() as u32;
                if down_id >= (1 << SHIFT) { break; }
                p.ts.push(GpuTensor::new(down.ty, dnr, down.cols, Buf::new(downbuf.addr() + (e * dn_stride_used) as u64, dn_stride_used, downbuf.clone())).with_soa(dn_soa).with_e2(dn_e3));
                ids.push((up_id, down_id, e));
            }
            let n = ids.len();
            let registered_bytes = n.saturating_mul(up_stride_used.saturating_add(dn_stride_used));
            for (up_id, down_id, e) in ids {
                self.now += 1;
                let now = self.now;
                for (id, key) in [
                    (up_id, up.data[e * us..(e + 1) * us].as_ptr() as usize),
                    (down_id, down.data[e * ds..(e + 1) * ds].as_ptr() as usize),
                ] {
                    // Bulk kernels index the original buffer by expert ID without
                    // consulting ex. Replacing a slice would silently change that
                    // expert and could write raw AoS weights into a SoA tensor.
                    self.pinned.insert(key);
                    self.ex.insert(key, self.exs.len());
                    self.exs.push((id, key, now, 1.0));
                }
            }
            PreloadOutcome { experts: n, uploaded_bytes: registered_bytes, stopped: None }
        }
        /// Release temporary GPU scratch used for AoS->SoA weight repacking during model load.
        pub fn drop_repack_tmp(&mut self) { self.repack_tmp = None; }
        /// A GpuTensor id for a host-imported matrix, created on first use. None when the bytes are not imported.
        fn mapped_tensor(&mut self, data: &[u8], ty: GgmlType, rows: usize, cols: usize, scale: f32) -> Option<u32> {
            if std::env::var("STRATA_UMA_MAP").ok().as_deref() == Some("0") { return None; }
            // Cache hit first: avoid the backend host-pointer registration scan on repeated lookups.
            let key = (data.as_ptr() as usize, data.len());
            if let Some(&id) = self.mapped_ids.get(&key) { return Some(id); }
            let addr = self.parts.first()?.be.host_ptr(data)?;
            if addr % 8 != 0 { return None; }
            let p = &mut self.parts[0];
            // Reuse a freed tensor slot when one exists; only fail on exhaustion when no hole is available.
            if p.free_ts.is_empty() && p.ts.len() >= (1 << SHIFT) as usize { return None; }
            let t = GpuTensor::new(ty, rows, cols, Buf::new(addr, data.len(), ())).with_scale(scale);
            let slot = take_ts(&mut p.ts, &mut p.free_ts, t);
            let id = slot as u32; // imports always live on GPU 0
            self.mapped_ids.insert(key, id);
            Some(id)
        }
        pub(super) fn plan_deepseek(&mut self, groups: &[(usize, usize, Option<usize>)]) {
            if self.parts.len() < 2 || !self.aff.is_empty() || std::env::var_os("STRATA_DS_NO_AFFINITY").is_some() { return; }
            let free: Vec<_> = self.parts.iter().map(|p| p.budget.saturating_sub(p.bytes)).collect();
            let local: Vec<_> = groups.iter().map(|g| g.2).collect();
            self.aff_bytes = vec![0; free.len()];
            for (&(base, len, _), d) in groups.iter().zip(expert_cards(&local, &free)) {
                self.aff.insert(base, d);
                self.aff_bytes[d] += len;
            }
        }

        /// The GPU that holds the experts of the stacked tensor at `base` (`len` bytes): picked on first sight as the
        /// GPU with the smallest share of its expert budget already promised. None with one GPU or
        /// STRATA_DS_NO_AFFINITY set (the old per-expert choice).
        fn affinity(&mut self, base: usize, len: usize) -> Option<usize> {
            let n = self.parts.len();
            if n < 2 || std::env::var_os("STRATA_DS_NO_AFFINITY").is_some() { return None; }
            if let Some(&d) = self.aff.get(&base) { return Some(d); }
            if self.aff_bytes.len() != n { self.aff_bytes = vec![0; n]; }
            let d = least_promised(&self.aff_bytes, &self.parts.iter().map(|p| p.budget).collect::<Vec<_>>())?;
            self.aff_bytes[d] += len;
            self.aff.insert(base, d);
            Some(d)
        }
        /// `expert` for an expert that belongs to the stacked tensor (`base`, `len`): see `affinity`.
        pub fn expert_grouped(&mut self, group: (usize, usize), data: &[u8], ty: GgmlType, rows: usize, cols: usize, scale: f32, evict: bool) -> Option<u32> {
            self.group = Some(group);
            self.expert(data, ty, rows, cols, scale, evict)
        }
        pub fn expert(&mut self, data: &[u8], ty: GgmlType, rows: usize, cols: usize, scale: f32, evict: bool) -> Option<u32> {
            self.expert_before(data, ty, rows, cols, scale, evict, u64::MAX, None, false)
        }
        fn expert_before(&mut self, data: &[u8], ty: GgmlType, rows: usize, cols: usize, scale: f32, evict: bool, before: u64, victims: Option<&mut Victims>, replay: bool) -> Option<u32> {
            self.expert_on(data, ty, rows, cols, scale, evict, before, victims, replay, None)
        }
        pub(crate) fn placed_expert(&mut self, m: &Mat, card: usize, evict: bool) -> Option<u32> {
            self.expert_on(m.data, m.ty, m.rows, m.cols, m.scale, evict, u64::MAX, None, false, Some(card))
        }
        fn expert_on(&mut self, data: &[u8], ty: GgmlType, rows: usize, cols: usize, scale: f32, evict: bool, before: u64, victims: Option<&mut Victims>, replay: bool, card: Option<usize>) -> Option<u32> {
            let group = self.group.take();
            self.reclaim();
            let k = data.as_ptr() as usize;
            if let Some(id) = self.mapped_tensor(data, ty, rows, cols, scale) { return Some(id); }
            self.now += 1;
            self.lookups += 1;
            let now = self.now;
            if self.lookups % 4096 == 0 {
                for e in &mut self.exs { e.3 *= 0.5; }
                if !replay { self.seen.retain(|_, c| { *c *= 0.5; *c >= 0.25 }); }
            }
            if let Some(&p) = self.ex.get(&k) {
                self.exs[p].2 = now;
                self.exs[p].3 += 1.0;
                let id = self.exs[p].0;
                if replay { return Some(id); }
                if self.pending.contains(&id) {
                    EX_LOOKUPS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return Some(if self.refill(id, data, scale) { id } else { STAGED });
                }
                if let Some(part) = self.parts.get_mut(gpu_of(id)) { part.hits += 1; }
                EX_LOOKUPS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Some(id);
            }
            if !replay { EX_LOOKUPS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed); }
            // Local patch: all experts of one stacked tensor (a layer's gate_up or down) go to the same GPU, so a
            // layer's matvecs hit `batch_mats`' single-GPU path instead of two sequential batches with two readbacks.
            // The GPU with the most free budget used to win per expert, which spread every layer over both cards.
            if self.deny_expert_fill { return None; }
            let pref = group.and_then(|(base, len)| self.affinity(base, len));
            let room = |s: &Self, d: usize| s.expert_fits(d, data.len()).then(|| s.parts[d].budget.saturating_sub(s.parts[d].bytes));
            let pick = match card {
                Some(d) => room(self, d).map(|_| d),
                None => pref.filter(|&d| room(self, d).is_some())
                    .or_else(|| (0..self.parts.len()).filter_map(|d| room(self, d).map(|r| (r, d))).max().map(|(_, d)| d)),
            };
            if !replay && let Some(d) = pick {
                if self.fill_cap > 0 && self.expert_cache_bytes().saturating_add(data.len()) > self.fill_cap { return None; }
                let i = self.upload_expert(d, data, ty, rows, cols, scale)?;
                self.parts[d].fills += 1;
                self.ex.insert(k, self.exs.len());
                self.exs.push((i, k, now, 1.0));
                return Some(i);
            }
            if !evict || self.parts.iter().all(|p| p.budget == 0) || data.len() > STAGE || std::env::var_os("STRATA_DS_NOEVICT").is_some() { return None; }
            let lfu = std::env::var_os("STRATA_DS_LFU").is_some();
            let Some(cutoff) = now.checked_sub(96).map(|n| n.min(before)) else { return Some(STAGED) };
            let matches = |id, key| {
                let t = self.tensor(id);
                card.is_none_or(|d| d == gpu_of(id)) && t.ty == ty && t.rows == rows && t.cols == cols && !self.pinned.contains(&key)
            };
            let victim = if let Some(index) = victims.filter(|_| !lfu) {
                index.oldest((ty as u32, rows, cols), &self.exs, cutoff, matches)
            } else {
                self.exs.iter().enumerate().filter(|(_, e)| e.2 <= cutoff && matches(e.0, e.1))
                    .min_by(|(_, a), (_, b)| if lfu { a.3.total_cmp(&b.3).then(a.2.cmp(&b.2)) } else { a.2.cmp(&b.2) })
                    .map(|(p, _)| p)
            };
            let Some(p) = victim else { return Some(STAGED) };
            if lfu && self.exs[p].3 > 4.0 { return Some(STAGED); }
            let (i, old, _, _) = self.exs[p];
            if !replay && !self.refill(i, data, scale) { return Some(STAGED); }
            self.ex.remove(&old);
            self.ex.insert(k, p);
            self.exs[p] = (i, k, now, 1.0);
            Some(i)
        }
        fn refill(&mut self, i: u32, data: &[u8], scale: f32) -> bool {
            let (be, t) = (&self.parts[gpu_of(i)].be, self.tensor(i));
            if be.htod(data, &Buf::new(t.ptr, data.len(), ()), 0).is_err() { return false; }
            crate::weights::cold(data);
            self.parts[gpu_of(i)].ts[(i & (1 << SHIFT) - 1) as usize].scale = scale;
            self.parts[gpu_of(i)].fills += 1;
            self.pending.remove(&i);
            true
        }
        /// Count one use of each candidate (an expert's matrices that are not all in VRAM, given as
        /// `(data, type, rows, cols, scale)`), then copy the most used of them into the slots of the least used resident
        /// expert when it has been used more often (by more than one). One expert at most a call: a copy over PCIe costs
        /// as much as the CPU takes for several experts, so a slot changes hands only for a lasting difference.
        /// The victim's slots were not touched in the last 96 lookups and the caller has synchronised the queue, so no
        /// kernel still reads them. Returns the index of the candidate that now is resident.
        pub fn admit(&mut self, cands: &[[(&[u8], GgmlType, usize, usize, f32); 2]]) -> Option<usize> {
            if self.deny_expert_fill { return None; }
            self.reclaim();
            let mut best: Option<(usize, f32)> = None;
            for (i, c) in cands.iter().enumerate() {
                let n = self.seen.entry(c[0].0.as_ptr() as usize).or_insert(0.0);
                *n += 1.0;
                if best.is_none_or(|b| *n > b.1) { best = Some((i, *n)); }
            }
            let (i, count) = best?;
            // Even a zero-frequency victim needs a lead of more than one.
            if count <= 1.0 { return None; }
            let now = self.now;
            // The coldest slot of each matrix's shape that is free to overwrite, on `gpu`: with several GPUs all the
            // matrices of the candidate end up on the GPU of the first one placed (resident or victim), so an expert's
            // GEMVs stay on one card.
            let victim = |s: &Self, ty: GgmlType, rows: usize, cols: usize, not: Option<usize>, gpu: Option<usize>| {
                coldest(s.exs.iter().enumerate().map(|(p, e)| (p, gpu_of(e.0), e.3)), gpu, count, |p| {
                    let (id, key, time, _) = s.exs[p];
                    if time + 96 > now || Some(p) == not { return false; }
                    let t = s.tensor(id);
                    t.ty == ty && t.rows == rows && t.cols == cols && !s.pinned.contains(&key)
                })
            };
            let mut gpu = cands[i].iter().find_map(|m| self.ex.get(&(m.0.as_ptr() as usize)).map(|&p| gpu_of(self.exs[p].0)));
            let mut plan = vec![];
            for &(data, ty, rows, cols, _) in &cands[i] {
                if self.ex.contains_key(&(data.as_ptr() as usize)) { continue; }
                let (p, d, _) = victim(self, ty, rows, cols, plan.first().map(|&(p, _)| p), gpu)?;
                gpu = Some(d);
                plan.push((p, data));
            }
            for (p, data) in plan {
                let (id, old, _, c) = self.exs[p];
                let (be, t) = (&self.parts[gpu_of(id)].be, self.tensor(id));
                if data.len() > t.bytes() || be.htod(data, &Buf::new(t.ptr, data.len(), ()), 0).is_err() { return None; }
                let scale = cands[i].iter().find(|m| std::ptr::eq(m.0, data)).unwrap().4;
                self.parts[gpu_of(id)].ts[(id & (1 << SHIFT) - 1) as usize].scale = scale;
                self.ex.remove(&old);
                self.seen.insert(old, c);
                let k = data.as_ptr() as usize;
                self.ex.insert(k, p);
                self.exs[p] = (id, k, now, self.seen.remove(&k).unwrap_or(count));
            }
            Some(i)
        }
        /// Refill the expert cache from use counts: every expert of the model as its two matrices `(data, type, rows, cols,
        /// scale)` and how often a decode token is expected to use it. The most used ones that are not in VRAM take the
        /// slots of the least used ones that are, while that gains more than `gain` uses a token, `max` experts at most.
        /// The counts `admit` compares start from the same figures. The caller has synchronised the queue. Returns the
        /// number of experts copied.
        #[allow(clippy::type_complexity)]
        pub fn reseed(&mut self, experts: &[([(&[u8], GgmlType, usize, usize, f32); 2], f32)], gain: f32, max: usize) -> usize {
            self.reclaim();
            // What a use every token adds up to under the halving every 4096 lookups, at some 560 lookups a token.
            const STEADY: f32 = 14.0;
            let key = |m: &(&[u8], GgmlType, usize, usize, f32)| m.0.as_ptr() as usize;
            let (mut held, mut missing) = (vec![], vec![]);
            for (i, (ms, n)) in experts.iter().enumerate() {
                let slot = |m| self.ex.get(&key(m)).copied().filter(|&p| !self.pending.contains(&self.exs[p].0) && !self.pinned.contains(&self.exs[p].1));
                match (slot(&ms[0]), slot(&ms[1])) {
                    (Some(a), Some(b)) => {
                        for p in [a, b] { self.exs[p].3 = n * STEADY; }
                        if gpu_of(self.exs[a].0) == gpu_of(self.exs[b].0) { held.push((*n, i, [a, b])); }
                    }
                    (None, None) => { self.seen.insert(key(&ms[0]), n * STEADY); missing.push((*n, i)); }
                    _ => {}
                }
            }
            held.sort_by(|a, b| a.0.total_cmp(&b.0));
            missing.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mut done = 0;
            for (&(n, i), &(old_n, old, slots)) in missing.iter().zip(&held).take(max) {
                if n <= old_n + gain { break; }
                let (new, was) = (&experts[i].0, &experts[old].0);
                if (0..2).any(|j| (new[j].1, new[j].2, new[j].3) != (was[j].1, was[j].2, was[j].3)) { continue; }
                for j in 0..2 {
                    let (id, _, _, _) = self.exs[slots[j]];
                    // A failed copy leaves the slot's bytes unknown: no expert may be found there.
                    self.ex.remove(&key(&was[j]));
                    if !self.refill(id, new[j].0, new[j].4) { self.exs[slots[j]] = (id, 0, 0, 0.0); return done; }
                    self.ex.insert(key(&new[j]), slots[j]);
                    self.exs[slots[j]] = (id, key(&new[j]), self.now, n * STEADY);
                }
                self.seen.remove(&key(&new[0]));
                self.seen.insert(key(&was[0]), old_n * STEADY);
                done += 1;
            }
            done
        }
        /// Make the matrix at `data` resident as a view of VRAM at `addr` that the caller owns (an expert pool slot),
        /// so lookups such as a prompt chunk's find it. Not counted against the budget, never evicted here; `unpin`
        /// before the slot changes. Nothing changes when the matrix already has an entry.
        pub fn pin(&mut self, data: &[u8], ty: GgmlType, rows: usize, cols: usize, scale: f32, addr: u64) {
            let k = data.as_ptr() as usize;
            if self.ex.contains_key(&k) { return; }
            let t = GpuTensor::new(ty, rows, cols, Buf::new(addr, data.len(), ())).with_scale(scale);
            // A position `unpin` gave back, else the end: a pool slot is pinned and unpinned for as long as it runs,
            // so appending would grow `ts` without bound.
            let Part { ts, free_ts, .. } = &mut self.parts[0];
            let i = take_ts(ts, free_ts, t) as u32;
            self.ex.insert(k, self.exs.len());
            self.exs.push((i, k, self.now, 0.0));
            self.pinned.insert(k);
        }
        /// Drop the `pin` of the matrix at `data`.
        pub fn unpin(&mut self, data: &[u8]) {
            let k = data.as_ptr() as usize;
            if !self.pinned.remove(&k) { return; }
            let p = self.ex.remove(&k).unwrap();
            let (i, ..) = self.exs.swap_remove(p);
            if p < self.exs.len() { self.ex.insert(self.exs[p].1, p); }
            { let Part { ts, free_ts, .. } = &mut self.parts[gpu_of(i)]; give_ts(ts, free_ts, (i & (1 << SHIFT) - 1) as usize) }
        }
        pub fn gemv(&self, i: u32, x: &[f32], y: &mut [f32], staged: Option<(&[u8], GgmlType, usize, usize, f32)>) {
            let p = &self.parts[if i == STAGED { 0 } else { gpu_of(i) }];
            p.be.put(x, &p.x, 0).unwrap();
            if let Some((d, ty, rows, cols, scale)) = staged {
                p.be.htod(d, &p.stage, 0).unwrap();
                let w = GpuTensor::new(ty, rows, cols, Buf::new(p.stage.addr(), d.len(), ())).with_scale(scale);
                p.be.gemv(&w, p.x.addr(), p.y.addr()).unwrap();
            } else {
                p.be.gemv(self.tensor(i), p.x.addr(), p.y.addr()).unwrap();
            }
            trip();
            let got: Vec<f32> = p.be.get(&p.y, 0, y.len()).unwrap();
            y.copy_from_slice(&got);
        }
        /// GEMV of only the first `rows` rows of a resident dense matrix (a vocabulary head shortlist). Returns false
        /// when the matrix is not resident on part 0 or the scratch does not fit; the caller falls back to the full row.
        pub fn gemv_rows_limited(&mut self, m: &Mat, rows: usize, x: &[f32], y: &mut [f32]) -> bool {
            let rb = m.ty.row_bytes(m.cols as u64) as usize;
            if rows == 0 || rows > m.rows || rows.saturating_mul(rb) > m.data.len() || y.len() < rows || x.len() != m.cols {
                return false;
            }
            if self.parts.is_empty() || self.part_of(m) != Some(0) || m.gpu == Some(STAGED) { return false; }
            let p = &self.parts[0];
            if x.len() > p.x.len() / 4 || rows > p.y.len() / 4 { return false; }
            let w = Mat { rows, data: &m.data[..rows * rb], ..*m };
            let (owned, ts) = match self.tensors(p, &[&[w][..]]) { Some(v) => v, None => return false };
            if p.be.put(x, &p.x, 0).is_err() || p.be.gemv(&ts[0], p.x.addr(), p.y.addr()).is_err() { return false; }
            trip();
            let got = match p.be.get::<f32>(&p.y, 0, rows) { Ok(v) => v, Err(_) => return false };
            drop(owned);
            y[..rows].copy_from_slice(&got);
            true
        }
        /// One gemv per matrix, all queued before a single readback per GPU. Job i reads x[i*xs..] (xs = 0: every
        /// job reads x) and writes its rows after job i-1's. Staged experts are uploaded once each into a temporary
        /// buffer, so a layer with both resident and staged experts still batches.
        pub fn batch_mats(&self, ms: &[Mat], x: &[f32], xs: usize) -> Option<Vec<f32>> {
            let on: Vec<usize> = ms.iter().map(|m| self.part_of(m)).collect::<Option<_>>()?;
            let first = *on.first()?;
            if on.iter().all(|&d| d == first) { return self.batch_on(first, ms, x, xs); }
            // Every GPU's batch is queued before the first readback, so the cards run their GEMVs at the same time.
            let mut y = vec![0f32; ms.iter().map(|m| m.rows).sum()];
            let mut queued = vec![];
            for d in 0..self.parts.len() {
                let idx: Vec<usize> = (0..ms.len()).filter(|&i| on[i] == d).collect();
                if idx.is_empty() { continue; }
                let sub: Vec<Mat> = idx.iter().map(|&i| ms[i]).collect();
                let subx: Vec<f32> = if xs == 0 { x.to_vec() } else { idx.iter().flat_map(|&i| x[i * xs..(i + 1) * xs].iter().copied()).collect() };
                queued.push((d, idx, self.batch_queue(d, &sub, &subx, xs)?));
            }
            for (d, idx, (owned, n)) in queued {
                let p = &self.parts[d];
                trip();
                let r = p.be.get(&p.y, 0, n).ok()?;
                drop(owned);
                let mut from = 0;
                for &i in &idx {
                    let to: usize = ms[..i].iter().map(|m| m.rows).sum();
                    y[to..to + ms[i].rows].copy_from_slice(&r[from..from + ms[i].rows]);
                    from += ms[i].rows;
                }
            }
            Some(y)
        }
        fn batch_on(&self, d: usize, ms: &[Mat], x: &[f32], xs: usize) -> Option<Vec<f32>> {
            let (owned, off) = self.batch_queue(d, ms, x, xs)?;
            let p = &self.parts[d];
            trip();
            let y = p.be.get(&p.y, 0, off).ok()?;
            drop(owned);
            Some(y)
        }
        /// `batch_on` without the readback: the staged weights (keep them until the results are read) and the rows queued.
        fn batch_queue(&self, d: usize, ms: &[Mat], x: &[f32], xs: usize) -> Option<(Buf, usize)> {
            let p = &self.parts[d];
            let nx = if xs == 0 { x.len() } else { ms.len() * xs };
            if nx > p.x.len() / 4 { return None; }
            let xsrc = &x[..nx];
            p.be.put(xsrc, &p.x, 0).ok()?;
            let (owned, ts) = self.tensors(p, &[ms])?;
            let mut off = 0;
            for (i, m) in ms.iter().enumerate() {
                if off + m.rows > p.y.len() / 4 { return None; }
                p.be.gemv(&ts[i], p.x.addr() + (4 * i * xs) as u64, p.y.addr() + (4 * off) as u64).ok()?;
                off += m.rows;
            }
            Some((owned, off))
        }
        /// `weights` as tensors for the GEMV: a view of each matrix (the staged ones live in the buffer returned first).
        pub(crate) fn tensors(&self, p: &Part, sides: &[&[Mat]]) -> Option<(Buf, Vec<GpuTensor>)> {
            Self::tensors_on(p, sides)
        }
        fn tensors_on(p: &Part, sides: &[&[Mat]]) -> Option<(Buf, Vec<GpuTensor>)> {
            let (b, ptrs) = Self::weights_on(p, sides)?;
            Some((b, Self::as_tensors(p, sides, ptrs)))
        }
        fn as_tensors(p: &Part, sides: &[&[Mat]], ptrs: Vec<u64>) -> Vec<GpuTensor> {
            sides.iter().flat_map(|s| s.iter()).zip(ptrs).map(|(m, a)| {
                let (soa, e2) = m.gpu.filter(|&t| t != STAGED)
                    .and_then(|t| p.ts.get((t & ((1 << SHIFT) - 1)) as usize))
                    .map_or((false, false), |gt| (gt.soa, gt.e2));
                GpuTensor::new(m.ty, m.rows, m.cols, Buf::new(a, m.data.len(), ())).with_scale(m.scale).with_soa(soa).with_e2(e2)
            }).collect()
        }
        /// The device addresses of the matrices of `sides`, in order. The staged ones are copied into one buffer (the
        /// first value; the caller keeps it until the results are read): one allocation for the chunk, because an
        /// allocation a matrix costs Vulkan over a millisecond each.
        pub(crate) fn weights(&self, p: &Part, sides: &[&[Mat]]) -> Option<(Buf, Vec<u64>)> {
            Self::weights_on(p, sides)
        }
        fn weights_on(p: &Part, sides: &[&[Mat]]) -> Option<(Buf, Vec<u64>)> {
            let n = Self::stage_bytes(sides);
            let b = if n == 0 { Buf::new(0, 0, ()) } else { p.be.alloc(n).ok()? };
            let ptrs = Self::stage_weights_on(p, sides, &b, 0)?;
            Some((b, ptrs))
        }
        fn stage_bytes(sides: &[&[Mat]]) -> usize {
            sides.iter().flat_map(|s| s.iter()).filter(|m| m.gpu == Some(STAGED))
                .map(|m| m.data.len().next_multiple_of(64)).sum()
        }
        /// The large recurrent projections share one prompt. Upload it once and
        /// read each output directly into its final vector, even past SCRATCH.
        pub(crate) fn nemo_projections(&self, ms: &[&Mat], xs: &[&[f32]]) -> Option<Vec<Vec<f32>>> {
            let d = self.part_of(ms.first()?)?;
            let p = &self.parts[d];
            let (cols, n) = (ms[0].cols, xs.len());
            if p.be.name() != "cuda" || xs.iter().any(|x| x.len() != cols)
                || ms.iter().any(|m| m.cols != cols || m.gpu == Some(STAGED) || self.part_of(m) != Some(d)) { return None; }
            let mut sizes = vec![4 * cols * n];
            sizes.extend(ms.iter().map(|m| 4 * m.rows * n));
            let (buf, off) = sections(p, &sizes)?;
            p.be.put(&xs.concat(), &buf, 0).ok()?;
            for (m, &at) in ms.iter().zip(&off[1..]) {
                p.be.gemm_dense(self.tensor(m.gpu?), n, buf.addr(), cols, buf.addr() + at as u64, m.rows, 0).ok()?;
            }
            trip();
            ms.iter().zip(&off[1..]).map(|(m, &at)| p.be.get(&buf, at / 4, n * m.rows).ok()).collect()
        }

        /// One projection of a group of Nemo experts. Preserve expert-major pair order
        /// so that the host can use the same tanh and weighted sum as the CPU path.
        pub(crate) fn nemo_iq_rows(&self, mats: &[Mat], counts: &[usize], ids: Option<&[i32]>, x: &[f32]) -> Option<Vec<f32>> {
            let first = mats.first()?;
            let d = self.part_of(first)?;
            let p = &self.parts[d];
            let (ty, rows, cols) = (first.ty, first.rows, first.cols);
            if p.be.name() != "cuda" || mats.len() != counts.len() || rows == 0 || cols == 0 || x.len() % cols != 0
                || rows % 16 != 0 || cols % 256 != 0 || first.int_dot().is_none()
                || mats.iter().any(|m| self.part_of(m) != Some(d) || m.scale != 1.0
                    || (m.ty, m.rows, m.cols) != (ty, rows, cols)) { return None; }
            let nx = x.len() / cols;
            let np = counts.iter().sum::<usize>();
            if np == 0 || ids.map_or(nx != np, |v| v.len() != np || v.iter().any(|&i| i as usize >= nx)) { return None; }
            let nt = counts.iter().map(|n| n.div_ceil(4)).sum::<usize>();
            // Output, float inputs, Q8_K bytes plus one f32 scale per block,
            // tile descriptors, optional source indices and staged weights.
            let (b, off) = sections(p, &[4 * np * rows, 4 * x.len(), 260 * (x.len() / 256),
                16 * nt, 4 * ids.map_or(0, |v| v.len()), Self::stage_bytes(&[mats])])?;
            let ptrs = self.stage_weights(p, &[mats], &b, off[5])?;
            let mut tiles = Vec::with_capacity(2 * nt);
            let mut start = 0;
            for (ptr, &count) in ptrs.into_iter().zip(counts) {
                for j in (0..count).step_by(4) {
                    tiles.extend([ptr, (start + j) as u64 | ((count - j).min(4) as u64) << 32]);
                }
                start += count;
            }
            p.be.htod(bytes_of(&tiles), &b, off[3]).ok()?;
            p.be.htod(bytes_of(x), &b, off[1]).ok()?;
            let at = |i: usize| b.addr() + off[i] as u64;
            let index = if let Some(ids) = ids { p.be.htod(bytes_of(ids), &b, off[4]).ok()?; at(4) } else { 0 };
            p.be.nemo_iq(ty, at(3), nt, index, at(1), at(2), b.addr(), rows, cols, nx).ok()?;
            trip();
            p.be.get(&b, 0, np * rows).ok()
        }

        fn stage_weights(&self, p: &Part, sides: &[&[Mat]], b: &Buf, off: usize) -> Option<Vec<u64>> {
            Self::stage_weights_on(p, sides, b, off)
        }
        fn stage_weights_on(p: &Part, sides: &[&[Mat]], b: &Buf, mut off: usize) -> Option<Vec<u64>> {
            sides.iter().flat_map(|s| s.iter()).map(|m| Some(match m.gpu? {
                STAGED => {
                    let ptr = b.addr() + off as u64;
                    p.be.htod(m.data, b, off).ok()?;
                    off += m.data.len().next_multiple_of(64);
                    ptr
                }
                t => p.resident_ptr(t)?,
            })).collect()
        }
        /// Inkling's routed experts of one token in one round trip: `gus[i]` x (n gates, then n ups), the activation
        /// on the device (`Backend::situ`, the gate and up rows of expert i times `gs[i]`), then `downs[i]` of that.
        /// The down outputs, one after another. None unless the matrices share one GPU that has the kernel.
        pub fn situ_experts(&self, gus: &[Mat], downs: &[Mat], gs: &[f32], x: &[f32], beta: f32, lb: f32) -> Option<Vec<f32>> {
            let d = self.part_of(gus.first()?)?;
            if gus.iter().chain(downs).any(|m| self.part_of(m) != Some(d)) { return None; }
            let (p, ne, nf, nl) = (&self.parts[d], gus.len(), downs[0].cols, downs[0].rows);
            if x.len() > p.x.len() / 4 || ne * (2 * nf + nl + 1) > p.y.len() / 4 { return None; }
            p.be.put(x, &p.x, 0).ok()?;
            p.be.put(gs, &p.y, ne * (2 * nf + nl)).ok()?;
            let ((owned, ts), at) = (self.tensors(p, &[gus, downs])?, |i: usize| p.y.addr() + (4 * i) as u64);
            for i in 0..ne { p.be.gemv(&ts[i], p.x.addr(), at(i * 2 * nf)).ok()?; }
            p.be.situ(p.y.addr(), nf, ne, at(ne * (2 * nf + nl)), beta, lb).ok()?;
            for i in 0..ne { p.be.gemv(&ts[ne + i], at(i * 2 * nf), at(ne * 2 * nf + i * nl)).ok()?; }
            trip();
            let y = p.be.get(&p.y, ne * 2 * nf, ne * nl).ok()?;
            drop(owned);
            Some(y)
        }
        /// Routed experts with separate gate/up/down matrices in one GPU round trip using `Backend::situ` on device.
        pub fn situ_experts_split(&self, gs: &[Mat], us: &[Mat], downs: &[Mat], x: &[f32], beta: f32, lb: f32) -> Option<Vec<f32>> {
            let d = self.part_of(gs.first()?)?;
            if gs.len() != us.len() || gs.len() != downs.len() { return None; }
            if gs.iter().chain(us).chain(downs).any(|m| self.part_of(m) != Some(d)) { return None; }
            let (p, ne, nf, nl) = (&self.parts[d], gs.len(), downs[0].cols, downs[0].rows);
            if x.len() > p.x.len() / 4 || ne * (2 * nf + nl) > p.y.len() / 4 { return None; }
            p.be.put(x, &p.x, 0).ok()?;
            let ((owned, ts), at) = (self.tensors(p, &[gs, us, downs])?, |i: usize| p.y.addr() + (4 * i) as u64);
            for i in 0..ne {
                p.be.gemv(&ts[i], p.x.addr(), at(i * 2 * nf)).ok()?;
                p.be.gemv(&ts[ne + i], p.x.addr(), at(i * 2 * nf + nf)).ok()?;
            }
            p.be.situ(p.y.addr(), nf, ne, 0, beta, lb).ok()?;
            for i in 0..ne {
                p.be.gemv(&ts[2 * ne + i], at(i * 2 * nf), at(ne * 2 * nf + i * nl)).ok()?;
            }
            trip();
            let y = p.be.get(&p.y, ne * 2 * nf, ne * nl).ok()?;
            drop(owned);
            Some(y)
        }
        /// The experts of `nt` tokens (1 to 4, rows of `x`) with a clamped SwiGLU (`Backend::swiglu_clamp`, `lim` > 0)
        /// in one round trip: GEMVs of the gates and ups, the clamp on the device, GEMVs of the downs, each weight read
        /// once for all the tokens. The down outputs [expert][token][rows].
        pub fn swiglu_experts(&self, gs: &[Mat], us: &[Mat], downs: &[Mat], x: &[f32], nt: usize, lim: f32) -> Option<Vec<f32>> {
            gs.first()?;
            if lim <= 0.0 || !(1..=4).contains(&nt) || gs.len() != us.len() || gs.len() != downs.len() { return None; }
            let d = batch_card(self.deepseek, gs.iter().chain(us).chain(downs).map(|m| m.gpu))?;
            Self::swiglu_experts_on(&self.parts[d], gs, us, downs, x, nt, lim)
        }
        pub(crate) fn swiglu_experts_on(p: &Part, gs: &[Mat], us: &[Mat], downs: &[Mat], x: &[f32], nt: usize, lim: f32) -> Option<Vec<f32>> {
            let (ne, nf, nl) = (gs.len(), downs[0].cols, downs[0].rows);
            if x.len() > p.x.len() / 4 || ne * nt * (2 * nf + nl) > p.y.len() / 4 - IDS { return None; }
            p.be.put(x, &p.x, 0).ok()?;
            // The same staging space serves successive layers and tokens. Reuse
            // prefill slots once their transfer stream has joined.
            let sides = [gs, us, downs];
            let bytes = Self::stage_bytes(&sides);
            let (owned, ts) = if bytes > 0 && bytes <= 3 * SLOT {
                let mut slots = p.slots.lock().unwrap();
                if slots.len() < bytes { *slots = p.be.alloc(bytes).ok()?; }
                let ptrs = Self::stage_weights_on(p, &sides, &slots, 0)?;
                (slots.clone(), Self::as_tensors(p, &sides, ptrs))
            } else {
                Self::tensors_on(p, &sides)?
            };
            let at = |i: usize| p.y.addr() + (4 * i) as u64;
            let mv = |w: &GpuTensor, x: u64, xs: usize, y: u64, ys: usize| if nt == 1 { p.be.gemv(w, x, y) } else { p.be.gemvn(w, x, xs, y, ys, nt) };
            let (cols, gu) = (gs[0].cols, ne * nt * nf);
            let refs: Vec<&GpuTensor> = ts.iter().collect();
            if nt > 1 || Self::gemv_many_on(p, &refs[..2 * ne], p.x.addr(), 0, 2 * ne, at(0)).is_none() {
                for i in 0..ne {
                    mv(&ts[i], p.x.addr(), cols, at(i * nt * nf), nf).ok()?;
                    mv(&ts[ne + i], p.x.addr(), cols, at(gu + i * nt * nf), nf).ok()?;
                }
            }
            p.be.swiglu_clamp(at(0), at(gu), gu, lim).ok()?;
            if nt > 1 || Self::gemv_many_on(p, &refs[2 * ne..], at(0), nf, 1, at(2 * gu)).is_none() {
                for i in 0..ne { mv(&ts[2 * ne + i], at(i * nt * nf), nf, at(2 * gu + i * nt * nl), nl).ok()?; }
            }
            trip();
            let y = p.be.get(&p.y, 2 * gu, ne * nt * nl).ok()?;
            drop(owned);
            Some(y)
        }
        /// `Backend::moe_gemv` over matrices of one shape wherever they sit: y + j * rows = W_j x[j / xg] (rows `xs`
        /// apart) for each W_j of `ws`, in one launch in place of one a matrix. The ids go to the last `IDS` words of
        /// `p.y`. None (the caller runs its loop) off CUDA, on mixed shapes, scaled weights or offsets past i32.
        /// ponytail: CUDA only; the Vulkan moe_gemv's id * stride may not be 64-bit, check before enabling it there.
        fn gemv_many(&self, p: &Part, ws: &[&GpuTensor], x: u64, xs: usize, xg: usize, y: u64) -> Option<()> {
            Self::gemv_many_on(p, ws, x, xs, xg, y)
        }
        fn gemv_many_on(p: &Part, ws: &[&GpuTensor], x: u64, xs: usize, xg: usize, y: u64) -> Option<()> {
            let w0 = ws.first()?;
            if p.be.name() != "cuda" || ws.len() > IDS || ws.iter().any(|w| w.ty != w0.ty || w.rows != w0.rows || w.cols != w0.cols || w.scale != 1.0) { return None; }
            let (base, g, ids) = expert_offsets(&ws.iter().map(|w| w.ptr).collect::<Vec<_>>())?;
            let at = p.y.len() / 4 - IDS;
            p.be.put(&ids, &p.y, at).ok()?;
            p.be.moe_gemv(w0.ty, w0.rows, w0.cols, base, g as usize, p.y.addr() + 4 * at as u64, ws.len(), x, xs, xg, y, None, 0).ok()
        }
        /// Whether `m` lives in VRAM of the first GPU (a staged matrix is copied up to it per use).
        pub fn on_first(&self, m: &Mat) -> bool { self.part_of(m) == Some(0) }
        pub(crate) fn part_of(&self, m: &Mat) -> Option<usize> {
            let i = m.gpu?;
            Some(if i == STAGED { 0 } else { gpu_of(i) })
        }
        /// W x[t] for every row of `xs` (one matrix, several activations). Uses the tensor-core GEMM when there are
        /// enough rows and the GEMV otherwise; staged weights are uploaded once for the whole batch.
        pub fn rows(&self, m: &Mat, xs: &[&[f32]]) -> Option<Vec<f32>> {
            if xs.is_empty() { return Some(vec![]); }
            self.rows_with(m, xs, |be, b, at, n| be.get(b, at, n).ok())
        }
        pub(in crate::deepseek) fn rows_with<R>(&self, m: &Mat, xs: &[&[f32]],
            read: impl FnOnce(&dyn Backend, &Buf, usize, usize) -> Option<R>) -> Option<R> {
            let i = m.gpu?;
            let d = if i == STAGED { 0 } else { gpu_of(i) };
            let p = &self.parts[d];
            if xs.is_empty() { return None; }
            if xs.iter().any(|x| x.len() != m.cols) { return None; }
            let n = xs.len();
            let mut flat = Vec::with_capacity(n * m.cols);
            for x in xs { flat.extend_from_slice(x); }
            let mut owned = vec![];
            let w = if i == STAGED {
                let b = p.be.alloc(m.data.len()).ok()?;
                p.be.htod(m.data, &b, 0).ok()?;
                owned.push(GpuTensor::new(m.ty, m.rows, m.cols, b).with_scale(m.scale));
                &owned[0]
            } else { self.tensor(i) };
            // Reuse the scratch pair when the chunk fits; otherwise allocate a GEMM-sized pair for this call.
            let y = if n * m.cols <= p.x.len() / 4 && n * m.rows <= p.y.len() / 4 {
                p.be.put(&flat, &p.x, 0).ok()?;
                if n <= 4 {
                    p.be.gemvn(w, p.x.addr(), m.cols, p.y.addr(), m.rows, n).ok()?;
                } else {
                    p.be.gemm_dense(w, n, p.x.addr(), m.cols, p.y.addr(), m.rows, 0).ok()?;
                }
                trip();
                read(&*p.be, &p.y, 0, n * m.rows)?
            } else {
                let xb = p.be.zeros::<f32>(n * m.cols).ok()?;
                let yb = p.be.zeros::<f32>(n * m.rows).ok()?;
                p.be.put(&flat, &xb, 0).ok()?;
                p.be.gemm_dense(w, n, xb.addr(), m.cols, yb.addr(), m.rows, 0).ok()?;
                trip();
                read(&*p.be, &yb, 0, n * m.rows)?
            };
            drop(owned);
            Some(y)
        }
        /// The routed experts of a chunk of tokens, all on the device. `x`: one row of activations a token. Expert i
        /// (`gus[i]`: its gate rows then its up rows, both times `gs[i]`; `downs[i]`) runs on `pairs[i]`, a list of (token, slot of the
        /// expert among the `k` of that token, router weight). Returns per token the weighted sum of these experts'
        /// outputs: one upload and one readback of a row a token, whatever the number of pairs.
        /// None when a matrix is on another GPU or the device has no room for the chunk.
        pub fn situ_chunk(&self, gus: &[Mat], downs: &[Mat], gs: &[f32], pairs: &[Vec<(usize, usize, f32)>], x: &[f32], k: usize, beta: f32, lb: f32) -> Option<Vec<f32>> {
            use crate::backend::GEMM_BM;
            let d = self.part_of(gus.first()?)?;
            if gus.iter().chain(downs).any(|m| self.part_of(m) != Some(d) || m.scale != 1.0) { return None; }
            let (p, nf, nl) = (&self.parts[d], downs[0].cols, downs[0].rows);
            let (nt, np) = (x.len() / nl, pairs.iter().map(|v| v.len()).sum::<usize>());
            // GEMM tiles [weights, first pair | pairs << 32] of the gate and up matrices, then of the down ones;
            // then per pair its token, and per (token, slot) the router weight and the pair (weight 0: not here).
            let (mut tiles, mut xrow) = (vec![], vec![]);
            let (mut wts, mut inv) = (vec![0f32; nt * k], vec![0i32; nt * k]);
            let mut shape = [(GgmlType::F32, 0, 0); 2];
            let (owned, ptrs) = self.weights(p, &[gus, downs])?;
            let mut ptrs = ptrs.into_iter();
            for (side, mats) in [gus, downs].into_iter().enumerate() {
                let mut m0 = 0;
                for (m, ps) in mats.iter().zip(pairs) {
                    let w = ptrs.next()?;
                    shape[side] = (m.ty, m.rows, m.cols);
                    for at in (0..ps.len()).step_by(GEMM_BM) {
                        tiles.extend([w, (m0 + at) as u64 | (GEMM_BM.min(ps.len() - at) as u64) << 32]);
                    }
                    m0 += ps.len();
                }
            }
            for &(t, j, w) in pairs.iter().flatten() {
                (wts[t * k + j], inv[t * k + j]) = (w, xrow.len() as i32);
                xrow.push(t as i32);
            }
            let (n_tiles, ints) = (tiles.len() / 4, 2 * tiles.len());
            let sc: Vec<f32> = pairs.iter().zip(gs).flat_map(|(ps, &s)| std::iter::repeat_n(s, ps.len())).collect();
            if x.len() > p.x.len() / 4 || ints + 2 * np + 2 * nt * k > p.y.len() / 4 { return None; }
            // Zeroed: the sums, then per pair the gate and up rows, then per pair the down rows.
            let b = p.be.alloc(4 * (nt * nl + np * (2 * nf + nl))).ok()?;
            let (ia, ya) = (|i: usize| p.y.addr() + 4 * i as u64, |i: usize| b.addr() + 4 * i as u64);
            let (gate_up, down) = (nt * nl, nt * nl + np * 2 * nf);
            p.be.put(x, &p.x, 0).ok()?;
            p.be.put(&tiles, &p.y, 0).ok()?;
            p.be.put(&xrow, &p.y, ints).ok()?;
            p.be.put(&wts, &p.y, ints + np).ok()?;
            p.be.put(&inv, &p.y, ints + np + nt * k).ok()?;
            p.be.put(&sc, &p.y, ints + np + 2 * nt * k).ok()?;
            let [(ty, rows, cols), (dty, drows, dcols)] = shape;
            p.be.gemm(ty, rows, cols, ia(0), n_tiles, p.x.addr(), nl, nt, ia(ints), ya(gate_up), 2 * nf, 0).ok()?;
            p.be.situ(ya(gate_up), nf, np, ia(ints + np + 2 * nt * k), beta, lb).ok()?;
            p.be.gemm(dty, drows, dcols, ia(4 * n_tiles), n_tiles, ya(gate_up), 2 * nf, np, 0, ya(down), nl, 0).ok()?;
            p.be.moe_combine_seq(b.addr(), ya(down), ia(ints + np), ia(ints + np + nt * k), k, 0, 0, nl, nt).ok()?;
            trip();
            let y = p.be.get(&b, 0, nt * nl).ok()?;
            drop(owned);
            Some(y)
        }
        /// SwiGLU experts of a chunk of tokens, all on the device, in four launches whatever the number of experts.
        /// `x`: one row of activations a token. Expert i (`gates[i]`, `ups[i]`, `downs[i]`) runs on `pairs[i]`, a list
        /// of (token, slot of the expert among the `k` of that token, router weight). Returns per token the weighted
        /// sum of these experts' outputs. `lim` > 0 clamps as `ops::swiglu_clamp` (an extra launch). None when a matrix
        /// is on another GPU or the chunk does not fit.
        pub fn swiglu_chunk(&self, gates: &[Mat], ups: &[Mat], downs: &[Mat], pairs: &[Vec<(usize, usize, f32)>], x: &[f32], k: usize, lim: f32) -> Option<Vec<f32>> {
            gates.first()?;
            let d = batch_card(self.deepseek, gates.iter().chain(ups).chain(downs).map(|m| if m.scale == 1.0 { m.gpu } else { None }))?;
            Self::swiglu_chunk_on(&self.parts[d], gates, ups, downs, pairs, x, k, lim)
        }
        pub(crate) fn swiglu_chunk_on(p: &Part, gates: &[Mat], ups: &[Mat], downs: &[Mat], pairs: &[Vec<(usize, usize, f32)>], x: &[f32], k: usize, lim: f32) -> Option<Vec<f32>> {
            use crate::backend::GEMM_BM;
            let (nf, nl) = (downs[0].cols, downs[0].rows);
            let (nt, np) = (x.len() / gates[0].cols, pairs.iter().map(|v| v.len()).sum::<usize>());
            // GEMM tiles [weights, first pair | pairs << 32] of the gates, the ups, the downs.
            let (mut tiles, mut xrow) = (vec![], vec![]);
            let (mut wts, mut inv) = (vec![0f32; nt * k], vec![0i32; nt * k]);
            let mut shape = [(GgmlType::F32, 0, 0); 3];
            let sides = [gates, ups, downs];
            // Experts with a staged matrix stream through three VRAM slots (on CUDA, where the copies overlap the
            // GEMMs): the resident experts first, then groups that fit a slot. Elsewhere `weights` copies them all.
            let staged = |i: usize| sides.iter().map(|s| if s[i].gpu == Some(STAGED) { s[i].data.len().next_multiple_of(256) } else { 0 }).sum::<usize>();
            let stream = p.be.beside_overlaps() && (0..gates.len()).any(|i| staged(i) > 0) && (0..gates.len()).all(|i| staged(i) <= SLOT);
            let slots = if stream {
                let mut b = p.slots.lock().unwrap();
                if b.len() < 3 * SLOT && let Ok(big) = p.be.alloc(3 * SLOT) { *b = big; }
                (b.len() >= 3 * SLOT).then(|| b.clone())
            } else { None };
            let mut order: Vec<usize> = (0..gates.len()).collect();
            // groups: (first, end) in `order`; copies: per group (host bytes, offset in the group's slot)
            let (mut groups, mut copies): (Vec<(usize, usize)>, Vec<Vec<(&[u8], usize)>>) = (vec![], vec![]);
            let mut at_of = vec![0u64; 3 * gates.len()];
            let owned = match &slots {
                Some(sb) => {
                    order.sort_by_key(|&i| staged(i) > 0);
                    let mut fill = SLOT;
                    for (o, &i) in order.iter().enumerate() {
                        for (side, mats) in sides.iter().enumerate() {
                            if mats[i].gpu != Some(STAGED) { at_of[3 * i + side] = p.resident_ptr(mats[i].gpu?)?; }
                        }
                        if staged(i) == 0 { continue; }
                        if fill + staged(i) > SLOT { groups.push((o, o)); copies.push(vec![]); fill = 0; }
                        let g = groups.len() - 1;
                        groups[g].1 = o + 1;
                        for (side, mats) in sides.iter().enumerate() {
                            if mats[i].gpu != Some(STAGED) { continue; }
                            at_of[3 * i + side] = sb.addr() + ((g % 3) * SLOT + fill) as u64;
                            copies[g].push((mats[i].data, (g % 3) * SLOT + fill));
                            fill += mats[i].data.len().next_multiple_of(256);
                        }
                    }
                    Buf::new(0, 0, ())
                }
                None => {
                    let (owned, ptrs) = Self::weights_on(p, &sides)?;
                    for (j, a) in ptrs.into_iter().enumerate() { at_of[3 * (j % gates.len()) + j / gates.len()] = a; }
                    owned
                }
            };
            // per expert in `order`: its first tile and its first pair
            let (mut tile_at, mut pair_at) = (vec![0usize; gates.len() + 1], vec![0usize; gates.len() + 1]);
            for (side, mats) in sides.iter().enumerate() {
                let mut m0 = 0;
                for (o, &i) in order.iter().enumerate() {
                    let (m, ps) = (&mats[i], &pairs[i]);
                    if m0 > 0 && shape[side] != (m.ty, m.rows, m.cols) { return None; }
                    shape[side] = (m.ty, m.rows, m.cols);
                    if side == 0 { (tile_at[o], pair_at[o]) = (tiles.len() / 2, m0); }
                    for at in (0..ps.len()).step_by(GEMM_BM) {
                        tiles.extend([at_of[3 * i + side], (m0 + at) as u64 | (GEMM_BM.min(ps.len() - at) as u64) << 32]);
                    }
                    m0 += ps.len();
                }
                if side == 0 { (tile_at[gates.len()], pair_at[gates.len()]) = (tiles.len() / 2, m0); }
            }
            for &i in &order {
                for &(t, j, w) in &pairs[i] {
                    (wts[t * k + j], inv[t * k + j]) = (w, xrow.len() as i32);
                    xrow.push(t as i32);
                }
            }
            let (n_tiles, ints) = (tiles.len() / 6, 2 * tiles.len());
            if ints + np + 2 * nt * k > p.y.len() / 4 { return None; }
            // A chunk whose activations do not fit the scratch (more than about 1950 tokens of 2560) gets its own
            // buffer for this call, as `rows` does, instead of each expert going through a round trip of its own.
            let xb = if x.len() > p.x.len() / 4 { Some(p.be.alloc(4 * x.len()).ok()?) } else { None };
            let xd = xb.as_ref().unwrap_or(&p.x);
            // Zeroed: the sums, then per pair the activation rows, then per pair the down rows.
            // A clamp keeps the ups apart (after the down rows) for the `swiglu_clamp` launch.
            let clamp = lim > 0.0;
            let b = p.be.alloc(4 * (nt * nl + np * (nf + nl) + if clamp { np * nf } else { 0 })).ok()?;
            let (ia, ya) = (|i: usize| p.y.addr() + 4 * i as u64, |i: usize| b.addr() + 4 * i as u64);
            let (act, down, upr) = (nt * nl, nt * nl + np * nf, nt * nl + np * (nf + nl));
            p.be.put(x, xd, 0).ok()?;
            p.be.put(&tiles, &p.y, 0).ok()?;
            p.be.put(&xrow, &p.y, ints).ok()?;
            p.be.put(&wts, &p.y, ints + np).ok()?;
            p.be.put(&inv, &p.y, ints + np + nt * k).ok()?;
            let [(gt, gr, gc), (ut, ur, uc), (dt, dr, dc)] = shape;
            // The experts order[a..b]: their tiles are contiguous on each side, their pairs too.
            let run = |a: usize, b: usize| -> Option<()> {
                let (t0, nn, p0, pn) = (tile_at[a], tile_at[b] - tile_at[a], pair_at[a], pair_at[b] - pair_at[a]);
                if nn == 0 { return Some(()); }
                p.be.gemm(gt, gr, gc, ia(4 * t0), nn, xd.addr(), gc, nt, ia(ints), ya(act), nf, 0).ok()?;
                if clamp {
                    p.be.gemm(ut, ur, uc, ia(4 * (n_tiles + t0)), nn, xd.addr(), uc, nt, ia(ints), ya(upr), nf, 0).ok()?;
                    p.be.swiglu_clamp(ya(act + p0 * nf), ya(upr + p0 * nf), pn * nf, lim).ok()?;
                } else {
                    p.be.gemm(ut, ur, uc, ia(4 * (n_tiles + t0)), nn, xd.addr(), uc, nt, ia(ints), ya(act), nf, 1).ok()?;
                }
                p.be.gemm(dt, dr, dc, ia(4 * (2 * n_tiles + t0)), nn, ya(act), nf, np, 0, ya(down), nl, 0).ok()
            };
            match &slots {
                None => run(0, gates.len())?,
                Some(sb) => {
                    // Step s: the GEMMs of group s - 2 (whose copies the stream waits for after step s - 1), then the
                    // copies of group s into the slot of group s - 3 (its GEMMs queued before this step's copies).
                    let ng = groups.len();
                    for st in 0..ng + 2 {
                        p.be.beside(&mut || {
                            let e = || anyhow::anyhow!("swiglu_chunk");
                            if st == 1 { run(0, groups[0].0).ok_or_else(e)?; }
                            if st >= 2 { run(groups[st - 2].0, groups[st - 2].1).ok_or_else(e)?; }
                            if st < ng { for &(d, off) in &copies[st] { p.be.htod(d, sb, off)?; } }
                            Ok(())
                        }).ok()?;
                    }
                    p.be.beside_join().ok()?;
                }
            }
            p.be.moe_combine_seq(b.addr(), ya(down), ia(ints + np), ia(ints + np + nt * k), k, 0, 0, nl, nt).ok()?;
            trip();
            let y = p.be.get(&b, 0, nt * nl).ok()?;
            drop(owned);
            Some(y)
        }
        /// NemoChonk's routed experts of a prompt chunk: expert i is `ups[i]`, the squared ReLU (clamped at `lim`) and
        /// `downs[i]`, applied to the token rows `pairs[i]` = (token, slot, weight) of `x`. Returns, per token, the
        /// weighted sum of the down rows of its slots `0..k` that these experts cover. Staged experts are copied up
        /// into one buffer for the call, so the caller bounds how many it passes. None when a matrix is on another GPU
        /// or the chunk does not fit the scratch buffers.
        pub fn relu2_chunk(&self, ups: &[Mat], downs: &[Mat], pairs: &[Vec<(usize, usize, f32)>], x: &[f32], k: usize, lim: f32) -> Option<Vec<f32>> {
            use crate::backend::GEMM_BM;
            let t0 = std::time::Instant::now();
            let d = self.part_of(ups.first()?)?;
            if ups.iter().chain(downs).any(|m| self.part_of(m) != Some(d) || m.scale != 1.0) { return None; }
            let (p, nf, nl) = (&self.parts[d], downs[0].cols, downs[0].rows);
            let (n, nt, np) = (ups.len(), x.len() / ups[0].cols, pairs.iter().map(|v| v.len()).sum::<usize>());
            let sides = [ups, downs];
            // Keep the staging area after the output rows. The synchronous readback
            // below finishes both GEMMs before the next group reuses this scratch.
            let need = 4 * (nt * nl + np * (nf + nl));
            let (b, off) = sections(p, &[need.next_multiple_of(64), Self::stage_bytes(&sides)])?;
            let ptrs = self.stage_weights(p, &sides, &b, off[1])?;
            // Direct-global grouped GEMV for fully resident experts (multi-token prefill): no staged tiles, no
            // shared-memory per-tile GEMM, matching the Apple direct-GEMV route.
            let gemv_ok = matches!(p.be.name(), "cuda" | "vulkan") && crate::nemochonk::forward::fast()
                && ups.iter().chain(downs).all(|m| m.gpu.is_some() && m.gpu != Some(STAGED));
            // Bounded token chunks: GEMV metadata scans scale with slots, so long prompts fall back to the GROUPED
            // GEMM tiles (dedupe across all slots is a win only up to this many token-expert pairs).
            let gemv_max: usize = std::env::var("STRATA_NEMO_PREFILL_GEMV_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(64);
            let mat_fmt = |m: &Mat| m.gpu.filter(|&t| t != STAGED)
                .and_then(|t| p.ts.get((t & ((1 << SHIFT) - 1)) as usize))
                .map_or((false, false), |gt| (gt.soa, gt.e2));
            let (up_soa, up_e2) = mat_fmt(&ups[0]);
            let (dn_soa, dn_e2) = mat_fmt(&downs[0]);
            if ups.iter().any(|m| mat_fmt(m) != (up_soa, up_e2)) || downs.iter().any(|m| mat_fmt(m) != (dn_soa, dn_e2)) { return None; }
            let up_sf = (if up_soa { crate::backend::SOA_W } else { 0 }) | (if up_e2 { crate::backend::MXFP4_E2_W } else { 0 });
            let dn_sf = (if dn_soa { crate::backend::SOA_W } else { 0 }) | (if dn_e2 { crate::backend::MXFP4_E2_W } else { 0 });
            let use_gemv = gemv_ok && ((nt == 1 && pairs.iter().all(|ps| ps.len() == 1)) || (nt > 1 && nt <= gemv_max && !up_soa && !dn_soa));
            let vectors = if use_gemv { expert_offsets(&ptrs[..n]).zip(expert_offsets(&ptrs[n..])) } else { None };
            let multi = vectors.is_some() && nt > 1;
            // GEMM tiles [weights, first pair | pairs << 32] of the ups, then of the downs.
            let (mut tiles, mut xrow) = (vec![], vec![]);
            let small_bm = if vectors.is_none() { p.be.small_tile_bm(nt) } else { None };
            let bm = small_bm.unwrap_or(GEMM_BM);
            let tile_flag = if small_bm == Some(8) { crate::backend::TILES8 } else if small_bm == Some(16) { crate::backend::TILES16 } else if small_bm == Some(32) { crate::backend::TILES32 } else { 0 };
            let (mut wts, mut inv) = (vec![0f32; nt * k], vec![0i32; nt * k]);
            let (mut ids_up, mut ids_dn, mut x_slots) = (vec![], vec![], vec![]);
            let mut shape = [(GgmlType::F32, 0, 0); 2];
            for (side, mats) in sides.iter().enumerate() {
                let mut m0 = 0;
                for (i, (m, ps)) in mats.iter().zip(pairs).enumerate() {
                    if m0 > 0 && shape[side] != (m.ty, m.rows, m.cols) { return None; }
                    shape[side] = (m.ty, m.rows, m.cols);
                    for at in (0..ps.len()).step_by(bm) {
                        tiles.extend([ptrs[side * n + i], (m0 + at) as u64 | (bm.min(ps.len() - at) as u64) << 32]);
                    }
                    m0 += ps.len();
                }
            }
            for (i, ps) in pairs.iter().enumerate() {
                for &(t, j, w) in ps {
                    let slot = xrow.len();
                    (wts[t * k + j], inv[t * k + j]) = (w, slot as i32);
                    xrow.push(t as i32);
                    if multi {
                        let (upv, dnv) = vectors.as_ref().unwrap();
                        ids_up.push(upv.2[i]);
                        ids_dn.push(dnv.2[i]);
                        x_slots.extend_from_slice(&x[t * nl..(t + 1) * nl]);
                    }
                }
            }
            let (n_tiles, ints) = (tiles.len() / 4, 2 * tiles.len());
            let ids_words = if multi { 2 * np } else { ints };
            if np == 0 || ids_words + np + 2 * nt * k > p.y.len() / 4 { return None; }
            let xneed = if multi { np * nl } else { x.len() };
            let xb = if xneed > p.x.len() / 4 { Some(p.be.alloc(4 * xneed).ok()?) } else { None };
            let xd = xb.as_ref().unwrap_or(&p.x);
            // Only the combine adds to old values. Both GEMMs overwrite every pair.
            p.be.memset(&Buf::new(b.addr(), 4 * nt * nl, b.clone())).ok()?;
            let (ia, ya) = (|i: usize| p.y.addr() + 4 * i as u64, |i: usize| b.addr() + 4 * i as u64);
            let (act, down) = (nt * nl, nt * nl + np * nf);
            if multi { p.be.put(&x_slots, xd, 0).ok()?; } else { p.be.put(x, xd, 0).ok()?; }
            // One copy for the ID lists / tile lists, input row indices, weights and inverse map.
            let mut meta = Vec::with_capacity(4 * (ids_words + np + 2 * nt * k));
            if let Some((up, down)) = &vectors {
                if multi {
                    meta.extend_from_slice(bytes_of(&ids_up));
                    meta.extend_from_slice(bytes_of(&ids_dn));
                } else {
                    meta.extend_from_slice(bytes_of(&up.2));
                    meta.extend_from_slice(bytes_of(&down.2));
                }
                meta.resize(4 * ids_words, 0);
            } else {
                meta.extend_from_slice(bytes_of(&tiles));
            }
            meta.extend_from_slice(bytes_of(&xrow));
            meta.extend_from_slice(bytes_of(&wts));
            meta.extend_from_slice(bytes_of(&inv));
            p.be.htod(&meta, &p.y, 0).ok()?;
            let t1 = std::time::Instant::now();
            let [(ut, ur, uc), (dt, dr, dc)] = shape;
            if let Some((up, dn)) = vectors {
                if multi {
                    p.be.moe_gemv(ut, ur, uc, up.0, up.1, ia(0), np, xd.addr(), uc, 1, ya(act), None, 0).ok()?;
                    p.be.relu_sqr(ya(act), np * nf, lim).ok()?;
                    p.be.moe_gemv(dt, dr, dc, dn.0, dn.1, ia(np), np, ya(act), nf, 1, ya(down), None, 0).ok()?;
                } else {
                    p.be.moe_gemv_unique_soa(ut, ur, uc, up.0, up.1, ia(0), n, xd.addr(), uc, n, ya(act), None, 0, up_soa).ok()?;
                    p.be.relu_sqr(ya(act), np * nf, lim).ok()?;
                    p.be.moe_gemv_unique_soa(dt, dr, dc, dn.0, dn.1, ia(n), n, ya(act), nf, 1, ya(down), None, 0, dn_soa).ok()?;
                }
            } else {
                p.be.gemm(ut, ur, uc, ia(0), n_tiles, xd.addr(), uc, nt, ia(ints), ya(act), nf, tile_flag | up_sf).ok()?;
                p.be.relu_sqr(ya(act), np * nf, lim).ok()?;
                p.be.gemm(dt, dr, dc, ia(4 * n_tiles), n_tiles, ya(act), nf, np, 0, ya(down), nl, tile_flag | dn_sf).ok()?;
            }
            p.be.moe_combine_seq(b.addr(), ya(down), ia(ids_words + np), ia(ids_words + np + nt * k), k, 0, 0, nl, nt).ok()?;
            let t2 = std::time::Instant::now();
            trip();
            let y = p.be.get(&b, 0, nt * nl).ok()?;
            let t3 = std::time::Instant::now();
            RELU2_T[0].fetch_add((t1 - t0).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            RELU2_T[1].fetch_add((t2 - t1).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            RELU2_T[2].fetch_add((t3 - t2).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            Some(y)
        }
        /// A device copy of `v` on the first GPU. Up to `SMALL_MAX` bytes it is a slice of a shared 4 MiB chunk (256 B
        /// aligned), because a HIP allocation rounds up to 2 MiB and NemoChonk's ~480 per-layer vectors would otherwise
        /// take ~870 MiB for 84 MiB of data. Larger vectors get their own allocation.
        pub fn small_f32(&self, v: &[f32]) -> Option<Buf> {
            let p = self.parts.first()?;
            let bytes = 4 * v.len().max(1);
            let b = if bytes > SMALL_MAX || !arena_on(&*p.be) { p.be.alloc(bytes).ok()? } else {
                let mut cur = self.small.lock().unwrap();
                let len = bytes.next_multiple_of(CHUNK_ALIGN);
                if !cur.as_ref().is_some_and(|(c, used)| used + len <= c.len()) { *cur = Some((p.be.alloc(SMALL_CHUNK).ok()?, 0)); }
                let (chunk, used) = cur.as_mut().unwrap();
                let view = Buf::new(chunk.addr() + *used as u64, bytes, chunk.clone());
                *used += len;
                view
            };
            if !v.is_empty() { p.be.put(v, &b, 0).ok()?; } else { p.be.put(&[0f32], &b, 0).ok()?; }
            Some(b)
        }
        /// Device copy of one NemoChonk recurrent layer's state and small weights (`nemo_gdp_step`), on the first GPU.
        /// `conv_w` is `[channel][tap]`; `a`, `dtb` and `norm` are the layer's f32 vectors.
        pub fn nemo_gdp_new(&self, conv_w: &[f32], a: &[f32], dtb: &[f32], norm: &[f32], conv_len: usize, state_len: usize, work_len: usize) -> Option<NemoGdp> {
            self.parts.first()?;
            let up = |v: &[f32]| self.small_f32(v);
            let zero = |n: usize| -> Option<Buf> { up(&vec![0f32; n]) };
            Some(NemoGdp { conv_w: up(conv_w)?, a: up(a)?, dtb: up(dtb)?, norm: up(norm)?, conv: zero(conv_len)?, state: zero(state_len)?, work: zero(work_len)? })
        }
        /// Replace the device conv state and delta-net state of `g` (host values are authoritative after a CPU forward).
        pub fn nemo_gdp_set(&self, g: &NemoGdp, conv: &[f32], state: &[f32]) -> Option<()> {
            let p = self.parts.first()?;
            p.be.put(conv, &g.conv, 0).ok()?;
            p.be.put(state, &g.state, 0).ok()
        }
        /// The device conv state and delta-net state of `g`.
        pub fn nemo_gdp_get(&self, g: &NemoGdp, conv_len: usize, state_len: usize) -> Option<(Vec<f32>, Vec<f32>)> {
            let p = self.parts.first()?;
            trip();
            Some((p.be.get(&g.conv, 0, conv_len).ok()?, p.be.get(&g.state, 0, state_len).ok()?))
        }
        /// NemoChonk's MoE input of one token in one round trip: the router logits `gate` and the latent `lat` of `xr`, then the
        /// shared expert on `xc` (its up `up_sh`, the clamped squared ReLU, its down `down_sh`). Returns (logits, latent, shared
        /// down rows). None unless the four matrices are in VRAM on the first GPU.
        pub fn nemo_moe_in(&self, gate: &Mat, lat: &Mat, up_sh: &Mat, down_sh: &Mat, xr: &[f32], xc: &[f32], lim: f32) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)> {
            let p = self.parts.first()?;
            let all = [*gate, *lat, *up_sh, *down_sh];
            if all.iter().any(|m| self.part_of(m) != Some(0) || m.gpu == Some(STAGED)) { return None; }
            let (ng, nl, nu, nd) = (gate.rows, lat.rows, up_sh.rows, down_sh.rows);
            if xr.len() + xc.len() > p.x.len() / 4 || ng + nl + nu + nd > p.y.len() / 4 { return None; }
            let (owned, ts) = self.tensors(p, &[&all[..]])?;
            p.be.put(xr, &p.x, 0).ok()?;
            p.be.put(xc, &p.x, xr.len()).ok()?;
            let (xa, ya) = (p.x.addr(), p.y.addr());
            let y = |i: usize| ya + 4 * i as u64;
            p.be.gemv(&ts[0], xa, y(0)).ok()?;
            p.be.gemv(&ts[1], xa, y(ng)).ok()?;
            p.be.gemv(&ts[2], xa + 4 * xr.len() as u64, y(ng + nl)).ok()?;
            p.be.relu_sqr(y(ng + nl), nu, lim).ok()?;
            p.be.gemv(&ts[3], y(ng + nl), y(ng + nl + nu)).ok()?;
            trip();
            let mut v = p.be.get(&p.y, 0, ng + nl + nu + nd).ok()?;
            drop(owned);
            let shared = v.split_off(ng + nl + nu)[..].to_vec();
            v.truncate(ng + nl);
            let latent = v.split_off(ng);
            Some((v, latent, shared))
        }
        /// NemoChonk decode MoE input with both activations already on the device: router logits and latent from `xr`
        /// (the router stream read), shared expert down rows from `xc` (the block input read). Shared rows stay on
        /// Early router projection + top-k on the pre-mixer `xr` (`nd.fin[n..2n]`), returning `(expert_id, weight)`
        /// for staged layers so the CPU can `madvise(WILLNEED)` those experts while the GPU executes the mixer.
        pub fn nemo_route_early(&self, gate: &Mat, xr: u64, bias: u64, n_expert: usize, k: usize, weights_norm: bool, weights_scale: f32) -> Option<Vec<(usize, f32)>> {
            let p = self.parts.first()?;
            if self.part_of(gate) != Some(0) || gate.gpu == Some(STAGED) || n_expert == 0 || k == 0 || k > 32 { return None; }
            if gate.rows != n_expert || n_expert + 3 * k > p.y.len() / 4 { return None; }
            let (owned, ts) = self.tensors(p, &[&[*gate][..]])?;
            let y = |i: usize| p.y.addr() + 4 * i as u64;
            p.be.gemv(&ts[0], xr, y(0)).ok()?;
            p.be.nemo_route(y(0), bias, y(n_expert), y(n_expert + k), y(n_expert + 2 * k), n_expert, k, weights_norm, weights_scale, 1).ok()?;
            let v: Vec<u32> = p.be.get(&p.y, n_expert, 2 * k).ok()?;
            drop(owned);
            Some((0..k).map(|i| (v[i] as usize, f32::from_bits(v[k + i]))).collect())
        }

        /// the device; only logits and latent come back. Returns (logits, latent, shared down address).
        pub fn nemo_moe_in_dev(&self, gate: &Mat, lat: &Mat, up_sh: &Mat, down_sh: &Mat, xr: u64, xc: u64, lim: f32) -> Option<(Vec<f32>, Vec<f32>, u64)> {
            let p = self.parts.first()?;
            let all = [*gate, *lat, *up_sh, *down_sh];
            if all.iter().any(|m| self.part_of(m) != Some(0) || m.gpu == Some(STAGED)) { return None; }
            let (ng, nl, nu, nd) = (gate.rows, lat.rows, up_sh.rows, down_sh.rows);
            if ng + nl + nu > p.y.len() / 4 { return None; }
            let shared = {
                let mut sh = self.nemo_shared.lock().unwrap();
                if sh.as_ref().is_none_or(|b| b.len() < 4 * nd) { *sh = p.be.alloc(4 * nd).ok(); }
                sh.clone()?
            };
            let (owned, ts) = self.tensors(p, &[&all[..]])?;
            let y = |i: usize| p.y.addr() + 4 * i as u64;
            p.be.gemv(&ts[0], xr, y(0)).ok()?;
            p.be.gemv(&ts[1], xr, y(ng)).ok()?;
            p.be.gemv(&ts[2], xc, y(ng + nl)).ok()?;
            p.be.relu_sqr(y(ng + nl), nu, lim).ok()?;
            p.be.gemv(&ts[3], y(ng + nl), shared.addr()).ok()?;
            trip();
            let mut v = p.be.get(&p.y, 0, ng + nl).ok()?;
            drop(owned);
            let latent = v.split_off(ng);
            Some((v, latent, shared.addr()))
        }
        /// NemoChonk decode MoE finish on the device, decode (one token, one use per expert) only: the grouped expert
        /// GEMV of the selected experts, then the routed RMS norm, `lat_up`, and the shared expert add. Returns the
        /// device address of the FFN output row (`lat_up.rows` floats in the part's x scratch); no host readback.
        #[allow(clippy::too_many_arguments)]
        pub fn nemo_moe_finish_dev(&self, ups: &[Mat], downs: &[Mat], pairs: &[Vec<(usize, usize, f32)>], x: &[f32], k: usize, lim: f32,
                                   lat_up: &Mat, rnorm: u64, shared: u64, eps: f32) -> Option<u64> {
            use crate::backend::GEMM_BM;
            if !crate::nemochonk::forward::fast() || self.parts.len() != 1 { return None; }
            if self.part_of(ups.first()?)? != 0 || ups.iter().chain(downs).any(|m| self.part_of(m) != Some(0) || m.scale != 1.0) { return None; }
            if self.part_of(lat_up) != Some(0) || lat_up.gpu == Some(STAGED) { return None; }
            let p = &self.parts[0];
            let (n, nf, nl) = (ups.len(), downs[0].cols, downs[0].rows);
            let np: usize = pairs.iter().map(|v| v.len()).sum();
            if n == 0 || downs.len() != n || np != n || pairs.iter().any(|ps| ps.len() != 1) || x.len() != nl { return None; }
            if nl + lat_up.rows > p.x.len() / 4 { return None; }
            let sides = [ups, downs];
            let need = 4 * (nl + np * (nf + nl));
            let (b, off) = sections(p, &[need.next_multiple_of(64), Self::stage_bytes(&sides)])?;
            let ptrs = self.stage_weights(p, &sides, &b, off[1])?;
            // Tiles only size the metadata area (ids for the grouped GEMV, then xrow/wts/inv).
            let (mut tiles, mut xrow) = (vec![], vec![]);
            let (mut wts, mut inv) = (vec![0f32; k], vec![0i32; k]);
            let mut shape = [(GgmlType::F32, 0, 0); 2];
            for (side, mats) in sides.iter().enumerate() {
                let mut m0 = 0;
                for (i, (m, ps)) in mats.iter().zip(pairs).enumerate() {
                    if m0 > 0 && shape[side] != (m.ty, m.rows, m.cols) { return None; }
                    shape[side] = (m.ty, m.rows, m.cols);
                    for at in (0..ps.len()).step_by(GEMM_BM) {
                        tiles.extend([ptrs[side * n + i], (m0 + at) as u64 | (GEMM_BM.min(ps.len() - at) as u64) << 32]);
                    }
                    m0 += ps.len();
                }
            }
            for (i, ps) in pairs.iter().enumerate() {
                for &(t, j, w) in ps {
                    if t != 0 { return None; }
                    wts[j] = w;
                    inv[j] = i as i32;
                    xrow.push(0i32);
                }
            }
            let ints = 2 * tiles.len();
            if ints + np + 2 * k > p.y.len() / 4 { return None; }
            let vectors = expert_offsets(&ptrs[..n]).zip(expert_offsets(&ptrs[n..]))?;
            let mut meta = Vec::with_capacity(4 * (ints + np + 2 * k));
            meta.extend_from_slice(bytes_of(&(vectors.0).2));
            meta.extend_from_slice(bytes_of(&(vectors.1).2));
            meta.resize(4 * ints, 0);
            meta.extend_from_slice(bytes_of(&xrow));
            meta.extend_from_slice(bytes_of(&wts));
            meta.extend_from_slice(bytes_of(&inv));
            p.be.memset(&Buf::new(b.addr(), 4 * nl, b.clone())).ok()?;
            p.be.put(x, &p.x, 0).ok()?;
            let ia = |i: usize| p.y.addr() + 4 * i as u64;
            let ya = |i: usize| b.addr() + 4 * i as u64;
            let (act, down) = (nl, nl + np * nf);
            p.be.htod(&meta, &p.y, 0).ok()?;
            let [(ut, ur, uc), (dt, dr, dc)] = shape;
            let (up, dn) = vectors;
            let mat_soa = |m: &Mat| m.gpu.filter(|&t| t != STAGED)
                .and_then(|t| p.ts.get((t & ((1 << SHIFT) - 1)) as usize))
                .is_some_and(|gt| gt.soa);
            let (up_soa, dn_soa) = (mat_soa(&ups[0]), mat_soa(&downs[0]));
            if ups.iter().any(|m| mat_soa(m) != up_soa) || downs.iter().any(|m| mat_soa(m) != dn_soa) { return None; }
            p.be.moe_gemv_unique_soa(ut, ur, uc, up.0, up.1, ia(0), n, p.x.addr(), uc, n, ya(act), None, 0, up_soa).ok()?;
            p.be.relu_sqr(ya(act), np * nf, lim).ok()?;
            p.be.moe_gemv_unique_soa(dt, dr, dc, dn.0, dn.1, ia(n), n, ya(act), nf, 1, ya(down), None, 0, dn_soa).ok()?;
            p.be.moe_combine_seq(b.addr(), ya(down), ia(ints + np), ia(ints + np + k), k, 0, 0, nl, 1).ok()?;
            // Latent RMS norm (into the now-free x scratch), lat_up, then add the shared down rows.
            let lat_addr = p.x.addr();
            p.be.rms_norm(b.addr(), nl, rnorm, lat_addr, nl, nl, 1, eps).ok()?;
            let lt = self.tensor(lat_up.gpu?);
            let upd = lat_addr + 4 * nl as u64;
            p.be.gemv(lt, lat_addr, upd).ok()?;
            p.be.add(upd, shared, lt.rows).ok()?;
            trip();
            Some(upd)
        }
        /// NemoChonk decode MoE fully on the device: router projections, biased top-k selection, grouped resident-expert
        /// GEMVs from the bulk buffers, fused combine+RMSNorm, and `lat_up`. Returns `(out, shared_down)` so
        /// `nemo_write_add` fuses the final residual add into the stream write with zero extra dispatch.
        #[allow(clippy::too_many_arguments)]
        pub fn nemo_moe_dev(&self, up: &Mat, down: &Mat, gate: &Mat, lat: &Mat, up_sh: &Mat, down_sh: &Mat, lat_up: &Mat,
                            xr: u64, xc: u64, rnorm: u64, bias: u64, n_expert: usize, k: usize,
                            weights_norm: bool, weights_scale: f32, lim: f32, eps: f32) -> Option<(u64, u64)> {
            if !crate::nemochonk::forward::fast() || self.parts.len() != 1 { return None; }
            let p = &self.parts[0];
            let all = [*gate, *lat, *up_sh, *down_sh, *lat_up];
            if all.iter().any(|m| self.part_of(m) != Some(0) || m.gpu == Some(STAGED)) { return None; }
            if up.scale != 1.0 || down.scale != 1.0 || n_expert == 0 || k == 0 || k > 32 { return None; }
            if up.rows % n_expert != 0 || down.rows % n_expert != 0 { return None; }
            let (ng, nl, nu, nd) = (gate.rows, lat.rows, up_sh.rows, down_sh.rows);
            let (upr, dnr, nf) = (up.rows / n_expert, down.rows / n_expert, down.cols);
            if ng != n_expert || up.cols != nl || lat.cols != gate.cols || up_sh.cols != gate.cols || down_sh.cols != nu
                || upr != nf || dnr != nl || lat_up.rows != nd { return None; }
            let (up_base, up_stride, up_soa) = { let (_, a, s, soa, _) = self.nemo_bulk.get(&(up.data.as_ptr() as usize))?; (*a, *s, *soa) };
            let (down_base, down_stride, dn_soa) = { let (_, a, s, soa, _) = self.nemo_bulk.get(&(down.data.as_ptr() as usize))?; (*a, *s, *soa) };
            // lg, lat, shup, shdown, upact, down, comb, normed, out, ids, wts, inv
            let words = [ng, nl, nu, nd, k * nf, k * nl, nl, nl, lat_up.rows, k, k, k];
            let sizes: Vec<usize> = words.iter().map(|n| n * 4).collect();
            let (scr, off) = sections(p, &sizes)?;
            let at = |i: usize| scr.addr() + off[i] as u64;
            let (lg, latb, shup, shd, upact, downb, comb, normed, outb, ids, wts, inv) =
                (at(0), at(1), at(2), at(3), at(4), at(5), at(6), at(7), at(8), at(9), at(10), at(11));
            let (owned, ts) = self.tensors(p, &[&all[..]])?;
            let need_xq = [gate, lat].iter().any(|m| !m.ty.float_x() && !p.be.fast_float_gemv(m.ty));
            let shup_no_xq = up_sh.ty.float_x() || p.be.fast_float_gemv(up_sh.ty);
            let shd_no_xq = down_sh.ty.float_x() || p.be.fast_float_gemv(down_sh.ty);
            let up_no_xq = up.ty.float_x() || p.be.fast_float_gemv(up.ty);
            if need_xq && let Some(xq) = p.be.xq_buf() {
                p.be.quantize_xq(xr, 0, gate.cols, 1, xq).ok()?;
                p.be.batch(&mut || {
                    p.be.gemv_xq(&ts[0], xr, xq, lg)?;
                    p.be.gemv_xq(&ts[1], xr, xq, latb)?;
                    if shup_no_xq { p.be.gemv_relu(&ts[2], xc, shup, lim)?; }
                    Ok(())
                }).ok()?;
                if !shup_no_xq { p.be.gemv_relu(&ts[2], xc, shup, lim).ok()?; }
            } else {
                p.be.batch(&mut || {
                    p.be.gemv(&ts[0], xr, lg)?;
                    p.be.gemv(&ts[1], xr, latb)?;
                    if shup_no_xq { p.be.gemv_relu(&ts[2], xc, shup, lim)?; }
                    Ok(())
                }).ok()?;
                if !shup_no_xq { p.be.gemv_relu(&ts[2], xc, shup, lim).ok()?; }
            }
            p.be.nemo_route(lg, bias, ids, wts, inv, ng, k, weights_norm, weights_scale, 1).ok()?;
            if shd_no_xq && up_no_xq {
                p.be.batch(&mut || {
                    p.be.gemv(&ts[3], shup, shd)?;
                    p.be.moe_gemv_unique_relu_soa(up.ty, upr, nl, up_base, up_stride, ids, k, latb, nl, k, upact, lim, up_soa)?;
                    Ok(())
                }).ok()?;
            } else {
                p.be.gemv(&ts[3], shup, shd).ok()?;
                p.be.moe_gemv_unique_relu_soa(up.ty, upr, nl, up_base, up_stride, ids, k, latb, nl, k, upact, lim, up_soa).ok()?;
            }
            p.be.moe_gemv_unique_soa(down.ty, dnr, nf, down_base, down_stride, ids, k, upact, nf, 1, downb, None, 0, dn_soa).ok()?;
            let mut shd_out = shd;
            if p.be.nemo_moe_lat_fused_m1(&ts[4], downb, wts, rnorm, shd, outb, lat_up.rows, nl, k, eps).unwrap_or(false) {
                // Fused combine + rms_norm + latent_up Q8_0 SoA GEMV + shared add succeeded.
                shd_out = 0;
            } else {
                if nl <= 1024 && p.be.nemo_moe_combine_norm(downb, wts, rnorm, normed, nl, k, eps).is_ok() {
                    // Fused memset + combine + rms_norm succeeded.
                } else {
                    p.be.memset(&Buf::new(comb, 4 * nl, scr.clone())).ok()?;
                    p.be.moe_combine(comb, downb, wts, k, 0, 0, 0, 0, 0, 0, nl, 1).ok()?;
                    p.be.rms_norm(comb, nl, rnorm, normed, nl, nl, 1, eps).ok()?;
                }
                p.be.gemv(&ts[4], normed, outb).ok()?;
            }
            trip();
            drop(owned);
            Some((outb, shd_out))
        }
        /// Single-token dense FFN fully on device (`y = down(relu^2(up(x)))`), zero host readbacks.
        pub fn nemo_dense_dev(&self, up: &Mat, down: &Mat, x: u64, lim: f32) -> Option<u64> {
            let p = self.parts.first()?;
            if [*up, *down].iter().any(|m| self.part_of(m) != Some(0) || m.gpu == Some(STAGED)) { return None; }
            let (owned, ts) = self.tensors(p, &[&[*up, *down][..]])?;
            let (b, off) = sections(p, &[4 * up.rows, 4 * down.rows])?;
            let (hid, out) = (b.addr() + off[0] as u64, b.addr() + off[1] as u64);
            p.be.gemv_relu(&ts[0], x, hid, lim).ok()?;
            p.be.gemv(&ts[1], hid, out).ok()?;
            drop(owned);
            Some(out)
        }
        /// Grow the shared NemoChonk scratch once, before verify graphs capture its addresses.
        pub fn reserve_nemo_scratch(&self, words: usize) -> Option<()> {
            let p = self.parts.first()?;
            let mut sc = self.nemo_scratch.lock().unwrap();
            if sc.as_ref().is_none_or(|b| b.len() < 4 * words) {
                let b = p.be.alloc(4 * words).ok()?;
                *sc = Some(b);
            }
            Some(())
        }
        /// NemoChonk's MoE projections of a prompt chunk of `nt` tokens in one round trip: the router `gate` and the
        /// latent `lat` on the routed rows `xr`, the shared expert (`up_sh`, the clamped squared ReLU, `down_sh`) on
        /// the conditioned rows `xc`. Returns (logits, latent, shared down rows), each token-major. None unless the
        /// four matrices are in VRAM on the first GPU or the chunk does not fit the scratch.
        #[allow(clippy::too_many_arguments)]
        pub fn nemo_moe_chunk_in(&self, gate: &Mat, lat: &Mat, up_sh: &Mat, down_sh: &Mat, xr: &[f32], xc: &[f32], nt: usize, lim: f32) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)> {
            let p = self.parts.first()?;
            let all = [*gate, *lat, *up_sh, *down_sh];
            if all.iter().any(|m| self.part_of(m) != Some(0) || m.gpu == Some(STAGED)) { return None; }
            let (ne, nl, nu, nd) = (gate.rows, lat.rows, up_sh.rows, down_sh.rows);
            if nt == 0 || xr.len() != nt * gate.cols || xc.len() != nt * up_sh.cols
                || lat.cols != gate.cols || up_sh.cols != gate.cols || down_sh.cols != nu { return None; }
            // Scratch floats: xr, xc, the up rows, then the logits, latent and shared down rows (contiguous outputs).
            let sizes = [xr.len(), xc.len(), nt * nu, nt * ne, nt * nl, nt * nd];
            let total: usize = sizes.iter().sum();
            let mut sc = self.nemo_scratch.lock().unwrap();
            if sc.as_ref().is_none_or(|b| b.len() < 4 * total) { *sc = None; *sc = Some(p.be.alloc(4 * total).ok()?); }
            let base = sc.as_ref()?.addr();
            let at = |i: usize| base + 4 * sizes[..i].iter().sum::<usize>() as u64;
            let (xa, xca, act, lg, la, sh) = (at(0), at(1), at(2), at(3), at(4), at(5));
            let (owned, ts) = self.tensors(p, &[&all[..]])?;
            let prof = std::env::var_os("STRATA_NEMO_STAGE_PROF").is_some();
            let t0 = std::time::Instant::now();
            p.be.put(xr, sc.as_ref()?, 0).ok()?;
            p.be.put(xc, sc.as_ref()?, sizes[0]).ok()?;
            let t1 = std::time::Instant::now();
            if nt <= 4 {
                p.be.gemvn(&ts[0], xa, gate.cols, lg, ne, nt).ok()?;
                p.be.gemvn(&ts[1], xa, lat.cols, la, nl, nt).ok()?;
                p.be.gemvn(&ts[2], xca, up_sh.cols, act, nu, nt).ok()?;
                p.be.relu_sqr(act, nt * nu, lim).ok()?;
                p.be.gemvn(&ts[3], act, nu, sh, nd, nt).ok()?;
            } else {
                p.be.gemm_dense(&ts[0], nt, xa, gate.cols, lg, ne, 0).ok()?;
                p.be.gemm_dense(&ts[1], nt, xa, lat.cols, la, nl, 0).ok()?;
                p.be.gemm_dense(&ts[2], nt, xca, up_sh.cols, act, nu, 0).ok()?;
                p.be.relu_sqr(act, nt * nu, lim).ok()?;
                p.be.gemm_dense(&ts[3], nt, act, nu, sh, nd, 0).ok()?;
            }
            if prof { p.be.sync().ok()?; }
            let t2 = std::time::Instant::now();
            trip();
            let mut v = p.be.get(sc.as_ref()?, (lg - base) as usize / 4, nt * (ne + nl + nd)).ok()?;
            if prof {
                let t3 = std::time::Instant::now();
                eprintln!("MSTAGE nt {nt}: put {:.2} gemms {:.2} get {:.2} ms", (t1-t0).as_secs_f64()*1e3, (t2-t1).as_secs_f64()*1e3, (t3-t2).as_secs_f64()*1e3);
            }
            drop(owned);
            let shared = v.split_off(nt * (ne + nl));
            let latent = v.split_off(nt * ne);
            Some((v, latent, shared))
        }
        /// NemoChonk MoE chunk projections with the router top-k also on the device (`nemo_route`): returns
        /// (ids, weights, latent, shared_down) for all `nt` tokens, with no full logits readback.
        #[allow(clippy::too_many_arguments)]
        pub fn nemo_moe_chunk_route(&self, gate: &Mat, lat: &Mat, up_sh: &Mat, down_sh: &Mat, xr: &[f32], xc: &[f32], nt: usize, lim: f32,
                                    bias: u64, bias_host: Option<&[f32]>, k: usize, norm: bool, scale: f32) -> Option<(Vec<i32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
            let p = self.parts.first()?;
            let all = [*gate, *lat, *up_sh, *down_sh];
            if all.iter().any(|m| self.part_of(m) != Some(0) || m.gpu == Some(STAGED)) { return None; }
            let (ne, nl, nu, nd) = (gate.rows, lat.rows, up_sh.rows, down_sh.rows);
            if nt == 0 || k == 0 || k > 32 || xr.len() != nt * gate.cols || xc.len() != nt * up_sh.cols
                || lat.cols != gate.cols || up_sh.cols != gate.cols || down_sh.cols != nu
                || (bias == 0 && bias_host.is_none_or(|b| b.len() != ne)) { return None; }
            let bias_words = if bias == 0 { ne } else { 0 };
            let words = [xr.len(), xc.len(), nt * nu, nt * ne, nt * k, nt * k, nt * k, nt * nl, nt * nd, bias_words];
            let total: usize = words.iter().sum();
            let mut sc = self.nemo_scratch.lock().unwrap();
            if sc.as_ref().is_none_or(|b| b.len() < 4 * total) { *sc = None; *sc = Some(p.be.alloc(4 * total).ok()?); }
            let base = sc.as_ref()?.addr();
            let at = |i: usize| base + 4 * words[..i].iter().sum::<usize>() as u64;
            let (xa, xca, act, lg, ids, wts, inv, la, sh, bh) = (at(0), at(1), at(2), at(3), at(4), at(5), at(6), at(7), at(8), at(9));
            let (owned, ts) = self.tensors(p, &[&all[..]])?;
            p.be.put(xr, sc.as_ref()?, 0).ok()?;
            p.be.put(xc, sc.as_ref()?, words[0]).ok()?;
            if bias == 0 { p.be.put(bias_host?, sc.as_ref()?, words[..9].iter().sum()).ok()?; }
            let bias_ptr = if bias == 0 { bh } else { bias };
            if nt <= 4 {
                p.be.gemvn(&ts[0], xa, gate.cols, lg, ne, nt).ok()?;
                p.be.gemvn(&ts[1], xa, lat.cols, la, nl, nt).ok()?;
                p.be.gemvn(&ts[2], xca, up_sh.cols, act, nu, nt).ok()?;
                p.be.relu_sqr(act, nt * nu, lim).ok()?;
                p.be.gemvn(&ts[3], act, nu, sh, nd, nt).ok()?;
            } else {
                p.be.gemm_dense(&ts[0], nt, xa, gate.cols, lg, ne, 0).ok()?;
                p.be.gemm_dense(&ts[1], nt, xa, lat.cols, la, nl, 0).ok()?;
                p.be.gemm_dense(&ts[2], nt, xca, up_sh.cols, act, nu, 0).ok()?;
                p.be.relu_sqr(act, nt * nu, lim).ok()?;
                p.be.gemm_dense(&ts[3], nt, act, nu, sh, nd, 0).ok()?;
            }
            p.be.nemo_route(lg, bias_ptr, ids, wts, inv, ne, k, norm, scale, nt).ok()?;
            trip();
            let n_from_ids = 3 * nt * k + nt * nl + nt * nd;
            let v = p.be.get::<u32>(sc.as_ref()?, (ids - base) as usize / 4, n_from_ids).ok()?;
            drop(owned);
            let kk = nt * k;
            let ids_out: Vec<i32> = v[..kk].iter().map(|&x| x as i32).collect();
            let wts_out: Vec<f32> = v[kk..2 * kk].iter().map(|&x| f32::from_bits(x)).collect();
            let lat_start = 3 * kk;
            let latent: Vec<f32> = v[lat_start..lat_start + nt * nl].iter().map(|&x| f32::from_bits(x)).collect();
            let shared: Vec<f32> = v[lat_start + nt * nl..].iter().map(|&x| f32::from_bits(x)).collect();
            Some((ids_out, wts_out, latent, shared))
        }
        /// One token through a NemoChonk recurrent layer in one round trip: `nemo_gdp_dev` on the host slice `x`, read back.
        #[allow(clippy::too_many_arguments)]
        pub fn nemo_gdp_step(&self, g: &NemoGdp, ms: [&Mat; 6], o: &Mat, x: &[f32], h: usize, dk: usize, dv: usize, r: usize, eps: f32, conv_eps: f32, dmin: Option<f32>) -> Option<Vec<f32>> {
            let p = self.parts.first()?;
            let (xa, ya) = (g.work.addr(), g.work.addr() + 4 * (x.len() + 2 * h * (dk + r * (dk + dv)) + h + r * h + h * dv + h * dv) as u64);
            if (x.len() + 2 * h * (dk + r * (dk + dv)) + 2 * h * dv + h + r * h + o.rows) * 4 > g.work.len() { return None; }
            p.be.put(x, &g.work, 0).ok()?;
            self.nemo_gdp_dev(g, ms, o, xa, ya, x.len(), h, dk, dv, r, eps, conv_eps, dmin)?;
            trip();
            p.be.get(&g.work, (ya - xa) as usize / 4, o.rows).ok()
        }
        /// A NemoChonk recurrent layer, one token, queued without a readback: the six projections `ms` = q, k, v, alpha,
        /// beta, gate of the `n_in` floats at device address `x`, the conv, the delta-net core with the gate and the norm,
        /// then the output projection `o` into `y`. Scratch is the part of `g.work` after its first `n_in` floats. None
        /// unless all seven matrices are in VRAM on the first GPU.
        #[allow(clippy::too_many_arguments)]
        pub fn nemo_gdp_dev(&self, g: &NemoGdp, ms: [&Mat; 6], o: &Mat, x: u64, y: u64, n_in: usize, h: usize, dk: usize, dv: usize, r: usize, eps: f32, conv_eps: f32, dmin: Option<f32>) -> Option<()> {
            let p = self.parts.first()?;
            let all: Vec<Mat> = ms.iter().map(|m| **m).chain([*o]).collect();
            if all.iter().any(|m| self.part_of(m) != Some(0) || m.gpu == Some(STAGED)) { return None; }
            let (owned, ts) = self.tensors(p, &[&all])?;
            let ch = h * (dk + r * (dk + dv));
            // work: (x's place), qkv, conv out, alpha, beta, gate, read, (y's place).
            let offs = [n_in, n_in + ch, n_in + 2 * ch, n_in + 2 * ch + h, n_in + 2 * ch + h + r * h, n_in + 2 * ch + h + r * h + h * dv];
            let at = |i: usize| g.work.addr() + 4 * offs[i] as u64;
            if offs[5] + h * dv > g.work.len() / 4 { return None; }
            let (qkv, mixed, al, be, gt, rd) = (at(0), at(1), at(2), at(3), at(4), at(5));
            let outs = [qkv, qkv + 4 * (h * dk) as u64, qkv + 4 * (h * dk * (1 + r)) as u64, al, be, gt];
            if ms.iter().all(|m| m.cols == n_in) && ms.iter().any(|m| !m.ty.float_x() && !p.be.fast_float_gemv(m.ty)) && let Some(xq) = p.be.xq_buf() {
                p.be.quantize_xq(x, 0, n_in, 1, xq).ok()?;
                p.be.batch(&mut || {
                    for i in 0..6 { p.be.gemv_xq(&ts[i], x, xq, outs[i])?; }
                    Ok(())
                }).ok()?;
            } else {
                p.be.batch(&mut || {
                    for i in 0..6 { p.be.gemv(&ts[i], x, outs[i])?; }
                    Ok(())
                }).ok()?;
            }
            if p.be.nemo_gdp_conv(qkv, g.conv.addr(), g.conv_w.addr(), al, be, gt, g.dtb.addr(), g.a.addr(), g.norm.addr(), g.state.addr(), rd, h, dk, dv, r, ch, 1.0 / (dk as f32).sqrt(), eps, dmin).is_err() {
                p.be.conv_silu(qkv, g.conv.addr(), g.conv_w.addr(), mixed, ch, 4, 0, conv_eps).ok()?;
                p.be.nemo_gdp(mixed, al, be, gt, g.dtb.addr(), g.a.addr(), g.norm.addr(), g.state.addr(), rd, h, dk, dv, r, 1.0 / (dk as f32).sqrt(), eps, dmin).ok()?;
            }
            p.be.gemv(&ts[6], rd, y).ok()?;
            drop(owned);
            Some(())
        }
        /// Harness diagnostic only (see `route_diag_enabled`): print the selected expert set, weights and
        /// the margin between the k-th selected and best unselected router scores for every token.
        #[allow(clippy::too_many_arguments)]
        fn emit_route_diag(&self, lg: u64, bias: u64, ids: u64, wts: u64, nt: usize, k: usize, ne: usize, layer: usize, p0: usize) {
            let Some(p) = self.parts.first() else { return };
            let np = nt * k;
            let (Ok(lgv), Ok(bv), Ok(iv), Ok(wv)) = (
                p.be.get::<f32>(&Buf::new(lg, 4 * nt * ne, ()), 0, nt * ne),
                p.be.get::<f32>(&Buf::new(bias, 4 * ne, ()), 0, ne),
                p.be.get::<u32>(&Buf::new(ids, 4 * np, ()), 0, np),
                p.be.get::<u32>(&Buf::new(wts, 4 * np, ()), 0, np),
            ) else { return };
            for t in 0..nt {
                let mut ranked: Vec<(f32, usize)> = (0..ne).map(|i| {
                    let sig = 1.0f32 / (1.0f32 + (-lgv[t * ne + i]).exp());
                    (sig + bv[i], i)
                }).collect();
                ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                let kth = ranked[k - 1];
                let next = if k < ne { ranked[k] } else { (f32::NAN, usize::MAX) };
                let dev_ids: Vec<u32> = (0..k).map(|j| iv[t * k + j]).collect();
                let want_ids: Vec<u32> = ranked[..k].iter().map(|&(_, i)| i as u32).collect();
                let dwts: Vec<f32> = (0..k).map(|j| f32::from_bits(wv[t * k + j])).collect();
                let margin = kth.0 - next.0;
                let wts_bits: Vec<u32> = dwts.iter().map(|w| w.to_bits()).collect();
                eprintln!("ROUTE il={layer} p0={p0} t={t} pos={} margin={:.6e} margin_bits={} kth_score={:.6e} next_score={:.6e} kth_id={} next_id={} dev_match={} ids={:?} wts_bits={:?}",
                    p0 + t, margin, margin.to_bits(), kth.0, next.0, kth.1, next.1, dev_ids == want_ids, dev_ids, wts_bits);
            }
        }

        /// Device prefill MoE stage 1: projections from device addresses `xr`, `xc`, then `nemo_route`; returns the
        /// device slots or host ids and weights plus device addresses for the latent, shared and stage-2 buffers.
        #[allow(clippy::too_many_arguments)]
        pub fn nemo_moe_chunk_proj_route_dev(&self, gate: &Mat, lat: &Mat, up_sh: &Mat, down_sh: &Mat, xr: u64, xc: u64,
                                              nt: usize, lim: f32, bias: u64, k: usize, norm: bool, scale: f32, nf: usize,
                                              direct: Option<(&Mat, &Mat)>, layer: usize, p0: usize) -> Option<NemoJob> {
            let p = self.parts.first()?;
            let all = [*gate, *lat, *up_sh, *down_sh];
            if all.iter().any(|m| self.part_of(m) != Some(0) || m.gpu == Some(STAGED)) { return None; }
            let (ne, nl, nu, nd) = (gate.rows, lat.rows, up_sh.rows, down_sh.rows);
            if nt == 0 || k == 0 || k > 32 || bias == 0 || lat.cols != gate.cols || up_sh.cols != gate.cols || down_sh.cols != nu { return None; }
            let np = nt * k;
            // GPU expert scheduler: bucket counts, 6 indirect commands (up/down), then 8-word descriptors.
            let sched_words = 24 + (np + np / 2 + np / 3) * 8;
            // Keep the expert activations 16-byte aligned even for odd
            // verification widths (10 slots/token). Pad after the inverse
            // map so the host fallback can still read ids and weights together.
            // Restrict to explicit direct verification experiments while
            // comparing the fast path against the previous host fallback.
            let inv_words = if np % 4 != 0 && direct.is_some()
                && std::env::var_os("STRATA_NEMO_NO_ALIGN_EXPERTS").is_none() {
                (3 * np).next_multiple_of(4) - 2 * np
            } else { np };
            let words = [nt * ne, nt * nl, nt * nu, nt * nd, np, np, inv_words, nt * nl, np * nf, np * nl, sched_words];
            let total: usize = words.iter().sum();
            let mut sc = self.nemo_scratch.lock().unwrap();
            if sc.as_ref().is_none_or(|b| b.len() < 4 * total) { *sc = None; *sc = Some(p.be.alloc(4 * total).ok()?); }
            let base = sc.as_ref()?.addr();
            let mut at = [0u64; 11];
            let mut off = 0u64;
            for (i, w) in words.iter().enumerate() { at[i] = base + 4 * off; off += *w as u64; }
            let [lg, latent, upact, shared, ids, wts, inv, combined, act_exp, down_exp, sched] = at;
            let defer_mode: u8 = if direct.is_some() && self.parts.len() == 1 && !route_diag_enabled()
                && nt <= 4 && p.be.supports_soa()
                && std::env::var_os("STRATA_NEMO_NO_DEFER_SHDOWN").is_none()
            {
                if std::env::var_os("STRATA_NEMO_DEFER_SHUP").is_some() { 2 } else { 1 }
            } else { 0 };
            let (owned, ts) = self.tensors(p, &[&all[..]])?;
            let mut up_fused = false;
            p.be.batch(&mut || {
                p.be.gemm_dense(&ts[0], nt, xr, gate.cols, lg, ne, 0)?;
                p.be.gemm_dense(&ts[1], nt, xr, lat.cols, latent, nl, 0)?;
                if defer_mode < 2 {
                    up_fused = p.be.gemvn_relu_sqr(&ts[2], xc, up_sh.cols, upact, nu, nt, lim).unwrap_or(false);
                    if !up_fused { p.be.gemm_dense(&ts[2], nt, xc, up_sh.cols, upact, nu, 0)?; }
                }
                Ok(())
            }).ok()?;
            // The shared down GEMM reads `upact`; relu_sqr must stay outside the batch so its
            // pipeline barrier orders that write before this read (batching them raced).
            if defer_mode < 2 && !up_fused { p.be.relu_sqr(upact, nt * nu, lim).ok()?; }
            if defer_mode == 0 {
                p.be.batch(&mut || {
                    p.be.nemo_route(lg, bias, ids, wts, inv, ne, k, norm, scale, nt)?;
                    p.be.gemm_dense(&ts[3], nt, upact, nu, shared, nd, 0)?;
                    Ok(())
                }).ok()?;
            } else {
                p.be.nemo_route(lg, bias, ids, wts, inv, ne, k, norm, scale, nt).ok()?;
            }
            if route_diag_enabled() {
                self.emit_route_diag(lg, bias, ids, wts, nt, k, ne, layer, p0);
            }
            // Small batches can consume the router's token-major slots directly.
            // Only bulk-resident experts have a common base and stride.
            if let Some((up, down)) = direct
                && self.parts.len() == 1 && p.be.supports_soa()
                && matches!(up.ty, GgmlType::MXFP4 | GgmlType::IQ3S | GgmlType::IQ3XXS)
                && matches!(down.ty, GgmlType::MXFP4 | GgmlType::IQ3S | GgmlType::IQ3XXS)
                && [up, down].iter().all(|m| m.scale == 1.0 && p.be.fast_float_gemv(m.ty)
                    && self.nemo_bulk.contains_key(&(m.data.as_ptr() as usize)))
                && up.cols == nl && down.cols == nf && up.rows == ne * nf && down.rows == ne * nl {
                let sh_down = (defer_mode >= 1).then_some((upact, nu, nd));
                let sh_up = (defer_mode >= 2).then_some((xc, up_sh.cols, nu));
                return Some((NemoRoutes::Device { ids, wts, inv, sched, sh_down, sh_up }, latent, shared, [combined, act_exp, down_exp]));
            }
            if defer_mode > 0 {
                if defer_mode >= 2 {
                    let uf = p.be.gemvn_relu_sqr(&ts[2], xc, up_sh.cols, upact, nu, nt, lim).unwrap_or(false);
                    if !uf { p.be.gemm_dense(&ts[2], nt, xc, up_sh.cols, upact, nu, 0).ok()?; p.be.relu_sqr(upact, nt * nu, lim).ok()?; }
                }
                p.be.gemm_dense(&ts[3], nt, upact, nu, shared, nd, 0).ok()?;
            }
            let v = p.be.get::<u32>(sc.as_ref()?, (ids - base) as usize / 4, 2 * np).ok()?;
            drop(owned);
            let ids_out: Vec<i32> = v[..np].iter().map(|&x| x as i32).collect();
            let wts_out: Vec<f32> = v[np..].iter().map(|&x| f32::from_bits(x)).collect();
            drop(sc);
            Some((NemoRoutes::Host(ids_out, wts_out), latent, shared, [combined, act_exp, down_exp]))
        }

        #[allow(clippy::too_many_arguments)]
        pub fn nemo_direct_experts(&self, up: &Mat, down: &Mat, lat_up: &Mat,
            sh_mats: (Option<&Mat>, Option<&Mat>),
            sh_addrs: (Option<(u64, usize, usize)>, Option<(u64, usize, usize)>),
            nt: usize, k: usize,
            ids: u64, wts: u64, inv: u64, sched: u64, latent: u64, shared: u64, bufs: [u64; 3], rnorm: u64,
            out: u64, lim: f32, eps: f32) -> Option<()> {
            let p = self.parts.first()?;
            let (_, uw, us, uso, _) = self.nemo_bulk.get(&(up.data.as_ptr() as usize))?;
            let (_, dw, ds, dso, _) = self.nemo_bulk.get(&(down.data.as_ptr() as usize))?;
            let [combined, act, proj] = bufs;
            let (nl, nf, np) = (up.cols, down.cols, nt * k);
            let mut scheduled = false;
            // First build covers the four-position verifier; scheduled GEMVs read SoA MXFP4 and either IQ3 layout.
            let sched_ty = |ty: GgmlType, soa: bool| matches!(ty, GgmlType::IQ3S | GgmlType::IQ3XXS) || (ty == GgmlType::MXFP4 && soa);
            let want_sched = (nt == 4 && std::env::var_os("STRATA_NEMO_SCHED_VERIFY").is_some())
                || (nt == 2 && std::env::var_os("STRATA_NEMO_SCHED2").is_some());
            let iq3_only = std::env::var_os("STRATA_NEMO_SCHED_IQ3").is_some()
                && !matches!(down.ty, GgmlType::IQ3S | GgmlType::IQ3XXS);
            if sched != 0 && want_sched && !iq3_only && sched_ty(up.ty, *uso) && sched_ty(down.ty, *dso)
            {
                let ne = up.rows / nf;
                scheduled = p.be.nemo_sched_experts(up.ty, nf, nl, *uw, *us, *uso, down.ty, nl, nf, *dw, *ds, *dso,
                    ids, sched, np, k, ne, latent, act, proj, lim).is_ok();
            }
            let stages = crate::backend::profile_stages();
            if stages { p.be.profile_mark(if scheduled { "route_scheduled" } else { "route_shared" }).ok()?; }
            let (sh_up_mat, sh_dn_mat) = sh_mats;
            let (sh_dn_in, sh_up_in) = sh_addrs;
            if let (Some(um), Some((xc, uc, ur))) = (sh_up_mat, sh_up_in)
                && let Some((upact, _, _)) = sh_dn_in
            {
                let (_o_u, tu) = self.tensors(p, &[&[*um][..]])?;
                let mut uf = false;
                if !scheduled {
                    p.be.batch(&mut || {
                        uf = p.be.gemvn_relu_sqr(&tu[0], xc, uc, upact, ur, nt, lim).unwrap_or(false);
                        if !uf { p.be.gemm_dense(&tu[0], nt, xc, uc, upact, ur, 0)?; }
                        p.be.moe_gemv_unique_relu_soa(up.ty, nf, nl, *uw, *us, ids, np, latent, nl, k, act, lim, *uso)?;
                        Ok(())
                    }).ok()?;
                    if !uf { p.be.relu_sqr(upact, nt * ur, lim).ok()?; }
                } else {
                    uf = p.be.gemvn_relu_sqr(&tu[0], xc, uc, upact, ur, nt, lim).unwrap_or(false);
                    if !uf { p.be.gemm_dense(&tu[0], nt, xc, uc, upact, ur, 0).ok()?; p.be.relu_sqr(upact, nt * ur, lim).ok()?; }
                }
                if stages { p.be.profile_mark("expert_up").ok()?; }
                let (_o_d, td) = self.tensors(p, &[&[*sh_dn_mat.unwrap()][..]])?;
                let (_, nu, nd) = sh_dn_in.unwrap();
                if !scheduled {
                    p.be.batch(&mut || {
                        p.be.gemm_dense(&td[0], nt, upact, nu, shared, nd, 0)?;
                        p.be.moe_gemv_unique_soa(down.ty, nl, nf, *dw, *ds, ids, np, act, nf, 1, proj, None, 0, *dso)?;
                        Ok(())
                    }).ok()?;
                } else {
                    p.be.gemm_dense(&td[0], nt, upact, nu, shared, nd, 0).ok()?;
                }
            } else {
                if !scheduled {
                    // Each token shares one latent across k slots. Down reads one activation per slot.
                    let pair = nt == 2 && k == 10 && std::env::var("STRATA_NEMO_PAIR10").as_deref() == Ok("1");
                    if let (Some(dm), Some((upact, nu, nd))) = (sh_dn_mat, sh_dn_in) {
                        let (_o_d, td) = self.tensors(p, &[&[*dm][..]])?;
                        p.be.batch(&mut || {
                            p.be.gemm_dense(&td[0], nt, upact, nu, shared, nd, 0)?;
                            if !(pair && *uso && up.ty == GgmlType::MXFP4
                                && p.be.nemo_pair10(nf, nl, *uw, *us, ids, latent, k, act, lim)?) {
                                p.be.moe_gemv_unique_relu_soa(up.ty, nf, nl, *uw, *us, ids, np, latent, nl, k, act, lim, *uso)?;
                            }
                            Ok(())
                        }).ok()?;
                    } else if !(pair && *uso && up.ty == GgmlType::MXFP4
                        && p.be.nemo_pair10(nf, nl, *uw, *us, ids, latent, k, act, lim).ok()?) {
                        p.be.moe_gemv_unique_relu_soa(up.ty, nf, nl, *uw, *us, ids, np, latent, nl, k, act, lim, *uso).ok()?;
                    }
                    if stages { p.be.profile_mark("expert_up").ok()?; }
                    if !(pair && *dso && down.ty == GgmlType::MXFP4
                        && p.be.nemo_pair10(nl, nf, *dw, *ds, ids, act, 1, proj, 0.0).ok()?) {
                        p.be.moe_gemv_unique_soa(down.ty, nl, nf, *dw, *ds, ids, np, act, nf, 1, proj, None, 0, *dso).ok()?;
                    }
                } else if let (Some(dm), Some((upact, nu, nd))) = (sh_dn_mat, sh_dn_in) {
                    let (_o_d, td) = self.tensors(p, &[&[*dm][..]])?;
                    p.be.gemm_dense(&td[0], nt, upact, nu, shared, nd, 0).ok()?;
                }
            }
            if stages && !scheduled {
                p.be.profile_mark(match down.ty {
                    GgmlType::IQ3S => "down_iq3s",
                    GgmlType::IQ3XXS => "down_iq3xxs",
                    _ => "down_mxfp4",
                }).ok()?;
            }
            let (_owned, ts) = self.tensors(p, &[&[*lat_up][..]])?;
            let fuse_on = nl <= 1024 && REPLAY_FUSE.get().unwrap_or_else(|| std::env::var("STRATA_NEMO_FUSE_VERIFY").as_deref() == Ok("1"));
            if fuse_on && nt == 2 && std::env::var_os("STRATA_NEMO_NO_MOE_LAT_FUSE").is_none()
                && p.be.nemo_moe_lat_fused(&ts[0], proj, wts, rnorm, shared, out, lat_up.rows, nl, k, eps).unwrap_or(false)
            {
                return Some(());
            }
            if fuse_on {
                p.be.nemo_moe_combine_norm_batch(proj, wts, rnorm, latent, nl, k, eps, nt).ok()?;
            } else {
                p.be.memset(&Buf::new(combined, 4 * nt * nl, p.x.clone())).ok()?;
                p.be.moe_combine_seq(combined, proj, wts, inv, k, 0, 0, nl, nt).ok()?;
                p.be.rms_norm(combined, nl, rnorm, latent, nl, nl, nt, eps).ok()?;
            }
            let fused_add = p.be.gemvn_add(&ts[0], latent, nl, out, lat_up.rows, shared, nt).unwrap_or(false);
            if !fused_add {
                p.be.gemm_dense(&ts[0], nt, latent, nl, out, lat_up.rows, 0).ok()?;
                p.be.add(out, shared, nt * lat_up.rows).ok()?;
            }
            Some(())
        }
        /// Device prefill MoE stage 2: grouped expert GEMMs on the device latent `x`, combine into `combined`, then
        /// RMSNorm, `lat_up` and the shared-expert add into `out`. `pairs[i]` are the token uses of `ups[i]`.
        /// Missing expert matrices may be marked `STAGED`: they are uploaded into one bounded, reusable GPU buffer
        /// in expert batches while every projection, route, combine and finish stays on the device. None when a
        /// batch cannot fit or the matrices have inconsistent layouts (the caller falls back).
        #[allow(clippy::too_many_arguments)]
        pub fn nemo_moe_chunk_experts_dev(&self, ups: &[Mat], downs: &[Mat], pairs: &[Vec<(usize, usize, f32)>], layer: usize, x: u64, nt: usize, k: usize,
            lim: f32, combined_addr: u64, act_exp: u64, down_exp: u64, lat_up: &Mat, rnorm: u64, shared: u64, out: u64, eps: f32,
            overrides: &[Option<&[u8]>]) -> Option<()> {
            use crate::backend::GEMM_BM;
            let p = self.parts.first()?;
            let d = self.part_of(ups.first()?)?;
            if ups.len() != downs.len() || ups.iter().chain(downs).any(|m| self.part_of(m) != Some(d) || m.scale != 1.0
                || m.gpu.is_none()) { return None; }
            let (n, np) = (ups.len(), pairs.iter().map(|v| v.len()).sum::<usize>());
            let (nf, nl) = (downs[0].cols, downs[0].rows);
            if nt == 0 || n == 0 || np == 0 || ups.iter().zip(downs).any(|(u, dn)| u.cols != nl || u.rows != nf || dn.rows != nl || dn.cols != nf) { return None; }
            let sides = [ups, downs];
            // Adaptive expert tile buckets on Apple coop8:
            //   MXFP4: u=1 -> TILES1, u=2 -> TILES2, u=3..8 -> XM8, <=16 -> XM16, <=32 -> XM32, >32 -> XM64
            //   IQ3_S/IQ3_XXS: <=4 -> u4 float-x GEMM, <=8 -> XM8, <=16 -> XM16, <=32 -> XM32, >32 -> XM64
            let adaptive = p.be.small_tile_bm(nt).is_some() && std::env::var_os("STRATA_NEMO_NOADAPT").is_none();
            let bms: &[usize] = if adaptive { &[1, 2, 4, 8, 16, 32, 64] } else { &[p.be.small_tile_bm(nt).unwrap_or(GEMM_BM)] };
            let flag_of = |bm: usize| match bm {
                1 => crate::backend::TILES1, 2 => crate::backend::TILES2, 4 => crate::backend::TILES4,
                8 => crate::backend::TILES8, 16 => crate::backend::TILES16, 32 => crate::backend::TILES32,
                64 => crate::backend::TILES64, _ => 0,
            };
            let mat_fmt = |m: &Mat| m.gpu.filter(|&t| t != STAGED)
                .and_then(|t| p.ts.get((t & ((1 << SHIFT) - 1)) as usize))
                .map_or(0usize, |gt| if gt.e2 { 2 } else if gt.soa { 1 } else { 0 });
            let staged = |m: &Mat| m.gpu == Some(STAGED);
            let bucket_of = |ty: GgmlType, len: usize, soa: bool| if adaptive {
                if len == 1 && (ty == GgmlType::MXFP4 || matches!(ty, GgmlType::IQ3S | GgmlType::IQ3XXS)) { 0 }
                else if len == 2 && (ty == GgmlType::MXFP4 || matches!(ty, GgmlType::IQ3S | GgmlType::IQ3XXS)) { 1 }
                else if len <= 4 && (matches!(ty, GgmlType::IQ3S | GgmlType::IQ3XXS) || (ty == GgmlType::MXFP4 && soa)) { 2 }
                else if len <= 8 { 3 }
                else if len <= 16 { 4 }
                else if len <= 32 || !matches!(ty, GgmlType::MXFP4 | GgmlType::IQ3S | GgmlType::IQ3XXS) { 5 }
                else { 6 }
            } else { 0 };
            let mut shape = [(GgmlType::F32, 0, 0); 2];
            let mut pair_start = vec![0usize; n + 1];
            for (side, mats) in sides.iter().enumerate() {
                for (i, (m, ps)) in mats.iter().zip(pairs).enumerate() {
                    if i > 0 && shape[side] != (m.ty, m.rows, m.cols) { return None; }
                    shape[side] = (m.ty, m.rows, m.cols);
                    if side == 0 { pair_start[i + 1] = pair_start[i] + ps.len(); }
                }
            }
            // Global pair layout: xrow[i] is the token of global pair slot i, and inv[t*k+j] its slot.
            let mut xrow: Vec<i32> = Vec::with_capacity(np);
            let (mut wts, mut inv) = (vec![0f32; nt * k], vec![0i32; nt * k]);
            for ps in pairs {
                for &(t, j, w) in ps {
                    let slot = xrow.len();
                    (wts[t * k + j], inv[t * k + j]) = (w, slot as i32);
                    xrow.push(t as i32);
                }
            }
            // Bounded reusable staging buffer: only missing matrices are copied, in expert batches.
            let cap: usize = std::env::var("STRATA_NEMO_STAGE_MB").ok().and_then(|v| v.parse::<usize>().ok())
                .map_or(192 << 20, |mb| mb.saturating_mul(1 << 20));
            let need = |m: &Mat| if staged(m) { m.data.len().next_multiple_of(64) } else { 0 };
            let mut needs = vec![0usize; n];
            for i in 0..n { needs[i] = need(&ups[i]) + need(&downs[i]); }
            let mut batches: Vec<(usize, usize)> = Vec::new();
            let (mut i0, mut max_batch) = (0usize, 0usize);
            while i0 < n {
                let (start, mut bytes) = (i0, 0usize);
                while i0 < n {
                    if needs[i0] > cap { return None; }
                    if i0 > start && bytes + needs[i0] > cap { break; }
                    bytes += needs[i0];
                    i0 += 1;
                }
                max_batch = max_batch.max(bytes);
                batches.push((start, i0));
            }
            // p.y layout: [tile descriptors | xrow | wts | inv]. Worst case one tile per pair and side.
            let tile_words = 8 * np;
            let total_words = tile_words + np + 2 * nt * k;
            if total_words > p.y.len() / 4 { return None; }
            let xrow_a = p.y.addr() + 4 * tile_words as u64;
            let wts_a = xrow_a + 4 * np as u64;
            let inv_a = wts_a + 4 * (nt * k) as u64;
            let mut meta = Vec::with_capacity(4 * (np + 2 * nt * k));
            meta.extend_from_slice(bytes_of(&xrow));
            meta.extend_from_slice(bytes_of(&wts));
            meta.extend_from_slice(bytes_of(&inv));
            p.be.htod(&meta, &p.y, 4 * tile_words).ok()?;
            p.be.memset(&Buf::new(combined_addr, 4 * nt * nl, p.x.clone())).ok()?;
            let [(ut, ur, uc), (dt, dr, dc)] = shape;
            let resident_ptr = |m: &Mat| m.gpu.filter(|&t| t != STAGED).and_then(|t| p.resident_ptr(t)).unwrap_or(0);
            let mut up_ptr: Vec<u64> = (0..n).map(|i| resident_ptr(&ups[i])).collect();
            let mut dn_ptr: Vec<u64> = (0..n).map(|i| resident_ptr(&downs[i])).collect();
            let mut dev_slots = p.slots.lock().unwrap();
            let mut host_stage = p.host_stage.lock().unwrap();
            let slot_cap = max_batch.next_multiple_of(256) + 4 * tile_words;
            let grow = host_stage.as_ref().is_none_or(|h| h.slots.iter().any(|s| s.cap < slot_cap));
            // Existing slots are already charged. Only probe RAM and acquire a waiter on growth.
            let want_host = max_batch > 0 && std::env::var("STRATA_NEMO_HOST_STAGE").as_deref() != Ok("0") && (!grow || p.be.signal_waiter().is_some());
            let host_mem_ok = !want_host || !grow || if cfg!(target_os = "linux") {
                mem_available_opt().is_some_and(|m| m >= slot_cap.saturating_mul(2).saturating_add(4usize << 30))
            } else {
                mem_available() >= slot_cap.saturating_mul(2).saturating_add(4usize << 30)
            };
            let mut host_mode = want_host && host_mem_ok;
            if host_mode {
                if grow {
                    if let Some(st) = host_stage.as_mut() {
                        st.drain_reads()?;
                    }
                    *host_stage = None;
                    let waiter = p.be.signal_waiter().unwrap();
                    let mk = || -> Option<HostSlot> {
                        let (buf, ptr) = p.be.alloc_mapped(slot_cap)?;
                        Some(HostSlot { buf, ptr: ptr as usize, cap: slot_cap, signal: None })
                    };
                    if let (Some(a), Some(b)) = (mk(), mk()) {
                        *host_stage = Some(HostStage { slots: [a, b], waiter, next: 0, cache: None, pending: None });
                    } else {
                        *host_stage = None;
                        host_mode = false;
                    }
                }
            }
            if !host_mode && dev_slots.len() < max_batch { *dev_slots = p.be.alloc(max_batch.next_multiple_of(256)).ok()?; }
            // Short verification batches reuse expert matrices across consecutive tokens (one
            // token is shared between adjacent verify pairs). Aligned cells sized to the largest staged matrix in both host
            // staging slots act as a layer-partitioned fair-share LRU cache; misses still fill in
            // parallel.
            let (mut staged_count, mut largest) = (0usize, 0usize);
            for i in 0..n {
                for m in [&ups[i], &downs[i]] {
                    if staged(m) { staged_count += 1; largest = largest.max(m.data.len()); }
                }
            }
            let previous = host_stage.as_ref().and_then(|h| h.cache.as_ref()).map_or(0, |c| c.stride);
            let stride = host_stride(previous, largest);
            let total_cells: usize = host_stage.as_ref().map_or(0, |h| h.slots.iter().map(|s| s.cap / stride).sum());
            let cache_mode = host_mode && nt <= 4 && batches.len() == 1 && largest <= HOST_CELL && staged_count <= total_cells && total_cells > 0
                && std::env::var("STRATA_NEMO_STAGE_CACHE").as_deref() != Ok("0");
            crate::detail!("nemochonk stage2: nt={nt} host={} cache={} staged={staged_count}", u8::from(host_mode), u8::from(cache_mode));
            if cache_mode && previous != stride {
                let st = host_stage.as_mut().unwrap();
                st.drain_reads()?;
                let cells = [vec![HostCell::default(); st.slots[0].cap / stride],
                             vec![HostCell::default(); st.slots[1].cap / stride]];
                st.cache = Some(HostCache { stride, cells, map: std::collections::HashMap::new(), stamp: 0 });
            } else if !cache_mode && staged_count > 0 && let Some(st) = host_stage.as_mut() {
                // Calls with no staged matrices (resident or zero-copy mapped layers) do not use the
                // host staging slots, so keep the persistent cache for the remaining spilled layers.
                if st.cache.is_some() {
                    st.drain_reads()?;
                    st.cache = None;
                }
            }
            let mut groups: Vec<Vec<u64>> = vec![Vec::new(); 2 * 3 * 7];
            let prof = std::env::var_os("STRATA_NEMO_STAGE_PROF").is_some();
            let (t_start, mut t_upload, mut t_up, mut t_dn, mut t_sync) = (std::time::Instant::now(), 0u128, 0u128, 0u128, 0u128);
            let (mut staged_mats, mut staged_bytes) = (0usize, 0usize);
            let (mut cache_hits, mut cache_misses) = (0usize, 0usize);
            for (bi, &(s, e)) in batches.iter().enumerate() {
                // Upload this batch's missing matrices into the reusable buffer (host-mapped double buffer when enabled).
                let tu = std::time::Instant::now();
                let mut host_slot = None;
                let mut tile_dev = p.y.addr();
                if cache_mode {
                    let st = host_stage.as_mut().unwrap();
                    let cache = st.cache.as_mut().unwrap();
                    cache.stamp += 1;
                    let cur = cache.stamp;
                    let mut misses: Vec<(usize, usize, &[u8])> = Vec::new(); // (slot, cell, src)
                    // Mark all hits first so they cannot become eviction victims this call.
                    let mut miss_idx = Vec::new();
                    for (side, i, m) in (s..e).flat_map(|i| [(0usize, i, &ups[i]), (1usize, i, &downs[i])]) {
                        if !staged(m) { continue; }
                        staged_mats += 1;
                        let key = m.data.as_ptr() as usize;
                        if let Some(&(si, ci)) = cache.map.get(&key) {
                            let cell = &mut cache.cells[si][ci];
                            if cell.key == key && cell.len == m.data.len() {
                                cell.stamp = cur;
                                let ptr = st.slots[si].buf.addr() + (ci * stride) as u64;
                                if side == 0 { up_ptr[i] = ptr; } else { dn_ptr[i] = ptr; }
                                cache_hits += 1;
                                continue;
                            }
                        }
                        miss_idx.push((side, i, m));
                    }
                    // Evict the coldest cells if no free cell remains, then wait for prior GPU reads.
                    // Fair-share per layer keeps earlier layers' cells from thrashing each other.
                    let mut evict_wait = false;
                    for (side, i, m) in miss_idx {
                        let key = m.data.as_ptr() as usize;
                        let len = m.data.len();
                        if len > stride { return None; }
                        // A full map rules out any free cells. During initial fill search
                        // both slots, keeping the cell table authoritative for duplicate keys.
                        let free = if cache.map.len() < total_cells {
                            cache.cells.iter().enumerate().find_map(|(si, slot)| {
                                slot.iter().position(|c| c.key == 0).map(|ci| (si, ci))
                            })
                        } else { None };
                        let loc = if let Some(loc) = free {
                            loc
                        } else {
                            let (si, ci) = cache.victim(cur, layer)?;
                            let old = cache.cells[si][ci].key;
                            if old != 0 { cache.map.remove(&old); }
                            evict_wait = true;
                            (si, ci)
                        };
                        let cell = &mut cache.cells[loc.0][loc.1];
                        *cell = HostCell { key, len, stamp: cur, layer };
                        cache.map.insert(key, loc);
                        let ptr = st.slots[loc.0].buf.addr() + (loc.1 * stride) as u64;
                        if side == 0 { up_ptr[i] = ptr; } else { dn_ptr[i] = ptr; }
                        let src = overrides.get(side * n + i).and_then(|o| *o).filter(|b| b.len() == m.data.len()).unwrap_or(m.data);
                        misses.push((loc.0, loc.1, src));
                        cache_misses += 1;
                        // Physical upload traffic only; cache hits transfer nothing.
                        staged_bytes += len;
                    }
                    if evict_wait {
                        if let Some(sig) = st.pending.take() { (st.waiter)(sig).ok()?; }
                    }
                    let bases = [st.slots[0].ptr, st.slots[1].ptr];
                    misses.par_iter().for_each(|&(si, ci, src)| unsafe {
                        let base = bases[si] + ci * stride;
                        std::ptr::copy_nonoverlapping(src.as_ptr(), base as *mut u8, src.len())
                    });
                    host_slot = None;
                    tile_dev = p.y.addr();
                } else if host_mode {
                    let st = host_stage.as_mut().unwrap();
                    let idx = st.next;
                    st.next = (idx + 1) % 2;
                    if let Some(sig) = st.slots[idx].signal.take() { (st.waiter)(sig).ok()?; }
                    let slot = &mut st.slots[idx];
                    let base = slot.ptr;
                    let mut off = 0usize;
                    let mut copies: Vec<(&[u8], usize)> = Vec::new();
                    for i in s..e {
                        for (side, m) in [(0usize, &ups[i]), (1usize, &downs[i])] {
                            if !staged(m) { continue; }
                            staged_mats += 1; staged_bytes += m.data.len();
                            let ptr = slot.buf.addr() + off as u64;
                            if side == 0 { up_ptr[i] = ptr; } else { dn_ptr[i] = ptr; }
                            let src = overrides.get(side * n + i).and_then(|o| *o).filter(|b| b.len() == m.data.len()).unwrap_or(m.data);
                            copies.push((src, off));
                            off += m.data.len().next_multiple_of(64);
                        }
                    }
                    copies.par_iter().for_each(|(src, off)| unsafe {
                        std::ptr::copy_nonoverlapping(src.as_ptr(), (base + off) as *mut u8, src.len())
                    });
                    host_slot = Some(idx);
                    tile_dev = slot.buf.addr() + max_batch as u64;
                } else {
                    let mut off = 0usize;
                    for i in s..e {
                        for (side, m) in [(0usize, &ups[i]), (1usize, &downs[i])] {
                            if !staged(m) { continue; }
                            staged_mats += 1; staged_bytes += m.data.len();
                            let src = overrides.get(side * n + i).and_then(|o| *o).filter(|b| b.len() == m.data.len()).unwrap_or(m.data);
                            p.be.htod(src, &dev_slots, off).ok()?;
                            let ptr = dev_slots.addr() + off as u64;
                            if side == 0 { up_ptr[i] = ptr; } else { dn_ptr[i] = ptr; }
                            off += m.data.len().next_multiple_of(64);
                        }
                    }
                }
                for g in &mut groups { g.clear(); }
                for i in s..e {
                    let ps = &pairs[i];
                    let m0 = pair_start[i];
                    for side in 0..2 {
                        let m = if side == 0 { &ups[i] } else { &downs[i] };
                        let fmt = mat_fmt(m);
                        let soa = fmt != 0;
                        let b = bucket_of(m.ty, ps.len(), soa);
                        let bm = bms[b];
                        let ptr = if side == 0 { up_ptr[i] } else { dn_ptr[i] };
                        if ptr == 0 { return None; }
                        let g = &mut groups[(side * 3 + fmt) * 7 + b];
                        for at in (0..ps.len()).step_by(bm) {
                            g.push(ptr);
                            g.push((m0 + at) as u64 | (bm.min(ps.len() - at) as u64) << 32);
                        }
                    }
                }
                let mut tiles: Vec<u64> = Vec::new();
                let mut ranges = [[[(0usize, 0usize); 7]; 3]; 2];
                for side in 0..2 {
                    for fmt in 0..3 {
                        for b in 0..bms.len() {
                            let g = &groups[(side * 3 + fmt) * 7 + b];
                            let toff = tiles.len();
                            tiles.extend_from_slice(g);
                            ranges[side][fmt][b] = (toff, g.len() / 2);
                        }
                    }
                }
                if tiles.len() > tile_words / 2 { return None; }
                let tile_addr = if cache_mode {
                    if !tiles.is_empty() { p.be.htod(bytes_of(&tiles), &p.y, 0).ok()?; }
                    p.y.addr()
                } else if let Some(idx) = host_slot {
                    let slot = &host_stage.as_ref().unwrap().slots[idx];
                    let tbytes = tiles.len() * 8;
                    if max_batch + tbytes > slot.cap { return None; }
                    unsafe { std::ptr::copy_nonoverlapping(bytes_of(&tiles).as_ptr(), (slot.ptr as *mut u8).add(max_batch), tbytes) };
                    tile_dev
                } else {
                    if !tiles.is_empty() { p.be.htod(bytes_of(&tiles), &p.y, 0).ok()?; }
                    p.y.addr()
                };
                t_upload += tu.elapsed().as_nanos();
                let tu2 = std::time::Instant::now();
                p.be.batch(&mut || {
                    for (b, &bm) in bms.iter().enumerate() {
                        for fmt in 0..3 {
                            let (toff, n_t) = ranges[0][fmt][b];
                            if n_t == 0 { continue; }
                            let sf = match fmt { 2 => crate::backend::SOA_W | crate::backend::MXFP4_E2_W, 1 => crate::backend::SOA_W, _ => 0 };
                            p.be.gemm(ut, ur, uc, tile_addr + 8 * toff as u64, n_t, x, uc, nt, xrow_a, act_exp, nf, flag_of(bm) | sf)?;
                        }
                    }
                    Ok(())
                }).ok()?;
                let (ps0, ps1) = (pair_start[s], pair_start[e]);
                p.be.relu_sqr(act_exp + 4 * (ps0 * nf) as u64, (ps1 - ps0) * nf, lim).ok()?;
                t_up += tu2.elapsed().as_nanos();
                let td = std::time::Instant::now();
                p.be.batch(&mut || {
                    for (b, &bm) in bms.iter().enumerate() {
                        for fmt in 0..3 {
                            let (toff, n_t) = ranges[1][fmt][b];
                            if n_t == 0 { continue; }
                            let sf = match fmt { 2 => crate::backend::SOA_W | crate::backend::MXFP4_E2_W, 1 => crate::backend::SOA_W, _ => 0 };
                            p.be.gemm(dt, dr, dc, tile_addr + 8 * toff as u64, n_t, act_exp, nf, np, 0, down_exp, nl, flag_of(bm) | sf)?;
                        }
                    }
                    Ok(())
                }).ok()?;
                t_dn += td.elapsed().as_nanos();
                if cache_mode {
                    let st = host_stage.as_mut().unwrap();
                    if let Some(sig) = p.be.kick_signal().ok().flatten() {
                        st.pending = Some(sig);
                    } else {
                        p.be.sync().ok()?;
                    }
                } else if let Some(idx) = host_slot {
                    let st = host_stage.as_mut().unwrap();
                    if let Some(sig) = p.be.kick_signal().ok().flatten() {
                        st.slots[idx].signal = Some(sig);
                    } else {
                        p.be.sync().ok()?;
                    }
                } else if bi + 1 < batches.len() {
                    let ts = std::time::Instant::now(); p.be.sync().ok()?; t_sync += ts.elapsed().as_nanos();
                }
            }
            drop(dev_slots);
            let t_fin = std::time::Instant::now();
            p.be.moe_combine_seq(combined_addr, down_exp, wts_a, inv_a, k, 0, 0, nl, nt).ok()?;
            // The latent buffer is free now; reuse it for the normalized latent.
            p.be.rms_norm(combined_addr, nl, rnorm, x, nl, nl, nt, eps).ok()?;
            let (owned, ts) = self.tensors(p, &[&[ *lat_up ][..]])?;
            p.be.gemm_dense(&ts[0], nt, x, lat_up.cols, out, lat_up.rows, 0).ok()?;
            p.be.add(out, shared, nt * lat_up.rows).ok()?;
            drop(owned);
            if prof {
                eprintln!("STAGE_PROF nt={nt} experts={n} staged_mats={staged_mats} staged_MiB={:.1} batches={} cache={} hits={} misses={} upload={:.2} up={:.2} down={:.2} sync={:.2} finish={:.2} total={:.2} ms",
                    staged_bytes as f64 / 1048576.0, batches.len(), if cache_mode { 1 } else { 0 }, cache_hits, cache_misses,
                    t_upload as f64 / 1e6, t_up as f64 / 1e6, t_dn as f64 / 1e6, t_sync as f64 / 1e6,
                    t_fin.elapsed().as_nanos() as f64 / 1e6, t_start.elapsed().as_nanos() as f64 / 1e6);
            }
            Some(())
        }
        /// Dense FFN for a chunk with device input/output addresses: `y = down(relu^2(up(x)))`, no host copies.
        pub fn nemo_dense_chunk_dev(&self, up: &Mat, down: &Mat, x: u64, y: u64, nt: usize, lim: f32) -> Option<()> {
            let p = self.parts.first()?;
            if nt == 0 || up.cols != down.rows || [*up, *down].iter().any(|m| self.part_of(m) != Some(0) || m.gpu == Some(STAGED)) { return None; }
            let (owned, ts) = self.tensors(p, &[&[ *up, *down ][..]])?;
            let (b, off) = sections(p, &[4 * nt * up.rows])?;
            let hidden = b.addr() + off[0] as u64;
            let fused = nt == 2 && p.be.gemvn_relu_sqr(&ts[0], x, up.cols, hidden, up.rows, nt, lim).unwrap_or(false);
            if !fused {
                p.be.gemm_dense(&ts[0], nt, x, up.cols, hidden, up.rows, 0).ok()?;
                p.be.relu_sqr(hidden, nt * up.rows, lim).ok()?;
            }
            p.be.gemm_dense(&ts[1], nt, hidden, down.cols, y, down.rows, 0).ok()?;
            drop(owned);
            Some(())
        }
        /// A NemoChonk recurrent layer on a chunk of `nt` tokens with the block input at `x` and output at `y` already on the
        /// device: six projections, conv, delta-net scan and output projection, queued with no host copies.
        #[allow(clippy::too_many_arguments)]
        pub fn nemo_gdp_chunk_dev(&self, g: &NemoGdp, ms: [&Mat; 6], o: &Mat, x: u64, y: u64, nt: usize, h: usize, dk: usize, dv: usize, r: usize, eps: f32, dmin: Option<f32>) -> Option<()> {
            self.nemo_gdp_chunk_dev_ex(g, ms, o, x, y, nt, h, dk, dv, r, eps, dmin, None)
        }
        /// Same as `nemo_gdp_chunk_dev`, also saving pre-step conv state, raw `qkv`, and per-token delta-net state for rollback.
        #[allow(clippy::too_many_arguments)]
        pub fn nemo_gdp_chunk_snap_dev(&self, g: &NemoGdp, ms: [&Mat; 6], o: &Mat, x: u64, y: u64, nt: usize, h: usize, dk: usize, dv: usize, r: usize, eps: f32, dmin: Option<f32>,
                                       prev_conv: &Buf, snap_qkv: &Buf, snap_st: &Buf) -> Option<()> {
            self.nemo_gdp_chunk_dev_ex(g, ms, o, x, y, nt, h, dk, dv, r, eps, dmin, Some((prev_conv, snap_qkv, snap_st)))
        }
        #[allow(clippy::too_many_arguments)]
        fn nemo_gdp_chunk_dev_ex(&self, g: &NemoGdp, ms: [&Mat; 6], o: &Mat, x: u64, y: u64, nt: usize, h: usize, dk: usize, dv: usize, r: usize, eps: f32, dmin: Option<f32>,
                                 snap: Option<(&Buf, &Buf, &Buf)>) -> Option<()> {
            let p = self.parts.first()?;
            let all: Vec<Mat> = ms.iter().map(|m| **m).chain([*o]).collect();
            if nt == 0 || all.iter().any(|m| self.part_of(m) != Some(0) || m.gpu == Some(STAGED)) { return None; }
            let (owned, ts) = self.tensors(p, &[&all])?;
            let ch = h * (dk + r * (dk + dv));
            let sizes = [ch, ch, h, r * h, h * dv, h * dv];
            let total: usize = sizes.iter().map(|s| s * nt).sum();
            let mut sc = self.nemo_scratch.lock().unwrap();
            if sc.as_ref().is_none_or(|b| b.len() < 4 * total) { *sc = None; *sc = Some(p.be.alloc(4 * total).ok()?); }
            let sc_buf = sc.as_ref()?;
            let base = sc_buf.addr();
            let mut at = [0u64; 6];
            let mut off = 0u64;
            for (i, s) in sizes.iter().enumerate() { at[i] = base + 4 * off; off += (s * nt) as u64; }
            let [qkv, mixed, al, be, gt, rd] = at;
            let outs = [(qkv, ch), (qkv + 4 * (h * dk) as u64, ch), (qkv + 4 * (h * dk * (1 + r)) as u64, ch), (al, h), (be, r * h), (gt, h * dv)];
            p.be.batch(&mut || {
                let pair_bf = nt >= 2 && nt <= 4
                    && p.be.gemvn_bf16_pair(&ts[3], &ts[4], x, ms[3].cols, outs[3].0, outs[4].0, outs[3].1, outs[4].1, nt)?;
                let pair_q6 = nt == 2 && std::env::var_os("STRATA_VK_Q6_PAIR").is_some()
                    && p.be.gemvn_pair(&ts[1], &ts[2], x, ms[1].cols, outs[1].0, outs[2].0, outs[1].1, outs[2].1, nt)?;
                let pair_q8 = nt == 2 && std::env::var_os("STRATA_VK_F16_Q8_EXACT").is_none()
                    && std::env::var_os("STRATA_VK_NO_Q8_PAIR").is_none()
                    && p.be.gemvn_pair(&ts[0], &ts[5], x, ms[0].cols, outs[0].0, outs[5].0, outs[0].1, outs[5].1, nt)?;
                for (i, (yo, st)) in outs.iter().enumerate() {
                    if (pair_bf && (i == 3 || i == 4)) || (pair_q6 && (i == 1 || i == 2)) || (pair_q8 && (i == 0 || i == 5)) {
                        continue;
                    }
                    if nt <= 4 { p.be.gemvn(&ts[i], x, ms[i].cols, *yo, *st, nt)?; }
                    else { p.be.gemm_dense(&ts[i], nt, x, ms[i].cols, *yo, *st, 0)?; }
                }
                Ok(())
            }).ok()?;
            let stages = snap.is_some() && crate::backend::profile_stages();
            if stages { p.be.profile_mark("gdn_inputs").ok()?; }
            let mut scan_fused = false;
            if let Some((prev_conv, snap_qkv, snap_st)) = snap
                && std::env::var_os("STRATA_NEMO_GDN_FUSE").is_some()
            {
                scan_fused = p.be.nemo_gdp_conv_scan_norm(qkv, g.conv.addr(), g.conv_w.addr(), g.norm.addr(),
                    al, be, gt, g.dtb.addr(), g.a.addr(), g.state.addr(), rd,
                    prev_conv.addr(), snap_qkv.addr(), snap_st.addr(),
                    h, dk, dv, r, nt, ch, 1.0 / (dk as f32).sqrt(), eps, dmin).ok()?;
            }
            if !scan_fused {
                let mut conv_done = false;
                if nt <= 2 && std::env::var_os("STRATA_NEMO_NO_CONV_FUSE").is_none() {
                    let (prev, saved) = snap.map_or((0u64, 0u64), |(p, s, _)| (p.addr(), s.addr()));
                    conv_done = p.be.nemo_conv_chunk_state(qkv, g.conv.addr(), g.conv_w.addr(), mixed, ch, nt, h * (1 + r), prev, saved).ok()?;
                }
                let fused = !conv_done && if nt == 4 && let Some((prev, saved, _)) = snap
                    && REPLAY_CONV.get().unwrap_or_else(|| std::env::var_os("STRATA_NEMO_CONV4").is_some())
                {
                    p.be.nemo_conv_verify4([qkv, g.conv.addr(), g.conv_w.addr(), mixed, prev.addr(), saved.addr()],
                        ch, h * (1 + r)).ok()?
                } else { false };
                if !conv_done && !fused {
                    // The conv step and the rollback snapshots all only read `qkv` and the pre-step conv state (the conv state
                    // update runs after them), so they share one batch; each dtod snapshot copy still opens with its own
                    // full pre-copy barrier. The scan pair stays out of batches: its norm reads the scan's output.
                    p.be.batch(&mut || {
                        p.be.nemo_conv_chunk(qkv, g.conv.addr(), g.conv_w.addr(), mixed, ch, nt, h * (1 + r))?;
                        if let Some((prev_conv, snap_qkv, _)) = snap {
                            p.be.dtod(&g.conv, 0, prev_conv, 0, 4 * 3 * ch)?;
                            p.be.dtod(sc_buf, 0, snap_qkv, 0, 4 * nt * ch)?;
                        }
                        Ok(())
                    }).ok()?;
                    p.be.nemo_conv_state(qkv, g.conv.addr(), ch, nt).ok()?;
                }
                if let Some((_, _, snap_st)) = snap {
                    p.be.nemo_gdp_scan_snap(mixed, al, be, gt, g.dtb.addr(), g.a.addr(), g.norm.addr(), g.state.addr(), rd, snap_st.addr(),
                                            h, dk, dv, r, nt, ch, 1.0 / (dk as f32).sqrt(), eps, dmin).ok()?;
                } else {
                    p.be.nemo_gdp_scan(mixed, al, be, gt, g.dtb.addr(), g.a.addr(), g.norm.addr(), g.state.addr(), rd,
                                       h, dk, dv, r, nt, ch, 1.0 / (dk as f32).sqrt(), eps, dmin).ok()?;
                }
            }
            if stages { p.be.profile_mark("gdn_state").ok()?; }
            let rr = if nt <= 4 { p.be.gemvn(&ts[6], rd, o.cols, y, o.rows, nt) } else { p.be.gemm_dense(&ts[6], nt, rd, o.cols, y, o.rows, 0) };
            rr.ok()?;
            drop(owned);
            drop(sc);
            Some(())
        }
        /// NemoChonk attention layer on a chunk of `nt` tokens, all on device: q/k/v/idx_k projections from `x`,
        /// batched KV cache write into `(kc, vc, ic)` at rows `p0..p0+nt`, causal attention over `0..p0+nt`, and
        /// output projection `o` into `y`. Zero host copies.
        #[allow(clippy::too_many_arguments)]
        pub fn nemo_attn_chunk_dev(&self, ms: [&Mat; 5], index: Option<(&Mat, &Mat, u64, u64, u64)>, nw: u64, nb: u64, kc: u64, vc: u64, ic: u64,
                                   x: u64, y: u64, p0: usize, nt: usize, nh: usize, hd: usize, id: usize, norm_eps: f32, f16_kv: bool) -> Option<()> {
            let p = self.parts.first()?;
            let [q, k, v, o, idx_k] = ms;
            let all = [*q, *k, *v, *idx_k, *o];
            if nt == 0 || (p0 + nt > 2048 && index.is_none()) || hd > 256 || id > 256 || all.iter().any(|m| self.part_of(m) != Some(0) || m.gpu == Some(STAGED)) { return None; }
            let (owned, ts) = self.tensors(p, &[&all[..]])?;
            let sizes = [nt * nh * hd, nt * hd, nt * hd, nt * id, nt * nh * hd];
            let total = sizes.iter().sum::<usize>() + if index.is_some() { nt * (q.cols + 512 + 4) } else { 0 };
            let mut sc = self.nemo_scratch.lock().unwrap();
            if sc.as_ref().is_none_or(|b| b.len() < 4 * total) { *sc = None; *sc = Some(p.be.alloc(4 * total).ok()?); }
            let base = sc.as_ref()?.addr();
            let mut at = [0u64; 5];
            let mut off = 0u64;
            for (i, s) in sizes.iter().enumerate() { at[i] = base + 4 * off; off += *s as u64; }
            let [qa, ka, va, ika, atta] = at;
            let be = &*p.be;
            if nt <= 4 {
                be.batch(&mut || {
                    let pair_kv = nt == 2 && std::env::var_os("STRATA_VK_F16_Q8_EXACT").is_none()
                        && be.gemvn_pair(&ts[1], &ts[2], x, k.cols, ka, va, k.rows, v.rows, nt)?;
                    be.gemvn(&ts[0], x, q.cols, qa, q.rows, nt)?;
                    if !pair_kv {
                        be.gemvn(&ts[1], x, k.cols, ka, k.rows, nt)?;
                        be.gemvn(&ts[2], x, v.cols, va, v.rows, nt)?;
                    }
                    be.gemvn(&ts[3], x, idx_k.cols, ika, idx_k.rows, nt)?;
                    Ok(())
                }).ok()?;
            } else {
                be.batch(&mut || {
                    be.gemm_dense(&ts[0], nt, x, q.cols, qa, q.rows, 0)?;
                    be.gemm_dense(&ts[1], nt, x, k.cols, ka, k.rows, 0)?;
                    be.gemm_dense(&ts[2], nt, x, v.cols, va, v.rows, 0)?;
                    be.gemm_dense(&ts[3], nt, x, idx_k.cols, ika, idx_k.rows, 0)?;
                    Ok(())
                }).ok()?;
            }
            if f16_kv { be.nemo_kv_batch_f16(ka, va, ika, nw, nb, kc, vc, ic, p0, nt, hd, id, norm_eps).ok()?; }
            else { be.nemo_kv_batch(ka, va, ika, nw, nb, kc, vc, ic, p0, nt, hd, id, norm_eps).ok()?; }
            if let Some((iq, iw, qw, qb, scores)) = index {
                let (_keep, mats) = self.tensors(p, &[&[*iq, *iw][..]])?;
                let norm = base + 4 * off;
                let query = norm + (4 * nt * q.cols) as u64;
                let weight = query + (4 * nt * 512) as u64;
                let ids = scores + (64 << 20);
                be.nemo_index_norm(x, qw, qb, norm, q.cols, nt, norm_eps).ok()?;
                be.batch(&mut || {
                    for (m, src, dst) in [(&mats[0], norm, query), (&mats[1], x, weight)] {
                        if nt <= 4 { be.gemvn(m, src, m.cols, dst, m.rows, nt)?; }
                        else { be.gemm_dense(m, nt, src, m.cols, dst, m.rows, 0)?; }
                    }
                    Ok(())
                }).ok()?;
                // Each slice ends at its own causal frontier. Scratch can be
                // recycled after attend, independently of total context size.
                // Cap tile at 1024 rows so `ids` stays within the 8 MiB tail of the 72 MiB `sparse_work` buffer.
                let tile = ((16 << 20) / (p0 + nt)).min(1024).max(1);
                // Avoid paying for a partly occupied matrix tile on every slice.
                let rows = if f16_kv { be.nemo_index_query_rows() } else { 1 };
                let tile = if nt > tile && tile >= rows { tile / rows * rows } else { tile };
                for lo in (0..nt).step_by(tile) {
                    let len = tile.min(nt - lo);
                    let row = |width: usize| (4 * lo * width) as u64;
                    if f16_kv {
                        be.nemo_select_f16(query + row(512), weight + row(4), ic, scores, ids,
                            len, p0 + lo + len, 1.0 / 512f32.sqrt()).ok()?;
                        be.nemo_attend_f16(qa + row(4096), kc, vc, ids, atta + row(4096),
                            p0 + lo, len, 16, 1.0 / 16.0).ok()?;
                    } else {
                        be.nemo_select(query + row(512), weight + row(4), ic, scores, ids,
                            len, p0 + lo + len, 1.0 / 512f32.sqrt()).ok()?;
                        be.nemo_attend(qa + row(4096), kc, vc, ids, atta + row(4096),
                            p0 + lo, len, 16, 1.0 / 16.0).ok()?;
                    }
                }
            } else if f16_kv {
                be.nemo_attn_chunk_f16(qa, kc, vc, atta, p0, nt, nh, hd, 1.0 / (hd as f32).sqrt()).ok()?;
            } else {
                be.nemo_attn_chunk(qa, kc, vc, atta, p0, nt, nh, hd, 1.0 / (hd as f32).sqrt()).ok()?;
            }
            let rr = if nt <= 4 { be.gemvn(&ts[4], atta, o.cols, y, o.rows, nt) } else { be.gemm_dense(&ts[4], nt, atta, o.cols, y, o.rows, 0) };
            rr.ok()?;
            drop(owned);
            drop(sc);
            Some(())
        }
        /// A NemoChonk recurrent layer on a chunk of `nt` tokens, all on the device: `x` is `nt` rows of the block input; the six
        /// projections `ms` (q, k, v, alpha, beta, gate) land in [token][channel] buffers, then `nemo_conv_chunk`, `nemo_gdp_scan`
        /// (the state and conv state of `g` advance by the chunk) and the output projection `o`. One upload and one readback.
        /// None unless all seven matrices are in VRAM on the first GPU.
        #[allow(clippy::too_many_arguments)]
        pub fn nemo_gdp_chunk(&self, g: &NemoGdp, ms: [&Mat; 6], o: &Mat, x: &[f32], nt: usize, h: usize, dk: usize, dv: usize, r: usize, eps: f32, dmin: Option<f32>) -> Option<Vec<f32>> {
            let p = self.parts.first()?;
            let all: Vec<Mat> = ms.iter().map(|m| **m).chain([*o]).collect();
            if nt == 0 || x.len() % nt != 0 || all.iter().any(|m| self.part_of(m) != Some(0) || m.gpu == Some(STAGED)) { return None; }
            let (owned, ts) = self.tensors(p, &[&all])?;
            let (n_in, ch) = (x.len() / nt, h * (dk + r * (dk + dv)));
            // Scratch floats: x, qkv, conv out, alpha, beta, gate, read, y (each a block of nt rows).
            let sizes = [n_in, ch, ch, h, r * h, h * dv, h * dv, o.rows];
            let total: usize = sizes.iter().map(|s| s * nt).sum();
            let mut sc = self.nemo_scratch.lock().unwrap();
            if sc.as_ref().is_none_or(|b| b.len() < 4 * total) { *sc = None; *sc = Some(p.be.alloc(4 * total).ok()?); }
            let base = sc.as_ref()?.addr();
            let mut at = [0u64; 8];
            let mut off = 0u64;
            for (i, s) in sizes.iter().enumerate() { at[i] = base + 4 * off; off += (s * nt) as u64; }
            let [xa, qkv, mixed, al, be, gt, rd, ya] = at;
            let prof = std::env::var_os("STRATA_NEMO_STAGE_PROF").is_some();
            let t0 = std::time::Instant::now();
            p.be.put(x, sc.as_ref()?, 0).ok()?;
            let t1 = std::time::Instant::now();
            // (matrix, output address, output row stride)
            let outs = [(qkv, ch), (qkv + 4 * (h * dk) as u64, ch), (qkv + 4 * (h * dk * (1 + r)) as u64, ch), (al, h), (be, r * h), (gt, h * dv)];
            for (i, (y, st)) in outs.iter().enumerate() {
                let r = if nt <= 4 { p.be.gemvn(&ts[i], xa, n_in, *y, *st, nt) } else { p.be.gemm_dense(&ts[i], nt, xa, n_in, *y, *st, 0) };
                if let Err(e) = r {
                    crate::say!("nemochonk: gdp gemm {i} failed ({} {}x{}, nt {nt}, backend {}): {e:#}", ts[i].ty.name(), ts[i].rows, ts[i].cols, p.be.name());
                    return None;
                }
            }
            if prof { p.be.sync().ok()?; }
            let t2 = std::time::Instant::now();
            p.be.nemo_conv_chunk(qkv, g.conv.addr(), g.conv_w.addr(), mixed, ch, nt, h * (1 + r)).ok()?;
            p.be.nemo_conv_state(qkv, g.conv.addr(), ch, nt).ok()?;
            p.be.nemo_gdp_scan(mixed, al, be, gt, g.dtb.addr(), g.a.addr(), g.norm.addr(), g.state.addr(), rd, h, dk, dv, r, nt, ch, 1.0 / (dk as f32).sqrt(), eps, dmin).ok()?;
            if prof { p.be.sync().ok()?; }
            let t3 = std::time::Instant::now();
            {
                let r = if nt <= 4 { p.be.gemvn(&ts[6], rd, o.cols, ya, o.rows, nt) } else { p.be.gemm_dense(&ts[6], nt, rd, o.cols, ya, o.rows, 0) };
                if let Err(e) = r {
                    crate::say!("nemochonk: gdp out gemm failed (nt {nt}): {e:#}");
                    return None;
                }
            }
            if prof { p.be.sync().ok()?; }
            let t4 = std::time::Instant::now();
            trip();
            let y = p.be.get(sc.as_ref()?, (ya - base) as usize / 4, nt * o.rows).ok();
            if prof {
                let t5 = std::time::Instant::now();
                eprintln!("GSTAGE nt {nt}: put {:.2} proj {:.2} conv+scan {:.2} out {:.2} get {:.2} ms",
                    (t1-t0).as_secs_f64()*1e3, (t2-t1).as_secs_f64()*1e3, (t3-t2).as_secs_f64()*1e3, (t4-t3).as_secs_f64()*1e3, (t5-t4).as_secs_f64()*1e3);
            }
            drop(owned);
            y
        }
        /// The persistent buffer holds the keys, values and index keys of just
        /// this layer. Only the appended suffix crosses PCIe after the first call.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn nemo_sparse(&self, cache: &mut Option<NemoSparse>, k: &[f32], v: &[f32], ik: &[f32],
                                  q: &[f32], iq: &[f32], iw: &[f32], nt: usize, n: usize) -> Option<Vec<f32>> {
            let p = self.parts.first()?;
            let be = &*p.be;
            if !be.nemo_sparse_ok() { return None; }
            // One score workgroup per eight keys on Vulkan. Keep CUDA's
            // existing limit and slice long prompt chunks by query rows.
            let limit = match be.name() { "vulkan" => 262144, "cuda" => 32768, _ => return None };
            if n > limit || nt == 0 || nt > n || nt > 1024
                || k.len() != n * 256 || v.len() != k.len() || ik.len() != n * 128
                || q.len() != nt * 4096 || iq.len() != nt * 512 || iw.len() != nt * 4 { return None; }
            let tile = (16 * 1024 * 1024) / n;
            if nt > tile {
                let mut out = Vec::with_capacity(q.len());
                for lo in (0..nt).step_by(tile) {
                    let hi = (lo + tile).min(nt);
                    let end = n - nt + hi;
                    out.extend(self.nemo_sparse(cache, &k[..end*256], &v[..end*256], &ik[..end*128],
                        &q[lo*4096..hi*4096], &iq[lo*512..hi*512], &iw[lo*4..hi*4], hi-lo, end)?);
                }
                return Some(out);
            }
            if cache.as_ref().is_none_or(|c| c.capacity < n || c.rows > n - nt) {
                *cache = None;
                // Leave room for decode even at exact prompt chunk boundaries.
                let capacity = (n + 128).next_multiple_of(if n > 32768 { 16384 } else { 2048 }).min(limit);
                *cache = Some(NemoSparse { buf: be.alloc(4 * capacity * 640).ok()?, capacity, rows: 0 });
            }
            let c = cache.as_mut()?;
            let m = c.capacity * 256;
            be.put(&k[c.rows * 256..], &c.buf, c.rows * 256).ok()?;
            be.put(&v[c.rows * 256..], &c.buf, m + c.rows * 256).ok()?;
            be.put(&ik[c.rows * 128..], &c.buf, 2 * m + c.rows * 128).ok()?;
            c.rows = n;
            let (tmp, off) = sections(p, &[4*q.len(), 4*iq.len(), 4*iw.len(), 4*nt*n, 4*nt*2048, 4*q.len()])?;
            let addr = |i: usize| tmp.addr() + off[i] as u64;
            for (i, src) in [q, iq, iw].into_iter().enumerate() { be.put(src, &tmp, off[i] / 4).ok()?; }
            let ka = c.buf.addr();
            let va = ka + (4 * m) as u64;
            let ia = ka + (8 * m) as u64;
            be.nemo_select(addr(1), addr(2), ia, addr(3), addr(4), nt, n, 1.0 / 512f32.sqrt()).ok()?;
            be.nemo_attend(addr(0), ka, va, addr(4), addr(5), n - nt, nt, 16, 1.0 / 16.0).ok()?;
            trip();
            be.get(&tmp, off[5] / 4, q.len()).ok()
        }

        /// NemoChonk attention of a chunk of `nt` queries at position `p0`, plain causal over all `p0 + nt` cached keys:
        /// `q` is [nt][nh][hd], `kc` and `vc` are [p0 + nt][hd] (f16-rounded f32 values), the result [nt][nh][hd]. One
        /// upload and one readback into the shared `nemo_scratch`. None unless the first GPU has the kernel or the
        /// shape is outside its limits or does not fit the scratch.
        #[allow(clippy::too_many_arguments)]
        pub fn nemo_attn_chunk(&self, q: &[f32], kc: &[f32], vc: &[f32], p0: usize, nt: usize, nh: usize, hd: usize, scale: f32) -> Option<Vec<f32>> {
            let p = self.parts.first()?;
            // CUDA currently uses host attention. Avoid uploading Q and the full
            // prefix K/V only to hit the unsupported backend method.
            if p.be.name() == "cuda" || !p.be.nemo_sparse_ok() { return None; }
            let n = p0 + nt;
            if nt == 0 || nh == 0 || hd == 0 || n > 2048 || hd > 256 || q.len() != nt * nh * hd
                || kc.len() < n * hd || vc.len() < n * hd { return None; }
            let qo = nt * nh * hd;
            let total = 2 * qo + 2 * n * hd;
            let mut sc = self.nemo_scratch.lock().unwrap();
            if sc.as_ref().is_none_or(|b| b.len() < 4 * total) { *sc = None; *sc = Some(p.be.alloc(4 * total).ok()?); }
            let base = sc.as_ref()?.addr();
            let (qa, oa, ka, va) = (base, base + 4 * qo as u64, base + 8 * qo as u64, base + 4 * (2 * qo + n * hd) as u64);
            p.be.put(q, sc.as_ref()?, 0).ok()?;
            p.be.put(&kc[..n * hd], sc.as_ref()?, 2 * qo).ok()?;
            p.be.put(&vc[..n * hd], sc.as_ref()?, 2 * qo + n * hd).ok()?;
            p.be.nemo_attn_chunk(qa, ka, va, oa, p0, nt, nh, hd, scale).ok()?;
            trip();
            p.be.get(sc.as_ref()?, qo, qo).ok()
        }
        /// `rows` for several matrices on one chunk of `n` rows: matrix i reads input set `ms[i].1` of `x` (set after
        /// set). One upload of the sets and one readback for all matrices. None when a matrix is staged or on
        /// another GPU, or the chunk does not fit the scratch buffers.
        pub fn rows_sets(&self, ms: &[(Mat, usize)], x: &[f32], n: usize, verify: bool) -> Option<Vec<f32>> {
            let (d, cols) = (self.part_of(&ms.first()?.0)?, ms[0].0.cols);
            if ms.iter().any(|(m, j)| self.part_of(m) != Some(d) || m.gpu == Some(STAGED) || m.cols != cols || (j + 1) * n * cols > x.len()) { return None; }
            let p = &self.parts[d];
            if (!verify && n <= 4) || x.len() > p.x.len() / 4 || ms.iter().map(|m| n * m.0.rows).sum::<usize>() > p.y.len() / 4 { return None; }
            p.be.put(x, &p.x, 0).ok()?;
            let mut yo = 0;
            for (m, j) in ms {
                let w = self.tensor(m.gpu?);
                let src = p.x.addr() + (4 * j * n * cols) as u64;
                let dst = p.y.addr() + 4 * yo as u64;
                if verify {
                    // Preserve decode arithmetic across speculative widths, including
                    // backends whose multi-vector kernel accepts at most four rows.
                    for t in (0..n).step_by(4) {
                        p.be.gemvn(w, src + (4 * t * cols) as u64, cols,
                            dst + (4 * t * m.rows) as u64, m.rows, (n - t).min(4)).ok()?;
                    }
                } else {
                    p.be.gemm_dense(w, n, src, cols, dst, m.rows, 0).ok()?;
                }
                yo += n * m.rows;
            }
            trip();
            p.be.get(&p.y, 0, yo).ok()
        }
        /// Causal attention of `nt` consecutive queries (`q`: `nh` heads of `hd` each) over the f16 rows `k`, `v`
        /// (`nkv` heads a position; the first query sits at row `base`), a query seeing its last `win` keys
        /// (0: all). None when the backend has no kernel for it or the cache is not f16 there.
        pub fn attn_rows(&self, q: &[f32], k: &[u16], v: &[u16], base: usize, nt: usize, nh: usize, nkv: usize, hd: usize, win: usize) -> Option<Vec<f32>> {
            let be = &self.parts.first()?.be;
            if be.kv_words(k.len(), hd) != k.len() { return None; }
            let (b, o) = sections(&self.parts[0], &[4 * q.len(), 2 * k.len(), 2 * v.len(), 4, 4 * q.len()])?;
            be.put(q, &b, 0).ok()?;
            be.put(k, &b, o[1] / 2).ok()?;
            be.put(v, &b, o[2] / 2).ok()?;
            be.put(&[base as i32], &b, o[3] / 4).ok()?;
            let a = |i: usize| b.addr() + o[i] as u64;
            be.attn_prefill_m(a(0), a(1), a(2), 0, a(4), a(3), nt, nh, nkv, hd, 1.0 / (hd as f32).sqrt(), 0, 0, 0, win).ok()?;
            trip();
            be.get(&b, o[4] / 4, q.len()).ok()
        }
        /// Attention of `nt` queries over their own key lists (`Backend::attn_sel`): `idx` holds `idx.len() / nt`
        /// positions a query, `cnt` how many of them count; `k`/`v` are all the f16 rows of the layer.
        pub fn attn_sel(&self, q: &[f32], k: &[u16], v: &[u16], idx: &[u32], cnt: &[i32], nt: usize, nh: usize, nkv: usize, hd: usize) -> Option<Vec<f32>> {
            let be = &self.parts.first()?.be;
            if be.kv_words(k.len(), hd) != k.len() { return None; }
            let (b, o) = sections(&self.parts[0], &[4 * q.len(), 2 * k.len(), 2 * v.len(), 4 * idx.len(), 4 * nt, 4 * q.len()])?;
            be.put(q, &b, 0).ok()?;
            be.put(k, &b, o[1] / 2).ok()?;
            be.put(v, &b, o[2] / 2).ok()?;
            be.put(idx, &b, o[3] / 4).ok()?;
            be.put(cnt, &b, o[4] / 4).ok()?;
            let a = |i: usize| b.addr() + o[i] as u64;
            be.attn_sel(a(0), a(1), a(2), a(3), a(4), a(5), nt, nh, nkv, hd, idx.len() / nt, 1.0 / (hd as f32).sqrt()).ok()?;
            trip();
            be.get(&b, o[5] / 4, q.len()).ok()
        }
        /// `Backend::mla_attn` on the first GPU: `sel` gives each query its `ns` key positions (the first `cnt[t]`
        /// valid); without it query t sees rows 0..cnt[t] of `kc`.
        /// The key rows stay on the card under `key`: rows from `new` on (and any not yet uploaded) go up, the ones
        /// before are taken as unchanged since the last call.
        pub fn mla_attn(&mut self, key: usize, new: usize, q: &[f32], kc: &[u16], sel: Option<(&[u32], usize)>, cnt: &[i32], nh: usize, hd: usize, vd: usize) -> Option<Vec<f32>> {
            self.mla_attn_on(0, key, new, q, kc, sel, cnt, nh, hd, vd)
        }
        /// `mla_attn` on GPU `d`, its key rows kept there.
        pub fn mla_attn_on(&mut self, d: usize, key: usize, new: usize, q: &[f32], kc: &[u16], sel: Option<(&[u32], usize)>, cnt: &[i32], nh: usize, hd: usize, vd: usize) -> Option<Vec<f32>> {
            self.mla_with(d, key, new, q, kc, sel, cnt, nh, hd, vd, |be, b, at, n| be.get(b, at, n).ok())
        }
        pub(in crate::deepseek) fn mla_with<R>(&mut self, d: usize, key: usize, new: usize, q: &[f32],
            kc: &[u16], sel: Option<(&[u32], usize)>, cnt: &[i32], nh: usize, hd: usize, vd: usize,
            read: impl FnOnce(&dyn Backend, &Buf, usize, usize) -> Option<R>) -> Option<R> {
            let kaddr = self.rows_on(d, key, new, bytes_of(kc), 2 * hd)?;
            let be = &self.parts[d].be;
            let (nt, idx) = (cnt.len(), sel.map_or(&[][..], |s| s.0));
            let (b, o) = sections(&self.parts[d], &[4 * q.len(), 4 * idx.len().max(1), 4 * nt, 4 * nt * nh * vd])?;
            be.put(q, &b, 0).ok()?;
            if !idx.is_empty() { be.put(idx, &b, o[1] / 4).ok()?; }
            be.put(cnt, &b, o[2] / 4).ok()?;
            let a = |i: usize| b.addr() + o[i] as u64;
            be.mla_attn(a(0), kaddr, if idx.is_empty() { 0 } else { a(1) }, a(2), a(3), nt, nh, hd, vd, sel.map_or(0, |s| s.1), *cnt.iter().max()? as usize, 0, 0, 1.0).ok()?;
            trip();
            read(&**be, &b, o[3] / 4, nt * nh * vd)
        }
        /// DeepSeek-V4.1 attention of one decode token on GPU `d` in one round trip: q = wq_b qr, roped into the
        /// padded query rows of `mla_attn_on` (`cs`: cos, sin of each rope pair at the token's position; times
        /// `scale`, sink dims from vd), attention over the rows `idx` of the key rows under `key`, the output de-roped,
        /// wo_a group by group (`wo_a[g]` reads heads' slice g) and wo_b. None when a matrix is on another GPU or the
        /// backend lacks a kernel.
        pub fn ds_attn_on(&mut self, d: usize, key: usize, new: usize, kc: &[u16], idx: &[u32], qr: &[f32], wq_b: &Mat, wo_a: &[Mat], wo_b: &Mat, cs: &[f32], nh: usize, w: usize, vd: usize, scale: f32) -> Option<Vec<f32>> {
            if std::iter::once(wq_b).chain(wo_a).chain([wo_b]).any(|m| self.part_of(m) != Some(d)) { return None; }
            let (hd, n_rot, og) = (wq_b.rows / nh, cs.len(), wo_a.len());
            let (gsz, r) = (nh * hd / og, wo_a.first()?.rows);
            let kaddr = self.rows_on(d, key, new, bytes_of(kc), 2 * w)?;
            let p = &self.parts[d];
            let (owned, ts) = self.tensors(p, &[&[*wq_b], wo_a, &[*wo_b]])?;
            let be = &p.be;
            let (b, o) = sections(p, &[4 * qr.len(), 4 * nh * hd, 4 * nh * w, 4 * idx.len(), 4, 4 * nh * vd, 4 * nh * hd, 4 * og * r, 4 * wo_b.rows, 4 * n_rot])?;
            let a = |i: usize| b.addr() + o[i] as u64;
            be.put(qr, &b, 0).ok()?;
            be.put(idx, &b, o[3] / 4).ok()?;
            be.put(&[idx.len() as i32], &b, o[4] / 4).ok()?;
            be.put(cs, &b, o[9] / 4).ok()?;
            be.gemv(&ts[0], a(0), a(1)).ok()?;
            be.ds_rope(a(1), hd, a(2), w, nh, nh, hd, w, n_rot, a(9), false, scale, vd).ok()?;
            be.mla_attn(a(2), kaddr, a(3), a(4), a(5), 1, nh, w, vd, idx.len(), idx.len(), 0, 0, 1.0).ok()?;
            be.ds_rope(a(5), vd, a(6), hd, nh, nh, hd, hd, n_rot, a(9), true, 1.0, 0).ok()?;
            for g in 0..og { be.gemv(&ts[1 + g], a(6) + 4 * (g * gsz) as u64, a(7) + 4 * (g * r) as u64).ok()?; }
            be.gemv(&ts[1 + og], a(7), a(8)).ok()?;
            trip();
            let y = be.get(&b, o[8] / 4, wo_b.rows).ok();
            drop(owned);
            y
        }
        /// A whole absorbed MLA attention of a prompt on the first GPU: `q` [t][head][kd] (nope dims, then rope dims,
        /// roped), `kb[h]` (kl x nope) absorbs head h's query, `mla_attn` runs on the cached rows `kc` (hd = kl + rope
        /// a row, scores times `scale`), `vb[h]` (vd x kl) maps head h's output. Returns [t][head][vd]. None when a
        /// matrix is not on that GPU or the backend lacks a kernel.
        pub fn mla_prompt(&mut self, key: usize, new: usize, q: &[f32], kc: &[u16], sel: Option<(&[u32], usize)>, cnt: &[i32], kb: &[Mat], vb: &[Mat], hd: usize, scale: f32) -> Option<Vec<f32>> {
            let (nt, nh, kl, vd) = (cnt.len(), kb.len(), kb.first()?.rows, vb.first()?.rows);
            let kd = q.len() / (nt * nh);
            if kb.iter().chain(vb).any(|m| self.part_of(m) != Some(0) || m.gpu == Some(STAGED)) { return None; }
            let kaddr = self.rows_on_card(key, new, bytes_of(kc), 2 * hd)?;
            let idx = sel.map_or(&[][..], |s| s.0);
            let sz = [4 * q.len(), 4 * nt * nh * hd, 4 * idx.len().max(1), 4 * nt, 4 * nt * nh * kl, 4 * nt * nh * vd];
            // Short of VRAM (the expert cache took it): the two halves of the queries one after the other, as the CPU
            // fallback is far slower. Each query's result does not depend on the others.
            let Some((b, o)) = sections(&self.parts[0], &sz) else {
                if nt < 16 { return None; }
                let (h, ns) = (nt / 2, sel.map_or(0, |s| s.1));
                let mut y = self.mla_prompt(key, new, &q[..h * nh * kd], kc, sel.map(|s| (&s.0[..h * ns], ns)), &cnt[..h], kb, vb, hd, scale)?;
                y.extend(self.mla_prompt(key, new, &q[h * nh * kd..], kc, sel.map(|s| (&s.0[h * ns..], ns)), &cnt[h..], kb, vb, hd, scale)?);
                return Some(y);
            };
            let be = &self.parts[0].be;
            be.put(q, &b, 0).ok()?;
            if !idx.is_empty() { be.put(idx, &b, o[2] / 4).ok()?; }
            be.put(cnt, &b, o[3] / 4).ok()?;
            let a = |i: usize| b.addr() + o[i] as u64;
            let mm = |m: &Mat, x: u64, xs: usize, y: u64, ys: usize| -> Option<()> {
                let w = self.tensor(m.gpu?);
                if nt <= 4 { be.gemvn(w, x, xs, y, ys, nt).ok() } else { be.gemm_dense(w, nt, x, xs, y, ys, 0).ok() }
            };
            // nt <= 4: every (token, head) in one launch; the absorbed query rows are kl apart (`mla_attn` with qp).
            let per_head = |ms: &[Mat]| -> Option<Vec<&GpuTensor>> { (0..nt * nh).map(|j| Some(self.tensor(ms[j % nh].gpu?))).collect() };
            let many = |ms: &[Mat], x: u64, xs: usize, y: u64| nt <= 4 && per_head(ms).and_then(|ws| self.gemv_many(&self.parts[0], &ws, x, xs, 1, y)).is_some();
            if !many(kb, a(0), kd, a(1)) {
                for (h, m) in kb.iter().enumerate() { mm(m, a(0) + 4 * (h * kd) as u64, nh * kd, a(1) + 4 * (h * kl) as u64, nh * kl)?; }
            }
            be.mla_attn(a(1), kaddr, if idx.is_empty() { 0 } else { a(2) }, a(3), a(4), nt, nh, hd, kl, sel.map_or(0, |s| s.1), *cnt.iter().max()? as usize,
                        a(0) + 4 * (kd - (hd - kl)) as u64, kd, scale).ok()?;
            if !many(vb, a(4), kl, a(5)) {
                for (h, m) in vb.iter().enumerate() { mm(m, a(4) + 4 * (h * kl) as u64, nh * kl, a(5) + 4 * (h * vd) as u64, nh * vd)?; }
            }
            trip();
            be.get(&b, o[5] / 4, nt * nh * vd).ok()
        }
        /// The address of rows (`rb` bytes each) that stay on the first GPU under `key`: the rows from `new` on (and
        /// any not yet uploaded) go up, the ones before are taken as unchanged since the last call.
        fn rows_on_card(&mut self, key: usize, new: usize, data: &[u8], rb: usize) -> Option<u64> {
            self.rows_on(0, key, new, data, rb)
        }
        /// `rows_on_card` on GPU `d` (a `key` stays on one GPU).
        fn rows_on(&mut self, d: usize, key: usize, new: usize, data: &[u8], rb: usize) -> Option<u64> {
            let n = data.len() / rb;
            let from = match self.kv.get(&key) {
                Some((b, f)) if b.len() >= data.len() => (*f).min(new),
                _ => {
                    // Room for a quarter more rows (at least 4096): doubling overshot --ctx by up to 2x and ran a long
                    // prompt out of VRAM. Short of VRAM, give back expert slots first.
                    self.kv.remove(&key);
                    let bytes = rb * (n + n / 4).max(4096);
                    let b = match self.parts.get(d)?.be.alloc(bytes) {
                        Ok(b) => b,
                        Err(_) => { self.release(d, bytes); self.parts[d].be.alloc(bytes).ok()? }
                    };
                    self.kv.insert(key, (b, 0));
                    0
                }
            };
            let be = &self.parts[d].be;
            let (b, f) = self.kv.get_mut(&key)?;
            if from < n { be.htod(&data[from * rb..], b, from * rb).ok()?; }
            *f = n;
            Some(b.addr())
        }
        /// A Gated DeltaNet scan of `nt` tokens on the GPU (`conv_seq`, `l2_norm`, `deltanet` with raw gates): `qkv`
        /// [nt][ch] before the conv, `beta`/`alpha` [nt][nv] raw; the conv state `conv` and the state `s` are read and
        /// written back. Returns o [nt][nv * dv] (scaled, before the norm).
        pub fn gdn_scan(&self, qkv: &[f32], beta: &[f32], alpha: &[f32], w: &[f32], dtb: &[f32], a: &[f32], conv: &mut [f32], s: &mut [f32], nk: usize, dk: usize, dv: usize, eps: f32) -> Option<Vec<f32>> {
            let be = &self.parts.first()?.be;
            let (nv, nt) = (dtb.len(), beta.len() / dtb.len());
            let (ch, kw) = (qkv.len() / nt, w.len() / (qkv.len() / nt));
            let f = |v: &[f32]| 4 * v.len();
            let (b, o) = sections(&self.parts[0], &[f(s), f(qkv), f(qkv), f(beta), f(alpha), f(conv), f(w), f(dtb), f(a), 4 * nt * nv * dv])?;
            for (i, v) in [&*s, qkv, &[][..], beta, alpha, &*conv, w, dtb, a].into_iter().enumerate() {
                if !v.is_empty() { be.put(v, &b, o[i] / 4).ok()?; }
            }
            let at = |i: usize| b.addr() + o[i] as u64;
            be.conv_seq(at(1), at(5), at(6), at(2), ch, kw, nt, 0, 0).ok()?;
            be.l2_norm(at(2), dk, 2 * nk, ch, nt * 2 * nk, eps).ok()?;
            be.deltanet(at(2), at(0), at(3), at(4), at(7), at(8), at(9), nk, nv, true, dk, dv, 1.0 / (dk as f32).sqrt(), nt, ch, 0, 0).ok()?;
            trip();
            s.copy_from_slice(&be.get::<f32>(&b, o[0] / 4, s.len()).ok()?);
            trip();
            conv.copy_from_slice(&be.get::<f32>(&b, o[5] / 4, conv.len()).ok()?);
            trip();
            be.get(&b, o[9] / 4, nt * nv * dv).ok()
        }
        /// A whole Gated DeltaNet layer of a prompt chunk on the first GPU: `ms` = [qkv, z, beta, alpha, out] on the
        /// token rows `x`, the scan as `gdn_scan`, then o = rms_norm(o) * `norm` * sigmoid(z) per head of `dv` (fold
        /// any constant gate factor into `norm`) and the out projection. Reads and writes back `conv` and `s`.
        /// `conv` and `s` stay on the card under `key`: `fresh` uploads them first, `back` reads them back after.
        /// Returns [nt][out rows]. None when a matrix is on another GPU or a kernel is missing, or (a few tokens) a
        /// matrix is staged.
        #[allow(clippy::too_many_arguments)]
        pub fn gdn_prompt(&mut self, key: usize, fresh: bool, back: bool, ms: &[Mat; 5], x: &[f32], w: &[f32], dtb: &[f32], a: &[f32], norm: &[f32], conv: &mut [f32], s: &mut [f32], nk: usize, dk: usize, eps: f32) -> Option<Vec<f32>> {
            if ms.iter().any(|m| self.part_of(m) != Some(0)) { return None; }
            let (nt, nv, dv) = (x.len() / ms[0].cols, dtb.len(), norm.len());
            if nt <= 4 && ms.iter().any(|m| m.gpu == Some(STAGED)) { return None; }
            // [s | conv] and the same again for the state after the first token of a call (`gdn_rollback`)
            let sb = 4 * (s.len() + conv.len());
            if fresh || self.gdn.get(&key).is_none_or(|b| b.len() < 2 * sb) {
                self.gdn.remove(&key);
                let b = match self.parts[0].be.alloc(2 * sb) {
                    Ok(b) => b,
                    Err(_) => { self.release(0, 2 * sb); self.parts[0].be.alloc(2 * sb).ok()? }
                };
                self.parts[0].be.put(s, &b, 0).ok()?;
                self.parts[0].be.put(conv, &b, s.len()).ok()?;
                self.gdn.insert(key, b);
            }
            let be = &self.parts[0].be;
            let sbuf = &self.gdn[&key];
            let (s_at, conv_at) = (sbuf.addr(), sbuf.addr() + 4 * s.len() as u64);
            let (snap, nsnap) = if nt <= 4 { (sbuf.addr() + sb as u64, 1) } else { (0, 0) };
            let ch = ms[0].rows;
            let f = |v: &[f32]| 4 * v.len();
            // staged weights go up once for this call
            let owned: Vec<Option<GpuTensor>> = ms.iter().map(|m| match m.gpu? {
                STAGED => {
                    let b = be.alloc(m.data.len()).ok()?;
                    be.htod(m.data, &b, 0).ok()?;
                    Some(Some(GpuTensor::new(m.ty, m.rows, m.cols, b).with_scale(m.scale)))
                }
                _ => Some(None),
            }).collect::<Option<_>>()?;
            let wt = |i: usize| owned[i].as_ref().unwrap_or_else(|| self.tensor(ms[i].gpu.unwrap()));
            let sz = [f(x), 0, 0, f(w), f(dtb), f(a), f(norm), 4 * nt * ch, 4 * nt * ch, 4 * nt * nv * dv, 4 * nt * nv, 4 * nt * nv, 4 * nt * nv * dv, 4 * nt * ms[4].rows];
            let (b, o) = sections(&self.parts[0], &sz)?;
            for (i, v) in [x, &[][..], &[][..], w, dtb, a, norm].into_iter().enumerate() { if !v.is_empty() { be.put(v, &b, o[i] / 4).ok()?; } }
            let at = |i: usize| match i { 1 => s_at, 2 => conv_at, _ => b.addr() + o[i] as u64 };
            let mm = |i: usize, x: u64, y: u64| -> Option<()> {
                let (w, m) = (wt(i), &ms[i]);
                if nt <= 4 { be.gemvn(w, x, m.cols, y, m.rows, nt).ok() } else { be.gemm_dense(w, nt, x, m.cols, y, m.rows, 0).ok() }
            };
            // 7 qkv, 8 conv out, 9 z, 10 beta, 11 alpha, 12 o, 13 out
            for (i, y) in [(0, 7), (1, 9), (2, 10), (3, 11)] { mm(i, at(0), at(y))?; }
            be.conv_seq(at(7), at(2), at(3), at(8), ch, w.len() / ch, nt, snap + 4 * s.len() as u64, nsnap).ok()?;
            be.l2_norm(at(8), dk, 2 * nk, ch, nt * 2 * nk, eps).ok()?;
            be.deltanet(at(8), at(1), at(10), at(11), at(4), at(5), at(12), nk, nv, true, dk, dv, 1.0 / (dk as f32).sqrt(), nt, ch, snap, nsnap).ok()?;
            be.norm_gate_sig(at(12), at(6), at(9), dv, nt * nv, eps, 0).ok()?;
            mm(4, at(12), at(13))?;
            if back {
                trip();
                s.copy_from_slice(&be.get::<f32>(sbuf, 0, s.len()).ok()?);
                trip();
                conv.copy_from_slice(&be.get::<f32>(sbuf, s.len(), conv.len()).ok()?);
            }
            trip();
            let y = be.get(&b, o[13] / 4, nt * ms[4].rows).ok();
            drop(owned);
            y
        }
        /// Back to the state `gdn_prompt` kept after the first token of its last call (of 2 to 4 tokens) under `key`;
        /// `n` is the length of s plus conv.
        pub fn gdn_rollback(&self, key: usize, n: usize) -> bool {
            let (Some(b), Some(p)) = (self.gdn.get(&key), self.parts.first()) else { return false };
            p.be.dtod(b, 4 * n, b, 0, 4 * n).is_ok()
        }
        /// The `conv` and `s` that `gdn_prompt` keeps under `key`; false when it keeps none.
        pub fn gdn_fetch(&self, key: usize, conv: &mut [f32], s: &mut [f32]) -> bool {
            let (Some(b), Some(p)) = (self.gdn.get(&key), self.parts.first()) else { return false };
            trip();
            let (Ok(a), Ok(c)) = (p.be.get::<f32>(b, 0, s.len()), p.be.get::<f32>(b, s.len(), conv.len())) else { return false };
            s.copy_from_slice(&a);
            conv.copy_from_slice(&c);
            true
        }
        /// Lightning-indexer scores (`Backend::idx_score`) of `nt` queries over the keys `ik` (f32 rows of `hd`, kept
        /// on the card under `key` as in `rows_on_card`): [t][key].
        pub fn idx_score(&mut self, key: usize, new: usize, ik: &[f32], q: &[f32], w: &[f32], nh: usize, hd: usize) -> Option<Vec<f32>> {
            let kaddr = self.rows_on_card(key, new, bytes_of(ik), 4 * hd)?;
            let be = &self.parts[0].be;
            let (nt, nk) = (w.len() / nh, ik.len() / hd);
            let (b, o) = sections(&self.parts[0], &[4 * q.len(), 4 * w.len(), 4 * nt * nk])?;
            be.put(q, &b, 0).ok()?;
            be.put(w, &b, o[1] / 4).ok()?;
            let a = |i: usize| b.addr() + o[i] as u64;
            be.idx_score(a(0), a(1), kaddr, a(2), nt, nk, nh, hd).ok()?;
            trip();
            be.get(&b, o[2] / 4, nt * nk).ok()
        }
        /// `rows` for several matrices: job i runs its matrix on its own `n` rows of `x` (after job i-1's rows).
        /// One upload and one readback for all jobs. None when the batch does not fit the scratch buffers.
        /// ponytail: None too when the weights are on different GPUs; batch per GPU if a multi-GPU prompt waits here.
        pub fn rows_many(&self, jobs: &[(Mat, usize)], x: &[f32]) -> Option<Vec<f32>> {
            let d = self.part_of(&jobs.first()?.0)?;
            if jobs.iter().any(|j| self.part_of(&j.0) != Some(d)) { return None; }
            let p = &self.parts[d];
            let (nx, ny): (usize, usize) = jobs.iter().fold((0, 0), |a, (m, n)| (a.0 + n * m.cols, a.1 + n * m.rows));
            if nx != x.len() || nx > p.x.len() / 4 || ny > p.y.len() / 4 { return None; }
            p.be.put(x, &p.x, 0).ok()?;
            let mut owned = vec![];
            let (mut xo, mut yo) = (0, 0);
            for (m, n) in jobs {
                let w = match m.gpu? {
                    STAGED => {
                        let b = p.be.alloc(m.data.len()).ok()?;
                        p.be.htod(m.data, &b, 0).ok()?;
                        owned.push(GpuTensor::new(m.ty, m.rows, m.cols, b).with_scale(m.scale));
                        owned.last().unwrap()
                    }
                    t => self.tensor(t),
                };
                let (xa, ya) = (p.x.addr() + 4 * xo as u64, p.y.addr() + 4 * yo as u64);
                if *n <= 4 {
                    p.be.gemvn(w, xa, m.cols, ya, m.rows, *n).ok()?;
                } else {
                    p.be.gemm_dense(w, *n, xa, m.cols, ya, m.rows, 0).ok()?;
                }
                xo += n * m.cols;
                yo += n * m.rows;
            }
            trip();
            let y = p.be.get(&p.y, 0, yo).ok()?;
            drop(owned);
            Some(y)
        }
    }

    /// Batch-contract tests for the NemoChonk MoE dispatches: a mock backend records every dispatch's reads and
    /// writes and flags a read of an address written earlier in the same batch without `order_dispatch` between.
    #[cfg(test)]
    mod batch_contract_tests {
        use super::*;
        use crate::backend::{Backend, Buf, GpuTensor};
        use crate::quant::GgmlType;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicU64, Ordering};

        #[derive(Clone, Debug)]
        enum SpyEvent {
            BatchStart,
            BatchEnd,
            Order,
            Op { name: &'static str, reads: Vec<u64>, writes: Vec<u64> },
        }

        struct SpyLog {
            batch: usize,
            events: Vec<SpyEvent>,
        }

        struct SpyCore {
            log: Mutex<SpyLog>,
            next_addr: AtomicU64,
        }

        impl SpyCore {
            fn new() -> Arc<Self> {
                Arc::new(Self { log: Mutex::new(SpyLog { batch: 0, events: Vec::new() }), next_addr: AtomicU64::new(0x1000) })
            }
            fn op(&self, name: &'static str, reads: &[u64], writes: &[u64]) {
                self.log.lock().unwrap().events.push(SpyEvent::Op { name, reads: reads.to_vec(), writes: writes.to_vec() });
            }
            fn snapshot(&self) -> Vec<SpyEvent> { self.log.lock().unwrap().events.clone() }
        }

        /// Any two dispatches in one batch that touch the same address with a write (RAW, WAR or WAW) without an
        /// `Order` event between. Read-read sharing of an input is the only allowed overlap.
        fn unordered_hazard(events: &[SpyEvent]) -> Option<String> {
            let mut written = std::collections::HashSet::new();
            let mut read = std::collections::HashSet::new();
            let mut batch = 0usize;
            for e in events {
                match e {
                    SpyEvent::BatchStart => { batch += 1; written.clear(); read.clear(); }
                    SpyEvent::BatchEnd => { batch = batch.saturating_sub(1); written.clear(); read.clear(); }
                    SpyEvent::Order => { written.clear(); read.clear(); }
                    SpyEvent::Op { name, reads, writes } => {
                        if batch == 0 { continue; }
                        for r in reads {
                            if written.contains(r) {
                                return Some(format!("batch {batch}: {name} reads {r:#x} written earlier without order_dispatch"));
                            }
                        }
                        for w in writes {
                            if written.contains(w) || read.contains(w) {
                                return Some(format!("batch {batch}: {name} writes {w:#x} touched earlier without order_dispatch"));
                            }
                        }
                        read.extend(reads.iter().copied());
                        written.extend(writes.iter().copied());
                    }
                }
            }
            None
        }

        struct SpyBackend { spy: Arc<SpyCore> }
        struct NoFuseSpy { spy: Arc<SpyCore> }

        macro_rules! spy_backend_methods {
            () => {
                fn name(&self) -> &'static str { "spy" }
                fn device(&self) -> String { "spy".into() }
                fn alloc(&self, bytes: usize) -> anyhow::Result<Buf> {
                    let len = bytes.max(1);
                    let addr = self.spy.next_addr.fetch_add((len as u64).next_multiple_of(256), Ordering::Relaxed);
                    Ok(Buf::new(addr, len, ()))
                }
                fn htod(&self, _src: &[u8], dst: &Buf, off: usize) -> anyhow::Result<()> {
                    self.spy.op("htod", &[], &[dst.addr() + off as u64]);
                    Ok(())
                }
                fn dtoh(&self, _src: &Buf, _off: usize, _dst: &mut [u8]) -> anyhow::Result<()> { Ok(()) }
                fn dtod(&self, src: &Buf, src_off: usize, dst: &Buf, dst_off: usize, _bytes: usize) -> anyhow::Result<()> {
                    self.spy.op("dtod", &[src.addr() + src_off as u64], &[dst.addr() + dst_off as u64]);
                    Ok(())
                }
                fn memset(&self, dst: &Buf) -> anyhow::Result<()> {
                    self.spy.op("memset", &[], &[dst.addr()]);
                    Ok(())
                }
                fn mem_info(&self) -> anyhow::Result<(usize, usize)> { Ok((1 << 30, 2 << 30)) }
                fn sync(&self) -> anyhow::Result<()> { Ok(()) }
                fn graph(&self, _key: u64, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> { f() }
                fn host_mailbox(&self, words: usize) -> anyhow::Result<(Buf, *mut u32)> {
                    let mut v = vec![0u32; words.max(1)].into_boxed_slice();
                    let ptr = v.as_mut_ptr();
                    Ok((Buf::new(0x2000, words.max(1) * 4, v), ptr))
                }
                fn kv_words(&self, n: usize, _hd: usize) -> usize { n }
                fn int8_gemm(&self, _ty: GgmlType) -> bool { false }
                fn batch(&self, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
                    {
                        let mut l = self.spy.log.lock().unwrap();
                        l.batch += 1;
                        l.events.push(SpyEvent::BatchStart);
                    }
                    let r = f();
                    {
                        let mut l = self.spy.log.lock().unwrap();
                        l.batch -= 1;
                        l.events.push(SpyEvent::BatchEnd);
                    }
                    r
                }
                fn order_dispatch(&self) -> anyhow::Result<()> {
                    let mut l = self.spy.log.lock().unwrap();
                    if l.batch > 0 { l.events.push(SpyEvent::Order); }
                    Ok(())
                }
                fn gemm(&self, _ty: GgmlType, _rows: usize, _cols: usize, _tiles: u64, _n_tiles: usize, x: u64, _xs: usize, _nx: usize, _xr: u64, y: u64, _ys: usize, _act: i32) -> anyhow::Result<()> {
                    self.spy.op("gemm", &[x], &[y]);
                    Ok(())
                }
                fn gemm_dense(&self, _w: &GpuTensor, _n: usize, x: u64, _xs: usize, y: u64, _ys: usize, _act: i32) -> anyhow::Result<()> {
                    self.spy.op("gemm_dense", &[x], &[y]);
                    Ok(())
                }
                fn gemv(&self, _w: &GpuTensor, x: u64, y: u64) -> anyhow::Result<()> {
                    self.spy.op("gemv", &[x], &[y]);
                    Ok(())
                }
                fn gemvn(&self, _w: &GpuTensor, x: u64, _xs: usize, y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> {
                    self.spy.op("gemvn", &[x], &[y]);
                    Ok(())
                }
                fn gemvq(&self, _w: &GpuTensor, x: u64, _xs: usize, _xq: u64, y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> {
                    self.spy.op("gemvq", &[x], &[y]);
                    Ok(())
                }
                fn moe_gemv(&self, _ty: GgmlType, _rows: usize, _cols: usize, _w: u64, _stride: usize, _ids: u64, _k: usize, x: u64, _xs: usize, _xg: usize, y: u64, _pair: Option<(i64, i64)>, _xq: u64) -> anyhow::Result<()> {
                    self.spy.op("moe_gemv", &[x], &[y]);
                    Ok(())
                }
                fn dequant(&self, _w: &GpuTensor, _rows: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
                fn quant_xq(&self, _x: u64, _xs: usize, _n: usize, _nt: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
                fn rms_norm(&self, _x: u64, _xs: usize, _w: u64, _out: u64, _os: usize, _n: usize, _rows: usize, _eps: f32) -> anyhow::Result<()> { Ok(()) }
                fn rms_norm_q(&self, _x: u64, _xs: usize, _w: u64, _out: u64, _os: usize, _n: usize, _rows: usize, _eps: f32, _xq: u64, _res: u64) -> anyhow::Result<()> { Ok(()) }
                fn argmax_rows(&self, _x: u64, _n: usize, _rows: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
                fn l2_norm(&self, _x: u64, _n: usize, _p: usize, _s: usize, _rows: usize, _eps: f32) -> anyhow::Result<()> { Ok(()) }
                fn rope_pairs(&self, _x: u64, _s: usize, _h: usize, _p: usize, _nr: usize, _st: u64, _b: f32, _lo: usize, _hi: usize) -> anyhow::Result<()> { Ok(()) }
                fn rms_norm_rope_kv(&self, _x: u64, _xs: usize, _w: u64, _o: u64, _n: usize, _r: usize, _e: f32, _p: usize, _nr: usize, _st: u64, _b: f32, _v: u64, _kc: u64, _vc: u64) -> anyhow::Result<()> { Ok(()) }
                fn add(&self, x: u64, y: u64, _n: usize) -> anyhow::Result<()> {
                    self.spy.op("add", &[x, y], &[x]);
                    Ok(())
                }
                fn swiglu(&self, _g: u64, _u: u64, _n: usize) -> anyhow::Result<()> { Ok(()) }
                fn ssm_gates(&self, _b: u64, _g: u64, _d: u64, _a: u64, _n: usize, _nv: usize) -> anyhow::Result<()> { Ok(()) }
                fn conv_silu(&self, _q: u64, _s: u64, _w: u64, _y: u64, _ch: usize, _kw: usize, _nn: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
                fn deltanet(&self, _y: u64, _s: u64, _b: u64, _g: u64, _d: u64, _a: u64, _o: u64, _nk: usize, _nv: usize, _i: bool, _dk: usize, _dv: usize, _sc: f32, _t: usize, _ych: usize, _snap: u64, _nsnap: usize) -> anyhow::Result<()> { Ok(()) }
                fn conv_seq(&self, _q: u64, _s: u64, _w: u64, _y: u64, _c: usize, _k: usize, _t: usize, _snap: u64, _ns: usize) -> anyhow::Result<()> { Ok(()) }
                fn dflash2_conv(&self, _x: u64, _dw: u64, _b: u64, _o: u64, _h: usize, _gs: usize, _k: usize, _t: usize, _p: usize) -> anyhow::Result<()> { Ok(()) }
                fn attn_prefill_m(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _o: u64, _st: u64, _t: usize, _nh: usize, _nkv: usize, _hd: usize, _sc: f32, _qm: u64, _mw: usize, _sink: u64, _win: usize) -> anyhow::Result<()> { Ok(()) }
                fn moe_combine_seq(&self, _x: u64, _ye: u64, _wt: u64, _inv: u64, _k: usize, _sh: u64, _sg: u64, _n: usize, _t: usize) -> anyhow::Result<()> { Ok(()) }
                fn norm_gate(&self, _o: u64, _w: u64, _z: u64, _n: usize, _h: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
                fn kv_store(&self, _k: u64, _v: u64, _kc: u64, _vc: u64, _n: usize, _t: usize, _st: u64, _hd: usize) -> anyhow::Result<()> { Ok(()) }
                fn attn_decode_gq(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _o: u64, _p: u64, _st: u64, _nh: usize, _nkv: usize, _hd: usize, _sc: f32, _gq: i32, _nt: usize, _sink: u64, _win: usize) -> anyhow::Result<()> { Ok(()) }
                fn router_topk(&self, _p: u64, _n: usize, _k: usize, _es: f32, _ids: u64, _wt: u64, _t: usize, _sig: bool) -> anyhow::Result<()> { Ok(()) }
                fn moe_route(&self, _p: u64, _n: usize, _k: usize, _es: f32, _tbl: u64, _ids: u64, _wt: u64, _sl: u64, _wh: u64, _h: u64, _mb: u64, _nh: usize, _ho: usize, _st: u64, _t: usize, _pid: u64, _sig: bool, _hid: u64, _hmin: i32) -> anyhow::Result<()> { Ok(()) }
                fn moe_combine(&self, _x: u64, _ye: u64, _w: u64, _k: usize, _sh: u64, _sg: u64, _mb: u64, _yo: usize, _st: u64, _sl: u64, _n: usize, _t: usize) -> anyhow::Result<()> { Ok(()) }
                fn nemo_route(&self, p: u64, bias: u64, ids: u64, wts: u64, inv: u64, _n: usize, _k: usize, _norm: bool, _scale: f32, _t: usize) -> anyhow::Result<()> {
                    self.spy.op("nemo_route", &[p, bias], &[ids, wts, inv]);
                    Ok(())
                }
                fn relu_sqr(&self, x: u64, _n: usize, _lim: f32) -> anyhow::Result<()> {
                    self.spy.op("relu_sqr", &[x], &[x]);
                    Ok(())
                }
            };
        }

        impl Backend for SpyBackend { spy_backend_methods!(); }
        impl Backend for NoFuseSpy {
            spy_backend_methods!();
            // Emulates a Vulkan backend that declined the fused gemvn_relu_sqr fast path.
            fn gemvn_relu_sqr(&self, _w: &GpuTensor, _x: u64, _xs: usize, _y: u64, _ys: usize, _nt: usize, _lim: f32) -> anyhow::Result<bool> { Ok(false) }
        }

        fn empty() -> Buf { Buf::new(0, 0, ()) }
        fn spy_part(be: Box<dyn Backend>) -> Part {
            let ts = [0x100u64, 0x200, 0x300, 0x400, 0x500, 0x600, 0x700, 0x800].into_iter()
                .map(|a| GpuTensor::new(GgmlType::F32, 2, 2, Buf::new(a, 64, ()))).collect();
            Part { index: 0, be, ts, x: empty(), y: empty(), stage: empty(), bytes: 0, budget: 0, room: 0, device: 0,
                hits: 0, fills: 0, scr: Mutex::new(empty()), slots: Mutex::new(empty()), host_stage: Mutex::new(None),
                free_ts: Default::default(), arena: vec![], dense: None }
        }

        fn call_prefill(backend: Box<dyn Backend>) -> Option<crate::deepseek::mat::dev::NemoJob> {
            let data = [0u8; 64];
            let mat = |gpu: u32| Mat { data: &data, ty: GgmlType::F32, rows: 2, cols: 2, cpu: false, gpu: Some(gpu), scale: 1.0 };
            let (gate, lat, up_sh, down_sh) = (mat(0), mat(1), mat(2), mat(3));
            let d = Dev { parts: vec![spy_part(backend)], ..Default::default() };
            crate::nemochonk::forward::with_test_fast(true, || d.nemo_moe_chunk_proj_route_dev(
                &gate, &lat, &up_sh, &down_sh, 0x9000, 0xA000, 2, 16.0, 0xB000, 2, true, 1.0, 2, None, 0, 0))
        }

        #[test]
        fn nemo_moe_chunk_fallback_orders_shared_relu_before_down_gemm() {
            let spy = SpyCore::new();
            let job = call_prefill(Box::new(NoFuseSpy { spy: spy.clone() }));
            assert!(job.is_some(), "mock prefill must reach the stage-1 result");
            let events = spy.snapshot();
            assert_eq!(unordered_hazard(&events), None, "fallback relu_sqr and shared down GEMM raced within a batch");
            let names: Vec<&str> = events.iter().filter_map(|e| match e {
                SpyEvent::Op { name, .. } => Some(*name), _ => None,
            }).collect();
            assert!(names.contains(&"relu_sqr") && names.contains(&"gemm_dense"), "both dependent dispatches must have run");
        }

        #[test]
        fn nemo_moe_chunk_fused_wrapper_orders_its_own_relu() {
            let spy = SpyCore::new();
            let job = call_prefill(Box::new(SpyBackend { spy: spy.clone() }));
            assert!(job.is_some());
            let events = spy.snapshot();
            assert_eq!(unordered_hazard(&events), None, "default gemvn_relu_sqr fallback raced inside the batch");
            assert!(events.iter().any(|e| matches!(e, SpyEvent::Order)), "fallback must order gemvn before relu_sqr");
        }

        #[test]
        fn nemo_moe_decode_fallback_wrappers_stay_ordered_in_batches() {
            let spy = SpyCore::new();
            let data = [0u8; 64];
            let mat = |gpu: u32| Mat { data: &data, ty: GgmlType::F32, rows: 2, cols: 2, cpu: true, gpu: Some(gpu), scale: 1.0 };
            let (gate, lat, up_sh, down_sh, lat_up) = (mat(0), mat(1), mat(2), mat(3), mat(4));
            let up_data = [0u8; 64];
            let down_data = [0u8; 64];
            let up = Mat { data: &up_data, ty: GgmlType::F32, rows: 4, cols: 2, cpu: true, gpu: Some(5), scale: 1.0 };
            let down = Mat { data: &down_data, ty: GgmlType::F32, rows: 4, cols: 2, cpu: true, gpu: Some(6), scale: 1.0 };
            let mut d = Dev { parts: vec![spy_part(Box::new(SpyBackend { spy: spy.clone() }))], ..Default::default() };
            d.nemo_bulk.insert(up.data.as_ptr() as usize, (Buf::new(0x3000, 64, ()), 0x5000, 128, false, false));
            d.nemo_bulk.insert(down.data.as_ptr() as usize, (Buf::new(0x3100, 64, ()), 0x6000, 128, false, false));
            let out = crate::nemochonk::forward::with_test_fast(true, || d.nemo_moe_dev(
                &up, &down, &gate, &lat, &up_sh, &down_sh, &lat_up,
                0x9000, 0xA000, 0xB000, 0xC000, 2, 2, true, 1.0, 16.0, 1e-5));
            assert!(out.is_some(), "mock decode MoE must reach the finish");
            let events = spy.snapshot();
            assert_eq!(unordered_hazard(&events), None, "decode fallback relu/add wrappers raced inside a batch");
            let names: Vec<&str> = events.iter().filter_map(|e| match e {
                SpyEvent::Op { name, .. } => Some(*name), _ => None,
            }).collect();
            assert!(names.contains(&"relu_sqr") && names.contains(&"moe_gemv"), "decode fallback dispatches must have run");
        }

        #[test]
        fn fallback_relu_and_add_wrappers_order_their_dispatches_in_a_batch() {
            let spy = SpyCore::new();
            let be = SpyBackend { spy: spy.clone() };
            let w = GpuTensor::new(GgmlType::F32, 4, 8, Buf::new(0x100, 64, ()));
            be.batch(&mut || {
                be.gemv_relu(&w, 0x1000, 0x2000, 16.0)?;
                be.moe_gemv_unique_relu_soa(GgmlType::MXFP4, 4, 8, 0x3000, 128, 0x4000, 2, 0x5000, 8, 2, 0x6000, 16.0, false)?;
                be.gemvn_add(&w, 0x7000, 8, 0x8000, 4, 0x9000, 2)?;
                be.gemvn_relu_sqr(&w, 0xa000, 8, 0xb000, 4, 2, 16.0)?;
                Ok(())
            }).unwrap();
            let events = spy.snapshot();
            assert_eq!(unordered_hazard(&events), None, "a dependent wrapper dispatch read an earlier write in the batch");
            assert_eq!(events.iter().filter(|e| matches!(e, SpyEvent::Order)).count(), 4, "each fallback pair must issue order_dispatch");
            let names: Vec<&str> = events.iter().filter_map(|e| match e {
                SpyEvent::Op { name, .. } => Some(*name), _ => None,
            }).collect();
            assert_eq!(names, ["gemv", "relu_sqr", "moe_gemv", "relu_sqr", "gemvn", "add", "gemvn", "relu_sqr"]);
        }
    }
}
/// Matvecs of several matrices on one activation (xs = 0) or on consecutive slices x[i*xs..] (xs > 0); outputs concatenated.
/// One GPU round trip when the matrices share a GPU (staged experts included). Otherwise each runs on its own, as
/// `Mat::matvec`.
pub fn matvec_many(ms: &[Mat], x: &[f32], xs: usize) -> Vec<f32> {
    if let Some(y) = matvec_many_opt(ms, x, xs) { return y; }
    if xs > 0 && ms.len() > 1 {
        let slices: Vec<&[f32]> = (0..ms.len()).map(|i| &x[i * xs..i * xs + ms[i].cols]).collect();
        if let Some(y) = matvec_many_cpu(ms, &slices) { return y; }
    }
    let mut y = vec![0f32; ms.iter().map(|m| m.rows).sum()];
    if xs == 0 && ms.len() > 1 && std::env::var_os("STRATA_CPU_REF").is_none() {
        let mut int_ms: Vec<(usize, usize, Mat, usize, fn(&[u8], &[crate::cpu_moe::Q8K]) -> f32)> = Vec::new();
        let mut other: Vec<(usize, Mat)> = Vec::new();
        let (mut off, mut int_total) = (0, 0);
        for &m in ms {
            if m.gpu.is_none() && m.cols == x.len() && (m.cpu || m.rows >= 512) && m.cols % m.ty.block_elems() == 0
                && let Some(dot) = crate::cpu_moe::int_dot(m.ty)
            {
                let rb = m.ty.row_bytes(m.cols as u64);
                int_ms.push((int_total, off, m, rb, dot));
                int_total += m.rows;
            } else {
                other.push((off, m));
            }
            off += m.rows;
        }
        if int_ms.len() > 1 {
            let xq = crate::cpu_moe::quantize_q8k(x);
            let mut tmp = vec![0f32; int_total];
            tmp.par_chunks_mut(32).enumerate().for_each(|(c, ys)| {
                for (k, o) in ys.iter_mut().enumerate() {
                    let r = c * 32 + k;
                    let i = int_ms.partition_point(|(s, ..)| *s <= r) - 1;
                    let (s, _, m, rb, dot) = int_ms[i];
                    *o = dot(&m.data[(r - s) * rb..(r - s + 1) * rb], &xq) * m.scale;
                }
            });
            for (s, dst_off, m, ..) in &int_ms {
                y[*dst_off..*dst_off + m.rows].copy_from_slice(&tmp[*s..*s + m.rows]);
            }
            for (dst_off, m) in other {
                m.matvec(x, &mut y[dst_off..dst_off + m.rows]);
            }
            return y;
        }
    }
    let mut off = 0;
    for (i, m) in ms.iter().enumerate() {
        m.matvec(&x[i * xs..i * xs + m.cols], &mut y[off..off + m.rows]);
        off += m.rows;
    }
    y
}

/// Host integer dot of several matrices sharing ONE activation `x`, in a single `quantize_q8k` + single Rayon pass.
/// Supports mixed `GgmlType`s across `ms` as long as every matrix is host-only and has an integer dot kernel.
pub fn matvec_many_cpu_shared<'a>(ms: &[Mat<'a>], x: &[f32]) -> Option<Vec<f32>> {
    if ms.is_empty() || std::env::var_os("STRATA_CPU_REF").is_some() { return None; }
    let cols = x.len();
    let mut dots = Vec::with_capacity(ms.len());
    let mut starts = Vec::with_capacity(ms.len());
    let mut off = 0;
    for m in ms {
        if m.gpu.is_some() || m.cols != cols || (!m.cpu && m.rows < 512) || cols % m.ty.block_elems() != 0 {
            return None;
        }
        let dot = crate::cpu_moe::int_dot(m.ty)?;
        let rb = m.ty.row_bytes(cols as u64);
        starts.push((off, *m, rb));
        dots.push(dot);
        off += m.rows;
    }
    let xq = crate::cpu_moe::quantize_q8k(x);
    let mut y = vec![0f32; off];
    y.par_chunks_mut(32).enumerate().for_each(|(c, ys)| {
        for (k, o) in ys.iter_mut().enumerate() {
            let r = c * 32 + k;
            let i = starts.partition_point(|(s, ..)| *s <= r) - 1;
            let (s, m, rb) = starts[i];
            *o = dots[i](&m.data[(r - s) * rb..(r - s + 1) * rb], &xq) * m.scale;
        }
    });
    Some(y)
}

/// Host integer dot of several matrices, one activation each, in a single Rayon pass: the rows of all matrices, in
/// order. Supports mixed `GgmlType`s. None when a matrix is on the GPU or `Mat::matvec` would not take the integer dot.
pub fn matvec_many_cpu<'a>(ms: &[Mat<'a>], xs: &[&[f32]]) -> Option<Vec<f32>> {
    if ms.is_empty() || ms.len() != xs.len() || std::env::var_os("STRATA_CPU_REF").is_some() { return None; }
    let mut dots = Vec::with_capacity(ms.len());
    let mut starts = Vec::with_capacity(ms.len());
    let mut off = 0;
    for (m, x) in ms.iter().zip(xs) {
        if m.gpu.is_some() || m.cols != x.len() || (!m.cpu && m.rows < 512) || m.cols % m.ty.block_elems() != 0 {
            return None;
        }
        let dot = crate::cpu_moe::int_dot(m.ty)?;
        let rb = m.ty.row_bytes(m.cols as u64);
        starts.push((off, *m, rb));
        dots.push(dot);
        off += m.rows;
    }
    let xq: Vec<_> = xs.par_iter().map(|x| crate::cpu_moe::quantize_q8k(x)).collect();
    let mut y = vec![0f32; off];
    y.par_chunks_mut(32).enumerate().for_each(|(c, ys)| {
        for (k, o) in ys.iter_mut().enumerate() {
            let r = c * 32 + k;
            let i = starts.partition_point(|(s, ..)| *s <= r) - 1;
            let (s, m, rb) = starts[i];
            *o = dots[i](&m.data[(r - s) * rb..(r - s + 1) * rb], &xq[i]) * m.scale;
        }
    });
    Some(y)
}

/// The batched path of `matvec_many`, or None when the matrices cannot share one GPU batch (or batching is off).
pub fn matvec_many_opt(ms: &[Mat], x: &[f32], xs: usize) -> Option<Vec<f32>> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("STRATA_DS_BATCH").ok().as_deref() != Some("0")) { return None; }
    dev::get().and_then(|d| d.lock().unwrap().batch_mats(ms, x, xs))
}

/// `Dev::situ_experts`, or None where it does not apply.
/// `Dev::situ_chunk` on the open GPU path (None without one).
pub fn situ_chunk(gus: &[Mat], downs: &[Mat], gs: &[f32], pairs: &[Vec<(usize, usize, f32)>], x: &[f32], k: usize, beta: f32, lb: f32) -> Option<Vec<f32>> {
    dev::get().and_then(|d| d.lock().unwrap().situ_chunk(gus, downs, gs, pairs, x, k, beta, lb))
}
/// `Dev::swiglu_chunk` on the open GPU path (None without one).
pub fn swiglu_chunk(gates: &[Mat], ups: &[Mat], downs: &[Mat], pairs: &[Vec<(usize, usize, f32)>], x: &[f32], k: usize, lim: f32) -> Option<Vec<f32>> {
    dev::get().and_then(|d| d.lock().unwrap().swiglu_chunk(gates, ups, downs, pairs, x, k, lim))
}
/// `Dev::relu2_chunk` on the open GPU path (None without one).
pub fn relu2_chunk(ups: &[Mat], downs: &[Mat], pairs: &[Vec<(usize, usize, f32)>], x: &[f32], k: usize, lim: f32) -> Option<Vec<f32>> {
    dev::get().and_then(|d| d.lock().unwrap().relu2_chunk(ups, downs, pairs, x, k, lim))
}
pub fn situ_experts(gus: &[Mat], downs: &[Mat], gs: &[f32], x: &[f32], beta: f32, lb: f32) -> Option<Vec<f32>> {
    dev::get().and_then(|d| d.lock().unwrap().situ_experts(gus, downs, gs, x, beta, lb))
}
pub fn swiglu_experts(gs: &[Mat], us: &[Mat], downs: &[Mat], x: &[f32], nt: usize, lim: f32) -> Option<Vec<f32>> {
    dev::get()?.lock().unwrap().swiglu_experts(gs, us, downs, x, nt, lim)
}
pub fn situ_experts_split(gs: &[Mat], us: &[Mat], downs: &[Mat], x: &[f32], beta: f32, lb: f32) -> Option<Vec<f32>> {
    dev::get().and_then(|d| d.lock().unwrap().situ_experts_split(gs, us, downs, x, beta, lb))
}

/// W x[t] for each row of `xs` (all rows of one matrix). Batches on the GPU when the weight is resident.
pub fn matvec_rows(m: &Mat, xs: &[&[f32]]) -> Vec<f32> {
    // A host matrix does not take the device lock: its rows run while another thread holds the device.
    if let Some(y) = dev::get().filter(|_| m.gpu.is_some()).and_then(|d| d.lock().unwrap().rows(m, xs)) { return y; }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    if m.ty == GgmlType::MXFP4 && m.gpu.is_none() && m.int_dot().is_some()
        && let Some(y) = crate::cpu_moe::mxfp4::rows(m.data, m.rows, m.cols, m.scale, xs) { return y; }
    let (n, mut y) = (xs.len(), vec![0f32; xs.len() * m.rows]);
    // On the CPU each weight row is read once for all the activations: the dots of `matvec`, in another order.
    if let Some(dot) = m.int_dot().filter(|_| n > 1 && (m.gpu.is_none() || dev::get().is_none()) && xs.iter().all(|x| x.len() == m.cols)) {
        let rb = m.ty.row_bytes(m.cols as u64);
        let xq: Vec<_> = xs.par_iter().map(|x| crate::cpu_moe::quantize_q8k(x)).collect();
        let mut by_row = vec![0f32; m.rows * n];
        let dot4 = crate::cpu_moe::int_dot4(m.ty);
        let dot8 = if n >= 8 { crate::cpu_moe::int_dot8(m.ty) } else { None };
        let sc = m.scale;
        // Q6_K, Q3_K and Q2_K: the one-row 4-activation kernels win below 8 activations (measured at 4, DeepSeek-V3 shapes,
        // 12 threads: Q6_K 30.4 against 43.6 ms, Q2_K 16.0 against 22.5 ms).
        let x8 = m.rows % 8 == 0 && match m.ty { GgmlType::Q4K | GgmlType::Q8_0 => true, GgmlType::Q6K | GgmlType::Q3K | GgmlType::Q2K => n >= 8, _ => false };
        by_row.par_chunks_mut(32 * n).enumerate().for_each(|(c, o)| {
            if x8 && crate::cpu_moe::rows_x8(m.ty, &m.data[c * 32 * rb..][..o.len() / n * rb], rb, &xq, sc, o) { return; }
            for (k, o) in o.chunks_exact_mut(n).enumerate() {
                let w = &m.data[(c * 32 + k) * rb..(c * 32 + k + 1) * rb];
                let mut t = 0;
                if let Some(dot8) = dot8 {
                    while t + 8 <= n {
                        let v = dot8(w, std::array::from_fn(|j| xq[t + j].as_slice()));
                        for j in 0..8 { o[t + j] = v[j] * sc; }
                        t += 8;
                    }
                }
                if let Some(dot4) = dot4 {
                    while t + 4 <= n {
                        let v4 = dot4(w, [&xq[t], &xq[t + 1], &xq[t + 2], &xq[t + 3]]);
                        for j in 0..4 { o[t + j] = v4[j] * sc; }
                        t += 4;
                    }
                }
                // Short expert batches frequently end in two or three rows. Decode the
                // IQ grid once and discard the padded lanes.
                if n - t >= 2 && matches!(m.ty, GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ2S)
                    && let Some(dot4) = dot4 {
                    let v = dot4(w, std::array::from_fn(|j| xq[(t + j).min(n - 1)].as_slice()));
                    for j in 0..n - t { o[t + j] = v[j] * sc; }
                } else {
                    for j in t..n { o[j] = dot(w, &xq[j]) * sc; }
                }
            }
        });
        y.par_chunks_mut(m.rows).enumerate().for_each(|(t, y)| {
            for (r, v) in y.iter_mut().enumerate() { *v = by_row[r * n + t]; }
        });
        return y;
    }
    for (i, x) in xs.iter().enumerate() {
        m.matvec(x, &mut y[i * m.rows..(i + 1) * m.rows]);
    }
    y
}

/// `matvec_rows` of several matrices on one chunk of `n` tokens: matrix i reads input set `ms[i].1` of `x` (set after
/// set, a row a token). Outputs concatenated. On the GPU the sets go up once and the outputs come back in one copy.
pub fn matvec_rows_sets(ms: &[(Mat, usize)], x: &[f32], n: usize) -> Vec<f32> {
    if let Some(y) = dev::get().filter(|_| ms.iter().all(|m| m.0.gpu.is_some())).and_then(|d| d.lock().unwrap().rows_sets(ms, x, n, false)) { return y; }
    let w = n * ms[0].0.cols;
    ms.iter().flat_map(|(m, j)| matvec_rows(m, &x[j * w..(j + 1) * w].chunks_exact(m.cols).collect::<Vec<_>>())).collect()
}

/// `matvec_rows` for several matrices: job i runs its matrix on its own `n` rows of `x` (after job i-1's rows);
/// outputs concatenated. On the GPU each run of jobs that fits the scratch buffers is one round trip.
pub fn matvec_rows_many(jobs: &[(Mat, usize)], x: &[f32]) -> Vec<f32> {
    let size = |j: &(Mat, usize)| (j.1 * j.0.cols, j.1 * j.0.rows);
    let mut y = Vec::with_capacity(jobs.iter().map(|j| size(j).1).sum());
    let (mut i, mut at) = (0, 0);
    while i < jobs.len() {
        let (mut j, mut nx, mut ny) = (i + 1, size(&jobs[i]).0, size(&jobs[i]).1);
        while j < jobs.len() && nx + size(&jobs[j]).0 <= dev::SCRATCH && ny + size(&jobs[j]).1 <= dev::SCRATCH {
            nx += size(&jobs[j]).0;
            ny += size(&jobs[j]).1;
            j += 1;
        }
        match dev::get().and_then(|d| d.lock().unwrap().rows_many(&jobs[i..j], &x[at..at + nx])) {
            Some(r) => y.extend(r),
            None => {
                let mut o = at;
                for (m, n) in &jobs[i..j] {
                    y.extend(matvec_rows(m, &x[o..o + n * m.cols].chunks_exact(m.cols).collect::<Vec<_>>()));
                    o += n * m.cols;
                }
            }
        }
        (i, at) = (j, at + nx);
    }
    y
}
/// Expert cache lookups since the last PROF print: [hit, miss].
/// GPU readbacks (each one waits for the queue): the round trips STRATA_DS_PROF reports.
pub static RELU2_T: [std::sync::atomic::AtomicU64; 3] = [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];
pub static TRIPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn trip() { TRIPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed); }
pub static EX_LOOKUPS: [std::sync::atomic::AtomicU64; 2] = [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];
pub fn gpu_bytes() -> usize { dev::get().map_or(0, |d| d.lock().unwrap().bytes()) }
/// Expert-budget bytes not yet used (0 without a GPU).
pub fn budget_left() -> usize { dev::get().map_or(0, |d| d.lock().unwrap().budget_left()) }
/// Page-lock `data` (a range of the mapped model file) for the first GPU's DMA (`Backend::pin_host`), so staged
/// copies from it skip the pinned ring. False without a GPU or when the backend cannot.
pub fn pin_host(data: &[u8]) -> bool {
    dev::get().is_some_and(|d| d.lock().unwrap().parts.first().is_some_and(|p| p.be.pin_host(data).unwrap_or(false)))
}
pub(super) fn plan_deepseek(groups: &[(usize, usize, Option<usize>)]) {
    if let Some(d) = dev::get() { d.lock().unwrap().plan_deepseek(groups); }
}

/// (backend, resident expert slots, bytes of all uploaded weights) when the GPU path is open.
pub fn dev_info() -> Option<(&'static str, usize, usize)> {
    dev::get().map(|d| d.lock().unwrap().info())
}
/// `Dev::attn_rows` on the open GPU path (None without one).
pub fn attn_rows(q: &[f32], k: &[u16], v: &[u16], base: usize, nt: usize, nh: usize, nkv: usize, hd: usize, win: usize) -> Option<Vec<f32>> {
    dev::get().and_then(|d| d.lock().unwrap().attn_rows(q, k, v, base, nt, nh, nkv, hd, win))
}
/// `Dev::attn_sel` on the first GPU. None without a GPU or when the backend has no such kernel.
pub fn attn_sel(q: &[f32], k: &[u16], v: &[u16], idx: &[u32], cnt: &[i32], nt: usize, nh: usize, nkv: usize, hd: usize) -> Option<Vec<f32>> {
    dev::get().and_then(|d| d.lock().unwrap().attn_sel(q, k, v, idx, cnt, nt, nh, nkv, hd))
}
/// `Dev::mla_attn` on the first GPU. None without a GPU or when the backend has no such kernel.
/// `Dev::gdn_scan` on the first GPU. None without a GPU.
pub fn gdn_scan(qkv: &[f32], beta: &[f32], alpha: &[f32], w: &[f32], dtb: &[f32], a: &[f32], conv: &mut [f32], s: &mut [f32], nk: usize, dk: usize, dv: usize, eps: f32) -> Option<Vec<f32>> {
    dev::get().and_then(|d| d.lock().unwrap().gdn_scan(qkv, beta, alpha, w, dtb, a, conv, s, nk, dk, dv, eps))
}
/// `Dev::idx_score` on the first GPU. None without a GPU or when the backend has no such kernel.
pub fn idx_score(key: usize, new: usize, ik: &[f32], q: &[f32], w: &[f32], nh: usize, hd: usize) -> Option<Vec<f32>> {
    dev::get().and_then(|d| d.lock().unwrap().idx_score(key, new, ik, q, w, nh, hd))
}
#[allow(clippy::too_many_arguments)]
pub fn gdn_prompt(key: usize, fresh: bool, back: bool, ms: &[Mat; 5], x: &[f32], w: &[f32], dtb: &[f32], a: &[f32], norm: &[f32], conv: &mut [f32], s: &mut [f32], nk: usize, dk: usize, eps: f32) -> Option<Vec<f32>> {
    dev::get()?.lock().unwrap().gdn_prompt(key, fresh, back, ms, x, w, dtb, a, norm, conv, s, nk, dk, eps)
}
pub fn gdn_rollback(key: usize, n: usize) -> bool {
    dev::get().is_some_and(|d| d.lock().unwrap().gdn_rollback(key, n))
}
pub fn gdn_fetch(key: usize, conv: &mut [f32], s: &mut [f32]) -> bool {
    dev::get().is_some_and(|d| d.lock().unwrap().gdn_fetch(key, conv, s))
}
pub fn mla_prompt(key: usize, new: usize, q: &[f32], kc: &[u16], sel: Option<(&[u32], usize)>, cnt: &[i32], kb: &[Mat], vb: &[Mat], hd: usize, scale: f32) -> Option<Vec<f32>> {
    dev::get()?.lock().unwrap().mla_prompt(key, new, q, kc, sel, cnt, kb, vb, hd, scale)
}
pub fn mla_attn(key: usize, new: usize, q: &[f32], kc: &[u16], sel: Option<(&[u32], usize)>, cnt: &[i32], nh: usize, hd: usize, vd: usize) -> Option<Vec<f32>> {
    dev::get().and_then(|d| d.lock().unwrap().mla_attn(key, new, q, kc, sel, cnt, nh, hd, vd))
}
/// `Dev::mla_attn_on` on the open GPU path.
pub fn mla_attn_on(d: usize, key: usize, new: usize, q: &[f32], kc: &[u16], sel: Option<(&[u32], usize)>, cnt: &[i32], nh: usize, hd: usize, vd: usize) -> Option<Vec<f32>> {
    dev::get().and_then(|g| g.lock().unwrap().mla_attn_on(d, key, new, q, kc, sel, cnt, nh, hd, vd))
}
/// `Dev::ds_attn_on` on the open GPU path.
/// The shapes come from the GGUF: launch only when they agree (`chain_ok`), else None and the CPU path runs.
pub fn ds_attn_on(d: usize, key: usize, new: usize, kc: &[u16], idx: &[u32], qr: &[f32], wq_b: &Mat, wo_a: &[Mat], wo_b: &Mat, cs: &[f32], nh: usize, hd: usize, w: usize, vd: usize, scale: f32) -> Option<Vec<f32>> {
    let sh = |m: &Mat| (m.rows, m.cols);
    if !chain_ok(nh, hd, w, vd, cs.len(), qr.len(), sh(wq_b), &wo_a.iter().map(sh).collect::<Vec<_>>(), sh(wo_b), kc.len(), idx) { return None; }
    dev::get().and_then(|g| g.lock().unwrap().ds_attn_on(d, key, new, kc, idx, qr, wq_b, wo_a, wo_b, cs, nh, w, vd, scale))
}
/// Whether the shapes of `ds_attn_on` are ones its kernels index safely: (rows, cols) of wq_b, each wo_a group and
/// wo_b; `n_rot` rope dims (even, at most `hd`); key rows of `w` = at least `vd` + `nh` halves, `vd` >= `hd`; every
/// `idx` a row of `kc_len` halves.
pub fn chain_ok(nh: usize, hd: usize, w: usize, vd: usize, n_rot: usize, qr: usize, wq_b: (usize, usize), wo_a: &[(usize, usize)],
                wo_b: (usize, usize), kc_len: usize, idx: &[u32]) -> bool {
    let og = wo_a.len();
    if nh == 0 || hd == 0 || og == 0 || n_rot > hd || n_rot % 2 != 0 || hd > vd || vd + nh > w || (nh * hd) % og != 0 { return false; }
    let (gsz, r) = (nh * hd / og, wo_a[0].0);
    wq_b == (nh * hd, qr) && wo_a.iter().all(|&g| g == (r, gsz)) && wo_b.1 == og * r && !idx.is_empty()
        && kc_len % w == 0 && idx.iter().all(|&i| (i as usize) < kc_len / w)
}
/// `Dev::pick`: move the plain weights on to the next GPU unless `len` more bytes fit on the current one (a whole
/// layer before loading it, so its matrices share a GPU).
pub fn dev_pick(len: usize) { if let Some(d) = dev::get() { d.lock().unwrap().pick(len); } }
/// `dev::free`, for a server that changes models.
pub fn dev_free() { dev::free() }
/// `dev::set_margin`: the VRAM each device keeps free beyond the weight budget (`--vram-margin`, in bytes, in
/// `--device` order).
pub fn dev_set_margin(margins: &[usize]) { dev::set_margin(margins) }
/// `dev::set_margin` from a per-device margin list (`--vram-margin`, MB), for every model on the `deepseek::mat` path.
pub fn dev_set_margin_mb(margins: &[usize]) { dev::set_margin(&margins.iter().map(|mb| mb << 20).collect::<Vec<_>>()) }
/// The largest per-device `--vram-margin`, for the buffers a forward allocates after the weight budget (Inkling 2's
/// expert pool leaves that much free on GPU 0).
pub fn dev_margin() -> usize { dev::max_margin() }
/// `dev::set_reserve`: VRAM in bytes each device keeps free beyond the weight budget and the margin, for the buffers
/// allocated after the budget fills (K/V, state, prompt scratch). Set before the GPUs open; 0 (the default) leaves
/// the budget as the fraction alone sizes it.
pub fn dev_set_reserve(bytes: usize) { dev::set_reserve(bytes) }
/// `dev::set_reserve_split`: full reserve for unified memory and the device-only reserve for non-unified (discrete)
/// VRAM budgets, for architectures whose reserve includes host-only terms (NemoChonk).
pub fn dev_set_reserve_split(full: usize, device_only: usize) { dev::set_reserve_split(full, device_only) }
/// The reserve an architecture needs from `--ctx` and its prefill chunk, in bytes: the buffers that the weight budget
/// does not cover (K/V, state, prompt scratch), as a `fixed + per_chunk_token * chunk + per_ctx_token * ctx` form.
/// Gemma 4, Kolibri and Raon have measured constants; the others return 0 until a model is at hand to measure on.
pub fn reserve_for(arch: &str, ctx: usize, chunk: usize) -> usize {
    // Measured as the process's own VRAM (DRM fdinfo) less a full weight budget, on Vulkan, with about a quarter on
    // top. The other architectures have no model to measure on yet and keep 0, which is the
    // fraction's room alone.
    const KIB: usize = 1 << 10;
    const MIB: usize = 1 << 20;
    let (fixed, per_chunk_token, per_ctx_token): (usize, usize, usize) = match arch {
        // 83 MiB at chunk 256, 134 MiB at chunk 1024; the same at 2k, 8k and 16k tokens (K/V lives on the host).
        "gemma4" => (80 * MIB, 80 * KIB, 0),
        "glm5-next" => (0, 0, 0),
        "deepseek41" => (0, 0, 0),
        crate::hy4::ARCH => (0, 0, 0),
        // 332 MiB at --ctx 8192, 370 MiB at --ctx 16384, both at its default chunk of 1024. A larger chunk used less
        // VRAM (a step moved to the CPU), so no chunk term is measured: the fixed part covers the default chunk.
        crate::kolibri::ARCH => (370 * MIB, 0, 6 * KIB),
        crate::gigachat4::ARCH => (0, 0, 0),
        // 104 MiB at chunk 256, 174 MiB at chunk 1024; the same at 2k and 8k tokens.
        crate::raon::ARCH => (100 * MIB, 116 * KIB, 0),
        // Inkling 2 keeps its own reserve in `inkling2::forward` (the pool floor); this one stays 0.
        _ => (0, 0, 0),
    };
    if arch == crate::nemochonk::ARCH {
        // NemoChonk's reserve is a full NemoConfig-shaped formula (target K/V + host fallback,
        // recurrent state, verify snapshots, sparse/attention/prefill scratch, draft, staging and
        // headroom), so it cannot be expressed as the three linear constants above. The model path
        // computes it from the actual GGUF config; this string fallback uses the target shape.
        return crate::nemochonk::memory::reserve_for_ctx(ctx, chunk);
    }
    fixed + per_chunk_token * chunk + per_ctx_token * ctx
}
/// The first GPU's backend, device name and (used, total) bytes of memory, for the server's side panel.
pub fn dev_stats() -> Option<(&'static str, String, Option<(u64, u64)>)> {
    dev::get().map(|d| { let b = &d.lock().unwrap().parts[0].be; (b.name(), b.device(), b.mem_info().ok().map(|(f, t)| ((t - f) as u64, t as u64))) })
}

/// Row-major weight: `rows` rows of `cols` elements (ggml dims[0] = cols, dims[1] = rows).
/// A 3-D expert tensor is addressed with `expert(e)`.
#[derive(Clone, Copy)]
pub struct Mat<'a> {
    pub data: &'a [u8],
    pub ty: GgmlType,
    pub rows: usize,
    pub cols: usize,
    /// Routed-expert tensor: llama.cpp runs these on the CPU (Q8_K activations); the rest runs on CUDA (Q8_1 blocks of 32).
    pub cpu: bool,
    /// Index of the VRAM copy (STRATA_DS_GPU).
    pub gpu: Option<u32>,
    /// Multiplier of every value: the scalar F32 `<stem>.scale` of the file, else 1. A per-expert `.scale` (one value
    /// per expert) is not read here: the forward that owns the experts applies it (`inkling2::forward`).
    pub scale: f32,
}

impl<'a> Mat<'a> {
    pub fn load(g: &'a Gguf, name: &str) -> anyhow::Result<Self> {
        let t: &TensorInfo = g.tensors.get(name).ok_or_else(|| anyhow::anyhow!("missing tensor {name}"))?;
        let ty = GgmlType::from_u32(t.ty)?;
        let cols = t.dims[0] as usize;
        let rows = t.dims[1..].iter().product::<u64>() as usize;
        let cpu = name.contains("_exps");
        let data = g.bytes(t);
        let scale = name.strip_suffix(".weight").and_then(|stem| g.tensors.get(&format!("{stem}.scale")))
            .filter(|st| st.ty == 0).and_then(|st| g.bytes(st).try_into().ok()).map_or(1.0, f32::from_le_bytes);
        let gpu = if cpu || !crate::gguf::is_matrix(&t.dims) { None } else { dev::get().and_then(|d| d.lock().unwrap().upload(data, ty, rows, cols, scale)) };
        Ok(Mat { data, ty, rows, cols, cpu, gpu, scale })
    }

    /// Load a tensor strictly on the host mmap (never uploaded to VRAM, e.g. `token_embd.weight` read only via `row_into`).
    pub fn load_host(g: &'a Gguf, name: &str) -> anyhow::Result<Self> {
        let t: &TensorInfo = g.tensors.get(name).ok_or_else(|| anyhow::anyhow!("missing tensor {name}"))?;
        let ty = GgmlType::from_u32(t.ty)?;
        let cols = t.dims[0] as usize;
        let rows = t.dims[1..].iter().product::<u64>() as usize;
        let cpu = name.contains("_exps");
        let data = g.bytes(t);
        let scale = name.strip_suffix(".weight").and_then(|stem| g.tensors.get(&format!("{stem}.scale")))
            .filter(|st| st.ty == 0).and_then(|st| g.bytes(st).try_into().ok()).map_or(1.0, f32::from_le_bytes);
        Ok(Mat { data, ty, rows, cols, cpu, gpu: None, scale })
    }

    /// Like `load` for a matrix used as `n` row groups (grouped output projection): each group gets its own VRAM copy.
    pub fn load_groups(g: &'a Gguf, name: &str, n: usize) -> anyhow::Result<Self> {
        // From the host: `load` would upload the whole matrix too, a second copy no one reads.
        let mut m = Self::load_host(g, name)?;
        if let Some(d) = dev::get() {
            let (gr, rb) = (m.rows / n, m.ty.row_bytes(m.cols as u64));
            let mut d = d.lock().unwrap();
            let gpu = d.pick(m.data.len());  // the groups get consecutive ids on one GPU
            let ids: Vec<_> = (0..n).map(|i| d.upload_on(gpu, &m.data[i * gr * rb..(i + 1) * gr * rb], m.ty, gr, m.cols, m.scale)).collect();
            if ids.iter().all(|i| i.is_some()) { m.gpu = ids[0]; }
        }
        Ok(m)
    }

    /// Row group `i` of `n` (see `load_groups`).
    pub fn group(&self, i: usize, n: usize) -> Mat<'a> {
        let rows = self.rows / n;
        let sz = rows * self.ty.row_bytes(self.cols as u64);
        Mat { data: &self.data[i * sz..(i + 1) * sz], rows, gpu: self.gpu.map(|b| b + i as u32), ..*self }
    }

    /// Slice of a [cols, rows, n_expert] tensor for expert e.
    pub fn expert(&self, e: usize, n_expert: usize) -> Mat<'a> {
        self.expert_opt(e, n_expert, true)
    }

    /// `expert` that never overwrites a VRAM slot when `evict` is false: an expert that is not resident and has no
    /// free room comes back host-only, for the CPU.
    pub fn expert_opt(&self, e: usize, n_expert: usize, evict: bool) -> Mat<'a> {
        self.expert_opt_in(e, n_expert, evict, self, 0)
    }

    /// `expert_opt` where the GPU is chosen per `key` (a layer's gate_up tensor) instead of per tensor, so the gate_up
    /// and down experts of a layer share a GPU: `extra` is the bytes of the other tensors of the group.
    pub fn expert_opt_in(&self, e: usize, n_expert: usize, evict: bool, key: &Mat<'a>, extra: usize) -> Mat<'a> {
        let mut m = self.expert_host(e, n_expert);
        let group = (key.data.as_ptr() as usize, key.data.len() + extra);
        m.gpu = dev::get().and_then(|d| d.lock().unwrap().expert_grouped(group, m.data, m.ty, m.rows, m.cols, m.scale, evict));
        m
    }

    /// This matrix copied to the GPU for each use (no VRAM cache slot). Unchanged without a GPU.
    pub fn staged(mut self) -> Self {
        if dev::get().is_some() { self.gpu = Some(dev::STAGED); }
        self
    }

    /// Expert e read from the mapped file, without a VRAM cache lookup.
    pub fn expert_host(&self, e: usize, n_expert: usize) -> Mat<'a> {
        let rows = self.rows / n_expert;
        let sz = rows * self.ty.row_bytes(self.cols as u64);
        Mat { data: &self.data[e * sz..(e + 1) * sz], ty: self.ty, rows, cols: self.cols, cpu: self.cpu, gpu: None, scale: self.scale }
    }

    /// Whether this matrix has no VRAM copy and must be read from the mapped file (CPU or staged expert).
    pub fn host_only(&self) -> bool { self.gpu.is_none() || self.gpu == Some(dev::STAGED) }

    /// Ask the kernel to read expert e's pages now (madvise WILLNEED), so all selected experts of a layer queue on the SSD together.
    /// One madvise reads at most one readahead window of its range (256 KB on the desktop, a quarter of a GigaChat 4
    /// expert matrix); the rest comes in a page fault at a time. `prefetch_expert_whole` asks for all of it.
    pub fn prefetch_expert(&self, e: usize, n_expert: usize) { self.prefetch(e, n_expert, false) }

    /// `prefetch_expert` of the whole matrix, in `weights::will_need` steps: a cold GigaChat 4 prompt chunk took 12.3
    /// to 13.4 s instead of 18.9 to 19.7. A decode step calls it too often for that (its decode lost 5%).
    pub fn prefetch_expert_whole(&self, e: usize, n_expert: usize) { self.prefetch(e, n_expert, true) }

    #[cfg(target_os = "linux")]
    fn prefetch(&self, e: usize, n_expert: usize, whole: bool) {
        // A model that fits in RAM is read into the page cache at start (`weights::preload`) and stays there: once
        // those reads are queued the call would only cost its page-table walk, about 4 us per expert matrix.
        if crate::weights::preloaded() { return; }
        let sz = self.rows / n_expert * self.ty.row_bytes(self.cols as u64);
        // An expert with a VRAM slot runs from there: its host pages are not needed, and reading them would push
        // other experts out of the page cache.
        if dev::get().is_some_and(|d| d.lock().unwrap().resident(&self.data[e * sz..])) { return; }
        let a = self.data[e * sz..].as_ptr() as usize;
        if whole { return crate::weights::will_need(a, sz); }
        unsafe extern "C" { fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32; }
        let start = a & !4095;
        unsafe { madvise(start as *mut std::ffi::c_void, a + sz - start, 3) };
    }
    /// No madvise outside Linux (the MSVC linker has no such symbol, issue #21): the pages are read when touched.
    #[cfg(not(target_os = "linux"))]
    fn prefetch(&self, _e: usize, _n_expert: usize, _whole: bool) {}

    pub fn row_into(&self, r: usize, out: &mut [f32]) {
        let rb = self.ty.row_bytes(self.cols as u64);
        dequant_row(self.ty, &self.data[r * rb..(r + 1) * rb], out);
        if self.scale != 1.0 {
            for v in out.iter_mut() { *v *= self.scale; }
        }
    }

    /// y = W x
    /// The integer dot of the CPU path, when this matrix uses it. Integer Q8_K dots are several times faster than
    /// dequantising each row, and match llama.cpp's CPU path. `STRATA_CPU_REF=1` keeps the f32 reference for
    /// debugging and exact old numerics.
    fn int_dot(&self) -> Option<fn(&[u8], &[crate::cpu_moe::Q8K]) -> f32> {
        if (self.cpu || self.rows >= 512) && std::env::var_os("STRATA_CPU_REF").is_none() && self.cols % self.ty.block_elems() == 0 {
            crate::cpu_moe::int_dot(self.ty)
        } else {
            None
        }
    }

    pub fn matvec(&self, x: &[f32], y: &mut [f32]) {
        assert_eq!(x.len(), self.cols);
        assert_eq!(y.len(), self.rows);
        if let (Some(i), Some(d)) = (self.gpu, dev::get()) {
            return d.lock().unwrap().gemv(i, x, y, (i == dev::STAGED).then_some((self.data, self.ty, self.rows, self.cols, self.scale)));
        }
        let rb = self.ty.row_bytes(self.cols as u64);
        let sc = self.scale;
        if let Some(dot) = self.int_dot() {
            let xq = crate::cpu_moe::quantize_q8k(x);
            y.par_chunks_mut(32).enumerate().for_each(|(c, ys)| {
                for (k, o) in ys.iter_mut().enumerate() {
                    let r = c * 32 + k;
                    *o = dot(&self.data[r * rb..(r + 1) * rb], &xq) * sc;
                }
            });
            return;
        }
        if self.ty == GgmlType::F32 {
            let calc = |(r, o): (usize, &mut f32)| {
                let bytes = &self.data[r * rb..(r + 1) * rb];
                let mut s = 0.0f32;
                for (chunk, &xv) in bytes.chunks_exact(4).zip(x) {
                    s += f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) * xv;
                }
                *o = s * sc;
            };
            if self.rows <= 64 {
                y.iter_mut().enumerate().for_each(calc);
            } else {
                y.par_iter_mut().enumerate().for_each(calc);
            }
            return;
        }
        let xq = q8_roundtrip(self.ty, self.cpu, x);
        let x = &xq[..];
        y.par_iter_mut().enumerate().for_each_init(
            || vec![0f32; self.cols],
            |tmp, (r, o)| {
                dequant_row(self.ty, &self.data[r * rb..(r + 1) * rb], tmp);
                *o = tmp.iter().zip(x).map(|(a, b)| a * b).sum::<f32>() * sc;
            },
        );
    }
}

/// ggml quantises the activation to Q8_K (k-quants, IQ1/IQ2) or Q8_0 (Q8_0, IQ4_NL) before a quantised dot.
/// Reproduce that rounding so the f32 reference tracks llama.cpp; other types see the activation unchanged.
fn q8_roundtrip(ty: GgmlType, cpu: bool, x: &[f32]) -> Vec<f32> {
    use GgmlType::*;
    let mut out = x.to_vec();
    match ty {
        Q5K | IQ1M | IQ2XXS | IQ2XS | IQ2S if cpu => {
            for b in out.chunks_exact_mut(256) {
                let (mut amax, mut max) = (0f32, 0f32);
                for &v in b.iter() {
                    if v.abs() > amax { amax = v.abs(); max = v; }
                }
                if amax == 0.0 { b.fill(0.0); continue; }
                let iscale = -127.0 / max;
                for v in b.iter_mut() { *v = (iscale * *v).round_ties_even().min(127.0) / iscale; }
            }
        }
        Q5K | IQ1M | IQ2XXS | IQ2XS | IQ2S | Q8_0 | IQ4NL => {
            for b in out.chunks_exact_mut(32) {
                let amax = b.iter().fold(0f32, |m, v| m.max(v.abs()));
                let d = amax / 127.0;
                if d == 0.0 { continue; }
                let dh = half::f16::from_f32(d).to_f32();
                for v in b.iter_mut() { *v = (*v / d).round() * dh; }
            }
        }
        _ => {}
    }
    out
}

/// Small F32/BF16 tensor fully dequantised.
pub fn vec_f32(g: &Gguf, name: &str) -> anyhow::Result<Vec<f32>> {
    let m = Mat::load(g, name)?;
    let mut v = vec![0f32; m.rows * m.cols];
    for r in 0..m.rows {
        m.row_into(r, &mut v[r * m.cols..(r + 1) * m.cols]);
    }
    Ok(v)
}

