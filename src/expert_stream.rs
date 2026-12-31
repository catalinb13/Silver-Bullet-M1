//! On-demand expert stream cache: exact byte-range reads from the model files into preallocated slab buffers by a
//! small reader pool, with SLRU-style admission and an in-flight byte budget. This is the backend-independent core for
//! inferrax-style partial expert loading; it does not touch a model or a GPU by itself.
//!
//! The caller gives each item a stable key, the layer it belongs to and the byte spans to read. `prefetch` reserves a
//! slab and queues the read, `lookup` returns a ready slab without blocking, and `wait` blocks until a pending read is
//! ready. Eviction happens only on ready entries; a queued or loading entry is never evicted, and a slab handed to a
//! caller is kept alive by its `Arc` even if the cache later drops that entry.

use anyhow::{bail, Context, Result};
use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

/// Smallest slab class. Expert payloads are much larger, but small tests and metadata ranges fit here.
const MIN_CLASS: usize = 4096;
/// Consecutive uses before a probationary entry is promoted to the protected segment.
const PROMOTE_HITS: u32 = 2;

/// One contiguous byte range of a model file.
#[derive(Clone)]
pub struct Span {
    pub file: Arc<File>,
    pub offset: u64,
    pub len: usize,
}

impl std::fmt::Debug for Span {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Span").field("offset", &self.offset).field("len", &self.len).finish()
    }
}

impl Span {
    pub fn new(file: Arc<File>, offset: u64, len: usize) -> Self { Self { file, offset, len } }
}

/// Byte range of a whole tensor in a model file, keyed by its host mapping base address.
#[derive(Clone)]
pub struct TensorSource {
    pub base: usize,
    pub len: usize,
    pub file: Arc<File>,
    pub offset: u64,
}

/// Maps slices of mapped model tensors back to exact file spans. A slice must lie inside one registered tensor.
#[derive(Default)]
pub struct StreamSources {
    tensors: Vec<TensorSource>,
}

impl StreamSources {
    pub fn new() -> Self { Self::default() }

    /// Register a whole tensor's host address range and its file offset. Duplicate registrations of the same
    /// range/file offset are ignored; overlapping different tensors are allowed but the latest base wins by lookup order.
    pub fn register(&mut self, data: &[u8], file: File, offset: u64) -> Result<()> {
        anyhow::ensure!(!data.is_empty(), "cannot register an empty stream tensor");
        let base = data.as_ptr() as usize;
        self.tensors.retain(|t| !(t.base == base && t.len == data.len() && t.offset == offset));
        self.tensors.push(TensorSource { base, len: data.len(), file: Arc::new(file), offset });
        self.tensors.sort_unstable_by_key(|t| t.base);
        Ok(())
    }

    pub fn is_empty(&self) -> bool { self.tensors.is_empty() }
    pub fn len(&self) -> usize { self.tensors.len() }

    /// Exact file span for any slice inside a registered tensor.
    pub fn spans_for(&self, data: &[u8]) -> Option<Vec<Span>> {
        if data.is_empty() { return None; }
        let p = data.as_ptr() as usize;
        let end = p.checked_add(data.len())?;
        let idx = self.tensors.partition_point(|t| t.base <= p).checked_sub(1)?;
        let t = &self.tensors[idx];
        let t_end = t.base.checked_add(t.len)?;
        if p < t.base || end > t_end { return None; }
        Some(vec![Span::new(Arc::clone(&t.file), t.offset.checked_add((p - t.base) as u64)?, data.len())])
    }
}

/// A slab buffer. Workers fill it before the cache publishes it ready; callers only read it through an `Arc` returned
/// after publication. The cache reuses a slab only after its `Arc` strong count is one, so a caller's reference keeps
/// the bytes valid until it drops it.
pub struct Slab {
    data: std::cell::UnsafeCell<Box<[u8]>>,
    class: usize,
}

// SAFETY: writes happen only in the reader worker that owns a freshly allocated or uniquely owned free slab, before
// the entry becomes Ready; after publication the slab is read-only. A free slab is reused only when its strong count is
// one, so no reader can hold it while a worker writes it again.
unsafe impl Send for Slab {}
unsafe impl Sync for Slab {}

impl std::fmt::Debug for Slab {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Slab").field("class", &self.class).finish()
    }
}

impl Slab {
    fn new(class: usize) -> Self { Self { data: std::cell::UnsafeCell::new(vec![0u8; class].into_boxed_slice()), class } }
    /// SAFETY: only the worker assigned to this slab's pending job may call this, and no reader may exist yet.
    unsafe fn write_mut(&self) -> &mut [u8] { unsafe { &mut *self.data.get() } }
    pub fn bytes(&self) -> &[u8] { unsafe { &*self.data.get() } }
    pub fn as_ptr(&self) -> *const u8 { self.bytes().as_ptr() }
    pub fn len(&self) -> usize { self.class }
    pub fn is_empty(&self) -> bool { self.class == 0 }
}

fn class_of(bytes: usize) -> usize { bytes.max(MIN_CLASS).next_power_of_two() }

/// What `prefetch` did for a key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Request {
    /// The key was already ready; its slab is available through `lookup`.
    Ready,
    /// A new read was queued.
    Queued,
    /// A read for the key is already queued or loading.
    AlreadyQueued,
    /// No room in the cache even after evicting every unpinned ready entry.
    Refused,
}

/// Snapshot of stream cache counters.
#[derive(Clone, Debug, Default)]
pub struct Stats {
    /// `prefetch` calls that queued a new read.
    pub requests: u64,
    /// `lookup`/`prefetch` calls that found a ready entry.
    pub ready_hits: u64,
    /// `prefetch` calls refused for lack of room.
    pub refused: u64,
    /// Payload bytes read from files by completed requests.
    pub bytes_read: u64,
    /// Read jobs that failed.
    pub read_errors: u64,
    /// Ready entries evicted to make room.
    pub evictions: u64,
    /// `wait` calls that returned a ready slab.
    pub waits: u64,
    /// Time spent blocked in `wait`, summed over all callers.
    pub wait_ns: u64,
    /// Slab capacity currently owned by the cache (entries plus free slabs).
    pub resident_bytes: usize,
    /// Entries in the cache (ready, queued and loading).
    pub entries: usize,
    /// Payload bytes of queued and loading reads.
    pub inflight_bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EntryState { Queued, Loading, Ready }

struct Entry {
    layer: usize,
    class: usize,
    slab: Arc<Slab>,
    state: EntryState,
    generation: u64,
    protected: bool,
    hits: u32,
    uses: u64,
    pins: u32,
}

struct State {
    budget: usize,
    max_inflight: usize,
    allocated: usize,
    inflight_bytes: usize,
    entries: HashMap<u64, Entry>,
    free: HashMap<usize, Vec<Arc<Slab>>>,
    pinned_layers: std::collections::HashSet<usize>,
    tick: u64,
    next_generation: u64,
    stats: Stats,
    last_error: Option<(u64, String)>,
}

struct Job {
    key: u64,
    generation: u64,
    spans: Vec<Span>,
    slab: Arc<Slab>,
    payload_bytes: usize,
}

struct Queue { jobs: VecDeque<Job>, stop: bool }

struct Inner {
    state: Mutex<State>,
    ready: Condvar,
    queue: Mutex<Queue>,
    work: Condvar,
}

fn touch(st: &mut State, key: u64) -> Option<Arc<Slab>> {
    let tick = st.tick;
    st.tick = st.tick.wrapping_add(1);
    let e = st.entries.get_mut(&key)?;
    if e.state != EntryState::Ready { return None; }
    e.uses = tick;
    e.hits = e.hits.saturating_add(1);
    if !e.protected && e.hits >= PROMOTE_HITS { e.protected = true; }
    Some(e.slab.clone())
}

fn evict_one(st: &mut State) -> bool {
    let candidate = st.entries.iter()
        .filter(|(_, e)| e.state == EntryState::Ready && e.pins == 0 && !st.pinned_layers.contains(&e.layer))
        .min_by(|(ka, a), (kb, b)| {
            (a.protected, a.uses, **ka).cmp(&(b.protected, b.uses, **kb))
        })
        .map(|(&k, _)| k);
    let Some(key) = candidate else { return false };
    let e = st.entries.remove(&key).unwrap();
    st.stats.evictions += 1;
    if Arc::strong_count(&e.slab) == 1 {
        st.free.entry(e.class).or_default().push(e.slab);
    } else {
        // A caller still holds this slab; it leaves the cache's accounting and frees when that caller drops it.
        st.allocated = st.allocated.saturating_sub(e.class);
    }
    true
}

fn drop_free(st: &mut State) -> bool {
    let Some(class) = st.free.iter().find_map(|(&c, v)| (!v.is_empty()).then_some(c)) else { return false };
    if let Some(slab) = st.free.get_mut(&class).and_then(Vec::pop) {
        st.allocated = st.allocated.saturating_sub(slab.class);
        true
    } else { false }
}

fn reserve_slab(st: &mut State, class: usize) -> Option<Arc<Slab>> {
    loop {
        if let Some(slab) = st.free.get_mut(&class).and_then(Vec::pop) {
            if Arc::strong_count(&slab) == 1 { return Some(slab); }
        }
        if st.allocated.saturating_add(class) <= st.budget {
            let slab = Arc::new(Slab::new(class));
            st.allocated += class;
            return Some(slab);
        }
        if drop_free(st) { continue; }
        if !evict_one(st) { return None; }
    }
}

impl State {
    fn new(budget: usize, max_inflight: usize) -> Self {
        Self {
            budget,
            max_inflight: max_inflight.max(budget.min(1)),
            allocated: 0,
            inflight_bytes: 0,
            entries: HashMap::new(),
            free: HashMap::new(),
            pinned_layers: std::collections::HashSet::new(),
            tick: 0,
            next_generation: 1,
            stats: Stats::default(),
            last_error: None,
        }
    }
}

/// A bounded slab cache with a background reader pool.
pub struct StreamCache {
    inner: Arc<Inner>,
    threads: usize,
    workers: Vec<std::thread::JoinHandle<()>>,
}

impl StreamCache {
    /// Cache with `budget` bytes of slab capacity (rounded up to power-of-two slab classes) and the default reader
    /// count (`STRATA_EXPERT_STREAM_THREADS`, else 4, clamped to 1..=32).
    pub fn new(budget: usize) -> Self {
        let threads = std::env::var("STRATA_EXPERT_STREAM_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(4usize).clamp(1, 32);
        Self::with_threads(budget, threads)
    }

    /// Cache with explicit worker count and `budget` bytes of slab capacity. In-flight payload bytes are capped at the
    /// same value unless [`StreamCache::with_inflight`] overrides it.
    pub fn with_threads(budget: usize, threads: usize) -> Self {
        Self::with_inflight(budget, threads, budget)
    }

    pub fn with_inflight(budget: usize, threads: usize, max_inflight: usize) -> Self {
        let threads = threads.max(1);
        let inner = Arc::new(Inner {
            state: Mutex::new(State::new(budget, max_inflight)),
            ready: Condvar::new(),
            queue: Mutex::new(Queue { jobs: VecDeque::new(), stop: false }),
            work: Condvar::new(),
        });
        let mut workers = Vec::with_capacity(threads);
        for i in 0..threads {
            let inner = Arc::clone(&inner);
            let handle = std::thread::Builder::new()
                .name(format!("strata-expert-stream-{i}"))
                .spawn(move || reader_loop(inner))
                .expect("spawn expert stream reader");
            workers.push(handle);
        }
        Self { inner, threads, workers }
    }

    pub fn threads(&self) -> usize { self.threads }

    /// Queue a read for `key` unless it is already ready or in flight. The spans are read in order into the slab.
    pub fn prefetch(&self, key: u64, layer: usize, spans: Vec<Span>) -> Result<Request> {
        let payload_bytes = spans.iter().try_fold(0usize, |a, s| a.checked_add(s.len).context("expert stream span overflow"))?;
        anyhow::ensure!(payload_bytes > 0, "expert stream request {key} has no bytes");
        let mut st = self.inner.state.lock().unwrap();
        if let Some(e) = st.entries.get(&key) {
            match e.state {
                EntryState::Ready => {
                    st.stats.ready_hits += 1;
                    touch(&mut st, key);
                    return Ok(Request::Ready);
                }
                EntryState::Queued | EntryState::Loading => return Ok(Request::AlreadyQueued),
            }
        }
        st.last_error = None;
        if st.inflight_bytes.saturating_add(payload_bytes) > st.max_inflight {
            st.stats.refused += 1;
            return Ok(Request::Refused);
        }
        let class = class_of(payload_bytes);
        let Some(slab) = reserve_slab(&mut st, class) else {
            st.stats.refused += 1;
            return Ok(Request::Refused);
        };
        let generation = st.next_generation;
        st.next_generation = st.next_generation.wrapping_add(1).max(1);
        let tick = st.tick;
        st.tick = st.tick.wrapping_add(1);
        st.inflight_bytes += payload_bytes;
        st.entries.insert(key, Entry {
            layer,
            class,
            slab: Arc::clone(&slab),
            state: EntryState::Queued,
            generation,
            protected: false,
            hits: 0,
            uses: tick,
            pins: 0,
        });
        st.stats.requests += 1;
        let job = Job { key, generation, spans, slab, payload_bytes };
        {
            let mut q = self.inner.queue.lock().unwrap();
            q.jobs.push_back(job);
        }
        self.inner.work.notify_one();
        Ok(Request::Queued)
    }

    /// Return a ready slab without waiting. A hit promotes the entry after repeated uses.
    pub fn lookup(&self, key: u64) -> Option<Arc<Slab>> {
        let mut st = self.inner.state.lock().unwrap();
        let got = touch(&mut st, key);
        if got.is_some() { st.stats.ready_hits += 1; }
        got
    }

    /// Whether a read for `key` is queued or loading.
    pub fn is_inflight(&self, key: u64) -> bool {
        let st = self.inner.state.lock().unwrap();
        st.entries.get(&key).is_some_and(|e| matches!(e.state, EntryState::Queued | EntryState::Loading))
    }

    /// Wait for `key` to become ready and return it. Returns an error if the read failed, or if the entry was never
    /// requested or was evicted before it became ready.
    pub fn wait(&self, key: u64) -> Result<Arc<Slab>> {
        let mut st = self.inner.state.lock().unwrap();
        loop {
            if let Some(e) = st.entries.get(&key) {
                match e.state {
                    EntryState::Ready => {
                        st.stats.waits += 1;
                        let slab = touch(&mut st, key).expect("ready entry");
                        return Ok(slab);
                    }
                    EntryState::Queued | EntryState::Loading => {
                        let t = Instant::now();
                        st = self.inner.ready.wait(st).unwrap();
                        st.stats.wait_ns = st.stats.wait_ns.saturating_add(t.elapsed().as_nanos() as u64);
                    }
                }
            } else {
                if let Some((ek, msg)) = &st.last_error && *ek == key {
                    return Err(anyhow::anyhow!(msg.clone()));
                }
                bail!("expert stream entry {key} is not pending or was evicted before it was ready");
            }
        }
    }

    /// Pin a layer's ready entries so eviction does not take them while the layer is active.
    pub fn pin_layer(&self, layer: usize) { self.inner.state.lock().unwrap().pinned_layers.insert(layer); }
    pub fn unpin_layer(&self, layer: usize) { self.inner.state.lock().unwrap().pinned_layers.remove(&layer); }
    pub fn pin_key(&self, key: u64) {
        if let Some(e) = self.inner.state.lock().unwrap().entries.get_mut(&key) { e.pins = e.pins.saturating_add(1); }
    }
    pub fn unpin_key(&self, key: u64) {
        if let Some(e) = self.inner.state.lock().unwrap().entries.get_mut(&key) { e.pins = e.pins.saturating_sub(1); }
    }

    pub fn stats(&self) -> Stats {
        let st = self.inner.state.lock().unwrap();
        let mut s = st.stats.clone();
        s.resident_bytes = st.allocated;
        s.entries = st.entries.len();
        s.inflight_bytes = st.inflight_bytes;
        s
    }

    /// Number of ready entries currently cached.
    pub fn ready_count(&self) -> usize {
        self.inner.state.lock().unwrap().entries.values().filter(|e| e.state == EntryState::Ready).count()
    }
}

impl Drop for StreamCache {
    fn drop(&mut self) {
        {
            let mut q = self.inner.queue.lock().unwrap();
            q.stop = true;
        }
        self.inner.work.notify_all();
        for h in self.workers.drain(..) { let _ = h.join(); }
    }
}

fn reader_loop(inner: Arc<Inner>) {
    loop {
        let job = {
            let mut q = inner.queue.lock().unwrap();
            while q.jobs.is_empty() && !q.stop { q = inner.work.wait(q).unwrap(); }
            if q.stop { return; }
            q.jobs.pop_front()
        };
        let Some(job) = job else { continue };
        {
            let mut st = inner.state.lock().unwrap();
            if let Some(e) = st.entries.get_mut(&job.key) && e.generation == job.generation {
                e.state = EntryState::Loading;
            }
        }
        let dst = unsafe { job.slab.write_mut() };
        let mut at = 0usize;
        let mut result: Result<()> = Ok(());
        for s in &job.spans {
            if at.saturating_add(s.len) > dst.len() {
                result = Err(anyhow::anyhow!("spans exceed slab size for key {}", job.key));
                break;
            }
            if let Err(e) = read_exact_at(&s.file, s.offset, &mut dst[at..at + s.len]) {
                result = Err(anyhow::Error::new(e).context(format!("expert stream read key {} at offset {} ({} bytes)", job.key, s.offset, s.len)));
                break;
            }
            at += s.len;
        }
        let mut st = inner.state.lock().unwrap();
        st.inflight_bytes = st.inflight_bytes.saturating_sub(job.payload_bytes);
        let present = st.entries.get(&job.key).is_some_and(|e| e.generation == job.generation);
        match result {
            Ok(()) if present => {
                if let Some(e) = st.entries.get_mut(&job.key) { e.state = EntryState::Ready; }
                st.stats.bytes_read = st.stats.bytes_read.saturating_add(job.payload_bytes as u64);
            }
            Ok(()) => {}
            Err(e) => {
                st.stats.read_errors += 1;
                st.last_error = Some((job.key, format!("{e:#}")));
                if present {
                    if let Some(entry) = st.entries.remove(&job.key) {
                        if Arc::strong_count(&entry.slab) == 1 {
                            st.free.entry(entry.class).or_default().push(entry.slab);
                        } else {
                            st.allocated = st.allocated.saturating_sub(entry.class);
                        }
                    }
                }
            }
        }
        inner.ready.notify_all();
    }
}

#[cfg(unix)]
fn read_exact_at(file: &File, mut offset: u64, mut buf: &mut [u8]) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    while !buf.is_empty() {
        let n = file.read_at(buf, offset)?;
        if n == 0 { return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "short read")); }
        offset += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

#[cfg(windows)]
fn read_exact_at(file: &File, mut offset: u64, mut buf: &mut [u8]) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        let n = file.seek_read(buf, offset)?;
        if n == 0 { return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "short read")); }
        offset += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn read_exact_at(_file: &File, _offset: u64, _buf: &mut [u8]) -> std::io::Result<()> {
    Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "positional reads are unavailable on this platform"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn fixture(len: usize) -> (Arc<File>, Vec<u8>, std::path::PathBuf) {
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("strata-expert-stream-{}-{}-{}", std::process::id(), len, seq));
        let bytes: Vec<u8> = (0..len).map(|i| ((i * 37 + 11) % 251) as u8).collect();
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(&bytes).unwrap();
        f.sync_all().unwrap();
        (Arc::new(std::fs::File::open(&path).unwrap()), bytes, path)
    }

    fn span(file: &Arc<File>, offset: u64, len: usize) -> Span { Span::new(Arc::clone(file), offset, len) }

    #[test]
    fn reads_spans_exactly_and_hits_without_reading_again() {
        let (file, bytes, path) = fixture(20_000);
        let cache = StreamCache::with_threads(1 << 20, 2);
        let spans = vec![span(&file, 113, 777), span(&file, 9001, 1234)];
        assert_eq!(cache.prefetch(7, 0, spans.clone()).unwrap(), Request::Queued);
        let slab = cache.wait(7).unwrap();
        let mut want = Vec::new();
        want.extend_from_slice(&bytes[113..113 + 777]);
        want.extend_from_slice(&bytes[9001..9001 + 1234]);
        assert_eq!(&slab.bytes()[..want.len()], &want[..]);
        assert_eq!(cache.lookup(7).map(|s| s.bytes()[..want.len()] == want[..]), Some(true));
        assert_eq!(cache.prefetch(7, 0, spans).unwrap(), Request::Ready);
        let s = cache.stats();
        assert_eq!((s.requests, s.bytes_read, s.ready_hits), (1, want.len() as u64, 2));
        drop(cache);
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn evicts_least_recently_used_and_respects_pins() {
        let (file, _bytes, path) = fixture(4096);
        // Each payload gets a 4096-byte class, so the budget holds two entries.
        let cache = StreamCache::with_threads(2 * MIN_CLASS, 1);
        cache.prefetch(1, 1, vec![span(&file, 0, 128)]).unwrap();
        cache.wait(1).unwrap();
        cache.prefetch(2, 2, vec![span(&file, 128, 128)]).unwrap();
        cache.wait(2).unwrap();
        cache.pin_layer(1);
        // Layer 1 is pinned; the unpinned layer 2 entry is evicted for key 3.
        cache.prefetch(3, 2, vec![span(&file, 256, 128)]).unwrap();
        cache.wait(3).unwrap();
        assert!(cache.lookup(1).is_some(), "pinned layer 1 survived");
        assert!(cache.lookup(2).is_none(), "unpinned layer 2 evicted");
        // Pin layer 2 too: both slots are pinned, so key 4 is refused.
        cache.pin_layer(2);
        assert_eq!(cache.prefetch(4, 2, vec![span(&file, 384, 128)]).unwrap(), Request::Refused);
        assert_eq!(cache.stats().refused, 1);
        // Unpin layer 1: key 4 evicts key 1 and leaves the still-pinned layer 2 entry.
        cache.unpin_layer(1);
        assert_eq!(cache.prefetch(4, 2, vec![span(&file, 384, 128)]).unwrap(), Request::Queued);
        cache.wait(4).unwrap();
        assert!(cache.lookup(1).is_none());
        assert!(cache.lookup(3).is_some());
        assert!(cache.lookup(4).is_some());
        drop(cache);
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn promotes_repeatedly_used_entries_to_protected() {
        let (file, _bytes, path) = fixture(4096);
        let cache = StreamCache::with_threads(2 * MIN_CLASS, 1);
        for k in 1..=2u64 {
            cache.prefetch(k, 0, vec![span(&file, (k - 1) * 128, 128)]).unwrap();
            cache.wait(k).unwrap();
        }
        // Promote key 1; key 2 stays probationary even though it was used more recently.
        cache.lookup(1);
        cache.lookup(1);
        cache.prefetch(3, 0, vec![span(&file, 256, 128)]).unwrap();
        cache.wait(3).unwrap();
        assert!(cache.lookup(1).is_some(), "protected entry survived");
        assert!(cache.lookup(2).is_none(), "probationary entry evicted");
        drop(cache);
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn failed_read_reports_error_and_frees_budget() {
        let (file, _bytes, path) = fixture(512);
        let cache = StreamCache::with_threads(MIN_CLASS, 1);
        assert_eq!(cache.prefetch(1, 0, vec![span(&file, 10_000, 64)]).unwrap(), Request::Queued);
        let e = cache.wait(1).unwrap_err().to_string();
        assert!(e.contains("short read") || e.contains("read key 1"), "{e}");
        assert_eq!(cache.stats().read_errors, 1);
        // The failed entry released its slab; another valid request must fit.
        cache.prefetch(2, 0, vec![span(&file, 0, 64)]).unwrap();
        assert_eq!(cache.wait(2).unwrap().bytes()[..64], _bytes[..64]);
        drop(cache);
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn maps_tensor_slices_to_exact_spans() {
        let (file, bytes, path) = fixture(4096);
        let mut sources = StreamSources::new();
        sources.register(&bytes, std::fs::File::open(&path).unwrap(), 0).unwrap();
        assert_eq!(sources.len(), 1);
        let slice = &bytes[200..450];
        let spans = sources.spans_for(slice).unwrap();
        assert_eq!((spans[0].offset, spans[0].len), (200, 250));
        let cache = StreamCache::with_threads(MIN_CLASS, 1);
        cache.prefetch(slice.as_ptr() as u64, 0, spans).unwrap();
        let slab = cache.wait(slice.as_ptr() as u64).unwrap();
        assert_eq!(&slab.bytes()[..250], slice);
        assert!(sources.spans_for(&bytes[..0]).is_none());
        let mut unknown = [0u8; 8];
        assert!(sources.spans_for(&unknown).is_none());
        unknown[0] = 1;
        assert!(sources.spans_for(&unknown).is_none());
        drop(cache);
        let _ = file;
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn concurrent_prefetches_wait_and_count() {
        let (file, bytes, path) = fixture(100_000);
        let cache = StreamCache::with_threads(1 << 20, 4);
        let n = 32u64;
        for k in 0..n {
            let off = k as usize * 1000;
            let spans = vec![span(&file, off as u64, 1000)];
            assert_eq!(cache.prefetch(k, k as usize, spans).unwrap(), Request::Queued);
        }
        for k in 0..n {
            let slab = cache.wait(k).unwrap();
            let off = k as usize * 1000;
            assert_eq!(&slab.bytes()[..1000], &bytes[off..off + 1000]);
        }
        let s = cache.stats();
        assert_eq!((s.requests, s.read_errors), (n, 0));
        assert_eq!(s.bytes_read, n * 1000);
        assert_eq!(cache.ready_count() as u64, n);
        drop(cache);
        std::fs::remove_file(path).ok();
    }
}
