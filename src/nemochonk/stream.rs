//! NemoChonk's optional direct-read stream cache for staged experts. `NemoModel::init_stream` registers the routed
//! expert tensors with their file spans; the chunk path asks for staged experts here before the GPU staging copies so
//! reads bypass the mapped-file page cache and share a bounded slab pool.

use crate::deepseek::mat::Mat;
use crate::expert_stream::{Request, Slab, Stats, StreamCache, StreamSources};
use anyhow::Result;
use std::fs::File;
use std::sync::Arc;

pub struct NemoStream {
    cache: StreamCache,
    sources: StreamSources,
}

impl NemoStream {
    pub fn new(budget: usize) -> Self {
        Self { cache: StreamCache::new(budget), sources: StreamSources::new() }
    }

    pub fn register(&mut self, data: &[u8], file: File, offset: u64) -> Result<()> {
        self.sources.register(data, file, offset)
    }

    pub fn source_count(&self) -> usize { self.sources.len() }

    /// Queue a direct read for the file bytes backing `m.data`, if that slice is registered.
    pub fn prefetch_mat(&self, m: &Mat, layer: usize) -> Option<Request> {
        let spans = self.sources.spans_for(m.data)?;
        self.cache.prefetch(m.data.as_ptr() as u64, layer, spans).ok()
    }

    /// Return the ready slab for `m` if it was prefetched; waits only for an in-flight read, never queues one.
    pub fn slab_for_mat(&self, m: &Mat) -> Option<Arc<Slab>> {
        let key = m.data.as_ptr() as u64;
        if let Some(slab) = self.cache.lookup(key) { return Some(slab); }
        if self.cache.is_inflight(key) { return self.cache.wait(key).ok(); }
        None
    }

    pub fn pin_layer(&self, layer: usize) { self.cache.pin_layer(layer); }
    pub fn unpin_layer(&self, layer: usize) { self.cache.unpin_layer(layer); }
    pub fn stats(&self) -> Stats { self.cache.stats() }
}
