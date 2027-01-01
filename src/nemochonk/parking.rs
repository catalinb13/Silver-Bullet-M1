//! Single-owner RAM and NVMe snapshots for NemoChonk serve.
use super::{chat::PrefixCache, forward::NemoModel};
use std::io::BufRead;

pub(super) const PARK_MIN_TOKS: usize = 1024;
pub(super) const PARK_ANCHOR_MAX_TOKS: usize = 16384;
const PARK_LONG_TOKS: usize = 10240;
pub(super) const PARK_KV_ROW_BYTES_F16: usize = 10_240;
pub(super) const PARK_KV_ROW_BYTES_F32: usize = 20_480;
pub(super) const PARK_HEADROOM_BYTES: usize = 2usize << 30;
/// Live RAM headroom kept free before parking or retaining parked sessions in host RAM.
/// Configurable via `STRATA_NEMO_PARK_HEADROOM_MB` (default `PARK_HEADROOM_BYTES`, clamped `0..=32768`).
pub(super) fn park_headroom_bytes() -> usize {
    std::env::var("STRATA_NEMO_PARK_HEADROOM_MB").ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map_or(PARK_HEADROOM_BYTES, |mb| mb.min(32_768).saturating_mul(1 << 20))
}
const PARK_DISK_HEADROOM_BYTES: u64 = 2u64 << 30;
const PARK_MAGIC: &[u8; 8] = b"NMPARK01";
const PARK_VERSION: u32 = 1;

/// Full session state (target KV + GDN + optional DFlash2 ring) parked in host RAM (or spilled to NVMe)
/// so switching between a long root agent and multiple concurrent subagents takes milliseconds instead of re-prefilling.
pub(super) struct ParkedSession {
    pub(super) toks: Vec<u32>,
    pub(super) kv: super::forward::KvBackup,
    pub(super) gdn: super::forward::GdnSnap,
    pub(super) df: Option<super::dflash::DFlashSnap>,
    pub(super) last_logits: Option<Vec<f32>>,
    /// Optional earlier checkpoint (e.g. pre-decode prompt boundary) sharing the same `kv`.
    /// Catches clients that re-serialize assistant replies or strip trailing thinking on the next turn.
    pub(super) fallback: Option<(usize, super::forward::GdnSnap, Option<super::dflash::DFlashSnap>)>,
    pub(super) anchor: bool,
    pub(super) last_used: u64,
}

impl ParkedSession {
    fn replaces(&self, tokens: &[u32], anchor: bool) -> bool {
        self.toks == tokens || (!anchor && !self.anchor && self.toks.starts_with(tokens))
    }
    pub(super) fn byte_len(&self) -> usize {
        self.toks.len() * 4
            + self.kv.byte_len()
            + self.gdn.byte_len()
            + self.df.as_ref().map_or(0, |d| d.byte_len())
            + self.last_logits.as_ref().map_or(0, |l| l.len() * 4)
            + self.fallback.as_ref().map_or(0, |(_, g, d)| g.byte_len() + d.as_ref().map_or(0, |x| x.byte_len()))
    }
}

/// Lightweight in-RAM index entry for a parked session spilled to NVMe.
pub(super) struct DiskParkedMeta {
    pub(super) path: std::path::PathBuf,
    pub(super) toks: Vec<u32>,
    pub(super) kv_rows: usize,
    pub(super) has_last_logits: bool,
    pub(super) fallback_len: Option<usize>,
    pub(super) disk_bytes: usize,
    pub(super) staging_bytes: usize,
    pub(super) anchor: bool,
    pub(super) last_used: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ParkLoc {
    Ram(usize),
    Disk(usize),
}

/// Fast chunk-boundary-independent 64-bit streaming hash for parked-session disk checksums.
struct FastHash64 {
    h: u64,
    len: u64,
    tail: [u8; 8],
    tail_len: usize,
}

impl FastHash64 {
    fn new() -> Self {
        Self { h: 0x243f6a8885a308d3, len: 0, tail: [0; 8], tail_len: 0 }
    }
    #[inline]
    fn mix_word(&mut self, w: u64) {
        let mut x = w.wrapping_add(0x9e3779b97f4a7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        self.h = (self.h ^ x).rotate_left(27).wrapping_mul(0x94d049bb133111eb);
    }
    fn update(&mut self, mut bytes: &[u8]) {
        self.len = self.len.saturating_add(bytes.len() as u64);
        if self.tail_len > 0 {
            let take = (8 - self.tail_len).min(bytes.len());
            self.tail[self.tail_len..self.tail_len + take].copy_from_slice(&bytes[..take]);
            self.tail_len += take;
            bytes = &bytes[take..];
            if self.tail_len == 8 {
                let w = u64::from_le_bytes(self.tail);
                self.tail_len = 0;
                self.mix_word(w);
            }
        }
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            self.mix_word(u64::from_le_bytes(c.try_into().unwrap()));
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            self.tail[..rem.len()].copy_from_slice(rem);
            self.tail_len = rem.len();
        }
    }
    fn finish(mut self) -> u64 {
        if self.tail_len > 0 {
            self.tail[self.tail_len..].fill(0);
            self.mix_word(u64::from_le_bytes(self.tail));
        }
        self.mix_word(self.len);
        self.h ^ (self.h >> 32)
    }
}

struct HashWriter<W> {
    inner: W,
    hasher: FastHash64,
}

impl<W: std::io::Write> std::io::Write for HashWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.hasher.update(&buf[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> { self.inner.flush() }
}

struct HashReader<R> {
    inner: R,
    hasher: FastHash64,
}

impl<R: std::io::Read> std::io::Read for HashReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.hasher.update(&buf[..n]);
        Ok(n)
    }
}

fn write_u32_slice(w: &mut impl std::io::Write, s: &[u32]) -> std::io::Result<()> {
    w.write_all(&(s.len() as u64).to_le_bytes())?;
    let bytes = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) };
    w.write_all(bytes)
}

fn read_u32_vec(r: &mut impl std::io::Read, max_len: usize) -> std::io::Result<Vec<u32>> {
    let mut b8 = [0u8; 8];
    r.read_exact(&mut b8)?;
    let n = u64::from_le_bytes(b8) as usize;
    if n > max_len { return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "vec length exceeds cap")); }
    let mut v = vec![0u32; n];
    let bytes = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * 4) };
    r.read_exact(bytes)?;
    Ok(v)
}

fn write_f32_slice(w: &mut impl std::io::Write, s: &[f32]) -> std::io::Result<()> {
    w.write_all(&(s.len() as u64).to_le_bytes())?;
    let bytes = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) };
    w.write_all(bytes)
}

fn read_f32_vec(r: &mut impl std::io::Read, max_len: usize) -> std::io::Result<Vec<f32>> {
    let mut b8 = [0u8; 8];
    r.read_exact(&mut b8)?;
    let n = u64::from_le_bytes(b8) as usize;
    if n > max_len { return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "logits length exceeds cap")); }
    let mut v = vec![0f32; n];
    let bytes = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * 4) };
    r.read_exact(bytes)?;
    Ok(v)
}

fn write_parked_file(path: &std::path::Path, ps: &ParkedSession, compat_hash: u64) -> std::io::Result<usize> {
    use std::io::Write;
    let tmp = path.with_extension("park.tmp");
    let res = (|| -> std::io::Result<usize> {
        let f = std::fs::File::create(&tmp)?;
        let mut hw = HashWriter { inner: std::io::BufWriter::with_capacity(1 << 20, f), hasher: FastHash64::new() };
        hw.write_all(PARK_MAGIC)?;
        hw.write_all(&PARK_VERSION.to_le_bytes())?;
        hw.write_all(&compat_hash.to_le_bytes())?;
        let flags = [
            u8::from(ps.anchor),
            u8::from(ps.df.is_some()),
            u8::from(ps.last_logits.is_some()),
            u8::from(ps.fallback.is_some()),
        ];
        hw.write_all(&flags)?;
        hw.write_all(&(ps.kv.rows as u64).to_le_bytes())?;
        write_u32_slice(&mut hw, &ps.toks)?;
        ps.kv.write_to(&mut hw)?;
        ps.gdn.write_to(&mut hw)?;
        if let Some(d) = &ps.df { d.write_to(&mut hw)?; }
        if let Some(lg) = &ps.last_logits { write_f32_slice(&mut hw, lg)?; }
        if let Some((fb_len, fg, fd)) = &ps.fallback {
            hw.write_all(&(*fb_len as u64).to_le_bytes())?;
            fg.write_to(&mut hw)?;
            hw.write_all(&[u8::from(fd.is_some())])?;
            if let Some(d) = fd { d.write_to(&mut hw)?; }
        }
        let payload_len = hw.hasher.len;
        let digest = hw.hasher.finish();
        let mut w = hw.inner;
        w.write_all(&payload_len.to_le_bytes())?;
        w.write_all(&digest.to_le_bytes())?;
        w.flush()?;
        drop(w);
        std::fs::rename(&tmp, path)?;
        Ok(payload_len.saturating_add(16) as usize)
    })();
    if res.is_err() { let _ = std::fs::remove_file(&tmp); }
    res
}

#[cfg(test)]
fn read_parked_file(path: &std::path::Path, expect_compat: u64, last_used: u64) -> std::io::Result<ParkedSession> {
    read_snapshot(path, expect_compat, last_used, None)
}

pub(super) fn read_snapshot(path: &std::path::Path, expect_compat: u64, last_used: u64, target: Option<&NemoModel>) -> std::io::Result<ParkedSession> {
    use std::io::Read;
    let f = std::fs::File::open(path)?;
    let mut hr = HashReader { inner: std::io::BufReader::with_capacity(1 << 20, f), hasher: FastHash64::new() };
    let mut magic = [0u8; 8];
    hr.read_exact(&mut magic)?;
    if &magic != PARK_MAGIC { return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "bad park magic")); }
    let mut b4 = [0u8; 4];
    let mut b8 = [0u8; 8];
    hr.read_exact(&mut b4)?;
    if u32::from_le_bytes(b4) != PARK_VERSION {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "unsupported park version"));
    }
    hr.read_exact(&mut b8)?;
    if u64::from_le_bytes(b8) != expect_compat {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "park compatibility mismatch"));
    }
    let mut flags = [0u8; 4];
    hr.read_exact(&mut flags)?;
    let (anchor, has_df, has_logits, has_fb) = (flags[0] == 1, flags[1] == 1, flags[2] == 1, flags[3] == 1);
    if flags.iter().any(|&v| v > 1) {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid park flags"));
    }
    hr.read_exact(&mut b8)?;
    let kv_rows_hdr = u64::from_le_bytes(b8) as usize;
    let toks = read_u32_vec(&mut hr, 1 << 20)?;
    let kv = super::forward::KvBackup::read_staged(&mut hr, target)?;
    if kv.rows != kv_rows_hdr || kv.rows < toks.len() {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "inconsistent park kv rows"));
    }
    let gdn = super::forward::GdnSnap::read_from(&mut hr)?;
    let df = if has_df { Some(super::dflash::DFlashSnap::read_from(&mut hr)?) } else { None };
    let last_logits = if has_logits { Some(read_f32_vec(&mut hr, 1 << 20)?) } else { None };
    let fallback = if has_fb {
        hr.read_exact(&mut b8)?;
        let fb_len = u64::from_le_bytes(b8) as usize;
        let fg = super::forward::GdnSnap::read_from(&mut hr)?;
        let mut b1 = [0u8; 1];
        hr.read_exact(&mut b1)?;
        let fd = match b1[0] {
            0 => None,
            1 => Some(super::dflash::DFlashSnap::read_from(&mut hr)?),
            _ => return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid fallback df tag")),
        };
        if fb_len == 0 || fb_len > toks.len() || fb_len > kv.rows {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid fallback length"));
        }
        Some((fb_len, fg, fd))
    } else {
        None
    };
    let actual_len = hr.hasher.len;
    let actual_digest = hr.hasher.finish();
    let mut r = hr.inner;
    r.read_exact(&mut b8)?;
    let expect_len = u64::from_le_bytes(b8);
    r.read_exact(&mut b8)?;
    let expect_digest = u64::from_le_bytes(b8);
    if actual_len != expect_len || actual_digest != expect_digest || !r.fill_buf()?.is_empty() {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "park checksum mismatch"));
    }
    Ok(ParkedSession { toks, kv, gdn, df, last_logits, fallback, anchor, last_used })
}

fn default_park_base_dir() -> Option<std::path::PathBuf> {
    if let Some(p) = std::env::var_os("STRATA_NEMO_PARK_DIR").filter(|s| !s.is_empty()) {
        return Some(std::path::PathBuf::from(p));
    }
    if let Some(xdg) = std::env::var_os("XDG_STATE_HOME").filter(|s| !s.is_empty()) {
        return Some(std::path::PathBuf::from(xdg).join("rustingstrata/park"));
    }
    std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".local/state/rustingstrata/park"))
}

fn prune_stale_park_dirs(base: &std::path::Path) {
    let Ok(entries) = std::fs::read_dir(base) else { return };
    for e in entries.flatten() {
        let name = e.file_name();
        let Some(s) = name.to_str() else { continue };
        let Some(rest) = s.strip_prefix("pid-") else { continue };
        let Some((pid, boot)) = rest.split_once('-') else { continue };
        if pid.parse::<u32>().is_err() || u128::from_str_radix(boot, 16).is_err()
            || !e.file_type().is_ok_and(|t| t.is_dir()) { continue; }
        // Only directories created by the locking protocol are ours to reclaim.
        let Ok(owner) = std::fs::File::options().write(true).open(e.path().join(".owner")) else { continue };
        if owner.try_lock().is_ok() { let _ = std::fs::remove_dir_all(e.path()); }
    }
}

#[cfg(unix)]
fn disk_free_bytes(dir: &std::path::Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let path = std::ffi::CString::new(dir.as_os_str().as_bytes()).ok()?;
    let mut stat = std::mem::MaybeUninit::uninit();
    // SAFETY: path is terminated and statvfs initializes stat on success.
    let stat = unsafe {
        if libc::statvfs(path.as_ptr(), stat.as_mut_ptr()) != 0 { return None; }
        stat.assume_init()
    };
    Some((stat.f_bavail as u64).saturating_mul(stat.f_frsize as u64))
}

#[cfg(not(unix))]
fn disk_free_bytes(_: &std::path::Path) -> Option<u64> { None }

pub(super) fn park_compat_hash(
    model_name: &str,
    cfg: &super::NemoConfig,
    max_ctx: usize,
    kv_f16: Option<bool>,
    df: Option<&super::dflash::NemoDFlash>,
) -> u64 {
    let mut h = FastHash64::new();
    h.update(model_name.as_bytes());
    for v in [
        cfg.n_layer as u64, cfg.n_embd as u64, cfg.head_dim as u64,
        cfg.idx_dim as u64, cfg.n_vocab as u64, max_ctx as u64,
        kv_f16.map_or(2, u64::from),
    ] {
        h.update(&v.to_le_bytes());
    }
    if let Some(d) = df {
        let (nl, ring, kv_w, df_f16) = d.compat_tag();
        for v in [1u64, nl as u64, ring as u64, kv_w as u64, u64::from(df_f16)] {
            h.update(&v.to_le_bytes());
        }
    } else {
        h.update(&0u64.to_le_bytes());
    }
    h.finish()
}

/// Eviction tier for parked sessions: short non-anchors (0) < long root sessions (1) < anchors (2).
fn park_tier_raw(anchor: bool, len: usize) -> u8 {
    if anchor { 2 } else if len >= PARK_LONG_TOKS { 1 } else { 0 }
}

/// Two-tier bounded pool of parked sessions: hot host RAM with atomic, checksummed NVMe spillover.
pub(super) struct ParkedSessions {
    pub(super) ram: Vec<ParkedSession>,
    pub(super) disk: Vec<DiskParkedMeta>,
    pub(super) max_slots: usize,
    pub(super) max_bytes: usize,
    pub(super) disk_dir: Option<std::path::PathBuf>,
    pub(super) _owner: Option<std::fs::File>,
    pub(super) max_disk_slots: usize,
    pub(super) max_disk_bytes: usize,
    pub(super) compat_hash: u64,
    pub(super) tick: u64,
    pub(super) next_file_id: u64,
}

impl Drop for ParkedSessions {
    fn drop(&mut self) {
        if let Some(dir) = &self.disk_dir {
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}

impl ParkedSessions {
    pub(super) fn from_env(compat_hash: u64, boot_ns: u128) -> Self {
        let max_slots = std::env::var("STRATA_NEMO_PARK_SLOTS").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
        let max_mb: usize = std::env::var("STRATA_NEMO_PARK_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(2048);
        let max_disk_slots = std::env::var("STRATA_NEMO_PARK_DISK_SLOTS").ok().and_then(|v| v.parse().ok()).unwrap_or(24);
        let max_disk_gb: usize = std::env::var("STRATA_NEMO_PARK_DISK_GB").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
        let mut owner = None;
        let disk_dir = if max_disk_slots > 0 && max_disk_gb > 0 {
            default_park_base_dir().and_then(|base| {
                if std::fs::create_dir_all(&base).is_err() { return None; }
                prune_stale_park_dirs(&base);
                let run_dir = base.join(format!("pid-{}-{boot_ns:x}", std::process::id()));
                let mut builder = std::fs::DirBuilder::new();
                #[cfg(unix)]
                std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
                builder.create(&run_dir).ok()?;
                let locked = std::fs::File::create_new(run_dir.join(".new")).and_then(|f| {
                    f.try_lock()?;
                    std::fs::rename(run_dir.join(".new"), run_dir.join(".owner"))?;
                    Ok(f)
                });
                let Ok(f) = locked else { let _ = std::fs::remove_dir_all(&run_dir); return None };
                owner = Some(f);
                Some(run_dir)
            })
        } else {
            None
        };
        Self {
            ram: Vec::new(),
            disk: Vec::new(),
            max_slots,
            max_bytes: max_mb.saturating_mul(1 << 20),
            disk_dir, _owner: owner,
            max_disk_slots,
            max_disk_bytes: max_disk_gb.saturating_mul(1 << 30),
            compat_hash,
            tick: 0,
            next_file_id: 0,
        }
    }

    fn ram_enabled(&self) -> bool { self.max_slots > 0 && self.max_bytes > 0 }
    pub(super) fn disk_enabled(&self) -> bool { self.disk_dir.is_some() && self.max_disk_slots > 0 && self.max_disk_bytes > 0 }
    pub(super) fn enabled(&self) -> bool { self.ram_enabled() || self.disk_enabled() }

    pub(super) fn ram_bytes(&self) -> usize { self.ram.iter().map(ParkedSession::byte_len).sum() }
    fn disk_bytes(&self) -> usize { self.disk.iter().map(|d| d.disk_bytes).sum() }
    pub(super) fn total_mb(&self) -> usize { self.ram_bytes() / (1 << 20) }
    pub(super) fn disk_mb(&self) -> usize { self.disk_bytes() / (1 << 20) }

    pub(super) fn has_anchor(&self, toks: &[u32]) -> bool {
        self.ram.iter().any(|s| s.anchor && s.toks == toks)
            || self.disk.iter().any(|s| s.anchor && s.toks == toks)
    }

    /// Longest prefix match across RAM and NVMe tiers (checking both full `toks` and `fallback`).
    /// Never returns an exact-length match (`n == ids.len()`) unless `last_logits` is present.
    /// Prefers longer match -> non-fallback -> RAM over Disk -> most recently used.
    #[cfg(test)]
    fn peek_best_match(&self, ids: &[u32]) -> Option<(ParkLoc, usize, bool)> {
        self.best_available(ids, usize::MAX)
    }

    pub(super) fn best_available(&self, ids: &[u32], staging_budget: usize) -> Option<(ParkLoc, usize, bool)> {
        let mut best: Option<(ParkLoc, usize, bool, bool, u64)> = None;
        let consider = |best: &mut Option<(ParkLoc, usize, bool, bool, u64)>, loc: ParkLoc, len: usize, fb: bool, is_ram: bool, used: u64| {
            let better = match *best {
                None => true,
                Some((_, blen, bfb, bram, bused)) => (len, !fb, is_ram, used) > (blen, !bfb, bram, bused),
            };
            if better { *best = Some((loc, len, fb, is_ram, used)); }
        };
        for (idx, s) in self.ram.iter().enumerate() {
            let n = s.toks.len();
            if n > 0 && n <= ids.len() && n <= s.kv.rows && (n < ids.len() || s.last_logits.is_some()) && ids[..n] == s.toks[..] {
                consider(&mut best, ParkLoc::Ram(idx), n, false, true, s.last_used);
            }
            if let Some((fb_len, _, _)) = s.fallback.as_ref() {
                let fn_ = *fb_len;
                if fn_ > 0 && fn_ < ids.len() && fn_ <= s.kv.rows && fn_ <= s.toks.len() && ids[..fn_] == s.toks[..fn_] {
                    consider(&mut best, ParkLoc::Ram(idx), fn_, true, true, s.last_used);
                }
            }
        }
        for (idx, d) in self.disk.iter().enumerate() {
            if d.staging_bytes > staging_budget { continue; }
            let n = d.toks.len();
            if n > 0 && n <= ids.len() && n <= d.kv_rows && (n < ids.len() || d.has_last_logits) && ids[..n] == d.toks[..] {
                consider(&mut best, ParkLoc::Disk(idx), n, false, false, d.last_used);
            }
            if let Some(fn_) = d.fallback_len {
                if fn_ > 0 && fn_ < ids.len() && fn_ <= d.kv_rows && fn_ <= d.toks.len() && ids[..fn_] == d.toks[..fn_] {
                    consider(&mut best, ParkLoc::Disk(idx), fn_, true, false, d.last_used);
                }
            }
        }
        best.map(|(loc, len, fb, _, _)| (loc, len, fb))
    }

    pub(super) fn touch(&mut self, loc: ParkLoc) {
        self.tick += 1;
        match loc {
            ParkLoc::Ram(i) => self.ram[i].last_used = self.tick,
            ParkLoc::Disk(i) => self.disk[i].last_used = self.tick,
        }
    }

    pub(super) fn remove_disk(&mut self, idx: usize) {
        let meta = self.disk.remove(idx);
        let _ = std::fs::remove_file(&meta.path);
    }

    fn spill_ram_idx_to_disk(&mut self, ram_idx: usize) -> bool {
        if !self.disk_enabled() { return false; }
        let mut ps = self.ram.remove(ram_idx);
        if self.store_disk(&mut ps) { return true; }
        self.ram.insert(ram_idx, ps);
        false
    }

    /// Free enough RAM parked sessions (spilling to NVMe if enabled) so live `MemAvailable` can cover `need_bytes`.
    pub(super) fn free_ram_for(&mut self, need_bytes: usize) {
        if !self.disk_enabled() || self.ram.is_empty() { return; }
        let target = need_bytes.saturating_add(park_headroom_bytes());
        while !self.ram.is_empty() {
            let Some(avail) = crate::deepseek::mat::dev::mem_available_opt() else { break };
            if avail >= target { break; }
            let Some((victim, _)) = self.ram.iter().enumerate()
                .min_by_key(|(_, s)| (park_tier_raw(s.anchor, s.toks.len()), s.last_used))
            else { break };
            let vlen = self.ram[victim].toks.len();
            if !self.spill_ram_idx_to_disk(victim) {
                crate::say!("nemochonk cache: stopped spilling {vlen}-tok session to NVMe (disk unavailable/full)");
                break;
            }
        }
    }

    /// Dry-run victim selection: returns `Some(indices_to_remove)` only if evicting eligible entries
    /// frees enough slots and bytes for `add_bytes`; otherwise returns `None` without mutating anything.
    fn plan_evictions(
        items: &[(u8, u64, usize)], // (tier, last_used, byte_len)
        max_slots: usize,
        max_bytes: usize,
        cur_bytes: usize,
        add_bytes: usize,
        allow_higher_tier: bool,
        new_tier: u8,
    ) -> Option<Vec<usize>> {
        if add_bytes > max_bytes || max_slots == 0 { return None; }
        let mut cur_slots = items.len();
        let mut bytes = cur_bytes;
        let mut order: Vec<usize> = items.iter().enumerate()
            .filter(|(_, (t, _, _))| allow_higher_tier || *t <= new_tier)
            .map(|(i, _)| i)
            .collect();
        order.sort_by_key(|&i| (items[i].0, items[i].1));
        let mut victims = Vec::new();
        for idx in order {
            if cur_slots < max_slots && bytes.saturating_add(add_bytes) <= max_bytes { break; }
            cur_slots -= 1;
            bytes = bytes.saturating_sub(items[idx].2);
            victims.push(idx);
        }
        if cur_slots < max_slots && bytes.saturating_add(add_bytes) <= max_bytes {
            victims.sort_unstable_by(|a, b| b.cmp(a));
            Some(victims)
        } else {
            None
        }
    }

    // Exclude superseded entries when planning, but keep them until commit.
    fn admission(items: &[(u8, u64, usize, bool)], slots: usize, cap: usize,
                 add: usize, higher: bool, tier: u8) -> Option<Vec<usize>> {
        let mut victims = Vec::new();
        let mut kept = Vec::new();
        let mut indices = Vec::new();
        for (i, &(t, used, size, replaced)) in items.iter().enumerate() {
            if replaced { victims.push(i); }
            else { kept.push((t, used, size)); indices.push(i); }
        }
        let bytes = kept.iter().map(|x| x.2).sum();
        for i in Self::plan_evictions(&kept, slots, cap, bytes, add, higher, tier)? {
            victims.push(indices[i]);
        }
        victims.sort_unstable_by(|a,b| b.cmp(a));
        Some(victims)
    }

    fn store_disk(&mut self, ps: &mut ParkedSession) -> bool {
        let Some(dir) = self.disk_dir.clone() else { return false };
        if !self.disk_enabled() || ps.byte_len() > self.max_disk_bytes { return false; }
        ps.anchor |= self.has_anchor(&ps.toks);
        let tier = park_tier_raw(ps.anchor, ps.toks.len());
        let items: Vec<_> = self.disk.iter().map(|d| (park_tier_raw(d.anchor,d.toks.len()),
            d.last_used, d.disk_bytes, ps.replaces(&d.toks,d.anchor))).collect();
        let plan = |size| Self::admission(&items, self.max_disk_slots, self.max_disk_bytes, size, tier >= 1, tier);
        if plan(ps.byte_len()).is_none() { return false; }
        // Do not count victims as free space until the replacement exists.
        if disk_free_bytes(&dir).is_some_and(|free| free < (ps.byte_len() as u64).saturating_add(PARK_DISK_HEADROOM_BYTES)) {
            return false;
        }
        self.next_file_id += 1;
        let path = dir.join(format!("s-{:06}.park", self.next_file_id));
        let disk_bytes = match write_parked_file(&path, ps, self.compat_hash) {
            Ok(n) => n,
            Err(e) => { crate::say!("nemochonk cache: spill failed ({e})"); return false; }
        };
        let Some(victims) = plan(disk_bytes) else { let _ = std::fs::remove_file(path); return false };
        for i in victims { self.remove_disk(i); }
        self.disk.push(DiskParkedMeta {
            path, toks: ps.toks.clone(), kv_rows: ps.kv.rows,
            staging_bytes: disk_bytes.saturating_sub(ps.kv.byte_len()).saturating_add(5 << 20),
            has_last_logits: ps.last_logits.is_some(), fallback_len: ps.fallback.as_ref().map(|f| f.0),
            disk_bytes, anchor: ps.anchor, last_used: ps.last_used,
        });
        true
    }

    pub(super) fn insert(&mut self, mut ps: ParkedSession) -> bool {
        if !self.enabled() { return false; }
        self.tick += 1;
        ps.last_used = self.tick;
        ps.anchor |= self.has_anchor(&ps.toks);
        let tier = park_tier_raw(ps.anchor, ps.toks.len());
        let items: Vec<_> = self.ram.iter().map(|s| (park_tier_raw(s.anchor,s.toks.len()),
            s.last_used, s.byte_len(), ps.replaces(&s.toks,s.anchor))).collect();
        let Some(victims) = Self::admission(&items, self.max_slots, self.max_bytes, ps.byte_len(), self.disk_enabled(), tier)
        else {
            if !self.store_disk(&mut ps) { return false; }
            self.ram.retain(|s| !ps.replaces(&s.toks,s.anchor));
            return true;
        };
        // Successful spills remain accessible even if a later victim cannot be moved.
        for &i in &victims {
            if self.disk_enabled() && !items[i].3 && !self.spill_ram_idx_to_disk(i) { return false; }
        }
        if self.disk_enabled() {
            self.ram.retain(|s| !ps.replaces(&s.toks,s.anchor));
        } else {
            for i in victims { self.ram.remove(i); }
        }
        for i in (0..self.disk.len()).rev() {
            if ps.replaces(&self.disk[i].toks,self.disk[i].anchor) { self.remove_disk(i); }
        }
        self.ram.push(ps);
        true
    }
}

/// At most one spill in flight. The next request joins before selecting an
/// index, and shutdown joins before removing the locked cache directory.
pub(super) struct SessionWriter {
    pub(super) pool: std::sync::Arc<std::sync::Mutex<ParkedSessions>>,
    pub(super) job: Option<std::thread::JoinHandle<()>>,
}

impl SessionWriter {
    pub(super) fn join(&mut self) {
        if let Some(job) = self.job.take() { let _ = job.join(); }
    }

    pub(super) fn submit(&mut self, ps: ParkedSession) {
        self.join();
        let pool = self.pool.clone();
        let rows = ps.toks.len();
        let bytes = ps.byte_len();
        match std::thread::Builder::new().name("nemo-spill".into()).spawn(move || {
            #[cfg(target_os = "linux")]
            // SAFETY: Linux nice applies to this worker thread only.
            unsafe { libc::nice(5); }
            let t = std::time::Instant::now();
            let mut p = pool.lock().unwrap();
            let saved = p.insert(ps);
            crate::detail!("nemochonk cache: spill {rows} rows, {bytes} bytes, saved={saved}, {:.1} ms", t.elapsed().as_secs_f64()*1000.);
        }) {
            Ok(job) => self.job = Some(job),
            Err(e) => crate::say!("nemochonk cache: skipping spill ({e})"),
        }
    }
}

impl Drop for SessionWriter { fn drop(&mut self) { self.join(); } }

pub(super) fn room_for(bytes: usize) -> bool {
    crate::deepseek::mat::dev::mem_available_opt().is_some_and(|a| a >= bytes.saturating_add(park_headroom_bytes()))
}

pub(super) fn park_estimate(m: &NemoModel, df: Option<&super::dflash::NemoDFlash>) -> usize {
    let row = if m.kv_f16() == Some(false) { PARK_KV_ROW_BYTES_F32 } else { PARK_KV_ROW_BYTES_F16 };
    // The primary draft snapshot plus an optional fallback copy (non-anchor sessions can carry
    // a full DFlash snapshot in both slots); its size grows with the configured history ring.
    let draft = df.map_or(0, |d| d.snap_bytes().saturating_mul(2));
    m.toks.len().saturating_mul(row).saturating_add(72 << 20).saturating_add(draft)
}

/// Capture the full live model + optional DFlash2 state into a `ParkedSession` if RAM headroom allows.
pub(super) fn capture_parked(
    m: &NemoModel,
    df: Option<&super::dflash::NemoDFlash>,
    pcache: Option<&PrefixCache>,
    parked: Option<&mut ParkedSessions>,
    last_logits: Option<Vec<f32>>,
    anchor: bool,
) -> Option<ParkedSession> {
    if !m.can_prefix_cache() || m.toks.len() < PARK_MIN_TOKS || m.kv_prefix_len() < m.toks.len() {
        return None;
    }
    let rows = m.toks.len();
    let est_bytes = park_estimate(m, df);
    if let Some(pool) = parked {
        pool.free_ram_for(est_bytes);
    }
    if !room_for(est_bytes)
    {
        crate::say!("nemochonk cache: skipped parking {rows}-tok session (avail {} MiB, need {} MiB + 2 GiB headroom)",
            crate::deepseek::mat::dev::mem_available_opt().unwrap_or_default() / (1 << 20), est_bytes / (1 << 20));
        return None;
    }
    let gdn = m.save_gdn_snap()?;
    let kv = m.save_kv_prefix(rows)?;
    if kv.rows < rows { return None; }
    let df_snap = if let Some(d) = df && d.pos == rows {
        crate::deepseek::mat::dev::get().and_then(|arc| d.save_snap(&arc.lock().unwrap()).ok())
    } else { None };
    let fallback = if !anchor {
        pcache.and_then(|pc| {
            pc.slots.iter()
                .filter(|s| s.toks.len() < rows && s.toks.len() >= 128 && m.toks.starts_with(&s.toks))
                .max_by_key(|s| s.toks.len())
                .map(|s| (s.toks.len(), s.gdn.clone(), s.df.clone()))
        })
    } else {
        None
    };
    Some(ParkedSession { toks: m.toks.clone(), kv, gdn, df: df_snap, last_logits, fallback, anchor, last_used: 0 })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parked_sessions_match_fallback_and_tier_eviction() {
        let mk = |toks: Vec<u32>, anchor: bool, fb_len: Option<usize>, payload: usize| ParkedSession {
            kv: super::super::forward::KvBackup::fake_for_test(toks.len(), payload),
            gdn: super::super::forward::GdnSnap::empty_for_test(),
            df: None,
            last_logits: Some(vec![1.0; 4]),
            fallback: fb_len.map(|n| (n, super::super::forward::GdnSnap::empty_for_test(), None)),
            toks,
            anchor,
            last_used: 0,
        };
        let mut pool = ParkedSessions {
            ram: vec![], disk: vec![], max_slots: 3, max_bytes: 1 << 20,
            disk_dir: None, _owner: None, max_disk_slots: 0, max_disk_bytes: 0, compat_hash: 42, tick: 0, next_file_id: 0,
        };
        let anchor: Vec<u32> = (0..2000).collect();
        let long_root: Vec<u32> = (0..12000).collect();
        let mut sub1: Vec<u32> = (0..2000).collect();
        sub1.extend(10000..11000);
        let mut sub2: Vec<u32> = (0..2000).collect();
        sub2.extend(20000..21000);

        assert!(pool.insert(mk(anchor.clone(), true, None, 100)));
        assert!(pool.insert(mk(long_root.clone(), false, Some(11500), 100)));
        assert!(pool.insert(mk(sub1.clone(), false, None, 100)));
        // Inserting a 4th session (sub2, tier 0) evicts sub1 (tier 0), preserving anchor (tier 2) and long_root (tier 1).
        assert!(pool.insert(mk(sub2.clone(), false, None, 100)));
        assert_eq!(pool.ram.len(), 3);
        assert!(pool.has_anchor(&anchor));
        assert!(pool.peek_best_match(&long_root).is_some_and(|(loc, len, fb)| loc == ParkLoc::Ram(1) && len == 12000 && !fb));

        // If client alters the tail of long_root past token 11500, fallback still catches the pre-decode boundary.
        let mut altered_root = long_root[..11500].to_vec();
        altered_root.extend([99999, 99998]);
        assert!(pool.peek_best_match(&altered_root).is_some_and(|(_, len, fb)| len == 11500 && fb));

        // BUG #1 regression: a tight RAM-only pool must NOT evict sub1 and THEN fail to insert huge_root.
        let anchor_b = anchor.len() * 4 + 16 + 100;
        let sub1_b = sub1.len() * 4 + 16 + 100;
        let mut nodestroy = ParkedSessions {
            ram: vec![], disk: vec![], max_slots: 4, max_bytes: anchor_b + sub1_b + 500,
            disk_dir: None, _owner: None, max_disk_slots: 0, max_disk_bytes: 0, compat_hash: 42, tick: 0, next_file_id: 0,
        };
        assert!(nodestroy.insert(mk(anchor.clone(), true, None, 100)));
        assert!(nodestroy.insert(mk(sub1.clone(), false, None, 100)));
        assert!(!nodestroy.insert(mk(long_root.clone(), false, None, 100)));
        // sub1 MUST still be present (dry-run prevented destructive partial eviction).
        assert_eq!(nodestroy.ram.len(), 2);
        assert!(nodestroy.has_anchor(&anchor));
        assert!(nodestroy.peek_best_match(&sub1).is_some());

        // BUG #9 regression: exact-length match WITHOUT last_logits must NOT be returned.
        let mut nolog = ParkedSessions {
            ram: vec![], disk: vec![], max_slots: 4, max_bytes: 1 << 20,
            disk_dir: None, _owner: None, max_disk_slots: 0, max_disk_bytes: 0, compat_hash: 42, tick: 0, next_file_id: 0,
        };
        let mut ps_nolg = mk(sub1.clone(), false, None, 10);
        ps_nolg.last_logits = None;
        assert!(nolog.insert(ps_nolg));
        assert!(nolog.peek_best_match(&sub1).is_none());
        let mut longer_sub1 = sub1.clone();
        longer_sub1.push(777);
        assert!(nolog.peek_best_match(&longer_sub1).is_some_and(|(_, len, fb)| len == sub1.len() && !fb));

        // A growing non-anchor session replaces its strictly shorter prefix instead of duplicating it.
        let mut grow = ParkedSessions {
            ram: vec![], disk: vec![], max_slots: 4, max_bytes: 1 << 20,
            disk_dir: None, _owner: None, max_disk_slots: 0, max_disk_bytes: 0, compat_hash: 42, tick: 0, next_file_id: 0,
        };
        let short_r: Vec<u32> = (0..12000).collect();
        let long_r: Vec<u32> = (0..12500).collect();
        assert!(grow.insert(mk(anchor.clone(), true, None, 10)));
        assert!(grow.insert(mk(short_r, false, None, 10)));
        assert!(grow.insert(mk(long_r.clone(), false, None, 10)));
        assert_eq!(grow.ram.len(), 2);
        assert!(grow.has_anchor(&anchor));
        assert!(grow.peek_best_match(&long_r).is_some_and(|(_, len, _)| len == 12500));
    }

    #[test]
    fn parked_sessions_nvme_spillover_roundtrip_and_integrity() {
        let dir = std::env::temp_dir().join(format!("strata-park-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mk = |toks: Vec<u32>, anchor: bool, fb_len: Option<usize>, payload: usize, val: f32| ParkedSession {
            kv: super::super::forward::KvBackup::fake_for_test(toks.len(), payload),
            gdn: super::super::forward::GdnSnap::fake_for_test(val),
            df: Some(super::super::dflash::DFlashSnap::fake_for_test(toks.len(), 0x33)),
            last_logits: Some(vec![val, val + 1.0, val + 2.0, val + 3.0]),
            fallback: fb_len.map(|n| (n, super::super::forward::GdnSnap::fake_for_test(val * 0.5), Some(super::super::dflash::DFlashSnap::fake_for_test(n, 0x77)))),
            toks,
            anchor,
            last_used: 0,
        };

        let anchor: Vec<u32> = (0..1500).collect();
        let root: Vec<u32> = (0..12000).collect();
        let mut sub1: Vec<u32> = (0..1500).collect();
        sub1.extend(5000..6500);
        let mut sub2: Vec<u32> = (0..1500).collect();
        sub2.extend(8000..9500);

        {
            // Small RAM budget (64 KiB) forces spillover to disk immediately.
            let mut pool = ParkedSessions {
                ram: vec![], disk: vec![], max_slots: 2, max_bytes: 64 * 1024,
                disk_dir: Some(dir.clone()), _owner: None, max_disk_slots: 8, max_disk_bytes: 64 << 20,
                compat_hash: 0xDEADBEEF, tick: 0, next_file_id: 0,
            };
            assert!(pool.insert(mk(anchor.clone(), true, None, 1024, 1.0)));
            assert!(pool.insert(mk(sub1.clone(), false, Some(2000), 1024, 2.0)));
            // root (12000*4 + ~1KiB) is ~50 KiB; inserting it spills anchor/sub1 to disk instead of dropping anything!
            assert!(pool.insert(mk(root.clone(), false, Some(11500), 2048, 3.0)));
            assert!(pool.insert(mk(sub2.clone(), false, None, 1024, 4.0)));

            // ALL 4 sessions must still be findable across RAM + Disk!
            assert!(pool.has_anchor(&anchor));
            assert!(pool.peek_best_match(&root).is_some_and(|(_, len, fb)| len == 12000 && !fb));
            assert!(pool.peek_best_match(&sub1).is_some_and(|(_, len, fb)| len == sub1.len() && !fb));
            assert!(pool.peek_best_match(&sub2).is_some_and(|(_, len, fb)| len == sub2.len() && !fb));

            // A longer disk hit must not mask a shorter usable RAM prefix.
            pool.ram.push(mk(sub1[..1800].to_vec(), true, None, 1024, 1.0));
            assert_eq!(pool.best_available(&sub1, 0).unwrap().1, 1800);
            assert_eq!(pool.best_available(&sub1, usize::MAX).unwrap().1, sub1.len());
            pool.ram.pop();

            // Confirm disk fallback match & full binary roundtrip integrity.
            let mut altered_sub1 = sub1[..2000].to_vec();
            altered_sub1.push(999999);
            let (loc, mlen, fb) = pool.peek_best_match(&altered_sub1).unwrap();
            assert_eq!((mlen, fb), (2000, true));
            let path = match loc {
                ParkLoc::Disk(i) => pool.disk[i].path.clone(),
                ParkLoc::Ram(_) => panic!("expected sub1 on disk"),
            };
            let rt = read_parked_file(&path, 0xDEADBEEF, 7).unwrap();
            assert_eq!(rt.toks, sub1);
            assert_eq!(rt.last_logits.as_deref(), Some(&[2.0, 3.0, 4.0, 5.0][..]));
            assert_eq!(rt.fallback.as_ref().unwrap().0, 2000);
            assert_eq!(rt.df.as_ref().unwrap().pos, sub1.len());

            // Wrong compat_hash must be rejected.
            assert!(read_parked_file(&path, 0xBAD0BEEF, 7).is_err());

            // Single-bit corruption must fail checksum verification.
            let mut raw = std::fs::read(&path).unwrap();
            let mid = raw.len() / 2;
            raw[mid] ^= 0x01;
            let bad_path = dir.join("corrupt.park");
            std::fs::write(&bad_path, &raw).unwrap();
            assert!(read_parked_file(&bad_path, 0xDEADBEEF, 7).is_err());

            // Truncated file must be rejected.
            let trunc_path = dir.join("trunc.park");
            std::fs::write(&trunc_path, &raw[..raw.len() - 10]).unwrap();
            assert!(read_parked_file(&trunc_path, 0xDEADBEEF, 7).is_err());

            // Streaming hash must be invariant across chunk splits.
            let data: Vec<u8> = (0u8..=255).cycle().take(1000).collect();
            let mut h1 = FastHash64::new();
            h1.update(&data);
            let mut h2 = FastHash64::new();
            for c in data.chunks(13) { h2.update(c); }
            assert_eq!(h1.finish(), h2.finish());

            // Failed spills preserve the RAM victim and the existing disk snapshot.
            let before = pool.ram[0].toks.clone();
            let saved = pool.disk.len();
            let blocked = dir.join(format!("s-{:06}.park.tmp", pool.next_file_id + 1));
            std::fs::create_dir(&blocked).unwrap();
            assert!(!pool.spill_ram_idx_to_disk(0));
            assert_eq!(pool.ram[0].toks, before);
            assert_eq!(pool.disk.len(), saved);
            assert!(path.exists());
            let mut writer = SessionWriter { pool: std::sync::Arc::new(std::sync::Mutex::new(pool)), job: None };
            let next = vec![987; 19000];
            writer.submit(mk(next.clone(),false,None,100,6.0));
            writer.join();
            assert!(writer.pool.lock().unwrap().peek_best_match(&next).is_some());
            // Drop cleans up disk_dir automatically.
        }
        assert!(!dir.exists(), "ParkedSessions::drop must clean up disk_dir");
    }

    #[test]
    fn only_unlocked_owned_directories_are_pruned() {
        let base = std::env::temp_dir().join(format!("nemo-lock-{}",std::process::id()));
        let dir = base.join("pid-123-a");
        let other = base.join("pid-123-b");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::create_dir_all(&other).unwrap();
        let lock = std::fs::File::create_new(dir.join(".owner")).unwrap();
        lock.try_lock().unwrap();
        prune_stale_park_dirs(&base);
        assert!(dir.exists());
        drop(lock);
        prune_stale_park_dirs(&base);
        assert!(!dir.exists() && other.exists());
        std::fs::remove_dir_all(base).unwrap();
    }
}
