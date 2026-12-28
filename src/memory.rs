//! Host RAM cap: `total physical RAM - margin`, or an explicit ceiling.
//!
//! The cap bounds memory the process owns outright (baked tensors, LoRA factors, parked conversation states). The
//! mmapped GGUF is page cache the OS can evict, so a model larger than RAM still loads and streams.

/// Total physical RAM in bytes, or `None` if undetectable. On Linux the memory limit of the process's cgroup when it
/// is lower: a container sees the host's MemTotal (issue #132), and its page cache counts toward the limit.
pub fn total_ram() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let m = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
        let kb = m.lines().find_map(|l| l.strip_prefix("MemTotal:")?.trim().strip_suffix("kB")?.trim().parse::<u64>().ok());
        if let Some(k) = kb {
            return Some(cgroup_limit().map_or(k << 10, |c| c.min(k << 10)));
        }
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemStatus {
            len: u32,
            load: u32,
            total: u64,
            avail: u64,
            rest: [u64; 5],
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(m: *mut MemStatus) -> i32;
        }
        let mut m = MemStatus { len: size_of::<MemStatus>() as u32, load: 0, total: 0, avail: 0, rest: [0; 5] };
        if unsafe { GlobalMemoryStatusEx(&mut m) } != 0 && m.total > 0 {
            return Some(m.total);
        }
    }
    None
}

/// RAM that programs can still take (Linux MemAvailable or Windows ullAvailPhys), or `None`.
pub fn available_ram() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let m = std::fs::read_to_string("/proc/meminfo").ok()?;
        return m.lines().find_map(|l| l.strip_prefix("MemAvailable:")?.trim().strip_suffix("kB")?.trim().parse::<u64>().ok()).map(|k| k << 10);
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemStatus {
            len: u32,
            load: u32,
            total: u64,
            avail: u64,
            rest: [u64; 5],
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(m: *mut MemStatus) -> i32;
        }
        let mut m = MemStatus { len: size_of::<MemStatus>() as u32, load: 0, total: 0, avail: 0, rest: [0; 5] };
        if unsafe { GlobalMemoryStatusEx(&mut m) } != 0 && m.avail > 0 {
            return Some(m.avail);
        }
    }
    #[allow(unreachable_code)]
    None
}

/// The memory limit of this process's cgroup: v2 `memory.max` of its own cgroup or one above it (a container sees
/// its own as the root), else v1 `memory.limit_in_bytes`. `None` without a limit.
#[cfg(target_os = "linux")]
fn cgroup_limit() -> Option<u64> {
    let own = std::fs::read_to_string("/proc/self/cgroup").ok()
        .and_then(|c| c.lines().find_map(|l| l.strip_prefix("0::").map(str::to_owned))).unwrap_or_default();
    let mut dir = std::path::PathBuf::from(format!("/sys/fs/cgroup{}", own.trim_end_matches('/')));
    let read = |p: std::path::PathBuf| std::fs::read_to_string(p).ok()?.trim().parse::<u64>().ok();
    let mut lim: Option<u64> = None;
    loop {
        if let Some(v) = read(dir.join("memory.max")) { lim = Some(lim.map_or(v, |l| l.min(v))); }
        if !dir.pop() || !dir.starts_with("/sys/fs/cgroup") { break; }
    }
    lim.or_else(|| read("/sys/fs/cgroup/memory/memory.limit_in_bytes".into()))
}

/// Usable cap in bytes: `max_ram` if nonzero, else `total - margin`. `None` means unlimited (RAM undetectable).
pub fn ram_cap(margin: u64, max_ram: u64) -> Option<u64> {
    if max_ram > 0 {
        return Some(max_ram);
    }
    Some(total_ram()?.saturating_sub(margin))
}

/// Linux memory pressure, swap and headroom snapshot used by NemoChonk admission. Fields that the
/// kernel does not expose (PSI disabled, `/proc/vmstat` unavailable) stay `None` and admission fails
/// closed unless a caller explicitly treats them as optional.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MemoryPressure {
    pub available: usize,
    pub swap_total: usize,
    pub swap_free: usize,
    pub psi_some_avg10: Option<f32>,
    pub psi_full_avg10: Option<f32>,
    pub swap_in_pages: Option<u64>,
    pub swap_out_pages: Option<u64>,
}

/// Parse `MemAvailable`, `SwapTotal` and `SwapFree` from `/proc/meminfo`. Missing or non-positive
/// `MemAvailable` fails closed; swap fields must be present as well.
pub(crate) fn parse_meminfo_snapshot(text: &str) -> Option<(usize, usize, usize)> {
    let field = |name: &str| -> Option<usize> {
        let line = text.lines().find(|l| l.starts_with(name))?;
        let rest = line.strip_prefix(name)?;
        let kb: usize = rest.split_whitespace().next()?.parse().ok()?;
        kb.checked_mul(1024)
    };
    let available = field("MemAvailable:")?;
    let swap_total = field("SwapTotal:")?;
    let swap_free = field("SwapFree:")?;
    (available > 0 && swap_free <= swap_total).then_some((available, swap_total, swap_free))
}

/// Parse `some` and `full` `avg10` from `/proc/pressure/memory`. Both lines are required.
pub(crate) fn parse_psi(text: &str) -> Option<(f32, f32)> {
    let line = |kind: &str| -> Option<f32> {
        let rest = text.lines().find_map(|l| l.strip_prefix(kind))?;
        rest.split_whitespace().find_map(|f| f.strip_prefix("avg10="))?.parse::<f32>().ok().filter(|v| v.is_finite())
    };
    Some((line("some ")?, line("full ")?))
}

/// Parse swap-in and swap-out page counts from `/proc/vmstat`.
pub(crate) fn parse_swap_io(text: &str) -> Option<(u64, u64)> {
    let field = |name: &str| -> Option<u64> {
        text.lines().find_map(|l| {
            let rest = l.strip_prefix(name)?;
            rest.trim().parse::<u64>().ok()
        })
    };
    Some((field("pswpin ")?, field("pswpout ")?))
}

/// Parse `VmRSS` and `VmHWM` (bytes) from `/proc/self/status`-style text.
pub(crate) fn parse_status_memory(text: &str) -> Option<(usize, usize)> {
    let field = |name: &str| -> Option<usize> {
        let rest = text.lines().find_map(|l| l.strip_prefix(name))?;
        let kb: usize = rest.trim().strip_suffix("kB")?.trim().parse().ok()?;
        kb.checked_mul(1024)
    };
    Some((field("VmRSS:")?, field("VmHWM:")?))
}

/// Current Linux memory/swap/PSI snapshot. Returns `None` when `/proc/meminfo` is unreadable or
/// malformed; PSI and swap-I/O fields stay `None` when those proc files are unavailable.
#[cfg(target_os = "linux")]
pub fn linux_memory_pressure() -> Option<MemoryPressure> {
    let mem = std::fs::read_to_string("/proc/meminfo").ok()?;
    let (available, swap_total, swap_free) = parse_meminfo_snapshot(&mem)?;
    let (psi_some_avg10, psi_full_avg10) = std::fs::read_to_string("/proc/pressure/memory").ok().and_then(|s| parse_psi(&s)).map_or((None, None), |(a, b)| (Some(a), Some(b)));
    let (swap_in_pages, swap_out_pages) = std::fs::read_to_string("/proc/vmstat").ok().and_then(|s| parse_swap_io(&s)).map_or((None, None), |(a, b)| (Some(a), Some(b)));
    Some(MemoryPressure { available, swap_total, swap_free, psi_some_avg10, psi_full_avg10, swap_in_pages, swap_out_pages })
}

/// Non-Linux fallback: only the available-RAM field is portable, pressure/swap telemetry is absent.
#[cfg(not(target_os = "linux"))]
pub fn linux_memory_pressure() -> Option<MemoryPressure> {
    let available = usize::try_from(available_ram()?).ok()?;
    (available > 0).then_some(MemoryPressure { available, swap_total: 0, swap_free: 0, psi_some_avg10: None, psi_full_avg10: None, swap_in_pages: None, swap_out_pages: None })
}

/// Current process `(VmRSS, VmHWM)` in bytes on Linux, when readable.
pub fn process_memory_status() -> Option<(usize, usize)> {
    #[cfg(target_os = "linux")]
    { parse_status_memory(&std::fs::read_to_string("/proc/self/status").ok()?) }
    #[cfg(not(target_os = "linux"))]
    { None }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_max_ram_wins() {
        assert_eq!(ram_cap(512 << 20, 8 << 30), Some(8 << 30));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cgroup_limit_caps_total() {
        if let (Some(t), Some(c)) = (total_ram(), cgroup_limit()) { assert!(t <= c); }
    }

    #[test]
    fn margin_is_subtracted() {
        if let Some(t) = total_ram() {
            assert_eq!(ram_cap(1 << 30, 0), Some(t.saturating_sub(1 << 30)));
        }
    }

    #[test]
    fn memory_pressure_parsers_fail_closed_and_keep_fields() {
        let mem = "MemTotal: 1000 kB\nMemAvailable: 2048 kB\nSwapTotal: 4096 kB\nSwapFree: 1024 kB\n";
        assert_eq!(parse_meminfo_snapshot(mem), Some((2048 * 1024, 4096 * 1024, 1024 * 1024)));
        assert_eq!(parse_meminfo_snapshot("MemAvailable: 0 kB\nSwapTotal: 4096 kB\nSwapFree: 0 kB\n"), None, "zero available fails closed");
        assert_eq!(parse_meminfo_snapshot("MemAvailable: 2048 kB\nSwapTotal: 4096 kB\n"), None, "missing swap fields fail closed");
        assert_eq!(parse_meminfo_snapshot("SwapTotal: 4096 kB\nSwapFree: 1024 kB\n"), None, "missing MemAvailable fails closed");
        // Non-positive or malformed values.
        assert_eq!(parse_meminfo_snapshot("MemAvailable: nope kB\nSwapTotal: 1 kB\nSwapFree: 0 kB\n"), None);

        let psi = "some avg10=1.25 avg60=0.00 avg300=0.00 total=1\nfull avg10=0.50 avg60=0.00 avg300=0.00 total=2\n";
        assert_eq!(parse_psi(psi), Some((1.25, 0.50)));
        assert_eq!(parse_psi("some avg10=1.0 avg60=0 avg300=0 total=0\n"), None, "missing full line fails closed");
        assert_eq!(parse_psi("some avg10=bogus\nfull avg10=0.0\n"), None);

        let vm = "nr_free_pages 1\npswpin 12\npswpout 34\n";
        assert_eq!(parse_swap_io(vm), Some((12, 34)));
        assert_eq!(parse_swap_io("pswpin 12\n"), None, "missing pswpout fails closed");

        let status = "VmHWM: 1234 kB\nVmRSS:  5678 kB\n";
        assert_eq!(parse_status_memory(status), Some((5678 * 1024, 1234 * 1024)));
        assert_eq!(parse_status_memory("VmRSS: bad kB\nVmHWM: 10 kB\n"), None);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_pressure_snapshot_has_positive_available_and_psi_when_exposed() {
        let s = linux_memory_pressure().expect("Linux /proc/meminfo must provide a snapshot");
        assert!(s.available > 0);
        assert!(s.swap_free <= s.swap_total);
        if std::path::Path::new("/proc/pressure/memory").exists() {
            assert!(s.psi_some_avg10.is_some() && s.psi_full_avg10.is_some());
        }
    }
}
