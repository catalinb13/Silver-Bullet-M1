use super::*;

/// Vulkan's QSA gather is opt-in: unset, zero and invalid values keep the tile sweep, a positive threshold turns
/// it on, and an unsupported K/V layout keeps it off.
#[test]
fn vk_qsa_gather_requires_a_positive_explicit_threshold() {
    assert_eq!(super::vk_qsa_gather_min(None, true), None);
    assert_eq!(super::vk_qsa_gather_min(Some("0"), true), None);
    assert_eq!(super::vk_qsa_gather_min(Some("no"), true), None);
    assert_eq!(super::vk_qsa_gather_min(Some(" 8192 "), true), Some(8192));
    assert_eq!(super::vk_qsa_gather_min(Some("8192"), false), None);
}

/// The asked kind of queue family wins wherever the driver lists it; without one, any family with compute does.
#[test]
fn compute_family_takes_the_asked_kind() {
    use vk::QueueFlags as F;
    let pick = |flags: &[F], gfx| super::compute_family(&flags.iter()
        .map(|&f| vk::QueueFamilyProperties { queue_flags: f, ..Default::default() }).collect::<Vec<_>>(), gfx);
    let (both, compute, copy) = (F::GRAPHICS | F::COMPUTE, F::COMPUTE, F::TRANSFER);
    assert_eq!((pick(&[both, copy, compute], true), pick(&[both, copy, compute], false)), (Some(0), Some(2)));
    assert_eq!((pick(&[compute, both], true), pick(&[compute, both], false)), (Some(1), Some(0)));
    assert_eq!((pick(&[copy, compute], true), pick(&[copy, both], false)), (Some(1), Some(1)));
    assert_eq!(pick(&[copy], true), None);
}

/// `attn_prefill_gather` on the device against an fp32 CPU reference built from the same cache words (as the HIP
/// test `attn_prefill_gather_matches`): f16, q8, q4 and q2 K/V rows (`ldkv`/`ldkv4`: the block's f16 scale, the
/// product rounded once to f16), fp32 dots over ascending dims and cells, softmax, gate. Runs once per K/V layout
/// in a child process (the layout is fixed when the device opens): f16, q8, q4, q2 and mixed q4/q2. Cell lists
/// with gaps, dense rows (count -1), a later chunk (steps 40, 3000) and the query groups 1, 2, 8 (Qwen4), 12 and
/// 16 (three and two score scatters a chunk).
#[test]
fn attn_prefill_gather_matches() {
    if std::env::var_os("VK_GATHER_KV").is_none() {
        if Vk::new(0).is_err() { eprintln!("skipping: no Vulkan device"); return }
        for (k, v) in [("f16", "f16"), ("q8", "q8"), ("q4", "q4"), ("q2", "q2"), ("q4", "q2")] {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "vulkan::tests::attn_prefill_gather_matches", "--nocapture", "--test-threads=1"])
                .env("VK_GATHER_KV", format!("{k}-{v}")).env("STRATA_KV_K", k).env("STRATA_KV_V", v)
                .env_remove("STRATA_KV").env_remove("STRATA_KV_Q8").env_remove("STRATA_QSA_GATHER")
                .output().unwrap();
            let err = String::from_utf8_lossy(&out.stderr);
            eprintln!("--- {k}/{v} ---\n{err}");
            assert!(out.status.success() && err.contains("gather vs the fp32 reference"), "gather with {k}/{v} K/V failed");
        }
        return;
    }
    let Ok(vk) = Vk::new(0) else { eprintln!("skipping: no Vulkan device"); return };
    let (km, vm) = (vk.0.kv_k_mode, vk.0.kv_v_mode);
    assert!(km <= 3 && vm <= 3, "the gather test needs f16/q8/q4/q2 K/V, got {km}/{vm}");
    for (nh, nkv, step0, gated) in [(24, 2, 0, false), (16, 16, 0, false), (16, 2, 40, true), (8, 4, 40, true), (32, 2, 40, true), (16, 2, 3000, true)] {
        gather_case(&vk, km, vm, nh, nkv, step0, gated);
    }
}

fn put_byte(buf: &mut [u16], at: usize, v: u8) {
    let sh = (at & 1) * 8;
    buf[at / 2] = (buf[at / 2] & !(0xff << sh)) | ((v as u16) << sh);
}

fn get_byte(buf: &[u16], at: usize) -> u8 { ((buf[at / 2] >> ((at & 1) * 8)) & 0xff) as u8 }

/// Dequantized cache value `off` of row `row` at head width `hd` in K/V mode `m` (0 f16, 1 q8, 2 q4, 3 q2), as
/// `ldkv`/`ldkv4` in common.glsl.
fn kv_val(buf: &[u16], row: usize, hd: usize, off: usize, m: u32) -> f32 {
    let rw = crate::cuda::kv_mode_words(m, hd, hd);
    let rb = row * rw * 2;
    let h16 = |i: usize| half::f16::from_bits(buf[i]).to_f32();
    match m {
        0 => h16(row * rw + off),
        1 => {
            let sc = h16(row * rw + hd / 2 + off / 32);
            let qv = get_byte(buf, rb + off) as i8 as f32;
            half::f16::from_f32(qv * sc).to_f32()
        }
        2 => {
            let b = get_byte(buf, rb + off / 2);
            let q = (if off & 1 == 0 { b & 15 } else { b >> 4 }) as i32 - 8;
            let d = h16(row * rw + hd / 4 + off / 32);
            half::f16::from_f32(q as f32 * d).to_f32()
        }
        3 => {
            let b = get_byte(buf, rb + off / 4);
            let q = (b >> (2 * (off & 3))) & 3;
            let d = h16(row * rw + hd / 8 + off / 32);
            let mn = h16(row * rw + hd / 8 + hd / 32 + off / 32);
            half::f16::from_f32((q as f32).mul_add(d, mn)).to_f32()
        }
        _ => unreachable!(),
    }
}

fn fill_cache(dst: &mut [u16], rows: usize, hd: usize, m: u32, rnd: &mut impl FnMut() -> f32) {
    let rw = crate::cuda::kv_mode_words(m, hd, hd);
    let h16 = |f: f32| half::f16::from_f32(f).to_bits();
    for r in 0..rows {
        let rb = r * rw * 2;
        match m {
            0 => for d in 0..hd { dst[r * rw + d] = h16(rnd() * 0.1); },
            1 => for b in 0..hd / 32 {
                dst[r * rw + hd / 2 + b] = h16((rnd().abs() + 0.05) * 0.01);
                for d in 0..32 { put_byte(dst, rb + 32 * b + d, (rnd() * 25.0) as i8 as u8); }
            },
            2 => {
                for b in 0..hd / 32 { dst[r * rw + hd / 4 + b] = h16((rnd().abs() + 0.05) * 0.02); }
                for j in 0..hd / 2 { put_byte(dst, rb + j, ((rnd() + 0.5) * 255.0) as u8); }
            }
            3 => {
                for b in 0..hd / 32 {
                    dst[r * rw + hd / 8 + b] = h16((rnd().abs() + 0.05) * 0.05);
                    dst[r * rw + hd / 8 + hd / 32 + b] = h16(rnd() * 0.05);
                }
                for j in 0..hd / 4 { put_byte(dst, rb + j, ((rnd() + 0.5) * 255.0) as u8); }
            }
            _ => unreachable!(),
        }
    }
}

fn gather_case(g: &dyn Backend, km: u32, vm: u32, nh: usize, nkv: usize, step0: usize, gated: bool) {
    let (hd, t) = (256usize, 64usize);
    let scale = 1.0 / (hd as f32).sqrt();
    let mut st = 7u32 + (nh * 131 + step0) as u32;
    let mut rnd = || { st = st.wrapping_mul(1664525).wrapping_add(1013904223); (st >> 9) as f32 / 8388608.0 - 0.5 };
    let q: Vec<f32> = (0..t * nh * hd).map(|_| rnd()).collect();
    let qg: Vec<f32> = if gated { (0..t * nh * 2 * hd).map(|_| 4.0 * rnd()).collect() } else { vec![] };
    let rows = (step0 + t) * nkv;
    let mut kc = vec![0u16; rows * crate::cuda::kv_mode_words(km, hd, hd)];
    let mut vc = vec![0u16; rows * crate::cuda::kv_mode_words(vm, hd, hd)];
    fill_cache(&mut kc, rows, hd, km, &mut rnd);
    fill_cache(&mut vc, rows, hd, vm, &mut rnd);
    // Whole 4-cell blocks, ascending, up to sst's 2052 cells; every 16th row dense (qsa_select's count -1).
    let sst = 1 + 2052 + 4;
    let mut sel = vec![0i32; t * sst];
    for r in 0..t {
        let p = (step0 + r) as i32;
        if r % 16 == 15 { sel[r * sst] = -1; continue; }
        let cells: Vec<i32> = (0..=p / 4).filter(|&b| b == 0 || b % 5 != 0)
            .flat_map(|b| [4 * b, 4 * b + 1, 4 * b + 2, 4 * b + 3]).filter(|&c| c <= p).take(2052).collect();
        sel[r * sst] = cells.len() as i32;
        sel[r * sst + 1..r * sst + 1 + cells.len()].copy_from_slice(&cells);
    }
    let mut cpu = vec![0f32; q.len()];
    for r in 0..t {
        let dense = sel[r * sst] < 0;
        let n = if dense { step0 + r + 1 } else { sel[r * sst] as usize };
        let own: Vec<i32> = (0..=(step0 + r) as i32).collect();
        let cells: &[i32] = if dense { &own } else { &sel[r * sst + 1..r * sst + 1 + n] };
        for h in 0..nh {
            let kh = h / (nh / nkv);
            let qrow = &q[r * nh * hd + h * hd..r * nh * hd + (h + 1) * hd];
            let sc: Vec<f32> = cells.iter().map(|&c| (0..hd).map(|d| qrow[d] * kv_val(&kc, c as usize * nkv + kh, hd, d, km)).sum::<f32>() * scale).collect();
            let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = sc.iter().map(|&s| (s - mx).exp()).collect();
            let den: f32 = e.iter().sum();
            for d in 0..hd {
                let a: f32 = cells.iter().enumerate().map(|(j, &c)| e[j] * kv_val(&vc, c as usize * nkv + kh, hd, d, vm)).sum();
                let gate = if gated { 1.0 / (1.0 + (-qg[r * nh * 2 * hd + h * 2 * hd + hd + d]).exp()) } else { 1.0 };
                cpu[r * nh * hd + h * hd + d] = a / den * gate;
            }
        }
    }
    let (gq, gk, gv) = (g.alloc(4 * q.len()).unwrap(), g.alloc(2 * kc.len()).unwrap(), g.alloc(2 * vc.len()).unwrap());
    let (go, gsel, gs) = (g.alloc(4 * q.len()).unwrap(), g.alloc(4 * sel.len()).unwrap(), g.alloc(4).unwrap());
    let gg = g.alloc(4 * qg.len().max(1)).unwrap();
    g.put(&q, &gq, 0).unwrap();
    g.put(&kc, &gk, 0).unwrap();
    g.put(&vc, &gv, 0).unwrap();
    g.put(&sel, &gsel, 0).unwrap();
    g.put(&[step0 as i32], &gs, 0).unwrap();
    if gated { g.put(&qg, &gg, 0).unwrap(); }
    let qga = if gated { gg.addr() } else { 0 };
    g.attn_prefill_gather(gq.addr(), gk.addr(), gv.addr(), qga, go.addr(), gs.addr(), t, nh, nkv, hd, scale, gsel.addr(), sst).unwrap();
    g.sync().unwrap();
    let gather: Vec<f32> = g.get(&go, 0, q.len()).unwrap();
    let wg = gather.iter().zip(&cpu).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    let mag = cpu.iter().map(|v| v.abs()).fold(0f32, f32::max);
    eprintln!("G {} step {step0} gate {gated} K/V {km}/{vm}: gather vs the fp32 reference: max |diff| {wg:e} (max |out| {mag:e})", nh / nkv);
    assert!(mag > 1e-3 && wg < 1e-4, "G {} step {step0} gate {gated} K/V {km}/{vm}: gather vs the fp32 reference: max |diff| = {wg}", nh / nkv);
}

/// `attn_prefill_gather` against the masked tile sweep (`attn_prefill_m`) on the same Q/K/V and the same selected
/// cells, compared on the attention output itself (before the output projection and the following layers). One
/// block selection per row feeds both the sweep's block mask and the gather's cell list, with selected 4-cell
/// blocks on both sides of a 32-key tile boundary (blocks 7 and 8 around key 32) and of a 128-key mask word
/// boundary (blocks 31 and 32 around key 128); 128 queries starting at 96 cross the 64-query tile boundary.
/// Gather reduces in fp32 while the sweep rounds q and the softmax weights to f16, so the two agree only to that
/// rounding.
#[test]
fn attn_prefill_gather_matches_sweep_across_tile_boundary() {
    let Ok(vk) = Vk::new(0) else { eprintln!("skipping: no Vulkan device"); return };
    let g: &dyn Backend = &vk;
    let (km, vm) = (vk.0.kv_k_mode, vk.0.kv_v_mode);
    assert!(km <= 3 && vm <= 3, "the gather test needs f16/q8/q4/q2 K/V, got {km}/{vm}");
    let (hd, nh, nkv, step0, t) = (256usize, 24usize, 2usize, 96usize, 128usize);
    let scale = 1.0 / (hd as f32).sqrt();
    let mut st = 0x5eedu32;
    let mut rnd = || { st = st.wrapping_mul(1664525).wrapping_add(1013904223); (st >> 9) as f32 / 8388608.0 - 0.5 };
    let q: Vec<f32> = (0..t * nh * hd).map(|_| 4.0 * rnd()).collect();
    let qg: Vec<f32> = (0..t * nh * 2 * hd).map(|_| 4.0 * rnd()).collect();
    let rows = (step0 + t) * nkv;
    let mut kc = vec![0u16; rows * crate::cuda::kv_mode_words(km, hd, hd)];
    let mut vc = vec![0u16; rows * crate::cuda::kv_mode_words(vm, hd, hd)];
    fill_cache(&mut kc, rows, hd, km, &mut rnd);
    fill_cache(&mut vc, rows, hd, vm, &mut rnd);
    let (sst, mw) = (1 + 2052 + 4, (step0 + t).div_ceil(128) + 1);
    let mrows = t.next_multiple_of(64);
    let mut sel = vec![0i32; t * sst];
    let mut mask = vec![0u32; mrows * mw];
    let (mut cross32, mut cross128) = (0usize, 0usize);
    for r in 0..t {
        let p = step0 + r;
        let blocks: Vec<usize> = (0..=p / 4)
            .filter(|&b| 4 * b + 3 <= p && (b == 0 || b % 3 == 0 || matches!(b, 7 | 8 | 15 | 16 | 31 | 32))).collect();
        if blocks.iter().any(|&b| 4 * b + 3 < 32) && blocks.iter().any(|&b| 4 * b >= 32) { cross32 += 1; }
        if blocks.iter().any(|&b| 4 * b + 3 < 128) && blocks.iter().any(|&b| 4 * b >= 128) { cross128 += 1; }
        let cells: Vec<i32> = blocks.iter().flat_map(|&b| [4 * b as i32, 4 * b as i32 + 1, 4 * b as i32 + 2, 4 * b as i32 + 3]).collect();
        assert!(!cells.is_empty() && cells.len() < sst);
        sel[r * sst] = cells.len() as i32;
        sel[r * sst + 1..r * sst + 1 + cells.len()].copy_from_slice(&cells);
        for &b in &blocks { mask[r * mw + (b >> 5)] |= 1u32 << (b & 31); }
    }
    assert!(cross32 > 0 && cross128 > 0, "no row selects cells on both sides of the 32-key and 128-key boundaries");
    let (gq, gk, gv, gg) = (g.alloc(4 * q.len()).unwrap(), g.alloc(2 * kc.len()).unwrap(), g.alloc(2 * vc.len()).unwrap(), g.alloc(4 * qg.len()).unwrap());
    let (gm, gsel, gs) = (g.alloc(4 * mask.len()).unwrap(), g.alloc(4 * sel.len()).unwrap(), g.alloc(4).unwrap());
    let (gom, gog) = (g.alloc(4 * q.len()).unwrap(), g.alloc(4 * q.len()).unwrap());
    g.put(&q, &gq, 0).unwrap();
    g.put(&kc, &gk, 0).unwrap();
    g.put(&vc, &gv, 0).unwrap();
    g.put(&qg, &gg, 0).unwrap();
    g.put(&mask, &gm, 0).unwrap();
    g.put(&sel, &gsel, 0).unwrap();
    g.put(&[step0 as i32], &gs, 0).unwrap();
    g.attn_prefill_m(gq.addr(), gk.addr(), gv.addr(), gg.addr(), gom.addr(), gs.addr(), t, nh, nkv, hd, scale, gm.addr(), mw, 0, 0).unwrap();
    g.sync().unwrap();
    let sweep: Vec<f32> = g.get(&gom, 0, q.len()).unwrap();
    g.attn_prefill_gather(gq.addr(), gk.addr(), gv.addr(), gg.addr(), gog.addr(), gs.addr(), t, nh, nkv, hd, scale, gsel.addr(), sst).unwrap();
    g.sync().unwrap();
    let gather: Vec<f32> = g.get(&gog, 0, q.len()).unwrap();
    assert!(sweep.iter().all(|v| v.is_finite()), "sweep output contains non-finite values");
    assert!(gather.iter().all(|v| v.is_finite()), "gather output contains non-finite values");
    let diff = gather.iter().zip(&sweep).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let mag = gather.iter().map(|v| v.abs()).fold(0f32, f32::max);
    eprintln!("gather vs sweep across the 32/128-key and 64-query tile boundaries: max |diff| {diff:e} (max |out| {mag:e})");
    assert!(mag > 1e-3, "attention output is too small to compare: max |out| {mag:e}");
    assert!(diff <= 5e-3 * mag.max(1e-3), "gather vs sweep across tile boundaries: max |diff| {diff:e} of max |out| {mag:e}");
}

#[test]
fn fixed_subgroup_without_size_requests() {
    assert!(supported_subgroup(32, 32, 32, false));
    assert!(supported_subgroup(64, 64, 64, false));
    assert!(!supported_subgroup(32, 32, 64, false));
    assert!(!supported_subgroup(16, 16, 16, false));
    assert!(!supported_subgroup(16, 64, 32, false));
    assert!(supported_subgroup(16, 64, 16, true));
}

#[test]
fn buffer_size_covers_partial_words() {
    for n in 0..=4 { assert_eq!(buffer_size(n), 4); }
    for n in 5..=8 { assert_eq!(buffer_size(n), 8); }
    assert_eq!(buffer_size((1usize << 32) + 1), (1u64 << 32) + 4);
}

#[test]
fn igpu_heaps_combines_vram_and_gtt_without_duplicates_or_uncached() {
    let mut m = vk::PhysicalDeviceMemoryProperties::default();
    m.memory_heap_count = 3;
    m.memory_heaps[0] = vk::MemoryHeap { size: 512 << 20, flags: vk::MemoryHeapFlags::DEVICE_LOCAL };
    m.memory_heaps[1] = vk::MemoryHeap { size: 16 << 30, flags: vk::MemoryHeapFlags::empty() };
    m.memory_heaps[2] = vk::MemoryHeap { size: 256 << 20, flags: vk::MemoryHeapFlags::empty() };
    m.memory_type_count = 5;
    // Heap 0: DEVICE_LOCAL (512 MB BIOS carveout on Radeon 890M)
    m.memory_types[0] = vk::MemoryType { property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL, heap_index: 0 };
    // Heap 0 duplicate: DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT
    m.memory_types[1] = vk::MemoryType {
        property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        heap_index: 0,
    };
    // Heap 1: GTT HOST_VISIBLE | HOST_COHERENT | HOST_CACHED (16 GB unified LPDDR)
    m.memory_types[2] = vk::MemoryType {
        property_flags: vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_CACHED,
        heap_index: 1,
    };
    // Heap 2: AMD device-coherent / uncached only (flags 0xc0) — must be excluded
    m.memory_types[3] = vk::MemoryType {
        property_flags: vk::MemoryPropertyFlags::from_raw(0xc6),
        heap_index: 2,
    };
    // Heap 1 duplicate: HOST_VISIBLE | HOST_COHERENT
    m.memory_types[4] = vk::MemoryType {
        property_flags: vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        heap_index: 1,
    };
    assert_eq!(igpu_heaps(&m), vec![0, 1]);
}

#[test]
fn drm_free_reads_the_matching_cards_sysfs_counters() {
    let root = std::env::temp_dir().join(format!("strata-drm-free-{}", std::process::id()));
    // A card with other IDs next to a matching one.
    for (card, vendor, device) in [("card0", "0x8086", "0x4680"), ("card2", "0x1002", "0x66a0")] {
        let dev = root.join(card).join("device");
        std::fs::create_dir_all(&dev).unwrap();
        std::fs::write(dev.join("vendor"), format!("{vendor}\n")).unwrap();
        std::fs::write(dev.join("device"), format!("{device}\n")).unwrap();
    }
    let matched = root.join("card2").join("device");
    std::fs::write(matched.join("mem_info_vram_total"), "34342961152\n").unwrap();
    std::fs::write(matched.join("mem_info_vram_used"), "26446422016\n").unwrap();
    // The render node of the same card: its device/ is a symlink to the same PCI directory.
    #[cfg(unix)]
    {
        let rn = root.join("renderD129").join("device");
        std::fs::create_dir_all(rn.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(matched, rn).unwrap();
    }
    // The same IDs on a card with no counters: found first or not, it must not spoil the match.
    let bare = root.join("card3").join("device");
    std::fs::create_dir_all(&bare).unwrap();
    std::fs::write(bare.join("vendor"), "0x1002\n").unwrap();
    std::fs::write(bare.join("device"), "0x66a0\n").unwrap();
    let dev = drm_device(0x1002, 0x66a0, &root).unwrap();
    assert_eq!(drm_free(&dev), Some(34342961152 - 26446422016));
    std::fs::write(dev.join("mem_info_vram_used"), "34342961150").unwrap();
    assert_eq!(drm_free(&dev), Some(2));
    assert_eq!(drm_device(0x1002, 0x4680, &root), None, "no card carries both IDs");
    assert_eq!(drm_device(0x9999, 0x66a0, &root), None, "no such card");
    // A second card with the same IDs and counters: nothing says which one the device is — no guess.
    let twin = root.join("card4").join("device");
    std::fs::create_dir_all(&twin).unwrap();
    std::fs::write(twin.join("vendor"), "0x1002\n").unwrap();
    std::fs::write(twin.join("device"), "0x66a0\n").unwrap();
    std::fs::write(twin.join("mem_info_vram_total"), "34342961152\n").unwrap();
    std::fs::write(twin.join("mem_info_vram_used"), "10000000000\n").unwrap();
    assert_eq!(drm_device(0x1002, 0x66a0, &root), None, "two identical cards: ambiguous");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn mem_type_ok_serves_host_allocations_from_device_local_types_on_an_intel_uma_igpu() {
    // Intel Arc 140T (vulkaninfo): one DEVICE_LOCAL heap, three types, every one DEVICE_LOCAL,
    // two host-visible, no plain host-visible type. A HOST want must not come back empty-handed.
    let device_local = vk::MemoryPropertyFlags::DEVICE_LOCAL;
    let coherent = device_local | vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let cached = coherent | vk::MemoryPropertyFlags::HOST_CACHED;
    assert!(!mem_type_ok(device_local, HOST[0], true)); // not host-visible: unusable for HOST anywhere
    assert!(!mem_type_ok(coherent, HOST[0], true)); // missing HOST_CACHED
    assert!(mem_type_ok(cached, HOST[0], true));
    assert!(mem_type_ok(coherent, HOST[1], true));
    assert!(mem_type_ok(device_local, DEVICE[0], true));
    // On a discrete GPU the old rule stands: DEVICE_LOCAL types serve no HOST allocation.
    assert!(!mem_type_ok(cached, HOST[0], false));
    assert!(mem_type_ok(
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_CACHED,
        HOST[0],
        false
    ));
}

#[test]
fn device_local_heaps_sums_all_heaps_when_vram_is_split_around_the_bar_aperture() {
    let mut m = vk::PhysicalDeviceMemoryProperties::default();
    m.memory_heap_count = 3;
    // Heap 0: main device-local VRAM
    m.memory_heaps[0] = vk::MemoryHeap { size: 24 << 30, flags: vk::MemoryHeapFlags::DEVICE_LOCAL };
    // Heap 1: host/GTT heap
    m.memory_heaps[1] = vk::MemoryHeap { size: 4 << 30, flags: vk::MemoryHeapFlags::empty() };
    // Heap 2: second device-local heap — the BAR-visible window
    // (resizable BAR smaller than total VRAM splits VRAM around the aperture)
    m.memory_heaps[2] = vk::MemoryHeap { size: 8 << 30, flags: vk::MemoryHeapFlags::DEVICE_LOCAL };
    assert_eq!(device_local_heaps(&m), vec![0, 2]);
}

#[test]
fn device_local_heaps_single_heap_card_unchanged() {
    let mut m = vk::PhysicalDeviceMemoryProperties::default();
    m.memory_heap_count = 2;
    m.memory_heaps[0] = vk::MemoryHeap { size: 24 << 30, flags: vk::MemoryHeapFlags::DEVICE_LOCAL };
    m.memory_heaps[1] = vk::MemoryHeap { size: 4 << 30, flags: vk::MemoryHeapFlags::empty() };
    assert_eq!(device_local_heaps(&m), vec![0]);
}

#[test]
fn device_local_heaps_skips_the_small_bar_window() {
    // NVIDIA without resizable BAR: all of VRAM in heap 0, and a 246 MiB DEVICE_LOCAL window into it in heap 2.
    let mut m = vk::PhysicalDeviceMemoryProperties::default();
    m.memory_heap_count = 3;
    m.memory_heaps[0] = vk::MemoryHeap { size: 12 << 30, flags: vk::MemoryHeapFlags::DEVICE_LOCAL };
    m.memory_heaps[1] = vk::MemoryHeap { size: 16 << 30, flags: vk::MemoryHeapFlags::empty() };
    m.memory_heaps[2] = vk::MemoryHeap { size: 246 << 20, flags: vk::MemoryHeapFlags::DEVICE_LOCAL };
    assert_eq!(device_local_heaps(&m), vec![0]);
}

#[test]
fn topk_rows_shared_memory_fits_16kb() {
    for final_pass in [0u32, 1] {
        let smem = spv_smem::shared_bytes("topk_rows", &[0, final_pass], 0).unwrap();
        assert!(smem <= 16384, "topk_rows pass {final_pass} needs {smem} bytes of shared memory");
    }
}

#[test]
fn vulkan_q4_dflash_soa_matches_cpu() {
    let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    let (rows, cols, nt) = (32usize, 256usize, 2usize);
    let nb = cols / 32;
    let n = rows * nb;
    let mut raw = vec![0u8; n * 18];
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    for i in 0..n {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        let d = half::f16::from_f32(((s & 0xff) as f32 - 128.0) / 64.0);
        raw[i * 16..i * 16 + 16].copy_from_slice(&(s as u128).to_le_bytes()[..16]);
        raw[n * 16 + i * 2..n * 16 + i * 2 + 2].copy_from_slice(&d.to_le_bytes());
    }
    let x: Vec<f32> = (0..nt * cols).map(|i| ((i % 23) as f32 - 11.0) * 0.03125).collect();
    let x16: Vec<u8> = x.iter().flat_map(|&v| half::f16::from_f32(v).to_le_bytes()).collect();
    let wb = vk.alloc(raw.len()).unwrap();
    vk.htod(&raw, &wb, 0).unwrap();
    let xb = vk.alloc(x16.len()).unwrap();
    vk.htod(&x16, &xb, 0).unwrap();
    let yb = vk.alloc(nt * rows * 4).unwrap();
    let (wp, xp, yp) = (wb.addr(), xb.addr(), yb.addr());
    vk.run("gemvn_q4_f16_m2_soa", &[], [rows / 16, 1, 1],
        &[&wp, &xp, &yp, &(rows as u32), &(cols as u32), &(cols as u32), &(rows as u32), &(nt as u32), &1.0f32]).unwrap();
    let mut out = vec![0f32; nt * rows];
    let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), nt * rows * 4) };
    vk.dtoh(&yb, 0, bytes).unwrap();
    for m in 0..nt {
        for row in 0..rows {
            let mut want = 0f32;
            for b in 0..nb {
                let i = row * nb + b;
                let d = half::f16::from_le_bytes([raw[n * 16 + i * 2], raw[n * 16 + i * 2 + 1]]).to_f32();
                for j in 0..32 {
                    let back = raw[i * 16 + (j & 15)];
                    let q = if j < 16 { back & 15 } else { back >> 4 };
                    want += ((q as i32 - 8) as f32 * d) * x[m * cols + b * 32 + j];
                }
            }
            let got = out[m * rows + row];
            assert!((got - want).abs() <= 0.05 * want.abs().max(1.0), "row {row} m {m}: got {got}, want {want}");
        }
    }
}

#[test]
fn vulkan_gemvn_nt1_accepts_larger_token_stride_with_soa_weights() {
    // GDN's interleaved q/k/v projection passes a token stride (the full qkv width) that is
    // larger than each matrix's rows. For nt=1 the stride is never applied; it must still
    // select the SoA fast kernel instead of gemv_q, which cannot read SoA weights.
    let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    if !vk.fast_float_gemv(GgmlType::Q8_0) || std::env::var_os("STRATA_VK_COOP_A8").is_none() {
        eprintln!("SKIP: needs the SoA fast GEMV path (STRATA_VK_COOP_A8=1, as in run-nemochonk-q3.sh)");
        return;
    }
    let (rows, cols) = (16usize, 256usize);
    let nb = cols / GgmlType::Q8_0.block_elems();
    let mut raw = vec![0u8; rows * nb * 34];
    for blk in 0..rows * nb {
        raw[blk * 34..blk * 34 + 2].copy_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
        raw[blk * 34 + 2..blk * 34 + 34].fill(1);
    }
    let src = vk.alloc(raw.len()).unwrap();
    vk.htod(&raw, &src, 0).unwrap();
    let dst = vk.alloc(raw.len()).unwrap();
    vk.repack_soa(GgmlType::Q8_0, rows, cols, 1, raw.len(), src.addr(), dst.addr()).unwrap();
    vk.sync().unwrap();
    let w = GpuTensor::new(GgmlType::Q8_0, rows, cols, dst).with_soa(true);
    let xb = vk.alloc(4 * cols).unwrap();
    let xv = vec![1.0f32; cols];
    let xbytes = unsafe { std::slice::from_raw_parts(xv.as_ptr().cast::<u8>(), xv.len() * 4) };
    vk.htod(xbytes, &xb, 0).unwrap();
    vk.sync().unwrap();
    let stride = rows * 3;
    let yb = vk.alloc(4 * stride).unwrap();
    let b = &vk as &dyn Backend;
    let yb2 = vk.alloc(4 * rows).unwrap();
    b.gemv(&w, xb.addr(), yb2.addr()).unwrap();
    let want = b.get::<f32>(&yb2, 0, rows).unwrap();
    assert!(want.iter().all(|v| v.is_finite()), "reference gemv produced non-finite values: {want:?}");
    b.gemvn(&w, xb.addr(), cols, yb.addr(), stride, 1).unwrap();
    let got = b.get::<f32>(&yb, 0, rows).unwrap();
    for (row, (&v, &w)) in got.iter().zip(&want).enumerate() {
        assert!(v.is_finite() && (v - w).abs() <= 1e-4 * w.abs().max(1.0),
            "row {row}: gemvn {v}, direct gemv {w}");
    }
}

#[test]
fn vulkan_topk_rows_matches_cpu() {
    let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    let n = 248_320usize;
    let rows = 4usize;
    let k = 32usize;
    let mut data = vec![0f32; rows * n];
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    for v in &mut data {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        *v = ((s >> 40) as f32 / (1u64 << 24) as f32) * 20.0 - 10.0;
    }
    // Row 1: deliberate ties
    data[n + 500] = 15.0; data[n + 100] = 15.0; data[n + 90000] = 15.0;
    // Row 2: adversarial — 14 top entries all mapped to thread 0 in workgroup 0 (i = 256 * 32 * m)
    for m in 0..14 { data[2 * n + m * 256 * 32] = 50.0 - m as f32 * 0.25; }
    let buf = vk.alloc(rows * n * 4).unwrap();
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), data.len() * 4) };
    vk.htod(bytes, &buf, 0).unwrap();
    let got = vk.topk_rows(buf.addr(), n, rows, k).unwrap().expect("Some topk");
    let mut times = Vec::new();
    for i in 0..25 {
        let start = std::time::Instant::now();
        let single = vk.topk_rows(buf.addr(), n, rows, 1).unwrap().unwrap();
        if i >= 4 { times.push(start.elapsed()); }
        for r in 0..rows { assert_eq!(single[r], got[r * k]); }
    }
    times.sort();
    eprintln!("single dispatch enabled {}, top-1 median {:?}", vk.0.single_top1, times[10]);
    assert_eq!(got.len(), rows * k);
    for r in 0..rows {
        let row = &data[r * n..(r + 1) * n];
        let mut idx: Vec<(u32, f32)> = row.iter().enumerate().map(|(i, &v)| (i as u32, v)).collect();
        idx.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let expect = &idx[..k];
        let actual = &got[r * k..(r + 1) * k];
        assert_eq!(actual, expect, "row {r} mismatch");
    }
    // Short rows leave many empty partitions. Ignore NaNs, prefer the
    // earlier signed zero on ties and fall back if no finite winner exists.
    let b = &vk as &dyn Backend;
    b.put(&[f32::NAN, -0.0, 0.0, -1.0], &buf, 0).unwrap();
    let winner = vk.topk_rows(buf.addr(), 4, 1, 1).unwrap().unwrap();
    assert_eq!(winner[0].0, 1);
    assert_eq!(winner[0].1.to_bits(), (-0.0f32).to_bits());
    assert!(vk.topk_rows(buf.addr(), 1, 1, 1).unwrap().is_none());
}


#[test]
fn host_readback_requires_pending_work_outside_recording() {
    assert!(check_readback(false, false, false, true).is_ok());
    assert!(check_readback(false, false, false, false).is_err());
    assert!(check_readback(true, false, false, true).is_err());
    assert!(check_readback(false, true, false, true).is_err());
    assert!(check_readback(false, false, true, true).is_err());
}

/// Hold the second submission behind the unused transfer timeline. Even if the
/// waiter regresses to waiting for all work, release the gate before asserting.
#[test]
#[ignore = "requires Vulkan hardware"]
fn host_readback_waits_only_for_the_requested_submission() -> anyhow::Result<()> {
    let gpu = Vk::new(0)?;
    gpu.sync()?;
    assert!(gpu.kick_signal().is_err());
    gpu.batch(&mut || { assert!(gpu.kick_signal().is_err()); Ok(()) })?;
    gpu.graph(42, &mut || { assert!(gpu.kick_signal().is_err()); Ok(()) })?;
    if gpu.beside_overlaps() {
        gpu.beside(&mut || { assert!(gpu.kick_signal().is_err()); Ok(()) })?;
    }
    if gpu.copy_beside_overlaps() {
        gpu.copy_beside(&mut || { assert!(gpu.kick_signal().is_err()); Ok(()) })?;
        gpu.copy_independent(&mut || { assert!(gpu.kick_signal().is_err()); Ok(()) })?;
        gpu.copy_join()?;
    }
    let (a, pa) = gpu.host_mailbox(64)?;
    let (b, pb) = gpu.host_mailbox(64)?;
    let ones = (&gpu as &dyn Backend).zeros::<f32>(64)?;
    (&gpu as &dyn Backend).put(&[1.0f32; 64], &ones, 0)?;
    gpu.add(a.addr(), ones.addr(), 64)?;
    let first = gpu.kick_signal()?.unwrap();
    let wait = gpu.signal_waiter().unwrap();
    let foreign = HostSignal { timeline: Arc::new(()), value: first.value };
    assert!(wait(foreign).is_err());
    gpu.add(b.addr(), ones.addr(), 64)?;
    let gate = gpu.0.st().tval + 1;
    gpu.0.st().twait = gate;
    let second = gpu.kick_signal()?.unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let value = first.value();
    let worker = wait.clone();
    std::thread::spawn(move || { let _ = tx.send(worker(first)); });
    let result = rx.recv_timeout(std::time::Duration::from_secs(5));
    unsafe {
        gpu.0.dev.signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(gpu.0.tsem).value(gate))?;
    }
    result??;
    assert!(second.value() > value && value > 0);
    for i in 0..64 { assert_eq!(unsafe { pa.cast::<f32>().add(i).read_volatile() }, 1.0); }
    drop(gpu);
    wait(second)?;
    for i in 0..64 { assert_eq!(unsafe { pb.cast::<f32>().add(i).read_volatile() }, 1.0); }
    Ok(())
}

#[test]
fn vulkan_copy_beside_and_independent_round_trip() {
    let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    let overlaps = vk.copy_beside_overlaps();
    eprintln!("vulkan_copy_beside_and_independent_round_trip: copy_beside_overlaps={overlaps} tq={}", vk.0.tq.is_some());
    let to_bytes = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
    let read_f32 = |vk: &Vk, b: &Buf, n: usize| -> Vec<f32> {
        let mut out = vec![0f32; n];
        let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), n * 4) };
        vk.dtoh(b, 0, dst).unwrap();
        out
    };
    // Small (<= 64 KB, would otherwise inline via cmd_update_buffer) and large (> 64 KB, staged).
    let n_small = 1024usize;
    let n_large = 32768usize;
    let small_src: Vec<f32> = (0..n_small).map(|i| (i as f32) * 0.25 + 1.0).collect();
    let large_src: Vec<f32> = (0..n_large).map(|i| ((i % 97) as f32) * 0.5 - 10.0).collect();
    let ones_s = vec![2.0f32; n_small];
    let ones_l = vec![3.0f32; n_large];
    let dst_s = vk.alloc(n_small * 4).unwrap();
    let dst_l = vk.alloc(n_large * 4).unwrap();
    let acc_s = vk.alloc(n_small * 4).unwrap();
    let acc_l = vk.alloc(n_large * 4).unwrap();
    vk.htod(to_bytes(&ones_s), &acc_s, 0).unwrap();
    vk.htod(to_bytes(&ones_l), &acc_l, 0).unwrap();
    // 1. copy_beside orders after prior compute and routes both small (<= 64 KB) and large copies to the transfer queue.
    let t0 = vk.0.st().tval;
    vk.add(acc_s.addr(), acc_s.addr(), n_small).unwrap();
    vk.copy_beside(&mut || vk.htod(to_bytes(&small_src), &dst_s, 0)).unwrap();
    let (t1, cw1) = { let st = vk.0.st(); (st.tval, st.cwait) };
    vk.copy_beside(&mut || vk.htod(to_bytes(&large_src), &dst_l, 0)).unwrap();
    let (t2, cw2) = { let st = vk.0.st(); (st.tval, st.cwait) };
    vk.copy_join().unwrap();
    let tw1 = vk.0.st().twait;
    if overlaps {
        assert!(t1 > t0 && cw1 == t1, "small copy_beside did not submit to transfer queue: t0={t0} t1={t1} cw1={cw1}");
        assert!(t2 > t1 && cw2 == t2 && tw1 >= t2, "large copy_beside/copy_join did not arm twait: t1={t1} t2={t2} cw2={cw2} tw1={tw1}");
    }
    vk.add(acc_s.addr(), dst_s.addr(), n_small).unwrap();
    vk.add(acc_l.addr(), dst_l.addr(), n_large).unwrap();
    let got_s = read_f32(&vk, &acc_s, n_small);
    let got_l = read_f32(&vk, &acc_l, n_large);
    for i in 0..n_small { assert_eq!(got_s[i], 4.0 + small_src[i], "copy_beside small[{i}]"); }
    for i in 0..n_large { assert_eq!(got_l[i], 3.0 + large_src[i], "copy_beside large[{i}]"); }

    // 2. copy_independent overlaps independent transfers with queued compute and preserves twait across copy_join.
    let small2: Vec<f32> = (0..n_small).map(|i| (i as f32) * 0.125 - 5.0).collect();
    let large2: Vec<f32> = (0..n_large).map(|i| ((i % 53) as f32) * 0.25 + 7.0).collect();
    let t3 = vk.0.st().tval;
    vk.add(acc_s.addr(), acc_s.addr(), n_small).unwrap();
    vk.copy_independent(&mut || {
        vk.htod(to_bytes(&small2), &dst_s, 0)?;
        vk.htod(to_bytes(&large2), &dst_l, 0)
    }).unwrap();
    let (t4, cw4) = { let st = vk.0.st(); (st.tval, st.cwait) };
    vk.copy_join().unwrap();
    let tw2 = vk.0.st().twait;
    if overlaps {
        assert!(t4 > t3 && cw4 == t4 && tw2 >= t4, "copy_independent/copy_join did not arm twait: t3={t3} t4={t4} cw4={cw4} tw2={tw2}");
    }
    eprintln!("vulkan_copy_beside_and_independent_round_trip: tval={t0}->{t1}->{t2}->{t4} twait=({tw1},{tw2})");
    vk.add(acc_s.addr(), dst_s.addr(), n_small).unwrap();
    vk.add(acc_l.addr(), dst_l.addr(), n_large).unwrap();
    let got_s2 = read_f32(&vk, &acc_s, n_small);
    let got_l2 = read_f32(&vk, &acc_l, n_large);
    for i in 0..n_small { assert_eq!(got_s2[i], 2.0 * (4.0 + small_src[i]) + small2[i], "copy_independent small[{i}]"); }
    for i in 0..n_large { assert_eq!(got_l2[i], (3.0 + large_src[i]) + large2[i], "copy_independent large[{i}]"); }
}

#[test]
fn aurora_gpu_memory_dual_ledger_parsing() {
    let sample = "\
limit 65157448704
client_limit 64631985408
held_limit 33629650944
unreclaimable_limit 45063732264
client_unreclaimable_limit 33629650944
user_committed 20000000000
user_unreclaimable 12000000000
private_held 8000000000
";
    let m = parse_aurora_gpu_memory(sample).unwrap();
    assert_eq!(m.commit_free(), 64631985408 - 20000000000);
    assert_eq!(m.held_free(), 33629650944 - 8000000000);
    assert_eq!(m.unreclaimable_free(), 33629650944 - 12000000000);
    assert!(parse_aurora_gpu_memory("unrelated 1\n").is_none());
}

#[test]
fn uma_zero_after_dirty_reuse() {
    let Ok(gpu) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    eprintln!("zero allocation feature: {}", gpu.0.zero_alloc);
    let b = &gpu as &dyn Backend;
    for n in [1024, 262144] {
        let dirty = vec![0xdead_beefu32; n];
        for _ in 0..4 {
            let buf = b.alloc(n * 4).unwrap();
            assert!(b.get::<u32>(&buf, 0, n).unwrap().iter().all(|&x| x == 0));
            b.put(&dirty, &buf, 0).unwrap();
            assert_eq!(b.get::<u32>(&buf, 0, n).unwrap(), dirty);
            // Also verify HOST_CACHED ZERO_ALLOC reuse and direct UMA htod/dtoh round-trip.
            let hbuf = b.alloc_host(n * 4).unwrap();
            assert!(b.get::<u32>(&hbuf, 0, n).unwrap().iter().all(|&x| x == 0));
            b.put(&dirty, &hbuf, 0).unwrap();
            assert_eq!(b.get::<u32>(&hbuf, 0, n).unwrap(), dirty);
        }
    }
}

#[test]
fn uma_readback_compute_and_views() {
    let Ok(gpu) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    if !gpu.0.direct_readback { eprintln!("SKIP: direct readback disabled"); return; }
    let b = &gpu as &dyn Backend;
    let n = 131072;
    let y = b.alloc(n * 4).unwrap();
    b.put(&vec![1.0f32; n], &y, 0).unwrap();
    // Alternate paths to reduce clock/temperature bias. Timings are diagnostic only.
    let x = b.alloc_readback(n * 4).unwrap();
    let staged = b.alloc(n * 4).unwrap();
    let mut times = [Vec::new(), Vec::new()];
    for i in 1..=40 {
        for j in [i % 2, 1 - i % 2] {
            let buf = [&staged, &x][j];
            let t = std::time::Instant::now();
            b.add(buf.addr(), y.addr(), n).unwrap();
            let got = b.get::<f32>(buf, 0, n).unwrap();
            if i > 5 { times[j].push(t.elapsed()); }
            assert!(got.iter().all(|&v| v == i as f32));
        }
    }
    for (name, mut samples) in ["staged", "direct"].into_iter().zip(times) {
        samples.sort();
        eprintln!("{name} add + read 512 KiB median {:?}", samples[samples.len()/2]);
    }
    let view = Buf::new(x.addr() + 16, 32, x);
    b.put(&[123.0f32], &view, 2).unwrap();
    assert_eq!(b.get::<f32>(&view, 1, 3).unwrap(), [40.0, 123.0, 40.0]);
    drop(view);
    assert!(gpu.0.st().readbacks.is_empty());
}

#[test]
fn dtoh_orders_after_compute_write() {
    let Ok(gpu) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    let b = &gpu as &dyn Backend;
    let n = 4096usize;
    let x = b.zeros::<f32>(n).unwrap();
    let y = b.alloc(4 * n).unwrap();
    b.put(&vec![1.0f32; n], &y, 0).unwrap();
    b.sync().unwrap();
    for i in 1..=32u32 {
        b.add(x.addr(), y.addr(), n).unwrap();
        let got = b.get::<f32>(&x, 0, n).unwrap();
        assert!(got.iter().all(|&v| v == i as f32), "immediate dtoh missed compute write at iteration {i}");
    }
}

#[test]
fn dtod_orders_after_compute_write() {
    let Ok(gpu) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    let b = &gpu as &dyn Backend;
    let n = 4096usize;
    let x = b.zeros::<f32>(n).unwrap();
    let y = b.alloc(4 * n).unwrap();
    let z = b.zeros::<f32>(n).unwrap();
    b.put(&vec![1.0f32; n], &y, 0).unwrap();
    b.sync().unwrap();
    for i in 1..=32u32 {
        b.add(x.addr(), y.addr(), n).unwrap();
        b.dtod(&x, 0, &z, 0, 4 * n).unwrap();
        let got = b.get::<f32>(&z, 0, n).unwrap();
        assert!(got.iter().all(|&v| v == i as f32), "immediate dtod missed compute write at iteration {i}: first {}", got[0]);
    }
}

#[test]
fn htod_large_orders_after_compute_write() {
    let Ok(gpu) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    let b = &gpu as &dyn Backend;
    let n = 81920usize;
    let x = b.zeros::<f32>(n).unwrap();
    let y = b.alloc(4 * n).unwrap();
    b.put(&vec![1.0f32; n], &y, 0).unwrap();
    b.sync().unwrap();
    for i in 1..=16u32 {
        b.add(x.addr(), y.addr(), n).unwrap();
        let src = vec![100.0f32 + i as f32; n];
        b.put(&src, &x, 0).unwrap();
        let got = b.get::<f32>(&x, 0, n).unwrap();
        assert!(got.iter().all(|&v| v == 100.0 + i as f32), "large htod missed overwrite at iteration {i}: first {}", got[0]);
    }
}

#[test]
fn memset_orders_after_compute_write() {
    let Ok(gpu) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    let b = &gpu as &dyn Backend;
    let n = 81920usize;
    let x = b.zeros::<f32>(n).unwrap();
    let y = b.alloc(4 * n).unwrap();
    b.put(&vec![1.0f32; n], &y, 0).unwrap();
    b.sync().unwrap();
    for i in 1..=16u32 {
        b.add(x.addr(), y.addr(), n).unwrap();
        let buf = Buf::new(x.addr(), 4 * n, ());
        b.memset(&buf).unwrap();
        let got = b.get::<f32>(&x, 0, n).unwrap();
        assert!(got.iter().all(|&v| v == 0.0), "memset missed overwrite at iteration {i}: first {}", got[0]);
    }
}

/// Dependent compute dispatches inside one batch must be separated by `order_dispatch`; without it
/// they may overlap on a driver that does not serialize a batch. A repeated in-place `x += 1` chain is
/// deterministic and equals the round count only when every increment observes the previous one.
#[test]
fn batch_order_dispatch_orders_dependent_compute() {
    let Ok(gpu) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    let b = &gpu as &dyn Backend;
    let n = 1 << 20;
    let rounds = 8u32;
    let x = b.zeros::<f32>(n).unwrap();
    let y = b.alloc(4 * n).unwrap();
    b.put(&vec![1.0f32; n], &y, 0).unwrap();
    b.sync().unwrap();
    b.batch(&mut || {
        for r in 1..=rounds {
            b.add(x.addr(), y.addr(), n)?;
            if r < rounds { b.order_dispatch()?; }
        }
        Ok(())
    }).unwrap();
    let got = b.get::<f32>(&x, 0, n).unwrap();
    if let Some((idx, v)) = got.iter().enumerate().find(|(_, v)| **v != rounds as f32) {
        let bad = got.iter().filter(|&&v| v != rounds as f32).count();
        panic!(
            "in-batch dependent adds: {bad} of {n} values differ from {rounds}; first bad index {idx} value {v} (missing order_dispatch or barrier)"
        );
    }
}

/// The sparse attention path (`nemo_kv_batch_f16` -> `nemo_select_f16` -> `nemo_attend_f16`): each
/// iteration perturbs the projector inputs, KV suffix, queries and index queries, interleaves compute
/// writes with `dtod`/`memset`/large `htod` transfers (exercising the transfer pre-barriers), and
/// compares the unsynchronized asynchronous result against a separately fully-synced reference on fresh
/// buffers. Covers the small verify batch (`nt=2`, `nemo_attend_fast_f16`) and a full prefill chunk
/// (`nt=512`, `nemo_attend2_f16` when supported, else its fallback). Skips without Vulkan.
#[test]
fn nemo_sparse_attention_dispatch_is_deterministic() {
    let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    let b = &vk as &dyn Backend;
    if !b.nemo_sparse_ok() || !b.nemo_f16_kv() { eprintln!("SKIP: sparse attention needs 512-thread groups and f16 KV"); return; }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 32) as u32
        }
        fn signed(&mut self) -> f32 {
            (self.next() as f32 / u32::MAX as f32 - 0.5) * 0.5
        }
        fn positive(&mut self) -> f32 {
            0.5 + self.next() as f32 / u32::MAX as f32
        }
        fn signed_biased(&mut self) -> f32 {
            (self.next() as f32 / u32::MAX as f32 - 0.5) * 0.8
        }
    }

    fn run_case(b: &dyn Backend, nt: usize, p0: usize, iters: usize, seed: u64) {
        let (nh, hd, id, ih) = (16usize, 256usize, 128usize, 4usize);
        let rows = p0 + nt;
        let q_len = nt * nh * hd;
        let qidx_len = nt * ih * id;
        let kin_len = nt * hd;
        let vin_len = nt * hd;
        let ikin_len = nt * id;
        let w_len = nt * ih;
        let probe_len = 1024usize;
        let qbytes = 4 * q_len;
        // Small nt=2 inputs would take the inline host-copy path. Pad them past 64 KiB so each upload
        // exercises the staged large-htod path while the kernels read only the valid prefix.
        let pad_bytes = |bytes: usize| bytes.max(128 * 1024);
        let qidx_bytes = pad_bytes(4 * qidx_len);
        let kin_bytes = pad_bytes(4 * kin_len);
        let vin_bytes = pad_bytes(4 * vin_len);
        let ikin_bytes = pad_bytes(4 * ikin_len);
        let qidx_pad = qidx_bytes / 4;
        let kin_pad = kin_bytes / 4;
        let vin_pad = vin_bytes / 4;
        let ikin_pad = ikin_bytes / 4;

        let mut rng = Rng(seed);
        let cache_bits = |n: usize, rng: &mut Rng| -> Vec<u16> {
            (0..n).map(|_| half::f16::from_f32(rng.signed()).to_bits()).collect()
        };
        let kc_init = cache_bits(rows * hd, &mut rng);
        let vc_init = cache_bits(rows * hd, &mut rng);
        let ic_init = cache_bits(rows * id, &mut rng);
        let nwv: Vec<f32> = (0..id).map(|i| 1.0 + 0.01 * i as f32).collect();
        let nbv: Vec<f32> = (0..id).map(|i| -0.005 * i as f32).collect();

        // Asynchronous-path buffers, persistent across iterations so a stale read sees the prior iteration.
        let a_kc = b.alloc(2 * rows * hd).unwrap();
        let a_vc = b.alloc(2 * rows * hd).unwrap();
        let a_ic = b.alloc(2 * rows * id).unwrap();
        let a_q = b.zeros::<f32>(q_len).unwrap();
        let a_q_copy = b.zeros::<f32>(q_len).unwrap();
        let a_q_delta = b.alloc(4 * q_len).unwrap();
        let a_qidx = b.zeros::<u8>(qidx_bytes).unwrap();
        let a_qidx_delta = b.alloc(4 * qidx_len).unwrap();
        let a_w = b.alloc(4 * w_len).unwrap();
        let a_kin = b.zeros::<u8>(kin_bytes).unwrap();
        let a_kin_delta = b.alloc(4 * kin_len).unwrap();
        let a_vin = b.zeros::<u8>(vin_bytes).unwrap();
        let a_ikin = b.zeros::<u8>(ikin_bytes).unwrap();
        let a_nw = b.alloc(4 * id).unwrap();
        let a_nb = b.alloc(4 * id).unwrap();
        let a_out = b.zeros::<f32>(q_len).unwrap();
        let a_scores = b.alloc(4 * nt * rows).unwrap();
        let a_ids = b.zeros::<u32>(nt * 2048).unwrap();
        let a_probe = b.zeros::<f32>(probe_len).unwrap();
        let a_ones = b.alloc(4 * q_len.max(probe_len)).unwrap();
        b.put(&vec![1.0f32; q_len.max(probe_len)], &a_ones, 0).unwrap();

        // Separate fully-synced reference buffers (fresh each iteration via put + sync).
        let r_kc = b.alloc(2 * rows * hd).unwrap();
        let r_vc = b.alloc(2 * rows * hd).unwrap();
        let r_ic = b.alloc(2 * rows * id).unwrap();
        let r_q = b.alloc(4 * q_len).unwrap();
        let r_qidx = b.alloc(qidx_bytes).unwrap();
        let r_w = b.alloc(4 * w_len).unwrap();
        let r_kin = b.alloc(kin_bytes).unwrap();
        let r_vin = b.alloc(vin_bytes).unwrap();
        let r_ikin = b.alloc(ikin_bytes).unwrap();
        let r_nw = b.alloc(4 * id).unwrap();
        let r_nb = b.alloc(4 * id).unwrap();
        let r_out = b.zeros::<f32>(q_len).unwrap();
        let r_scores = b.alloc(4 * nt * rows).unwrap();
        let r_ids = b.zeros::<u32>(nt * 2048).unwrap();

        b.put(&kc_init, &a_kc, 0).unwrap();
        b.put(&vc_init, &a_vc, 0).unwrap();
        b.put(&ic_init, &a_ic, 0).unwrap();
        b.put(&kc_init, &r_kc, 0).unwrap();
        b.put(&vc_init, &r_vc, 0).unwrap();
        b.put(&ic_init, &r_ic, 0).unwrap();
        b.put(&nwv, &a_nw, 0).unwrap();
        b.put(&nbv, &a_nb, 0).unwrap();
        b.put(&nwv, &r_nw, 0).unwrap();
        b.put(&nbv, &r_nb, 0).unwrap();
        let kin_delta: Vec<f32> = (0..kin_len).map(|_| rng.signed()).collect();
        let qidx_delta: Vec<f32> = (0..qidx_len).map(|_| rng.signed()).collect();
        b.put(&kin_delta, &a_kin_delta, 0).unwrap();
        b.put(&qidx_delta, &a_qidx_delta, 0).unwrap();
        b.sync().unwrap();

        let select_scale = 1.0 / 512f32.sqrt();
        let attend_scale = 1.0 / 16.0;
        let eps = 1e-5f32;
        let a_out_buf = Buf::new(a_out.addr(), 4 * q_len, ());
        let a_probe_buf = Buf::new(a_probe.addr(), 4 * probe_len, ());

        let mut q_expected = vec![0.0f32; q_len];
        let mut prev_ref_ids: Option<Vec<u32>> = None;
        let mut prev_ref_out: Option<Vec<u32>> = None;
        for it in 0..iters {
            // Perturb every input: new query delta, index queries, weights and KV suffix rows.
            let q_delta: Vec<f32> = (0..q_len).map(|_| rng.signed()).collect();
            for (q, &d) in q_expected.iter_mut().zip(&q_delta) { *q += d; }
            let mut qidx_host: Vec<f32> = (0..qidx_pad).map(|_| rng.signed()).collect();
            for v in &mut qidx_host[..qidx_len] { *v = rng.signed_biased(); } // fresh values, still finite
            let mut kin_host: Vec<f32> = (0..kin_pad).map(|_| rng.signed()).collect();
            for v in &mut kin_host[..kin_len] { *v = rng.signed_biased(); }
            let mut vin_host: Vec<f32> = (0..vin_pad).map(|_| rng.signed()).collect();
            for v in &mut vin_host[..vin_len] { *v = rng.signed_biased(); }
            let mut ikin_host: Vec<f32> = (0..ikin_pad).map(|_| rng.signed()).collect();
            for v in &mut ikin_host[..ikin_len] { *v = rng.signed_biased(); }
            let w_host: Vec<f32> = (0..w_len).map(|_| rng.positive()).collect();

            // Fully-synced reference on fresh uploads.
            b.put(&q_expected, &r_q, 0).unwrap();
            b.put(&qidx_host, &r_qidx, 0).unwrap();
            b.put(&w_host, &r_w, 0).unwrap();
            b.put(&kin_host, &r_kin, 0).unwrap();
            b.put(&vin_host, &r_vin, 0).unwrap();
            b.put(&ikin_host, &r_ikin, 0).unwrap();
            b.sync().unwrap();
            b.nemo_kv_batch_f16(r_kin.addr(), r_vin.addr(), r_ikin.addr(), r_nw.addr(), r_nb.addr(),
                r_kc.addr(), r_vc.addr(), r_ic.addr(), p0, nt, hd, id, eps).unwrap();
            b.sync().unwrap();
            b.nemo_select_f16(r_qidx.addr(), r_w.addr(), r_ic.addr(), r_scores.addr(), r_ids.addr(),
                nt, p0 + nt, select_scale).unwrap();
            b.sync().unwrap();
            b.nemo_attend_f16(r_q.addr(), r_kc.addr(), r_vc.addr(), r_ids.addr(), r_out.addr(),
                p0, nt, nh, attend_scale).unwrap();
            b.sync().unwrap();
            let ref_ids: Vec<u32> = b.get::<u32>(&r_ids, 0, nt * 2048).unwrap();
            let ref_out: Vec<u32> = b.get::<f32>(&r_out, 0, q_len).unwrap().into_iter().map(f32::to_bits).collect();
            assert!(ref_out.iter().all(|&v| f32::from_bits(v).is_finite()), "nt {nt} it {it}: nonfinite reference output");
            for t in 0..nt {
                let n = p0 + t + 1;
                let expect = n.min(2048);
                let row = &ref_ids[t * 2048..(t + 1) * 2048];
                assert!(
                    row[..expect].windows(2).all(|w| w[0] < w[1]) && row[expect - 1] < n as u32,
                    "nt {nt} it {it}: reference ids row {t} not {expect} strictly ascending positions below {n}"
                );
            }
            if let (Some(pi), Some(po)) = (&prev_ref_ids, &prev_ref_out) {
                assert_ne!(&ref_ids, pi, "nt {nt} it {it}: perturbed inputs left selected ids unchanged");
                assert_ne!(&ref_out, po, "nt {nt} it {it}: perturbed inputs left attention output unchanged");
            }
            prev_ref_ids = Some(ref_ids.clone());
            prev_ref_out = Some(ref_out.clone());

            // Asynchronous chain: no sync between compute and transfers. Each transfer overwrites or
            // copies memory a preceding dispatch wrote, and the attention path reads the transferred data.
            b.put(&q_delta, &a_q_delta, 0).unwrap();
            b.add(a_q.addr(), a_q_delta.addr(), q_len).unwrap();
            b.dtod(&a_q, 0, &a_q_copy, 0, qbytes).unwrap();
            b.add(a_qidx.addr(), a_qidx_delta.addr(), qidx_len).unwrap();
            b.put(&qidx_host, &a_qidx, 0).unwrap();
            b.add(a_kin.addr(), a_kin_delta.addr(), kin_len).unwrap();
            b.put(&kin_host, &a_kin, 0).unwrap();
            b.put(&vin_host, &a_vin, 0).unwrap();
            b.put(&ikin_host, &a_ikin, 0).unwrap();
            b.put(&w_host, &a_w, 0).unwrap();
            b.nemo_kv_batch_f16(a_kin.addr(), a_vin.addr(), a_ikin.addr(), a_nw.addr(), a_nb.addr(),
                a_kc.addr(), a_vc.addr(), a_ic.addr(), p0, nt, hd, id, eps).unwrap();
            b.add(a_out.addr(), a_ones.addr(), q_len).unwrap();
            b.memset(&a_out_buf).unwrap();
            b.nemo_select_f16(a_qidx.addr(), a_w.addr(), a_ic.addr(), a_scores.addr(), a_ids.addr(),
                nt, p0 + nt, select_scale).unwrap();
            b.nemo_attend_f16(a_q_copy.addr(), a_kc.addr(), a_vc.addr(), a_ids.addr(), a_out.addr(),
                p0, nt, nh, attend_scale).unwrap();
            b.add(a_probe.addr(), a_ones.addr(), probe_len).unwrap();
            b.memset(&a_probe_buf).unwrap();

            let got_ids: Vec<u32> = b.get::<u32>(&a_ids, 0, nt * 2048).unwrap();
            let got_out: Vec<u32> = b.get::<f32>(&a_out, 0, q_len).unwrap().into_iter().map(f32::to_bits).collect();
            let probe: Vec<f32> = b.get::<f32>(&a_probe, 0, probe_len).unwrap();
            assert!(probe.iter().all(|&v| v == 0.0), "nt {nt} it {it}: memset did not end after its preceding compute write: first {}", probe[0]);
            assert_eq!(got_ids, ref_ids, "nt {nt} it {it}: async selected ids differ from fully-synced reference");
            assert_eq!(got_out, ref_out, "nt {nt} it {it}: async attention output differs from fully-synced reference");
        }
    }

    run_case(b, 2, 3072, 8, 0x9e37_79b9_7f4a_7c15);
    run_case(b, 512, 2560, 4, 0x243f_6a88_85a3_08d3);
}

#[test]
fn nemo_route_rank_matches_w128() {
    let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    let b = &vk as &dyn Backend;
    let (n, k, t) = (512usize, 10usize, 4usize);
    let mut probs = vec![0.0f32; t * n];
    let mut bias = vec![0.0f32; n];
    for i in 0..n {
        bias[i] = ((i as f32 * 0.173).sin()) * 0.05;
    }
    for tok in 0..t {
        for i in 0..n {
            // Include deliberate exact ties and negative/positive logits.
            probs[tok * n + i] = if i % 64 == 5 || i % 64 == 19 { 0.5 } else { (((tok * 997 + i * 31) as f32) * 0.071).cos() * 3.0 };
        }
    }
    let p_buf = b.alloc(probs.len() * 4).unwrap();
    let bias_buf = b.alloc(bias.len() * 4).unwrap();
    let ids_a = b.alloc(t * k * 4).unwrap();
    let wts_a = b.alloc(t * k * 4).unwrap();
    let inv_a = b.alloc(t * k * 4).unwrap();
    let ids_b = b.alloc(t * k * 4).unwrap();
    let wts_b = b.alloc(t * k * 4).unwrap();
    let inv_b = b.alloc(t * k * 4).unwrap();
    b.put(&probs, &p_buf, 0).unwrap();
    b.put(&bias, &bias_buf, 0).unwrap();
    let scale = 2.5f32;
    let norm = 1u32;
    vk.run("nemo_route_w128", &[], [t, 1, 1], &[&p_buf.addr(), &bias_buf.addr(), &ids_a.addr(), &wts_a.addr(), &inv_a.addr(), &(n as u32), &(k as u32), &norm, &scale]).unwrap();
    vk.run("nemo_route_rank", &[], [t, 1, 1], &[&p_buf.addr(), &bias_buf.addr(), &ids_b.addr(), &wts_b.addr(), &inv_b.addr(), &(n as u32), &(k as u32), &norm, &scale]).unwrap();
    let ia: Vec<i32> = b.get(&ids_a, 0, t * k).unwrap();
    let ib: Vec<i32> = b.get(&ids_b, 0, t * k).unwrap();
    let wa: Vec<f32> = b.get(&wts_a, 0, t * k).unwrap();
    let wb: Vec<f32> = b.get(&wts_b, 0, t * k).unwrap();
    let va: Vec<i32> = b.get(&inv_a, 0, t * k).unwrap();
    let vb: Vec<i32> = b.get(&inv_b, 0, t * k).unwrap();
    assert_eq!(ia, ib, "route ids mismatch");
    assert_eq!(va, vb, "route inv mismatch");
    for (i, (a, c)) in wa.iter().zip(wb.iter()).enumerate() {
        assert_eq!(a.to_bits(), c.to_bits(), "route weight mismatch at {i}: {a} vs {c}");
    }
}

#[test]
fn nemo_attend_split_f16_matches_fast() {
    let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    let b = &vk as &dyn Backend;
    if !b.nemo_sparse_ok() || !b.nemo_f16_kv() { eprintln!("SKIP: sparse f16 unavailable"); return; }
    let (nh, hd) = (16usize, 256usize);
    for (nt, p0) in [(1usize, 2048usize), (4usize, 3000usize), (2usize, 500usize)] {
        let rows = p0 + nt;
        let mut s = 0x1234_5678_9abc_def0u64 ^ ((nt as u64) << 16) ^ (p0 as u64);
        let mut rnd = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.5
        };
        let q: Vec<f32> = (0..nt * nh * hd).map(|_| rnd()).collect();
        let kc: Vec<u16> = (0..rows * hd).map(|_| half::f16::from_f32(rnd()).to_bits()).collect();
        let vc: Vec<u16> = (0..rows * hd).map(|_| half::f16::from_f32(rnd()).to_bits()).collect();
        let mut ids = vec![0u32; nt * 2048];
        for t in 0..nt {
            let n = (p0 + t + 1).min(2048);
            for j in 0..n { ids[t * 2048 + j] = ((j * 7 + t * 3) % (p0 + t + 1)) as u32; }
        }
        let qb = b.alloc(q.len() * 4).unwrap();
        let kb = b.alloc(kc.len() * 2).unwrap();
        let vb = b.alloc(vc.len() * 2).unwrap();
        let ib = b.alloc(ids.len() * 4).unwrap();
        let o_ref = b.alloc(q.len() * 4).unwrap();
        let o_got = b.alloc(q.len() * 4).unwrap();
        b.put(&q, &qb, 0).unwrap();
        b.put(&kc, &kb, 0).unwrap();
        b.put(&vc, &vb, 0).unwrap();
        b.put(&ids, &ib, 0).unwrap();
        let scale = 1.0 / (hd as f32).sqrt();
        vk.run("nemo_attend_fast_f16", &[], [nh, nt, 1], &[&qb.addr(), &kb.addr(), &vb.addr(), &ib.addr(), &o_ref.addr(), &(p0 as u32), &(nh as u32), &scale]).unwrap();
        b.nemo_attend_f16(qb.addr(), kb.addr(), vb.addr(), ib.addr(), o_got.addr(), p0, nt, nh, scale).unwrap();
        let r: Vec<f32> = b.get(&o_ref, 0, q.len()).unwrap();
        let g: Vec<f32> = b.get(&o_got, 0, q.len()).unwrap();
        let max_diff = r.iter().zip(g.iter()).map(|(a, c)| (a - c).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "nt={nt} p0={p0}: max_diff={max_diff}");
    }
}

#[test]
fn nemo_head_screen_q5k_matches_exact() {
    let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    let b = &vk as &dyn Backend;
    let (rows, cols, nt) = (2048usize, 3072usize, 4usize);
    let nb = cols / 256;
    let row_bytes = nb * 176;
    let mut s = 0x5eed_cafe_babe_1234u64;
    let mut next_u32 = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 32) as u32
    };
    let mut raw = vec![0u8; rows * row_bytes];
    for r in 0..rows {
        for blk in 0..nb {
            let off = r * row_bytes + blk * 176;
            let d = half::f16::from_f32(0.005 + (next_u32() as f32 / u32::MAX as f32) * 0.015).to_bits();
            let dmin = half::f16::from_f32(0.002 + (next_u32() as f32 / u32::MAX as f32) * 0.008).to_bits();
            raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
            raw[off + 2..off + 4].copy_from_slice(&dmin.to_le_bytes());
            for j in 4..176 { raw[off + j] = (next_u32() & 0xFF) as u8; }
        }
    }
    let x: Vec<f32> = (0..nt * cols).map(|_| (next_u32() as f32 / u32::MAX as f32 - 0.5) * 2.0).collect();

    // CPU exact Q5_K reference argmax.
    let mut cpu_best = Vec::with_capacity(nt);
    for t in 0..nt {
        let xt = &x[t * cols..(t + 1) * cols];
        let mut bv = f32::NEG_INFINITY;
        let mut bi = 0usize;
        let mut row_f = vec![0f32; cols];
        for r in 0..rows {
            crate::quant::dequant_row(GgmlType::Q5K, &raw[r * row_bytes..(r + 1) * row_bytes], &mut row_f);
            let dot: f32 = row_f.iter().zip(xt).map(|(a, c)| a * c).sum();
            if dot > bv { bv = dot; bi = r; }
        }
        cpu_best.push((bi, bv));
    }

    let wb = b.alloc(raw.len()).unwrap();
    let xb = b.alloc(x.len() * 4).unwrap();
    let prefix = b.alloc(rows * 64 * 4).unwrap();
    let rest = b.alloc(rows * 128 * 4).unwrap();
    let pscales = b.alloc(rows * 4).unwrap();
    let scales = b.alloc(rows * 2 * 4).unwrap();
    let peaks = b.alloc(6 * 4).unwrap();
    let scratch = b.alloc((4 * 512 + 32) * 4).unwrap();
    let bounds = b.alloc(nt * rows * 4).unwrap();
    let nblocks = rows.div_ceil(256);
    let best = b.alloc(nt * nblocks * 2 * 4).unwrap();
    let tile_pairs = b.alloc(nt * nblocks * 2 * 4).unwrap();
    let out_pairs = b.alloc(nt * 2 * 4).unwrap();

    b.put(&raw, &wb, 0).unwrap();
    b.put(&x, &xb, 0).unwrap();
    b.memset(&peaks).unwrap();
    vk.run("nemo_head_screen_build", &[], [rows, 1, 1],
        &[&wb.addr(), &prefix.addr(), &rest.addr(), &pscales.addr(), &scales.addr(), &peaks.addr(), &(rows as u32), &(cols as u32)]).unwrap();
    let pk: Vec<u32> = b.get(&peaks, 0, 6).unwrap();
    let slack: Vec<f32> = pk.into_iter().map(f32::from_bits).collect();
    assert!(slack.iter().all(|v| v.is_finite()), "invalid screen slack: {slack:?}");

    vk.run("nemo_head_screen_prep", &[], [nt, 1, 1],
        &[&xb.addr(), &scratch.addr(), &(cols as u32), &(nt as u32), &slack[0], &slack[1], &slack[2], &slack[3], &slack[4], &slack[5]]).unwrap();
    vk.run("nemo_head_screen_s1", &[], [nblocks, 1, 1],
        &[&prefix.addr(), &pscales.addr(), &scratch.addr(), &bounds.addr(), &best.addr(), &(rows as u32), &(nt as u32), &(nblocks as u32)]).unwrap();
    let shards = nblocks.div_ceil(4);
    vk.run("nemo_head_screen_peak", &[], [shards.div_ceil(8), nt, 1],
        &[&wb.addr(), &xb.addr(), &best.addr(), &scratch.addr(), &(rows as u32), &(cols as u32), &(nblocks as u32)]).unwrap();
    vk.run("nemo_head_screen_refine", &[], [nblocks, nt, 1],
        &[&wb.addr(), &xb.addr(), &prefix.addr(), &rest.addr(), &pscales.addr(), &scales.addr(), &bounds.addr(), &scratch.addr(), &tile_pairs.addr(), &(rows as u32), &(cols as u32), &(nblocks as u32)]).unwrap();
    vk.run("argmax_tiles", &[], [nt, 1, 1],
        &[&tile_pairs.addr(), &out_pairs.addr(), &(nblocks as u32), &(rows as u32)]).unwrap();

    let got: Vec<i32> = b.get(&out_pairs, 0, nt * 2).unwrap();
    for t in 0..nt {
        let gv = f32::from_bits(got[2 * t] as u32);
        let gi = got[2 * t + 1] as usize;
        let (ci, cv) = cpu_best[t];
        assert_eq!(gi, ci, "token {t}: screen argmax {gi} ({gv}) != cpu {ci} ({cv})");
        assert!((gv - cv).abs() < 1e-3, "token {t}: logit diff {} ({gv} vs {cv})", (gv - cv).abs());
    }
}

#[test]
#[ignore]
fn bench_phase1_phase2_kernels() {
    let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    let b = &vk as &dyn Backend;
    if !b.nemo_sparse_ok() || !b.nemo_f16_kv() { return; }
    let (nh, hd, p0) = (16usize, 256usize, 4096usize);
    let rows = p0 + 4;
    let q = b.alloc(4 * nh * hd * 4).unwrap();
    let kc = b.alloc(rows * hd * 2).unwrap();
    let vc = b.alloc(rows * hd * 2).unwrap();
    let ids = b.alloc(4 * 2048 * 4).unwrap();
    let out = b.alloc(4 * nh * hd * 4).unwrap();
    let id_vec: Vec<u32> = (0..4 * 2048).map(|i| ((i * 13) % p0) as u32).collect();
    b.put(&id_vec, &ids, 0).unwrap();
    let scale = 1.0 / (hd as f32).sqrt();
    let part = b.alloc(4 * 32 * nh * 260 * 4).unwrap();

    for nt in [1usize, 2, 4] {
        // Warmup
        vk.run("nemo_attend_fast_f16", &[], [nh, nt, 1], &[&q.addr(), &kc.addr(), &vc.addr(), &ids.addr(), &out.addr(), &(p0 as u32), &(nh as u32), &scale]).unwrap();
        b.sync().unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..50 {
            vk.run("nemo_attend_fast_f16", &[], [nh, nt, 1], &[&q.addr(), &kc.addr(), &vc.addr(), &ids.addr(), &out.addr(), &(p0 as u32), &(nh as u32), &scale]).unwrap();
        }
        b.sync().unwrap();
        let fast_us = t0.elapsed().as_secs_f64() * 1e6 / 50.0;

        vk.run("nemo_attend_split_f16", &[], [32, nt, 1], &[&q.addr(), &kc.addr(), &vc.addr(), &ids.addr(), &part.addr(), &(p0 as u32), &(nh as u32), &32u32, &scale]).unwrap();
        vk.run("nemo_attend_combine", &[], [nh, nt, 1], &[&part.addr(), &out.addr(), &(nh as u32), &32u32]).unwrap();
        b.sync().unwrap();
        let t1 = std::time::Instant::now();
        for _ in 0..50 {
            vk.run("nemo_attend_split_f16", &[], [32, nt, 1], &[&q.addr(), &kc.addr(), &vc.addr(), &ids.addr(), &part.addr(), &(p0 as u32), &(nh as u32), &32u32, &scale]).unwrap();
            vk.run("nemo_attend_combine", &[], [nh, nt, 1], &[&part.addr(), &out.addr(), &(nh as u32), &32u32]).unwrap();
        }
        b.sync().unwrap();
        let split_us = t1.elapsed().as_secs_f64() * 1e6 / 50.0;
        eprintln!("attn nt={nt}: fast={fast_us:.1}us split={split_us:.1}us ({:.2}x)", fast_us / split_us);
    }

    // Router benchmark
    let (n, k) = (512usize, 10usize);
    let pb = b.alloc(4 * n * 4).unwrap();
    let bb = b.alloc(n * 4).unwrap();
    let ri = b.alloc(4 * k * 4).unwrap();
    let rw = b.alloc(4 * k * 4).unwrap();
    let rv = b.alloc(4 * k * 4).unwrap();
    for t in [1usize, 4] {
        vk.run("nemo_route_w128", &[], [t, 1, 1], &[&pb.addr(), &bb.addr(), &ri.addr(), &rw.addr(), &rv.addr(), &(n as u32), &(k as u32), &1u32, &2.5f32]).unwrap();
        b.sync().unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..200 {
            vk.run("nemo_route_w128", &[], [t, 1, 1], &[&pb.addr(), &bb.addr(), &ri.addr(), &rw.addr(), &rv.addr(), &(n as u32), &(k as u32), &1u32, &2.5f32]).unwrap();
        }
        b.sync().unwrap();
        let old_us = t0.elapsed().as_secs_f64() * 1e6 / 200.0;

        vk.run("nemo_route_rank", &[], [t, 1, 1], &[&pb.addr(), &bb.addr(), &ri.addr(), &rw.addr(), &rv.addr(), &(n as u32), &(k as u32), &1u32, &2.5f32]).unwrap();
        b.sync().unwrap();
        let t1 = std::time::Instant::now();
        for _ in 0..200 {
            vk.run("nemo_route_rank", &[], [t, 1, 1], &[&pb.addr(), &bb.addr(), &ri.addr(), &rw.addr(), &rv.addr(), &(n as u32), &(k as u32), &1u32, &2.5f32]).unwrap();
        }
        b.sync().unwrap();
        let new_us = t1.elapsed().as_secs_f64() * 1e6 / 200.0;
        eprintln!("route t={t}: w128={old_us:.1}us rank={new_us:.1}us ({:.2}x)", old_us / new_us);
    }
}

#[test]
fn nemo_minp_pack_matches_cpu_and_detects_overflow() {
    let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    let b = &vk as &dyn Backend;
    let (n, rows, cap) = (1024usize, 2usize, 32usize);
    let mut x = vec![-10.0f32; rows * n];
    // Row 0: sparse exact survivors across multiple 256-blocks in ascending order.
    let picks0 = [(5usize, 1.5f32), (257, 0.2), (511, 2.0), (900, 0.5)];
    for &(i, v) in &picks0 { x[i] = v; }
    // Row 1: 6 survivors inside a single 256-block (> bcap=4 -> must fall back cleanly to Ok(None) or atomic path).
    for i in 10..16 { x[n + i] = 1.0 + i as f32 * 0.1; }
    // Case 1: no overflow -> lock-free pack preserves exact ascending order across blocks.
    let xb0 = b.alloc(n * 4).unwrap();
    b.put(&x[..n], &xb0, 0).unwrap();
    let got0 = b.nemo_minp_filter(xb0.addr(), n, 1, &[0.0], cap).unwrap().unwrap();
    assert_eq!(got0[0], picks0.iter().map(|&(i, v)| (i as u32, v)).collect::<Vec<_>>());
    // Case 2: row 1 overflows bcap=4 -> seamless fallback still returns all exact survivors.
    let xb = b.alloc(x.len() * 4).unwrap();
    b.put(&x, &xb, 0).unwrap();
    let got = b.nemo_minp_filter(xb.addr(), n, rows, &[0.0, 0.0], cap).unwrap().unwrap();
    assert_eq!(got.len(), 2);
    let mut r0 = got[0].clone();
    r0.sort_by_key(|&(id, _)| id);
    assert_eq!(r0, picks0.iter().map(|&(i, v)| (i as u32, v)).collect::<Vec<_>>());
    assert_eq!(got[1].len(), 6);
}

#[test]
fn mxfp4_e2_pack_gpu_round_trip() {
    let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    let b = &vk as &dyn Backend;
    let (rows, nex) = (4usize, 2usize);
    let mut e_in = vec![0u8; nex * rows * 24];
    for ex in 0..nex {
        for r in 0..rows {
            let base = 110u8 + (ex * 5 + r * 2) as u8;
            for i in 0..24 {
                e_in[(ex * rows + r) * 24 + i] = base + (i % 4) as u8;
            }
        }
    }
    let eb = b.alloc(e_in.len()).unwrap();
    let e2b = b.alloc(nex * rows * 8).unwrap();
    let flag = b.alloc(4).unwrap();
    b.put(&e_in, &eb, 0).unwrap();
    b.memset(&flag).unwrap();
    vk.run("mxfp4_e2_pack", &[], [rows.div_ceil(256), nex, 1], &[&eb.addr(), &e2b.addr(), &flag.addr(), &(rows as u32)]).unwrap();
    let f: Vec<u32> = b.get(&flag, 0, 1).unwrap();
    assert_eq!(f[0], 0);
    let words: Vec<u32> = b.get(&e2b, 0, nex * rows * 2).unwrap();
    for ex in 0..nex {
        for r in 0..rows {
            let idx = ex * rows + r;
            let got = crate::nemochonk::mxfp4_e2::unpack_row_24([words[idx * 2], words[idx * 2 + 1]]);
            assert_eq!(&got[..], &e_in[idx * 24..(idx + 1) * 24]);
        }
    }
    // Inject one outlier (span = 4) and confirm fail_flag trips.
    e_in[13] = e_in[12].saturating_add(4);
    b.put(&e_in, &eb, 0).unwrap();
    b.memset(&flag).unwrap();
    vk.run("mxfp4_e2_pack", &[], [rows.div_ceil(256), nex, 1], &[&eb.addr(), &e2b.addr(), &flag.addr(), &(rows as u32)]).unwrap();
    let f2: Vec<u32> = b.get(&flag, 0, 1).unwrap();
    assert_eq!(f2[0], 1);
}

#[test]
fn nemo_index_filter_f16_matches_exact() {
    let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    if !vk.nemo_sparse_ok() { eprintln!("SKIP: sparse attn unsupported"); return; }
    let b = &vk as &dyn Backend;
    let (nt, nk, d, h) = (1usize, 4096usize, 128usize, 4usize);
    let mut state = 0xfeed_face_cafe_beefu64;
    let mut next_f = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    };
    let q: Vec<f32> = (0..nt * h * d).map(|_| next_f() * 0.2).collect();
    let w: Vec<f32> = (0..nt * h).map(|_| next_f().abs() + 0.1).collect();
    let k_u16: Vec<u16> = (0..nk * d).map(|j| {
        let row = j / d;
        // Make recent 1920 + sink 128 rows distinctly higher magnitude so survivors stay tiny.
        let amp = if row < 128 || row >= nk - 1920 { 1.0 } else { 0.05 };
        half::f16::from_f32(next_f() * amp).to_bits()
    }).collect();
    let qb = b.alloc(q.len() * 4).unwrap();
    let wb = b.alloc(w.len() * 4).unwrap();
    let kb = b.alloc(k_u16.len() * 2).unwrap();
    let sc = b.alloc(nt * nk * 4).unwrap();
    let ids_ref = b.alloc(nt * 2048 * 4).unwrap();
    let ids_flt = b.alloc(nt * 2048 * 4).unwrap();
    b.put(&q, &qb, 0).unwrap();
    b.put(&w, &wb, 0).unwrap();
    b.put(&k_u16, &kb, 0).unwrap();
    let scale = 1.0f32 / (d as f32).sqrt();
    // Exact reference via nemo_scores_f16 + nemo_select_wide.
    vk.run("nemo_scores_f16", &[], [nk.div_ceil(8), nt, 1], &[&qb.addr(), &wb.addr(), &kb.addr(), &sc.addr(), &(nt as u32), &(nk as u32), &scale]).unwrap();
    vk.run("nemo_select_wide", &[], [nt, 1, 1], &[&sc.addr(), &ids_ref.addr(), &(nt as u32), &(nk as u32)]).unwrap();
    // Filtered path with generous cap (must succeed and match exact top-2048 set).
    let ok = vk.nemo_select_f16_filtered(qb.addr(), wb.addr(), kb.addr(), ids_flt.addr(), nt, nk, 4096, scale).unwrap();
    assert!(ok, "filtered path should not overflow with cap=4096");
    let mut r: Vec<u32> = b.get(&ids_ref, 0, 2048).unwrap();
    let mut f: Vec<u32> = b.get(&ids_flt, 0, 2048).unwrap();
    r.sort_unstable();
    f.sort_unstable();
    assert_eq!(r, f, "filtered top-2048 IDs must match exact dense selection");
    // Tiny cap must trip overflow cleanly and return Ok(false) for host fallback.
    let ov = vk.nemo_select_f16_filtered(qb.addr(), wb.addr(), kb.addr(), ids_flt.addr(), nt, nk, 64, scale).unwrap();
    assert!(!ov, "tiny cap=64 must signal overflow");
}

#[test]
#[ignore = "GPU microbenchmark: run with --ignored --nocapture"]
fn bench_nemo_index_filter_f16_long_ctx() {
    let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    if !vk.nemo_sparse_ok() { eprintln!("SKIP: sparse attn unsupported"); return; }
    let b = &vk as &dyn Backend;
    let (nt, d, h) = (1usize, 128usize, 4usize);
    let scale = 1.0f32 / (d as f32).sqrt();
    let mut state = 0x1234_9876_55aa_00ffu64;
    let mut next_f = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    };
    let q: Vec<f32> = (0..nt * h * d).map(|_| next_f() * 0.2).collect();
    let w: Vec<f32> = (0..nt * h).map(|_| next_f().abs() + 0.1).collect();
    let qb = b.alloc(q.len() * 4).unwrap();
    let wb = b.alloc(w.len() * 4).unwrap();
    b.put(&q, &qb, 0).unwrap();
    b.put(&w, &wb, 0).unwrap();
    let ids = b.alloc(nt * 2048 * 4).unwrap();
    let iters = 20usize;
    for nk in [65_536usize, 131_072, 180_000] {
        let k_u16: Vec<u16> = (0..nk * d).map(|j| {
            let row = j / d;
            // Realistic sparsity: recent/sink keys score slightly above distant background.
            let amp = if row < 128 || row >= nk - 1920 { 1.0 } else { 0.1 };
            half::f16::from_f32(next_f() * amp).to_bits()
        }).collect();
        let kb = b.alloc(k_u16.len() * 2).unwrap();
        let sc = b.alloc(nt * nk * 4).unwrap();
        b.put(&k_u16, &kb, 0).unwrap();
        // Warmup dense & filtered.
        vk.run("nemo_scores_tile_q24_f16", &[], [nk.div_ceil(32), nt.div_ceil(24), 1], &[&qb.addr(), &wb.addr(), &kb.addr(), &sc.addr(), &(nt as u32), &(nk as u32), &scale]).unwrap();
        vk.run("nemo_select_wide", &[], [nt, 1, 1], &[&sc.addr(), &ids.addr(), &(nt as u32), &(nk as u32)]).unwrap();
        let _ = vk.nemo_select_f16_filtered(qb.addr(), wb.addr(), kb.addr(), ids.addr(), nt, nk, 16_384, scale).unwrap();
        b.sync().unwrap();

        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            vk.run("nemo_scores_tile_q24_f16", &[], [nk.div_ceil(32), nt.div_ceil(24), 1], &[&qb.addr(), &wb.addr(), &kb.addr(), &sc.addr(), &(nt as u32), &(nk as u32), &scale]).unwrap();
            vk.run("nemo_select_wide", &[], [nt, 1, 1], &[&sc.addr(), &ids.addr(), &(nt as u32), &(nk as u32)]).unwrap();
        }
        b.sync().unwrap();
        let dense_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t1 = std::time::Instant::now();
        let mut ok_all = true;
        for _ in 0..iters {
            ok_all &= vk.nemo_select_f16_filtered(qb.addr(), wb.addr(), kb.addr(), ids.addr(), nt, nk, 16_384, scale).unwrap();
        }
        b.sync().unwrap();
        let flt_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
        eprintln!("INDEX_BENCH nk={nk:6}: dense={dense_us:7.1}us filtered={flt_us:7.1}us speedup={:.2}x (ok={ok_all})", dense_us / flt_us);
    }
}

#[test]
fn mxfp4_e2_kernels_match_unpacked_soa() {
    let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    if !vk.supports_mxfp4_e2() { eprintln!("SKIP: mxfp4_e2 disabled/unsupported"); return; }
    let b = &vk as &dyn Backend;
    let (rows, cols, n_mats) = (256usize, 768usize, 4usize);
    let nb = cols / 32;
    let src_stride = rows * nb * 17;
    let dst_stride = crate::nemochonk::mxfp4_e2::e2_stride(rows);
    let mut raw = vec![0u8; n_mats * src_stride];
    let mut state = 0x1234_5678_9abc_def0u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 32) as u32
    };
    for m in 0..n_mats {
        for r in 0..rows {
            let base_e = 115u8 + ((m * 3 + r) % 10) as u8;
            for blk in 0..nb {
                let off = m * src_stride + (r * nb + blk) * 17;
                raw[off] = base_e + (next() & 3) as u8;
                for j in 0..16 {
                    raw[off + 1 + j] = (next() & 0xff) as u8;
                }
            }
        }
    }
    let src = b.alloc(raw.len()).unwrap();
    let soa_buf = b.alloc(raw.len()).unwrap();
    let e2_buf = b.alloc(n_mats * dst_stride).unwrap();
    b.put(&raw, &src, 0).unwrap();
    b.repack_soa(GgmlType::MXFP4, rows, cols, n_mats, src_stride, src.addr(), soa_buf.addr()).unwrap();
    assert!(b.repack_soa_mxfp4_e2(rows, n_mats, src_stride, dst_stride, src.addr(), e2_buf.addr()).unwrap());

    // Verify outlier detection rejects span > 3.
    let mut bad = raw.clone();
    bad[0] = bad[17].saturating_add(4);
    b.put(&bad, &src, 0).unwrap();
    assert!(!b.repack_soa_mxfp4_e2(rows, n_mats, src_stride, dst_stride, src.addr(), e2_buf.addr()).unwrap());
    // Re-pack valid data.
    b.put(&raw, &src, 0).unwrap();
    assert!(b.repack_soa_mxfp4_e2(rows, n_mats, src_stride, dst_stride, src.addr(), e2_buf.addr()).unwrap());

    // Input activations for 4 tokens.
    let nt = 4usize;
    let x_host: Vec<f32> = (0..nt * cols).map(|i| ((i as f32 * 0.037).sin()) * 0.5).collect();
    let xb = b.alloc(x_host.len() * 4).unwrap();
    b.put(&x_host, &xb, 0).unwrap();

    // 1. moe_gemv_unique_relu_soa (moe_gemv_f_mxfp4_h_soa vs _e2)
    let ids_host = [0i32, 1, 2, 3];
    let idsb = b.alloc(ids_host.len() * 4).unwrap();
    b.put(&ids_host, &idsb, 0).unwrap();
    let y_ref = b.alloc(4 * rows * 4).unwrap();
    let y_e2 = b.alloc(4 * rows * 4).unwrap();
    b.moe_gemv_unique_relu_soa(GgmlType::MXFP4, rows, cols, soa_buf.addr(), src_stride, idsb.addr(), 4, xb.addr(), cols, 1, y_ref.addr(), 0.0, true).unwrap();
    b.moe_gemv_unique_relu_soa(GgmlType::MXFP4, rows, cols, e2_buf.addr(), dst_stride, idsb.addr(), 4, xb.addr(), cols, 1, y_e2.addr(), 0.0, true).unwrap();
    let vr: Vec<f32> = b.get(&y_ref, 0, 4 * rows).unwrap();
    let ve: Vec<f32> = b.get(&y_e2, 0, 4 * rows).unwrap();
    assert_eq!(vr.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), ve.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "moe_gemv_unique_relu_soa mismatch");

    // 2. gemm tile lists (TILES1, TILES2, TILES4, TILES8, TILES16)
    let xrow_host = [0i32, 1, 2, 3];
    let xrowb = b.alloc(xrow_host.len() * 4).unwrap();
    b.put(&xrow_host, &xrowb, 0).unwrap();
    let tb_ref = b.alloc(16).unwrap();
    let tb_e2 = b.alloc(16).unwrap();
    for (flag, cnt) in [(TILES1, 1u64), (TILES2, 2), (TILES4, 4), (TILES8, 4), (TILES16, 4)] {
        let t_ref = [soa_buf.addr() + src_stride as u64, cnt << 32];
        let t_e2 = [e2_buf.addr() + dst_stride as u64, cnt << 32];
        b.put(&t_ref, &tb_ref, 0).unwrap();
        b.put(&t_e2, &tb_e2, 0).unwrap();
        let out_ref = b.alloc(cnt as usize * rows * 4).unwrap();
        let out_e2 = b.alloc(cnt as usize * rows * 4).unwrap();
        b.gemm(GgmlType::MXFP4, rows, cols, tb_ref.addr(), 1, xb.addr(), cols, nt, xrowb.addr(), out_ref.addr(), rows, flag | SOA_W).unwrap();
        b.gemm(GgmlType::MXFP4, rows, cols, tb_e2.addr(), 1, xb.addr(), cols, nt, xrowb.addr(), out_e2.addr(), rows, flag | SOA_W | MXFP4_E2_W).unwrap();
        let gr: Vec<f32> = b.get(&out_ref, 0, cnt as usize * rows).unwrap();
        let ge: Vec<f32> = b.get(&out_e2, 0, cnt as usize * rows).unwrap();
        assert_eq!(gr.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), ge.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "gemm flag {flag:#x} mismatch");
    }

    // 3. nemo_sched_gemv (buckets 0, 1, 2: m=1, m=2, m=4)
    let sched_ids = [0i32, 1, 2, 0, 2, 3, 2, 1];
    let sib = b.alloc(sched_ids.len() * 4).unwrap();
    b.put(&sched_ids, &sib, 0).unwrap();
    let desc = b.alloc(4 * 256).unwrap();
    b.nemo_sched_build(sib.addr(), desc.addr(), 8, 2, n_mats).unwrap();
    let sy_ref = b.alloc(8 * rows * 4).unwrap();
    let sy_e2 = b.alloc(8 * rows * 4).unwrap();
    b.nemo_sched_gemv(GgmlType::MXFP4, rows, cols, soa_buf.addr(), src_stride, desc.addr(), 8, xb.addr(), cols, 2, sy_ref.addr(), 0.0, true).unwrap();
    b.nemo_sched_gemv(GgmlType::MXFP4, rows, cols, e2_buf.addr(), dst_stride, desc.addr(), 8, xb.addr(), cols, 2, sy_e2.addr(), 0.0, true).unwrap();
    let sr: Vec<f32> = b.get(&sy_ref, 0, 8 * rows).unwrap();
    let se: Vec<f32> = b.get(&sy_e2, 0, 8 * rows).unwrap();
    assert_eq!(sr.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), se.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "nemo_sched_gemv mismatch");

    // 4. Test EXACT model shape (rows=4096, cols=768, n_mats=2) including nemo_pair128_e2,
    //    gemm_f_a8s (XM=32), gemm_f_a8 (XM=64), and e=0/240 boundary exponents!
    let (r4, c4, nm4) = (4096usize, 768usize, 2usize);
    let ss4 = r4 * nb * 17;
    let ds4 = crate::nemochonk::mxfp4_e2::e2_stride(r4);
    let mut raw4 = vec![0u8; nm4 * ss4];
    for m in 0..nm4 {
        for r in 0..r4 {
            let base_e = match r {
                0 => 0u8,
                1 => 237u8,
                _ => 110u8 + ((m * 7 + r) % 20) as u8,
            };
            for blk in 0..nb {
                let off = m * ss4 + (r * nb + blk) * 17;
                raw4[off] = base_e + (next() & 3) as u8;
                for j in 0..16 { raw4[off + 1 + j] = (next() & 0xff) as u8; }
            }
        }
    }
    let s4 = b.alloc(raw4.len()).unwrap();
    let soa4 = b.alloc(raw4.len()).unwrap();
    let e2_4 = b.alloc(nm4 * ds4).unwrap();
    b.put(&raw4, &s4, 0).unwrap();
    b.repack_soa(GgmlType::MXFP4, r4, c4, nm4, ss4, s4.addr(), soa4.addr()).unwrap();
    assert!(b.repack_soa_mxfp4_e2(r4, nm4, ss4, ds4, s4.addr(), e2_4.addr()).unwrap());

    // 4a. Verify e2_4 bytes EXACTLY match CPU unpack -> SoA!
    let soa4_host: Vec<u8> = b.get(&soa4, 0, raw4.len()).unwrap();
    let e2_4_host: Vec<u8> = b.get(&e2_4, 0, nm4 * ds4).unwrap();
    for m in 0..nm4 {
        let qlen = r4 * nb * 16;
        assert_eq!(&soa4_host[m * ss4..m * ss4 + qlen], &e2_4_host[m * ds4..m * ds4 + qlen], "q bytes mismatch mat {m}");
        for r in 0..r4 {
            let e_off = m * ds4 + qlen + r * 8;
            let w0 = u32::from_le_bytes(e2_4_host[e_off..e_off + 4].try_into().unwrap());
            let w1 = u32::from_le_bytes(e2_4_host[e_off + 4..e_off + 8].try_into().unwrap());
            let got = crate::nemochonk::mxfp4_e2::unpack_row_24([w0, w1]);
            let ref_off = m * ss4 + qlen + r * nb;
            assert_eq!(&got[..], &soa4_host[ref_off..ref_off + nb], "exp mismatch mat {m} row {r}");
        }
    }

    // 4b. nemo_pair128 vs nemo_pair128_e2 (20 slots, xg=10, shared experts across tokens)
    let p_ids: [i32; 20] = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0];
    let pidsb = b.alloc(20 * 4).unwrap();
    b.put(&p_ids, &pidsb, 0).unwrap();
    let py_ref = b.alloc(20 * r4 * 4).unwrap();
    let py_e2 = b.alloc(20 * r4 * 4).unwrap();
    assert!(b.nemo_pair10(r4, c4, soa4.addr(), ss4, pidsb.addr(), xb.addr(), 10, py_ref.addr(), 0.0).unwrap());
    assert!(b.nemo_pair10(r4, c4, e2_4.addr(), ds4, pidsb.addr(), xb.addr(), 10, py_e2.addr(), 0.0).unwrap());
    let pr: Vec<f32> = b.get(&py_ref, 0, 20 * r4).unwrap();
    let pe: Vec<f32> = b.get(&py_e2, 0, 20 * r4).unwrap();
    assert_eq!(pr.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), pe.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "nemo_pair128 mismatch");

    // 4c. Direct kernel checks: moe_gemv_f_mxfp4_soa_e2, moe_gemv_u2_mxfp4_soa_e2, gemm_f_a8s (XM=32), gemm_f_a8 (XM=64)
    let x64: Vec<f32> = (0..64 * c4).map(|i| ((i as f32 * 0.019).cos()) * 0.25).collect();
    let x64b = b.alloc(x64.len() * 4).unwrap();
    b.put(&x64, &x64b, 0).unwrap();
    let xr64: Vec<i32> = (0..64).collect();
    let xr64b = b.alloc(xr64.len() * 4).unwrap();
    b.put(&xr64, &xr64b, 0).unwrap();
    for (flag, cnt) in [(TILES32, 32u64), (TILES64, 64u64)] {
        let t_ref = [soa4.addr() + ss4 as u64, cnt << 32];
        let t_e2 = [e2_4.addr() + ds4 as u64, cnt << 32];
        b.put(&t_ref, &tb_ref, 0).unwrap();
        b.put(&t_e2, &tb_e2, 0).unwrap();
        let o_ref = b.alloc(cnt as usize * r4 * 4).unwrap();
        let o_e2 = b.alloc(cnt as usize * r4 * 4).unwrap();
        b.gemm(GgmlType::MXFP4, r4, c4, tb_ref.addr(), 1, x64b.addr(), c4, 64, xr64b.addr(), o_ref.addr(), r4, flag | SOA_W).unwrap();
        b.gemm(GgmlType::MXFP4, r4, c4, tb_e2.addr(), 1, x64b.addr(), c4, 64, xr64b.addr(), o_e2.addr(), r4, flag | SOA_W | MXFP4_E2_W).unwrap();
        let gr: Vec<f32> = b.get(&o_ref, 0, cnt as usize * r4).unwrap();
        let ge: Vec<f32> = b.get(&o_e2, 0, cnt as usize * r4).unwrap();
        assert_eq!(gr.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), ge.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "gemm4096 flag {flag:#x} mismatch");
    }
}

#[test]
#[ignore = "requires a live Apple Vulkan GPU with MXFP4 E3 down_exps support"]
fn mxfp4_e3_dn_kernels_match_unpacked_soa() {
    let vk = match Vk::new(0) { Ok(v) => v, Err(e) => { eprintln!("SKIP: {e}"); return; } };
    if !vk.supports_mxfp4_e2() { eprintln!("SKIP: mxfp4_e2 disabled/unsupported"); return; }
    let b: &dyn Backend = &vk;
    let (rows, cols, n_mats) = (768usize, 4096usize, 2usize);
    let nb = cols / 32;
    let src_stride = rows * nb * 17;
    let dst_stride = crate::nemochonk::mxfp4_e2::e3_dn_stride(rows);
    let mut seed = 0x51e3_9a7b_1234_5678u64;
    let mut next = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); seed >> 33 };
    let mut raw = vec![0u8; n_mats * src_stride];
    for m in 0..n_mats {
        for r in 0..rows {
            let base_e = match r {
                0 => 0u8,
                1 => 233u8,
                _ => 112u8 + ((m * 11 + r) % 16) as u8,
            };
            for blk in 0..nb {
                let off = m * src_stride + (r * nb + blk) * 17;
                raw[off] = base_e + (next() & 7) as u8;
                for j in 0..16 { raw[off + 1 + j] = (next() & 0xff) as u8; }
            }
        }
    }
    let src = b.alloc(raw.len()).unwrap();
    let soa = b.alloc(raw.len()).unwrap();
    let e3 = b.alloc(n_mats * dst_stride).unwrap();
    b.put(&raw, &src, 0).unwrap();
    b.repack_soa(GgmlType::MXFP4, rows, cols, n_mats, src_stride, src.addr(), soa.addr()).unwrap();
    assert!(b.repack_soa_mxfp4_e3_dn(rows, n_mats, src_stride, dst_stride, src.addr(), e3.addr()).unwrap());

    // Outlier (span = 8) must fail cleanly.
    let mut bad = raw[..src_stride].to_vec();
    bad[0] = 100; bad[17] = 108;
    let bad_src = b.alloc(bad.len()).unwrap();
    let bad_dst = b.alloc(dst_stride).unwrap();
    b.put(&bad, &bad_src, 0).unwrap();
    assert!(!b.repack_soa_mxfp4_e3_dn(rows, 1, src_stride, dst_stride, bad_src.addr(), bad_dst.addr()).unwrap());

    // CPU byte-exact round-trip check on every row & block.
    let soa_host: Vec<u8> = b.get(&soa, 0, raw.len()).unwrap();
    let e3_host: Vec<u8> = b.get(&e3, 0, n_mats * dst_stride).unwrap();
    let qlen = rows * nb * 16;
    for m in 0..n_mats {
        assert_eq!(&soa_host[m * src_stride..m * src_stride + qlen], &e3_host[m * dst_stride..m * dst_stride + qlen]);
        for r in 0..rows {
            let off = m * dst_stride + qlen + r * 52;
            let mut pk = [0u32; 13];
            for (i, slot) in pk.iter_mut().enumerate() {
                *slot = u32::from_le_bytes(e3_host[off + i * 4..off + i * 4 + 4].try_into().unwrap());
            }
            let got = crate::nemochonk::mxfp4_e2::unpack_row_128_e3(pk);
            let ref_off = m * src_stride + qlen + r * nb;
            assert_eq!(&got[..], &soa_host[ref_off..ref_off + nb], "exp mismatch mat {m} row {r}");
        }
    }

    // Bit-exact GPU kernel checks across decode, pair10, scheduled verify, and prefill GEMMs.
    let x: Vec<f32> = (0..64 * cols).map(|i| ((i as f32 * 0.013).sin()) * 0.2).collect();
    let xb = b.alloc(x.len() * 4).unwrap();
    b.put(&x, &xb, 0).unwrap();
    let ids = b.alloc(20 * 4).unwrap();
    let ids_v: [i32; 20] = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0];
    b.put(&ids_v, &ids, 0).unwrap();

    // moe_gemv_unique_soa (dn_h_soa)
    let yr = b.alloc(4 * rows * 4).unwrap();
    let ye = b.alloc(4 * rows * 4).unwrap();
    b.moe_gemv_unique_soa(GgmlType::MXFP4, rows, cols, soa.addr(), src_stride, ids.addr(), 4, xb.addr(), cols, 1, yr.addr(), None, 0, true).unwrap();
    b.moe_gemv_unique_soa(GgmlType::MXFP4, rows, cols, e3.addr(), dst_stride, ids.addr(), 4, xb.addr(), cols, 1, ye.addr(), None, 0, true).unwrap();
    let gr: Vec<f32> = b.get(&yr, 0, 4 * rows).unwrap();
    let ge: Vec<f32> = b.get(&ye, 0, 4 * rows).unwrap();
    assert_eq!(gr.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), ge.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "moe_gemv_unique_soa e3 mismatch");

    // nemo_pair256
    let pr_b = b.alloc(20 * rows * 4).unwrap();
    let pe_b = b.alloc(20 * rows * 4).unwrap();
    assert!(b.nemo_pair10(rows, cols, soa.addr(), src_stride, ids.addr(), xb.addr(), 1, pr_b.addr(), 0.0).unwrap());
    assert!(b.nemo_pair10(rows, cols, e3.addr(), dst_stride, ids.addr(), xb.addr(), 1, pe_b.addr(), 0.0).unwrap());
    let pr: Vec<f32> = b.get(&pr_b, 0, 20 * rows).unwrap();
    let pe: Vec<f32> = b.get(&pe_b, 0, 20 * rows).unwrap();
    assert_eq!(pr.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), pe.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "nemo_pair256 e3 mismatch");

    // nemo_sched_gemv
    let desc = b.alloc(4 * (24 + 8 * 16)).unwrap();
    b.nemo_sched_build(ids.addr(), desc.addr(), 8, 2, n_mats).unwrap();
    let sr_b = b.alloc(8 * rows * 4).unwrap();
    let se_b = b.alloc(8 * rows * 4).unwrap();
    b.nemo_sched_gemv(GgmlType::MXFP4, rows, cols, soa.addr(), src_stride, desc.addr(), 8, xb.addr(), cols, 1, sr_b.addr(), 0.0, true).unwrap();
    b.nemo_sched_gemv(GgmlType::MXFP4, rows, cols, e3.addr(), dst_stride, desc.addr(), 8, xb.addr(), cols, 1, se_b.addr(), 0.0, true).unwrap();
    let sr: Vec<f32> = b.get(&sr_b, 0, 8 * rows).unwrap();
    let se: Vec<f32> = b.get(&se_b, 0, 8 * rows).unwrap();
    assert_eq!(sr.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), se.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "nemo_sched_gemv e3 mismatch");

    // gemm tile buckets: u=1, u=2, u=4, u=8, u=16, u=32, u=64
    let xr: Vec<i32> = (0..64).collect();
    let xrb = b.alloc(64 * 4).unwrap();
    b.put(&xr, &xrb, 0).unwrap();
    let tb_r = b.alloc(16).unwrap();
    let tb_e = b.alloc(16).unwrap();
    for (flag, cnt) in [(TILES1, 1u64), (TILES2, 2), (TILES4, 4), (TILES8, 8), (TILES16, 16), (TILES32, 32), (TILES64, 64)] {
        b.put(&[soa.addr() + src_stride as u64, cnt << 32], &tb_r, 0).unwrap();
        b.put(&[e3.addr() + dst_stride as u64, cnt << 32], &tb_e, 0).unwrap();
        let o_r = b.alloc(cnt as usize * rows * 4).unwrap();
        let o_e = b.alloc(cnt as usize * rows * 4).unwrap();
        b.gemm(GgmlType::MXFP4, rows, cols, tb_r.addr(), 1, xb.addr(), cols, 64, xrb.addr(), o_r.addr(), rows, flag | SOA_W).unwrap();
        b.gemm(GgmlType::MXFP4, rows, cols, tb_e.addr(), 1, xb.addr(), cols, 64, xrb.addr(), o_e.addr(), rows, flag | SOA_W | MXFP4_E2_W).unwrap();
        let gr: Vec<f32> = b.get(&o_r, 0, cnt as usize * rows).unwrap();
        let ge: Vec<f32> = b.get(&o_e, 0, cnt as usize * rows).unwrap();
        assert_eq!(gr.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), ge.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "gemm dn flag {flag:#x} e3 mismatch");
    }
}

#[test]
#[ignore = "requires a live Apple Vulkan GPU"]
fn aos_iq3_h_kernels_match_soa_within_f16_tolerance() {
    let vk = match Vk::new(0) { Ok(v) => v, Err(e) => { eprintln!("SKIP: {e}"); return; } };
    let b: &dyn Backend = &vk;
    let (rows, cols, k) = (768usize, 4096usize, 4usize);
    let mut seed = 0x9123_4567_89ab_cdefu64;
    let mut next = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); seed >> 33 };
    let x: Vec<f32> = (0..k * cols).map(|i| ((i as f32 * 0.017).sin()) * 0.1).collect();
    let xb = b.alloc(x.len() * 4).unwrap();
    b.put(&x, &xb, 0).unwrap();
    let ids = b.alloc(k * 4).unwrap();
    b.put(&[0i32, 0, 0, 0], &ids, 0).unwrap();
    for ty in [GgmlType::IQ3S, GgmlType::IQ3XXS] {
        let nb = cols / 256;
        let bb = ty.block_bytes();
        let stride = rows * nb * bb;
        let mut raw = vec![0u8; stride];
        for r in 0..rows {
            for blk in 0..nb {
                let off = (r * nb + blk) * bb;
                // Realistic small f16 scale (0x2400 ~ 0.015625)
                raw[off] = 0x00; raw[off + 1] = 0x24;
                for j in 2..bb { raw[off + j] = (next() & 0xff) as u8; }
            }
        }
        let aos = b.alloc(stride).unwrap();
        let soa = b.alloc(stride).unwrap();
        b.put(&raw, &aos, 0).unwrap();
        b.repack_soa(ty, rows, cols, 1, stride, aos.addr(), soa.addr()).unwrap();
        let ya = b.alloc(k * rows * 4).unwrap();
        let ys = b.alloc(k * rows * 4).unwrap();
        b.moe_gemv_unique_soa(ty, rows, cols, aos.addr(), stride, ids.addr(), k, xb.addr(), cols, 1, ya.addr(), None, 0, false).unwrap();
        b.moe_gemv_unique_soa(ty, rows, cols, soa.addr(), stride, ids.addr(), k, xb.addr(), cols, 1, ys.addr(), None, 0, true).unwrap();
        let a: Vec<f32> = b.get(&ya, 0, k * rows).unwrap();
        let s: Vec<f32> = b.get(&ys, 0, k * rows).unwrap();
        let mut num = 0f64;
        let mut den = 0f64;
        for (av, sv) in a.iter().zip(&s) {
            let d = (*av - *sv) as f64;
            num += d * d;
            den += (*sv as f64) * (*sv as f64);
        }
        let rel = (num / den.max(1e-12)).sqrt();
        assert!(rel < 1e-3, "{ty:?} aos_h rel_l2={rel}");
    }
}

#[test]
#[ignore = "requires a live Apple Vulkan GPU"]
fn m4_sx_kernels_match_baseline_and_bench() {
    let vk = match Vk::new(0) { Ok(v) => v, Err(e) => { eprintln!("SKIP: {e}"); return; } };
    let b: &dyn Backend = &vk;
    let rel_l2 = |a: &[f32], s: &[f32]| -> f64 {
        let (mut num, mut den) = (0f64, 0f64);
        for (&av, &sv) in a.iter().zip(s) {
            let d = (av - sv) as f64;
            num += d * d;
            den += (sv as f64) * (sv as f64);
        }
        (num / den.max(1e-12)).sqrt()
    };
    let bench = |f: &dyn Fn()| -> f64 {
        f(); vk.sync().unwrap();
        let t0 = std::time::Instant::now();
        let reps = 60;
        for _ in 0..reps { f(); }
        vk.sync().unwrap();
        t0.elapsed().as_secs_f64() * 1e6 / reps as f64
    };
    let mut seed = 0x1357_9bdf_2468_ace0u64;
    let mut next = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); seed >> 33 };
    let nt = 4usize;

    // 1. Q5_K lm_head-like (16384x3072) + argmax
    {
        let (rows, cols) = (16384usize, 3072usize);
        let nb = cols / 256;
        let stride = rows * nb * 176;
        let mut raw = vec![0u8; stride];
        for blk in 0..rows * nb {
            let off = blk * 176;
            raw[off] = 0x00; raw[off + 1] = 0x24; raw[off + 2] = 0x00; raw[off + 3] = 0x20;
            for j in 4..176 { raw[off + j] = (next() & 0xff) as u8; }
        }
        let wb = b.alloc(stride).unwrap();
        b.put(&raw, &wb, 0).unwrap();
        let x: Vec<f32> = (0..nt * cols).map(|i| ((i as f32 * 0.013).sin()) * 0.25).collect();
        let xb = b.alloc(x.len() * 4).unwrap();
        b.put(&x, &xb, 0).unwrap();
        let x16 = b.alloc(nt * cols * 2).unwrap();
        vk.run("f32_to_f16", &[], [(cols / 2).div_ceil(256), nt, 1], &[&xb.addr(), &x16.addr(), &(cols as u32), &(cols as u32), &(nt as u32), &(nt as u32)]).unwrap();
        let y0 = b.alloc(nt * rows * 4).unwrap();
        let y1 = b.alloc(nt * rows * 4).unwrap();
        let t_old = bench(&|| { vk.run("gemvn_q5k_f16_m4", &[], [rows.div_ceil(16), 1, 1], &[&wb.addr(), &x16.addr(), &y0.addr(), &(rows as u32), &(cols as u32), &(cols as u32), &(rows as u32), &(nt as u32), &1.0f32]).unwrap(); });
        let t_new = bench(&|| { vk.run("gemvn_q5k_f16_sx_m4", &[], [rows.div_ceil(128), 1, 1], &[&wb.addr(), &x16.addr(), &y1.addr(), &(rows as u32), &(cols as u32), &(cols as u32), &(rows as u32), &(nt as u32), &1.0f32]).unwrap(); });
        let a: Vec<f32> = b.get(&y0, 0, nt * rows).unwrap();
        let c: Vec<f32> = b.get(&y1, 0, nt * rows).unwrap();
        let r = rel_l2(&a, &c);
        eprintln!("Q5K m4 16384x3072: old={t_old:.1}us new={t_new:.1}us ({:.2}x) rel_l2={r:.2e}", t_old / t_new);
        assert!(r < 1e-3, "Q5K m4_sx rel_l2={r}");
        // Argmax parity check
        let tp0 = b.alloc(nt * rows.div_ceil(16) * 8).unwrap();
        let tp1 = b.alloc(nt * rows.div_ceil(128) * 8).unwrap();
        let o0 = b.alloc(nt * 8).unwrap();
        let o1 = b.alloc(nt * 8).unwrap();
        vk.run("gemvn_q5k_f16_m4_argmax", &[], [rows.div_ceil(16), 1, 1], &[&wb.addr(), &x16.addr(), &tp0.addr(), &(rows as u32), &(cols as u32), &(cols as u32), &(rows as u32), &(nt as u32), &1.0f32, &tp0.addr()]).unwrap();
        vk.run("argmax_tiles", &[], [nt, 1, 1], &[&tp0.addr(), &o0.addr(), &(rows.div_ceil(16) as u32), &(rows as u32)]).unwrap();
        vk.run("gemvn_q5k_f16_sx_argmax_m4", &[], [rows.div_ceil(128), 1, 1], &[&wb.addr(), &x16.addr(), &tp1.addr(), &(rows as u32), &(cols as u32), &(cols as u32), &(rows as u32), &(nt as u32), &1.0f32, &tp1.addr()]).unwrap();
        vk.run("argmax_tiles", &[], [nt, 1, 1], &[&tp1.addr(), &o1.addr(), &(rows.div_ceil(128) as u32), &(rows as u32)]).unwrap();
        let a0 = b.get::<i32>(&o0, 0, nt * 2).unwrap();
        let a1 = b.get::<i32>(&o1, 0, nt * 2).unwrap();
        for r in 0..nt {
            assert_eq!(a0[2 * r + 1], a1[2 * r + 1], "Q5K argmax m4 idx mismatch at row {r}");
        }
    }

    // 2. Q6_K m4 (l4_sx 12288x3072, l8_sx 4096x3072, l16_sx 1024x3072)
    for (rows, cols, kname, rpw) in [
        (12288usize, 3072usize, "gemvn_q6k_f16_m4_l4_sx", 64usize),
        (4096, 3072, "gemvn_q6k_f16_m4_l8_sx", 32),
        (1024, 3072, "gemvn_q6k_f16_m4_l16_sx", 16),
    ] {
        let nb = cols / 256;
        let stride = rows * nb * 210;
        let mut raw = vec![0u8; stride];
        for blk in 0..rows * nb {
            let off = blk * 210;
            raw[off + 208] = 0x00; raw[off + 209] = 0x24;
            for j in 0..208 { raw[off + j] = (next() & 0xff) as u8; }
        }
        let aos = b.alloc(stride).unwrap();
        let soa = b.alloc(stride).unwrap();
        b.put(&raw, &aos, 0).unwrap();
        b.repack_soa(GgmlType::Q6K, rows, cols, 1, stride, aos.addr(), soa.addr()).unwrap();
        let x: Vec<f32> = (0..nt * cols).map(|i| ((i as f32 * 0.011).sin()) * 0.25).collect();
        let xb = b.alloc(x.len() * 4).unwrap();
        b.put(&x, &xb, 0).unwrap();
        let x16 = b.alloc(nt * cols * 2).unwrap();
        vk.run("f32_to_f16", &[], [(cols / 2).div_ceil(256), nt, 1], &[&xb.addr(), &x16.addr(), &(cols as u32), &(cols as u32), &(nt as u32), &(nt as u32)]).unwrap();
        let y0 = b.alloc(nt * rows * 4).unwrap();
        let y1 = b.alloc(nt * rows * 4).unwrap();
        let t_old = bench(&|| { vk.run("gemvn_q6k_f16_m4_soa", &[], [rows.div_ceil(16), 1, 1], &[&soa.addr(), &x16.addr(), &y0.addr(), &(rows as u32), &(cols as u32), &(cols as u32), &(rows as u32), &(nt as u32), &1.0f32]).unwrap(); });
        let t_new = bench(&|| { vk.run(kname, &[], [rows.div_ceil(rpw), 1, 1], &[&soa.addr(), &x16.addr(), &y1.addr(), &(rows as u32), &(cols as u32), &(cols as u32), &(rows as u32), &(nt as u32), &1.0f32]).unwrap(); });
        let a: Vec<f32> = b.get(&y0, 0, nt * rows).unwrap();
        let c: Vec<f32> = b.get(&y1, 0, nt * rows).unwrap();
        let r = rel_l2(&a, &c);
        eprintln!("Q6K m4 {rows}x{cols} ({kname}): old={t_old:.1}us new={t_new:.1}us ({:.2}x) rel_l2={r:.2e}", t_old / t_new);
        assert!(r < 1e-3, "{kname} rel_l2={r}");
    }
}
