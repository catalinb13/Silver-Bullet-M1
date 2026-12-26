//! Fast Vulkan microbenchmark for NemoChonk Q3_K_XL shapes on Apple M1 Max (no 46 GB GGUF load).
//! Reports median/mean latency and effective weight bandwidth (GB/s) for GEMV, MoE GEMV, and dense/narrow GEMM.
use rusting_strata::backend::{self, GpuTensor, TILES4, TILES8, TILES16, TILES32};
use rusting_strata::quant::GgmlType;
use std::time::Instant;

fn make_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut s = seed;
    let mut out = vec![0u8; len];
    for chunk in out.chunks_mut(8) {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let b = s.to_le_bytes();
        chunk.copy_from_slice(&b[..chunk.len()]);
    }
    out
}

fn bench_gemv(be: &dyn backend::Backend, name: &str, ty: GgmlType, rows: usize, cols: usize, reps: usize, iters: usize) {
    let wbytes = ty.row_bytes(cols as u64) * rows;
    let mut wdata = make_bytes(wbytes, (rows as u64) << 16 ^ cols as u64 ^ wbytes as u64);
    // Keep f16/f32 scales finite so no NaN slow paths skew timings.
    if ty == GgmlType::F32 {
        for c in wdata.chunks_exact_mut(4) {
            let v = ((c[0] as i32 - 128) as f32) * 0.001;
            c.copy_from_slice(&v.to_le_bytes());
        }
    } else if matches!(ty, GgmlType::Q6K | GgmlType::Q5K | GgmlType::Q8_0 | GgmlType::IQ3S | GgmlType::IQ3XXS) {
        let bb = ty.block_bytes();
        for blk in wdata.chunks_exact_mut(bb) {
            let off = match ty { GgmlType::Q6K => 208, _ => 0 };
            blk[off..off + 2].copy_from_slice(&0x3000u16.to_le_bytes()); // ~0.125 f16
            if ty == GgmlType::Q5K { blk[2..4].copy_from_slice(&0x2c00u16.to_le_bytes()); }
        }
    } else if ty == GgmlType::MXFP4 {
        for blk in wdata.chunks_exact_mut(17) { blk[0] = 124; } // 2^-3
    }
    let wbuf = be.alloc(wbytes).unwrap();
    be.htod(&wdata, &wbuf, 0).unwrap();
    let wt = GpuTensor::new(ty, rows, cols, wbuf);
    let x: Vec<f32> = (0..cols).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
    let xb = be.alloc(cols * 4).unwrap();
    let yb = be.alloc(rows * 4).unwrap();
    be.put(&x, &xb, 0).unwrap();
    let xq = be.xq_buf();
    // Warmup
    for _ in 0..3 { be.gemv(&wt, xb.addr(), yb.addr()).unwrap(); }
    be.sync().unwrap();

    // Measure with quant_xq included (as standalone gemv)
    let mut best = f64::MAX;
    for _ in 0..reps {
        let t0 = Instant::now();
        for _ in 0..iters { be.gemv(&wt, xb.addr(), yb.addr()).unwrap(); }
        be.sync().unwrap();
        best = best.min(t0.elapsed().as_secs_f64() / iters as f64);
    }
    // Measure with x pre-quantized (gemv_xq)
    let mut best_xq = best;
    if let Some(xq) = xq {
        if !ty.float_x() {
            be.quantize_xq(xb.addr(), 0, cols, 1, xq).unwrap();
            be.sync().unwrap();
            best_xq = f64::MAX;
            for _ in 0..reps {
                let t0 = Instant::now();
                for _ in 0..iters { be.gemv_xq(&wt, xb.addr(), xq, yb.addr()).unwrap(); }
                be.sync().unwrap();
                best_xq = best_xq.min(t0.elapsed().as_secs_f64() / iters as f64);
            }
        }
    }
    let mb = wbytes as f64 / 1e6;
    println!("{name:26} {:6}x{:<5} {:7} {:6.2} MB | {:6.1} us ({:5.1} GB/s) | preq {:6.1} us ({:5.1} GB/s)",
        rows, cols, ty.name(), mb, best * 1e6, wbytes as f64 / best / 1e9, best_xq * 1e6, wbytes as f64 / best_xq / 1e9);
}

fn bench_moe(be: &dyn backend::Backend, name: &str, ty: GgmlType, rows: usize, cols: usize, k: usize, n_exp: usize, xg: usize, unique: bool, reps: usize, iters: usize) {
    let ebytes = ty.row_bytes(cols as u64) * rows;
    let total = ebytes * n_exp;
    let mut wdata = make_bytes(total, (rows as u64) << 12 ^ n_exp as u64 ^ total as u64);
    if ty == GgmlType::MXFP4 {
        for blk in wdata.chunks_exact_mut(17) { blk[0] = 124; }
    } else if matches!(ty, GgmlType::IQ3S | GgmlType::IQ3XXS) {
        let bb = ty.block_bytes();
        for blk in wdata.chunks_exact_mut(bb) { blk[0..2].copy_from_slice(&0x3000u16.to_le_bytes()); }
    }
    let wbuf = be.alloc(total).unwrap();
    be.htod(&wdata, &wbuf, 0).unwrap();
    let ids: Vec<i32> = (0..k).map(|i| ((i * 7 + 3) % n_exp) as i32).collect();
    let idsb = be.alloc(k * 4).unwrap();
    be.put(&ids, &idsb, 0).unwrap();
    let ntok = k / xg;
    let x: Vec<f32> = (0..ntok * cols).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
    let xb = be.alloc(ntok * cols * 4).unwrap();
    let yb = be.alloc(k * rows * 4).unwrap();
    be.put(&x, &xb, 0).unwrap();
    let xq = be.xq_buf().unwrap_or(0);
    if xq != 0 && !ty.float_x() { be.quantize_xq(xb.addr(), cols, cols, ntok, xq).unwrap(); }
    let call = || if unique {
        be.moe_gemv_unique(ty, rows, cols, wbuf.addr(), ebytes, idsb.addr(), k, xb.addr(), cols, xg, yb.addr(), None, xq)
    } else {
        be.moe_gemv(ty, rows, cols, wbuf.addr(), ebytes, idsb.addr(), k, xb.addr(), cols, xg, yb.addr(), None, xq)
    };
    for _ in 0..3 { call().unwrap(); }
    be.sync().unwrap();
    let mut best = f64::MAX;
    for _ in 0..reps {
        let t0 = Instant::now();
        for _ in 0..iters { call().unwrap(); }
        be.sync().unwrap();
        best = best.min(t0.elapsed().as_secs_f64() / iters as f64);
    }
    let active = (ebytes * k) as f64;
    println!("{name:26} {:6}x{:<5} {:7} {:6.2} MB (k={k} xg={xg:2}) | {:6.1} us ({:5.1} GB/s)",
        rows, cols, ty.name(), active / 1e6, best * 1e6, active / best / 1e9);
}

fn bench_gemm_dense(be: &dyn backend::Backend, name: &str, ty: GgmlType, rows: usize, cols: usize, nt: usize, reps: usize, iters: usize) {
    let wbytes = ty.row_bytes(cols as u64) * rows;
    let mut wdata = make_bytes(wbytes, (rows as u64) << 16 ^ cols as u64);
    if matches!(ty, GgmlType::Q6K | GgmlType::Q8_0) {
        let bb = ty.block_bytes();
        for blk in wdata.chunks_exact_mut(bb) {
            let off = if ty == GgmlType::Q6K { 208 } else { 0 };
            blk[off..off + 2].copy_from_slice(&0x3000u16.to_le_bytes());
        }
    }
    let wbuf = be.alloc(wbytes).unwrap();
    be.htod(&wdata, &wbuf, 0).unwrap();
    let wt = GpuTensor::new(ty, rows, cols, wbuf);
    let xb = be.alloc(nt * cols * 4).unwrap();
    let yb = be.alloc(nt * rows * 4).unwrap();
    let x = vec![0.1f32; nt * cols];
    be.put(&x, &xb, 0).unwrap();
    for _ in 0..2 { be.gemm_dense(&wt, nt, xb.addr(), cols, yb.addr(), rows, 0).unwrap(); }
    be.sync().unwrap();
    let mut best = f64::MAX;
    for _ in 0..reps {
        let t0 = Instant::now();
        for _ in 0..iters { be.gemm_dense(&wt, nt, xb.addr(), cols, yb.addr(), rows, 0).unwrap(); }
        be.sync().unwrap();
        best = best.min(t0.elapsed().as_secs_f64() / iters as f64);
    }
    let flops = 2.0 * rows as f64 * cols as f64 * nt as f64;
    println!("{name:26} {:6}x{:<5} {:7} nt={nt:3} | {:6.2} ms ({:5.2} TFLOPS, {:5.1} GB/s w)",
        rows, cols, ty.name(), best * 1e3, flops / best / 1e12, wbytes as f64 / best / 1e9);
}

fn bench_moe_gemm(be: &dyn backend::Backend, name: &str, ty: GgmlType, rows: usize, cols: usize, n_exp: usize, uses: usize, flag: i32, bm: usize, reps: usize, iters: usize) {
    let ebytes = ty.row_bytes(cols as u64) * rows;
    let total = ebytes * n_exp;
    let mut wdata = make_bytes(total, (rows as u64) << 12 ^ uses as u64);
    if ty == GgmlType::MXFP4 { for blk in wdata.chunks_exact_mut(17) { blk[0] = 124; } }
    else { let bb = ty.block_bytes(); for blk in wdata.chunks_exact_mut(bb) { blk[0..2].copy_from_slice(&0x3000u16.to_le_bytes()); } }
    let wbuf = be.alloc(total).unwrap();
    be.htod(&wdata, &wbuf, 0).unwrap();
    let nt = 512usize;
    let xb = be.alloc(nt * cols * 4).unwrap();
    be.put(&vec![0.1f32; nt * cols], &xb, 0).unwrap();
    let mut tiles = Vec::<u64>::new();
    let mut xrow = Vec::<i32>::new();
    for e in 0..n_exp {
        let m0 = xrow.len();
        for at in (0..uses).step_by(bm) {
            tiles.push(wbuf.addr() + (e * ebytes) as u64);
            tiles.push((m0 + at) as u64 | (bm.min(uses - at) as u64) << 32);
        }
        for u in 0..uses { xrow.push(((e * 13 + u * 7) % nt) as i32); }
    }
    let n_tiles = tiles.len() / 2;
    let tb = be.alloc(tiles.len() * 8).unwrap();
    let rb = be.alloc(xrow.len() * 4).unwrap();
    be.put(&tiles, &tb, 0).unwrap();
    be.put(&xrow, &rb, 0).unwrap();
    let yb = be.alloc(xrow.len() * rows * 4).unwrap();
    for _ in 0..2 { be.gemm(ty, rows, cols, tb.addr(), n_tiles, xb.addr(), cols, nt, rb.addr(), yb.addr(), rows, flag).unwrap(); }
    be.sync().unwrap();
    let mut best = f64::MAX;
    for _ in 0..reps {
        let t0 = Instant::now();
        for _ in 0..iters { be.gemm(ty, rows, cols, tb.addr(), n_tiles, xb.addr(), cols, nt, rb.addr(), yb.addr(), rows, flag).unwrap(); }
        be.sync().unwrap();
        best = best.min(t0.elapsed().as_secs_f64() / iters as f64);
    }
    let flops = 2.0 * rows as f64 * cols as f64 * (n_exp * uses) as f64;
    println!("{name:26} {:6}x{:<5} {:7} bm={bm:2} e={n_exp} u={uses:2} | {:6.2} ms ({:5.2} TFLOPS, {:5.1} GB/s w)",
        rows, cols, ty.name(), best * 1e3, flops / best / 1e12, total as f64 / best / 1e9);
}

fn main() {
    let be = backend::open(Some("vulkan"), 0).unwrap();
    println!("=== GEMV (M1 Max DRAM roof ~302 GB/s) ===");
    bench_gemv(&*be, "attn_k", GgmlType::Q6K, 9216, 3072, 3, 20);
    bench_gemv(&*be, "attn_v", GgmlType::Q6K, 4608, 3072, 3, 20);
    bench_gemv(&*be, "ffn_up_shexp", GgmlType::Q6K, 4096, 3072, 3, 20);
    bench_gemv(&*be, "ffn_down_shexp", GgmlType::Q6K, 3072, 4096, 3, 20);
    bench_gemv(&*be, "ffn_up_dense", GgmlType::Q6K, 12288, 3072, 3, 15);
    bench_gemv(&*be, "output", GgmlType::Q5K, 262144, 3072, 3, 4);
    bench_gemv(&*be, "attn_q/o", GgmlType::Q8_0, 3072, 3072, 3, 20);
    bench_gemv(&*be, "attn_gate", GgmlType::Q8_0, 3072, 1536, 3, 20);
    bench_gemv(&*be, "lat_down", GgmlType::Q8_0, 768, 3072, 3, 20);
    bench_gemv(&*be, "lat_up", GgmlType::Q8_0, 3072, 768, 3, 20);
    bench_gemv(&*be, "gate_inp", GgmlType::F32, 512, 3072, 3, 20);
    bench_gemv(&*be, "cold_f32_536MB", GgmlType::F32, 4096, 32768, 2, 4);
    println!("\n=== MoE GEMV (k=10, 64 experts in pool) ===");
    bench_moe(&*be, "up_exps (old)", GgmlType::MXFP4, 4096, 768, 10, 64, 10, false, 3, 20);
    bench_moe(&*be, "up_exps (fast)", GgmlType::MXFP4, 4096, 768, 10, 64, 10, true, 3, 20);
    bench_moe(&*be, "down_exps (old)", GgmlType::MXFP4, 768, 4096, 10, 64, 1, false, 3, 20);
    bench_moe(&*be, "down_exps (fast)", GgmlType::MXFP4, 768, 4096, 10, 64, 1, true, 3, 20);
    bench_moe(&*be, "down_exps (old)", GgmlType::IQ3S, 768, 4096, 10, 64, 1, false, 3, 20);
    bench_moe(&*be, "down_exps (fast)", GgmlType::IQ3S, 768, 4096, 10, 64, 1, true, 3, 20);
    bench_moe(&*be, "down_exps (old)", GgmlType::IQ3XXS, 768, 4096, 10, 64, 1, false, 3, 20);
    bench_moe(&*be, "down_exps (fast)", GgmlType::IQ3XXS, 768, 4096, 10, 64, 1, true, 3, 20);
    println!("\n=== Dense GEMM (prefill) ===");
    bench_gemm_dense(&*be, "attn_k pp512", GgmlType::Q6K, 9216, 3072, 512, 3, 6);
    bench_gemm_dense(&*be, "attn_q pp512", GgmlType::Q8_0, 3072, 3072, 512, 3, 6);
    bench_gemm_dense(&*be, "attn_k pp128", GgmlType::Q6K, 9216, 3072, 128, 3, 10);
    bench_gemm_dense(&*be, "alpha pp128", GgmlType::BF16, 24, 3072, 128, 3, 20);
    bench_gemm_dense(&*be, "beta pp128", GgmlType::BF16, 72, 3072, 128, 3, 20);
    bench_gemm_dense(&*be, "gate_inp pp128", GgmlType::F32, 512, 3072, 128, 3, 10);
    println!("\n=== Narrow MoE GEMM ===");
    bench_moe_gemm(&*be, "up MXFP4 u=3 bm=4", GgmlType::MXFP4, 4096, 768, 64, 3, TILES4, 4, 3, 6);
    bench_moe_gemm(&*be, "up MXFP4 u=3 bm=8", GgmlType::MXFP4, 4096, 768, 64, 3, TILES8, 8, 3, 6);
    bench_moe_gemm(&*be, "up MXFP4 u=6", GgmlType::MXFP4, 4096, 768, 64, 6, TILES8, 8, 3, 6);
    bench_moe_gemm(&*be, "up MXFP4 u=6", GgmlType::MXFP4, 4096, 768, 64, 6, TILES32, 32, 3, 6);
    bench_moe_gemm(&*be, "up MXFP4 u=14 bm=16", GgmlType::MXFP4, 4096, 768, 64, 14, TILES16, 16, 3, 6);
    bench_moe_gemm(&*be, "up MXFP4 u=14 bm=32", GgmlType::MXFP4, 4096, 768, 64, 14, TILES32, 32, 3, 6);
    bench_moe_gemm(&*be, "up MXFP4 u=28", GgmlType::MXFP4, 4096, 768, 64, 28, TILES32, 32, 3, 6);
    bench_moe_gemm(&*be, "down IQ3S u=3 bm=4", GgmlType::IQ3S, 768, 4096, 64, 3, TILES4, 4, 3, 6);
    bench_moe_gemm(&*be, "down IQ3S u=3 bm=8", GgmlType::IQ3S, 768, 4096, 64, 3, TILES8, 8, 3, 6);
    bench_moe_gemm(&*be, "down IQ3S u=6", GgmlType::IQ3S, 768, 4096, 64, 6, TILES8, 8, 3, 6);
    bench_moe_gemm(&*be, "down IQ3S u=6", GgmlType::IQ3S, 768, 4096, 64, 6, TILES32, 32, 3, 6);
    println!("\n=== Decode Misc (nemo_read / nemo_write / nemo_gdp) ===");
    {
        let n = 3072usize;
        let xs = be.alloc(3 * n * 4).unwrap();
        let w = be.alloc(3 * 4).unwrap();
        let mix = be.alloc(9 * 4).unwrap();
        let norm = be.alloc(n * 4).unwrap();
        let out = be.alloc(n * 4).unwrap();
        be.put(&vec![0.1f32; 3 * n], &xs, 0).unwrap();
        be.put(&[0.3f32, 0.3, 0.4], &w, 0).unwrap();
        be.put(&[0.9f32, 0.05, 0.05, 0.05, 0.9, 0.05, 0.05, 0.05, 0.9], &mix, 0).unwrap();
        be.put(&vec![1.0f32; n], &norm, 0).unwrap();
        for _ in 0..5 { be.nemo_read(xs.addr(), w.addr(), norm.addr(), out.addr(), n, 1e-5).unwrap(); }
        be.sync().unwrap();
        let t0 = Instant::now();
        for _ in 0..100 { be.nemo_read(xs.addr(), w.addr(), norm.addr(), out.addr(), n, 1e-5).unwrap(); }
        be.sync().unwrap();
        let dt = t0.elapsed().as_secs_f64() / 100.0;
        println!("{:26} {:6}x{:<5} {:7} | {:6.1} us (x80 = {:.2} ms/tok)", "nemo_read", n, 3, "F32", dt * 1e6, dt * 80.0 * 1e3);

        for _ in 0..5 { be.nemo_write(xs.addr(), mix.addr(), w.addr(), out.addr(), n).unwrap(); }
        be.sync().unwrap();
        let t0 = Instant::now();
        for _ in 0..100 { be.nemo_write(xs.addr(), mix.addr(), w.addr(), out.addr(), n).unwrap(); }
        be.sync().unwrap();
        let dt = t0.elapsed().as_secs_f64() / 100.0;
        println!("{:26} {:6}x{:<5} {:7} | {:6.1} us (x72 = {:.2} ms/tok)", "nemo_write", n, 3, "F32", dt * 1e6, dt * 72.0 * 1e3);

        let (h, dk, dv, r) = (24usize, 128usize, 64usize, 3usize);
        let ch = h * (dk + r * (dk + dv));
        let mixed = be.alloc(ch * 4).unwrap();
        let al = be.alloc(h * 4).unwrap();
        let be_b = be.alloc(r * h * 4).unwrap();
        let gt = be.alloc(h * dv * 4).unwrap();
        let dtb = be.alloc(h * 4).unwrap();
        let aa = be.alloc(h * 4).unwrap();
        let gn = be.alloc(h * dv * 4).unwrap();
        let st = be.alloc(h * dv * dk * 4).unwrap();
        let go = be.alloc(h * dv * 4).unwrap();
        be.put(&vec![0.01f32; ch], &mixed, 0).unwrap();
        be.put(&vec![1.0f32; h * dv], &gn, 0).unwrap();
        for _ in 0..5 { be.nemo_gdp(mixed.addr(), al.addr(), be_b.addr(), gt.addr(), dtb.addr(), aa.addr(), gn.addr(), st.addr(), go.addr(), h, dk, dv, r, 1.0 / (dk as f32).sqrt(), 1e-5, None).unwrap(); }
        be.sync().unwrap();
        let t0 = Instant::now();
        for _ in 0..50 { be.nemo_gdp(mixed.addr(), al.addr(), be_b.addr(), gt.addr(), dtb.addr(), aa.addr(), gn.addr(), st.addr(), go.addr(), h, dk, dv, r, 1.0 / (dk as f32).sqrt(), 1e-5, None).unwrap(); }
        be.sync().unwrap();
        let dt = t0.elapsed().as_secs_f64() / 50.0;
        let sb = (h * dv * dk * 4) as f64;
        println!("{:26} h={h:2} dv={dv} dk={dk} | {:6.1} us ({:5.1} GB/s R+W, x32 = {:.2} ms/tok)", "nemo_gdp", dt * 1e6, 2.0 * sb / dt / 1e9, dt * 32.0 * 1e3);
    }
    let _ = TILES16;
}
