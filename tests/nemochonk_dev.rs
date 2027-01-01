//! The GPU kernels of NemoChonk: the all-device decode (`nemo_read`, `nemo_write`, `nemo_kv`, `nemo_attn`) and the
//! prompt-chunk path (`nemo_attn_chunk`, `nemo_conv_chunk`, `nemo_gdp_scan`) against plain f32 host code that follows
//! `src/nemochonk/forward.rs`. The CUDA IQ expert projections are checked against the CPU integer dots.
mod common;
use half::f16;
use rusting_strata::backend::Backend;

fn rand(n: usize, seed: &mut u64, scale: f32) -> Vec<f32> {
    (0..n).map(|_| { *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (((*seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5) * 2.0 * scale }).collect()
}
fn r16(x: f32) -> f32 { f16::from_f32(x).to_f32() }
fn rel(a: &[f32], b: &[f32]) -> f64 {
    let (n, d) = a.iter().zip(b).fold((0f64, 0f64), |(n, d), (x, y)| (n + ((x - y) as f64).powi(2), d + (*y as f64).powi(2)));
    (n / d.max(1e-30)).sqrt()
}

#[test]
fn nemo_read_write_match_host() {
    for (bk, gpu) in common::backends_except(&["cuda"]) { // CUDA has no NemoChonk kernels yet
    eprintln!("backend {bk}");
    let g: &dyn Backend = &*gpu;
    let (n, eps) = (3072usize, 1e-5f32);
    let mut s = 7;
    let x = rand(3 * n, &mut s, 2.0);
    let (w, norm, mix, wr, u) = (rand(3, &mut s, 1.0), rand(n, &mut s, 1.5), rand(9, &mut s, 1.0), rand(3, &mut s, 1.0), rand(n, &mut s, 1.0));
    let (xb, wb, nb, ob) = (common::up(g, &x), common::up(g, &w), common::up(g, &norm), g.zeros::<f32>(n).unwrap());
    g.nemo_read(xb.addr(), wb.addr(), nb.addr(), ob.addr(), n, eps).unwrap();
    let got: Vec<f32> = common::down(g, &ob);
    let sum: Vec<f32> = (0..n).map(|e| (0..3).map(|s| w[s] * x[s * n + e]).sum()).collect();
    let inv = 1.0 / (sum.iter().map(|v| v * v).sum::<f32>() / n as f32 + eps).sqrt();
    let want: Vec<f32> = sum.iter().zip(&norm).map(|(v, w)| v * inv * w).collect();
    assert!(rel(&got, &want) < 1e-5, "nemo_read rel err {:e}", rel(&got, &want));
    let (mb, wrb, ub) = (common::up(g, &mix), common::up(g, &wr), common::up(g, &u));
    g.nemo_write(xb.addr(), mb.addr(), wrb.addr(), ub.addr(), n).unwrap();
    let got: Vec<f32> = common::down(g, &xb);
    let mut want = vec![0f32; 3 * n];
    for o in 0..3 { for e in 0..n { want[o * n + e] = (0..3).map(|i| mix[o * 3 + i] * x[i * n + e]).sum::<f32>() + wr[o] * u[e]; } }
    assert!(rel(&got, &want) < 1e-6, "nemo_write rel err {:e}", rel(&got, &want));
    }
}

#[test]
fn nemo_kv_and_attention_match_host() {
    for (bk, gpu) in common::backends_except(&["cuda"]) { // CUDA has no NemoChonk kernels yet
    eprintln!("backend {bk}");
    let g: &dyn Backend = &*gpu;
    let (nh, hd, id, steps, eps) = (16usize, 256usize, 128usize, 40usize, 1e-5f32);
    let mut s = 11;
    let (nw, nb) = (rand(id, &mut s, 1.0), rand(id, &mut s, 0.3));
    let (nwb, nbb) = (common::up(g, &nw), common::up(g, &nb));
    let (kc, vc, ic) = (g.zeros::<f32>(steps * hd).unwrap(), g.zeros::<f32>(steps * hd).unwrap(), g.zeros::<f32>(steps * id).unwrap());
    let (mut hk, mut hv, mut hi) = (vec![], vec![], vec![]);
    for pos in 0..steps {
        let (k, v, ik) = (rand(hd, &mut s, 3.0), rand(hd, &mut s, 3.0), rand(id, &mut s, 3.0));
        let (kb, vb, ib) = (common::up(g, &k), common::up(g, &v), common::up(g, &ik));
        g.nemo_kv(kb.addr(), vb.addr(), ib.addr(), nwb.addr(), nbb.addr(), kc.addr(), vc.addr(), ic.addr(), pos, hd, id, eps).unwrap();
        hk.extend(k.iter().map(|&x| r16(x)));
        hv.extend(v.iter().map(|&x| r16(x)));
        let mean = ik.iter().sum::<f32>() / id as f32;
        let var = ik.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / id as f32;
        let inv = 1.0 / (var + eps).sqrt();
        hi.extend(ik.iter().zip(&nw).zip(&nb).map(|((x, w), b)| r16((x - mean) * inv * w + b)));
    }
    let (gk, gv, gi): (Vec<f32>, Vec<f32>, Vec<f32>) = (common::down(g, &kc), common::down(g, &vc), common::down(g, &ic));
    let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    eprintln!("cache entries that differ from the host's f16 rounding: k {} of {}, v {} of {}, idx {} of {}", diff(&gk, &hk), hk.len(), diff(&gv, &hv), hv.len(), diff(&gi, &hi), hi.len());
    assert_eq!(diff(&gk, &hk), 0, "K rows are not the host's f16 values");
    assert_eq!(diff(&gv, &hv), 0, "V rows are not the host's f16 values");
    assert!(rel(&gi, &hi) < 1e-3, "indexer key rel err {:e}", rel(&gi, &hi));
    // Batched KV write (`nemo_kv_batch`) covering nonzero starting position and multi-row chunks.
    let (bkc, bvc, bic) = (g.zeros::<f32>(steps * hd).unwrap(), g.zeros::<f32>(steps * hd).unwrap(), g.zeros::<f32>(steps * id).unwrap());
    let (mut bhk, mut bhv, mut bhi) = (vec![], vec![], vec![]);
    let mut bpos = 0usize;
    for bnt in [13usize, 1, 26] {
        let (k, v, ik) = (rand(bnt * hd, &mut s, 3.0), rand(bnt * hd, &mut s, 3.0), rand(bnt * id, &mut s, 3.0));
        let (kb, vb, ib) = (common::up(g, &k), common::up(g, &v), common::up(g, &ik));
        g.nemo_kv_batch(kb.addr(), vb.addr(), ib.addr(), nwb.addr(), nbb.addr(), bkc.addr(), bvc.addr(), bic.addr(), bpos, bnt, hd, id, eps).unwrap();
        bhk.extend(k.iter().map(|&x| r16(x)));
        bhv.extend(v.iter().map(|&x| r16(x)));
        for t in 0..bnt {
            let row = &ik[t * id..(t + 1) * id];
            let mean = row.iter().sum::<f32>() / id as f32;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / id as f32;
            let inv = 1.0 / (var + eps).sqrt();
            bhi.extend(row.iter().zip(&nw).zip(&nb).map(|((x, w), b)| r16((x - mean) * inv * w + b)));
        }
        bpos += bnt;
    }
    let (bgk, bgv, bgi): (Vec<f32>, Vec<f32>, Vec<f32>) = (common::down(g, &bkc), common::down(g, &bvc), common::down(g, &bic));
    assert_eq!(diff(&bgk, &bhk), 0, "nemo_kv_batch K mismatch");
    assert_eq!(diff(&bgv, &bhv), 0, "nemo_kv_batch V mismatch");
    assert!(rel(&bgi, &bhi) < 1e-3, "nemo_kv_batch indexer key rel err {:e}", rel(&bgi, &bhi));
    // Attention over the cache the host built.
    let q = rand(nh * hd, &mut s, 1.0);
    let (qb, ob) = (common::up(g, &q), g.zeros::<f32>(nh * hd).unwrap());
    let (hkb, hvb) = (common::up(g, &hk), common::up(g, &hv));
    g.nemo_attn(qb.addr(), hkb.addr(), hvb.addr(), ob.addr(), steps, hd, nh, 1.0 / (hd as f32).sqrt()).unwrap();
    let got: Vec<f32> = common::down(g, &ob);
    let mut want = vec![0f32; nh * hd];
    for h in 0..nh {
        let mut p: Vec<f32> = (0..steps).map(|j| q[h * hd..(h + 1) * hd].iter().zip(&hk[j * hd..(j + 1) * hd]).map(|(a, b)| a * b).sum::<f32>() / (hd as f32).sqrt()).collect();
        let mx = p.iter().cloned().fold(f32::MIN, f32::max);
        let mut z = 0f32;
        for x in p.iter_mut() { *x = (*x - mx).exp(); z += *x; }
        for (j, x) in p.iter().enumerate() { let w = x / z; for d in 0..hd { want[h * hd + d] += w * hv[j * hd + d]; } }
    }
    assert!(rel(&got, &want) < 1e-5, "nemo_attn rel err {:e}", rel(&got, &want));
    }
}

/// Attention of a chunk of queries (`nemo_attn_chunk`): plain causal attention over all preceding keys, f16-rounded K/V.
#[test]
fn nemo_attn_chunk_matches_host() {
    for (bk, gpu) in common::backends_except(&["cuda"]) { // CUDA has no NemoChonk kernels yet
    eprintln!("backend {bk}");
    let g: &dyn Backend = &*gpu;
    let (nh, hd) = (16usize, 256usize);
    let mut s = 31;
    for (p0, nt) in [(19usize, 37usize), (0, 5)] {
        let n = p0 + nt;
        let q = rand(nt * nh * hd, &mut s, 1.0);
        let kc: Vec<f32> = rand(n * hd, &mut s, 3.0).into_iter().map(r16).collect();
        let vc: Vec<f32> = rand(n * hd, &mut s, 3.0).into_iter().map(r16).collect();
        let (qb, kb, vb) = (common::up(g, &q), common::up(g, &kc), common::up(g, &vc));
        let ob = g.zeros::<f32>(nt * nh * hd).unwrap();
        g.nemo_attn_chunk(qb.addr(), kb.addr(), vb.addr(), ob.addr(), p0, nt, nh, hd, 1.0 / (hd as f32).sqrt()).unwrap();
        let got: Vec<f32> = common::down(g, &ob);
        let mut want = vec![0f32; nt * nh * hd];
        for t in 0..nt {
            let nk = p0 + t + 1;
            for h in 0..nh {
                let qh = &q[(t * nh + h) * hd..(t * nh + h + 1) * hd];
                let mut p: Vec<f32> = (0..nk).map(|j| qh.iter().zip(&kc[j * hd..(j + 1) * hd]).map(|(a, b)| a * b).sum::<f32>() / (hd as f32).sqrt()).collect();
                let mx = p.iter().cloned().fold(f32::MIN, f32::max);
                let mut z = 0f32;
                for x in p.iter_mut() { *x = (*x - mx).exp(); z += *x; }
                for (j, x) in p.iter().enumerate() {
                    let w = x / z;
                    for d in 0..hd { want[(t * nh + h) * hd + d] += w * vc[j * hd + d]; }
                }
            }
        }
        let e = rel(&got, &want);
        eprintln!("nemo_attn_chunk p0={p0} nt={nt}: rel err {e:e}");
        assert!(e < 1e-4, "nemo_attn_chunk p0={p0} nt={nt} rel err {e:e}");
    }
    }
}

/// A chunk of the recurrent layer (`nemo_conv_chunk`, `nemo_conv_state`, `nemo_gdp_scan`) against the host's per-token code of
/// `NemoModel::gdp`, over two chunks so that the conv state and the delta-net state carry over.
#[test]
fn nemo_gdp_chunk_matches_host() {
    for (name, gpu) in common::backends() {
        eprintln!("testing {name} recurrent scan");
        check_gdp(&*gpu);
    }
}

fn check_gdp(g: &dyn Backend) {
    let (h, dk, dv, r, eps) = (4usize, 128usize, 64usize, 3usize, 1e-5f32);
    let ch = h * (dk + r * (dk + dv));
    let mut s = 21;
    let (w, a, dtb, norm) = (rand(ch * 4, &mut s, 0.7), rand(h, &mut s, 1.0).iter().map(|x| -x.abs() - 0.1).collect::<Vec<_>>(), rand(h, &mut s, 0.5), rand(h * dv, &mut s, 1.0));
    let (wb, ab, dtbb, nb) = (common::up(g, &w), common::up(g, &a), common::up(g, &dtb), common::up(g, &norm));
    let (cb, sb) = (g.zeros::<f32>(3 * ch).unwrap(), g.zeros::<f32>(h * dv * dk).unwrap());
    let (mut hc, mut hs) = (vec![0f32; 3 * ch], vec![0f32; h * dv * dk]);
    let silu = |x: f32| x / (1.0 + (-x).exp());
    let sigm = |x: f32| 1.0 / (1.0 + (-x).exp());
    for nt in [37usize, 5, 1, 2] {
        let (qkv, al, be, gt) = (rand(nt * ch, &mut s, 2.0), rand(nt * h, &mut s, 1.0), rand(nt * r * h, &mut s, 2.0), rand(nt * h * dv, &mut s, 2.0));
        let (qb, alb, beb, gtb) = (common::up(g, &qkv), common::up(g, &al), common::up(g, &be), common::up(g, &gt));
        let (mb, ob) = (g.zeros::<f32>(nt * ch).unwrap(), g.zeros::<f32>(nt * h * dv).unwrap());
        if nt == 1 {
            g.conv_silu(qb.addr(), cb.addr(), wb.addr(), mb.addr(), ch, 4, 0, 1e-6).unwrap();
            g.nemo_gdp(mb.addr(), alb.addr(), beb.addr(), gtb.addr(), dtbb.addr(), ab.addr(), nb.addr(), sb.addr(), ob.addr(), h, dk, dv, r, 1.0 / (dk as f32).sqrt(), eps, None).unwrap();
        } else {
            g.nemo_conv_chunk(qb.addr(), cb.addr(), wb.addr(), mb.addr(), ch, nt, h * (1 + r)).unwrap();
            g.nemo_conv_state(qb.addr(), cb.addr(), ch, nt).unwrap();
            g.nemo_gdp_scan(mb.addr(), alb.addr(), beb.addr(), gtb.addr(), dtbb.addr(), ab.addr(), nb.addr(), sb.addr(), ob.addr(), h, dk, dv, r, nt, ch, 1.0 / (dk as f32).sqrt(), eps, None).unwrap();
        }
        // Host: conv, l2 norm of q and the k updates, then the core per token.
        let inp: Vec<f32> = hc.iter().chain(&qkv).copied().collect();
        let mut mixed = vec![0f32; nt * ch];
        for t in 0..nt { for c in 0..ch {
            mixed[t * ch + c] = silu((0..4).map(|j| w[c * 4 + j] * inp[(t + j) * ch + c]).sum());
        } }
        hc = inp[nt * ch..].to_vec();
        for t in 0..nt { for v in 0..=r { for hd in 0..h {
            let at = t * ch + v * h * dk + hd * dk;
            let inv = 1.0 / (mixed[at..at + dk].iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
            for x in &mut mixed[at..at + dk] { *x *= inv; }
        } } }
        let mut want = vec![0f32; nt * h * dv];
        for t in 0..nt { for hd in 0..h {
            let e = { let x = al[t * h + hd] + dtb[hd]; (if x > 20.0 { x } else { x.exp().ln_1p() } * a[hd]).exp() };
            let q = &mixed[t * ch + hd * dk..][..dk];
            let mut res = vec![0f32; dv];
            for j in 0..dv {
                let row = &mut hs[(hd * dv + j) * dk..][..dk];
                for x in row.iter_mut() { *x *= e; }
                for step in 0..r {
                    let k = &mixed[t * ch + h * dk + step * h * dk + hd * dk..][..dk];
                    let vv = mixed[t * ch + h * dk * (1 + r) + step * h * dv + hd * dv + j];
                    let delta = (vv - row.iter().zip(k).map(|(x, y)| x * y).sum::<f32>()) * sigm(be[(t * r + step) * h + hd]);
                    for (x, kk) in row.iter_mut().zip(k) { *x += delta * kk; }
                }
                res[j] = row.iter().zip(q).map(|(x, y)| x * y).sum::<f32>() / (dk as f32).sqrt() * silu(gt[(t * h + hd) * dv + j]);
            }
            let ms = res.iter().map(|x| x * x).sum::<f32>() / dv as f32;
            for j in 0..dv { want[(t * h + hd) * dv + j] = res[j] / (ms + eps).sqrt() * norm[hd * dv + j]; }
        } }
        let (got, gs, gc): (Vec<f32>, Vec<f32>, Vec<f32>) = (common::down(g, &ob), common::down(g, &sb), common::down(g, &cb));
        assert!(rel(&got, &want) < 1e-4, "chunk of {nt}: output rel err {:e}", rel(&got, &want));
        assert!(rel(&gs, &hs) < 1e-4, "chunk of {nt}: state rel err {:e}", rel(&gs, &hs));
        assert!(rel(&gc, &hc) < 1e-6, "chunk of {nt}: conv state rel err {:e}", rel(&gc, &hc));
    }
}

#[test]
fn nemo_relu_sqr_matches_host_with_partial_block() {
    let mut seed = 63;
    let input = rand(1031, &mut seed, 80.0);
    for (name, gpu) in common::backends() {
        for lim in [0.0f32, 16.0] {
            let buf = common::up(&*gpu, &input);
            gpu.relu_sqr(buf.addr(), input.len(), lim).unwrap();
            let got = gpu.get::<f32>(&buf, 0, input.len()).unwrap();
            for (&x, y) in input.iter().zip(got) {
                let v = if lim > 0.0 { lim * (x / lim).tanh() } else { x };
                let expected = v.max(0.0).powi(2);
                assert!((y - expected).abs() <= 2e-6 * expected.max(1.0), "{name} {x} {y} {expected}");
            }
        }
    }
}

/// Check a chunk straddling the cutoff, a non-aligned prefix and single-token
/// decode. Integer-valued projections give exact rankings including ties.
#[test]
fn nemo_sparse_keys_and_attention_match_host() {
    for (name, gpu) in common::backends_except(&["hip"]) {
        eprintln!("checking sparse attention on {name}");
        let g = &*gpu;
        for (n, nt) in [(2051usize, 6usize), (4099, 3), (8193, 1)] {
            let (nh, hd, top) = (2, 256, 2048);
            let mut keys = vec![0f32; n * 128];
            let mut queries = vec![0f32; nt * 4 * 128];
            let mut weights = vec![0f32; nt * 4];
            for j in 0..n {
                for h in 0..4 { keys[j * 128 + h * 33] = ((j * (17 + h) % 79) as f32) - 25.0; }
            }
            for t in 0..nt {
                for h in 0..4 {
                    queries[(t * 4 + h) * 128 + h * 33] = (1 + t + h) as f32;
                    weights[t * 4 + h] = if nt > 1 && t + 1 == nt { 0.0 } else { [1., -2., 3., -4.][h] };
                }
            }
            let (qb, wb, kb) = (common::up(g, &queries), common::up(g, &weights), common::up(g, &keys));
            let (scratch, ids) = (g.zeros::<u32>(nt*n).unwrap(), g.zeros::<u32>(nt*top).unwrap());
            g.nemo_select(qb.addr(), wb.addr(), kb.addr(), scratch.addr(), ids.addr(), nt, n, 0.5).unwrap();
            let selected: Vec<u32> = common::down(g, &ids);
            let mut seed = 43;
            let (q, k, v) = (rand(nt*nh*hd, &mut seed, 1.5), rand(n*hd, &mut seed, 1.5), rand(n*hd, &mut seed, 1.0));
            let (qdev, kdev, vdev) = (common::up(g, &q), common::up(g, &k), common::up(g, &v));
            let out = g.zeros::<f32>(q.len()).unwrap();
            let mut want = vec![0.0; q.len()];
            for t in 0..nt {
                let valid = n - nt + t + 1;
                let mut ranked: Vec<_> = (0..valid).map(|j| {
                    let s: f32 = (0..4).map(|h| {
                        let i = t * 4 + h;
                        (queries[i * 128 + h * 33] * keys[j * 128 + h * 33]).max(0.0) * weights[i] * 0.5
                    }).sum();
                    (s, j as u32)
                }).collect();
                ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                let mut positions: Vec<_> = ranked.iter().take(top).map(|p| p.1).collect();
                positions.sort_unstable();
                let got = &selected[t*top..t*top+positions.len()];
                assert!(got == positions, "{name} n={n} t={t} first mismatch {:?}", got.iter().zip(&positions).position(|(a,b)| a != b));
                for h in 0..nh {
                    let at = (t*nh+h)*hd;
                    let scores: Vec<_> = positions.iter().map(|&j| {
                        q[at..at+hd].iter().zip(&k[j as usize*hd..]).map(|(x,y)| x*y).sum::<f32>() / 16.0
                    }).collect();
                    let max = scores.iter().copied().fold(f32::MIN, f32::max);
                    let z: f32 = scores.iter().map(|s| (s-max).exp()).sum();
                    for (&j, score) in positions.iter().zip(scores) {
                        let prob = (score-max).exp()/z;
                        for d in 0..hd { want[at+d] += prob*v[j as usize*hd+d]; }
                    }
                }
            }
            g.nemo_attend(qdev.addr(), kdev.addr(), vdev.addr(), ids.addr(), out.addr(), n-nt, nt, nh, 1.0/16.0).unwrap();
            let got: Vec<f32> = common::down(g, &out);
            let err = rel(&got, &want);
            eprintln!("{name} n={n} nt={nt} relative error {err:e}");
            assert!(err < 1e-4);
        }
    }
}

/// `nemo_gdp` (one token) with a value width under the 64 invocations of a head: the extra invocations must not touch
/// the next head's rows, the RMS norm or the memory after `o` and the state.
#[test]
fn nemo_gdp_narrow_value_width_matches_host() {
    for (bk, gpu) in common::backends_except(&["cuda"]) { // CUDA has no NemoChonk kernels yet
    eprintln!("backend {bk}");
    let g: &dyn Backend = &*gpu;
    let (h, dk, dv, r, eps) = (3usize, 128usize, 32usize, 3usize, 1e-5f32);
    let mut s = 33;
    let mixed = rand(h * (dk + r * (dk + dv)), &mut s, 2.0);
    let (al, be, gt) = (rand(h, &mut s, 1.0), rand(r * h, &mut s, 2.0), rand(h * dv, &mut s, 2.0));
    let (a, dtb, norm) = (rand(h, &mut s, 1.0).iter().map(|x| -x.abs() - 0.1).collect::<Vec<_>>(), rand(h, &mut s, 0.5), rand(h * dv, &mut s, 1.0));
    let st0 = rand(h * dv * dk, &mut s, 0.5);
    let pad = 64usize; // sentinel floats after the state and the output
    let mut st_in = st0.clone(); st_in.extend(vec![7.0f32; pad]);
    let o_in = vec![7.0f32; h * dv + pad];
    let (mb, alb, beb, gtb, ab, dtbb, nb) = (common::up(g, &mixed), common::up(g, &al), common::up(g, &be), common::up(g, &gt), common::up(g, &a), common::up(g, &dtb), common::up(g, &norm));
    let (sb, ob) = (common::up(g, &st_in), common::up(g, &o_in));
    g.nemo_gdp(mb.addr(), alb.addr(), beb.addr(), gtb.addr(), dtbb.addr(), ab.addr(), nb.addr(), sb.addr(), ob.addr(), h, dk, dv, r, 1.0 / (dk as f32).sqrt(), eps, None).unwrap();
    let silu = |x: f32| x / (1.0 + (-x).exp());
    let sigm = |x: f32| 1.0 / (1.0 + (-x).exp());
    let (mut hs, mut want) = (st0.clone(), vec![0f32; h * dv]);
    for hd in 0..h {
        let l2 = |at: usize| { let v = &mixed[at..at + dk]; let inv = 1.0 / (v.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt(); v.iter().map(|x| x * inv).collect::<Vec<f32>>() };
        let q = l2(hd * dk);
        let ks: Vec<Vec<f32>> = (0..r).map(|step| l2(h * dk + step * h * dk + hd * dk)).collect();
        let e = { let x = al[hd] + dtb[hd]; (if x > 20.0 { x } else { x.exp().ln_1p() } * a[hd]).exp() };
        let mut res = vec![0f32; dv];
        for j in 0..dv {
            let row = &mut hs[(hd * dv + j) * dk..][..dk];
            for x in row.iter_mut() { *x *= e; }
            for step in 0..r {
                let vv = mixed[h * dk * (1 + r) + step * h * dv + hd * dv + j];
                let delta = (vv - row.iter().zip(&ks[step]).map(|(x, y)| x * y).sum::<f32>()) * sigm(be[step * h + hd]);
                for (x, kk) in row.iter_mut().zip(&ks[step]) { *x += delta * kk; }
            }
            res[j] = row.iter().zip(&q).map(|(x, y)| x * y).sum::<f32>() / (dk as f32).sqrt() * silu(gt[hd * dv + j]);
        }
        let ms = res.iter().map(|x| x * x).sum::<f32>() / dv as f32;
        for j in 0..dv { want[hd * dv + j] = res[j] / (ms + eps).sqrt() * norm[hd * dv + j]; }
    }
    let (got_o, got_s): (Vec<f32>, Vec<f32>) = (common::down(g, &ob), common::down(g, &sb));
    assert!(rel(&got_o[..h * dv], &want) < 1e-4, "{bk}: output rel err {:e}", rel(&got_o[..h * dv], &want));
    assert!(rel(&got_s[..h * dv * dk], &hs) < 1e-4, "{bk}: state rel err {:e}", rel(&got_s[..h * dv * dk], &hs));
    assert!(got_o[h * dv..].iter().all(|&x| x == 7.0), "{bk}: wrote past the output");
    assert!(got_s[h * dv * dk..].iter().all(|&x| x == 7.0), "{bk}: wrote past the state");
    }
}

fn make_quant_bytes(ty: rusting_strata::quant::GgmlType, rows: usize, cols: usize, seed: &mut u64) -> Vec<u8> {
    use rusting_strata::quant::GgmlType;
    let total = ty.row_bytes(cols as u64) * rows;
    let mut out = vec![0u8; total];
    for b in &mut out {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *b = (*seed >> 33) as u8;
    }
    match ty {
        GgmlType::F32 => {
            for (i, c) in out.chunks_exact_mut(4).enumerate() {
                let v = (((i * 37 + 11) % 97) as f32 - 48.0) * 0.015;
                c.copy_from_slice(&v.to_le_bytes());
            }
        }
        GgmlType::BF16 => {
            for (i, c) in out.chunks_exact_mut(2).enumerate() {
                let v = half::bf16::from_f32((((i * 29 + 7) % 83) as f32 - 41.0) * 0.02);
                c.copy_from_slice(&v.to_le_bytes());
            }
        }
        GgmlType::MXFP4 => {
            for blk in out.chunks_exact_mut(17) {
                // Exercise normal and low E8M0 exponents (including 0/1 subnormal scales when small).
                blk[0] = 120 + (blk[1] & 7);
            }
        }
        GgmlType::Q6K | GgmlType::Q5K | GgmlType::Q8_0 | GgmlType::IQ3S | GgmlType::IQ3XXS => {
            let off = if ty == GgmlType::Q6K { 208 } else { 0 };
            for blk in out.chunks_exact_mut(ty.block_bytes()) {
                let d = f16::from_f32(0.01 + (blk[(off + 2) % ty.block_bytes()] as f32) * 0.0004);
                blk[off..off + 2].copy_from_slice(&d.to_le_bytes());
                if ty == GgmlType::Q5K {
                    let dm = f16::from_f32(0.005 + (blk[4] as f32) * 0.0002);
                    blk[2..4].copy_from_slice(&dm.to_le_bytes());
                }
            }
        }
        _ => {}
    }
    out
}

fn mat_ref_dot(ty: rusting_strata::quant::GgmlType, w: &[u8], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    let rb = ty.row_bytes(cols as u64);
    let mut row = vec![0f32; cols];
    let mut out = vec![0f32; rows];
    for r in 0..rows {
        rusting_strata::quant::dequant_row(ty, &w[r * rb..(r + 1) * rb], &mut row);
        out[r] = row.iter().zip(x).map(|(a, b)| a * b).sum();
    }
    out
}

fn relu_sqr_host(v: f32, lim: f32) -> f32 {
    let v = if lim > 0.0 { lim * (v / lim).tanh() } else { v };
    v.max(0.0).powi(2)
}

#[test]
fn nemo_read_write_add_and_combine_norm_match_host() {
    for (bk, gpu) in common::backends_except(&["cuda"]) {
        eprintln!("backend {bk}");
        let g: &dyn Backend = &*gpu;
        let mut s = 101;
        // Exercise both nemo_read's shared-memory fast path (n <= 3072) and fallback path (n > 3072).
        for n in [3072usize, 4096] {
            let x = rand(3 * n, &mut s, 2.0);
            let (w, norm) = (rand(3, &mut s, 1.0), rand(n, &mut s, 1.5));
            let (xb, wb, nb, ob) = (common::up(g, &x), common::up(g, &w), common::up(g, &norm), g.zeros::<f32>(n).unwrap());
            g.nemo_read(xb.addr(), wb.addr(), nb.addr(), ob.addr(), n, 1e-5).unwrap();
            let got: Vec<f32> = common::down(g, &ob);
            let sum: Vec<f32> = (0..n).map(|e| (0..3).map(|i| w[i] * x[i * n + e]).sum()).collect();
            let inv = 1.0 / (sum.iter().map(|v| v * v).sum::<f32>() / n as f32 + 1e-5).sqrt();
            let want: Vec<f32> = sum.iter().zip(&norm).map(|(v, nw)| v * inv * nw).collect();
            assert!(rel(&got, &want) < 1e-5, "{bk} nemo_read n={n} rel err {:e}", rel(&got, &want));
        }
        // nemo_write_add with u2 == 0 and u2 != 0
        let n = 3072usize;
        for use_u2 in [false, true] {
            let x = rand(3 * n, &mut s, 2.0);
            let (mix, wr, u, u2) = (rand(9, &mut s, 1.0), rand(3, &mut s, 1.0), rand(n, &mut s, 1.0), rand(n, &mut s, 1.0));
            let (xb, mb, wrb, ub, u2b) = (common::up(g, &x), common::up(g, &mix), common::up(g, &wr), common::up(g, &u), common::up(g, &u2));
            g.nemo_write_add(xb.addr(), mb.addr(), wrb.addr(), ub.addr(), if use_u2 { u2b.addr() } else { 0 }, n).unwrap();
            let got: Vec<f32> = common::down(g, &xb);
            let mut want = vec![0f32; 3 * n];
            for o in 0..3 {
                for e in 0..n {
                    let uv = u[e] + if use_u2 { u2[e] } else { 0.0 };
                    want[o * n + e] = (0..3).map(|i| mix[o * 3 + i] * x[i * n + e]).sum::<f32>() + wr[o] * uv;
                }
            }
            assert!(rel(&got, &want) < 1e-6, "{bk} nemo_write_add u2={use_u2} rel err {:e}", rel(&got, &want));
        }
        // nemo_moe_combine_norm with nl = 768 and 1024, including zero weights
        for (nl, nt) in [(768usize, 1usize), (1024, 1), (768, 4), (1024, 3)] {
            let k = 10usize;
            let down = rand(nt * k * nl, &mut s, 2.0);
            let mut wts = rand(nt * k, &mut s, 1.0);
            wts[2] = 0.0;
            wts[7] = 0.0;
            let rnorm = rand(nl, &mut s, 1.2);
            let (db, wb, rb, yb) = (common::up(g, &down), common::up(g, &wts), common::up(g, &rnorm), g.zeros::<f32>(nt * nl).unwrap());
            g.nemo_moe_combine_norm_batch(db.addr(), wb.addr(), rb.addr(), yb.addr(), nl, k, 1e-5, nt).unwrap();
            let got: Vec<f32> = common::down(g, &yb);
            if nt > 1 && bk == "vulkan" {
                let inv = common::up(g, &(0..(nt * k) as u32).collect::<Vec<_>>());
                let tmp = g.zeros::<f32>(nt * nl).unwrap();
                g.moe_combine_seq(tmp.addr(), db.addr(), wb.addr(), inv.addr(), k, 0, 0, nl, nt).unwrap();
                g.rms_norm(tmp.addr(), nl, rb.addr(), yb.addr(), nl, nl, nt, 1e-5).unwrap();
                let split = common::down::<f32>(g, &yb);
                let diffs = got.iter().zip(&split).filter(|(x,y)| x.to_bits() != y.to_bits()).count();
                assert_eq!(diffs, 0, "combine/norm nl={nl} nt={nt}");
            }
            let mut want = Vec::new();
            for (weights, slots) in wts.chunks_exact(k).zip(down.chunks_exact(k * nl)) {
                let comb: Vec<f32> = (0..nl).map(|i| (0..k).map(|j| weights[j] * slots[j * nl + i]).sum()).collect();
                let inv = 1.0 / (comb.iter().map(|v| v * v).sum::<f32>() / nl as f32 + 1e-5).sqrt();
                want.extend(comb.iter().zip(&rnorm).map(|(v, nw)| v * inv * nw));
            }
            assert!(rel(&got, &want) < 1e-5, "{bk} nemo_moe_combine_norm nl={nl} rel err {:e}", rel(&got, &want));
        }
    }
}

#[test]
fn fast_gemv_and_moe_gemv_match_host() {
    use rusting_strata::backend::GpuTensor;
    use rusting_strata::quant::GgmlType;
    for (bk, gpu) in common::backends_except(&["cuda", "hip"]) {
        eprintln!("backend {bk}");
        let g: &dyn Backend = &*gpu;
        let mut s = 2026;
        // gemv and gemv_relu across fast types, including tail nrows < FAST_ROWS (e.g. 5, 19)
        for &(ty, rows, cols) in &[
            (GgmlType::Q6K, 5usize, 256usize),
            (GgmlType::Q6K, 19, 512),
            (GgmlType::Q5K, 6, 256),
            (GgmlType::Q5K, 17, 512),
            (GgmlType::Q5K, 64, 512),
            (GgmlType::Q8_0, 7, 256),
            (GgmlType::Q8_0, 18, 512),
            (GgmlType::BF16, 13, 128),
            (GgmlType::BF16, 13, 256),
            (GgmlType::F32, 11, 128),
            (GgmlType::F32, 11, 256),
        ] {
            let w = make_quant_bytes(ty, rows, cols, &mut s);
            let x = rand(cols, &mut s, 1.5);
            let wb = g.alloc(w.len()).unwrap();
            g.htod(&w, &wb, 0).unwrap();
            let mut wt = GpuTensor::new(ty, rows, cols, wb);
            wt.scale = 0.75;
            let xb = common::up(g, &x);
            let yb = g.zeros::<f32>(rows).unwrap();
            let base = mat_ref_dot(ty, &w, rows, cols, &x);
            g.gemv(&wt, xb.addr(), yb.addr()).unwrap();
            let got: Vec<f32> = common::down(g, &yb);
            let want: Vec<f32> = base.iter().map(|v| v * wt.scale).collect();
            let tol = if ty == GgmlType::F32 { 1e-5 } else { 2e-2 };
            assert!(rel(&got, &want) < tol, "{bk} gemv {ty:?} {rows}x{cols} rel err {:e}", rel(&got, &want));
            // gemv_relu with lim = 16.0
            let lim = 16.0f32;
            g.gemv_relu(&wt, xb.addr(), yb.addr(), lim).unwrap();
            let got_r: Vec<f32> = common::down(g, &yb);
            let want_r: Vec<f32> = want.iter().map(|&v| relu_sqr_host(v, lim)).collect();
            assert!(rel(&got_r, &want_r) < tol.max(1e-4), "{bk} gemv_relu {ty:?} {rows}x{cols} rel err {:e}", rel(&got_r, &want_r));
        }
        // Unaligned weight pointer check (must safely fall back without crashing or corrupting).
        {
            let (ty, rows, cols) = (GgmlType::F32, 4usize, 128usize);
            let w = make_quant_bytes(ty, rows, cols, &mut s);
            let mut padded = vec![0xAAu8; 4 + w.len()];
            padded[4..].copy_from_slice(&w);
            let wb = g.alloc(padded.len()).unwrap();
            g.htod(&padded, &wb, 0).unwrap();
            let mut wt = GpuTensor::new(ty, rows, cols, wb.clone());
            wt.ptr = wb.addr() + 4;
            let x = rand(cols, &mut s, 1.0);
            let xb = common::up(g, &x);
            let yb = g.zeros::<f32>(rows).unwrap();
            g.gemv(&wt, xb.addr(), yb.addr()).unwrap();
            let got: Vec<f32> = common::down(g, &yb);
            let want = mat_ref_dot(ty, &w, rows, cols, &x);
            assert!(rel(&got, &want) < 1e-5, "{bk} unaligned F32 gemv rel err {:e}", rel(&got, &want));
        }
        // moe_gemv_unique and moe_gemv_unique_relu across MXFP4, IQ3_S, IQ3_XXS with negative slot
        for &(ty, rows, cols, k, xg) in &[
            (GgmlType::MXFP4, 7usize, 256usize, 4usize, 4usize),
            (GgmlType::MXFP4, 9, 512, 4, 1),
            (GgmlType::MXFP4, 7, 2048, 4, 1),
            (GgmlType::IQ3S, 5, 256, 4, 1),
            (GgmlType::IQ3XXS, 6, 256, 4, 2),
        ] {
            let n_exp = 6usize;
            let ebytes = ty.row_bytes(cols as u64) * rows;
            let w = make_quant_bytes(ty, n_exp * rows, cols, &mut s);
            let wb = g.alloc(w.len()).unwrap();
            g.htod(&w, &wb, 0).unwrap();
            let ids = vec![3i32, -1, 0, 5];
            let idsb = common::up(g, &ids);
            let ntok = k / xg;
            let x = rand(ntok * cols, &mut s, 1.5);
            let xb = common::up(g, &x);
            let yb = g.zeros::<f32>(k * rows).unwrap();
            g.moe_gemv_unique_relu(ty, rows, cols, wb.addr(), ebytes, idsb.addr(), k, xb.addr(), cols, xg, yb.addr(), 16.0).unwrap();
            let got: Vec<f32> = common::down(g, &yb);
            for slot in 0..k {
                if ids[slot] < 0 { continue; }
                let e = ids[slot] as usize;
                let t = slot / xg;
                let want: Vec<f32> = mat_ref_dot(ty, &w[e * ebytes..(e + 1) * ebytes], rows, cols, &x[t * cols..(t + 1) * cols])
                    .into_iter().map(|v| relu_sqr_host(v, 16.0)).collect();
                let err = rel(&got[slot * rows..(slot + 1) * rows], &want);
                assert!(err < 2e-2, "{bk} moe_gemv_unique_relu {ty:?} slot={slot} rel err {err:e}");
            }
        }
        // Regression test for batch() + xq_buf() clobbering (the STRATA_VK_NOFAST_GEMV=1 bug):
        // two different input vectors quantized into the shared xq_buf() inside one batch must stay correct.
        if let Some(xq) = g.xq_buf() {
            let (rows, cols) = (16usize, 256usize);
            let w0 = make_quant_bytes(GgmlType::Q8_0, rows, cols, &mut s);
            let w1 = make_quant_bytes(GgmlType::Q6K, rows, cols, &mut s);
            let (b0, b1) = (g.alloc(w0.len()).unwrap(), g.alloc(w1.len()).unwrap());
            g.htod(&w0, &b0, 0).unwrap();
            g.htod(&w1, &b1, 0).unwrap();
            let (t0, t1) = (GpuTensor::new(GgmlType::Q8_0, rows, cols, b0), GpuTensor::new(GgmlType::Q6K, rows, cols, b1));
            let (x0, x1) = (rand(cols, &mut s, 1.5), rand(cols, &mut s, 1.5));
            let (x0b, x1b) = (common::up(g, &x0), common::up(g, &x1));
            let (y0b, y1b) = (g.zeros::<f32>(rows).unwrap(), g.zeros::<f32>(rows).unwrap());
            g.quantize_xq(x0b.addr(), 0, cols, 1, xq).unwrap();
            g.batch(&mut || {
                g.gemv_xq(&t0, x0b.addr(), xq, y0b.addr())?;
                g.gemv(&t1, x1b.addr(), y1b.addr())?;
                Ok(())
            }).unwrap();
            let (g0, g1): (Vec<f32>, Vec<f32>) = (common::down(g, &y0b), common::down(g, &y1b));
            let (e0, e1) = (mat_ref_dot(GgmlType::Q8_0, &w0, rows, cols, &x0), mat_ref_dot(GgmlType::Q6K, &w1, rows, cols, &x1));
            assert!(rel(&g0, &e0) < 2e-2, "{bk} batch xq race y0 rel err {:e}", rel(&g0, &e0));
            assert!(rel(&g1, &e1) < 2e-2, "{bk} batch xq race y1 rel err {:e}", rel(&g1, &e1));
        }
    }
}

#[test]
fn fast_gemm_tiny_and_moe_u4_and_a8_match_host() {
    use rusting_strata::backend::{GpuTensor, TILES1, TILES2, TILES4, TILES8, TILES16, TILES32, TILES64};
    use rusting_strata::quant::GgmlType;
    for (bk, gpu) in common::backends_except(&["cuda", "hip"]) {
        eprintln!("backend {bk}");
        let g: &dyn Backend = &*gpu;
        let mut s = 777;
        // gemm_f_tiny_bf16 (rows <= 128, nd <= 512) and gemm_f_a8_bf16 (rows > 128)
        for &(rows, cols, nd, act) in &[
            (24usize, 128usize, 1usize, 0i32),
            (72, 128, 19, 0),
            (128, 256, 37, 2),
            (140, 128, 33, 0),
        ] {
            let w = make_quant_bytes(GgmlType::BF16, rows, cols, &mut s);
            let x = rand(nd * cols, &mut s, 1.0);
            let y0 = rand(nd * rows, &mut s, 0.5);
            let wb = g.alloc(w.len()).unwrap();
            g.htod(&w, &wb, 0).unwrap();
            let mut wt = GpuTensor::new(GgmlType::BF16, rows, cols, wb);
            wt.scale = 0.5;
            let (xb, yb) = (common::up(g, &x), common::up(g, &y0));
            g.gemm_dense(&wt, nd, xb.addr(), cols, yb.addr(), rows, act).unwrap();
            let got: Vec<f32> = common::down(g, &yb);
            let mut want = vec![0f32; nd * rows];
            for t in 0..nd {
                let d = mat_ref_dot(GgmlType::BF16, &w, rows, cols, &x[t * cols..(t + 1) * cols]);
                for r in 0..rows {
                    let v = d[r] * wt.scale;
                    want[t * rows + r] = if act == 2 { y0[t * rows + r] + v } else { v };
                }
            }
            let tol = if rows <= 128 && std::env::var_os("STRATA_VK_COOP_A8").is_some() { 1e-4 } else { 5e-3 };
            assert!(rel(&got, &want) < tol, "{bk} bf16 gemm {rows}x{cols} nd={nd} act={act} rel err {:e}", rel(&got, &want));
        }
        // gemm_f_a8_{q6k,q8} dense + bn64 (underfilled g128) + a8s8_f32 (g128 <= 8, nd <= 128)
        for &(ty, rows, cols, nd) in &[
            (GgmlType::Q6K, 130usize, 256usize, 65usize),
            (GgmlType::Q8_0, 130, 256, 65),
            (GgmlType::Q6K, 3072, 256, 128),
            (GgmlType::Q6K, 4096, 256, 128),  // xm128_q6k (g128=64)
            (GgmlType::Q6K, 4608, 256, 128),  // bn64_q6k (g128=72)
            (GgmlType::Q6K, 1024, 256, 512),  // xm128_q6k (nd=512, g128=64)
            (GgmlType::Q8_0, 768, 256, 128),
            (GgmlType::Q8_0, 1024, 1536, 512), // xm128_q8 (nd=512, cols>=1536, g128=64)
            (GgmlType::F32, 512, 256, 128),
            (GgmlType::F32, 1024, 256, 128),
        ] {
            let w = make_quant_bytes(ty, rows, cols, &mut s);
            let x = rand(nd * cols, &mut s, 1.0);
            let wb = g.alloc(w.len()).unwrap();
            g.htod(&w, &wb, 0).unwrap();
            let wt = GpuTensor::new(ty, rows, cols, wb);
            let (xb, yb) = (common::up(g, &x), g.zeros::<f32>(nd * rows).unwrap());
            g.gemm_dense(&wt, nd, xb.addr(), cols, yb.addr(), rows, 0).unwrap();
            let got: Vec<f32> = common::down(g, &yb);
            let mut want = vec![0f32; nd * rows];
            for t in 0..nd {
                want[t * rows..(t + 1) * rows].copy_from_slice(&mat_ref_dot(ty, &w, rows, cols, &x[t * cols..(t + 1) * cols]));
            }
            assert!(rel(&got, &want) < 2e-2, "{bk} gemm_f_a8 {ty:?} {rows}x{cols} nd={nd} rel err {:e}", rel(&got, &want));
        }
        // gemv_f_q8_big (rows >= 3072 && cols >= 3072)
        {
            let (rows, cols) = (3072usize, 3072usize);
            let w = make_quant_bytes(GgmlType::Q8_0, rows, cols, &mut s);
            let x = rand(cols, &mut s, 1.0);
            let wb = g.alloc(w.len()).unwrap();
            g.htod(&w, &wb, 0).unwrap();
            let wt = GpuTensor::new(GgmlType::Q8_0, rows, cols, wb);
            let (xb, yb) = (common::up(g, &x), g.zeros::<f32>(rows).unwrap());
            g.gemv(&wt, xb.addr(), yb.addr()).unwrap();
            let got: Vec<f32> = common::down(g, &yb);
            let want = mat_ref_dot(GgmlType::Q8_0, &w, rows, cols, &x);
            assert!(rel(&got, &want) < 2e-2, "{bk} gemv_f_q8_big rel err {:e}", rel(&got, &want));
        }
        // Narrow MoE tile-list GEMMs: TILES1/TILES2 (MXFP4 u=1, u=2), TILES4 (u4 for IQ3_S/IQ3_XXS, fallback a8s8 for MXFP4), TILES8, TILES16, TILES32, TILES64
        for &(ty, flag, cnt, cols) in &[
            (GgmlType::MXFP4, TILES1, 1usize, 256usize),
            (GgmlType::MXFP4, TILES1, 1, 2048),
            (GgmlType::MXFP4, TILES2, 2, 256),
            (GgmlType::MXFP4, TILES2, 1, 2048),
            (GgmlType::IQ3S, TILES4, 3, 256),
            (GgmlType::IQ3XXS, TILES4, 4, 256),
            (GgmlType::MXFP4, TILES4, 3, 256),
            (GgmlType::MXFP4, TILES8, 6, 256),
            (GgmlType::MXFP4, TILES16, 11, 256),
            (GgmlType::MXFP4, TILES32, 19, 256),
            (GgmlType::MXFP4, TILES64, 45, 256),
            (GgmlType::IQ3S, TILES8, 5, 256),
            (GgmlType::IQ3S, TILES16, 9, 256),
            (GgmlType::IQ3S, TILES64, 45, 256),
            (GgmlType::IQ3XXS, TILES8, 5, 256),
            (GgmlType::IQ3XXS, TILES64, 45, 256),
        ] {
            let (rows, n_exp, nt) = (130usize, 2usize, 64usize);
            let ebytes = ty.row_bytes(cols as u64) * rows;
            let w = make_quant_bytes(ty, n_exp * rows, cols, &mut s);
            let wb = g.alloc(w.len()).unwrap();
            g.htod(&w, &wb, 0).unwrap();
            let x = rand(nt * cols, &mut s, 1.0);
            let xb = common::up(g, &x);
            let xrow: Vec<i32> = (0..cnt).map(|i| ((i * 5 + 1) % nt) as i32).collect();
            let rb = common::up(g, &xrow);
            let tiles = [wb.addr() + ebytes as u64, (cnt as u64) << 32];
            let tb = common::up(g, &tiles);
            let yb = g.zeros::<f32>(cnt * rows).unwrap();
            g.gemm(ty, rows, cols, tb.addr(), 1, xb.addr(), cols, nt, rb.addr(), yb.addr(), rows, flag).unwrap();
            let got: Vec<f32> = common::down(g, &yb);
            let mut want = vec![0f32; cnt * rows];
            for (slot, &xr) in xrow.iter().enumerate() {
                let d = mat_ref_dot(ty, &w[ebytes..2 * ebytes], rows, cols, &x[xr as usize * cols..(xr as usize + 1) * cols]);
                want[slot * rows..(slot + 1) * rows].copy_from_slice(&d);
            }
            let err = rel(&got, &want);
            assert!(err < 2e-2, "{bk} moe tile {ty:?} flag={flag} cnt={cnt} rel err {err:e}");
        }
    }
}

#[test]
fn soa_repack_gemv_and_gemm_match_host() {
    use rusting_strata::backend::{GpuTensor, SOA_W, TILES1, TILES2, TILES4, TILES8, TILES16, TILES32, TILES64};
    use rusting_strata::quant::GgmlType;
    let _guard = common::gpu_lock();
    for (bk, gpu) in common::backends() {
        let g = &*gpu;
        if !g.supports_soa() { continue; }
        let mut s = 0x50A5_0A50_1234_5678u64;
        let repack = |ty: GgmlType, rows: usize, cols: usize, n_mats: usize, w: &[u8]| {
            let stride = ty.row_bytes(cols as u64) * rows;
            assert_eq!(w.len(), stride * n_mats);
            let src = g.alloc(w.len()).unwrap();
            let dst = g.alloc(w.len()).unwrap();
            g.htod(w, &src, 0).unwrap();
            g.repack_soa(ty, rows, cols, n_mats, stride, src.addr(), dst.addr()).unwrap();
            g.sync().unwrap();
            (dst, stride)
        };
        // Dense SoA GEMV + GEMV_RELU (Q6_K incl. cols>=4096 dn kernel, Q8_0 across big/small/tail shapes)
        for &(ty, rows, cols, lim) in &[
            (GgmlType::Q6K, 136usize, 256usize, 0.0f32),
            (GgmlType::Q6K, 256, 3072, 7.0),
            (GgmlType::Q6K, 136, 4096, 0.0), // gemv_f_q6k_dn_soa
            (GgmlType::Q8_0, 130, 256, 0.0),
            (GgmlType::Q8_0, 768, 3072, 0.0),
            (GgmlType::Q8_0, 3072, 3072, 0.0),
            (GgmlType::Q8_0, 3072, 1536, 7.0),
        ] {
            let w = make_quant_bytes(ty, rows, cols, &mut s);
            let (dst, _) = repack(ty, rows, cols, 1, &w);
            let wt = GpuTensor::new(ty, rows, cols, dst).with_soa(true);
            let x = rand(cols, &mut s, 0.8);
            let xb = common::up(g, &x);
            let yb = g.zeros::<f32>(rows).unwrap();
            if lim > 0.0 { g.gemv_relu(&wt, xb.addr(), yb.addr(), lim).unwrap(); }
            else { g.gemv(&wt, xb.addr(), yb.addr()).unwrap(); }
            let got: Vec<f32> = common::down(g, &yb);
            let mut want = mat_ref_dot(ty, &w, rows, cols, &x);
            if lim > 0.0 {
                for v in &mut want {
                    let c = (*v / lim).tanh() * lim;
                    *v = if c > 0.0 { c * c } else { 0.0 };
                }
            }
            let err = rel(&got, &want);
            assert!(err < 2e-2, "{bk} soa gemv {ty:?} {rows}x{cols} lim={lim} rel err {err:e}");
        }
        // MoE SoA GEMV_UNIQUE + GEMV_UNIQUE_RELU (MXFP4 up/dn, IQ3_S, IQ3_XXS, negative slot)
        for &(ty, rows, cols, xg, lim) in &[
            (GgmlType::MXFP4, 130usize, 768usize, 4usize, 16.0f32),
            (GgmlType::MXFP4, 66, 2048, 1, 0.0),
            (GgmlType::IQ3S, 72, 512, 1, 0.0),
            (GgmlType::IQ3XXS, 72, 512, 1, 0.0),
        ] {
            let (n_exp, k) = (4usize, 4usize);
            let w = make_quant_bytes(ty, n_exp * rows, cols, &mut s);
            let (dst, ebytes) = repack(ty, rows, cols, n_exp, &w);
            let ids = [2i32, 0, -1, 3];
            let ntok = k / xg;
            let x = rand(ntok * cols, &mut s, 0.8);
            let xb = common::up(g, &x);
            let idsb = common::up(g, &ids);
            let yb = g.zeros::<f32>(k * rows).unwrap();
            if lim > 0.0 {
                g.moe_gemv_unique_relu_soa(ty, rows, cols, dst.addr(), ebytes, idsb.addr(), k, xb.addr(), cols, xg, yb.addr(), lim, true).unwrap();
            } else {
                g.moe_gemv_unique_soa(ty, rows, cols, dst.addr(), ebytes, idsb.addr(), k, xb.addr(), cols, xg, yb.addr(), None, 0, true).unwrap();
            }
            let got: Vec<f32> = common::down(g, &yb);
            for (slot, &e) in ids.iter().enumerate() {
                if e < 0 { continue; }
                let t = slot / xg;
                let mut want = mat_ref_dot(ty, &w[e as usize * ebytes..(e as usize + 1) * ebytes], rows, cols, &x[t * cols..(t + 1) * cols]);
                if lim > 0.0 {
                    for v in &mut want {
                        let c = (*v / lim).tanh() * lim;
                        *v = if c > 0.0 { c * c } else { 0.0 };
                    }
                }
                let err = rel(&got[slot * rows..(slot + 1) * rows], &want);
                assert!(err < 2e-2, "{bk} soa moe_gemv {ty:?} {rows}x{cols} slot={slot} rel err {err:e}");
            }
        }
        // Dense SoA GEMM (a8, bn64, xm128, a8s8_q8)
        for &(ty, rows, cols, nd) in &[
            (GgmlType::Q6K, 136usize, 256usize, 65usize),
            (GgmlType::Q6K, 4096, 256, 128),  // xm128_q6k_soa
            (GgmlType::Q6K, 4608, 256, 128),  // bn64_q6k_soa
            (GgmlType::Q8_0, 128, 256, 128),  // a8s8_q8_soa
            (GgmlType::Q8_0, 768, 256, 128),  // bn64_q8_soa
            (GgmlType::Q8_0, 1024, 1536, 512), // xm128_q8_soa
            (GgmlType::Q8_0, 130, 256, 65),
        ] {
            let w = make_quant_bytes(ty, rows, cols, &mut s);
            let (dst, _) = repack(ty, rows, cols, 1, &w);
            let wt = GpuTensor::new(ty, rows, cols, dst).with_soa(true);
            let x = rand(nd * cols, &mut s, 0.8);
            let xb = common::up(g, &x);
            let yb = g.zeros::<f32>(nd * rows).unwrap();
            g.gemm_dense(&wt, nd, xb.addr(), cols, yb.addr(), rows, 0).unwrap();
            let got: Vec<f32> = common::down(g, &yb);
            let mut want = vec![0f32; nd * rows];
            for t in 0..nd {
                want[t * rows..(t + 1) * rows].copy_from_slice(&mat_ref_dot(ty, &w, rows, cols, &x[t * cols..(t + 1) * cols]));
            }
            let err = rel(&got, &want);
            assert!(err < 2e-2, "{bk} soa gemm_dense {ty:?} {rows}x{cols} nd={nd} rel err {err:e}");
        }
        // Narrow MoE SoA tile-list GEMMs (TILES1/2/4/8/16/32/64)
        for &(ty, flag, cnt, cols) in &[
            (GgmlType::MXFP4, TILES1, 1usize, 256usize),
            (GgmlType::MXFP4, TILES1, 1, 2048),
            (GgmlType::MXFP4, TILES2, 2, 256),
            (GgmlType::MXFP4, TILES2, 2, 2048), // moe_gemv_u2_mxfp4_dn_soa
            (GgmlType::MXFP4, TILES4, 3, 256),  // moe_gemv_u4_mxfp4_soa (partial)
            (GgmlType::MXFP4, TILES4, 4, 256),  // moe_gemv_u4_mxfp4_soa
            (GgmlType::MXFP4, TILES4, 4, 2048), // moe_gemv_u4_mxfp4_dn_soa
            (GgmlType::MXFP4, TILES4, 3, 2048), // partial cnt=3
            (GgmlType::MXFP4, TILES8, 6, 256),
            (GgmlType::MXFP4, TILES16, 11, 256),
            (GgmlType::MXFP4, TILES32, 19, 256),
            (GgmlType::MXFP4, TILES64, 45, 256),
            (GgmlType::IQ3S, TILES1, 1, 256),
            (GgmlType::IQ3S, TILES2, 2, 256),
            (GgmlType::IQ3S, TILES4, 3, 256),
            (GgmlType::IQ3S, TILES8, 5, 256),
            (GgmlType::IQ3S, TILES16, 9, 256),
            (GgmlType::IQ3S, TILES32, 19, 256),
            (GgmlType::IQ3S, TILES64, 45, 256),
            (GgmlType::IQ3XXS, TILES1, 1, 256),
            (GgmlType::IQ3XXS, TILES2, 2, 256),
            (GgmlType::IQ3XXS, TILES4, 4, 256),
            (GgmlType::IQ3XXS, TILES8, 5, 256),
            (GgmlType::IQ3XXS, TILES16, 9, 256),
            (GgmlType::IQ3XXS, TILES32, 19, 256),
            (GgmlType::IQ3XXS, TILES64, 45, 256),
        ] {
            let (rows, n_exp, nt) = (136usize, 2usize, 64usize);
            let w = make_quant_bytes(ty, n_exp * rows, cols, &mut s);
            let (dst, ebytes) = repack(ty, rows, cols, n_exp, &w);
            let x = rand(nt * cols, &mut s, 0.8);
            let xb = common::up(g, &x);
            let xrow: Vec<i32> = (0..cnt).map(|i| ((i * 5 + 1) % nt) as i32).collect();
            let rb = common::up(g, &xrow);
            let tiles = [dst.addr() + ebytes as u64, (cnt as u64) << 32];
            let tb = common::up(g, &tiles);
            let yb = g.zeros::<f32>(cnt * rows).unwrap();
            g.gemm(ty, rows, cols, tb.addr(), 1, xb.addr(), cols, nt, rb.addr(), yb.addr(), rows, flag | SOA_W).unwrap();
            let got: Vec<f32> = common::down(g, &yb);
            let mut want = vec![0f32; cnt * rows];
            for (slot, &xr) in xrow.iter().enumerate() {
                let d = mat_ref_dot(ty, &w[ebytes..2 * ebytes], rows, cols, &x[xr as usize * cols..(xr as usize + 1) * cols]);
                want[slot * rows..(slot + 1) * rows].copy_from_slice(&d);
            }
            let err = rel(&got, &want);
            assert!(err < 2e-2, "{bk} soa moe tile {ty:?} flag={flag} cnt={cnt} rel err {err:e}");
        }
        // Fused nemo_wr parity vs separate nemo_write(_add) + nemo_read (+ router read)
        {
            let n = 3072usize;
            let eps = 1e-6f32;
            let x = rand(3 * n, &mut s, 1.0);
            let mix = rand(9, &mut s, 0.5);
            let wr = rand(3, &mut s, 0.5);
            let u = rand(n, &mut s, 0.5);
            let u2 = rand(n, &mut s, 0.5);
            let rc = rand(3, &mut s, 0.5);
            let nc = rand(n, &mut s, 0.8);
            let rr = rand(3, &mut s, 0.5);
            let nr = rand(n, &mut s, 0.8);
            let (mixb, wrb, ub, u2b, rcb, ncb, rrb, nrb) = (
                common::up(g, &mix), common::up(g, &wr), common::up(g, &u), common::up(g, &u2),
                common::up(g, &rc), common::up(g, &nc), common::up(g, &rr), common::up(g, &nr),
            );
            for (do_w, do_u2, do_r) in [(false, false, true), (true, false, false), (true, true, true)] {
                let (x_ref, x_got) = (common::up(g, &x), common::up(g, &x));
                let (oc_ref, oc_got) = (g.zeros::<f32>(n).unwrap(), g.zeros::<f32>(n).unwrap());
                let (or_ref, or_got) = (g.zeros::<f32>(n).unwrap(), g.zeros::<f32>(n).unwrap());
                if do_w {
                    if do_u2 { g.nemo_write_add(x_ref.addr(), mixb.addr(), wrb.addr(), ub.addr(), u2b.addr(), n).unwrap(); }
                    else { g.nemo_write(x_ref.addr(), mixb.addr(), wrb.addr(), ub.addr(), n).unwrap(); }
                }
                g.nemo_read(x_ref.addr(), rcb.addr(), ncb.addr(), oc_ref.addr(), n, eps).unwrap();
                if do_r { g.nemo_read(x_ref.addr(), rrb.addr(), nrb.addr(), or_ref.addr(), n, eps).unwrap(); }
                g.nemo_wr(
                    x_got.addr(), mixb.addr(), wrb.addr(),
                    if do_w { ub.addr() } else { 0 },
                    if do_w && do_u2 { u2b.addr() } else { 0 },
                    rcb.addr(), ncb.addr(), oc_got.addr(),
                    rrb.addr(), nrb.addr(), if do_r { or_got.addr() } else { 0 },
                    n, eps,
                ).unwrap();
                let (xr, xg): (Vec<f32>, Vec<f32>) = (common::down(g, &x_ref), common::down(g, &x_got));
                let (cr, cg): (Vec<f32>, Vec<f32>) = (common::down(g, &oc_ref), common::down(g, &oc_got));
                assert!(rel(&xg, &xr) < 1e-5, "{bk} nemo_wr ({do_w},{do_u2},{do_r}) x rel err {:e}", rel(&xg, &xr));
                assert!(rel(&cg, &cr) < 1e-5, "{bk} nemo_wr ({do_w},{do_u2},{do_r}) oc rel err {:e}", rel(&cg, &cr));
                if do_r {
                    let (rr_, rg): (Vec<f32>, Vec<f32>) = (common::down(g, &or_ref), common::down(g, &or_got));
                    assert!(rel(&rg, &rr_) < 1e-5, "{bk} nemo_wr ({do_w},{do_u2},{do_r}) or rel err {:e}", rel(&rg, &rr_));
                }
            }
        }
        // Fused nemo_gdp_conv parity vs separate conv_silu + nemo_gdp (including state & conv_state updates).
        {
            let (h, dk, dv, r) = (4usize, 128usize, 64usize, 3usize);
            let ch = h * (dk + r * (dk + dv));
            let eps = 1e-6f32;
            let qkv = rand(ch, &mut s, 0.7);
            let conv0 = rand(3 * ch, &mut s, 0.5);
            let conv_w = rand(ch * 4, &mut s, 0.4);
            let al = rand(h, &mut s, 0.6);
            let be = rand(r * h, &mut s, 0.6);
            let gt = rand(h * dv, &mut s, 0.6);
            let dtb = rand(h, &mut s, 0.3);
            let a = rand(h, &mut s, 0.5).into_iter().map(|v| -v.abs() - 0.1).collect::<Vec<_>>();
            let norm = rand(h * dv, &mut s, 0.9);
            let st0 = rand(h * dv * dk, &mut s, 0.4);
            let (qkvb, cwb, alb, beb, gtb, dtbb, ab, normb) = (
                common::up(g, &qkv), common::up(g, &conv_w), common::up(g, &al), common::up(g, &be),
                common::up(g, &gt), common::up(g, &dtb), common::up(g, &a), common::up(g, &norm),
            );
            let (conv_r, conv_g) = (common::up(g, &conv0), common::up(g, &conv0));
            let (st_r, st_g) = (common::up(g, &st0), common::up(g, &st0));
            let mixed = g.zeros::<f32>(ch).unwrap();
            let (o_r, o_g) = (g.zeros::<f32>(h * dv).unwrap(), g.zeros::<f32>(h * dv).unwrap());
            let scale = 1.0 / (dk as f32).sqrt();
            g.conv_silu(qkvb.addr(), conv_r.addr(), cwb.addr(), mixed.addr(), ch, 4, 0, eps).unwrap();
            g.nemo_gdp(mixed.addr(), alb.addr(), beb.addr(), gtb.addr(), dtbb.addr(), ab.addr(), normb.addr(), st_r.addr(), o_r.addr(), h, dk, dv, r, scale, eps, Some(-10.0)).unwrap();
            g.nemo_gdp_conv(qkvb.addr(), conv_g.addr(), cwb.addr(), alb.addr(), beb.addr(), gtb.addr(), dtbb.addr(), ab.addr(), normb.addr(), st_g.addr(), o_g.addr(), h, dk, dv, r, ch, scale, eps, Some(-10.0)).unwrap();
            let (cr, cg): (Vec<f32>, Vec<f32>) = (common::down(g, &conv_r), common::down(g, &conv_g));
            let (sr, sg): (Vec<f32>, Vec<f32>) = (common::down(g, &st_r), common::down(g, &st_g));
            let (or_, og): (Vec<f32>, Vec<f32>) = (common::down(g, &o_r), common::down(g, &o_g));
            assert!(rel(&cg, &cr) < 1e-6, "{bk} nemo_gdp_conv conv rel err {:e}", rel(&cg, &cr));
            assert!(rel(&sg, &sr) < 1e-5, "{bk} nemo_gdp_conv state rel err {:e}", rel(&sg, &sr));
            assert!(rel(&og, &or_) < 1e-5, "{bk} nemo_gdp_conv out rel err {:e}", rel(&og, &or_));
        }
    }
}

#[test]
fn nemo_sched_gemv_matches_direct_slots() {
    use rusting_strata::quant::GgmlType;
    let _guard = common::gpu_lock();
    for (bk, gpu) in common::backends() {
        let g = &*gpu;
        if !g.supports_soa() { continue; }
        let mut s = 0x5C4E_D01E_1234_5678u64;
        let repack = |ty: GgmlType, rows: usize, cols: usize, n_mats: usize, w: &[u8]| {
            let stride = ty.row_bytes(cols as u64) * rows;
            assert_eq!(w.len(), stride * n_mats);
            let src = g.alloc(w.len()).unwrap();
            let dst = g.alloc(w.len()).unwrap();
            g.htod(w, &src, 0).unwrap();
            g.repack_soa(ty, rows, cols, n_mats, stride, src.addr(), dst.addr()).unwrap();
            g.sync().unwrap();
            (dst, stride)
        };
        // Route patterns: all unique, all shared, mixed 1/2/3/4 uses, and the smaller batch capacities.
        let patterns: Vec<(&str, usize, usize, Vec<i32>)> = vec![
            ("unique", 4, 10, (0..40).map(|i| (i * 3 % 61) as i32).collect()),
            ("shared", 4, 10, (0..4).flat_map(|_| 0..10).collect()),
            ("mixed", 4, 10, vec![
                0, 1, 2, 4, 5, 6, 7, 8, 9, 10,
                0, 1, 2, 11, 12, 13, 14, 15, 16, 17,
                0, 1, 3, 18, 19, 20, 21, 22, 23, 24,
                0, 3, 25, 26, 27, 28, 29, 30, 31, 32,
            ]),
            ("shared2", 2, 10, (0..2).flat_map(|_| 0..10).collect()),
            ("unique1", 1, 10, (0..10).map(|i| i * 2).collect()),
        ];
        let n_exp = 64usize;
        for &(ty, rows, cols, soa) in &[
            (GgmlType::MXFP4, 136usize, 768usize, true),
            (GgmlType::MXFP4, 136, 2048, true),
            (GgmlType::IQ3S, 136, 512, true),
            (GgmlType::IQ3XXS, 136, 512, true),
            (GgmlType::IQ3S, 136, 512, false),
            (GgmlType::IQ3XXS, 136, 512, false),
            // Real NemoChonk expert matrix shapes: up 4096x768, down 768x4096.
            (GgmlType::MXFP4, 4096, 768, true),
            (GgmlType::MXFP4, 768, 4096, true),
            (GgmlType::IQ3S, 768, 4096, true),
            (GgmlType::IQ3XXS, 768, 4096, true),
            (GgmlType::IQ3S, 768, 4096, false),
            (GgmlType::IQ3XXS, 768, 4096, false),
            (GgmlType::IQ3S, 4096, 768, true),
            (GgmlType::IQ3XXS, 4096, 768, true),
            (GgmlType::IQ3S, 4096, 768, false),
            (GgmlType::IQ3XXS, 4096, 768, false),
        ] {
            let w = make_quant_bytes(ty, n_exp * rows, cols, &mut s);
            let (dst, ebytes) = if soa {
                repack(ty, rows, cols, n_exp, &w)
            } else {
                let stride = ty.row_bytes(cols as u64) * rows;
                assert_eq!(w.len(), stride * n_exp);
                let dst = g.alloc(w.len()).unwrap();
                g.htod(&w, &dst, 0).unwrap();
                (dst, stride)
            };
            for (name, nt, k, ids) in &patterns {
                let (nt, k) = (*nt, *k);
                let np = ids.len();
                assert_eq!(nt * k, np);
                let mut freq = vec![0usize; n_exp];
                for &e in ids { freq[e as usize] += 1; }
                let mut want_counts = [0u32; 3];
                for c in freq {
                    if c == 1 { want_counts[0] += 1; }
                    else if c == 2 { want_counts[1] += 1; }
                    else if c >= 3 { want_counts[2] += 1; }
                }
                let desc = g.zeros::<u32>(24 + (np + np / 2 + np / 3) * 8).unwrap();
                let idsb = common::up(g, &ids);
                for &(xg, lim) in &[(k, 16.0f32), (1usize, 0.0f32)] {
                    let x = rand((np / xg) * cols, &mut s, 0.8);
                    let xb = common::up(g, &x);
                    let yd = g.zeros::<f32>(np * rows).unwrap();
                    let ys = g.zeros::<f32>(np * rows).unwrap();
                    if lim > 0.0 {
                        g.moe_gemv_unique_relu_soa(ty, rows, cols, dst.addr(), ebytes, idsb.addr(), np, xb.addr(), cols, xg, yd.addr(), lim, soa).unwrap();
                    } else {
                        g.moe_gemv_unique_soa(ty, rows, cols, dst.addr(), ebytes, idsb.addr(), np, xb.addr(), cols, xg, yd.addr(), None, 0, soa).unwrap();
                    }
                    g.nemo_sched_build(idsb.addr(), desc.addr(), np, k, n_exp).unwrap();
                    g.batch(&mut || g.nemo_sched_gemv(ty, rows, cols, dst.addr(), ebytes, desc.addr(), np, xb.addr(), cols, xg, ys.addr(), lim, soa)).unwrap();
                    g.sync().unwrap();
                    let head: Vec<u32> = g.get(&desc, 0, 3).unwrap();
                    assert_eq!(head, want_counts, "{bk} sched counts {name} {ty:?} {rows}x{cols} soa={soa}");
                    let (gd, gs): (Vec<f32>, Vec<f32>) = (common::down(g, &yd), common::down(g, &ys));
                    assert!(gd.iter().chain(&gs).all(|v| v.is_finite()), "{bk} sched non-finite {name} {ty:?} soa={soa}");
                    let diffs = gd.iter().zip(&gs).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                    let err = rel(&gs, &gd);
                    eprintln!("{bk} sched {name:7} {ty:?} {rows}x{cols} soa={soa} xg={xg} lim={lim}: rel={err:e} diffs={diffs}/{}", gd.len());
                    assert_eq!(diffs, 0, "{bk} sched {name} {ty:?} {rows}x{cols} soa={soa} xg={xg} lim={lim} differs from direct slots: rel err {err:e}");
                }
            }
        }
    }
}

#[test]
fn nemo_sched_experts_matches_direct_layer() {
    use rusting_strata::quant::GgmlType;
    let _guard = common::gpu_lock();
    for (bk, gpu) in common::backends() {
        let g = &*gpu;
        if !g.supports_soa() { continue; }
        let mut s = 0x5C4E_D01E_F00D_1234u64;
        let repack = |ty: GgmlType, rows: usize, cols: usize, n_mats: usize, w: &[u8]| {
            let stride = ty.row_bytes(cols as u64) * rows;
            let src = g.alloc(w.len()).unwrap();
            let dst = g.alloc(w.len()).unwrap();
            g.htod(w, &src, 0).unwrap();
            g.repack_soa(ty, rows, cols, n_mats, stride, src.addr(), dst.addr()).unwrap();
            g.sync().unwrap();
            (dst, stride)
        };
        let (n_exp, nt, k, nl, nf) = (64usize, 4usize, 10usize, 768usize, 4096usize);
        let up_ty = GgmlType::MXFP4;
        let up_w = make_quant_bytes(up_ty, n_exp * nf, nl, &mut s);
        let (upw, up_stride) = repack(up_ty, nf, nl, n_exp, &up_w);
        let patterns: [(&str, Vec<i32>); 3] = [
            ("unique", (0..40).map(|i| (i * 3 % 61) as i32).collect()),
            ("shared", (0..4).flat_map(|_| 0..10).collect()),
            ("mixed", vec![
                0, 1, 2, 4, 5, 6, 7, 8, 9, 10,
                0, 1, 2, 11, 12, 13, 14, 15, 16, 17,
                0, 1, 3, 18, 19, 20, 21, 22, 23, 24,
                0, 3, 25, 26, 27, 28, 29, 30, 31, 32,
            ]),
        ];
        for &(dn_ty, dn_soa) in &[
            (GgmlType::MXFP4, true),
            (GgmlType::IQ3S, false),
            (GgmlType::IQ3XXS, false),
        ] {
            let dn_w = make_quant_bytes(dn_ty, n_exp * nl, nf, &mut s);
            let (dnw, dn_stride) = if dn_soa {
                repack(dn_ty, nl, nf, n_exp, &dn_w)
            } else {
                let stride = dn_ty.row_bytes(nf as u64) * nl;
                let dst = g.alloc(dn_w.len()).unwrap();
                g.htod(&dn_w, &dst, 0).unwrap();
                (dst, stride)
            };
            for (name, ids) in &patterns {
                let np = nt * k;
                let idsb = common::up(g, &ids);
                let latent = common::up(g, &rand(nt * nl, &mut s, 0.8));
                let (ad, as_) = (g.zeros::<f32>(np * nf).unwrap(), g.zeros::<f32>(np * nf).unwrap());
                let (pd, ps) = (g.zeros::<f32>(np * nl).unwrap(), g.zeros::<f32>(np * nl).unwrap());
                let desc = g.zeros::<u32>(24 + (np + np / 2 + np / 3) * 8).unwrap();
                let lim = 16.0f32;
                g.moe_gemv_unique_relu_soa(up_ty, nf, nl, upw.addr(), up_stride, idsb.addr(), np,
                    latent.addr(), nl, k, ad.addr(), lim, true).unwrap();
                g.moe_gemv_unique_soa(dn_ty, nl, nf, dnw.addr(), dn_stride, idsb.addr(), np,
                    ad.addr(), nf, 1, pd.addr(), None, 0, dn_soa).unwrap();
                g.nemo_sched_experts(up_ty, nf, nl, upw.addr(), up_stride, true,
                    dn_ty, nl, nf, dnw.addr(), dn_stride, dn_soa,
                    idsb.addr(), desc.addr(), np, k, n_exp, latent.addr(), as_.addr(), ps.addr(), lim).unwrap();
                g.sync().unwrap();
                let (gad, gas, gpd, gps): (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) =
                    (common::down(g, &ad), common::down(g, &as_), common::down(g, &pd), common::down(g, &ps));
                for (label, want, got) in [("act", &gad, &gas), ("proj", &gpd, &gps)] {
                    let diffs = want.iter().zip(got).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                    let err = rel(got, want);
                    assert_eq!(diffs, 0, "{bk} sched layer {name} {dn_ty:?} soa={dn_soa} {label} differs: rel err {err:e}");
                }
            }
        }
    }
}

#[test]
fn soa_vs_aos_exact_and_mxfp4_extremes() {
    use rusting_strata::backend::{GpuTensor, SOA_W, TILES1, TILES2, TILES4};
    use rusting_strata::quant::GgmlType;
    let _guard = common::gpu_lock();
    for (bk, gpu) in common::backends() {
        let g = &*gpu;
        if !g.supports_soa() { continue; }
        let mut s = 0xDEAD_BEEF_1337_4242u64;
        let repack = |ty: GgmlType, rows: usize, cols: usize, n_mats: usize, w: &[u8]| {
            let stride = ty.row_bytes(cols as u64) * rows;
            let src = g.alloc(w.len()).unwrap();
            let dst = g.alloc(w.len()).unwrap();
            g.htod(w, &src, 0).unwrap();
            g.repack_soa(ty, rows, cols, n_mats, stride, src.addr(), dst.addr()).unwrap();
            g.sync().unwrap();
            (src, dst, stride)
        };
        // 1. Dense Q6_K / Q8_0 SoA vs AoS on exact NemoChonk shapes (incl. nd=250 non-multiple-of-64).
        for &(ty, rows, cols, nd) in &[
            (GgmlType::Q6K, 4096usize, 3072usize, 250usize), // attn_q / xm128 or bn64
            (GgmlType::Q6K, 3072, 3072, 250),                // gdp_o / attn_o
            (GgmlType::Q6K, 3072, 4096, 250),
            (GgmlType::Q6K, 9216, 3072, 250),
            (GgmlType::Q8_0, 768, 3072, 250),                // lat_down
            (GgmlType::Q8_0, 3072, 768, 250),                // lat_up
            (GgmlType::Q8_0, 3072, 1536, 250),
            (GgmlType::Q8_0, 256, 3072, 128),                // a8s8_q8
            (GgmlType::Q8_0, 128, 3072, 128),                // a8s8_q8
            (GgmlType::Q6K, 3072, 3072, 128),
            (GgmlType::Q8_0, 3072, 3072, 256),
            (GgmlType::Q6K, 4608, 3072, 128),                // g128=72 bn64
        ] {
            let w = make_quant_bytes(ty, rows, cols, &mut s);
            let (aos, soa, _) = repack(ty, rows, cols, 1, &w);
            let wt_aos = GpuTensor::new(ty, rows, cols, aos);
            let wt_soa = GpuTensor::new(ty, rows, cols, soa).with_soa(true);
            let x = rand(nd * cols, &mut s, 0.8);
            let xb = common::up(g, &x);
            let (ya, ys) = (g.zeros::<f32>(nd * rows).unwrap(), g.zeros::<f32>(nd * rows).unwrap());
            g.gemm_dense(&wt_aos, nd, xb.addr(), cols, ya.addr(), rows, 0).unwrap();
            g.gemm_dense(&wt_soa, nd, xb.addr(), cols, ys.addr(), rows, 0).unwrap();
            let (ga, gs): (Vec<f32>, Vec<f32>) = (common::down(g, &ya), common::down(g, &ys));
            let err = rel(&gs, &ga);
            let diffs = ga.iter().zip(&gs).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            eprintln!("SOA vs AOS gemm_dense {ty:?} {rows}x{cols} nd={nd}: rel={err:e} diffs={diffs}/{}", ga.len());
            assert!(err < 1e-6, "{bk} SOA vs AOS mismatch {ty:?} {rows}x{cols} nd={nd}: rel={err:e} diffs={diffs}");
        }
        // 2. Dense Q6_K / Q8_0 SoA vs AoS GEMV (check near-zero/exact match).
        for &(ty, rows, cols) in &[
            (GgmlType::Q6K, 3072usize, 3072usize),
            (GgmlType::Q6K, 4096, 3072),
            (GgmlType::Q6K, 3072, 4096),
            (GgmlType::Q8_0, 768, 3072),
            (GgmlType::Q8_0, 3072, 768),
            (GgmlType::Q8_0, 3072, 3072),
        ] {
            let w = make_quant_bytes(ty, rows, cols, &mut s);
            let (aos, soa, _) = repack(ty, rows, cols, 1, &w);
            let wt_aos = GpuTensor::new(ty, rows, cols, aos);
            let wt_soa = GpuTensor::new(ty, rows, cols, soa).with_soa(true);
            let x = rand(cols, &mut s, 0.8);
            let xb = common::up(g, &x);
            let (ya, ys) = (g.zeros::<f32>(rows).unwrap(), g.zeros::<f32>(rows).unwrap());
            g.gemv(&wt_aos, xb.addr(), ya.addr()).unwrap();
            g.gemv(&wt_soa, xb.addr(), ys.addr()).unwrap();
            let (ga, gs): (Vec<f32>, Vec<f32>) = (common::down(g, &ya), common::down(g, &ys));
            let err = rel(&gs, &ga);
            eprintln!("SOA vs AOS gemv {ty:?} {rows}x{cols}: rel={err:e}");
            assert!(err < 1e-5, "{bk} SOA vs AOS gemv mismatch {ty:?} {rows}x{cols}: rel={err:e}");
        }
        // 3. MXFP4 large-activation (x ~ 10000.0) & small-activation (x ~ 1e-5) & eb=255 checks.
        for &(flag, cnt, cols, soa_flag) in &[
            (TILES1, 1usize, 256usize, SOA_W),
            (TILES1, 1, 2048, SOA_W),
            (TILES2, 2, 256, SOA_W),
            (TILES2, 2, 2048, SOA_W),
            (TILES4, 4, 256, SOA_W),
            (TILES4, 4, 2048, SOA_W),
        ] {
            let (rows, n_exp, nt) = (136usize, 1usize, 4usize);
            let mut w = make_quant_bytes(GgmlType::MXFP4, n_exp * rows, cols, &mut s);
            for blk in w.chunks_exact_mut(17) { blk[0] = 120; } // normal small scale
            let (aos, soa, ebytes) = repack(GgmlType::MXFP4, rows, cols, n_exp, &w);
            let buf = if soa_flag != 0 { soa } else { aos };
            let xrow: Vec<i32> = (0..cnt).map(|i| i as i32).collect();
            let rb = common::up(g, &xrow);
            let tiles = [buf.addr(), (cnt as u64) << 32];
            let tb = common::up(g, &tiles);
            for &(label, scale) in &[("small", 1e-5f32), ("large", 10000.0f32)] {
                let x = rand(nt * cols, &mut s, scale);
                let xb = common::up(g, &x);
                let yb = g.zeros::<f32>(cnt * rows).unwrap();
                g.gemm(GgmlType::MXFP4, rows, cols, tb.addr(), 1, xb.addr(), cols, nt, rb.addr(), yb.addr(), rows, flag | soa_flag).unwrap();
                let got: Vec<f32> = common::down(g, &yb);
                let mut want = vec![0f32; cnt * rows];
                for (slot, &xr) in xrow.iter().enumerate() {
                    let d = mat_ref_dot(GgmlType::MXFP4, &w[0..ebytes], rows, cols, &x[xr as usize * cols..(xr as usize + 1) * cols]);
                    want[slot * rows..(slot + 1) * rows].copy_from_slice(&d);
                }
                let has_nonfinite = got.iter().any(|v| !v.is_finite());
                let err = rel(&got, &want);
                eprintln!("MXFP4 {label} flag={flag} cols={cols} soa={}: nonfinite={has_nonfinite} rel={err:e}", soa_flag != 0);
                assert!(!has_nonfinite && err < 1e-3, "{bk} MXFP4 {label} flag={flag} cols={cols} soa={} failed: nonfinite={has_nonfinite} rel={err:e}", soa_flag != 0);
            }
            // eb=255 must stay finite (clamped to 240).
            let mut w255 = w.clone();
            for blk in w255.chunks_exact_mut(17) { blk[0] = 255; }
            let (_, soa255, _) = repack(GgmlType::MXFP4, rows, cols, n_exp, &w255);
            let x = rand(nt * cols, &mut s, 0.5);
            let xb = common::up(g, &x);
            let tiles255 = [soa255.addr(), (cnt as u64) << 32];
            let tb255 = common::up(g, &tiles255);
            let yb = g.zeros::<f32>(cnt * rows).unwrap();
            g.gemm(GgmlType::MXFP4, rows, cols, tb255.addr(), 1, xb.addr(), cols, nt, rb.addr(), yb.addr(), rows, flag | SOA_W).unwrap();
            let got: Vec<f32> = common::down(g, &yb);
            assert!(got.iter().all(|v| v.is_finite()), "{bk} MXFP4 eb=255 flag={flag} cols={cols} produced non-finite output!");
        }
    }
}

#[test]
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
fn cuda_nemo_iq_matches_host_expert_rows() {
    use rusting_strata::{deepseek::mat::{Mat, matvec_rows}, quant::GgmlType};
    let _guard = common::gpu_lock();
    if ["STRATA_CPU_REF", "STRATA_AVX512", "STRATA_SCALAR"].iter().any(|k| std::env::var_os(k).is_some()) {
        return eprintln!("SKIP: non-default CPU dot products");
    }
    for (_, gpu) in common::backends_except(&["vulkan", "hip"]) {
        let g = &*gpu;
        let mut seed = 8941u64;
        let rows = 32;
        for (ty, cols) in [(GgmlType::IQ2XXS, 768usize), (GgmlType::IQ2XS, 768),
                           (GgmlType::IQ2S, 4096), (GgmlType::IQ1S, 4096)] {
            let mut weights = vec![0u8; rows * ty.row_bytes(cols as u64)];
            for byte in &mut weights {
                seed = seed.wrapping_mul(6364136223846793005u64).wrapping_add(1);
                *byte = (seed >> 32) as u8;
            }
            for b in weights.chunks_exact_mut(ty.block_bytes()) {
                let d = f16::from_f32(0.001 + b[2] as f32 * 0.00001);
                b[..2].copy_from_slice(&d.to_le_bytes());
            }
            let m = Mat { data: &weights, ty, rows, cols, cpu: true, gpu: None, scale: 1.0 };
            let mut x = rand(7 * cols, &mut seed, 0.9);
            x[..256].fill(0.0);
            x[cols + 11] = -1.0;
            x[cols + 32] = 1.0;
            let w = common::up(g, &weights);
            let xb = common::up(g, &x);
            let q = g.zeros::<u32>(x.len() / 256 * 65).unwrap();
            let tiles = common::up(g, &[w.addr(), 4u64 << 32, w.addr(), (3u64 << 32) | 4]);
            for indexed in [false, true] {
                let ids = if indexed { [3, 5, 1, 0, 3, 2, 6] } else { [0, 1, 2, 3, 4, 5, 6] };
                let idx = common::up(g, &ids);
                let out = g.zeros::<f32>(rows * ids.len()).unwrap();
                g.nemo_iq(ty, tiles.addr(), 2, if indexed { idx.addr() } else { 0 }, xb.addr(),
                    q.addr(), out.addr(), rows, cols, ids.len()).unwrap();
                let xs = ids.map(|i| &x[i as usize * cols..(i as usize + 1) * cols]);
                let want = matvec_rows(&m, &xs);
                let got: Vec<f32> = common::down(g, &out);
                for (i, (a, b)) in got.iter().zip(want).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "{ty:?} indexed={indexed} at {i}: {a} vs {b}");
                }
            }
        }
    }
}

#[test]
fn gemvn_soa_and_dflash_kernels_match_host() {
    use rusting_strata::backend::GpuTensor;
    use rusting_strata::quant::GgmlType;
    for (_, gpu) in common::backends_except(&["cuda", "hip"]) {
        let g: &dyn Backend = &*gpu;
        if !g.supports_soa() { continue; }
        let mut s = 42u64;
        // 1. gemvn_f_soa (Q6_K, Q8_0), gemvn_f_q5k_u4 (Q5_K), gemvn_f32, gemvn_bf16
        let (rows, cols) = (64usize, 512usize);
        for ty in [GgmlType::Q6K, GgmlType::Q8_0, GgmlType::Q5K, GgmlType::F32, GgmlType::BF16] {
            let raw = make_quant_bytes(ty, rows, cols, &mut s);
            let wb = common::up(g, &raw);
            let is_soa = matches!(ty, GgmlType::Q6K | GgmlType::Q8_0);
            let wb_use = if is_soa {
                let dst = g.alloc(raw.len()).unwrap();
                g.repack_soa(ty, rows, cols, 1, raw.len(), wb.addr(), dst.addr()).unwrap();
                dst
            } else { wb };
            let gt = GpuTensor::new(ty, rows, cols, wb_use).with_soa(is_soa);
            for nt in [2usize, 4, 7, 8, 11] {
                let x = rand(nt * cols, &mut s, 1.0);
                let xb = common::up(g, &x);
                let yb = g.zeros::<f32>(nt * rows).unwrap();
                g.gemvn(&gt, xb.addr(), cols, yb.addr(), rows, nt).unwrap();
                let got: Vec<f32> = common::down(g, &yb);
                if nt == 4 && ty == GgmlType::Q6K {
                    // Reuse only within a batch. Replacing the source, then
                    // rewriting it at the same address must invalidate the pack.
                    let zero = g.zeros::<f32>(nt * cols).unwrap();
                    let outputs: Vec<_> = (0..4).map(|_| g.zeros::<f32>(nt * rows).unwrap()).collect();
                    g.batch(&mut || {
                        for (src, dst) in [&xb, &xb, &zero, &xb].iter().zip(&outputs) {
                            g.gemvn(&gt, src.addr(), cols, dst.addr(), rows, nt)?;
                        }
                        Ok(())
                    }).unwrap();
                    for i in [0, 1, 3] { assert_eq!(common::down::<f32>(g, &outputs[i]), got); }
                    assert_eq!(common::down::<f32>(g, &outputs[2]), vec![0.0; nt * rows]);
                    g.put(&vec![0.0f32; nt * cols], &xb, 0).unwrap();
                    g.batch(&mut || g.gemvn(&gt, xb.addr(), cols, yb.addr(), rows, nt)).unwrap();
                    assert_eq!(common::down::<f32>(g, &yb), vec![0.0; nt * rows]);
                }
                let mut want = Vec::with_capacity(nt * rows);
                for t in 0..nt { want.extend(mat_ref_dot(ty, &raw, rows, cols, &x[t * cols..(t + 1) * cols])); }
                let err = rel(&got, &want);
                let tol = if matches!(ty, GgmlType::Q6K | GgmlType::Q8_0 | GgmlType::Q5K) { 1e-3 } else { 1e-4 };
                assert!(err < tol, "gemvn {ty:?} nt={nt} rel err {err:e}");
            }
        }
        // 1b. Q8_0 picks its lane count from the row count (`gemvn_q8_l32_m4_soa` <= 768, `gemvn_q8_l16_m4_soa`
        // <= 2048, the LPR=8 kernel above): every branch must reproduce the host dot.
        for &(rows, cols) in &[(256usize, 3072usize), (768, 3072), (1536, 3072), (3072, 3072), (767, 3072), (769, 3072)] {
            let raw = make_quant_bytes(GgmlType::Q8_0, rows, cols, &mut s);
            let wb = common::up(g, &raw);
            let dst = g.alloc(raw.len()).unwrap();
            g.repack_soa(GgmlType::Q8_0, rows, cols, 1, raw.len(), wb.addr(), dst.addr()).unwrap();
            let gt = GpuTensor::new(GgmlType::Q8_0, rows, cols, dst).with_soa(true);
            for nt in [2usize, 4] {
                let x = rand(nt * cols, &mut s, 1.0);
                let xb = common::up(g, &x);
                let yb = g.zeros::<f32>(nt * rows).unwrap();
                g.gemvn(&gt, xb.addr(), cols, yb.addr(), rows, nt).unwrap();
                let got: Vec<f32> = common::down(g, &yb);
                let mut want = Vec::with_capacity(nt * rows);
                for t in 0..nt { want.extend(mat_ref_dot(GgmlType::Q8_0, &raw, rows, cols, &x[t * cols..(t + 1) * cols])); }
                let err = rel(&got, &want);
                assert!(err < 1e-3, "gemvn Q8_0 {rows}x{cols} nt={nt} rel err {err:e}");
            }
        }
        // 2. dflash_qknorm_rope (with and without RoPE) + dflash_attn (with and without SWA)
        let (nh, nkv, hd, start, b_len, win, eps, theta) = (4usize, 2usize, 128usize, 65usize, 4usize, 5usize, 1e-6f32, 10000.0f32);
        let qn = rand(hd, &mut s, 1.0);
        let kn = rand(hd, &mut s, 1.0);
        let (qnb, knb) = (common::up(g, &qn), common::up(g, &kn));
        for do_rope in [true, false] {
            for swa in [true, false] {
                let ctx_k = rand(start * nkv * hd, &mut s, 1.0);
                let ctx_v = rand(start * nkv * hd, &mut s, 1.0);
                let mut q = rand(b_len * nh * hd, &mut s, 1.0);
                let mut k = rand(b_len * nkv * hd, &mut s, 1.0);
                let v = rand(b_len * nkv * hd, &mut s, 1.0);
                let (q_f, k_f, v_f) = (q.clone(), k.clone(), v.clone());
                let kcb = g.zeros::<f32>(2 * (start + b_len) * nkv * hd).unwrap();
                let vcb = g.zeros::<f32>(2 * (start + b_len) * nkv * hd).unwrap();
                g.put(&ctx_k, &kcb, 0).unwrap();
                g.put(&ctx_v, &vcb, 0).unwrap();
                let (qb, kb, vb) = (common::up(g, &q), common::up(g, &k), common::up(g, &v));
                let ob = g.zeros::<f32>(b_len * nh * hd).unwrap();
                g.dflash_qknorm_rope(qb.addr(), kb.addr(), vb.addr(), qnb.addr(), knb.addr(), kcb.addr(), vcb.addr(),
                                     nh, nkv, hd, start, b_len, do_rope, eps, theta, start + b_len).unwrap();
                let scale = 1.0 / (hd as f32).sqrt();
                g.dflash_attn(qb.addr(), kcb.addr(), vcb.addr(), ob.addr(), nh, nkv, hd, start, b_len, win, swa, scale).unwrap();
                let got_q: Vec<f32> = common::down(g, &qb);
                let got_k: Vec<f32> = common::down(g, &kcb);
                let got_o: Vec<f32> = common::down(g, &ob);
                // CPU ref
                let norm_rope = |vec: &mut [f32], w: &[f32], pos: usize| {
                    let inv = 1.0 / (vec.iter().map(|x| x * x).sum::<f32>() / hd as f32 + eps).sqrt();
                    for i in 0..hd { vec[i] *= inv * w[i]; }
                    if do_rope {
                        for i in 0..hd / 2 {
                            let ang = pos as f32 * theta.powf(-2.0 * i as f32 / hd as f32);
                            let (sn, cs) = ang.sin_cos();
                            let (a, b) = (vec[i], vec[i + hd / 2]);
                            vec[i] = a * cs - b * sn;
                            vec[i + hd / 2] = a * sn + b * cs;
                        }
                    }
                };
                for t in 0..b_len {
                    for h in 0..nh { norm_rope(&mut q[(t * nh + h) * hd..(t * nh + h + 1) * hd], &qn, start + t); }
                    for h in 0..nkv { norm_rope(&mut k[(t * nkv + h) * hd..(t * nkv + h + 1) * hd], &kn, start + t); }
                }
                assert!(rel(&got_q, &q) < 1e-5, "dflash q norm/rope do_rope={do_rope} rel err {:e}", rel(&got_q, &q));
                let mut full_k = ctx_k.clone(); full_k.extend_from_slice(&k);
                let mut full_v = ctx_v.clone(); full_v.extend_from_slice(&v);
                assert!(rel(&got_k[..full_k.len()], &full_k) < 1e-5, "dflash k norm/rope do_rope={do_rope} rel err {:e}", rel(&got_k[..full_k.len()], &full_k));
                let reference = |causal: bool| {
                    let mut want_o = vec![0f32; b_len * nh * hd];
                    let kv_dim = nkv * hd;
                    for t in 0..b_len {
                        let anchor = start + if causal { t } else { 0 };
                        let lo = if swa { anchor.saturating_sub(win.saturating_sub(1)) } else { 0 };
                        let hi = start + if causal { t + 1 } else { b_len };
                        for qh in 0..nh {
                            let kh = qh / (nh / nkv);
                            let qv = &q[(t * nh + qh) * hd..(t * nh + qh + 1) * hd];
                            let mut sc = vec![];
                            let mut mx = f32::NEG_INFINITY;
                            for pos in lo..hi {
                                let kv = &full_k[pos * kv_dim + kh * hd..pos * kv_dim + (kh + 1) * hd];
                                let d: f32 = qv.iter().zip(kv).map(|(a, b)| a * b).sum::<f32>() * scale;
                                mx = mx.max(d); sc.push(d);
                            }
                            let sum: f32 = sc.iter_mut().map(|x| { *x = (*x - mx).exp(); *x }).sum();
                            let dst = &mut want_o[(t * nh + qh) * hd..(t * nh + qh + 1) * hd];
                            for (i, &w) in sc.iter().enumerate() {
                                let vv = &full_v[(lo + i) * kv_dim + kh * hd..(lo + i) * kv_dim + (kh + 1) * hd];
                                for j in 0..hd { dst[j] += (w / sum) * vv[j]; }
                            }
                        }
                    }
                    want_o
                };
                let want_o = reference(false);
                assert!(rel(&got_o, &want_o) < 1e-5, "dflash attn swa={swa} do_rope={do_rope} rel err {:e}", rel(&got_o, &want_o));
                // Also verify F16 KV path matches F32 KV reference within FP16 precision.
                let kcb16 = g.zeros::<u16>(2 * (start + b_len) * nkv * hd).unwrap();
                let vcb16 = g.zeros::<u16>(2 * (start + b_len) * nkv * hd).unwrap();
                let ctx_k16: Vec<u16> = ctx_k.iter().map(|&v| f16::from_f32(v.clamp(-65504.0, 65504.0)).to_bits()).collect();
                let ctx_v16: Vec<u16> = ctx_v.iter().map(|&v| f16::from_f32(v.clamp(-65504.0, 65504.0)).to_bits()).collect();
                g.put(&ctx_k16, &kcb16, 0).unwrap();
                g.put(&ctx_v16, &vcb16, 0).unwrap();
                let (qfr, kfr, vfr) = (common::up(g, &q_f), common::up(g, &k_f), common::up(g, &v_f));
                let (qfg, kfg, vfg) = (common::up(g, &q_f), common::up(g, &k_f), common::up(g, &v_f));
                let kcr = g.zeros::<f32>(2 * (start + b_len) * nkv * hd).unwrap();
                let vcr = g.zeros::<f32>(2 * (start + b_len) * nkv * hd).unwrap();
                g.put(&ctx_k, &kcr, 0).unwrap();
                g.put(&ctx_v, &vcr, 0).unwrap();
                let obr = g.zeros::<f32>(b_len * nh * hd).unwrap();
                let obg = g.zeros::<f32>(b_len * nh * hd).unwrap();
                g.dflash_qknorm_rope(qfr.addr(), kfr.addr(), vfr.addr(), qnb.addr(), knb.addr(), kcr.addr(), vcr.addr(),
                                     nh, nkv, hd, start, b_len, do_rope, eps, theta, start + b_len).unwrap();
                g.dflash_attn(qfr.addr(), kcr.addr(), vcr.addr(), obr.addr(), nh, nkv, hd, start, b_len, win, swa, scale).unwrap();
                if g.dflash_qknorm_rope_ex(qfg.addr(), kfg.addr(), vfg.addr(), qnb.addr(), knb.addr(), kcb16.addr(), vcb16.addr(),
                                           nh, nkv, hd, start, b_len, do_rope, eps, theta, start + b_len, true).unwrap()
                    && g.dflash_attn_sv_ex(qfg.addr(), kcb16.addr(), vcb16.addr(), obg.addr(), 0,
                                           nh, nkv, hd, start, b_len, win, swa, scale, true, false).unwrap()
                {
                    let (or, og): (Vec<f32>, Vec<f32>) = (common::down(g, &obr), common::down(g, &obg));
                    assert!(rel(&og, &or) < 2e-3, "dflash f16kv swa={swa} do_rope={do_rope} rel err {:e}", rel(&og, &or));
                    assert!(g.dflash_attn_sv_ex(qfg.addr(), kcb16.addr(), vcb16.addr(), obg.addr(), 0,
                        nh, nkv, hd, start, b_len, win, swa, scale, true, true).unwrap());
                    let causal: Vec<f32> = common::down(g, &obg);
                    assert!(rel(&causal, &reference(true)) < 2e-3, "causal draft attention mismatch");
                }
            }
        }
    }
}

#[test]
fn nemo_read_batch_matches_host() {
    // The prompt-chunk form of `nemo_read`: grid [1, nt, 1], one workgroup per token. Exercises the register-cached
    // fast path (n <= 4096) and the plain loop of the larger n.
    for (bk, gpu) in common::backends_except(&["cuda"]) { // CUDA has no NemoChonk kernels yet
        eprintln!("backend {bk}");
        let g: &dyn Backend = &*gpu;
        let mut s = 33;
        for (n, nt) in [(3072usize, 4usize), (3072, 1), (5000, 3)] {
            let x = rand(nt * 3 * n, &mut s, 2.0);
            let (w, norm) = (rand(3, &mut s, 1.0), rand(n, &mut s, 1.5));
            let (xb, wb, nb, ob) = (common::up(g, &x), common::up(g, &w), common::up(g, &norm), g.zeros::<f32>(nt * n).unwrap());
            g.nemo_read_batch(xb.addr(), wb.addr(), nb.addr(), ob.addr(), n, 1e-5, nt).unwrap();
            let got: Vec<f32> = common::down(g, &ob);
            let mut want = vec![0f32; nt * n];
            for t in 0..nt {
                let sum: Vec<f32> = (0..n).map(|e| (0..3).map(|i| w[i] * x[t * 3 * n + i * n + e]).sum()).collect();
                let inv = 1.0 / (sum.iter().map(|v| v * v).sum::<f32>() / n as f32 + 1e-5).sqrt();
                for e in 0..n { want[t * n + e] = sum[e] * inv * norm[e]; }
            }
            assert!(rel(&got, &want) < 1e-5, "nemo_read_batch n={n} nt={nt} rel err {:e}", rel(&got, &want));
            let rw = common::up(g, &rand(3, &mut s, 1.0));
            let rn = common::up(g, &rand(n, &mut s, 1.5));
            let ro = g.zeros::<f32>(nt * n).unwrap();
            g.nemo_read_batch(xb.addr(), rw.addr(), rn.addr(), ro.addr(), n, 1e-5, nt).unwrap();
            let routed: Vec<f32> = common::down(g, &ro);
            // Swap destinations so a missing write cannot pass.
            g.nemo_read_pair(xb.addr(), [[wb.addr(), nb.addr(), ro.addr()], [rw.addr(), rn.addr(), ob.addr()]], n, 1e-5, nt).unwrap();
            assert!(common::down::<f32>(g, &ro) == got);
            assert!(common::down::<f32>(g, &ob) == routed);
        }
    }
}

#[test]
fn gemvn_q5k_f16_m4_extreme_values_stay_finite() {
    use rusting_strata::backend::GpuTensor;
    use rusting_strata::quant::GgmlType;
    for (_, gpu) in common::backends_except(&["cuda", "hip"]) {
        let g: &dyn Backend = &*gpu;
        if !g.supports_soa() { continue; }
        let mut s = 77u64;
        let (rows, cols) = (32usize, 512usize);
        // gemvn_q5k_f16_m4 keeps the weights in f16 but must accumulate each four-element dot in f32:
        // dot(f16vec4, f16vec4) returns f16 and goes inf once a product passes 65504, and these
        // (block scale, |x|) pairs put the products there (d=0.25, |x| <= 256 was all-NaN before).
        for &(dv, xmax) in &[(0.001f32, 1.0f32), (0.25, 64.0), (1.0, 16.0), (1.0, 64.0), (4.0, 4.0), (4.0, 256.0)] {
            let mut raw = make_quant_bytes(GgmlType::Q5K, rows, cols, &mut s);
            for blk in raw.chunks_exact_mut(176) {
                blk[0..2].copy_from_slice(&f16::from_f32(dv).to_le_bytes());
                blk[2..4].copy_from_slice(&f16::from_f32(-dv * 0.1).to_le_bytes());
            }
            let wb = common::up(g, &raw);
            let gt = GpuTensor::new(GgmlType::Q5K, rows, cols, wb);
            for nt in [2usize, 4] {
                let x = rand(nt * cols, &mut s, xmax);
                let xb = common::up(g, &x);
                let yb = g.zeros::<f32>(nt * rows).unwrap();
                g.gemvn(&gt, xb.addr(), cols, yb.addr(), rows, nt).unwrap();
                let got: Vec<f32> = common::down(g, &yb);
                let mut want = Vec::with_capacity(nt * rows);
                for t in 0..nt { want.extend(mat_ref_dot(GgmlType::Q5K, &raw, rows, cols, &x[t * cols..(t + 1) * cols])); }
                assert!(want.iter().all(|v| v.is_finite()), "Q5_K host reference went non-finite");
                let bad = got.iter().zip(&want).filter(|(a, _)| !a.is_finite()).count();
                assert_eq!(bad, 0, "Q5_K d={dv} |x|<={xmax} nt={nt}: {bad} non-finite outputs");
                let err = rel(&got, &want);
                assert!(err < 1e-3, "Q5_K d={dv} |x|<={xmax} nt={nt}: rel err {err:e}");
            }
        }
    }
}

#[test]
fn gemvn_argmax_fused_matches_logits_topk() {
    use rusting_strata::backend::GpuTensor;
    use rusting_strata::quant::GgmlType;
    for (_, gpu) in common::backends_except(&["cuda", "hip"]) {
        let g: &dyn Backend = &*gpu;
        if !g.supports_soa() { continue; }
        let mut s = 91u64;
        let (rows, cols) = (1000usize, 512usize); // not a multiple of the 16-row tile: exercises the tail
        let raw = make_quant_bytes(GgmlType::Q5K, rows, cols, &mut s);
        let wb = common::up(g, &raw);
        let gt = GpuTensor::new(GgmlType::Q5K, rows, cols, wb);
        for nt in [2usize, 4usize] {
            if !g.gemvn_argmax_supported(&gt, nt) { eprintln!("backend {}: fused argmax nt={nt} unsupported, skip", g.name()); continue; }
            let tiles = rows.div_ceil(16);
            let tile_pairs = g.alloc(nt * 2 * tiles * 4).unwrap();
            let out_pairs = g.alloc(nt * 2 * 4).unwrap();
            for zero in [false, true] {
                let x = if zero { vec![0f32; nt * cols] } else { rand(nt * cols, &mut s, 1.0) };
                let xb = common::up(g, &x);
                let yb = g.zeros::<f32>(nt * rows).unwrap();
                g.gemvn(&gt, xb.addr(), cols, yb.addr(), rows, nt).unwrap();
                let logits: Vec<f32> = common::down(g, &yb);
                assert!(g.gemvn_argmax(&gt, xb.addr(), cols, tile_pairs.addr(), out_pairs.addr(), nt).unwrap());
                let pairs: Vec<i32> = common::down(g, &out_pairs);
                assert_eq!(pairs.len(), 2 * nt);
                for t in 0..nt {
                    let row = &logits[t * rows..(t + 1) * rows];
                    let mut bi = 0usize;
                    for i in 1..rows {
                        if row[i] > row[bi] || (row[i] == row[bi] && i < bi) { bi = i; }
                    }
                    assert_eq!(pairs[2 * t + 1] as usize, bi, "argmax index mismatch nt={nt} row {t} zero={zero}");
                    assert_eq!(f32::from_bits(pairs[2 * t] as u32).to_bits(), row[bi].to_bits(),
                        "argmax value mismatch nt={nt} row {t} zero={zero}");
                    if zero { assert_eq!(bi, 0, "all-zero logits must pick the first index"); }
                }
            }
        }
    }
}

#[test]
fn verify4_conv_matches_split_and_snapshots() {
    for (name, gpu) in common::backends() {
        let g = &*gpu;
        let mut seed = 724;
        for ch in [2816, 2853] {
            let state = rand(3 * ch, &mut seed, 1.0);
            let input = rand(4 * ch, &mut seed, 2.0);
            let q = common::up(g, &input);
            let w = common::up(g, &rand(4 * ch, &mut seed, 0.7));
            let st = common::up(g, &state);
            let expected = common::up(g, &state);
            let prev = g.zeros::<f32>(3 * ch).unwrap();
            let saved = g.zeros::<f32>(4 * ch).unwrap();
            let y = g.zeros::<f32>(4 * ch).unwrap();
            let reference = g.zeros::<f32>(4 * ch).unwrap();
            let ran = g.nemo_conv_verify4([q.addr(), st.addr(), w.addr(), y.addr(), prev.addr(), saved.addr()], ch, 16).unwrap();
            if !ran { assert_ne!(name, "vulkan"); continue; }
            g.nemo_conv_chunk(q.addr(), expected.addr(), w.addr(), reference.addr(), ch, 4, 16).unwrap();
            g.nemo_conv_state(q.addr(), expected.addr(), ch, 4).unwrap();
            for (buf, want) in [(&y, common::down::<f32>(g, &reference)), (&st, common::down(g, &expected)),
                                (&prev, state), (&saved, input)] {
                let got = common::down::<f32>(g, buf);
                assert!(got.iter().map(|x| x.to_bits()).eq(want.iter().map(|x| x.to_bits())));
            }
        }
    }
}
#[test]
fn verify_restore_every_prefix() {
    for (_, gpu) in common::backends() {
        let g = &*gpu;
        let (ch, len) = (128, 512);
        let mut seed = 127;
        let rows = rand(19 * ch, &mut seed, 3.);
        let states = rand(16 * len, &mut seed, 2.);
        let prev = common::up(g, &rows[..3 * ch]);
        let qkv = common::up(g, &rows[3 * ch..]);
        let snapshots = common::up(g, &states);
        let conv = g.zeros::<f32>(3 * ch).unwrap();
        let state = g.zeros::<f32>(len).unwrap();
        for accepted in 1..=16 {
            g.batch(&mut || g.nemo_restore_prefix([&prev, &qkv, &snapshots], [&conv, &state],
                ch, len, accepted)).unwrap();
            assert_eq!(common::down::<f32>(g, &conv), rows[accepted * ch..(accepted + 3) * ch]);
            assert_eq!(common::down::<f32>(g, &state), states[(accepted - 1) * len..accepted * len]);
        }
    }
}

#[test]
fn verify2_scan_matches_split_and_snapshot() {
    for (name, gpu) in common::backends() {
        if name != "vulkan" { continue; }
        let g = &*gpu;
        let (h, dk, dv, r) = (24, 128, 64, 3);
        let ch = h * (dk + r * (dk + dv));
        let len = h * dk * dv;
        let mut seed = 127;
        let mut input = |n| common::up(g, &rand(n, &mut seed, 0.125));
        let (mixed, al, be, gt) = (input(2 * ch), input(2 * h), input(6 * h), input(2 * h * dv));
        let (dtb, a, norm) = (input(h), input(h), input(h * dv));
        let initial = rand(len, &mut seed, 0.25);
        let state = common::up(g, &initial);
        let out = g.zeros::<f32>(2 * h * dv).unwrap();
        let snap = g.zeros::<f32>(len).unwrap();
        let scan = |nt, snapshot| {
            let (scale, eps, min) = (1.0 / (dk as f32).sqrt(), 1e-5, Some(-0.2));
            if snapshot {
                g.nemo_gdp_scan_snap(mixed.addr(), al.addr(), be.addr(), gt.addr(), dtb.addr(), a.addr(), norm.addr(),
                    state.addr(), out.addr(), snap.addr(), h, dk, dv, r, nt, ch, scale, eps, min).unwrap();
            } else {
                g.nemo_gdp_scan(mixed.addr(), al.addr(), be.addr(), gt.addr(), dtb.addr(), a.addr(), norm.addr(),
                    state.addr(), out.addr(), h, dk, dv, r, nt, ch, scale, eps, min).unwrap();
            }
        };
        scan(1, false);
        let first = common::down::<f32>(g, &state);
        g.put(&initial, &state, 0).unwrap();
        scan(2, false);
        let last = common::down::<f32>(g, &state);
        let want = common::down::<f32>(g, &out);
        g.put(&initial, &state, 0).unwrap();
        scan(2, true);
        assert!(common::down::<f32>(g, &snap) == first);
        assert!(common::down::<f32>(g, &state) == last);
        assert!(common::down::<f32>(g, &out) == want);
        if std::env::var_os("STRATA_BENCH_VERIFY2").is_some() {
            for _ in 0..8 {
                let t = std::time::Instant::now();
                for _ in 0..512 { scan(2, true); }
                g.sync().unwrap();
                eprintln!("verify2 {:.2} us", t.elapsed().as_secs_f64() * 1e6 / 512.0);
            }
        }
    }
}
