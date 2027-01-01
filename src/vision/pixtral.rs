//! Pixtral vision encoder + 2x2 patch merger + tanh-GELU adapter for NemoChonk Nano 95B-A7B
//! (`clip.projector_type = "pixtral"`).
//!
//! Graph follows Mistral's Pixtral / NemoChonk specification (also documented in Gufo's
//! `nemochonk_vision_encoder.hpp`, MIT):
//!   patch_conv (14x14, no bias) -> ln_pre (RMSNorm)
//!   -> n_layer blocks: RMSNorm -> QKV + 2D RoPE (row freqs on first half, col freqs on second)
//!      -> attention -> O -> residual -> RMSNorm -> SiLU-gated MLP -> residual
//!   -> pre_mm_projector_norm -> 2x2 unfold patch merger -> w_out(gelu_tanh(w_in(x)))
//!
//! Supports both standard llama.cpp `v.*` / `mm.*` GGUF tensor names and Unsloth Pixtral names.
use super::*;
use anyhow::{Result, ensure};

/// Number of image embedding tokens emitted for a `(w, h)` pixel image with `cell = patch * merge`.
#[allow(dead_code)]
pub(super) fn tokens(w: usize, h: usize, cell: usize) -> usize {
    h.div_ceil(cell) * w.div_ceil(cell)
}

/// Scale `(w, h)` down to fit within `max_side` (1540 for NemoChonk Pixtral) and align to `cell` (28 px).
pub(super) fn size(c: &ClipConfig, w: usize, h: usize) -> Result<(usize, usize)> {
    let cell = c.merge_align();
    ensure!(w > 0 && h > 0 && cell > 0, "invalid Pixtral image or cell dimensions");
    let max_side = if c.image_size > 0 { c.image_size.max(cell) } else { 1540 };
    let scale = (max_side as f64 / w.max(h) as f64).min(1.0);
    let fit = |v: usize| ((v as f64 * scale).round() as usize).max(cell).next_multiple_of(cell);
    let (mut ow, mut oh) = (fit(w), fit(h));
    let limit = (c.image_max_pixels / (cell * cell)).max(1);
    while (ow / cell) * (oh / cell) > limit && (ow > cell || oh > cell) {
        if ow >= oh && ow > cell { ow -= cell; }
        else if oh > cell { oh -= cell; }
        else { break; }
    }
    Ok((ow, oh))
}

pub(super) fn preprocess(c: &ClipConfig, img: &Rgb) -> Result<PreprocessedImage> {
    let (w, h) = size(c, img.width() as usize, img.height() as usize)?;
    let scaled = image::imageops::resize(img, w as u32, h as u32, image::imageops::FilterType::CatmullRom);
    PreprocessedImage::from_u8(w, h, scaled.as_raw(), c.image_mean, c.image_std)
}

fn unfold_2x2(x: &[f32], w: usize, h: usize, d: usize, m: usize) -> Vec<f32> {
    let (nx, ny) = (w.div_ceil(m), h.div_ceil(m));
    let mut out = vec![0.0f32; nx * ny * d * m * m];
    for y in 0..h {
        for col in 0..w {
            let dst = (y / m * nx + col / m) * (m * m * d) + (y % m * m + col % m) * d;
            let src = (y * w + col) * d;
            out[dst..dst + d].copy_from_slice(&x[src..src + d]);
        }
    }
    out
}

pub(super) fn encode(proj: &VisionProjector, img: &PreprocessedImage) -> Result<Vec<Vec<f32>>> {
    let model = &proj.model;
    let c = proj.cfg();
    let (p, d, hd, m, out) = (c.patch_size, c.n_embd, c.d_head, c.n_merge.max(1), c.projection_dim);
    ensure!(p > 0 && d > 0 && hd > 0 && hd % 4 == 0 && out > 0, "invalid Pixtral dimensions");
    let (w, h) = (img.width / p, img.height / p);
    let n = w * h;
    ensure!(
        n > 0 && w * p == img.width && h * p == img.height && img.rgb.len() == n * p * p * 3,
        "invalid Pixtral patch grid ({}x{}, patch {p})", img.width, img.height
    );

    let find = |candidates: &[&str]| -> Option<String> {
        candidates.iter().find(|&&name| model.has(name)).map(|&s| s.to_string())
    };
    let linear = |names: &[&str], x: &[f32], count: usize, width: usize, bias_names: &[&str]| -> Result<Vec<f32>> {
        let cols = x.len() / count;
        let wn = find(names).with_context(|| format!("pixtral: missing weight tensor (tried {names:?})"))?;
        let weight = model.tensor_as(&wn, Some(cols))?;
        ensure!(weight.rows == width, "{wn} has wrong row count {} (expected {width})", weight.rows);
        let mut y = vec![0.0f32; count * width];
        matmul(&weight, x, count, &mut y);
        if let Some(bn) = find(bias_names) {
            let b = model.tensor(&bn)?;
            ensure!(b.cols == width && b.rows == 1, "{bn} bias has wrong dimensions");
            add_bias_rows(&mut y, &b, width);
        }
        Ok(y)
    };
    let norm = |names: &[&str], x: &[f32]| -> Result<Vec<f32>> {
        let wn = find(names).with_context(|| format!("pixtral: missing norm tensor (tried {names:?})"))?;
        let weight = model.to_f32(&wn)?;
        ensure!(weight.len() == d, "{wn} has wrong width {} (expected {d})", weight.len());
        Ok(rms_norm_all(x, d, &weight, c.eps))
    };

    // Pack RGB patches in channel-first order `[3, p, p]`.
    let mut patches = vec![0.0f32; img.rgb.len()];
    for (i, rgb) in img.rgb.chunks_exact(3).enumerate() {
        let (px, py) = (i % img.width, i / img.width);
        let at = (py / p * w + px / p) * 3 * p * p + (py % p) * p + (px % p);
        for ch in 0..3 {
            patches[at + ch * p * p] = rgb[ch];
        }
    }

    let mut x = linear(
        &["v.patch_embd.weight"],
        &patches,
        n,
        d,
        &["v.patch_embd.bias"],
    )?;
    if find(&["v.pre_ln.weight"]).is_some() {
        x = norm(&["v.pre_ln.weight"], &x)?;
    }

    // 2D RoPE frequencies: row index on first half of pairs, column index on second half.
    let half_pair = hd / 4;
    let angles: Vec<(f32, f32)> = (0..n * hd / 2)
        .map(|i| {
            let (pos, k) = (i / (hd / 2), i % (hd / 2));
            let axis = if k < half_pair { pos / w } else { pos % w };
            let freq = c.rope_theta.powf(-((k % half_pair) as f32) / half_pair as f32);
            (axis as f32 * freq).sin_cos()
        })
        .collect();

    for il in 0..c.n_layer {
        let b = format!("v.blk.{il}");
        let xn = norm(&[&format!("{b}.ln1.weight")], &x)?;
        let (mut q, mut k, v) = if model.has(&format!("{b}.attn_qkv.weight")) {
            let qkv = linear(&[&format!("{b}.attn_qkv.weight")], &xn, n, 3 * d, &[&format!("{b}.attn_qkv.bias")])?;
            let (mut q, mut k, mut v) = (Vec::with_capacity(n * d), Vec::with_capacity(n * d), Vec::with_capacity(n * d));
            for r in qkv.chunks_exact(3 * d) {
                q.extend_from_slice(&r[..d]);
                k.extend_from_slice(&r[d..2 * d]);
                v.extend_from_slice(&r[2 * d..]);
            }
            (q, k, v)
        } else {
            let q = linear(&[&format!("{b}.attn_q.weight")], &xn, n, d, &[&format!("{b}.attn_q.bias")])?;
            let k = linear(&[&format!("{b}.attn_k.weight")], &xn, n, d, &[&format!("{b}.attn_k.bias")])?;
            let v = linear(&[&format!("{b}.attn_v.weight")], &xn, n, d, &[&format!("{b}.attn_v.bias")])?;
            (q, k, v)
        };
        for i in 0..n {
            for buf in [&mut q, &mut k] {
                for head in buf[i * d..(i + 1) * d].chunks_exact_mut(hd) {
                    for j in 0..hd / 2 {
                        let (s, cv) = angles[i * (hd / 2) + j];
                        let (a, bv) = (head[j], head[j + hd / 2]);
                        head[j] = a * cv - bv * s;
                        head[j + hd / 2] = bv * cv + a * s;
                    }
                }
            }
        }
        let att = attention(&q, &k, &v, n, c.n_head, hd, 1.0 / (hd as f32).sqrt());
        let delta = linear(&[&format!("{b}.attn_out.weight")], &att, n, d, &[&format!("{b}.attn_out.bias")])?;
        for (a, bv) in x.iter_mut().zip(delta) { *a += bv; }

        let xn = norm(&[&format!("{b}.ln2.weight")], &x)?;
        let mut gate = linear(&[&format!("{b}.ffn_gate.weight")], &xn, n, c.n_ff, &[&format!("{b}.ffn_gate.bias")])?;
        let up = linear(&[&format!("{b}.ffn_up.weight")], &xn, n, c.n_ff, &[&format!("{b}.ffn_up.bias")])?;
        gate.par_iter_mut().zip(up).for_each(|(g, u)| *g = ops::silu(*g) * u);
        let delta = linear(&[&format!("{b}.ffn_down.weight")], &gate, n, d, &[&format!("{b}.ffn_down.bias")])?;
        for (a, bv) in x.iter_mut().zip(delta) { *a += bv; }
    }

    if find(&["v.post_ln.weight", "mm.patch_merger.ln.weight"]).is_some() {
        x = norm(&["v.post_ln.weight", "mm.patch_merger.ln.weight"], &x)?;
    }
    let (nx, ny) = (w.div_ceil(m), h.div_ceil(m));
    let merged = unfold_2x2(&x, w, h, d, m);
    let projected = if model.has("mm.patch_merger.merging_layer.weight") {
        linear(&["mm.patch_merger.merging_layer.weight"], &merged, nx * ny, d, &[])?
    } else {
        merged
    };
    let mut hidden = linear(&["mm.0.weight", "mm.1.weight", "mm.input_projection.weight"], &projected, nx * ny, out, &["mm.0.bias", "mm.1.bias"])?;
    hidden.par_iter_mut().for_each(|v| *v = activate(FfnKind::Gelu, *v));
    let aligned = linear(&["mm.2.weight", "mm.output_projection.weight"], &hidden, nx * ny, out, &["mm.2.bias"])?;
    Ok(aligned.chunks_exact(out).map(<[f32]>::to_vec).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unfold_2x2_preserves_spatial_order_and_pads() {
        // 3x1 patches, d=2, m=2 -> 2x1 merged cells, each of length 8.
        let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let got = unfold_2x2(&x, 3, 1, 2, 2);
        assert_eq!(got, [1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 5.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(tokens(56, 84, 28), 6);
    }
}
