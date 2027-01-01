//! Coupled (Gumbel-max) sampling for exact speculative decoding at `temp > 0` (with or without `min_p`).
//!
//! At absolute token position `pos`, the selected token is:
//!   `argmax_{i in S} ((logit_i - max_logit) / temp + G(key, pos, i))`
//! where `S = { i : logit_i >= max_logit + temp * ln(min_p) }` (or the full vocab when `min_p <= 0`),
//! and `G` is a standard Gumbel variate derived from a bijective counter-based hash of `(key, pos, i)`.
//!
//! Properties:
//!  * Mathematically exact sample from `softmax(logits / temp)` restricted to `S`.
//!  * Deterministic function of `(seed_key, pos, logits)`: plain decode, DFlash2 chains, suffix copies,
//!    and verification trees emit the **exact same token sequence** for a given seed.
//!
//! Algorithm adapted from Gufo's `nemochonk_coupled.hpp` (MIT).

/// MurmurHash3 64-bit finalizer (a bijection on `u64`).
#[inline]
pub fn mix64(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    x ^= x >> 33;
    x = x.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    x ^= x >> 33;
    x
}

/// Expanded two-word request key for counter-based Gumbel generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoupledKey {
    pub a: u64,
    pub b: u64,
}

impl CoupledKey {
    #[inline]
    pub fn from_seed(seed: u64) -> Self {
        let a = mix64(seed ^ 0x9E37_79B9_7F4A_7C15);
        let b = mix64(a ^ 0xD1B5_4A32_D192_ED03);
        Self { a, b }
    }

    /// 64 deterministic pseudo-random bits for `(self, pos, token_id)`.
    #[inline]
    pub fn bits(self, pos: u32, token_id: u32) -> u64 {
        let c = ((pos as u64) << 32) | (token_id as u64);
        mix64(mix64(self.a.wrapping_add(c.wrapping_mul(0x9E37_79B9_7F4A_7C15))) ^ self.b)
    }

    /// Standard Gumbel variate `-ln(-ln(u))` with `u` strictly in `(0, 1)` from the top 23 bits.
    #[inline]
    pub fn gumbel(self, pos: u32, token_id: u32) -> f32 {
        let j = (self.bits(pos, token_id) >> 41) as u32;
        let u = (j as f32 + 0.5) * (1.0 / 8_388_608.0);
        -(-u.ln()).ln()
    }
}

/// Exact coupled Gumbel-max pick over a pre-filtered candidate list `(token_id, logit)`
/// that already contains every token with `logit >= max_logit + temp * ln(min_p)` (e.g. from
/// `read_verify_minp_auto`). Ties break by lower token ID.
pub fn pick_candidates(key: CoupledKey, pos: u32, temp: f32, cands: &[(u32, f32)]) -> Option<u32> {
    pick_candidates_ban(key, pos, temp, cands, None)
}

pub fn pick_candidates_ban(key: CoupledKey, pos: u32, temp: f32, cands: &[(u32, f32)], ban: Option<u32>) -> Option<u32> {
    if cands.is_empty() || !temp.is_finite() || temp <= 0.0 {
        return None;
    }
    let max_logit = cands
        .iter()
        .filter(|&&(id, _)| ban != Some(id))
        .map(|&(_, v)| v)
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if !max_logit.is_finite() {
        return None;
    }
    let inv_t = 1.0 / temp;
    let mut best_id = u32::MAX;
    let mut best_score = f32::NEG_INFINITY;
    for &(id, logit) in cands {
        if ban == Some(id) || !logit.is_finite() {
            continue;
        }
        let score = (logit - max_logit) * inv_t + key.gumbel(pos, id);
        if score > best_score || (score == best_score && id < best_id) {
            best_score = score;
            best_id = id;
        }
    }
    (best_id != u32::MAX).then_some(best_id)
}

/// Exact coupled Gumbel-max pick over a full logits vector with optional `min_p > 0` filter.
/// Ties break by lower token ID.
pub fn pick_full(key: CoupledKey, pos: u32, temp: f32, min_p: f32, logits: &[f32]) -> Option<u32> {
    pick_full_ban(key, pos, temp, min_p, logits, None)
}

pub fn pick_full_ban(key: CoupledKey, pos: u32, temp: f32, min_p: f32, logits: &[f32], ban: Option<u32>) -> Option<u32> {
    if logits.is_empty() || !temp.is_finite() || temp <= 0.0 {
        return None;
    }
    let max_logit = logits
        .iter()
        .enumerate()
        .filter(|&(i, _)| ban != Some(i as u32))
        .map(|(_, &v)| v)
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if !max_logit.is_finite() {
        return None;
    }
    let cutoff = if min_p > 0.0 && min_p.is_finite() {
        max_logit + temp * min_p.ln()
    } else {
        f32::NEG_INFINITY
    };
    let inv_t = 1.0 / temp;
    let mut best_id = u32::MAX;
    let mut best_score = f32::NEG_INFINITY;
    for (i, &logit) in logits.iter().enumerate() {
        let id = i as u32;
        if ban == Some(id) || !logit.is_finite() || logit < cutoff {
            continue;
        }
        let score = (logit - max_logit) * inv_t + key.gumbel(pos, id);
        if score > best_score || (score == best_score && id < best_id) {
            best_score = score;
            best_id = id;
        }
    }
    (best_id != u32::MAX).then_some(best_id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_and_filtered_match_identically() {
        let logits = vec![-2.0, 0.5, 1.8, 1.2, -5.0, 0.9, 1.8, -1.0];
        let temp = 1.0f32;
        let min_p = 0.05f32;
        let max_l = 1.8f32;
        let cutoff = max_l + temp * min_p.ln();
        let cands: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .filter(|&(_, &v)| v >= cutoff)
            .map(|(i, &v)| (i as u32, v))
            .collect();
        for seed in 0..32u64 {
            let key = CoupledKey::from_seed(seed);
            for pos in [0u32, 1, 7, 1024] {
                assert_eq!(
                    pick_full(key, pos, temp, min_p, &logits),
                    pick_candidates(key, pos, temp, &cands),
                    "seed={seed} pos={pos}"
                );
            }
        }
    }

    #[test]
    fn distribution_matches_tempered_softmax() {
        let logits = vec![0.0f32, 1.0, 2.0, -0.5];
        let temp = 1.0f32;
        let max_l = 2.0f32;
        let exps: Vec<f64> = logits.iter().map(|&v| ((v - max_l) / temp).exp() as f64).collect();
        let z: f64 = exps.iter().sum();
        let want: Vec<f64> = exps.iter().map(|e| e / z).collect();
        let trials = 40_000usize;
        let mut counts = vec![0usize; logits.len()];
        let key = CoupledKey::from_seed(0xC0FF_EE42);
        for pos in 0..trials {
            let p = pick_full(key, pos as u32, temp, 0.0, &logits).unwrap() as usize;
            counts[p] += 1;
        }
        for i in 0..logits.len() {
            let got = counts[i] as f64 / trials as f64;
            assert!((got - want[i]).abs() < 0.015, "tok {i}: got={got:.4} want={:.4}", want[i]);
        }
    }

    #[test]
    fn gumbel_is_always_finite() {
        let key = CoupledKey::from_seed(12345);
        for pos in 0..1024u32 {
            let g = key.gumbel(pos, pos * 17 + 3);
            assert!(g.is_finite(), "non-finite gumbel at {pos}: {g}");
        }
    }
}
