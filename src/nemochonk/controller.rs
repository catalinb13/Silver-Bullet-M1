//! Online speculative controller for NemoChonk DFlash2.
//!
//! Two pieces:
//!  * `DfScorer` evaluates the small learned candidate-acceptance MLP exported by
//!    `examples/df_scorer_train.rs`, used to rank greedy DFlash2 candidates.
//!  * `DepthModel` is the Dinkelbach renewal-reward depth controller: it prices
//!    verification rows from online EMA samples (with a calibrated linear
//!    fallback) and chooses the verify width maximizing
//!    `E[committed tokens] - R * E[round time]` for a running rate `R`.

use anyhow::{Context, Result};
use serde_json::Value;

pub const SCORER_FEATURES: [&str; 16] = [
    "p_adj", "p_raw", "log_p_adj", "adj_minus_max", "raw_minus_max",
    "rank_adj", "rank_raw", "is_chosen", "slot_index", "cum_top_adj",
    "top_adj_prob", "adj_gain", "is_anchor", "is_prev_token", "ncand", "p_ratio",
];

#[derive(Clone)]
pub struct DfScorer {
    mean: Vec<f32>,
    std: Vec<f32>,
    w1: Vec<Vec<f32>>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: f32,
}

impl DfScorer {
    pub fn load(path: &str) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("read scorer {path}"))?;
        let v: Value = serde_json::from_str(&text).with_context(|| format!("parse scorer {path}"))?;
        let arr = |key: &str| -> Result<Vec<f32>> {
            v.get(key).and_then(Value::as_array)
                .with_context(|| format!("scorer missing {key}"))?
                .iter().map(|x| x.as_f64().map(|f| f as f32).context("scorer number")).collect()
        };
        let mean = arr("mean")?;
        let std = arr("std")?;
        let b1 = arr("b1")?;
        let w2 = arr("w2")?;
        let b2 = v.get("b2").and_then(Value::as_f64).context("scorer b2")? as f32;
        let w1 = v.get("w1").and_then(Value::as_array).context("scorer w1")?
            .iter().map(|row| row.as_array().context("scorer w1 row").and_then(|a| {
                a.iter().map(|x| x.as_f64().map(|f| f as f32).context("scorer w1 number")).collect::<Result<Vec<_>>>()
            })).collect::<Result<Vec<_>>>()?;
        if mean.len() != SCORER_FEATURES.len() || std.len() != SCORER_FEATURES.len()
            || b1.len() != w2.len() || w1.len() != b1.len()
            || w1.iter().any(|r| r.len() != SCORER_FEATURES.len())
        {
            anyhow::bail!("scorer {path} has unexpected dimensions");
        }
        Ok(Self { mean, std, w1, b1, w2, b2 })
    }

    pub fn prob(&self, x: &[f32; SCORER_FEATURES.len()]) -> f32 {
        let mut z2 = self.b2;
        for h in 0..self.w1.len() {
            let mut z1 = self.b1[h];
            for i in 0..x.len() {
                z1 += self.w1[h][i] * (x[i] - self.mean[i]) / self.std[i].max(1e-6);
            }
            z2 += self.w2[h] * z1.tanh();
        }
        1.0 / (1.0 + (-z2.clamp(-80.0, 80.0)).exp())
    }
}

/// Splash `VerifyBudget` exact Newton logistic calibration with separate greedy/sampled models,
/// per-row probability cap support (for shared lookup/tree budgets), and 8x8 Gaussian elimination
/// with backtracking line search.
#[derive(Clone)]
pub struct VerifyBudgetLabel {
    pub position: usize,
    pub feature: f64,
    pub accepted: bool,
    pub cap: f64,
}

#[derive(Clone)]
struct CalibrationModel {
    slope: f64,
    bias: [f64; 7],
    labels: std::collections::VecDeque<VerifyBudgetLabel>,
}

#[derive(Clone)]
struct Calibration {
    models: [CalibrationModel; 2],
    cycles: usize,
}

impl CalibrationModel {
    const PRIOR_SLOPE: f64 = 0.7;
    const PRIOR_BIAS: [f64; 7] = [0.0, -0.35, -0.8, -0.75, -0.75, -0.85, -0.45];
    const PRIOR_PREC_SLOPE: f64 = 50.0;
    const PRIOR_PREC_BIAS: f64 = 4.0;
    const MAX_LABELS: usize = 4096;

    fn new() -> Self {
        Self {
            slope: Self::PRIOR_SLOPE,
            bias: Self::PRIOR_BIAS,
            labels: Default::default(),
        }
    }

    fn prior_prec(i: usize) -> f64 {
        if i == 0 { Self::PRIOR_PREC_SLOPE } else { Self::PRIOR_PREC_BIAS }
    }

    fn prior_val(i: usize) -> f64 {
        if i == 0 { Self::PRIOR_SLOPE } else { Self::PRIOR_BIAS[i - 1] }
    }

    fn logit(p: f64) -> f64 {
        let q = p.clamp(1e-6, 1.0 - 1e-6);
        (q / (1.0 - q)).ln()
    }

    fn predict(&self, i: usize, x: f64) -> f64 {
        1.0 / (1.0 + (-self.slope * x - self.bias[i.min(6)]).exp())
    }

    fn capped(label: &VerifyBudgetLabel, z: f64) -> bool {
        label.cap < 1.0 && z > Self::logit(label.cap)
    }

    fn objective(&self, theta: &[f64; 8]) -> f64 {
        let mut val = 0.0;
        for label in &self.labels {
            let z = theta[0] * label.feature + theta[1 + label.position];
            if Self::capped(label, z) {
                let cap = label.cap.clamp(1e-6, 1.0 - 1e-6);
                val -= if label.accepted { cap.ln() } else { (1.0 - cap).ln() };
                continue;
            }
            let margin = if label.accepted { z } else { -z };
            val += if margin > 0.0 {
                (-margin).exp().ln_1p()
            } else {
                -margin + margin.exp().ln_1p()
            };
        }
        for (i, &t) in theta.iter().enumerate() {
            let d = t - Self::prior_val(i);
            val += 0.5 * Self::prior_prec(i) * d * d;
        }
        val
    }

    fn solve_8x8(mut h: [[f64; 8]; 8], mut g: [f64; 8]) -> [f64; 8] {
        for col in 0..8 {
            let mut pivot = col;
            for row in (col + 1)..8 {
                if h[row][col].abs() > h[pivot][col].abs() {
                    pivot = row;
                }
            }
            h.swap(col, pivot);
            g.swap(col, pivot);
            let piv = h[col][col];
            if piv.abs() < 1e-18 {
                continue;
            }
            for row in (col + 1)..8 {
                let factor = h[row][col] / piv;
                for k in col..8 {
                    h[row][k] -= factor * h[col][k];
                }
                g[row] -= factor * g[col];
            }
        }
        let mut x = [0.0; 8];
        for row in (0..8).rev() {
            let mut sum = g[row];
            for k in (row + 1)..8 {
                sum -= h[row][k] * x[k];
            }
            x[row] = if h[row][row].abs() > 1e-18 { sum / h[row][row] } else { 0.0 };
        }
        x
    }

    fn fit(&mut self) {
        if self.labels.is_empty() {
            return;
        }
        let mut theta = [
            self.slope,
            self.bias[0], self.bias[1], self.bias[2], self.bias[3],
            self.bias[4], self.bias[5], self.bias[6],
        ];
        let mut current = self.objective(&theta);
        for _ in 0..16 {
            let mut grad = [0.0; 8];
            let mut hess = [[0.0; 8]; 8];
            for label in &self.labels {
                let b = 1 + label.position;
                let z = theta[0] * label.feature + theta[b];
                if Self::capped(label, z) {
                    continue;
                }
                let p = 1.0 / (1.0 + (-z).exp());
                let res = p - if label.accepted { 1.0 } else { 0.0 };
                let w = p * (1.0 - p);
                grad[0] += res * label.feature;
                grad[b] += res;
                hess[0][0] += w * label.feature * label.feature;
                hess[0][b] += w * label.feature;
                hess[b][0] += w * label.feature;
                hess[b][b] += w;
            }
            for i in 0..8 {
                grad[i] += Self::prior_prec(i) * (theta[i] - Self::prior_val(i));
                hess[i][i] += Self::prior_prec(i);
            }
            let step = Self::solve_8x8(hess, grad);
            let mut next = theta;
            let mut value = current;
            let mut scale = 1.0;
            let mut moved = false;
            for _ in 0..30 {
                for i in 0..8 {
                    next[i] = theta[i] - scale * step[i];
                }
                value = self.objective(&next);
                if value <= current {
                    moved = true;
                    break;
                }
                scale *= 0.5;
            }
            if !moved {
                break;
            }
            let largest = (0..8).map(|i| (next[i] - theta[i]).abs()).fold(0.0, f64::max);
            theta = next;
            current = value;
            if largest < 1e-9 {
                break;
            }
        }
        self.slope = theta[0];
        self.bias.copy_from_slice(&theta[1..]);
    }
}

impl Calibration {
    fn new() -> Self {
        Self {
            models: [CalibrationModel::new(), CalibrationModel::new()],
            cycles: 0,
        }
    }

    fn feature(p: f32) -> f64 {
        CalibrationModel::logit(p as f64)
    }

    fn predict(&self, samples: bool, i: usize, x: f64) -> f64 {
        self.models[usize::from(samples)].predict(i, x)
    }

    fn observe(&mut self, samples: bool, labels: impl IntoIterator<Item = VerifyBudgetLabel>) {
        let m = &mut self.models[usize::from(samples)];
        for label in labels {
            if !label.feature.is_finite() || !(0.0..=1.0).contains(&label.cap) {
                continue;
            }
            if m.labels.len() == CalibrationModel::MAX_LABELS {
                m.labels.pop_front();
            }
            m.labels.push_back(label);
        }
        self.cycles += 1;
        if self.cycles % 64 == 0 {
            for model in &mut self.models {
                model.fit();
            }
        }
    }
}

/// Merge draft/tree and lookup chain survival chances in descending order, capped to `depth`.
#[allow(dead_code)]
pub fn merge_chances(tree: &[f32], chain: &[f32], depth: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(tree.len() + chain.len());
    let (mut i, mut j) = (0, 0);
    while out.len() < depth && (i < tree.len() || j < chain.len()) {
        let take_tree = match (tree.get(i), chain.get(j)) {
            (Some(&a), Some(&b)) => a >= b,
            (Some(_), None) => true,
            (None, Some(_)) => false,
            (None, None) => break,
        };
        if take_tree {
            out.push(tree[i]);
            i += 1;
        } else {
            out.push(chain[j]);
            j += 1;
        }
    }
    out
}

/// Renewal-reward Dinkelbach controller for verify depth.
#[derive(Clone)]
pub struct DepthModel {
    /// Linear verify cost fallback `v0 + v1 * rows` (ms).
    v0_ms: f32,
    v1_ms: f32,
    /// Context-length slope (ms per token of position).
    ctx_ms_per_tok: f32,
    /// Confidence calibration exponent applied to slot proposal probabilities.
    sharp: f32,
    calibration: Option<Calibration>,
    /// Per-row verify latency EMA; 0 means unsampled.
    verify_ema: [f32; 17],
    /// Running committed-token rate (tokens per ms).
    rate: f32,
    rounds: u32,
    /// EMA of chosen depth (observed).
    pub ema_chosen: f32,
    /// Last round fully accepted every drafted token.
    pub full_accept_streak: u8,
    /// Online suffix-copy reliability by matched order (16,12,8,6,4,3).
    suffix_q: [f32; 17],
    suffix_seen: [bool; 17],
    /// Shared suffix trust: a full suffix continuation match is strong evidence the generation is
    /// currently repeating a copied span, so it raises confidence for all orders until a miss.
    suffix_trust: f32,
    /// Number of suffix observations that did not match the full requested continuation.
    suffix_misses: u32,
}

impl DepthModel {
    pub fn from_env() -> Self {
        let f = |name: &str, default: f32| -> f32 {
            std::env::var(name).ok().and_then(|v| v.parse::<f32>().ok()).filter(|v| v.is_finite() && *v > 0.0).unwrap_or(default)
        };
        Self {
            // Measured target verify curve: ~27 ms at 2 rows, ~34 ms at 3, ~42 ms at 4
            // after the row-3 kernels. Unobserved row counts anchor to the nearest EMA
            // instead of relying on this linear fallback, so the controller learns the
            // local curve as it goes.
            v0_ms: f("STRATA_DFLASH_CTRL_V0_MS", 10.0),
            v1_ms: f("STRATA_DFLASH_CTRL_V1_MS", 8.0),
            ctx_ms_per_tok: std::env::var("STRATA_DFLASH_CTRL_CTX_MS")
                .ok().and_then(|v| v.parse::<f32>().ok()).filter(|v| *v >= 0.0).unwrap_or(0.0),
            sharp: f("STRATA_DFLASH_CTRL_SHARP", 1.40),
            calibration: (std::env::var("STRATA_DFLASH_CALIBRATE").as_deref() == Ok("1")).then(Calibration::new),
            verify_ema: [0.0; 17],
            rate: 1.0 / 35.0,
            rounds: 0,
            ema_chosen: 1.0,
            full_accept_streak: 0,
            suffix_q: [0.0; 17],
            suffix_seen: [false; 17],
            suffix_trust: 0.0,
            suffix_misses: 0,
        }
    }

    fn suffix_prior(order: usize) -> f32 {
        match order {
            16 | 12 => 0.90,
            8 => 0.75,
            6 => 0.60,
            4 => 0.45,
            _ => 0.35,
        }
    }

    pub fn suffix_reliability(&self, order: usize) -> f32 {
        let o = order.min(16);
        let per = if self.suffix_seen[o] { self.suffix_q[o] } else { Self::suffix_prior(o) };
        per.max(self.suffix_trust)
    }

    pub fn needs_suffix_probe(&self, order: usize) -> bool {
        self.suffix_reliability(order) < 0.92
    }

    pub fn suffix_cautious(&self) -> bool {
        self.suffix_misses > 0
    }

    /// Dinkelbach depth for a copied suffix chain. `order` is the matched prefix length reported by
    /// the suffix matcher; `q` is the online reliability estimate for that order unless an external
    /// probe supplies a per-round override.
    pub fn choose_suffix_depth(&self, order: usize, max_k: usize, draft_ms: f32, ctx_len: usize, overhead_ms: f32) -> usize {
        self.choose_suffix_depth_q(self.suffix_reliability(order), max_k, draft_ms, ctx_len, overhead_ms)
    }

    pub fn choose_suffix_depth_q(&self, q: f32, max_k: usize, draft_ms: f32, ctx_len: usize, overhead_ms: f32) -> usize {
        if max_k == 0 { return 0; }
        let p = q.clamp(1e-4, 0.999);
        let cost = |k: usize| -> f32 { draft_ms + self.verify_cost_ms(k + 1, ctx_len) + overhead_ms };
        let expected = |k: usize| -> f32 {
            let mut exp = 1.0f32;
            let mut cum = 1.0f32;
            for _ in 0..k { cum *= p; exp += cum; }
            exp
        };
        let mut best_inst = 0.0f32;
        for k in 1..=max_k {
            let r = expected(k) / cost(k).max(0.5);
            if r > best_inst { best_inst = r; }
        }
        let r_use = self.rate.min(best_inst);
        let mut best_k = 1usize;
        let mut best_val = f32::NEG_INFINITY;
        for k in 1..=max_k {
            let val = expected(k) - r_use * cost(k).max(0.5);
            if val > best_val { best_val = val; best_k = k; }
        }
        best_k
    }

    /// Update suffix reliability after a verified suffix round. `kept` is the number of tokens
    /// actually verified and `proposed` the full suffix draft length before depth pricing.
    pub fn observe_suffix(&mut self, order: usize, matched: usize, kept: usize, proposed: usize) {
        if kept == 0 || order == 0 { return; }
        let o = order.min(16);
        let prev = self.suffix_reliability(o);
        let all_kept = matched >= kept;
        let full = proposed > 0 && matched >= proposed;
        if full {
            self.suffix_q[o] = (0.80 * 1.0 + 0.20 * prev).min(0.99);
            self.suffix_trust = (0.20 * self.suffix_trust + 0.80 * 1.0).max(0.97);
            self.suffix_misses = 0;
        } else if all_kept {
            // Deliberate truncation: all verified tokens matched, so this is positive evidence, not
            // a miss. Do not lock the controller into permanent caution.
            let covered = (matched as f32 / proposed.max(1) as f32).clamp(0.0, 1.0);
            self.suffix_q[o] = (0.45 * prev + 0.55 * (0.5 + 0.5 * covered)).min(0.97);
            self.suffix_trust = self.suffix_trust.max(0.85);
            self.suffix_misses = self.suffix_misses.saturating_sub(1);
        } else {
            let frac = (matched as f32 / kept.max(1) as f32).clamp(0.0, 1.0);
            self.suffix_q[o] = 0.45 * prev + 0.55 * frac;
            self.suffix_misses = self.suffix_misses.saturating_add(1);
            if matched == 0 { self.suffix_trust *= 0.25; } else { self.suffix_trust *= 0.60; }
        }
        self.suffix_seen[o] = true;
    }

    pub fn verify_cost_ms(&self, rows: usize, ctx_len: usize) -> f32 {
        let known = self.verify_ema.get(rows).copied().filter(|&v| v > 0.0);
        let base = if let Some(v) = known {
            v
        } else if let Some((r0, c0)) = self.verify_ema.iter().enumerate()
            .filter(|&(r, &v)| r > 0 && v > 0.0)
            .min_by_key(|&(r, _)| r.abs_diff(rows))
            .map(|(r, &v)| (r, v))
        {
            // Anchor unseen widths to the nearest measured width; otherwise the old steep
            // linear fallback overprices rows 3+ and prevents the EMA from ever learning them.
            let delta = rows as f32 - r0 as f32;
            (c0 + self.v1_ms * delta).max(self.v0_ms)
        } else {
            self.v0_ms + self.v1_ms * rows as f32
        };
        base + ctx_len as f32 * self.ctx_ms_per_tok
    }

    pub fn rate_tok_per_ms(&self) -> f32 { self.rate }

    /// Width to request from the draft block before pricing candidates. Widening is gated on two
    /// fully-accepted rounds so low-acceptance streams keep paying the narrow draft cost.
    pub fn request_draft_k(&self, max_k: usize) -> usize {
        if max_k <= 1 { return max_k; }
        // Ramp the draft width instead of jumping straight to the full block; this keeps
        // draft cost low until the accepted chain justifies deeper proposals.
        match self.full_accept_streak {
            0 | 1 => 1,
            2 | 3 => max_k.min(2),
            4 | 5 => max_k.min(4),
            _ => max_k,
        }
    }

    fn acceptance(&self, samples: bool, i: usize, p: f32) -> f32 {
        match &self.calibration {
            Some(model) => model.predict(samples, i, Calibration::feature(p)) as f32,
            None => p.clamp(1e-6, 1.0).powf(self.sharp),
        }
    }

    pub fn observe_chain(&mut self, probs: &[f32], matched: usize) {
        self.observe_chain_mode(false, probs, matched);
    }

    pub fn observe_chain_mode(&mut self, samples: bool, probs: &[f32], matched: usize) {
        let Some(model) = &mut self.calibration else { return };
        // Rows after a rejection have the wrong prefix and supply no label.
        let labels = probs.iter().take(matched + 1).enumerate().filter_map(|(i, &p)| {
            if !(0.0..=1.0).contains(&p) {
                return None;
            }
            Some(VerifyBudgetLabel {
                position: i.min(6),
                feature: Calibration::feature(p),
                accepted: i < matched,
                cap: 1.0,
            })
        });
        model.observe(samples, labels);
    }

    /// Pick the number of draft tokens to keep for verification (`1..=probs.len()`).
    pub fn choose_depth(&self, probs: &[f32], draft_ms: f32, ctx_len: usize, overhead_ms: f32) -> usize {
        self.choose_depth_mode(false, probs, draft_ms, ctx_len, overhead_ms)
    }

    pub fn choose_depth_mode(&self, samples: bool, probs: &[f32], draft_ms: f32, ctx_len: usize, overhead_ms: f32) -> usize {
        let max_k = probs.len();
        if max_k == 0 { return 0; }
        let cost = |k: usize| -> f32 { draft_ms + self.verify_cost_ms(k + 1, ctx_len) + overhead_ms };
        let expected = |k: usize| -> f32 {
            let mut exp = 1.0f32;
            let mut cum = 1.0f32;
            for (i, &p) in probs.iter().take(k).enumerate() {
                cum *= self.acceptance(samples, i, p);
                exp += cum;
            }
            exp
        };
        // Cap the opportunity cost by this round's best instantaneous rate so a stale high EMA
        // does not collapse depth to 1 during brief low-confidence stretches.
        let mut best_inst = 0.0f32;
        for k in 1..=max_k {
            let r = expected(k) / cost(k).max(0.5);
            if r > best_inst { best_inst = r; }
        }
        let r_use = self.rate.min(best_inst);
        let mut best_k = 1usize;
        let mut best_val = f32::NEG_INFINITY;
        for k in 1..=max_k {
            let val = expected(k) - r_use * cost(k).max(0.5);
            if val > best_val { best_val = val; best_k = k; }
        }
        best_k
    }

    /// Update online latencies and rate from one completed round. `drafted` is the verified
    /// width actually committed to verification; `requested` is the wider draft block that
    /// was available before depth pricing.
    pub fn observe(&mut self, rows: usize, accepted: usize, ctx_len: f32, verify_total_ms: f32, round_ms: f32, drafted: usize, requested: usize) {
        if rows < self.verify_ema.len() && verify_total_ms > 0.0 {
            // The predictor adds the current context cost back at query time.
            let verify_total_ms = (verify_total_ms - ctx_len * self.ctx_ms_per_tok).max(0.001);
            let a = if self.rounds < 6 { 1.0 / (self.rounds as f32 + 1.0) } else { 0.12 };
            self.verify_ema[rows] = if self.verify_ema[rows] > 0.0 {
                (1.0 - a) * self.verify_ema[rows] + a * verify_total_ms
            } else { verify_total_ms };
        }
        let inst = (1.0 + accepted as f32) / round_ms.max(1e-3);
        if self.rounds < 6 { self.rate = inst; } else { self.rate = 0.88 * self.rate + 0.12 * inst; }
        self.rounds = self.rounds.saturating_add(1);
        self.ema_chosen = if self.rounds <= 1 { drafted as f32 } else { 0.88 * self.ema_chosen + 0.12 * drafted as f32 };
        if drafted > 0 && accepted >= drafted {
            if requested == 0 || drafted >= requested {
                self.full_accept_streak = self.full_accept_streak.saturating_add(1).min(8);
            } else {
                // Depth pricing deliberately kept less than the requested block; drop
                // back to the narrow request instead of paying for unused draft slots.
                self.full_accept_streak = 0;
            }
        } else { self.full_accept_streak = 0; }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calibration_stops_at_first_rejection() {
        let mut m = DepthModel::from_env();
        m.calibration = Some(Calibration::new());
        let before = m.acceptance(false, 0, 0.5);
        for _ in 0..64 { m.observe_chain(&[0.5; 3], 1); }
        assert!(m.acceptance(false, 0, 0.5) > before);
        assert!(m.acceptance(false, 1, 0.5) < before);
        // Sampled table stays independent from greedy observations.
        assert!((m.acceptance(true, 0, 0.5) - before).abs() < 1e-6);
        let model = m.calibration.unwrap();
        assert_eq!(model.models[0].labels.len(), 128);
        assert_eq!(model.models[0].bias[2], CalibrationModel::PRIOR_BIAS[2]);
        assert_eq!(model.models[1].labels.len(), 0);
    }

    #[test]
    fn calibration_learns_confidence_across_slots() {
        let mut m = DepthModel::from_env();
        m.calibration = Some(Calibration::new());
        for _ in 0..32 {
            m.observe_chain(&[0.95], 1);
            m.observe_chain(&[0.05], 0);
        }
        assert!(m.calibration.unwrap().models[0].slope > 0.7);
    }

    #[test]
    fn calibration_respects_cap_and_merge() {
        let mut model = CalibrationModel::new();
        for _ in 0..64 {
            model.labels.push_back(VerifyBudgetLabel {
                position: 0,
                feature: Calibration::feature(0.99),
                accepted: false,
                cap: 0.5,
            });
        }
        let before = model.predict(0, Calibration::feature(0.5));
        model.fit();
        // Capped labels above cap should not drag down the slope/intercept fit.
        assert!((model.predict(0, Calibration::feature(0.5)) - before).abs() < 1e-6);
        assert_eq!(merge_chances(&[0.9, 0.4], &[0.8, 0.7], 3), vec![0.9, 0.8, 0.7]);
    }

    #[test]
    fn context_cost_is_counted_once() {
        let mut m = DepthModel::from_env();
        m.ctx_ms_per_tok = 0.001;
        for _ in 0..10 { m.observe(2, 1, 10000.0, 35.0, 40.0, 1, 1); }
        assert!((m.verify_cost_ms(2, 10000) - 35.0).abs() < 0.001);
        assert!((m.verify_cost_ms(2, 20000) - 45.0).abs() < 0.001);
    }

    #[test]
    fn depth_controller_prefers_short_when_confident_low() {
        let m = DepthModel::from_env();
        let k = m.choose_depth(&[0.05, 0.05, 0.05], 7.0, 2048, 0.05);
        assert_eq!(k, 1);
    }

    #[test]
    fn suffix_controller_learns_full_match_and_truncates_failure() {
        let mut m = DepthModel::from_env();
        m.observe(2, 1, 0.0, 34.0, 80.0, 1, 1);
        m.observe_suffix(16, 15, 15, 15);
        assert!(m.suffix_reliability(16) > 0.9);
        // Shared trust lifts an unseen order after a full suffix match.
        assert!(m.suffix_reliability(6) > 0.9);
        let k = m.choose_suffix_depth(6, 15, 0.0, 2048, 0.1);
        assert!(k > 4, "k={k}");
        m.observe_suffix(4, 0, 15, 15);
        assert!(m.suffix_reliability(4) < 0.45);
        let k2 = m.choose_suffix_depth(4, 15, 0.0, 2048, 0.1);
        assert!(k2 < k, "k2={k2} k={k}");
        assert!(m.suffix_cautious());
        m.observe_suffix(4, 1, 1, 15); // deliberate truncation whose kept token matched
        assert!(!m.suffix_cautious());
        assert!(m.suffix_reliability(4) > 0.5);
    }

    #[test]
    fn depth_controller_extends_when_confident_high() {
        let m = DepthModel::from_env();
        let k = m.choose_depth(&[0.999, 0.999, 0.999], 7.0, 2048, 0.05);
        assert!(k >= 2, "k={k}");
    }

    #[test]
    fn request_draft_k_ramps_and_resets() {
        let mut m = DepthModel::from_env();
        assert_eq!(m.request_draft_k(7), 1);
        m.observe(2, 1, 0.0, 25.0, 30.0, 1, 1);
        assert_eq!(m.request_draft_k(7), 1);
        m.observe(2, 1, 0.0, 25.0, 30.0, 1, 1);
        assert_eq!(m.request_draft_k(7), 2);
        for _ in 0..4 { m.observe(2, 1, 0.0, 25.0, 30.0, 1, 1); }
        assert_eq!(m.request_draft_k(7), 7);
        m.observe(3, 1, 0.0, 27.0, 30.0, 2, 2);
        assert_eq!(m.request_draft_k(7), 1);
    }

    #[test]
    fn truncated_depth_does_not_ramp_requested_width() {
        let mut m = DepthModel::from_env();
        for _ in 0..4 { m.observe(2, 1, 0.0, 25.0, 30.0, 1, 1); }
        assert_eq!(m.request_draft_k(7), 4);
        // Requested 4, controller kept 1 and it matched: drop back to narrow.
        m.observe(2, 1, 0.0, 25.0, 30.0, 1, 4);
        assert_eq!(m.request_draft_k(7), 1);
        // Two accepted narrow rounds reopen width 2; full-width acceptances then ramp to 4.
        m.observe(2, 1, 0.0, 25.0, 30.0, 1, 1);
        assert_eq!(m.request_draft_k(7), 1);
        m.observe(2, 1, 0.0, 25.0, 30.0, 1, 1);
        assert_eq!(m.request_draft_k(7), 2);
        m.observe(3, 2, 0.0, 40.0, 45.0, 2, 2);
        assert_eq!(m.request_draft_k(7), 2);
        m.observe(3, 2, 0.0, 40.0, 45.0, 2, 2);
        assert_eq!(m.request_draft_k(7), 4);
    }

    #[test]
    fn verify_cost_anchors_unseen_rows_to_nearest_observation() {
        let mut m = DepthModel::from_env();
        m.observe(2, 0, 0.0, 25.0, 30.0, 1, 1);
        let c2 = m.verify_cost_ms(2, 0);
        let c3 = m.verify_cost_ms(3, 0);
        assert!((c2 - 25.0).abs() < 0.01, "c2={c2}");
        assert!(c3 > c2 && c3 - c2 < 15.0, "c2={c2} c3={c3}");
    }
}
