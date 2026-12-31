//! Train a small candidate-acceptance scorer on NemoChonk DFlash2 JSONL traces.
//!
//! This is the pure-Rust (no PyTorch) Option-1 scorer: features come from the
//! recorded DFlash2 slot candidates and target argmax labels; the model is a
//! one-hidden-layer MLP trained with Adam and exported as JSON so the engine can
//! evaluate it with a few dot products.
//!
//! Usage:
//!   forge run --release --example df_scorer_train -- \
//!       /tmp/df_tr_*.jsonl --out tools/df_scorer.json --hidden 32 --epochs 80

use serde_json::{json, Value};
use std::collections::HashMap;

const FEATURE_NAMES: [&str; 16] = [
    "p_adj", "p_raw", "log_p_adj", "adj_minus_max", "raw_minus_max",
    "rank_adj", "rank_raw", "is_chosen", "slot_index", "cum_top_adj",
    "top_adj_prob", "adj_gain", "is_anchor", "is_prev_token", "ncand", "p_ratio",
];
const NF: usize = 16;

fn softmax(xs: &[f32]) -> Vec<f32> {
    if xs.is_empty() { return Vec::new(); }
    let m = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut v: Vec<f32> = xs.iter().map(|&x| (x - m).exp()).collect();
    let s: f32 = v.iter().sum();
    let inv = if s > 1e-20 { 1.0 / s } else { 0.0 };
    for x in &mut v { *x *= inv; }
    v
}

#[derive(Clone)]
struct Sample { x: [f32; NF], y: f32, group: usize, cand: u32, slot_has_target: bool }

struct Prng(u64);
impl Prng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        self.0 = x;
        x
    }
    fn f32(&mut self) -> f32 { (self.next() >> 40) as f32 / (1u64 << 24) as f32 }
}

fn load_traces(paths: &[String]) -> (Vec<Sample>, HashMap<usize, (u32, Vec<u32>, u32)>) {
    let mut samples = Vec::new();
    let mut meta: HashMap<usize, (u32, Vec<u32>, u32)> = HashMap::new();
    let mut group = 0usize;
    for path in paths {
        let text = match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) => { eprintln!("skip {path}: {e}"); continue; }
        };
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() { continue; }
            let rec: Value = match serde_json::from_str(line) { Ok(v) => v, Err(_) => continue };
            if rec.get("event").and_then(Value::as_str) != Some("round") { continue; }
            let Some(target) = rec.get("target_top1").and_then(Value::as_array) else { continue };
            let target: Vec<u32> = target.iter().filter_map(|v| v.as_u64().map(|x| x as u32)).collect();
            let anchor = rec.get("anchor").and_then(Value::as_u64).unwrap_or(0) as u32;
            let draft: Vec<u32> = rec.get("draft").and_then(Value::as_array)
                .map(|a| a.iter().filter_map(|v| v.as_u64().map(|x| x as u32)).collect()).unwrap_or_default();
            let slots = rec.get("slots").and_then(Value::as_array).cloned().unwrap_or_default();
            let n_slots = draft.len().min(slots.len());
            if n_slots == 0 { continue; }
            let mut cum_top = 1.0f32;
            for i in 0..n_slots {
                let Some(cands_v) = slots[i].get("cands").and_then(Value::as_array) else { break };
                let mut ids = Vec::new();
                let mut adj = Vec::new();
                let mut raw = Vec::new();
                for c in cands_v {
                    let Some(a) = c.as_array() else { continue };
                    if a.len() < 2 { continue; }
                    ids.push(a[0].as_u64().unwrap_or(0) as u32);
                    adj.push(a[1].as_f64().unwrap_or(0.0) as f32);
                    raw.push(a.get(2).and_then(Value::as_f64).unwrap_or(a[1].as_f64().unwrap_or(0.0)) as f32);
                }
                if ids.is_empty() { continue; }
                let chosen = slots[i].get("chosen").and_then(Value::as_u64).unwrap_or(ids[0] as u64) as u32;
                let p_adj = softmax(&adj);
                let p_raw = softmax(&raw);
                let max_adj = adj.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let max_raw = raw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut order_adj: Vec<usize> = (0..ids.len()).collect();
                order_adj.sort_by(|&a, &b| adj[b].total_cmp(&adj[a]));
                let mut order_raw: Vec<usize> = (0..ids.len()).collect();
                order_raw.sort_by(|&a, &b| raw[b].total_cmp(&raw[a]));
                let mut rank_adj = vec![0usize; ids.len()];
                let mut rank_raw = vec![0usize; ids.len()];
                for (r, &j) in order_adj.iter().enumerate() { rank_adj[j] = r; }
                for (r, &j) in order_raw.iter().enumerate() { rank_raw[j] = r; }
                let top_adj = p_adj[order_adj[0]].max(1e-9);
                let tgt = target.get(i).copied();
                let slot_has_target = tgt.is_some_and(|t| ids.contains(&t));
                let prev = if i == 0 { anchor } else { draft[i - 1] };
                let denom_rank = (ids.len().saturating_sub(1)).max(1) as f32;
                for j in 0..ids.len() {
                    let is_target = tgt == Some(ids[j]);
                    let x = [
                        p_adj[j],
                        p_raw[j],
                        p_adj[j].max(1e-9).ln(),
                        (adj[j] - max_adj).clamp(-60.0, 0.0),
                        (raw[j] - max_raw).clamp(-60.0, 0.0),
                        rank_adj[j] as f32 / denom_rank,
                        rank_raw[j] as f32 / denom_rank,
                        f32::from(ids[j] == chosen),
                        i as f32 / 15.0,
                        cum_top,
                        top_adj,
                        (adj[j] - raw[j]).clamp(-60.0, 60.0),
                        f32::from(ids[j] == anchor),
                        f32::from(ids[j] == prev),
                        ids.len() as f32 / 32.0,
                        (p_adj[j] / top_adj).min(1e6),
                    ];
                    samples.push(Sample { x, y: f32::from(is_target), group, cand: ids[j], slot_has_target });
                }
                meta.insert(group, (i as u32, ids.clone(), tgt.unwrap_or(u32::MAX)));
                cum_top *= top_adj;
                group += 1;
            }
        }
    }
    (samples, meta)
}

fn auc(scores: &[f32], labels: &[f32]) -> f64 {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]));
    let mut rank = vec![0f64; scores.len()];
    let mut i = 0usize;
    while i < idx.len() {
        let mut j = i + 1;
        while j < idx.len() && scores[idx[j]] == scores[idx[i]] { j += 1; }
        let avg = (i + j + 1) as f64 / 2.0;
        for k in i..j { rank[idx[k]] = avg; }
        i = j;
    }
    let (mut npos, mut sum_pos) = (0f64, 0f64);
    for k in 0..scores.len() {
        if labels[k] > 0.5 { npos += 1.0; sum_pos += rank[k]; }
    }
    let nneg = scores.len() as f64 - npos;
    if npos == 0.0 || nneg == 0.0 { return 0.5; }
    (sum_pos - npos * (npos + 1.0) / 2.0) / (npos * nneg)
}

fn logloss(p: f32, y: f32) -> f64 {
    let p = p.clamp(1e-7, 1.0 - 1e-7) as f64;
    let y = y as f64;
    -(y * p.ln() + (1.0 - y) * (1.0 - p).ln())
}

struct Mlp {
    mean: Vec<f32>,
    std: Vec<f32>,
    w1: Vec<Vec<f32>>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: f32,
}

impl Mlp {
    fn new(hidden: usize, mean: Vec<f32>, std: Vec<f32>, rng: &mut Prng) -> Self {
        let w1 = (0..hidden).map(|_| (0..NF).map(|_| (rng.f32() * 2.0 - 1.0) * (1.0 / NF as f32).sqrt() * 1.7).collect()).collect();
        let w2 = (0..hidden).map(|_| (rng.f32() * 2.0 - 1.0) * (1.0 / hidden as f32).sqrt() * 1.7).collect();
        Self { mean, std, w1, b1: vec![0.0; hidden], w2, b2: 0.0 }
    }
    fn norm_x(&self, x: &[f32; NF]) -> Vec<f32> {
        (0..NF).map(|i| (x[i] - self.mean[i]) / self.std[i].max(1e-6)).collect()
    }
    fn predict(&self, x: &[f32; NF]) -> f32 {
        let xn = self.norm_x(x);
        let hidden = self.w1.len();
        let mut z2 = self.b2;
        for h in 0..hidden {
            let mut z1 = self.b1[h];
            for i in 0..NF { z1 += self.w1[h][i] * xn[i]; }
            z2 += self.w2[h] * z1.tanh();
        }
        1.0 / (1.0 + (-z2.clamp(-80.0, 80.0)).exp())
    }
}

fn train(mlp: &mut Mlp, train_s: &[&Sample], hidden: usize, epochs: usize, lr: f32, l2: f32, rng: &mut Prng) -> f64 {
    let mut mw1 = vec![vec![0f32; NF]; hidden];
    let mut vw1 = vec![vec![0f32; NF]; hidden];
    let mut mb1 = vec![0f32; hidden];
    let mut vb1 = vec![0f32; hidden];
    let mut mw2 = vec![0f32; hidden];
    let mut vw2 = vec![0f32; hidden];
    let (mut mb2, mut vb2) = (0f32, 0f32);
    let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
    let mut last_loss = 0.0f64;
    let batch = 256usize;
    let mut order: Vec<usize> = (0..train_s.len()).collect();
    let mut t = 0u32;
    for ep in 0..epochs {
        for i in (1..order.len()).rev() {
            let j = (rng.next() as usize) % (i + 1);
            order.swap(i, j);
        }
        let lr_ep = lr * (0.5 * (1.0 + (std::f32::consts::PI * ep as f32 / epochs as f32).cos())).max(0.05);
        for chunk in order.chunks(batch) {
            let mut gw1 = vec![vec![0f32; NF]; hidden];
            let mut gb1 = vec![0f32; hidden];
            let mut gw2 = vec![0f32; hidden];
            let (mut gb2, mut loss_chunk) = (0f32, 0.0f64);
            let inv = 1.0 / chunk.len() as f32;
            for &si in chunk {
                let s = train_s[si];
                let xn = mlp.norm_x(&s.x);
                let mut a1 = vec![0f32; hidden];
                let mut z2 = mlp.b2;
                for h in 0..hidden {
                    let mut z1 = mlp.b1[h];
                    for i in 0..NF { z1 += mlp.w1[h][i] * xn[i]; }
                    a1[h] = z1.tanh();
                    z2 += mlp.w2[h] * a1[h];
                }
                let p = 1.0 / (1.0 + (-z2.clamp(-80.0, 80.0)).exp());
                loss_chunk += logloss(p, s.y);
                let gz2 = (p - s.y) * inv;
                gb2 += gz2;
                for h in 0..hidden {
                    gw2[h] += gz2 * a1[h];
                    let gz1 = gz2 * mlp.w2[h] * (1.0 - a1[h] * a1[h]);
                    gb1[h] += gz1;
                    for i in 0..NF { gw1[h][i] += gz1 * xn[i]; }
                }
            }
            t += 1;
            let bc1 = 1.0 - b1.powi(t as i32);
            let bc2 = 1.0 - b2.powi(t as i32);
            for h in 0..hidden {
                for i in 0..NF {
                    let g = gw1[h][i] + l2 * mlp.w1[h][i];
                    mw1[h][i] = b1 * mw1[h][i] + (1.0 - b1) * g;
                    vw1[h][i] = b2 * vw1[h][i] + (1.0 - b2) * g * g;
                    mlp.w1[h][i] -= lr_ep * (mw1[h][i] / bc1) / ((vw1[h][i] / bc2).sqrt() + eps);
                }
                let g = gb1[h];
                mb1[h] = b1 * mb1[h] + (1.0 - b1) * g;
                vb1[h] = b2 * vb1[h] + (1.0 - b2) * g * g;
                mlp.b1[h] -= lr_ep * (mb1[h] / bc1) / ((vb1[h] / bc2).sqrt() + eps);
                let g = gw2[h] + l2 * mlp.w2[h];
                mw2[h] = b1 * mw2[h] + (1.0 - b1) * g;
                vw2[h] = b2 * vw2[h] + (1.0 - b2) * g * g;
                mlp.w2[h] -= lr_ep * (mw2[h] / bc1) / ((vw2[h] / bc2).sqrt() + eps);
            }
            mb2 = b1 * mb2 + (1.0 - b1) * gb2;
            vb2 = b2 * vb2 + (1.0 - b2) * gb2 * gb2;
            mlp.b2 -= lr_ep * (mb2 / bc1) / ((vb2 / bc2).sqrt() + eps);
            let _ = loss_chunk;
        }
        if ep + 1 == epochs || (ep + 1) % 20 == 0 {
            let mut total = 0.0f64;
            for s in train_s { total += logloss(mlp.predict(&s.x), s.y); }
            last_loss = total / train_s.len() as f64;
        }
    }
    last_loss
}

fn group_slot_acc(samples: &[&Sample], meta: &HashMap<usize, (u32, Vec<u32>, u32)>, model: Option<&Mlp>) -> (f64, usize) {
    // group samples by (group) and pick the candidate with max baseline raw score or model probability
    let mut by_group: HashMap<usize, Vec<&Sample>> = HashMap::new();
    for s in samples { by_group.entry(s.group).or_default().push(*s); }
    let mut correct = 0usize;
    let mut total = 0usize;
    for (g, ss) in by_group {
        let Some((_slot, _ids, tgt)) = meta.get(&g) else { continue };
        if *tgt == u32::MAX { continue; }
        let s0 = ss[0];
        if !s0.slot_has_target { continue; }
        total += 1;
        let pick = if let Some(m) = model {
            ss.iter().max_by(|a, b| m.predict(&a.x).total_cmp(&m.predict(&b.x))).map(|s| s.cand)
        } else {
            // baseline: argmax raw/adjusted score = rank_adj 0 (feature 5)
            ss.iter().min_by(|a, b| a.x[5].total_cmp(&b.x[5])).map(|s| s.cand)
        };
        if pick == Some(*tgt) { correct += 1; }
    }
    (if total > 0 { correct as f64 / total as f64 } else { 0.0 }, total)
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut paths = Vec::new();
    let mut out = "tools/df_scorer.json".to_string();
    let mut hidden = 32usize;
    let mut epochs = 80usize;
    let mut lr = 0.02f32;
    let mut l2 = 0.0f32;
    let mut eval_paths: Vec<String> = Vec::new();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--out" => out = args.next().unwrap_or(out),
            "--hidden" => hidden = args.next().and_then(|v| v.parse().ok()).unwrap_or(hidden),
            "--epochs" => epochs = args.next().and_then(|v| v.parse().ok()).unwrap_or(epochs),
            "--lr" => lr = args.next().and_then(|v| v.parse().ok()).unwrap_or(lr),
            "--l2" => l2 = args.next().and_then(|v| v.parse().ok()).unwrap_or(l2),
            "--eval" => { if let Some(p) = args.next() { eval_paths.push(p); } }
            _ => paths.push(a),
        }
    }
    if paths.is_empty() { eprintln!("usage: df_scorer_train TRACE.jsonl... [--out FILE] [--hidden N] [--epochs N]"); std::process::exit(2); }
    let (samples, meta) = load_traces(&paths);
    if samples.is_empty() { eprintln!("no samples with target_top1 labels"); std::process::exit(2); }
    let mut train_idx = Vec::new();
    let mut val_idx = Vec::new();
    for (i, s) in samples.iter().enumerate() {
        // hash group -> validation every 5th slot-group (by file-order group id)
        if s.group % 5 == 0 { val_idx.push(i); } else { train_idx.push(i); }
    }
    let train_s: Vec<&Sample> = train_idx.iter().map(|&i| &samples[i]).collect();
    let val_s: Vec<&Sample> = val_idx.iter().map(|&i| &samples[i]).collect();
    // standardizer on train
    let mut mean = vec![0f32; NF];
    for s in &train_s { for i in 0..NF { mean[i] += s.x[i]; } }
    for m in &mut mean { *m /= train_s.len() as f32; }
    let mut std = vec![0f32; NF];
    for s in &train_s { for i in 0..NF { std[i] += (s.x[i] - mean[i]).powi(2); } }
    for v in &mut std { *v = (*v / train_s.len() as f32).sqrt().max(1e-6); }
    let mut rng = Prng(0x9E3779B97F4A7C15);
    let mut mlp = Mlp::new(hidden, mean, std, &mut rng);
    let train_loss = train(&mut mlp, &train_s, hidden, epochs, lr, l2, &mut rng);

    // evaluation
    let bin_eval = |set: &[&Sample]| -> (f64, f64, f64, f64) {
        let mut model_scores = Vec::with_capacity(set.len());
        let mut base_scores = Vec::with_capacity(set.len());
        let mut labels = Vec::with_capacity(set.len());
        let mut ml = 0.0f64;
        let mut bl = 0.0f64;
        for s in set {
            let p = mlp.predict(&s.x);
            model_scores.push(p);
            base_scores.push(s.x[0]);
            labels.push(s.y);
            ml += logloss(p, s.y);
            bl += logloss(s.x[0], s.y);
        }
        let n = set.len().max(1) as f64;
        (ml / n, bl / n, auc(&model_scores, &labels), auc(&base_scores, &labels))
    };
    let (val_ml, val_bl, val_auc_m, val_auc_b) = bin_eval(&val_s);
    let (tr_ml, tr_bl, tr_auc_m, tr_auc_b) = bin_eval(&train_s);
    let (val_acc_m, val_slots) = group_slot_acc(&val_s, &meta, Some(&mlp));
    let (val_acc_b, _) = group_slot_acc(&val_s, &meta, None);
    // calibration bins
    let mut bins = vec![(0usize, 0f64, 0f64); 10];
    for s in &val_s {
        let p = mlp.predict(&s.x) as f64;
        let b = ((p * 10.0).floor() as usize).min(9);
        bins[b].0 += 1; bins[b].1 += p; bins[b].2 += s.y as f64;
    }
    println!("samples train={} val={} slots_val={}", train_s.len(), val_s.len(), val_slots);
    println!("train: model logloss={tr_ml:.5} base={tr_bl:.5} auc model={tr_auc_m:.4} base={tr_auc_b:.4} (final loss {train_loss:.5})");
    println!("val:   model logloss={val_ml:.5} base={val_bl:.5} auc model={val_auc_m:.4} base={val_auc_b:.4}");
    println!("val slot top1 accuracy: model={val_acc_m:.4} baseline={val_acc_b:.4}");
    println!("calibration (val): bin n pred obs");
    for (bi, (n, sp, sy)) in bins.iter().enumerate() {
        if *n > 0 { println!("  {:2} {:6} {:.4} {:.4}", bi, n, sp / *n as f64, sy / *n as f64); }
    }
    if !eval_paths.is_empty() {
        let (eval_samples, eval_meta) = load_traces(&eval_paths);
        let eval_s: Vec<&Sample> = eval_samples.iter().collect();
        let (em, eb, eam, eab) = bin_eval(&eval_s);
        let (ea_m, e_slots) = group_slot_acc(&eval_s, &eval_meta, Some(&mlp));
        let (ea_b, _) = group_slot_acc(&eval_s, &eval_meta, None);
        println!("eval:  n={} model logloss={em:.5} base={eb:.5} auc model={eam:.4} base={eab:.4}", eval_s.len());
        println!("eval slot top1 accuracy: model={ea_m:.4} baseline={ea_b:.4} (slots={e_slots})");
    }
    let out_json = json!({
        "version": 1,
        "features": FEATURE_NAMES,
        "input_dim": NF,
        "hidden": hidden,
        "mean": mlp.mean,
        "std": mlp.std,
        "w1": mlp.w1,
        "b1": mlp.b1,
        "w2": mlp.w2,
        "b2": mlp.b2,
        "val": {"logloss": val_ml, "base_logloss": val_bl, "auc": val_auc_m, "base_auc": val_auc_b,
                 "top1": val_acc_m, "base_top1": val_acc_b},
    });
    if let Err(e) = std::fs::write(&out, serde_json::to_string_pretty(&out_json).unwrap()) {
        eprintln!("write {out}: {e}");
        std::process::exit(1);
    }
    println!("wrote {out}");
}
