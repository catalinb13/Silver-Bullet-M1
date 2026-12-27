//! Train and evaluate the small recurrent proposer for the DFlash predictability test.
//! Usage: proposer_train DATA [--vocab N] [--hidden N] [--epochs N] [--batch N] [--context N]
//!                            [--lr F] [--emb-lr F] [--seed N]
//!
//! The proposer ingests the five target tap rows once through a learned linear compressor, then runs
//! three recurrent steps consuming its own predicted token embedding. Output is a small learned candidate
//! vocabulary plus copy candidates from the prefix (with repeated-span features); no full lm_head sweep.
use anyhow::{Context, ensure};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::time::Instant;

const TAPS: usize = 5;
const N_EMBD: usize = 3072;
const EDIM: usize = 16;
const STEP_DIM: usize = 3;
const IN: usize = EDIM + STEP_DIM;
const FFEAT: usize = 4;
const N_VOCAB_ALL: usize = 262_144;

#[derive(Clone)]
struct Source {
    split: u8,
    #[allow(dead_code)]
    id: String,
    #[allow(dead_code)]
    kind: u8,
    anchor_start: usize,
    tokens: Vec<u32>,
    feats: Vec<f32>,
}

struct Window {
    src: usize,
    split: u8,
    anchor_pos: usize,
    labels: [u32; 3],
}

struct Cfg {
    vocab_size: usize,
    hidden: usize,
    context: usize,
    epochs: usize,
    batch: usize,
    lr: f32,
    emb_lr: f32,
    wd: f32,
    tap_dim: usize,
    seed: u64,
    label_weight: u32,
    use_features: bool,
    use_copy: bool,
    grad_check: bool,
}

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self { Rng(seed.max(1)) }
    fn next_u64(&mut self) -> u64 {
        let mut z = self.0.wrapping_add(0x9e3779b97f4a7c15);
        self.0 = z;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn f32(&mut self) -> f32 { ((self.next_u64() >> 40) as f32) / (1u64 << 24) as f32 }
    fn uniform(&mut self, a: f32, b: f32) -> f32 { a + (b - a) * self.f32() }
    fn shuffle(&mut self, a: &mut [usize]) {
        for i in (1..a.len()).rev() {
            let j = (self.next_u64() % (i as u64 + 1)) as usize;
            a.swap(i, j);
        }
    }
}

fn read_u32(data: &[u8], off: &mut usize) -> anyhow::Result<u32> {
    ensure!(*off + 4 <= data.len(), "truncated dataset");
    let v = u32::from_le_bytes(data[*off..*off + 4].try_into().unwrap());
    *off += 4;
    Ok(v)
}

fn load_data(path: &str) -> anyhow::Result<(Vec<Source>, Vec<(u32, u32)>)> {
    let data = std::fs::read(path).with_context(|| format!("read {path}"))?;
    ensure!(data.len() >= 12 && &data[..8] == b"NPROP2\0\0", "bad dataset magic");
    let mut off = 8usize;
    let n = read_u32(&data, &mut off)? as usize;
    let n_vocab_counts = read_u32(&data, &mut off)? as usize;
    ensure!(off + 8 * n_vocab_counts <= data.len(), "truncated corpus vocabulary");
    let mut corpus = Vec::with_capacity(n_vocab_counts);
    for _ in 0..n_vocab_counts {
        let tok = read_u32(&data, &mut off)?;
        let cnt = read_u32(&data, &mut off)?;
        ensure!((tok as usize) < N_VOCAB_ALL, "corpus token id {tok} out of range");
        corpus.push((tok, cnt));
    }
    let mut sources = Vec::with_capacity(n);
    for _ in 0..n {
        ensure!(off + 2 <= data.len(), "truncated source header");
        let split = data[off];
        let kind = data[off + 1];
        ensure!(split < 3, "bad source split {split}");
        off += 2;
        let id_len = read_u32(&data, &mut off)? as usize;
        ensure!(off + id_len <= data.len(), "truncated source id");
        let id = String::from_utf8(data[off..off + id_len].to_vec())?;
        off += id_len;
        let anchor_start = read_u32(&data, &mut off)? as usize;
        let token_len = read_u32(&data, &mut off)? as usize;
        ensure!(off + 4 * token_len <= data.len(), "truncated tokens");
        let mut tokens = Vec::with_capacity(token_len);
        for _ in 0..token_len {
            let t = u32::from_le_bytes(data[off..off + 4].try_into().unwrap());
            ensure!((t as usize) < N_VOCAB_ALL, "token id {t} out of range");
            tokens.push(t);
            off += 4;
        }
        let rows = read_u32(&data, &mut off)? as usize;
        ensure!(rows == token_len - anchor_start, "bad feature row count in {id}");
        let nfloats = rows * TAPS * N_EMBD;
        ensure!(off + 4 * nfloats <= data.len(), "truncated features");
        let mut feats = Vec::with_capacity(nfloats);
        for chunk in data[off..off + 4 * nfloats].chunks_exact(4) {
            feats.push(f32::from_le_bytes(chunk.try_into().unwrap()));
        }
        off += 4 * nfloats;
        sources.push(Source { split, id, kind, anchor_start, tokens, feats });
    }
    ensure!(off == data.len(), "trailing dataset bytes: {}", data.len() - off);
    Ok((sources, corpus))
}

fn normalize_features(sources: &mut [Source]) {
    let mut ss = [0f64; TAPS];
    let mut rows_total = 0u64;
    for s in sources.iter().filter(|s| s.split == 0) {
        let rows = s.feats.len() / (TAPS * N_EMBD);
        for r in 0..rows {
            let base = r * TAPS * N_EMBD;
            for t in 0..TAPS {
                let sl = &s.feats[base + t * N_EMBD..base + (t + 1) * N_EMBD];
                ss[t] += sl.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>();
            }
        }
        rows_total += rows as u64;
    }
    let cnt = (rows_total * N_EMBD as u64) as f64;
    let scale: Vec<f32> = ss.iter().map(|s| (cnt / s.max(1e-30)).sqrt() as f32).collect();
    eprintln!("train per-tap feature RMS scales: {scale:?}");
    for s in sources {
        let rows = s.feats.len() / (TAPS * N_EMBD);
        for r in 0..rows {
            let base = r * TAPS * N_EMBD;
            for t in 0..TAPS {
                let sc = scale[t];
                for x in &mut s.feats[base + t * N_EMBD..base + (t + 1) * N_EMBD] { *x *= sc; }
            }
        }
    }
}

fn build_windows(sources: &[Source]) -> Vec<Window> {
    let mut windows = Vec::new();
    for (si, s) in sources.iter().enumerate() {
        let feat_rows = s.tokens.len() - s.anchor_start;
        // The first stored tap belongs to the last prompt token.
        for p in s.anchor_start + 1..s.tokens.len().saturating_sub(3) {
            assert!(p - s.anchor_start < feat_rows);
            windows.push(Window {
                src: si,
                split: s.split,
                anchor_pos: p,
                labels: [s.tokens[p + 1], s.tokens[p + 2], s.tokens[p + 3]],
            });
        }
    }
    windows
}

fn build_vocab(windows: &[Window], corpus: &[(u32, u32)], v: usize, label_weight: u32) -> (Vec<u32>, Vec<i32>) {
    let mut score = vec![0u64; N_VOCAB_ALL];
    for &(tok, cnt) in corpus { score[tok as usize] += cnt as u64; }
    for w in windows.iter().filter(|w| w.split == 0) {
        for &t in &w.labels { score[t as usize] += label_weight as u64; }
    }
    let mut freq: Vec<(u64, u32)> = score.iter().enumerate()
        .filter(|&(_, &c)| c > 0)
        .map(|(i, &c)| (c, i as u32)).collect();
    freq.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    let v = v.min(freq.len().max(1));
    let ids: Vec<u32> = freq.into_iter().take(v).map(|(_, id)| id).collect();
    let mut map = vec![-1i32; N_VOCAB_ALL];
    for (i, &id) in ids.iter().enumerate() { map[id as usize] = i as i32; }
    (ids, map)
}

fn committed_taps(s: &Source, anchor: usize) -> &[f32] {
    // Live verification has not processed the anchor yet.
    let p = anchor - 1;
    let off = (p - s.anchor_start) * TAPS * N_EMBD;
    &s.feats[off..off + TAPS * N_EMBD]
}

fn hist_init(tokens: &[u32], p: usize, context: usize) -> Vec<u32> {
    let lo = (p + 1).saturating_sub(context);
    tokens[lo..=p].to_vec()
}

fn push_hist(hist: &mut Vec<u32>, tok: u32, context: usize) {
    if hist.len() == context { hist.remove(0); }
    hist.push(tok);
}

struct CandEntry {
    id: u32,
    v_idx: i32,
    feat: [f32; FFEAT],
}

fn copy_entries(hist: &[u32], vocab_map: &[i32]) -> Vec<CandEntry> {
    // Count, most-recent position and max matched-suffix length (>= 1 token) for each candidate.
    let mut stats: HashMap<u32, (u32, usize, f32)> = HashMap::new();
    for (pos, &id) in hist.iter().enumerate() {
        let e = stats.entry(id).or_insert((0, 0, 0.0));
        e.0 += 1;
        e.1 = pos;
    }
    // A candidate hist[j] is proposed by a repeated span when the prefix ending at j-1 matches the
    // current suffix ending at hist.len()-1. Exact repeated code spans get length >= 2.
    for j in 1..hist.len() {
        let mut m = 0usize;
        while m < j && m < hist.len() && hist[j - 1 - m] == hist[hist.len() - 1 - m] { m += 1; }
        if m > 0 {
            let e = stats.get_mut(&hist[j]).unwrap();
            if m as f32 > e.2 { e.2 = m as f32; }
        }
    }
    let mut seen = HashSet::new();
    let mut out = Vec::with_capacity(stats.len());
    for &id in hist {
        if !seen.insert(id) { continue; }
        let (cnt, last, sp) = stats[&id];
        let recent = 1.0 / (1.0 + (hist.len() - 1 - last) as f32);
        let log_count = (cnt as f32).ln_1p() / 4.0;
        let span = (sp / 8.0).min(1.0);
        let is_span = if sp >= 2.0 { 1.0 } else { 0.0 };
        out.push(CandEntry { id, v_idx: vocab_map[id as usize], feat: [recent, log_count, span, is_span] });
    }
    out
}

struct SparseGrad {
    map: HashMap<u32, usize>,
    ids: Vec<u32>,
    vals: Vec<[f32; EDIM]>,
}
impl SparseGrad {
    fn new() -> Self { SparseGrad { map: HashMap::new(), ids: Vec::new(), vals: Vec::new() } }
    fn add(&mut self, id: u32, val: &[f32; EDIM]) {
        let idx = if let Some(&i) = self.map.get(&id) { i } else {
            let i = self.ids.len();
            self.ids.push(id);
            self.vals.push([0.0; EDIM]);
            self.map.insert(id, i);
            i
        };
        for i in 0..EDIM { self.vals[idx][i] += val[i]; }
    }
    fn add_assign(&mut self, o: &SparseGrad) {
        for (i, &id) in o.ids.iter().enumerate() { self.add(id, &o.vals[i]); }
    }
    fn scale(&mut self, s: f32) {
        for v in &mut self.vals { for x in v { *x *= s; } }
    }
}

#[derive(Clone)]
struct Model {
    h: usize,
    v: usize,
    td: usize,
    cdim: usize,
    use_copy: bool,
    wf: Vec<f32>,
    bf: Vec<f32>,
    wi: Vec<f32>,
    bi: Vec<f32>,
    wh: Vec<f32>,
    wx: Vec<f32>,
    bh: Vec<f32>,
    e: Vec<f32>,
    wv: Vec<f32>,
    bv: Vec<f32>,
    wq: Vec<f32>,
    wfeat: Vec<f32>,
    bcopy: Vec<f32>,
    wunk: Vec<f32>,
    bunk: Vec<f32>,
}

struct Grad {
    wf: Vec<f32>,
    bf: Vec<f32>,
    wi: Vec<f32>,
    bi: Vec<f32>,
    wh: Vec<f32>,
    wx: Vec<f32>,
    bh: Vec<f32>,
    wv: Vec<f32>,
    bv: Vec<f32>,
    wq: Vec<f32>,
    wfeat: Vec<f32>,
    bcopy: Vec<f32>,
    wunk: Vec<f32>,
    bunk: Vec<f32>,
    e: SparseGrad,
}

impl Grad {
    fn zeros(m: &Model) -> Self {
        Grad {
            wf: vec![0.0; m.wf.len()], bf: vec![0.0; m.bf.len()],
            wi: vec![0.0; m.wi.len()], bi: vec![0.0; m.bi.len()],
            wh: vec![0.0; m.wh.len()], wx: vec![0.0; m.wx.len()], bh: vec![0.0; m.bh.len()],
            wv: vec![0.0; m.wv.len()], bv: vec![0.0; m.bv.len()],
            wq: vec![0.0; m.wq.len()], wfeat: vec![0.0; m.wfeat.len()],
            bcopy: vec![0.0; 1], wunk: vec![0.0; m.wunk.len()], bunk: vec![0.0; 1],
            e: SparseGrad::new(),
        }
    }
    fn add_assign(&mut self, o: &Grad) {
        for (a, b) in self.wf.iter_mut().zip(&o.wf) { *a += *b; }
        for (a, b) in self.bf.iter_mut().zip(&o.bf) { *a += *b; }
        for (a, b) in self.wi.iter_mut().zip(&o.wi) { *a += *b; }
        for (a, b) in self.bi.iter_mut().zip(&o.bi) { *a += *b; }
        for (a, b) in self.wh.iter_mut().zip(&o.wh) { *a += *b; }
        for (a, b) in self.wx.iter_mut().zip(&o.wx) { *a += *b; }
        for (a, b) in self.bh.iter_mut().zip(&o.bh) { *a += *b; }
        for (a, b) in self.wv.iter_mut().zip(&o.wv) { *a += *b; }
        for (a, b) in self.bv.iter_mut().zip(&o.bv) { *a += *b; }
        for (a, b) in self.wq.iter_mut().zip(&o.wq) { *a += *b; }
        for (a, b) in self.wfeat.iter_mut().zip(&o.wfeat) { *a += *b; }
        self.bcopy[0] += o.bcopy[0];
        for (a, b) in self.wunk.iter_mut().zip(&o.wunk) { *a += *b; }
        self.bunk[0] += o.bunk[0];
        self.e.add_assign(&o.e);
    }
    fn scale(&mut self, s: f32) {
        for v in [&mut self.wf, &mut self.bf, &mut self.wi, &mut self.bi, &mut self.wh, &mut self.wx,
                  &mut self.bh, &mut self.wv, &mut self.bv, &mut self.wq, &mut self.wfeat,
                  &mut self.bcopy, &mut self.wunk, &mut self.bunk] {
            for x in v.iter_mut() { *x *= s; }
        }
        self.e.scale(s);
    }
    fn norm_sq(&self) -> f64 {
        let mut s = 0f64;
        for v in [&self.wf, &self.bf, &self.wi, &self.bi, &self.wh, &self.wx, &self.bh, &self.wv,
                  &self.bv, &self.wq, &self.wfeat, &self.bcopy, &self.wunk, &self.bunk] {
            s += v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>();
        }
        for row in &self.e.vals { s += row.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>(); }
        s
    }
}

fn init_model(cfg: &Cfg, vocab_size: usize, rng: &mut Rng) -> Model {
    let h = cfg.hidden;
    let v = vocab_size;
    let td = cfg.tap_dim;
    let cdim = TAPS * td;
    let wf_s = (1.0 / N_EMBD as f32).sqrt();
    let wi_s = (6.0 / (cdim + h) as f32).sqrt();
    let wh_s = (6.0 / (2 * h) as f32).sqrt();
    let wx_s = (6.0 / (IN + h) as f32).sqrt();
    let wv_s = (1.0 / h as f32).sqrt();
    let wq_s = (1.0 / h as f32).sqrt();
    let mut model = Model {
        h, v, td, cdim, use_copy: cfg.use_copy,
        wf: vec![0.0; TAPS * td * N_EMBD], bf: vec![0.0; cdim],
        wi: vec![0.0; h * cdim], bi: vec![0.0; h],
        wh: vec![0.0; h * h], wx: vec![0.0; h * IN], bh: vec![0.0; h],
        e: vec![0.0; N_VOCAB_ALL * EDIM],
        wv: vec![0.0; v * h], bv: vec![0.0; v],
        wq: vec![0.0; EDIM * h], wfeat: vec![0.0; FFEAT * h],
        bcopy: vec![0.0; 1], wunk: vec![0.0; h], bunk: vec![0.0; 1],
    };
    for x in &mut model.wf { *x = rng.uniform(-wf_s, wf_s); }
    for x in &mut model.wi { *x = rng.uniform(-wi_s, wi_s); }
    for x in &mut model.wh { *x = rng.uniform(-wh_s, wh_s); }
    for x in &mut model.wx { *x = rng.uniform(-wx_s, wx_s); }
    for x in &mut model.e { *x = rng.uniform(-0.1, 0.1); }
    for x in &mut model.wv { *x = rng.uniform(-wv_s, wv_s); }
    for x in &mut model.wq { *x = rng.uniform(-wq_s, wq_s); }
    for x in &mut model.wfeat { *x = rng.uniform(-wq_s, wq_s); }
    for x in &mut model.wunk { *x = rng.uniform(-wq_s, wq_s); }
    model
}

fn compress_feat(m: &Model, feat: &[f32], use_features: bool) -> (Vec<f32>, Vec<f32>) {
    let mut c = vec![0.0f32; m.cdim];
    if use_features {
        for t in 0..TAPS {
            let f = &feat[t * N_EMBD..(t + 1) * N_EMBD];
            for d in 0..m.td {
                let idx = t * m.td + d;
                let w = &m.wf[idx * N_EMBD..(idx + 1) * N_EMBD];
                let mut s = m.bf[idx];
                for k in 0..N_EMBD { s += w[k] * f[k]; }
                c[idx] = s;
            }
        }
    }
    let mut h0 = vec![0.0f32; m.h];
    if use_features {
        for hi in 0..m.h {
            let w = &m.wi[hi * m.cdim..(hi + 1) * m.cdim];
            let mut s = m.bi[hi];
            for d in 0..m.cdim { s += w[d] * c[d]; }
            h0[hi] = s.tanh();
        }
    }
    (c, h0)
}

fn rnn_step_fwd(m: &Model, h_in: &[f32], prev: u32, step: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut x = vec![0.0f32; IN];
    let eoff = prev as usize * EDIM;
    x[..EDIM].copy_from_slice(&m.e[eoff..eoff + EDIM]);
    x[EDIM + step] = 1.0;
    let mut z = vec![0.0f32; m.h];
    let mut ho = vec![0.0f32; m.h];
    for hi in 0..m.h {
        let mut s = m.bh[hi];
        let wh = &m.wh[hi * m.h..(hi + 1) * m.h];
        for j in 0..m.h { s += wh[j] * h_in[j]; }
        let wx = &m.wx[hi * IN..(hi + 1) * IN];
        for j in 0..IN { s += wx[j] * x[j]; }
        z[hi] = s;
        ho[hi] = s.tanh();
    }
    (x, z, ho)
}

fn copy_logits_precompute(m: &Model, h: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut q = vec![0.0f32; EDIM];
    for i in 0..EDIM {
        let w = &m.wq[i * m.h..(i + 1) * m.h];
        let mut s = 0.0f32;
        for j in 0..m.h { s += w[j] * h[j]; }
        q[i] = s;
    }
    let mut wfh = vec![0.0f32; FFEAT];
    for i in 0..FFEAT {
        let w = &m.wfeat[i * m.h..(i + 1) * m.h];
        let mut s = 0.0f32;
        for j in 0..m.h { s += w[j] * h[j]; }
        wfh[i] = s;
    }
    (q, wfh)
}

fn copy_score(m: &Model, q: &[f32], wfh: &[f32], e: &CandEntry) -> f32 {
    let mut s = m.bcopy[0];
    for f in 0..FFEAT { s += wfh[f] * e.feat[f]; }
    let off = e.id as usize * EDIM;
    for j in 0..EDIM { s += q[j] * m.e[off + j]; }
    s
}

fn target_index(entries: &[CandEntry], label: u32, vocab_map: &[i32], v: usize) -> (usize, usize) {
    if let Some(&vi) = vocab_map.get(label as usize).filter(|&&x| x >= 0) { return (vi as usize, 0); }
    let mut extra = 0usize;
    for e in entries {
        if e.v_idx < 0 {
            if e.id == label { return (v + extra, extra + 1); }
            extra += 1;
        }
    }
    (v + extra, extra + 1) // UNK index, including its position
}

#[allow(clippy::too_many_arguments)]
fn output_train(
    m: &Model,
    g: &mut Grad,
    h: &[f32],
    hist: &[u32],
    label: u32,
    vocab_map: &[i32],
    step_scale: f32,
    dh_out: &mut [f32],
) -> (f32, bool) {
    let v = m.v;
    let entries = if m.use_copy { copy_entries(hist, vocab_map) } else { Vec::new() };
    let extra_count = entries.iter().filter(|e| e.v_idx < 0).count();
    let unk_idx = v + extra_count;
    let mut logits = vec![0.0f32; v + extra_count + 1];
    for vi in 0..v {
        let row = &m.wv[vi * m.h..(vi + 1) * m.h];
        let mut s = m.bv[vi];
        for j in 0..m.h { s += row[j] * h[j]; }
        logits[vi] = s;
    }
    let (q, wfh) = copy_logits_precompute(m, h);
    let mut extra_pos = 0usize;
    for e in &entries {
        let idx = if e.v_idx >= 0 { e.v_idx as usize } else { let i = v + extra_pos; extra_pos += 1; i };
        logits[idx] += copy_score(m, &q, &wfh, e);
    }
    let mut su = m.bunk[0];
    for j in 0..m.h { su += m.wunk[j] * h[j]; }
    logits[unk_idx] = su;

    let (target_idx, _) = target_index(&entries, label, vocab_map, v);
    let covered = target_idx != unk_idx;
    let best_idx = (0..unk_idx).max_by(|&a, &b| logits[a].total_cmp(&logits[b])).unwrap_or(0);
    let hit = covered && best_idx == target_idx;

    let max = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let mut probs = vec![0.0f32; logits.len()];
    let mut sum = 0.0f32;
    for i in 0..logits.len() {
        let e = (logits[i] - max).exp();
        probs[i] = e;
        sum += e;
    }
    let inv = 1.0 / sum.max(1e-30);
    for x in &mut probs { *x *= inv; }
    let loss = -(probs[target_idx].max(1e-30)).ln();

    let mut dl = probs;
    for x in &mut dl { *x *= step_scale; }
    dl[target_idx] -= step_scale;

    dh_out.fill(0.0);

    // Base vocab head.
    for vi in 0..v {
        let d = dl[vi];
        if d == 0.0 { continue; }
        g.bv[vi] += d;
        let row = &m.wv[vi * m.h..(vi + 1) * m.h];
        let grow = &mut g.wv[vi * m.h..(vi + 1) * m.h];
        for j in 0..m.h {
            dh_out[j] += d * row[j];
            grow[j] += d * h[j];
        }
    }

    // Copy candidates (vocab-overlapping and copy-only).
    let mut gq = [0.0f32; EDIM];
    let mut gwfh = [0.0f32; FFEAT];
    let mut dbcopy = 0.0f32;
    let mut extra_pos = 0usize;
    for e in &entries {
        let idx = if e.v_idx >= 0 { e.v_idx as usize } else { let i = v + extra_pos; extra_pos += 1; i };
        let d = dl[idx];
        if d == 0.0 { continue; }
        dbcopy += d;
        for f in 0..FFEAT { gwfh[f] += d * e.feat[f]; }
        let off = e.id as usize * EDIM;
        let mut de = [0.0f32; EDIM];
        for j in 0..EDIM {
            gq[j] += d * m.e[off + j];
            de[j] = d * q[j];
        }
        g.e.add(e.id, &de);
    }
    g.bcopy[0] += dbcopy;

    // UNK class.
    let du = dl[unk_idx];
    if du != 0.0 {
        g.bunk[0] += du;
        for j in 0..m.h {
            dh_out[j] += du * m.wunk[j];
            g.wunk[j] += du * h[j];
        }
    }

    // Copy query and feature projections backprop.
    for j in 0..EDIM {
        let d = gq[j];
        if d == 0.0 { continue; }
        let wrow = &m.wq[j * m.h..(j + 1) * m.h];
        let grow = &mut g.wq[j * m.h..(j + 1) * m.h];
        for hp in 0..m.h {
            dh_out[hp] += d * wrow[hp];
            grow[hp] += d * h[hp];
        }
    }
    for f in 0..FFEAT {
        let d = gwfh[f];
        if d == 0.0 { continue; }
        let wrow = &m.wfeat[f * m.h..(f + 1) * m.h];
        let grow = &mut g.wfeat[f * m.h..(f + 1) * m.h];
        for hp in 0..m.h {
            dh_out[hp] += d * wrow[hp];
            grow[hp] += d * h[hp];
        }
    }
    (loss, hit)
}

fn train_sample(
    m: &Model,
    sources: &[Source],
    w: &Window,
    vocab_map: &[i32],
    context: usize,
    use_features: bool,
    g: &mut Grad,
) -> (f32, usize) {
    let src = &sources[w.src];
    let feat = committed_taps(src, w.anchor_pos);
    let (c, h0) = compress_feat(m, feat, use_features);
    let mut h_in = h0.clone();
    let mut hist = hist_init(&src.tokens, w.anchor_pos, context);
    let mut rnn_cache: Vec<(Vec<f32>, Vec<f32>, Vec<f32>, u32)> = Vec::with_capacity(3);
    let mut dh_out = [vec![0.0f32; m.h], vec![0.0f32; m.h], vec![0.0f32; m.h]];
    let mut loss = 0.0f32;
    let mut hits = 0usize;
    for t in 0..3 {
        let prev = *hist.last().unwrap();
        let h_in_t = h_in.clone();
        let (x, _z, h_out) = rnn_step_fwd(m, &h_in_t, prev, t);
        let (l, hit) = output_train(m, g, &h_out, &hist, w.labels[t], vocab_map, 1.0 / 3.0, &mut dh_out[t]);
        loss += l;
        if hit { hits += 1; }
        rnn_cache.push((h_in_t, h_out.clone(), x, prev));
        if t < 2 {
            push_hist(&mut hist, w.labels[t], context);
            h_in = h_out;
        }
    }

    // Reverse-time RNN backprop.
    let mut dh0 = vec![0.0f32; m.h];
    for t in (0..3).rev() {
        let (h_in, h_out, x, prev) = &rnn_cache[t];
        let mut dz = vec![0.0f32; m.h];
        for hi in 0..m.h { dz[hi] = dh_out[t][hi] * (1.0 - h_out[hi] * h_out[hi]); }
        let mut dprev = vec![0.0f32; m.h];
        for hi in 0..m.h {
            let d = dz[hi];
            if d == 0.0 { continue; }
            g.bh[hi] += d;
            let wh = &m.wh[hi * m.h..(hi + 1) * m.h];
            let gwh = &mut g.wh[hi * m.h..(hi + 1) * m.h];
            for j in 0..m.h {
                gwh[j] += d * h_in[j];
                dprev[j] += d * wh[j];
            }
            let gwx = &mut g.wx[hi * IN..(hi + 1) * IN];
            for j in 0..IN { gwx[j] += d * x[j]; }
        }
        let mut de = [0.0f32; EDIM];
        for e in 0..EDIM {
            let mut s = 0.0f32;
            for hi in 0..m.h { s += dz[hi] * m.wx[hi * IN + e]; }
            de[e] = s;
        }
        g.e.add(*prev, &de);
        if t > 0 {
            for j in 0..m.h { dh_out[t - 1][j] += dprev[j]; }
        } else {
            dh0 = dprev;
        }
    }

    if use_features {
        let mut dz0 = vec![0.0f32; m.h];
        for hi in 0..m.h { dz0[hi] = dh0[hi] * (1.0 - h0[hi] * h0[hi]); }
        let mut gc = vec![0.0f32; m.cdim];
        for hi in 0..m.h {
            let d = dz0[hi];
            if d == 0.0 { continue; }
            g.bi[hi] += d;
            let wi = &m.wi[hi * m.cdim..(hi + 1) * m.cdim];
            let gwi = &mut g.wi[hi * m.cdim..(hi + 1) * m.cdim];
            for j in 0..m.cdim {
                gwi[j] += d * c[j];
                gc[j] += d * wi[j];
            }
        }
        for t in 0..TAPS {
            let f = &feat[t * N_EMBD..(t + 1) * N_EMBD];
            for d_i in 0..m.td {
                let d = gc[t * m.td + d_i];
                if d == 0.0 { continue; }
                let idx = t * m.td + d_i;
                g.bf[idx] += d;
                let gw = &mut g.wf[idx * N_EMBD..(idx + 1) * N_EMBD];
                for k in 0..N_EMBD { gw[k] += d * f[k]; }
            }
        }
    }
    (loss, hits)
}

fn sample_loss(
    m: &Model,
    sources: &[Source],
    w: &Window,
    vocab_map: &[i32],
    context: usize,
    use_features: bool,
) -> f32 {
    let mut g = Grad::zeros(m);
    train_sample(m, sources, w, vocab_map, context, use_features, &mut g).0
}

fn run_grad_check(
    model: &Model,
    sources: &[Source],
    w: &Window,
    vocab_map: &[i32],
    cfg: &Cfg,
) {
    let mut g = Grad::zeros(model);
    let _ = train_sample(model, sources, w, vocab_map, cfg.context, cfg.use_features, &mut g);
    let mut m2 = model.clone();
    let eps = 1e-3f32;
    let label = w.labels[0];
    let target = match vocab_map.get(label as usize).copied().unwrap_or(-1) {
        x if x >= 0 => x as usize,
        _ => 0,
    };
    let qidx = 0usize;
    let windex = 0usize;
    let eword = sources[w.src].tokens[w.anchor_pos] as usize;
    macro_rules! check {
        ($name:expr, $field:ident, $idx:expr, $grad:expr) => {{
            let idx = $idx;
            let orig = m2.$field[idx];
            m2.$field[idx] = orig + eps;
            let lp = sample_loss(&m2, sources, w, vocab_map, cfg.context, cfg.use_features);
            m2.$field[idx] = orig - eps;
            let lm = sample_loss(&m2, sources, w, vocab_map, cfg.context, cfg.use_features);
            m2.$field[idx] = orig;
            let fd = (lp - lm) as f64 / (6.0 * eps as f64);
            let an = $grad as f64;
            println!("grad {:12}: analytic={:+.6e} fd={:+.6e} rel={:.3}",
                $name, an, fd, (an - fd).abs() / an.abs().max(fd.abs()).max(1e-8));
        }};
    }
    check!("bf0", bf, 0, g.bf[0]);
    check!("wi0", wi, 0, g.wi[0]);
    check!("bi0", bi, 0, g.bi[0]);
    check!("wh0", wh, 0, g.wh[0]);
    check!("wx0", wx, 0, g.wx[0]);
    check!("bh0", bh, 0, g.bh[0]);
    check!("wf0", wf, 0, g.wf[0]);
    check!("wv0", wv, target * model.h + windex, g.wv[target * model.h + windex]);
    check!("bv0", bv, target, g.bv[target]);
    check!("wq0", wq, qidx * model.h, g.wq[qidx * model.h]);
    check!("wfeat0", wfeat, 0, g.wfeat[0]);
    check!("bcopy", bcopy, 0, g.bcopy[0]);
    check!("wunk0", wunk, 0, g.wunk[0]);
    check!("bunk", bunk, 0, g.bunk[0]);
    check!("e_anchor", e, eword * EDIM, g.e.map.get(&(eword as u32)).map_or(0.0, |&i| g.e.vals[i][0]));
}

struct ParamState { m: Vec<f32>, v: Vec<f32> }
impl ParamState { fn new(n: usize) -> Self { ParamState { m: vec![0.0; n], v: vec![0.0; n] } } }

struct Adam {
    t: u32,
    wf: ParamState, bf: ParamState, wi: ParamState, bi: ParamState, wh: ParamState,
    wx: ParamState, bh: ParamState, wv: ParamState, bv: ParamState, wq: ParamState,
    wfeat: ParamState, bcopy: ParamState, wunk: ParamState, bunk: ParamState,
    e_m: Vec<f32>, e_v: Vec<f32>, e_step: Vec<u32>,
}
impl Adam {
    fn new(m: &Model) -> Self {
        Adam {
            t: 0,
            wf: ParamState::new(m.wf.len()), bf: ParamState::new(m.bf.len()),
            wi: ParamState::new(m.wi.len()), bi: ParamState::new(m.bi.len()),
            wh: ParamState::new(m.wh.len()), wx: ParamState::new(m.wx.len()), bh: ParamState::new(m.bh.len()),
            wv: ParamState::new(m.wv.len()), bv: ParamState::new(m.bv.len()),
            wq: ParamState::new(m.wq.len()), wfeat: ParamState::new(m.wfeat.len()),
            bcopy: ParamState::new(1), wunk: ParamState::new(m.wunk.len()), bunk: ParamState::new(1),
            e_m: vec![0.0; m.e.len()], e_v: vec![0.0; m.e.len()], e_step: vec![0; N_VOCAB_ALL],
        }
    }
}

fn adam_param(p: &mut [f32], g: &[f32], st: &mut ParamState, lr: f32, wd: f32, t: u32) {
    let (b1, b2) = (0.9f32, 0.999f32);
    let bc1 = 1.0 - b1.powi(t as i32);
    let bc2 = 1.0 - b2.powi(t as i32);
    for i in 0..p.len() {
        let gi = g[i];
        let mi = b1 * st.m[i] + (1.0 - b1) * gi;
        let vi = b2 * st.v[i] + (1.0 - b2) * gi * gi;
        st.m[i] = mi;
        st.v[i] = vi;
        let mh = mi / bc1;
        let vh = vi / bc2;
        p[i] -= lr * (mh / (vh.sqrt() + 1e-8) + wd * p[i]);
    }
}

fn adam_step(m: &mut Model, g: &Grad, a: &mut Adam, lr: f32, emb_lr: f32, wd: f32) {
    a.t += 1;
    let t = a.t;
    adam_param(&mut m.wf, &g.wf, &mut a.wf, lr, wd, t);
    adam_param(&mut m.bf, &g.bf, &mut a.bf, lr, 0.0, t);
    adam_param(&mut m.wi, &g.wi, &mut a.wi, lr, wd, t);
    adam_param(&mut m.bi, &g.bi, &mut a.bi, lr, 0.0, t);
    adam_param(&mut m.wh, &g.wh, &mut a.wh, lr, wd, t);
    adam_param(&mut m.wx, &g.wx, &mut a.wx, lr, wd, t);
    adam_param(&mut m.bh, &g.bh, &mut a.bh, lr, 0.0, t);
    adam_param(&mut m.wv, &g.wv, &mut a.wv, lr, wd, t);
    adam_param(&mut m.bv, &g.bv, &mut a.bv, lr, 0.0, t);
    adam_param(&mut m.wq, &g.wq, &mut a.wq, lr, wd, t);
    adam_param(&mut m.wfeat, &g.wfeat, &mut a.wfeat, lr, wd, t);
    adam_param(&mut m.bcopy, &g.bcopy, &mut a.bcopy, lr, 0.0, t);
    adam_param(&mut m.wunk, &g.wunk, &mut a.wunk, lr, wd, t);
    adam_param(&mut m.bunk, &g.bunk, &mut a.bunk, lr, 0.0, t);

    let (b1, b2) = (0.9f32, 0.999f32);
    for (k, &id) in g.e.ids.iter().enumerate() {
        let row = id as usize;
        a.e_step[row] += 1;
        let st = a.e_step[row];
        let bc1 = 1.0 - b1.powi(st as i32);
        let bc2 = 1.0 - b2.powi(st as i32);
        let off = row * EDIM;
        for j in 0..EDIM {
            let gi = g.e.vals[k][j];
            let idx = off + j;
            let mi = b1 * a.e_m[idx] + (1.0 - b1) * gi;
            let vi = b2 * a.e_v[idx] + (1.0 - b2) * gi * gi;
            a.e_m[idx] = mi;
            a.e_v[idx] = vi;
            let mh = mi / bc1;
            let vh = vi / bc2;
            m.e[idx] -= emb_lr * (mh / (vh.sqrt() + 1e-8) + wd * m.e[idx]);
        }
    }
}

fn eval_candidate_logits(
    m: &Model,
    h: &[f32],
    hist: &[u32],
    vocab_map: &[i32],
    vocab_ids: &[u32],
) -> (Vec<u32>, Vec<f32>, f32) {
    let entries = if m.use_copy { copy_entries(hist, vocab_map) } else { Vec::new() };
    let extra_count = entries.iter().filter(|e| e.v_idx < 0).count();
    let mut logits = vec![0.0f32; m.v + extra_count];
    let mut ids: Vec<u32> = Vec::with_capacity(m.v + extra_count);
    ids.extend_from_slice(vocab_ids);
    for vi in 0..m.v {
        let row = &m.wv[vi * m.h..(vi + 1) * m.h];
        let mut s = m.bv[vi];
        for j in 0..m.h { s += row[j] * h[j]; }
        logits[vi] = s;
    }
    let (q, wfh) = copy_logits_precompute(m, h);
    let mut extra_pos = 0usize;
    for e in &entries {
        let score = copy_score(m, &q, &wfh, e);
        if e.v_idx >= 0 {
            logits[e.v_idx as usize] += score;
        } else {
            let idx = m.v + extra_pos;
            logits[idx] = score;
            ids.push(e.id);
            extra_pos += 1;
        }
    }
    let mut unk = m.bunk[0];
    for j in 0..m.h { unk += m.wunk[j] * h[j]; }
    (ids, logits, unk)
}

fn eval_step(
    m: &Model,
    h_in: &[f32],
    prev: u32,
    step: usize,
    hist: &[u32],
    vocab_map: &[i32],
    vocab_ids: &[u32],
) -> (Vec<f32>, u32) {
    let (_, _, h_out) = rnn_step_fwd(m, h_in, prev, step);
    let (ids, logits, _) = eval_candidate_logits(m, &h_out, hist, vocab_map, vocab_ids);
    let mut best = 0usize;
    for i in 1..logits.len() {
        if logits[i] > logits[best] { best = i; }
    }
    (h_out, ids[best])
}

fn eval_probe(
    m: &Model,
    h_in: &[f32],
    prev: u32,
    step: usize,
    hist: &[u32],
    label: u32,
    vocab_map: &[i32],
    vocab_ids: &[u32],
) -> (Vec<f32>, u32, f64) {
    let (_, _, h_out) = rnn_step_fwd(m, h_in, prev, step);
    let (ids, logits, unk) = eval_candidate_logits(m, &h_out, hist, vocab_map, vocab_ids);
    let mut best = 0usize;
    for i in 1..logits.len() {
        if logits[i] > logits[best] { best = i; }
    }
    let max = logits.iter().fold(unk, |a, &b| a.max(b));
    let mut sum = (unk - max).exp();
    for &l in &logits { sum += (l - max).exp(); }
    let p_target = if let Some(i) = ids.iter().position(|&x| x == label) {
        (logits[i] - max).exp() / sum
    } else {
        (unk - max).exp() / sum
    };
    let ce = -(p_target.max(1e-30) as f64).ln();
    (h_out, ids[best], ce)
}

#[derive(Clone, Copy, Default)]
struct CatReport {
    n: usize,
    in_v: [usize; 3],
    covered: [usize; 3],
    reached: [usize; 3],
    hits: [usize; 3],
}

const CAT_NAMES: [&str; 3] = ["prose", "code", "prompt"];

fn source_category(s: &Source) -> usize {
    if s.kind == 1 { 2 } else if s.id.ends_with("_md") { 0 } else { 1 }
}

struct EvalReport {
    n: usize,
    per_step_total: [usize; 3],
    in_v: [usize; 3],
    covered: [usize; 3],
    reached: [usize; 3],
    covered_reached: [usize; 3],
    cand_miss: [usize; 3],
    hits: [usize; 3],
    prefix_dist: [usize; 4],
    cats: [CatReport; 3],
}

impl EvalReport {
    fn accepted_drafts(&self) -> f64 {
        (self.hits[0] + self.hits[1] + self.hits[2]) as f64 / self.n.max(1) as f64
    }
    fn committed(&self) -> f64 { 1.0 + self.accepted_drafts() }
}

fn evaluate(
    model: &Model,
    cfg: &Cfg,
    sources: &[Source],
    windows: &[Window],
    indices: &[usize],
    vocab_map: &[i32],
    vocab_ids: &[u32],
) -> EvalReport {
    let mut r = EvalReport {
        n: indices.len(),
        per_step_total: [0; 3], in_v: [0; 3], covered: [0; 3],
        reached: [0; 3], covered_reached: [0; 3], cand_miss: [0; 3],
        hits: [0; 3], prefix_dist: [0; 4],
        cats: [CatReport::default(); 3],
    };
    for &wi in indices {
        let w = &windows[wi];
        let src = &sources[w.src];
        let ci = source_category(src);
        r.cats[ci].n += 1;
        let mut hist = hist_init(&src.tokens, w.anchor_pos, cfg.context);
        for t in 0..3 {
            let label = w.labels[t];
            let in_v = vocab_map[label as usize] >= 0;
            let covered = in_v || (cfg.use_copy && hist.iter().any(|&x| x == label));
            r.per_step_total[t] += 1;
            r.in_v[t] += in_v as usize;
            r.covered[t] += covered as usize;
            r.cats[ci].in_v[t] += in_v as usize;
            r.cats[ci].covered[t] += covered as usize;
            push_hist(&mut hist, label, cfg.context);
        }
    }
    for &wi in indices {
        let w = &windows[wi];
        let src = &sources[w.src];
        let ci = source_category(src);
        let feat = committed_taps(src, w.anchor_pos);
        let (_, mut h_in) = compress_feat(model, feat, cfg.use_features);
        let mut hist = hist_init(&src.tokens, w.anchor_pos, cfg.context);
        let mut prefix = 0usize;
        for t in 0..3 {
            r.reached[t] += 1;
            r.cats[ci].reached[t] += 1;
            let label = w.labels[t];
            let covered = vocab_map[label as usize] >= 0 || (cfg.use_copy && hist.iter().any(|&x| x == label));
            if covered { r.covered_reached[t] += 1; } else { r.cand_miss[t] += 1; }
            let prev = *hist.last().unwrap();
            let (h_out, pred) = eval_step(model, &h_in, prev, t, &hist, vocab_map, vocab_ids);
            if covered && pred == label {
                r.hits[t] += 1;
                r.cats[ci].hits[t] += 1;
                prefix += 1;
                push_hist(&mut hist, pred, cfg.context);
                h_in = h_out;
            } else {
                break;
            }
        }
        r.prefix_dist[prefix] += 1;
    }
    r
}

fn print_report(name: &str, r: &EvalReport) {
    println!("{name} vocabulary/candidate coverage (teacher-forced contexts, N={}):", r.n);
    for t in 0..3 {
        let n = r.per_step_total[t].max(1) as f64;
        println!(
            "  step {}: in_vocab={:.1}% covered={:.1}% copy_only_covered={:.1}% candidate_miss={:.1}%",
            t, 100.0 * r.in_v[t] as f64 / n, 100.0 * r.covered[t] as f64 / n,
            100.0 * (r.covered[t] - r.in_v[t]) as f64 / n,
            100.0 * (r.per_step_total[t] - r.covered[t]) as f64 / n,
        );
    }
    println!("{name} free-running accepted prefixes (N={}):", r.n);
    for t in 0..3 {
        let p = if r.reached[t] > 0 { r.hits[t] as f64 / r.reached[t] as f64 } else { 0.0 };
        let cov_hit = if r.covered_reached[t] > 0 { r.hits[t] as f64 / r.covered_reached[t] as f64 } else { 0.0 };
        println!(
            "  step {}: reached={} hits={} p_cond={:.3} hit_given_covered={:.3} candidate_miss={}",
            t, r.reached[t], r.hits[t], p, cov_hit, r.cand_miss[t],
        );
    }
    println!(
        "  prefix_dist=[{}] accepted_drafts={:.3} committed_tokens={:.3} tok/round",
        r.prefix_dist.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","),
        r.accepted_drafts(), r.committed(),
    );
    for (ci, nm) in CAT_NAMES.iter().enumerate() {
        let c = &r.cats[ci];
        if c.n == 0 { continue; }
        let p = |t: usize| if c.reached[t] > 0 { c.hits[t] as f64 / c.reached[t] as f64 } else { 0.0 };
        let committed = 1.0 + (c.hits[0] + c.hits[1] + c.hits[2]) as f64 / c.n as f64;
        println!(
            "  category {nm:6}: N={:3} covered_step0={:.1}% p=[{:.3},{:.3},{:.3}] committed={:.3}",
            c.n, 100.0 * c.covered[0] as f64 / c.n as f64, p(0), p(1), p(2), committed,
        );
    }
}

#[derive(Clone)]
enum BaselinePred {
    PreviousToken,
    Constant(u32),
}

fn eval_baseline(
    cfg: &Cfg,
    sources: &[Source],
    windows: &[Window],
    indices: &[usize],
    pred: BaselinePred,
) -> (usize, [usize; 3], [usize; 3], [usize; 4]) {
    let (mut n, mut reached, mut hits, mut prefix_dist) = (0usize, [0usize; 3], [0usize; 3], [0usize; 4]);
    for &wi in indices {
        let w = &windows[wi];
        let src = &sources[w.src];
        let mut hist = hist_init(&src.tokens, w.anchor_pos, cfg.context);
        let mut prefix = 0usize;
        for t in 0..3 {
            reached[t] += 1;
            let next = match pred {
                BaselinePred::PreviousToken => *hist.last().unwrap(),
                BaselinePred::Constant(tok) => tok,
            };
            if next == w.labels[t] {
                hits[t] += 1;
                prefix += 1;
                push_hist(&mut hist, next, cfg.context);
            } else {
                break;
            }
        }
        prefix_dist[prefix] += 1;
        n += 1;
    }
    (n, reached, hits, prefix_dist)
}

fn print_baseline(name: &str, b: &(usize, [usize; 3], [usize; 3], [usize; 4])) {
    let (n, reached, hits, dist) = b;
    let p = |t: usize| if reached[t] > 0 { hits[t] as f64 / reached[t] as f64 } else { 0.0 };
    let accepted = (hits[0] + hits[1] + hits[2]) as f64 / (*n).max(1) as f64;
    println!(
        "  baseline {name:16}: p=[{:.3},{:.3},{:.3}] accepted_drafts={:.3} committed={:.3} prefix_dist=[{}]",
        p(0), p(1), p(2), accepted, 1.0 + accepted,
        dist.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","),
    );
}

fn teacher_ce(
    model: &Model,
    cfg: &Cfg,
    sources: &[Source],
    windows: &[Window],
    indices: &[usize],
    vocab_map: &[i32],
    vocab_ids: &[u32],
) -> f64 {
    let mut sum = 0f64;
    let mut n = 0usize;
    for &wi in indices {
        let w = &windows[wi];
        let src = &sources[w.src];
        let feat = committed_taps(src, w.anchor_pos);
        let (_, mut h_in) = compress_feat(model, feat, cfg.use_features);
        let mut hist = hist_init(&src.tokens, w.anchor_pos, cfg.context);
        for t in 0..3 {
            let prev = *hist.last().unwrap();
            let (h_out, _pred, ce) = eval_probe(model, &h_in, prev, t, &hist, w.labels[t], vocab_map, vocab_ids);
            sum += ce;
            n += 1;
            push_hist(&mut hist, w.labels[t], cfg.context);
            h_in = h_out;
        }
    }
    sum / n.max(1) as f64
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    ensure!(args.len() >= 2, "usage: proposer_train DATA [options]");
    let path = &args[1];
    let mut cfg = Cfg {
        vocab_size: 1024, hidden: 96, context: 128, epochs: 20, batch: 16,
        lr: 0.003, emb_lr: 0.01, wd: 1e-4, tap_dim: 16, seed: 1, label_weight: 16,
        use_features: true, use_copy: true, grad_check: false,
    };
    let mut i = 2usize;
    while i < args.len() {
        let k = args[i].as_str();
        let mut next = || -> anyhow::Result<&str> {
            i += 1;
            args.get(i).map(String::as_str).context("missing option value")
        };
        match k {
            "--vocab" => cfg.vocab_size = next()?.parse()?,
            "--hidden" => cfg.hidden = next()?.parse()?,
            "--epochs" => cfg.epochs = next()?.parse()?,
            "--batch" => cfg.batch = next()?.parse()?,
            "--context" => cfg.context = next()?.parse()?,
            "--lr" => cfg.lr = next()?.parse()?,
            "--emb-lr" => cfg.emb_lr = next()?.parse()?,
            "--wd" => cfg.wd = next()?.parse()?,
            "--tap-dim" => cfg.tap_dim = next()?.parse()?,
            "--seed" => cfg.seed = next()?.parse()?,
            "--label-weight" => cfg.label_weight = next()?.parse()?,
            "--no-features" => cfg.use_features = false,
            "--no-copy" => cfg.use_copy = false,
            "--grad-check" => cfg.grad_check = true,
            _ => anyhow::bail!("unknown option {k}"),
        }
        i += 1;
    }
    ensure!(cfg.vocab_size >= 16 && cfg.hidden >= 8 && cfg.tap_dim >= 1 && cfg.context >= 8 && cfg.batch >= 1 && cfg.epochs >= 1,
        "invalid model options");
    if std::env::var_os("RAYON_NUM_THREADS").is_none() {
        // Keep the default machine parallelism; this is a small CPU prototype.
    }

    let (mut sources, corpus) = load_data(path)?;
    normalize_features(&mut sources);
    let windows = build_windows(&sources);
    let fit_windows: Vec<usize> = windows.iter().enumerate().filter(|(_, w)| w.split == 0).map(|(i, _)| i).collect();
    let val_windows: Vec<usize> = windows.iter().enumerate().filter(|(_, w)| w.split == 1).map(|(i, _)| i).collect();
    let eval_windows: Vec<usize> = windows.iter().enumerate().filter(|(_, w)| w.split == 2).map(|(i, _)| i).collect();
    ensure!(!fit_windows.is_empty() && !val_windows.is_empty() && !eval_windows.is_empty(),
        "need fit, val and eval windows");
    let (vocab_ids, vocab_map) = build_vocab(&windows, &corpus, cfg.vocab_size, cfg.label_weight);
    let v = vocab_ids.len();
    eprintln!(
        "dataset: {} sources, {} fit windows, {} val windows, {} eval windows; corpus vocab={} unique; candidate vocab={} (requested {}, label_weight={})",
        sources.len(), fit_windows.len(), val_windows.len(), eval_windows.len(), corpus.len(), v, cfg.vocab_size, cfg.label_weight
    );
    eprintln!(
        "model: H={} V={} taps={}x{} embeddings={}x{} context={} features={} copy={} params: feature={} + rnn={} + vocab_head={} + copy={} + token_table={} (~{:.2}M incl. table)",
        cfg.hidden, v, TAPS, cfg.tap_dim, N_VOCAB_ALL, EDIM, cfg.context, cfg.use_features, cfg.use_copy,
        TAPS * cfg.tap_dim * N_EMBD + TAPS * cfg.tap_dim + cfg.hidden * TAPS * cfg.tap_dim + cfg.hidden,
        cfg.hidden * cfg.hidden + cfg.hidden * IN + cfg.hidden,
        v * cfg.hidden + v,
        EDIM * cfg.hidden + FFEAT * cfg.hidden + 2 + cfg.hidden + 1,
        N_VOCAB_ALL * EDIM,
        (TAPS * cfg.tap_dim * N_EMBD + TAPS * cfg.tap_dim + cfg.hidden * TAPS * cfg.tap_dim + cfg.hidden
            + cfg.hidden * cfg.hidden + cfg.hidden * IN + cfg.hidden + v * cfg.hidden + v
            + EDIM * cfg.hidden + FFEAT * cfg.hidden + 2 + cfg.hidden + 1 + N_VOCAB_ALL * EDIM) as f64 / 1e6,
    );

    let mut rng = Rng::new(cfg.seed);
    let mut model = init_model(&cfg, v, &mut rng);
    if cfg.grad_check {
        let w = &windows[fit_windows[0]];
        run_grad_check(&model, &sources, w, &vocab_map, &cfg);
        return Ok(());
    }
    let mut adam = Adam::new(&model);
    let mut order: Vec<usize> = fit_windows.clone();
    let mut best_committed = f64::NEG_INFINITY;
    let mut best_epoch = 0usize;
    let mut best_model: Option<Model> = None;

    for epoch in 0..cfg.epochs {
        let ep = Instant::now();
        rng.shuffle(&mut order);
        let mut sum_loss = 0f64;
        let mut sum_hits = 0usize;
        let mut sum_steps = 0usize;
        for chunk in order.chunks(cfg.batch) {
            let results: Vec<(f32, usize, usize, Grad)> = chunk.par_iter().map(|&wi| {
                let w = &windows[wi];
                let mut g = Grad::zeros(&model);
                let (loss, hits) = train_sample(&model, &sources, w, &vocab_map, cfg.context, cfg.use_features, &mut g);
                (loss, hits, 3usize, g)
            }).collect();
            let mut bg = Grad::zeros(&model);
            for (loss, hits, steps, g) in &results {
                sum_loss += *loss as f64;
                sum_hits += *hits;
                sum_steps += *steps;
                bg.add_assign(g);
            }
            bg.scale(1.0 / chunk.len() as f32);
            let norm = bg.norm_sq().sqrt();
            if norm.is_finite() && norm > 5.0 { bg.scale((5.0 / norm) as f32); }
            adam_step(&mut model, &bg, &mut adam, cfg.lr, cfg.emb_lr, cfg.wd);
        }
        let vr = evaluate(&model, &cfg, &sources, &windows, &val_windows, &vocab_map, &vocab_ids);
        let improved = vr.committed() > best_committed;
        if improved {
            best_committed = vr.committed();
            best_epoch = epoch + 1;
            best_model = Some(model.clone());
        }
        println!(
            "epoch {:2}: train_loss={:.4} train_tf_top1={:.1}% ({}/{}) val_committed={:.3} val_p=[{:.3},{:.3},{:.3}] {:.1}s{}",
            epoch + 1, sum_loss / (sum_steps.max(1) as f64), 100.0 * sum_hits as f64 / sum_steps.max(1) as f64,
            sum_hits, sum_steps, vr.committed(),
            if vr.reached[0] > 0 { vr.hits[0] as f64 / vr.reached[0] as f64 } else { 0.0 },
            if vr.reached[1] > 0 { vr.hits[1] as f64 / vr.reached[1] as f64 } else { 0.0 },
            if vr.reached[2] > 0 { vr.hits[2] as f64 / vr.reached[2] as f64 } else { 0.0 },
            ep.elapsed().as_secs_f64(), if improved { " *" } else { "" },
        );
    }
    let best_model = best_model.unwrap_or(model);
    model = best_model;
    println!("selected epoch {best_epoch} by document-disjoint validation (val committed={best_committed:.3})");
    let vr = evaluate(&model, &cfg, &sources, &windows, &val_windows, &vocab_map, &vocab_ids);
    print_report("val", &vr);

    let eval_start = Instant::now();
    let er = evaluate(&model, &cfg, &sources, &windows, &eval_windows, &vocab_map, &vocab_ids);
    print_report("eval", &er);
    let val_ce = teacher_ce(&model, &cfg, &sources, &windows, &val_windows, &vocab_map, &vocab_ids);
    let eval_ce = teacher_ce(&model, &cfg, &sources, &windows, &eval_windows, &vocab_map, &vocab_ids);
    println!(
        "  teacher-forced CE: val={:.4} nats, eval={:.4} nats (3 steps, candidate set + UNK; N={}/{})",
        val_ce, eval_ce, val_windows.len(), eval_windows.len(),
    );
    let prev_base = eval_baseline(&cfg, &sources, &windows, &eval_windows, BaselinePred::PreviousToken);
    print_baseline("copy-prev-token", &prev_base);
    let const_base = eval_baseline(&cfg, &sources, &windows, &eval_windows, BaselinePred::Constant(vocab_ids[0]));
    print_baseline(&format!("top-vocab {}", vocab_ids[0]), &const_base);
    println!(
        "  mean committed tokens (anchor + accepted drafts) = {:.3}; target 3.2 would need p~0.85; eval elapsed={:.1}s",
        er.committed(), eval_start.elapsed().as_secs_f64(),
    );

    // Full 3-step proposal latency on a sample of held-out windows (no early stop).
    let sample_n = eval_windows.len().min(128);
    let t0 = Instant::now();
    let mut calls = 0usize;
    for &wi in &eval_windows[..sample_n] {
        let w = &windows[wi];
        let src = &sources[w.src];
        let feat = committed_taps(src, w.anchor_pos);
        let (_, mut h_in) = compress_feat(&model, feat, cfg.use_features);
        let mut hist = hist_init(&src.tokens, w.anchor_pos, cfg.context);
        for t in 0..3 {
            let prev = *hist.last().unwrap();
            let (h_out, pred) = eval_step(&model, &h_in, prev, t, &hist, &vocab_map, &vocab_ids);
            push_hist(&mut hist, pred, cfg.context);
            h_in = h_out;
            calls += 1;
        }
    }
    println!(
        "  3-step proposal latency: {:.3} ms/window ({:.3} ms/step over {} windows)",
        1000.0 * t0.elapsed().as_secs_f64() / sample_n as f64,
        1000.0 * t0.elapsed().as_secs_f64() / calls as f64, sample_n,
    );
    Ok(())
}
