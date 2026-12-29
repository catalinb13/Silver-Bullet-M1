//! Extract target features and greedy continuations for the DFlash proposer predictability test.
//! Usage: proposer_extract MODEL MANIFEST OUT
//!
//! For each manifest entry, prefill the forced prefix with target taps and run the Q3 target greedily,
//! recording the last prompt token and every generated token's taps `[5, 3072]` plus the greedy token IDs.
//! Documents are split before sampling windows (the manifest enforces one split per doc_id).
use rusting_strata::deepseek::mat;
use rusting_strata::gguf::Gguf;
use rusting_strata::nemochonk::chat::gpu_defaults;
use rusting_strata::nemochonk::forward::NemoModel;
use rusting_strata::ops::argmax;
use rusting_strata::tokenizer::Tokenizer;
use anyhow::{Context, ensure};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};

const TAP_LAYERS: [usize; 5] = [0, 10, 19, 29, 39];
const N_EMBD: usize = 3072;
const TAPS: usize = 5;

struct Source {
    split: u8,
    doc_id: String,
    kind: u8,
    anchor_start: usize,
    tokens: Vec<u32>,
    /// One `[TAPS, N_EMBD]` row per token from `anchor_start` through the last generated token.
    feats: Vec<f32>,
}

fn unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars();
    while let Some(c) = it.next() {
        if c != '\\' { out.push(c); continue; }
        match it.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('\\') => out.push('\\'),
            Some(c) => { out.push('\\'); out.push(c); }
            None => out.push('\\'),
        }
    }
    out
}

fn set_default_env() {
    let set = |k: &str, v: &str| {
        if std::env::var_os(k).is_none() { unsafe { std::env::set_var(k, v) } }
    };
    set("STRATA_DS_BACKEND", "vulkan");
    set("STRATA_NEMO_FAST", "1");
    set("STRATA_VK_MM", "1");
    set("STRATA_VK_COOP_A8", "1");
    set("STRATA_PRELOAD", "0");
    set("STRATA_DS_GPU_EXPERTS", "54");
}

fn main() -> anyhow::Result<()> {
    // SAFETY: first operation in main, before starting any worker threads.
    unsafe { rusting_strata::vulkan::configure_apple_host_imports_at_startup(); }
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() == 4, "usage: proposer_extract MODEL MANIFEST OUT");
    set_default_env();
    gpu_defaults();
    rusting_strata::backend::set_margin_floor(true);
    mat::dev_set_margin_mb(&[0]);

    let g = Gguf::open(std::path::Path::new(&a[1]))?;
    let tok = Tokenizer::from_gguf(&g)?;
    let eos = tok.eos_ids();
    let mut m = NemoModel::new(&g)?;
    ensure!(m.cfg.n_embd == N_EMBD, "target n_embd {} != {N_EMBD}", m.cfg.n_embd);
    let manifest = std::fs::read_to_string(&a[2]).with_context(|| format!("read {}", a[2]))?;

    let mut splits: HashMap<String, u8> = HashMap::new();
    let mut corpus: HashMap<u32, u32> = HashMap::new();
    let mut counted_docs: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut sources: Vec<Source> = Vec::new();
    for (lineno, raw) in manifest.lines().enumerate() {
        let line = raw.trim_end_matches('\r');
        if line.trim().is_empty() || line.starts_with('#') { continue; }
        let cols: Vec<&str> = line.split('\t').collect();
        ensure!(cols.len() == 7, "manifest line {}: expected 7 tab-separated columns, got {}", lineno + 1, cols.len());
        let split = match cols[0] {
            "fit" => 0u8, "val" => 1u8, "eval" => 2u8,
            s => anyhow::bail!("manifest line {}: bad split {s:?}", lineno + 1),
        };
        let doc_id = cols[1].to_string();
        ensure!(!doc_id.is_empty(), "manifest line {}: empty doc_id", lineno + 1);
        if let Some(&prev) = splits.get(&doc_id) {
            ensure!(prev == split, "manifest line {}: doc_id {doc_id:?} appears in both splits", lineno + 1);
        } else {
            splits.insert(doc_id.clone(), split);
        }
        let kind = match cols[2] { "file" => 0u8, "prompt" => 1u8, k => anyhow::bail!("manifest line {}: bad kind {k:?}", lineno + 1) };
        let target = cols[3];
        let offset: usize = cols[4].parse().with_context(|| format!("manifest line {}: offset", lineno + 1))?;
        let mut prefix_len: usize = cols[5].parse().with_context(|| format!("manifest line {}: prefix_len", lineno + 1))?;
        let gen_len: usize = cols[6].parse().with_context(|| format!("manifest line {}: gen_len", lineno + 1))?;
        ensure!(gen_len >= 4, "manifest line {}: gen_len must be >= 4", lineno + 1);

        let prefix: Vec<u32> = match kind {
            0 => {
                let text = std::fs::read_to_string(target).with_context(|| format!("read {target}"))?;
                let ids = tok.encode_special(&text, true)?;
                if split == 0 && counted_docs.insert(doc_id.clone()) {
                    for &t in &ids {
                        let e = corpus.entry(t).or_insert(0);
                        *e = e.saturating_add(1);
                    }
                }
                ensure!(offset < ids.len(), "manifest line {}: offset {offset} >= {} tokens of {target}", lineno + 1, ids.len());
                prefix_len = prefix_len.min(ids.len() - offset);
                ensure!(prefix_len >= 16, "manifest line {}: only {prefix_len} tokens available in {target}", lineno + 1);
                ids[offset..offset + prefix_len].to_vec()
            }
            _ => {
                let text = unescape(target);
                let mut ids = tok.encode_special(&text, true)?;
                ensure!(!ids.is_empty(), "manifest line {}: empty prompt", lineno + 1);
                if ids.len() > 512 { ids.truncate(512); }
                if split == 0 && counted_docs.insert(doc_id.clone()) {
                    for &t in &ids {
                        let e = corpus.entry(t).or_insert(0);
                        *e = e.saturating_add(1);
                    }
                }
                ids
            }
        };
        // Full-sequence tap capture runs one chunked prefill; keep prompts within one 512-token chunk.
        let limit = m.cfg.n_ctx.min(512);
        ensure!(prefix.len() + gen_len <= limit, "manifest line {}: {} + {gen_len} exceeds one-chunk limit {limit}", lineno + 1, prefix.len());

        m.reset();
        let t0 = std::time::Instant::now();
        let mut logits = m.prefill(&prefix);
        let anchor_start = prefix.len() - 1;
        let mut generated_tokens: Vec<u32> = Vec::with_capacity(gen_len);
        let mut next = argmax(&logits) as u32;
        for t in 0..gen_len {
            if eos.contains(&next) { break; }
            generated_tokens.push(next);
            if t + 1 < gen_len {
                logits = m.step(next);
                next = argmax(&logits) as u32;
            }
        }
        let generated = generated_tokens.len();
        ensure!(generated >= 4, "target stopped after {generated} tokens for {doc_id}");
        let mut tokens = prefix;
        tokens.extend_from_slice(&generated_tokens);
        // Capture target taps with the chunked prefill path (the normal decode path does not expose taps).
        m.reset();
        let (_logits, all_taps) = m.prefill_with_taps_all(&tokens, &TAP_LAYERS)?;
        ensure!(all_taps.len() == tokens.len() * TAPS * N_EMBD,
            "tap row count {} != {} for {doc_id}", all_taps.len(), tokens.len() * TAPS * N_EMBD);
        let feat_start = anchor_start * TAPS * N_EMBD;
        let feats = all_taps[feat_start..].to_vec();
        ensure!(feats.len() == (tokens.len() - anchor_start) * TAPS * N_EMBD,
            "feature row count mismatch for {doc_id}");
        ensure!(feats.iter().all(|x| x.is_finite()), "non-finite target features for {doc_id}");
        let windows = (tokens.len() - anchor_start).saturating_sub(3);
        eprintln!(
            "[{}] {:5} {:20} prefix={:3} gen={:3} windows={:3} {:.1}s",
            ["fit", "val", "eval"][split as usize], if kind == 0 { "file" } else { "prompt" },
            doc_id, anchor_start + 1, generated, windows, t0.elapsed().as_secs_f64()
        );
        sources.push(Source { split, doc_id, kind, anchor_start, tokens, feats });
    }
    ensure!(!sources.is_empty(), "no manifest entries");

    // Feature sanity: RMS of each tap in the first row.
    let f0 = &sources[0].feats[..TAPS * N_EMBD];
    let rms: Vec<f32> = (0..TAPS).map(|t| {
        let s = &f0[t * N_EMBD..(t + 1) * N_EMBD];
        (s.iter().map(|x| x * x).sum::<f32>() / N_EMBD as f32).sqrt()
    }).collect();
    eprintln!("first feature per-tap RMS: {rms:.3?}");

    let out = File::create(&a[3]).with_context(|| format!("create {}", a[3]))?;
    let mut w = BufWriter::new(out);
    w.write_all(b"NPROP2\0\0")?;
    w.write_all(&(sources.len() as u32).to_le_bytes())?;
    let mut vocab_counts: Vec<(u32, u32)> = corpus.into_iter().collect();
    vocab_counts.sort_unstable_by_key(|x| x.0);
    w.write_all(&(vocab_counts.len() as u32).to_le_bytes())?;
    for (tok, cnt) in &vocab_counts {
        w.write_all(&tok.to_le_bytes())?;
        w.write_all(&cnt.to_le_bytes())?;
    }
    let mut split_tokens = [0usize; 3];
    let mut split_windows = [0usize; 3];
    for s in &sources {
        let rows = s.tokens.len() - s.anchor_start;
        let win = rows.saturating_sub(3);
        split_tokens[s.split as usize] += s.tokens.len();
        split_windows[s.split as usize] += win;
        w.write_all(&[s.split, s.kind])?;
        let id = s.doc_id.as_bytes();
        w.write_all(&(id.len() as u32).to_le_bytes())?;
        w.write_all(id)?;
        w.write_all(&(s.anchor_start as u32).to_le_bytes())?;
        w.write_all(&(s.tokens.len() as u32).to_le_bytes())?;
        for &t in &s.tokens { w.write_all(&t.to_le_bytes())?; }
        w.write_all(&(rows as u32).to_le_bytes())?;
        let bytes: Vec<u8> = s.feats.iter().flat_map(|x| x.to_le_bytes()).collect();
        w.write_all(&bytes)?;
    }
    w.flush()?;
    let docs: [usize; 3] = [
        splits.values().filter(|&&s| s == 0).count(),
        splits.values().filter(|&&s| s == 1).count(),
        splits.values().filter(|&&s| s == 2).count(),
    ];
    println!(
        "wrote {} sources: fit tokens={} windows={} ({} docs), val tokens={} windows={} ({} docs), eval tokens={} windows={} ({} docs), corpus vocab={} unique tokens, {} MiB",
        sources.len(), split_tokens[0], split_windows[0], docs[0],
        split_tokens[1], split_windows[1], docs[1],
        split_tokens[2], split_windows[2], docs[2],
        vocab_counts.len(), std::fs::metadata(&a[3])?.len() >> 20,
    );
    Ok(())
}
