//! Bounded target-only benchmark. Prefix logits have no semantic meaning.
use rusting_strata::{gguf::{Gguf, Value}, nemochonk::{forward::NemoModel, NemoConfig}, tokenizer::Tokenizer, CTX};
use std::{sync::atomic::Ordering, time::Instant};

fn main() -> anyhow::Result<()> {
    // SAFETY: first operation in main, before starting any worker threads.
    unsafe { rusting_strata::vulkan::configure_apple_host_imports_at_startup(); }
    let path = std::env::args().nth(1).expect("usage: nemo_slice GGUF");
    anyhow::ensure!(std::env::var("STRATA_DS_GPU").as_deref() == Ok("1"), "set STRATA_DS_GPU=1");
    anyhow::ensure!(std::env::var("STRATA_MAP_EXPERTS").as_deref() != Ok("1"), "disable whole-file expert import");
    let dump = std::env::var_os("STRATA_SLICE_LOGITS").is_some();
    CTX.store(4096, Ordering::Relaxed);
    let mut g = Gguf::open(path.as_ref())?;
    let cfg = NemoConfig::from_gguf(&g)?;
    let blocks = g.get("nemochonk.block_count")?.as_u64().unwrap();
    // Prefix length is 6 layers by default; STRATA_SLICE_LAYERS selects a bounded
    // larger prefix for scaled multi-layer cache/zero-copy measurements.
    let layers: usize = std::env::var("STRATA_SLICE_LAYERS").ok().and_then(|v| v.parse().ok()).unwrap_or(6);
    anyhow::ensure!(layers >= 1 && cfg.n_layer >= layers);
    eprintln!("full layers={} MoE={} attention={} prefix MoE={:?} KV={:?}", cfg.n_layer,
        cfg.n_ff_exp.iter().filter(|&&n| n>0).count(), cfg.n_head_kv.iter().filter(|&&n| n>0).count(),
        &cfg.n_ff_exp[..layers], &cfg.n_head_kv[..layers]);
    // Use the existing MTP exclusion logic to truncate only the in-memory view.
    g.meta.insert("nemochonk.nextn_predict_layers".into(), Value::U32(blocks as u32 - layers as u32));
    let ids = Tokenizer::from_gguf(&g)?.encode(include_str!("../src/nemochonk/mod.rs"))?;
    let ids: Vec<_> = ids.into_iter().cycle().take(3100).collect();
    let mut m = NemoModel::new(&g)?;
    let snap = m.init_verify_snap(2, 1)?;
    for (i, chunk) in ids[..3072].chunks(512).enumerate() {
        let start = Instant::now();
        m.prefill_with_taps(chunk, &[0], |_,_,_| Ok(()))?;
        eprintln!("pp512 end={} {:.2} ms", (i+1)*512, start.elapsed().as_secs_f64()*1000.);
    }
    if std::env::var_os("STRATA_SLICE_CHECK_DECODE").is_some() {
        anyhow::ensure!(!dump, "run decode comparison separately from logits dump");
        let mut worst_rel = 0f64;
        let mut worst_abs = 0f32;
        let argmax = |row: &[f32]| row.iter().enumerate().max_by(|a,b| a.1.total_cmp(b.1)).unwrap().0;
        for pair in ids[3072..].chunks_exact(2) {
            let pos = m.verify_block(pair, &snap, &[0])?;
            let logits = m.read_verify_logits(&snap, 2)?;
            let reference = &logits[cfg.n_vocab..];
            m.rollback_verify(&snap, pos, 1);
            let before = m.sparse_decode_calls();
            let got = m.prefill(&pair[1..]);
            anyhow::ensure!(m.sparse_decode_calls() > before, "fused sparse decode was skipped");
            anyhow::ensure!(got.len() == reference.len() && got.iter().chain(reference).all(|v| v.is_finite()));
            let mut err = 0f64;
            let mut norm = 0f64;
            for (&a, &b) in got.iter().zip(reference) {
                err += (a as f64 - b as f64).powi(2);
                norm += (b as f64).powi(2);
                worst_abs = worst_abs.max((a - b).abs());
            }
            worst_rel = worst_rel.max((err / norm.max(f64::MIN_POSITIVE)).sqrt());
            anyhow::ensure!(argmax(&got) == argmax(reference) && worst_rel <= 2e-3 && worst_abs <= 2e-2,
                "decode at {} argmax {} vs {}, worst relL2 {worst_rel:e} maxabs {worst_abs:e}", pos + 1, argmax(&got), argmax(reference));
        }
        eprintln!("fused sparse decode passed {} rows, worst relL2 {worst_rel:e} maxabs {worst_abs:e}", ids[3072..].len()/2);
        drop(snap);
        drop(m);
        rusting_strata::deepseek::mat::dev_free();
        return Ok(());
    }
    let mut times = Vec::new();
    for pair in ids[3072..].windows(2) {
        let start = Instant::now();
        let pos = m.verify_block(pair, &snap, &[0])?;
        if dump {
            use std::io::Write;
            let logits = m.read_verify_logits(&snap, 2)?;
            anyhow::ensure!(logits.iter().all(|v| v.is_finite()));
            let data: Vec<u8> = logits.into_iter().flat_map(f32::to_le_bytes).collect();
            std::io::stdout().lock().write_all(&data)?;
        } else if m.read_verify_logits_topk(&snap, 2, 1)?.is_none() {
            m.read_verify_logits(&snap, 2)?;
        }
        m.rollback_verify(&snap, pos, 1);
        times.push(start.elapsed().as_secs_f64()*1000.);
    }
    let warm = &mut times[3..];
    warm.sort_by(f64::total_cmp);
    eprintln!("verify2 median {:.2} ms p90 {:.2} ms", warm[warm.len()/2], warm[warm.len()*9/10]);
    drop(snap);
    drop(m);
    rusting_strata::deepseek::mat::dev_free();
    Ok(())
}
