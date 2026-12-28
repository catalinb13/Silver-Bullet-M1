//! Bounded six-layer differential harness for the NemoChonk zero-copy prefix.
//!
//! Runs `nemo_slice` children sequentially (one model process at a time), keeps every run's
//! logits in memory, and compares each run against the 8 GB resident reference and against
//! same-configuration repeats. No logits or profile files are written.
//!
//! Usage:
//!   nemo_diff MODEL [--suite core|controls|all] [--only NAME] [--reps N]
//!                   [--route-diag] [--vocab 262144] [--timeout SECS]
//!                   [--allow-argmax-mismatch] [--allow-repeat-variation] [--allow-route-mismatch]
//!
//! `--route-diag` adds `STRATA_NEMO_ROUTE_DIAG=1 STRATA_NEMO_NO_VERIFY_GRAPH=1` to every
//! selected configuration. The diagnostic host-reads each MoE router's gate scores and
//! prints `ROUTE il= p0= t= pos= margin= kth_id= next_id= ids=[...] wts=[...]`, which this
//! harness summarizes and diffs across runs. It synchronizes after each MoE layer and
//! disables verify graphs, so use it separately from timing runs.
use anyhow::{anyhow, ensure, Context, Result};
use std::collections::BTreeMap;
use std::io::Read;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const VOCAB_DEFAULT: usize = 262144;
const EXPECTED_ROWS: usize = 54; // 27 overlapping verify pairs x 2 rows in nemo_slice
const PREFILL_TOKENS: usize = 3072;
const VERIFY_START: usize = PREFILL_TOKENS;

#[derive(Clone)]
struct Config {
    name: &'static str,
    env: Vec<(&'static str, String)>,
    reps: usize,
}

impl Config {
    fn core() -> Vec<Config> {
        vec![
            Config { name: "A_res_8GB", env: vec![("STRATA_DS_GPU_EXPERTS", "8".into())], reps: 2 },
            Config { name: "B_zc_off_1.5GB", env: vec![("STRATA_DS_GPU_EXPERTS", "1.5".into()), ("STRATA_NEMO_ZERO_COPY", "0".into())], reps: 2 },
            Config { name: "C_zc_on_4500", env: vec![("STRATA_DS_GPU_EXPERTS", "1.5".into()), ("STRATA_NEMO_ZERO_COPY_MB", "4500".into())], reps: 4 },
            Config { name: "D_zc_1600", env: vec![("STRATA_DS_GPU_EXPERTS", "1.5".into()), ("STRATA_NEMO_ZERO_COPY_MB", "1600".into())], reps: 2 },
            Config { name: "D_zc_3000", env: vec![("STRATA_DS_GPU_EXPERTS", "1.5".into()), ("STRATA_NEMO_ZERO_COPY_MB", "3000".into())], reps: 2 },
        ]
    }

    fn controls() -> Vec<Config> {
        let mk = |name: &'static str, base: &str, extra: &[(&'static str, &str)]| {
            let mut env = match base {
                "C" => vec![("STRATA_DS_GPU_EXPERTS", "1.5".into()), ("STRATA_NEMO_ZERO_COPY_MB", "4500".into())],
                _ => vec![("STRATA_DS_GPU_EXPERTS", "1.5".into()), ("STRATA_NEMO_ZERO_COPY", "0".into())],
            };
            for &(k, v) in extra {
                env.push((k, v.into()));
            }
            Config { name, env, reps: 1 }
        };
        vec![
            Config { name: "A_nograph", env: vec![("STRATA_DS_GPU_EXPERTS", "8".into()), ("STRATA_NEMO_NO_VERIFY_GRAPH", "1".into())], reps: 2 },
            Config { name: "A_groupverify", env: vec![("STRATA_DS_GPU_EXPERTS", "8".into()), ("STRATA_NEMO_GROUP_VERIFY", "1".into())], reps: 2 },
            mk("C_nograph", "C", &[("STRATA_NEMO_NO_VERIFY_GRAPH", "1")]),
            mk("C_groupverify", "C", &[("STRATA_NEMO_GROUP_VERIFY", "1")]),
            mk("C_hoststage0", "C", &[("STRATA_NEMO_HOST_STAGE", "0")]),
            mk("C_stagecache0", "C", &[("STRATA_NEMO_STAGE_CACHE", "0")]),
            mk("C_f16kv0", "C", &[("STRATA_NEMO_F16_KV", "0")]),
            mk("C_nograph_groupverify", "C", &[("STRATA_NEMO_NO_VERIFY_GRAPH", "1"), ("STRATA_NEMO_GROUP_VERIFY", "1")]),
            mk("B_nograph", "B", &[("STRATA_NEMO_NO_VERIFY_GRAPH", "1")]),
            mk("B_groupverify", "B", &[("STRATA_NEMO_GROUP_VERIFY", "1")]),
            mk("B_hoststage0", "B", &[("STRATA_NEMO_HOST_STAGE", "0")]),
            mk("B_stagecache0", "B", &[("STRATA_NEMO_STAGE_CACHE", "0")]),
            mk("B_f16kv0", "B", &[("STRATA_NEMO_F16_KV", "0")]),
        ]
    }
}

#[derive(Clone, Default)]
struct Regime {
    /// (resident pairs, total pairs, MiB) from the load line.
    resident: Option<(usize, usize, usize)>,
    /// (imported tensors, mapped layers, MiB) from the zero-copy line.
    mapped: Option<(usize, usize, usize)>,
    /// (budget MiB, skipped layers) when the mapping line says it was skipped.
    skipped: Option<(usize, usize)>,
    staged_mats: Option<usize>,
    staged_mib: Option<f64>,
}

struct Run {
    config: String,
    rep: usize,
    exit: Option<i32>,
    logits: Vec<f32>,
    regime: Regime,
    stderr: String,
    wall_ms: f64,
    mem_before_avail_kb: Option<u64>,
    mem_after_avail_kb: Option<u64>,
    pressure_before: String,
    pressure_after: String,
}

#[derive(Clone, Copy)]
struct RowDiff {
    ref_argmax: u32,
    obs_argmax: u32,
    ref_margin: f32,
    obs_margin: f32,
    row_rel_l2: f64,
    row_max_abs: f32,
}

struct Compare {
    rows: Vec<RowDiff>,
    argmax_matches: usize,
    rel_l2: f64,
    max_abs: f32,
    median_row_rel_l2: f64,
    finite: bool,
    /// Earliest differing f32 bit pattern: (row, column, ref, obs).
    first_bit_diff: Option<(usize, usize, f32, f32)>,
    differing_rows: usize,
}

fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn mem_available_kb() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            return rest.split_whitespace().next()?.parse().ok();
        }
    }
    None
}

fn pressure_memory() -> String {
    std::fs::read_to_string("/proc/pressure/memory")
        .map(|s| s.lines().next().unwrap_or("").trim().to_string())
        .unwrap_or_default()
}

fn parse_regime(stderr: &str) -> Regime {
    let mut r = Regime::default();
    for line in stderr.lines() {
        if let Some(i) = line.find("expert pairs resident on GPU") {
            let head = &line[..i];
            let ns: Vec<usize> = head
                .split_whitespace()
                .filter_map(|w| w.parse::<usize>().ok())
                .collect();
            let mib = line[i..]
                .split_once('(')
                .and_then(|(_, rest)| rest.split_whitespace().next())
                .and_then(|w| w.parse::<usize>().ok())
                .unwrap_or(0);
            if let Some(&total) = ns.last() {
                let ok = if ns.len() >= 2 { ns[ns.len() - 2] } else { 0 };
                r.resident = Some((ok, total, mib));
            }
        } else if let Some(i) = line.find("zero-copy mapped ") {
            let rest = &line[i + "zero-copy mapped ".len()..];
            let tensors = rest.split_whitespace().next().and_then(|w| w.parse::<usize>().ok());
            let layers = rest
                .split_once('(')
                .and_then(|(_, r)| r.split_whitespace().next())
                .and_then(|w| w.parse::<usize>().ok());
            let mib = rest
                .split_once("layers,")
                .and_then(|(_, r)| r.split_whitespace().next())
                .and_then(|w| w.parse::<usize>().ok());
            if let (Some(t), Some(l), Some(m)) = (tensors, layers, mib) {
                r.mapped = Some((t, l, m));
            }
        } else if let Some(i) = line.find("zero-copy expert mapping skipped (") {
            let rest = &line[i + "zero-copy expert mapping skipped (".len()..];
            if let Some((budget_s, after)) = rest.split_once(" MiB budget, ") {
                let budget = budget_s.trim().parse::<usize>().ok();
                let layers = after.split_whitespace().next().and_then(|w| w.parse::<usize>().ok());
                if let (Some(b), Some(l)) = (budget, layers) {
                    r.skipped = Some((b, l));
                }
            }
        } else if line.starts_with("STAGE_PROF ") {
            let get_usize = |key: &str| {
                line.split_whitespace()
                    .find_map(|w| w.strip_prefix(key))
                    .and_then(|v| v.parse::<usize>().ok())
            };
            let get_f64 = |key: &str| {
                line.split_whitespace()
                    .find_map(|w| w.strip_prefix(key))
                    .and_then(|v| v.parse::<f64>().ok())
            };
            r.staged_mats = get_usize("staged_mats=");
            r.staged_mib = get_f64("staged_MiB=");
        }
    }
    r
}

fn regime_summary(r: &Regime) -> String {
    let resident = r
        .resident
        .map(|(ok, total, mib)| format!("resident {ok}/{total} pairs ({mib} MiB)"))
        .unwrap_or_else(|| "resident n/a".into());
    let mapped = r
        .mapped
        .map(|(t, l, m)| format!("zc mapped {l} layers/{t} tensors ({m} MiB)"))
        .unwrap_or_else(|| "zc mapped 0 layers".into());
    let skipped = r
        .skipped
        .map(|(b, l)| format!(", zc skipped {l} layers @ {b} MiB"))
        .unwrap_or_default();
    let staged = r
        .staged_mats
        .map(|m| format!(", stage_prof staged_mats={m} MiB={:.1}", r.staged_mib.unwrap_or(0.0)))
        .unwrap_or_default();
    format!("{resident}, {mapped}{skipped}{staged}")
}

/// Fail when a configuration did not exercise the regime it claims to test: resident reference must preload all
/// pairs, spilled configurations must actually spill, zero-copy-off must map nothing and zero-copy-on must map at
/// least one spilled layer.
fn validate_regime(cfg: &Config, run: &Run) -> Result<()> {
    let env = |key: &str| cfg.env.iter().find(|(k, _)| *k == key).map(|(_, v)| v.as_str());
    let res_gb = env("STRATA_DS_GPU_EXPERTS").and_then(|v| v.parse::<f64>().ok());
    let zero_copy_off = env("STRATA_NEMO_ZERO_COPY") == Some("0");
    let zc_budget = env("STRATA_NEMO_ZERO_COPY_MB").and_then(|v| v.parse::<usize>().ok());
    let (ok, total, _) = run
        .regime
        .resident
        .with_context(|| format!("{} rep {}: missing expert resident line", cfg.name, run.rep + 1))?;
    ensure!(ok <= total && total > 0, "{} rep {}: invalid resident count {ok}/{total}", cfg.name, run.rep + 1);
    let mapped_layers = run.regime.mapped.map_or(0, |(_, l, _)| l);
    if res_gb.is_some_and(|g| g >= 8.0) {
        ensure!(
            ok == total,
            "{} rep {}: expected all {total} expert pairs resident at {res_gb:?} GB, got {ok} (spills must not occur in the resident reference)",
            cfg.name,
            run.rep + 1
        );
        ensure!(mapped_layers == 0, "{} rep {}: resident reference mapped {mapped_layers} spilled layers", cfg.name, run.rep + 1);
    } else if res_gb.is_some() {
        ensure!(
            ok < total,
            "{} rep {}: expected spilled experts at {res_gb:?} GB, but all {ok}/{total} pairs were resident",
            cfg.name,
            run.rep + 1
        );
        if zero_copy_off {
            ensure!(mapped_layers == 0, "{} rep {}: zero-copy disabled but mapped {mapped_layers} layers", cfg.name, run.rep + 1);
        } else {
            let skipped = run
                .regime
                .skipped
                .map(|(b, l)| format!(" (mapping skipped {l} layers @ {b} MiB)"))
                .unwrap_or_default();
            ensure!(
                mapped_layers > 0,
                "{} rep {}: zero-copy expected with budget {zc_budget:?} MB but mapped {mapped_layers} spilled layers{skipped}",
                cfg.name,
                run.rep + 1
            );
        }
    }
    if zero_copy_off {
        ensure!(mapped_layers == 0, "{} rep {}: zero-copy disabled but mapped {mapped_layers} layers", cfg.name, run.rep + 1);
    }
    Ok(())
}

fn slice_bin() -> std::path::PathBuf {
    if let Ok(p) = std::env::var("NEMO_SLICE_BIN") {
        return p.into();
    }
    let exe = std::env::current_exe().unwrap_or_default();
    let sib = exe.with_file_name("nemo_slice");
    if sib.is_file() {
        return sib;
    }
    "target/release/examples/nemo_slice".into()
}

fn spawn_run(model: &str, cfg: &Config, rep: usize, vocab: usize, timeout: Duration) -> Result<Run> {
    let before_avail = mem_available_kb();
    let before_press = pressure_memory();
    let mut cmd = Command::new("taskset");
    cmd.arg("-c").arg("2-9").arg(slice_bin()).arg(model);
    // Start from a clean STRATA environment so inherited experimental switches cannot
    // silently change configurations between runs.
    for (k, _) in std::env::vars() {
        if k.starts_with("STRATA_") {
            cmd.env_remove(&k);
        }
    }
    let base = [
        ("STRATA_NEMO_FAST", "1"),
        ("STRATA_VK_MM", "1"),
        ("STRATA_VK_COOP_A8", "1"),
        ("STRATA_DS_GPU", "1"),
        ("STRATA_DS_BACKEND", "vulkan"),
        ("STRATA_PRELOAD", "0"),
        ("STRATA_MAP_EXPERTS", "0"),
        ("STRATA_NEMO_CHUNK", "512"),
        ("STRATA_NEMO_FUSE_VERIFY", "1"),
        ("RAYON_NUM_THREADS", "7"),
        ("STRATA_SLICE_LAYERS", "6"),
        ("STRATA_SLICE_LOGITS", "1"),
    ];
    for (k, v) in base {
        cmd.env(k, v);
    }
    for (k, v) in &cfg.env {
        cmd.env(k, v);
    }
    cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    let t0 = Instant::now();
    let mut child = cmd.spawn().with_context(|| format!("spawn nemo_slice for {}", cfg.name))?;
    let mut out = child.stdout.take().ok_or_else(|| anyhow!("no stdout"))?;
    let mut err = child.stderr.take().ok_or_else(|| anyhow!("no stderr"))?;
    let out_handle = std::thread::spawn(move || {
        let mut v = Vec::new();
        let _ = out.read_to_end(&mut v);
        v
    });
    let err_handle = std::thread::spawn(move || {
        let mut s = String::new();
        let _ = err.read_to_string(&mut s);
        s
    });
    let mut timed_out = false;
    let status = loop {
        match child.try_wait()? {
            Some(s) => break Some(s),
            None => {
                if t0.elapsed() > timeout {
                    let _ = child.kill();
                    timed_out = true;
                    break child.try_wait().ok().flatten();
                }
                std::thread::sleep(Duration::from_millis(20));
            }
        }
    };
    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let raw = out_handle.join().unwrap_or_default();
    let stderr = err_handle.join().unwrap_or_default();
    let exit = status.and_then(|s| s.code());
    let after_avail = mem_available_kb();
    let after_press = pressure_memory();
    ensure!(!timed_out, "{} rep {} timed out after {:.0}s", cfg.name, rep + 1, timeout.as_secs_f64());
    ensure!(raw.len() % 4 == 0, "{} rep {} logits byte count {} not divisible by 4", cfg.name, rep + 1, raw.len());
    ensure!(!raw.is_empty(), "{} rep {} produced no logits; exit {:?}; stderr:\n{}", cfg.name, rep + 1, exit, stderr);
    let nfloats = raw.len() / 4;
    ensure!(
        nfloats == EXPECTED_ROWS * vocab,
        "{} rep {} produced {} logits floats ({} rows at vocab {vocab}); expected {} rows x {} = {} floats (check --vocab)",
        cfg.name, rep + 1, nfloats, nfloats / vocab, EXPECTED_ROWS, vocab, EXPECTED_ROWS * vocab
    );
    let logits: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let regime = parse_regime(&stderr);
    Ok(Run {
        config: cfg.name.to_string(),
        rep,
        exit,
        logits,
        regime,
        stderr,
        wall_ms,
        mem_before_avail_kb: before_avail,
        mem_after_avail_kb: after_avail,
        pressure_before: before_press,
        pressure_after: after_press,
    })
}

fn argmax_row(row: &[f32]) -> (u32, f32, f32) {
    let (mut i1, mut v1, mut v2) = (0usize, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for (i, &v) in row.iter().enumerate() {
        if v > v1 {
            v2 = v1;
            v1 = v;
            i1 = i;
        } else if v > v2 {
            v2 = v;
        }
    }
    (i1 as u32, v1, v1 - v2)
}

fn compare(ref_logits: &[f32], obs_logits: &[f32], vocab: usize) -> Compare {
    assert_eq!(ref_logits.len(), obs_logits.len(), "logit row counts differ");
    let mut rows = Vec::new();
    let (mut argmax_matches, mut finite) = (0usize, true);
    let (mut nd, mut nr, mut max_abs) = (0f64, 0f64, 0f32);
    let mut first_bit_diff = None;
    let mut differing_rows = 0usize;
    for (row_idx, (a, b)) in ref_logits.chunks_exact(vocab).zip(obs_logits.chunks_exact(vocab)).enumerate() {
        let (ra, _, rm) = argmax_row(a);
        let (oa, _, om) = argmax_row(b);
        let mut dd = 0f64;
        let mut rr = 0f64;
        let mut rmax = 0f32;
        let mut row_differs = false;
        for (col, (&x, &y)) in a.iter().zip(b).enumerate() {
            if !y.is_finite() {
                finite = false;
            }
            if x.to_bits() != y.to_bits() {
                row_differs = true;
                if first_bit_diff.is_none() {
                    first_bit_diff = Some((row_idx, col, x, y));
                }
            }
            let d = y - x;
            dd += (d as f64) * (d as f64);
            rr += (x as f64) * (x as f64);
            rmax = rmax.max(d.abs());
        }
        if row_differs {
            differing_rows += 1;
        }
        if ra == oa {
            argmax_matches += 1;
        }
        nd += dd;
        nr += rr;
        max_abs = max_abs.max(rmax);
        rows.push(RowDiff {
            ref_argmax: ra,
            obs_argmax: oa,
            ref_margin: rm,
            obs_margin: om,
            row_rel_l2: dd.sqrt() / rr.max(1e-30).sqrt(),
            row_max_abs: rmax,
        });
    }
    let median_row_rel_l2 = median(rows.iter().map(|d| d.row_rel_l2).collect());
    Compare {
        rows,
        argmax_matches,
        rel_l2: (nd / nr.max(1e-30)).sqrt(),
        max_abs,
        median_row_rel_l2,
        finite,
        first_bit_diff,
        differing_rows,
    }
}

fn parse_median(stderr: &str) -> String {
    stderr
        .lines()
        .find(|l| l.contains("verify2 median"))
        .map(|l| l.trim().to_string())
        .unwrap_or_else(|| "verify2 timing: n/a".into())
}

fn parse_prefill(stderr: &str) -> String {
    let ms: Vec<String> = stderr
        .lines()
        .filter_map(|l| l.strip_prefix("pp512 end="))
        .filter_map(|rest| rest.split_once(' ').map(|(_, ms)| ms.trim().trim_end_matches(" ms").to_string()))
        .collect();
    if ms.is_empty() { "pp=n/a".into() } else { format!("pp={}", ms.join("/")) }
}

#[derive(Clone)]
struct RouteRec {
    margin: f32,
    margin_bits: u32,
    kth_id: u32,
    next_id: u32,
    dev_match: bool,
    ids: Vec<u32>,
    wts_bits: Vec<u32>,
}

/// Key includes the occurrence of a `(layer, position)` record, so overlapping verify pairs that rerun the same
/// token at the same position are retained and compared occurrence-for-occurrence instead of overwriting.
type RouteKey = (usize, usize, usize);

fn parse_routes(stderr: &str) -> Result<BTreeMap<RouteKey, RouteRec>> {
    let mut out = BTreeMap::new();
    let mut occurrences: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    for line in stderr.lines().filter(|l| l.starts_with("ROUTE ")) {
        let get = |key: &str| -> Option<&str> { line.split_whitespace().find_map(|w| w.strip_prefix(key)) };
        let il = get("il=")
            .and_then(|v| v.parse::<usize>().ok())
            .with_context(|| format!("malformed ROUTE il: {line}"))?;
        let pos = get("pos=")
            .and_then(|v| v.parse::<usize>().ok())
            .with_context(|| format!("malformed ROUTE pos: {line}"))?;
        let margin_bits = get("margin_bits=")
            .and_then(|v| v.parse::<u32>().ok())
            .with_context(|| format!("ROUTE record lacks margin_bits: {line}"))?;
        let kth_id = get("kth_id=")
            .and_then(|v| v.parse::<u32>().ok())
            .with_context(|| format!("malformed ROUTE kth_id: {line}"))?;
        let next_id = get("next_id=")
            .and_then(|v| v.parse::<u32>().ok())
            .with_context(|| format!("malformed ROUTE next_id: {line}"))?;
        let dev_match = match get("dev_match=") {
            Some("true") => true,
            Some("false") => false,
            _ => return Err(anyhow!("ROUTE record lacks dev_match=true|false: {line}")),
        };
        let ids = line
            .split_once("ids=[")
            .and_then(|(_, r)| r.split_once(']'))
            .map(|(body, _)| body.split(',').filter_map(|x| x.trim().parse::<u32>().ok()).collect::<Vec<_>>())
            .with_context(|| format!("ROUTE record lacks ids=[...]: {line}"))?;
        let wts_bits = line
            .split_once("wts_bits=[")
            .and_then(|(_, r)| r.split_once(']'))
            .map(|(body, _)| body.split(',').filter_map(|x| x.trim().parse::<u32>().ok()).collect::<Vec<_>>())
            .with_context(|| format!("ROUTE record lacks wts_bits=[...]: {line}"))?;
        ensure!(
            wts_bits.len() == ids.len(),
            "ROUTE record has {} ids but {} weight bits: {line}",
            ids.len(),
            wts_bits.len()
        );
        let occ = occurrences.entry((il, pos)).or_insert(0);
        let key = (il, pos, *occ);
        *occ += 1;
        out.insert(
            key,
            RouteRec {
                margin: f32::from_bits(margin_bits),
                margin_bits,
                kth_id,
                next_id,
                dev_match,
                ids,
                wts_bits,
            },
        );
    }
    Ok(out)
}

fn print_route_diags(runs: &[Run]) -> Result<bool> {
    let mut maps = Vec::new();
    for (i, r) in runs.iter().enumerate() {
        let map = parse_routes(&r.stderr).with_context(|| format!("{} rep {}: route parse", r.config, r.rep + 1))?;
        if !map.is_empty() {
            maps.push((i, map));
        }
    }
    println!("\n=== route diagnostics ({} runs with ROUTE records) ===", maps.len());
    println!("  note: route diag serializes per MoE layer and disables verify graph; separate from timing");
    let mut structural_bad = maps.len() != runs.len();
    if structural_bad {
        println!(
            "  FLAGGED: only {}/{} runs emitted ROUTE records; a run with no records is missing",
            maps.len(),
            runs.len()
        );
    }
    for (ri, map) in &maps {
        let run = &runs[*ri];
        let records = map.len();
        let layers: std::collections::BTreeSet<usize> = map.keys().map(|k| k.0).collect();
        let dev_bad = map.values().filter(|r| !r.dev_match).count();
        let wts_bad = map
            .values()
            .filter(|r| r.wts_bits.iter().any(|&b| !f32::from_bits(b).is_finite()))
            .count();
        if dev_bad > 0 || wts_bad > 0 {
            structural_bad = true;
            println!(
                "  FLAGGED {} rep {}: dev_match failures {} and nonfinite weight records {}",
                run.config,
                run.rep + 1,
                dev_bad,
                wts_bad
            );
        }
        let mut tight: Vec<(&RouteKey, &RouteRec)> = map.iter().collect();
        tight.sort_by(|a, b| a.1.margin.total_cmp(&b.1.margin));
        let verify_tight: Vec<&(&RouteKey, &RouteRec)> = tight.iter().filter(|(k, _)| k.1 >= VERIFY_START).collect();
        let (first, first_verify) = (tight.first(), verify_tight.first());
        let key_s = |k: &RouteKey| format!("il={} pos={} occ={}", k.0, k.1, k.2);
        println!(
            "  {} rep {}: {} routed records across {} layers, dev_match failures {}; min margin {} margin_bits={:#010x} (kth {} next {}); min verify margin {} margin_bits={:#010x} (kth {} next {})",
            run.config,
            run.rep + 1,
            records,
            layers.len(),
            dev_bad,
            first.map(|x| key_s(x.0)).unwrap_or_else(|| "n/a".into()),
            first.map(|x| x.1.margin_bits).unwrap_or(0),
            first.map(|x| x.1.kth_id).unwrap_or(0),
            first.map(|x| x.1.next_id).unwrap_or(0),
            first_verify.map(|x| key_s(x.0)).unwrap_or_else(|| "n/a".into()),
            first_verify.map(|x| x.1.margin_bits).unwrap_or(0),
            first_verify.map(|x| x.1.kth_id).unwrap_or(0),
            first_verify.map(|x| x.1.next_id).unwrap_or(0),
        );
        let mut around: Vec<(&RouteKey, &RouteRec)> = map.iter().filter(|(k, _)| k.1 >= VERIFY_START).collect();
        around.sort_by(|a, b| a.1.margin.total_cmp(&b.1.margin));
        print!("    tightest verify routes:");
        for (k, rec) in around.iter().take(8) {
            print!(" il{}pos{}.occ{}(m={:.2e},{}v{})", k.0, k.1, k.2, rec.margin, rec.kth_id, rec.next_id);
        }
        println!();
    }
    for a in 0..maps.len() {
        for b in (a + 1)..maps.len() {
            let (ia, ma) = (&maps[a].0, &maps[a].1);
            let (ib, mb) = (&maps[b].0, &maps[b].1);
            let only_a: Vec<&RouteKey> = ma.keys().filter(|k| !mb.contains_key(*k)).collect();
            let only_b: Vec<&RouteKey> = mb.keys().filter(|k| !ma.contains_key(*k)).collect();
            let la: std::collections::BTreeSet<usize> = ma.keys().map(|k| k.0).collect();
            let lb: std::collections::BTreeSet<usize> = mb.keys().map(|k| k.0).collect();
            let missing_layers_a: Vec<usize> = lb.difference(&la).copied().collect();
            let missing_layers_b: Vec<usize> = la.difference(&lb).copied().collect();
            if !only_a.is_empty() || !only_b.is_empty() {
                structural_bad = true;
            }
            let mut set_diff = Vec::new();
            let mut order_diff = Vec::new();
            let mut margin_diff = Vec::new();
            let mut wts_diff = Vec::new();
            let mut wts_diff_count = 0usize;
            let mut dev_diff = 0usize;
            let mut shared = 0usize;
            for (k, ra) in ma {
                let Some(rb) = mb.get(k) else { continue };
                shared += 1;
                let (mut sa, mut sb) = (ra.ids.clone(), rb.ids.clone());
                sa.sort_unstable();
                sb.sort_unstable();
                if sa != sb {
                    set_diff.push((k.0, k.1, k.2, ra.margin, rb.margin, ra.kth_id, ra.next_id));
                } else if ra.ids != rb.ids {
                    order_diff.push((k.0, k.1, k.2, ra.margin, rb.margin));
                }
                if ra.margin_bits != rb.margin_bits {
                    margin_diff.push((k.0, k.1, k.2, ra.margin, rb.margin));
                }
                if ra.wts_bits != rb.wts_bits {
                    wts_diff_count += 1;
                    if wts_diff.len() < 8 {
                        wts_diff.push((k.0, k.1, k.2, ra.wts_bits.clone(), rb.wts_bits.clone()));
                    }
                }
                if ra.dev_match != rb.dev_match || !ra.dev_match || !rb.dev_match {
                    dev_diff += 1;
                }
            }
            let keys_differ = !only_a.is_empty() || !only_b.is_empty();
            if !keys_differ && set_diff.is_empty() && order_diff.is_empty() && margin_diff.is_empty() && wts_diff_count == 0 && dev_diff == 0 {
                println!(
                    "  route diff {} rep {} vs {} rep {}: bit-identical margins/weights/ids on {} shared records (keysets identical)",
                    runs[*ia].config, runs[*ia].rep + 1, runs[*ib].config, runs[*ib].rep + 1, shared
                );
                continue;
            }
            let prefill_margin = margin_diff.iter().filter(|x| x.1 < VERIFY_START).count();
            let verify_margin = margin_diff.len() - prefill_margin;
            println!(
                "  route diff {} rep {} vs {} rep {}: shared {} records; only A {} only B {} (missing layers A {:?} B {:?}); expert-set diffs {} ordered-only diffs {} margin-bit diffs {} (prefill {} verify {}) weight-bit diffs {} dev mismatches {}{}",
                runs[*ia].config, runs[*ia].rep + 1, runs[*ib].config, runs[*ib].rep + 1,
                shared, only_a.len(), only_b.len(), missing_layers_a, missing_layers_b,
                set_diff.len(), order_diff.len(), margin_diff.len(), prefill_margin, verify_margin,
                wts_diff_count, dev_diff,
                if keys_differ { " | FLAGGED: record sets differ, NOT bit-identical" } else { "" }
            );
            if !only_a.is_empty() || !only_b.is_empty() {
                println!(
                    "    missing keys (first 8): only A {:?} only B {:?}",
                    &only_a[..only_a.len().min(8)],
                    &only_b[..only_b.len().min(8)]
                );
            }
            set_diff.sort_by_key(|x| (x.0, x.1, x.2));
            for (il, pos, occ, ma_, mb_, ka, na) in set_diff.iter().take(12) {
                println!("    set il={il} pos={pos} occ={occ} margin {ma_:.3e}->{mb_:.3e} kth {ka} next {na}");
            }
            margin_diff.sort_by_key(|x| (x.0, x.1, x.2));
            for (il, pos, occ, ma_, mb_) in margin_diff.iter().take(6) {
                println!("    margin il={il} pos={pos} occ={occ} {ma_:.6e}->{mb_:.6e}");
            }
            for (il, pos, occ, wa, wb) in wts_diff.iter().take(4) {
                println!("    weights il={il} pos={pos} occ={occ} bits {wa:?} -> {wb:?}");
            }
            let verify_diffs: Vec<_> = set_diff.iter().filter(|x| x.1 >= VERIFY_START).collect();
            if !verify_diffs.is_empty() {
                println!("    verify-position route set diffs: {verify_diffs:?}");
            }
        }
    }
    Ok(structural_bad)
}

fn print_compare(label: &str, cmp: &Compare) {
    let rows = cmp.rows.len();
    println!(
        "  {label}: argmax {}/{rows} relL2 {:.6e} maxabs {:.6e} median_row_relL2 {:.4e} finite={} differing_rows={}",
        cmp.argmax_matches, cmp.rel_l2, cmp.max_abs, cmp.median_row_rel_l2, cmp.finite, cmp.differing_rows
    );
    if let Some((r, c, a, b)) = cmp.first_bit_diff {
        println!(
            "    earliest logit bit divergence: row {r} (pair {}, pair row {}) col {c}: ref {a:.6e} ({:#010x}) obs {b:.6e} ({:#010x})",
            r / 2, r % 2, a.to_bits(), b.to_bits()
        );
    }
    let mut diffs: Vec<(usize, &RowDiff)> = cmp.rows.iter().enumerate().filter(|(_, d)| d.ref_argmax != d.obs_argmax).collect();
    diffs.sort_by_key(|(r, _)| *r);
    if !diffs.is_empty() {
        let first = diffs[0].0;
        println!("    earliest argmax divergence: row {first} (verify pair {}, pair row {})", first / 2, first % 2);
        for (r, d) in diffs.iter().take(8) {
            println!(
                "    row {r:2} pair {:2} row {}: argmax ref {} -> obs {} | ref_margin {:.4e} obs_margin {:.4e} | row relL2 {:.4e} maxabs {:.4e}",
                r / 2, r % 2, d.ref_argmax, d.obs_argmax, d.ref_margin, d.obs_margin, d.row_rel_l2, d.row_max_abs
            );
        }
        print!("    per-row relL2: ");
        for (i, d) in cmp.rows.iter().enumerate() {
            print!("{i}:{:.2e} ", d.row_rel_l2);
        }
        println!();
    }
    let mut worst: Vec<(usize, &RowDiff)> = cmp.rows.iter().enumerate().collect();
    worst.sort_by(|a, b| b.1.row_rel_l2.total_cmp(&a.1.row_rel_l2));
    if let Some((r, d)) = worst.first() {
        println!(
            "    worst row: row {r} pair {} row {} row relL2 {:.4e} maxabs {:.4e} | argmax {}->{} ref_margin {:.4e} obs_margin {:.4e}",
            r / 2, r % 2, d.row_rel_l2, d.row_max_abs, d.ref_argmax, d.obs_argmax, d.ref_margin, d.obs_margin
        );
    }
    // Global smallest top-two margins in the reference identify near-tie predictions.
    let mut tight: Vec<(usize, f32, u32, f64)> = cmp
        .rows
        .iter()
        .enumerate()
        .map(|(r, d)| (r, d.ref_margin, d.ref_argmax, d.row_rel_l2))
        .collect();
    tight.sort_by(|a, b| a.1.total_cmp(&b.1));
    let tight_s: Vec<String> = tight
        .iter()
        .take(6)
        .map(|(r, m, a, e)| format!("row{r}(margin={m:.4e},argmax={a},err={e:.2e})"))
        .collect();
    println!("    tightest ref top-2 margins: {}", tight_s.join(", "));
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut model: Option<String> = None;
    let mut suite = "core".to_string();
    let mut only: Option<String> = None;
    let mut reps_override: Option<usize> = None;
    let mut route_diag = false;
    let mut allow_argmax_mismatch = false;
    let mut allow_repeat_variation = false;
    let mut allow_route_mismatch = false;
    let mut vocab = VOCAB_DEFAULT;
    let mut timeout = Duration::from_secs(240);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--suite" => suite = args.next().ok_or_else(|| anyhow!("--suite needs value"))?,
            "--only" => only = args.next(),
            "--reps" => reps_override = Some(args.next().ok_or_else(|| anyhow!("--reps needs value"))?.parse()?),
            "--route-diag" => route_diag = true,
            "--vocab" => vocab = args.next().ok_or_else(|| anyhow!("--vocab needs value"))?.parse()?,
            "--timeout" => {
                let s: u64 = args.next().ok_or_else(|| anyhow!("--timeout needs value"))?.parse()?;
                timeout = Duration::from_secs(s);
            }
            "--allow-argmax-mismatch" => allow_argmax_mismatch = true,
            "--allow-repeat-variation" => allow_repeat_variation = true,
            "--allow-route-mismatch" => allow_route_mismatch = true,
            x if x.starts_with("--") => return Err(anyhow!("unknown flag {x}")),
            x => {
                ensure!(model.is_none(), "multiple model paths");
                model = Some(x.to_string());
            }
        }
    }
    let usage = "usage: nemo_diff MODEL [--suite core|controls|all] [--only NAME] [--reps N] [--route-diag] [--vocab 262144] [--timeout SECS] [--allow-argmax-mismatch] [--allow-repeat-variation] [--allow-route-mismatch]";
    let model = model.ok_or_else(|| anyhow!("{usage}"))?;
    ensure!(std::path::Path::new(&model).is_file(), "model not readable: {model}");
    ensure!(
        vocab == VOCAB_DEFAULT,
        "--vocab {vocab} does not match the bounded harness expectation {VOCAB_DEFAULT} (54 rows x {VOCAB_DEFAULT})"
    );
    let mut configs = match suite.as_str() {
        "core" => Config::core(),
        "controls" => Config::controls(),
        "all" => {
            let mut v = Config::core();
            v.extend(Config::controls());
            v
        }
        other => return Err(anyhow!("unknown suite {other}")),
    };
    if let Some(o) = &only {
        configs.retain(|c| c.name.contains(o.as_str()));
        ensure!(!configs.is_empty(), "--only {o} matched no configurations");
    }
    // Every suite compares against A; include one resident reference run when the suite
    // (e.g. controls) did not already list it.
    if !configs.iter().any(|c| c.name == "A_res_8GB") {
        configs.insert(0, Config { name: "A_res_8GB", env: vec![("STRATA_DS_GPU_EXPERTS", "8".into())], reps: 1 });
    }
    if let Some(n) = reps_override {
        for c in &mut configs {
            c.reps = n;
        }
    }
    if route_diag {
        // Host readback is legal only outside a captured verify graph; the diagnostic
        // also synchronizes after every MoE layer, so never mix it into timing runs.
        for c in &mut configs {
            c.env.push(("STRATA_NEMO_ROUTE_DIAG", "1".into()));
            c.env.push(("STRATA_NEMO_NO_VERIFY_GRAPH", "1".into()));
        }
    }
    println!("nemo_diff: {} configs, vocab {vocab}, slice {}", configs.len(), slice_bin().display());
    let mut runs: Vec<Run> = Vec::new();
    let run_start = Instant::now();
    for cfg in &configs {
        for rep in 0..cfg.reps {
            print!("[{}] rep {}/{} running... ", cfg.name, rep + 1, cfg.reps);
            use std::io::Write;
            std::io::stdout().flush().ok();
            let run = spawn_run(&model, cfg, rep, vocab, timeout)?;
            let finite = run.logits.iter().all(|v| v.is_finite());
            let rows = run.logits.len() / vocab;
            let avail_mb = |kb: Option<u64>| kb.map(|k| k / 1024).unwrap_or(0);
            println!(
                "exit {:?} {:.0} ms rows {} finite={} MemAvail {}->{} MiB | {} | {} | {}",
                run.exit,
                run.wall_ms,
                rows,
                finite,
                avail_mb(run.mem_before_avail_kb),
                avail_mb(run.mem_after_avail_kb),
                parse_prefill(&run.stderr),
                parse_median(&run.stderr),
                regime_summary(&run.regime)
            );
            println!("    pressure before {} after {}", run.pressure_before, run.pressure_after);
            ensure!(finite, "{} rep {} produced nonfinite logits", cfg.name, rep + 1);
            ensure!(run.exit == Some(0), "{} rep {} exit {:?}; stderr tail:\n{}", cfg.name, rep + 1, run.exit, run.stderr);
            ensure!(rows == EXPECTED_ROWS, "{} rep {} produced {} logit rows, expected {EXPECTED_ROWS} (check --vocab)", cfg.name, rep + 1, rows);
            validate_regime(cfg, &run)?;
            runs.push(run);
        }
    }
    let ref_idx = runs.iter().position(|r| r.config == "A_res_8GB").ok_or_else(|| anyhow!("A_res_8GB reference missing"))?;
    let ref_logits = runs[ref_idx].logits.clone();
    let rows = ref_logits.len() / vocab;
    ensure!(rows == EXPECTED_ROWS, "reference has {rows} rows, expected {EXPECTED_ROWS}");
    ensure!(runs.iter().all(|r| r.logits.len() == ref_logits.len()), "runs produced different logit row counts");
    println!("\n=== comparison against {} (rep {}) ===", runs[ref_idx].config, runs[ref_idx].rep + 1);
    let mut repeat_floor_rel = 0f64;
    let mut repeat_floor_abs = 0f32;
    let mut summaries: Vec<(usize, Compare)> = Vec::new();
    for (ri, run) in runs.iter().enumerate() {
        if ri == ref_idx {
            continue;
        }
        let cmp = compare(&ref_logits, &run.logits, vocab);
        print_compare(&format!("{} rep {} vs reference", run.config, run.rep + 1), &cmp);
        summaries.push((ri, cmp));
    }
    println!("\n=== repeat variation (same config, first rep vs later reps) ===");
    let mut first_of: BTreeMap<String, usize> = BTreeMap::new();
    let mut any_repeat_variation = false;
    for (ri, run) in runs.iter().enumerate() {
        if let Some(&fi) = first_of.get(&run.config) {
            if fi != ri {
                let cmp = compare(&runs[fi].logits, &run.logits, vocab);
                let varies = cmp.first_bit_diff.is_some() || cmp.argmax_matches != rows || !cmp.finite;
                if varies {
                    any_repeat_variation = true;
                    println!("  {} rep {} vs rep 1: NONZERO VARIATION", run.config, run.rep + 1);
                } else {
                    println!("  {} rep {} vs rep 1: bit-identical", run.config, run.rep + 1);
                }
                print_compare("same-config", &cmp);
                if run.config.starts_with('A') || run.config == "A_res_8GB" {
                    repeat_floor_rel = repeat_floor_rel.max(cmp.rows.iter().map(|d| d.row_rel_l2).fold(0.0, f64::max));
                    repeat_floor_abs = repeat_floor_abs.max(cmp.max_abs);
                }
            }
        } else {
            first_of.insert(run.config.clone(), ri);
        }
    }
    println!("\n=== divergence screen (outlier rows vs same-config repeat variation) ===");
    println!("reference repeat floor (resident configs): max row relL2 {repeat_floor_rel:.6e}, max maxabs {repeat_floor_abs:.6e}");
    for (ri, cmp) in &summaries {
        let run = &runs[*ri];
        // A row is an anomaly when argmax changes or its relative error departs from both
        // the repeat noise floor and this comparison's own ordinary row-error scale. This
        // separates deterministic arithmetic differences between paths from an outlier.
        let threshold = (repeat_floor_rel * 4.0).max(cmp.median_row_rel_l2 * 8.0).max(1e-4);
        let first_err = cmp.rows.iter().enumerate().find(|(_, d)| d.ref_argmax != d.obs_argmax || d.row_rel_l2 > threshold);
        match first_err {
            Some((r, d)) => println!(
                "  {} rep {}: first anomaly row {r} (pair {}, pair row {}) argmax {}->{} row_relL2 {:.4e} maxabs {:.4e} margins {:.4e}->{:.4e} (threshold relL2 {:.4e})",
                run.config, run.rep + 1, r / 2, r % 2, d.ref_argmax, d.obs_argmax, d.row_rel_l2, d.row_max_abs, d.ref_margin, d.obs_margin, threshold
            ),
            None => println!(
                "  {} rep {}: no outlier rows (median row relL2 {:.4e}, argmax-diff rows {})",
                run.config, run.rep + 1, cmp.median_row_rel_l2, cmp.rows.iter().filter(|d| d.ref_argmax != d.obs_argmax).count()
            ),
        }
    }
    let any_mismatch = summaries.iter().any(|(_, c)| c.argmax_matches != rows);
    let route_bad = if route_diag {
        print_route_diags(&runs)?
    } else {
        false
    };
    println!(
        "\ntotal wall {:.1}s for {} runs; any argmax mismatch vs reference: {}; any same-config repeat variation: {}; route structural issues: {}",
        run_start.elapsed().as_secs_f64(),
        runs.len(),
        any_mismatch,
        any_repeat_variation,
        route_bad
    );
    let mut failures = Vec::new();
    if any_mismatch && !allow_argmax_mismatch {
        failures.push("argmax mismatch vs reference (pass --allow-argmax-mismatch to report without failing)".to_string());
    }
    if any_repeat_variation && !allow_repeat_variation {
        failures.push("nonzero same-config repeat variation (pass --allow-repeat-variation to report without failing)".to_string());
    }
    if route_bad && !allow_route_mismatch {
        failures.push("route diagnostics flagged missing records/layers or dev_match failures (pass --allow-route-mismatch to report without failing)".to_string());
    }
    if !failures.is_empty() {
        return Err(anyhow!("nemo_diff FAILED: {}", failures.join("; ")));
    }
    Ok(())
}
