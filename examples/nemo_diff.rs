//! Bounded six-layer differential harness for the NemoChonk zero-copy prefix.
//!
//! Runs `nemo_slice` children sequentially (one model process at a time), keeps every run's
//! logits in memory, and compares each run against the 8 GB resident reference and against
//! same-configuration repeats. No logits or profile files are written.
//!
//! Usage:
//!   nemo_diff MODEL [--suite core|controls|all] [--only NAME] [--reps N]
//!                   [--route-diag] [--vocab 262144] [--timeout SECS]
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
            Config { name: "D_zc_1600", env: vec![("STRATA_DS_GPU_EXPERTS", "1.5".into()), ("STRATA_NEMO_ZERO_COPY_MB", "1600".into())], reps: 1 },
            Config { name: "D_zc_3000", env: vec![("STRATA_DS_GPU_EXPERTS", "1.5".into()), ("STRATA_NEMO_ZERO_COPY_MB", "3000".into())], reps: 1 },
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

struct Run {
    config: String,
    rep: usize,
    exit: Option<i32>,
    logits: Vec<f32>,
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
    ensure!(nfloats % vocab == 0, "{} rep {} logits {} floats not a multiple of vocab {vocab}", cfg.name, rep + 1, nfloats);
    let logits: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    Ok(Run {
        config: cfg.name.to_string(),
        rep,
        exit,
        logits,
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
    let mut rows = Vec::new();
    let (mut argmax_matches, mut finite) = (0usize, true);
    let (mut nd, mut nr, mut max_abs) = (0f64, 0f64, 0f32);
    for (a, b) in ref_logits.chunks_exact(vocab).zip(obs_logits.chunks_exact(vocab)) {
        let (ra, _, rm) = argmax_row(a);
        let (oa, _, om) = argmax_row(b);
        let mut dd = 0f64;
        let mut rr = 0f64;
        let mut rmax = 0f32;
        for (&x, &y) in a.iter().zip(b) {
            if !y.is_finite() {
                finite = false;
            }
            let d = y - x;
            dd += (d as f64) * (d as f64);
            rr += (x as f64) * (x as f64);
            rmax = rmax.max(d.abs());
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

fn parse_mapped(stderr: &str) -> String {
    stderr
        .lines()
        .find(|l| l.contains("zero-copy") || l.contains("expert pairs resident"))
        .map(|l| l.trim().to_string())
        .unwrap_or_default()
}

#[derive(Clone)]
struct RouteRec {
    margin: f32,
    kth_id: u32,
    next_id: u32,
    ids: Vec<u32>,
}

fn parse_routes(stderr: &str) -> BTreeMap<(usize, usize), RouteRec> {
    let mut out = BTreeMap::new();
    for line in stderr.lines().filter(|l| l.starts_with("ROUTE ")) {
        let get = |key: &str| -> Option<&str> { line.split_whitespace().find_map(|w| w.strip_prefix(key)) };
        let (Some(il), Some(pos)) = (get("il="), get("pos=")) else { continue };
        let (Ok(il), Ok(pos)) = (il.parse::<usize>(), pos.parse::<usize>()) else { continue };
        let margin = get("margin=").and_then(|v| v.parse().ok()).unwrap_or(f32::NAN);
        let kth_id = get("kth_id=").and_then(|v| v.parse().ok()).unwrap_or(u32::MAX);
        let next_id = get("next_id=").and_then(|v| v.parse().ok()).unwrap_or(u32::MAX);
        let ids = line
            .split_once("ids=[")
            .and_then(|(_, r)| r.split_once(']'))
            .map(|(body, _)| body.split(',').filter_map(|x| x.trim().parse::<u32>().ok()).collect::<Vec<_>>())
            .unwrap_or_default();
        out.insert((il, pos), RouteRec { margin, kth_id, next_id, ids });
    }
    out
}

fn print_compare(label: &str, cmp: &Compare) {
    let rows = cmp.rows.len();
    println!(
        "  {label}: argmax {}/{rows} relL2 {:.6e} maxabs {:.6e} median_row_relL2 {:.4e} finite={}",
        cmp.argmax_matches, cmp.rel_l2, cmp.max_abs, cmp.median_row_rel_l2, cmp.finite
    );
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

fn print_route_diags(runs: &[Run]) {
    let maps: Vec<(usize, BTreeMap<(usize, usize), RouteRec>)> = runs
        .iter()
        .enumerate()
        .map(|(i, r)| (i, parse_routes(&r.stderr)))
        .filter(|(_, m)| !m.is_empty())
        .collect();
    println!("\n=== route diagnostics ({} runs with ROUTE records) ===", maps.len());
    for (ri, map) in &maps {
        let run = &runs[*ri];
        let mut tight: Vec<(&(usize, usize), &RouteRec)> = map.iter().collect();
        tight.sort_by(|a, b| a.1.margin.total_cmp(&b.1.margin));
        let verify_tight: Vec<&(&(usize, usize), &RouteRec)> = tight.iter().filter(|(k, _)| k.1 >= VERIFY_START).collect();
        let (first, first_verify) = (tight.first(), verify_tight.first());
        println!(
            "  {} rep {}: {} routed tokens; min margin overall il={} pos={} margin={:.3e} (kth {} next {}); min verify margin il={} pos={} margin={:.3e} (kth {} next {})",
            run.config, run.rep + 1, map.len(),
            first.map(|x| x.0.0).unwrap_or(0), first.map(|x| x.0.1).unwrap_or(0), first.map(|x| x.1.margin).unwrap_or(f32::NAN),
            first.map(|x| x.1.kth_id).unwrap_or(0), first.map(|x| x.1.next_id).unwrap_or(0),
            first_verify.map(|x| x.0.0).unwrap_or(0), first_verify.map(|x| x.0.1).unwrap_or(0), first_verify.map(|x| x.1.margin).unwrap_or(f32::NAN),
            first_verify.map(|x| x.1.kth_id).unwrap_or(0), first_verify.map(|x| x.1.next_id).unwrap_or(0),
        );
        let mut around: Vec<(&(usize, usize), &RouteRec)> = map.iter().filter(|(k, _)| k.1 >= VERIFY_START).collect();
        around.sort_by(|a, b| a.1.margin.total_cmp(&b.1.margin));
        print!("    tightest verify routes:");
        for (k, rec) in around.iter().take(8) {
            print!(" il{}pos{}(m={:.2e},{}v{})", k.0, k.1, rec.margin, rec.kth_id, rec.next_id);
        }
        println!();
    }
    for a in 0..maps.len() {
        for b in (a + 1)..maps.len() {
            let (ma, mb) = (&maps[a].1, &maps[b].1);
            let mut set_diff = Vec::new();
            let mut order_diff = Vec::new();
            let mut margin_diff = Vec::new();
            for (k, ra) in ma {
                let Some(rb) = mb.get(k) else { continue };
                let (mut sa, mut sb) = (ra.ids.clone(), rb.ids.clone());
                sa.sort_unstable();
                sb.sort_unstable();
                if sa != sb {
                    set_diff.push((k.0, k.1, ra.margin, rb.margin, ra.kth_id, ra.next_id));
                } else if ra.ids != rb.ids {
                    order_diff.push((k.0, k.1, ra.margin, rb.margin));
                }
                if ra.margin.to_bits() != rb.margin.to_bits() {
                    margin_diff.push((k.1, k.0, ra.margin, rb.margin));
                }
            }
            if set_diff.is_empty() && order_diff.is_empty() && margin_diff.is_empty() {
                println!(
                    "  route diff {} rep {} vs {} rep {}: bit-identical margins/ids on {} shared tokens",
                    runs[maps[a].0].config, runs[maps[a].0].rep + 1,
                    runs[maps[b].0].config, runs[maps[b].0].rep + 1, ma.len()
                );
                continue;
            }
            let prefill_margin = margin_diff.iter().filter(|x| x.0 < VERIFY_START).count();
            let verify_margin = margin_diff.len() - prefill_margin;
            println!(
                "  route diff {} rep {} vs {} rep {}: expert-set diffs {} ordered-only diffs {} margin diffs {} (prefill {} verify {})",
                runs[maps[a].0].config, runs[maps[a].0].rep + 1,
                runs[maps[b].0].config, runs[maps[b].0].rep + 1,
                set_diff.len(), order_diff.len(), margin_diff.len(), prefill_margin, verify_margin
            );
            set_diff.sort_by_key(|x| (x.1, x.0));
            for (il, pos, ma_, mb_, ka, na) in set_diff.iter().take(12) {
                println!("    set il={il} pos={pos} margin {ma_:.3e}->{mb_:.3e} kth {ka} next {na}");
            }
            margin_diff.sort_by_key(|x| (x.0, x.1));
            for (pos, il, ma_, mb_) in margin_diff.iter().take(6) {
                println!("    margin il={il} pos={pos} {ma_:.6e}->{mb_:.6e}");
            }
            let verify_diffs: Vec<_> = set_diff.iter().filter(|x| x.1 >= VERIFY_START).collect();
            if !verify_diffs.is_empty() {
                println!("    verify-position route set diffs: {verify_diffs:?}");
            }
        }
    }
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut model: Option<String> = None;
    let mut suite = "core".to_string();
    let mut only: Option<String> = None;
    let mut reps_override: Option<usize> = None;
    let mut route_diag = false;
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
            x if x.starts_with("--") => return Err(anyhow!("unknown flag {x}")),
            x => {
                ensure!(model.is_none(), "multiple model paths");
                model = Some(x.to_string());
            }
        }
    }
    let usage = "usage: nemo_diff MODEL [--suite core|controls|all] [--only NAME] [--reps N] [--route-diag]";
    let model = model.ok_or_else(|| anyhow!("{usage}"))?;
    ensure!(std::path::Path::new(&model).is_file(), "model not readable: {model}");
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
            let avail_mb = |kb: Option<u64>| kb.map(|k| k / 1024).unwrap_or(0);
            println!(
                "exit {:?} {:.0} ms rows {} finite={} MemAvail {}->{} MiB | {} | {} | {}",
                run.exit,
                run.wall_ms,
                run.logits.len() / vocab,
                finite,
                avail_mb(run.mem_before_avail_kb),
                avail_mb(run.mem_after_avail_kb),
                parse_prefill(&run.stderr),
                parse_median(&run.stderr),
                parse_mapped(&run.stderr)
            );
            println!("    pressure before {} after {}", run.pressure_before, run.pressure_after);
            ensure!(finite, "{} rep {} produced nonfinite logits", cfg.name, rep + 1);
            ensure!(run.exit == Some(0), "{} rep {} exit {:?}; stderr tail:\n{}", cfg.name, rep + 1, run.exit, run.stderr);
            runs.push(run);
        }
    }
    let ref_idx = runs.iter().position(|r| r.config == "A_res_8GB").ok_or_else(|| anyhow!("A_res_8GB reference missing"))?;
    let ref_logits = runs[ref_idx].logits.clone();
    let rows = ref_logits.len() / vocab;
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
    for (ri, run) in runs.iter().enumerate() {
        if let Some(&fi) = first_of.get(&run.config) {
            if fi != ri {
                let cmp = compare(&runs[fi].logits, &run.logits, vocab);
                println!("  {} rep {} vs rep 1", run.config, run.rep + 1);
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
    if route_diag {
        print_route_diags(&runs);
    }
    println!("\ntotal wall {:.1}s for {} runs; any argmax mismatch vs reference: {}", run_start.elapsed().as_secs_f64(), runs.len(), any_mismatch);
    Ok(())
}
