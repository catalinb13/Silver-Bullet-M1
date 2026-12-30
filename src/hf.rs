//! Model downloads from Hugging Face for the chat page of `rustingstrata serve`. `HF_TOKEN`, if set, is sent for gated
//! and private repos.

use crate::serve::{models, shard_parts};
use anyhow::{Context, bail, ensure};
use std::io::{Read, Write};
use std::path::Path;
use std::sync::Mutex;
use std::time::Duration;

/// The running or last download, as the chat page shows it.
#[derive(Clone, Default, serde::Serialize)]
pub struct Progress {
    pub repo: String,
    pub file: String,
    pub done: u64,
    pub total: u64,
    pub running: bool,
    pub cancel: bool,
    pub error: Option<String>,
}

/// A GET with timeouts for a stalled connection: 30 s to connect, 60 s for the response and for each read of the
/// body (so a stalled download fails and can be cancelled), and `whole` for everything.
fn get(url: &str, whole: Option<Duration>) -> ureq::RequestBuilder<ureq::typestate::WithoutBody> {
    let s = Some(Duration::from_secs(60));
    let agent: ureq::Agent = ureq::Agent::config_builder().timeout_connect(Some(Duration::from_secs(30)))
        .timeout_recv_response(s).timeout_per_read(s).timeout_global(whole).build().into();
    let r = agent.get(url);
    match std::env::var("HF_TOKEN") { Ok(t) if !t.is_empty() => r.header("Authorization", format!("Bearer {t}")), _ => r }
}

/// "owner/name" with the characters Hugging Face allows, so it cannot change the URL it goes into.
pub fn valid_repo(r: &str) -> bool {
    let ok = |s: &str| !s.is_empty() && s != "." && s != ".." && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b));
    r.split_once('/').is_some_and(|(a, b)| ok(a) && ok(b))
}

/// The name a repo file is saved under: its last path component, if that is a plain .gguf file name. The name comes
/// from the repo, so `\` (a separator on Windows), `:` (a drive or stream on Windows) and control characters are
/// refused.
pub fn local_name(f: &str) -> Option<&str> {
    let n = f.rsplit('/').next()?;
    (n.ends_with(".gguf") && !n.starts_with('.') && !n.chars().any(|c| c == '\\' || c == ':' || c.is_control()))
        .then_some(n)
}

/// FNV-1a: a hash that stays the same across builds, for file names.
fn fnv(s: &str) -> u64 { s.bytes().fold(0xcbf29ce484222325, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3)) }

/// Every file of `repo` with its size in bytes.
fn metadata(repo: &str) -> anyhow::Result<serde_json::Value> {
    ensure!(valid_repo(repo), "{repo:?} is not a Hugging Face repo name (owner/name)");
    let mut r = get(&format!("https://huggingface.co/api/models/{repo}?blobs=true"), Some(Duration::from_secs(60))).call()
        .with_context(|| format!("Hugging Face repo {repo} (check the name; a private or gated repo needs HF_TOKEN)"))?;
    let v: serde_json::Value = serde_json::from_str(&r.body_mut().read_to_string()?)?;
    Ok(v)
}

fn files(v: &serde_json::Value) -> anyhow::Result<Vec<(String, u64)>> {
    Ok(v["siblings"].as_array().context("no file list")?.iter()
        .filter_map(|s| Some((s["rfilename"].as_str()?.to_string(), s["size"].as_u64().unwrap_or(0)))).collect())
}

/// The models of `repo` as (file, bytes over all shards); see `serve::models`.
pub fn list(repo: &str) -> anyhow::Result<Vec<(String, u64)>> { Ok(models(&files(&metadata(repo)?)?)) }

/// The chat page also needs to know why the file picker is empty.
pub fn list_for_web(repo: &str) -> anyhow::Result<serde_json::Value> { Ok(crate::serve::hf_choices(&files(&metadata(repo)?)?)) }

fn manifest(v: &serde_json::Value, file: &str) -> anyhow::Result<Vec<(String,u64)>> {
    let all = files(v)?;
    let first = match shard_parts(file) {
        Some((stem,i,n)) => {
            ensure!((1..=n).contains(&i), "invalid split file {file}");
            format!("{stem}-00001-of-{n:05}.gguf")
        }
        None => file.to_string(),
    };
    let single = shard_parts(file).is_none() && file.ends_with(".gguf") && all.iter().any(|(f,_)| f == file);
    ensure!(single || models(&all).iter().any(|(f,_)| f == &first), "missing or incomplete model {file}");
    let mut selected: Vec<_> = all.into_iter().filter(|(f,_)| match shard_parts(file) {
        Some((stem,_,n)) => shard_parts(f).is_some_and(|(s,i,total)| s == stem && total == n && (1..=n).contains(&i)),
        None => f == file,
    }).collect();
    selected.sort();
    ensure!(selected.len() == shard_parts(file).map_or(1, |x| x.2 as usize), "duplicate model entries");
    Ok(selected)
}

use sha2::Digest;
enum Checksum { Lfs(sha2::Sha256), Git(sha1::Sha1) }
impl Checksum {
    fn new(info: &serde_json::Value, size: u64) -> anyhow::Result<(Self, &str)> {
        if let Some(digest) = info["lfs"]["sha256"].as_str() {
            ensure!(digest.len() == 64, "invalid LFS checksum");
            Ok((Self::Lfs(sha2::Sha256::new()), digest))
        } else {
            ensure!(info["lfs"].is_null(), "missing LFS checksum");
            let id = info["blobId"].as_str().context("missing Git blob ID")?;
            Ok((Self::Git(sha1::Sha1::new().chain_update(format!("blob {size}\0"))), id))
        }
    }
    fn update(&mut self, data: &[u8]) {
        match self { Self::Lfs(h) => h.update(data), Self::Git(h) => h.update(data) }
    }
    fn matches(self, expected: &str) -> bool {
        match self {
            Self::Lfs(h) => format!("{:x}",h.finalize()) == expected,
            Self::Git(h) => format!("{:x}",h.finalize()) == expected,
        }
    }
}

fn range_ok(value: &str, have: u64, size: u64) -> bool {
    size > have && value == format!("bytes {have}-{}/{size}", size-1)
}

/// Downloads `file` of `repo` (with the other shards of a split model) into `dir/<owner>`, without the repo's
/// folders, so the model list shows where it came from. A file already in `dir` itself (saved there before) stays.
/// Each file goes through a `.part` file that a later attempt resumes. `p` tracks the bytes; `p.cancel` stops it.
pub fn download(repo: &str, file: &str, dir: &Path, p: &Mutex<Progress>) -> anyhow::Result<()> {
    let v = metadata(repo)?;
    let rev = v["sha"].as_str().context("missing model revision")?;
    ensure!(rev.len() == 40 && rev.bytes().all(|b| b.is_ascii_hexdigit()), "invalid model revision");
    let want = manifest(&v, file)?;
    // `files` checked the repo name, so the owner is a plain folder name.
    let kept = want.iter().any(|(f, _)| local_name(f).is_some_and(|n| dir.join(n).is_file()));
    let dir = &if kept { dir.to_path_buf() } else { dir.join(repo.split('/').next().unwrap_or_default()) };
    std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    p.lock().unwrap().total = want.iter().map(|x| x.1).sum();
    let mut before = 0;
    let mut publish = Vec::new();
    let mut buf = vec![0; 1 << 20];
    for (f, size) in &want {
        let size = *size;
        let name = local_name(f).context("invalid model filename")?;
        ensure!(size > 0 && f.split('/').all(|c| !matches!(c, ""|"."|"..")), "invalid model metadata");
        let info = v["siblings"].as_array().unwrap().iter().find(|x| x["rfilename"] == f.as_str()).context("missing file")?;
        let (mut hash, expected) = Checksum::new(info, size)?;
        let dst = dir.join(name);
        let part = dir.join(format!("{name}.{:016x}.part", fnv(&format!("{repo}/{rev}/{f}"))));
        let existing = dst.try_exists()?;
        let source = if existing { &dst } else { &part };
        let mut have = 0;
        if source.try_exists()? {
            let mut input = std::fs::File::open(source)?;
            let len = input.metadata()?.len();
            ensure!(!existing || size == len, "{} exists with another size", dst.display());
            if len <= size {
                loop {
                    let n = input.read(&mut buf)?;
                    if n == 0 { break; }
                    hash.update(&buf[..n]);
                    have += n as u64;
                    let mut g = p.lock().unwrap();
                    ensure!(!g.cancel, "cancelled");
                    g.done = before + have;
                }
            }
        }
        if !existing && have < size {
            let encoded: String = f.bytes().map(|b| if b.is_ascii_alphanumeric() || b"/-._~".contains(&b) {
                (b as char).to_string()
            } else { format!("%{b:02X}") }).collect();
            let url = format!("https://huggingface.co/{repo}/resolve/{rev}/{encoded}");
            let r = get(&url,None).header("Range",format!("bytes={have}-")).call().with_context(|| format!("download {f}"))?;
            if r.status() == 206 {
                let range = r.headers().get("Content-Range").and_then(|h| h.to_str().ok()).unwrap_or("");
                ensure!(range_ok(range,have,size), "unexpected range for {f}: {range}");
            } else {
                ensure!(r.status() == 200, "unexpected response for {f}");
                have = 0;
                hash = Checksum::new(info,size)?.0;
            }
            let mut out = std::fs::OpenOptions::new().create(true).write(true).append(have > 0).truncate(have == 0).open(&part)?;
            let mut input = r.into_body().into_reader();
            loop {
                let n = input.read(&mut buf)?;
                if n == 0 { break; }
                ensure!(n as u64 <= size - have, "oversized response for {f}");
                out.write_all(&buf[..n])?;
                hash.update(&buf[..n]);
                have += n as u64;
                let mut g = p.lock().unwrap();
                g.done = before + have;
                if g.cancel { bail!("cancelled ({} kept for resume)", part.display()); }
            }
        }
        ensure!(have == size, "{f}: received {have} of {size} bytes");
        if !hash.matches(expected) {
            if !existing { std::fs::remove_file(&part)?; }
            bail!("{} does not match {repo} at {rev}", source.display());
        }
        if !existing { publish.push((part,dst)); }
        before += size;
    }
    // Publish the entry shard last, after verifying the complete set.
    for (part,dst) in publish.into_iter().rev() {
        std::fs::hard_link(&part, &dst)?;
        std::fs::remove_file(part)?;
    }
    Ok(())
}

#[test]
fn revision_integrity_and_split_selection() {
    use serde_json::json;
    let v = json!({"siblings":[{"rfilename":"m-00001-of-00002.gguf","size":1},
        {"rfilename":"m-00002-of-00002.gguf","size":2},{"rfilename":"m-00001-of-00003.gguf","size":3}]});
    assert_eq!(manifest(&v,"m-00002-of-00002.gguf").unwrap().len(),2);
    assert!(manifest(&v,"m-00001-of-00003.gguf").is_err());
    assert!(range_ok("bytes 5-9/10",5,10));
    assert!(!range_ok("bytes 0-9/10",5,10));
    let expected = format!("{:x}",sha2::Sha256::digest(b"abc"));
    for (data, valid) in [(b"abc",true),(b"abd",false)] {
        let mut h = Checksum::Lfs(sha2::Sha256::new());
        h.update(&data[..1]);
        h.update(&data[1..]);
        assert_eq!(h.matches(&expected),valid);
    }
}
