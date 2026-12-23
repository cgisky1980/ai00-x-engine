//! Model downloads from Hugging Face for the chat page of `ai00-engine serve`. `HF_TOKEN`, if set, is sent for gated
//! and private repos.

use crate::serve::{models, shard};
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
    /// `audio` for a voice-model install from `/api/audio/install`; absent for a chat-page GGUF download.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    /// Audio library entry id of an install running on this progress.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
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

/// Hugging Face endpoint used for API lookups and downloads; `HF_ENDPOINT` can point at a mirror
/// (for example `https://hf-mirror.com`), defaulting to `https://huggingface.co`.
pub fn endpoint() -> String {
    std::env::var("HF_ENDPOINT").ok().map(|s| s.trim().trim_end_matches('/').to_string()).filter(|s| !s.is_empty())
        .unwrap_or_else(|| "https://huggingface.co".to_string())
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
fn files(repo: &str) -> anyhow::Result<Vec<(String, u64)>> {
    ensure!(valid_repo(repo), "{repo:?} is not a Hugging Face repo name (owner/name)");
    let mut r = get(&format!("{}/api/models/{repo}?blobs=true", endpoint()), Some(Duration::from_secs(60))).call()
        .with_context(|| format!("Hugging Face repo {repo} (check the name; a private or gated repo needs HF_TOKEN)"))?;
    let v: serde_json::Value = serde_json::from_str(&r.body_mut().read_to_string()?)?;
    Ok(v["siblings"].as_array().context("no file list")?.iter()
        .filter_map(|s| Some((s["rfilename"].as_str()?.to_string(), s["size"].as_u64().unwrap_or(0)))).collect())
}

/// The models of `repo` as (file, bytes over all shards); see `serve::models`.
pub fn list(repo: &str) -> anyhow::Result<Vec<(String, u64)>> { Ok(models(&files(repo)?)) }

/// The chat page also needs to know why the file picker is empty.
pub fn list_for_web(repo: &str) -> anyhow::Result<serde_json::Value> { Ok(crate::serve::hf_choices(&files(repo)?)) }

/// [`list_for_web`] restricted to files under `prefix` (e.g. `llm/Qwen3.8-27B/` in the multi-model official repo).
pub fn list_for_web_prefix(repo: &str, prefix: &str) -> anyhow::Result<serde_json::Value> {
    let mut all = files(repo)?;
    if !prefix.is_empty() { all.retain(|(f, _)| f.starts_with(prefix)); }
    Ok(crate::serve::hf_choices(&all))
}

/// Downloads `file` of `repo` (with the other shards of a split model) into `dir/<owner>`, without the repo's
/// folders, so the model list shows where it came from. A file already in `dir` itself (saved there before) stays.
/// Each file goes through a `.part` file that a later attempt resumes. `p` tracks the bytes; `p.cancel` stops it.
pub fn download(repo: &str, file: &str, dir: &Path, p: &Mutex<Progress>) -> anyhow::Result<()> {
    let all = files(repo)?;
    let want: Vec<_> = all.into_iter().filter(|(f, _)| f.ends_with(".gguf") && match shard(file) {
        Some((stem, _)) => shard(f).is_some_and(|(s, _)| s == stem),
        None => f == file,
    }).collect();
    ensure!(!want.is_empty(), "{repo} has no model file {file}");
    // `files` checked the repo name, so the owner is a plain folder name.
    let kept = want.iter().any(|(f, _)| local_name(f).is_some_and(|n| dir.join(n).is_file()));
    let dir = &if kept { dir.to_path_buf() } else { dir.join(repo.split('/').next().unwrap_or_default()) };
    std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    p.lock().unwrap().total = want.iter().map(|x| x.1).sum();
    let mut before = 0;
    for (f, size) in &want {
        let name = local_name(f).with_context(|| format!("{repo} has a file name strata does not save: {f:?}"))?;
        // The .part name carries the repo and path, so a same-named file of another repo or folder is not resumed.
        let (dst, part) = (dir.join(name), dir.join(format!("{name}.{:016x}.part", fnv(&format!("{repo}/{f}")))));
        if let Ok(m) = std::fs::metadata(&dst) {
            ensure!(*size == 0 || m.len() == *size, "{} already exists with another size; move it away to download {f}", dst.display());
        } else {
            let mut have = std::fs::metadata(&part).map_or(0, |m| m.len());
            if have > *size && *size > 0 { have = 0; }  // not this file: start over
            if have < *size || *size == 0 {
                let url = format!("{}/{repo}/resolve/main/{f}", endpoint());
                let r = get(&url, None).header("Range", format!("bytes={have}-")).call().with_context(|| format!("download {f}"))?;
                if r.status() != 206 { have = 0; }  // the range was ignored: start over
                let mut out = std::fs::OpenOptions::new().create(true).write(true).append(have > 0).truncate(have == 0).open(&part)?;
                let (mut rd, mut buf) = (r.into_body().into_reader(), vec![0; 1 << 20]);
                loop {
                    let n = rd.read(&mut buf).with_context(|| format!("download {f}"))?;
                    if n == 0 { break; }
                    out.write_all(&buf[..n]).with_context(|| format!("write {}", part.display()))?;
                    have += n as u64;
                    let mut g = p.lock().unwrap();
                    g.done = before + have;
                    if g.cancel { bail!("cancelled ({} kept, the next download of this file resumes it)", part.display()); }
                }
            }
            ensure!(*size == 0 || have == *size, "{f}: received {have} of {size} bytes");
            std::fs::rename(&part, &dst)?;
        }
        before += size;
        p.lock().unwrap().done = before;
    }
    Ok(())
}

/// Downloads any file of `repo` (`file` is its repo-relative path, e.g. `tts/tokenizer/tokenizer.json`) into the exact
/// `dest` path, resuming a `.part` file left next to it. `base` is the bytes finished before this file and `total_all`
/// the overall total, so `p` carries whole-install progress. Returns the bytes of this file.
pub fn download_to(repo: &str, file: &str, dest: &Path, size: u64, p: &Mutex<Progress>, base: u64, total_all: u64) -> anyhow::Result<u64> {
    ensure!(valid_repo(repo), "{repo:?} is not a Hugging Face repo name (owner/name)");
    let parts: Vec<&str> = file.split('/').collect();
    let safe = !parts.is_empty() && parts.iter().all(|c| !c.is_empty() && *c != "." && *c != ".." && !c.contains('\\') && !c.contains(':') && !c.chars().any(char::is_control));
    ensure!(safe, "{repo} has a file path ai00-engine does not save: {file:?}");
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).with_context(|| format!("create {}", parent.display()))?;
    }
    if let Ok(m) = std::fs::metadata(dest) {
        if size == 0 || m.len() == size {
            let mut g = p.lock().unwrap();
            g.file = file.to_string();
            g.done = base + m.len().min(size);
            g.total = total_all;
            return Ok(m.len());
        }
        // A wrong-size leftover from an older library version is replaced.
        std::fs::remove_file(dest).with_context(|| format!("replace {}", dest.display()))?;
    }
    let mut part_name = dest.file_name().map(|n| n.to_os_string()).unwrap_or_default();
    part_name.push(".part");
    let part = dest.with_file_name(part_name);
    let mut have = std::fs::metadata(&part).map_or(0, |m| m.len());
    if size > 0 && have > size {
        have = 0;
        let _ = std::fs::remove_file(&part);
    }
    if size == 0 || have < size {
        let url = format!("{}/{repo}/resolve/main/{file}", endpoint());
        let r = get(&url, None).header("Range", format!("bytes={have}-")).call().with_context(|| format!("download {file}"))?;
        if r.status() != 206 { have = 0; }
        let mut out = std::fs::OpenOptions::new().create(true).write(true).append(have > 0).truncate(have == 0).open(&part)?;
        let (mut rd, mut buf) = (r.into_body().into_reader(), vec![0u8; 1 << 20]);
        loop {
            let n = rd.read(&mut buf).with_context(|| format!("download {file}"))?;
            if n == 0 { break; }
            out.write_all(&buf[..n]).with_context(|| format!("write {}", part.display()))?;
            have += n as u64;
            let mut g = p.lock().unwrap();
            g.file = file.to_string();
            g.done = base + have;
            g.total = total_all;
            if g.cancel { bail!("cancelled ({} kept, the next install resumes it)", part.display()); }
        }
    }
    ensure!(size == 0 || have == size, "{file}: received {have} of {size} bytes");
    std::fs::rename(&part, dest)?;
    let mut g = p.lock().unwrap();
    g.file = file.to_string();
    g.done = base + have;
    g.total = total_all;
    Ok(have)
}
