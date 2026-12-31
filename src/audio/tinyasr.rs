//! TinyASR backend (TelegramMessenger/TinyASR): pure-Rust CPU INT4 Zipformer/Zapformer ASR in ~30-40 MiB
//! language packs, plus Silero VAD, optional tinylid spoken-language identification and tinypar paragraphing.
//!
//! The model folder (`--model-dir`) holds one or more language packs (`<lang>.tzf` or `<lang>.tzf.gz`, e.g.
//! `zh.tzf.gz`, `en-es-it-pt.tzf.gz`), `silero_vad.onnx(.gz)` (required) and optionally `tinylid.bin(.gz)` and
//! `tinypar.tpar(.gz)`. Packs are loaded on demand and the last used one stays resident, so a folder with several
//! packs serves every language they cover from one server.
//!
//! The HTTP API mirrors the Qwen3-ASR backend (`GET /health`, `POST /v1/asr[?language=en]` with raw little-endian
//! f32 16 kHz mono PCM -> `{"text": "..."}`). `language` accepts a pack code (`en`, `zh-Hans`, `yue`), a common
//! English language name (`English`, `Chinese`, `Cantonese`, ...) or a BCP-47 tag; without it tinylid picks a
//! language of the installed packs. Always CPU (`--gpu` is ignored).

use super::asr::AsrOptions;
use super::http::{read_request, respond_json};
use anyhow::{Context, Result, anyhow, bail, ensure};
use std::io::Read;
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// The TinyASR files found under a model dir. `packs` is non-empty when the dir looks like a TinyASR model.
pub struct TinyAsrLayout {
    /// Recognizer language packs (`*.tzf` / `*.tzf.gz`), sorted by file name.
    pub packs: Vec<PathBuf>,
    /// Silero VAD ONNX (`silero_vad*.onnx` / `.onnx.gz`); required by the recognizer.
    pub vad: Option<PathBuf>,
    /// Optional tinylid spoken-language identification model (`tinylid*.bin` / `.bin.gz`).
    pub lid: Option<PathBuf>,
    /// Optional tinypar paragraph / line-break model (`tinypar*.tpar` / `.tpar.gz`).
    pub para: Option<PathBuf>,
}

fn is_gz(p: &Path) -> bool {
    p.extension().is_some_and(|e| e.eq_ignore_ascii_case("gz"))
}

fn lower_name(p: &Path) -> Option<String> {
    p.file_name()
        .and_then(|n| n.to_str())
        .map(str::to_ascii_lowercase)
}

fn is_pack(p: &Path) -> bool {
    lower_name(p).is_some_and(|n| n.ends_with(".tzf") || n.ends_with(".tzf.gz"))
}

/// `zh.tzf.gz` -> `zh`, `en-es-it-pt.tzf` -> `en-es-it-pt`.
fn pack_name(p: &Path) -> String {
    let n = p.file_name().and_then(|x| x.to_str()).unwrap_or("tinyasr");
    let n = n.strip_suffix(".gz").unwrap_or(n);
    let n = n.strip_suffix(".tzf").unwrap_or(n);
    let n = n.strip_suffix(".TZF").unwrap_or(n);
    n.to_string()
}

/// Finds the TinyASR files under `model_dir`; `None` when there is no `.tzf` / `.tzf.gz` language pack.
pub fn detect(model_dir: &Path) -> Option<TinyAsrLayout> {
    let rd = std::fs::read_dir(model_dir).ok()?;
    let mut files: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    files.sort();
    let packs: Vec<PathBuf> = files.iter().filter(|p| is_pack(p)).cloned().collect();
    if packs.is_empty() {
        return None;
    }
    let find = |pred: &dyn Fn(&str) -> bool| {
        files
            .iter()
            .find(|p| lower_name(p).is_some_and(|n| pred(&n)))
            .cloned()
    };
    Some(TinyAsrLayout {
        packs,
        vad: find(&|n| {
            n.starts_with("silero") && (n.ends_with(".onnx") || n.ends_with(".onnx.gz"))
        }),
        lid: find(&|n| n.starts_with("tinylid") && (n.ends_with(".bin") || n.ends_with(".bin.gz"))),
        para: find(&|n| {
            n.starts_with("tinypar") && (n.ends_with(".tpar") || n.ends_with(".tpar.gz"))
        }),
    })
}

/// Reads a whole file, gunzipping it when its name ends with `.gz` (the upstream packs ship gzipped).
fn read_maybe_gz(path: &Path) -> Result<Vec<u8>> {
    let raw = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    if !is_gz(path) {
        return Ok(raw);
    }
    let mut out = Vec::with_capacity(raw.len() * 4 / 3);
    flate2::read::GzDecoder::new(&raw[..])
        .read_to_end(&mut out)
        .with_context(|| format!("gunzip {}", path.display()))?;
    Ok(out)
}

/// Loads the pack and Silero VAD; raw files stream off disk, gzipped ones are unpacked to memory once.
fn open_models(pack: &Path, vad: &Path) -> Result<tinyasr::Models> {
    let fail = |e: &str| anyhow!("TinyASR {}: {e}", pack.display());
    if is_gz(pack) || is_gz(vad) {
        let asr = read_maybe_gz(pack)?;
        let vad = read_maybe_gz(vad)?;
        tinyasr::Models::load(tinyasr::Files {
            asr: &asr,
            vad: &vad,
        })
        .map_err(&fail)
    } else {
        tinyasr::Models::load_file(pack, vad).map_err(fail)
    }
}

/// Case-insensitive code match, treating `-` and `_` alike (mirrors tinyasr's own language argument handling).
fn same_lang(a: &str, b: &str) -> bool {
    a.len() == b.len()
        && a.bytes().zip(b.bytes()).all(|(a, b)| {
            a.eq_ignore_ascii_case(&b) || (matches!(a, b'-' | b'_') && matches!(b, b'-' | b'_'))
        })
}

/// Whether a pack with `langs` recognizes `lang`: an exact code, or a plain code matched by a variant's base
/// (`zh` -> `zh-Hans`, `sr` -> `sr_latn`, `no` -> `no-Bokmål`), as tinyasr's `Transcription::new` does.
fn pack_has_lang(langs: &[String], lang: &str) -> bool {
    let lang = lang.trim();
    !lang.is_empty()
        && (langs.iter().any(|c| same_lang(c, lang))
            || langs.iter().any(|c| {
                c.split(['-', '_'])
                    .next()
                    .is_some_and(|b| same_lang(b, lang))
            }))
}

/// Common English language names -> language codes of the TinyASR packs (names as written in its model card).
const LANG_NAMES: &[(&str, &str)] = &[
    ("afrikaans", "af"),
    ("albanian", "sq"),
    ("amharic", "am"),
    ("arabic", "ar"),
    ("armenian", "hy"),
    ("assamese", "as"),
    ("azerbaijani", "az"),
    ("bashkir", "ba"),
    ("belarusian", "be"),
    ("bengali", "bn"),
    ("bosnian", "bs"),
    ("bulgarian", "bg"),
    ("burmese", "my"),
    ("cantonese", "yue"),
    ("catalan", "ca"),
    ("chinese", "zh"),
    ("chinese simplified", "zh-Hans"),
    ("chinese traditional", "zh-Hant"),
    ("simplified chinese", "zh-Hans"),
    ("traditional chinese", "zh-Hant"),
    ("mandarin", "zh"),
    ("croatian", "hr"),
    ("czech", "cs"),
    ("danish", "da"),
    ("dutch", "nl"),
    ("english", "en"),
    ("estonian", "et"),
    ("finnish", "fi"),
    ("french", "fr"),
    ("georgian", "ka"),
    ("german", "de"),
    ("greek", "el"),
    ("gujarati", "gu"),
    ("hebrew", "he"),
    ("hindi", "hi"),
    ("hungarian", "hu"),
    ("icelandic", "is"),
    ("indonesian", "id"),
    ("italian", "it"),
    ("japanese", "ja"),
    ("kannada", "kn"),
    ("kazakh", "kk"),
    ("khmer", "km"),
    ("korean", "ko"),
    ("kurdish", "ku"),
    ("kyrgyz", "ky"),
    ("lao", "lo"),
    ("latvian", "lv"),
    ("lithuanian", "lt"),
    ("macedonian", "mk"),
    ("malay", "ms"),
    ("malayalam", "ml"),
    ("marathi", "mr"),
    ("mongolian", "mn"),
    ("nepali", "ne"),
    ("norwegian", "no"),
    ("odia", "or"),
    ("oriya", "or"),
    ("persian", "fa"),
    ("farsi", "fa"),
    ("polish", "pl"),
    ("portuguese", "pt"),
    ("punjabi", "pa"),
    ("romanian", "ro"),
    ("russian", "ru"),
    ("serbian", "sr"),
    ("sinhala", "si"),
    ("slovak", "sk"),
    ("slovenian", "sl"),
    ("spanish", "es"),
    ("swahili", "sw"),
    ("swedish", "sv"),
    ("tagalog", "tl"),
    ("tajik", "tg"),
    ("tamil", "ta"),
    ("tatar", "tt"),
    ("telugu", "te"),
    ("thai", "th"),
    ("turkish", "tr"),
    ("turkmen", "tk"),
    ("ukrainian", "uk"),
    ("urdu", "ur"),
    ("uzbek", "uz"),
    ("vietnamese", "vi"),
];

/// Candidate language codes for a request value: the name alias first, then the raw value, then its base code
/// (`zh-CN` -> `zh`, `pt-BR` -> `pt`).
fn lang_candidates(raw: &str) -> Vec<String> {
    let raw = raw.trim();
    let mut out = Vec::new();
    let lower = raw.to_ascii_lowercase();
    if let Some((_, code)) = LANG_NAMES.iter().find(|(name, _)| *name == lower) {
        out.push((*code).to_string());
    }
    if !raw.is_empty() {
        out.push(raw.to_string());
    }
    if let Some(base) = raw
        .split(['-', '_'])
        .next()
        .filter(|b| !b.is_empty() && *b != raw && !b.eq_ignore_ascii_case(raw))
    {
        out.push(base.to_string());
    }
    out
}

struct Pack {
    path: PathBuf,
    name: String,
    langs: Vec<String>,
}

pub struct TinyAsr {
    packs: Vec<Pack>,
    /// Most recently loaded pack (index into `packs`) and its models; the server is single-threaded.
    active: Option<(usize, tinyasr::Models)>,
    vad: PathBuf,
    lid: Option<tinyasr::lid::Model>,
    para: Option<Vec<u8>>,
    beam: usize,
    threads: usize,
    pub name: String,
}

impl TinyAsr {
    pub fn load(opts: &AsrOptions) -> Result<Self> {
        let layout = detect(&opts.model_dir).with_context(|| {
            format!(
                "no TinyASR language pack (*.tzf / *.tzf.gz) in {}",
                opts.model_dir.display()
            )
        })?;
        let pack_paths: Vec<PathBuf> = match &opts.model {
            Some(p) => {
                ensure!(
                    p.is_file(),
                    "TinyASR language pack not found: {}",
                    p.display()
                );
                vec![p.clone()]
            }
            None => layout.packs.clone(),
        };
        let vad = layout.vad.with_context(|| {
            format!(
                "TinyASR needs silero_vad.onnx or silero_vad.onnx.gz in {}",
                opts.model_dir.display()
            )
        })?;
        let threads = std::env::var("AI00_TINYASR_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
            });
        let beam = std::env::var("AI00_TINYASR_BEAM")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(tinyasr::DEFAULT_BEAM)
            .max(1);
        let para = match &layout.para {
            Some(p) => Some(read_maybe_gz(p)?),
            None => None,
        };
        // Probe every pack once: loading validates it and tells its language codes (kept for routing requests).
        let mut packs = Vec::with_capacity(pack_paths.len());
        let mut active = None;
        for (i, path) in pack_paths.iter().enumerate() {
            let mut m = open_models(path, &vad)?;
            m.set_threads(threads);
            if let Some(pb) = &para {
                m.set_para(Some(pb))
                    .map_err(|e| anyhow!("TinyASR tinypar: {e}"))?;
            }
            let langs: Vec<String> = m.langs().into_iter().map(str::to_string).collect();
            let name = pack_name(path);
            crate::say!(
                "TinyASR pack loaded: {} (languages: {}, chunk {} ms)",
                path.display(),
                langs.join(", "),
                m.chunk_ms()
            );
            packs.push(Pack {
                path: path.clone(),
                name,
                langs,
            });
            if i == 0 {
                active = Some((0, m));
            }
        }
        let lid = match &layout.lid {
            Some(p) => {
                let bytes = read_maybe_gz(p)?;
                let mut lid = tinyasr::lid::Model::from_bytes(&bytes)
                    .map_err(|e| anyhow!("TinyASR tinylid {}: {e}", p.display()))?;
                // tinylid hears only the speech Silero VAD finds, so music and silence are left out.
                match read_maybe_gz(&vad)
                    .and_then(|bytes| lid.set_vad(&bytes).map_err(|e| anyhow!("tinylid VAD: {e}")))
                {
                    Ok(()) => {}
                    Err(e) => {
                        crate::say!("TinyASR tinylid: {e:#} (language detection without VAD)")
                    }
                }
                lid.set_threads(threads);
                crate::say!(
                    "TinyASR tinylid loaded: {} languages",
                    lid.languages().len()
                );
                Some(lid)
            }
            None => None,
        };
        let name = packs
            .iter()
            .map(|p| p.name.as_str())
            .collect::<Vec<_>>()
            .join("+");
        crate::say!(
            "ASR backend: TinyASR (CPU, threads={}, beam={}, packs={}, para={}, lid={})",
            threads,
            beam,
            packs.len(),
            para.is_some(),
            lid.is_some()
        );
        Ok(Self {
            packs,
            active,
            vad,
            lid,
            para,
            beam,
            threads,
            name,
        })
    }

    /// All language codes of every pack, deduplicated in pack order.
    pub fn languages(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for p in &self.packs {
            for l in &p.langs {
                if !out.iter().any(|x| same_lang(x, l)) {
                    out.push(l.clone());
                }
            }
        }
        out
    }

    fn available_langs(&self) -> String {
        self.packs
            .iter()
            .map(|p| format!("{}: {}", p.name, p.langs.join(", ")))
            .collect::<Vec<_>>()
            .join("; ")
    }

    fn load_pack(&self, idx: usize) -> Result<tinyasr::Models> {
        let mut m = open_models(&self.packs[idx].path, &self.vad)?;
        m.set_threads(self.threads);
        if let Some(pb) = &self.para {
            m.set_para(Some(pb))
                .map_err(|e| anyhow!("TinyASR tinypar: {e}"))?;
        }
        Ok(m)
    }

    /// The pack and language code to transcribe with: `language` when given (code, name or BCP-47 tag), else
    /// tinylid's pick among the installed packs (falling back to the first language for silence).
    fn resolve_language(&self, language: Option<&str>, pcm: &[f32]) -> Result<(usize, String)> {
        if let Some(raw) = language.map(str::trim).filter(|s| !s.is_empty()) {
            for cand in lang_candidates(raw) {
                if let Some(idx) = self
                    .packs
                    .iter()
                    .position(|p| pack_has_lang(&p.langs, &cand))
                {
                    return Ok((idx, cand));
                }
            }
            bail!(
                "TinyASR: unsupported language '{raw}'; model has {}",
                self.available_langs()
            );
        }
        if let Some(lid) = &self.lid {
            let all: Vec<String> = self.languages();
            let refs: Vec<&str> = all.iter().map(String::as_str).collect();
            if let Some((lang, p)) = lid.detect(pcm, &refs)
                && let Some(idx) = self
                    .packs
                    .iter()
                    .position(|pack| pack.langs.iter().any(|c| same_lang(c, &lang)))
            {
                crate::say!("TinyASR tinylid: {lang} ({:.0}%)", p * 100.0);
                return Ok((idx, lang));
            }
            // Silence or no speech heard: transcribe with the first language (the text comes out empty).
            if let Some(first) = self.packs.first().and_then(|p| p.langs.first()) {
                return Ok((0, first.clone()));
            }
        }
        let all = self.languages();
        if let [lang] = all.as_slice() {
            return Ok((0, lang.clone()));
        }
        bail!(
            "TinyASR: no language given and tinylid is not installed; pass ?language=<code> or add tinylid.bin(.gz) to the model dir (languages: {})",
            self.available_langs()
        );
    }

    pub fn transcribe_pcm(&mut self, pcm: &[f32], language: Option<&str>) -> Result<String> {
        ensure!(!pcm.is_empty(), "empty audio");
        let t0 = Instant::now();
        let (idx, lang) = self.resolve_language(language, pcm)?;
        if self.active.as_ref().is_none_or(|(i, _)| *i != idx) {
            let t = Instant::now();
            let m = self.load_pack(idx)?;
            crate::say!(
                "TinyASR loaded pack {} in {:.0} ms",
                self.packs[idx].name,
                t.elapsed().as_secs_f64() * 1000.0
            );
            self.active = Some((idx, m));
        }
        let models = &self.active.as_ref().expect("active pack").1;
        let mut tr = tinyasr::Transcription::new(models, &lang, self.beam)
            .map_err(|e| anyhow!("TinyASR: {e}"))?;
        tr.push(pcm);
        tr.finish();
        let out = words_to_text(&mut tr);
        crate::say!(
            "TinyASR timing: {} samples ({:.2}s audio) -> {} chars in {:.0} ms (lang={}, pack={}, beam={})",
            pcm.len(),
            pcm.len() as f32 / 16000.0,
            out.chars().count(),
            t0.elapsed().as_secs_f64() * 1000.0,
            lang,
            self.packs[idx].name,
            self.beam
        );
        Ok(out)
    }
}

/// Joins the words of a `Transcription` iterator: a space before a word unless it is joined to the previous one
/// (Chinese / Khmer units, tinypar breaks); `"\n"` / `"\n\n"` markers become paragraph breaks.
fn words_to_text(pieces: impl Iterator<Item = Vec<tinyasr::Word>>) -> String {
    let mut out = String::new();
    for piece in pieces {
        for w in piece {
            if w.text == "\n" || w.text == "\n\n" {
                while out.ends_with(' ') {
                    out.pop();
                }
                if !out.is_empty() {
                    out.push_str(&w.text);
                }
                continue;
            }
            if !out.is_empty() && !w.join && !out.ends_with('\n') {
                out.push(' ');
            }
            out.push_str(&w.text);
        }
    }
    out.trim().to_string()
}

fn handle(server: &mut TinyAsr, stream: &mut TcpStream) -> Result<()> {
    let req = read_request(stream)?;
    let path = req.path.trim_end_matches('/');
    let respond = |stream: &mut TcpStream, status: &str, v: serde_json::Value| {
        respond_json(stream, status, &v)
    };
    if req.method == "GET" && path == "/health" {
        return respond(
            stream,
            "200 OK",
            serde_json::json!({
                "status": "ok",
                "model": server.name,
                "engine": "tinyasr",
                "languages": server.languages(),
            }),
        );
    }
    if req.method == "POST" && path == "/v1/asr" {
        if req.body.len() % 4 != 0 {
            return respond(
                stream,
                "400 Bad Request",
                serde_json::json!({"error": "PCM body must be f32 little-endian"}),
            );
        }
        let pcm: Vec<f32> = req
            .body
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let lang = req.query.get("language").map(String::as_str);
        let t0 = Instant::now();
        match server.transcribe_pcm(&pcm, lang) {
            Ok(text) => {
                crate::say!(
                    "ASR: {} samples -> {} chars in {:.2}s",
                    pcm.len(),
                    text.chars().count(),
                    t0.elapsed().as_secs_f64()
                );
                respond(
                    stream,
                    "200 OK",
                    serde_json::json!({"text": text, "elapsed_ms": t0.elapsed().as_millis() as u64}),
                )
            }
            Err(e) => respond(
                stream,
                "500 Internal Server Error",
                serde_json::json!({"error": format!("{e:#}")}),
            ),
        }
    } else {
        respond(
            stream,
            "404 Not Found",
            serde_json::json!({"error": "not found"}),
        )
    }
}

pub fn run(opts: &AsrOptions) -> Result<()> {
    if opts.gpu {
        crate::say!("TinyASR runs on the CPU; ignoring --gpu");
    }
    let mut server = TinyAsr::load(opts)?;
    let listener =
        TcpListener::bind(&opts.addr).with_context(|| format!("cannot listen on {}", opts.addr))?;
    crate::say!(
        "ASR server (TinyASR) listening on http://{}/ (model {}, languages: {})",
        listener.local_addr()?,
        server.name,
        server.languages().join(", ")
    );
    for conn in listener.incoming() {
        let Ok(mut stream) = conn else { continue };
        let _ = stream.set_nodelay(true);
        if let Err(e) = handle(&mut server, &mut stream) {
            crate::say!("ASR request failed: {e:#}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("ai00-tinyasr-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn detects_packs_and_shared_files() {
        let dir = temp_dir("detect");
        std::fs::write(dir.join("zh.tzf.gz"), b"z").unwrap();
        std::fs::write(dir.join("en-es-it-pt.tzf"), b"e").unwrap();
        std::fs::write(dir.join("silero_vad.onnx.gz"), b"v").unwrap();
        std::fs::write(dir.join("tinylid.bin.gz"), b"l").unwrap();
        std::fs::write(dir.join("tinypar.tpar.gz"), b"p").unwrap();
        std::fs::write(dir.join("notes.txt"), b"n").unwrap();
        let layout = detect(&dir).expect("packs should be detected");
        assert_eq!(layout.packs.len(), 2);
        assert_eq!(pack_name(&layout.packs[0]), "en-es-it-pt");
        assert_eq!(pack_name(&layout.packs[1]), "zh");
        assert_eq!(
            layout.vad.unwrap().file_name().unwrap(),
            "silero_vad.onnx.gz"
        );
        assert_eq!(layout.lid.unwrap().file_name().unwrap(), "tinylid.bin.gz");
        assert_eq!(layout.para.unwrap().file_name().unwrap(), "tinypar.tpar.gz");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn detect_ignores_non_tinyasr_dirs() {
        let dir = temp_dir("plain");
        std::fs::write(dir.join("model.gguf"), b"g").unwrap();
        std::fs::write(dir.join("mmproj.gguf"), b"m").unwrap();
        assert!(detect(&dir).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn language_names_and_codes() {
        assert_eq!(lang_candidates("English"), vec!["en", "English"]);
        assert_eq!(lang_candidates("Chinese"), vec!["zh", "Chinese"]);
        assert!(lang_candidates("Cantonese").contains(&"yue".to_string()));
        assert!(lang_candidates("zh-CN").contains(&"zh".to_string()));
        let zh = vec!["zh-Hans".to_string(), "zh-Hant".to_string()];
        let multi = vec![
            "en".to_string(),
            "es".to_string(),
            "it".to_string(),
            "pt".to_string(),
        ];
        let resolve = |langs: &[String], raw: &str| {
            lang_candidates(raw)
                .into_iter()
                .find(|c| pack_has_lang(langs, c))
        };
        assert!(pack_has_lang(&zh, "zh"));
        assert!(pack_has_lang(&zh, "zh-Hans"));
        assert!(!pack_has_lang(&zh, "en"));
        assert_eq!(resolve(&zh, "Chinese").as_deref(), Some("zh"));
        assert_eq!(resolve(&multi, "English").as_deref(), Some("en"));
        assert_eq!(resolve(&zh, "Klingon"), None);
        let variants = vec!["bg".to_string(), "sr".to_string(), "sr_latn".to_string()];
        assert!(pack_has_lang(&variants, "sr-Latn"));
    }

    #[test]
    fn joins_words_and_paragraphs() {
        let w = |text: &str, join: bool| tinyasr::Word {
            text: text.to_string(),
            start: 0.0,
            end: 0.1,
            join,
        };
        let pieces = vec![
            vec![w("Hello", false), w("world.", false)],
            vec![w("\n\n", true), w("Next", true), w("line.", false)],
        ];
        assert_eq!(
            words_to_text(pieces.into_iter()),
            "Hello world.\n\nNext line."
        );
    }

    #[test]
    fn gunzips_model_files() {
        use flate2::write::GzEncoder;
        use std::io::Write;
        let dir = temp_dir("gz");
        let path = dir.join("zh.tzf.gz");
        let mut enc = GzEncoder::new(Vec::new(), flate2::Compression::default());
        enc.write_all(b"tiny pack").unwrap();
        std::fs::write(&path, enc.finish().unwrap()).unwrap();
        assert_eq!(read_maybe_gz(&path).unwrap(), b"tiny pack");
        assert!(read_maybe_gz(&dir.join("missing.bin")).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
