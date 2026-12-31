//! mili-tts backend (24 kHz, CPU): zh_frontend + en_frontend + mili-yomi-zh + chibi-tts frozen trunk / standalone voices.
//!
//! The model folder (`--model-dir`, or its `mili/` subfolder when present) holds:
//! - one bilingual trunk GGUF whose name contains `trunk` (e.g. `mili-tts-zh-en-v0.3.0-trunk-pn1p0-q8_0.gguf`),
//!   optionally with `*.film.gguf` voice adapters (voice id from `film.voice_name`: `suqing`, `linxi`, `luchuan`, or a
//!   trained FiLM adapter); those voices speak Mandarin, English and code-switched text (`zh-en-l1-1`);
//! - standalone `zh-l1-1` voice GGUFs (e.g. `mili-tts-zh-<voice>-q8_0.gguf` or the output of `mili-tts-zh add-voice` /
//!   `train` + `export-gguf`); each exposes its `voices` entries as Mandarin-only voices;
//! - an optional `mili-yomi-zh` GGUF (name contains `yomi`); without it the Mandarin frontend reads by rules alone.
//!
//! The HTTP API mirrors the Qwen backend (`/health`, `POST /v1/tts` with raw little-endian f32 24 kHz mono PCM, chunked
//! when `stream=true`) and adds `GET /v1/voices`. Requests accept `speaker`, `speed`, `pitch` (semitones), `seed` and
//! `stream`; `instruct` and Qwen sampler fields are accepted and ignored.

use super::http::{read_request, respond, respond_error, respond_json};
use super::tts::TtsOptions;
use anyhow::{Context, Result, anyhow, bail, ensure};
use chibi_core::gguf::{self, Gguf};
use chibi_tts::film::FilmAdapter;
use chibi_tts::model::{Model, Options};
use serde::Deserialize;
use std::collections::HashMap;
use std::io::Write;
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};

const PEAK_LIMIT: f32 = 0.99;
const DEFAULT_VOICE: &str = "suqing";

/// Self-contained audition page served at `GET /` (calls same-origin `/health`, `/v1/voices`, `/v1/tts`).
const UI_HTML: &str = include_str!("mili_ui.html");

/// The mili-tts files found under a model dir.
pub struct MiliLayout {
    dir: PathBuf,
    trunk: Option<PathBuf>,
    yomi: Option<PathBuf>,
    adapters: Vec<PathBuf>,
    standalone: Vec<PathBuf>,
}

fn is_gguf(p: &Path) -> bool {
    p.extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
}

fn is_film(p: &Path) -> bool {
    p.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.to_ascii_lowercase().ends_with(".film.gguf"))
}

fn has_name(p: &Path, needle: &str) -> bool {
    p.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.to_ascii_lowercase().contains(needle))
}

/// Finds the mili-tts files: prefers `<model_dir>/mili`, else `<model_dir>` itself. `None` when there is neither a
/// trunk GGUF nor a dedicated `mili/` folder with standalone voices.
pub fn detect(model_dir: &Path) -> Option<MiliLayout> {
    let nested = model_dir.join("mili");
    let (dir, dedicated) = if nested.is_dir() {
        (nested, true)
    } else if model_dir.is_dir() {
        (model_dir.to_path_buf(), false)
    } else {
        return None;
    };
    let mut ggufs: Vec<PathBuf> = std::fs::read_dir(&dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && is_gguf(p))
        .collect();
    ggufs.sort();
    let adapters: Vec<PathBuf> = ggufs.iter().filter(|p| is_film(p)).cloned().collect();
    let yomi = ggufs
        .iter()
        .find(|p| !is_film(p) && has_name(p, "yomi"))
        .cloned();
    let mut trunks: Vec<PathBuf> = ggufs
        .iter()
        .filter(|p| !is_film(p) && !has_name(p, "yomi") && has_name(p, "trunk"))
        .cloned()
        .collect();
    let trunk = (trunks.len() == 1).then(|| trunks.remove(0));
    let standalone: Vec<PathBuf> = ggufs
        .iter()
        .filter(|p| {
            !is_film(p)
                && !has_name(p, "yomi")
                && trunk.as_deref() != Some(p.as_path())
                && (dedicated || has_name(p, "mili"))
        })
        .cloned()
        .collect();
    if trunk.is_none() && !(dedicated && !standalone.is_empty()) {
        return None;
    }
    Some(MiliLayout {
        dir,
        trunk,
        yomi,
        adapters,
        standalone,
    })
}

enum VoiceModel {
    /// FiLM adapter on the shared bilingual trunk (`None` = the trunk's own default voice).
    Film(Option<FilmAdapter<'static>>),
    /// Voice table entry of a standalone `zh-l1-1` model (Mandarin only).
    Standalone { model: usize, voice: usize },
}

struct Voice {
    id: String,
    name: String,
    license: String,
    model: VoiceModel,
}

/// One standalone `zh-l1-1` model file, which may carry several voices in its `voices` table.
struct StandaloneModel {
    model: Model<'static>,
    symbols: HashMap<String, usize>,
    sample_rate: u32,
}

struct Utterance {
    symbols: Vec<String>,
    tones: Vec<u8>,
    default_speed: f32,
}

fn builtin_name(id: &str) -> Option<&'static str> {
    match id {
        "suqing" => Some("苏晴"),
        "linxi" => Some("林溪"),
        "luchuan" => Some("陆川"),
        _ => None,
    }
}

fn builtin_rank(id: &str) -> u8 {
    match id {
        "suqing" => 0,
        "linxi" => 1,
        "luchuan" => 2,
        _ => 10,
    }
}

fn leak_gguf(path: &Path) -> Result<&'static Gguf<'static>> {
    let bytes: &'static [u8] = Box::leak(
        std::fs::read(path)
            .with_context(|| format!("reading {}", path.display()))?
            .into_boxed_slice(),
    );
    let parsed = gguf::read(bytes).map_err(|e| anyhow!("{}: {e}", path.display()))?;
    Ok(Box::leak(Box::new(parsed)))
}

fn symbol_map(symbols: &[String]) -> HashMap<String, usize> {
    symbols
        .iter()
        .enumerate()
        .map(|(i, s)| (s.clone(), i))
        .collect()
}

fn limit_peak(audio: &mut [f32]) -> Result<()> {
    let mut loudest = 0.0f32;
    for &sample in audio.iter() {
        ensure!(
            sample.is_finite(),
            "synthesized audio contained a non-finite sample"
        );
        loudest = loudest.max(sample.abs());
    }
    if loudest > PEAK_LIMIT {
        let scale = PEAK_LIMIT / loudest;
        for sample in audio.iter_mut() {
            *sample *= scale;
        }
    }
    Ok(())
}

fn resolve_symbol_ids(map: &HashMap<String, usize>, symbols: &[String]) -> Result<Vec<usize>> {
    symbols
        .iter()
        .map(|s| {
            map.get(s)
                .copied()
                .ok_or_else(|| anyhow!("unknown symbol {s:?}"))
        })
        .collect()
}

fn is_non_phone(sym: &str) -> bool {
    matches!(
        sym,
        "<pad>" | "<bos>" | "<eos>" | "<sp>" | "#1" | "#2" | "," | "." | "?" | "!" | "—" | "…"
    )
}

/// Splits Mandarin text into `zh-l1-1` sentences for standalone voices (no English ARPAbet inventory).
fn read_zh_sentences(
    zh: &zh_frontend::ZhFrontend,
    yomi: Option<&zh_frontend::MiliYomiZh>,
    text: &str,
) -> Vec<Utterance> {
    let mut out = Vec::new();
    for slice in zh.split_sentences_with_spans(text, super::mili_reader::MAX_CHARS_ZH) {
        let fo = match yomi {
            Some(y) => zh.to_zh_l1_with_spans_and_neural(&slice.text, y),
            None => zh.to_zh_l1_with_spans(&slice.text),
        };
        if fo.symbols.is_empty() || !fo.symbols.iter().any(|s| !is_non_phone(s)) {
            continue;
        }
        out.push(Utterance {
            symbols: fo.symbols,
            tones: fo.tones,
            default_speed: super::mili_reader::CALIBRATED_SPEED_ZH,
        });
    }
    out
}

fn pick_voice<'a>(voices: &'a [Voice], default_voice: usize, requested: Option<&str>) -> &'a Voice {
    let raw = requested.map(str::trim).unwrap_or("");
    if !raw.is_empty() {
        let lower = raw.to_ascii_lowercase();
        if let Some(v) = voices.iter().find(|v| v.id == lower || v.name == raw) {
            return v;
        }
        // Accept `mili/suqing` style ids and old preset speaker paths when the last segment names a voice.
        if let Some(tail) = lower.rsplit(['/', '\\']).next()
            && let Some(v) = voices.iter().find(|v| v.id == tail)
        {
            return v;
        }
    }
    &voices[default_voice.min(voices.len().saturating_sub(1))]
}

fn unique_voice_id(voices: &[Voice], base: &str) -> String {
    if !voices.iter().any(|v| v.id == base) {
        return base.to_string();
    }
    let candidate = format!("{base}-zh");
    if !voices.iter().any(|v| v.id == candidate) {
        return candidate;
    }
    let mut n = 2;
    loop {
        let candidate = format!("{base}-zh{n}");
        if !voices.iter().any(|v| v.id == candidate) {
            return candidate;
        }
        n += 1;
    }
}

#[derive(Deserialize, Default)]
struct MiliRequest {
    #[serde(default)]
    text: String,
    /// Voice id or display name; unknown ids (including the old preset speaker ids) fall back to the default voice.
    #[serde(default)]
    speaker: Option<String>,
    /// Speed multiplier applied on top of the per-language calibrated default (`zh=0.98`, `en=0.92`, `cs=0.95`).
    #[serde(default)]
    speed: Option<f32>,
    /// Pitch shift in semitones, as the mili demo's pitch control.
    #[serde(default)]
    pitch: Option<f32>,
    #[serde(default)]
    seed: Option<u32>,
    #[serde(default)]
    stream: bool,
}

pub struct MiliServer {
    trunk: Option<Model<'static>>,
    trunk_symbols: HashMap<String, usize>,
    standalones: Vec<StandaloneModel>,
    zh: zh_frontend::ZhFrontend,
    en: en_frontend::EnFrontend,
    yomi: Option<zh_frontend::MiliYomiZh>,
    voices: Vec<Voice>,
    default_voice: usize,
    sample_rate: u32,
}

impl MiliServer {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let layout = detect(model_dir).with_context(|| {
            format!(
                "mili-tts models not found under {} (need a *trunk*.gguf + *.film.gguf voices, or standalone zh-l1-1 GGUFs in a mili/ folder)",
                model_dir.display()
            )
        })?;
        let yomi = match &layout.yomi {
            Some(path) => Some(
                zh_frontend::MiliYomiZh::from_file(path)
                    .map_err(|e| anyhow!("loading mili-yomi-zh {}: {e}", path.display()))?,
            ),
            None => None,
        };
        let mut voices: Vec<Voice> = Vec::new();
        let (trunk, trunk_symbols, trunk_desc) = match &layout.trunk {
            Some(path) => {
                let g = leak_gguf(path)?;
                let model = Model::new(g)
                    .map_err(|e| anyhow!("loading mili trunk {}: {e}", path.display()))?;
                let symbols = symbol_map(&model.config.symbols);
                for adapter_path in &layout.adapters {
                    let adapter_gguf = leak_gguf(adapter_path)?;
                    let adapter = FilmAdapter::new(adapter_gguf, &model.config).map_err(|e| {
                        anyhow!("loading mili voice adapter {}: {e}", adapter_path.display())
                    })?;
                    let id = adapter.meta.voice_name.trim().to_ascii_lowercase();
                    ensure!(
                        !id.is_empty(),
                        "voice adapter {} has an empty voice_name",
                        adapter_path.display()
                    );
                    let name = builtin_name(&id)
                        .unwrap_or(adapter.meta.voice_name.as_str())
                        .to_string();
                    voices.push(Voice {
                        id,
                        name,
                        license: adapter.meta.license.clone(),
                        model: VoiceModel::Film(Some(adapter)),
                    });
                }
                let desc = format!(
                    "{} ({} symbols, layout {})",
                    path.file_name().and_then(|n| n.to_str()).unwrap_or("?"),
                    model.config.symbols.len(),
                    model.config.input_layout
                );
                (Some(model), symbols, desc)
            }
            None => (None, HashMap::new(), "none".to_string()),
        };
        if !layout.adapters.is_empty() && layout.trunk.is_none() {
            crate::say!("mili-tts: ignoring *.film.gguf adapters because no trunk GGUF is present");
        }
        let mut standalones: Vec<StandaloneModel> = Vec::new();
        for path in &layout.standalone {
            let g = leak_gguf(path)?;
            let license = g.str("general.license").unwrap_or("Apache-2.0").to_string();
            let model = match Model::new(g) {
                Ok(m) => m,
                Err(e) => {
                    crate::say!("mili-tts: skipping {} ({e})", path.display());
                    continue;
                }
            };
            if model.config.input_layout != "zh-l1-1" {
                crate::say!(
                    "mili-tts: skipping {} (layout {}; standalone voices must be zh-l1-1)",
                    path.display(),
                    model.config.input_layout
                );
                continue;
            }
            if model.config.voices.is_empty() {
                crate::say!("mili-tts: skipping {} (no voices table)", path.display());
                continue;
            }
            let file_stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("voice")
                .to_string();
            let idx = standalones.len();
            for (vi, voice_name) in model.config.voices.iter().enumerate() {
                let base = voice_name.trim().to_ascii_lowercase();
                let base = if base.is_empty() {
                    file_stem.to_ascii_lowercase()
                } else {
                    base
                };
                let id = unique_voice_id(&voices, &base);
                let display = builtin_name(&base).unwrap_or(base.as_str());
                let name = if id == base {
                    display.to_string()
                } else {
                    format!("{display}（独立）")
                };
                voices.push(Voice {
                    id,
                    name,
                    license: license.clone(),
                    model: VoiceModel::Standalone {
                        model: idx,
                        voice: vi,
                    },
                });
            }
            standalones.push(StandaloneModel {
                sample_rate: model.config.sample_rate.round() as u32,
                symbols: symbol_map(&model.config.symbols),
                model,
            });
        }
        if voices.is_empty() {
            let Some(trunk_model) = trunk.as_ref() else {
                bail!("mili-tts: no usable voice under {}", layout.dir.display());
            };
            let fallback = trunk_model
                .config
                .voices
                .first()
                .cloned()
                .unwrap_or_else(|| "default".to_string());
            let name = builtin_name(&fallback)
                .unwrap_or(fallback.as_str())
                .to_string();
            voices.push(Voice {
                id: fallback,
                name,
                license: "Apache-2.0".to_string(),
                model: VoiceModel::Film(None),
            });
        }
        voices.sort_by(|a, b| {
            builtin_rank(&a.id)
                .cmp(&builtin_rank(&b.id))
                .then_with(|| a.id.cmp(&b.id))
        });
        let default_voice = voices
            .iter()
            .position(|v| v.id == DEFAULT_VOICE)
            .unwrap_or(0);
        let sample_rate = trunk
            .as_ref()
            .map(|m| m.config.sample_rate.round() as u32)
            .or_else(|| standalones.first().map(|s| s.sample_rate))
            .unwrap_or(24_000);
        crate::say!(
            "mili-tts loaded: dir={} trunk={} yomi={} standalone={} voices=[{}] sample_rate={}",
            layout.dir.display(),
            trunk_desc,
            yomi.is_some(),
            layout.standalone.len(),
            voices
                .iter()
                .map(|v| v.id.as_str())
                .collect::<Vec<_>>()
                .join(","),
            sample_rate
        );
        Ok(Self {
            trunk,
            trunk_symbols,
            standalones,
            zh: zh_frontend::ZhFrontend::new(),
            en: en_frontend::EnFrontend::new(),
            yomi,
            voices,
            default_voice,
            sample_rate,
        })
    }

    fn select_voice(&self, requested: Option<&str>) -> &Voice {
        pick_voice(&self.voices, self.default_voice, requested)
    }

    fn synthesize(
        &self,
        req: &MiliRequest,
        mut on_chunk: impl FnMut(&[f32]) -> Result<()>,
    ) -> Result<Vec<f32>> {
        let text = req.text.trim();
        ensure!(!text.is_empty(), "text is empty");
        let voice = self.select_voice(req.speaker.as_deref());
        let (model, symbols, film, voice_index, utterances) = match &voice.model {
            VoiceModel::Film(adapter) => {
                let trunk = self
                    .trunk
                    .as_ref()
                    .context("mili trunk is not loaded for film voices")?;
                let sentences = super::mili_reader::read_sentences(
                    &self.zh,
                    &self.en,
                    self.yomi.as_ref(),
                    text,
                );
                let utterances: Vec<Utterance> = sentences
                    .into_iter()
                    .map(|s| Utterance {
                        symbols: s.symbols,
                        tones: s.tones,
                        default_speed: s.default_speed,
                    })
                    .collect();
                (
                    trunk,
                    &self.trunk_symbols,
                    adapter.as_ref(),
                    0usize,
                    utterances,
                )
            }
            VoiceModel::Standalone { model, voice } => {
                let s = self
                    .standalones
                    .get(*model)
                    .context("mili standalone voice model is missing")?;
                (
                    &s.model,
                    &s.symbols,
                    None,
                    *voice,
                    read_zh_sentences(&self.zh, self.yomi.as_ref(), text),
                )
            }
        };
        if utterances.is_empty() {
            match voice.model {
                VoiceModel::Standalone { .. } => {
                    bail!(
                        "input contains no speakable Mandarin text (voice {} is a standalone zh-l1-1 model; pick a zh-en voice for English)",
                        voice.id
                    )
                }
                VoiceModel::Film(_) => bail!("input contains no speakable text"),
            }
        }
        let base_speed = req.speed.unwrap_or(1.0);
        ensure!(base_speed.is_finite(), "speed must be finite");
        let pitch_shift =
            req.pitch.unwrap_or(0.0).clamp(-12.0, 12.0) * std::f32::consts::LN_2 / 12.0;
        let seed = req.seed.unwrap_or(0);
        let mut full: Vec<f32> = Vec::new();
        for sentence in &utterances {
            let ids = resolve_symbol_ids(symbols, &sentence.symbols)?;
            let stress: Vec<usize> = sentence.tones.iter().map(|&t| t as usize).collect();
            let speed = (base_speed * sentence.default_speed).clamp(0.25, 4.0);
            let options = Options {
                voice: voice_index,
                speed,
                pitch_shift,
                pitch_range: 1.0,
                seed,
            };
            let mut out = model
                .synthesize_with_film::<String>(&ids, &stress, &options, film, None, None, Ok)
                .map_err(|e| anyhow!("mili synthesis failed: {e}"))?;
            limit_peak(&mut out.audio)?;
            on_chunk(&out.audio)?;
            full.extend_from_slice(&out.audio);
        }
        Ok(full)
    }

    fn voices_json(&self) -> serde_json::Value {
        serde_json::json!({
            "voices": self.voices.iter().enumerate().map(|(i, v)| {
                let (film, standalone) = match v.model {
                    VoiceModel::Film(_) => (true, false),
                    VoiceModel::Standalone { .. } => (false, true),
                };
                serde_json::json!({
                    "id": v.id,
                    "name": v.name,
                    "license": v.license,
                    "default": i == self.default_voice,
                    "film": film,
                    "standalone": standalone,
                })
            }).collect::<Vec<_>>()
        })
    }
}

fn write_chunk(stream: &mut TcpStream, samples: &[f32]) -> Result<()> {
    let mut bytes = Vec::with_capacity(samples.len() * 4);
    for s in samples {
        bytes.extend_from_slice(&s.to_le_bytes());
    }
    write!(stream, "{:X}\r\n", bytes.len())?;
    stream.write_all(&bytes)?;
    stream.write_all(b"\r\n")?;
    stream.flush()?;
    Ok(())
}

fn handle(server: &MiliServer, stream: &mut TcpStream) -> Result<()> {
    let req = read_request(stream)?;
    let path = req.path.trim_end_matches('/');
    if req.method == "GET" && matches!(path, "" | "/index.html" | "/ui") {
        return respond(
            stream,
            "200 OK",
            "text/html; charset=utf-8",
            UI_HTML.as_bytes(),
        );
    }
    if req.method == "GET" && path == "/health" {
        let mut health = server.voices_json();
        health["status"] = serde_json::json!("ok");
        health["engine"] = serde_json::json!("mili");
        health["model"] = serde_json::json!("mili-tts");
        health["sample_rate"] = serde_json::json!(server.sample_rate);
        return respond_json(stream, "200 OK", &health);
    }
    if req.method == "GET" && path == "/v1/voices" {
        return respond_json(stream, "200 OK", &server.voices_json());
    }
    if req.method == "POST" && path == "/v1/tts" {
        let body: MiliRequest = match serde_json::from_slice(&req.body) {
            Ok(b) => b,
            Err(e) => {
                respond_error(stream, "400 Bad Request", &format!("bad JSON: {e}"));
                return Ok(());
            }
        };
        let t0 = std::time::Instant::now();
        if body.stream {
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nTransfer-Encoding: chunked\r\nX-Sample-Rate: {}\r\nConnection: close\r\n\r\n",
                server.sample_rate
            );
            stream.write_all(head.as_bytes())?;
            stream.flush()?;
            // Single-threaded handler: the raw pointer is only used during synthesize, with no other live borrow.
            let ptr = stream as *mut TcpStream;
            let res = server.synthesize(&body, |samples| {
                // SAFETY: sole owner of `stream` for the duration of this call.
                write_chunk(unsafe { &mut *ptr }, samples)
            });
            match res {
                Ok(audio) => {
                    let _ = write!(stream, "0\r\n\r\n");
                    let _ = stream.flush();
                    crate::say!(
                        "TTS(mili) stream: {} samples in {:.2}s",
                        audio.len(),
                        t0.elapsed().as_secs_f64()
                    );
                }
                Err(e) => crate::say!("TTS(mili) stream failed: {e:#}"),
            }
            return Ok(());
        }
        match server.synthesize(&body, |_| Ok(())) {
            Ok(audio) => {
                let mut bytes = Vec::with_capacity(audio.len() * 4);
                for s in &audio {
                    bytes.extend_from_slice(&s.to_le_bytes());
                }
                crate::say!(
                    "TTS(mili): {} samples in {:.2}s",
                    audio.len(),
                    t0.elapsed().as_secs_f64()
                );
                respond(stream, "200 OK", "application/octet-stream", &bytes)
            }
            Err(e) => {
                respond_error(stream, "500 Internal Server Error", &format!("{e:#}"));
                Ok(())
            }
        }
    } else {
        respond_error(stream, "404 Not Found", "not found");
        Ok(())
    }
}

pub fn run(opts: &TtsOptions) -> Result<()> {
    if opts.gpu {
        crate::say!("mili-tts runs on the CPU; ignoring --gpu");
    }
    let server = MiliServer::load(&opts.model_dir)?;
    let listener =
        TcpListener::bind(&opts.addr).with_context(|| format!("cannot listen on {}", opts.addr))?;
    crate::say!("TTS server listening on http://{}/", listener.local_addr()?);
    for conn in listener.incoming() {
        let Ok(mut stream) = conn else { continue };
        let _ = stream.set_nodelay(true);
        if let Err(e) = handle(&server, &mut stream) {
            crate::say!("TTS request failed: {e:#}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_dedicated_mili_folder_and_voice_files() {
        let root = std::env::temp_dir().join(format!("ai00-mili-detect-{}", std::process::id()));
        let dir = root.join("mili");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("mili-tts-zh-en-v0.3.0-trunk-pn1p0-q8_0.gguf"),
            b"t",
        )
        .unwrap();
        std::fs::write(dir.join("mili-yomi-zh-q8_0.gguf"), b"y").unwrap();
        std::fs::write(dir.join("suqing.film.gguf"), b"v").unwrap();
        let layout = detect(&root).expect("dedicated mili dir with trunk should be detected");
        assert_eq!(
            layout.trunk.as_ref().unwrap().file_name().unwrap(),
            "mili-tts-zh-en-v0.3.0-trunk-pn1p0-q8_0.gguf"
        );
        assert!(layout.yomi.is_some());
        assert_eq!(layout.adapters.len(), 1);
        assert!(layout.standalone.is_empty());
        // A shared Qwen model dir without a trunk GGUF must keep using Qwen.
        std::fs::remove_file(dir.join("mili-tts-zh-en-v0.3.0-trunk-pn1p0-q8_0.gguf")).unwrap();
        assert!(detect(&root).is_none());
        // Standalone zh-l1-1 voice GGUFs are detected even without a trunk.
        std::fs::write(dir.join("mili-tts-zh-suqing-q8_0.gguf"), b"v").unwrap();
        let layout = detect(&root).expect("standalone voice in mili/ should be detected");
        assert!(layout.trunk.is_none());
        assert_eq!(layout.standalone.len(), 1);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn reader_emits_bilingual_symbols_that_the_trunk_inventory_covers() {
        let zh = zh_frontend::ZhFrontend::new();
        let en = en_frontend::EnFrontend::new();
        let mut inventory: Vec<String> = zh_frontend::symbols::SYMBOLS
            .iter()
            .map(|s| s.to_string())
            .collect();
        inventory.extend(
            en_frontend::symbols::SYMBOLS[13..]
                .iter()
                .map(|s| s.to_string()),
        );
        let map = symbol_map(&inventory);
        assert_eq!(inventory.len(), 111);
        for text in [
            "你好，欢迎使用中文语音合成。",
            "Hello, this is mili tts speaking.",
            "打开 Chrome 浏览器看看这周天气。",
        ] {
            let sentences = super::super::mili_reader::read_sentences(&zh, &en, None, text);
            assert!(!sentences.is_empty(), "no sentences for {text:?}");
            for s in &sentences {
                assert_eq!(s.symbols.len(), s.tones.len());
                assert_eq!(
                    resolve_symbol_ids(&map, &s.symbols).unwrap().len(),
                    s.symbols.len()
                );
                assert!(
                    s.tones.iter().all(|&t| (t as usize) < 9),
                    "tone out of range for {text:?}"
                );
                assert!(s.default_speed > 0.0);
            }
        }
    }

    #[test]
    fn standalone_reader_emits_zh_inventory_symbols() {
        let zh = zh_frontend::ZhFrontend::new();
        let map = symbol_map(
            &zh_frontend::symbols::SYMBOLS
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>(),
        );
        let utterances = read_zh_sentences(&zh, None, "你好，欢迎使用中文语音合成。");
        assert!(!utterances.is_empty());
        for u in &utterances {
            assert_eq!(u.symbols.len(), u.tones.len());
            assert_eq!(
                resolve_symbol_ids(&map, &u.symbols).unwrap().len(),
                u.symbols.len()
            );
            assert!(u.tones.iter().all(|&t| t < 6));
        }
    }

    #[test]
    fn voice_selection_falls_back_to_default() {
        let voices = vec![
            Voice {
                id: "suqing".into(),
                name: "苏晴".into(),
                license: "Apache-2.0".into(),
                model: VoiceModel::Film(None),
            },
            Voice {
                id: "luchuan".into(),
                name: "陆川".into(),
                license: "Apache-2.0".into(),
                model: VoiceModel::Film(None),
            },
        ];
        assert_eq!(pick_voice(&voices, 0, Some("luchuan")).id, "luchuan");
        assert_eq!(pick_voice(&voices, 0, Some("陆川")).id, "luchuan");
        assert_eq!(pick_voice(&voices, 0, Some("mili/luchuan")).id, "luchuan");
        // Old preset speaker ids and unknown names fall back to the default voice.
        assert_eq!(
            pick_voice(&voices, 0, Some("female_youth/0024")).id,
            "suqing"
        );
        assert_eq!(pick_voice(&voices, 0, None).id, "suqing");
        assert_eq!(pick_voice(&voices, 1, None).id, "luchuan");
    }
}
