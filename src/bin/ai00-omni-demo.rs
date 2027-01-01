//! `ai00-omni-demo`: local web demo for MiniCPM-o 5.5 omni. Serves one page with
//!  - single-turn multimodal chat (text + optional image + optional audio, optional speech output), and
//!  - full-duplex TDM sessions over a recorded / uploaded WAV,
//! sharing one loaded model instance (LLM + vision/audio encoders + Talker + Token2Wav).

use ai00_engine::omni::{
    DuplexConfig, DuplexOmni, DuplexUnit, Omni, Talker, Token2Wav, TtsSampling, wav_mono16_bytes,
};
use ai00_engine::ops::Sampler;
use anyhow::{Context, Result, bail, ensure};
use base64::Engine as _;
use clap::Parser;
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::time::Instant;

const HTML: &str = include_str!("ai00-omni-demo.html");
const INPUT_SAMPLE_RATE: usize = 16_000;
const OUTPUT_SAMPLE_RATE: usize = 24_000;

#[derive(Parser)]
#[command(
    name = "ai00-omni-demo",
    version,
    about = "MiniCPM-o 5.5 omni web demo"
)]
struct Args {
    /// Main model GGUF (MiniCPM-o-5_5-Q4_K_M.gguf)
    #[arg(short, long)]
    model: PathBuf,
    /// Vision projector GGUF (vision/MiniCPM-o-5_5-vision-F16.gguf); required for image chat
    #[arg(long)]
    mmproj: Option<PathBuf>,
    /// Audio encoder GGUF (audio/MiniCPM-o-5_5-audio-F16.gguf)
    #[arg(long)]
    audio_mmproj: PathBuf,
    /// TTS talker GGUF (tts/MiniCPM-o-5_5-tts-F16.gguf)
    #[arg(long)]
    tts: PathBuf,
    /// TTS projector GGUF (tts/MiniCPM-o-5_5-projector-F16.gguf)
    #[arg(long)]
    tts_projector: Option<PathBuf>,
    /// Directory holding token2wav-gguf/*.gguf
    #[arg(long)]
    token2wav: PathBuf,
    /// Reference voice WAV for speech output (e.g. assets/default_ref_audio/default_ref_audio.wav)
    #[arg(long)]
    ref_audio: Option<PathBuf>,
    /// Run the LLM on the GPU
    #[arg(long)]
    gpu: bool,
    /// Fraction of routed MoE experts kept in VRAM (0..=1); the rest run on the CPU. Default 0.7;
    /// overridden by the STRATA_EXPERT_FRAC / STRATA_EXPERT_MB environment variables.
    #[arg(long)]
    expert_gpu_frac: Option<f64>,
    /// Context length in tokens
    #[arg(long, default_value_t = 8192)]
    ctx: usize,
    /// GPU prefill chunk in tokens
    #[arg(long, default_value_t = 2048)]
    chunk: usize,
    /// Listen address
    #[arg(long, default_value = "127.0.0.1:8790")]
    addr: String,
    /// RNG seed
    #[arg(long, default_value_t = 42)]
    seed: u64,
}

struct Demo {
    d: DuplexOmni,
    ref_clip: Option<Vec<Vec<f32>>>,
    has_vision: bool,
    model_name: String,
    seed: u64,
    /// Unconsumed 16 kHz input PCM of the live full-duplex session.
    rt_pcm: Vec<f32>,
}

fn main() -> Result<()> {
    let a = Args::parse();
    let frac = match a.expert_gpu_frac {
        Some(f) => f,
        None => std::env::var("STRATA_EXPERT_FRAC")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(0.7),
    };
    ensure!(
        (0.0..=1.0).contains(&frac),
        "--expert-gpu-frac must be between 0 and 1"
    );
    if std::env::var_os("STRATA_EXPERT_MB").is_none() {
        // SAFETY: called at the top of main before any worker threads are started.
        unsafe {
            std::env::set_var("STRATA_EXPERT_FRAC", frac.to_string());
        }
    }
    let t0 = Instant::now();
    let omni = Omni::open(
        &a.model,
        a.mmproj.as_deref(),
        Some(&a.audio_mmproj),
        a.gpu,
        a.ctx,
        a.chunk,
    )?;
    if a.gpu && !omni.gpu() {
        bail!("the GPU load failed (see the message above); drop --gpu to use the CPU path");
    }
    let has_vision = omni.projector.is_some();
    let dev = if a.gpu {
        omni.gpu_backend()
            .and_then(|b| ai00_engine::omni::gpu::GpuDev::open(b).ok())
            .map(std::rc::Rc::new)
    } else {
        None
    };
    let (talker, t2w) = match dev {
        Some(dev) => {
            let res = (|| -> Result<(Talker, Token2Wav)> {
                let talker = Talker::open_gpu(&a.tts, a.tts_projector.as_deref(), dev.clone())?;
                let t2w = Token2Wav::open_gpu(&a.token2wav, dev)?;
                Ok((talker, t2w))
            })();
            match res {
                Ok(pair) => {
                    eprintln!("demo: speech modules on GPU (Talker + Token2Wav DiT)");
                    pair
                }
                Err(e) => {
                    eprintln!("demo: GPU speech modules unavailable ({e:#}); using CPU");
                    (
                        Talker::open(&a.tts, a.tts_projector.as_deref())?,
                        Token2Wav::open(&a.token2wav)?,
                    )
                }
            }
        }
        None => (
            Talker::open(&a.tts, a.tts_projector.as_deref())?,
            Token2Wav::open(&a.token2wav)?,
        ),
    };
    let cfg = DuplexConfig {
        seed: a.seed,
        ..DuplexConfig::default()
    };
    let d = DuplexOmni::from_parts(omni, talker, t2w, cfg)?;
    let ref_clip = match &a.ref_audio {
        Some(path) => Some(
            d.omni
                .encode_audio(path)
                .with_context(|| format!("encoding reference audio {}", path.display()))?,
        ),
        None => None,
    };
    let model_name = a
        .model
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    eprintln!(
        "demo: loaded in {:.1} s ({} path, ctx {}, vision {}, speech {})",
        t0.elapsed().as_secs_f64(),
        if d.omni.gpu() { "GPU" } else { "CPU" },
        a.ctx,
        if has_vision { "on" } else { "off" },
        if ref_clip.is_some() { "on" } else { "off" }
    );
    let listener = TcpListener::bind(&a.addr).with_context(|| format!("binding {}", a.addr))?;
    eprintln!(
        "demo: open http://{}/ in your browser (Ctrl+C to stop)",
        a.addr
    );
    let mut demo = Demo {
        d,
        ref_clip,
        has_vision,
        model_name,
        seed: a.seed,
        rt_pcm: Vec::new(),
    };
    for stream in listener.incoming() {
        match stream {
            Ok(s) => {
                if let Err(e) = handle(s, &mut demo) {
                    eprintln!("demo: request failed: {e:#}");
                }
            }
            Err(e) => eprintln!("demo: accept failed: {e}"),
        }
    }
    Ok(())
}

fn handle(mut stream: TcpStream, demo: &mut Demo) -> Result<()> {
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(60)));
    let mut buf: Vec<u8> = Vec::new();
    let mut tmp = [0u8; 8192];
    let header_end = loop {
        let n = stream.read(&mut tmp)?;
        if n == 0 {
            return Ok(());
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = find_header_end(&buf) {
            break pos;
        }
        ensure!(buf.len() < 64 * 1024, "request header too large");
    };
    let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let mut lines = head.lines();
    let first = lines.next().unwrap_or("");
    let mut parts = first.split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = parts.next().unwrap_or("/");
    let mut content_len = 0usize;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse::<usize>().unwrap_or(0).min(64 * 1024 * 1024);
            }
        }
    }
    let body_start = header_end + 4;
    let mut body = buf[body_start..].to_vec();
    while body.len() < content_len {
        let need = content_len - body.len();
        let m = need.min(tmp.len());
        let n = stream.read(&mut tmp[..m])?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&tmp[..n]);
    }
    let path = path.split('?').next().unwrap_or(path);
    match (method, path) {
        ("GET", "/") => respond(
            &mut stream,
            200,
            "text/html; charset=utf-8",
            HTML.as_bytes(),
        ),
        ("GET", "/api/info") => {
            let info = json!({
                "model": demo.model_name,
                "backend": if demo.d.omni.gpu() { "GPU" } else { "CPU" },
                "vision": demo.has_vision,
                "speech": demo.ref_clip.is_some(),
                "audio_input": demo.d.omni.audio_encoder.is_some(),
            });
            respond(
                &mut stream,
                200,
                "application/json; charset=utf-8",
                info.to_string().as_bytes(),
            )
        }
        ("POST", "/api/chat") => match chat(demo, &body) {
            Ok(v) => respond(
                &mut stream,
                200,
                "application/json; charset=utf-8",
                v.to_string().as_bytes(),
            ),
            Err(e) => {
                let v = json!({"error": format!("{e:#}")});
                respond(
                    &mut stream,
                    400,
                    "application/json; charset=utf-8",
                    v.to_string().as_bytes(),
                )
            }
        },
        ("POST", "/api/duplex") => match duplex(demo, &body) {
            Ok(v) => respond(
                &mut stream,
                200,
                "application/json; charset=utf-8",
                v.to_string().as_bytes(),
            ),
            Err(e) => {
                let v = json!({"error": format!("{e:#}")});
                respond(
                    &mut stream,
                    400,
                    "application/json; charset=utf-8",
                    v.to_string().as_bytes(),
                )
            }
        },
        ("POST", "/api/realtime/start") => match realtime_start(demo) {
            Ok(v) => respond(
                &mut stream,
                200,
                "application/json; charset=utf-8",
                v.to_string().as_bytes(),
            ),
            Err(e) => respond(
                &mut stream,
                400,
                "application/json; charset=utf-8",
                json!({"error": format!("{e:#}")}).to_string().as_bytes(),
            ),
        },
        ("POST", "/api/realtime/audio") => match realtime_audio(demo, &body) {
            Ok(v) => respond(
                &mut stream,
                200,
                "application/json; charset=utf-8",
                v.to_string().as_bytes(),
            ),
            Err(e) => respond(
                &mut stream,
                400,
                "application/json; charset=utf-8",
                json!({"error": format!("{e:#}")}).to_string().as_bytes(),
            ),
        },
        ("POST", "/api/realtime/flush") => match realtime_flush(demo, &body) {
            Ok(v) => respond(
                &mut stream,
                200,
                "application/json; charset=utf-8",
                v.to_string().as_bytes(),
            ),
            Err(e) => respond(
                &mut stream,
                400,
                "application/json; charset=utf-8",
                json!({"error": format!("{e:#}")}).to_string().as_bytes(),
            ),
        },
        ("POST", "/api/realtime/break") => match demo.d.break_turn() {
            Ok(()) => {
                eprintln!("demo: /api/realtime/break (turn interrupted)");
                respond(
                    &mut stream,
                    200,
                    "application/json; charset=utf-8",
                    b"{\"ok\":true}",
                )
            }
            Err(e) => respond(
                &mut stream,
                400,
                "application/json; charset=utf-8",
                json!({"error": format!("{e:#}")}).to_string().as_bytes(),
            ),
        },
        _ => respond(&mut stream, 404, "text/plain; charset=utf-8", b"not found"),
    }
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn respond(stream: &mut TcpStream, status: u16, content_type: &str, body: &[u8]) -> Result<()> {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        _ => "Error",
    };
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()?;
    Ok(())
}

fn decode_data_url(s: &str) -> Result<Vec<u8>> {
    let b64 = match s.find("base64,") {
        Some(i) => &s[i + 7..],
        None => s,
    };
    base64::engine::general_purpose::STANDARD
        .decode(b64.trim())
        .context("base64 decode failed")
}

fn b64_encode(bytes: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

fn make_sampler(temp: f32, seed: u64) -> Sampler {
    let mut smp = Sampler::greedy();
    smp.temp = temp.max(0.0);
    if smp.temp > 0.0 {
        smp.top_p = 0.9;
        smp.top_k = 50;
        smp.min_p = 0.0;
        smp.rng = seed.max(1);
    }
    smp
}

fn chat(demo: &mut Demo, body: &[u8]) -> Result<Value> {
    let req: Value = serde_json::from_slice(body).context("invalid JSON")?;
    let prompt = req["prompt"].as_str().unwrap_or("").trim().to_string();
    ensure!(!prompt.is_empty(), "请输入内容");
    let speak = req["speak"].as_bool().unwrap_or(false);
    let thinking = req["thinking"].as_bool().unwrap_or(false);
    let image = req["image"]
        .as_str()
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let audio = req["audio"]
        .as_str()
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let max_new = (req["max_new"].as_u64().unwrap_or(256) as usize).clamp(1, 2048);
    let temp = req["temperature"].as_f64().unwrap_or(0.0).clamp(0.0, 2.0) as f32;
    eprintln!(
        "demo: /api/chat speak={speak} thinking={thinking} image={} audio={} temp={temp}",
        image.is_some(),
        audio.is_some()
    );
    let t0 = Instant::now();
    let mut smp = make_sampler(temp, demo.seed);
    let (res, tts_tokens, wav) = if speak {
        ensure!(
            image.is_none() && audio.is_none(),
            "语音回复（TTS）当前只支持纯文本输入，请先移除图片/音频附件"
        );
        let ref_clip = demo
            .ref_clip
            .clone()
            .context("未配置参考音色：启动时请加 --ref-audio <wav>")?;
        demo.d.omni.reset()?;
        let (p, embs) = demo
            .d
            .omni
            .prepare_speak(&prompt, std::slice::from_ref(&ref_clip))?;
        let res = demo
            .d
            .omni
            .generate_prepared(&p, &embs, &mut smp, max_new, &mut |_| Ok(()))?;
        ensure!(!res.ids.is_empty(), "模型没有生成可朗读的文本");
        let tts_smp = TtsSampling {
            temperature: 0.8,
            seed: demo.seed,
            ..TtsSampling::default()
        };
        let cond = demo
            .d
            .talker_mut()
            .build_condition(&res.ids, &res.hiddens)?;
        let tokens = demo.d.talker_mut().generate(&cond, 1024, &tts_smp)?;
        ensure!(!tokens.is_empty(), "Talker 没有生成音频 token");
        let wav = demo.d.token2wav_mut().synthesize(&tokens)?;
        (res, tokens.len(), Some(wav))
    } else {
        let images = match &image {
            Some(src) => {
                ensure!(demo.has_vision, "未加载视觉投影器（启动时加 --mmproj）");
                vec![demo.d.omni.encode_image(src, 9)?]
            }
            None => Vec::new(),
        };
        let audio_clips = match &audio {
            Some(src) => {
                let bytes = decode_data_url(src)?;
                let pcm = ai00_engine::omni::audio::decode_wav(&bytes)
                    .context("解码上传音频失败（需要 WAV）")?;
                ensure!(!pcm.is_empty(), "音频为空");
                let enc = demo
                    .d
                    .omni
                    .audio_encoder
                    .as_ref()
                    .context("模型未加载音频编码器")?;
                vec![enc.encode_pcm(&pcm)?]
            }
            None => Vec::new(),
        };
        demo.d.omni.reset()?;
        let res = demo.d.omni.generate(
            req["system"].as_str(),
            &prompt,
            &images,
            &audio_clips,
            thinking,
            &mut smp,
            max_new,
            &mut |_| Ok(()),
        )?;
        (res, 0usize, None)
    };
    let audio_secs = wav
        .as_ref()
        .map(|w| w.len() as f64 / OUTPUT_SAMPLE_RATE as f64)
        .unwrap_or(0.0);
    let audio_b64 = wav
        .as_ref()
        .map(|w| b64_encode(&wav_mono16_bytes(w, OUTPUT_SAMPLE_RATE as u32)));
    let total = t0.elapsed().as_secs_f64();
    eprintln!(
        "demo: /api/chat done in {total:.2} s: {} reply tokens, tts {} tokens, audio {audio_secs:.2} s",
        res.ids.len(),
        tts_tokens
    );
    Ok(json!({
        "text": res.text,
        "prompt_tokens": res.prompt_tokens,
        "media_tokens": res.media_tokens,
        "generated_tokens": res.ids.len(),
        "prefill_secs": res.prefill_secs,
        "decode_secs": res.decode_secs,
        "tts_tokens": tts_tokens,
        "audio_secs": audio_secs,
        "audio_wav_b64": audio_b64,
        "total_secs": total,
    }))
}

fn duplex(demo: &mut Demo, body: &[u8]) -> Result<Value> {
    let req: Value = serde_json::from_slice(body).context("invalid JSON")?;
    let audio = req["audio"]
        .as_str()
        .context("缺少音频（请录音或上传 WAV）")?;
    let bytes = decode_data_url(audio)?;
    let pcm = ai00_engine::omni::audio::decode_wav(&bytes).context("解码音频失败（需要 WAV）")?;
    ensure!(!pcm.is_empty(), "音频为空");
    let trailing = (req["trailing_silence"].as_u64().unwrap_or(2) as usize).min(16);
    eprintln!(
        "demo: /api/duplex {:.2} s input, trailing {trailing}",
        pcm.len() as f64 / INPUT_SAMPLE_RATE as f64
    );
    let t0 = Instant::now();
    demo.d.prepare()?;
    let unit_samples = 16_000usize;
    let mut units = Vec::new();
    let mut wav: Vec<f32> = Vec::new();
    let run_unit = |demo: &mut Demo,
                    chunk: &[f32],
                    lookahead: &[f32],
                    logs: &mut Vec<Value>,
                    wav: &mut Vec<f32>|
     -> Result<()> {
        let t = Instant::now();
        let u = demo.d.process_unit_with_lookahead(chunk, lookahead)?;
        let secs = t.elapsed().as_secs_f64();
        logs.push(json!({
            "index": u.index,
            "is_listen": u.is_listen,
            "text": u.text,
            "end_of_turn": u.end_of_turn,
            "tts_tokens": u.n_audio_tokens,
            "audio_secs": u.audio.len() as f64 / OUTPUT_SAMPLE_RATE as f64,
            "secs": secs,
        }));
        wav.extend_from_slice(&u.audio);
        Ok(())
    };
    let mut offset = 0usize;
    while offset < pcm.len() {
        let end = (offset + unit_samples).min(pcm.len());
        let la_end = (end + 200).min(pcm.len());
        run_unit(
            demo,
            &pcm[offset..end],
            &pcm[end..la_end],
            &mut units,
            &mut wav,
        )?;
        offset = end;
    }
    let zeros = vec![0f32; unit_samples];
    let mut extra = 0usize;
    while extra < trailing || (demo.d.is_turn_open() && extra < 16) {
        run_unit(demo, &zeros, &zeros[..200], &mut units, &mut wav)?;
        extra += 1;
    }
    let text_ids: Vec<u32> = demo
        .d
        .res_ids
        .iter()
        .copied()
        .filter(|&t| t < 248_044)
        .collect();
    let text = demo.d.omni.tok.decode(&text_ids)?;
    let total = t0.elapsed().as_secs_f64();
    eprintln!(
        "demo: /api/duplex done in {total:.2} s: {} units, {:.2} s audio",
        units.len(),
        wav.len() as f64 / OUTPUT_SAMPLE_RATE as f64
    );
    Ok(json!({
        "text": text,
        "units": units,
        "audio_secs": wav.len() as f64 / OUTPUT_SAMPLE_RATE as f64,
        "audio_wav_b64": b64_encode(&wav_mono16_bytes(&wav, OUTPUT_SAMPLE_RATE as u32)),
        "total_secs": total,
    }))
}

fn pcm16_b64(samples: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let v = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    b64_encode(&bytes)
}

fn realtime_unit_json(u: &DuplexUnit, secs: f64) -> Value {
    let audio_secs = u.audio.len() as f64 / OUTPUT_SAMPLE_RATE as f64;
    let mut v = json!({
        "index": u.index,
        "is_listen": u.is_listen,
        "text": u.text,
        "end_of_turn": u.end_of_turn,
        "tts_tokens": u.n_audio_tokens,
        "audio_secs": audio_secs,
        "secs": secs,
    });
    if !u.is_listen && !u.audio.is_empty() {
        v["audio_pcm_b64"] = json!(pcm16_b64(&u.audio));
    }
    v
}

fn realtime_start(demo: &mut Demo) -> Result<Value> {
    demo.d.prepare()?;
    demo.rt_pcm.clear();
    eprintln!("demo: /api/realtime/start");
    Ok(json!({
        "ok": true,
        "input_rate": INPUT_SAMPLE_RATE,
        "output_rate": OUTPUT_SAMPLE_RATE,
        "unit_samples": 16_000,
        "lookahead_samples": 200,
        "trailing_silence": 2,
    }))
}

fn realtime_audio(demo: &mut Demo, body: &[u8]) -> Result<Value> {
    ensure!(body.len() % 2 == 0, "PCM16 body length must be even");
    let mut samples = Vec::with_capacity(body.len() / 2);
    for c in body.chunks_exact(2) {
        samples.push(i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0);
    }
    demo.rt_pcm.extend_from_slice(&samples);
    // Cap the input backlog at ~4 s (rounded to whole units so the 1 s grid stays aligned): speech
    // synthesis is slower than real time on CPU, so an unbounded live stream would drift forever.
    let cap = 4 * 16_000 + 200;
    if demo.rt_pcm.len() > cap + 16_000 {
        let drop = ((demo.rt_pcm.len() - cap) / 16_000) * 16_000;
        demo.rt_pcm.drain(..drop);
    }
    let mut units = Vec::new();
    let mut processed = 0usize;
    while demo.rt_pcm.len() >= 16_200 && processed < 2 {
        let unit: Vec<f32> = demo.rt_pcm[..16_000].to_vec();
        let lookahead: Vec<f32> = demo.rt_pcm[16_000..16_200].to_vec();
        let t = Instant::now();
        let u = demo.d.process_unit_with_lookahead(&unit, &lookahead)?;
        let secs = t.elapsed().as_secs_f64();
        eprintln!(
            "demo: realtime unit {} {} in {:.2}s (audio {:.2}s, buffered {} samples)",
            u.index,
            if u.is_listen { "listen" } else { "speak" },
            secs,
            u.audio.len() as f64 / OUTPUT_SAMPLE_RATE as f64,
            demo.rt_pcm.len() - 16_000
        );
        units.push(realtime_unit_json(&u, secs));
        demo.rt_pcm.drain(..16_000);
        processed += 1;
    }
    Ok(json!({"units": units, "buffered_samples": demo.rt_pcm.len()}))
}

fn realtime_flush(demo: &mut Demo, body: &[u8]) -> Result<Value> {
    let trailing = if body.is_empty() {
        2
    } else {
        serde_json::from_slice::<Value>(body)
            .ok()
            .and_then(|v| v["trailing_silence"].as_u64())
            .unwrap_or(2) as usize
    }
    .min(16);
    let mut units = Vec::new();
    while demo.rt_pcm.len() >= 16_000 {
        let unit: Vec<f32> = demo.rt_pcm[..16_000].to_vec();
        let la_end = 16_200usize.min(demo.rt_pcm.len());
        let lookahead: Vec<f32> = demo.rt_pcm[16_000..la_end].to_vec();
        let t = Instant::now();
        let u = demo.d.process_unit_with_lookahead(&unit, &lookahead)?;
        let secs = t.elapsed().as_secs_f64();
        units.push(realtime_unit_json(&u, secs));
        demo.rt_pcm.drain(..16_000);
    }
    if !demo.rt_pcm.is_empty() {
        let mut unit = vec![0f32; 16_000];
        let n = demo.rt_pcm.len();
        unit[..n].copy_from_slice(&demo.rt_pcm);
        let lookahead = vec![0f32; 200];
        let t = Instant::now();
        let u = demo.d.process_unit_with_lookahead(&unit, &lookahead)?;
        let secs = t.elapsed().as_secs_f64();
        units.push(realtime_unit_json(&u, secs));
        demo.rt_pcm.clear();
    }
    let zeros = vec![0f32; 16_000];
    let lookahead = vec![0f32; 200];
    let mut extra = 0usize;
    while extra < trailing || (demo.d.is_turn_open() && extra < 16) {
        let t = Instant::now();
        let u = demo.d.process_unit_with_lookahead(&zeros, &lookahead)?;
        let secs = t.elapsed().as_secs_f64();
        units.push(realtime_unit_json(&u, secs));
        extra += 1;
    }
    let text_ids: Vec<u32> = demo
        .d
        .res_ids
        .iter()
        .copied()
        .filter(|&t| t < 248_044)
        .collect();
    let text = demo.d.omni.tok.decode(&text_ids)?;
    eprintln!("demo: /api/realtime/flush: {} units", units.len());
    Ok(json!({"units": units, "text": text}))
}
