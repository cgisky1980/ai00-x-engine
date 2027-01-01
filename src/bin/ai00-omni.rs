//! `ai00-omni`: MiniCPM-o 5.5 omni-modal CLI: single-turn chat (text + image + audio + speech output) and
//! the full-duplex TDM session over 1 s audio units.

use ai00_engine::omni::{
    DuplexConfig, DuplexOmni, Omni, Talker, Token2Wav, TtsSampling, write_wav_mono16,
};
use ai00_engine::ops::Sampler;
use anyhow::{Context, bail};
use clap::{Args, Parser, Subcommand};
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "ai00-omni",
    version,
    about = "Ai00-X Engine MiniCPM-o 5.5 omni CLI"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Single-turn chat with optional image and audio attachments
    Chat(ChatArgs),
    /// Full-duplex TDM session: stream 1 s audio units, listen/speak decisions, streaming speech output
    Duplex(DuplexArgs),
}

#[derive(Args)]
struct DuplexArgs {
    /// Main model GGUF (MiniCPM-o-5_5-Q4_K_M.gguf)
    #[arg(short, long)]
    model: PathBuf,
    /// Vision projector GGUF (optional; audio-only sessions do not need it)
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
    /// Input WAV file(s), concatenated and sliced into 1 s units (any rate/channels)
    #[arg(long)]
    audio: Vec<String>,
    /// Destination WAV path for the streamed 24 kHz reply audio
    #[arg(long)]
    out_wav: PathBuf,
    /// Run the LLM on the GPU
    #[arg(long)]
    gpu: bool,
    /// Context length in tokens
    #[arg(long, default_value_t = 8192)]
    ctx: usize,
    /// GPU prefill chunk in tokens
    #[arg(long, default_value_t = 2048)]
    chunk: usize,
    /// RNG seed for listen/speak and speech sampling
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Trailing silence units fed after the input (keeps feeding while a turn is still open, up to 16)
    #[arg(long, default_value_t = 2)]
    trailing_silence: usize,
    /// Print per-unit decisions and timings
    #[arg(long)]
    verbose: bool,
}

#[derive(Args)]
struct ChatArgs {
    /// Main model GGUF (MiniCPM-o-5_5-Q4_K_M.gguf)
    #[arg(short, long)]
    model: PathBuf,
    /// Vision projector GGUF (vision/MiniCPM-o-5_5-vision-F16.gguf)
    #[arg(long)]
    mmproj: Option<PathBuf>,
    /// Audio encoder GGUF (audio/MiniCPM-o-5_5-audio-F16.gguf)
    #[arg(long)]
    audio_mmproj: Option<PathBuf>,
    /// Image path, data: URL or http(s) URL; repeat for several images
    #[arg(long)]
    image: Vec<String>,
    /// WAV file (any rate/channels); repeat for several audio clips
    #[arg(long)]
    audio: Vec<String>,
    /// User prompt; when omitted, one prompt per stdin line is read until EOF
    #[arg(long)]
    prompt: Option<String>,
    /// System prompt
    #[arg(long)]
    system: Option<String>,
    /// Run the LLM on the GPU
    #[arg(long)]
    gpu: bool,
    /// Context length in tokens
    #[arg(long, default_value_t = 8192)]
    ctx: usize,
    /// GPU prefill chunk in tokens
    #[arg(long, default_value_t = 2048)]
    chunk: usize,
    /// Sampling temperature (0 = greedy)
    #[arg(long, default_value_t = 0.0)]
    temp: f32,
    #[arg(long, default_value_t = 1.0)]
    top_p: f32,
    #[arg(long, default_value_t = 0)]
    top_k: usize,
    #[arg(long = "min-p", default_value_t = 0.0)]
    min_p: f32,
    /// Maximum reply tokens
    #[arg(long, short = 'n', default_value_t = 512)]
    n: usize,
    /// Open the think block at the start of the reply
    #[arg(long)]
    thinking: bool,
    /// Maximum slices per image (1 disables slicing)
    #[arg(long, default_value_t = 9)]
    max_slice_nums: usize,
    /// RNG seed for non-greedy sampling
    #[arg(long, default_value_t = 20)]
    seed: u64,
    /// Print per-tile planning and timing details
    #[arg(long)]
    verbose: bool,
    /// Speak the reply: requires --tts, --token2wav, --ref-audio, --out-wav and --audio-mmproj
    #[arg(long)]
    speak: bool,
    /// TTS talker GGUF (tts/MiniCPM-o-5_5-tts-F16.gguf)
    #[arg(long)]
    tts: Option<PathBuf>,
    /// TTS semantic projector GGUF (tts/MiniCPM-o-5_5-projector-F16.gguf); default: the talker's embedded one
    #[arg(long)]
    tts_projector: Option<PathBuf>,
    /// Directory holding token2wav-gguf/*.gguf
    #[arg(long)]
    token2wav: Option<PathBuf>,
    /// Reference voice WAV placed in the speech prompt (default voice: assets/default_ref_audio/default_ref_audio.wav)
    #[arg(long)]
    ref_audio: Option<PathBuf>,
    /// Destination WAV path for the synthesized speech (24 kHz mono 16-bit)
    #[arg(long)]
    out_wav: Option<PathBuf>,
    /// Audio token sampling temperature; 0 = greedy
    #[arg(long, default_value_t = 0.8)]
    tts_temp: f32,
    /// Maximum audio tokens (40 ms each)
    #[arg(long, default_value_t = 1024)]
    tts_max_new: usize,
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Chat(a) => chat(a),
        Cmd::Duplex(a) => duplex(a),
    }
}

fn duplex(a: DuplexArgs) -> anyhow::Result<()> {
    let t0 = Instant::now();
    let cfg = DuplexConfig {
        seed: a.seed,
        ..DuplexConfig::default()
    };
    let unit_samples = cfg.unit_samples;
    let mut d = DuplexOmni::open(
        &a.model,
        a.mmproj.as_deref(),
        &a.audio_mmproj,
        &a.tts,
        a.tts_projector.as_deref(),
        &a.token2wav,
        a.gpu,
        a.ctx,
        a.chunk,
        cfg,
    )?;
    if a.gpu && !d.omni.gpu() {
        bail!("the GPU load failed (see the message above); drop --gpu to use the CPU path");
    }
    eprintln!(
        "duplex: loaded in {:.1} s ({} path)",
        t0.elapsed().as_secs_f64(),
        if d.omni.gpu() { "GPU" } else { "CPU" }
    );
    let mut pcm: Vec<f32> = Vec::new();
    for src in &a.audio {
        let clip = ai00_engine::omni::audio::load_wav_mono16k(std::path::Path::new(src))?;
        eprintln!(
            "duplex: input {} -> {:.2} s",
            src,
            clip.len() as f64 / 16_000.0
        );
        pcm.extend_from_slice(&clip);
    }
    let mut units = Vec::new();
    let mut offset = 0usize;
    while offset < pcm.len() {
        let end = (offset + unit_samples).min(pcm.len());
        let la_end = (end + 200).min(pcm.len());
        let t = Instant::now();
        let u = d.process_unit_with_lookahead(&pcm[offset..end], &pcm[end..la_end])?;
        if a.verbose {
            eprintln!(
                "duplex: unit processed in {:.2} s",
                t.elapsed().as_secs_f64()
            );
        }
        units.push(u);
        offset = end;
    }
    let zeros = vec![0f32; unit_samples];
    let mut extra = 0usize;
    while extra < a.trailing_silence || (d.is_turn_open() && extra < 16) {
        units.push(d.process_unit_with_lookahead(&zeros, &zeros[..200])?);
        extra += 1;
    }
    let mut wav: Vec<f32> = Vec::new();
    for u in &units {
        if u.is_listen {
            println!("unit {:2}: listen", u.index);
        } else {
            println!(
                "unit {:2}: speak{} | {} | tts {} tokens -> {:.2} s audio",
                u.index,
                if u.end_of_turn { " (turn_eos)" } else { "" },
                u.text.trim(),
                u.n_audio_tokens,
                u.audio.len() as f64 / 24_000.0
            );
        }
        wav.extend_from_slice(&u.audio);
    }
    eprintln!(
        "duplex: {} units, output {:.2} s audio -> {}",
        units.len(),
        wav.len() as f64 / 24_000.0,
        a.out_wav.display()
    );
    write_wav_mono16(&a.out_wav, &wav, 24_000)?;
    let text_ids: Vec<u32> = d.res_ids.iter().copied().filter(|&t| t < 248_044).collect();
    println!("text: {}", d.omni.tok.decode(&text_ids)?);
    Ok(())
}

fn chat(a: ChatArgs) -> anyhow::Result<()> {
    let t0 = Instant::now();
    let mut omni = Omni::open(
        &a.model,
        a.mmproj.as_deref(),
        a.audio_mmproj.as_deref(),
        a.gpu,
        a.ctx,
        a.chunk,
    )?;
    if a.gpu && !omni.gpu() {
        bail!("the GPU load failed (see the message above); drop --gpu to use the CPU path");
    }
    eprintln!(
        "omni: loaded in {:.1} s ({} path, ctx {})",
        t0.elapsed().as_secs_f64(),
        if omni.gpu() { "GPU" } else { "CPU" },
        a.ctx
    );
    let mut images = Vec::new();
    for src in &a.image {
        let te = Instant::now();
        let enc = omni.encode_image(src, a.max_slice_nums)?;
        let p = &enc.plan;
        if a.verbose {
            let t = &p.tiles[0];
            eprintln!(
                "image: {}x{} -> {} tile(s), slice grid {:?}, overview {}x{} ({}x{} tok = {}), slice {}x{} ({}x{} tok = {}): {} chunks in {:.2} s",
                p.width,
                p.height,
                p.n_tiles(),
                p.grid,
                t.width,
                t.height,
                t.grid.0,
                t.grid.1,
                p.overview_tokens,
                p.tiles.get(1).map_or(0, |s| s.width),
                p.tiles.get(1).map_or(0, |s| s.height),
                p.tiles.get(1).map_or(0, |s| s.grid.0),
                p.tiles.get(1).map_or(0, |s| s.grid.1),
                p.slice_tokens,
                enc.chunks.len(),
                te.elapsed().as_secs_f64()
            );
        }
        images.push(enc);
    }
    let mut audio_clips: Vec<Vec<Vec<f32>>> = Vec::new();
    for src in &a.audio {
        let te = Instant::now();
        let clip = omni.encode_audio(std::path::Path::new(src))?;
        if a.verbose {
            eprintln!(
                "audio: {} -> {} tokens x {} dims in {:.2} s",
                src,
                clip.len(),
                clip.first().map_or(0, Vec::len),
                te.elapsed().as_secs_f64()
            );
        }
        audio_clips.push(clip);
    }
    let mut smp = Sampler::greedy();
    smp.temp = a.temp;
    smp.top_p = a.top_p;
    smp.top_k = a.top_k;
    smp.min_p = a.min_p;
    smp.rng = a.seed.max(1);

    // Speech output (stage D): talker + token2wav, with the reference voice prompt.
    let mut speak = None;
    if a.speak {
        let tts = a
            .tts
            .as_deref()
            .context("--speak requires --tts <MiniCPM-o-5_5-tts-F16.gguf>")?;
        let t2w_dir = a
            .token2wav
            .as_deref()
            .context("--speak requires --token2wav <token2wav-gguf dir>")?;
        let ref_wav = a
            .ref_audio
            .as_deref()
            .context("--speak requires --ref-audio <wav>")?;
        let out_wav = a
            .out_wav
            .clone()
            .context("--speak requires --out-wav <path>")?;
        if a.audio_mmproj.is_none() {
            bail!("--speak requires --audio-mmproj to encode the reference voice audio");
        }
        let tr = Instant::now();
        let dev = if a.gpu {
            omni.gpu_backend()
                .and_then(|b| ai00_engine::omni::gpu::GpuDev::open(b).ok())
                .map(std::rc::Rc::new)
        } else {
            None
        };
        let (talker, t2w) = match dev {
            Some(dev) => {
                let res = (|| -> anyhow::Result<(Talker, Token2Wav)> {
                    let talker = Talker::open_gpu(tts, a.tts_projector.as_deref(), dev.clone())?;
                    let t2w = Token2Wav::open_gpu(t2w_dir, dev)?;
                    Ok((talker, t2w))
                })();
                match res {
                    Ok(pair) => {
                        eprintln!("speech: talker + DiT on GPU");
                        pair
                    }
                    Err(e) => {
                        eprintln!("speech: GPU speech modules unavailable ({e:#}); using CPU");
                        (
                            Talker::open(tts, a.tts_projector.as_deref())?,
                            Token2Wav::open(t2w_dir)?,
                        )
                    }
                }
            }
            None => (
                Talker::open(tts, a.tts_projector.as_deref())?,
                Token2Wav::open(t2w_dir)?,
            ),
        };
        eprintln!(
            "speech: talker + token2wav loaded in {:.1} s",
            tr.elapsed().as_secs_f64()
        );
        let te = Instant::now();
        let ref_clip = omni.encode_audio(ref_wav)?;
        if a.verbose {
            eprintln!(
                "speech: reference voice {} -> {} tokens in {:.2} s",
                ref_wav.display(),
                ref_clip.len(),
                te.elapsed().as_secs_f64()
            );
        }
        speak = Some((talker, t2w, ref_clip, out_wav));
    }

    let mut run = |omni: &mut Omni,
                   speak: &mut Option<(Talker, Token2Wav, Vec<Vec<f32>>, PathBuf)>,
                   prompt: &str|
     -> anyhow::Result<()> {
        omni.reset()?;
        let mut out = std::io::stdout();
        let res = if let Some((talker, t2w, ref_clip, out_wav)) = speak.as_mut() {
            let (p, embs) = omni.prepare_speak(prompt, std::slice::from_ref(ref_clip))?;
            let res = omni.generate_prepared(&p, &embs, &mut smp, a.n, &mut |piece| {
                out.write_all(piece.as_bytes())?;
                out.flush()?;
                Ok(())
            })?;
            println!();
            let n = res.ids.len().max(1) as f64;
            eprintln!(
                "omni: {} prompt tokens ({} media), {} generated: prefill {:.2} s ({:.1} tok/s), decode {:.2} s ({:.1} tok/s)",
                res.prompt_tokens,
                res.media_tokens,
                res.ids.len(),
                res.prefill_secs,
                res.prompt_tokens as f64 / res.prefill_secs.max(1e-9),
                res.decode_secs,
                n / res.decode_secs.max(1e-9)
            );
            let tt = Instant::now();
            let cond = talker.build_condition(&res.ids, &res.hiddens)?;
            let sampling = TtsSampling {
                temperature: a.tts_temp,
                seed: a.seed,
                ..TtsSampling::default()
            };
            let audio_tokens = talker.generate(&cond, a.tts_max_new, &sampling)?;
            let talker_secs = tt.elapsed().as_secs_f64();
            let tw = Instant::now();
            let wav = t2w.synthesize(&audio_tokens)?;
            write_wav_mono16(out_wav, &wav, 24_000)?;
            let secs = wav.len() as f64 / 24_000.0;
            eprintln!(
                "speech: {} audio tokens -> {:.2} s wav ({} samples) written to {} (talker {:.2} s, token2wav {:.2} s)",
                audio_tokens.len(),
                secs,
                wav.len(),
                out_wav.display(),
                talker_secs,
                tw.elapsed().as_secs_f64()
            );
            res
        } else {
            let res = omni.generate(
                a.system.as_deref(),
                prompt,
                &images,
                &audio_clips,
                a.thinking,
                &mut smp,
                a.n,
                &mut |piece| {
                    out.write_all(piece.as_bytes())?;
                    out.flush()?;
                    Ok(())
                },
            )?;
            println!();
            let n = res.ids.len().max(1) as f64;
            eprintln!(
                "omni: {} prompt tokens ({} media), {} generated: prefill {:.2} s ({:.1} tok/s), decode {:.2} s ({:.1} tok/s)",
                res.prompt_tokens,
                res.media_tokens,
                res.ids.len(),
                res.prefill_secs,
                res.prompt_tokens as f64 / res.prefill_secs.max(1e-9),
                res.decode_secs,
                n / res.decode_secs.max(1e-9)
            );
            res
        };
        let _ = res;
        Ok(())
    };

    if let Some(p) = a.prompt {
        run(&mut omni, &mut speak, &p)?;
    } else {
        let stdin = std::io::stdin();
        for line in stdin.lock().lines() {
            let line = line.context("read stdin")?;
            let prompt = line.trim_end();
            if prompt.is_empty() {
                continue;
            }
            run(&mut omni, &mut speak, prompt)?;
        }
    }
    Ok(())
}
