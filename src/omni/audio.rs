//! MiniCPM-o 5.5 audio input: WAV decoding, Whisper log-mel with the filterbank embedded in the audio GGUF,
//! the 24-layer Whisper encoder, the 2-layer audio projector and 5-frame average pooling.
//!
//! The audio GGUF (`audio/MiniCPM-o-5_5-audio-F16.gguf`, architecture `whisper`) holds a 1024-d / 16-head /
//! 24-layer pre-LN Whisper encoder (conv1 80->1024 k3 stride 1, conv2 1024->1024 k3 stride 2, GELU erf,
//! learned 1500-entry positional table, LayerNorm eps 1e-5), `audio_projector.linear1/linear2`
//! (1024->2048->2048 with ReLU) and the 80x201 log-mel filters. A clip of `n` 16 kHz samples is padded to
//! whole 100 ms units, encoded in at most 30 s chunks, and yields `n / 1600` rows of 2048-d embeddings
//! (10 tokens per second).

use crate::audio::{f32_vec, gelu_erf, layer_norm_rows, tensor};
use crate::gguf::Gguf;
use crate::omni::dense::{Dense, linear_f32};
use crate::weights::sgemm_nt;
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use std::path::Path;

const SAMPLE_RATE: usize = 16_000;
const N_FFT: usize = 400;
const N_BINS: usize = N_FFT / 2 + 1;
const HOP: usize = 160;
const MEL_PAD: usize = N_FFT / 2;
/// One encoder pass covers at most 30 s (`encoder.positional_embedding` has 1500 conv frames).
pub const MAX_CHUNK_SAMPLES: usize = 30 * SAMPLE_RATE;
/// Chunked-attention width in 50 Hz encoder frames (1 s of audio, `audio_chunk_length=1.0`).
const CHUNK_FRAMES: usize = 50;

/// Rows of embeddings an encoded clip produces (the chat template reserves this many `<unk>` slots).
/// Matches the reference processor: mel frames are `ceil(samples / 160)` per at-most-30 s chunk and the
/// pooled tokens follow `(conv_frames - 5) / 5 + 1`.
pub fn tokens_for_samples(n_samples: usize) -> usize {
    if n_samples == 0 {
        return 0;
    }
    let mut total = 0;
    let mut left = n_samples;
    while left > 0 {
        let chunk = left.min(MAX_CHUNK_SAMPLES);
        let frames = chunk.div_ceil(HOP);
        let conv = (frames - 1) / 2 + 1;
        if conv >= 5 {
            total += (conv - 5) / 5 + 1;
        }
        left -= chunk;
    }
    total
}

struct WhisperLayer {
    attn_ln_w: Vec<f32>,
    attn_ln_b: Vec<f32>,
    q: Dense,
    k: Dense,
    v: Dense,
    o: Dense,
    mlp_ln_w: Vec<f32>,
    mlp_ln_b: Vec<f32>,
    up: Dense,
    down: Dense,
}

pub struct WhisperEncoder {
    n_mel: usize,
    n_layer: usize,
    n_embd: usize,
    n_head: usize,
    pool_step: usize,
    eps: f32,
    filters: Vec<f32>,
    conv1_w: Vec<f32>,
    conv1_b: Vec<f32>,
    conv2_w: Vec<f32>,
    conv2_b: Vec<f32>,
    pos: Vec<f32>,
    ln_post_w: Vec<f32>,
    ln_post_b: Vec<f32>,
    layers: Vec<WhisperLayer>,
    proj1: Dense,
    proj2: Dense,
}

fn meta_u(g: &Gguf, key: &str) -> Result<usize> {
    let v = g
        .get(key)
        .with_context(|| format!("audio encoder: missing {key}"))?;
    Ok(v.as_u64()
        .with_context(|| format!("audio encoder: {key} is not an integer"))? as usize)
}

impl WhisperEncoder {
    pub fn open(path: &Path) -> Result<Self> {
        let g: &'static Gguf = Box::leak(Box::new(
            Gguf::open(path).with_context(|| format!("opening {}", path.display()))?,
        ));
        let arch = g
            .get("general.architecture")
            .ok()
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        ensure!(
            arch == "whisper",
            "audio encoder: unsupported architecture '{arch}' (expected whisper)"
        );
        let n_layer = meta_u(g, "encoder_layers")?;
        let n_embd = meta_u(g, "d_model")?;
        let n_head = meta_u(g, "encoder_attention_heads")?;
        let n_ff = meta_u(g, "encoder_ffn_dim").unwrap_or(n_embd * 4);
        let n_mel = meta_u(g, "n_mel").unwrap_or(80);
        let n_bins = meta_u(g, "n_fft").unwrap_or(N_BINS);
        let pool_step = meta_u(g, "audio_pool_step").unwrap_or(5);
        ensure!(
            n_head > 0 && n_embd % n_head == 0,
            "audio encoder: d_model {n_embd} is not divisible by {n_head} heads"
        );
        ensure!(
            n_bins == N_BINS,
            "audio encoder: filterbank has {n_bins} bins, expected {N_BINS}"
        );
        let filters: Vec<f32> = g
            .get("filters")
            .context("audio encoder: missing filters metadata")?
            .as_arr()
            .context("audio encoder: filters is not an array")?
            .iter()
            .map(|v| v.as_f32().unwrap_or(0.0))
            .collect();
        ensure!(
            filters.len() == n_mel * n_bins,
            "audio encoder: filters has {} values, expected {}",
            filters.len(),
            n_mel * n_bins
        );

        let conv1_w =
            f32_vec(g, "encoder.conv1.weight").context("audio encoder: encoder.conv1.weight")?;
        let conv2_w =
            f32_vec(g, "encoder.conv2.weight").context("audio encoder: encoder.conv2.weight")?;
        ensure!(
            conv1_w.len() == n_embd * n_mel * 3,
            "audio encoder: conv1 weight has {} values, expected {}",
            conv1_w.len(),
            n_embd * n_mel * 3
        );
        ensure!(
            conv2_w.len() == n_embd * n_embd * 3,
            "audio encoder: conv2 weight has {} values, expected {}",
            conv2_w.len(),
            n_embd * n_embd * 3
        );
        let pos = f32_vec(g, "encoder.positional_embedding")?;
        ensure!(
            pos.len() % n_embd == 0 && !pos.is_empty(),
            "audio encoder: positional_embedding shape"
        );

        let mut layers = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            let p = |s: &str| format!("encoder.blocks.{i}.{s}");
            let w = |s: &str| -> Result<Dense> {
                let t = tensor(g, &p(s)).with_context(|| format!("audio encoder: {}", p(s)))?;
                Ok(Dense::from_tensor(&t, Vec::new()))
            };
            let wb = |s: &str, b: &str| -> Result<Dense> {
                let t = tensor(g, &p(s)).with_context(|| format!("audio encoder: {}", p(s)))?;
                Ok(Dense::from_tensor(&t, f32_vec(g, &p(b))?))
            };
            let f = |s: &str| -> Result<Vec<f32>> {
                f32_vec(g, &p(s)).with_context(|| format!("audio encoder: {}", p(s)))
            };
            let q = wb("attn.query.weight", "attn.query.bias")?;
            let k = w("attn.key.weight")?;
            let v = wb("attn.value.weight", "attn.value.bias")?;
            let o = wb("attn.out.weight", "attn.out.bias")?;
            let up = wb("mlp.0.weight", "mlp.0.bias")?;
            let down = wb("mlp.2.weight", "mlp.2.bias")?;
            ensure!(
                q.cols == n_embd && q.rows == n_embd,
                "audio encoder: {} shape {}x{}",
                p("attn.query.weight"),
                q.cols,
                q.rows
            );
            ensure!(
                k.cols == n_embd && k.rows == n_embd,
                "audio encoder: {} shape {}x{}",
                p("attn.key.weight"),
                k.cols,
                k.rows
            );
            ensure!(
                v.cols == n_embd && v.rows == n_embd,
                "audio encoder: {} shape {}x{}",
                p("attn.value.weight"),
                v.cols,
                v.rows
            );
            ensure!(
                o.cols == n_embd && o.rows == n_embd,
                "audio encoder: {} shape {}x{}",
                p("attn.out.weight"),
                o.cols,
                o.rows
            );
            ensure!(
                up.cols == n_embd && up.rows == n_ff,
                "audio encoder: {} shape {}x{}",
                p("mlp.0.weight"),
                up.cols,
                up.rows
            );
            ensure!(
                down.cols == n_ff && down.rows == n_embd,
                "audio encoder: {} shape {}x{}",
                p("mlp.2.weight"),
                down.cols,
                down.rows
            );
            layers.push(WhisperLayer {
                attn_ln_w: f("attn_ln.weight")?,
                attn_ln_b: f("attn_ln.bias")?,
                q,
                k,
                v,
                o,
                mlp_ln_w: f("mlp_ln.weight")?,
                mlp_ln_b: f("mlp_ln.bias")?,
                up,
                down,
            });
        }

        let proj1_t = tensor(g, "audio_projector.linear1.weight")?;
        let proj2_t = tensor(g, "audio_projector.linear2.weight")?;
        ensure!(
            proj1_t.cols == n_embd,
            "audio encoder: audio_projector.linear1 input {} != {n_embd}",
            proj1_t.cols
        );
        ensure!(
            proj2_t.cols == proj1_t.rows,
            "audio encoder: audio_projector.linear2 input {} != {}",
            proj2_t.cols,
            proj1_t.rows
        );
        let proj1 = Dense::from_tensor(&proj1_t, f32_vec(g, "audio_projector.linear1.bias")?);
        let proj2 = Dense::from_tensor(&proj2_t, f32_vec(g, "audio_projector.linear2.bias")?);

        Ok(Self {
            n_mel,
            n_layer,
            n_embd,
            n_head,
            pool_step,
            eps: 1e-5,
            filters,
            conv1_w,
            conv1_b: f32_vec(g, "encoder.conv1.bias")?,
            conv2_w,
            conv2_b: f32_vec(g, "encoder.conv2.bias")?,
            pos,
            ln_post_w: f32_vec(g, "encoder.ln_post.weight")?,
            ln_post_b: f32_vec(g, "encoder.ln_post.bias")?,
            layers,
            proj1,
            proj2,
        })
    }

    pub fn output_dim(&self) -> usize {
        self.proj2.rows
    }
    pub fn n_mel(&self) -> usize {
        self.n_mel
    }
    pub fn n_layer(&self) -> usize {
        self.n_layer
    }
    pub fn n_embd(&self) -> usize {
        self.n_embd
    }

    /// Encode a 16 kHz mono clip into `tokens_for_samples(pcm.len())` rows of `output_dim()` features.
    pub fn encode_pcm(&self, pcm: &[f32]) -> Result<Vec<Vec<f32>>> {
        ensure!(!pcm.is_empty(), "audio: empty clip");
        let expected = tokens_for_samples(pcm.len());
        let mut out = Vec::with_capacity(expected);
        for chunk in pcm.chunks(MAX_CHUNK_SAMPLES) {
            out.extend(self.encode_chunk(chunk)?);
        }
        ensure!(
            out.len() == expected,
            "audio: encoder produced {} tokens, expected {expected}",
            out.len()
        );
        Ok(out)
    }

    fn encode_chunk(&self, pcm: &[f32]) -> Result<Vec<Vec<f32>>> {
        let n_frames = pcm.len().div_ceil(HOP);
        ensure!(
            n_frames >= 9,
            "audio: chunk of {} samples is shorter than 0.09 s",
            pcm.len()
        );
        // Zero-pad the waveform to whole mel hops for the frame windows (the reference computes its
        // features on the 30 s zero-padded buffer).
        let mut padded = vec![0f32; n_frames * HOP];
        padded[..pcm.len()].copy_from_slice(pcm);
        let mel = self.log_mel(&padded, n_frames);
        let h1 = conv1d_gelu(
            &mel,
            n_frames,
            self.n_mel,
            self.n_embd,
            3,
            1,
            &self.conv1_w,
            &self.conv1_b,
        );
        let nt = (n_frames - 1) / 2 + 1;
        let mut x = conv1d_gelu(
            &h1,
            n_frames,
            self.n_embd,
            self.n_embd,
            3,
            2,
            &self.conv2_w,
            &self.conv2_b,
        );
        ensure!(
            x.len() == nt * self.n_embd,
            "audio: conv2 produced {} values for {nt} frames",
            x.len()
        );
        let pos_len = self.pos.len() / self.n_embd;
        ensure!(
            nt <= pos_len,
            "audio: {nt} encoder frames exceed the {pos_len} positional embeddings"
        );
        for (t, row) in x.chunks_exact_mut(self.n_embd).enumerate() {
            let p = &self.pos[t * self.n_embd..(t + 1) * self.n_embd];
            for (v, pv) in row.iter_mut().zip(p) {
                *v += *pv;
            }
        }
        let hd = self.n_embd / self.n_head;
        let scale = 1.0 / (hd as f32).sqrt();
        for layer in &self.layers {
            let h = layer_norm_rows(
                &x,
                self.n_embd,
                &layer.attn_ln_w,
                &layer.attn_ln_b,
                self.eps,
            );
            let q = layer.q.mul(&h, nt);
            let k = layer.k.mul(&h, nt);
            let v = layer.v.mul(&h, nt);
            let att = attention(&q, &k, &v, nt, self.n_head, hd, scale, CHUNK_FRAMES);
            let o = layer.o.mul(&att, nt);
            for (a, b) in x.iter_mut().zip(&o) {
                *a += *b;
            }
            let h2 = layer_norm_rows(&x, self.n_embd, &layer.mlp_ln_w, &layer.mlp_ln_b, self.eps);
            let mut up = layer.up.mul(&h2, nt);
            up.par_iter_mut().for_each(|v| *v = gelu_erf(*v));
            let down = layer.down.mul(&up, nt);
            for (a, b) in x.iter_mut().zip(&down) {
                *a += *b;
            }
        }
        let x = layer_norm_rows(&x, self.n_embd, &self.ln_post_w, &self.ln_post_b, self.eps);
        let mut proj = self.proj1.mul(&x, nt);
        proj.par_iter_mut().for_each(|v| {
            if *v < 0.0 {
                *v = 0.0;
            }
        });
        let proj = self.proj2.mul(&proj, nt);
        let dim = self.proj2.rows;
        let ps = self.pool_step;
        if nt < ps {
            return Ok(Vec::new());
        }
        let n_out = (nt - ps) / ps + 1;
        let inv = 1.0 / ps as f32;
        let mut rows = Vec::with_capacity(n_out);
        for i in 0..n_out {
            let mut row = vec![0f32; dim];
            for t in i * ps..(i + 1) * ps {
                let src = &proj[t * dim..(t + 1) * dim];
                for (a, b) in row.iter_mut().zip(src) {
                    *a += *b;
                }
            }
            for v in row.iter_mut() {
                *v *= inv;
            }
            rows.push(row);
        }
        Ok(rows)
    }

    /// Whisper log-mel (reflect pad 200 left, zero fill right, periodic Hann 400 / hop 160, embedded
    /// 80x201 filterbank, log10 floor 1e-10, dynamic `max - 8` clamp and `(x + 4) / 4`), frame-major.
    fn log_mel(&self, pcm: &[f32], n_frames: usize) -> Vec<f32> {
        let n = pcm.len();
        let mut buf = vec![0f32; n + MEL_PAD + 40];
        for i in 0..MEL_PAD {
            buf[i] = pcm[MEL_PAD - i];
        }
        buf[MEL_PAD..MEL_PAD + n].copy_from_slice(pcm);
        self.log_mel_windows(&buf, n_frames)
    }

    /// Mel frames `0..n_frames` from an already padded buffer (`buf[t*HOP .. t*HOP+N_FFT]`), with the
    /// dynamic `max - 8` clamp taken over these frames.
    fn log_mel_windows(&self, buf: &[f32], n_frames: usize) -> Vec<f32> {
        let hann: Vec<f32> = (0..N_FFT)
            .map(|i| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / N_FFT as f32).cos()))
            .collect();
        let cos_tab: Vec<f32> = (0..N_FFT)
            .map(|i| (2.0 * std::f32::consts::PI * i as f32 / N_FFT as f32).cos())
            .collect();
        let sin_tab: Vec<f32> = (0..N_FFT)
            .map(|i| (2.0 * std::f32::consts::PI * i as f32 / N_FFT as f32).sin())
            .collect();
        let n_mel = self.n_mel;
        let mut mel = vec![0f32; n_frames * n_mel];
        mel.par_chunks_mut(n_mel).enumerate().for_each(|(t, dst)| {
            let seg = &buf[t * HOP..t * HOP + N_FFT];
            let mut frame = [0f32; N_FFT];
            for j in 0..N_FFT {
                frame[j] = hann[j] * seg[j];
            }
            let mut pow = [0f32; N_BINS];
            for (k, pk) in pow.iter_mut().enumerate() {
                let (mut re, mut im) = (0f32, 0f32);
                for (j, &fv) in frame.iter().enumerate() {
                    let idx = (j * k) % N_FFT;
                    re += fv * cos_tab[idx];
                    im -= fv * sin_tab[idx];
                }
                *pk = re * re + im * im;
            }
            for (m, slot) in dst.iter_mut().enumerate() {
                let f = &self.filters[m * N_BINS..(m + 1) * N_BINS];
                let mut sum = 0f64;
                for k in 0..N_BINS {
                    sum += pow[k] as f64 * f[k] as f64;
                }
                *slot = sum.max(1e-10).log10() as f32;
            }
        });
        let mmax = mel.iter().copied().fold(f32::NEG_INFINITY, f32::max) - 8.0;
        mel.par_iter_mut()
            .for_each(|v| *v = (v.max(mmax) + 4.0) / 4.0);
        mel
    }
}

/// Streaming state of the 1 s chunk-causal Whisper encoder: per-layer K/V caches for the conv frames
/// processed so far in the current ≤30 s window, plus mel/conv boundary context (one frame of lookahead).
pub struct WhisperEncoderStream {
    layers: Vec<StreamLayer>,
    frames: usize,
    has_prev: bool,
    prev_mel: Vec<f32>,
    prev_h1: Vec<f32>,
    prev_pcm: Vec<f32>,
}

struct StreamLayer {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl WhisperEncoderStream {
    pub fn new(enc: &WhisperEncoder) -> WhisperEncoderStream {
        let mut s = WhisperEncoderStream {
            layers: Vec::new(),
            frames: 0,
            has_prev: false,
            prev_mel: vec![0f32; enc.n_mel],
            prev_h1: vec![0f32; enc.n_embd],
            prev_pcm: vec![0f32; MEL_PAD],
        };
        s.reset(enc);
        s
    }

    fn reset(&mut self, enc: &WhisperEncoder) {
        self.layers = (0..enc.n_layer)
            .map(|_| StreamLayer {
                k: vec![Vec::new(); enc.n_head],
                v: vec![Vec::new(); enc.n_head],
            })
            .collect();
        self.frames = 0;
        self.has_prev = false;
        self.prev_mel.fill(0.0);
        self.prev_h1.fill(0.0);
        self.prev_pcm.fill(0.0);
    }

    /// Encode one 1 s unit (`pcm.len() == 16000`); `lookahead` supplies up to 200 samples of the next unit
    /// for the boundary mel frame (zero-padded when shorter). Returns the 10 new audio embeddings.
    pub fn push_unit(
        &mut self,
        enc: &WhisperEncoder,
        pcm: &[f32],
        lookahead: &[f32],
    ) -> Result<Vec<Vec<f32>>> {
        ensure!(
            pcm.len() == SAMPLE_RATE,
            "audio stream: unit must be {SAMPLE_RATE} samples, got {}",
            pcm.len()
        );
        let pos_len = enc.pos.len() / enc.n_embd;
        if self.frames + 50 > pos_len {
            self.reset(enc);
        }
        // Mel frames 0..=100: frame 100 is the lookahead frame that starts the next unit.
        let n_mel = enc.n_mel;
        let ne = enc.n_embd;
        let mut buf = vec![0f32; MEL_PAD + SAMPLE_RATE + MEL_PAD];
        if self.has_prev {
            buf[..MEL_PAD].copy_from_slice(&self.prev_pcm);
        } else {
            for i in 0..MEL_PAD {
                buf[i] = pcm[MEL_PAD - i];
            }
        }
        buf[MEL_PAD..MEL_PAD + SAMPLE_RATE].copy_from_slice(pcm);
        let nla = lookahead.len().min(MEL_PAD);
        if nla > 0 {
            buf[MEL_PAD + SAMPLE_RATE..MEL_PAD + SAMPLE_RATE + nla]
                .copy_from_slice(&lookahead[..nla]);
        }
        let mel = enc.log_mel_windows(&buf, 101);
        self.prev_pcm.copy_from_slice(&pcm[SAMPLE_RATE - MEL_PAD..]);

        // conv1 over local frames 0..100 (input frames -1..=100; -1 is the previous unit's last frame).
        let kdim1 = 3 * n_mel;
        let mut col1 = vec![0f32; 100 * kdim1];
        for t in 0..100 {
            let row = &mut col1[t * kdim1..(t + 1) * kdim1];
            for kw in 0..3 {
                let f = t + kw;
                let src: &[f32] = if f == 0 {
                    if self.has_prev {
                        &self.prev_mel[..n_mel]
                    } else {
                        continue;
                    }
                } else {
                    let mi = f - 1;
                    &mel[mi * n_mel..(mi + 1) * n_mel]
                };
                for ic in 0..n_mel {
                    row[ic * 3 + kw] = src[ic];
                }
            }
        }
        let mut h1 = linear_f32(&enc.conv1_w, ne, kdim1, &col1, 100, &enc.conv1_b);
        h1.par_chunks_mut(4096)
            .for_each(|c| c.iter_mut().for_each(|v| *v = gelu_erf(*v)));
        let last_h1 = h1[99 * ne..100 * ne].to_vec();

        // conv2 (stride 2): outputs 50 frames from conv1 frames -1..=99.
        let kdim2 = 3 * ne;
        let mut col2 = vec![0f32; 50 * kdim2];
        for t in 0..50 {
            let row = &mut col2[t * kdim2..(t + 1) * kdim2];
            for kw in 0..3 {
                let idx = 2 * t + kw; // seq[0] = previous conv1 frame, seq[1+j] = h1[j]
                let src: &[f32] = if idx == 0 {
                    if self.has_prev {
                        &self.prev_h1[..ne]
                    } else {
                        continue;
                    }
                } else {
                    let hi = idx - 1;
                    &h1[hi * ne..(hi + 1) * ne]
                };
                for ic in 0..ne {
                    row[ic * 3 + kw] = src[ic];
                }
            }
        }
        let mut x = linear_f32(&enc.conv2_w, ne, kdim2, &col2, 50, &enc.conv2_b);
        x.par_chunks_mut(4096)
            .for_each(|c| c.iter_mut().for_each(|v| *v = gelu_erf(*v)));

        let base = self.frames;
        for t in 0..50 {
            let p = &enc.pos[(base + t) * ne..(base + t + 1) * ne];
            for (v, pv) in x[t * ne..(t + 1) * ne].iter_mut().zip(p) {
                *v += *pv;
            }
        }

        let nh = enc.n_head;
        let hd = ne / nh;
        let scale = 1.0 / (hd as f32).sqrt();
        let total = self.frames + 50;
        for li in 0..enc.n_layer {
            let layer = &enc.layers[li];
            let h = layer_norm_rows(&x, ne, &layer.attn_ln_w, &layer.attn_ln_b, enc.eps);
            let q = layer.q.mul(&h, 50);
            let k = layer.k.mul(&h, 50);
            let v = layer.v.mul(&h, 50);
            {
                let StreamLayer { k: ks, v: vs } = &mut self.layers[li];
                for head in 0..nh {
                    let kc = &mut ks[head];
                    let vc = &mut vs[head];
                    for t in 0..50 {
                        let off = t * ne + head * hd;
                        kc.extend_from_slice(&k[off..off + hd]);
                        vc.extend_from_slice(&v[off..off + hd]);
                    }
                }
            }
            let caches = &self.layers[li];
            let heads: Vec<(usize, Vec<f32>)> = (0..nh)
                .into_par_iter()
                .map(|head| {
                    let k_head = &caches.k[head];
                    let v_head = &caches.v[head];
                    let mut qh = vec![0f32; 50 * hd];
                    for t in 0..50 {
                        let off = t * ne + head * hd;
                        qh[t * hd..(t + 1) * hd].copy_from_slice(&q[off..off + hd]);
                    }
                    let mut scores = vec![0f32; 50 * total];
                    sgemm_nt(&qh, k_head, &mut scores, 50, total, hd, total, scale);
                    for t in 0..50 {
                        let row = &mut scores[t * total..(t + 1) * total];
                        let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                        let mut sum = 0f32;
                        for x in row.iter_mut() {
                            *x = (*x - mx).exp();
                            sum += *x;
                        }
                        let inv = 1.0 / sum;
                        for x in row.iter_mut() {
                            *x *= inv;
                        }
                    }
                    let mut vt = vec![0f32; hd * total];
                    for j in 0..total {
                        let src = &v_head[j * hd..(j + 1) * hd];
                        for d in 0..hd {
                            vt[d * total + j] = src[d];
                        }
                    }
                    let mut oh = vec![0f32; 50 * hd];
                    sgemm_nt(&scores, &vt, &mut oh, 50, hd, total, hd, 1.0);
                    (head, oh)
                })
                .collect();
            let mut att = vec![0f32; 50 * ne];
            for (head, oh) in heads {
                for t in 0..50 {
                    att[t * ne + head * hd..t * ne + (head + 1) * hd]
                        .copy_from_slice(&oh[t * hd..(t + 1) * hd]);
                }
            }
            let o = layer.o.mul(&att, 50);
            for (a, b) in x.iter_mut().zip(&o) {
                *a += *b;
            }
            let h2 = layer_norm_rows(&x, ne, &layer.mlp_ln_w, &layer.mlp_ln_b, enc.eps);
            let mut up = layer.up.mul(&h2, 50);
            up.par_chunks_mut(4096)
                .for_each(|c| c.iter_mut().for_each(|v| *v = gelu_erf(*v)));
            let down = layer.down.mul(&up, 50);
            for (a, b) in x.iter_mut().zip(&down) {
                *a += *b;
            }
        }
        let x = layer_norm_rows(&x, ne, &enc.ln_post_w, &enc.ln_post_b, enc.eps);
        let mut proj = enc.proj1.mul(&x, 50);
        proj.par_chunks_mut(4096).for_each(|c| {
            for v in c.iter_mut() {
                if *v < 0.0 {
                    *v = 0.0;
                }
            }
        });
        let proj = enc.proj2.mul(&proj, 50);
        let dim = enc.proj2.rows;
        let ps = enc.pool_step;
        ensure!(ps > 0 && ps <= 50, "audio stream: pool_step {ps}");
        let n_out = (50 - ps) / ps + 1;
        let inv = 1.0 / ps as f32;
        let mut rows = Vec::with_capacity(n_out);
        for i in 0..n_out {
            let mut row = vec![0f32; dim];
            for t in i * ps..(i + 1) * ps {
                let src = &proj[t * dim..(t + 1) * dim];
                for (a, b) in row.iter_mut().zip(src) {
                    *a += *b;
                }
            }
            for v in row.iter_mut() {
                *v *= inv;
            }
            rows.push(row);
        }

        self.prev_mel.copy_from_slice(&mel[99 * n_mel..100 * n_mel]);
        self.prev_h1 = last_h1;
        self.has_prev = true;
        self.frames = total;
        Ok(rows)
    }
}

/// Conv1d (kernel 3, pad 1) over frame-major `[time][in_ch]` input with the GGUF row layout
/// `w[out_ch][in_ch * k]` (k fastest), then bias add and GELU erf. Returns `[time_out][out_ch]`.
#[allow(clippy::too_many_arguments)]
fn conv1d_gelu(
    x: &[f32],
    nt_in: usize,
    in_ch: usize,
    out_ch: usize,
    k: usize,
    stride: usize,
    w: &[f32],
    b: &[f32],
) -> Vec<f32> {
    let nt_out = (nt_in - 1) / stride + 1;
    let kdim = in_ch * k;
    let pad = (k / 2) as isize;
    const BAND: usize = 64;
    let mut y = vec![0f32; nt_out * out_ch];
    y.par_chunks_mut(BAND * out_ch)
        .enumerate()
        .for_each(|(bi, out)| {
            let m = out.len() / out_ch;
            let o0 = bi * BAND;
            let mut col = vec![0f32; m * kdim];
            for row in 0..m {
                let o = (o0 + row) as isize * stride as isize - pad;
                let dst = &mut col[row * kdim..(row + 1) * kdim];
                for kw in 0..k {
                    let t = o + kw as isize;
                    if t < 0 || t >= nt_in as isize {
                        continue;
                    }
                    let src = &x[t as usize * in_ch..(t as usize + 1) * in_ch];
                    for ic in 0..in_ch {
                        dst[ic * k + kw] = src[ic];
                    }
                }
            }
            crate::weights::sgemm_nt(&col, w, out, m, out_ch, kdim, out_ch, 1.0);
            for row in out.chunks_exact_mut(out_ch) {
                for o in 0..out_ch {
                    row[o] = gelu_erf(row[o] + b[o]);
                }
            }
        });
    y
}

/// Chunked self-attention on `[tokens][heads * head_dim]` rows: query `i` attends keys `j` in
/// `[0, min(((i / chunk) + 1) * chunk, nt))` (the reference's `subsequent_chunk_mask` with one-second chunks
/// over the 50 Hz encoder frames: each frame sees all earlier chunks plus its own chunk, never future ones).
#[allow(clippy::too_many_arguments)]
fn attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    nt: usize,
    nh: usize,
    hd: usize,
    scale: f32,
    chunk: usize,
) -> Vec<f32> {
    let ne = nh * hd;
    let heads: Vec<(usize, Vec<f32>)> = (0..nh)
        .into_par_iter()
        .map(|head| {
            let off = head * hd;
            let mut scores = vec![0f32; nt];
            let mut out = vec![0f32; nt * hd];
            for i in 0..nt {
                let qi = &q[i * ne + off..i * ne + off + hd];
                let limit = (((i / chunk) + 1) * chunk).min(nt);
                for j in 0..limit {
                    let kj = &k[j * ne + off..j * ne + off + hd];
                    scores[j] = qi.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>() * scale;
                }
                let mx = scores[..limit]
                    .iter()
                    .copied()
                    .fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0f32;
                for s in scores[..limit].iter_mut() {
                    *s = (*s - mx).exp();
                    sum += *s;
                }
                let inv = 1.0 / sum;
                let dst = &mut out[i * hd..(i + 1) * hd];
                for j in 0..limit {
                    let wgt = scores[j] * inv;
                    if wgt == 0.0 {
                        continue;
                    }
                    let vj = &v[j * ne + off..j * ne + off + hd];
                    for d in 0..hd {
                        dst[d] += wgt * vj[d];
                    }
                }
            }
            (head, out)
        })
        .collect();
    let mut att = vec![0f32; nt * ne];
    for (head, out) in heads {
        let off = head * hd;
        for i in 0..nt {
            att[i * ne + off..i * ne + off + hd].copy_from_slice(&out[i * hd..(i + 1) * hd]);
        }
    }
    att
}

/// Decode a RIFF/WAVE file (PCM 8/16/24/32-bit or IEEE float 32/64-bit, any channel count) into mono 16 kHz f32.
pub fn load_wav_mono16k(path: &Path) -> Result<Vec<f32>> {
    let bytes =
        std::fs::read(path).with_context(|| format!("audio: reading {}", path.display()))?;
    decode_wav(&bytes)
}

pub fn decode_wav(b: &[u8]) -> Result<Vec<f32>> {
    ensure!(
        b.len() >= 12 && &b[0..4] == b"RIFF" && &b[8..12] == b"WAVE",
        "audio: not a RIFF/WAVE file"
    );
    let mut pos = 12usize;
    let mut fmt: Option<(u16, usize, u32, u16)> = None;
    let mut data: Option<&[u8]> = None;
    while pos + 8 <= b.len() {
        let id = &b[pos..pos + 4];
        let len = u32::from_le_bytes(b[pos + 4..pos + 8].try_into()?) as usize;
        let end = pos
            .checked_add(8 + len)
            .context("audio: chunk length overflow")?;
        let body = b
            .get(pos + 8..end)
            .with_context(|| format!("audio: truncated {} chunk", String::from_utf8_lossy(id)))?;
        match id {
            b"fmt " => {
                ensure!(len >= 16, "audio: short fmt chunk");
                let mut tag = u16::from_le_bytes([body[0], body[1]]);
                let channels = u16::from_le_bytes([body[2], body[3]]) as usize;
                let rate = u32::from_le_bytes(body[4..8].try_into()?);
                let bits = u16::from_le_bytes([body[14], body[15]]);
                if tag == 0xFFFE && len >= 40 {
                    tag = u16::from_le_bytes([body[24], body[25]]);
                }
                fmt = Some((tag, channels, rate, bits));
            }
            b"data" => data = Some(body),
            _ => {}
        }
        pos = end + (len & 1);
    }
    let (tag, channels, rate, bits) = fmt.context("audio: WAV has no fmt chunk")?;
    let data = data.context("audio: WAV has no data chunk")?;
    ensure!(
        channels > 0 && rate > 0,
        "audio: WAV fmt channels={channels} rate={rate}"
    );
    let width = (bits as usize).div_ceil(8);
    ensure!(width > 0, "audio: WAV bits_per_sample={bits}");
    let frame_bytes = width * channels;
    let n_frames = data.len() / frame_bytes;
    let mut mono = Vec::with_capacity(n_frames);
    for i in 0..n_frames {
        let mut sum = 0f32;
        for c in 0..channels {
            let s = &data[i * frame_bytes + c * width..i * frame_bytes + (c + 1) * width];
            let v = match (tag, bits) {
                (1, 8) => (s[0] as f32 - 128.0) / 128.0,
                (1, 16) => i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0,
                (1, 24) => {
                    ((i32::from_le_bytes([s[0], s[1], s[2], 0]) << 8) >> 8) as f32 / 8_388_608.0
                }
                (1, 32) => i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f32 / 2_147_483_648.0,
                (3, 32) => f32::from_le_bytes([s[0], s[1], s[2], s[3]]),
                (3, 64) => f64::from_le_bytes(s[..8].try_into()?) as f32,
                _ => anyhow::bail!(
                    "audio: unsupported WAV format tag {tag} with {bits} bits per sample"
                ),
            };
            sum += v;
        }
        mono.push(sum / channels as f32);
    }
    if rate as usize == SAMPLE_RATE {
        return Ok(mono);
    }
    // Linear-interpolation resample to 16 kHz.
    let ratio = rate as f64 / SAMPLE_RATE as f64;
    let n_out = (mono.len() as f64 / ratio) as usize;
    let mut out = Vec::with_capacity(n_out);
    for i in 0..n_out {
        let x = i as f64 * ratio;
        let i0 = x.floor() as usize;
        let frac = (x - i0 as f64) as f32;
        let a = mono.get(i0).copied().unwrap_or(0.0);
        let b = mono.get(i0 + 1).copied().unwrap_or(a);
        out.push(a + (b - a) * frac);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_counts_follow_reference_frames() {
        assert_eq!(tokens_for_samples(16_000), 10);
        assert_eq!(tokens_for_samples(1_600), 1);
        assert_eq!(tokens_for_samples(1_630), 1);
        assert_eq!(tokens_for_samples(96_256), 60);
        assert_eq!(tokens_for_samples(MAX_CHUNK_SAMPLES), 300);
        assert_eq!(tokens_for_samples(MAX_CHUNK_SAMPLES + 16_000), 310);
    }

    #[test]
    fn wav_decoder_reads_pcm16_mono() {
        let samples: [i16; 4] = [0, 16384, -16384, -32768];
        let mut b: Vec<u8> = Vec::new();
        b.extend_from_slice(b"RIFF");
        b.extend_from_slice(&(36u32 + 8).to_le_bytes());
        b.extend_from_slice(b"WAVEfmt ");
        b.extend_from_slice(&16u32.to_le_bytes());
        b.extend_from_slice(&1u16.to_le_bytes());
        b.extend_from_slice(&1u16.to_le_bytes());
        b.extend_from_slice(&16_000u32.to_le_bytes());
        b.extend_from_slice(&32_000u32.to_le_bytes());
        b.extend_from_slice(&2u16.to_le_bytes());
        b.extend_from_slice(&16u16.to_le_bytes());
        b.extend_from_slice(b"data");
        b.extend_from_slice(&8u32.to_le_bytes());
        for s in samples {
            b.extend_from_slice(&s.to_le_bytes());
        }
        let pcm = decode_wav(&b).unwrap();
        assert_eq!(pcm, vec![0.0, 0.5, -0.5, -1.0]);
    }
}
