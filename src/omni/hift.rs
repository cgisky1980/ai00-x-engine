//! MiniCPM-o 5.5 speech vocoder: the `causal_hift` generator (F0 predictor + harmonic/noise source +
//! 3-stage upsampling HiFT decoder with STFT/ISTFT) driven by the reference's bounded-history streaming
//! state (16 mel-frame blocks, 8-frame causal delay). Produces 24 kHz mono f32 PCM (480 samples per mel frame).

use crate::gguf::Gguf;
use crate::omni::token2wav::{Conv, leaky_relu_in_place};
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use std::path::Path;

const SAMPLE_RATE: usize = 24_000;
const HOP: usize = 480;
const F0_LEFT: usize = 8;
const F0_RIGHT: usize = 3;
const HISTORY: usize = 31;
const DECODER_RIGHT: usize = 5;
const BLOCK_FRAMES: usize = 16;
const N_FFT: usize = 16;
const ISTFT_HOP: usize = 4;
const N_HARM: usize = 9;
const UP_RATES: [usize; 3] = [8, 5, 3];

/// Uniform [0, 1) noise for the unvoiced excitation: a deterministic hash of the absolute sample position,
/// statistically identical to the reference's 259 MB uniform noise table without holding it in memory.
pub(crate) struct SineTable {
    seed: u64,
}

impl SineTable {
    pub(crate) fn deterministic(seed: u64) -> SineTable {
        SineTable { seed }
    }

    fn get(&self, pos: usize, h: usize) -> f32 {
        let mut z = self.seed
            ^ (pos as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (h as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let u = ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64;
        u as f32
    }
}

struct ConvF64 {
    /// `[k][cin][cout]`
    w: Vec<f64>,
    b: Vec<f64>,
    k: usize,
    cin: usize,
    cout: usize,
    dilation: usize,
    stride: usize,
}

impl ConvF64 {
    fn load(
        g: &'static Gguf,
        name_w: &str,
        name_b: &str,
        cout: usize,
        cin: usize,
        k: usize,
        dilation: usize,
    ) -> Result<ConvF64> {
        let src =
            crate::audio::f32_vec(g, name_w).with_context(|| format!("hift: missing {name_w}"))?;
        ensure!(
            src.len() == cout * cin * k,
            "hift: {name_w} has {} values, expected {}",
            src.len(),
            cout * cin * k
        );
        let mut w = vec![0f64; src.len()];
        for o in 0..cout {
            for i in 0..cin {
                for kk in 0..k {
                    w[(kk * cin + i) * cout + o] = src[(o * cin + i) * k + kk] as f64;
                }
            }
        }
        let b =
            crate::audio::f32_vec(g, name_b).with_context(|| format!("hift: missing {name_b}"))?;
        ensure!(
            b.len() == cout,
            "hift: {name_b} has {} values, expected {cout}",
            b.len()
        );
        Ok(ConvF64 {
            w,
            b: b.into_iter().map(|v| v as f64).collect(),
            k,
            cin,
            cout,
            dilation,
            stride: 1,
        })
    }

    fn forward(&self, x: &[f64], t_in: usize, pad_left: usize, pad_right: usize) -> Vec<f64> {
        let span = (self.k - 1) * self.dilation + 1;
        let t_out = (t_in + pad_left + pad_right).saturating_sub(span) / self.stride + 1;
        let mut out = vec![0f64; t_out * self.cout];
        out.par_chunks_mut(self.cout)
            .enumerate()
            .for_each(|(t, row)| {
                row.copy_from_slice(&self.b);
                for kk in 0..self.k {
                    let p = (t * self.stride) as isize + (kk * self.dilation) as isize
                        - pad_left as isize;
                    if p < 0 || p as usize >= t_in {
                        continue;
                    }
                    let xrow = &x[p as usize * self.cin..(p as usize + 1) * self.cin];
                    let wtap = &self.w[kk * self.cin * self.cout..(kk + 1) * self.cin * self.cout];
                    for i in 0..self.cin {
                        let xv = xrow[i];
                        let wrow = &wtap[i * self.cout..(i + 1) * self.cout];
                        for c in 0..self.cout {
                            row[c] += xv * wrow[c];
                        }
                    }
                }
            });
        out
    }
}

struct F0Predictor {
    convs: Vec<ConvF64>,
    cls_w: Vec<f64>,
    cls_b: f64,
}

impl F0Predictor {
    fn load(g: &'static Gguf) -> Result<F0Predictor> {
        let mut convs = Vec::with_capacity(5);
        let mut names = Vec::new();
        for i in [0, 2, 4, 6, 8] {
            names.push((
                i,
                if i == 0 { 4 } else { 3 },
                if i == 0 { 80 } else { 512 },
                512,
            ));
        }
        for (idx, k, cin, cout) in names {
            convs.push(ConvF64::load(
                g,
                &format!("f0_predictor.condnet.{idx}.weight"),
                &format!("f0_predictor.condnet.{idx}.bias"),
                cout,
                cin,
                k,
                1,
            )?);
        }
        let cls_w: Vec<f64> = crate::audio::f32_vec(g, "f0_predictor.classifier.weight")?
            .into_iter()
            .map(|v| v as f64)
            .collect();
        let cls_b_vec = crate::audio::f32_vec(g, "f0_predictor.classifier.bias")?;
        ensure!(
            cls_w.len() == 512 && cls_b_vec.len() == 1,
            "hift: f0 classifier shape"
        );
        Ok(F0Predictor {
            convs,
            cls_w,
            cls_b: cls_b_vec[0] as f64,
        })
    }

    /// F0 in Hz for `features` (`[t_in][80]` f32 fetched as f64). Non-final returns `t_in - 3` frames
    /// (3 frames of right context are consumed); final returns `t_in` frames.
    fn forward(&self, features: &[f32], t_in: usize, finalize: bool) -> Vec<f32> {
        let x_in: Vec<f64> = features.iter().map(|v| *v as f64).collect();
        // condnet[0] is a right-context conv (kernel 4): final pads 3 zeros on the right, non-final
        // convolves the whole window valid (dropping 3 output frames).
        let mut x = self.convs[0].forward(&x_in, t_in, 0, if finalize { 3 } else { 0 });
        elu_in_place(&mut x);
        let t = x.len() / 512;
        for conv in &self.convs[1..] {
            x = conv.forward(&x, t, 2, 0);
            elu_in_place(&mut x);
        }
        let n = x.len() / 512;
        let mut f0 = vec![0f32; n];
        for i in 0..n {
            let row = &x[i * 512..(i + 1) * 512];
            let mut s = self.cls_b;
            for (w, v) in self.cls_w.iter().zip(row) {
                s += w * v;
            }
            f0[i] = s.abs() as f32;
        }
        f0
    }
}

fn elu_in_place(x: &mut [f64]) {
    for v in x.iter_mut() {
        if *v < 0.0 {
            *v = v.exp() - 1.0;
        }
    }
}

struct ResBlock {
    convs1: Vec<Conv>,
    convs2: Vec<Conv>,
    alpha1: Vec<Vec<f32>>,
    alpha2: Vec<Vec<f32>>,
}

impl ResBlock {
    #[allow(clippy::too_many_arguments)]
    fn load(
        g: &'static Gguf,
        prefix: &str,
        channels: usize,
        kernel: usize,
        dilations: &[usize; 3],
        mono: bool,
    ) -> Result<ResBlock> {
        let mut convs1 = Vec::with_capacity(3);
        let mut convs2 = Vec::with_capacity(3);
        let mut alpha1 = Vec::with_capacity(3);
        let mut alpha2 = Vec::with_capacity(3);
        for (idx, &d) in dilations.iter().enumerate() {
            let p1 = format!("{prefix}.convs1.{idx}");
            let p2 = format!("{prefix}.convs2.{idx}");
            convs1.push(Conv::load(
                g,
                &format!("{p1}.weight"),
                &format!("{p1}.bias"),
                channels,
                channels,
                kernel,
                d,
                1,
                (kernel - 1) * d,
                0,
            )?);
            convs2.push(Conv::load(
                g,
                &format!("{p2}.weight"),
                &format!("{p2}.bias"),
                channels,
                channels,
                kernel,
                1,
                1,
                kernel - 1,
                0,
            )?);
            if mono {
                let a1 = crate::audio::f32_vec(g, &format!("{prefix}.activations1.{idx}.alpha"))?;
                let a2 = crate::audio::f32_vec(g, &format!("{prefix}.activations2.{idx}.alpha"))?;
                ensure!(
                    a1.len() == channels && a2.len() == channels,
                    "hift: {prefix} snake alpha shape"
                );
                alpha1.push(a1);
                alpha2.push(a2);
            } else {
                alpha1.push(vec![1f32; channels]);
                alpha2.push(vec![1f32; channels]);
            }
        }
        Ok(ResBlock {
            convs1,
            convs2,
            alpha1,
            alpha2,
        })
    }

    fn forward(&self, x: &[f32], t: usize, channels: usize) -> Vec<f32> {
        let mut h = x.to_vec();
        for idx in 0..3 {
            let mut xt = snake(&h, &self.alpha1[idx], channels);
            xt = self.convs1[idx].forward(&xt, t);
            xt = snake(&xt, &self.alpha2[idx], channels);
            xt = self.convs2[idx].forward(&xt, t);
            for i in 0..h.len() {
                h[i] += xt[i];
            }
        }
        h
    }
}

/// `Snake(x) = x + sin^2(x * alpha) / alpha` with per-channel linear-scale alpha and the 1e-9 guard.
fn snake(x: &[f32], alpha: &[f32], channels: usize) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    out.par_chunks_mut(channels)
        .enumerate()
        .for_each(|(ti, row)| {
            let src = &x[ti * channels..(ti + 1) * channels];
            for c in 0..channels {
                let a = alpha[c];
                let v = src[c];
                let s = (v * a).sin();
                row[c] = v + (1.0 / (a + 1e-9)) * s * s;
            }
        });
    out
}

pub(crate) struct HiFT {
    f0: F0Predictor,
    f0_threshold: f32,
    sine_amp: f32,
    noise_std: f32,
    l_linear_w: Vec<f32>,
    l_linear_b: f32,
    conv_pre: Conv,
    ups: Vec<Conv>,
    source_downs: Vec<Conv>,
    source_resblocks: Vec<ResBlock>,
    resblocks: Vec<ResBlock>,
    conv_post: Conv,
    audio_limit: f32,
    lrelu_slope: f32,
}

/// Per-utterance bounded streaming state (the reference's `BoundedVocoder.cache`).
pub(crate) struct VocoderStream {
    mel: Vec<f32>, // [frames][80]
    mel_offset: usize,
    source: Vec<f32>, // samples
    source_offset: usize,
    pub source_end: usize,
    phase: [f64; N_HARM],
    pub speech_offset: usize,
    pub finalized: bool,
}

impl HiFT {
    pub(crate) fn open(path: &Path) -> Result<HiFT> {
        let g: &'static Gguf = Box::leak(Box::new(
            Gguf::open(path).with_context(|| format!("opening {}", path.display()))?,
        ));
        let arch = g
            .get("general.architecture")
            .ok()
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        ensure!(
            arch == "causal_hift",
            "hift: unsupported architecture '{arch}' (expected causal_hift)"
        );
        let meta_f =
            |k: &str, d: f32| -> f32 { g.get(k).ok().and_then(|v| v.as_f32()).unwrap_or(d) };
        let audio_limit = meta_f("causal_hift.audio_limit", 0.99);
        let lrelu_slope = meta_f("causal_hift.lrelu_slope", 0.1);
        let sine_amp = meta_f("causal_hift.nsf_alpha", 0.1);
        let noise_std = meta_f("causal_hift.nsf_sigma", 0.003);
        let f0_threshold = meta_f("causal_hift.nsf_voiced_threshold", 10.0);

        let f0 = F0Predictor::load(g)?;
        let l_linear_w = crate::audio::f32_vec(g, "m_source.l_linear.weight")?;
        let l_linear_b = crate::audio::f32_vec(g, "m_source.l_linear.bias")?;
        ensure!(
            l_linear_w.len() == N_HARM && l_linear_b.len() == 1,
            "hift: m_source.l_linear shape"
        );

        let conv_pre = Conv::load(
            g,
            "conv_pre.weight",
            "conv_pre.bias",
            512,
            80,
            5,
            1,
            1,
            0,
            0,
        )?;
        let mut ups = Vec::with_capacity(3);
        let mut source_downs = Vec::with_capacity(3);
        let up_kernels = [16usize, 11, 7];
        let up_ch = [(512usize, 256usize), (256, 128), (128, 64)];
        for i in 0..3 {
            let (cin, cout) = up_ch[i];
            let k = up_kernels[i];
            ups.push(Conv::load(
                g,
                &format!("ups.{i}.weight"),
                &format!("ups.{i}.bias"),
                cout,
                cin,
                k,
                1,
                1,
                k - 1,
                0,
            )?);
        }
        // source_downs: causal downsample convs (stride 15/3/1, kernels 30/6/1) from 18 STFT channels.
        let down_specs = [
            (256usize, 18usize, 30usize, 15usize, 14usize),
            (128, 18, 6, 3, 2),
            (64, 18, 1, 1, 0),
        ];
        for (i, (cout, cin, k, stride, pad)) in down_specs.into_iter().enumerate() {
            source_downs.push(Conv::load(
                g,
                &format!("source_downs.{i}.weight"),
                &format!("source_downs.{i}.bias"),
                cout,
                cin,
                k,
                1,
                stride,
                pad,
                0,
            )?);
        }
        let down_ch = [256usize, 128, 64];
        let src_kernels = [7usize, 7, 11];
        let mut source_resblocks = Vec::with_capacity(3);
        for (i, (&ch, &k)) in down_ch.iter().zip(&src_kernels).enumerate() {
            source_resblocks.push(ResBlock::load(
                g,
                &format!("source_resblocks.{i}"),
                ch,
                k,
                &[1, 3, 5],
                true,
            )?);
        }
        let res_kernels = [3usize, 7, 11];
        let stage_ch = [256usize, 128, 64];
        let mut resblocks = Vec::with_capacity(9);
        for (i, &ch) in stage_ch.iter().enumerate() {
            for (j, &k) in res_kernels.iter().enumerate() {
                resblocks.push(ResBlock::load(
                    g,
                    &format!("resblocks.{}", i * 3 + j),
                    ch,
                    k,
                    &[1, 3, 5],
                    true,
                )?);
            }
        }
        let conv_post = Conv::load(
            g,
            "conv_post.weight",
            "conv_post.bias",
            18,
            64,
            7,
            1,
            1,
            6,
            0,
        )?;
        Ok(HiFT {
            f0,
            f0_threshold,
            sine_amp,
            noise_std,
            l_linear_w,
            l_linear_b: l_linear_b[0],
            conv_pre,
            ups,
            source_downs,
            source_resblocks,
            resblocks,
            conv_post,
            audio_limit,
            lrelu_slope,
        })
    }

    pub(crate) fn new_stream(&self) -> VocoderStream {
        VocoderStream {
            mel: Vec::new(),
            mel_offset: 0,
            source: Vec::new(),
            source_offset: 0,
            source_end: 0,
            phase: [0f64; N_HARM],
            speech_offset: 0,
            finalized: false,
        }
    }

    /// Generate the source (harmonic + noise excitation) for `f0` frames starting at `frame_offset`.
    fn source_block(
        &self,
        f0: &[f32],
        frame_offset: usize,
        phase: &mut [f64; N_HARM],
        sine: &SineTable,
    ) -> Vec<f32> {
        let nf = f0.len();
        let ns = nf * HOP;
        let mut frames = vec![0f32; nf * N_HARM];
        let mut last_cycles = [0f64; N_HARM];
        let mut csum = [0f64; N_HARM];
        for t in 0..nf {
            let f = f0[t];
            for h in 0..N_HARM {
                let inc = ((f * (h + 1) as f32) / SAMPLE_RATE as f32) % 1.0;
                csum[h] += inc as f64;
                let cyc = csum[h] * HOP as f64 + phase[h];
                last_cycles[h] = cyc;
                frames[t * N_HARM + h] =
                    ((cyc.rem_euclid(1.0)) * (2.0 * std::f64::consts::PI)).sin() as f32;
            }
        }
        for h in 0..N_HARM {
            phase[h] = last_cycles[h].rem_euclid(1.0);
        }
        let mut out = vec![0f32; ns];
        for (s, slot) in out.iter_mut().enumerate() {
            let t = s / HOP;
            let voiced = if f0[t] > self.f0_threshold {
                1.0f32
            } else {
                0.0f32
            };
            let noise_amp = voiced * self.noise_std + (1.0 - voiced) * self.sine_amp / 3.0;
            let pos = frame_offset * HOP + s;
            let mut acc = self.l_linear_b;
            for h in 0..N_HARM {
                let exc =
                    frames[t * N_HARM + h] * self.sine_amp * voiced + noise_amp * sine.get(pos, h);
                acc += self.l_linear_w[h] * exc;
            }
            *slot = acc.tanh();
        }
        out
    }

    /// Synthesize the waveform of a bounded window: `features` (`[t_in][80]`) and `source`
    /// (`t_in * 480` samples). Final returns `t_in * 480` samples; non-final returns `(t_in - 5) * 480`.
    fn decode(&self, features: &[f32], t_in: usize, source: &[f32], finalize: bool) -> Vec<f32> {
        // --- STFT of the excitation source (n_fft=16, hop=4, reflect padding, periodic Hann). ---
        let ns = source.len();
        debug_assert_eq!(ns, t_in * HOP);
        let frames_tot = ns / ISTFT_HOP + 1;
        let win = hann_window();
        let (cos_t, sin_t) = dft_tables();
        let reflect = |i: isize| -> f32 {
            let mut j = i - (N_FFT as isize / 2);
            if j < 0 {
                j = -j;
            }
            let n = ns as isize;
            if j >= n {
                j = 2 * n - 2 - j;
            }
            source[j as usize]
        };
        let mut stft = vec![0f32; frames_tot * 18];
        stft.par_chunks_mut(18).enumerate().for_each(|(f, row)| {
            let base = (f * ISTFT_HOP) as isize;
            for b in 0..9 {
                let (mut re, mut im) = (0f32, 0f32);
                for n in 0..N_FFT {
                    let v = reflect(base + n as isize) * win[n];
                    re += v * cos_t[b * N_FFT + n];
                    im -= v * sin_t[b * N_FFT + n];
                }
                row[b] = re;
                row[9 + b] = im;
            }
        });
        let x_rows = if finalize { t_in } else { t_in - 4 };
        let stft_rows = if finalize {
            frames_tot
        } else {
            frames_tot - 480
        };
        debug_assert_eq!(stft_rows, 120 * x_rows + 1);
        let stft = &stft[..stft_rows * 18];

        // --- conv_pre ---
        let mut x = if finalize {
            let mut padded = features.to_vec();
            padded.extend(std::iter::repeat_n(0f32, 4 * 80));
            self.conv_pre.forward(&padded, t_in + 4)
        } else {
            self.conv_pre.forward(features, t_in)
        };
        let mut rows = x_rows;

        for i in 0..3 {
            let cin_ch = [512usize, 256, 128][i];
            let cout_ch = [256usize, 128, 64][i];
            leaky_relu_in_place(&mut x, self.lrelu_slope);
            // CausalConv1dUpsample: nearest x u, then k-1 zeros left, conv.
            let u = UP_RATES[i];
            let mut up = Vec::with_capacity(rows * u * cin_ch);
            for r in 0..rows {
                let row = &x[r * cin_ch..(r + 1) * cin_ch];
                for _ in 0..u {
                    up.extend_from_slice(row);
                }
            }
            let mut y = self.ups[i].forward(&up, rows * u);
            let mut y_rows = rows * u;
            if i == 2 {
                // ReflectionPad1d((1, 0)): prepend the second sample.
                let mut refl = Vec::with_capacity((y_rows + 1) * cout_ch);
                refl.extend_from_slice(&y[cout_ch..2 * cout_ch]);
                refl.extend_from_slice(&y);
                y = refl;
                y_rows += 1;
            }
            let si = self.source_downs[i].forward(stft, stft_rows);
            assert!(
                si.len() == y_rows * cout_ch,
                "hift: source_downs {i} produced {} rows, expected {y_rows}",
                si.len() / cout_ch
            );
            let si = self.source_resblocks[i].forward(&si, y_rows, cout_ch);
            assert!(
                si.len() == y.len(),
                "hift: branch merge mismatch at stage {i}"
            );
            for k in 0..y.len() {
                y[k] += si[k];
            }
            let mut xs = self.resblocks[i * 3].forward(&y, y_rows, cout_ch);
            let b1 = self.resblocks[i * 3 + 1].forward(&y, y_rows, cout_ch);
            let b2 = self.resblocks[i * 3 + 2].forward(&y, y_rows, cout_ch);
            for k in 0..xs.len() {
                xs[k] = (xs[k] + b1[k] + b2[k]) / 3.0;
            }
            x = xs;
            rows = y_rows;
        }
        leaky_relu_in_place(&mut x, 0.01);
        let y = self.conv_post.forward(&x, rows);
        assert!(y.len() == rows * 18, "hift: conv_post shape");

        // --- magnitude / phase -> inverse STFT ---
        let spec_frames = rows;
        let buf_len = N_FFT + (spec_frames - 1) * ISTFT_HOP;
        let mut buf = vec![0f32; buf_len];
        let mut env = vec![0f32; buf_len];
        let win2: Vec<f32> = win.iter().map(|v| v * v).collect();
        for f in 0..spec_frames {
            let row = &y[f * 18..(f + 1) * 18];
            let mut mag = [0f32; 9];
            let mut ph = [0f32; 9];
            let mut re = [0f32; 9];
            let mut im = [0f32; 9];
            for b in 0..9 {
                mag[b] = row[b].exp().min(100.0);
                ph[b] = row[9 + b].sin();
                re[b] = mag[b] * ph[b].cos();
                im[b] = mag[b] * ph[b].sin();
            }
            // irfft (n=16): x[n] = (1/16) * (re0 + (-1)^n re8 + 2 sum_{b=1..7} (re_b cos - im_b sin))
            let base = f * ISTFT_HOP;
            for n in 0..N_FFT {
                let mut v = re[0] + if n % 2 == 0 { re[8] } else { -re[8] };
                for b in 1..8 {
                    v += 2.0 * (re[b] * cos_t[b * N_FFT + n] - im[b] * sin_t[b * N_FFT + n]);
                }
                v /= N_FFT as f32;
                buf[base + n] += v * win[n];
                env[base + n] += win2[n];
            }
        }
        let start = N_FFT / 2;
        let out_len = (spec_frames - 1) * ISTFT_HOP;
        let mut out = vec![0f32; out_len];
        for i in 0..out_len {
            let e = env[start + i].max(1e-8);
            out[i] = buf[start + i] / e;
        }
        if !finalize {
            out.truncate(out_len - HOP);
        }
        for v in out.iter_mut() {
            *v = (*v).clamp(-self.audio_limit, self.audio_limit);
        }
        out
    }

    /// `BoundedVocoder._process`: generate pending source/speech for the current mel cache.
    fn process(&self, st: &mut VocoderStream, finalize: bool, sine: &SineTable) -> Vec<f32> {
        let mel_offset = st.mel_offset;
        let source_offset = st.source_offset;
        let mut source_end = st.source_end;
        let mut emitted = st.speech_offset / HOP;
        let received = mel_offset + st.mel.len() / 80;
        let available_source = if finalize {
            received
        } else {
            received.saturating_sub(F0_RIGHT)
        };
        if available_source > source_end {
            let start = source_end.saturating_sub(F0_LEFT);
            let t_in = received - start;
            debug_assert!(start >= mel_offset);
            let features = &st.mel[(start - mel_offset) * 80..];
            let f0 = self.f0.forward(features, t_in, finalize);
            let skip = source_end - start;
            assert!(skip <= f0.len(), "hift: f0 slice {skip} > {}", f0.len());
            let new_f0 = &f0[skip..];
            let mut idx = 0;
            while idx < new_f0.len() {
                let end = (idx + BLOCK_FRAMES).min(new_f0.len());
                let part = &new_f0[idx..end];
                let src = self.source_block(part, source_end, &mut st.phase, sine);
                st.source.extend_from_slice(&src);
                source_end += part.len();
                idx = end;
            }
            st.source_end = source_end;
        }
        let available_speech = if finalize {
            source_end
        } else {
            source_end.saturating_sub(DECODER_RIGHT)
        };
        let mut speech = Vec::new();
        if available_speech > emitted {
            let start = emitted.saturating_sub(HISTORY);
            let t_in = source_end - start;
            debug_assert!(start >= mel_offset && start >= source_offset);
            let features = &st.mel[(start - mel_offset) * 80..(source_end - mel_offset) * 80];
            let src_start = (start - source_offset) * HOP;
            let source = &st.source[src_start..src_start + t_in * HOP];
            let out = self.decode(features, t_in, source, finalize);
            let skip = (emitted - start) * HOP;
            assert!(
                out.len() >= skip + (available_speech - emitted) * HOP,
                "hift: decode length {} < {}",
                out.len(),
                skip + (available_speech - emitted) * HOP
            );
            speech = out[skip..skip + (available_speech - emitted) * HOP].to_vec();
            emitted = available_speech;
            st.speech_offset = emitted * HOP;
        }
        let keep_mel = emitted
            .saturating_sub(HISTORY)
            .min(source_end.saturating_sub(F0_LEFT));
        let keep_source = emitted.saturating_sub(HISTORY);
        let drop_frames = keep_mel - mel_offset;
        if drop_frames > 0 {
            st.mel.drain(..drop_frames * 80);
            st.mel_offset = keep_mel;
        }
        let drop_samples = (keep_source - source_offset) * HOP;
        if drop_samples > 0 {
            st.source.drain(..drop_samples);
            st.source_offset = keep_source;
        }
        speech
    }

    /// `BoundedVocoder.stream`: consume fresh mel (`[frames][80]`) in 16-frame internal blocks.
    pub(crate) fn stream(
        &self,
        st: &mut VocoderStream,
        mel: &[f32],
        frames: usize,
        finalize: bool,
        sine: &SineTable,
    ) -> Vec<f32> {
        if st.finalized {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos < frames {
            let n = (frames - pos).min(BLOCK_FRAMES);
            st.mel.extend_from_slice(&mel[pos * 80..(pos + n) * 80]);
            let sp = self.process(st, false, sine);
            out.extend_from_slice(&sp);
            pos += n;
        }
        if finalize {
            let sp = self.process(st, true, sine);
            out.extend_from_slice(&sp);
            st.finalized = true;
        }
        out
    }
}

fn hann_window() -> Vec<f32> {
    (0..N_FFT)
        .map(|n| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * n as f32 / N_FFT as f32).cos())
        .collect()
}

/// DFT cos/sin tables: `cos_t[b * 16 + n] = cos(2 pi b n / 16)`, `sin_t[...] = sin(...)`.
fn dft_tables() -> (Vec<f32>, Vec<f32>) {
    let mut cos_t = vec![0f32; 9 * N_FFT];
    let mut sin_t = vec![0f32; 9 * N_FFT];
    for b in 0..9 {
        for n in 0..N_FFT {
            let a = 2.0 * std::f32::consts::PI * (b * n) as f32 / N_FFT as f32;
            cos_t[b * N_FFT + n] = a.cos();
            sin_t[b * N_FFT + n] = a.sin();
        }
    }
    (cos_t, sin_t)
}
