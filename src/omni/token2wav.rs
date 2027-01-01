//! MiniCPM-o 5.5 Token2Mel: the `upsample_encoder_v2` Conformer encoder (6 token-rate + 4 mel-rate layers,
//! relative-position attention) and the `flow_matching` DiT (16 adaLN blocks with causal conv, 5-step Euler
//! with classifier-free guidance) that turn generated audio tokens into 50 Hz 80-bin mel frames.
//!
//! The shipped `prompt_cache.gguf` holds the conformer/estimator caches of the reference voice prompt (5 DiT
//! steps). A synthesis window of `n` tokens produces `2*(n-3)` mel frames (28-token windows advance 25 tokens)
//! and the final window of `n` tokens produces `2*n` frames. Caches grow with every window and are trimmed
//! back to prompt + 100 frames the same way the reference session does.

use crate::backend::{Buf, GpuTensor};
use crate::gguf::Gguf;
use crate::omni::dense::linear_f32;
use crate::omni::gpu::GpuDev;
use crate::weights::sgemm_nt;
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use std::path::Path;
use std::rc::Rc;

const D_MODEL: usize = 512;
const N_HEAD: usize = 8;
const HEAD_DIM: usize = 64;
const N_MEL: usize = 80;
const CONFORMER_HISTORY: usize = 100;
const EST_CAP: usize = 460;

// ---------------------------------------------------------------------------------------------
// Small numeric helpers
// ---------------------------------------------------------------------------------------------

fn dense_f32(g: &'static Gguf, name: &str) -> Result<&'static [f32]> {
    let t = crate::audio::tensor(g, name)
        .with_context(|| format!("token2wav: missing tensor {name}"))?;
    ensure!(
        t.ty == crate::quant::GgmlType::F32,
        "token2wav: {name} is not F32"
    );
    t.as_f32()
        .with_context(|| format!("token2wav: {name} is not aligned F32"))
}

fn load_vec(g: &'static Gguf, name: &str, len: usize) -> Result<Vec<f32>> {
    let v = dense_f32(g, name)?.to_vec();
    ensure!(
        v.len() == len,
        "token2wav: {name} has {} values, expected {len}",
        v.len()
    );
    Ok(v)
}

/// Dense linear layer (`out[t] = W x[t] + b`) with the weight read straight from the mmapped F32 tensor.
struct Mat {
    w: &'static [f32],
    rows: usize,
    cols: usize,
    b: Vec<f32>,
}

impl Mat {
    fn load(g: &'static Gguf, name: &str, bias: Option<&str>) -> Result<Mat> {
        let t = crate::audio::tensor(g, name)
            .with_context(|| format!("token2wav: missing tensor {name}"))?;
        ensure!(
            t.ty == crate::quant::GgmlType::F32,
            "token2wav: {name} is not F32"
        );
        let w = t
            .as_f32()
            .with_context(|| format!("token2wav: {name} is not aligned F32"))?;
        let b = match bias {
            Some(bn) => {
                let v =
                    dense_f32(g, bn).with_context(|| format!("token2wav: missing bias {bn}"))?;
                ensure!(
                    v.len() == t.rows,
                    "token2wav: {bn} has {} values, expected {}",
                    v.len(),
                    t.rows
                );
                v.to_vec()
            }
            None => Vec::new(),
        };
        Ok(Mat {
            w,
            rows: t.rows,
            cols: t.cols,
            b,
        })
    }

    fn fwd(&self, x: &[f32]) -> Vec<f32> {
        let nt = x.len() / self.cols;
        linear_f32(self.w, self.rows, self.cols, x, nt, &self.b)
    }
}

/// `y[t] = row_t dot x` for one vector (fast path for single-token decode).
fn matvec(w: &[f32], rows: usize, cols: usize, x: &[f32], bias: &[f32]) -> Vec<f32> {
    linear_f32(w, rows, cols, x, 1, bias)
}

/// 1-D convolution over time-major activations `[t][cin]`. Weights are transposed to `[k][cout][cin]`
/// at load so each kernel tap is one fused GEMM (`sgemm_nt`) over the time axis.
#[derive(Clone)]
pub(crate) struct Conv {
    w: Vec<f32>,
    b: Vec<f32>,
    k: usize,
    cin: usize,
    cout: usize,
    dilation: usize,
    stride: usize,
    pad_left: usize,
    pad_right: usize,
}

impl Conv {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load(
        g: &'static Gguf,
        name_w: &str,
        name_b: &str,
        cout: usize,
        cin: usize,
        k: usize,
        dilation: usize,
        stride: usize,
        pad_left: usize,
        pad_right: usize,
    ) -> Result<Conv> {
        let src =
            dense_f32(g, name_w).with_context(|| format!("token2wav: missing tensor {name_w}"))?;
        ensure!(
            src.len() == cout * cin * k,
            "token2wav: {name_w} has {} values, expected {}",
            src.len(),
            cout * cin * k
        );
        let mut w = vec![0f32; src.len()];
        for o in 0..cout {
            for i in 0..cin {
                for kk in 0..k {
                    w[(o * k + kk) * cin + i] = src[(o * cin + i) * k + kk];
                }
            }
        }
        let b = if name_b.is_empty() {
            Vec::new()
        } else {
            load_vec(g, name_b, cout)?
        };
        Ok(Conv {
            w,
            b,
            k,
            cin,
            cout,
            dilation,
            stride,
            pad_left,
            pad_right,
        })
    }

    fn out_len(&self, t_in: usize) -> usize {
        let span = (self.k - 1) * self.dilation + 1;
        (t_in + self.pad_left + self.pad_right).saturating_sub(span) / self.stride + 1
    }

    pub(crate) fn forward(&self, x: &[f32], t_in: usize) -> Vec<f32> {
        let t_out = self.out_len(t_in);
        if t_out == 0 {
            return Vec::new();
        }
        let kdim = self.k * self.cin;
        let fill_row = |t: usize, row: &mut [f32]| {
            for kk in 0..self.k {
                let pos = (t * self.stride + kk * self.dilation) as isize - self.pad_left as isize;
                if pos >= 0 && (pos as usize) < t_in {
                    let p = pos as usize;
                    row[kk * self.cin..(kk + 1) * self.cin]
                        .copy_from_slice(&x[p * self.cin..(p + 1) * self.cin]);
                }
            }
        };
        let threads = rayon::current_num_threads().max(1);
        if t_out >= threads * 4 {
            // Long time axis (vocoder resblocks): split time across workers, each runs one sgemm.
            let chunk = t_out.div_ceil(threads);
            let mut out = vec![0f32; t_out * self.cout];
            out.par_chunks_mut(chunk * self.cout)
                .enumerate()
                .for_each(|(ci, ob)| {
                    let t0 = ci * chunk;
                    let m = ob.len() / self.cout;
                    let mut col = vec![0f32; m * kdim];
                    for (r, row) in col.chunks_exact_mut(kdim).enumerate() {
                        fill_row(t0 + r, row);
                    }
                    sgemm_nt(&col, &self.w, ob, m, self.cout, kdim, self.cout, 1.0);
                    if !self.b.is_empty() {
                        for row in ob.chunks_exact_mut(self.cout) {
                            for (v, &b) in row.iter_mut().zip(&self.b) {
                                *v += b;
                            }
                        }
                    }
                });
            out
        } else {
            // Short time axis (estimator convs, conv_pre): split output channels across workers.
            let mut col = vec![0f32; t_out * kdim];
            for (t, row) in col.chunks_exact_mut(kdim).enumerate() {
                fill_row(t, row);
            }
            linear_f32(&self.w, self.cout, kdim, &col, t_out, &self.b)
        }
    }
}

fn silu_in_place(x: &mut [f32]) {
    x.par_chunks_mut(4096).for_each(|c| {
        for v in c.iter_mut() {
            *v = *v / (1.0 + (-*v).exp());
        }
    });
}

fn silu(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| v / (1.0 + (-v).exp())).collect()
}

pub(crate) fn leaky_relu_in_place(x: &mut [f32], slope: f32) {
    for v in x.iter_mut() {
        if *v < 0.0 {
            *v *= slope;
        }
    }
}

fn gelu_tanh_in_place(x: &mut [f32]) {
    x.par_chunks_mut(4096).for_each(|c| {
        for v in c.iter_mut() {
            let t = *v;
            *v = 0.5 * t * (1.0 + (0.797_884_6 * (t + 0.044_715 * t * t * t)).tanh());
        }
    });
}

fn mish_in_place(x: &mut [f32]) {
    x.par_chunks_mut(4096).for_each(|c| {
        for v in c.iter_mut() {
            let t = *v;
            let sp = if t > 20.0 { t } else { (1.0 + t.exp()).ln() };
            *v = t * sp.tanh();
        }
    });
}

/// LayerNorm over rows of `n` fused with the DiT adaLN modulation `(1 + scale) * norm + shift`.
fn ln_modulated(h: &[f32], scale: &[f32], shift: &[f32], eps: f32) -> Vec<f32> {
    let n = scale.len();
    let mut out = vec![0f32; h.len()];
    out.par_chunks_mut(n)
        .zip(h.par_chunks(n))
        .for_each(|(dst, src)| {
            let mean = src.iter().sum::<f32>() / n as f32;
            let var = src.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n as f32;
            let inv = 1.0 / (var + eps).sqrt();
            for j in 0..n {
                dst[j] = (src[j] - mean) * inv * (1.0 + scale[j]) + shift[j];
            }
        });
    out
}

/// LayerNorm over rows of `n` elements, in place, with optional affine weight/bias slices.
fn ln_rows(x: &mut [f32], n: usize, w: &[f32], b: &[f32], eps: f32) {
    x.par_chunks_mut(n).for_each(|row| {
        let mean = row.iter().sum::<f32>() / n as f32;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n as f32;
        let inv = 1.0 / (var + eps).sqrt();
        if w.is_empty() {
            for v in row.iter_mut() {
                *v = (*v - mean) * inv;
            }
        } else {
            for i in 0..n {
                row[i] = (row[i] - mean) * inv * w[i] + b[i];
            }
        }
    });
}

fn l2_normalize(v: &mut [f32]) {
    let sq = v.iter().map(|x| x * x).sum::<f32>();
    let norm = sq.sqrt().max(1e-12);
    for x in v.iter_mut() {
        *x /= norm;
    }
}

// ---------------------------------------------------------------------------------------------
// Encoder
// ---------------------------------------------------------------------------------------------

/// Relative positional encoding table, evaluated directly from the relative index `r`
/// (`even = sin(-r w)`, `odd = cos(-r w)` with `w_j = exp(-ln(10000) * j / 256)`).
struct PosEnc {
    div: Vec<f32>,
}

impl PosEnc {
    fn new() -> PosEnc {
        let mut div = vec![0f32; D_MODEL / 2];
        for (j, d) in div.iter_mut().enumerate() {
            *d = (-(10_000f32.ln()) * (2 * j) as f32 / D_MODEL as f32).exp();
        }
        PosEnc { div }
    }

    /// `[2*size - 1][512]` rows for relative positions `-(size-1) ..= (size-1)`.
    fn pe(&self, size: usize) -> Vec<f32> {
        let rows = 2 * size - 1;
        let mut out = vec![0f32; rows * D_MODEL];
        for idx in 0..rows {
            let r = idx as f32 - (size as f32 - 1.0);
            let row = &mut out[idx * D_MODEL..(idx + 1) * D_MODEL];
            for j in 0..D_MODEL / 2 {
                let a = -r * self.div[j];
                row[2 * j] = a.sin();
                row[2 * j + 1] = a.cos();
            }
        }
        out
    }
}

struct ConformerLayer {
    q: Mat,
    k: Mat,
    v: Mat,
    out: Mat,
    pos: Mat,
    pos_bias_u: Vec<f32>,
    pos_bias_v: Vec<f32>,
    norm_mha_w: Vec<f32>,
    norm_mha_b: Vec<f32>,
    norm_ff_w: Vec<f32>,
    norm_ff_b: Vec<f32>,
    ff1: Mat,
    ff2: Mat,
    /// Cached keys/values over `[N_HEAD][t_cache][HEAD_DIM]`.
    k_cache: Vec<f32>,
    v_cache: Vec<f32>,
    t_cache: usize,
    /// `(size, linear_pos(pos_emb(size)))` reused while the attention length is unchanged.
    pos_proj: Option<(usize, Vec<f32>)>,
}

impl ConformerLayer {
    fn load(g: &'static Gguf, prefix: &str) -> Result<ConformerLayer> {
        let p = |s: &str| format!("{prefix}.{s}");
        let q = Mat::load(
            g,
            &p("self_attn.linear_q.weight"),
            Some(&p("self_attn.linear_q.bias")),
        )?;
        let k = Mat::load(
            g,
            &p("self_attn.linear_k.weight"),
            Some(&p("self_attn.linear_k.bias")),
        )?;
        let v = Mat::load(
            g,
            &p("self_attn.linear_v.weight"),
            Some(&p("self_attn.linear_v.bias")),
        )?;
        let out = Mat::load(
            g,
            &p("self_attn.linear_out.weight"),
            Some(&p("self_attn.linear_out.bias")),
        )?;
        let pos_m = Mat::load(g, &p("self_attn.linear_pos.weight"), None)?;
        let pos_bias_u = load_vec(g, &p("self_attn.pos_bias_u"), N_HEAD * HEAD_DIM)?;
        let pos_bias_v = load_vec(g, &p("self_attn.pos_bias_v"), N_HEAD * HEAD_DIM)?;
        let norm_mha_w = load_vec(g, &p("norm_mha.weight"), D_MODEL)?;
        let norm_mha_b = load_vec(g, &p("norm_mha.bias"), D_MODEL)?;
        let norm_ff_w = load_vec(g, &p("norm_ff.weight"), D_MODEL)?;
        let norm_ff_b = load_vec(g, &p("norm_ff.bias"), D_MODEL)?;
        let ff1 = Mat::load(
            g,
            &p("feed_forward.w_1.weight"),
            Some(&p("feed_forward.w_1.bias")),
        )?;
        let ff2 = Mat::load(
            g,
            &p("feed_forward.w_2.weight"),
            Some(&p("feed_forward.w_2.bias")),
        )?;
        Ok(ConformerLayer {
            q,
            k,
            v,
            out,
            pos: pos_m,
            pos_bias_u,
            pos_bias_v,
            norm_mha_w,
            norm_mha_b,
            norm_ff_w,
            norm_ff_b,
            ff1,
            ff2,
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            t_cache: 0,
            pos_proj: None,
        })
    }

    /// Replace the initial cache from the packed prompt cache (`[N_HEAD][t][128]` with k then v).
    fn set_cache(&mut self, k: Vec<f32>, v: Vec<f32>, t: usize) {
        self.k_cache = k;
        self.v_cache = v;
        self.t_cache = t;
    }

    fn trim(&mut self, head: usize, tail: usize) {
        let t_old = self.t_cache;
        let t_new = head + tail;
        if t_new >= t_old {
            return;
        }
        let merge = |cache: &mut Vec<f32>| {
            let mut out = vec![0f32; N_HEAD * t_new * HEAD_DIM];
            for h in 0..N_HEAD {
                let dst = &mut out[h * t_new * HEAD_DIM..(h + 1) * t_new * HEAD_DIM];
                let src = &cache[h * t_old * HEAD_DIM..(h + 1) * t_old * HEAD_DIM];
                dst[..head * HEAD_DIM].copy_from_slice(&src[..head * HEAD_DIM]);
                let tail_src = &src[(t_old - tail) * HEAD_DIM..];
                dst[head * HEAD_DIM..].copy_from_slice(tail_src);
            }
            *cache = out;
        };
        merge(&mut self.k_cache);
        merge(&mut self.v_cache);
        self.t_cache = t_new;
    }

    /// One chunk forward for `t` new frames; returns the layer output `[t][512]`.
    fn forward(&mut self, x: &[f32], t: usize, pos: &PosEnc) -> Vec<f32> {
        let total = self.t_cache + t;
        let mut h = x.to_vec();
        ln_rows(&mut h, D_MODEL, &self.norm_mha_w, &self.norm_mha_b, 1e-12);
        let q = self.q.fwd(&h);
        let k_new = self.k.fwd(&h);
        let v_new = self.v.fwd(&h);

        // Append the new keys/values to the cache (layout [head][time][64]).
        {
            let mut nk = vec![0f32; N_HEAD * total * HEAD_DIM];
            let mut nv = vec![0f32; N_HEAD * total * HEAD_DIM];
            for head in 0..N_HEAD {
                let old = self.t_cache * HEAD_DIM;
                let src_k = &self.k_cache[head * old..(head + 1) * old];
                let src_v = &self.v_cache[head * old..(head + 1) * old];
                let dst_k = &mut nk[head * total * HEAD_DIM..(head + 1) * total * HEAD_DIM];
                let dst_v = &mut nv[head * total * HEAD_DIM..(head + 1) * total * HEAD_DIM];
                dst_k[..old].copy_from_slice(src_k);
                dst_v[..old].copy_from_slice(src_v);
                for ti in 0..t {
                    for d in 0..HEAD_DIM {
                        dst_k[old + ti * HEAD_DIM + d] = k_new[ti * D_MODEL + head * HEAD_DIM + d];
                        dst_v[old + ti * HEAD_DIM + d] = v_new[ti * D_MODEL + head * HEAD_DIM + d];
                    }
                }
            }
            self.k_cache = nk;
            self.v_cache = nv;
            self.t_cache = total;
        }

        // Relative positional projection, cached while the total length stays the same.
        if self.pos_proj.as_ref().is_none_or(|(s, _)| *s != total) {
            let pe = pos.pe(total);
            let p = self.pos.fwd(&pe);
            self.pos_proj = Some((total, p));
        }
        let p = &self.pos_proj.as_ref().unwrap().1;
        let pe_rows = 2 * total - 1;

        // Attention: scores(i, j) = (q_u_i . k_j + (q_v_i . p[tq - i + j - 1])) / 8.
        let tq = t;
        let mut attn_out = vec![0f32; tq * D_MODEL];
        for head in 0..N_HEAD {
            let k_head = &self.k_cache[head * total * HEAD_DIM..(head + 1) * total * HEAD_DIM];
            let v_head = &self.v_cache[head * total * HEAD_DIM..(head + 1) * total * HEAD_DIM];
            let mut p_head = vec![0f32; pe_rows * HEAD_DIM];
            for r in 0..pe_rows {
                p_head[r * HEAD_DIM..(r + 1) * HEAD_DIM].copy_from_slice(
                    &p[r * D_MODEL + head * HEAD_DIM..r * D_MODEL + (head + 1) * HEAD_DIM],
                );
            }
            let bu = &self.pos_bias_u[head * HEAD_DIM..(head + 1) * HEAD_DIM];
            let bv = &self.pos_bias_v[head * HEAD_DIM..(head + 1) * HEAD_DIM];
            for i in 0..tq {
                let qh = &q[i * D_MODEL + head * HEAD_DIM..i * D_MODEL + (head + 1) * HEAD_DIM];
                let mut qu = [0f32; HEAD_DIM];
                let mut qv = [0f32; HEAD_DIM];
                for d in 0..HEAD_DIM {
                    qu[d] = qh[d] + bu[d];
                    qv[d] = qh[d] + bv[d];
                }
                let mut scores = vec![0f32; total];
                for j in 0..total {
                    let mut ac = 0f32;
                    let kj = &k_head[j * HEAD_DIM..(j + 1) * HEAD_DIM];
                    for d in 0..HEAD_DIM {
                        ac += qu[d] * kj[d];
                    }
                    let pidx = tq - i + j - 1;
                    let pj = &p_head[pidx * HEAD_DIM..(pidx + 1) * HEAD_DIM];
                    let mut bd = 0f32;
                    for d in 0..HEAD_DIM {
                        bd += qv[d] * pj[d];
                    }
                    scores[j] = (ac + bd) * 0.125;
                }
                let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0f32;
                for s in scores.iter_mut() {
                    *s = (*s - mx).exp();
                    sum += *s;
                }
                for d in 0..HEAD_DIM {
                    let mut acc = 0f32;
                    for j in 0..total {
                        acc += (scores[j] / sum) * v_head[j * HEAD_DIM + d];
                    }
                    attn_out[i * D_MODEL + head * HEAD_DIM + d] = acc;
                }
            }
        }
        let proj = self.out.fwd(&attn_out);
        for i in 0..x.len() {
            h[i] = x[i] + proj[i];
        }
        // Feed-forward network with swish.
        let mut hn = h.clone();
        ln_rows(&mut hn, D_MODEL, &self.norm_ff_w, &self.norm_ff_b, 1e-12);
        let mut f1 = self.ff1.fwd(&hn);
        silu_in_place(&mut f1);
        let f2 = self.ff2.fwd(&f1);
        for i in 0..h.len() {
            h[i] += f2[i];
        }
        h
    }
}

struct FlowEncoder {
    embed_lin: Mat,
    embed_ln_w: Vec<f32>,
    embed_ln_b: Vec<f32>,
    pre1: Conv,
    pre2: Conv,
    pre_cache: Vec<f32>, // [2][512]
    token_layers: Vec<ConformerLayer>,
    up_conv: Conv,
    up_cache: Vec<f32>, // [4][512]
    up_embed_lin: Mat,
    up_embed_ln_w: Vec<f32>,
    up_embed_ln_b: Vec<f32>,
    up_layers: Vec<ConformerLayer>,
    after_w: Vec<f32>,
    after_b: Vec<f32>,
    enc_proj: Mat,
    pos: PosEnc,
}

fn embed_block(lin: &Mat, ln_w: &[f32], ln_b: &[f32], x: &[f32]) -> Vec<f32> {
    let mut h = lin.fwd(x);
    ln_rows(&mut h, D_MODEL, ln_w, ln_b, 1e-5);
    let scale = (D_MODEL as f32).sqrt();
    for v in h.iter_mut() {
        *v *= scale;
    }
    h
}

impl FlowEncoder {
    fn load(g: &'static Gguf, extra: &'static Gguf) -> Result<FlowEncoder> {
        let embed_lin = Mat::load(g, "embed.out.0.weight", Some("embed.out.0.bias"))?;
        let embed_ln_w = load_vec(g, "embed.out.1.weight", D_MODEL)?;
        let embed_ln_b = load_vec(g, "embed.out.1.bias", D_MODEL)?;
        let pre1 = Conv::load(
            g,
            "pre_lookahead_layer.conv1.weight",
            "pre_lookahead_layer.conv1.bias",
            D_MODEL,
            D_MODEL,
            4,
            1,
            1,
            0,
            0,
        )?;
        let pre2 = Conv::load(
            g,
            "pre_lookahead_layer.conv2.weight",
            "pre_lookahead_layer.conv2.bias",
            D_MODEL,
            D_MODEL,
            3,
            1,
            1,
            0,
            0,
        )?;
        let mut token_layers = Vec::with_capacity(6);
        for i in 0..6 {
            token_layers.push(ConformerLayer::load(g, &format!("encoders.{i}"))?);
        }
        let up_conv = Conv::load(
            g,
            "up_layer.conv.weight",
            "up_layer.conv.bias",
            D_MODEL,
            D_MODEL,
            5,
            1,
            1,
            0,
            0,
        )?;
        let up_embed_lin = Mat::load(g, "up_embed.out.0.weight", Some("up_embed.out.0.bias"))?;
        let up_embed_ln_w = load_vec(g, "up_embed.out.1.weight", D_MODEL)?;
        let up_embed_ln_b = load_vec(g, "up_embed.out.1.bias", D_MODEL)?;
        let mut up_layers = Vec::with_capacity(4);
        for i in 0..4 {
            up_layers.push(ConformerLayer::load(g, &format!("up_encoders.{i}"))?);
        }
        let after_w = load_vec(g, "after_norm.weight", D_MODEL)?;
        let after_b = load_vec(g, "after_norm.bias", D_MODEL)?;
        let enc_proj = Mat::load(extra, "encoder_proj.weight", Some("encoder_proj.bias"))?;
        ensure!(
            enc_proj.cols == D_MODEL && enc_proj.rows == N_MEL,
            "token2wav: encoder_proj shape {}x{}",
            enc_proj.rows,
            enc_proj.cols
        );
        Ok(FlowEncoder {
            embed_lin,
            embed_ln_w,
            embed_ln_b,
            pre1,
            pre2,
            pre_cache: vec![0f32; 2 * D_MODEL],
            token_layers,
            up_conv,
            up_cache: vec![0f32; 4 * D_MODEL],
            up_embed_lin,
            up_embed_ln_w,
            up_embed_ln_b,
            up_layers,
            after_w,
            after_b,
            enc_proj,
            pos: PosEnc::new(),
        })
    }

    fn mel_cache_len(&self) -> usize {
        self.up_layers[0].t_cache
    }

    /// Encode `xs` (`[t_in][512]` token embeddings, lookahead zeros already appended for a final window).
    /// Returns `h` (`[2*(t_in-3)][512]`).
    fn forward_chunk(&mut self, xs: &[f32], t_in: usize, last_chunk: bool) -> Result<Vec<f32>> {
        let mut emb_rows = t_in;
        let mut emb = embed_block(&self.embed_lin, &self.embed_ln_w, &self.embed_ln_b, xs);
        if last_chunk {
            emb.extend(std::iter::repeat_n(0f32, 3 * D_MODEL));
            emb_rows += 3;
        }
        // Pre-lookahead: conv1 (k=4) -> leaky_relu -> cache[-2:] -> conv2 (k=3) over [cache; out1] -> + residual.
        let mut out1 = self.pre1.forward(&emb, emb_rows);
        ensure!(
            out1.len() / D_MODEL == emb_rows - 3,
            "token2wav: pre_lookahead conv1 shape"
        );
        leaky_relu_in_place(&mut out1, 0.01);
        let n1 = emb_rows - 3;
        let new_cache = out1[(n1 - 2) * D_MODEL..].to_vec();
        let mut seq = Vec::with_capacity((2 + n1) * D_MODEL);
        seq.extend_from_slice(&self.pre_cache);
        seq.extend_from_slice(&out1);
        let mut h = self.pre2.forward(&seq, 2 + n1);
        let t_tok = n1;
        ensure!(
            h.len() / D_MODEL == t_tok,
            "token2wav: pre_lookahead conv2 shape"
        );
        for i in 0..t_tok * D_MODEL {
            h[i] += emb[i];
        }
        self.pre_cache = new_cache;

        // Token-rate conformer layers.
        for layer in &mut self.token_layers {
            h = layer.forward(&h, t_tok, &self.pos);
        }

        // Upsample x2 (nearest): each frame repeated twice, preceded by the 4-frame conv cache.
        let mut upseq = Vec::with_capacity((4 + 2 * t_tok) * D_MODEL);
        upseq.extend_from_slice(&self.up_cache);
        for i in 0..t_tok {
            let row = &h[i * D_MODEL..(i + 1) * D_MODEL];
            upseq.extend_from_slice(row);
            upseq.extend_from_slice(row);
        }
        let n_up = 4 + 2 * t_tok;
        self.up_cache = upseq[(n_up - 4) * D_MODEL..].to_vec();
        let mut hu = self.up_conv.forward(&upseq, n_up);
        let t_mel = 2 * t_tok;
        ensure!(hu.len() / D_MODEL == t_mel, "token2wav: up_layer shape");
        hu = embed_block(
            &self.up_embed_lin,
            &self.up_embed_ln_w,
            &self.up_embed_ln_b,
            &hu,
        );
        for layer in &mut self.up_layers {
            hu = layer.forward(&hu, t_mel, &self.pos);
        }
        ln_rows(&mut hu, D_MODEL, &self.after_w, &self.after_b, 1e-5);
        Ok(hu)
    }

    fn trim(&mut self, prompt_frames: usize) {
        let limit = prompt_frames + CONFORMER_HISTORY;
        if self.mel_cache_len() <= limit {
            return;
        }
        let head_tok = prompt_frames / 2;
        let tail_tok = CONFORMER_HISTORY / 2;
        for layer in &mut self.token_layers {
            layer.trim(head_tok, tail_tok);
        }
        for layer in &mut self.up_layers {
            layer.trim(prompt_frames, CONFORMER_HISTORY);
        }
    }
}

#[derive(Clone)]
struct EstBlockCache {
    /// `[batch=2][head=8][EST_CAP][64]`
    k: Vec<f32>,
    v: Vec<f32>,
    t: usize,
    /// `[batch=2][time=2][512]`
    cnn1: Vec<f32>,
    cnn2: Vec<f32>,
}

#[derive(Clone)]
struct EstStep {
    blocks: Vec<EstBlockCache>,
}

impl EstBlockCache {
    fn new() -> EstBlockCache {
        EstBlockCache {
            k: vec![0f32; 2 * N_HEAD * EST_CAP * HEAD_DIM],
            v: vec![0f32; 2 * N_HEAD * EST_CAP * HEAD_DIM],
            t: 0,
            cnn1: vec![0f32; 2 * 2 * 512],
            cnn2: vec![0f32; 2 * 2 * 512],
        }
    }
}

fn kv_idx(batch: usize, head: usize, t: usize, d: usize) -> usize {
    ((batch * N_HEAD + head) * EST_CAP + t) * HEAD_DIM + d
}

// ---------------------------------------------------------------------------------------------
// DiT estimator
// ---------------------------------------------------------------------------------------------

struct DiTAttn {
    q: Mat,
    k: Mat,
    v: Mat,
    proj: Mat,
    qn_w: Vec<f32>,
    qn_b: Vec<f32>,
    kn_w: Vec<f32>,
    kn_b: Vec<f32>,
}

struct DiTConvBlock {
    conv1: Conv,
    conv2: Conv,
    ln_w: Vec<f32>,
    ln_b: Vec<f32>,
}

struct DiTBlock {
    attn: DiTAttn,
    fc1: Mat,
    fc2: Mat,
    conv: DiTConvBlock,
    adaln: Mat,
}

struct DiT {
    t0: Mat,
    t2: Mat,
    in_proj: Mat,
    blocks: Vec<DiTBlock>,
    final_adaln: Mat,
    final_lin: Mat,
}

impl DiT {
    fn load(g: &'static Gguf) -> Result<DiT> {
        let t0 = Mat::load(
            g,
            "estimator.t_embedder.mlp.0.weight",
            Some("estimator.t_embedder.mlp.0.bias"),
        )?;
        let t2 = Mat::load(
            g,
            "estimator.t_embedder.mlp.2.weight",
            Some("estimator.t_embedder.mlp.2.bias"),
        )?;
        let in_proj = Mat::load(
            g,
            "estimator.in_proj.weight",
            Some("estimator.in_proj.bias"),
        )?;
        let mut blocks = Vec::with_capacity(16);
        for i in 0..16 {
            let p = |s: &str| format!("estimator.blocks.{i}.{s}");
            let attn = DiTAttn {
                q: Mat::load(g, &p("attn.to_q.weight"), Some(&p("attn.to_q.bias")))?,
                k: Mat::load(g, &p("attn.to_k.weight"), Some(&p("attn.to_k.bias")))?,
                v: Mat::load(g, &p("attn.to_v.weight"), Some(&p("attn.to_v.bias")))?,
                proj: Mat::load(g, &p("attn.proj.weight"), Some(&p("attn.proj.bias")))?,
                qn_w: load_vec(g, &p("attn.q_norm.weight"), HEAD_DIM)?,
                qn_b: load_vec(g, &p("attn.q_norm.bias"), HEAD_DIM)?,
                kn_w: load_vec(g, &p("attn.k_norm.weight"), HEAD_DIM)?,
                kn_b: load_vec(g, &p("attn.k_norm.bias"), HEAD_DIM)?,
            };
            let fc1 = Mat::load(g, &p("mlp.fc1.weight"), Some(&p("mlp.fc1.bias")))?;
            let fc2 = Mat::load(g, &p("mlp.fc2.weight"), Some(&p("mlp.fc2.bias")))?;
            let conv1 = Conv::load(
                g,
                &p("conv.block.1.weight"),
                &p("conv.block.1.bias"),
                512,
                512,
                3,
                1,
                1,
                0,
                0,
            )?;
            let conv2 = Conv::load(
                g,
                &p("conv.block.6.weight"),
                &p("conv.block.6.bias"),
                512,
                512,
                3,
                1,
                1,
                0,
                0,
            )?;
            let ln_w = load_vec(g, &p("conv.block.3.weight"), 512)?;
            let ln_b = load_vec(g, &p("conv.block.3.bias"), 512)?;
            let adaln = Mat::load(
                g,
                &p("adaLN_modulation.1.weight"),
                Some(&p("adaLN_modulation.1.bias")),
            )?;
            blocks.push(DiTBlock {
                attn,
                fc1,
                fc2,
                conv: DiTConvBlock {
                    conv1,
                    conv2,
                    ln_w,
                    ln_b,
                },
                adaln,
            });
        }
        let final_adaln = Mat::load(
            g,
            "estimator.final_layer.adaLN_modulation.1.weight",
            Some("estimator.final_layer.adaLN_modulation.1.bias"),
        )?;
        let final_lin = Mat::load(
            g,
            "estimator.final_layer.linear.weight",
            Some("estimator.final_layer.linear.bias"),
        )?;
        Ok(DiT {
            t0,
            t2,
            in_proj,
            blocks,
            final_adaln,
            final_lin,
        })
    }

    /// `c(t) = mlp(sinusoid(t * 1000))` (`[512]`).
    fn time_embed(&self, t: f32) -> Vec<f32> {
        let mut freq = [0f32; 256];
        for j in 0..128 {
            let w = (-(10_000f32.ln()) * j as f32 / 128.0).exp();
            let a = t * 1000.0 * w;
            freq[j] = a.cos();
            freq[128 + j] = a.sin();
        }
        let mut h = matvec(self.t0.w, 512, 256, &freq, &self.t0.b);
        silu_in_place(&mut h);
        matvec(self.t2.w, 512, 512, &h, &self.t2.b)
    }

    /// Run one CFG batch row (`batch` 0 = conditional, 1 = unconditional) for one Euler step.
    #[allow(clippy::too_many_arguments)]
    fn forward_batch(
        &self,
        x: &[f32],
        t: usize,
        mu: &[f32],
        spk: &[f32],
        t_emb: &[f32],
        step: usize,
        batch: usize,
        steps: &mut [EstStep],
    ) -> Vec<f32> {
        // Input packing: [x (80) | mu (80) | spk tiled (80) | cond zeros (80)].
        let mut inp = vec![0f32; t * 320];
        for i in 0..t {
            let row = &mut inp[i * 320..(i + 1) * 320];
            row[..80].copy_from_slice(&x[i * 80..(i + 1) * 80]);
            row[80..160].copy_from_slice(&mu[i * 80..(i + 1) * 80]);
            row[160..240].copy_from_slice(spk);
        }
        let mut h = self.in_proj.fwd(&inp);
        let c_silu = silu(t_emb);

        for (bi, block) in self.blocks.iter().enumerate() {
            let adaln = block.adaln.fwd(&c_silu);
            let shift_msa = &adaln[0..512];
            let scale_msa = &adaln[512..1024];
            let gate_msa = &adaln[1024..1536];
            let shift_mlp = &adaln[1536..2048];
            let scale_mlp = &adaln[2048..2560];
            let gate_mlp = &adaln[2560..3072];
            let shift_conv = &adaln[3072..3584];
            let scale_conv = &adaln[3584..4096];
            let gate_conv = &adaln[4096..4608];

            // --- attention ---
            let xn = ln_modulated(&h, scale_msa, shift_msa, 1e-6);
            let mut q = block.attn.q.fwd(&xn);
            let mut k_new = block.attn.k.fwd(&xn);
            let v_new = block.attn.v.fwd(&xn);
            // Head-wise LayerNorm on q and k (eps 1e-5, affine).
            let norm_heads = |buf: &mut [f32], w: &[f32], b: &[f32]| {
                for row in buf.chunks_exact_mut(512) {
                    for hd in 0..N_HEAD {
                        let e = &mut row[hd * HEAD_DIM..(hd + 1) * HEAD_DIM];
                        let mean = e.iter().sum::<f32>() / HEAD_DIM as f32;
                        let var = e.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>()
                            / HEAD_DIM as f32;
                        let inv = 1.0 / (var + 1e-5).sqrt();
                        for d in 0..HEAD_DIM {
                            e[d] = (e[d] - mean) * inv * w[d] + b[d];
                        }
                    }
                }
            };
            norm_heads(&mut q, &block.attn.qn_w, &block.attn.qn_b);
            norm_heads(&mut k_new, &block.attn.kn_w, &block.attn.kn_b);

            let cache = &mut steps[step].blocks[bi];
            let t_old = cache.t;
            let total = t_old + t;
            assert!(
                total <= EST_CAP,
                "token2wav: estimator cache overflow {total} > {EST_CAP}"
            );
            for head in 0..N_HEAD {
                for ti in 0..t {
                    for d in 0..HEAD_DIM {
                        cache.k[kv_idx(batch, head, t_old + ti, d)] =
                            k_new[ti * 512 + head * HEAD_DIM + d];
                        cache.v[kv_idx(batch, head, t_old + ti, d)] =
                            v_new[ti * 512 + head * HEAD_DIM + d];
                    }
                }
            }
            let mut attn_out = vec![0f32; t * 512];
            let k_cache = &cache.k;
            let v_cache = &cache.v;
            let heads: Vec<(usize, Vec<f32>)> = (0..N_HEAD)
                .into_par_iter()
                .map(|head| {
                    let base = ((batch * N_HEAD + head) * EST_CAP) * HEAD_DIM;
                    let k_head = &k_cache[base..base + total * HEAD_DIM];
                    let v_head = &v_cache[base..base + total * HEAD_DIM];
                    let mut qh = vec![0f32; t * HEAD_DIM];
                    for ti in 0..t {
                        qh[ti * HEAD_DIM..(ti + 1) * HEAD_DIM].copy_from_slice(
                            &q[ti * 512 + head * HEAD_DIM..ti * 512 + (head + 1) * HEAD_DIM],
                        );
                    }
                    let mut scores = vec![0f32; t * total];
                    sgemm_nt(&qh, k_head, &mut scores, t, total, HEAD_DIM, total, 0.125);
                    for ti in 0..t {
                        let row = &mut scores[ti * total..(ti + 1) * total];
                        let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                        let mut sum = 0f32;
                        for v in row.iter_mut() {
                            *v = (*v - mx).exp();
                            sum += *v;
                        }
                        for v in row.iter_mut() {
                            *v /= sum;
                        }
                    }
                    // out[ti][d] = sum_j scores[ti][j] * v_head[j][d].
                    let mut vt = vec![0f32; HEAD_DIM * total];
                    for j in 0..total {
                        for d in 0..HEAD_DIM {
                            vt[d * total + j] = v_head[j * HEAD_DIM + d];
                        }
                    }
                    let mut oh = vec![0f32; t * HEAD_DIM];
                    sgemm_nt(&scores, &vt, &mut oh, t, HEAD_DIM, total, HEAD_DIM, 1.0);
                    (head, oh)
                })
                .collect();
            for (head, oh) in heads {
                for ti in 0..t {
                    attn_out[ti * 512 + head * HEAD_DIM..ti * 512 + (head + 1) * HEAD_DIM]
                        .copy_from_slice(&oh[ti * HEAD_DIM..(ti + 1) * HEAD_DIM]);
                }
            }
            let attn_proj = block.attn.proj.fwd(&attn_out);
            for i in 0..h.len() {
                h[i] += gate_msa[i % 512] * attn_proj[i];
            }
            // Update the cache time once both CFG batches have consumed `t_old` (batch 1 last).
            if batch == 1 {
                cache.t = total;
            }

            // --- causal conv block ---
            let cn = ln_modulated(&h, scale_conv, shift_conv, 1e-6);
            let cnn1_off = (batch * 2) * 512;
            let mut seq1 = Vec::with_capacity((2 + t) * 512);
            seq1.extend_from_slice(&cache.cnn1[cnn1_off..cnn1_off + 2 * 512]);
            seq1.extend_from_slice(&cn);
            let n1 = 2 + t;
            let new_c1 = seq1[(n1 - 2) * 512..].to_vec();
            let mut xc = block.conv.conv1.forward(&seq1, n1);
            ln_rows(&mut xc, 512, &block.conv.ln_w, &block.conv.ln_b, 1e-5);
            mish_in_place(&mut xc);
            let cnn2_off = (batch * 2) * 512;
            let mut seq2 = Vec::with_capacity((2 + t) * 512);
            seq2.extend_from_slice(&cache.cnn2[cnn2_off..cnn2_off + 2 * 512]);
            seq2.extend_from_slice(&xc);
            let new_c2 = seq2[(n1 - 2) * 512..].to_vec();
            let xconv = block.conv.conv2.forward(&seq2, n1);
            cache.cnn1[cnn1_off..cnn1_off + 2 * 512].copy_from_slice(&new_c1);
            cache.cnn2[cnn2_off..cnn2_off + 2 * 512].copy_from_slice(&new_c2);
            for i in 0..h.len() {
                h[i] += gate_conv[i % 512] * xconv[i];
            }

            // --- MLP ---
            let mn = ln_modulated(&h, scale_mlp, shift_mlp, 1e-6);
            let mut m1 = block.fc1.fwd(&mn);
            gelu_tanh_in_place(&mut m1);
            let m2 = block.fc2.fwd(&m1);
            for i in 0..h.len() {
                h[i] += gate_mlp[i % 512] * m2[i];
            }
        }

        // Final layer.
        let adaln = self.final_adaln.fwd(&c_silu);
        let shift = &adaln[0..512];
        let scale = &adaln[512..1024];
        let h = ln_modulated(&h, scale, shift, 1e-6);
        self.final_lin.fwd(&h)
    }
}

// ---------------------------------------------------------------------------------------------
// Flow session (encoder + DiT + prompt cache)
// ---------------------------------------------------------------------------------------------

/// RMS-normalised Gaussian noise table shaped `[80][cols]` (channel-major, time fastest), the layout the
/// reference `rand_noise` buffer uses (`z = noise[:, :, offset:offset+t]`).
struct NoiseTable {
    data: Vec<f32>,
    cols: usize,
}

impl NoiseTable {
    /// Deterministic table of the reference size (80 x 50*600) from a small splitmix64 RNG.
    fn seeded(seed: u64) -> NoiseTable {
        let cols = 50 * 600;
        let mut data = vec![0f32; N_MEL * cols];
        let mut state = seed.max(1);
        let mut next_u = move || -> f64 {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut idx = 0;
        while idx < data.len() {
            let u1 = next_u().max(1e-12);
            let u2 = next_u();
            let r = (-2.0 * u1.ln()).sqrt();
            let th = 2.0 * std::f64::consts::PI * u2;
            data[idx] = (r * th.cos()) as f32;
            idx += 1;
            if idx < data.len() {
                data[idx] = (r * th.sin()) as f32;
                idx += 1;
            }
        }
        NoiseTable { data, cols }
    }

    fn window_val(&self, c: usize, offset: usize, t: usize) -> f32 {
        self.data[c * self.cols + offset + t]
    }
}

struct Flow {
    encoder: FlowEncoder,
    dit: DiT,
    spk_affine: Mat,
    input_embedding: &'static [f32],
    vocab: usize,
    spk_raw: Vec<f32>,
    caches: Vec<EstStep>,
    steps: usize,
    prompt_frames: usize,
    /// Pristine prompt caches captured at open, restored at each turn boundary instead of reopening
    /// the GGUFs from disk.
    init_caches: Vec<EstStep>,
    init_pre_cache: Vec<f32>,
    init_up_cache: Vec<f32>,
    init_token_caches: Vec<(Vec<f32>, Vec<f32>, usize)>,
    init_up_caches: Vec<(Vec<f32>, Vec<f32>, usize)>,
    /// CUDA DiT path (when enabled via [`Flow::enable_gpu`]); the CPU estimator caches are then unused.
    gpu: Option<GpuFlow>,
}

impl Flow {
    fn open(dir: &Path) -> Result<Flow> {
        let g_enc: &'static Gguf = Box::leak(Box::new(
            Gguf::open(&dir.join("encoder.gguf")).context("open encoder.gguf")?,
        ));
        let g_flow: &'static Gguf = Box::leak(Box::new(
            Gguf::open(&dir.join("flow_matching.gguf")).context("open flow_matching.gguf")?,
        ));
        let g_extra: &'static Gguf = Box::leak(Box::new(
            Gguf::open(&dir.join("flow_extra.gguf")).context("open flow_extra.gguf")?,
        ));
        let g_cache: &'static Gguf = Box::leak(Box::new(
            Gguf::open(&dir.join("prompt_cache.gguf")).context("open prompt_cache.gguf")?,
        ));

        let spk_raw = dense_f32(g_cache, "prompt_cache.spk_cb")?.to_vec();
        ensure!(
            spk_raw.len() == 192,
            "token2wav: spk_cb has {} values, expected 192",
            spk_raw.len()
        );

        let emb = crate::audio::tensor(g_cache, "prompt_cache.conformer_cnn_cache")?;
        ensure!(
            emb.cols == 512 && emb.rows == 6,
            "token2wav: conformer_cnn_cache shape {}x{}",
            emb.rows,
            emb.cols
        );
        let cnn = dense_f32(g_cache, "prompt_cache.conformer_cnn_cache")?;
        // Layout in file: [time=6][channels=512].
        let pre_cache = cnn[..2 * 512].to_vec();
        let up_cache = cnn[2 * 512..6 * 512].to_vec();

        let att_t = crate::audio::tensor(g_cache, "prompt_cache.conformer_att_cache")?;
        // File layout: [depth=10][heads=8][T][128].
        ensure!(
            att_t.cols == 128 && att_t.rows % (10 * N_HEAD) == 0,
            "token2wav: conformer_att_cache shape cols={} rows={}",
            att_t.cols,
            att_t.rows
        );
        let t_packed = att_t.rows / (10 * N_HEAD);
        ensure!(
            t_packed.is_multiple_of(2),
            "token2wav: conformer_att_cache time {t_packed} is odd"
        );
        let att = dense_f32(g_cache, "prompt_cache.conformer_att_cache")?;
        let mut encoder = FlowEncoder::load(g_enc, g_extra)?;
        encoder.pre_cache = pre_cache;
        encoder.up_cache = up_cache;
        let load_att = |depth: usize, t_cache: usize| -> (Vec<f32>, Vec<f32>) {
            let mut k = vec![0f32; N_HEAD * t_cache * HEAD_DIM];
            let mut v = vec![0f32; N_HEAD * t_cache * HEAD_DIM];
            for h in 0..N_HEAD {
                for ti in 0..t_cache {
                    let src = &att[(((depth * N_HEAD + h) * t_packed) + ti) * 128
                        ..(((depth * N_HEAD + h) * t_packed) + ti) * 128 + 128];
                    let dk =
                        &mut k[(h * t_cache + ti) * HEAD_DIM..(h * t_cache + ti + 1) * HEAD_DIM];
                    let dv =
                        &mut v[(h * t_cache + ti) * HEAD_DIM..(h * t_cache + ti + 1) * HEAD_DIM];
                    dk.copy_from_slice(&src[..HEAD_DIM]);
                    dv.copy_from_slice(&src[HEAD_DIM..]);
                }
            }
            (k, v)
        };
        for (i, layer) in encoder.token_layers.iter_mut().enumerate() {
            let (k, v) = load_att(i, t_packed / 2);
            layer.set_cache(k, v, t_packed / 2);
        }
        for (i, layer) in encoder.up_layers.iter_mut().enumerate() {
            let (k, v) = load_att(6 + i, t_packed);
            layer.set_cache(k, v, t_packed);
        }

        // Estimator prompt cache.
        let est_cnn = crate::audio::tensor(g_cache, "prompt_cache.estimator_cnn_cache")?;
        let est_cnn_data = dense_f32(g_cache, "prompt_cache.estimator_cnn_cache")?;
        let est_att = crate::audio::tensor(g_cache, "prompt_cache.estimator_att_cache")?;
        let est_att_data = dense_f32(g_cache, "prompt_cache.estimator_att_cache")?;
        ensure!(
            est_att.cols == 128,
            "token2wav: estimator_att_cache cols {}",
            est_att.cols
        );
        let att_per_step = 16 * N_HEAD * t_packed;
        let steps = est_att.rows / (2 * att_per_step);
        ensure!(
            steps > 0 && est_att.rows == 2 * steps * att_per_step,
            "token2wav: estimator_att_cache shape"
        );
        ensure!(
            est_cnn.cols == 1024 && est_cnn.rows == 2 * steps * 16 * 2,
            "token2wav: estimator_cnn_cache shape {}x{}",
            est_cnn.rows,
            est_cnn.cols
        );
        let mut caches = Vec::with_capacity(steps);
        for s in 0..steps {
            let mut blocks = Vec::with_capacity(16);
            for d in 0..16 {
                let mut c = EstBlockCache::new();
                c.t = t_packed;
                for b in 0..2 {
                    for ti in 0..t_packed {
                        for h in 0..N_HEAD {
                            let off = (((b * steps * 16 + s * 16 + d) * N_HEAD + h) * t_packed
                                + ti)
                                * 128;
                            let src = &est_att_data[off..off + 128];
                            for dd in 0..HEAD_DIM {
                                c.k[kv_idx(b, h, ti, dd)] = src[dd];
                                c.v[kv_idx(b, h, ti, dd)] = src[HEAD_DIM + dd];
                            }
                        }
                    }
                    for ti in 0..2 {
                        let off = ((b * steps * 16 + s * 16 + d) * 2 + ti) * 1024;
                        let src = &est_cnn_data[off..off + 1024];
                        c.cnn1[(b * 2 + ti) * 512..(b * 2 + ti + 1) * 512]
                            .copy_from_slice(&src[..512]);
                        c.cnn2[(b * 2 + ti) * 512..(b * 2 + ti + 1) * 512]
                            .copy_from_slice(&src[512..]);
                    }
                }
                blocks.push(c);
            }
            caches.push(EstStep { blocks });
        }

        let dit = DiT::load(g_flow)?;
        let spk_affine = Mat::load(
            g_extra,
            "spk_embed_affine_layer.weight",
            Some("spk_embed_affine_layer.bias"),
        )?;
        let emb_t = crate::audio::tensor(g_extra, "input_embedding.weight")?;
        ensure!(
            emb_t.rows == 6561 && emb_t.cols == D_MODEL,
            "token2wav: input_embedding shape {}x{}",
            emb_t.rows,
            emb_t.cols
        );
        let input_embedding = dense_f32(g_extra, "input_embedding.weight")?;
        let init_pre_cache = encoder.pre_cache.clone();
        let init_up_cache = encoder.up_cache.clone();
        let cache_snapshot = |layers: &[ConformerLayer]| -> Vec<(Vec<f32>, Vec<f32>, usize)> {
            layers
                .iter()
                .map(|l| (l.k_cache.clone(), l.v_cache.clone(), l.t_cache))
                .collect()
        };
        let init_token_caches = cache_snapshot(&encoder.token_layers);
        let init_up_caches = cache_snapshot(&encoder.up_layers);
        let init_caches = caches.clone();

        Ok(Flow {
            encoder,
            dit,
            spk_affine,
            input_embedding,
            vocab: emb_t.rows,
            spk_raw,
            caches,
            steps,
            prompt_frames: t_packed,
            init_caches,
            init_pre_cache,
            init_up_cache,
            init_token_caches,
            init_up_caches,
            gpu: None,
        })
    }

    /// Move the DiT estimator onto the CUDA device (weights + prompt caches stay in VRAM); the conformer
    /// encoder and HiFT vocoder remain on the CPU.
    pub(crate) fn enable_gpu(&mut self, dev: Rc<GpuDev>) -> Result<()> {
        let gpu = GpuFlow::new(
            dev,
            &self.dit,
            &self.init_caches,
            self.prompt_frames,
            self.steps,
        )?;
        self.gpu = Some(gpu);
        Ok(())
    }

    pub(crate) fn gpu_active(&self) -> bool {
        self.gpu.is_some()
    }

    /// Restore the prompt caches to their state right after open (new turn / new synthesis).
    fn reset_caches(&mut self) -> Result<()> {
        if let Some(gpu) = &mut self.gpu {
            gpu.reset()?;
        } else {
            self.caches = self.init_caches.clone();
        }
        self.encoder.pre_cache = self.init_pre_cache.clone();
        self.encoder.up_cache = self.init_up_cache.clone();
        for (layer, (k, v, t)) in self
            .encoder
            .token_layers
            .iter_mut()
            .zip(&self.init_token_caches)
        {
            layer.k_cache = k.clone();
            layer.v_cache = v.clone();
            layer.t_cache = *t;
        }
        for (layer, (k, v, t)) in self.encoder.up_layers.iter_mut().zip(&self.init_up_caches) {
            layer.k_cache = k.clone();
            layer.v_cache = v.clone();
            layer.t_cache = *t;
        }
        Ok(())
    }

    /// Speaker embedding after `normalize` + `spk_embed_affine_layer` (`[80]`).
    fn project_spk(&self) -> Vec<f32> {
        let mut spk = self.spk_raw.clone();
        l2_normalize(&mut spk);
        matvec(
            self.spk_affine.w,
            self.spk_affine.rows,
            self.spk_affine.cols,
            &spk,
            &self.spk_affine.b,
        )
    }

    fn trim_estimator(&mut self) {
        let limit = self.prompt_frames + 100;
        for step in self.caches.iter_mut() {
            for c in step.blocks.iter_mut() {
                if c.t <= limit {
                    continue;
                }
                let t_old = c.t;
                let t_new = limit;
                let merge = |data: &mut Vec<f32>| {
                    let mut out = vec![0f32; 2 * N_HEAD * EST_CAP * HEAD_DIM];
                    for b in 0..2 {
                        for h in 0..N_HEAD {
                            let base_old = ((b * N_HEAD + h) * EST_CAP) * HEAD_DIM;
                            let base_new = base_old;
                            let head_len = self.prompt_frames * HEAD_DIM;
                            out[base_new..base_new + head_len]
                                .copy_from_slice(&data[base_old..base_old + head_len]);
                            let tail_src = &data
                                [base_old + (t_old - 100) * HEAD_DIM..base_old + t_old * HEAD_DIM];
                            out[base_new + head_len..base_new + t_new * HEAD_DIM]
                                .copy_from_slice(tail_src);
                        }
                    }
                    *data = out;
                };
                merge(&mut c.k);
                merge(&mut c.v);
                c.t = t_new;
            }
        }
    }

    /// One streaming window: returns `mel` (`[frames][80]`, `frames = 2*(tokens-3)` or `2*tokens` for final).
    fn inference_chunk(
        &mut self,
        tokens: &[u16],
        last_chunk: bool,
        noise: &NoiseTable,
    ) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "token2wav: empty window");
        let t_in = tokens.len();
        let mut xs = Vec::with_capacity((t_in + 3) * D_MODEL);
        for &tok in tokens {
            ensure!(
                (tok as usize) < self.vocab,
                "token2wav: token {tok} >= vocab {}",
                self.vocab
            );
            let tid = tok as usize;
            xs.extend_from_slice(&self.input_embedding[tid * D_MODEL..(tid + 1) * D_MODEL]);
        }
        let h = self.encoder.forward_chunk(&xs, t_in, last_chunk)?;
        let t_frames = h.len() / D_MODEL;
        let mu = self.encoder.enc_proj.fwd(&h);
        ensure!(
            mu.len() == t_frames * N_MEL,
            "token2wav: encoder_proj shape"
        );
        let spk = self.project_spk();
        if self.gpu.is_some() {
            let offset = self.gpu.as_ref().unwrap().t;
            let mut x = vec![0f32; t_frames * N_MEL];
            for ti in 0..t_frames {
                for c in 0..N_MEL {
                    x[ti * N_MEL + c] = noise.window_val(c, offset, ti);
                }
            }
            let n = self.steps;
            let mut t_span = vec![0f32; n + 1];
            for (i, v) in t_span.iter_mut().enumerate() {
                let lin = i as f32 / n as f32;
                *v = 1.0 - (lin * 0.5 * std::f32::consts::PI).cos();
            }
            let no_cfg = std::env::var_os("AI00_OMNI_NO_CFG").is_some();
            let Flow { gpu, dit, .. } = self;
            let g = gpu.as_mut().context("token2wav: gpu flow missing")?;
            return g.run(dit, &x, t_frames, &mu, &spk, &t_span, no_cfg);
        }
        let zero_mu = vec![0f32; mu.len()];
        let zero_spk = vec![0f32; N_MEL];

        // Noise window at the estimator cache offset.
        let offset = self.caches[0].blocks[0].t;
        let mut x = vec![0f32; t_frames * N_MEL];
        for ti in 0..t_frames {
            for c in 0..N_MEL {
                x[ti * N_MEL + c] = noise.window_val(c, offset, ti);
            }
        }

        // Cosine time schedule (1 - cos(linspace(0, 1, steps+1) * pi/2)).
        let n = self.steps;
        let mut t_span = vec![0f32; n + 1];
        for (i, v) in t_span.iter_mut().enumerate() {
            let lin = i as f32 / n as f32;
            *v = 1.0 - (lin * 0.5 * std::f32::consts::PI).cos();
        }
        let mut caches = std::mem::take(&mut self.caches);
        // `AI00_OMNI_NO_CFG=1` skips the unconditional CFG branch (halves the DiT cost; used by the
        // realtime demo on CPU-only speech paths).
        let no_cfg = std::env::var_os("AI00_OMNI_NO_CFG").is_some();
        for step in 0..n {
            let t_cur = t_span[step];
            let dt = t_span[step + 1] - t_cur;
            let t_emb = self.dit.time_embed(t_cur);
            let d0 = self
                .dit
                .forward_batch(&x, t_frames, &mu, &spk, &t_emb, step, 0, &mut caches);
            if no_cfg {
                for c in caches[step].blocks.iter_mut() {
                    c.t += t_frames;
                }
                for i in 0..x.len() {
                    x[i] += dt * d0[i];
                }
                continue;
            }
            let d1 = self.dit.forward_batch(
                &x,
                t_frames,
                &zero_mu,
                &zero_spk,
                &t_emb,
                step,
                1,
                &mut caches,
            );
            for i in 0..x.len() {
                let dphi = 1.7 * d0[i] - 0.7 * d1[i];
                x[i] += dt * dphi;
            }
        }
        self.caches = caches;
        Ok(x)
    }

    fn trim(&mut self) -> Result<()> {
        if let Some(gpu) = &mut self.gpu {
            gpu.trim(self.prompt_frames)?;
        } else {
            self.trim_estimator();
        }
        self.encoder.trim(self.prompt_frames);
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// GPU DiT estimator (CUDA): weights, prompt caches and per-step KV/conv caches live in VRAM.
// ---------------------------------------------------------------------------------------------

const DIT_BLOCKS: usize = 16;
const BLOCK_KV_ELEMS: usize = 2 * N_HEAD * EST_CAP * HEAD_DIM;
const BLOCK_CNN_ELEMS: usize = 2 * 2048; // cnn1 (2x2x512) then cnn2 (2x2x512)

struct GpuDitBlock {
    q: GpuTensor,
    k: GpuTensor,
    v: GpuTensor,
    proj: GpuTensor,
    q_b: Buf,
    k_b: Buf,
    v_b: Buf,
    proj_b: Buf,
    qn_w: Buf,
    qn_b: Buf,
    kn_w: Buf,
    kn_b: Buf,
    fc1: GpuTensor,
    fc1_b: Buf,
    fc2: GpuTensor,
    fc2_b: Buf,
    conv1: GpuTensor,
    conv1_b: Buf,
    conv2: GpuTensor,
    conv2_b: Buf,
    ln_w: Buf,
    ln_b: Buf,
    adaln: GpuTensor,
    adaln_b: Buf,
}

struct GpuFlowScratch {
    cap: usize,
    x: Buf,
    mu: Buf,
    spk: Buf,
    csilu: Buf,
    d0: Buf,
    d1: Buf,
    inp: Buf,
    h: Buf,
    xn: Buf,
    q: Buf,
    k: Buf,
    v: Buf,
    attn: Buf,
    proj: Buf,
    cn: Buf,
    xc: Buf,
    xconv: Buf,
    mn: Buf,
    m1: Buf,
    m2: Buf,
    col: Buf,
    adaln: Buf,
    final_adaln: Buf,
    final_h: Buf,
}

impl GpuFlowScratch {
    fn new(dev: &GpuDev, cap: usize) -> Result<GpuFlowScratch> {
        let cap = cap.max(8);
        let f = |n: usize| dev.alloc(n * 4);
        Ok(GpuFlowScratch {
            cap,
            x: f(cap * N_MEL)?,
            mu: f(cap * N_MEL)?,
            spk: f(N_MEL)?,
            csilu: f(D_MODEL)?,
            d0: f(cap * N_MEL)?,
            d1: f(cap * N_MEL)?,
            inp: f(cap * 320)?,
            h: f(cap * D_MODEL)?,
            xn: f(cap * D_MODEL)?,
            q: f(cap * D_MODEL)?,
            k: f(cap * D_MODEL)?,
            v: f(cap * D_MODEL)?,
            attn: f(cap * D_MODEL)?,
            proj: f(cap * D_MODEL)?,
            cn: f(cap * D_MODEL)?,
            xc: f(cap * D_MODEL)?,
            xconv: f(cap * D_MODEL)?,
            mn: f(cap * D_MODEL)?,
            m1: f(cap * 2048)?,
            m2: f(cap * D_MODEL)?,
            col: f(cap * 3 * D_MODEL)?,
            adaln: f(4608)?,
            final_adaln: f(1024)?,
            final_h: f(cap * D_MODEL)?,
        })
    }
}

struct GpuFlow {
    dev: Rc<GpuDev>,
    in_proj: GpuTensor,
    in_b: Buf,
    blocks: Vec<GpuDitBlock>,
    final_adaln: GpuTensor,
    final_adaln_b: Buf,
    final_lin: GpuTensor,
    final_lin_b: Buf,
    steps: usize,
    prompt_frames: usize,
    t: usize,
    kv_k: Vec<Buf>,
    kv_v: Vec<Buf>,
    cnn: Vec<Buf>,
    init_kv_k: Vec<Buf>,
    init_kv_v: Vec<Buf>,
    init_cnn: Vec<Buf>,
    scratch: GpuFlowScratch,
}

fn gpu_mat(dev: &GpuDev, m: &Mat) -> Result<(GpuTensor, Buf)> {
    ensure!(
        m.w.len() == m.rows * m.cols,
        "token2wav gpu: matrix shape {}x{} has {} values",
        m.rows,
        m.cols,
        m.w.len()
    );
    let w = dev.upload_f32(m.rows, m.cols, m.w)?;
    let b = if m.b.is_empty() {
        dev.upload_buf_f32(&vec![0f32; m.rows])?
    } else {
        ensure!(
            m.b.len() == m.rows,
            "token2wav gpu: bias len {} != rows {}",
            m.b.len(),
            m.rows
        );
        dev.upload_buf_f32(&m.b)?
    };
    Ok((w, b))
}

fn gpu_conv(dev: &GpuDev, c: &Conv) -> Result<(GpuTensor, Buf)> {
    let cols = c.k * c.cin;
    ensure!(
        c.w.len() == c.cout * cols,
        "token2wav gpu: conv shape {}x{} has {} values",
        c.cout,
        cols,
        c.w.len()
    );
    let w = dev.upload_f32(c.cout, cols, &c.w)?;
    let b = if c.b.is_empty() {
        dev.upload_buf_f32(&vec![0f32; c.cout])?
    } else {
        ensure!(
            c.b.len() == c.cout,
            "token2wav gpu: conv bias len {} != cout {}",
            c.b.len(),
            c.cout
        );
        dev.upload_buf_f32(&c.b)?
    };
    Ok((w, b))
}

#[allow(clippy::too_many_arguments)]
fn gemm_bias(
    be: &dyn crate::backend::Backend,
    w: &GpuTensor,
    t: usize,
    cols: usize,
    x: u64,
    x_stride: usize,
    y: u64,
    y_stride: usize,
    bias: u64,
) -> Result<()> {
    ensure!(
        w.cols == cols && w.rows == y_stride,
        "token2wav gpu: gemm_bias {}x{} vs cols {} stride {}",
        w.rows,
        w.cols,
        cols,
        y_stride
    );
    be.gemm_dense(w, t, x, x_stride, y, y_stride, 0)?;
    be.bias_add(y, bias, t, y_stride)
}

impl GpuFlow {
    fn new(
        dev: Rc<GpuDev>,
        dit: &DiT,
        init_caches: &[EstStep],
        prompt_frames: usize,
        steps: usize,
    ) -> Result<GpuFlow> {
        ensure!(
            dit.blocks.len() == DIT_BLOCKS,
            "token2wav gpu: {} DiT blocks, expected {DIT_BLOCKS}",
            dit.blocks.len()
        );
        ensure!(
            init_caches.len() == steps && steps > 0,
            "token2wav gpu: {} cache steps for {steps}",
            init_caches.len()
        );
        let (in_proj, in_b) = gpu_mat(&dev, &dit.in_proj)?;
        let mut blocks = Vec::with_capacity(DIT_BLOCKS);
        for b in &dit.blocks {
            let (q, q_b) = gpu_mat(&dev, &b.attn.q)?;
            let (k, k_b) = gpu_mat(&dev, &b.attn.k)?;
            let (v, v_b) = gpu_mat(&dev, &b.attn.v)?;
            let (proj, proj_b) = gpu_mat(&dev, &b.attn.proj)?;
            let (fc1, fc1_b) = gpu_mat(&dev, &b.fc1)?;
            let (fc2, fc2_b) = gpu_mat(&dev, &b.fc2)?;
            let (conv1, conv1_b) = gpu_conv(&dev, &b.conv.conv1)?;
            let (conv2, conv2_b) = gpu_conv(&dev, &b.conv.conv2)?;
            let (adaln, adaln_b) = gpu_mat(&dev, &b.adaln)?;
            blocks.push(GpuDitBlock {
                q,
                k,
                v,
                proj,
                q_b,
                k_b,
                v_b,
                proj_b,
                qn_w: dev.upload_buf_f32(&b.attn.qn_w)?,
                qn_b: dev.upload_buf_f32(&b.attn.qn_b)?,
                kn_w: dev.upload_buf_f32(&b.attn.kn_w)?,
                kn_b: dev.upload_buf_f32(&b.attn.kn_b)?,
                fc1,
                fc1_b,
                fc2,
                fc2_b,
                conv1,
                conv1_b,
                conv2,
                conv2_b,
                ln_w: dev.upload_buf_f32(&b.conv.ln_w)?,
                ln_b: dev.upload_buf_f32(&b.conv.ln_b)?,
                adaln,
                adaln_b,
            });
        }
        let (final_adaln, final_adaln_b) = gpu_mat(&dev, &dit.final_adaln)?;
        let (final_lin, final_lin_b) = gpu_mat(&dev, &dit.final_lin)?;
        let kv_bytes = DIT_BLOCKS * BLOCK_KV_ELEMS * 4;
        let cnn_bytes = DIT_BLOCKS * BLOCK_CNN_ELEMS * 4;
        let mut kv_k = Vec::with_capacity(steps);
        let mut kv_v = Vec::with_capacity(steps);
        let mut cnn = Vec::with_capacity(steps);
        let mut init_kv_k = Vec::with_capacity(steps);
        let mut init_kv_v = Vec::with_capacity(steps);
        let mut init_cnn = Vec::with_capacity(steps);
        for s in 0..steps {
            ensure!(
                init_caches[s].blocks.len() == DIT_BLOCKS,
                "token2wav gpu: step {s} has {} blocks",
                init_caches[s].blocks.len()
            );
            let mut kflat = Vec::with_capacity(DIT_BLOCKS * BLOCK_KV_ELEMS);
            let mut vflat = Vec::with_capacity(DIT_BLOCKS * BLOCK_KV_ELEMS);
            let mut cflat = Vec::with_capacity(DIT_BLOCKS * BLOCK_CNN_ELEMS);
            for blk in &init_caches[s].blocks {
                ensure!(
                    blk.k.len() == BLOCK_KV_ELEMS && blk.v.len() == BLOCK_KV_ELEMS,
                    "token2wav gpu: cache block shape {} / {}",
                    blk.k.len(),
                    blk.v.len()
                );
                ensure!(
                    blk.cnn1.len() == 2048 && blk.cnn2.len() == 2048,
                    "token2wav gpu: conv cache shape {} / {}",
                    blk.cnn1.len(),
                    blk.cnn2.len()
                );
                kflat.extend_from_slice(&blk.k);
                vflat.extend_from_slice(&blk.v);
                cflat.extend_from_slice(&blk.cnn1);
                cflat.extend_from_slice(&blk.cnn2);
            }
            let ik = dev.alloc(kv_bytes)?;
            dev.htod_f32(&kflat, &ik, 0)?;
            let iv = dev.alloc(kv_bytes)?;
            dev.htod_f32(&vflat, &iv, 0)?;
            let ic = dev.alloc(cnn_bytes)?;
            dev.htod_f32(&cflat, &ic, 0)?;
            let ck = dev.alloc(kv_bytes)?;
            dev.be.dtod(&ik, 0, &ck, 0, kv_bytes)?;
            let cv = dev.alloc(kv_bytes)?;
            dev.be.dtod(&iv, 0, &cv, 0, kv_bytes)?;
            let cc = dev.alloc(cnn_bytes)?;
            dev.be.dtod(&ic, 0, &cc, 0, cnn_bytes)?;
            init_kv_k.push(ik);
            init_kv_v.push(iv);
            init_cnn.push(ic);
            kv_k.push(ck);
            kv_v.push(cv);
            cnn.push(cc);
        }
        let scratch = GpuFlowScratch::new(&dev, 64)?;
        Ok(GpuFlow {
            dev,
            in_proj,
            in_b,
            blocks,
            final_adaln,
            final_adaln_b,
            final_lin,
            final_lin_b,
            steps,
            prompt_frames,
            t: prompt_frames,
            kv_k,
            kv_v,
            cnn,
            init_kv_k,
            init_kv_v,
            init_cnn,
            scratch,
        })
    }

    fn reset(&mut self) -> Result<()> {
        let kv_bytes = DIT_BLOCKS * BLOCK_KV_ELEMS * 4;
        let cnn_bytes = DIT_BLOCKS * BLOCK_CNN_ELEMS * 4;
        for s in 0..self.steps {
            self.dev
                .be
                .dtod(&self.init_kv_k[s], 0, &self.kv_k[s], 0, kv_bytes)?;
            self.dev
                .be
                .dtod(&self.init_kv_v[s], 0, &self.kv_v[s], 0, kv_bytes)?;
            self.dev
                .be
                .dtod(&self.init_cnn[s], 0, &self.cnn[s], 0, cnn_bytes)?;
        }
        self.t = self.prompt_frames;
        Ok(())
    }

    fn trim(&mut self, prompt_frames: usize) -> Result<()> {
        let limit = prompt_frames + 100;
        if self.t <= limit {
            return Ok(());
        }
        let t_old = self.t;
        for s in 0..self.steps {
            for bi in 0..DIT_BLOCKS {
                let off = (bi * BLOCK_KV_ELEMS * 4) as u64;
                self.dev.be.omni_est_trim(
                    self.kv_k[s].addr() + off,
                    2 * N_HEAD,
                    EST_CAP,
                    HEAD_DIM,
                    t_old,
                    limit,
                    prompt_frames,
                    100,
                )?;
                self.dev.be.omni_est_trim(
                    self.kv_v[s].addr() + off,
                    2 * N_HEAD,
                    EST_CAP,
                    HEAD_DIM,
                    t_old,
                    limit,
                    prompt_frames,
                    100,
                )?;
            }
        }
        self.t = limit;
        Ok(())
    }

    fn ensure_scratch(&mut self, frames: usize) -> Result<()> {
        if frames > self.scratch.cap {
            let cap = frames.next_power_of_two().max(64);
            self.scratch = GpuFlowScratch::new(&self.dev, cap)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_batch(
        &self,
        step: usize,
        t: usize,
        t_old: usize,
        batch: usize,
        cond: bool,
    ) -> Result<()> {
        let be: &dyn crate::backend::Backend = self.dev.be.as_ref();
        let s = &self.scratch;
        be.omni_dit_pack(s.inp.addr(), s.x.addr(), s.mu.addr(), s.spk.addr(), t, cond)?;
        gemm_bias(
            be,
            &self.in_proj,
            t,
            320,
            s.inp.addr(),
            320,
            s.h.addr(),
            D_MODEL,
            self.in_b.addr(),
        )?;
        for (bi, block) in self.blocks.iter().enumerate() {
            be.gemm_dense(
                &block.adaln,
                1,
                s.csilu.addr(),
                D_MODEL,
                s.adaln.addr(),
                4608,
                0,
            )?;
            be.bias_add(s.adaln.addr(), block.adaln_b.addr(), 1, 4608)?;
            let ad = s.adaln.addr();
            let p = |i: usize| ad + (i * 4) as u64;
            // attention
            be.omni_ln_mod(
                s.h.addr(),
                s.xn.addr(),
                t,
                D_MODEL,
                0,
                0,
                p(512),
                p(0),
                1e-6,
                0,
                0.0,
            )?;
            gemm_bias(
                be,
                &block.q,
                t,
                D_MODEL,
                s.xn.addr(),
                D_MODEL,
                s.q.addr(),
                D_MODEL,
                block.q_b.addr(),
            )?;
            gemm_bias(
                be,
                &block.k,
                t,
                D_MODEL,
                s.xn.addr(),
                D_MODEL,
                s.k.addr(),
                D_MODEL,
                block.k_b.addr(),
            )?;
            gemm_bias(
                be,
                &block.v,
                t,
                D_MODEL,
                s.xn.addr(),
                D_MODEL,
                s.v.addr(),
                D_MODEL,
                block.v_b.addr(),
            )?;
            let off = (bi * BLOCK_KV_ELEMS * 4) as u64;
            let kc = self.kv_k[step].addr() + off;
            let vc = self.kv_v[step].addr() + off;
            be.omni_dit_kv_norm(
                s.q.addr(),
                s.k.addr(),
                s.v.addr(),
                kc,
                vc,
                block.qn_w.addr(),
                block.qn_b.addr(),
                block.kn_w.addr(),
                block.kn_b.addr(),
                t,
                t_old,
                batch,
                N_HEAD,
                HEAD_DIM,
                EST_CAP,
            )?;
            be.omni_dit_attn(
                s.q.addr(),
                kc,
                vc,
                s.attn.addr(),
                t,
                t_old,
                batch,
                N_HEAD,
                HEAD_DIM,
                EST_CAP,
                0.125,
            )?;
            gemm_bias(
                be,
                &block.proj,
                t,
                D_MODEL,
                s.attn.addr(),
                D_MODEL,
                s.proj.addr(),
                D_MODEL,
                block.proj_b.addr(),
            )?;
            be.omni_gate_add(s.h.addr(), s.proj.addr(), p(1024), t * D_MODEL, D_MODEL)?;
            // causal conv block
            be.omni_ln_mod(
                s.h.addr(),
                s.cn.addr(),
                t,
                D_MODEL,
                0,
                0,
                p(3584),
                p(3072),
                1e-6,
                0,
                0.0,
            )?;
            let c1_el = bi * BLOCK_CNN_ELEMS + batch * 1024;
            let c1 = self.cnn[step].addr() + (c1_el * 4) as u64;
            be.c2w_conv_im2col(
                s.cn.addr(),
                c1,
                s.col.addr(),
                t,
                D_MODEL,
                3,
                1,
                2,
                3 * D_MODEL,
            )?;
            gemm_bias(
                be,
                &block.conv1,
                t,
                3 * D_MODEL,
                s.col.addr(),
                3 * D_MODEL,
                s.xc.addr(),
                D_MODEL,
                block.conv1_b.addr(),
            )?;
            be.omni_ln_mod(
                s.xc.addr(),
                s.xc.addr(),
                t,
                D_MODEL,
                block.ln_w.addr(),
                block.ln_b.addr(),
                0,
                0,
                1e-5,
                1,
                0.0,
            )?;
            be.dtod(
                &s.cn,
                (t - 2) * D_MODEL * 4,
                &self.cnn[step],
                c1_el * 4,
                2 * D_MODEL * 4,
            )?;
            let c2_el = bi * BLOCK_CNN_ELEMS + 2048 + batch * 1024;
            let c2 = self.cnn[step].addr() + (c2_el * 4) as u64;
            be.c2w_conv_im2col(
                s.xc.addr(),
                c2,
                s.col.addr(),
                t,
                D_MODEL,
                3,
                1,
                2,
                3 * D_MODEL,
            )?;
            gemm_bias(
                be,
                &block.conv2,
                t,
                3 * D_MODEL,
                s.col.addr(),
                3 * D_MODEL,
                s.xconv.addr(),
                D_MODEL,
                block.conv2_b.addr(),
            )?;
            be.dtod(
                &s.xc,
                (t - 2) * D_MODEL * 4,
                &self.cnn[step],
                c2_el * 4,
                2 * D_MODEL * 4,
            )?;
            be.omni_gate_add(s.h.addr(), s.xconv.addr(), p(4096), t * D_MODEL, D_MODEL)?;
            // MLP
            be.omni_ln_mod(
                s.h.addr(),
                s.mn.addr(),
                t,
                D_MODEL,
                0,
                0,
                p(2048),
                p(1536),
                1e-6,
                0,
                0.0,
            )?;
            gemm_bias(
                be,
                &block.fc1,
                t,
                D_MODEL,
                s.mn.addr(),
                D_MODEL,
                s.m1.addr(),
                2048,
                block.fc1_b.addr(),
            )?;
            be.omni_unary(s.m1.addr(), t * 2048, 0, 0.0)?;
            gemm_bias(
                be,
                &block.fc2,
                t,
                2048,
                s.m1.addr(),
                2048,
                s.m2.addr(),
                D_MODEL,
                block.fc2_b.addr(),
            )?;
            be.omni_gate_add(s.h.addr(), s.m2.addr(), p(2560), t * D_MODEL, D_MODEL)?;
        }
        be.gemm_dense(
            &self.final_adaln,
            1,
            s.csilu.addr(),
            D_MODEL,
            s.final_adaln.addr(),
            1024,
            0,
        )?;
        be.bias_add(s.final_adaln.addr(), self.final_adaln_b.addr(), 1, 1024)?;
        be.omni_ln_mod(
            s.h.addr(),
            s.final_h.addr(),
            t,
            D_MODEL,
            0,
            0,
            s.final_adaln.addr() + (512 * 4) as u64,
            s.final_adaln.addr(),
            1e-6,
            0,
            0.0,
        )?;
        let out = if batch == 0 { s.d0.addr() } else { s.d1.addr() };
        gemm_bias(
            be,
            &self.final_lin,
            t,
            D_MODEL,
            s.final_h.addr(),
            D_MODEL,
            out,
            N_MEL,
            self.final_lin_b.addr(),
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &mut self,
        dit: &DiT,
        x_init: &[f32],
        frames: usize,
        mu: &[f32],
        spk: &[f32],
        t_span: &[f32],
        no_cfg: bool,
    ) -> Result<Vec<f32>> {
        ensure!(frames >= 2, "token2wav gpu: window of {frames} frames");
        ensure!(
            x_init.len() == frames * N_MEL && mu.len() == frames * N_MEL && spk.len() == N_MEL,
            "token2wav gpu: input shapes {} / {} / {} for {frames} frames",
            x_init.len(),
            mu.len(),
            spk.len()
        );
        let t_old = self.t;
        ensure!(
            t_old + frames <= EST_CAP,
            "token2wav gpu: estimator cache overflow {} + {frames} > {EST_CAP}",
            t_old
        );
        self.ensure_scratch(frames)?;
        self.dev.htod_f32(x_init, &self.scratch.x, 0)?;
        self.dev.htod_f32(mu, &self.scratch.mu, 0)?;
        self.dev.htod_f32(spk, &self.scratch.spk, 0)?;
        for step in 0..self.steps {
            let t_cur = t_span[step];
            let dt = t_span[step + 1] - t_cur;
            let c_silu = silu(&dit.time_embed(t_cur));
            self.dev.htod_f32(&c_silu, &self.scratch.csilu, 0)?;
            self.forward_batch(step, frames, t_old, 0, true)?;
            if no_cfg {
                self.dev.be.omni_dit_update(
                    self.scratch.x.addr(),
                    self.scratch.d0.addr(),
                    0,
                    frames * N_MEL,
                    dt,
                    1.0,
                    0.0,
                    false,
                )?;
            } else {
                self.forward_batch(step, frames, t_old, 1, false)?;
                self.dev.be.omni_dit_update(
                    self.scratch.x.addr(),
                    self.scratch.d0.addr(),
                    self.scratch.d1.addr(),
                    frames * N_MEL,
                    dt,
                    1.7,
                    0.7,
                    true,
                )?;
            }
        }
        self.t = t_old + frames;
        let mut mel = vec![0f32; frames * N_MEL];
        self.dev.dtoh_f32(&self.scratch.x, 0, &mut mel)?;
        Ok(mel)
    }
}

// ---------------------------------------------------------------------------------------------
// Public token2wav session (Token2Mel + causal HiFT vocoder)
// ---------------------------------------------------------------------------------------------

use crate::omni::hift::{HiFT, SineTable, VocoderStream};

fn run_session(
    flow: &mut Flow,
    hift: &HiFT,
    tokens: &[u16],
    noise: &NoiseTable,
    sine: &SineTable,
) -> Result<Vec<f32>> {
    ensure!(!tokens.is_empty(), "token2wav: no speech tokens");
    let mut st = hift.new_stream();
    let mut out: Vec<f32> = Vec::new();
    let mut first = true;
    let mut offset = 0usize;
    while offset + 28 <= tokens.len() {
        let mel = flow.inference_chunk(&tokens[offset..offset + 28], false, noise)?;
        let frames = mel.len() / N_MEL;
        let speech = hift.stream(&mut st, &mel, frames, false, sine);
        if !speech.is_empty() && first {
            first = false;
            // Streaming delay prefix added by the reference to the first non-final chunk.
            out.extend(std::iter::repeat_n(0f32, 3840));
        }
        out.extend_from_slice(&speech);
        flow.trim()?;
        offset += 25;
    }
    let mel = flow.inference_chunk(&tokens[offset..], true, noise)?;
    let frames = mel.len() / N_MEL;
    let speech = hift.stream(&mut st, &mel, frames, true, sine);
    out.extend_from_slice(&speech);
    for v in out.iter_mut() {
        *v = v.clamp(-1.0, 1.0);
    }
    Ok(out)
}

/// Persistent streaming state for one duplex turn (prompt caches + vocoder state carried across units).
struct VocState {
    st: VocoderStream,
    first: bool,
}

/// MiniCPM-o 5.5 speech synthesizer: audio tokens -> 24 kHz mono f32 PCM.
pub struct Token2Wav {
    flow: Flow,
    hift: HiFT,
    noise: NoiseTable,
    sine: SineTable,
    dirty: bool,
    voc: Option<VocState>,
}

impl Token2Wav {
    pub fn open(dir: &Path) -> Result<Token2Wav> {
        Self::open_seeded(dir, 42)
    }

    pub fn open_seeded(dir: &Path, seed: u64) -> Result<Token2Wav> {
        let flow = Flow::open(dir)?;
        let hift = HiFT::open(&dir.join("causal_hift.gguf"))?;
        Ok(Token2Wav {
            flow,
            hift,
            noise: NoiseTable::seeded(seed ^ 0x5EED),
            sine: SineTable::deterministic(seed ^ 0x51A7),
            dirty: false,
            voc: None,
        })
    }

    /// Open with the DiT flow estimator on the CUDA device (conformer encoder and HiFT stay on CPU).
    pub fn open_gpu(dir: &Path, dev: Rc<GpuDev>) -> Result<Token2Wav> {
        Self::open_gpu_seeded(dir, 42, dev)
    }

    pub fn open_gpu_seeded(dir: &Path, seed: u64, dev: Rc<GpuDev>) -> Result<Token2Wav> {
        let mut flow = Flow::open(dir)?;
        flow.enable_gpu(dev)?;
        let hift = HiFT::open(&dir.join("causal_hift.gguf"))?;
        Ok(Token2Wav {
            flow,
            hift,
            noise: NoiseTable::seeded(seed ^ 0x5EED),
            sine: SineTable::deterministic(seed ^ 0x51A7),
            dirty: false,
            voc: None,
        })
    }

    pub fn gpu_active(&self) -> bool {
        self.flow.gpu_active()
    }

    fn reset_if_dirty(&mut self) -> Result<()> {
        if self.dirty {
            self.flow.reset_caches()?;
            self.dirty = false;
        }
        self.voc = None;
        Ok(())
    }

    /// Synthesize speech tokens into 24 kHz mono samples. The prompt caches are restored between calls.
    pub fn synthesize(&mut self, tokens: &[u16]) -> Result<Vec<f32>> {
        self.reset_if_dirty()?;
        self.dirty = true;
        run_session(&mut self.flow, &self.hift, tokens, &self.noise, &self.sine)
    }

    /// Start a streaming turn: restore the prompt caches and create a fresh vocoder stream.
    pub(crate) fn stream_reset(&mut self) -> Result<()> {
        self.flow.reset_caches()?;
        self.dirty = false;
        self.voc = Some(VocState {
            st: self.hift.new_stream(),
            first: true,
        });
        Ok(())
    }

    /// Feed one token chunk to the streaming session (`last=true` closes the turn and finalizes the
    /// vocoder). Non-final chunks may hold any `n >= 4` tokens (`2*(n-3)` mel frames); the caller
    /// advances its own token buffer. Returns the newly available 24 kHz PCM.
    pub(crate) fn stream_chunk(&mut self, tokens: &[u16], last: bool) -> Result<Vec<f32>> {
        if self.voc.is_none() {
            self.stream_reset()?;
        }
        let mut voc = self.voc.take().unwrap();
        let result = (|| -> Result<Vec<f32>> {
            let mut out = Vec::new();
            if last {
                if tokens.is_empty() {
                    let sp = self.hift.stream(&mut voc.st, &[], 0, true, &self.sine);
                    if !sp.is_empty() && voc.first {
                        voc.first = false;
                    }
                    out.extend_from_slice(&sp);
                } else {
                    let mel = self.flow.inference_chunk(tokens, true, &self.noise)?;
                    let frames = mel.len() / N_MEL;
                    let sp = self
                        .hift
                        .stream(&mut voc.st, &mel, frames, true, &self.sine);
                    if !sp.is_empty() && voc.first {
                        voc.first = false;
                    }
                    out.extend_from_slice(&sp);
                }
            } else {
                ensure!(
                    tokens.len() >= 4,
                    "token2wav: non-final stream chunk needs at least 4 tokens (got {})",
                    tokens.len()
                );
                let mel = self.flow.inference_chunk(tokens, false, &self.noise)?;
                let frames = mel.len() / N_MEL;
                let sp = self
                    .hift
                    .stream(&mut voc.st, &mel, frames, false, &self.sine);
                if !sp.is_empty() && voc.first {
                    voc.first = false;
                    // Streaming delay prefix added by the reference to the first non-empty non-final chunk.
                    out.extend(std::iter::repeat_n(0f32, 3840));
                }
                out.extend_from_slice(&sp);
                self.flow.trim()?;
            }
            for v in out.iter_mut() {
                *v = v.clamp(-1.0, 1.0);
            }
            Ok(out)
        })();
        if result.is_ok() {
            if last {
                self.voc = None;
                self.dirty = true;
            } else {
                self.voc = Some(voc);
            }
        } else {
            self.voc = Some(voc);
        }
        result
    }
}

/// Encode mono 16-bit PCM WAV bytes.
pub fn wav_mono16_bytes(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let data_len = (samples.len() * 2) as u32;
    let mut buf = Vec::with_capacity(44 + samples.len() * 2);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36 + data_len).to_le_bytes());
    buf.extend_from_slice(b"WAVEfmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    buf.extend_from_slice(&2u16.to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_len.to_le_bytes());
    for &s in samples {
        let v = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf
}

/// Write mono 16-bit PCM WAV.
pub fn write_wav_mono16(path: &Path, samples: &[f32], sample_rate: u32) -> Result<()> {
    std::fs::write(path, wav_mono16_bytes(samples, sample_rate))
        .with_context(|| format!("writing {}", path.display()))
}
