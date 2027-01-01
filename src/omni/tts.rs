//! MiniCPM-o 5.5 speech talker: the 20-layer Llama-768 backbone (`tts/MiniCPM-o-5_5-tts-F16.gguf`) that turns
//! the LLM reply (text embeddings + projected semantic hidden states) into 6562-way audio codec tokens
//! (0..=6560 speech, 6561 EOS), sampled with the reference non-streaming parameters (temperature 0.8,
//! repetition penalty 1.05 over 16 tokens, top-p 0.85 / top-k 25 keeping 3).

use crate::audio::{f32_vec, tensor};
use crate::backend::{Buf, GpuTensor};
use crate::gguf::Gguf;
use crate::omni::dense::Dense;
use crate::omni::gpu::GpuDev;
use crate::weights::Tensor;
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use std::path::Path;
use std::rc::Rc;

const N_EMBD: usize = 768;
const N_HEAD: usize = 12;
const HEAD_DIM: usize = 64;
const N_LAYER: usize = 20;
const VOCAB: usize = 6562;
/// Relative index of the audio EOS token inside the 6562-token codec vocabulary.
pub const AUDIO_EOS: u16 = 6561;
/// `tts_config.audio_bos_token_id` / `text_eos_token_id` into `emb_text`.
const AUDIO_BOS_ID: usize = 248_100;
const TEXT_EOS_ID: usize = 248_101;
const ROPE_BASE: f32 = 10_000.0;
const RMS_EPS: f32 = 1e-6;
const MAX_CTX: usize = 4096;
const N_FF: usize = 3072;

struct Layer {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    /// Concatenated `[q; k; v]` rows (`3 * N_EMBD` × `N_EMBD`).
    qkv: Dense,
    o: Dense,
    /// Concatenated `[gate; up]` rows (`2 * ffn` × `N_EMBD`).
    gate_up: Dense,
    down: Dense,
}

struct GpuTalkerLayer {
    attn_norm: Buf,
    ffn_norm: Buf,
    q: GpuTensor,
    k: GpuTensor,
    v: GpuTensor,
    o: GpuTensor,
    gate: GpuTensor,
    up: GpuTensor,
    down: GpuTensor,
}

struct GpuTalkerScratch {
    cap: usize,
    x: Buf,
    normed: Buf,
    q: Buf,
    k: Buf,
    v: Buf,
    attn: Buf,
    proj: Buf,
    gate: Buf,
    up: Buf,
    down: Buf,
    hidden: Buf,
    logits: Buf,
}

struct TalkerGpu {
    dev: Rc<GpuDev>,
    layers: Vec<GpuTalkerLayer>,
    output_norm: Buf,
    head: GpuTensor,
    k_cache: Vec<Buf>,
    v_cache: Vec<Buf>,
    scratch: GpuTalkerScratch,
}

impl GpuTalkerScratch {
    fn new(dev: &GpuDev, cap: usize) -> Result<GpuTalkerScratch> {
        let cap = cap.max(1);
        Ok(GpuTalkerScratch {
            cap,
            x: dev.alloc(cap * N_EMBD * 4)?,
            normed: dev.alloc(cap * N_EMBD * 4)?,
            q: dev.alloc(cap * N_EMBD * 4)?,
            k: dev.alloc(cap * N_EMBD * 4)?,
            v: dev.alloc(cap * N_EMBD * 4)?,
            attn: dev.alloc(cap * N_EMBD * 4)?,
            proj: dev.alloc(cap * N_EMBD * 4)?,
            gate: dev.alloc(cap * N_FF * 4)?,
            up: dev.alloc(cap * N_FF * 4)?,
            down: dev.alloc(cap * N_EMBD * 4)?,
            hidden: dev.alloc(N_EMBD * 4)?,
            logits: dev.alloc(VOCAB * 4)?,
        })
    }
}

impl TalkerGpu {
    fn new(dev: Rc<GpuDev>, g: &'static Gguf) -> Result<TalkerGpu> {
        let mut layers = Vec::with_capacity(N_LAYER);
        for i in 0..N_LAYER {
            let p = |s: &str| format!("blk.{i}.{s}");
            let up_t = |name: &str, rows: usize, cols: usize| -> Result<GpuTensor> {
                let t = tensor(g, &p(name)).with_context(|| format!("talker gpu: {}", p(name)))?;
                ensure!(
                    t.rows == rows && t.cols == cols,
                    "talker gpu: {} is {}x{}, expected {rows}x{cols}",
                    p(name),
                    t.rows,
                    t.cols
                );
                dev.upload_tensor(&t)
            };
            layers.push(GpuTalkerLayer {
                attn_norm: dev.upload_buf_f32(&f32_vec(g, &p("attn_norm.weight"))?)?,
                ffn_norm: dev.upload_buf_f32(&f32_vec(g, &p("ffn_norm.weight"))?)?,
                q: up_t("attn_q.weight", N_EMBD, N_EMBD)?,
                k: up_t("attn_k.weight", N_EMBD, N_EMBD)?,
                v: up_t("attn_v.weight", N_EMBD, N_EMBD)?,
                o: up_t("attn_output.weight", N_EMBD, N_EMBD)?,
                gate: up_t("ffn_gate.weight", N_FF, N_EMBD)?,
                up: up_t("ffn_up.weight", N_FF, N_EMBD)?,
                down: up_t("ffn_down.weight", N_EMBD, N_FF)?,
            });
        }
        let output_norm = dev.upload_buf_f32(&f32_vec(g, "output_norm.weight")?)?;
        let head_t = tensor(g, "head_code.0.weight").context("talker gpu: head_code.0.weight")?;
        ensure!(
            head_t.rows == VOCAB && head_t.cols == N_EMBD,
            "talker gpu: head_code shape {}x{}",
            head_t.rows,
            head_t.cols
        );
        let head = dev.upload_tensor(&head_t)?;
        let kv_bytes = MAX_CTX * N_EMBD * 4;
        let mut k_cache = Vec::with_capacity(N_LAYER);
        let mut v_cache = Vec::with_capacity(N_LAYER);
        for _ in 0..N_LAYER {
            k_cache.push(dev.alloc(kv_bytes)?);
            v_cache.push(dev.alloc(kv_bytes)?);
        }
        let scratch = GpuTalkerScratch::new(&dev, 1)?;
        Ok(TalkerGpu {
            dev,
            layers,
            output_norm,
            head,
            k_cache,
            v_cache,
            scratch,
        })
    }

    fn ensure_scratch(&mut self, rows: usize) -> Result<()> {
        if rows > self.scratch.cap {
            let cap = rows.next_power_of_two().max(8);
            self.scratch = GpuTalkerScratch::new(&self.dev, cap)?;
        }
        Ok(())
    }

    fn forward(&mut self, x_in: &[f32], rows: usize, start_pos: usize) -> Result<Vec<f32>> {
        ensure!(rows > 0, "talker gpu: empty forward");
        ensure!(
            x_in.len() == rows * N_EMBD,
            "talker gpu: input {} values for {rows} rows",
            x_in.len()
        );
        ensure!(
            start_pos + rows <= MAX_CTX,
            "talker gpu: position {} + {rows} exceeds cache {MAX_CTX}",
            start_pos
        );
        self.ensure_scratch(rows)?;
        let be = &self.dev.be;
        let s = &self.scratch;
        self.dev.htod_f32(x_in, &s.x, 0)?;
        let row_bytes = rows * N_EMBD * 4;
        for (l, layer) in self.layers.iter().enumerate() {
            be.rms_norm(
                s.x.addr(),
                N_EMBD,
                layer.attn_norm.addr(),
                s.normed.addr(),
                N_EMBD,
                N_EMBD,
                rows,
                RMS_EPS,
            )?;
            be.gemm_dense(
                &layer.q,
                rows,
                s.normed.addr(),
                N_EMBD,
                s.q.addr(),
                N_EMBD,
                0,
            )?;
            be.gemm_dense(
                &layer.k,
                rows,
                s.normed.addr(),
                N_EMBD,
                s.k.addr(),
                N_EMBD,
                0,
            )?;
            be.gemm_dense(
                &layer.v,
                rows,
                s.normed.addr(),
                N_EMBD,
                s.v.addr(),
                N_EMBD,
                0,
            )?;
            be.omni_rope_adj(
                s.q.addr(),
                rows,
                N_HEAD,
                HEAD_DIM,
                start_pos,
                HEAD_DIM,
                ROPE_BASE,
            )?;
            be.omni_rope_adj(
                s.k.addr(),
                rows,
                N_HEAD,
                HEAD_DIM,
                start_pos,
                HEAD_DIM,
                ROPE_BASE,
            )?;
            let off = start_pos * N_EMBD * 4;
            be.dtod(&s.k, 0, &self.k_cache[l], off, row_bytes)?;
            be.dtod(&s.v, 0, &self.v_cache[l], off, row_bytes)?;
            be.omni_talker_attn(
                s.q.addr(),
                self.k_cache[l].addr(),
                self.v_cache[l].addr(),
                s.attn.addr(),
                rows,
                start_pos,
                N_HEAD,
                HEAD_DIM,
                MAX_CTX,
                0.125,
            )?;
            be.gemm_dense(
                &layer.o,
                rows,
                s.attn.addr(),
                N_EMBD,
                s.proj.addr(),
                N_EMBD,
                0,
            )?;
            be.add(s.x.addr(), s.proj.addr(), rows * N_EMBD)?;
            be.rms_norm(
                s.x.addr(),
                N_EMBD,
                layer.ffn_norm.addr(),
                s.normed.addr(),
                N_EMBD,
                N_EMBD,
                rows,
                RMS_EPS,
            )?;
            be.gemm_dense(
                &layer.gate,
                rows,
                s.normed.addr(),
                N_EMBD,
                s.gate.addr(),
                N_FF,
                0,
            )?;
            be.gemm_dense(
                &layer.up,
                rows,
                s.normed.addr(),
                N_EMBD,
                s.up.addr(),
                N_FF,
                0,
            )?;
            be.swiglu(s.gate.addr(), s.up.addr(), rows * N_FF)?;
            be.gemm_dense(
                &layer.down,
                rows,
                s.gate.addr(),
                N_FF,
                s.down.addr(),
                N_EMBD,
                0,
            )?;
            be.add(s.x.addr(), s.down.addr(), rows * N_EMBD)?;
        }
        let last = s.x.addr() + ((rows - 1) * N_EMBD * 4) as u64;
        be.rms_norm(
            last,
            N_EMBD,
            self.output_norm.addr(),
            s.hidden.addr(),
            N_EMBD,
            N_EMBD,
            1,
            RMS_EPS,
        )?;
        be.gemm_dense(
            &self.head,
            1,
            s.hidden.addr(),
            N_EMBD,
            s.logits.addr(),
            VOCAB,
            0,
        )?;
        let mut logits = vec![0f32; VOCAB];
        self.dev.dtoh_f32(&s.logits, 0, &mut logits)?;
        Ok(logits)
    }
}

/// Sampling parameters of the reference `TTSSamplingParams`.
#[derive(Clone, Copy, Debug)]
pub struct TtsSampling {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
    pub seed: u64,
}

impl Default for TtsSampling {
    fn default() -> Self {
        TtsSampling {
            temperature: 0.8,
            top_p: 0.85,
            top_k: 25,
            repetition_penalty: 1.05,
            seed: 42,
        }
    }
}

pub struct Talker {
    layers: Vec<Layer>,
    output_norm: Vec<f32>,
    emb_text: Tensor<'static>,
    emb_code: Tensor<'static>,
    head_code: Dense,
    proj1: Dense,
    proj2: Dense,
    /// Per-layer KV caches (`[slots][768]`), grown on demand by `forward`.
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
    inv_freq: [f32; HEAD_DIM / 2],
    /// Next sequence position of the streaming duplex context (reset per turn).
    stream_pos: usize,
    stream_rng: SplitMix,
    /// CUDA Talker path (when opened with [`Talker::open_gpu`]); `layers` is then empty.
    gpu: Option<TalkerGpu>,
}

fn rms_norm_rows(x: &[f32], rows: usize, w: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for r in 0..rows {
        let src = &x[r * N_EMBD..(r + 1) * N_EMBD];
        let dst = &mut out[r * N_EMBD..(r + 1) * N_EMBD];
        let mean_sq = src.iter().map(|v| v * v).sum::<f32>() / N_EMBD as f32;
        let inv = 1.0 / (mean_sq + eps).sqrt();
        for i in 0..N_EMBD {
            dst[i] = src[i] * inv * w[i];
        }
    }
    out
}

fn l2_normalize_row(row: &mut [f32]) {
    let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
    for v in row.iter_mut() {
        *v /= norm;
    }
}

impl Talker {
    pub fn open(tts_path: &Path, projector_path: Option<&Path>) -> Result<Talker> {
        let g: &'static Gguf = Box::leak(Box::new(
            Gguf::open(tts_path).with_context(|| format!("opening {}", tts_path.display()))?,
        ));
        let arch = g
            .get("general.architecture")
            .ok()
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        ensure!(
            arch == "llama",
            "talker: unsupported architecture '{arch}' (expected llama)"
        );
        let blk = |k: &str| g.get(k).ok().and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        ensure!(
            blk("llama.block_count") == N_LAYER,
            "talker: block_count {}",
            blk("llama.block_count")
        );
        ensure!(
            blk("llama.embedding_length") == N_EMBD,
            "talker: embedding_length {}",
            blk("llama.embedding_length")
        );

        let mut layers = Vec::with_capacity(N_LAYER);
        for i in 0..N_LAYER {
            let p = |s: &str| format!("blk.{i}.{s}");
            let ld = |name: &str| -> Result<Dense> {
                let t = tensor(g, &p(name)).with_context(|| format!("talker: {}", p(name)))?;
                Ok(Dense::from_tensor(&t, Vec::new()))
            };
            let concat = |parts: [Dense; 3]| -> Dense {
                let rows = parts.iter().map(|d| d.rows).sum();
                let cols = parts[0].cols;
                let mut w = Vec::with_capacity(rows * cols);
                for d in parts {
                    w.extend_from_slice(&d.w);
                }
                Dense {
                    rows,
                    cols,
                    w,
                    b: Vec::new(),
                }
            };
            let q = ld("attn_q.weight")?;
            let k = ld("attn_k.weight")?;
            let v = ld("attn_v.weight")?;
            let qkv = concat([q, k, v]);
            let mut gate_up = ld("ffn_gate.weight")?;
            let up = ld("ffn_up.weight")?;
            let mut w = Vec::with_capacity(gate_up.w.len() + up.w.len());
            w.extend_from_slice(&gate_up.w);
            w.extend_from_slice(&up.w);
            gate_up.w = w;
            gate_up.rows += up.rows;
            layers.push(Layer {
                attn_norm: f32_vec(g, &p("attn_norm.weight"))?,
                ffn_norm: f32_vec(g, &p("ffn_norm.weight"))?,
                qkv,
                o: ld("attn_output.weight")?,
                gate_up,
                down: ld("ffn_down.weight")?,
            });
        }
        let output_norm = f32_vec(g, "output_norm.weight")?;
        let emb_text = tensor(g, "emb_text.weight").context("talker: emb_text.weight")?;
        let emb_code = tensor(g, "emb_code.0.weight").context("talker: emb_code.0.weight")?;
        let head_code_t = tensor(g, "head_code.0.weight").context("talker: head_code.0.weight")?;
        ensure!(
            emb_text.cols == N_EMBD && emb_text.rows > TEXT_EOS_ID,
            "talker: emb_text shape {}x{}",
            emb_text.rows,
            emb_text.cols
        );
        ensure!(
            emb_code.cols == N_EMBD && emb_code.rows == VOCAB,
            "talker: emb_code shape {}x{}",
            emb_code.rows,
            emb_code.cols
        );
        ensure!(
            head_code_t.cols == N_EMBD && head_code_t.rows == VOCAB,
            "talker: head_code shape {}x{}",
            head_code_t.rows,
            head_code_t.cols
        );
        let head_code = Dense::from_tensor(&head_code_t, Vec::new());

        let (proj1, proj2) = match projector_path {
            Some(path) => {
                let pg: &'static Gguf = Box::leak(Box::new(
                    Gguf::open(path).with_context(|| format!("opening {}", path.display()))?,
                ));
                (
                    Dense::from_tensor(
                        &tensor(pg, "linear1.weight")
                            .context("talker: projector linear1.weight")?,
                        f32_vec(pg, "linear1.bias")?,
                    ),
                    Dense::from_tensor(
                        &tensor(pg, "linear2.weight")
                            .context("talker: projector linear2.weight")?,
                        f32_vec(pg, "linear2.bias")?,
                    ),
                )
            }
            None => (
                Dense::from_tensor(
                    &tensor(g, "projector_semantic.linear1.weight")
                        .context("talker: projector_semantic.linear1.weight")?,
                    f32_vec(g, "projector_semantic.linear1.bias")?,
                ),
                Dense::from_tensor(
                    &tensor(g, "projector_semantic.linear2.weight")
                        .context("talker: projector_semantic.linear2.weight")?,
                    f32_vec(g, "projector_semantic.linear2.bias")?,
                ),
            ),
        };
        let llm_dim = proj1.cols;
        ensure!(
            proj1.rows == N_EMBD && proj1.b.len() == N_EMBD,
            "talker: projector linear1 shape {}x{}",
            proj1.rows,
            proj1.cols
        );
        ensure!(
            proj2.cols == N_EMBD && proj2.rows == N_EMBD && proj2.b.len() == N_EMBD,
            "talker: projector linear2 shape {}x{}",
            proj2.rows,
            proj2.cols
        );
        ensure!(
            llm_dim == 2048,
            "talker: projector input width {llm_dim}, expected 2048"
        );

        let mut inv_freq = [0f32; HEAD_DIM / 2];
        for (i, f) in inv_freq.iter_mut().enumerate() {
            *f = 1.0 / ROPE_BASE.powf((2 * i) as f32 / HEAD_DIM as f32);
        }
        Ok(Talker {
            layers,
            output_norm,
            emb_text,
            emb_code,
            head_code,
            proj1,
            proj2,
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            inv_freq,
            stream_pos: 0,
            stream_rng: SplitMix(42),
            gpu: None,
        })
    }

    /// Open the talker with its transformer layers on the CUDA device (quantized weights stay F16 in
    /// VRAM, the KV cache is F32 in VRAM). Condition building (projector embeddings) stays on the CPU.
    pub fn open_gpu(
        tts_path: &Path,
        projector_path: Option<&Path>,
        dev: Rc<GpuDev>,
    ) -> Result<Talker> {
        let mut talker = Self::open(tts_path, projector_path)?;
        let g: &'static Gguf = Box::leak(Box::new(
            Gguf::open(tts_path).with_context(|| format!("opening {}", tts_path.display()))?,
        ));
        talker.gpu = Some(TalkerGpu::new(dev, g)?);
        talker.layers.clear();
        talker.k_cache.clear();
        talker.v_cache.clear();
        Ok(talker)
    }

    /// Reset the streaming (duplex) KV cache and position counter for a new turn.
    pub(crate) fn stream_reset(&mut self, seed: u64) {
        self.stream_new_turn();
        self.stream_rng = SplitMix(seed.max(1));
    }

    /// Clear the streaming KV cache and position at the end of a turn (keeps the RNG stream).
    pub(crate) fn stream_new_turn(&mut self) {
        self.stream_pos = 0;
        self.reset_cache();
    }

    pub(crate) fn stream_pos(&self) -> usize {
        self.stream_pos
    }

    fn emb_text_row(&self, id: usize, out: &mut [f32]) {
        self.emb_text.row(id, out);
    }

    fn merged_rows(&self, token_ids: &[u32], hiddens: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        ensure!(
            token_ids.len() == hiddens.len(),
            "talker: {} tokens vs {} hidden states",
            token_ids.len(),
            hiddens.len()
        );
        let n = token_ids.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let mut hflat = Vec::with_capacity(n * self.proj1.cols);
        for (i, h) in hiddens.iter().enumerate() {
            ensure!(
                h.len() == self.proj1.cols,
                "talker: hidden {i} has width {}, projector expects {}",
                h.len(),
                self.proj1.cols
            );
            hflat.extend_from_slice(h);
        }
        let mut p = self.proj1.mul(&hflat, n);
        for v in p.iter_mut() {
            if *v < 0.0 {
                *v = 0.0;
            }
        }
        let mut p = self.proj2.mul(&p, n);
        let mut cond = Vec::with_capacity(n);
        for i in 0..n {
            let id = token_ids[i] as usize;
            ensure!(
                id < self.emb_text.rows,
                "talker: token id {id} out of emb_text range {}",
                self.emb_text.rows
            );
            let mut emb = vec![0f32; N_EMBD];
            self.emb_text_row(id, &mut emb);
            let row = &mut p[i * N_EMBD..(i + 1) * N_EMBD];
            l2_normalize_row(row);
            for j in 0..N_EMBD {
                emb[j] += row[j];
            }
            cond.push(emb);
        }
        Ok(cond)
    }

    fn special_row(&self, id: usize) -> Vec<f32> {
        let mut emb = vec![0f32; N_EMBD];
        self.emb_text_row(id, &mut emb);
        emb
    }

    /// Build the talker condition sequence: for each reply token `emb_text[id] + l2norm(projector(hidden))`,
    /// followed by the `text_eos` and `audio_bos` rows.
    pub fn build_condition(
        &self,
        token_ids: &[u32],
        hiddens: &[Vec<f32>],
    ) -> Result<Vec<Vec<f32>>> {
        ensure!(
            !token_ids.is_empty(),
            "talker: empty reply text for speech synthesis"
        );
        let mut cond = self.merged_rows(token_ids, hiddens)?;
        cond.push(self.special_row(TEXT_EOS_ID));
        cond.push(self.special_row(AUDIO_BOS_ID));
        Ok(cond)
    }

    /// Duplex unit condition: merged text rows (possibly empty), `text_eos` only at the end of a turn,
    /// and the trailing `audio_bos` row.
    pub(crate) fn build_condition_chunk(
        &self,
        token_ids: &[u32],
        hiddens: &[Vec<f32>],
        end_of_turn: bool,
    ) -> Result<Vec<Vec<f32>>> {
        let mut cond = self.merged_rows(token_ids, hiddens)?;
        if end_of_turn {
            cond.push(self.special_row(TEXT_EOS_ID));
        }
        cond.push(self.special_row(AUDIO_BOS_ID));
        Ok(cond)
    }

    fn reset_cache(&mut self) {
        if self.gpu.is_some() {
            return;
        }
        self.k_cache = vec![Vec::new(); N_LAYER];
        self.v_cache = vec![Vec::new(); N_LAYER];
    }

    /// RoPE on GGUF Q/K projections: llama.cpp's converter stores Llama `q_proj`/`k_proj` rows permuted
    /// into interleaved pairs (`gguf[2i] = hf[i]`, `gguf[2i+1] = hf[i + head_dim/2]`), so the rotation runs
    /// on adjacent pairs `(2i, 2i+1)` with frequency `inv_freq[i]` instead of HF's half-split pairs.
    fn apply_rope(x: &mut [f32], rows: usize, start_pos: usize, inv_freq: &[f32; HEAD_DIM / 2]) {
        for r in 0..rows {
            let pos = (start_pos + r) as f32;
            let base = r * N_EMBD;
            for h in 0..N_HEAD {
                let hb = base + h * HEAD_DIM;
                for i in 0..HEAD_DIM / 2 {
                    let a = pos * inv_freq[i];
                    let (s, c) = (a.sin(), a.cos());
                    let x0 = x[hb + 2 * i];
                    let x1 = x[hb + 2 * i + 1];
                    x[hb + 2 * i] = x0 * c - x1 * s;
                    x[hb + 2 * i + 1] = x1 * c + x0 * s;
                }
            }
        }
    }

    /// Feed `rows` token embeddings at `start_pos`, writing KV slots `[start_pos, start_pos+rows)`.
    /// Returns the normalized hidden state of the last row and its 6562 head_code logits.
    fn forward(
        &mut self,
        x_in: &[f32],
        rows: usize,
        start_pos: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        if let Some(gpu) = &mut self.gpu {
            let logits = gpu.forward(x_in, rows, start_pos)?;
            return Ok((Vec::new(), logits));
        }
        let mut x = x_in.to_vec();
        let mut attn_out = vec![0f32; rows * N_EMBD];
        for l in 0..N_LAYER {
            let normed = rms_norm_rows(&x, rows, &self.layers[l].attn_norm, RMS_EPS);
            let qkv = self.layers[l].qkv.mul(&normed, rows);
            let mut q = vec![0f32; rows * N_EMBD];
            let mut k = vec![0f32; rows * N_EMBD];
            let mut v = vec![0f32; rows * N_EMBD];
            for r in 0..rows {
                let src = &qkv[r * 3 * N_EMBD..(r + 1) * 3 * N_EMBD];
                q[r * N_EMBD..(r + 1) * N_EMBD].copy_from_slice(&src[..N_EMBD]);
                k[r * N_EMBD..(r + 1) * N_EMBD].copy_from_slice(&src[N_EMBD..2 * N_EMBD]);
                v[r * N_EMBD..(r + 1) * N_EMBD].copy_from_slice(&src[2 * N_EMBD..]);
            }
            Self::apply_rope(&mut q, rows, start_pos, &self.inv_freq);
            Self::apply_rope(&mut k, rows, start_pos, &self.inv_freq);
            // Append to the layer KV cache (growing it on demand).
            {
                let need = (start_pos + rows) * N_EMBD;
                let kc = &mut self.k_cache[l];
                let vc = &mut self.v_cache[l];
                if kc.len() < need {
                    kc.resize(need, 0.0);
                    vc.resize(need, 0.0);
                }
                kc[start_pos * N_EMBD..need].copy_from_slice(&k);
                vc[start_pos * N_EMBD..need].copy_from_slice(&v);
            }
            let kc = &self.k_cache[l];
            let vc = &self.v_cache[l];
            let attend = |r: usize, out_row: &mut [f32]| {
                let p = start_pos + r;
                let keys = p + 1;
                for h in 0..N_HEAD {
                    let qh = &q[r * N_EMBD + h * HEAD_DIM..r * N_EMBD + (h + 1) * HEAD_DIM];
                    let mut scores = vec![0f32; keys];
                    for (j, sc) in scores.iter_mut().enumerate() {
                        let kj = &kc[j * N_EMBD + h * HEAD_DIM..j * N_EMBD + (h + 1) * HEAD_DIM];
                        let mut s = 0f32;
                        for d in 0..HEAD_DIM {
                            s += qh[d] * kj[d];
                        }
                        *sc = s * 0.125;
                    }
                    let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0f32;
                    for sc in scores.iter_mut() {
                        *sc = (*sc - mx).exp();
                        sum += *sc;
                    }
                    for d in 0..HEAD_DIM {
                        let mut acc = 0f32;
                        for (j, &sc) in scores.iter().enumerate() {
                            acc += sc * vc[j * N_EMBD + h * HEAD_DIM + d];
                        }
                        out_row[h * HEAD_DIM + d] = acc / sum;
                    }
                }
            };
            if rows == 1 {
                attend(0, &mut attn_out);
            } else {
                attn_out
                    .par_chunks_mut(N_EMBD)
                    .enumerate()
                    .for_each(|(r, out_row)| attend(r, out_row));
            }
            let proj = self.layers[l].o.mul(&attn_out, rows);
            for i in 0..x.len() {
                x[i] += proj[i];
            }
            let normed = rms_norm_rows(&x, rows, &self.layers[l].ffn_norm, RMS_EPS);
            let gate_up = self.layers[l].gate_up.mul(&normed, rows);
            let ffn = self.layers[l].down.cols;
            let mut act = vec![0f32; rows * ffn];
            for r in 0..rows {
                let row = &gate_up[r * 2 * ffn..(r + 1) * 2 * ffn];
                let dst = &mut act[r * ffn..(r + 1) * ffn];
                for i in 0..ffn {
                    let g = row[i];
                    dst[i] = (g / (1.0 + (-g).exp())) * row[ffn + i];
                }
            }
            let down = self.layers[l].down.mul(&act, rows);
            for i in 0..x.len() {
                x[i] += down[i];
            }
        }
        let last = &x[(rows - 1) * N_EMBD..rows * N_EMBD];
        let hidden = rms_norm_rows(last, 1, &self.output_norm, RMS_EPS);
        let logits = self.head_code.mul(&hidden, 1);
        Ok((hidden, logits))
    }

    /// Sample `max_new` audio tokens from `cond`; stops at `AUDIO_EOS` (not included) or `max_new`.
    pub fn generate(
        &mut self,
        cond: &[Vec<f32>],
        max_new: usize,
        smp: &TtsSampling,
    ) -> Result<Vec<u16>> {
        ensure!(!cond.is_empty(), "talker: empty condition");
        let n = cond.len();
        ensure!(
            n + max_new + 2 <= MAX_CTX,
            "talker: {} condition + {} new tokens exceeds context {MAX_CTX}",
            n,
            max_new
        );
        self.reset_cache();
        let mut flat = Vec::with_capacity(n * N_EMBD);
        for row in cond {
            ensure!(
                row.len() == N_EMBD,
                "talker: condition row width {} != {N_EMBD}",
                row.len()
            );
            flat.extend_from_slice(row);
        }
        let (_hidden, mut logits) = self.forward(&flat, n, 0)?;
        let mut out: Vec<u16> = Vec::new();
        let mut rng = SplitMix(smp.seed.max(1));
        let greedy = smp.temperature <= 0.0;
        for t in 0..max_new {
            let idx = if greedy {
                argmax(&logits)
            } else {
                let mut l = logits.clone();
                for v in l.iter_mut() {
                    *v /= smp.temperature;
                }
                if t > 0 {
                    apply_repetition_penalty(&mut l, &out, smp.repetition_penalty, 16);
                }
                top_p_filter(&mut l, smp.top_p, 3);
                top_k_filter(&mut l, smp.top_k, 3);
                sample_multinomial(&l, &mut rng)
            };
            if idx as u16 == AUDIO_EOS {
                break;
            }
            out.push(idx as u16);
            if t + 1 >= max_new {
                break;
            }
            let mut emb = vec![0f32; N_EMBD];
            self.emb_code.row(idx, &mut emb);
            let (_, l) = self.forward(&emb, 1, n + t)?;
            logits = l;
        }
        Ok(out)
    }

    /// Duplex `MiniCPMTTS.generate_chunk`: append `cond` at the current streaming position (the KV cache
    /// persists across units of a turn), sample up to `max_new` tokens with EOS masked while `t < min_new`,
    /// and return the tokens that were fed back into the cache (the final sampled slot is dropped, exactly
    /// like the reference).
    pub(crate) fn generate_stream_chunk(
        &mut self,
        cond: &[Vec<f32>],
        max_new: usize,
        min_new: usize,
        smp: &TtsSampling,
    ) -> Result<Vec<u16>> {
        ensure!(!cond.is_empty(), "talker: empty condition chunk");
        let start = self.stream_pos;
        let c = cond.len();
        ensure!(
            start + c + max_new + 2 <= MAX_CTX,
            "talker: streaming context overflow ({} + {} + {} > {MAX_CTX})",
            start,
            c,
            max_new
        );
        let mut flat = Vec::with_capacity(c * N_EMBD);
        for row in cond {
            ensure!(
                row.len() == N_EMBD,
                "talker: condition row width {} != {N_EMBD}",
                row.len()
            );
            flat.extend_from_slice(row);
        }
        let (_hidden, mut logits) = self.forward(&flat, c, start)?;
        let mut out: Vec<u16> = Vec::new();
        let mut rng = std::mem::replace(&mut self.stream_rng, SplitMix(1));
        let greedy = smp.temperature <= 0.0;
        for t in 0..max_new {
            let idx = if greedy {
                let mut l = logits.clone();
                if t < min_new {
                    l[AUDIO_EOS as usize] = f32::NEG_INFINITY;
                }
                argmax(&l)
            } else {
                let mut l = logits.clone();
                for v in l.iter_mut() {
                    *v /= smp.temperature;
                }
                if t > 0 {
                    apply_repetition_penalty(&mut l, &out, smp.repetition_penalty, 16);
                    top_p_filter(&mut l, smp.top_p, 3);
                    top_k_filter(&mut l, smp.top_k, 3);
                }
                if t < min_new {
                    l[AUDIO_EOS as usize] = f32::NEG_INFINITY;
                }
                sample_multinomial(&l, &mut rng)
            };
            if idx as u16 == AUDIO_EOS {
                break;
            }
            if t + 1 >= max_new {
                break;
            }
            out.push(idx as u16);
            let mut emb = vec![0f32; N_EMBD];
            self.emb_code.row(idx, &mut emb);
            let (_h, l) = self.forward(&emb, 1, start + c + t)?;
            logits = l;
        }
        self.stream_rng = rng;
        self.stream_pos = start + c + out.len();
        Ok(out)
    }
}

struct SplitMix(u64);

impl SplitMix {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn argmax(logits: &[f32]) -> usize {
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > bv {
            bv = v;
            best = i;
        }
    }
    best
}

/// `CustomRepetitionPenaltyLogitsProcessorRepeat`: counts occurrences in the last `window` generated tokens.
fn apply_repetition_penalty(logits: &mut [f32], history: &[u16], penalty: f32, window: usize) {
    if penalty == 1.0 || history.is_empty() {
        return;
    }
    let start = history.len().saturating_sub(window);
    let mut freq = vec![0u32; logits.len()];
    for &t in &history[start..] {
        freq[t as usize] += 1;
    }
    for (i, &f) in freq.iter().enumerate() {
        if f > 0 {
            let alpha = penalty.powi(f as i32);
            if logits[i] < 0.0 {
                logits[i] *= alpha;
            } else {
                logits[i] /= alpha;
            }
        }
    }
}

/// Transformers `TopPLogitsWarper(top_p, min_tokens_to_keep)`: ascending sort, drop the tail whose
/// cumulative probability is `<= 1 - top_p`, always keeping the `min_keep` largest.
fn top_p_filter(logits: &mut [f32], top_p: f32, min_keep: usize) {
    if top_p >= 1.0 {
        return;
    }
    let n = logits.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&a, &b| logits[a].total_cmp(&logits[b]));
    let mx = order.last().map(|&i| logits[i]).unwrap_or(0.0);
    let mut probs: Vec<f32> = order.iter().map(|&i| (logits[i] - mx).exp()).collect();
    let sum: f32 = probs.iter().sum();
    for p in probs.iter_mut() {
        *p /= sum;
    }
    let mut cum = 0f32;
    let keep_from = n.saturating_sub(min_keep);
    for (pos, &idx) in order.iter().enumerate() {
        cum += probs[pos];
        if pos < keep_from && cum <= 1.0 - top_p {
            logits[idx] = f32::NEG_INFINITY;
        }
    }
}

/// Transformers `TopKLogitsWarper(top_k, min_tokens_to_keep)`: drop scores strictly below the k-th largest.
fn top_k_filter(logits: &mut [f32], top_k: usize, min_keep: usize) {
    let k = top_k.max(min_keep).min(logits.len());
    if k >= logits.len() {
        return;
    }
    let mut sorted: Vec<f32> = logits.to_vec();
    sorted.sort_unstable_by(|a, b| b.total_cmp(a));
    let threshold = sorted[k - 1];
    for v in logits.iter_mut() {
        if *v < threshold {
            *v = f32::NEG_INFINITY;
        }
    }
}

fn sample_multinomial(logits: &[f32], rng: &mut SplitMix) -> usize {
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut probs = vec![0f32; logits.len()];
    let mut sum = 0f64;
    for (p, &l) in probs.iter_mut().zip(logits) {
        if l.is_finite() {
            let v = (l - mx).exp();
            *p = v;
            sum += v as f64;
        }
    }
    let r = rng.uniform() * sum;
    let mut acc = 0f64;
    let mut last = 0usize;
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            acc += p as f64;
            last = i;
            if r <= acc {
                return i;
            }
        }
    }
    last
}
