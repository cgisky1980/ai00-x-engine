//! KVMem integration for `GpuModel` (Phase 1 MVP).
//!
//! Raw K/V capture reads the f16 KV cache rows right after a chunk is prefilled and undoes the NEOX RoPE on the CPU
//! (the Phase 0 probe showed that round trip is lossless for f16 caches). The history prefix is ingested into the
//! workspace block store, the execution view is planned with Mean-K (raw K of the tail history tokens as the query
//! proxy), assembled and installed with `kvmem_view_store_f16`, the recurrent state saved at the end of the history is
//! restored, and the query tokens are replayed on top of the view.

use super::{GpuModel, Mixer};
use crate::backend::Buf;
use crate::kvmem::{KvGeom, KvMemConfig, KvMemManager, KvMemStats, QueryVectors, ViewDevice};
use anyhow::{ensure, Context};
use half::f16;
use std::time::Instant;

/// Tokens of history whose raw K seeds the Mean-K query vectors (the tail before the query).
const QUERY_TOKENS: usize = 64;

/// Per attention layer raw K or V rows (f16 bits, `[token][kv head][head_dim]`).
type RawLayers = Vec<Vec<u16>>;

/// One KVMem request's report (`timings.kvmem` and `/api/stats`).
#[derive(Clone, Debug, Default)]
pub struct KvMemReport {
    pub workspace_tokens: usize,
    pub blocks_total: usize,
    pub blocks_selected: usize,
    pub sink_tokens: usize,
    pub recent_tokens: usize,
    pub selected_tokens: usize,
    pub view_tokens: usize,
    pub query_tokens: usize,
    pub prompt_tokens: usize,
    pub reused_workspace_tokens: usize,
    /// Tokens reused from the exact saved prefix state (`--kvmem-prefix-cache`).
    pub reused_prefix_tokens: usize,
    pub ingest_ms: f64,
    pub retrieve_ms: f64,
    pub assemble_ms: f64,
    pub install_ms: f64,
    pub replay_ms: f64,
    pub fallback: bool,
}

impl KvMemReport {
    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "workspace_tokens": self.workspace_tokens,
            "blocks_total": self.blocks_total,
            "blocks_selected": self.blocks_selected,
            "sink_tokens": self.sink_tokens,
            "recent_tokens": self.recent_tokens,
            "selected_tokens": self.selected_tokens,
            "view_tokens": self.view_tokens,
            "query_tokens": self.query_tokens,
            "prompt_tokens": self.prompt_tokens,
            "reused_workspace_tokens": self.reused_workspace_tokens,
            "reused_prefix_tokens": self.reused_prefix_tokens,
            "ingest_ms": self.ingest_ms,
            "retrieve_ms": self.retrieve_ms,
            "assemble_ms": self.assemble_ms,
            "install_ms": self.install_ms,
            "replay_ms": self.replay_ms,
            "fallback": self.fallback,
        })
    }
}

/// Prompt tail that follows what the workspace already holds, committed together with the reply after decode.
pub(super) struct PendingTail {
    ws: u64,
    /// Prompt tokens not yet in the workspace (`tokens[keep..]` normal path, `tokens[q0..]` overflow path).
    tokens: Vec<u32>,
    /// KV row where `tokens[0]` was written.
    row0: usize,
}

/// Raw K/V/Q capture arm for one prefill chunk (`prefill_chunk_to` copies these rows into `CaptureBufs`).
#[derive(Clone, Copy, Debug)]
pub(super) struct CaptureArm {
    pub(super) k_skip: usize,
    pub(super) k_take: usize,
    pub(super) q_skip: usize,
    pub(super) q_take: usize,
}

/// Device buffers for the raw (pre-RoPE, f32) K/V of every attention layer and raw Q of the sampled layers of one
/// prefill chunk. K/V capacity is `cap_rows` tokens; Q capacity is `QUERY_TOKENS` tokens.
pub(super) struct CaptureBufs {
    pub(super) cap_rows: usize,
    pub(super) k: Vec<Buf>,
    pub(super) v: Vec<Buf>,
    pub(super) q: Vec<Buf>,
}

/// Per-model KVMem state.
pub(super) struct KvMemState {
    pub(super) mgr: KvMemManager,
    pub(super) dev: ViewDevice,
    pub(super) geom: KvGeom,
    /// Index into `GpuModel::layers` of each attention layer, in attention-layer order.
    pub(super) attn_layers: Vec<usize>,
    pub(super) last: Option<KvMemReport>,
    pub(super) requests: u64,
    pub(super) fallbacks: u64,
    /// The tail of the prompt most recently prefilled, awaiting `kvmem_commit_tail` with the reply.
    pub(super) pending: Option<PendingTail>,
    /// Whether the KV cache is f16 (inverse-RoPE row reads work; q8/q4 need the capture path).
    pub(super) f16_cache: bool,
    /// Model layer index -> attention-layer index (`attn_layers`).
    pub(super) layer_to_attn: Vec<Option<usize>>,
    /// Attention-layer index -> sampled-layer slot (`mgr.sample()`).
    pub(super) sample_of_attn: Vec<Option<usize>>,
    pub(super) cap: Option<CaptureBufs>,
    pub(super) arm: Option<CaptureArm>,
}

/// Appends `k[..][from_tok..to_tok]` rows of the sampled layers to the Mean-K query ring (last `qwin` tokens).
fn push_tail_q(tail_q: &mut [Vec<f32>], k: &RawLayers, sample: &[usize], from_tok: usize, to_tok: usize, row: usize, qwin: usize) {
    if from_tok >= to_tok {
        return;
    }
    for (si, &ai) in sample.iter().enumerate() {
        for t in from_tok..to_tok {
            tail_q[si].extend(k[ai][t * row..(t + 1) * row].iter().map(|&u| f16::from_bits(u).to_f32()));
        }
        let keep_floats = qwin * row;
        if tail_q[si].len() > keep_floats {
            let cut = tail_q[si].len() - keep_floats;
            tail_q[si].drain(..cut);
        }
    }
}

/// Appends raw Q rows (`[token][n_head][head_dim]` f32 per sampled layer) to the query ring, averaging each GQA group
/// of query heads into its KV head (`[token][n_kv][head_dim]`). `nh` must be a multiple of `nkv`.
fn push_tail_q_raw(tail_q: &mut [Vec<f32>], qraw: &[Vec<f32>], nh: usize, nkv: usize, hd: usize, qwin: usize) {
    let group = nh / nkv;
    let row = nkv * hd;
    for (si, src) in qraw.iter().enumerate() {
        let tokens = src.len() / (nh * hd);
        for t in 0..tokens {
            let mut out = vec![0f32; row];
            for h in 0..nh {
                let g = h / group;
                let base = (t * nh + h) * hd;
                for i in 0..hd { out[g * hd + i] += src[base + i]; }
            }
            let inv = 1.0 / group as f32;
            for v in &mut out { *v *= inv; }
            tail_q[si].extend_from_slice(&out);
        }
        let keep_floats = qwin * row;
        if tail_q[si].len() > keep_floats {
            let cut = tail_q[si].len() - keep_floats;
            tail_q[si].drain(..cut);
        }
    }
}

fn trace_on() -> bool { std::env::var("STRATA_KVMEM_TRACE").is_ok_and(|v| v != "0") }

/// Undoes NEOX RoPE on one f16 row (`nkv` heads of `hd` values, first `n_rot` dims of each head) in place.
///
/// Mirrors `rope_cs`/`kvmem_view_store`: `theta = pos * base^(-2i / n_rot)` in f64, sin/cos rounded to f32, pairs
/// `(i, i + half)`.
pub(crate) fn inv_rope_neox_row(row: &mut [u16], nkv: usize, hd: usize, n_rot: usize, pos: usize, base: f32) {
    let half = n_rot / 2;
    if half == 0 {
        return;
    }
    let mut sc = Vec::with_capacity(half);
    for i in 0..half {
        let theta = pos as f64 * (base as f64).powf(-2.0 * i as f64 / n_rot as f64);
        sc.push((theta.sin() as f32, theta.cos() as f32));
    }
    for h in 0..nkv {
        let head = &mut row[h * hd..h * hd + hd];
        for i in 0..half {
            let (s, c) = sc[i];
            let a = f16::from_bits(head[i]).to_f32();
            let b = f16::from_bits(head[i + half]).to_f32();
            // Forward: a' = a*c - b*s, b' = a*s + b*c.
            let ra = a * c + b * s;
            let rb = -a * s + b * c;
            head[i] = f16::from_f32(ra).to_bits();
            head[i + half] = f16::from_f32(rb).to_bits();
        }
    }
}

impl GpuModel<'_> {
    /// Enables KVMem on this model. Rejects models/backends the Phase 1 path does not cover (the caller logs the
    /// reason and keeps running without KVMem).
    pub fn enable_kvmem(&mut self, mut cfg: KvMemConfig) -> anyhow::Result<()> {
        let c = &self.m.cfg;
        ensure!(self.next.is_none() && self.rpc.is_empty(), "split or RPC models are not supported");
        ensure!(self.seqs.len() == 1, "--parallel > 1 is not supported");
        ensure!(matches!(self.gpu.name(), "cuda" | "vulkan"), "only the CUDA and Vulkan backends are supported (got {})", self.gpu.name());
        if self.qsa.is_some() {
            crate::say!("kvmem: QSA model detected; attention layers attend densely over the compact view while a KVMem view is active");
        }
        ensure!(self.mtp.is_none(), "the MTP draft head must be off (--mtp 0)");
        ensure!(self.dflash.is_none() && self.ext_draft.is_none(), "draft models are not supported");
        ensure!(self.pf.is_some(), "the prefill buffer is required");
        ensure!(!c.attn_sinks, "attention sinks are not supported");
        ensure!(c.arch != "minicpm5_moe", "this attention variant is not supported yet");
        ensure!(c.n_rot.is_multiple_of(2) && c.n_rot <= c.head_dim, "unsupported RoPE dimensions {} / {}", c.n_rot, c.head_dim);
        let (km, vm) = (self.gpu.kv_k_mode(), self.gpu.kv_v_mode());
        ensure!(matches!(km, 0 | 1 | 2 | 3 | 7) && km == vm,
            "needs a symmetric non-turbo KV cache (--kv f16|q8|q4|q2|q5; got k={km}, v={vm})");
        let f16_cache = km == 0;
        let mut attn_layers = Vec::new();
        let mut max_swa = 0usize;
        for (i, l) in self.layers.iter().enumerate() {
            if !matches!(l.mixer, Mixer::Attn { .. }) {
                continue;
            }
            let il = self.first + i;
            if c.swa.get(il).copied().unwrap_or(false) {
                ensure!(c.n_swa > 0, "sliding-window layer {il} without attention.sliding_window");
                max_swa = max_swa.max(c.n_swa);
            }
            // Spark has per-layer RoPE (its sliding-window layers rope `head_dim` dims at base 10000 while its full
            // layers rope `n_rot` dims at the model base), so each attention layer's rotation is validated and kept
            // per layer rather than compared against the global pair.
            if c.rope_layer.get(il).copied().unwrap_or(true) {
                let (nr, _) = c.layer_rope(il);
                ensure!(nr.is_multiple_of(2) && nr <= c.head_dim, "unsupported RoPE dimensions {nr} / {} at layer {il}", c.head_dim);
            }
            attn_layers.push(i);
        }
        ensure!(!attn_layers.is_empty(), "no attention layers");
        // Keep the view budget plus the generation reserve within the slot's context.
        let ctx = self.ctx;
        if cfg.budget_tokens + cfg.gen_budget > ctx {
            let budget = ctx.saturating_sub(cfg.gen_budget);
            if budget >= cfg.block_tokens {
                crate::say!("kvmem: --kvmem-budget {} + --kvmem-gen-budget {} exceeds --ctx {ctx}; using budget {budget}",
                    cfg.budget_tokens, cfg.gen_budget);
                cfg.budget_tokens = budget;
            } else {
                let gen_tokens = (ctx / 4).max(1);
                let budget = ctx.saturating_sub(gen_tokens).max(cfg.block_tokens).min(ctx);
                crate::say!("kvmem: --kvmem-budget {} + --kvmem-gen-budget {} exceeds --ctx {ctx}; using budget {budget}, gen {gen_tokens}",
                    cfg.budget_tokens, cfg.gen_budget);
                cfg.gen_budget = gen_tokens;
                cfg.budget_tokens = budget;
            }
            cfg.sink_tokens = cfg.sink_tokens.min(cfg.budget_tokens);
            cfg.recent_tokens = cfg.recent_tokens.min(cfg.budget_tokens);
        }
        if max_swa > 0 {
            // Sliding-window layers only attend to the last `n_swa` positions: the compact view must end with that
            // contiguous recent tail, so the recent budget is raised to the window (and the view must fit it).
            ensure!(cfg.budget_tokens >= max_swa,
                "sliding-window attention needs a view budget of at least {max_swa} tokens (got {})", cfg.budget_tokens);
            let before = cfg.recent_tokens;
            cfg.recent_tokens = cfg.recent_tokens.max(max_swa).min(cfg.budget_tokens);
            if cfg.recent_tokens != before {
                crate::say!("kvmem: sliding-window attention needs the last {max_swa} tokens in the view; recent tokens {before} -> {}",
                    cfg.recent_tokens);
            }
        }
        let geom = KvGeom { n_attn: attn_layers.len(), nkv: c.n_head_kv, head_dim: c.head_dim, n_rot: c.n_rot, rope_base: c.rope_base };
        let mut mgr = KvMemManager::new(cfg, geom.clone())?;
        if std::env::var("STRATA_KVMEM_INCREMENTAL").is_ok_and(|v| v != "0") {
            mgr.set_incremental(true);
            crate::say!("kvmem: incremental block reuse enabled (STRATA_KVMEM_INCREMENTAL)");
        }
        let mut layer_to_attn = vec![None; c.n_layer];
        for (ai, &i) in attn_layers.iter().enumerate() {
            if self.first + i < layer_to_attn.len() { layer_to_attn[self.first + i] = Some(ai); }
        }
        let mut sample_of_attn = vec![None; attn_layers.len()];
        for (si, &ai) in mgr.sample().iter().enumerate() { sample_of_attn[ai] = Some(si); }
        crate::say!("kvmem: enabled on {} attention layer(s), block {} tokens, view budget {}, gen budget {}, sink {}, recent {}, workspace {} tokens, store {} MB, kv mode {km}",
            attn_layers.len(), mgr.config().block_tokens, mgr.config().budget_tokens, mgr.config().gen_budget,
            mgr.config().sink_tokens, mgr.config().recent_tokens, mgr.config().workspace_tokens, mgr.config().cpu_bytes >> 20);
        self.kvmem = Some(KvMemState {
            mgr, dev: ViewDevice::new(), geom, attn_layers, last: None, requests: 0, fallbacks: 0, pending: None,
            f16_cache, layer_to_attn, sample_of_attn, cap: None, arm: None,
        });
        Ok(())
    }

    pub(super) fn kvmem_f16_cache(&self) -> bool { self.kvmem.as_ref().is_some_and(|k| k.f16_cache) }

    pub fn kvmem_enabled(&self) -> bool { self.kvmem.is_some() }
    pub fn kvmem_stats(&self) -> Option<KvMemStats> { self.kvmem.as_ref().map(|k| k.mgr.stats()) }
    pub fn kvmem_report(&self) -> Option<KvMemReport> { self.kvmem.as_ref().and_then(|k| k.last.clone()) }
    pub fn kvmem_config(&self) -> Option<&KvMemConfig> { self.kvmem.as_ref().map(|k| k.mgr.config()) }
    /// Requests handled through KVMem and those that fell back to the normal path.
    pub fn kvmem_counts(&self) -> Option<(u64, u64, u64)> {
        self.kvmem.as_ref().map(|k| (k.requests, k.fallbacks, k.mgr.stats().evictions))
    }

    /// Whether `prefill_cached` should take the KVMem path for this prompt (lazy: only beyond the view budget, or
    /// always with `--kvmem-always`).
    pub(super) fn kvmem_overflow_wanted(&self, tokens: &[u32]) -> bool {
        let Some(k) = self.kvmem.as_ref() else { return false };
        let cfg = k.mgr.config();
        tokens.len() > self.ctx || tokens.len() > cfg.budget_tokens || cfg.always
    }

    /// Resets the model after a failed KVMem attempt and records the fallback.
    pub(super) fn kvmem_fallback(&mut self) -> anyhow::Result<()> {
        if let Some(k) = self.kvmem.as_mut() {
            k.fallbacks += 1;
            k.last = Some(KvMemReport { fallback: true, ..Default::default() });
        }
        self.reset()
    }

    /// Reads f16 KV rows `row0..row1` of the current slot for every attention layer and undoes the RoPE on K using
    /// the row index as the position (the kernels rope at `step[0]`, which is the row index).
    fn kvmem_read_rows(&self, row0: usize, row1: usize) -> anyhow::Result<(RawLayers, RawLayers)> {
        let k = self.kvmem.as_ref().context("kvmem not enabled")?;
        let c = &self.m.cfg;
        let (nkv, hd) = (k.geom.nkv, k.geom.head_dim);
        let row = nkv * hd;
        let n = row1 - row0;
        let g = &self.gpu;
        let mut ks = Vec::with_capacity(k.attn_layers.len());
        let mut vs = Vec::with_capacity(k.attn_layers.len());
        for &li in &k.attn_layers {
            let Mixer::Attn { kc, vc, .. } = &self.layers[li].mixer else { unreachable!() };
            let mut kbuf = g.get::<u16>(&kc[self.cur], row0 * row, n * row)?;
            let vbuf = g.get::<u16>(&vc[self.cur], row0 * row, n * row)?;
            let use_rope = c.rope_layer.get(li).copied().unwrap_or(true);
            let (n_rot, base) = c.layer_rope(li);
            if use_rope {
                for t in 0..n {
                    inv_rope_neox_row(&mut kbuf[t * row..(t + 1) * row], nkv, hd, n_rot, row0 + t, base);
                }
            }
            ks.push(kbuf);
            vs.push(vbuf);
        }
        Ok((ks, vs))
    }

    /// Allocates the raw capture buffers (K/V for `pf_chunk` tokens of every attention layer, raw Q for `QUERY_TOKENS`
    /// tokens of every sampled layer) when they are missing or too small.
    fn kvmem_ensure_capture(&mut self) -> anyhow::Result<()> {
        let chunk = self.pf_chunk().max(1);
        let (n_attn, sample_len, row, nh, hd) = {
            let k = self.kvmem.as_ref().context("kvmem not enabled")?;
            (k.geom.n_attn, k.mgr.sample().len(), k.geom.row_elems(), self.m.cfg.n_head, k.geom.head_dim)
        };
        if self.kvmem.as_ref().is_some_and(|k| k.cap.as_ref().is_some_and(|c| c.cap_rows >= chunk)) {
            return Ok(());
        }
        let kv_bytes = chunk * row * std::mem::size_of::<f32>();
        let q_bytes = QUERY_TOKENS * nh * hd * std::mem::size_of::<f32>();
        let mut k = Vec::with_capacity(n_attn);
        let mut v = Vec::with_capacity(n_attn);
        let mut q = Vec::with_capacity(sample_len);
        for _ in 0..n_attn {
            k.push(self.gpu.alloc(kv_bytes)?);
            v.push(self.gpu.alloc(kv_bytes)?);
        }
        for _ in 0..sample_len { q.push(self.gpu.alloc(q_bytes)?); }
        self.kvmem.as_mut().unwrap().cap = Some(CaptureBufs { cap_rows: chunk, k, v, q });
        Ok(())
    }

    /// Called by `prefill_chunk_to` after Q normalization and before RoPE: copies the armed raw Q rows of the sampled
    /// layers into the capture buffers.
    pub(super) fn kvmem_capture_q(&self, il: usize, slab: &Buf, q_off: usize) -> anyhow::Result<()> {
        let Some(k) = self.kvmem.as_ref() else { return Ok(()) };
        let Some(arm) = k.arm else { return Ok(()) };
        if arm.q_take == 0 { return Ok(()); }
        let Some(ai) = k.layer_to_attn.get(il).copied().flatten() else { return Ok(()) };
        let Some(si) = k.sample_of_attn.get(ai).copied().flatten() else { return Ok(()) };
        let cap = k.cap.as_ref().context("kvmem: capture buffers missing")?;
        let nh = self.m.cfg.n_head;
        let hd = k.geom.head_dim;
        let bytes = arm.q_take * nh * hd * std::mem::size_of::<f32>();
        let src = 4 * (q_off + arm.q_skip * nh * hd);
        self.gpu.dtod(slab, src, &cap.q[si], 0, bytes)?;
        Ok(())
    }

    /// Called by `prefill_chunk_to` after K/V normalization and before RoPE: copies the armed raw K and V rows of the
    /// attention layer into the capture buffers.
    pub(super) fn kvmem_capture_kv(&self, il: usize, slab: &Buf, k_off: usize, v_off: usize) -> anyhow::Result<()> {
        let Some(k) = self.kvmem.as_ref() else { return Ok(()) };
        let Some(arm) = k.arm else { return Ok(()) };
        if arm.k_take == 0 { return Ok(()); }
        let Some(ai) = k.layer_to_attn.get(il).copied().flatten() else { return Ok(()) };
        let cap = k.cap.as_ref().context("kvmem: capture buffers missing")?;
        let row = k.geom.row_elems();
        let bytes = arm.k_take * row * std::mem::size_of::<f32>();
        let src = 4 * arm.k_skip * row;
        self.gpu.dtod(slab, 4 * k_off + src, &cap.k[ai], 0, bytes)?;
        self.gpu.dtod(slab, 4 * v_off + src, &cap.v[ai], 0, bytes)?;
        Ok(())
    }

    /// Reads the armed capture buffers back to the host and disarms: returns raw K/V (f16 bits) of `k_take` tokens
    /// and raw Q (f32) of `q_take` tokens per sampled layer.
    fn kvmem_take_capture(&mut self) -> anyhow::Result<(RawLayers, RawLayers, Vec<Vec<f32>>, CaptureArm)> {
        let arm = self.kvmem.as_mut().and_then(|k| k.arm.take()).context("kvmem: no capture arm")?;
        let (n_attn, sample_len, row, nh, hd) = {
            let k = self.kvmem.as_ref().context("kvmem not enabled")?;
            (k.geom.n_attn, k.mgr.sample().len(), k.geom.row_elems(), self.m.cfg.n_head, k.geom.head_dim)
        };
        let mut ks: RawLayers = Vec::with_capacity(n_attn);
        let mut vs: RawLayers = Vec::with_capacity(n_attn);
        for ai in 0..n_attn {
            let (kf, vf) = if arm.k_take > 0 {
                let cap = self.kvmem.as_ref().unwrap().cap.as_ref().unwrap();
                let kf: Vec<f32> = self.gpu.get(&cap.k[ai], 0, arm.k_take * row)?;
                let vf: Vec<f32> = self.gpu.get(&cap.v[ai], 0, arm.k_take * row)?;
                (kf, vf)
            } else {
                (Vec::new(), Vec::new())
            };
            ks.push(kf.into_iter().map(|x| f16::from_f32(x).to_bits()).collect());
            vs.push(vf.into_iter().map(|x| f16::from_f32(x).to_bits()).collect());
        }
        let mut qs = Vec::with_capacity(sample_len);
        for si in 0..sample_len {
            let qf: Vec<f32> = if arm.q_take > 0 {
                let cap = self.kvmem.as_ref().unwrap().cap.as_ref().unwrap();
                self.gpu.get(&cap.q[si], 0, arm.q_take * nh * hd)?
            } else {
                Vec::new()
            };
            qs.push(qf);
        }
        Ok((ks, vs, qs, arm))
    }

    /// Records the history prefix of a normal (non-overflow) prompt into the workspace, reading the KV rows the
    /// prompt just wrote. Never fails the request: KVMem is an optimization for later overflow requests.
    pub(super) fn kvmem_record_normal(&mut self, tokens: &[u32], keep: usize) {
        if !self.kvmem_f16_cache() || self.kvmem.is_none() || keep == 0 || keep > tokens.len() || self.rope_offset != 0 || self.mrope || self.windowed(self.cur) {
            return;
        }
        let hist = &tokens[..keep];
        let res = (|| -> anyhow::Result<()> {
            let owner = self.owner;
            let (ws, matched) = { self.kvmem.as_mut().unwrap().mgr.match_workspace(owner, hist)? };
            if matched < keep {
                let (k, v) = self.kvmem_read_rows(matched, keep)?;
                let st = self.kvmem.as_mut().unwrap();
                st.mgr.append(ws, &hist[matched..], &k, &v)?;
            }
            let st = self.kvmem.as_mut().unwrap();
            st.pending = Some(PendingTail { ws, tokens: tokens[keep..].to_vec(), row0: keep });
            Ok(())
        })();
        if let Err(e) = res {
            crate::detail!("kvmem: workspace record skipped: {e:#}");
        }
    }

    /// The exact saved prefix this overflow prompt continues (`--kvmem-prefix-cache`): the saved state and the KV rows
    /// `0..hit` must still be those of `tokens[..hit]`.
    fn kvmem_saved_prefix(&self, tokens: &[u32], q0: usize) -> Option<usize> {
        if !self.kvmem_f16_cache() { return None; }
        let hit = self.saved_ids.len();
        if hit == 0 || hit > q0 || self.saved_owner != self.owner || self.saved_pos != hit { return None; }
        if self.rope_offset != 0 || self.mrope || self.windowed(self.cur) { return None; }
        if !tokens[..q0].starts_with(&self.saved_ids) { return None; }
        Some(hit)
    }

    /// Commits the prompt tail and the reply tokens the model actually fed into the KV cache into the workspace, so the
    /// next request continues the whole conversation without re-ingesting the reply. `decode` calls this after
    /// `keep_reply` with the kept reply tokens.
    pub fn kvmem_commit_tail(&mut self, reply: &[u32]) -> anyhow::Result<()> {
        let Some(p) = self.kvmem.as_mut().and_then(|k| k.pending.take()) else { return Ok(()); };
        if !self.kvmem_f16_cache() || self.rope_offset != 0 || self.mrope || self.windowed(self.cur) { return Ok(()); }
        let written = self.pos.saturating_sub(p.row0 + p.tokens.len()).min(reply.len());
        let total = p.tokens.len() + written;
        if total == 0 { return Ok(()); }
        ensure!(p.row0 + total <= self.kv_rows(), "kvmem tail: rows {}..{} outside the {}-row KV cache", p.row0, p.row0 + total, self.kv_rows());
        let (k, v) = self.kvmem_read_rows(p.row0, p.row0 + total)?;
        let mut toks = p.tokens;
        toks.extend_from_slice(&reply[..written]);
        let st = self.kvmem.as_mut().unwrap();
        st.mgr.append(p.ws, &toks, &k, &v)?;
        Ok(())
    }

    /// The KVMem overflow path for `prefill_cached`: ingests the history `tokens[..q0]` (`q0 = keep`, else the last
    /// token), plans and installs a compact view, restores the state saved at `q0` and replays `tokens[q0..]`.
    /// Returns the logits and the number of view tokens reported as reused.
    pub(super) fn kvmem_prefill_cached(&mut self, tokens: &[u32], sys: usize, keep: usize, between: &mut dyn FnMut(&mut Self) -> anyhow::Result<()>)
        -> anyhow::Result<(Vec<f32>, usize)> {
        ensure!(sys <= keep && keep < tokens.len(), "kvmem: sys {sys}, keep {keep} of {} tokens", tokens.len());
        let (cfg, geom, sample) = {
            let k = self.kvmem.as_ref().context("kvmem not enabled")?;
            (k.mgr.config().clone(), k.geom.clone(), k.mgr.sample().to_vec())
        };
        let n = tokens.len();
        let q0 = if keep > 0 { keep } else { n - 1 };
        ensure!(q0 > 0 && q0 <= cfg.workspace_tokens, "kvmem: history {q0} tokens outside --kvmem-workspace {}", cfg.workspace_tokens);
        ensure!(self.rope_offset == 0 && !self.mrope, "kvmem: only text prompts are supported");
        // Spark is pure attention with RoPE baked into the cached K rows: the sliding history ingest moves rows down
        // without re-roping them, so its history has to fit --ctx (raise --ctx; q8 KV is ~72 KB/token for Spark).
        ensure!(!self.m.cfg.spark() || q0 <= self.ctx,
            "Spark history of {q0} tokens exceeds --ctx {} (the sliding ingest would leave moved K rows rotated at their old positions; raise --ctx)", self.ctx);
        let row = geom.row_elems();
        let n_attn = geom.n_attn;

        // 1. Workspace match on the history tokens.
        let t_ingest = Instant::now();
        let (ws, matched) = { let k = self.kvmem.as_mut().unwrap(); k.mgr.match_workspace(self.owner, &tokens[..q0])? };

        // 2. Ingest the history. With `--kvmem-prefix-cache` an overflow prompt that continues the exact saved state
        // keeps its KV rows `0..start` and only prefills the new suffix; otherwise the slot is reset and the history is
        // prefilled in chunks. Once the cache is full the oldest rows slide out (rows are shifted down, positions stay
        // row indices); the recurrent state still runs over the whole history.
        let start = if cfg.prefix_cache { self.kvmem_saved_prefix(tokens, q0).unwrap_or(0) } else { 0 };
        let chunk = self.pf_chunk().max(1).min(self.ctx.max(1));
        if start > 0 {
            self.restore_state()?;
            ensure!(self.pos == start, "kvmem: restored pos {} instead of saved prefix {start}", self.pos);
            self.kv_need(self.cur, self.ctx)?;
            ensure!(!self.windowed(self.cur), "kvmem: the restored slot has a sliding window");
            ensure!(self.kv_rows() >= start, "kvmem: KV cache of {} rows cannot hold the saved prefix {start}", self.kv_rows());
        } else {
            self.reset()?;
            self.kv_need(self.cur, self.ctx)?;
            ensure!(self.kv_rows() >= chunk.min(q0), "kvmem: KV cache of {} rows cannot hold a chunk of {chunk} tokens", self.kv_rows());
            ensure!(!self.windowed(self.cur), "kvmem: the slot already has a sliding window");
        }
        let mut raw_k: RawLayers = vec![Vec::new(); n_attn];
        let mut raw_v: RawLayers = vec![Vec::new(); n_attn];
        let qwin = QUERY_TOKENS.min(q0);
        let tail_start = q0 - qwin;
        let nh = self.m.cfg.n_head;
        let nkv = geom.nkv;
        let hd = geom.head_dim;
        // Real raw Q (after QK-norm) for the Mean-K query ring when the GQA heads divide evenly and no saved-prefix
        // rows inside the tail would lack a captured Q (then fall back to the raw K proxy for the tail).
        let use_raw_q = nh.is_multiple_of(nkv) && start <= tail_start;
        let mut tail_q: Vec<Vec<f32>> = vec![Vec::new(); sample.len()];
        if start > 0 {
            // The saved prefix's KV rows still hold tokens[..start] (f16 inverse-RoPE read).
            if matched < start {
                let (k, v) = self.kvmem_read_rows(matched, start)?;
                for ai in 0..n_attn {
                    raw_k[ai].extend_from_slice(&k[ai]);
                    raw_v[ai].extend_from_slice(&v[ai]);
                }
            }
            if !use_raw_q && start > tail_start {
                let (k, _) = self.kvmem_read_rows(tail_start, start)?;
                push_tail_q(&mut tail_q, &k, &sample, 0, start - tail_start, row, qwin);
            }
        }
        self.kvmem_ensure_capture()?;
        // PLE models (qwen4exp): prefetch the n-gram table rows of the history while the chunks run, as
        // `prefill_with` does; without it each chunk's `ple_batch` faults its rows synchronously from the model file.
        let ple_pre = (self.ple_ring.is_some() && std::env::var("STRATA_PLE_AHEAD").map_or(true, |v| v != "0")).then(|| {
            let pre = crate::weights::Prefetch::start();
            for rs in self.m.ple_page_batches(self.ple_prev, &tokens[start..q0]) {
                if rs.is_empty() { break; }
                pre.send(rs);
            }
            pre
        });
        let mut p = start;
        while p < q0 {
            let end = (p + chunk).min(q0);
            let ch = &tokens[p..end];
            if self.pos + ch.len() > self.ctx {
                let need = self.pos + ch.len() - self.ctx;
                let d = need.next_multiple_of(128).min(self.pos);
                ensure!(d > 0, "kvmem: a chunk of {} tokens does not fit --ctx {}", ch.len(), self.ctx);
                self.kv_shift(self.cur, d, self.pos)?;
                self.pos -= d;
                self.gpu.graph_clear()?;
            }
            self.kv_room(ch.len())?;
            let cap_from = matched.min(tail_start).max(p);
            let k_skip = cap_from - p;
            let k_take = end.saturating_sub(cap_from);
            let q_from = tail_start.max(p);
            let q_skip = q_from - p;
            let q_take = if use_raw_q { end.saturating_sub(q_from) } else { 0 };
            let armed = k_take > 0 || q_take > 0;
            if armed {
                self.kvmem.as_mut().unwrap().arm = Some(CaptureArm { k_skip, k_take, q_skip, q_take });
            }
            let r = self.prefill_chunk_to(ch, None, None, None);
            if let Err(e) = r {
                if let Some(k) = self.kvmem.as_mut() { k.arm = None; }
                return Err(e);
            }
            if armed {
                let (k, v, qraw, _) = self.kvmem_take_capture()?;
                if k_take > 0 {
                    let raw_off = matched.saturating_sub(cap_from) * row;
                    let raw_end = (end - cap_from) * row;
                    if raw_off < raw_end {
                        for ai in 0..n_attn {
                            raw_k[ai].extend_from_slice(&k[ai][raw_off..raw_end]);
                            raw_v[ai].extend_from_slice(&v[ai][raw_off..raw_end]);
                        }
                    }
                    if !use_raw_q {
                        let toff = tail_start.saturating_sub(cap_from);
                        push_tail_q(&mut tail_q, &k, &sample, toff, k_take, row, qwin);
                    }
                }
                if q_take > 0 {
                    push_tail_q_raw(&mut tail_q, &qraw, nh, nkv, hd, qwin);
                }
            }
            p = end;
        }
        drop(ple_pre);
        self.save_state()?;
        if !self.kv_cap.is_empty() {
            self.kv_win[self.cur] = 0;
            self.kv_drop[self.cur] = 0;
        }
        self.gpu.graph_clear()?;
        if matched < q0 {
            let st = self.kvmem.as_mut().unwrap();
            st.mgr.append(ws, &tokens[matched..q0], &raw_k, &raw_v)?;
        }
        let ingest_ms = t_ingest.elapsed().as_secs_f64() * 1e3;

        // 3. Plan the execution view (raw K of the tail history tokens as the query proxy). The sink target is at
        // least the system prefix so a long system/tools block is never dropped from the view.
        let q_tokens = tail_q.first().map_or(0, |d| d.len() / row);
        let query = QueryVectors::new(tail_q, q_tokens);
        let q_len = n - q0;
        let sink = cfg.sink_tokens.max(sys.min(cfg.budget_tokens));
        let t_plan = Instant::now();
        let plan = { let st = self.kvmem.as_mut().unwrap(); st.mgr.plan_with_sink(ws, &query, q_len, self.ctx, sink)? };
        let retrieve_ms = t_plan.elapsed().as_secs_f64() * 1e3;
        ensure!(plan.view_tokens > 0, "kvmem: the view budget leaves no room for history (max view {}, query {q_len}, gen {})",
            plan.max_view_tokens, cfg.gen_budget);

        // 4. Stage the view into pinned host memory (gather the f16 blocks directly, no intermediate Vec).
        let t_asm = Instant::now();
        let staged = {
            let gpu = &*self.gpu;
            let st = self.kvmem.as_mut().unwrap();
            st.dev.stage_plan(gpu, &plan, &geom)?
        };
        let assemble_ms = t_asm.elapsed().as_secs_f64() * 1e3;

        // 5. Make room in the slot's KV cache, install the view at rows 0..V, restore the history state and set pos = V.
        self.kv_need(self.cur, self.ctx)?;
        ensure!(self.kv_rows() >= plan.view_tokens + q_len, "kvmem: KV cache of {} rows cannot hold view {} + query {q_len}",
            self.kv_rows(), plan.view_tokens);
        let caches: Vec<(u64, u64)> = {
            let st = self.kvmem.as_ref().unwrap();
            st.attn_layers.iter().map(|&li| match &self.layers[li].mixer {
                Mixer::Attn { kc, vc, .. } => (kc[self.cur].addr(), vc[self.cur].addr()),
                _ => unreachable!(),
            }).collect()
        };
        // Each attention layer is re-roped with its own pair at the compact view positions (Spark's SWA and full
        // layers differ: head_dim/10000 vs n_rot/rope_base).
        let ropes: Vec<(usize, f32)> = self.kvmem.as_ref().unwrap().attn_layers.iter().map(|&li| {
            if self.m.cfg.rope_layer.get(li).copied().unwrap_or(true) { self.m.cfg.layer_rope(li) } else { (0, self.m.cfg.rope_base) }
        }).collect();
        self.gpu.put(&[0i32, 0], &self.step_buf, 0)?;
        let t_inst = Instant::now();
        {
            let gpu = &*self.gpu;
            let step = self.step_buf.addr();
            let st = self.kvmem.as_mut().unwrap();
            st.dev.install_staged(gpu, &staged, &caches, &ropes, step)?;
        }
        let install_ms = t_inst.elapsed().as_secs_f64() * 1e3;
        let pinned_staging = self.kvmem.as_ref().unwrap().dev.pinned();
        self.restore_state()?;
        self.pos = plan.view_tokens;
        // The view reorders/compacts the attention history, so its positions no longer match the QSA indexer's pooled
        // keys: from the query replay through decode the attention layers run dense over the compact view (the query
        // itself is still prefilled with the full-history DeltaNet/PLE state restored above).
        self.kvmem_dense_qsa = true;
        self.saved_ids.clear();
        self.saved_owner = 0;
        self.sys = None;
        self.reply_base.clear();
        self.reply_mark = 0;
        self.reply_kept = false;

        // 6. Replay the query tokens on top of the view.
        let t_rep = Instant::now();
        crate::term::reused(plan.view_tokens);
        let logits = self.prefill_with(&tokens[q0..], between)?;
        let replay_ms = t_rep.elapsed().as_secs_f64() * 1e3;

        let stats = self.kvmem.as_ref().unwrap().mgr.stats();
        let ws_tokens = self.kvmem.as_ref().unwrap().mgr.workspace_tokens(ws).map_or(0, |t| t.len());
        let report = KvMemReport {
            workspace_tokens: ws_tokens,
            blocks_total: stats.sealed_blocks + stats.tail_blocks,
            blocks_selected: plan.blocks.len(),
            sink_tokens: plan.sink_tokens,
            recent_tokens: plan.recent_tokens,
            selected_tokens: plan.selected_tokens,
            view_tokens: plan.view_tokens,
            query_tokens: q_len,
            prompt_tokens: n,
            reused_workspace_tokens: matched,
            reused_prefix_tokens: start,
            ingest_ms,
            retrieve_ms,
            assemble_ms,
            install_ms,
            replay_ms,
            fallback: false,
        };
        if trace_on() {
            let top = plan.candidate_scores.first().map_or("none".to_string(), |(i, s)| format!("{i}:{s:.4}"));
            let keys: Vec<u32> = plan.blocks.iter().map(|b| b.key.1).collect();
            crate::say!("kvmem trace: prompt {n} (history {q0} + query {q_len}), workspace {ws} matched {matched} prefix {start}, view {} ({} blocks: sink {}, recent {}, selected {}), blocks {keys:?}, top score {top}, ingest {ingest_ms:.1} ms, retrieve {retrieve_ms:.1} ms, assemble {assemble_ms:.1} ms, install {install_ms:.1} ms, replay {replay_ms:.1} ms, pinned staging {pinned_staging}",
                plan.view_tokens, plan.blocks.len(), plan.sink_tokens, plan.recent_tokens, plan.selected_tokens);
        }
        let st = self.kvmem.as_mut().unwrap();
        st.requests += 1;
        st.pending = Some(PendingTail { ws, tokens: tokens[q0..].to_vec(), row0: plan.view_tokens });
        st.last = Some(report);
        // n-gram drafting reads the accepted token history: prime it with the full prompt like the normal path does
        // (the draft/verify steps then append their accepted tokens themselves).
        if let Some(ng) = self.ngram.as_mut() { ng.begin(tokens); }
        Ok((logits, plan.view_tokens))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops;
    use crate::gguf::Gguf;
    use crate::model::Model;
    use crate::kvmem::LayerSample;

    fn tiny_cfg() -> KvMemConfig {
        KvMemConfig {
            enabled: true,
            block_tokens: 8,
            budget_tokens: 24,
            gen_budget: 8,
            sink_tokens: 8,
            recent_tokens: 8,
            layers: LayerSample::All,
            workspace_tokens: 512,
            cpu_bytes: 64 << 20,
            max_workspaces: 4,
            always: false,
            prefix_cache: false,
            nvme_bytes: 0,
            nvme_dir: None,
        }
    }

    /// The KVMem overflow path on a tiny dense model: a prompt beyond the view budget is ingested, planned,
    /// installed and replayed, both when the history fits `--ctx` and when it rolls past it.
    fn run_overflow_test(kind: Option<&str>) {
        let tag = kind.unwrap_or("default");
        let dir = std::env::temp_dir().join(format!("strata_kvmem_overflow_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");
        crate::testutil::make_qwen3(&path, 0);
        let gg = Gguf::open(&path).unwrap();
        let m = Model::load(&gg).unwrap();
        let Ok(bk) = crate::backend::open(kind, 0) else {
            eprintln!("SKIP: no backend {kind:?}");
            std::fs::remove_dir_all(&dir).ok();
            return;
        };
        let ctx = 96usize;
        let mut gm = GpuModel::load(&m, bk, ctx, 32, 0, 0).unwrap();
        let row = m.cfg.n_head_kv * m.cfg.head_dim;
        if gm.gpu.kv_words(ctx * row, m.cfg.head_dim) != ctx * row || gm.gpu.kv_words_v(ctx * row, m.cfg.head_dim) != ctx * row {
            eprintln!("SKIP: KV cache is not f16");
            std::fs::remove_dir_all(&dir).ok();
            return;
        }
        gm.enable_kvmem(tiny_cfg()).unwrap();
        assert!(gm.kvmem_enabled());

        // History fits --ctx (47 tokens): 3 blocks of 8 fill the 24-token view, 1 query token is replayed.
        let ids: Vec<u32> = (0..48).map(|i| (i % 7 + 1) as u32).collect();
        let (logits, reused) = gm.prefill_cached(&ids, 0, ids.len() - 1).unwrap();
        assert_eq!(logits.len(), m.cfg.n_vocab);
        assert!(logits.iter().all(|v| v.is_finite()));
        // Recent (tail 7 + block 4) + sink (block 0) = 23 tokens; no whole 8-token block fits the 1 token left.
        assert_eq!(reused, 23);
        let rep = gm.kvmem_report().unwrap();
        assert!(!rep.fallback);
        assert_eq!(rep.view_tokens, 23);
        assert_eq!(rep.prompt_tokens, 48);
        assert_eq!(rep.workspace_tokens, 47);
        assert_eq!(gm.kvmem_stats().unwrap().sealed_blocks, 5);

        // History longer than --ctx (149 tokens): the ingest slides rows out, the view still fits and replays.
        let ids2: Vec<u32> = (0..150).map(|i| ((i * 3 + 2) % 7 + 1) as u32).collect();
        let (logits2, reused2) = gm.prefill_cached(&ids2, 0, ids2.len() - 1).unwrap();
        assert_eq!(logits2.len(), m.cfg.n_vocab);
        assert!(logits2.iter().all(|v| v.is_finite()));
        // Recent (tail 5 + block 17) + sink (block 0) = 21 tokens; the remaining 3 tokens fit no whole block.
        assert_eq!(reused2, 21);
        let rep2 = gm.kvmem_report().unwrap();
        assert!(!rep2.fallback);
        assert_eq!(rep2.workspace_tokens, 149);

        // Reply tokens fed after the prompt are committed into the workspace (`kvmem_commit_tail`), so the next
        // request continues from the whole previous conversation.
        gm.prefill_with(&[3, 4, 5], &mut |_| Ok(())).unwrap();
        gm.kvmem_commit_tail(&[3, 4, 5]).unwrap();
        let mut next = ids2.clone();
        next.extend([3, 4, 5]);
        next.extend((0..9).map(|i| (i % 7 + 1) as u32));
        let keep = next.len() - 1;
        let (logits3, _) = gm.prefill_cached(&next, 0, keep).unwrap();
        assert!(logits3.iter().all(|v| v.is_finite()));
        let rep3 = gm.kvmem_report().unwrap();
        assert!(!rep3.fallback);
        assert_eq!(rep3.reused_workspace_tokens, 149 + 1 + 3, "workspace should hold prompt tail + reply");
        assert_eq!(rep3.workspace_tokens, keep);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn overflow_prefill_runs_on_a_tiny_model() { run_overflow_test(Some("cuda")); }

    /// The KVMem overflow path primes the n-gram drafter with the whole prompt (`ng.begin(tokens)`), so n-gram
    /// speculation drafts against the real history instead of an empty one.
    #[test]
    fn overflow_prefill_primes_ngram_history() {
        let dir = std::env::temp_dir().join(format!("strata_kvmem_ngram_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");
        crate::testutil::make_qwen3(&path, 0);
        let gg = Gguf::open(&path).unwrap();
        let m = Model::load(&gg).unwrap();
        let Ok(bk) = crate::backend::open(Some("cuda"), 0) else {
            eprintln!("SKIP: no CUDA backend");
            std::fs::remove_dir_all(&dir).ok();
            return;
        };
        let mut gm = GpuModel::load(&m, bk, 96, 32, 0, 0).unwrap();
        gm.enable_kvmem(tiny_cfg()).unwrap();
        let cfg = crate::ngram::NgramConfig {
            types: vec![crate::ngram::SpecType::NgramSimple, crate::ngram::SpecType::NgramMod],
            draft_max: 4,
            ..Default::default()
        };
        gm.ngram = Some(crate::ngram::NgramDrafter::new(cfg, None).unwrap());
        let ids: Vec<u32> = (0..48).map(|i| (i % 7 + 1) as u32).collect();
        let (logits, reused) = gm.prefill_cached(&ids, 0, ids.len() - 1).unwrap();
        assert_eq!(logits.len(), m.cfg.n_vocab);
        assert_eq!(reused, 23);
        assert!(!gm.kvmem_report().unwrap().fallback);
        assert_eq!(gm.ngram.as_ref().unwrap().history, ids, "the drafter must see the whole prompt");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn overflow_prefill_runs_on_vulkan_tiny_model() { run_overflow_test(Some("vulkan")); }

    /// Quantized symmetric KV caches (q8 / q4) work through the raw capture path: the history ingest no longer reads
    /// the cache rows back, and the view kernel stores into the quantized cache.
    #[test]
    fn overflow_prefill_runs_with_quantized_kv_cache() {
        let dir = std::env::temp_dir().join(format!("strata_kvmem_qkv_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");
        crate::testutil::make_qwen3(&path, 0);
        let gg = Gguf::open(&path).unwrap();
        let m = Model::load(&gg).unwrap();
        for mode in [1u32, 2u32] {
            let Ok(gpu) = crate::cuda::Gpu::with_kv_modes(0, mode, mode) else {
                eprintln!("SKIP: no CUDA backend");
                break;
            };
            let ctx = 96usize;
            let mut gm = GpuModel::load(&m, Box::new(gpu), ctx, 32, 0, 0).unwrap();
            gm.enable_kvmem(tiny_cfg()).unwrap();
            assert!(!gm.kvmem_f16_cache());
            let ids: Vec<u32> = (0..48).map(|i| (i % 7 + 1) as u32).collect();
            let (logits, reused) = gm.prefill_cached(&ids, 0, ids.len() - 1).unwrap();
            assert_eq!(logits.len(), m.cfg.n_vocab);
            assert!(logits.iter().all(|v| v.is_finite()), "mode {mode}");
            assert_eq!(reused, 23);
            let rep = gm.kvmem_report().unwrap();
            assert!(!rep.fallback, "mode {mode} fell back");
            assert_eq!(rep.workspace_tokens, 47);
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// `--kvmem-prefix-cache`: an overflow prompt continuing the saved state keeps its exact KV rows and only prefills
    /// the new suffix.
    #[test]
    fn prefix_cache_reuses_saved_state_on_overflow() {
        let dir = std::env::temp_dir().join(format!("strata_kvmem_prefix_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");
        crate::testutil::make_qwen3(&path, 0);
        let gg = Gguf::open(&path).unwrap();
        let m = Model::load(&gg).unwrap();
        let Ok(bk) = crate::backend::open(Some("cuda"), 0) else {
            eprintln!("SKIP: no CUDA backend");
            std::fs::remove_dir_all(&dir).ok();
            return;
        };
        let ctx = 96usize;
        let mut gm = GpuModel::load(&m, bk, ctx, 32, 0, 0).unwrap();
        let row = m.cfg.n_head_kv * m.cfg.head_dim;
        if gm.gpu.kv_words(ctx * row, m.cfg.head_dim) != ctx * row || gm.gpu.kv_words_v(ctx * row, m.cfg.head_dim) != ctx * row {
            eprintln!("SKIP: KV cache is not f16");
            std::fs::remove_dir_all(&dir).ok();
            return;
        }
        let mut cfg = tiny_cfg();
        cfg.prefix_cache = true;
        gm.enable_kvmem(cfg).unwrap();
        // A short prompt within the view budget runs the normal path and saves the state at its history end.
        let short: Vec<u32> = (0..16).map(|i| (i % 7 + 1) as u32).collect();
        let (logits, reused) = gm.prefill_cached(&short, 0, short.len() - 1).unwrap();
        assert_eq!(reused, 0);
        assert!(logits.iter().all(|v| v.is_finite()));
        gm.prefill_with(&[4, 5], &mut |_| Ok(())).unwrap();
        gm.kvmem_commit_tail(&[4, 5]).unwrap();
        // An overflow prompt continuing it reuses the saved 15-token state instead of prefilling from 0.
        let mut long = short.clone();
        long.extend([4, 5]);
        long.extend((0..30).map(|i| ((i * 3 + 1) % 7 + 1) as u32));
        let keep = long.len() - 1;
        let (logits2, _) = gm.prefill_cached(&long, 0, keep).unwrap();
        assert!(logits2.iter().all(|v| v.is_finite()));
        let rep = gm.kvmem_report().unwrap();
        assert!(!rep.fallback);
        assert_eq!(rep.reused_prefix_tokens, short.len() - 1);
        assert_eq!(rep.reused_workspace_tokens, short.len() + 2);
        assert_eq!(rep.workspace_tokens, keep);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn inv_rope_round_trips_f16_rows() {
        let (nkv, hd, n_rot, base) = (2usize, 32usize, 16usize, 1e6f32);
        let row_elems = nkv * hd;
        for pos in [0usize, 1, 7, 513, 4096] {
            let mut raw = vec![0f32; row_elems];
            for (j, v) in raw.iter_mut().enumerate() {
                *v = ((j as f32 * 0.37 + pos as f32 * 0.11).sin()) * 1.7;
            }
            // The cache stores the forward-RoPE'd f16 values; inverting them gives back the raw f16 row.
            let mut roped = raw.clone();
            for h in 0..nkv {
                ops::rope_neox(&mut roped[h * hd..(h + 1) * hd], n_rot, pos, base);
            }
            let mut bits: Vec<u16> = roped.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
            inv_rope_neox_row(&mut bits, nkv, hd, n_rot, pos, base);
            let got: Vec<f32> = bits.iter().map(|&u| f16::from_bits(u).to_f32()).collect();
            for (j, (&g, &r)) in got.iter().zip(&raw).enumerate() {
                let want = f16::from_f32(r).to_f32();
                assert!((g - want).abs() <= 2e-3 * (1.0 + want.abs()), "pos {pos} elem {j}: {g} vs {want}");
            }
        }
    }

    /// A KVMem view skips the QSA indexer (`qsa_bufs` is `None`) and `reset` returns to the model's native attention.
    #[test]
    fn dense_view_flag_skips_qsa_and_reset_clears_it() {
        let dir = std::env::temp_dir().join(format!("strata_kvmem_dense_qsa_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");
        crate::testutil::make_qwen3(&path, 0);
        let gg = Gguf::open(&path).unwrap();
        let m = Model::load(&gg).unwrap();
        let Ok(bk) = crate::backend::open(Some("cuda"), 0) else {
            eprintln!("SKIP: no CUDA backend");
            std::fs::remove_dir_all(&dir).ok();
            return;
        };
        let mut gm = GpuModel::load(&m, bk, 64, 32, 0, 0).unwrap();
        gm.enable_kvmem(tiny_cfg()).unwrap();
        assert!(gm.qsa_bufs().is_none(), "a non-QSA model has no indexer scratch");
        gm.qsa = Some(crate::gpu_model::QsaBufs {
            ring: vec![gm.gpu.zeros::<f32>(1).unwrap()],
            saved: vec![gm.gpu.zeros::<f32>(1).unwrap()],
            score: gm.gpu.zeros::<f32>(1).unwrap(),
            sel: gm.gpu.zeros::<i32>(1).unwrap(),
            mask: gm.gpu.zeros::<u32>(1).unwrap(),
            top: 1, nbs: 1, sst: 1, mw: 1,
        });
        assert!(gm.qsa_bufs().is_some());
        gm.kvmem_dense_qsa = true;
        assert!(gm.qsa_bufs().is_none(), "a KVMem view skips QSA sparse selection");
        assert!(!gm.qsa_par(64));
        gm.reset().unwrap();
        assert!(!gm.kvmem_dense_qsa, "reset returns to native attention");
        assert!(gm.qsa_bufs().is_some());
        std::fs::remove_dir_all(&dir).ok();
    }
}
