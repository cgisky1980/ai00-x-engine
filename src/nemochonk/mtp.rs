//! NemoChonk MTP draft head (`mtp-NemoChonk-*.gguf`, `nemochonk.nextn_predict_layers = 1`): the nextn block alone
//! (`blk.<n_layer>` attention + MoE layer, `nextn.eh_proj` / norms, the shared token embedding and output head).
//! The draft layer reuses the trunk's attention and MoE (including CPU experts for MXFP4 on CUDA) and keeps its own
//! K/V cache, one row per position with the row hidden paired with the previous position's target hidden state
//! (mirrors llama.cpp's `process` / `draft` for an MTP context).
use super::forward::{Ffn, Kv, Mixer, NemoModel, Packs, Snapshot, load, vec_f32};
use super::NemoConfig;
use crate::deepseek::ops::rms_norm_w;
use crate::gguf::Gguf;
use anyhow::{Context, Result, ensure};

/// One attention + MoE draft block (`blk.<n_layer>`).
pub struct NemoDraft<'a> {
    cfg: NemoConfig,
    tok_embd: crate::deepseek::mat::Mat<'a>,
    out_w: crate::deepseek::mat::Mat<'a>,
    eh_proj: crate::deepseek::mat::Mat<'a>,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    pre_norm: Vec<f32>,
    shared_head_norm: Vec<f32>,
    mixer: Mixer<'a>,
    ffn: Ffn<'a>,
    kv: Kv,
    /// Rows of the draft cache written so far (`kv` holds exactly this many positions).
    pub pos: usize,
}

impl<'a> NemoDraft<'a> {
    pub fn new(g: &'a Gguf) -> Result<Self> {
        let cfg = NemoConfig::from_gguf(g).context("NemoChonk MTP head metadata")?;
        let il = cfg.n_layer;
        ensure!(g.tensors.contains_key(&format!("blk.{il}.nextn.eh_proj.weight")) && !g.tensors.contains_key("blk.0.attn_norm.weight"),
            "{} is not a standalone NemoChonk MTP head", "draft");
        let t = |n: &str| format!("blk.{il}.{n}");
        let packs = std::cell::RefCell::new(Packs::default());
        let m = |n: &str| load(g, &t(n), &packs);
        let mixer = Mixer::Attn {
            q: m("attn_q.weight")?, k: m("attn_k.weight")?, v: m("attn_v.weight")?, o: m("attn_output.weight")?,
            idx_k: m("indexer.attn_k.weight")?, idx_q: m("indexer.attn_q_b.weight")?, idx_w: m("indexer.proj.weight")?,
            q_norm: (vec_f32(g, &t("indexer.q_norm.weight"))?, vec_f32(g, &t("indexer.q_norm.bias"))?),
            k_norm: (vec_f32(g, &t("indexer.k_norm.weight"))?, vec_f32(g, &t("indexer.k_norm.bias"))?),
        };
        let ffn = Ffn::Moe {
            read_route: vec![], pre_norm: vec![],
            gate_inp: m("ffn_gate_inp.weight")?, bias: vec_f32(g, &t("exp_probs_b.bias"))?,
            lat_down: m("ffn_latent_down.weight")?, lat_up: m("ffn_latent_up.weight")?, routed_norm: vec_f32(g, &t("ffn_routed_norm.weight"))?,
            up_exps: m("ffn_up_exps.weight")?, down_exps: m("ffn_down_exps.weight")?,
            up_sh: m("ffn_up_shexp.weight")?, down_sh: m("ffn_down_shexp.weight")?,
        };
        let out_w = load(g, "output.weight", &packs)?;
        Ok(NemoDraft {
            tok_embd: crate::deepseek::mat::Mat::load_host(g, "token_embd.weight")?,
            out_w,
            eh_proj: load(g, &t("nextn.eh_proj.weight"), &packs)?,
            enorm: vec_f32(g, &t("nextn.enorm.weight"))?, hnorm: vec_f32(g, &t("nextn.hnorm.weight"))?,
            attn_norm: vec_f32(g, &t("attn_norm.weight"))?, ffn_norm: vec_f32(g, &t("ffn_norm.weight"))?,
            pre_norm: vec_f32(g, &t("ffn_pre_exp_norm.weight")).unwrap_or_default(),
            shared_head_norm: vec_f32(g, &t("nextn.shared_head_norm.weight"))?,
            mixer, ffn, kv: Kv::default(), pos: 0, cfg,
        })
    }

    pub fn reset(&mut self) {
        self.kv = Kv::default();
        self.pos = 0;
    }

    /// Keep only the cache rows for positions `< pos`.
    pub fn truncate_to(&mut self, pos: usize) {
        let (h, i) = (self.cfg.head_dim, self.cfg.idx_dim);
        self.kv.k.truncate(pos * h);
        self.kv.v.truncate(pos * h);
        self.kv.idx.truncate(pos * i);
        self.kv.sparse = None;
        self.pos = pos;
    }

    /// Process `tokens` at positions `self.pos..self.pos + n`, each paired with the hidden row that predicted it.
    /// Returns the last token's final hidden (input of the next draft step) and, when `want_logits`, its argmax.
    pub fn run(&mut self, model: &NemoModel, tokens: &[u32], hiddens: &[Vec<f32>], want_logits: bool) -> Result<(Option<u32>, Vec<f32>)> {
        ensure!(!tokens.is_empty() && tokens.len() == hiddens.len(), "nemochonk draft: empty or mismatched batch");
        let cfg = &self.cfg;
        let n = cfg.n_embd;
        ensure!(self.pos == self.kv.k.len() / cfg.head_dim, "nemochonk draft: cache position mismatch");
        let xs: Vec<Vec<f32>> = tokens.iter().zip(hiddens).map(|(&t, h)| -> Result<Vec<f32>> {
            let mut e = vec![0f32; n];
            self.tok_embd.row_into(t as usize, &mut e);
            ensure!(h.len() == n, "nemochonk draft: hidden row width {} != {n}", h.len());
            let mut en = vec![0f32; n];
            rms_norm_w(&e, &self.enorm, cfg.eps, &mut en);
            let mut hn = vec![0f32; n];
            rms_norm_w(h, &self.hnorm, cfg.eps, &mut hn);
            let mut eh = Vec::with_capacity(2 * n);
            eh.extend_from_slice(&en);
            eh.extend_from_slice(&hn);
            let mut x = vec![0f32; n];
            self.eh_proj.matvec(&eh, &mut x);
            Ok(x)
        }).collect::<Result<Vec<_>>>()?;
        let curs: Vec<Vec<f32>> = xs.iter().map(|x| { let mut c = vec![0f32; n]; rms_norm_w(x, &self.attn_norm, cfg.eps, &mut c); c }).collect();
        let attn = model.attention_mixer(cfg.n_layer, &self.mixer, &curs, self.pos, &mut self.kv);
        let residual: Vec<Vec<f32>> = xs.iter().zip(&attn).map(|(x, a)| x.iter().zip(a).map(|(a, b)| a + b).collect()).collect();
        let ffn_in: Vec<Vec<f32>> = residual.iter().map(|r| { let mut c = vec![0f32; n]; rms_norm_w(r, &self.ffn_norm, cfg.eps, &mut c); c }).collect();
        let routed: Vec<Vec<f32>> = if self.pre_norm.is_empty() { ffn_in.clone() } else {
            xs.iter().map(|x| { let mut c = vec![0f32; n]; rms_norm_w(x, &self.pre_norm, cfg.eps, &mut c); c }).collect()
        };
        let moe = model.moe_ffn(cfg.n_layer, &self.ffn, &ffn_in, &routed);
        let mut last = vec![];
        for (r, m) in residual.iter().zip(&moe) {
            let out: Vec<f32> = r.iter().zip(m).map(|(a, b)| a + b).collect();
            let mut f = vec![0f32; n];
            rms_norm_w(&out, &self.shared_head_norm, cfg.eps, &mut f);
            last = f;
        }
        self.pos += tokens.len();
        let arg = if want_logits {
            let mut logits = vec![0f32; self.out_w.rows];
            self.out_w.matvec(&last, &mut logits);
            Some(crate::ops::argmax(&logits) as u32)
        } else { None };
        Ok((arg, last))
    }
}

/// Speculative decode state for one serving session (draft cache + the target hidden rows and pending drafts).
pub struct NemoSpec<'a> {
    pub draft: NemoDraft<'a>,
    /// Maximum draft tokens per verification round (`--mtp N`, 1..=8).
    pub k: usize,
    /// Target hidden rows kept for the accepted prefix: row r is the hidden after token r of the kept batch.
    pub hidden_rows: Vec<Vec<f32>>,
    /// Index of the hidden row that predicts the next token to feed (always `hidden_rows.len() - 1`).
    pub row: usize,
    /// Accepted drafts not yet written into the draft cache with their true target hidden rows.
    pub pend: Vec<u32>,
    /// Draft cache rows synced with the target state.
    pub draft_pos: usize,
    /// Set when a request ran without the draft (grammar / forced tool / phased temperature), so the cache is stale.
    pub dirty: bool,
    /// Drafts made / accepted in the current request (for stats).
    pub proposed: usize,
    pub accepted: usize,
}

/// Result of a speculative proposal + target verification batch.
pub struct Verify {
    /// `[t, drafts...]`.
    pub toks: Vec<u32>,
    /// Target logits of every row: row i predicts the token after `toks[i]`.
    pub logits: Vec<Vec<f32>>,
    /// Target hidden row of every token (`toks[i]`), post head-read / out-norm.
    pub hidden: Vec<Vec<f32>>,
    snap: Snapshot,
}

impl<'a> NemoSpec<'a> {
    pub fn new(draft: NemoDraft<'a>, k: usize) -> Self {
        NemoSpec { draft, k: k.max(1), hidden_rows: vec![], row: 0, pend: vec![], draft_pos: 0, dirty: false, proposed: 0, accepted: 0 }
    }

    pub fn reset_draft(&mut self) {
        self.draft.reset();
        self.draft_pos = 0;
        self.hidden_rows.clear();
        self.row = 0;
        self.pend.clear();
        self.dirty = false;
        self.proposed = 0;
        self.accepted = 0;
    }

    /// A fresh prompt: drop the draft cache and fill it over `ids` with shifted target hidden rows (`hidden_rows[i]` is
    /// the hidden after `ids[i]`; the first token pairs with zeros like llama.cpp's initial pending hidden).
    pub fn prime_fresh(&mut self, m: &NemoModel, ids: &[u32], hidden_rows: &[Vec<f32>], zero_hidden: &[f32]) -> Result<()> {
        ensure!(!ids.is_empty() && ids.len() == hidden_rows.len(), "nemochonk draft: prompt rows");
        self.reset_draft();
        for (at, chunk) in ids.chunks(64).enumerate() {
            let start = at * 64;
            let hs: Vec<Vec<f32>> = (0..chunk.len()).map(|j| if start + j == 0 { zero_hidden.to_vec() } else { hidden_rows[start + j - 1].clone() }).collect();
            self.draft.run(m, chunk, &hs, false)?;
        }
        self.draft_pos = ids.len();
        self.hidden_rows = hidden_rows.last().cloned().into_iter().collect();
        self.row = 0;
        self.pend.clear();
        self.dirty = false;
        self.proposed = 0;
        self.accepted = 0;
        Ok(())
    }

    /// An extended prompt: keep the draft cache rows `< keep`, then fill the suffix tokens with shifted target hidden
    /// rows (`prev_hidden` is the hidden after the token at `keep - 1`, i.e. `m.last_hidden`).
    pub fn prime_suffix(&mut self, m: &NemoModel, suffix: &[u32], hidden_rows: &[Vec<f32>], keep: usize, prev_hidden: &[f32]) -> Result<()> {
        ensure!(!suffix.is_empty() && suffix.len() == hidden_rows.len(), "nemochonk draft: suffix rows");
        ensure!(self.draft_pos >= keep, "nemochonk draft: cache behind prompt");
        self.draft.truncate_to(keep);
        for (at, chunk) in suffix.chunks(64).enumerate() {
            let start = at * 64;
            let hs: Vec<Vec<f32>> = (0..chunk.len()).map(|j| if start + j == 0 { prev_hidden.to_vec() } else { hidden_rows[start + j - 1].clone() }).collect();
            self.draft.run(m, chunk, &hs, false)?;
        }
        self.draft_pos = keep + suffix.len();
        self.hidden_rows = hidden_rows.last().cloned().into_iter().collect();
        self.row = 0;
        self.pend.clear();
        self.dirty = false;
        self.proposed = 0;
        self.accepted = 0;
        Ok(())
    }

    /// Draft up to `k` tokens after `t` and run the target verification batch over `[t, drafts...]`.
    pub fn propose_verify(&mut self, m: &mut NemoModel, t: u32, k: usize) -> Result<Verify> {
        ensure!(!self.dirty, "nemochonk draft: cache stale");
        ensure!(self.draft_pos + self.pend.len() == m.toks.len(),
            "nemochonk draft: cache {} + pending {} != model {} (reset needed)", self.draft_pos, self.pend.len(), m.toks.len());
        let mut first = self.pend.clone();
        first.push(t);
        let nf = first.len();
        ensure!(self.hidden_rows.len() >= nf, "nemochonk draft: hidden rows {} < {nf}", self.hidden_rows.len());
        let start = self.hidden_rows.len() - nf;
        let h_in = &self.hidden_rows[start..];
        let dbg = std::env::var_os("STRATA_NEMO_MTP_DEBUG").is_some();
        let t0 = std::time::Instant::now();
        self.draft.truncate_to(self.draft_pos);
        let (arg, mut last_h) = self.draft.run(m, &first, h_in, k > 0)?;
        let t_first = t0.elapsed();
        let mut drafts = Vec::with_capacity(k);
        if k > 0 {
            let mut d = arg.context("nemochonk draft: no draft token")?;
            drafts.push(d);
            for _ in 1..k {
                let (a, h) = self.draft.run(m, &[d], &[last_h], true)?;
                last_h = h;
                d = a.context("nemochonk draft: no draft token")?;
                drafts.push(d);
            }
        }
        let t_chain = t0.elapsed();
        self.draft_pos += nf;
        self.draft.truncate_to(self.draft_pos);
        let mut toks = Vec::with_capacity(1 + drafts.len());
        toks.push(t);
        toks.extend_from_slice(&drafts);
        let t_snap = std::time::Instant::now();
        let snap = m.save_snapshot();
        let d_snap = t_snap.elapsed();
        let t_ver = std::time::Instant::now();
        let (logits, hidden) = m.verify_batch(&toks);
        if dbg {
            eprintln!("  mtp propose: first({nf}) {:.0} ms, chain({}) {:.0} ms, snapshot {:.0} ms, verify({}) {:.0} ms",
                t_first.as_secs_f64() * 1e3, k.saturating_sub(1), (t_chain - t_first).as_secs_f64() * 1e3,
                d_snap.as_secs_f64() * 1e3, toks.len(), t_ver.elapsed().as_secs_f64() * 1e3);
        }
        Ok(Verify { toks, logits, hidden, snap })
    }

    /// Keep the first `keep` tokens of the verified batch (`1 <= keep <= toks.len()`): roll the target state back and
    /// replay when needed, and record the accepted prefix for the next round.
    pub fn commit(&mut self, m: &mut NemoModel, v: &Verify, keep: usize) -> Result<()> {
        ensure!(keep >= 1 && keep <= v.toks.len(), "nemochonk draft: keep {keep} of {}", v.toks.len());
        if keep < v.toks.len() {
            let t0 = std::time::Instant::now();
            m.restore_snapshot(&v.snap);
            let t_restore = t0.elapsed();
            m.replay_state(&v.toks[..keep]);
            if std::env::var_os("STRATA_NEMO_MTP_DEBUG").is_some() {
                eprintln!("  mtp commit: keep {keep}/{} restore {:.0} ms replay {:.0} ms", v.toks.len(), t_restore.as_secs_f64() * 1e3, (t0.elapsed() - t_restore).as_secs_f64() * 1e3);
            }
        }
        self.hidden_rows = v.hidden[..keep].to_vec();
        self.row = keep - 1;
        self.pend = v.toks[1..keep].to_vec();
        m.last_hidden = self.hidden_rows.last().cloned().unwrap_or_default();
        Ok(())
    }

    /// Flush accepted drafts into the draft cache and leave it synced with the target state after a reply.
    pub fn finish(&mut self, m: &mut NemoModel) -> Result<()> {
        if !self.pend.is_empty() {
            let pend = std::mem::take(&mut self.pend);
            ensure!(self.hidden_rows.len() >= pend.len(), "nemochonk draft: pending rows");
            self.draft.truncate_to(self.draft_pos);
            let hs = self.hidden_rows[..pend.len()].to_vec();
            self.draft.run(m, &pend, &hs, false)?;
            self.draft_pos += pend.len();
        }
        if self.draft_pos != m.toks.len() {
            // The last batch was not kept whole (e.g. a stop sequence cut the reply): the cache is stale.
            self.dirty = true;
        }
        Ok(())
    }
}

/// Whether a draft GGUF looks like a NemoChonk MTP head for a model with embedding width `n_embd`.
pub fn matches_model(draft: &Gguf, n_embd: usize) -> bool {
    if draft.is_mtp_head() {
        let w = draft.get("nemochonk.embedding_length").ok().and_then(|v| v.as_u64());
        return w.is_none_or(|w| w as usize == n_embd);
    }
    false
}
