//! KVMem (KV-context virtualization) core: workspace/block store, Mean-K index, view planning and assembly.
//!
//! Phase 1 MVP scope: a host-memory block store, Mean-K retrieval, compact execution views written with the batched
//! `kvmem_view_store_f16` kernel (f16 staging in pinned host memory when the backend offers it; the f32
//! `kvmem_view_store` remains in the backend for reference). `KvMemManager` is the integration surface `GpuModel` and
//! the server call.

pub mod block;
pub mod index;
pub mod plan;
pub mod spill;
pub mod store;
pub mod view;

pub use block::{BlockKey, KvBlock, KvGeom};
pub use index::{sample_layers, score_candidates, LayerSample, QueryVectors};
pub use plan::{plan_view, PlanConfig, ViewPlan};
pub use store::BlockStore;
pub use view::{gather_view, StagedView, ViewDevice, ViewStaging};

use anyhow::ensure;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// Configuration (`--kvmem*` defaults from the design doc).
#[derive(Clone, Debug)]
pub struct KvMemConfig {
    pub enabled: bool,
    pub block_tokens: usize,
    pub budget_tokens: usize,
    pub gen_budget: usize,
    pub sink_tokens: usize,
    pub recent_tokens: usize,
    pub layers: LayerSample,
    pub workspace_tokens: usize,
    pub cpu_bytes: usize,
    pub max_workspaces: usize,
    pub always: bool,
    /// Reuse the exact saved prefix state/KV rows when an overflow request continues the previous prompt
    /// (`--kvmem-prefix-cache`).
    pub prefix_cache: bool,
    /// Disk spill budget in bytes (`--kvmem-nvme-mb`, 0 = memory only).
    pub nvme_bytes: usize,
    /// Directory of the `STRATKM` spill file (`--kvmem-nvme-dir`).
    pub nvme_dir: Option<std::path::PathBuf>,
}

impl Default for KvMemConfig {
    fn default() -> Self {
        KvMemConfig {
            enabled: false,
            block_tokens: 32,
            budget_tokens: 32768,
            gen_budget: 4096,
            sink_tokens: 128,
            recent_tokens: 2048,
            layers: LayerSample::Spread(3),
            workspace_tokens: 1 << 20,
            cpu_bytes: 4 << 30,
            max_workspaces: 8,
            always: false,
            prefix_cache: false,
            nvme_bytes: 0,
            nvme_dir: None,
        }
    }
}

impl KvMemConfig {
    pub fn validate(&self) -> anyhow::Result<()> {
        ensure!(self.block_tokens >= 4 && self.block_tokens.is_multiple_of(4), "kvmem: block_tokens {} must be a positive multiple of 4", self.block_tokens);
        ensure!(self.budget_tokens > 0, "kvmem: budget_tokens must be positive");
        ensure!(self.gen_budget > 0, "kvmem: gen_budget must be positive");
        ensure!(self.sink_tokens <= self.budget_tokens && self.recent_tokens <= self.budget_tokens, "kvmem: sink/recent exceed budget_tokens");
        ensure!(self.workspace_tokens >= self.block_tokens, "kvmem: workspace_tokens smaller than one block");
        ensure!(self.max_workspaces > 0, "kvmem: max_workspaces must be positive");
        ensure!(self.nvme_bytes == 0 || self.nvme_dir.is_some(), "kvmem: --kvmem-nvme-mb needs --kvmem-nvme-dir");
        Ok(())
    }

    pub fn plan_config(&self) -> PlanConfig {
        PlanConfig { block_tokens: self.block_tokens, budget_tokens: self.budget_tokens, gen_budget: self.gen_budget, sink_tokens: self.sink_tokens, recent_tokens: self.recent_tokens }
    }
}

#[derive(Clone, Debug, Default)]
pub struct KvMemStats {
    pub workspaces: usize,
    pub sealed_blocks: usize,
    pub tail_blocks: usize,
    pub store_blocks: usize,
    pub store_bytes: usize,
    pub store_budget_bytes: usize,
    pub evictions: u64,
    pub appends: u64,
    pub plans: u64,
    pub last_view_tokens: usize,
    pub last_selected_blocks: usize,
    pub spill_blocks: usize,
    pub spill_bytes: usize,
    pub spill_capacity_bytes: usize,
    pub spill_writes: u64,
    pub spill_reads: u64,
    pub spill_evictions: u64,
    /// Bytes of the trailing partial blocks (outside the store budget, kept per workspace).
    pub tail_bytes: usize,
    /// Bytes of the workspace token histories (`4 B` per token).
    pub workspace_token_bytes: usize,
    /// Bytes of the Mean-K index held by the in-memory blocks (included in `store_bytes`).
    pub index_bytes: usize,
    /// Exact tracked host bytes: `store_bytes + tail_bytes + workspace_token_bytes`.
    pub accounted_bytes: usize,
}

/// Directory entry of one sealed logical block: the block id it lives under plus a fingerprint of its tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DirEntry {
    bid: u32,
    hash: u64,
}

/// FNV-1a fingerprint of a block's token sequence (lets a divergence reuse blocks whose tokens did not change).
fn token_hash(tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h ^ (tokens.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

struct Workspace {
    id: u64,
    owner: u64,
    /// All ingested tokens (the prefix history used for workspace matching).
    tokens: Vec<u32>,
    /// Sealed block directory, indexed by logical block number: `Some(entry)` = live block under key
    /// `(id, entry.bid)` (some may have been evicted to the spill file); `None` = a slot still waiting to be appended.
    dir: Vec<Option<DirEntry>>,
    /// Next monotonic block id handed out in incremental mode.
    next_bid: u32,
    /// Trailing partial block (< block_tokens) kept out of the evictable store.
    tail: Option<Arc<KvBlock>>,
    last_used: u64,
}

/// Owns the workspaces and the host block store, and drives the ingest → plan → assemble pipeline.
pub struct KvMemManager {
    cfg: KvMemConfig,
    geom: KvGeom,
    sample: Vec<usize>,
    store: BlockStore,
    workspaces: HashMap<u64, Workspace>,
    next_ws: u64,
    tick: u64,
    stats: KvMemStats,
    /// Content-matched block reuse across a divergence (off: truncate the whole suffix at the divergence boundary).
    incremental: bool,
}

impl KvMemManager {
    pub fn new(cfg: KvMemConfig, geom: KvGeom) -> anyhow::Result<Self> {
        cfg.validate()?;
        ensure!(geom.n_attn > 0 && geom.nkv > 0 && geom.head_dim > 0, "kvmem: empty geometry");
        let sample = sample_layers(geom.n_attn, &cfg.layers);
        ensure!(!sample.is_empty(), "kvmem: no attention layers selected for Mean-K scoring");
        let row = geom.row_elems();
        let block_bytes = cfg.block_tokens * 4 + cfg.block_tokens * row * 2 * 2 * geom.n_attn + sample.len() * row * 2;
        ensure!(cfg.cpu_bytes >= block_bytes, "kvmem: cpu_bytes {} is smaller than one block ({block_bytes} B)", cfg.cpu_bytes);
        let cpu_bytes = cfg.cpu_bytes;
        let slot_bytes = (block_bytes + 1024).next_multiple_of(spill::ALIGN);
        let fp = spill::fingerprint(&geom, cfg.block_tokens, &sample, slot_bytes);
        let store = BlockStore::with_spill(cpu_bytes, cfg.nvme_dir.as_deref(), cfg.nvme_bytes, slot_bytes, fp)?;
        let stats = KvMemStats { store_budget_bytes: cpu_bytes, ..Default::default() };
        Ok(KvMemManager { cfg, geom, sample, store, workspaces: HashMap::new(), next_ws: 1, tick: 0, stats, incremental: false })
    }

    /// Enables or disables content-matched block reuse across a divergence (`STRATA_KVMEM_INCREMENTAL`). When
    /// enabled, complete blocks whose tokens are unchanged keep their entry instead of being dropped; blocks whose
    /// tokens changed are retired (removed from memory and spill) and appended again. Off by default (truncate path).
    pub fn set_incremental(&mut self, on: bool) {
        self.incremental = on;
        if on {
            for ws in self.workspaces.values_mut() {
                let next = ws.dir.iter().flatten().map(|e| e.bid + 1).max().unwrap_or(0).max(ws.next_bid);
                ws.next_bid = next;
            }
        }
    }
    pub fn incremental(&self) -> bool { self.incremental }

    pub fn config(&self) -> &KvMemConfig { &self.cfg }
    pub fn geom(&self) -> &KvGeom { &self.geom }
    pub fn sample(&self) -> &[usize] { &self.sample }
    pub fn stats(&self) -> KvMemStats { self.stats.clone() }
    pub fn workspace_tokens(&self, ws_id: u64) -> Option<&[u32]> { self.workspaces.get(&ws_id).map(|w| w.tokens.as_slice()) }
    pub fn workspace_ids(&self) -> Vec<u64> { let mut v: Vec<u64> = self.workspaces.keys().copied().collect(); v.sort_unstable(); v }

    fn next_tick(&mut self) -> u64 { self.tick += 1; self.tick }

    fn touch_ws(&mut self, ws_id: u64) {
        let tick = self.next_tick();
        if let Some(ws) = self.workspaces.get_mut(&ws_id) { ws.last_used = tick; }
    }

    fn create_workspace(&mut self, owner: u64) -> u64 {
        if self.workspaces.len() >= self.cfg.max_workspaces
            && let Some(id) = self.workspaces.values().min_by_key(|w| w.last_used).map(|w| w.id)
        {
            self.workspaces.remove(&id);
            self.store.remove_workspace(id);
        }
        let id = self.next_ws;
        self.next_ws += 1;
        let tick = self.next_tick();
        self.workspaces.insert(id, Workspace { id, owner, tokens: Vec::new(), dir: Vec::new(), next_bid: 0, tail: None, last_used: tick });
        id
    }

    fn truncate_workspace(&mut self, ws_id: u64, keep_tokens: usize) {
        let bsz = self.cfg.block_tokens;
        let keep_blocks = keep_tokens / bsz;
        let mut dead = Vec::new();
        if let Some(ws) = self.workspaces.get_mut(&ws_id) {
            ws.tokens.truncate(keep_tokens);
            if ws.dir.len() > keep_blocks {
                dead.extend(ws.dir.drain(keep_blocks..).flatten().map(|e| e.bid));
            }
            ws.tail = None;
        }
        for bid in dead {
            self.store.remove((ws_id, bid));
        }
    }

    /// Rebuilds `ws_id`'s block directory for target history `ids` after a divergence at block boundary `aligned`.
    ///
    /// Complete blocks inside the matched prefix stay live; later complete blocks are reused when an old live block
    /// carries the same token content; slots without a match become `None` (to be appended); every old block that is
    /// no longer referenced is removed from memory and the spill file (its KV belongs to the old context and must
    /// never be selected again).
    fn rewrite_dir_for(&mut self, ws_id: u64, ids: &[u32], aligned: usize) {
        let bsz = self.cfg.block_tokens;
        let new_total = ids.len() / bsz;
        let aligned_blocks = aligned / bsz;
        let dead = {
            let Some(ws) = self.workspaces.get_mut(&ws_id) else { return; };
            let old = std::mem::take(&mut ws.dir);
            let mut new_dir: Vec<Option<DirEntry>> = vec![None; new_total];
            let mut used = vec![false; old.len()];
            // 1) Complete blocks fully inside the matched prefix stay live.
            for k in 0..aligned_blocks.min(old.len()) {
                if let Some(e) = old[k] {
                    if k < new_total { new_dir[k] = Some(e); }
                    used[k] = true;
                }
            }
            // 2) Later complete blocks: reuse an old live block whose tokens match the new block content.
            for k in aligned_blocks..new_total {
                let h = token_hash(&ids[k * bsz..(k + 1) * bsz]);
                let same = old.get(k).copied().flatten().filter(|e| !used[k] && e.hash == h);
                let pick = if let Some(e) = same {
                    Some((k, e))
                } else {
                    old.iter().enumerate().find(|&(oi, oe)| !used[oi] && oe.is_some_and(|e| e.hash == h)).map(|(oi, oe)| (oi, oe.unwrap()))
                };
                if let Some((oi, e)) = pick {
                    used[oi] = true;
                    new_dir[k] = Some(e);
                }
            }
            // 3) Retire every old block no longer referenced.
            let mut dead = Vec::new();
            for (oi, oe) in old.into_iter().enumerate() {
                if !used[oi] && let Some(e) = oe { dead.push(e.bid); }
            }
            ws.dir = new_dir;
            dead
        };
        for bid in dead {
            self.store.remove((ws_id, bid));
        }
    }

    /// Finds the owner's workspace with the longest common token prefix and prepares it for appending `ids`.
    ///
    /// Returns `(workspace id, matched tokens)`. When `ids` extends the stored history the whole history is kept
    /// (including a trailing partial block). When `ids` diverges inside the workspace, the workspace is truncated to
    /// the block boundary at or below the divergence so the caller re-ingests from `matched`; no common prefix starts
    /// a new workspace. With [`Self::set_incremental`] enabled, complete blocks after the divergence whose tokens are
    /// unchanged are kept by content match, so an edit only retires the blocks whose tokens actually changed.
    pub fn match_workspace(&mut self, owner: u64, ids: &[u32]) -> anyhow::Result<(u64, usize)> {
        let mut best: Option<(u64, usize)> = None;
        for ws in self.workspaces.values() {
            if ws.owner != owner { continue; }
            let lcp = ws.tokens.iter().zip(ids).take_while(|(a, b)| a == b).count();
            if lcp > 0 && best.is_none_or(|(_, bl)| lcp > bl) { best = Some((ws.id, lcp)); }
        }
        let Some((ws_id, lcp)) = best else { return Ok((self.create_workspace(owner), 0)); };
        let full = self.workspaces[&ws_id].tokens.len();
        let matched = if lcp == full {
            full
        } else {
            let bsz = self.cfg.block_tokens;
            let aligned = (lcp / bsz) * bsz;
            if self.incremental {
                self.rewrite_dir_for(ws_id, ids, aligned);
                let ws = self.workspaces.get_mut(&ws_id).expect("workspace exists");
                let covered = ws.dir.iter().take_while(|e| e.is_some()).count();
                let matched = (covered * bsz).min(ids.len());
                ws.tokens = ids[..matched].to_vec();
                ws.tail = None;
                matched
            } else {
                self.truncate_workspace(ws_id, aligned);
                aligned
            }
        };
        self.touch_ws(ws_id);
        self.refresh_stats();
        Ok((ws_id, matched))
    }

    /// Appends newly captured tokens and their raw K/V (`raw_k[attn_idx]` / `raw_v[attn_idx]`, f16 bits, layout
    /// `[token][kv head][head_dim]`) to the workspace, sealing full blocks into the store. A full block whose logical
    /// slot already holds a content-matched block (reused after a divergence) is skipped instead of rewritten.
    pub fn append(&mut self, ws_id: u64, new_tokens: &[u32], raw_k: &[Vec<u16>], raw_v: &[Vec<u16>]) -> anyhow::Result<()> {
        let row = self.geom.row_elems();
        let n_attn = self.geom.n_attn;
        ensure!(raw_k.len() == n_attn && raw_v.len() == n_attn,
            "kvmem append: {} K / {} V layers, expected {n_attn}", raw_k.len(), raw_v.len());
        let want = new_tokens.len() * row;
        for ai in 0..n_attn {
            ensure!(raw_k[ai].len() == want && raw_v[ai].len() == want,
                "kvmem append: layer {ai} has {} K / {} V values, expected {want}", raw_k[ai].len(), raw_v[ai].len());
        }
        let (mut tail, mut dir, mut next_bid, cur_tokens) = {
            let ws = self.workspaces.get(&ws_id).ok_or_else(|| anyhow::anyhow!("kvmem: unknown workspace {ws_id}"))?;
            (ws.tail.clone(), ws.dir.clone(), ws.next_bid, ws.tokens.len())
        };
        ensure!(cur_tokens + new_tokens.len() <= self.cfg.workspace_tokens,
            "kvmem: workspace {ws_id} would exceed {} tokens ({cur_tokens} + {})", self.cfg.workspace_tokens, new_tokens.len());
        if new_tokens.is_empty() {
            self.touch_ws(ws_id);
            return Ok(());
        }
        let bsz = self.cfg.block_tokens;
        let mut off = 0usize;
        while off < new_tokens.len() {
            let have = tail.as_ref().map_or(0, |t| t.len());
            let take = (bsz - have).min(new_tokens.len() - off);
            let mut kk_list = Vec::with_capacity(n_attn);
            let mut vv_list = Vec::with_capacity(n_attn);
            for ai in 0..n_attn {
                let mut kk = Vec::with_capacity((have + take) * row);
                let mut vv = Vec::with_capacity((have + take) * row);
                if let Some(t) = &tail {
                    kk.extend_from_slice(&t.k[ai]);
                    vv.extend_from_slice(&t.v[ai]);
                }
                kk.extend_from_slice(&raw_k[ai][off * row..(off + take) * row]);
                vv.extend_from_slice(&raw_v[ai][off * row..(off + take) * row]);
                kk_list.push(kk);
                vv_list.push(vv);
            }
            let mut toks = tail.as_ref().map_or_else(Vec::new, |t| t.tokens.clone());
            toks.extend_from_slice(&new_tokens[off..off + take]);
            let logical = (cur_tokens + off - have) / bsz;
            if dir.len() <= logical {
                dir.resize(logical + 1, None);
            }
            if toks.len() == bsz {
                let h = token_hash(&toks);
                let existing = dir[logical];
                if existing.is_some_and(|e| e.hash == h) {
                    // Content-matched block already in place (reused after a divergence): skip the rewrite.
                } else {
                    if let Some(e) = existing {
                        self.store.remove((ws_id, e.bid));
                    }
                    let bid = if self.incremental {
                        let b = next_bid;
                        next_bid += 1;
                        b
                    } else {
                        logical as u32
                    };
                    let block = KvBlock::new((ws_id, bid), toks, logical * bsz, kk_list, vv_list, &self.sample, &self.geom)?;
                    self.store.insert(block, &HashSet::new())?;
                    dir[logical] = Some(DirEntry { bid, hash: h });
                }
                tail = None;
            } else {
                let bid = if self.incremental { next_bid } else { logical as u32 };
                let block = KvBlock::new((ws_id, bid), toks, logical * bsz, kk_list, vv_list, &self.sample, &self.geom)?;
                tail = Some(Arc::new(block));
            }
            off += take;
        }
        let tick = self.next_tick();
        let ws = self.workspaces.get_mut(&ws_id).expect("checked above");
        ws.tokens.extend_from_slice(new_tokens);
        ws.dir = dir;
        ws.next_bid = next_bid;
        ws.tail = tail;
        ws.last_used = tick;
        self.stats.appends += 1;
        self.refresh_stats();
        Ok(())
    }

    /// Plans one step's execution view for `ws_id` (available sealed blocks + the tail block, chronological).
    pub fn plan(&mut self, ws_id: u64, query: &QueryVectors, query_len: usize, ctx: usize) -> anyhow::Result<ViewPlan> {
        let sink = self.cfg.sink_tokens;
        self.plan_with_sink(ws_id, query, query_len, ctx, sink)
    }

    /// Like `plan`, with the sink target overridden (at least the system prefix, so a long system/tools block is not
    /// dropped from the view). The override is clamped to `budget_tokens`.
    pub fn plan_with_sink(&mut self, ws_id: u64, query: &QueryVectors, query_len: usize, ctx: usize, sink_tokens: usize) -> anyhow::Result<ViewPlan> {
        let (keys, tail) = {
            let ws = self.workspaces.get(&ws_id).ok_or_else(|| anyhow::anyhow!("kvmem: unknown workspace {ws_id}"))?;
            let keys: Vec<BlockKey> = ws.dir.iter().flatten().map(|e| (ws_id, e.bid)).collect();
            (keys, ws.tail.clone())
        };
        let mut blocks: Vec<Arc<KvBlock>> = Vec::with_capacity(keys.len() + 1);
        for key in keys {
            if let Some(b) = self.store.plan_block(key) { blocks.push(b); }
        }
        if let Some(t) = tail { blocks.push(t); }
        let mut cfg = self.cfg.plan_config();
        cfg.sink_tokens = sink_tokens.min(cfg.budget_tokens);
        let mut plan = plan_view(&blocks, &cfg, query, self.geom.nkv, self.geom.head_dim, query_len, ctx);
        // Load the selected blocks that were scored from spill metadata back into memory in coalesced reads.
        let missing: Vec<BlockKey> = plan.blocks.iter().filter(|b| b.k.is_empty()).map(|b| b.key).collect();
        if !missing.is_empty() {
            let loaded = self.store.load_many(&missing)?;
            for slot in &mut plan.blocks {
                if slot.k.is_empty() {
                    let key = slot.key;
                    *slot = loaded.get(&key).cloned().ok_or_else(|| anyhow::anyhow!("kvmem: spilled block {key:?} could not be loaded"))?;
                }
            }
        }
        for b in &plan.blocks { self.store.touch(b.key); }
        self.touch_ws(ws_id);
        self.stats.plans += 1;
        self.stats.last_view_tokens = plan.view_tokens;
        self.stats.last_selected_blocks = plan.blocks.len();
        self.refresh_stats();
        Ok(plan)
    }

    /// Gathers a plan's blocks into contiguous f32 staging for `ViewDevice::install`.
    pub fn assemble(&self, plan: &ViewPlan) -> ViewStaging { gather_view(plan, &self.geom) }

    fn refresh_stats(&mut self) {
        self.stats.workspaces = self.workspaces.len();
        self.stats.sealed_blocks = self.workspaces.values().map(|w| w.dir.iter().filter(|e| e.is_some()).count()).sum();
        self.stats.tail_blocks = self.workspaces.values().filter(|w| w.tail.is_some()).count();
        self.stats.store_blocks = self.store.len();
        self.stats.store_bytes = self.store.used_bytes();
        self.stats.store_budget_bytes = self.store.budget_bytes();
        self.stats.evictions = self.store.evictions();
        self.stats.spill_blocks = self.store.spill_used_slots();
        self.stats.spill_bytes = self.store.spill_bytes();
        self.stats.spill_capacity_bytes = self.store.spill_capacity_bytes();
        self.stats.spill_writes = self.store.spill_writes();
        self.stats.spill_reads = self.store.spill_reads();
        self.stats.spill_evictions = self.store.spill_evictions();
        let tail_bytes: usize = self.workspaces.values().filter_map(|w| w.tail.as_ref()).map(|t| t.bytes).sum();
        let workspace_token_bytes: usize = self.workspaces.values().map(|w| w.tokens.len() * 4).sum();
        self.stats.tail_bytes = tail_bytes;
        self.stats.workspace_token_bytes = workspace_token_bytes;
        self.stats.index_bytes = self.store.index_bytes();
        self.stats.accounted_bytes = self.stats.store_bytes + tail_bytes + workspace_token_bytes;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geom() -> KvGeom { KvGeom { n_attn: 2, nkv: 2, head_dim: 32, n_rot: 16, rope_base: 1e4 } }

    fn block_bytes(cfg: &KvMemConfig, g: &KvGeom) -> usize {
        let row = g.row_elems();
        let sample = sample_layers(g.n_attn, &cfg.layers);
        cfg.block_tokens * 4 + cfg.block_tokens * row * 2 * 2 * g.n_attn + sample.len() * row * 2
    }

    fn cfg(block_tokens: usize) -> KvMemConfig {
        KvMemConfig {
            enabled: true,
            block_tokens,
            budget_tokens: 12,
            gen_budget: 4,
            sink_tokens: 4,
            recent_tokens: 4,
            layers: LayerSample::All,
            workspace_tokens: 32,
            cpu_bytes: 16 << 20,
            max_workspaces: 2,
            always: false,
            prefix_cache: false,
            nvme_bytes: 0,
            nvme_dir: None,
        }
    }

    /// Raw K = `val(token)` in every element, V = -val; tokens 4..8 get 100 and 8..12 get 50 so Mean-K can rank them.
    fn raw_for(tokens: &[u32], g: &KvGeom) -> (Vec<Vec<u16>>, Vec<Vec<u16>>) {
        let row = g.row_elems();
        let mut k = vec![Vec::new(); g.n_attn];
        let mut v = vec![Vec::new(); g.n_attn];
        for &tok in tokens {
            let val = match tok {
                4..=7 => 100.0,
                8..=11 => 50.0,
                _ => 0.0,
            };
            for ai in 0..g.n_attn {
                for _ in 0..row {
                    k[ai].push(half::f16::from_f32(val).to_bits());
                    v[ai].push(half::f16::from_f32(-val).to_bits());
                }
            }
        }
        (k, v)
    }

    fn query_selecting_block1(g: &KvGeom) -> QueryVectors {
        let row = g.row_elems();
        QueryVectors::new(vec![vec![1.0; row]; sample_layers(g.n_attn, &LayerSample::All).len()], 1)
    }

    #[test]
    fn ingest_plan_assemble_round_trip() {
        let g = geom();
        let c = cfg(4);
        let bb = block_bytes(&c, &g);
        let mut m = KvMemManager::new(c, g.clone()).unwrap();
        assert_eq!(m.sample(), &[0, 1]);

        let tokens: Vec<u32> = (0..20).collect();
        let (ws, matched) = m.match_workspace(7, &tokens).unwrap();
        assert_eq!(matched, 0);
        let (k, v) = raw_for(&tokens, &g);
        m.append(ws, &tokens, &k, &v).unwrap();
        let st = m.stats();
        assert_eq!(st.sealed_blocks, 5);
        assert_eq!(st.store_blocks, 5);
        assert_eq!(st.store_bytes, 5 * bb);
        assert!(m.store.verify_accounting());
        assert!(st.index_bytes > 0, "Mean-K index bytes are tracked");
        assert_eq!(st.accounted_bytes, st.store_bytes + st.tail_bytes + st.workspace_token_bytes);
        assert_eq!(st.tail_bytes, 0);
        assert_eq!(st.workspace_token_bytes, 20 * 4);
        assert_eq!(m.workspace_tokens(ws).unwrap(), &tokens[..]);

        // Budget 12 tokens, sink 4 (block 0), recent 4 (block 4), candidates 1..3: Mean-K picks block 1.
        let plan = m.plan(ws, &query_selecting_block1(&g), 4, 64).unwrap();
        assert_eq!(plan.view_tokens, 12);
        assert_eq!(plan.sink_tokens, 4);
        assert_eq!(plan.recent_tokens, 4);
        assert_eq!(plan.selected_tokens, 4);
        let keys: Vec<u32> = plan.blocks.iter().map(|b| b.key.1).collect();
        assert_eq!(keys, vec![0, 1, 4]);
        let staging = m.assemble(&plan);
        assert_eq!(staging.n_tokens, 12);
        assert_eq!(staging.k.len(), g.n_attn);
        let row = g.row_elems();
        assert_eq!(staging.k[0].len(), 12 * row);
        let val = |u: u16| half::f16::from_bits(u).to_f32();
        assert_eq!(val(staging.k[0][0]), 0.0);
        assert_eq!(val(staging.k[0][4 * row]), 100.0);
        assert_eq!(val(staging.v[1][4 * row]), -100.0);
        assert_eq!(val(staging.k[1][8 * row]), 0.0);

        // Extending prompt matches the whole workspace, including a trailing partial block.
        let mut more = tokens.clone();
        more.extend([20, 21]);
        assert_eq!(m.match_workspace(7, &more).unwrap(), (ws, 20));
        let (k2, v2) = raw_for(&[20, 21], &g);
        m.append(ws, &[20, 21], &k2, &v2).unwrap();
        assert_eq!(m.stats().sealed_blocks, 5);
        assert_eq!(m.stats().tail_blocks, 1);
        assert_eq!(m.workspace_tokens(ws).unwrap().len(), 22);
        let st2 = m.stats();
        assert!(st2.tail_bytes > 0, "the trailing partial block is accounted");
        assert_eq!(st2.accounted_bytes, st2.store_bytes + st2.tail_bytes + st2.workspace_token_bytes);
        assert_eq!(st2.workspace_token_bytes, 22 * 4);
        assert!(m.store.verify_accounting());
        let plan = m.plan(ws, &query_selecting_block1(&g), 4, 64).unwrap();
        assert!(plan.view_tokens <= 12);
        assert!(plan.blocks.iter().map(|b| b.key.1).collect::<Vec<_>>().windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn divergence_truncates_to_block_boundary_and_eviction_keeps_planning() {
        let g = geom();
        let c = cfg(4);
        let bb = block_bytes(&c, &g);
        let mut m = KvMemManager::new(c, g.clone()).unwrap();
        let tokens: Vec<u32> = (0..20).collect();
        let (ws, _) = m.match_workspace(7, &tokens).unwrap();
        let (k, v) = raw_for(&tokens, &g);
        m.append(ws, &tokens, &k, &v).unwrap();

        // Diverge at token 10: kept to the block boundary at 8, later blocks dropped.
        let mut branched = tokens[..10].to_vec();
        branched.push(999);
        let (ws2, matched) = m.match_workspace(7, &branched).unwrap();
        assert_eq!((ws2, matched), (ws, 8));
        assert_eq!(m.workspace_tokens(ws).unwrap(), &tokens[..8]);
        assert_eq!(m.stats().sealed_blocks, 2);
        assert_eq!(m.stats().store_blocks, 2);
        let (k, v) = raw_for(&branched[8..], &g);
        m.append(ws, &branched[8..], &k, &v).unwrap();
        assert_eq!(m.workspace_tokens(ws).unwrap(), &branched[..]);

        // A new owner with no common prefix gets a new workspace; max_workspaces drops the LRU one.
        let (ws_a, _) = m.match_workspace(8, &[500, 501, 502, 503]).unwrap();
        let (ws_b, _) = m.match_workspace(9, &[600, 601, 602, 603]).unwrap();
        assert!(ws_a != ws_b && ws_a != ws && ws_b != ws);
        assert!(m.workspace_ids().len() <= 2);

        // Eviction: 3-block budget holds only 3 of 5 sealed blocks; the oldest blocks go first.
        let mut c2 = cfg(4);
        c2.cpu_bytes = 3 * bb;
        let mut m2 = KvMemManager::new(c2, g.clone()).unwrap();
        let (ws3, _) = m2.match_workspace(1, &tokens).unwrap();
        let (k, v) = raw_for(&tokens, &g);
        m2.append(ws3, &tokens, &k, &v).unwrap();
        let st = m2.stats();
        assert_eq!(st.store_blocks, 3);
        assert_eq!(st.evictions, 2);
        assert!(m2.store.contains((ws3, 2)) && m2.store.contains((ws3, 4)));
        assert!(!m2.store.contains((ws3, 0)));
        let plan = m2.plan(ws3, &query_selecting_block1(&g), 4, 64).unwrap();
        assert!(plan.view_tokens <= 12);
        assert!(plan.blocks.iter().all(|b| b.key.1 >= 2));
        assert_eq!(m2.assemble(&plan).n_tokens, plan.view_tokens);

        // Workspace token cap.
        let mut c3 = cfg(4);
        c3.workspace_tokens = 8;
        let mut m3 = KvMemManager::new(c3, g).unwrap();
        let (ws4, _) = m3.match_workspace(1, &tokens[..8]).unwrap();
        let (k, v) = raw_for(&tokens[..8], &geom());
        m3.append(ws4, &tokens[..8], &k, &v).unwrap();
        let (k, v) = raw_for(&tokens[8..9], &geom());
        assert!(m3.append(ws4, &tokens[8..9], &k, &v).is_err());
    }

    #[test]
    fn incremental_reuses_unchanged_blocks_across_divergence() {
        let g = geom();
        let c = cfg(4);
        let mut m = KvMemManager::new(c, g.clone()).unwrap();
        m.set_incremental(true);
        assert!(m.incremental());
        let tokens: Vec<u32> = (0..20).collect();
        let (ws, matched) = m.match_workspace(7, &tokens).unwrap();
        assert_eq!(matched, 0);
        let (k, v) = raw_for(&tokens, &g);
        m.append(ws, &tokens, &k, &v).unwrap();
        assert_eq!(m.stats().sealed_blocks, 5);
        for bid in 0..5u32 {
            assert!(m.store.contains((ws, bid)), "block {bid} present");
        }

        // Edit block 1 only ([4..8] -> [100..104]); blocks 0, 2, 3, 4 keep their tokens.
        let mut edited: Vec<u32> = tokens[..4].to_vec();
        edited.extend([100, 101, 102, 103]);
        edited.extend_from_slice(&tokens[8..]);
        let (ws2, matched) = m.match_workspace(7, &edited).unwrap();
        assert_eq!(ws2, ws);
        // Block 0 is kept, block 1 is retired, blocks 2..4 are reused; the contiguous prefix stops at block 1.
        assert_eq!(matched, 4);
        assert!(m.store.contains((ws, 0)));
        assert!(!m.store.contains((ws, 1)), "stale block retired from memory and spill");
        assert!(m.store.contains((ws, 2)) && m.store.contains((ws, 3)) && m.store.contains((ws, 4)), "unchanged blocks survive");
        assert_eq!(m.workspace_tokens(ws).unwrap(), &edited[..4]);
        assert_eq!(m.stats().sealed_blocks, 4);

        // Append the remainder: block 1 is created under a fresh block id while the reused blocks are skipped.
        let (k, v) = raw_for(&edited[4..], &g);
        m.append(ws, &edited[4..], &k, &v).unwrap();
        assert_eq!(m.workspace_tokens(ws).unwrap(), &edited[..]);
        let st = m.stats();
        assert_eq!(st.sealed_blocks, 5);
        assert_eq!(st.store_blocks, 5);
        assert!(m.store.contains((ws, 5)), "replacement block gets a fresh id");
        assert!(!m.store.contains((ws, 1)));
        // The reused block 2 (tokens 8..12, value 50) is still selectable by Mean-K; retired block 1 is not.
        let plan = m.plan(ws, &query_selecting_block1(&g), 4, 64).unwrap();
        let keys: Vec<u32> = plan.blocks.iter().map(|b| b.key.1).collect();
        assert!(keys.contains(&2), "reused block 2 selected: {keys:?}");
        assert!(!keys.contains(&1), "retired block never selected: {keys:?}");
        assert_eq!(plan.view_tokens, 12);
        assert!(m.store.verify_accounting());
        // Re-running match with the same edited history is an exact prefix hit.
        assert_eq!(m.match_workspace(7, &edited).unwrap(), (ws, 20));

        // A second edit (block 3 only) keeps blocks 0..2 and reuses block 4, retiring only the old block 3.
        let mut edited2 = edited.clone();
        edited2[12..16].copy_from_slice(&[200, 201, 202, 203]);
        let (ws3, matched) = m.match_workspace(7, &edited2).unwrap();
        assert_eq!((ws3, matched), (ws, 12));
        assert!(m.store.contains((ws, 2)) && m.store.contains((ws, 4)) && m.store.contains((ws, 5)), "blocks 2, 4, 5 survive");
        assert!(!m.store.contains((ws, 3)), "old block 3 retired");
        let (k, v) = raw_for(&edited2[12..], &g);
        m.append(ws, &edited2[12..], &k, &v).unwrap();
        assert_eq!(m.workspace_tokens(ws).unwrap(), &edited2[..]);
        assert_eq!(m.stats().sealed_blocks, 5);
        assert_eq!(m.stats().store_blocks, 5);
    }
}
