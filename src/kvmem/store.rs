//! Host-memory block store with a byte budget, LRU eviction and an optional disk spill (`STRATKM` file).

use super::block::{BlockKey, KvBlock};
use super::spill::SpillStore;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

struct Entry {
    block: Arc<KvBlock>,
    last_used: u64,
    bytes: usize,
}

/// Sealed blocks of all workspaces, bounded by `budget_bytes`. Eviction removes the least-recently-used block that is
/// not in the caller's protected set; with a spill store the victim is written to disk instead of dropped, and `get`
/// loads it back when a plan touches it.
pub struct BlockStore {
    budget_bytes: usize,
    used_bytes: usize,
    tick: u64,
    evictions: u64,
    entries: HashMap<BlockKey, Entry>,
    by_use: BTreeMap<u64, BlockKey>,
    spill: Option<SpillStore>,
}

impl BlockStore {
    pub fn new(budget_bytes: usize) -> Self {
        BlockStore { budget_bytes, used_bytes: 0, tick: 0, evictions: 0, entries: HashMap::new(), by_use: BTreeMap::new(), spill: None }
    }

    /// A store with a disk spill (`STRATKM` file in `dir`, `nvme_bytes` budget; 0 or `None` keeps memory only).
    pub fn with_spill(budget_bytes: usize, dir: Option<&Path>, nvme_bytes: usize, slot_bytes: usize, fp: u64) -> anyhow::Result<Self> {
        let mut s = Self::new(budget_bytes);
        if nvme_bytes > 0 {
            let dir = dir.ok_or_else(|| anyhow::anyhow!("kvmem nvme: --kvmem-nvme-dir is required with --kvmem-nvme-mb > 0"))?;
            let slots = nvme_bytes / slot_bytes;
            anyhow::ensure!(slots > 0, "kvmem nvme: --kvmem-nvme-mb {} is smaller than one {slot_bytes} B block slot", nvme_bytes);
            s.spill = Some(SpillStore::open(dir, slot_bytes, slots, fp)?);
        }
        Ok(s)
    }

    pub fn budget_bytes(&self) -> usize { self.budget_bytes }
    pub fn used_bytes(&self) -> usize { self.used_bytes }
    /// Bytes of Mean-K index held by the in-memory blocks (f16, `2 B` per element).
    pub fn index_bytes(&self) -> usize {
        self.entries.values().map(|e| e.block.mean_k.iter().map(|m| m.len() * 2).sum::<usize>()).sum()
    }
    /// Cross-checks the byte counter against the cached entries and the LRU index (exact accounting invariant).
    pub fn verify_accounting(&self) -> bool {
        let sum = self.entries.values().map(|e| e.bytes).sum::<usize>();
        sum == self.used_bytes && self.by_use.len() == self.entries.len()
    }
    pub fn evictions(&self) -> u64 { self.evictions }
    pub fn len(&self) -> usize { self.entries.len() }
    pub fn is_empty(&self) -> bool { self.entries.is_empty() && self.spill.as_ref().is_none_or(|s| s.used_slots() == 0) }
    pub fn spill_used_slots(&self) -> usize { self.spill.as_ref().map_or(0, |s| s.used_slots()) }
    pub fn spill_capacity_slots(&self) -> usize { self.spill.as_ref().map_or(0, |s| s.n_slots()) }
    pub fn spill_bytes(&self) -> usize { self.spill.as_ref().map_or(0, |s| s.used_bytes()) }
    pub fn spill_capacity_bytes(&self) -> usize { self.spill.as_ref().map_or(0, |s| s.capacity_bytes()) }
    pub fn spill_evictions(&self) -> u64 { self.spill.as_ref().map_or(0, |s| s.evictions()) }
    pub fn spill_writes(&self) -> u64 { self.spill.as_ref().map_or(0, |s| s.writes()) }
    pub fn spill_reads(&self) -> u64 { self.spill.as_ref().map_or(0, |s| s.reads()) }

    /// Returns a block from memory, loading it back from the spill file when it was evicted to disk.
    /// The spilled copy stays on disk, so evicting this block again does not rewrite it.
    pub fn get(&mut self, key: BlockKey) -> Option<Arc<KvBlock>> {
        if let Some(e) = self.entries.get(&key) { return Some(e.block.clone()); }
        let block = self.spill.as_mut()?.read(key).ok().flatten()?;
        Some(self.cache_loaded(key, block))
    }

    /// Loads several blocks, reading the spilled ones in coalesced runs (see [`SpillStore::read_many`]).
    /// Returns every requested block that is in memory or in the spill file; blocks that are missing are omitted.
    pub fn load_many(&mut self, keys: &[BlockKey]) -> anyhow::Result<HashMap<BlockKey, Arc<KvBlock>>> {
        let mut out = HashMap::with_capacity(keys.len());
        let mut spilled = Vec::new();
        for &key in keys {
            if let Some(e) = self.entries.get(&key) {
                out.insert(key, e.block.clone());
            } else if self.spill.as_ref().is_some_and(|s| s.contains(key)) {
                spilled.push(key);
            }
        }
        if !spilled.is_empty() {
            let loaded = self.spill.as_mut().expect("checked above").read_many(&spilled)?;
            for (key, block) in loaded {
                out.insert(key, self.cache_loaded(key, block));
            }
        }
        Ok(out)
    }

    /// Caches a block loaded from the spill file (evicting LRU blocks to make room); a block that still does not fit
    /// is handed out without caching.
    fn cache_loaded(&mut self, key: BlockKey, block: KvBlock) -> Arc<KvBlock> {
        let bytes = block.bytes;
        self.evict_to_fit(bytes, &HashSet::new());
        if self.used_bytes + bytes > self.budget_bytes {
            return Arc::new(block);
        }
        let tick = self.tick + 1;
        self.tick = tick;
        let arc = Arc::new(block);
        self.used_bytes += bytes;
        self.entries.insert(key, Entry { block: arc.clone(), last_used: tick, bytes });
        self.by_use.insert(tick, key);
        arc
    }

    pub fn contains(&self, key: BlockKey) -> bool {
        self.entries.contains_key(&key) || self.spill.as_ref().is_some_and(|s| s.contains(key))
    }

    /// A block for planning: the in-memory block, or a metadata-only block (empty `k`/`v`, `mean_k` filled) when the
    /// block is spilled to disk. The caller loads the selected blocks back with `get` before staging the view.
    pub fn plan_block(&self, key: BlockKey) -> Option<Arc<KvBlock>> {
        if let Some(e) = self.entries.get(&key) { return Some(e.block.clone()); }
        let m = self.spill.as_ref()?.meta(key)?;
        Some(Arc::new(KvBlock { key, tokens: vec![0; m.len], pos0: m.pos0, k: Vec::new(), v: Vec::new(), mean_k: m.mean_k.clone(), bytes: m.bytes }))
    }

    /// Inserts a block (replacing an existing one at the same key), evicting LRU blocks not in `protected` until it
    /// fits. Fails when the block alone is larger than the budget or only protected blocks could be freed.
    pub fn insert(&mut self, block: KvBlock, protected: &HashSet<BlockKey>) -> anyhow::Result<Arc<KvBlock>> {
        let key = block.key;
        let bytes = block.bytes;
        anyhow::ensure!(bytes <= self.budget_bytes, "kvmem block of {bytes} B exceeds the store budget of {} B", self.budget_bytes);
        if let Some(old) = self.remove_entry(key) { self.used_bytes -= old.bytes; }
        if let Some(sp) = self.spill.as_mut() { sp.remove(key); }
        self.evict_to_fit(bytes, protected);
        anyhow::ensure!(self.used_bytes + bytes <= self.budget_bytes,
            "kvmem block store cannot free {bytes} B (used {} of {} B)", self.used_bytes, self.budget_bytes);
        let tick = self.tick + 1;
        self.tick = tick;
        let arc = Arc::new(block);
        self.used_bytes += bytes;
        self.entries.insert(key, Entry { block: arc.clone(), last_used: tick, bytes });
        self.by_use.insert(tick, key);
        Ok(arc)
    }

    /// Marks a block as recently used (moves it to the back of the eviction order).
    pub fn touch(&mut self, key: BlockKey) -> bool {
        let tick = self.tick + 1;
        let Some(e) = self.entries.get_mut(&key) else { return false; };
        let old = e.last_used;
        e.last_used = tick;
        self.tick = tick;
        self.by_use.remove(&old);
        self.by_use.insert(tick, key);
        true
    }

    pub fn remove(&mut self, key: BlockKey) -> Option<Arc<KvBlock>> {
        if let Some(sp) = self.spill.as_mut() { sp.remove(key); }
        let e = self.remove_entry(key)?;
        self.used_bytes -= e.bytes;
        Some(e.block)
    }

    fn remove_entry(&mut self, key: BlockKey) -> Option<Entry> {
        let e = self.entries.remove(&key)?;
        self.by_use.remove(&e.last_used);
        Some(e)
    }

    /// Removes every block of workspace `ws` from memory and the spill file; returns how many were removed.
    pub fn remove_workspace(&mut self, ws: u64) -> usize {
        let keys: Vec<BlockKey> = self.entries.keys().copied().filter(|k| k.0 == ws).collect();
        for k in &keys {
            if let Some(e) = self.remove_entry(*k) { self.used_bytes -= e.bytes; }
        }
        let spilled = self.spill.as_mut().map_or(0, |s| s.remove_workspace(ws));
        keys.len() + spilled
    }

    /// Evicts LRU blocks (not in `protected`) until `used_bytes + extra <= budget_bytes`. With a spill store the
    /// victims are written to disk first (unless the block cannot fit a slot).
    pub fn evict_to_fit(&mut self, extra: usize, protected: &HashSet<BlockKey>) -> usize {
        let mut n = 0;
        while self.used_bytes + extra > self.budget_bytes {
            let victim = if protected.is_empty() {
                self.by_use.iter().next().map(|(&t, &k)| (t, k))
            } else {
                self.by_use.iter().find(|(_, k)| !protected.contains(k)).map(|(&t, &k)| (t, k))
            };
            let Some((tick, key)) = victim else { break; };
            self.by_use.remove(&tick);
            if let Some(e) = self.entries.remove(&key) {
                self.used_bytes -= e.bytes;
                self.evictions += 1;
                n += 1;
                if let Some(sp) = self.spill.as_mut() {
                    if sp.contains(key) {
                        // The block was loaded from the spill file and is still backed there: just refresh recency.
                        sp.touch(key);
                    } else if let Err(err) = sp.put(&e.block) {
                        crate::detail!("kvmem spill: {err:#}");
                    }
                }
            }
        }
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kvmem::block::KvGeom;

    fn block(key: BlockKey, bytes_target: usize) -> KvBlock {
        let geom = KvGeom { n_attn: 1, nkv: 1, head_dim: 32, n_rot: 16, rope_base: 1e4 };
        // 4 tokens x 32 values x 2 sides x 2 B = 512 B + tokens/mean_k; enough for LRU tests.
        let k = vec![vec![0u16; 4 * 32]];
        let v = vec![vec![0u16; 4 * 32]];
        let b = KvBlock::new(key, vec![1, 2, 3, 4], key.1 as usize * 4, k, v, &[0], &geom).unwrap();
        let _ = bytes_target;
        b
    }

    #[test]
    fn evicts_least_recently_used_and_honours_protection() {
        let b0 = block((1, 0), 0);
        let b1 = block((1, 1), 0);
        let b2 = block((1, 2), 0);
        let bsize = b0.bytes;
        let mut s = BlockStore::new(2 * bsize);
        s.insert(b0, &HashSet::new()).unwrap();
        s.insert(b1, &HashSet::new()).unwrap();
        // touch (1,0) so (1,1) becomes the LRU victim when (1,2) arrives
        assert!(s.touch((1, 0)));
        s.insert(b2, &HashSet::new()).unwrap();
        assert!(s.contains((1, 0)) && s.contains((1, 2)) && !s.contains((1, 1)));
        assert_eq!(s.used_bytes(), 2 * bsize);
        assert_eq!(s.evictions(), 1);
        // protected block survives even when it is the oldest
        let protected: HashSet<BlockKey> = [(1, 0)].into_iter().collect();
        s.touch((1, 0));
        let b3 = block((1, 3), 0);
        s.insert(b3, &protected).unwrap();
        assert!(s.contains((1, 0)), "protected block must not be evicted");
        assert!(!s.contains((1, 2)));
        // a block larger than the whole budget fails instead of silently dropping data
        let mut tiny = BlockStore::new(bsize - 1);
        assert!(tiny.insert(block((2, 0), 0), &HashSet::new()).is_err());
        // remove_workspace drops every block of that workspace
        assert_eq!(s.remove_workspace(1), 2);
        assert!(s.is_empty());
        assert_eq!(s.used_bytes(), 0);
    }

    #[test]
    fn evicted_blocks_spill_to_stratkm_and_load_back() {
        let dir = std::env::temp_dir().join(format!("strata_kvmem_store_spill_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let b0 = block((1, 0), 0);
        let bsize = b0.bytes;
        let slot = (bsize + 1024).next_multiple_of(crate::kvmem::spill::ALIGN);
        let mut s = BlockStore::with_spill(2 * bsize, Some(&dir), 4 * slot, slot, 42).unwrap();
        let b1 = block((1, 1), 0);
        let b2 = block((1, 2), 0);
        s.insert(b0.clone(), &HashSet::new()).unwrap();
        s.insert(b1.clone(), &HashSet::new()).unwrap();
        s.insert(b2.clone(), &HashSet::new()).unwrap();
        assert_eq!(s.len(), 2);
        assert_eq!(s.evictions(), 1);
        assert_eq!(s.spill_used_slots(), 1);
        assert_eq!(s.spill_capacity_slots(), 4);
        assert_eq!(s.spill_writes(), 1);
        // (1,0) was evicted to the spill file; `load_many` reads it back (evicting the next LRU block) with exact
        // content and leaves the disk copy in place.
        assert!(s.contains((1, 0)));
        let loaded = s.load_many(&[(1, 0), (1, 1)]).unwrap();
        assert_eq!(loaded.len(), 2, "in-memory (1,1) and spilled (1,0) are both returned");
        let got = loaded.get(&(1, 0)).unwrap();
        assert_eq!(got.key, b0.key);
        assert_eq!(got.k, b0.k);
        assert_eq!(got.v, b0.v);
        assert_eq!(got.mean_k, b0.mean_k);
        assert!(s.entries.contains_key(&(1, 0)));
        assert_eq!(s.spill_writes(), 2, "only the evicted in-memory block (1,1) is written");
        assert_eq!(s.spill_reads(), 1);
        assert_eq!(s.spill_used_slots(), 2);
        // A block that is already backed by the spill file is not rewritten when evicted again.
        assert!(s.touch((1, 2)));
        let b3 = block((1, 3), 0);
        s.insert(b3, &HashSet::new()).unwrap();
        assert_eq!(s.spill_writes(), 2, "evicting spill-backed (1,0) only touches its LRU entry");
        // Removing the workspace frees memory and spill slots.
        s.remove_workspace(1);
        assert_eq!(s.spill_used_slots(), 0);
        assert!(s.is_empty());
        std::fs::remove_dir_all(&dir).ok();
    }
}
