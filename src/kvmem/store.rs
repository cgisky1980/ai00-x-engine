//! Host-memory block store with a byte budget and LRU eviction.

use super::block::{BlockKey, KvBlock};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

struct Entry {
    block: Arc<KvBlock>,
    last_used: u64,
    bytes: usize,
}

/// Sealed blocks of all workspaces, bounded by `budget_bytes`. Eviction removes the least-recently-used block that is
/// not in the caller's protected set; a block evicted from here is simply skipped by later plans (the workspace keeps
/// its token history for prefix matching).
pub struct BlockStore {
    budget_bytes: usize,
    used_bytes: usize,
    tick: u64,
    evictions: u64,
    entries: HashMap<BlockKey, Entry>,
    by_use: BTreeMap<u64, BlockKey>,
}

impl BlockStore {
    pub fn new(budget_bytes: usize) -> Self {
        BlockStore { budget_bytes, used_bytes: 0, tick: 0, evictions: 0, entries: HashMap::new(), by_use: BTreeMap::new() }
    }

    pub fn budget_bytes(&self) -> usize { self.budget_bytes }
    pub fn used_bytes(&self) -> usize { self.used_bytes }
    pub fn evictions(&self) -> u64 { self.evictions }
    pub fn len(&self) -> usize { self.entries.len() }
    pub fn is_empty(&self) -> bool { self.entries.is_empty() }
    pub fn get(&self, key: BlockKey) -> Option<Arc<KvBlock>> { self.entries.get(&key).map(|e| e.block.clone()) }
    pub fn contains(&self, key: BlockKey) -> bool { self.entries.contains_key(&key) }

    /// Inserts a block (replacing an existing one at the same key), evicting LRU blocks not in `protected` until it
    /// fits. Fails when the block alone is larger than the budget or only protected blocks could be freed.
    pub fn insert(&mut self, block: KvBlock, protected: &HashSet<BlockKey>) -> anyhow::Result<Arc<KvBlock>> {
        let key = block.key;
        let bytes = block.bytes;
        anyhow::ensure!(bytes <= self.budget_bytes, "kvmem block of {bytes} B exceeds the store budget of {} B", self.budget_bytes);
        if let Some(old) = self.remove_entry(key) { self.used_bytes -= old.bytes; }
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
        let e = self.remove_entry(key)?;
        self.used_bytes -= e.bytes;
        Some(e.block)
    }

    fn remove_entry(&mut self, key: BlockKey) -> Option<Entry> {
        let e = self.entries.remove(&key)?;
        self.by_use.remove(&e.last_used);
        Some(e)
    }

    /// Removes every block of workspace `ws`; returns how many were removed.
    pub fn remove_workspace(&mut self, ws: u64) -> usize {
        let keys: Vec<BlockKey> = self.entries.keys().copied().filter(|k| k.0 == ws).collect();
        for k in &keys {
            if let Some(e) = self.remove_entry(*k) { self.used_bytes -= e.bytes; }
        }
        keys.len()
    }

    /// Evicts LRU blocks (not in `protected`) until `used_bytes + extra <= budget_bytes`.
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
}
