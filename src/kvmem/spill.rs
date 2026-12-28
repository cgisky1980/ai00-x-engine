//! NVMe / disk second-level block store (`STRATKM` file layout, runtime spill).
//!
//! Blocks evicted from the host-memory `BlockStore` are written into fixed-size slots of a `STRATKM` file instead of
//! being dropped, and are loaded back when a plan touches them. The file starts with a 64-byte header (magic,
//! version, geometry fingerprint, slot size, slot count) followed by `n_slots` slots of `slot_bytes` each.

use super::block::{BlockKey, KvBlock};
use anyhow::{ensure, Context};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

pub const MAGIC: &[u8; 8] = b"STRATKM\0";
pub const VERSION: u32 = 1;
const HEADER_LEN: usize = 64;

/// Stable fingerprint of the block layout the file holds (geometry, block size, sampled layers, slot size).
pub fn fingerprint(geom: &super::block::KvGeom, block_tokens: usize, sample: &[usize], slot_bytes: usize) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |x: u64| {
        h ^= x;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    for &x in &[geom.n_attn as u64, geom.nkv as u64, geom.head_dim as u64, geom.n_rot as u64, geom.rope_base.to_bits() as u64, block_tokens as u64, slot_bytes as u64] {
        mix(x);
    }
    for &s in sample {
        mix(s as u64);
    }
    h
}

struct SpillLoc {
    slot: u32,
    bytes: u32,
}

/// Lightweight metadata of a spilled block kept in memory so planning can score it without reading the K/V back.
#[derive(Clone, Debug)]
pub struct BlockMeta {
    pub len: usize,
    pub pos0: usize,
    pub mean_k: Vec<Vec<f32>>,
    pub bytes: usize,
}

/// Disk-backed slots holding evicted blocks (LRU inside the spill budget).
pub struct SpillStore {
    file: File,
    path: PathBuf,
    slot_bytes: usize,
    n_slots: usize,
    free: Vec<u32>,
    map: HashMap<BlockKey, SpillLoc>,
    metas: HashMap<BlockKey, BlockMeta>,
    by_use: BTreeMap<u64, BlockKey>,
    tick: u64,
    writes: u64,
    evictions: u64,
}

impl SpillStore {
    /// Creates (or truncates) the `STRATKM` file in `dir` and sizes it for `n_slots` slots of `slot_bytes` each.
    pub fn open(dir: &Path, slot_bytes: usize, n_slots: usize, fp: u64) -> anyhow::Result<Self> {
        ensure!(slot_bytes >= 16 && slot_bytes <= u32::MAX as usize, "kvmem nvme: bad slot size {slot_bytes}");
        ensure!(n_slots > 0 && n_slots <= u32::MAX as usize, "kvmem nvme: no slots");
        std::fs::create_dir_all(dir).with_context(|| format!("kvmem nvme: cannot create {}", dir.display()))?;
        let mut path = dir.join("kvmem.stratkm");
        let open = |p: &Path| File::options().read(true).write(true).create(true).truncate(true).open(p);
        let mut file = match open(&path) {
            Ok(f) => f,
            Err(_) => {
                // A previous process may still hold a mapped section of the old file (Windows error 1224): drop it and
                // retry, and as a last resort spill into a per-process file.
                let _ = std::fs::remove_file(&path);
                match open(&path) {
                    Ok(f) => f,
                    Err(_) => {
                        path = dir.join(format!("kvmem.{}.stratkm", std::process::id()));
                        open(&path).with_context(|| format!("kvmem nvme: cannot open {}", path.display()))?
                    }
                }
            }
        };
        let mut header = [0u8; HEADER_LEN];
        header[..8].copy_from_slice(MAGIC);
        header[8..12].copy_from_slice(&VERSION.to_le_bytes());
        header[12..20].copy_from_slice(&fp.to_le_bytes());
        header[20..24].copy_from_slice(&(slot_bytes as u32).to_le_bytes());
        header[24..28].copy_from_slice(&(n_slots as u32).to_le_bytes());
        file.write_all(&header)?;
        file.set_len((HEADER_LEN + slot_bytes * n_slots) as u64)?;
        Ok(SpillStore {
            file, path, slot_bytes, n_slots,
            free: (0..n_slots as u32).rev().collect(),
            map: HashMap::new(), metas: HashMap::new(), by_use: BTreeMap::new(), tick: 0, writes: 0, evictions: 0,
        })
    }

    pub fn path(&self) -> &Path { &self.path }
    pub fn slot_bytes(&self) -> usize { self.slot_bytes }
    pub fn n_slots(&self) -> usize { self.n_slots }
    pub fn used_slots(&self) -> usize { self.map.len() }
    pub fn used_bytes(&self) -> usize { self.map.values().map(|l| l.bytes as usize).sum() }
    pub fn capacity_bytes(&self) -> usize { self.slot_bytes * self.n_slots }
    pub fn writes(&self) -> u64 { self.writes }
    pub fn evictions(&self) -> u64 { self.evictions }
    pub fn contains(&self, key: BlockKey) -> bool { self.map.contains_key(&key) }

    fn slot_offset(&self, slot: u32) -> u64 { (HEADER_LEN + slot as usize * self.slot_bytes) as u64 }

    fn alloc_slot(&mut self) -> Option<u32> {
        if let Some(s) = self.free.pop() { return Some(s); }
        // Evict the least recently used spilled block.
        let victim = self.by_use.iter().next().map(|(&t, &k)| (t, k))?;
        self.by_use.remove(&victim.0);
        let loc = self.map.remove(&victim.1)?;
        self.metas.remove(&victim.1);
        self.evictions += 1;
        Some(loc.slot)
    }

    /// Writes `block` into a slot (replacing any old copy of the same key). Returns false when the block does not fit.
    pub fn put(&mut self, block: &KvBlock) -> anyhow::Result<bool> {
        let data = encode_block(block)?;
        if 4 + data.len() > self.slot_bytes {
            return Ok(false);
        }
        if self.map.contains_key(&block.key) {
            self.remove(block.key);
        }
        let Some(slot) = self.alloc_slot() else { return Ok(false); };
        let off = self.slot_offset(slot);
        self.file.seek(SeekFrom::Start(off))?;
        self.file.write_all(&(data.len() as u32).to_le_bytes())?;
        self.file.write_all(&data)?;
        let tick = self.tick + 1;
        self.tick = tick;
        self.map.insert(block.key, SpillLoc { slot, bytes: (4 + data.len()) as u32 });
        self.metas.insert(block.key, BlockMeta { len: block.tokens.len(), pos0: block.pos0, mean_k: block.mean_k.clone(), bytes: block.bytes });
        self.by_use.insert(tick, block.key);
        self.writes += 1;
        Ok(true)
    }

    /// Metadata of a spilled block (kept in memory; lets planning score blocks without reading them back).
    pub fn meta(&self, key: BlockKey) -> Option<&BlockMeta> { self.metas.get(&key) }

    /// Reads the block for `key` (if spilled) and frees its slot; the caller moves it back into memory.
    pub fn take(&mut self, key: BlockKey) -> anyhow::Result<Option<KvBlock>> {
        let Some(loc) = self.map.remove(&key) else { return Ok(None); };
        self.metas.remove(&key);
        // Drop the LRU entry for this key.
        if let Some((&t, _)) = self.by_use.iter().find(|(_, k)| **k == key) { self.by_use.remove(&t); }
        let mut len = [0u8; 4];
        self.file.seek(SeekFrom::Start(self.slot_offset(loc.slot)))?;
        self.file.read_exact(&mut len)?;
        let n = u32::from_le_bytes(len) as usize;
        ensure!(n > 0 && 4 + n <= self.slot_bytes, "kvmem nvme: corrupt slot length {n}");
        let mut data = vec![0u8; n];
        self.file.read_exact(&mut data)?;
        self.free.push(loc.slot);
        decode_block(key, &data).map(Some)
    }

    pub fn remove(&mut self, key: BlockKey) {
        if let Some(loc) = self.map.remove(&key) {
            if let Some((&t, _)) = self.by_use.iter().find(|(_, k)| **k == key) { self.by_use.remove(&t); }
            self.free.push(loc.slot);
        }
        self.metas.remove(&key);
    }

    pub fn remove_workspace(&mut self, ws: u64) -> usize {
        let keys: Vec<BlockKey> = self.map.keys().copied().filter(|k| k.0 == ws).collect();
        for k in &keys { self.remove(*k); }
        keys.len()
    }
}

fn put_u32(out: &mut Vec<u8>, v: u32) { out.extend_from_slice(&v.to_le_bytes()); }
fn put_u64(out: &mut Vec<u8>, v: u64) { out.extend_from_slice(&v.to_le_bytes()); }

fn encode_block(block: &KvBlock) -> anyhow::Result<Vec<u8>> {
    let n = block.tokens.len();
    let mut out = Vec::with_capacity(block.bytes + 64);
    put_u64(&mut out, block.key.0);
    put_u32(&mut out, block.key.1);
    put_u64(&mut out, block.pos0 as u64);
    put_u32(&mut out, n as u32);
    for &t in &block.tokens { put_u32(&mut out, t); }
    put_u32(&mut out, block.k.len() as u32);
    for (kl, vl) in block.k.iter().zip(&block.v) {
        ensure!(kl.len() == vl.len(), "kvmem nvme: K/V layer length mismatch");
        put_u32(&mut out, kl.len() as u32);
        for &x in kl { out.extend_from_slice(&x.to_le_bytes()); }
        for &x in vl { out.extend_from_slice(&x.to_le_bytes()); }
    }
    put_u32(&mut out, block.mean_k.len() as u32);
    for m in &block.mean_k {
        put_u32(&mut out, m.len() as u32);
        for &x in m { out.extend_from_slice(&x.to_le_bytes()); }
    }
    Ok(out)
}

fn decode_block(key: BlockKey, data: &[u8]) -> anyhow::Result<KvBlock> {
    let mut at = 0usize;
    let rd_u32 = |at: &mut usize| -> anyhow::Result<u32> {
        ensure!(*at + 4 <= data.len(), "kvmem nvme: truncated block record");
        let v = u32::from_le_bytes(data[*at..*at + 4].try_into().unwrap());
        *at += 4;
        Ok(v)
    };
    let rd_u64 = |at: &mut usize| -> anyhow::Result<u64> {
        ensure!(*at + 8 <= data.len(), "kvmem nvme: truncated block record");
        let v = u64::from_le_bytes(data[*at..*at + 8].try_into().unwrap());
        *at += 8;
        Ok(v)
    };
    let ws = rd_u64(&mut at)?;
    let bi = rd_u32(&mut at)?;
    ensure!((ws, bi) == key, "kvmem nvme: record key ({ws}, {bi}) != {key:?}");
    let pos0 = rd_u64(&mut at)? as usize;
    let ntok = rd_u32(&mut at)? as usize;
    ensure!(ntok * 4 <= data.len() - at, "kvmem nvme: truncated tokens");
    let mut tokens = Vec::with_capacity(ntok);
    for _ in 0..ntok { tokens.push(rd_u32(&mut at)?); }
    let n_attn = rd_u32(&mut at)? as usize;
    let mut k = Vec::with_capacity(n_attn);
    let mut v = Vec::with_capacity(n_attn);
    for _ in 0..n_attn {
        let len = rd_u32(&mut at)? as usize;
        ensure!(len * 2 <= data.len() - at, "kvmem nvme: truncated K layer");
        let mut kl = Vec::with_capacity(len);
        for _ in 0..len {
            kl.push(u16::from_le_bytes([data[at], data[at + 1]]));
            at += 2;
        }
        ensure!(len * 2 <= data.len() - at, "kvmem nvme: truncated V layer");
        let mut vl = Vec::with_capacity(len);
        for _ in 0..len {
            vl.push(u16::from_le_bytes([data[at], data[at + 1]]));
            at += 2;
        }
        k.push(kl);
        v.push(vl);
    }
    let n_mean = rd_u32(&mut at)? as usize;
    let mut mean_k = Vec::with_capacity(n_mean);
    for _ in 0..n_mean {
        let len = rd_u32(&mut at)? as usize;
        ensure!(len * 4 <= data.len() - at, "kvmem nvme: truncated Mean-K");
        let mut m = Vec::with_capacity(len);
        for _ in 0..len {
            m.push(f32::from_le_bytes(data[at..at + 4].try_into().unwrap()));
            at += 4;
        }
        mean_k.push(m);
    }
    ensure!(at == data.len(), "kvmem nvme: trailing bytes in block record");
    let bytes = tokens.len() * 4
        + k.iter().map(|l| l.len() * 2).sum::<usize>()
        + v.iter().map(|l| l.len() * 2).sum::<usize>()
        + mean_k.iter().map(|m| m.len() * 4).sum::<usize>();
    Ok(KvBlock { key, tokens, pos0, k, v, mean_k, bytes })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kvmem::block::KvGeom;
    use crate::kvmem::index::sample_layers;
    use crate::kvmem::LayerSample;

    fn geom() -> KvGeom { KvGeom { n_attn: 2, nkv: 1, head_dim: 32, n_rot: 16, rope_base: 1e4 } }

    fn block(key: BlockKey, seed: u16) -> KvBlock {
        let g = geom();
        let row = g.row_elems();
        let sample = sample_layers(g.n_attn, &LayerSample::All);
        let k: Vec<Vec<u16>> = (0..g.n_attn).map(|ai| (0..4 * row).map(|i| seed.wrapping_add((ai * row + i) as u16)).collect()).collect();
        let v: Vec<Vec<u16>> = (0..g.n_attn).map(|_| (0..4 * row).map(|i| seed.wrapping_mul(3).wrapping_add(i as u16)).collect()).collect();
        KvBlock::new(key, (0..4).map(|i| i as u32 + key.1 * 4).collect(), key.1 as usize * 4, k, v, &sample, &g).unwrap()
    }

    #[test]
    fn stratkm_spills_reads_back_and_evicts_lru() {
        let dir = std::env::temp_dir().join(format!("strata_kvmem_spill_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let g = geom();
        let sample = sample_layers(g.n_attn, &LayerSample::All);
        let b0 = block((1, 0), 7);
        let slot = (b0.bytes + 512).next_multiple_of(256);
        let fp = fingerprint(&g, 4, &sample, slot);
        let mut s = SpillStore::open(&dir, slot, 2, fp).unwrap();
        assert_eq!(s.path().file_name().unwrap(), "kvmem.stratkm");
        assert!(s.put(&b0).unwrap());
        let b1 = block((1, 1), 11);
        assert!(s.put(&b1).unwrap());
        assert_eq!(s.used_slots(), 2);
        // A third block evicts the LRU spilled one (b0).
        let b2 = block((1, 2), 13);
        assert!(s.put(&b2).unwrap());
        assert_eq!(s.used_slots(), 2);
        assert_eq!(s.evictions(), 1);
        assert!(!s.contains((1, 0)));
        assert!(s.contains((1, 1)) && s.contains((1, 2)));
        // Taking b1 frees its slot and returns the exact block.
        let got = s.take((1, 1)).unwrap().unwrap();
        assert_eq!(got.key, b1.key);
        assert_eq!(got.tokens, b1.tokens);
        assert_eq!(got.k, b1.k);
        assert_eq!(got.v, b1.v);
        assert_eq!(got.mean_k, b1.mean_k);
        assert_eq!(got.bytes, b1.bytes);
        assert!(!s.contains((1, 1)));
        assert_eq!(s.remove_workspace(1), 1);
        assert_eq!(s.used_slots(), 0);
        // Header is a valid STRATKM v1 header with the fingerprint.
        let mut h = [0u8; HEADER_LEN];
        File::open(s.path()).unwrap().read_exact(&mut h).unwrap();
        assert_eq!(&h[..8], MAGIC);
        assert_eq!(u32::from_le_bytes(h[8..12].try_into().unwrap()), VERSION);
        assert_eq!(u64::from_le_bytes(h[12..20].try_into().unwrap()), fp);
        assert_eq!(u32::from_le_bytes(h[20..24].try_into().unwrap()) as usize, slot);
        assert_eq!(u32::from_le_bytes(h[24..28].try_into().unwrap()) as usize, 2);
        std::fs::remove_dir_all(&dir).ok();
    }
}
