//! KVMem block records: consecutive workspace tokens kept as raw K/V (f16) plus the Mean-K index summary.

use super::index::mean_k;

/// `(workspace id, logical block index)` — the key of a block in the store.
pub type BlockKey = (u64, u32);

/// Geometry of the model/cache the blocks and the view kernel are built for.
#[derive(Clone, Debug)]
pub struct KvGeom {
    /// Number of full-attention layers that have a KV cache (the main engine's attention layers).
    pub n_attn: usize,
    pub nkv: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub rope_base: f32,
}

impl KvGeom {
    pub fn row_elems(&self) -> usize { self.nkv * self.head_dim }
}

/// One block of up to `block_tokens` consecutive workspace tokens.
///
/// `k` is the position-independent raw key (QK-norm applied, RoPE not yet applied) and `v` is the value, both kept as
/// f16 bits per attention layer in `[token][kv head][head_dim]` order. `mean_k` holds the Mean-K vector of each
/// sampled attention layer as f16 bits (aligned with `LayerSample` resolution in
/// [`super::index::sample_layers`]).
#[derive(Clone, Debug)]
pub struct KvBlock {
    pub key: BlockKey,
    pub tokens: Vec<u32>,
    pub pos0: usize,
    pub k: Vec<Vec<u16>>,
    pub v: Vec<Vec<u16>>,
    pub mean_k: Vec<Vec<u16>>,
    pub bytes: usize,
}

impl KvBlock {
    /// Builds a block and its Mean-K summaries. `sample` holds indices into the attention-layer list.
    pub fn new(key: BlockKey, tokens: Vec<u32>, pos0: usize, k: Vec<Vec<u16>>, v: Vec<Vec<u16>>, sample: &[usize], geom: &KvGeom) -> anyhow::Result<Self> {
        let row = geom.row_elems();
        let want = tokens.len() * row;
        anyhow::ensure!(k.len() == geom.n_attn && v.len() == geom.n_attn,
            "kvmem block: {} K / {} V layers, expected {}", k.len(), v.len(), geom.n_attn);
        for (ai, (kl, vl)) in k.iter().zip(&v).enumerate() {
            anyhow::ensure!(kl.len() == want && vl.len() == want,
                "kvmem block: layer {ai} has {} K / {} V values, expected {want}", kl.len(), vl.len());
        }
        let mut mean_ks = Vec::with_capacity(sample.len());
        for &ai in sample {
            anyhow::ensure!(ai < geom.n_attn, "kvmem block: sample layer {ai} out of range");
            mean_ks.push(mean_k(&k[ai], tokens.len(), geom.nkv, geom.head_dim));
        }
        let bytes = tokens.len() * 4
            + k.iter().map(|l| l.len() * 2).sum::<usize>()
            + v.iter().map(|l| l.len() * 2).sum::<usize>()
            + mean_ks.iter().map(|m| m.len() * 2).sum::<usize>();
        Ok(KvBlock { key, tokens, pos0, k, v, mean_k: mean_ks, bytes })
    }

    pub fn len(&self) -> usize { self.tokens.len() }
    pub fn is_empty(&self) -> bool { self.tokens.is_empty() }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geom() -> KvGeom { KvGeom { n_attn: 2, nkv: 2, head_dim: 32, n_rot: 16, rope_base: 1e4 } }

    #[test]
    fn block_validates_shapes_and_sizes_bytes() {
        let g = geom();
        let row = g.row_elems();
        let k = vec![vec![0u16; 2 * row], vec![0u16; 2 * row]];
        let v = vec![vec![0u16; 2 * row], vec![0u16; 2 * row]];
        let b = KvBlock::new((7, 0), vec![1, 2], 0, k.clone(), v.clone(), &[0, 1], &g).unwrap();
        assert_eq!(b.len(), 2);
        assert_eq!(b.mean_k.len(), 2);
        let kv_bytes = 2 * 2 * (2 * row) * 2; // 2 layers x 2 sides x 2 tokens x row x 2 B
        let mean_bytes = 2 * row * 2;
        assert_eq!(b.bytes, 2 * 4 + kv_bytes + mean_bytes);
        assert!(KvBlock::new((7, 0), vec![1, 2], 0, k, v, &[0, 5], &g).is_err());
        assert!(KvBlock::new((7, 0), vec![1, 2, 3], 0, vec![vec![0u16; 2 * row], vec![0u16; 2 * row]], vec![vec![0u16; 2 * row], vec![0u16; 2 * row]], &[0], &g).is_err());
    }
}
