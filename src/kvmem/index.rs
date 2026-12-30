//! Mean-K block index: block summaries and query-conditioned scoring on the CPU.

use super::block::KvBlock;

/// Which attention layers take part in Mean-K scoring. `List` holds indices into the attention-layer list
/// (`0..n_attn`), not model layer ids.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LayerSample {
    Spread(usize),
    All,
    List(Vec<usize>),
}

/// Resolves `layers` to sorted, deduplicated indices into the attention-layer list.
///
/// `Spread(3)` keeps the Phase 0 choice: first, middle and last attention layer (`0`, `n/2`, `n - 1`).
pub fn sample_layers(n_attn: usize, layers: &LayerSample) -> Vec<usize> {
    let mut v: Vec<usize> = match layers {
        LayerSample::All => (0..n_attn).collect(),
        LayerSample::List(l) => l.iter().copied().filter(|&i| i < n_attn).collect(),
        LayerSample::Spread(k) => {
            let k = (*k).min(n_attn);
            if k == 0 { Vec::new() }
            else if k == 1 { vec![0] }
            else if k == 3 && n_attn >= 3 { vec![0, n_attn / 2, n_attn - 1] }
            else { (0..k).map(|i| i * (n_attn - 1) / (k - 1)).collect() }
        }
    };
    v.sort_unstable();
    v.dedup();
    v
}

/// Mean of the raw K rows of one attention layer (`n_tokens` rows of `nkv * head_dim` f16 values), stored as f16
/// bits to halve the index footprint (`4 B -> 2 B` per element; scoring decodes to f32).
pub fn mean_k(raw_k: &[u16], n_tokens: usize, nkv: usize, hd: usize) -> Vec<u16> {
    let row = nkv * hd;
    let mut out = vec![0f32; row];
    if n_tokens == 0 { return vec![0u16; row]; }
    for t in 0..n_tokens {
        let base = t * row;
        for j in 0..row {
            out[j] += half::f16::from_bits(raw_k[base + j]).to_f32();
        }
    }
    let inv = 1.0 / n_tokens as f32;
    out.into_iter().map(|v| half::f16::from_f32(v * inv).to_bits()).collect()
}

/// Query-side raw vectors for Mean-K scoring: per sampled attention layer, `q_tokens` rows of `nkv * head_dim`
/// f32 values (raw Q after QK-norm / before RoPE; raw K of the query tokens is an acceptable proxy).
#[derive(Clone, Debug, Default)]
pub struct QueryVectors {
    pub data: Vec<Vec<f32>>,
    pub q_tokens: usize,
}

impl QueryVectors {
    pub fn new(data: Vec<Vec<f32>>, q_tokens: usize) -> Self { QueryVectors { data, q_tokens } }
    pub fn is_empty(&self) -> bool { self.q_tokens == 0 || self.data.is_empty() }
}

/// Mean-K block scores over the given candidate blocks: for each sampled layer, query token and KV head a softmax
/// over the candidates of `q . mean_k / sqrt(hd)`, summed over query tokens and averaged over layers and heads.
///
/// Matches the Phase 0 probe formula. Blocks whose `mean_k` is shorter than the query's sampled layers are scored
/// over the layers both sides share.
pub fn score_candidates(cands: &[&KvBlock], query: &QueryVectors, nkv: usize, hd: usize) -> Vec<f32> {
    let n = cands.len();
    let mut score = vec![0f32; n];
    if n == 0 || query.is_empty() || nkv == 0 || hd == 0 { return score; }
    let row = nkv * hd;
    let inv = 1.0 / (hd as f32).sqrt();
    let samples = query.data.len().min(cands.iter().map(|b| b.mean_k.len()).min().unwrap_or(0));
    let q_tokens = query.q_tokens.min(query.data.iter().map(|d| d.len() / row).min().unwrap_or(0));
    if samples == 0 || q_tokens == 0 { return score; }
    let mut s = vec![0f32; n];
    for si in 0..samples {
        for t in 0..q_tokens {
            let qrow = &query.data[si][t * row..t * row + row];
            for g in 0..nkv {
                let qv = &qrow[g * hd..g * hd + hd];
                for (bi, b) in cands.iter().enumerate() {
                    let kv = &b.mean_k[si][g * hd..g * hd + hd];
                    let mut d = 0f32;
                    for i in 0..hd { d += qv[i] * half::f16::from_bits(kv[i]).to_f32(); }
                    s[bi] = d * inv;
                }
                let mx = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0f32;
                for v in s.iter_mut() { *v = (*v - mx).exp(); sum += *v; }
                let inv_sum = 1.0 / sum.max(1e-30);
                for bi in 0..n { score[bi] += s[bi] * inv_sum; }
            }
        }
    }
    let norm = (samples * q_tokens * nkv).max(1) as f32;
    for v in &mut score { *v /= norm; }
    score
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spread_three_matches_phase0_choice() {
        assert_eq!(sample_layers(8, &LayerSample::Spread(3)), vec![0, 4, 7]);
        assert_eq!(sample_layers(2, &LayerSample::Spread(3)), vec![0, 1]);
        assert_eq!(sample_layers(4, &LayerSample::All), vec![0, 1, 2, 3]);
        assert_eq!(sample_layers(4, &LayerSample::List(vec![3, 1, 3, 9])), vec![1, 3]);
        assert_eq!(sample_layers(4, &LayerSample::Spread(0)), Vec::<usize>::new());
    }

    #[test]
    fn mean_k_averages_f16_rows() {
        let hd = 4usize;
        let nkv = 2usize;
        let row = nkv * hd;
        let mut raw = vec![0u16; 2 * row];
        for j in 0..row {
            raw[j] = half::f16::from_f32(2.0).to_bits();
            raw[row + j] = half::f16::from_f32(4.0).to_bits();
        }
        let m = mean_k(&raw, 2, nkv, hd);
        assert_eq!(m.len(), row);
        for v in m {
            let f = half::f16::from_bits(v).to_f32();
            assert!((f - 3.0).abs() < 1e-3, "f16 mean {f} should round to 3.0");
        }
    }
}
