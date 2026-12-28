//! View planning: choose recent / sink / Mean-K history blocks within the view budget.

use super::block::KvBlock;
use super::index::{score_candidates, QueryVectors};
use std::sync::Arc;

/// Planning limits (the `--kvmem-*` budget knobs).
#[derive(Clone, Debug)]
pub struct PlanConfig {
    pub block_tokens: usize,
    pub budget_tokens: usize,
    pub gen_budget: usize,
    pub sink_tokens: usize,
    pub recent_tokens: usize,
}

/// One step's execution view: the selected blocks in chronological order plus what the selection is made of.
#[derive(Clone, Debug, Default)]
pub struct ViewPlan {
    pub blocks: Vec<Arc<KvBlock>>,
    pub view_tokens: usize,
    pub sink_tokens: usize,
    pub recent_tokens: usize,
    pub selected_tokens: usize,
    /// Candidate block indices (into the input `blocks`) and their Mean-K scores, highest first.
    pub candidate_scores: Vec<(usize, f32)>,
    /// The view budget actually available: `min(budget_tokens, ctx - query_len - gen_budget)`.
    pub max_view_tokens: usize,
}

/// Chooses the execution view for one step.
///
/// Priority: the newest `recent_tokens` tokens, then the first `sink_tokens` tokens, then remaining blocks by Mean-K
/// score, all within `min(budget_tokens, ctx - query_len - gen_budget)`. Blocks are always selected whole and the
/// result is chronological; the current query is not part of the workspace and is prefilled after the view.
pub fn plan_view(
    blocks: &[Arc<KvBlock>],
    cfg: &PlanConfig,
    query: &QueryVectors,
    nkv: usize,
    hd: usize,
    query_len: usize,
    ctx: usize,
) -> ViewPlan {
    let max_view = cfg.budget_tokens.min(ctx.saturating_sub(query_len + cfg.gen_budget));
    let nb = blocks.len();
    let mut plan = ViewPlan { max_view_tokens: max_view, ..Default::default() };
    if nb == 0 || max_view == 0 { return plan; }
    let mut chosen = vec![false; nb];
    let mut recent_set = vec![false; nb];
    let mut sink_set = vec![false; nb];
    let mut total = 0usize;

    // 1) recent: newest blocks first, up to recent_tokens.
    let mut recent_cov = 0usize;
    for i in (0..nb).rev() {
        if recent_cov >= cfg.recent_tokens { break; }
        let len = blocks[i].len();
        if len == 0 { continue; }
        if total + len > max_view { break; }
        chosen[i] = true;
        recent_set[i] = true;
        total += len;
        recent_cov += len;
    }

    // 2) sink: from the start, up to sink_tokens (blocks already chosen by recent count toward the target).
    let mut sink_cov = 0usize;
    for i in 0..nb {
        if sink_cov >= cfg.sink_tokens { break; }
        let len = blocks[i].len();
        if len == 0 { continue; }
        if chosen[i] { sink_cov += len; continue; }
        if total + len > max_view { break; }
        chosen[i] = true;
        sink_set[i] = true;
        total += len;
        sink_cov += len;
    }

    // 3) remaining history by Mean-K score.
    let cand_idx: Vec<usize> = (0..nb).filter(|&i| !chosen[i]).collect();
    let cand_refs: Vec<&KvBlock> = cand_idx.iter().map(|&i| blocks[i].as_ref()).collect();
    let scores = score_candidates(&cand_refs, query, nkv, hd);
    let mut order: Vec<usize> = (0..cand_idx.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(cand_idx[a].cmp(&cand_idx[b])));
    for &oi in &order {
        let i = cand_idx[oi];
        let len = blocks[i].len();
        if len == 0 { continue; }
        if total + len <= max_view {
            chosen[i] = true;
            total += len;
        }
    }

    for i in 0..nb {
        if !chosen[i] { continue; }
        let len = blocks[i].len();
        plan.view_tokens += len;
        if sink_set[i] { plan.sink_tokens += len; } else if recent_set[i] { plan.recent_tokens += len; }
        plan.selected_tokens = plan.view_tokens - plan.sink_tokens - plan.recent_tokens;
        plan.blocks.push(blocks[i].clone());
    }
    let mut candidate_scores: Vec<(usize, f32)> = cand_idx.iter().enumerate().map(|(oi, &i)| (i, scores[oi])).collect();
    candidate_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    plan.candidate_scores = candidate_scores;
    plan
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kvmem::block::KvGeom;
    use crate::kvmem::index::LayerSample;

    fn geom() -> KvGeom { KvGeom { n_attn: 2, nkv: 2, head_dim: 32, n_rot: 16, rope_base: 1e4 } }

    /// Block 5 has raw K = 100 everywhere, other blocks 0: a query of ones ranks block 5 first by Mean-K.
    fn make_blocks(n: usize, block_tokens: usize, geom: &KvGeom) -> Vec<Arc<KvBlock>> {
        let row = geom.row_elems();
        let sample = crate::kvmem::index::sample_layers(geom.n_attn, &LayerSample::All);
        (0..n).map(|bi| {
            let mut k = vec![Vec::new(); geom.n_attn];
            let mut v = vec![Vec::new(); geom.n_attn];
            let val = if bi == 5 { 100.0f32 } else { 0.0f32 };
            for _ in 0..block_tokens {
                for ai in 0..geom.n_attn {
                    for _ in 0..row {
                        k[ai].push(half::f16::from_f32(val).to_bits());
                        v[ai].push(half::f16::from_f32(0.5).to_bits());
                    }
                }
            }
            let tokens: Vec<u32> = (0..block_tokens).map(|t| (bi * block_tokens + t) as u32).collect();
            Arc::new(KvBlock::new((1, bi as u32), tokens, bi * block_tokens, k, v, &sample, geom).unwrap())
        }).collect()
    }

    fn query(value: f32, geom: &KvGeom) -> QueryVectors {
        let row = geom.row_elems();
        let sample = crate::kvmem::index::sample_layers(geom.n_attn, &LayerSample::All);
        QueryVectors::new(vec![vec![value; row]; sample.len()], 1)
    }

    #[test]
    fn recent_sink_and_mean_k_fill_the_budget() {
        let g = geom();
        let blocks = make_blocks(10, 4, &g);
        // Blocks 1..7 are candidates; the query of ones ranks block 5 first by Mean-K.
        let cfg = PlanConfig { block_tokens: 4, budget_tokens: 20, gen_budget: 0, sink_tokens: 4, recent_tokens: 8 };
        let plan = plan_view(&blocks, &cfg, &query(1.0, &g), g.nkv, g.head_dim, 4, 100);
        assert_eq!(plan.view_tokens, 20);
        assert_eq!(plan.recent_tokens, 8);
        assert_eq!(plan.sink_tokens, 4);
        assert_eq!(plan.selected_tokens, 8);
        let idx: Vec<u32> = plan.blocks.iter().map(|b| b.key.1).collect();
        assert_eq!(idx.len(), 5);
        assert!(idx.contains(&0), "sink block 0 must be selected");
        assert!(idx.contains(&9) && idx.contains(&8), "recent blocks 8, 9 must be selected");
        assert!(idx.contains(&5), "top Mean-K block 5 must be selected");
        assert_eq!(plan.candidate_scores.first().map(|x| x.0), Some(5));
        assert!(idx.windows(2).all(|w| w[0] < w[1]), "blocks must be chronological");
        assert_eq!(plan.blocks.iter().map(|b| b.len()).sum::<usize>(), 20);
    }

    #[test]
    fn short_history_overlap_and_tight_ctx_prioritise_recent() {
        let g = geom();
        let blocks = make_blocks(2, 4, &g);
        let cfg = PlanConfig { block_tokens: 4, budget_tokens: 32, gen_budget: 0, sink_tokens: 4, recent_tokens: 8 };
        let plan = plan_view(&blocks, &cfg, &query(1.0, &g), g.nkv, g.head_dim, 1, 100);
        assert_eq!(plan.view_tokens, 8);
        assert_eq!(plan.recent_tokens, 8);
        assert_eq!(plan.sink_tokens, 0);
        // Only one block fits in ctx: recent (the newest block) wins over sink.
        let tight = PlanConfig { block_tokens: 4, budget_tokens: 32, gen_budget: 2, sink_tokens: 4, recent_tokens: 8 };
        let plan = plan_view(&blocks, &tight, &query(1.0, &g), g.nkv, g.head_dim, 2, 8); // max_view = 4
        assert_eq!(plan.max_view_tokens, 4);
        assert_eq!(plan.view_tokens, 4);
        assert_eq!(plan.recent_tokens, 4);
        assert_eq!(plan.sink_tokens, 0);
        assert_eq!(plan.blocks[0].key.1, 1);
        // No room at all: empty view.
        let plan = plan_view(&blocks, &tight, &query(1.0, &g), g.nkv, g.head_dim, 8, 8);
        assert_eq!(plan.view_tokens, 0);
        assert!(plan.blocks.is_empty());
    }
}
