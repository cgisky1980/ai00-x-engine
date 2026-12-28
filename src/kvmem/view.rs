//! View assembly: gather the selected blocks into a contiguous f16 staging buffer and write it into the KV caches.

use super::block::KvGeom;
use super::plan::ViewPlan;
use crate::backend::{Backend, Buf};

/// Contiguous execution-view rows ready for `kvmem_view_store_f16`: per attention layer, `n_tokens` rows of
/// `nkv * head_dim` f16 values (raw K and V bits, in view order).
pub struct ViewStaging {
    pub n_tokens: usize,
    pub nkv: usize,
    pub head_dim: usize,
    pub k: Vec<Vec<u16>>,
    pub v: Vec<Vec<u16>>,
}

/// Gathers the plan's blocks (chronological) into staging, keeping the stored f16 bits (no f32 conversion).
pub fn gather_view(plan: &ViewPlan, geom: &KvGeom) -> ViewStaging {
    let row = geom.row_elems();
    let n = plan.view_tokens;
    let mut k = Vec::with_capacity(geom.n_attn);
    let mut v = Vec::with_capacity(geom.n_attn);
    for ai in 0..geom.n_attn {
        let mut kk = Vec::with_capacity(n * row);
        let mut vv = Vec::with_capacity(n * row);
        for b in &plan.blocks {
            kk.extend_from_slice(&b.k[ai]);
            vv.extend_from_slice(&b.v[ai]);
        }
        k.push(kk);
        v.push(vv);
    }
    ViewStaging { n_tokens: n, nkv: geom.nkv, head_dim: geom.head_dim, k, v }
}

/// Reusable device staging for the view kernel (grown on demand, kept across steps).
pub struct ViewDevice {
    k: Option<Buf>,
    v: Option<Buf>,
    cap_elems: usize,
}

impl ViewDevice {
    pub fn new() -> Self { ViewDevice { k: None, v: None, cap_elems: 0 } }
    pub fn cap_elems(&self) -> usize { self.cap_elems }

    fn ensure(&mut self, backend: &dyn Backend, elems: usize) -> anyhow::Result<()> {
        if self.cap_elems < elems {
            let bytes = elems * std::mem::size_of::<u16>();
            self.k = Some(backend.alloc(bytes)?);
            self.v = Some(backend.alloc(bytes)?);
            self.cap_elems = elems;
        }
        Ok(())
    }

    /// Uploads `staging` and writes it into the attention-layer caches with `kvmem_view_store_f16`.
    ///
    /// `caches` holds `(kc, vc)` device pointers per attention layer, in the same order as `KvGeom::n_attn`.
    /// `step` points to the device `[pos0, 0]` i32 pair (normally `pos0 = 0`: the compact view starts at row 0).
    pub fn install(&mut self, backend: &dyn Backend, staging: &ViewStaging, caches: &[(u64, u64)], n_rot: usize, step: u64, base: f32) -> anyhow::Result<()> {
        let n_attn = staging.k.len();
        anyhow::ensure!(staging.v.len() == n_attn && caches.len() == n_attn,
            "kvmem install: {} K / {} V layers vs {} caches", n_attn, staging.v.len(), caches.len());
        let layer_elems = staging.n_tokens * staging.nkv * staging.head_dim;
        let total = layer_elems * n_attn;
        if total == 0 { return Ok(()); }
        self.ensure(backend, total)?;
        let kbuf = self.k.as_ref().expect("allocated above");
        let vbuf = self.v.as_ref().expect("allocated above");
        for li in 0..n_attn {
            anyhow::ensure!(staging.k[li].len() == layer_elems && staging.v[li].len() == layer_elems,
                "kvmem install: layer {li} has {} / {} values, expected {layer_elems}", staging.k[li].len(), staging.v[li].len());
            backend.put(&staging.k[li], kbuf, li * layer_elems)?;
            backend.put(&staging.v[li], vbuf, li * layer_elems)?;
        }
        for (li, &(kc, vc)) in caches.iter().enumerate() {
            let off = (li * layer_elems * std::mem::size_of::<u16>()) as u64;
            backend.kvmem_view_store_f16(kbuf.addr() + off, vbuf.addr() + off, kc, vc,
                staging.n_tokens, staging.nkv, staging.head_dim, n_rot, step, base)?;
        }
        Ok(())
    }
}

impl Default for ViewDevice {
    fn default() -> Self { Self::new() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kvmem::block::KvBlock;
    use crate::kvmem::index::LayerSample;
    use half::f16;
    use std::sync::Arc;

    #[test]
    fn gather_keeps_block_order_and_layer_values() {
        let geom = KvGeom { n_attn: 2, nkv: 1, head_dim: 32, n_rot: 16, rope_base: 1e4 };
        let row = geom.row_elems();
        let sample = crate::kvmem::index::sample_layers(geom.n_attn, &LayerSample::All);
        let mk = |bi: usize, tokens: Vec<u32>| -> Arc<KvBlock> {
            let mut k = vec![Vec::new(); geom.n_attn];
            let mut v = vec![Vec::new(); geom.n_attn];
            for (ti, _) in tokens.iter().enumerate() {
                let val = (bi * 10 + ti) as f32;
                for ai in 0..geom.n_attn {
                    for _ in 0..row {
                        k[ai].push(f16::from_f32(val + ai as f32 * 0.25).to_bits());
                        v[ai].push(f16::from_f32(-val).to_bits());
                    }
                }
            }
            Arc::new(KvBlock::new((1, bi as u32), tokens, bi * 4, k, v, &sample, &geom).unwrap())
        };
        let b0 = mk(0, vec![1, 2, 3, 4]);
        let b1 = mk(1, vec![5, 6, 7, 8]);
        let plan = ViewPlan { blocks: vec![b0, b1], view_tokens: 8, sink_tokens: 0, recent_tokens: 0, selected_tokens: 8, candidate_scores: vec![], max_view_tokens: 8 };
        let st = gather_view(&plan, &geom);
        let val = |u: u16| f16::from_bits(u).to_f32();
        assert_eq!(st.n_tokens, 8);
        assert_eq!(st.k.len(), 2);
        assert_eq!(st.k[0].len(), 8 * row);
        // Row 0 is block 0 token 0 (value 0); row 4 is block 1 token 0 (value 10).
        assert_eq!(val(st.k[0][0]), 0.0);
        assert_eq!(val(st.k[0][4 * row]), 10.0);
        assert_eq!(val(st.k[1][4 * row]), 10.25);
        assert_eq!(val(st.v[0][4 * row]), -10.0);
    }

    /// End to end through the GPU: `ViewDevice::install` uploads every layer's f16 staging slice and writes the cache
    /// rows exactly as `rope_neox` + per-row `kv_store` would on the f16-decoded values (skipped without a CUDA backend
    /// or on a non-f16 cache).
    #[test]
    fn install_writes_layers_through_the_view_kernel() {
        let Ok(backend) = crate::backend::open(Some("cuda"), 0) else {
            eprintln!("skipping kvmem install test: no CUDA backend");
            return;
        };
        let g = backend.as_ref();
        let geom = KvGeom { n_attn: 2, nkv: 2, head_dim: 64, n_rot: 16, rope_base: 1e4 };
        let row = geom.row_elems();
        let block_tokens = 4usize;
        let rows = 2 * block_tokens;
        let total = rows * row;
        if g.kv_words(total, geom.head_dim) != total || g.kv_words_v(total, geom.head_dim) != total {
            eprintln!("skipping kvmem install test: KV cache is not f16");
            return;
        }
        let sample = crate::kvmem::index::sample_layers(geom.n_attn, &LayerSample::All);
        let mut blocks = Vec::new();
        for bi in 0..2 {
            let mut k = vec![Vec::new(); geom.n_attn];
            let mut v = vec![Vec::new(); geom.n_attn];
            for t in 0..block_tokens {
                let val = (bi * 10 + t) as f32 + 0.5;
                for ai in 0..geom.n_attn {
                    for j in 0..row {
                        k[ai].push(f16::from_f32(val + ai as f32).to_bits());
                        v[ai].push(f16::from_f32(-val - j as f32 * 0.001).to_bits());
                    }
                }
            }
            let tokens: Vec<u32> = (0..block_tokens).map(|t| (bi * block_tokens + t) as u32).collect();
            blocks.push(Arc::new(KvBlock::new((1, bi as u32), tokens, bi * block_tokens, k, v, &sample, &geom).unwrap()));
        }
        let plan = ViewPlan { blocks, view_tokens: rows, sink_tokens: 0, recent_tokens: 0, selected_tokens: rows, candidate_scores: vec![], max_view_tokens: rows };
        let staging = gather_view(&plan, &geom);
        let mut caches = Vec::new();
        let mut bufs = Vec::new();
        for _ in 0..geom.n_attn {
            let kc = g.alloc(2 * total).unwrap();
            let vc = g.alloc(2 * total).unwrap();
            caches.push((kc.addr(), vc.addr()));
            bufs.push((kc, vc));
        }
        let step = g.alloc(8).unwrap();
        g.put(&[0i32, 0], &step, 0).unwrap();
        let mut dev = ViewDevice::new();
        dev.install(g, &staging, &caches, geom.n_rot, step.addr(), geom.rope_base).unwrap();
        g.sync().unwrap();
        assert_eq!(dev.cap_elems(), geom.n_attn * total);
        for (li, (kc, vc)) in bufs.iter().enumerate() {
            let gk = g.alloc(4 * total).unwrap();
            let gv = g.alloc(4 * total).unwrap();
            let gkc = g.alloc(2 * total).unwrap();
            let gvc = g.alloc(2 * total).unwrap();
            let gstep = g.alloc(8).unwrap();
            // Reference: the f16 staging values decoded to f32, roped by `rope_neox`, then stored row by row.
            let raw_k: Vec<f32> = staging.k[li].iter().map(|&u| f16::from_bits(u).to_f32()).collect();
            let raw_v: Vec<f32> = staging.v[li].iter().map(|&u| f16::from_bits(u).to_f32()).collect();
            g.put(&raw_k, &gk, 0).unwrap();
            g.put(&raw_v, &gv, 0).unwrap();
            g.put(&[0i32, 0], &gstep, 0).unwrap();
            g.rope_neox(gk.addr(), geom.head_dim, rows * geom.nkv, geom.nkv, geom.n_rot, gstep.addr(), geom.rope_base).unwrap();
            for p in 0..rows {
                g.put(&[p as i32, 0], &gstep, 0).unwrap();
                g.kv_store(gk.addr() + (p * row * 4) as u64, gv.addr() + (p * row * 4) as u64, gkc.addr(), gvc.addr(), row, 1, gstep.addr(), geom.head_dim).unwrap();
            }
            g.sync().unwrap();
            let got_k: Vec<u16> = g.get(kc, 0, total).unwrap();
            let got_v: Vec<u16> = g.get(vc, 0, total).unwrap();
            let ref_k: Vec<u16> = g.get(&gkc, 0, total).unwrap();
            let ref_v: Vec<u16> = g.get(&gvc, 0, total).unwrap();
            assert_eq!(got_k, ref_k, "layer {li} K cache differs from rope_neox + kv_store");
            assert_eq!(got_v, ref_v, "layer {li} V cache differs from kv_store");
        }
    }
}
