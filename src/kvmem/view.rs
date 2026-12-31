//! View assembly: gather the selected blocks into a contiguous f16 staging buffer and write it into the KV caches.

use super::block::KvGeom;
use super::plan::ViewPlan;
use crate::backend::{Backend, Buf, SharedHost};
use anyhow::Context;

/// Contiguous execution-view rows ready for `kvmem_view_store_f16`: per attention layer, `n_tokens` rows of
/// `nkv * head_dim` f16 values (raw K and V bits, in view order).
pub struct ViewStaging {
    pub n_tokens: usize,
    pub nkv: usize,
    pub head_dim: usize,
    pub k: Vec<Vec<u16>>,
    pub v: Vec<Vec<u16>>,
}

/// The shape of the view currently staged in `ViewDevice`'s host buffers (`stage_plan` / `install`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StagedView {
    pub n_tokens: usize,
    pub nkv: usize,
    pub head_dim: usize,
    pub n_attn: usize,
}

impl StagedView {
    pub fn elems(&self) -> usize { self.n_tokens * self.nkv * self.head_dim * self.n_attn }
}

/// Gathers the plan's blocks (chronological) into a standalone staging buffer, keeping the stored f16 bits.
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

/// `u16` slice as little-endian bytes (the same bytes the device receives).
fn u16_bytes(s: &[u16]) -> &[u8] {
    // SAFETY: `u16` has no padding and every bit pattern is valid; the returned slice borrows `s` for its lifetime.
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
}

/// Pinned host staging for one side (K or V): the backend's page-locked host memory when it offers one, else a
/// pageable `Vec<u8>`. `cap_elems` is the capacity in f16 elements (`u16`).
struct HostStaging {
    shared: Option<Box<dyn SharedHost>>,
    fallback: Vec<u8>,
    cap_elems: usize,
}

impl HostStaging {
    fn new() -> Self { HostStaging { shared: None, fallback: Vec::new(), cap_elems: 0 } }

    fn ensure(&mut self, backend: &dyn Backend, elems: usize) -> anyhow::Result<()> {
        if self.cap_elems >= elems { return Ok(()); }
        // `alloc_shared_host(n)` allocates `n` f32 values (4n bytes); f16 staging needs 2*elems bytes. Pinned memory is
        // an optimization: a backend error or refusal falls back to pageable staging instead of failing the request.
        self.shared = match backend.alloc_shared_host(elems.div_ceil(2)) {
            Ok(s) => s,
            Err(e) => {
                crate::detail!("kvmem: pinned host staging unavailable ({e:#}); using pageable staging");
                None
            }
        };
        if self.shared.is_none() {
            self.fallback = vec![0u8; elems * 2];
        } else {
            self.fallback.clear();
        }
        self.cap_elems = elems;
        Ok(())
    }

    fn bytes_mut(&mut self) -> &mut [u8] {
        let n = self.cap_elems * 2;
        match &mut self.shared {
            Some(s) => &mut s.bytes_mut()[..n],
            None => &mut self.fallback[..n],
        }
    }

    fn bytes(&mut self) -> &[u8] {
        let n = self.cap_elems * 2;
        match &mut self.shared {
            Some(s) => &s.bytes_mut()[..n],
            None => &self.fallback[..n],
        }
    }

    fn is_pinned(&self) -> bool { self.shared.is_some() }
}

/// Reusable staging for the view kernel (grown on demand, kept across steps). The host side uses pinned memory when
/// the backend has it (`Backend::alloc_shared_host`), so the upload is one DMA from page-locked memory.
pub struct ViewDevice {
    k: Option<Buf>,
    v: Option<Buf>,
    cap_elems: usize,
    host_k: HostStaging,
    host_v: HostStaging,
    /// Values last staged into `host_k` / `host_v` (for `install_staged`).
    host_elems: usize,
    /// A previous upload may still be reading the host buffers asynchronously; sync before rewriting them.
    host_dirty: bool,
}

impl ViewDevice {
    pub fn new() -> Self {
        ViewDevice { k: None, v: None, cap_elems: 0, host_k: HostStaging::new(), host_v: HostStaging::new(), host_elems: 0, host_dirty: false }
    }
    pub fn cap_elems(&self) -> usize { self.cap_elems }
    /// Whether the host staging is pinned memory (false: pageable fallback).
    pub fn pinned(&self) -> bool { self.host_k.is_pinned() }

    fn wait_host_free(&mut self, backend: &dyn Backend) -> anyhow::Result<()> {
        if self.host_dirty {
            backend.sync()?;
            self.host_dirty = false;
        }
        Ok(())
    }

    fn ensure(&mut self, backend: &dyn Backend, elems: usize) -> anyhow::Result<()> {
        if self.cap_elems < elems {
            let bytes = elems * std::mem::size_of::<u16>();
            self.k = Some(backend.alloc(bytes)?);
            self.v = Some(backend.alloc(bytes)?);
            self.cap_elems = elems;
        }
        self.host_k.ensure(backend, elems)?;
        self.host_v.ensure(backend, elems)?;
        Ok(())
    }

    /// Gathers `plan`'s blocks straight into the pinned host staging (no intermediate `Vec`), ready for
    /// `install_staged`. Returns the staged shape.
    pub fn stage_plan(&mut self, backend: &dyn Backend, plan: &ViewPlan, geom: &KvGeom) -> anyhow::Result<StagedView> {
        let n_attn = geom.n_attn;
        let row = geom.row_elems();
        let mut tokens = 0usize;
        for b in &plan.blocks {
            anyhow::ensure!(b.k.len() == n_attn && b.v.len() == n_attn,
                "kvmem stage: block {:?} has {} K / {} V layers, expected {n_attn}", b.key, b.k.len(), b.v.len());
            let want = b.tokens.len() * row;
            for ai in 0..n_attn {
                anyhow::ensure!(b.k[ai].len() == want && b.v[ai].len() == want,
                    "kvmem stage: block {:?} layer {ai} has {} / {} values, expected {want}", b.key, b.k[ai].len(), b.v[ai].len());
            }
            tokens += b.tokens.len();
        }
        anyhow::ensure!(tokens == plan.view_tokens, "kvmem stage: plan view_tokens {} but blocks hold {tokens}", plan.view_tokens);
        let staged = StagedView { n_tokens: tokens, nkv: geom.nkv, head_dim: geom.head_dim, n_attn };
        let total = staged.elems();
        if total == 0 { return Ok(staged); }
        self.wait_host_free(backend)?;
        self.ensure(backend, total)?;
        let layer_elems = tokens * row;
        let layer_bytes = layer_elems * 2;
        {
            let kb = self.host_k.bytes_mut();
            let vb = self.host_v.bytes_mut();
            for li in 0..n_attn {
                let base = li * layer_bytes;
                let mut off = base;
                for b in &plan.blocks {
                    let bytes = b.k[li].len() * 2;
                    kb[off..off + bytes].copy_from_slice(u16_bytes(&b.k[li]));
                    vb[off..off + bytes].copy_from_slice(u16_bytes(&b.v[li]));
                    off += bytes;
                }
                debug_assert_eq!(off, base + layer_bytes);
            }
        }
        self.host_elems = total;
        Ok(staged)
    }

    /// Uploads the staged host buffers and writes them into the attention-layer caches with `kvmem_view_store_f16`.
    ///
    /// `caches` holds `(kc, vc)` device pointers per attention layer, in the same order as `KvGeom::n_attn`.
    /// `ropes` holds `(n_rot, base)` per attention layer in that same order (`n_rot = 0` leaves the layer's K
    /// unrotated); Spark's sliding-window layers rope `head_dim` dims at base 10000 while its full layers rope
    /// `n_rot` dims at the model base, so the rotation is supplied per layer.
    /// `step` points to the device `[pos0, 0]` i32 pair (normally `pos0 = 0`: the compact view starts at row 0).
    pub fn install_staged(&mut self, backend: &dyn Backend, staged: &StagedView, caches: &[(u64, u64)], ropes: &[(usize, f32)], step: u64) -> anyhow::Result<()> {
        anyhow::ensure!(caches.len() == staged.n_attn, "kvmem install: {} caches for {} layers", caches.len(), staged.n_attn);
        anyhow::ensure!(ropes.len() == staged.n_attn, "kvmem install: {} ropes for {} layers", ropes.len(), staged.n_attn);
        let total = staged.elems();
        if total == 0 { return Ok(()); }
        anyhow::ensure!(self.host_elems >= total && self.cap_elems >= total,
            "kvmem install: view of {total} values was not staged (staged {}, capacity {})", self.host_elems, self.cap_elems);
        let layer_elems = staged.n_tokens * staged.nkv * staged.head_dim;
        let kbuf = self.k.as_ref().context("kvmem install: device staging not allocated")?;
        let vbuf = self.v.as_ref().context("kvmem install: device staging not allocated")?;
        let total_bytes = total * 2;
        backend.htod(&self.host_k.bytes()[..total_bytes], kbuf, 0)?;
        backend.htod(&self.host_v.bytes()[..total_bytes], vbuf, 0)?;
        for (li, &(kc, vc)) in caches.iter().enumerate() {
            let off = (li * layer_elems * 2) as u64;
            let (n_rot, base) = ropes[li];
            backend.kvmem_view_store_f16(kbuf.addr() + off, vbuf.addr() + off, kc, vc,
                staged.n_tokens, staged.nkv, staged.head_dim, n_rot, step, base)?;
        }
        self.host_dirty = true;
        Ok(())
    }

    /// Uploads a standalone `ViewStaging` (copies it into the host staging first) and writes the caches.
    pub fn install(&mut self, backend: &dyn Backend, staging: &ViewStaging, caches: &[(u64, u64)], ropes: &[(usize, f32)], step: u64) -> anyhow::Result<()> {
        let n_attn = staging.k.len();
        anyhow::ensure!(staging.v.len() == n_attn && caches.len() == n_attn && ropes.len() == n_attn,
            "kvmem install: {} K / {} V layers vs {} caches / {} ropes", n_attn, staging.v.len(), caches.len(), ropes.len());
        let layer_elems = staging.n_tokens * staging.nkv * staging.head_dim;
        let total = layer_elems * n_attn;
        if total == 0 { return Ok(()); }
        self.wait_host_free(backend)?;
        self.ensure(backend, total)?;
        for li in 0..n_attn {
            anyhow::ensure!(staging.k[li].len() == layer_elems && staging.v[li].len() == layer_elems,
                "kvmem install: layer {li} has {} / {} values, expected {layer_elems}", staging.k[li].len(), staging.v[li].len());
        }
        let layer_bytes = layer_elems * 2;
        {
            let kb = self.host_k.bytes_mut();
            let vb = self.host_v.bytes_mut();
            for li in 0..n_attn {
                let off = li * layer_bytes;
                kb[off..off + layer_bytes].copy_from_slice(u16_bytes(&staging.k[li]));
                vb[off..off + layer_bytes].copy_from_slice(u16_bytes(&staging.v[li]));
            }
        }
        self.host_elems = total;
        let staged = StagedView { n_tokens: staging.n_tokens, nkv: staging.nkv, head_dim: staging.head_dim, n_attn };
        self.install_staged(backend, &staged, caches, ropes, step)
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

    /// End to end through the GPU: `ViewDevice` stages every layer (pinned host memory when available) and writes
    /// the cache rows exactly as `rope_neox` + per-row `kv_store` would on the f16-decoded values (skipped without the
    /// backend or on a non-f16 cache).
    fn run_install_test(kind: Option<&str>) {
        let Ok(backend) = crate::backend::open(kind, 0) else {
            eprintln!("skipping kvmem install test: no backend {kind:?}");
            return;
        };
        let g = backend.as_ref();
        let cases: Vec<(KvGeom, Vec<(usize, f32)>)> = vec![
            (KvGeom { n_attn: 2, nkv: 2, head_dim: 64, n_rot: 16, rope_base: 1e4 }, vec![(16, 1e4); 2]),
            (KvGeom { n_attn: 1, nkv: 4, head_dim: 256, n_rot: 64, rope_base: 1e6 }, vec![(64, 1e6); 1]),
            // Spark-like mixed RoPE: a full-attention layer (64 dims, model base) and a sliding-window layer
            // (head_dim dims, base 10000) in the same view.
            (KvGeom { n_attn: 2, nkv: 4, head_dim: 256, n_rot: 64, rope_base: 5e6 }, vec![(64, 5e6), (256, 1e4)]),
        ];
        for (geom, ropes) in cases {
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
        // The standalone staging path (`install`) and the direct pinned-staging path (`stage_plan` + `install_staged`)
        // must write the same cache rows.
        for pass in 0..2 {
            if pass == 0 {
                dev.install(g, &staging, &caches, &ropes, step.addr()).unwrap();
            } else {
                let staged = dev.stage_plan(g, &plan, &geom).unwrap();
                assert_eq!(staged, StagedView { n_tokens: rows, nkv: geom.nkv, head_dim: geom.head_dim, n_attn: geom.n_attn });
                assert_eq!(staged.elems(), geom.n_attn * total);
                dev.install_staged(g, &staged, &caches, &ropes, step.addr()).unwrap();
            }
            g.sync().unwrap();
            assert_eq!(dev.cap_elems(), geom.n_attn * total);
            if pass == 0 && let Ok(Some(_)) = g.alloc_shared_host(2) {
                assert!(dev.pinned(), "pinned host staging expected when the backend has pinned memory");
            }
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
                let (n_rot, base) = ropes[li];
                if n_rot > 0 {
                    g.rope_neox(gk.addr(), geom.head_dim, rows * geom.nkv, geom.nkv, n_rot, gstep.addr(), base).unwrap();
                }
                for p in 0..rows {
                    g.put(&[p as i32, 0], &gstep, 0).unwrap();
                    g.kv_store(gk.addr() + (p * row * 4) as u64, gv.addr() + (p * row * 4) as u64, gkc.addr(), gvc.addr(), row, 1, gstep.addr(), geom.head_dim).unwrap();
                }
                g.sync().unwrap();
                let got_k: Vec<u16> = g.get(kc, 0, total).unwrap();
                let got_v: Vec<u16> = g.get(vc, 0, total).unwrap();
                let ref_k: Vec<u16> = g.get(&gkc, 0, total).unwrap();
                let ref_v: Vec<u16> = g.get(&gvc, 0, total).unwrap();
                assert_eq!(got_k, ref_k, "pass {pass} layer {li} K cache differs from rope_neox + kv_store");
                assert_eq!(got_v, ref_v, "pass {pass} layer {li} V cache differs from kv_store");
            }
        }
        }
    }

    #[test]
    fn install_writes_layers_through_the_view_kernel() { run_install_test(Some("cuda")); }

    #[test]
    fn install_writes_layers_through_the_vulkan_view_kernel() { run_install_test(Some("vulkan")); }
}
