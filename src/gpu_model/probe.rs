//! Offline hidden-state probe for vision-grounding feature export (`ai00-engine vision-probe`).
//!
//! Captures the residual stream after selected decoder layers (post residual add, before the next layer's norm;
//! for the last layer before `output_norm`) for the image token positions and a few text positions of one prompt.
//! The probe only queues device-to-device copies of the hidden rows: it never modifies the forward's state or
//! numerics, and a recorded CUDA graph is bypassed while a probe is active (see `forward_graph_allowed`).

use crate::backend::{Backend, Buf};
use crate::gpu_model::GpuModel;
use anyhow::ensure;

/// What one probe run captures. Layer indices are 0-based (`layer_number - 1`); positions are prompt token indices.
#[derive(Clone, Debug)]
pub struct ProbeSpec {
    pub layers: Vec<usize>,
    /// First image token position in the expanded prompt and the number of image tokens (`nx * ny`).
    pub image_start: usize,
    pub image_len: usize,
    /// Extra single-row prompt positions captured in this order (e.g. last instruction token, last template token).
    pub extra_positions: Vec<usize>,
}

/// Device capture buffers of the active probe, one pair per probed layer.
pub(crate) struct ProbeState {
    spec: ProbeSpec,
    ne: usize,
    /// `[layer][image_len * ne]` f32 rows of the image positions.
    cap_v: Vec<Buf>,
    /// `[layer][extra_positions.len() * ne]` f32 rows of the extra text positions.
    cap_x: Vec<Buf>,
}

/// Captured rows read back to the host (row-major f32, `ne` values a row).
pub struct ProbeOutput {
    pub layers: Vec<usize>,
    pub ne: usize,
    pub extra_positions: Vec<usize>,
    /// `[layer][image_len * ne]`.
    pub image: Vec<Vec<f32>>,
    /// `[layer][extra_positions.len() * ne]`.
    pub extra: Vec<Vec<f32>>,
}

impl ProbeState {
    fn new(gpu: &dyn Backend, spec: ProbeSpec, ne: usize) -> anyhow::Result<ProbeState> {
        let mut cap_v = Vec::with_capacity(spec.layers.len());
        let mut cap_x = Vec::with_capacity(spec.layers.len());
        for _ in &spec.layers {
            cap_v.push(gpu.zeros::<f32>(spec.image_len * ne)?);
            cap_x.push(gpu.zeros::<f32>(spec.extra_positions.len() * ne)?);
        }
        Ok(ProbeState { spec, ne, cap_v, cap_x })
    }

    pub(super) fn layer_slot(&self, il: usize) -> Option<usize> { self.spec.layers.iter().position(|&l| l == il) }

    /// Whether prompt positions `pos0 .. pos0 + nt` include a captured position.
    pub(super) fn hits(&self, pos0: usize, nt: usize) -> bool {
        let end = pos0 + nt;
        if self.spec.image_start.max(pos0) < (self.spec.image_start + self.spec.image_len).min(end) { return true; }
        self.spec.extra_positions.iter().any(|&p| p >= pos0 && p < end)
    }

    /// Copy the captured rows of a chunk at prompt positions `pos0 .. pos0 + nt` into layer `slot`'s buffers.
    /// `src` holds `nt` hidden rows starting at float offset `row0`, `stride` floats apart; the first `ne` values of a
    /// row are its hidden state.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn capture(&self, gpu: &dyn Backend, src: &Buf, row0: usize, stride: usize, pos0: usize, nt: usize, slot: usize) -> anyhow::Result<()> {
        let ne = self.ne;
        let spec = &self.spec;
        let lo = spec.image_start.max(pos0);
        let hi = (spec.image_start + spec.image_len).min(pos0 + nt);
        if lo < hi {
            let rows = hi - lo;
            let src_off = (row0 + (lo - pos0) * stride) * 4;
            let dst_off = (lo - spec.image_start) * ne * 4;
            gpu.dtod(src, src_off, &self.cap_v[slot], dst_off, rows * ne * 4)?;
        }
        for (j, &p) in spec.extra_positions.iter().enumerate() {
            if p >= pos0 && p < pos0 + nt {
                let src_off = (row0 + (p - pos0) * stride) * 4;
                gpu.dtod(src, src_off, &self.cap_x[slot], j * ne * 4, ne * 4)?;
            }
        }
        Ok(())
    }

    fn read(&self, gpu: &dyn Backend) -> anyhow::Result<ProbeOutput> {
        let nv = self.spec.image_len * self.ne;
        let nx = self.spec.extra_positions.len() * self.ne;
        let mut image = Vec::with_capacity(self.cap_v.len());
        let mut extra = Vec::with_capacity(self.cap_x.len());
        for b in &self.cap_v { image.push(gpu.get::<f32>(b, 0, nv)?); }
        for b in &self.cap_x { extra.push(gpu.get::<f32>(b, 0, nx)?); }
        Ok(ProbeOutput { layers: self.spec.layers.clone(), ne: self.ne, extra_positions: self.spec.extra_positions.clone(), image, extra })
    }
}

impl GpuModel<'_> {
    /// Arm the hidden-state probe for the following forward(s). The model must have a plain residual stream
    /// (`hc_n == 0`, e.g. Qwen3.5) and the prompt must fit `ctx`. Call `probe_finish` to read the rows back.
    pub fn probe_begin(&mut self, spec: ProbeSpec) -> anyhow::Result<()> {
        let c = &self.m.cfg;
        ensure!(c.hc_n == 0, "hidden probe: layer {} uses hyper-connection streams (hc_n {})", c.n_layer, c.hc_n);
        ensure!(!spec.layers.is_empty(), "hidden probe: no layers given");
        ensure!(spec.image_len > 0, "hidden probe: empty image span");
        ensure!(spec.layers.iter().all(|&il| il < c.n_layer), "hidden probe: layer out of range (model has {} layers)", c.n_layer);
        let end = (spec.image_start + spec.image_len).max(spec.extra_positions.iter().copied().max().unwrap_or(0) + 1);
        ensure!(end <= self.ctx, "hidden probe: prompt position {end} beyond ctx {}", self.ctx);
        self.probe = Some(ProbeState::new(&*self.gpu, spec, c.n_embd)?);
        Ok(())
    }

    /// Read the captured rows back to the host and disarm the probe (`None` when no probe was armed).
    pub fn probe_finish(&mut self) -> anyhow::Result<Option<ProbeOutput>> {
        let Some(pr) = self.probe.as_ref() else { return Ok(None) };
        self.gpu.sync()?;
        let out = pr.read(&*self.gpu)?;
        self.probe = None;
        Ok(Some(out))
    }

    /// Disarm the probe without reading it back.
    pub fn probe_clear(&mut self) { self.probe = None; }

    /// Whether a hidden-state probe is armed (CUDA graphs are bypassed while it is).
    pub fn probe_active(&self) -> bool { self.probe.is_some() }
}
