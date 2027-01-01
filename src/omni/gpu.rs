//! Shared CUDA device context and upload helpers for the MiniCPM-o speech modules (Talker + Token2Wav).

use crate::backend::{Backend, Buf, GpuTensor};
use crate::quant::GgmlType;
use crate::weights::Tensor;
use anyhow::{Context, Result, ensure};

pub struct GpuDev {
    pub(crate) be: Box<dyn Backend>,
}

impl GpuDev {
    pub fn open(be: Box<dyn Backend>) -> Result<GpuDev> {
        ensure!(
            be.name() == "cuda",
            "omni gpu: speech offload is implemented for the CUDA backend (got {})",
            be.name()
        );
        ensure!(
            be.c2w_supported(),
            "omni gpu: CUDA code2wav kernels are not available"
        );
        Ok(GpuDev { be })
    }

    pub fn alloc(&self, bytes: usize) -> Result<Buf> {
        self.be
            .alloc(bytes.max(4))
            .with_context(|| format!("omni gpu: alloc {bytes} bytes"))
    }

    pub fn htod_f32(&self, src: &[f32], dst: &Buf, off_elems: usize) -> Result<()> {
        let bytes = f32_bytes(src);
        self.be.htod(bytes, dst, off_elems * 4)
    }

    pub fn dtoh_f32(&self, src: &Buf, off_elems: usize, dst: &mut [f32]) -> Result<()> {
        let bytes = f32_bytes_mut(dst);
        self.be.dtoh(src, off_elems * 4, bytes)
    }

    /// Upload an F32 matrix as a `GpuTensor`.
    pub fn upload_f32(&self, rows: usize, cols: usize, data: &[f32]) -> Result<GpuTensor> {
        ensure!(
            data.len() == rows * cols,
            "omni gpu: upload_f32 {}x{} with {} values",
            rows,
            cols,
            data.len()
        );
        let buf = self.alloc(data.len() * 4)?;
        self.htod_f32(data, &buf, 0)?;
        Ok(GpuTensor::new(GgmlType::F32, rows, cols, buf))
    }

    /// Upload a raw GGUF tensor (F16 stays F16).
    pub fn upload_tensor(&self, t: &Tensor) -> Result<GpuTensor> {
        self.be
            .upload_raw(t)
            .with_context(|| format!("omni gpu: upload tensor {}x{}", t.rows, t.cols))
    }

    pub fn upload_buf_f32(&self, data: &[f32]) -> Result<Buf> {
        let buf = self.alloc(data.len() * 4)?;
        self.htod_f32(data, &buf, 0)?;
        Ok(buf)
    }
}

fn f32_bytes(v: &[f32]) -> &[u8] {
    // SAFETY: f32 slices are contiguous little-endian 4-byte values; used only for device copies.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) }
}

fn f32_bytes_mut(v: &mut [f32]) -> &mut [u8] {
    // SAFETY: see f32_bytes.
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), v.len() * 4) }
}
