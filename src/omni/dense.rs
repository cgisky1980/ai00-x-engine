//! Dense F32 matrices for the small omni speech modules (Talker, Whisper encoder, Token2Wav).
//!
//! F32 weights keep the per-unit speech path fast: the Talker, encoder and Token2Wav DiT all run dozens of
//! small batched GEMMs per second of audio, and decoding quantized rows or splitting tokens one per thread
//! leaves most of the CPU idle. `linear_f32` splits the output rows into bands (one per worker), lets each
//! worker run the AVX-512 / AVX2-FMA `sgemm_nt` register-blocked kernel over all tokens, and copies the
//! bands back token-major.

use crate::weights::Tensor;
use rayon::prelude::*;

/// A dense F32 matrix (`rows` output features, `cols` input features) with an optional bias.
pub(crate) struct Dense {
    pub rows: usize,
    pub cols: usize,
    pub w: Vec<f32>,
    pub b: Vec<f32>,
}

impl Dense {
    /// Dequantise a GGUF tensor into row-major F32 (`rows` × `cols`).
    pub(crate) fn from_tensor(t: &Tensor, bias: Vec<f32>) -> Dense {
        assert!(
            bias.is_empty() || bias.len() == t.rows,
            "dense: bias length"
        );
        Dense {
            rows: t.rows,
            cols: t.cols,
            w: t.to_f32(),
            b: bias,
        }
    }

    /// `y[t][o] = row_o · x[t] + b[o]` for `t in 0..nt`; `x` is `[nt][cols]`, returns `[nt][rows]`.
    pub(crate) fn mul(&self, x: &[f32], nt: usize) -> Vec<f32> {
        linear_f32(&self.w, self.rows, self.cols, x, nt, &self.b)
    }
}

/// `y[t][o] = row_o · x[t] + bias[o]` (`x` `[nt][cols]`, `w` `[rows][cols]`, `y` `[nt][rows]`).
pub(crate) fn linear_f32(
    w: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
    nt: usize,
    bias: &[f32],
) -> Vec<f32> {
    assert_eq!(
        x.len(),
        nt * cols,
        "linear_f32: x length {} vs nt {nt} * cols {cols} (rows {rows})",
        x.len()
    );
    assert_eq!(w.len(), rows * cols, "linear_f32: w length");
    assert!(
        bias.is_empty() || bias.len() == rows,
        "linear_f32: bias length"
    );
    let mut y = vec![0f32; nt * rows];
    if nt == 0 || rows == 0 {
        return y;
    }
    let threads = rayon::current_num_threads().max(1);
    if nt == 1 {
        let chunk = if rows <= 1024 {
            48
        } else {
            rows.div_ceil(threads).max(32)
        };
        y.par_chunks_mut(chunk).enumerate().for_each(|(ci, ys)| {
            for (j, out) in ys.iter_mut().enumerate() {
                let r = ci * chunk + j;
                let mut s = crate::weights::dot(&w[r * cols..(r + 1) * cols], x);
                if !bias.is_empty() {
                    s += bias[r];
                }
                *out = s;
            }
        });
        return y;
    }
    let nbands = threads.min(rows);
    let band = rows.div_ceil(nbands).max(1);
    let bands: Vec<(usize, usize, Vec<f32>)> = (0..rows)
        .step_by(band)
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|r0| {
            let nr = (rows - r0).min(band);
            let mut ob = vec![0f32; nt * nr];
            crate::weights::sgemm_nt(
                x,
                &w[r0 * cols..(r0 + nr) * cols],
                &mut ob,
                nt,
                nr,
                cols,
                nr,
                1.0,
            );
            if !bias.is_empty() {
                let bs = &bias[r0..r0 + nr];
                for row in ob.chunks_exact_mut(nr) {
                    for (v, &b) in row.iter_mut().zip(bs) {
                        *v += b;
                    }
                }
            }
            (r0, nr, ob)
        })
        .collect();
    for (r0, nr, ob) in bands {
        for t in 0..nt {
            y[t * rows + r0..t * rows + r0 + nr].copy_from_slice(&ob[t * nr..(t + 1) * nr]);
        }
    }
    y
}
