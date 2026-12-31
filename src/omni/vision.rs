//! MiniCPM-o 5.5 vision input: llava-uhd tiling (overview + up to `max_slice_nums` slices) and
//! `minicpmo5` tile encoding.
//!
//! Geometry follows the reference image processor: `get_sliced_grid` picks the slice layout from the
//! aspect ratio, `get_best_resize` / `get_refine_size` keep every side a multiple of `patch_size * 4`
//! (56 px), and each tile is resized with the Pillow-compatible bicubic filter. Normalization uses the
//! projector's mean/std (0.5 / 0.5).

use crate::vision::image::{PreprocessedImage, Rgb, resize_bicubic};
use crate::vision::VisionProjector;
use anyhow::ensure;

pub const PATCH_SIZE: usize = 14;
pub const SCALE_RESOLUTION: usize = 448;
pub const DEFAULT_MAX_SLICE_NUMS: usize = 9;
/// Every side of a tile must be a multiple of this so the two 2x2 merges divide evenly.
pub const SIZE_DIVISOR: usize = PATCH_SIZE * 4;

/// One tile (overview or slice) sent through the vision tower.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TilePlan {
    pub width: usize,
    pub height: usize,
    /// LLM token grid `(cols, rows)` after the two 2x2 merges.
    pub grid: (usize, usize),
    pub tokens: usize,
    pub slice: bool,
}

/// How one image is cut into tiles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImagePlan {
    pub width: usize,
    pub height: usize,
    /// Slice layout `(cols, rows)`; `(0, 0)` when the image is not sliced.
    pub grid: (usize, usize),
    /// Size the image is resized to before cropping into slices; `(0, 0)` when not sliced.
    pub refined: (usize, usize),
    /// `tiles[0]` is the overview; the rest are slices in row-major order.
    pub tiles: Vec<TilePlan>,
    pub overview_tokens: usize,
    pub slice_tokens: usize,
}

impl ImagePlan {
    pub fn is_sliced(&self) -> bool { self.grid.0 > 0 && self.grid.1 > 0 }
    pub fn n_tiles(&self) -> usize { self.tiles.len() }
}

fn py_round(x: f64) -> i64 { x.round_ties_even() as i64 }

/// Python: `max(round(length / divisor) * divisor, divisor)` (round-half-to-even).
fn ensure_divide(length: f64, divisor: usize) -> usize {
    (py_round(length / divisor as f64) * divisor as i64).max(divisor as i64) as usize
}

/// `find_best_resize`: fit into `scale_resolution` square when allowed (`allow_upscale` or too large) and
/// align both sides to `divisor`.
fn best_resize(width: f64, height: f64, scale: usize, divisor: usize, allow_upscale: bool) -> (usize, usize) {
    let (mut w, mut h) = (width, height);
    if w * h > (scale * scale) as f64 || allow_upscale {
        let r = w / h;
        let hh = (scale as f64 / r.sqrt()) as usize;
        let ww = (hh as f64 * r) as usize;
        h = hh as f64;
        w = ww as f64;
    }
    (ensure_divide(w, divisor), ensure_divide(h, divisor))
}

/// `get_sliced_grid`: `(0, 0)` when no slicing is needed, else the `(cols, rows)` grid closest to the
/// image aspect ratio among the candidate split counts.
fn sliced_grid(max_slice_nums: usize, width: usize, height: usize, slice: usize) -> (usize, usize) {
    if width == 0 || height == 0 || max_slice_nums == 0 { return (0, 0); }
    let log_ratio = (width as f64 / height as f64).ln();
    let ratio = (width * height) as f64 / ((slice * slice) as f64);
    let multiple = (ratio.ceil() as usize).min(max_slice_nums) as i64;
    if multiple <= 1 { return (0, 0); }
    let mut candidates = Vec::new();
    for i in [multiple - 1, multiple, multiple + 1] {
        if i == 1 || i > max_slice_nums as i64 { continue; }
        let mut m = 1i64;
        while m <= i {
            if i % m == 0 { candidates.push((m as usize, (i / m) as usize)); }
            m += 1;
        }
    }
    let mut best = (1usize, 1usize);
    let mut min_err = f64::INFINITY;
    for (gw, gh) in candidates {
        let err = (log_ratio - (gw as f64 / gh as f64).ln()).abs();
        if err < min_err {
            best = (gw, gh);
            min_err = err;
        }
    }
    best
}

/// `get_refine_size`: size the image is resized to before being cut into a `cols x rows` grid.
fn refine_size(width: usize, height: usize, cols: usize, rows: usize, allow_upscale: bool) -> (usize, usize) {
    let refine_w = ensure_divide(width as f64, cols) as f64;
    let refine_h = ensure_divide(height as f64, rows) as f64;
    let (gw, gh) = best_resize(refine_w / cols as f64, refine_h / rows as f64, SCALE_RESOLUTION, SIZE_DIVISOR, allow_upscale);
    (gw * cols, gh * rows)
}

fn make_tile(width: usize, height: usize, slice: bool, patch: usize) -> anyhow::Result<TilePlan> {
    ensure!(width > 0 && height > 0 && width.is_multiple_of(patch) && height.is_multiple_of(patch),
        "minicpmo5: tile {width}x{height} is not a multiple of patch {patch}");
    let (pw, ph) = (width / patch, height / patch);
    ensure!(pw >= 4 && ph >= 4 && pw % 4 == 0 && ph % 4 == 0,
        "minicpmo5: tile patch grid {pw}x{ph} must be a positive multiple of 4 on each axis");
    let grid = (pw / 4, ph / 4);
    Ok(TilePlan { width, height, grid, tokens: grid.0 * grid.1, slice })
}

/// Plan the tiles of a `width x height` image.
pub fn plan(width: usize, height: usize, max_slice_nums: usize) -> anyhow::Result<ImagePlan> {
    plan_with(width, height, max_slice_nums, PATCH_SIZE)
}

pub fn plan_with(width: usize, height: usize, max_slice_nums: usize, patch: usize) -> anyhow::Result<ImagePlan> {
    ensure!(width > 0 && height > 0, "minicpmo5: empty image {width}x{height}");
    let max_slice_nums = max_slice_nums.max(1);
    let slice = SCALE_RESOLUTION;
    let grid = sliced_grid(max_slice_nums, width, height, slice);
    if grid.0 == 0 || grid.1 == 0 {
        let (ow, oh) = best_resize(width as f64, height as f64, slice, SIZE_DIVISOR, true);
        let overview = make_tile(ow, oh, false, patch)?;
        let overview_tokens = overview.tokens;
        return Ok(ImagePlan { width, height, grid: (0, 0), refined: (0, 0), tiles: vec![overview], overview_tokens, slice_tokens: 0 });
    }
    let (cols, rows) = grid;
    let (ow, oh) = best_resize(width as f64, height as f64, slice, SIZE_DIVISOR, false);
    let (rw, rh) = refine_size(width, height, cols, rows, true);
    ensure!(rw % cols == 0 && rh % rows == 0, "minicpmo5: refined size {rw}x{rh} is not divisible by grid {cols}x{rows}");
    let (sw, sh) = (rw / cols, rh / rows);
    let mut tiles = vec![make_tile(ow, oh, false, patch)?];
    let overview_tokens = tiles[0].tokens;
    let mut slice_tokens = 0;
    for _r in 0..rows {
        for _c in 0..cols {
            let t = make_tile(sw, sh, true, patch)?;
            slice_tokens = t.tokens;
            tiles.push(t);
        }
    }
    Ok(ImagePlan { width, height, grid: (cols, rows), refined: (rw, rh), tiles, overview_tokens, slice_tokens })
}

/// Resize and normalize the image into the planned tiles (overview first, then slices row-major) using the
/// projector's image mean/std.
pub fn preprocess(projector: &VisionProjector, img: &Rgb, plan: &ImagePlan) -> anyhow::Result<Vec<PreprocessedImage>> {
    let c = projector.cfg();
    let (mean, std) = (c.image_mean, c.image_std);
    let mut out = Vec::with_capacity(plan.tiles.len());
    let overview = &plan.tiles[0];
    let resized = resize_bicubic(img, overview.width, overview.height)?;
    out.push(PreprocessedImage::from_u8(overview.width, overview.height, resized.as_raw(), mean, std)?);
    if plan.tiles.len() <= 1 { return Ok(out); }
    let (rw, rh) = plan.refined;
    let refined = resize_bicubic(img, rw, rh)?;
    let (cols, _) = plan.grid;
    let (sw, sh) = (rw / cols, rh / plan.grid.1);
    let raw = refined.as_raw();
    for row in 0..plan.grid.1 {
        for col in 0..cols {
            let mut buf = vec![0u8; sw * sh * 3];
            for y in 0..sh {
                let src = ((row * sh + y) * rw + col * sw) * 3;
                buf[y * sw * 3..(y + 1) * sw * 3].copy_from_slice(&raw[src..src + sw * 3]);
            }
            out.push(PreprocessedImage::from_u8(sw, sh, &buf, mean, std)?);
        }
    }
    Ok(out)
}

/// Encode every tile with the `minicpmo5` vision tower. Returns one embedding list per tile, each
/// `tokens` rows of `projection_dim` features in row-major token order.
pub fn encode(projector: &VisionProjector, tiles: &[PreprocessedImage], plan: &ImagePlan) -> anyhow::Result<Vec<Vec<Vec<f32>>>> {
    ensure!(tiles.len() == plan.tiles.len(), "minicpmo5: {} tiles for a {}-tile plan", tiles.len(), plan.tiles.len());
    let mut out = Vec::with_capacity(tiles.len());
    for (tile, tp) in tiles.iter().zip(&plan.tiles) {
        let feats = projector.encode(tile)?;
        ensure!(feats.len() == tp.tokens, "minicpmo5: tile {}x{} gave {} tokens, expected {}", tile.width, tile.height, feats.len(), tp.tokens);
        out.push(feats);
    }
    Ok(out)
}

/// Plan, preprocess and encode one RGB image end to end.
pub fn encode_image(projector: &VisionProjector, img: &Rgb, max_slice_nums: usize) -> anyhow::Result<(ImagePlan, Vec<Vec<Vec<f32>>>)> {
    let plan = plan(img.width() as usize, img.height() as usize, max_slice_nums)?;
    let tiles = preprocess(projector, img, &plan)?;
    let chunks = encode(projector, &tiles, &plan)?;
    Ok((plan, chunks))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_square_image_is_one_overview_tile() {
        let p = plan(448, 448, 9).unwrap();
        assert_eq!(p.grid, (0, 0));
        assert_eq!(p.tiles.len(), 1);
        assert_eq!((p.tiles[0].width, p.tiles[0].height), (448, 448));
        assert_eq!(p.tiles[0].grid, (8, 8));
        assert_eq!(p.overview_tokens, 64);
        assert_eq!(p.slice_tokens, 0);
    }

    #[test]
    fn wide_image_is_sliced_into_a_2x1_grid() {
        // 896x448: ratio 2.0 -> overview 616x336 (66 tokens) + two 448x448 slices (64 tokens each).
        let p = plan(896, 448, 9).unwrap();
        assert_eq!(p.grid, (2, 1));
        assert_eq!(p.tiles.len(), 3);
        assert_eq!((p.tiles[0].width, p.tiles[0].height), (616, 336));
        assert_eq!(p.tiles[0].grid, (11, 6));
        assert_eq!((p.tiles[1].width, p.tiles[1].height), (448, 448));
        assert_eq!(p.tiles[1].grid, (8, 8));
        assert_eq!(p.overview_tokens, 66);
        assert_eq!(p.slice_tokens, 64);
    }

    #[test]
    fn small_wide_image_upscales_instead_of_slicing() {
        // 200x100 has area below 448^2 -> single overview, upscaled to a multiple of 56.
        let p = plan(200, 100, 9).unwrap();
        assert_eq!(p.grid, (0, 0));
        assert_eq!(p.tiles.len(), 1);
        let t = &p.tiles[0];
        assert!(t.width % SIZE_DIVISOR == 0 && t.height % SIZE_DIVISOR == 0);
        assert!(t.width >= 224 && t.height >= 112);
    }

    #[test]
    fn refine_geometry_is_aligned() {
        let p = plan(960, 540, 9).unwrap();
        assert!(p.grid.0 * p.grid.1 > 1);
        let (rw, rh) = p.refined;
        assert_eq!(rw % p.grid.0, 0);
        assert_eq!(rh % p.grid.1, 0);
        for t in &p.tiles {
            assert_eq!(t.width % SIZE_DIVISOR, 0);
            assert_eq!(t.height % SIZE_DIVISOR, 0);
        }
    }
}
