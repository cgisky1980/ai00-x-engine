//! Canvas M-RoPE positions for MiniCPM-o 5.5 prompts with images (port of the reference
//! `mrope_canvas.py`, single-image groups: thumbnail + optional slices). Text tokens advance all axes
//! together; an image group sits on a 2-D canvas starting at the position of its `<image>` marker, and the
//! next text token resumes at `base + max(canvas_h, canvas_w) + 1`. Audio placeholder tokens are text.

use crate::omni::prompt::{MediaSpan, SpanKind};

/// Special token ids that frame media spans.
#[derive(Clone, Copy, Debug)]
pub struct Structural {
    pub im_start: u32,
    pub im_end: u32,
    pub slice_start: u32,
    pub slice_end: u32,
}

impl Structural {
    fn is_structural(&self, id: u32) -> bool {
        id == self.im_start || id == self.im_end || id == self.slice_start || id == self.slice_end
    }
}

/// `round(linspace(0, max, steps))` with round-half-to-even, as `torch.linspace(...).round()`.
fn linspace_round(max: f64, steps: usize) -> Vec<i32> {
    if steps == 0 { return Vec::new(); }
    if steps == 1 { return vec![0]; }
    let step = max / (steps as f64 - 1.0);
    (0..steps).map(|i| (i as f64 * step).round_ties_even() as i32).collect()
}

/// Positions `[t, h, w, 0]` for `ids`, plus the position of the first token after them.
pub fn canvas_positions(ids: &[u32], spans: &[MediaSpan], sp: Structural) -> (Vec<[i32; 4]>, i32) {
    let n = ids.len();
    let mut out = vec![[0, 0, 0, 0]; n];
    // Groups: each overview span with the slice spans that follow it.
    let mut groups: Vec<(&MediaSpan, Vec<&MediaSpan>)> = Vec::new();
    for span in spans {
        match span.kind {
            SpanKind::Overview => groups.push((span, Vec::new())),
            SpanKind::Slice => {
                if let Some(last) = groups.last_mut() { last.1.push(span); }
            }
            SpanKind::Audio => {}
        }
    }
    let mut pos = 0i32;
    let mut cursor = 0usize;
    for (thumb, slices) in groups {
        let t_bs = thumb.start;
        let t_be = thumb.start + thumb.len; // index of `</image>`
        let group_start = t_bs - 1; // index of `<image>`
        let last_visual_end = slices.last().map_or(t_be, |s| s.start + s.len); // index of last `</slice>`
        let mut group_end = last_visual_end;
        while group_end < n && sp.is_structural(ids[group_end]) { group_end += 1; }
        // Text before the group keeps its 1-D positions.
        for slot in out.iter_mut().take(group_start).skip(cursor) {
            *slot = [pos, pos, pos, 0];
            pos += 1;
        }
        let base = pos;
        let halo = (base - 1).max(0);
        let (llm_tw, llm_th) = thumb.grid;
        let (llm_sw, llm_sh);
        let (cols, canvas_w, canvas_h);
        if !slices.is_empty() {
            let mut first_row = slices.len();
            for k in 0..slices.len() - 1 {
                let gap_s = slices[k].start + slices[k].len; // index of `</slice>`
                let gap_e = slices[k + 1].start;
                if gap_e.saturating_sub(gap_s) > 2 {
                    first_row = k + 1;
                    break;
                }
            }
            let mut c = first_row.max(1);
            let r = match slices.len().checked_div(c) {
                Some(q) if q * c == slices.len() => q,
                _ => { c = slices.len(); 1 }
            };
            cols = c;
            let (sw0, sh0) = slices[0].grid;
            llm_sw = sw0;
            llm_sh = sh0;
            canvas_h = r * llm_sh;
            canvas_w = cols * llm_sw;
        } else {
            cols = 0;
            llm_sw = 0;
            llm_sh = 0;
            canvas_h = llm_th.max(1);
            canvas_w = llm_tw.max(1);
        }
        // Base coat for the whole group, then the markers and visual tokens.
        for slot in &mut out[group_start..group_end] { *slot = [base, base, base, 0]; }
        out[group_start] = [base, halo, halo, 0];
        if t_be < group_end { out[t_be] = [base, base + canvas_h as i32, base + canvas_w as i32, 0]; }
        // Thumbnail tokens: stretched over the canvas when there are slices.
        let n_thumb = thumb.len;
        if llm_th > 0 && llm_tw > 0 && llm_th * llm_tw == n_thumb {
            let h_c: Vec<i32> = if !slices.is_empty() && canvas_h > 0 && canvas_w > 0 {
                linspace_round(canvas_h as f64 - 1.0, llm_th)
            } else {
                (0..llm_th as i32).collect()
            };
            let w_c: Vec<i32> = if !slices.is_empty() && canvas_h > 0 && canvas_w > 0 {
                linspace_round(canvas_w as f64 - 1.0, llm_tw)
            } else {
                (0..llm_tw as i32).collect()
            };
            for r in 0..llm_th {
                for c in 0..llm_tw {
                    out[t_bs + r * llm_tw + c] = [base, base + h_c[r], base + w_c[c], 0];
                }
            }
        } else {
            for (k, slot) in out[t_bs..t_bs + n_thumb].iter_mut().enumerate() {
                let p = base + k as i32;
                *slot = [p, p, p, 0];
            }
        }
        // Slice tokens + `<slice>` / `</slice>` markers.
        for (k, sl) in slices.iter().enumerate() {
            let s_bs = sl.start;
            let s_be = sl.start + sl.len; // index of `</slice>`
            let n_s = sl.len;
            let (sw_k, sh_k) = sl.grid;
            let gr = k.checked_div(cols).unwrap_or(0);
            let gc = k.checked_rem(cols).unwrap_or(0);
            let h_off = (gr * llm_sh) as i32;
            let w_off = (gc * llm_sw) as i32;
            let slice_start_pos = s_bs.saturating_sub(1);
            if s_bs > 0 && slice_start_pos >= group_start {
                out[slice_start_pos] = [base, base + h_off, base + w_off, 0];
            }
            let (end_h, end_w) = if sh_k > 0 && sw_k > 0 {
                (h_off + sh_k as i32 - 1, w_off + sw_k as i32 - 1)
            } else {
                (h_off, w_off)
            };
            if s_be < group_end { out[s_be] = [base, base + end_h, base + end_w, 0]; }
            if sh_k > 0 && sw_k > 0 && sh_k * sw_k == n_s {
                for r in 0..sh_k {
                    for c in 0..sw_k {
                        out[s_bs + r * sw_k + c] = [base, base + h_off + r as i32, base + w_off + c as i32, 0];
                    }
                }
            } else {
                for (k2, slot) in out[s_bs..s_bs + n_s].iter_mut().enumerate() {
                    let p = base + k2 as i32;
                    *slot = [p, p, p, 0];
                }
            }
        }
        // Newlines between slice rows sit at the right edge of the row that just ended.
        if !slices.is_empty() && cols > 0 {
            for k in 0..slices.len() - 1 {
                let gap_s = slices[k].start + slices[k].len;
                let gap_e = slices[k + 1].start;
                if gap_e.saturating_sub(gap_s) <= 2 { continue; }
                let row_ended = k / cols;
                let boundary_h = ((row_ended + 1) * llm_sh) as i32 - 1;
                let right_edge_w = (cols * llm_sw) as i32;
                if gap_e > gap_s + 2 {
                    for slot in &mut out[gap_s + 1..gap_e - 1] {
                        *slot = [base, base + boundary_h, base + right_edge_w, 0];
                    }
                }
            }
        }
        pos = base + canvas_h.max(canvas_w) as i32 + 1;
        cursor = group_end;
    }
    // Remaining tokens after the last group are text.
    for slot in out.iter_mut().skip(cursor) {
        *slot = [pos, pos, pos, 0];
        pos += 1;
    }
    (out, pos)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::omni::prompt::MediaSpan;

    fn span(start: usize, len: usize, kind: SpanKind, grid: (usize, usize)) -> MediaSpan {
        MediaSpan { start, len, kind, chunk: 0, grid }
    }

    /// Text before, an unsliced 2x2-token image, then text after.
    #[test]
    fn unsliced_image_gets_a_2d_canvas() {
        // ids: [10, 11, <image>(20), u,u,u,u, </image>(21), 30]
        let sp = Structural { im_start: 20, im_end: 21, slice_start: 22, slice_end: 23 };
        let ids = [10, 11, 20, 0, 0, 0, 0, 21, 30];
        let spans = [span(3, 4, SpanKind::Overview, (2, 2))];
        let (pos, next) = canvas_positions(&ids, &spans, sp);
        assert_eq!(&pos[0..2], &[[0, 0, 0, 0], [1, 1, 1, 0]]);
        // base = 2, halo = 1, canvas 2x2
        assert_eq!(pos[2], [2, 1, 1, 0]);
        assert_eq!(&pos[3..7], &[
            [2, 2, 2, 0], [2, 2, 3, 0],
            [2, 3, 2, 0], [2, 3, 3, 0],
        ]);
        assert_eq!(pos[7], [2, 4, 4, 0]);
        assert_eq!(pos[8], [5, 5, 5, 0]);
        assert_eq!(next, 6);
    }

    /// One 1x2 slice grid: `<image>` thumbnail + two `<slice>` rows separated by a newline.
    #[test]
    fn sliced_image_positions_slices_on_the_canvas() {
        let sp = Structural { im_start: 20, im_end: 21, slice_start: 22, slice_end: 23 };
        // 0:<image> 1-4: thumb 5:</image> 6:<slice> 7-10: slice0 11:</slice> 12:\n 13:<slice> 14-17: slice1 18:</slice> 19:text
        let ids = [20, 0, 0, 0, 0, 21, 22, 0, 0, 0, 0, 23, 24, 22, 0, 0, 0, 0, 23, 30];
        let spans = [
            span(1, 4, SpanKind::Overview, (2, 2)),
            span(7, 4, SpanKind::Slice, (2, 2)),
            span(14, 4, SpanKind::Slice, (2, 2)),
        ];
        let (pos, next) = canvas_positions(&ids, &spans, sp);
        assert_eq!(pos[0], [0, 0, 0, 0]); // base 0, halo 0
        assert_eq!(pos[6], [0, 0, 0, 0]); // first `<slice>` at h_off 0, w_off 0
        assert_eq!(pos[7], [0, 0, 0, 0]);
        assert_eq!(pos[11], [0, 1, 1, 0]); // `</slice>` of slice 0
        assert_eq!(pos[12], [0, 1, 2, 0]); // newline at right edge of the row
        assert_eq!(pos[13], [0, 2, 0, 0]); // second row `<slice>`
        assert_eq!(pos[14], [0, 2, 0, 0]);
        assert_eq!(pos[18], [0, 3, 1, 0]);
        // canvas_h = 2 rows * 2 = 4, canvas_w = 1 * 2 = 2 -> next pos = 0 + 4 + 1 = 5
        assert_eq!(pos[19], [5, 5, 5, 0]);
        assert_eq!(next, 6);
    }
}
