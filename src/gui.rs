//! Native screenshot inference. Only the optional Vulkan operator library lives outside the executable.
use ai00_engine::gguf::Gguf;
use anyhow::{Context, Result, ensure};
use image::{RgbImage, imageops};
use libloading::Library;
use serde_json::{Value, json};
use std::{
    borrow::Cow,
    ffi::{CString, c_char, c_void},
    path::Path,
    time::Instant,
};

enum Package<'a> {
    Directory(&'a Path),
    File(Gguf),
}

impl Package<'_> {
    fn read(&self, key: &str) -> Result<Cow<'_, [u8]>> {
        match self {
            Self::Directory(dir) => Ok(Cow::Owned(
                std::fs::read(dir.join(key)).with_context(|| format!("read {key}"))?,
            )),
            Self::File(g) => {
                let t = g
                    .tensors
                    .get(key)
                    .with_context(|| format!("missing {key}"))?;
                ensure!(
                    t.ty == 24 && t.dims.len() == 1 && t.dims[0] > 0,
                    "invalid GUI tensor {key}"
                );
                Ok(Cow::Borrowed(g.raw_bytes(t, t.dims[0].try_into()?)?))
            }
        }
    }
}

type Open = unsafe extern "C" fn(i32, *const c_char, *const u8, usize, *mut *mut c_void) -> i32;
type Infer = unsafe extern "C" fn(*mut c_void, *const f32, i32, i32, *mut f32, i32, i32) -> i32;
type Free = unsafe extern "C" fn(*mut c_void);

struct Runtime {
    open: Open,
    infer: Infer,
    free: Free,
    shutdown: unsafe extern "C" fn(),
    device: i32,
    _library: Library,
}

impl Drop for Runtime {
    fn drop(&mut self) {
        // All models borrow this CLI runtime. Release Vulkan before Windows unloads the DLL.
        unsafe { (self.shutdown)() }
    }
}

impl Runtime {
    fn load(device: usize) -> Result<Self> {
        let path =
            std::env::current_exe()?.with_file_name(libloading::library_filename("ai00_gui"));
        // SAFETY: only load the engine's sibling library, never a path supplied by a model.
        // Versioned symbols match native/gui/gui.cpp. Runtime outlives every Model.
        unsafe {
            let lib = Library::new(&path)
                .with_context(|| format!("load native Vulkan runtime {}", path.display()))?;
            Ok(Self {
                open: *lib.get(b"ai00_gui_open_v1")?,
                infer: *lib.get(b"ai00_gui_infer_v1")?,
                free: *lib.get(b"ai00_gui_free_v1")?,
                shutdown: *lib.get(b"ai00_gui_shutdown_v1")?,
                device: device.try_into()?,
                _library: lib,
            })
        }
    }
}

struct Model<'a> {
    rt: &'a Runtime,
    net: *mut c_void,
    labels: Vec<String>,
}

impl Drop for Model<'_> {
    fn drop(&mut self) {
        // SAFETY: the handle is uniquely owned and created by the matching library.
        unsafe { (self.rt.free)(self.net) }
    }
}

impl<'a> Model<'a> {
    fn open(rt: &'a Runtime, pkg: &Package, name: &str) -> Result<Self> {
        let labels = match name {
            "det" => Vec::new(),
            "rec" => {
                let chars: Vec<String> = serde_json::from_slice(&pkg.read("rec.json")?)?;
                ensure!(
                    chars.len() == 18385 && chars[0].is_empty(),
                    "invalid PP-OCRv5 vocabulary"
                );
                chars
            }
            _ => {
                let map: std::collections::HashMap<usize, String> =
                    serde_json::from_slice(&pkg.read(&format!("{name}.json"))?)?;
                ensure!(
                    map.len() == if name == "uitag" { 9 } else { 55 },
                    "invalid {name} labels"
                );
                (0..map.len())
                    .map(|i| map.get(&i).cloned().context("non-contiguous labels"))
                    .collect::<Result<_>>()?
            }
        };
        let param = CString::new(pkg.read(&format!("{name}.param"))?.as_ref())?;
        let data = pkg.read(&format!("{name}.bin"))?;
        let mut net = std::ptr::null_mut();
        // SAFETY: the reader copies the bounded weight slice before returning.
        let code = unsafe {
            (rt.open)(
                rt.device,
                param.as_ptr(),
                data.as_ptr(),
                data.len(),
                &mut net,
            )
        };
        ensure!(
            code == 0 && !net.is_null(),
            "{name}: Vulkan model load failed ({code})"
        );
        Ok(Self { rt, net, labels })
    }

    fn infer(
        &self,
        input: &[f32],
        w: usize,
        h: usize,
        cols: usize,
        rows: usize,
    ) -> Result<Vec<f32>> {
        ensure!(input.len() == 3 * w * h, "incorrect input size");
        let mut y = vec![0.; cols * rows];
        // SAFETY: dimensions are fixed by the four supported architectures. The bridge
        // checks the output shape and copies exactly cols*rows floats into y.
        let code = unsafe {
            (self.rt.infer)(
                self.net,
                input.as_ptr(),
                w as i32,
                h as i32,
                y.as_mut_ptr(),
                cols as i32,
                rows as i32,
            )
        };
        ensure!(
            code == 0 && y.iter().all(|v| v.is_finite()),
            "invalid Vulkan output ({code})"
        );
        Ok(y)
    }
}

// Center-aligned bilinear resize into planar RGB or BGR, with explicit letterbox padding.
fn resize(
    img: &RgbImage,
    shape: [usize; 2],
    rect: [usize; 4],
    pad: f32,
    rgb: bool,
    normalize: impl Fn(f32, usize) -> f32,
) -> Vec<f32> {
    let [w, h] = shape;
    let [left, top, nw, nh] = rect;
    let mut out = vec![pad; 3 * w * h];
    let axis = |j: usize, src: u32, dst: usize| {
        let t = ((j as f32 + 0.5) * src as f32 / dst as f32 - 0.5).clamp(0., (src - 1) as f32);
        (t as u32, (t as u32 + 1).min(src - 1), t.fract())
    };
    for y in 0..nh {
        let (y0, y1, fy) = axis(y, img.height(), nh);
        for x in 0..nw {
            let (x0, x1, fx) = axis(x, img.width(), nw);
            for c in 0..3 {
                let k = if rgb { c } else { 2 - c };
                let row = |r| {
                    img.get_pixel(x0, r)[k] as f32 * (1. - fx) + img.get_pixel(x1, r)[k] as f32 * fx
                };
                out[(c * h + top + y) * w + left + x] =
                    normalize((row(y0) * (1. - fy) + row(y1) * fy).round(), c);
            }
        }
    }
    out
}

type Rect = [f32; 4];
fn clip(b: Rect, img: &RgbImage) -> Option<[u32; 4]> {
    let [x, y, r, d] = b.map(|v| v.round_ties_even() as u32);
    let (r, d) = (r.min(img.width()), d.min(img.height()));
    (x < r && y < d).then_some([x, y, r, d])
}

fn overlap(a: Rect, b: Rect) -> bool {
    let area = |r: Rect| (r[2] - r[0]) * (r[3] - r[1]);
    let intersection =
        (a[2].min(b[2]) - a[0].max(b[0])).max(0.) * (a[3].min(b[3]) - a[1].max(b[1])).max(0.);
    intersection > 0.5 * (area(a) + area(b) - intersection)
}

fn detect(net: &Model, img: &RgbImage) -> Result<Vec<Value>> {
    let scale = 640. / img.width().max(img.height()) as f32;
    let [w, h] = [img.width(), img.height()]
        .map(|d| ((d as f32 * scale).round_ties_even() as usize).clamp(1, 640));
    let (l, t) = ((640 - w) / 2, (640 - h) / 2);
    let input = resize(img, [640, 640], [l, t, w, h], 114. / 255., true, |v, _| {
        v / 255.
    });
    const N: usize = 8400;
    let p = net.infer(&input, 640, 640, N, 4 + net.labels.len())?;
    let mut boxes = Vec::new();
    for i in 0..N {
        let mut label = 0;
        for c in 1..net.labels.len() {
            if p[(4 + c) * N + i] > p[(4 + label) * N + i] {
                label = c;
            }
        }
        let score = p[(4 + label) * N + i];
        if score <= 0.1 {
            continue;
        }
        let (x, y) = (p[i] - l as f32, p[N + i] - t as f32);
        let (dw, dh) = (p[2 * N + i] * 0.5, p[3 * N + i] * 0.5);
        boxes.push((
            score,
            label,
            [x - dw, y - dh, x + dw, y + dh].map(|v| v / scale),
        ));
    }
    boxes.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut keep = Vec::new();
    let mut detections = Vec::new();
    for (score, label, b) in boxes {
        if keep.iter().any(|&(c, r)| label == c && overlap(b, r)) {
            continue;
        }
        keep.push((label, b));
        if let Some(rect) = clip(b, img) {
            detections.push(json!({"box":rect,"label":net.labels[label],"score":score}));
        }
        if keep.len() == 500 {
            break;
        }
    }
    Ok(detections)
}

fn decode(probs: &[f32], labels: &[String]) -> (String, f32) {
    let (mut previous, mut count, mut score) = (0, 0, 0.);
    let mut text = String::new();
    for row in probs.chunks_exact(labels.len()) {
        let id = (1..row.len()).fold(0, |a, b| if row[b] > row[a] { b } else { a });
        if id != 0 && id != previous {
            text.push_str(&labels[id]);
            score += row[id];
            count += 1;
        }
        previous = id;
    }
    (text, score / count.max(1) as f32)
}

fn regions(p: &[f32], w: usize, h: usize) -> Vec<[usize; 4]> {
    let mut active: Vec<_> = p.iter().map(|&v| v > 0.3).collect();
    let mut boxes = Vec::new();
    let mut stack = Vec::new();
    for seed in 0..active.len() {
        if !active[seed] {
            continue;
        }
        let (mut l, mut t, mut r, mut b) = (w, h, 0, 0);
        active[seed] = false;
        stack.push(seed);
        while let Some(i) = stack.pop() {
            let (x, y) = (i % w, i / w);
            l = l.min(x);
            t = t.min(y);
            r = r.max(x + 1);
            b = b.max(y + 1);
            for yy in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for xx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    if std::mem::take(&mut active[yy * w + xx]) {
                        stack.push(yy * w + xx);
                    }
                }
            }
        }
        if (r - l).min(b - t) < 2 {
            continue;
        }
        let sum: f32 = (t..b)
            .map(|y| p[y * w + l..y * w + r].iter().sum::<f32>())
            .sum();
        if sum >= 0.45 * ((r - l) * (b - t)) as f32 {
            boxes.push([l, t, r, b]);
        }
    }
    boxes.sort_by_key(|[l, t, r, b]| std::cmp::Reverse((r - l) * (b - t)));
    boxes.truncate(500);
    boxes
}

fn ocr(det: &Model, rec: &Model, img: &RgbImage) -> Result<Vec<Value>> {
    let x = resize(img, [640, 640], [0, 0, 640, 640], 0., false, |v, c| {
        (v / 255. - [0.485, 0.456, 0.406][c]) / [0.229, 0.224, 0.225][c]
    });
    let probs = det.infer(&x, 640, 640, 640, 640)?;
    let (sx, sy) = (img.width() as f32 / 640., img.height() as f32 / 640.);
    let mut results = Vec::new();
    for [l, t, r, b] in regions(&probs, 640, 640) {
        let pad = (r - l).min(b - t) as f32 * 0.7;
        let Some(rect @ [x, y, right, bottom]) = clip(
            [
                (l as f32 - pad) * sx,
                (t as f32 - pad) * sy,
                (r as f32 + pad) * sx,
                (b as f32 + pad) * sy,
            ],
            img,
        ) else {
            continue;
        };
        let crop = imageops::crop_imm(img, x, y, right - x, bottom - y).to_image();
        let width = ((crop.width() as f32 * 48. / crop.height() as f32).round_ties_even() as usize)
            .clamp(1, 320);
        let input = resize(&crop, [320, 48], [0, 0, width, 48], 0., false, |v, _| {
            v / 127.5 - 1.
        });
        let (text, score) = decode(
            &rec.infer(&input, 320, 48, rec.labels.len(), 40)?,
            &rec.labels,
        );
        if score >= 0.5 && !text.trim().is_empty() {
            results.push(((y, x), json!({"box":rect,"text":text,"score":score})));
        }
    }
    results.sort_by_key(|v| v.0);
    Ok(results.into_iter().map(|v| v.1).collect())
}

pub fn parse(model: &Path, image: &Path, task: &str, device: usize) -> Result<Value> {
    let pkg = if model.is_dir() {
        Package::Directory(model)
    } else {
        let g = Gguf::open(model)?;
        ensure!(
            g.get("general.architecture")?.as_str() == Some("ai00_gui")
                && g.get("ai00_gui.format")?.as_str() == Some("ncnn-v1"),
            "expected ai00_gui ncnn-v1 GGUF"
        );
        Package::File(g)
    };
    let img = ai00_engine::vision::decode_bytes(&std::fs::read(image)?)?;
    ensure!(img.width() > 0 && img.height() > 0, "empty screenshot");
    let rt = Runtime::load(device)?;
    let mut output = json!({"backend":"vulkan","device":device,"width":img.width(),"height":img.height(),"milliseconds":{}});
    for name in ["uitag", "screen", "ocr"] {
        if task != "all" && task != name {
            continue;
        }
        let net = Model::open(&rt, &pkg, if name == "ocr" { "det" } else { name })?;
        let rec = (name == "ocr")
            .then(|| Model::open(&rt, &pkg, "rec"))
            .transpose()?;
        let start = Instant::now();
        let items = match rec.as_ref() {
            Some(rec) => ocr(&net, rec, &img)?,
            None => detect(&net, &img)?,
        };
        output[name] = Value::Array(items);
        output["milliseconds"][name] = json!(start.elapsed().as_secs_f64() * 1000.);
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gui_ctc_preserves_repeated_char_after_blank() {
        let (text, score) = decode(
            &[0., 1., 0., 1., 1., 0., 0., 1.],
            &[String::new(), "好".into()],
        );
        assert_eq!(text, "好好");
        assert_eq!(score, 1.);
    }
    #[test]
    fn gui_regions_and_clipping() {
        assert_eq!(regions(&[1., 1., 0., 1., 1., 0.], 3, 2), vec![[0, 0, 2, 2]]);
        let img = RgbImage::new(6, 4);
        assert_eq!(clip([-1., 0., 7., 8.], &img), Some([0, 0, 6, 4]));
        assert_eq!(clip([7., 0., 9., 3.], &img), None);
        assert!(overlap([0., 0., 4., 4.], [0., 0., 4., 3.]));
        assert!(!overlap([0., 0., 1., 1.], [2., 2., 4., 4.]));
    }
}
