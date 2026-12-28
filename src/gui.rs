//! Screenshot inference using a fixed, trusted execution plan for each model.
use ai00_engine::backend::{Backend, Buf};
use ai00_engine::gguf::Gguf;
use anyhow::{Context, Result, ensure};
use image::{RgbImage, imageops};
use serde_json::{Value, json};
use std::{borrow::Cow, path::Path, time::Instant};

enum Package<'a> {
    Directory(&'a Path),
    File(Gguf),
}

impl Package<'_> {
    fn half(&self) -> bool {
        matches!(self, Self::File(g) if g.get("ai00_gui.format").ok().and_then(|v| v.as_str()) == Some("engine-v3-f16"))
    }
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
                let half = self.half() && key.ends_with(".bin");
                ensure!(
                    t.ty == (if half { 1 } else { 24 }) && t.dims.len() == 1 && t.dims[0] > 0,
                    "invalid GUI tensor {key}"
                );
                let len = usize::try_from(t.dims[0])?
                    .checked_mul(if half { 2 } else { 1 })
                    .context("GUI size overflow")?;
                Ok(Cow::Borrowed(g.raw_bytes(t, len)?))
            }
        }
    }
}

#[derive(serde::Deserialize)]
struct Plan {
    input: usize,
    output: usize,
    offset: usize,
    arena: usize,
    weights: usize,
    ops: Vec<[i32; 18]>,
}

struct Model<'a> {
    tc: bool,
    capacity: usize,
    rt: &'a dyn Backend,
    plan: Plan,
    arena: Buf,
    weights: Buf,
    half: bool,
    params: Buf,
    labels: Vec<String>,
}

fn bytes(data: &[f32]) -> &[u8] {
    // SAFETY: a float slice is initialized and has no padding.
    unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), std::mem::size_of_val(data)) }
}

impl<'a> Model<'a> {
    fn open(rt: &'a dyn Backend, pkg: &Package, name: &str) -> Result<Self> {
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
        let expected: &[u8] = match name {
            "uitag" => include_bytes!("gui_plans/uitag.graph"),
            "screen" => include_bytes!("gui_plans/screen.graph"),
            "det" => include_bytes!("gui_plans/det.graph"),
            "rec" => include_bytes!("gui_plans/rec.graph"),
            _ => anyhow::bail!("unknown model"),
        };
        ensure!(
            pkg.read(&format!("{name}.graph"))?.as_ref() == expected,
            "unsupported {name} graph"
        );
        let plan: Plan = serde_json::from_slice(expected)?;
        let data = pkg.read(&format!("{name}.bin"))?;
        let half = pkg.half();
        ensure!(
            data.len() == plan.weights * if half { 2 } else { 4 },
            "invalid {name} weight size"
        );
        // Keep the allocation word aligned even for an odd number of half weights.
        let weights = rt.alloc(data.len().next_multiple_of(4))?;
        rt.htod(&data, &weights, 0)?;
        let mut capacity = if name == "rec" { OCR_BATCH } else { 1 };
        let arena = loop {
            let extra = if capacity > 1 { plan.input } else { 0 };
            match rt.alloc((plan.arena + extra) * capacity * 4) {
                Ok(buf) => break buf,
                Err(_) if capacity > 1 => capacity /= 2,
                Err(e) => return Err(e),
            }
        };
        let tc = half
            && rt.name() == "cuda"
            && matches!(name, "uitag" | "screen")
            && std::env::var_os("AI00_GUI_NO_TC").is_none();
        let instructions: Vec<_> = plan
            .ops
            .iter()
            .enumerate()
            .flat_map(|(idx, op)| {
                let mut args = *op;
                if idx == 0 && capacity > 1 {
                    args[3] = (capacity * plan.arena) as i32;
                    args[0] |= 1024;
                }
                if half {
                    args[0] |= 256;
                }
                args
            })
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let params = rt.alloc(instructions.len())?;
        rt.htod(&instructions, &params, 0)?;
        rt.sync()?;
        Ok(Self {
            tc,
            capacity,
            rt,
            plan,
            arena,
            weights,
            half,
            params,
            labels,
        })
    }

    fn infer(
        &self,
        input: &[f32],
        w: usize,
        h: usize,
        cols: usize,
        rows: usize,
    ) -> Result<Vec<f32>> {
        let batch = input.len() / self.plan.input;
        ensure!(
            input.len() == batch * self.plan.input
                && (1..=self.capacity).contains(&batch)
                && 3 * w * h == self.plan.input
                && cols * rows == self.plan.output,
            "incorrect GUI shape"
        );
        let offset = if self.capacity > 1 {
            self.capacity * self.plan.arena * 4
        } else {
            0
        };
        self.rt.htod(bytes(input), &self.arena, offset)?;
        let mut submit = || -> Result<()> {
            for (idx, op) in self.plan.ops.iter().enumerate() {
                // SAFETY: instructions are compiled into the engine, never provided by the GGUF.
                // All device allocations live until readback completes.
                unsafe {
                    self.rt.gui_op(
                        self.arena.addr(),
                        self.weights.addr(),
                        self.params.addr() + (idx * 72) as u64,
                        match op[0] {
                            1 if op[9] % 8 == 0 => op[1] as usize / 8,
                            17 if op[6] > 1024 => op[1] as usize * 256,
                            _ => op[1] as usize,
                        },
                        self.half,
                        batch,
                        self.plan.arena as u32,
                        self.tc
                            && op[0] == 1
                            && op[6] % 16 == 0
                            && op[9] % 16 == 0
                            && (op[10] * op[11]) % 16 == 0
                            && (op[12..] == [1, 1, 1, 1, 0, 0] || op[12..14] == [3, 3])
                            && op[4] < 0
                            && op[5] < 0,
                    )?;
                }
            }
            Ok(())
        };
        if self.rt.name() == "cuda" {
            self.rt
                .graph(self.arena.addr() + batch as u64, &mut submit)?;
        } else {
            submit()?;
        }
        // The OCR output kernel returns one winning token and confidence per timestep.
        let compact = self
            .plan
            .ops
            .last()
            .is_some_and(|op| op[0] == 17 && op[6] > 1024);
        let mut y = vec![
            0f32;
            if compact {
                rows * 2 * batch
            } else {
                self.plan.output
            }
        ];
        // SAFETY: all bit patterns are valid f32, and y is exclusively borrowed for readback.
        let buf = unsafe { std::slice::from_raw_parts_mut(y.as_mut_ptr().cast(), y.len() * 4) };
        self.rt.dtoh(&self.arena, self.plan.offset * 4, buf)?;
        ensure!(y.iter().all(|v| v.is_finite()), "nonfinite GUI output");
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
    for row in probs.chunks_exact(2) {
        let id = row[0] as usize;
        if id >= labels.len() {
            return (String::new(), 0.);
        }
        if id != 0 && id != previous {
            text.push_str(&labels[id]);
            score += row[1];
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

const OCR_BATCH: usize = 8;

fn ocr(det: &Model, rec: &Model, img: &RgbImage) -> Result<Vec<Value>> {
    let x = resize(img, [640, 640], [0, 0, 640, 640], 0., false, |v, c| {
        (v / 255. - [0.485, 0.456, 0.406][c]) / [0.229, 0.224, 0.225][c]
    });
    let probs = det.infer(&x, 640, 640, 640, 640)?;
    let (sx, sy) = (img.width() as f32 / 640., img.height() as f32 / 640.);
    let mut results = Vec::new();
    let boxes = regions(&probs, 640, 640);
    for group in boxes.chunks(rec.capacity) {
        let mut inputs = Vec::with_capacity(group.len() * rec.plan.input);
        let mut rects = Vec::with_capacity(group.len());
        for &[l, t, r, b] in group {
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
            let width = ((crop.width() as f32 * 48. / crop.height() as f32).round_ties_even()
                as usize)
                .clamp(1, 320);
            let input = resize(&crop, [320, 48], [0, 0, width, 48], 0., false, |v, _| {
                v / 127.5 - 1.
            });
            inputs.extend(input);
            rects.push(rect);
        }
        if rects.is_empty() {
            continue;
        }
        let predictions = rec.infer(&inputs, 320, 48, rec.labels.len(), 40)?;
        for (rect @ [x, y, _, _], tokens) in rects.into_iter().zip(predictions.chunks_exact(80)) {
            let (text, score) = decode(tokens, &rec.labels);
            if score >= 0.5 && !text.trim().is_empty() {
                results.push(((y, x), json!({"box":rect,"text":text,"score":score})));
            }
        }
    }
    results.sort_by_key(|v| v.0);
    Ok(results.into_iter().map(|v| v.1).collect())
}

impl Drop for Model<'_> {
    fn drop(&mut self) {
        if self.rt.name() == "cuda" {
            for batch in 1..=self.capacity {
                let _ = self.rt.graph_drop(self.arena.addr() + batch as u64);
            }
        }
    }
}

pub fn parse(
    model: &Path,
    image: Option<&Path>,
    task: &str,
    device: usize,
    backend: &str,
) -> Result<()> {
    let pkg = if model.is_dir() {
        Package::Directory(model)
    } else {
        let g = Gguf::open(model)?;
        ensure!(
            g.get("general.architecture")?.as_str() == Some("ai00_gui")
                && matches!(
                    g.get("ai00_gui.format")?.as_str(),
                    Some("engine-v2" | "engine-v3-f16")
                ),
            "expected ai00_gui engine-v2 or engine-v3-f16 GGUF"
        );
        Package::File(g)
    };
    let rt: Box<dyn Backend> = match backend {
        "cuda" => Box::new(ai00_engine::cuda::Gpu::new(device)?),
        "vulkan" => Box::new(ai00_engine::vulkan::Vk::new(device)?),
        "auto" => match ai00_engine::cuda::Gpu::new(device) {
            Ok(gpu) => Box::new(gpu),
            Err(e) => {
                eprintln!("CUDA unavailable ({e}), trying Vulkan");
                Box::new(ai00_engine::vulkan::Vk::new(device)?)
            }
        },
        _ => anyhow::bail!("invalid backend"),
    };
    let mut models = Vec::new();
    for name in ["uitag", "screen", "ocr"] {
        if task != "all" && name != task {
            continue;
        }
        let net = Model::open(rt.as_ref(), &pkg, if name == "ocr" { "det" } else { name })?;
        let rec = (name == "ocr")
            .then(|| Model::open(rt.as_ref(), &pkg, "rec"))
            .transpose()?;
        models.push((name, net, rec));
    }
    drop(pkg);
    let mut previous: Option<(RgbImage, Value)> = None;
    let mut process = |path: &Path, incremental: bool| -> Result<Value> {
        let img = ai00_engine::vision::decode_bytes(&std::fs::read(path)?)?;
        ensure!(img.width() > 0 && img.height() > 0, "empty screenshot");
        let mut output = json!({"backend":rt.name(),"device":device,"width":img.width(),"height":img.height(),"milliseconds":{}});
        let mut roi = None;
        if incremental
            && let Some((old, prior)) = &previous
            && old.dimensions() == img.dimensions()
        {
            match changed_region(old, &img) {
                None => {
                    let mut cached = prior.clone();
                    cached["mode"] = json!("cached");
                    cached["milliseconds"] = json!({});
                    if let Some(obj) = cached.as_object_mut() {
                        obj.remove("region");
                    }
                    return Ok(cached);
                }
                Some(r)
                    if (r[2] - r[0]) as u64 * (r[3] - r[1]) as u64 * 2
                        < img.width() as u64 * img.height() as u64 =>
                {
                    // Include entire intersecting boxes so a crop edge cannot erase
                    // the unmodified half of a long label. Large spans force a full frame.
                    roi = expand_region(r, prior, img.width(), img.height())?;
                }
                _ => {}
            }
        }
        let crop = roi.map(|[l, t, r, b]| imageops::crop_imm(&img, l, t, r - l, b - t).to_image());
        let frame = crop.as_ref().unwrap_or(&img);
        for (name, net, rec) in &models {
            let start = Instant::now();
            let mut items = match rec {
                Some(rec) => ocr(net, rec, frame)?,
                None => detect(net, frame)?,
            };
            if let Some([l, t, r, b]) = roi {
                for item in &mut items {
                    for (j, v) in [l, t, l, t].into_iter().enumerate() {
                        item["box"][j] =
                            json!(item["box"][j].as_u64().context("invalid box")? + v as u64);
                    }
                }
                if let Some((_, prior)) = &previous {
                    for item in prior[*name].as_array().context("invalid previous result")? {
                        let [x, y, u, v]: [u32; 4] = serde_json::from_value(item["box"].clone())?;
                        if u <= l || x >= r || v <= t || y >= b {
                            items.push(item.clone());
                        }
                    }
                }
                if *name == "ocr" {
                    items.sort_by_key(|v| (v["box"][1].as_u64(), v["box"][0].as_u64()));
                } else {
                    items.sort_by(|a, b| {
                        b["score"]
                            .as_f64()
                            .partial_cmp(&a["score"].as_f64())
                            .unwrap_or(std::cmp::Ordering::Equal)
                    });
                    items.truncate(500);
                }
            }
            output[*name] = Value::Array(items);
            output["milliseconds"][*name] = json!(start.elapsed().as_secs_f64() * 1000.);
        }
        if image.is_none() {
            output["mode"] = json!(if roi.is_some() { "region" } else { "full" });
            if let Some(r) = roi {
                output["region"] = json!(r);
            }
            previous = Some((img, output.clone()));
        }
        Ok(output)
    };
    if let Some(path) = image {
        println!("{}", process(path, false)?);
        return Ok(());
    }
    use std::io::{BufRead, Write};
    #[derive(serde::Deserialize)]
    struct Request {
        image: std::path::PathBuf,
        #[serde(default)]
        incremental: bool,
    }
    for line in std::io::stdin().lock().lines() {
        let line = line?;
        let result = serde_json::from_str::<Request>(&line)
            .map_err(anyhow::Error::from)
            .and_then(|q| process(&q.image, q.incremental));
        println!(
            "{}",
            result.unwrap_or_else(|e| json!({"error":e.to_string()}))
        );
        std::io::stdout().flush()?;
    }
    Ok(())
}

fn expand_region(mut area: [u32; 4], prior: &Value, w: u32, h: u32) -> Result<Option<[u32; 4]>> {
    let boxes = ["uitag", "screen", "ocr"]
        .into_iter()
        .filter_map(|k| prior[k].as_array())
        .flatten()
        .map(|v| serde_json::from_value::<[u32; 4]>(v["box"].clone()))
        .collect::<Result<Vec<_>, _>>()?;
    for _ in 0..8 {
        let before = area;
        for &[x, y, u, v] in &boxes {
            let [l, t, r, b] = area;
            if u > l && x < r && v > t && y < b {
                area = [l.min(x), t.min(y), r.max(u), b.max(v)];
            }
        }
        let [l, t, r, b] = area;
        if (r - l) as u64 * (b - t) as u64 * 2 >= w as u64 * h as u64 {
            return Ok(None);
        }
        if area == before {
            return Ok(Some(area));
        }
    }
    Ok(None)
}

fn changed_region(old: &RgbImage, new: &RgbImage) -> Option<[u32; 4]> {
    let (w, h) = new.dimensions();
    let (mut l, mut t, mut r, mut b) = (w, h, 0u32, 0u32);
    for (i, (a, z)) in old.pixels().zip(new.pixels()).enumerate() {
        if a == z {
            continue;
        }
        let (x, y) = (i as u32 % w, i as u32 / w);
        l = l.min(x);
        t = t.min(y);
        r = r.max(x + 1);
        b = b.max(y + 1);
    }
    (r > 0).then(|| {
        [
            l.saturating_sub(96),
            t.saturating_sub(64),
            r.saturating_add(96).min(w),
            b.saturating_add(64).min(h),
        ]
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn region_includes_crossing_text_and_falls_back_for_large_spans() -> Result<()> {
        let prior = json!({"ocr":[{"box":[2,3,80,12]}]});
        assert_eq!(
            expand_region([40, 4, 90, 20], &prior, 200, 100)?,
            Some([2, 3, 90, 20])
        );
        assert_eq!(expand_region([40, 4, 90, 20], &prior, 100, 22)?, None);
        Ok(())
    }
    #[test]
    fn frame_delta_clips_context_at_edges() {
        let a = RgbImage::new(400, 300);
        let mut b = a.clone();
        assert_eq!(changed_region(&a, &b), None);
        b.put_pixel(399, 0, image::Rgb([1, 2, 3]));
        assert_eq!(changed_region(&a, &b), Some([303, 0, 400, 65]));
    }
    #[test]
    fn recognition_batch_uses_disjoint_inputs_and_compact_outputs() {
        let plan: Plan = serde_json::from_str(include_str!("gui_plans/rec.graph")).unwrap();
        assert_eq!(plan.input, 320 * 48 * 3);
        assert_eq!(plan.ops[0][3], 0);
        let last = plan.ops.last().unwrap();
        assert_eq!((last[0], last[1], last[6]), (17, 40, 18385));
        assert_eq!(last[2] as usize, plan.offset);
        let logits = last[3] as usize;
        assert!(logits + plan.output <= plan.offset);
        assert!(plan.offset + 80 * OCR_BATCH <= plan.arena);
        for batch in 1..=OCR_BATCH {
            for item in 0..batch {
                let shift = item * plan.arena;
                let src = OCR_BATCH * plan.arena + item * plan.input - shift;
                assert!(shift + src >= batch * plan.arena);
                assert!(shift + src + plan.input <= OCR_BATCH * (plan.arena + plan.input));
            }
        }
    }
    #[test]
    fn fixed_graph_outputs_and_dispatch_sizes() {
        for (graph, output) in [
            (include_str!("gui_plans/uitag.graph"), 13 * 8400),
            (include_str!("gui_plans/screen.graph"), 59 * 8400),
            (include_str!("gui_plans/det.graph"), 640 * 640),
            (include_str!("gui_plans/rec.graph"), 40 * 18385),
        ] {
            let p: Plan = serde_json::from_str(graph).unwrap();
            assert_eq!(p.output, output);
            assert!(p.offset + p.output <= p.arena);
            for op in p.ops {
                assert!((1..=21).contains(&op[0]));
                assert!(op[1] > 0 && op[1] <= 65535 * 256);
                assert!(op[2] >= 0 && (op[2] + op[1]) as usize <= p.arena);
                if op[0] == 17 && op[6] > 1024 {
                    assert_eq!((op[1], op[6], op[7]), (40, 18385, 1));
                }
            }
        }
    }
    #[test]
    fn gui_ctc_preserves_repeated_char_after_blank() {
        let (text, score) = decode(
            &[1., 1., 1., 1., 0., 1., 1., 1.],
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
