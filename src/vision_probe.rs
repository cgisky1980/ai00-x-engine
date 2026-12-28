//! `ai00-engine vision-probe`: offline DeskForge hidden-state export for GUI-grounding head training.
//!
//! For each JSONL manifest row `{"id","image","instruction"}` the tool builds the exact prompt the CUA-RSI DeskForge
//! VL runtime sends (system prompt, image first, instruction, thinking off, the model's Jinja chat template), runs
//! the prefill twice (probe off for the baseline greedy reply, probe on for the hidden rows) and writes FP16
//! features plus JSON metadata. The probe only queues device-to-device copies of the post-residual hidden rows of
//! the requested layers (post residual add, before the next normalization), so the forward numerics stay the same;
//! the tool asserts the probe-on and probe-off greedy replies are identical.

use crate::{build_image_prompt, decode, open_mtp_gguf, template, Engine, ImageInput, Runner};
use ai00_engine::{say, term};
use ai00_engine::chat::{Msg, IMAGE_MARK};
use ai00_engine::gpu_model::ProbeSpec;
use ai00_engine::tokenizer::Tokenizer;
use ai00_engine::vision::{self, VisionProjector};
use anyhow::{bail, ensure, Context};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub struct VisionProbeOptions {
    pub model: PathBuf,
    pub mmproj: Option<PathBuf>,
    pub system_prompt: Option<PathBuf>,
    pub manifest: PathBuf,
    pub out: PathBuf,
    pub layers: String,
    pub max_new: usize,
    pub meta: Option<PathBuf>,
}

#[derive(serde::Deserialize)]
struct Row {
    id: String,
    image: String,
    instruction: String,
    #[serde(default)]
    system: Option<String>,
}

/// Encoded image of the previous manifest row: a manifest grouped by image then encodes each screenshot once.
#[derive(Clone)]
struct CachedImage {
    orig_w: usize,
    orig_h: usize,
    resized_w: usize,
    resized_h: usize,
    nx: usize,
    ny: usize,
    feats: Vec<Vec<f32>>,
}

fn fnv1a64(ids: &[u32]) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &id in ids {
        for b in id.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
    }
    format!("{h:016x}")
}

fn write_f16(path: &Path, vals: &[f32], out: &mut Vec<u8>) -> anyhow::Result<()> {
    out.clear();
    out.reserve(vals.len() * 2);
    for &v in vals { out.extend_from_slice(&half::f16::from_f32(v).to_le_bytes()); }
    std::fs::write(path, &out).with_context(|| format!("write {}", path.display()))
}

/// Continuous grid round-trip error (pixels) of the recorded preprocessing transform: original pixel -> resized
/// pixel -> grid coordinate -> back to original pixels through `orig_w / nx` (the inverse of `smart_resize` +
/// `resize_bilinear`, which keeps the full image with no crop or pad).
fn grid_roundtrip_max_px(orig_w: usize, orig_h: usize, resized_w: usize, resized_h: usize, nx: usize, ny: usize) -> f64 {
    if orig_w == 0 || orig_h == 0 || nx == 0 || ny == 0 { return f64::NAN; }
    let (sx, sy) = (resized_w as f64 / orig_w as f64, resized_h as f64 / orig_h as f64);
    let (ow, oh) = (orig_w as f64, orig_h as f64);
    let pts = [(0.0, 0.0), (ow, 0.0), (0.0, oh), (ow, oh), (ow / 2.0, oh / 2.0), (ow * 0.25, oh * 0.75), (ow * 0.9, oh * 0.1)];
    pts.iter().fold(0f64, |m, &(px, py)| {
        let (fx, fy) = (px * sx, py * sy);
        let (gx, gy) = (fx / (resized_w as f64 / nx as f64), fy / (resized_h as f64 / ny as f64));
        let (bx, by) = (gx * ow / nx as f64, gy * oh / ny as f64);
        m.max((bx - px).abs()).max((by - py).abs())
    })
}

pub fn run(o: VisionProbeOptions, engine: &mut Engine) -> anyhow::Result<()> {
    ensure!(engine.gpu, "vision-probe needs --gpu");
    engine.temp = Some(0.0);
    engine.mtp = Some(0);
    engine.jinja = true;
    let (interval, pretty, graph) = engine.status_options()?;
    term::live(false, interval, pretty, graph);
    engine.ds_env()?;
    let g = engine.open_model(&o.model)?;
    engine.take_sampling(&g);
    engine.temp = Some(0.0);
    // The GGUF's own Jinja chat template; fall back to a sibling chat_template.jinja when the file has none.
    if engine.chat_template.is_none() && g.meta.get("tokenizer.chat_template").and_then(|v| v.as_str()).is_none() {
        if let Some(sibling) = o.model.parent().map(|d| d.join("chat_template.jinja")).filter(|p| p.exists()) {
            engine.chat_template = Some(sibling);
        }
    }
    let (tpl, jinja) = template(&g, engine)?;
    let jinja = jinja.context("vision-probe needs a Jinja chat template (the GGUF's tokenizer.chat_template or --chat-template)")?;
    let tok = Tokenizer::from_gguf(&g)?;

    let mmproj = match o.mmproj.clone().or_else(|| engine.mmproj_for(&o.model)) {
        Some(p) => p,
        None => bail!("vision-probe needs --mmproj (or an mmproj*.gguf next to the model)"),
    };
    let projector = VisionProjector::open(&mmproj).with_context(|| format!("open mmproj {}", mmproj.display()))?;
    let sys_path = match o.system_prompt.clone().or_else(|| {
        o.model.parent().map(|d| d.join("system_prompt.txt")).filter(|p| p.exists())
    }) {
        Some(p) => p,
        None => bail!("vision-probe needs --system-prompt (or system_prompt.txt next to the model)"),
    };
    let sys_default = std::fs::read_to_string(&sys_path).with_context(|| format!("read {}", sys_path.display()))?;

    let mut layer_numbers: Vec<usize> = Vec::new();
    for part in o.layers.split(',') {
        let n: usize = part.trim().parse().with_context(|| format!("--layers `{}`", part.trim()))?;
        ensure!(n >= 1, "--layers: layer numbers are 1-based, got {n}");
        ensure!(!layer_numbers.contains(&n), "--layers: duplicate layer {n}");
        layer_numbers.push(n);
    }
    ensure!(!layer_numbers.is_empty(), "--layers: no layers given");
    let layer_ids: Vec<usize> = layer_numbers.iter().map(|&n| n - 1).collect();

    let meta_json: Value = match &o.meta {
        Some(p) => serde_json::from_str(&std::fs::read_to_string(p).with_context(|| format!("read meta {}", p.display()))?)?,
        None => Value::Null,
    };
    let manifest_dir = o.manifest.parent().map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from("."));
    let manifest_text = std::fs::read_to_string(&o.manifest).with_context(|| format!("read manifest {}", o.manifest.display()))?;
    let mut rows: Vec<Row> = Vec::new();
    for (n, line) in manifest_text.lines().enumerate() {
        if line.trim().is_empty() { continue; }
        let row: Row = serde_json::from_str(line).with_context(|| format!("manifest {} line {}", o.manifest.display(), n + 1))?;
        ensure!(!row.id.is_empty() && row.id.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.')),
            "manifest line {}: id `{}` must be [A-Za-z0-9._-]+", n + 1, row.id);
        rows.push(row);
    }
    ensure!(!rows.is_empty(), "manifest {} has no rows", o.manifest.display());

    let samples_dir = o.out.join("samples");
    std::fs::create_dir_all(&samples_dir).with_context(|| format!("create {}", samples_dir.display()))?;

    let aux_g = open_mtp_gguf(engine.aux_model_path())?;
    let m = engine.load_text_model(&g, aux_g.as_ref())?;
    let mut r = engine.text_runner(&m, &o.model)?;
    let (free_after_load, total_vram) = match &r {
        Runner::Gpu(gm) => gm.gpu.mem_info()?,
        _ => bail!("vision-probe needs the GPU text runner"),
    };

    let vision_start = tok.token_id("<|vision_start|>").context("tokenizer has no <|vision_start|>")?;
    let vision_end = tok.token_id("<|vision_end|>").context("tokenizer has no <|vision_end|>")?;
    let image_pad = tok.token_id("<|image_pad|>").context("tokenizer has no <|image_pad|>")?;
    let im_end_id = tok.token_id("<|im_end|>").context("tokenizer has no <|im_end|>")?;
    let cfg = projector.cfg().clone();
    let align = cfg.merge_align().max(1);

    let started = Instant::now();
    let mut summary: Vec<Value> = Vec::with_capacity(rows.len());
    let mut all_identical = true;
    let mut scratch = Vec::new();
    let mut non_finite_total = 0usize;
    let mut total_encode_ms = 0f64;
    let mut total_prefill_off_ms = 0f64;
    let mut total_prefill_on_ms = 0f64;
    let mut total_gen_off_ms = 0f64;
    let mut total_gen_on_ms = 0f64;
    let mut last_image: Option<(String, CachedImage)> = None;

    for (ri, row) in rows.iter().enumerate() {
        let t_row = Instant::now();
        let src = Path::new(&row.image);
        let img_path = if src.is_absolute() { src.to_path_buf() } else { manifest_dir.join(src) };
        let img_key = img_path.to_string_lossy().into_owned();

        let (enc, encode_ms, encode_cached) = match last_image.as_ref().filter(|(k, _)| *k == img_key) {
            Some((_, c)) => (c.clone(), 0.0, true),
            None => {
                let t_enc = Instant::now();
                let img = vision::decode_path(&img_path).with_context(|| format!("decode image {}", img_path.display()))?;
                let (orig_w, orig_h) = (img.width() as usize, img.height() as usize);
                let pre = projector.preprocess(&img).context("preprocess image")?;
                let (resized_w, resized_h) = (pre.width, pre.height);
                let (nx, ny) = projector.count_tokens(resized_w, resized_h).context("image token grid")?;
                ensure!(nx > 0 && ny > 0, "image {} resized to {resized_w}x{resized_h}: empty grid", img_path.display());
                ensure!(resized_w == nx * align && resized_h == ny * align, "image grid {nx}x{ny} does not tile {resized_w}x{resized_h} at align {align}");
                let feats = projector.encode(&pre).context("encode image")?;
                ensure!(feats.len() == nx * ny, "image encoder returned {} rows for a {nx}x{ny} grid", feats.len());
                let ms = t_enc.elapsed().as_secs_f64() * 1e3;
                let c = CachedImage { orig_w, orig_h, resized_w, resized_h, nx, ny, feats };
                last_image = Some((img_key, c.clone()));
                (c, ms, false)
            }
        };
        let CachedImage { orig_w, orig_h, resized_w, resized_h, nx, ny, feats } = enc;
        let n_img = nx * ny;

        let sys = row.system.as_deref().unwrap_or(&sys_default).trim();
        // llama.cpp joins the OpenAI content parts (image, text) without a separator: the rendered user turn has the
        // vision tokens directly followed by `Task: ...` (verified against llama-server: 37 tokens, no leading `\n`).
        let user_text = format!("{IMAGE_MARK}Task: {}\n\nActions already taken:\n(none -- this is the first step)\n\nNext action:", row.instruction);
        let msgs = vec![Msg::new("system", sys), Msg::new("user", &user_text)];
        let prompt_str = tpl.prompt(Some(&jinja), &msgs, &[], false, engine.preserve_thinking, true)?;
        ensure!(prompt_str.matches(IMAGE_MARK).count() == 1, "rendered prompt has {} image marks", prompt_str.matches(IMAGE_MARK).count());
        let image_input = ImageInput { grids: vec![(nx, ny)], embeddings: vec![feats], hashes: vec![] };
        let img_src = img_path.to_string_lossy().into_owned();
        let p = build_image_prompt(&tok, &image_input, std::slice::from_ref(&img_src), &prompt_str)?;

        ensure!(p.images.len() == 1, "prompt has {} image spans, expected 1", p.images.len());
        let span = p.images[0].clone();
        ensure!(span.n_tokens() == n_img && span.width == nx && span.height == ny, "expanded image span does not match the {nx}x{ny} grid");
        ensure!(span.start > 0 && p.ids[span.start - 1] == vision_start, "image span does not follow <|vision_start|>");
        ensure!(p.ids.get(span.start + n_img) == Some(&vision_end), "image span does not end at <|vision_end|>");
        ensure!(p.ids[span.start..span.start + n_img].iter().all(|&id| id == image_pad), "image span holds a token other than <|image_pad|>");
        let text_start = span.start + n_img + 1;
        let ids1 = &p.ids[text_start..];
        let im_end_local = ids1.iter().position(|&id| id == im_end_id).context("no <|im_end|> after the image span")?;
        ensure!(im_end_local >= 1, "user message has no token before <|im_end|>");
        let user_last = text_start + im_end_local - 1;

        let part1 = prompt_str.split(IMAGE_MARK).nth(1).context("rendered prompt has no image mark")?;
        let prefix = "Task: ";
        ensure!(part1.starts_with(prefix), "unexpected user template prefix {:?}", &part1[..part1.len().min(48)]);
        let instr_end = prefix.len() + row.instruction.len();
        ensure!(part1.len() >= instr_end, "instruction text not found in the rendered prompt");
        let ids_upto = tok.encode(&part1[..instr_end])?;
        ensure!(!ids_upto.is_empty(), "empty instruction tokenization");
        let k = ids_upto.len();
        let lcp = ids_upto.iter().zip(ids1).take_while(|(a, b)| a == b).count();
        let instr_local = if lcp >= k { k - 1 } else { lcp.min(k - 1) };
        let instr_last = text_start + instr_local;
        let tpl_last = p.ids.len() - 1;
        ensure!(instr_last < user_last && user_last < tpl_last, "text positions out of order: instr {instr_last}, user {user_last}, tpl {tpl_last}");
        ensure!(p.ids.len() <= engine.ctx, "prompt is {} tokens, more than --ctx {}", p.ids.len(), engine.ctx);

        // Run 1: probe off (baseline prefill + greedy reply).
        if let Runner::Gpu(gm) = &mut r { gm.reset()?; gm.probe_clear(); }
        let t_pre = Instant::now();
        let logits_off = match &mut r {
            Runner::Gpu(gm) => gm.prefill_image_with(&p, &image_input.embeddings, &[], 0, &mut |_| Ok(()))?.0,
            _ => unreachable!(),
        };
        let prefill_off_ms = t_pre.elapsed().as_secs_f64() * 1e3;
        let (mut toks_off, mut text_off) = (Vec::new(), String::new());
        let t_gen = Instant::now();
        if o.max_new > 0 {
            let mut smp = engine.sampler();
            let (out, _) = decode(&mut r, &tok, false, &mut smp, logits_off.clone(), o.max_new, None, &mut |_| Ok(false))?;
            text_off = tok.decode(&out)?;
            toks_off = out;
        }
        let gen_off_ms = t_gen.elapsed().as_secs_f64() * 1e3;

        // Run 2: probe on (same prompt, fresh sequence, no prefix reuse; the capture is read back before decoding).
        if let Runner::Gpu(gm) = &mut r {
            gm.reset()?;
            gm.short = 1;
            gm.probe_begin(ProbeSpec {
                layers: layer_ids.clone(),
                image_start: span.start,
                image_len: n_img,
                extra_positions: vec![instr_last, user_last, tpl_last],
            })?;
        }
        let t_pre = Instant::now();
        let logits_on = match &mut r {
            Runner::Gpu(gm) => gm.prefill_image_with(&p, &image_input.embeddings, &[], 0, &mut |_| Ok(()))?.0,
            _ => unreachable!(),
        };
        let prefill_on_ms = t_pre.elapsed().as_secs_f64() * 1e3;
        let (free_after_prefill, _) = match &r { Runner::Gpu(gm) => gm.gpu.mem_info()?, _ => unreachable!() };
        let probe = match &mut r { Runner::Gpu(gm) => gm.probe_finish()?, _ => None }.context("vision-probe: no probe output")?;
        let (mut toks_on, mut text_on) = (Vec::new(), String::new());
        let t_gen = Instant::now();
        if o.max_new > 0 {
            let mut smp = engine.sampler();
            let (out, _) = decode(&mut r, &tok, false, &mut smp, logits_on.clone(), o.max_new, None, &mut |_| Ok(false))?;
            text_on = tok.decode(&out)?;
            toks_on = out;
        }
        let gen_on_ms = t_gen.elapsed().as_secs_f64() * 1e3;

        let logits_max_abs_diff = logits_off.iter().zip(&logits_on).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        let identical = toks_off == toks_on;
        all_identical &= identical;

        let ne = probe.ne;
        ensure!(probe.layers == layer_ids && probe.extra_positions == [instr_last, user_last, tpl_last], "probe output layout mismatch");
        ensure!(probe.image.len() == layer_ids.len() && probe.extra.len() == layer_ids.len(), "probe output layer count mismatch");
        let v_name = format!("{}.v.f16", row.id);
        let q_name = format!("{}.q.f16", row.id);
        let ids_name = format!("{}.ids.json", row.id);
        let mut v_all = Vec::with_capacity(layer_ids.len() * n_img * ne);
        let mut q_all = Vec::with_capacity(layer_ids.len() * 3 * ne);
        let mut non_finite = 0usize;
        for li in 0..layer_ids.len() {
            ensure!(probe.image[li].len() == n_img * ne, "probe V layer {} has {} values, expected {n_img}*{ne}", layer_ids[li], probe.image[li].len());
            ensure!(probe.extra[li].len() == 3 * ne, "probe Q layer {} has {} values, expected 3*{ne}", layer_ids[li], probe.extra[li].len());
            non_finite += probe.image[li].iter().chain(probe.extra[li].iter()).filter(|v| !v.is_finite()).count();
            v_all.extend_from_slice(&probe.image[li]);
            q_all.extend_from_slice(&probe.extra[li]);
        }
        ensure!(non_finite == 0, "sample {}: {non_finite} non-finite hidden values", row.id);
        non_finite_total += non_finite;
        write_f16(&samples_dir.join(&v_name), &v_all, &mut scratch)?;
        write_f16(&samples_dir.join(&q_name), &q_all, &mut scratch)?;
        let ids_json = json!({
            "ids": p.ids,
            "mrope_next_position": p.next_position,
            "image_span": {"start": span.start, "width": nx, "height": ny},
        });
        std::fs::write(samples_dir.join(&ids_name), serde_json::to_string(&ids_json)?)?;

        let max_err = grid_roundtrip_max_px(orig_w, orig_h, resized_w, resized_h, nx, ny);
        ensure!(max_err.is_finite() && max_err <= 1.0, "sample {}: grid round-trip error {max_err} px exceeds 1 px", row.id);
        let sample = json!({
            "schema": "ai00.deskforge.probe.v1",
            "id": row.id,
            "image": img_path.display().to_string(),
            "instruction": row.instruction,
            "orig_size": [orig_w, orig_h],
            "resized_size": [resized_w, resized_h],
            "grid": {"nx": nx, "ny": ny, "n": n_img, "align": align, "patch_size": cfg.patch_size, "merge_size": cfg.n_merge,
                     "cell_px": [orig_w as f64 / nx as f64, orig_h as f64 / ny as f64]},
            "preprocess": {"kind": "smart_resize+resize_bilinear", "crop": false, "pad": false,
                           "scale_x": resized_w as f64 / orig_w.max(1) as f64, "scale_y": resized_h as f64 / orig_h.max(1) as f64,
                           "max_grid_roundtrip_px": max_err},
            "image_start": span.start,
            "image_len": n_img,
            "text_start": text_start,
            "positions": {"instr_last": instr_last, "user_last": user_last, "tpl_last": tpl_last, "im_end": text_start + im_end_local},
            "position_tokens": {
                "instr_last": tok.decode(&[p.ids[instr_last]])?,
                "user_last": tok.decode(&[p.ids[user_last]])?,
                "tpl_last": tok.decode(&[p.ids[tpl_last]])?,
            },
            "prompt_tokens": p.ids.len(),
            "prompt_fnv1a64": fnv1a64(&p.ids),
            "layer_numbers": layer_numbers,
            "hidden_size": ne,
            "dtype": "f16",
            "features": {
                "v": {"file": v_name, "shape": [layer_ids.len(), n_img, ne]},
                "q": {"file": q_name, "shape": [layer_ids.len(), 3, ne], "positions": ["instr_last", "user_last", "tpl_last"]},
                "ids": ids_name,
            },
            "non_finite": non_finite,
            "generation": {"max_new": o.max_new, "off_tokens": toks_off, "off_text": text_off, "on_tokens": toks_on, "on_text": text_on,
                           "identical": identical, "logits_max_abs_diff": logits_max_abs_diff},
            "timing_ms": {"encode": encode_ms, "encode_cached": encode_cached, "prefill_off": prefill_off_ms, "gen_off": gen_off_ms,
                          "prefill_on": prefill_on_ms, "gen_on": gen_on_ms, "total": t_row.elapsed().as_secs_f64() * 1e3},
            "vram_mb": {"total": total_vram / (1 << 20), "free_after_load": free_after_load / (1 << 20),
                        "free_after_prefill": free_after_prefill / (1 << 20),
                        "peak_used": total_vram.saturating_sub(free_after_prefill.min(free_after_load)) / (1 << 20)},
            "meta": meta_json.clone(),
        });
        let sample_path = samples_dir.join(format!("{}.json", row.id));
        std::fs::write(&sample_path, serde_json::to_string_pretty(&sample)?)?;
        total_encode_ms += encode_ms;
        total_prefill_off_ms += prefill_off_ms;
        total_prefill_on_ms += prefill_on_ms;
        total_gen_off_ms += gen_off_ms;
        total_gen_on_ms += gen_on_ms;
        say!("vision-probe [{}/{}] {}: {}x{} -> grid {nx}x{ny} ({n_img} tok), prompt {} tok, identical={} logits_diff={:.3e}",
            ri + 1, rows.len(), row.id, orig_w, orig_h, p.ids.len(), identical, logits_max_abs_diff);
        summary.push(json!({
            "id": row.id, "image": img_path.display().to_string(), "instruction": row.instruction,
            "grid": [nx, ny], "n_img": n_img, "prompt_tokens": p.ids.len(),
            "image_start": span.start, "positions": {"instr_last": instr_last, "user_last": user_last, "tpl_last": tpl_last},
            "identical": identical, "logits_max_abs_diff": logits_max_abs_diff,
            "off_text": text_off, "on_text": text_on,
            "timing_ms": {"encode": encode_ms, "encode_cached": encode_cached, "prefill_off": prefill_off_ms, "gen_off": gen_off_ms,
                          "prefill_on": prefill_on_ms, "gen_on": gen_on_ms},
            "peak_used_mb": total_vram.saturating_sub(free_after_prefill.min(free_after_load)) / (1 << 20),
            "max_grid_roundtrip_px": max_err,
        }));
    }

    let n = rows.len() as f64;
    let run_meta = json!({
        "schema": "ai00.deskforge.probe.run.v1",
        "engine_version": env!("CARGO_PKG_VERSION"),
        "model": {"path": o.model.display().to_string()},
        "mmproj": {"path": mmproj.display().to_string()},
        "system_prompt": {"path": sys_path.display().to_string()},
        "template": {"source": "gguf tokenizer.chat_template (Jinja)", "enable_thinking": false, "preserve_thinking": engine.preserve_thinking},
        "build": {
            "ctx": engine.ctx, "chunk": engine.chunk(), "kv": engine.kv, "gpu": engine.gpu,
            "backend": r.backend_name(), "image_min_tokens": std::env::var("STRATA_IMAGE_MIN_TOKENS").ok(),
            "image_max_tokens": std::env::var("STRATA_IMAGE_MAX_TOKENS").ok(),
            "short": 1, "layers_1based": layer_numbers, "dtype": "f16", "probe": "post residual add, before next norm",
            "prefix_reuse": false, "chat_prompt": "system_prompt + user[image, 'Task: ... Next action:'] + assistant think-closed header",
        },
        "counts": {"samples": rows.len(), "all_generation_identical": all_identical, "non_finite": non_finite_total},
        "timing_ms_mean": {"encode": total_encode_ms / n, "prefill_off": total_prefill_off_ms / n, "gen_off": total_gen_off_ms / n,
                           "prefill_on": total_prefill_on_ms / n, "gen_on": total_gen_on_ms / n},
        "elapsed_s": started.elapsed().as_secs_f64(),
        "meta": meta_json,
        "samples": summary,
    });
    std::fs::write(o.out.join("run_meta.json"), serde_json::to_string_pretty(&run_meta)?)?;
    say!("vision-probe: {} samples in {:.1} s, all_generation_identical={all_identical}, out {}", rows.len(), started.elapsed().as_secs_f64(), o.out.display());
    ensure!(all_identical, "vision-probe: probe changed the greedy reply on at least one sample");
    Ok(())
}
