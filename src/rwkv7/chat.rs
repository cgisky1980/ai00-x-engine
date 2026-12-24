//! Chat and batched lab serving for RWKV-7 (`serve::Own`): the GGUF's Jinja chat template (FLA World style),
//! streaming or JSON, prompt-state reuse when the request extends the previous sequence, and one prompt decoded as
//! up to `slots` independent streams sharing each batched forward (the RWKV Lab HTML-grid demo).

use super::Rwkv7Model;
use crate::chat::{Hold, Jinja, Json, Msg, Think};
use crate::gguf::Gguf;
use crate::ops::{Sampler, dry_breakers, seed as rng_seed};
use crate::serve::{ChatRequest, Done};
use crate::tokenizer::Tokenizer;
use anyhow::Context;
use serde_json::json;
use std::io::Write;
use std::net::TcpStream;

/// Bot✿ style fallback when the GGUF carries no chat template.
fn fallback_render(msgs: &[Msg]) -> String {
    let mut s = String::new();
    for m in msgs {
        let label = match m.role.as_str() {
            "system" => "System",
            "assistant" => "Bot",
            _ => "User",
        };
        s.push_str(label);
        s.push('✿');
        s.push_str(m.content.trim_end());
        s.push('✿');
        s.push('\n');
    }
    s.push_str("Bot✿<think");
    s
}

/// The prompt ends with `<think`; the model first emits `>` to finish the tag, which is not reasoning text.
fn strip_lead_gt(mut s: String, pending: &mut bool) -> String {
    if *pending && !s.is_empty() {
        *pending = false;
        if let Some(rest) = s.strip_prefix('>') { s = rest.to_string(); }
    }
    s
}

/// RWKV-7 FLA templates control thinking through the prompt suffix: `<think` opens a reasoning block and
/// `<think></think>` answers directly. The template ends inside the block; close it when thinking is off.
fn apply_think_suffix(text: &mut String, think_on: bool) {
    if think_on {
        for tail in ["></think>", "></think"] {
            if text.ends_with(tail) {
                text.truncate(text.len() - tail.len());
                break;
            }
        }
        return;
    }
    if text.ends_with("<think></think>") {
        return;
    }
    if text.ends_with("<think></think") {
        text.push('>');
    } else if text.ends_with("<think>") {
        text.push_str("</think>");
    } else if text.ends_with("<think") {
        text.push_str("></think>");
    } else {
        text.push_str("<think></think>");
    }
}

/// Body of `POST /api/rwkv/parallel`: one raw prompt decoded as `batch_size` independent streams in batches.
#[derive(Debug, Clone)]
pub struct LabRequest {
    pub prompt: String,
    pub batch_size: usize,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub seed: Option<u64>,
}

impl LabRequest {
    pub fn parse(body: &[u8]) -> anyhow::Result<Self> {
        let v: serde_json::Value = serde_json::from_slice(body).context("body is not valid JSON")?;
        let prompt = v["prompt"].as_str().unwrap_or_default().trim().to_string();
        anyhow::ensure!(!prompt.is_empty(), "prompt is required");
        let num = |k: &str, d: f64, lo: f64, hi: f64| v[k].as_f64().unwrap_or(d).clamp(lo, hi);
        Ok(Self {
            prompt,
            batch_size: v["batch_size"].as_u64().unwrap_or(8).clamp(1, 64) as usize,
            max_tokens: v["max_tokens"].as_u64().unwrap_or(4096).clamp(1, 8192) as usize,
            temperature: num("temperature", 1.0, 0.0, 2.0) as f32,
            top_p: num("top_p", 0.5, 0.0, 1.0) as f32,
            presence_penalty: num("presence_penalty", 1.0, 0.0, 2.0) as f32,
            frequency_penalty: num("frequency_penalty", 0.1, 0.0, 2.0) as f32,
            seed: v["seed"].as_u64(),
        })
    }
}

/// What one batched lab run did, for the server log and the console's throughput stats.
pub struct LabSummary {
    pub batch: usize,
    pub prompt_tokens: usize,
    pub tokens: Vec<usize>,
    pub steps: usize,
    pub prefill_s: f64,
    pub elapsed_s: f64,
    pub aborted: bool,
    pub finish: Vec<&'static str>,
}

/// A loaded RWKV-7 model with a multi-slot GPU state: single-stream chat uses slot 0 and keeps its prompt cache,
/// while `/api/rwkv/parallel` prefills a prompt once into slot 0, copies the state to the other slots and decodes
/// every stream in one batched forward per token step.
pub struct RwkvChat<'a> {
    m: Rwkv7Model<'a>,
    jinja: Option<Jinja>,
    base: Sampler,
    seed: Option<u64>,
    max_ctx: usize,
}

impl<'a> RwkvChat<'a> {
    pub fn new(g: &'a Gguf, base: Sampler, seed: Option<u64>, slots: usize) -> anyhow::Result<Self> {
        let m = Rwkv7Model::new_shared(g, slots)?;
        let max_ctx = m.max_ctx();
        let template = g.meta.get("tokenizer.chat_template").and_then(|v| v.as_str()).map(str::to_string);
        let jinja = match template {
            Some(src) => Some(Jinja::new("rwkv7", src, "<s>", "<s>", false).context("loading rwkv7 chat template")?),
            None => None,
        };
        Ok(Self { m, jinja, base, seed, max_ctx })
    }

    pub fn max_ctx(&self) -> usize { self.max_ctx }
    pub fn slots(&self) -> usize { self.m.slots() }

    /// The chat of `ai00-engine serve` for RWKV-7 GGUF files: JSON or SSE. The prompt comes from the GGUF's
    /// `tokenizer.chat_template`; sampling follows the request's OpenAI fields (greedy when temperature is 0).
    pub fn chat(&mut self, c: &mut TcpStream, tok: &Tokenizer, name: &str, q: &ChatRequest) -> anyhow::Result<Done> {
        let Self { m, jinja, base, seed, max_ctx } = self;
        let max_ctx = *max_ctx;
        let think_on = q.think != Some(false);
        let mut text = match jinja {
            // RWKV-7 G1 uses the QA prompt style (`System: ...`, `User: ...`, `Assistant: ...`) rather than the
            // older World `Bot✿` style the template defaults to.
            Some(j) => j.render_with(&q.messages, &q.tools, think_on, q.preserve_thinking.unwrap_or(false), None, true,
                &[("rwkv_prompt_template", Json::Str("assistant".into()))])?,
            None => fallback_render(&q.messages),
        };
        apply_think_suffix(&mut text, think_on);
        let ids = tok.encode(&text).context("cannot encode prompt")?;
        anyhow::ensure!(!ids.is_empty(), "empty prompt");
        anyhow::ensure!(ids.len() < max_ctx, "{}", crate::serve::too_long(ids.len(), max_ctx));

        let mut smp = base.clone();
        smp.temp = q.temperature.unwrap_or(smp.temp);
        smp.think_temp = q.think_temperature.or(smp.think_temp);
        smp.answer_temp = q.answer_temperature.or(smp.answer_temp);
        smp.top_k = q.top_k.unwrap_or(smp.top_k);
        smp.top_p = q.top_p.unwrap_or(smp.top_p);
        smp.min_p = q.min_p.unwrap_or(smp.min_p);
        smp.presence = q.presence_penalty.unwrap_or(smp.presence);
        smp.frequency = q.frequency_penalty.unwrap_or(smp.frequency);
        smp.repeat = q.repeat_penalty.unwrap_or(smp.repeat);
        smp.last_n = q.penalty_last_n.unwrap_or(smp.last_n);
        smp.dry_mult = q.dry_multiplier.unwrap_or(smp.dry_mult);
        smp.dry_base = q.dry_base.unwrap_or(smp.dry_base);
        smp.dry_allowed = q.dry_allowed_length.unwrap_or(smp.dry_allowed);
        if smp.dry_mult > 0.0 {
            smp.dry_breakers = dry_breakers(tok, name);
        }
        smp.rng = rng_seed(q.seed.or(*seed));
        smp.limit = crate::grammar::Constraint::new(q, tok)?;

        let t = std::time::Instant::now();
        let keep = if !m.toks.is_empty() && m.toks.len() < ids.len() && ids.starts_with(&m.toks) {
            m.toks.len()
        } else {
            m.reset();
            0
        };
        if q.stream && !q.head_sent {
            let _ = write!(c, "{}", crate::serve::sse_head(c));
        }
        let mut logits = crate::serve::alive_prompt(c, q, name, ids.len(), || {
            crate::term::reused(keep);
            m.prefill(&ids[keep..])
        })?;
        let prefill_s = t.elapsed().as_secs_f64();
        let n = q.max_tokens.unwrap_or(usize::MAX).min(max_ctx - ids.len());
        let eos = tok.eos_ids();
        let chunk = |d: serde_json::Value, fin: Option<&str>| {
            json!({"object": "chat.completion.chunk", "model": name, "choices": [{"index": 0, "delta": d, "finish_reason": fin}]})
        };
        let mut hold = Hold::new(false, q.stop.clone());
        let mut think = Think::new(think_on);
        let mut strip_gt = think_on;
        let mut out: Vec<u32> = Vec::new();
        let mut shown = 0usize;
        let mut alive = std::time::Instant::now();
        let mut stopped = false;
        for i in 0..n {
            let next = smp.pick_mut(&mut logits)? as u32;
            if eos.contains(&next) {
                stopped = true;
                break;
            }
            out.push(next);
            crate::term::decoded(1);
            // Advance even on the last token so the cached state covers the whole reply.
            logits = m.step(next)?;
            let s = tok.decode(&out).unwrap_or_default();
            if !s.ends_with('\u{FFFD}') && s.len() > shown && s.is_char_boundary(shown) {
                let piece = &s[shown..];
                shown = s.len();
                let t = hold.push(piece);
                if q.stream {
                    if !t.is_empty() {
                        let (r, a) = think.feed(&t);
                        let r = strip_lead_gt(r, &mut strip_gt);
                        let mut ok = true;
                        if !r.is_empty() && write!(c, "data: {}\n\n", chunk(json!({"reasoning_content": r}), None)).is_err() { ok = false; }
                        if ok && !a.is_empty() && write!(c, "data: {}\n\n", chunk(json!({"content": a}), None)).is_err() { ok = false; }
                        if !ok { break; }
                    } else {
                        let _ = crate::serve::held(c, &mut alive);
                    }
                }
            }
            if hold.stopped {
                stopped = true;
                break;
            }
            if i + 1 >= n {
                break;
            }
        }
        let done = if stopped || hold.stopped { "stop" } else { "length" };
        let d = Done {
            prompt: ids.len(),
            cached: keep,
            completion: out.len(),
            prefill_s,
            finish: done,
            drafts: None,
        };
        let timings = d.timings(t);
        let usage = json!({"prompt_tokens": ids.len(), "completion_tokens": out.len(), "total_tokens": ids.len() + out.len(),
            "prompt_tokens_details": {"cached_tokens": keep}});
        let (mut reasoning, mut answer) = think.feed(if q.stream { hold.rest() } else { &hold.text });
        let (r, a) = think.finish();
        reasoning.push_str(&r);
        answer.push_str(&a);
        if q.stream {
            let reasoning = strip_lead_gt(reasoning, &mut strip_gt);
            if !reasoning.is_empty() { let _ = write!(c, "data: {}\n\n", chunk(json!({"reasoning_content": reasoning}), None)); }
            if !answer.is_empty() { let _ = write!(c, "data: {}\n\n", chunk(json!({"content": answer}), None)); }
            let mut last = chunk(json!({}), Some(done));
            last["usage"] = usage;
            last["timings"] = timings;
            let _ = write!(c, "data: {last}\n\ndata: [DONE]\n\n");
        } else {
            if think_on {
                if let Some(rest) = reasoning.strip_prefix('>') { reasoning = rest.to_string(); }
            }
            let message = if reasoning.is_empty() {
                json!({"role": "assistant", "content": answer})
            } else {
                json!({"role": "assistant", "content": answer, "reasoning_content": reasoning})
            };
            let b = json!({"object": "chat.completion", "model": name,
                "choices": [{"index": 0, "message": message, "finish_reason": done}],
                "usage": usage, "timings": timings});
            crate::serve::send(c, "200 OK", "application/json", &b.to_string());
        }
        Ok(d)
    }

    /// One prompt, `req.batch_size` independent streams, all decoded together as one batch: the prompt is prefilled
    /// once into slot 0, the state is copied to the other slots, then every step samples one token per unfinished
    /// slot and feeds them through a single `slot_step_logits`. Text deltas and throughput go out as SSE events
    /// (`start` / `delta` / `done`); a closed client stops the run.
    pub fn lab_stream(&mut self, c: &mut TcpStream, tok: &Tokenizer, name: &str, req: &LabRequest, ids: &[u32]) -> anyhow::Result<LabSummary> {
        let Self { m, seed, max_ctx, .. } = self;
        let batch = req.batch_size.min(m.slots()).max(1);
        let max_tokens = req.max_tokens.min(max_ctx.saturating_sub(ids.len())).max(1);
        let nv = m.cfg.n_vocab;
        m.reset();
        let res = (|| -> anyhow::Result<LabSummary> {
            let t_prefill = std::time::Instant::now();
            let logits0 = m.prefill(ids).context("prefill")?;
            anyhow::ensure!(logits0.len() == nv, "rwkv7: prefill logits have {} values, expected {nv}", logits0.len());
            if batch > 1 {
                m.copy_slot0(batch).context("copying the prompt state to the batch")?;
            }
            let prefill_s = t_prefill.elapsed().as_secs_f64();
            let seed0 = req.seed.or(*seed).unwrap_or_else(|| {
                std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64)
            });
            let mut samplers: Vec<Sampler> = (0..batch).map(|i| {
                let mut s = Sampler::greedy();
                s.temp = req.temperature;
                s.top_k = 500;
                s.top_p = req.top_p;
                s.presence = req.presence_penalty;
                s.frequency = req.frequency_penalty;
                // Penalties look at the recent window (like the standard sampler); over the whole reply the linear
                // frequency penalty accumulates on structural HTML tokens (spaces, `<`, quotes) and derails long pages.
                s.last_n = 64;
                s.rng = rng_seed(Some(seed0.wrapping_add(i as u64)));
                s
            }).collect();
            let eos = tok.eos_ids();
            let start = json!({"type": "start", "batch": batch, "prompt_tokens": ids.len(), "max_tokens": max_tokens,
                "prefill_ms": prefill_s * 1e3, "name": name});
            if write!(c, "data: {start}\n\n").is_err() {
                return Ok(LabSummary { batch, prompt_tokens: ids.len(), tokens: vec![0; batch], steps: 0, prefill_s, elapsed_s: 0.0, aborted: true, finish: vec!["abort"; batch] });
            }
            let mut tokens: Vec<Vec<u32>> = vec![Vec::new(); batch];
            let mut shown: Vec<usize> = vec![0; batch];
            let mut pending: Vec<String> = vec![String::new(); batch];
            let mut finish: Vec<&'static str> = vec!["length"; batch];
            let mut done: Vec<bool> = vec![false; batch];
            let mut logits_rows: Option<Vec<f32>> = None;
            let mut first = true;
            let mut total_tokens = 0usize;
            let mut steps = 0usize;
            let mut aborted = false;
            let t0 = std::time::Instant::now();
            let mut last_flush = t0;
            for _ in 0..max_tokens {
                if done.iter().all(|&d| d) { break; }
                let mut feed = vec![0u32; batch];
                let mut any_active = false;
                let mut rows = logits_rows.take();
                for s in 0..batch {
                    if done[s] { continue; }
                    let sampled = if first {
                        samplers[s].pick(&logits0)?
                    } else {
                        let all = rows.as_mut().context("rwkv7: batched logits missing")?;
                        samplers[s].pick_mut(&mut all[s * nv..(s + 1) * nv])?
                    } as u32;
                    if eos.contains(&sampled) {
                        done[s] = true;
                        finish[s] = "stop";
                        continue;
                    }
                    tokens[s].push(sampled);
                    let piece = tok.decode(&tokens[s][shown[s]..]).unwrap_or_default();
                    if !piece.is_empty() && !piece.ends_with('\u{FFFD}') {
                        shown[s] = tokens[s].len();
                        pending[s].push_str(&piece);
                    }
                    total_tokens += 1;
                    feed[s] = sampled;
                    any_active = true;
                    if tokens[s].len() >= max_tokens {
                        done[s] = true;
                        finish[s] = "length";
                    }
                }
                first = false;
                let now = std::time::Instant::now();
                let all_done = done.iter().all(|&d| d);
                let pending_any = pending.iter().any(|p| !p.is_empty());
                if pending_any && (now.duration_since(last_flush).as_millis() >= 80 || all_done) {
                    let elapsed = now.duration_since(t0).as_secs_f64();
                    let deltas: Vec<(usize, &str)> = pending.iter().enumerate()
                        .filter(|(_, p)| !p.is_empty()).map(|(i, p)| (i, p.as_str())).collect();
                    let counts: Vec<usize> = tokens.iter().map(Vec::len).collect();
                    let ev = json!({"type": "delta", "d": deltas, "counts": counts, "batch": batch,
                        "active": done.iter().filter(|&&d| !d).count(), "steps": steps, "tokens": total_tokens,
                        "tps": total_tokens as f64 / elapsed.max(1e-9), "elapsed": elapsed});
                    if write!(c, "data: {ev}\n\n").is_err() { aborted = true; break; }
                    for p in &mut pending { p.clear(); }
                    last_flush = now;
                }
                if all_done { break; }
                if !any_active { break; }
                if steps % 4 == 3 && crate::serve::gone(c) { aborted = true; break; }
                // One forward for all slots that are still unfinished (rows map to slot indices; trailing finished slots
                // are dropped, finished slots inside the range advance on a dummy token and their logits are ignored).
                let rows_n = done.iter().rposition(|&d| !d).map_or(0, |i| i + 1);
                if rows_n == 0 { break; }
                feed.truncate(rows_n);
                steps += 1;
                let all = m.slot_step_logits(&feed).context("batched decode step")?;
                anyhow::ensure!(all.len() == rows_n * nv, "rwkv7: batched logits have {} values, expected {}", all.len(), rows_n * nv);
                logits_rows = Some(all);
            }
            let elapsed_s = t0.elapsed().as_secs_f64();
            let counts: Vec<usize> = tokens.iter().map(Vec::len).collect();
            let tps = if elapsed_s > 0.0 { total_tokens as f64 / elapsed_s } else { 0.0 };
            if !aborted && pending.iter().any(|p| !p.is_empty()) {
                let deltas: Vec<(usize, &str)> = pending.iter().enumerate()
                    .filter(|(_, p)| !p.is_empty()).map(|(i, p)| (i, p.as_str())).collect();
                let ev = json!({"type": "delta", "d": deltas, "counts": counts, "batch": batch, "active": 0,
                    "steps": steps, "tokens": total_tokens, "tps": tps, "elapsed": elapsed_s});
                let _ = write!(c, "data: {ev}\n\n");
            }
            if !aborted {
                let done_ev = json!({"type": "done", "batch": batch, "prompt_tokens": ids.len(), "max_tokens": max_tokens,
                    "tokens": total_tokens, "per_slot": counts, "finish": finish, "steps": steps, "tps": tps,
                    "elapsed": elapsed_s, "prefill_ms": prefill_s * 1e3, "aborted": false});
                let _ = write!(c, "data: {done_ev}\n\ndata: [DONE]\n\n");
            }
            Ok(LabSummary { batch, prompt_tokens: ids.len(), tokens: counts, steps, prefill_s, elapsed_s, aborted, finish })
        })();
        // Leave a clean state: the next lab run resets anyway, and the next chat request must not think slot 0 (or
        // `toks`) still matches the prompt after the batched decode moved it on.
        m.reset();
        res
    }
}
