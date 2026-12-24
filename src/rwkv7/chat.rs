//! Chat server for RWKV-7 (`serve::Own`): the GGUF's Jinja chat template (FLA World style),
//! streaming or JSON, prompt-state reuse when the request extends the previous sequence.

use super::Rwkv7Model;
use crate::chat::{Hold, Jinja, Json, Msg, Think};
use crate::gguf::Gguf;
use crate::ops::{Sampler, dry_breakers, seed as rng_seed};
use crate::tokenizer::Tokenizer;
use anyhow::Context;
use serde_json::json;
use std::io::Write;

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

/// The chat of `ai00-engine serve` for RWKV-7 GGUF files: one request at a time, JSON or SSE.
/// The prompt comes from the GGUF's `tokenizer.chat_template`; sampling follows the request's
/// OpenAI fields (greedy when temperature is 0, the default).
pub fn serve<'a>(
    g: &'a Gguf,
    tok: &'a Tokenizer,
    name: &'a str,
    base: Sampler,
    seed: Option<u64>,
) -> anyhow::Result<crate::serve::Own<'a>> {
    let mut m = Rwkv7Model::new(g)?;
    let max_ctx = m.max_ctx();
    let template = g
        .meta
        .get("tokenizer.chat_template")
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let jinja = match template {
        Some(src) => Some(Jinja::new("rwkv7", src, "<s>", "<s>", false).context("loading rwkv7 chat template")?),
        None => None,
    };
    Ok(Box::new(move |c: &mut std::net::TcpStream, q: &crate::serve::ChatRequest| {
        let think_on = q.think != Some(false);
        let mut text = match &jinja {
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
        smp.rng = rng_seed(q.seed.or(seed));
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
        let d = crate::serve::Done {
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
    }))
}
