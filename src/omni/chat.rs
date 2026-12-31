//! MiniCPM-o 5.5 omni runtime: the `qwen35moe` text LLM (CPU or GPU, embedding input at explicit M-RoPE
//! positions), the `minicpmo5` vision tower and prompt assembly.
//!
//! One turn is: encode images into tiles (overview + slices) -> render the chat template with image
//! placeholders -> expand placeholders into `<image>`/`<slice>` padding -> feed the prompt as embeddings at
//! canvas M-RoPE positions -> sample the reply token by token.

use crate::audio::llm::TextLlm;
use crate::chat::Template;
use crate::config::ModelConfig;
use crate::gguf::Gguf;
use crate::omni::prompt::{self, OmniPrompt, Specials};
use crate::omni::vision::{self, ImagePlan};
use crate::ops::Sampler;
use crate::tokenizer::Tokenizer;
use crate::vision::VisionProjector;
use anyhow::{Context, ensure};
use std::path::Path;
use std::time::Instant;

/// One encoded image: its tiling plan and the per-tile embeddings (overview first, then slices).
pub struct EncodedImage {
    pub plan: ImagePlan,
    pub chunks: Vec<Vec<Vec<f32>>>,
}

#[derive(Clone, Debug, Default)]
pub struct GenResult {
    pub ids: Vec<u32>,
    pub text: String,
    pub prompt_tokens: usize,
    pub media_tokens: usize,
    pub next_position: i32,
    pub prefill_secs: f64,
    pub decode_secs: f64,
}

pub struct Omni {
    pub tok: Tokenizer,
    pub template: Template,
    pub specials: Specials,
    pub cfg: ModelConfig,
    pub projector: Option<VisionProjector>,
    llm: TextLlm,
    pub use_image_id: bool,
    stop_ids: Vec<u32>,
}

impl Omni {
    /// Open the main model (and optional `minicpmo5` vision projector). `chunk` is the GPU prefill chunk.
    pub fn open(model: &Path, mmproj: Option<&Path>, gpu: bool, ctx: usize, chunk: usize) -> anyhow::Result<Omni> {
        let g: &'static Gguf = Box::leak(Box::new(Gguf::open(model).with_context(|| format!("open model {}", model.display()))?));
        let arch = g.meta.get("general.architecture").and_then(|v| v.as_str()).unwrap_or_default().to_string();
        ensure!(matches!(arch.as_str(), "qwen35moe" | "qwen35"), "omni: unsupported architecture '{arch}' (MiniCPM-o 5.5 needs qwen35moe)");
        let tok = Tokenizer::from_gguf(g)?;
        let template = Template::detect(g.meta.get("tokenizer.chat_template").and_then(|v| v.as_str()));
        let specials = Specials::from_tokenizer(&tok)?;
        let llm = TextLlm::load(g, gpu, ctx, chunk)?;
        let cfg = llm.cfg.clone();
        let projector = mmproj.map(VisionProjector::open).transpose()?;
        if let Some(p) = &projector {
            crate::vision::validate_projection(p.cfg(), cfg.n_embd)?;
        }
        let mut stop_ids = tok.eos_ids();
        for t in ["<|im_end|>", "<|tts_eos|>"] {
            if let Some(id) = tok.token_id(t) && !stop_ids.contains(&id) { stop_ids.push(id); }
        }
        Ok(Omni { tok, template, specials, cfg, projector, llm, use_image_id: true, stop_ids })
    }

    pub fn gpu(&self) -> bool { self.llm.is_gpu() }

    pub fn n_embd(&self) -> usize { self.cfg.n_embd }

    /// Plan, preprocess and encode an image (file path, data: or http(s) URL) with the vision tower.
    pub fn encode_image(&self, src: &str, max_slice_nums: usize) -> anyhow::Result<EncodedImage> {
        let projector = self.projector.as_ref().context("this model has no vision projector (pass --mmproj)")?;
        let img = crate::vision::load_image(src)?;
        let (plan, chunks) = vision::encode_image(projector, &img, max_slice_nums)?;
        Ok(EncodedImage { plan, chunks })
    }

    /// Build the token prompt and one input embedding per token (media rows from `images` / `audio_chunks`
    /// in prompt order, text rows from the model's token table).
    pub fn prepare(
        &self,
        system: Option<&str>,
        user: &str,
        images: &[EncodedImage],
        audio_chunks: &[Vec<Vec<f32>>],
        thinking: bool,
    ) -> anyhow::Result<(OmniPrompt, Vec<Vec<f32>>)> {
        let plans: Vec<ImagePlan> = images.iter().map(|i| i.plan.clone()).collect();
        let audios: Vec<usize> = audio_chunks.iter().map(|c| c.len()).collect();
        let p = prompt::build_prompt(&self.tok, &self.specials, self.template, system, user, &plans, &audios, thinking, self.use_image_id)?;
        let mut chunks: Vec<&Vec<Vec<f32>>> = Vec::new();
        for im in images { for c in &im.chunks { chunks.push(c); } }
        for a in audio_chunks { chunks.push(a); }
        let mut embs: Vec<Vec<f32>> = Vec::with_capacity(p.ids.len());
        let mut spans = p.spans.iter().peekable();
        let mut i = 0usize;
        while i < p.ids.len() {
            if let Some(span) = spans.peek() && span.start == i {
                let chunk = chunks.get(span.chunk).with_context(|| format!("media span at {i} names missing chunk {}", span.chunk))?;
                ensure!(chunk.len() == span.len, "media chunk {} has {} rows, its placeholder needs {}", span.chunk, chunk.len(), span.len);
                for row in chunk.iter() {
                    ensure!(row.len() == self.cfg.n_embd, "media embedding has width {}, model expects {}", row.len(), self.cfg.n_embd);
                    embs.push(row.clone());
                }
                i += span.len;
                spans.next();
                continue;
            }
            embs.push(self.llm.embed_token(p.ids[i]));
            i += 1;
        }
        Ok((p, embs))
    }

    /// Run one turn: prefill `system`/`user` with `images` (and optional `audio_chunks`) and sample up to
    /// `max_new` tokens. `on_piece` receives each text delta as it is sampled.
    #[allow(clippy::too_many_arguments)]
    pub fn generate(
        &mut self,
        system: Option<&str>,
        user: &str,
        images: &[EncodedImage],
        audio_chunks: &[Vec<Vec<f32>>],
        thinking: bool,
        sampler: &mut Sampler,
        max_new: usize,
        on_piece: &mut dyn FnMut(&str) -> anyhow::Result<()>,
    ) -> anyhow::Result<GenResult> {
        let (p, embs) = self.prepare(system, user, images, audio_chunks, thinking)?;
        let media_tokens: usize = p.spans.iter().map(|s| s.len).sum();
        let t0 = Instant::now();
        let (mut logits, _hidden) = self.llm.prefill_embeds_pos(&embs, &p.ids, &p.pos)?;
        let prefill_secs = t0.elapsed().as_secs_f64();
        let mut res = GenResult {
            ids: Vec::new(),
            text: String::new(),
            prompt_tokens: p.ids.len(),
            media_tokens,
            next_position: p.next_position,
            prefill_secs,
            decode_secs: 0.0,
        };
        let mut printed = String::new();
        let t1 = Instant::now();
        for step in 0..max_new {
            let id = sampler.pick(&logits)? as u32;
            if self.stop_ids.contains(&id) { break; }
            res.ids.push(id);
            let full = self.tok.decode(&res.ids)?;
            // A token can end inside a UTF-8 character: hold back trailing replacement chars until the
            // next token completes them.
            let mut show = full.as_str();
            while show.ends_with('\u{FFFD}') { show = &show[..show.len() - '\u{FFFD}'.len_utf8()]; }
            if let Some(rest) = show.strip_prefix(printed.as_str()) && !rest.is_empty() {
                on_piece(rest)?;
                printed.push_str(rest);
            }
            if step + 1 >= max_new { break; }
            let pos = p.next_position + step as i32;
            let emb = self.llm.embed_token(id);
            let (l, _) = self.llm.step_embed_pos(&emb, id, [pos, pos, pos, 0])?;
            logits = l;
        }
        res.text = self.tok.decode(&res.ids)?;
        res.decode_secs = t1.elapsed().as_secs_f64();
        Ok(res)
    }

    /// Reset the KV cache / recurrent state before a fresh conversation.
    pub fn reset(&mut self) -> anyhow::Result<()> { self.llm.reset() }
}
