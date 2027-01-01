//! MiniCPM-o 5.5 prompt assembly: the chat template renders `(<image>./</image>)` / `(<audio>./</audio>)`
//! placeholders, which become `<image>` + `<unk>` padding + `</image>` (plus `<slice>` blocks for an image's
//! slices) and `<|audio_start|>` + `<unk>` padding + `<|audio_end|>`. The `<unk>` rows are later replaced by
//! the media embeddings; M-RoPE positions come from [`crate::omni::mrope::canvas_positions`].

use crate::chat::{Msg, Template};
use crate::omni::mrope::{Structural, canvas_positions};
use crate::omni::vision::ImagePlan;
use crate::tokenizer::Tokenizer;
use anyhow::{Context, ensure};

/// Markers left in the rendered chat text where an attachment's placeholder goes.
pub const IMAGE_MARK: char = '\u{FFFC}';
pub const AUDIO_MARK: char = '\u{FFFB}';

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpanKind {
    Overview,
    Slice,
    Audio,
}

/// A run of placeholder tokens replaced by media embeddings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MediaSpan {
    /// Index of the first placeholder token in `ids`.
    pub start: usize,
    pub len: usize,
    pub kind: SpanKind,
    /// Index of this span's embedding chunk in the prompt's flat chunk list.
    pub chunk: usize,
    /// Vision token grid `(cols, rows)`; `(0, 0)` for audio.
    pub grid: (usize, usize),
}

#[derive(Clone, Debug)]
pub struct OmniPrompt {
    pub ids: Vec<u32>,
    /// `[t, h, w, 0]` per token.
    pub pos: Vec<[i32; 4]>,
    pub spans: Vec<MediaSpan>,
    /// Position of the first generated token.
    pub next_position: i32,
}

/// The special token ids framing media placeholders.
#[derive(Clone, Copy, Debug)]
pub struct Specials {
    pub im_start: u32,
    pub im_end: u32,
    pub slice_start: u32,
    pub slice_end: u32,
    pub unk: u32,
    pub image_id_start: u32,
    pub image_id_end: u32,
    pub audio_start: u32,
    pub audio_end: u32,
}

impl Specials {
    pub fn from_tokenizer(tok: &Tokenizer) -> anyhow::Result<Self> {
        let id = |t: &str| {
            tok.token_id(t)
                .with_context(|| format!("tokenizer has no {t}"))
        };
        Ok(Specials {
            im_start: id("<image>")?,
            im_end: id("</image>")?,
            slice_start: id("<slice>")?,
            slice_end: id("</slice>")?,
            unk: id("<unk>")?,
            image_id_start: id("<image_id>")?,
            image_id_end: id("</image_id>")?,
            audio_start: id("<|audio_start|>")?,
            audio_end: id("<|audio_end|>")?,
        })
    }

    pub fn structural(&self) -> Structural {
        Structural {
            im_start: self.im_start,
            im_end: self.im_end,
            slice_start: self.slice_start,
            slice_end: self.slice_end,
        }
    }
}

/// Build the rendered prompt text with markers for the attached media.
///
/// A user prompt with `(<image>./</image>)` / `<image>./</image>` / `(<audio>./</audio>)` /
/// `<audio>./</audio>` placeholders has them replaced in order; without any placeholder the attachments go
/// in front of the text, one per line (as the reference processor joins content parts with `\n`).
pub fn render_user_content(user: &str, n_images: usize, n_audios: usize) -> String {
    const IMAGE_PATTERNS: [&str; 2] = ["(<image>./</image>)", "<image>./</image>"];
    const AUDIO_PATTERNS: [&str; 2] = ["(<audio>./</audio>)", "<audio>./</audio>"];
    let has_image = IMAGE_PATTERNS.iter().any(|p| user.contains(p));
    let has_audio = AUDIO_PATTERNS.iter().any(|p| user.contains(p));
    if !has_image && !has_audio {
        let mut parts: Vec<String> = Vec::new();
        for _ in 0..n_images {
            parts.push(IMAGE_MARK.to_string());
        }
        for _ in 0..n_audios {
            parts.push(AUDIO_MARK.to_string());
        }
        if !user.is_empty() {
            parts.push(user.to_string());
        }
        return parts.join("\n");
    }
    let mut out = user.to_string();
    for p in IMAGE_PATTERNS {
        out = out.replace(p, &IMAGE_MARK.to_string());
    }
    for p in AUDIO_PATTERNS {
        out = out.replace(p, &AUDIO_MARK.to_string());
    }
    out
}

/// Emit the placeholder tokens of one image (`<image_id>i</image_id>` when `use_image_id`, `<image>`,
/// `overview` padding, `</image>`, then one `<slice>` block per slice with newlines between slice rows).
#[allow(clippy::too_many_arguments)]
pub fn emit_image(
    tok: &Tokenizer,
    sp: &Specials,
    ids: &mut Vec<u32>,
    spans: &mut Vec<MediaSpan>,
    plan: &ImagePlan,
    image_idx: usize,
    next_chunk: &mut usize,
    use_image_id: bool,
) -> anyhow::Result<()> {
    if use_image_id {
        ids.push(sp.image_id_start);
        ids.extend(tok.encode(&image_idx.to_string())?);
        ids.push(sp.image_id_end);
    }
    ids.push(sp.im_start);
    let start = ids.len();
    ids.extend(std::iter::repeat_n(sp.unk, plan.overview_tokens));
    spans.push(MediaSpan {
        start,
        len: plan.overview_tokens,
        kind: SpanKind::Overview,
        chunk: *next_chunk,
        grid: plan.tiles[0].grid,
    });
    ids.push(sp.im_end);
    if plan.is_sliced() {
        let (cols, rows) = plan.grid;
        let nl = tok.encode("\n")?;
        ensure!(
            nl.len() == 1,
            "minicpmo5: newline encodes to {} tokens, expected 1",
            nl.len()
        );
        for r in 0..rows {
            for c in 0..cols {
                let k = 1 + r * cols + c;
                let tile = &plan.tiles[k];
                ids.push(sp.slice_start);
                let start = ids.len();
                ids.extend(std::iter::repeat_n(sp.unk, tile.tokens));
                spans.push(MediaSpan {
                    start,
                    len: tile.tokens,
                    kind: SpanKind::Slice,
                    chunk: *next_chunk + k,
                    grid: tile.grid,
                });
                ids.push(sp.slice_end);
            }
            if r + 1 < rows {
                ids.extend_from_slice(&nl);
            }
        }
    }
    *next_chunk += plan.tiles.len();
    Ok(())
}

/// Assemble a full prompt for one user turn with `images` (in prompt order) and `audios` (token counts,
/// in prompt order).
#[allow(clippy::too_many_arguments)]
pub fn build_prompt(
    tok: &Tokenizer,
    sp: &Specials,
    template: Template,
    system: Option<&str>,
    user: &str,
    images: &[ImagePlan],
    audios: &[usize],
    thinking: bool,
    use_image_id: bool,
) -> anyhow::Result<OmniPrompt> {
    let content = render_user_content(user, images.len(), audios.len());
    let mut msgs: Vec<Msg> = Vec::new();
    if let Some(s) = system.filter(|s| !s.trim().is_empty()) {
        msgs.push(Msg::new("system", s));
    }
    msgs.push(Msg::new("user", &content));
    let rendered = template.prompt(None, &msgs, &[], thinking, false, true)?;

    let mut ids: Vec<u32> = Vec::new();
    let mut spans: Vec<MediaSpan> = Vec::new();
    let mut next_chunk = 0usize;
    let mut text = String::new();
    let (mut i_img, mut i_aud) = (0usize, 0usize);
    for ch in rendered.chars() {
        if ch == IMAGE_MARK {
            if !text.is_empty() {
                ids.extend(tok.encode(&text)?);
                text.clear();
            }
            let plan = images.get(i_img).with_context(|| {
                format!(
                    "prompt has more image placeholders than the {} attached image(s)",
                    images.len()
                )
            })?;
            emit_image(
                tok,
                sp,
                &mut ids,
                &mut spans,
                plan,
                i_img,
                &mut next_chunk,
                use_image_id,
            )?;
            i_img += 1;
        } else if ch == AUDIO_MARK {
            if !text.is_empty() {
                ids.extend(tok.encode(&text)?);
                text.clear();
            }
            let n = *audios.get(i_aud).with_context(|| {
                format!(
                    "prompt has more audio placeholders than the {} attached audio clip(s)",
                    audios.len()
                )
            })?;
            ids.push(sp.audio_start);
            let start = ids.len();
            ids.extend(std::iter::repeat_n(sp.unk, n));
            spans.push(MediaSpan {
                start,
                len: n,
                kind: SpanKind::Audio,
                chunk: next_chunk,
                grid: (0, 0),
            });
            next_chunk += 1;
            ids.push(sp.audio_end);
            i_aud += 1;
        } else {
            text.push(ch);
        }
    }
    if !text.is_empty() {
        ids.extend(tok.encode(&text)?);
    }
    ensure!(
        i_img == images.len(),
        "{} image placeholder(s) for {} attached image(s)",
        i_img,
        images.len()
    );
    ensure!(
        i_aud == audios.len(),
        "{} audio placeholder(s) for {} attached audio clip(s)",
        i_aud,
        audios.len()
    );
    let (pos, next_position) = canvas_positions(&ids, &spans, sp.structural());
    Ok(OmniPrompt {
        ids,
        pos,
        spans,
        next_position,
    })
}

/// Build the speech-output prompt: a system message that clones the reference voice (the reference audio's
/// embeddings sit between `<|audio_start|>` / `<|audio_end|>`), the user text, then the assistant header with
/// an empty think block and `<|tts_bos|>`.
pub fn build_speak_prompt(
    tok: &Tokenizer,
    sp: &Specials,
    user: &str,
    audio_tokens: usize,
) -> anyhow::Result<OmniPrompt> {
    let prefix = "<|im_start|>system\n模仿音频样本的音色并生成新的内容。\n";
    let mid = "\n你的任务是用这种声音模式来当一个助手。请认真、高质量地回复用户的问题。请用高自然度的方式和用户聊天。你是由面壁智能开发的人工智能助手：面壁小钢炮。<|im_end|>\n<|im_start|>user\n";
    let suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<|tts_bos|>";
    let mut ids: Vec<u32> = tok.encode(prefix)?;
    let mut spans: Vec<MediaSpan> = Vec::new();
    ids.push(sp.audio_start);
    let start = ids.len();
    ids.extend(std::iter::repeat_n(sp.unk, audio_tokens));
    spans.push(MediaSpan {
        start,
        len: audio_tokens,
        kind: SpanKind::Audio,
        chunk: 0,
        grid: (0, 0),
    });
    ids.push(sp.audio_end);
    ids.extend(tok.encode(mid)?);
    ids.extend(tok.encode(user.trim())?);
    ids.extend(tok.encode(suffix)?);
    let (pos, next_position) = canvas_positions(&ids, &spans, sp.structural());
    Ok(OmniPrompt {
        ids,
        pos,
        spans,
        next_position,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placeholders_are_used_when_present_and_prepended_otherwise() {
        assert_eq!(
            render_user_content("描述图片", 1, 0),
            format!("{IMAGE_MARK}\n描述图片")
        );
        assert_eq!(
            render_user_content("<image>./</image>看图", 1, 0),
            format!("{IMAGE_MARK}看图")
        );
        assert_eq!(
            render_user_content("(<image>./</image>)\n看图", 1, 0),
            format!("{IMAGE_MARK}\n看图")
        );
        assert_eq!(render_user_content("hi", 0, 0), "hi");
        assert_eq!(render_user_content("x", 0, 1), format!("{AUDIO_MARK}\nx"));
    }
}
