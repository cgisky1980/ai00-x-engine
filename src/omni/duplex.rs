//! MiniCPM-o 5.5 full-duplex (TDM) session: 1 s audio units, `<unit> ... <user_audio_slot> ... </user_audio_slot>
//! <ai_spoken_slot> listen/speak decision ... </ai_spoken_slot> </unit>` slot protocol, per-unit LLM text
//! generation, streaming Talker TTS (persistent KV cache across units of a turn) and cross-unit Token2Wav
//! streaming (token buffer with 28-token windows, silence-prefix turn starts).
//!
//! The audio encoder is driven in offline mode over the accumulated 16 kHz PCM: the encoder's 1 s chunked
//! causal attention makes each unit's 10 embeddings identical to a streaming KV-cache pass, at the cost of
//! re-encoding the clip prefix per unit (fine for offline/CLI sessions; real-time serving would add KV cache).

use crate::omni::{Omni, Talker, Token2Wav, TtsSampling};
use crate::tokenizer::Tokenizer;
use anyhow::{Context, Result, ensure};
use std::collections::HashSet;
use std::path::Path;

/// Codec silence token used for the turn-start prefix and short-turn padding.
pub const T2W_SILENCE_TOKEN: u16 = 4218;
const INPUT_SAMPLE_RATE: usize = 16_000;
const OUTPUT_SAMPLE_RATE: usize = 24_000;

/// Duplex control token ids resolved from the tokenizer.
struct Tokens {
    unit_start: u32,
    unit_end: u32,
    user_audio_slot_start: u32,
    user_audio_slot_end: u32,
    ai_spoken_slot_start: u32,
    ai_spoken_slot_end: u32,
    listen: u32,
    speak: u32,
    tts_bos: u32,
    chunk_eos: u32,
    chunk_tts_eos: u32,
    turn_eos: u32,
    tts_pad: u32,
    slot_boundaries: Vec<u32>,
    /// Control tokens excluded from the text repetition penalty (`StreamDecoder.DUPLEX_CONTROL_TOKENS`).
    control: Vec<u32>,
}

impl Tokens {
    fn from_tokenizer(tok: &Tokenizer) -> Result<Tokens> {
        let get = |name: &str| -> Result<u32> {
            tok.token_id(name)
                .with_context(|| format!("duplex: tokenizer is missing control token {name}"))
        };
        let mut slot_boundaries = Vec::new();
        for name in [
            "<user_video_slot>",
            "</user_video_slot>",
            "<user_audio_slot>",
            "</user_audio_slot>",
            "<ai_spoken_slot>",
            "</ai_spoken_slot>",
        ] {
            if let Some(id) = tok.token_id(name) {
                slot_boundaries.push(id);
            }
        }
        let mut control = Vec::new();
        for name in [
            "<|listen|>",
            "<|speak|>",
            "<|tts_bos|>",
            "<|tts_eos|>",
            "<|tts_pad|>",
            "<|chunk_eos|>",
            "<|chunk_tts_eos|>",
            "<|turn_eos|>",
            "<|interrupt|>",
            "<|draft|>",
            "<|spk_bos|>",
            "<unit>",
            "</unit>",
            "<user_video_slot>",
            "</user_video_slot>",
            "<user_audio_slot>",
            "</user_audio_slot>",
            "<ai_spoken_slot>",
            "</ai_spoken_slot>",
            "<input_event_slot>",
            "</input_event_slot>",
            "<tool_response_event>",
            "</tool_response_event>",
            "<tool_call_id>",
            "</tool_call_id>",
            "<|tool_started|>",
            "<|event_budget_reached|>",
            "<|tool_response_streaming|>",
            "<standalone_event>",
            "</standalone_event>",
            "<ai_non_spoken_slot>",
            "</ai_non_spoken_slot>",
            "<|no_action|>",
            "<|non_spoken_eos|>",
            "<|non_spoken_budget_reached|>",
            "<|non_spoken_hold|>",
            "<|non_spoken_abort|>",
        ] {
            if let Some(id) = tok.token_id(name) {
                control.push(id);
            }
        }
        Ok(Tokens {
            unit_start: get("<unit>")?,
            unit_end: get("</unit>")?,
            user_audio_slot_start: get("<user_audio_slot>")?,
            user_audio_slot_end: get("</user_audio_slot>")?,
            ai_spoken_slot_start: get("<ai_spoken_slot>")?,
            ai_spoken_slot_end: get("</ai_spoken_slot>")?,
            listen: get("<|listen|>")?,
            speak: get("<|speak|>")?,
            tts_bos: get("<|tts_bos|>")?,
            chunk_eos: get("<|chunk_eos|>")?,
            chunk_tts_eos: get("<|chunk_tts_eos|>")?,
            turn_eos: get("<|turn_eos|>")?,
            tts_pad: get("<|tts_pad|>")?,
            slot_boundaries,
            control,
        })
    }
}

/// Duplex sampling / protocol parameters (reference `MiniCPMODuplex._default_duplex_params`).
#[derive(Clone, Debug)]
pub struct DuplexConfig {
    pub system_prompt: String,
    pub max_new_speak_tokens_per_chunk: usize,
    pub text_temperature: f32,
    pub text_top_k: usize,
    pub text_top_p: f32,
    pub text_repetition_penalty: f32,
    pub text_repetition_window: usize,
    pub tts_temperature: f32,
    pub tts_top_p: f32,
    pub tts_top_k: usize,
    pub tts_repetition_penalty: f32,
    pub tts_max_new: usize,
    pub seed: u64,
    /// Unit length in samples (default 1 s at 16 kHz).
    pub unit_samples: usize,
}

impl Default for DuplexConfig {
    fn default() -> Self {
        DuplexConfig {
            system_prompt: "Streaming Omni Conversation.".into(),
            max_new_speak_tokens_per_chunk: 20,
            text_temperature: 0.7,
            text_top_k: 100,
            text_top_p: 0.8,
            text_repetition_penalty: 1.05,
            text_repetition_window: 512,
            tts_temperature: 0.8,
            tts_top_p: 0.7,
            tts_top_k: 20,
            tts_repetition_penalty: 1.05,
            tts_max_new: 26,
            seed: 42,
            unit_samples: 16_000,
        }
    }
}

/// Result of one 1 s duplex unit.
#[derive(Clone, Debug, Default)]
pub struct DuplexUnit {
    pub index: usize,
    pub is_listen: bool,
    /// Text decoded from the non-control tokens generated in this unit.
    pub text: String,
    pub end_of_turn: bool,
    pub n_audio_tokens: usize,
    /// 24 kHz PCM produced for this unit (empty when nothing was flushed).
    pub audio: Vec<f32>,
}

pub struct DuplexOmni {
    pub omni: Omni,
    tokens: Tokens,
    cfg: DuplexConfig,
    talker: Talker,
    t2w: Token2Wav,
    /// Next LLM sequence position in the session (all TDM tokens are 1-D sequential).
    pos: usize,
    /// Text tokens generated by the LLM in this session (for the repetition penalty).
    generated_text_tokens: Vec<u32>,
    /// All spoken text tokens of the session.
    pub res_ids: Vec<u32>,
    current_turn_ended: bool,
    turn_interrupted: bool,
    generate_count: usize,
    /// Incremental 1 s chunk-causal Whisper encoder state across units.
    audio_stream: Option<crate::omni::audio::WhisperEncoderStream>,
    /// Token2Wav streaming state across units of a turn.
    t2w_buffer: Vec<u16>,
    pending_first_flush: bool,
    turn_flushed: bool,
    turn_count: usize,
    rng: SplitMix,
}

/// Small splitmix64 RNG (uniform [0, 1)).
struct SplitMix(u64);

impl SplitMix {
    fn uniform(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let u = ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64;
        u as f32
    }
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = logits.iter().map(|&v| (v - mx).exp()).collect();
    let sum: f32 = probs.iter().sum();
    if sum > 0.0 {
        for p in probs.iter_mut() {
            *p /= sum;
        }
    }
    probs
}

fn sample_probs(probs: &[f32], rng: &mut SplitMix) -> usize {
    let sum: f32 = probs.iter().sum();
    let r = rng.uniform() * sum;
    let mut acc = 0f32;
    let mut last = 0usize;
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            acc += p;
            last = i;
            if r <= acc {
                return i;
            }
        }
    }
    last
}

/// Reference `top_k_top_p_filtering`: top-k threshold first, then descending nucleus keeping the first
/// token that crosses `top_p`.
fn top_k_top_p_filtering(logits: &mut [f32], top_k: usize, top_p: f32) {
    let n = logits.len();
    if top_k > 0 {
        let k = top_k.min(n);
        let mut sorted: Vec<f32> = logits.to_vec();
        sorted.sort_unstable_by(|a, b| b.total_cmp(a));
        let threshold = sorted[k - 1];
        for v in logits.iter_mut() {
            if *v < threshold {
                *v = f32::NEG_INFINITY;
            }
        }
    }
    if top_p > 0.0 {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        let probs = softmax(logits);
        let mut remove = vec![false; n];
        let mut cum = 0f32;
        for i in 0..n {
            cum += probs[order[i]];
            remove[i] = cum > top_p;
        }
        for i in (1..n).rev() {
            remove[i] = remove[i - 1];
        }
        remove[0] = false;
        for i in 0..n {
            if remove[i] {
                logits[order[i]] = f32::NEG_INFINITY;
            }
        }
    }
}

impl DuplexOmni {
    /// Open all modules and initialize the session.
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        model: &Path,
        mmproj: Option<&Path>,
        audio_mmproj: &Path,
        tts: &Path,
        tts_projector: Option<&Path>,
        token2wav_dir: &Path,
        gpu: bool,
        ctx: usize,
        chunk: usize,
        cfg: DuplexConfig,
    ) -> Result<DuplexOmni> {
        let omni = Omni::open(model, mmproj, Some(audio_mmproj), gpu, ctx, chunk)?;
        let dev = if gpu {
            omni.gpu_backend()
                .and_then(|b| crate::omni::gpu::GpuDev::open(b).ok())
                .map(std::rc::Rc::new)
        } else {
            None
        };
        let (talker, t2w) = match dev {
            Some(dev) => {
                let res = (|| -> Result<(Talker, Token2Wav)> {
                    let talker = Talker::open_gpu(tts, tts_projector, dev.clone())?;
                    let t2w = Token2Wav::open_gpu(token2wav_dir, dev)?;
                    Ok((talker, t2w))
                })();
                match res {
                    Ok(pair) => pair,
                    Err(e) => {
                        eprintln!("duplex: GPU speech modules unavailable ({e:#}); using CPU");
                        (
                            Talker::open(tts, tts_projector)?,
                            Token2Wav::open(token2wav_dir)?,
                        )
                    }
                }
            }
            None => (
                Talker::open(tts, tts_projector)?,
                Token2Wav::open(token2wav_dir)?,
            ),
        };
        Self::from_parts(omni, talker, t2w, cfg)
    }

    /// Assemble a session from already opened modules (lets a host share the loaded model between duplex
    /// and single-turn chat/TTS requests).
    pub fn from_parts(
        omni: Omni,
        talker: Talker,
        t2w: Token2Wav,
        cfg: DuplexConfig,
    ) -> Result<DuplexOmni> {
        let tokens = Tokens::from_tokenizer(&omni.tok)?;
        let mut d = DuplexOmni {
            omni,
            tokens,
            rng: SplitMix(cfg.seed.max(1)),
            cfg,
            talker,
            t2w,
            pos: 0,
            generated_text_tokens: Vec::new(),
            res_ids: Vec::new(),
            current_turn_ended: true,
            turn_interrupted: false,
            generate_count: 0,
            audio_stream: None,
            t2w_buffer: Vec::new(),
            pending_first_flush: false,
            turn_flushed: false,
            turn_count: 0,
        };
        d.prepare()?;
        Ok(d)
    }

    pub fn talker_mut(&mut self) -> &mut Talker {
        &mut self.talker
    }

    pub fn token2wav_mut(&mut self) -> &mut Token2Wav {
        &mut self.t2w
    }

    /// Externally interrupt the current spoken turn at a unit boundary (barge-in): the client stopped
    /// playing this turn's audio. Resets the talker/token2wav streaming state and marks the turn ended
    /// and interrupted so the next unit's `<|listen|>` decision is honored instead of forcing speech.
    pub fn break_turn(&mut self) -> Result<()> {
        self.current_turn_ended = true;
        self.turn_interrupted = true;
        self.talker.stream_new_turn();
        self.reset_t2w_turn()?;
        self.pending_first_flush = false;
        Ok(())
    }

    /// Reset the session: prefill the system prompt and reset all streaming state.
    pub fn prepare(&mut self) -> Result<()> {
        self.omni.reset()?;
        self.pos = 0;
        self.generated_text_tokens.clear();
        self.res_ids.clear();
        self.current_turn_ended = true;
        self.turn_interrupted = false;
        self.generate_count = 0;
        self.audio_stream = self
            .omni
            .audio_encoder
            .as_ref()
            .map(crate::omni::audio::WhisperEncoderStream::new);
        self.turn_count = 0;
        self.rng = SplitMix(self.cfg.seed.max(1));
        self.talker.stream_reset(self.cfg.seed);
        let system = format!("<|im_start|>system\n{}<|im_end|>", self.cfg.system_prompt);
        let ids = self.omni.tok.encode(&system)?;
        self.feed_batch(&ids, None)?;
        self.reset_t2w_turn()?;
        Ok(())
    }

    fn pos4(&self) -> [i32; 4] {
        let p = self.pos as i32;
        [p, p, p, 0]
    }

    /// Feed token ids (with optional embedding overrides, `None` entries use the token table) at the
    /// next sequential positions; returns the last row's `(logits, hidden)`.
    fn feed_batch(
        &mut self,
        ids: &[u32],
        overrides: Option<&[Option<Vec<f32>>]>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let embs: Vec<Vec<f32>> = ids
            .iter()
            .enumerate()
            .map(|(i, &id)| match overrides.and_then(|o| o[i].as_ref()) {
                Some(e) => e.clone(),
                None => self.omni.token_embedding(id),
            })
            .collect();
        let pos: Vec<[i32; 4]> = (0..ids.len())
            .map(|i| {
                let p = (self.pos + i) as i32;
                [p, p, p, 0]
            })
            .collect();
        let out = self.omni.feed_embeddings(&embs, ids, &pos)?;
        self.pos += ids.len();
        Ok(out)
    }

    fn feed_token(&mut self, id: u32) -> Result<(Vec<f32>, Vec<f32>)> {
        let emb = self.omni.token_embedding(id);
        let pos = self.pos4();
        let out = self.omni.feed_embedding(&emb, id, pos)?;
        self.pos += 1;
        Ok(out)
    }

    /// One LLM text/decision token of the duplex `StreamDecoder` (fixed/legacy path).
    fn decode_text_token(
        &mut self,
        logits: &[f32],
        extra_forbidden: &[u32],
        allow_presample: bool,
    ) -> u32 {
        let vocab = logits.len();
        let mut l = logits.to_vec();
        for &id in extra_forbidden {
            if (id as usize) < vocab {
                l[id as usize] = f32::NEG_INFINITY;
            }
        }
        if allow_presample {
            let probs = softmax(&l);
            let idx = sample_probs(&probs, &mut self.rng);
            if idx as u32 == self.tokens.chunk_eos {
                return self.tokens.chunk_eos;
            }
        }
        for id in [self.tokens.tts_pad, self.tokens.chunk_eos] {
            if (id as usize) < vocab {
                l[id as usize] = f32::NEG_INFINITY;
            }
        }
        let penalty = self.cfg.text_repetition_penalty;
        if penalty != 1.0 && !self.generated_text_tokens.is_empty() {
            let start = self
                .generated_text_tokens
                .len()
                .saturating_sub(self.cfg.text_repetition_window);
            let mut seen = HashSet::new();
            for &t in &self.generated_text_tokens[start..] {
                if seen.insert(t) {
                    let id = t as usize;
                    if id < vocab {
                        let v = l[id];
                        l[id] = if v > 0.0 { v / penalty } else { v * penalty };
                    }
                }
            }
        }
        let greedy = self.cfg.text_temperature <= 0.0;
        let l = if greedy {
            l
        } else {
            for v in l.iter_mut() {
                *v /= self.cfg.text_temperature;
            }
            top_k_top_p_filtering(&mut l, self.cfg.text_top_k, self.cfg.text_top_p);
            l
        };
        let idx = if greedy {
            l.iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                    if v > bv { (i, v) } else { (bi, bv) }
                })
                .0
        } else {
            let probs = softmax(&l);
            sample_probs(&probs, &mut self.rng)
        };
        let id = idx as u32;
        if !self.tokens.control.contains(&id) {
            self.generated_text_tokens.push(id);
        }
        id
    }

    fn decode_text(&self, ids: &[u32]) -> Result<String> {
        // All added special tokens live in [248044, vocab); normal text tokens are below that.
        let text_ids: Vec<u32> = ids.iter().copied().filter(|&t| t < 248_044).collect();
        self.omni.tok.decode(&text_ids)
    }

    fn reset_t2w_turn(&mut self) -> Result<()> {
        self.t2w.stream_reset()?;
        self.t2w_buffer = vec![T2W_SILENCE_TOKEN; 3];
        self.pending_first_flush = false;
        self.turn_flushed = false;
        self.turn_count += 1;
        Ok(())
    }

    /// Reference `flush_token2wav_tokens`: buffer audio tokens, flush 28-token windows (25-token hop),
    /// force-flush at the first unit of a turn (`first_flush_min=10`), pad short turns to 8 tokens and
    /// finalize on `is_last`.
    fn flush_token2wav(
        &mut self,
        new_tokens: &[u16],
        is_last: bool,
        force_flush: bool,
    ) -> Result<Option<Vec<f32>>> {
        self.t2w_buffer.extend_from_slice(new_tokens);
        let mut speech: Vec<f32> = Vec::new();
        if force_flush {
            while self.t2w_buffer.len() >= 10 {
                let n = self.t2w_buffer.len().min(28);
                let chunk: Vec<u16> = self.t2w_buffer[..n].to_vec();
                let wav = self.t2w.stream_chunk(&chunk, false)?;
                speech.extend_from_slice(&wav);
                let step = (n - 3).min(25);
                self.t2w_buffer.drain(..step);
                self.turn_flushed = true;
            }
        } else {
            while self.t2w_buffer.len() >= 28 {
                let chunk: Vec<u16> = self.t2w_buffer[..28].to_vec();
                let wav = self.t2w.stream_chunk(&chunk, false)?;
                speech.extend_from_slice(&wav);
                self.t2w_buffer.drain(..25);
                self.turn_flushed = true;
            }
        }
        if is_last {
            if !self.turn_flushed && self.t2w_buffer.len() < 8 {
                self.t2w_buffer.extend(std::iter::repeat_n(
                    T2W_SILENCE_TOKEN,
                    8 - self.t2w_buffer.len(),
                ));
            }
            let chunk = std::mem::take(&mut self.t2w_buffer);
            let wav = self.t2w.stream_chunk(&chunk, true)?;
            speech.extend_from_slice(&wav);
        } else if speech.is_empty() {
            return Ok(None);
        }
        if speech.is_empty() {
            return Ok(None);
        }
        if !is_last && speech.len() < OUTPUT_SAMPLE_RATE {
            let mut padded = vec![0f32; OUTPUT_SAMPLE_RATE - speech.len()];
            padded.extend_from_slice(&speech);
            speech = padded;
        }
        Ok(Some(speech))
    }

    /// Feed one 16 kHz audio unit (padded/truncated to `unit_samples`) and run one TDM step.
    pub fn process_unit(&mut self, pcm: &[f32]) -> Result<DuplexUnit> {
        self.process_unit_with_lookahead(pcm, &[])
    }

    /// As [`process_unit`](Self::process_unit), with up to 200 samples of the next unit's audio for the
    /// boundary mel frame of the incremental audio encoder.
    pub fn process_unit_with_lookahead(
        &mut self,
        pcm: &[f32],
        lookahead: &[f32],
    ) -> Result<DuplexUnit> {
        let unit_len = self.cfg.unit_samples;
        let mut unit = vec![0f32; unit_len];
        let n = pcm.len().min(unit_len);
        unit[..n].copy_from_slice(&pcm[..n]);

        // Streaming audio encoder: encode this 1 s unit against the cached K/V of earlier units in the
        // current ≤30 s window (10 new embeddings per unit).
        let audio_embs = {
            let encoder = self
                .omni
                .audio_encoder
                .as_ref()
                .context("duplex: audio encoder missing (pass --audio-mmproj)")?;
            let stream = self
                .audio_stream
                .as_mut()
                .context("duplex: audio stream not prepared (call prepare() first)")?;
            stream.push_unit(encoder, &unit, lookahead)?
        };
        ensure!(
            !audio_embs.is_empty(),
            "duplex: audio encoder produced no tokens for this unit"
        );

        // Unit prefill: <unit> <user_audio_slot> {audio embeds} </user_audio_slot> <ai_spoken_slot>
        let mut ids = vec![self.tokens.unit_start, self.tokens.user_audio_slot_start];
        let mut overrides: Vec<Option<Vec<f32>>> = vec![None, None];
        for e in &audio_embs {
            ids.push(0);
            overrides.push(Some(e.clone()));
        }
        ids.push(self.tokens.user_audio_slot_end);
        overrides.push(None);
        ids.push(self.tokens.ai_spoken_slot_start);
        overrides.push(None);
        let (mut logits, _hidden) = self.feed_batch(&ids, Some(&overrides))?;

        let unit_index = self.generate_count;
        self.generate_count += 1;
        let mut results: Vec<(u32, Vec<f32>)> = Vec::new();
        let mut unit_text_ids: Vec<u32> = Vec::new();
        let mut is_listen = false;
        let mut end_of_turn = false;
        let mut current_turn_ended = self.current_turn_ended;
        let mut turn_interrupted = self.turn_interrupted;
        let max_new = self.cfg.max_new_speak_tokens_per_chunk;
        let non_decision_forbidden = [self.tokens.listen, self.tokens.speak];
        for j in 0..max_new {
            if j == max_new - 1 {
                // ls_mode = "explicit": close a full chunk with <|chunk_eos|>.
                let _ = self.feed_token(self.tokens.chunk_eos)?;
                break;
            }
            let is_decision = j == 0;
            let extra: Vec<u32> = if is_decision {
                self.tokens.slot_boundaries.clone()
            } else {
                non_decision_forbidden.to_vec()
            };
            let allow_presample = !is_decision;
            let mut last_id = self.decode_text_token(&logits, &extra, allow_presample);
            if last_id == self.tokens.listen && !current_turn_ended && !turn_interrupted {
                last_id = self.tokens.tts_bos;
            }
            turn_interrupted = false;
            is_listen = last_id == self.tokens.listen;
            if last_id == self.tokens.listen
                || last_id == self.tokens.chunk_eos
                || last_id == self.tokens.chunk_tts_eos
            {
                let _ = self.feed_token(last_id)?;
                break;
            }
            current_turn_ended = false;
            if last_id != self.tokens.speak {
                self.res_ids.push(last_id);
                unit_text_ids.push(last_id);
            }
            let (l, hidden) = self.feed_token(last_id)?;
            logits = l;
            end_of_turn = last_id == self.tokens.turn_eos;
            if end_of_turn {
                current_turn_ended = true;
            }
            if j != 0 {
                results.push((last_id, hidden));
            }
        }
        self.current_turn_ended = current_turn_ended;
        self.turn_interrupted = false;
        let _ = self.feed_token(self.tokens.ai_spoken_slot_end)?;
        let _ = self.feed_token(self.tokens.unit_end)?;

        let mut out = DuplexUnit {
            index: unit_index,
            is_listen,
            text: String::new(),
            end_of_turn: false,
            n_audio_tokens: 0,
            audio: Vec::new(),
        };
        if is_listen {
            out.audio = vec![0f32; OUTPUT_SAMPLE_RATE];
            return Ok(out);
        }
        out.text = self.decode_text(&unit_text_ids)?;
        out.end_of_turn = end_of_turn;
        if self.talker.stream_pos() == 0 {
            self.pending_first_flush = true;
        }
        let t_ids: Vec<u32> = results.iter().map(|(t, _)| *t).collect();
        let hiddens: Vec<Vec<f32>> = results.into_iter().map(|(_, h)| h).collect();
        let cond = self
            .talker
            .build_condition_chunk(&t_ids, &hiddens, end_of_turn)?;
        let min_new = if end_of_turn || self.talker.stream_pos() == 0 {
            0
        } else {
            self.cfg.tts_max_new
        };
        let smp = TtsSampling {
            temperature: self.cfg.tts_temperature,
            top_p: self.cfg.tts_top_p,
            top_k: self.cfg.tts_top_k,
            repetition_penalty: self.cfg.tts_repetition_penalty,
            seed: self.cfg.seed,
        };
        let tts_tokens =
            self.talker
                .generate_stream_chunk(&cond, self.cfg.tts_max_new, min_new, &smp)?;
        out.n_audio_tokens = tts_tokens.len();
        let force_flush = self.pending_first_flush && !end_of_turn;
        let wav = self.flush_token2wav(&tts_tokens, end_of_turn, force_flush)?;
        if wav.is_some() || end_of_turn {
            self.pending_first_flush = false;
        }
        if let Some(w) = wav {
            out.audio = w;
        }
        if end_of_turn {
            self.reset_t2w_turn()?;
            self.talker.stream_new_turn();
        }
        Ok(out)
    }

    /// Split a 16 kHz mono clip into 1 s units and run them all (padding the final partial unit with zeros).
    pub fn process_audio(
        &mut self,
        pcm: &[f32],
        trailing_silence_units: usize,
    ) -> Result<Vec<DuplexUnit>> {
        let unit_len = self.cfg.unit_samples;
        let mut units = Vec::new();
        let mut offset = 0usize;
        while offset < pcm.len() {
            let end = (offset + unit_len).min(pcm.len());
            let la_end = (end + 200).min(pcm.len());
            let lookahead = &pcm[end..la_end];
            let u = self.process_unit_with_lookahead(&pcm[offset..end], lookahead)?;
            units.push(u);
            offset = end;
        }
        let zeros = vec![0f32; unit_len];
        for _ in 0..trailing_silence_units {
            units.push(self.process_unit_with_lookahead(&zeros, &zeros[..200])?);
        }
        Ok(units)
    }

    pub fn input_sample_rate(&self) -> usize {
        INPUT_SAMPLE_RATE
    }

    /// True while a spoken turn is open (speaking has started but `<|turn_eos|>` was not emitted yet).
    pub fn is_turn_open(&self) -> bool {
        !self.current_turn_ended
    }
}
