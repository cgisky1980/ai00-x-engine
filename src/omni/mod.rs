//! MiniCPM-o 5.5 omni-modal support: `qwen35moe` text trunk (CPU or GPU), `minicpmo5` vision tower with
//! llava-uhd tiling, Whisper audio input, prompt assembly with canvas M-RoPE positions, and (follow-up)
//! speech output and full-duplex sessions.

pub mod audio;
pub mod chat;
mod dense;
pub mod duplex;
pub mod gpu;
pub mod hift;
pub mod mrope;
pub mod prompt;
pub mod token2wav;
pub mod tts;
pub mod vision;

pub use chat::{EncodedImage, GenResult, Omni};
pub use duplex::{DuplexConfig, DuplexOmni, DuplexUnit};
pub use token2wav::{Token2Wav, wav_mono16_bytes, write_wav_mono16};
pub use tts::{Talker, TtsSampling};
