//! MiniCPM-o 5.5 omni-modal support: `qwen35moe` text trunk (CPU or GPU), `minicpmo5` vision tower with
//! llava-uhd tiling, prompt assembly with canvas M-RoPE positions, and (follow-up) audio input, speech
//! output and full-duplex sessions.

pub mod chat;
pub mod mrope;
pub mod prompt;
pub mod vision;

pub use chat::{EncodedImage, GenResult, Omni};
