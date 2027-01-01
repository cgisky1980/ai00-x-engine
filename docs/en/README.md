[简体中文](../zh/README.md) · [English](README.md) · [Documentation Index](../../README.md)

[Usage](USAGE.md) · [Models & Library](MODELS.md) · [HTTP API](API.md) · [KVMem](KVMEM.md) · [Thanks](THANKS.md)

# Ai00-X Engine

**Ai00-X Engine** (repository `ai00-x-engine`) is Ai00-X's self-developed, pure-Rust GGUF inference engine. It natively supports **RWKV-7**, the **Qwen family** and 20+ mainstream architectures (MoE expert models, hybrid linear-attention models, looped models, ...), with **vision**, **ASR / TTS speech** and **GUI detection / OCR**. Inference speed is its core strength; it ships a modern Web management / test console and an OpenAI-compatible HTTP server, and is reusable as a Rust library by the desktop client and other projects.

- Repository: <https://github.com/cgisky1980/ai00-x-engine>
- License: Apache-2.0 OR MIT (see [LICENSE-APACHE](../../LICENSE-APACHE), [LICENSE-MIT](../../LICENSE-MIT))
- Distribution: a single executable `ai00-engine` (`cargo build --release`), no C++ build step; the Web console and fonts are embedded
- Docs: [Usage](USAGE.md) · [Models & Library](MODELS.md) · [HTTP API](API.md) · [KVMem](KVMEM.md) · [GUI detection / OCR](../GUI-Vulkan.md)

---

## Highlights

### 1. Built for inference speed

The whole stack is optimized for single-stream latency and multi-slot throughput, covering everything from local inference to concurrent serving with one binary:

- **RWKV-7 batched decode on int8 Tensor Cores (IMMA)**: Q8_0 and Q4_K / Q5_K / Q6_K batched decode all use `mma.m8n8k16.s8` (sm_75+) tensor-core kernels. K-quant weights are read directly from their original GGUF bytes with bit-parallel unpacking/staging — **+46% to +98%** higher batched throughput than the old f16 path.
- **F16 weights run without conversion**: no full F16→F32 expansion; fused r/k/v and low-rank projections cut VRAM use and memory bandwidth.
- **Multi-slot concurrent decode**: `--parallel N` provides batched decode slots so multiple requests to one model run concurrently.
- **MoE expert scheduling**: expert caching, CPU/GPU hybrid expert placement, fixed expert budget, and multi-GPU split by VRAM (`calibrate` measures the best settings for the machine).
- **Multiple backends**: CUDA (runtime kernel compilation via NVRTC, cubins cached on first run — no CUDA toolchain needed), Vulkan, HIP, and CPU fallback.

**Reference measurements** (RTX 2080 Ti, same-machine comparisons; absolute throughput varies with hardware, model and load):

| Model | Quant | Single-stream decode | B=64 | B=128 | B=256 (aggregate) |
|---|---|---:|---:|---:|---:|
| RWKV-7 2.9B (G1M) | Q4_K_M | 148 tok/s | 1,949 tok/s | 2,235 tok/s | **3,122 tok/s** |
| RWKV-7 2.9B (G1M) | Q6_K | 135 tok/s | 2,027 tok/s | 2,593 tok/s | **2,849 tok/s** |
| RWKV-7 2.9B (G1M) | Q8_0 | 119 tok/s | 2,380 tok/s | 3,048 tok/s | **3,371 tok/s** |
| RWKV-7 0.1B (G1) | F16→Q8 | — | 17,678 tok/s | 25,193 tok/s | **33,436 tok/s** |
| RWKV-7 0.1B (G1) | Q8_0 | 787 tok/s | 18,862 tok/s | 26,493 tok/s | **34,199 tok/s** |

(`bench-rwkv --batch 1,8,32,64,128,256 --steps 12 --reps 2 --check 4`, aggregate tok/s; after K-IMMA optimization Q4_K_M / Q6_K reach 97% / 96% of Q8_0 at B=256 on the same machine. Single-stream chat is ~134 tok/s for 3B Q4_K_M and ~850 tok/s for the 0.1B router.)

### 2. Supported model families (20+ architectures)

The engine loads GGUF natively by `general.architecture`, on two paths: the **main engine path** (multi-slot decode, KV
quantization, MTP / DFlash / EAGLE3 / n-gram speculative decoding, `--mmproj` vision, `/v1/messages`, tool calling, KVMem) and
the **own path** (each module's own forward / server: one request at a time, mostly greedy decode). The full matrix
(architecture names, representative models, modality, reasoning effort and limits) is in
[Models & Library · 1.1 Architecture matrix](MODELS.md#11-architecture-matrix); by category:

- **RWKV-7**: G1d 0.1B / 0.4B, G1n 1.5B / 2.9B / 7.2B / 13.3B, G1M 3B; batched concurrent decode, `bench-rwkv`, `features` / `hidden`, Console "RWKV Lab".
- **Qwen family (main engine)**: Qwen3 / Qwen3-MoE / Qwen3-VL, Qwen3-Next, Qwen3.5 / Qwen3.6 / Qwen3.8-27B, Qwen4 35B-A3B, Qwen3.8-Flash-Next, Recursive Flint 1.1, SenseNova-Loop-9B, MiniCPM5 15B-A2.5B, Spark-X2.6 1.7B / 4B.
- **Own-path MoE and hybrid architectures**: Gemma 4, GLM-5.3-Flash, DeepSeek-V4.1-Flash-1214, Hy4-flash, Kolibri 1.1, GigaChat 4 37B-A4B, Inkling 2 Mini, Raon-1 mini, Mistral 5 Nano (NemoChonk 95B-A7B), Muse Glimmer 1.5 30B, Kaze-T1.

The built-in library [library/gguf.json](../../library/gguf.json) currently holds **26 entries** (RWKV-7 G1 series first →
embedding models → MoE models → other LLMs), each with recommended quant, all available quants, recommended VRAM / RAM and a
hardware note; one-click view / download in the Console.

### 3. Vision, speech and GUI detection / OCR

- **Vision**: the main engine and Gemma 4 / DeepSeek-V4.1 / Inkling 2 / Muse Glimmer / SenseNova-Loop etc. take a `--mmproj` projector (multi-image chat, screenshot understanding; Qwen3-VL also takes video via `--video`).
- **ASR**: `ai00-engine asr --model-dir <dir> [--gpu]`; `POST /v1/asr` takes 16 kHz mono f32le PCM and returns `{"text": ...}`; supports Qwen3-ASR-0.6B / 1.7B (Q8_0 / BF16) with their mmproj and **TinyASR** (auto-enabled when `<model-dir>` holds `.tzf` / `.tzf.gz` language packs; on-device multilingual INT4, CPU-only, optional tinylid language identification and tinypar paragraphing; `AI00_ASR_ENGINE=tinyasr|qwen` forces the backend).
- **TTS**: `ai00-engine tts --model-dir <dir> [--quant q4_k_m] [--gpu]` returns 24 kHz mono f32le PCM, streamed with `stream=true`; supports Qwen3-TTS 1.7B (952 official voices) and **mili-tts** (auto-enabled when `<model-dir>/mili/` holds a trunk GGUF; bilingual zh-en FiLM voices + standalone Chinese voices, CPU backend, `GET /v1/voices` voice list and `GET /` audition page).
- **Omni-modal (MiniCPM-o 5.5)**: `ai00-omni chat` handles text / image / audio understanding and `--speak` speech synthesis (Talker TTS + Token2Wav, 24 kHz WAV); `ai00-omni duplex` runs 1 s-unit TDM full-duplex sessions (listen/speak decisions, streamed speech).
- **Embeddings / multimodal**: `embed` serves EmbeddingGemma 2 + Gemma4V (OpenAI `/v1/embeddings` shape, supporting `{prompt_string, multimodal_data}`).
- **GUI detection / OCR**: `gui-parse` / `gui-pack` run UITag, ScreenParser and PP-OCRv5 Mobile on the engine's own CUDA / Vulkan kernels with no NCNN or Python; see [GUI-Vulkan.md](../GUI-Vulkan.md).

### 4. Long context: KVMem workspace virtualization

`serve --kvmem` keeps history beyond `--ctx` in a KV block store in host RAM (spilling to a `STRATKM` file on disk); each
step picks a compact view (sink + recent + selected blocks) via Mean-K, re-applies RoPE, writes it into the slot KV cache and
decodes — decode speed depends only on the view size. Currently main engine single slot, text only, with Qwen4 (`qwen4exp`)
and Spark (`spark2_5`) adapted; flags, limits and observability are in [KVMEM.md](KVMEM.md).

### 5. OpenAI / Anthropic-compatible server and Web Console

- **OpenAI-compatible API**: `POST /v1/chat/completions` (streaming/non-streaming), `GET /v1/models`, `POST /v1/messages` (Anthropic shape); supports `temperature / top_k / top_p / seed`, API keys, MCP tool calls, prefix caching (extended chats only prefill the new part), `--parallel` slots, and `--router` multi-model routing.
- **Web Console** (`/`): modern dark/light console with **Chinese / English i18n switching** — Overview (model/resources/recent throughput), Models (**Library**, **Voice Models**, **Downloaded**, load by path, recommended VRAM / RAM on every model), **ASR demo page** (upload or record audio → transcript), **TTS demo page** (official preset voices, style instruction, playback and WAV export), Playground (real `/v1/chat/completions` calls), RWKV Lab, **Docs page** (bundled zh/en README / USAGE / MODELS / API), and System & Connection.
- **Ai00-X official voice library (ASR / TTS)**: one-click install and management of our own speech models under Models → Voice Models ([`library/audio.json`](../../library/audio.json), hosted at the official repository `cgisky/ai00-x-gguf`): Qwen3-ASR 0.6B Q8_0 (~0.99 GB), TinyASR Multilingual (5 INT4 language packs + Silero VAD / tinylid / tinypar, ~192 MB, taken from upstream `TelegramMessenger/TinyASR`) and Qwen3-TTS 1.7B Q4_K_M (~1.76 GB with talker / predictor / assets, shared mtmd decoder, tokenizer and **952 curated preset voices** packed as `preset_speakers.zip`). The demo pages start/stop local voice services, transcribe/synthesize, play audio and export WAV.
- **GGUF library and downloads**:
  - Built-in [library/gguf.json](../../library/gguf.json) catalog (26 entries), grouped by `sections`: **RWKV-7 G1 series first** (0.1B / 0.4B as G1d, 1.5B / 2.9B / 7.2B / 13.3B as G1n, each in `Q4_K_M` / `Q8_0`, plus `Q6_K` for 7.2B / 13.3B) → **Embedding Models** (EmbeddingGemma 2) → **MoE Models** (Qwen4, DeepSeek-V4.1, GLM-5.3, Gemma 4, MiniCPM5, Mistral 5 Nano, Flint, Inkling 2, Raon-1, Kolibri 1.1, GigaChat 4, Hy4-flash) → **Other LLMs** (Qwen3.8-Flash-Next / Qwen3.8-27B, Muse Glimmer 1.5, SenseNova-Loop, Spark-X2.6); supports search, All / Official / MoE / provider filters, and recommended-quant ordering (`UD-Q4_K_M` / `UD-Q4_K_XL` / `Q4_K_M`).
  - Enter a Hugging Face `owner/name` or URL to list `.gguf` files and download with progress / size / speed, cancellation, and automatic whole-group download for sharded models; supports `HF_ENDPOINT` mirrors (e.g. `https://hf-mirror.com`).
  - **Downloaded management**: search, total size, load/unload, and one-click deletion of GGUF files inside the models folder (`POST /api/models/delete`; unload a running model first; empty repo subfolders are cleaned up automatically).
  - "Add to library" saves custom repos in `ai00-library.json` under the models folder (preserved across upgrades).
- The classic full chat workspace remains at `/chat`.

### 6. Reusable Rust library

The same repository produces the library crate `ai00_engine` (package `ai00-engine`), consumable by the desktop client or other Rust projects:

```toml
[dependencies]
ai00-engine = { path = "path/to/ai00-x-engine" }
# or
# ai00-engine = { git = "https://github.com/cgisky1980/ai00-x-engine" }
```

```rust
use ai00_engine::backend::check_devices;

fn main() {
    check_devices(None, &[0]).unwrap();
    // Public modules: gguf / tokenizer / model / rwkv7 / gpu_model / quant / sampling /
    // chat / serve / chats / vision / audio / embed / kvmem / gui, etc. See src/lib.rs.
}
```

> Not published on crates.io (`publish = false`). The desktop client locates the engine executable via the workspace relative path or the `AI00_ENGINE_EXE` environment variable.

---

## Quick Start

Requires Rust 2024 edition (`rust-version = "1.95"`); Windows needs Visual Studio C++ Build Tools.

```bash
cargo build --release
# Output: target/release/ai00-engine (ai00-engine.exe on Windows)
```

The CUDA backend uses the NVIDIA driver's NVRTC; without NVRTC, `--gpu` falls back to Vulkan. Kernels are compiled and cached on first run.

```bash
# No arguments: start the local server (127.0.0.1:8080) and open the Web Console
ai00-engine

# Serve an OpenAI-compatible API with a model and open the Console
ai00-engine serve --model path/to/model.gguf --gpu --open

# Custom models folder and multi-model router config
ai00-engine serve --models-dir D:\models --router models.toml --gpu

# Long context: KVMem workspace virtualization (main engine, single slot)
ai00-engine serve --model path/to/qwen4.gguf --gpu --kvmem

# Speech services (TinyASR auto-enables when the asr dir holds a .tzf(.gz) pack; mili-tts when <model-dir>/mili/ holds a model)
ai00-engine asr --model-dir D:\models\asr --gpu --addr 127.0.0.1:8091
ai00-engine tts --model-dir D:\models\tts --quant q4_k_m --gpu --addr 127.0.0.1:8092

# GUI detection / OCR (in-process CUDA / Vulkan)
ai00-engine gui-parse --model D:\models\ai00-gui-v3-f16.gguf --image shot.png --task all --backend auto

# RWKV-7 batched decode benchmark / feature extraction / hidden-state server
ai00-engine bench-rwkv --model path/to/rwkv7.gguf --batch 1,8,32,64,128,256 --steps 12 --reps 2 --check 4
ai00-engine features --model path/to/rwkv7.gguf --data prompts.jsonl --out features.jsonl
ai00-engine hidden --model path/to/rwkv7.gguf --addr 127.0.0.1:8094

# Others: chat / generate / info / bench / calibrate / perplexity / score / embed / gui-pack / vision-probe / stats ...
ai00-engine --help
```

### Common subcommands

| Command | Purpose |
|---|---|
| `serve` | OpenAI / Anthropic-compatible server + Web Console (default `127.0.0.1:8080`) |
| `chat` / `generate` | Terminal chat / single generation |
| `asr` | Speech recognition server (`POST /v1/asr`): Qwen3-ASR or TinyASR |
| `tts` | Speech synthesis server (`POST /v1/tts`): Qwen3-TTS or mili-tts |
| `embed` | EmbeddingGemma 2 + Gemma4V embedding / multimodal server |
| `bench-rwkv` | RWKV-7 batched decode throughput benchmark and consistency check |
| `features` / `hidden` | RWKV-7 mean-hidden feature extraction / HTTP feature server (JEV) |
| `gui-parse` / `gui-pack` | GUI detection + OCR inference / pack a GUI GGUF model |
| `vision-probe` | Offline hidden-state export (GUI-grounding head training) |
| `bench` / `calibrate` | General benchmarks / per-machine calibration |
| `info` / `check` / `perplexity` / `score` | Model info and quality tools |
| `stats` | Request and token totals that `serve` accumulated |
| `interface` | Interactive wizard that builds and runs commands |
| `rpc-worker` | Remote GPU layer worker (with `serve --rpc HOST:PORT`) |

See [USAGE.md](USAGE.md) for common commands and key flags, [MODELS.md](MODELS.md) for supported models and quantization, and [API.md](API.md) for the HTTP API; the complete per-flag reference is in [English USAGE](USAGE.md); `ai00-engine <command> --help` shows each command's flags.

### GGUF library and downloads

- The Console's Models page groups models by type into three tabs: **LLM Library**, **Voice Models** and **Downloaded** (ready to extend with image / video types later); the whole UI switches between Chinese and English (i18n).
- **LLM Library** ([`library/gguf.json`](../../library/gguf.json), 26 entries): grouped by `sections` (**RWKV-7 G1d / G1n Series / Embedding Models / MoE Models / Other LLMs**); every card shows **Official / MoE badges**, the recommended quant, all available quants, **recommended VRAM / RAM**, hardware note and tags.
- **Voice Models** ([`library/audio.json`](../../library/audio.json)): speech library, rendered in **Speech Recognition (ASR)** / **Text to Speech (TTS)** sections inside the tab; Qwen3-ASR, TinyASR (multilingual INT4 CPU packs from upstream `TelegramMessenger/TinyASR`), Qwen3-TTS and 952 curated voices (packed as a zip), with progress / cancel / reinstall / delete, and installed models are ready for the ASR / TTS demo pages.
- **Download**: enter a Hugging Face `owner/name` or URL to query and download; sharded models are downloaded as a group; set `HF_ENDPOINT=https://hf-mirror.com` for mirrors.
- **Downloaded**: shows the models folder, count and total size; supports search, load/unload, load by path, and deletion (`POST /api/models/delete`).
- **Maintain your own library**: the built-in catalog lives in `library/gguf.json` (`id / name / repo / provider / family / params / quant / quants / moe / tags / description`); repos added via "Add to library" are saved to `ai00-library.json` in the models folder.

### Main API endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/` | Ai00-X Engine Web Console |
| GET | `/chat` | Classic chat workspace |
| GET | `/health` | Health check |
| GET/POST | `/v1/chat/completions` | OpenAI-compatible chat completions (stream supported) |
| POST | `/v1/messages` | Anthropic-shaped messages API |
| GET | `/v1/models` | Model list |
| POST | `/v1/asr` | Speech recognition (f32le 16 kHz mono PCM → text) |
| POST | `/v1/tts` | Speech synthesis (JSON → f32le 24 kHz mono PCM, optional streaming) |
| GET | `/v1/voices` | mili-tts voice list (`tts` service) |
| POST | `/v1/embeddings` | OpenAI-shaped embedding / multimodal embeddings (`embed` service) |
| GET | `/api/engine` | Engine status, models folder, backends and endpoints |
| GET/POST | `/api/library` | Library list / add custom repo |
| POST | `/api/library/remove` | Remove custom repo |
| POST | `/api/hf/files` | List GGUF files in a Hugging Face repo |
| POST | `/api/download` / `/api/download/cancel` | Download / cancel; GET `/api/download` for progress |
| GET | `/api/models` | Local models and default options |
| POST | `/api/load` / `/api/unload` | Load or switch model / unload current model |
| POST | `/api/models/delete` | Delete a downloaded GGUF inside the models folder (unload first if running) |
| GET | `/api/audio/library` · `POST /api/audio/install` · `POST /api/audio/delete` | Official voice library, install/delete ASR / TTS models |
| GET/POST | `/api/audio/status` · `/api/audio/start` · `/api/audio/stop` · `/api/audio/voices` · `/api/audio/asr` · `/api/audio/tts` | Voice service state/control, preset voices, ASR/TTS demo proxies |
| GET | `/api/docs` | Bundled documentation (Markdown, zh/en) |
| GET | `/api/stats` | Runtime status, VRAM/RAM, recent throughput |

---

## Layout

```
src/
  lib.rs               Rust library entry (all public modules)
  main.rs              Standalone CLI (ai00-engine)
  model.rs             GGUF forward passes and KV/state management
  config.rs            Main-engine architecture table (Qwen / Flint / SenseNova-Loop / MiniCPM5 / Spark etc.)
  rwkv7/               RWKV-7 loading, CPU/GPU forward, batched decode, hidden/emotion features
  deepseek/ glm/ gemma4/ hy4/ kolibri/ gigachat4/ inkling2/ raon/ nemochonk/ muse_glimmer/ kazet/
                       Own-path model family implementations
  expert_cache.rs      MoE expert cache and CPU/GPU hybrid placement
  audio/               Audio modules (Qwen3-ASR / TinyASR / Qwen3-TTS / code2wav / mili-tts)
  vision/ embed.rs     Vision projector (CLIP/mmproj) and embeddings
  kvmem/               KVMem workspace virtualization (block store, Mean-K, STRATKM spill)
  gui.rs gui_plans/    GUI detection / OCR (UITag, ScreenParser, PP-OCRv5)
  cuda/ vulkan/ hip/   Backends (CUDA kernels embedded in kernels.cu, NVRTC at runtime)
  quant/               GGUF quantization types and dequantization
  serve.rs chat.rs     OpenAI-compatible server and chat templates
  hf.rs                Model downloads (HF_ENDPOINT mirror support)
  web/console.html     Embedded Web Console (single page, no framework, dark/light)
  web/index.html       Classic chat workspace (embedded)
  web/fonts/           Self-hosted Geist / Geist Mono fonts (SIL OFL 1.1)
library/gguf.json      Built-in GGUF model library catalog (26 entries with recommended VRAM / RAM and hardware notes)
library/audio.json     Built-in Ai00-X official voice library (ASR / TTS + preset voices)
docs/zh/               Chinese documentation (README / USAGE / MODELS / API / KVMEM / THANKS)
docs/en/               English documentation (README / USAGE / MODELS / API / KVMEM / THANKS)
docs/GUI-Vulkan.md     GUI detection / OCR (CUDA / Vulkan) notes
```

---

## Testing and quality

```bash
cargo build --release
cargo test --release
```

---

## License

Licensed under **Apache License 2.0** OR **MIT**, at your option:

- [LICENSE-APACHE](../../LICENSE-APACHE)
- [LICENSE-MIT](../../LICENSE-MIT)

---

## Acknowledgements

Thanks to [RustingStrata](https://github.com/RustingStudio/RustingStrata) and its author Vasyl Trefilov: some early implementation ideas and approaches were informed by that project. Ai00-X Engine continues to evolve independently around RWKV-7, multi-architecture models, MoE, speech, GUI detection and inference performance.
