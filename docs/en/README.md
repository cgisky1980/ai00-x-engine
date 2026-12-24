[简体中文](../zh/README.md) · [English](README.md) · [Documentation Index](../../README.md)

[Usage](USAGE.md) · [Models & Library](MODELS.md) · [HTTP API](API.md) · [Thanks](THANKS.md)

# Ai00-X Engine

**Ai00-X Engine** (repository `ai00-x-engine`) is Ai00-X's self-developed, pure-Rust GGUF inference engine. It natively supports **RWKV-7**, **MoE expert models**, and **ASR / TTS speech**, with **inference speed** as its core selling point. It ships a modern Web management/test console and an OpenAI-compatible HTTP server, and is also reusable as a Rust library for the desktop client and other projects.

- Repository: <https://github.com/cgisky1980/ai00-x-engine>
- License: Apache-2.0 OR MIT (see [LICENSE-APACHE](../../LICENSE-APACHE), [LICENSE-MIT](../../LICENSE-MIT))
- Distribution: a single executable `ai00-engine` (`cargo build --release`), no C++ build step; the Web console and fonts are embedded.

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

### 2. Native RWKV-7 support

- Loads **RWKV-7 GGUF** directly (F16 / Q8_0 / Q4_K / Q5_K / Q6_K / Q4_K_M / Q5_K_M, etc.) with CPU and CUDA/Vulkan GPU forward passes and batched concurrent decode.
- Hidden/emotion feature interfaces: `features` extracts features from JSONL in batch, and `hidden` starts a mean-hidden-state HTTP server (used by JEV intent routing / emotion heads).
- `bench-rwkv`: batched decode benchmark with consistency checks against single-stream logits; the Web Console's "RWKV Lab" includes an official RWKV-Gradio-4-style **parallel HTML grid** (one prompt → N live pages with aggregate throughput stats) and generates/copies the exact CLI commands.
- Calibration and isolation: `calibrate` finds the best settings for this machine; `--router` switches models per request based on the `model` field.

### 3. MoE expert models

Dedicated VRAM and scheduling optimizations for Mixture-of-Experts models (expert cache, CPU/GPU hybrid expert placement, fixed expert budget, multi-GPU expert cache split). Curated and prioritized MoE models in the built-in library:

- **Qwen4 35B-A3B** (`unsloth/Qwen4-35B-A3B-GGUF`, MoE flagship, 35B total / 3B active)
- **DeepSeek-V4.1-Flash-1214** (`unsloth/DeepSeek-V4.1-Flash-1214-GGUF`)
- **GLM-5.3-Flash** (`unsloth/GLM-5.3-Flash-GGUF`)
- **Gemma 4 26B-A4B IT** (`unsloth/gemma-4-26B-A4B-it-GGUF`)
- **MiniCPM5 15B-A2.5B** (`openbmb/MiniCPM5-15B-A2.5B-GGUF`)
- **Mistral 5 Nano (NemoChonk 95B-A7B)** (`unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`, 95.2B total / 6.7B active, 1M context, low / high / max reasoning effort)

It also supports newer models from Qwen3.8-Flash-Next onward (e.g. Qwen3.8-Flash-Next, Qwen3.8-27B) and the RWKV-7 family (full G1 lineup 0.1B–13.3B). The built-in library only lists repositories the engine primarily supports and that have been verified.

### 4. ASR / TTS speech support

- **ASR**: built-in Qwen3-ASR server (`ai00-engine asr --model-dir <dir> [--gpu]`); `POST /v1/asr` accepts 16 kHz mono f32le PCM and returns JSON `{"text": ...}`. Supports Qwen3-ASR-0.6B / 1.7B (Q8_0 / BF16) with their mmproj.
- **TTS**: built-in Qwen3-TTS server (`ai00-engine tts --model-dir <dir> [--quant q4_k_m] [--gpu]`); `POST /v1/tts` accepts a JSON request and returns 24 kHz mono f32le PCM, streamed chunk-by-chunk when `stream=true` for low-latency playback.
- **Multimodal / embeddings**: `embed` serves EmbeddingGemma 2 + Gemma4V embeddings (OpenAI `/v1/embeddings` shape, supporting `{prompt_string, multimodal_data}`); `serve` supports vision models and `--mmproj` projectors.

### 5. OpenAI / Anthropic-compatible server and Web Console

- **OpenAI-compatible API**: `POST /v1/chat/completions` (streaming/non-streaming), `GET /v1/models`, `POST /v1/messages` (Anthropic shape); supports `temperature / top_k / top_p / seed`, API keys, MCP tool calls, prefix caching (extended chats only prefill the new part), `--parallel` slots, and `--router` multi-model routing.
- **Web Console** (`/`): modern dark/light console with **Chinese / English i18n switching** — Overview (model/resources/recent throughput), Models (**Library**, **Voice Models**, **Downloaded**, load by path, recommended VRAM / RAM on every model), **ASR demo page** (upload or record audio → transcript), **TTS demo page** (official preset voices, style instruction, playback and WAV export), Playground (real `/v1/chat/completions` calls), RWKV Lab, **Docs page** (bundled zh/en README / USAGE / MODELS / API), and System & Connection.
- **Ai00-X official voice library (ASR / TTS)**: one-click install and management of our own speech models under Models → Voice Models ([`library/audio.json`](../../library/audio.json), hosted at the official repository `cgisky/ai00-x-gguf`): Qwen3-ASR 0.6B Q8_0 (~0.99 GB) and Qwen3-TTS 1.7B Q4_K_M (~1.76 GB with talker / predictor / assets, shared mtmd decoder, tokenizer and **952 curated preset voices** packed as `preset_speakers.zip`). The demo pages start/stop local voice services, transcribe/synthesize, play audio and export WAV.
- **GGUF library and downloads**:
  - Built-in [library/gguf.json](../../library/gguf.json) catalog, grouped by category: **RWKV-7 G1 series first** (0.1B / 0.4B as G1d, 1.5B / 2.9B / 7.2B / 13.3B as G1n, each in `Q4_K_M` / `Q8_0`, plus `Q6_K` for 7.2B / 13.3B) → **Embedding Models** (EmbeddingGemma 2) → **MoE models** → other LLMs; supports search, All / Official / MoE / provider filters, and recommended-quant ordering (`UD-Q4_K_M` / `UD-Q4_K_XL` / `Q4_K_M`).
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
    // chat / serve / chats / vision / audio / embed, etc. See src/lib.rs.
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

# Speech services
ai00-engine asr --model-dir D:\models\asr --gpu --addr 127.0.0.1:8091
ai00-engine tts --model-dir D:\models\tts --quant q4_k_m --gpu --addr 127.0.0.1:8092

# RWKV-7 batched decode benchmark / feature extraction / hidden-state server
ai00-engine bench-rwkv --model path/to/rwkv7.gguf --batch 1,8,32,64,128,256 --steps 12 --reps 2 --check 4
ai00-engine features --model path/to/rwkv7.gguf --data prompts.jsonl --out features.jsonl
ai00-engine hidden --model path/to/rwkv7.gguf --addr 127.0.0.1:8094

# Others: chat / info / bench / calibrate / perplexity / score / embed / tokenize ...
ai00-engine --help
```

### Common subcommands

| Command | Purpose |
|---|---|
| `serve` | OpenAI / Anthropic-compatible server + Web Console (default `127.0.0.1:8080`) |
| `chat` | Terminal chat |
| `asr` | Qwen3-ASR speech recognition server (`POST /v1/asr`) |
| `tts` | Qwen3-TTS speech synthesis server (`POST /v1/tts`) |
| `embed` | EmbeddingGemma 2 + Gemma4V embedding / multimodal server |
| `bench-rwkv` | RWKV-7 batched decode throughput benchmark and consistency check |
| `features` / `hidden` | RWKV-7 mean-hidden feature extraction / HTTP feature server (JEV) |
| `bench` / `calibrate` | General benchmarks / per-machine calibration |
| `info` / `check` / `perplexity` / `score` | Model info and quality tools |
| `interface` | Interactive wizard that builds and runs commands |

See [USAGE.md](USAGE.md) for full options, [MODELS.md](MODELS.md) for supported models and quantization, and [API.md](API.md) for the complete HTTP API; `ai00-engine <command> --help` shows each command's flags.

### GGUF library and downloads

- The Console's Models page groups models by type into three tabs: **LLM Library**, **Voice Models** and **Downloaded** (ready to extend with image / video types later); the whole UI switches between Chinese and English (i18n).
- **LLM Library** ([`library/gguf.json`](../../library/gguf.json)): grouped sections, **RWKV-7 G1 series first** (0.1B / 0.4B as G1d, 1.5B / 2.9B / 7.2B / 13.3B as G1n, each with `Q4_K_M` / `Q8_0` and `Q6_K` for 7.2B / 13.3B, 0.1B / 0.4B self-maintained in `cgisky/ai00-x-gguf` · `rwkv-g1-gguf/`, 1.5B–13.3B from the official `shoumenchougou/rwkv7-gxx-gguf` collection (G1n)), then **Embedding Models** (EmbeddingGemma 2), **MoE Models** (Qwen4, DeepSeek-V4.1-Flash, GLM-5.3-Flash, Gemma 4, MiniCPM5) and **Other LLMs** (Qwen3.8-Flash-Next); supports search, All / Official / MoE / provider filters, and recommended-quant ordering; every card shows **Official / MoE badges**, all available quants, **recommended VRAM / RAM** and a hardware note.
- **Voice Models** ([`library/audio.json`](../../library/audio.json)): official-maintained speech library, rendered in **Speech Recognition (ASR)** / **Text to Speech (TTS)** sections inside the tab; Ai00-X's official voice library (`cgisky/ai00-x-gguf`) manages Qwen3-ASR / Qwen3-TTS and 952 curated voices (packed as a zip), with progress / cancel / reinstall / delete, and installed models are ready for the ASR / TTS demo pages.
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
  rwkv7/               RWKV-7 loading, CPU/GPU forward, batched decode, hidden/emotion features
  deepseek/ glm/ gemma4/ ...   MoE and model-family implementations, expert cache
  audio/               Audio modules (Qwen3-ASR / Qwen3-TTS / code2wav)
  vision/ embed.rs     Vision projector and embeddings
  cuda/ vulkan/ hip/   Backends (CUDA kernels embedded in kernels.cu, NVRTC at runtime)
  quant/               GGUF quantization types and dequantization
  serve.rs chat.rs     OpenAI-compatible server and chat templates
  hf.rs                Model downloads (HF_ENDPOINT mirror support)
  web/console.html     Embedded Web Console (single page, no framework, dark/light)
  web/index.html       Classic chat workspace (embedded)
  web/fonts/           Self-hosted Geist / Geist Mono fonts (SIL OFL 1.1)
library/gguf.json      Built-in GGUF model library catalog (with recommended VRAM / RAM)
library/audio.json     Built-in Ai00-X official voice library (ASR / TTS + preset voices)
docs/zh/               Chinese documentation (README / USAGE / MODELS / API / THANKS)
docs/en/               English documentation (README / USAGE / MODELS / API / THANKS)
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

Thanks to [RustingStrata](https://github.com/RustingStudio/RustingStrata) and its author Vasyl Trefilov: some early implementation ideas and approaches were informed by that project. Ai00-X Engine continues to evolve independently around RWKV-7, MoE, ASR/TTS and inference performance.
