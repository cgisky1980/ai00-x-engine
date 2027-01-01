[简体中文](../zh/MODELS.md) · [English](MODELS.md) · [Documentation Index](../../README.md)

# Model Support & GGUF Library

This page is the single authoritative reference for the models the engine supports: section 1 lists every supported model
family by architecture (`general.architecture` value and limits), section 2 gives quantization guidance, section 3 is the
built-in model library (identical to `library/gguf.json`), and sections 4–6 cover Console model management, the models
folder and the speech / embedding / GUI models.

## 1. Supported model families

The engine loads standard GGUF models natively by `general.architecture`, on two load paths:

- **Main engine path** (`src/config.rs` architecture table, plus the dedicated `rwkv7` path): the shared forward and GPU
  serving stack — `--parallel` multi-slot decoding, KV quantization (`q8` / `q4` / `q2` / `turbo*`), MTP / DFlash / EAGLE3 /
  n-gram speculative decoding, `--mmproj` vision, `--router` multi-model routing, `/v1/messages`, tool calling and KVMem.
- **Own path** (`OWN_ARCHS`: each model module's own forward / server, plus `kazet` and `rwkv7`): **one request at a time**,
  `/v1/chat/completions` only (no `/v1/messages`), `/slots` and `/v1/vram` answer 501, `calibrate` measures only the prefill
  chunk. Among these only Inkling 2 and NemoChonk sample (`temperature / top_k / top_p / min_p / seed`); the others decode
  greedily (`logit_bias` and `grammar` still work).

### 1.1 Architecture matrix

| Category | `general.architecture` | Representative models | Modality | Reasoning effort | Notes |
|---|---|---|---|---|---|
| **RWKV-7** | `rwkv7` | G1d 0.1B / 0.4B, G1n 1.5B / 2.9B / 7.2B / 13.3B, G1M 3B | Text | — | CPU / CUDA / Vulkan; batched decode (Q8_0 / Q4_K / Q5_K / Q6_K on int8 Tensor Core IMMA), `bench-rwkv`, `features` / `hidden`, Console "RWKV Lab" |
| **Qwen family** (main engine) | `qwen3`, `qwen3moe`, `qwen3vl` | Qwen3 / Qwen3-MoE / Qwen3-VL | Text; `qwen3vl` also images / video (`--mmproj`) | none / high | Classic Qwen3 dense / MoE / VL; `qwen3vl` uses M-RoPE and the `qwen3vl_merger` projector |
| | `qwen3next` | Qwen3-Next | Text | none / high | Hybrid DeltaNet + full-attention layers |
| | `qwen35`, `qwen35moe` | Qwen3.5 / Qwen3.6 / Qwen3.8-27B family (dense / MoE) | Text; `--mmproj` vision supported | none / high | Hybrid DeltaNet + full attention, per-head output gate, M-RoPE |
| | `qwen4exp` | Qwen4 35B-A3B, Qwen3.8-Flash-Next | Text | `off` / `low` / `high` / `xhigh` | Hybrid DeltaNet + hyper-connections + PLE (n-gram table) + QSA sparse indexed attention; supports MTP and KVMem (dense approximation inside the view) |
| | `flint` | Recursive Flint 1.0 / 1.1 (40B-A2.5B) | Text | none / high | Qwen-style attention + sliding windows, per-head QK-norm, attention sinks, sigmoid routing; Flint tool template |
| | `sensenova_loop` | SenseNova-Loop-9B | Text + images (`--mmproj`) | none / high | Qwen3.5-style hybrid + looped middle layers with shared weights + two-stream mHC Sinkhorn routing; prefill runs token by token (slow) |
| | `minicpm5_moe` | MiniCPM5 15B-A2.5B | Text | none / high | Attention gate, sigmoid routing + normalized expert weights, DFlash draft |
| | `spark2_5` | Spark-X2.6 1.7B / 4B | Text | none / high | Fused QKV, per-head gates, mixed sliding-window / full attention (per-layer RoPE); GPU single slot, no speculative decoding; Spark tool template |
| **Gemma 4** | `gemma4` | Gemma 4 (26B-A4B IT etc., dense or MoE) | Text + images (`--mmproj`) | — (greedy) | Sliding-window + full attention, dense FFN beside routed experts (or dense-only), final logit softcap |
| **GLM** | `glm5-next` | GLM-5.3-Flash | Text | — (greedy) | KDA (Kimi Delta Attention) and DSA (MLA + k-pool index) mix + NextN MTP block |
| **DeepSeek** | `deepseek41` | DeepSeek-V4.1-Flash-1214 | Text + images (`--mmproj`) | — (greedy) | Sliding-window / CSA / HCA compressed attention, expert cache, CPU/GPU hybrid placement (`STRATA_DS_GPU` variables) |
| **Hy4** | `hy_v4_flash` | Tencent Hy4-flash (220B-A12B), Hy4.1-flash | Text | — (greedy) | iHC hyper-connections, gated MLA attention with sinks, LatentMoE + Engram; the model accepts images natively but image input is not wired up in this engine yet |
| **Kolibri** | `kolibri1` | Aleph Alpha Kolibri 1.1 (75B-A3.4B, GGUFs named Bienenelfe-1.1) | Text | none / low / medium / high | Sliding-window layers + sparse indexed layers (K/V rounded to NVFP4), dense lead + sigmoid MoE |
| **GigaChat 4** | `gigachat4` | GigaChat 4 37B-A4B | Text | — (greedy) | 3 Gated DeltaNet layers + 1 MLA layer (lightning indexer), gated RMSNorm, dense + sigmoid MoE, built-in MTP block (`--mtp` one-token draft) |
| **Inkling 2** | `inkling2_loop`, `inkling2` | Inkling 2 Mini (26.4B-A3.4B) | Text + images (`--mmproj`) | none / minimal / low / medium / high / xhigh | 24 layers with the middle 12 looped three times, 8 of 128 experts, 1M context; samples, DSpark draft (`--draft-model`) and `--spec-type`; multi-GPU `--device 0,1` is opt-in |
| **Raon** | `raon1` | KRAFTON Raon-1 mini (28.8B-A4.3B) | Text | per-GGUF levels (default none / high) | 18 RDA linear-attention layers + 7 gated NoPE MLA layers, 4-stream mHC, SiTU-GLU, per-layer reasoning-effort steering; DFlash draft |
| **NemoChonk** | `nemochonk` | Mistral 5 Nano (NemoChonk 95B-A7B Preview) | Text | low / high / max (default high) | Three residual streams, GDP linear attention + sparse attention with lightning indexer, 512-expert latent MoE + 1 shared, Tekken tokenizer; samples; separate MTP draft head (opt-in, see [NemoChonk notes](#nemochonk-notes)) |
| **Muse Glimmer** | `muse-glimmer` | Muse Glimmer 1.5 30B | Text + images (`--mmproj`) | none / low / medium / high / xhigh | Dense 30B, SWA `[L,L,L,G]`, gated attention, QK-norm, NORM RoPE, logit softcap; DFlash2 draft (`--draft-model`) |
| **Kaze** | `kazet` | Kaze-T1 | Text | none | Tiny CPU text model; 512-token window, 2048 max context; `bench --pp` defaults to `32,384` |

The main engine also carries two general capabilities:

- **Hadamard-rotated weights**: files with `prism.hadamard.*` metadata (PrismML Ternary Bonsai 2 dense models, agentionai
  Gyro TQ2_T / TQK6 / TQK7 etc.) fold the rotation at load time, with no separate conversion step.
- **KVMem (KV workspace virtualization)**: `serve --kvmem` keeps history beyond `--ctx` in a KV block store in host RAM
  (spilling to a `STRATKM` file on disk) and rebuilds a compact view per step via Mean-K selection. Currently requires the
  main engine on a single slot (`--parallel 1`), F16 / Q8 / Q4 / Q2 / Q5 KV and text-only input, with Qwen4 (`qwen4exp`) and
  Spark (`spark2_5`) adapted; limits, flags and observability are in [KVMEM.md](KVMEM.md).

<a id="nemochonk-notes"></a>

#### NemoChonk (Mistral 5 Nano) notes

- Architecture: three residual streams, GDP linear attention + sparse attention (lightning indexer), 512-expert latent MoE + 1
  shared expert, Tekken tokenizer; 1M context; reasoning effort `low` / `high` / `max` (default `high`); recommended sampling
  `temp=1.0, top_p=1.0, min_p=0.005`.
- The separate MTP draft head `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (~3.3 GiB, repository root; a BF16 copy lives
  under `mtp/`) is enabled when placed next to the model and the load option MTP >= 2 (or `--mtp-model <path>`, or
  `STRATA_NEMO_MTP=1`) is used; `mtp = 0` disables it. The shared preset's `mtp = 1` only discovers the head but keeps plain
  decoding. The MTP experts are MXFP4 and automatically take the CPU (host-only) path on CUDA.
- Measured (RTX 2080 Ti 22 GB, UD-IQ2_XXS, ctx 32768, temp 1.0): plain fast decoding ~21–32 tok/s (`STRATA_NEMO_FAST=1` is
  now the default; set it to 0 to disable); MTP (k=3) accepts ~43–51% of drafts but decodes at ~10–16 tok/s — with experts
  partly on the CPU the model is memory-bandwidth bound, so speculation does not pay off here; keep MTP off by default and try
  it only with spare compute or a fully GPU-resident setup.
- Quantization: `UD-Q4_K_XL` / `UD-Q8_K_XL` keep the original MXFP4 experts, and the CUDA backend has no MXFP4 kernels, so on
  CUDA pick `UD-IQ2_XXS` / `UD-Q2_K_XL` / `UD-IQ3_XXS` / `UD-Q3_K_XL` (or use Vulkan / HIP / `STRATA_DS_GPU=0`).
- 1M context: K/V and recurrent state are allocated by `--ctx`, so pick a size that fits VRAM (e.g. 16384–32768); image input
  is not supported yet.

### 1.2 Requirements

- Standard GGUF files with a usable tokenizer and supported architecture; split models (`-00001-of-0000N.gguf`) are recognized
  as a shard group.
- Vision models take a projector via `--mmproj` (projector types supported: `qwen3vl_merger`, `gemma4v` / `gemma4uv`, `glm4v`,
  `inkling2v`, `deepseek41v`, `muse-glimmer-1.5`); speculative decoding can use `--draft-model` (DFlash / DFlash2 / DSpark /
  EAGLE3) or MTP (`--mtp` / `--mtp-model`).
- Models can live in the models folder (two subfolder levels), be discovered from the Hugging Face / llama.cpp caches, or be
  loaded by `--model` / `POST /api/load {"path": ...}` from any path.
- An architecture outside the table above is refused with `unsupported architecture '<arch>'` (the `serve` model list also
  filters out GGUFs that cannot load).

### 1.3 Speech / embedding / GUI models (non-LLM entry points)

| Category | Command | Model | Notes |
|---|---|---|---|
| Speech recognition (ASR) | `asr` | **Qwen3-ASR 0.6B / 1.7B** (Q8_0 / BF16 + mmproj) | `POST /v1/asr`: 16 kHz mono f32le PCM → text; the text model must use `qwen3vl` or `qwen3`; CUDA / Vulkan (fused ASR) and CPU |
| Speech recognition (TinyASR) | `asr` | **TinyASR** (`.tzf` / `.tzf.gz` language packs + `silero_vad.onnx` under `<model-dir>`, optional `tinylid` / `tinypar`) | On-device INT4 Zipformer / Zapformer multilingual ASR, ~30–40 MiB per language pack, **always CPU**; same `POST /v1/asr` protocol, `language` takes a code / English name / BCP-47 tag and tinylid detects it when omitted; `AI00_ASR_ENGINE=tinyasr\|qwen` forces the backend |
| Text to speech (Qwen) | `tts` | **Qwen3-TTS 1.7B** (talker / predictor / assets + shared mtmd / tokenizer + 952 voices) | `POST /v1/tts`: JSON → 24 kHz mono f32le PCM, streamed with `stream=true`; `--gpu` enables GPU sampling and Code2Wav acceleration |
| Text to speech (mili) | `tts` | **mili-tts** (trunk GGUF + `*.film.gguf` voices + optional `yomi` under `<model-dir>/mili/`, plus standalone Chinese voice GGUFs) | Bilingual zh-en FiLM voices (suqing / linxi / luchuan) and standalone Chinese voices (`zh-l1-1`); 24 kHz, **always CPU**; `GET /v1/voices` voice list, `GET /` built-in audition page; `AI00_TTS_ENGINE=mili\|qwen` forces the backend |
| Embeddings / multimodal | `embed` | **EmbeddingGemma 2** (`gemma-embedding2`) + Gemma4V (mmproj) | `POST /v1/embeddings` (OpenAI shape; string or `{prompt_string, multimodal_data}`); text / image embeddings |
| GUI detection / OCR | `gui-parse` / `gui-pack` | **UITag + ScreenParser (YOLO) + PP-OCRv5 Mobile** (`ai00-gui-v3-f16.gguf`) | In-process CUDA / Vulkan inference, no NCNN / Python dependency; `--stream` keeps models resident with incremental region inference; see [GUI-Vulkan.md](../GUI-Vulkan.md) |

### 1.4 MiniCPM-o 5.5 omni-modal (`ai00-omni`)

| Component | File (`openbmb/MiniCPM-o-5_5-gguf`) | Notes |
|---|---|---|
| Text trunk | `MiniCPM-o-5_5-Q4_K_M.gguf` | `qwen35moe` (35B-A3B: 40 layers / 256 experts, 8 active / hidden 2048 / 256K ctx), loaded by the main engine `qwen35moe` path with M-RoPE |
| Vision | `vision/MiniCPM-o-5_5-vision-F16.gguf` | `minicpmo5` projector (SigLIP2 + Resampler) with llava-uhd tiling (`--mmproj`) |
| Audio input | `audio/MiniCPM-o-5_5-audio-F16.gguf` | Whisper encoder + 2048-d projector (`--audio-mmproj`), 10 tokens/s, 1 s chunked causal attention |
| Speech output | `tts/MiniCPM-o-5_5-tts-F16.gguf` + `tts/MiniCPM-o-5_5-projector-F16.gguf` + `token2wav-gguf/` | Talker (20-layer Llama-768, 6562-code codec) + Token2Wav (Conformer encoder + 5-step DiT flow matching + causal HiFT vocoder); default voice from `prompt_cache.gguf` (built from `default_ref_audio.wav`) |
| Full duplex | same | TDM 1 s units, `<unit>` / `<user_audio_slot>` / `<ai_spoken_slot>` slot protocol, `<|listen|>` / `<|speak|>` decisions, cross-unit streaming Talker + Token2Wav |

```bash
# Single-turn chat: text / image / audio understanding
ai00-omni chat --model MiniCPM-o-5_5-Q4_K_M.gguf \
  --mmproj vision/MiniCPM-o-5_5-vision-F16.gguf \
  --audio-mmproj audio/MiniCPM-o-5_5-audio-F16.gguf \
  --image photo.jpg --audio question.wav --prompt "Describe the image and repeat the audio." --gpu

# Speech output (TTS): --speak writes a 24 kHz mono WAV
ai00-omni chat --model MiniCPM-o-5_5-Q4_K_M.gguf --audio-mmproj audio/MiniCPM-o-5_5-audio-F16.gguf \
  --prompt "Introduce yourself in one sentence." --speak \
  --tts tts/MiniCPM-o-5_5-tts-F16.gguf --tts-projector tts/MiniCPM-o-5_5-projector-F16.gguf \
  --token2wav token2wav-gguf --ref-audio default_ref_audio.wav --out-wav reply.wav --gpu

# Full-duplex TDM session: input is sliced into 1 s units; prints listen/speak decisions, text and streamed WAV
ai00-omni duplex --model MiniCPM-o-5_5-Q4_K_M.gguf --audio-mmproj audio/MiniCPM-o-5_5-audio-F16.gguf \
  --tts tts/MiniCPM-o-5_5-tts-F16.gguf --tts-projector tts/MiniCPM-o-5_5-projector-F16.gguf \
  --token2wav token2wav-gguf --audio question.wav --out-wav stream.wav --gpu --trailing-silence 2
```

- Limits: speech output and full duplex are exposed through the standalone `ai00-omni` CLI (not the `serve` HTTP API yet); token2wav runs ~0.5x real-time on CPU; the duplex session is audio-only (no vision units, tool-calling / FC protocol or WebSocket server yet), and the offline CLI re-encodes the accumulated PCM per unit (real-time serving needs incremental encoder KV cache).
- Details and benchmarks: `参考/2027-01-01-ai00-engine-MiniCPM-o-5_5全模态支持-实施计划.md`.

## 2. Choosing a quantization

| Use case | Recommended | Notes |
|---|---|---|
| MoE (Qwen4 / DeepSeek-V4.1 / GLM-5.3 / Gemma 4 / MiniCPM5) | `UD-Q4_K_M` or `UD-Q4_K_XL` | Unsloth dynamic quants; multi-shard files download as a group |
| Mistral 5 Nano (NemoChonk 95B-A7B) | `UD-Q2_K_XL` / `UD-IQ2_XXS` (CUDA) | The 2/3-bit quants do not keep the original MXFP4 experts, so they run on CUDA; `UD-Q4_K_XL` / `UD-Q8_K_XL` keep MXFP4 experts and need Vulkan / HIP or the CPU path (`STRATA_DS_GPU=0`); lower `--ctx` (e.g. 32768) to fit VRAM |
| Recursive Flint 1.1 (40B-A2.5B) | `UD-Q4_K_XL` | ~23.4 GB, runs on 24 GB VRAM + 64 GB RAM; pick `UD-IQ2_XXS` (~11.1 GB) on smaller cards |
| Inkling 2 Mini (26.4B-A3.4B) | `UD-Q4_K_XL` | ~16.4 GB, 24 GB VRAM; low-VRAM option `UD-IQ2_XXS` (~7.9 GB); image input needs `mmproj-F16.gguf` |
| Raon-1 mini (28.8B-A4.3B) | `Q4_K_M` | ~18.3 GB, 24 GB VRAM; `IQ4_XS` ~15.1 GB; matching DFlash draft |
| Kolibri 1.1 (75B-A3.4B) | `Q4_K_M` (48 GB VRAM) / `IQ2_XXS` (~17.6 GB) | Official GGUFs are named `Bienenelfe-1.1-*.gguf`; use expert offload when VRAM is short |
| GigaChat 4 37B-A4B | `Q4_K_M` | ~21.7 GB, 24 GB VRAM; **the 37B weights are non-commercial** |
| Hy4-flash (220B-A12B) | `Q4_K_M` (160 GB-class VRAM) or `IQ2_AH` (~125.7 GiB) | Two shards download as a group; needs 256 GB RAM; server / multi-GPU class |
| Muse Glimmer 1.5 30B | `UD-Q4_K_XL` | ~14.6 GB; image input adds `mmproj` (Q4_K_M ~1.55 GB / Q8_0 ~1.9 GB); DFlash2 draft ~1.75 GB |
| SenseNova-Loop 9B | `Q4_K_M` | ~5.42 GB, fits an 8 GB card; image input adds `mmproj` (~0.86 GB) |
| Spark-X2.6 1.7B / 4B | `Q4_K_M` | ~1.65 GB / 3.30 GB, fits 2 GB / 4 GB VRAM and also runs on CPU; `Q8_0` ~1.70 GB / 4.07 GB |
| RWKV-7 G1 0.1B (router / JEV emotion head) | `Q8_0` | The library lists `Q4_K_M` / `Q8_0`; Q4_K_M dropped to 7/8 emotion top-1 in tests while Q8_0 scored 8/8, so pick Q8_0 for routing and emotion features |
| RWKV-7 G1d / G1n full lineup (0.1B–13.3B) | `Q4_K_M` (default pick) / `Q8_0` (accuracy) | 0.1B / 0.4B are G1d (self-maintained in `cgisky/ai00-x-gguf · rwkv-g1-gguf/`), 1.5B–13.3B are G1n (official GGUF repos `shoumenchougou/RWKV7-G1n-*`); every size ships `Q4_K_M` / `Q8_0`, 7.2B / 13.3B also in `Q6_K`; after K-IMMA, Q4_K_M reaches ~97% of Q8_0 at B=256 while using ~42% less weight memory |
| RWKV-7 G1n 2.9B | `Q4_K_M` (fastest single stream) / `Q8_0` (accuracy) | Mainstream balanced size for local chat, writing and roleplay |
| EmbeddingGemma 2 (embedding) | `UD-Q4_K_XL` | `ai00-engine embed` serves OpenAI-shaped `/v1/embeddings` (default 127.0.0.1:8093) for text / multimodal embeddings |
| Qwen3.8-Flash-Next (dense) | `UD-Q4_K_XL` | Balanced size and quality |

> `UD-` prefixed files are Unsloth Dynamic quants; `Q4_K_M` / `Q5_K_M` / `Q6_K` / `Q8_0` / `F16` etc. are llama.cpp-compatible K-quants.

## 3. Built-in GGUF library (LLM Library)

The catalog lives in [library/gguf.json](../../library/gguf.json) in this repository (embedded at compile time as
`serve::LIBRARY`). It lists only verified repositories primarily supported by this engine and drops everything older than
Qwen3.8-Flash-Next. Current entries (**26**), grouped by `sections`: **RWKV-7 G1d / G1n Series** (6) → **Embedding Models** (1)
→ **MoE Models** (13) → **Other LLMs** (6):

| # | Section | Model | Repository | Recommended quant | Available quants | Recommended VRAM / RAM | Tags |
|---:|---|---|---|---:|---|---|---|
| 1 | RWKV-7 G1d / G1n Series | **RWKV-7 G1d 0.1B** | `cgisky/ai00-x-gguf` (`rwkv-g1-gguf/`) | `Q4_K_M` | `Q4_K_M` / `Q8_0` | 1 GB / 2 GB | Official, RWKV-7, G1, G1d, Ultra Light, Router / Emotion |
| 2 | RWKV-7 G1d / G1n Series | **RWKV-7 G1d 0.4B** | `cgisky/ai00-x-gguf` (`rwkv-g1-gguf/`) | `Q4_K_M` | `Q4_K_M` / `Q8_0` | 2 GB / 4 GB | Official, RWKV-7, G1, G1d, Lightweight, Edge |
| 3 | RWKV-7 G1d / G1n Series | **RWKV-7 G1n 1.5B** | `shoumenchougou/RWKV7-G1n-1.5B-GGUF` | `Q4_K_M` | `Q4_K_M` / `Q8_0` | 4 GB / 8 GB | Official, RWKV-7, G1, G1n, Lightweight, General |
| 4 | RWKV-7 G1d / G1n Series | **RWKV-7 G1n 2.9B** | `shoumenchougou/RWKV7-G1n-2.9B-GGUF` | `Q4_K_M` | `Q4_K_M` / `Q8_0` | 4 GB / 8 GB | Official, RWKV-7, G1, G1n, Balanced, General |
| 5 | RWKV-7 G1d / G1n Series | **RWKV-7 G1n 7.2B** | `shoumenchougou/RWKV7-G1n-7.2B-GGUF` | `Q4_K_M` | `Q4_K_M` / `Q6_K` / `Q8_0` | 8 GB / 16 GB | Official, RWKV-7, G1, G1n, High Quality, Long Context |
| 6 | RWKV-7 G1d / G1n Series | **RWKV-7 G1n 13.3B** | `shoumenchougou/RWKV7-G1n-13.3B-GGUF` | `Q4_K_M` | `Q4_K_M` / `Q6_K` / `Q8_0` | 16 GB / 32 GB | Official, RWKV-7, G1, G1n, Flagship, Workstation / Server |
| 7 | Embedding Models | **EmbeddingGemma 2** | `unsloth/embeddinggemma-2-GGUF` | `UD-Q4_K_XL` | `UD-Q4_K_XL` / `Q8_0` | 1 GB / 2 GB | Embedding, Retrieval, Multimodal, EmbeddingGemma |
| 8 | MoE Models | **Qwen4 35B-A3B** | `unsloth/Qwen4-35B-A3B-GGUF` | `UD-Q4_K_M` | `UD-Q4_K_M` | 24 GB / 64 GB | MoE, Top Pick, Flagship, High Throughput |
| 9 | MoE Models | **DeepSeek-V4.1-Flash-1214** | `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` | `UD-Q4_K_XL` | `UD-Q4_K_XL` | 80 GB / 512 GB | MoE, Long Context, Agent, Server-Class |
| 10 | MoE Models | **GLM-5.3-Flash** | `unsloth/GLM-5.3-Flash-GGUF` | `UD-Q4_K_XL` | `UD-Q4_K_XL` | 48 GB / 256 GB | MoE, Chinese, Agent |
| 11 | MoE Models | **Gemma 4 26B-A4B IT** | `unsloth/gemma-4-26B-A4B-it-GGUF` | `UD-Q4_K_M` | `UD-Q4_K_M` | 24 GB / 32 GB | MoE, Gemma 4, General |
| 12 | MoE Models | **MiniCPM5 15B-A2.5B** | `openbmb/MiniCPM5-15B-A2.5B-GGUF` | `Q4_K_M` | `Q4_K_M` | 12 GB / 16 GB | MoE, Official, Lightweight High Throughput |
| 13 | MoE Models | **MiniCPM-o 5.5 (Omni 35B-A3B)** | `openbmb/MiniCPM-o-5_5-gguf` | `Q4_K_M` | `Q4_K_M` | 24 GB / 32 GB | MoE, Official, Omni-modal, Vision, Speech, Full-duplex, 35B-A3B |
| 14 | MoE Models | **Mistral 5 Nano (NemoChonk 95B-A7B)** | `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` | `UD-Q2_K_XL` | `UD-IQ2_XXS` / `UD-Q2_K_XL` / `UD-IQ3_XXS` / `UD-Q3_K_XL` / `UD-Q4_K_XL` / `UD-Q8_K_XL` | 24 GB / 64 GB | MoE, Mistral 5, NemoChonk, 1M Context, Reasoning Effort, MTP Spec |
| 15 | MoE Models | **Recursive Flint 1.1 (40B-A2.5B)** | `unsloth/flint-v1.1-GGUF` | `UD-Q4_K_XL` | `UD-IQ2_XXS` / `UD-Q3_K_XL` / `UD-Q4_K_XL` / `UD-Q5_K_XL` / `UD-Q6_K_XL` / `Q8_0` | 24 GB / 64 GB | MoE, Coding Agent, Long Context |
| 16 | MoE Models | **Inkling 2 Mini (26.4B-A3.4B)** | `unsloth/Inkling-2-Mini-GGUF` | `UD-Q4_K_XL` | `UD-IQ2_XXS` / `UD-Q3_K_XL` / `UD-Q4_K_M` / `UD-Q4_K_XL` / `UD-Q8_K_XL` | 24 GB / 32 GB | MoE, Multimodal, Looped, 1M Context |
| 17 | MoE Models | **Raon-1 mini (28.8B-A4.3B)** | `KRAFTON/Raon-1-mini-gguf` | `Q4_K_M` | `IQ4_XS` / `Q4_K_M` / `Q5_K_M` / `Q6_K` / `Q8_0` | 24 GB / 32 GB | MoE, Korean, Long Context, Official |
| 18 | MoE Models | **Kolibri 1.1 (75B-A3.4B)** | `Aleph-Alpha/Kolibri-1.1-GGUF` | `Q4_K_M` | `IQ1_M` / `IQ2_XXS` / `IQ2_XS` / `Q3_K_M` / `IQ4_XS` / `Q4_K_M` / `Q5_K_M` / `Q6_K` / `Q8_0` | 48 GB / 64 GB | MoE, German, Sparse Attention, Long Context |
| 19 | MoE Models | **GigaChat 4 37B-A4B** | `ai-sage/GigaChat4-37B-A4B-GGUF` | `Q4_K_M` | `Q4_K_M` / `Q6_K` / `Q8_0` | 24 GB / 32 GB | MoE, Russian, 1M Context, Non-commercial |
| 20 | MoE Models | **Hy4-flash (220B-A12B)** | `AngelSlim/Hy4-flash-GGUF` | `Q4_K_M` | `IQ2_AH` / `Q3_K` / `SPARK-4Bit` / `Q4_K_M` | 160 GB / 256 GB | MoE, 1M Context, Very Large, Server-Class |
| 21 | Other LLMs | **Qwen3.8-Flash-Next** | `unsloth/Qwen3.8-Flash-Next-GGUF` | `UD-Q4_K_XL` | `UD-Q4_K_XL` | 48 GB / 128 GB | Flagship, Agent, Long Context |
| 22 | Other LLMs | **Qwen3.8-27B** | `cgisky/ai00-x-gguf` (`llm/Qwen3.8-27B/`) | `UD-Q4_K_M` | `UD-Q4_K_M` | 24 GB / 32 GB | Official, Qwen3.8, Agent, Long Context |
| 23 | Other LLMs | **Muse Glimmer 1.5 30B** | `unsloth/Muse-Glimmer-1.5-30B-GGUF` | `UD-Q4_K_XL` | `UD-IQ2_XXS` / `UD-Q3_K_XL` / `UD-Q4_K_XL` / `UD-Q5_K_XL` / `UD-Q6_K_XL` / `Q8_0` | 24 GB / 32 GB | Dense, Multimodal, DFlash2, Reasoning Effort |
| 24 | Other LLMs | **SenseNova-Loop 9B** | `sensenova/SenseNova-Loop-9B-GGUF` | `Q4_K_M` | `Q4_K_M` / `Q5_K_M` / `Q8_0` | 8 GB / 16 GB | Multimodal, Looped, Long Context, Official |
| 25 | Other LLMs | **Spark-X2.6 4B** | `XHToken/Spark-X2.6-4B-GGUF` | `Q4_K_M` | `Q4_K_M` / `Q8_0` | 4 GB / 8 GB | Spark, On-Device, Agent, Long Context |
| 26 | Other LLMs | **Spark-X2.6 1.7B** | `XHToken/Spark-X2.6-1.7B-GGUF` | `Q4_K_M` | `Q4_K_M` / `Q8_0` | 2 GB / 4 GB | Spark, On-Device, Agent, Lightweight |

> RWKV-7 G1 comes in two groups: 1.5B / 2.9B / 7.2B / 13.3B use the official GGUF collection `shoumenchougou/rwkv7-gxx-gguf`
> (**G1n**, `shoumenchougou/RWKV7-G1n-*-GGUF`, ctx 65536); 0.1B / 0.4B are **G1d** (ctx 8192), self-maintained in the Ai00-X
> official repository `cgisky/ai00-x-gguf` under `rwkv-g1-gguf/` (source BlinkDL/rwkv7-g1 G1d, generated with the latest
> rwkv-pth-to-gguf + gguf 0.19.0); every size ships `Q4_K_M` / `Q8_0`, with `Q6_K` additionally for 7.2B / 13.3B (the official
> repos also ship Q5_K_M / FP16, but library cards list only the curated quants). "View GGUF files" orders the repository files
> with the recommended quant first.
>
> Official self-hosted model repository **`cgisky/ai00-x-gguf`** (quant mark **Ai00-X**): one folder per model, quants side by
> side distinguished by file name, shared assets under the model's `shared/`; hosts Qwen3.8-27B (`llm/Qwen3.8-27B/`),
> RWKV-7 G1 0.1B / 0.4B GGUF (`rwkv-g1-gguf/`), Qwen3-ASR 0.6B, Qwen3-TTS 1.7B and the 952-voice library.
>
> The **EmbeddingGemma 2** model comes from Unsloth's official GGUF repository `unsloth/embeddinggemma-2-GGUF` (`UD-Q4_K_XL` /
> `Q8_0`; multimodal image embeddings additionally use `mmproj-Q8_0.gguf` from the same repo); `ai00-engine embed` serves the
> OpenAI-shaped `/v1/embeddings` API (default `127.0.0.1:8093`).
>
> **Mistral 5 Nano (NemoChonk 95B-A7B)** comes from the Unsloth GGUF repository
> `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` (upstream `mistralai/NemoChonk-Nano-95B-A7B-Preview`: 95.2B total / 6.7B
> active, 1M context, reasoning effort `low` / `high` / `max` with default `high`, recommended sampling `temp=1.0, top_p=1.0,
> min_p=0.005`). The engine loads it natively on its own `nemochonk` path; details and measurements are in
> [the NemoChonk notes](#nemochonk-notes).
>
> Sources of the newly listed models: **Recursive Flint 1.1** (`unsloth/flint-v1.1-GGUF`, upstream
> `RecursiveSI/flint-v1.1`); **Inkling 2 Mini** (`unsloth/Inkling-2-Mini-GGUF`, upstream `thinkingmachines/Inkling-2-Mini`);
> **Raon-1 mini** (`KRAFTON/Raon-1-mini-gguf`, official); **Kolibri 1.1** (`Aleph-Alpha/Kolibri-1.1-GGUF`, official, files
> named `Bienenelfe-1.1-*.gguf`); **GigaChat 4 37B-A4B** (`ai-sage/GigaChat4-37B-A4B-GGUF`, official; the 37B weights are
> non-commercial); **Hy4-flash** (`AngelSlim/Hy4-flash-GGUF`, Tencent AngelSlim; weights under the Tencent Hy License);
> **Muse Glimmer 1.5 30B** (`unsloth/Muse-Glimmer-1.5-30B-GGUF`, upstream `meta-models/Muse-Glimmer-1.5-30B`);
> **SenseNova-Loop 9B** (`sensenova/SenseNova-Loop-9B-GGUF`, official); **Spark-X2.6** (`XHToken/Spark-X2.6-{1.7B,4B}-GGUF`,
> official).
>
> Recommendations cover model weights plus a typical KV cache; MoE models can run with less VRAM via CPU/GPU expert offload.
> Console library cards show each entry's recommended VRAM / RAM and hardware note (`hardware_note`). Sizes are based on the
> actual shards of the recommended quant in each HF repo (Qwen4 UD-Q4_K_M ≈ 32.8 GiB, Gemma 4 UD-Q4_K_M ≈ 16 GiB, MiniCPM5
> Q4_K_M ≈ 8.7 GiB, Qwen3.8-27B UD-Q4_K_M ≈ 15.33 GB, GLM-5.3-Flash UD-Q4_K_XL ≈ 186 GiB, Qwen3.8-Flash-Next UD-Q4_K_XL ≈
> 104 GiB, DeepSeek-V4.1-Flash-1214 UD-Q4_K_XL ≈ 472 GiB, Mistral 5 Nano UD-Q2_K_XL ≈ 35.7 GiB / UD-IQ2_XXS ≈ 24.9 GiB,
> Flint 1.1 UD-Q4_K_XL ≈ 23.4 GB, Inkling 2 Mini UD-Q4_K_XL ≈ 16.4 GB, Raon-1 mini Q4_K_M ≈ 18.3 GB, Kolibri 1.1 Q4_K_M ≈
> 42.4 GB, GigaChat 4 37B-A4B Q4_K_M ≈ 21.7 GB, Hy4-flash Q4_K_M ≈ 156.8 GiB, Muse Glimmer 1.5 30B UD-Q4_K_XL ≈ 14.6 GB,
> SenseNova-Loop 9B Q4_K_M ≈ 5.42 GB, Spark-X2.6 1.7B Q4_K_M ≈ 1.65 GB / 4B ≈ 3.30 GB, RWKV-7 G1 Q4_K_M: 0.1B ≈ 133 MB / 0.4B
> ≈ 301 MB / 1.5B ≈ 0.99 GB / 2.9B ≈ 1.88 GB / 7.2B ≈ 4.51 GB / 13.3B ≈ 8.39 GB).

Top-level category metadata and entry schema:

```json
{
  "kind": "llm",
  "kind_name": "大模型库",
  "kind_name_en": "LLM Library",
  "sections": [
    { "id": "rwkv", "name": "RWKV-7 G1d / G1n 系列", "name_en": "RWKV-7 G1d / G1n Series" },
    { "id": "embedding", "name": "向量模型", "name_en": "Embedding Models" },
    { "id": "moe", "name": "MoE 专家模型", "name_en": "MoE Models" },
    { "id": "llm", "name": "其他大模型", "name_en": "Other LLMs" }
  ],
  "entries": [
    {
      "id": "rwkv7-g1n-2.9b",
      "name": "RWKV-7 G1 2.9B",
      "repo": "shoumenchougou/RWKV7-G1n-2.9B-GGUF",
      "provider": "RWKV",
      "family": "RWKV-7",
      "params": "2.9B",
      "quant": "Q4_K_M",
      "quants": ["Q4_K_M", "Q8_0"],
      "official": true,
      "section": "rwkv",
      "tags": ["Official", "RWKV-7", "G1", "G1n", "Balanced", "General"],
      "description": "..."
    }
  ]
}
```

**Extending with new model types**: for future image / video generation, add `library/image.json` and `library/video.json` with
the same `kind / kind_name / sections` schema, embed them in `serve.rs` with `GET /api/{image,video}/library`, and add the
matching tab / grouped rendering in the Console (both `renderLibrary` and `renderAudio` already share the generic `sections`
grouping pattern).

## 4. Console model management

### LLM Library tab

- Rendered in `sections` groups (**RWKV-7 G1d / G1n Series / Embedding Models / MoE Models / Other LLMs**; custom favorites go
  into the "Custom" group), each with a section header, count and description.
- Cards show name, repo, provider, **Official / MoE badges**, parameter size, recommended quant (`quant`, highlighted), all
  available quants (`quants`), tags, and the recommended VRAM / RAM with its hardware note.
- Filter chips: **All / Official / MoE / each provider**; search matches name, repo, family, params, quant (including every
  available quant), section, tags and description (searching `moe`, `official`, `G1` or `Q8_0` works).
- "View GGUF files" calls `POST /api/hf/files`, sorts files by recommended quant, and lets you download directly.
- "Add to library" saves any `owner/name` repo as a custom entry (marked "custom", can be removed with "Remove from custom
  library").

### Downloading models

- Enter `owner/name` or a full Hugging Face URL (`huggingface.co` / `hf-mirror.com` links are normalized).
- After lookup, pick a `.gguf` file (recommended quant first, then by size).
- Progress bar, downloaded/total size and live speed are shown; downloads can be cancelled. Sharded models pull the whole
  `-00001-of-0000N` group automatically.
- Cancelling keeps `.part` files for resume.
- The server uses `HF_ENDPOINT` (e.g. `https://hf-mirror.com`) for mirrors and `HF_TOKEN` for gated/private repos.

### Downloaded management tab

- Shows the models folder path, downloaded count and total size.
- Search local models (id / file name), load/unload, or load by path.
- Downloaded GGUF files inside the models folder have a "Delete" button:
  - Only relative `.gguf` paths inside the models folder are allowed (`POST /api/models/delete`).
  - A running model must be unloaded first (409); its delete button is disabled.
  - External absolute paths and `hf/...` / `llama.cpp/...` cache models are not deletable.
  - Empty repo subfolders are cleaned up automatically after deletion (never the models root); the response reports freed bytes.

## 5. Models folder and custom library

- Default models folder: `%LOCALAPPDATA%\ai00_engine\models` on Windows, `~/.local/share/ai00_engine/models` elsewhere;
  override with `--models-dir`.
- Discovery also includes Hugging Face hub cache (`~/.cache/huggingface/hub`, `HF_HUB_CACHE`, `HF_HOME`) and llama.cpp cache
  (`~/.cache/llama.cpp`, `LLAMA_CACHE`).
- Custom library: `ai00-library.json` in the models folder stores repos added via the Console / `POST /api/library`, survives
  engine upgrades, and can be edited or removed at any time.
- Downloaded layout: `models/{owner}/{file}` (nested models keep the file name), e.g.
  `models/shoumenchougou/rwkv7-g1n-2.9b-Q4_K_M.gguf`, exposed by `/api/models` as
  `shoumenchougou/rwkv7-g1n-2.9b-Q4_K_M.gguf`.
- Library API: `GET /api/library`; add/remove in [API.md](API.md).

## 6. Voice model library (ASR / TTS, Ai00-X official voice library)

Console **Models → Voice Models** manages Ai00-X's official voice library (Hugging Face repository `cgisky/ai00-x-gguf`, quant
mark **Ai00-X**, defined in [`library/audio.json`](../../library/audio.json); top-level `kind: "voice"`, `sections: asr / tts`).
It lists our own verified speech models and curated voices plus the verified third-party on-device model **TinyASR** (taken
directly from the upstream repo `TelegramMessenger/TinyASR`, entry `official:false`), rendered in **Speech Recognition
(ASR)** / **Text to Speech (TTS)** sections inside the tab; one-click install makes them available in the ASR / TTS demo
pages (with several installed entries of one kind the first in library order wins; with one it is picked automatically):

| # | Model | Kind | Quant | Recommended VRAM / RAM | Installed files |
|---:|---|---|---|---|---|
| 1 | **Qwen3-ASR 0.6B** | ASR | `Q8_0` | 2 GB / 4 GB | `asr/Qwen3-ASR-0.6B/Qwen3-ASR-0.6B-Q8_0.gguf` + `mmproj-Qwen3-ASR-0.6B-Q8_0.gguf` (~0.99 GB) |
| 2 | **TinyASR Multilingual** | ASR | `INT4` | 0 GB / 1 GB | `models/zh.tzf.gz` + `yue` + `en-es-it-pt` + `ja` + `ko` language packs (zh-Hans/Hant, Cantonese, English, Spanish, Italian, Portuguese, Japanese, Korean) + `silero_vad.onnx.gz` + `tinylid.bin.gz` + `tinypar.tpar.gz` (~192 MB, upstream `TelegramMessenger/TinyASR`) |
| 3 | **Qwen3-TTS 1.7B** | TTS | `Q4_K_M` | 4 GB / 8 GB | `qwen3_tts_talker/predictor/assets.Q4_K_M.gguf` + `shared/mtmd` decoder + `shared/tokenizer/tokenizer.json` + `shared/preset_speakers.zip` (**952 curated voices**, ~15.2 MB compressed, extracted to `preset_speakers/<9 categories>/`; ~1.76 GB total) |

**Official repository layout** (`cgisky/ai00-x-gguf`: one folder per model, quants side by side distinguished by file name,
shared assets under the model's `shared/`):
- `asr/Qwen3-ASR-0.6B/`, `tts/Qwen3-TTS-1.7B/` (quant files) + `tts/Qwen3-TTS-1.7B/shared/` (`mtmd/`, `tokenizer/`,
  `preset_speakers.zip`, `preset_speakers.index.json`), `llm/Qwen3.8-27B/`, `rwkv-g1-gguf/` (RWKV-7 G1d 0.1B / 0.4B).
- 952 voices (`dialect` 22 / `female_child` 99 / `female_youth` 191 / `female_mid` 68 / `female_old` 12 / `male_child` 8 /
  `male_youth` 127 / `male_mid` 397 / `male_old` 28), default voice `female_youth/0024`; each JSON has
  `name / gender / age / dialect / description / ref_text / audio_codes / speaker_embedding(2048)`.

- Install locations: `models/audio/asr/Qwen3-ASR-0.6B/`, `models/audio/asr/TinyASR/` (`.tzf.gz` packs and shared files are
  stored as downloaded and decompressed by the engine at load time) and `models/audio/tts/Qwen3-TTS-1.7B/`; TTS quants are flat
  (`qwen3_tts_talker.Q4_K_M.gguf`, ...), and `shared/` files are mapped to `mtmd/`, `tokenizer/`, `preset_speakers/` under the
  model folder, matching `ai00-engine asr` / `ai00-engine tts --quant q4_k_m` directly; the voice zip is extracted and removed
  automatically; downloads resume from `.part` and can be cancelled.
- The demo pages start / stop services in one click: the console spawns `ai00-engine asr` / `tts` sidecars (default ports
  8091 / 8092) from the current executable. You can also point `AI00_ASR_URL` / `AI00_TTS_URL` at any running service;
  `AI00_ASR_MODEL_DIR` / `AI00_TTS_MODEL_DIR` override the model dirs (external dirs are never deleted from the console).
- The TTS demo's voice list is read from `preset_speakers/**.json` in the installed TTS dir (all 952 voices, grouped into 9
  categories with search; supports both the official `spk_id/spk_emb` and desktop `ref_text/audio_codes/speaker_embedding`
  schemas).
- APIs: `GET /api/audio/library`, `POST /api/audio/install`, `POST /api/audio/delete`, `GET /api/audio/status`,
  `POST /api/audio/start`, `POST /api/audio/stop`, `GET /api/audio/voices`, `POST /api/audio/asr`, `POST /api/audio/tts` —
  see [API.md](API.md).

### TinyASR backend (language-pack folder)

`TinyASR` (upstream `TelegramMessenger/TinyASR`, [GitHub dkaraush/tinyasr](https://github.com/dkaraush/tinyasr)) is a pure-Rust,
zero-dependency on-device INT4 speech recognizer: when the `asr --model-dir` folder holds `.tzf` / `.tzf.gz` language packs,
the TinyASR backend runs (**always CPU**, `--gpu` / `--ctx` ignored); `AI00_ASR_ENGINE=tinyasr|qwen` forces it. A folder may
hold several packs (e.g. `zh.tzf.gz`, `en-es-it-pt.tzf.gz`): the engine probes their languages at startup, loads packs on
demand and keeps the last used one resident. `silero_vad.onnx(.gz)` is required; `tinylid.bin(.gz)` (picks the language when
`language` is omitted) and `tinypar.tpar(.gz)` (paragraphs / line breaks) are optional. `.gz` files are decompressed at load
time. `language` accepts a code (`en`, `zh-Hans`, `yue`), a common English name (`English`, `Chinese`, `Cantonese`, ...) or
a BCP-47 tag (`zh-CN`). Full protocol, language mapping and model files: [API.md](API.md).

### mili-tts backend (local folder model)

`mili-tts` is not part of the list-based voice library; it activates from the contents of `<model-dir>/mili/`: when that folder
holds a trunk GGUF (file name containing `trunk`) or a standalone Chinese voice GGUF, `ai00-engine tts` automatically uses the
mili-tts backend (24 kHz, **always CPU**, ignoring `--gpu` / `--quant`); `AI00_TTS_ENGINE=mili|qwen` forces the backend. See
[API.md](API.md#mili-tts-backend) for the file list, checksums, voices and request fields.

## 7. GUI detection / OCR models

The `gui-parse` and `gui-pack` subcommands use a separate GGUF package (`ai00_gui.format = engine-v3-f16`) unrelated to LLMs,
packing three networks into one file: **UITag** (icon tags), **ScreenParser** (UI structure) and **PP-OCRv5 Mobile** (Chinese
detection + recognition). Inference runs on the engine's own CUDA / Vulkan kernels, with no NCNN or Python; `--stream` keeps
models resident with incremental region inference. Conversion (`src/gui_convert.py` + `gui-pack`), accuracy notes and
troubleshooting are in [GUI-Vulkan.md](../GUI-Vulkan.md).
