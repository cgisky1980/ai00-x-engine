[简体中文](../zh/MODELS.md) · [English](MODELS.md) · [Documentation Index](../../README.md)

# Model Support & GGUF Library

## 1. Supported model families

The engine loads GGUF models natively by architecture (`general.architecture`):

| Category | Family | Notes |
|---|---|---|
| **Spark** | Spark-X2.6 1.7B / 4B (`spark2_5`) | CPU, CUDA and Vulkan. GPU uses a single slot without speculative decoding. Supports fused QKV weights, per-head gates, alternating sliding windows and the Spark tool template. Vulkan generation tested on an RTX 2080 Ti with 1.7B Q5_K_M, 4B Q8_0 and AgentFast IQ3_M. |
| **RWKV-7** | `rwkv7` (full G1 lineup 0.1B / 0.4B / 1.5B / 2.9B / 7.2B / 13.3B, 3B G1M, ...) | CPU/GPU forward, batched decode (Q8_0 / Q4_K / Q5_K / Q6_K on int8 Tensor Core IMMA), hidden/emotion features (`features` / `hidden`), `bench-rwkv` benchmarks |
| **MoE experts** | **Qwen4 35B-A3B**, **DeepSeek-V4.1-Flash-1214**, **GLM-5.3-Flash**, **Gemma 4 26B-A4B IT**, **MiniCPM5 15B-A2.5B**, **Mistral 5 Nano (NemoChonk 95B-A7B)** | Expert cache, CPU/GPU hybrid expert placement, fixed expert budget, multi-GPU expert cache split; NemoChonk uses three residual streams + GDP linear attention + a 512-expert latent MoE |
| **Qwen3.8 series** | Qwen3.8-Flash-Next, Qwen3.8-27B | Newer models from Qwen3.8-Flash-Next onward; hybrid / dense |
| **Other supported architectures** | Qwen3 / Qwen3-MoE / Qwen3-VL, Gemma 4, GLM-5-next, DeepSeek-V4.1, GigaChat 4, Hy4-flash, Inkling 2, Kolibri 1.1, Raon-1 mini, Muse Glimmer, Kazet, ... | See `OWN_ARCHS` in `src/config.rs` and each model module |
| **Speech** | **Qwen3-ASR 0.6B** (Q8_0 + mmproj), **Qwen3-TTS 1.7B** (`qwen3_tts_talker.Q4_K_M.gguf` / `qwen3_tts_predictor.Q4_K_M.gguf` / `qwen3_assets.Q4_K_M.gguf` + shared mtmd / tokenizer / 952 voices) | `asr` / `tts` subcommands |
| **Embeddings / multimodal** | EmbeddingGemma 2 + Gemma4V (`embed`), vision models + `--mmproj` | `/v1/embeddings`, vision chat |

Requirements:

- Standard GGUF files with a supported architecture and tokenizer; split models (`-00001-of-0000N.gguf`) are recognized as a shard group.
- Vision models can take a projector via `--mmproj`; speculative decoding can use `--draft-model` / MTP.
- Models can live in the models folder (two subfolder levels), be discovered from the Hugging Face / llama.cpp caches, or be loaded by `--model` / `POST /api/load {"path": ...}` from any path.

## 2. Choosing a quantization

| Use case | Recommended | Notes |
|---|---|---|
| MoE (Qwen4 / DeepSeek-V4.1 / GLM-5.3 / Gemma 4 / MiniCPM5) | `UD-Q4_K_M` or `UD-Q4_K_XL` | Unsloth dynamic quants; multi-shard files download as a group |
| Mistral 5 Nano (NemoChonk 95B-A7B) | `UD-Q2_K_XL` / `UD-IQ2_XXS` (CUDA) | The 2/3-bit quants do not keep the original MXFP4 experts, so they run on CUDA; `UD-Q4_K_XL` / `UD-Q8_K_XL` keep MXFP4 experts and need Vulkan/HIP or the CPU path (`STRATA_DS_GPU=0`). 1M context: lower `--ctx` (e.g. 32768) to fit VRAM |
| RWKV-7 G1 0.1B (router / JEV emotion head) | `Q8_0` | The library lists `Q4_K_M` / `Q8_0`; Q4_K_M dropped to 7/8 emotion top-1 in tests while Q8_0 scored 8/8, so pick Q8_0 for routing and emotion features |
| RWKV-7 G1d / G1n full lineup (0.1B–13.3B) | `Q4_K_M` (default pick) / `Q8_0` (accuracy) | 0.1B / 0.4B are G1d (self-maintained in `cgisky/ai00-x-gguf · rwkv-g1-gguf/`), 1.5B–13.3B are G1n (official GGUF repos `shoumenchougou/RWKV7-G1n-*`); every size ships `Q4_K_M` / `Q8_0`, 7.2B / 13.3B also in `Q6_K`; after K-IMMA, Q4_K_M reaches ~97% of Q8_0 at B=256 while using ~42% less weight memory |
| RWKV-7 G1n 2.9B | `Q4_K_M` (fastest single stream) / `Q8_0` (accuracy) | Mainstream balanced size for local chat, writing and roleplay |
| EmbeddingGemma 2 (embedding) | `UD-Q4_K_XL` | `ai00-engine embed` serves OpenAI-shaped `/v1/embeddings` (default 127.0.0.1:8093) for text / multimodal embeddings |
| Qwen3.8-Flash-Next (dense) | `UD-Q4_K_XL` | Balanced size and quality |

> `UD-` prefixed files are Unsloth Dynamic quants; `Q4_K_M` / `Q5_K_M` / `Q6_K` / `Q8_0` / `F16` etc. are llama.cpp-compatible K-quants.

## 3. Built-in GGUF library (LLM Library)

The catalog lives in [library/gguf.json](../../library/gguf.json) in this repository (embedded at compile time as `serve::LIBRARY`). It lists only verified repositories primarily supported by this engine and drops everything older than Qwen3.8-Flash-Next. Current entries (14), grouped by `sections`: **RWKV-7 G1 series first** (full 0.1B–13.3B lineup, G1d / G1n, `Q4_K_M` / `Q8_0` each plus `Q6_K` for 7.2B / 13.3B) → **Embedding Models** (EmbeddingGemma 2) → **MoE Models** → **Other LLMs**:

| # | Section | Model | Repository | Recommended quant | Available quants | Recommended VRAM / RAM | Tags |
|---:|---|---|---|---:|---|---|---|
| 1 | RWKV-7 G1d / G1n Series | **RWKV-7 G1d 0.1B** | `cgisky/ai00-x-gguf` (`rwkv-g1-gguf/`) | `Q4_K_M` | `Q4_K_M` / `Q8_0` | 1 GB / 2 GB | Official,RWKV-7,G1,G1d,Ultra Light,Router / Emotion |
| 2 | RWKV-7 G1d / G1n Series | **RWKV-7 G1d 0.4B** | `cgisky/ai00-x-gguf` (`rwkv-g1-gguf/`) | `Q4_K_M` | `Q4_K_M` / `Q8_0` | 2 GB / 4 GB | Official,RWKV-7,G1,G1d,Lightweight,Edge |
| 3 | RWKV-7 G1d / G1n Series | **RWKV-7 G1n 1.5B** | `shoumenchougou/RWKV7-G1n-1.5B-GGUF` | `Q4_K_M` | `Q4_K_M` / `Q8_0` | 4 GB / 8 GB | Official,RWKV-7,G1,G1n,Lightweight,General |
| 4 | RWKV-7 G1d / G1n Series | **RWKV-7 G1n 2.9B** | `shoumenchougou/RWKV7-G1n-2.9B-GGUF` | `Q4_K_M` | `Q4_K_M` / `Q8_0` | 4 GB / 8 GB | Official,RWKV-7,G1,G1n,Balanced,General |
| 5 | RWKV-7 G1d / G1n Series | **RWKV-7 G1n 7.2B** | `shoumenchougou/RWKV7-G1n-7.2B-GGUF` | `Q4_K_M` | `Q4_K_M` / `Q6_K` / `Q8_0` | 8 GB / 16 GB | Official,RWKV-7,G1,G1n,High Quality,Long Context |
| 6 | RWKV-7 G1d / G1n Series | **RWKV-7 G1n 13.3B** | `shoumenchougou/RWKV7-G1n-13.3B-GGUF` | `Q4_K_M` | `Q4_K_M` / `Q6_K` / `Q8_0` | 16 GB / 32 GB | Official,RWKV-7,G1,G1n,Flagship,Workstation / Server |
| 7 | Embedding Models | **EmbeddingGemma 2** | `unsloth/embeddinggemma-2-GGUF` | `UD-Q4_K_XL` | `UD-Q4_K_XL` / `Q8_0` | 1 GB / 2 GB | Embedding,Retrieval,Multimodal,EmbeddingGemma |
| 8 | MoE | **Qwen4 35B-A3B** | `unsloth/Qwen4-35B-A3B-GGUF` | `UD-Q4_K_M` | `UD-Q4_K_M` | 24 GB / 64 GB (40–48 GB VRAM for full GPU) | MoE,首选,旗舰,高吞吐 |
| 9 | MoE | **DeepSeek-V4.1-Flash-1214** | `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` | `UD-Q4_K_XL` | `UD-Q4_K_XL` | 80 GB / 512 GB (server-class, multi-GPU) | MoE,长上下文,Agent,服务器级 |
| 10 | MoE | **GLM-5.3-Flash** | `unsloth/GLM-5.3-Flash-GGUF` | `UD-Q4_K_XL` | `UD-Q4_K_XL` | 48 GB / 256 GB (24 GB + expert offload) | MoE,中文,Agent |
| 11 | MoE | **Gemma 4 26B-A4B IT** | `unsloth/gemma-4-26B-A4B-it-GGUF` | `UD-Q4_K_M` | `UD-Q4_K_M` | 24 GB / 32 GB (16 GB works) | MoE,Gemma 4,通用 |
| 12 | MoE | **MiniCPM5 15B-A2.5B** | `openbmb/MiniCPM5-15B-A2.5B-GGUF` | `Q4_K_M` | `Q4_K_M` | 12 GB / 16 GB | MoE,官方,轻量高吞吐 |
| 13 | MoE | **Mistral 5 Nano (NemoChonk 95B-A7B)** | `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` | `UD-Q2_K_XL` | `UD-IQ2_XXS` / `UD-Q2_K_XL` / `UD-IQ3_XXS` / `UD-Q3_K_XL` / `UD-Q4_K_XL` / `UD-Q8_K_XL` | 24 GB / 64 GB (32–48 GB RAM + expert offload; UD-IQ2_XXS ≈ 25 GiB) | MoE, Mistral 5, NemoChonk, 1M Context, Reasoning Effort |
| 14 | Other LLMs | Qwen3.8-Flash-Next | `unsloth/Qwen3.8-Flash-Next-GGUF` | `UD-Q4_K_XL` | `UD-Q4_K_XL` | 48 GB / 128 GB (24 GB + expert offload) | 旗舰,Agent,长上下文 |

> RWKV-7 G1 comes in two groups: 1.5B / 2.9B / 7.2B / 13.3B use the official GGUF collection `shoumenchougou/rwkv7-gxx-gguf` (**G1n**, `shoumenchougou/RWKV7-G1n-*-GGUF`, ctx 65536); 0.1B / 0.4B are **G1d** (ctx 8192), self-maintained in the Ai00-X official repository `cgisky/ai00-x-gguf` under `rwkv-g1-gguf/` (source BlinkDL/rwkv7-g1 G1d, generated with the latest rwkv-pth-to-gguf + gguf 0.19.0); every size ships `Q4_K_M` / `Q8_0`, with `Q6_K` additionally for 7.2B / 13.3B (the official repos also ship Q5_K_M / FP16, but library cards list only the curated quants). "View GGUF files" orders the repository files with the recommended quant first.
>
> Official self-hosted model repository **`cgisky/ai00-x-gguf`** (quant mark **Ai00-X**): one folder per model, quants side by side distinguished by file name, shared assets under the model's `shared/`; hosts Qwen3.8 27B, RWKV-7 G1 0.1B/0.4B GGUF (`rwkv-g1-gguf/`), Qwen3-ASR 0.6B, Qwen3-TTS 1.7B and the 952-voice library.
>
> The **EmbeddingGemma 2** model comes from Unsloth's official GGUF repository `unsloth/embeddinggemma-2-GGUF` (`UD-Q4_K_XL` / `Q8_0`; multimodal image embeddings additionally use `mmproj-Q8_0.gguf` from the same repo); `ai00-engine embed` serves the OpenAI-shaped `/v1/embeddings` API (default `127.0.0.1:8093`).
>
> **Mistral 5 Nano (NemoChonk 95B-A7B)** comes from the Unsloth GGUF repository `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` (upstream `mistralai/NemoChonk-Nano-95B-A7B-Preview`: 95.2B total / 6.7B active, 1M context, reasoning effort `low` / `high` / `max` with default `high`, recommended sampling `temp=1.0, top_p=1.0, min_p=0.005`). The engine loads it natively on its own `nemochonk` path (three residual streams, GDP linear attention + sparse attention with a lightning indexer, 512-expert latent MoE + 1 shared expert, Tekken tokenizer) with streaming chat, separated reasoning (`reasoning_content`), tool calling and low/high/max reasoning effort; image input (`--mmproj`) is not wired up yet. The separate MTP draft head `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (~3.3 GiB, repository root; a BF16 copy lives under `mtp/`) is wired into speculative decoding: place it next to the main model and enable it with load option MTP >= 2 (or `--mtp-model <path>`, or `STRATA_NEMO_MTP=1`); `mtp = 0` disables it. The shared preset's `mtp = 1` discovers the draft head but keeps plain decoding. The MTP experts are MXFP4 and stay on the host on CUDA (expert types without GPU kernels take the host-only path in `nemochonk/forward.rs`). Measured on an RTX 2080 Ti 22 GB with UD-IQ2_XXS, ctx 32768, temp 1.0: plain fast decoding reaches ~21–32 tok/s (`STRATA_NEMO_FAST=1` is now the NemoChonk default; set it to 0 to disable), while MTP (k=3) accepts ~43–51% of drafts but decodes at ~10–16 tok/s — with experts partly on the CPU this model is memory-bandwidth bound, so speculation does not pay off here; keep MTP off by default and try it only with spare compute or a fully GPU-resident setup. Note that `UD-Q4_K_XL` / `UD-Q8_K_XL` keep the original MXFP4 experts, and the CUDA backend has no MXFP4 kernels, so on CUDA choose `UD-IQ2_XXS` / `UD-Q2_K_XL` / `UD-IQ3_XXS` / `UD-Q3_K_XL`; the 1M context allocates K/V and recurrent state by `--ctx`, so pick a size that fits VRAM (e.g. 16384–32768).
>
> Recommendations cover model weights plus a typical KV cache; MoE models can run with less VRAM via CPU/GPU expert offload (the table's VRAM assumes that, with full-GPU suggestions in parentheses). Console library cards show each entry's recommended VRAM / RAM. Sizes are based on the actual shards of the recommended quant in each HF repo (Qwen4 UD-Q4_K_M ≈ 32.8 GiB, Gemma 4 UD-Q4_K_M ≈ 16 GiB, MiniCPM5 Q4_K_M ≈ 8.7 GiB, Qwen3.8-27B UD-Q4_K_M ≈ 15.8 GiB, GLM-5.3-Flash UD-Q4_K_XL ≈ 186 GiB, Qwen3.8-Flash-Next UD-Q4_K_XL ≈ 104 GiB, DeepSeek-V4.1-Flash-1214 UD-Q4_K_XL ≈ 472 GiB, Mistral 5 Nano UD-Q2_K_XL ≈ 35.7 GiB / UD-IQ2_XXS ≈ 24.9 GiB, RWKV-7 G1 Q4_K_M: 0.1B ≈ 133 MB / 0.4B ≈ 301 MB / 1.5B ≈ 0.99 GB / 2.9B ≈ 1.88 GB / 7.2B ≈ 4.51 GB / 13.3B ≈ 8.39 GB).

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

**Extending with new model types**: for future image / video generation, add `library/image.json` and `library/video.json` with the same `kind / kind_name / sections` schema, embed them in `serve.rs` with `GET /api/{image,video}/library`, and add the matching tab / grouped rendering in the Console (both `renderLibrary` and `renderAudio` already share the generic `sections` grouping pattern).

## 4. Console model management

### LLM Library tab

- Rendered in `sections` groups (**RWKV-7 G1d / G1n Series / Embedding Models / MoE Models / Other LLMs**; custom favorites go into the "Custom" group), each with a section header, count and description.
- Cards show name, repo, provider, **Official / MoE badges**, parameter size, recommended quant (`quant`, highlighted), all available quants (`quants`, e.g. `Q4_K_M` / `Q8_0`) and tags.
- Filter chips: **All / Official / MoE / each provider**; search matches name, repo, family, params, quant (including every available quant), section, tags and description (searching `moe`, `official`, `G1` or `Q8_0` works).
- "View GGUF files" calls `POST /api/hf/files`, sorts files by recommended quant, and lets you download directly.
- "Add to library" saves any `owner/name` repo as a custom entry (marked "custom", can be removed with "Remove from custom library").

### Downloading models

- Enter `owner/name` or a full Hugging Face URL (`huggingface.co` / `hf-mirror.com` links are normalized).
- After lookup, pick a `.gguf` file (recommended quant first, then by size).
- Progress bar, downloaded/total size and live speed are shown; downloads can be cancelled. Sharded models pull the whole `-00001-of-0000N` group automatically.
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

- Default models folder: `%LOCALAPPDATA%\ai00_engine\models` on Windows, `~/.local/share/ai00_engine/models` elsewhere; override with `--models-dir`.
- Discovery also includes Hugging Face hub cache (`~/.cache/huggingface/hub`, `HF_HUB_CACHE`, `HF_HOME`) and llama.cpp cache (`~/.cache/llama.cpp`, `LLAMA_CACHE`).
- Custom library: `ai00-library.json` in the models folder stores repos added via the Console / `POST /api/library`, survives engine upgrades, and can be edited or removed at any time.
- Downloaded layout: `models/{owner}/{file}` (nested models keep the file name), e.g. `models/shoumenchougou/rwkv7-g1n-2.9b-Q4_K_M.gguf`, exposed by `/api/models` as `shoumenchougou/rwkv7-g1n-2.9b-Q4_K_M.gguf`.
- Library API: `GET /api/library`; add/remove in [API.md](API.md).

## 6. Voice model library (ASR / TTS, Ai00-X official voice library)

Console **Models → Voice Models** manages Ai00-X's official voice library (Hugging Face repository `cgisky/ai00-x-gguf`, quant mark **Ai00-X**, defined in [`library/audio.json`](../../library/audio.json); top-level `kind: "voice"`, `sections: asr / tts`). It only lists our own verified speech models and curated voices, rendered in **Speech Recognition (ASR)** / **Text to Speech (TTS)** sections inside the tab; one-click install makes them available in the ASR / TTS demo pages:

| # | Model | Kind | Quant | Recommended VRAM / RAM | Installed files |
|---:|---|---|---|---|---|
| 1 | **Qwen3-ASR 0.6B** | ASR | `Q8_0` | 2 GB / 4 GB | `asr/Qwen3-ASR-0.6B/Qwen3-ASR-0.6B-Q8_0.gguf` + `mmproj-Qwen3-ASR-0.6B-Q8_0.gguf` (~0.99 GB) |
| 2 | **Qwen3-TTS 1.7B** | TTS | `Q4_K_M` | 4 GB / 8 GB | `qwen3_tts_talker/predictor/assets.Q4_K_M.gguf` + `shared/mtmd` decoder + `shared/tokenizer/tokenizer.json` + `shared/preset_speakers.zip` (**952 curated voices**, ~15.2 MB compressed, extracted to `preset_speakers/<9 categories>/`; ~1.76 GB total) |

**Official repository layout** (`cgisky/ai00-x-gguf`: one folder per model, quants side by side distinguished by file name, shared assets under the model's `shared/`):
- `asr/Qwen3-ASR-0.6B/`, `tts/Qwen3-TTS-1.7B/` (quant files) + `tts/Qwen3-TTS-1.7B/shared/` (`mtmd/`, `tokenizer/`, `preset_speakers.zip`, `preset_speakers.index.json`), `llm/Qwen3.8-27B/`.
- 952 voices (`dialect` 22 / `female_child` 99 / `female_youth` 191 / `female_mid` 68 / `female_old` 12 / `male_child` 8 / `male_youth` 127 / `male_mid` 397 / `male_old` 28), default voice `female_youth/0024`; each JSON has `name / gender / age / dialect / description / ref_text / audio_codes / speaker_embedding(2048)`.

- Install locations: `models/audio/asr/Qwen3-ASR-0.6B/` and `models/audio/tts/Qwen3-TTS-1.7B/`; TTS quants are flat (`qwen3_tts_talker.Q4_K_M.gguf`, ...), and `shared/` files are mapped to `mtmd/`, `tokenizer/`, `preset_speakers/` under the model folder, matching `ai00-engine asr` / `ai00-engine tts --quant q4_k_m` directly; the voice zip is extracted and removed automatically; downloads resume from `.part` and can be cancelled.
- The demo pages start / stop services in one click: the console spawns `ai00-engine asr` / `tts` sidecars (default ports 8091 / 8092) from the current executable. You can also point `AI00_ASR_URL` / `AI00_TTS_URL` at any running service; `AI00_ASR_MODEL_DIR` / `AI00_TTS_MODEL_DIR` override the model dirs (external dirs are never deleted from the console).
- The TTS demo's voice list is read from `preset_speakers/**.json` in the installed TTS dir (all 952 voices, grouped into 9 categories with search; supports both the official `spk_id/spk_emb` and desktop `ref_text/audio_codes/speaker_embedding` schemas).
- APIs: `GET /api/audio/library`, `POST /api/audio/install`, `POST /api/audio/delete`, `GET /api/audio/status`, `POST /api/audio/start`, `POST /api/audio/stop`, `GET /api/audio/voices`, `POST /api/audio/asr`, `POST /api/audio/tts` — see [API.md](API.md).
