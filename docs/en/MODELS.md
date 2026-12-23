[简体中文](../zh/MODELS.md) · [English](MODELS.md) · [Documentation Index](../../README.md)

# Model Support & GGUF Library

## 1. Supported model families

The engine loads GGUF models natively by architecture (`general.architecture`):

| Category | Family | Notes |
|---|---|---|
| **RWKV-7** | `rwkv7` (G1 0.1B, World v3 2.9B, 3B G1M, ...) | CPU/GPU forward, batched decode (Q8_0 / Q4_K / Q5_K / Q6_K on int8 Tensor Core IMMA), hidden/emotion features (`features` / `hidden`), `bench-rwkv` benchmarks |
| **MoE experts** | **Qwen4 35B-A3B**, **DeepSeek-V4.1-Flash-1214**, **GLM-5.3-Flash**, **Gemma 4 26B-A4B IT**, **MiniCPM5 15B-A2.5B** | Expert cache, CPU/GPU hybrid expert placement, fixed expert budget, multi-GPU expert cache split |
| **Qwen3.8 series** | Qwen3.8-Flash-Next, Qwen3.8-27B | Newer models from Qwen3.8-Flash-Next onward; hybrid / dense |
| **Other supported architectures** | Qwen3 / Qwen3-MoE / Qwen3-VL, Gemma 4, GLM-5-next, DeepSeek-V4.1, GigaChat 4, Hy4-flash, Inkling 2, Kolibri 1.1, NemoChonk Nano, Raon-1 mini, Muse Glimmer, Kazet, ... | See `OWN_ARCHS` in `src/config.rs` and each model module |
| **Speech** | **Qwen3-ASR 0.6B / 1.7B** (Q8_0 / BF16 + mmproj), **Qwen3-TTS** (`qwen3_tts_talker.gguf` / `qwen3_tts_predictor.gguf` / `qwen3_assets.gguf`, default `q4_k_m`) | `asr` / `tts` subcommands |
| **Embeddings / multimodal** | EmbeddingGemma 2 + Gemma4V (`embed`), vision models + `--mmproj` | `/v1/embeddings`, vision chat |

Requirements:

- Standard GGUF files with a supported architecture and tokenizer; split models (`-00001-of-0000N.gguf`) are recognized as a shard group.
- Vision models can take a projector via `--mmproj`; speculative decoding can use `--draft-model` / MTP.
- Models can live in the models folder (two subfolder levels), be discovered from the Hugging Face / llama.cpp caches, or be loaded by `--model` / `POST /api/load {"path": ...}` from any path.

## 2. Choosing a quantization

| Use case | Recommended | Notes |
|---|---|---|
| MoE (Qwen4 / DeepSeek-V4.1 / GLM-5.3 / Gemma 4 / MiniCPM5) | `UD-Q4_K_M` or `UD-Q4_K_XL` | Unsloth dynamic quants; multi-shard files download as a group |
| RWKV-7 0.1B (router / JEV emotion head) | `Q5_K_M` or `Q6_K` | Q4_K_M is smallest/fastest but dropped to 7/8 emotion top-1 in tests; Q5/Q6 scored 8/8 |
| RWKV-7 3B (2.9B G1M) | `Q4_K_M` (fastest single stream) / `Q8_0` (accuracy) | After K-IMMA, Q4_K_M reaches ~97% of Q8_0 at B=256 while using ~42% less weight memory |
| Dense Qwen3.8-27B | `UD-Q4_K_M` | Balanced size and quality |

> `UD-` prefixed files are Unsloth Dynamic quants; `Q4_K_M` / `Q5_K_M` / `Q6_K` / `Q8_0` / `F16` etc. are llama.cpp-compatible K-quants.

## 3. Built-in GGUF library

The catalog lives in [library/gguf.json](../../library/gguf.json) in this repository (embedded at compile time as `serve::LIBRARY`). It is **MoE-first**, lists only verified repositories primarily supported by this engine, and drops everything older than Qwen3.8-Flash-Next. Current entries (9):

| # | Model | Repository | Recommended quant | MoE | Tags |
|---:|---|---|---|:---:|---|
| 1 | **Qwen4 35B-A3B** | `unsloth/Qwen4-35B-A3B-GGUF` | `UD-Q4_K_M` | ✅ | MoE,首选,旗舰,高吞吐 |
| 2 | **DeepSeek-V4.1-Flash-1214** | `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` | `UD-Q4_K_XL` | ✅ | MoE,长上下文,Agent |
| 3 | **GLM-5.3-Flash** | `unsloth/GLM-5.3-Flash-GGUF` | `UD-Q4_K_XL` | ✅ | MoE,中文,Agent |
| 4 | **Gemma 4 26B-A4B IT** | `unsloth/gemma-4-26B-A4B-it-GGUF` | `UD-Q4_K_M` | ✅ | MoE,Gemma 4,通用 |
| 5 | **MiniCPM5 15B-A2.5B** | `openbmb/MiniCPM5-15B-A2.5B-GGUF` | `Q4_K_M` | ✅ | MoE,官方,轻量高吞吐 |
| 6 | Qwen3.8-Flash-Next | `unsloth/Qwen3.8-Flash-Next-GGUF` | `UD-Q4_K_XL` | — | 旗舰,Agent,长上下文 |
| 7 | Qwen3.8 27B | `unsloth/Qwen3.8-27B-GGUF` | `UD-Q4_K_M` | — | Qwen3.8,质量优先,通用 |
| 8 | RWKV-7 World v3 2.9B | `mollysama/RWKV-7-World-v3-2.9B-GGUF` | `Q4_K_M` | — | RWKV-7,角色扮演,中文 |
| 9 | RWKV-7 0.1B G1 | `mradermacher/rwkv7-0.1B-g1-GGUF` | `Q4_K_M` | — | RWKV-7,超轻量,路由/情绪 |

Entry schema:

```json
{
  "id": "unsloth-qwen4-35b-a3b",
  "name": "Qwen4 35B-A3B",
  "repo": "unsloth/Qwen4-35B-A3B-GGUF",
  "provider": "Unsloth",
  "family": "Qwen4",
  "params": "35B-A3B",
  "quant": "UD-Q4_K_M",
  "moe": true,
  "tags": ["MoE", "首选", "旗舰", "高吞吐"],
  "description": "..."
}
```

## 4. Console model management

### Library tab

- Cards show name, repo, provider, parameter size, MoE badge, recommended quant and tags.
- Filter chips: **All / MoE / each provider**; search matches name, repo, family, params, quant, tags and description (searching `moe` works).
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
- Downloaded layout: `models/{repo}/{file}`, e.g. `models/mradermacher/rwkv7-0.1B-g1.Q4_K_M.gguf`, exposed by `/api/models` as `mradermacher/rwkv7-0.1B-g1.Q4_K_M.gguf`.
- Library API: `GET /api/library`; add/remove in [API.md](API.md).
