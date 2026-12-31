[简体中文](../zh/API.md) · [English](API.md) · [Documentation Index](../../README.md)

# HTTP API Reference

`ai00-engine serve` listens on `127.0.0.1:8080` by default. All `POST` requests need `Content-Type: application/json` (`/api/unload` also accepts an empty body or a form post). If started with `--api-key` (or `STRATA_API_KEY`), requests must carry `Authorization: Bearer <key>`; restricted keys may only use inference routes (`/v1/chat/completions`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/models`, `/slots`, `/tokenize`, `/detokenize`).

Errors share one shape:

```json
{"error": {"message": "what went wrong", "type": "invalid_request_error"}}
```

## 1. Inference and chat (OpenAI / Anthropic compatible)

### GET `/health`

Health probe for load balancers.

### GET `/v1/models`

OpenAI-style model list: `{"object":"list","data":[{"id":"...","object":"model","created":...,"owned_by":"ai00-x"}]}`.

### POST `/v1/chat/completions`

OpenAI-compatible chat completions, streaming (SSE) or non-streaming.

Common request fields:

| Field | Meaning |
|---|---|
| `model` | Model id or `--router` section name; optional for single-model servers |
| `messages` | `[{"role":"system|user|assistant","content":"..."}]` |
| `max_tokens` | Maximum reply tokens |
| `temperature` / `top_p` / `top_k` / `min_p` | Sampling (flags / preset / GGUF defaults apply when omitted) |
| `seed` | Random seed |
| `stream` | `true` for SSE streaming |
| `tools` / `tool_choice` | Tool calling (depends on model template and MCP config) |

Non-streaming example:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"router-0.1B","messages":[{"role":"user","content":"Introduce the Great Wall in one sentence."}],"max_tokens":64,"temperature":0}'
```

Responses include `choices[0].message.content`, `usage`, and `timings` (`prompt_n`, `predicted_n`, `prompt_ms`, `decode_ms`, `prompt_per_second`, `predicted_per_second`). Extending a previous conversation only prefills the new part (prefix cache); `usage.prompt_tokens_details.cached_tokens` reports the reuse.

### POST `/v1/messages`

Anthropic-shaped messages API (for Claude-style clients), with streaming events.

### GET `/slots`, POST `/slots/<id>?action=save|restore|erase`

Read-only slot state; save/restore/erase require `--slot-save-path` at startup.

### POST `/v1/vram`

Resize the expert-cache VRAM reserve (`GpuModel::vram_reserve`) and return the reserve state.

### POST `/tokenize`, `/detokenize`

llama.cpp-style tokenize / detokenize (a model must be loaded).

## 2. Speech and embeddings

### POST `/v1/asr` (`ai00-engine asr`, default `127.0.0.1:8091`)

Body: **raw little-endian f32, 16 kHz mono PCM** (`Content-Type: application/octet-stream`).

Optional query parameter: `?language=Chinese` / `English` etc.

Response: `{"text": "..."}`. `GET /health` returns `{"status":"ok","model":"..."}`.

```bash
curl --data-binary @speech_16k_mono_f32.pcm \
  "http://127.0.0.1:8091/v1/asr?language=Chinese"
```

The backend follows the model directory: a TinyASR language pack (`*.tzf` / `*.tzf.gz`) selects the CPU TinyASR backend,
anything else serves Qwen3-ASR; `AI00_ASR_ENGINE=tinyasr|qwen` forces a backend.

#### TinyASR backend (same `POST /v1/asr` protocol)

- Model dir: one or more language packs `<lang>.tzf(.gz)` (e.g. `zh.tzf.gz`, `en-es-it-pt.tzf.gz`; loaded on demand, the
  last used one stays resident), `silero_vad.onnx(.gz)` (required), optional `tinylid.bin(.gz)` (spoken-language
  identification) and `tinypar.tpar(.gz)` (paragraphs / line breaks); `.gz` files are decompressed at load time.
  `--model FILE` picks one pack instead of every pack in the dir.
- `language` accepts a code (`en`, `zh-Hans`, `yue`, `sr_latn`), a common English name (`English`, `Chinese`,
  `Cantonese`, `Japanese`, ...) or a BCP-47 tag (`zh-CN`, `pt-BR`, matched by its base code); omitted, tinylid picks one of
  the installed packs. Without tinylid only a single-language model resolves automatically; otherwise the request fails
  with 500 and lists the available languages.
- `GET /health` returns `{"status":"ok","model":"zh","engine":"tinyasr","languages":["zh-Hans","zh-Hant"]}` (with several
  packs `model` joins the pack names with `+`).
- CPU only (`--gpu` / `--ctx` ignored); `AI00_TINYASR_THREADS` (default: all logical cores) and `AI00_TINYASR_BEAM`
  (default 4, 1 = greedy fastest) tune it.

### POST `/v1/tts` (`ai00-engine tts`, default `127.0.0.1:8092`)

Request JSON:

```json
{
  "text": "Hello, welcome to Ai00-X Engine.",
  "instruct": "Read in a warm, clear tone",
  "voice": {
    "ref_text": "optional reference transcript",
    "audio_codes": [],
    "speaker_embedding": []
  },
  "seed": 42,
  "temperature": 0.7,
  "top_k": 50,
  "top_p": 0.95,
  "repeat_penalty": 1.05,
  "stream": false
}
```

- Required: `text`; optional style/tone instruction: `instruct`; `voice` accepts preset speaker data (`speaker_embedding` needs at least 2048 floats; `audio_codes` enables reference-audio cloning).
- Optional sampling: `seed`, `sub_seed`, `temperature`, `top_k`, `top_p`, `min_p`, `repeat_penalty`, `frequency_penalty`, `presence_penalty`, `penalty_last_n`.
- Response: **raw little-endian f32, 24 kHz mono PCM** (`Content-Type: application/octet-stream`, header `X-Sample-Rate: 24000`).
- With `stream=true` the response uses `Transfer-Encoding: chunked` and returns audio progressively for low-latency playback.

<a id="mili-tts-backend"></a>

#### mili-tts backend (bilingual zh-en + standalone Chinese voices, CPU)

When `<model-dir>/mili/` holds a trunk GGUF or a standalone voice GGUF, `tts` automatically switches to [mili-tts](https://github.com/kevinzhow/mili-tts) (v0.3.1, 24 kHz); `AI00_TTS_ENGINE=mili|qwen` forces the backend. Folder contents (all Apache-2.0):

| File | Size | SHA-256 (kevinzhow/mili-tts @ v0.3.1) |
|---|---|---|
| `mili-tts-zh-en-v0.3.0-trunk-pn1p0-q8_0.gguf` (bilingual frozen trunk) | 5,067,648 | `7d906c8c849f80d1bec8a5b61e368c3bcbd0ac3d2d1cdcf8dfcf5fe550d3b5a6` |
| `mili-tts-zh-en-v0.3.0-suqing-pn1p0-q8_0.film.gguf` (FiLM voice) | 128,992 | `0bda8bbb64a0ef5a8d24eca13f08332145273f5da3faa57625a42e9263547c08` |
| `mili-tts-zh-en-v0.3.0-linxi-pn1p0-q8_0.film.gguf` (FiLM voice) | 128,992 | `7165b0314f631c36df56e6b89367e212087c939e13638d444d749d0fd1bae85b` |
| `mili-tts-zh-en-v0.3.0-luchuan-pn1p0-q8_0.film.gguf` (FiLM voice) | 128,992 | `6e58988e787758a763e47332b47d80ca2c78d8492eabbaed4d6e4835bc118df6` |
| `mili-yomi-zh-q8_0.gguf` (optional polyphone / pause model) | 3,003,648 | `3b0047ca00e52fbb7b19c74f8d8ccabff23720aa92dfbd1479df695614a54003` |

- Two kinds of voices:
  - **Bilingual FiLM voices** (`*.film.gguf`): attach to the bilingual trunk and speak Mandarin, English and code-switched text (`zh-en-l1-1`, 111 symbols, 9 pitch/stress levels); the id comes from `film.voice_name` (`suqing` 苏晴 / `linxi` 林溪 / `luchuan` 陆川).
  - **Standalone Chinese voices** (`zh-l1-1` single-voice GGUFs, e.g. `mili-tts-zh-suqing-q8_0.gguf`, or the output of `mili-tts-zh add-voice` / `train` + `export-gguf`): work without a trunk; every voice in the file's `voices` table is registered as a standalone voice (Mandarin only), and on a name clash with a FiLM voice the id gets a `-zh` suffix (e.g. `suqing-zh`, name 「苏晴（独立）」).
- Request fields: `text`; `speaker` as voice id or name; an unknown voice (including old preset voice ids such as `female_youth/0024`) falls back to the default voice (`suqing` first). Optional `speed` (multiplies the language default rate, `zh=0.98 / en=0.92 / cs=0.95`), `pitch` (semitones), `seed` (default 0), `stream`. `instruct` and Qwen sampler fields are ignored.
- Response is the same raw little-endian f32 24 kHz mono PCM; with `stream=true` each sentence is one chunk.
- `GET /health` returns `{"status":"ok","engine":"mili","model":"mili-tts","sample_rate":24000,"voices":[...]}`; `GET /v1/voices` returns `{"voices":[{"id","name","license","default","film","standalone"}]}`.
- `GET /` (or `/ui`): built-in audition page (single file, same-origin calls to `/health`, `/v1/voices` and `/v1/tts`; search / categories, preset audition texts, playback and error display).
- Adding a voice: drop a `.film.gguf` or a standalone `zh-l1-1` voice GGUF into `<model-dir>/mili/` and restart `tts`; it appears in `/v1/voices` without code changes.

### POST `/v1/embeddings` (`ai00-engine embed`, default `127.0.0.1:8093`)

OpenAI-shaped embeddings. `input` is either a string (`{"input": "text"}`) or a multimodal object:

```json
{"input": {"prompt_string": "describe <__media__>", "multimodal_data": ["<base64 or path>"]}}
```

The media marker is configurable with `--marker` or `LLAMA_MEDIA_MARKER` (default `__media__`). Response: `{"object":"list","data":[{"object":"embedding","index":0,"embedding":[...]}],"model":"..."}`.

## 3. Console management APIs (`serve`, default `127.0.0.1:8080`)

### Engine and status

| Method | Path | Description |
|---|---|---|
| GET | `/api/engine` | Engine name/version, models folder, model count, loaded model path, backend/GPU/parallel/ctx/devices, executable path, endpoint list |
| GET | `/api/stats` | State (`loading` / `unloaded` / `busy` / `model`), VRAM, RAM/CPU, recent request throughput `recent`, cumulative stats |

### Models

| Method | Path | Request / Response |
|---|---|---|
| GET | `/api/models` | `{"dir": "...", "models": [{"id","bytes","image","calibrations","loaded","unloaded"}], "options": {...}}`; includes the models folder, Hugging Face / llama.cpp caches and external paths |
| POST | `/api/load` | Loads and waits for completion. Body: `{"model": "<id>", "options": {...}}` or `{"path": "D:\\models\\x.gguf", "options": {...}}`; `options` may include `ctx`, `kv`, `parallel`, `cache_ram`, `vram_margin`, `mtp`, `chunk`, `mmproj`, `ple`, `threads`, `device`, `auto_unload`; `"calibrate": true` calibrates first. 404 unknown model; 400 bad path/options |
| POST | `/api/unload` | Unloads the current model (frees VRAM); body `{}` or `{"model": "..."}` (name ignored) |
| POST | `/api/models/delete` | Body: `{"model": "mradermacher/rwkv7-0.1B-g1.Q4_K_M.gguf"}` (relative `.gguf` path inside the models folder only). Success: `{"ok": true, "removed": "...", "freed_bytes": 132550000}`. Errors: 400 (absolute / `..` / not `.gguf` / escapes models folder), 404 (missing), 409 (`该模型正在运行，请先卸载后再删除`). Empty repo subfolders are removed automatically |

### Model library (curated catalog + custom favorites)

| Method | Path | Description |
|---|---|---|
| GET | `/api/library` | `{"kind":"llm","kind_name","kind_name_en","sections":[{id,name,name_en,description,description_en}],"updated","title","description","entries":[{id,name,repo,provider,family,params,quant,quants?,moe?,official?,section,tags,description,custom?}],"custom_count","dir","hf_endpoint"}`; built-in entries are grouped by `section` (`rwkv` / `embedding` / `moe` / `llm`) with the full RWKV-7 G1 series first; `quants` lists every quant available in the repository (the recommended one is `quant`), custom entries come after with `"custom": true` |
| POST | `/api/library` | Favorite a Hugging Face repo: `{"repo": "owner/name", "name"?: "...", "provider"?: "...", "family"?: "...", "params"?: "...", "quant"?: "Q4_K_M", "tags"?: [...], "description"?: "..."}`; saved to `ai00-library.json` in the models folder (updated if it exists) |
| POST | `/api/library/remove` | Remove a custom repo: `{"repo": "owner/name"}` → `{"ok": true, "removed": 1, "entries": [...]}` |

### Downloads

| Method | Path | Description |
|---|---|---|
| POST | `/api/hf/files` | List `.gguf` files: `{"repo": "owner/name", "prefix"?: "llm/Qwen3.8-27B/"}` (optional `prefix` restricts to a subfolder, for the multi-model official repo; full URLs / `hf-mirror.com` accepted). Response lists `files: [{"file": "llm/Qwen3.8-27B/Qwen3.8-27B-UD-Q4_K_M.gguf", "bytes": ...}]` and sets `incomplete` when shards are missing; upstream failures return 502 |
| POST | `/api/download` | Start download: `{"repo": "owner/name", "file": "file.gguf"}`. Sharded models download as a group; 409 if a download is already running; 202 with the progress object on success |
| GET | `/api/download` | Current/last download progress: `{"repo","file","done","total","running","cancel","error"}` |
| POST | `/api/download/cancel` | Request cancellation; `.part` files are kept for resume and `cancel` becomes `true` |

Downloads land at `models/{repo}/{file}` and appear in `/api/models` once complete.

## 3.1 Voice model library and ASR/TTS demo proxies

| Method | Path | Description |
|---|---|---|
| GET | `/api/audio/library` | Ai00-X voice library (`library/audio.json`): returns `kind:"voice"`, `kind_name`, `kind_name_en`, `sections` (`asr` / `tts`) and `entries[]` (`kind=asr|tts`, `section`, `official` — `true` for Ai00-X entries, `false` for third-party upstream repos such as `TelegramMessenger/TinyASR`, `quant`, `files[]`, `size`, `vram_gb`, `ram_gb`, `install_dir`, `installed`, `present_bytes`, `model_dir`) plus `repo`, `hf_endpoint` |
| POST | `/api/audio/install` | Install a voice model: `{"id":"qwen3-tts-1.7b-q4km"}`. Downloads the entry from its `repo` (default official repo `cgisky/ai00-x-gguf`; TinyASR uses `TelegramMessenger/TinyASR`) into `models/<install_dir>` (ASR → `audio/asr/Qwen3-ASR-0.6B` / `audio/asr/TinyASR`, TTS → `audio/tts/Qwen3-TTS-1.7B`; TTS quants are flat and `shared/` assets are mapped via each file's `dest` to `mtmd/`, `tokenizer/`, `preset_speakers/`); `archive` files (`preset_speakers.zip`, 952 voices) are extracted automatically and the zip is removed after extraction; returns 202 with progress (`kind:"audio"`, `target`, `done`, `total`); returns `already_installed:true` when complete; 409 if another download/install is running; cancel via `POST /api/download/cancel` (keeps `.part` for resume) |
| POST | `/api/audio/delete` | Delete an installed voice model: `{"id":"..."}`; only removes the entry dir inside the models folder (409 for env-overridden dirs or a running service); returns `{"ok":true,"removed","freed_bytes"}` and cleans up empty parent dirs |
| GET | `/api/audio/status` | Returns `{asr:{...}, tts:{...}}` with `url`, `up` (health probe), `managed` (child spawned by the console), `installed`, `model_dir`, `entry_id`, `name`, `quant`; with several entries of a `kind` (Qwen3-ASR and TinyASR) an installed entry wins (first in library order when several are installed) |
| POST | `/api/audio/start` | Start a voice service: `{"kind":"asr"|"tts", "gpu":true}`; spawns `ai00-engine asr|tts` from the current executable (default ports 8091 / 8092), waits for `/health` (up to 240 s) and returns the status object; 400 if the model is not installed; `asr` picks Qwen3-ASR or TinyASR from the model dir contents |
| POST | `/api/audio/stop` | Stop a console-spawned voice service: `{"kind":"asr"|"tts"}`, returns the status object |
| GET | `/api/audio/voices` | Voice metadata from `preset_speakers/**.json` of the installed TTS model dir (`id`, `name`, `category`, `description`, `gender`, `age`, `dialect`, `ref_text`, `official`), ordered by the 9 curated categories, up to 1200 entries (all 952 voices); `index.json` skipped |
| POST | `/api/audio/asr[?language=Chinese]` | ASR demo proxy: body is raw 16 kHz mono f32le PCM (`Content-Type: application/octet-stream`, up to 64 MiB); forwarded to `AI00_ASR_URL` (default `http://127.0.0.1:8091`)/`/v1/asr`, returns `{"text":"...","elapsed_ms":N}`; 503 if the service is unreachable |
| POST | `/api/audio/tts` | TTS demo proxy: JSON `{"text":"...", "voice_id":"female_youth/0024"?, "instruct":"...", "temperature":0.7, ...}`; loads the preset voice (default: first voice; supports both official `spk_emb` and desktop `speaker_embedding` schemas), forwards to `AI00_TTS_URL` (default `http://127.0.0.1:8092`)/`/v1/tts`; returns raw 24 kHz mono f32le PCM (`X-Sample-Rate: 24000`, `X-Elapsed-Ms`), 503 if unreachable |

Override service URLs / model dirs with `AI00_ASR_URL`, `AI00_TTS_URL`, `AI00_ASR_MODEL_DIR`, `AI00_TTS_MODEL_DIR`;
force the ASR backend with `AI00_ASR_ENGINE=tinyasr|qwen`, and tune TinyASR with `AI00_TINYASR_THREADS` / `AI00_TINYASR_BEAM`.

## 3.2 RWKV Lab: one prompt → N parallel streams

Available when `serve` has an RWKV-7 GGUF loaded; the model is loaded with a shared multi-slot state (16 slots by default, `STRATA_RWKV_SLOTS=2..64` overrides), shared by single-stream chat and the lab.

| Method | Path | Description |
|---|---|---|
| GET | `/api/rwkv/info` | `{"ready": bool, "model": "...", "slots": N, "max_ctx": N}`: whether an RWKV-7 model is loaded, the batched stream capacity and the context limit |
| POST | `/api/rwkv/parallel` | One raw prompt decoded as N streams (SSE). Body: `{"prompt":"...", "batch_size":8, "max_tokens":4096, "temperature":1.0, "top_p":0.5, "presence_penalty":1.0, "frequency_penalty":0.1, "seed"?: 42}`; `batch_size` is capped by the slot count (≤64), `max_tokens` is 1–8192 and bounded by ctx |

The prompt is prefilled once into slot 0, the recurrent state is copied to the other slots, then every step samples one token per unfinished stream and runs a single batched forward (`slot_step_logits`). SSE events:

- `{"type":"start","batch":N,"prompt_tokens":L,"max_tokens":T,"prefill_ms":...}`
- `{"type":"delta","d":[[slot,"text"],...],"counts":[...],"batch":N,"active":A,"steps":S,"tokens":Total,"tps":X,"elapsed":Sec}` (coalesced about every 80 ms or at the end)
- `{"type":"done","batch":N,"prompt_tokens":L,"tokens":Total,"per_slot":[...],"finish":["stop"|"length",...],"steps":S,"tps":X,"elapsed":Sec,"prefill_ms":...,"aborted":false}`
- Error: `{"type":"error","message":"..."}` followed by `data: [DONE]`

A closed connection (the console's Stop button) aborts generation within a few steps and frees the model; the multi-slot state is reset before and after every lab run, leaving later `/v1/chat/completions` requests unaffected. The console's RWKV Lab page mirrors the official `BlinkDL/RWKV-Gradio-4` HTML grid: N live page previews with raw output, showing aggregate tok/s, active/batch, total tokens, elapsed time and ms/step.

### Bundled documentation

| Method | Path | Description |
|---|---|---|
| GET | `/api/docs?doc=readme|usage|models|api&lang=zh|en` | Markdown for the console's Docs page: `{"doc","lang","title","markdown"}` (compiled-in `docs/zh` and `docs/en`); unknown doc returns 404 and unknown language falls back to `zh` |

## 4. Configuration and compatibility notes

- `GET /` (Ai00-X Engine Console), `GET /chat` (classic chat workspace) and embedded fonts `/fonts/*` are served with `Cache-Control: no-store`.
- Downloads, loads and unloads are serialized on the server; `--parallel N` sets the number of inference decode slots.
- Multi-model routing: with `serve --router models.toml`, pass a section name as `model` in `/v1/chat/completions` to switch/load models on demand.
