[简体中文](API.md) · [English](../en/API.md) · [文档索引](../../README.md)

# HTTP API 参考

`ai00-engine serve` 默认监听 `127.0.0.1:8080`。所有 `POST` 请求需带 `Content-Type: application/json`（`/api/unload` 额外允许空 body 或表单）。若启动时设置了 `--api-key`（或 `STRATA_API_KEY`），请求需带 `Authorization: Bearer <key>`；受限 key 仅可访问推理接口（`/v1/chat/completions`、`/v1/messages`、`/v1/messages/count_tokens`、`/v1/models`、`/slots`、`/tokenize`、`/detokenize`）。

错误响应统一为：

```json
{"error": {"message": "错误说明", "type": "invalid_request_error"}}
```

## 1. 推理与对话（OpenAI / Anthropic 兼容）

### GET `/health`

健康检查，负载均衡探针用。

### GET `/v1/models`

OpenAI 风格模型列表：`{"object":"list","data":[{"id":"...","object":"model","created":...,"owned_by":"ai00-x"}]}`。

### POST `/v1/chat/completions`

OpenAI 兼容聊天补全，支持流式（SSE）与非流式。

请求字段（常用）：

| 字段 | 说明 |
|---|---|
| `model` | 模型 id 或 `--router` 的 section 名；单模型服务可省略 |
| `messages` | `[{"role":"system|user|assistant","content":"..."}]` |
| `max_tokens` | 最大生成 token 数 |
| `temperature` / `top_p` / `top_k` / `min_p` | 采样参数（请求未指定时使用命令行/预设/GGUF 默认） |
| `seed` | 随机种子 |
| `stream` | `true` 时以 SSE 返回 |
| `tools` / `tool_choice` | 工具调用（取决于模型模板与 MCP 配置） |

非流式示例：

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"router-0.1B","messages":[{"role":"user","content":"用一句话介绍长城"}],"max_tokens":64,"temperature":0}'
```

响应包含 `choices[0].message.content`、`usage`，并附带 `timings`（`prompt_n`、`predicted_n`、`prompt_ms`、`decode_ms`、`prompt_per_second`、`predicted_per_second`）。扩展上一轮对话时只 prefill 新增部分（前缀缓存），`usage.prompt_tokens_details.cached_tokens` 会体现。

### POST `/v1/messages`

Anthropic 形状的消息接口（供 Claude 风格客户端使用），支持流式事件。

### GET `/slots`、POST `/slots/<id>?action=save|restore|erase`

查看槽位状态（只读）；槽位保存/恢复/清空需启动时指定 `--slot-save-path`。

### POST `/v1/vram`

调整专家缓存显存保留量（`GpuModel::vram_reserve`），返回当前预留状态。

### POST `/tokenize`、`/detokenize`

llama.cpp 风格分词 / 反分词接口（需已加载模型）。

## 2. 语音与向量服务

### POST `/v1/asr`（`ai00-engine asr`，默认 `127.0.0.1:8091`）

请求体：**原始 little-endian f32、16 kHz 单声道 PCM**（`Content-Type: application/octet-stream` 即可）。

可选查询参数：`?language=Chinese` / `English` 等，指定识别语言。

响应：`{"text": "识别结果"}`。健康检查 `GET /health` 返回 `{"status":"ok","model":"..."}`。

```bash
curl --data-binary @speech_16k_mono_f32.pcm \
  "http://127.0.0.1:8091/v1/asr?language=Chinese"
```

后端按模型目录内容自动选择：目录含 TinyASR 语言包（`*.tzf` / `*.tzf.gz`）时走 CPU 的 TinyASR 后端，否则为 Qwen3-ASR；
`AI00_ASR_ENGINE=tinyasr|qwen` 可强制。

#### TinyASR 后端（`POST /v1/asr` 同协议）

- 目录文件：一个或多个语言包 `<lang>.tzf(.gz)`（如 `zh.tzf.gz`、`en-es-it-pt.tzf.gz`，按需加载、最近使用的常驻），必需
  `silero_vad.onnx(.gz)`，可选 `tinylid.bin(.gz)`（语种识别）与 `tinypar.tpar(.gz)`（段落 / 换行）；`.gz` 加载时自动解压。
  `--model FILE` 可指定单个语言包覆盖目录内全部包。
- `language` 可给语言代码（`en`、`zh-Hans`、`yue`、`sr_latn`）、常见英文名（`English`、`Chinese`、`Cantonese`、`Japanese`…）
  或 BCP-47 标签（`zh-CN`、`pt-BR`，按基础语种匹配）；省略时由 tinylid 在已装语言包里自动识别。未装 tinylid 时仅单语种
  模型可自动确定语言，否则返回 500 并列出可用语言。
- `GET /health` 返回 `{"status":"ok","model":"zh","engine":"tinyasr","languages":["zh-Hans","zh-Hant"]}`（多包时 `model` 为
  目录内包名以 `+` 连接）。
- 恒为 CPU（忽略 `--gpu` / `--ctx`）；`AI00_TINYASR_THREADS`（默认所有逻辑核）与 `AI00_TINYASR_BEAM`（默认 4，1 为贪婪最快）可调。

### POST `/v1/tts`（`ai00-engine tts`，默认 `127.0.0.1:8092`）

分步入门、示例脚本与排错见 [TTS 语音合成教程](TTS.md)。请求 JSON：

```json
{
  "text": "你好，欢迎使用 Ai00-X Engine。",
  "instruct": "用温和、清晰的语气朗读",
  "voice": {
    "ref_text": "参考音频的文本（可选）",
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

- 必填：`text`；`instruct` 为可选风格/语气指令；`voice` 可传预置说话人数据（`speaker_embedding` 至少 2048 个 float，`audio_codes` 用于参考音频克隆）。
- 采样可选：`seed`、`sub_seed`、`temperature`、`top_k`、`top_p`、`min_p`、`repeat_penalty`、`frequency_penalty`、`presence_penalty`、`penalty_last_n`。
- 响应：**原始 little-endian f32、24 kHz 单声道 PCM**（`Content-Type: application/octet-stream`，响应头 `X-Sample-Rate: 24000`）。
- `stream=true` 时使用 `Transfer-Encoding: chunked` 按句/块边生成边返回，适合低延迟播放。

<a id="mili-tts-后端"></a>

#### mili-tts 后端（中英双语 + 独立中文音色，CPU）

`<model-dir>/mili/` 存在 trunk GGUF 或独立音色 GGUF 时 `tts` 自动切到 [mili-tts](https://github.com/kevinzhow/mili-tts)（前端与阅读器 v0.3.3，运行时 GGUF 与 v0.3.1 相同，24 kHz）；`AI00_TTS_ENGINE=mili|qwen` 可强制后端。目录内容（均为 Apache-2.0）：

| 文件 | 大小 | SHA-256（kevinzhow/mili-tts @ v0.3.3，与 v0.3.1 相同） |
|---|---|---|
| `mili-tts-zh-en-v0.3.0-trunk-pn1p0-q8_0.gguf`（双语冻结主干） | 5,067,648 | `7d906c8c849f80d1bec8a5b61e368c3bcbd0ac3d2d1cdcf8dfcf5fe550d3b5a6` |
| `mili-tts-zh-en-v0.3.0-suqing-pn1p0-q8_0.film.gguf`（FiLM 音色） | 128,992 | `0bda8bbb64a0ef5a8d24eca13f08332145273f5da3faa57625a42e9263547c08` |
| `mili-tts-zh-en-v0.3.0-linxi-pn1p0-q8_0.film.gguf`（FiLM 音色） | 128,992 | `7165b0314f631c36df56e6b89367e212087c939e13638d444d749d0fd1bae85b` |
| `mili-tts-zh-en-v0.3.0-luchuan-pn1p0-q8_0.film.gguf`（FiLM 音色） | 128,992 | `6e58988e787758a763e47332b47d80ca2c78d8492eabbaed4d6e4835bc118df6` |
| `mili-yomi-zh-q8_0.gguf`（可选，多音字/停顿模型） | 3,003,648 | `3b0047ca00e52fbb7b19c74f8d8ccabff23720aa92dfbd1479df695614a54003` |

- 音色两类：
  - **双语 FiLM 音色**（`*.film.gguf`）：挂在双语主干上，支持中文 / 英文 / 中英混读（`zh-en-l1-1`，111 符号，9 音高/重音）；id 取 `film.voice_name`（`suqing` 苏晴 / `linxi` 林溪 / `luchuan` 陆川）。v0.3.3 起可用 `mili-tts-zh train-film` + `export-film-gguf` 在冻结主干上训练新的 126 KiB `.film.gguf`（中/英/混读均可），放入本目录即自动注册为新音色。
  - **独立中文音色**（`zh-l1-1` 单音色 GGUF，如 `mili-tts-zh-suqing-q8_0.gguf` 或 `mili-tts-zh add-voice` / `train`+`export-gguf` 产物）：无 trunk 也能用；文件 `voices` 表里每个音色都注册为独立音色（仅中文），与同名 FiLM 音色冲突时 id 自动加 `-zh` 后缀（如 `suqing-zh`，名称「苏晴（独立）」）。
- 请求字段：`text`；`speaker` 为音色 id 或名称；未知音色（含旧 `female_youth/0024` 等 preset 音色 id）回退默认音色（优先 `suqing`）。可选 `speed`（在语言默认语速上乘 `zh=0.98/en=0.92/cs=0.95`）、`pitch`（半音）、`seed`（默认 0）、`stream`。`instruct` 与 Qwen 采样字段忽略。
- 响应同样为原始 little-endian f32 24 kHz 单声道 PCM；`stream=true` 每句一个 chunk。
- `GET /health` 返回 `{"status":"ok","engine":"mili","model":"mili-tts","sample_rate":24000,"voices":[...]}`；`GET /v1/voices` 返回 `{"voices":[{"id","name","license","default","film","standalone"}]}`。
- `GET /`（或 `/ui`）：内置音色试听页（单文件、同源调用 `/health` `/v1/voices` `/v1/tts`，支持搜索/分类、预置试听文本、播放与错误提示）。
- 新增音色：把 `.film.gguf` 或独立 `zh-l1-1` 单音色 GGUF 放进 `<model-dir>/mili/`，重启 `tts` 即出现在 `/v1/voices`，无需改代码。

### POST `/v1/embeddings`（`ai00-engine embed`，默认 `127.0.0.1:8093`）

OpenAI 形状的向量接口。`input` 可以是：

- 字符串：`{"input": "文本"}`；
- 多模态对象：`{"input": {"prompt_string": "...<__media__>...", "multimodal_data": ["图片base64或路径", "..."]}}`（媒体占位符可由 `--marker` 或 `LLAMA_MEDIA_MARKER` 指定，默认 `__media__`）。

响应：`{"object":"list","data":[{"object":"embedding","index":0,"embedding":[...]}],"model":"..."}`。

## 3. Console 管理接口（`serve`，默认 `127.0.0.1:8080`）

### 引擎与状态

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/engine` | 返回引擎名/版本、模型目录、模型数量、已加载模型路径、后端/GPU/并发/ctx/设备、可执行文件路径、端点列表 |
| GET | `/api/stats` | 运行态（`loading` / `unloaded` / `busy` / `model`）、显存 VRAM、内存/CPU、最近请求吞吐 `recent`、累计统计 |

### 模型列表与管理

| 方法 | 路径 | 请求 / 响应 |
|---|---|---|
| GET | `/api/models` | 返回 `{"dir": "...", "models": [{"id","bytes","image","calibrations","loaded","unloaded"}], "options": {...}}`；列表含模型目录、Hugging Face / llama.cpp 缓存与外部路径 |
| POST | `/api/load` | 启动加载并等待完成。请求：`{"model": "<id>", "options": {...}}` 或 `{"path": "D:\\models\\x.gguf", "options": {...}}`；`options` 可含 `ctx`、`kv`、`parallel`、`cache_ram`、`vram_margin`、`mtp`、`chunk`、`mmproj`、`ple`、`threads`、`device`、`auto_unload`；`"calibrate": true` 可先校准。404：模型不在目录；400：参数/路径错误 |
| POST | `/api/unload` | 卸载当前模型（释放显存）；body 可为 `{}` 或 `{"model": "..."}`（忽略模型名） |
| POST | `/api/models/delete` | 请求：`{"model": "mradermacher/rwkv7-0.1B-g1.Q4_K_M.gguf"}`（仅模型目录内相对 `.gguf` 路径）。成功：`{"ok": true, "removed": "...", "freed_bytes": 132550000}`；错误：400（绝对路径 / `..` / 非 `.gguf` / 越出模型目录）、404（不存在）、409（`该模型正在运行，请先卸载后再删除`）。删除成功后自动清理空仓库子目录 |

### 模型库（精选目录 + 自定义收藏）

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/library` | 返回 `{"kind":"llm","kind_name","kind_name_en","sections":[{id,name,name_en,description,description_en}],"updated","title","description","entries":[{id,name,repo,provider,family,params,quant,quants?,moe?,official?,section,tags,description,custom?}],"custom_count","dir","hf_endpoint"}`；内置条目按 `section`（`rwkv` / `embedding` / `moe` / `llm`）分组并保持 RWKV-7 G1 全系列优先顺序，`quants` 列出一个仓库可用的全部量化（推荐量化在 `quant`），自定义条目在后并带 `"custom": true` |
| POST | `/api/library` | 收藏 Hugging Face 仓库：`{"repo": "owner/name", "name"?: "...", "provider"?: "...", "family"?: "...", "params"?: "...", "quant"?: "Q4_K_M", "tags"?: [...], "description"?: "..."}`；保存到模型目录 `ai00-library.json`（已存在则更新） |
| POST | `/api/library/remove` | 移除自定义仓库：`{"repo": "owner/name"}` → `{"ok": true, "removed": 1, "entries": [...]}` |

### 下载管理

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/hf/files` | 查询仓库 `.gguf` 文件：`{"repo": "owner/name", "prefix"?: "llm/Qwen3.8-27B/"}`（可选 `prefix` 只列某子目录，用于多模型官方仓库；支持完整链接 / `hf-mirror.com`）。响应含 `files: [{"file": "llm/Qwen3.8-27B/Qwen3.8-27B-UD-Q4_K_M.gguf", "bytes": 1653...}]`，分片不完整时带 `incomplete` 标记；上游失败返回 502 |
| POST | `/api/download` | 开始下载：`{"repo": "owner/name", "file": "文件名.gguf"}`。分片模型自动整组下载；已在下载返回 409；成功返回 202 与进度对象 |
| GET | `/api/download` | 当前/最近一次下载进度：`{"repo","file","done","total","running","cancel","error"}` |
| POST | `/api/download/cancel` | 请求取消当前下载；保留 `.part` 文件供续传，`cancel: true` |

下载文件落盘到 `模型目录/{repo}/{file}`，完成后自动出现在 `/api/models` 的已下载列表中。

## 3.1 语音模型库与 ASR/TTS 演示代理

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/audio/library` | Ai00-X 官方语音模型库（`library/audio.json`）：返回 `kind:"voice"`、`kind_name`、`kind_name_en`、`sections`（`asr` / `tts`）与 `entries[]`（含 `kind=asr|tts`、`section`、`official`（官方条目为 `true`，第三方上游如 `TelegramMessenger/TinyASR` 为 `false`）、`quant`、`files[]`、`size`、`vram_gb`、`ram_gb`、`install_dir`、`installed`、`present_bytes`、`model_dir`）及 `repo`、`hf_endpoint` |
| POST | `/api/audio/install` | 安装语音模型：`{"id":"qwen3-tts-1.7b-q4km"}`。按条目 `repo`（默认官方仓库 `cgisky/ai00-x-gguf`，TinyASR 为 `TelegramMessenger/TinyASR`）多文件下载到 `模型目录/<install_dir>`（ASR → `audio/asr/Qwen3-ASR-0.6B` / `audio/asr/TinyASR`，TTS → `audio/tts/Qwen3-TTS-1.7B`；TTS 量化文件平铺，`shared/` 共用资产按 `dest` 映射为 `mtmd/`、`tokenizer/`、`preset_speakers/`）；`archive` 文件（`preset_speakers.zip`，952 音色）下载后自动解压并清理压缩包；返回 202 进度（`kind:"audio"`、`target`、`done`、`total`）；已安装返回 `already_installed:true`；已有下载任务返回 409；取消走 `POST /api/download/cancel`（保留 `.part` 续传） |
| POST | `/api/audio/delete` | 删除已安装语音模型：`{"id":"..."}`；仅删除模型目录内条目目录（外部环境变量目录、运行中的服务返回 409）；返回 `{"ok":true,"removed","freed_bytes"}`，自动清理空父目录 |
| GET | `/api/audio/status` | 返回 `{asr:{...}, tts:{...}}`：`url`、`up`（健康探测）、`managed`（console 启动的子进程）、`installed`、`model_dir`、`entry_id`、`name`、`quant`；同 `kind` 多条（如 Qwen3-ASR 与 TinyASR）时优先已安装条目（多条均已安装按库顺序取先） |
| POST | `/api/audio/start` | 启动语音服务：`{"kind":"asr"|"tts", "gpu":true}`；由 console 用当前可执行文件拉起 `ai00-engine asr/tts`（默认端口 8091 / 8092），等待 `/health` 就绪（最长 240s），返回状态对象；未安装返回 400；`asr` 由引擎按模型目录内容自动选择 Qwen3-ASR 或 TinyASR 后端 |
| POST | `/api/audio/stop` | 停止由 console 启动的语音服务：`{"kind":"asr"|"tts"}`，返回状态对象 |
| GET | `/api/audio/voices` | 读取已安装 TTS 模型目录 `preset_speakers/**.json` 的音色元数据（`id`、`name`、`category`、`description`、`gender`、`age`、`dialect`、`ref_text`、`official`），按 9 个分类顺序排列，最多 1200 条（当前 952 个全量返回）；`index.json` 跳过 |
| POST | `/api/audio/asr[?language=Chinese]` | ASR 演示代理：请求体为原始 16 kHz 单声道 f32le PCM（`Content-Type: application/octet-stream`，最大 64 MiB）；转发到 `AI00_ASR_URL`（默认 `http://127.0.0.1:8091`）的 `/v1/asr`，返回 `{"text":"...","elapsed_ms":N}`；服务不可用返回 503 |
| POST | `/api/audio/tts` | TTS 演示代理：JSON `{"text":"...", "voice_id":"female_youth/0024"?, "instruct":"...", "temperature":0.7, ...}`；后端按 `voice_id` 加载预置音色（默认首个音色，同时兼容官方 `spk_emb` 与桌面 `speaker_embedding` 格式），转发到 `AI00_TTS_URL`（默认 `http://127.0.0.1:8092`）的 `/v1/tts`；成功返回原始 24 kHz 单声道 f32le PCM（`X-Sample-Rate: 24000`、`X-Elapsed-Ms`），服务不可用返回 503 |

语音服务地址/目录可用环境变量覆盖：`AI00_ASR_URL`、`AI00_TTS_URL`、`AI00_ASR_MODEL_DIR`、`AI00_TTS_MODEL_DIR`；
ASR 后端可用 `AI00_ASR_ENGINE=tinyasr|qwen` 强制，TinyASR 线程数 / beam 用 `AI00_TINYASR_THREADS` / `AI00_TINYASR_BEAM`。

## 3.2 RWKV 实验室：一条指令并发生成 N 路

仅当 `serve` 当前加载的是 RWKV-7 GGUF 时可用；模型以共享多槽状态加载（默认 16 槽，`STRATA_RWKV_SLOTS=2..64` 可调），单流对话与实验室共用同一模型实例。

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/rwkv/info` | 返回 `{"ready": bool, "model": "...", "slots": N, "max_ctx": N}`：当前是否 RWKV-7、可并发槽位数与上下文长度 |
| POST | `/api/rwkv/parallel` | 一条原始 Prompt 并发生成 N 路（SSE）。请求 JSON：`{"prompt":"...", "batch_size":8, "max_tokens":4096, "temperature":1.0, "top_p":0.5, "presence_penalty":1.0, "frequency_penalty":0.1, "seed"?: 42}`；`batch_size` 上限为槽位数（≤64），`max_tokens` 1–8192 且受 ctx 限制 |

执行流程：提示词只预填充一次到槽位 0，随后把循环状态复制到其余槽位，每一步为每个未结束流各采样一个 token 并只跑一次批量前向（`slot_step_logits`）。SSE 事件：

- `{"type":"start","batch":N,"prompt_tokens":L,"max_tokens":T,"prefill_ms":...}`
- `{"type":"delta","d":[[slot,"text"],...],"counts":[...],"batch":N,"active":A,"steps":S,"tokens":Total,"tps":X,"elapsed":Sec}`（约每 80ms 或结束时合并推送）
- `{"type":"done","batch":N,"prompt_tokens":L,"tokens":Total,"per_slot":[...],"finish":["stop"|"length",...],"steps":S,"tps":X,"elapsed":Sec,"prefill_ms":...,"aborted":false}`
- 错误：`{"type":"error","message":"..."}`，随后 `data: [DONE]`

客户端断开连接（控制台「停止」）会在数步内中止生成并释放模型；每次实验室运行前后都会重置多槽状态，不影响后续 `/v1/chat/completions`。Console 的「RWKV 实验室」页面按官方 `BlinkDL/RWKV-Gradio-4` 的 HTML 网格形式实时渲染 N 个页面预览与原始输出，并显示聚合 tok/s、活跃/并发、总 tokens、用时与 step 耗时。

### 内嵌文档

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/docs?doc=readme|usage|models|api&lang=zh|en` | 返回 Console「说明文档」页所需的内嵌 Markdown：`{"doc","lang","title","markdown"}`（编译期内嵌 `docs/zh`、`docs/en` 文档）；未知 doc/lang 回退返回 404 / zh |

## 4. 配置与兼容说明

- 服务对 `GET /`（Ai00-X Engine Console）、`GET /chat`（经典聊天工作台）、静态字体 `/fonts/*` 提供内嵌资源，均带 `Cache-Control: no-store`。
- `serve` 的下载、加载、卸载在服务端串行处理；`--parallel N` 控制推理并发槽位数量。
- 多模型路由：`serve --router models.toml` 时，`/v1/chat/completions` 的 `model` 字段填 section 名即可按需切换加载模型。
