[简体中文](USAGE.md) · [English](../en/USAGE.md) · [文档索引](../../README.md)

[总览](README.md) · [模型与模型库](MODELS.md) · [HTTP API](API.md) · [致谢](THANKS.md)

# 使用文档

`ai00-engine` 的命令、常用参数与接口速查。安装与特性介绍见 [README](README.md)；逐项完整参数（含全部环境变量）见 [English USAGE · 完整参数参考](../en/USAGE.md)，也可直接运行 `ai00-engine <命令> --help`。

## 命令一览

| 命令 | 作用 |
|---|---|
| （无参数） | 启动本地服务 `http://127.0.0.1:8080` 并打开 Web Console（默认 GPU，无可用 GPU 时回退 CPU） |
| `serve` | OpenAI / Anthropic 兼容服务 + Web Console |
| `chat` | 终端对话 |
| `asr` | Qwen3-ASR 语音识别服务（`POST /v1/asr`） |
| `tts` | 语音合成服务（`POST /v1/tts`）：`<model-dir>/mili` 有 trunk GGUF 时自动走 mili-tts（中英双语、CPU），否则走 Qwen3-TTS |
| `embed` | EmbeddingGemma 2 + Gemma4V 向量 / 多模态嵌入服务 |
| `bench-rwkv` | RWKV-7 批量并发解码吞吐基准（与单流一致性校验） |
| `features` / `hidden` | RWKV-7 均值隐藏特征批量提取 / HTTP 特征服务（JEV） |
| `bench` | 通用模型速度测试（prefill / decode） |
| `calibrate` | 测量本机最优配置（chunk / MTP / 线程 / 设备切分等） |
| `info` / `check` / `perplexity` / `score` | 模型信息与质量评估 |
| `interface` | 交互式向导，生成并执行命令 |
| `stats` | 查看 `serve` 累计的请求与 token 统计 |

失败时打印 `error: ...` 并以状态码 1 退出；`NO_COLOR=1` 可关闭彩色输出。

## 常用示例

```bash
# 启动服务并加载模型
ai00-engine serve --model D:\models\qwen3.8-27b.gguf --gpu --open

# 指定模型目录、并发槽位与上下文
ai00-engine serve --models-dir D:\models --parallel 4 --ctx 32768 --gpu --addr 0.0.0.0:8080

# 多模型路由（TOML 中按 section 配置多个模型，按请求 model 字段切换）
ai00-engine serve --router models.toml --default-model qwen4 --gpu

# ASR / TTS
ai00-engine asr --model-dir D:\models\asr --gpu --addr 127.0.0.1:8091
ai00-engine tts --model-dir D:\models\tts --quant q4_k_m --gpu --addr 127.0.0.1:8092
# TTS 自动识别：D:\models\tts\mili\ 下放 trunk GGUF + *.film.gguf 音色（+ 可选 yomi）时走 mili-tts（CPU，忽略 --gpu/--quant）
ai00-engine tts --model-dir D:\models\tts --addr 127.0.0.1:8092
# 启动后浏览器打开 http://127.0.0.1:8092/ 即内置音色试听页（列出 /v1/voices 全部音色，点击试听）

# RWKV-7 基准 / 特征
ai00-engine bench-rwkv --model D:\models\rwkv7-2.9b.gguf --batch 1,8,32,64,128,256 --steps 12 --reps 2 --check 4
ai00-engine features --model D:\models\router-0.1B.gguf --data prompts.jsonl --out features.jsonl
ai00-engine hidden --model D:\models\router-0.1B.gguf --addr 127.0.0.1:8094

# 校准与测速
ai00-engine calibrate --model D:\models\qwen4-35b-a3b.gguf --gpu
ai00-engine bench --model D:\models\qwen4-35b-a3b.gguf --gpu --pp 512,4096 --tg 128
```

## 其它子命令说明

| 命令 | 说明 |
|---|---|
| `chat --model M` | 终端对话；`-n` 限制回复长度（默认 2048），支持系统提示词/模板等由 `--help` 查看 |
| `generate --model M --prompt TEXT` | 单次生成 `-n` 个 token（默认 32）；`--prompt -` 从 stdin 读取 |
| `info --model M` | 打印 GGUF 元数据、架构、层数、上下文与分词器信息 |
| `check --model M` | 校验 GGUF 文件（分片完整性、架构/分词器可加载性） |
| `perplexity` / `score` | 质量评估（困惑度 / 打分），用于量化档位对比 |
| `calibrate --model M` | 测量本机最优运行配置并写入校准结果；`calibrate spec` 可做任务化推测解码扫描；多卡可自动测切分比例 |
| `bench --model M` | 通用速度测试；`--pp 512,4096` 测 prefill，`--tg 128` 测 decode，`--reps 3` 重复次数；`--json-out` 可输出 JSON 报告 |
| `interface` | 交互式向导：选模型/模式/GPU/上下文，生成并执行命令 |
| `stats` | 打印 `serve` 跨运行累计的请求/token 统计（`usage.json`） |
| `update` | 已禁用（引擎随 Ai00-X 客户端分发更新，不访问 GitHub） |

提示：

- `--preset FILE` 可从 TOML 读取一组参数；命令行显式给出的参数优先。
- `--router FILE` 的多模型配置中，每个 `[name]` section 可单独覆盖模型路径与参数，适合同时部署 MoE 主模型 + RWKV router。
- 大多数模型相关命令都支持 `--gpu`（CUDA → Vulkan 回退）与 `--ctx N`、`--kv q8|f16` 等上下文选项。

## 关键参数

### `serve`

| 参数 | 说明 |
|---|---|
| `--model PATH` | 启动时加载的 GGUF 模型 |
| `--models-dir DIR` | 模型目录（默认 `%LOCALAPPDATA%\ai00_engine\models` / `~/.local/share/ai00_engine/models`） |
| `--router FILE` | 多模型配置文件（TOML，按 section 配置模型与独立参数，按请求 `model` 切换） |
| `--default-model NAME` | `--router` 下启动时预加载的 section 名 |
| `--addr HOST:PORT` | 监听地址，默认 `127.0.0.1:8080` |
| `--open` | 启动后在浏览器打开 Console |
| `--gpu` | 启用 GPU 后端（CUDA → Vulkan 回退；无 GPU 时回退 CPU） |
| `--parallel N` | 并发槽位（batched decode slots） |
| `--ctx N` | 上下文长度；`--kv` 指定 KV 缓存量化（如 `q8` / `f16`） |
| `--api-key KEY` | 要求 `Authorization: Bearer <key>`（默认读 `STRATA_API_KEY`） |
| `--mcp FILE` | 聊天页可调用的 MCP 服务器配置（默认 `$STRATA_MCP` 或模型目录旁 `mcp.json`） |
| `--preset FILE` | 从 TOML 预设加载参数（命令行显式参数优先） |

### `asr` / `tts`

| 命令 | 关键参数 |
|---|---|
| `asr` | `--model-dir`（必需）、`--model`、`--mmproj`、`--addr`（默认 `127.0.0.1:8091`）、`--gpu`、`--ctx`（默认 4096） |
| `tts` | `--model-dir`（必需）、`--quant`（默认 `q4_k_m`，仅 Qwen3-TTS）、`--addr`（默认 `127.0.0.1:8092`）、`--gpu`（仅 Qwen3-TTS；mili-tts 恒为 CPU）、`--ctx`（默认 8192）。`AI00_TTS_ENGINE=mili\|qwen` 可强制后端，默认按 `<model-dir>/mili` 是否有 trunk GGUF 自动选择 |

### `bench-rwkv`

| 参数 | 说明 |
|---|---|
| `--model PATH` | RWKV-7 GGUF 模型 |
| `--batch LIST` | 并发序列数（逗号分隔，最大 256，默认 `1,8,32,64,128,256`） |
| `--steps N` | 每一步 token 数，默认 32 |
| `--reps N` | 重复次数，默认 2 |
| `--check N` | 参与单流一致性校验的步数，默认 4 |

### `features` / `hidden`

- `features`：读取 JSONL `{"text": ...}`（`--data` 或 `$DATA`），写出 `{"idx","hidden"}` JSONL（`--out` 或 `$OUT`），模型取 `--model` 或 `$MODEL_PATH`。
- `hidden`：`POST /v1/hidden {prompt, max_tokens}` → `{hidden: [...], tokens: N}`。

## HTTP 接口

### 推理与对话（默认 `127.0.0.1:8080`）

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 健康检查 |
| GET | `/v1/models` | OpenAI 风格模型列表 |
| POST | `/v1/chat/completions` | OpenAI 兼容聊天补全（支持 `stream`） |
| POST | `/v1/messages` | Anthropic 形状消息接口 |
| POST | `/tokenize` / `/detokenize` | 分词 / 反分词 |
| GET | `/slots` | 只读槽位状态 |

### 语音 / 向量

| 方法 | 路径 | 服务 | 说明 |
|---|---|---|---|
| POST | `/v1/asr` | `asr` | 原始 f32le、16 kHz 单声道 PCM → `{"text": ...}` |
| POST | `/v1/tts` | `tts` | JSON 请求 → f32le 24 kHz 单声道 PCM；`stream=true` 分块流式（Qwen3-TTS 或 mili-tts） |
| GET | `/v1/voices` | `tts` | mili-tts 音色列表（`*.film.gguf` 与独立 `zh-l1-1` 音色的 id / 名称 / 许可 / 默认 / 类型标记） |
| POST | `/v1/embeddings` | `embed` | OpenAI 形状；输入可为字符串或 `{prompt_string, multimodal_data}` |

### Console 管理接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/engine` | 引擎名/版本、模型目录、已加载模型、后端/GPU/并发/ctx、可执行文件、端点 |
| GET | `/api/stats` | 运行态、显存/内存/CPU、最近吞吐 |
| GET | `/api/models` | 本机模型列表（模型目录 + HF/llama.cpp 缓存 + 外部路径）与默认选项 |
| POST | `/api/load` | `{"model": id}` 或 `{"path": "..."}` 加载/切换模型 |
| POST | `/api/unload` | 卸载当前模型 |
| POST | `/api/models/delete` | 删除模型目录内已下载 GGUF（相对 `.gguf` 路径；运行中返回 409；自动清理空仓库子目录） |
| GET | `/api/library` | 模型库（内置 `library/gguf.json` + 自定义 `ai00-library.json`）与当前 `HF_ENDPOINT` |
| POST | `/api/library` | 收藏自定义 Hugging Face 仓库到模型库 |
| POST | `/api/library/remove` | 移除自定义仓库 |
| POST | `/api/hf/files` | 查询 Hugging Face 仓库的 `.gguf` 文件列表 |
| POST | `/api/download` | 开始下载 `{"repo","file"}`；分片自动整组下载 |
| GET | `/api/download` | 当前/最近下载进度（`done/total/running/error`） |
| POST | `/api/download/cancel` | 取消下载（保留 `.part` 供续传） |

## 环境变量（常用）

| 变量 | 说明 |
|---|---|
| `HF_ENDPOINT` | Hugging Face 端点，默认 `https://huggingface.co`；国内可设 `https://hf-mirror.com` |
| `HF_TOKEN` | Hugging Face 访问令牌（受限/私有仓库） |
| `STRATA_API_KEY` | `--api-key` 的默认值 |
| `STRATA_MCP` | `--mcp` 的默认值 |
| `NO_COLOR` | 设为 `1` 关闭彩色输出 |
| `AI00_ENGINE_EXE` | 桌面客户端定位引擎可执行文件的覆盖变量 |
| `AI00_ASR_URL` / `AI00_TTS_URL` | Console 语音演示页代理访问的 ASR / TTS 服务地址（默认 `http://127.0.0.1:8091` / `8092`） |
| `AI00_ASR_MODEL_DIR` / `AI00_TTS_MODEL_DIR` | 覆盖 ASR / TTS 模型目录（用于复用已有本地模型，不参与 Console 删除管理） |

其它调优/调试环境变量见 [English USAGE · Environment](../en/USAGE.md) 与源码。

## 模型库与已下载管理

- 内置目录：[`library/gguf.json`](../../library/gguf.json)，按分类分组：**RWKV-7 G1d / G1n 全系列优先**（0.1B / 0.4B 为 G1d，1.5B / 2.9B / 7.2B / 13.3B 为 G1n，各含 `Q4_K_M` / `Q8_0`，7.2B / 13.3B 另含 `Q6_K`）→ **向量模型**（EmbeddingGemma 2）→ **MoE 专家模型**（Qwen4 35B-A3B、DeepSeek-V4.1-Flash-1214、GLM-5.3-Flash、Gemma 4 26B-A4B IT、MiniCPM5 15B-A2.5B）→ 其他大模型（Qwen3.8-Flash-Next）。
- 自定义仓库保存在模型目录下的 `ai00-library.json`，升级引擎不覆盖。
- 下载文件保存为 `模型目录/{repo}/{file}`；已下载管理可加载、卸载、搜索与删除。
- Console 单页内嵌在二进制（`src/web/console.html`），暗/浅色主题由浏览器本地存储记忆。
