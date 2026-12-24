[简体中文](README.md) · [English](../en/README.md) · [返回文档索引](../../README.md)

[使用文档](USAGE.md) · [模型与模型库](MODELS.md) · [HTTP API](API.md) · [致谢](THANKS.md)

# Ai00-X Engine

**Ai00-X Engine**（仓库 `ai00-x-engine`）是 Ai00-X 自研的纯 Rust GGUF 推理引擎：原生支持 **RWKV-7**、**MoE 专家模型**、**ASR 语音识别 / TTS 语音合成**，以**推理速度**为核心卖点，内置现代化 Web 管理/测试台与 OpenAI 兼容 HTTP 服务，同时作为可复用的 Rust 库提供给桌面客户端与其它工程集成。

- 仓库：<https://github.com/cgisky1980/ai00-x-engine>
- 许可：Apache-2.0 OR MIT（见 [LICENSE-APACHE](../../LICENSE-APACHE)、[LICENSE-MIT](../../LICENSE-MIT)）
- 形态：单个可执行文件 `ai00-engine`（`cargo build --release`），无 C++ 构建步骤，Web 控制台与字体全部内嵌

---

## 核心特性

### 1. 推理速度是核心竞争力

全链路围绕单流延迟与多并发吞吐做优化，同一份可执行文件覆盖单机推理到多槽并发服务：

- **RWKV-7 批量解码走 int8 Tensor Core IMMA**：Q8_0 与 Q4_K / Q5_K / Q6_K 批量解码全部使用 `mma.m8n8k16.s8`（sm_75+）张量核心内核，K-quant 直接读取 GGUF 原始字节，配合位并行解包 staging，高并发吞吐比旧 f16 路径提升 **+46% ~ +98%**。
- **F16 权重零转换直算**：避免 F16→F32 全量展开，融合 r/k/v 与低秩投影，减少显存占用与访存带宽。
- **多槽并发并行解码**：`--parallel N` 提供 batched decode slots，单模型多请求并行聚合吞吐。
- **MoE 专家调度**：专家缓存、CPU/GPU 混合专家放置、固定专家预算、多卡按显存比例切分（`calibrate` 实测本机最优配置）。
- **多种后端**：CUDA（NVRTC 运行时编译内核，首次运行缓存 cubin，无需装 CUDA 编译链）、Vulkan、HIP，以及 CPU 回退。

**实测参考**（RTX 2080 Ti，同机对比；绝对吞吐随硬件、模型与负载变化）：

| 模型 | 精度 | 单流 Decode | B=64 | B=128 | B=256（聚合） |
|---|---|---:|---:|---:|---:|
| RWKV-7 2.9B (G1M) | Q4_K_M | 148 tok/s | 1,949 tok/s | 2,235 tok/s | **3,122 tok/s** |
| RWKV-7 2.9B (G1M) | Q6_K | 135 tok/s | 2,027 tok/s | 2,593 tok/s | **2,849 tok/s** |
| RWKV-7 2.9B (G1M) | Q8_0 | 119 tok/s | 2,380 tok/s | 3,048 tok/s | **3,371 tok/s** |
| RWKV-7 0.1B (G1) | F16→Q8 | — | 17,678 tok/s | 25,193 tok/s | **33,436 tok/s** |
| RWKV-7 0.1B (G1) | Q8_0 | 787 tok/s | 18,862 tok/s | 26,493 tok/s | **34,199 tok/s** |

（`bench-rwkv --batch 1,8,32,64,128,256 --steps 12 --reps 2 --check 4` 聚合 tok/s；Q4_K_M / Q6_K 经 K-IMMA 优化后 B=256 分别达到同机 Q8_0 的 97% / 96%。单流 chat 场景 3B Q4_K_M 约 134 tok/s，0.1B router 约 850 tok/s。）

### 2. RWKV-7 原生支持

- 直接加载 **RWKV-7 GGUF**（F16 / Q8_0 / Q4_K / Q5_K / Q6_K / Q4_K_M / Q5_K_M 等），CPU 与 CUDA/Vulkan GPU 前向，支持批量并发解码。
- 隐藏特征 / 情绪特征接口：`features` 批量提取 JSONL 特征，`hidden` 启动均值隐藏态 HTTP 服务（JEV 意图路由 / 情绪头下游使用）。
- `bench-rwkv` 批量解码基准（自动与单流 logits 做一致性校验）；Web Console「RWKV 实验室」内置仿官方 RWKV-Gradio-4 的**大并发 HTML 网格**（一条指令并发生成 N 组网页、实时预览与聚合吞吐统计），并可一键生成并复制对应 CLI 命令。
- 高并发隔离与校准：`calibrate` 自动测量本机最优配置；`--router` 支持按请求 `model` 字段切换多模型。

### 3. MoE 专家模型支持

针对 Mixture-of-Experts 模型做了专门的显存与调度优化（专家缓存、CPU/GPU 混合专家放置、固定专家预算、多卡专家缓存切分），已收录并优先推荐的 MoE 模型：

- **Qwen4 35B-A3B**（`unsloth/Qwen4-35B-A3B-GGUF`，MoE 旗舰，35B 总参数 / 3B 激活）
- **DeepSeek-V4.1-Flash-1214**（`unsloth/DeepSeek-V4.1-Flash-1214-GGUF`）
- **GLM-5.3-Flash**（`unsloth/GLM-5.3-Flash-GGUF`）
- **Gemma 4 26B-A4B IT**（`unsloth/gemma-4-26B-A4B-it-GGUF`）
- **MiniCPM5 15B-A2.5B**（`openbmb/MiniCPM5-15B-A2.5B-GGUF`）
- **Mistral 5 Nano（NemoChonk 95B-A7B）**（`unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`，95.2B 总参数 / 6.7B 激活，1M 上下文，low / high / max 推理强度）

同时支持 Qwen3.8-Flash-Next、Qwen3.8-27B 等 Qwen3.8-Flash-Next 及之后的新款模型与 RWKV-7 系列（G1 全系列 0.1B–13.3B）；内置模型库只收录本引擎主要支持、经过验证的仓库。

### 4. ASR / TTS 语音支持

- **ASR 语音识别**：内置 Qwen3-ASR 服务（`ai00-engine asr --model-dir <目录> [--gpu]`），`POST /v1/asr` 接收 16 kHz 单声道 f32le PCM，返回 JSON `{"text": ...}`；支持 Qwen3-ASR-0.6B / 1.7B（Q8_0 / BF16）与配套 mmproj。
- **TTS 语音合成**：内置 Qwen3-TTS 服务（`ai00-engine tts --model-dir <目录> [--quant q4_k_m] [--gpu]`），`POST /v1/tts` 接收 JSON 请求，返回 24 kHz 单声道 f32le PCM；`stream=true` 时按 chunk 流式返回，低延迟播报。
- **多模态 / 向量**：`embed` 提供 EmbeddingGemma 2 + Gemma4V 嵌入服务（OpenAI `/v1/embeddings` 形状，支持 `{prompt_string, multimodal_data}`）；`serve` 支持视觉模型与 `--mmproj` 投影器。

### 5. OpenAI / Anthropic 兼容服务与 Web Console

- **OpenAI 兼容 API**：`POST /v1/chat/completions`（流式/非流式）、`GET /v1/models`、`POST /v1/messages`（Anthropic 形状），支持 `temperature / top_k / top_p / seed`、API Key、MCP 工具调用、前缀缓存（扩展对话只 prefill 新增部分）、`--parallel` 并发槽位、`--router` 多模型路由。
- **Web Console**（`/`）：暗/浅主题、**中 / English 双语切换（i18n）**的现代化控制台 —— 概览（模型/资源/最近吞吐）、模型管理（**大模型库**、**语音模型**、**已下载管理**、按路径加载，每个模型显示推荐显存 / 内存）、**语音识别 ASR 演示页**（上传/录音 → 转写）、**语音合成 TTS 演示页**（官方预置音色、语气指令、试听与导出 WAV）、对话测试（真实调用 `/v1/chat/completions`）、RWKV 实验室、**说明文档页**（内嵌中文/英文 README / USAGE / MODELS / API）、系统与连接。
- **Ai00-X 官方语音库（ASR / TTS）**：Console「模型管理 → 语音模型」一键安装并管理自家语音模型（[`library/audio.json`](../../library/audio.json)，托管于官方仓库 `cgisky/ai00-x-gguf`）：Qwen3-ASR 0.6B Q8_0（约 0.99 GB）与 Qwen3-TTS 1.7B Q4_K_M（约 1.76 GB，含 talker / predictor / assets / shared mtmd 解码器 / tokenizer 与打包为 `preset_speakers.zip` 的 **952 个精选预置音色**）；安装后在演示页一键启动/停止本机语音服务、生成字幕/音频并导出 WAV。
- **GGUF 模型库与下载**：
  - 内置 [library/gguf.json](../../library/gguf.json) 精选目录，按分类分组：**RWKV-7 G1 全系列优先**（0.1B / 0.4B 为 G1d，1.5B / 2.9B / 7.2B / 13.3B 为 G1n，各含 `Q4_K_M` / `Q8_0`，7.2B / 13.3B 另含 `Q6_K`）→ **向量模型**（EmbeddingGemma 2）→ **MoE 专家模型** → 其他大模型；支持搜索、按「全部 / 官方 / MoE / 来源」筛选、推荐量化（`UD-Q4_K_M` / `UD-Q4_K_XL` / `Q4_K_M`）优先排序。
  - 输入 Hugging Face `owner/name` 或链接即可查询 `.gguf` 文件并下载，显示进度 / 大小 / 速度，可取消，分片模型自动整组下载；支持 `HF_ENDPOINT` 镜像（例如 `https://hf-mirror.com`）。
  - **已下载管理**：搜索、容量统计、加载/卸载模型，对模型目录内已下载的 GGUF 一键删除（`POST /api/models/delete`，运行中的模型需先卸载，删除后自动清理空仓库子目录）。
  - 可“收藏到模型库”维护自己的仓库（保存于模型目录 `ai00-library.json`，升级不覆盖）。
- 经典完整聊天工作台保留在 `/chat`。

### 6. 可复用的 Rust 库

同一仓库同时产出库 crate `ai00_engine`（包名 `ai00-engine`），可直接被桌面客户端或其它 Rust 工程引用：

```toml
[dependencies]
ai00-engine = { path = "path/to/ai00-x-engine" }
# 或
# ai00-engine = { git = "https://github.com/cgisky1980/ai00-x-engine" }
```

```rust
use ai00_engine::backend::check_devices;

fn main() {
    check_devices(None, &[0]).unwrap();
    // 公开模块：gguf / tokenizer / model / rwkv7 / gpu_model / quant / sampling /
    // chat / serve / chats / vision / audio / embed 等，见 src/lib.rs。
}
```

> 不发布 crates.io（`publish = false`）；桌面客户端通过工作区相对路径或 `AI00_ENGINE_EXE` 环境变量定位引擎可执行文件。

---

## 快速开始

要求 Rust 2024 edition（`rust-version = "1.95"`）；Windows 需要 Visual Studio C++ Build Tools。

```bash
cargo build --release
# 产物：target/release/ai00-engine（Windows 为 ai00-engine.exe）
```

CUDA 后端依赖 NVIDIA 驱动自带的 NVRTC；无 NVRTC 时 `--gpu` 回退 Vulkan。首次运行编译内核并缓存。

```bash
# 无参数：启动本地服务（127.0.0.1:8080）并打开 Web Console
ai00-engine

# 指定模型启动 OpenAI 兼容服务并打开 Console
ai00-engine serve --model path/to/model.gguf --gpu --open

# 指定模型目录与多模型路由配置
ai00-engine serve --models-dir D:\models --router models.toml --gpu

# 语音服务
ai00-engine asr --model-dir D:\models\asr --gpu --addr 127.0.0.1:8091
ai00-engine tts --model-dir D:\models\tts --quant q4_k_m --gpu --addr 127.0.0.1:8092

# RWKV-7 批量解码基准 / 特征提取 / 隐藏态服务
ai00-engine bench-rwkv --model path/to/rwkv7.gguf --batch 1,8,32,64,128,256 --steps 12 --reps 2 --check 4
ai00-engine features --model path/to/rwkv7.gguf --data prompts.jsonl --out features.jsonl
ai00-engine hidden --model path/to/rwkv7.gguf --addr 127.0.0.1:8094

# 其它：chat / info / bench / calibrate / perplexity / score / embed / tokenize 等
ai00-engine --help
```

### 常用子命令

| 命令 | 作用 |
|---|---|
| `serve` | OpenAI / Anthropic 兼容服务 + Web Console（默认 `127.0.0.1:8080`） |
| `chat` | 终端对话 |
| `asr` | Qwen3-ASR 语音识别服务（`POST /v1/asr`） |
| `tts` | Qwen3-TTS 语音合成服务（`POST /v1/tts`） |
| `embed` | EmbeddingGemma 2 + Gemma4V 向量 / 多模态嵌入服务 |
| `bench-rwkv` | RWKV-7 批量并发解码吞吐基准与一致性校验 |
| `features` / `hidden` | RWKV-7 均值隐藏特征提取 / HTTP 特征服务（JEV） |
| `bench` / `calibrate` | 通用速度基准 / 本机最优配置校准 |
| `info` / `check` / `perplexity` / `score` | 模型信息与质量评估工具 |
| `interface` | 交互式向导，生成并执行命令 |

常用命令与关键参数见 [使用文档 USAGE.md](USAGE.md)；模型支持与量化选择见 [模型与模型库 MODELS.md](MODELS.md)；完整接口格式见 [HTTP API](API.md)；更细的逐项参数可参考 [English USAGE](../en/USAGE.md)；`ai00-engine <命令> --help` 可查看每个命令的选项。

### GGUF 模型库与下载

- Console「模型管理」按类型分为 **大模型库**、**语音模型** 与 **已下载管理** 三个标签（后续可扩展图像 / 视频等类型）；中文 / English 界面可随时切换（i18n）。
- **大模型库**（[`library/gguf.json`](../../library/gguf.json)）：按分类分组展示，**RWKV-7 G1 全系列优先**（0.1B / 0.4B 为 G1d，1.5B / 2.9B / 7.2B / 13.3B 为 G1n，每个尺寸提供 `Q4_K_M` / `Q8_0`，7.2B / 13.3B 另含 `Q6_K`，0.1B / 0.4B 自维护于 `cgisky/ai00-x-gguf` · `rwkv-g1-gguf/`，1.5B–13.3B 取自官方合集 `shoumenchougou/rwkv7-gxx-gguf` 的 G1n 仓库），其后 **向量模型**（EmbeddingGemma 2）、**MoE 专家模型**（Qwen4、DeepSeek-V4.1-Flash、GLM-5.3-Flash、Gemma 4、MiniCPM5）与其他大模型（Qwen3.8-Flash-Next）；支持搜索、按「全部 / 官方 / MoE / 来源」筛选与推荐量化优先排序；每张卡片显示 **官方 / MoE 徽标**、全部可用量化、**推荐显存 / 内存** 与硬件备注。
- **语音模型**（[`library/audio.json`](../../library/audio.json)）：官方维护的语音模型库，标签内按 **语音识别 ASR** / **语音合成 TTS** 分区展示；Ai00-X 官方语音库（`cgisky/ai00-x-gguf`）管理 Qwen3-ASR / Qwen3-TTS 与 952 个精选音色（zip 打包），支持下载进度/取消、重新安装与删除，安装后可在 ASR / TTS 演示页直接使用。
- **下载模型**：输入 Hugging Face `owner/name` 或链接查询并下载；分片模型自动整组下载；国内网络可启动前设置 `HF_ENDPOINT=https://hf-mirror.com`。
- **已下载管理**：展示模型目录、数量与总大小，支持搜索、加载/卸载、按路径加载与删除（`POST /api/models/delete`）。
- **维护自己的 GGUF 库**：内置目录在 `library/gguf.json`（`id / name / repo / provider / family / params / quant / quants / moe / tags / description`）；“收藏到模型库”的自定义仓库保存在模型目录 `ai00-library.json`。

### 主要 API 端点

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | Ai00-X Engine Web Console |
| GET | `/chat` | 经典聊天工作台 |
| GET | `/health` | 健康检查 |
| GET/POST | `/v1/chat/completions` | OpenAI 兼容聊天补全（支持 stream） |
| POST | `/v1/messages` | Anthropic 形状消息接口 |
| GET | `/v1/models` | 模型列表 |
| POST | `/v1/asr` | 语音识别（f32le 16 kHz 单声道 PCM → 文本） |
| POST | `/v1/tts` | 语音合成（JSON → f32le 24 kHz 单声道 PCM，可流式） |
| GET | `/api/engine` | 引擎状态、模型目录、后端与端点信息 |
| GET/POST | `/api/library` | 模型库列表 / 收藏自定义仓库 |
| POST | `/api/library/remove` | 移除自定义仓库 |
| POST | `/api/hf/files` | 查询 Hugging Face 仓库的 GGUF 文件 |
| POST | `/api/download` / `/api/download/cancel` | 下载模型 / 取消下载；GET `/api/download` 查询进度 |
| GET | `/api/models` | 本机模型列表与默认选项 |
| POST | `/api/load` / `/api/unload` | 加载或切换模型 / 卸载当前模型 |
| POST | `/api/models/delete` | 删除模型目录内已下载的 GGUF（运行中需先卸载） |
| GET | `/api/audio/library` · `POST /api/audio/install` · `POST /api/audio/delete` | 官方语音模型库、安装/删除 ASR / TTS 模型 |
| GET/POST | `/api/audio/status` · `/api/audio/start` · `/api/audio/stop` · `/api/audio/voices` · `/api/audio/asr` · `/api/audio/tts` | 语音服务状态/启停、预置音色列表、ASR/TTS 演示代理 |
| GET | `/api/docs` | 内嵌说明文档（Markdown，zh/en） |
| GET | `/api/stats` | 运行状态、显存/内存、最近吞吐 |

---

## 目录结构

```
src/
  lib.rs               Rust 库入口（所有公开模块）
  main.rs              独立 CLI（ai00-engine）
  model.rs             GGUF 模型前向与 KV/状态管理
  rwkv7/               RWKV-7 加载、CPU/GPU 前向、批量解码、隐藏特征/情绪特征接口
  deepseek/ glm/ gemma4/ ...   MoE 与各模型族实现、专家缓存
  audio/               语音模块（Qwen3-ASR / Qwen3-TTS / code2wav）
  vision/ embed.rs     视觉投影与嵌入
  cuda/ vulkan/ hip/   后端实现（CUDA kernels 内嵌在 kernels.cu，运行时 NVRTC 编译）
  quant/               GGUF 量化类型与反量化
  serve.rs chat.rs     OpenAI 兼容服务与聊天模板
  hf.rs                模型下载（支持 HF_ENDPOINT 镜像）
  web/console.html     内嵌 Web Console（单页，无框架，暗/浅主题）
  web/index.html       经典聊天工作台（内嵌）
  web/fonts/           Geist / Geist Mono 自托管字体（SIL OFL 1.1）
library/gguf.json      内置 GGUF 模型库目录（含每模型推荐显存/内存）
library/audio.json     内置 Ai00-X 官方语音模型库（ASR / TTS 与官方音色）
docs/zh/               中文文档（README / USAGE / MODELS / API / THANKS）
docs/en/               英文文档（README / USAGE / MODELS / API / THANKS）
```

---

## 测试与质量

```bash
cargo build --release
cargo test --release
```

---

## 许可

本项目采用 **Apache License 2.0** 或 **MIT** 双许可，任选其一使用：

- [LICENSE-APACHE](../../LICENSE-APACHE)
- [LICENSE-MIT](../../LICENSE-MIT)

---

## 致谢

感谢 [RustingStrata](https://github.com/RustingStudio/RustingStrata) 及作者 Vasyl Trefilov：早期引擎探索中参考了该项目的一些实现思路与做法。Ai00-X Engine 会继续围绕 RWKV-7、MoE、ASR/TTS 与推理性能独立演进。
