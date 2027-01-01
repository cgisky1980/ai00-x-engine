[简体中文](README.md) · [English](../en/README.md) · [返回文档索引](../../README.md)

[使用文档](USAGE.md) · [模型与模型库](MODELS.md) · [HTTP API](API.md) · [KVMem](KVMEM.md) · [致谢](THANKS.md)

# Ai00-X Engine

**Ai00-X Engine**（仓库 `ai00-x-engine`）是 Ai00-X 自研的纯 Rust GGUF 推理引擎：原生支持 **RWKV-7**、**Qwen 系列** 与 20+ 主流架构（MoE 专家模型、混合线性注意力、循环层模型等），支持 **视觉理解**、**ASR / TTS 语音** 与 **GUI 检测 / OCR**，以**推理速度**为核心卖点，内置现代化 Web 管理 / 测试台与 OpenAI 兼容 HTTP 服务，同时作为可复用的 Rust 库提供给桌面客户端与其它工程集成。

- 仓库：<https://github.com/cgisky1980/ai00-x-engine>
- 许可：Apache-2.0 OR MIT（见 [LICENSE-APACHE](../../LICENSE-APACHE)、[LICENSE-MIT](../../LICENSE-MIT)）
- 形态：单个可执行文件 `ai00-engine`（`cargo build --release`），无 C++ 构建步骤，Web 控制台与字体全部内嵌
- 文档：[使用文档](USAGE.md) · [模型与模型库](MODELS.md) · [HTTP API](API.md) · [KVMem](KVMEM.md) · [GUI 检测 / OCR](../GUI-Vulkan.md)

---

## 核心特性

### 1. 推理速度是核心竞争力

全链路围绕单流延迟与多并发吞吐做优化，同一份可执行文件覆盖单机推理到多槽并发服务：

- **RWKV-7 批量解码走 int8 Tensor Core IMMA**：Q8_0 与 Q4_K / Q5_K / Q6_K 批量解码全部使用 `mma.m8n8k16.s8`（sm_75+）张量核心内核，K-quant 直接读取 GGUF 原始字节，配合位并行解包 staging，高并发吞吐比旧 f16 路径提升 **+46% ~ +98%**。
- **F16 权重零转换直算**：避免 F16→F32 全量展开，融合 r/k/v 与低秩投影，减少显存占用与访存带宽。
- **多槽并发并行解码**：`--parallel N` 提供 batched decode slots，单模型多请求并行聚合吞吐。
- **MoE 专家调度**：专家缓存、CPU / GPU 混合专家放置、固定专家预算、多卡按显存比例切分（`calibrate` 实测本机最优配置）。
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

### 2. 支持的模型族（20+ 架构）

引擎按 `general.architecture` 原生加载 GGUF，分**主引擎统一路径**（多槽并发、KV 量化、MTP / DFlash / EAGLE3 / n-gram 推测解码、
`--mmproj` 视觉、`/v1/messages`、工具调用、KVMem）与**独立路径**（各自 forward / server：一次一个请求、多数贪心解码）两类。
完整矩阵（架构名、代表模型、模态、推理强度与限制）见 [模型与模型库 · 1.1 架构总表](MODELS.md#11-架构总表)，这里按类别速览：

- **RWKV-7**：G1d 0.1B / 0.4B、G1n 1.5B / 2.9B / 7.2B / 13.3B、G1M 3B；批量并发解码、`bench-rwkv`、`features` / `hidden` 与 Console「RWKV 实验室」。
- **Qwen 系列（主引擎）**：Qwen3 / Qwen3-MoE / Qwen3-VL、Qwen3-Next、Qwen3.5 / Qwen3.6 / Qwen3.8-27B、Qwen4 35B-A3B、Qwen3.8-Flash-Next、Recursive Flint 1.1、SenseNova-Loop-9B、MiniCPM5 15B-A2.5B、Spark-X2.6 1.7B / 4B。
- **独立路径的 MoE 与混合架构**：Gemma 4、GLM-5.3-Flash、DeepSeek-V4.1-Flash-1214、Hy4-flash、Kolibri 1.1、GigaChat 4 37B-A4B、Inkling 2 Mini、Raon-1 mini、Mistral 5 Nano（NemoChonk 95B-A7B）、Muse Glimmer 1.5 30B、Kaze-T1。

内置模型库 [library/gguf.json](../../library/gguf.json) 当前共 **26 条**（RWKV-7 G1 全系列优先 → 向量模型 → MoE 专家模型 → 其他大模型），
每个条目带推荐量化、可用量化、推荐显存 / 内存与硬件备注；Console 内可一键查看 / 下载。

### 3. 视觉、语音与 GUI 检测 / OCR

- **视觉**：主引擎与 Gemma 4 / DeepSeek-V4.1 / Inkling 2 / Muse Glimmer / SenseNova-Loop 等支持 `--mmproj` 投影器（多图对话、截图理解；Qwen3-VL 另支持视频 `--video`）。
- **ASR 语音识别**：`ai00-engine asr --model-dir <目录> [--gpu]`，`POST /v1/asr` 接收 16 kHz 单声道 f32le PCM 返回 `{"text": ...}`；支持 Qwen3-ASR-0.6B / 1.7B（Q8_0 / BF16）与配套 mmproj，以及 **TinyASR**（`<model-dir>` 含 `.tzf` / `.tzf.gz` 语言包时自动启用，端侧多语言 INT4、纯 CPU，可选 tinylid 语种识别与 tinypar 分段；`AI00_ASR_ENGINE=tinyasr|qwen` 强制后端）。
- **TTS 语音合成**：`ai00-engine tts --model-dir <目录> [--quant q4_k_m] [--gpu]` 返回 24 kHz 单声道 f32le PCM，`stream=true` 流式；支持 Qwen3-TTS 1.7B（952 个官方音色）与 **mili-tts**（`<model-dir>/mili/` 有 trunk GGUF 时自动启用，中英双语 FiLM 音色 + 独立中文音色，CPU 后端，`GET /v1/voices` 音色列表与 `GET /` 试听页）。
- **多模态 Omni（MiniCPM-o 5.5）**：`ai00-omni chat` 支持文本 / 图像 / 音频理解与 `--speak` 语音合成（Talker TTS + Token2Wav，24 kHz WAV）；`ai00-omni duplex` 运行 1 s 单元 TDM 全双工会话（`listen/speak` 决策、流式语音回复）。
- **向量 / 多模态嵌入**：`embed` 提供 EmbeddingGemma 2 + Gemma4V 服务（OpenAI `/v1/embeddings` 形状，支持 `{prompt_string, multimodal_data}`）。
- **GUI 检测 / OCR**：`gui-parse` / `gui-pack` 在引擎自带的 CUDA / Vulkan kernel 上运行 UITag、ScreenParser 与 PP-OCRv5 Mobile，不需要 NCNN 或 Python；详见 [GUI-Vulkan.md](../GUI-Vulkan.md)。

### 4. 长上下文：KVMem 工作区虚拟化

`serve --kvmem` 把超出 `--ctx` 的长历史保存在主机内存（可溢出到磁盘 `STRATKM` 文件）的 KV 块仓库中，每一步按 Mean-K 挑选紧凑视图（sink + recent + 选中块）重新施加 RoPE 后写入槽的 KV 缓存再解码，decode 速度只受视图大小影响。当前为主引擎单槽、纯文本，已适配 Qwen4（`qwen4exp`）与 Spark（`spark2_5`）；参数、限制与可观测性见 [KVMEM.md](KVMEM.md)。

### 5. OpenAI / Anthropic 兼容服务与 Web Console

- **OpenAI 兼容 API**：`POST /v1/chat/completions`（流式 / 非流式）、`GET /v1/models`、`POST /v1/messages`（Anthropic 形状），支持 `temperature / top_k / top_p / seed`、API Key、MCP 工具调用、前缀缓存（扩展对话只 prefill 新增部分）、`--parallel` 并发槽位、`--router` 多模型路由。
- **Web Console**（`/`）：暗 / 浅主题、**中 / English 双语切换（i18n）**的现代化控制台 —— 概览（模型 / 资源 / 最近吞吐）、模型管理（**大模型库**、**语音模型**、**已下载管理**、按路径加载，每个模型显示推荐显存 / 内存）、**语音识别 ASR 演示页**（上传 / 录音 → 转写）、**语音合成 TTS 演示页**（官方预置音色、语气指令、试听与导出 WAV）、对话测试（真实调用 `/v1/chat/completions`）、RWKV 实验室、**说明文档页**（内嵌中文 / 英文 README / USAGE / MODELS / API）、系统与连接。
- **Ai00-X 官方语音库（ASR / TTS）**：Console「模型管理 → 语音模型」一键安装并管理自家语音模型（[`library/audio.json`](../../library/audio.json)，托管于官方仓库 `cgisky/ai00-x-gguf`）：Qwen3-ASR 0.6B Q8_0（约 0.99 GB）、TinyASR 多语言轻量版（5 个 INT4 语言包 + Silero VAD / tinylid / tinypar，约 192 MB，取自上游 `TelegramMessenger/TinyASR`）与 Qwen3-TTS 1.7B Q4_K_M（约 1.76 GB，含 talker / predictor / assets / shared mtmd 解码器 / tokenizer 与打包为 `preset_speakers.zip` 的 **952 个精选预置音色**）；安装后在演示页一键启动 / 停止本机语音服务、生成字幕 / 音频并导出 WAV。
- **GGUF 模型库与下载**：
  - 内置 [library/gguf.json](../../library/gguf.json) 精选目录（26 条），按分类分组：**RWKV-7 G1 全系列优先**（0.1B / 0.4B 为 G1d，1.5B / 2.9B / 7.2B / 13.3B 为 G1n，各含 `Q4_K_M` / `Q8_0`，7.2B / 13.3B 另含 `Q6_K`）→ **向量模型**（EmbeddingGemma 2）→ **MoE 专家模型**（Qwen4、DeepSeek-V4.1、GLM-5.3、Gemma 4、MiniCPM5、Mistral 5 Nano、Flint、Inkling 2、Raon-1、Kolibri 1.1、GigaChat 4、Hy4-flash）→ **其他大模型**（Qwen3.8-Flash-Next / Qwen3.8-27B、Muse Glimmer 1.5、SenseNova-Loop、Spark-X2.6）；支持搜索、按「全部 / 官方 / MoE / 来源」筛选、推荐量化（`UD-Q4_K_M` / `UD-Q4_K_XL` / `Q4_K_M`）优先排序。
  - 输入 Hugging Face `owner/name` 或链接即可查询 `.gguf` 文件并下载，显示进度 / 大小 / 速度，可取消，分片模型自动整组下载；支持 `HF_ENDPOINT` 镜像（例如 `https://hf-mirror.com`）。
  - **已下载管理**：搜索、容量统计、加载 / 卸载模型，对模型目录内已下载的 GGUF 一键删除（`POST /api/models/delete`，运行中的模型需先卸载，删除后自动清理空仓库子目录）。
  - 可"收藏到模型库"维护自己的仓库（保存于模型目录 `ai00-library.json`，升级不覆盖）。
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
    // chat / serve / chats / vision / audio / embed / kvmem / gui 等，见 src/lib.rs。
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

# 长上下文：KVMem 工作区虚拟化（主引擎单槽）
ai00-engine serve --model path/to/qwen4.gguf --gpu --kvmem

# 语音服务（TinyASR 在 asr 目录含 .tzf(.gz) 时自动启用；mili-tts 在 <model-dir>/mili/ 有模型时自动启用）
ai00-engine asr --model-dir D:\models\asr --gpu --addr 127.0.0.1:8091
ai00-engine tts --model-dir D:\models\tts --quant q4_k_m --gpu --addr 127.0.0.1:8092

# GUI 检测 / OCR（进程内 CUDA / Vulkan）
ai00-engine gui-parse --model D:\models\ai00-gui-v3-f16.gguf --image shot.png --task all --backend auto

# RWKV-7 批量解码基准 / 特征提取 / 隐藏态服务
ai00-engine bench-rwkv --model path/to/rwkv7.gguf --batch 1,8,32,64,128,256 --steps 12 --reps 2 --check 4
ai00-engine features --model path/to/rwkv7.gguf --data prompts.jsonl --out features.jsonl
ai00-engine hidden --model path/to/rwkv7.gguf --addr 127.0.0.1:8094

# 其它：chat / generate / info / bench / calibrate / perplexity / score / embed / gui-pack / vision-probe / stats 等
ai00-engine --help
```

### 常用子命令

| 命令 | 作用 |
|---|---|
| `serve` | OpenAI / Anthropic 兼容服务 + Web Console（默认 `127.0.0.1:8080`） |
| `chat` / `generate` | 终端对话 / 单次生成 |
| `asr` | 语音识别服务（`POST /v1/asr`）：Qwen3-ASR 或 TinyASR |
| `tts` | 语音合成服务（`POST /v1/tts`）：Qwen3-TTS 或 mili-tts |
| `embed` | EmbeddingGemma 2 + Gemma4V 向量 / 多模态嵌入服务 |
| `bench-rwkv` | RWKV-7 批量并发解码吞吐基准与一致性校验 |
| `features` / `hidden` | RWKV-7 均值隐藏特征提取 / HTTP 特征服务（JEV） |
| `gui-parse` / `gui-pack` | GUI 检测 + OCR 推理 / 打包 GUI GGUF 模型 |
| `vision-probe` | 离线隐藏态导出（GUI-grounding 头训练） |
| `bench` / `calibrate` | 通用速度基准 / 本机最优配置校准 |
| `info` / `check` / `perplexity` / `score` | 模型信息与质量评估工具 |
| `stats` | 查看 `serve` 累计的请求与 token 统计 |
| `interface` | 交互式向导，生成并执行命令 |
| `rpc-worker` | 远端 GPU 层服务（配合 `serve --rpc HOST:PORT`） |

常用命令与关键参数见 [使用文档 USAGE.md](USAGE.md)；模型支持与量化选择见 [模型与模型库 MODELS.md](MODELS.md)；完整接口格式见 [HTTP API](API.md)；更细的逐项参数见 [English USAGE](../en/USAGE.md)；`ai00-engine <命令> --help` 可查看每个命令的选项。

### GGUF 模型库与下载

- Console「模型管理」按类型分为 **大模型库**、**语音模型** 与 **已下载管理** 三个标签（后续可扩展图像 / 视频等类型）；中文 / English 界面可随时切换（i18n）。
- **大模型库**（[`library/gguf.json`](../../library/gguf.json)，26 条）：按 `sections` 分组展示（**RWKV-7 G1d / G1n 系列 / 向量模型 / MoE 专家模型 / 其他大模型**）；每张卡片显示 **官方 / MoE 徽标**、推荐量化、全部可用量化、**推荐显存 / 内存**、硬件备注与标签。
- **语音模型**（[`library/audio.json`](../../library/audio.json)）：语音模型库，标签内按 **语音识别 ASR** / **语音合成 TTS** 分区展示；Qwen3-ASR、TinyASR 多语言轻量版（上游 `TelegramMessenger/TinyASR` 的 INT4 语言包，CPU）、Qwen3-TTS 与 952 个精选音色（zip 打包），支持下载进度 / 取消、重新安装与删除，安装后可在 ASR / TTS 演示页直接使用。
- **下载模型**：输入 Hugging Face `owner/name` 或链接查询并下载；分片模型自动整组下载；国内网络可启动前设置 `HF_ENDPOINT=https://hf-mirror.com`。
- **已下载管理**：展示模型目录、数量与总大小，支持搜索、加载 / 卸载、按路径加载与删除（`POST /api/models/delete`）。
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
| GET | `/v1/voices` | mili-tts 音色列表（`tts` 服务） |
| POST | `/v1/embeddings` | 向量 / 多模态嵌入（`embed` 服务） |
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
  config.rs            主引擎架构表（Qwen / Flint / SenseNova-Loop / MiniCPM5 / Spark 等）
  rwkv7/               RWKV-7 加载、CPU/GPU 前向、批量解码、隐藏特征/情绪特征接口
  deepseek/ glm/ gemma4/ hy4/ kolibri/ gigachat4/ inkling2/ raon/ nemochonk/ muse_glimmer/ kazet/
                       各独立路径模型族的实现
  expert_cache.rs      MoE 专家缓存与 CPU/GPU 混合放置
  audio/               语音模块（Qwen3-ASR / TinyASR / Qwen3-TTS / code2wav / mili-tts）
  vision/ embed.rs     视觉投影器（CLIP/mmproj）与嵌入
  kvmem/               KVMem 工作区虚拟化（块仓库、Mean-K、STRATKM 溢出）
  gui.rs gui_plans/    GUI 检测 / OCR（UITag、ScreenParser、PP-OCRv5）
  cuda/ vulkan/ hip/   后端实现（CUDA kernels 内嵌在 kernels.cu，运行时 NVRTC 编译）
  quant/               GGUF 量化类型与反量化
  serve.rs chat.rs     OpenAI 兼容服务与聊天模板
  hf.rs                模型下载（支持 HF_ENDPOINT 镜像）
  web/console.html     内嵌 Web Console（单页，无框架，暗/浅主题）
  web/index.html       经典聊天工作台（内嵌）
  web/fonts/           Geist / Geist Mono 自托管字体（SIL OFL 1.1）
library/gguf.json      内置 GGUF 模型库目录（26 条，含每模型推荐显存/内存与硬件备注）
library/audio.json     内置 Ai00-X 官方语音模型库（ASR / TTS 与官方音色）
docs/zh/               中文文档（README / USAGE / MODELS / API / KVMEM / THANKS）
docs/en/               英文文档（README / USAGE / MODELS / API / KVMEM / THANKS）
docs/GUI-Vulkan.md     GUI 检测 / OCR（CUDA / Vulkan）说明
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

感谢 [RustingStrata](https://github.com/RustingStudio/RustingStrata) 及作者 Vasyl Trefilov：早期引擎探索中参考了该项目的一些实现思路与做法。Ai00-X Engine 会继续围绕 RWKV-7、多架构模型、MoE、语音、GUI 检测与推理性能独立演进。
