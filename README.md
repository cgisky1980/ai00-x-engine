<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/brand/ai00-x-engine-brand-dark.svg">
    <img src="docs/media/brand/ai00-x-engine-brand-light.svg" alt="Ai00-X Engine" width="380">
  </picture>
</p>

<h3 align="center">在本地运行强大的 AI 推理。</h3>
<p align="center">RWKV-7 · Qwen 系列 · 20+ 架构 · 视觉 · 语音 · GUI 检测<br>一个纯 Rust 可执行文件，内置 Web Console 与 OpenAI 兼容服务。</p>

<p align="center">
  <a href="#features">核心特性</a> · <a href="#console">控制台</a> · <a href="#models">支持模型</a> ·
  <a href="#benchmarks">性能</a> · <a href="#install"><b>下载安装</b></a> · <a href="#api">API</a> · <a href="#docs">文档</a>
</p>

<p align="center">
  <a href="https://github.com/cgisky1980/ai00-x-engine/releases/latest"><img src="https://img.shields.io/github/v/release/cgisky1980/ai00-x-engine?label=download&color=b7f06a" alt="Download"></a>
  <a href="https://github.com/cgisky1980/ai00-x-engine/actions/workflows/release.yml"><img src="https://img.shields.io/github/actions/workflow/status/cgisky1980/ai00-x-engine/release.yml?label=release" alt="Release workflow"></a>
  <a href="LICENSE-APACHE"><img src="https://img.shields.io/badge/license-Apache--2.0%20OR%20MIT-blue" alt="Apache-2.0 OR MIT"></a>
  <img src="https://img.shields.io/badge/rust-1.95%2B-orange" alt="Rust 1.95+">
  <img src="https://img.shields.io/badge/platform-Windows%20%7C%20Linux-2b6cb0" alt="Windows | Linux">
</p>

<p align="center"><sub><b>简体中文</b> · <a href="docs/en/README.md">English</a> · <a href="docs/zh/README.md">详细中文文档</a> · <a href="docs/en/README.md">English docs</a></sub></p>

**免费、开源、完全本地。** Ai00-X Engine 是 Ai00-X 自研的纯 Rust GGUF 推理引擎：原生加载 **RWKV-7**、**Qwen 系列** 与 20+ 主流架构（MoE 专家模型、混合线性注意力、循环层模型等），支持 **视觉理解**、**ASR / TTS 语音** 与 **GUI 检测 / OCR**，围绕单流延迟与多并发吞吐深度优化。单个可执行文件即可提供 OpenAI / Anthropic 兼容服务与全功能 Web Console，无 C++ 构建步骤，控制台与字体全部内嵌。

<p align="center">
  <img src="docs/media/console-overview.png" width="920" alt="Ai00-X Engine Web Console 概览">
  <br><sub>Web Console 概览：当前模型、显存 / 内存占用、并发槽位与最近吞吐一目了然。</sub>
</p>

<a id="features"></a>

## 核心特性 · Features

| | 特性 | 说明 |
|---|---|---|
| **推理速度** | 为速度而生 | RWKV-7 批量解码走 int8 Tensor Core IMMA（sm_75+），F16 权重零转换直算，融合 r/k/v 与低秩投影；同一份可执行文件覆盖单机推理到多槽并发服务。 |
| **原生 RWKV-7** | 不只是"能跑" | 直接加载 RWKV-7 GGUF（F16 / Q8_0 / Q4_K / Q5_K / Q6_K 等），CPU 与 CUDA / Vulkan GPU 前向，多槽批量解码、`bench-rwkv` 基准、`features` / `hidden` 隐藏特征与情绪特征接口。 |
| **多架构原生加载** | 20+ 架构 | 两条路径：主引擎统一前向（Qwen3 / Qwen3.5 / Qwen4 / Qwen3.8、Flint、SenseNova-Loop、MiniCPM5、Spark 等，支持多槽并发 / KV 量化 / 推测解码 / KVMem）与各家族的独立路径（Gemma 4、GLM-5.3、DeepSeek-V4.1、Hy4、Kolibri 1.1、GigaChat 4、Inkling 2、Raon-1、Muse Glimmer、NemoChonk、Kaze-T1）。 |
| **MoE 专家调度** | 大模型也能本地跑 | 专家缓存、CPU / GPU 混合专家放置、固定专家预算、多卡按显存切分，`calibrate` 自动测出本机最优配置。 |
| **多模态与语音** | 看得见，也听得见 | 视觉模型（`--mmproj`）支持多图对话、截图与视频理解；Qwen3-ASR 与 TinyASR（端侧多语言超轻量 CPU）识别；Qwen3-TTS（952 音色）与 mili-tts（中英双语 FiLM 音色 + 独立中文音色）合成；`embed` 提供文本 / 多模态向量；`gui-parse` 提供进程内 GUI 检测与 PP-OCRv5 识别；`ai00-omni` 支持 MiniCPM-o 5.5 全模态（图像 / 音频理解、语音合成与全双工会话）。 |
| **OpenAI 兼容** | 即插即用 | `/v1/chat/completions`（流式 / 非流式）、`/v1/models`、Anthropic 形状 `/v1/messages`、MCP 工具调用、前缀缓存、`--parallel` 并发槽位与 `--router` 多模型路由；`--kvmem` 提供超长上下文工作区虚拟化。 |
| **单文件零依赖** | 开箱即用 | 一个 `ai00-engine` 可执行文件；CUDA 内核由 NVRTC 运行时编译并缓存（无需 CUDA 编译链），无 NVRTC 自动回退 Vulkan，另有 CPU 回退。 |
| **可复用 Rust 库** | 嵌入你的应用 | 同一仓库产出 `ai00_engine` 库 crate，桌面客户端与其他 Rust 工程可直接引用。 |

<a id="console"></a>

## 内置 Web Console · Console

暗 / 浅双主题、**中文 / English 即时切换（i18n）**，无需任何前端构建，随二进制一起分发。

### RWKV 实验室：一条指令并发生成 N 组页面

仿照官方 RWKV-Gradio-4 的大并发 HTML 网格：同一条提示词只预填充一次，N 路解码共享同一次批量前向。下图为 RWKV-7 1.5B Q4_K_M 在 RTX 2080 Ti 上 6 路并发生成：**625.7 tok/s 聚合吞吐**，6 张页面实时渲染预览与原文。

<p align="center">
  <img src="docs/media/console-rwkv-lab.png" width="920" alt="RWKV Lab parallel HTML generation grid">
  <br><sub>RWKV 实验室：并发生成 HTML / SVG 页面，支持预览缩放、点击放大交互与断连即时停止。</sub>
</p>

### 对话测试：流式对话 + HTML 实时预览

直接调用 `/v1/chat/completions`，展示真实 TTFT、decode / prefill 吞吐、token 数与思考过程；回复里的 `html` / `svg` 代码块会自动渲染为沙箱预览卡片，点击即可全屏交互放大。

<p align="center">
  <img src="docs/media/console-playground.png" width="920" alt="Playground with live HTML preview">
  <br><sub>对话测试：模型生成的 HTML 页面实时渲染，代码与预览同屏可见。</sub>
</p>

### 图像上传与粘贴截图

视觉模型下支持图片上传、拖拽与 **Ctrl+V 直接粘贴截图**，最多 4 张 / 消息，长边过大时自动压缩；也可测试纯图片消息。

<p align="center">
  <img src="docs/media/console-vision.png" width="920" alt="Playground vision with uploaded image">
  <br><sub>多模态对话：上传或粘贴截图，Qwen4 + mmproj 直接理解画面与文字。</sub>
</p>

### 模型管理与精选模型库

按 **大模型库 / 语音模型 / 已下载管理** 分类；卡片展示官方 / MoE 徽标、全部可用量化、推荐显存与内存。输入 Hugging Face `owner/name` 或链接即可查询、整组分片下载、取消、加载 / 卸载与删除，支持 `HF_ENDPOINT` 国内镜像。

<p align="center">
  <img src="docs/media/console-models.png" width="920" alt="Model library in Web Console">
  <br><sub>大模型库：RWKV-7 G1 全系列置顶，收录向量、MoE 与其他新款大模型（共 26 条），以及 Ai00-X 语音模型与 TinyASR 端侧轻量 ASR。</sub>
</p>

其余页面还包括：**语音识别 ASR**（上传 / 录音转写）、**语音合成 TTS**（952 个官方音色、语气指令、试听与导出 WAV）、**说明文档**（内嵌中英文 Markdown）、**系统与连接**（API Key、端点与运行信息）。

<a id="models"></a>

## 支持模型 · Models

完整架构支持矩阵（20+ 架构的 `general.architecture`、模态、推理强度、采样 / 并发限制）、量化建议与 26 条内置模型库见
[模型与模型库](docs/zh/MODELS.md)（[English](docs/en/MODELS.md)）。内置目录在 [library/gguf.json](library/gguf.json)（大模型）
与 [library/audio.json](library/audio.json)（语音），Console 内一键查看 / 下载。按类别速览：

| 类别 | 代表模型 | 说明 |
|---|---|---|
| **RWKV-7** | G1d 0.1B / 0.4B、G1n 1.5B / 2.9B / 7.2B / 13.3B、G1M 3B | 原生批量解码（int8 Tensor Core IMMA）、`bench-rwkv`、`features` / `hidden`、Console「RWKV 实验室」 |
| **Qwen 系列**（主引擎） | Qwen3 / Qwen3-MoE / Qwen3-VL、Qwen3-Next、Qwen3.5 / Qwen3.6 / Qwen3.8-27B、Qwen4 35B-A3B、Qwen3.8-Flash-Next、Recursive Flint 1.1、SenseNova-Loop-9B | 多槽并发、KV 量化、MTP / DFlash / EAGLE3 推测解码、KVMem（Qwen4 / Spark）、工具调用与推理强度 |
| **MoE 与混合架构** | Qwen4 35B-A3B、DeepSeek-V4.1-Flash-1214、GLM-5.3-Flash、Gemma 4 26B-A4B IT、MiniCPM5 15B-A2.5B、MiniCPM-o 5.5（Omni 35B-A3B）、Mistral 5 Nano（NemoChonk 95B-A7B）、Inkling 2 Mini、Raon-1 mini、Kolibri 1.1、GigaChat 4 37B-A4B、Hy4-flash | 专家缓存、CPU / GPU 混合专家放置、固定专家预算、多卡按显存切分；部分支持图像输入、DSpark / DFlash 草稿与推理强度档位 |
| **端侧 / 轻量** | Spark-X2.6 1.7B / 4B、Kaze-T1 | 极低资源本地推理；Spark 支持 1M 上下文配置与 Spark 工具模板 |
| **语音** | Qwen3-ASR 0.6B / 1.7B、TinyASR（端侧多语言 INT4，约 30–40 MiB/语言包，纯 CPU）、Qwen3-TTS 1.7B（952 音色）、mili-tts（中英双语 + 独立中文音色） | `asr` / `tts` 子命令与 Console 语音演示页 |
| **向量 / 多模态** | EmbeddingGemma 2 + Gemma4V（`embed`）、`--mmproj` 视觉模型 | `/v1/embeddings`、图文对话 / 视频（Qwen3-VL）、多模态嵌入 |
| **GUI 检测 / OCR** | UITag + ScreenParser + PP-OCRv5 Mobile（`gui-parse` / `gui-pack`） | 进程内 CUDA / Vulkan 推理，无 NCNN / Python 依赖（[GUI-Vulkan.md](docs/GUI-Vulkan.md)） |

<a id="benchmarks"></a>

## 性能基准 · Benchmarks

RTX 2080 Ti，同机实测；绝对吞吐随硬件、模型与负载变化。

**RWKV-7 批量解码（`bench-rwkv --batch 1,8,32,64,128,256 --steps 12 --reps 2 --check 4`，聚合 tok/s）**

| 模型 | 量化 | 单流 Decode | B=64 | B=128 | B=256（聚合） |
|---|---|---:|---:|---:|---:|
| RWKV-7 2.9B (G1M) | Q4_K_M | 148 tok/s | 1,949 tok/s | 2,235 tok/s | **3,122 tok/s** |
| RWKV-7 2.9B (G1M) | Q6_K | 135 tok/s | 2,027 tok/s | 2,593 tok/s | **2,849 tok/s** |
| RWKV-7 2.9B (G1M) | Q8_0 | 119 tok/s | 2,380 tok/s | 3,048 tok/s | **3,371 tok/s** |
| RWKV-7 0.1B (G1) | F16→Q8 | — | 17,678 tok/s | 25,193 tok/s | **33,436 tok/s** |
| RWKV-7 0.1B (G1) | Q8_0 | 787 tok/s | 18,862 tok/s | 26,493 tok/s | **34,199 tok/s** |

- Q4_K_M / Q6_K 经 K-IMMA 优化后，B=256 分别达到同机 Q8_0 的 97% / 96%；
- 单流对话：3B Q4_K_M 约 134 tok/s，0.1B router 约 850 tok/s；
- RWKV 实验室 6 路并发生成（1.5B Q4_K_M）：625.7 tok/s 聚合，22,375 tokens / 35.76 s；
- Qwen4-35B-A3B（UD-Q3_K_XL，22 GB 显存）：专家命中率 99–100%，对话 decode 约 38–95 tok/s（随 MoE 专家驻留与提示长度变化）。

<a id="install"></a>

## 下载与安装 · Install

### 直接下载可执行文件

前往 **[GitHub Releases](https://github.com/cgisky1980/ai00-x-engine/releases/latest)** 下载对应平台压缩包（当前 [v0.1.0](https://github.com/cgisky1980/ai00-x-engine/releases/tag/v0.1.0)）：

| 平台 | 文件 | 说明 |
| --- | --- | --- |
| Windows x86_64 | `ai00-x-engine-v0.1.0-x86_64-pc-windows-msvc.tar.gz` | 解压得到 `ai00-engine.exe`，需 NVIDIA 驱动（CUDA）/ Vulkan / CPU |
| Linux x86_64 | `ai00-x-engine-v0.1.0-x86_64-unknown-linux-gnu.tar.gz` | 解压得到 `ai00-engine` |
| 校验 | `SHA256SUMS.txt` | 全部产物的 SHA-256 校验和 |

推 `v*` tag 会自动触发 GitHub Actions 编译 Windows / Linux 双平台并发布 Release（见 [release.yml](.github/workflows/release.yml)）。

### 运行

```bash
# 无参数启动本地服务（127.0.0.1:8080）并打开 Web Console
ai00-engine

# 加载模型并打开 Console
ai00-engine serve --model path/to/model.gguf --gpu --open

# 使用模型目录 + 多模型路由
ai00-engine serve --models-dir D:\models --router models.toml --gpu

# 长上下文：开启 KVMem 工作区虚拟化（主引擎单槽；详见 docs/zh/KVMEM.md）
ai00-engine serve --model path/to/qwen4.gguf --gpu --kvmem

# 语音服务（Qwen3-ASR / TinyASR / Qwen3-TTS；asr 目录含 .tzf(.gz) 自动走 TinyASR，tts 的 <model-dir>/mili/ 有模型自动走 mili-tts）
ai00-engine asr --model-dir D:\models\asr --gpu --addr 127.0.0.1:8091
ai00-engine tts --model-dir D:\models\tts --quant q4_k_m --gpu --addr 127.0.0.1:8092

# GUI 界面检测 / OCR（CUDA / Vulkan，进程内；详见 docs/GUI-Vulkan.md）
ai00-engine gui-parse --model ai00-gui-v3-f16.gguf --image shot.png --task all --backend auto

# RWKV-7 批量解码基准
ai00-engine bench-rwkv --model path/to/rwkv7.gguf --batch 1,8,32,64,128,256 --steps 12 --reps 2 --check 4
```

Windows 下可直接双击 `start-serve.cmd`，默认读取 [`serve.preset.toml`](serve.preset.toml)（GPU + 256k ctx + q8 KV + MTP 1 + `spec-type = "none"` + `vram-margin = 6165`）。CUDA 后端使用驱动自带的 NVRTC 运行时编译内核，**不需要安装 CUDA 编译链**；首次运行编译并缓存，之后秒级启动。

### 从源码构建

要求 Rust 2024 edition（`rust-version = "1.95"`）；Windows 需 Visual Studio C++ Build Tools。

```bash
cargo build --release
# 产物：target/release/ai00-engine（Windows 为 ai00-engine.exe）
```

<a id="api"></a>

## HTTP API 与 Rust 库

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET/POST` | `/v1/chat/completions` | OpenAI 兼容聊天补全，支持流式、`image_url` 视觉消息、工具调用与并发槽位 |
| `POST` | `/v1/messages` | Anthropic 形状消息接口 |
| `GET` | `/v1/models` | 模型列表与推理强度 |
| `POST` | `/v1/asr` / `/v1/tts` | 语音识别（16 kHz f32le PCM → 文本）/ 语音合成（JSON → 24 kHz PCM） |
| `GET` | `/v1/voices` | mili-tts 音色列表（`tts` 服务） |
| `POST` | `/v1/embeddings` | OpenAI 形状向量 / 多模态嵌入（`embed` 服务） |
| `POST` | `/api/rwkv/parallel` | RWKV 实验室：一条 Prompt 并发生成 N 路（SSE） |
| `GET` | `/api/engine` / `/api/stats` | 引擎信息 / 运行状态、显存内存与吞吐 |
| `POST` | `/api/load` / `/api/unload` | 加载 / 切换 / 卸载模型 |
| `GET/POST` | `/api/library` / `/api/download` | 精选模型库、下载与进度查询 |

完整接口与事件格式见 [HTTP API](docs/zh/API.md)（[English](docs/en/API.md)）；使用与参数详解见 [使用文档](docs/zh/USAGE.md)（[English](docs/en/USAGE.md)）；模型支持与量化选择见 [模型与模型库](docs/zh/MODELS.md)（[English](docs/en/MODELS.md)）；KVMem 见 [KVMEM](docs/zh/KVMEM.md)（[English](docs/en/KVMEM.md)）；GUI 检测 / OCR 见 [GUI-Vulkan](docs/GUI-Vulkan.md)。

作为 Rust 库引用：

```toml
[dependencies]
ai00-engine = { git = "https://github.com/cgisky1980/ai00-x-engine" }
```

```rust
use ai00_engine::backend::check_devices;

fn main() {
    check_devices(None, &[0]).unwrap();
    // 公开模块：gguf / tokenizer / model / rwkv7 / gpu_model / quant / sampling /
    // chat / serve / chats / vision / audio / embed 等，见 src/lib.rs。
}
```

<a id="docs"></a>

## 文档 · Docs

| 语言 / Language | 项目说明 Overview | 使用文档 Usage | 模型与模型库 Models | HTTP API | KVMem | 致谢 Thanks |
|---|---|---|---|---|---|---|
| **简体中文** | [README](docs/zh/README.md) | [USAGE](docs/zh/USAGE.md) | [MODELS](docs/zh/MODELS.md) | [API](docs/zh/API.md) | [KVMEM](docs/zh/KVMEM.md) | [THANKS](docs/zh/THANKS.md) |
| **English** | [README](docs/en/README.md) | [USAGE](docs/en/USAGE.md) | [MODELS](docs/en/MODELS.md) | [API](docs/en/API.md) | [KVMEM](docs/en/KVMEM.md) | [THANKS](docs/en/THANKS.md) |

GUI 检测 / OCR（CUDA / Vulkan）见 [GUI-Vulkan.md](docs/GUI-Vulkan.md)；第三方声明与字体许可见 [NOTICE.md](NOTICE.md)。

## 许可 · License

采用 **Apache-2.0 OR MIT** 双许可，任选其一：

- [LICENSE-APACHE](LICENSE-APACHE)
- [LICENSE-MIT](LICENSE-MIT)

---

*Copyright (c) 2026 Ai00-X · 感谢 [RustingStrata](https://github.com/RustingStudio/RustingStrata) 在早期引擎探索中的参考与启发。*
