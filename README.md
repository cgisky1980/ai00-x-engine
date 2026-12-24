# Ai00-X Engine

**Ai00-X Engine** — 高性能纯 Rust GGUF 推理引擎：原生 **RWKV-7**、**MoE**、**ASR / TTS**，以**推理速度**为核心卖点，内置 Web Console 与 OpenAI 兼容服务。
**Ai00-X Engine** — High-performance pure-Rust GGUF inference engine: native **RWKV-7**, **MoE**, **ASR / TTS**, built for **speed**, with a built-in Web Console and OpenAI-compatible server.

仓库 Repository：<https://github.com/cgisky1980/ai00-x-engine>  
许可 License：Apache-2.0 OR MIT（[LICENSE-APACHE](LICENSE-APACHE) · [LICENSE-MIT](LICENSE-MIT)）

## 文档索引 · Documentation Index

| 语言 / Language | 项目说明 Overview | 使用文档 Usage | 模型与模型库 Models | HTTP API | 致谢 Thanks |
|---|---|---|---|---|---|
| **简体中文** | [README](docs/zh/README.md) | [USAGE](docs/zh/USAGE.md) | [MODELS](docs/zh/MODELS.md) | [API](docs/zh/API.md) | [THANKS](docs/zh/THANKS.md) |
| **English** | [README](docs/en/README.md) | [USAGE](docs/en/USAGE.md) | [MODELS](docs/en/MODELS.md) | [API](docs/en/API.md) | [THANKS](docs/en/THANKS.md) |

## 快速链接 · Quick Links

- 核心特性（RWKV-7 / MoE / ASR·TTS / 推理速度）：[中文](docs/zh/README.md) · [English](docs/en/README.md)
- 构建与运行：`cargo build --release` → `ai00-engine`（默认 Web Console `http://127.0.0.1:8080/`）
- 默认启动参数：[serve.preset.toml](serve.preset.toml)（GPU + MTP 1 + n-gram 推测解码 + ctx 256k + q8 KV）；`ai00-engine serve` 自动读取，或双击 `start-serve.cmd` 启动
- 内置 GGUF 模型库：[library/gguf.json](library/gguf.json)（RWKV-7 G1d / G1n 全系列 0.1B–13.3B、向量模型、MoE 与其他大模型）
- 内置语音模型库：[library/audio.json](library/audio.json)（Qwen3-ASR / Qwen3-TTS 与 952 个精选音色）
- 第三方声明：[NOTICE.md](NOTICE.md)（Apache-2.0 / MIT 见 [LICENSE-APACHE](LICENSE-APACHE)、[LICENSE-MIT](LICENSE-MIT)）

---

*Copyright (c) 2026 Ai00-X · Licensed under Apache-2.0 OR MIT*
