# Ai00-X Engine (`ai00-engine`)

Ai00-X 独立维护的纯 Rust GGUF 推理引擎，派生自 **RustingStrata v1.8.8**（作者 Vasyl Trefilov，
见 [NOTICE.md](NOTICE.md) 与 [LICENSE.md](LICENSE.md)）。支持 CUDA（NVRTC 运行时编译，无 C++ 构建步骤）
与 Vulkan，内置 RWKV-7 支持（含 Q4_K/Q5_K/Q6_K 批量 int8 Tensor Core IMMA 解码）以及
OpenAI 兼容 HTTP 服务。

仓库地址：<https://github.com/cgisky1980/ai00-engine>

## 目录结构

```
src/
  lib.rs               Rust 库入口（所有公开模块）
  main.rs              独立 CLI（ai00-engine）
  model.rs             GGUF 模型前向与 KV/状态管理
  rwkv7/               RWKV-7 加载、CPU/GPU 前向、隐藏特征/情绪特征接口
  cuda/ vulkan/ hip/   后端实现（CUDA kernels 内嵌在 kernels.cu，运行时 NVRTC 编译）
  quant/               GGUF 量化类型与反量化
  serve.rs chat.rs     OpenAI 兼容服务与聊天模板
  web/index.html       内置 Web 管理/测试台（单页，随二进制内嵌）
docs/USAGE.md          上游详细用法文档
```

## 构建

要求 Rust 2024 edition（`rust-version = "1.95"`），Windows 需 Visual Studio C++ Build Tools。

```bash
cargo build --release
# 产物：target/release/ai00-engine（Windows 为 ai00-engine.exe）
```

CUDA 后端需要 NVIDIA 驱动自带 NVRTC；无 NVRTC 时 `--gpu` 回退 Vulkan。首次运行编译内核并缓存。

## CLI

```bash
# 无参数：启动本地服务并打开 Web 管理/测试台（127.0.0.1:8080）
ai00-engine

# 指定模型启动 OpenAI 兼容服务并打开页面
ai00-engine serve --model path/to/model.gguf --gpu --open

# RWKV-7 测试/基准命令
ai00-engine bench-rwkv --model path/to/rwkv7.gguf --batch 1,8,32,64,128,256 --steps 12 --reps 2 --check 4
ai00-engine features --model path/to/rwkv7.gguf --data prompts.jsonl --out features.jsonl
ai00-engine hidden --model path/to/rwkv7.gguf --addr 127.0.0.1:8091

# 其他子命令：chat / info / bench / calibrate / tokenize / 各模态服务等
ai00-engine --help
```

## Web 管理与测试台

`ai00-engine`（或 `serve`）启动后浏览器打开 `http://127.0.0.1:8080/` 即为现代化 Ai00-X Engine Console
（暗色/浅色主题、Geist 自托管字体，参考 Unsloth/Strata 风格重设计）；经典聊天工作台仍保留在 `http://127.0.0.1:8080/chat`，Console 侧栏与各页面均有入口。

Console 的概览 / 模型管理 / 对话测试 / RWKV 实验室 / 系统与连接页面提供：

- **引擎状态**：读取 `GET /api/engine` 与 `/api/stats`，显示版本、后端/GPU、上下文与并发槽位、模型目录、已加载模型、当前运行态；支持模型列表/加载切换（models 页）与一键卸载当前模型。
- **Chat 完成测试**：直接向 `/v1/chat/completions` 发送非流式测试请求，显示回复、HTTP 状态、耗时、prompt/decode tok/s 与 token 数。
- **RWKV 测试入口**：根据当前模型路径生成并复制 `bench-rwkv` / `features` / `hidden` 命令。
- 原有完整聊天页、模型下载/加载、服务器状态侧栏（速度历史、显存/内存仪表）保留。
- `GET /api/engine` 返回引擎版本、模型目录、已加载模型路径、后端/GPU/并发/上下文、可执行文件路径与端点信息。

### GGUF 模型库与下载 / 已下载管理

Console「模型管理」分为 **模型库** 与 **已下载管理** 两个标签页：

- **模型库**（[`library/gguf.json`](library/gguf.json)）：Ai00-X 维护的推荐 GGUF 目录，**MoE 模型优先**（Qwen4 35B-A3B、DeepSeek-V4.1-Flash-1214、GLM-5.3-Flash、Gemma 4 26B-A4B IT、MiniCPM5 15B-A2.5B），其后为 Qwen3.8-Flash-Next 及之后的新款（Qwen3.8-27B）与 RWKV-7；Qwen3.8-Flash-Next 之前的旧款不再列出。支持搜索、按来源 / MoE 筛选、MoE 徽标与推荐量化（UD-Q4_K_M / UD-Q4_K_XL / Q4_K_M）优先排序。
- **下载模型**：输入 Hugging Face `owner/name` 或链接查询 `/api/hf/files` 并下载；持续显示进度、大小、速度，可取消，完成后进入「已下载管理」。分片模型（多 shard）会自动一起下载。
- **已下载管理**：显示模型目录路径、已下载数量与总大小，支持搜索、加载/卸载、按路径加载；对模型目录内的已下载 GGUF 可一键删除（`POST /api/models/delete`：仅允许模型目录内的相对 `.gguf` 路径；正在运行的模型需先卸载；删除后自动清理下载产生的空仓库子目录）。
- **维护自己的 GGUF 库**：
  - 内置目录由仓库里的 `library/gguf.json` 维护（`id / name / repo / provider / family / params / quant / moe / tags / description`）；
  - Console 中点击“收藏到模型库”添加自定义仓库，保存在模型目录下的 `ai00-library.json`（升级引擎不覆盖），可在卡片上移除。
- 下载走服务端网络；国内网络可启动前设置 `HF_ENDPOINT=https://hf-mirror.com`（`/api/hf/files` 与下载共用该端点）。

## 作为 Rust 库引用

本仓库同时产出库 crate `ai00_engine`（包名 `ai00-engine`），可通过 path 或 git 直接依赖：

```toml
[dependencies]
ai00-engine = { path = "path/to/ai00-x-dev/engines/ai00-engine" }
# 或
# ai00-engine = { git = "https://github.com/cgisky1980/ai00-engine" }
```

```rust
use ai00_engine::backend::check_devices;

fn main() {
    check_devices(None, &[0]).unwrap();
    // 公开模块：gguf / tokenizer / model / rwkv7 / gpu_model / quant / sampling /
    // chat / serve / chat(s) / vision / audio / embed 等，见 src/lib.rs。
}
```

> 目前不发布 crates.io（`publish = false`）；许可证为 RustingStrata License 1.0，分发/修改请保留
> [LICENSE.md](LICENSE.md)、[NOTICE.md](NOTICE.md) 与上游版权声明。

## 测试与质量

```bash
cargo build --release
cargo test --release
```

工作区集成：桌面客户端位于同级 `../client`，开发构建后引擎二进制位于
`engines/ai00-engine/target/release/ai00-engine.exe`，客户端通过工作区相对路径或
`AI00_ENGINE_EXE` 环境变量定位。
