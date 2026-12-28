[简体中文](MODELS.md) · [English](../en/MODELS.md) · [文档索引](../../README.md)

# 模型支持与 GGUF 模型库

## 1. 支持的模型族

引擎按架构原生加载 GGUF（`general.architecture`），主要覆盖：

| 类别 | 模型族 | 说明 |
|---|---|---|
| **Spark** | Spark-X2.6 1.7B / 4B（`spark2_5`） | CPU、CUDA、Vulkan。GPU 目前使用单槽，关闭推测解码。支持合并 QKV、逐头门控、混合滑窗及 Spark 工具模板。已在 RTX 2080 Ti 验证 Q5_K_M 1.7B、Q8_0 4B、AgentFast IQ3_M 的 Vulkan 生成。 |
| **RWKV-7** | `rwkv7`（G1 全系列 0.1B / 0.4B / 1.5B / 2.9B / 7.2B / 13.3B、3B G1M 等） | CPU/GPU 前向、批量解码（Q8_0 / Q4_K / Q5_K / Q6_K 走 int8 Tensor Core IMMA）、隐藏/情绪特征（`features` / `hidden`）、`bench-rwkv` 基准 |
| **MoE 专家模型** | **Qwen4 35B-A3B**、**DeepSeek-V4.1-Flash-1214**、**GLM-5.3-Flash**、**Gemma 4 26B-A4B IT**、**MiniCPM5 15B-A2.5B**、**Mistral 5 Nano（NemoChonk 95B-A7B）** | 专家缓存、CPU/GPU 混合专家放置、固定专家预算、多卡专家缓存切分；NemoChonk 采用三残差流 + GDP 线性注意力 + 512 专家潜空间 MoE |
| **Qwen3.8 系列** | Qwen3.8-Flash-Next、Qwen3.8-27B | Qwen3.8-Flash-Next 之后的新款；混合/稠密架构 |
| **其它支持的架构** | Qwen3 / Qwen3-MoE / Qwen3-VL、Gemma 4、GLM-5-next、DeepSeek-V4.1、GigaChat 4、Hy4-flash、Inkling 2、Kolibri 1.1、Raon-1 mini、Muse Glimmer、Kazet 等 | 具体见 `src/config.rs` 的 `OWN_ARCHS` 与各模型模块 |
| **语音** | **Qwen3-ASR 0.6B**（Q8_0 + mmproj）、**Qwen3-TTS 1.7B**（`qwen3_tts_talker.Q4_K_M.gguf` / `qwen3_tts_predictor.Q4_K_M.gguf` / `qwen3_assets.Q4_K_M.gguf` + shared mtmd / tokenizer / 952 音色） | `asr` / `tts` 子命令 |
| **嵌入 / 多模态** | EmbeddingGemma 2 + Gemma4V（`embed`），视觉模型 + `--mmproj` | `/v1/embeddings`、视觉对话 |

通用要求：

- 标准 GGUF 文件（含可用的分词器与支持的架构）；分片模型（`-00001-of-0000N.gguf`）可自动识别分片组。
- 视觉模型可搭配 `--mmproj` 投影器；推测解码可配 `--draft-model` / MTP。
- 模型可放在模型目录（含两级子目录）、从 Hugging Face / llama.cpp 缓存发现，或通过 `--model` / `POST /api/load {"path": ...}` 指定任意路径。

## 2. 推荐量化怎么选

| 场景 | 推荐量化 | 说明 |
|---|---|---|
| MoE（Qwen4 / DeepSeek-V4.1 / GLM-5.3 / Gemma 4 / MiniCPM5） | `UD-Q4_K_M` 或 `UD-Q4_K_XL` | Unsloth 动态量化；多分片文件会自动整组下载 |
| Mistral 5 Nano（NemoChonk 95B-A7B） | `UD-Q2_K_XL` / `UD-IQ2_XXS`（CUDA） | 2/3-bit 量化不保留原始 MXFP4 专家，CUDA 可直接运行；`UD-Q4_K_XL` / `UD-Q8_K_XL` 保留 MXFP4 专家，需 Vulkan/HIP 或 CPU 路径（`STRATA_DS_GPU=0`）。1M 上下文，按显存调低 `--ctx`（如 32768） |
| RWKV-7 G1 0.1B（router / JEV 情绪头） | `Q8_0` | 模型库收录 `Q4_K_M` / `Q8_0`；实测 Q4_K_M 8 条情绪测试 top-1 掉到 7/8，Q8_0 为 8/8，路由与情绪特征建议 Q8_0 |
| RWKV-7 G1d / G1n 全系列（0.1B–13.3B） | `Q4_K_M`（默认推荐）/ `Q8_0`（精度优先） | 0.1B / 0.4B 为 G1d（Ai00-X 自维护 `cgisky/ai00-x-gguf · rwkv-g1-gguf/`），1.5B–13.3B 为 G1n（官方 GGUF 仓库 `shoumenchougou/RWKV7-G1n-*`）；每个尺寸均提供 `Q4_K_M` / `Q8_0`，7.2B / 13.3B 另含 `Q6_K`；K-IMMA 优化后 Q4_K_M B=256 达到 Q8_0 的 ~97%，权重省 ~42% |
| RWKV-7 G1n 2.9B | `Q4_K_M`（单流最快）/ `Q8_0`（精度优先） | 主力均衡尺寸，适合本地对话、写作与角色扮演 |
| EmbeddingGemma 2（向量） | `UD-Q4_K_XL` | `ai00-engine embed` 提供 OpenAI 形状 `/v1/embeddings`（默认 127.0.0.1:8093），支持文本 / 多模态嵌入 |
| Qwen3.8-Flash-Next（稠密） | `UD-Q4_K_XL` | 质量与体积均衡 |

> 量化文件命名中带 `UD-` 前缀为 Unsloth Dynamic 量化；`Q4_K_M` / `Q5_K_M` / `Q6_K` / `Q8_0` / `F16` 等为 llama.cpp 兼容 K-quant。

## 3. 内置 GGUF 模型库（大模型库）

内置目录由仓库内 [library/gguf.json](../../library/gguf.json) 维护（`serve::LIBRARY` 编译期内嵌），仅收录经过验证、本引擎主要支持的仓库；Qwen3.8-Flash-Next 之前的旧款不再列出。当前共 14 条，按 `sections` 分组：**RWKV-7 G1 系列优先**（0.1B–13.3B 全尺寸，G1d / G1n，各含 `Q4_K_M` / `Q8_0`，7.2B / 13.3B 另含 `Q6_K`）→ **向量模型**（EmbeddingGemma 2）→ **MoE 专家模型** → **其他大模型**：

| # | 分类 | 模型 | 仓库 | 推荐量化 | 可用量化 | 推荐显存 / 内存 | 标签 |
|---:|---|---|---|---:|---|---|---|
| 1 | RWKV-7 G1d / G1n 系列 | **RWKV-7 G1d 0.1B** | `cgisky/ai00-x-gguf`（`rwkv-g1-gguf/`） | `Q4_K_M` | `Q4_K_M` / `Q8_0` | 1 GB / 2 GB | 官方、RWKV-7、G1、G1d、超轻量、路由/情绪 |
| 2 | RWKV-7 G1d / G1n 系列 | **RWKV-7 G1d 0.4B** | `cgisky/ai00-x-gguf`（`rwkv-g1-gguf/`） | `Q4_K_M` | `Q4_K_M` / `Q8_0` | 2 GB / 4 GB | 官方、RWKV-7、G1、G1d、轻量、端侧 |
| 3 | RWKV-7 G1d / G1n 系列 | **RWKV-7 G1n 1.5B** | `shoumenchougou/RWKV7-G1n-1.5B-GGUF` | `Q4_K_M` | `Q4_K_M` / `Q8_0` | 4 GB / 8 GB | 官方、RWKV-7、G1、G1n、轻量、通用 |
| 4 | RWKV-7 G1d / G1n 系列 | **RWKV-7 G1n 2.9B** | `shoumenchougou/RWKV7-G1n-2.9B-GGUF` | `Q4_K_M` | `Q4_K_M` / `Q8_0` | 4 GB / 8 GB | 官方、RWKV-7、G1、G1n、均衡、通用 |
| 5 | RWKV-7 G1d / G1n 系列 | **RWKV-7 G1n 7.2B** | `shoumenchougou/RWKV7-G1n-7.2B-GGUF` | `Q4_K_M` | `Q4_K_M` / `Q6_K` / `Q8_0` | 8 GB / 16 GB | 官方、RWKV-7、G1、G1n、高质量、长上下文 |
| 6 | RWKV-7 G1d / G1n 系列 | **RWKV-7 G1n 13.3B** | `shoumenchougou/RWKV7-G1n-13.3B-GGUF` | `Q4_K_M` | `Q4_K_M` / `Q6_K` / `Q8_0` | 16 GB / 32 GB | 官方、RWKV-7、G1、G1n、旗舰、工作站/服务器 |
| 7 | 向量模型 | **EmbeddingGemma 2** | `unsloth/embeddinggemma-2-GGUF` | `UD-Q4_K_XL` | `UD-Q4_K_XL` / `Q8_0` | 1 GB / 2 GB | 向量、嵌入、检索、多模态、EmbeddingGemma |
| 8 | MoE | **Qwen4 35B-A3B** | `unsloth/Qwen4-35B-A3B-GGUF` | `UD-Q4_K_M` | `UD-Q4_K_M` | 24 GB / 64 GB（全量 GPU 建议 40–48 GB 显存） | MoE、首选、旗舰、高吞吐 |
| 9 | MoE | **DeepSeek-V4.1-Flash-1214** | `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` | `UD-Q4_K_XL` | `UD-Q4_K_XL` | 80 GB / 512 GB（服务器级，多卡） | MoE、长上下文、Agent、服务器级 |
| 10 | MoE | **GLM-5.3-Flash** | `unsloth/GLM-5.3-Flash-GGUF` | `UD-Q4_K_XL` | `UD-Q4_K_XL` | 48 GB / 256 GB（24 GB + 专家卸载） | MoE、中文、Agent |
| 11 | MoE | **Gemma 4 26B-A4B IT** | `unsloth/gemma-4-26B-A4B-it-GGUF` | `UD-Q4_K_M` | `UD-Q4_K_M` | 24 GB / 32 GB（16 GB 可运行） | MoE、Gemma 4、通用 |
| 12 | MoE | **MiniCPM5 15B-A2.5B** | `openbmb/MiniCPM5-15B-A2.5B-GGUF` | `Q4_K_M` | `Q4_K_M` | 12 GB / 16 GB | MoE、官方、轻量高吞吐 |
| 13 | MoE | **Mistral 5 Nano (NemoChonk 95B-A7B)** | `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` | `UD-Q2_K_XL` | `UD-IQ2_XXS` / `UD-Q2_K_XL` / `UD-IQ3_XXS` / `UD-Q3_K_XL` / `UD-Q4_K_XL` / `UD-Q8_K_XL` | 24 GB / 64 GB（32–48 GB 内存 + 专家卸载；UD-IQ2_XXS 约 25 GiB） | MoE、Mistral 5、NemoChonk、1M 上下文、推理强度 |
| 14 | 其他大模型 | Qwen3.8-Flash-Next | `unsloth/Qwen3.8-Flash-Next-GGUF` | `UD-Q4_K_XL` | `UD-Q4_K_XL` | 48 GB / 128 GB（24 GB + 专家卸载） | 旗舰、Agent、长上下文 |

> RWKV-7 G1 六个尺寸：1.5B / 2.9B / 7.2B / 13.3B 取自官方 GGUF 合集 `shoumenchougou/rwkv7-gxx-gguf` 的 **G1n** 仓库（`shoumenchougou/RWKV7-G1n-*-GGUF`，ctx 65536）；0.1B / 0.4B 为 **G1d**（ctx 8192），由 Ai00-X 官方仓库 `cgisky/ai00-x-gguf` 的 `rwkv-g1-gguf/` 自维护（源权重 BlinkDL/rwkv7-g1 的 G1d，用最新 rwkv-pth-to-gguf + gguf 0.19.0 生成）；每个尺寸提供 `Q4_K_M` / `Q8_0`，7.2B / 13.3B 另含 `Q6_K`（官方仓库还提供 Q5_K_M / FP16，模型库卡片只列精选量化）；点击「查看 GGUF 文件」可按推荐量化优先选择具体文件下载。
>
> 官方自有模型仓库 **`cgisky/ai00-x-gguf`**（量化标记 **Ai00-X**）：按模型分目录、量化文件同目录以文件名区分、共用资源集中在模型目录的 `shared/`，收录 Qwen3.8 27B、RWKV-7 G1 0.1B/0.4B GGUF（`rwkv-g1-gguf/`）、Qwen3-ASR 0.6B、Qwen3-TTS 1.7B 与 952 音色库。
>
> 向量模型 **EmbeddingGemma 2** 取自 Unsloth 官方 GGUF 仓库 `unsloth/embeddinggemma-2-GGUF`（`UD-Q4_K_XL` / `Q8_0`，图像多模态嵌入另配仓内 `mmproj-Q8_0.gguf`），由 `ai00-engine embed` 提供 OpenAI 形状 `/v1/embeddings` 接口（默认 `127.0.0.1:8093`）。
>
> **Mistral 5 Nano（NemoChonk 95B-A7B）** 取自 Unsloth GGUF 仓库 `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`（上游 `mistralai/NemoChonk-Nano-95B-A7B-Preview`，95.2B 总参数 / 6.7B 激活，1M 上下文，推理强度 `low` / `high` / `max` 默认 `high`，推荐采样 `temp=1.0, top_p=1.0, min_p=0.005`）。本引擎以独立 `nemochonk` 路径原生加载（三残差流、GDP 线性注意力 + 带闪电索引的稀疏注意力、512 专家潜空间 MoE + 1 共享专家、Tekken 分词器），支持流式对话、思考过程拆分（`reasoning_content`）、工具调用与 low/high/max 三档推理强度；图像输入（`--mmproj`）暂未接入。独立 MTP 草稿头 `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`（约 3.3 GiB，仓库根目录；`mtp/` 下另有 BF16 副本）已接入推测解码：与主模型放在同一目录后，以加载选项 MTP ≥ 2（或 `--mtp-model <路径>`、`STRATA_NEMO_MTP=1`）开启，`mtp = 0` 关闭；共享预设的 `mtp = 1` 会自动发现草稿头但不启用，保持默认普通解码。MTP 专家为 MXFP4，CUDA 下自动保留在 host 走 CPU（`nemochonk/forward.rs` 对无 GPU kernel 的专家类型使用 host-only 路径）。实测（RTX 2080 Ti 22 GB、UD-IQ2_XXS、ctx 32768、temp 1.0）：普通快速解码约 21–32 tok/s（`STRATA_NEMO_FAST=1` 现为 NemoChonk 默认，可用环境变量设为 0 关闭），MTP（k=3）草稿接受率约 43–51%，但解码约 10–16 tok/s —— 该配置下专家部分在 CPU、受内存带宽限制，推测解码未带来加速，建议默认关闭 MTP，仅在算力富余或全量 GPU 驻留时尝试。注意 `UD-Q4_K_XL` / `UD-Q8_K_XL` 保留原始 MXFP4 专家，当前 CUDA 后端无 MXFP4 kernel，CUDA 下请选择 `UD-IQ2_XXS` / `UD-Q2_K_XL` / `UD-IQ3_XXS` / `UD-Q3_K_XL`；1M 上下文与 KV / 递归状态按 `--ctx` 分配，建议按显存设置（如 16384–32768）。
>
> 推荐配置为包含模型权重 + 常规 KV 缓存的推荐值；MoE 模型可配合 CPU/GPU 专家卸载在更小显存运行，表中显存已考虑该场景，备注给出全量 GPU 建议。Console 模型库卡片会直接显示每项的推荐显存/内存。文件大小据对应 Hugging Face 仓库推荐量化实际分片统计（Qwen4 UD-Q4_K_M ≈ 32.8 GiB、Gemma 4 UD-Q4_K_M ≈ 16 GiB、MiniCPM5 Q4_K_M ≈ 8.7 GiB、Qwen3.8-27B UD-Q4_K_M ≈ 15.8 GiB、GLM-5.3-Flash UD-Q4_K_XL ≈ 186 GiB、Qwen3.8-Flash-Next UD-Q4_K_XL ≈ 104 GiB、DeepSeek-V4.1-Flash-1214 UD-Q4_K_XL ≈ 472 GiB、Mistral 5 Nano UD-Q2_K_XL ≈ 35.7 GiB / UD-IQ2_XXS ≈ 24.9 GiB、RWKV-7 G1 Q4_K_M：0.1B ≈ 133 MB / 0.4B ≈ 301 MB / 1.5B ≈ 0.99 GB / 2.9B ≈ 1.88 GB / 7.2B ≈ 4.51 GB / 13.3B ≈ 8.39 GB）。

顶层分类元数据与条目字段：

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
      "tags": ["官方", "RWKV-7", "G1", "G1n", "均衡", "通用"],
      "description": "..."
    }
  ]
}
```

**扩展新的模型类型**：后续接入文生图 / 文生视频时，按同一结构新增 `library/image.json`、`library/video.json`（各自声明 `kind / kind_name / sections`），在 `serve.rs` 增加内嵌常量与 `GET /api/{image,video}/library`，Console 模型管理页加对应标签与分组渲染即可（`renderLibrary` / `renderAudio` 已使用通用的 `sections` 分组模式）。

## 4. Console 模型管理

### 大模型库标签

- 按 `sections` 分组渲染（**RWKV-7 G1d / G1n 系列 / 向量模型 / MoE 专家模型 / 其他大模型**，自定义收藏归入「自定义」组），每组带分组标题、数量与说明；
- 卡片展示名称、仓库、来源、**官方 / MoE 徽标**、参数规模、推荐量化（`quant` 高亮）、全部可用量化（`quants`，含 `Q4_K_M` / `Q8_0` 等）与标签；
- 顶部筛选 chips：**全部 / 官方 / MoE / 各来源**；搜索框匹配名称、仓库、家族、参数、量化（含全部可用量化）、分类、标签与描述（支持搜索 `moe`、`官方`、`G1`、`Q8_0` 等）；
- 「查看 GGUF 文件」调用 `POST /api/hf/files` 查询仓库文件并按推荐量化排序，可直接下载；
- 「收藏到模型库」把任意 `owner/name` 添加为自定义条目；自定义卡片带「自定义」徽标，可「移出自定义库」。

### 下载模型

- 输入仓库 `owner/name` 或完整链接（支持 `huggingface.co` / `hf-mirror.com` 链接自动归一化）；
- 查询后展示 `.gguf` 文件下拉（推荐量化优先，其次按大小）；
- 下载中显示进度条、已下载/总大小、实时速度，可取消；分片模型自动下载整组 `-00001-of-0000N` 文件；
- 取消后保留 `.part` 文件，下次续传；
- 服务端通过 `HF_ENDPOINT` 选择镜像（如 `https://hf-mirror.com`），`HF_TOKEN` 用于受限/私有仓库。

### 已下载管理标签

- 显示模型目录路径、已下载数量与合计大小；
- 支持搜索本机模型（按 id / 文件名）、加载/卸载模型、按路径加载；
- 模型目录内的已下载 GGUF 提供「删除」按钮：
  - 仅允许模型目录内的相对 `.gguf` 路径（`POST /api/models/delete`）；
  - 正在运行的模型需先卸载（409），运行中删除按钮禁用；
  - 外部绝对路径、`hf/...` 与 `llama.cpp/...` 缓存模型不提供删除；
  - 删除成功后自动清理空的仓库子目录（不删除模型根目录），并返回释放字节数。

## 5. 模型目录与自定义库

- 默认模型目录：Windows `%LOCALAPPDATA%\ai00_engine\models`，其它 `~/.local/share/ai00_engine/models`；可用 `--models-dir` 指定。
- 自动发现：模型目录（两层子目录）、Hugging Face hub 缓存（`~/.cache/huggingface/hub`、`HF_HUB_CACHE`、`HF_HOME`）、llama.cpp 缓存（`~/.cache/llama.cpp`、`LLAMA_CACHE`）。
- 自定义模型库：`ai00-library.json` 位于模型目录下，保存通过 Console / `POST /api/library` 收藏的仓库，升级引擎不覆盖，可随时移除。
- 下载目录结构：`模型目录/{owner}/{file}`（子目录模型保留文件名），例如 `models/shoumenchougou/rwkv7-g1n-2.9b-Q4_K_M.gguf`，在 `/api/models` 中 id 为 `shoumenchougou/rwkv7-g1n-2.9b-Q4_K_M.gguf`。
- 模型库列表接口：`GET /api/library`；收藏/移除见 [API.md](API.md)。

## 6. 语音模型库（ASR / TTS，Ai00-X 官方语音库）

Console「模型管理 → 语音模型」单独管理 **Ai00-X 官方语音库**（Hugging Face 官方仓库 `cgisky/ai00-x-gguf`，量化标记 **Ai00-X**，目录定义在 [`library/audio.json`](../../library/audio.json)，顶层 `kind: "voice"`、`sections: asr / tts`），只收录自家验证过的语音模型与官方预置音色；标签内按 **语音识别 ASR** / **语音合成 TTS** 分区展示，一键安装后自动出现在 ASR / TTS 演示页：

| # | 模型 | 类型 | 量化 | 推荐显存 / 内存 | 安装内容 |
|---:|---|---|---|---|---|
| 1 | **Qwen3-ASR 0.6B** | ASR | `Q8_0` | 2 GB / 4 GB | `asr/Qwen3-ASR-0.6B/Qwen3-ASR-0.6B-Q8_0.gguf` + `mmproj-Qwen3-ASR-0.6B-Q8_0.gguf`（约 0.99 GB） |
| 2 | **Qwen3-TTS 1.7B** | TTS | `Q4_K_M` | 4 GB / 8 GB | `qwen3_tts_talker/predictor/assets.Q4_K_M.gguf` + `shared/mtmd` 解码器 + `shared/tokenizer/tokenizer.json` + `shared/preset_speakers.zip`（**952 个精选音色**，约 15.2 MB 压缩包，解压为 `preset_speakers/<9 类>/`，共约 1.76 GB） |

**官方仓库目录**（`cgisky/ai00-x-gguf`，按模型分目录、量化同目录以文件名区分、共用资源放模型目录的 `shared/`）：
- `asr/Qwen3-ASR-0.6B/`、`tts/Qwen3-TTS-1.7B/`（量化文件）+ `tts/Qwen3-TTS-1.7B/shared/`（`mtmd/`、`tokenizer/`、`preset_speakers.zip`、`preset_speakers.index.json`）、`llm/Qwen3.8-27B/`。
- 音色库 952 个（`dialect` 22 / `female_child` 99 / `female_youth` 191 / `female_mid` 68 / `female_old` 12 / `male_child` 8 / `male_youth` 127 / `male_mid` 397 / `male_old` 28），默认音色 `female_youth/0024`；每个音色 JSON 含 `name / gender / age / dialect / description / ref_text / audio_codes / speaker_embedding(2048)`。

- 安装位置：`模型目录/audio/asr/Qwen3-ASR-0.6B/` 与 `模型目录/audio/tts/Qwen3-TTS-1.7B/`；TTS 安装后量化文件平铺（`qwen3_tts_talker.Q4_K_M.gguf` 等），`shared/` 中的 `mtmd/`、`tokenizer/`、`preset_speakers/` 映射到模型目录根下，布局与 `ai00-engine asr` / `ai00-engine tts --quant q4_k_m` 直接兼容；音色 zip 下载后自动解压并清理压缩包；支持断点续传（`.part`）与取消。
- 语音演示页一键「启动服务 / 停止服务」：console 用当前可执行文件拉起 `ai00-engine asr` / `tts` 子进程（默认端口 8091 / 8092），也可手动启动后用环境变量 `AI00_ASR_URL` / `AI00_TTS_URL` 指向任意地址；`AI00_ASR_MODEL_DIR` / `AI00_TTS_MODEL_DIR` 可覆盖模型目录（使用外部已有模型目录时不会提供在线删除）。
- TTS 演示页的音色列表直接读取已安装 TTS 模型目录的 `preset_speakers/**.json`（共 952 个，按 9 类分组 + 搜索，支持官方 `spk_id/spk_emb` 与桌面端 `ref_text/audio_codes/speaker_embedding` 两种格式）。
- 相关接口：`GET /api/audio/library`、`POST /api/audio/install`、`POST /api/audio/delete`、`GET /api/audio/status`、`POST /api/audio/start`、`POST /api/audio/stop`、`GET /api/audio/voices`、`POST /api/audio/asr`、`POST /api/audio/tts`，详见 [API.md](API.md)。
