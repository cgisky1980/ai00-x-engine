[简体中文](MODELS.md) · [English](../en/MODELS.md) · [文档索引](../../README.md)

# 模型支持与 GGUF 模型库

本页是引擎模型支持的唯一权威说明：第 1 节按架构列出全部支持的模型族（含 `general.architecture` 取值与限制），
第 2 节给出量化选择建议，第 3 节是内置模型库目录（与 `library/gguf.json` 一致），第 4–6 节说明 Console 模型管理、
模型目录与语音 / 向量 / GUI 模型。

## 1. 支持的模型族

引擎按 GGUF 的 `general.architecture` 原生加载标准 GGUF，分为两条加载路径：

- **主引擎路径**（`src/config.rs` 架构表，外加 `rwkv7` 专用路径）：统一前向与 GPU 服务栈，支持 `--parallel` 多槽并发、
  KV 量化（`q8` / `q4` / `q2` / `turbo*`）、MTP / DFlash / EAGLE3 / n-gram 推测解码、`--mmproj` 视觉、`--router` 多模型路由、
  `/v1/messages`、工具调用与 KVMem。
- **独立路径**（`OWN_ARCHS`，各模型模块自己的 forward / server，外加 `kazet`、`rwkv7`）：**一次只处理一个请求**、
  仅 `/v1/chat/completions`（无 `/v1/messages`）、`/slots` 与 `/v1/vram` 返回 501、`calibrate` 只测 prefill chunk；
  其中只有 Inkling 2 与 NemoChonk 使用采样参数（`temperature / top_k / top_p / min_p / seed`），其余独立路径为贪婪解码
  （`logit_bias` 与 `grammar` 仍可用）。

### 1.1 架构总表

| 类别 | `general.architecture` | 代表模型 | 模态 | 推理强度 | 说明 |
|---|---|---|---|---|---|
| **RWKV-7** | `rwkv7` | G1d 0.1B / 0.4B、G1n 1.5B / 2.9B / 7.2B / 13.3B、G1M 3B | 文本 | — | CPU / CUDA / Vulkan；批量解码（Q8_0 / Q4_K / Q5_K / Q6_K 走 int8 Tensor Core IMMA）、`bench-rwkv`、`features` / `hidden`、Console「RWKV 实验室」 |
| **Qwen 系列**（主引擎） | `qwen3`、`qwen3moe`、`qwen3vl` | Qwen3 / Qwen3-MoE / Qwen3-VL | 文本；`qwen3vl` 支持图像 / 视频（`--mmproj`） | none / high | 经典 Qwen3 稠密 / MoE / VL；`qwen3vl` 使用 M-RoPE 与 `qwen3vl_merger` 投影器 |
| | `qwen3next` | Qwen3-Next | 文本 | none / high | DeltaNet + 全注意力混合 |
| | `qwen35`、`qwen35moe` | Qwen3.5 / Qwen3.6 / Qwen3.8-27B 系列（稠密 / MoE） | 文本；支持 `--mmproj` 视觉 | none / high | DeltaNet + 全注意力混合、逐头输出门控、M-RoPE |
| | `qwen4exp` | Qwen4 35B-A3B、Qwen3.8-Flash-Next | 文本 | `off` / `low` / `high` / `xhigh` | 混合 DeltaNet + hyper-connections + PLE（n-gram 表）+ QSA 稀疏索引注意力；支持 MTP、KVMem（视图内 dense 近似） |
| | `flint` | Recursive Flint 1.0 / 1.1（40B-A2.5B） | 文本 | none / high | Qwen 风格注意力 + 滑窗、逐头 QK-norm、attention sinks、sigmoid 路由；Flint 工具模板 |
| | `sensenova_loop` | SenseNova-Loop-9B | 文本 + 图像（`--mmproj`） | none / high | Qwen3.5 风格混合 + 中间层循环共享权重 + mHC 双流 Sinkhorn 路由；prefill 逐 token（较慢） |
| | `minicpm5_moe` | MiniCPM5 15B-A2.5B | 文本 | none / high | 注意力门控、sigmoid 路由 + 归一化权重、DFlash 草稿 |
| | `spark2_5` | Spark-X2.6 1.7B / 4B | 文本 | none / high | 合并 QKV、逐头门控、混合滑窗 / 全注意力（逐层 RoPE）；GPU 单槽、关闭推测解码；Spark 工具模板 |
| **Gemma 4** | `gemma4` | Gemma 4（26B-A4B IT 等，稠密或 MoE） | 文本 + 图像（`--mmproj`） | —（贪婪） | 滑窗 + 全注意力、稠密 FFN 与路由专家并存（或无路由纯稠密）、logit softcap |
| **GLM** | `glm5-next` | GLM-5.3-Flash | 文本 | —（贪婪） | KDA（Kimi Delta Attention）与 DSA（MLA + k-pool 索引）混合 + NextN MTP 块 |
| **DeepSeek** | `deepseek41` | DeepSeek-V4.1-Flash-1214 | 文本 + 图像（`--mmproj`） | —（贪婪） | 滑窗 / CSA / HCA 压缩注意力、专家缓存、CPU/GPU 混合放置（`STRATA_DS_GPU` 系列变量） |
| **Hy4** | `hy_v4_flash` | Tencent Hy4-flash（220B-A12B）、Hy4.1-flash | 文本 | —（贪婪） | iHC 超连接、门控 MLA 注意力与 sinks、LatentMoE + Engram；模型原生支持图像，本引擎图像输入暂未接入 |
| **Kolibri** | `kolibri1` | Aleph Alpha Kolibri 1.1（75B-A3.4B，GGUF 名 Bienenelfe-1.1） | 文本 | none / low / medium / high | 滑窗层 + 稀疏索引层（K/V 按 NVFP4 舍入）、前段稠密 + sigmoid MoE |
| **GigaChat 4** | `gigachat4` | GigaChat 4 37B-A4B | 文本 | —（贪婪） | 3 层 Gated DeltaNet + 1 层 MLA（闪电索引）、gated RMSNorm、稠密 + sigmoid MoE、内置 MTP 层（`--mtp` 单 token 草稿） |
| **Inkling 2** | `inkling2_loop`、`inkling2` | Inkling 2 Mini（26.4B-A3.4B） | 文本 + 图像（`--mmproj`） | none / minimal / low / medium / high / xhigh | 24 层中 12 层循环 3 次、128 专家选 8、1M 上下文；支持采样、DSpark 草稿（`--draft-model`）与 `--spec-type`；多卡 `--device 0,1` 需显式开启 |
| **Raon** | `raon1` | KRAFTON Raon-1 mini（28.8B-A4.3B） | 文本 | GGUF 内置档位（默认 none / high） | 18 层 RDA 线性注意力 + 7 层门控 NoPE MLA、4 流 mHC、SiTU-GLU、逐层推理强度引导；DFlash 草稿 |
| **NemoChonk** | `nemochonk` | Mistral 5 Nano（NemoChonk 95B-A7B Preview） | 文本 | low / high / max（默认 high） | 三残差流、GDP 线性注意力 + 带闪电索引的稀疏注意力、512 专家潜空间 MoE + 1 共享、Tekken 分词器；支持采样；独立 MTP 草稿头（opt-in，[详见](#nemochonk-说明)） |
| **Muse Glimmer** | `muse-glimmer` | Muse Glimmer 1.5 30B | 文本 + 图像（`--mmproj`） | none / low / medium / high / xhigh | 稠密 30B、SWA `[L,L,L,G]`、门控注意力、QK-norm、NORM RoPE、logit softcap；DFlash2 草稿（`--draft-model`） |
| **Kaze** | `kazet` | Kaze-T1 | 文本 | none | 极小 CPU 文本模型；512 token 窗口、最大上下文 2048；`bench --pp` 默认 `32,384` |

主引擎还附带两项通用能力：

- **Hadamard 旋转权重**：带 `prism.hadamard.*` 元数据的文件（PrismML Ternary Bonsai 2 稠密模型、agentionai Gyro 的
  TQ2_T / TQK6 / TQK7 等）在加载时按元数据折叠旋转，无需单独转换。
- **KVMem（KV 工作区虚拟化）**：`serve --kvmem` 把超出 `--ctx` 的长历史放进主机内存（可溢出到磁盘 `STRATKM` 文件）的
  KV 块仓库，每步按 Mean-K 挑选紧凑视图重建后重放。当前要求主引擎单槽（`--parallel 1`）、F16 / Q8 / Q4 / Q2 / Q5 KV、
  纯文本，已适配 Qwen4（`qwen4exp`）与 Spark（`spark2_5`）；限制、参数与可观测性见 [KVMEM.md](KVMEM.md)。

<a id="nemochonk-说明"></a>

#### NemoChonk（Mistral 5 Nano）说明

- 架构：三残差流、GDP 线性注意力 + 稀疏注意力（闪电索引）、512 专家潜空间 MoE + 1 共享专家、Tekken 分词器；1M 上下文，
  推理强度 `low` / `high` / `max`（默认 `high`），推荐采样 `temp=1.0, top_p=1.0, min_p=0.005`。
- 独立 MTP 草稿头 `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`（约 3.3 GiB，仓库根目录；`mtp/` 下另有 BF16 副本）
  放在主模型同目录后，用加载选项 MTP ≥ 2（或 `--mtp-model <路径>`、`STRATA_NEMO_MTP=1`）开启，`mtp = 0` 关闭；
  共享预设的 `mtp = 1` 只发现草稿头但不启用。MTP 专家为 MXFP4，CUDA 下自动走 CPU（host-only）路径。
- 实测（RTX 2080 Ti 22 GB、UD-IQ2_XXS、ctx 32768、temp 1.0）：普通快速解码约 21–32 tok/s
  （`STRATA_NEMO_FAST=1` 现为默认，设 0 可关闭）；MTP（k=3）草稿接受率约 43–51%，但解码约 10–16 tok/s ——
  该配置下专家部分在 CPU、受内存带宽限制，推测解码未带来加速，建议默认关闭，只在算力富余或全量 GPU 驻留时尝试。
- 量化：`UD-Q4_K_XL` / `UD-Q8_K_XL` 保留原始 MXFP4 专家，CUDA 后端无 MXFP4 kernel；CUDA 下请选
  `UD-IQ2_XXS` / `UD-Q2_K_XL` / `UD-IQ3_XXS` / `UD-Q3_K_XL`（或改用 Vulkan / HIP / `STRATA_DS_GPU=0`）。
- 1M 上下文与 KV / 递归状态按 `--ctx` 分配，按显存设置（如 16384–32768）；图像输入暂未接入。

### 1.2 通用要求

- 标准 GGUF 文件（含可用的分词器与支持的架构）；分片模型（`-00001-of-0000N.gguf`）自动识别为整组。
- 视觉模型搭配 `--mmproj` 投影器（支持 `qwen3vl_merger`、`gemma4v` / `gemma4uv`、`glm4v`、`inkling2v`、`deepseek41v`、
  `muse-glimmer-1.5` 投影器类型）；推测解码可用 `--draft-model`（DFlash / DFlash2 / DSpark / EAGLE3）或 MTP（`--mtp` / `--mtp-model`）。
- 模型可放在模型目录（两层子目录）、HF / llama.cpp 缓存，或通过 `--model` / `POST /api/load {"path": ...}` 指定任意路径。
- 不在上表的架构会被拒绝，并报 `unsupported architecture '<arch>'`（`serve` 的模型列表也会过滤掉无法加载的 GGUF）。

### 1.3 语音 / 向量 / GUI 模型（非 LLM 入口）

| 类别 | 入口 | 模型 | 说明 |
|---|---|---|---|
| 语音识别 ASR | `asr` | **Qwen3-ASR 0.6B / 1.7B**（Q8_0 / BF16 + mmproj） | `POST /v1/asr`：16 kHz 单声道 f32le PCM → 文本；文本侧架构须为 `qwen3vl` 或 `qwen3`；支持 CUDA / Vulkan（融合 ASR）与 CPU |
| 语音识别 ASR（TinyASR） | `asr` | **TinyASR**（`<model-dir>` 下 `.tzf` / `.tzf.gz` 语言包 + `silero_vad.onnx`，可选 `tinylid` / `tinypar`） | 端侧 INT4 Zipformer / Zapformer 多语言识别，约 30–40 MiB / 语言包、**恒为 CPU**；`POST /v1/asr` 同协议，`language` 接受代码 / 英文名 / BCP-47，省略时 tinylid 自动识别语种；`AI00_ASR_ENGINE=tinyasr\|qwen` 强制后端 |
| 语音合成 TTS（Qwen） | `tts` | **Qwen3-TTS 1.7B**（talker / predictor / assets + shared mtmd / tokenizer + 952 音色） | `POST /v1/tts`：JSON → 24 kHz 单声道 f32le PCM，`stream=true` 流式；`--gpu` 支持 GPU 采样与 Code2Wav 加速 |
| 语音合成 TTS（mili） | `tts` | **mili-tts**（`<model-dir>/mili/` 下 trunk GGUF + `*.film.gguf` 音色 + 可选 `yomi`，及独立中文单音色 GGUF） | 中英双语 FiLM 音色（suqing / linxi / luchuan）与独立中文音色（`zh-l1-1`）；24 kHz，**恒为 CPU**；`GET /v1/voices` 音色列表，`GET /` 内置试听页；`AI00_TTS_ENGINE=mili\|qwen` 可强制后端 |
| 向量 / 多模态嵌入 | `embed` | **EmbeddingGemma 2**（`gemma-embedding2`）+ Gemma4V（mmproj） | `POST /v1/embeddings`（OpenAI 形状；字符串或 `{prompt_string, multimodal_data}`）；文本 / 图像嵌入 |
| 界面检测 / OCR | `gui-parse` / `gui-pack` | **UITag + ScreenParser（YOLO）+ PP-OCRv5 Mobile**（`ai00-gui-v3-f16.gguf`） | 进程内 CUDA / Vulkan 推理，无 NCNN / Python 依赖；`--stream` 常驻与增量区域推理；详见 [GUI-Vulkan.md](../GUI-Vulkan.md) |

### 1.4 MiniCPM-o 5.5 全模态（`ai00-omni`）

| 组件 | 文件（`openbmb/MiniCPM-o-5_5-gguf`） | 说明 |
|---|---|---|
| 文本主干 | `MiniCPM-o-5_5-Q4_K_M.gguf` | `qwen35moe`（35B-A3B：40 层 / 256 专家选 8 / 隐 2048 / 256K ctx），复用主引擎 `qwen35moe` 加载与 M-RoPE |
| 视觉 | `vision/MiniCPM-o-5_5-vision-F16.gguf` | `minicpmo5` 投影器（SigLIP2 + Resampler）与 llava-uhd 切图（`--mmproj`） |
| 音频理解 | `audio/MiniCPM-o-5_5-audio-F16.gguf` | Whisper 编码器 + 2048 维投影（`--audio-mmproj`），10 tokens/s、1 s 分块因果注意力 |
| 语音输出 | `tts/MiniCPM-o-5_5-tts-F16.gguf` + `tts/MiniCPM-o-5_5-projector-F16.gguf` + `token2wav-gguf/` | Talker（20 层 Llama-768，6562 码本）+ Token2Wav（Conformer 编码器 + 5 步 DiT 流匹配 + causal HiFT 声码器）；默认音色来自 `prompt_cache.gguf`（由 `default_ref_audio.wav` 生成） |
| 全双工 | 同上 | TDM 1 s 单元、`<unit> / <user_audio_slot> / <ai_spoken_slot>` 槽协议、`<|listen|>` / `<|speak|>` 决策、跨单元流式 Talker + Token2Wav |

```bash
# 单轮对话：文本 / 图像 / 音频理解
ai00-omni chat --model MiniCPM-o-5_5-Q4_K_M.gguf \
  --mmproj vision/MiniCPM-o-5_5-vision-F16.gguf \
  --audio-mmproj audio/MiniCPM-o-5_5-audio-F16.gguf \
  --image photo.jpg --audio question.wav --prompt "请描述这张图片并复述音频内容" --gpu

# 语音输出（TTS）：--speak 生成 24 kHz 单声道 WAV
ai00-omni chat --model MiniCPM-o-5_5-Q4_K_M.gguf --audio-mmproj audio/MiniCPM-o-5_5-audio-F16.gguf \
  --prompt "你好，请用一句话介绍一下你自己。" --speak \
  --tts tts/MiniCPM-o-5_5-tts-F16.gguf --tts-projector tts/MiniCPM-o-5_5-projector-F16.gguf \
  --token2wav token2wav-gguf --ref-audio default_ref_audio.wav --out-wav reply.wav --gpu

# 全双工 TDM 会话：输入按 1 s 切片逐单元处理，输出每单元 listen/speak 决策、文本与流式回复 WAV
ai00-omni duplex --model MiniCPM-o-5_5-Q4_K_M.gguf --audio-mmproj audio/MiniCPM-o-5_5-audio-F16.gguf \
  --tts tts/MiniCPM-o-5_5-tts-F16.gguf --tts-projector tts/MiniCPM-o-5_5-projector-F16.gguf \
  --token2wav token2wav-gguf --audio question.wav --out-wav stream.wav --gpu --trailing-silence 2
```

- 限制：语音输出与全双工目前走 `ai00-omni` 独立 CLI（不经 `serve` HTTP 接口）；token2wav 纯 CPU 约 0.5× 实时；全双工为音频-only 槽协议（未实现视觉单元、工具调用 / FC 协议与网络 WebSocket 服务端），音频编码在离线 CLI 中按累计 PCM 整段重编码（实时服务需增量 KV cache）。
- 细节与实测记录见 `参考/2027-01-01-ai00-engine-MiniCPM-o-5_5全模态支持-实施计划.md`。

## 2. 推荐量化怎么选

| 场景 | 推荐量化 | 说明 |
|---|---|---|
| MoE（Qwen4 / DeepSeek-V4.1 / GLM-5.3 / Gemma 4 / MiniCPM5） | `UD-Q4_K_M` 或 `UD-Q4_K_XL` | Unsloth 动态量化；多分片文件会自动整组下载 |
| Mistral 5 Nano（NemoChonk 95B-A7B） | `UD-Q2_K_XL` / `UD-IQ2_XXS`（CUDA） | 2/3-bit 量化不保留原始 MXFP4 专家，CUDA 可直接运行；`UD-Q4_K_XL` / `UD-Q8_K_XL` 保留 MXFP4 专家，需 Vulkan / HIP 或 CPU 路径（`STRATA_DS_GPU=0`）；按显存调低 `--ctx`（如 32768） |
| Recursive Flint 1.1（40B-A2.5B） | `UD-Q4_K_XL` | 约 23.4 GB，24 GB 显存 + 64 GB 内存可跑；小显存选 `UD-IQ2_XXS`（约 11.1 GB） |
| Inkling 2 Mini（26.4B-A3.4B） | `UD-Q4_K_XL` | 约 16.4 GB，24 GB 显存；低显存选 `UD-IQ2_XXS`（约 7.9 GB）；图像输入另配 `mmproj-F16.gguf` |
| Raon-1 mini（28.8B-A4.3B） | `Q4_K_M` | 约 18.3 GB，24 GB 显存；`IQ4_XS` 约 15.1 GB；配套 DFlash 草稿 |
| Kolibri 1.1（75B-A3.4B） | `Q4_K_M`（48 GB 显存）/ `IQ2_XXS`（约 17.6 GB） | 官方 GGUF 文件名 `Bienenelfe-1.1-*.gguf`；显存不足时配合专家卸载 |
| GigaChat 4 37B-A4B | `Q4_K_M` | 约 21.7 GB，24 GB 显存；**37B 权重为非商用许可** |
| Hy4-flash（220B-A12B） | `Q4_K_M`（160 GB 级显存）或 `IQ2_AH`（约 125.7 GiB） | 两分片自动整组下载；需要 256 GB 内存；服务器 / 多卡级 |
| Muse Glimmer 1.5 30B | `UD-Q4_K_XL` | 约 14.6 GB；图像输入另配 `mmproj`（Q4_K_M 约 1.55 GB / Q8_0 约 1.9 GB）；DFlash2 草稿约 1.75 GB |
| SenseNova-Loop 9B | `Q4_K_M` | 约 5.42 GB，8 GB 显存即可；图像输入另配 `mmproj`（约 0.86 GB） |
| Spark-X2.6 1.7B / 4B | `Q4_K_M` | 约 1.65 GB / 3.30 GB，2 GB / 4 GB 显存即可，CPU 也可运行；`Q8_0` 约 1.70 GB / 4.07 GB |
| RWKV-7 G1 0.1B（router / JEV 情绪头） | `Q8_0` | 模型库收录 `Q4_K_M` / `Q8_0`；实测 Q4_K_M 8 条情绪测试 top-1 掉到 7/8，Q8_0 为 8/8，路由与情绪特征建议 Q8_0 |
| RWKV-7 G1d / G1n 全系列（0.1B–13.3B） | `Q4_K_M`（默认推荐）/ `Q8_0`（精度优先） | 0.1B / 0.4B 为 G1d（Ai00-X 自维护 `cgisky/ai00-x-gguf · rwkv-g1-gguf/`），1.5B–13.3B 为 G1n（官方 GGUF 仓库 `shoumenchougou/RWKV7-G1n-*`）；每个尺寸均提供 `Q4_K_M` / `Q8_0`，7.2B / 13.3B 另含 `Q6_K`；K-IMMA 优化后 Q4_K_M B=256 达到 Q8_0 的 ~97%，权重省 ~42% |
| RWKV-7 G1n 2.9B | `Q4_K_M`（单流最快）/ `Q8_0`（精度优先） | 主力均衡尺寸，适合本地对话、写作与角色扮演 |
| EmbeddingGemma 2（向量） | `UD-Q4_K_XL` | `ai00-engine embed` 提供 OpenAI 形状 `/v1/embeddings`（默认 127.0.0.1:8093），支持文本 / 多模态嵌入 |
| Qwen3.8-Flash-Next（稠密） | `UD-Q4_K_XL` | 质量与体积均衡 |

> 量化文件命名中带 `UD-` 前缀为 Unsloth Dynamic 量化；`Q4_K_M` / `Q5_K_M` / `Q6_K` / `Q8_0` / `F16` 等为 llama.cpp 兼容 K-quant。

## 3. 内置 GGUF 模型库（大模型库）

内置目录由仓库内 [library/gguf.json](../../library/gguf.json) 维护（`serve::LIBRARY` 编译期内嵌），仅收录经过验证、
本引擎主要支持的仓库（Qwen3.8-Flash-Next 之前的旧款不再列出）。当前共 **26 条**，按 `sections` 分为 **RWKV-7 G1d / G1n
系列**（6）→ **向量模型**（1）→ **MoE 专家模型**（13）→ **其他大模型**（6）：

| # | 分类 | 模型 | 仓库 | 推荐量化 | 可用量化 | 推荐显存 / 内存 | 标签 |
|---:|---|---|---|---:|---|---|---|
| 1 | RWKV-7 G1d / G1n 系列 | **RWKV-7 G1d 0.1B** | `cgisky/ai00-x-gguf`（`rwkv-g1-gguf/`） | `Q4_K_M` | `Q4_K_M` / `Q8_0` | 1 GB / 2 GB | 官方、RWKV-7、G1、G1d、超轻量、路由/情绪 |
| 2 | RWKV-7 G1d / G1n 系列 | **RWKV-7 G1d 0.4B** | `cgisky/ai00-x-gguf`（`rwkv-g1-gguf/`） | `Q4_K_M` | `Q4_K_M` / `Q8_0` | 2 GB / 4 GB | 官方、RWKV-7、G1、G1d、轻量、端侧 |
| 3 | RWKV-7 G1d / G1n 系列 | **RWKV-7 G1n 1.5B** | `shoumenchougou/RWKV7-G1n-1.5B-GGUF` | `Q4_K_M` | `Q4_K_M` / `Q8_0` | 4 GB / 8 GB | 官方、RWKV-7、G1、G1n、轻量、通用 |
| 4 | RWKV-7 G1d / G1n 系列 | **RWKV-7 G1n 2.9B** | `shoumenchougou/RWKV7-G1n-2.9B-GGUF` | `Q4_K_M` | `Q4_K_M` / `Q8_0` | 4 GB / 8 GB | 官方、RWKV-7、G1、G1n、均衡、通用 |
| 5 | RWKV-7 G1d / G1n 系列 | **RWKV-7 G1n 7.2B** | `shoumenchougou/RWKV7-G1n-7.2B-GGUF` | `Q4_K_M` | `Q4_K_M` / `Q6_K` / `Q8_0` | 8 GB / 16 GB | 官方、RWKV-7、G1、G1n、高质量、长上下文 |
| 6 | RWKV-7 G1d / G1n 系列 | **RWKV-7 G1n 13.3B** | `shoumenchougou/RWKV7-G1n-13.3B-GGUF` | `Q4_K_M` | `Q4_K_M` / `Q6_K` / `Q8_0` | 16 GB / 32 GB | 官方、RWKV-7、G1、G1n、旗舰、工作站/服务器 |
| 7 | 向量模型 | **EmbeddingGemma 2** | `unsloth/embeddinggemma-2-GGUF` | `UD-Q4_K_XL` | `UD-Q4_K_XL` / `Q8_0` | 1 GB / 2 GB | 向量、嵌入、检索、多模态、EmbeddingGemma |
| 8 | MoE 专家模型 | **Qwen4 35B-A3B** | `unsloth/Qwen4-35B-A3B-GGUF` | `UD-Q4_K_M` | `UD-Q4_K_M` | 24 GB / 64 GB | MoE、首选、旗舰、高吞吐 |
| 9 | MoE 专家模型 | **DeepSeek-V4.1-Flash-1214** | `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` | `UD-Q4_K_XL` | `UD-Q4_K_XL` | 80 GB / 512 GB | MoE、长上下文、Agent、服务器级 |
| 10 | MoE 专家模型 | **GLM-5.3-Flash** | `unsloth/GLM-5.3-Flash-GGUF` | `UD-Q4_K_XL` | `UD-Q4_K_XL` | 48 GB / 256 GB | MoE、中文、Agent |
| 11 | MoE 专家模型 | **Gemma 4 26B-A4B IT** | `unsloth/gemma-4-26B-A4B-it-GGUF` | `UD-Q4_K_M` | `UD-Q4_K_M` | 24 GB / 32 GB | MoE、Gemma 4、通用 |
| 12 | MoE 专家模型 | **MiniCPM5 15B-A2.5B** | `openbmb/MiniCPM5-15B-A2.5B-GGUF` | `Q4_K_M` | `Q4_K_M` | 12 GB / 16 GB | MoE、官方、轻量高吞吐 |
| 13 | MoE 专家模型 | **MiniCPM-o 5.5 (Omni 35B-A3B)** | `openbmb/MiniCPM-o-5_5-gguf` | `Q4_K_M` | `Q4_K_M` | 24 GB / 32 GB | MoE、官方、全模态、视觉、语音、全双工、35B-A3B |
| 14 | MoE 专家模型 | **Mistral 5 Nano (NemoChonk 95B-A7B)** | `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` | `UD-Q2_K_XL` | `UD-IQ2_XXS` / `UD-Q2_K_XL` / `UD-IQ3_XXS` / `UD-Q3_K_XL` / `UD-Q4_K_XL` / `UD-Q8_K_XL` | 24 GB / 64 GB | MoE、Mistral 5、NemoChonk、1M 上下文、推理强度、MTP 推测 |
| 15 | MoE 专家模型 | **Recursive Flint 1.1 (40B-A2.5B)** | `unsloth/flint-v1.1-GGUF` | `UD-Q4_K_XL` | `UD-IQ2_XXS` / `UD-Q3_K_XL` / `UD-Q4_K_XL` / `UD-Q5_K_XL` / `UD-Q6_K_XL` / `Q8_0` | 24 GB / 64 GB | MoE、编码 Agent、长上下文 |
| 16 | MoE 专家模型 | **Inkling 2 Mini (26.4B-A3.4B)** | `unsloth/Inkling-2-Mini-GGUF` | `UD-Q4_K_XL` | `UD-IQ2_XXS` / `UD-Q3_K_XL` / `UD-Q4_K_M` / `UD-Q4_K_XL` / `UD-Q8_K_XL` | 24 GB / 32 GB | MoE、多模态、循环层、1M 上下文 |
| 17 | MoE 专家模型 | **Raon-1 mini (28.8B-A4.3B)** | `KRAFTON/Raon-1-mini-gguf` | `Q4_K_M` | `IQ4_XS` / `Q4_K_M` / `Q5_K_M` / `Q6_K` / `Q8_0` | 24 GB / 32 GB | MoE、韩语、长上下文、官方 |
| 18 | MoE 专家模型 | **Kolibri 1.1 (75B-A3.4B)** | `Aleph-Alpha/Kolibri-1.1-GGUF` | `Q4_K_M` | `IQ1_M` / `IQ2_XXS` / `IQ2_XS` / `Q3_K_M` / `IQ4_XS` / `Q4_K_M` / `Q5_K_M` / `Q6_K` / `Q8_0` | 48 GB / 64 GB | MoE、德语、稀疏注意力、长上下文 |
| 19 | MoE 专家模型 | **GigaChat 4 37B-A4B** | `ai-sage/GigaChat4-37B-A4B-GGUF` | `Q4_K_M` | `Q4_K_M` / `Q6_K` / `Q8_0` | 24 GB / 32 GB | MoE、俄语、1M 上下文、非商用许可 |
| 20 | MoE 专家模型 | **Hy4-flash (220B-A12B)** | `AngelSlim/Hy4-flash-GGUF` | `Q4_K_M` | `IQ2_AH` / `Q3_K` / `SPARK-4Bit` / `Q4_K_M` | 160 GB / 256 GB | MoE、1M 上下文、超大规模、服务器级 |
| 21 | 其他大模型 | **Qwen3.8-Flash-Next** | `unsloth/Qwen3.8-Flash-Next-GGUF` | `UD-Q4_K_XL` | `UD-Q4_K_XL` | 48 GB / 128 GB | 旗舰、Agent、长上下文 |
| 22 | 其他大模型 | **Qwen3.8-27B** | `cgisky/ai00-x-gguf`（`llm/Qwen3.8-27B/`） | `UD-Q4_K_M` | `UD-Q4_K_M` | 24 GB / 32 GB | 官方、Qwen3.8、Agent、长上下文 |
| 23 | 其他大模型 | **Muse Glimmer 1.5 30B** | `unsloth/Muse-Glimmer-1.5-30B-GGUF` | `UD-Q4_K_XL` | `UD-IQ2_XXS` / `UD-Q3_K_XL` / `UD-Q4_K_XL` / `UD-Q5_K_XL` / `UD-Q6_K_XL` / `Q8_0` | 24 GB / 32 GB | 稠密、多模态、DFlash2、推理强度 |
| 24 | 其他大模型 | **SenseNova-Loop 9B** | `sensenova/SenseNova-Loop-9B-GGUF` | `Q4_K_M` | `Q4_K_M` / `Q5_K_M` / `Q8_0` | 8 GB / 16 GB | 多模态、循环层、长上下文、官方 |
| 25 | 其他大模型 | **Spark-X2.6 4B** | `XHToken/Spark-X2.6-4B-GGUF` | `Q4_K_M` | `Q4_K_M` / `Q8_0` | 4 GB / 8 GB | Spark、端侧、Agent、长上下文 |
| 26 | 其他大模型 | **Spark-X2.6 1.7B** | `XHToken/Spark-X2.6-1.7B-GGUF` | `Q4_K_M` | `Q4_K_M` / `Q8_0` | 2 GB / 4 GB | Spark、端侧、Agent、轻量 |

> RWKV-7 G1 六个尺寸：1.5B / 2.9B / 7.2B / 13.3B 取自官方 GGUF 合集 `shoumenchougou/rwkv7-gxx-gguf` 的 **G1n** 仓库
> （`shoumenchougou/RWKV7-G1n-*-GGUF`，ctx 65536）；0.1B / 0.4B 为 **G1d**（ctx 8192），由 Ai00-X 官方仓库
> `cgisky/ai00-x-gguf` 的 `rwkv-g1-gguf/` 自维护（源权重 BlinkDL/rwkv7-g1 的 G1d，用最新 rwkv-pth-to-gguf + gguf 0.19.0 生成）；
> 每个尺寸提供 `Q4_K_M` / `Q8_0`，7.2B / 13.3B 另含 `Q6_K`（官方仓库还提供 Q5_K_M / FP16，模型库卡片只列精选量化）；点击
> 「查看 GGUF 文件」可按推荐量化优先选择具体文件下载。
>
> 官方自有模型仓库 **`cgisky/ai00-x-gguf`**（量化标记 **Ai00-X**）：按模型分目录、量化文件同目录以文件名区分、共用资源集中在
> 模型目录的 `shared/`，收录 Qwen3.8 27B（`llm/Qwen3.8-27B/`）、RWKV-7 G1 0.1B / 0.4B GGUF（`rwkv-g1-gguf/`）、
> Qwen3-ASR 0.6B、Qwen3-TTS 1.7B 与 952 音色库。
>
> 向量模型 **EmbeddingGemma 2** 取自 Unsloth 官方 GGUF 仓库 `unsloth/embeddinggemma-2-GGUF`（`UD-Q4_K_XL` / `Q8_0`，
> 图像多模态嵌入另配仓内 `mmproj-Q8_0.gguf`），由 `ai00-engine embed` 提供 OpenAI 形状 `/v1/embeddings` 接口
> （默认 `127.0.0.1:8093`）。
>
> **Mistral 5 Nano（NemoChonk 95B-A7B）** 取自 Unsloth GGUF 仓库 `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`
> （上游 `mistralai/NemoChonk-Nano-95B-A7B-Preview`，95.2B 总参数 / 6.7B 激活，1M 上下文，推理强度 `low` / `high` / `max`
> 默认 `high`，推荐采样 `temp=1.0, top_p=1.0, min_p=0.005`）。本引擎以独立 `nemochonk` 路径原生加载；说明与实测见
> [1.1 节的 NemoChonk 说明](#nemochonk-说明)。
>
> 新增收录的模型来源：**Recursive Flint 1.1**（`unsloth/flint-v1.1-GGUF`，上游 `RecursiveSI/flint-v1.1`）；
> **Inkling 2 Mini**（`unsloth/Inkling-2-Mini-GGUF`，上游 `thinkingmachines/Inkling-2-Mini`）；
> **Raon-1 mini**（`KRAFTON/Raon-1-mini-gguf`，官方）；
> **Kolibri 1.1**（`Aleph-Alpha/Kolibri-1.1-GGUF`，官方，文件名为 `Bienenelfe-1.1-*.gguf`）；
> **GigaChat 4 37B-A4B**（`ai-sage/GigaChat4-37B-A4B-GGUF`，官方，37B 权重为非商用许可）；
> **Hy4-flash**（`AngelSlim/Hy4-flash-GGUF`，Tencent AngelSlim，权重为 Tencent Hy License）；
> **Muse Glimmer 1.5 30B**（`unsloth/Muse-Glimmer-1.5-30B-GGUF`，上游 `meta-models/Muse-Glimmer-1.5-30B`）；
> **SenseNova-Loop 9B**（`sensenova/SenseNova-Loop-9B-GGUF`，官方）；
> **Spark-X2.6**（`XHToken/Spark-X2.6-{1.7B,4B}-GGUF`，官方）。
>
> 推荐配置为包含模型权重 + 常规 KV 缓存的推荐值；MoE 模型可配合 CPU/GPU 专家卸载在更小显存运行。Console 模型库卡片会直接
> 显示每项的推荐显存 / 内存与硬件备注（`hardware_note`）。文件大小据对应 Hugging Face 仓库推荐量化实际分片统计
> （Qwen4 UD-Q4_K_M ≈ 32.8 GiB、Gemma 4 UD-Q4_K_M ≈ 16 GiB、MiniCPM5 Q4_K_M ≈ 8.7 GiB、Qwen3.8-27B UD-Q4_K_M ≈ 15.33 GB、
> GLM-5.3-Flash UD-Q4_K_XL ≈ 186 GiB、Qwen3.8-Flash-Next UD-Q4_K_XL ≈ 104 GiB、DeepSeek-V4.1-Flash-1214 UD-Q4_K_XL ≈ 472 GiB、
> Mistral 5 Nano UD-Q2_K_XL ≈ 35.7 GiB / UD-IQ2_XXS ≈ 24.9 GiB、Flint 1.1 UD-Q4_K_XL ≈ 23.4 GB、Inkling 2 Mini UD-Q4_K_XL ≈ 16.4 GB、
> Raon-1 mini Q4_K_M ≈ 18.3 GB、Kolibri 1.1 Q4_K_M ≈ 42.4 GB、GigaChat 4 37B-A4B Q4_K_M ≈ 21.7 GB、Hy4-flash Q4_K_M ≈ 156.8 GiB、
> Muse Glimmer 1.5 30B UD-Q4_K_XL ≈ 14.6 GB、SenseNova-Loop 9B Q4_K_M ≈ 5.42 GB、Spark-X2.6 1.7B Q4_K_M ≈ 1.65 GB / 4B ≈ 3.30 GB、
> RWKV-7 G1 Q4_K_M：0.1B ≈ 133 MB / 0.4B ≈ 301 MB / 1.5B ≈ 0.99 GB / 2.9B ≈ 1.88 GB / 7.2B ≈ 4.51 GB / 13.3B ≈ 8.39 GB）。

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

**扩展新的模型类型**：后续接入文生图 / 文生视频时，按同一结构新增 `library/image.json`、`library/video.json`
（各自声明 `kind / kind_name / sections`），在 `serve.rs` 增加内嵌常量与 `GET /api/{image,video}/library`，
Console 模型管理页加对应标签与分组渲染即可（`renderLibrary` / `renderAudio` 已使用通用的 `sections` 分组模式）。

## 4. Console 模型管理

### 大模型库标签

- 按 `sections` 分组渲染（**RWKV-7 G1d / G1n 系列 / 向量模型 / MoE 专家模型 / 其他大模型**，自定义收藏归入「自定义」组），
  每组带分组标题、数量与说明；
- 卡片展示名称、仓库、来源、**官方 / MoE 徽标**、参数规模、推荐量化（`quant` 高亮）、全部可用量化（`quants`）、标签与
  推荐显存 / 内存及硬件备注；
- 顶部筛选 chips：**全部 / 官方 / MoE / 各来源**；搜索框匹配名称、仓库、家族、参数、量化（含全部可用量化）、分类、标签与描述
  （支持搜索 `moe`、`官方`、`G1`、`Q8_0` 等）；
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
- 自动发现：模型目录（两层子目录）、Hugging Face hub 缓存（`~/.cache/huggingface/hub`、`HF_HUB_CACHE`、`HF_HOME`）、
  llama.cpp 缓存（`~/.cache/llama.cpp`、`LLAMA_CACHE`）。
- 自定义模型库：`ai00-library.json` 位于模型目录下，保存通过 Console / `POST /api/library` 收藏的仓库，升级引擎不覆盖，
  可随时移除。
- 下载目录结构：`模型目录/{owner}/{file}`（子目录模型只保留文件名），例如
  `models/shoumenchougou/rwkv7-g1n-2.9b-Q4_K_M.gguf`，在 `/api/models` 中 id 为
  `shoumenchougou/rwkv7-g1n-2.9b-Q4_K_M.gguf`。
- 模型库列表接口：`GET /api/library`；收藏/移除见 [API.md](API.md)。

## 6. 语音模型库（ASR / TTS，Ai00-X 官方语音库）

Console「模型管理 → 语音模型」单独管理 **Ai00-X 官方语音库**（Hugging Face 官方仓库 `cgisky/ai00-x-gguf`，量化标记
**Ai00-X**，目录定义在 [`library/audio.json`](../../library/audio.json)，顶层 `kind: "voice"`、`sections: asr / tts`），
收录自家验证过的语音模型与官方预置音色，以及已验证的第三方端侧模型 **TinyASR**（直接取自上游仓库
`TelegramMessenger/TinyASR`，条目 `official:false`）；标签内按 **语音识别 ASR** / **语音合成 TTS** 分区展示，一键安装后自动出现在
ASR / TTS 演示页（同类型多条已安装时按库顺序取先；只装一条时自动选中它）：

| # | 模型 | 类型 | 量化 | 推荐显存 / 内存 | 安装内容 |
|---:|---|---|---|---|---|
| 1 | **Qwen3-ASR 0.6B** | ASR | `Q8_0` | 2 GB / 4 GB | `asr/Qwen3-ASR-0.6B/Qwen3-ASR-0.6B-Q8_0.gguf` + `mmproj-Qwen3-ASR-0.6B-Q8_0.gguf`（约 0.99 GB） |
| 2 | **TinyASR 多语言轻量版** | ASR | `INT4` | 0 GB / 1 GB | `models/zh.tzf.gz` + `yue` + `en-es-it-pt` + `ja` + `ko` 五个语言包（中简/繁、粤、英、西、意、葡、日、韩）+ `silero_vad.onnx.gz` + `tinylid.bin.gz` + `tinypar.tpar.gz`（约 192 MB，上游 `TelegramMessenger/TinyASR`） |
| 3 | **Qwen3-TTS 1.7B** | TTS | `Q4_K_M` | 4 GB / 8 GB | `qwen3_tts_talker/predictor/assets.Q4_K_M.gguf` + `shared/mtmd` 解码器 + `shared/tokenizer/tokenizer.json` + `shared/preset_speakers.zip`（**952 个精选音色**，约 15.2 MB 压缩包，解压为 `preset_speakers/<9 类>/`，共约 1.76 GB） |

**官方仓库目录**（`cgisky/ai00-x-gguf`，按模型分目录、量化同目录以文件名区分、共用资源放模型目录的 `shared/`）：
- `asr/Qwen3-ASR-0.6B/`、`tts/Qwen3-TTS-1.7B/`（量化文件）+ `tts/Qwen3-TTS-1.7B/shared/`（`mtmd/`、`tokenizer/`、
  `preset_speakers.zip`、`preset_speakers.index.json`）、`llm/Qwen3.8-27B/`、`rwkv-g1-gguf/`（RWKV-7 G1d 0.1B / 0.4B）。
- 音色库 952 个（`dialect` 22 / `female_child` 99 / `female_youth` 191 / `female_mid` 68 / `female_old` 12 / `male_child` 8 /
  `male_youth` 127 / `male_mid` 397 / `male_old` 28），默认音色 `female_youth/0024`；每个音色 JSON 含
  `name / gender / age / dialect / description / ref_text / audio_codes / speaker_embedding(2048)`。

- 安装位置：`模型目录/audio/asr/Qwen3-ASR-0.6B/`、`模型目录/audio/asr/TinyASR/`（`.tzf.gz` 语言包与共享文件原样落盘，
  引擎加载时自动解压）与 `模型目录/audio/tts/Qwen3-TTS-1.7B/`；TTS 安装后量化文件平铺
  （`qwen3_tts_talker.Q4_K_M.gguf` 等），`shared/` 中的 `mtmd/`、`tokenizer/`、`preset_speakers/` 映射到模型目录根下，
  布局与 `ai00-engine asr` / `ai00-engine tts --quant q4_k_m` 直接兼容；音色 zip 下载后自动解压并清理压缩包；支持断点续传
  （`.part`）与取消。
- 语音演示页一键「启动服务 / 停止服务」：console 用当前可执行文件拉起 `ai00-engine asr` / `tts` 子进程（默认端口 8091 / 8092），
  也可手动启动后用环境变量 `AI00_ASR_URL` / `AI00_TTS_URL` 指向任意地址；`AI00_ASR_MODEL_DIR` / `AI00_TTS_MODEL_DIR`
  可覆盖模型目录（使用外部已有模型目录时不会提供在线删除）。
- TTS 演示页的音色列表直接读取已安装 TTS 模型目录的 `preset_speakers/**.json`（共 952 个，按 9 类分组 + 搜索，支持官方
  `spk_id/spk_emb` 与桌面端 `ref_text/audio_codes/speaker_embedding` 两种格式）。
- 相关接口：`GET /api/audio/library`、`POST /api/audio/install`、`POST /api/audio/delete`、`GET /api/audio/status`、
  `POST /api/audio/start`、`POST /api/audio/stop`、`GET /api/audio/voices`、`POST /api/audio/asr`、`POST /api/audio/tts`，
  详见 [API.md](API.md)。

### TinyASR 后端（语言包目录）

`TinyASR`（上游 `TelegramMessenger/TinyASR`，[GitHub dkaraush/tinyasr](https://github.com/dkaraush/tinyasr)）是纯 Rust、零依赖的
端侧 INT4 语音识别库：`asr --model-dir` 目录下存在 `.tzf` / `.tzf.gz` 语言包时自动走 TinyASR 后端（**恒为 CPU**，忽略
`--gpu` / `--ctx`），也可用 `AI00_ASR_ENGINE=tinyasr|qwen` 强制。目录可放多个语言包（如 `zh.tzf.gz`、`en-es-it-pt.tzf.gz`），
引擎启动时探测各包语种、按需加载并让最近使用的包常驻；必需 `silero_vad.onnx(.gz)`，可选 `tinylid.bin(.gz)`（无 `language`
参数时自动识别语种）与 `tinypar.tpar(.gz)`（段落 / 换行）。`.gz` 在加载时解压。`language` 接受语言代码（`en`、`zh-Hans`、
`yue`）、常见英文名（`English`、`Chinese`、`Cantonese`…）或 BCP-47 标签（`zh-CN`）。完整协议、语言映射与模型文件见
[API.md](API.md)。

### mili-tts 后端（本地目录模型）

`mili-tts` 不在列表式语音库中，而是按 `<model-dir>/mili/` 目录内容自动启用：该目录存在 trunk GGUF（文件名含 `trunk`）
或独立中文单音色 GGUF 时，`ai00-engine tts` 自动走 mili-tts 后端（24 kHz，**恒为 CPU**，忽略 `--gpu` / `--quant`）；
也可用 `AI00_TTS_ENGINE=mili|qwen` 强制后端。文件清单、校验和、音色说明与请求字段见 [API.md](API.md#mili-tts-后端)。

## 7. GUI 检测 / OCR 模型

`gui-parse` 与 `gui-pack` 子命令使用与 LLM 无关的另一套 GGUF 包（`ai00_gui.format = engine-v3-f16`），把三类网络打成一个文件：
**UITag**（图标标签）、**ScreenParser**（界面结构）与 **PP-OCRv5 Mobile**（中文检测 + 识别）。推理在引擎自带的 CUDA / Vulkan
kernel 上运行，不需要 NCNN 或 Python；支持 `--stream` 常驻与增量区域推理。转换流程（`src/gui_convert.py` + `gui-pack`）、
精度与排查见 [GUI-Vulkan.md](../GUI-Vulkan.md)。
