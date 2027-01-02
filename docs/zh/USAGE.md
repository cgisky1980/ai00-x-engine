[简体中文](USAGE.md) · [English](../en/USAGE.md) · [文档索引](../../README.md)

[总览](README.md) · [TTS 语音合成教程](TTS.md) · [模型与模型库](MODELS.md) · [HTTP API](API.md) · [KVMem](KVMEM.md) · [致谢](THANKS.md)

# 使用文档

本页是 `ai00-engine` 的命令、参数、环境变量与 HTTP 接口的完整中文参考，与 [English USAGE](../en/USAGE.md) 逐节对应。安装与快速开始见 [README](README.md)。

## 命令一览

| 命令 | 作用 |
|---|---|
| （无参数） | 启动本地服务 `http://127.0.0.1:8080` 并打开对话页。 |
| `interface` | 询问模型、模式与主要设置，生成并执行对应命令。 |
| `chat --model M` | 终端对话；`-n` 限制回复长度（默认 2048 token）。 |
| `generate --model M --prompt TEXT` | 生成 `-n` 个 token（默认 32）；`--prompt -` 从 stdin 读取。 |
| `serve` | 对话页与 API 服务，见 [Server API](#server-api)。 |
| `asr` / `tts` | 语音服务（Qwen3-ASR / Qwen3-TTS 或 mili-tts），见 [语音、向量与 GUI 服务](#语音向量与-gui-服务)。 |
| `embed` | EmbeddingGemma 2 + Gemma4V 向量服务（`POST /v1/embeddings`），见 [语音、向量与 GUI 服务](#语音向量与-gui-服务)。 |
| `bench-rwkv` | RWKV-7 批量解码吞吐基准与单流一致性校验（`--batch`、`--steps`、`--reps`、`--check`）。 |
| `features` / `hidden` | RWKV-7 均值隐藏特征提取（JSONL）/ HTTP 隐藏态服务（JEV）。 |
| `gui-parse` / `gui-pack` | GUI 检测 + OCR 推理 / 把转换后的模型打包为一个 GUI GGUF，见 [GUI-Vulkan.md](../GUI-Vulkan.md)。 |
| `vision-probe` | 离线隐藏态导出（GUI-grounding 头训练）。 |
| `bench --model M` | 速度测试。在首个提示长度做一次不计时的 prefill 预热；每次测量前都会 reset。默认：`--pp 512,4096`、`--tg 128`、`--reps 3`。 |
| `calibrate --model M` | 测量本机最优设置，见 [校准](#校准)。 |
| `stats` | 按模型与 API key 名称打印 `serve` 跨运行累计的请求与 token 统计。 |
| `update` | 用最新 release 替换当前可执行文件；`update --check` 只检查。 |
| `info`、`check`、`perplexity`、`score` | 开发工具，用 `--help` 查看选项。 |
| `rpc-worker` | 为 `serve --rpc HOST:PORT` 在远端提供模型的若干层。 |

命令失败时打印一行 `error: ...` 并以状态码 1 退出。只有输出到终端时才带颜色，`NO_COLOR=1` 可关闭。

`serve` 会把每次回答的聊天记录累计到默认模型目录旁的 `usage.json`（Linux 为 `~/.local/share/ai00_engine/usage.json`）。
共用该目录的多个服务通过 `usage.json.lock` 轮流更新统计。要重置 `stats`，先停掉所有服务，只删除 `usage.json` 即可。

## 终端

`ai00-engine interface` 会询问模型、模式（终端对话、对话页、API 服务或速度测试）、GPU 还是 CPU、上下文长度，以及服务模式的
监听地址。直接回车取方括号中的默认值。它打印出实际执行的命令，可直接复制。

- 模型：最近选过的 10 个、模型目录，以及 Hugging Face 与 llama.cpp 缓存。最后一行可输入文件或目录路径。`--models-dir DIR` 可列出另一个目录。
- GPU：默认列出所有 NVIDIA 卡；其他显卡可输入编号，如 0,1。

| 参数 | 默认 | 说明 |
|---|---|---|
| `--pretty` | 关 | 在 stderr 显示状态面板，替代带时间戳的速度日志。需要终端，`TERM=dumb` 不可用。 |
| `--graph` | 关 | 增加 prefill 与 decode 速度的盲文图。需要 `--pretty`。 |
| `--status-interval T` | 有 `--pretty` 时 `500ms`，否则 `2s` | `100ms` 到 `5s`；也可用 `STRATA_STATUS_INTERVAL`，命令行参数优先。 |

`update` 支持 Linux 与 Windows x86_64。旧二进制保留为 `ai00-engine.old` 直到下次更新。源码构建的二进制会被 release 构建替换。
位于 `/usr/` 或 `/opt/`（AUR 包 `ai00-engine-bin`）或 winget / Scoop 目录里的二进制不会被改动，请用包管理器更新。

启动时，`serve` 与双击启动的二进制会用 5 秒超时向 GitHub 检查一次更新，有新版本时打印一行；`STRATA_NO_UPDATE_CHECK=1` 可关闭。

## 对话页

不带参数运行 `ai00-engine` 会打开对话页。页面提供这些模型：

- 模型目录：Windows 为 `%LOCALAPPDATA%\ai00_engine\models`，其他系统为 `~/.local/share/ai00_engine/models`，或用 `serve --models-dir` 指定。
- Hugging Face 缓存（`~/.cache/huggingface/hub`、`HF_HUB_CACHE`、`HF_HOME`）与 llama.cpp 缓存（`~/.cache/llama.cpp`、`LLAMA_CACHE`）里的 GGUF 文件。
- 从 Hugging Face 下载模型；受限仓库需设置 `HF_TOKEN`。
- 直接填写服务端可见的 `.gguf` 完整路径（容器内即容器内路径）。

聊天记录保存在 `mcp.json` 所在目录的 `chats/` 下，每个对话一个文件；只有在本机打开页面或持有管理密钥时生效，否则页面把记录留在浏览器里。
相关路由：`GET /api/chats`（`?q=` 搜索）、`GET /api/chat?id=`、`POST /api/chat`、`POST /api/chat/delete`。

设置里留空的采样字段沿用服务端参数。地址后加 `#selftest` 可运行页面自检。

模型标签页可设置 `--ctx`、`--kv`、`--cache-ram`、`--vram-margin`、`--mtp`、`--chunk`、`--parallel`、`--device` 与 `--auto-unload`，
「应用并重新加载」会带着这些设置重新加载模型，直到服务重启前一直生效。在那里设置的 CPU 线程数（`--threads`）只作用于该次加载；
填 0 恢复使用服务端线程池。对于没有校准文件的 GPU 模型，页面会提供「校准」按钮。

图像投影器（`--mmproj`）与 n-gram 表（`--ple`）也在那里按完整路径设置，且归属于用它加载的模型：切换模型时各用各的。
留空恢复默认（命令行参数，或模型同目录下的文件）；填 `none` 则不加载投影器。

`POST /api/load` 为脚本提供同样能力，需要管理密钥。它接受 `"path"`、`"calibrate": true` 与 `"options"`：`ctx`、`kv`、`cache_ram`、
`vram_margin`、`mtp`、`chunk`（`"dynamic"` 或 token 数）、`parallel`、`device`（如 `"0,1"` 字符串）、`auto_unload`（秒，0 为永不）、
`threads`（0 为服务端默认）、`mmproj`、`ple`、`status_interval`、`pretty`、`graph`。

### 工具（MCP）

对话页可以调用 Model Context Protocol 服务器的工具。用其他 MCP 客户端通用的 JSON 格式列出它们，通过 `serve --mcp FILE` 或
`STRATA_MCP` 传入；默认取默认模型目录所在 `ai00_engine` 文件夹下的 `mcp.json`。

```json
{"mcpServers": {
  "files": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "/home/me/notes"]},
  "docs":  {"url": "https://example.com/mcp", "headers": {"Authorization": "Bearer ..."}}
}}
```

- `think` 旁边的 `tools` 开关启用工具。设置里的工具标签页列出服务器及其工具，并说明服务器未能启动的原因；取消勾选服务器或工具即可对模型隐藏。
- 每次调用默认等待你确认，除非打开「未经询问直接运行工具」。该标签页还可限制每次回复的工具轮数与工具结果长度。
- 工具定义会占用上下文与 prefill 时间；模型需要带工具调用的聊天模板（Qwen 系列都有）。
- 只支持文本结果；不支持 Resources、Prompts、sampling 与 OAuth 登录。
- `STRATA_MCP_TIMEOUT`（秒，默认 120）限制单个服务器的一次应答时间。
- Windows 上命令经 `cmd /c` 启动，该路径尚未充分测试。
- API 客户端自带 `tools`，不受影响。

路由：`GET /api/mcp`、`POST /api/mcp/reload`、`POST /api/mcp/call`。设置了密钥时需管理密钥；未设密钥时只响应本机且 Host 为
`localhost`、`127.0.0.1` 或 `[::1]`、且不带代理头（`Forwarded`、`X-Forwarded-*`、`X-Real-IP`）的请求。在反向代理或隧道后面务必设置
`--api-key`：不加此类代理头的代理看起来就像本机浏览器。

### 运行命令

模型可以运行 shell 命令并为每个对话保存文件。每条命令在新的 Docker 容器里运行，因此需要安装并运行 Docker。设置中有「配置」按钮
用于构建镜像（几百 MB，仅一次）。

- 容器无网络、系统只读、无额外权限，并限制 CPU（1 核）、内存（512 MB）、进程数与时间（默认 20 秒，最多 60 秒）；输出超过 64 KB 会被截断。
- 以当前用户身份运行；唯一可写目录是 `/workspace`，对应 `mcp.json` 所在目录的 `workspaces/<chat id>`，文件保留到对话被删除。单文件最大 32 MB。
- `STRATA_SANDBOX_NET=1` 打开网络。`STRATA_SANDBOX_IMAGE` 指定其他镜像（「配置」会拉取它）。
- 不要向命令传入任何机密：模型能看到它的输出。

项目用于组织对话。同一项目的对话共享项目指令（放在各对话自己的系统提示词之前）与同一个目录 `workspaces/<project id>`，保留到项目被删除。
项目也可以使用本机上的文件夹，此时命令会改动真实文件，请选一个可以丢弃或有备份的目录。目录里所有 `.git`（含子模块）对命令只读，
命令在任何位置创建的 `.git` 结束后都会被删除。命令仍可改动或新增任意文件（包括稍后运行的脚本），所以请在运行前用 `git diff` 检查的目录里使用。
命令还可能布置出被 git 当作裸仓库（bare repository）的文件；`git config --global safe.bareRepository explicit` 可让 git 忽略它们。
该文件夹必须存在，且不能是磁盘根目录、家目录或其上级目录、家目录下的隐藏目录（如 `~/.ssh`）、系统目录（如 `/etc` 或 `/usr`）、
`mcp.json` 所在目录，或已被其他项目使用的目录。页面从不删除它：删除项目后文件夹原样保留。文件列表会跳过 `.git`、`node_modules`、
`target`，最多显示 1000 个文件。删除项目会保留其对话（移出项目）。项目保存在 `chats/` 旁的 `projects/` 里。路由：`GET /api/projects`、
`POST /api/project`、`POST /api/project/delete`。

运行命令的路由：`GET /api/sandbox`、`POST /api/sandbox/setup`、`POST /api/sandbox/run`、`GET /api/sandbox/files`、`GET /api/sandbox/file`、
`POST /api/sandbox/file`、`POST /api/sandbox/delete`。保护方式同 MCP 路由：设了密钥需管理密钥，未设密钥只响应本机。反向代理或隧道后面务必设置
`--api-key`。

## 语音、向量与 GUI 服务

### `asr`（Qwen3-ASR 与 TinyASR）

`ai00-engine asr --model-dir DIR [--model FILE] [--mmproj FILE] [--addr 127.0.0.1:8091] [--gpu] [--ctx 4096]`

- 后端选择：`--model-dir` 含 TinyASR 语言包（`*.tzf` / `*.tzf.gz`）时自动走 TinyASR 后端（CPU，忽略 `--gpu` / `--ctx`），否则为
  Qwen3-ASR；`AI00_ASR_ENGINE=tinyasr|qwen` 可强制后端。
- 统一协议：`POST /v1/asr[?language=...]` 接收原始 little-endian f32、16 kHz 单声道 PCM，返回 `{"text": ...}`；`GET /health`
  返回 `{"status":"ok","model":"..."}`（TinyASR 还带 `"engine":"tinyasr"` 与 `languages`）。
- Qwen3-ASR：`--backend vulkan|cuda|hip` 选择 GPU 后端（配合 `--gpu`）；Vulkan 走融合 ASR 路径，并在启动时报告
  `device_embeds` / `gpu_mel`；文本侧模型架构须为 `qwen3vl` 或 `qwen3`；`--ctx` 默认 4096。
- TinyASR 目录（`--model-dir`）：一个或多个语言包 `<lang>.tzf(.gz)`（如 `zh.tzf.gz`、`en-es-it-pt.tzf.gz`，按需加载、最近使用的
  常驻，`--model FILE` 可指定单个包），必需 `silero_vad.onnx(.gz)`，可选 `tinylid.bin(.gz)`（无 `language` 参数时自动识别
  语种）与 `tinypar.tpar(.gz)`（段落 / 换行）；`.gz` 加载时自动解压。`language` 接受代码（`en`、`zh-Hans`、`yue`）、
  常见英文名（`English`、`Chinese`、`Cantonese`…）或 BCP-47 标签（`zh-CN`）。`AI00_TINYASR_THREADS`（默认所有逻辑核）与
  `AI00_TINYASR_BEAM`（默认 4，1 为贪婪最快）可调。协议细节与模型文件见 [API.md](API.md)。

### `tts`（Qwen3-TTS 与 mili-tts）

分步入门、示例脚本与排错见 [TTS 语音合成教程](TTS.md)。

`ai00-engine tts --model-dir DIR [--quant q4_k_m] [--addr 127.0.0.1:8092] [--gpu] [--ctx 8192]`

- 后端选择：`<model-dir>/mili/` 存在 trunk GGUF（文件名含 `trunk`）或独立中文音色 GGUF 时，`tts` 自动走 mili-tts 后端
  （24 kHz、CPU，忽略 `--gpu` / `--quant`）；否则从 `--model-dir` 提供 Qwen3-TTS（`--quant` 选量化，默认 `q4_k_m`）。
  `AI00_TTS_ENGINE=mili|qwen` 可强制后端。
- Qwen3-TTS：`POST /v1/tts` 接收 JSON 请求（`text`、可选 `instruct`、`voice`、采样字段、`stream`），返回原始 f32le 24 kHz 单声道 PCM；
  `--gpu` 开启 GPU 采样与 Code2Wav 加速。
- mili-tts 目录（`<model-dir>/mili/`）：一个双语 trunk GGUF（文件名含 `trunk`，如 `mili-tts-zh-en-v0.3.0-trunk-pn1p0-q8_0.gguf`）、
  可选 `*.film.gguf` 音色适配器（`suqing`、`linxi`、`luchuan` 或训练得到的 FiLM 适配器）、独立的 `zh-l1-1` 中文单音色 GGUF
  （如 `mili-tts-zh-suqing-q8_0.gguf`），以及可选的 `mili-yomi-zh` 多音字模型（文件名含 `yomi`）。请求字段：`text`、`speaker`、
  `speed`、`pitch`（半音）、`seed`、`stream`；`instruct` 与 Qwen 采样字段会被忽略。`GET /v1/voices` 返回音色列表；`GET /` 为内置试听页。
  完整文件清单、校验和与接口细节见 [API.md](API.md#mili-tts-后端)。

### `embed`

`ai00-engine embed --model FILE [--mmproj FILE] [--addr 127.0.0.1:8093] [--gpu] [--marker STR]`

- EmbeddingGemma 2 + Gemma4V 向量服务：`POST /v1/embeddings`（OpenAI 形状）；`input` 可以是字符串，或
  `{prompt_string, multimodal_data}`（每个媒体项对应一个媒体占位符，默认 `<__media__>`，可用 `--marker` 或 `LLAMA_MEDIA_MARKER` 修改）。

### `gui-parse` / `gui-pack` / `vision-probe`

- `gui-parse --model FILE --image IMG [--task all|uitag|screen|ocr] [--backend auto|cuda|vulkan] [--device 0]` 输出 JSON 检测 / OCR 报告；
  `--stream` 保持模型常驻，从 stdin 每行读取一个 JSON 请求（`"incremental": true` 时做增量帧比较）。
- `gui-pack --model-dir DIR --output FILE` 把转换后的 UITag、ScreenParser 与 PP-OCRv5 文件打包为一个 `engine-v3-f16` GUI GGUF。
  转换与内核说明见 [GUI-Vulkan.md](../GUI-Vulkan.md)。
- `vision-probe` 导出离线隐藏态及贪婪对比元数据，用于 GUI-grounding 头训练（`--manifest`、`--layers`、`--out`）；完整参数见 `--help`。

## 参数（Flags）

除特别说明外，参数适用于 `chat`、`generate`、`bench` 与 `serve`。加载时会打印使用的值及其来源：

```
settings: ctx 32768, kv q8, chunk 2048 (calibration), mtp 1 (preset), short 32 (default), threads 6 (default), cache-ram 4096 MB
```

### 模型与设备

| 参数 | 默认 | 说明 |
|---|---|---|
| `--gpu` | 关 | 在 GPU 上运行；放不进显存的专家在 CPU 上跑。 |
| `--backend NAME` | 能加载则 `cuda`，否则 `vulkan` | `cuda`、`vulkan` 或 `hip`（AMD 走 ROCm）。 |
| `--device LIST` | `0` | GPU 编号，或若干编号，见 [多卡](#多卡)。 |
| `--fast-cpu` | 关 | 不带 `--gpu` 时的更快 CPU 路径，适合没有可用 GPU 的机器。 |
| `--threads N` | 已校准值，否则核数 | 专家工作的 CPU 线程数。`--gpu` 与 `--fast-cpu` 运行按物理核计（Linux、Windows、macOS），其他运行按逻辑核。 |
| `--mmproj PATH` | 模型旁的 `mmproj*.gguf` | 图像输入的投影器。 |
| `--lora PATH:SCALE` | 无 | 运行期 LoRA 适配器。 |
| `--ple FILE` | 见下 | Qwen3.8 Flash-Next：含 n-gram 表的 GGUF；或 `STRATA_PLE`。 |
| `--preset FILE` | 无 | 从文件读取参数，见 [预设](#预设)。 |
| `--verbose` | 关 | 打印开发者行（驱动能力、内存细节、worker 计数），写 bug 报告时附上。 |

- `--fast-cpu`：在 i5-8365U + UHD 620 上，Qwen3.5 2B IQ4_XS 解码 7.6 tok/s，Vulkan 为 2.5 tok/s。贪婪文本在近似并列处可能与 CPU 参考不同。
- DeepSeek、GLM、Hy4、Inkling 2、Kolibri、Gemma 4、GigaChat 4、Raon-1、NemoChonk、Muse Glimmer 与 Kaze-T1 忽略 `--fast-cpu`。
  多层 PLE 模型与 SenseNova-Loop（`sensenova_loop`）逐 token prefill。
- Q1_0、PQ2_0、Q8_1、Q8_K 文件只能在 CPU 上跑，MXFP4 文件可在 CPU、Vulkan、HIP 上跑。PTQ1_0 权重（PrismML Ternary Bonsai）加载时
  复制到内存：占文件大小的 34/28，27B 约 6.3 GB。
- `--ple`：没有 n-gram 表（`per_layer_token_embd.weight`，即 `-noPLE` 文件）的模型会取同目录下一个名字含 `PLE` 的 `.gguf`；找不到或
  有多个时停止加载并要求 `--ple`。该参数也可指定分片模型位于其他目录的分片。用 `--ple` 指定自己的表后，可以删除原来存放旧表的
  分片：加载会跳过那个缺失的分片。见 [MODELS.md](MODELS.md)。

### 上下文与内存

| 参数 | 默认 | 说明 |
|---|---|---|
| `--ctx N` | 4096 | KV 缓存大小（token）。 |
| `--vram-margin MB` | 未设置（专家槽位 512） | 保留空闲的显存。`512,256` 按 `--device` 顺序逐设备，`0:512,1:256` 按 GPU 编号。`/api/load` 的 `vram_margin` 接受同样三种形式。 |
| `--ram-margin MB`、`--max-ram MB` | 512、0 | 保留空闲的主机内存，或绝对上限。 |
| `--cache-ram MB` | 4096 | 停放对话的主机内存，见 [提示词缓存](#提示词缓存)。 |
| `--arena` | 关 | 加载时把模型读入内存而不是映射，前提是能在留 6 GB 余量下装下。 |
| `--tail-skip R` | 0（关） | 跳过显存外低排名的专家：解码更快，回答可能不同。 |

- `--ctx`：对 Inkling 2、Hy4、GLM、DeepSeek、Kolibri、Gemma 4、GigaChat 4、Raon-1、NemoChonk、Muse Glimmer 与 Kaze-T1，
  它限制提示 + 回复。默认是模型训练时的上下文（Hy4 与 Raon 在文件未注明时默认 32768；Kaze-T1 上限 2048）。
- `--vram-margin`：不带该参数时专家槽位留 512 MB，其他不变。带上后，余量也成为该设备之后所有分配的底线（CUDA、HIP、Vulkan，
  所有模型，视觉编码器）：1 MiB 及以上、会留下更少空闲余量的分配按 OOM 失败，调用方回退（CPU 路径、更小的专家池）。Gemma 4、
  Kolibri 与 Raon 还会为 K/V 缓存与提示暂存另留余量，Inkling 2 的池在 K/V 空间之外再留余量，因此同一余量下加载的专家比不带参数时少。
  `--vram-margin 256` 在不接显示器的 GPU 上能多留专家（prefill +1–2%）；128 会 OOM。该底线未在 CUDA 上验证。
- `--arena` 会把文件从页缓存丢弃；之后映射该模型的运行前，先用 `cat` 把文件读一遍（如 `cat model.gguf > /dev/null`）。
- `--tail-skip R`：token 按路由权重从 0 排名其选中的专家；排名 R 及以后且在显存外的专家不计算。Qwen3.6 每 token 选 8 个专家，
  `--tail-skip 6` 最多丢掉最后两个。
- 在 GTX 1660 SUPER（1.7 GB Qwen3.6-35B-A3B 专家在显存）上，`--tail-skip 6` 解码快 6%，5% 位置上的最可能下一 token 改变。
  运行结束会打印 `tail skip: N of M CPU expert picks dropped`。
- `--tail-skip` 适用于主引擎与 Inkling 2，不适用于 `--parallel`，Inkling 2 上也不能与 `--fixed-experts` 同用。思路来自 PolyStrata 的 route tail skip。

### K/V 缓存

| 参数 | 默认 | 说明 |
|---|---|---|
| `--kv TYPE` | `f16` | `f16`、`q8`、`q5`、`q4`、`q2`、`turbo4`、`turbo4-3`、`turbo4-2`、`turbo3`、`turbo2` 或 `turbo3-2`。 |
| `--k TYPE`、`--v TYPE` | 取自 `--kv` | CUDA：单独指定一半，如 `--k f16 --v q4`；不支持 `turbo4-3`、`turbo4-2`、`turbo3-2`。 |

- `q8` 把 KV 缓存减半（32K 时 345 而非 650 MB）。32K 解码约慢 6%，prefill 慢 14%。
- `q4` 与 `q2` 约为 f16 的 28% 与 19%，用于超长上下文；q2 与 f16 差异最大。
- `turbo4`（TurboQuant）约为 f16 的 28%（每 128 个值 72 B）。`turbo3` 以 3 bit 打包，每 128 个值 50 B；其他 turbo 类型更窄。
  复合名（`turbo4-3`、`turbo3-2`）配对 K 与 V 两半，`turbo3` 一半是 3-bit 的 turbo3，而不是 4-bit。
- 除 `f16` 外每种类型都会舍入 key 与 value，因此输出可能不同。
- 头宽必须是 32 的倍数。`--llama-numerics` 需要 f16 缓存。
- Vulkan 支持 `f16`、`q8`、`q4`、`q2` 与 `turbo*`（包括拆分 `--k` / `--v`）。
- 给 `calibrate` 指定之后实际运行会用的 `--kv`、`--k` 与 `--v`。
- 带专家的模型为单槽保留完整 `--ctx` 的 K/V：之后需要增长的缓存空间会算进专家槽位。`STRATA_KV_GROW_MOE=1` 让缓存从 512 位开始、
  按需翻倍，差出的显存归专家槽位。Qwen3.8-Flash-Next（q8、`--vram-margin 3000`、单槽）因此在 8K / 32K / 64K 解码
  37.7 / 35.2 / 44.7 而非 35.8 / 33.7 / 42.3 tok/s，多驻留 144 到 1300 个专家。
- `STRATA_KV_WINDOW=1`：因显存不足无法增长的缓存改为保留最后 `cap - chunk - 128`（向上取整到 128）个位置的滑动窗口，丢弃更早的行，
  而不是报 "no VRAM to grow a slot's KV cache"。日志会说明窗口起点。贪婪输出等同于在该窗口内完整注意的缓存。窗口越过开头后会丢掉 BOS 与
  系统提示，因此默认关闭。`--mtp` 之下、以及 Vulkan 上的 QSA 模型，仍保持报错。

#### 主机内存中的 KV 缓存

`STRATA_KV_HOST=all` 把每个注意力层的 KV 缓存放在主机内存而不是显存，省出的显存留给专家槽位。`STRATA_KV_HOST=N` 从第 N 块起
（从 0 计）迁移（`0` 与 `all` 相同）。其他值（如 `ALL`、负数或超出最后一层的块号）不迁移任何层。`--kv-host all` / `--kv-host N`
参数对当前模型覆盖该变量。CUDA 与 HIP 会锁页（pin）并把内存映射进设备地址空间；Vulkan 则把缓存分在主机可见内存（离散 AMD 卡为
GTT），GPU 经 PCIe 读取；Vulkan 没有 CPU decode attention，所有层都在 GPU 上读主机缓存解码 —— 稀疏层只读它注意的行，稠密层每个 token 读整个缓存。

- 该缓存是 GPU 映射的锁页内存，页缓存无法回收：Qwen3.6-35B-A3B 与 Qwen4-35B-A3B 上 262K token 的 `q4` 缓存为 1.4 GB，
  每个注意力层 144 MB。每个 `--parallel` 槽位都为自身锁住完整 `--ctx`（4 槽即 5.6 GB），即使是没有路由专家的模型（这种模型在显存里的
  缓存会随请求增长）。加载时不检查内存：`--ctx` 与 `--parallel` 要按内存配。
- CUDA 上优先申请 2 MB 大页，没有时退到 4 KB 页（TLB miss 会让 CPU attention 慢约 30%）。HIP 上缓存是 `hipHostMalloc` 内存：
  CPU 解码的层（稠密、无 sinks 或窗口）用相干分配，仅 GPU 读取的层（稀疏）用非相干分配 —— GPU 可缓存这些页，使其分散读便宜约 2.5–3 倍，
  且分配不再要求设备地址等于主机地址。分配失败时加载会带着 `cuMemHostRegister`（CUDA）或 `hipHostMalloc`（HIP）错误停止。Vulkan 上
  分配的是主机可见缓冲；没有此类内存类型的设备会加载失败。
- 在 CUDA 与 HIP 上，稠密注意力层在 CPU 上解码（所有逻辑核，`STRATA_HA_THREADS` 可设线程数），每个 token 读整个缓存，因此随上下文变长而变慢；
  需要 `--kv f16`、`q8` 或 `q4`；`q2`、turbo 类型或 `--k` / `--v` 不同时改由 GPU 经 PCIe 读取。Vulkan 上所有层都走 GPU-over-PCIe 路径。
- 稀疏注意力层（Qwen4）或滑窗层在 GPU 上解码，只经 PCIe 读它注意的行，因此长上下文代价很小。带 attention sinks 的层也在 GPU 上解码，
  但会读整个缓存。
- MTP 头的层（`n_layer`）无论 `N` 是多少都把 K/V 留在显存，其草稿与验证行在 GPU 上解码：主机缓存的头会在 CPU 上每步草稿读整个缓存，
  长上下文时得不偿失。
- prefill 会把一层的缓存复制到与单层 K/V 缓存等大的显存对中，再跑常规 kernel。没有这对显存时加载会说明，并像 `STRATA_HA_NO_STAGE=1`
  那样经 PCIe 读取。

GTX 1660 SUPER（6 GB）锁 1300 MHz、Ryzen 7 5700X + 32 GB DDR4-3000、单槽、`--ctx 262144 --kv q4`、`STRATA_HA_THREADS` 未设（16 线程）。
短提示后与 28K token 提示后的解码以及该提示的 prefill（tok/s）：

| 模型 | 设置 | 显存内专家 | 解码 | 28K 解码 | Prefill |
|---|---|---:|---:|---:|---:|
| Qwen4-35B-A3B UD-IQ2_XXS | 缓存在显存 | 333 | 37.6 | 34.3 | 315 |
| | `STRATA_KV_HOST=all` | 1825 | 42.7 | 38.1 | 321 |
| | `STRATA_KV_HOST=all --chunk 2048` | 2453 | 44.3 | 40.0 | 311 |
| Qwen3.6-35B-A3B UD-Q2_K_XL | 缓存在显存 | 1693 | 53.1 | 39.8 | 373 |
| | `STRATA_KV_HOST=all` | 3019 | 48.6 | 17.9 | 372 |

第三行同时设了 `--chunk 2048`，把 Qwen4 的 prefill 缓冲减半（1141 → 611 MB），省出的显存装下更多专家。Qwen4 的稀疏注意力在各深度都受益。
Qwen3.6 的稠密注意力在短提示后慢 8%、28K 时慢 55%：它的 CPU attention 每个 token 都要读 10 个注意力层各自的 28K 行。

### 采样

默认值取自 GGUF 自带的 `general.sampling.*`（llama.cpp 的键：`top_k`、`top_p`、`min_p`、`temp`、`penalty_repeat`、`penalty_last_n`）；
命令行给出的参数覆盖对应键，请求字段再覆盖两者。GGUF 未设 `general.sampling.temp` 且未给 `--temp` 时为贪婪解码（`STRATA_VERBOSE=1`
会打印一行说明），`--temp 0` 也是贪婪。GGUF 设了 `temp` 的模型（Qwen4 设为 1.0、`top_k` 20、`top_p` 0.95）直接 `serve` 会按该温度采样，
并跳过 GPU 的贪婪解码步骤。自带解码器的模型（`gemma4`、`glm5-next`、`deepseek41`、`hy_v4_flash`、`kolibri1`、`gigachat4`、`raon1`、
`muse-glimmer`）保持贪婪并忽略这些设置；Inkling 2、NemoChonk Nano、RWKV-7、Kaze-T1 与主引擎模型使用它们。惩罚项与 DRY 需要温度大于 0，
只统计回复内的 token，且不作用于工具调用内部。

| 参数 | 默认 | 说明 |
|---|---|---|
| `--temp T` | GGUF 的值，否则 0 | 采样温度；0 为贪婪。 |
| `--top-k K` | GGUF 的值，否则 0（全部） | 只从 K 个最可能的 token 中采样。 |
| `--top-p P` | GGUF 的值，否则 1 | Top-p。 |
| `--min-p P` | GGUF 的值，否则 0（关） | 丢弃概率低于最优 token 概率 P 倍的 token；0 到 1。 |
| `--seed N` | 取自时钟 | 随机种子。 |
| `--presence-penalty X`、`--frequency-penalty X` | 0 | 同 OpenAI API，-2 到 2。 |
| `--repeat-penalty X` | GGUF 的值，否则 1（关） | 降低回复最后 `--penalty-last-n` 个 token 中每个 token 的概率；常用 1.1。 |
| `--penalty-last-n N` | GGUF 的值，否则 64 | 三个惩罚的窗口；0 关闭，-1 取整个回复。 |
| `--dry-multiplier X` | 0（关） | DRY 采样，抑制重复循环。 |
| `--dry-base X`、`--dry-allowed-length N` | 1.75、2 | DRY 基数与不惩罚的重复长度。 |
| `--force-sampling` | 关 | `serve`：忽略请求里的采样字段。 |

### 思考

| 参数 | 默认 | 说明 |
|---|---|---|
| `--think false` | 开 | 关闭思考（`chat` 与 `serve`）。 |
| `--thinking-budget N` | 0（不限） | 思考 N 个 token 后插入 `</think>` 强制结束（`chat` 与 `serve`）。 |
| `--reasoning-effort LEVEL` | 无 | `serve`：请求未给 `reasoning_effort` 时使用的档位。 |
| `--preserve-thinking false` | 开 | 遵循模板设置，见 [提示词缓存](#提示词缓存)。 |

`--reasoning-effort` 接受 `none`、`off`、`minimal`、`low`、`medium`、`high`、`xhigh`、`max`，或 0 到 0.99 的数字（Inkling 2）。其他值会
停止启动。`none` 关闭思考。档位只对模板读取它们的模型生效：Qwen4 取 `xhigh`、`high` 与 `low`；Kolibri 取 `none` / `low` / `medium` /
`high`；Muse Glimmer 取 `low`–`xhigh`；Inkling 2 取 `none`–`xhigh`；NemoChonk 取 `low` / `high` / `max`；Raon-1 读取 GGUF 里的档位
（默认 `none` / `high`）。逐模型列表见 [MODELS.md](MODELS.md)。

### 聊天模板

| 参数 | 默认 | 说明 |
|---|---|---|
| `--chat-template FILE` | 模型自带 | 用 Jinja 模板文件构建提示（`chat` 与 `serve`），类似 llama.cpp 的 `--chat-template-file`。 |
| `--jinja` | 关 | 直接使用模型自带的模板原文，而不是内置渲染器。 |

微调模型或基础模型的模板、或你自己的修改可配合 `--chat-template` 使用。工具调用与思考仍遵循模型自己的格式，所以改变工具调用格式的
模板会破坏工具调用。模板能看到与 llama.cpp 相同的变量：`messages`、`tools`、`add_generation_prompt`、`bos_token`、`eos_token`、
`enable_thinking`、`preserve_thinking`、`reasoning_effort`，以及 `raise_exception` 与 `strftime_now`（UTC）。模板出错会带着文件与行号
停止启动；`serve` 中模板为某请求抛出的错误返回 `400`。这两个参数只适用于 Qwen 系列模型。

### 速度

| 参数 | 默认 | 说明 |
|---|---|---|
| `--chunk N`、`--chunk dynamic` | 校准值，否则 4096；`dynamic` 静止于 `STRATA_CHUNK_MIN`（256） | Prefill 分块（token，GPU）。`dynamic` 让每个提示从专家 arena 取所需缓冲。 |
| `--short N` | 校准值，否则 32 | 短于 N token 的提示逐 token 运行。 |
| `--mtp [N]` | 校准值，否则 0 | 用模型的 MTP 头每步草拟 N 个 token。 |
| `--mtp-model PATH` | 模型旁的 MTP 头 | 从配套 GGUF 取 MTP 头。未指定时，没有头的模型会取同目录 `mtp-<模型文件名>` 或该目录唯一的 MTP 头。 |
| `--draft-model PATH` | 无 | 用独立模型草拟；需要 `--gpu`，不能与 `--parallel` 同用。 |
| `--spec-type LIST` | `none` | 从上下文中已有的文本草拟，无需草稿模型。 |
| `--spec-draft-n-max N` | 16 | `--spec-type`：每步检查的最大草稿 token 数。 |
| `--spec-ngram-size-n N`、`--spec-ngram-size-m N`、`--spec-ngram-min-hits N` | 12、48、1 | `--spec-type`：键长度、草稿窗口、开始草拟所需命中数。 |
| `--lookup-cache-static FILE`、`--lookup-cache-dynamic FILE` | 无 | `--spec-type`：lookup cache 文件。 |
| `--prefill-cpu`、`--cpu-frac F` | 关、自适应 | 提示分块让部分专家在 CPU 上跑。`--cpu-frac` 固定比例（0–1）；输出可能略有不同。 |
| `--pin` | 关 | 把 CPU 专家线程绑定到物理核；仅一台机器上测过。 |
| `--host-share N` | 0（关） | 需要 `--arena` 与 CUDA；所有测量中都更慢。 |
| `--no-fused` | 关 | 使用两段式 CPU 专家路径。 |
| `--fixed-experts` | 关 | 从不搬动专家，用于需要可重复的运行；或 `STRATA_FIXED_EXPERTS=1`。 |
| `--llama-numerics` | 关 | 对齐 llama.cpp 数值以便对照验证；更慢。 |

- `--chunk`：未指定时，GPU 加载若显存不足会把分块减半直到 512 并说明；固定 `--chunk N` 则直接失败。无法容纳 arena 的模型改加载固定 4096
  （同样重试时减半）；`dynamic` 加载显存不足时先把 `STRATA_CHUNK_MAX` 减半，最低到 `STRATA_CHUNK_MIN`。
- `--chunk dynamic`：一个 arena 从起点放专家池、顶端放提示缓冲，提示用不到的显存留给专家（16 GB 卡上 6180 个槽位驻留，`--chunk 2048` 为 6060）。
  超出缓冲的提示把最冷的专家交给主机缓冲（后端支持写入注册时用锁页内存），之后池子收回显存。缓冲最多占 RAM 的四分之一，这个上限也就是分块的
  增长上限（`STRATA_CHUNK_MIN` / `STRATA_CHUNK_MAX` 约束它）。固定分块在加载时预留暂存、不留主机副本。设了 `--vram-margin` 时，arena 在各后端都
  在余量加上之后产生的暂存（QSA 缓冲、最大分块的 int8 激活行）之外留空。稠密模型、LoRA、`--parallel` 大于 1、多流模型、`STRATA_MAP_EXPERTS`、
  `STRATA_KV_GROW_MOE` 非 0，以及没有 RAM 留给主机缓冲的加载，都会保持固定 4096 分块并说明，此时显式 `STRATA_EXPERT_MB` 槽位预算不生效（由
  arena 决定池大小）。
- `--mtp` 需要带 MTP 头的 GGUF，如 Qwen3.6-35B-A3B 的 MTP 文件；哪些模型有头、哪些需要 `--mtp-model` 见 [MODELS.md](MODELS.md)。
- 草拟只在大部分专家在显存时才划算；CPU 专家占多数的 token 上，`--mtp 1` 比不草拟还慢。
- 草拟保持采样分布；贪婪输出在近似并列处可能不同。带 grammar 或 logit bias 的请求不草拟。
- `--draft-model` 接受为该目标模型做的 DFlash / DFlash2 草稿，或同词表的小模型；它会替代目标模型自己的 MTP 头。不适配的 DFlash 文件会被拒绝。
  `--mtp N` 限制每步草拟数（默认 4，DFlash 为块大小减一）。专家部分卸载时默认上限降到 3。带选择器的 8 token DFlash2 草稿在连续两块无命中后
  尝试一个草稿，连续两次命中后恢复上限；`STRATA_DFLASH_BLOCK` 固定块大小并关闭该调整。
- `PATH` 是 `.gguf` 文件、旁边带 `config.json` 的 Hugging Face `.safetensors` 文件，或存放两者的目录。safetensors DFlash 检查点会一次性转换为
  源文件旁的 `model-dflash-q4_0.gguf`。
- `--spec-type` 接受逗号分隔的 `suffix`、`ngram-simple`、`ngram-map-k`、`ngram-map-k4v`、`ngram-mod` 与 `ngram-cache`；对复述提示的输出
  （代码编辑、引用、结构化数据）有效。
- Inkling 2 用 `--draft-model`（DSpark 文件）与 `--spec-type` 草拟，仅 GPU；它会带着警告忽略 `--mtp` 与 `--mtp-model`。

### 服务

| 参数 | 默认 | 说明 |
|---|---|---|
| `--model PATH` | 无 | 要加载的模型；不给时由客户端或对话页选择。 |
| `--router FILE` | 无 | 提供 FILE 中的多个模型，一次加载一个，见 [路由文件](#路由文件)。 |
| `--default-model NAME` | 无 | 配合 `--router`：启动时预加载的 section 名。 |
| `--addr ADDR` | `127.0.0.1:8080` | 监听地址。 |
| `--models-dir DIR` | 模型目录 | 对话页提供的 `.gguf` 模型所在目录。 |
| `--api-key KEY` | 无 | 管理密钥：每个请求都要带 `Authorization: Bearer KEY`。 |
| `--parallel N` | 1 | 同时回答的请求数（GPU），见 [并行请求](#并行请求)。 |
| `--max-tokens N` | 上下文剩余量 | 请求可要求的最多回复 token，也是默认值。 |
| `--max-body MIB` | 8 | HTTP 请求体上限（MiB；保存的聊天与沙箱文件至少 256 / 48 MiB）。 |
| `--auto-unload SECONDS` | 永不 | 这么久没有聊天请求后释放模型。 |
| `--alias NAME` | 文件名 | `/v1/models` 与回复中的模型名。 |
| `--no-webui` | 关 | 只提供 API，`/` 返回 404。 |
| `--cors-origin LIST` | 无 | 允许从浏览器调用服务器的来源，或 `*`。 |
| `--allowed-hosts LIST` | `STRATA_ALLOWED_HOSTS` | 绑定 `0.0.0.0` 时允许的局域网主机名（如 `ai-server.lan`）。 |
| `--mcp FILE` | `STRATA_MCP` | 见 [工具（MCP）](#工具mcp)。 |
| `--slot-save-path DIR`、`--prompt-cache PATH` | 无 | 见 [提示词缓存](#提示词缓存)。 |
| `--api-keys FILE`、`--usage-log FILE` | 无 | 客户密钥与请求日志。 |

- `--auto-unload 600` 在 600 秒无聊天请求后释放显存与进程内存；下一次聊天请求会重新加载并重新 prefill 整个提示。期间模型仍出现在
  `/v1/models` 里并保留上次的有效上下文上限；`/health` 在 `max_context` 中报告同样的上限，并以 `"unloaded": true` 返回 200。
- `--cors-origin http://127.0.0.1:9999` 会在密钥检查前对预检 `OPTIONS` 返回 204；请同时设置 `--api-key`：否则浏览器打开的任何页面都能用这个服务。
- KVMem 参数（`--kvmem`、`--kvmem-always`、`--kvmem-budget` 等）见 [KVMEM.md](KVMEM.md)。

### 预设

`--preset FILE` 写在命令之后。文件每行一个 `name = value`，对应一个参数；键名用 `-` 或 `_` 均可。

```toml
# qwen-32k.toml
model = "/models/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf"
ctx = 32768
kv = "q8"
fixed_experts = true
device = [0, 1]
```

```bash
ai00-engine serve --preset qwen-32k.toml --ctx 8192   # 命令行参数优先
ai00-engine calibrate --preset qwen-32k.toml          # 把调好的 chunk、mtp、short、threads 写回文件
```

- 只有其他命令才有的键会被跳过，因此一个文件可同时用于 `serve`、`chat` 与 `calibrate`。
- 不是任何参数的键会报错。布尔参数可设为 `true`，但不能在文件里关掉。
- `calibrate --preset` 替换文件中已有的对应行，保留注释。

### 路由文件

`serve --router FILE` 从一个文件提供多个模型，一次加载一个。文件用预设语法：第一个 section 之前的 `name = value` 行是服务与所有模型的共享参数，
每个 `[name]` section 是一个模型，以 section 名命名。

```toml
# router.toml
addr = "0.0.0.0:8080"
kv = "q8"

[small]
model = "Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf"   # 路径，相对于路由文件所在目录
ctx = 32768

[big]
model = "nokeepai/Qwen4-35B-A3B-Unbound-GGUF:Q6_K"   # Hugging Face 模型
ctx = 262144
temp = 0.85
```

- 聊天请求的 `model` 为 section 名时，按该 section 的参数加载模型；模型目录里的模型也可选。路由模型在 `/v1/models` 中按别名排在最前。
- `model` 是相对于路由文件目录的路径，或 Hugging Face 的 `owner/repo/file.gguf` / `owner/repo:TAG`。磁盘上不存在的文件会在启动时、
  服务开始监听前下载到模型目录。
- 多个 section 可以指向同一文件。例如 `[precise]` 与 `[creative]` 都用 `model = "a.gguf"` 但 `temp` 不同；切换 section 名会按所选参数重新加载。
  按路径加载且未给 section 名时，用文件顺序中第一个匹配的 section。
- section 的参数替换共享参数；命令行参数又优先于两者。文件或命令行给出的采样参数（`temp`、`top_k` 等）对该文件的模型也优先于聊天请求中的同名字段。
- `--default-model NAME` 在启动时加载某个 section，而不是空载等请求指定；写在第一个 section 之前则是 `default-model = NAME`。它也可以是一个模型文件，相当于 section 里的 `model`。
- `--router` 与 `--model`、`--alias` 冲突，且不再用 `--preset`：文件本身已包含参数。

### 校准

```bash
ai00-engine calibrate --model model.gguf
ai00-engine calibrate --model ~/models     # 目录及其子目录里的每个模型
```

`calibrate` 测量最优分块、草拟数量、短提示阈值与 CPU 线程数；之后的运行会读取它们，除非被参数覆盖。选项见下文。

结果写到 `~/.cache/ai00_engine`（设置了 `$XDG_CACHE_HOME` 时为 `$XDG_CACHE_HOME/ai00_engine`，Windows 为 `%LOCALAPPDATA%\ai00_engine`）。
容器里请把 `XDG_CACHE_HOME` 指向挂载路径，否则 `docker run --rm` 退出时会丢掉文件。

CUDA NVRTC cubin 默认也用该目录。`STRATA_CUBIN_CACHE_DIR` **只**移动 cubin，用于多个运行或服务需要共享可写 cubin 目录的场合；它不是
`XDG_CACHE_HOME` 的别名：路由配置、校准结果与 HIP 路径仍由 `XDG_CACHE_HOME`（或 `%LOCALAPPDATA%`、`~/.cache`）决定。空值视为未设置。
缓存键不变：对生成的源码、目标架构与 NVRTC 标签（工具链版本加 `STRATA_NVRTC_OPTS`）做哈希；cubin 只在同一三元组下复用，NVRTC 版本 /
架构检查仍然生效。写入通过改名发布，并行进程不会读到不完整的 cubin。

## Server API

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -H "Authorization: Bearer secret" -d '{"messages": [{"role": "user", "content": "Hello"}], "stream": true}'

# Claude Code、OpenCode 等 Agent 使用 OpenAI 地址。
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_API_KEY=secret ANTHROPIC_MODEL=local \
  ANTHROPIC_SMALL_FAST_MODEL=local claude
```

| 路由 | 作用 |
|---|---|
| `POST /v1/chat/completions` | OpenAI 聊天补全，流式或非流式。 |
| `GET /v1/models` | 已加载模型排最前，其后是对话页提供的其余模型。 |
| `POST /v1/messages` | Anthropic Messages API：文本、`tool_use` 与 `tool_result` 块，密钥放在 `x-api-key`。 |
| `POST /v1/messages/count_tokens` | Messages 请求的 token 数。 |
| `GET /props` | 同 llama-server：`default_generation_settings.n_ctx`、`n_ctx_train`、`model_alias`、`total_slots`。 |
| `POST /tokenize`、`POST /detokenize` | 同 llama-server。 |
| `GET /slots` | 实时 GPU 槽位。请求期间 `n_prompt_tokens` 为完整提示大小，`n_prompt_tokens_processed` 在 prefill 中递增；空闲时两者归零。客户密钥只能看到自己的槽位。 |
| `POST /slots/0?action=save` | 也有 `restore` 与 `erase`，见 [槽位保存与恢复](#槽位保存与恢复)。 |
| `POST /v1/vram` | 见 [出借显存](#出借显存)。 |
| `POST /api/load` | 见 [对话页](#对话页)。 |
| `POST /api/unload` | 释放模型，效果同 `--auto-unload`；也支持 llama-server 的 `/models/unload`。见下文。 |
| `GET /health` | 健康检查；模型休眠（`--auto-unload`）时报告 `max_context` 与 `unloaded`。 |

`POST /api/unload` 需要管理密钥。请求体为空、`{}`，或 llama-server 的 `{"model": "name"}`（不检查名字：一次只加载一个模型）。
设了密钥的服务也接受表单 POST；未设密钥的服务只接受 JSON，避免其他网页从浏览器发出请求。正在运行的请求会先结束。释放模型后返回
`{"status":"ok","success":true,"unloaded":true,"model":"<name>"}`，未加载模型时 `"model":null`。下一次聊天请求会重新加载模型，即使没有 `--auto-unload` 也是如此。

### 请求字段

| 字段 | 作用 |
|---|---|
| `model` | `/v1/models` 中的名字：去掉 `.gguf` 的文件名。若与已加载模型不同则切换模型。 |
| `temperature`、`top_k`、`top_p`、`min_p`、`seed` | 采样；覆盖参数与 GGUF 的 `general.sampling.*`。未给时用参数值，再否则用 GGUF 的值。 |
| `presence_penalty`、`frequency_penalty`、`repeat_penalty`、`penalty_last_n` | 同 [采样](#采样) 中的参数。 |
| `dry_multiplier`、`dry_base`、`dry_allowed_length` | DRY 采样。 |
| `max_tokens`、`max_completion_tokens` | 回复上限。未给且没有 `--max-tokens` 时，回复持续到模型停止或上下文用满。 |
| `stop`、`n` | `stop` 最多 16 个字符串；`n` 必须为 1。 |
| `logit_bias` | -100 到 100，加到 logits 上；-100 与 `false` 禁用该 token。 |
| `grammar` | llama.cpp 的 GBNF 字符串，如 `root ::= "yes" \| "no"` 或 `grammars/json.gbnf`。 |
| `response_format` | 让回复成为 JSON。 |
| `tools`、`tool_choice` | 同 OpenAI API；`tool_choice: "required"` 并不强制必须调用。 |
| `chat_template_kwargs.enable_thinking` | 开启或关闭思考。Anthropic：`thinking: {"type": "enabled"}` 或 `{"type": "disabled"}`。 |
| `reasoning_effort` | `"none"` 对所有模型关闭思考；优先级高于 `enable_thinking`。 |
| `thinking_budget`、`chat_template_kwargs.thinking_budget` | 覆盖 `--thinking-budget`。Anthropic：`thinking.budget_tokens`。 |
| `chat_template_kwargs.preserve_thinking` | 覆盖 `--preserve-thinking`。 |

- `model`：进行中的回复先结束，然后在加载完成后回答请求。未知名字由已加载模型回答。加载失败返回 `503` 与原因，下一次聊天请求会加载之前那个模型。
  设了 API key 时只有管理密钥能看到并切换其他模型。
- `logit_bias` 接受 OpenAI 对象 `{"15339": -100}` 与 llama.cpp 列表 `[[15339, -100], ["hello", 5], ["hello", false]]`。文本作用于它的每个 token；
  未知 token id 返回 `400`。
- `grammar`：语法完成后回复才结束。除非 `enable_thinking` 打开思考，否则思考关闭；打开时语法从 `</think>` 之后生效。语法解析失败返回 `400` 与原因。
- `response_format`：`{"type": "json_object"}` 接受任意 JSON 对象；`{"type": "json_schema", "json_schema": {"schema": {...}}}` 或 llama.cpp 的
  `{"type": "json_object", "schema": {...}}` 接受符合 schema 的 JSON；`{"type": "text"}` 为默认。与 `grammar` 同用时返回 `400`。
- schema 可用 `type`（单个或列表）、`properties`、`required`、`items`、`enum`、`const`、`anyOf`/`oneOf`、单一 schema 的 `allOf` 与本地 `$ref`
  （`#/$defs/...`）。长度、数量、`pattern`、`format` 与数值范围不检查。
- `/v1/messages` 不接受 `grammar` 与 `logit_bias`。
- 最后一条消息是 assistant 且没有工具调用时，视为续写该消息，回复只含新文本。
- 超过上下文的提示返回 `400`，内容为 `prompt is too long: N tokens, the limit is M (the request exceeds the available context size; raise --ctx)`；
  Pi 这类 Agent 会据此开始压缩。
- 提示按模型自己的聊天模板渲染，行为同 llama.cpp 的 `--jinja`；要换模板见 [聊天模板](#聊天模板)。
- Inkling 2 关闭思考时，回复直接以答案开头（声明了工具的请求除外）。逐模型思考档位见 [MODELS.md](MODELS.md)。
- `POST /tokenize` 接受 `{"content": "text", "add_special": false, "with_pieces": false}`，返回 `{"tokens": [...]}`；带 pieces 时每项为
  `{"id", "piece"}`。`POST /detokenize` 接受 `{"tokens": [...]}`，返回 `{"content": "text"}`。

### 回复

- 思考内容在 `/v1/chat/completions` 中是 `reasoning_content`，在 `/v1/messages` 中是 `text` 块之前的 `thinking` 块。流式时以 `thinking_delta`
  分片发出，并以空的 `signature_delta` 结束。
- 工具调用以 `tool_calls` 返回，`finish_reason: "tool_calls"`。流式聊天在模型写出调用名后立即发送名字；使用 `<function=..>` 形式调用
  （Qwen3.5、Qwen3.6、Qwen3 Coder）的模型还会边写边流式输出字符串参数；其他格式与 Messages API 在调用完成时发送参数。
- 每个回复都带 `usage` 与 llama-server 的 `timings` 块：`prompt_n`、`prompt_ms`、`prompt_per_second`、`predicted_n`、`predicted_ms`、
  `predicted_per_second`、`cache_n`，有草拟时还有 `draft_n` 与 `draft_n_accepted`（草拟与接受的 token 数，名称与 llama-server 一致）。
  llama-swap 会据此显示速度与草稿接受率。
- 流式回复在提示运行前就发出响应头。提示运行期间及工具调用暂留期间，每 15 秒发送一次 SSE 注释 `: keep-alive`。

### 并行请求

服务一次回答一个请求。`serve --parallel N`（GPU）可同时解码至多 N 个。实测速度见 [README](README.md)。

- `--parallel` 下不开启 MTP 草稿；`--parallel` 会被降到显存放得下的槽位数。
- 没有专家的模型每个槽位的 KV 缓存从 512 token 开始、按需翻倍直到 `--ctx`；显存不足无法增长的请求单独失败，或在 `STRATA_KV_WINDOW=1` 时保留滑动窗口
  （见 [K/V 缓存](#kv-缓存)）。
- 从 4 个请求同时解码（带专家的模型为 16 个）起，使用一次批量前向；此时负载下的贪婪输出可能在近似并列处与单独运行不同。
- 图像请求（`--mmproj`）也占一个槽位。

### 主引擎之外的模型

Gemma 4、GLM-5.3、DeepSeek-V4.1、Hy4、Kolibri 1.1、GigaChat 4、Inkling 2、Raon-1、NemoChonk（Mistral 5 Nano）与 Muse Glimmer 走它们自己的代码路径，
限制如下。逐模型说明见 [MODELS.md](MODELS.md)。

- 一次一个请求。等待中的流式聊天在排队 10 秒后先发响应头，之后每 15 秒发 `: keep-alive`；发头之后的拒绝以一行 `data: {"error": ...}` 返回。
- 贪婪。`logit_bias` 与 `grammar` 可用。Inkling 2 与 NemoChonk 也可采样（`temperature`、`top_k`、`top_p`、`min_p`、`seed`）；
  只有设置 `STRATA_FIXED_EXPERTS=1` 时同一个 seed 才重复同样的文本。
- 只支持 `/v1/chat/completions`，没有 `/v1/messages`；工具调用在结束时发送。
- 槽位接口与 `/v1/vram` 返回 501；`calibrate` 只测它们的 prefill chunk。

## 提示词缓存

当请求重复上一轮的消息并追加新内容时，只 prefill 新增部分；回复在 `usage.prompt_tokens_details.cached_tokens` 中报告。

- Qwen3.6 的模板会丢掉历史回复中的思考块，导致每次新的用户消息都整段 prefill；Ai00-X Engine 默认保留这些块，`--preserve-thinking false`
  则遵循模板。
- 历史不同的请求（例如 Agent 为标题发出的旁路请求）会把对话停放（park）到主机内存（`--cache-ram`）；下一次延续它的请求再取回。
- `--prompt-cache PATH` 让最后一次对话与最新 4 个停放的对话跨重启或模型切换保留。传文件用于单个模型；传目录（已存在或以 `/` 结尾）则按模型路径
  存成 `<model>-<hash>.stratapc` 文件，切换模型时各自保留。文件只会被相同模型布局、`--kv` 与设备切分的运行读取；不兼容或无法读取的已有文件保持不动。
  配合 `--cache-ram 0` 时每个模型最多停放 2048 MB。
- 使用客户密钥时，每个密钥只复用自己的缓存对话。

### 槽位保存与恢复

`serve --slot-save-path DIR` 打开 llama-server 的槽位接口；它们需要管理密钥且主引擎在 GPU 上运行，未指定该参数时返回 501。

| 请求 | 结果 |
|---|---|
| `POST /slots/0?action=save`，请求体 `{"filename": "a.bin"}` | 把槽位 0 的缓存提示写入 `DIR/a.bin`，返回 `n_saved`、`n_written`、`timings.save_ms`。 |
| `?action=restore`，同样请求体 | 读回；返回 `n_restored`、`n_read`、`timings.restore_ms`。 |
| `?action=erase` | 丢弃；返回 `n_erased`。 |

下一次以恢复的 token 开头的请求只 prefill 其余部分，重启后同样有效。文件只会被相同模型、`--kv` 与设备切分的运行读取。文件名只能由字母、数字、`-`、`_` 与 `.`
组成，不含目录。`--parallel` 下槽位 id 为 0 到 N-1，正在回答请求的槽位会被拒绝。

### 出借显存

`POST /v1/vram`，请求体 `{"reserve_mib": N}`，会缩小或扩大专家缓存，直到显卡空闲 N MiB（计入所有程序占用）。需要管理密钥且主引擎运行；
`null` 或 `{}` 恢复模型加载时的 `--vram-margin`。

- 失去槽位的专家改在 CPU 上跑，回答继续但更慢。
- 返回包含 `status`、`reserve_mib`、`mapped`、`expert_slots`、`expert_slots_full`、`expert_cache_mib`、`expert_cache_full_mib`、`vram_free_mib`
  与 `devices` 列表，或 400 加原因。
- `mapped: true`（`STRATA_MAP_EXPERTS`）表示专家就地读取、没有可调槽位：调用是空操作，只报告仍空闲的内存。
- 缓存不会低于其下限，因此要对照 `vram_free_mib` 检查余量要求。
- 释放旧槽位之后出错会让缓存不可用，需要重新加载模型。
- 该请求跟随 PolyStrata 的 `POST /v1/vram`。

## 多卡

```bash
ai00-engine serve --model model.gguf --gpu --device 0,1 --split 30,70
```

`--device 0,1` 按空闲显存比例把层分到各卡，让更多专家留在显存。各卡轮流运行：一个请求得到更多显存，而不是单卡的两倍速度。

- `--split 30,70`（或 `STRATA_SPLIT`）按 `--device` 顺序手工指定各卡的层比例；某张卡更慢或处于慢 PCIe 链路时使用。加载时会打印每张卡的层数与主机到显存的拷贝速率。
- 编号在两个后端下都指同一张卡。NVIDIA 卡排在前面（按 CUDA 的编号：默认最快的在前，不一定与 `nvidia-smi` 顺序一致），然后是其他 Vulkan 设备（独立显卡先于核显）。
  加载时会打印每个编号对应的卡（`cuda device 1: ...` 或 `vulkan device 1: ...`）。
- MTP 头在最后一张设备上运行；EAGLE3 头在切分下不带草稿解码。
- `--backend hip` 只跑一个设备，拒绝 `--device 0,1`。
- `--rpc HOST:PORT` 把前几层放到另一台机器的 GPU 上运行（远端运行 `ai00-engine rpc-worker`）。
- `calibrate` 会忽略 `--split` 并给出提示；每种设备顺序有自己的文件（`strata-<model>-dev0-1.json`、`-dev1-0.json`），所以也要校准 `--device 1,0` 以比较顺序。
- AMD 卡在另一张卡工作时会降频；校准会考虑这种切分（一份双卡报告在调优后从 44 提到 57 tok/s）。

### Inkling 2 多卡

Inkling 2 的 `--device 0,1` 需要显式开启：即使有两张卡，默认也只用一个。双卡时 24 个专家层按整块（slab）放置，加载行会说明放了多少、放在哪里；
注意力与尾部留在 GPU 0。内核开关见[变量表](#测试与调优变量)。

## 页缓存

放不进显存的专家通过页缓存从 GGUF 文件读取。

| 情况 | 处理方式 |
|---|---|
| ZFS 设 `primarycache=metadata` | 每次运行都重新从磁盘读专家；换能缓存数据的文件系统，或复制到 tmpfs。 |
| btrfs 开 `compress`（CachyOS 默认） | 比 RAM 大的模型每 token 的 CPU 专家耗时约为 XFS 的两倍，加载时会提示。先把模型复制到标记 `chattr +m` 或 `chattr +C` 的目录，或换文件系统。 |
| 网络文件系统（SMB、NFS、FUSE 挂载） | 不会预读；`STRATA_PRELOAD=1` 仍会预读。 |
| LXC 容器里的 Docker | 看不到内存上限；给 Docker 容器单独的 `--memory`，或设 `STRATA_PRELOAD=0`，ZFS 上再加 `STRATA_DIRECT_ROWS=1`。 |

- 在留 4 GiB 余量下能装进 RAM 的模型文件从启动起就在后台读入页缓存。Linux 上若 cgroup 内存上限更低则以它为准（容器或设有 `MemoryMax` 的 systemd 单元）。
- 只装 Qwen3.8 Flash-Next n-gram 表的文件（27 GB）不计入大小。ZFS 上模型装不进 RAM 时，该表的行用 `O_DIRECT` 读取。
- 装不下的模型不预读，因此 `serve` 会在加载时为每个带路由专家的模型做一次不计时的 512 token prefill 预热，日志打印 `warm-up: ... s`。
- `STRATA_HUGEPAGE=1` 在比 RAM 大的模型上反而更慢（约 69–78 对 115 tok/s），这种场景请保持关闭。

## 测试与调优变量

| 变量 | 作用 |
|---|---|
| `STRATA_VK_F16_TRUNC=1` | 只有 `tests/kernels.rs` 读取。让参考实现对会向零舍入 f16 的 Vulkan 驱动做同样舍入。任意值（包括 `0`）都会启用，取消设置即关闭；不影响推理。 |
| `STRATA_ATT_GQA_MIN=N` | GPU decode attention 从位置 N 起切换到长上下文 kernel（默认 2048；0 为总是切换）。用于测试从约 2048 token 起打印垃圾的驱动。AMD 卡配 AMD 驱动（非 RADV）时 decode 从不切换长上下文 kernel，设置该变量会取消这一行为。 |
| `STRATA_CUDA_QSA_GATHER=N`、`STRATA_CUDA_QSA_GATHER=auto` | 仅 CUDA QSA prefill：从提示位置 N 起，符合条件的选中 cell 走 gather kernel 而非 tile sweep。未设或 `0` 保持 masked attention。`auto` 取模型 QSA `idx_top_k` 乘以 `STRATA_CUDA_QSA_GATHER_FACTOR`；缺少 top-k 或溢出则不改用 gather。实验性，其他模型与 GPU 请先测量。 |
| `STRATA_CUDA_QSA_GATHER_FACTOR=N` | `auto` 的倍数（默认 50），仅在阈值是 `auto` 时读取；数字阈值优先。 |
| `STRATA_CHUNK_MIN=N`、`STRATA_CHUNK_MAX=N` | `--chunk dynamic`：缓冲静止时持有（默认 256，最多 `--ctx`）与提示最大增长到（默认 16384，最多 `--ctx`）的 token 数；小于 64 忽略。更长的提示分多轮 prefill，主机缓冲限制增长时轮数更多。 |
| `STRATA_STAGE_EARLY=N`、`STRATA_STAGE_EARLY_SCALE=1` | Prefill（HIP）：在下一层的注意力或 DeltaNet 运行期间，用独立拷贝队列提前复制预测未命中的专家，最多 N 个；带 `_SCALE` 时 N 为 16384 token 分块下的窗口并随分块缩小。`448` 加 `_SCALE` 在 Qwen3.8-Flash-Next + `--chunk dynamic`（8K 与 32K）上 prefill +5%；不带 `_SCALE` 的 448 使 `--chunk 4096` 慢 4–6%。未设：HIP 不做提前复制。 |
| `STRATA_CPU_PREFILL_CHUNK` | `--fast-cpu` 每个 prefill 分块的 token 数（默认 32）。 |
| `STRATA_CPU_SHARED_INT=1` | `--fast-cpu`：对有自己的 kernel 的 Q 与 IQ 类型也使用共享整数路径。 |
| `STRATA_PTQ1_REPACK=0` | 保留文件的 PTQ1_0 布局：不复制到 RAM，更慢。 |
| `STRATA_AVX512=1` | 为 CPU 专家启用 AVX-512 kernel（需为支持 AVX-512 VNNI 与 VBMI 的 CPU 构建；release 二进制不含）。贪婪输出在近似并列处可能改变。 |
| `STRATA_TQ_F32=1` | trellis 文件（Gyro TQ2_T、TQK6、TQK7）的 CPU 专家用 f32 kernel：更慢，贪婪输出不同。 |
| `STRATA_DFLASH_Q8=1` | 转换后的 DFlash 草稿读写 `model-dflash-q8_0.gguf`。 |
| `STRATA_DFLASH_RECONVERT=1`、`STRATA_DFLASH_BLOCK=N` | 重新转换 DFlash 检查点；固定 DFlash 块大小。 |
| `STRATA_BATCH_MIN` | 从多少并发解码请求起 `--parallel` 使用批量前向。 |
| `STRATA_VISION_CPU=1` | `--gpu` 时把图像编码器留在 CPU。 |
| `STRATA_IMAGE_MIN_TOKENS=N`、`STRATA_IMAGE_MAX_TOKENS=N` | 图像 token 预算：更小的图放大到至少 N，更大的图缩小到至多 N。 |
| `AI00_ASR_URL` / `AI00_TTS_URL` | Console 语音演示页代理访问的 ASR / TTS 服务地址（默认 `http://127.0.0.1:8091` / `8092`）。 |
| `AI00_ASR_MODEL_DIR` / `AI00_TTS_MODEL_DIR` | 覆盖 ASR / TTS 模型目录（复用已有本地目录，Console 不删除）。 |
| `AI00_ASR_ENGINE=tinyasr|qwen` | 强制 `asr` 子命令后端（默认按模型目录是否含 `.tzf(.gz)` 自动选择）。 |
| `AI00_TINYASR_THREADS` / `AI00_TINYASR_BEAM` | TinyASR 推理线程数（默认所有逻辑核）/ 全上下文 beam 宽度（默认 4，1 为贪婪最快）。 |
| `STRATA_VERBOSE=1` | 打印开发者行（驱动能力、内存细节、worker 计数），写 bug 报告时附上。 |
| `STRATA_WARMUP=0` | 跳过 `serve` 的预热 prefill。 |
| `STRATA_PRELOAD` | `1` 强制后台读入模型文件，`0` 关闭。 |
| `STRATA_PRELOAD_PLE=1` | 当模型与表在留 4 GB 余量下能装进 RAM 时，后台顺序把单独的 PLE n-gram 表分片读入可驱逐的 OS 页缓存，避免解码等盘。 |
| `STRATA_PLE_RANDOM=0` | 对 n-gram 表沿用旧规则：仅模型装不进 RAM 时才用 `MADV_RANDOM`。默认表总是用它（`STRATA_PRELOAD_PLE` 时不），因为逐行缺页会读入预读窗口并把提示的行挤出页缓存。 |
| `STRATA_PLE_AHEAD=0` | 不在 prefill 分块之前提前读取整个提示所需的 n-gram 表行。默认由后台线程在分块运行期间拉入页缓存。 |
| `STRATA_PLE_TILE=N` | Qwen3.8 Flash-Next prefill：PLE 块每次跑 N 行，使临时量只占 prefill 缓冲的 N 行而非整个分块（每 token 少约 34% 缓冲）；配合 `--chunk dynamic` 省出的显存变成专家槽位。输出逐位一致。默认 0（关）；实测值 1024。 |
| `STRATA_DIRECT_ROWS` | `1` 在任何文件系统上都用 `O_DIRECT` 读 n-gram 表行，`0` 从不。 |
| `STRATA_HUGEPAGE=1` | 请求模型映射使用大页。 |
| `STRATA_KV_HOST=all`、`STRATA_KV_HOST=N` | 主机内存中的 KV 缓存：所有注意力层，或从第 N 块起（从 0 计）。支持 CUDA、HIP 与 Vulkan（GPU 经 PCIe 读取，Vulkan 无 CPU decode attention）。`--kv-host` 参数优先。见 [主机内存中的 KV 缓存](#主机内存中的-kv-缓存)。 |
| `STRATA_HA_THREADS=N` | 主机内存 KV 缓存上 CPU decode attention 的线程数（默认所有逻辑核）。 |
| `STRATA_HA_NO_STAGE=1` | Prefill 经 PCIe 读主机缓存，而不是复制到显存。 |
| `STRATA_HA_MAILBOX=1` | CPU attention 等待自旋线程而不是流主机函数（实测相同）。 |
| `STRATA_HA_PROF=1` | 每 320 次调用打印一次 CPU attention 的单次耗时。 |
| `STRATA_COLD_KEEP=1` | 把复制到显存的字节标记为可回收，而不从页缓存丢弃。 |
| `STRATA_CUBIN_CACHE_DIR` | 未设：`XDG_CACHE_HOME`/`LOCALAPPDATA`/`~/.cache` + `ai00_engine` | 仅 CUDA NVRTC cubin 的目录；空值视为未设。不影响校准、路由配置与 HIP 路径；键与 NVRTC 版本 / 架构检查不变。见 [校准](#校准)。 |
| `STRATA_ADAPT_EVERY`、`STRATA_ADAPT_SWAPS` | `serve` 从回复中学习专家放置的频率；默认每 16 个 token 换 16 个。 |
| `STRATA_PREFILL_PROTECT=0` | 允许提示自由放置专家；默认 `serve` 中一次提示最多移动 10% 的专家槽位。 |
| `STRATA_RESET_COUNTS=1` | 对其他命令也打开该 `serve` 行为。 |
| `STRATA_INKLING2_MODEL` | 仅 `tests/inkling2_forward.rs` 使用的 GGUF 路径。 |

Inkling 2：

| 变量 | 默认 | 作用 |
|---|---|---|
| `STRATA_DS_FAST_KERNELS` | `auto` | `auto`：只在多于一个设备时启用快 kernel；`1` 在单卡强制开启，`0` 在双卡关闭。 |
| `STRATA_DS_PLAIN_FIRST` | 未设（`chat`/`serve`/`bench` 设为 `1`） | 让普通权重留在 GPU 0。 |
| `STRATA_DS_PF_TOKENS` | 单卡 2048，双卡 512 | 一个提示分块的 token 数（至多 2048）。 |
| `STRATA_DS_KV_TOKENS` | `--ctx` | GPU 0 在放弃一个 slab 之前还必须能容纳的 KV 行数。 |
| `STRATA_DS_PROF` | 未设 | 打印 `inkling2: preloaded N/24 ...` 与逐分块 profile。 |
| `STRATA_DS_NO_AFFINITY` | 未设 | 按专家而不是按堆叠张量选择 GPU。 |
| `STRATA_DS_NO_SEG_GRAPH` | 未设 | 不捕获分段 decode 图。 |
| `STRATA_CTRL_TILE` | 跟随 `FAST_KERNELS` | `0` 强制使用逐 token 控制器。 |
| `STRATA_DS_ATTN_OLD`、`STRATA_DS_ATTN_KP4` | 关 | `1` 选择旧版或四查询注意力 kernel；`OLD` 优先于 Q8 开关。 |
| `STRATA_DS_ATTN_Q8_SHARED`、`STRATA_DS_ATTN_Q8_HD128` | 开 | 头维度 128 的 CUDA Q8 注意力 kernel（prefill 与 decode）；`0` 关闭其中一个。 |
