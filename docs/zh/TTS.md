[简体中文](TTS.md) · [文档索引](../../README.md)

[总览](README.md) · [使用文档](USAGE.md) · [模型与模型库](MODELS.md) · [HTTP API](API.md) · [KVMem](KVMEM.md) · [致谢](THANKS.md)

# TTS 语音合成教程

本页教你怎么用 Ai00-X Engine 把文字合成语音：先选后端、装模型、起服务，再用 Web Console、`curl` 或 Python 合成第一段音频，最后是参数、流式、调优和排错。命令与接口的完整清单见 [使用文档](USAGE.md) 与 [HTTP API](API.md)。

## 1. 先选后端：Qwen3-TTS 还是 mili-tts

| | Qwen3-TTS 1.7B | mili-tts |
|---|---|---|
| 定位 | 大而全：952 个官方预置音色、语气指令、参考音频克隆 | 轻量：中英双语 + 独立中文音色，CPU 实时 |
| 运行设备 | `--gpu`（CUDA / Vulkan）或 CPU | 纯 CPU（`--gpu` 被忽略） |
| 模型体积 | 约 1.76 GB（Q4_K_M） | 主干约 5 MB，FiLM 音色约 126 KiB |
| 推荐配置 | 显存 4 GB、内存 8 GB | 普通 CPU 即可，约 30–45× 实时 |
| 特色能力 | `instruct` 语气指令、952 预置音色、`audio_codes` 参考音频克隆 | `speaker` 音色切换、`speed` 语速、`pitch` 音高；无 `instruct` |
| 获取方式 | Console「模型管理 → 语音模型」一键安装（官方语音库） | 手动下载 [kevinzhow/mili-tts](https://github.com/kevinzhow/mili-tts) 权重放进 `<model-dir>/mili/` |

两条后端共用同一套 HTTP 协议：`POST /v1/tts` 接收 JSON，返回**原始 little-endian f32、24 kHz 单声道 PCM**（裸数据，没有 WAV 头）；`stream=true` 时按块流式返回。

`ai00-engine tts` 的后端选择规则：

- 强制：环境变量 `AI00_TTS_ENGINE=mili` 或 `AI00_TTS_ENGINE=qwen`。
- 自动：`<model-dir>/mili/` 里有文件名含 `trunk` 的 GGUF，或该目录里有独立中文音色 GGUF → mili-tts；否则 Qwen3-TTS。

## 2. 最快上手：Web Console（以 Qwen3-TTS 为例）

前提：已构建 `ai00-engine`（`cargo build --release`）。

1. 启动引擎：不带参数运行 `ai00-engine`（或 `ai00-engine serve`），打开 <http://127.0.0.1:8080>。
2. 安装模型：左侧「模型管理」→「语音模型」→ 找到 **Qwen3-TTS 1.7B**（约 1.76 GB）→「安装语音模型」。模型装到模型目录的 `audio/tts/Qwen3-TTS-1.7B/`（默认模型目录：Windows `%LOCALAPPDATA%\ai00_engine\models`，其他系统 `~/.local/share/ai00_engine/models`），952 个预置音色随 `preset_speakers.zip` 一起解压好。
3. 打开「语音合成 TTS」页：勾选 GPU（没有可用显卡就去掉），点「启动服务」。Console 会在后台拉起
   `ai00-engine tts --model-dir <模型目录> --quant q4_k_m --addr 127.0.0.1:8092 --gpu`，
   并等待 `/health` 就绪（首次加载模型需要一会儿，最长等 240 秒）。
4. 在右侧输入合成文本，选择预置音色（可搜索名称 / 描述 / 方言），需要时填「语气 / 风格指令」与 `temperature`，点「合成并播放」。
5. 试听满意后点「下载 WAV」保存。

演示页调用的是 Console 的同源代理 `POST /api/audio/tts`：它按 `voice_id` 从模型目录的 `preset_speakers/<voice_id>.json` 读出说话人向量，再转发到本机 TTS 服务的 `/v1/tts`，返回 PCM 并附带 `X-Sample-Rate: 24000` 与 `X-Elapsed-Ms`。因此：

- 演示页里的 `voice_id` 就是相对 `preset_speakers/` 的路径去掉 `.json`，例如 `female_youth/0024`；
- 演示页是 Qwen3-TTS 专用（需要预置音色文件）；mili-tts 请用它的内置试听页（见 3.2）或直接调 `/v1/tts`。

## 3. 手动启动服务

### 3.1 Qwen3-TTS

```bash
ai00-engine tts --model-dir D:\models\audio\tts\Qwen3-TTS-1.7B --quant q4_k_m --gpu --addr 127.0.0.1:8092
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--model-dir DIR` | 必填 | 模型目录，见下方结构 |
| `--quant Q` | `q4_k_m` | 量化名：`q4_k_m`（也认 `q4km`）、`q5_k_m`、`q8_0` 等；按 `qwen3_tts_talker.<Q>.gguf` 等文件名查找 |
| `--addr HOST:PORT` | `127.0.0.1:8092` | 监听地址 |
| `--gpu` | 关 | 开启 GPU（CUDA / Vulkan）采样与 Code2Wav 加速；GPU 加载失败会自动回退 CPU 路径 |
| `--backend NAME` | 自动 | `cuda` / `vulkan` / `hip`；指定后 GPU 不可用直接报错，不静默回退 |
| `--ctx N` | `8192` | 上下文 token 数（最小 2048）；提示（指令 + 文本 + 音色）超长会报 `TTS prompt too long` |

模型目录结构（一键安装后的样子）：

```
Qwen3-TTS-1.7B/
├── qwen3_tts_talker.Q4_K_M.gguf      # talker 主模型
├── qwen3_tts_predictor.Q4_K_M.gguf   # predictor（15 个声学码本）
├── qwen3_assets.Q4_K_M.gguf          # 文本 / 编解码嵌入表与投影
├── mtmd/
│   └── mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf   # code2wav 解码器
├── tokenizer/
│   └── tokenizer.json
└── preset_speakers/                  # 952 个预置音色 JSON（9 个分类目录）
    ├── female_youth/0024.json
    ├── male_mid/…
    └── …
```

自己整理模型目录时的查找规则：

- 三个主模型文件名分别以 `qwen3_tts_talker`、`qwen3_tts_predictor`、`qwen3_assets` 为前缀，量化写在文件名里（`<名>.<Q>.gguf`、`<名>-<Q>.gguf`，或旧布局 `gguf_<q>/<名>.gguf`、`gguf/<名>.gguf`、目录根下原名）。
- mmproj 在 `mtmd/`、`mmproj/` 或目录根下查找，文件名需含 `Qwen3-TTS`（或 `qwen3-tts`）或以 `mmproj` 开头。
- tokenizer 在 `tokenizer/tokenizer.json` 或目录根下 `tokenizer.json`。

启动成功的日志（stderr）大致是：

```
loading TTS: talker=... predictor=... assets=... mmproj=...
TTS talker/predictor loaded (gpu=true/true, sampling=gpu/gpu)
TTS code2wav loaded
TTS on-GPU embeddings/hidden: true
TTS on-GPU code2wav: true
TTS server listening on http://127.0.0.1:8092/
```

健康检查：

```bash
curl -s http://127.0.0.1:8092/health
# {"model":"qwen3-tts","status":"ok"}
```

### 3.2 mili-tts

把权重放在 `<model-dir>/mili/`（也可以直接放 `<model-dir>/`，但要有名字含 `trunk` 的 GGUF 才会被识别为 mili）：

```
mili/
├── mili-tts-zh-en-v0.3.0-trunk-pn1p0-q8_0.gguf         # 双语冻结主干（有独立音色时可选）
├── mili-tts-zh-en-v0.3.0-suqing-pn1p0-q8_0.film.gguf   # FiLM 音色：苏晴
├── mili-tts-zh-en-v0.3.0-linxi-pn1p0-q8_0.film.gguf    # FiLM 音色：林溪
├── mili-tts-zh-en-v0.3.0-luchuan-pn1p0-q8_0.film.gguf  # FiLM 音色：陆川
├── mili-yomi-zh-q8_0.gguf                              # 可选：多音字 / 停顿模型
└── mili-tts-zh-suqing-q8_0.gguf                        # 可选：独立中文音色（zh-l1-1）
```

权重来自 [kevinzhow/mili-tts](https://github.com/kevinzhow/mili-tts)（Apache-2.0），完整文件清单、大小与 SHA-256 见 [HTTP API · mili-tts 后端](API.md#mili-tts-后端)。启动：

```bash
ai00-engine tts --model-dir D:\models\tts --addr 127.0.0.1:8092
```

- mili-tts 恒为 CPU，`--gpu` 会打印一行提示后被忽略；`--quant`、`--ctx` 对 mili 无效。
- 音色两类：`.film.gguf` 是挂在主干上的 FiLM 适配器，支持中文 / 英文 / 中英混读（id 取 `film.voice_name`：`suqing`、`linxi`、`luchuan` 或自训的）；独立 `zh-l1-1` 单音色 GGUF 只支持中文，与同名 FiLM 音色冲突时 id 自动加 `-zh`（如 `suqing-zh`）。
- 新增音色：把 `.film.gguf` 或独立音色 GGUF 放进 `mili/`，重启 `tts` 即自动注册，无需改代码。

验证与试听：

```bash
curl -s http://127.0.0.1:8092/health        # {"engine":"mili","model":"mili-tts","sample_rate":24000,"status":"ok","voices":[...]}
curl -s http://127.0.0.1:8092/v1/voices     # {"voices":[{"id":"suqing","name":"苏晴","license":"...","default":true,"film":true,"standalone":false}, ...]}
```

浏览器打开 <http://127.0.0.1:8092/>（或 `/ui`）是 mili 内置的音色试听页：输入文本、搜索音色、按「全部 / 双语 FiLM / AISHELL 基础」筛选，点任意音色的「试听」即可播放，并显示合成耗时。

## 4. 发出第一个合成请求

### 4.1 mili-tts：最小请求

mili 不要求说话人向量，不传 `speaker` 就用默认音色（优先 `suqing`）：

```bash
curl -s -X POST http://127.0.0.1:8092/v1/tts \
  -H "Content-Type: application/json" \
  -d '{"text":"你好，欢迎使用 Ai00-X Engine 语音合成。","speaker":"suqing","speed":1.0,"pitch":0}' \
  -o out.pcm
```

### 4.2 Qwen3-TTS：带上说话人向量

Qwen 后端要求请求里带 `voice.speaker_embedding`（至少 2048 个 float），否则返回 `500 {"error":"voice.speaker_embedding must have 2048 values"}`。预置音色就是现成的向量文件：`preset_speakers/<voice_id>.json`，字段可能是官方格式 `spk_emb` 或桌面格式 `speaker_embedding`；直接调引擎时要改名为 `speaker_embedding`（Console 代理已自动处理）。

下面脚本只用标准库，按项目约定用 `uv` 运行：

```python
# tts_qwen.py —— 用预置音色合成并保存为 WAV
# 运行：uv run python tts_qwen.py
import json
import struct
import urllib.request
import wave
from pathlib import Path

MODEL_DIR = Path(r"D:\models\audio\tts\Qwen3-TTS-1.7B")   # 改成你的模型目录
VOICE_ID = "female_youth/0024"                            # preset_speakers/ 下的相对路径（不带 .json）
TEXT = "你好，欢迎使用 Ai00-X Engine 语音合成。"
URL = "http://127.0.0.1:8092/v1/tts"

spk = json.loads((MODEL_DIR / "preset_speakers" / f"{VOICE_ID}.json").read_text(encoding="utf-8"))
embedding = spk.get("speaker_embedding") or spk.get("spk_emb")
assert embedding and len(embedding) >= 2048, "音色文件缺少 2048 维说话人向量"

payload = {
    "text": TEXT,
    "instruct": "用温和、清晰的语气朗读",
    "voice": {
        "ref_text": spk.get("ref_text", ""),
        "audio_codes": spk.get("audio_codes", []),
        "speaker_embedding": embedding,
    },
    "seed": 42,
    "temperature": 0.7,
    "stream": False,
}
req = urllib.request.Request(
    URL,
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=600) as resp:
    raw = resp.read()

samples = struct.unpack(f"<{len(raw) // 4}f", raw)
pcm16 = b"".join(struct.pack("<h", int(max(-1.0, min(1.0, s)) * 32767)) for s in samples)
with wave.open("out.wav", "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(24000)
    w.writeframes(pcm16)
print(f"out.wav: {len(samples) / 24000:.2f} 秒")
```

改成 mili 后端时，只需把 `payload` 换成（不需要读 `preset_speakers`）：

```python
payload = {"text": TEXT, "speaker": "suqing", "speed": 1.0, "pitch": 0, "seed": 0, "stream": False}
```

### 4.3 返回的是裸 PCM，要转 WAV

`/v1/tts` 的响应体是 **little-endian f32、24 kHz、单声道** 的裸采样流，没有 WAV 头，所以 `out.pcm` 不能直接当音频文件打开。两种处理方式：

- 自己加 WAV 头（4.2 的脚本已经做了：把 f32 转成 16-bit PCM 写入 `wave`）；
- 用 ffmpeg 转换：

```bash
ffmpeg -f f32le -ar 24000 -ac 1 -i out.pcm out.wav
```

采样率固定 24 kHz。流式响应带 `X-Sample-Rate: 24000` 响应头，非流式响应没有该头（Console 代理两种都会加）。

### 4.4 流式合成

把 `"stream": true` 放进请求即可：

```bash
curl -N -s -X POST http://127.0.0.1:8092/v1/tts \
  -H "Content-Type: application/json" \
  -d '{"text":"第一句话。第二句话。","stream":true}' -o out.pcm
```

- 响应为 `Transfer-Encoding: chunked`，头里带 `X-Sample-Rate: 24000`；每个 chunk 都是连续的 f32le 采样字节，把所有 chunk 拼起来就是完整 PCM（mili 上 `stream=true` 与 `stream=false` 输出逐字节一致）。
- `curl` 要加 `-N` 关闭缓冲，才能边收边处理。
- Qwen 后端按解码窗口出块：首个窗口较小（GPU + GPU Code2Wav 时默认 4、8、16、32 帧，之后 72 帧一窗；可用 `STRATA_TTS_FIRST_WINDOW=N` 覆盖首个窗口），所以开头几帧的延迟明显低于整段合成。
- mili 后端每句一个 chunk。
- 流式请求一旦发出响应头，合成中途出错只能中断连接（服务端只记日志），客户端会收到截断的音频——需要可靠错误码时用 `stream=false`。

## 5. 请求参数详解

### 5.1 Qwen3-TTS

| 字段 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `text` | string | 必填 | 要合成的文本；空或全是无法编码的字符会报错 |
| `instruct` | string | 无 | 语气 / 风格指令，如「用温和、清晰的语气朗读」「新闻播报语气」 |
| `voice` | object | 必填 | 说话人数据，见下 |
| `voice.speaker_embedding` | float[] | 必填 | 说话人向量，至少 2048 个 float |
| `voice.ref_text` | string | `""` | 参考音频的文字内容，用于克隆模式 |
| `voice.audio_codes` | int[] | `[]` | 参考音频的编解码码本（长度是 16 的倍数，每帧 16 个码本）；非空时走参考音频克隆，否则只用说话人向量 |
| `seed` | int | 时钟纳秒 | 主采样随机种子；给定 `seed` 后同参数可复现 |
| `sub_seed` | int | 同 `seed` | predictor 的随机种子 |
| `temperature` | float | `0.9` | 主采样温度 |
| `top_k` | int | `50` | |
| `top_p` | float | `1.0` | |
| `min_p` | float | `0.0` | |
| `repeat_penalty` | float | `1.05` | |
| `frequency_penalty` | float | `0.0` | |
| `presence_penalty` | float | `0.0` | |
| `penalty_last_n` | int | `128` | 三个惩罚的统计窗口 |
| `stream` | bool | `false` | 分块流式返回 |

使用建议：

- `instruct` 写得越具体越好（语气、语速、场合）；不传就是默认朗读风格。
- 想复现同一段音频：固定 `seed` 与全部采样参数。
- predictor 的采样器固定为 temperature 0.5、top_k 50，不受上面字段影响。
- 请求提示（`instruct` + 文本 + 音色块）受 `--ctx` 限制；单次合成还有 512 帧的上限，长文请按句 / 段拆成多次请求，再拼接 PCM。

### 5.2 mili-tts

| 字段 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `text` | string | 必填 | 空文本报 `text is empty`；中英混排会按句子切分 |
| `speaker` | string | 默认音色（优先 `suqing`） | 音色 id 或显示名（如 `suqing`、`苏晴`、`mili/suqing`）；未知 id 回退默认音色，不报错 |
| `speed` | float | `1.0` | 语速倍率，乘在语言默认语速上（中文 0.98、英文 0.92、中英混读 0.95），结果限制在 0.25–4.0 |
| `pitch` | float | `0.0` | 音高偏移，单位半音，限制在 -12–12 |
| `seed` | int | `0` | 采样种子 |
| `stream` | bool | `false` | 每句一个 chunk |
| `instruct` 与 Qwen 采样字段 | — | — | 接受但忽略 |

## 6. Web Console 的语音接口

| 路由 | 作用 |
|---|---|
| `GET /api/audio/library` | 官方语音模型库（`library/audio.json`），含安装状态 |
| `POST /api/audio/install` | 安装语音模型：`{"id":"qwen3-tts-1.7b-q4km"}`，返回 202 进度 |
| `GET /api/audio/status` | `{asr:{...}, tts:{...}}`：地址、是否在跑、是否由 Console 管理、安装状态 |
| `POST /api/audio/start` | 启动语音服务：`{"kind":"tts","gpu":true}`，等 `/health` 就绪（最长 240 秒） |
| `POST /api/audio/stop` | 停止 Console 启动的语音服务：`{"kind":"tts"}` |
| `GET /api/audio/voices` | 读取已安装 TTS 模型 `preset_speakers/**.json` 的音色元数据（最多 1200 条） |
| `POST /api/audio/tts` | 演示代理：`{"text":"...","voice_id":"female_youth/0024","instruct":"...","temperature":0.7}` → 24 kHz f32le PCM（带 `X-Sample-Rate`、`X-Elapsed-Ms`） |

环境变量：

- `AI00_TTS_URL`：Console 代理访问的 TTS 服务地址，默认 `http://127.0.0.1:8092`；
- `AI00_TTS_MODEL_DIR`：覆盖 TTS 模型目录（复用已有本地目录，Console 不会删除）。

`/api/audio/tts` 是同步代理（整段合成完再返回，不转发 `stream`），适合演示与脚本调用；需要流式就直接请求 `AI00_TTS_URL` 的 `/v1/tts`。

## 7. 性能、日志与调优

- 每个 `tts` 进程一次只处理一个请求（串行）；需要并发时可以在不同端口再起一个进程。
- 每次合成服务端会打印一行耗时日志，例如
  `TTS timing: prompt=... tok (...ms), prefill/first-token=...ms, gen N frames ...ms (... ms/frame; talker ..., predictor ...), code2wav ...ms, total=...ms`
  以及 `TTS: N samples in X.XXs`。看 `ms/frame` 与 `code2wav` 的占比就能判断瓶颈在 GPU 文本侧还是声码器。
- Qwen 调优环境变量（在启动 `tts` 前设置）：
  - `STRATA_C2W_CPU=1`：强制 CPU Code2Wav（GPU 声码器有问题时用）；
  - `STRATA_TTS_FIRST_WINDOW=N`：把流式首个解码窗口固定为 N 帧（1–72），权衡首包延迟与解码开销；
  - `STRATA_TTS_CPU_PROMPT=1`：强制在 CPU 上拼提示（对比 GPU 提示路径）；
  - `STRATA_TTS_NO_CHAIN_GRAPH=1`、`STRATA_NO_GRAPH=1`：关闭 CUDA 侧图捕获 / 整条采样链，排查数值或兼容性问题时用。
- mili-tts 是 CPU 实现，实测约 30–45× 实时（4 秒音频约 0.1 秒合成），不需要也不使用 GPU。

## 8. 常见问题排查

| 现象 | 原因与处理 |
|---|---|
| `500 {"error":"voice.speaker_embedding must have 2048 values"}` | Qwen 后端没带说话人向量，或预置 JSON 里是 `spk_emb` 没改名成 `speaker_embedding`。见 4.2。 |
| `400 {"error":"bad JSON: ..."}` | 请求体不是合法 JSON 或字段类型不对（如 `seed` 传了字符串）。 |
| `500 {"error":"text is empty or contains only unsupported characters"}`（Qwen）/ `{"error":"text is empty"}`（mili） | 文本为空或只有空白 / 无法编码的字符。 |
| `TTS model file qwen3_tts_talker.gguf (quant q4_k_m) not found under ...` | 模型文件缺失或 `--quant` 与文件名不一致。检查三个主模型的量化后缀。 |
| `TTS mmproj (qwen3tts_gen) not found under ...` | 缺 `mtmd/mmproj-*.gguf`（code2wav 解码器），补齐 shared 资产。 |
| `TTS tokenizer.json not found under ...` | 缺 `tokenizer/tokenizer.json`。 |
| `TTS prompt too long: N tokens (ctx 8192)` | 文本（加指令）太长，缩短文本或调大 `--ctx`。 |
| `mili-tts models not found under ...` | `<model-dir>/mili/` 里没有 `*trunk*.gguf`，也没有独立音色 GGUF；检查文件名关键字。 |
| mili 请求了不存在的音色 | 不会报错，回退默认音色；用 `GET /v1/voices` 查可用 id。 |
| 合成到一半断了 / 音频不完整 | 流式模式下服务端出错只会断开连接；看服务端日志里的 `TTS stream failed`、`TTS semantic loop at step ...`、`TTS acoustic loop at step ...`（检测到重复帧会提前停止）。长文拆短再试。 |
| Console 提示 `TTS 服务未启动或不可用（...）`（503） | 先在演示页点「启动服务」，或手动运行 `ai00-engine tts`；地址不一致时检查 `AI00_TTS_URL`。 |
| Console 启动报 `tts 服务启动后立即退出` | 模型文件不完整、显存不足或端口被占用；手动运行同一条 `tts` 命令看 stderr 日志。 |
| 启动失败 `cannot listen on 127.0.0.1:8092` | 端口被占用，换 `--addr 127.0.0.1:8093`（Console 场景同时设 `AI00_TTS_URL`）。 |

## 9. 一页速查

```bash
# Qwen3-TTS（GPU）
ai00-engine tts --model-dir D:\models\audio\tts\Qwen3-TTS-1.7B --quant q4_k_m --gpu --addr 127.0.0.1:8092
# mili-tts（CPU，模型在 <model-dir>/mili/）
ai00-engine tts --model-dir D:\models\tts --addr 127.0.0.1:8092

curl -s http://127.0.0.1:8092/health
curl -s -X POST http://127.0.0.1:8092/v1/tts -H "Content-Type: application/json" \
  -d '{"text":"你好，欢迎使用 Ai00-X Engine。","speaker":"suqing"}' -o out.pcm
ffmpeg -f f32le -ar 24000 -ac 1 -i out.pcm out.wav
```

- 接口：`POST /v1/tts`（JSON → f32le 24 kHz 单声道 PCM，`stream=true` 分块）；`GET /health`；mili 另有 `GET /v1/voices`、`GET /` 试听页。
- 相关文档：[使用文档](USAGE.md) · [HTTP API](API.md) · [模型与模型库](MODELS.md)
