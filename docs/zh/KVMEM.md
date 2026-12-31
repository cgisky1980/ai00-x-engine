# KVMem（KV 工作区虚拟化）

KVMem 把长对话历史保存在主机内存（可溢出到磁盘 `STRATKM` 文件）的 KV 块仓库中，每一步按当前查询挑选一个紧凑的
执行视图（sink + recent + Mean-K 选中块），重新施加 RoPE 后写入槽的 KV 缓存，再重放当前查询并解码。这样逻辑
工作区可以超过模型槽的 `--ctx`，而 decode 速度只受视图大小影响。

## 前置条件

- 支持 CUDA 与 Vulkan 后端（HIP 不支持）；KV 缓存需为对称非 turbo 模式（`--kv f16|q8|q4|q2|q5`，不支持 `--k/--v` 拆分或 turbo）。
  CUDA 使用 pinned host 视图 staging，Vulkan 使用可分页 staging。
- q8/q4/q2/q5 缓存通过 prefill 阶段的 raw K/V 截获工作；精确前缀复用（`--kvmem-prefix-cache`）、普通路径增量记录与回复尾部提交目前仅 f16 缓存启用。
- 仅主引擎单槽（`--parallel 1`）、纯文本（不支持图像 / M-RoPE）。
- 模型不能有 MTP draft（`--mtp 0`）、attention sinks，或 minicpm5 特殊注意力路径。不满足时启动会打印
  `kvmem: disabled: ...` 并保持关闭，原有行为不变。
- Spark（`spark2_5`，逐头门控 + 合并 QKV + 无 QK-norm、混合滑窗/全注意力层）已支持：每个注意力层按自己的
  RoPE 参数在视图安装时重新施加（滑窗层 `head_dim`/base 10000，全注意力层 `n_rot`/模型 base）；滑窗层要求视图
  尾部保留至少 `n_swa` 个连续最近 token（`recent_tokens` 会自动抬到 `n_swa`，且视图预算需 ≥ `n_swa`）。
  Spark 历史长度必须不超过 `--ctx`（超过时滑窗历史 ingest 不会对平移后的 K 行重做 RoPE，会 fail-closed 报错并
  提示提高 `--ctx`；Spark 的 q8 KV 约 72 KB/token，22 GB 卡上 128K 可装下）。
- 混合模型（如 Qwen3.5 DeltaNet）：注意力层使用块视图，DeltaNet 等循环层保留完整历史末状态（近似）。
- ngram 投机解码（`--spec-type ngram-simple,ngram-mod,ngram-cache` 等）可与 KVMem 同用：溢出路径会用完整
  prompt 历史初始化 `NgramDrafter`，草稿校验走视图上的多 token dense 前向，拒绝时按 Delta 快照/位置回滚；
  开启投机时每层 Delta 快照会多占约 1 GB 显存（Qwen4 30 层、SNAPSHOT=16），显存紧张时会有专家被挤到 CPU。
- Qwen4（`qwen4exp`，带 QSA indexer、PLE 与 hyper-connections）已支持（仍需 `--mtp 0`）：历史预填充阶段
  注意力层仍走原生 QSA 稀疏注意力；安装紧凑视图后，查询重放与 decode 阶段注意力层对视图做 **dense 注意力**
  （视图块已按紧凑位置重排并重新施加 RoPE，原位置的 QSA pooled key 不再对应，因此不再做 QSA 二次选块）。
  这是对 Qwen4 原生稀疏注意力的视图内近似，长历史任务上建议先做任务级对比验证。

## 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--kvmem` | 关 | 开启 KVMem；仅在 prompt 超过视图预算或 `--ctx` 时懒启用 |
| `--kvmem-always` | 关 | 未超预算也强制走 KVMem（调试/评测） |
| `--kvmem-block N` | 32 | 块大小（token，必须是 4 的倍数） |
| `--kvmem-budget N` | 32768 | 每步视图历史 token 预算（受 `ctx - query - gen` 约束） |
| `--kvmem-gen-budget N` | 4096 | 在 `--ctx` 中为回复预留的 token 数 |
| `--kvmem-sink N` | 128 | 始终保留的历史开头 token 数（至少覆盖 system 前缀） |
| `--kvmem-recent N` | 2048 | 始终保留的历史末尾 token 数 |
| `--kvmem-layers SPEC` | `spread3` | Mean-K 打分层：`spreadN`、`all` 或注意力层下标列表 |
| `--kvmem-cpu-mb MB` | 4096 | 主机内存块仓库预算 |
| `--kvmem-workspace N` | 1048576 | 逻辑 workspace 最大 token 数 |
| `--kvmem-prefix-cache` | 关 | 溢出请求延续上一个精确保存状态时复用其 KV 行与循环状态 |
| `--kvmem-nvme-mb MB` | 0 | 磁盘二级块仓库预算（0 = 关闭） |
| `--kvmem-nvme-dir PATH` | 无 | `STRATKM` 溢出文件目录（`kvmem.stratkm`） |

启动时会自动裁剪：若 `budget + gen_budget > ctx`，先压缩 budget 到 `ctx - gen_budget`，仍不够则 gen 取
`ctx/4`、budget 取剩余，并同步裁剪 sink/recent。

## 请求与可观测性

- prompt 未超过 `budget` 且不超过 `ctx` 时走原路径，不触发检索；正常路径的历史前缀会增量写入 workspace，回复
  token 在请求结束时提交，下一轮可直接续写。
- 超过预算/`ctx` 时：匹配 workspace → 捕获历史 raw K/V 入库 → Mean-K 规划视图 → 写入 pinned staging 并安装 →
  恢复历史末状态 → 重放 query → 解码。任何失败都会回退到原路径；超过 `--kvmem-workspace` 返回 400
  `prompt is too long`。
- 可选请求头 `X-Ai00-Workspace: <name>` 为会话指定稳定 workspace（与 API key 身份组合）。
- 响应 `timings.kvmem`：`workspace_tokens`、`blocks_total`、`blocks_selected`、`sink_tokens`、`recent_tokens`、
  `selected_tokens`、`view_tokens`、`query_tokens`、`prompt_tokens`、`reused_workspace_tokens`、
  `reused_prefix_tokens`、`ingest_ms`、`retrieve_ms`、`assemble_ms`、`install_ms`、`replay_ms`、`fallback`。
- `GET /api/stats` 的 `kvmem` 对象包含 workspace/块/存储/溢出统计、请求数与回退数。
- `STRATA_KVMEM_TRACE=1` 在日志中打印每次检索的视图构成与各阶段耗时（含 `pinned staging true/false`）。
- `STRATA_KVMEM_INCREMENTAL=1` 开启**增量块复用**（默认关）：请求历史与已有 workspace 分叉时，不再从分叉块开始的
  整段后缀截断重灌，而是按 token 内容指纹保留未变化的整块、只退役（从内存与溢出文件移除）内容变化的块并把新块追加
  进去，新块使用单调递增的块号；未变化的块继续参与 Mean-K 检索。被保留块的 KV 产生于旧因果上下文（近似，与 HKV
  `update_diff` 同类取舍），开启前应先在目标任务上验证质量；混合模型的循环层仍按「完整历史末状态」近似，不受此开关
  影响。关闭时保持原有截断路径。

## 当前限制

- 查询向量优先使用历史尾部 64 token 的真实 raw Q（QK-norm 后、RoPE 前，按 GQA 分组平均到 KV 头）；
  当前缀复用覆盖了尾部部分 token 或 `n_head % n_head_kv != 0` 时回退到 raw K 代理。
- `--parallel > 1` 多槽、图像/M-RoPE 尚未支持。
- 视图生效期间 Qwen4 的 QSA 稀疏选块会被跳过（dense 注意力覆盖整个视图，耗时随视图 token 数线性增长，通常
  仍远小于 MoE decode 开销）；QSA pooled key 的块级重建留作后续优化。
- `STRATKM` 溢出文件是运行时二级缓存（进程内有效，重启清空），跨进程 workspace 持久化/暖启动尚未实现。
- 视图安装目前每次重建（未做差分更新与分层双缓冲流水）。
- Mean-K 索引按 f16 存储（每元素 2 B）。HKV 式 Super-Box 上界剪枝暂未采用：本引擎的 Mean-K 分数是跨候选块的
  softmax 归一化均值，分母依赖全部候选块，不像 HKV 的 QSAIndexer `relu(q·k)` 分数那样可以逐块独立上界剪枝；若要
  上界剪枝需要更换打分公式并重新做 Phase 0 质量验证。
- `STRATKM` v2 布局：文件头占满 4 KiB（槽偏移 4 KiB 对齐）、槽大小为 4 KiB 的倍数、每记录带 8 字节 FNV-1a 校验和
  （`[len u32][payload][checksum u64]`），连续槽合并为单次读（≤64 槽或 8 MiB）；读回不释放槽，块再次被逐出时不重复
  写盘。校验失败按错误处理（请求回退原路径），不会使用损坏数据。
