# KVMem (KV workspace virtualization)

KVMem keeps long conversation history in a host-memory block store (optionally spilling to a disk `STRATKM` file),
selects a compact execution view per step (sink + recent + Mean-K blocks), re-applies RoPE into the slot's KV cache,
replays the current query and decodes. The logical workspace can exceed the slot's `--ctx`, while decode speed depends
only on the view size.

## Requirements

- CUDA and Vulkan backends (HIP is not supported); symmetric non-turbo KV cache (`--kv f16|q8|q4|q2|q5`; no `--k/--v`
  split or turbo). CUDA uses pinned host view staging; Vulkan uses pageable staging.
- q8/q4/q2/q5 caches work through raw K/V capture in the prefill path; exact prefix reuse (`--kvmem-prefix-cache`),
  normal-path incremental recording and reply-tail commit are enabled for f16 caches only.
- Main engine, single slot (`--parallel 1`), text only (no images / M-RoPE).
- No MTP draft head (`--mtp 0`), QSA indexer, PLE, attention sinks, sliding-window attention layers, or the
  spark / minicpm5 attention paths. Unsupported models log `kvmem: disabled: ...` and keep the normal behavior.
- Hybrid models (e.g. Qwen3.5 DeltaNet): attention layers use the block view; recurrent layers keep the full-history
  end state (approximation).

## Flags

| Flag | Default | Meaning |
|---|---|---|
| `--kvmem` | off | Enable KVMem; lazily used only when the prompt exceeds the view budget or `--ctx` |
| `--kvmem-always` | off | Force KVMem even when the prompt fits the view budget (debug/eval) |
| `--kvmem-block N` | 32 | Block size in tokens (multiple of 4) |
| `--kvmem-budget N` | 32768 | History tokens selected into the view per step (bounded by `ctx - query - gen`) |
| `--kvmem-gen-budget N` | 4096 | Tokens reserved in `--ctx` for the reply |
| `--kvmem-sink N` | 128 | History prefix tokens always kept (at least the system prefix) |
| `--kvmem-recent N` | 2048 | History suffix tokens always kept |
| `--kvmem-layers SPEC` | `spread3` | Layers scored by Mean-K: `spreadN`, `all`, or a comma list of attention-layer indices |
| `--kvmem-cpu-mb MB` | 4096 | Host block store budget |
| `--kvmem-workspace N` | 1048576 | Maximum logical workspace tokens |
| `--kvmem-prefix-cache` | off | Reuse the exact saved prefix state/KV rows when an overflow prompt continues it |
| `--kvmem-nvme-mb MB` | 0 | Disk second-level block store budget (0 = off) |
| `--kvmem-nvme-dir PATH` | none | Directory of the `STRATKM` spill file (`kvmem.stratkm`) |

At startup, if `budget + gen_budget > ctx`, the budget is clamped to `ctx - gen_budget` (or gen becomes `ctx/4` and
budget takes the rest), and sink/recent are clamped to the budget.

## Requests and observability

- A prompt within both `budget` and `ctx` takes the normal path; its history prefix is recorded incrementally into the
  workspace and reply tokens are committed at request end, so the next turn continues from the whole conversation.
- An over-budget/over-`ctx` prompt matches the workspace, ingests history raw K/V, plans the Mean-K view, stages it in
  pinned host memory and installs it, restores the end-of-history state, replays the query and decodes. Any failure
  falls back to the normal path; prompts over `--kvmem-workspace` return 400 `prompt is too long`.
- Optional header `X-Ai00-Workspace: <name>` names a stable workspace for a conversation (combined with the API key
  identity).
- Response `timings.kvmem`: `workspace_tokens`, `blocks_total`, `blocks_selected`, `sink_tokens`, `recent_tokens`,
  `selected_tokens`, `view_tokens`, `query_tokens`, `prompt_tokens`, `reused_workspace_tokens`,
  `reused_prefix_tokens`, `ingest_ms`, `retrieve_ms`, `assemble_ms`, `install_ms`, `replay_ms`, `fallback`.
- `GET /api/stats` exposes a `kvmem` object with workspace/block/store/spill counters, request and fallback counts.
- `STRATA_KVMEM_TRACE=1` logs each retrieval's view composition and stage timings (including `pinned staging`).

## Current limitations

- Query vectors prefer the real raw Q of the last 64 history tokens (after QK-norm, before RoPE, averaged over each
  GQA head group); they fall back to the raw K proxy when a reused saved prefix covers part of the tail or
  `n_head % n_head_kv != 0`.
- `--parallel > 1`, QSA/PLE, and image/M-RoPE are not supported yet.
- The `STRATKM` spill file is a runtime second-level cache (per process, truncated on start); cross-process workspace
  persistence / warm start is not implemented yet.
- Views are rebuilt each step (no differential update or layered double-buffer pipeline yet).
