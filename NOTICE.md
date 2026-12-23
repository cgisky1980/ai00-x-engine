# NOTICE — Ai00-X Engine

Ai00-X Engine（`ai00-engine` / crate `ai00_engine`）由 Ai00-X 项目维护，按 **Apache-2.0 OR MIT**
双许可发布，详见 [LICENSE-APACHE](LICENSE-APACHE) 与 [LICENSE-MIT](LICENSE-MIT)。

## 第三方组件与资产

- **Geist / Geist Mono 字体**（`src/web/fonts/`，Web Console 自托管字体）：SIL Open Font License 1.1，
  许可全文见 [src/web/fonts/Geist-OFL.txt](src/web/fonts/Geist-OFL.txt)。
- **Rust crates 依赖**：各自遵循其自身许可（见 `Cargo.lock` 中对应包）；再分发时请遵守各依赖许可条款。
- **HIP 兼容层**（`src/hip/compat.h`、`src/cpu_worker.rs` 部分思路）：参考/改编自 Niko1221 的 Strata 项目
  `include/strata/hip_compat/intrinsics.hpp` 与 `window_wait.hpp`（MIT License, (c) 2025 Niko1221）。
- **注意力 gather WMMA 内核设计**（`src/cuda/kernels.cu`）：参考 warpfront/hipfire 的
  `indexed_attention_gathered_wmma_f16_gfx1201` 设计（Apache-2.0）。

## 致谢

早期引擎探索参考了 [RustingStrata](https://github.com/RustingStudio/RustingStrata)（作者 Vasyl Trefilov）
的部分实现思路与做法，在此致谢。Ai00-X Engine 为独立项目并持续自研演进。
