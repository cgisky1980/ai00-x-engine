# Local screenshot recognition on Vulkan

The engine opens a versioned GUI GGUF and runs the networks in-process through its native NCNN Vulkan library. The runtime requires no Python, uv, network connection or model extraction. Keep ai00_gui.dll (Linux libai00_gui.so) next to the executable. The release workflow builds both. To build locally with CMake and a C++17 compiler, run these commands from the engine root.

```powershell
cargo build --release --bin ai00-engine
cmake -S native/gui -B target/gui-native -DCMAKE_BUILD_TYPE=Release
cmake --build target/gui-native --config Release --target ai00_gui --parallel 4
cmake --install target/gui-native --config Release --prefix target/release
```

CMake fetches NCNN at a pinned commit with its glslang submodule. Set -DNCNN_SOURCE to an existing checkout to build offline. Only the initial .pt and ONNX conversion needs uv. Skip conversion and packing when a trusted GUI GGUF is already available.

Use trusted local model files only. Conversion loads PyTorch checkpoints. Review the licenses of the chosen weights before redistribution. The converter targets the tested YOLO11 UITag and ScreenParser checkpoints at 640 pixels, and Chinese PP-OCRv5 Mobile at 640×640 detection and 48×320 recognition. It expects uitag.pt, screen.pt, ch_PP-OCRv5_det_mobile.onnx and ch_PP-OCRv5_rec_mobile.onnx in the source directory. Use a separate output directory.

```powershell
uv run src/gui_convert.py E:/models/gui-eval E:/models/gui-eval/ncnn
target/release/ai00-engine.exe gui-pack --model-dir E:/models/gui-eval/ncnn --output E:/models/gui-eval/ai00-gui-v1.gguf
target/release/ai00-engine.exe gui-parse --model E:/models/gui-eval/ai00-gui-v1.gguf --image docs/media/console-overview.png --task all --device 0
```

The ai00_gui architecture stores NCNN graphs, weights and UTF-8 labels as I8 byte tensors in GGUF v3. The ai00_gui.format key selects ncnn-v1. Only use trusted packages. The previous --model-dir syntax also works with converted files. Use all, uitag, screen or ocr. JSON boxes are [left, top, right, bottom] in original image pixels. The runtime requires a Vulkan device and rejects unsupported network layers. Rust handles bilinear resize, box filtering, connected components, horizontal text crops and CTC decoding on CPU. Timings exclude startup and model loading. Tiny, rotated or long text may be inaccurate. The command runs once per invocation.

EmbeddingGemma 2 uses the existing embed command with --backend vulkan and --mmproj for images. Pass base64 image bytes in multimodal_data and one <__media__> marker per image in prompt_string. ASR uses asr --backend vulkan and reports device_embeds and gpu_mel at startup.
