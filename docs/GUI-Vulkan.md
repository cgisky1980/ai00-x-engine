# Local GUI detection and OCR on CUDA and Vulkan

The engine runs UITag, ScreenParser and Chinese PP-OCRv5 Mobile in-process. Use a GPU driver and the normal engine backend prerequisites. CUDA uses NVRTC on first launch. Vulkan uses the embedded SPIR-V. There is no separate GUI DLL or Python runtime. The CLI loads each requested network once per invocation and reuses recognition weights for all crops.

```powershell
target/release/ai00-engine.exe gui-parse --model E:/models/gui-eval/ai00-gui-v3-f16.gguf --image docs/media/console-overview.png --task all --backend auto --device 0
```

Use auto for CUDA first with a Vulkan fallback at device initialization. Use cuda or vulkan to require a specific backend. Select all, uitag, screen or ocr. Output JSON reports the actual backend, pixel boxes, labels/text and scores. Timings include preprocessing and postprocessing but exclude device initialization and weight loading. Horizontal text is assumed. Icons may be misread as text.

## Resident inference

Replace --image with --stream to keep the selected networks in GPU memory. Write one JSON object per line to stdin. Each request returns one result or error line. Close stdin to unload. Restart the worker after a model update. CUDA records one graph per network and batch size. STRATA_NO_GRAPH=1 disables capture for comparison.

```json
{"image":"docs/media/console-overview.png"}
{"image":"docs/media/console-models.png","incremental":true}
```

Incremental requests compare decoded pixels with the last successful frame. An identical frame reuses results. A small change uses a padded region with full-screen output coordinates. A resolution change or large region triggers full inference. Region inference can differ from full-frame recognition due to resizing and context. Omit incremental for a full refresh.

## GPU execution

OCR submits up to eight crops per recognition graph, with one contiguous upload and one compact readback per group. The recognition workspace grows from about 9 MiB to 74 MiB at eight crops. Allocation failures halve the group size down to one. The final partial group only dispatches actual crops.

CUDA uses Tensor Core instructions on supported GPUs for aligned FP16 YOLO 1×1 and 3×3 convolutions. Set AI00_GUI_NO_TC=1 to compare with the generic path. Rounding may change confidence scores slightly. Other shapes and FP32 models keep the generic path. No model repacking is needed.

## Offline conversion

gui-pack converts the original FP32 buffers to engine-v3-f16 GGUF. Weight tensors remain FP16 in GPU memory. CUDA and Vulkan expand values on read and accumulate in FP32. Activations remain FP32. The engine still accepts engine-v2 FP32 GGUF and unpacked FP32 directories. Repack existing conversion directories without repeating the ONNX export. The OCR kernel returns only the best character and probability at each of 40 steps (320 bytes per crop). The old ncnn-v1 GGUF cannot be used. Regenerate from trusted original checkpoints. The converter uses PyTorch and ONNX tools only offline. Review weight licenses before distribution.

Place uitag.pt, screen.pt, ch_PP-OCRv5_det_mobile.onnx and ch_PP-OCRv5_rec_mobile.onnx in the source directory. The two detectors take 640×640 RGB, OCR takes 640×640 BGR for detection and 48×320 BGR for recognition.

```powershell
uv run src/gui_convert.py E:/models/gui-eval E:/models/gui-eval/native-v2
target/release/ai00-engine.exe gui-pack --model-dir E:/models/gui-eval/native-v2 --output E:/models/gui-eval/ai00-gui-v3-f16.gguf
```

The converter lowers the four static graphs and reuses activation storage according to tensor lifetimes. Only the plans embedded from src/gui_plans are executed. Different topologies require review and a new engine build. Never replace the embedded plans with untrusted data. Keep the shared CUDA/GLSL source and checked-in SPIR-V in sync.

```powershell
glslc --target-env=vulkan1.2 -O src/vulkan/shaders/gui_ops.comp -o src/vulkan/spv/gui_ops.spv
cargo build --release --bin ai00-engine
cargo test --release --bin ai00-engine -- gui::tests
```

EmbeddingGemma 2 uses the existing embed command with --backend vulkan and --mmproj for images. Pass base64 image bytes in multimodal_data and one <__media__> marker per image in prompt_string. ASR uses asr --backend vulkan and reports device_embeds and gpu_mel at startup.
