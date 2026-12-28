# Local screenshot recognition on Vulkan

Build the release engine and install uv. The optional gui-parse command runs an embedded Python 3.12 worker with NCNN. Prepare dependencies and models locally before running offline. No network service receives screenshots. First use may require network access for uv packages.

Use trusted local model files only. Conversion loads PyTorch checkpoints. Review the licenses of the chosen weights before redistribution. The converter targets the tested YOLO11 UITag and ScreenParser checkpoints at 640 pixels, and Chinese PP-OCRv5 Mobile at 640×640 detection and 48×320 recognition. It expects uitag.pt, screen.pt, ch_PP-OCRv5_det_mobile.onnx and ch_PP-OCRv5_rec_mobile.onnx in the source directory. Use a separate output directory.

```powershell
uv run src/gui_convert.py E:/models/gui-eval E:/models/gui-eval/ncnn
target/release/ai00-engine.exe gui-parse --model-dir E:/models/gui-eval/ncnn --image docs/media/console-overview.png --task all --device 0
```

Use all, uitag, screen or ocr. JSON boxes are [left, top, right, bottom] in original image pixels. The worker requires a Vulkan device and rejects unsupported network layers. Preprocessing, box filtering, horizontal text crops and CTC decoding use the CPU. Timings in the result exclude startup and model loading. Tiny, rotated or long text may be inaccurate. The command runs once per invocation.

EmbeddingGemma 2 uses the existing embed command with --backend vulkan and --mmproj for images. Pass base64 image bytes in multimodal_data and one <__media__> marker per image in prompt_string. ASR uses asr --backend vulkan and reports device_embeds and gpu_mel at startup.
