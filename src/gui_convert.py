# /// script
# requires-python = "==3.12.*"
# dependencies = ["torch==2.16.0", "torchvision", "ultralytics==8.4.30", "onnx==1.24.0", "onnxruntime", "onnxsim==0.9.0"]
# ///
"""Offline conversion of trusted local UITag, ScreenParser and PP-OCRv5 Mobile weights."""
import argparse
import json
import os
from pathlib import Path
import tempfile
from gui_graph import compile_graph


def convert(src, dst):
    import torch
    from ultralytics import YOLO
    import onnx
    import onnxsim
    torch.set_num_threads(4)
    dst.mkdir(parents=True, exist_ok=True)
    for name in ["uitag", "screen", "det", "rec"]:
        if name in ("uitag", "screen"):
            model = YOLO(str(src / (name + ".pt"))).model.float().eval().fuse()
            head = model.model[-1]
            head.export, head.format, head.dynamic = True, "torchscript", False
            path = name + ".onnx"
            with torch.no_grad():
                x = torch.zeros(1, 3, 640, 640)
                if model(x).shape[-1] != 8400:
                    raise ValueError("expected YOLO11 640px output")
                torch.onnx.export(model, x, path, opset_version=17, dynamo=False)
            (dst / (name + ".json")).write_text(json.dumps(model.names), encoding="utf8")
        else:
            path = f"ch_PP-OCRv5_{name}_mobile.onnx"
            path = src / path
            if name == "rec":
                save_dict(path, dst)
        shape = [1,3,48,320] if name == "rec" else [1,3,640,640]
        graph = onnx.load(path)
        graph, ok = onnxsim.simplify(graph, overwrite_input_shapes={graph.graph.input[0].name: shape})
        if not ok:
            raise ValueError("failed to simplify " + name)
        temp = Path(name + ".simplified.onnx")
        onnx.save(graph, temp)
        compile_graph(temp, dst / name)
        if (dst / (name + ".graph")).read_bytes() != (Path(__file__).resolve().parent / "gui_plans" / (name + ".graph")).read_bytes():
            raise ValueError("unsupported model topology: " + name)


def save_dict(path, dst):
    import onnx
    chars = next(p.value for p in onnx.load(path).metadata_props if p.key == "character").split("\n")
    if len(chars) == 18383:
        chars.append(" ")
    if len(chars) != 18384:
        raise ValueError(f"unexpected OCR alphabet length {len(chars)}")
    (dst / "rec.json").write_text(json.dumps([""] + chars), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    src, dst = args.source.resolve(), args.output.resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        old = Path.cwd()
        try:
            os.chdir(tmp)
            convert(src, dst)
        finally:
            os.chdir(old)
