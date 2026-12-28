# /// script
# requires-python = "==3.12.*"
# dependencies = ["torch", "torchvision", "ultralytics==8.4.30", "onnx", "onnxruntime", "pnnx"]
# ///
"""Offline conversion of trusted local UITag, ScreenParser and PP-OCRv5 Mobile weights."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import shutil


def vulkan_layers(text):
    # Both YOLO11 checkpoints use four 400-token attention heads.
    # NCNN MatMul lacks Vulkan. Split the head axis into independent 2-D Gemms.
    lines = text.splitlines()
    out = []
    extra = 0
    for line in lines[2:]:
        a = line.split()
        if a[0] == "Squeeze":
            if a[6:] != ["-23303=1,1"]:
                raise ValueError(line)
            out.append("Reshape " + " ".join(a[1:6]) + " 0=40 1=120")
        elif a[0] == "MatMul":
            tag = a[1]
            trans = "0=1" in a
            h, k = (64, 400) if trans else (400, 32)
            for side, src, width, height in [("a", a[4], k, h), ("b", a[5], 400, k)]:
                name = tag + side
                blobs = " ".join(f"{name}{j}" for j in range(4))
                out.append(f"Slice {name} 1 4 {src} {blobs} -23300=4,1,1,1,1 1=0")
                for j in range(4):
                    out.append(f"Reshape {name}{j} 1 1 {name}{j} {name}{j}r 0={width} 1={height}")
            for j in range(4):
                out.append(f"Gemm {tag}{j} 2 1 {tag}a{j}r {tag}b{j}r {tag}g{j} 3={int(trans)} 6=1 10=-1")
                out.append(f"Reshape {tag}r{j} 1 1 {tag}g{j} {tag}r{j} 0=400 1={h} 2=1")
            out.append(f"Concat {tag} 4 1 " + " ".join(f"{tag}r{j}" for j in range(4)) + f" {a[6]} 0=0")
            extra += 24
        else:
            out.append(line)
    return "\n".join([lines[0], f"{len(out)} {int(lines[1].split()[1])+extra}", *out]) + "\n"


def convert(src, dst):
    import torch
    from ultralytics import YOLO
    from torch.jit._trace import trace
    torch.set_num_threads(4)
    dst.mkdir(parents=True, exist_ok=True)
    for name in ["uitag", "screen", "det", "rec"]:
        if name in ("uitag", "screen"):
            model = YOLO(str(src / (name + ".pt"))).model.float().eval().fuse()
            head = model.model[-1]
            head.export, head.format, head.dynamic = True, "torchscript", False
            path = name + ".pt"
            with torch.no_grad():
                x = torch.zeros(1, 3, 640, 640)
                if model(x).shape[-1] != 8400:
                    raise ValueError("expected YOLO11 640px output")
                trace(model, x, check_trace=False).save(path)
            (dst / (name + ".json")).write_text(json.dumps(model.names), encoding="utf8")
        else:
            path = f"ch_PP-OCRv5_{name}_mobile.onnx"
            shutil.copyfile(src / path, path)
            if name == "rec":
                save_dict(path, dst)
        shape = "1,3,48,320" if name == "rec" else "1,3,640,640"
        subprocess.run(["pnnx", path, f"inputshape=[{shape}]", f"ncnnparam={name}.param",
                        f"ncnnbin={name}.bin", f"pnnxparam={name}.pnnx.param", f"pnnxbin={name}.pnnx.bin",
                        f"pnnxpy={name}.py", f"ncnnpy={name}.ncnn.py", f"pnnxonnx={name}.pnnx.onnx"], check=True)
        (dst / (name + ".param")).write_text(vulkan_layers(Path(name + ".param").read_text()))
        Path(name + ".bin").replace(dst / (name + ".bin"))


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
