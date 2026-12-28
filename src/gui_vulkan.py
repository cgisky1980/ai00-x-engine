# /// script
# requires-python = "==3.12.*"
# dependencies = ["ncnn==1.0.20261020", "numpy", "opencv-python-headless"]
# ///
"""Local NCNN Vulkan worker for YOLO11 and PP-OCRv5 Mobile."""
import argparse
import json
from pathlib import Path
import time

import cv2
import ncnn
import numpy as np


class Model:
    def __init__(self, root, name, device):
        self.net = net = ncnn.Net()
        net.opt.use_vulkan_compute = True
        net.set_vulkan_device(device)
        if net.load_param(str(root / (name + ".param"))) or net.load_model(str(root / (name + ".bin"))):
            raise RuntimeError(f"cannot load {name}")
        unsupported = {layer.type for layer in net.layers() if not layer.support_vulkan}
        if not net.opt.use_vulkan_compute or unsupported:
            raise RuntimeError(f"{name}: Vulkan unavailable for {unsupported}")
        if name != "det":
            self.labels = json.loads((root / (name + ".json")).read_text(encoding="utf8"))

    def __call__(self, image):
        x = np.ascontiguousarray(image.transpose(2, 0, 1), dtype=np.float32)
        ex = self.net.create_extractor()
        if ex.input("in0", ncnn.Mat(x).clone()):
            raise RuntimeError("NCNN input failed")
        code, out = ex.extract("out0")
        y = np.array(out, copy=True)
        if code or not y.size or not np.isfinite(y).all():
            raise RuntimeError("invalid NCNN output")
        return y


def detect(model, image, threshold):
    h, w = image.shape[:2]
    scale = 640 / max(w, h)
    nw, nh = max(1, round(w*scale)), max(1, round(h*scale))
    left, top = (640-nw)//2, (640-nh)//2
    canvas = np.full((640, 640, 3), 114, np.uint8)
    canvas[top:top+nh, left:left+nw] = cv2.resize(image, (nw, nh))
    pred = model(canvas[:, :, ::-1].astype(np.float32)/255).T
    if pred.shape != (8400, 4+len(model.labels)):
        raise ValueError(f"unexpected YOLO output {pred.shape}")
    labels = pred[:, 4:].argmax(1)
    scores = pred[:, 4:].max(1)
    ids = np.flatnonzero(scores >= threshold)
    boxes = pred[ids, :4].copy()
    boxes[:, :2] -= boxes[:, 2:]/2
    keep = cv2.dnn.NMSBoxesBatched(boxes.tolist(), scores[ids].tolist(), labels[ids].tolist(), threshold, 0.5)
    result = []
    for k in np.asarray(keep).flatten()[:500]:
        i = ids[k]
        x, y, bw, bh = boxes[k]
        box = np.rint((np.array([x,y,x+bw,y+bh]) - [left,top,left,top])/scale).clip(0,[w,h,w,h]).astype(int)
        if box[2] > box[0] and box[3] > box[1]:
            result.append(dict(box=box.tolist(), label=model.labels[str(labels[i])], score=float(scores[i])))
    return result


def recognize(model, patch):
    h, w = patch.shape[:2]
    width = max(1, min(320, round(w*48/h)))
    x = np.zeros((48, 320, 3), np.float32)
    x[:, :width] = cv2.resize(patch, (width, 48)).astype(np.float32)/127.5-1
    probs = model(x)
    if probs.shape != (40, len(model.labels)):
        raise ValueError(f"unexpected OCR output {probs.shape}")
    ids = probs.argmax(1)
    keep = (ids != 0) & (ids != np.r_[-1, ids[:-1]])
    if not keep.any():
        return "", 0.
    return "".join(model.labels[i] for i in ids[keep]), float(probs.max(1)[keep].mean())


def ocr(det, rec, image):
    h, w = image.shape[:2]
    x = cv2.resize(image, (640, 640)).astype(np.float32)/255
    prob = det((x-[.485,.456,.406])/[.229,.224,.225])[0]
    contours, _ = cv2.findContours((prob > .3).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    result = []
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:500]:
        x, y, bw, bh = cv2.boundingRect(c)
        if min(bw, bh) < 2 or prob[y:y+bh, x:x+bw].mean() < .45:
            continue
        pad = min(bw, bh)*.7
        box = np.rint(np.array([x-pad,y-pad,x+bw+pad,y+bh+pad])*[w,h,w,h]/640).clip(0,[w,h,w,h]).astype(int)
        x0,y0,x1,y1 = box
        if x1 <= x0 or y1 <= y0:
            continue
        text, score = recognize(rec, image[y0:y1,x0:x1])
        if text.strip() and score >= .5:
            result.append(dict(box=box.tolist(), text=text, score=score))
    return sorted(result, key=lambda item: (item["box"][1],item["box"][0]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--task", choices=["all","uitag","screen","ocr"], default="all")
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.device < ncnn.get_gpu_count():
        raise RuntimeError("Vulkan device unavailable")
    image = cv2.imdecode(np.fromfile(args.image, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("invalid screenshot")
    h,w = image.shape[:2]
    result = dict(backend="vulkan", device=args.device, width=w, height=h, milliseconds={})
    models = {}
    try:
        for task in ["uitag","screen","ocr"]:
            if args.task not in ("all",task):
                continue
            for key in (["det","rec"] if task == "ocr" else [task]):
                models[key] = Model(args.model_dir,key,args.device)
            start = time.perf_counter()
            if task == "ocr":
                result[task] = ocr(models["det"],models["rec"],image)
            else:
                result[task] = detect(models[task],image,.1)
            result["milliseconds"][task] = round((time.perf_counter()-start)*1000,2)
        print(json.dumps(result,allow_nan=False))
    finally:
        for model in models.values():
            model.net.clear()
        models.clear()


if __name__ == "__main__":
    try:
        main()
    finally:
        ncnn.destroy_gpu_instance()
