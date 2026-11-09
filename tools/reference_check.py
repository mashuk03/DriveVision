"""Reference pre/post-processing for the two bundled models.

Mirrors the Kotlin implementation in app/src/main/java/com/drivevision/ so the Android
output can be compared against a known-good desktop result.

  yolo26n.tflite   in [1,3,640,640] RGB/255 NCHW   out [1,84,8400] (cx,cy,w,h + 80 COCO scores)
  twinlite.tflite  in [1,3,360,640] RGB/255 NCHW   out 2x [1,2,360,640] logits (drivable, lane)
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from ai_edge_litert.interpreter import Interpreter

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT.parent / "app" / "src" / "main" / "assets"
WORK = ROOT / "work"

# COCO ids we keep -> label
KEEP = {0: "person", 1: "bicycle", 2: "car", 5: "bus", 7: "truck"}


def nchw(img: Image.Image, w: int, h: int) -> np.ndarray:
    a = np.asarray(img.convert("RGB").resize((w, h), Image.BILINEAR), np.float32) / 255.0
    return a.transpose(2, 0, 1)[None].copy()


def run(model: str, x: np.ndarray):
    it = Interpreter(model_path=str(ASSETS / model))
    it.allocate_tensors()
    it.set_tensor(it.get_input_details()[0]["index"], x)
    it.invoke()
    outs = sorted(it.get_output_details(), key=lambda o: o["name"])
    return [it.get_tensor(o["index"]) for o in outs]


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def detect(path: Path, conf=0.35, iou_t=0.5):
    img = Image.open(path).convert("RGB")
    (out,) = run("yolo26n.tflite", nchw(img, 640, 640))
    p = out[0]  # [84, 8400]
    print(f"  box row range: {p[:4].min():.3f}..{p[:4].max():.3f}  score range: {p[4:].min():.3f}..{p[4:].max():.3f}")
    cand = []
    for i in range(p.shape[1]):
        scores = p[4:, i]
        c = int(scores.argmax())
        if c in KEEP and scores[c] >= conf:
            cx, cy, w, h = p[:4, i]
            cand.append((float(scores[c]), c, (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)))
    cand.sort(key=lambda t: -t[0])
    keep = []
    for d in cand:
        if all(k[1] != d[1] or iou(k[2], d[2]) < iou_t for k in keep):
            keep.append(d)
    sx, sy = img.width, img.height  # boxes are normalised 0..1
    draw = ImageDraw.Draw(img)
    for s, c, (x1, y1, x2, y2) in keep:
        box = (x1 * sx, y1 * sy, x2 * sx, y2 * sy)
        draw.rectangle(box, outline=(255, 200, 0), width=3)
        draw.text((box[0] + 3, box[1] + 3), f"{KEEP[c]} {s:.2f}", fill=(255, 200, 0))
        print(f"  {KEEP[c]:8s} {s:.2f}  {tuple(round(v) for v in box)}")
    img.save(WORK / f"{path.stem}_det.png")


def segment(path: Path):
    img = Image.open(path).convert("RGB")
    da, ll = run("twinlite.tflite", nchw(img, 640, 360))
    da_m = da[0, 1] > da[0, 0]
    ll_m = ll[0, 1] > ll[0, 0]
    print(f"  drivable px: {da_m.mean() * 100:.1f}%   lane px: {ll_m.mean() * 100:.2f}%")
    base = np.asarray(img.resize((640, 360)), np.float32)
    base[da_m] = base[da_m] * 0.5 + np.array([0, 255, 0]) * 0.5
    base[ll_m] = [255, 0, 0]
    Image.fromarray(base.astype(np.uint8)).save(WORK / f"{path.stem}_seg.png")


if __name__ == "__main__":
    for f in ["bus.jpg", "hero.png"]:
        print("detect", f)
        detect(WORK / f)
    print("segment hero.png")
    segment(WORK / "hero.png")
